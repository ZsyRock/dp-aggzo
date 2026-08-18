#!/usr/bin/env python3
"""Export audit tables and optional plots for Signed-SlaClip oracle reports.

The input reports are NON-PRIVATE diagnostics: they can contain exact moments
of private training batches and counterfactual losses.  This script preserves
that classification.  It never treats missing or invalid fields as zeros and
does not perform any privacy-safe release filtering.

Inputs may be either a JSON report itself or a snapshot directory containing
``analysis/signed_oracle_report.json``.  The default path imports neither
matplotlib nor pandas.  ``--plots`` lazily imports matplotlib, forces the Agg
backend, and writes a manifest entry for every requested figure that could not
be constructed from the supplied data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


REPORT_RELATIVE_PATH = Path("analysis") / "signed_oracle_report.json"
CLASSIFICATION = "analysis_only_contains_exact_private_training_statistics"
EXPECTED_SECTIONS = (
    "checkpoint_context",
    "raw_exact",
    "noiseless_bin",
    "noisy_reconstruction",
    "loss_surfaces",
    "direction_geometry",
    "selection_summary",
    "right_censoring",
    "restoration_audit",
)
RECONSTRUCTION_LEVELS = (
    "raw_exact",
    "noiseless_bin",
    "noisy_reconstruction",
)
COMMON_FIELDS = (
    "source_index",
    "source_path",
    "run_id",
    "trajectory_id",
    "lane",
    "checkpoint_id",
    "state_step",
    "epoch",
)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard/non-finite JSON constant is forbidden: {value}")


def _strict_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"JSON number is outside the finite float range: {value}")
    return result


def _load_strict_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(
                handle,
                parse_constant=_reject_json_constant,
                parse_float=_strict_json_float,
            )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"report root must be a JSON object: {path}")
    return value


def _strict_json_dumps(value: Any, *, pretty: bool = False) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
        sort_keys=True,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_report_path(source: Path) -> Path:
    source = source.expanduser()
    if source.is_file():
        return source.resolve()
    if source.is_dir():
        report = source / REPORT_RELATIVE_PATH
        if report.is_file():
            return report.resolve()
        raise FileNotFoundError(
            f"snapshot directory does not contain {REPORT_RELATIVE_PATH}: {source}"
        )
    raise FileNotFoundError(f"input is neither a report nor a snapshot directory: {source}")


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool, int, float))


def _flatten_mapping(
    value: Mapping[str, Any],
    *,
    prefix: str = "",
) -> Dict[str, Any]:
    """Flatten mappings; retain sequences as strict compact JSON cells."""

    result: Dict[str, Any] = {}
    for raw_key, item in value.items():
        key = str(raw_key)
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(item, Mapping):
            result.update(_flatten_mapping(item, prefix=path))
        elif isinstance(item, (list, tuple)):
            result[path] = _strict_json_dumps(list(item))
        elif _is_scalar(item):
            if isinstance(item, float) and not math.isfinite(item):
                # Strict JSON loading prevents this for file inputs, but keep
                # the helper safe for direct programmatic use.
                result[path] = None
            else:
                result[path] = item
        else:
            result[path] = _strict_json_dumps(item)
    return result


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _number(row: Mapping[str, Any], *aliases: str) -> Optional[float]:
    """Read a finite number by exact flattened key, then unambiguous suffix."""

    flat = _flatten_mapping(row)
    for alias in aliases:
        if alias in flat:
            value = _finite_number(flat[alias])
            if value is not None:
                return value
    for alias in aliases:
        matches = [
            value
            for key, value in flat.items()
            if key == alias or key.endswith("." + alias)
        ]
        finite = [value for value in (_finite_number(item) for item in matches) if value is not None]
        if len(finite) == 1:
            return finite[0]
    return None


def _value(row: Mapping[str, Any], *aliases: str) -> Any:
    flat = _flatten_mapping(row)
    for alias in aliases:
        if alias in flat:
            return flat[alias]
    for alias in aliases:
        matches = [value for key, value in flat.items() if key.endswith("." + alias)]
        if len(matches) == 1:
            return matches[0]
    return None


def _threshold(row: Mapping[str, Any]) -> Optional[float]:
    return _number(
        row,
        "threshold",
        "candidate_threshold",
        "candidate_c",
        "C",
        "c",
        "clip_threshold",
    )


def _checkpoint_context(
    report: Mapping[str, Any], report_path: Path, source_index: int
) -> Dict[str, Any]:
    context = report.get("checkpoint_context")
    context = context if isinstance(context, Mapping) else {}
    checkpoint_id = (
        context.get("checkpoint_id")
        or context.get("label")
        or context.get("stage")
        or report_path.parent.parent.name
        or f"checkpoint-{source_index}"
    )
    step = context.get("state_step", context.get("step", context.get("global_step")))
    epoch = context.get("epoch")
    run_id = context.get("run_id")
    trajectory_id = context.get("trajectory_id")
    lane = context.get("lane")
    identity_source = "report.checkpoint_context"

    # Current reports persist these fields directly.  Path inference keeps the
    # reducer usable for already-created immutable snapshots and makes the
    # provenance rule explicit rather than silently treating each checkpoint
    # as an independent run.
    path_lane = None
    path_trajectory = None
    for parent in (report_path.parent, *report_path.parents):
        lane_match = re.fullmatch(
            r"lane[-_](\d+)(?:[-_].*)?", parent.name, flags=re.IGNORECASE
        )
        trajectory_match = re.fullmatch(
            r"trajectory[-_]?(\d+)(?:[-_].*)?",
            parent.name,
            flags=re.IGNORECASE,
        )
        if path_lane is None and lane_match is not None:
            path_lane = int(lane_match.group(1))
            path_trajectory = lane_match.group(1)
        if path_trajectory is None and trajectory_match is not None:
            path_trajectory = trajectory_match.group(1)
        if path_lane is not None and path_trajectory is not None:
            break
    if lane is None and path_lane is not None:
        lane = path_lane
        identity_source = "snapshot_path"
    if trajectory_id is None and path_trajectory is not None:
        trajectory_id = path_trajectory
        identity_source = "snapshot_path"
    if trajectory_id is None and lane is not None:
        trajectory_id = str(lane)
        identity_source = "derived_from_lane"
    if trajectory_id is None:
        trajectory_id = "unidentified"
        identity_source = "unidentified_single_trajectory_fallback"

    # JSON/CSV identity values are strings except for the numeric scheduling
    # lane.  This prevents int/string drift from splitting one trajectory.
    trajectory_id = str(trajectory_id)
    if lane is not None:
        try:
            lane = int(lane)
        except (TypeError, ValueError):
            lane = str(lane)
    return {
        "source_index": source_index,
        "source_path": str(report_path),
        "run_id": None if run_id is None else str(run_id),
        "trajectory_id": trajectory_id,
        "lane": lane,
        "trajectory_identity_source": identity_source,
        "checkpoint_id": str(checkpoint_id),
        "state_step": step,
        "epoch": epoch,
    }


def _issue(
    issues: List[Dict[str, Any]],
    context: Mapping[str, Any],
    section: str,
    reason: str,
) -> None:
    issues.append(
        {
            "source_path": context["source_path"],
            "checkpoint_id": context["checkpoint_id"],
            "section": section,
            "reason": reason,
        }
    )


def _validate_trajectory_contexts(records: Sequence[Mapping[str, Any]]) -> None:
    """Reject provenance layouts that could pseudo-replicate checkpoints.

    A trajectory may contain many state reports, but a ``(trajectory_id,
    state_step)`` pair is unique.  A populated lane belongs to exactly one
    trajectory and a trajectory cannot change run ID or lane across states.
    """

    seen_states: set[Tuple[str, Any]] = set()
    by_trajectory: Dict[str, Dict[str, set[Any]]] = {}
    lane_to_trajectory: Dict[Any, str] = {}
    for record in records:
        context = record["context"]
        trajectory_id = str(context["trajectory_id"])
        state_step = context.get("state_step")
        state_key = (trajectory_id, state_step)
        if state_key in seen_states:
            raise ValueError(
                "duplicate state within trajectory: "
                f"trajectory_id={trajectory_id!r}, state_step={state_step!r}"
            )
        seen_states.add(state_key)
        identity = by_trajectory.setdefault(
            trajectory_id, {"run_id": set(), "lane": set()}
        )
        for field in ("run_id", "lane"):
            value = context.get(field)
            if value is not None:
                identity[field].add(value)
                if len(identity[field]) > 1:
                    raise ValueError(
                        f"trajectory {trajectory_id!r} changes {field} across states"
                    )
        lane = context.get("lane")
        if lane is not None:
            previous = lane_to_trajectory.setdefault(lane, trajectory_id)
            if previous != trajectory_id:
                raise ValueError(
                    f"lane {lane!r} maps to multiple trajectories: "
                    f"{previous!r} and {trajectory_id!r}"
                )


def _unwrap_surface(value: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = value.get("report")
    return nested if isinstance(nested, Mapping) else value


def _looks_like_surface(value: Mapping[str, Any]) -> bool:
    value = _unwrap_surface(value)
    return any(
        key in value
        for key in (
            "draw_rows",
            "surface_summary",
            "empirical_eta_optimum_per_threshold",
            "empirical_joint_optimum",
        )
    )


def _surface_entries(
    report: Mapping[str, Any],
    context: Mapping[str, Any],
    issues: List[Dict[str, Any]],
) -> List[Tuple[str, str, Mapping[str, Any]]]:
    root = report.get("loss_surfaces")
    if root is None:
        _issue(issues, context, "loss_surfaces", "section missing")
        return []
    if not isinstance(root, Mapping):
        _issue(issues, context, "loss_surfaces", "section is not an object")
        return []
    entries: List[Tuple[str, str, Mapping[str, Any]]] = []
    for objective, objective_value in root.items():
        if not isinstance(objective_value, Mapping):
            _issue(
                issues,
                context,
                f"loss_surfaces.{objective}",
                "objective entry is not an object",
            )
            continue
        if _looks_like_surface(objective_value):
            surface = _unwrap_surface(objective_value)
            mode = str(
                _value(surface.get("inputs", {}), "step_mode")
                or surface.get("step_mode")
                or "unspecified"
            )
            entries.append((str(objective), mode, surface))
            continue
        for mode, mode_value in objective_value.items():
            if isinstance(mode_value, Mapping) and _looks_like_surface(mode_value):
                entries.append(
                    (str(objective), str(mode), _unwrap_surface(mode_value))
                )
            else:
                _issue(
                    issues,
                    context,
                    f"loss_surfaces.{objective}.{mode}",
                    "entry is not a recognizable loss-surface report",
                )
    if not entries:
        _issue(issues, context, "loss_surfaces", "no valid surface reports found")
    return entries


def _rows_section(
    report: Mapping[str, Any],
    section_name: str,
    context: Mapping[str, Any],
    issues: List[Dict[str, Any]],
) -> List[Mapping[str, Any]]:
    section = report.get(section_name)
    if section is None:
        _issue(issues, context, section_name, "section missing")
        return []
    if not isinstance(section, Mapping):
        _issue(issues, context, section_name, "section is not an object")
        return []
    rows = section.get("rows")
    if not isinstance(rows, list):
        _issue(issues, context, section_name, "rows is missing or is not an array")
        return []
    valid: List[Mapping[str, Any]] = []
    for index, row in enumerate(rows):
        if isinstance(row, Mapping):
            valid.append(row)
        else:
            _issue(
                issues,
                context,
                section_name,
                f"row {index} is not an object and was skipped",
            )
    return valid


def _matching_row(
    rows: Sequence[Mapping[str, Any]], threshold: Optional[float]
) -> Optional[Mapping[str, Any]]:
    if threshold is None:
        return None
    candidates = []
    for row in rows:
        value = _threshold(row)
        if value is not None and math.isclose(
            value,
            threshold,
            rel_tol=1e-10,
            abs_tol=max(1e-12, abs(threshold) * 1e-12),
        ):
            candidates.append(row)
    return candidates[0] if len(candidates) == 1 else None


def _matching_surface_cell(
    rows: Sequence[Mapping[str, Any]], optimum: Mapping[str, Any]
) -> Optional[Mapping[str, Any]]:
    threshold_index = optimum.get("threshold_index")
    eta_index = optimum.get("learning_rate_index")
    for row in rows:
        if (
            threshold_index is not None
            and eta_index is not None
            and row.get("threshold_index") == threshold_index
            and row.get("learning_rate_index") == eta_index
        ):
            return row
    threshold = _threshold(optimum)
    eta = _number(optimum, "learning_rate", "eta")
    matches = []
    for row in rows:
        row_threshold = _threshold(row)
        row_eta = _number(row, "learning_rate", "eta")
        if (
            threshold is not None
            and eta is not None
            and row_threshold is not None
            and row_eta is not None
            and math.isclose(row_threshold, threshold, rel_tol=1e-10, abs_tol=1e-12)
            and math.isclose(row_eta, eta, rel_tol=1e-10, abs_tol=1e-15)
        ):
            matches.append(row)
    return matches[0] if len(matches) == 1 else None


def _loss_replicate_rows(
    records: Sequence[Mapping[str, Any]], issues: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for record in records:
        context = record["context"]
        for objective, mode, surface in _surface_entries(
            record["report"], context, issues
        ):
            rows = surface.get("draw_rows")
            if not isinstance(rows, list):
                _issue(
                    issues,
                    context,
                    f"loss_surfaces.{objective}.{mode}.draw_rows",
                    "draw_rows is missing or is not an array",
                )
                continue
            for index, row in enumerate(rows):
                if not isinstance(row, Mapping):
                    _issue(
                        issues,
                        context,
                        f"loss_surfaces.{objective}.{mode}.draw_rows",
                        f"row {index} is not an object and was skipped",
                    )
                    continue
                output = dict(context)
                output.update({"objective": objective, "step_mode": mode})
                output.update(_flatten_mapping(row))
                result.append(output)
    return result


def _reconstruction_rows(
    records: Sequence[Mapping[str, Any]], issues: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, List[Mapping[str, Any]]]]]:
    result: List[Dict[str, Any]] = []
    by_source: Dict[int, Dict[str, List[Mapping[str, Any]]]] = {}
    for record in records:
        context = record["context"]
        source_rows: Dict[str, List[Mapping[str, Any]]] = {}
        for level in RECONSTRUCTION_LEVELS:
            rows = _rows_section(record["report"], level, context, issues)
            source_rows[level] = rows
            for index, row in enumerate(rows):
                output = dict(context)
                output.update(
                    {"reconstruction_section": level, "row_index": index}
                )
                output.update(_flatten_mapping(row))
                result.append(output)
        by_source[int(context["source_index"])] = source_rows
    return result, by_source


def _per_c_rows(
    records: Sequence[Mapping[str, Any]],
    reconstruction_by_source: Mapping[int, Mapping[str, Sequence[Mapping[str, Any]]]],
    issues: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for record in records:
        context = record["context"]
        source_rows = reconstruction_by_source[int(context["source_index"])]
        entries = _surface_entries(record["report"], context, issues)
        emitted = False
        for objective, mode, surface in entries:
            optima = surface.get("empirical_eta_optimum_per_threshold")
            summaries = surface.get("surface_summary")
            summaries = summaries if isinstance(summaries, list) else []
            if not isinstance(optima, list):
                _issue(
                    issues,
                    context,
                    f"loss_surfaces.{objective}.{mode}.empirical_eta_optimum_per_threshold",
                    "per-threshold optima are missing or are not an array",
                )
                continue
            for index, optimum in enumerate(optima):
                if not isinstance(optimum, Mapping):
                    _issue(
                        issues,
                        context,
                        f"loss_surfaces.{objective}.{mode}.empirical_eta_optimum_per_threshold",
                        f"row {index} is not an object and was skipped",
                    )
                    continue
                output = dict(context)
                output.update(
                    {
                        "objective": objective,
                        "step_mode": mode,
                        "threshold_row_index": index,
                    }
                )
                output.update(_flatten_mapping(optimum, prefix="empirical_optimum"))
                candidate = _threshold(optimum)
                output["threshold"] = candidate
                cell = _matching_surface_cell(
                    [row for row in summaries if isinstance(row, Mapping)], optimum
                )
                if cell is not None:
                    output.update(_flatten_mapping(cell, prefix="surface_cell"))
                for level in ("raw_exact", "noiseless_bin"):
                    matching = _matching_row(source_rows[level], candidate)
                    if matching is not None:
                        output.update(_flatten_mapping(matching, prefix=level))
                result.append(output)
                emitted = True
        if not emitted:
            # Partial reports without a loss surface still receive a faithful
            # per-C table derived only from rows that are actually present.
            anchor = source_rows["raw_exact"] or source_rows["noiseless_bin"]
            for index, row in enumerate(anchor):
                output = dict(context)
                output.update(
                    {
                        "objective": None,
                        "step_mode": None,
                        "threshold_row_index": index,
                        "threshold": _threshold(row),
                        "loss_surface_available": False,
                    }
                )
                output.update(_flatten_mapping(row, prefix="moment_row"))
                result.append(output)
    return result


def _geometry_rows_from_node(
    node: Mapping[str, Any],
    *,
    path: Tuple[str, ...],
    inherited: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    local_scalar = {
        str(key): value
        for key, value in node.items()
        if _is_scalar(value)
    }
    metadata = dict(inherited)
    metadata.update(_flatten_mapping(local_scalar))
    raw_rows = node.get("rows")
    if isinstance(raw_rows, list):
        for index, row in enumerate(raw_rows):
            if not isinstance(row, Mapping):
                continue
            output = {
                "geometry_path": ".".join(path),
                "geometry_row_index": index,
            }
            output.update(metadata)
            output.update(_flatten_mapping(row))
            # Sibling fit/prediction summaries are useful beside every radius.
            for sibling_name in ("quadratic_fit", "eta_prediction", "eta_quad"):
                sibling = node.get(sibling_name)
                if isinstance(sibling, Mapping):
                    output.update(_flatten_mapping(sibling, prefix=sibling_name))
            rows.append(output)
    for key, child in node.items():
        if key == "rows" or not isinstance(child, Mapping):
            continue
        rows.extend(
            _geometry_rows_from_node(
                child,
                path=path + (str(key),),
                inherited=metadata,
            )
        )
    if not rows and local_scalar:
        output = {"geometry_path": ".".join(path), "geometry_row_index": None}
        output.update(metadata)
        rows.append(output)
    return rows


def _direction_geometry_rows(
    records: Sequence[Mapping[str, Any]], issues: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for record in records:
        context = record["context"]
        root = record["report"].get("direction_geometry")
        if root is None:
            _issue(issues, context, "direction_geometry", "section missing")
            continue
        if not isinstance(root, Mapping):
            _issue(issues, context, "direction_geometry", "section is not an object")
            continue
        extracted = _geometry_rows_from_node(root, path=(), inherited={})
        if not extracted:
            _issue(issues, context, "direction_geometry", "no usable geometry rows")
        for row in extracted:
            output = dict(context)
            output.update(row)
            result.append(output)
    return result


def _checkpoint_summary_rows(
    records: Sequence[Mapping[str, Any]],
    reconstruction_by_source: Mapping[int, Mapping[str, Sequence[Mapping[str, Any]]]],
    issues: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for record in records:
        report = record["report"]
        context = record["context"]
        output = dict(context)
        for section_name in EXPECTED_SECTIONS:
            output[f"has_{section_name}"] = section_name in report
        for level, rows in reconstruction_by_source[int(context["source_index"])].items():
            output[f"{level}_row_count"] = len(rows)
        surfaces = _surface_entries(report, context, issues)
        output["loss_surface_count"] = len(surfaces)
        for objective, mode, surface in surfaces:
            prefix = f"surface.{objective}.{mode}"
            draw_rows = surface.get("draw_rows")
            output[f"{prefix}.draw_row_count"] = (
                len(draw_rows) if isinstance(draw_rows, list) else 0
            )
            optimum = surface.get("empirical_joint_optimum")
            if isinstance(optimum, Mapping):
                output.update(_flatten_mapping(optimum, prefix=f"{prefix}.joint_optimum"))
        for section_name, prefix in (
            ("selection_summary", "selection"),
            ("right_censoring", "right_censoring"),
            ("restoration_audit", "restoration_audit"),
        ):
            section = report.get(section_name)
            if isinstance(section, Mapping):
                output.update(_flatten_mapping(section, prefix=prefix))
            elif section is None:
                _issue(issues, context, section_name, "section missing")
            else:
                _issue(issues, context, section_name, "section is not an object")
        result.append(output)
    return result


def _sequence_numbers(value: Any) -> List[float]:
    """Return finite numeric values from a scalar or JSON array."""

    values = value if isinstance(value, (list, tuple)) else [value]
    result: List[float] = []
    for item in values:
        number = _finite_number(item)
        if number is not None:
            result.append(number)
    return result


def _median(values: Sequence[float]) -> Optional[float]:
    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        return None
    middle = len(finite) // 2
    if len(finite) % 2:
        return finite[middle]
    return 0.5 * (finite[middle - 1] + finite[middle])


def _quantile(values: Sequence[float], probability: float) -> Optional[float]:
    """Linear empirical quantile, used only for descriptive simulation bands."""

    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        return None
    if len(finite) == 1:
        return finite[0]
    position = min(max(float(probability), 0.0), 1.0) * (len(finite) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return finite[lower] * (1.0 - weight) + finite[upper] * weight


def _descriptive(values: Iterable[Any]) -> Dict[str, Any]:
    finite: List[float] = []
    for value in values:
        # Boolean diagnostic fields are intentionally summarized as empirical
        # rates; `_finite_number` remains strict everywhere else.
        number = float(value) if isinstance(value, bool) else _finite_number(value)
        if number is not None:
            finite.append(number)
    if not finite:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "sample_std": None,
            "minimum": None,
            "maximum": None,
        }
    mean = math.fsum(finite) / len(finite)
    sample_std = None
    if len(finite) > 1:
        sample_std = math.sqrt(
            math.fsum((value - mean) ** 2 for value in finite)
            / (len(finite) - 1)
        )
    return {
        "count": len(finite),
        "mean": mean,
        "median": _median(finite),
        "sample_std": sample_std,
        "minimum": min(finite),
        "maximum": max(finite),
    }


def _average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = 0.5 * ((position + 1) + end)
        for ordered_index in order[position:end]:
            ranks[ordered_index] = average
        position = end
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = math.fsum(left) / len(left)
    right_mean = math.fsum(right) / len(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(
        math.fsum(value * value for value in left_centered)
        * math.fsum(value * value for value in right_centered)
    )
    if denominator <= 0.0:
        return None
    return math.fsum(
        x * y for x, y in zip(left_centered, right_centered)
    ) / denominator


def _spearman(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 2:
        return None
    return _pearson(_average_ranks(left), _average_ranks(right))


def _close(left: float, right: float) -> bool:
    return math.isclose(
        left,
        right,
        rel_tol=1e-9,
        abs_tol=max(1e-12, abs(left) * 1e-12, abs(right) * 1e-12),
    )


def _lookup_threshold(
    rows: Sequence[Mapping[str, Any]], threshold: float
) -> Optional[Mapping[str, Any]]:
    matches = [
        row
        for row in rows
        if (candidate := _threshold(row)) is not None and _close(candidate, threshold)
    ]
    return matches[0] if len(matches) == 1 else None


def _primary_surface_entry(
    record: Mapping[str, Any],
) -> Optional[Tuple[str, str, Mapping[str, Any]]]:
    """Choose the theory-primary public-probe/plain surface deterministically."""

    entries = _surface_entries(record["report"], record["context"], [])
    if not entries:
        return None

    def priority(entry: Tuple[str, str, Mapping[str, Any]]) -> Tuple[int, int, str, str]:
        objective, mode, _surface = entry
        objective_rank = {
            "fixed_public_probe": 0,
            "fixed_probe": 1,
            "public_probe": 2,
            "frozen_train_minibatch": 3,
        }.get(objective, 4)
        mode_rank = 0 if mode == "plain_directional_step" else 1
        return objective_rank, mode_rank, objective, mode

    return min(entries, key=priority)


def _surface_maps(
    surface: Mapping[str, Any],
) -> Tuple[
    Dict[float, Mapping[str, Any]],
    List[Mapping[str, Any]],
    Optional[Mapping[str, Any]],
]:
    optima = surface.get("empirical_eta_optimum_per_threshold")
    summaries = surface.get("surface_summary")
    optimum_rows = [row for row in optima if isinstance(row, Mapping)] if isinstance(optima, list) else []
    summary_rows = [row for row in summaries if isinstance(row, Mapping)] if isinstance(summaries, list) else []
    by_threshold = {
        threshold: row
        for row in optimum_rows
        if (threshold := _threshold(row)) is not None
    }
    joint = surface.get("empirical_joint_optimum")
    return by_threshold, summary_rows, joint if isinstance(joint, Mapping) else None


def _lookup_numeric_key(
    values: Mapping[float, Any], threshold: float
) -> Any:
    matches = [value for key, value in values.items() if _close(key, threshold)]
    return matches[0] if len(matches) == 1 else None


def _surface_cell(
    rows: Sequence[Mapping[str, Any]], threshold: float, learning_rate: float
) -> Optional[Mapping[str, Any]]:
    matches = []
    for row in rows:
        candidate = _threshold(row)
        eta = _number(row, "learning_rate", "eta")
        if (
            candidate is not None
            and eta is not None
            and _close(candidate, threshold)
            and _close(eta, learning_rate)
        ):
            matches.append(row)
    return matches[0] if len(matches) == 1 else None


def _repeat_identifier(row: Mapping[str, Any]) -> int:
    repeat = _number(row, "repeat", "release_repeat", "noise_repeat")
    return 0 if repeat is None else int(repeat)


def _append_error_row(
    rows: List[Dict[str, Any]],
    context: Mapping[str, Any],
    *,
    threshold: float,
    reconstruction_method: str,
    metric: str,
    estimate: Any,
    target: Any,
    repeat: Optional[int] = None,
) -> None:
    estimate_value = _finite_number(estimate)
    target_value = _finite_number(target)
    if estimate_value is None or target_value is None:
        return
    absolute = abs(estimate_value - target_value)
    rows.append(
        {
            **context,
            "threshold": threshold,
            "reconstruction_method": reconstruction_method,
            "metric": metric,
            "repeat": repeat,
            "target": target_value,
            "estimate": estimate_value,
            "signed_error": estimate_value - target_value,
            "absolute_error": absolute,
            "relative_error": (
                None if abs(target_value) <= 1e-12 else absolute / abs(target_value)
            ),
        }
    )


def _geometry_blocks(
    node: Mapping[str, Any], path: Tuple[str, ...] = ()
) -> List[Tuple[str, Mapping[str, Any], Mapping[str, Any]]]:
    blocks: List[Tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    finite = node.get("finite_difference")
    fit = node.get("quadratic_fit")
    if isinstance(finite, Mapping) or isinstance(fit, Mapping):
        blocks.append(
            (
                ".".join(path),
                finite if isinstance(finite, Mapping) else {},
                fit if isinstance(fit, Mapping) else {},
            )
        )
    for key, child in node.items():
        if key in {"finite_difference", "quadratic_fit"} or not isinstance(child, Mapping):
            continue
        blocks.extend(_geometry_blocks(child, path + (str(key),)))
    return blocks


def _selection_accuracy_row(
    context: Mapping[str, Any],
    *,
    method: str,
    selected_c: Optional[float],
    score_by_c: Optional[Mapping[float, float]],
    loss_by_c: Mapping[float, float],
    empirical_c: Optional[float],
    empirical_loss: Optional[float],
    repeat: Optional[int] = None,
) -> Dict[str, Any]:
    selected_loss = (
        None
        if selected_c is None
        else _lookup_numeric_key(loss_by_c, selected_c)
    )
    epsilon = (
        None
        if empirical_loss is None
        else 0.01 * max(abs(empirical_loss), 1e-12)
    )
    result: Dict[str, Any] = {
        **context,
        "method": method,
        "repeat": repeat,
        "selected_c": selected_c,
        "empirical_loss_optimal_c": empirical_c,
        "exact_grid_equality": (
            None
            if selected_c is None or empirical_c is None
            else _close(selected_c, empirical_c)
        ),
        "absolute_log_c_distance": (
            None
            if selected_c is None
            or empirical_c is None
            or selected_c <= 0.0
            or empirical_c <= 0.0
            else abs(math.log(selected_c / empirical_c))
        ),
        "best_eta_loss_regret": (
            None
            if selected_loss is None or empirical_loss is None
            else selected_loss - empirical_loss
        ),
        "epsilon_relative_one_percent": epsilon,
        "selected_c_in_epsilon_near_optimal_loss_set": (
            None
            if selected_loss is None or empirical_loss is None or epsilon is None
            else selected_loss <= empirical_loss + epsilon
        ),
    }
    for requested_k in (1, 3, 5):
        overlap = None
        if score_by_c:
            common = [
                threshold
                for threshold in score_by_c
                if _lookup_numeric_key(loss_by_c, threshold) is not None
            ]
            k = min(requested_k, len(common))
            if k:
                score_rank = sorted(
                    common,
                    key=lambda threshold: (-score_by_c[threshold], threshold),
                )
                loss_rank = sorted(
                    common,
                    key=lambda threshold: (
                        float(_lookup_numeric_key(loss_by_c, threshold)),
                        threshold,
                    ),
                )
                overlap = len(set(score_rank[:k]) & set(loss_rank[:k])) / k
        result[f"top_{requested_k}_overlap"] = overlap
    return result


def _build_scientific_tables(
    records: Sequence[Mapping[str, Any]],
    reconstruction_by_source: Mapping[int, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Build checkpoint diagnostics and descriptive cross-checkpoint aggregates.

    Checkpoints from one trajectory are dependent.  Consequently all aggregate
    values here are descriptive summaries, not confidence intervals over
    independent training runs.
    """

    correlations: List[Dict[str, Any]] = []
    lr_errors: List[Dict[str, Any]] = []
    moment_errors: List[Dict[str, Any]] = []
    method_regrets: List[Dict[str, Any]] = []
    selection_accuracy: List[Dict[str, Any]] = []
    flip_calibration: List[Dict[str, Any]] = []
    censoring_rows: List[Dict[str, Any]] = []
    quadratic_rows: List[Dict[str, Any]] = []

    for record in records:
        report = record["report"]
        context = record["context"]
        source_rows = reconstruction_by_source[int(context["source_index"])]
        exact_rows = list(source_rows["raw_exact"])
        noiseless_rows = list(source_rows["noiseless_bin"])
        noisy_rows = list(source_rows["noisy_reconstruction"])
        primary = _primary_surface_entry(record)
        if primary is None:
            continue
        checkpoint = report.get("checkpoint_context")
        checkpoint = checkpoint if isinstance(checkpoint, Mapping) else {}
        observation_threshold = _number(
            checkpoint,
            "observation_threshold_C_obs",
            "observation_threshold",
        )
        objective, mode, surface = primary
        metric_context = {**context, "objective": objective, "step_mode": mode}
        optimum_by_c, surface_cells, joint = _surface_maps(surface)
        loss_by_c = {
            threshold: loss
            for threshold, row in optimum_by_c.items()
            if (loss := _number(row, "mean_loss", "loss.mean")) is not None
        }
        empirical_c = None if joint is None else _threshold(joint)
        empirical_loss = None if joint is None else _number(joint, "mean_loss", "loss.mean")

        # Exact rho-to-loss correlations at each frozen state.
        for comparison, aliases in (
            ("rho_fixed_vs_negative_eta_optimized_loss", ("rho_fixed_actual", "rho_fixed")),
            ("rho_iid_vs_negative_eta_optimized_loss", ("rho_iid_fixed_B_proxy", "rho_iid")),
        ):
            pairs = []
            for row in exact_rows:
                threshold = _threshold(row)
                rho = _number(row, *aliases)
                loss = None if threshold is None else _lookup_numeric_key(loss_by_c, threshold)
                if threshold is not None and rho is not None and loss is not None:
                    pairs.append((rho, -float(loss)))
            correlations.append(
                {
                    **metric_context,
                    "comparison": comparison,
                    "reconstruction_method": "raw_exact",
                    "repeat": None,
                    "pair_count": len(pairs),
                    "spearman": _spearman(
                        [left for left, _right in pairs],
                        [right for _left, right in pairs],
                    ),
                }
            )

        noisy_rho_fields = (
            ("noisy_raw_square", "rho_raw_square"),
            ("noisy_analytically_debiased", "rho_debiased"),
            ("noisy_confidence_lower", "rho_confidence_lower"),
            ("noisy_projected_plugin", "rho_projected_plugin"),
        )
        for method, field in noisy_rho_fields:
            repeats = sorted({_repeat_identifier(row) for row in noisy_rows})
            for repeat in repeats:
                pairs = []
                for row in noisy_rows:
                    if _repeat_identifier(row) != repeat:
                        continue
                    threshold = _threshold(row)
                    estimate = _number(row, field)
                    exact = None if threshold is None else _lookup_threshold(exact_rows, threshold)
                    target = None if exact is None else _number(exact, "rho_fixed_actual", "rho_fixed")
                    if estimate is not None and target is not None:
                        pairs.append((estimate, target))
                correlations.append(
                    {
                        **metric_context,
                        "comparison": "noisy_rho_vs_exact_rho_fixed",
                        "reconstruction_method": method,
                        "repeat": repeat,
                        "pair_count": len(pairs),
                        "spearman": _spearman(
                            [left for left, _right in pairs],
                            [right for _left, right in pairs],
                        ),
                    }
                )

        # Learning-rate predictions versus the empirical per-C optimum.
        prediction_specs = (
            (
                "anchor_baseline_C",
                ("anchor_predicted_eta",),
                ("anchor_sign_valid",),
                ("anchor_invalid_reason",),
            ),
            (
                "anchor_half_C",
                ("anchor_sensitivity.half_C_obs.predicted_eta",),
                ("anchor_sensitivity.half_C_obs.valid",),
                ("anchor_sensitivity.half_C_obs.invalid_reason",),
            ),
            (
                "anchor_double_C",
                ("anchor_sensitivity.double_C_obs.predicted_eta",),
                ("anchor_sensitivity.double_C_obs.valid",),
                ("anchor_sensitivity.double_C_obs.invalid_reason",),
            ),
            (
                "local_quadratic",
                ("quadratic_eta_prediction.eta_quad",),
                ("quadratic_eta_prediction.valid",),
                ("quadratic_eta_prediction.reason",),
            ),
        )
        for exact in exact_rows:
            threshold = _threshold(exact)
            empirical = None if threshold is None else _lookup_numeric_key(optimum_by_c, threshold)
            empirical_eta = None if empirical is None else _number(empirical, "learning_rate", "eta")
            empirical_edge = False if empirical is None else bool(
                _value(empirical, "learning_rate_at_grid_edge") is True
            )
            if threshold is None:
                continue
            candidate_mean = _number(
                exact,
                "aggregate_mean_sum_over_B0",
                "aggregate_mean_b0",
            )
            for method, prediction_aliases, valid_aliases, reason_aliases in prediction_specs:
                predicted = _number(exact, *prediction_aliases)
                declared_valid = _value(exact, *valid_aliases)
                declared_reason = _value(exact, *reason_aliases)
                invalid_reason = None
                if declared_valid is False:
                    invalid_reason = str(declared_reason or "prediction_declared_invalid")
                elif empirical_edge:
                    invalid_reason = "empirical_eta_optimum_at_grid_edge"
                elif predicted is None or predicted <= 0.0:
                    invalid_reason = "missing_or_nonpositive_prediction"
                elif empirical_eta is None or empirical_eta <= 0.0:
                    invalid_reason = "missing_or_nonpositive_empirical_eta"
                valid = invalid_reason is None
                ratio = predicted / empirical_eta if valid else None
                anchor_multiplier = {
                    "anchor_baseline_C": 1.0,
                    "anchor_half_C": 0.5,
                    "anchor_double_C": 2.0,
                }.get(method)
                sign_invalid = False
                if anchor_multiplier is not None and observation_threshold is not None:
                    anchor_row = _lookup_threshold(
                        exact_rows, anchor_multiplier * observation_threshold
                    )
                    anchor_mean = (
                        None
                        if anchor_row is None
                        else _number(
                            anchor_row,
                            "aggregate_mean_sum_over_B0",
                            "aggregate_mean_b0",
                        )
                    )
                    sign_invalid = bool(
                        candidate_mean is not None
                        and anchor_mean is not None
                        and candidate_mean * anchor_mean <= 0.0
                    )
                elif invalid_reason is not None:
                    sign_invalid = "sign" in invalid_reason.lower()
                lr_errors.append(
                    {
                        **metric_context,
                        "threshold": threshold,
                        "prediction_method": method,
                        "predicted_eta": predicted,
                        "empirical_eta": empirical_eta,
                        "valid": valid,
                        "invalid_reason": invalid_reason,
                        "sign_invalid": sign_invalid,
                        "empirical_optimum_at_grid_edge": empirical_edge,
                        "ratio": ratio,
                        "multiplicative_error": (
                            None if ratio is None or ratio <= 0.0 else max(ratio, 1.0 / ratio)
                        ),
                        "signed_log_ratio": (
                            None if ratio is None or ratio <= 0.0 else math.log(ratio)
                        ),
                        "absolute_log_ratio": (
                            None if ratio is None or ratio <= 0.0 else abs(math.log(ratio))
                        ),
                    }
                )

        # Moment, Q, and rho reconstruction errors in explicitly matched units.
        mass = _number(checkpoint, "realized_mass_B_over_B0")
        if mass is None:
            inferred = []
            for exact in exact_rows:
                empirical_mean = _number(exact, "clipped_mean_empirical_B", "clipped_mean_empirical_b")
                aggregate_mean = _number(exact, "aggregate_mean_sum_over_B0", "aggregate_mean_b0")
                if empirical_mean is not None and aggregate_mean is not None and abs(empirical_mean) > 1e-12:
                    inferred.append(aggregate_mean / empirical_mean)
            mass = _median(inferred)

        for row in noiseless_rows:
            threshold = _threshold(row)
            exact = None if threshold is None else _lookup_threshold(exact_rows, threshold)
            if threshold is None or exact is None:
                continue
            exact_mu = _number(exact, "clipped_mean_empirical_B", "clipped_mean_empirical_b")
            exact_nu = _number(exact, "clipped_second_moment_empirical_B", "clipped_second_moment_empirical_b")
            exact_q = _number(exact, "Q_fixed_actual", "q_fixed")
            exact_rho = _number(exact, "rho_fixed_actual", "rho_fixed")
            estimated_mu = _number(row, "estimated_clipped_mean", "clipped_mean")
            estimated_nu = _number(
                row,
                "estimated_clipped_second_moment_midpoint",
                "clipped_second_moment_midpoint",
            )
            _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method="noiseless_bins", metric="clipped_mean_empirical_B", estimate=estimated_mu, target=exact_mu)
            _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method="noiseless_bins", metric="clipped_second_moment_empirical_B", estimate=estimated_nu, target=exact_nu)
            _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method="noiseless_bins", metric="rho_fixed", estimate=_number(row, "rho_fixed"), target=exact_rho)
            estimated_q = _number(row, "Q_fixed_actual", "q_fixed", "Q_fixed")
            if estimated_q is None and estimated_mu is not None and mass is not None:
                noise_variance = _number(exact, "noise_variance")
                if noise_variance is not None:
                    estimated_q = (mass * estimated_mu) ** 2 + noise_variance
            _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method="noiseless_bins", metric="Q_fixed", estimate=estimated_q, target=exact_q)

        for row in noisy_rows:
            threshold = _threshold(row)
            exact = None if threshold is None else _lookup_threshold(exact_rows, threshold)
            if threshold is None or exact is None:
                continue
            repeat = _repeat_identifier(row)
            target_mean = _number(exact, "aggregate_mean_sum_over_B0", "aggregate_mean_b0")
            target_nu_empirical = _number(exact, "clipped_second_moment_empirical_B", "clipped_second_moment_empirical_b")
            target_second = None if target_nu_empirical is None or mass is None else mass * target_nu_empirical
            target_q = _number(exact, "Q_fixed_actual", "q_fixed")
            target_rho = _number(exact, "rho_fixed_actual", "rho_fixed")
            noise_variance = _number(exact, "noise_variance")
            raw_mean = _number(row, "raw_affine_first_moment_sum_over_B0")
            projected_mean = _number(row, "projected_plugin_first_moment_sum_over_B0")
            _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method="noisy_raw_affine", metric="clipped_mean_sum_over_B0", estimate=raw_mean, target=target_mean, repeat=repeat)
            _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method="noisy_projected_plugin", metric="clipped_mean_sum_over_B0", estimate=projected_mean, target=target_mean, repeat=repeat)
            _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method="noisy_raw_affine", metric="clipped_second_moment_sum_over_B0", estimate=_number(row, "raw_affine_second_moment_sum_over_B0_midpoint"), target=target_second, repeat=repeat)
            _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method="noisy_projected_plugin", metric="clipped_second_moment_sum_over_B0", estimate=_number(row, "projected_plugin_second_moment_sum_over_B0"), target=target_second, repeat=repeat)
            q_specs = (
                ("noisy_raw_square", _number(row, "mean_square_raw"), _number(row, "rho_raw_square")),
                ("noisy_analytically_debiased", _number(row, "mean_square_debiased"), _number(row, "rho_debiased")),
                ("noisy_confidence_lower", _number(row, "mean_square_confidence_lower"), _number(row, "rho_confidence_lower")),
                ("noisy_projected_plugin", None if projected_mean is None else projected_mean * projected_mean, _number(row, "rho_projected_plugin")),
            )
            for method, mean_square, rho in q_specs:
                q_estimate = None if mean_square is None or noise_variance is None else mean_square + noise_variance
                _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method=method, metric="Q_fixed", estimate=q_estimate, target=target_q, repeat=repeat)
                _append_error_row(moment_errors, metric_context, threshold=threshold, reconstruction_method=method, metric="rho_fixed", estimate=rho, target=target_rho, repeat=repeat)

        # Candidate selection, top-k/epsilon accuracy, and evaluated pair regret.
        score_curves: List[Tuple[str, Optional[int], Dict[float, float], Optional[float]]] = []
        for method, aliases in (
            ("raw_exact_rho_fixed", ("rho_fixed_actual", "rho_fixed")),
            ("raw_exact_rho_iid", ("rho_iid_fixed_B_proxy", "rho_iid")),
        ):
            curve = {
                threshold: score
                for row in exact_rows
                if (threshold := _threshold(row)) is not None
                and (score := _number(row, *aliases)) is not None
            }
            selected = max(curve, key=lambda value: (curve[value], -value)) if curve else None
            score_curves.append((method, None, curve, selected))
        noiseless_curve = {
            threshold: score
            for row in noiseless_rows
            if (threshold := _threshold(row)) is not None
            and (score := _number(row, "rho_fixed")) is not None
        }
        score_curves.append(
            (
                "noiseless_signed_bins",
                None,
                noiseless_curve,
                max(noiseless_curve, key=lambda value: (noiseless_curve[value], -value)) if noiseless_curve else None,
            )
        )
        for method, field in noisy_rho_fields:
            for repeat in sorted({_repeat_identifier(row) for row in noisy_rows}):
                curve = {
                    threshold: score
                    for row in noisy_rows
                    if _repeat_identifier(row) == repeat
                    and (threshold := _threshold(row)) is not None
                    and (score := _number(row, field)) is not None
                }
                selected = max(curve, key=lambda value: (curve[value], -value)) if curve else None
                score_curves.append((method, repeat, curve, selected))

        selections: List[Tuple[str, Optional[int], Optional[float], Optional[Mapping[float, float]]]] = []
        observation = _number(checkpoint, "observation_threshold_C_obs", "observation_threshold")
        selections.append(("baseline", None, observation, None))
        raw_section = report.get("raw_exact")
        raw_section = raw_section if isinstance(raw_section, Mapping) else {}
        selections.append(
            (
                "previous_oracle_mse",
                None,
                _number(raw_section, "previous_residual_MSE_oracle_threshold"),
                None,
            )
        )
        selections.extend(
            (method, repeat, selected, curve)
            for method, repeat, curve, selected in score_curves
        )
        selections.append(("empirical_joint_loss", None, empirical_c, None))

        baseline_eta = _number(checkpoint, "anchor_learning_rate", "learning_rate")
        joint_loss = empirical_loss
        for method, repeat, selected_c, curve in selections:
            selection_accuracy.append(
                _selection_accuracy_row(
                    metric_context,
                    method=method,
                    selected_c=selected_c,
                    score_by_c=curve,
                    loss_by_c=loss_by_c,
                    empirical_c=empirical_c,
                    empirical_loss=empirical_loss,
                    repeat=repeat,
                )
            )
            policies: List[Tuple[str, Optional[float], Optional[float], Optional[str]]] = []
            selected_optimum = None if selected_c is None else _lookup_numeric_key(optimum_by_c, selected_c)
            if selected_optimum is not None:
                policies.append(
                    (
                        "best_empirical_eta_on_grid",
                        _number(selected_optimum, "learning_rate", "eta"),
                        _number(selected_optimum, "mean_loss", "loss.mean"),
                        None,
                    )
                )
            else:
                policies.append(("best_empirical_eta_on_grid", None, None, "selected_C_not_on_loss_grid"))
            if selected_c is not None and baseline_eta is not None:
                cell = _surface_cell(surface_cells, selected_c, baseline_eta)
                policies.append(
                    (
                        "baseline_eta",
                        baseline_eta,
                        None if cell is None else _number(cell, "loss.mean", "mean_loss"),
                        None if cell is not None else "baseline_eta_not_on_evaluated_grid",
                    )
                )
            exact = None if selected_c is None else _lookup_threshold(exact_rows, selected_c)
            for policy, aliases in (
                ("anchor_predicted_eta", ("anchor_predicted_eta",)),
                ("local_quadratic_eta", ("quadratic_eta_prediction.eta_quad",)),
            ):
                eta = None if exact is None else _number(exact, *aliases)
                cell = None if eta is None or selected_c is None else _surface_cell(surface_cells, selected_c, eta)
                policies.append(
                    (
                        policy,
                        eta,
                        None if cell is None else _number(cell, "loss.mean", "mean_loss"),
                        (
                            "prediction_missing"
                            if eta is None
                            else None if cell is not None else "predicted_eta_not_on_evaluated_grid"
                        ),
                    )
                )
            for policy, eta, loss, reason in policies:
                method_regrets.append(
                    {
                        **metric_context,
                        "method": method,
                        "repeat": repeat,
                        "selected_c": selected_c,
                        "eta_policy": policy,
                        "learning_rate": eta,
                        "expected_loss": loss,
                        "joint_minimum_expected_loss": joint_loss,
                        "loss_regret": None if loss is None or joint_loss is None else loss - joint_loss,
                        "valid": loss is not None,
                        "invalid_reason": reason,
                    }
                )

        # Sign-flip calibration and Cantelli coverage.
        empirical_flip_by_c: Dict[float, float] = {}
        for cell in surface_cells:
            threshold = _threshold(cell)
            empirical = _number(
                cell,
                "probability_noisy_aggregate_sign_flip",
                "empirical_sign_flip_probability",
            )
            if threshold is not None and empirical is not None:
                empirical_flip_by_c.setdefault(threshold, empirical)
        for exact in exact_rows:
            threshold = _threshold(exact)
            if threshold is None:
                continue
            empirical = _number(exact, "empirical_gaussian_sign_flip_probability")
            if empirical is None:
                empirical = _lookup_numeric_key(empirical_flip_by_c, threshold)
            gaussian = _number(exact, "exact_gaussian_sign_flip_probability")
            cantelli = _number(exact, "cantelli_fixed_upper_bound", "cantelli_bound_fixed")
            flip_calibration.append(
                {
                    **metric_context,
                    "threshold": threshold,
                    "empirical_flip_probability": empirical,
                    "exact_gaussian_flip_probability": gaussian,
                    "cantelli_upper_bound": cantelli,
                    "gaussian_calibration_error": (
                        None if empirical is None or gaussian is None else empirical - gaussian
                    ),
                    "gaussian_absolute_calibration_error": (
                        None if empirical is None or gaussian is None else abs(empirical - gaussian)
                    ),
                    "cantelli_covers_empirical": (
                        None if empirical is None or cantelli is None else empirical <= cantelli + 1e-12
                    ),
                    "cantelli_excess": (
                        None if empirical is None or cantelli is None else max(empirical - cantelli, 0.0)
                    ),
                    "same_sign_as_unclipped_realized_batch_mean": _value(
                        exact, "same_sign_as_unclipped_realized_batch_mean"
                    ),
                    "descent_sign_consistent_with_directional_derivative": _value(
                        exact, "descent_sign_consistent_with_directional_derivative"
                    ),
                    "empirical_best_eta_decreases_probe_loss": _value(
                        exact, "empirical_best_eta_decreases_probe_loss"
                    ),
                }
            )

        # Rho censoring from the report plus independently derived loss censoring.
        censoring = report.get("right_censoring")
        censoring = censoring if isinstance(censoring, Mapping) else {}
        observation = _number(censoring, "observation_threshold", "C_obs") or observation
        visible_losses = {
            threshold: loss
            for threshold, loss in loss_by_c.items()
            if observation is not None and threshold <= observation * (1.0 + 1e-12)
        }
        full_loss_c = min(loss_by_c, key=lambda value: (loss_by_c[value], value)) if loss_by_c else None
        restricted_loss_c = min(visible_losses, key=lambda value: (visible_losses[value], value)) if visible_losses else None
        full_loss = None if full_loss_c is None else loss_by_c[full_loss_c]
        restricted_loss = None if restricted_loss_c is None else visible_losses[restricted_loss_c]
        censoring_rows.append(
            {
                **metric_context,
                "observation_threshold": observation,
                "rho_full_optimum_beyond_window": _value(censoring, "full_optimum_beyond_window"),
                "rho_restricted_optimum_at_boundary": _value(censoring, "restricted_optimum_at_visible_right_boundary"),
                "rho_still_improving_at_boundary": _value(censoring, "objective_still_improving_at_right_boundary"),
                "rho_objective_regret_from_restriction": _number(censoring, "objective_regret_from_restriction"),
                "empirical_tail_mass": _number(censoring, "empirical_tail_mass"),
                "full_loss_optimum_c": full_loss_c,
                "restricted_loss_optimum_c": restricted_loss_c,
                "full_minimum_expected_loss": full_loss,
                "restricted_minimum_expected_loss": restricted_loss,
                "loss_regret_from_restriction": (
                    None if full_loss is None or restricted_loss is None else restricted_loss - full_loss
                ),
                "loss_full_optimum_beyond_window": (
                    None if full_loss_c is None or observation is None else full_loss_c > observation * (1.0 + 1e-12)
                ),
                "loss_restricted_optimum_at_boundary": (
                    None if restricted_loss_c is None or observation is None else _close(restricted_loss_c, observation)
                ),
            }
        )

        geometry = report.get("direction_geometry")
        if isinstance(geometry, Mapping):
            for path, finite, fit in _geometry_blocks(geometry):
                curvature = _number(fit, "directional_curvature")
                quadratic_rows.append(
                    {
                        **context,
                        "geometry_path": path,
                        "objective": _value(finite, "objective_name") or objective,
                        "step_mode": _value(finite, "step_mode") or mode,
                        "fit_valid": _value(fit, "valid"),
                        "fit_invalid_reason": _value(fit, "reason"),
                        "directional_curvature": curvature,
                        "positive_curvature": None if curvature is None else curvature > 0.0,
                        "r_squared": _number(fit, "r_squared"),
                        "maximum_absolute_residual": _number(fit, "max_abs_residual"),
                        "finite_difference_all_radii_invalid": _value(finite, "all_radii_invalid"),
                    }
                )

    tables = {
        "correlations": correlations,
        "learning_rate_errors": lr_errors,
        "moment_errors": moment_errors,
        "method_regrets": method_regrets,
        "selection_accuracy": selection_accuracy,
        "flip_calibration": flip_calibration,
        "right_censoring_metrics": censoring_rows,
        "quadratic_validity": quadratic_rows,
    }

    aggregate_rows: List[Dict[str, Any]] = []

    def add_descriptive(
        family: str,
        group: Mapping[str, Any],
        metric: str,
        values: Iterable[Any],
    ) -> None:
        aggregate_rows.append(
            {
                "metric_family": family,
                **dict(group),
                "metric": metric,
                **_descriptive(values),
            }
        )

    correlation_groups = sorted(
        {
            (row["comparison"], row["reconstruction_method"])
            for row in correlations
        }
    )
    for comparison, method in correlation_groups:
        selected = [
            row for row in correlations
            if row["comparison"] == comparison
            and row["reconstruction_method"] == method
        ]
        add_descriptive(
            "correlation",
            {"comparison": comparison, "method": method},
            "spearman_across_candidate_C",
            (row["spearman"] for row in selected),
        )

    for method in sorted({row["prediction_method"] for row in lr_errors}):
        selected = [row for row in lr_errors if row["prediction_method"] == method]
        valid = [row for row in selected if row["valid"]]
        predicted = [float(row["predicted_eta"]) for row in valid]
        empirical = [float(row["empirical_eta"]) for row in valid]
        aggregate_rows.append(
            {
                "metric_family": "learning_rate_prediction",
                "method": method,
                "metric": "validity_and_correlation",
                "count": len(selected),
                "valid_count": len(valid),
                "invalid_rate": None if not selected else 1.0 - len(valid) / len(selected),
                "sign_invalid_rate": None if not selected else sum(bool(row["sign_invalid"]) for row in selected) / len(selected),
                "edge_invalid_rate": None if not selected else sum(bool(row["empirical_optimum_at_grid_edge"]) for row in selected) / len(selected),
                "spearman_predicted_vs_empirical_eta": _spearman(predicted, empirical),
                "pearson_log_predicted_vs_log_empirical_eta": _pearson(
                    [math.log(value) for value in predicted],
                    [math.log(value) for value in empirical],
                ) if len(valid) >= 2 else None,
                "median_multiplicative_error": _median(
                    [float(row["multiplicative_error"]) for row in valid]
                ),
                "median_absolute_log_ratio": _median(
                    [float(row["absolute_log_ratio"]) for row in valid]
                ),
            }
        )

    for method, metric in sorted(
        {
            (row["reconstruction_method"], row["metric"])
            for row in moment_errors
        }
    ):
        selected = [
            row for row in moment_errors
            if row["reconstruction_method"] == method and row["metric"] == metric
        ]
        add_descriptive("moment_error", {"method": method}, f"{metric}.absolute_error", (row["absolute_error"] for row in selected))
        add_descriptive("moment_error", {"method": method}, f"{metric}.relative_error", (row["relative_error"] for row in selected))

    for method, policy in sorted(
        {(row["method"], row["eta_policy"]) for row in method_regrets}
    ):
        selected = [
            row for row in method_regrets
            if row["method"] == method and row["eta_policy"] == policy
        ]
        add_descriptive("method_regret", {"method": method, "eta_policy": policy}, "one_step_loss_regret", (row["loss_regret"] for row in selected))

    for method in sorted({row["method"] for row in selection_accuracy}):
        selected = [row for row in selection_accuracy if row["method"] == method]
        for metric in (
            "exact_grid_equality",
            "absolute_log_c_distance",
            "best_eta_loss_regret",
            "selected_c_in_epsilon_near_optimal_loss_set",
            "top_1_overlap",
            "top_3_overlap",
            "top_5_overlap",
        ):
            add_descriptive("selection_accuracy", {"method": method}, metric, (row[metric] for row in selected))

    add_descriptive("flip_calibration", {}, "gaussian_absolute_calibration_error", (row["gaussian_absolute_calibration_error"] for row in flip_calibration))
    add_descriptive("flip_calibration", {}, "gaussian_signed_calibration_error", (row["gaussian_calibration_error"] for row in flip_calibration))
    add_descriptive("flip_calibration", {}, "cantelli_empirical_coverage_rate", (row["cantelli_covers_empirical"] for row in flip_calibration))
    add_descriptive("right_censoring", {}, "rho_right_censoring_rate", (row["rho_full_optimum_beyond_window"] for row in censoring_rows))
    add_descriptive("right_censoring", {}, "loss_right_censoring_rate", (row["loss_full_optimum_beyond_window"] for row in censoring_rows))
    add_descriptive("right_censoring", {}, "loss_regret_from_restriction", (row["loss_regret_from_restriction"] for row in censoring_rows))
    add_descriptive("quadratic_validity", {}, "positive_curvature_fraction", (row["positive_curvature"] for row in quadratic_rows))
    add_descriptive("quadratic_validity", {}, "local_quadratic_r_squared", (row["r_squared"] for row in quadratic_rows))
    add_descriptive("quadratic_validity", {}, "maximum_absolute_residual", (row["maximum_absolute_residual"] for row in quadratic_rows))
    quadratic_eta_rows = [row for row in lr_errors if row["prediction_method"] == "local_quadratic"]
    add_descriptive("quadratic_validity", {}, "eta_quad_absolute_log_error", (row["absolute_log_ratio"] for row in quadratic_eta_rows))

    tables["aggregate_metrics"] = aggregate_rows
    summary = {
        "schema_version": 1,
        "scope": "dependent-checkpoint descriptive aggregation; no independent-run confidence claim",
        "table_rows": {name: len(rows) for name, rows in tables.items()},
        "aggregate_rows": aggregate_rows,
        "epsilon_near_optimal_definition": (
            "selected best-eta loss <= full-grid minimum + 1% * max(abs(minimum), 1e-12)"
        ),
        "moment_relative_error_definition": (
            "absolute error divided by abs(target); null when abs(target)<=1e-12"
        ),
        "noisy_interval_definition": (
            "plot bands are descriptive 2.5%/97.5% empirical quantiles over simulated releases"
        ),
    }
    return tables, summary


TRAJECTORY_METRIC_GROUP_FIELDS = (
    "objective",
    "step_mode",
    "comparison",
    "reconstruction_method",
    "method",
    "eta_policy",
    "prediction_method",
    "target_metric",
    "geometry_path",
)


def _build_trajectory_tables(
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Reduce repeated states before comparing independent trajectories.

    The reduction has three deliberately explicit levels:

    1. simulation repeats/candidate rows are reduced within a frozen state;
    2. dependent states receive equal weight within each training trajectory;
    3. only those one-row-per-trajectory values are summarized across runs.

    The final summaries are descriptive.  In particular, this helper never
    constructs a confidence interval or a p-value from four trajectories.
    """

    state_metrics: List[Dict[str, Any]] = []
    context_fields = COMMON_FIELDS + ("trajectory_identity_source",)

    def reduce_rows(
        source_rows: Sequence[Mapping[str, Any]],
        *,
        family: str,
        groups: Sequence[Tuple[str, str]],
        metrics: Sequence[Tuple[str, str]],
    ) -> None:
        grouped: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
        key_fields = context_fields + tuple(source for _output, source in groups)
        for row in source_rows:
            key = tuple(row.get(field) for field in key_fields)
            grouped.setdefault(key, []).append(row)
        for key, rows in grouped.items():
            base = dict(zip(context_fields, key[: len(context_fields)]))
            group_values = key[len(context_fields) :]
            base.update(
                {
                    output: value
                    for (output, _source), value in zip(groups, group_values)
                }
            )
            for metric_name, source_field in metrics:
                descriptive = _descriptive(row.get(source_field) for row in rows)
                state_metrics.append(
                    {
                        **base,
                        "metric_family": family,
                        "metric": metric_name,
                        "state_value": descriptive["mean"],
                        "within_state_observation_count": descriptive["count"],
                        "within_state_median": descriptive["median"],
                        "within_state_minimum": descriptive["minimum"],
                        "within_state_maximum": descriptive["maximum"],
                    }
                )

    reduce_rows(
        tables.get("correlations", []),
        family="correlation",
        groups=(
            ("objective", "objective"),
            ("step_mode", "step_mode"),
            ("comparison", "comparison"),
            ("reconstruction_method", "reconstruction_method"),
        ),
        metrics=(("spearman_across_candidate_C", "spearman"),),
    )
    reduce_rows(
        tables.get("learning_rate_errors", []),
        family="learning_rate_prediction",
        groups=(
            ("objective", "objective"),
            ("step_mode", "step_mode"),
            ("prediction_method", "prediction_method"),
        ),
        metrics=(
            ("valid_rate", "valid"),
            ("sign_invalid_rate", "sign_invalid"),
            ("edge_invalid_rate", "empirical_optimum_at_grid_edge"),
            ("multiplicative_error", "multiplicative_error"),
            ("absolute_log_ratio", "absolute_log_ratio"),
        ),
    )

    # Prediction correlation is defined within a state across candidate C.
    # Computing it here avoids the invalid alternative of correlating pooled
    # checkpoint rows as if they were independent observations.
    lr_rows = tables.get("learning_rate_errors", [])
    lr_groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    lr_key_fields = context_fields + (
        "objective",
        "step_mode",
        "prediction_method",
    )
    for row in lr_rows:
        lr_groups.setdefault(
            tuple(row.get(field) for field in lr_key_fields), []
        ).append(row)
    for key, rows in lr_groups.items():
        valid_pairs = [
            (float(row["predicted_eta"]), float(row["empirical_eta"]))
            for row in rows
            if row.get("valid") is True
            and _finite_number(row.get("predicted_eta")) is not None
            and _finite_number(row.get("empirical_eta")) is not None
            and float(row["predicted_eta"]) > 0.0
            and float(row["empirical_eta"]) > 0.0
        ]
        base = dict(zip(context_fields, key[: len(context_fields)]))
        base.update(
            dict(
                zip(
                    ("objective", "step_mode", "prediction_method"),
                    key[len(context_fields) :],
                )
            )
        )
        for metric, value in (
            (
                "spearman_predicted_vs_empirical_eta",
                _spearman(
                    [left for left, _right in valid_pairs],
                    [right for _left, right in valid_pairs],
                ),
            ),
            (
                "pearson_log_predicted_vs_log_empirical_eta",
                _pearson(
                    [math.log(left) for left, _right in valid_pairs],
                    [math.log(right) for _left, right in valid_pairs],
                ),
            ),
        ):
            state_metrics.append(
                {
                    **base,
                    "metric_family": "learning_rate_prediction",
                    "metric": metric,
                    "state_value": value,
                    "within_state_observation_count": len(valid_pairs),
                    "within_state_median": None,
                    "within_state_minimum": None,
                    "within_state_maximum": None,
                }
            )

    reduce_rows(
        tables.get("moment_errors", []),
        family="moment_error",
        groups=(
            ("objective", "objective"),
            ("step_mode", "step_mode"),
            ("reconstruction_method", "reconstruction_method"),
            ("target_metric", "metric"),
        ),
        metrics=(
            ("absolute_error", "absolute_error"),
            ("relative_error", "relative_error"),
        ),
    )
    reduce_rows(
        tables.get("method_regrets", []),
        family="method_regret",
        groups=(
            ("objective", "objective"),
            ("step_mode", "step_mode"),
            ("method", "method"),
            ("eta_policy", "eta_policy"),
        ),
        metrics=(
            ("one_step_loss_regret", "loss_regret"),
            ("valid_rate", "valid"),
        ),
    )
    reduce_rows(
        tables.get("selection_accuracy", []),
        family="selection_accuracy",
        groups=(
            ("objective", "objective"),
            ("step_mode", "step_mode"),
            ("method", "method"),
        ),
        metrics=tuple(
            (metric, metric)
            for metric in (
                "exact_grid_equality",
                "absolute_log_c_distance",
                "best_eta_loss_regret",
                "selected_c_in_epsilon_near_optimal_loss_set",
                "top_1_overlap",
                "top_3_overlap",
                "top_5_overlap",
            )
        ),
    )
    reduce_rows(
        tables.get("flip_calibration", []),
        family="flip_calibration",
        groups=(
            ("objective", "objective"),
            ("step_mode", "step_mode"),
        ),
        metrics=(
            ("gaussian_absolute_calibration_error", "gaussian_absolute_calibration_error"),
            ("gaussian_signed_calibration_error", "gaussian_calibration_error"),
            ("cantelli_empirical_coverage_rate", "cantelli_covers_empirical"),
        ),
    )
    reduce_rows(
        tables.get("right_censoring_metrics", []),
        family="right_censoring",
        groups=(
            ("objective", "objective"),
            ("step_mode", "step_mode"),
        ),
        metrics=(
            ("rho_right_censoring_rate", "rho_full_optimum_beyond_window"),
            ("loss_right_censoring_rate", "loss_full_optimum_beyond_window"),
            ("loss_regret_from_restriction", "loss_regret_from_restriction"),
        ),
    )
    reduce_rows(
        tables.get("quadratic_validity", []),
        family="quadratic_validity",
        groups=(
            ("objective", "objective"),
            ("step_mode", "step_mode"),
            ("geometry_path", "geometry_path"),
        ),
        metrics=(
            ("positive_curvature_fraction", "positive_curvature"),
            ("local_quadratic_r_squared", "r_squared"),
            ("maximum_absolute_residual", "maximum_absolute_residual"),
        ),
    )

    trajectory_metrics: List[Dict[str, Any]] = []
    trajectory_group_fields = (
        "run_id",
        "trajectory_id",
        "lane",
        "metric_family",
        *TRAJECTORY_METRIC_GROUP_FIELDS,
        "metric",
    )
    trajectory_groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for row in state_metrics:
        key = tuple(row.get(field) for field in trajectory_group_fields)
        trajectory_groups.setdefault(key, []).append(row)
    for key, rows in trajectory_groups.items():
        values = [row.get("state_value") for row in rows]
        descriptive = _descriptive(values)
        trajectory_metrics.append(
            {
                **dict(zip(trajectory_group_fields, key)),
                "trajectory_value": descriptive["mean"],
                "dependent_state_count": descriptive["count"],
                "scheduled_state_row_count": len(rows),
                "dependent_state_median": descriptive["median"],
                "dependent_state_minimum": descriptive["minimum"],
                "dependent_state_maximum": descriptive["maximum"],
                "state_weighting": "equal_weight_per_frozen_state",
            }
        )

    ensemble_metrics: List[Dict[str, Any]] = []
    ensemble_group_fields = (
        "metric_family",
        *TRAJECTORY_METRIC_GROUP_FIELDS,
        "metric",
    )
    ensemble_groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for row in trajectory_metrics:
        key = tuple(row.get(field) for field in ensemble_group_fields)
        ensemble_groups.setdefault(key, []).append(row)
    for key, rows in ensemble_groups.items():
        descriptive = _descriptive(row.get("trajectory_value") for row in rows)
        ensemble_metrics.append(
            {
                **dict(zip(ensemble_group_fields, key)),
                "independent_trajectory_count": descriptive["count"],
                "mean_across_trajectories": descriptive["mean"],
                "median_across_trajectories": descriptive["median"],
                "sample_std_across_trajectories": descriptive["sample_std"],
                "minimum_across_trajectories": descriptive["minimum"],
                "maximum_across_trajectories": descriptive["maximum"],
                "trajectory_values": [
                    {
                        "trajectory_id": row.get("trajectory_id"),
                        "lane": row.get("lane"),
                        "value": row.get("trajectory_value"),
                        "dependent_state_count": row.get("dependent_state_count"),
                    }
                    for row in sorted(
                        rows, key=lambda item: str(item.get("trajectory_id"))
                    )
                ],
                "inferential_status": (
                    "descriptive_only; no state-level pseudo-replication; "
                    "no confidence interval or hypothesis test"
                ),
            }
        )

    states_per_trajectory: Dict[str, int] = {}
    identity_sources: Dict[str, set[str]] = {}
    for row in state_metrics:
        trajectory_id = str(row.get("trajectory_id"))
        identity_sources.setdefault(trajectory_id, set()).add(
            str(row.get("trajectory_identity_source"))
        )
    state_sets: Dict[str, set[Any]] = {}
    for row in state_metrics:
        state_sets.setdefault(str(row.get("trajectory_id")), set()).add(
            row.get("state_step")
        )
    states_per_trajectory = {
        trajectory_id: len(states) for trajectory_id, states in state_sets.items()
    }
    trajectory_ids = sorted(states_per_trajectory)
    summary = {
        "schema_version": 1,
        "reduction_order": [
            "within_frozen_state_over_simulation_or_candidate_rows",
            "equal_weight_over_dependent_states_within_trajectory",
            "descriptive_summary_over_independent_trajectory_rows",
        ],
        "independent_scientific_unit": "randomized_training_trajectory",
        "independent_trajectory_count": len(trajectory_ids),
        "trajectory_ids": trajectory_ids,
        "states_per_trajectory": states_per_trajectory,
        "trajectory_identity_sources": {
            key: sorted(values) for key, values in identity_sources.items()
        },
        "state_metric_row_count": len(state_metrics),
        "trajectory_metric_row_count": len(trajectory_metrics),
        "ensemble_metric_row_count": len(ensemble_metrics),
        "inferential_scope": (
            "descriptive trajectory-level variability only; with n=4 in the "
            "full H200 design, no population confidence interval, p-value, or "
            "independent-state claim is made"
        ),
    }
    return {
        "trajectory_state_metrics": state_metrics,
        "trajectory_metrics": trajectory_metrics,
        "trajectory_ensemble_metrics": ensemble_metrics,
    }, summary


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return repr(value)
    if isinstance(value, (str, int)):
        return value
    return _strict_json_dumps(value)


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    preferred_fields: Sequence[str],
) -> None:
    fields = list(preferred_fields)
    discovered = sorted({str(key) for row in rows for key in row})
    fields.extend(field for field in discovered if field not in fields)
    if not fields:
        fields = ["no_rows"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key)) for key in fields})
    os.chmod(path, 0o600)


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write(_strict_json_dumps(value, pretty=True))
        handle.write("\n")
    os.chmod(path, 0o600)


def _sorted_xy(
    rows: Iterable[Mapping[str, Any]],
    x_aliases: Sequence[str],
    y_aliases: Sequence[str],
) -> Tuple[List[float], List[float]]:
    pairs = []
    for row in rows:
        x = _number(row, *x_aliases)
        y = _number(row, *y_aliases)
        if x is not None and y is not None:
            pairs.append((x, y))
    pairs.sort(key=lambda item: item[0])
    return [item[0] for item in pairs], [item[1] for item in pairs]


def _mean_xy_by_x(
    rows: Iterable[Mapping[str, Any]],
    x_aliases: Sequence[str],
    y_aliases: Sequence[str],
) -> Tuple[List[float], List[float]]:
    """Return descriptive per-x means without implying independent repeats."""

    grouped: Dict[float, List[float]] = {}
    for row in rows:
        x = _number(row, *x_aliases)
        y = _number(row, *y_aliases)
        if x is not None and y is not None:
            grouped.setdefault(x, []).append(y)
    x_values = sorted(grouped)
    return x_values, [math.fsum(grouped[x]) / len(grouped[x]) for x in x_values]


def _first_surface(
    records: Sequence[Mapping[str, Any]], issues: List[Dict[str, Any]]
) -> Optional[Tuple[Mapping[str, Any], str, str, Mapping[str, Any]]]:
    for record in records:
        entries = _surface_entries(record["report"], record["context"], issues)
        for objective, mode, surface in entries:
            if isinstance(surface.get("surface_summary"), list):
                return record, objective, mode, surface
    return None


def _save_figure(figure: Any, path: Path) -> None:
    figure.savefig(path, dpi=170, bbox_inches="tight")
    os.chmod(path, 0o600)


def _generate_plots(
    output_dir: Path,
    records: Sequence[Mapping[str, Any]],
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    issues: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Generate protocol figures P.1--P.8 and their exact plotting tables."""

    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("--plots requires matplotlib") from exc

    plots_dir = output_dir / "plots"
    data_dir = output_dir / "plot_data"
    plots_dir.mkdir(mode=0o700)
    data_dir.mkdir(mode=0o700)
    os.chmod(plots_dir, 0o700)
    os.chmod(data_dir, 0o700)
    manifest: List[Dict[str, Any]] = []

    def skipped(name: str, filename: str, reason: str) -> None:
        manifest.append(
            {
                "plot": name,
                "filename": f"plots/{filename}",
                "data_filename": None,
                "status": "skipped",
                "reason": reason,
            }
        )

    def saved(
        name: str,
        filename: str,
        data_filename: str,
        rows: Sequence[Mapping[str, Any]],
        semantics: Mapping[str, Any],
    ) -> None:
        _write_csv(
            data_dir / data_filename,
            rows,
            preferred_fields=COMMON_FIELDS
            + ("record_type", "threshold", "learning_rate", "series", "metric"),
        )
        manifest.append(
            {
                "plot": name,
                "filename": f"plots/{filename}",
                "data_filename": f"plot_data/{data_filename}",
                "status": "written",
                "reason": None,
                "semantics": dict(semantics),
            }
        )

    selected = _first_surface(records, issues)
    focus_record = selected[0] if selected is not None else records[0]
    focus_context = focus_record["context"]
    focus_report = focus_record["report"]
    focus_source = focus_context["source_index"]
    focus_objective = selected[1] if selected is not None else None
    focus_mode = selected[2] if selected is not None else None
    checkpoint = focus_report.get("checkpoint_context")
    checkpoint = checkpoint if isinstance(checkpoint, Mapping) else {}
    raw_section = focus_report.get("raw_exact")
    raw_section = raw_section if isinstance(raw_section, Mapping) else {}
    raw_exact_rows = [
        row for row in raw_section.get("rows", []) if isinstance(row, Mapping)
    ]
    exact_flat = [
        row
        for row in tables["reconstruction"]
        if row.get("source_index") == focus_source
        and row.get("reconstruction_section") == "raw_exact"
    ]
    focus_per_c = [
        row
        for row in tables["per_c"]
        if row.get("source_index") == focus_source
        and (focus_objective is None or row.get("objective") == focus_objective)
        and (focus_mode is None or row.get("step_mode") == focus_mode)
    ]

    # P.1: heatmap with C on x, eta on y, and all required overlays.
    name, filename, data_filename = (
        "loss_heatmap",
        "01_loss_heatmap.png",
        "01_loss_heatmap.csv",
    )
    if selected is None:
        skipped(name, filename, "no valid loss surface summary")
    else:
        record, objective, mode, surface = selected
        cells = [
            row
            for row in surface.get("surface_summary", [])
            if isinstance(row, Mapping)
        ]
        cs = sorted(
            {value for row in cells if (value := _threshold(row)) is not None}
        )
        etas = sorted(
            {
                value
                for row in cells
                if (value := _number(row, "learning_rate", "eta")) is not None
            }
        )
        values = {
            (threshold, eta): loss
            for row in cells
            if (threshold := _threshold(row)) is not None
            and (eta := _number(row, "learning_rate", "eta")) is not None
            and (loss := _number(row, "loss.mean", "mean_loss")) is not None
        }
        if not cs or not etas or not values:
            skipped(name, filename, "surface lacks finite C, eta, and mean loss")
        else:
            plot_rows: List[Dict[str, Any]] = [
                {
                    **record["context"],
                    "record_type": "surface_cell",
                    "threshold": threshold,
                    "learning_rate": eta,
                    "mean_loss": loss,
                }
                for (threshold, eta), loss in sorted(values.items())
            ]
            selection = focus_report.get("selection_summary")
            selection = selection if isinstance(selection, Mapping) else {}
            rho_c = _number(selection, "raw_exact_rho_fixed_optimum")
            if rho_c is None:
                rho_candidates = [
                    (_threshold(row), _number(row, "rho_fixed_actual"))
                    for row in raw_exact_rows
                ]
                rho_candidates = [
                    (c, rho)
                    for c, rho in rho_candidates
                    if c is not None and rho is not None
                ]
                rho_c = (
                    None
                    if not rho_candidates
                    else max(rho_candidates, key=lambda pair: (pair[1], -pair[0]))[0]
                )
            rho_row = (
                None if rho_c is None else _lookup_threshold(raw_exact_rows, rho_c)
            )
            joint = surface.get("empirical_joint_optimum")
            joint = joint if isinstance(joint, Mapping) else {}
            overlays = [
                (
                    "baseline pair",
                    _number(
                        checkpoint,
                        "observation_threshold_C_obs",
                        "observation_threshold",
                    ),
                    _number(checkpoint, "anchor_learning_rate", "learning_rate"),
                    "o",
                    "white",
                ),
                (
                    "empirical loss optimum",
                    _threshold(joint),
                    _number(joint, "learning_rate", "eta"),
                    "*",
                    "tab:red",
                ),
                (
                    "anchor eta at rho C",
                    rho_c,
                    None
                    if rho_row is None
                    else _number(rho_row, "anchor_predicted_eta"),
                    "s",
                    "tab:orange",
                ),
                (
                    "quadratic eta at rho C",
                    rho_c,
                    None
                    if rho_row is None
                    else _number(rho_row, "quadratic_eta_prediction.eta_quad"),
                    "D",
                    "tab:purple",
                ),
            ]
            for overlay, threshold, eta, _marker, _color in overlays:
                if threshold is not None and eta is not None:
                    plot_rows.append(
                        {
                            **record["context"],
                            "record_type": "overlay",
                            "overlay_name": overlay,
                            "threshold": threshold,
                            "learning_rate": eta,
                            "mean_loss": None,
                        }
                    )
            if rho_c is not None:
                plot_rows.append(
                    {
                        **record["context"],
                        "record_type": "overlay_vertical",
                        "overlay_name": "exact rho-selected C",
                        "threshold": rho_c,
                        "learning_rate": None,
                        "mean_loss": None,
                    }
                )
            matrix = [
                [values.get((threshold, eta), math.nan) for threshold in cs]
                for eta in etas
            ]
            fig, ax = plt.subplots(figsize=(8.0, 5.6))
            image = ax.pcolormesh(cs, etas, matrix, shading="nearest")
            fig.colorbar(image, ax=ax, label="mean one-step evaluation loss")
            if rho_c is not None:
                ax.axvline(
                    rho_c,
                    linestyle="--",
                    linewidth=1.2,
                    color="tab:blue",
                    label="exact rho-selected C",
                )
            for overlay, threshold, eta, marker, color in overlays:
                if threshold is None or eta is None:
                    continue
                ax.scatter(
                    [threshold],
                    [eta],
                    marker=marker,
                    color=color,
                    edgecolor="black",
                    linewidth=0.6,
                    s=75,
                    label=overlay,
                    zorder=4,
                )
            ax.set_xlabel("clipping threshold C")
            ax.set_ylabel("learning rate eta")
            ax.set_title(
                f"Mean one-step loss: {record['context']['checkpoint_id']} / "
                f"{objective} / {mode}"
            )
            ax.legend(loc="best", fontsize=7)
            _save_figure(fig, plots_dir / filename)
            plt.close(fig)
            saved(
                name,
                filename,
                data_filename,
                plot_rows,
                {
                    "x_axis": "clipping threshold C",
                    "y_axis": "learning rate eta",
                    "color": "mean one-step evaluation loss",
                    "required_overlays": [
                        "baseline pair",
                        "empirical loss optimum",
                        "exact rho-selected C",
                        "anchor eta at rho C",
                        "quadratic eta at rho C",
                    ],
                },
            )

    # P.2: exact mean, second moment, both Q curves, and both rho curves.
    name, filename, data_filename = (
        "moment_curves",
        "02_moment_curves.png",
        "02_moment_curves.csv",
    )
    curve_specs = (
        (
            "clipped mean",
            ("clipped_mean_empirical_B", "aggregate_mean_sum_over_B0"),
            "moment",
        ),
        (
            "clipped second moment",
            ("clipped_second_moment_empirical_B",),
            "moment",
        ),
        ("Q fixed", ("Q_fixed_actual",), "Q"),
        ("Q iid fixed-B proxy", ("Q_iid_fixed_B_proxy",), "Q"),
        ("rho fixed", ("rho_fixed_actual",), "rho"),
        ("rho iid fixed-B proxy", ("rho_iid_fixed_B_proxy",), "rho"),
    )
    moment_rows: List[Dict[str, Any]] = []
    for label, aliases, panel in curve_specs:
        x, y = _sorted_xy(exact_flat, ("threshold",), aliases)
        for threshold, value in zip(x, y):
            moment_rows.append(
                {
                    **focus_context,
                    "record_type": "curve",
                    "panel": panel,
                    "series": label,
                    "threshold": threshold,
                    "value": value,
                }
            )
    if not moment_rows:
        skipped(name, filename, "raw exact moment rows are unavailable")
    else:
        fig, axes = plt.subplots(3, 1, figsize=(7.6, 9.0), sharex=True)
        for panel, axis in zip(("moment", "Q", "rho"), axes):
            panel_rows = [row for row in moment_rows if row["panel"] == panel]
            for series in sorted({str(row["series"]) for row in panel_rows}):
                rows = sorted(
                    [row for row in panel_rows if row["series"] == series],
                    key=lambda row: float(row["threshold"]),
                )
                axis.plot(
                    [float(row["threshold"]) for row in rows],
                    [float(row["value"]) for row in rows],
                    marker="o",
                    label=series,
                )
            axis.set_ylabel(panel)
            if axis.lines:
                axis.legend(fontsize=8)
        axes[-1].set_xlabel("clipping threshold C")
        fig.suptitle("Exact scalar moment, Q, and reliability curves")
        _save_figure(fig, plots_dir / filename)
        plt.close(fig)
        saved(
            name,
            filename,
            data_filename,
            moment_rows,
            {
                "x_axis": "clipping threshold C",
                "series": [spec[0] for spec in curve_specs],
                "iid_semantics": "fixed-realized-B analytical proxy, not exact Poisson",
            },
        )

    # P.3: exact versus reconstructed moments/Q/rho with release quantiles.
    name, filename, data_filename = (
        "exact_vs_reconstructed",
        "03_exact_vs_reconstructed.png",
        "03_exact_vs_reconstructed.csv",
    )
    error_rows = [
        row
        for row in tables["moment_errors"]
        if row.get("source_index") == focus_source
    ]
    metric_panels = {
        "clipped_mean_empirical_B": "clipped mean",
        "clipped_mean_sum_over_B0": "clipped mean",
        "clipped_second_moment_empirical_B": "clipped second moment",
        "clipped_second_moment_sum_over_B0": "clipped second moment",
        "Q_fixed": "Q fixed",
        "rho_fixed": "rho fixed",
    }
    ratio_groups: Dict[Tuple[str, str, float], List[Tuple[float, float, float]]] = {}
    for row in error_rows:
        metric = row.get("metric")
        panel = metric_panels.get(str(metric))
        method = row.get("reconstruction_method")
        threshold = _number(row, "threshold")
        target = _number(row, "target")
        estimate = _number(row, "estimate")
        if (
            panel is None
            or not isinstance(method, str)
            or threshold is None
            or target is None
            or estimate is None
            or abs(target) <= 1e-12
        ):
            continue
        ratio_groups.setdefault((panel, method, threshold), []).append(
            (estimate / target, estimate, target)
        )
    reconstruction_rows: List[Dict[str, Any]] = []
    for (panel, method, threshold), values in sorted(ratio_groups.items()):
        ratios = [value[0] for value in values]
        reconstruction_rows.append(
            {
                **focus_context,
                "record_type": "reconstruction_ratio",
                "metric": panel,
                "series": method,
                "threshold": threshold,
                "estimate_over_exact_mean": math.fsum(ratios) / len(ratios),
                "interval_lower": _quantile(ratios, 0.025),
                "interval_upper": _quantile(ratios, 0.975),
                "repeat_count": len(ratios),
                "estimate_mean": math.fsum(value[1] for value in values) / len(values),
                "exact_target": values[0][2],
                "interval_semantics": (
                    "descriptive empirical 2.5/97.5 release quantiles"
                    if len(ratios) > 1
                    else "point value"
                ),
            }
        )
    if not reconstruction_rows:
        skipped(name, filename, "no matched exact/reconstruction moment errors")
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.8), sharex=True)
        for panel, axis in zip(
            ("clipped mean", "clipped second moment", "Q fixed", "rho fixed"),
            axes.flat,
        ):
            panel_rows = [row for row in reconstruction_rows if row["metric"] == panel]
            axis.axhline(1.0, color="black", linewidth=0.8, label="raw exact")
            for method in sorted({str(row["series"]) for row in panel_rows}):
                rows = sorted(
                    [row for row in panel_rows if row["series"] == method],
                    key=lambda row: float(row["threshold"]),
                )
                x = [float(row["threshold"]) for row in rows]
                y = [float(row["estimate_over_exact_mean"]) for row in rows]
                lower = [float(row["interval_lower"]) for row in rows]
                upper = [float(row["interval_upper"]) for row in rows]
                axis.plot(x, y, marker="o", label=method)
                if any(not _close(low, high) for low, high in zip(lower, upper)):
                    axis.fill_between(x, lower, upper, alpha=0.14)
            axis.set_title(panel)
            axis.set_ylabel("estimate / exact")
            axis.set_xlabel("clipping threshold C")
            if axis.lines:
                axis.legend(fontsize=6)
        fig.suptitle("Exact versus Signed-SlaClip reconstruction")
        _save_figure(fig, plots_dir / filename)
        plt.close(fig)
        saved(
            name,
            filename,
            data_filename,
            reconstruction_rows,
            {
                "x_axis": "clipping threshold C",
                "y_axis": "estimate divided by exact target in matching normalization",
                "panels": [
                    "clipped mean",
                    "clipped second moment",
                    "Q fixed",
                    "rho fixed",
                ],
                "intervals": (
                    "descriptive 2.5%/97.5% empirical quantiles over simulated releases; "
                    "not confidence intervals across checkpoints"
                ),
            },
        )

    # P.4: empirical eta*(C) and all available relative predictions.
    name, filename, data_filename = (
        "eta_empirical_vs_predicted",
        "04_eta_empirical_vs_predicted.png",
        "04_eta_empirical_vs_predicted.csv",
    )
    observation = _number(
        checkpoint, "observation_threshold_C_obs", "observation_threshold"
    )
    anchor_eta = _number(checkpoint, "anchor_learning_rate", "learning_rate")
    eta_rows: List[Dict[str, Any]] = []
    eta_specs = (
        ("empirical eta*", ("empirical_optimum.learning_rate",)),
        (
            "baseline-C anchor prediction",
            ("raw_exact.anchor_predicted_eta",),
        ),
        (
            "0.5C anchor prediction",
            ("raw_exact.anchor_sensitivity.half_C_obs.predicted_eta",),
        ),
        (
            "2C anchor prediction",
            ("raw_exact.anchor_sensitivity.double_C_obs.predicted_eta",),
        ),
        (
            "local quadratic prediction",
            ("raw_exact.quadratic_eta_prediction.eta_quad",),
        ),
    )
    for row in focus_per_c:
        threshold = _threshold(row)
        if threshold is None:
            continue
        for series, aliases in eta_specs:
            eta = _number(row, *aliases)
            if eta is None:
                continue
            eta_rows.append(
                {
                    **focus_context,
                    "record_type": "eta_curve",
                    "series": series,
                    "threshold": threshold,
                    "learning_rate": eta,
                    "relative_threshold": (
                        None if observation is None else threshold / observation
                    ),
                    "relative_learning_rate": (
                        None if anchor_eta is None else eta / anchor_eta
                    ),
                }
            )
    if not eta_rows:
        skipped(name, filename, "no empirical or predicted eta curves")
    else:
        relative = observation is not None and anchor_eta is not None
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        for series in sorted({str(row["series"]) for row in eta_rows}):
            rows = sorted(
                [row for row in eta_rows if row["series"] == series],
                key=lambda row: float(row["threshold"]),
            )
            ax.plot(
                [
                    float(row["relative_threshold"] if relative else row["threshold"])
                    for row in rows
                ],
                [
                    float(
                        row["relative_learning_rate"]
                        if relative
                        else row["learning_rate"]
                    )
                    for row in rows
                ],
                marker="o",
                label=series,
            )
        ax.set_xlabel("C / C_anchor" if relative else "clipping threshold C")
        ax.set_ylabel("eta / eta_anchor" if relative else "learning rate eta")
        ax.set_title("Empirical eta*(C) versus predicted relative eta curves")
        ax.legend(fontsize=7)
        _save_figure(fig, plots_dir / filename)
        plt.close(fig)
        saved(
            name,
            filename,
            data_filename,
            eta_rows,
            {
                "x_axis": "C/C_anchor when available, otherwise C",
                "y_axis": "eta/eta_anchor when available, otherwise eta",
                "series": sorted({str(row["series"]) for row in eta_rows}),
            },
        )

    # P.5: rho/loss scatter over every supplied checkpoint.
    name, filename, data_filename = (
        "rho_vs_optimized_loss",
        "05_rho_vs_optimized_loss.png",
        "05_rho_vs_optimized_loss.csv",
    )
    scatter_rows: List[Dict[str, Any]] = []
    for row in tables["per_c"]:
        threshold = _threshold(row)
        loss = _number(row, "empirical_optimum.mean_loss", "surface_cell.loss.mean")
        if threshold is None or loss is None:
            continue
        for series, aliases in (
            ("rho_fixed", ("raw_exact.rho_fixed_actual",)),
            ("rho_iid_fixed_B_proxy", ("raw_exact.rho_iid_fixed_B_proxy",)),
        ):
            rho = _number(row, *aliases)
            if rho is not None:
                scatter_rows.append(
                    {
                        **{key: row.get(key) for key in COMMON_FIELDS},
                        "record_type": "scatter_point",
                        "series": series,
                        "threshold": threshold,
                        "rho": rho,
                        "eta_optimized_mean_loss": loss,
                    }
                )
    if not scatter_rows:
        skipped(name, filename, "no matched rho and eta-optimized losses")
    else:
        fig, ax = plt.subplots(figsize=(7.8, 5.4))
        for series, marker in (
            ("rho_fixed", "o"),
            ("rho_iid_fixed_B_proxy", "^"),
        ):
            rows = [row for row in scatter_rows if row["series"] == series]
            if rows:
                ax.scatter(
                    [float(row["rho"]) for row in rows],
                    [float(row["eta_optimized_mean_loss"]) for row in rows],
                    marker=marker,
                    label=series,
                    alpha=0.8,
                )
        ax.set_xlabel("rho")
        ax.set_ylabel("minimum mean loss over evaluated eta")
        ax.set_title("Rho versus optimized one-step loss across checkpoints")
        ax.legend(fontsize=8)
        _save_figure(fig, plots_dir / filename)
        plt.close(fig)
        saved(
            name,
            filename,
            data_filename,
            scatter_rows,
            {
                "scope": "all supplied dependent checkpoints",
                "x_axis": "rho_fixed and fixed-B rho_iid proxy",
                "y_axis": "eta-optimized mean one-step loss",
            },
        )

    # P.6: empirical, exact Gaussian, Cantelli, and calibration residual.
    name, filename, data_filename = (
        "sign_flip",
        "06_sign_flip.png",
        "06_sign_flip.csv",
    )
    flip_rows = sorted(
        [
            row
            for row in tables["flip_calibration"]
            if row.get("source_index") == focus_source
        ],
        key=lambda row: float(row["threshold"]),
    )
    if not flip_rows:
        skipped(name, filename, "no sign-flip calibration rows")
    else:
        fig, axes = plt.subplots(2, 1, figsize=(7.4, 7.2), sharex=True)
        for label, field in (
            ("empirical", "empirical_flip_probability"),
            ("exact Gaussian", "exact_gaussian_flip_probability"),
            ("Cantelli upper bound", "cantelli_upper_bound"),
        ):
            rows = [row for row in flip_rows if _finite_number(row.get(field)) is not None]
            if rows:
                axes[0].plot(
                    [float(row["threshold"]) for row in rows],
                    [float(row[field]) for row in rows],
                    marker="o",
                    label=label,
                )
        residual = [
            row
            for row in flip_rows
            if _finite_number(row.get("gaussian_calibration_error")) is not None
        ]
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        if residual:
            axes[1].plot(
                [float(row["threshold"]) for row in residual],
                [float(row["gaussian_calibration_error"]) for row in residual],
                marker="o",
                label="empirical - exact Gaussian",
            )
        axes[0].set_ylabel("flip probability / bound")
        axes[0].set_ylim(bottom=0.0)
        axes[0].legend(fontsize=8)
        axes[1].set_xlabel("clipping threshold C")
        axes[1].set_ylabel("calibration error")
        if residual:
            axes[1].legend(fontsize=8)
        fig.suptitle("Noisy direction sign reliability and calibration")
        _save_figure(fig, plots_dir / filename)
        plt.close(fig)
        saved(
            name,
            filename,
            data_filename,
            flip_rows,
            {
                "curves": ["empirical", "exact Gaussian", "Cantelli upper bound"],
                "calibration_residual": "empirical minus exact Gaussian",
                "coverage": "cantelli_covers_empirical",
            },
        )

    # P.7: full rho curve and C<=C_obs visible portion with restriction regret.
    name, filename, data_filename = (
        "right_censoring",
        "07_right_censoring.png",
        "07_right_censoring.csv",
    )
    censor_candidates = [
        row
        for row in tables["right_censoring_metrics"]
        if row.get("source_index") == focus_source
    ]
    censor = censor_candidates[0] if censor_candidates else None
    observation = None if censor is None else _number(censor, "observation_threshold")
    rho_rows = [
        {
            **focus_context,
            "record_type": "rho_curve",
            "threshold": threshold,
            "rho_fixed": rho,
            "inside_visible_window": (
                None
                if observation is None
                else threshold <= observation * (1.0 + 1e-12)
            ),
        }
        for row in exact_flat
        if (threshold := _threshold(row)) is not None
        and (rho := _number(row, "rho_fixed_actual")) is not None
    ]
    rho_rows.sort(key=lambda row: float(row["threshold"]))
    if observation is None or not rho_rows:
        skipped(name, filename, "right-censoring curve or C_obs is unavailable")
    else:
        visible = [row for row in rho_rows if row["inside_visible_window"]]
        full_best = max(
            rho_rows,
            key=lambda row: (float(row["rho_fixed"]), -float(row["threshold"])),
        )
        restricted_best = (
            None
            if not visible
            else max(
                visible,
                key=lambda row: (
                    float(row["rho_fixed"]),
                    -float(row["threshold"]),
                ),
            )
        )
        data_rows = list(rho_rows)
        for kind, row in (
            ("full rho optimum", full_best),
            ("restricted rho optimum", restricted_best),
        ):
            if row is not None:
                data_rows.append(
                    {
                        **focus_context,
                        "record_type": "optimum",
                        "optimum_kind": kind,
                        "threshold": row["threshold"],
                        "rho_fixed": row["rho_fixed"],
                    }
                )
        data_rows.append({**dict(censor), "record_type": "censoring_summary"})
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        ax.plot(
            [float(row["threshold"]) for row in rho_rows],
            [float(row["rho_fixed"]) for row in rho_rows],
            color="0.55",
            marker="o",
            label="full raw-oracle rho",
        )
        if visible:
            ax.plot(
                [float(row["threshold"]) for row in visible],
                [float(row["rho_fixed"]) for row in visible],
                color="tab:green",
                marker="o",
                linewidth=2.4,
                label="Signed-SlaClip-visible rho",
            )
        ax.axvline(observation, color="tab:red", linestyle="--", label="C_obs")
        ax.scatter(
            [float(full_best["threshold"])],
            [float(full_best["rho_fixed"])],
            marker="*",
            s=95,
            label="full rho optimum",
        )
        if restricted_best is not None:
            ax.scatter(
                [float(restricted_best["threshold"])],
                [float(restricted_best["rho_fixed"])],
                marker="s",
                s=55,
                label="restricted rho optimum",
            )
        rho_regret = _number(censor, "rho_objective_regret_from_restriction")
        loss_regret = _number(censor, "loss_regret_from_restriction")
        ax.set_xlabel("clipping threshold C")
        ax.set_ylabel("rho_fixed")
        ax.set_title(
            "Right censoring: "
            f"rho regret={rho_regret if rho_regret is not None else 'NA'}, "
            f"loss regret={loss_regret if loss_regret is not None else 'NA'}"
        )
        ax.legend(fontsize=7)
        _save_figure(fig, plots_dir / filename)
        plt.close(fig)
        saved(
            name,
            filename,
            data_filename,
            data_rows,
            {
                "full_curve": "raw exact rho_fixed",
                "visible_curve": "C<=C_obs",
                "regrets": [
                    "rho objective restriction regret",
                    "eta-optimized one-step loss restriction regret",
                ],
            },
        )

    # P.8: dependent early/middle/late checkpoint summary.
    name, filename, data_filename = (
        "checkpoint_summary",
        "08_checkpoint_summary.png",
        "08_checkpoint_summary.csv",
    )
    ordered_contexts = sorted(
        [record["context"] for record in records],
        key=lambda row: (
            _finite_number(row.get("state_step"))
            if _finite_number(row.get("state_step")) is not None
            else float(row["source_index"])
        ),
    )
    checkpoint_rows: List[Dict[str, Any]] = []
    for index, context in enumerate(ordered_contexts):
        source = context["source_index"]
        selections = [
            row
            for row in tables["selection_accuracy"]
            if row.get("source_index") == source and row.get("repeat") is None
        ]
        correlations = [
            row
            for row in tables["correlations"]
            if row.get("source_index") == source
        ]
        flips = [
            row
            for row in tables["flip_calibration"]
            if row.get("source_index") == source
        ]
        censoring = [
            row
            for row in tables["right_censoring_metrics"]
            if row.get("source_index") == source
        ]

        def selection_value(method: str, field: str) -> Optional[float]:
            rows = [row for row in selections if row.get("method") == method]
            return None if not rows else _number(rows[0], field)

        def correlation_value(comparison: str) -> Optional[float]:
            values = [
                _number(row, "spearman")
                for row in correlations
                if row.get("comparison") == comparison
                and row.get("reconstruction_method") == "raw_exact"
            ]
            values = [value for value in values if value is not None]
            return values[0] if values else None

        checkpoint_rows.append(
            {
                **context,
                "record_type": "checkpoint_summary",
                "stage_label": (
                    "early"
                    if index == 0
                    else "late"
                    if index == len(ordered_contexts) - 1
                    else "middle"
                ),
                "raw_rho_fixed_selected_c": selection_value(
                    "raw_exact_rho_fixed", "selected_c"
                ),
                "raw_rho_iid_selected_c": selection_value(
                    "raw_exact_rho_iid", "selected_c"
                ),
                "empirical_loss_optimal_c": selection_value(
                    "empirical_joint_loss", "selected_c"
                ),
                "rho_fixed_spearman": correlation_value(
                    "rho_fixed_vs_negative_eta_optimized_loss"
                ),
                "rho_iid_spearman": correlation_value(
                    "rho_iid_vs_negative_eta_optimized_loss"
                ),
                "rho_fixed_best_eta_loss_regret": selection_value(
                    "raw_exact_rho_fixed", "best_eta_loss_regret"
                ),
                "flip_gaussian_mean_absolute_calibration_error": _descriptive(
                    row.get("gaussian_absolute_calibration_error") for row in flips
                )["mean"],
                "loss_right_censored": (
                    None
                    if not censoring
                    else _value(censoring[0], "loss_full_optimum_beyond_window")
                ),
            }
        )
    if not checkpoint_rows:
        skipped(name, filename, "no checkpoint summaries")
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.8), sharex=True)
        steps = [
            float(row["state_step"])
            if _finite_number(row.get("state_step")) is not None
            else float(index)
            for index, row in enumerate(checkpoint_rows)
        ]
        for label, field in (
            ("rho_fixed selected C", "raw_rho_fixed_selected_c"),
            ("rho_iid selected C", "raw_rho_iid_selected_c"),
            ("empirical loss-optimal C", "empirical_loss_optimal_c"),
        ):
            points = [
                (step, value)
                for step, row in zip(steps, checkpoint_rows)
                if (value := _number(row, field)) is not None
            ]
            if points:
                axes[0, 0].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    label=label,
                )
        for label, field in (
            ("rho_fixed", "rho_fixed_spearman"),
            ("rho_iid", "rho_iid_spearman"),
        ):
            points = [
                (step, value)
                for step, row in zip(steps, checkpoint_rows)
                if (value := _number(row, field)) is not None
            ]
            if points:
                axes[0, 1].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    label=label,
                )
        regret = [
            (step, value)
            for step, row in zip(steps, checkpoint_rows)
            if (value := _number(row, "rho_fixed_best_eta_loss_regret"))
            is not None
        ]
        if regret:
            axes[1, 0].plot(
                [point[0] for point in regret],
                [point[1] for point in regret],
                marker="o",
                label="rho_fixed selected-C regret",
            )
        calibration = [
            (step, value)
            for step, row in zip(steps, checkpoint_rows)
            if (
                value := _number(
                    row, "flip_gaussian_mean_absolute_calibration_error"
                )
            )
            is not None
        ]
        if calibration:
            axes[1, 1].plot(
                [point[0] for point in calibration],
                [point[1] for point in calibration],
                marker="o",
                label="flip calibration MAE",
            )
        for step, row in zip(steps, checkpoint_rows):
            if row.get("loss_right_censored") is True:
                axes[1, 1].axvline(step, color="tab:red", alpha=0.25)
        axes[0, 0].set_ylabel("selected C")
        axes[0, 1].set_ylabel("Spearman")
        axes[1, 0].set_ylabel("one-step loss regret")
        axes[1, 1].set_ylabel("flip calibration MAE")
        for axis in axes.flat:
            axis.set_xlabel("state step")
            if axis.lines:
                axis.legend(fontsize=7)
        fig.suptitle("Early/middle/late Signed-SlaClip feasibility summary")
        _save_figure(fig, plots_dir / filename)
        plt.close(fig)
        saved(
            name,
            filename,
            data_filename,
            checkpoint_rows,
            {
                "scope": "all supplied dependent checkpoints labelled early/middle/late",
                "panels": [
                    "selected C",
                    "rho/loss Spearman",
                    "selected-C loss regret",
                    "flip calibration with censoring markers",
                ],
            },
        )

    return manifest


def _safe_publish(staging: Path, output_dir: Path, *, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"output directory already exists; pass --overwrite to replace it: {output_dir}"
            )
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise ValueError("refusing to overwrite a symlink or non-directory output")
        backup = output_dir.parent / f".{output_dir.name}.backup-{os.getpid()}"
        if backup.exists():
            raise FileExistsError(f"temporary backup path already exists: {backup}")
        output_dir.rename(backup)
        try:
            staging.rename(output_dir)
        except Exception:
            backup.rename(output_dir)
            raise
        shutil.rmtree(backup)
    else:
        staging.rename(output_dir)


def analyze(
    sources: Sequence[Path],
    output_dir: Path,
    *,
    plots: bool = False,
    overwrite: bool = False,
) -> Mapping[str, Any]:
    """Analyze reports and atomically publish owner-only tabular artifacts."""

    if not sources:
        raise ValueError("at least one report or snapshot directory is required")
    report_paths = [_resolve_report_path(Path(source)) for source in sources]
    if len(set(report_paths)) != len(report_paths):
        raise ValueError("the same report was supplied more than once")

    output_dir = output_dir.expanduser().resolve()
    if output_dir == Path(output_dir.anchor):
        raise ValueError("refusing to use a filesystem root as output directory")
    for report_path in report_paths:
        try:
            report_path.relative_to(output_dir)
        except ValueError:
            pass
        else:
            raise ValueError("output directory may not contain an input report")
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"output directory already exists; pass --overwrite to replace it: {output_dir}"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    for source_index, report_path in enumerate(report_paths):
        report = _load_strict_json(report_path)
        context = _checkpoint_context(report, report_path, source_index)
        for section in EXPECTED_SECTIONS:
            if section not in report:
                # Section-specific extractors also provide richer messages.
                continue
        records.append(
            {
                "report": report,
                "context": context,
                "sha256": _sha256_file(report_path),
            }
        )
    _validate_trajectory_contexts(records)

    loss_rows = _loss_replicate_rows(records, issues)
    reconstruction_rows, reconstruction_by_source = _reconstruction_rows(records, issues)
    per_c_rows = _per_c_rows(records, reconstruction_by_source, issues)
    geometry_rows = _direction_geometry_rows(records, issues)
    checkpoint_rows = _checkpoint_summary_rows(
        records, reconstruction_by_source, issues
    )
    tables = {
        "loss_replicates": loss_rows,
        "per_c": per_c_rows,
        "reconstruction": reconstruction_rows,
        "checkpoint_summary": checkpoint_rows,
        "direction_geometry": geometry_rows,
    }
    scientific_tables, scientific_summary = _build_scientific_tables(
        records, reconstruction_by_source
    )
    tables.update(scientific_tables)
    trajectory_tables, trajectory_summary = _build_trajectory_tables(tables)
    tables.update(trajectory_tables)

    old_umask = os.umask(0o077)
    staging: Optional[Path] = None
    try:
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}.staging-", dir=str(output_dir.parent)
            )
        )
        os.chmod(staging, 0o700)
        _write_csv(
            staging / "loss_replicates.csv",
            loss_rows,
            preferred_fields=COMMON_FIELDS + ("objective", "step_mode", "threshold", "learning_rate"),
        )
        _write_csv(
            staging / "per_c.csv",
            per_c_rows,
            preferred_fields=COMMON_FIELDS + ("objective", "step_mode", "threshold"),
        )
        _write_csv(
            staging / "reconstruction.csv",
            reconstruction_rows,
            preferred_fields=COMMON_FIELDS
            + (
                "reconstruction_section",
                "reconstruction_level",
                "row_index",
                "threshold",
            ),
        )
        _write_csv(
            staging / "checkpoint_summary.csv",
            checkpoint_rows,
            preferred_fields=COMMON_FIELDS,
        )
        _write_csv(
            staging / "direction_geometry.csv",
            geometry_rows,
            preferred_fields=COMMON_FIELDS + ("geometry_path", "geometry_row_index"),
        )
        scientific_csv_fields = {
            "correlations": COMMON_FIELDS
            + ("objective", "step_mode", "comparison", "reconstruction_method", "repeat"),
            "learning_rate_errors": COMMON_FIELDS
            + ("objective", "step_mode", "threshold", "prediction_method"),
            "moment_errors": COMMON_FIELDS
            + ("objective", "step_mode", "threshold", "reconstruction_method", "metric", "repeat"),
            "method_regrets": COMMON_FIELDS
            + ("objective", "step_mode", "method", "repeat", "eta_policy"),
            "selection_accuracy": COMMON_FIELDS
            + ("objective", "step_mode", "method", "repeat"),
            "flip_calibration": COMMON_FIELDS
            + ("objective", "step_mode", "threshold"),
            "right_censoring_metrics": COMMON_FIELDS
            + ("objective", "step_mode", "observation_threshold"),
            "quadratic_validity": COMMON_FIELDS
            + ("objective", "step_mode", "geometry_path"),
            "aggregate_metrics": ("metric_family", "method", "comparison", "eta_policy", "metric"),
            "trajectory_state_metrics": COMMON_FIELDS
            + (
                "metric_family",
                *TRAJECTORY_METRIC_GROUP_FIELDS,
                "metric",
                "state_value",
            ),
            "trajectory_metrics": (
                "run_id",
                "trajectory_id",
                "lane",
                "metric_family",
                *TRAJECTORY_METRIC_GROUP_FIELDS,
                "metric",
                "trajectory_value",
                "dependent_state_count",
            ),
            "trajectory_ensemble_metrics": (
                "metric_family",
                *TRAJECTORY_METRIC_GROUP_FIELDS,
                "metric",
                "independent_trajectory_count",
                "mean_across_trajectories",
            ),
        }
        for table_name, preferred_fields in scientific_csv_fields.items():
            _write_csv(
                staging / f"{table_name}.csv",
                tables[table_name],
                preferred_fields=preferred_fields,
            )

        plot_manifest: List[Dict[str, Any]] = []
        if plots:
            plot_manifest = _generate_plots(
                staging, records, tables, issues
            )
        deduplicated_issues: List[Dict[str, Any]] = []
        seen_issues = set()
        for item in issues:
            identity = (
                item.get("source_path"),
                item.get("checkpoint_id"),
                item.get("section"),
                item.get("reason"),
            )
            if identity not in seen_issues:
                seen_issues.add(identity)
                deduplicated_issues.append(item)
        summary: Dict[str, Any] = {
            "schema_version": 1,
            "privacy_classification": CLASSIFICATION,
            "analysis_only_warning": (
                "Outputs may contain exact private-training statistics and "
                "counterfactual losses; they are not a DP-safe release."
            ),
            "input_report_count": len(records),
            "input_reports": [
                {
                    **record["context"],
                    "sha256": record["sha256"],
                    "present_top_level_sections": sorted(record["report"].keys()),
                }
                for record in records
            ],
            "table_rows": {name: len(rows) for name, rows in tables.items()},
            "scientific_metrics": scientific_summary,
            "trajectory_analysis": trajectory_summary,
            "output_files": [
                "loss_replicates.csv",
                "per_c.csv",
                "reconstruction.csv",
                "checkpoint_summary.csv",
                "direction_geometry.csv",
                "correlations.csv",
                "learning_rate_errors.csv",
                "moment_errors.csv",
                "method_regrets.csv",
                "selection_accuracy.csv",
                "flip_calibration.csv",
                "right_censoring_metrics.csv",
                "quadratic_validity.csv",
                "aggregate_metrics.csv",
                "trajectory_state_metrics.csv",
                "trajectory_metrics.csv",
                "trajectory_ensemble_metrics.csv",
                "analysis_summary.json",
            ]
            + [
                item["filename"]
                for item in plot_manifest
                if item["status"] == "written"
            ]
            + [
                item["data_filename"]
                for item in plot_manifest
                if item["status"] == "written"
                and item.get("data_filename") is not None
            ],
            "missing_or_invalid_data": deduplicated_issues,
            "plots_requested": bool(plots),
            "plots": plot_manifest,
            "plots_written": sum(item["status"] == "written" for item in plot_manifest),
            "plots_skipped": sum(item["status"] == "skipped" for item in plot_manifest),
            "interpretation_guardrails": [
                "Missing/invalid values are skipped, never replaced with zero.",
                "Checkpoint rows from one training trajectory are dependent descriptive states, not independent replicates.",
                "Ensemble summaries first reduce dependent states within trajectory; only trajectory rows are independent units.",
                "The four-trajectory H200 ensemble is reported descriptively without confidence intervals or hypothesis tests.",
                "Exact raw-batch diagnostics and oracle losses make this output NON-PRIVATE.",
                "A finite-K or noisy reconstruction is not labeled exact.",
            ],
        }
        _write_json(staging / "analysis_summary.json", summary)
        _safe_publish(staging, output_dir, overwrite=overwrite)
        staging = None
        return summary
    finally:
        os.umask(old_umask)
        if staging is not None and staging.exists():
            shutil.rmtree(staging)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help=(
            "signed_oracle_report.json files or snapshot directories containing "
            "analysis/signed_oracle_report.json"
        ),
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--plots",
        action="store_true",
        help="lazily import matplotlib/Agg and generate the eight figure types",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="atomically replace an existing output directory",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        summary = analyze(
            args.sources,
            args.output_dir,
            plots=bool(args.plots),
            overwrite=bool(args.overwrite),
        )
    except (FileNotFoundError, FileExistsError, TypeError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(_strict_json_dumps(summary, pretty=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
