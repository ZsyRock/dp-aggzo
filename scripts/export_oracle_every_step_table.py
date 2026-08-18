#!/usr/bin/env python3
"""Export owner-only every-step oracle diagnostics as analysis-ready CSV.

The compact ``oracle_mse_every_step.jsonl`` stream stores one frozen training
state per line and nests all counterfactual clipping-threshold arms below that
state.  This script produces a long table with one row per state/arm.  An
optional second table expands every antithetic pair into its positive and
negative Gaussian draws.

Both inputs and outputs are **NON-PRIVATE owner-only artifacts**: exact
current-batch ``C_MSE`` values and counterfactual losses depend on private
training examples.  The exporter performs validation only; it does not make
these records suitable for release.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


RECORD_TYPE = "oracle_mse_every_step_shadow_summary"
PRIVACY_CLASSIFICATION = (
    "analysis_only_contains_exact_private_training_statistics"
)

LONG_COLUMNS = (
    "trajectory_id",
    "source_jsonl",
    "state_step",
    "mechanism_step",
    "realized_batch_size",
    "expected_batch_size",
    "c_mse",
    "training_c",
    "arm_index",
    "arm_label",
    "threshold_source",
    "configured_value",
    "threshold_ratio",
    "candidate_c",
    "in_controller_search_domain",
    "is_c_mse",
    "clipped_example_count",
    "clipping_fraction",
    "theory_clipping_bias_squared",
    "theory_noise_variance",
    "theory_total_mse",
    "mean_loss",
    "loss_standard_error",
    "non_dp_loss",
    "loss_minus_non_dp",
    "no_update_loss",
    "loss_change_from_no_update",
    "is_winner",
    "winner_scope",
    "antithetic_pair_count",
    "probe_batches_sha256",
    "probe_batch_count",
    "detail_tier",
    "coefficient_norm_p50",
    "coefficient_norm_p90",
    "coefficient_norm_p95",
    "coefficient_norm_p99",
    "coefficient_norm_p100",
)

DRAW_COLUMNS = (
    "trajectory_id",
    "source_jsonl",
    "state_step",
    "mechanism_step",
    "realized_batch_size",
    "c_mse",
    "training_c",
    "arm_index",
    "arm_label",
    "threshold_source",
    "configured_value",
    "threshold_ratio",
    "candidate_c",
    "is_c_mse",
    "is_winner",
    "antithetic_pair_index",
    "antithetic_sign",
    "probe_loss",
    "pair_mean_loss",
    "non_dp_loss",
    "loss_minus_non_dp",
    "no_update_loss",
    "loss_change_from_no_update",
    "probe_batches_sha256",
    "probe_batch_count",
)


@dataclass(frozen=True)
class TrajectorySource:
    """One compact JSONL stream and its stable analysis identifier."""

    trajectory_id: str
    path: Path


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _integer(name: str, value: Any, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


def _validate_finite_tree(value: Any, location: str) -> None:
    """Reject non-finite JSON numbers before selecting exported fields."""

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite value at {location}")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _validate_finite_tree(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_finite_tree(child, f"{location}[{index}]")


def _object_without_duplicate_keys(
    pairs: Sequence[Tuple[str, Any]],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value}")


def _load_jsonl(path: Path) -> List[Mapping[str, Any]]:
    source = Path(path)
    records: List[Mapping[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(
                    line,
                    object_pairs_hook=_object_without_duplicate_keys,
                    parse_constant=_reject_json_constant,
                )
            except Exception as exc:
                raise ValueError(
                    f"invalid JSON record at {source}:{line_number}: {exc}"
                ) from exc
            if not isinstance(record, Mapping):
                raise ValueError(f"record at {source}:{line_number} is not an object")
            _validate_finite_tree(record, f"{source}:{line_number}")
            if record.get("record_type") != RECORD_TYPE:
                raise ValueError(
                    f"unexpected record_type at {source}:{line_number}"
                )
            if record.get("privacy_classification") != PRIVACY_CLASSIFICATION:
                raise ValueError(
                    f"missing NON-PRIVATE classification at {source}:{line_number}"
                )
            records.append(record)
    if not records:
        raise ValueError(f"{source} contains no compact records")
    return records


def _validate_steps(
    records: Sequence[Mapping[str, Any]],
    *,
    source: Path,
    expected_states: Optional[int],
) -> None:
    steps = [
        _integer("state_step", record.get("state_step"), minimum=0)
        for record in records
    ]
    if len(set(steps)) != len(steps):
        duplicates = sorted({step for step in steps if steps.count(step) > 1})
        raise ValueError(f"{source} contains duplicate state steps: {duplicates}")
    if steps != sorted(steps):
        raise ValueError(f"{source} state steps are not strictly increasing")
    upper = expected_states if expected_states is not None else steps[-1] + 1
    expected = set(range(upper))
    observed = set(steps)
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing:
        raise ValueError(f"{source} is missing state steps: {missing}")
    if unexpected:
        raise ValueError(f"{source} has unexpected state steps: {unexpected}")


def _require_mapping(name: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _require_sequence(name: str, value: Any) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _probe_hash(record: Mapping[str, Any]) -> str:
    value = record.get("probe_batches_sha256")
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("probe_batches_sha256 must be a 64-character hex digest")
    return value.lower()


def _arm_identity(
    arm: Mapping[str, Any], *, c_mse: float
) -> Tuple[str, str, float, float, float]:
    """Return label, source, configured value, ratio, and candidate C.

    Schema-v2 five-ratio compact streams predate explicit arm provenance.
    Missing provenance is reconstructed as a relative multiplier.  Newer
    streams retain explicit ``absolute_threshold`` anchors without changing
    their configured value.
    """

    ratio = _finite("threshold_ratio", arm.get("threshold_ratio"))
    candidate = _finite("candidate threshold", arm.get("threshold"))
    if ratio <= 0.0 or candidate <= 0.0:
        raise ValueError("threshold ratios and candidate thresholds must be positive")

    source_value = arm.get("threshold_source", "c_mse_multiplier")
    if source_value not in {"c_mse_multiplier", "absolute_threshold"}:
        raise ValueError(f"unsupported threshold_source {source_value!r}")
    source = str(source_value)
    configured = _finite(
        "configured threshold value",
        arm.get(
            "configured_value",
            ratio if source == "c_mse_multiplier" else candidate,
        ),
    )
    if configured <= 0.0:
        raise ValueError("configured threshold values must be positive")
    default_label = (
        f"ratio:{configured:.17g}"
        if source == "c_mse_multiplier"
        else f"absolute:{configured:.17g}"
    )
    label_value = arm.get("arm_label", default_label)
    if not isinstance(label_value, str) or not label_value.strip():
        raise ValueError("arm_label must be a non-empty string")
    label = label_value.strip()

    if not _close(ratio, candidate / c_mse):
        raise ValueError(f"arm {label!r} threshold_ratio does not equal C/C_MSE")
    if source == "c_mse_multiplier":
        if not _close(ratio, configured) or not _close(
            candidate, configured * c_mse
        ):
            raise ValueError(f"relative arm {label!r} has inconsistent provenance")
    elif not _close(candidate, configured):
        raise ValueError(f"absolute arm {label!r} does not equal its configured C")
    return label, source, configured, ratio, candidate


def _standard_error(values: Sequence[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    mean = math.fsum(values) / len(values)
    sample_variance = math.fsum((value - mean) ** 2 for value in values) / (
        len(values) - 1
    )
    return float(math.sqrt(sample_variance / len(values)))


def _record_rows(
    record: Mapping[str, Any],
    *,
    trajectory_id: str,
    source: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    state_step = _integer("state_step", record.get("state_step"), minimum=0)
    mechanism_step = _integer(
        "mechanism_step_evaluated",
        record.get("mechanism_step_evaluated"),
        minimum=1,
    )
    if mechanism_step != state_step + 1:
        raise ValueError(
            f"{trajectory_id} state {state_step} has inconsistent mechanism step"
        )
    realized_batch_size = _integer(
        "realized_batch_size", record.get("realized_batch_size"), minimum=1
    )
    expected_batch_size = _finite(
        "expected_batch_size", record.get("expected_batch_size")
    )
    if expected_batch_size <= 0.0:
        raise ValueError("expected_batch_size must be positive")
    c_mse = _finite("c_mse", record.get("c_mse"))
    if c_mse <= 0.0:
        raise ValueError("c_mse must be positive")

    controller = _require_mapping(
        "oracle_training_controller", record.get("oracle_training_controller")
    )
    training_c = _finite(
        "threshold_used_by_same_mechanism_step",
        controller.get("threshold_used_by_same_mechanism_step"),
    )
    if training_c <= 0.0:
        raise ValueError("training C must be positive")

    references = _require_mapping(
        "one_step_probe_loss_references",
        record.get("one_step_probe_loss_references"),
    )
    non_dp_loss = _finite(
        "non-DP MeZO loss", references.get("non_dp_mezo_realized_batch")
    )
    no_update_loss = _finite(
        "no-update loss", references.get("no_update_frozen_theta")
    )
    probe_hash = _probe_hash(record)
    probe_count = _integer(
        "probe_batch_count", record.get("probe_batch_count"), minimum=1
    )
    declared_pair_count = _integer(
        "num_noise_pairs", record.get("num_noise_pairs"), minimum=1
    )
    raw_quantiles = record.get("coefficient_norm_quantiles", {})
    if not isinstance(raw_quantiles, Mapping):
        raise ValueError("coefficient_norm_quantiles must be an object")
    quantiles = {
        key: (
            None
            if raw_quantiles.get(key) is None
            else _finite(f"coefficient norm {key}", raw_quantiles.get(key))
        )
        for key in ("p50", "p90", "p95", "p99", "p100")
    }

    raw_arms = _require_sequence("arms", record.get("arms"))
    if not raw_arms:
        raise ValueError("each compact state must contain at least one arm")
    arm_data: List[Dict[str, Any]] = []
    seen_indices = set()
    seen_labels = set()
    c_mse_indices: List[int] = []
    for position, value in enumerate(raw_arms):
        arm = _require_mapping(f"arms[{position}]", value)
        arm_index = _integer("arm_index", arm.get("arm_index"), minimum=0)
        if arm_index in seen_indices:
            raise ValueError(
                f"{trajectory_id} state {state_step} has duplicate arm index "
                f"{arm_index}"
            )
        seen_indices.add(arm_index)
        label, threshold_source, configured, ratio, candidate = _arm_identity(
            arm, c_mse=c_mse
        )
        if label in seen_labels:
            raise ValueError(
                f"{trajectory_id} state {state_step} has duplicate arm label {label!r}"
            )
        seen_labels.add(label)
        is_c_mse = arm.get("is_c_mse")
        if not isinstance(is_c_mse, bool):
            raise ValueError(f"arm {label!r} is_c_mse must be boolean")
        if is_c_mse:
            c_mse_indices.append(arm_index)
            if not _close(candidate, c_mse):
                raise ValueError("the C_MSE arm threshold does not equal c_mse")

        bias_squared = _finite(
            "theory clipping bias squared",
            arm.get("theory_clipping_bias_squared"),
        )
        noise_variance = _finite(
            "theory noise variance", arm.get("theory_noise_variance")
        )
        total_mse = _finite(
            "theory total MSE", arm.get("theory_primary_mse")
        )
        if min(bias_squared, noise_variance, total_mse) < 0.0:
            raise ValueError("theory MSE components must be non-negative")
        if not _close(total_mse, bias_squared + noise_variance):
            raise ValueError(f"arm {label!r} theory MSE components do not sum")

        pair_values = [
            _finite("antithetic pair-mean loss", pair_loss)
            for pair_loss in _require_sequence(
                "antithetic_pair_mean_probe_losses",
                arm.get("antithetic_pair_mean_probe_losses"),
            )
        ]
        if len(pair_values) != declared_pair_count:
            raise ValueError(
                f"arm {label!r} pair-loss count does not match num_noise_pairs"
            )
        mean_loss = float(math.fsum(pair_values) / len(pair_values))
        recorded_mean = _finite(
            "mean probe loss", arm.get("mean_probe_loss_over_antithetic_pairs")
        )
        if not _close(mean_loss, recorded_mean):
            raise ValueError(f"arm {label!r} recorded mean loss is inconsistent")

        raw_draws = _require_sequence(
            "antithetic_draw_probe_losses",
            arm.get("antithetic_draw_probe_losses"),
        )
        if len(raw_draws) != declared_pair_count:
            raise ValueError(
                f"arm {label!r} draw count does not match num_noise_pairs"
            )
        draws_by_pair: Dict[int, Dict[str, float]] = {}
        for draw_value in raw_draws:
            draw = _require_mapping("antithetic draw", draw_value)
            pair_index = _integer(
                "antithetic_pair_index",
                draw.get("antithetic_pair_index"),
                minimum=0,
            )
            if pair_index in draws_by_pair:
                raise ValueError(f"arm {label!r} has duplicate antithetic pair")
            positive = _finite(
                "positive-standard-noise probe loss",
                draw.get("positive_standard_noise_probe_loss"),
            )
            negative = _finite(
                "negative-standard-noise probe loss",
                draw.get("negative_standard_noise_probe_loss"),
            )
            pair_mean = _finite(
                "pair-mean probe loss", draw.get("pair_mean_probe_loss")
            )
            if not _close(pair_mean, 0.5 * (positive + negative)):
                raise ValueError(f"arm {label!r} antithetic pair mean is inconsistent")
            draws_by_pair[pair_index] = {
                "positive": positive,
                "negative": negative,
                "pair_mean": pair_mean,
            }
        expected_pairs = set(range(declared_pair_count))
        if set(draws_by_pair) != expected_pairs:
            raise ValueError(f"arm {label!r} antithetic pair indexes are incomplete")
        for pair_index, pair_value in enumerate(pair_values):
            if not _close(pair_value, draws_by_pair[pair_index]["pair_mean"]):
                raise ValueError(
                    f"arm {label!r} pair summary disagrees with draw details"
                )

        in_domain = arm.get("in_controller_search_domain")
        if not isinstance(in_domain, bool):
            raise ValueError(
                f"arm {label!r} in_controller_search_domain must be boolean"
            )
        arm_data.append(
            {
                "arm_index": arm_index,
                "arm_label": label,
                "threshold_source": threshold_source,
                "configured_value": configured,
                "threshold_ratio": ratio,
                "candidate_c": candidate,
                "in_controller_search_domain": in_domain,
                "is_c_mse": is_c_mse,
                "clipped_example_count": (
                    None
                    if arm.get("clipped_example_count") is None
                    else _integer(
                        "clipped_example_count",
                        arm.get("clipped_example_count"),
                        minimum=0,
                    )
                ),
                "clipping_fraction": (
                    None
                    if arm.get("clipping_fraction") is None
                    else _finite(
                        "clipping_fraction", arm.get("clipping_fraction")
                    )
                ),
                "theory_clipping_bias_squared": bias_squared,
                "theory_noise_variance": noise_variance,
                "theory_total_mse": total_mse,
                "mean_loss": mean_loss,
                "loss_standard_error": _standard_error(pair_values),
                "draws_by_pair": draws_by_pair,
            }
        )
        clipped_count = arm_data[-1]["clipped_example_count"]
        clipping_fraction = arm_data[-1]["clipping_fraction"]
        if clipped_count is not None and clipped_count > realized_batch_size:
            raise ValueError("clipped_example_count exceeds realized batch size")
        if clipping_fraction is not None and not 0.0 <= clipping_fraction <= 1.0:
            raise ValueError("clipping_fraction must lie in [0, 1]")
        if clipped_count is not None and clipping_fraction is not None and not _close(
            float(clipping_fraction), clipped_count / realized_batch_size
        ):
            raise ValueError("clipping count and fraction are inconsistent")

    ordered_indices = sorted(seen_indices)
    if ordered_indices != list(range(len(raw_arms))):
        raise ValueError(
            f"{trajectory_id} state {state_step} arm indexes must be contiguous 0..T-1"
        )
    if len(c_mse_indices) != 1:
        raise ValueError("each state must contain exactly one C_MSE arm")
    arm_data.sort(key=lambda arm: int(arm["arm_index"]))

    best_loss = min(float(arm["mean_loss"]) for arm in arm_data)
    winners = {
        int(arm["arm_index"])
        for arm in arm_data
        if _close(float(arm["mean_loss"]), best_loss)
    }
    within = record.get("within_step")
    if isinstance(within, Mapping) and "best_mean_probe_loss_arm_indices" in within:
        declared = {
            _integer("declared winner arm index", value, minimum=0)
            for value in _require_sequence(
                "best_mean_probe_loss_arm_indices",
                within["best_mean_probe_loss_arm_indices"],
            )
        }
        if declared != winners:
            raise ValueError("compact within-step winner indexes are inconsistent")

    common = {
        "trajectory_id": trajectory_id,
        "source_jsonl": str(source.resolve()),
        "state_step": state_step,
        "mechanism_step": mechanism_step,
        "realized_batch_size": realized_batch_size,
        "c_mse": c_mse,
        "training_c": training_c,
        "non_dp_loss": non_dp_loss,
        "no_update_loss": no_update_loss,
        "probe_batches_sha256": probe_hash,
        "probe_batch_count": probe_count,
    }
    long_rows: List[Dict[str, Any]] = []
    draw_rows: List[Dict[str, Any]] = []
    for arm in arm_data:
        arm_index = int(arm["arm_index"])
        mean_loss = float(arm["mean_loss"])
        winner = arm_index in winners
        long_rows.append(
            dict(
                common,
                expected_batch_size=expected_batch_size,
                arm_index=arm_index,
                arm_label=arm["arm_label"],
                threshold_source=arm["threshold_source"],
                configured_value=arm["configured_value"],
                threshold_ratio=arm["threshold_ratio"],
                candidate_c=arm["candidate_c"],
                in_controller_search_domain=arm["in_controller_search_domain"],
                is_c_mse=arm["is_c_mse"],
                clipped_example_count=arm["clipped_example_count"],
                clipping_fraction=arm["clipping_fraction"],
                theory_clipping_bias_squared=arm[
                    "theory_clipping_bias_squared"
                ],
                theory_noise_variance=arm["theory_noise_variance"],
                theory_total_mse=arm["theory_total_mse"],
                mean_loss=mean_loss,
                loss_standard_error=arm["loss_standard_error"],
                loss_minus_non_dp=mean_loss - non_dp_loss,
                loss_change_from_no_update=mean_loss - no_update_loss,
                is_winner=winner,
                winner_scope="all_configured_arms_at_state",
                antithetic_pair_count=declared_pair_count,
                detail_tier=str(record.get("detail_tier", "")),
                coefficient_norm_p50=quantiles["p50"],
                coefficient_norm_p90=quantiles["p90"],
                coefficient_norm_p95=quantiles["p95"],
                coefficient_norm_p99=quantiles["p99"],
                coefficient_norm_p100=quantiles["p100"],
            )
        )
        for pair_index, pair in arm["draws_by_pair"].items():
            for sign in ("positive", "negative"):
                probe_loss = float(pair[sign])
                draw_rows.append(
                    dict(
                        common,
                        arm_index=arm_index,
                        arm_label=arm["arm_label"],
                        threshold_source=arm["threshold_source"],
                        configured_value=arm["configured_value"],
                        threshold_ratio=arm["threshold_ratio"],
                        candidate_c=arm["candidate_c"],
                        is_c_mse=arm["is_c_mse"],
                        is_winner=winner,
                        antithetic_pair_index=pair_index,
                        antithetic_sign=sign,
                        probe_loss=probe_loss,
                        pair_mean_loss=pair["pair_mean"],
                        loss_minus_non_dp=probe_loss - non_dp_loss,
                        loss_change_from_no_update=probe_loss - no_update_loss,
                    )
                )
    return long_rows, draw_rows


def build_tables(
    sources: Sequence[TrajectorySource],
    *,
    expected_states: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate compact streams and return long arm and draw rows."""

    if not sources:
        raise ValueError("at least one trajectory source is required")
    if expected_states is not None and expected_states <= 0:
        raise ValueError("expected_states must be positive")
    ids = [source.trajectory_id for source in sources]
    if any(not value.strip() for value in ids):
        raise ValueError("trajectory identifiers must be non-empty")
    if len(set(ids)) != len(ids):
        raise ValueError("trajectory identifiers must be unique")
    resolved_paths = [Path(source.path).resolve() for source in sources]
    if len(set(resolved_paths)) != len(resolved_paths):
        raise ValueError("trajectory source paths must be unique")

    long_rows: List[Dict[str, Any]] = []
    draw_rows: List[Dict[str, Any]] = []
    for trajectory in sources:
        path = Path(trajectory.path)
        records = _load_jsonl(path)
        _validate_steps(
            records,
            source=path,
            expected_states=expected_states,
        )
        for record in records:
            state_long, state_draws = _record_rows(
                record,
                trajectory_id=trajectory.trajectory_id,
                source=path,
            )
            long_rows.extend(state_long)
            draw_rows.extend(state_draws)
    return long_rows, draw_rows


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _render_csv(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        unknown = set(row) - set(columns)
        if unknown:
            raise ValueError(f"CSV row contains unknown columns: {sorted(unknown)}")
        writer.writerow({column: _csv_cell(row.get(column)) for column in columns})
    return output.getvalue()


def _atomic_write(path: Path, payload: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def export_tables(
    sources: Sequence[TrajectorySource],
    *,
    output: Path,
    draw_output: Optional[Path] = None,
    expected_states: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate all inputs, then atomically write requested CSV tables."""

    destination = Path(output).resolve()
    draw_destination = None if draw_output is None else Path(draw_output).resolve()
    if draw_destination == destination:
        raise ValueError("arm and draw CSV outputs must be different paths")
    long_rows, draw_rows = build_tables(
        sources,
        expected_states=expected_states,
    )
    long_payload = _render_csv(long_rows, LONG_COLUMNS)
    draw_payload = (
        None if draw_destination is None else _render_csv(draw_rows, DRAW_COLUMNS)
    )
    _atomic_write(destination, long_payload)
    if draw_destination is not None and draw_payload is not None:
        _atomic_write(draw_destination, draw_payload)
    return {
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "trajectory_count": len(sources),
        "state_count": sum(1 for _ in {(row["trajectory_id"], row["state_step"]) for row in long_rows}),
        "arm_row_count": len(long_rows),
        "draw_row_count": len(draw_rows) if draw_destination is not None else 0,
        "output": str(destination),
        "output_sha256": hashlib.sha256(long_payload.encode("utf-8")).hexdigest(),
        "draw_output": None if draw_destination is None else str(draw_destination),
        "draw_output_sha256": (
            None
            if draw_payload is None
            else hashlib.sha256(draw_payload.encode("utf-8")).hexdigest()
        ),
    }


def _infer_trajectory_id(path: Path) -> str:
    for parent in (path.parent, *path.parents):
        if re.fullmatch(r"trajectory[-_]?\d+", parent.name, flags=re.IGNORECASE):
            return parent.name
    return path.parent.name or path.stem


def _parse_source(specification: str) -> TrajectorySource:
    if "=" in specification:
        trajectory_id, path_text = specification.split("=", 1)
        if not trajectory_id.strip() or not path_text:
            raise ValueError("source ID=PATH specifications require both values")
        return TrajectorySource(trajectory_id.strip(), Path(path_text))
    path = Path(specification)
    return TrajectorySource(_infer_trajectory_id(path), path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export NON-PRIVATE oracle_mse_every_step.jsonl streams as one "
            "row per trajectory/state/C arm. Sources may be PATH or ID=PATH."
        )
    )
    parser.add_argument("sources", nargs="+", help="compact JSONL paths")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--draw-output", type=Path)
    parser.add_argument("--expected-states", type=int)
    args = parser.parse_args()
    try:
        sources = [_parse_source(value) for value in args.sources]
        report = export_tables(
            sources,
            output=args.output,
            draw_output=args.draw_output,
            expected_states=args.expected_states,
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
