#!/usr/bin/env python3
"""Replay oracle C--eta selectors from an existing NON-PRIVATE ledger.

This tool uses the per-step feasible ``(C, eta, J)`` table already recorded by
the oracle C--eta experiment.  It therefore needs neither a model nor a GPU.
For every observed state it compares:

``legacy``
    The historical absolute-tolerance rule
    ``J <= min(J) + tie_tolerance * max(1, abs(min(J)))``, followed by the
    first (and therefore normally smallest-C) candidate.

``exact_argmin``
    The finite candidate with the smallest serialized surrogate value.

``robust_hold``
    A scale-aware near-optimal rule.  If the current control is within
    ``absolute_tolerance + relative_tolerance * objective_scale`` of the
    minimum, it is retained.  Otherwise the near-optimal control closest to
    the current ``(log C, log eta)`` is selected.  The objective scale is
    ``max(abs(J_min), abs(J_current), tiny)``.

The output is a *one-step counterfactual policy audit on the realized model
states*.  It is not a counterfactual training trajectory: selecting another
control at step t would change all later model states and ledgers.

Input ledgers and derived products are owner-only NON-PRIVATE artifacts.  The
script never copies raw per-example scales into its JSON or CSV outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


ARTIFACT_CLASSIFICATION = (
    "NON_PRIVATE_ORACLE_CETA_POLICY_REPLAY_INVALIDATES_DP_CLAIM"
)
EVENT_FILENAMES = ("dp_privacy_events.jsonl", "privacy_events.jsonl")
DEFAULT_RELATIVE_TOLERANCE = 1.0e-3
DEFAULT_ABSOLUTE_TOLERANCE = 0.0
DEFAULT_LEGACY_TIE_TOLERANCE = 1.0e-12
DEFAULT_OBJECTIVE_TINY = 1.0e-300


class ReplaySchemaError(ValueError):
    """Raised when a ledger lacks the arrays required for policy replay."""


def _finite_float(value: Any, context: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReplaySchemaError(f"{context} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ReplaySchemaError(f"{context} must be a finite number")
    if positive and result <= 0.0:
        raise ReplaySchemaError(f"{context} must be positive")
    return result


def _integer(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReplaySchemaError(f"{context} must be an integer")
    return int(value)


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReplaySchemaError(f"{context} must be a JSON object")
    return value


def _sequence(value: Any, context: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ReplaySchemaError(f"{context} must be a JSON array")
    return value


def _event_paths(source: Path) -> List[Path]:
    """Resolve one ledger or all unique ledgers below a run/lane directory."""

    source = source.resolve()
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(source)

    candidates = sorted(
        path
        for filename in EVENT_FILENAMES
        for path in source.rglob(filename)
        if path.is_file()
    )
    # Some runners preserve both the modern and compatibility ledger name in
    # one output directory.  Prefer the modern file instead of replaying the
    # same events twice.
    by_parent: Dict[Path, Path] = {}
    for path in candidates:
        previous = by_parent.get(path.parent)
        if previous is None or path.name == EVENT_FILENAMES[0]:
            by_parent[path.parent] = path
    paths = sorted(by_parent.values())
    if not paths:
        names = ", ".join(EVENT_FILENAMES)
        raise FileNotFoundError(f"no {names} found below {source}")
    return paths


def _lane_name(source_root: Path, event_path: Path) -> str:
    """Return a stable human-readable lane identifier."""

    try:
        relative = event_path.resolve().relative_to(source_root.resolve())
    except ValueError:
        return event_path.parent.name
    parts = relative.parts
    if "arms" in parts:
        index = parts.index("arms")
        if index + 1 < len(parts):
            return parts[index + 1]
    if "model_output" in parts:
        index = parts.index("model_output")
        if index > 0:
            return parts[index - 1]
    return event_path.parent.name


def _training_events(
    source: Path,
) -> Iterable[Tuple[str, Path, int, Mapping[str, Any]]]:
    root = source if source.is_dir() else source.parent
    for path in _event_paths(source):
        lane = _lane_name(root, path)
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ReplaySchemaError(
                        f"{path}:line {line_number}: invalid JSON: {error}"
                    ) from error
                if event.get("event_type") != "training_mechanism_release":
                    continue
                if not isinstance(event.get("oracle_ceta_non_private"), Mapping):
                    continue
                yield lane, path, line_number, event


def _candidate_index_for_current(
    candidates: Sequence[float], current_c: float
) -> int:
    """Find the feasible threshold representing the current control."""

    exact = [
        index
        for index, candidate in enumerate(candidates)
        if math.isclose(candidate, current_c, rel_tol=1.0e-7, abs_tol=1.0e-12)
    ]
    if exact:
        return min(exact, key=lambda index: abs(math.log(candidates[index] / current_c)))
    # Old ledgers occasionally serialize an interpolated current C with a few
    # ulps of drift.  Nearest log-C is deterministic and scale invariant.
    return min(
        range(len(candidates)),
        key=lambda index: abs(math.log(candidates[index] / current_c)),
    )


def _log_distance(c: float, eta: float, current_c: float, current_eta: float) -> float:
    return math.hypot(math.log(c / current_c), math.log(eta / current_eta))


def _selection_payload(
    *,
    index: int,
    candidates: Sequence[float],
    etas: Sequence[float],
    objective: Sequence[float],
    minimum: float,
    scale: float,
    current_c: float,
    current_eta: float,
) -> Dict[str, Any]:
    regret = objective[index] - minimum
    return {
        "index": index,
        "C": candidates[index],
        "eta": etas[index],
        "J": objective[index],
        "absolute_J_regret": regret,
        "relative_J_regret": regret / scale,
        "log_control_distance_from_current": _log_distance(
            candidates[index], etas[index], current_c, current_eta
        ),
    }


def replay_selection(
    selection: Mapping[str, Any],
    *,
    relative_tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
    absolute_tolerance: float = DEFAULT_ABSOLUTE_TOLERANCE,
    legacy_tie_tolerance: float = DEFAULT_LEGACY_TIE_TOLERANCE,
    objective_tiny: float = DEFAULT_OBJECTIVE_TINY,
) -> Dict[str, Any]:
    """Replay three selectors from one serialized ``PolicySelection``.

    Returns only aggregate candidate information; raw scales are never read.
    """

    for name, value in (
        ("relative_tolerance", relative_tolerance),
        ("absolute_tolerance", absolute_tolerance),
        ("legacy_tie_tolerance", legacy_tie_tolerance),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not math.isfinite(objective_tiny) or objective_tiny <= 0.0:
        raise ValueError("objective_tiny must be finite and positive")

    if selection.get("valid") is not True:
        return {
            "valid": False,
            "fallback_reason": selection.get("fallback_reason") or "logged_selection_invalid",
        }

    feasible = _mapping(selection.get("feasible"), "selection.feasible")
    candidates_raw = _sequence(feasible.get("candidates"), "feasible.candidates")
    etas_raw = _sequence(selection.get("stabilized_eta"), "selection.stabilized_eta")
    objective_raw = _sequence(
        selection.get("local_surrogate_J"), "selection.local_surrogate_J"
    )
    sign_valid_raw = _sequence(
        selection.get("feasible_sign_valid"), "selection.feasible_sign_valid"
    )
    size = len(candidates_raw)
    if size == 0:
        raise ReplaySchemaError("selection has no feasible candidates")
    if not (len(etas_raw) == len(objective_raw) == len(sign_valid_raw) == size):
        raise ReplaySchemaError("candidate, eta, J, and validity arrays differ in length")

    candidates: List[float] = []
    etas: List[float] = []
    objective: List[float] = []
    finite_indices: List[int] = []
    for index, (c_raw, eta_raw, j_raw, valid_raw) in enumerate(
        zip(candidates_raw, etas_raw, objective_raw, sign_valid_raw)
    ):
        c = _finite_float(c_raw, f"candidate[{index}]", positive=True)
        candidates.append(c)
        # Invalid candidates can legitimately serialize NaN.  They are kept
        # out of the selectable set without weakening validation of valid rows.
        try:
            eta = float(eta_raw)
            j = float(j_raw)
        except (TypeError, ValueError):
            eta, j = float("nan"), float("nan")
        etas.append(eta)
        objective.append(j)
        if valid_raw is True and math.isfinite(eta) and eta > 0.0 and math.isfinite(j):
            finite_indices.append(index)
    if not finite_indices:
        return {"valid": False, "fallback_reason": "no_finite_valid_candidate"}

    current_c = _finite_float(selection.get("current_C"), "selection.current_C", positive=True)
    current_eta = _finite_float(
        selection.get("current_eta"), "selection.current_eta", positive=True
    )
    current_index = _candidate_index_for_current(candidates, current_c)
    if current_index not in finite_indices:
        current_index = min(
            finite_indices,
            key=lambda index: _log_distance(
                candidates[index], etas[index], current_c, current_eta
            ),
        )

    minimum = min(objective[index] for index in finite_indices)
    exact_indices = [index for index in finite_indices if objective[index] == minimum]
    exact_index = min(
        exact_indices,
        key=lambda index: (
            _log_distance(candidates[index], etas[index], current_c, current_eta),
            index,
        ),
    )
    current_j = objective[current_index]
    scale = max(abs(minimum), abs(current_j), objective_tiny)

    legacy_tolerance = legacy_tie_tolerance * max(1.0, abs(minimum))
    legacy_indices = [
        index
        for index in finite_indices
        if objective[index] <= minimum + legacy_tolerance
    ]
    legacy_index = legacy_indices[0]

    robust_tolerance = absolute_tolerance + relative_tolerance * scale
    robust_indices = [
        index
        for index in finite_indices
        if objective[index] <= minimum + robust_tolerance
    ]
    if current_index in robust_indices:
        robust_index = current_index
        robust_decision = "hold_current_within_scale_aware_tolerance"
    else:
        robust_index = min(
            robust_indices,
            key=lambda index: (
                _log_distance(candidates[index], etas[index], current_c, current_eta),
                objective[index],
                index,
            ),
        )
        robust_decision = "move_to_nearest_scale_aware_near_optimum"

    logged_index_raw = selection.get("selected_index")
    logged_index = _integer(logged_index_raw, "selection.selected_index")
    if logged_index < 0 or logged_index >= size or logged_index not in finite_indices:
        raise ReplaySchemaError("selection.selected_index is not a finite valid candidate")

    return {
        "valid": True,
        "fallback_reason": None,
        "candidate_count": size,
        "finite_candidate_count": len(finite_indices),
        "objective_minimum": minimum,
        "objective_at_current": current_j,
        "objective_scale": scale,
        "legacy_absolute_tolerance": legacy_tolerance,
        "robust_scale_aware_tolerance": robust_tolerance,
        "current": _selection_payload(
            index=current_index,
            candidates=candidates,
            etas=etas,
            objective=objective,
            minimum=minimum,
            scale=scale,
            current_c=current_c,
            current_eta=current_eta,
        ),
        "logged": _selection_payload(
            index=logged_index,
            candidates=candidates,
            etas=etas,
            objective=objective,
            minimum=minimum,
            scale=scale,
            current_c=current_c,
            current_eta=current_eta,
        ),
        "legacy": _selection_payload(
            index=legacy_index,
            candidates=candidates,
            etas=etas,
            objective=objective,
            minimum=minimum,
            scale=scale,
            current_c=current_c,
            current_eta=current_eta,
        ),
        "exact_argmin": _selection_payload(
            index=exact_index,
            candidates=candidates,
            etas=etas,
            objective=objective,
            minimum=minimum,
            scale=scale,
            current_c=current_c,
            current_eta=current_eta,
        ),
        "robust_hold": _selection_payload(
            index=robust_index,
            candidates=candidates,
            etas=etas,
            objective=objective,
            minimum=minimum,
            scale=scale,
            current_c=current_c,
            current_eta=current_eta,
        ),
        "robust_decision": robust_decision,
        "legacy_reproduces_logged": legacy_index == logged_index,
        "legacy_selects_lower_C_than_exact": candidates[legacy_index]
        < candidates[exact_index],
        "legacy_selects_lower_C_than_current": candidates[legacy_index]
        < candidates[current_index],
        "exact_holds_current": exact_index == current_index,
        "robust_holds_current": robust_index == current_index,
    }


def _mean(values: Sequence[float]) -> Optional[float]:
    return statistics.fmean(values) if values else None


def _lane_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    valid = [row for row in rows if row["valid"]]
    count = len(valid)

    def total(predicate: str) -> int:
        return sum(bool(row[predicate]) for row in valid)

    def regrets(policy: str, key: str) -> List[float]:
        return [float(row[policy][key]) for row in valid]

    result: Dict[str, Any] = {
        "events": len(rows),
        "valid_events": count,
        "invalid_events": len(rows) - count,
    }
    if not valid:
        return result
    logged_initial_c = float(rows[0]["used_C"])
    logged_final_target_c = float(valid[-1]["logged"]["C"])
    installed_final_target_c = float(rows[-1]["installed_target_C"])
    result.update(
        {
            "realized_initial_current_C": logged_initial_c,
            "realized_final_installed_C": installed_final_target_c,
            "realized_final_to_initial_C_ratio": installed_final_target_c
            / logged_initial_c,
            "shadow_legacy_final_selected_C": logged_final_target_c,
            "shadow_legacy_final_to_initial_C_ratio": logged_final_target_c
            / logged_initial_c,
            "legacy_reproduces_logged_count": total("legacy_reproduces_logged"),
            "legacy_reproduces_logged_fraction": total(
                "legacy_reproduces_logged"
            )
            / count,
            "legacy_not_exact_count": sum(
                row["legacy"]["index"] != row["exact_argmin"]["index"]
                for row in valid
            ),
            "legacy_lower_than_exact_count": total(
                "legacy_selects_lower_C_than_exact"
            ),
            "legacy_lower_than_current_count": total(
                "legacy_selects_lower_C_than_current"
            ),
            "exact_holds_current_count": total("exact_holds_current"),
            "robust_holds_current_count": total("robust_holds_current"),
            "exact_holds_current_fraction": total("exact_holds_current") / count,
            "robust_holds_current_fraction": total("robust_holds_current")
            / count,
            "mean_legacy_absolute_J_regret": _mean(
                regrets("legacy", "absolute_J_regret")
            ),
            "max_legacy_absolute_J_regret": max(
                regrets("legacy", "absolute_J_regret")
            ),
            "mean_legacy_relative_J_regret": _mean(
                regrets("legacy", "relative_J_regret")
            ),
            "max_legacy_relative_J_regret": max(
                regrets("legacy", "relative_J_regret")
            ),
            "mean_robust_absolute_J_regret": _mean(
                regrets("robust_hold", "absolute_J_regret")
            ),
            "max_robust_absolute_J_regret": max(
                regrets("robust_hold", "absolute_J_regret")
            ),
            "mean_robust_relative_J_regret": _mean(
                regrets("robust_hold", "relative_J_regret")
            ),
            "max_robust_relative_J_regret": max(
                regrets("robust_hold", "relative_J_regret")
            ),
        }
    )
    return result


def analyze_source(
    source: Path,
    *,
    scope: str = "unrestricted",
    relative_tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
    absolute_tolerance: float = DEFAULT_ABSOLUTE_TOLERANCE,
    legacy_tie_tolerance: float = DEFAULT_LEGACY_TIE_TOLERANCE,
) -> Dict[str, Any]:
    """Replay all matching oracle C--eta events below ``source``."""

    if scope not in ("unrestricted", "visible"):
        raise ValueError("scope must be 'unrestricted' or 'visible'")
    rows: List[Dict[str, Any]] = []
    source_files = set()
    for lane, path, line_number, event in _training_events(source):
        context = f"{path}:line {line_number}"
        oracle_top = _mapping(
            event.get("oracle_ceta_non_private"),
            f"{context}.oracle_ceta_non_private",
        )
        raw_oracle = _mapping(
            oracle_top.get("raw_oracle"), f"{context}.raw_oracle"
        )
        selection_raw = raw_oracle.get(scope)
        if selection_raw is None:
            continue
        selection = _mapping(selection_raw, f"{context}.raw_oracle.{scope}")
        replay = replay_selection(
            selection,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
            legacy_tie_tolerance=legacy_tie_tolerance,
        )
        source_step = _integer(
            oracle_top.get("source_step"), f"{context}.source_step"
        )
        used_control = _mapping(
            oracle_top.get("used_control"), f"{context}.used_control"
        )
        installed_target = _mapping(
            oracle_top.get("target_control"), f"{context}.target_control"
        )
        row = {
            "lane": lane,
            "source_file": str(path.resolve()),
            "source_line": line_number,
            "source_step": source_step,
            "target_step": _integer(
                oracle_top.get("target_step"), f"{context}.target_step"
            ),
            "used_C": _finite_float(
                used_control.get("C"), f"{context}.used_control.C", positive=True
            ),
            "used_eta": _finite_float(
                used_control.get("eta"), f"{context}.used_control.eta", positive=True
            ),
            "installed_target_C": _finite_float(
                installed_target.get("C"), f"{context}.target_control.C", positive=True
            ),
            "installed_target_eta": _finite_float(
                installed_target.get("eta"),
                f"{context}.target_control.eta",
                positive=True,
            ),
            "scope": scope,
            **replay,
        }
        rows.append(row)
        source_files.add(str(path.resolve()))
    if not rows:
        raise ReplaySchemaError(
            f"no replayable oracle C--eta {scope!r} events found under {source}"
        )
    rows.sort(key=lambda row: (str(row["lane"]), int(row["source_step"])))
    lane_summaries = {
        lane: _lane_summary([row for row in rows if row["lane"] == lane])
        for lane in sorted({str(row["lane"]) for row in rows})
    }
    return {
        "schema_version": 1,
        "artifact_classification": ARTIFACT_CLASSIFICATION,
        "interpretation": (
            "one-step selector replay on realized states; not a counterfactual "
            "training trajectory and not evidence of downstream utility"
        ),
        "source": str(source.resolve()),
        "source_files": sorted(source_files),
        "scope": scope,
        "policy_parameters": {
            "legacy_tie_tolerance": legacy_tie_tolerance,
            "relative_tolerance": relative_tolerance,
            "absolute_tolerance": absolute_tolerance,
            "objective_scale": "max(abs(J_min), abs(J_current), 1e-300)",
            "robust_tie_break": (
                "hold current if near-optimal, else minimum log(C,eta) "
                "distance from current"
            ),
        },
        "lane_summaries": lane_summaries,
        "rows": rows,
    }


CSV_FIELDS = (
    "lane",
    "source_step",
    "target_step",
    "scope",
    "valid",
    "fallback_reason",
    "used_C",
    "used_eta",
    "installed_target_C",
    "installed_target_eta",
    "candidate_count",
    "objective_minimum",
    "objective_at_current",
    "objective_scale",
    "legacy_absolute_tolerance",
    "robust_scale_aware_tolerance",
    "current_C",
    "current_eta",
    "current_J",
    "legacy_C",
    "legacy_eta",
    "legacy_J",
    "legacy_absolute_J_regret",
    "legacy_relative_J_regret",
    "exact_C",
    "exact_eta",
    "exact_J",
    "robust_C",
    "robust_eta",
    "robust_J",
    "robust_absolute_J_regret",
    "robust_relative_J_regret",
    "robust_decision",
    "legacy_reproduces_logged",
    "legacy_selects_lower_C_than_exact",
    "legacy_selects_lower_C_than_current",
    "exact_holds_current",
    "robust_holds_current",
)


def _csv_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    output = {key: row.get(key) for key in CSV_FIELDS}
    if not row["valid"]:
        return output
    current = row["current"]
    legacy = row["legacy"]
    exact = row["exact_argmin"]
    robust = row["robust_hold"]
    output.update(
        {
            "current_C": current["C"],
            "current_eta": current["eta"],
            "current_J": current["J"],
            "legacy_C": legacy["C"],
            "legacy_eta": legacy["eta"],
            "legacy_J": legacy["J"],
            "legacy_absolute_J_regret": legacy["absolute_J_regret"],
            "legacy_relative_J_regret": legacy["relative_J_regret"],
            "exact_C": exact["C"],
            "exact_eta": exact["eta"],
            "exact_J": exact["J"],
            "robust_C": robust["C"],
            "robust_eta": robust["eta"],
            "robust_J": robust["J"],
            "robust_absolute_J_regret": robust["absolute_J_regret"],
            "robust_relative_J_regret": robust["relative_J_regret"],
        }
    )
    return output


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> Tuple[Path, Path]:
    """Write owner-only JSON and CSV replay products."""

    output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(output_dir, 0o700)
    json_path = output_dir / "analysis_summary.json"
    csv_path = output_dir / "per_step.csv"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.chmod(json_path, 0o600)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in payload["rows"]:
            writer.writerow(_csv_row(row))
    os.chmod(csv_path, 0o600)
    return json_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", nargs="?", type=Path, help="run, lane, or ledger path"
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        help="named alias for positional SOURCE, useful in staged pipelines",
    )
    parser.add_argument(
        "--scope", choices=("unrestricted", "visible"), default="unrestricted"
    )
    parser.add_argument(
        "--relative-tolerance", type=float, default=DEFAULT_RELATIVE_TOLERANCE
    )
    parser.add_argument(
        "--absolute-tolerance", type=float, default=DEFAULT_ABSOLUTE_TOLERANCE
    )
    parser.add_argument(
        "--legacy-tie-tolerance",
        type=float,
        default=DEFAULT_LEGACY_TIE_TOLERANCE,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "output directory; defaults to SOURCE/analysis/policy_replay for "
            "a directory source or SOURCE.parent/policy_replay for a file"
        ),
    )
    args = parser.parse_args()
    if (args.source is None) == (args.run_root is None):
        parser.error("provide exactly one of positional SOURCE or --run-root")
    source = (args.source if args.source is not None else args.run_root).resolve()
    payload = analyze_source(
        source,
        scope=args.scope,
        relative_tolerance=args.relative_tolerance,
        absolute_tolerance=args.absolute_tolerance,
        legacy_tie_tolerance=args.legacy_tie_tolerance,
    )
    if args.output_dir is None:
        output_dir = (
            source / "analysis" / "policy_replay"
            if source.is_dir()
            else source.parent / "policy_replay"
        )
    else:
        output_dir = args.output_dir.resolve()
    json_path, csv_path = write_outputs(payload, output_dir)
    concise = {
        "artifact_classification": ARTIFACT_CLASSIFICATION,
        "json": str(json_path),
        "csv": str(csv_path),
        "lane_summaries": payload["lane_summaries"],
    }
    print(json.dumps(concise, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
