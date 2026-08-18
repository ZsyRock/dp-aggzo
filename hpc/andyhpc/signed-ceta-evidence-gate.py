#!/usr/bin/env python3
"""Evaluate preregistered infrastructure/scientific gates for one allocation.

The command always writes a gate report and returns zero when the input is
well-formed.  A failed scientific hypothesis is valid experiment output.  Use
``--require-pass`` only for a shell control-flow boundary before a later stage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read gate input {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise SystemExit(f"gate input is not a JSON object: {path}")
    return payload


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def offline_replay_gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    lanes = summary.get("lane_summaries")
    checks = []
    if not isinstance(lanes, Mapping) or not lanes:
        checks.append(
            {
                "name": "replay_has_lanes",
                "passed": False,
                "observed": 0,
                "required": ">0",
            }
        )
    else:
        checks.append(
            {
                "name": "replay_has_lanes",
                "passed": True,
                "observed": len(lanes),
                "required": ">0",
            }
        )
        for name, row in sorted(lanes.items()):
            valid = row.get("valid_event_count", row.get("valid_events", 0))
            fraction = _finite(row.get("legacy_reproduces_logged_fraction"))
            checks.extend(
                (
                    {
                        "name": f"{name}.valid_events",
                        "passed": isinstance(valid, int) and valid > 0,
                        "observed": valid,
                        "required": ">0",
                    },
                    {
                        "name": f"{name}.legacy_reproduces_logged",
                        "passed": fraction == 1.0,
                        "observed": fraction,
                        "required": 1.0,
                    },
                )
            )
    return {
        "schema_version": 1,
        "gate": "offline_replay",
        "passed": bool(checks) and all(row["passed"] for row in checks),
        "checks": checks,
        "interpretation": (
            "This gate validates deterministic replay of the historical "
            "selector. It makes no utility claim."
        ),
    }


def _aggregate_rows(summary: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    scientific = summary.get("scientific_metrics")
    if not isinstance(scientific, Mapping):
        return []
    rows = scientific.get("aggregate_rows")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, Mapping)]


def _one_row(
    rows: Sequence[Mapping[str, Any]], **match: str
) -> Mapping[str, Any] | None:
    matches = [
        row
        for row in rows
        if all(str(row.get(key)) == value for key, value in match.items())
    ]
    return matches[0] if len(matches) == 1 else None


def _count(row: Mapping[str, Any] | None) -> int:
    """Return a non-negative aggregate count, treating malformed data as zero."""

    if row is None:
        return 0
    value = row.get("count")
    return (
        value
        if isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
        else 0
    )


def frozen_gold_gate(
    summary: Mapping[str, Any], design: Mapping[str, Any]
) -> dict[str, Any]:
    """Gate A/B/C: surface quality, raw surrogate, and Signed fidelity."""

    thresholds = design["gate"]
    rows = _aggregate_rows(summary)
    report_count = summary.get("input_report_count", 0)
    min_reports = int(thresholds["minimum_report_count"])
    state_fraction = float(thresholds["minimum_state_metric_fraction"])
    noisy_fraction = float(thresholds["minimum_noisy_metric_fraction"])
    required_state_count = (
        math.ceil(state_fraction * report_count)
        if isinstance(report_count, int) and not isinstance(report_count, bool)
        else 0
    )
    expected_noisy_count = (
        report_count * int(design["gold_signed_release_repeats"])
        if isinstance(report_count, int) and not isinstance(report_count, bool)
        else 0
    )
    required_noisy_count = math.ceil(noisy_fraction * expected_noisy_count)
    correlation = _one_row(
        rows,
        metric_family="correlation",
        metric="spearman_across_candidate_C",
        method="raw_exact",
        comparison="rho_fixed_vs_negative_eta_optimized_loss",
    )
    censoring = _one_row(
        rows,
        metric_family="right_censoring",
        metric="loss_right_censoring_rate",
    )
    noiseless_top1 = _one_row(
        rows,
        metric_family="selection_accuracy",
        metric="top_1_overlap",
        method="noiseless_signed_bins",
    )
    noiseless_rho_error = _one_row(
        rows,
        metric_family="moment_error",
        metric="rho_fixed.relative_error",
        method="noiseless_bins",
    )
    noisy_top1 = _one_row(
        rows,
        metric_family="selection_accuracy",
        metric="top_1_overlap",
        method="noisy_analytically_debiased",
    )
    noisy_correlation = _one_row(
        rows,
        metric_family="correlation",
        metric="spearman_across_candidate_C",
        method="noisy_analytically_debiased",
        comparison="noisy_rho_vs_exact_rho_fixed",
    )
    headroom = _one_row(
        rows,
        metric_family="method_regret",
        metric="one_step_loss_regret",
        method="baseline",
        eta_policy="baseline_eta",
    )
    raw_regret = _one_row(
        rows,
        metric_family="method_regret",
        metric="one_step_loss_regret",
        method="raw_exact_rho_fixed",
        eta_policy="best_empirical_eta_on_grid",
    )
    eta_anchor = _one_row(
        rows,
        metric_family="learning_rate_prediction",
        metric="validity_and_correlation",
        method="anchor_baseline_C",
    )
    headroom_median = _finite(headroom.get("median")) if headroom else None
    raw_regret_median = _finite(raw_regret.get("median")) if raw_regret else None
    raw_regret_fraction = (
        raw_regret_median / headroom_median
        if raw_regret_median is not None
        and headroom_median is not None
        and headroom_median > 0
        else None
    )
    observed = {
        "report_count": report_count,
        "raw_loss_spearman_median": (
            _finite(correlation.get("median")) if correlation else None
        ),
        "loss_right_censoring_mean": (
            _finite(censoring.get("mean")) if censoring else None
        ),
        "required_state_metric_count": required_state_count,
        "expected_noisy_metric_count": expected_noisy_count,
        "required_noisy_metric_count": required_noisy_count,
        "raw_loss_spearman_count": _count(correlation),
        "loss_right_censoring_count": _count(censoring),
        "empirical_headroom_count": _count(headroom),
        "raw_regret_count": _count(raw_regret),
        "noiseless_signed_top1_count": _count(noiseless_top1),
        "noiseless_signed_top1_overlap_mean": (
            _finite(noiseless_top1.get("mean")) if noiseless_top1 else None
        ),
        "noiseless_rho_relative_error_count": _count(noiseless_rho_error),
        "noiseless_rho_relative_error_median": (
            _finite(noiseless_rho_error.get("median"))
            if noiseless_rho_error
            else None
        ),
        "noisy_signed_rho_spearman_count": _count(noisy_correlation),
        "noisy_signed_rho_spearman_median": (
            _finite(noisy_correlation.get("median"))
            if noisy_correlation
            else None
        ),
        "noisy_signed_top1_count": _count(noisy_top1),
        "noisy_signed_top1_overlap_mean": (
            _finite(noisy_top1.get("mean")) if noisy_top1 else None
        ),
        "empirical_headroom_median_regret": headroom_median,
        "raw_best_eta_median_regret": raw_regret_median,
        "raw_regret_fraction_of_headroom": raw_regret_fraction,
        "eta_anchor_invalid_rate": (
            _finite(eta_anchor.get("invalid_rate")) if eta_anchor else None
        ),
        "eta_anchor_multiplicative_error": (
            _finite(eta_anchor.get("median_multiplicative_error"))
            if eta_anchor
            else None
        ),
        "eta_anchor_sign_invalid_rate": (
            _finite(eta_anchor.get("sign_invalid_rate")) if eta_anchor else None
        ),
    }
    gate_a_checks = [
        {
            "name": "A.report_count",
            "passed": isinstance(report_count, int) and report_count >= min_reports,
            "observed": report_count,
            "required": f">={min_reports}",
        },
        {
            "name": "A.surface_metric_coverage",
            "passed": min(
                observed["loss_right_censoring_count"],
                observed["empirical_headroom_count"],
            )
            >= required_state_count,
            "observed": {
                "right_censoring": observed["loss_right_censoring_count"],
                "headroom": observed["empirical_headroom_count"],
            },
            "required": f"each>={required_state_count}",
        },
        {
            "name": "A.loss_surface_not_right_censored",
            "passed": observed["loss_right_censoring_mean"] is not None
            and observed["loss_right_censoring_mean"]
            <= float(thresholds["maximum_loss_right_censoring_rate"]),
            "observed": observed["loss_right_censoring_mean"],
            "required": (
                f"<={thresholds['maximum_loss_right_censoring_rate']}"
            ),
        },
        {
            "name": "A.empirical_headroom",
            "passed": observed["empirical_headroom_median_regret"] is not None
            and observed["empirical_headroom_median_regret"]
            >= float(thresholds["minimum_empirical_headroom"]),
            "observed": observed["empirical_headroom_median_regret"],
            "required": f">={thresholds['minimum_empirical_headroom']}",
        },
    ]
    gate_b_checks = [
        {
            "name": "B.raw_metric_coverage",
            "passed": min(
                observed["raw_loss_spearman_count"],
                observed["raw_regret_count"],
            )
            >= required_state_count,
            "observed": {
                "raw_loss_spearman": observed["raw_loss_spearman_count"],
                "raw_regret": observed["raw_regret_count"],
            },
            "required": f"each>={required_state_count}",
        },
        {
            "name": "B.raw_theory_predicts_one_step_loss",
            "passed": observed["raw_loss_spearman_median"] is not None
            and observed["raw_loss_spearman_median"]
            >= float(thresholds["minimum_raw_loss_spearman"]),
            "observed": observed["raw_loss_spearman_median"],
            "required": f">={thresholds['minimum_raw_loss_spearman']}",
        },
        {
            "name": "B.raw_regret_uses_available_headroom",
            "passed": observed["raw_regret_fraction_of_headroom"] is not None
            and observed["raw_regret_fraction_of_headroom"]
            <= float(thresholds["maximum_raw_regret_fraction_of_headroom"]),
            "observed": observed["raw_regret_fraction_of_headroom"],
            "required": (
                f"<={thresholds['maximum_raw_regret_fraction_of_headroom']}"
            ),
        },
        {
            "name": "B.eta_anchor_valid_rate",
            "passed": observed["eta_anchor_invalid_rate"] is not None
            and observed["eta_anchor_invalid_rate"]
            <= float(thresholds["maximum_eta_anchor_invalid_rate"]),
            "observed": observed["eta_anchor_invalid_rate"],
            "required": f"<={thresholds['maximum_eta_anchor_invalid_rate']}",
        },
        {
            "name": "B.eta_anchor_error",
            "passed": observed["eta_anchor_multiplicative_error"] is not None
            and observed["eta_anchor_multiplicative_error"]
            <= float(thresholds["maximum_eta_anchor_multiplicative_error"]),
            "observed": observed["eta_anchor_multiplicative_error"],
            "required": (
                f"<={thresholds['maximum_eta_anchor_multiplicative_error']}"
            ),
        },
        {
            "name": "B.eta_anchor_sign",
            "passed": observed["eta_anchor_sign_invalid_rate"] is not None
            and observed["eta_anchor_sign_invalid_rate"]
            <= float(thresholds["maximum_eta_anchor_sign_invalid_rate"]),
            "observed": observed["eta_anchor_sign_invalid_rate"],
            "required": (
                f"<={thresholds['maximum_eta_anchor_sign_invalid_rate']}"
            ),
        },
    ]
    gate_c_checks = [
        {
            "name": "C.noiseless_metric_coverage",
            "passed": observed["noiseless_signed_top1_count"]
            >= required_state_count
            and observed["noiseless_rho_relative_error_count"]
            >= required_state_count,
            "observed": {
                "top1": observed["noiseless_signed_top1_count"],
                "rho_relative_error": observed[
                    "noiseless_rho_relative_error_count"
                ],
            },
            "required": f"each>={required_state_count}",
        },
        {
            "name": "C.noiseless_rho_reconstruction",
            "passed": observed["noiseless_rho_relative_error_median"] is not None
            and observed["noiseless_rho_relative_error_median"]
            <= float(thresholds["maximum_noiseless_rho_relative_error"]),
            "observed": observed["noiseless_rho_relative_error_median"],
            "required": (
                f"<={thresholds['maximum_noiseless_rho_relative_error']}"
            ),
        },
        {
            "name": "C.noiseless_signed_preserves_top1",
            "passed": observed["noiseless_signed_top1_overlap_mean"] is not None
            and observed["noiseless_signed_top1_overlap_mean"]
            >= float(thresholds["minimum_noiseless_top1_overlap"]),
            "observed": observed["noiseless_signed_top1_overlap_mean"],
            "required": f">={thresholds['minimum_noiseless_top1_overlap']}",
        },
        {
            "name": "C.noisy_metric_coverage",
            "passed": min(
                observed["noisy_signed_rho_spearman_count"],
                observed["noisy_signed_top1_count"],
            )
            >= required_noisy_count,
            "observed": {
                "rho_spearman": observed[
                    "noisy_signed_rho_spearman_count"
                ],
                "top1": observed["noisy_signed_top1_count"],
            },
            "required": f"each>={required_noisy_count}",
        },
        {
            "name": "C.noisy_signed_preserves_raw_ranking",
            "passed": observed["noisy_signed_rho_spearman_median"] is not None
            and observed["noisy_signed_rho_spearman_median"]
            >= float(thresholds["minimum_noisy_rho_spearman"]),
            "observed": observed["noisy_signed_rho_spearman_median"],
            "required": f">={thresholds['minimum_noisy_rho_spearman']}",
        },
        {
            "name": "C.noisy_signed_preserves_loss_top1",
            "passed": observed["noisy_signed_top1_overlap_mean"] is not None
            and observed["noisy_signed_top1_overlap_mean"]
            >= float(thresholds["minimum_noisy_top1_overlap"]),
            "observed": observed["noisy_signed_top1_overlap_mean"],
            "required": f">={thresholds['minimum_noisy_top1_overlap']}",
        },
    ]
    checks = gate_a_checks + gate_b_checks + gate_c_checks
    subgates = {
        "A_empirical_surface": all(row["passed"] for row in gate_a_checks),
        "B_raw_moment_surrogate": all(row["passed"] for row in gate_b_checks),
        "C_signed_information": all(row["passed"] for row in gate_c_checks),
    }
    return {
        "schema_version": 1,
        "gate": "frozen_oracle_gold",
        "passed": all(subgates.values()),
        "subgates": subgates,
        "observed": observed,
        "thresholds": dict(thresholds),
        "checks": checks,
        "interpretation": (
            "Passing is necessary, not sufficient, for live raw control. "
            "Failure blocks live/online claims but remains useful negative evidence."
        ),
    }


def signed_local_action_gate(
    summary: Mapping[str, Any], thresholds: Mapping[str, Any]
) -> dict[str, Any]:
    """Screen the preregistered single-release three-state Signed action.

    The PAVA/plugin estimator at the actual observation window and actual
    Gaussian noise is primary.  Dense-curve Spearman remains descriptive: the
    gate asks whether the controller-level decrease/hold/expand action is
    identifiable and useful.  Release repeats estimate conditional action
    probabilities; class-support requirements are counted in distinct frozen
    states, not in Monte Carlo repeats.
    """

    primary_method = summary.get("primary_method")
    primary = summary.get("primary_metrics")
    primary = primary if isinstance(primary, Mapping) else {}
    support = primary.get("truth_state_support")
    support = support if isinstance(support, Mapping) else {}
    state_support = {
        action: (
            value
            if isinstance((value := support.get(action)), int)
            and not isinstance(value, bool)
            and value >= 0
            else 0
        )
        for action in ("decrease", "hold", "expand")
    }
    condition_rows = primary.get("condition_row_count")
    condition_rows = (
        condition_rows
        if isinstance(condition_rows, int)
        and not isinstance(condition_rows, bool)
        and condition_rows >= 0
        else 0
    )
    majority = _finite(primary.get("majority_truth_action_baseline_accuracy"))
    action_accuracy = _finite(primary.get("action_accuracy"))
    balanced_accuracy = _finite(primary.get("balanced_accuracy"))
    valid_rate = _finite(primary.get("valid_decision_rate"))
    headroom = _finite(primary.get("mean_oracle_local_loss_headroom_vs_hold"))
    regret_fraction = _finite(primary.get("mean_regret_fraction_of_headroom"))
    loss_delta = _finite(primary.get("mean_vs_hold_loss_delta"))
    nonworse = _finite(primary.get("probability_nonworse_than_hold"))
    improves_when_moves = _finite(
        primary.get("probability_improves_over_hold_when_oracle_moves")
    )
    minimum_accuracy = float(thresholds["minimum_action_accuracy"])
    accuracy_margin = float(
        thresholds["minimum_action_accuracy_margin_over_majority"]
    )
    required_accuracy = (
        max(minimum_accuracy, majority + accuracy_margin)
        if majority is not None
        else None
    )
    observed = {
        "primary_method": primary_method,
        "primary_condition": summary.get("primary_definition"),
        "condition_row_count": condition_rows,
        "valid_decision_rate": valid_rate,
        "truth_state_support": state_support,
        "majority_truth_action_baseline_accuracy": majority,
        "action_accuracy": action_accuracy,
        "required_action_accuracy": required_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "mean_oracle_local_loss_headroom_vs_hold": headroom,
        "mean_regret_fraction_of_headroom": regret_fraction,
        "mean_vs_hold_loss_delta": loss_delta,
        "probability_nonworse_than_hold": nonworse,
        "probability_improves_over_hold_when_oracle_moves": improves_when_moves,
        "median_state_spearman_vs_raw_exact": _finite(
            primary.get("median_state_spearman_vs_raw_exact")
        ),
    }
    checks = [
        {
            "name": "C_action.primary_method_preregistered",
            "passed": primary_method == "noisy_pava_plugin",
            "observed": primary_method,
            "required": "noisy_pava_plugin",
        },
        {
            "name": "C_action.state_coverage",
            "passed": condition_rows
            >= int(thresholds["minimum_action_condition_rows"]),
            "observed": condition_rows,
            "required": f">={thresholds['minimum_action_condition_rows']}",
        },
        {
            "name": "C_action.valid_release_decisions",
            "passed": valid_rate is not None
            and valid_rate >= float(thresholds["minimum_action_valid_rate"]),
            "observed": valid_rate,
            "required": f">={thresholds['minimum_action_valid_rate']}",
        },
        {
            "name": "C_action.three_state_support",
            "passed": min(state_support.values())
            >= int(thresholds["minimum_action_states_per_class"]),
            "observed": state_support,
            "required": (
                "each>="
                f"{thresholds['minimum_action_states_per_class']} distinct states"
            ),
        },
        {
            "name": "C_action.balanced_accuracy",
            "passed": balanced_accuracy is not None
            and balanced_accuracy
            >= float(thresholds["minimum_action_balanced_accuracy"]),
            "observed": balanced_accuracy,
            "required": f">={thresholds['minimum_action_balanced_accuracy']}",
        },
        {
            "name": "C_action.accuracy_beats_majority",
            "passed": action_accuracy is not None
            and required_accuracy is not None
            and action_accuracy >= required_accuracy,
            "observed": action_accuracy,
            "required": required_accuracy,
        },
        {
            "name": "C_action.usable_loss_headroom",
            "passed": headroom is not None
            and headroom >= float(thresholds["minimum_action_loss_headroom"]),
            "observed": headroom,
            "required": f">={thresholds['minimum_action_loss_headroom']}",
        },
        {
            "name": "C_action.regret_fraction",
            "passed": regret_fraction is not None
            and regret_fraction
            <= float(thresholds["maximum_action_regret_fraction"]),
            "observed": regret_fraction,
            "required": f"<={thresholds['maximum_action_regret_fraction']}",
        },
        {
            "name": "C_action.mean_loss_not_worse_than_hold",
            "passed": loss_delta is not None
            and loss_delta <= float(thresholds["maximum_action_vs_hold_delta"]),
            "observed": loss_delta,
            "required": f"<={thresholds['maximum_action_vs_hold_delta']}",
        },
        {
            "name": "C_action.nonworse_probability",
            "passed": nonworse is not None
            and nonworse >= float(thresholds["minimum_action_nonworse_rate"]),
            "observed": nonworse,
            "required": f">={thresholds['minimum_action_nonworse_rate']}",
        },
        {
            "name": "C_action.improves_when_oracle_moves",
            "passed": improves_when_moves is not None
            and improves_when_moves
            >= float(thresholds["minimum_action_improve_when_move_rate"]),
            "observed": improves_when_moves,
            "required": (
                f">={thresholds['minimum_action_improve_when_move_rate']}"
            ),
        },
    ]
    return {
        "schema_version": 1,
        "gate": "signed_local_action",
        "passed": all(check["passed"] for check in checks),
        "observed": observed,
        "checks": checks,
        "interpretation": (
            "This is a go/no-go screen for a three-state release-only action, "
            "not final training-utility evidence. Spearman is secondary and "
            "Monte Carlo releases are not counted as independent states."
        ),
    }


def frozen_gold_with_action_gate(
    summary: Mapping[str, Any],
    expansion_summary: Mapping[str, Any],
    design: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine surface/raw-surrogate gates with the action-level Signed gate."""

    legacy = frozen_gold_gate(summary, design)
    action = signed_local_action_gate(expansion_summary, design["gate"])
    retained_checks = [
        check
        for check in legacy["checks"]
        if str(check.get("name", "")).startswith(("A.", "B."))
    ]
    subgates = {
        "A_empirical_surface": legacy["subgates"]["A_empirical_surface"],
        "B_raw_moment_surrogate": legacy["subgates"]["B_raw_moment_surrogate"],
        "C_signed_local_action": action["passed"],
    }
    return {
        "schema_version": 2,
        "gate": "frozen_oracle_gold",
        "passed": all(subgates.values()),
        "subgates": subgates,
        "checks": retained_checks + action["checks"],
        "observed": {
            "surface_and_raw": legacy["observed"],
            "signed_local_action": action["observed"],
            "legacy_dense_signed_ranking_diagnostic": {
                "passed_under_old_gate": legacy["subgates"][
                    "C_signed_information"
                ],
                "not_used_as_current_go_no_go": True,
            },
        },
        "thresholds": dict(design["gate"]),
        "interpretation": (
            "A/B retain the expanded oracle-surface and raw-surrogate checks. "
            "C uses the preregistered local Signed action because dense C-grid "
            "Spearman is now a secondary diagnostic. Passing remains necessary, "
            "not sufficient, for a live controller."
        ),
    }


def _live_event_diagnostics(path: Path) -> dict[str, Any]:
    event_count = 0
    valid_count = 0
    boundary_count = 0
    flat_count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event_type") != "training_mechanism_release":
                continue
            oracle = event.get("oracle_ceta_non_private")
            if not isinstance(oracle, Mapping):
                continue
            raw = oracle.get("raw_oracle")
            selection = raw.get("unrestricted") if isinstance(raw, Mapping) else None
            if not isinstance(selection, Mapping):
                continue
            event_count += 1
            if selection.get("valid") is True:
                valid_count += 1
            if any(
                selection.get(name) is True
                for name in (
                    "selected_C_at_lower_bound",
                    "selected_C_at_upper_bound",
                    "selected_eta_at_lower_bound",
                    "selected_eta_at_upper_bound",
                    "selected_at_right_boundary",
                )
            ):
                boundary_count += 1
            if selection.get("flat_objective") is True:
                flat_count += 1
    return {
        "event_count": event_count,
        "valid_count": valid_count,
        "boundary_count": boundary_count,
        "boundary_rate": boundary_count / event_count if event_count else None,
        "flat_count": flat_count,
        "flat_rate": flat_count / event_count if event_count else None,
    }


def corrected_raw_live_gate(
    summary: Mapping[str, Any], events: Path, thresholds: Mapping[str, Any]
) -> dict[str, Any]:
    comparisons = summary.get("paired_loss_comparisons")
    comparisons = comparisons if isinstance(comparisons, Mapping) else {}

    def paired_comparison(name: str) -> Mapping[str, Any]:
        row = comparisons.get(name)
        return row if isinstance(row, Mapping) else {}

    comparison = paired_comparison("adaptive_vs_fixed")
    comparison_c_only = paired_comparison("adaptive_vs_c_only")
    comparison_eta_only = paired_comparison("adaptive_vs_eta_only")
    diagnostics = _live_event_diagnostics(events)
    lanes = summary.get("lanes")
    adaptive = lanes.get("adaptive") if isinstance(lanes, Mapping) else None
    adaptive = adaptive if isinstance(adaptive, Mapping) else {}
    signed = adaptive.get("primary_signed_vs_raw_common_visible")
    signed = signed if isinstance(signed, Mapping) else {}
    signed_noiseless = signed.get("signed_noiseless")
    signed_noiseless = (
        signed_noiseless if isinstance(signed_noiseless, Mapping) else {}
    )
    signed_noisy = signed.get("signed_noisy_raw_affine")
    signed_noisy = signed_noisy if isinstance(signed_noisy, Mapping) else {}
    contract = adaptive.get("estimator_contract_audit")
    contract = contract if isinstance(contract, Mapping) else {}

    def valid_pair_rate(row: Mapping[str, Any]) -> float | None:
        available = row.get("available_pair_count")
        valid = row.get("both_valid_pair_count")
        if (
            not isinstance(available, int)
            or isinstance(available, bool)
            or available <= 0
            or not isinstance(valid, int)
            or isinstance(valid, bool)
            or valid < 0
            or valid > available
        ):
            return None
        return valid / available

    observed = {
        "auc_difference_joint_minus_fixed": _finite(
            comparison.get("auc_difference_candidate_minus_reference")
        ),
        "mean_loss_difference_joint_minus_fixed": _finite(
            comparison.get("mean_step_loss_difference_candidate_minus_reference")
        ),
        "final_loss_difference_joint_minus_fixed": _finite(
            comparison.get("final_loss_difference_candidate_minus_reference")
        ),
        "joint_lower_loss_step_rate": _finite(
            comparison.get("candidate_lower_loss_step_rate")
        ),
        "auc_difference_joint_minus_c_only": _finite(
            comparison_c_only.get("auc_difference_candidate_minus_reference")
        ),
        "final_loss_difference_joint_minus_c_only": _finite(
            comparison_c_only.get("final_loss_difference_candidate_minus_reference")
        ),
        "joint_lower_loss_step_rate_vs_c_only": _finite(
            comparison_c_only.get("candidate_lower_loss_step_rate")
        ),
        "auc_difference_joint_minus_eta_only": _finite(
            comparison_eta_only.get("auc_difference_candidate_minus_reference")
        ),
        "final_loss_difference_joint_minus_eta_only": _finite(
            comparison_eta_only.get("final_loss_difference_candidate_minus_reference")
        ),
        "joint_lower_loss_step_rate_vs_eta_only": _finite(
            comparison_eta_only.get("candidate_lower_loss_step_rate")
        ),
        "signed_estimator_contract_verified": contract.get(
            "all_shadows_current_contract_verified_every_nonempty_step"
        ),
        "signed_noiseless_valid_pair_rate": valid_pair_rate(
            signed_noiseless
        ),
        "signed_noiseless_median_joint_log_distance": _finite(
            signed_noiseless.get("median_joint_log_euclidean_distance")
        ),
        "signed_noiseless_eta_zero_pattern_agreement_rate": _finite(
            signed_noiseless.get("eta_zero_pattern_agreement_rate")
        ),
        "signed_noiseless_joint_distance_defined_rate": _finite(
            signed_noiseless.get(
                "joint_log_distance_defined_available_pair_rate"
            )
        ),
        "signed_noisy_valid_pair_rate": valid_pair_rate(signed_noisy),
        "signed_noisy_c_agreement_rate": _finite(
            signed_noisy.get("C_selection_agreement_rate")
        ),
        "signed_noisy_eta_zero_pattern_agreement_rate": _finite(
            signed_noisy.get("eta_zero_pattern_agreement_rate")
        ),
        "signed_noisy_joint_distance_defined_rate": _finite(
            signed_noisy.get("joint_log_distance_defined_available_pair_rate")
        ),
        "signed_noisy_median_joint_log_distance": _finite(
            signed_noisy.get("median_joint_log_euclidean_distance")
        ),
        "signed_noisy_mean_joint_log_distance": _finite(
            signed_noisy.get("mean_joint_log_euclidean_distance")
        ),
        **diagnostics,
    }
    checks = [
        {
            "name": "live.paired_comparison_valid",
            "passed": comparison.get("valid") is True,
            "observed": comparison.get("valid"),
            "required": True,
        },
        {
            "name": "live.c_only_paired_comparison_valid",
            "passed": comparison_c_only.get("valid") is True,
            "observed": comparison_c_only.get("valid"),
            "required": True,
        },
        {
            "name": "live.eta_only_paired_comparison_valid",
            "passed": comparison_eta_only.get("valid") is True,
            "observed": comparison_eta_only.get("valid"),
            "required": True,
        },
        {
            "name": "live.AUC_not_worse",
            "passed": observed["auc_difference_joint_minus_fixed"] is not None
            and observed["auc_difference_joint_minus_fixed"]
            <= float(thresholds["maximum_live_auc_difference"]),
            "observed": observed["auc_difference_joint_minus_fixed"],
            "required": f"<={thresholds['maximum_live_auc_difference']}",
        },
        {
            "name": "live.step_win_rate",
            "passed": observed["joint_lower_loss_step_rate"] is not None
            and observed["joint_lower_loss_step_rate"]
            >= float(thresholds["minimum_live_lower_loss_rate"]),
            "observed": observed["joint_lower_loss_step_rate"],
            "required": f">={thresholds['minimum_live_lower_loss_rate']}",
        },
        {
            "name": "live.final_loss_not_worse",
            "passed": observed["final_loss_difference_joint_minus_fixed"] is not None
            and observed["final_loss_difference_joint_minus_fixed"]
            <= float(thresholds["maximum_live_final_loss_difference"]),
            "observed": observed["final_loss_difference_joint_minus_fixed"],
            "required": (
                f"<={thresholds['maximum_live_final_loss_difference']}"
            ),
        },
        {
            "name": "live.AUC_not_worse_than_c_only",
            "passed": observed["auc_difference_joint_minus_c_only"] is not None
            and observed["auc_difference_joint_minus_c_only"]
            <= float(thresholds["maximum_live_auc_difference"]),
            "observed": observed["auc_difference_joint_minus_c_only"],
            "required": f"<={thresholds['maximum_live_auc_difference']}",
        },
        {
            "name": "live.step_win_rate_vs_c_only",
            "passed": observed["joint_lower_loss_step_rate_vs_c_only"] is not None
            and observed["joint_lower_loss_step_rate_vs_c_only"]
            >= float(thresholds["minimum_live_lower_loss_rate"]),
            "observed": observed["joint_lower_loss_step_rate_vs_c_only"],
            "required": f">={thresholds['minimum_live_lower_loss_rate']}",
        },
        {
            "name": "live.final_loss_not_worse_than_c_only",
            "passed": observed["final_loss_difference_joint_minus_c_only"]
            is not None
            and observed["final_loss_difference_joint_minus_c_only"]
            <= float(thresholds["maximum_live_final_loss_difference"]),
            "observed": observed["final_loss_difference_joint_minus_c_only"],
            "required": (
                f"<={thresholds['maximum_live_final_loss_difference']}"
            ),
        },
        {
            "name": "live.AUC_not_worse_than_eta_only",
            "passed": observed["auc_difference_joint_minus_eta_only"] is not None
            and observed["auc_difference_joint_minus_eta_only"]
            <= float(thresholds["maximum_live_auc_difference"]),
            "observed": observed["auc_difference_joint_minus_eta_only"],
            "required": f"<={thresholds['maximum_live_auc_difference']}",
        },
        {
            "name": "live.step_win_rate_vs_eta_only",
            "passed": observed["joint_lower_loss_step_rate_vs_eta_only"] is not None
            and observed["joint_lower_loss_step_rate_vs_eta_only"]
            >= float(thresholds["minimum_live_lower_loss_rate"]),
            "observed": observed["joint_lower_loss_step_rate_vs_eta_only"],
            "required": f">={thresholds['minimum_live_lower_loss_rate']}",
        },
        {
            "name": "live.final_loss_not_worse_than_eta_only",
            "passed": observed["final_loss_difference_joint_minus_eta_only"]
            is not None
            and observed["final_loss_difference_joint_minus_eta_only"]
            <= float(thresholds["maximum_live_final_loss_difference"]),
            "observed": observed["final_loss_difference_joint_minus_eta_only"],
            "required": (
                f"<={thresholds['maximum_live_final_loss_difference']}"
            ),
        },
        {
            "name": "live.boundary_rate",
            "passed": observed["boundary_rate"] is not None
            and observed["boundary_rate"]
            <= float(thresholds["maximum_live_boundary_rate"]),
            "observed": observed["boundary_rate"],
            "required": f"<={thresholds['maximum_live_boundary_rate']}",
        },
        {
            "name": "live.flat_objective_rate",
            "passed": observed["flat_rate"] is not None
            and observed["flat_rate"]
            <= float(thresholds["maximum_live_flat_rate"]),
            "observed": observed["flat_rate"],
            "required": f"<={thresholds['maximum_live_flat_rate']}",
        },
        {
            "name": "live.signed_estimator_contract",
            "passed": observed["signed_estimator_contract_verified"] is True,
            "observed": observed["signed_estimator_contract_verified"],
            "required": True,
        },
        {
            "name": "live.signed_noiseless_valid_rate",
            "passed": observed["signed_noiseless_valid_pair_rate"] is not None
            and observed["signed_noiseless_valid_pair_rate"]
            >= float(
                thresholds["minimum_live_signed_noiseless_valid_rate"]
            ),
            "observed": observed["signed_noiseless_valid_pair_rate"],
            "required": (
                f">={thresholds['minimum_live_signed_noiseless_valid_rate']}"
            ),
        },
        {
            "name": "live.signed_noiseless_joint_distance",
            "passed": observed[
                "signed_noiseless_median_joint_log_distance"
            ]
            is not None
            and observed["signed_noiseless_median_joint_log_distance"]
            <= float(
                thresholds[
                    "maximum_live_signed_noiseless_median_joint_log_distance"
                ]
            ),
            "observed": observed[
                "signed_noiseless_median_joint_log_distance"
            ],
            "required": (
                "<="
                f"{thresholds['maximum_live_signed_noiseless_median_joint_log_distance']}"
            ),
        },
        {
            "name": "live.signed_noiseless_eta_zero_pattern_agreement",
            "passed": observed[
                "signed_noiseless_eta_zero_pattern_agreement_rate"
            ]
            is not None
            and observed["signed_noiseless_eta_zero_pattern_agreement_rate"]
            >= float(
                thresholds[
                    "minimum_live_signed_noiseless_eta_zero_pattern_agreement_rate"
                ]
            ),
            "observed": observed[
                "signed_noiseless_eta_zero_pattern_agreement_rate"
            ],
            "required": (
                ">="
                f"{thresholds['minimum_live_signed_noiseless_eta_zero_pattern_agreement_rate']}"
            ),
        },
        {
            "name": "live.signed_noiseless_joint_distance_coverage",
            "passed": observed[
                "signed_noiseless_joint_distance_defined_rate"
            ]
            is not None
            and observed["signed_noiseless_joint_distance_defined_rate"]
            >= float(
                thresholds[
                    "minimum_live_signed_noiseless_joint_distance_defined_rate"
                ]
            ),
            "observed": observed[
                "signed_noiseless_joint_distance_defined_rate"
            ],
            "required": (
                ">="
                f"{thresholds['minimum_live_signed_noiseless_joint_distance_defined_rate']}"
            ),
        },
        {
            "name": "live.signed_noisy_valid_rate",
            "passed": observed["signed_noisy_valid_pair_rate"] is not None
            and observed["signed_noisy_valid_pair_rate"]
            >= float(thresholds["minimum_live_signed_noisy_valid_rate"]),
            "observed": observed["signed_noisy_valid_pair_rate"],
            "required": (
                f">={thresholds['minimum_live_signed_noisy_valid_rate']}"
            ),
        },
        {
            "name": "live.signed_noisy_c_agreement",
            "passed": observed["signed_noisy_c_agreement_rate"] is not None
            and observed["signed_noisy_c_agreement_rate"]
            >= float(
                thresholds["minimum_live_signed_noisy_c_agreement_rate"]
            ),
            "observed": observed["signed_noisy_c_agreement_rate"],
            "required": (
                f">={thresholds['minimum_live_signed_noisy_c_agreement_rate']}"
            ),
        },
        {
            "name": "live.signed_noisy_eta_zero_pattern_agreement",
            "passed": observed[
                "signed_noisy_eta_zero_pattern_agreement_rate"
            ]
            is not None
            and observed["signed_noisy_eta_zero_pattern_agreement_rate"]
            >= float(
                thresholds[
                    "minimum_live_signed_noisy_eta_zero_pattern_agreement_rate"
                ]
            ),
            "observed": observed[
                "signed_noisy_eta_zero_pattern_agreement_rate"
            ],
            "required": (
                ">="
                f"{thresholds['minimum_live_signed_noisy_eta_zero_pattern_agreement_rate']}"
            ),
        },
        {
            "name": "live.signed_noisy_joint_distance_coverage",
            "passed": observed[
                "signed_noisy_joint_distance_defined_rate"
            ]
            is not None
            and observed["signed_noisy_joint_distance_defined_rate"]
            >= float(
                thresholds[
                    "minimum_live_signed_noisy_joint_distance_defined_rate"
                ]
            ),
            "observed": observed[
                "signed_noisy_joint_distance_defined_rate"
            ],
            "required": (
                ">="
                f"{thresholds['minimum_live_signed_noisy_joint_distance_defined_rate']}"
            ),
        },
        {
            "name": "live.signed_noisy_median_joint_distance",
            "passed": observed[
                "signed_noisy_median_joint_log_distance"
            ]
            is not None
            and observed["signed_noisy_median_joint_log_distance"]
            <= float(
                thresholds[
                    "maximum_live_signed_noisy_median_joint_log_distance"
                ]
            ),
            "observed": observed[
                "signed_noisy_median_joint_log_distance"
            ],
            "required": (
                "<="
                f"{thresholds['maximum_live_signed_noisy_median_joint_log_distance']}"
            ),
        },
        {
            "name": "live.signed_noisy_mean_joint_distance",
            "passed": observed["signed_noisy_mean_joint_log_distance"]
            is not None
            and observed["signed_noisy_mean_joint_log_distance"]
            <= float(
                thresholds[
                    "maximum_live_signed_noisy_mean_joint_log_distance"
                ]
            ),
            "observed": observed["signed_noisy_mean_joint_log_distance"],
            "required": (
                "<="
                f"{thresholds['maximum_live_signed_noisy_mean_joint_log_distance']}"
            ),
        },
    ]
    return {
        "schema_version": 1,
        "gate": "corrected_raw_live",
        "passed": all(row["passed"] for row in checks),
        "observed": observed,
        "thresholds": dict(thresholds),
        "checks": checks,
        "interpretation": (
            "A 40-step paired pilot that is non-inferior to fixed and both "
            "single-component ablations, plus same-state Signed-to-raw joint-"
            "selection transfer, is a go/no-go screen, not final utility proof."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("offline_replay", "frozen_oracle_gold", "corrected_raw_live"),
        required=True,
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--expansion-input", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    summary = _load(args.input.resolve())
    if args.stage == "offline_replay":
        result = offline_replay_gate(summary)
    else:
        if args.manifest is None:
            parser.error(f"{args.stage} requires --manifest")
        manifest = _load(args.manifest.resolve())
        if args.stage == "frozen_oracle_gold":
            if args.expansion_input is None:
                result = frozen_gold_gate(summary, manifest["design"])
            else:
                result = frozen_gold_with_action_gate(
                    summary,
                    _load(args.expansion_input.resolve()),
                    manifest["design"],
                )
        else:
            if args.events is None:
                parser.error("corrected_raw_live requires --events")
            result = corrected_raw_live_gate(
                summary, args.events.resolve(), manifest["design"]["gate"]
            )
    result["evaluated_utc"] = _utc_now()
    result["input"] = str(args.input.resolve())
    _atomic_json(args.output.resolve(), result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if args.require_pass and not result["passed"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
