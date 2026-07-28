#!/usr/bin/env python3
"""Aggregate every-step oracle-MSE diagnostics over independent trajectories.

Each input JSONL file is one randomized training trajectory.  Optimizer steps
within a trajectory are repeated, dependent observations; this script first
reduces every trajectory to one row and only then forms confidence intervals
over trajectories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from dp_aggzo.oracle_every_step import (
    EXPECTED_MULTIPLIERS,
    PRIVACY_CLASSIFICATION,
    analyze_compact_records,
    load_compact_records,
)


# Two-sided 95% Student-t critical values for df=1..30.  Twelve trajectories
# use df=11; the complete small table keeps the analyzer useful for smoke runs.
_T_975 = (
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
)


def _finite(name: str, value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return float(math.fsum(values) / len(values))


def _mean_ci(
    values: Sequence[float],
    *,
    null: Optional[float] = None,
    favorable_direction: Optional[str] = None,
) -> dict[str, Any]:
    """Summarize one scalar per independent trajectory."""

    if not values:
        return {
            "independent_trajectory_count": 0,
            "mean": None,
            "sample_std": None,
            "confidence_interval_95": None,
            "null_value": null,
            "favorable_direction": favorable_direction,
            "favorable_ci_excludes_null": None,
        }
    checked = [_finite("trajectory metric", value) for value in values]
    mean = _mean(checked)
    sample_std = statistics.stdev(checked) if len(checked) > 1 else None
    interval = None
    if sample_std is not None:
        df = len(checked) - 1
        critical = _T_975[df - 1] if df <= len(_T_975) else 1.96
        half_width = critical * sample_std / math.sqrt(len(checked))
        interval = {
            "method": "trajectory_unit_student_t",
            "degrees_of_freedom": df,
            "lower": mean - half_width,
            "upper": mean + half_width,
        }
    if favorable_direction not in {None, "greater", "less"}:
        raise ValueError("favorable_direction must be greater, less, or None")
    favorable = None
    if interval is not None and null is not None and favorable_direction is not None:
        favorable = bool(
            interval["lower"] > null
            if favorable_direction == "greater"
            else interval["upper"] < null
        )
    return {
        "independent_trajectory_count": len(checked),
        "mean": mean,
        "sample_std": sample_std,
        "confidence_interval_95": interval,
        "null_value": null,
        "favorable_direction": favorable_direction,
        "favorable_ci_excludes_null": favorable,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trajectory_row(source: Path, expected_states: int) -> dict[str, Any]:
    records = load_compact_records(source)
    summary = analyze_compact_records(records)
    if summary["state_count"] != expected_states:
        raise ValueError(
            f"{source} has {summary['state_count']} states; expected {expected_states}"
        )
    if (
        summary["first_state_step"] != 0
        or summary["last_state_step"] != expected_states - 1
        or not summary["all_intermediate_steps_present"]
    ):
        raise ValueError(f"{source} is not a complete 0..{expected_states - 1} series")
    controller = summary["oracle_controller_audit"]
    if (
        controller["enabled_state_count"] != expected_states
        or controller["target_matched_state_count"] != expected_states
        or not controller["all_enabled_states_matched"]
    ):
        raise ValueError(
            f"{source} does not prove same-step oracle-C control at every state"
        )

    spearmans: list[float] = []
    concordances: list[float] = []
    regrets: list[float] = []
    winner_share = [0.0] * len(EXPECTED_MULTIPLIERS)
    winner_eligible = [0] * len(EXPECTED_MULTIPLIERS)
    c_mse_best = 0
    c_mse_unique = 0
    selection_informative_states = 0
    selection_excluded_steps: list[int] = []
    deltas = {index: [] for index in range(len(EXPECTED_MULTIPLIERS)) if index != 2}
    for record in records:
        if record.get("privacy_classification") != PRIVACY_CLASSIFICATION:
            raise ValueError(f"{source} has a record without NON-PRIVATE classification")
        arms = sorted(record["arms"], key=lambda arm: int(arm["arm_index"]))
        mean_losses = [
            _finite("mean probe loss", arm["mean_probe_loss_over_antithetic_pairs"])
            for arm in arms
        ]
        within = record["within_step"]["controller_domain_feasible_arms"]
        eligible = [int(index) for index in within["eligible_arm_indices"]]
        if not bool(within.get("selection_informative")):
            selection_excluded_steps.append(int(record["state_step"]))
            continue
        selection_informative_states += 1
        winners = [int(index) for index in within["best_mean_probe_loss_arm_indices"]]
        for index in eligible:
            winner_eligible[index] += 1
        for winner in winners:
            winner_share[winner] += 1.0 / len(winners)
        c_mse_best += int(2 in winners)
        c_mse_unique += int(winners == [2])
        regrets.append(_finite("C_MSE regret", within["c_mse_mean_probe_loss_regret"]))
        rho = within.get("spearman_theory_mse_vs_mean_probe_loss")
        if rho is not None:
            spearmans.append(_finite("Spearman", rho))
        concordance = within["pairwise_concordance"].get(
            "lower_mse_lower_loss_fraction"
        )
        if concordance is not None:
            concordances.append(_finite("concordance", concordance))
        for index in deltas:
            if index in eligible:
                deltas[index].append(mean_losses[2] - mean_losses[index])

    count = len(records)
    return {
        "source": str(source.resolve()),
        "source_sha256": _sha256_file(source),
        "state_count": count,
        "selection_metric_scope": "controller_search_domain_feasible_arms",
        "selection_informative_state_count": selection_informative_states,
        "selection_excluded_state_count": count - selection_informative_states,
        "selection_excluded_state_steps": selection_excluded_steps,
        "boundary_censored_state_count": summary["boundary_censoring"][
            "censored_state_count"
        ],
        "boundary_censored_state_fraction": summary["boundary_censoring"][
            "censored_state_fraction"
        ],
        "descriptive_comparison_scopes": summary["comparison_scopes"],
        "informative_spearman_state_count": len(spearmans),
        "informative_concordance_state_count": len(concordances),
        "mean_within_step_spearman": None if not spearmans else _mean(spearmans),
        "mean_within_step_concordance": (
            None if not concordances else _mean(concordances)
        ),
        "c_mse_best_or_tied_step_fraction": (
            None
            if selection_informative_states == 0
            else c_mse_best / selection_informative_states
        ),
        "c_mse_unique_best_step_fraction": (
            None
            if selection_informative_states == 0
            else c_mse_unique / selection_informative_states
        ),
        "mean_c_mse_probe_loss_regret": None if not regrets else _mean(regrets),
        "winner_fraction_by_threshold_ratio": [
            {
                "threshold_ratio": ratio,
                "eligible_selection_informative_state_count": winner_eligible[index],
                "fractional_winner_fraction": (
                    None
                    if winner_eligible[index] == 0
                    else winner_share[index] / winner_eligible[index]
                ),
            }
            for index, ratio in enumerate(EXPECTED_MULTIPLIERS)
        ],
        "mean_c_mse_loss_minus_comparator": [
            {
                "other_threshold_ratio": EXPECTED_MULTIPLIERS[index],
                "eligible_selection_informative_state_count": len(deltas[index]),
                "mean": None if not deltas[index] else _mean(deltas[index]),
                "favorable_direction": "negative",
            }
            for index in deltas
        ],
        "controller_enabled_and_matched_every_step": True,
    }


def analyze_trajectories(
    sources: Iterable[Path], *, expected_states: int = 1000
) -> dict[str, Any]:
    paths = [Path(source) for source in sources]
    if not paths:
        raise ValueError("at least one trajectory JSONL is required")
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("trajectory JSONL paths must be unique")
    rows = [_trajectory_row(path, expected_states) for path in paths]
    source_hashes = [str(row["source_sha256"]) for row in rows]
    if len(set(source_hashes)) != len(source_hashes):
        raise ValueError(
            "trajectory JSONL contents must be unique; duplicate source SHA256 "
            "cannot be treated as independent trajectories"
        )

    def values(name: str) -> list[float]:
        return [float(row[name]) for row in rows if row[name] is not None]

    winner_aggregate = []
    for index, ratio in enumerate(EXPECTED_MULTIPLIERS):
        winner_aggregate.append(
            {
                "threshold_ratio": ratio,
                "trajectory_unit_fractional_winner_fraction": _mean_ci(
                    [
                        row["winner_fraction_by_threshold_ratio"][index][
                            "fractional_winner_fraction"
                        ]
                        for row in rows
                        if row["winner_fraction_by_threshold_ratio"][index][
                            "fractional_winner_fraction"
                        ]
                        is not None
                    ]
                ),
            }
        )
    comparisons = []
    comparison_indexes = [0, 1, 3, 4]
    for position, arm_index in enumerate(comparison_indexes):
        comparisons.append(
            {
                "other_threshold_ratio": EXPECTED_MULTIPLIERS[arm_index],
                "trajectory_unit_mean_c_mse_loss_minus_comparator": _mean_ci(
                    [
                        row["mean_c_mse_loss_minus_comparator"][position]["mean"]
                        for row in rows
                        if row["mean_c_mse_loss_minus_comparator"][position][
                            "mean"
                        ]
                        is not None
                    ],
                    null=0.0,
                    favorable_direction="less",
                ),
                "favorable_direction": "negative",
            }
        )

    scope_names = (
        "all_states_all_five_arms",
        "all_states_controller_domain_feasible_arms",
        "non_censored_states_all_five_arms",
    )
    scope_aggregates = {}
    for scope_name in scope_names:
        scope_rows = [
            row["descriptive_comparison_scopes"][scope_name] for row in rows
        ]

        def scope_metric(path: Sequence[str]) -> list[float]:
            collected: list[float] = []
            for scope_row in scope_rows:
                value: Any = scope_row
                for key in path:
                    value = value[key]
                if value is not None:
                    collected.append(float(value))
            return collected

        scope_aggregates[scope_name] = {
            "comparison_scope": scope_rows[0]["comparison_scope"],
            "trajectory_unit_selected_state_fraction": _mean_ci(
                [
                    float(scope_row["state_count"]) / expected_states
                    for scope_row in scope_rows
                ]
            ),
            "trajectory_unit_selection_informative_state_fraction": _mean_ci(
                [
                    float(scope_row["selection_informative_state_count"])
                    / expected_states
                    for scope_row in scope_rows
                ]
            ),
            "mean_within_step_spearman": _mean_ci(
                scope_metric(("within_step_spearman", "mean")),
                null=0.0,
                favorable_direction="greater",
            ),
            "mean_within_step_lower_mse_lower_loss_concordance": _mean_ci(
                scope_metric(
                    ("within_step_lower_mse_lower_loss_concordance", "mean")
                ),
                null=0.5,
                favorable_direction="greater",
            ),
            "c_mse_best_or_tied_step_fraction": _mean_ci(
                scope_metric(("c_mse_best_or_tied_mean_probe_loss", "fraction"))
            ),
            "mean_c_mse_probe_loss_regret": _mean_ci(
                scope_metric(("c_mse_mean_probe_loss_regret", "mean")),
                null=0.0,
            ),
            "winner_fraction_by_threshold_ratio": [
                {
                    "threshold_ratio": ratio,
                    "trajectory_unit_fractional_winner_fraction": _mean_ci(
                        [
                            float(
                                scope_row["winner_by_threshold_ratio"][index][
                                    "fractional_winner_fraction_when_eligible"
                                ]
                            )
                            for scope_row in scope_rows
                            if scope_row["winner_by_threshold_ratio"][index][
                                "fractional_winner_fraction_when_eligible"
                            ]
                            is not None
                        ]
                    ),
                }
                for index, ratio in enumerate(EXPECTED_MULTIPLIERS)
            ],
        }

    return {
        "schema_version": 1,
        "analysis_type": "multi_trajectory_every_step_oracle_mse_loss_alignment",
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "analysis_only_warning": (
            "OWNER-ONLY NON-PRIVATE experiment. Every trajectory uses an exact "
            "current-private-batch C_MSE to control the same training step."
        ),
        "independent_unit": "randomized_oracle_controlled_training_trajectory",
        "independent_trajectory_count": len(rows),
        "trajectory_independence_audit": {
            "unique_paths": True,
            "unique_source_sha256": True,
            "seed_identity_available_in_compact_stream": False,
            "limitation": (
                "Distinct content hashes reject copied trajectories, but compact "
                "JSONL currently does not independently expose seed identities; "
                "the preregistered manifest remains the seed-identity authority."
            ),
        },
        "dependent_nested_unit": "optimizer_step_within_trajectory",
        "expected_state_count_per_trajectory": expected_states,
        "trajectory_rows": rows,
        "primary_selection_metric_scope": (
            "all_states_controller_search_domain_feasible_arms_with_at_least_"
            "two_eligible_arms"
        ),
        "trajectory_unit_aggregate_by_scope": scope_aggregates,
        "trajectory_unit_aggregate": {
            "comparison_scope": (
                "all_states_controller_search_domain_feasible_arms_with_at_"
                "least_two_eligible_arms"
            ),
            "selection_informative_state_fraction": _mean_ci(
                [
                    float(row["selection_informative_state_count"])
                    / expected_states
                    for row in rows
                ]
            ),
            "boundary_censored_state_fraction": _mean_ci(
                values("boundary_censored_state_fraction")
            ),
            "mean_within_step_spearman": _mean_ci(
                values("mean_within_step_spearman"),
                null=0.0,
                favorable_direction="greater",
            ),
            "mean_within_step_lower_mse_lower_loss_concordance": _mean_ci(
                values("mean_within_step_concordance"),
                null=0.5,
                favorable_direction="greater",
            ),
            "c_mse_best_or_tied_step_fraction": _mean_ci(
                values("c_mse_best_or_tied_step_fraction")
            ),
            "c_mse_unique_best_step_fraction": _mean_ci(
                values("c_mse_unique_best_step_fraction")
            ),
            "mean_c_mse_probe_loss_regret": _mean_ci(
                values("mean_c_mse_probe_loss_regret"),
                null=0.0,
                favorable_direction=None,
            ),
            "winner_fraction_by_threshold_ratio": winner_aggregate,
            "c_mse_vs_comparator_loss": comparisons,
        },
        "interpretation": (
            "Primary winner, regret, and C-vs-comparator inference uses only "
            "controller-domain feasible comparisons with at least two eligible "
            "arms. All-five-arm association is retained as a sensitivity analysis, "
            "and non-censored all-five results are reported separately. Positive "
            "association, concordance above 0.5, frequent C_MSE wins, and small "
            "regret support the local surrogate but do not prove final utility."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--expected-states", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.expected_states <= 0:
        parser.error("--expected-states must be positive")
    report = analyze_trajectories(args.sources, expected_states=args.expected_states)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
