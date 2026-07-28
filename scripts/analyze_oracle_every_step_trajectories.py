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
from typing import Any, Iterable, Mapping, Optional, Sequence

from dp_aggzo.oracle_every_step import (
    PRIVACY_CLASSIFICATION,
    analyze_compact_records,
    load_compact_records,
)


TRAINING_POLICIES = ("oracle_c_mse", "fixed")
LEGACY_FIVE_ARM_MULTIPLIERS = (0.25, 0.5, 1.0, 1.5, 2.0)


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


def _validated_training_policy(
    training_policy: str,
    expected_training_threshold: Optional[float],
) -> tuple[str, Optional[float]]:
    policy = str(training_policy)
    if policy not in TRAINING_POLICIES:
        raise ValueError(
            "training_policy must be exactly one of: oracle_c_mse, fixed"
        )
    if policy == "fixed":
        if expected_training_threshold is None:
            raise ValueError(
                "expected_training_threshold is required for fixed training_policy"
            )
        threshold = _finite(
            "expected_training_threshold", expected_training_threshold
        )
        if threshold <= 0.0:
            raise ValueError("expected_training_threshold must be positive")
        return policy, threshold
    if expected_training_threshold is not None:
        raise ValueError(
            "expected_training_threshold is only valid for fixed training_policy"
        )
    return policy, None


def _arm_identity(arm: Mapping[str, Any], index: int) -> dict[str, Any]:
    label = arm.get("arm_label")
    source = arm.get("threshold_source")
    if not isinstance(label, str) or not label:
        raise ValueError("arm design requires non-empty arm labels")
    if source not in {"c_mse_multiplier", "absolute_threshold"}:
        raise ValueError("arm design has an invalid threshold source")
    configured = _finite("configured arm value", arm.get("configured_value"))
    if configured <= 0.0:
        raise ValueError("configured arm values must be positive")
    return {
        "arm_index": index,
        "arm_label": label,
        "threshold_source": source,
        "configured_value": configured,
        # A fixed ratio is meaningful only for C_MSE-relative arms.  Absolute
        # anchors have a different C/C_MSE ratio at each optimizer state.
        "threshold_ratio": configured if source == "c_mse_multiplier" else None,
        "is_c_mse": bool(arm.get("is_c_mse")),
    }


def _arm_design(summary: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    design = summary.get("arm_design")
    if not isinstance(design, Mapping):
        raise ValueError("trajectory summary lacks schema-v3 arm_design")
    raw_arms = design.get("arms")
    if not isinstance(raw_arms, list) or not raw_arms:
        raise ValueError("trajectory arm_design must contain arms")
    arms = [_arm_identity(arm, index) for index, arm in enumerate(raw_arms)]
    labels = [arm["arm_label"] for arm in arms]
    if len(set(labels)) != len(labels):
        raise ValueError("trajectory arm labels must be unique")
    c_mse_index = int(design.get("c_mse_arm_index", -1))
    if c_mse_index not in range(len(arms)) or not arms[c_mse_index]["is_c_mse"]:
        raise ValueError("trajectory arm_design has an invalid C_MSE arm index")
    if sum(bool(arm["is_c_mse"]) for arm in arms) != 1:
        raise ValueError("trajectory arm_design requires exactly one C_MSE arm")
    return arms, c_mse_index


def _training_threshold_from_record(record: Mapping[str, Any]) -> float:
    value = record.get("training_threshold_used")
    controller = record.get("oracle_training_controller")
    if not isinstance(controller, Mapping):
        raise ValueError("record lacks oracle_training_controller audit data")
    nested_value = controller.get("threshold_used_by_same_mechanism_step")
    if value is not None and nested_value is not None:
        top_level = _finite("top-level actual training threshold", value)
        nested = _finite("nested actual training threshold", nested_value)
        if not _fixed_threshold_matches(top_level, nested):
            raise ValueError(
                "top-level and controller-audit training thresholds disagree"
            )
    if value is None:
        value = nested_value
    if value is None:
        raise ValueError("record does not identify the actual training threshold")
    threshold = _finite("actual training threshold", value)
    if threshold <= 0.0:
        raise ValueError("actual training threshold must be positive")
    return threshold


def _fixed_threshold_matches(actual: float, expected: float) -> bool:
    return math.isclose(
        actual,
        expected,
        rel_tol=1e-12,
        abs_tol=max(1e-12, 1e-12 * abs(expected)),
    )


def _normalize_legacy_five_arm_records(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Adapt schema-v2 five-arm records to the schema-v3 analysis contract.

    Historical records identified arms only by their fixed ratio and assumed
    C_MSE lived at index two.  New records carry explicit labels, sources, and
    a dynamic C_MSE index.  This narrow adapter preserves existing completed
    five-arm experiments without guessing a design for any other legacy shape.
    """

    if not records:
        return []
    first_arms = records[0].get("arms")
    if not isinstance(first_arms, list):
        raise ValueError("legacy compact record lacks threshold arms")
    labels_present = [isinstance(arm.get("arm_label"), str) for arm in first_arms]
    if all(labels_present):
        return [dict(record) for record in records]
    if any(labels_present) or len(first_arms) != len(LEGACY_FIVE_ARM_MULTIPLIERS):
        raise ValueError(
            "legacy compact records are supported only for the complete default "
            "five-arm design"
        )

    normalized: list[dict[str, Any]] = []
    labels = [f"ratio:{value:.17g}" for value in LEGACY_FIVE_ARM_MULTIPLIERS]
    for record in records:
        raw_arms = record.get("arms")
        if not isinstance(raw_arms, list) or len(raw_arms) != len(labels):
            raise ValueError("legacy five-arm design changed within a trajectory")
        arms = []
        for index, (raw_arm, multiplier, label) in enumerate(
            zip(raw_arms, LEGACY_FIVE_ARM_MULTIPLIERS, labels)
        ):
            ratio = _finite("legacy threshold ratio", raw_arm.get("threshold_ratio"))
            if not math.isclose(ratio, multiplier, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("legacy record does not use the default five-arm design")
            arm = dict(raw_arm)
            arm.update(
                {
                    "arm_index": index,
                    "arm_label": label,
                    "threshold_source": "c_mse_multiplier",
                    "configured_value": multiplier,
                    "is_c_mse": index == 2,
                }
            )
            arms.append(arm)

        converted = dict(record)
        converted.update(
            {
                "schema_version": 3,
                "arms": arms,
                "arm_count": len(arms),
                "arm_labels": labels,
                "c_mse_arm_index": 2,
            }
        )
        controller = converted.get("oracle_training_controller")
        if not isinstance(controller, Mapping):
            raise ValueError("legacy record lacks oracle controller audit data")
        converted.setdefault(
            "training_threshold_used",
            controller.get("threshold_used_by_same_mechanism_step"),
        )
        within = converted.get("within_step")
        if not isinstance(within, Mapping):
            raise ValueError("legacy record lacks within-step comparison data")
        within_copy = dict(within)
        if "all_configured_arms" not in within_copy:
            if not isinstance(within_copy.get("all_five_arms"), Mapping):
                raise ValueError("legacy record lacks its all-five-arm scope")
            within_copy["all_configured_arms"] = within_copy["all_five_arms"]
        converted["within_step"] = within_copy
        normalized.append(converted)
    return normalized


def _trajectory_row(
    source: Path,
    expected_states: int,
    *,
    training_policy: str = "oracle_c_mse",
    expected_training_threshold: Optional[float] = None,
) -> dict[str, Any]:
    policy, fixed_threshold = _validated_training_policy(
        training_policy, expected_training_threshold
    )
    records = _normalize_legacy_five_arm_records(load_compact_records(source))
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
    arm_design, c_mse_arm_index = _arm_design(summary)
    arm_count = len(arm_design)
    arm_labels = [str(arm["arm_label"]) for arm in arm_design]

    controller_enabled_count = 0
    controller_matched_count = 0
    training_thresholds: list[float] = []
    for record in records:
        controller = record.get("oracle_training_controller")
        if not isinstance(controller, Mapping):
            raise ValueError(f"{source} has a record without controller audit data")
        enabled = bool(controller.get("enabled"))
        controller_enabled_count += int(enabled)
        controller_matched_count += int(
            enabled and bool(controller.get("threshold_matches_target"))
        )
        actual_threshold = _training_threshold_from_record(record)
        training_thresholds.append(actual_threshold)
        state_step = int(record.get("state_step", -1))
        if policy == "oracle_c_mse":
            if not enabled or not bool(controller.get("threshold_matches_target")):
                raise ValueError(
                    f"{source} does not prove same-step oracle-C control at every state"
                )
            c_mse = _finite("record C_MSE", record.get("c_mse"))
            target = controller.get("target_exact_realized_batch_c_mse")
            if target is None or not _fixed_threshold_matches(
                _finite("controller C_MSE target", target), c_mse
            ) or not _fixed_threshold_matches(actual_threshold, c_mse):
                raise ValueError(
                    f"{source} does not numerically prove same-step oracle-C "
                    f"control at state {state_step}"
                )
        else:
            if enabled:
                raise ValueError(
                    f"{source} does not prove controller-disabled fixed-C training "
                    "at every state"
                )
            assert fixed_threshold is not None
            if not _fixed_threshold_matches(actual_threshold, fixed_threshold):
                raise ValueError(
                    f"{source} used training threshold {actual_threshold} at state "
                    f"{state_step}; expected fixed threshold {fixed_threshold}"
                )

    if policy == "oracle_c_mse" and (
        controller_enabled_count != expected_states
        or controller_matched_count != expected_states
    ):
        raise ValueError(
            f"{source} does not prove same-step oracle-C control at every state"
        )
    if policy == "fixed" and controller_enabled_count != 0:
        raise ValueError(
            f"{source} does not prove controller-disabled fixed-C training at every state"
        )

    spearmans: list[float] = []
    concordances: list[float] = []
    regrets: list[float] = []
    winner_share = [0.0] * arm_count
    winner_eligible = [0] * arm_count
    c_mse_best = 0
    c_mse_unique = 0
    selection_informative_states = 0
    selection_excluded_steps: list[int] = []
    deltas = {
        index: [] for index in range(arm_count) if index != c_mse_arm_index
    }
    for record in records:
        if record.get("privacy_classification") != PRIVACY_CLASSIFICATION:
            raise ValueError(f"{source} has a record without NON-PRIVATE classification")
        arms = sorted(record["arms"], key=lambda arm: int(arm["arm_index"]))
        if len(arms) != arm_count or [str(arm["arm_label"]) for arm in arms] != arm_labels:
            raise ValueError(f"{source} changed its arm design within the trajectory")
        if int(record.get("c_mse_arm_index", -1)) != c_mse_arm_index:
            raise ValueError(f"{source} changed its C_MSE arm index")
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
        c_mse_best += int(c_mse_arm_index in winners)
        c_mse_unique += int(winners == [c_mse_arm_index])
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
                deltas[index].append(
                    mean_losses[c_mse_arm_index] - mean_losses[index]
                )

    count = len(records)
    winner_rows = [
        {
            **arm_design[index],
            "eligible_selection_informative_state_count": winner_eligible[index],
            "fractional_winner_fraction": (
                None
                if winner_eligible[index] == 0
                else winner_share[index] / winner_eligible[index]
            ),
        }
        for index in range(arm_count)
    ]
    comparison_rows = [
        {
            "other_arm_index": index,
            "other_arm_label": arm_design[index]["arm_label"],
            "other_threshold_source": arm_design[index]["threshold_source"],
            "other_configured_value": arm_design[index]["configured_value"],
            "other_threshold_ratio": arm_design[index]["threshold_ratio"],
            "eligible_selection_informative_state_count": len(deltas[index]),
            "mean": None if not deltas[index] else _mean(deltas[index]),
            "favorable_direction": "negative",
        }
        for index in deltas
    ]
    return {
        "source": str(source.resolve()),
        "source_sha256": _sha256_file(source),
        "training_policy": policy,
        "expected_training_threshold": fixed_threshold,
        "state_count": count,
        "arm_design": {
            "arm_count": arm_count,
            "c_mse_arm_index": c_mse_arm_index,
            "arm_labels": arm_labels,
            "arms": arm_design,
        },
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
        "winner_fraction_by_arm": winner_rows,
        # Compatibility name retained for the historical five-ratio consumer.
        "winner_fraction_by_threshold_ratio": winner_rows,
        "mean_c_mse_loss_minus_comparator": comparison_rows,
        "actual_training_threshold": {
            "count": len(training_thresholds),
            "min": min(training_thresholds),
            "max": max(training_thresholds),
            "mean": _mean(training_thresholds),
        },
        "training_policy_audit": {
            "policy": policy,
            "expected_fixed_threshold": fixed_threshold,
            "controller_enabled_state_count": controller_enabled_count,
            "controller_disabled_state_count": count - controller_enabled_count,
            "controller_target_matched_state_count": controller_matched_count,
            "all_states_passed": True,
        },
        "controller_enabled_and_matched_every_step": (
            policy == "oracle_c_mse"
        ),
        "controller_disabled_and_fixed_threshold_matched_every_step": (
            policy == "fixed"
        ),
    }


def analyze_trajectories(
    sources: Iterable[Path],
    *,
    expected_states: int = 1000,
    training_policy: str = "oracle_c_mse",
    expected_training_threshold: Optional[float] = None,
) -> dict[str, Any]:
    policy, fixed_threshold = _validated_training_policy(
        training_policy, expected_training_threshold
    )
    if isinstance(expected_states, bool) or not isinstance(expected_states, int):
        raise TypeError("expected_states must be an integer")
    if expected_states <= 0:
        raise ValueError("expected_states must be positive")
    paths = [Path(source) for source in sources]
    if not paths:
        raise ValueError("at least one trajectory JSONL is required")
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("trajectory JSONL paths must be unique")
    rows = [
        _trajectory_row(
            path,
            expected_states,
            training_policy=policy,
            expected_training_threshold=fixed_threshold,
        )
        for path in paths
    ]
    source_hashes = [str(row["source_sha256"]) for row in rows]
    if len(set(source_hashes)) != len(source_hashes):
        raise ValueError(
            "trajectory JSONL contents must be unique; duplicate source SHA256 "
            "cannot be treated as independent trajectories"
        )

    reference_design = rows[0]["arm_design"]
    reference_signature = [
        (
            str(arm["arm_label"]),
            str(arm["threshold_source"]),
            float(arm["configured_value"]),
            bool(arm["is_c_mse"]),
        )
        for arm in reference_design["arms"]
    ]
    for row in rows[1:]:
        design = row["arm_design"]
        signature = [
            (
                str(arm["arm_label"]),
                str(arm["threshold_source"]),
                float(arm["configured_value"]),
                bool(arm["is_c_mse"]),
            )
            for arm in design["arms"]
        ]
        if (
            signature != reference_signature
            or int(design["c_mse_arm_index"])
            != int(reference_design["c_mse_arm_index"])
        ):
            raise ValueError(
                "all trajectories must use the same ordered threshold-arm design"
            )
    arm_design = [dict(arm) for arm in reference_design["arms"]]
    arm_count = len(arm_design)
    c_mse_arm_index = int(reference_design["c_mse_arm_index"])

    def values(name: str) -> list[float]:
        return [float(row[name]) for row in rows if row[name] is not None]

    winner_aggregate = []
    for index, arm in enumerate(arm_design):
        winner_aggregate.append(
            {
                **arm,
                "trajectory_unit_fractional_winner_fraction": _mean_ci(
                    [
                        row["winner_fraction_by_arm"][index][
                            "fractional_winner_fraction"
                        ]
                        for row in rows
                        if row["winner_fraction_by_arm"][index][
                            "fractional_winner_fraction"
                        ]
                        is not None
                    ]
                ),
            }
        )
    comparisons = []
    for arm_index in range(arm_count):
        if arm_index == c_mse_arm_index:
            continue
        trajectory_comparisons = []
        for row in rows:
            matching = [
                item
                for item in row["mean_c_mse_loss_minus_comparator"]
                if int(item["other_arm_index"]) == arm_index
            ]
            if len(matching) != 1:
                raise ValueError("trajectory comparator rows do not match arm design")
            if matching[0]["mean"] is not None:
                trajectory_comparisons.append(float(matching[0]["mean"]))
        comparisons.append(
            {
                "other_arm_index": arm_index,
                "other_arm_label": arm_design[arm_index]["arm_label"],
                "other_threshold_source": arm_design[arm_index][
                    "threshold_source"
                ],
                "other_configured_value": arm_design[arm_index][
                    "configured_value"
                ],
                "other_threshold_ratio": arm_design[arm_index][
                    "threshold_ratio"
                ],
                "trajectory_unit_mean_c_mse_loss_minus_comparator": _mean_ci(
                    trajectory_comparisons,
                    null=0.0,
                    favorable_direction="less",
                ),
                "favorable_direction": "negative",
            }
        )

    scope_names = (
        "all_states_all_configured_arms",
        "all_states_controller_domain_feasible_arms",
        "non_censored_states_all_configured_arms",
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
            "winner_fraction_by_arm": [
                {
                    **arm_design[index],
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
                for index in range(arm_count)
            ],
        }
        # Compatibility name for the historical default five-arm design.
        scope_aggregates[scope_name]["winner_fraction_by_threshold_ratio"] = (
            scope_aggregates[scope_name]["winner_fraction_by_arm"]
        )

    # Compatibility aliases retained for existing five-arm report consumers.
    scope_aggregates["all_states_all_five_arms"] = scope_aggregates[
        "all_states_all_configured_arms"
    ]
    scope_aggregates["non_censored_states_all_five_arms"] = scope_aggregates[
        "non_censored_states_all_configured_arms"
    ]

    warning = (
        "OWNER-ONLY NON-PRIVATE experiment. Every trajectory uses an exact "
        "current-private-batch C_MSE to control the same training step."
        if policy == "oracle_c_mse"
        else (
            "OWNER-ONLY NON-PRIVATE diagnostic output. Training uses the fixed "
            f"threshold C={fixed_threshold}; exact current-batch C_MSE values and "
            "counterfactual losses are analysis-only and do not control training."
        )
    )
    independent_unit = (
        "randomized_oracle_controlled_training_trajectory"
        if policy == "oracle_c_mse"
        else "randomized_fixed_c_training_trajectory"
    )

    return {
        "schema_version": 2,
        "analysis_type": "multi_trajectory_every_step_oracle_mse_loss_alignment",
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "analysis_only_warning": warning,
        "training_policy": policy,
        "expected_training_threshold": fixed_threshold,
        "training_policy_audit": {
            "all_trajectories_passed": True,
            "oracle_controller_required": policy == "oracle_c_mse",
            "oracle_controller_forbidden": policy == "fixed",
            "expected_fixed_threshold": fixed_threshold,
        },
        "arm_design": {
            "arm_count": arm_count,
            "c_mse_arm_index": c_mse_arm_index,
            "arm_labels": [arm["arm_label"] for arm in arm_design],
            "arms": arm_design,
        },
        "independent_unit": independent_unit,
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
            "winner_fraction_by_arm": winner_aggregate,
            "winner_fraction_by_threshold_ratio": winner_aggregate,
            "c_mse_vs_comparator_loss": comparisons,
        },
        "interpretation": (
            "Primary winner, regret, and C-vs-comparator inference uses only "
            "oracle-search-domain feasible comparisons with at least two eligible "
            "arms. All-configured-arm association is retained as a sensitivity "
            "analysis, and non-censored results are reported separately. Positive "
            "association, concordance above 0.5, frequent C_MSE wins, and small "
            "regret support the local surrogate but do not prove final utility."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--expected-states", type=int, default=1000)
    parser.add_argument(
        "--training-policy",
        choices=TRAINING_POLICIES,
        default="oracle_c_mse",
    )
    parser.add_argument("--expected-training-threshold", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.expected_states <= 0:
        parser.error("--expected-states must be positive")
    if args.training_policy == "fixed" and args.expected_training_threshold is None:
        parser.error(
            "--expected-training-threshold is required with --training-policy fixed"
        )
    if (
        args.training_policy == "oracle_c_mse"
        and args.expected_training_threshold is not None
    ):
        parser.error(
            "--expected-training-threshold is only valid with --training-policy fixed"
        )
    report = analyze_trajectories(
        args.sources,
        expected_states=args.expected_states,
        training_policy=args.training_policy,
        expected_training_threshold=args.expected_training_threshold,
    )
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
