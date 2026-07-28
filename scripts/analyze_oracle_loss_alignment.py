#!/usr/bin/env python3
"""Audit whether the exact coefficient-MSE arm aligns with one-step loss.

The oracle shadow experiment reuses common random numbers across thresholds and
stores antithetic Gaussian draws.  This script respects that design: the two
members of each antithetic pair are averaged first, and inference is performed
separately inside each frozen state.  Checkpoints from one training trajectory
are deliberately *not* treated as independent experimental replicates.

All inputs contain exact private-training diagnostics.  The output inherits
that classification and is analysis-only; it is not a DP-safe release.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dp_aggzo.oracle_artifacts import verify_snapshot  # noqa: E402


CLASSIFICATION = "analysis_only_contains_exact_private_training_statistics"
RATIOS = (0.25, 0.5, 1.0, 1.5, 2.0)
REL_TOL = 1e-9
ABS_TOL = 1e-12
Z_975 = 1.959963984540054
TRAJECTORY_METADATA_KEYS = (
    "model_and_data_seed",
    "train_set_seed",
    "random_direction_seed",
    "sampler_seed",
    "dp_noise_seed",
)

# Exact two-sided 95% Student-t critical values for the small samples used by
# the pilot.  A Cornish-Fisher approximation is used only above 30 df.
T_975 = (
    None,
    12.706204736,
    4.30265273,
    3.182446305,
    2.776445105,
    2.570581836,
    2.446911851,
    2.364624252,
    2.306004135,
    2.262157163,
    2.228138852,
    2.20098516,
    2.17881283,
    2.160368656,
    2.144786688,
    2.131449546,
    2.119905299,
    2.109815578,
    2.10092204,
    2.093024054,
    2.085963447,
    2.079613845,
    2.073873068,
    2.06865761,
    2.063898562,
    2.059538553,
    2.055529439,
    2.051830516,
    2.048407142,
    2.045229642,
    2.042272456,
)


def _t_critical_975(degrees_of_freedom: int) -> float:
    if degrees_of_freedom <= 0:
        raise ValueError("degrees_of_freedom must be positive")
    if degrees_of_freedom < len(T_975):
        value = T_975[degrees_of_freedom]
        assert value is not None
        return float(value)
    nu = float(degrees_of_freedom)
    z = Z_975
    return float(
        z
        + (z**3 + z) / (4.0 * nu)
        + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * nu**2)
        + (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z)
        / (384.0 * nu**3)
    )


def _mean_summary(values: Sequence[float], *, paired: bool) -> dict:
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    count = len(values)
    mean = statistics.fmean(values)
    sample_std = statistics.stdev(values) if count > 1 else 0.0
    standard_error = sample_std / math.sqrt(count)
    ci = None
    if count > 1:
        half_width = _t_critical_975(count - 1) * standard_error
        ci = {
            "confidence_level": 0.95,
            "low": mean - half_width,
            "high": mean + half_width,
            "method": "paired_t" if paired else "one_sample_t",
        }
    return {
        "count": count,
        "mean": mean,
        "sample_std": sample_std,
        "standard_error": standard_error,
        "confidence_interval_95": ci,
    }


def _optional_mean_summary(values: Sequence[float], *, paired: bool) -> dict:
    """Summarize defined values while preserving an explicit empty/NA state."""

    if values:
        return _mean_summary(values, paired=paired)
    return {
        "count": 0,
        "mean": None,
        "sample_std": None,
        "standard_error": None,
        "confidence_interval_95": None,
    }


def _descriptive_summary(values: Sequence[float]) -> dict:
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "inferential_confidence_interval": None,
    }


def _optional_descriptive_summary(values: Sequence[float]) -> dict:
    """Return a descriptive summary or a machine-readable empty/NA record."""

    if values:
        return _descriptive_summary(values)
    return {
        "count": 0,
        "mean": None,
        "min": None,
        "max": None,
        "inferential_confidence_interval": None,
    }


def _actual_draw_probability_summary(pair_indicator_means: Sequence[float]) -> dict:
    """Estimate a draw probability with antithetic pairs as clusters.

    Every input is ``(I(draw+) + I(draw-)) / 2`` for one independent pair and
    therefore belongs to ``{0, .5, 1}``.  A Wilson interval would incorrectly
    treat the two negatively dependent draws, or fractional pair scores, as
    independent Bernoulli observations.
    """

    if not pair_indicator_means:
        raise ValueError("cannot summarize an empty cluster sequence")
    if any(value not in (0.0, 0.5, 1.0) for value in pair_indicator_means):
        raise ValueError("antithetic pair indicator means must be 0, 0.5, or 1")
    cluster = _mean_summary(pair_indicator_means, paired=False)
    ci = cluster["confidence_interval_95"]
    if ci is not None:
        ci["unbounded_low"] = ci["low"]
        ci["unbounded_high"] = ci["high"]
        ci["low"] = max(0.0, ci["low"])
        ci["high"] = min(1.0, ci["high"])
        ci["method"] = "cluster_t_on_antithetic_pair_indicator_means"
        ci["bounded_to_probability_range"] = True
    return {
        "estimate": cluster["mean"],
        "actual_gaussian_draw_count": 2 * len(pair_indicator_means),
        "independent_antithetic_pair_cluster_count": len(pair_indicator_means),
        "pair_indicator_mean_sample_std": cluster["sample_std"],
        "cluster_standard_error": cluster["standard_error"],
        "confidence_interval_95": ci,
        "cluster_scores_are_fractional": any(
            value == 0.5 for value in pair_indicator_means
        ),
    }


def _actual_draw_cluster_mean_summary(pair_draw_means: Sequence[float]) -> dict:
    """Estimate a single-draw expectation using antithetic pair clusters."""

    cluster = _mean_summary(pair_draw_means, paired=False)
    ci = cluster["confidence_interval_95"]
    if ci is not None:
        ci["method"] = "cluster_t_on_antithetic_pair_draw_means"
    return {
        "estimate": cluster["mean"],
        "actual_gaussian_draw_count": 2 * len(pair_draw_means),
        "independent_antithetic_pair_cluster_count": len(pair_draw_means),
        "pair_draw_mean_sample_std": cluster["sample_std"],
        "cluster_standard_error": cluster["standard_error"],
        "confidence_interval_95": ci,
    }


def _paired_cluster_difference_summary(pair_differences: Sequence[float]) -> dict:
    summary = _mean_summary(pair_differences, paired=True)
    ci = summary["confidence_interval_95"]
    if ci is not None:
        ci["method"] = "paired_cluster_t_on_antithetic_pair_differences"
    summary["independent_antithetic_pair_cluster_count"] = len(pair_differences)
    return summary


def _exact_sign_summary(
    values: Sequence[float], *, favorable_direction: str = "negative"
) -> dict:
    """Describe trajectory-level signs with an exact two-sided sign test."""

    if not values:
        raise ValueError("cannot summarize an empty sign sequence")
    if favorable_direction not in {"negative", "positive"}:
        raise ValueError("favorable_direction must be negative or positive")
    negatives = sum(value < 0.0 and not _is_tied(value, 0.0) for value in values)
    positives = sum(value > 0.0 and not _is_tied(value, 0.0) for value in values)
    favorable, unfavorable = (
        (negatives, positives)
        if favorable_direction == "negative"
        else (positives, negatives)
    )
    ties = len(values) - favorable - unfavorable
    non_ties = favorable + unfavorable
    p_value = None
    if non_ties:
        tail = min(favorable, unfavorable)
        tail_probability = math.fsum(
            math.comb(non_ties, count) for count in range(tail + 1)
        ) / (2**non_ties)
        p_value = min(1.0, 2.0 * tail_probability)
    return {
        "trajectory_count": len(values),
        "favorable_count": favorable,
        "unfavorable_count": unfavorable,
        "favorable_direction": favorable_direction,
        "tie_count": ties,
        "non_tie_count": non_ties,
        "two_sided_exact_sign_p_value": p_value,
        "method": "exact_binomial_sign_test_ties_discarded",
    }


def _average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def _spearman(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right):
        raise ValueError("Spearman inputs must have equal length")
    if len(left) < 2:
        return None
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_mean = statistics.fmean(left_ranks)
    right_mean = statistics.fmean(right_ranks)
    left_centered = [value - left_mean for value in left_ranks]
    right_centered = [value - right_mean for value in right_ranks]
    denominator = math.sqrt(
        math.fsum(value * value for value in left_centered)
        * math.fsum(value * value for value in right_centered)
    )
    if denominator == 0.0:
        return None
    return math.fsum(
        left_value * right_value
        for left_value, right_value in zip(left_centered, right_centered)
    ) / denominator


def _is_tied(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _minimum_indices(values: Sequence[float]) -> List[int]:
    minimum = min(values)
    return [index for index, value in enumerate(values) if _is_tied(value, minimum)]


def _order_concordance(
    ordering_values: Sequence[float], outcome_values: Sequence[float]
) -> Optional[float]:
    """Fraction of comparable pairs whose outcome follows the first ordering.

    Ties in ``ordering_values`` are not informative and are omitted.  An
    outcome tie receives half credit.  ``None`` means the ordering is flat, so
    reporting 0.5 would incorrectly turn a non-identifiable state into an
    apparent chance-level observation.
    """

    if len(ordering_values) != len(outcome_values):
        raise ValueError("concordance inputs must have equal length")
    scores: List[float] = []
    for left in range(len(ordering_values)):
        for right in range(left + 1, len(ordering_values)):
            if _is_tied(ordering_values[left], ordering_values[right]):
                continue
            lower, higher = (
                (left, right)
                if ordering_values[left] < ordering_values[right]
                else (right, left)
            )
            if _is_tied(outcome_values[lower], outcome_values[higher]):
                scores.append(0.5)
            else:
                scores.append(float(outcome_values[lower] < outcome_values[higher]))
    return statistics.fmean(scores) if scores else None


def _snapshot_dirs(source: Path) -> List[Path]:
    checkpoint_root = source / "oracle_checkpoints"
    if source.name == "oracle_checkpoints":
        checkpoint_root = source
    if not checkpoint_root.is_dir():
        candidates = sorted(source.rglob("oracle_checkpoints"))
        if len(candidates) != 1:
            raise ValueError(
                f"expected exactly one oracle_checkpoints directory under {source}"
            )
        checkpoint_root = candidates[0]
    return sorted(
        path for path in checkpoint_root.glob("state-step-*") if path.is_dir()
    )


def _loss_matrices(
    report: Mapping[str, object],
) -> Tuple[List[List[float]], List[List[Tuple[float, float]]]]:
    arms = report["threshold_arms"]
    if not isinstance(arms, list) or len(arms) != len(RATIOS):
        raise ValueError("shadow report must contain the preregistered five arms")
    cross = report["cross_arm_summary"]
    if not isinstance(cross, Mapping):
        raise ValueError("cross_arm_summary must be an object")
    num_pairs = int(cross["num_independent_pairs"])
    if num_pairs <= 0:
        raise ValueError("num_independent_pairs must be positive")
    rows = report["draw_rows"]
    if not isinstance(rows, list):
        raise ValueError("draw_rows must be a list")

    grouped: Dict[Tuple[int, int], Dict[int, float]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("each draw row must be an object")
        arm_index = int(row["arm_index"])
        pair_index = int(row["antithetic_pair_index"])
        sign = int(row["antithetic_sign"])
        if arm_index not in range(len(RATIOS)):
            raise ValueError(f"invalid arm index {arm_index}")
        if pair_index not in range(num_pairs):
            raise ValueError(f"invalid antithetic pair index {pair_index}")
        if sign not in (-1, 1):
            raise ValueError(f"invalid antithetic sign {sign}")
        key = (arm_index, pair_index)
        signs = grouped.setdefault(key, {})
        if sign in signs:
            raise ValueError(f"duplicate antithetic sign for arm/pair {key}")
        loss = float(row["probe_loss"])
        if not math.isfinite(loss):
            raise ValueError("probe losses must be finite")
        signs[sign] = loss

    pair_matrix: List[List[float]] = []
    draw_matrix: List[List[Tuple[float, float]]] = []
    for arm_index in range(len(RATIOS)):
        arm_losses = []
        arm_draws = []
        for pair_index in range(num_pairs):
            signs = grouped.get((arm_index, pair_index))
            if signs is None or set(signs) != {-1, 1}:
                raise ValueError(
                    f"arm/pair {(arm_index, pair_index)} must have one +/- draw"
                )
            draws = (signs[1], signs[-1])
            arm_draws.append(draws)
            arm_losses.append(statistics.fmean(draws))
        pair_matrix.append(arm_losses)
        draw_matrix.append(arm_draws)
    if len(grouped) != len(RATIOS) * num_pairs:
        raise ValueError("draw_rows contain unexpected arm/pair groups")
    return pair_matrix, draw_matrix


def _reference_loss(report: Mapping[str, object], name: str) -> float:
    references = report["references"]
    if not isinstance(references, Mapping):
        raise ValueError("references must be an object")
    reference = references[name]
    if not isinstance(reference, Mapping):
        raise ValueError(f"reference {name} must be an object")
    value = float(reference["loss"])
    if not math.isfinite(value):
        raise ValueError(f"reference {name} loss must be finite")
    return value


def _normalized_primary_reference(value: object) -> str:
    aliases = {
        "expected_batch_size": "expected_batch_size",
        "expected_b0": "expected_batch_size",
        "unclipped_expected_batch_size": "expected_batch_size",
        "realized_batch_size": "realized_batch_size",
        "realized_b": "realized_batch_size",
        "unclipped_realized_batch_size": "realized_batch_size",
    }
    if not isinstance(value, str) or value not in aliases:
        raise ValueError(f"unsupported comparison primary reference: {value!r}")
    return aliases[value]


def _primary_target(report: Mapping[str, object]) -> dict:
    """Resolve the selected comparison oracle, including legacy reports."""

    design = report.get("design", {})
    oracle = report.get("oracle")
    if not isinstance(design, Mapping):
        raise ValueError("design must be an object")
    if not isinstance(oracle, Mapping):
        raise ValueError("oracle must be an object")

    declared_references = []
    design_reference = design.get("comparison_primary_reference")
    if design_reference is not None:
        declared_references.append(_normalized_primary_reference(design_reference))
    comparison_primary = oracle.get("comparison_primary")
    if comparison_primary is not None:
        if isinstance(comparison_primary, str):
            declared_references.append(
                _normalized_primary_reference(comparison_primary)
            )
            comparison_primary_object: Optional[Mapping[str, object]] = None
        elif isinstance(comparison_primary, Mapping):
            declared_references.append(
                _normalized_primary_reference(comparison_primary.get("reference"))
            )
            comparison_primary_object = comparison_primary
        else:
            raise ValueError("oracle.comparison_primary must be a string or object")
    else:
        comparison_primary_object = None

    if declared_references and len(set(declared_references)) != 1:
        raise ValueError("comparison primary declarations disagree")
    reference = (
        declared_references[0] if declared_references else "expected_batch_size"
    )
    is_legacy_default = not declared_references
    if reference == "expected_batch_size":
        legacy_oracle_key = "primary_expected_batch_reference"
        legacy_theory_key = "theory_expected_batch_reference"
        loss_reference_key = "unclipped_expected_batch_size"
        denominator = "expected_batch_size_B0"
    else:
        legacy_oracle_key = "realized_mezo_reference_sensitivity"
        legacy_theory_key = "theory_realized_mezo_reference"
        loss_reference_key = "unclipped_realized_batch_size"
        denominator = "realized_batch_size_B"

    if comparison_primary_object is not None:
        threshold = float(comparison_primary_object["threshold"])
        report_key = comparison_primary_object.get("reference_report_key")
        if report_key is not None:
            if not isinstance(report_key, str):
                raise ValueError(
                    "oracle.comparison_primary.reference_report_key is invalid"
                )
            if report_key == loss_reference_key:
                references = report.get("references")
                if not isinstance(references, Mapping) or report_key not in references:
                    raise ValueError("comparison primary loss reference is missing")
            elif report_key in oracle:
                referenced_oracle = oracle[report_key]
                if not isinstance(referenced_oracle, Mapping):
                    raise ValueError(
                        "comparison primary reference report must be an object"
                    )
                referenced_threshold = float(referenced_oracle["threshold"])
                if not _is_tied(threshold, referenced_threshold):
                    raise ValueError(
                        "comparison primary threshold declarations disagree"
                    )
            else:
                raise ValueError(
                    "oracle.comparison_primary.reference_report_key is invalid"
                )
    else:
        legacy_oracle = oracle.get(legacy_oracle_key)
        if not isinstance(legacy_oracle, Mapping):
            raise ValueError(f"oracle.{legacy_oracle_key} must be an object")
        threshold = float(legacy_oracle["threshold"])

    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("comparison primary threshold must be finite and non-negative")
    return {
        "reference": reference,
        "reference_loss_key": loss_reference_key,
        "legacy_theory_key": legacy_theory_key,
        "threshold": threshold,
        "denominator": denominator,
        "selection_source": (
            "legacy_default_expected_batch_size"
            if is_legacy_default
            else "explicit_comparison_primary"
        ),
    }


def _primary_theory_mse(arm: Mapping[str, object], target: Mapping[str, object]) -> float:
    breakdown = arm.get("theory_primary_reference")
    if breakdown is None:
        breakdown = arm.get(str(target["legacy_theory_key"]))
    if not isinstance(breakdown, Mapping):
        raise ValueError("threshold arm lacks the selected primary theory breakdown")
    value = float(breakdown["total_mse"])
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("primary theory MSE must be finite and non-negative")
    return value


def _primary_search_bounds(
    report: Mapping[str, object], target: Mapping[str, object]
) -> Optional[Tuple[float, float]]:
    """Return the constrained oracle domain when recorded by the report."""

    oracle = report.get("oracle")
    if not isinstance(oracle, Mapping):
        return None
    candidate = oracle.get("comparison_primary")
    if not isinstance(candidate, Mapping):
        legacy_key = (
            "primary_expected_batch_reference"
            if target["reference"] == "expected_batch_size"
            else "realized_mezo_reference_sensitivity"
        )
        candidate = oracle.get(legacy_key)
    if not isinstance(candidate, Mapping):
        return None
    if "threshold_search_min" not in candidate or "threshold_search_max" not in candidate:
        return None
    lower = float(candidate["threshold_search_min"])
    upper = float(candidate["threshold_search_max"])
    if not math.isfinite(lower) or not math.isfinite(upper) or not 0 <= lower <= upper:
        raise ValueError("primary oracle search bounds are invalid")
    return lower, upper


def _strictly_lower(left: float, right: float) -> bool:
    return left < right and not _is_tied(left, right)


def _pair_indicator_means(
    num_pairs: int, predicate: Callable[[int, int], bool]
) -> List[float]:
    return [
        0.5 * sum(bool(predicate(pair, draw)) for draw in range(2))
        for pair in range(num_pairs)
    ]


def _pair_draw_means(
    num_pairs: int, value: Callable[[int, int], float]
) -> List[float]:
    return [
        statistics.fmean(float(value(pair, draw)) for draw in range(2))
        for pair in range(num_pairs)
    ]


def analyze_report(report: Mapping[str, object], *, snapshot: str = "") -> dict:
    if report.get("privacy_classification") != CLASSIFICATION:
        raise ValueError("unexpected privacy classification")
    arms = report["threshold_arms"]
    if not isinstance(arms, list):
        raise ValueError("threshold_arms must be a list")
    ratios = tuple(float(arm["threshold_ratio"]) for arm in arms)
    if ratios != RATIOS:
        raise ValueError("threshold ratios are not the preregistered five-C design")
    c_mse_indices = [
        index for index, arm in enumerate(arms) if bool(arm.get("is_c_mse"))
    ]
    if c_mse_indices != [2]:
        raise ValueError("the 1.0-ratio arm must be the unique C_MSE arm")

    primary_target = _primary_target(report)
    if not _is_tied(float(arms[2]["threshold"]), float(primary_target["threshold"])):
        raise ValueError("the ratio-1 arm threshold differs from comparison C_MSE")
    pair_losses, draw_losses = _loss_matrices(report)
    num_pairs = len(pair_losses[0])
    theory_mses = [_primary_theory_mse(arm, primary_target) for arm in arms]
    theory_minimum_indices = _minimum_indices(theory_mses)
    search_bounds = _primary_search_bounds(report, primary_target)
    boundary_censored = False
    boundary_side: Optional[str] = None
    if 2 not in theory_minimum_indices:
        if search_bounds is None:
            raise ValueError("the C_MSE arm is not a minimum theory-MSE arm")
        lower, upper = search_bounds
        c_mse_threshold = float(arms[2]["threshold"])
        lower_hit = _is_tied(c_mse_threshold, lower)
        upper_hit = _is_tied(c_mse_threshold, upper)
        strictly_better = [
            index
            for index, value in enumerate(theory_mses)
            if _strictly_lower(value, theory_mses[2])
        ]
        lower_censored = lower_hit and all(
            float(arms[index]["threshold"]) < lower for index in strictly_better
        )
        upper_censored = upper_hit and all(
            float(arms[index]["threshold"]) > upper for index in strictly_better
        )
        if not strictly_better or not (lower_censored or upper_censored):
            raise ValueError(
                "the C_MSE arm is not a minimum within the recorded oracle search domain"
            )
        boundary_censored = True
        boundary_side = "lower" if lower_censored else "upper"

    decay_reference = report["references"]["decay_only"]
    if not isinstance(decay_reference, Mapping):
        raise ValueError("decay_only reference must be an object")
    if bool(decay_reference.get("available")):
        loss_decrease_reference_name = "decay_only"
    else:
        loss_decrease_reference_name = "no_update"
    loss_decrease_reference = _reference_loss(report, loss_decrease_reference_name)
    non_dp_b0_loss = _reference_loss(report, "unclipped_expected_batch_size")
    non_dp_realized_loss = _reference_loss(report, "unclipped_realized_batch_size")
    primary_non_dp_loss = _reference_loss(
        report, str(primary_target["reference_loss_key"])
    )

    best_indices_by_draw = [
        [
            _minimum_indices(
                [draw_losses[arm][pair][draw] for arm in range(len(RATIOS))]
            )
            for draw in range(2)
        ]
        for pair in range(num_pairs)
    ]

    def closest_indices_by_draw(reference_loss: float) -> List[List[List[int]]]:
        return [
            [
                _minimum_indices(
                    [
                        abs(draw_losses[arm][pair][draw] - reference_loss)
                        for arm in range(len(RATIOS))
                    ]
                )
                for draw in range(2)
            ]
            for pair in range(num_pairs)
        ]

    closest_b0_indices_by_draw = closest_indices_by_draw(non_dp_b0_loss)
    closest_realized_indices_by_draw = closest_indices_by_draw(non_dp_realized_loss)
    closest_primary_indices_by_draw = closest_indices_by_draw(primary_non_dp_loss)

    mean_losses = [statistics.fmean(values) for values in pair_losses]
    expected_loss_spearman = _spearman(theory_mses, mean_losses)
    expected_loss_concordance = _order_concordance(theory_mses, mean_losses)
    pair_spearman_all = [
        _spearman(
            theory_mses,
            [pair_losses[arm][pair] for arm in range(len(RATIOS))],
        )
        for pair in range(num_pairs)
    ]
    pair_spearman = [
        float(value) for value in pair_spearman_all if value is not None
    ]

    # Each concordance value averages the ten dependent arm comparisons inside
    # one independent antithetic noise pair.  Inference therefore uses the
    # resulting P values, never the 10*P individual comparisons.
    pair_concordances = []
    for pair in range(num_pairs):
        value = _order_concordance(
            theory_mses,
            [pair_losses[arm][pair] for arm in range(len(RATIOS))],
        )
        if value is not None:
            pair_concordances.append(value)

    arm_reports = []
    for arm_index, (ratio, arm_losses) in enumerate(zip(RATIOS, pair_losses)):
        delta_vs_c_mse = [
            arm_losses[pair] - pair_losses[2][pair] for pair in range(num_pairs)
        ]
        regret_b0 = [value - non_dp_b0_loss for value in arm_losses]
        regret_realized = [value - non_dp_realized_loss for value in arm_losses]
        primary_regret = [value - primary_non_dp_loss for value in arm_losses]
        delta_vs_decrease_reference = [
            value - loss_decrease_reference for value in arm_losses
        ]
        actual_draw_lower_than_c_mse = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: _strictly_lower(
                draw_losses[arm_index][pair][draw],
                draw_losses[2][pair][draw],
            ),
        )
        actual_draw_loss_decrease = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: _strictly_lower(
                draw_losses[arm_index][pair][draw], loss_decrease_reference
            ),
        )
        actual_draw_best_or_tied = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: arm_index in best_indices_by_draw[pair][draw],
        )
        actual_draw_unique_best = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: best_indices_by_draw[pair][draw] == [arm_index],
        )

        def actual_draw_closest(
            indices: Sequence[Sequence[Sequence[int]]],
        ) -> List[float]:
            return _pair_indicator_means(
                num_pairs,
                lambda pair, draw: arm_index in indices[pair][draw],
            )

        def actual_draw_fidelity(reference_loss: float) -> Tuple[dict, dict]:
            absolute = _pair_draw_means(
                num_pairs,
                lambda pair, draw: abs(
                    draw_losses[arm_index][pair][draw] - reference_loss
                ),
            )
            squared = _pair_draw_means(
                num_pairs,
                lambda pair, draw: (
                    draw_losses[arm_index][pair][draw] - reference_loss
                )
                ** 2,
            )
            return (
                _actual_draw_cluster_mean_summary(absolute),
                _actual_draw_cluster_mean_summary(squared),
            )

        b0_absolute, b0_squared = actual_draw_fidelity(non_dp_b0_loss)
        realized_absolute, realized_squared = actual_draw_fidelity(
            non_dp_realized_loss
        )
        primary_absolute, primary_squared = actual_draw_fidelity(primary_non_dp_loss)
        arm_reports.append(
            {
                "arm_index": arm_index,
                "threshold_ratio": ratio,
                "is_c_mse": arm_index == 2,
                "threshold": float(arms[arm_index]["threshold"]),
                "theory_coefficient_mse": theory_mses[arm_index],
                "theory_coefficient_mse_reference": primary_target["reference"],
                "pair_average_probe_loss": _mean_summary(arm_losses, paired=False),
                "paired_loss_delta_vs_c_mse": _mean_summary(
                    delta_vs_c_mse, paired=True
                ),
                "actual_draw_probability_loss_lower_than_c_mse": (
                    _actual_draw_probability_summary(actual_draw_lower_than_c_mse)
                ),
                "antithetic_pair_average_loss_change_vs_loss_decrease_reference": _mean_summary(
                    delta_vs_decrease_reference, paired=False
                ),
                "actual_draw_probability_loss_decrease": (
                    _actual_draw_probability_summary(actual_draw_loss_decrease)
                ),
                "antithetic_pair_average_signed_loss_regret_vs_unclipped_B0_non_dp": _mean_summary(
                    regret_b0, paired=False
                ),
                "absolute_antithetic_pair_average_loss_distance_to_unclipped_B0_non_dp": (
                    _mean_summary(
                        [abs(value) for value in regret_b0], paired=False
                    )
                ),
                "actual_draw_mean_absolute_loss_distance_to_unclipped_B0_non_dp": b0_absolute,
                "actual_draw_mean_squared_loss_distance_to_unclipped_B0_non_dp": b0_squared,
                "antithetic_pair_average_signed_loss_regret_vs_unclipped_realized_B_non_dp": (
                    _mean_summary(regret_realized, paired=False)
                ),
                "absolute_antithetic_pair_average_loss_distance_to_unclipped_realized_B_non_dp": (
                    _mean_summary(
                        [abs(value) for value in regret_realized], paired=False
                    )
                ),
                "actual_draw_mean_absolute_loss_distance_to_unclipped_realized_B_non_dp": (
                    realized_absolute
                ),
                "actual_draw_mean_squared_loss_distance_to_unclipped_realized_B_non_dp": (
                    realized_squared
                ),
                "antithetic_pair_average_signed_loss_regret_vs_primary_non_dp": _mean_summary(
                    primary_regret, paired=False
                ),
                "absolute_antithetic_pair_average_loss_distance_to_primary_non_dp": _mean_summary(
                    [abs(value) for value in primary_regret], paired=False
                ),
                "actual_draw_mean_absolute_loss_distance_to_primary_non_dp": primary_absolute,
                "actual_draw_mean_squared_loss_distance_to_primary_non_dp": primary_squared,
                "actual_draw_probability_best_or_tied_probe_loss": (
                    _actual_draw_probability_summary(actual_draw_best_or_tied)
                ),
                "actual_draw_probability_unique_best_probe_loss": (
                    _actual_draw_probability_summary(actual_draw_unique_best)
                ),
                "actual_draw_probability_closest_or_tied_to_unclipped_B0_non_dp_loss": (
                    _actual_draw_probability_summary(
                        actual_draw_closest(closest_b0_indices_by_draw)
                    )
                ),
                "actual_draw_probability_closest_or_tied_to_unclipped_realized_B_non_dp_loss": (
                    _actual_draw_probability_summary(
                        actual_draw_closest(closest_realized_indices_by_draw)
                    )
                ),
                "actual_draw_probability_closest_or_tied_to_primary_non_dp_loss": (
                    _actual_draw_probability_summary(
                        actual_draw_closest(closest_primary_indices_by_draw)
                    )
                ),
            }
        )

    mean_b0_distances = [abs(value - non_dp_b0_loss) for value in mean_losses]
    mean_realized_distances = [
        abs(value - non_dp_realized_loss) for value in mean_losses
    ]
    mean_primary_distances = [
        abs(value - primary_non_dp_loss) for value in mean_losses
    ]
    mean_loss_winner_indices = _minimum_indices(mean_losses)
    mean_loss_minimum = min(mean_losses)
    mean_loss_span = max(mean_losses) - mean_loss_minimum
    c_mse_expected_loss_regret = mean_losses[2] - mean_loss_minimum
    normalized_c_mse_expected_loss_regret = (
        None
        if _is_tied(mean_loss_span, 0.0)
        else c_mse_expected_loss_regret / mean_loss_span
    )
    thresholds = [float(arm["threshold"]) for arm in arms]
    degenerate_threshold_grid = all(
        _is_tied(value, thresholds[0]) for value in thresholds[1:]
    )
    rank_informative = (
        expected_loss_spearman is not None
        and expected_loss_concordance is not None
    )
    selection_informative = (
        rank_informative
        and not degenerate_threshold_grid
        and not boundary_censored
    )
    c_mse_pairwise = []
    for arm_index, ratio in enumerate(RATIOS):
        if arm_index == 2:
            continue
        c_minus_other = [
            pair_losses[2][pair] - pair_losses[arm_index][pair]
            for pair in range(num_pairs)
        ]
        actual_draw_c_mse_lower = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: _strictly_lower(
                draw_losses[2][pair][draw],
                draw_losses[arm_index][pair][draw],
            ),
        )
        actual_draw_other_lower = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: _strictly_lower(
                draw_losses[arm_index][pair][draw],
                draw_losses[2][pair][draw],
            ),
        )
        actual_draw_tied = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: _is_tied(
                draw_losses[2][pair][draw],
                draw_losses[arm_index][pair][draw],
            ),
        )
        c_mse_p_decrease = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: _strictly_lower(
                draw_losses[2][pair][draw], loss_decrease_reference
            ),
        )
        other_p_decrease = _pair_indicator_means(
            num_pairs,
            lambda pair, draw: _strictly_lower(
                draw_losses[arm_index][pair][draw], loss_decrease_reference
            ),
        )

        def primary_fidelity_pair_means(
            selected_arm: int, *, squared: bool
        ) -> List[float]:
            return _pair_draw_means(
                num_pairs,
                lambda pair, draw: (
                    abs(
                        draw_losses[selected_arm][pair][draw]
                        - primary_non_dp_loss
                    )
                    ** (2 if squared else 1)
                ),
            )

        c_absolute = primary_fidelity_pair_means(2, squared=False)
        other_absolute = primary_fidelity_pair_means(arm_index, squared=False)
        c_squared = primary_fidelity_pair_means(2, squared=True)
        other_squared = primary_fidelity_pair_means(arm_index, squared=True)
        c_mse_pairwise.append(
            {
                "other_threshold_ratio": ratio,
                "paired_c_mse_loss_minus_other_loss": _mean_summary(
                    c_minus_other, paired=True
                ),
                "actual_draw_probability_c_mse_loss_strictly_lower": (
                    _actual_draw_probability_summary(actual_draw_c_mse_lower)
                ),
                "actual_draw_probability_other_loss_strictly_lower": (
                    _actual_draw_probability_summary(actual_draw_other_lower)
                ),
                "actual_draw_net_win_probability_c_mse_minus_other": (
                    _paired_cluster_difference_summary(
                        [
                            c_value - other_value
                            for c_value, other_value in zip(
                                actual_draw_c_mse_lower,
                                actual_draw_other_lower,
                            )
                        ]
                    )
                ),
                "actual_draw_probability_loss_decrease_c_mse_minus_other": (
                    _paired_cluster_difference_summary(
                        [
                            c_value - other_value
                            for c_value, other_value in zip(
                                c_mse_p_decrease, other_p_decrease
                            )
                        ]
                    )
                ),
                "actual_draw_mean_absolute_primary_fidelity_c_mse_minus_other": (
                    _paired_cluster_difference_summary(
                        [
                            c_value - other_value
                            for c_value, other_value in zip(
                                c_absolute, other_absolute
                            )
                        ]
                    )
                ),
                "actual_draw_mean_squared_primary_fidelity_c_mse_minus_other": (
                    _paired_cluster_difference_summary(
                        [
                            c_value - other_value
                            for c_value, other_value in zip(
                                c_squared, other_squared
                            )
                        ]
                    )
                ),
                "actual_draw_probability_tied": _actual_draw_probability_summary(
                    actual_draw_tied
                ),
            }
        )

    checkpoint_context = report["checkpoint_context"]
    if not isinstance(checkpoint_context, Mapping):
        raise ValueError("checkpoint_context must be an object")
    return {
        "state_step": int(checkpoint_context["state_step"]),
        "snapshot": snapshot,
        "c_mse": float(primary_target["threshold"]),
        "comparison_primary": {
            "reference": primary_target["reference"],
            "reference_loss_key": primary_target["reference_loss_key"],
            "coefficient_denominator": primary_target["denominator"],
            "selection_source": primary_target["selection_source"],
            "threshold": float(primary_target["threshold"]),
            "theory_arm_field": (
                "theory_primary_reference_or_"
                + str(primary_target["legacy_theory_key"])
            ),
            "theory_mse_minimum_arm_indices": theory_minimum_indices,
            "c_mse_is_theory_minimum_or_tied": 2 in theory_minimum_indices,
            "oracle_search_bounds": (
                None if search_bounds is None else list(search_bounds)
            ),
            "boundary_censored_comparison": boundary_censored,
            "boundary_censored_side": boundary_side,
            "boundary_censored_note": (
                "Unclamped comparison multiples outside the constrained C_MSE "
                "search domain may have lower theory MSE; no unique constrained "
                "minimum claim is made."
                if boundary_censored
                else None
            ),
        },
        "conditional_inference": {
            "conditioned_on": (
                "frozen parameters, sampled training batch, public directions, "
                "signed coefficients, and fixed public probe batches"
            ),
            "independent_unit": "antithetic_gaussian_noise_pair_cluster",
            "independent_unit_count": num_pairs,
            "actual_draw_probability_estimation": (
                "compute the two Bernoulli indicators inside each +/- pair, "
                "average them to a 0/.5/1 cluster score, then estimate the "
                "mean and cluster-t interval across independent pairs"
            ),
            "expected_loss_estimation": (
                "average the two losses inside each +/- pair, then compare "
                "mean pair-average losses across thresholds"
            ),
            "common_random_numbers_across_thresholds": True,
            "loss_decrease_reference": loss_decrease_reference_name,
            "primary_non_dp_loss_reference": primary_target["reference_loss_key"],
            "primary_coefficient_mse_semantics": (
                "expected squared coefficient-release distance to sum(a_i)/"
                + (
                    "B0"
                    if primary_target["reference"] == "expected_batch_size"
                    else "realized_B"
                )
            ),
            "unclipped_B0_non_dp_reference_semantics": (
                "sum(coefficients)/expected_batch_size; "
                + (
                    "exact target of the selected coefficient-MSE objective"
                    if primary_target["reference"] == "expected_batch_size"
                    else "secondary DP-mechanism-normalization sensitivity reference"
                )
            ),
            "unclipped_realized_B_non_dp_reference_semantics": (
                "sum(coefficients)/realized_batch_size; ordinary realized-batch "
                + (
                    "MeZO target of the selected coefficient-MSE objective"
                    if primary_target["reference"] == "realized_batch_size"
                    else "MeZO sensitivity reference"
                )
            ),
        },
        "references": {
            "loss_decrease_reference": loss_decrease_reference,
            "unclipped_expected_batch_size_non_dp_loss": non_dp_b0_loss,
            "unclipped_realized_batch_size_non_dp_loss": non_dp_realized_loss,
            "primary_non_dp_loss": primary_non_dp_loss,
        },
        "mse_loss_order_alignment": {
            "antithetic_pair_average_spearman_theory_mse_vs_probe_loss": _optional_mean_summary(
                pair_spearman, paired=False
            ),
            "antithetic_pair_average_lower_mse_lower_loss_concordance": _optional_mean_summary(
                pair_concordances, paired=False
            ),
            "expected_one_step_loss_spearman_theory_mse_vs_pair_mean_loss": (
                expected_loss_spearman
            ),
            "expected_one_step_loss_lower_mse_lower_loss_concordance": (
                expected_loss_concordance
            ),
            "rank_informative": rank_informative,
            "undefined_antithetic_pair_spearman_count": (
                len(pair_spearman_all) - len(pair_spearman)
            ),
            "undefined_antithetic_pair_concordance_count": (
                num_pairs - len(pair_concordances)
            ),
            "non_informative_reason": (
                None
                if rank_informative
                else "constant_or_tied_MSE_or_expected_loss_ranking"
            ),
            "concordance_unit_note": (
                "The ten arm comparisons are averaged within each noise pair; "
                "they are not counted as independent observations."
            ),
        },
        "c_mse_pairwise_loss_comparisons": c_mse_pairwise,
        "arm_metrics": arm_reports,
        "state_level_descriptive": {
            "pair_average_expected_loss_winner_indices": mean_loss_winner_indices,
            "pair_average_expected_loss_winner_ratios": [
                RATIOS[index] for index in mean_loss_winner_indices
            ],
            "c_mse_is_pair_average_expected_loss_winner_or_tied": 2
            in mean_loss_winner_indices,
            "c_mse_pair_average_expected_loss_regret_to_best": (
                c_mse_expected_loss_regret
            ),
            "c_mse_normalized_expected_loss_regret_to_best": (
                normalized_c_mse_expected_loss_regret
            ),
            "pair_average_expected_loss_span": mean_loss_span,
            "rank_informative": rank_informative,
            "selection_informative": selection_informative,
            "degenerate_threshold_grid": degenerate_threshold_grid,
            "primary_metric_exclusion_reason": (
                None
                if selection_informative
                else (
                    "degenerate_threshold_grid"
                    if degenerate_threshold_grid
                    else (
                        "boundary_censored_oracle"
                        if boundary_censored
                        else "constant_or_tied_MSE_or_expected_loss_ranking"
                    )
                )
            ),
            "pair_average_expected_loss_closest_to_unclipped_B0_non_dp_indices": (
                _minimum_indices(mean_b0_distances)
            ),
            "c_mse_pair_average_expected_loss_closest_or_tied_to_unclipped_B0_non_dp": 2
            in _minimum_indices(mean_b0_distances),
            "pair_average_expected_loss_closest_to_unclipped_realized_B_non_dp_indices": (
                _minimum_indices(mean_realized_distances)
            ),
            "c_mse_pair_average_expected_loss_closest_or_tied_to_unclipped_realized_B_non_dp": 2
            in _minimum_indices(mean_realized_distances),
            "pair_average_expected_loss_closest_to_primary_non_dp_indices": (
                _minimum_indices(mean_primary_distances)
            ),
            "c_mse_pair_average_expected_loss_closest_or_tied_to_primary_non_dp": 2
            in _minimum_indices(mean_primary_distances),
        },
    }


def _trajectory_equal_state_metrics(states: Sequence[Mapping[str, object]]) -> dict:
    """Collapse correlated checkpoints before any across-trajectory analysis."""

    if not states:
        raise ValueError("a trajectory must contain at least one shadow state")
    arm_by_ratio: Dict[float, Dict[str, List[float]]] = {
        ratio: {
            "p_decrease": [],
            "p_lower_than_c_mse": [],
            "mean_absolute_primary_fidelity": [],
            "mean_squared_primary_fidelity": [],
        }
        for ratio in RATIOS
    }
    pairwise_by_ratio: Dict[float, Dict[str, List[float]]] = {
        ratio: {
            "expected_loss_delta": [],
            "p_c_mse_lower": [],
            "p_other_lower": [],
            "net_win_probability": [],
            "p_decrease_difference": [],
            "absolute_fidelity_difference": [],
            "squared_fidelity_difference": [],
        }
        for ratio in RATIOS
        if ratio != 1.0
    }
    c_mse_actual_draw_winner_probabilities = []
    c_mse_expected_loss_winners = []
    c_mse_expected_loss_regrets = []
    c_mse_normalized_expected_loss_regrets = []
    expected_loss_winners_by_ratio: Dict[float, List[float]] = {
        ratio: [] for ratio in RATIOS
    }
    expected_loss_fractional_winner_share_by_ratio: Dict[float, List[float]] = {
        ratio: [] for ratio in RATIOS
    }
    mse_loss_concordances = []
    mse_loss_spearmans = []
    expected_loss_concordances = []
    expected_loss_spearmans = []
    informative_selection_states = 0
    excluded_selection_states = 0
    informative_rank_states = 0
    excluded_rank_states = 0
    for state in states:
        arms = state["arm_metrics"]
        c_mse_arm = arms[2]
        state_level = state["state_level_descriptive"]
        alignment = state["mse_loss_order_alignment"]
        if bool(state_level["selection_informative"]):
            informative_selection_states += 1
            c_mse_actual_draw_winner_probabilities.append(
                float(
                    c_mse_arm[
                        "actual_draw_probability_best_or_tied_probe_loss"
                    ]["estimate"]
                )
            )
            c_mse_expected_loss_winners.append(
                float(
                    bool(
                        state_level[
                            "c_mse_is_pair_average_expected_loss_winner_or_tied"
                        ]
                    )
                )
            )
            c_mse_expected_loss_regrets.append(
                float(state_level["c_mse_pair_average_expected_loss_regret_to_best"])
            )
            normalized_regret = state_level[
                "c_mse_normalized_expected_loss_regret_to_best"
            ]
            if normalized_regret is not None:
                c_mse_normalized_expected_loss_regrets.append(
                    float(normalized_regret)
                )
            winner_indices = list(
                state_level["pair_average_expected_loss_winner_indices"]
            )
            winner_credit = 1.0 / len(winner_indices)
            for arm_index, ratio in enumerate(RATIOS):
                is_winner = arm_index in winner_indices
                expected_loss_winners_by_ratio[ratio].append(float(is_winner))
                expected_loss_fractional_winner_share_by_ratio[ratio].append(
                    winner_credit if is_winner else 0.0
                )
        else:
            excluded_selection_states += 1

        expected_spearman = alignment[
            "expected_one_step_loss_spearman_theory_mse_vs_pair_mean_loss"
        ]
        expected_concordance = alignment[
            "expected_one_step_loss_lower_mse_lower_loss_concordance"
        ]
        pair_spearman_mean = alignment[
            "antithetic_pair_average_spearman_theory_mse_vs_probe_loss"
        ]["mean"]
        pair_concordance_mean = alignment[
            "antithetic_pair_average_lower_mse_lower_loss_concordance"
        ]["mean"]
        if expected_spearman is not None and expected_concordance is not None:
            informative_rank_states += 1
            expected_loss_spearmans.append(float(expected_spearman))
            expected_loss_concordances.append(float(expected_concordance))
        else:
            excluded_rank_states += 1
        if pair_spearman_mean is not None:
            mse_loss_spearmans.append(float(pair_spearman_mean))
        if pair_concordance_mean is not None:
            mse_loss_concordances.append(float(pair_concordance_mean))

        if not bool(state_level["selection_informative"]):
            continue
        for arm in arms:
            ratio = float(arm["threshold_ratio"])
            arm_values = arm_by_ratio[ratio]
            arm_values["p_decrease"].append(
                float(
                    arm["actual_draw_probability_loss_decrease"]["estimate"]
                )
            )
            arm_values["p_lower_than_c_mse"].append(
                float(
                    arm["actual_draw_probability_loss_lower_than_c_mse"][
                        "estimate"
                    ]
                )
            )
            arm_values["mean_absolute_primary_fidelity"].append(
                float(
                    arm[
                        "actual_draw_mean_absolute_loss_distance_to_primary_non_dp"
                    ]["estimate"]
                )
            )
            arm_values["mean_squared_primary_fidelity"].append(
                float(
                    arm[
                        "actual_draw_mean_squared_loss_distance_to_primary_non_dp"
                    ]["estimate"]
                )
            )
        for comparison in state["c_mse_pairwise_loss_comparisons"]:
            ratio = float(comparison["other_threshold_ratio"])
            other_arm = arms[RATIOS.index(ratio)]
            pairwise = pairwise_by_ratio[ratio]
            c_lower = float(
                comparison[
                    "actual_draw_probability_c_mse_loss_strictly_lower"
                ]["estimate"]
            )
            other_lower = float(
                other_arm["actual_draw_probability_loss_lower_than_c_mse"][
                    "estimate"
                ]
            )
            pairwise["expected_loss_delta"].append(
                float(comparison["paired_c_mse_loss_minus_other_loss"]["mean"])
            )
            pairwise["p_c_mse_lower"].append(c_lower)
            pairwise["p_other_lower"].append(other_lower)
            pairwise["net_win_probability"].append(c_lower - other_lower)
            pairwise["p_decrease_difference"].append(
                float(
                    c_mse_arm["actual_draw_probability_loss_decrease"][
                        "estimate"
                    ]
                )
                - float(
                    other_arm["actual_draw_probability_loss_decrease"][
                        "estimate"
                    ]
                )
            )
            pairwise["absolute_fidelity_difference"].append(
                float(
                    c_mse_arm[
                        "actual_draw_mean_absolute_loss_distance_to_primary_non_dp"
                    ]["estimate"]
                )
                - float(
                    other_arm[
                        "actual_draw_mean_absolute_loss_distance_to_primary_non_dp"
                    ]["estimate"]
                )
            )
            pairwise["squared_fidelity_difference"].append(
                float(
                    c_mse_arm[
                        "actual_draw_mean_squared_loss_distance_to_primary_non_dp"
                    ]["estimate"]
                )
                - float(
                    other_arm[
                        "actual_draw_mean_squared_loss_distance_to_primary_non_dp"
                    ]["estimate"]
                )
            )

    return {
        "checkpoint_weighting": "equal_weight_per_state_within_trajectory",
        "state_count": len(states),
        "informative_selection_state_count": informative_selection_states,
        "excluded_selection_state_count": excluded_selection_states,
        "informative_rank_state_count": informative_rank_states,
        "excluded_rank_state_count": excluded_rank_states,
        "inferential_unit": None,
        "reason_no_within_trajectory_ci": (
            "checkpoints are correlated stages of one training trajectory"
        ),
        "arm_actual_draw_metrics": [
            {
                "threshold_ratio": ratio,
                "actual_draw_probability_loss_decrease": _optional_descriptive_summary(
                    arm_by_ratio[ratio]["p_decrease"]
                ),
                "actual_draw_probability_arm_loss_lower_than_c_mse": (
                    _optional_descriptive_summary(
                        arm_by_ratio[ratio]["p_lower_than_c_mse"]
                    )
                ),
                "actual_draw_mean_absolute_loss_distance_to_primary_non_dp": (
                    _optional_descriptive_summary(
                        arm_by_ratio[ratio]["mean_absolute_primary_fidelity"]
                    )
                ),
                "actual_draw_mean_squared_loss_distance_to_primary_non_dp": (
                    _optional_descriptive_summary(
                        arm_by_ratio[ratio]["mean_squared_primary_fidelity"]
                    )
                ),
            }
            for ratio in RATIOS
        ],
        "c_mse_vs_other_metrics": [
            {
                "other_threshold_ratio": ratio,
                "pair_average_expected_loss_c_mse_minus_other": _optional_descriptive_summary(
                    pairwise_by_ratio[ratio]["expected_loss_delta"]
                ),
                "actual_draw_probability_c_mse_loss_lower": _optional_descriptive_summary(
                    pairwise_by_ratio[ratio]["p_c_mse_lower"]
                ),
                "actual_draw_probability_other_loss_lower": _optional_descriptive_summary(
                    pairwise_by_ratio[ratio]["p_other_lower"]
                ),
                "actual_draw_net_win_probability_c_mse_minus_other": (
                    _optional_descriptive_summary(
                        pairwise_by_ratio[ratio]["net_win_probability"]
                    )
                ),
                "actual_draw_probability_loss_decrease_c_mse_minus_other": (
                    _optional_descriptive_summary(
                        pairwise_by_ratio[ratio]["p_decrease_difference"]
                    )
                ),
                "actual_draw_mean_absolute_primary_fidelity_c_mse_minus_other": (
                    _optional_descriptive_summary(
                        pairwise_by_ratio[ratio]["absolute_fidelity_difference"]
                    )
                ),
                "actual_draw_mean_squared_primary_fidelity_c_mse_minus_other": (
                    _optional_descriptive_summary(
                        pairwise_by_ratio[ratio]["squared_fidelity_difference"]
                    )
                ),
            }
            for ratio in RATIOS
            if ratio != 1.0
        ],
        "expected_loss_winner_rate_by_threshold_ratio": [
            {
                "threshold_ratio": ratio,
                "winner_or_tied_rate": _optional_descriptive_summary(
                    expected_loss_winners_by_ratio[ratio]
                ),
                "fractional_winner_share": _optional_descriptive_summary(
                    expected_loss_fractional_winner_share_by_ratio[ratio]
                ),
            }
            for ratio in RATIOS
        ],
        "c_mse_actual_draw_probability_best_or_tied": _optional_descriptive_summary(
            c_mse_actual_draw_winner_probabilities
        ),
        "c_mse_pair_average_expected_loss_winner_rate": _optional_descriptive_summary(
            c_mse_expected_loss_winners
        ),
        "c_mse_pair_average_expected_loss_regret_to_best": _optional_descriptive_summary(
            c_mse_expected_loss_regrets
        ),
        "c_mse_normalized_expected_loss_regret_to_best": _optional_descriptive_summary(
            c_mse_normalized_expected_loss_regrets
        ),
        "expected_loss_mse_concordance": _optional_descriptive_summary(
            expected_loss_concordances
        ),
        "expected_loss_mse_spearman": _optional_descriptive_summary(
            expected_loss_spearmans
        ),
        "mse_loss_concordance": _optional_descriptive_summary(
            mse_loss_concordances
        ),
        "mse_loss_spearman": _optional_descriptive_summary(mse_loss_spearmans),
    }


def _trajectory_identity(metadata: Mapping[str, object]) -> dict:
    return {
        key: metadata[key]
        for key in TRAJECTORY_METADATA_KEYS
        if key in metadata and metadata[key] is not None
    }


def analyze(source: Path, *, expected_shadow_states: Optional[int] = None) -> dict:
    snapshots = _snapshot_dirs(source)
    if not snapshots:
        raise ValueError(f"no oracle snapshots found under {source}")
    states = []
    verified_snapshot_count = 0
    identities = []
    for snapshot in snapshots:
        verification = verify_snapshot(snapshot)
        verified_snapshot_count += 1
        identity = _trajectory_identity(verification["metadata"])
        if identity:
            identities.append(identity)
        report_path = snapshot / "analysis" / "shadow_report.json"
        if not report_path.is_file():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        states.append(analyze_report(report, snapshot=str(snapshot)))
    states.sort(key=lambda item: item["state_step"])
    if expected_shadow_states is not None and len(states) != expected_shadow_states:
        raise ValueError(
            f"expected {expected_shadow_states} shadow states, found {len(states)}"
        )
    if not states:
        raise ValueError("snapshots contain no shadow reports")
    if identities and any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("trajectory seed metadata changes across snapshots")
    identity = identities[0] if identities else {}
    primary_references = {
        state["comparison_primary"]["reference"] for state in states
    }
    if len(primary_references) != 1:
        raise ValueError("comparison primary changes across trajectory states")
    primary_reference = next(iter(primary_references))

    informative_selection_states = [
        state
        for state in states
        if bool(state["state_level_descriptive"]["selection_informative"])
    ]
    c_mse_arms = [
        state["arm_metrics"][2] for state in informative_selection_states
    ]
    return {
        "schema_version": 4,
        "privacy_classification": CLASSIFICATION,
        "analysis_question": (
            "Does the exact coefficient-MSE threshold have the highest "
            "conditional probability of one-step probe-loss improvement?"
        ),
        "source": str(source),
        "trajectory_identity": identity,
        "comparison_primary_reference": primary_reference,
        "verified_snapshot_count": verified_snapshot_count,
        "shadow_state_count": len(states),
        "inferential_scope": {
            "valid": (
                "Per-state confidence intervals estimate only Gaussian-mechanism "
                "noise variation conditional on that frozen state."
            ),
            "invalid": (
                "The checkpoints share one training trajectory and are correlated; "
                "they are not independent seeds and are never pooled for a "
                "population confidence interval."
            ),
            "required_for_general_claim": (
                "Independent training trajectories (preferably at least five "
                "seeds) are the population-level experimental units."
            ),
        },
        "single_trajectory_cross_state_descriptive_only": {
            "state_count": len(states),
            "informative_selection_state_count": len(
                informative_selection_states
            ),
            "excluded_selection_state_count": (
                len(states) - len(informative_selection_states)
            ),
            "c_mse_pair_average_expected_loss_winner_or_tied_state_count": sum(
                bool(
                    state["state_level_descriptive"][
                        "c_mse_is_pair_average_expected_loss_winner_or_tied"
                    ]
                )
                for state in informative_selection_states
            ),
            "c_mse_pair_average_expected_loss_closest_to_unclipped_B0_state_count": sum(
                bool(
                    state["state_level_descriptive"][
                        "c_mse_pair_average_expected_loss_closest_or_tied_to_unclipped_B0_non_dp"
                    ]
                )
                for state in informative_selection_states
            ),
            "c_mse_pair_average_expected_loss_closest_to_primary_non_dp_state_count": sum(
                bool(
                    state["state_level_descriptive"][
                        "c_mse_pair_average_expected_loss_closest_or_tied_to_primary_non_dp"
                    ]
                )
                for state in informative_selection_states
            ),
            "c_mse_actual_draw_loss_decrease_probability_estimates_by_state": [
                arm["actual_draw_probability_loss_decrease"]["estimate"]
                for arm in c_mse_arms
            ],
            "c_mse_actual_draw_best_or_tied_probability_estimates_by_state": [
                arm["actual_draw_probability_best_or_tied_probe_loss"]["estimate"]
                for arm in c_mse_arms
            ],
            "no_cross_state_confidence_interval": True,
        },
        "trajectory_equal_state_weight_metrics": _trajectory_equal_state_metrics(
            states
        ),
        "states": states,
    }


def analyze_trajectories(
    sources: Sequence[Path], *, expected_shadow_states: Optional[int] = None
) -> dict:
    """Aggregate only after reducing each input to one trajectory-level row."""

    if not sources:
        raise ValueError("at least one trajectory source is required")
    resolved_sources = [source.resolve() for source in sources]
    if len(set(resolved_sources)) != len(resolved_sources):
        raise ValueError("trajectory source paths must be unique")
    trajectories = [
        analyze(source, expected_shadow_states=expected_shadow_states)
        for source in resolved_sources
    ]
    primary_references = {
        trajectory["comparison_primary_reference"] for trajectory in trajectories
    }
    if len(primary_references) != 1:
        raise ValueError("all trajectories must use the same comparison primary")

    populated_identities = [
        trajectory["trajectory_identity"]
        for trajectory in trajectories
        if trajectory["trajectory_identity"]
    ]
    identity_keys = [
        json.dumps(identity, sort_keys=True, separators=(",", ":"))
        for identity in populated_identities
    ]
    if len(set(identity_keys)) != len(identity_keys):
        raise ValueError("duplicate trajectory seed identities are not independent")

    trajectory_metrics = [
        trajectory["trajectory_equal_state_weight_metrics"]
        for trajectory in trajectories
    ]

    def ratio_metric_values(
        collection: str, ratio_key: str, ratio: float, metric: str
    ) -> List[float]:
        values = []
        for trajectory_metric in trajectory_metrics:
            item = next(
                candidate
                for candidate in trajectory_metric[collection]
                if float(candidate[ratio_key]) == ratio
            )
            value = item[metric]["mean"]
            if value is not None:
                values.append(float(value))
        return values

    aggregate_arms = []
    for ratio in RATIOS:
        p_decrease = ratio_metric_values(
            "arm_actual_draw_metrics",
            "threshold_ratio",
            ratio,
            "actual_draw_probability_loss_decrease",
        )
        p_lower_c = ratio_metric_values(
            "arm_actual_draw_metrics",
            "threshold_ratio",
            ratio,
            "actual_draw_probability_arm_loss_lower_than_c_mse",
        )
        absolute_fidelity = ratio_metric_values(
            "arm_actual_draw_metrics",
            "threshold_ratio",
            ratio,
            "actual_draw_mean_absolute_loss_distance_to_primary_non_dp",
        )
        squared_fidelity = ratio_metric_values(
            "arm_actual_draw_metrics",
            "threshold_ratio",
            ratio,
            "actual_draw_mean_squared_loss_distance_to_primary_non_dp",
        )
        aggregate_arms.append(
            {
                "threshold_ratio": ratio,
                "trajectory_unit_actual_draw_probability_loss_decrease": (
                    _mean_summary(p_decrease, paired=False)
                ),
                "trajectory_unit_actual_draw_probability_arm_loss_lower_than_c_mse": (
                    _mean_summary(p_lower_c, paired=False)
                ),
                "trajectory_unit_actual_draw_mean_absolute_primary_non_dp_loss_distance": (
                    _mean_summary(absolute_fidelity, paired=False)
                ),
                "trajectory_unit_actual_draw_mean_squared_primary_non_dp_loss_distance": (
                    _mean_summary(squared_fidelity, paired=False)
                ),
            }
        )

    aggregate_pairwise = []
    for ratio in RATIOS:
        if ratio == 1.0:
            continue
        expected_loss_delta = ratio_metric_values(
            "c_mse_vs_other_metrics",
            "other_threshold_ratio",
            ratio,
            "pair_average_expected_loss_c_mse_minus_other",
        )
        p_c_lower = ratio_metric_values(
            "c_mse_vs_other_metrics",
            "other_threshold_ratio",
            ratio,
            "actual_draw_probability_c_mse_loss_lower",
        )
        p_other_lower = ratio_metric_values(
            "c_mse_vs_other_metrics",
            "other_threshold_ratio",
            ratio,
            "actual_draw_probability_other_loss_lower",
        )
        net_win_difference = ratio_metric_values(
            "c_mse_vs_other_metrics",
            "other_threshold_ratio",
            ratio,
            "actual_draw_net_win_probability_c_mse_minus_other",
        )
        p_decrease_difference = ratio_metric_values(
            "c_mse_vs_other_metrics",
            "other_threshold_ratio",
            ratio,
            "actual_draw_probability_loss_decrease_c_mse_minus_other",
        )
        absolute_fidelity_difference = ratio_metric_values(
            "c_mse_vs_other_metrics",
            "other_threshold_ratio",
            ratio,
            "actual_draw_mean_absolute_primary_fidelity_c_mse_minus_other",
        )
        squared_fidelity_difference = ratio_metric_values(
            "c_mse_vs_other_metrics",
            "other_threshold_ratio",
            ratio,
            "actual_draw_mean_squared_primary_fidelity_c_mse_minus_other",
        )
        aggregate_pairwise.append(
            {
                "other_threshold_ratio": ratio,
                "trajectory_unit_pair_average_expected_loss_c_mse_minus_other": _mean_summary(
                    expected_loss_delta, paired=True
                ),
                "trajectory_unit_pair_average_expected_loss_exact_sign": (
                    _exact_sign_summary(
                        expected_loss_delta, favorable_direction="negative"
                    )
                ),
                "trajectory_unit_actual_draw_probability_c_mse_loss_lower": (
                    _mean_summary(p_c_lower, paired=False)
                ),
                "trajectory_unit_actual_draw_probability_other_loss_lower": (
                    _mean_summary(p_other_lower, paired=False)
                ),
                "trajectory_unit_actual_draw_net_win_probability_c_mse_minus_other": (
                    _mean_summary(net_win_difference, paired=True)
                ),
                "trajectory_unit_actual_draw_net_win_probability_exact_sign": (
                    _exact_sign_summary(
                        net_win_difference, favorable_direction="positive"
                    )
                ),
                "trajectory_unit_actual_draw_probability_loss_decrease_c_mse_minus_other": (
                    _mean_summary(p_decrease_difference, paired=True)
                ),
                "trajectory_unit_actual_draw_probability_loss_decrease_exact_sign": (
                    _exact_sign_summary(
                        p_decrease_difference, favorable_direction="positive"
                    )
                ),
                "trajectory_unit_actual_draw_mean_absolute_primary_fidelity_c_mse_minus_other": (
                    _mean_summary(absolute_fidelity_difference, paired=True)
                ),
                "trajectory_unit_actual_draw_mean_absolute_primary_fidelity_exact_sign": (
                    _exact_sign_summary(
                        absolute_fidelity_difference,
                        favorable_direction="negative",
                    )
                ),
                "trajectory_unit_actual_draw_mean_squared_primary_fidelity_c_mse_minus_other": (
                    _mean_summary(squared_fidelity_difference, paired=True)
                ),
                "trajectory_unit_actual_draw_mean_squared_primary_fidelity_exact_sign": (
                    _exact_sign_summary(
                        squared_fidelity_difference,
                        favorable_direction="negative",
                    )
                ),
            }
        )

    def trajectory_metric(name: str) -> List[float]:
        return [
            float(metrics[name]["mean"])
            for metrics in trajectory_metrics
            if metrics[name]["mean"] is not None
        ]

    aggregate_expected_loss_winners = []
    for ratio in RATIOS:
        winner_rates = ratio_metric_values(
            "expected_loss_winner_rate_by_threshold_ratio",
            "threshold_ratio",
            ratio,
            "winner_or_tied_rate",
        )
        fractional_shares = ratio_metric_values(
            "expected_loss_winner_rate_by_threshold_ratio",
            "threshold_ratio",
            ratio,
            "fractional_winner_share",
        )
        aggregate_expected_loss_winners.append(
            {
                "threshold_ratio": ratio,
                "trajectory_unit_winner_or_tied_rate": _optional_mean_summary(
                    winner_rates, paired=False
                ),
                "trajectory_unit_fractional_winner_share": _optional_mean_summary(
                    fractional_shares, paired=False
                ),
            }
        )

    return {
        "schema_version": 2,
        "privacy_classification": CLASSIFICATION,
        "analysis_level": "multiple_independent_training_trajectories",
        "comparison_primary_reference": next(iter(primary_references)),
        "trajectory_count": len(trajectories),
        "independent_unit": "randomized_training_trajectory",
        "independence_scope": {
            "aggregation_rule": (
                "checkpoints are first averaged equally within trajectory; only "
                "the resulting one-row-per-trajectory values enter inference"
            ),
            "required_assumption": (
                "input paths represent independently randomized training "
                "trajectories, not copies or resumptions of one trajectory"
            ),
            "duplicate_full_seed_identity_rejected": True,
            "independence_not_provable_from_artifacts": True,
        },
        "trajectory_sources": [str(source) for source in resolved_sources],
        "trajectory_unit_aggregate": {
            "arm_actual_draw_metrics": aggregate_arms,
            "c_mse_vs_other_metrics": aggregate_pairwise,
            "expected_loss_winner_rate_by_threshold_ratio": (
                aggregate_expected_loss_winners
            ),
            "c_mse_actual_draw_probability_best_or_tied": _mean_summary(
                trajectory_metric("c_mse_actual_draw_probability_best_or_tied"),
                paired=False,
            ),
            "c_mse_pair_average_expected_loss_winner_rate": _mean_summary(
                trajectory_metric(
                    "c_mse_pair_average_expected_loss_winner_rate"
                ),
                paired=False,
            ),
            "c_mse_pair_average_expected_loss_regret_to_best": _optional_mean_summary(
                trajectory_metric(
                    "c_mse_pair_average_expected_loss_regret_to_best"
                ),
                paired=False,
            ),
            "c_mse_normalized_expected_loss_regret_to_best": _optional_mean_summary(
                trajectory_metric(
                    "c_mse_normalized_expected_loss_regret_to_best"
                ),
                paired=False,
            ),
            "expected_loss_mse_concordance": _optional_mean_summary(
                trajectory_metric("expected_loss_mse_concordance"), paired=False
            ),
            "expected_loss_mse_spearman": _optional_mean_summary(
                trajectory_metric("expected_loss_mse_spearman"), paired=False
            ),
            "mse_loss_concordance": _mean_summary(
                trajectory_metric("mse_loss_concordance"), paired=False
            ),
            "mse_loss_spearman": _mean_summary(
                trajectory_metric("mse_loss_spearman"), paired=False
            ),
        },
        "trajectories": trajectories,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--expected-shadow-states", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    resolved_sources = [source.resolve() for source in args.sources]
    if len(resolved_sources) == 1:
        payload = analyze(
            resolved_sources[0],
            expected_shadow_states=args.expected_shadow_states,
        )
    else:
        payload = analyze_trajectories(
            resolved_sources,
            expected_shadow_states=args.expected_shadow_states,
        )
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
