"""Frozen-state shadow loss experiments around the exact clipping-MSE oracle.

This module connects the coefficient-space calculations in :mod:`oracle_mse`
to a caller-owned model probe.  It never mutates a model itself: callbacks
receive one coefficient update at a time and are responsible for applying it,
measuring loss, and restoring the exact frozen model state before returning.

The signed per-example coefficients, unclipped aggregates, and counterfactual
losses used here are private training information.  Every result is therefore
explicitly labelled analysis-only/non-private and must not be published as a
DP-safe training artifact or used by an unaccounted training controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import torch

from .oracle_mse import (
    COMPARISON_MULTIPLIERS,
    MSEBreakdown,
    antithetic_standard_noises,
    comparison_arms,
    exact_mse_threshold,
    mse_breakdown,
    released_updates,
)


PRIVACY_CLASSIFICATION = (
    "analysis_only_contains_exact_private_training_statistics"
)
CONDITIONAL_EXPECTATION_SCOPE = (
    "conditional_on_frozen_parameters_batch_directions_and_signed_coefficients"
)
PRIMARY_REFERENCE_EXPECTED_BATCH = "expected_batch_size"
PRIMARY_REFERENCE_REALIZED_MEZO = "realized_batch_size"
PRIMARY_REFERENCE_MODES = frozenset(
    {PRIMARY_REFERENCE_EXPECTED_BATCH, PRIMARY_REFERENCE_REALIZED_MEZO}
)

LossCallback = Callable[[torch.Tensor], float]
DirectionWeightedErrorCallback = Callable[[torch.Tensor], float]


@dataclass(frozen=True)
class ShadowLossExperimentResult:
    """Serializable report plus the reusable common-random-number design.

    ``report`` contains only JSON-safe Python values.  ``standard_noises`` has
    shape ``[2 * num_noise_pairs, K]``: the first half contains independent
    standard-normal draws and the second half their exact negatives.
    ``thresholds`` has shape ``[T]``.  By default it follows the historical
    five-arm ``(0.25, 0.5, 1, 1.5, 2) * C_MSE`` design; callers may configure
    a wider multiplier grid and absolute-C anchors.
    """

    report: Mapping[str, Any]
    standard_noises: torch.Tensor
    thresholds: torch.Tensor


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _loss_value(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} callback must return a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} callback must return a finite loss")
    return result


def _call_loss(callback: LossCallback, update: torch.Tensor, name: str) -> float:
    # A clone prevents a callback that performs an in-place model update from
    # corrupting the common release tensor used by the other arms.
    return _loss_value(name, callback(update.detach().clone()))


def _call_direction_weighted_error(
    callback: DirectionWeightedErrorCallback,
    coefficient_error: torch.Tensor,
) -> float:
    return _loss_value(
        "direction_weighted_error",
        callback(coefficient_error.detach().clone()),
    )


def _sample_summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    count = len(values)
    mean = math.fsum(values) / count
    if count == 1:
        sample_std = 0.0
    else:
        sample_std = math.sqrt(
            math.fsum((value - mean) ** 2 for value in values) / (count - 1)
        )
    return {
        "count": count,
        "mean": float(mean),
        "sample_std": float(sample_std),
        "standard_error": float(sample_std / math.sqrt(count)),
    }


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Return one-based average ranks with exact-value tie handling."""

    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def _spearman(values_x: Sequence[float], values_y: Sequence[float]) -> Optional[float]:
    if len(values_x) != len(values_y):
        raise ValueError("Spearman inputs must have equal length")
    if len(values_x) < 2:
        return None
    ranks_x = _average_ranks(values_x)
    ranks_y = _average_ranks(values_y)
    mean_x = math.fsum(ranks_x) / len(ranks_x)
    mean_y = math.fsum(ranks_y) / len(ranks_y)
    centered_x = [value - mean_x for value in ranks_x]
    centered_y = [value - mean_y for value in ranks_y]
    denominator = math.sqrt(
        math.fsum(value * value for value in centered_x)
        * math.fsum(value * value for value in centered_y)
    )
    if denominator == 0.0:
        return None
    return float(
        math.fsum(x_value * y_value for x_value, y_value in zip(centered_x, centered_y))
        / denominator
    )


def _breakdown_json(breakdown: MSEBreakdown) -> Dict[str, float]:
    return {
        "clipping_bias_squared": float(breakdown.clipping_bias_squared),
        "noise_variance": float(breakdown.noise_variance),
        "total_mse": float(breakdown.total_mse),
        "noise_std_per_coordinate": float(breakdown.noise_std),
    }


def _pair_averages(values: Sequence[float], num_pairs: int) -> List[float]:
    if len(values) != 2 * num_pairs:
        raise ValueError("antithetic values must contain exactly two rows per pair")
    return [
        0.5 * (values[pair] + values[pair + num_pairs])
        for pair in range(num_pairs)
    ]


def _relative_ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0.0:
        return None
    return float(numerator / denominator)


def run_shadow_loss_experiment(
    coefficients: torch.Tensor,
    expected_batch_size: float,
    noise_multiplier: float,
    num_noise_pairs: int,
    noise_seed: int,
    branch_loss_callback: LossCallback,
    reference_loss_callback: Optional[LossCallback] = None,
    *,
    decay_only_loss_callback: Optional[LossCallback] = None,
    direction_weighted_error_callback: Optional[
        DirectionWeightedErrorCallback
    ] = None,
    primary_reference: str = PRIMARY_REFERENCE_EXPECTED_BATCH,
    c_min: float = 0.0,
    c_max: Optional[float] = None,
    comparison_multipliers: Sequence[Real] = COMPARISON_MULTIPLIERS,
    absolute_thresholds: Sequence[Real] = (),
) -> ShadowLossExperimentResult:
    """Run a configurable frozen-state clipping-threshold experiment.

    ``primary_reference`` selects which non-private update defines ``C_MSE``
    and the comparison arms.  ``expected_batch_size`` targets the
    mechanism-normalized aggregate ``sum(a_i) / B_0``; ``realized_batch_size``
    targets ordinary non-private MeZO's realized-batch aggregate
    ``sum(a_i) / B``.  Both oracle objectives remain in the report so a Poisson
    batch-size mismatch is visible rather than silently folded into clipping
    bias.

    All arms use identical standard-normal draws at their respective
    marginal noise scales.  Draws are antithetic; summaries first average the
    positive and negative member of each pair, then treat those pair averages
    as the independent Monte Carlo units.  This reduces linear noise variance
    while keeping comparisons paired across all thresholds.

    ``branch_loss_callback`` is called once per noisy candidate update.  The
    optional ``reference_loss_callback`` is called once each for no update,
    the unclipped ``B_0`` aggregate, and the unclipped realized-``B`` aggregate.
    When omitted, the branch callback is used for those three references too.
    Each callback accepts only a detached coefficient-update tensor and must
    restore any model state it changes before returning a finite scalar loss.

    ``decay_only_loss_callback``, when supplied, evaluates a zero-coefficient
    optimizer branch that still applies the training path's weight decay.  Its
    regret is the preferred way to isolate the stochastic/clipped update from
    shared decay.  Omitting it preserves the original three-reference callback
    contract and leaves decay-only regret unavailable rather than guessing it.

    ``direction_weighted_error_callback`` receives
    ``float32(release) - float32(selected_primary_reference)`` for every noisy arm.
    It should return ``sum_param ||Z delta||^2`` for the actual frozen public
    directions.  This metric excludes the learning-rate square and weight
    decay.  It exposes when coefficient-space MSE is a poor proxy because
    ``Z^T Z`` is not proportional to the identity.

    ``c_min`` and ``c_max`` constrain both exact oracle searches.  They define
    ``C_MSE`` but do not clamp comparison arms. Relative arms remain exact
    requested multiples and absolute anchors remain exact configured values.
    """

    pairs = _positive_int("num_noise_pairs", num_noise_pairs)
    if not callable(branch_loss_callback):
        raise TypeError("branch_loss_callback must be callable")
    if reference_loss_callback is not None and not callable(reference_loss_callback):
        raise TypeError("reference_loss_callback must be callable")
    if decay_only_loss_callback is not None and not callable(
        decay_only_loss_callback
    ):
        raise TypeError("decay_only_loss_callback must be callable")
    if direction_weighted_error_callback is not None and not callable(
        direction_weighted_error_callback
    ):
        raise TypeError("direction_weighted_error_callback must be callable")
    if primary_reference not in PRIMARY_REFERENCE_MODES:
        raise ValueError(
            "primary_reference must be expected_batch_size or realized_batch_size"
        )
    reference_callback = (
        reference_loss_callback
        if reference_loss_callback is not None
        else branch_loss_callback
    )
    reference_callback_name = (
        "reference_loss" if reference_loss_callback is not None else "branch_loss"
    )

    # The oracle utilities perform the full tensor, B_0, sigma, and seed
    # validation.  Retain a float64 detached view for the realized-B reference.
    expected_oracle = exact_mse_threshold(
        coefficients,
        expected_batch_size,
        noise_multiplier,
        c_min=c_min,
        c_max=c_max,
    )
    work = coefficients.detach().to(dtype=torch.float64)
    num_directions, realized_batch_size = work.shape
    if realized_batch_size <= 0:
        raise ValueError("coefficients must contain at least one example")
    realized_reference = work.sum(dim=1) / realized_batch_size
    coefficient_norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    quantile_levels = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
    norm_quantiles = torch.quantile(
        coefficient_norms,
        coefficient_norms.new_tensor(quantile_levels),
    )
    expected_reference = expected_oracle.breakdown.reference_aggregate
    realized_oracle = exact_mse_threshold(
        work,
        expected_batch_size,
        noise_multiplier,
        reference_aggregate=realized_reference,
        c_min=c_min,
        c_max=c_max,
    )

    if primary_reference == PRIMARY_REFERENCE_EXPECTED_BATCH:
        comparison_oracle = expected_oracle
        comparison_reference = expected_reference
        comparison_reference_report_key = "unclipped_expected_batch_size"
    else:
        comparison_oracle = realized_oracle
        comparison_reference = realized_reference
        comparison_reference_report_key = "unclipped_realized_batch_size"

    arm_specs = comparison_arms(
        comparison_oracle.threshold,
        comparison_multipliers=comparison_multipliers,
        absolute_thresholds=absolute_thresholds,
    )
    threshold_values = tuple(spec.threshold for spec in arm_specs)
    noises = antithetic_standard_noises(
        num_directions,
        pairs,
        noise_seed,
        device=work.device,
    )
    releases = released_updates(
        work,
        threshold_values,
        expected_batch_size,
        noise_multiplier,
        noises,
        reference_aggregate=comparison_reference,
    )
    expected_breakdowns = tuple(
        mse_breakdown(
            work,
            threshold,
            expected_batch_size,
            noise_multiplier,
            reference_aggregate=expected_reference,
        )
        for threshold in threshold_values
    )
    realized_breakdowns = tuple(
        mse_breakdown(
            work,
            threshold,
            expected_batch_size,
            noise_multiplier,
            reference_aggregate=realized_reference,
        )
        for threshold in threshold_values
    )
    expected_errors = torch.sum(
        (releases.updates - expected_reference[None, None, :]).square(), dim=2
    )
    realized_errors = torch.sum(
        (releases.updates - realized_reference[None, None, :]).square(), dim=2
    )
    # Match the OPT update path exactly: release and reference are cast
    # independently before subtraction.  Squared norms are accumulated in
    # float64 so this diagnostic measures downcast, not reduction roundoff.
    downcast_updates = releases.updates.to(dtype=torch.float32)
    downcast_expected_reference = expected_reference.to(dtype=torch.float32)
    downcast_realized_reference = realized_reference.to(dtype=torch.float32)
    downcast_expected_error_vectors = (
        downcast_updates - downcast_expected_reference[None, None, :]
    )
    downcast_realized_error_vectors = (
        downcast_updates - downcast_realized_reference[None, None, :]
    )
    downcast_primary_error_vectors = (
        downcast_expected_error_vectors
        if primary_reference == PRIMARY_REFERENCE_EXPECTED_BATCH
        else downcast_realized_error_vectors
    )
    downcast_expected_errors = torch.sum(
        downcast_expected_error_vectors.to(dtype=torch.float64).square(), dim=2
    )
    downcast_realized_errors = torch.sum(
        downcast_realized_error_vectors.to(dtype=torch.float64).square(), dim=2
    )

    zero_update = torch.zeros_like(expected_reference)
    reference_losses = {
        "no_update": _call_loss(
            reference_callback, zero_update, reference_callback_name
        ),
        "unclipped_expected_batch_size": _call_loss(
            reference_callback, expected_reference, reference_callback_name
        ),
        "unclipped_realized_batch_size": _call_loss(
            reference_callback, realized_reference, reference_callback_name
        ),
    }
    decay_only_loss = (
        None
        if decay_only_loss_callback is None
        else _call_loss(
            decay_only_loss_callback,
            zero_update,
            "decay_only_loss",
        )
    )

    num_draws = 2 * pairs
    rows: List[Dict[str, Any]] = []
    pair_losses_by_arm: List[List[float]] = []
    pair_expected_errors_by_arm: List[List[float]] = []
    pair_realized_errors_by_arm: List[List[float]] = []
    pair_downcast_expected_errors_by_arm: List[List[float]] = []
    pair_downcast_realized_errors_by_arm: List[List[float]] = []
    pair_direction_weighted_errors_by_arm: List[Optional[List[float]]] = []

    for arm_index, (spec, threshold, breakdown, realized_breakdown) in enumerate(
        zip(
            arm_specs,
            threshold_values,
            expected_breakdowns,
            realized_breakdowns,
        )
    ):
        arm_losses = [
            _call_loss(
                branch_loss_callback,
                releases.updates[arm_index, draw_index],
                "branch_loss",
            )
            for draw_index in range(num_draws)
        ]
        pair_losses = _pair_averages(arm_losses, pairs)
        expected_error_values = [
            float(value)
            for value in expected_errors[arm_index].detach().cpu().tolist()
        ]
        realized_error_values = [
            float(value)
            for value in realized_errors[arm_index].detach().cpu().tolist()
        ]
        downcast_expected_error_values = [
            float(value)
            for value in downcast_expected_errors[arm_index].detach().cpu().tolist()
        ]
        downcast_realized_error_values = [
            float(value)
            for value in downcast_realized_errors[arm_index].detach().cpu().tolist()
        ]
        direction_weighted_error_values = (
            None
            if direction_weighted_error_callback is None
            else [
                _call_direction_weighted_error(
                    direction_weighted_error_callback,
                    downcast_primary_error_vectors[arm_index, draw_index],
                )
                for draw_index in range(num_draws)
            ]
        )
        pair_expected_errors = _pair_averages(expected_error_values, pairs)
        pair_realized_errors = _pair_averages(realized_error_values, pairs)
        pair_downcast_expected_errors = _pair_averages(
            downcast_expected_error_values, pairs
        )
        pair_downcast_realized_errors = _pair_averages(
            downcast_realized_error_values, pairs
        )
        pair_direction_weighted_errors = (
            None
            if direction_weighted_error_values is None
            else _pair_averages(direction_weighted_error_values, pairs)
        )
        pair_losses_by_arm.append(pair_losses)
        pair_expected_errors_by_arm.append(pair_expected_errors)
        pair_realized_errors_by_arm.append(pair_realized_errors)
        pair_downcast_expected_errors_by_arm.append(
            pair_downcast_expected_errors
        )
        pair_downcast_realized_errors_by_arm.append(
            pair_downcast_realized_errors
        )
        pair_direction_weighted_errors_by_arm.append(
            pair_direction_weighted_errors
        )

        theory_expected = _breakdown_json(breakdown)
        theory_realized = _breakdown_json(realized_breakdown)
        for draw_index in range(num_draws):
            pair_index = draw_index if draw_index < pairs else draw_index - pairs
            sign = 1 if draw_index < pairs else -1
            probe_loss = arm_losses[draw_index]
            rows.append(
                {
                    "arm_index": arm_index,
                    "arm_label": spec.label,
                    "threshold_source": spec.source,
                    "configured_value": float(spec.configured_value),
                    "threshold_ratio": float(spec.threshold_ratio),
                    "is_c_mse": bool(spec.is_c_mse),
                    "threshold": float(threshold),
                    "noise_draw_index": draw_index,
                    "antithetic_pair_index": pair_index,
                    "antithetic_sign": sign,
                    "theory_expected_batch_reference": dict(theory_expected),
                    "theory_realized_mezo_reference": dict(theory_realized),
                    "realized_squared_error_vs_unclipped_expected_batch_size": expected_error_values[
                        draw_index
                    ],
                    "realized_squared_error_vs_unclipped_realized_batch_size": realized_error_values[
                        draw_index
                    ],
                    "float32_downcast_coefficient_squared_error_vs_unclipped_expected_batch_size": downcast_expected_error_values[
                        draw_index
                    ],
                    "float32_downcast_coefficient_squared_error_vs_unclipped_realized_batch_size": downcast_realized_error_values[
                        draw_index
                    ],
                    "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size": (
                        None
                        if direction_weighted_error_values is None
                        or primary_reference != PRIMARY_REFERENCE_EXPECTED_BATCH
                        else direction_weighted_error_values[draw_index]
                    ),
                    "direction_weighted_parameter_squared_error_vs_unclipped_realized_batch_size": (
                        None
                        if direction_weighted_error_values is None
                        or primary_reference != PRIMARY_REFERENCE_REALIZED_MEZO
                        else direction_weighted_error_values[draw_index]
                    ),
                    "direction_weighted_parameter_squared_error_vs_primary_reference": (
                        None
                        if direction_weighted_error_values is None
                        else direction_weighted_error_values[draw_index]
                    ),
                    "probe_loss": probe_loss,
                    "probe_loss_regret_vs_no_update": probe_loss
                    - reference_losses["no_update"],
                    "probe_loss_regret_vs_unclipped_expected_batch_size": probe_loss
                    - reference_losses["unclipped_expected_batch_size"],
                    "probe_loss_regret_vs_unclipped_realized_batch_size": probe_loss
                    - reference_losses["unclipped_realized_batch_size"],
                    "probe_loss_regret_vs_decay_only": (
                        None
                        if decay_only_loss is None
                        else probe_loss - decay_only_loss
                    ),
                }
            )

    c_mse_arm_index = next(
        index for index, spec in enumerate(arm_specs) if spec.is_c_mse
    )
    c_mse_pair_losses = pair_losses_by_arm[c_mse_arm_index]
    tolerance_relative = 1e-9
    tolerance_absolute = 1e-12
    c_mse_best_count = 0
    c_mse_unique_best_count = 0
    c_mse_tied_best_count = 0
    for pair_index in range(pairs):
        candidate_losses = [
            pair_losses_by_arm[arm_index][pair_index]
            for arm_index in range(len(threshold_values))
        ]
        minimum = min(candidate_losses)
        tied_indices = [
            arm_index
            for arm_index, value in enumerate(candidate_losses)
            if math.isclose(
                value,
                minimum,
                rel_tol=tolerance_relative,
                abs_tol=tolerance_absolute,
            )
        ]
        if c_mse_arm_index in tied_indices:
            c_mse_best_count += 1
            if len(tied_indices) == 1:
                c_mse_unique_best_count += 1
            else:
                c_mse_tied_best_count += 1

    threshold_arms: List[Dict[str, Any]] = []
    mean_primary_loss_regrets: List[float] = []
    theory_mses: List[float] = []
    mean_direction_weighted_errors: List[float] = []
    for arm_index, (spec, threshold, breakdown, realized_breakdown) in enumerate(
        zip(
            arm_specs,
            threshold_values,
            expected_breakdowns,
            realized_breakdowns,
        )
    ):
        pair_losses = pair_losses_by_arm[arm_index]
        pair_regret_no_update = [
            value - reference_losses["no_update"] for value in pair_losses
        ]
        pair_regret_expected = [
            value - reference_losses["unclipped_expected_batch_size"]
            for value in pair_losses
        ]
        pair_regret_realized = [
            value - reference_losses["unclipped_realized_batch_size"]
            for value in pair_losses
        ]
        pair_regret_decay_only = (
            None
            if decay_only_loss is None
            else [value - decay_only_loss for value in pair_losses]
        )
        paired_delta = [
            value - c_mse_pair_losses[pair_index]
            for pair_index, value in enumerate(pair_losses)
        ]
        primary_regrets = (
            pair_regret_expected
            if primary_reference == PRIMARY_REFERENCE_EXPECTED_BATCH
            else pair_regret_realized
        )
        primary_breakdown = (
            breakdown
            if primary_reference == PRIMARY_REFERENCE_EXPECTED_BATCH
            else realized_breakdown
        )
        primary_regret_summary = _sample_summary(primary_regrets)
        mean_primary_loss_regrets.append(primary_regret_summary["mean"])
        theory_mses.append(float(primary_breakdown.total_mse))
        if pair_direction_weighted_errors_by_arm[arm_index] is not None:
            mean_direction_weighted_errors.append(
                _sample_summary(
                    pair_direction_weighted_errors_by_arm[arm_index]
                )["mean"]
            )
        threshold_arms.append(
            {
                "arm_index": arm_index,
                "arm_label": spec.label,
                "threshold_source": spec.source,
                "configured_value": float(spec.configured_value),
                "threshold_ratio": float(spec.threshold_ratio),
                "is_c_mse": bool(arm_index == c_mse_arm_index),
                "threshold": float(threshold),
                "clipped_example_count": int(
                    (coefficient_norms > float(threshold)).sum().item()
                ),
                "clipping_fraction": float(
                    (coefficient_norms > float(threshold))
                    .to(torch.float64)
                    .mean()
                    .item()
                ),
                "theory_expected_batch_reference": _breakdown_json(breakdown),
                "theory_realized_mezo_reference": _breakdown_json(
                    realized_breakdown
                ),
                "theory_primary_reference": _breakdown_json(primary_breakdown),
                "antithetic_pair_summary": {
                    "probe_loss": _sample_summary(pair_losses),
                    "probe_loss_regret_vs_no_update": _sample_summary(
                        pair_regret_no_update
                    ),
                    "probe_loss_regret_vs_unclipped_expected_batch_size": _sample_summary(
                        pair_regret_expected
                    ),
                    "probe_loss_regret_vs_unclipped_realized_batch_size": _sample_summary(
                        pair_regret_realized
                    ),
                    "probe_loss_regret_vs_decay_only": (
                        None
                        if pair_regret_decay_only is None
                        else _sample_summary(pair_regret_decay_only)
                    ),
                    "realized_squared_error_vs_unclipped_expected_batch_size": _sample_summary(
                        pair_expected_errors_by_arm[arm_index]
                    ),
                    "realized_squared_error_vs_unclipped_realized_batch_size": _sample_summary(
                        pair_realized_errors_by_arm[arm_index]
                    ),
                    "float32_downcast_coefficient_squared_error_vs_unclipped_expected_batch_size": _sample_summary(
                        pair_downcast_expected_errors_by_arm[arm_index]
                    ),
                    "float32_downcast_coefficient_squared_error_vs_unclipped_realized_batch_size": _sample_summary(
                        pair_downcast_realized_errors_by_arm[arm_index]
                    ),
                    "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size": (
                        None
                        if pair_direction_weighted_errors_by_arm[arm_index] is None
                        or primary_reference != PRIMARY_REFERENCE_EXPECTED_BATCH
                        else _sample_summary(
                            pair_direction_weighted_errors_by_arm[arm_index]
                        )
                    ),
                    "direction_weighted_parameter_squared_error_vs_unclipped_realized_batch_size": (
                        None
                        if pair_direction_weighted_errors_by_arm[arm_index] is None
                        or primary_reference != PRIMARY_REFERENCE_REALIZED_MEZO
                        else _sample_summary(
                            pair_direction_weighted_errors_by_arm[arm_index]
                        )
                    ),
                    "direction_weighted_parameter_squared_error_vs_primary_reference": (
                        None
                        if pair_direction_weighted_errors_by_arm[arm_index] is None
                        else _sample_summary(
                            pair_direction_weighted_errors_by_arm[arm_index]
                        )
                    ),
                    "paired_probe_loss_delta_vs_c_mse": _sample_summary(
                        paired_delta
                    ),
                },
            }
        )

    spearman = _spearman(theory_mses, mean_primary_loss_regrets)
    direction_weighted_spearman = (
        None
        if direction_weighted_error_callback is None
        else _spearman(theory_mses, mean_direction_weighted_errors)
    )
    expected_to_realized_distance_squared = float(
        torch.sum((expected_reference - realized_reference).square()).item()
    )
    report: Dict[str, Any] = {
        "schema_version": 1,
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "contains_exact_private_training_statistics": True,
        "conditional_expectation_scope": CONDITIONAL_EXPECTATION_SCOPE,
        "analysis_only_warning": (
            "Non-private oracle diagnostic. Do not expose this report as a "
            "DP-safe artifact or use it in training without a separately "
            "accounted private release."
        ),
        "inputs": {
            "num_directions": num_directions,
            "realized_batch_size": realized_batch_size,
            "expected_batch_size": float(expected_batch_size),
            "noise_multiplier": float(noise_multiplier),
            "num_noise_pairs": pairs,
            "num_noise_draws": num_draws,
            "noise_seed": noise_seed,
            "coefficients_shape": [num_directions, realized_batch_size],
            "coefficients_must_include_inverse_k_scaling": True,
            "oracle_c_min": float(c_min),
            "oracle_c_max": None if c_max is None else float(c_max),
            "comparison_arm_count": len(arm_specs),
            "coefficient_norm_quantiles": {
                f"p{int(round(level * 100)):02d}": float(value)
                for level, value in zip(
                    quantile_levels, norm_quantiles.detach().cpu().tolist()
                )
            },
        },
        "design": {
            "comparison_primary_reference": primary_reference,
            "comparison_primary_reference_report_key": comparison_reference_report_key,
            "threshold_multipliers": [
                float(value) for value in comparison_multipliers
            ],
            "absolute_thresholds": [
                float(value) for value in absolute_thresholds
            ],
            "c_mse_arm_index": c_mse_arm_index,
            "arm_labels": [spec.label for spec in arm_specs],
            "common_random_numbers_across_thresholds": True,
            "antithetic_layout": (
                "rows[0:P] are independent standard normals; rows[P:2P] "
                "are their exact negatives"
            ),
            "independent_monte_carlo_unit": "antithetic_pair_average",
            "probe_loss_direction": "lower_is_better",
            "preferred_release_only_loss_regret_reference": (
                "decay_only" if decay_only_loss is not None else None
            ),
            "legacy_no_update_regret_semantics": (
                "branch_loss_minus_frozen_theta_loss; when branches apply weight "
                "decay this includes both coefficient-update and decay effects"
            ),
            "coefficient_space_mse_is_parameter_space_proxy": True,
            "coefficient_space_proxy_condition": (
                "Coefficient MSE preserves parameter-error ordering only when "
                "the fixed-direction Gram matrix Z^T Z is sufficiently close "
                "to a scalar multiple of the identity."
            ),
            "direction_weighted_parameter_error": {
                "available": bool(
                    direction_weighted_error_callback is not None
                ),
                "reference": comparison_reference_report_key,
                "coefficient_error_dtype": (
                    "float32(release)-float32(reference)"
                ),
                "quantity": "sum_over_parameters_norm_squared_Z_times_coefficient_error",
                "learning_rate_squared_included": False,
                "weight_decay_included": False,
                "optimizer_step_error_conversion": (
                    "multiply by learning_rate_squared before any shared decay"
                ),
            },
            "oracle_search_bounds_apply_to_c_mse_only": True,
            "comparison_thresholds_are_unclamped": True,
            "relative_thresholds_are_exact_c_mse_multiples": True,
            "absolute_thresholds_are_exact_configured_values": True,
        },
        "oracle": {
            "comparison_primary": {
                "reference": primary_reference,
                "reference_report_key": comparison_reference_report_key,
                "threshold": float(comparison_oracle.threshold),
                "threshold_search_min": float(comparison_oracle.c_min),
                "threshold_search_max": float(comparison_oracle.c_max),
                "interval_count": int(comparison_oracle.interval_count),
                "breakdown": _breakdown_json(comparison_oracle.breakdown),
            },
            "primary_expected_batch_reference": {
                "reference": "sum_per_example_coefficients_divided_by_B0",
                "threshold": float(expected_oracle.threshold),
                "threshold_search_min": float(expected_oracle.c_min),
                "threshold_search_max": float(expected_oracle.c_max),
                "interval_count": int(expected_oracle.interval_count),
                "breakdown": _breakdown_json(expected_oracle.breakdown),
            },
            "realized_mezo_reference_sensitivity": {
                "reference": "sum_per_example_coefficients_divided_by_realized_B",
                "threshold": float(realized_oracle.threshold),
                "threshold_ratio_to_expected_batch_reference": _relative_ratio(
                    realized_oracle.threshold, expected_oracle.threshold
                ),
                "threshold_ratio_to_comparison_primary": _relative_ratio(
                    realized_oracle.threshold, comparison_oracle.threshold
                ),
                "threshold_search_min": float(realized_oracle.c_min),
                "threshold_search_max": float(realized_oracle.c_max),
                "interval_count": int(realized_oracle.interval_count),
                "breakdown": _breakdown_json(realized_oracle.breakdown),
                "squared_distance_between_unclipped_references": expected_to_realized_distance_squared,
            },
        },
        "references": {
            "no_update": {
                "loss": reference_losses["no_update"],
                "coefficient_update_l2_norm": 0.0,
                "semantics": "frozen_theta_without_an_optimizer_step",
            },
            "decay_only": {
                "available": bool(decay_only_loss is not None),
                "loss": decay_only_loss,
                "coefficient_update_l2_norm": 0.0,
                "semantics": (
                    "zero_coefficient_update_with_the_training_paths_shared_"
                    "weight_decay; preferred baseline for release-only regret"
                ),
            },
            "unclipped_expected_batch_size": {
                "loss": reference_losses["unclipped_expected_batch_size"],
                "coefficient_update_l2_norm": float(
                    torch.linalg.vector_norm(expected_reference).item()
                ),
            },
            "unclipped_realized_batch_size": {
                "loss": reference_losses["unclipped_realized_batch_size"],
                "coefficient_update_l2_norm": float(
                    torch.linalg.vector_norm(realized_reference).item()
                ),
            },
        },
        "threshold_arms": threshold_arms,
        "draw_rows": rows,
        "cross_arm_summary": {
            "independent_unit": "antithetic_pair_average",
            "num_independent_pairs": pairs,
            "c_mse_arm_index": c_mse_arm_index,
            "c_mse_best_or_tied_pair_count": c_mse_best_count,
            "c_mse_unique_best_pair_count": c_mse_unique_best_count,
            "c_mse_tied_best_pair_count": c_mse_tied_best_count,
            "c_mse_not_best_pair_count": pairs - c_mse_best_count,
            "best_tie_relative_tolerance": tolerance_relative,
            "best_tie_absolute_tolerance": tolerance_absolute,
            "spearman_theory_total_mse_vs_mean_probe_loss_regret_to_primary_reference": spearman,
            "spearman_theory_total_mse_vs_mean_probe_loss_regret_to_unclipped_expected_batch_reference": (
                spearman
                if primary_reference == PRIMARY_REFERENCE_EXPECTED_BATCH
                else None
            ),
            "spearman_is_defined": bool(spearman is not None),
            "spearman_theory_coefficient_mse_vs_mean_direction_weighted_parameter_error": direction_weighted_spearman,
            "direction_weighted_spearman_is_defined": bool(
                direction_weighted_spearman is not None
            ),
        },
    }

    return ShadowLossExperimentResult(
        report=report,
        standard_noises=noises.detach().clone(),
        thresholds=torch.tensor(
            threshold_values, dtype=torch.float64, device=work.device
        ),
    )


__all__ = [
    "CONDITIONAL_EXPECTATION_SCOPE",
    "DirectionWeightedErrorCallback",
    "PRIMARY_REFERENCE_EXPECTED_BATCH",
    "PRIMARY_REFERENCE_MODES",
    "PRIMARY_REFERENCE_REALIZED_MEZO",
    "PRIVACY_CLASSIFICATION",
    "ShadowLossExperimentResult",
    "run_shadow_loss_experiment",
]
