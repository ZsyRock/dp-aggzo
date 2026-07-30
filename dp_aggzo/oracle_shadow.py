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

import hashlib
import json
import math
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .oracle_mse import (
    COMPARISON_MULTIPLIERS,
    MSEBreakdown,
    antithetic_standard_noises,
    coefficient_aggregate,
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

PLAIN_DIRECTIONAL_STEP = "plain_directional_step"
NATIVE_OPTIMIZER_STEP = "native_optimizer_step"
JOINT_SURFACE_STEP_MODES = frozenset(
    {PLAIN_DIRECTIONAL_STEP, NATIVE_OPTIMIZER_STEP}
)


@dataclass(frozen=True)
class LossSurfaceBranchContext:
    """Metadata for one caller-owned frozen-model loss evaluation.

    ``update`` is deliberately not stored here: the callback receives it as its
    first argument.  For an ordinary noisy branch it is the released scalar in
    standard DP-ZO units, before multiplication by ``learning_rate``.  The
    trainer-owned callback is responsible for applying
    ``theta <- theta - learning_rate * update * z`` and restoring its snapshot.

    ``reference_kind`` is one of ``no_update``, ``nonprivate_same_state``, or
    ``noisy_private_like``.  ``objective_context`` is caller-supplied, immutable
    experiment metadata such as a probe identifier; it must be JSON-safe.
    ``pair_index`` and ``pair_name`` are populated only by the selected-pair
    evaluator; they remain ``None`` for a Cartesian loss surface.
    """

    objective_name: str
    step_mode: str
    reference_kind: str
    threshold_index: Optional[int]
    threshold: Optional[float]
    learning_rate_index: Optional[int]
    learning_rate: float
    noise_draw_index: Optional[int]
    independent_repeat_index: Optional[int]
    antithetic_sign: Optional[int]
    objective_context: Mapping[str, Any]
    pair_index: Optional[int] = None
    pair_name: Optional[str] = None


JointSurfaceLossCallback = Callable[
    [torch.Tensor, float, LossSurfaceBranchContext], Real
]


@dataclass(frozen=True)
class JointLossSurfaceResult:
    """Machine-readable joint ``(C, eta)`` frozen-state diagnostic.

    With paired noise, ``standard_noises`` has shape ``[R, 1]``.  With
    threshold-independent noise, it has shape ``[C, R, 1]``.  This diagnostic
    is intentionally restricted to scalar DP-ZO.  With antithetic sampling,
    the first ``P`` rows are independent and the final ``P`` rows are their
    exact negatives.  ``thresholds`` and ``learning_rates`` preserve caller
    order.  In legacy mode ``standard_noises`` and releases are float64.  With
    mechanism-dtype emulation, both use float64 only for float64 input
    coefficients and float32 for every other floating input dtype.
    """

    report: Mapping[str, Any]
    standard_noises: torch.Tensor
    thresholds: torch.Tensor
    learning_rates: torch.Tensor


@dataclass(frozen=True)
class SelectedPairLossResult:
    """Machine-readable selected ``(C, eta)`` counterfactual diagnostic.

    Only the caller-provided named pairs are evaluated.  With paired CRN,
    ``standard_noises`` has shape ``[R, 1]``; otherwise it has shape
    ``[num_pairs, R, 1]``.  As with :class:`JointLossSurfaceResult`, this is a
    NON-PRIVATE frozen-state diagnostic and never invokes a mechanism or an
    accountant.
    """

    report: Mapping[str, Any]
    standard_noises: torch.Tensor


@dataclass(frozen=True)
class DirectionalGeometryContext:
    """Context for evaluating ``psi(a) = L(theta - a z)``."""

    objective_name: str
    step_mode: str
    evaluation_kind: str
    displacement: float
    radius: Optional[float]
    objective_context: Mapping[str, Any]


DirectionalLossCallback = Callable[[float, DirectionalGeometryContext], Real]


@dataclass(frozen=True)
class DirectionalFiniteDifferenceResult:
    """Finite-difference estimates under ``psi(a)=L(theta-a z)`` semantics."""

    report: Mapping[str, Any]


@dataclass(frozen=True)
class QuadraticFitResult:
    """Least-squares fit ``psi(a)=b0+b1*a+0.5*h*a^2``.

    The reported directional derivative is ``d = grad(L)^T z = -b1`` because
    the path is parameterized as ``theta-a*z``.  ``directional_curvature`` is
    ``h``.  Invalid or rank-deficient fits are represented explicitly instead
    of fabricating estimates.
    """

    valid: bool
    reason: Optional[str]
    num_points: int
    displacement_min: Optional[float]
    displacement_max: Optional[float]
    intercept: Optional[float]
    psi_prime_zero: Optional[float]
    directional_derivative: Optional[float]
    directional_curvature: Optional[float]
    r_squared: Optional[float]
    r_squared_defined: bool
    max_abs_residual: Optional[float]
    predicted_losses: Tuple[float, ...]

    def as_report(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "reason": self.reason,
            "num_points": self.num_points,
            "displacement_min": self.displacement_min,
            "displacement_max": self.displacement_max,
            "intercept": self.intercept,
            "psi_prime_zero": self.psi_prime_zero,
            "directional_derivative_d_grad_dot_z": self.directional_derivative,
            "directional_curvature_z_hessian_z": self.directional_curvature,
            "r_squared": self.r_squared,
            "r_squared_defined": self.r_squared_defined,
            "max_abs_residual": self.max_abs_residual,
            "predicted_losses": list(self.predicted_losses),
            "path_semantics": "psi(a)=L(theta-a*z)",
        }


@dataclass(frozen=True)
class QuadraticEtaPrediction:
    """Theory-consistent standard-learning-rate prediction for one C."""

    valid: bool
    eta: Optional[float]
    reason: Optional[str]
    numerator: Optional[float]
    denominator: Optional[float]

    def as_report(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "eta_quad": self.eta,
            "reason": self.reason,
            "numerator_d_times_mean_clip": self.numerator,
            "denominator_h_times_Q_fixed": self.denominator,
            "learning_rate_parameterization": (
                "standard_eta_multiplies_released_scale_without_extra_C"
            ),
        }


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


def _strictly_positive_grid(name: str, values: Sequence[Real]) -> Tuple[float, ...]:
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        candidates = tuple(float(value) for value in values.detach().cpu().tolist())
    else:
        candidates = tuple(values)
    if not candidates:
        raise ValueError(f"{name} must not be empty")
    resolved = []
    for value in candidates:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} values must be real numbers")
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"{name} values must be finite and strictly positive")
        resolved.append(number)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} values must be unique")
    return tuple(resolved)


def _nonnegative_grid(name: str, values: Sequence[Real]) -> Tuple[float, ...]:
    """Return a finite, unique grid whose values may include zero.

    Clipping thresholds and finite-difference radii remain strictly positive.
    This separate validator exists for learning rates because ``eta=0`` is the
    required no-update candidate in an empirical one-step-loss oracle.
    """

    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        candidates = tuple(float(value) for value in values.detach().cpu().tolist())
    else:
        candidates = tuple(values)
    if not candidates:
        raise ValueError(f"{name} must not be empty")
    resolved = []
    for value in candidates:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} values must be real numbers")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"{name} values must be finite and non-negative")
        resolved.append(number)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} values must be unique")
    return tuple(resolved)


def _surface_finite_real(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _validated_named_c_eta_pairs(
    named_pairs: Mapping[str, Tuple[Real, Real]],
) -> Tuple[Tuple[str, float, float], ...]:
    if not isinstance(named_pairs, Mapping):
        raise TypeError("named_pairs must be a mapping from name to (C, eta)")
    if not named_pairs:
        raise ValueError("named_pairs must not be empty")
    resolved = []
    for name, pair in named_pairs.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("every selected pair name must be a nonempty string")
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"selected pair {name!r} must be a two-item (C, eta) sequence"
            )
        threshold = _surface_finite_real(
            f"named_pairs[{name!r}].threshold", pair[0]
        )
        learning_rate = _surface_finite_real(
            f"named_pairs[{name!r}].learning_rate", pair[1]
        )
        if threshold <= 0.0 or learning_rate < 0.0:
            raise ValueError(
                f"selected pair {name!r} must have positive C and non-negative eta"
            )
        resolved.append((name, threshold, learning_rate))
    return tuple(resolved)


def _mechanism_dtype_surface_updates(
    coefficients: torch.Tensor,
    thresholds: Sequence[float],
    expected_batch_size: float,
    noise_multiplier: float,
    standard_noises: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replay baseline mechanism arithmetic with caller-supplied CRN noise.

    This helper is deliberately stateless: it does not instantiate or call the
    real mechanism and therefore cannot advance its generator, threshold, or
    accountant state.  It mirrors :meth:`DPAggZOMechanism.release` in the
    arithmetic dtype selected from the *original* coefficients: float64 only
    for float64 inputs, otherwise float32.  Returned updates have shape
    ``[num_thresholds, num_draws, num_directions]``.
    """

    work_dtype = (
        torch.float64 if coefficients.dtype == torch.float64 else torch.float32
    )
    work = coefficients.detach().to(dtype=work_dtype)
    noises = standard_noises.detach().to(
        device=work.device, dtype=work_dtype
    )
    if noises.ndim != 2 or noises.shape[1] != work.shape[0]:
        raise ValueError(
            "standard_noises must have shape [draws, num_directions]"
        )
    if noises.shape[0] <= 0 or not bool(torch.isfinite(noises).all().item()):
        raise ValueError("standard_noises must be nonempty and finite")

    norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    denominator_floor = torch.finfo(work_dtype).tiny
    dtype_info = torch.finfo(work_dtype)
    updates = []
    for threshold in thresholds:
        factors = torch.clamp(
            threshold / norms.clamp_min(denominator_floor), max=1.0
        )
        aggregate = (work * factors.unsqueeze(0)).sum(
            dim=1
        ) / expected_batch_size
        noise_std = noise_multiplier * threshold / expected_batch_size
        if not math.isfinite(noise_std):
            raise FloatingPointError("surface noise_std is not finite")
        if noise_multiplier > 0.0 and noise_std < dtype_info.tiny:
            raise FloatingPointError(
                "surface noise_std is too small for the emulated release dtype"
            )
        if noise_std > dtype_info.max:
            raise FloatingPointError(
                "surface noise_std exceeds the emulated release dtype"
            )
        update = aggregate.unsqueeze(0) + noise_std * noises
        if not bool(torch.isfinite(update).all().item()):
            raise FloatingPointError("emulated mechanism update is non-finite")
        updates.append(update)
    return torch.stack(updates, dim=0), noises


def _json_safe_context(value: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("objective_context must be a mapping")
    result = dict(value)
    try:
        json.dumps(result, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise TypeError("objective_context must contain only JSON-safe values") from exc
    return result


def _safe_joint_surface_loss(
    callback: JointSurfaceLossCallback,
    update: torch.Tensor,
    learning_rate: float,
    context: LossSurfaceBranchContext,
) -> Tuple[Optional[float], Optional[str]]:
    try:
        value = callback(update.detach().clone(), float(learning_rate), context)
        return _loss_value("joint_surface_loss", value), None
    except Exception as exc:  # A single numerically invalid branch is diagnostic data.
        message = f"{type(exc).__name__}: {exc}"
        return None, message[:500]


def _empty_sample_summary() -> Dict[str, Any]:
    return {
        "count": 0,
        "mean": None,
        "sample_std": None,
        "standard_error": None,
    }


def _surface_cell_summary(
    losses: Sequence[Optional[float]],
    *,
    loss_before: Optional[float],
    sign_flips: Sequence[Optional[bool]],
    independent_repeats: int,
    antithetic: bool,
) -> Dict[str, Any]:
    if len(losses) != len(sign_flips):
        raise ValueError("surface loss and sign-flip vectors must align")
    raw_valid = [float(value) for value in losses if value is not None]
    raw_summary = _sample_summary(raw_valid) if raw_valid else _empty_sample_summary()

    if antithetic:
        if len(losses) != 2 * independent_repeats:
            raise ValueError("antithetic surface cells must contain two draws per pair")
        units = []
        for pair_index in range(independent_repeats):
            positive = losses[pair_index]
            negative = losses[pair_index + independent_repeats]
            if positive is not None and negative is not None:
                units.append(0.5 * (float(positive) + float(negative)))
        independent_unit = "antithetic_pair_average"
    else:
        if len(losses) != independent_repeats:
            raise ValueError("surface cell draw count does not match repeats")
        units = list(raw_valid)
        independent_unit = "independent_noise_draw"
    unit_summary = _sample_summary(units) if units else _empty_sample_summary()

    valid_flip_values = [bool(value) for value in sign_flips if value is not None]
    loss_increases = (
        []
        if loss_before is None
        else [value > loss_before for value in raw_valid]
    )
    return {
        "independent_unit": independent_unit,
        "loss": unit_summary,
        "raw_valid_draw_loss": raw_summary,
        "valid_draw_count": len(raw_valid),
        "invalid_draw_count": len(losses) - len(raw_valid),
        "valid_independent_unit_count": len(units),
        "invalid_independent_unit_count": independent_repeats - len(units),
        "mean_loss_delta_from_frozen_theta": (
            None
            if unit_summary["mean"] is None or loss_before is None
            else float(unit_summary["mean"] - loss_before)
        ),
        "probability_one_step_loss_increases": (
            None
            if not loss_increases
            else float(sum(loss_increases) / len(loss_increases))
        ),
        "probability_noisy_aggregate_sign_flip": (
            None
            if not valid_flip_values
            else float(sum(valid_flip_values) / len(valid_flip_values))
        ),
    }


def run_c_eta_loss_surface(
    coefficients: torch.Tensor,
    thresholds: Sequence[Real],
    learning_rates: Sequence[Real],
    expected_batch_size: Real,
    noise_multiplier: Real,
    num_noise_repeats: int,
    noise_seed: int,
    loss_callback: JointSurfaceLossCallback,
    *,
    use_paired_noise: bool = True,
    antithetic: bool = True,
    emulate_mechanism_dtype: bool = False,
    step_mode: str = PLAIN_DIRECTIONAL_STEP,
    objective_name: str = "fixed_probe",
    objective_context: Optional[Mapping[str, Any]] = None,
    loss_before: Optional[Real] = None,
    nonprivate_reference: Optional[str] = PRIMARY_REFERENCE_REALIZED_MEZO,
) -> JointLossSurfaceResult:
    """Evaluate a frozen-state scalar DP-ZO ``(C, eta)`` loss surface.

    This function is intentionally model- and trainer-agnostic.  It constructs
    candidate scalar releases but never mutates parameters, calls a mechanism,
    or advances an accountant.  The caller-owned ``loss_callback`` must apply
    the supplied update from an exact snapshot, evaluate the named objective,
    and restore that snapshot before returning.

    ``num_noise_repeats`` is the total number of Gaussian loss evaluations per
    ``(C, eta)`` cell.  With ``antithetic=True`` it must be even: the first half
    are independent base draws and the second half are their negatives;
    standard errors use the pair averages as independent Monte Carlo units.
    With ``use_paired_noise=True``, one standard normal is shared by every C.
    Otherwise every C receives a domain-separated independent stream, while a
    fixed ``(C, draw)`` release remains shared by every eta.  Eta is the
    non-negative standard learning rate in
    ``theta <- theta-eta*update*z``; ``eta=0`` is the explicit no-update
    candidate, and eta is never multiplied by an additional C inside this
    module.  ``emulate_mechanism_dtype=True``
    performs clip, sum, Gaussian scaling, and addition in the baseline
    mechanism's dtype rule (float64 iff the original coefficients are float64,
    otherwise float32).  Its supplied float64 CRN draws are cast to that dtype
    before multiplication.  The default remains the historical float64 oracle
    arithmetic for backward compatibility.

    ``nonprivate_reference`` may be ``realized_batch_size``,
    ``expected_batch_size``, or ``None``.  When enabled, the corresponding
    unclipped same-state coefficient is evaluated once for every eta through the
    same callback.  Callback exceptions and non-finite branch losses are logged
    as invalid rows and excluded from empirical optima rather than aborting the
    remaining surface.  Every noisy draw row reports
    ``loss_regret_vs_nonprivate_same_eta = loss_after - L_nonDP(eta)`` when
    both losses are valid, and ``None`` otherwise.  Its surface mean uses the
    declared independent Monte Carlo unit (antithetic pair means when enabled),
    rather than an invalid or incomplete pair.
    """

    if not isinstance(coefficients, torch.Tensor):
        raise TypeError("coefficients must be a torch.Tensor")
    if coefficients.ndim != 2 or coefficients.shape[0] != 1:
        raise ValueError("joint C/eta loss surface requires scalar coefficients [1, B]")
    if coefficients.shape[1] <= 0:
        raise ValueError("joint C/eta loss surface requires a nonempty batch")
    if not coefficients.is_floating_point() or not bool(
        torch.isfinite(coefficients).all().item()
    ):
        raise ValueError("coefficients must be finite and floating point")
    if not callable(loss_callback):
        raise TypeError("loss_callback must be callable")
    requested_draws = _positive_int("num_noise_repeats", num_noise_repeats)
    if isinstance(noise_seed, bool) or not isinstance(noise_seed, int):
        raise TypeError("noise_seed must be an integer")
    if noise_seed < 0 or noise_seed > 2**63 - 1:
        raise ValueError("noise_seed must lie in [0, 2**63 - 1]")
    if not isinstance(use_paired_noise, bool):
        raise TypeError("use_paired_noise must be a boolean")
    if not isinstance(antithetic, bool):
        raise TypeError("antithetic must be a boolean")
    if not isinstance(emulate_mechanism_dtype, bool):
        raise TypeError("emulate_mechanism_dtype must be a boolean")
    if antithetic and not use_paired_noise:
        raise ValueError("antithetic noise currently requires use_paired_noise=True")
    if antithetic and requested_draws % 2 != 0:
        raise ValueError("num_noise_repeats must be even with antithetic=True")
    independent_repeats = requested_draws // 2 if antithetic else requested_draws
    if step_mode not in JOINT_SURFACE_STEP_MODES:
        raise ValueError(
            f"step_mode must be one of {sorted(JOINT_SURFACE_STEP_MODES)}"
        )
    if not isinstance(objective_name, str) or not objective_name.strip():
        raise ValueError("objective_name must be a nonempty string")
    context_payload = _json_safe_context(objective_context)
    callback_context = MappingProxyType(dict(context_payload))
    threshold_values = _strictly_positive_grid("thresholds", thresholds)
    eta_values = _nonnegative_grid("learning_rates", learning_rates)
    batch0 = _surface_finite_real(
        "expected_batch_size", expected_batch_size
    )
    if batch0 <= 0.0:
        raise ValueError("expected_batch_size must be positive")
    sigma = _surface_finite_real("noise_multiplier", noise_multiplier)
    if sigma < 0.0:
        raise ValueError("noise_multiplier must be non-negative")
    if nonprivate_reference not in {
        None,
        PRIMARY_REFERENCE_EXPECTED_BATCH,
        PRIMARY_REFERENCE_REALIZED_MEZO,
    }:
        raise ValueError(
            "nonprivate_reference must be expected_batch_size, "
            "realized_batch_size, or None"
        )

    # Validate B0/sigma and construct releases through the established oracle
    # helper.  It performs all calculations in float64; the trainer callback may
    # downcast the update exactly as its real model-update path does.
    def noises_for_seed(seed: int) -> torch.Tensor:
        generated = antithetic_standard_noises(
            1,
            independent_repeats,
            seed,
            device=coefficients.device,
        )
        return generated if antithetic else generated[:requested_draws]

    if use_paired_noise:
        generated_noises = noises_for_seed(noise_seed)
        if emulate_mechanism_dtype:
            release_updates, noises = _mechanism_dtype_surface_updates(
                coefficients,
                threshold_values,
                batch0,
                sigma,
                generated_noises,
            )
        else:
            legacy_release = released_updates(
                coefficients,
                threshold_values,
                batch0,
                sigma,
                generated_noises,
            )
            release_updates = legacy_release.updates
            noises = legacy_release.standard_noises
        noise_seeds_by_threshold = [int(noise_seed)] * len(threshold_values)
    else:
        threshold_noises = []
        threshold_updates = []
        noise_seeds_by_threshold = []
        for threshold_index, threshold in enumerate(threshold_values):
            digest = hashlib.blake2b(
                (
                    f"joint-c-eta-loss-surface-v1:{int(noise_seed)}:"
                    f"threshold-index:{threshold_index}"
                ).encode("utf-8"),
                digest_size=8,
            ).digest()
            threshold_seed = int.from_bytes(digest, "big") & ((1 << 63) - 1)
            threshold_standard_noises = noises_for_seed(threshold_seed)
            if emulate_mechanism_dtype:
                one_threshold_updates, used_noises = (
                    _mechanism_dtype_surface_updates(
                        coefficients,
                        (threshold,),
                        batch0,
                        sigma,
                        threshold_standard_noises,
                    )
                )
            else:
                legacy_release = released_updates(
                    coefficients,
                    (threshold,),
                    batch0,
                    sigma,
                    threshold_standard_noises,
                )
                one_threshold_updates = legacy_release.updates
                used_noises = legacy_release.standard_noises
            threshold_noises.append(used_noises)
            threshold_updates.append(one_threshold_updates[0])
            noise_seeds_by_threshold.append(threshold_seed)
        noises = torch.stack(threshold_noises, dim=0)
        release_updates = torch.stack(threshold_updates, dim=0)
    num_draws = requested_draws
    work = coefficients.detach().to(dtype=torch.float64)
    realized_reference_update = coefficient_aggregate(work, work.shape[1])

    if loss_before is None:
        before_context = LossSurfaceBranchContext(
            objective_name=objective_name,
            step_mode=step_mode,
            reference_kind="no_update",
            threshold_index=None,
            threshold=None,
            learning_rate_index=None,
            learning_rate=0.0,
            noise_draw_index=None,
            independent_repeat_index=None,
            antithetic_sign=None,
            objective_context=callback_context,
        )
        before_value, before_error = _safe_joint_surface_loss(
            loss_callback,
            torch.zeros(1, dtype=torch.float64, device=work.device),
            0.0,
            before_context,
        )
    else:
        before_value = _loss_value("loss_before", loss_before)
        before_error = None

    if nonprivate_reference is None:
        nonprivate_update = None
    elif nonprivate_reference == PRIMARY_REFERENCE_REALIZED_MEZO:
        nonprivate_update = realized_reference_update
    else:
        nonprivate_update = coefficient_aggregate(work, expected_batch_size)

    nonprivate_rows: List[Dict[str, Any]] = []
    nonprivate_losses: Dict[int, Optional[float]] = {}
    if nonprivate_update is not None:
        for eta_index, eta in enumerate(eta_values):
            reference_context = LossSurfaceBranchContext(
                objective_name=objective_name,
                step_mode=step_mode,
                reference_kind="nonprivate_same_state",
                threshold_index=None,
                threshold=None,
                learning_rate_index=eta_index,
                learning_rate=eta,
                noise_draw_index=None,
                independent_repeat_index=None,
                antithetic_sign=None,
                objective_context=callback_context,
            )
            value, error = _safe_joint_surface_loss(
                loss_callback,
                nonprivate_update,
                eta,
                reference_context,
            )
            nonprivate_losses[eta_index] = value
            nonprivate_rows.append(
                {
                    "learning_rate_index": eta_index,
                    "learning_rate": eta,
                    "unclipped_update": float(nonprivate_update.reshape(()).item()),
                    "loss": value,
                    "loss_delta_from_frozen_theta": (
                        None
                        if value is None or before_value is None
                        else float(value - before_value)
                    ),
                    "valid": value is not None,
                    "invalid_reason": error,
                }
            )

    reference_sign_value = float(realized_reference_update.reshape(()).item())
    reference_sign_defined = not math.isclose(
        reference_sign_value, 0.0, rel_tol=0.0, abs_tol=0.0
    )
    rows: List[Dict[str, Any]] = []
    cell_losses: Dict[Tuple[int, int], List[Optional[float]]] = {}
    cell_sign_flips: Dict[Tuple[int, int], List[Optional[bool]]] = {}
    for threshold_index, threshold in enumerate(threshold_values):
        for eta_index, eta in enumerate(eta_values):
            key = (threshold_index, eta_index)
            nonprivate_loss = nonprivate_losses.get(eta_index)
            losses: List[Optional[float]] = []
            flips: List[Optional[bool]] = []
            for draw_index in range(num_draws):
                repeat_index = (
                    draw_index % independent_repeats if antithetic else draw_index
                )
                antithetic_sign = (
                    (1 if draw_index < independent_repeats else -1)
                    if antithetic
                    else None
                )
                update = release_updates[threshold_index, draw_index]
                standard_normal = (
                    noises[draw_index]
                    if use_paired_noise
                    else noises[threshold_index, draw_index]
                )
                update_scalar = float(update.reshape(()).item())
                sign_flip = (
                    None
                    if not reference_sign_defined
                    else bool(update_scalar * reference_sign_value < 0.0)
                )
                branch_context = LossSurfaceBranchContext(
                    objective_name=objective_name,
                    step_mode=step_mode,
                    reference_kind="noisy_private_like",
                    threshold_index=threshold_index,
                    threshold=threshold,
                    learning_rate_index=eta_index,
                    learning_rate=eta,
                    noise_draw_index=draw_index,
                    independent_repeat_index=repeat_index,
                    antithetic_sign=antithetic_sign,
                    objective_context=callback_context,
                )
                value, error = _safe_joint_surface_loss(
                    loss_callback,
                    update,
                    eta,
                    branch_context,
                )
                losses.append(value)
                flips.append(sign_flip)
                rows.append(
                    {
                        "threshold_index": threshold_index,
                        "threshold": threshold,
                        "learning_rate_index": eta_index,
                        "learning_rate": eta,
                        "noise_draw_index": draw_index,
                        "independent_repeat_index": repeat_index,
                        "antithetic_sign": antithetic_sign,
                        "standard_normal": float(
                            standard_normal.reshape(()).item()
                        ),
                        "noisy_scale": update_scalar,
                        "loss_before": before_value,
                        "loss_after": value,
                        "loss_delta": (
                            None
                            if value is None or before_value is None
                            else float(value - before_value)
                        ),
                        "loss_regret_vs_nonprivate_same_eta": (
                            None
                            if value is None or nonprivate_loss is None
                            else float(value - nonprivate_loss)
                        ),
                        "loss_increased": (
                            None
                            if value is None or before_value is None
                            else bool(value > before_value)
                        ),
                        "sign_flip_vs_unclipped_realized_batch_mean": sign_flip,
                        "valid": value is not None,
                        "invalid_reason": error,
                    }
                )
            cell_losses[key] = losses
            cell_sign_flips[key] = flips

    surface_summary: List[Dict[str, Any]] = []
    for threshold_index, threshold in enumerate(threshold_values):
        for eta_index, eta in enumerate(eta_values):
            summary = _surface_cell_summary(
                cell_losses[(threshold_index, eta_index)],
                loss_before=before_value,
                sign_flips=cell_sign_flips[(threshold_index, eta_index)],
                independent_repeats=independent_repeats,
                antithetic=antithetic,
            )
            nonprivate_loss = nonprivate_losses.get(eta_index)
            mean_loss = summary["loss"]["mean"]
            summary.update(
                {
                    "threshold_index": threshold_index,
                    "threshold": threshold,
                    "learning_rate_index": eta_index,
                    "learning_rate": eta,
                    "mean_loss_regret_vs_nonprivate_same_eta": (
                        None
                        if mean_loss is None or nonprivate_loss is None
                        else float(mean_loss - nonprivate_loss)
                    ),
                }
            )
            surface_summary.append(summary)

    valid_cells = [
        cell for cell in surface_summary if cell["loss"]["mean"] is not None
    ]
    if valid_cells:
        joint_best = min(
            valid_cells,
            key=lambda cell: (
                float(cell["loss"]["mean"]),
                float(cell["threshold"]),
                float(cell["learning_rate"]),
            ),
        )
        joint_minimum_loss = float(joint_best["loss"]["mean"])
        joint_optimum: Optional[Dict[str, Any]] = {
            "threshold_index": int(joint_best["threshold_index"]),
            "threshold": float(joint_best["threshold"]),
            "learning_rate_index": int(joint_best["learning_rate_index"]),
            "learning_rate": float(joint_best["learning_rate"]),
            "mean_loss": joint_minimum_loss,
            "threshold_at_grid_edge": bool(
                joint_best["threshold_index"] in {0, len(threshold_values) - 1}
            ),
            "learning_rate_at_grid_edge": bool(
                joint_best["learning_rate_index"] in {0, len(eta_values) - 1}
            ),
        }
    else:
        joint_minimum_loss = None
        joint_optimum = None

    per_threshold_optima: List[Dict[str, Any]] = []
    for threshold_index, threshold in enumerate(threshold_values):
        candidates = [
            cell
            for cell in valid_cells
            if cell["threshold_index"] == threshold_index
        ]
        if not candidates:
            per_threshold_optima.append(
                {
                    "threshold_index": threshold_index,
                    "threshold": threshold,
                    "valid": False,
                    "reason": "all_learning_rate_branches_invalid",
                    "learning_rate_index": None,
                    "learning_rate": None,
                    "mean_loss": None,
                    "learning_rate_at_grid_edge": None,
                }
            )
            continue
        best = min(
            candidates,
            key=lambda cell: (
                float(cell["loss"]["mean"]),
                float(cell["learning_rate"]),
            ),
        )
        per_threshold_optima.append(
            {
                "threshold_index": threshold_index,
                "threshold": threshold,
                "valid": True,
                "reason": None,
                "learning_rate_index": int(best["learning_rate_index"]),
                "learning_rate": float(best["learning_rate"]),
                "mean_loss": float(best["loss"]["mean"]),
                "learning_rate_at_grid_edge": bool(
                    best["learning_rate_index"] in {0, len(eta_values) - 1}
                ),
            }
        )

    for cell in surface_summary:
        mean_loss = cell["loss"]["mean"]
        cell["mean_loss_regret_vs_joint_optimum"] = (
            None
            if mean_loss is None or joint_minimum_loss is None
            else float(mean_loss - joint_minimum_loss)
        )

    report: Dict[str, Any] = {
        "schema_version": 1,
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "contains_exact_private_training_statistics": True,
        "conditional_expectation_scope": CONDITIONAL_EXPECTATION_SCOPE,
        "analysis_only_warning": (
            "NON-PRIVATE oracle diagnostic: the function consumes exact raw "
            "per-example coefficients and counterfactual losses."
        ),
        "inputs": {
            "coefficients_shape": [1, int(work.shape[1])],
            "realized_batch_size": int(work.shape[1]),
            "expected_batch_size": float(expected_batch_size),
            "noise_multiplier": float(noise_multiplier),
            "coefficient_input_dtype": str(coefficients.dtype),
            "emulate_mechanism_dtype": emulate_mechanism_dtype,
            "release_arithmetic_dtype": str(release_updates.dtype),
            "standard_noises_dtype": str(noises.dtype),
            "thresholds": list(threshold_values),
            "learning_rates": list(eta_values),
            "num_noise_repeats": requested_draws,
            "num_independent_noise_repeats": independent_repeats,
            "num_noise_draws": num_draws,
            "noise_seed": int(noise_seed),
            "noise_seeds_by_threshold": noise_seeds_by_threshold,
            "use_paired_noise": use_paired_noise,
            "antithetic": antithetic,
            "objective_name": objective_name,
            "objective_context": context_payload,
            "step_mode": step_mode,
        },
        "design": {
            "scalar_dpzo_only": True,
            "common_standard_normal_across_thresholds": use_paired_noise,
            "independent_standard_normal_stream_per_threshold": (
                not use_paired_noise
            ),
            "same_release_shared_across_learning_rates": True,
            "release_arithmetic_contract": (
                "baseline_mechanism_dtype_float64_iff_input_float64_else_float32"
                if emulate_mechanism_dtype
                else "legacy_oracle_float64"
            ),
            "pre_generated_standard_normals_cast_before_noise_multiplication": (
                emulate_mechanism_dtype
            ),
            "learning_rate_parameterization": (
                "standard_eta_multiplies_released_scale_without_extra_C"
            ),
            "zero_learning_rate_is_no_update_candidate": True,
            "release_formula": (
                "sum_i clip_C(Delta_i)/B0 + (noise_multiplier*C/B0)*zeta"
            ),
            "callback_contract": (
                "callback(update, eta, context) owns exact model-state restore"
            ),
            "function_mutates_trainer_or_privacy_state": False,
            "independent_monte_carlo_unit": (
                "antithetic_pair_average"
                if antithetic
                else "independent_noise_draw"
            ),
            "draw_row_loss_regret_semantics": (
                "loss_after_minus_nonprivate_same_state_loss_at_identical_eta;"
                "None_if_either_loss_is_invalid_or_reference_is_disabled"
            ),
            "surface_mean_loss_regret_semantics": (
                "mean_over_declared_independent_Monte_Carlo_units_minus_"
                "nonprivate_same_state_loss_at_identical_eta"
            ),
        },
        "references": {
            "frozen_theta": {
                "loss": before_value,
                "valid": before_value is not None,
                "invalid_reason": before_error,
            },
            "nonprivate_same_state": {
                "enabled": nonprivate_update is not None,
                "normalization": nonprivate_reference,
                "unclipped_update": (
                    None
                    if nonprivate_update is None
                    else float(nonprivate_update.reshape(()).item())
                ),
                "rows": nonprivate_rows,
            },
            "sign_flip_reference": {
                "normalization": "realized_batch_size",
                "unclipped_update": reference_sign_value,
                "sign_defined": reference_sign_defined,
            },
        },
        "draw_rows": rows,
        "surface_summary": surface_summary,
        "empirical_joint_optimum": joint_optimum,
        "empirical_eta_optimum_per_threshold": per_threshold_optima,
        "all_surface_branches_invalid": not bool(valid_cells),
    }
    # Enforce the machine-readable contract here, before returning a large run.
    json.dumps(report, allow_nan=False)
    return JointLossSurfaceResult(
        report=report,
        standard_noises=noises.detach().clone(),
        thresholds=torch.tensor(
            threshold_values, dtype=torch.float64, device=work.device
        ),
        learning_rates=torch.tensor(
            eta_values, dtype=torch.float64, device=work.device
        ),
    )


def run_selected_c_eta_pairs(
    coefficients: torch.Tensor,
    named_pairs: Mapping[str, Tuple[Real, Real]],
    expected_batch_size: Real,
    noise_multiplier: Real,
    num_noise_repeats: int,
    noise_seed: int,
    loss_callback: JointSurfaceLossCallback,
    *,
    use_paired_noise: bool = True,
    antithetic: bool = True,
    emulate_mechanism_dtype: bool = False,
    step_mode: str = PLAIN_DIRECTIONAL_STEP,
    objective_name: str = "fixed_probe",
    objective_context: Optional[Mapping[str, Any]] = None,
    loss_before: Optional[Real] = None,
    nonprivate_reference: Optional[str] = PRIMARY_REFERENCE_REALIZED_MEZO,
) -> SelectedPairLossResult:
    """Evaluate only caller-selected named ``(C, eta)`` counterfactuals.

    ``named_pairs`` is an insertion-ordered mapping such as
    ``{"rho": (C_rho, eta_rho), "mse": (C_mse, eta_mse)}``.  Unlike
    :func:`run_c_eta_loss_surface`, this function never forms the Cartesian
    product of its thresholds and learning rates: each pair receives exactly
    ``num_noise_repeats`` noisy loss evaluations.

    Thresholds must be positive and learning rates must be non-negative.
    ``eta=0`` is the explicit no-update policy candidate.

    With ``use_paired_noise=True`` (the default), every pair uses the same
    standard-normal draw at a given draw index, scaled by its own threshold.
    Antithetic inference uses pair averages as independent Monte Carlo units.
    ``emulate_mechanism_dtype`` has the same stateless arithmetic semantics as
    the joint surface API.  The function consumes exact private coefficients
    and counterfactual losses, but never invokes a mechanism, RNG owned by a
    mechanism, optimizer, or privacy accountant.
    """

    if not isinstance(coefficients, torch.Tensor):
        raise TypeError("coefficients must be a torch.Tensor")
    if coefficients.ndim != 2 or coefficients.shape[0] != 1:
        raise ValueError("selected-pair evaluation requires scalar coefficients [1, B]")
    if coefficients.shape[1] <= 0:
        raise ValueError("selected-pair evaluation requires a nonempty batch")
    if not coefficients.is_floating_point() or not bool(
        torch.isfinite(coefficients).all().item()
    ):
        raise ValueError("coefficients must be finite and floating point")
    if not callable(loss_callback):
        raise TypeError("loss_callback must be callable")
    pairs = _validated_named_c_eta_pairs(named_pairs)
    requested_draws = _positive_int("num_noise_repeats", num_noise_repeats)
    if isinstance(noise_seed, bool) or not isinstance(noise_seed, int):
        raise TypeError("noise_seed must be an integer")
    if noise_seed < 0 or noise_seed > 2**63 - 1:
        raise ValueError("noise_seed must lie in [0, 2**63 - 1]")
    if not isinstance(use_paired_noise, bool):
        raise TypeError("use_paired_noise must be a boolean")
    if not isinstance(antithetic, bool):
        raise TypeError("antithetic must be a boolean")
    if not isinstance(emulate_mechanism_dtype, bool):
        raise TypeError("emulate_mechanism_dtype must be a boolean")
    if antithetic and not use_paired_noise:
        raise ValueError("antithetic noise currently requires use_paired_noise=True")
    if antithetic and requested_draws % 2 != 0:
        raise ValueError("num_noise_repeats must be even with antithetic=True")
    independent_repeats = requested_draws // 2 if antithetic else requested_draws
    if step_mode not in JOINT_SURFACE_STEP_MODES:
        raise ValueError(
            f"step_mode must be one of {sorted(JOINT_SURFACE_STEP_MODES)}"
        )
    if not isinstance(objective_name, str) or not objective_name.strip():
        raise ValueError("objective_name must be a nonempty string")
    context_payload = _json_safe_context(objective_context)
    callback_context = MappingProxyType(dict(context_payload))
    batch0 = _surface_finite_real("expected_batch_size", expected_batch_size)
    if batch0 <= 0.0:
        raise ValueError("expected_batch_size must be positive")
    sigma = _surface_finite_real("noise_multiplier", noise_multiplier)
    if sigma < 0.0:
        raise ValueError("noise_multiplier must be non-negative")
    if nonprivate_reference not in {
        None,
        PRIMARY_REFERENCE_EXPECTED_BATCH,
        PRIMARY_REFERENCE_REALIZED_MEZO,
    }:
        raise ValueError(
            "nonprivate_reference must be expected_batch_size, "
            "realized_batch_size, or None"
        )

    def noises_for_seed(seed: int) -> torch.Tensor:
        generated = antithetic_standard_noises(
            1,
            independent_repeats,
            seed,
            device=coefficients.device,
        )
        return generated if antithetic else generated[:requested_draws]

    thresholds = tuple(pair[1] for pair in pairs)
    if use_paired_noise:
        generated_noises = noises_for_seed(noise_seed)
        if emulate_mechanism_dtype:
            release_updates, noises = _mechanism_dtype_surface_updates(
                coefficients,
                thresholds,
                batch0,
                sigma,
                generated_noises,
            )
        else:
            legacy_release = released_updates(
                coefficients,
                thresholds,
                batch0,
                sigma,
                generated_noises,
            )
            release_updates = legacy_release.updates
            noises = legacy_release.standard_noises
        noise_seeds_by_pair = [int(noise_seed)] * len(pairs)
    else:
        pair_noises = []
        pair_updates = []
        noise_seeds_by_pair = []
        for pair_index, (_name, threshold, _eta) in enumerate(pairs):
            digest = hashlib.blake2b(
                (
                    f"selected-c-eta-pairs-v1:{int(noise_seed)}:"
                    f"pair-index:{pair_index}"
                ).encode("utf-8"),
                digest_size=8,
            ).digest()
            pair_seed = int.from_bytes(digest, "big") & ((1 << 63) - 1)
            generated_noises = noises_for_seed(pair_seed)
            if emulate_mechanism_dtype:
                one_pair_updates, used_noises = _mechanism_dtype_surface_updates(
                    coefficients,
                    (threshold,),
                    batch0,
                    sigma,
                    generated_noises,
                )
            else:
                legacy_release = released_updates(
                    coefficients,
                    (threshold,),
                    batch0,
                    sigma,
                    generated_noises,
                )
                one_pair_updates = legacy_release.updates
                used_noises = legacy_release.standard_noises
            pair_noises.append(used_noises)
            pair_updates.append(one_pair_updates[0])
            noise_seeds_by_pair.append(pair_seed)
        noises = torch.stack(pair_noises, dim=0)
        release_updates = torch.stack(pair_updates, dim=0)

    work = coefficients.detach().to(dtype=torch.float64)
    realized_reference_update = coefficient_aggregate(work, work.shape[1])
    if loss_before is None:
        before_context = LossSurfaceBranchContext(
            objective_name=objective_name,
            step_mode=step_mode,
            reference_kind="no_update",
            threshold_index=None,
            threshold=None,
            learning_rate_index=None,
            learning_rate=0.0,
            noise_draw_index=None,
            independent_repeat_index=None,
            antithetic_sign=None,
            objective_context=callback_context,
        )
        before_value, before_error = _safe_joint_surface_loss(
            loss_callback,
            torch.zeros(1, dtype=torch.float64, device=work.device),
            0.0,
            before_context,
        )
    else:
        before_value = _loss_value("loss_before", loss_before)
        before_error = None

    if nonprivate_reference is None:
        nonprivate_update = None
    elif nonprivate_reference == PRIMARY_REFERENCE_REALIZED_MEZO:
        nonprivate_update = realized_reference_update
    else:
        nonprivate_update = coefficient_aggregate(work, batch0)

    unique_etas = []
    for _name, _threshold, eta in pairs:
        if eta not in unique_etas:
            unique_etas.append(eta)
    nonprivate_rows: List[Dict[str, Any]] = []
    nonprivate_losses: Dict[float, Optional[float]] = {}
    if nonprivate_update is not None:
        for eta_index, eta in enumerate(unique_etas):
            reference_context = LossSurfaceBranchContext(
                objective_name=objective_name,
                step_mode=step_mode,
                reference_kind="nonprivate_same_state",
                threshold_index=None,
                threshold=None,
                learning_rate_index=eta_index,
                learning_rate=eta,
                noise_draw_index=None,
                independent_repeat_index=None,
                antithetic_sign=None,
                objective_context=callback_context,
            )
            value, error = _safe_joint_surface_loss(
                loss_callback,
                nonprivate_update,
                eta,
                reference_context,
            )
            nonprivate_losses[eta] = value
            nonprivate_rows.append(
                {
                    "learning_rate_reference_index": eta_index,
                    "learning_rate": eta,
                    "unclipped_update": float(
                        nonprivate_update.reshape(()).item()
                    ),
                    "loss": value,
                    "loss_delta_from_frozen_theta": (
                        None
                        if value is None or before_value is None
                        else float(value - before_value)
                    ),
                    "valid": value is not None,
                    "invalid_reason": error,
                }
            )

    reference_sign_value = float(realized_reference_update.reshape(()).item())
    reference_sign_defined = not math.isclose(
        reference_sign_value, 0.0, rel_tol=0.0, abs_tol=0.0
    )
    rows: List[Dict[str, Any]] = []
    losses_by_pair: Dict[int, List[Optional[float]]] = {}
    flips_by_pair: Dict[int, List[Optional[bool]]] = {}
    for pair_index, (pair_name, threshold, eta) in enumerate(pairs):
        nonprivate_loss = nonprivate_losses.get(eta)
        losses: List[Optional[float]] = []
        flips: List[Optional[bool]] = []
        for draw_index in range(requested_draws):
            repeat_index = (
                draw_index % independent_repeats if antithetic else draw_index
            )
            antithetic_sign = (
                (1 if draw_index < independent_repeats else -1)
                if antithetic
                else None
            )
            update = release_updates[pair_index, draw_index]
            standard_normal = (
                noises[draw_index]
                if use_paired_noise
                else noises[pair_index, draw_index]
            )
            update_scalar = float(update.reshape(()).item())
            sign_flip = (
                None
                if not reference_sign_defined
                else bool(update_scalar * reference_sign_value < 0.0)
            )
            branch_context = LossSurfaceBranchContext(
                objective_name=objective_name,
                step_mode=step_mode,
                reference_kind="noisy_private_like",
                threshold_index=pair_index,
                threshold=threshold,
                learning_rate_index=pair_index,
                learning_rate=eta,
                noise_draw_index=draw_index,
                independent_repeat_index=repeat_index,
                antithetic_sign=antithetic_sign,
                objective_context=callback_context,
                pair_index=pair_index,
                pair_name=pair_name,
            )
            value, error = _safe_joint_surface_loss(
                loss_callback, update, eta, branch_context
            )
            losses.append(value)
            flips.append(sign_flip)
            rows.append(
                {
                    "pair_index": pair_index,
                    "pair_name": pair_name,
                    "threshold": threshold,
                    "learning_rate": eta,
                    "noise_draw_index": draw_index,
                    "independent_repeat_index": repeat_index,
                    "antithetic_sign": antithetic_sign,
                    "standard_normal": float(
                        standard_normal.reshape(()).item()
                    ),
                    "noisy_scale": update_scalar,
                    "loss_before": before_value,
                    "loss_after": value,
                    "loss_delta": (
                        None
                        if value is None or before_value is None
                        else float(value - before_value)
                    ),
                    "loss_regret_vs_nonprivate_same_eta": (
                        None
                        if value is None or nonprivate_loss is None
                        else float(value - nonprivate_loss)
                    ),
                    "loss_increased": (
                        None
                        if value is None or before_value is None
                        else bool(value > before_value)
                    ),
                    "sign_flip_vs_unclipped_realized_batch_mean": sign_flip,
                    "valid": value is not None,
                    "invalid_reason": error,
                }
            )
        losses_by_pair[pair_index] = losses
        flips_by_pair[pair_index] = flips

    pair_summaries: List[Dict[str, Any]] = []
    for pair_index, (pair_name, threshold, eta) in enumerate(pairs):
        summary = _surface_cell_summary(
            losses_by_pair[pair_index],
            loss_before=before_value,
            sign_flips=flips_by_pair[pair_index],
            independent_repeats=independent_repeats,
            antithetic=antithetic,
        )
        mean_loss = summary["loss"]["mean"]
        nonprivate_loss = nonprivate_losses.get(eta)
        summary.update(
            {
                "pair_index": pair_index,
                "pair_name": pair_name,
                "threshold": threshold,
                "learning_rate": eta,
                "mean_loss_regret_vs_nonprivate_same_eta": (
                    None
                    if mean_loss is None or nonprivate_loss is None
                    else float(mean_loss - nonprivate_loss)
                ),
            }
        )
        pair_summaries.append(summary)

    valid_summaries = [
        summary
        for summary in pair_summaries
        if summary["loss"]["mean"] is not None
    ]
    if valid_summaries:
        best = min(
            valid_summaries,
            key=lambda summary: (
                float(summary["loss"]["mean"]),
                int(summary["pair_index"]),
            ),
        )
        best_loss = float(best["loss"]["mean"])
        joint_best_pair: Optional[Dict[str, Any]] = {
            "pair_index": int(best["pair_index"]),
            "pair_name": str(best["pair_name"]),
            "threshold": float(best["threshold"]),
            "learning_rate": float(best["learning_rate"]),
            "mean_loss": best_loss,
            "mean_loss_regret_vs_nonprivate_same_eta": best[
                "mean_loss_regret_vs_nonprivate_same_eta"
            ],
        }
    else:
        best_loss = None
        joint_best_pair = None
    for summary in pair_summaries:
        mean_loss = summary["loss"]["mean"]
        regret = (
            None
            if mean_loss is None or best_loss is None
            else float(mean_loss - best_loss)
        )
        summary["joint_best_loss_regret"] = regret
        summary["mean_loss_regret_vs_joint_best_pair"] = regret

    report: Dict[str, Any] = {
        "schema_version": 1,
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "contains_exact_private_training_statistics": True,
        "conditional_expectation_scope": CONDITIONAL_EXPECTATION_SCOPE,
        "analysis_only_warning": (
            "NON-PRIVATE selected-pair diagnostic: consumes exact raw "
            "per-example coefficients and counterfactual losses."
        ),
        "inputs": {
            "coefficients_shape": [1, int(work.shape[1])],
            "realized_batch_size": int(work.shape[1]),
            "expected_batch_size": batch0,
            "noise_multiplier": sigma,
            "named_pairs": [
                {
                    "pair_index": pair_index,
                    "pair_name": name,
                    "threshold": threshold,
                    "learning_rate": eta,
                }
                for pair_index, (name, threshold, eta) in enumerate(pairs)
            ],
            "num_selected_pairs": len(pairs),
            "num_noise_repeats": requested_draws,
            "num_independent_noise_repeats": independent_repeats,
            "num_noisy_loss_evaluations": len(pairs) * requested_draws,
            "noise_seed": int(noise_seed),
            "noise_seeds_by_pair": noise_seeds_by_pair,
            "use_paired_noise": use_paired_noise,
            "antithetic": antithetic,
            "coefficient_input_dtype": str(coefficients.dtype),
            "emulate_mechanism_dtype": emulate_mechanism_dtype,
            "release_arithmetic_dtype": str(release_updates.dtype),
            "standard_noises_dtype": str(noises.dtype),
            "objective_name": objective_name,
            "objective_context": context_payload,
            "step_mode": step_mode,
        },
        "design": {
            "scalar_dpzo_only": True,
            "selected_pairs_only": True,
            "cartesian_product_evaluated": False,
            "common_standard_normal_across_pairs": use_paired_noise,
            "independent_standard_normal_stream_per_pair": (
                not use_paired_noise
            ),
            "independent_monte_carlo_unit": (
                "antithetic_pair_average"
                if antithetic
                else "independent_noise_draw"
            ),
            "same_pair_release_evaluated_only_at_its_selected_learning_rate": True,
            "learning_rate_parameterization": (
                "standard_eta_multiplies_released_scale_without_extra_C"
            ),
            "zero_learning_rate_is_no_update_candidate": True,
            "release_formula": (
                "sum_i clip_C(Delta_i)/B0 + (noise_multiplier*C/B0)*zeta"
            ),
            "release_arithmetic_contract": (
                "baseline_mechanism_dtype_float64_iff_input_float64_else_float32"
                if emulate_mechanism_dtype
                else "legacy_oracle_float64"
            ),
            "pre_generated_standard_normals_cast_before_noise_multiplication": (
                emulate_mechanism_dtype
            ),
            "function_calls_stateful_mechanism": False,
            "function_calls_privacy_accountant": False,
            "callback_contract": (
                "callback(update, eta, context) owns exact model-state restore"
            ),
            "joint_best_loss_regret_semantics": (
                "pair_mean_loss_minus_minimum_valid_pair_mean_loss"
            ),
        },
        "references": {
            "frozen_theta": {
                "loss": before_value,
                "valid": before_value is not None,
                "invalid_reason": before_error,
            },
            "nonprivate_same_state": {
                "enabled": nonprivate_update is not None,
                "normalization": nonprivate_reference,
                "unclipped_update": (
                    None
                    if nonprivate_update is None
                    else float(nonprivate_update.reshape(()).item())
                ),
                "rows": nonprivate_rows,
            },
            "sign_flip_reference": {
                "normalization": "realized_batch_size",
                "unclipped_update": reference_sign_value,
                "sign_defined": reference_sign_defined,
            },
        },
        "draw_rows": rows,
        "pair_summary": pair_summaries,
        "joint_best_pair": joint_best_pair,
        "all_pair_branches_invalid": not bool(valid_summaries),
    }
    json.dumps(report, allow_nan=False)
    return SelectedPairLossResult(
        report=report,
        standard_noises=noises.detach().clone(),
    )


def _safe_directional_loss(
    callback: DirectionalLossCallback,
    displacement: float,
    context: DirectionalGeometryContext,
) -> Tuple[Optional[float], Optional[str]]:
    try:
        value = callback(float(displacement), context)
        return _loss_value("directional_loss", value), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"[:500]


def _stability_summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "minimum": None,
            "maximum": None,
            "range": None,
            "relative_range_to_mean_magnitude": None,
        }
    mean = math.fsum(values) / len(values)
    minimum = min(values)
    maximum = max(values)
    scale = abs(mean)
    return {
        "count": len(values),
        "mean": float(mean),
        "minimum": float(minimum),
        "maximum": float(maximum),
        "range": float(maximum - minimum),
        "relative_range_to_mean_magnitude": (
            None if scale == 0.0 else float((maximum - minimum) / scale)
        ),
    }


def directional_finite_differences(
    loss_callback: DirectionalLossCallback,
    radii: Sequence[Real],
    *,
    step_mode: str = PLAIN_DIRECTIONAL_STEP,
    objective_name: str = "fixed_probe",
    objective_context: Optional[Mapping[str, Any]] = None,
    center_loss: Optional[Real] = None,
) -> DirectionalFiniteDifferenceResult:
    """Estimate ``d=grad(L)^T z`` and ``h=z^T Hessian(L) z`` at several radii.

    The callback receives a signed displacement ``a`` and must evaluate
    ``psi(a)=L(theta-a*z)`` from the same frozen snapshot.  Consequently
    ``L(theta+r*z)=psi(-r)`` and ``L(theta-r*z)=psi(+r)``; the directional
    derivative is ``[psi(-r)-psi(+r)]/(2r)``, not the opposite sign.
    Invalid evaluations are retained in the report and do not suppress results
    at other radii.
    """

    if not callable(loss_callback):
        raise TypeError("loss_callback must be callable")
    if step_mode not in JOINT_SURFACE_STEP_MODES:
        raise ValueError(
            f"step_mode must be one of {sorted(JOINT_SURFACE_STEP_MODES)}"
        )
    if not isinstance(objective_name, str) or not objective_name.strip():
        raise ValueError("objective_name must be a nonempty string")
    radius_values = _strictly_positive_grid("radii", radii)
    context_payload = _json_safe_context(objective_context)
    callback_context = MappingProxyType(dict(context_payload))

    if center_loss is None:
        center_context = DirectionalGeometryContext(
            objective_name=objective_name,
            step_mode=step_mode,
            evaluation_kind="center_theta",
            displacement=0.0,
            radius=None,
            objective_context=callback_context,
        )
        center_value, center_error = _safe_directional_loss(
            loss_callback, 0.0, center_context
        )
    else:
        center_value = _loss_value("center_loss", center_loss)
        center_error = None

    rows: List[Dict[str, Any]] = []
    derivative_values: List[float] = []
    curvature_values: List[float] = []
    for radius in radius_values:
        plus_context = DirectionalGeometryContext(
            objective_name=objective_name,
            step_mode=step_mode,
            evaluation_kind="theta_plus_r_z",
            displacement=-radius,
            radius=radius,
            objective_context=callback_context,
        )
        minus_context = DirectionalGeometryContext(
            objective_name=objective_name,
            step_mode=step_mode,
            evaluation_kind="theta_minus_r_z",
            displacement=radius,
            radius=radius,
            objective_context=callback_context,
        )
        loss_plus, plus_error = _safe_directional_loss(
            loss_callback, -radius, plus_context
        )
        loss_minus, minus_error = _safe_directional_loss(
            loss_callback, radius, minus_context
        )
        valid = (
            center_value is not None
            and loss_plus is not None
            and loss_minus is not None
        )
        if valid:
            derivative = float((loss_plus - loss_minus) / (2.0 * radius))
            curvature = float(
                (loss_plus - 2.0 * center_value + loss_minus) / (radius * radius)
            )
            derivative_values.append(derivative)
            curvature_values.append(curvature)
        else:
            derivative = None
            curvature = None
        rows.append(
            {
                "radius": radius,
                "psi_minus_r_loss_theta_plus_r_z": loss_plus,
                "psi_zero_loss_theta": center_value,
                "psi_plus_r_loss_theta_minus_r_z": loss_minus,
                "directional_derivative_d_grad_dot_z": derivative,
                "directional_curvature_z_hessian_z": curvature,
                "positive_curvature": (
                    None if curvature is None else bool(curvature > 0.0)
                ),
                "valid": valid,
                "invalid_reasons": {
                    "center": center_error,
                    "theta_plus_r_z": plus_error,
                    "theta_minus_r_z": minus_error,
                },
            }
        )

    report = {
        "schema_version": 1,
        "path_semantics": "psi(a)=L(theta-a*z)",
        "directional_derivative_formula": "[psi(-r)-psi(+r)]/(2r)",
        "directional_curvature_formula": "[psi(-r)-2psi(0)+psi(+r)]/r^2",
        "objective_name": objective_name,
        "objective_context": context_payload,
        "step_mode": step_mode,
        "center_loss": center_value,
        "center_invalid_reason": center_error,
        "rows": rows,
        "directional_derivative_stability": _stability_summary(
            derivative_values
        ),
        "directional_curvature_stability": _stability_summary(curvature_values),
        "all_radii_invalid": not bool(derivative_values),
    }
    json.dumps(report, allow_nan=False)
    return DirectionalFiniteDifferenceResult(report=report)


def fit_directional_quadratic(
    displacements: Sequence[Real], losses: Sequence[Real]
) -> QuadraticFitResult:
    """Least-squares fit along ``psi(a)=L(theta-a*z)`` without model access."""

    if len(displacements) != len(losses):
        raise ValueError("displacements and losses must have equal length")
    count = len(displacements)
    if count == 0:
        return QuadraticFitResult(
            False, "no_points", 0, None, None, None, None, None, None, None,
            False, None, (),
        )
    try:
        x_values = [float(value) for value in displacements]
        y_values = [float(value) for value in losses]
    except (TypeError, ValueError) as exc:
        raise TypeError("quadratic-fit inputs must be real numbers") from exc
    if not all(math.isfinite(value) for value in x_values + y_values):
        return QuadraticFitResult(
            False,
            "non_finite_input",
            count,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            (),
        )
    minimum = min(x_values)
    maximum = max(x_values)
    if count < 3 or len(set(x_values)) < 3:
        return QuadraticFitResult(
            False,
            "at_least_three_unique_displacements_required",
            count,
            minimum,
            maximum,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            (),
        )

    x = torch.tensor(x_values, dtype=torch.float64)
    y = torch.tensor(y_values, dtype=torch.float64)
    design = torch.stack((torch.ones_like(x), x, 0.5 * x.square()), dim=1)
    rank = int(torch.linalg.matrix_rank(design).item())
    if rank < 3:
        return QuadraticFitResult(
            False,
            "rank_deficient_quadratic_design",
            count,
            minimum,
            maximum,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            (),
        )
    try:
        coefficients = torch.linalg.lstsq(design, y.unsqueeze(1)).solution[:3, 0]
    except RuntimeError as exc:
        return QuadraticFitResult(
            False,
            f"lstsq_failed:{str(exc)[:200]}",
            count,
            minimum,
            maximum,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            (),
        )
    predicted = design @ coefficients
    residual = predicted - y
    squared_error = float(residual.square().sum().item())
    centered = y - y.mean()
    total_variation = float(centered.square().sum().item())
    tolerance = 128.0 * torch.finfo(torch.float64).eps * max(
        1.0, float(y.abs().max().item()) ** 2 * count
    )
    if total_variation <= tolerance:
        # R^2 is undefined when the observed path is constant, even if the
        # fitted residual is also exactly zero.
        r_squared = None
        r_squared_defined = False
    else:
        r_squared = float(1.0 - squared_error / total_variation)
        r_squared_defined = True
    intercept = float(coefficients[0].item())
    psi_prime = float(coefficients[1].item())
    curvature = float(coefficients[2].item())
    return QuadraticFitResult(
        valid=True,
        reason=None,
        num_points=count,
        displacement_min=minimum,
        displacement_max=maximum,
        intercept=intercept,
        psi_prime_zero=psi_prime,
        directional_derivative=-psi_prime,
        directional_curvature=curvature,
        r_squared=r_squared,
        r_squared_defined=r_squared_defined,
        max_abs_residual=float(residual.abs().max().item()),
        predicted_losses=tuple(float(value) for value in predicted.tolist()),
    )


def eta_quad_from_geometry(
    directional_derivative: Real,
    mean_clipped_scale: Real,
    directional_curvature: Real,
    q_fixed: Real,
    *,
    tolerance: Real = 1e-12,
) -> QuadraticEtaPrediction:
    """Return ``eta*=d*mu/(h*Q_fixed)`` for the standard LR parameterization.

    A positive local curvature, stable positive second moment, and
    descent-compatible sign ``d*mu>0`` are required.  Invalid cases remain
    explicit because taking absolute values would change the scientific claim.
    """

    values = []
    for name, value in (
        ("directional_derivative", directional_derivative),
        ("mean_clipped_scale", mean_clipped_scale),
        ("directional_curvature", directional_curvature),
        ("q_fixed", q_fixed),
        ("tolerance", tolerance),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        resolved = float(value)
        if not math.isfinite(resolved):
            raise ValueError(f"{name} must be finite")
        values.append(resolved)
    derivative, mean_scale, curvature, second_moment, tol = values
    if tol < 0.0:
        raise ValueError("tolerance must be non-negative")
    numerator = derivative * mean_scale
    denominator = curvature * second_moment
    if curvature <= tol:
        return QuadraticEtaPrediction(
            False, None, "non_positive_or_unstable_directional_curvature", numerator, denominator
        )
    if second_moment <= tol:
        return QuadraticEtaPrediction(
            False, None, "non_positive_or_unstable_Q_fixed", numerator, denominator
        )
    if numerator <= tol:
        return QuadraticEtaPrediction(
            False, None, "directional_sign_is_not_descent_compatible", numerator, denominator
        )
    eta = numerator / denominator
    if not math.isfinite(eta) or eta <= 0.0:
        return QuadraticEtaPrediction(
            False, None, "predicted_learning_rate_is_not_finite_positive", numerator, denominator
        )
    return QuadraticEtaPrediction(True, float(eta), None, numerator, denominator)


__all__ = [
    "CONDITIONAL_EXPECTATION_SCOPE",
    "DirectionalFiniteDifferenceResult",
    "DirectionalGeometryContext",
    "DirectionalLossCallback",
    "DirectionWeightedErrorCallback",
    "JOINT_SURFACE_STEP_MODES",
    "JointLossSurfaceResult",
    "JointSurfaceLossCallback",
    "LossSurfaceBranchContext",
    "NATIVE_OPTIMIZER_STEP",
    "PRIMARY_REFERENCE_EXPECTED_BATCH",
    "PRIMARY_REFERENCE_MODES",
    "PRIMARY_REFERENCE_REALIZED_MEZO",
    "PLAIN_DIRECTIONAL_STEP",
    "PRIVACY_CLASSIFICATION",
    "QuadraticEtaPrediction",
    "QuadraticFitResult",
    "SelectedPairLossResult",
    "ShadowLossExperimentResult",
    "directional_finite_differences",
    "eta_quad_from_geometry",
    "fit_directional_quadratic",
    "run_c_eta_loss_surface",
    "run_selected_c_eta_pairs",
    "run_shadow_loss_experiment",
]
