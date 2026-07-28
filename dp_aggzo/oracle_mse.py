"""Non-private oracle utilities for studying DP-AggZO clipping MSE.

The coefficient matrix passed to this module has shape ``[K, B]``: columns
are per-example vectors over the ``K`` zeroth-order directions.  It must
already contain DP-AggZO's ``1 / K`` scaling.  For expected batch size
``B_0``, threshold ``C``, and noise multiplier ``sigma``, the release is

``u_tilde(C) = sum_i clip_C(a_i) / B_0 + N(0, (sigma C / B_0)^2 I_K)``.

All computations here deliberately use the *unreleased* signed coefficient
vectors.  They are therefore analysis-only/non-private diagnostics and must
never be exposed as part of a claimed differentially private training run.
The routines detach inputs and perform their numerical work in float64.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Optional, Sequence, Tuple, Union

import torch


COMPARISON_MULTIPLIERS: Tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0)
"""The fixed five-arm comparison around the exact oracle threshold."""


@dataclass(frozen=True)
class ComparisonArm:
    """One counterfactual clipping-threshold arm around ``C_MSE``.

    ``source`` is either ``c_mse_multiplier`` or ``absolute_threshold``.
    ``configured_value`` is respectively the configured multiplier or the
    configured absolute threshold.  ``threshold_ratio`` is always the actual
    numerical ratio to ``C_MSE`` and therefore varies by step for absolute
    anchors.  Exactly one multiplier arm must equal one and is marked
    ``is_c_mse``.
    """

    label: str
    source: str
    configured_value: float
    threshold: float
    threshold_ratio: float
    is_c_mse: bool


@dataclass(frozen=True)
class MSEBreakdown:
    """Conditional coefficient-space MSE at one clipping threshold.

    ``clipping_bias_squared`` is the squared distance between the clipped
    aggregate and ``reference_aggregate``. ``noise_variance`` is the expected
    squared L2 norm of the K-dimensional Gaussian noise, not its per-coordinate
    variance. Consequently, ``total_mse`` is their sum.
    """

    threshold: float
    clipping_bias_squared: float
    noise_variance: float
    total_mse: float
    noise_std: float
    clipped_aggregate: torch.Tensor
    reference_aggregate: torch.Tensor
    clipping_bias: torch.Tensor


@dataclass(frozen=True)
class MSEOracleResult:
    """Exact minimum of the piecewise-quadratic MSE on ``[c_min, c_max]``."""

    threshold: float
    breakdown: MSEBreakdown
    c_min: float
    c_max: float
    interval_count: int


@dataclass(frozen=True)
class RealizedBatchOracleStep:
    """Side-effect-free oracle result for one scalar DP-ZO optimizer step.

    Both optima target ordinary non-private MeZO's realized-batch aggregate
    while retaining the actual mechanism normalization/noise convention.  The
    global optimum searches the natural nonnegative range ``[0, max|Delta|]``;
    the constrained optimum searches the caller's mechanism-compatible range.
    This object contains exact private batch information and is NON-PRIVATE.
    """

    realized_batch_size: int
    expected_batch_size: float
    noise_multiplier: float
    realized_reference: torch.Tensor
    global_optimum: MSEOracleResult
    constrained_optimum: MSEOracleResult


@dataclass(frozen=True)
class CommonRandomReleases:
    """Paired releases for several thresholds using common random numbers.

    Array shapes are ``[T, K]`` for ``clipped_aggregates``, ``[R, K]`` for
    ``standard_noises``, ``[T, R, K]`` for ``updates``, and ``[T, R]`` for
    ``squared_errors_to_reference``.
    """

    thresholds: Tuple[float, ...]
    breakdowns: Tuple[MSEBreakdown, ...]
    standard_noises: torch.Tensor
    clipped_aggregates: torch.Tensor
    noise_stds: torch.Tensor
    updates: torch.Tensor
    squared_errors_to_reference: torch.Tensor
    reference_aggregate: torch.Tensor


def _finite_real(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _coefficient_matrix(coefficients: torch.Tensor) -> torch.Tensor:
    if not isinstance(coefficients, torch.Tensor):
        raise TypeError("coefficients must be a torch.Tensor")
    if coefficients.ndim != 2:
        raise ValueError("coefficients must have shape [num_directions, batch]")
    if coefficients.shape[0] <= 0:
        raise ValueError("coefficients must contain at least one direction")
    if not coefficients.is_floating_point():
        raise TypeError("coefficients must use a floating dtype")
    if not bool(torch.isfinite(coefficients).all().item()):
        raise ValueError("coefficients must contain only finite values")
    return coefficients.detach().to(dtype=torch.float64)


def _expected_batch_size(value: Real) -> float:
    result = _finite_real("expected_batch_size", value)
    if result <= 0.0:
        raise ValueError("expected_batch_size must be positive")
    return result


def _noise_multiplier(value: Real) -> float:
    result = _finite_real("noise_multiplier", value)
    if result < 0.0:
        raise ValueError("noise_multiplier must be non-negative")
    return result


def _threshold(value: Real, *, name: str = "threshold") -> float:
    result = _finite_real(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _reference_vector(
    work: torch.Tensor,
    expected_batch_size: float,
    reference_aggregate: Optional[torch.Tensor],
) -> torch.Tensor:
    if reference_aggregate is None:
        return work.sum(dim=1) / expected_batch_size
    if not isinstance(reference_aggregate, torch.Tensor):
        raise TypeError("reference_aggregate must be a torch.Tensor")
    if reference_aggregate.ndim != 1 or reference_aggregate.shape[0] != work.shape[0]:
        raise ValueError("reference_aggregate must have shape [num_directions]")
    if not reference_aggregate.is_floating_point():
        raise TypeError("reference_aggregate must use a floating dtype")
    if not bool(torch.isfinite(reference_aggregate).all().item()):
        raise ValueError("reference_aggregate must contain only finite values")
    return reference_aggregate.detach().to(device=work.device, dtype=torch.float64)


def coefficient_aggregate(
    coefficients: torch.Tensor,
    denominator: Real,
) -> torch.Tensor:
    """Return ``sum_i a_i / denominator`` in float64.

    Passing the realized batch size ``B`` supplies the non-private MeZO
    reference, while passing expected batch size ``B_0`` supplies the
    mechanism-normalized reference.
    """

    work = _coefficient_matrix(coefficients)
    divisor = _finite_real("denominator", denominator)
    if divisor <= 0.0:
        raise ValueError("denominator must be positive")
    return work.sum(dim=1) / divisor


def clipped_aggregate(
    coefficients: torch.Tensor,
    threshold: Real,
    expected_batch_size: Real,
) -> torch.Tensor:
    """Clip each coefficient column to L2 norm ``threshold`` and aggregate."""

    work = _coefficient_matrix(coefficients)
    clip = _threshold(threshold)
    batch_size = _expected_batch_size(expected_batch_size)
    norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    factors = torch.ones_like(norms)
    nonzero = norms > 0.0
    factors[nonzero] = torch.clamp(clip / norms[nonzero], max=1.0)
    return (work * factors.unsqueeze(0)).sum(dim=1) / batch_size


def mse_breakdown(
    coefficients: torch.Tensor,
    threshold: Real,
    expected_batch_size: Real,
    noise_multiplier: Real,
    reference_aggregate: Optional[torch.Tensor] = None,
) -> MSEBreakdown:
    """Compute exact conditional clipping bias and Gaussian noise variance.

    When ``reference_aggregate`` is omitted, the target is ``sum(a_i) / B_0``.
    A caller can instead pass ``coefficient_aggregate(coefficients, B)`` to
    compare with the realized-batch-normalized non-private MeZO update.
    """

    work = _coefficient_matrix(coefficients)
    clip = _threshold(threshold)
    batch_size = _expected_batch_size(expected_batch_size)
    sigma = _noise_multiplier(noise_multiplier)
    reference = _reference_vector(work, batch_size, reference_aggregate)

    norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    factors = torch.ones_like(norms)
    nonzero = norms > 0.0
    factors[nonzero] = torch.clamp(clip / norms[nonzero], max=1.0)
    aggregate = (work * factors.unsqueeze(0)).sum(dim=1) / batch_size
    bias = aggregate - reference
    bias_squared = float(torch.dot(bias, bias).item())
    noise_std = sigma * clip / batch_size
    noise_variance = work.shape[0] * noise_std * noise_std
    total = bias_squared + noise_variance
    return MSEBreakdown(
        threshold=clip,
        clipping_bias_squared=bias_squared,
        noise_variance=float(noise_variance),
        total_mse=float(total),
        noise_std=float(noise_std),
        clipped_aggregate=aggregate,
        reference_aggregate=reference,
        clipping_bias=bias,
    )


def exact_mse_threshold(
    coefficients: torch.Tensor,
    expected_batch_size: Real,
    noise_multiplier: Real,
    reference_aggregate: Optional[torch.Tensor] = None,
    *,
    c_min: Real = 0.0,
    c_max: Optional[Real] = None,
) -> MSEOracleResult:
    """Minimize conditional coefficient MSE exactly over a threshold range.

    Between consecutive column norms, the clipped aggregate is affine in C,
    so its squared bias plus ``K * (sigma C / B_0)^2`` is quadratic.  This
    function checks each interval's stationary point and its boundaries;
    unlike a grid search, it does not discretize C.
    """

    work = _coefficient_matrix(coefficients)
    batch_size = _expected_batch_size(expected_batch_size)
    sigma = _noise_multiplier(noise_multiplier)
    lower = _threshold(c_min, name="c_min")
    norms = torch.linalg.vector_norm(work, ord=2, dim=0)

    if c_max is None:
        largest_norm = 0.0 if norms.numel() == 0 else float(norms.max().item())
        upper = max(lower, largest_norm)
    else:
        upper = _threshold(c_max, name="c_max")
    if upper < lower:
        raise ValueError("c_max must be greater than or equal to c_min")

    reference = _reference_vector(work, batch_size, reference_aggregate)
    if math.isclose(lower, upper, rel_tol=0.0, abs_tol=0.0):
        breakdown = mse_breakdown(
            work, lower, batch_size, sigma, reference_aggregate=reference
        )
        return MSEOracleResult(lower, breakdown, lower, upper, 0)

    # Sorting lets every interval obtain its unclipped sum and active unit-vector
    # sum from prefix totals in O(K), rather than repeatedly scanning the batch.
    sorted_norms, order = torch.sort(norms)
    sorted_columns = work[:, order].transpose(0, 1)
    unit_columns = torch.zeros_like(sorted_columns)
    nonzero = sorted_norms > 0.0
    if bool(nonzero.any().item()):
        unit_columns[nonzero] = (
            sorted_columns[nonzero] / sorted_norms[nonzero].unsqueeze(1)
        )
    zero_row = torch.zeros(
        (1, work.shape[0]), dtype=torch.float64, device=work.device
    )
    coefficient_prefix = torch.cat(
        (zero_row, torch.cumsum(sorted_columns, dim=0)), dim=0
    )
    unit_prefix = torch.cat((zero_row, torch.cumsum(unit_columns, dim=0)), dim=0)
    total_units = unit_prefix[-1]

    internal = sorted(
        {
            float(value)
            for value in sorted_norms.detach().cpu().tolist()
            if lower < float(value) < upper
        }
    )
    boundaries = [lower] + internal + [upper]
    gaussian_quadratic = work.shape[0] * (sigma / batch_size) ** 2

    best_threshold = lower
    best_value = math.inf

    def consider(candidate: float, q: torch.Tensor, v: torch.Tensor) -> None:
        nonlocal best_threshold, best_value
        bias = q + candidate * v
        value = float(torch.dot(bias, bias).item()) + gaussian_quadratic * candidate**2
        tied = math.isclose(value, best_value, rel_tol=1e-13, abs_tol=1e-15)
        if value < best_value and not tied:
            best_threshold, best_value = candidate, value
        elif tied and candidate < best_threshold:
            best_threshold, best_value = candidate, value

    for low, high in zip(boundaries[:-1], boundaries[1:]):
        midpoint = low + 0.5 * (high - low)
        midpoint_tensor = torch.tensor(
            midpoint, dtype=torch.float64, device=work.device
        )
        prefix_index = int(
            torch.searchsorted(sorted_norms, midpoint_tensor, right=True).item()
        )
        constant = coefficient_prefix[prefix_index] / batch_size
        slope = (total_units - unit_prefix[prefix_index]) / batch_size
        q = constant - reference
        v = slope

        consider(low, q, v)
        consider(high, q, v)
        denominator = float(torch.dot(v, v).item()) + gaussian_quadratic
        if denominator > 0.0:
            stationary = -float(torch.dot(q, v).item()) / denominator
            if low <= stationary <= high:
                consider(stationary, q, v)

    best_threshold = min(upper, max(lower, best_threshold))
    breakdown = mse_breakdown(
        work,
        best_threshold,
        batch_size,
        sigma,
        reference_aggregate=reference,
    )
    return MSEOracleResult(
        threshold=float(best_threshold),
        breakdown=breakdown,
        c_min=lower,
        c_max=upper,
        interval_count=len(boundaries) - 1,
    )


def realized_batch_oracle_step(
    coefficients: torch.Tensor,
    expected_batch_size: Real,
    noise_multiplier: Real,
    *,
    c_min: Real,
    c_max: Optional[Real] = None,
) -> RealizedBatchOracleStep:
    """Return global and constrained exact ``C_MSE`` for one scalar step.

    This function does not mutate ``coefficients``, any random stream, or a
    mechanism.  It is therefore the reusable hand-off point for an every-step
    counterfactual-loss evaluator.  Nevertheless its input and outputs use raw
    private coefficients, so using or saving the result is explicitly
    NON-PRIVATE.

    The reference is ``sum_i Delta_i / B`` for the realized nonempty batch.
    Candidate releases are ``sum_i clip_C(Delta_i)/B_0`` with Gaussian
    variance ``(sigma*C/B_0)^2``.  Only the scalar ``K=1`` setting is accepted
    so coefficient-space MSE differs from same-direction parameter-update MSE
    by a C-independent factor.
    """

    work = _coefficient_matrix(coefficients)
    if work.shape[0] != 1:
        raise ValueError("realized-batch oracle step requires scalar K=1 coefficients")
    realized_batch_size = int(work.shape[1])
    if realized_batch_size <= 0:
        raise ValueError("realized-batch oracle step requires a nonempty batch")
    batch0 = _expected_batch_size(expected_batch_size)
    sigma = _noise_multiplier(noise_multiplier)
    lower = _threshold(c_min, name="c_min")
    upper = None if c_max is None else _threshold(c_max, name="c_max")
    if upper is not None and upper < lower:
        raise ValueError("c_max must be greater than or equal to c_min")

    reference = coefficient_aggregate(work, realized_batch_size)
    global_optimum = exact_mse_threshold(
        work,
        batch0,
        sigma,
        reference_aggregate=reference,
        c_min=0.0,
        c_max=None,
    )
    constrained_optimum = exact_mse_threshold(
        work,
        batch0,
        sigma,
        reference_aggregate=reference,
        c_min=lower,
        c_max=upper,
    )
    return RealizedBatchOracleStep(
        realized_batch_size=realized_batch_size,
        expected_batch_size=batch0,
        noise_multiplier=sigma,
        realized_reference=reference,
        global_optimum=global_optimum,
        constrained_optimum=constrained_optimum,
    )


def _comparison_multipliers(values: Sequence[Real]) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("comparison_multipliers must be a sequence of numbers")
    result = tuple(
        _finite_real("comparison multiplier", value) for value in values
    )
    if not result:
        raise ValueError("comparison_multipliers must not be empty")
    if any(value <= 0.0 for value in result):
        raise ValueError("comparison multipliers must be positive")
    if len(set(result)) != len(result):
        raise ValueError("comparison multipliers must be unique")
    if (
        sum(
            math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
            for value in result
        )
        != 1
    ):
        raise ValueError("comparison multipliers must contain exactly one 1.0 arm")
    return result


def _absolute_comparison_thresholds(values: Sequence[Real]) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("absolute_thresholds must be a sequence of numbers")
    result = tuple(
        _threshold(value, name="absolute comparison threshold") for value in values
    )
    if any(value <= 0.0 for value in result):
        raise ValueError("absolute comparison thresholds must be positive")
    if len(set(result)) != len(result):
        raise ValueError("absolute comparison thresholds must be unique")
    return result


def comparison_arms(
    c_star: Real,
    comparison_multipliers: Sequence[Real] = COMPARISON_MULTIPLIERS,
    absolute_thresholds: Sequence[Real] = (),
) -> Tuple[ComparisonArm, ...]:
    """Build configurable relative arms plus optional absolute-C anchors.

    Relative arms retain their configured order, followed by absolute anchors.
    Arms deliberately are not clamped to the oracle search interval: callers
    retain out-of-domain arms as explicitly censored diagnostics.  An exact
    duplicate between a relative and absolute arm is retained and labelled so
    the preregistered absolute training threshold is never silently removed.
    """

    oracle = _threshold(c_star, name="c_star")
    multipliers = _comparison_multipliers(comparison_multipliers)
    absolutes = _absolute_comparison_thresholds(absolute_thresholds)
    if oracle == 0.0 and absolutes:
        raise ValueError("absolute comparison anchors require positive c_star")
    arms = [
        ComparisonArm(
            label=f"ratio:{multiplier:.17g}",
            source="c_mse_multiplier",
            configured_value=multiplier,
            threshold=multiplier * oracle,
            threshold_ratio=multiplier,
            is_c_mse=math.isclose(
                multiplier, 1.0, rel_tol=0.0, abs_tol=1e-12
            ),
        )
        for multiplier in multipliers
    ]
    arms.extend(
        ComparisonArm(
            label=f"absolute:{threshold:.17g}",
            source="absolute_threshold",
            configured_value=threshold,
            threshold=threshold,
            threshold_ratio=threshold / oracle,
            is_c_mse=False,
        )
        for threshold in absolutes
    )
    return tuple(arms)


def comparison_thresholds(
    c_star: Real,
    comparison_multipliers: Sequence[Real] = COMPARISON_MULTIPLIERS,
    absolute_thresholds: Sequence[Real] = (),
) -> Tuple[float, ...]:
    """Return configurable thresholds around ``c_star``.

    With omitted optional arguments this is exactly the historical
    ``(0.25, 0.5, 1, 1.5, 2) * c_star`` five-arm design.
    """

    return tuple(
        arm.threshold
        for arm in comparison_arms(
            c_star,
            comparison_multipliers=comparison_multipliers,
            absolute_thresholds=absolute_thresholds,
        )
    )


def antithetic_standard_noises(
    num_directions: int,
    num_pairs: int,
    seed: int,
    *,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Draw ``num_pairs`` standard normals and append their exact negatives.

    A new local generator is created for every call. Global CPU/CUDA RNG states
    are therefore untouched. The result has shape ``[2 * num_pairs, K]`` and
    dtype float64.
    """

    directions = _positive_int("num_directions", num_directions)
    pairs = _positive_int("num_pairs", num_pairs)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0 or seed > 2**63 - 1:
        raise ValueError("seed must lie in [0, 2**63 - 1]")
    resolved_device = torch.device("cpu" if device is None else device)
    generator = torch.Generator(device=resolved_device)
    generator.manual_seed(seed)
    base = torch.randn(
        (pairs, directions),
        generator=generator,
        dtype=torch.float64,
        device=resolved_device,
    )
    return torch.cat((base, -base), dim=0)


def released_updates(
    coefficients: torch.Tensor,
    thresholds: Sequence[Real],
    expected_batch_size: Real,
    noise_multiplier: Real,
    standard_noises: torch.Tensor,
    reference_aggregate: Optional[torch.Tensor] = None,
) -> CommonRandomReleases:
    """Construct threshold arms using the same supplied standard-normal draws.

    Generate ``standard_noises`` with :func:`antithetic_standard_noises` to get
    a paired, reproducible experiment without advancing a global RNG stream.
    Each threshold still has the correct marginal scale ``sigma C / B_0``.
    """

    work = _coefficient_matrix(coefficients)
    batch_size = _expected_batch_size(expected_batch_size)
    sigma = _noise_multiplier(noise_multiplier)
    if isinstance(thresholds, torch.Tensor):
        if thresholds.ndim != 1:
            raise ValueError("thresholds must be one-dimensional")
        threshold_values = tuple(float(value) for value in thresholds.tolist())
    else:
        threshold_values = tuple(
            _threshold(value, name="threshold") for value in thresholds
        )
    if not threshold_values:
        raise ValueError("thresholds must not be empty")
    # Tensor inputs took a short conversion path above; validate them uniformly.
    threshold_values = tuple(
        _threshold(value, name="threshold") for value in threshold_values
    )

    if not isinstance(standard_noises, torch.Tensor):
        raise TypeError("standard_noises must be a torch.Tensor")
    if standard_noises.ndim != 2 or standard_noises.shape[1] != work.shape[0]:
        raise ValueError("standard_noises must have shape [draws, num_directions]")
    if standard_noises.shape[0] <= 0:
        raise ValueError("standard_noises must contain at least one draw")
    if not standard_noises.is_floating_point():
        raise TypeError("standard_noises must use a floating dtype")
    if not bool(torch.isfinite(standard_noises).all().item()):
        raise ValueError("standard_noises must contain only finite values")
    noises = standard_noises.detach().to(device=work.device, dtype=torch.float64)
    reference = _reference_vector(work, batch_size, reference_aggregate)

    breakdowns = tuple(
        mse_breakdown(
            work,
            threshold,
            batch_size,
            sigma,
            reference_aggregate=reference,
        )
        for threshold in threshold_values
    )
    aggregates = torch.stack(
        tuple(breakdown.clipped_aggregate for breakdown in breakdowns), dim=0
    )
    noise_stds = torch.tensor(
        tuple(breakdown.noise_std for breakdown in breakdowns),
        dtype=torch.float64,
        device=work.device,
    )
    updates = aggregates[:, None, :] + noise_stds[:, None, None] * noises[None, :, :]
    errors = updates - reference[None, None, :]
    squared_errors = torch.sum(errors.square(), dim=2)
    return CommonRandomReleases(
        thresholds=threshold_values,
        breakdowns=breakdowns,
        standard_noises=noises,
        clipped_aggregates=aggregates,
        noise_stds=noise_stds,
        updates=updates,
        squared_errors_to_reference=squared_errors,
        reference_aggregate=reference,
    )


__all__ = [
    "COMPARISON_MULTIPLIERS",
    "ComparisonArm",
    "CommonRandomReleases",
    "MSEBreakdown",
    "MSEOracleResult",
    "antithetic_standard_noises",
    "clipped_aggregate",
    "coefficient_aggregate",
    "comparison_arms",
    "comparison_thresholds",
    "exact_mse_threshold",
    "mse_breakdown",
    "released_updates",
]
