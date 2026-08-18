"""Pure mathematics for the scalar Signed-SlaClip feasibility oracle.

This module deliberately has no trainer, optimizer, logger, or privacy-accountant
dependency.  It separates three different statistical objects that must not be
silently interchanged:

``raw_exact_empirical_B``
    Exact oracle moments of the realised batch, with empirical denominator
    ``B``.  The actual mechanism mean ``A = sum_i clip_c(Delta_i) / B0`` is
    retained separately when the public normalizer ``B0`` differs from ``B``.

``noiseless_bin_empirical_B``
    A finite-K Signed-SlaClip sketch aggregated with denominator ``B``.  This
    isolates bin discretisation from sampling and Gaussian-release noise.

``mechanism_faithful_B0_population_estimator``
    The unprojected affine reconstruction from a joint ``1 + 2K`` release with
    public denominator ``B0``.  In Poisson mode ``B0 = N q`` and the release is
    an unbiased population-moment estimator.  Conditional fixed-batch mode is
    also available for frozen-state Gaussian experiments.

``conditional_fixed_batch_B0_joint_release``
    The fixed-realised-batch version of the same joint release.  It uses
    conditional mass ``B/B0`` and isolates Gaussian noise; it must not be
    described as an unconditional population estimator.

The repository uses the *standard* DP parameterisation: coordinate noise has
standard deviation ``sigma * c / B0`` and the learning-rate factor is
``mean / Q``.  No extra factor of ``c`` is applied here.

Analytic covariance statements in this module apply only to the raw affine
reconstruction.  No PAVA/isotonic projection is performed or claimed unbiased.
All routines are NON-PRIVATE oracle diagnostics: they may consume raw scales,
but they never call or import a privacy accountant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Dict, Literal, Optional, Tuple, Union

import torch

from .signed_slaclip import (
    build_signed_slack_vectors,
    extended_vector_norms,
    reconstruct_signed_cdf,
)


RAW_EXACT_EMPIRICAL_B = "raw_exact_empirical_B"
NOISELESS_BIN_EMPIRICAL_B = "noiseless_bin_empirical_B"
MECHANISM_FAITHFUL_B0_POPULATION_ESTIMATOR = (
    "mechanism_faithful_B0_population_estimator"
)
CONDITIONAL_FIXED_BATCH_B0_JOINT_RELEASE = (
    "conditional_fixed_batch_B0_joint_release"
)

SamplingMode = Literal["fixed_realized_batch", "poisson_population"]
OptimumMode = Literal["max", "min"]
ReleaseMomentSemantics = Literal["fixed_release_b0", "poisson_population"]


def _finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_float(name: str, value: float) -> float:
    result = _finite_float(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_float(name: str, value: float) -> float:
    result = _finite_float(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _floating_vector(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 1 or value.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating dtype")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    return value


def _scales(scales: torch.Tensor) -> torch.Tensor:
    result = _floating_vector("scales", scales)
    # Match the existing Signed-SlaClip encoder's work precision exactly.
    dtype = torch.float64 if result.dtype == torch.float64 else torch.float32
    return result.detach().to(dtype=dtype)


def _candidates(candidates: torch.Tensor, *, like: torch.Tensor) -> torch.Tensor:
    result = _floating_vector("candidates", candidates).detach().to(
        device=like.device, dtype=like.dtype
    )
    if bool((result <= 0).any().item()):
        raise ValueError("candidate thresholds must be strictly positive")
    return result


def _safe_ratio(
    numerator: torch.Tensor, denominator: torch.Tensor, tolerance: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    valid = torch.isfinite(numerator) & torch.isfinite(denominator) & (
        denominator > tolerance
    )
    result = torch.full_like(torch.broadcast_tensors(numerator, denominator)[0], float("nan"))
    num, den = torch.broadcast_tensors(numerator, denominator)
    result = torch.where(valid, num / den, result)
    return result, valid


def noise_variance_standard(
    candidates: torch.Tensor,
    *,
    noise_multiplier: float,
    expected_batch_size: float,
) -> torch.Tensor:
    """Return ``(sigma * c / B0)^2`` in the repository's standard units."""

    sigma = _nonnegative_float("noise_multiplier", noise_multiplier)
    batch0 = _positive_float("expected_batch_size", expected_batch_size)
    if not isinstance(candidates, torch.Tensor) or not candidates.is_floating_point():
        raise TypeError("candidates must be a floating tensor")
    if not bool(torch.isfinite(candidates).all().item()) or bool(
        (candidates < 0).any().item()
    ):
        raise ValueError("candidates must be finite and non-negative")
    return (candidates * (sigma / batch0)).square()


@dataclass(frozen=True)
class MomentObjectiveCurves:
    """Fixed-batch and fixed-B i.i.d. objectives in actual update units.

    The final tensor dimension indexes candidate thresholds.  ``clipped_mean``
    and ``clipped_second_moment`` use empirical/population units.  Multiplying
    by ``batch_size / expected_batch_size`` gives the actual expected aggregate
    ``A`` used by a sum divided by ``B0``.
    """

    candidates: torch.Tensor
    batch_size: int
    expected_batch_size: float
    clipped_mean: torch.Tensor
    clipped_second_moment: torch.Tensor
    aggregate_mean_b0: torch.Tensor
    aggregate_mean_square: torch.Tensor
    noise_variance: torch.Tensor
    q_fixed: torch.Tensor
    rho_fixed: torch.Tensor
    lr_factor_fixed_standard: torch.Tensor
    q_iid_fixed_b_proxy: torch.Tensor
    rho_iid_fixed_b_proxy: torch.Tensor
    lr_factor_iid_standard: torch.Tensor
    valid_fixed: torch.Tensor
    valid_iid: torch.Tensor


def objectives_from_moments(
    clipped_mean: torch.Tensor,
    clipped_second_moment: torch.Tensor,
    candidates: torch.Tensor,
    *,
    batch_size: int,
    expected_batch_size: float,
    noise_multiplier: float,
    mean_square: Optional[torch.Tensor] = None,
    tolerance: float = 1e-15,
) -> MomentObjectiveCurves:
    """Build exact or estimated objectives from signed clipped moments.

    ``mean_square`` defaults to ``clipped_mean.square()``.  Supplying it allows
    raw, Gaussian-debiased, or confidence-lower squared-mean estimates to be
    compared without silently replacing one by another.

    The fixed-B i.i.d. proxy is

    ``(B/B0)^2[(1-1/B) mu^2 + nu/B] + (sigma*c/B0)^2``.

    It is not claimed exact for Poisson sampling.  The standard LR factor is
    ``A/Q``; there is intentionally no additional multiplier ``c``.
    """

    batch = _positive_int("batch_size", batch_size)
    batch0 = _positive_float("expected_batch_size", expected_batch_size)
    sigma = _nonnegative_float("noise_multiplier", noise_multiplier)
    tol = _nonnegative_float("tolerance", tolerance)
    if not isinstance(clipped_mean, torch.Tensor) or not clipped_mean.is_floating_point():
        raise TypeError("clipped_mean must be a floating tensor")
    if not isinstance(clipped_second_moment, torch.Tensor) or not clipped_second_moment.is_floating_point():
        raise TypeError("clipped_second_moment must be a floating tensor")
    if clipped_mean.shape != clipped_second_moment.shape:
        raise ValueError("clipped moment tensors must have identical shapes")
    if clipped_mean.ndim == 0:
        raise ValueError("clipped moments must have a candidate dimension")
    candidate = _candidates(candidates, like=clipped_mean)
    if clipped_mean.shape[-1] != candidate.numel():
        raise ValueError("the final clipped-moment dimension must match candidates")
    if not bool(torch.isfinite(clipped_mean).all().item()) or not bool(
        torch.isfinite(clipped_second_moment).all().item()
    ):
        raise ValueError("clipped moments must be finite")

    if mean_square is None:
        square = clipped_mean.square()
    else:
        if not isinstance(mean_square, torch.Tensor) or not mean_square.is_floating_point():
            raise TypeError("mean_square must be a floating tensor")
        square = mean_square.to(device=clipped_mean.device, dtype=clipped_mean.dtype)
        if square.shape != clipped_mean.shape:
            raise ValueError("mean_square must match clipped_mean shape")
        if not bool(torch.isfinite(square).all().item()) or bool(
            (square < 0).any().item()
        ):
            raise ValueError("mean_square must be finite and non-negative")

    scale = float(batch) / batch0
    aggregate_mean = scale * clipped_mean
    aggregate_square = (scale * scale) * square
    noise = noise_variance_standard(
        candidate, noise_multiplier=sigma, expected_batch_size=batch0
    )
    # Broadcast candidate-only noise across optional leading replicate axes.
    q_fixed = aggregate_square + noise
    rho_fixed, valid_fixed = _safe_ratio(aggregate_square, q_fixed, tol)
    lr_fixed, valid_lr_fixed = _safe_ratio(aggregate_mean, q_fixed, tol)
    valid_fixed = valid_fixed & valid_lr_fixed

    iid_noiseless_second = (scale * scale) * (
        (1.0 - 1.0 / batch) * square + clipped_second_moment / batch
    )
    q_iid = iid_noiseless_second + noise
    rho_iid, valid_iid = _safe_ratio(aggregate_square, q_iid, tol)
    lr_iid, valid_lr_iid = _safe_ratio(aggregate_mean, q_iid, tol)
    valid_iid = valid_iid & valid_lr_iid
    return MomentObjectiveCurves(
        candidates=candidate,
        batch_size=batch,
        expected_batch_size=batch0,
        clipped_mean=clipped_mean,
        clipped_second_moment=clipped_second_moment,
        aggregate_mean_b0=aggregate_mean,
        aggregate_mean_square=aggregate_square,
        noise_variance=noise,
        q_fixed=q_fixed,
        rho_fixed=rho_fixed,
        lr_factor_fixed_standard=lr_fixed,
        q_iid_fixed_b_proxy=q_iid,
        rho_iid_fixed_b_proxy=rho_iid,
        lr_factor_iid_standard=lr_iid,
        valid_fixed=valid_fixed,
        valid_iid=valid_iid,
    )


@dataclass(frozen=True)
class RawExactEmpiricalB:
    """Exact raw-scale oracle curves for one realised batch."""

    reconstruction_level: str
    scales_batch_size: int
    candidates: torch.Tensor
    clipped_mean_empirical_b: torch.Tensor
    clipped_second_moment_empirical_b: torch.Tensor
    clipped_sum: torch.Tensor
    objectives: MomentObjectiveCurves


def raw_exact_empirical_b(
    scales: torch.Tensor,
    candidates: torch.Tensor,
    *,
    expected_batch_size: float,
    noise_multiplier: float,
    tolerance: float = 1e-15,
) -> RawExactEmpiricalB:
    """Compute exact clipped ``mu``, ``nu``, ``A=sum/B0``, Q, rho and LR."""

    work = _scales(scales)
    candidate = _candidates(candidates, like=work)
    clipped = work.sign().view(1, -1) * torch.minimum(
        work.abs().view(1, -1), candidate.view(-1, 1)
    )
    clipped_sum = clipped.sum(dim=1)
    mu = clipped.mean(dim=1)
    nu = clipped.square().mean(dim=1)
    objectives = objectives_from_moments(
        mu,
        nu,
        candidate,
        batch_size=int(work.numel()),
        expected_batch_size=expected_batch_size,
        noise_multiplier=noise_multiplier,
        tolerance=tolerance,
    )
    return RawExactEmpiricalB(
        reconstruction_level=RAW_EXACT_EMPIRICAL_B,
        scales_batch_size=int(work.numel()),
        candidates=candidate,
        clipped_mean_empirical_b=mu,
        clipped_second_moment_empirical_b=nu,
        clipped_sum=clipped_sum,
        objectives=objectives,
    )


@dataclass(frozen=True)
class FixedB0ReleaseObjectives:
    """Objectives when reconstructed moments already use denominator ``B0``.

    ``aggregate_mean_b0`` is already ``A = sum_i Y_i / B0``.  It must *not* be
    multiplied by ``B/B0`` again.  ``second_moment_sum_over_b0`` is retained for
    diagnostics but is not needed by the frozen-batch Gaussian-only ``Q_fixed``.
    """

    moment_semantics: str
    candidates: torch.Tensor
    expected_batch_size: float
    aggregate_mean_b0: torch.Tensor
    second_moment_sum_over_b0: torch.Tensor
    aggregate_mean_square: torch.Tensor
    noise_variance: torch.Tensor
    q_fixed: torch.Tensor
    rho_fixed: torch.Tensor
    lr_factor_fixed_standard: torch.Tensor
    valid_fixed: torch.Tensor


def objectives_from_fixed_b0_release_moments(
    aggregate_mean_b0: torch.Tensor,
    second_moment_sum_over_b0: torch.Tensor,
    candidates: torch.Tensor,
    *,
    expected_batch_size: float,
    noise_multiplier: float,
    mean_square: Optional[torch.Tensor] = None,
    tolerance: float = 1e-15,
) -> FixedB0ReleaseObjectives:
    """Build frozen-batch ``Q_fixed`` from moments already normalised by B0."""

    batch0 = _positive_float("expected_batch_size", expected_batch_size)
    sigma = _nonnegative_float("noise_multiplier", noise_multiplier)
    tol = _nonnegative_float("tolerance", tolerance)
    if not isinstance(aggregate_mean_b0, torch.Tensor) or not aggregate_mean_b0.is_floating_point():
        raise TypeError("aggregate_mean_b0 must be a floating tensor")
    if not isinstance(second_moment_sum_over_b0, torch.Tensor) or not second_moment_sum_over_b0.is_floating_point():
        raise TypeError("second_moment_sum_over_b0 must be a floating tensor")
    if aggregate_mean_b0.shape != second_moment_sum_over_b0.shape:
        raise ValueError("B0-normalized moment tensors must have identical shapes")
    if aggregate_mean_b0.ndim == 0:
        raise ValueError("B0-normalized moments must have a candidate dimension")
    candidate = _candidates(candidates, like=aggregate_mean_b0)
    if aggregate_mean_b0.shape[-1] != candidate.numel():
        raise ValueError("the final moment dimension must match candidates")
    second = second_moment_sum_over_b0.to(aggregate_mean_b0)
    if not bool(torch.isfinite(aggregate_mean_b0).all().item()) or not bool(
        torch.isfinite(second).all().item()
    ):
        raise ValueError("B0-normalized moments must be finite")
    if mean_square is None:
        square = aggregate_mean_b0.square()
    else:
        if not isinstance(mean_square, torch.Tensor) or not mean_square.is_floating_point():
            raise TypeError("mean_square must be a floating tensor")
        square = mean_square.to(aggregate_mean_b0)
        if square.shape != aggregate_mean_b0.shape:
            raise ValueError("mean_square must match aggregate_mean_b0")
        if not bool(torch.isfinite(square).all().item()) or bool(
            (square < 0).any().item()
        ):
            raise ValueError("mean_square must be finite and non-negative")
    noise = noise_variance_standard(
        candidate, noise_multiplier=sigma, expected_batch_size=batch0
    )
    q_fixed = square + noise
    rho, valid_rho = _safe_ratio(square, q_fixed, tol)
    lr, valid_lr = _safe_ratio(aggregate_mean_b0, q_fixed, tol)
    return FixedB0ReleaseObjectives(
        moment_semantics="fixed_release_sum_over_B0",
        candidates=candidate,
        expected_batch_size=batch0,
        aggregate_mean_b0=aggregate_mean_b0,
        second_moment_sum_over_b0=second,
        aggregate_mean_square=square,
        noise_variance=noise,
        q_fixed=q_fixed,
        rho_fixed=rho,
        lr_factor_fixed_standard=lr,
        valid_fixed=valid_rho & valid_lr,
    )


@dataclass(frozen=True)
class PopulationMomentObjectives:
    """Fixed-B proxy and optional exact Poisson objective from population moments."""

    moment_semantics: str
    candidates: torch.Tensor
    population_mean: torch.Tensor
    population_second_moment: torch.Tensor
    fixed_b_proxy: MomentObjectiveCurves
    poisson_sampling_probability: Optional[float]
    q_poisson_exact: Optional[torch.Tensor]
    rho_poisson_exact: Optional[torch.Tensor]
    lr_factor_poisson_standard: Optional[torch.Tensor]
    valid_poisson: Optional[torch.Tensor]


def objectives_from_population_moments(
    population_mean: torch.Tensor,
    population_second_moment: torch.Tensor,
    candidates: torch.Tensor,
    *,
    fixed_batch_size: int,
    expected_batch_size: float,
    noise_multiplier: float,
    sampling_probability: Optional[float] = None,
    mean_square: Optional[torch.Tensor] = None,
    tolerance: float = 1e-15,
) -> PopulationMomentObjectives:
    """Build population objectives without applying an accidental B/B0 twice.

    The fixed-B proxy uses the explicit future batch size supplied by the
    caller.  When ``sampling_probability=q`` is supplied, the exact Poisson
    second moment for ``B0=Nq`` is additionally

    ``mu^2 + (1-q) * nu / B0 + (sigma*c/B0)^2``.

    The Poisson formula includes sampling and Gaussian randomness but assumes
    the supplied tensors are population moments rather than one realised-batch
    empirical sketch.
    """

    batch = _positive_int("fixed_batch_size", fixed_batch_size)
    batch0 = _positive_float("expected_batch_size", expected_batch_size)
    sigma = _nonnegative_float("noise_multiplier", noise_multiplier)
    tol = _nonnegative_float("tolerance", tolerance)
    proxy = objectives_from_moments(
        population_mean,
        population_second_moment,
        candidates,
        batch_size=batch,
        expected_batch_size=batch0,
        noise_multiplier=sigma,
        mean_square=mean_square,
        tolerance=tol,
    )
    square = (
        population_mean.square()
        if mean_square is None
        else mean_square.to(population_mean)
    )
    probability: Optional[float]
    q_poisson: Optional[torch.Tensor]
    rho_poisson: Optional[torch.Tensor]
    lr_poisson: Optional[torch.Tensor]
    valid_poisson: Optional[torch.Tensor]
    if sampling_probability is None:
        probability = None
        q_poisson = None
        rho_poisson = None
        lr_poisson = None
        valid_poisson = None
    else:
        probability = _finite_float("sampling_probability", sampling_probability)
        if not 0.0 < probability <= 1.0:
            raise ValueError("sampling_probability must lie in (0, 1]")
        q_poisson = (
            square
            + (1.0 - probability) * population_second_moment / batch0
            + proxy.noise_variance
        )
        rho_poisson, valid_rho = _safe_ratio(square, q_poisson, tol)
        lr_poisson, valid_lr = _safe_ratio(population_mean, q_poisson, tol)
        valid_poisson = valid_rho & valid_lr
    return PopulationMomentObjectives(
        moment_semantics="poisson_population_mu_nu",
        candidates=proxy.candidates,
        population_mean=population_mean,
        population_second_moment=population_second_moment,
        fixed_b_proxy=proxy,
        poisson_sampling_probability=probability,
        q_poisson_exact=q_poisson,
        rho_poisson_exact=rho_poisson,
        lr_factor_poisson_standard=lr_poisson,
        valid_poisson=valid_poisson,
    )


def objectives_from_b0_release_moments(
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    candidates: torch.Tensor,
    *,
    semantics: ReleaseMomentSemantics,
    expected_batch_size: float,
    noise_multiplier: float,
    fixed_batch_size: Optional[int] = None,
    sampling_probability: Optional[float] = None,
    mean_square: Optional[torch.Tensor] = None,
    tolerance: float = 1e-15,
) -> Union[FixedB0ReleaseObjectives, PopulationMomentObjectives]:
    """Explicit semantic dispatch for moments reconstructed from a B0 release.

    Use ``fixed_release_b0`` when the release conditions on a realised batch and
    the reconstructed moments are ``A=sum/B0`` and ``sum(Y^2)/B0``.  Use
    ``poisson_population`` only when the raw affine release is interpreted as a
    population ``mu,nu`` estimator under ``B0=Nq``.
    """

    if semantics == "fixed_release_b0":
        if fixed_batch_size is not None or sampling_probability is not None:
            raise ValueError(
                "fixed_batch_size/sampling_probability are population-mode arguments"
            )
        return objectives_from_fixed_b0_release_moments(
            first_moment,
            second_moment,
            candidates,
            expected_batch_size=expected_batch_size,
            noise_multiplier=noise_multiplier,
            mean_square=mean_square,
            tolerance=tolerance,
        )
    if semantics == "poisson_population":
        if fixed_batch_size is None:
            raise ValueError("poisson_population requires fixed_batch_size for its proxy")
        return objectives_from_population_moments(
            first_moment,
            second_moment,
            candidates,
            fixed_batch_size=fixed_batch_size,
            expected_batch_size=expected_batch_size,
            noise_multiplier=noise_multiplier,
            sampling_probability=sampling_probability,
            mean_square=mean_square,
            tolerance=tolerance,
        )
    raise ValueError("semantics must be 'fixed_release_b0' or 'poisson_population'")


def _aligned_bin_counts(
    candidates: torch.Tensor, observation_threshold: float, num_bins: int
) -> torch.Tensor:
    clip = _positive_float("observation_threshold", observation_threshold)
    bins = _positive_int("num_bins", num_bins)
    width = candidates.new_tensor(clip / bins)
    counts_float = candidates / width
    counts = torch.round(counts_float).to(torch.long)
    eps = torch.finfo(candidates.dtype).eps
    tolerance = 128.0 * eps * torch.maximum(
        torch.ones_like(counts_float), counts_float.abs()
    )
    if bool((torch.abs(counts_float - counts.to(candidates.dtype)) > tolerance).any().item()):
        raise ValueError("candidates must be aligned with positive Signed-SlaClip bin boundaries")
    if bool((counts < 1).any().item()) or bool((counts > bins).any().item()):
        raise ValueError("aligned candidates must satisfy 0 < c <= observation_threshold")
    return counts


@dataclass(frozen=True)
class RawLinearMomentOperator:
    """Affine unprojected Signed-SlaClip moment reconstruction.

    ``release_covariance`` is the analytic marginal covariance of the raw joint
    release.  All propagated covariance fields are therefore valid only for
    this affine, unprojected operator; they make no claim about PAVA outputs.
    """

    observation_threshold: float
    num_bins: int
    candidates: torch.Tensor
    candidate_bin_counts: torch.Tensor
    total_mass_assumption: float
    bin_lower: torch.Tensor
    bin_upper: torch.Tensor
    bin_midpoint: torch.Tensor
    f_plus_weights: torch.Tensor
    f_minus_weights: torch.Tensor
    sign_imbalance_weights: torch.Tensor
    signed_survival_weights: torch.Tensor
    absolute_survival_weights: torch.Tensor
    clipped_mean_weights: torch.Tensor
    second_moment_midpoint_weights: torch.Tensor
    second_moment_midpoint_offset: torch.Tensor
    second_moment_lower_weights: torch.Tensor
    second_moment_lower_offset: torch.Tensor
    second_moment_upper_weights: torch.Tensor
    second_moment_upper_offset: torch.Tensor
    release_covariance: torch.Tensor
    clipped_mean_covariance: torch.Tensor
    second_moment_midpoint_covariance: torch.Tensor
    clipped_mean_second_moment_cross_covariance: torch.Tensor
    stacked_moment_covariance: torch.Tensor
    covariance_claim: str


def build_raw_linear_moment_operator(
    *,
    observation_threshold: float,
    num_bins: int,
    candidates: torch.Tensor,
    release_covariance: Optional[torch.Tensor] = None,
    coordinate_noise_variance: Optional[float] = None,
    total_mass_assumption: float = 1.0,
) -> RawLinearMomentOperator:
    """Build the affine map from raw ``[main, plus_K, minus_K]`` to moments.

    Candidates must be positive bin boundaries.  The first moment is exactly
    the integral of the released bin-average signed survival.  The second
    moment uses midpoint quadrature; endpoint variants are retained as finite-K
    lower/upper estimates when the underlying survival is non-negative.
    """

    clip = _positive_float("observation_threshold", observation_threshold)
    bins = _positive_int("num_bins", num_bins)
    mass = _positive_float("total_mass_assumption", total_mass_assumption)
    if not isinstance(candidates, torch.Tensor) or not candidates.is_floating_point():
        raise TypeError("candidates must be a floating tensor")
    candidate = _candidates(candidates, like=candidates)
    counts = _aligned_bin_counts(candidate, clip, bins)
    dimension = 1 + 2 * bins
    dtype = candidate.dtype
    device = candidate.device
    width = clip / bins
    lower = torch.arange(bins, device=device, dtype=dtype) * width
    upper = lower + width
    midpoint = 0.5 * (lower + upper)
    lambda_t = clip / math.sqrt(bins)

    f_plus = torch.zeros((bins, dimension), dtype=dtype, device=device)
    f_minus = torch.zeros_like(f_plus)
    increasing_bin = torch.arange(bins, device=device)
    encoding_index = bins - 1 - increasing_bin
    f_plus[increasing_bin, 1 + encoding_index] = 1.0 / lambda_t
    f_minus[increasing_bin, 1 + bins + encoding_index] = 1.0 / lambda_t

    sign_weights = torch.zeros(dimension, dtype=dtype, device=device)
    sign_weights[0] = 1.0 / clip
    sign_weights[1 : 1 + bins] = 1.0 / (clip * math.sqrt(bins))
    sign_weights[1 + bins :] = -1.0 / (clip * math.sqrt(bins))
    signed_survival = sign_weights.view(1, -1) - f_plus + f_minus
    absolute_survival = -f_plus - f_minus

    include = (
        torch.arange(bins, device=device).view(1, -1)
        < counts.view(-1, 1)
    ).to(dtype)
    first_coefficients = width * include
    mean_weights = first_coefficients @ signed_survival

    midpoint_coefficients = 2.0 * width * include * midpoint.view(1, -1)
    lower_coefficients = 2.0 * width * include * lower.view(1, -1)
    upper_coefficients = 2.0 * width * include * upper.view(1, -1)
    nu_mid_weights = midpoint_coefficients @ absolute_survival
    nu_low_weights = lower_coefficients @ absolute_survival
    nu_up_weights = upper_coefficients @ absolute_survival
    nu_mid_offset = mass * midpoint_coefficients.sum(dim=1)
    nu_low_offset = mass * lower_coefficients.sum(dim=1)
    nu_up_offset = mass * upper_coefficients.sum(dim=1)

    if release_covariance is not None and coordinate_noise_variance is not None:
        raise ValueError("supply release_covariance or coordinate_noise_variance, not both")
    if release_covariance is None:
        variance = 0.0 if coordinate_noise_variance is None else _nonnegative_float(
            "coordinate_noise_variance", coordinate_noise_variance
        )
        covariance = torch.eye(dimension, dtype=dtype, device=device) * variance
    else:
        if not isinstance(release_covariance, torch.Tensor):
            raise TypeError("release_covariance must be a tensor")
        covariance = release_covariance.detach().to(device=device, dtype=dtype)
        if covariance.shape != (dimension, dimension):
            raise ValueError("release_covariance has the wrong joint-coordinate shape")
        if not bool(torch.isfinite(covariance).all().item()):
            raise ValueError("release_covariance must be finite")
        if not torch.allclose(covariance, covariance.mT, rtol=1e-6, atol=1e-10):
            raise ValueError("release_covariance must be symmetric")

    mu_cov = mean_weights @ covariance @ mean_weights.mT
    nu_cov = nu_mid_weights @ covariance @ nu_mid_weights.mT
    cross_cov = mean_weights @ covariance @ nu_mid_weights.mT
    stacked_weights = torch.cat((mean_weights, nu_mid_weights), dim=0)
    stacked_cov = stacked_weights @ covariance @ stacked_weights.mT
    return RawLinearMomentOperator(
        observation_threshold=clip,
        num_bins=bins,
        candidates=candidate,
        candidate_bin_counts=counts,
        total_mass_assumption=mass,
        bin_lower=lower,
        bin_upper=upper,
        bin_midpoint=midpoint,
        f_plus_weights=f_plus,
        f_minus_weights=f_minus,
        sign_imbalance_weights=sign_weights,
        signed_survival_weights=signed_survival,
        absolute_survival_weights=absolute_survival,
        clipped_mean_weights=mean_weights,
        second_moment_midpoint_weights=nu_mid_weights,
        second_moment_midpoint_offset=nu_mid_offset,
        second_moment_lower_weights=nu_low_weights,
        second_moment_lower_offset=nu_low_offset,
        second_moment_upper_weights=nu_up_weights,
        second_moment_upper_offset=nu_up_offset,
        release_covariance=covariance,
        clipped_mean_covariance=mu_cov,
        second_moment_midpoint_covariance=nu_cov,
        clipped_mean_second_moment_cross_covariance=cross_cov,
        stacked_moment_covariance=stacked_cov,
        covariance_claim=(
            "analytic covariance for raw unprojected affine reconstruction only; "
            "no unbiasedness claim after PAVA/isotonic projection"
        ),
    )


@dataclass(frozen=True)
class RawLinearSignedReconstruction:
    """Raw, unprojected affine reconstruction for one or more joint releases."""

    reconstruction_level: str
    released_coordinates: torch.Tensor
    f_plus_bin_average: torch.Tensor
    f_minus_bin_average: torch.Tensor
    sign_imbalance_mass: torch.Tensor
    pi_plus_mass: torch.Tensor
    pi_minus_mass: torch.Tensor
    positive_survival: torch.Tensor
    negative_survival: torch.Tensor
    absolute_survival: torch.Tensor
    signed_survival_imbalance: torch.Tensor
    clipped_mean: torch.Tensor
    clipped_second_moment_midpoint: torch.Tensor
    clipped_second_moment_bin_endpoint_lower: torch.Tensor
    clipped_second_moment_bin_endpoint_upper: torch.Tensor
    operator: RawLinearMomentOperator
    projection_applied: bool


def apply_raw_linear_moment_operator(
    released_coordinates: torch.Tensor,
    operator: RawLinearMomentOperator,
    *,
    reconstruction_level: str = MECHANISM_FAITHFUL_B0_POPULATION_ESTIMATOR,
) -> RawLinearSignedReconstruction:
    """Apply an unprojected operator; leading release dimensions are preserved."""

    if not isinstance(released_coordinates, torch.Tensor):
        raise TypeError("released_coordinates must be a tensor")
    if not released_coordinates.is_floating_point() or released_coordinates.ndim < 1:
        raise ValueError("released_coordinates must be a floating tensor")
    dimension = 1 + 2 * operator.num_bins
    if released_coordinates.shape[-1] != dimension:
        raise ValueError("released_coordinates has the wrong final dimension")
    release = released_coordinates.detach().to(
        device=operator.candidates.device, dtype=operator.candidates.dtype
    )
    if not bool(torch.isfinite(release).all().item()):
        raise ValueError("released_coordinates must be finite")

    f_plus = release @ operator.f_plus_weights.mT
    f_minus = release @ operator.f_minus_weights.mT
    sign_imbalance = release @ operator.sign_imbalance_weights
    mass = operator.total_mass_assumption
    pi_plus = 0.5 * (mass + sign_imbalance)
    pi_minus = 0.5 * (mass - sign_imbalance)
    positive_survival = pi_plus.unsqueeze(-1) - f_plus
    negative_survival = pi_minus.unsqueeze(-1) - f_minus
    signed_survival = release @ operator.signed_survival_weights.mT
    absolute_survival = mass + release @ operator.absolute_survival_weights.mT
    clipped_mean = release @ operator.clipped_mean_weights.mT
    nu_mid = (
        release @ operator.second_moment_midpoint_weights.mT
        + operator.second_moment_midpoint_offset
    )
    nu_low = (
        release @ operator.second_moment_lower_weights.mT
        + operator.second_moment_lower_offset
    )
    nu_up = (
        release @ operator.second_moment_upper_weights.mT
        + operator.second_moment_upper_offset
    )
    return RawLinearSignedReconstruction(
        reconstruction_level=reconstruction_level,
        released_coordinates=release,
        f_plus_bin_average=f_plus,
        f_minus_bin_average=f_minus,
        sign_imbalance_mass=sign_imbalance,
        pi_plus_mass=pi_plus,
        pi_minus_mass=pi_minus,
        positive_survival=positive_survival,
        negative_survival=negative_survival,
        absolute_survival=absolute_survival,
        signed_survival_imbalance=signed_survival,
        clipped_mean=clipped_mean,
        clipped_second_moment_midpoint=nu_mid,
        clipped_second_moment_bin_endpoint_lower=nu_low,
        clipped_second_moment_bin_endpoint_upper=nu_up,
        operator=operator,
        projection_applied=False,
    )


def _per_example_joint_query(
    scales: torch.Tensor, observation_threshold: float, num_bins: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    work = _scales(scales)
    clip = _positive_float("observation_threshold", observation_threshold)
    bins = _positive_int("num_bins", num_bins)
    encoding = build_signed_slack_vectors(work, clip, bins)
    main = torch.clamp(work, min=-clip, max=clip).view(-1, 1)
    query = torch.cat(
        (main, encoding.positive.mT, encoding.negative.mT), dim=1
    )
    norms = extended_vector_norms(work, encoding, clip)
    return query, norms


@dataclass(frozen=True)
class NoiselessBinEmpiricalB:
    """Noiseless empirical-B Signed-SlaClip reconstruction."""

    reconstruction_level: str
    batch_size: int
    observation_threshold: float
    num_bins: int
    candidates: torch.Tensor
    per_example_extended_norms: torch.Tensor
    empirical_joint_query: torch.Tensor
    reconstruction: RawLinearSignedReconstruction


def noiseless_bin_empirical_b(
    scales: torch.Tensor,
    *,
    observation_threshold: float,
    num_bins: int,
    candidates: Optional[torch.Tensor] = None,
) -> NoiselessBinEmpiricalB:
    """Reconstruct signed moments from a no-noise K-bin empirical sketch.

    The first moment is exact at aligned bin boundaries.  The second moment is
    midpoint quadrature and is accompanied by bin-endpoint lower/upper bounds.
    """

    work = _scales(scales)
    clip = _positive_float("observation_threshold", observation_threshold)
    bins = _positive_int("num_bins", num_bins)
    if candidates is None:
        candidate = torch.arange(
            1, bins + 1, device=work.device, dtype=work.dtype
        ) * (clip / bins)
    else:
        candidate = _candidates(candidates, like=work)
    query, norms = _per_example_joint_query(work, clip, bins)
    empirical_query = query.mean(dim=0)
    zero_covariance = torch.zeros(
        (1 + 2 * bins, 1 + 2 * bins), dtype=work.dtype, device=work.device
    )
    operator = build_raw_linear_moment_operator(
        observation_threshold=clip,
        num_bins=bins,
        candidates=candidate,
        release_covariance=zero_covariance,
        total_mass_assumption=1.0,
    )
    reconstruction = apply_raw_linear_moment_operator(
        empirical_query,
        operator,
        reconstruction_level=NOISELESS_BIN_EMPIRICAL_B,
    )
    return NoiselessBinEmpiricalB(
        reconstruction_level=NOISELESS_BIN_EMPIRICAL_B,
        batch_size=int(work.numel()),
        observation_threshold=clip,
        num_bins=bins,
        candidates=candidate,
        per_example_extended_norms=norms,
        empirical_joint_query=empirical_query,
        reconstruction=reconstruction,
    )


@dataclass(frozen=True)
class JointSignedReleaseSimulation:
    """Mechanism-faithful simulated joint release; no accountant is touched."""

    reconstruction_level: str
    sampling_mode: str
    observation_threshold: float
    num_bins: int
    population_size: int
    expected_batch_size: float
    sampling_probability: Optional[float]
    noise_multiplier: float
    coordinate_noise_std: float
    antithetic: bool
    common_random_numbers_across_candidates: bool
    per_example_query: torch.Tensor
    per_example_extended_norms: torch.Tensor
    standard_normals: torch.Tensor
    inclusion_uniforms: Optional[torch.Tensor]
    inclusion_masks: Optional[torch.Tensor]
    realized_batch_sizes: torch.Tensor
    query_aggregates_b0: torch.Tensor
    releases: torch.Tensor
    expected_release_mean: torch.Tensor
    analytic_marginal_release_covariance: torch.Tensor
    privacy_accountant_calls: int


def projected_moments_from_joint_releases(
    releases: torch.Tensor,
    *,
    observation_threshold: float,
    num_bins: int,
    total_mass: float,
    project: bool = True,
) -> Dict[str, Any]:
    """Reconstruct nonlinear PAVA/plugin moment curves from joint releases.

    Parameters
    ----------
    releases:
        Tensor with shape ``[num_releases, 1 + 2K]``.  Coordinates are
        averaged releases in the repository's public-``B0`` normalization.
    observation_threshold:
        The sensitivity/clipping window ``C_obs`` used to create the release.
    num_bins:
        Fixed Signed-SlaClip slack dimension ``K``.
    total_mass:
        Full-distribution mass represented by the release.  A fixed realized
        batch uses ``B / B0``; a population release uses one.
    project:
        Whether to apply the monotone CDF/PAVA post-processing.

    This is nonlinear post-processing.  The returned plugin moments do not
    inherit the raw affine estimator's analytic unbiasedness or covariance
    claim.  The loop is over diagnostic releases, never over examples.
    """

    if not isinstance(releases, torch.Tensor):
        raise TypeError("releases must be a tensor")
    bins = _positive_int("num_bins", num_bins)
    clip = _positive_float("observation_threshold", observation_threshold)
    mass = _nonnegative_float("total_mass", total_mass)
    if not isinstance(project, bool):
        raise TypeError("project must be bool")
    if releases.ndim != 2 or releases.shape[1] != 1 + 2 * bins:
        raise ValueError("signed joint releases must have shape [R, 1+2K]")
    if releases.shape[0] <= 0:
        raise ValueError("at least one joint release is required")
    if not releases.is_floating_point():
        raise TypeError("releases must use a floating dtype")
    if not bool(torch.isfinite(releases).all().item()):
        raise ValueError("releases must be finite")

    lambda_t = clip / math.sqrt(bins)
    width = clip / bins
    dtype = releases.dtype
    device = releases.device
    midpoint = (torch.arange(bins, dtype=dtype, device=device) + 0.5) * width
    lower = torch.arange(bins, dtype=dtype, device=device) * width
    upper = lower + width
    means = []
    second_mid = []
    second_lower = []
    second_upper = []
    cdf_logs = []
    for release in releases:
        reconstruction = reconstruct_signed_cdf(
            release[0],
            release[1 : 1 + bins] / lambda_t,
            release[1 + bins :] / lambda_t,
            clip,
            project=project,
            total_mass=mass,
        )
        means.append(
            torch.cumsum(reconstruction.signed_survival_imbalance * width, 0)
        )
        second_mid.append(
            torch.cumsum(2.0 * width * midpoint * reconstruction.s_abs, 0)
        )
        second_lower.append(
            torch.cumsum(2.0 * width * lower * reconstruction.s_abs, 0)
        )
        second_upper.append(
            torch.cumsum(2.0 * width * upper * reconstruction.s_abs, 0)
        )
        cdf_logs.append(reconstruction.as_log_dict())
    return {
        "clipped_first_moment": torch.stack(means, dim=0),
        "clipped_second_moment_midpoint": torch.stack(second_mid, dim=0),
        "clipped_second_moment_bin_endpoint_lower": torch.stack(
            second_lower, dim=0
        ),
        "clipped_second_moment_bin_endpoint_upper": torch.stack(
            second_upper, dim=0
        ),
        "cdf_repeats": cdf_logs,
        "projection_applied": project,
        "statistical_claim": (
            "nonlinear PAVA/plugin estimator; no analytic unbiasedness or "
            "raw-linear covariance claim"
        ),
    }


def _local_generator(device: torch.device, seed: int) -> torch.Generator:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0 or seed > 2**63 - 1:
        raise ValueError("seed must lie in [0, 2**63 - 1]")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _validated_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0 or seed > 2**63 - 1:
        raise ValueError("seed must lie in [0, 2**63 - 1]")
    return seed


def _validate_antithetic(values: torch.Tensor, name: str) -> None:
    repeats = values.shape[0]
    if repeats % 2 != 0:
        raise ValueError(f"antithetic {name} requires an even repeat count")
    half = repeats // 2
    if not torch.equal(values[half:], -values[:half]):
        raise ValueError(f"supplied antithetic {name} must have exact +/- pairs")


def simulate_joint_signed_release(
    scales: torch.Tensor,
    *,
    observation_threshold: float,
    num_bins: int,
    expected_batch_size: float,
    noise_multiplier: float,
    num_repeats: int,
    seed: int,
    sampling_mode: SamplingMode = "fixed_realized_batch",
    sampling_probability: Optional[float] = None,
    antithetic: bool = False,
    standard_normals: Optional[torch.Tensor] = None,
    inclusion_uniforms: Optional[torch.Tensor] = None,
) -> JointSignedReleaseSimulation:
    """Simulate the single joint isotropic Gaussian Signed-SlaClip release.

    Passing the same ``standard_normals`` (and, for Poisson mode, the same
    ``inclusion_uniforms``) to several calls implements common random numbers.
    Within one call all candidate thresholds are post-processed from the same
    joint release, so CRN across candidates is intrinsic.  ``antithetic=True``
    creates exact ``(+z, -z)`` Gaussian pairs and shares the Poisson mask within
    each pair.  Global CPU/CUDA RNG state is never advanced.

    ``poisson_population`` requires ``B0 = N*q`` and includes the exact Poisson
    sampling covariance plus isotropic Gaussian covariance in the reported
    analytic marginal covariance.  ``fixed_realized_batch`` conditions on the
    supplied batch and therefore reports Gaussian covariance only.
    """

    work = _scales(scales)
    clip = _positive_float("observation_threshold", observation_threshold)
    bins = _positive_int("num_bins", num_bins)
    batch0 = _positive_float("expected_batch_size", expected_batch_size)
    sigma = _nonnegative_float("noise_multiplier", noise_multiplier)
    repeats = _positive_int("num_repeats", num_repeats)
    seed = _validated_seed(seed)
    if not isinstance(antithetic, bool):
        raise TypeError("antithetic must be bool")
    if antithetic and repeats % 2 != 0:
        raise ValueError("antithetic simulation requires an even num_repeats")
    if sampling_mode not in ("fixed_realized_batch", "poisson_population"):
        raise ValueError("unsupported sampling_mode")

    query, norms = _per_example_joint_query(work, clip, bins)
    population = int(work.numel())
    dimension = int(query.shape[1])
    device = work.device
    dtype = work.dtype
    half_or_all = repeats // 2 if antithetic else repeats

    if standard_normals is None:
        noise_generator = _local_generator(device, seed)
        base_noise = torch.randn(
            (half_or_all, dimension),
            generator=noise_generator,
            device=device,
            dtype=dtype,
        )
        normals = (
            torch.cat((base_noise, -base_noise), dim=0)
            if antithetic
            else base_noise
        )
    else:
        if not isinstance(standard_normals, torch.Tensor):
            raise TypeError("standard_normals must be a tensor")
        normals = standard_normals.detach().to(device=device, dtype=dtype)
        if normals.shape != (repeats, dimension):
            raise ValueError("standard_normals has the wrong shape")
        if not bool(torch.isfinite(normals).all().item()):
            raise ValueError("standard_normals must be finite")
        if antithetic:
            _validate_antithetic(normals, "standard_normals")

    probability: Optional[float]
    uniforms: Optional[torch.Tensor]
    masks: Optional[torch.Tensor]
    if sampling_mode == "fixed_realized_batch":
        if sampling_probability is not None or inclusion_uniforms is not None:
            raise ValueError(
                "sampling_probability/inclusion_uniforms apply only to poisson_population"
            )
        probability = None
        uniforms = None
        masks = None
        aggregate = query.sum(dim=0) / batch0
        query_aggregates = aggregate.expand(repeats, -1).clone()
        realized_sizes = torch.full(
            (repeats,), population, dtype=torch.long, device=device
        )
        expected_mean = aggregate
        sampling_covariance = torch.zeros(
            (dimension, dimension), dtype=dtype, device=device
        )
    else:
        if sampling_probability is None:
            probability = batch0 / population
        else:
            probability = _finite_float("sampling_probability", sampling_probability)
        if not 0.0 < probability <= 1.0:
            raise ValueError("Poisson sampling_probability must lie in (0, 1]")
        expected_from_probability = population * probability
        if not math.isclose(
            expected_from_probability, batch0, rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError("poisson_population requires expected_batch_size = N*q")
        if inclusion_uniforms is None:
            sample_seed = (seed + 0x5DEECE66D) % (2**63)
            sample_generator = _local_generator(device, sample_seed)
            base_uniforms = torch.rand(
                (half_or_all, population),
                generator=sample_generator,
                device=device,
                dtype=dtype,
            )
            uniforms = (
                torch.cat((base_uniforms, base_uniforms), dim=0)
                if antithetic
                else base_uniforms
            )
        else:
            if not isinstance(inclusion_uniforms, torch.Tensor):
                raise TypeError("inclusion_uniforms must be a tensor")
            uniforms = inclusion_uniforms.detach().to(device=device, dtype=dtype)
            if uniforms.shape != (repeats, population):
                raise ValueError("inclusion_uniforms has the wrong shape")
            if not bool(torch.isfinite(uniforms).all().item()) or bool(
                ((uniforms < 0) | (uniforms >= 1)).any().item()
            ):
                raise ValueError("inclusion_uniforms must lie in [0, 1)")
            if antithetic and not torch.equal(
                uniforms[repeats // 2 :], uniforms[: repeats // 2]
            ):
                raise ValueError(
                    "supplied antithetic inclusion_uniforms must share masks "
                    "within +/- Gaussian pairs"
                )
        masks = uniforms < probability
        query_aggregates = masks.to(dtype) @ query / batch0
        realized_sizes = masks.sum(dim=1)
        expected_mean = probability * query.sum(dim=0) / batch0
        sampling_covariance = (
            probability
            * (1.0 - probability)
            * (query.mT @ query)
            / (batch0 * batch0)
        )

    noise_std = sigma * clip / batch0
    releases = query_aggregates + noise_std * normals
    gaussian_covariance = torch.eye(
        dimension, dtype=dtype, device=device
    ) * (noise_std * noise_std)
    covariance = sampling_covariance + gaussian_covariance
    reconstruction_level = (
        CONDITIONAL_FIXED_BATCH_B0_JOINT_RELEASE
        if sampling_mode == "fixed_realized_batch"
        else MECHANISM_FAITHFUL_B0_POPULATION_ESTIMATOR
    )
    return JointSignedReleaseSimulation(
        reconstruction_level=reconstruction_level,
        sampling_mode=sampling_mode,
        observation_threshold=clip,
        num_bins=bins,
        population_size=population,
        expected_batch_size=batch0,
        sampling_probability=probability,
        noise_multiplier=sigma,
        coordinate_noise_std=float(noise_std),
        antithetic=antithetic,
        common_random_numbers_across_candidates=True,
        per_example_query=query,
        per_example_extended_norms=norms,
        standard_normals=normals,
        inclusion_uniforms=uniforms,
        inclusion_masks=masks,
        realized_batch_sizes=realized_sizes,
        query_aggregates_b0=query_aggregates,
        releases=releases,
        expected_release_mean=expected_mean,
        analytic_marginal_release_covariance=covariance,
        privacy_accountant_calls=0,
    )


def raw_linear_operator_for_simulation(
    simulation: JointSignedReleaseSimulation,
    candidates: torch.Tensor,
) -> RawLinearMomentOperator:
    """Build a correctly normalised raw operator for a simulated release.

    A conditional fixed-batch release has total mass ``B/B0``; consequently its
    reconstructed first moment is already ``sum(Y)/B0`` and its second moment
    is ``sum(Y^2)/B0``.  A Poisson population estimator instead uses total mass
    one.  This helper prevents the two cases from sharing an accidental default.
    """

    if not isinstance(simulation, JointSignedReleaseSimulation):
        raise TypeError("simulation must be JointSignedReleaseSimulation")
    if simulation.sampling_mode == "fixed_realized_batch":
        total_mass = simulation.population_size / simulation.expected_batch_size
    elif simulation.sampling_mode == "poisson_population":
        total_mass = 1.0
    else:  # Defensive against manually constructed invalid dataclass instances.
        raise ValueError("simulation has an unsupported sampling_mode")
    return build_raw_linear_moment_operator(
        observation_threshold=simulation.observation_threshold,
        num_bins=simulation.num_bins,
        candidates=candidates,
        release_covariance=simulation.analytic_marginal_release_covariance,
        total_mass_assumption=total_mass,
    )


@dataclass(frozen=True)
class SquaredMeanEstimates:
    """Three explicitly labelled treatments of a noisy squared mean."""

    raw_square: torch.Tensor
    analytically_debiased_square: torch.Tensor
    confidence_lower_square: torch.Tensor
    variance: torch.Tensor
    standard_error: torch.Tensor
    confidence_level: float
    gaussian_two_sided_z: float
    covariance_scope: str


def squared_mean_estimates(
    mean_estimate: torch.Tensor,
    mean_variance: torch.Tensor,
    *,
    confidence_level: float = 0.95,
) -> SquaredMeanEstimates:
    """Return raw, Gaussian-debiased, and pointwise confidence-lower squares."""

    if not isinstance(mean_estimate, torch.Tensor) or not mean_estimate.is_floating_point():
        raise TypeError("mean_estimate must be a floating tensor")
    if not isinstance(mean_variance, torch.Tensor) or not mean_variance.is_floating_point():
        raise TypeError("mean_variance must be a floating tensor")
    variance = mean_variance.detach().to(
        device=mean_estimate.device, dtype=mean_estimate.dtype
    )
    try:
        estimate, variance = torch.broadcast_tensors(mean_estimate, variance)
    except RuntimeError as error:
        raise ValueError("mean_variance is not broadcast-compatible") from error
    if not bool(torch.isfinite(estimate).all().item()) or not bool(
        torch.isfinite(variance).all().item()
    ):
        raise ValueError("mean estimates and variances must be finite")
    if bool((variance < 0).any().item()):
        raise ValueError("mean_variance must be non-negative")
    level = _finite_float("confidence_level", confidence_level)
    if not 0.0 < level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    z_value = NormalDist().inv_cdf(0.5 * (1.0 + level))
    standard_error = torch.sqrt(variance)
    raw = estimate.square()
    debiased = torch.clamp(raw - variance, min=0.0)
    lower_absolute_mean = torch.clamp(
        estimate.abs() - z_value * standard_error, min=0.0
    )
    lower = lower_absolute_mean.square()
    return SquaredMeanEstimates(
        raw_square=raw,
        analytically_debiased_square=debiased,
        confidence_lower_square=lower,
        variance=variance,
        standard_error=standard_error,
        confidence_level=level,
        gaussian_two_sided_z=float(z_value),
        covariance_scope=(
            "pointwise Gaussian bound for raw affine reconstruction; not valid "
            "after nonlinear PAVA/isotonic projection without separate analysis"
        ),
    )


@dataclass(frozen=True)
class DirectionReliability:
    """Exact Gaussian sign-flip probability and Cantelli upper bounds."""

    exact_gaussian_sign_flip_probability: torch.Tensor
    exact_gaussian_sign_flip_valid: torch.Tensor
    cantelli_fixed_upper_bound: torch.Tensor
    cantelli_iid_proxy_upper_bound: torch.Tensor


def direction_reliability(
    aggregate_mean: torch.Tensor,
    noise_variance: torch.Tensor,
    q_iid_fixed_b_proxy: torch.Tensor,
    *,
    tolerance: float = 1e-15,
) -> DirectionReliability:
    """Compute frozen-Gaussian exact flip probability and Cantelli bounds."""

    tol = _nonnegative_float("tolerance", tolerance)
    if not all(
        isinstance(value, torch.Tensor) and value.is_floating_point()
        for value in (aggregate_mean, noise_variance, q_iid_fixed_b_proxy)
    ):
        raise TypeError("direction-reliability inputs must be floating tensors")
    mean, variance, q_iid = torch.broadcast_tensors(
        aggregate_mean,
        noise_variance.to(aggregate_mean),
        q_iid_fixed_b_proxy.to(aggregate_mean),
    )
    if not bool(torch.isfinite(mean).all().item()) or not bool(
        torch.isfinite(variance).all().item()
    ) or not bool(torch.isfinite(q_iid).all().item()):
        raise ValueError("direction-reliability inputs must be finite")
    if bool((variance < 0).any().item()):
        raise ValueError("noise_variance must be non-negative")

    nonzero_mean = mean.abs() > tol
    positive_noise = variance > tol
    z = torch.where(
        positive_noise,
        mean.abs() / torch.sqrt(torch.clamp(variance, min=torch.finfo(mean.dtype).tiny)),
        torch.full_like(mean, float("inf")),
    )
    gaussian_flip = 0.5 * torch.erfc(z / math.sqrt(2.0))
    gaussian_flip = torch.where(
        nonzero_mean,
        gaussian_flip,
        torch.full_like(gaussian_flip, float("nan")),
    )
    q_fixed = mean.square() + variance
    cantelli_fixed, _ = _safe_ratio(variance, q_fixed, tol)
    iid_variance = q_iid - mean.square()
    iid_valid = (iid_variance >= -tol) & (q_iid > tol)
    iid_variance = torch.clamp(iid_variance, min=0.0)
    cantelli_iid = torch.where(
        iid_valid,
        iid_variance / q_iid,
        torch.full_like(q_iid, float("nan")),
    )
    return DirectionReliability(
        exact_gaussian_sign_flip_probability=gaussian_flip,
        exact_gaussian_sign_flip_valid=nonzero_mean,
        cantelli_fixed_upper_bound=cantelli_fixed,
        cantelli_iid_proxy_upper_bound=cantelli_iid,
    )


@dataclass(frozen=True)
class SignConsistency:
    """Vectorised sign validity for LR transfer from a reference/anchor."""

    candidate_nonzero: torch.Tensor
    reference_nonzero: torch.Tensor
    same_sign: torch.Tensor
    valid_for_positive_lr_transfer: torch.Tensor


def sign_consistency(
    candidate_mean: torch.Tensor,
    reference_mean: torch.Tensor,
    *,
    tolerance: float = 1e-12,
) -> SignConsistency:
    """Check that candidate and reference signed means are stable and agree."""

    tol = _nonnegative_float("tolerance", tolerance)
    if not isinstance(candidate_mean, torch.Tensor) or not candidate_mean.is_floating_point():
        raise TypeError("candidate_mean must be a floating tensor")
    if not isinstance(reference_mean, torch.Tensor) or not reference_mean.is_floating_point():
        raise TypeError("reference_mean must be a floating tensor")
    candidate, reference = torch.broadcast_tensors(
        candidate_mean, reference_mean.to(candidate_mean)
    )
    if not bool(torch.isfinite(candidate).all().item()) or not bool(
        torch.isfinite(reference).all().item()
    ):
        raise ValueError("sign-consistency inputs must be finite")
    candidate_nonzero = candidate.abs() > tol
    reference_nonzero = reference.abs() > tol
    same = torch.sign(candidate) == torch.sign(reference)
    valid = candidate_nonzero & reference_nonzero & same
    return SignConsistency(
        candidate_nonzero=candidate_nonzero,
        reference_nonzero=reference_nonzero,
        same_sign=same,
        valid_for_positive_lr_transfer=valid,
    )


@dataclass(frozen=True)
class CandidateOptimumSummary:
    """Vectorised candidate-grid optimum, preserving optional leading axes."""

    mode: str
    objective_name: str
    indices: torch.Tensor
    thresholds: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor
    at_left_boundary: torch.Tensor
    at_right_boundary: torch.Tensor
    tied_or_near_optimal_mask: torch.Tensor


def summarize_candidate_optimum(
    candidates: torch.Tensor,
    objective: torch.Tensor,
    *,
    mode: OptimumMode = "max",
    objective_name: str = "objective",
    tie_tolerance: float = 0.0,
) -> CandidateOptimumSummary:
    """Select a min/max over the final candidate dimension, ignoring nonfinite cells."""

    if mode not in ("max", "min"):
        raise ValueError("mode must be 'max' or 'min'")
    tol = _nonnegative_float("tie_tolerance", tie_tolerance)
    if not isinstance(objective, torch.Tensor) or not objective.is_floating_point():
        raise TypeError("objective must be a floating tensor")
    if objective.ndim == 0:
        raise ValueError("objective must have a candidate dimension")
    candidate = _candidates(candidates, like=objective)
    if objective.shape[-1] != candidate.numel():
        raise ValueError("objective final dimension must match candidates")
    finite = torch.isfinite(objective)
    valid = finite.any(dim=-1)
    fill = float("-inf") if mode == "max" else float("inf")
    safe = torch.where(finite, objective, torch.full_like(objective, fill))
    indices = safe.argmax(dim=-1) if mode == "max" else safe.argmin(dim=-1)
    values = torch.gather(safe, -1, indices.unsqueeze(-1)).squeeze(-1)
    thresholds = candidate[indices]
    values = torch.where(valid, values, torch.full_like(values, float("nan")))
    thresholds = torch.where(
        valid, thresholds, torch.full_like(thresholds, float("nan"))
    )
    if mode == "max":
        near = finite & (objective >= values.unsqueeze(-1) - tol)
    else:
        near = finite & (objective <= values.unsqueeze(-1) + tol)
    near = near & valid.unsqueeze(-1)
    return CandidateOptimumSummary(
        mode=mode,
        objective_name=str(objective_name),
        indices=indices,
        thresholds=thresholds,
        values=values,
        valid=valid,
        at_left_boundary=valid & (indices == 0),
        at_right_boundary=valid & (indices == candidate.numel() - 1),
        tied_or_near_optimal_mask=near,
    )


@dataclass(frozen=True)
class RightCensoringSummary:
    """Oracle comparison of a full candidate grid with ``c <= C_obs``."""

    observation_threshold: float
    full_optimum: CandidateOptimumSummary
    restricted_optimum: CandidateOptimumSummary
    visible_candidate_mask: torch.Tensor
    visible_right_boundary_threshold: float
    full_optimum_beyond_window: bool
    restricted_optimum_at_visible_right_boundary: bool
    objective_still_improving_at_right_boundary: bool
    objective_regret_from_restriction: float
    empirical_tail_mass: float


def right_censoring_summary(
    scales: torch.Tensor,
    candidates: torch.Tensor,
    objective: torch.Tensor,
    *,
    observation_threshold: float,
    mode: OptimumMode = "max",
    tolerance: float = 1e-12,
    objective_name: str = "objective",
) -> RightCensoringSummary:
    """Summarise whether a Signed-SlaClip observation window censors an optimum."""

    work = _scales(scales)
    clip = _positive_float("observation_threshold", observation_threshold)
    tol = _nonnegative_float("tolerance", tolerance)
    candidate = _candidates(candidates, like=work)
    if objective.ndim != 1 or objective.numel() != candidate.numel():
        raise ValueError("right-censoring objective must be one-dimensional")
    objective = objective.detach().to(device=work.device, dtype=work.dtype)
    if bool((candidate[1:] <= candidate[:-1]).any().item()):
        raise ValueError("right-censoring candidates must be strictly increasing")
    visible = candidate <= clip * (1.0 + tol)
    if not bool(visible.any().item()):
        raise ValueError("at least one candidate must lie inside the observation window")
    full = summarize_candidate_optimum(
        candidate, objective, mode=mode, objective_name=objective_name
    )
    restricted_objective = torch.where(
        visible,
        objective,
        torch.full_like(objective, float("nan")),
    )
    restricted = summarize_candidate_optimum(
        candidate,
        restricted_objective,
        mode=mode,
        objective_name=f"{objective_name}_restricted_to_C_obs",
    )
    visible_indices = torch.nonzero(visible, as_tuple=False).flatten()
    right_index = int(visible_indices[-1].item())
    at_right = int(restricted.indices.item()) == right_index
    improving = False
    if visible_indices.numel() >= 2:
        previous_index = int(visible_indices[-2].item())
        delta = float((objective[right_index] - objective[previous_index]).item())
        improving = delta > tol if mode == "max" else delta < -tol
    full_value = float(full.values.item())
    restricted_value = float(restricted.values.item())
    regret = (
        full_value - restricted_value
        if mode == "max"
        else restricted_value - full_value
    )
    return RightCensoringSummary(
        observation_threshold=clip,
        full_optimum=full,
        restricted_optimum=restricted,
        visible_candidate_mask=visible,
        visible_right_boundary_threshold=float(candidate[right_index].item()),
        full_optimum_beyond_window=bool((full.thresholds > clip * (1.0 + tol)).item()),
        restricted_optimum_at_visible_right_boundary=at_right,
        objective_still_improving_at_right_boundary=improving,
        objective_regret_from_restriction=float(regret),
        empirical_tail_mass=float((work.abs() > clip).to(work.dtype).mean().item()),
    )


@dataclass(frozen=True)
class EmpiricalLossRightCensoringSummary:
    """Right-censoring audit for an eta-optimised empirical loss curve.

    ``eta_optimized_expected_loss[c]`` is the empirical expected one-step loss
    after minimising over the learning-rate grid at candidate threshold ``c``.
    The full optimum is an oracle quantity.  The restricted optimum uses only
    candidates in the Signed-SlaClip identified window ``c <= C_obs``.

    ``loss_regret_from_restriction`` is restricted loss minus full-grid loss,
    so it is non-negative (up to numerical tolerance).  It quantifies only
    candidate-window censoring; it is not statistical confidence or privacy
    uncertainty.
    """

    observation_threshold: float
    full_optimum: CandidateOptimumSummary
    restricted_optimum: CandidateOptimumSummary
    visible_candidate_mask: torch.Tensor
    visible_right_boundary_index: int
    visible_right_boundary_threshold: float
    visible_right_boundary_loss: float
    full_optimum_beyond_window: bool
    restricted_optimum_at_visible_right_boundary: bool
    restricted_near_optimal_set_touches_visible_right_boundary: bool
    loss_still_decreasing_at_visible_right_boundary: bool
    loss_regret_from_restriction: float


def empirical_eta_optimized_loss_right_censoring_summary(
    candidates: torch.Tensor,
    eta_optimized_expected_loss: torch.Tensor,
    *,
    observation_threshold: float,
    tolerance: float = 1e-12,
    objective_name: str = "empirical_eta_optimized_expected_loss",
) -> EmpiricalLossRightCensoringSummary:
    """Compare full and ``c <= C_obs`` minima of an empirical loss curve.

    Non-finite loss cells are treated as unavailable candidate/eta fits.  At
    least one finite loss must exist both on the full grid and inside the
    visible window.  Candidates must be strictly increasing; the right window
    boundary is the largest candidate not exceeding ``C_obs`` within the
    supplied relative/absolute tolerance.
    """

    if not isinstance(
        eta_optimized_expected_loss, torch.Tensor
    ) or not eta_optimized_expected_loss.is_floating_point():
        raise TypeError("eta_optimized_expected_loss must be a floating tensor")
    if eta_optimized_expected_loss.ndim != 1:
        raise ValueError("eta-optimized loss must be one-dimensional")
    clip = _positive_float("observation_threshold", observation_threshold)
    tol = _nonnegative_float("tolerance", tolerance)
    candidate = _candidates(candidates, like=eta_optimized_expected_loss)
    if eta_optimized_expected_loss.numel() != candidate.numel():
        raise ValueError("eta-optimized loss length must match candidates")
    if bool((candidate[1:] <= candidate[:-1]).any().item()):
        raise ValueError("loss right-censoring candidates must be strictly increasing")

    loss = eta_optimized_expected_loss.detach().to(
        device=candidate.device, dtype=candidate.dtype
    )
    window_tolerance = tol * max(1.0, abs(clip))
    visible = candidate <= clip + window_tolerance
    if not bool(visible.any().item()):
        raise ValueError("at least one candidate must lie inside the observation window")

    full = summarize_candidate_optimum(
        candidate,
        loss,
        mode="min",
        objective_name=objective_name,
        tie_tolerance=tol,
    )
    if not bool(full.valid.item()):
        raise ValueError("the full eta-optimized loss curve has no finite value")
    restricted_loss = torch.where(
        visible,
        loss,
        torch.full_like(loss, float("nan")),
    )
    restricted = summarize_candidate_optimum(
        candidate,
        restricted_loss,
        mode="min",
        objective_name=f"{objective_name}_restricted_to_C_obs",
        tie_tolerance=tol,
    )
    if not bool(restricted.valid.item()):
        raise ValueError(
            "the visible eta-optimized loss curve has no finite value"
        )

    visible_indices = torch.nonzero(visible, as_tuple=False).flatten()
    right_index = int(visible_indices[-1].item())
    right_loss = float(loss[right_index].item())
    selected_at_right = int(restricted.indices.item()) == right_index
    near_optimal_touches_right = bool(
        restricted.tied_or_near_optimal_mask[right_index].item()
    )

    # Compare the boundary with the nearest finite visible point to its left.
    # A non-finite boundary itself cannot support a monotonicity claim.
    improving = False
    finite_visible_indices = torch.nonzero(
        visible & torch.isfinite(loss), as_tuple=False
    ).flatten()
    if (
        math.isfinite(right_loss)
        and finite_visible_indices.numel() >= 2
        and int(finite_visible_indices[-1].item()) == right_index
    ):
        previous_index = int(finite_visible_indices[-2].item())
        improving = bool(
            (loss[right_index] < loss[previous_index] - tol).item()
        )

    full_value = float(full.values.item())
    restricted_value = float(restricted.values.item())
    regret = restricted_value - full_value
    if regret < -tol:
        raise RuntimeError("restricted loss unexpectedly improves on the full-grid minimum")
    if regret < 0.0:
        regret = 0.0

    return EmpiricalLossRightCensoringSummary(
        observation_threshold=clip,
        full_optimum=full,
        restricted_optimum=restricted,
        visible_candidate_mask=visible,
        visible_right_boundary_index=right_index,
        visible_right_boundary_threshold=float(candidate[right_index].item()),
        visible_right_boundary_loss=right_loss,
        full_optimum_beyond_window=bool(
            (full.thresholds > clip + window_tolerance).item()
        ),
        restricted_optimum_at_visible_right_boundary=selected_at_right,
        restricted_near_optimal_set_touches_visible_right_boundary=(
            near_optimal_touches_right
        ),
        loss_still_decreasing_at_visible_right_boundary=improving,
        loss_regret_from_restriction=float(regret),
    )


__all__ = [
    "CONDITIONAL_FIXED_BATCH_B0_JOINT_RELEASE",
    "MECHANISM_FAITHFUL_B0_POPULATION_ESTIMATOR",
    "NOISELESS_BIN_EMPIRICAL_B",
    "RAW_EXACT_EMPIRICAL_B",
    "CandidateOptimumSummary",
    "DirectionReliability",
    "EmpiricalLossRightCensoringSummary",
    "FixedB0ReleaseObjectives",
    "JointSignedReleaseSimulation",
    "MomentObjectiveCurves",
    "NoiselessBinEmpiricalB",
    "PopulationMomentObjectives",
    "RawExactEmpiricalB",
    "RawLinearMomentOperator",
    "RawLinearSignedReconstruction",
    "RightCensoringSummary",
    "SignConsistency",
    "SquaredMeanEstimates",
    "apply_raw_linear_moment_operator",
    "build_raw_linear_moment_operator",
    "direction_reliability",
    "empirical_eta_optimized_loss_right_censoring_summary",
    "noise_variance_standard",
    "noiseless_bin_empirical_b",
    "objectives_from_moments",
    "objectives_from_b0_release_moments",
    "objectives_from_fixed_b0_release_moments",
    "objectives_from_population_moments",
    "raw_exact_empirical_b",
    "right_censoring_summary",
    "raw_linear_operator_for_simulation",
    "sign_consistency",
    "simulate_joint_signed_release",
    "squared_mean_estimates",
    "summarize_candidate_optimum",
]
