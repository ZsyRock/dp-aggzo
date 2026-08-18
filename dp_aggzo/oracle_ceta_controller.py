"""NON-PRIVATE lag-one oracle control for scalar DP-ZO ``(C, eta)`` studies.

This module contains no trainer, model, optimizer, logger, or accountant
dependency.  It implements the causal oracle analogue needed before a private
Signed-SlaClip controller is attempted:

``raw scales at source step t -> control pair used at target step t + 1``.

The future-batch objective is the explicitly labelled empirical plug-in for
the repository's Poisson sampler and public ``B0 = qN`` normalizer.  For
``Y(c) = clip_c(Delta)`` it is

``Q(c) = mu(c)^2 + (1-q) * nu(c) / B0 + (sigma*c/B0)^2``.

Given the rolling anchor ``kappa = eta_t * Q(C_t) / A(C_t)``, the local
quadratic surrogate (up to a positive common curvature factor) is

``J(c, eta) = -kappa*A(c)*eta + 0.5*Q(c)*eta^2``.

The selector evaluates ``J`` *after* applying configured clipping-threshold
and learning-rate stabilization.  Thus, when a bound is active, it does not
silently continue to rank thresholds by unconstrained ``rho=A^2/Q``.

Everything in this file is an owner-only oracle diagnostic.  Raw per-example
scales and data-dependent controls invalidate a differential-privacy claim.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch

from .signed_oracle_feasibility import raw_exact_empirical_b


_CONTROLLER_STATE_VERSION = 2
_MODES = {"joint", "c_only", "eta_only", "fixed"}
_LIVE_SCOPES = {"unrestricted", "visible"}
_WEAK_SIGNAL_POLICIES = {"freeze", "zero_eta"}


def _finite(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _nonnegative(name: str, value: Real) -> float:
    result = _finite(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _positive(name: str, value: Real) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _optional_nonnegative(name: str, value: Optional[Real]) -> Optional[float]:
    if value is None:
        return None
    return _nonnegative(name, value)


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _positive_integer(name: str, value: int) -> int:
    result = _nonnegative_integer(name, value)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _float_tuple(
    name: str,
    values: Sequence[Real],
    *,
    allow_empty: bool,
) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    result = tuple(_positive(f"{name}[{index}]", value) for index, value in enumerate(values))
    if not result and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} values must be unique")
    return result


def _json_safe(value: Any) -> Any:
    """Convert tensors and non-finite floats to strict-JSON-compatible values."""

    if isinstance(value, torch.Tensor):
        detached = value.detach().cpu()
        if detached.ndim == 0:
            return _json_safe(detached.item())
        return _json_safe(detached.tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


@dataclass(frozen=True)
class CetaControllerConfig:
    """Configuration for a raw-oracle lag-one controller.

    ``mode='fixed'`` still computes unrestricted and Signed-visible proposals;
    only the live pair is held at ``(initial_c, initial_eta)``.  ``c_only``
    applies the selected threshold while retaining the initial learning rate.
    ``eta_only`` is an attribution ablation: it applies the learning-rate
    component of the joint proposal while retaining the current clipping
    threshold.  The relative theory does not make this an independently
    optimal fixed-C learning rate.
    """

    initial_c: float
    initial_eta: float
    mode: str = "joint"
    live_scope: str = "unrestricted"
    candidate_multipliers: Tuple[float, ...] = (
        0.125,
        0.25,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        4.0,
    )
    absolute_candidates: Tuple[float, ...] = ()
    c_min: float = 1e-8
    c_max: float = 1e12
    eta_min: float = 0.0
    eta_max: float = 1.0
    c_log_ema_rate: float = 1.0
    eta_log_ema_rate: float = 1.0
    c_max_relative_change: Optional[float] = 0.25
    eta_max_relative_change: Optional[float] = 0.25
    weak_signal_tolerance: float = 1e-12
    denominator_tolerance: float = 1e-15
    # Dimensionless tolerances.  In particular, ``tie_tolerance`` is applied
    # to J after dividing by max(|J_min|, |J_current|, tiny); it is not an
    # absolute tolerance in the physical units of J.
    tie_tolerance: float = 1e-12
    min_relative_improvement: float = 1e-2
    flat_objective_tolerance: float = 1e-2
    warmup_steps: int = 0
    update_frequency: int = 1
    weak_signal_policy: str = "freeze"

    def __post_init__(self) -> None:
        initial_c = _positive("initial_c", self.initial_c)
        initial_eta = _positive("initial_eta", self.initial_eta)
        c_min = _positive("c_min", self.c_min)
        c_max = _positive("c_max", self.c_max)
        eta_min = _nonnegative("eta_min", self.eta_min)
        eta_max = _positive("eta_max", self.eta_max)
        c_rate = _nonnegative("c_log_ema_rate", self.c_log_ema_rate)
        eta_rate = _nonnegative("eta_log_ema_rate", self.eta_log_ema_rate)
        weak = _nonnegative("weak_signal_tolerance", self.weak_signal_tolerance)
        denominator = _nonnegative(
            "denominator_tolerance", self.denominator_tolerance
        )
        tie = _nonnegative("tie_tolerance", self.tie_tolerance)
        min_improvement = _nonnegative(
            "min_relative_improvement", self.min_relative_improvement
        )
        flat = _nonnegative(
            "flat_objective_tolerance", self.flat_objective_tolerance
        )
        warmup = _nonnegative_integer("warmup_steps", self.warmup_steps)
        frequency = _positive_integer(
            "update_frequency", self.update_frequency
        )
        c_relative = _optional_nonnegative(
            "c_max_relative_change", self.c_max_relative_change
        )
        eta_relative = _optional_nonnegative(
            "eta_max_relative_change", self.eta_max_relative_change
        )
        multipliers = _float_tuple(
            "candidate_multipliers",
            self.candidate_multipliers,
            allow_empty=False,
        )
        absolute = _float_tuple(
            "absolute_candidates",
            self.absolute_candidates,
            allow_empty=True,
        )
        if self.mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}")
        if self.live_scope not in _LIVE_SCOPES:
            raise ValueError(f"live_scope must be one of {sorted(_LIVE_SCOPES)}")
        if self.weak_signal_policy not in _WEAK_SIGNAL_POLICIES:
            raise ValueError(
                "weak_signal_policy must be exactly freeze or zero_eta"
            )
        if c_max < c_min:
            raise ValueError("c_max must be greater than or equal to c_min")
        if eta_max < eta_min:
            raise ValueError("eta_max must be greater than or equal to eta_min")
        if not c_min <= initial_c <= c_max:
            raise ValueError("initial_c must lie within [c_min, c_max]")
        if not eta_min <= initial_eta <= eta_max:
            raise ValueError("initial_eta must lie within [eta_min, eta_max]")
        if c_rate > 1.0 or eta_rate > 1.0:
            raise ValueError("log EMA rates must lie in [0, 1]")

        object.__setattr__(self, "initial_c", initial_c)
        object.__setattr__(self, "initial_eta", initial_eta)
        object.__setattr__(self, "candidate_multipliers", multipliers)
        object.__setattr__(self, "absolute_candidates", absolute)
        object.__setattr__(self, "c_min", c_min)
        object.__setattr__(self, "c_max", c_max)
        object.__setattr__(self, "eta_min", eta_min)
        object.__setattr__(self, "eta_max", eta_max)
        object.__setattr__(self, "c_log_ema_rate", c_rate)
        object.__setattr__(self, "eta_log_ema_rate", eta_rate)
        object.__setattr__(self, "c_max_relative_change", c_relative)
        object.__setattr__(self, "eta_max_relative_change", eta_relative)
        object.__setattr__(self, "weak_signal_tolerance", weak)
        object.__setattr__(self, "denominator_tolerance", denominator)
        object.__setattr__(self, "tie_tolerance", tie)
        object.__setattr__(
            self, "min_relative_improvement", min_improvement
        )
        object.__setattr__(self, "flat_objective_tolerance", flat)
        object.__setattr__(self, "warmup_steps", warmup)
        object.__setattr__(self, "update_frequency", frequency)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "initial_c": self.initial_c,
            "initial_eta": self.initial_eta,
            "mode": self.mode,
            "live_scope": self.live_scope,
            "candidate_multipliers": list(self.candidate_multipliers),
            "absolute_candidates": list(self.absolute_candidates),
            "c_min": self.c_min,
            "c_max": self.c_max,
            "eta_min": self.eta_min,
            "eta_max": self.eta_max,
            "c_log_ema_rate": self.c_log_ema_rate,
            "eta_log_ema_rate": self.eta_log_ema_rate,
            "c_max_relative_change": self.c_max_relative_change,
            "eta_max_relative_change": self.eta_max_relative_change,
            "weak_signal_tolerance": self.weak_signal_tolerance,
            "denominator_tolerance": self.denominator_tolerance,
            "tie_tolerance": self.tie_tolerance,
            "min_relative_improvement": self.min_relative_improvement,
            "flat_objective_tolerance": self.flat_objective_tolerance,
            "warmup_steps": self.warmup_steps,
            "update_frequency": self.update_frequency,
            "weak_signal_policy": self.weak_signal_policy,
        }


@dataclass(frozen=True)
class CetaControl:
    """The pair that is or will be used at one optimizer step."""

    step: int
    clipping_threshold: float
    learning_rate: float

    def as_log_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "C": float(self.clipping_threshold),
            "eta": float(self.learning_rate),
        }


@dataclass(frozen=True)
class PoissonPluginCurves:
    """Estimated clipped moments and Poisson future-batch objective curves.

    The exact normalization is identified by ``semantics``. Raw empirical-B
    curves have empirical mean units; the fair comparisons to the actual
    release use current ``sum/B0`` units, which are unbiased population-moment
    estimators under the configured Poisson sampler. Invalid negative
    mean-square or second-moment estimates are preserved and flagged; they are
    never silently projected to zero.
    """

    semantics: str
    candidates: torch.Tensor
    first_moment: torch.Tensor
    first_moment_square: torch.Tensor
    first_moment_square_semantics: str
    second_moment: torch.Tensor
    noise_variance: torch.Tensor
    q_poisson_plugin: torch.Tensor
    rho_poisson_plugin: torch.Tensor
    lr_factor_standard: torch.Tensor
    valid: torch.Tensor
    negative_first_moment_square: torch.Tensor
    negative_second_moment: torch.Tensor
    expected_batch_size: float
    sampling_probability: float
    noise_multiplier: float
    source_batch_size: Optional[int] = None

    def as_log_dict(self) -> Dict[str, Any]:
        invalid_reasons = []
        for index in range(int(self.candidates.numel())):
            reasons = []
            first = float(self.first_moment[index].item())
            first_square = float(self.first_moment_square[index].item())
            second = float(self.second_moment[index].item())
            q_value = float(self.q_poisson_plugin[index].item())
            if not math.isfinite(first):
                reasons.append("first_moment_non_finite")
            if not math.isfinite(first_square):
                reasons.append("first_moment_square_non_finite")
            elif first_square < 0.0:
                reasons.append("negative_first_moment_square_estimate")
            if not math.isfinite(second):
                reasons.append("second_moment_non_finite")
            elif second < 0.0:
                reasons.append("negative_second_moment")
            if not math.isfinite(q_value):
                reasons.append("Q_non_finite")
            elif q_value <= 0.0:
                reasons.append("Q_non_positive")
            if not bool(self.valid[index].item()) and not reasons:
                reasons.append("Q_below_configured_denominator_tolerance")
            invalid_reasons.append(reasons)
        return _json_safe(
            {
                "semantics": self.semantics,
                "moment_units": "empirical_or_population_mean_scale_units",
                "Q_formula": (
                    "first_moment_square_estimate + (1-q)*nu/B0 + "
                    "(noise_multiplier*C/B0)^2"
                ),
                "candidates": self.candidates,
                "first_moment": self.first_moment,
                "first_moment_square": self.first_moment_square,
                "first_moment_square_semantics": (
                    self.first_moment_square_semantics
                ),
                "second_moment": self.second_moment,
                "negative_first_moment_square": (
                    self.negative_first_moment_square
                ),
                "negative_second_moment": self.negative_second_moment,
                "noise_variance": self.noise_variance,
                "Q_poisson_plugin": self.q_poisson_plugin,
                "rho_poisson_plugin": self.rho_poisson_plugin,
                "lr_factor_standard": self.lr_factor_standard,
                "valid": self.valid,
                "invalid_reasons": invalid_reasons,
                "expected_batch_size_B0": self.expected_batch_size,
                "sampling_probability_q": self.sampling_probability,
                "noise_multiplier": self.noise_multiplier,
                "source_batch_size": self.source_batch_size,
            }
        )


def _moment_vector(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 1 or value.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating dtype")
    return value.detach()


def poisson_plugin_from_estimated_moments(
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    candidates: torch.Tensor,
    *,
    expected_batch_size: float,
    sampling_probability: float,
    noise_multiplier: float,
    semantics: str,
    source_batch_size: Optional[int] = None,
    denominator_tolerance: float = 1e-15,
    first_moment_square: Optional[torch.Tensor] = None,
    first_moment_square_semantics: str = "naive_first_moment_squared",
) -> PoissonPluginCurves:
    """Build the common future-Poisson plug-in objective from estimated moments.

    This constructor is shared by raw scales, noiseless K-bin Signed-SlaClip,
    and a noisy joint Signed release.  ``semantics`` must identify which of
    those estimators supplied the moments.  Negative noisy second-moment
    estimates remain visible in the result and make the affected candidate
    invalid.
    """

    if not isinstance(semantics, str) or not semantics.strip():
        raise ValueError("semantics must be a nonempty string")
    first = _moment_vector("first_moment", first_moment)
    second = _moment_vector("second_moment", second_moment).to(
        device=first.device, dtype=first.dtype
    )
    candidate = _moment_vector("candidates", candidates).to(
        device=first.device, dtype=first.dtype
    )
    if first.shape != second.shape or first.shape != candidate.shape:
        raise ValueError("first, second, and candidate tensors must have equal shape")
    if not bool(torch.isfinite(candidate).all().item()) or bool(
        (candidate <= 0.0).any().item()
    ):
        raise ValueError("candidates must be finite and strictly positive")
    if candidate.numel() > 1 and bool(
        (candidate[1:] <= candidate[:-1]).any().item()
    ):
        raise ValueError("candidates must be strictly increasing")
    batch0 = _positive("expected_batch_size", expected_batch_size)
    probability = _finite("sampling_probability", sampling_probability)
    if not 0.0 < probability <= 1.0:
        raise ValueError("sampling_probability must lie in (0, 1]")
    sigma = _nonnegative("noise_multiplier", noise_multiplier)
    tolerance = _nonnegative("denominator_tolerance", denominator_tolerance)
    if source_batch_size is not None:
        if (
            isinstance(source_batch_size, bool)
            or not isinstance(source_batch_size, int)
            or source_batch_size <= 0
        ):
            raise ValueError("source_batch_size must be a positive integer or None")

    if first_moment_square is None:
        square = first.square()
    else:
        square = _moment_vector(
            "first_moment_square", first_moment_square
        ).to(device=first.device, dtype=first.dtype)
        if square.shape != first.shape:
            raise ValueError("first_moment_square must match first_moment")
    if (
        not isinstance(first_moment_square_semantics, str)
        or not first_moment_square_semantics.strip()
    ):
        raise ValueError(
            "first_moment_square_semantics must be a nonempty string"
        )

    noise = (candidate * (sigma / batch0)).square()
    q_value = square + (1.0 - probability) * second / batch0 + noise
    negative_square = square < 0.0
    negative_second = second < 0.0
    valid = (
        torch.isfinite(first)
        & torch.isfinite(square)
        & ~negative_square
        & torch.isfinite(second)
        & ~negative_second
        & torch.isfinite(q_value)
        & (q_value > tolerance)
    )
    nan = torch.full_like(first, float("nan"))
    rho = torch.where(valid, square / q_value, nan)
    lr_factor = torch.where(valid, first / q_value, nan)
    return PoissonPluginCurves(
        semantics=semantics,
        candidates=candidate,
        first_moment=first,
        first_moment_square=square,
        first_moment_square_semantics=first_moment_square_semantics,
        second_moment=second,
        noise_variance=noise,
        q_poisson_plugin=q_value,
        rho_poisson_plugin=rho,
        lr_factor_standard=lr_factor,
        valid=valid,
        negative_first_moment_square=negative_square,
        negative_second_moment=negative_second,
        expected_batch_size=batch0,
        sampling_probability=probability,
        noise_multiplier=sigma,
        source_batch_size=source_batch_size,
    )


def poisson_plugin_from_raw_scales(
    scales: torch.Tensor,
    candidates: torch.Tensor,
    *,
    expected_batch_size: float,
    sampling_probability: float,
    noise_multiplier: float,
    denominator_tolerance: float = 1e-15,
) -> PoissonPluginCurves:
    """Return raw empirical ``mu,nu`` plugged into the future-Poisson formula."""

    if not isinstance(scales, torch.Tensor):
        raise TypeError("scales must be a torch.Tensor")
    if scales.ndim != 1 or scales.numel() == 0:
        raise ValueError("scales must be a non-empty one-dimensional tensor")
    if not scales.is_floating_point():
        raise TypeError("scales must use a floating dtype")
    if not bool(torch.isfinite(scales).all().item()):
        raise ValueError("scales must contain only finite values")
    exact = raw_exact_empirical_b(
        scales,
        candidates,
        expected_batch_size=expected_batch_size,
        noise_multiplier=noise_multiplier,
        tolerance=denominator_tolerance,
    )
    return poisson_plugin_from_estimated_moments(
        exact.clipped_mean_empirical_b,
        exact.clipped_second_moment_empirical_b,
        exact.candidates,
        expected_batch_size=expected_batch_size,
        sampling_probability=sampling_probability,
        noise_multiplier=noise_multiplier,
        semantics="raw_realized_batch_moments_plugin_poisson_future",
        source_batch_size=int(scales.numel()),
        denominator_tolerance=denominator_tolerance,
    )


MomentEvaluator = Callable[[torch.Tensor], PoissonPluginCurves]


def _subset_curves(
    curves: PoissonPluginCurves, mask: torch.Tensor
) -> PoissonPluginCurves:
    return replace(
        curves,
        candidates=curves.candidates[mask],
        first_moment=curves.first_moment[mask],
        first_moment_square=curves.first_moment_square[mask],
        second_moment=curves.second_moment[mask],
        noise_variance=curves.noise_variance[mask],
        q_poisson_plugin=curves.q_poisson_plugin[mask],
        rho_poisson_plugin=curves.rho_poisson_plugin[mask],
        lr_factor_standard=curves.lr_factor_standard[mask],
        valid=curves.valid[mask],
        negative_first_moment_square=curves.negative_first_moment_square[mask],
        negative_second_moment=curves.negative_second_moment[mask],
    )


def _interpolate_curves(
    curves: PoissonPluginCurves, candidates: torch.Tensor
) -> PoissonPluginCurves:
    """Linearly interpolate moments for stabilization-generated thresholds."""

    source_c = curves.candidates
    target_c = candidates.to(device=source_c.device, dtype=source_c.dtype)
    first_values = []
    square_values = []
    second_values = []
    for target in target_c:
        exact_mask = torch.isclose(source_c, target, rtol=1e-12, atol=1e-14)
        if bool(exact_mask.any().item()):
            index = int(torch.nonzero(exact_mask, as_tuple=False)[0].item())
            first_values.append(curves.first_moment[index])
            square_values.append(curves.first_moment_square[index])
            second_values.append(curves.second_moment[index])
            continue
        upper = int(torch.searchsorted(source_c, target).item())
        if upper <= 0 or upper >= int(source_c.numel()):
            first_values.append(torch.full_like(target, float("nan")))
            square_values.append(torch.full_like(target, float("nan")))
            second_values.append(torch.full_like(target, float("nan")))
            continue
        lower = upper - 1
        weight = (target - source_c[lower]) / (
            source_c[upper] - source_c[lower]
        )
        first_values.append(
            curves.first_moment[lower]
            + weight * (curves.first_moment[upper] - curves.first_moment[lower])
        )
        square_values.append(
            curves.first_moment_square[lower]
            + weight
            * (
                curves.first_moment_square[upper]
                - curves.first_moment_square[lower]
            )
        )
        second_values.append(
            curves.second_moment[lower]
            + weight * (curves.second_moment[upper] - curves.second_moment[lower])
        )
    return poisson_plugin_from_estimated_moments(
        torch.stack(first_values),
        torch.stack(second_values),
        target_c,
        expected_batch_size=curves.expected_batch_size,
        sampling_probability=curves.sampling_probability,
        noise_multiplier=curves.noise_multiplier,
        semantics=f"{curves.semantics}:linear_moment_interpolation",
        source_batch_size=curves.source_batch_size,
        first_moment_square=torch.stack(square_values),
        first_moment_square_semantics=(
            f"{curves.first_moment_square_semantics}:linear_interpolation"
        ),
    )


def _stabilize_positive(
    current: float,
    target: float,
    *,
    minimum: float,
    maximum: float,
    log_ema_rate: float,
    max_relative_change: Optional[float],
) -> Tuple[float, bool]:
    projected = max(minimum, min(maximum, target))
    if log_ema_rate == 0.0:
        value = current
    else:
        value = math.exp(
            (1.0 - log_ema_rate) * math.log(current)
            + log_ema_rate * math.log(projected)
        )
    if max_relative_change is not None:
        factor = 1.0 + max_relative_change
        value = max(current / factor, min(current * factor, value))
    value = max(minimum, min(maximum, value))
    changed = not math.isclose(value, target, rel_tol=1e-12, abs_tol=1e-15)
    return float(value), changed


def _stabilize_eta(
    current: float,
    target: float,
    config: CetaControllerConfig,
) -> Tuple[float, bool]:
    if target < 0.0 or not math.isfinite(target):
        raise ValueError("eta target must be finite and non-negative")
    if target == 0.0:
        value = config.eta_min
        return float(value), not math.isclose(value, target)
    projected = max(config.eta_min, min(config.eta_max, target))
    if projected == 0.0:
        return 0.0, not math.isclose(target, 0.0)
    value, changed = _stabilize_positive(
        current,
        projected,
        minimum=max(config.eta_min, torch.finfo(torch.float64).tiny),
        maximum=config.eta_max,
        log_ema_rate=config.eta_log_ema_rate,
        max_relative_change=config.eta_max_relative_change,
    )
    if config.eta_min == 0.0:
        value = max(0.0, value)
    return value, changed or not math.isclose(
        projected, target, rel_tol=1e-12, abs_tol=1e-15
    )


def _unique_sorted(values: Sequence[float]) -> Tuple[float, ...]:
    unique = []
    for value in sorted(float(item) for item in values):
        if not unique or not math.isclose(
            value, unique[-1], rel_tol=1e-12, abs_tol=1e-14
        ):
            unique.append(value)
    return tuple(unique)


def _index_for_threshold(candidates: torch.Tensor, threshold: float) -> int:
    tolerance = (
        64.0
        * torch.finfo(candidates.dtype).eps
        * max(1.0, abs(float(threshold)))
    )
    match = torch.isclose(
        candidates,
        torch.tensor(
            threshold, dtype=candidates.dtype, device=candidates.device
        ),
        rtol=64.0 * torch.finfo(candidates.dtype).eps,
        atol=tolerance,
    )
    if not bool(match.any().item()):
        raise ValueError("current clipping threshold is absent from moment grid")
    return int(torch.nonzero(match, as_tuple=False)[0].item())


def _joint_log_movement(
    candidate_c: float,
    candidate_eta: float,
    current_c: float,
    current_eta: float,
) -> float:
    """Dimensionless trust-region distance used only for deterministic ties."""

    if candidate_c <= 0.0 or current_c <= 0.0:
        return float("inf")
    c_distance = math.log(candidate_c / current_c)
    if candidate_eta == current_eta == 0.0:
        eta_distance = 0.0
    elif candidate_eta <= 0.0 or current_eta <= 0.0:
        return float("inf")
    else:
        eta_distance = math.log(candidate_eta / current_eta)
    return math.hypot(c_distance, eta_distance)


@dataclass(frozen=True)
class PolicySelection:
    """One unrestricted or Signed-visible coupled-control proposal."""

    scope: str
    valid: bool
    fallback_reason: Optional[str]
    current_c: float
    current_eta: float
    descent_sign_reference: Optional[float]
    anchor_first_moment: Optional[float]
    anchor_q: Optional[float]
    anchor_lr_factor: Optional[float]
    rolling_kappa: Optional[float]
    requested_curves: PoissonPluginCurves
    requested_sign_valid: torch.Tensor
    unconstrained_rho_threshold: Optional[float]
    target_to_feasible_c: Tuple[Tuple[float, float], ...]
    feasible_curves: PoissonPluginCurves
    feasible_sign_valid: torch.Tensor
    unconstrained_eta: torch.Tensor
    stabilized_eta: torch.Tensor
    local_surrogate_j: torch.Tensor
    normalized_regret: torch.Tensor
    near_tie_mask: torch.Tensor
    objective_scale: Optional[float]
    objective_relative_range: Optional[float]
    best_vs_second_relative_gap: Optional[float]
    flat_objective: bool
    relative_tie_tolerance: float
    min_relative_improvement: float
    flat_objective_tolerance: float
    exact_min_index: Optional[int]
    exact_min_c: Optional[float]
    current_index: Optional[int]
    relative_improvement_over_current: Optional[float]
    deadband_applied: bool
    selection_reason: str
    selected_index: Optional[int]
    selected_c: float
    selected_eta: float
    selected_at_right_boundary: bool
    c_stabilization_active: bool
    selected_eta_stabilized_or_bounded: bool
    selected_c_at_lower_bound: bool
    selected_c_at_upper_bound: bool
    selected_eta_at_lower_bound: bool
    selected_eta_at_upper_bound: bool

    def as_log_dict(self) -> Dict[str, Any]:
        return _json_safe(
            {
                "scope": self.scope,
                "valid": self.valid,
                "fallback_reason": self.fallback_reason,
                "current_C": self.current_c,
                "current_eta": self.current_eta,
                "descent_sign_reference": self.descent_sign_reference,
                "anchor_first_moment": self.anchor_first_moment,
                "anchor_Q_poisson_plugin": self.anchor_q,
                "anchor_lr_factor": self.anchor_lr_factor,
                "rolling_kappa": self.rolling_kappa,
                "requested": self.requested_curves.as_log_dict(),
                "requested_sign_valid": self.requested_sign_valid,
                "unconstrained_rho_threshold": self.unconstrained_rho_threshold,
                "target_to_feasible_C": [
                    {"target_C": target, "feasible_C": feasible}
                    for target, feasible in self.target_to_feasible_c
                ],
                "feasible": self.feasible_curves.as_log_dict(),
                "feasible_sign_valid": self.feasible_sign_valid,
                "unconstrained_eta": self.unconstrained_eta,
                "stabilized_eta": self.stabilized_eta,
                "local_surrogate_J": self.local_surrogate_j,
                "surrogate_formula": "-kappa*A*eta + 0.5*Q*eta^2",
                "objective_normalization": (
                    "J_regret / max(abs(J_min), abs(J_current)); "
                    "dimensionless"
                ),
                "normalized_regret": self.normalized_regret,
                "near_tie_mask": self.near_tie_mask,
                "objective_scale": self.objective_scale,
                "objective_relative_range": self.objective_relative_range,
                "best_vs_second_relative_gap": (
                    self.best_vs_second_relative_gap
                ),
                "flat_objective": self.flat_objective,
                "relative_tie_tolerance": self.relative_tie_tolerance,
                "min_relative_improvement": self.min_relative_improvement,
                "flat_objective_tolerance": (
                    self.flat_objective_tolerance
                ),
                "exact_min_index": self.exact_min_index,
                "exact_min_C": self.exact_min_c,
                "current_index": self.current_index,
                "relative_improvement_over_current": (
                    self.relative_improvement_over_current
                ),
                "deadband_applied": self.deadband_applied,
                "selection_reason": self.selection_reason,
                "tie_break_policy": (
                    "prefer_current_pair_then_minimum_joint_log_movement"
                ),
                "selected_index": self.selected_index,
                "selected_C": self.selected_c,
                "selected_eta": self.selected_eta,
                "selected_at_right_boundary": self.selected_at_right_boundary,
                "c_stabilization_active": self.c_stabilization_active,
                "selected_eta_stabilized_or_bounded": (
                    self.selected_eta_stabilized_or_bounded
                ),
                "selected_C_at_lower_bound": self.selected_c_at_lower_bound,
                "selected_C_at_upper_bound": self.selected_c_at_upper_bound,
                "selected_eta_at_lower_bound": self.selected_eta_at_lower_bound,
                "selected_eta_at_upper_bound": self.selected_eta_at_upper_bound,
            }
        )


def _invalid_selection(
    *,
    scope: str,
    reason: str,
    current_c: float,
    current_eta: float,
    descent_sign_reference: Optional[float],
    requested: PoissonPluginCurves,
    requested_sign_valid: torch.Tensor,
    unconstrained_rho_threshold: Optional[float],
    mapping: Tuple[Tuple[float, float], ...],
    feasible: PoissonPluginCurves,
    feasible_sign_valid: torch.Tensor,
    anchor_first: Optional[float],
    anchor_q: Optional[float],
    anchor_factor: Optional[float],
    kappa: Optional[float],
    config: CetaControllerConfig,
) -> PolicySelection:
    nan = torch.full_like(feasible.candidates, float("nan"))
    false = torch.zeros_like(feasible.candidates, dtype=torch.bool)
    return PolicySelection(
        scope=scope,
        valid=False,
        fallback_reason=reason,
        current_c=current_c,
        current_eta=current_eta,
        descent_sign_reference=descent_sign_reference,
        anchor_first_moment=anchor_first,
        anchor_q=anchor_q,
        anchor_lr_factor=anchor_factor,
        rolling_kappa=kappa,
        requested_curves=requested,
        requested_sign_valid=requested_sign_valid,
        unconstrained_rho_threshold=unconstrained_rho_threshold,
        target_to_feasible_c=mapping,
        feasible_curves=feasible,
        feasible_sign_valid=feasible_sign_valid,
        unconstrained_eta=nan,
        stabilized_eta=nan.clone(),
        local_surrogate_j=nan.clone(),
        normalized_regret=nan.clone(),
        near_tie_mask=false,
        objective_scale=None,
        objective_relative_range=None,
        best_vs_second_relative_gap=None,
        flat_objective=False,
        relative_tie_tolerance=config.tie_tolerance,
        min_relative_improvement=config.min_relative_improvement,
        flat_objective_tolerance=config.flat_objective_tolerance,
        exact_min_index=None,
        exact_min_c=None,
        current_index=None,
        relative_improvement_over_current=None,
        deadband_applied=False,
        selection_reason=f"fallback:{reason}",
        selected_index=None,
        selected_c=current_c,
        selected_eta=current_eta,
        selected_at_right_boundary=False,
        c_stabilization_active=any(
            not math.isclose(target, actual, rel_tol=1e-12, abs_tol=1e-14)
            for target, actual in mapping
        ),
        selected_eta_stabilized_or_bounded=False,
        selected_c_at_lower_bound=False,
        selected_c_at_upper_bound=False,
        selected_eta_at_lower_bound=False,
        selected_eta_at_upper_bound=False,
    )


def select_ceta_policy(
    curves: PoissonPluginCurves,
    *,
    current_c: float,
    current_eta: float,
    config: CetaControllerConfig,
    scope: str,
    descent_sign_reference: Optional[float] = None,
    moment_evaluator: Optional[MomentEvaluator] = None,
) -> PolicySelection:
    """Select a stabilized, bound-aware pair from estimated moment curves.

    ``scope='visible'`` restricts proposals to ``C <= current_c``, matching the
    current Signed-SlaClip observation window.  The unrestricted result is the
    raw-oracle upper bound.  A caller with exact raw scales may provide
    ``moment_evaluator`` so moments at stabilization-generated thresholds are
    recomputed exactly; otherwise moment interpolation is explicitly labelled.
    """

    if not isinstance(curves, PoissonPluginCurves):
        raise TypeError("curves must be PoissonPluginCurves")
    if not isinstance(config, CetaControllerConfig):
        raise TypeError("config must be CetaControllerConfig")
    if scope not in _LIVE_SCOPES:
        raise ValueError(f"scope must be one of {sorted(_LIVE_SCOPES)}")
    clip = _positive("current_c", current_c)
    eta = _nonnegative("current_eta", current_eta)
    if not config.c_min <= clip <= config.c_max:
        raise ValueError("current_c lies outside controller bounds")
    if not config.eta_min <= eta <= config.eta_max:
        raise ValueError("current_eta lies outside controller bounds")
    if moment_evaluator is not None and not callable(moment_evaluator):
        raise TypeError("moment_evaluator must be callable or None")

    _index_for_threshold(curves.candidates, clip)
    if scope == "visible":
        # Policy near-tie tolerance has objective units only; it must never
        # enlarge the Signed observation domain beyond C_t.  Permit solely
        # dtype-level roundoff around the explicitly included anchor.
        visibility_rtol = 64.0 * torch.finfo(curves.candidates.dtype).eps
        mask = curves.candidates <= clip * (1.0 + visibility_rtol)
    else:
        mask = torch.ones_like(curves.candidates, dtype=torch.bool)
    requested = _subset_curves(curves, mask)
    if requested.candidates.numel() == 0:
        raise ValueError("policy scope has no candidate threshold")
    requested_anchor_index = _index_for_threshold(requested.candidates, clip)

    anchor_first = float(requested.first_moment[requested_anchor_index].item())
    anchor_q = float(requested.q_poisson_plugin[requested_anchor_index].item())
    anchor_factor = float(
        requested.lr_factor_standard[requested_anchor_index].item()
    )
    reference = (
        anchor_first
        if descent_sign_reference is None
        else _finite("descent_sign_reference", descent_sign_reference)
    )
    requested_sign_valid = (
        requested.valid
        & (requested.first_moment.abs() > config.weak_signal_tolerance)
        & (
            requested.first_moment
            * torch.tensor(
                reference,
                dtype=requested.first_moment.dtype,
                device=requested.first_moment.device,
            )
            > 0.0
        )
    )
    requested_rho = torch.where(
        requested_sign_valid,
        requested.rho_poisson_plugin,
        torch.full_like(requested.rho_poisson_plugin, float("nan")),
    )
    finite_requested_rho = torch.isfinite(requested_rho)
    if bool(finite_requested_rho.any().item()):
        rho_index = int(
            torch.argmax(
                torch.where(
                    finite_requested_rho,
                    requested_rho,
                    torch.full_like(requested_rho, -float("inf")),
                )
            ).item()
        )
        rho_threshold: Optional[float] = float(
            requested.candidates[rho_index].item()
        )
    else:
        rho_threshold = None

    mapping_values = []
    for target_tensor in requested.candidates:
        target = float(target_tensor.item())
        feasible_c, _ = _stabilize_positive(
            clip,
            target,
            minimum=config.c_min,
            maximum=config.c_max,
            log_ema_rate=config.c_log_ema_rate,
            max_relative_change=config.c_max_relative_change,
        )
        mapping_values.append((target, feasible_c))
    feasible_values = _unique_sorted([pair[1] for pair in mapping_values])
    feasible_tensor = torch.tensor(
        feasible_values,
        dtype=curves.candidates.dtype,
        device=curves.candidates.device,
    )
    feasible = (
        _interpolate_curves(curves, feasible_tensor)
        if moment_evaluator is None
        else moment_evaluator(feasible_tensor)
    )
    if not isinstance(feasible, PoissonPluginCurves):
        raise TypeError("moment_evaluator must return PoissonPluginCurves")
    if feasible.candidates.shape != feasible_tensor.shape or not bool(
        torch.isclose(
            feasible.candidates,
            feasible_tensor.to(feasible.candidates),
            rtol=1e-12,
            atol=1e-14,
        ).all().item()
    ):
        raise ValueError(
            "moment_evaluator must preserve the requested feasible candidate grid"
        )
    _index_for_threshold(feasible.candidates, clip)
    feasible_sign_valid = (
        feasible.valid
        & (feasible.first_moment.abs() > config.weak_signal_tolerance)
        & (
            feasible.first_moment
            * torch.tensor(
                reference,
                dtype=feasible.first_moment.dtype,
                device=feasible.first_moment.device,
            )
            > 0.0
        )
        & (
            feasible.first_moment
            * torch.tensor(
                anchor_first,
                dtype=feasible.first_moment.dtype,
                device=feasible.first_moment.device,
            )
            > 0.0
        )
    )

    anchor_valid = (
        bool(requested.valid[requested_anchor_index].item())
        and math.isfinite(reference)
        and abs(reference) > config.weak_signal_tolerance
        and math.isfinite(anchor_first)
        and abs(anchor_first) > config.weak_signal_tolerance
        and math.isfinite(anchor_q)
        and anchor_q > config.denominator_tolerance
        and math.isfinite(anchor_factor)
        and abs(anchor_factor) > config.denominator_tolerance
        and eta > 0.0
    )
    if not anchor_valid:
        return _invalid_selection(
            scope=scope,
            reason="weak_or_invalid_rolling_anchor",
            current_c=clip,
            current_eta=eta,
            descent_sign_reference=reference,
            requested=requested,
            requested_sign_valid=requested_sign_valid,
            unconstrained_rho_threshold=rho_threshold,
            mapping=tuple(mapping_values),
            feasible=feasible,
            feasible_sign_valid=feasible_sign_valid,
            anchor_first=anchor_first,
            anchor_q=anchor_q,
            anchor_factor=anchor_factor,
            kappa=None,
            config=config,
        )

    # All policy arithmetic is deliberately performed in float64.  J is
    # commonly O(1e-10) or smaller in real runs, so carrying the model dtype
    # into policy selection can make a numerically flat surface determine the
    # control trajectory.
    first64 = feasible.first_moment.to(dtype=torch.float64)
    q64 = feasible.q_poisson_plugin.to(dtype=torch.float64)
    factor64 = feasible.lr_factor_standard.to(dtype=torch.float64)
    kappa = eta / anchor_factor
    unconstrained_eta = kappa * factor64
    valid = (
        feasible_sign_valid
        & torch.isfinite(unconstrained_eta)
        & (unconstrained_eta >= 0.0)
    )
    stabilized_values = []
    eta_changed = []
    proposal_mode = "joint" if config.mode == "fixed" else config.mode
    for index in range(int(feasible.candidates.numel())):
        if not bool(valid[index].item()):
            stabilized_values.append(float("nan"))
            eta_changed.append(False)
            continue
        eta_target = float(unconstrained_eta[index].item())
        if proposal_mode == "c_only":
            stabilized_values.append(eta)
            eta_changed.append(
                not math.isclose(eta, eta_target, rel_tol=1e-12, abs_tol=1e-15)
            )
        else:
            stabilized, changed = _stabilize_eta(eta, eta_target, config)
            stabilized_values.append(stabilized)
            eta_changed.append(changed)
    stabilized_eta = torch.tensor(
        stabilized_values,
        dtype=torch.float64,
        device=feasible.candidates.device,
    )
    surrogate = (
        -kappa * first64 * stabilized_eta
        + 0.5 * q64 * stabilized_eta.square()
    )
    surrogate = torch.where(
        valid & torch.isfinite(stabilized_eta) & torch.isfinite(surrogate),
        surrogate,
        torch.full_like(surrogate, float("nan")),
    )
    finite = torch.isfinite(surrogate)
    if not bool(finite.any().item()):
        return _invalid_selection(
            scope=scope,
            reason="no_sign_valid_finite_candidate",
            current_c=clip,
            current_eta=eta,
            descent_sign_reference=reference,
            requested=requested,
            requested_sign_valid=requested_sign_valid,
            unconstrained_rho_threshold=rho_threshold,
            mapping=tuple(mapping_values),
            feasible=feasible,
            feasible_sign_valid=feasible_sign_valid,
            anchor_first=anchor_first,
            anchor_q=anchor_q,
            anchor_factor=anchor_factor,
            kappa=kappa,
            config=config,
        )

    finite_indices = torch.nonzero(finite, as_tuple=False).view(-1)
    exact_min_index = int(
        torch.argmin(
            torch.where(
                finite,
                surrogate,
                torch.full_like(surrogate, float("inf")),
            )
        ).item()
    )
    minimum = float(surrogate[exact_min_index].item())
    maximum = float(surrogate[finite].max().item())
    current_index = _index_for_threshold(feasible.candidates, clip)
    current_is_finite = bool(finite[current_index].item())
    current_absolute = (
        abs(float(surrogate[current_index].item()))
        if current_is_finite
        else float(surrogate[finite].abs().max().item())
    )
    objective_scale = max(
        abs(minimum),
        current_absolute,
        torch.finfo(torch.float64).tiny,
    )
    normalized_regret = torch.where(
        finite,
        (surrogate - minimum) / objective_scale,
        torch.full_like(surrogate, float("nan")),
    )
    near = finite & (normalized_regret <= config.tie_tolerance)

    relative_range = max(0.0, (maximum - minimum) / objective_scale)
    finite_sorted = torch.sort(surrogate[finite]).values
    if finite_sorted.numel() >= 2:
        second_gap = max(
            0.0,
            float((finite_sorted[1] - finite_sorted[0]).item())
            / objective_scale,
        )
        flat_objective = second_gap <= config.flat_objective_tolerance
    else:
        second_gap = None
        flat_objective = False

    near_indices = [
        int(index.item())
        for index in finite_indices
        if bool(near[index].item())
    ]
    if not near_indices:
        # This is only possible through a non-finite tolerance calculation,
        # which validation should rule out.  Keeping the exact minimum makes
        # the fallback deterministic and fail-safe.
        near_indices = [exact_min_index]

    current_pair_in_near = current_index in near_indices and math.isclose(
        float(stabilized_eta[current_index].item()),
        eta,
        rel_tol=64.0 * torch.finfo(torch.float64).eps,
        abs_tol=64.0 * torch.finfo(torch.float64).eps * max(1.0, eta),
    )
    if len(near_indices) == 1:
        selected_index = near_indices[0]
        selection_reason = (
            "exact_minimum_current_pair"
            if selected_index == current_index and current_pair_in_near
            else "exact_minimum"
        )
    elif current_pair_in_near:
        selected_index = current_index
        selection_reason = "near_tie_current_pair"
    else:
        selected_index = min(
            near_indices,
            key=lambda index: (
                _joint_log_movement(
                    float(feasible.candidates[index].item()),
                    float(stabilized_eta[index].item()),
                    clip,
                    eta,
                ),
                float(normalized_regret[index].item()),
                index,
            ),
        )
        selection_reason = "near_tie_minimum_joint_log_movement"

    relative_improvement = None
    deadband_applied = False
    if current_is_finite:
        current_j = float(surrogate[current_index].item())
        relative_improvement = max(
            0.0,
            (current_j - minimum) / objective_scale,
        )
        if (
            selected_index != current_index
            and relative_improvement < config.min_relative_improvement
        ):
            selected_index = current_index
            deadband_applied = True
            selection_reason = "minimum_relative_improvement_deadband"

    if selected_index == current_index:
        # The deadband and near-tie policies mean "hold", not merely "select
        # the numerically reconstructed anchor".  Preserve the exact runtime
        # values so checkpoint/restart and equality-based regressions remain
        # deterministic.
        selected_c = clip
        selected_eta = eta
    else:
        selected_c = float(feasible.candidates[selected_index].item())
        selected_eta = float(stabilized_eta[selected_index].item())
    right_index = int(torch.nonzero(finite, as_tuple=False)[-1].item())
    return PolicySelection(
        scope=scope,
        valid=True,
        fallback_reason=None,
        current_c=clip,
        current_eta=eta,
        descent_sign_reference=reference,
        anchor_first_moment=anchor_first,
        anchor_q=anchor_q,
        anchor_lr_factor=anchor_factor,
        rolling_kappa=float(kappa),
        requested_curves=requested,
        requested_sign_valid=requested_sign_valid,
        unconstrained_rho_threshold=rho_threshold,
        target_to_feasible_c=tuple(mapping_values),
        feasible_curves=feasible,
        feasible_sign_valid=feasible_sign_valid,
        unconstrained_eta=unconstrained_eta,
        stabilized_eta=stabilized_eta,
        local_surrogate_j=surrogate,
        normalized_regret=normalized_regret,
        near_tie_mask=near,
        objective_scale=objective_scale,
        objective_relative_range=relative_range,
        best_vs_second_relative_gap=second_gap,
        flat_objective=flat_objective,
        relative_tie_tolerance=config.tie_tolerance,
        min_relative_improvement=config.min_relative_improvement,
        flat_objective_tolerance=config.flat_objective_tolerance,
        exact_min_index=exact_min_index,
        exact_min_c=float(feasible.candidates[exact_min_index].item()),
        current_index=current_index,
        relative_improvement_over_current=relative_improvement,
        deadband_applied=deadband_applied,
        selection_reason=selection_reason,
        selected_index=selected_index,
        selected_c=selected_c,
        selected_eta=selected_eta,
        selected_at_right_boundary=selected_index == right_index,
        c_stabilization_active=any(
            not math.isclose(target, actual, rel_tol=1e-12, abs_tol=1e-14)
            for target, actual in mapping_values
        ),
        selected_eta_stabilized_or_bounded=bool(eta_changed[selected_index]),
        selected_c_at_lower_bound=math.isclose(
            selected_c, config.c_min, rel_tol=1e-12, abs_tol=1e-14
        ),
        selected_c_at_upper_bound=math.isclose(
            selected_c, config.c_max, rel_tol=1e-12, abs_tol=1e-14
        ),
        selected_eta_at_lower_bound=math.isclose(
            selected_eta, config.eta_min, rel_tol=1e-12, abs_tol=1e-15
        ),
        selected_eta_at_upper_bound=math.isclose(
            selected_eta, config.eta_max, rel_tol=1e-12, abs_tol=1e-15
        ),
    )


@dataclass(frozen=True)
class CetaObservation:
    """One source-step observation and its strictly lag-one target."""

    source_step: int
    target_step: int
    used_control: CetaControl
    target_control: CetaControl
    realized_batch_size: int
    expected_batch_size: Optional[float]
    sampling_probability: Optional[float]
    noise_multiplier: Optional[float]
    raw_unclipped_mean: Optional[float]
    unrestricted: Optional[PolicySelection]
    visible: Optional[PolicySelection]
    live_scope: str
    mode: str
    live_selection_valid: bool
    fallback: bool
    fallback_reason: Optional[str]
    scheduled_hold: bool
    scheduled_hold_reason: Optional[str]
    empty_batch: bool

    def as_log_dict(self) -> Dict[str, Any]:
        result = {
            "schema_version": 1,
            "privacy_classification": (
                "NON_PRIVATE_RAW_SCALE_ORACLE_INVALIDATES_DP_CLAIM"
            ),
            "causal_semantics": "stats_at_source_step_t_select_target_step_t_plus_1",
            "source_step": self.source_step,
            "target_step": self.target_step,
            "used_control": self.used_control.as_log_dict(),
            "target_control": self.target_control.as_log_dict(),
            "realized_batch_size": self.realized_batch_size,
            "expected_batch_size_B0": self.expected_batch_size,
            "sampling_probability_q": self.sampling_probability,
            "noise_multiplier": self.noise_multiplier,
            "raw_unclipped_mean": self.raw_unclipped_mean,
            "unrestricted": (
                None if self.unrestricted is None else self.unrestricted.as_log_dict()
            ),
            "visible": None if self.visible is None else self.visible.as_log_dict(),
            "live_scope": self.live_scope,
            "mode": self.mode,
            "live_selection_valid": self.live_selection_valid,
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
            "scheduled_hold": self.scheduled_hold,
            "scheduled_hold_reason": self.scheduled_hold_reason,
            "empty_batch": self.empty_batch,
        }
        safe = _json_safe(result)
        json.dumps(safe, allow_nan=False)
        return safe


class OracleCetaController:
    """Checkpointable strict lag-one raw-oracle controller."""

    def __init__(self, config: CetaControllerConfig) -> None:
        if not isinstance(config, CetaControllerConfig):
            raise TypeError("config must be CetaControllerConfig")
        self.config = config
        self._next_step = 0
        self._current_c = config.initial_c
        self._current_eta = config.initial_eta
        self._schedule_origin_step = 0
        self._observation_count = 0
        self._fallback_count = 0
        self._last_observation: Optional[Dict[str, Any]] = None

    @property
    def next_step(self) -> int:
        return self._next_step

    def control_for_step(self, step: int) -> CetaControl:
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("step must be an integer")
        if step != self._next_step:
            raise ValueError(
                f"controller expects step {self._next_step}, received step {step}"
            )
        return CetaControl(step, self._current_c, self._current_eta)

    def reset_control_at_step(self, step: int) -> Tuple[CetaControl, CetaControl]:
        """Discard the pending pair and reinstall the configured period anchor.

        No moments, Gaussian state, or accountant state are touched.  Global
        source/target labels remain strict lag-one; scheduling alone restarts
        from local period step zero.
        """

        discarded = self.control_for_step(step)
        self._current_c = self.config.initial_c
        self._current_eta = self.config.initial_eta
        self._schedule_origin_step = step
        return discarded, self.control_for_step(step)

    def _candidate_grid(
        self, current_c: float, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        values = [current_c]
        values.extend(current_c * value for value in self.config.candidate_multipliers)
        values.extend(self.config.absolute_candidates)
        bounded = [
            max(self.config.c_min, min(self.config.c_max, float(value)))
            for value in values
        ]
        return torch.tensor(
            _unique_sorted(bounded),
            dtype=dtype,
            device=device,
        )

    def _advance(self, observation: CetaObservation) -> CetaObservation:
        if observation.source_step != self._next_step:
            raise RuntimeError("observation source step does not match controller")
        if observation.target_step != self._next_step + 1:
            raise RuntimeError("observation target is not strictly lag-one")
        self._current_c = float(observation.target_control.clipping_threshold)
        self._current_eta = float(observation.target_control.learning_rate)
        self._next_step += 1
        self._observation_count += 1
        if observation.fallback:
            self._fallback_count += 1
        self._last_observation = observation.as_log_dict()
        return observation

    def _scheduled_update_for_target(
        self, target_step: int
    ) -> Tuple[bool, Optional[str]]:
        """Return whether stats at ``target_step - 1`` may update its pair.

        A warm-up of ``W`` keeps optimizer steps ``0, ..., W-1`` fixed, so
        the first eligible lag-one target is step ``W``.  Subsequent targets
        are eligible every ``update_frequency`` steps.
        """

        local_target_step = target_step - self._schedule_origin_step
        if local_target_step < self.config.warmup_steps:
            return False, "warmup"
        if (
            local_target_step - self.config.warmup_steps
        ) % self.config.update_frequency != 0:
            return False, "update_frequency"
        return True, None

    def observe(
        self,
        step: int,
        scales: torch.Tensor,
        *,
        expected_batch_size: float,
        sampling_probability: float,
        noise_multiplier: float,
    ) -> CetaObservation:
        """Observe raw scales at ``step`` and install only the ``step+1`` pair."""

        used = self.control_for_step(step)
        batch0 = _positive("expected_batch_size", expected_batch_size)
        probability = _finite("sampling_probability", sampling_probability)
        if not 0.0 < probability <= 1.0:
            raise ValueError("sampling_probability must lie in (0, 1]")
        sigma = _nonnegative("noise_multiplier", noise_multiplier)
        if not isinstance(scales, torch.Tensor):
            raise TypeError("scales must be a torch.Tensor")
        if scales.ndim != 1:
            raise ValueError("scales must be one-dimensional")
        if scales.numel() == 0:
            return self._observe_invalid(
                step,
                used,
                reason="empty_poisson_batch",
                realized_batch_size=0,
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
            )
        if not scales.is_floating_point():
            raise TypeError("scales must use a floating dtype")
        if not bool(torch.isfinite(scales).all().item()):
            return self._observe_invalid(
                step,
                used,
                reason="non_finite_raw_scales",
                realized_batch_size=int(scales.numel()),
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
            )

        work = scales.detach().to(dtype=torch.float64)
        candidates = self._candidate_grid(
            used.clipping_threshold,
            dtype=work.dtype,
            device=work.device,
        )
        curves = poisson_plugin_from_raw_scales(
            work,
            candidates,
            expected_batch_size=batch0,
            sampling_probability=probability,
            noise_multiplier=sigma,
            denominator_tolerance=self.config.denominator_tolerance,
        )

        def exact_evaluator(values: torch.Tensor) -> PoissonPluginCurves:
            return poisson_plugin_from_raw_scales(
                work,
                values,
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
                denominator_tolerance=self.config.denominator_tolerance,
            )

        raw_mean = float(work.to(torch.float64).mean().item())
        unrestricted = select_ceta_policy(
            curves,
            current_c=used.clipping_threshold,
            current_eta=used.learning_rate,
            config=self.config,
            scope="unrestricted",
            descent_sign_reference=raw_mean,
            moment_evaluator=exact_evaluator,
        )
        visible = select_ceta_policy(
            curves,
            current_c=used.clipping_threshold,
            current_eta=used.learning_rate,
            config=self.config,
            scope="visible",
            descent_sign_reference=raw_mean,
            moment_evaluator=exact_evaluator,
        )
        live = unrestricted if self.config.live_scope == "unrestricted" else visible
        fallback = not live.valid
        fallback_reason = live.fallback_reason
        scheduled_update, scheduled_hold_reason = (
            self._scheduled_update_for_target(step + 1)
        )
        if self.config.mode == "fixed":
            target_c = self.config.initial_c
            target_eta = self.config.initial_eta
            scheduled_hold = True
            scheduled_hold_reason = "fixed_mode"
        elif fallback:
            target_c = used.clipping_threshold
            target_eta = (
                0.0
                if self.config.weak_signal_policy == "zero_eta"
                and self.config.eta_min == 0.0
                else used.learning_rate
            )
            scheduled_hold = not scheduled_update
        elif not scheduled_update:
            target_c = used.clipping_threshold
            target_eta = used.learning_rate
            scheduled_hold = True
        else:
            target_c = (
                used.clipping_threshold
                if self.config.mode == "eta_only"
                else live.selected_c
            )
            target_eta = (
                self.config.initial_eta
                if self.config.mode == "c_only"
                else live.selected_eta
            )
            scheduled_hold = False
        target = CetaControl(step + 1, target_c, target_eta)
        observation = CetaObservation(
            source_step=step,
            target_step=step + 1,
            used_control=used,
            target_control=target,
            realized_batch_size=int(work.numel()),
            expected_batch_size=batch0,
            sampling_probability=probability,
            noise_multiplier=sigma,
            raw_unclipped_mean=raw_mean,
            unrestricted=unrestricted,
            visible=visible,
            live_scope=self.config.live_scope,
            mode=self.config.mode,
            live_selection_valid=live.valid,
            fallback=fallback,
            fallback_reason=fallback_reason,
            scheduled_hold=scheduled_hold,
            scheduled_hold_reason=(
                scheduled_hold_reason if scheduled_hold else None
            ),
            empty_batch=False,
        )
        return self._advance(observation)

    def _observe_invalid(
        self,
        step: int,
        used: CetaControl,
        *,
        reason: str,
        realized_batch_size: int,
        expected_batch_size: Optional[float],
        sampling_probability: Optional[float],
        noise_multiplier: Optional[float],
    ) -> CetaObservation:
        scheduled_update, scheduled_hold_reason = (
            self._scheduled_update_for_target(step + 1)
        )
        scheduled_hold = not scheduled_update
        if self.config.mode == "fixed":
            scheduled_hold = True
            scheduled_hold_reason = "fixed_mode"
        target_eta = (
            0.0
            if self.config.mode != "fixed"
            and self.config.weak_signal_policy == "zero_eta"
            and self.config.eta_min == 0.0
            else (
                self.config.initial_eta
                if self.config.mode == "fixed"
                else used.learning_rate
            )
        )
        target_c = (
            self.config.initial_c
            if self.config.mode == "fixed"
            else used.clipping_threshold
        )
        observation = CetaObservation(
            source_step=step,
            target_step=step + 1,
            used_control=used,
            target_control=CetaControl(step + 1, target_c, target_eta),
            realized_batch_size=realized_batch_size,
            expected_batch_size=(
                None
                if expected_batch_size is None
                else float(expected_batch_size)
            ),
            sampling_probability=(
                None
                if sampling_probability is None
                else float(sampling_probability)
            ),
            noise_multiplier=(
                None if noise_multiplier is None else float(noise_multiplier)
            ),
            raw_unclipped_mean=None,
            unrestricted=None,
            visible=None,
            live_scope=self.config.live_scope,
            mode=self.config.mode,
            live_selection_valid=False,
            fallback=True,
            fallback_reason=reason,
            scheduled_hold=scheduled_hold,
            scheduled_hold_reason=(
                scheduled_hold_reason if scheduled_hold else None
            ),
            empty_batch=realized_batch_size == 0,
        )
        return self._advance(observation)

    def observe_empty(
        self, step: int, reason: str = "empty_poisson_batch"
    ) -> CetaObservation:
        """Advance a Poisson-empty source step with a strict lag-one hold."""

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("empty-batch reason must be a nonempty string")
        used = self.control_for_step(step)
        return self._observe_invalid(
            step,
            used,
            reason=reason,
            realized_batch_size=0,
            expected_batch_size=None,
            sampling_probability=None,
            noise_multiplier=None,
        )

    def state_dict(self) -> Dict[str, Any]:
        state = {
            "version": _CONTROLLER_STATE_VERSION,
            "config": self.config.state_dict(),
            "next_step": self._next_step,
            "schedule_origin_step": self._schedule_origin_step,
            "pending_control": {
                "step": self._next_step,
                "C": self._current_c,
                "eta": self._current_eta,
            },
            "observation_count": self._observation_count,
            "fallback_count": self._fallback_count,
            "last_observation": copy.deepcopy(self._last_observation),
        }
        safe = _json_safe(state)
        json.dumps(safe, allow_nan=False)
        return safe

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("controller state must be a mapping")
        saved_version = state.get("version")
        if saved_version != _CONTROLLER_STATE_VERSION:
            if saved_version == 1:
                raise ValueError(
                    "legacy oracle C-eta controller state version 1 used "
                    "absolute-J selector semantics and cannot be resumed by "
                    "the normalized-regret version 2 controller"
                )
            raise ValueError("unsupported oracle C-eta controller state version")
        saved_config = state.get("config")
        if not isinstance(saved_config, Mapping):
            raise ValueError("oracle C-eta controller state lacks configuration")
        if dict(saved_config) != self.config.state_dict():
            raise ValueError("oracle C-eta controller configuration mismatch")
        next_step = state.get("next_step")
        schedule_origin_step = state.get("schedule_origin_step", 0)
        observations = state.get("observation_count")
        fallbacks = state.get("fallback_count")
        if (
            isinstance(next_step, bool)
            or not isinstance(next_step, int)
            or next_step < 0
            or isinstance(schedule_origin_step, bool)
            or not isinstance(schedule_origin_step, int)
            or not 0 <= schedule_origin_step <= next_step
            or isinstance(observations, bool)
            or not isinstance(observations, int)
            or observations != next_step
            or isinstance(fallbacks, bool)
            or not isinstance(fallbacks, int)
            or not 0 <= fallbacks <= observations
        ):
            raise ValueError("invalid controller counters in state")
        pending = state.get("pending_control")
        if not isinstance(pending, Mapping) or pending.get("step") != next_step:
            raise ValueError("state lacks the expected pending control")
        current_c = _positive("pending_control.C", pending.get("C"))
        current_eta = _nonnegative("pending_control.eta", pending.get("eta"))
        if not self.config.c_min <= current_c <= self.config.c_max:
            raise ValueError("pending C lies outside configured bounds")
        if not self.config.eta_min <= current_eta <= self.config.eta_max:
            raise ValueError("pending eta lies outside configured bounds")
        if self.config.mode == "fixed" and (
            current_c != self.config.initial_c
            or current_eta != self.config.initial_eta
        ):
            raise ValueError("fixed-mode pending control differs from initial pair")
        if self.config.mode == "c_only" and current_eta != self.config.initial_eta:
            raise ValueError("C-only pending eta differs from initial_eta")
        if (
            self.config.mode == "eta_only"
            and current_c != self.config.initial_c
        ):
            raise ValueError("eta-only pending C differs from initial_c")
        last = state.get("last_observation")
        if last is not None:
            if not isinstance(last, Mapping):
                raise TypeError("last_observation must be a mapping or None")
            if last.get("target_step") != next_step:
                raise ValueError("last observation target does not match next_step")
            json.dumps(last, allow_nan=False)
        elif next_step != 0:
            raise ValueError("nonzero controller state lacks last_observation")

        self._next_step = next_step
        self._schedule_origin_step = schedule_origin_step
        self._current_c = current_c
        self._current_eta = current_eta
        self._observation_count = observations
        self._fallback_count = fallbacks
        self._last_observation = None if last is None else copy.deepcopy(dict(last))


__all__ = [
    "CetaControl",
    "CetaControllerConfig",
    "CetaObservation",
    "OracleCetaController",
    "PoissonPluginCurves",
    "PolicySelection",
    "poisson_plugin_from_estimated_moments",
    "poisson_plugin_from_raw_scales",
    "select_ceta_policy",
]
