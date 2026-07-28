"""Signed SlaClip sketches and MSE-based clipping control for scalar DP-ZO.

This module contains no privacy accountant.  Its inputs are either per-example
values *before* the Gaussian mechanism (encoding only) or post-processed
coordinates from one joint Gaussian release.  The caller is responsible for
releasing ``[clip_C(delta), s_plus, s_minus]`` as a single vector-valued query.

The controller's default objective is the fixed-i.i.d.-minibatch surrogate with
``B = expected_batch_size``.  This matches the repository's public normalizer
when a future batch has size ``B``.  The Gaussian term always uses the exact
repository convention ``(noise_multiplier * C / expected_batch_size) ** 2``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch


TAIL_MODES = ("absolute", "normalized", "probability_times_conditional")
SELECTION_POLICIES = (
    "minimax_regret",
    "identified_interval_midpoint",
    "robust_interval_midpoint",
    "tail_prior_expected_risk",
)
CANDIDATE_GRIDS = ("bin_boundaries", "dense")


def _finite(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _optional_finite(name: str, value: Optional[Real]) -> Optional[float]:
    if value is None:
        return None
    return _finite(name, value)


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class SignedSlaClipConfig:
    """Configuration for the signed sketch and optional MSE controller.

    Tail bounds are unconditional mean excesses.  Exactly the four fields for
    the selected ``tail_mode`` must be supplied when the controller is enabled.
    Leaving the controller disabled gives a fixed-C signed release.
    """

    enabled: bool = False
    num_bins: int = 40
    cdf_projection: bool = True
    controller_enabled: bool = False
    update_frequency: int = 1
    warmup_steps: int = 0
    tail_mode: str = "normalized"
    m_plus_lower: Optional[float] = None
    m_plus_upper: Optional[float] = None
    m_minus_lower: Optional[float] = None
    m_minus_upper: Optional[float] = None
    alpha_plus_lower: Optional[float] = None
    alpha_plus_upper: Optional[float] = None
    alpha_minus_lower: Optional[float] = None
    alpha_minus_upper: Optional[float] = None
    tail_probability_plus_lower: Optional[float] = None
    tail_probability_plus_upper: Optional[float] = None
    tail_probability_minus_lower: Optional[float] = None
    tail_probability_minus_upper: Optional[float] = None
    conditional_excess_plus_lower: Optional[float] = None
    conditional_excess_plus_upper: Optional[float] = None
    conditional_excess_minus_lower: Optional[float] = None
    conditional_excess_minus_upper: Optional[float] = None
    tail_grid_size: int = 5
    candidate_grid: str = "bin_boundaries"
    dense_grid_size: int = 161
    selection_policy: str = "minimax_regret"
    epsilon: float = 0.1
    relative_epsilon: bool = True
    tail_prior_weights: Optional[Tuple[float, ...]] = None
    ema_rate: float = 0.2
    min_c: float = 1e-6
    max_c: float = 1e12
    max_relative_change: Optional[float] = 0.25
    expand_if_censored: bool = False
    expansion_factor: float = 1.25
    expansion_patience: int = 2
    oracle_debug: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be bool")
        if not isinstance(self.cdf_projection, bool):
            raise TypeError("cdf_projection must be bool")
        if not isinstance(self.controller_enabled, bool):
            raise TypeError("controller_enabled must be bool")
        if not isinstance(self.relative_epsilon, bool):
            raise TypeError("relative_epsilon must be bool")
        if not isinstance(self.expand_if_censored, bool):
            raise TypeError("expand_if_censored must be bool")
        if not isinstance(self.oracle_debug, bool):
            raise TypeError("oracle_debug must be bool")
        _positive_int("num_bins", self.num_bins)
        _positive_int("update_frequency", self.update_frequency)
        _positive_int("tail_grid_size", self.tail_grid_size)
        _positive_int("dense_grid_size", self.dense_grid_size)
        _positive_int("expansion_patience", self.expansion_patience)
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int):
            raise TypeError("warmup_steps must be an integer")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if self.tail_mode not in TAIL_MODES:
            raise ValueError(f"tail_mode must be one of {TAIL_MODES}")
        if self.candidate_grid not in CANDIDATE_GRIDS:
            raise ValueError(f"candidate_grid must be one of {CANDIDATE_GRIDS}")
        if self.selection_policy not in SELECTION_POLICIES:
            raise ValueError(
                f"selection_policy must be one of {SELECTION_POLICIES}"
            )
        epsilon = _finite("epsilon", self.epsilon)
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        ema_rate = _finite("ema_rate", self.ema_rate)
        if not 0 < ema_rate <= 1:
            raise ValueError("ema_rate must lie in (0, 1]")
        min_c = _finite("min_c", self.min_c)
        max_c = _finite("max_c", self.max_c)
        if min_c <= 0 or max_c < min_c:
            raise ValueError("threshold bounds must satisfy 0 < min_c <= max_c")
        relative_change = _optional_finite(
            "max_relative_change", self.max_relative_change
        )
        if relative_change is not None and relative_change <= 0:
            raise ValueError("max_relative_change must be positive when supplied")
        expansion_factor = _finite("expansion_factor", self.expansion_factor)
        if expansion_factor <= 1:
            raise ValueError("expansion_factor must be greater than one")

        if self.tail_prior_weights is not None:
            if self.selection_policy != "tail_prior_expected_risk":
                raise ValueError(
                    "tail_prior_weights are only valid with tail_prior_expected_risk"
                )
            weights = tuple(_finite("tail prior weight", v) for v in self.tail_prior_weights)
            weight_sum = sum(weights)
            if (
                any(v < 0 for v in weights)
                or weight_sum <= 0
                or not math.isfinite(weight_sum)
            ):
                raise ValueError("tail prior weights must be non-negative with positive sum")
        elif self.selection_policy == "tail_prior_expected_risk":
            raise ValueError(
                "tail_prior_expected_risk requires explicit tail_prior_weights"
            )

        if self.controller_enabled:
            self._validate_active_tail_bounds()

    def _validate_active_tail_bounds(self) -> None:
        if self.tail_mode == "absolute":
            fields = (
                ("m_plus_lower", self.m_plus_lower),
                ("m_plus_upper", self.m_plus_upper),
                ("m_minus_lower", self.m_minus_lower),
                ("m_minus_upper", self.m_minus_upper),
            )
            _validate_bound_pairs(fields)
        elif self.tail_mode == "normalized":
            fields = (
                ("alpha_plus_lower", self.alpha_plus_lower),
                ("alpha_plus_upper", self.alpha_plus_upper),
                ("alpha_minus_lower", self.alpha_minus_lower),
                ("alpha_minus_upper", self.alpha_minus_upper),
            )
            _validate_bound_pairs(fields)
        else:
            fields = (
                ("tail_probability_plus_lower", self.tail_probability_plus_lower),
                ("tail_probability_plus_upper", self.tail_probability_plus_upper),
                ("tail_probability_minus_lower", self.tail_probability_minus_lower),
                ("tail_probability_minus_upper", self.tail_probability_minus_upper),
                ("conditional_excess_plus_lower", self.conditional_excess_plus_lower),
                ("conditional_excess_plus_upper", self.conditional_excess_plus_upper),
                ("conditional_excess_minus_lower", self.conditional_excess_minus_lower),
                ("conditional_excess_minus_upper", self.conditional_excess_minus_upper),
            )
            values = _validate_bound_pairs(fields, pairs=4)
            for index in range(4):
                if values[index] > 1:
                    raise ValueError("tail probabilities must lie in [0, 1]")

    def state_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        if self.tail_prior_weights is not None:
            result["tail_prior_weights"] = list(self.tail_prior_weights)
        return result


def _validate_bound_pairs(
    named_values: Sequence[Tuple[str, Optional[float]]], *, pairs: Optional[int] = None
) -> List[float]:
    values: List[float] = []
    for name, value in named_values:
        if value is None:
            raise ValueError(f"{name} must be explicitly supplied")
        parsed = _finite(name, value)
        if parsed < 0:
            raise ValueError(f"{name} must be non-negative")
        values.append(parsed)
    pair_count = len(values) // 2 if pairs is None else pairs
    for index in range(pair_count):
        lower = values[2 * index]
        upper = values[2 * index + 1]
        if lower > upper:
            raise ValueError("each tail lower bound must not exceed its upper bound")
    return values


@dataclass(frozen=True)
class TailMeanExcessBounds:
    """Unconditional positive/negative tail mean-excess rectangle, in scale units."""

    m_plus_lower: float
    m_plus_upper: float
    m_minus_lower: float
    m_minus_upper: float
    source_mode: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_tail_bounds(config: SignedSlaClipConfig, threshold: float) -> TailMeanExcessBounds:
    """Resolve configured bounds at ``C_t`` into unconditional scale units."""

    clip = _finite("threshold", threshold)
    if clip <= 0:
        raise ValueError("threshold must be positive")
    config._validate_active_tail_bounds()
    if config.tail_mode == "absolute":
        values = (
            config.m_plus_lower,
            config.m_plus_upper,
            config.m_minus_lower,
            config.m_minus_upper,
        )
    elif config.tail_mode == "normalized":
        values = tuple(
            clip * value
            for value in (
                config.alpha_plus_lower,
                config.alpha_plus_upper,
                config.alpha_minus_lower,
                config.alpha_minus_upper,
            )
        )
    else:
        values = (
            config.tail_probability_plus_lower
            * config.conditional_excess_plus_lower,
            config.tail_probability_plus_upper
            * config.conditional_excess_plus_upper,
            config.tail_probability_minus_lower
            * config.conditional_excess_minus_lower,
            config.tail_probability_minus_upper
            * config.conditional_excess_minus_upper,
        )
    resolved = tuple(
        _finite(name, value)
        for name, value in zip(
            ("M_plus_lower", "M_plus_upper", "M_minus_lower", "M_minus_upper"),
            values,
        )
    )
    return TailMeanExcessBounds(
        m_plus_lower=resolved[0],
        m_plus_upper=resolved[1],
        m_minus_lower=resolved[2],
        m_minus_upper=resolved[3],
        source_mode=config.tail_mode,
    )


@dataclass(frozen=True)
class SignedSlackEncoding:
    """Per-example signed extension; tensors have shape ``[K, batch]``."""

    slack: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor
    lambda_t: float


def build_signed_slack_vectors(
    scales: torch.Tensor, threshold: float, num_bins: int
) -> SignedSlackEncoding:
    """Vectorially encode scalar scales into mutually exclusive signed blocks.

    ``scales`` has shape ``[batch]`` and uses the same units as ``threshold``.
    Zero follows the public convention ``h(0)=+1`` and enters the positive
    block.  No loop over examples is used.
    """

    if not isinstance(scales, torch.Tensor):
        raise TypeError("scales must be a torch.Tensor")
    if scales.ndim != 1:
        raise ValueError("scales must have shape [batch]")
    if not scales.is_floating_point():
        raise TypeError("scales must use a floating dtype")
    if not bool(torch.isfinite(scales).all().item()):
        raise ValueError("scales must contain only finite values")
    clip = _finite("threshold", threshold)
    if clip <= 0:
        raise ValueError("threshold must be positive")
    bins = _positive_int("num_bins", num_bins)
    work_dtype = torch.float64 if scales.dtype == torch.float64 else torch.float32
    work = scales.detach().to(dtype=work_dtype)
    sqrt_k = math.sqrt(bins)
    lambda_t = clip / sqrt_k
    k_minus_one = torch.arange(
        bins, device=work.device, dtype=work_dtype
    ).view(bins, 1)
    remaining = sqrt_k * torch.relu(clip - work.abs()).view(1, -1)
    slack = torch.clamp(remaining - k_minus_one * lambda_t, min=0.0, max=lambda_t)
    positive_mask = (work >= 0).to(dtype=work_dtype).view(1, -1)
    negative_mask = (work < 0).to(dtype=work_dtype).view(1, -1)
    return SignedSlackEncoding(
        slack=slack,
        positive=slack * positive_mask,
        negative=slack * negative_mask,
        lambda_t=float(lambda_t),
    )


def extended_vector_norms(
    scales: torch.Tensor, encoding: SignedSlackEncoding, threshold: float
) -> torch.Tensor:
    """Return exact per-example extended norms for tests/NON-PRIVATE diagnostics."""

    clip = _finite("threshold", threshold)
    clipped = torch.clamp(scales.detach().to(encoding.slack.dtype), -clip, clip)
    return torch.sqrt(
        clipped.square()
        + encoding.positive.square().sum(dim=0)
        + encoding.negative.square().sum(dim=0)
    )


def _pava_nondecreasing(values: torch.Tensor) -> torch.Tensor:
    """Equal-weight PAVA without an external isotonic-regression dependency."""

    if values.ndim != 1:
        raise ValueError("PAVA input must be one-dimensional")
    if values.numel() == 0:
        return values.clone()
    source = [float(v) for v in values.detach().cpu().tolist()]
    block_values: List[float] = []
    block_weights: List[int] = []
    for value in source:
        block_values.append(value)
        block_weights.append(1)
        while len(block_values) >= 2 and block_values[-2] > block_values[-1]:
            weight = block_weights[-2] + block_weights[-1]
            mean = (
                block_values[-2] * block_weights[-2]
                + block_values[-1] * block_weights[-1]
            ) / weight
            block_values[-2:] = [mean]
            block_weights[-2:] = [weight]
    projected: List[float] = []
    for value, weight in zip(block_values, block_weights):
        projected.extend([value] * weight)
    return torch.tensor(projected, dtype=values.dtype, device=values.device)


@dataclass(frozen=True)
class SignedCDFReconstruction:
    """Private signed bin-averaged CDF reconstruction in increasing-``u`` order."""

    bin_lower: torch.Tensor
    bin_upper: torch.Tensor
    bin_midpoint: torch.Tensor
    raw_f_plus: torch.Tensor
    raw_f_minus: torch.Tensor
    projected_f_plus: torch.Tensor
    projected_f_minus: torch.Tensor
    f_plus: torch.Tensor
    f_minus: torch.Tensor
    f_abs: torch.Tensor
    s_plus: torch.Tensor
    s_minus: torch.Tensor
    s_abs: torch.Tensor
    signed_survival_imbalance: torch.Tensor
    sign_imbalance_raw: float
    sign_imbalance: float
    pi_plus: float
    pi_minus: float
    total_mass: float
    projection_enabled: bool

    def as_log_dict(self) -> Dict[str, Any]:
        def vector(value: torch.Tensor) -> List[float]:
            return [float(v) for v in value.detach().cpu().tolist()]

        return {
            "coordinate_order": "increasing_u",
            "bin_lower": vector(self.bin_lower),
            "bin_upper": vector(self.bin_upper),
            "bin_midpoint": vector(self.bin_midpoint),
            "F_plus_bin_average_raw": vector(self.raw_f_plus),
            "F_minus_bin_average_raw": vector(self.raw_f_minus),
            "F_plus_bin_average_projected": vector(self.projected_f_plus),
            "F_minus_bin_average_projected": vector(self.projected_f_minus),
            "F_plus_bin_average_used": vector(self.f_plus),
            "F_minus_bin_average_used": vector(self.f_minus),
            "F_abs_bin_average": vector(self.f_abs),
            "S_plus_bin_average": vector(self.s_plus),
            "S_minus_bin_average": vector(self.s_minus),
            "S_abs_bin_average": vector(self.s_abs),
            "D_bin_average": vector(self.signed_survival_imbalance),
            "sign_imbalance_raw": self.sign_imbalance_raw,
            "sign_imbalance": self.sign_imbalance,
            "pi_plus": self.pi_plus,
            "pi_minus": self.pi_minus,
            "total_mass": self.total_mass,
            "projection_enabled": self.projection_enabled,
        }


def reconstruct_signed_cdf(
    released_main_scalar: torch.Tensor,
    positive_indicator: torch.Tensor,
    negative_indicator: torch.Tensor,
    threshold: float,
    *,
    project: bool = True,
    total_mass: float = 1.0,
) -> SignedCDFReconstruction:
    """Reconstruct signed sub-CDFs from one already-private joint release.

    ``positive_indicator`` and ``negative_indicator`` are noisy slack sums
    divided by the public normalizer ``B0`` and by ``lambda_t``. They have shape
    ``[K]`` in encoding order (near ``C_t`` first). Under Poisson sampling these
    are population-probability estimates, not realized-batch empirical ratios.
    Reversal gives increasing-``u`` order. The sign mass is aggregate
    post-processing; it reveals no individual sign. ``total_mass`` is one for
    the production Poisson population interpretation.  A frozen realized batch
    divided by the public ``B0`` normalizer instead uses ``B_t / B0``.
    """

    if not isinstance(released_main_scalar, torch.Tensor):
        raise TypeError("released_main_scalar must be a tensor")
    if released_main_scalar.numel() != 1 or not released_main_scalar.is_floating_point():
        raise ValueError("released_main_scalar must be one floating scalar")
    if not isinstance(positive_indicator, torch.Tensor) or not isinstance(
        negative_indicator, torch.Tensor
    ):
        raise TypeError("signed indicators must be tensors")
    if (
        positive_indicator.ndim != 1
        or negative_indicator.ndim != 1
        or positive_indicator.shape != negative_indicator.shape
        or positive_indicator.numel() == 0
    ):
        raise ValueError("signed indicators must have matching non-empty [K] shapes")
    if not positive_indicator.is_floating_point() or not negative_indicator.is_floating_point():
        raise TypeError("signed indicators must use floating dtypes")
    if not bool(torch.isfinite(released_main_scalar).all().item()) or not bool(
        torch.isfinite(positive_indicator).all().item()
    ) or not bool(torch.isfinite(negative_indicator).all().item()):
        raise FloatingPointError("released signed coordinates must be finite")
    clip = _finite("threshold", threshold)
    if clip <= 0:
        raise ValueError("threshold must be positive")
    mass = _finite("total_mass", total_mass)
    if mass <= 0:
        raise ValueError("total_mass must be positive")

    dtype = positive_indicator.dtype
    device = positive_indicator.device
    main = released_main_scalar.reshape(()).to(device=device, dtype=dtype)
    negative = negative_indicator.to(device=device, dtype=dtype)
    bins = int(positive_indicator.numel())
    # y_slack/lambda is stored, hence 1/sqrt(K) * y_slack / C = indicator/K.
    d_raw_tensor = main / clip + (positive_indicator - negative).sum() / bins
    d_raw = float(d_raw_tensor.item())
    d_value = max(-mass, min(mass, d_raw))
    pi_plus = 0.5 * (mass + d_value)
    pi_minus = mass - pi_plus

    raw_plus = torch.flip(positive_indicator, dims=(0,))
    raw_minus = torch.flip(negative, dims=(0,))
    projected_plus = _pava_nondecreasing(torch.clamp(raw_plus, 0.0, pi_plus))
    projected_minus = _pava_nondecreasing(torch.clamp(raw_minus, 0.0, pi_minus))
    projected_plus = torch.clamp(projected_plus, 0.0, pi_plus)
    projected_minus = torch.clamp(projected_minus, 0.0, pi_minus)
    used_plus = projected_plus if project else raw_plus
    used_minus = projected_minus if project else raw_minus
    s_plus = pi_plus - used_plus
    s_minus = pi_minus - used_minus
    if project:
        s_plus = torch.clamp(s_plus, min=0.0)
        s_minus = torch.clamp(s_minus, min=0.0)
    f_abs = used_plus + used_minus
    s_abs = s_plus + s_minus
    d_curve = s_plus - s_minus

    width = clip / bins
    lower = torch.arange(bins, device=device, dtype=dtype) * width
    upper = lower + width
    midpoint = (lower + upper) * 0.5
    return SignedCDFReconstruction(
        bin_lower=lower,
        bin_upper=upper,
        bin_midpoint=midpoint,
        raw_f_plus=raw_plus,
        raw_f_minus=raw_minus,
        projected_f_plus=projected_plus,
        projected_f_minus=projected_minus,
        f_plus=used_plus,
        f_minus=used_minus,
        f_abs=f_abs,
        s_plus=s_plus,
        s_minus=s_minus,
        s_abs=s_abs,
        signed_survival_imbalance=d_curve,
        sign_imbalance_raw=d_raw,
        sign_imbalance=d_value,
        pi_plus=pi_plus,
        pi_minus=pi_minus,
        total_mass=mass,
        projection_enabled=bool(project),
    )


def noise_variance_for_threshold(
    threshold: torch.Tensor, *, noise_multiplier: float, expected_batch_size: float
) -> torch.Tensor:
    """Exact variance of the repository's normalized scalar Gaussian release."""

    sigma = _finite("noise_multiplier", noise_multiplier)
    batch = _finite("expected_batch_size", expected_batch_size)
    if sigma < 0 or batch <= 0:
        raise ValueError("noise_multiplier must be non-negative and batch positive")
    return (threshold * (sigma / batch)).square()


def candidate_thresholds(
    reconstruction: SignedCDFReconstruction,
    *,
    current_threshold: float,
    min_c: float,
    mode: str,
    dense_grid_size: int,
) -> torch.Tensor:
    """Return positive candidates in ``[min_c, C_t]``, always including ``C_t``."""

    clip = _finite("current_threshold", current_threshold)
    minimum = _finite("min_c", min_c)
    if clip <= 0 or minimum <= 0:
        raise ValueError("candidate bounds must be positive")
    if mode not in CANDIDATE_GRIDS:
        raise ValueError(f"candidate mode must be one of {CANDIDATE_GRIDS}")
    effective_min = min(minimum, clip)
    clip_tensor = reconstruction.bin_upper.new_tensor(clip)
    if mode == "bin_boundaries":
        # Adding bin widths can put the final float32 boundary a few ulps above
        # C_t. Clamp and append the exact dtype representation of C_t so every
        # candidate remains inside the identified domain C <= C_t.
        values = torch.minimum(reconstruction.bin_upper, clip_tensor)
        values = values[values >= effective_min]
        if values.numel() == 0:
            values = clip_tensor.reshape(1)
        values = torch.cat((values, clip_tensor.reshape(1)))
        return torch.unique(values, sorted=True)
    size = _positive_int("dense_grid_size", dense_grid_size)
    if size == 1 or math.isclose(effective_min, clip):
        return reconstruction.bin_upper.new_tensor([clip])
    return torch.linspace(
        effective_min,
        clip,
        size,
        device=reconstruction.bin_upper.device,
        dtype=reconstruction.bin_upper.dtype,
    )


def piecewise_constant_integrals(
    reconstruction: SignedCDFReconstruction, candidates: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Approximate the two CDF integrals under a piecewise-constant sketch.

    The first integral is exact for bin-aligned candidates because the release
    directly estimates bin averages of ``D``.  The second treats ``S_abs`` as
    constant within each bin and integrates ``(u-C)`` analytically; this equals
    midpoint quadrature on each full or partial overlap.  Finite-K recovery is
    an approximation to the underlying continuous distribution.
    """

    if candidates.ndim != 1 or candidates.numel() == 0:
        raise ValueError("candidates must be a non-empty vector")
    lower = reconstruction.bin_lower.view(1, -1)
    upper = reconstruction.bin_upper.view(1, -1)
    c = candidates.view(-1, 1)
    overlap_lower = torch.maximum(lower, c)
    overlap_upper = upper.expand_as(overlap_lower)
    widths = torch.clamp(overlap_upper - overlap_lower, min=0.0)
    signed_integral = (
        widths * reconstruction.signed_survival_imbalance.view(1, -1)
    ).sum(dim=1)
    linear_integral = torch.where(
        widths > 0,
        0.5
        * ((overlap_upper - c).square() - (overlap_lower - c).square()),
        torch.zeros_like(widths),
    )
    weighted_survival = (
        linear_integral * reconstruction.s_abs.view(1, -1)
    ).sum(dim=1)
    return signed_integral, weighted_survival


def _tail_scenario_grid(
    bounds: TailMeanExcessBounds,
    grid_size: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    size = _positive_int("tail_grid_size", grid_size)
    nondegenerate = (
        bounds.m_plus_lower < bounds.m_plus_upper
        or bounds.m_minus_lower < bounds.m_minus_upper
    )
    if size == 1 and nondegenerate:
        raise ValueError(
            "tail_grid_size must be at least 2 for non-degenerate tail bounds"
        )
    plus = torch.linspace(
        bounds.m_plus_lower,
        bounds.m_plus_upper,
        size,
        dtype=dtype,
        device=device,
    )
    minus = torch.linspace(
        bounds.m_minus_lower,
        bounds.m_minus_upper,
        size,
        dtype=dtype,
        device=device,
    )
    return torch.cartesian_prod(plus, minus).reshape(-1, 2)


def reduced_risk_curves(
    reconstruction: SignedCDFReconstruction,
    candidates: torch.Tensor,
    tail_scenarios: torch.Tensor,
    *,
    current_threshold: float,
    expected_batch_size: float,
    noise_multiplier: float,
) -> torch.Tensor:
    """Evaluate the identifiable reduced expected-minibatch MSE curves.

    Returns shape ``[tail_scenarios, candidates]``.  The omitted second-moment
    tail constant is independent of ``C`` and therefore does not affect any
    argmin, risk difference, regret, or absolute near-optimal comparison.
    """

    clip = _finite("current_threshold", current_threshold)
    if clip <= 0:
        raise ValueError("current_threshold must be positive")
    if candidates.ndim != 1 or candidates.numel() == 0:
        raise ValueError("candidates must be a non-empty vector")
    if not candidates.is_floating_point() or not bool(
        torch.isfinite(candidates).all().item()
    ):
        raise ValueError("candidates must be a finite floating vector")
    clip_tensor = candidates.new_tensor(clip)
    if bool((candidates <= 0).any().item()) or bool(
        (candidates > clip_tensor).any().item()
    ):
        raise ValueError("candidates must satisfy 0 < C <= current_threshold")
    batch = _finite("expected_batch_size", expected_batch_size)
    if batch < 1:
        raise ValueError(
            "the fixed-iid expected-batch objective requires expected_batch_size >= 1"
        )
    if tail_scenarios.ndim != 2 or tail_scenarios.shape[1] != 2:
        raise ValueError("tail_scenarios must have shape [scenario, 2]")
    if bool((tail_scenarios < 0).any().item()):
        raise ValueError("tail mean excesses must be non-negative")
    signed_integral, weighted_survival = piecewise_constant_integrals(
        reconstruction, candidates
    )
    m_plus = tail_scenarios[:, 0:1]
    m_minus = tail_scenarios[:, 1:2]
    mu = signed_integral.view(1, -1) + m_plus - m_minus
    nu_reduced = 2.0 * weighted_survival.view(1, -1) + 2.0 * (
        clip_tensor - candidates.view(1, -1)
    ) * (m_plus + m_minus)
    variance = noise_variance_for_threshold(
        candidates,
        noise_multiplier=noise_multiplier,
        expected_batch_size=batch,
    ).view(1, -1)
    risk = (1.0 - 1.0 / batch) * mu.square() + nu_reduced / batch + variance
    return risk


def _risk_argmin_mask(risk: torch.Tensor) -> torch.Tensor:
    minimum = risk.min(dim=-1, keepdim=True).values
    tolerance = 64.0 * torch.finfo(risk.dtype).eps * torch.maximum(
        torch.ones_like(minimum), minimum.abs()
    )
    return risk <= minimum + tolerance


def _affine_difference_coefficients(
    risk_at_corners: torch.Tensor,
    bounds: TailMeanExcessBounds,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover affine ``a*p+b*m+c`` coefficients for pairwise risk differences."""

    p0, p1 = bounds.m_plus_lower, bounds.m_plus_upper
    m0, m1 = bounds.m_minus_lower, bounds.m_minus_upper
    base = risk_at_corners[0]
    if p1 == p0:
        a = torch.zeros_like(base)
    else:
        a = (risk_at_corners[2] - base) / (p1 - p0)
    if m1 == m0:
        b = torch.zeros_like(base)
    else:
        b = (risk_at_corners[1] - base) / (m1 - m0)
    c = base - a * p0 - b * m0
    return a, b, c


def _clip_polygon_halfplane(
    polygon: List[Tuple[float, float]], a: float, b: float, c: float, tolerance: float
) -> List[Tuple[float, float]]:
    """Clip a convex 2-D polygon to ``a*x+b*y+c <= tolerance``."""

    if not polygon:
        return []

    def value(point: Tuple[float, float]) -> float:
        return a * point[0] + b * point[1] + c - tolerance

    result: List[Tuple[float, float]] = []
    previous = polygon[-1]
    previous_value = value(previous)
    for current in polygon:
        current_value = value(current)
        previous_inside = previous_value <= 0
        current_inside = current_value <= 0
        if previous_inside != current_inside:
            denominator = previous_value - current_value
            fraction = 0.5 if denominator == 0 else previous_value / denominator
            result.append(
                (
                    previous[0] + fraction * (current[0] - previous[0]),
                    previous[1] + fraction * (current[1] - previous[1]),
                )
            )
        if current_inside:
            result.append(current)
        previous = current
        previous_value = current_value
    return result


def _continuous_box_possible_optima(
    risk_corners: torch.Tensor, bounds: TailMeanExcessBounds
) -> torch.Tensor:
    """Identify candidates optimal somewhere in the continuous tail rectangle.

    Pairwise reduced-risk differences are affine in ``(M_plus, M_minus)``;
    half-plane clipping therefore avoids the false coverage claim that a coarse
    scenario grid represents every allowed tail assumption.
    """

    candidates = int(risk_corners.shape[1])
    possible = torch.zeros(candidates, dtype=torch.bool, device=risk_corners.device)
    p0, p1 = bounds.m_plus_lower, bounds.m_plus_upper
    m0, m1 = bounds.m_minus_lower, bounds.m_minus_upper
    for candidate in range(candidates):
        polygon = [(p0, m0), (p1, m0), (p1, m1), (p0, m1)]
        for competitor in range(candidates):
            if competitor == candidate:
                continue
            difference = risk_corners[:, candidate] - risk_corners[:, competitor]
            a, b, c = _affine_difference_coefficients(
                difference.view(4, 1), bounds
            )
            scale = max(1.0, float(difference.abs().max().item()))
            polygon = _clip_polygon_halfplane(
                polygon,
                float(a.item()),
                float(b.item()),
                float(c.item()),
                tolerance=64.0 * torch.finfo(risk_corners.dtype).eps * scale,
            )
            if not polygon:
                break
        possible[candidate] = bool(polygon)
    return possible


@dataclass(frozen=True)
class ControllerSelection:
    """One threshold-selection result and all auditable reduced-risk outputs."""

    candidates: torch.Tensor
    tail_scenarios: torch.Tensor
    scenario_risks: torch.Tensor
    scenario_optimum_mask: torch.Tensor
    continuous_optimum_mask: torch.Tensor
    worst_case_regret: torch.Tensor
    robust_mask: torch.Tensor
    identified_lower: float
    identified_upper: float
    grid_identified_lower: float
    grid_identified_upper: float
    robust_values: torch.Tensor
    robust_lower: Optional[float]
    robust_upper: Optional[float]
    robust_contiguous: bool
    target: Optional[float]
    minimax_regret: float
    right_censored_optimum: bool
    selected_at_right_boundary: bool
    tail_bounds: TailMeanExcessBounds
    epsilon_effective: float
    relative_risk_scale: Optional[float]
    valid: bool
    fallback_reason: Optional[str]

    def as_log_dict(self) -> Dict[str, Any]:
        def sanitize(value: Any) -> Any:
            if isinstance(value, float):
                return value if math.isfinite(value) else None
            if isinstance(value, list):
                return [sanitize(item) for item in value]
            if isinstance(value, dict):
                return {key: sanitize(item) for key, item in value.items()}
            return value

        def vector(value: torch.Tensor) -> List[Any]:
            return sanitize(value.detach().cpu().tolist())

        representative_indices = sorted(
            set(
                [
                    0,
                    max(0, int(self.tail_scenarios.shape[0] // 2)),
                    max(0, int(self.tail_scenarios.shape[0] - 1)),
                ]
            )
        )
        representative = []
        for index in representative_indices:
            if self.tail_scenarios.shape[0] == 0:
                continue
            representative.append(
                {
                    "M_plus": float(self.tail_scenarios[index, 0].item()),
                    "M_minus": float(self.tail_scenarios[index, 1].item()),
                    "risk": vector(self.scenario_risks[index]),
                }
            )
        return sanitize({
            "candidate_C": vector(self.candidates),
            "tail_scenarios": vector(self.tail_scenarios),
            "scenario_optimum_mask": vector(self.scenario_optimum_mask),
            "continuous_tail_box_optimum_mask": vector(self.continuous_optimum_mask),
            "representative_risk_curves": representative,
            "worst_case_regret": vector(self.worst_case_regret),
            "identified_interval": [self.identified_lower, self.identified_upper],
            "grid_identified_interval": [
                self.grid_identified_lower,
                self.grid_identified_upper,
            ],
            "robust_epsilon_values": vector(self.robust_values),
            "robust_epsilon_interval": (
                None
                if self.robust_lower is None
                else [self.robust_lower, self.robust_upper]
            ),
            "robust_epsilon_contiguous": self.robust_contiguous,
            "epsilon_effective": self.epsilon_effective,
            "relative_risk_scale": self.relative_risk_scale,
            "C_target": self.target,
            "minimax_regret": self.minimax_regret,
            "right_censored_optimum": self.right_censored_optimum,
            "window_may_be_right_censored": self.right_censored_optimum,
            "selected_at_right_boundary": self.selected_at_right_boundary,
            "tail_bounds": self.tail_bounds.as_dict(),
            "valid": self.valid,
            "fallback_reason": self.fallback_reason,
            "finite_K_integration": "piecewise_constant_survival_midpoint_equivalent",
        })


def select_threshold(
    reconstruction: SignedCDFReconstruction,
    config: SignedSlaClipConfig,
    *,
    current_threshold: float,
    expected_batch_size: float,
    noise_multiplier: float,
) -> ControllerSelection:
    """Select a candidate using tail-box identification and robust regret."""

    clip = _finite("current_threshold", current_threshold)
    bounds = resolve_tail_bounds(config, clip)
    candidates = candidate_thresholds(
        reconstruction,
        current_threshold=clip,
        min_c=config.min_c,
        mode=config.candidate_grid,
        dense_grid_size=config.dense_grid_size,
    )
    scenarios = _tail_scenario_grid(
        bounds,
        config.tail_grid_size,
        dtype=candidates.dtype,
        device=candidates.device,
    )
    risk = reduced_risk_curves(
        reconstruction,
        candidates,
        scenarios,
        current_threshold=clip,
        expected_batch_size=expected_batch_size,
        noise_multiplier=noise_multiplier,
    )
    curve_tensors = (
        reconstruction.f_plus,
        reconstruction.f_minus,
        reconstruction.s_plus,
        reconstruction.s_minus,
        reconstruction.s_abs,
        reconstruction.signed_survival_imbalance,
    )
    finite = bool(torch.isfinite(risk).all().item()) and all(
        bool(torch.isfinite(value).all().item()) for value in curve_tensors
    )
    curve_tolerance = 64.0 * torch.finfo(candidates.dtype).eps
    if (
        not math.isfinite(reconstruction.pi_plus)
        or not math.isfinite(reconstruction.pi_minus)
        or reconstruction.pi_plus < -curve_tolerance
        or reconstruction.pi_plus > 1.0 + curve_tolerance
        or reconstruction.pi_minus < -curve_tolerance
        or reconstruction.pi_minus > 1.0 + curve_tolerance
        or bool((reconstruction.f_plus < -curve_tolerance).any().item())
        or bool((reconstruction.f_minus < -curve_tolerance).any().item())
        or bool(
            (reconstruction.f_plus > reconstruction.pi_plus + curve_tolerance)
            .any()
            .item()
        )
        or bool(
            (reconstruction.f_minus > reconstruction.pi_minus + curve_tolerance)
            .any()
            .item()
        )
        or bool((reconstruction.s_plus < -curve_tolerance).any().item())
        or bool((reconstruction.s_minus < -curve_tolerance).any().item())
        or bool((reconstruction.s_abs < -curve_tolerance).any().item())
        or bool(
            (torch.diff(reconstruction.f_plus) < -curve_tolerance).any().item()
        )
        or bool(
            (torch.diff(reconstruction.f_minus) < -curve_tolerance).any().item()
        )
    ):
        finite = False

    corners = candidates.new_tensor(
        [
            [bounds.m_plus_lower, bounds.m_minus_lower],
            [bounds.m_plus_lower, bounds.m_minus_upper],
            [bounds.m_plus_upper, bounds.m_minus_lower],
            [bounds.m_plus_upper, bounds.m_minus_upper],
        ]
    )
    corner_risk = reduced_risk_curves(
        reconstruction,
        candidates,
        corners,
        current_threshold=clip,
        expected_batch_size=expected_batch_size,
        noise_multiplier=noise_multiplier,
    )
    scenario_mask = _risk_argmin_mask(risk)
    grid_possible = scenario_mask.any(dim=0)
    continuous_possible = _continuous_box_possible_optima(corner_risk, bounds)
    if not bool(continuous_possible.any().item()):
        finite = False
        continuous_possible[-1] = True
    identified_values = candidates[continuous_possible]
    grid_values = candidates[grid_possible]
    if grid_values.numel() == 0:
        grid_values = candidates[-1:]

    # max_s [R_C(s)-min_j R_j(s)] is attained at a rectangle corner because
    # it is the maximum of affine pairwise risk differences.
    corner_best = corner_risk.min(dim=1, keepdim=True).values
    regret = (corner_risk - corner_best).max(dim=0).values
    minimax_value, minimax_index = regret.min(dim=0)
    relative_scale: Optional[float]
    if config.relative_epsilon:
        # The omitted tail second-moment constant makes ratios to R* arbitrary.
        # Define epsilon as a fraction of the attainable worst-case-regret
        # spread above the minimax value.  This is invariant to the omitted
        # constant and always retains at least the minimax-regret candidate.
        relative_scale = max(
            0.0, float((regret.max() - minimax_value).item())
        )
        epsilon_effective = float(minimax_value.item()) + float(
            config.epsilon
        ) * relative_scale
    else:
        relative_scale = None
        epsilon_effective = float(config.epsilon)
    tolerance = 64.0 * torch.finfo(regret.dtype).eps * max(
        1.0, float(regret.abs().max().item())
    )
    robust_mask = regret <= epsilon_effective + tolerance
    robust_values = candidates[robust_mask]
    robust_lower: Optional[float]
    robust_upper: Optional[float]
    robust_contiguous = False
    if robust_values.numel() == 0:
        robust_lower = None
        robust_upper = None
    else:
        robust_lower = float(robust_values.min().item())
        robust_upper = float(robust_values.max().item())
        indices = torch.nonzero(robust_mask, as_tuple=False).flatten()
        robust_contiguous = bool(
            indices.numel() <= 1
            or torch.equal(
                indices,
                torch.arange(
                    int(indices[0].item()),
                    int(indices[-1].item()) + 1,
                    device=indices.device,
                ),
            )
        )

    identified_lower = float(identified_values.min().item())
    identified_upper = float(identified_values.max().item())
    right_censored = bool(continuous_possible[-1].item())
    target: Optional[float]
    fallback: Optional[str] = None
    if not finite:
        target = None
        fallback = "non_finite_or_invalid_estimator"
    elif robust_values.numel() == 0:
        target = None
        fallback = "empty_robust_epsilon_set"
    elif config.selection_policy == "minimax_regret":
        target = float(candidates[minimax_index].item())
    elif config.selection_policy == "identified_interval_midpoint":
        target = 0.5 * (identified_lower + identified_upper)
    elif config.selection_policy == "robust_interval_midpoint":
        target = 0.5 * (robust_lower + robust_upper)
    else:
        weights = candidates.new_tensor(config.tail_prior_weights)
        if weights.numel() != scenarios.shape[0]:
            target = None
            fallback = (
                "tail_prior_weights_length_must_equal_tail_grid_size_squared"
            )
        else:
            weights = weights / weights.sum()
            expected_risk = (weights.view(-1, 1) * risk).sum(dim=0)
            target = float(candidates[expected_risk.argmin()].item())

    boundary_tolerance = 8.0 * torch.finfo(candidates.dtype).eps * max(
        1.0, abs(clip)
    )
    selected_at_right_boundary = bool(
        target is not None and abs(float(target) - clip) <= boundary_tolerance
    )

    return ControllerSelection(
        candidates=candidates,
        tail_scenarios=scenarios,
        scenario_risks=risk,
        scenario_optimum_mask=scenario_mask,
        continuous_optimum_mask=continuous_possible,
        worst_case_regret=regret,
        robust_mask=robust_mask,
        identified_lower=identified_lower,
        identified_upper=identified_upper,
        grid_identified_lower=float(grid_values.min().item()),
        grid_identified_upper=float(grid_values.max().item()),
        robust_values=robust_values,
        robust_lower=robust_lower,
        robust_upper=robust_upper,
        robust_contiguous=robust_contiguous,
        target=target,
        minimax_regret=float(minimax_value.item()),
        right_censored_optimum=right_censored,
        selected_at_right_boundary=selected_at_right_boundary,
        tail_bounds=bounds,
        epsilon_effective=epsilon_effective,
        relative_risk_scale=relative_scale,
        valid=target is not None,
        fallback_reason=fallback,
    )


@dataclass(frozen=True)
class ControllerStep:
    """Stateful controller output; ``threshold_next`` applies next optimizer step."""

    release_index: int
    update_due: bool
    threshold_current: float
    threshold_next: float
    selection: Optional[ControllerSelection]
    mse_target: Optional[float]
    stabilization_target: Optional[float]
    selected_at_right_boundary: bool
    consecutive_right_boundary_hits: int
    exploration_expansion_applied: bool
    fallback: bool
    fallback_reason: Optional[str]

    def as_log_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "release_index": self.release_index,
            "controller_update_due": self.update_due,
            "C_t": self.threshold_current,
            "C_next": self.threshold_next,
            "controller_fallback": self.fallback,
            "controller_fallback_reason": self.fallback_reason,
        }
        if self.selection is not None:
            result.update(self.selection.as_log_dict())
        result.update(
            {
                "C_mse_target": self.mse_target,
                "C_stabilization_target": self.stabilization_target,
                "selected_at_right_boundary": self.selected_at_right_boundary,
                "consecutive_right_boundary_hits": self.consecutive_right_boundary_hits,
                "exploration_expansion_applied": self.exploration_expansion_applied,
                "exploration_expansion_is_not_mse_identified": bool(
                    self.exploration_expansion_applied
                ),
            }
        )
        return result


class SignedMSEController:
    """Checkpointable MSE controller with warmup, cadence, EMA, and guards."""

    _STATE_VERSION = 2

    def __init__(self, config: SignedSlaClipConfig) -> None:
        if not isinstance(config, SignedSlaClipConfig):
            raise TypeError("config must be SignedSlaClipConfig")
        self.config = config
        self.release_count = 0
        self.update_count = 0
        self.last_target: Optional[float] = None
        self.last_threshold: Optional[float] = None
        self.last_fallback_reason: Optional[str] = None
        self.right_boundary_hit_count = 0

    def _due(self) -> bool:
        return (
            self.config.controller_enabled
            and self.release_count >= self.config.warmup_steps
            and (self.release_count - self.config.warmup_steps)
            % self.config.update_frequency
            == 0
        )

    def step(
        self,
        reconstruction: SignedCDFReconstruction,
        *,
        current_threshold: float,
        expected_batch_size: float,
        noise_multiplier: float,
    ) -> ControllerStep:
        clip = _finite("current_threshold", current_threshold)
        release_index = self.release_count
        due = self._due()
        selection: Optional[ControllerSelection] = None
        next_threshold = clip
        mse_target: Optional[float] = None
        stabilization_target: Optional[float] = None
        selected_at_right_boundary = False
        expansion_applied = False
        boundary_hits_for_step = self.right_boundary_hit_count
        fallback = False
        reason: Optional[str] = None
        if due:
            try:
                selection = select_threshold(
                    reconstruction,
                    self.config,
                    current_threshold=clip,
                    expected_batch_size=expected_batch_size,
                    noise_multiplier=noise_multiplier,
                )
                if not selection.valid or selection.target is None:
                    fallback = True
                    reason = selection.fallback_reason or "invalid_selection"
                    self.right_boundary_hit_count = 0
                    boundary_hits_for_step = 0
                else:
                    mse_target = _finite("selected target", selection.target)
                    selected_at_right_boundary = selection.selected_at_right_boundary
                    if selected_at_right_boundary:
                        self.right_boundary_hit_count += 1
                    else:
                        self.right_boundary_hit_count = 0
                    boundary_hits_for_step = self.right_boundary_hit_count
                    stabilization_target = mse_target
                    if (
                        self.config.expand_if_censored
                        and selected_at_right_boundary
                        and self.right_boundary_hit_count
                        >= self.config.expansion_patience
                    ):
                        stabilization_target = min(
                            self.config.max_c,
                            clip * self.config.expansion_factor,
                        )
                        expansion_applied = True
                        # Require a fresh run of boundary hits in the expanded
                        # window before another explicitly heuristic expansion.
                        self.right_boundary_hit_count = 0
                    target = _finite(
                        "stabilization target", stabilization_target
                    )
                    log_next = (1.0 - self.config.ema_rate) * math.log(
                        clip
                    ) + self.config.ema_rate * math.log(target)
                    next_threshold = math.exp(log_next)
                    next_threshold = max(
                        self.config.min_c,
                        min(self.config.max_c, next_threshold),
                    )
                    if self.config.max_relative_change is not None:
                        factor = 1.0 + self.config.max_relative_change
                        next_threshold = max(
                            clip / factor, min(clip * factor, next_threshold)
                        )
                        next_threshold = max(
                            self.config.min_c,
                            min(self.config.max_c, next_threshold),
                        )
                    self.last_target = target
                    self.update_count += 1
            except (ValueError, TypeError, FloatingPointError, OverflowError) as exc:
                fallback = True
                reason = f"{type(exc).__name__}: {exc}"
                next_threshold = clip
                self.right_boundary_hit_count = 0
                boundary_hits_for_step = 0
        self.release_count += 1
        self.last_threshold = float(next_threshold)
        self.last_fallback_reason = reason
        return ControllerStep(
            release_index=release_index,
            update_due=due,
            threshold_current=float(clip),
            threshold_next=float(next_threshold),
            selection=selection,
            mse_target=mse_target,
            stabilization_target=stabilization_target,
            selected_at_right_boundary=selected_at_right_boundary,
            consecutive_right_boundary_hits=boundary_hits_for_step,
            exploration_expansion_applied=expansion_applied,
            fallback=fallback,
            fallback_reason=reason,
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": self._STATE_VERSION,
            "config": self.config.state_dict(),
            "release_count": self.release_count,
            "update_count": self.update_count,
            "last_target": self.last_target,
            "last_threshold": self.last_threshold,
            "last_fallback_reason": self.last_fallback_reason,
            "right_boundary_hit_count": self.right_boundary_hit_count,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("controller state must be a mapping")
        if state.get("version") != self._STATE_VERSION:
            raise ValueError("unsupported controller state version")
        if state.get("config") != self.config.state_dict():
            raise ValueError("controller state configuration mismatch")
        release_count = state.get("release_count")
        update_count = state.get("update_count")
        right_boundary_hit_count = state.get("right_boundary_hit_count")
        if (
            isinstance(release_count, bool)
            or not isinstance(release_count, int)
            or release_count < 0
            or isinstance(update_count, bool)
            or not isinstance(update_count, int)
            or update_count < 0
            or update_count > release_count
            or isinstance(right_boundary_hit_count, bool)
            or not isinstance(right_boundary_hit_count, int)
            or right_boundary_hit_count < 0
            or right_boundary_hit_count > update_count
        ):
            raise ValueError("invalid controller counters")
        self.release_count = release_count
        self.update_count = update_count
        self.right_boundary_hit_count = right_boundary_hit_count
        self.last_target = _optional_finite("last_target", state.get("last_target"))
        self.last_threshold = _optional_finite(
            "last_threshold", state.get("last_threshold")
        )
        reason = state.get("last_fallback_reason")
        if reason is not None and not isinstance(reason, str):
            raise TypeError("last_fallback_reason must be a string or None")
        self.last_fallback_reason = reason


def oracle_fixed_batch_risk(
    scales: torch.Tensor,
    candidates: torch.Tensor,
    *,
    expected_batch_size: float,
    noise_multiplier: float,
) -> torch.Tensor:
    """NON-PRIVATE exact fixed-current-minibatch MSE versus the unclipped query."""

    if scales.ndim != 1 or candidates.ndim != 1:
        raise ValueError("scales and candidates must be vectors")
    if not bool(torch.isfinite(scales).all().item()):
        raise ValueError("oracle scales must be finite")
    batch0 = _finite("expected_batch_size", expected_batch_size)
    clipped = torch.clamp(
        scales.view(1, -1),
        min=-candidates.view(-1, 1),
        max=candidates.view(-1, 1),
    )
    bias = (clipped - scales.view(1, -1)).sum(dim=1) / batch0
    return bias.square() + noise_variance_for_threshold(
        candidates,
        noise_multiplier=noise_multiplier,
        expected_batch_size=batch0,
    )


def oracle_expected_minibatch_risk(
    scales: torch.Tensor,
    candidates: torch.Tensor,
    *,
    expected_batch_size: float,
    noise_multiplier: float,
) -> torch.Tensor:
    """NON-PRIVATE plug-in expected-i.i.d.-batch risk from exact raw scales."""

    if scales.ndim != 1 or scales.numel() == 0:
        raise ValueError("oracle expected risk requires a non-empty scale vector")
    batch = _finite("expected_batch_size", expected_batch_size)
    if batch < 1:
        raise ValueError(
            "the fixed-iid expected-batch objective requires expected_batch_size >= 1"
        )
    residual = scales.view(1, -1) - torch.clamp(
        scales.view(1, -1),
        min=-candidates.view(-1, 1),
        max=candidates.view(-1, 1),
    )
    mu = residual.mean(dim=1)
    nu = residual.square().mean(dim=1)
    return (1.0 - 1.0 / batch) * mu.square() + nu / batch + noise_variance_for_threshold(
        candidates,
        noise_multiplier=noise_multiplier,
        expected_batch_size=batch,
    )


def signed_slaclip_config_from_namespace(namespace: Any) -> SignedSlaClipConfig:
    """Build the shared typed config from either frontend's flat arguments."""

    weights_value = getattr(namespace, "signed_slaclip_tail_prior_weights", None)
    weights: Optional[Tuple[float, ...]]
    if weights_value is None or str(weights_value).strip() == "":
        weights = None
    elif isinstance(weights_value, str):
        try:
            weights = tuple(
                float(item.strip())
                for item in weights_value.split(",")
                if item.strip()
            )
        except ValueError as exc:
            raise ValueError(
                "signed_slaclip_tail_prior_weights must be comma-separated numbers"
            ) from exc
        if not weights:
            weights = None
    elif isinstance(weights_value, Sequence):
        weights = tuple(float(item) for item in weights_value)
    else:
        raise TypeError("signed_slaclip_tail_prior_weights must be a string or sequence")

    requested_enabled = bool(getattr(namespace, "signed_slaclip_enabled", False))
    # In the strict paired launcher this is a treatment attached only to the
    # slaclip arm.  The baseline receives the same scientific controller fields
    # for provenance but must not construct or validate an inactive controller.
    method = getattr(namespace, "method", None)
    effective_enabled = requested_enabled and method != "baseline"
    requested_controller = bool(
        getattr(namespace, "signed_slaclip_controller_enabled", False)
    )
    requested_oracle = bool(getattr(namespace, "signed_slaclip_oracle_debug", False))
    max_relative_change = getattr(
        namespace, "signed_slaclip_max_relative_change", 0.25
    )
    # Shell launchers use -1 as the parseable representation of YAML null for
    # HfArgumentParser's Optional[float].  Zero remains invalid.
    if max_relative_change == -1:
        max_relative_change = None

    return SignedSlaClipConfig(
        enabled=effective_enabled,
        num_bins=int(getattr(namespace, "signed_slaclip_num_bins", 40)),
        cdf_projection=bool(
            getattr(namespace, "signed_slaclip_cdf_projection", True)
        ),
        controller_enabled=requested_controller and effective_enabled,
        update_frequency=int(
            getattr(namespace, "signed_slaclip_update_frequency", 1)
        ),
        warmup_steps=int(getattr(namespace, "signed_slaclip_warmup_steps", 0)),
        tail_mode=str(getattr(namespace, "signed_slaclip_tail_mode", "normalized")),
        m_plus_lower=getattr(namespace, "signed_slaclip_m_plus_lower", None),
        m_plus_upper=getattr(namespace, "signed_slaclip_m_plus_upper", None),
        m_minus_lower=getattr(namespace, "signed_slaclip_m_minus_lower", None),
        m_minus_upper=getattr(namespace, "signed_slaclip_m_minus_upper", None),
        alpha_plus_lower=getattr(namespace, "signed_slaclip_alpha_plus_lower", None),
        alpha_plus_upper=getattr(namespace, "signed_slaclip_alpha_plus_upper", None),
        alpha_minus_lower=getattr(namespace, "signed_slaclip_alpha_minus_lower", None),
        alpha_minus_upper=getattr(namespace, "signed_slaclip_alpha_minus_upper", None),
        tail_probability_plus_lower=getattr(
            namespace, "signed_slaclip_tail_probability_plus_lower", None
        ),
        tail_probability_plus_upper=getattr(
            namespace, "signed_slaclip_tail_probability_plus_upper", None
        ),
        tail_probability_minus_lower=getattr(
            namespace, "signed_slaclip_tail_probability_minus_lower", None
        ),
        tail_probability_minus_upper=getattr(
            namespace, "signed_slaclip_tail_probability_minus_upper", None
        ),
        conditional_excess_plus_lower=getattr(
            namespace, "signed_slaclip_conditional_excess_plus_lower", None
        ),
        conditional_excess_plus_upper=getattr(
            namespace, "signed_slaclip_conditional_excess_plus_upper", None
        ),
        conditional_excess_minus_lower=getattr(
            namespace, "signed_slaclip_conditional_excess_minus_lower", None
        ),
        conditional_excess_minus_upper=getattr(
            namespace, "signed_slaclip_conditional_excess_minus_upper", None
        ),
        tail_grid_size=int(getattr(namespace, "signed_slaclip_tail_grid_size", 5)),
        candidate_grid=str(
            getattr(namespace, "signed_slaclip_candidate_grid", "bin_boundaries")
        ),
        dense_grid_size=int(
            getattr(namespace, "signed_slaclip_dense_grid_size", 161)
        ),
        selection_policy=str(
            getattr(namespace, "signed_slaclip_selection_policy", "minimax_regret")
        ),
        epsilon=float(getattr(namespace, "signed_slaclip_epsilon", 0.1)),
        relative_epsilon=bool(
            getattr(namespace, "signed_slaclip_relative_epsilon", True)
        ),
        tail_prior_weights=weights,
        ema_rate=float(getattr(namespace, "signed_slaclip_ema_rate", 0.2)),
        min_c=float(
            getattr(
                namespace,
                "signed_slaclip_min_c",
                getattr(namespace, "slaclip_c_min", 1e-6),
            )
        ),
        max_c=float(
            getattr(
                namespace,
                "signed_slaclip_max_c",
                getattr(namespace, "slaclip_c_max", 1e12),
            )
        ),
        max_relative_change=max_relative_change,
        expand_if_censored=bool(
            getattr(namespace, "signed_slaclip_expand_if_censored", False)
        ),
        expansion_factor=float(
            getattr(namespace, "signed_slaclip_expansion_factor", 1.25)
        ),
        expansion_patience=int(
            getattr(namespace, "signed_slaclip_expansion_patience", 2)
        ),
        oracle_debug=requested_oracle and effective_enabled,
    )


def signed_oracle_diagnostics(
    scales: torch.Tensor,
    reconstruction: SignedCDFReconstruction,
    controller_step: ControllerStep,
    config: SignedSlaClipConfig,
    *,
    current_threshold: float,
    expected_batch_size: float,
    noise_multiplier: float,
) -> Dict[str, Any]:
    """Return explicitly NON-PRIVATE raw-scale validation diagnostics.

    This helper must never be invoked by a claimed private run.  It retains raw
    per-example scales and compares the private signed-sketch decision with two
    exact current-data oracle curves.  Actual one-step model loss still requires
    the trainer's frozen-model repeated-noise oracle experiment.
    """

    if not config.oracle_debug:
        raise ValueError("signed oracle diagnostics require oracle_debug=True")
    if scales.ndim != 1 or not scales.is_floating_point():
        raise ValueError("oracle scales must be a floating [batch] vector")
    if not bool(torch.isfinite(scales).all().item()):
        raise ValueError("oracle scales must be finite")
    if controller_step.selection is not None:
        candidates = controller_step.selection.candidates
    else:
        candidates = candidate_thresholds(
            reconstruction,
            current_threshold=current_threshold,
            min_c=config.min_c,
            mode=config.candidate_grid,
            dense_grid_size=config.dense_grid_size,
        )
    candidates = candidates.to(device=scales.device, dtype=scales.dtype)
    actual_selected = float(controller_step.threshold_next)
    # EMA, change limits, or the explicitly non-identified expansion heuristic
    # can produce a C that is not on the released candidate grid.  Oracle mode
    # can evaluate that point exactly, so include it instead of reporting the
    # nearest candidate as though it were the threshold actually used next.
    candidates = torch.unique(
        torch.cat((candidates, candidates.new_tensor([actual_selected]))),
        sorted=True,
    )
    encoding = build_signed_slack_vectors(
        scales, current_threshold, config.num_bins
    )
    exact_extended_norms = extended_vector_norms(
        scales, encoding, current_threshold
    )
    fixed = oracle_fixed_batch_risk(
        scales,
        candidates,
        expected_batch_size=expected_batch_size,
        noise_multiplier=noise_multiplier,
    )
    expected = (
        None
        if scales.numel() == 0
        else oracle_expected_minibatch_risk(
            scales,
            candidates,
            expected_batch_size=expected_batch_size,
            noise_multiplier=noise_multiplier,
        )
    )

    selected_index = int(
        torch.argmin(torch.abs(candidates - actual_selected)).item()
    )
    fixed_regret = float((fixed[selected_index] - fixed.min()).item())
    expected_regret: Optional[float] = None
    if expected is not None:
        expected_regret = float(
            (expected[selected_index] - expected.min()).item()
        )

    def values(tensor: Optional[torch.Tensor]) -> Optional[List[float]]:
        if tensor is None:
            return None
        return [float(value) for value in tensor.detach().cpu().tolist()]

    return {
        "warning": (
            "NON-PRIVATE: contains raw per-example DP-ZO scales and exact "
            "current-minibatch oracle calculations"
        ),
        "invalidates_private_artifact_claim": True,
        "raw_per_example_scales": values(scales),
        "max_observed_extended_vector_norm": (
            None
            if exact_extended_norms.numel() == 0
            else float(exact_extended_norms.max().item())
        ),
        "candidate_C": values(candidates),
        "oracle_fixed_current_batch_MSE": values(fixed),
        "oracle_empirical_expected_batch_MSE": values(expected),
        "oracle_fixed_optimal_C": float(candidates[fixed.argmin()].item()),
        "oracle_expected_optimal_C": (
            None
            if expected is None
            else float(candidates[expected.argmin()].item())
        ),
        "signed_raw_mse_target_C": controller_step.mse_target,
        "signed_stabilization_target_C": controller_step.stabilization_target,
        "signed_selected_C": actual_selected,
        "signed_selected_exact_candidate_index": selected_index,
        "signed_exploration_expansion_applied": (
            controller_step.exploration_expansion_applied
        ),
        "signed_vs_fixed_oracle_C_distance": (
            abs(actual_selected - float(candidates[fixed.argmin()].item()))
        ),
        "signed_vs_expected_oracle_C_distance": (
            None
            if expected is None
            else abs(actual_selected - float(candidates[expected.argmin()].item()))
        ),
        "signed_selected_fixed_oracle_regret": fixed_regret,
        "signed_selected_expected_oracle_regret": expected_regret,
        "expected_batch_objective": "fixed_iid_size_equal_to_public_B0",
        "fixed_batch_normalizer": "public_expected_batch_size_B0",
    }


__all__ = [
    "CANDIDATE_GRIDS",
    "SELECTION_POLICIES",
    "TAIL_MODES",
    "ControllerSelection",
    "ControllerStep",
    "SignedCDFReconstruction",
    "SignedMSEController",
    "SignedSlackEncoding",
    "SignedSlaClipConfig",
    "TailMeanExcessBounds",
    "build_signed_slack_vectors",
    "candidate_thresholds",
    "extended_vector_norms",
    "noise_variance_for_threshold",
    "oracle_expected_minibatch_risk",
    "oracle_fixed_batch_risk",
    "piecewise_constant_integrals",
    "reconstruct_signed_cdf",
    "reduced_risk_curves",
    "resolve_tail_bounds",
    "select_threshold",
    "signed_slaclip_config_from_namespace",
    "signed_oracle_diagnostics",
]
