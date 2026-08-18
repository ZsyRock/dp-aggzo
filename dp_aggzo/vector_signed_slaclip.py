"""Shared three-block Vector Signed SlaClip reconstruction and C controller.

The implementation is coefficient-dimension agnostic: scalar DP-ZO uses
``m=1`` and standard DP-AggZO uses ``m>1``.  All inputs to the reconstruction
are B0-normalized coordinates from one joint Gaussian release.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Dict, List, Optional, Tuple

import torch


def _finite_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _json_floats(values: torch.Tensor) -> List[Optional[float]]:
    result: List[Optional[float]] = []
    for value in values.detach().to(torch.float64).cpu().reshape(-1).tolist():
        number = float(value)
        result.append(number if math.isfinite(number) else None)
    return result


@dataclass(frozen=True)
class VectorSignedSlaClipResult:
    """Post-processing result for one vector Signed SlaClip release.

    Candidate tensors are ordered by increasing, positive, bin-aligned C.
    ``mu_hat`` has shape ``[candidates, m]``; all other candidate tensors have
    shape ``[candidates]``.  Diagnostic cosine tensors are present only for
    ``m>1`` and contain no raw per-example information.
    """

    candidate_thresholds: torch.Tensor
    mu_hat: torch.Tensor
    nu_hat: torch.Tensor
    signal_sq_hat: torch.Tensor
    future_q_hat: torch.Tensor
    rho: torch.Tensor
    valid: torch.Tensor
    selected_index: int
    action: str
    selection_reason: str
    requested_next_c: float
    selected_next_c: float
    selected_upper_boundary: bool
    boundary_reference_index: Optional[int]
    normalized_evidence_gain: Optional[float]
    cdf_bin_lower: torch.Tensor
    cdf_bin_upper: torch.Tensor
    cdf_bin_average_raw: torch.Tensor
    cdf_bin_average_projected: torch.Tensor
    current_clipping_fraction_proxy_raw: float
    current_clipping_fraction_proxy_projected: float
    candidate_cosine_to_current: Optional[torch.Tensor]
    directional_bin_cosine_to_current: Optional[torch.Tensor]

    def as_log_dict(self) -> Dict[str, Any]:
        """Return a compact, strict-JSON-safe summary of released values."""

        return {
            "schema_version": 3,
            "candidate_C": _json_floats(self.candidate_thresholds),
            "mu_norm": _json_floats(torch.linalg.vector_norm(self.mu_hat, dim=1)),
            "nu_hat": _json_floats(self.nu_hat),
            "signal_sq_hat": _json_floats(self.signal_sq_hat),
            "future_Q_hat": _json_floats(self.future_q_hat),
            "rho": _json_floats(self.rho),
            "valid": [bool(value) for value in self.valid.detach().cpu().tolist()],
            "selected_candidate_index": int(self.selected_index),
            "action": self.action,
            "selection_reason": self.selection_reason,
            "requested_next_C": float(self.requested_next_c),
            "selected_next_C": float(self.selected_next_c),
            "selected_upper_boundary": bool(self.selected_upper_boundary),
            "boundary_reference_index": self.boundary_reference_index,
            "normalized_evidence_gain": self.normalized_evidence_gain,
            "radial_cdf": {
                "definition": (
                    "B0_normalized_noisy_bin_average_of_P(||a||<=u); bins_are_"
                    "ordered_from_the_interval_nearest_C_down_to_zero"
                ),
                "bin_lower": _json_floats(self.cdf_bin_lower),
                "bin_upper": _json_floats(self.cdf_bin_upper),
                "bin_average_raw": _json_floats(self.cdf_bin_average_raw),
                "bin_average_projected": _json_floats(
                    self.cdf_bin_average_projected
                ),
                "current_clipping_fraction_proxy_raw": float(
                    self.current_clipping_fraction_proxy_raw
                ),
                "current_clipping_fraction_proxy_projected": float(
                    self.current_clipping_fraction_proxy_projected
                ),
                "clipping_proxy_definition": (
                    "one_minus_top_bin_average_CDF; a DP_safe_top_bin_averaged_"
                    "survival_proxy_not_the_exact_fraction_at_C"
                ),
            },
            "action_policy": {
                "name": "legacy_local_exponential_envelope_v1",
                "C_factor": 1.25,
                "deadband": 0.01,
                "log_EMA_rate": 0.5,
                "max_relative_change": 0.3,
                "expansion_is_exploration_not_identification": True,
            },
            "candidate_cosine_to_current": (
                None
                if self.candidate_cosine_to_current is None
                else _json_floats(self.candidate_cosine_to_current)
            ),
            "directional_bin_cosine_to_current": (
                None
                if self.directional_bin_cosine_to_current is None
                else _json_floats(self.directional_bin_cosine_to_current)
            ),
        }


def _project_nonincreasing_unit_interval(values: torch.Tensor) -> torch.Tensor:
    """Project a one-dimensional sequence onto ``1 >= x_1 >= ... >= x_K >= 0``.

    Vector Signed radial coordinates are ordered from the magnitude interval
    nearest the current threshold down toward zero, so valid CDF bin averages
    are non-increasing in coordinate order.  This is deterministic
    post-processing of the already released Gaussian coordinates.
    """

    if not isinstance(values, torch.Tensor) or values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if values.numel() == 0 or not values.is_floating_point():
        raise ValueError("values must be a nonempty floating tensor")
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("values must be finite")

    clipped = torch.clamp(values.detach(), min=0.0, max=1.0)
    means: List[float] = []
    weights: List[int] = []
    for value in clipped.to(dtype=torch.float64, device="cpu").tolist():
        means.append(float(value))
        weights.append(1)
        while len(means) >= 2 and means[-2] < means[-1]:
            merged_weight = weights[-2] + weights[-1]
            merged_mean = (
                weights[-2] * means[-2] + weights[-1] * means[-1]
            ) / merged_weight
            means[-2:] = [merged_mean]
            weights[-2:] = [merged_weight]
    projected = [
        mean for mean, weight in zip(means, weights) for _ in range(weight)
    ]
    return torch.tensor(projected, dtype=values.dtype, device=values.device)


def build_three_block_query(
    coefficients: torch.Tensor,
    threshold: float,
    slack_vectors: torch.Tensor,
) -> torch.Tensor:
    """Construct the per-example ``[m + 2K + mK, batch]`` joint query.

    ``slack_vectors`` must come from the repository's existing
    :func:`build_slack_vectors`; this function deliberately does not implement
    water filling.  Auxiliary blocks are scaled by ``1/sqrt(3)`` exactly as
    released by the Gaussian mechanism.
    """

    if not isinstance(coefficients, torch.Tensor) or coefficients.ndim != 2:
        raise ValueError("coefficients must have shape [m, batch]")
    if coefficients.shape[0] <= 0 or not coefficients.is_floating_point():
        raise ValueError("coefficients must have a positive floating m dimension")
    if not isinstance(slack_vectors, torch.Tensor) or slack_vectors.ndim != 2:
        raise ValueError("slack_vectors must have shape [K, batch]")
    if slack_vectors.shape[0] <= 0 or slack_vectors.shape[1] != coefficients.shape[1]:
        raise ValueError("slack_vectors must have shape [K, batch]")
    if slack_vectors.device != coefficients.device:
        raise ValueError("coefficients and slack_vectors must share a device")
    if not bool(torch.isfinite(coefficients).all().item()) or not bool(
        torch.isfinite(slack_vectors).all().item()
    ):
        raise ValueError("query inputs must be finite")

    clip = _finite_positive("threshold", threshold)
    bins = int(slack_vectors.shape[0])
    lambda_t = clip / math.sqrt(bins)
    norms = torch.linalg.vector_norm(coefficients, ord=2, dim=0)
    tiny = torch.finfo(coefficients.dtype).tiny
    factors = torch.clamp(clip / norms.clamp_min(tiny), max=1.0)
    clipped = coefficients * factors.unsqueeze(0)
    unit = torch.where(
        (norms > 0).unsqueeze(0),
        coefficients / norms.clamp_min(tiny).unsqueeze(0),
        torch.zeros_like(coefficients),
    )
    quadratic = slack_vectors.square() / lambda_t
    directional = slack_vectors.unsqueeze(1) * unit.unsqueeze(0)
    inverse_sqrt_three = 1.0 / math.sqrt(3.0)
    return torch.cat(
        (
            clipped,
            slack_vectors * inverse_sqrt_three,
            quadratic * inverse_sqrt_three,
            directional.reshape(bins * coefficients.shape[0], coefficients.shape[1])
            * inverse_sqrt_three,
        ),
        dim=0,
    )


def split_scaled_auxiliary_blocks(
    query: torch.Tensor, coefficient_dimension: int, num_bins: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return scaled radial, quadratic, and ``[K,m,batch]`` direction blocks."""

    m = int(coefficient_dimension)
    bins = int(num_bins)
    expected = m + 2 * bins + m * bins
    if query.ndim != 2 or query.shape[0] != expected:
        raise ValueError("joint query dimension does not match m + 2K + mK")
    radial = query[m : m + bins]
    quadratic = query[m + bins : m + 2 * bins]
    directional = query[m + 2 * bins :].reshape(bins, m, query.shape[1])
    return radial, quadratic, directional


def _cosines(rows: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    result = torch.full(
        (rows.shape[0],),
        float("nan"),
        dtype=rows.dtype,
        device=rows.device,
    )
    reference_norm = torch.linalg.vector_norm(reference)
    row_norms = torch.linalg.vector_norm(rows, dim=1)
    defined = (row_norms > 0) & (reference_norm > 0)
    if bool(defined.any().item()):
        result[defined] = (
            (rows[defined] * reference.unsqueeze(0)).sum(dim=1)
            / (row_norms[defined] * reference_norm)
        )
    return result


def select_legacy_envelope_action(
    candidates: torch.Tensor,
    rho: torch.Tensor,
    valid: torch.Tensor,
    *,
    current_threshold: float,
    c_min: float,
    c_max: float,
    c_factor: float = 1.25,
    deadband: float = 0.01,
    log_ema_rate: float = 0.5,
    max_relative_change: float = 0.3,
) -> Tuple[int, str, str, float, float, bool, Optional[int], Optional[float]]:
    """Apply the legacy local exponential C-action envelope to rho scores.

    The DP-safe three-block reconstruction and its rho values are unchanged.
    This post-processing layer only converts those scores into a local action:

    * a clearly better lower aligned candidate requests a decrease;
    * a right-boundary winner must also beat the aligned candidate nearest
      ``C/1.25`` by the one-percent deadband before requesting exploratory
      expansion to ``1.25*C``;
    * invalid or weak evidence holds C.

    The request then uses the legacy log-EMA and relative-change envelope.  An
    expansion is explicitly exploratory because the current release identifies
    moments only for candidates at or below ``current_threshold``.
    """

    if not isinstance(candidates, torch.Tensor) or candidates.ndim != 1:
        raise ValueError("candidates must be one-dimensional")
    if candidates.numel() == 0 or rho.shape != candidates.shape:
        raise ValueError("rho must match a nonempty candidate tensor")
    if not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool:
        raise TypeError("valid must be a boolean tensor")
    if valid.shape != candidates.shape:
        raise ValueError("valid must match candidates")
    if bool((candidates <= 0).any().item()) or bool(
        (candidates[1:] <= candidates[:-1]).any().item()
    ):
        raise ValueError("candidates must be positive and strictly increasing")

    current_c = _finite_positive("current_threshold", current_threshold)
    minimum_c = _finite_positive("c_min", c_min)
    maximum_c = _finite_positive("c_max", c_max)
    factor = _finite_positive("c_factor", c_factor)
    if factor <= 1.0:
        raise ValueError("c_factor must exceed one")
    if minimum_c > current_c or maximum_c < current_c:
        raise ValueError("current threshold must lie inside [c_min, c_max]")
    if not math.isfinite(deadband) or not 0.0 <= deadband <= 1.0:
        raise ValueError("deadband must lie in [0, 1]")
    if not math.isfinite(log_ema_rate) or not 0.0 < log_ema_rate <= 1.0:
        raise ValueError("log_ema_rate must lie in (0, 1]")
    if not math.isfinite(max_relative_change) or max_relative_change <= 0.0:
        raise ValueError("max_relative_change must be positive")

    boundary = int(candidates.numel() - 1)
    tolerance = 64.0 * torch.finfo(candidates.dtype).eps * max(1.0, current_c)
    if not math.isclose(
        float(candidates[boundary].item()),
        current_c,
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise ValueError("the current threshold must be the candidate right boundary")

    selected = boundary
    action = "hold"
    reason = "no_valid_candidate"
    requested = current_c
    reference_index: Optional[int] = None
    evidence_gain: Optional[float] = None
    finite_valid = valid & torch.isfinite(rho)
    if bool(finite_valid.any().item()):
        maximum = rho[finite_valid].max()
        tied = torch.nonzero(
            finite_valid & (rho == maximum), as_tuple=False
        ).flatten()
        selected = int(tied[-1].item())
        if not bool(finite_valid[boundary].item()):
            selected = boundary
            reason = "invalid_current_boundary"
        elif selected < boundary:
            scale = max(
                abs(float(rho[selected].item())),
                abs(float(rho[boundary].item())),
                torch.finfo(torch.float64).tiny,
            )
            evidence_gain = (
                float(rho[selected].item()) - float(rho[boundary].item())
            ) / scale
            if evidence_gain > deadband:
                action = "decrease"
                reason = "lower_aligned_candidate_improves_rho"
                requested = float(candidates[selected].item())
            else:
                reason = "lower_candidate_improvement_within_deadband"
        elif boundary > 0:
            target_left = current_c / factor
            left = candidates[:boundary]
            reference_index = int(
                torch.argmin(
                    torch.abs(torch.log(left / target_left))
                ).item()
            )
            if not bool(finite_valid[reference_index].item()):
                reason = "invalid_left_boundary_reference"
            else:
                scale = max(
                    abs(float(rho[boundary].item())),
                    abs(float(rho[reference_index].item())),
                    torch.finfo(torch.float64).tiny,
                )
                evidence_gain = (
                    float(rho[boundary].item())
                    - float(rho[reference_index].item())
                ) / scale
                if evidence_gain > deadband:
                    action = "expand"
                    reason = "rho_improves_toward_right_boundary"
                    requested = current_c * factor
                else:
                    reason = "right_boundary_improvement_within_deadband"
        else:
            reason = "no_left_boundary_reference"

    requested = max(minimum_c, min(maximum_c, requested))
    applied = math.exp(
        (1.0 - log_ema_rate) * math.log(current_c)
        + log_ema_rate * math.log(requested)
    )
    relative_factor = 1.0 + max_relative_change
    applied = max(
        current_c / relative_factor,
        min(current_c * relative_factor, applied),
    )
    applied = max(minimum_c, min(maximum_c, applied))
    upper = selected == boundary
    return (
        selected,
        action,
        reason,
        float(requested),
        float(applied),
        upper,
        reference_index,
        evidence_gain,
    )


def reconstruct_and_select_threshold(
    main_release: torch.Tensor,
    scaled_radial_release: torch.Tensor,
    scaled_quadratic_release: torch.Tensor,
    scaled_directional_release: torch.Tensor,
    *,
    current_threshold: float,
    c_min: float,
    c_max: float,
    expected_batch_size: float,
    sample_rate: float,
    noise_multiplier: float,
) -> VectorSignedSlaClipResult:
    """Reconstruct aligned moments and select the next local C action.

    The supplied auxiliary releases still carry their joint-query
    ``1/sqrt(3)`` scaling.  This function removes it before applying the exact
    affine moment identities and the Poisson population-moment correction.

    The specified ``c_j**2`` intercept treats these B0-normalized releases as
    population-moment estimators.  It is exact for a realized batch whose size
    equals B0 and unbiased over Poisson sampling when ``B0=qN``; for a realized
    batch of another size it is not the exact conditional finite-batch second
    moment (which would use ``(B/B0)*c_j**2``).
    """

    if not isinstance(main_release, torch.Tensor) or main_release.ndim != 1:
        raise ValueError("main_release must have shape [m]")
    if (
        not isinstance(scaled_radial_release, torch.Tensor)
        or scaled_radial_release.ndim != 1
    ):
        raise ValueError("scaled_radial_release must have shape [K]")
    if (
        not isinstance(scaled_quadratic_release, torch.Tensor)
        or scaled_quadratic_release.shape != scaled_radial_release.shape
    ):
        raise ValueError("scaled_quadratic_release must have shape [K]")
    if (
        not isinstance(scaled_directional_release, torch.Tensor)
        or scaled_directional_release.ndim != 2
    ):
        raise ValueError("scaled_directional_release must have shape [K,m]")
    bins = int(scaled_radial_release.numel())
    m = int(main_release.numel())
    if bins <= 0 or m <= 0 or scaled_directional_release.shape != (bins, m):
        raise ValueError("release shapes do not define positive K and m")

    current_c = _finite_positive("current_threshold", current_threshold)
    minimum_c = _finite_positive("c_min", c_min)
    if minimum_c > current_c:
        raise ValueError("c_min cannot exceed current_threshold")
    maximum_c = _finite_positive("c_max", c_max)
    if maximum_c < current_c:
        raise ValueError("c_max cannot be below current_threshold")
    batch0 = _finite_positive("expected_batch_size", expected_batch_size)
    sigma = float(noise_multiplier)
    q = float(sample_rate)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("noise_multiplier must be finite and non-negative")
    if not math.isfinite(q) or not 0 < q <= 1:
        raise ValueError("sample_rate must lie in (0, 1]")

    dtype = main_release.dtype
    device = main_release.device
    for name, tensor in (
        ("scaled_radial_release", scaled_radial_release),
        ("scaled_quadratic_release", scaled_quadratic_release),
        ("scaled_directional_release", scaled_directional_release),
    ):
        if tensor.dtype != dtype or tensor.device != device:
            raise ValueError(f"{name} must share main_release dtype and device")

    unscale = math.sqrt(3.0)
    radial = scaled_radial_release * unscale
    quadratic = scaled_quadratic_release * unscale
    directional = scaled_directional_release * unscale
    lambda_t = current_c / math.sqrt(bins)
    cdf_bin_index = torch.arange(1, bins + 1, dtype=dtype, device=device)
    cdf_bin_upper = current_c - (cdf_bin_index - 1.0) * (current_c / bins)
    cdf_bin_lower = current_c - cdf_bin_index * (current_c / bins)
    cdf_bin_average_raw = radial / lambda_t
    cdf_bin_average_projected = _project_nonincreasing_unit_interval(
        cdf_bin_average_raw
    )
    clipping_fraction_proxy_raw = 1.0 - float(cdf_bin_average_raw[0].item())
    clipping_fraction_proxy_projected = 1.0 - float(
        cdf_bin_average_projected[0].item()
    )
    all_j = torch.arange(1, bins + 1, dtype=torch.int64, device=device)
    all_candidates = all_j.to(dtype=dtype) * (current_c / bins)
    keep = all_candidates >= minimum_c
    keep[-1] = True
    candidate_j = all_j[keep]
    candidates = all_candidates[keep]

    total_directional = directional.sum(dim=0)
    mu_rows = []
    nu_values = []
    for j_tensor, candidate in zip(candidate_j, candidates):
        j = int(j_tensor.item())
        alpha = candidate / current_c
        tail_directional = directional[bins - j :].sum(dim=0)
        mu_rows.append(
            alpha * main_release
            + (alpha * total_directional - tail_directional) / math.sqrt(bins)
        )

        radial_tail = radial[bins - j :]
        quadratic_tail = quadratic[bins - j :]
        offsets = torch.arange(j, dtype=dtype, device=device)
        excess = radial_tail.sum() / math.sqrt(bins)
        excess_sq = (
            lambda_t * quadratic_tail.sum()
            + 2.0 * lambda_t * (offsets * radial_tail).sum()
        ) / bins
        nu_values.append(candidate.square() - 2.0 * candidate * excess + excess_sq)

    mu_hat = torch.stack(mu_rows, dim=0)
    nu_hat = torch.stack(nu_values, dim=0)
    alpha = candidates / current_c
    tau = sigma * current_c / batch0
    v_mu_dp = tau * tau * (3.0 * alpha - 2.0 * alpha.square())
    mu_norm_sq = mu_hat.square().sum(dim=1)
    sampling_term = ((1.0 - q) / batch0) * nu_hat
    signal_sq_hat = mu_norm_sq - sampling_term - m * v_mu_dp
    future_q_hat = (
        signal_sq_hat
        + sampling_term
        + m * (sigma * candidates / batch0).square()
    )
    rho = signal_sq_hat / future_q_hat
    valid = (
        torch.isfinite(mu_hat).all(dim=1)
        & torch.isfinite(nu_hat)
        & torch.isfinite(signal_sq_hat)
        & torch.isfinite(future_q_hat)
        & torch.isfinite(rho)
        & (nu_hat >= 0)
        & (signal_sq_hat > 0)
        & (future_q_hat > 0)
    )

    (
        selected_index,
        action,
        selection_reason,
        requested_c,
        selected_c,
        upper,
        boundary_reference_index,
        evidence_gain,
    ) = select_legacy_envelope_action(
        candidates,
        rho,
        valid,
        current_threshold=current_c,
        c_min=minimum_c,
        c_max=maximum_c,
    )

    candidate_cosine: Optional[torch.Tensor] = None
    directional_cosine: Optional[torch.Tensor] = None
    if m > 1:
        reference = mu_hat[-1]
        candidate_cosine = _cosines(mu_hat, reference)
        directional_cosine = _cosines(directional, reference)

    return VectorSignedSlaClipResult(
        candidate_thresholds=candidates,
        mu_hat=mu_hat,
        nu_hat=nu_hat,
        signal_sq_hat=signal_sq_hat,
        future_q_hat=future_q_hat,
        rho=rho,
        valid=valid,
        selected_index=selected_index,
        action=action,
        selection_reason=selection_reason,
        requested_next_c=float(requested_c),
        selected_next_c=float(selected_c),
        selected_upper_boundary=upper,
        boundary_reference_index=boundary_reference_index,
        normalized_evidence_gain=evidence_gain,
        cdf_bin_lower=cdf_bin_lower,
        cdf_bin_upper=cdf_bin_upper,
        cdf_bin_average_raw=cdf_bin_average_raw,
        cdf_bin_average_projected=cdf_bin_average_projected,
        current_clipping_fraction_proxy_raw=clipping_fraction_proxy_raw,
        current_clipping_fraction_proxy_projected=(
            clipping_fraction_proxy_projected
        ),
        candidate_cosine_to_current=candidate_cosine,
        directional_bin_cosine_to_current=directional_cosine,
    )


__all__ = [
    "VectorSignedSlaClipResult",
    "build_three_block_query",
    "reconstruct_and_select_threshold",
    "select_legacy_envelope_action",
    "split_scaled_auxiliary_blocks",
]
