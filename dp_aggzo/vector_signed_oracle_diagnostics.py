"""NON-PRIVATE diagnostics for the three-block Vector Signed controller.

This module evaluates the live controller's existing candidate grid against
exact raw per-example coefficient moments.  It is analysis-only: none of the
returned values may influence a release, the privacy accountant, or training.
All raw aggregates use the public expected-batch denominator ``B0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Optional

import torch

from .vector_signed_slaclip import VectorSignedSlaClipResult


def _finite_positive(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _cosines(rows: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    result = torch.full(
        (rows.shape[0],), float("nan"), dtype=rows.dtype, device=rows.device
    )
    row_norms = torch.linalg.vector_norm(rows, dim=1)
    reference_norm = torch.linalg.vector_norm(reference)
    defined = (row_norms > 0) & (reference_norm > 0)
    if bool(defined.any().item()):
        result[defined] = (
            (rows[defined] * reference.unsqueeze(0)).sum(dim=1)
            / (row_norms[defined] * reference_norm)
        )
    return result


@dataclass(frozen=True)
class VectorSignedOracleDiagnosticResult:
    """Exact-current-batch comparison on the live candidate grid.

    Candidate tensors have shape ``[J]`` and first moments have shape
    ``[J, m]``.  ``mu_raw_b0`` and all second moments are sums normalized by
    the public expected batch size ``B0`` rather than the realized size ``B``.
    """

    candidate_thresholds: torch.Tensor
    mu_raw_b0: torch.Tensor
    nu_direct_b0: torch.Tensor
    e_raw_b0: torch.Tensor
    e2_raw_b0: torch.Tensor
    nu_cv_b0: torch.Tensor
    nu_cv_minus_direct_expected: torch.Tensor
    nu_cv_minus_direct_actual: torch.Tensor
    nu_identity_residual: torch.Tensor
    signal_sq_no_release_noise: torch.Tensor
    future_q_no_release_noise: torch.Tensor
    rho_no_release_noise_same_estimator: torch.Tensor
    valid_no_release_noise: torch.Tensor
    mu_abs_error: torch.Tensor
    mu_rel_error: torch.Tensor
    nu_cv_abs_error: torch.Tensor
    nu_cv_rel_error: torch.Tensor
    nu_direct_abs_difference: torch.Tensor
    signal_sq_abs_error: torch.Tensor
    rho_abs_error: torch.Tensor
    v_mu_dp: torch.Tensor
    v_future_direct: torch.Tensor
    reconstruction_dp_noise_inflation: torch.Tensor
    cosine_mu_raw_to_current_raw: Optional[torch.Tensor]
    selected_index_no_release_noise: int
    selected_c_no_release_noise: float
    selected_upper_boundary_no_release_noise: bool


@torch.no_grad()
def compute_vector_signed_oracle_diagnostics(
    coefficients: torch.Tensor,
    candidates: torch.Tensor,
    *,
    current_threshold: float,
    expected_batch_size: float,
    sample_rate: float,
    noise_multiplier: float,
    controller: VectorSignedSlaClipResult,
) -> VectorSignedOracleDiagnosticResult:
    """Compute raw B0-normalized diagnostics without mutating live state.

    Args:
        coefficients: Raw pre-DP coefficient vectors with shape ``[m, B]``.
        candidates: The exact live controller candidate tensor with shape
            ``[J]``.  It is checked against ``controller.candidate_thresholds``
            and never independently regenerated.
        current_threshold: Observation threshold used by the completed release.
        expected_batch_size: Public Poisson normalizer ``B0``.
        sample_rate: Public Poisson sample rate ``q``.
        noise_multiplier: Gaussian multiplier ``sigma``.
        controller: The already-computed live DP controller result.
    """

    if not isinstance(coefficients, torch.Tensor) or coefficients.ndim != 2:
        raise ValueError("coefficients must have shape [m, realized_batch]")
    if coefficients.shape[0] <= 0 or coefficients.shape[1] <= 0:
        raise ValueError("oracle diagnostics require a nonempty coefficient batch")
    if not coefficients.is_floating_point() or not bool(
        torch.isfinite(coefficients).all().item()
    ):
        raise ValueError("coefficients must be finite and floating point")
    if not isinstance(candidates, torch.Tensor) or candidates.ndim != 1:
        raise ValueError("candidates must have shape [J]")
    if candidates.numel() == 0 or not candidates.is_floating_point():
        raise ValueError("candidates must be a nonempty floating tensor")

    current_c = _finite_positive("current_threshold", current_threshold)
    batch0 = _finite_positive("expected_batch_size", expected_batch_size)
    q = float(sample_rate)
    sigma = float(noise_multiplier)
    if not math.isfinite(q) or not 0 < q <= 1:
        raise ValueError("sample_rate must lie in (0, 1]")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("noise_multiplier must be finite and non-negative")

    work = coefficients.detach().to(dtype=torch.float64)
    candidate_values = candidates.detach().to(
        device=work.device, dtype=torch.float64
    )
    live_candidates = controller.candidate_thresholds.detach().to(
        device=work.device, dtype=torch.float64
    )
    if candidate_values.shape != live_candidates.shape or not torch.equal(
        candidate_values, live_candidates
    ):
        raise ValueError("candidates must be the exact live controller grid")
    # The live grid is constructed in the mechanism dtype (normally float32),
    # whereas ``current_threshold`` is retained as a Python float.  After a
    # stabilized threshold update, the float32 right boundary can therefore be
    # a few ulps above the float64 representation of the same public C.  Accept
    # only that dtype-sized roundoff; this diagnostic must not reject the live
    # controller grid or alter it by clamping/rebuilding candidates.
    candidate_eps = torch.finfo(candidates.dtype).eps
    upper_tolerance = 8.0 * float(candidate_eps) * max(1.0, abs(current_c))
    if bool((candidate_values <= 0).any().item()) or bool(
        (candidate_values > current_c + upper_tolerance).any().item()
    ):
        raise ValueError("candidate thresholds must lie in (0, current_threshold]")
    candidate_count = int(candidate_values.numel())
    coefficient_dimension = int(work.shape[0])
    if controller.mu_hat.shape != (candidate_count, coefficient_dimension):
        raise ValueError("controller mu_hat shape does not match [J,m]")
    for name, value in (
        ("nu_hat", controller.nu_hat),
        ("signal_sq_hat", controller.signal_sq_hat),
        ("future_q_hat", controller.future_q_hat),
        ("rho", controller.rho),
        ("valid", controller.valid),
    ):
        if value.shape != candidate_values.shape:
            raise ValueError(f"controller {name} shape does not match candidates")

    norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    tiny = torch.finfo(torch.float64).tiny
    factors = torch.clamp(
        candidate_values.unsqueeze(1) / norms.clamp_min(tiny).unsqueeze(0),
        max=1.0,
    )
    clipped = work.unsqueeze(0) * factors.unsqueeze(1)
    mu_raw_b0 = clipped.sum(dim=2) / batch0
    nu_direct_b0 = clipped.square().sum(dim=1).sum(dim=1) / batch0

    excess = torch.clamp(
        candidate_values.unsqueeze(1) - norms.unsqueeze(0), min=0.0
    )
    e_raw_b0 = excess.sum(dim=1) / batch0
    e2_raw_b0 = excess.square().sum(dim=1) / batch0
    nu_cv_b0 = (
        candidate_values.square()
        - 2.0 * candidate_values * e_raw_b0
        + e2_raw_b0
    )
    realized_batch_size = int(work.shape[1])
    nu_cv_minus_direct_expected = (
        1.0 - realized_batch_size / batch0
    ) * candidate_values.square()
    nu_cv_minus_direct_actual = nu_cv_b0 - nu_direct_b0
    nu_identity_residual = (
        nu_cv_minus_direct_actual - nu_cv_minus_direct_expected
    )
    identity_scale = max(
        1.0,
        float(nu_cv_minus_direct_actual.abs().max().item()),
        float(nu_cv_minus_direct_expected.abs().max().item()),
    )
    identity_tolerance = 256.0 * torch.finfo(torch.float64).eps * identity_scale
    if bool((nu_identity_residual.abs() > identity_tolerance).any().item()):
        raise RuntimeError(
            "nu CV/direct realized-batch mass identity failed numerical audit"
        )

    sampling_weight = (1.0 - q) / batch0
    signal_sq_no_release_noise = (
        mu_raw_b0.square().sum(dim=1) - sampling_weight * nu_cv_b0
    )
    future_q_no_release_noise = (
        signal_sq_no_release_noise
        + sampling_weight * nu_cv_b0
        + coefficient_dimension
        * (sigma * candidate_values / batch0).square()
    )
    rho_no_release_noise = (
        signal_sq_no_release_noise / future_q_no_release_noise
    )
    valid_no_release_noise = (
        torch.isfinite(mu_raw_b0).all(dim=1)
        & torch.isfinite(nu_cv_b0)
        & torch.isfinite(signal_sq_no_release_noise)
        & torch.isfinite(future_q_no_release_noise)
        & torch.isfinite(rho_no_release_noise)
        & (nu_cv_b0 >= 0)
        & (signal_sq_no_release_noise > 0)
        & (future_q_no_release_noise > 0)
    )

    mu_hat = controller.mu_hat.detach().to(
        device=work.device, dtype=torch.float64
    )
    nu_hat = controller.nu_hat.detach().to(
        device=work.device, dtype=torch.float64
    )
    signal_sq_hat = controller.signal_sq_hat.detach().to(
        device=work.device, dtype=torch.float64
    )
    rho_hat = controller.rho.detach().to(device=work.device, dtype=torch.float64)
    epsilon = torch.finfo(torch.float64).eps
    mu_abs_error = torch.linalg.vector_norm(mu_hat - mu_raw_b0, dim=1)
    mu_rel_error = mu_abs_error / torch.clamp(
        torch.linalg.vector_norm(mu_raw_b0, dim=1), min=epsilon
    )
    nu_cv_abs_error = torch.abs(nu_hat - nu_cv_b0)
    nu_cv_rel_error = nu_cv_abs_error / torch.clamp(
        torch.abs(nu_cv_b0), min=epsilon
    )
    nu_direct_abs_difference = torch.abs(nu_hat - nu_direct_b0)
    signal_sq_abs_error = torch.abs(
        signal_sq_hat - signal_sq_no_release_noise
    )
    rho_abs_error = torch.abs(rho_hat - rho_no_release_noise)

    alpha = candidate_values / current_c
    tau = sigma * current_c / batch0
    v_mu_dp = tau * tau * (3.0 * alpha - 2.0 * alpha.square())
    v_future_direct = alpha.square() * tau * tau
    reconstruction_dp_noise_inflation = 3.0 / alpha - 2.0

    if bool(valid_no_release_noise.any().item()):
        maximum = rho_no_release_noise[valid_no_release_noise].max()
        tied = torch.nonzero(
            valid_no_release_noise & (rho_no_release_noise == maximum),
            as_tuple=False,
        ).flatten()
        selected_index = int(tied[-1].item())
        selected_c = float(candidate_values[selected_index].item())
    else:
        selected_index = candidate_count - 1
        selected_c = current_c
    selected_upper = math.isclose(
        selected_c, current_c, rel_tol=1e-12, abs_tol=1e-12
    )

    raw_cosine: Optional[torch.Tensor] = None
    if coefficient_dimension > 1:
        raw_cosine = _cosines(mu_raw_b0, mu_raw_b0[-1])

    return VectorSignedOracleDiagnosticResult(
        candidate_thresholds=candidate_values,
        mu_raw_b0=mu_raw_b0,
        nu_direct_b0=nu_direct_b0,
        e_raw_b0=e_raw_b0,
        e2_raw_b0=e2_raw_b0,
        nu_cv_b0=nu_cv_b0,
        nu_cv_minus_direct_expected=nu_cv_minus_direct_expected,
        nu_cv_minus_direct_actual=nu_cv_minus_direct_actual,
        nu_identity_residual=nu_identity_residual,
        signal_sq_no_release_noise=signal_sq_no_release_noise,
        future_q_no_release_noise=future_q_no_release_noise,
        rho_no_release_noise_same_estimator=rho_no_release_noise,
        valid_no_release_noise=valid_no_release_noise,
        mu_abs_error=mu_abs_error,
        mu_rel_error=mu_rel_error,
        nu_cv_abs_error=nu_cv_abs_error,
        nu_cv_rel_error=nu_cv_rel_error,
        nu_direct_abs_difference=nu_direct_abs_difference,
        signal_sq_abs_error=signal_sq_abs_error,
        rho_abs_error=rho_abs_error,
        v_mu_dp=v_mu_dp,
        v_future_direct=v_future_direct,
        reconstruction_dp_noise_inflation=reconstruction_dp_noise_inflation,
        cosine_mu_raw_to_current_raw=raw_cosine,
        selected_index_no_release_noise=selected_index,
        selected_c_no_release_noise=selected_c,
        selected_upper_boundary_no_release_noise=selected_upper,
    )


__all__ = [
    "VectorSignedOracleDiagnosticResult",
    "compute_vector_signed_oracle_diagnostics",
]
