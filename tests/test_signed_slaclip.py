import math
from dataclasses import replace

import pytest
import torch

import dp_aggzo.signed_slaclip as signed_module
from dp_aggzo.signed_slaclip import (
    SignedMSEController,
    SignedSlaClipConfig,
    build_signed_slack_vectors,
    candidate_thresholds,
    extended_vector_norms,
    oracle_expected_minibatch_risk,
    oracle_fixed_batch_risk,
    reconstruct_signed_cdf,
    reduced_risk_curves,
    resolve_tail_bounds,
    select_threshold,
    signed_oracle_diagnostics,
)


def _exact_no_noise_reconstruction(
    scales: torch.Tensor,
    *,
    threshold: float = 1.0,
    num_bins: int = 4,
    project: bool = True,
):
    """Build the joint release with B0 equal to this deterministic batch size."""

    assert scales.ndim == 1 and scales.numel() > 0
    encoding = build_signed_slack_vectors(scales, threshold, num_bins)
    batch = float(scales.numel())
    main = torch.clamp(scales, -threshold, threshold).sum().reshape(1) / batch
    positive = encoding.positive.sum(dim=1) / (batch * encoding.lambda_t)
    negative = encoding.negative.sum(dim=1) / (batch * encoding.lambda_t)
    reconstruction = reconstruct_signed_cdf(
        main,
        positive,
        negative,
        threshold,
        project=project,
    )
    return encoding, reconstruction


def _absolute_controller_config(**overrides) -> SignedSlaClipConfig:
    arguments = {
        "enabled": True,
        "num_bins": 4,
        "controller_enabled": True,
        "tail_mode": "absolute",
        "m_plus_lower": 0.0,
        "m_plus_upper": 0.0,
        "m_minus_lower": 0.0,
        "m_minus_upper": 0.0,
        "tail_grid_size": 2,
        "epsilon": 0.0,
        "relative_epsilon": False,
        "ema_rate": 1.0,
        "min_c": 1e-8,
        "max_relative_change": None,
    }
    arguments.update(overrides)
    return SignedSlaClipConfig(**arguments)


@pytest.mark.parametrize(
    "threshold,num_bins",
    [(1.0, 1), (1.0, 4), (2.5, 40), (1e-12, 7)],
)
def test_water_filling_sum_identity_and_signed_block_exclusivity(
    threshold, num_bins
):
    scales = torch.tensor(
        [
            -2.0 * threshold,
            -threshold,
            -0.63 * threshold,
            -0.0,
            0.17 * threshold,
            threshold,
            3.0 * threshold,
        ],
        dtype=torch.float64,
    )

    encoding = build_signed_slack_vectors(scales, threshold, num_bins)

    expected_slack_mass = torch.relu(threshold - scales.abs())
    torch.testing.assert_close(
        encoding.slack.sum(dim=0) / math.sqrt(num_bins),
        expected_slack_mass,
        rtol=2e-12,
        atol=max(1e-15, threshold * 2e-12),
    )
    torch.testing.assert_close(
        encoding.positive * encoding.negative,
        torch.zeros_like(encoding.slack),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        encoding.positive + encoding.negative,
        encoding.slack,
        rtol=0,
        atol=0,
    )
    # h(0)=+1: zero belongs to the positive block only.
    assert bool((encoding.positive[:, 3] > 0).any().item())
    assert bool((encoding.negative[:, 3] == 0).all().item())


@pytest.mark.parametrize(
    "threshold,num_bins",
    [(1.0, 1), (1.0, 4), (0.03125, 40), (1e-12, 9)],
)
def test_extended_norm_bound_and_sign_identity_on_deterministic_edges(
    threshold, num_bins
):
    scales = torch.tensor(
        [
            -3.0 * threshold,
            -threshold,
            -0.999 * threshold,
            -0.25 * threshold,
            0.0,
            0.25 * threshold,
            0.999 * threshold,
            threshold,
            3.0 * threshold,
        ],
        dtype=torch.float64,
    )
    encoding = build_signed_slack_vectors(scales, threshold, num_bins)

    norms = extended_vector_norms(scales, encoding, threshold)
    assert float(norms.max().item()) <= threshold * (1.0 + 3e-12)

    clipped = torch.clamp(scales, -threshold, threshold)
    signed_slack = (
        encoding.positive - encoding.negative
    ).sum(dim=0) / math.sqrt(num_bins)
    sign = torch.where(scales >= 0, torch.ones_like(scales), -torch.ones_like(scales))
    torch.testing.assert_close(
        clipped + signed_slack,
        threshold * sign,
        rtol=3e-12,
        atol=max(1e-15, threshold * 3e-12),
    )

    # At and beyond the boundary no slack coordinate may remain nonzero.
    boundary_or_tail = scales.abs() >= threshold
    assert bool((encoding.slack[:, boundary_or_tail] == 0).all().item())


@pytest.mark.parametrize("num_bins", [1, 3, 40])
def test_extended_norm_bound_randomized_property(num_bins):
    generator = torch.Generator().manual_seed(5100 + num_bins)
    threshold = 0.73
    scales = torch.randn(4096, generator=generator, dtype=torch.float64) * 3.0
    encoding = build_signed_slack_vectors(scales, threshold, num_bins)

    norms = extended_vector_norms(scales, encoding, threshold)

    assert bool(torch.isfinite(norms).all().item())
    assert float(norms.max().item()) <= threshold + 2e-12
    assert bool(((encoding.positive > 0) & (encoding.negative > 0)).any().item()) is False


def test_no_noise_signed_cdf_reconstruction_recovers_bin_averages_and_order():
    threshold = 1.0
    num_bins = 4
    scales = torch.tensor(
        [-1.20, -0.90, -0.40, 0.0, 0.20, 0.70, 1.40],
        dtype=torch.float64,
    )
    _, reconstruction = _exact_no_noise_reconstruction(
        scales, threshold=threshold, num_bins=num_bins, project=False
    )

    lower = torch.arange(num_bins, dtype=scales.dtype) / num_bins
    upper = lower + 1.0 / num_bins
    width = upper - lower

    # For u uniform in a bin, the bin average of 1{|Delta| <= u} is this
    # fractional coverage.  The sub-CDFs use the full batch denominator.
    coverage = torch.clamp(
        (upper.view(-1, 1) - scales.abs().view(1, -1)) / width.view(-1, 1),
        min=0.0,
        max=1.0,
    )
    positive_mask = (scales >= 0).to(scales.dtype).view(1, -1)
    negative_mask = (scales < 0).to(scales.dtype).view(1, -1)
    expected_plus = (coverage * positive_mask).mean(dim=1)
    expected_minus = (coverage * negative_mask).mean(dim=1)

    torch.testing.assert_close(reconstruction.bin_lower, lower)
    torch.testing.assert_close(reconstruction.bin_upper, upper)
    torch.testing.assert_close(reconstruction.raw_f_plus, expected_plus)
    torch.testing.assert_close(reconstruction.raw_f_minus, expected_minus)
    assert bool((reconstruction.bin_lower[1:] > reconstruction.bin_lower[:-1]).all())
    assert reconstruction.pi_plus == pytest.approx(4.0 / 7.0)
    assert reconstruction.pi_minus == pytest.approx(3.0 / 7.0)
    torch.testing.assert_close(
        reconstruction.s_abs,
        1.0 - expected_plus - expected_minus,
    )


def test_signed_cdf_supports_fixed_batch_mass_under_B0_normalization():
    scales = torch.tensor([-0.8, -0.2, 0.1, 0.6], dtype=torch.float64)
    threshold = 1.0
    num_bins = 4
    expected_batch_size = 8.0
    mass = scales.numel() / expected_batch_size
    encoding = build_signed_slack_vectors(scales, threshold, num_bins)
    reconstruction = reconstruct_signed_cdf(
        torch.clamp(scales, -threshold, threshold).sum().reshape(1)
        / expected_batch_size,
        encoding.positive.sum(dim=1)
        / (expected_batch_size * encoding.lambda_t),
        encoding.negative.sum(dim=1)
        / (expected_batch_size * encoding.lambda_t),
        threshold,
        project=False,
        total_mass=mass,
    )

    assert reconstruction.total_mass == pytest.approx(mass)
    assert reconstruction.pi_plus + reconstruction.pi_minus == pytest.approx(mass)
    torch.testing.assert_close(
        reconstruction.s_abs,
        torch.full_like(reconstruction.f_abs, mass) - reconstruction.f_abs,
    )


def test_cdf_projection_reverses_encoding_order_and_enforces_pava_bounds():
    # Equal block sums make the released sign imbalance exactly zero, so both
    # sub-CDFs have the public upper bound pi=1/2.  These deliberately noisy
    # coordinates violate both bounds and monotonicity after order reversal.
    encoding_order = torch.tensor([1.4, -0.2, 0.8, 0.1], dtype=torch.float64)
    reconstruction = reconstruct_signed_cdf(
        torch.tensor([0.0], dtype=torch.float64),
        encoding_order,
        encoding_order.clone(),
        1.0,
        project=True,
    )

    torch.testing.assert_close(
        reconstruction.raw_f_plus, torch.flip(encoding_order, dims=(0,))
    )
    assert reconstruction.pi_plus == pytest.approx(0.5)
    assert reconstruction.pi_minus == pytest.approx(0.5)
    for projected, survival in (
        (reconstruction.projected_f_plus, reconstruction.s_plus),
        (reconstruction.projected_f_minus, reconstruction.s_minus),
    ):
        assert bool((projected >= 0).all().item())
        assert bool((projected <= 0.5).all().item())
        assert bool((projected[1:] >= projected[:-1]).all().item())
        assert bool((survival >= 0).all().item())
        assert bool((survival[1:] <= survival[:-1]).all().item())


def test_reduced_risk_differences_and_argmin_match_known_discrete_distribution():
    # All sub-C_t masses lie on bin boundaries.  Thus survival is constant in
    # each open bin and the piecewise-constant quadrature is exact.  The only
    # difference from the full oracle risk is the omitted, C-independent tail
    # second moment above C_t.
    scales = torch.tensor(
        [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5],
        dtype=torch.float64,
    )
    _, reconstruction = _exact_no_noise_reconstruction(scales)
    candidates = reconstruction.bin_upper
    m_plus = torch.relu(scales - 1.0).mean()
    m_minus = torch.relu(-scales - 1.0).mean()
    tails = torch.stack((m_plus, m_minus)).reshape(1, 2)

    estimated = reduced_risk_curves(
        reconstruction,
        candidates,
        tails,
        current_threshold=1.0,
        expected_batch_size=4.0,
        noise_multiplier=0.3,
    )[0]
    oracle = oracle_expected_minibatch_risk(
        scales,
        candidates,
        expected_batch_size=4.0,
        noise_multiplier=0.3,
    )

    torch.testing.assert_close(
        estimated - estimated[-1],
        oracle - oracle[-1],
        rtol=2e-12,
        atol=2e-12,
    )
    assert int(estimated.argmin().item()) == int(oracle.argmin().item())
    omitted = torch.relu(scales.abs() - 1.0).square().mean() / 4.0
    torch.testing.assert_close(oracle - estimated, torch.full_like(oracle, omitted))


def test_reduced_risk_matches_asymmetric_signed_distribution():
    # This deliberately has nonzero signed residual mean and unequal positive
    # and negative tail excess, so it exercises D(u) and M_plus-M_minus rather
    # than only the absolute-survival/second-moment terms.
    scales = torch.tensor(
        [-1.5, -0.5, -0.25, 0.0, 0.25, 0.75, 1.0, 1.5, 2.0, 2.0],
        dtype=torch.float64,
    )
    _, reconstruction = _exact_no_noise_reconstruction(scales)
    candidates = reconstruction.bin_upper
    tails = torch.stack(
        (
            torch.relu(scales - 1.0).mean(),
            torch.relu(-scales - 1.0).mean(),
        )
    ).reshape(1, 2)
    assert tails[0, 0] != tails[0, 1]

    estimated = reduced_risk_curves(
        reconstruction,
        candidates,
        tails,
        current_threshold=1.0,
        expected_batch_size=7.0,
        noise_multiplier=0.4,
    )[0]
    oracle = oracle_expected_minibatch_risk(
        scales,
        candidates,
        expected_batch_size=7.0,
        noise_multiplier=0.4,
    )
    omitted = torch.relu(scales.abs() - 1.0).square().mean() / 7.0
    torch.testing.assert_close(
        oracle - estimated,
        torch.full_like(oracle, omitted),
        rtol=2e-12,
        atol=2e-12,
    )


def test_candidate_grid_clamps_float32_boundary_and_risk_rejects_out_of_window():
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([0.0], dtype=torch.float32), threshold=0.1, num_bins=3
    )
    candidates = candidate_thresholds(
        reconstruction,
        current_threshold=0.1,
        min_c=1e-8,
        mode="bin_boundaries",
        dense_grid_size=5,
    )
    expected_ct = candidates.new_tensor(0.1)
    assert candidates[-1].item() == expected_ct.item()
    assert bool((candidates <= expected_ct).all().item())
    with pytest.raises(ValueError, match="0 < C <= current_threshold"):
        reduced_risk_curves(
            reconstruction,
            torch.tensor([0.11], dtype=torch.float32),
            torch.zeros((1, 2), dtype=torch.float32),
            current_threshold=0.1,
            expected_batch_size=1.0,
            noise_multiplier=0.0,
        )


def test_continuous_tail_identification_covers_interior_optimum_and_robust_regret():
    # This controlled sketch has a candidate (C=.75) that is optimal in the
    # interior of the continuous tail rectangle but at none of its four
    # corners.  A corner-only identified interval would therefore be false.
    scales = torch.tensor([0.75, 1.5, 1.5, 1.5], dtype=torch.float64)
    _, reconstruction = _exact_no_noise_reconstruction(scales)
    config = _absolute_controller_config(
        m_plus_upper=0.5,
        m_minus_upper=0.5,
        tail_grid_size=2,
        epsilon=0.25,
    )

    selection = select_threshold(
        reconstruction,
        config,
        current_threshold=1.0,
        expected_batch_size=8.0,
        noise_multiplier=0.1,
    )

    torch.testing.assert_close(
        selection.candidates,
        torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64),
    )
    assert selection.scenario_optimum_mask.any(dim=0).tolist() == [
        False,
        True,
        False,
        True,
    ]
    assert selection.continuous_optimum_mask.tolist() == [False, True, True, True]
    assert selection.identified_lower == pytest.approx(0.5)
    assert selection.identified_upper == pytest.approx(1.0)

    # Independently sample the full tail box: every optimum found must be in
    # the exact affine-half-plane mask, including the interior C=.75 optimum.
    tail_axis = torch.linspace(0.0, 0.5, 101, dtype=torch.float64)
    dense_scenarios = torch.cartesian_prod(tail_axis, tail_axis)
    dense_risk = reduced_risk_curves(
        reconstruction,
        selection.candidates,
        dense_scenarios,
        current_threshold=1.0,
        expected_batch_size=8.0,
        noise_multiplier=0.1,
    )
    dense_optimum = dense_risk <= dense_risk.min(dim=1, keepdim=True).values + 1e-13
    assert bool(dense_optimum[:, 2].any().item())
    assert bool(
        (dense_optimum.any(dim=0) & ~selection.continuous_optimum_mask).any().item()
    ) is False

    corners = torch.tensor(
        [[0.0, 0.0], [0.0, 0.5], [0.5, 0.0], [0.5, 0.5]],
        dtype=torch.float64,
    )
    corner_risk = reduced_risk_curves(
        reconstruction,
        selection.candidates,
        corners,
        current_threshold=1.0,
        expected_batch_size=8.0,
        noise_multiplier=0.1,
    )
    expected_regret = (
        corner_risk - corner_risk.min(dim=1, keepdim=True).values
    ).max(dim=0).values
    torch.testing.assert_close(selection.worst_case_regret, expected_regret)
    assert selection.robust_mask.tolist() == [False, False, True, True]
    torch.testing.assert_close(
        selection.robust_values,
        torch.tensor([0.75, 1.0], dtype=torch.float64),
    )
    assert selection.robust_contiguous is True
    assert selection.robust_lower == pytest.approx(0.75)
    assert selection.robust_upper == pytest.approx(1.0)


def test_tail_optimum_and_robust_sets_preserve_exact_ties():
    # Delta=0 has no clipping residual.  With B=1, sigma=0, and zero tails,
    # every positive bin boundary has exactly zero reduced risk.
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([0.0], dtype=torch.float64)
    )
    selection = select_threshold(
        reconstruction,
        _absolute_controller_config(),
        current_threshold=1.0,
        expected_batch_size=1.0,
        noise_multiplier=0.0,
    )

    assert bool(selection.scenario_optimum_mask.all().item())
    assert bool(selection.continuous_optimum_mask.all().item())
    assert bool(selection.robust_mask.all().item())
    assert selection.identified_lower == pytest.approx(0.25)
    assert selection.identified_upper == pytest.approx(1.0)
    assert selection.robust_lower == pytest.approx(0.25)
    assert selection.robust_upper == pytest.approx(1.0)
    assert selection.minimax_regret == pytest.approx(0.0)


def test_noncontiguous_robust_set_preserves_full_discrete_values(monkeypatch):
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([0.0], dtype=torch.float64)
    )

    def artificial_risk(
        reconstruction,
        candidates,
        tail_scenarios,
        **kwargs,
    ):
        row = candidates.new_tensor([0.0, 2.0, 0.0, 2.0])
        return row.repeat(tail_scenarios.shape[0], 1)

    monkeypatch.setattr(signed_module, "reduced_risk_curves", artificial_risk)
    selection = select_threshold(
        reconstruction,
        _absolute_controller_config(),
        current_threshold=1.0,
        expected_batch_size=1.0,
        noise_multiplier=0.0,
    )
    assert selection.robust_mask.tolist() == [True, False, True, False]
    assert selection.robust_values.tolist() == pytest.approx([0.25, 0.75])
    assert selection.robust_contiguous is False
    assert selection.robust_lower == pytest.approx(0.25)
    assert selection.robust_upper == pytest.approx(0.75)


def test_tail_bound_modes_resolve_to_unconditional_mean_excess_units():
    absolute = _absolute_controller_config(
        m_plus_lower=1.0,
        m_plus_upper=2.0,
        m_minus_lower=3.0,
        m_minus_upper=4.0,
    )
    assert resolve_tail_bounds(absolute, 10.0).as_dict() == {
        "m_plus_lower": 1.0,
        "m_plus_upper": 2.0,
        "m_minus_lower": 3.0,
        "m_minus_upper": 4.0,
        "source_mode": "absolute",
    }

    normalized = SignedSlaClipConfig(
        enabled=True,
        controller_enabled=True,
        tail_mode="normalized",
        alpha_plus_lower=0.1,
        alpha_plus_upper=0.2,
        alpha_minus_lower=0.3,
        alpha_minus_upper=0.4,
    )
    resolved = resolve_tail_bounds(normalized, 10.0)
    assert (
        resolved.m_plus_lower,
        resolved.m_plus_upper,
        resolved.m_minus_lower,
        resolved.m_minus_upper,
    ) == pytest.approx((1.0, 2.0, 3.0, 4.0))

    product = SignedSlaClipConfig(
        enabled=True,
        controller_enabled=True,
        tail_mode="probability_times_conditional",
        tail_probability_plus_lower=0.1,
        tail_probability_plus_upper=0.2,
        tail_probability_minus_lower=0.3,
        tail_probability_minus_upper=0.4,
        conditional_excess_plus_lower=2.0,
        conditional_excess_plus_upper=3.0,
        conditional_excess_minus_lower=4.0,
        conditional_excess_minus_upper=5.0,
    )
    resolved = resolve_tail_bounds(product, 10.0)
    assert (
        resolved.m_plus_lower,
        resolved.m_plus_upper,
        resolved.m_minus_lower,
        resolved.m_minus_upper,
    ) == pytest.approx((0.2, 0.6, 1.2, 2.0))


def test_non_degenerate_tail_rectangle_requires_at_least_two_grid_points():
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([0.0], dtype=torch.float64)
    )
    config = _absolute_controller_config(
        m_plus_upper=1.0,
        tail_grid_size=1,
    )
    with pytest.raises(ValueError, match="at least 2"):
        select_threshold(
            reconstruction,
            config,
            current_threshold=1.0,
            expected_batch_size=1.0,
            noise_multiplier=0.0,
        )


def test_unprojected_negative_signed_survival_forces_controller_fallback():
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([-0.5, 0.5], dtype=torch.float64), project=False
    )
    invalid_f_plus = reconstruction.f_plus.clone()
    invalid_f_plus[-1] = reconstruction.pi_plus + 0.25
    invalid_s_plus = reconstruction.pi_plus - invalid_f_plus
    invalid = replace(
        reconstruction,
        f_plus=invalid_f_plus,
        f_abs=invalid_f_plus + reconstruction.f_minus,
        s_plus=invalid_s_plus,
        s_abs=invalid_s_plus + reconstruction.s_minus,
        signed_survival_imbalance=invalid_s_plus - reconstruction.s_minus,
    )
    step = SignedMSEController(
        _absolute_controller_config(cdf_projection=False)
    ).step(
        invalid,
        current_threshold=1.0,
        expected_batch_size=2.0,
        noise_multiplier=0.0,
    )
    assert step.fallback is True
    assert step.threshold_next == pytest.approx(1.0)
    assert step.fallback_reason == "non_finite_or_invalid_estimator"


def test_selection_policies_and_relative_epsilon_are_auditable():
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([0.75, 1.5, 1.5, 1.5], dtype=torch.float64)
    )
    common = {
        "m_plus_upper": 0.5,
        "m_minus_upper": 0.5,
        "tail_grid_size": 2,
        "epsilon": 0.25,
        "relative_epsilon": True,
    }
    minimax = select_threshold(
        reconstruction,
        _absolute_controller_config(**common),
        current_threshold=1.0,
        expected_batch_size=8.0,
        noise_multiplier=0.1,
    )
    expected_effective = minimax.minimax_regret + 0.25 * (
        float(minimax.worst_case_regret.max().item()) - minimax.minimax_regret
    )
    assert minimax.epsilon_effective == pytest.approx(expected_effective)
    assert minimax.target == pytest.approx(
        float(minimax.candidates[minimax.worst_case_regret.argmin()].item())
    )

    identified = select_threshold(
        reconstruction,
        _absolute_controller_config(
            **common, selection_policy="identified_interval_midpoint"
        ),
        current_threshold=1.0,
        expected_batch_size=8.0,
        noise_multiplier=0.1,
    )
    assert identified.target == pytest.approx(
        0.5 * (identified.identified_lower + identified.identified_upper)
    )

    robust = select_threshold(
        reconstruction,
        _absolute_controller_config(
            **common, selection_policy="robust_interval_midpoint"
        ),
        current_threshold=1.0,
        expected_batch_size=8.0,
        noise_multiplier=0.1,
    )
    assert robust.robust_lower is not None
    assert robust.target == pytest.approx(
        0.5 * (robust.robust_lower + robust.robust_upper)
    )

    prior = select_threshold(
        reconstruction,
        _absolute_controller_config(
            **common,
            selection_policy="tail_prior_expected_risk",
            tail_prior_weights=(1.0, 0.0, 0.0, 0.0),
        ),
        current_threshold=1.0,
        expected_batch_size=8.0,
        noise_multiplier=0.1,
    )
    expected_index = int(prior.scenario_risks[0].argmin().item())
    assert prior.target == pytest.approx(float(prior.candidates[expected_index]))


def test_non_private_oracle_fixed_and_expected_batch_formulas():
    scales = torch.tensor([3.0, -1.0, 0.5], dtype=torch.float64)
    candidates = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    batch = 4.0
    sigma = 0.7

    clipped = torch.maximum(
        torch.minimum(scales.view(1, -1), candidates.view(-1, 1)),
        -candidates.view(-1, 1),
    )
    noise_variance = (sigma * candidates / batch).square()
    expected_fixed = (
        (clipped - scales.view(1, -1)).sum(dim=1) / batch
    ).square() + noise_variance
    residual = scales.view(1, -1) - clipped
    mu = residual.mean(dim=1)
    nu = residual.square().mean(dim=1)
    expected_iid = (
        (1.0 - 1.0 / batch) * mu.square()
        + nu / batch
        + noise_variance
    )

    torch.testing.assert_close(
        oracle_fixed_batch_risk(
            scales,
            candidates,
            expected_batch_size=batch,
            noise_multiplier=sigma,
        ),
        expected_fixed,
    )
    torch.testing.assert_close(
        oracle_expected_minibatch_risk(
            scales,
            candidates,
            expected_batch_size=batch,
            noise_multiplier=sigma,
        ),
        expected_iid,
    )
    assert not torch.equal(expected_fixed, expected_iid)


def test_controller_warmup_frequency_and_state_roundtrip():
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([0.0], dtype=torch.float64)
    )
    config = _absolute_controller_config(warmup_steps=2, update_frequency=3)
    controller = SignedMSEController(config)

    steps = [
        controller.step(
            reconstruction,
            current_threshold=1.0,
            expected_batch_size=1.0,
            noise_multiplier=0.0,
        )
        for _ in range(5)
    ]
    assert [step.release_index for step in steps] == [0, 1, 2, 3, 4]
    assert [step.update_due for step in steps] == [False, False, True, False, False]
    assert controller.release_count == 5
    assert controller.update_count == 1
    assert steps[2].threshold_next == pytest.approx(0.25)

    state = controller.state_dict()
    resumed = SignedMSEController(config)
    resumed.load_state_dict(state)

    expected = controller.step(
        reconstruction,
        current_threshold=1.0,
        expected_batch_size=1.0,
        noise_multiplier=0.0,
    )
    actual = resumed.step(
        reconstruction,
        current_threshold=1.0,
        expected_batch_size=1.0,
        noise_multiplier=0.0,
    )
    assert expected.release_index == actual.release_index == 5
    assert expected.update_due is actual.update_due is True
    assert expected.threshold_next == pytest.approx(actual.threshold_next)
    assert controller.state_dict() == resumed.state_dict()


def test_controller_log_ema_and_relative_change_limit_apply_after_mse_target():
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([0.0], dtype=torch.float64)
    )
    controller = SignedMSEController(
        _absolute_controller_config(
            ema_rate=0.5,
            max_relative_change=0.25,
            min_c=0.1,
            max_c=2.0,
        )
    )
    step = controller.step(
        reconstruction,
        current_threshold=1.0,
        expected_batch_size=1.0,
        noise_multiplier=0.0,
    )
    assert step.mse_target == pytest.approx(0.25)
    assert step.stabilization_target == pytest.approx(0.25)
    # log-EMA gives sqrt(.25)=.5, then the 25% multiplicative change guard
    # limits a decrease from 1.0 to 1/1.25.
    assert step.threshold_next == pytest.approx(0.8)


def test_right_boundary_expansion_requires_repeated_selected_boundary_hits():
    scales = torch.tensor([2.0, 2.0], dtype=torch.float64)
    _, reconstruction = _exact_no_noise_reconstruction(scales)
    config = _absolute_controller_config(
        m_plus_lower=1.0,
        m_plus_upper=1.0,
        expand_if_censored=True,
        expansion_factor=1.5,
        expansion_patience=2,
        max_c=10.0,
    )
    controller = SignedMSEController(config)

    first = controller.step(
        reconstruction,
        current_threshold=1.0,
        expected_batch_size=4.0,
        noise_multiplier=0.0,
    )
    assert first.selection is not None
    assert first.selection.right_censored_optimum is True
    assert first.selected_at_right_boundary is True
    assert first.consecutive_right_boundary_hits == 1
    assert first.exploration_expansion_applied is False
    assert first.threshold_next == pytest.approx(1.0)

    second = controller.step(
        reconstruction,
        current_threshold=1.0,
        expected_batch_size=4.0,
        noise_multiplier=0.0,
    )
    assert second.selected_at_right_boundary is True
    assert second.consecutive_right_boundary_hits == 2
    assert second.exploration_expansion_applied is True
    assert second.mse_target == pytest.approx(1.0)
    assert second.stabilization_target == pytest.approx(1.5)
    assert second.threshold_next == pytest.approx(1.5)
    assert controller.right_boundary_hit_count == 0


def test_controller_invalid_estimator_falls_back_to_current_threshold():
    _, reconstruction = _exact_no_noise_reconstruction(
        torch.tensor([0.0], dtype=torch.float64)
    )
    controller = SignedMSEController(_absolute_controller_config())

    step = controller.step(
        reconstruction,
        current_threshold=1.0,
        expected_batch_size=0.0,
        noise_multiplier=0.0,
    )

    assert step.update_due is True
    assert step.fallback is True
    assert step.threshold_next == pytest.approx(1.0)
    assert step.selection is None
    assert step.fallback_reason is not None
    assert step.fallback_reason.startswith("ValueError:")
    assert controller.update_count == 0


def test_signed_oracle_diagnostics_are_explicitly_non_private_and_compare_optima():
    scales = torch.tensor([-1.5, -0.25, 0.0, 0.75, 2.0], dtype=torch.float64)
    _, reconstruction = _exact_no_noise_reconstruction(scales)
    config = _absolute_controller_config(
        oracle_debug=True, epsilon=1e6, relative_epsilon=False
    )
    step = SignedMSEController(config).step(
        reconstruction,
        current_threshold=1.0,
        expected_batch_size=5.0,
        noise_multiplier=0.2,
    )

    report = signed_oracle_diagnostics(
        scales,
        reconstruction,
        step,
        config,
        current_threshold=1.0,
        expected_batch_size=5.0,
        noise_multiplier=0.2,
    )

    assert report["invalidates_private_artifact_claim"] is True
    assert report["warning"].startswith("NON-PRIVATE")
    assert report["raw_per_example_scales"] == scales.tolist()
    assert len(report["oracle_fixed_current_batch_MSE"]) == 4
    assert len(report["oracle_empirical_expected_batch_MSE"]) == 4
    assert report["signed_selected_C"] is not None
    assert report["signed_selected_C"] == pytest.approx(step.threshold_next)
    assert report["signed_raw_mse_target_C"] == pytest.approx(step.mse_target)
    assert report["max_observed_extended_vector_norm"] <= 1.0 + 1e-12
    assert report["signed_selected_expected_oracle_regret"] >= 0.0


def test_signed_oracle_diagnostics_refuse_private_configuration():
    scales = torch.tensor([0.0], dtype=torch.float64)
    _, reconstruction = _exact_no_noise_reconstruction(scales)
    config = _absolute_controller_config(oracle_debug=False)
    step = SignedMSEController(config).step(
        reconstruction,
        current_threshold=1.0,
        expected_batch_size=1.0,
        noise_multiplier=0.0,
    )
    with pytest.raises(ValueError, match="oracle_debug=True"):
        signed_oracle_diagnostics(
            scales,
            reconstruction,
            step,
            config,
            current_threshold=1.0,
            expected_batch_size=1.0,
            noise_multiplier=0.0,
        )
