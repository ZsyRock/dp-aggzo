import math

import pytest
import torch

from dp_aggzo.signed_oracle_feasibility import (
    CONDITIONAL_FIXED_BATCH_B0_JOINT_RELEASE,
    MECHANISM_FAITHFUL_B0_POPULATION_ESTIMATOR,
    NOISELESS_BIN_EMPIRICAL_B,
    RAW_EXACT_EMPIRICAL_B,
    apply_raw_linear_moment_operator,
    build_raw_linear_moment_operator,
    direction_reliability,
    empirical_eta_optimized_loss_right_censoring_summary,
    noiseless_bin_empirical_b,
    objectives_from_b0_release_moments,
    objectives_from_fixed_b0_release_moments,
    objectives_from_population_moments,
    projected_moments_from_joint_releases,
    raw_exact_empirical_b,
    raw_linear_operator_for_simulation,
    right_censoring_summary,
    sign_consistency,
    simulate_joint_signed_release,
    squared_mean_estimates,
    summarize_candidate_optimum,
)


def _empirical_covariance(values: torch.Tensor) -> torch.Tensor:
    centered = values - values.mean(dim=0)
    return centered.mT @ centered / (values.shape[0] - 1)


def test_raw_exact_empirical_b_keeps_b_and_b0_units_separate() -> None:
    scales = torch.tensor([-3.0, -0.5, 0.25, 2.0], dtype=torch.float64)
    candidates = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    batch0 = 10.0
    sigma = 0.7

    result = raw_exact_empirical_b(
        scales,
        candidates,
        expected_batch_size=batch0,
        noise_multiplier=sigma,
    )
    clipped = scales.sign().view(1, -1) * torch.minimum(
        scales.abs().view(1, -1), candidates.view(-1, 1)
    )
    expected_mu = clipped.mean(dim=1)
    expected_nu = clipped.square().mean(dim=1)
    expected_a = clipped.sum(dim=1) / batch0
    expected_noise = (sigma * candidates / batch0).square()
    expected_q_fixed = expected_a.square() + expected_noise
    expected_q_iid = (
        scales.numel() * expected_nu
        + scales.numel() * (scales.numel() - 1) * expected_mu.square()
    ) / batch0**2 + expected_noise

    assert result.reconstruction_level == RAW_EXACT_EMPIRICAL_B
    torch.testing.assert_close(result.clipped_mean_empirical_b, expected_mu)
    torch.testing.assert_close(result.clipped_second_moment_empirical_b, expected_nu)
    torch.testing.assert_close(result.objectives.aggregate_mean_b0, expected_a)
    torch.testing.assert_close(result.objectives.noise_variance, expected_noise)
    torch.testing.assert_close(result.objectives.q_fixed, expected_q_fixed)
    torch.testing.assert_close(result.objectives.q_iid_fixed_b_proxy, expected_q_iid)
    torch.testing.assert_close(
        result.objectives.lr_factor_fixed_standard,
        expected_a / expected_q_fixed,
    )
    # Standard LR semantics: no extra candidate-C multiplier is present.
    assert not torch.allclose(
        result.objectives.lr_factor_fixed_standard,
        candidates * expected_a / expected_q_fixed,
    )


def test_q_fixed_matches_gaussian_monte_carlo_and_iid_proxy_matches_resampling() -> None:
    scales = torch.tensor([-1.8, -0.3, 0.2, 0.7, 2.1], dtype=torch.float64)
    candidates = torch.tensor([0.4, 1.1], dtype=torch.float64)
    batch0 = 7.0
    sigma = 0.8
    exact = raw_exact_empirical_b(
        scales,
        candidates,
        expected_batch_size=batch0,
        noise_multiplier=sigma,
    )
    generator = torch.Generator().manual_seed(2026072801)
    repeats = 180_000
    z = torch.randn((repeats, candidates.numel()), generator=generator, dtype=torch.float64)
    fixed_releases = (
        exact.objectives.aggregate_mean_b0.view(1, -1)
        + torch.sqrt(exact.objectives.noise_variance).view(1, -1) * z
    )
    torch.testing.assert_close(
        fixed_releases.square().mean(dim=0),
        exact.objectives.q_fixed,
        rtol=1.2e-2,
        atol=3e-4,
    )

    indices = torch.randint(
        scales.numel(),
        (repeats, scales.numel()),
        generator=generator,
    )
    sampled = scales[indices]
    clipped = sampled.sign().unsqueeze(1) * torch.minimum(
        sampled.abs().unsqueeze(1), candidates.view(1, -1, 1)
    )
    iid_aggregate = clipped.sum(dim=2) / batch0
    iid_releases = iid_aggregate + torch.sqrt(
        exact.objectives.noise_variance
    ).view(1, -1) * torch.randn(
        (repeats, candidates.numel()), generator=generator, dtype=torch.float64
    )
    torch.testing.assert_close(
        iid_releases.square().mean(dim=0),
        exact.objectives.q_iid_fixed_b_proxy,
        rtol=1.5e-2,
        atol=4e-4,
    )


def test_noiseless_signed_bins_recover_mu_and_bound_nu_at_bin_boundaries() -> None:
    scales = torch.tensor(
        [-1.4, -0.91, -0.63, -0.13, 0.0, 0.19, 0.47, 0.78, 1.6],
        dtype=torch.float64,
    )
    observation = 1.0
    bins = 8
    candidates = torch.arange(1, bins + 1, dtype=torch.float64) / bins
    binned = noiseless_bin_empirical_b(
        scales,
        observation_threshold=observation,
        num_bins=bins,
        candidates=candidates,
    )
    exact = raw_exact_empirical_b(
        scales,
        candidates,
        expected_batch_size=float(scales.numel()),
        noise_multiplier=0.0,
    )
    reconstruction = binned.reconstruction

    assert binned.reconstruction_level == NOISELESS_BIN_EMPIRICAL_B
    assert reconstruction.projection_applied is False
    torch.testing.assert_close(
        reconstruction.clipped_mean,
        exact.clipped_mean_empirical_b,
        rtol=2e-13,
        atol=2e-13,
    )
    assert bool(
        (
            reconstruction.clipped_second_moment_bin_endpoint_lower
            <= exact.clipped_second_moment_empirical_b + 2e-14
        ).all().item()
    )
    assert bool(
        (
            exact.clipped_second_moment_empirical_b
            <= reconstruction.clipped_second_moment_bin_endpoint_upper + 2e-14
        ).all().item()
    )
    assert float(binned.per_example_extended_norms.max().item()) <= observation + 2e-12

    # Direct numerical integration of each empirical sub-CDF bin average.
    lower = reconstruction.operator.bin_lower
    upper = reconstruction.operator.bin_upper
    width = upper - lower
    coverage = torch.clamp(
        (upper.view(-1, 1) - scales.abs().view(1, -1)) / width.view(-1, 1),
        min=0.0,
        max=1.0,
    )
    expected_plus = (coverage * (scales >= 0).view(1, -1)).mean(dim=1)
    expected_minus = (coverage * (scales < 0).view(1, -1)).mean(dim=1)
    torch.testing.assert_close(reconstruction.f_plus_bin_average, expected_plus)
    torch.testing.assert_close(reconstruction.f_minus_bin_average, expected_minus)


def test_projected_release_helper_matches_noiseless_fixed_batch_moments() -> None:
    scales = torch.tensor(
        [-1.4, -0.91, -0.13, 0.0, 0.19, 0.78, 1.6],
        dtype=torch.float64,
    )
    observation = 1.0
    bins = 8
    candidates = torch.arange(1, bins + 1, dtype=torch.float64) / bins
    simulation = simulate_joint_signed_release(
        scales,
        observation_threshold=observation,
        num_bins=bins,
        expected_batch_size=float(scales.numel()),
        noise_multiplier=0.0,
        num_repeats=2,
        seed=17,
        sampling_mode="fixed_realized_batch",
    )
    projected = projected_moments_from_joint_releases(
        simulation.releases,
        observation_threshold=observation,
        num_bins=bins,
        total_mass=1.0,
        project=True,
    )
    exact = raw_exact_empirical_b(
        scales,
        candidates,
        expected_batch_size=float(scales.numel()),
        noise_multiplier=0.0,
    )

    assert projected["projection_applied"] is True
    assert "no analytic unbiasedness" in projected["statistical_claim"]
    assert len(projected["cdf_repeats"]) == 2
    torch.testing.assert_close(
        projected["clipped_first_moment"],
        exact.clipped_mean_empirical_b.expand(2, -1),
        rtol=2e-13,
        atol=2e-13,
    )
    lower = projected["clipped_second_moment_bin_endpoint_lower"]
    upper = projected["clipped_second_moment_bin_endpoint_upper"]
    exact_second = exact.clipped_second_moment_empirical_b.expand(2, -1)
    assert bool((lower <= exact_second + 2e-14).all().item())
    assert bool((exact_second <= upper + 2e-14).all().item())


def test_bin_endpoint_validation_rejects_unidentified_partial_bins() -> None:
    scales = torch.tensor([-0.2, 0.5], dtype=torch.float64)
    with pytest.raises(ValueError, match="aligned"):
        noiseless_bin_empirical_b(
            scales,
            observation_threshold=1.0,
            num_bins=4,
            candidates=torch.tensor([0.3], dtype=torch.float64),
        )


def test_fixed_b0_reconstruction_and_objective_do_not_double_scale() -> None:
    scales = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64)
    candidates = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    batch0 = 8.0
    simulation = simulate_joint_signed_release(
        scales,
        observation_threshold=1.0,
        num_bins=4,
        expected_batch_size=batch0,
        noise_multiplier=0.0,
        num_repeats=2,
        seed=11,
        sampling_mode="fixed_realized_batch",
        antithetic=True,
    )
    assert (
        simulation.reconstruction_level
        == CONDITIONAL_FIXED_BATCH_B0_JOINT_RELEASE
    )
    operator = raw_linear_operator_for_simulation(simulation, candidates)
    reconstruction = apply_raw_linear_moment_operator(
        simulation.releases[0], operator
    )
    exact = raw_exact_empirical_b(
        scales,
        candidates,
        expected_batch_size=batch0,
        noise_multiplier=0.0,
    )

    assert operator.total_mass_assumption == pytest.approx(scales.numel() / batch0)
    torch.testing.assert_close(
        reconstruction.clipped_mean,
        exact.objectives.aggregate_mean_b0,
    )
    # Values lie on bin boundaries, so midpoint quadrature is exact here.
    torch.testing.assert_close(
        reconstruction.clipped_second_moment_midpoint,
        exact.clipped_second_moment_empirical_b * scales.numel() / batch0,
    )
    objectives = objectives_from_fixed_b0_release_moments(
        reconstruction.clipped_mean,
        reconstruction.clipped_second_moment_midpoint,
        candidates,
        expected_batch_size=batch0,
        noise_multiplier=0.5,
    )
    expected_q = reconstruction.clipped_mean.square() + (0.5 * candidates / batch0).square()
    assert objectives.moment_semantics == "fixed_release_sum_over_B0"
    torch.testing.assert_close(objectives.q_fixed, expected_q)
    # The explicit dispatcher must preserve the same no-rescaling semantics.
    dispatched = objectives_from_b0_release_moments(
        reconstruction.clipped_mean,
        reconstruction.clipped_second_moment_midpoint,
        candidates,
        semantics="fixed_release_b0",
        expected_batch_size=batch0,
        noise_multiplier=0.5,
    )
    torch.testing.assert_close(dispatched.q_fixed, expected_q)


def test_population_objectives_include_fixed_b_proxy_and_exact_poisson_q() -> None:
    population = torch.tensor(
        [-1.3, -0.8, -0.1, 0.2, 0.4, 0.9, 1.7, 2.0], dtype=torch.float64
    )
    candidate = torch.tensor([1.0], dtype=torch.float64)
    clipped = torch.clamp(population, -1.0, 1.0)
    mu = clipped.mean().reshape(1)
    nu = clipped.square().mean().reshape(1)
    probability = 0.5
    batch0 = population.numel() * probability
    sigma = 0.6
    objectives = objectives_from_population_moments(
        mu,
        nu,
        candidate,
        fixed_batch_size=4,
        expected_batch_size=batch0,
        noise_multiplier=sigma,
        sampling_probability=probability,
    )
    expected_poisson_q = (
        mu.square()
        + (1.0 - probability) * nu / batch0
        + (sigma * candidate / batch0).square()
    )
    assert objectives.moment_semantics == "poisson_population_mu_nu"
    torch.testing.assert_close(objectives.q_poisson_exact, expected_poisson_q)

    simulation = simulate_joint_signed_release(
        population,
        observation_threshold=1.0,
        num_bins=4,
        expected_batch_size=batch0,
        noise_multiplier=sigma,
        num_repeats=120_000,
        seed=8172,
        sampling_mode="poisson_population",
        sampling_probability=probability,
    )
    empirical_second = simulation.releases[:, 0].square().mean()
    torch.testing.assert_close(
        empirical_second,
        expected_poisson_q.squeeze(),
        rtol=1.8e-2,
        atol=5e-4,
    )


def test_joint_release_uses_local_rng_antithetic_pairs_and_reusable_crn() -> None:
    scales = torch.tensor([-1.2, -0.2, 0.0, 0.7, 1.5], dtype=torch.float64)
    global_before = torch.random.get_rng_state().clone()
    first = simulate_joint_signed_release(
        scales,
        observation_threshold=1.0,
        num_bins=4,
        expected_batch_size=2.5,
        noise_multiplier=0.9,
        num_repeats=8,
        seed=991,
        sampling_mode="poisson_population",
        sampling_probability=0.5,
        antithetic=True,
    )
    global_after = torch.random.get_rng_state().clone()

    assert torch.equal(global_before, global_after)
    assert torch.equal(first.standard_normals[4:], -first.standard_normals[:4])
    assert torch.equal(first.inclusion_masks[4:], first.inclusion_masks[:4])
    assert first.privacy_accountant_calls == 0
    assert first.common_random_numbers_across_candidates is True
    assert first.reconstruction_level == MECHANISM_FAITHFUL_B0_POPULATION_ESTIMATOR
    torch.testing.assert_close(
        first.releases[:4] + first.releases[4:],
        2.0 * first.query_aggregates_b0[:4],
    )

    second = simulate_joint_signed_release(
        scales,
        observation_threshold=1.0,
        num_bins=4,
        expected_batch_size=2.5,
        noise_multiplier=0.4,
        num_repeats=8,
        seed=123456,
        sampling_mode="poisson_population",
        sampling_probability=0.5,
        antithetic=True,
        standard_normals=first.standard_normals,
        inclusion_uniforms=first.inclusion_uniforms,
    )
    assert torch.equal(second.standard_normals, first.standard_normals)
    assert torch.equal(second.inclusion_masks, first.inclusion_masks)


def test_raw_linear_analytic_covariance_matches_noisy_poisson_simulation() -> None:
    population = torch.tensor(
        [-1.4, -0.85, -0.33, 0.0, 0.19, 0.58, 0.92, 1.7],
        dtype=torch.float64,
    )
    candidates = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    simulation = simulate_joint_signed_release(
        population,
        observation_threshold=1.0,
        num_bins=4,
        expected_batch_size=4.0,
        noise_multiplier=0.75,
        num_repeats=150_000,
        seed=2026072802,
        sampling_mode="poisson_population",
        sampling_probability=0.5,
    )
    operator = raw_linear_operator_for_simulation(simulation, candidates)
    reconstruction = apply_raw_linear_moment_operator(simulation.releases, operator)
    empirical_release_covariance = _empirical_covariance(simulation.releases)
    empirical_mu_covariance = _empirical_covariance(reconstruction.clipped_mean)

    torch.testing.assert_close(
        empirical_release_covariance,
        simulation.analytic_marginal_release_covariance,
        rtol=4.5e-2,
        atol=6e-4,
    )
    torch.testing.assert_close(
        empirical_mu_covariance,
        operator.clipped_mean_covariance,
        rtol=4.5e-2,
        atol=6e-4,
    )
    assert reconstruction.projection_applied is False
    assert "raw unprojected affine" in operator.covariance_claim
    assert "PAVA" in operator.covariance_claim


def test_squared_mean_raw_debiased_and_confidence_lower_are_distinct() -> None:
    estimate = torch.tensor([[2.0, -0.3]], dtype=torch.float64)
    variance = torch.tensor([0.04, 0.09], dtype=torch.float64)
    result = squared_mean_estimates(estimate, variance, confidence_level=0.95)
    torch.testing.assert_close(result.raw_square, torch.tensor([[4.0, 0.09]], dtype=torch.float64))
    torch.testing.assert_close(
        result.analytically_debiased_square,
        torch.tensor([[3.96, 0.0]], dtype=torch.float64),
    )
    assert bool((result.confidence_lower_square <= result.raw_square).all().item())
    assert "raw affine" in result.covariance_scope

    generator = torch.Generator().manual_seed(73)
    draws = 2.0 + 0.2 * torch.randn(250_000, generator=generator, dtype=torch.float64)
    estimates = squared_mean_estimates(draws, torch.tensor(0.04, dtype=torch.float64))
    assert draws.square().mean().item() == pytest.approx(4.04, rel=4e-3)
    assert estimates.analytically_debiased_square.mean().item() == pytest.approx(
        4.0, rel=4e-3
    )


def test_direction_reliability_exact_flip_and_cantelli_formulas() -> None:
    mean = torch.tensor([0.8, -0.3, 0.0], dtype=torch.float64)
    variance = torch.tensor([0.16, 0.09, 0.04], dtype=torch.float64)
    q_iid = mean.square() + variance + torch.tensor([0.2, 0.1, 0.3], dtype=torch.float64)
    result = direction_reliability(mean, variance, q_iid)
    expected_flip = 0.5 * torch.erfc(
        mean[:2].abs() / torch.sqrt(2.0 * variance[:2])
    )
    torch.testing.assert_close(
        result.exact_gaussian_sign_flip_probability[:2], expected_flip
    )
    assert math.isnan(float(result.exact_gaussian_sign_flip_probability[2]))
    torch.testing.assert_close(
        result.cantelli_fixed_upper_bound,
        variance / (mean.square() + variance),
    )
    torch.testing.assert_close(
        result.cantelli_iid_proxy_upper_bound,
        (q_iid - mean.square()) / q_iid,
    )


def test_sign_consistency_flags_zero_and_opposite_sign_candidates() -> None:
    candidates = torch.tensor([0.4, -0.2, 1e-15], dtype=torch.float64)
    result = sign_consistency(
        candidates,
        torch.tensor(0.5, dtype=torch.float64),
        tolerance=1e-12,
    )
    assert result.valid_for_positive_lr_transfer.tolist() == [True, False, False]
    assert result.candidate_nonzero.tolist() == [True, True, False]


def test_candidate_optimum_and_right_censoring_summaries() -> None:
    candidates = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float64)
    scores = torch.tensor(
        [[0.1, 0.4, 0.4, 0.9], [float("nan"), 2.0, 1.0, float("nan")]],
        dtype=torch.float64,
    )
    optimum = summarize_candidate_optimum(
        candidates,
        scores,
        mode="max",
        objective_name="rho",
        tie_tolerance=1e-14,
    )
    assert optimum.indices.tolist() == [3, 1]
    assert optimum.thresholds.tolist() == [2.0, 0.5]
    assert optimum.tied_or_near_optimal_mask[0].tolist() == [False, False, False, True]

    scales = torch.tensor([-1.5, -0.4, 0.2, 1.8], dtype=torch.float64)
    censoring = right_censoring_summary(
        scales,
        candidates,
        scores[0],
        observation_threshold=1.0,
        mode="max",
        objective_name="rho",
    )
    assert censoring.full_optimum_beyond_window is True
    assert censoring.restricted_optimum_at_visible_right_boundary is False
    assert censoring.objective_still_improving_at_right_boundary is False
    assert censoring.objective_regret_from_restriction == pytest.approx(0.5)
    assert censoring.empirical_tail_mass == pytest.approx(0.5)


def test_eta_optimized_loss_right_censoring_reports_boundary_and_regret() -> None:
    candidates = torch.tensor(
        [0.25, 0.5, 1.0, 2.0, 4.0], dtype=torch.float64
    )
    # Every value is already minimised over the eta grid for its C.
    eta_optimized_loss = torch.tensor(
        [2.0, 1.5, 1.0, 0.6, 0.7], dtype=torch.float64
    )

    result = empirical_eta_optimized_loss_right_censoring_summary(
        candidates,
        eta_optimized_loss,
        observation_threshold=1.0,
    )

    assert result.full_optimum.mode == "min"
    assert result.full_optimum.thresholds.item() == pytest.approx(2.0)
    assert result.full_optimum.values.item() == pytest.approx(0.6)
    assert result.restricted_optimum.thresholds.item() == pytest.approx(1.0)
    assert result.restricted_optimum.values.item() == pytest.approx(1.0)
    assert result.visible_candidate_mask.tolist() == [True, True, True, False, False]
    assert result.visible_right_boundary_index == 2
    assert result.visible_right_boundary_threshold == pytest.approx(1.0)
    assert result.visible_right_boundary_loss == pytest.approx(1.0)
    assert result.full_optimum_beyond_window is True
    assert result.restricted_optimum_at_visible_right_boundary is True
    assert result.restricted_near_optimal_set_touches_visible_right_boundary is True
    assert result.loss_still_decreasing_at_visible_right_boundary is True
    assert result.loss_regret_from_restriction == pytest.approx(0.4)


def test_eta_optimized_loss_right_censoring_handles_internal_optimum_and_nans() -> None:
    candidates = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float64)
    eta_optimized_loss = torch.tensor(
        [1.2, 0.4, 0.7, float("nan")], dtype=torch.float64
    )

    result = empirical_eta_optimized_loss_right_censoring_summary(
        candidates,
        eta_optimized_loss,
        observation_threshold=1.0,
    )

    assert result.full_optimum.thresholds.item() == pytest.approx(0.5)
    assert result.restricted_optimum.thresholds.item() == pytest.approx(0.5)
    assert result.full_optimum_beyond_window is False
    assert result.restricted_optimum_at_visible_right_boundary is False
    assert result.loss_still_decreasing_at_visible_right_boundary is False
    assert result.loss_regret_from_restriction == pytest.approx(0.0)


def test_standard_and_normalized_parameterizations_have_equivalent_updates() -> None:
    # Repository convention: u_std=sum(clip_C Delta)/B0 + sigma*C*z/B0.
    # The normalized convention releases u_norm=u_std/C, hence preserving the
    # parameter step requires eta_norm=C*eta_std (not eta_std/C).
    clipped_sum = torch.tensor(-1.7, dtype=torch.float64)
    threshold = torch.tensor(2.5, dtype=torch.float64)
    expected_batch_size = 7.0
    noise_multiplier = 0.8
    gaussian_draw = torch.tensor(0.37, dtype=torch.float64)
    direction = torch.tensor([0.2, -1.1, 0.7], dtype=torch.float64)
    eta_standard = torch.tensor(0.03, dtype=torch.float64)

    standard_release = (
        clipped_sum / expected_batch_size
        + noise_multiplier * threshold * gaussian_draw / expected_batch_size
    )
    normalized_release = (
        clipped_sum / (threshold * expected_batch_size)
        + noise_multiplier * gaussian_draw / expected_batch_size
    )
    eta_normalized = threshold * eta_standard

    standard_parameter_update = -eta_standard * standard_release * direction
    normalized_parameter_update = -eta_normalized * normalized_release * direction
    torch.testing.assert_close(
        normalized_release,
        standard_release / threshold,
        rtol=2e-15,
        atol=2e-15,
    )
    torch.testing.assert_close(
        normalized_parameter_update,
        standard_parameter_update,
        rtol=2e-15,
        atol=2e-15,
    )
    assert eta_normalized.item() == pytest.approx(
        threshold.item() * eta_standard.item()
    )


def test_raw_operator_covariance_is_only_for_unprojected_linear_map() -> None:
    candidates = torch.tensor([0.5, 1.0], dtype=torch.float64)
    variance = 0.07
    operator = build_raw_linear_moment_operator(
        observation_threshold=1.0,
        num_bins=2,
        candidates=candidates,
        coordinate_noise_variance=variance,
    )
    expected = (
        operator.clipped_mean_weights
        @ (torch.eye(5, dtype=torch.float64) * variance)
        @ operator.clipped_mean_weights.mT
    )
    torch.testing.assert_close(operator.clipped_mean_covariance, expected)
    assert "no unbiasedness claim" in operator.covariance_claim


@pytest.mark.parametrize(
    "bad_semantics",
    ["empirical_B", "projected_population", ""],
)
def test_b0_objective_dispatch_requires_explicit_supported_semantics(
    bad_semantics: str,
) -> None:
    values = torch.tensor([0.2], dtype=torch.float64)
    with pytest.raises(ValueError, match="semantics"):
        objectives_from_b0_release_moments(
            values,
            values.square(),
            torch.tensor([1.0], dtype=torch.float64),
            semantics=bad_semantics,  # type: ignore[arg-type]
            expected_batch_size=4.0,
            noise_multiplier=1.0,
        )
