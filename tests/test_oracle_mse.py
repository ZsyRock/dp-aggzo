import math

import pytest
import torch

from dp_aggzo.oracle_mse import (
    COMPARISON_MULTIPLIERS,
    antithetic_standard_noises,
    clipped_aggregate,
    coefficient_aggregate,
    comparison_arms,
    comparison_thresholds,
    exact_mse_threshold,
    mse_breakdown,
    realized_batch_oracle_step,
    released_updates,
)


def test_mse_breakdown_matches_hand_calculation():
    # Columns [3,4] and [0,2] clip to [1.2,1.6] and [0,2].
    coefficients = torch.tensor([[3.0, 0.0], [4.0, 2.0]])

    result = mse_breakdown(
        coefficients,
        threshold=2.0,
        expected_batch_size=2.0,
        noise_multiplier=0.5,
    )

    torch.testing.assert_close(
        result.clipped_aggregate, torch.tensor([0.6, 1.8], dtype=torch.float64)
    )
    torch.testing.assert_close(
        result.reference_aggregate, torch.tensor([1.5, 3.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        result.clipping_bias, torch.tensor([-0.9, -1.2], dtype=torch.float64)
    )
    assert result.clipping_bias_squared == pytest.approx(2.25)
    assert result.noise_std == pytest.approx(0.5)
    assert result.noise_variance == pytest.approx(0.5)
    assert result.total_mse == pytest.approx(2.75)


def test_explicit_reference_supports_realized_batch_mezo_normalization():
    coefficients = torch.tensor([[2.0, 2.0], [1.0, -1.0]])
    realized_mezo = coefficient_aggregate(coefficients, denominator=2.0)

    mechanism_reference = mse_breakdown(coefficients, 10.0, 4.0, 0.0)
    realized_reference = mse_breakdown(
        coefficients,
        10.0,
        4.0,
        0.0,
        reference_aggregate=realized_mezo,
    )

    assert mechanism_reference.total_mse == 0.0
    torch.testing.assert_close(
        realized_reference.clipped_aggregate,
        torch.tensor([1.0, 0.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        realized_reference.reference_aggregate,
        torch.tensor([2.0, 0.0], dtype=torch.float64),
    )
    assert realized_reference.clipping_bias_squared == pytest.approx(1.0)


def test_exact_oracle_agrees_with_dense_grid():
    generator = torch.Generator().manual_seed(718)
    coefficients = torch.randn(4, 7, generator=generator, dtype=torch.float64)
    c_min, c_max = 0.05, 3.0
    batch_size, sigma = 5.5, 0.73

    oracle = exact_mse_threshold(
        coefficients,
        batch_size,
        sigma,
        c_min=c_min,
        c_max=c_max,
    )

    grid = torch.linspace(c_min, c_max, 30001, dtype=torch.float64)
    norms = torch.linalg.vector_norm(coefficients, dim=0)
    factors = torch.clamp(grid[:, None] / norms[None, :], max=1.0)
    aggregates = torch.einsum("tb,kb->tk", factors, coefficients) / batch_size
    reference = coefficients.sum(dim=1) / batch_size
    bias_squared = torch.sum((aggregates - reference).square(), dim=1)
    objectives = bias_squared + coefficients.shape[0] * (
        sigma * grid / batch_size
    ).square()
    grid_index = int(torch.argmin(objectives).item())
    grid_step = float(grid[1] - grid[0])

    assert oracle.breakdown.total_mse <= float(objectives[grid_index]) + 1e-12
    assert abs(oracle.threshold - float(grid[grid_index])) <= grid_step + 1e-10
    assert oracle.interval_count >= 1


def test_exact_oracle_handles_vector_cancellation_not_visible_from_norms():
    # Every column has norm 10, but the signed aggregate and clipping bias are
    # exactly zero for every C. Noise therefore makes the smallest C optimal.
    coefficients = torch.tensor([[10.0, -10.0], [0.0, 0.0]])
    oracle = exact_mse_threshold(
        coefficients,
        expected_batch_size=2.0,
        noise_multiplier=1.0,
        c_min=0.1,
        c_max=20.0,
    )

    assert oracle.threshold == pytest.approx(0.1)
    assert oracle.breakdown.clipping_bias_squared == pytest.approx(0.0)


def test_empty_batch_and_all_zero_columns_are_well_defined():
    empty = torch.empty(3, 0, dtype=torch.float64)
    empty_oracle = exact_mse_threshold(
        empty,
        expected_batch_size=8.0,
        noise_multiplier=0.7,
        c_min=0.2,
        c_max=4.0,
    )
    assert empty_oracle.threshold == pytest.approx(0.2)
    torch.testing.assert_close(
        empty_oracle.breakdown.clipped_aggregate, torch.zeros(3, dtype=torch.float64)
    )
    assert empty_oracle.breakdown.clipping_bias_squared == 0.0

    zeros = torch.zeros(2, 5, dtype=torch.float64)
    explicit_reference = torch.tensor([1.0, -2.0], dtype=torch.float64)
    zero_oracle = exact_mse_threshold(
        zeros,
        expected_batch_size=5.0,
        noise_multiplier=0.0,
        reference_aggregate=explicit_reference,
        c_min=0.0,
        c_max=3.0,
    )
    assert zero_oracle.threshold == 0.0
    assert zero_oracle.breakdown.total_mse == pytest.approx(5.0)
    torch.testing.assert_close(
        clipped_aggregate(zeros, 0.0, 5.0), torch.zeros(2, dtype=torch.float64)
    )


def test_oracle_respects_lower_and_upper_boundaries():
    coefficient = torch.tensor([[10.0]], dtype=torch.float64)

    upper = exact_mse_threshold(
        coefficient,
        expected_batch_size=1.0,
        noise_multiplier=0.0,
        c_min=0.1,
        c_max=2.0,
    )
    assert upper.threshold == pytest.approx(2.0)

    lower = exact_mse_threshold(
        torch.tensor([[1.0]], dtype=torch.float64),
        expected_batch_size=1.0,
        noise_multiplier=100.0,
        c_min=0.2,
        c_max=2.0,
    )
    assert lower.threshold == pytest.approx(0.2)

    fixed = exact_mse_threshold(
        coefficient,
        expected_batch_size=1.0,
        noise_multiplier=1.0,
        c_min=0.75,
        c_max=0.75,
    )
    assert fixed.threshold == pytest.approx(0.75)
    assert fixed.interval_count == 0


def test_single_column_oracle_has_known_stationary_point():
    # For C<2: J(C)=(C-2)^2+C^2, uniquely minimized by C=1.
    oracle = exact_mse_threshold(
        torch.tensor([[2.0]], dtype=torch.float64),
        expected_batch_size=1.0,
        noise_multiplier=1.0,
        c_min=0.0,
        c_max=3.0,
    )
    assert oracle.threshold == pytest.approx(1.0)
    assert oracle.breakdown.clipping_bias_squared == pytest.approx(1.0)
    assert oracle.breakdown.noise_variance == pytest.approx(1.0)
    assert oracle.breakdown.total_mse == pytest.approx(2.0)


def test_realized_batch_oracle_step_is_pure_and_reports_both_optima():
    # Actual mechanism divides by B0=4 while ordinary MeZO divides by B=2.
    coefficients = torch.tensor([[2.0, 2.0]], dtype=torch.float32)
    coefficients_before = coefficients.clone()
    torch.manual_seed(123)
    rng_before = torch.random.get_rng_state().clone()

    result = realized_batch_oracle_step(
        coefficients,
        expected_batch_size=4.0,
        noise_multiplier=1.0,
        c_min=0.75,
        c_max=1.5,
    )

    assert result.realized_batch_size == 2
    assert result.expected_batch_size == 4.0
    assert result.noise_multiplier == 1.0
    torch.testing.assert_close(
        result.realized_reference, torch.tensor([2.0], dtype=torch.float64)
    )
    assert result.global_optimum.c_min == 0.0
    assert result.global_optimum.c_max == 2.0
    assert 0.0 <= result.global_optimum.threshold <= 2.0
    assert 0.75 <= result.constrained_optimum.threshold <= 1.5
    assert torch.equal(coefficients, coefficients_before)
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_realized_batch_oracle_step_rejects_empty_or_vector_query():
    with pytest.raises(ValueError, match="nonempty"):
        realized_batch_oracle_step(
            torch.empty(1, 0), 2.0, 1.0, c_min=0.1
        )
    with pytest.raises(ValueError, match="scalar K=1"):
        realized_batch_oracle_step(
            torch.ones(2, 3), 3.0, 1.0, c_min=0.1
        )


def test_comparison_thresholds_use_the_strict_five_multipliers():
    assert COMPARISON_MULTIPLIERS == (0.25, 0.5, 1.0, 1.5, 2.0)
    assert comparison_thresholds(4.0) == (1.0, 2.0, 4.0, 6.0, 8.0)
    assert comparison_thresholds(0.0) == (0.0, 0.0, 0.0, 0.0, 0.0)


def test_configurable_comparison_grid_keeps_relative_and_absolute_provenance():
    arms = comparison_arms(
        80.0,
        comparison_multipliers=(0.125, 0.5, 1.0, 2.0, 4.0),
        absolute_thresholds=(10.0,),
    )

    assert [arm.threshold for arm in arms] == pytest.approx(
        [10.0, 40.0, 80.0, 160.0, 320.0, 10.0]
    )
    assert [arm.label for arm in arms] == [
        "ratio:0.125",
        "ratio:0.5",
        "ratio:1",
        "ratio:2",
        "ratio:4",
        "absolute:10",
    ]
    assert [arm.source for arm in arms][-1] == "absolute_threshold"
    assert [index for index, arm in enumerate(arms) if arm.is_c_mse] == [2]
    assert arms[-1].threshold_ratio == pytest.approx(0.125)


@pytest.mark.parametrize(
    "multipliers, absolutes, message",
    [
        ((0.5, 2.0), (), "exactly one 1.0"),
        ((0.5, 1.0, 1.0), (), "unique"),
        ((0.5, 1.0), (0.0,), "positive"),
        ((0.5, 1.0), (10.0, 10.0), "unique"),
    ],
)
def test_configurable_comparison_grid_rejects_ambiguous_designs(
    multipliers, absolutes, message
):
    with pytest.raises(ValueError, match=message):
        comparison_arms(
            10.0,
            comparison_multipliers=multipliers,
            absolute_thresholds=absolutes,
        )


def test_antithetic_noise_is_local_float64_and_exactly_paired():
    torch.manual_seed(12345)
    global_state_before = torch.random.get_rng_state().clone()
    noises = antithetic_standard_noises(3, num_pairs=11, seed=91)
    global_state_after = torch.random.get_rng_state()

    assert noises.shape == (22, 3)
    assert noises.dtype == torch.float64
    torch.testing.assert_close(noises[:11], -noises[11:], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        noises.mean(dim=0), torch.zeros(3, dtype=torch.float64), rtol=0.0, atol=1e-16
    )
    assert torch.equal(global_state_before, global_state_after)
    torch.testing.assert_close(
        noises, antithetic_standard_noises(3, num_pairs=11, seed=91)
    )


def test_antithetic_monte_carlo_closes_the_conditional_mse_identity():
    coefficients = torch.tensor(
        [[2.0, -0.5, 3.0], [1.0, 2.0, -4.0], [-1.0, 0.25, 0.5]],
        dtype=torch.float64,
    )
    threshold, batch_size, sigma = 1.2, 4.0, 0.85
    expected = mse_breakdown(coefficients, threshold, batch_size, sigma)
    noises = antithetic_standard_noises(3, num_pairs=20000, seed=20260724)
    releases = released_updates(
        coefficients,
        [threshold],
        batch_size,
        sigma,
        noises,
    )

    empirical = float(releases.squared_errors_to_reference[0].mean().item())
    assert empirical == pytest.approx(expected.total_mse, rel=0.015)

    # Antithetic pairs cancel the cross term 2*bias^T noise exactly (up to
    # floating-point summation), leaving only bias^2 plus sampled noise energy.
    noise_realizations = releases.updates[0] - releases.clipped_aggregates[0]
    cross_terms = 2.0 * torch.mv(noise_realizations, expected.clipping_bias)
    assert abs(float(cross_terms.mean().item())) < 1e-14


def test_common_random_releases_scale_the_same_noise_for_every_threshold():
    coefficients = torch.tensor([[3.0, -1.0], [4.0, 2.0]], dtype=torch.float32)
    thresholds = (0.5, 1.0, 2.0)
    noises = antithetic_standard_noises(2, num_pairs=7, seed=88)
    result = released_updates(
        coefficients,
        thresholds,
        expected_batch_size=2.0,
        noise_multiplier=0.6,
        standard_noises=noises,
    )

    assert result.updates.shape == (3, 14, 2)
    assert result.squared_errors_to_reference.shape == (3, 14)
    assert result.updates.dtype == torch.float64
    for arm in range(len(thresholds)):
        standardized = (
            result.updates[arm] - result.clipped_aggregates[arm]
        ) / result.noise_stds[arm]
        torch.testing.assert_close(standardized, noises)

    # Pairing also makes each arm's sample mean exactly its clipped aggregate.
    torch.testing.assert_close(
        result.updates.mean(dim=1), result.clipped_aggregates, atol=1e-15, rtol=0.0
    )


@pytest.mark.parametrize(
    "call, message",
    [
        (
            lambda: exact_mse_threshold(
                torch.ones(2, 2), 2.0, 1.0, c_min=2.0, c_max=1.0
            ),
            "c_max",
        ),
        (lambda: comparison_thresholds(-1.0), "non-negative"),
        (lambda: antithetic_standard_noises(2, 0, 1), "positive"),
        (
            lambda: released_updates(
                torch.ones(2, 2), [1.0], 2.0, 1.0, torch.ones(4, 3)
            ),
            "shape",
        ),
    ],
)
def test_invalid_oracle_inputs_fail_closed(call, message):
    with pytest.raises((TypeError, ValueError), match=message):
        call()
