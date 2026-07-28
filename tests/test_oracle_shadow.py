import json

import pytest
import torch

from dp_aggzo.oracle_shadow import (
    PRIVACY_CLASSIFICATION,
    run_shadow_loss_experiment,
)


def test_quadratic_shadow_experiment_uses_five_crn_arms_and_pair_summaries() -> None:
    # For a=2, B0=1, sigma=1 and 0<=C<=2,
    # J(C)=(C-2)^2+C^2, whose exact minimizer is C*=1.
    coefficients = torch.tensor([[2.0]], dtype=torch.float64)
    callback_updates = []

    def quadratic_loss(update: torch.Tensor) -> float:
        callback_updates.append(update.clone())
        return float((update[0] - 2.0).square().item())

    result = run_shadow_loss_experiment(
        coefficients,
        expected_batch_size=1,
        noise_multiplier=1,
        num_noise_pairs=3,
        noise_seed=123,
        branch_loss_callback=quadratic_loss,
    )

    assert result.thresholds.tolist() == pytest.approx([0.25, 0.5, 1.0, 1.5, 2.0])
    assert result.standard_noises.shape == (6, 1)
    assert torch.equal(result.standard_noises[3:], -result.standard_noises[:3])

    report = result.report
    assert report["privacy_classification"] == PRIVACY_CLASSIFICATION
    assert report["oracle"]["primary_expected_batch_reference"]["threshold"] == pytest.approx(1.0)
    assert len(report["threshold_arms"]) == 5
    assert len(report["draw_rows"]) == 5 * 2 * 3
    assert report["cross_arm_summary"]["num_independent_pairs"] == 3
    assert report["threshold_arms"][2]["theory_expected_batch_reference"]["clipping_bias_squared"] == pytest.approx(1.0)
    assert report["threshold_arms"][2]["theory_expected_batch_reference"]["noise_variance"] == pytest.approx(1.0)
    assert report["threshold_arms"][2]["theory_expected_batch_reference"]["total_mse"] == pytest.approx(2.0)

    # Three reference calls occur first, followed by threshold-major noisy
    # branches.  The normalized noise sequence is identical for all five arms.
    assert len(callback_updates) == 3 + 5 * 2 * 3
    branch_updates = callback_updates[3:]
    clipped_aggregates = [0.25, 0.5, 1.0, 1.5, 2.0]
    for arm_index, (threshold, clipped) in enumerate(
        zip(result.thresholds.tolist(), clipped_aggregates)
    ):
        arm = torch.stack(branch_updates[arm_index * 6 : (arm_index + 1) * 6])
        normalized = (arm[:, 0] - clipped) / threshold
        assert torch.allclose(normalized, result.standard_noises[:, 0])

    # The JSON payload contains no tensors, NaN, or Infinity.
    json.dumps(report, allow_nan=False)


def test_realized_batch_reference_is_reported_as_sensitivity_not_primary_oracle() -> None:
    # With a1=a2=2, B0=4, sigma=sqrt(6), the main target sum/B0=1 has
    # C*=0.8.  The realized-MeZO target sum/B=2 instead has C*=1.6.
    coefficients = torch.tensor([[2.0, 2.0]], dtype=torch.float64)

    result = run_shadow_loss_experiment(
        coefficients,
        expected_batch_size=4,
        noise_multiplier=6**0.5,
        num_noise_pairs=1,
        noise_seed=4,
        branch_loss_callback=lambda update: float(update.square().sum().item()),
    )

    oracle = result.report["oracle"]
    assert oracle["primary_expected_batch_reference"]["threshold"] == pytest.approx(0.8)
    assert oracle["realized_mezo_reference_sensitivity"]["threshold"] == pytest.approx(1.6)
    assert oracle["realized_mezo_reference_sensitivity"][
        "threshold_ratio_to_expected_batch_reference"
    ] == pytest.approx(2.0)
    assert oracle["realized_mezo_reference_sensitivity"][
        "threshold_ratio_to_comparison_primary"
    ] == pytest.approx(2.0)
    assert oracle["realized_mezo_reference_sensitivity"]["squared_distance_between_unclipped_references"] == pytest.approx(1.0)


def test_realized_mezo_reference_can_define_the_five_comparison_arms() -> None:
    coefficients = torch.tensor([[2.0, 2.0]], dtype=torch.float64)

    result = run_shadow_loss_experiment(
        coefficients,
        expected_batch_size=4,
        noise_multiplier=6**0.5,
        num_noise_pairs=1,
        noise_seed=4,
        branch_loss_callback=lambda update: float(update.square().sum().item()),
        primary_reference="realized_batch_size",
    )

    assert result.thresholds.tolist() == pytest.approx([0.4, 0.8, 1.6, 2.4, 3.2])
    report = result.report
    assert report["design"]["comparison_primary_reference"] == (
        "realized_batch_size"
    )
    assert report["oracle"]["comparison_primary"]["threshold"] == pytest.approx(
        1.6
    )
    assert report["oracle"]["realized_mezo_reference_sensitivity"][
        "threshold_ratio_to_comparison_primary"
    ] == pytest.approx(1.0)
    assert report["threshold_arms"][2]["theory_primary_reference"][
        "total_mse"
    ] == pytest.approx(
        report["oracle"]["realized_mezo_reference_sensitivity"]["breakdown"][
            "total_mse"
        ]
    )


def test_wide_grid_and_absolute_anchor_share_noise_and_record_arm_provenance():
    coefficients = torch.tensor([[2.0, 2.0]], dtype=torch.float64)
    callback_updates = []

    def branch(update: torch.Tensor) -> float:
        callback_updates.append(update.clone())
        return float(update.square().sum().item())

    result = run_shadow_loss_experiment(
        coefficients,
        expected_batch_size=4,
        noise_multiplier=6**0.5,
        num_noise_pairs=2,
        noise_seed=44,
        branch_loss_callback=branch,
        reference_loss_callback=lambda update: float(update.square().sum().item()),
        primary_reference="realized_batch_size",
        comparison_multipliers=(0.125, 0.5, 1.0, 2.0, 4.0),
        absolute_thresholds=(10.0,),
    )

    c_mse = result.report["oracle"]["comparison_primary"]["threshold"]
    assert c_mse == pytest.approx(1.6)
    assert result.thresholds.tolist() == pytest.approx(
        [0.2, 0.8, 1.6, 3.2, 6.4, 10.0]
    )
    arms = result.report["threshold_arms"]
    assert [arm["arm_label"] for arm in arms] == [
        "ratio:0.125",
        "ratio:0.5",
        "ratio:1",
        "ratio:2",
        "ratio:4",
        "absolute:10",
    ]
    assert [arm["is_c_mse"] for arm in arms] == [
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert arms[-1]["threshold_source"] == "absolute_threshold"
    assert arms[-1]["threshold_ratio"] == pytest.approx(6.25)
    assert arms[0]["clipped_example_count"] == 2
    assert arms[0]["clipping_fraction"] == 1.0
    assert arms[-1]["clipped_example_count"] == 0
    assert arms[-1]["clipping_fraction"] == 0.0
    assert result.report["inputs"]["coefficient_norm_quantiles"]["p50"] == 2.0
    assert len(callback_updates) == 6 * 4
    assert len(result.report["draw_rows"]) == 6 * 4
    assert result.report["design"]["absolute_thresholds"] == [10.0]


def test_primary_reference_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="primary_reference"):
        run_shadow_loss_experiment(
            torch.tensor([[1.0]], dtype=torch.float64),
            1,
            1,
            1,
            1,
            lambda update: float(update.square().sum().item()),
            primary_reference="ambiguous",
        )


def test_pair_best_and_tied_counts_use_antithetic_pair_as_unit() -> None:
    # With sigma=0, C*=2 and the C*, 1.5C*, and 2C* arms all produce exactly
    # the unclipped update.  C* is therefore tied-best for every pair.
    result = run_shadow_loss_experiment(
        torch.tensor([[2.0]], dtype=torch.float64),
        expected_batch_size=1,
        noise_multiplier=0,
        num_noise_pairs=2,
        noise_seed=9,
        branch_loss_callback=lambda update: float((update[0] - 2).square().item()),
    )

    summary = result.report["cross_arm_summary"]
    assert summary["c_mse_best_or_tied_pair_count"] == 2
    assert summary["c_mse_unique_best_pair_count"] == 0
    assert summary["c_mse_tied_best_pair_count"] == 2
    assert summary["c_mse_not_best_pair_count"] == 0
    assert result.report["threshold_arms"][2]["antithetic_pair_summary"][
        "paired_probe_loss_delta_vs_c_mse"
    ] == {
        "count": 2,
        "mean": 0.0,
        "sample_std": 0.0,
        "standard_error": 0.0,
    }


def test_separate_reference_callback_and_callback_validation() -> None:
    branch_calls = 0
    reference_calls = 0

    def branch(update: torch.Tensor) -> float:
        nonlocal branch_calls
        branch_calls += 1
        return float(update.square().sum().item())

    def reference(update: torch.Tensor) -> float:
        nonlocal reference_calls
        reference_calls += 1
        return float(update.square().sum().item())

    run_shadow_loss_experiment(
        torch.tensor([[1.0]], dtype=torch.float64),
        1,
        1,
        2,
        1,
        branch,
        reference,
    )
    assert branch_calls == 5 * 2 * 2
    assert reference_calls == 3

    with pytest.raises(TypeError, match="branch_loss.*real number"):
        run_shadow_loss_experiment(
            torch.tensor([[1.0]], dtype=torch.float64),
            1,
            1,
            1,
            1,
            lambda _update: "not-a-loss",
        )

    with pytest.raises(ValueError, match="branch_loss.*finite"):
        run_shadow_loss_experiment(
            torch.tensor([[1.0]], dtype=torch.float64),
            1,
            1,
            1,
            1,
            lambda _update: float("nan"),
        )

    with pytest.raises(ValueError, match="at least one example"):
        run_shadow_loss_experiment(
            torch.empty((1, 0), dtype=torch.float64),
            1,
            1,
            1,
            1,
            branch,
        )


def test_keyword_only_oracle_bounds_apply_to_both_references_and_are_recorded() -> None:
    result = run_shadow_loss_experiment(
        torch.tensor([[2.0]], dtype=torch.float64),
        1,
        1,
        1,
        5,
        lambda update: float(update.square().sum().item()),
        c_min=0.4,
        c_max=0.6,
    )

    assert result.report["oracle"]["primary_expected_batch_reference"][
        "threshold"
    ] == pytest.approx(0.6)
    assert result.report["oracle"]["realized_mezo_reference_sensitivity"][
        "threshold"
    ] == pytest.approx(0.6)
    assert result.report["inputs"]["oracle_c_min"] == pytest.approx(0.4)
    assert result.report["inputs"]["oracle_c_max"] == pytest.approx(0.6)
    assert result.thresholds.tolist() == pytest.approx(
        [0.15, 0.3, 0.6, 0.9, 1.2]
    )


def test_decay_only_reference_is_optional_and_isolates_release_regret() -> None:
    decay_calls = []

    def decay_only(update: torch.Tensor) -> float:
        decay_calls.append(update.clone())
        return 7.0

    result = run_shadow_loss_experiment(
        torch.tensor([[2.0]], dtype=torch.float64),
        1,
        1,
        1,
        21,
        lambda update: float(update.square().sum().item() + 10.0),
        decay_only_loss_callback=decay_only,
    )

    report = result.report
    assert len(decay_calls) == 1
    assert torch.equal(decay_calls[0], torch.zeros(1, dtype=torch.float64))
    assert report["references"]["decay_only"] == {
        "available": True,
        "loss": 7.0,
        "coefficient_update_l2_norm": 0.0,
        "semantics": (
            "zero_coefficient_update_with_the_training_paths_shared_weight_decay; "
            "preferred baseline for release-only regret"
        ),
    }
    first_row = report["draw_rows"][0]
    assert first_row["probe_loss_regret_vs_decay_only"] == pytest.approx(
        first_row["probe_loss"] - 7.0
    )
    assert report["design"]["preferred_release_only_loss_regret_reference"] == (
        "decay_only"
    )

    legacy = run_shadow_loss_experiment(
        torch.tensor([[2.0]], dtype=torch.float64),
        1,
        1,
        1,
        21,
        lambda update: float(update.square().sum().item()),
    ).report
    assert legacy["references"]["decay_only"]["available"] is False
    assert legacy["draw_rows"][0]["probe_loss_regret_vs_decay_only"] is None


def test_float32_and_fixed_direction_parameter_errors_are_reported_per_arm() -> None:
    metric_inputs = []

    def direction_metric(error: torch.Tensor) -> float:
        metric_inputs.append(error.clone())
        # A one-dimensional public direction with squared norm four.
        return float(4.0 * error.to(torch.float64).square().sum().item())

    result = run_shadow_loss_experiment(
        torch.tensor([[2.0]], dtype=torch.float64),
        1,
        1,
        2,
        31,
        lambda update: float(update.square().sum().item()),
        direction_weighted_error_callback=direction_metric,
    )
    report = result.report
    assert len(metric_inputs) == 5 * 2 * 2
    assert all(value.dtype == torch.float32 for value in metric_inputs)
    assert report["design"]["coefficient_space_mse_is_parameter_space_proxy"] is True
    assert report["design"]["direction_weighted_parameter_error"]["available"] is True

    for arm_index, arm in enumerate(report["threshold_arms"]):
        rows = [
            row for row in report["draw_rows"] if row["arm_index"] == arm_index
        ]
        for row in rows:
            assert row[
                "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size"
            ] == pytest.approx(
                4.0
                * row[
                    "float32_downcast_coefficient_squared_error_vs_unclipped_expected_batch_size"
                ]
            )
        pair_values = [
            0.5
            * (
                rows[pair][
                    "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size"
                ]
                + rows[pair + 2][
                    "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size"
                ]
            )
            for pair in range(2)
        ]
        summary = arm["antithetic_pair_summary"][
            "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size"
        ]
        assert summary["mean"] == pytest.approx(sum(pair_values) / 2)

    json.dumps(report, allow_nan=False)
