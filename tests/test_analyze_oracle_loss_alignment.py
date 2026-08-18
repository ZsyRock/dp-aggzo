import importlib.util
from pathlib import Path

import pytest

from dp_aggzo.oracle_artifacts import save_oracle_snapshot


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analyze_oracle_loss_alignment.py"
)
SPEC = importlib.util.spec_from_file_location("analyze_oracle_loss_alignment", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _report(step, pair_losses):
    ratios = [0.25, 0.5, 1.0, 1.5, 2.0]
    theory_mses = [4.0, 1.0, 0.0, 2.0, 5.0]
    rows = []
    arms = []
    for arm_index, (ratio, losses, theory_mse) in enumerate(
        zip(ratios, pair_losses, theory_mses)
    ):
        for pair_index, pair_loss in enumerate(losses):
            rows.extend(
                [
                    {
                        "arm_index": arm_index,
                        "antithetic_pair_index": pair_index,
                        "antithetic_sign": 1,
                        "probe_loss": pair_loss - 0.2,
                    },
                    {
                        "arm_index": arm_index,
                        "antithetic_pair_index": pair_index,
                        "antithetic_sign": -1,
                        "probe_loss": pair_loss + 0.2,
                    },
                ]
            )
        arms.append(
            {
                "arm_index": arm_index,
                "threshold_ratio": ratio,
                "is_c_mse": arm_index == 2,
                "threshold": ratio * 4.0,
                "theory_expected_batch_reference": {"total_mse": theory_mse},
            }
        )
    return {
        "privacy_classification": MODULE.CLASSIFICATION,
        "checkpoint_context": {"state_step": step},
        "cross_arm_summary": {"num_independent_pairs": 2},
        "oracle": {"primary_expected_batch_reference": {"threshold": 4.0}},
        "references": {
            "decay_only": {"available": True, "loss": 10.0},
            "no_update": {"loss": 10.5},
            "unclipped_expected_batch_size": {"loss": 8.0},
            "unclipped_realized_batch_size": {"loss": 7.5},
        },
        "threshold_arms": arms,
        "draw_rows": rows,
    }


PAIR_LOSSES = [
    [9.0, 9.0],
    [8.0, 8.5],
    [7.0, 9.0],
    [7.5, 7.5],
    [10.5, 10.5],
]


def test_report_uses_antithetic_pairs_for_probabilities_and_paired_ci():
    result = MODULE.analyze_report(_report(5, PAIR_LOSSES))
    c_mse = result["arm_metrics"][2]

    assert result["conditional_inference"]["independent_unit_count"] == 2
    assert c_mse["actual_draw_probability_loss_decrease"][
        "estimate"
    ] == pytest.approx(1.0)
    assert c_mse["actual_draw_probability_best_or_tied_probe_loss"][
        "estimate"
    ] == pytest.approx(0.5)
    assert c_mse["actual_draw_probability_unique_best_probe_loss"][
        "estimate"
    ] == pytest.approx(0.5)
    assert c_mse[
        "antithetic_pair_average_signed_loss_regret_vs_unclipped_B0_non_dp"
    ]["mean"] == pytest.approx(0.0)

    half_vs_c_mse = result["arm_metrics"][1]["paired_loss_delta_vs_c_mse"]
    assert half_vs_c_mse["mean"] == pytest.approx(0.25)
    assert half_vs_c_mse["confidence_interval_95"]["method"] == "paired_t"
    assert result["state_level_descriptive"][
        "c_mse_is_pair_average_expected_loss_winner_or_tied"
    ] is False
    assert result["mse_loss_order_alignment"]["rank_informative"] is True
    assert result["mse_loss_order_alignment"][
        "expected_one_step_loss_spearman_theory_mse_vs_pair_mean_loss"
    ] is not None
    assert result["state_level_descriptive"][
        "c_mse_pair_average_expected_loss_regret_to_best"
    ] == pytest.approx(0.5)


def test_actual_draw_probability_clusters_indicators_before_inference():
    report = _report(5, PAIR_LOSSES)
    # The first C_MSE pair has average loss 9.5 < 10, but only one of its two
    # actual draws decreases loss. The second pair has two successes.
    for row in report["draw_rows"]:
        if row["arm_index"] == 2 and row["antithetic_pair_index"] == 0:
            row["probe_loss"] = 8.0 if row["antithetic_sign"] == 1 else 11.0

    result = MODULE.analyze_report(report)
    probability = result["arm_metrics"][2][
        "actual_draw_probability_loss_decrease"
    ]

    assert probability["estimate"] == pytest.approx(0.75)
    assert probability["actual_gaussian_draw_count"] == 4
    assert probability["independent_antithetic_pair_cluster_count"] == 2
    assert probability["cluster_scores_are_fractional"] is True
    assert probability["confidence_interval_95"]["method"] == (
        "cluster_t_on_antithetic_pair_indicator_means"
    )
    twice = next(
        item
        for item in result["c_mse_pairwise_loss_comparisons"]
        if item["other_threshold_ratio"] == 2.0
    )
    difference = twice[
        "actual_draw_probability_loss_decrease_c_mse_minus_other"
    ]
    assert difference["mean"] == pytest.approx(0.75)
    assert difference["confidence_interval_95"]["method"] == (
        "paired_cluster_t_on_antithetic_pair_differences"
    )


def test_actual_draw_non_dp_fidelity_is_not_absolute_pair_average_regret():
    result = MODULE.analyze_report(_report(5, PAIR_LOSSES))
    half_c = result["arm_metrics"][1]

    assert half_c[
        "actual_draw_mean_absolute_loss_distance_to_unclipped_B0_non_dp"
    ]["estimate"] == pytest.approx(0.35)
    assert half_c[
        "actual_draw_mean_squared_loss_distance_to_unclipped_B0_non_dp"
    ]["estimate"] == pytest.approx(0.165)
    assert half_c[
        "absolute_antithetic_pair_average_loss_distance_to_unclipped_B0_non_dp"
    ]["mean"] == pytest.approx(0.25)


def test_source_summary_does_not_treat_checkpoints_as_independent(tmp_path):
    for step in (0, 5):
        save_oracle_snapshot(
            tmp_path,
            state_step=step,
            label=f"state-{step}",
            state_semantics="frozen",
            json_artifacts={"analysis/shadow_report": _report(step, PAIR_LOSSES)},
        )

    result = MODULE.analyze(tmp_path, expected_shadow_states=2)

    assert result["shadow_state_count"] == 2
    assert result["single_trajectory_cross_state_descriptive_only"][
        "no_cross_state_confidence_interval"
    ] is True
    assert "correlated" in result["inferential_scope"]["invalid"]
    assert result["single_trajectory_cross_state_descriptive_only"][
        "c_mse_pair_average_expected_loss_winner_or_tied_state_count"
    ] == 0


def test_report_rejects_incomplete_antithetic_pair():
    report = _report(0, PAIR_LOSSES)
    report["draw_rows"].pop()
    with pytest.raises(ValueError, match="must have one \\+/- draw"):
        MODULE.analyze_report(report)


def test_explicit_realized_batch_primary_selects_realized_theory_and_threshold():
    report = _report(3, PAIR_LOSSES)
    realized_mses = [5.0, 2.0, 0.0, 1.0, 4.0]
    report["design"] = {
        "comparison_primary_reference": "realized_batch_size"
    }
    report["oracle"]["realized_mezo_reference_sensitivity"] = {
        "threshold": 7.0
    }
    report["oracle"]["comparison_primary"] = {
        "reference": "realized_batch_size",
        "reference_report_key": "unclipped_realized_batch_size",
        "threshold": 7.0,
        "breakdown": {"total_mse": 0.0},
    }
    for arm, mse in zip(report["threshold_arms"], realized_mses):
        arm["threshold"] = arm["threshold_ratio"] * 7.0
        arm["theory_primary_reference"] = {"total_mse": mse}
        # This deliberately has a different ordering. The analyzer must not
        # silently continue using the legacy expected-B0 theory column.
        arm["theory_expected_batch_reference"] = {
            "total_mse": 10.0 - mse
        }

    result = MODULE.analyze_report(report)

    assert result["c_mse"] == pytest.approx(7.0)
    assert result["comparison_primary"]["reference"] == "realized_batch_size"
    assert result["references"]["primary_non_dp_loss"] == pytest.approx(7.5)
    assert result["arm_metrics"][2]["theory_coefficient_mse"] == pytest.approx(
        0.0
    )
    assert result["arm_metrics"][3][
        "theory_coefficient_mse_reference"
    ] == "realized_batch_size"
    assert result["arm_metrics"][1][
        "actual_draw_mean_absolute_loss_distance_to_primary_non_dp"
    ]["estimate"] == pytest.approx(0.75)


def test_multiple_trajectories_aggregate_only_after_equal_state_weighting(tmp_path):
    roots = [tmp_path / "trajectory-a", tmp_path / "trajectory-b"]
    trajectory_losses = [
        PAIR_LOSSES,
        [
            [9.0, 9.0],
            [8.0, 8.0],
            [7.0, 7.0],
            [7.5, 7.5],
            [10.0, 10.0],
        ],
    ]
    for trajectory_index, (root, losses) in enumerate(
        zip(roots, trajectory_losses)
    ):
        for step in (0, 5):
            save_oracle_snapshot(
                root,
                state_step=step,
                label=f"state-{step}",
                state_semantics="frozen",
                metadata={
                    "model_and_data_seed": 40 + trajectory_index,
                    "sampler_seed": 100 + trajectory_index,
                    "dp_noise_seed": 200 + trajectory_index,
                },
                json_artifacts={
                    "analysis/shadow_report": _report(step, losses)
                },
            )

    result = MODULE.analyze_trajectories(roots, expected_shadow_states=2)

    aggregate = result["trajectory_unit_aggregate"]
    half = next(
        item
        for item in aggregate["c_mse_vs_other_metrics"]
        if item["other_threshold_ratio"] == 0.5
    )
    # Trajectory A contributes -0.25 and trajectory B contributes -1.0,
    # irrespective of each trajectory's number of noise rows.
    delta = half[
        "trajectory_unit_pair_average_expected_loss_c_mse_minus_other"
    ]
    assert delta["count"] == 2
    assert delta["mean"] == pytest.approx(-0.625)
    assert delta["confidence_interval_95"]["method"] == "paired_t"
    assert half["trajectory_unit_pair_average_expected_loss_exact_sign"][
        "favorable_count"
    ] == 2
    assert result["independent_unit"] == "randomized_training_trajectory"
    assert aggregate["c_mse_actual_draw_probability_best_or_tied"][
        "mean"
    ] == pytest.approx(0.75)
    assert aggregate["expected_loss_mse_spearman"]["count"] == 2
    winner_row = next(
        item
        for item in aggregate["expected_loss_winner_rate_by_threshold_ratio"]
        if item["threshold_ratio"] == 1.5
    )
    assert winner_row["trajectory_unit_winner_or_tied_rate"]["count"] == 2

    twice = next(
        item
        for item in aggregate["c_mse_vs_other_metrics"]
        if item["other_threshold_ratio"] == 2.0
    )
    p_decrease_difference = twice[
        "trajectory_unit_actual_draw_probability_loss_decrease_c_mse_minus_other"
    ]
    assert p_decrease_difference["mean"] == pytest.approx(0.75)
    assert twice[
        "trajectory_unit_actual_draw_probability_loss_decrease_exact_sign"
    ]["favorable_direction"] == "positive"
    absolute_fidelity_difference = twice[
        "trajectory_unit_actual_draw_mean_absolute_primary_fidelity_c_mse_minus_other"
    ]
    assert absolute_fidelity_difference["mean"] == pytest.approx(-1.25)
    assert twice[
        "trajectory_unit_actual_draw_mean_absolute_primary_fidelity_exact_sign"
    ]["favorable_direction"] == "negative"


def test_multiple_trajectories_reject_duplicate_seed_identity(tmp_path):
    roots = [tmp_path / "trajectory-a", tmp_path / "trajectory-b"]
    for root in roots:
        save_oracle_snapshot(
            root,
            state_step=0,
            label="initial",
            state_semantics="frozen",
            metadata={"sampler_seed": 12, "dp_noise_seed": 34},
            json_artifacts={
                "analysis/shadow_report": _report(0, PAIR_LOSSES)
            },
        )

    with pytest.raises(ValueError, match="duplicate trajectory seed identities"):
        MODULE.analyze_trajectories(roots)


def test_boundary_censored_oracle_does_not_claim_unique_unconstrained_minimum():
    report = _report(5, PAIR_LOSSES)
    report["oracle"]["primary_expected_batch_reference"].update(
        {
            "threshold_search_min": 4.0,
            "threshold_search_max": 20.0,
        }
    )
    # C_MSE=4 is the constrained lower-bound optimum. The 0.25C and 0.5C
    # diagnostic arms are deliberately outside that search domain and happen
    # to have lower unconstrained theory values.
    theory = [0.0, 0.1, 0.2, 0.8, 2.0]
    for arm, value in zip(report["threshold_arms"], theory):
        arm["theory_expected_batch_reference"] = {"total_mse": value}

    result = MODULE.analyze_report(report)
    primary = result["comparison_primary"]

    assert primary["theory_mse_minimum_arm_indices"] == [0]
    assert primary["c_mse_is_theory_minimum_or_tied"] is False
    assert primary["boundary_censored_comparison"] is True
    assert primary["boundary_censored_side"] == "lower"
    assert primary["oracle_search_bounds"] == [4.0, 20.0]


def test_theory_mse_ties_are_preserved_instead_of_rejected():
    report = _report(5, PAIR_LOSSES)
    report["threshold_arms"][1]["theory_expected_batch_reference"] = {
        "total_mse": 0.0
    }

    result = MODULE.analyze_report(report)

    assert result["comparison_primary"]["theory_mse_minimum_arm_indices"] == [
        1,
        2,
    ]
    assert result["comparison_primary"]["c_mse_is_theory_minimum_or_tied"] is True
    assert result["comparison_primary"]["boundary_censored_comparison"] is False


def test_fully_degenerate_threshold_state_is_recorded_as_non_informative():
    report = _report(9, PAIR_LOSSES)
    report["oracle"]["primary_expected_batch_reference"]["threshold"] = 0.0
    for arm in report["threshold_arms"]:
        arm["threshold"] = 0.0
        arm["theory_expected_batch_reference"] = {"total_mse": 3.0}

    result = MODULE.analyze_report(report)
    alignment = result["mse_loss_order_alignment"]
    state = result["state_level_descriptive"]

    assert alignment["rank_informative"] is False
    assert alignment[
        "expected_one_step_loss_spearman_theory_mse_vs_pair_mean_loss"
    ] is None
    assert alignment[
        "antithetic_pair_average_spearman_theory_mse_vs_probe_loss"
    ]["count"] == 0
    assert state["degenerate_threshold_grid"] is True
    assert state["selection_informative"] is False
    assert state["primary_metric_exclusion_reason"] == "degenerate_threshold_grid"
