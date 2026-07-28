import importlib.util
from pathlib import Path

import pytest
import torch

from dp_aggzo.oracle_every_step import EveryStepShadowWriter
from dp_aggzo.oracle_shadow import run_shadow_loss_experiment


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analyze_oracle_every_step_trajectories.py"
)
SPEC = importlib.util.spec_from_file_location("every_step_multi", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _report(arm_losses):
    calls = 0

    def branch(_update):
        nonlocal calls
        arm = calls // 2
        calls += 1
        return float(arm_losses[arm])

    result = run_shadow_loss_experiment(
        torch.tensor([[2.0, 2.0]], dtype=torch.float64),
        expected_batch_size=4.0,
        noise_multiplier=6**0.5,
        num_noise_pairs=1,
        noise_seed=17,
        branch_loss_callback=branch,
        reference_loss_callback=lambda update: float(update.square().sum().item()),
        primary_reference="realized_batch_size",
    )
    assert calls == 10
    return result.report


def _lower_boundary_report(arm_losses):
    calls = 0

    def branch(_update):
        nonlocal calls
        arm = calls // 2
        calls += 1
        return float(arm_losses[arm])

    result = run_shadow_loss_experiment(
        torch.tensor([[1.0, -1.0]], dtype=torch.float64),
        expected_batch_size=2.0,
        noise_multiplier=1.0,
        num_noise_pairs=1,
        noise_seed=23,
        branch_loss_callback=branch,
        reference_loss_callback=lambda update: float(update.square().sum().item()),
        primary_reference="realized_batch_size",
        c_min=1e-8,
    )
    assert calls == 10
    return result.report


def _write_trajectory(root, losses_by_step):
    writer = EveryStepShadowWriter(root)
    for step, losses in enumerate(losses_by_step):
        report = _report(losses)
        c_mse = report["oracle"]["comparison_primary"]["threshold"]
        writer.append(
            report,
            state_step=step,
            probe_batch_count=1,
            controller_c_mse=c_mse,
            training_threshold_used=c_mse,
            oracle_controller_enabled=True,
        )
    return writer.compact_path


def test_multi_trajectory_analyzer_reduces_steps_before_inference(tmp_path):
    first = _write_trajectory(
        tmp_path / "a",
        [
            (5.0, 4.0, 1.0, 2.0, 3.0),
            (5.0, 4.0, 3.0, 2.0, 1.0),
            (5.0, 4.0, 1.0, 2.0, 3.0),
        ],
    )
    second = _write_trajectory(
        tmp_path / "b",
        [
            (5.0, 4.0, 1.5, 2.0, 3.0),
            (5.0, 4.0, 1.0, 2.0, 3.0),
            (5.0, 4.0, 3.0, 2.0, 1.0),
        ],
    )

    result = MODULE.analyze_trajectories([first, second], expected_states=3)

    assert result["independent_trajectory_count"] == 2
    assert result["independent_unit"] == (
        "randomized_oracle_controlled_training_trajectory"
    )
    assert len(result["trajectory_rows"]) == 2
    assert all(
        row["controller_enabled_and_matched_every_step"]
        for row in result["trajectory_rows"]
    )
    aggregate = result["trajectory_unit_aggregate"]
    assert aggregate["mean_within_step_spearman"][
        "independent_trajectory_count"
    ] == 2
    assert aggregate["mean_within_step_spearman"]["favorable_direction"] == (
        "greater"
    )
    assert aggregate["mean_c_mse_probe_loss_regret"][
        "favorable_ci_excludes_null"
    ] is None
    comparison = aggregate["c_mse_vs_comparator_loss"][0]
    assert comparison["trajectory_unit_mean_c_mse_loss_minus_comparator"][
        "favorable_direction"
    ] == "less"


def test_multi_trajectory_analyzer_rejects_incomplete_series(tmp_path):
    source = _write_trajectory(
        tmp_path / "a",
        [
            (5.0, 4.0, 1.0, 2.0, 3.0),
            (5.0, 4.0, 1.0, 2.0, 3.0),
        ],
    )
    with pytest.raises(ValueError, match="expected 3"):
        MODULE.analyze_trajectories([source], expected_states=3)


def test_multi_trajectory_analyzer_rejects_duplicate_sources(tmp_path):
    source = _write_trajectory(
        tmp_path / "a", [(5.0, 4.0, 1.0, 2.0, 3.0)]
    )
    with pytest.raises(ValueError, match="must be unique"):
        MODULE.analyze_trajectories([source, source], expected_states=1)


def test_multi_trajectory_analyzer_rejects_copied_content_at_distinct_paths(
    tmp_path,
):
    source = _write_trajectory(
        tmp_path / "a", [(5.0, 4.0, 1.0, 2.0, 3.0)]
    )
    copied = tmp_path / "copied.jsonl"
    copied.write_bytes(source.read_bytes())

    with pytest.raises(ValueError, match="duplicate source SHA256"):
        MODULE.analyze_trajectories([source, copied], expected_states=1)


def test_multi_trajectory_reports_feasible_primary_and_noncensored_sensitivity(
    tmp_path,
):
    writer = EveryStepShadowWriter(tmp_path / "a")
    for step, report in enumerate(
        [
            _lower_boundary_report((0.5, 0.75, 1.0, 2.0, 3.0)),
            _report((5.0, 4.0, 1.0, 2.0, 3.0)),
        ]
    ):
        c_mse = report["oracle"]["comparison_primary"]["threshold"]
        writer.append(
            report,
            state_step=step,
            probe_batch_count=1,
            controller_c_mse=c_mse,
            training_threshold_used=c_mse,
            oracle_controller_enabled=True,
        )

    result = MODULE.analyze_trajectories(
        [writer.compact_path], expected_states=2
    )

    row = result["trajectory_rows"][0]
    assert row["boundary_censored_state_count"] == 1
    assert row["selection_metric_scope"] == (
        "controller_search_domain_feasible_arms"
    )
    assert row["c_mse_best_or_tied_step_fraction"] == 1.0
    scopes = result["trajectory_unit_aggregate_by_scope"]
    assert scopes["all_states_all_five_arms"][
        "trajectory_unit_selected_state_fraction"
    ]["mean"] == 1.0
    assert scopes["non_censored_states_all_five_arms"][
        "trajectory_unit_selected_state_fraction"
    ]["mean"] == 0.5
    assert result["trajectory_unit_aggregate"]["comparison_scope"].startswith(
        "all_states_controller_search_domain_feasible_arms"
    )
