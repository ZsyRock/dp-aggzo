import importlib.util
import json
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


def _report(
    arm_losses,
    *,
    comparison_multipliers=(0.25, 0.5, 1.0, 1.5, 2.0),
    absolute_thresholds=(),
):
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
        comparison_multipliers=comparison_multipliers,
        absolute_thresholds=absolute_thresholds,
    )
    assert calls == 2 * (
        len(comparison_multipliers) + len(absolute_thresholds)
    )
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


def _write_fixed_variable_trajectory(root, losses_by_step, threshold=10.0):
    writer = EveryStepShadowWriter(root)
    for step, losses in enumerate(losses_by_step):
        # The C_MSE arm is deliberately at dynamic index 2 and the absolute
        # training-C anchor is a separate final arm.
        report = _report(
            losses,
            comparison_multipliers=(0.25, 2.0, 1.0),
            absolute_thresholds=(threshold,),
        )
        writer.append(
            report,
            state_step=step,
            probe_batch_count=1,
            controller_c_mse=None,
            training_threshold_used=threshold,
            oracle_controller_enabled=False,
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


def test_fixed_policy_supports_variable_arms_dynamic_c_mse_and_absolute_anchor(
    tmp_path,
):
    first = _write_fixed_variable_trajectory(
        tmp_path / "fixed-a",
        [
            (4.0, 3.0, 1.0, 5.0),
            (3.5, 3.0, 1.5, 4.0),
        ],
    )
    second = _write_fixed_variable_trajectory(
        tmp_path / "fixed-b",
        [
            (4.5, 3.5, 1.2, 5.5),
            (3.8, 3.2, 1.1, 4.2),
        ],
    )

    result = MODULE.analyze_trajectories(
        [first, second],
        expected_states=2,
        training_policy="fixed",
        expected_training_threshold=10.0,
    )

    assert result["training_policy"] == "fixed"
    assert result["expected_training_threshold"] == 10.0
    assert result["independent_unit"] == "randomized_fixed_c_training_trajectory"
    assert result["training_policy_audit"]["all_trajectories_passed"] is True
    design = result["arm_design"]
    assert design["arm_count"] == 4
    assert design["c_mse_arm_index"] == 2
    assert design["arm_labels"] == [
        "ratio:0.25",
        "ratio:2",
        "ratio:1",
        "absolute:10",
    ]
    absolute = design["arms"][3]
    assert absolute["threshold_source"] == "absolute_threshold"
    assert absolute["configured_value"] == 10.0
    assert absolute["threshold_ratio"] is None
    assert all(
        row["controller_disabled_and_fixed_threshold_matched_every_step"]
        for row in result["trajectory_rows"]
    )
    assert all(
        row["actual_training_threshold"]["min"]
        == row["actual_training_threshold"]["max"]
        == 10.0
        for row in result["trajectory_rows"]
    )
    aggregate = result["trajectory_unit_aggregate"]
    assert len(aggregate["winner_fraction_by_arm"]) == 4
    comparators = aggregate["c_mse_vs_comparator_loss"]
    assert [row["other_arm_index"] for row in comparators] == [0, 1, 3]
    assert comparators[-1]["other_arm_label"] == "absolute:10"
    assert comparators[-1]["other_threshold_ratio"] is None


def test_training_policy_audit_rejects_wrong_controller_mode_and_fixed_c(tmp_path):
    oracle = _write_trajectory(
        tmp_path / "oracle", [(5.0, 4.0, 1.0, 2.0, 3.0)]
    )
    fixed = _write_fixed_variable_trajectory(
        tmp_path / "fixed", [(4.0, 3.0, 1.0, 5.0)]
    )

    with pytest.raises(ValueError, match="controller-disabled fixed-C"):
        MODULE.analyze_trajectories(
            [oracle],
            expected_states=1,
            training_policy="fixed",
            expected_training_threshold=10.0,
        )
    with pytest.raises(ValueError, match="same-step oracle-C control"):
        MODULE.analyze_trajectories(
            [fixed], expected_states=1, training_policy="oracle_c_mse"
        )
    with pytest.raises(ValueError, match="expected fixed threshold 9.0"):
        MODULE.analyze_trajectories(
            [fixed],
            expected_states=1,
            training_policy="fixed",
            expected_training_threshold=9.0,
        )


def test_training_policy_arguments_are_explicit_and_backward_default_is_oracle(
    tmp_path,
):
    oracle = _write_trajectory(
        tmp_path / "oracle", [(5.0, 4.0, 1.0, 2.0, 3.0)]
    )
    result = MODULE.analyze_trajectories([oracle], expected_states=1)
    assert result["training_policy"] == "oracle_c_mse"
    assert result["arm_design"]["c_mse_arm_index"] == 2
    assert result["arm_design"]["arm_count"] == 5

    with pytest.raises(ValueError, match="required for fixed"):
        MODULE.analyze_trajectories(
            [oracle], expected_states=1, training_policy="fixed"
        )
    with pytest.raises(ValueError, match="only valid for fixed"):
        MODULE.analyze_trajectories(
            [oracle],
            expected_states=1,
            training_policy="oracle_c_mse",
            expected_training_threshold=10.0,
        )


def test_multi_trajectory_rejects_mismatched_variable_arm_designs(tmp_path):
    default = _write_trajectory(
        tmp_path / "default", [(5.0, 4.0, 1.0, 2.0, 3.0)]
    )
    # Preserve controller semantics while using a valid but differently
    # ordered dynamic arm design for the second source.
    writer = EveryStepShadowWriter(tmp_path / "different-design")
    report = _report(
        (4.0, 3.0, 1.0), comparison_multipliers=(0.25, 2.0, 1.0)
    )
    c_mse = report["oracle"]["comparison_primary"]["threshold"]
    writer.append(
        report,
        state_step=0,
        probe_batch_count=1,
        controller_c_mse=c_mse,
        training_threshold_used=c_mse,
        oracle_controller_enabled=True,
    )

    with pytest.raises(ValueError, match="same ordered threshold-arm design"):
        MODULE.analyze_trajectories(
            [default, writer.compact_path], expected_states=1
        )


def test_historical_schema_v2_default_five_arm_stream_remains_readable(tmp_path):
    current = _write_trajectory(
        tmp_path / "current", [(5.0, 4.0, 1.0, 2.0, 3.0)]
    )
    legacy_records = []
    for line in current.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        record["schema_version"] = 2
        record.pop("arm_count", None)
        record.pop("arm_labels", None)
        record.pop("c_mse_arm_index", None)
        record.pop("training_threshold_used", None)
        for arm in record["arms"]:
            arm.pop("arm_label", None)
            arm.pop("threshold_source", None)
            arm.pop("configured_value", None)
        record["within_step"].pop("all_configured_arms", None)
        legacy_records.append(record)

    legacy = tmp_path / "legacy-v2.jsonl"
    legacy.write_text(
        "".join(
            json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
            for record in legacy_records
        ),
        encoding="utf-8",
    )

    result = MODULE.analyze_trajectories([legacy], expected_states=1)

    assert result["training_policy"] == "oracle_c_mse"
    assert result["arm_design"]["arm_count"] == 5
    assert result["arm_design"]["c_mse_arm_index"] == 2
    assert result["arm_design"]["arm_labels"] == [
        "ratio:0.25",
        "ratio:0.5",
        "ratio:1",
        "ratio:1.5",
        "ratio:2",
    ]
