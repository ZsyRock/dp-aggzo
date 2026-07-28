import json
import os
from copy import deepcopy

import pytest
import torch

from dp_aggzo.oracle_every_step import (
    EveryStepShadowWriter,
    analyze_compact_records,
    full_owner_record,
    load_compact_records,
    summarize_shadow_report,
)
from dp_aggzo.oracle_shadow import run_shadow_loss_experiment


def _shadow_report(arm_losses=(5.0, 4.0, 1.0, 2.0, 3.0), pairs=1):
    branch_calls = 0

    def branch(_update):
        nonlocal branch_calls
        arm = branch_calls // (2 * pairs)
        branch_calls += 1
        return arm_losses[arm]

    result = run_shadow_loss_experiment(
        torch.tensor([[2.0, 2.0]], dtype=torch.float64),
        expected_batch_size=4.0,
        noise_multiplier=6**0.5,
        num_noise_pairs=pairs,
        noise_seed=17,
        branch_loss_callback=branch,
        reference_loss_callback=lambda update: float(update.square().sum().item()),
        primary_reference="realized_batch_size",
    )
    assert branch_calls == 5 * 2 * pairs
    return result.report


def test_compact_record_contains_every_step_five_c_alignment_contract():
    report = _shadow_report(pairs=1)
    c_mse = report["oracle"]["comparison_primary"]["threshold"]

    compact = summarize_shadow_report(
        report,
        state_step=7,
        probe_batch_count=1,
        detail_tier="every_step_minimal",
        controller_c_mse=c_mse,
        training_threshold_used=c_mse,
        oracle_controller_enabled=True,
        probe_batches_sha256="a" * 64,
    )

    assert compact["state_step"] == 7
    assert compact["mechanism_step_evaluated"] == 8
    assert compact["primary_mse_reference"] == "realized_batch_size"
    assert compact["num_noise_pairs"] == 1
    assert compact["probe_batch_count"] == 1
    assert [arm["threshold_ratio"] for arm in compact["arms"]] == [
        0.25,
        0.5,
        1.0,
        1.5,
        2.0,
    ]
    assert all(
        len(arm["antithetic_pair_mean_probe_losses"]) == 1
        for arm in compact["arms"]
    )
    c_arm_draw = compact["arms"][2]["antithetic_draw_probe_losses"][0]
    assert set(c_arm_draw) == {
        "antithetic_pair_index",
        "positive_standard_noise_probe_loss",
        "negative_standard_noise_probe_loss",
        "pair_mean_probe_loss",
    }
    assert c_arm_draw["pair_mean_probe_loss"] == pytest.approx(
        0.5
        * (
            c_arm_draw["positive_standard_noise_probe_loss"]
            + c_arm_draw["negative_standard_noise_probe_loss"]
        )
    )
    assert compact["one_step_probe_loss_references"]["no_update_frozen_theta"] >= 0
    assert compact["one_step_probe_loss_references"][
        "non_dp_mezo_realized_batch"
    ] >= 0
    assert compact["counterfactual_noise_design"][
        "independent_of_actual_training_release_noise"
    ] is True
    assert compact["within_step"]["best_mean_probe_loss_arm_indices"] == [2]
    assert compact["within_step"]["c_mse_is_unique_best_mean_probe_loss"] is True
    assert compact["within_step"]["c_mse_mean_probe_loss_regret"] == 0.0
    assert compact["within_step"]["spearman_theory_mse_vs_mean_probe_loss"] is not None
    assert compact["within_step"]["pairwise_concordance"][
        "lower_mse_lower_loss_fraction"
    ] is not None
    assert compact["oracle_training_controller"]["threshold_matches_target"] is True
    json.dumps(compact, allow_nan=False)


def test_compact_record_requires_realized_batch_oracle_and_controller_agreement():
    expected_reference = run_shadow_loss_experiment(
        torch.tensor([[2.0]], dtype=torch.float64),
        1,
        1,
        1,
        1,
        lambda update: float(update.square().sum().item()),
    ).report
    with pytest.raises(ValueError, match="realized-batch"):
        summarize_shadow_report(
            expected_reference,
            state_step=0,
            probe_batch_count=1,
        )

    report = _shadow_report()
    c_mse = report["oracle"]["comparison_primary"]["threshold"]
    with pytest.raises(ValueError, match="core oracle controller"):
        summarize_shadow_report(
            report,
            state_step=0,
            probe_batch_count=1,
            controller_c_mse=1.1 * c_mse,
        )
    with pytest.raises(ValueError, match="must report its C_MSE target"):
        summarize_shadow_report(
            report,
            state_step=0,
            probe_batch_count=1,
            training_threshold_used=c_mse,
            oracle_controller_enabled=True,
        )


def test_owner_writer_persists_full_and_compact_jsonl_with_mode_0600(tmp_path):
    report = _shadow_report(pairs=1)
    c_mse = report["oracle"]["comparison_primary"]["threshold"]
    writer = EveryStepShadowWriter(tmp_path)
    compact = writer.append(
        report,
        state_step=0,
        probe_batch_count=1,
        controller_c_mse=c_mse,
        training_threshold_used=c_mse,
        oracle_controller_enabled=True,
    )

    assert load_compact_records(writer.compact_path) == [compact]
    full = json.loads(writer.full_path.read_text(encoding="utf-8"))
    assert full["summary"] == compact
    assert full["shadow_report"] == report
    assert full["summary_sha256"] == full_owner_record(compact, report)[
        "summary_sha256"
    ]
    assert os.stat(writer.compact_path).st_mode & 0o777 == 0o600
    assert os.stat(writer.full_path).st_mode & 0o777 == 0o600

    with pytest.raises(ValueError, match="strictly increasing"):
        writer.append(report, state_step=0, probe_batch_count=1)

    # A new writer audits synchronization before appending on resume.
    writer.full_path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent"):
        EveryStepShadowWriter(tmp_path)


def test_owner_full_keeps_raw_coefficients_while_compact_keeps_only_digest(
    tmp_path,
):
    report = _shadow_report(pairs=1)
    c_mse = report["oracle"]["comparison_primary"]["threshold"]
    writer = EveryStepShadowWriter(tmp_path)
    compact = writer.append(
        report,
        state_step=0,
        probe_batch_count=1,
        controller_c_mse=c_mse,
        training_threshold_used=c_mse,
        oracle_controller_enabled=True,
        raw_scalar_coefficients=[2.0, 2.0],
    )

    coefficient_metadata = compact["raw_scalar_coefficients"]
    assert coefficient_metadata["count"] == 2
    assert len(coefficient_metadata["sha256"]) == 64
    assert coefficient_metadata["values_stored_in_compact_jsonl"] is False
    assert "values" not in coefficient_metadata
    full = json.loads(writer.full_path.read_text(encoding="utf-8"))
    owner_values = full["owner_only_raw_scalar_coefficients"]
    assert owner_values["values"] == [2.0, 2.0]
    assert owner_values["sha256"] == coefficient_metadata["sha256"]
    assert "EXACT PRIVATE" in owner_values["warning"]

    with pytest.raises(ValueError, match="count must equal"):
        summarize_shadow_report(
            report,
            state_step=1,
            probe_batch_count=1,
            raw_scalar_coefficients=[2.0],
        )


def test_across_step_analyzer_reports_winner_frequency_and_dependency_warning():
    first = summarize_shadow_report(
        _shadow_report((5.0, 4.0, 1.0, 2.0, 3.0)),
        state_step=0,
        probe_batch_count=1,
    )
    second = summarize_shadow_report(
        _shadow_report((5.0, 4.0, 3.0, 2.0, 1.0)),
        state_step=1,
        probe_batch_count=1,
    )
    third = deepcopy(first)
    third["state_step"] = 3
    third["mechanism_step_evaluated"] = 4

    result = analyze_compact_records([first, second, third])

    assert result["state_count"] == 3
    assert result["missing_state_steps"] == [2]
    assert result["all_intermediate_steps_present"] is False
    assert result["c_mse_best_or_tied_mean_probe_loss"] == {
        "count": 2,
        "fraction": pytest.approx(2 / 3),
    }
    winners = result["winner_by_threshold_ratio"]
    assert winners[2]["best_or_tied_step_count"] == 2
    assert winners[4]["best_or_tied_step_count"] == 1
    assert "dependent" in result["analysis_only_warning"]
    json.dumps(result, allow_nan=False)
