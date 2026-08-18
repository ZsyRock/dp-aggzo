import importlib.util
from pathlib import Path

import pytest

from dp_aggzo.oracle_artifacts import save_oracle_snapshot


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_oracle_mse.py"
SPEC = importlib.util.spec_from_file_location("summarize_oracle_mse", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _report(step: int, losses):
    ratios = [0.25, 0.5, 1.0, 1.5, 2.0]
    rows = []
    arms = []
    for arm_index, (ratio, loss) in enumerate(zip(ratios, losses)):
        for pair in range(2):
            rows.extend(
                [
                    {
                        "arm_index": arm_index,
                        "antithetic_pair_index": pair,
                        "probe_loss": loss - 0.1,
                    },
                    {
                        "arm_index": arm_index,
                        "antithetic_pair_index": pair,
                        "probe_loss": loss + 0.1,
                    },
                ]
            )
        arms.append(
            {
                "threshold_ratio": ratio,
                "theory_expected_batch_reference": {"total_mse": (ratio - 1) ** 2},
                "antithetic_pair_summary": {
                    "probe_loss": {"mean": loss},
                    "paired_probe_loss_delta_vs_c_mse": {
                        "mean": loss - losses[2]
                    },
                    "probe_loss_regret_vs_unclipped_expected_batch_size": {
                        "mean": loss - 0.5
                    },
                    "probe_loss_regret_vs_decay_only": {
                        "mean": loss - 0.75
                    },
                    "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size": {
                        "mean": (ratio - 1.0) ** 2 + 0.25
                    },
                },
            }
        )
    return {
        "privacy_classification": MODULE.CLASSIFICATION,
        "checkpoint_context": {"state_step": step},
        "oracle": {
            "primary_expected_batch_reference": {"threshold": 2.0 + step},
            "realized_mezo_reference_sensitivity": {"threshold": 2.5 + step},
        },
        "threshold_arms": arms,
        "draw_rows": rows,
        "cross_arm_summary": {
            "num_independent_pairs": 2,
            "spearman_theory_total_mse_vs_mean_probe_loss_regret_to_unclipped_expected_batch_reference": 1.0,
            "spearman_theory_coefficient_mse_vs_mean_direction_weighted_parameter_error": 1.0,
        },
    }


def test_summary_uses_state_level_deltas_and_verifies_final_archive(tmp_path):
    save_oracle_snapshot(
        tmp_path,
        state_step=0,
        label="initial",
        state_semantics="theta0",
        json_artifacts={
            "analysis/shadow_report": _report(0, [1.4, 1.1, 1.0, 1.2, 1.5])
        },
    )
    save_oracle_snapshot(
        tmp_path,
        state_step=5,
        label="middle",
        state_semantics="theta5",
        json_artifacts={
            "analysis/shadow_report": _report(5, [1.5, 1.2, 1.0, 1.1, 1.4])
        },
    )
    save_oracle_snapshot(
        tmp_path,
        state_step=10,
        label="final",
        state_semantics="theta10",
    )

    result = MODULE.summarize(tmp_path, expected_shadow_states=2)

    assert result["verified_snapshot_count"] == 3
    assert result["shadow_state_count"] == 2
    assert result["final_archive_count"] == 1
    assert result["c_mse_best_or_tied_state_count"] == 2
    half = next(item for item in result["ratio_summaries"] if item["threshold_ratio"] == 0.5)
    assert half["state_as_unit_paired_loss_delta_vs_c_mse"]["mean"] == pytest.approx(0.15)
    assert result["states"][0]["state_step"] == 0
    assert result["states"][0][
        "spearman_theory_coefficient_mse_vs_direction_weighted_parameter_error"
    ] == pytest.approx(1.0)
    assert result[
        "spearman_all_state_arm_cells_direction_weighted_parameter_error_vs_probe_loss_regret_decay_only"
    ] is not None
    assert result["final_archives"][0]["state_step"] == 10


def test_summary_rejects_missing_expected_state(tmp_path):
    save_oracle_snapshot(
        tmp_path,
        state_step=0,
        label="initial",
        state_semantics="theta0",
        json_artifacts={
            "analysis/shadow_report": _report(0, [1.4, 1.1, 1.0, 1.2, 1.5])
        },
    )
    with pytest.raises(ValueError, match="expected 2 shadow states"):
        MODULE.summarize(tmp_path, expected_shadow_states=2)
