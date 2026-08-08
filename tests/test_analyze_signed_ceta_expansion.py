import importlib.util
import json
import stat
from pathlib import Path

import pytest
import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analyze_signed_ceta_expansion.py"
)
SPEC = importlib.util.spec_from_file_location(
    "analyze_signed_ceta_expansion", SCRIPT
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write_snapshot(
    root: Path, *, state_step: int = 3, factorized: bool = False
) -> Path:
    analysis = root / "analysis"
    analysis.mkdir(parents=True)
    report = {
        "checkpoint_context": {
            "run_id": "synthetic-expansion",
            "trajectory_id": "lane-0",
            "checkpoint_id": f"state-{state_step:06d}",
            "state_step": state_step,
            "observation_threshold_C_obs": 4.0,
            "expected_batch_size_B0": 4.0,
            "realized_batch_size": 6,
            "noise_multiplier": 0.5,
            "num_bins": 5 if factorized else 4,
            **(
                {
                    "anchor_learning_rate": 1.0,
                    "coefficient_sha256": f"coeff-{state_step}",
                    "training_minibatch_sha256": f"batch-{state_step}",
                }
                if factorized
                else {}
            ),
        },
        "loss_surfaces": {
            "fixed_public_probe": {
                "plain_directional_step": {
                    "empirical_eta_optimum_per_threshold": [
                        {
                            "valid": True,
                            "threshold": threshold,
                            "mean_loss": loss,
                        }
                        for threshold, loss in (
                            (2.0, 3.0),
                            (3.2, 2.6),
                            (4.0, 2.0),
                            (5.0, 1.5),
                            (8.0, 1.0),
                        )
                    ],
                    **(
                        {
                            "surface_summary": [
                                {
                                    "threshold": threshold,
                                    "learning_rate": eta,
                                    "loss": {
                                        "mean": (threshold - 5.0) ** 2
                                        + (eta - 2.0) ** 2
                                    },
                                }
                                for threshold in (2.0, 3.2, 4.0, 5.0, 8.0)
                                for eta in (0.5, 1.0, 2.0)
                            ]
                        }
                        if factorized
                        else {}
                    ),
                }
            }
        },
    }
    report_path = analysis / "signed_oracle_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    torch.save(
        torch.tensor([0.2, 0.5, 1.5, 4.0, 8.0, -0.2], dtype=torch.float32),
        analysis / "raw_per_example_scales.pt",
    )
    return report_path


def _run(snapshot_parent: Path, output: Path) -> tuple[list[dict], dict]:
    assert (
        MODULE.main(
            [
                "--run-root",
                str(snapshot_parent),
                "--output-dir",
                str(output),
                "--observation-window-multipliers",
                "1",
                "--noise-fractions",
                "0,1",
                "--action-factor",
                "1.25",
                "--release-repeats",
                "6",
                "--seed",
                "17",
                "--deadband",
                "0",
            ]
        )
        == 0
    )
    rows = [
        json.loads(line)
        for line in (output / "per_state.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    aggregate = json.loads((output / "aggregate.json").read_text(encoding="utf-8"))
    return rows, aggregate


def test_factorized_anchor_audit_keeps_single_release_and_axis_gates_separate(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    _write_snapshot(snapshot, factorized=True)
    output = tmp_path / "factorized-output"
    assert MODULE.main(
        [
            str(snapshot),
            "--output-dir",
            str(output),
            "--observation-window-multipliers",
            "1",
            "--anchor-pairs",
            "default:4:1",
            "--noise-fractions",
            "0,1",
            "--action-factor",
            "1.25",
            "--eta-action-factor",
            "2",
            "--release-repeats",
            "3",
            "--deadband",
            "0",
        ]
    ) == 0
    rows = [
        json.loads(line)
        for line in (output / "per_state.jsonl").read_text().splitlines()
        if line
    ]
    primary = next(row for row in rows if row["condition"]["noise_fraction"] == 1)
    assert primary["condition"]["anchor_name"] == "default"
    oracle = primary["factorized"]["oracle"]["families"]
    assert oracle["c_only"]["c_action"] == "expand"
    assert oracle["eta_only"]["eta_action"] == "increase"
    noisy = primary["factorized"]["methods"]["noisy_pava_plugin"]
    assert noisy["release_count"] == 3
    assert noisy["curve_averaged_before_decision"] is False
    assert set(noisy["families"]) == {"c_only", "eta_only", "joint"}
    aggregate = json.loads((output / "aggregate.json").read_text())
    factorized = aggregate["factorized"]
    key = "noisy_raw_debiased:c_only"
    assert factorized["primary_actual_noise_all_anchor_metrics"][key][
        "release_count"
    ] == 3
    assert "structurally selects hold" in factorized["eta_identifiability_warning"]


def test_single_release_is_primary_and_affine_square_is_debiased(tmp_path: Path) -> None:
    snapshots = tmp_path / "snapshots"
    _write_snapshot(snapshots / "state-3")
    rows, aggregate = _run(snapshots, tmp_path / "output")

    assert len(rows) == 2
    primary = [row for row in rows if row["condition"]["primary_current_mechanism_condition"]]
    assert len(primary) == 1
    primary = primary[0]
    assert primary["condition"]["noise_fraction"] == 1.0
    assert primary["condition"]["observation_window_multiplier"] == 1.0
    assert primary["primary_method"] == "noisy_raw_debiased"
    assert primary["release_contract"]["privacy_accountant_calls"] == 0

    for name in ("noisy_pava_plugin", "noisy_raw_debiased"):
        method = primary["methods"][name]
        assert method["decision_unit"] == "one_joint_gaussian_release"
        assert method["release_count"] == 6
        assert method["valid_decision_rate"] == pytest.approx(1.0)
        assert method["curve_averaged_before_decision"] is False
        assert sum(method["action_counts"].values()) == method["valid_decision_count"]
        assert method["deterministic_decision"] is None

    assert aggregate["primary_method"] == "noisy_raw_debiased"
    assert aggregate["primary_metrics"]["method"] == "noisy_raw_debiased"
    assert aggregate["primary_metrics"]["decision_count"] == 6
    assert aggregate["primary_metrics"]["valid_decision_rate"] == pytest.approx(1.0)
    assert aggregate["primary_metrics"]["probability_nonworse_than_hold"] is not None
    assert aggregate["primary_metrics"]["mean_oracle_local_loss_headroom_vs_hold"] > 0
    assert "noisy_raw_debiased" in aggregate["primary_condition_method_comparisons"]
    assert "never an average" in aggregate["primary_definition"]
    assert aggregate["input_state_count"] == 1


def test_zero_noise_is_one_noiseless_ablation_not_fake_repeats(tmp_path: Path) -> None:
    snapshots = tmp_path / "snapshots"
    _write_snapshot(snapshots / "state-3")
    rows, _ = _run(snapshots, tmp_path / "output")
    zero = next(row for row in rows if row["condition"]["noise_fraction"] == 0.0)
    assert zero["condition"]["configured_release_repeats"] == 6
    assert zero["condition"]["release_repeats"] == 1
    assert zero["condition"]["primary_current_mechanism_condition"] is False
    assert zero["methods"]["noisy_pava_plugin"]["release_count"] == 1
    decision = zero["methods"]["raw_exact"]["deterministic_decision"]
    assert decision["identification_scope"] == "current release identifies only C<=C_t"
    if decision["action"] == "expand":
        assert decision["expand_is_exploration_heuristic"] is True


def test_oracle_action_and_loss_regret_use_local_three_action_surface(
    tmp_path: Path,
) -> None:
    snapshots = tmp_path / "snapshots"
    _write_snapshot(snapshots / "state-3")
    rows, _ = _run(snapshots, tmp_path / "output")
    oracle = rows[0]["oracle_local_loss"]
    assert oracle["valid"] is True
    assert oracle["action"] == "expand"
    assert oracle["thresholds"] == {
        "decrease": pytest.approx(3.2),
        "hold": pytest.approx(4.0),
        "expand": pytest.approx(5.0),
    }
    method = rows[0]["methods"]["raw_exact"]
    assert method["mean_oracle_local_loss_regret"] is not None
    assert method["mean_vs_hold_loss_delta"] is not None
    assert method["spearman_vs_raw_exact"]["role"] == (
        "secondary_curve-ranking_diagnostic"
    )


def _aggregate_row(truth: str, predicted: str, state: int) -> dict:
    confusion = {
        actual: {guess: 0 for guess in MODULE.ACTIONS}
        for actual in MODULE.ACTIONS
    }
    confusion[truth][predicted] = 1
    method = {
        "release_count": 1,
        "valid_decision_count": 1,
        "confusion_counts": confusion,
        "mean_oracle_local_loss_regret": 0.1,
        "mean_vs_hold_loss_delta": -0.01,
        "probability_improves_over_hold": 1.0,
        "probability_nonworse_than_hold": 1.0,
        "oracle_local_loss_headroom_vs_hold": 0.2,
        "mean_regret_fraction_of_headroom": 0.5,
        "spearman_vs_raw_exact": {"median": 0.2},
        "truth_action": truth,
    }
    return {
        "context": {
            "trajectory_id": "lane",
            "checkpoint_id": f"state-{state}",
            "state_step": state,
        },
        "condition": {
            "observation_window_multiplier": 1.0,
            "noise_fraction": 1.0,
        },
        "methods": {"noisy_raw_debiased": method},
    }


def test_balanced_accuracy_is_mean_per_class_recall() -> None:
    rows = [
        _aggregate_row("decrease", "decrease", 0),
        _aggregate_row("hold", "expand", 1),
        _aggregate_row("expand", "expand", 2),
    ]
    aggregate = MODULE.aggregate_rows(rows)
    primary = aggregate["primary_metrics"]
    assert primary["action_accuracy"] == pytest.approx(2.0 / 3.0)
    assert primary["balanced_accuracy"] == pytest.approx(2.0 / 3.0)
    assert primary["valid_decision_rate"] == pytest.approx(1.0)
    assert primary["probability_nonworse_than_hold"] == pytest.approx(1.0)
    assert primary["mean_oracle_local_loss_headroom_vs_hold"] == pytest.approx(0.2)
    assert primary["mean_regret_fraction_of_headroom"] == pytest.approx(0.5)
    assert primary["truth_state_support"] == {
        "decrease": 1,
        "hold": 1,
        "expand": 1,
    }
    assert primary["majority_truth_action_baseline_accuracy"] == pytest.approx(1.0 / 3.0)
    assert primary["per_action_recall"] == {
        "decrease": pytest.approx(1.0),
        "hold": pytest.approx(0.0),
        "expand": pytest.approx(1.0),
    }


def test_deadband_oracle_hold_has_no_headroom_or_regret_fraction() -> None:
    decision = MODULE.decide_local_c_action(
        torch.tensor([1.0, 2.0]),
        torch.tensor([1.0, 1.0]),
        current_c=2.0,
        objective_mode="max",
    )
    oracle = {
        "valid": True,
        "action": "hold",
        "losses": {"decrease": 1.99, "hold": 2.0, "expand": 1.98},
        "best_loss": 1.98,
    }
    summary = MODULE._summarize_decisions(
        [decision],
        oracle=oracle,
        spearmans=[None],
        decision_unit="test",
    )
    assert summary["action_accuracy"] == pytest.approx(1.0)
    assert summary["oracle_local_loss_headroom_vs_hold"] is None
    assert summary["mean_oracle_local_loss_regret"] is None
    assert summary["mean_regret_fraction_of_headroom"] is None
    assert summary["mean_vs_hold_loss_delta"] == pytest.approx(0.0)
    assert summary["probability_nonworse_than_hold"] == pytest.approx(1.0)


def test_seeded_analysis_is_reproducible_and_outputs_are_private_mode_600(
    tmp_path: Path,
) -> None:
    snapshots = tmp_path / "snapshots"
    _write_snapshot(snapshots / "state-3")
    rows_one, aggregate_one = _run(snapshots, tmp_path / "out-one")
    rows_two, aggregate_two = _run(snapshots, tmp_path / "out-two")
    assert rows_one == rows_two
    assert aggregate_one == aggregate_two
    for path in (
        tmp_path / "out-one" / "per_state.jsonl",
        tmp_path / "out-one" / "aggregate.json",
    ):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert aggregate_one["privacy_claim_allowed"] is False


def test_missing_raw_scales_fails_closed(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    report = _write_snapshot(snapshot)
    report.with_name("raw_per_example_scales.pt").unlink()
    with pytest.raises(FileNotFoundError, match="raw scale tensor is missing"):
        MODULE.main(
            [
                str(snapshot),
                "--output-dir",
                str(tmp_path / "output"),
                "--observation-window-multipliers",
                "1",
                "--noise-fractions",
                "1",
                "--release-repeats",
                "2",
            ]
        )


def test_cli_requires_actual_noise_and_current_window_in_design(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    _write_snapshot(snapshot)
    with pytest.raises(ValueError, match="must contain 1.0"):
        MODULE.main(
            [
                str(snapshot),
                "--output-dir",
                str(tmp_path / "output"),
                "--observation-window-multipliers",
                "1.25",
                "--noise-fractions",
                "0,0.5",
                "--release-repeats",
                "2",
            ]
        )


def test_refuses_to_overwrite_completed_analysis(tmp_path: Path) -> None:
    snapshots = tmp_path / "snapshots"
    _write_snapshot(snapshots / "state-3")
    output = tmp_path / "output"
    _run(snapshots, output)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _run(snapshots, output)
