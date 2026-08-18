import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
RUNNER = SITE / "run_opt_k1_c10_loss_grid.sh"
LANE = SITE / "run_k1_c10_loss_grid_lane.sh"
BATCH = SITE / "k1-c10-loss-grid.sbatch"
SUBMIT = SITE / "submit_k1_c10_loss_grid.sh"
MANIFEST = SITE / "write_c10_loss_grid_manifest.py"
DOCUMENT = SITE / "K1_C10_LOSS_GRID.md"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_manifest_module():
    sys.path.insert(0, str(SITE))
    spec = importlib.util.spec_from_file_location("c10_grid_manifest", MANIFEST)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compact_record(step: int, *, threshold: float = 10.0, enabled: bool = False):
    return {
        "state_step": step,
        "probe_batches_sha256": "a" * 64,
        "oracle_training_controller": {
            "enabled": enabled,
            "threshold_used_by_same_mechanism_step": threshold,
        },
        "one_step_probe_loss_references": {
            "non_dp_mezo_realized_batch": 1.25,
        },
        "arms": [
            {
                "threshold": float(index + 1),
                "is_c_mse": index == 4,
            }
            for index in range(9)
        ]
        + [
            {"threshold": 10.0, "is_c_mse": False},
        ],
    }


def _write_stream(path: Path, module, mutate=None) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for step in range(module.EVERY_STEP_COUNT):
            record = _compact_record(step)
            if mutate is not None:
                mutate(record, step)
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def test_runner_uses_fixed_c10_broad_grid_and_fixed_probe_policy() -> None:
    source = _source(RUNNER)
    for token in (
        "DP_CLIP=\"$FIXED_TRAINING_THRESHOLD\"",
        "C10_GRID_TRAINING_THRESHOLD:-10",
        "ORACLE_MSE_TRAINING_CONTROLLER=false",
        "ORACLE_MSE_EVERY_STEP_ENABLED=true",
        "ORACLE_MSE_EVERY_STEP_PROBE_POLICY=\"$PROBE_POLICY\"",
        "ORACLE_MSE_EVERY_STEP_COMPARISON_MULTIPLIERS=\"$COMPARISON_MULTIPLIERS\"",
        "ORACLE_MSE_EVERY_STEP_ABSOLUTE_THRESHOLDS=\"$ABSOLUTE_THRESHOLDS\"",
        "0.125,0.25,0.5,0.75,1,1.25,1.5,2,3,4",
        "ORACLE_PAIRS=${C10_GRID_ORACLE_PAIRS:-16}",
        "ORACLE_PROBES=${C10_GRID_ORACLE_PROBES:-4}",
        "EVERY_STEP_PAIRS=${C10_GRID_EVERY_STEP_PAIRS:-2}",
        "EVERY_STEP_PROBES=${C10_GRID_EVERY_STEP_PROBES:-1}",
        "fixed_c10_every_step_audit.json",
        "non_dp_mezo_realized_batch",
        "--save_total_limit 4",
    ):
        assert token in source


def test_allocation_has_two_h200_lanes_six_trajectories_and_preflight() -> None:
    batch = _source(BATCH)
    lane = _source(LANE)
    for token in (
        "#SBATCH --partition=quad_h200",
        "#SBATCH --gres=gpu:2",
        "#SBATCH --ntasks=2",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --mem=192G",
        "#SBATCH --time=24:00:00",
        "C10_GRID_STEPS=5",
        "C10_GRID_EXPECTED_EVERY_STEPS=5",
        '--ntasks="$C10_GRID_LANE_COUNT"',
        "--gpus-per-task=1",
        "--kill-on-bad-exit=1",
        "aggregate_oracle_mse_every_step.json",
        "aggregate_strong_loss_alignment.json",
        "export_oracle_every_step_table.py",
        "every_step_c_loss_table.csv",
        "--training-policy fixed --expected-training-threshold 10",
    ):
        assert token in batch
    assert 'LANE_COUNT=${C10_GRID_LANE_COUNT:-2}' in lane
    assert 'TRAJECTORY_COUNT=${C10_GRID_TRAJECTORY_COUNT:-6}' in lane
    assert 'seq "$LANE" "$LANE_COUNT" 5' in lane
    assert "sbatch" not in lane
    assert "sbatch" not in batch.lower().replace("#sbatch", "")


def test_submit_uses_separate_root_and_overridable_afterany_dependency() -> None:
    source = _source(SUBMIT)
    for token in (
        "experiments/k1-fixed-c10-broad-grid",
        "DPAGGZO_C10_DEPENDENCY_JOB_ID:-1329532",
        '--dependency "afterany:$DEPENDENCY_JOB_ID"',
        '"$SOURCE_SNAPSHOT/hpc/andyhpc/k1-c10-loss-grid.sbatch"',
        "C10_GRID_TRAJECTORY_COUNT=6",
        "oracle_controller=false",
    ):
        assert token in source
    # Scheduling state is intentionally written beside, not into, the manifest.
    assert "slurm_dependency.txt" in source


def test_manifest_preregisters_fixed_training_and_broad_grid(monkeypatch) -> None:
    module = _load_manifest_module()
    assert module.TRAJECTORY_COUNT == 6
    assert module.EVERY_STEP_COUNT == 1000
    assert module.FIXED_TRAINING_THRESHOLD == 10.0
    assert module.COMPARISON_MULTIPLIERS == [
        0.125,
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        2.0,
        3.0,
        4.0,
    ]
    assert len(module.SHADOW_STEPS) == 17

    monkeypatch.setattr(
        module,
        "asset_inventory",
        lambda path: {
            "path": str(path),
            "file_count": 1,
            "total_bytes": 1,
            "tree_sha256": "asset-hash",
        },
    )
    monkeypatch.setattr(module, "checkout_hashes", lambda _repo: {"a": "b"})
    monkeypatch.setattr(module, "git_status", lambda _repo: [" M test"])
    monkeypatch.setattr(module, "_git", lambda _repo, *_args: "test-git-value")
    monkeypatch.setenv("C10_GRID_LANE_COUNT", "2")
    monkeypatch.setenv("C10_GRID_TRAJECTORY_COUNT", "6")
    payload = module.build_payload(Path("/repo"), Path("/model"), Path("/squad"))

    training = payload["training"]
    preregistration = payload["preregistration"]
    execution = payload["execution"]
    assert training["fixed_clip_threshold"] == 10.0
    assert training["oracle_training_controller_enabled"] is False
    assert preregistration["every_step_comparison_multipliers_to_exact_c_mse"] == (
        module.COMPARISON_MULTIPLIERS
    )
    assert preregistration["every_step_absolute_comparison_thresholds"] == [10.0]
    assert preregistration["every_step_shadow"]["probe_selection"] == "fixed_prefix"
    assert preregistration["every_step_shadow"]["noise_pairs_per_state"] == 2
    assert preregistration["strong_noise_pairs_per_state"] == 16
    assert preregistration["strong_validation_threshold_multipliers"] == [
        0.25,
        0.5,
        1.0,
        1.5,
        2.0,
    ]
    assert preregistration["strong_fixed_public_probe_batches"] == 4
    assert preregistration["checkpoint_policy"]["trajectory_00"].startswith(
        "retain checkpoints"
    )
    assert execution["tasks"] == execution["gpus"] == 2
    assert execution["scheduler_dependency"].startswith("runtime")
    assert "1329532" not in json.dumps(payload)


def test_manifest_seed_domains_are_deterministic_and_unique() -> None:
    module = _load_manifest_module()
    table = module._seed_table()
    assert table == module._seed_table()
    assert [row["trajectory_id"] for row in table] == list(range(6))
    for domain in ("direction", "sampler", "dp_noise", "oracle_noise"):
        assert len({row[domain] for row in table}) == 6
    assert all(0 <= row["direction"] < 2**32 - 10_000 for row in table)


def test_stream_validator_accepts_complete_fixed_c10_contract(tmp_path) -> None:
    module = _load_manifest_module()
    stream = tmp_path / "compact.jsonl"
    _write_stream(stream, module)
    result = module._validate_every_step_stream(stream)
    assert result["steps"] == list(range(1000))
    assert result["probe_hash"] == "a" * 64
    assert result["minimum_arm_count"] == 10


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda record, step: record["oracle_training_controller"].update(
                enabled=(step == 10)
            ),
            "controller enabled",
        ),
        (
            lambda record, step: record["oracle_training_controller"].update(
                threshold_used_by_same_mechanism_step=(11.0 if step == 10 else 10.0)
            ),
            "not C=10",
        ),
        (
            lambda record, step: record.update(
                probe_batches_sha256=("b" * 64 if step == 10 else "a" * 64)
            ),
            "probe hash changes",
        ),
    ],
)
def test_stream_validator_rejects_contract_drift(tmp_path, mutate, message) -> None:
    module = _load_manifest_module()
    stream = tmp_path / "compact.jsonl"
    _write_stream(stream, module, mutate)
    with pytest.raises(ValueError, match=message):
        module._validate_every_step_stream(stream)


def test_document_states_outputs_nonprivacy_and_commands() -> None:
    source = _source(DOCUMENT)
    for token in (
        "six independent",
        "`C=10` at every step",
        "NON-PRIVATE",
        "same-state unclipped non-DP MeZO loss",
        "fixed_prefix",
        "16 antithetic pairs",
        "two H200 GPUs",
        "afterany:1329532",
        "submit_k1_c10_loss_grid.sh --test-only",
        "states 0–999",
    ):
        assert token in source


def test_new_hpc_entrypoints_are_owner_executable() -> None:
    for path in (RUNNER, LANE, BATCH, SUBMIT, MANIFEST):
        assert path.is_file()
        assert os.access(path, os.X_OK)
