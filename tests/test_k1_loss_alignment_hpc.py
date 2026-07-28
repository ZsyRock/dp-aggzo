import importlib.util
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
RUNNER = SITE / "run_opt_k1_loss_alignment.sh"
LANE = SITE / "run_k1_loss_alignment_lane.sh"
BATCH = SITE / "k1-loss-alignment.sbatch"
SUBMIT = SITE / "submit_k1_loss_alignment.sh"
MANIFEST = SITE / "write_loss_alignment_manifest.py"
MULTI_ANALYZER = ROOT / "scripts" / "analyze_oracle_every_step_trajectories.py"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_manifest_module():
    sys.path.insert(0, str(SITE))
    spec = importlib.util.spec_from_file_location("loss_alignment_manifest", MANIFEST)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_k1_runner_uses_same_step_oracle_controller_and_two_analysis_tiers() -> None:
    source = _source(RUNNER)
    for token in (
        "LR=2e-6",
        "DP_CLIP=200",
        "SLACLIP_C_MIN=1e-8",
        "N=1",
        'STEPS="$STEPS"',
        "ORACLE_MSE_PRIMARY_REFERENCE=realized_batch_size",
        "ORACLE_MSE_SNAPSHOT_MODE=analysis_only",
        "ORACLE_MSE_SAVE_FINAL=false",
        "ORACLE_MSE_C_MIN=1e-8",
        "ORACLE_MSE_TRAINING_CONTROLLER=true",
        "ORACLE_MSE_EVERY_STEP_ENABLED=true",
        'ORACLE_MSE_EVERY_STEP_NOISE_PAIRS="$EVERY_STEP_PAIRS"',
        'ORACLE_MSE_EVERY_STEP_PROBE_BATCHES="$EVERY_STEP_PROBES"',
        "ORACLE_STEPS=${ALIGN_ORACLE_STEPS:-0,1,2,5,10,20,50,100,200,300,400,500,600,700,800,900,999}",
        "ORACLE_PAIRS=${ALIGN_ORACLE_PAIRS:-16}",
        "ORACLE_PROBES=${ALIGN_ORACLE_PROBES:-4}",
        "EVERY_STEP_PAIRS=${ALIGN_EVERY_STEP_PAIRS:-2}",
        "EVERY_STEP_PROBES=${ALIGN_EVERY_STEP_PROBES:-1}",
        "EXPECTED_SHADOW_STATES=${ALIGN_EXPECTED_SHADOW_STATES:-17}",
        "oracle_mse_every_step.jsonl",
        "all_enabled_states_matched",
    ):
        assert token in source


def test_single_quad_h200_allocation_has_five_step_preflight_and_two_lanes() -> None:
    batch = _source(BATCH)
    lane = _source(LANE)
    submit = _source(SUBMIT)
    for token in (
        "#SBATCH --partition=quad_h200",
        "#SBATCH --gres=gpu:2",
        "#SBATCH --ntasks=2",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --mem=192G",
        "#SBATCH --time=24:00:00",
        "ALIGN_STEPS=5",
        "ALIGN_EXPECTED_EVERY_STEPS=5",
        '--ntasks="$ALIGN_LANE_COUNT"',
        "--gpus-per-task=1",
        "--kill-on-bad-exit=1",
        "aggregate_oracle_mse_every_step.json",
        "aggregate_strong_loss_alignment.json",
        "--expected-shadow-states 17",
    ):
        assert token in batch
    assert 'LANE_COUNT=${ALIGN_LANE_COUNT:-2}' in lane
    assert 'seq "$LANE" "$LANE_COUNT" 11' in lane
    assert 'exit "$LANE_RC"' in lane
    assert "sbatch" not in lane
    assert "sbatch" not in batch.lower().replace("#sbatch", "")
    assert "PARTITION=quad_h200" in submit
    assert "--ntasks 2" in submit
    assert "--gres gpu:2" in submit
    assert "--gpus" not in submit


def test_v3_manifest_preregisters_every_step_controller_and_strong_states(
    monkeypatch,
) -> None:
    module = _load_manifest_module()
    assert module.PROFILE.endswith("loss-alignment-v3")
    assert module.TRAJECTORY_COUNT == 12
    assert module.EVERY_STEP_COUNT == 1000
    assert module.SHADOW_STEPS == [
        0,
        1,
        2,
        5,
        10,
        20,
        50,
        100,
        200,
        300,
        400,
        500,
        600,
        700,
        800,
        900,
        999,
    ]
    assert len(module.EXPECTED_SNAPSHOTS) == 17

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
    monkeypatch.setenv("ALIGN_LANE_COUNT", "2")
    payload = module.build_payload(Path("/repo"), Path("/model"), Path("/squad"))

    training = payload["training"]
    preregistration = payload["preregistration"]
    execution = payload["execution"]
    assert training["privacy_claim"].startswith("invalidated")
    assert training["oracle_threshold_search_min"] == 1e-8
    assert preregistration["actual_training_controller"][
        "enabled_at_every_nonempty_optimizer_step"
    ] is True
    assert preregistration["actual_training_controller"]["private_status"] == (
        "NON_PRIVATE"
    )
    assert preregistration["every_step_shadow"]["state_count"] == 1000
    assert preregistration["every_step_shadow"]["noise_pairs_per_state"] == 2
    assert preregistration["every_step_shadow"]["probe_batches_per_state"] == 1
    assert preregistration["strong_validation_state_steps"] == module.SHADOW_STEPS
    assert preregistration["strong_noise_pairs_per_state"] == 16
    assert preregistration["strong_fixed_public_probe_batches"] == 4
    assert preregistration["independent_population_unit"] == (
        "randomized training trajectory"
    )
    assert execution["tasks"] == 2
    assert execution["gpus"] == 2
    assert execution["partitions"] == ["quad_h200"]
    assert execution["memory"] == "192G"


def test_manifest_seed_domains_are_deterministic_unique_and_rng_compatible() -> None:
    module = _load_manifest_module()
    table = module._seed_table()
    assert len(table) == 12
    assert table == module._seed_table()
    assert [row["trajectory_id"] for row in table] == list(range(12))
    for domain in ("direction", "sampler", "dp_noise", "oracle_noise"):
        values = [row[domain] for row in table]
        assert len(set(values)) == 12
    assert all(0 <= row["direction"] < 2**32 - 10_000 for row in table)


def test_v3_document_and_submit_summary_are_consistent() -> None:
    submit = _source(SUBMIT)
    document = _source(SITE / "K1_LOSS_ALIGNMENT.md")
    assert "loss alignment v3" in submit
    assert "every_steps=0..999" in submit
    assert "every_pairs=2 every_probes=1" in submit
    assert "strong_pairs=16 strong_probes=4" in submit
    for token in (
        "twelve independent",
        "every non-empty optimizer step",
        "not a privacy guarantee",
        "two antithetic",
        "Seventeen preregistered",
        "12 rows",
        "quad_h200",
        "five-update",
        "two H200 GPUs",
        "1,000 synchronized",
    ):
        assert token in document


def test_hpc_entrypoints_and_multi_analyzer_are_owner_executable() -> None:
    for path in (RUNNER, LANE, BATCH, SUBMIT, MANIFEST, MULTI_ANALYZER):
        assert path.is_file()
        assert os.access(path, os.X_OK)
