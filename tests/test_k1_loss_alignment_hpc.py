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


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_manifest_module():
    sys.path.insert(0, str(SITE))
    spec = importlib.util.spec_from_file_location("loss_alignment_manifest", MANIFEST)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_k1_runner_preregisters_realized_mezo_reference_and_light_snapshots() -> None:
    source = _source(RUNNER)
    for token in (
        "LR=2e-6",
        "DP_CLIP=200",
        "N=1",
        "STEPS=\"$STEPS\"",
        "ORACLE_MSE_NOISE_PAIRS=\"$ORACLE_PAIRS\"",
        "ORACLE_MSE_PRIMARY_REFERENCE=realized_batch_size",
        "ORACLE_MSE_SNAPSHOT_MODE=analysis_only",
        "ORACLE_MSE_SAVE_FINAL=false",
        '--per_device_eval_batch_size "$EVAL_BATCH_SIZE"',
    ):
        assert token in source


def test_one_allocation_supports_one_or_two_h200_lanes_and_no_nested_sbatch() -> None:
    batch = _source(BATCH)
    lane = _source(LANE)
    assert "#SBATCH --gres=gpu:1" in batch
    assert "#SBATCH --ntasks=1" in batch
    assert "#SBATCH --time=12:00:00" in batch
    assert "--gpus-per-task=1" in batch
    assert "--kill-on-bad-exit=1" in batch
    assert "preflight-smoke" in batch
    assert "seq \"$LANE\" \"$LANE_COUNT\" 11" in lane
    assert 'LANE_COUNT=${ALIGN_LANE_COUNT:-1}' in lane
    assert "sbatch" not in lane
    assert "sbatch" not in batch.lower().replace("#sbatch", "")


def test_manifest_seed_domains_are_deterministic_unique_and_rng_compatible() -> None:
    module = _load_manifest_module()
    table = module._seed_table()
    assert len(table) == 12
    assert [row["trajectory_id"] for row in table] == list(range(12))
    direction = [row["direction"] for row in table]
    assert len(set(direction)) == 12
    assert all(0 <= value < 2**32 - 10_000 for value in direction)
    for domain in ("sampler", "dp_noise", "oracle_noise"):
        values = [row[domain] for row in table]
        assert len(set(values)) == 12
        assert all(0 <= value < 2**63 for value in values)
    assert table == module._seed_table()


def test_new_hpc_entrypoints_are_owner_executable() -> None:
    for path in (RUNNER, LANE, BATCH, SUBMIT, MANIFEST):
        assert path.is_file()
        assert os.access(path, os.X_OK)
