import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "hpc/andyhpc/periodic-utility-1000-manifest.py"
RUNNER = ROOT / "hpc/andyhpc/run_periodic_utility_1000_lane.sh"
SBATCH = ROOT / "hpc/andyhpc/periodic-utility-1000-a100.sbatch"
SUBMIT = ROOT / "hpc/andyhpc/submit_periodic_utility_1000.sh"


def _module():
    spec = importlib.util.spec_from_file_location("periodic_utility_manifest", MANIFEST_PATH)
    module = importlib.util.module_from_spec(spec); assert spec.loader is not None
    spec.loader.exec_module(module); return module


def test_manifest_is_the_direct_five_arm_three_seed_question():
    module = _module(); lanes = module._lanes()
    assert len(lanes) == 15
    assert [lane["name"] for lane in lanes[:5]] == [
        "fixed_t1", "fixed_t8", "signed_t8", "fixed_t16", "signed_t16"
    ]
    assert {lane["steps"] for lane in lanes} == {1000}
    assert {(lane["name"], lane["arm"], lane["period_length_T"]) for lane in lanes} == {
        ("fixed_t1", "fixed", 1), ("fixed_t8", "fixed", 8),
        ("signed_t8", "signed", 8), ("fixed_t16", "fixed", 16),
        ("signed_t16", "signed", 16),
    }


def test_runner_separates_original_baseline_from_dp_release_only_signed():
    source = RUNNER.read_text(encoding="utf-8")
    assert "METHOD=baseline" in source
    assert "METHOD=slaclip" in source
    assert "PRIVACY_RNG_MODE=system" in source
    assert "LOGGING_MODE=dp_safe" in source
    assert "ORACLE_CETA_LIVE_SOURCE=signed_release_projected" in source
    assert "ORACLE_CETA_VISIBLE_ONLY_LIVE=true" in source
    assert "ORACLE_CETA_SAVE_RAW_SCALES=false" in source
    assert "SIGNED_SLACLIP_ORACLE_DEBUG=false" in source
    assert '"post_update_private_batch_loss" in row' in source
    assert 'row.get("accountant_is_privacy_guarantee") is not True' in source


def test_slurm_is_one_a100_one_non_array_allocation():
    batch = SBATCH.read_text(encoding="utf-8"); submit = SUBMIT.read_text(encoding="utf-8")
    assert "#SBATCH --gres=gpu:a100:1" in batch
    assert "#SBATCH --time=20:00:00" in batch
    assert "#SBATCH --array" not in batch
    assert "--gres gpu:a100:1" in submit
    assert 'wc -l <"$PLAN") -eq 15' in batch
    assert batch.count("srun ") == 1
    assert "sbatch" not in RUNNER.read_text(encoding="utf-8")


def test_analyzer_primary_claim_matches_user_concern():
    source = (ROOT / "scripts/analyze_periodic_utility_1000.py").read_text(encoding="utf-8")
    assert '("signed_t8", "fixed_t1")' in source
    assert '("signed_t16", "fixed_t1")' in source
    assert '"primary_endpoint": "test F1"' in source
    assert "positive_seed_rate" in source
