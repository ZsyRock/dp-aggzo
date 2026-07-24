from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT
    / "hpc"
    / "andyhpc"
    / "configs"
    / "mnli_dpaggzo_n256_eps6_analysis_test.yaml"
)
ROBERTA_RUNNER = ROOT / "hpc" / "andyhpc" / "run_roberta_paper_k256_eps6.sh"
OPT_RUNNER = ROOT / "hpc" / "andyhpc" / "run_opt_paper_k64_eps2.sh"
SBATCH = ROOT / "hpc" / "andyhpc" / "paper-k256-k64-baselines.sbatch"
SUBMIT = ROOT / "hpc" / "andyhpc" / "submit_paper_k256_k64.sh"
MANIFEST = (
    ROOT / "hpc" / "andyhpc" / "write_paper_k256_k64_manifest.py"
)


def test_roberta_config_matches_official_artifact_k256_eps6_command():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    assert config["runtime"]["run_test"] is True
    assert config["runtime"]["logging_mode"] == "diagnostic_non_private"
    assert config["experiment"]["num_k_shot"] == 512
    assert config["training"] == {
        "steps": 1000,
        "eval_steps": 100,
        "batch_size": 64,
        "learning_rate": 1e-4,
        "zero_order_eps": 1e-3,
        "weight_decay": 0.0,
    }
    assert config["zeroth_order"]["num_directions"] == 256
    assert config["dp"] == {
        "clip_threshold": 2.5,
        "epsilon": 6.0,
        "delta": 1e-5,
        "sample_rate": 0.0416,
        "expected_batch_size": None,
        "adjacency": "add_remove",
    }
    assert config["seeds"]["model_and_data"] == 42
    assert config["seeds"]["random_direction"] == 100


def test_opt_runner_matches_official_artifact_k64_eps2_command():
    text = OPT_RUNNER.read_text(encoding="utf-8")

    for assignment in (
        "LR=6e-5",
        "EPS=1e-3",
        "EVAL_STEPS=250",
        "DP_EPS=2",
        "DP_DELTA=1e-5",
        "DP_CLIP=2",
        "DP_SAMPLE_RATE=0.064",
        "STEPS=1000",
        "N=64",
        "METHOD=baseline",
    ):
        assert assignment in text


def test_followup_uses_one_allocation_two_parallel_single_gpu_steps():
    roberta = ROBERTA_RUNNER.read_text(encoding="utf-8")
    sbatch = SBATCH.read_text(encoding="utf-8")

    assert "--only baseline" in roberta
    assert "#SBATCH --gres=gpu:2" in sbatch
    assert sbatch.count("srun --exact --exclusive") == 2
    assert sbatch.count("--gpus-per-task=1") == 2
    assert "ROBERTA_SUMMARY_RC=$?" in sbatch
    assert "OPT_SUMMARY_RC=$?" in sbatch
    assert "overall_success" in sbatch


def test_submission_freezes_and_verifies_a_per_run_source_snapshot():
    submit = SUBMIT.read_text(encoding="utf-8")
    sbatch = SBATCH.read_text(encoding="utf-8")
    manifest = MANIFEST.read_text(encoding="utf-8")

    assert "SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot" in submit
    assert '"$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"' in submit
    assert "--verify-existing" in sbatch
    assert "source snapshot hash drift" in manifest
    assert "analysis_only_contains_exact_private_statistics" in manifest
    assert "undisclosed winning K=256, epsilon=2" in manifest
