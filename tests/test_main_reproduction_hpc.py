import ast
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "hpc" / "andyhpc" / "configs"
SBATCH = ROOT / "hpc" / "andyhpc" / "paper-main-reproduction-a100.sbatch"
SUBMIT = ROOT / "hpc" / "andyhpc" / "submit_paper_main_reproduction.sh"
MANIFEST = ROOT / "hpc" / "andyhpc" / "write_main_reproduction_manifest.py"

EXPECTED = {
    "mnli_dpzero_n1_eps2_analysis_test.yaml": (1, 2.0, 5000, 2e-6, 200.0),
    "mnli_dpaggzo_n64_eps05_analysis_test.yaml": (64, 0.5, 500, 2e-4, 1.0),
    "mnli_dpaggzo_n64_eps1_analysis_test.yaml": (64, 1.0, 1000, 4e-5, 5.0),
    "mnli_dpzero_n1_eps6_analysis_test.yaml": (1, 6.0, 5000, 2e-6, 200.0),
    "mnli_dpaggzo_n64_eps6_analysis_test.yaml": (64, 6.0, 1000, 3.2e-5, 25.0),
}


def test_main_reproduction_configs_match_official_artifact_commands():
    for name, expected in EXPECTED.items():
        config = yaml.safe_load((CONFIG_ROOT / name).read_text(encoding="utf-8"))
        n, epsilon, steps, learning_rate, clip = expected
        assert config["backend"] == "roberta"
        assert config["runtime"]["run_test"] is True
        assert config["runtime"]["logging_mode"] == "diagnostic_non_private"
        assert config["experiment"]["task"] == "MNLI"
        assert config["experiment"]["num_k_shot"] == 512
        assert config["zeroth_order"]["num_directions"] == n
        assert config["training"]["steps"] == steps
        assert config["training"]["learning_rate"] == learning_rate
        assert config["dp"]["epsilon"] == epsilon
        assert config["dp"]["clip_threshold"] == clip
        assert config["dp"]["sample_rate"] == 0.0416
        assert config["seeds"]["model_and_data"] == 42
        assert config["seeds"]["random_direction"] == 100


def test_main_reproduction_is_one_a100_one_allocation_with_sequential_lanes():
    sbatch = SBATCH.read_text(encoding="utf-8")
    submit = SUBMIT.read_text(encoding="utf-8")

    assert "#SBATCH --nodes=1" in sbatch
    assert "#SBATCH --ntasks=1" in sbatch
    assert "#SBATCH --gres=gpu:1" in sbatch
    assert "#SBATCH --partition=a100" in sbatch
    assert "for config_name" in sbatch
    assert " &\n" not in sbatch
    assert "\nsbatch " not in sbatch.lower()
    assert "--gres gpu:1" in submit
    assert "--nodes 1" in submit
    assert "--ntasks 1" in submit
    assert "SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot" in submit
    assert "--only baseline" in sbatch
    assert "LANE_COMPLETE" in sbatch


def test_manifest_is_valid_python_and_records_analysis_scope():
    source = MANIFEST.read_text(encoding="utf-8")
    ast.parse(source, filename=str(MANIFEST))

    assert "analysis_only_contains_exact_private_training_statistics" in source
    assert '"raw_per_example_coefficients_saved": False' in source
    assert "runtime_source_sha256" in source
    for name in EXPECTED:
        assert name in source
