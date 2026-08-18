import importlib.util
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
RUNNER = SITE / "run_opt_oracle_mse_pilot.sh"
SBATCH = SITE / "oracle-mse-opt-k16.sbatch"
SUBMIT = SITE / "submit_oracle_mse_pilot.sh"
MANIFEST = SITE / "write_oracle_mse_manifest.py"
DOC = SITE / "ORACLE_MSE_PILOT.md"
SMOKE_RUNNER = SITE / "run_opt_oracle_mse_smoke.sh"
SMOKE_SBATCH = SITE / "oracle-mse-opt-smoke.sbatch"
SMOKE_SUBMIT = SITE / "submit_oracle_mse_smoke.sh"
CUDA_METRICS = SITE / "run_with_cuda_metrics.py"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _manifest_module():
    spec = importlib.util.spec_from_file_location("oracle_manifest", MANIFEST)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_runner_is_the_preregistered_paper_smallest_opt_design() -> None:
    source = _text(RUNNER)
    for assignment in (
        "MODEL=\"$DPAGGZO_OPT_MODEL_ROOT\"",
        "TASK=SQuAD",
        "LR=1e-5",
        "EPS=1e-3",
        "SEED=0",
        "TRAIN=1000",
        "DEV=500",
        "EVAL=1000",
        "STEPS=1000",
        "DP_EPS=2",
        "DP_DELTA=1e-5",
        "DP_CLIP=7.5",
        "DP_SAMPLE_RATE=0.064",
        "EXPECTED_BATCH_SIZE=",
        "N=16",
        "METHOD=baseline",
        "RANDOM_DIRECTION_SEED=100",
        "SAMPLER_SEED=314159",
        "DP_NOISE_SEED=271828",
        "PRIVACY_RNG_MODE=reproducible_non_private",
        "LOGGING_MODE=diagnostic_non_private",
        "ORACLE_MSE_STEPS=0,100,500,900,999",
        "ORACLE_MSE_NOISE_PAIRS=8",
        "ORACLE_MSE_SEED=20260724",
        "ORACLE_MSE_PROBE_BATCHES=4",
        "ORACLE_MSE_SAVE_FINAL=true",
    ):
        assert assignment in source
    assert "Refusing to overwrite" in source


def test_one_h200_allocation_runs_one_gpu_step_and_checks_summary() -> None:
    source = _text(SBATCH)
    assert "#SBATCH --partition=dual_h200,quad_h200" in source
    assert "#SBATCH --nodes=1" in source
    assert "#SBATCH --ntasks=1" in source
    assert "#SBATCH --gres=gpu:1" in source
    assert "#SBATCH --cpus-per-task=8" in source
    assert "#SBATCH --mem=96G" in source
    assert "#SBATCH --time=1-00:00:00" in source
    assert source.count("srun --exact --exclusive") == 1
    assert source.count("--gpus-per-task=1") == 1
    assert "sbatch " not in source
    assert "scripts/summarize_oracle_mse.py" in source
    assert "--expected-shadow-states 5" in source
    assert "SUMMARY_RC=$?" in source
    assert "--summary-exit-code \"$SUMMARY_RC\"" in source
    assert "DPAGGZO_COMMIT" not in source


def test_submitter_freezes_dirty_snapshot_and_test_only_creates_no_run() -> None:
    source = _text(SUBMIT)
    assert "experiments/oracle-mse-pilot" in source
    assert "SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot" in source
    assert '"$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"' in source
    assert "write_oracle_mse_manifest.py" in source
    assert "--opt-model \"$DPAGGZO_OPT_MODEL_ROOT\"" in source
    assert "--squad \"$DPAGGZO_SQUAD_DATASET\"" in source
    assert "if ((TEST_ONLY == 0)); then" in source
    assert "SBATCH_ARGS+=(--test-only)" in source
    assert "DPAGGZO_AFTEROK_JOB_ID" in source
    assert 'SBATCH_ARGS+=(--dependency "afterok:$AFTEROK_JOB_ID")' in source
    assert "it must not create a formal experiment" in source
    assert "--gres gpu:1" in source
    assert "DPAGGZO_COMMIT" not in source


def test_manifest_preregisters_exact_six_snapshot_contract(tmp_path) -> None:
    module = _manifest_module()
    assert module.EXPECTED_SHADOW_STEPS == [0, 100, 500, 900, 999]
    assert module.EXPECTED_SNAPSHOTS == [
        "state-step-000000-initial",
        "state-step-000100-early",
        "state-step-000500-middle",
        "state-step-000900-late",
        "state-step-000999-late",
        "state-step-001000-final",
    ]

    repo = tmp_path / "repo"
    model = tmp_path / "model"
    squad = tmp_path / "squad"
    repo.mkdir()
    model.mkdir()
    squad.mkdir()
    (repo / "tracked.py").write_text("BASE = 1\n", encoding="utf-8")
    (model / "pytorch_model.bin").write_bytes(b"tiny-test-weight")
    (squad / "train.arrow").write_bytes(b"tiny-test-data")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "tracked.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Oracle Test",
            "-c",
            "user.email=oracle@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    (repo / "tracked.py").write_text("BASE = 2\n", encoding="utf-8")
    (repo / "untracked.sh").write_text("true\n", encoding="utf-8")

    payload = module.build_payload(repo, model, squad)
    assert payload["repository"]["git_status"] == [
        " M tracked.py",
        "?? untracked.sh",
    ]
    assert set(payload["repository"]["checkout_file_sha256"]) == {
        "tracked.py",
        "untracked.sh",
    }
    design = payload["oracle_analysis_preregistration"]
    assert design["threshold_ratios_to_c_mse"] == [0.25, 0.5, 1.0, 1.5, 2.0]
    assert design["num_noise_pairs"] == 8
    assert design["fixed_public_probe_batches"] == 4
    assert payload["execution"]["expected_snapshot_names"] == module.EXPECTED_SNAPSHOTS
    assert "direction-weighted parameter-space error" in " ".join(
        design["planned_summaries"]
    )
    assert payload["execution"]["dependency_afterok_job_id"] is None
    assert payload["assets"]["opt_1_3b"]["tree_sha256"]
    assert payload["assets"]["squad"]["tree_sha256"]


def test_runbook_labels_privacy_and_reuse_limits() -> None:
    source = _text(DOC)
    assert "owner-only" in source
    assert "do not change the accountant or training trajectory" in source
    assert "Exact resume of the original private trajectory is not yet certified" in source
    assert "completion_status.json" in source
    assert "DPAGGZO_AFTEROK_JOB_ID" in source


def test_real_step_smoke_has_minimal_fixed_oracle_design() -> None:
    source = _text(SMOKE_RUNNER)
    for assignment in (
        "STEPS=1",
        "EVAL_STEPS=1",
        "N=16",
        "DP_EPS=2",
        "DP_CLIP=7.5",
        "ORACLE_MSE_STEPS=0",
        "ORACLE_MSE_NOISE_PAIRS=1",
        "ORACLE_MSE_PROBE_BATCHES=1",
        "ORACLE_MSE_SAVE_FINAL=true",
        "PYTHON_BIN=\"$SCRIPT_DIR/python_with_cuda_metrics.sh\"",
    ):
        assert assignment in source
    assert "DPAGGZO_CUDA_METRICS_FILE=$RUN_ROOT/runtime_metrics.json" in source


def test_smoke_allocation_supports_explicit_h200_or_a100() -> None:
    submit = _text(SMOKE_SUBMIT)
    sbatch = _text(SMOKE_SBATCH)
    assert "GPU_PROFILE=h200" in submit
    assert "DEFAULT_PARTITIONS=dual_h200,quad_h200" in submit
    assert "DEFAULT_PARTITIONS=a100" in submit
    assert "GRES=gpu:h200:1" in submit
    assert "GRES=gpu:a100:1" in submit
    assert "--smoke --gpu-type \"$GPU_TYPE\"" in submit
    assert "SBATCH_ARGS+=(--test-only)" in submit
    assert sbatch.count("srun --exact --exclusive") == 1
    assert "--expected-shadow-states 1" in sbatch
    assert "DPAGGZO_COMMIT" not in sbatch
    assert "runtime_metrics" in _text(MANIFEST)


def test_smoke_manifest_expects_state_zero_and_final(tmp_path) -> None:
    module = _manifest_module()
    repo = tmp_path / "repo"
    model = tmp_path / "model"
    squad = tmp_path / "squad"
    repo.mkdir()
    model.mkdir()
    squad.mkdir()
    (repo / "source.py").write_text("VALUE = 1\n", encoding="utf-8")
    (model / "weights.bin").write_bytes(b"weight")
    (squad / "data.arrow").write_bytes(b"data")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "source.py"], check=True)
    subprocess.run(
        [
            "git", "-C", str(repo), "-c", "user.name=Smoke Test",
            "-c", "user.email=smoke@example.invalid", "commit", "-qm", "fixture",
        ],
        check=True,
    )
    payload = module.build_payload(repo, model, squad, smoke=True, gpu_type="A100")
    assert payload["profile"] == module.SMOKE_PROFILE
    assert payload["training"]["max_steps"] == 1
    assert payload["oracle_analysis_preregistration"]["shadow_state_steps"] == [0]
    assert payload["oracle_analysis_preregistration"]["num_noise_pairs"] == 1
    assert payload["oracle_analysis_preregistration"]["fixed_public_probe_batches"] == 1
    assert payload["execution"]["expected_snapshot_names"] == [
        "state-step-000000-initial",
        "state-step-000001-final",
    ]
    assert payload["execution"]["gpu_type"] == "A100"
    assert payload["execution"]["partitions"] == ["a100"]


def test_cuda_metrics_wrapper_records_elapsed_and_peak_fields(tmp_path) -> None:
    target = tmp_path / "target.py"
    output = tmp_path / "metrics.json"
    target.write_text("VALUE = sum(range(10))\n", encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(CUDA_METRICS),
            "--output",
            str(output),
            "--",
            str(target),
        ],
        check=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["elapsed_seconds"] > 0
    assert "torch_cuda_max_memory_allocated_bytes" in payload
    assert "torch_cuda_max_memory_reserved_bytes" in payload
    assert payload["exit_code"] == 0
