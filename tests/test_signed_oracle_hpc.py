import importlib.util
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
RUNNER = SITE / "run_opt_signed_oracle_smoke.sh"
SBATCH = SITE / "signed-oracle-opt-smoke.sbatch"
SUBMIT = SITE / "submit_signed_oracle_smoke.sh"
MANIFEST = SITE / "write_signed_oracle_smoke_manifest.py"
DOCUMENT = SITE / "SIGNED_ORACLE_SMOKE.md"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _manifest_module():
    sys.path.insert(0, str(SITE))
    spec = importlib.util.spec_from_file_location("signed_oracle_manifest", MANIFEST)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_is_minimal_k1_c10_signed_oracle_profile() -> None:
    source = _text(RUNNER)
    for token in (
        "MODEL=\"$DPAGGZO_OPT_MODEL_ROOT\"",
        "TASK=SQuAD",
        "LR=2e-6",
        "EPS=1e-3",
        "TRAIN=1000",
        "DEV=500",
        "EVAL=1000",
        "DP_EPS=2",
        "DP_DELTA=1e-5",
        "DP_CLIP=10",
        "DP_SAMPLE_RATE=0.064",
        "N=1",
        "METHOD=baseline",
        "PRIVACY_RNG_MODE=reproducible_non_private",
        "LOGGING_MODE=diagnostic_non_private",
        "SIGNED_SLACLIP_ENABLED=false",
        "SIGNED_SLACLIP_CONTROLLER_ENABLED=false",
        "SIGNED_SLACLIP_ORACLE_DEBUG=false",
        "ORACLE_MSE_TRAINING_CONTROLLER=false",
        "ORACLE_MSE_EVERY_STEP_ENABLED=false",
        "SIGNED_ORACLE_ENABLED=true",
        "SIGNED_ORACLE_OUTPUT_DIR=\"$SIGNED_OUTPUT\"",
        "SIGNED_ORACLE_SAVE_RAW_SCALES=false",
        "PYTHON_BIN=\"$SCRIPT_DIR/python_with_cuda_metrics.sh\"",
    ):
        assert token in source
    for default in (
        "SIGNED_ORACLE_TRAINING_STEPS:-1",
        "SIGNED_ORACLE_CHECKPOINT_FRACTIONS-0",
        "SIGNED_ORACLE_C_MULTIPLIERS:-0.5,1,2",
        "SIGNED_ORACLE_ETA_MULTIPLIERS:-0.5,1,2",
        "SIGNED_ORACLE_NUM_NOISE_REPEATS:-32",
        "SIGNED_ORACLE_NUM_BINS:-8",
        "SIGNED_ORACLE_SIGNED_RELEASE_REPEATS:-32",
    ):
        assert default in source
    assert "Refusing to overwrite" in source
    assert "HF_HUB_OFFLINE=1" in source


def test_sbatch_uses_one_gpu_step_and_manifest_success_gate() -> None:
    source = _text(SBATCH)
    for token in (
        "#SBATCH --partition=dual_h200,quad_h200",
        "#SBATCH --gres=gpu:h200:1",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --mem=96G",
        "#SBATCH --time=04:00:00",
        "--verify-existing",
        "--gpus-per-task=1",
        "--training-exit-code \"$TRAINING_RC\"",
        "FINALIZE_RC=$?",
        "state-step-*-signed-*",
        "COMPLETE",
        "signed_oracle_report.json",
    ):
        assert token in source
    assert source.count("srun --exact --exclusive") == 1
    command_lines = [
        line.strip()
        for line in source.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert not any(line.startswith("sbatch ") for line in command_lines)


def test_submitter_supports_h200_a100_test_only_and_readonly_snapshot() -> None:
    source = _text(SUBMIT)
    for token in (
        "GPU_PROFILE=h200",
        "DEFAULT_PARTITIONS=dual_h200,quad_h200",
        "DEFAULT_PARTITIONS=a100",
        "GRES=gpu:h200:1",
        "GRES=gpu:a100:1",
        "experiments/signed-oracle-feasibility-smoke",
        "SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot",
        '"$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"',
        "write_signed_oracle_smoke_manifest.py",
        "chmod -R go-rwx,u-w \"$SOURCE_SNAPSHOT\"",
        "if ((TEST_ONLY == 0)); then",
        "SBATCH_ARGS+=(--test-only)",
        '"$SOURCE_SNAPSHOT/hpc/andyhpc/signed-oracle-opt-smoke.sbatch"',
    ):
        assert token in source


def test_manifest_resolves_smoke_and_records_exact_contract(monkeypatch) -> None:
    module = _manifest_module()
    for name in (
        "SIGNED_ORACLE_TRAINING_STEPS",
        "SIGNED_ORACLE_STEPS",
        "SIGNED_ORACLE_CHECKPOINT_FRACTIONS",
        "SIGNED_ORACLE_C_MULTIPLIERS",
        "SIGNED_ORACLE_ETA_MULTIPLIERS",
        "SIGNED_ORACLE_NUM_NOISE_REPEATS",
        "SIGNED_ORACLE_EVAL_NUM_BATCHES",
        "SIGNED_ORACLE_STEP_MODE",
        "SIGNED_ORACLE_NUM_BINS",
        "SIGNED_ORACLE_SIGNED_RELEASE_REPEATS",
        "SIGNED_ORACLE_FINITE_DIFFERENCE_RADII",
        "SIGNED_ORACLE_SEED",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module, "checkout_hashes", lambda _repo: {"a": "b"})
    monkeypatch.setattr(module, "git_status", lambda _repo: [" M source.py"])
    monkeypatch.setattr(module, "_git", lambda _repo, *_args: "git-value")
    monkeypatch.setattr(
        module,
        "asset_inventory",
        lambda path: {
            "path": str(path),
            "file_count": 1,
            "total_bytes": 1,
            "tree_sha256": "asset-tree",
        },
    )
    payload = module.build_payload(
        Path("/repo"), Path("/model"), Path("/squad"), gpu_type="H200"
    )
    design = payload["diagnostic_preregistration"]
    assert payload["training"]["num_zeroth_order_directions"] == 1
    assert payload["training"]["initial_and_fixed_training_clip_threshold"] == 10.0
    assert payload["training"]["learning_rate"] == 2e-6
    assert design["resolved_state_steps"] == [0]
    assert design["c_multipliers_to_c_mse"] == [0.5, 1.0, 2.0]
    assert design["eta_multipliers_to_training_lr"] == [0.5, 1.0, 2.0]
    assert design["signed_slaclip_num_bins"] == 8
    assert design["num_loss_noise_repeats"] == 32
    assert design["signed_release_repeats"] == 32
    assert design["signed_online_controller_enabled"] is False
    assert design["legacy_oracle_training_controller_enabled"] is False
    contract = payload["artifact_contract"]
    assert contract["minimum_verified_complete_states"] == 1
    assert contract["required_analysis_files"] == list(
        module.REQUIRED_ANALYSIS_FILES
    )
    assert payload["execution"]["gpu_type"] == "H200"
    assert payload["execution"]["partitions"] == ["dual_h200", "quad_h200"]


def test_manifest_artifact_validator_requires_owner_only_complete_bundle(tmp_path) -> None:
    module = _manifest_module()
    from dp_aggzo.oracle_artifacts import save_oracle_snapshot

    payload = {
        "execution": {"signed_output_relative_dir": "run/signed_oracle_output"},
        "artifact_contract": {
            "expected_state_steps": [0],
            "minimum_verified_complete_states": 1,
        },
    }
    state = save_oracle_snapshot(
        tmp_path / "run" / "signed_oracle_output",
        state_step=0,
        label="signed-initial",
        state_semantics="test frozen state",
        json_artifacts={"analysis/signed_oracle_report.json": {}},
        text_artifacts={
            "analysis/loss_surface_replicates.jsonl": '{"ok": true}\n',
            "analysis/per_c_summary.jsonl": '{"ok": true}\n',
            "analysis/signed_reconstruction.jsonl": '{"ok": true}\n',
        },
    )
    report = state / "analysis" / "signed_oracle_report.json"

    reports, failures = module._artifact_reports(ROOT, tmp_path, payload)
    assert failures == []
    assert len(reports) == 1
    assert reports[0]["state_step"] == 0
    assert reports[0]["complete"] is True

    report.chmod(0o644)
    reports, failures = module._artifact_reports(ROOT, tmp_path, payload)
    assert reports == []
    assert any("owner-only" in failure for failure in failures)


def test_manifest_finalizer_accepts_verified_smoke_contract(tmp_path) -> None:
    module = _manifest_module()
    from dp_aggzo.oracle_artifacts import save_oracle_snapshot

    run_relative = "run"
    signed_relative = "run/signed_oracle_output"
    payload = {
        "schema_version": 1,
        "profile": module.PROFILE,
        "repository": {
            "commit": "test-commit",
            "checkout_tree_sha256": "test-tree",
        },
        "execution": {
            "run_relative_dir": run_relative,
            "signed_output_relative_dir": signed_relative,
            "runtime_metrics_relative_path": "run/runtime_metrics.json",
            "gpu_type": "H200",
        },
        "artifact_contract": {
            "expected_state_steps": [0],
            "minimum_verified_complete_states": 1,
        },
    }
    manifest = tmp_path / "submission_manifest.json"
    module._write_json_exclusive(manifest, payload)
    module._write_text_exclusive(
        tmp_path / "submission_manifest.sha256",
        module._sha256_file(manifest) + "\n",
    )
    save_oracle_snapshot(
        tmp_path / signed_relative,
        state_step=0,
        label="signed-initial",
        state_semantics="test frozen state",
        json_artifacts={"analysis/signed_oracle_report.json": {}},
        text_artifacts={
            "analysis/loss_surface_replicates.jsonl": '{"ok": true}\n',
            "analysis/per_c_summary.jsonl": '{"ok": true}\n',
            "analysis/signed_reconstruction.jsonl": '{"ok": true}\n',
        },
    )
    run_root = tmp_path / run_relative
    (run_root / "final_metrics.json").write_text("{}\n", encoding="utf-8")
    (run_root / "stdout.log").write_text("ok\n", encoding="utf-8")
    (run_root / "stderr.log").write_text("", encoding="utf-8")
    (run_root / "runtime_metrics.json").write_text(
        json.dumps(
            {
                "cuda_available": True,
                "cuda_device_name": "NVIDIA H200",
                "exit_code": 0,
                "elapsed_seconds": 1.0,
                "torch_cuda_max_memory_allocated_bytes": 1,
                "torch_cuda_max_memory_reserved_bytes": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert module.finalize(ROOT, tmp_path, training_exit_code=0) == 0
    completion = json.loads(
        (tmp_path / "completion_status.json").read_text(encoding="utf-8")
    )
    assert completion["overall_success"] is True
    assert completion["verified_complete_state_count"] == 1


def test_document_has_smoke_full_commands_and_artifact_contract() -> None:
    source = _text(DOCUMENT)
    for token in (
        "NON-PRIVATE",
        "`C=10`",
        "scalar (`n=1`)",
        "--gpu h200 --test-only",
        "--gpu a100",
        "SIGNED_ORACLE_NUM_BINS=40",
        "SIGNED_ORACLE_NUM_NOISE_REPEATS=200",
        "SIGNED_ORACLE_SIGNED_RELEASE_REPEATS=200",
        "COMPLETE",
        "analysis/signed_oracle_report.json",
        "analysis/loss_surface_replicates.jsonl",
        "analysis/per_c_summary.jsonl",
        "analysis/signed_reconstruction.jsonl",
        "completion_status.json",
    ):
        assert token in source


def test_signed_oracle_hpc_entrypoints_are_owner_executable() -> None:
    for path in (RUNNER, SBATCH, SUBMIT, MANIFEST):
        assert path.is_file()
        assert os.access(path, os.X_OK)
