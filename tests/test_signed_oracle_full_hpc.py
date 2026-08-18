import importlib.util
import json
import os
import stat
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
RUNNER = SITE / "run_opt_signed_oracle_full_lane.sh"
SBATCH = SITE / "signed-oracle-opt-full.sbatch"
SUBMIT = SITE / "submit_signed_oracle_full.sh"
MANIFEST = SITE / "write_signed_oracle_full_manifest.py"
DOCUMENT = SITE / "SIGNED_ORACLE_FULL.md"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _module():
    sys.path.insert(0, str(SITE))
    spec = importlib.util.spec_from_file_location("signed_oracle_full_manifest", MANIFEST)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_job_is_one_four_h200_allocation_with_four_parallel_steps() -> None:
    source = _text(SBATCH)
    for token in (
        "#SBATCH --partition=quad_h200",
        "#SBATCH --ntasks=4",
        "#SBATCH --gres=gpu:h200:4",
        "#SBATCH --cpus-per-task=12",
        "#SBATCH --mem=1400000M",
        "#SBATCH --exclusive",
        "#SBATCH --time=2-12:00:00",
        "#SBATCH --signal=B:USR1@64800",
        "--gpus-per-task=1",
        "--mem=350000M",
        "for lane in 0 1 2 3",
        "ENSEMBLE_ANALYSIS=$OUTPUT_ROOT/ensemble_analysis",
        "Expected 20 COMPLETE state directories",
        "DPAGGZO_SHARED_STOP_MARKER",
        "publish_shared_stop_marker",
        'env DPAGGZO_TRAJECTORY_ID="$RUN_RELATIVE" DPAGGZO_LANE="$lane"',
        "--quarantine-partials",
        'ANALYZER_PID=$!',
        'kill -0 "$ANALYZER_PID"',
        'FINALIZER_PID=$!',
        'kill -0 "$FINALIZER_PID"',
    ):
        assert token in source
    assert source.count("srun --exact --exclusive") == 1
    assert "sbatch " not in "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith("#")
    )
    assert source.index('PIDS+=("$!")') < source.index('for pid in "${PIDS[@]}"')
    assert source.index("ALL_OK == 0") < source.index("ENSEMBLE_ANALYSIS=")
    assert source.index('ANALYZER_PID=$!') < source.index('trap - USR1 TERM INT')
    assert source.index('FINALIZER_PID=$!') < source.index('trap - USR1 TERM INT')
    assert "kill -USR1" not in source


def test_full_lane_keeps_baseline_path_and_runs_complete_analysis() -> None:
    source = _text(RUNNER)
    for token in (
        "LR=2e-6",
        "EPS=1e-3",
        "DP_CLIP=10",
        "DP_SAMPLE_RATE=0.064",
        "N=1",
        "METHOD=baseline",
        "SIGNED_SLACLIP_ENABLED=false",
        "SIGNED_SLACLIP_CONTROLLER_ENABLED=false",
        "SIGNED_ORACLE_ENABLED=true",
        "SIGNED_ORACLE_SAVE_RAW_SCALES=true",
        "SIGNED_ORACLE_STEPS:-0,100,500,900,999",
        "SIGNED_ORACLE_NUM_NOISE_REPEATS:-200",
        "SIGNED_ORACLE_NUM_BINS:-40",
        "SIGNED_ORACLE_SIGNED_RELEASE_REPEATS:-1000",
        "SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS:-400",
        "SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES:-4",
        "SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS:-1,4",
        "--save_on_interrupt",
        "--save_steps \"$SAVE_STEPS\"",
        "analyze_signed_oracle_feasibility.py",
        "--plots",
        "analysis_summary.json",
    ):
        assert token in source
    assert "trap publish_local_stop_request USR1 TERM INT" in source
    assert "kill -USR1" not in source
    assert source.index("analysis_summary.json") < source.rindex("LANE_COMPLETE")


def test_submitter_has_fresh_test_and_same_root_resume_modes() -> None:
    source = _text(SUBMIT)
    for token in (
        "--test-only",
        "--resume",
        "SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot",
        "DPAGGZO_RESUME=1",
        "--gres gpu:h200:4",
        "--time 2-12:00:00",
        "--signal B:USR1@64800",
        "--no-requeue",
        "write_signed_oracle_full_manifest.py",
        "--record-submission",
        "--write-resume-env",
        "git -C \"$DPAGGZO_REPO\" ls-files -co --exclude-standard -z",
        "rsync -a --from0 --files-from=\"$SOURCE_FILE_LIST\"",
    ):
        assert token in source
    assert "chmod -R go-rwx,u-w \"$SOURCE_SNAPSHOT\"" in source
    assert "rsync -a --exclude='.pytest_cache/'" not in source


def test_manifest_resolves_four_independent_lanes(monkeypatch) -> None:
    module = _module()
    defaults = {
        "SIGNED_ORACLE_TRAINING_STEPS": "1000",
        "SIGNED_ORACLE_STEPS": "0,100,500,900,999",
        "SIGNED_ORACLE_CHECKPOINT_FRACTIONS": "",
        "SIGNED_ORACLE_C_MULTIPLIERS": "0.125,0.25,0.5,1,2,4,8",
        "SIGNED_ORACLE_ETA_MULTIPLIERS": "0.0625,0.25,1,4,16",
        "SIGNED_ORACLE_NUM_NOISE_REPEATS": "200",
        "SIGNED_ORACLE_EVAL_NUM_BATCHES": "1",
        "SIGNED_ORACLE_STEP_MODE": "plain_directional_step",
        "SIGNED_ORACLE_NUM_BINS": "40",
        "SIGNED_ORACLE_SIGNED_RELEASE_REPEATS": "1000",
        "SIGNED_ORACLE_FINITE_DIFFERENCE_RADII": "1e-5,3e-5,1e-4",
        "SIGNED_ORACLE_SEED": "20260728",
        "SIGNED_ORACLE_LOSS_C_MULTIPLIERS": "0.0625,0.25,1,4,8",
        "SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS": "400",
        "SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES": "4",
        "SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS": "1,4",
    }
    for name, value in defaults.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(module.smoke, "checkout_hashes", lambda _repo: {"a": "b"})
    monkeypatch.setattr(module.smoke, "git_status", lambda _repo: [])
    monkeypatch.setattr(module.smoke, "_git", lambda _repo, *_args: "git-value")
    monkeypatch.setattr(module, "_runtime_source_hashes", lambda _repo: {"a": "b"})
    monkeypatch.setattr(
        module.smoke,
        "asset_inventory",
        lambda path: {
            "path": str(path),
            "file_count": 1,
            "total_bytes": 1,
            "tree_sha256": "asset-tree",
        },
    )
    payload = module.build_payload(
        Path("/repo"), Path("/model"), Path("/squad"), run_id="test"
    )
    assert len(payload["lanes"]) == 4
    assert [row["train_seed"] for row in payload["lanes"]] == [0, 1, 2, 3]
    assert [row["model_and_data_seed"] for row in payload["lanes"]] == [0, 1, 2, 3]
    assert [row["train_subset_seed"] for row in payload["lanes"]] == [0, 1, 2, 3]
    assert [row["trajectory_id"] for row in payload["lanes"]] == [
        "lane-0-trainseed-0",
        "lane-1-trainseed-1",
        "lane-2-trainseed-2",
        "lane-3-trainseed-3",
    ]
    assert len({row["sampler_seed"] for row in payload["lanes"]}) == 4
    assert payload["artifact_contract"]["expected_state_steps"] == [0, 100, 500, 900, 999]
    assert payload["diagnostic_preregistration"]["num_loss_noise_repeats"] == 200
    assert payload["diagnostic_preregistration"]["signed_release_repeats"] == 1000
    assert payload["diagnostic_preregistration"]["confirmatory_num_noise_repeats"] == 400
    assert payload["artifact_contract"]["raw_scale_persistence_enabled"] is True
    assert payload["diagnostic_preregistration"]["signed_slaclip_num_bins"] == 40
    assert payload["execution"]["single_slurm_allocation"] is True
    assert payload["execution"]["concurrent_single_gpu_lanes"] == 4
    assert payload["execution"]["signal"] == "B:USR1@64800"
    assert payload["execution"]["resume_environment"][
        "SIGNED_ORACLE_TRAIN_SEEDS"
    ] == "0,1,2,3"
    assert payload["execution"]["resume_environment"][
        "SIGNED_ORACLE_STEPS"
    ] == "0,100,500,900,999"
    assert payload["repository"]["runtime_source_file_sha256"] == {"a": "b"}
    assert payload["artifact_contract"]["required_trajectory_analysis_files"] == [
        "trajectory_state_metrics.csv",
        "trajectory_metrics.csv",
        "trajectory_ensemble_metrics.csv",
    ]
    assert "exactly four" in payload["artifact_contract"][
        "ensemble_reduction_rule"
    ]


def test_full_entrypoints_are_owner_executable_and_documented() -> None:
    for path in (RUNNER, SBATCH, SUBMIT, MANIFEST):
        assert path.is_file()
        assert os.access(path, os.X_OK)
    source = _text(DOCUMENT)
    for token in (
        "one Slurm job",
        "four-H200",
        "NON-PRIVATE",
        "--resume",
        "200 paired",
        "400 independent",
        "K=40",
        "eighteen hours",
        "not internally resumable",
        "eight plots",
        "independent scientific unit",
        "trajectory_state_metrics.csv",
        "no population confidence interval",
        "skipped",
        "runtime-visible file",
        "RESUME_REQUIRED",
        "forensic",
    ):
        assert token in source


def test_dpaggzo_passes_lane_seed_to_hf_and_subset_seed() -> None:
    source = _text(ROOT / "opt" / "examples" / "dpaggzo.sh")
    assert '--seed "$SEED"' in source
    assert '--train_set_seed "$SEED"' in source


def test_runtime_source_hashes_every_non_git_file(tmp_path) -> None:
    module = _module()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("metadata", encoding="utf-8")
    (tmp_path / "tracked.py").write_text("tracked = True\n", encoding="utf-8")
    # The inventory is intentionally independent of Git ignore semantics.
    (tmp_path / "ignored_shadow.py").write_text("shadow = True\n", encoding="utf-8")

    inventory = module._runtime_source_hashes(tmp_path)

    assert set(inventory) == {"tracked.py", "ignored_shadow.py"}


def test_resume_environment_is_written_from_immutable_manifest(tmp_path) -> None:
    module = _module()
    payload = {
        "schema_version": 1,
        "profile": module.PROFILE,
        "execution": {
            "resume_environment": {
                "SIGNED_ORACLE_STEPS": "0,17,99",
                "SIGNED_ORACLE_TRAIN_SEEDS": "5,6,7,8",
            }
        },
    }
    manifest = tmp_path / "submission_manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "submission_manifest.sha256").write_text(
        module.smoke._sha256_file(manifest), encoding="utf-8"
    )
    destination = tmp_path / "resume.env"

    module._write_resume_environment(tmp_path, destination)

    assert destination.read_text(encoding="utf-8").splitlines() == [
        "export SIGNED_ORACLE_STEPS=0,17,99",
        "export SIGNED_ORACLE_TRAIN_SEEDS=5,6,7,8",
    ]
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600


def test_resume_quarantines_and_inventories_stale_atomic_snapshot_dirs(tmp_path) -> None:
    module = _module()
    attempt = tmp_path / "attempts" / "12345"
    attempt.mkdir(parents=True)
    checkpoint_root = (
        tmp_path
        / "lane-0"
        / "signed_oracle_output"
        / "oracle_checkpoints"
    )
    checkpoint_root.mkdir(parents=True)
    complete = checkpoint_root / "state-step-000000-signed-k40"
    complete.mkdir()
    (complete / "COMPLETE").write_text("complete", encoding="utf-8")
    stale = checkpoint_root / ".state-step-000100-signed-k40.tmp-deadbeef"
    stale.mkdir()
    (stale / "partial.pt").write_bytes(b"partial-state")
    payload = {
        "lanes": [
            {
                "lane": 0,
                "signed_output_relative_dir": "lane-0/signed_oracle_output",
            }
        ]
    }

    report = module.quarantine_stale_snapshot_temporaries(
        tmp_path, payload, attempt_id="12345"
    )

    assert report["quarantined_count"] == 1
    assert not stale.exists()
    assert (complete / "COMPLETE").is_file()
    destination = tmp_path / report["records"][0]["quarantine_relative_path"]
    assert (destination / "partial.pt").read_bytes() == b"partial-state"
    assert report["records"][0]["file_count"] == 1
    assert (attempt / "quarantined_partial_snapshots.json").is_file()
    assert stat.S_IMODE(destination.stat().st_mode) == 0o700
    assert stat.S_IMODE((destination / "partial.pt").stat().st_mode) == 0o600


def test_runtime_metrics_requires_auditable_trajectory_and_gpu_identity(tmp_path) -> None:
    module = _module()
    lane = {"lane": 0, "run_relative_dir": "lane-0-trainseed-0"}
    attempt = tmp_path / lane["run_relative_dir"] / "attempts" / "123"
    attempt.mkdir(parents=True)
    metrics_path = attempt / "runtime_metrics.json"
    record = {
        "cuda_available": True,
        "exit_code": 0,
        "cuda_device_name": "NVIDIA H200",
        "cuda_device_uuid": "GPU-0000",
        "cuda_visible_devices": "0",
        "slurm_local_id": "0",
        "slurm_process_id": "0",
        "trajectory_id": lane["run_relative_dir"],
    }
    metrics_path.write_text(json.dumps(record), encoding="utf-8")

    _records, failures = module._runtime_metrics(tmp_path, lane)
    assert failures == []

    record["trajectory_id"] = "wrong-lane"
    metrics_path.write_text(json.dumps(record), encoding="utf-8")
    _records, failures = module._runtime_metrics(tmp_path, lane)
    assert any("matching trajectory identity" in failure for failure in failures)


def test_gpu_audit_is_per_allocation_and_allows_resume_on_a_new_gpu() -> None:
    module = _module()
    lane_results = [
        {
            "lane": 0,
            "trajectory_id": "lane-0-trainseed-0",
            "runtime_attempts": [
                {
                    "path": "/attempts/first/lane0.json",
                    "cuda_available": True,
                    "cuda_device_name": "NVIDIA H200",
                    "cuda_device_uuid": "GPU-A",
                    "trajectory_id": "lane-0-trainseed-0",
                    "slurm_job_id": "first",
                },
                {
                    "path": "/attempts/resume/lane0.json",
                    "cuda_available": True,
                    "cuda_device_name": "NVIDIA H200",
                    "cuda_device_uuid": "GPU-D",
                    "trajectory_id": "lane-0-trainseed-0",
                    "slurm_job_id": "resume",
                },
            ],
        },
        {
            "lane": 1,
            "trajectory_id": "lane-1-trainseed-1",
            "runtime_attempts": [
                {
                    "path": "/attempts/first/lane1.json",
                    "cuda_available": True,
                    "cuda_device_name": "NVIDIA H200",
                    "cuda_device_uuid": "GPU-B",
                    "trajectory_id": "lane-1-trainseed-1",
                    "slurm_job_id": "first",
                },
                {
                    "path": "/attempts/resume/lane1.json",
                    "cuda_available": True,
                    "cuda_device_name": "NVIDIA H200",
                    "cuda_device_uuid": "GPU-A",
                    "trajectory_id": "lane-1-trainseed-1",
                    "slurm_job_id": "resume",
                },
            ],
        },
    ]

    audit, failures = module._gpu_allocation_audit(lane_results)

    assert failures == []
    assert audit["first"]["lane_to_gpu_uuid"] == {"0": "GPU-A", "1": "GPU-B"}
    assert audit["resume"]["lane_to_gpu_uuid"] == {"0": "GPU-D", "1": "GPU-A"}

    lane_results[1]["runtime_attempts"][1]["cuda_device_uuid"] = "GPU-D"
    _audit, failures = module._gpu_allocation_audit(lane_results)
    assert any("did not use distinct" in failure for failure in failures)


def test_analysis_status_accepts_reasoned_plot_skips_as_warnings(tmp_path) -> None:
    module = _module()
    output = tmp_path / "analysis"
    output.mkdir(mode=0o700)
    for relative in module.TRAJECTORY_ANALYSIS_FILES:
        path = output / relative
        path.write_text("header\n", encoding="utf-8")
        path.chmod(0o600)
    plots = [
        {
            "plot": f"plot-{index}",
            "filename": f"plots/{index}.png",
            "data_filename": None,
            "status": "skipped",
            "reason": "metric is scientifically undefined for this state",
        }
        for index in range(8)
    ]
    summary_path = output / "analysis_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "plots_requested": True,
                "plots": plots,
                "plots_written": 0,
                "plots_skipped": 8,
                "output_files": list(module.TRAJECTORY_ANALYSIS_FILES),
                "trajectory_analysis": {"independent_trajectory_count": 4},
            }
        ),
        encoding="utf-8",
    )
    summary_path.chmod(0o600)

    failures, warnings = module._analysis_status(
        summary_path, expected_trajectory_count=4
    )

    assert failures == []
    assert len(warnings) == 8
    assert all("legitimately skipped" in warning for warning in warnings)


def test_analysis_status_keeps_real_manifest_errors_fatal(tmp_path) -> None:
    module = _module()
    output = tmp_path / "analysis"
    output.mkdir(mode=0o700)
    for relative in module.TRAJECTORY_ANALYSIS_FILES:
        path = output / relative
        path.write_text("header\n", encoding="utf-8")
        path.chmod(0o600)
    plots = [
        {
            "plot": f"plot-{index}",
            "filename": f"plots/{index}.png",
            "data_filename": None,
            "status": "skipped",
            "reason": "valid reason" if index else "",
        }
        for index in range(8)
    ]
    summary_path = output / "analysis_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "plots_requested": True,
                "plots": plots,
                "plots_written": 0,
                "plots_skipped": 8,
                "output_files": list(module.TRAJECTORY_ANALYSIS_FILES),
                "trajectory_analysis": {"independent_trajectory_count": 4},
            }
        ),
        encoding="utf-8",
    )
    summary_path.chmod(0o600)

    failures, _warnings = module._analysis_status(
        summary_path, expected_trajectory_count=4
    )

    assert any("lacks an explicit scientific reason" in item for item in failures)
