import importlib.util
import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
SBATCH = SITE / "factorized-local-action-a100.sbatch"
SUBMIT = SITE / "submit_factorized_local_action.sh"
MANIFEST = SITE / "factorized-local-action-manifest.py"
RUNNER = SITE / "signed-ceta-evidence-run-lane.sh"
OPT_EXAMPLE = ROOT / "opt" / "examples" / "dpaggzo.sh"


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _exported_integer(text: str, name: str) -> int:
    match = re.search(rf"^export {re.escape(name)}=([0-9]+)$", text, re.MULTILINE)
    assert match is not None, f"missing integer export for {name}"
    return int(match.group(1))


def test_manifest_preregisters_nine_unique_physical_trajectories():
    module = _module(MANIFEST, "factorized_local_action_manifest")
    lanes = module._lanes()
    assert len(lanes) == 9
    assert all(lane["steps"] == 6 and lane["state_steps"] == [5] for lane in lanes)
    assert all(lane["training_C"] == 10.0 for lane in lanes)
    assert all(lane["training_eta"] == 2e-6 for lane in lanes)
    for seed_name in (
        "train_seed",
        "direction_seed",
        "sampler_seed",
        "dp_noise_seed",
        "oracle_seed",
    ):
        assert len({lane["seeds"][seed_name] for lane in lanes}) == 9


def test_manifest_uses_debiased_affine_primary_and_labels_pilot_scope():
    text = MANIFEST.read_text()
    assert '"loss_noise_repeats": 32' in text
    assert '"trainer_antithetic_noise": True' in text
    assert (
        '"trainer_signed_release_repeats": TRAINER_SIGNED_RELEASE_REPEATS'
        in text
    )
    assert '"primary_estimator": "noisy_raw_debiased"' in text
    assert '"projection_sensitivity_estimator": "noisy_pava_plugin"' in text
    assert '"pilot_scope"' in text
    assert '"automatic_checkpoint_fractions": []' in text
    assert '"reports_per_lane": 1' in text
    assert '"expected_report_count": 9' in text


def test_batch_uses_one_a100_and_no_nested_submission():
    text = SBATCH.read_text()
    assert "#SBATCH --gres=gpu:a100:1" in text
    assert "#SBATCH --ntasks=1" in text
    assert "#SBATCH --cpus-per-task=4" in text
    assert "#SBATCH --mem=32768M" in text
    assert "#SBATCH --time=16:00:00" in text
    assert "for ((INDEX=0; INDEX<LANE_COUNT; INDEX++))" in text
    assert "srun --exact --exclusive" in text
    assert 'run_lane "$INDEX" &' in text
    assert "wait_for_lane" in text
    executable_lines = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "sbatch " not in executable_lines.lower()
    assert "--array" not in text
    assert "--dependency" not in text


def test_batch_uses_compact_factorized_analysis_and_single_release_contract():
    text = SBATCH.read_text()
    assert "analyze_signed_ceta_expansion.py" in text
    assert "analyze_signed_oracle_feasibility.py" not in text
    assert "--release-repeats 256" in text
    assert "--noise-fractions 0,1" in text
    assert "--eta-action-factor 2" in text
    assert "ANALYSIS_COMPLETE.json" in text
    assert "aggregate_sha256" in text and "per_state_sha256" in text
    assert "input_aggregate_sha256" in text and "gate_valid" in text
    assert "SIGNED_CETA_EVIDENCE_GOLD_LOSS_REPEATS=32" in text
    assert "SIGNED_CETA_EVIDENCE_CHECKPOINT_FRACTIONS=" in text
    assert "SIGNED_CETA_EVIDENCE_SIMULATE_NOISY_RELEASE=false" in text
    assert "SIGNED_CETA_EVIDENCE_COMPUTE_QUADRATIC_FIT=false" in text
    assert "DPAGGZO_SOURCE_COMMIT" in text and "DPAGGZO_SOURCE_HASH" in text
    assert 'SNAPSHOT_ARGS+=("$REPORT")' in text
    assert '"${SNAPSHOT_ARGS[@]}" --output-dir' in text
    assert '--run-root "$FRESH/lanes"' not in text
    assert "ALL_SIGNED_REPORTS" in text
    assert 'find "$FRESH/lanes" -type f -name signed_oracle_report.json' not in text
    assert "-name '.state-step-*.tmp-*'" in text
    assert "! -name '.*'" in text
    runner = RUNNER.read_text()
    assert "SIGNED_CETA_EVIDENCE_CHECKPOINT_FRACTIONS" in runner
    assert (
        'SIGNED_ORACLE_CHECKPOINT_FRACTIONS="$SIGNED_ORACLE_CHECKPOINT_FRACTIONS"'
        in runner
    )
    assert "complete_count != expected_count" in runner
    assert "report_count != expected_count" in runner
    assert "signed_oracle_report.json" in runner
    assert "-name '.state-step-*.tmp-*'" in runner
    assert "! -name '.*'" in runner
    assert 'find "$SIGNED_OUTPUT/oracle_checkpoints" -type f' not in runner
    opt_example = OPT_EXAMPLE.read_text()
    assert (
        "${SIGNED_ORACLE_CHECKPOINT_FRACTIONS-0,0.25,0.5,0.75,0.9}"
        in opt_example
    )


def test_antithetic_repeat_contract_is_checked_before_the_first_lane():
    text = SBATCH.read_text()
    for name in (
        "SIGNED_CETA_EVIDENCE_GOLD_LOSS_REPEATS",
        "SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_REPEATS",
    ):
        value = _exported_integer(text, name)
        assert value > 0 and value % 2 == 0
    module = _module(MANIFEST, "factorized_local_action_repeat_contract")
    release_repeats = module.TRAINER_SIGNED_RELEASE_REPEATS
    assert release_repeats > 0 and release_repeats % 2 == 0
    assert "manifest_get design.trainer_signed_release_repeats" in text
    assert "validate_antithetic_repeat" in text
    assert "tests/test_factorized_local_action_hpc.py" in text
    assert "SIGNED_ORACLE_USE_ANTITHETIC_NOISE=true" in RUNNER.read_text()


def test_submit_preflight_checks_the_exact_hpc_profile_before_sbatch():
    text = SUBMIT.read_text()
    assert "run_profile_preflight" in text
    assert text.count('run_profile_preflight "') == 3
    assert "tests/test_factorized_local_action_hpc.py" in text
    assert "tests/test_signed_oracle_config_static.py" in text
    assert "tests/test_signed_oracle_trainer_integration.py" in text


def test_unstarted_failed_lane_can_be_retried_without_ambiguous_artifacts():
    text = SBATCH.read_text()
    assert "! -name attempts ! -name attempt_history.jsonl" in text


def test_lane_completion_rejects_reports_beyond_the_explicit_steps(tmp_path):
    def make_lane(name: str, state_steps: tuple[int, ...]) -> Path:
        root = tmp_path / name
        (root / "model_output").mkdir(parents=True)
        (root / "model_output" / "privacy_events.jsonl").write_text("{}\n")
        (root / "final_metrics.json").write_text("{}\n")
        checkpoints = root / "signed_oracle_output" / "oracle_checkpoints"
        for step in state_steps:
            state = checkpoints / f"state-step-{step:06d}-signed-test"
            (state / "analysis").mkdir(parents=True)
            (state / "COMPLETE").write_text("complete\n")
            (state / "analysis" / "signed_oracle_report.json").write_text("{}\n")
        return root

    def run(root: Path) -> subprocess.CompletedProcess[str]:
        environment = {
            **os.environ,
            "DPAGGZO_REPO": str(ROOT),
            "DPAGGZO_RESUME": "1",
            "DPAGGZO_SHARED_STOP_MARKER": str(tmp_path / "stop"),
            "SLURM_JOB_ID": "static-test",
        }
        return subprocess.run(
            [
                "bash",
                str(RUNNER),
                str(root),
                "gold",
                "fixed",
                "10",
                "2e-6",
                "6",
                "5",
                "1",
                "2",
                "3",
                "4",
                "5",
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )

    exact = make_lane("exact", (5,))
    # Atomic snapshot publication writes into a hidden sibling and renames it
    # only after COMPLETE.  A killed attempt may leave this owner-only
    # temporary tree, even with a fully written report, and resume must ignore
    # it as an unpublished statistical unit.
    hidden = (
        exact
        / "signed_oracle_output"
        / "oracle_checkpoints"
        / ".state-step-000005-signed-test.tmp-interrupted"
    )
    (hidden / "analysis").mkdir(parents=True)
    (hidden / "COMPLETE").write_text("complete\n")
    (hidden / "analysis" / "signed_oracle_report.json").write_text("{}\n")
    exact_result = run(exact)
    assert exact_result.returncode == 0, exact_result.stderr
    assert "ignoring 1 unpublished" in exact_result.stderr
    assert (exact / "LANE_COMPLETE").is_file()

    extra = make_lane("extra", (1, 5))
    extra_result = run(extra)
    assert extra_result.returncode != 0
    assert "expected exactly 1 complete Signed snapshots/reports" in extra_result.stderr


def test_submit_script_requests_exactly_one_non_array_job():
    text = SUBMIT.read_text()
    assert "GPU_COUNT=1" in text
    assert "--nodes 1 --ntasks 1" in text
    assert "--gres \"gpu:${GRES_TYPE}:${GPU_COUNT}\"" in text
    assert "--array" not in text
    assert "--dependency" not in text
    assert "--test-only" in text
    assert "--resume" in text


def test_manifest_records_nonpreemptible_a100_profile():
    text = MANIFEST.read_text()
    assert '"partition": "a100"' in text
    assert '"time_limit": "16:00:00"' in text
    assert '"preemptible": False' in text
    assert '"preempt_mode": "OFF"' in text
    assert "manifest_get execution.partition" in SBATCH.read_text()


def test_shell_and_python_entrypoints_parse():
    subprocess.run(["bash", "-n", str(SBATCH)], check=True)
    subprocess.run(["bash", "-n", str(SUBMIT)], check=True)
    subprocess.run(["bash", "-n", str(RUNNER)], check=True)
    compile(MANIFEST.read_text(), str(MANIFEST), "exec")
