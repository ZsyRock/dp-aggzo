import importlib.util
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
SBATCH = SITE / "oracle-ceta-a100.sbatch"
RUNNER = SITE / "run_opt_oracle_ceta_lane.sh"
SUBMIT = SITE / "submit_oracle_ceta_a100.sh"
MANIFEST = SITE / "write_oracle_ceta_manifest.py"
DOCUMENT = SITE / "ORACLE_CETA_A100.md"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _module():
    sys.path.insert(0, str(SITE))
    spec = importlib.util.spec_from_file_location(
        "oracle_ceta_manifest", MANIFEST
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a100_profile_is_one_legal_two_gpu_allocation() -> None:
    source = _text(SBATCH)
    for token in (
        "#SBATCH --partition=a100",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=2",
        "#SBATCH --gres=gpu:a100:2",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --mem=192G",
        "#SBATCH --time=2-12:00:00",
        "#SBATCH --signal=B:USR1@21600",
        "#SBATCH --no-requeue",
        "arms/fixed_dpzo",
        "arms/raw_loss_surrogate_lag_one_rolling",
        "scripts/analyze_oracle_ceta.py",
        "scripts/analyze_signed_oracle_feasibility.py",
        "analyze_signed_snapshots",
        'ATTEMPTS_ROOT=$OUTPUT_ROOT/attempts',
        'install -d -m 700 "$ATTEMPTS_ROOT"',
        'ATTEMPT_ROOT=$ATTEMPTS_ROOT/${SLURM_JOB_ID:?}',
    ):
        assert token in source
    active = "\n".join(
        line for line in source.splitlines() if not line.startswith("#SBATCH")
    )
    assert "sbatch " not in active
    assert "#SBATCH --exclusive" not in source
    assert source.count("srun --exact --exclusive") == 1
    assert source.index('install -d -m 700 "$ATTEMPTS_ROOT"') < source.index(
        'mkdir -m 700 "$ATTEMPT_ROOT"'
    )


def test_runner_uses_real_signed_release_and_actual_ceta_interface() -> None:
    source = _text(RUNNER)
    for token in (
        'STEPS="$PILOT_STEPS"',
        'DP_ACCOUNTING_HORIZON_STEPS="$ACCOUNTING_HORIZON"',
        "METHOD=slaclip",
        "SIGNED_SLACLIP_ENABLED=true",
        "SIGNED_SLACLIP_NUM_BINS=\"$NUM_BINS\"",
        "SIGNED_SLACLIP_CONTROLLER_ENABLED=false",
        "SIGNED_ORACLE_ENABLED=true",
        "SIGNED_ORACLE_STEPS=\"$SNAPSHOT_STEPS\"",
        "SIGNED_ORACLE_ETA_MULTIPLIERS=\"$SURFACE_ETA_MULTIPLIERS\"",
        "ORACLE_MSE_TRAINING_CONTROLLER=false",
        "ORACLE_CETA_ENABLED=true",
        'ORACLE_CETA_MODE="$CETA_MODE"',
        "ORACLE_CETA_SAVE_RAW_SCALES=true",
        'EVAL_STEPS="$EVAL_STEPS"',
        "SAVE_STEPS=${ORACLE_CETA_SAVE_STEPS:-10}",
        "SAVE_STEPS % EVAL_STEPS",
        "privacy_events.jsonl",
        "--save_on_interrupt",
    ):
        assert token in source
    for obsolete in (
        "--oracle_ceta_policy",
        "--oracle_ceta_pilot_steps",
        "--oracle_ceta_output_dir",
        "--oracle_ceta_gate_only",
    ):
        assert obsolete not in source


def test_manifest_preregisters_horizon_surfaces_and_paired_modes(
    monkeypatch,
) -> None:
    module = _module()
    for name in tuple(os.environ):
        if name.startswith("ORACLE_CETA_"):
            monkeypatch.delenv(name, raising=False)
    design = module.resolved_design()
    assert design["accounting_horizon_steps"] == 1000
    assert design["pilot_committed_steps"] == 30
    assert design["snapshot_state_steps"] == [0, 5, 10, 20, 29]
    assert design["eval_steps"] == 10
    assert design["save_steps"] == 10
    assert design["signed_slaclip_num_bins"] == 40
    assert design["surface_eta_multipliers"][0] == 0
    assert design["legacy_mse_controller_enabled"] is False
    seeds = module._seed_rows()
    assert seeds["fixed_dpzo"] == seeds[
        "raw_loss_surrogate_lag_one_rolling"
    ]


def test_manifest_rejects_incompatible_save_and_eval_steps(monkeypatch) -> None:
    module = _module()
    for name in tuple(os.environ):
        if name.startswith("ORACLE_CETA_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ORACLE_CETA_EVAL_STEPS", "10")
    monkeypatch.setenv("ORACLE_CETA_SAVE_STEPS", "5")
    try:
        module.resolved_design()
    except ValueError as exc:
        assert "integer multiple" in str(exc)
    else:
        raise AssertionError("incompatible save/eval cadence was accepted")


def test_submitter_snapshots_source_and_restores_manifest_environment() -> None:
    source = _text(SUBMIT)
    for token in (
        "--test-only",
        "--resume",
        "--partition a100",
        "--gres gpu:a100:2",
        "--cpus-per-task 8",
        "--mem 192G",
        "--time 2-12:00:00",
        "--signal B:USR1@21600",
        "--write-resume-env",
        "--record-submission",
        "git -C \"$DPAGGZO_REPO\" ls-files -co --exclude-standard -z",
        "chmod -R go-rwx,u-w \"$SOURCE_SNAPSHOT\"",
        "ORACLE_CETA_EVAL_STEPS=${ORACLE_CETA_EVAL_STEPS:-10}",
        "ORACLE_CETA_SAVE_STEPS=${ORACLE_CETA_SAVE_STEPS:-10}",
    ):
        assert token in source


def test_entrypoints_are_owner_executable_and_documented() -> None:
    for path in (SBATCH, RUNNER, SUBMIT, MANIFEST):
        assert path.is_file()
        assert os.access(path, os.X_OK)
    source = _text(DOCUMENT)
    for token in (
        "NON-PRIVATE",
        "C0=10",
        "eta0=2e-6",
        "1,000-step accounting horizon",
        "30 steps",
        "two A100 GPUs",
        "raw_loss_surrogate_lag_one_rolling",
        "K=40",
        "--resume",
        "privacy_events.jsonl",
        "signed_oracle_analysis",
    ):
        assert token in source
