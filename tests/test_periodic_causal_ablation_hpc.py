import importlib.util
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
MANIFEST = SITE / "periodic-causal-ablation-manifest.py"
RUNNER = SITE / "run_periodic_causal_ablation_lane.sh"
SBATCH = SITE / "periodic-causal-ablation-a100.sbatch"
SUBMIT = SITE / "submit_periodic_causal_ablation.sh"
TRAINER = ROOT / "opt" / "src" / "dp_trainer_aggzo.py"


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_has_the_39_prespecified_causal_lanes() -> None:
    module = _module(MANIFEST, "periodic_causal_ablation_manifest")
    lanes = module._lanes()
    assert len(lanes) == 39
    assert len({lane["relative_dir"] for lane in lanes}) == 39
    counts = Counter((lane["kind"], lane["period_length_T"]) for lane in lanes)
    expected = {
        ("dp_fixed", 1): 3,
        ("dp_fixed", 4): 3,
        ("dp_fixed", 8): 3,
        ("dp_signed_carry", 1): 3,
        ("dp_signed_c_only_reset", 4): 3,
        ("dp_signed_c_only_reset", 8): 3,
        ("dp_signed_eta_only_reset", 4): 3,
        ("dp_signed_eta_only_reset", 8): 3,
        ("dp_signed_joint_noreset", 4): 3,
        ("dp_signed_joint_noreset", 8): 3,
        ("non_dp_mezo", 1): 3,
        ("non_dp_mezo", 4): 3,
        ("non_dp_mezo", 8): 3,
    }
    assert counts == expected
    for lane in lanes:
        if lane["kind"].endswith("_reset"):
            assert lane["reset_each_period"] is True
        else:
            assert lane["reset_each_period"] is False


def test_runner_keeps_noisy_signed_control_and_non_dp_mezo_separate() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "DP_EPS=0; METHOD=baseline; SIGNED=false; CETA_ENABLED=false" in source
    assert "LIVE_SOURCE=signed_release_projected" in source
    assert 'ORACLE_CETA_LIVE_SOURCE="$LIVE_SOURCE"' in source
    assert 'ORACLE_CETA_MODE="$CETA_MODE"' in source
    assert 'ORACLE_CETA_RESET_EACH_PERIOD="$RESET_EACH_PERIOD"' in source
    assert "single_actual_noisy_signed" in source
    assert "privacy_accountant_updates_this_step" in source


def test_single_a100_allocation_runs_every_lane_without_nested_queueing() -> None:
    sbatch = SBATCH.read_text(encoding="utf-8")
    submit = SUBMIT.read_text(encoding="utf-8")
    assert "#SBATCH --gres=gpu:a100:1" in sbatch
    assert "#SBATCH --time=1-00:00:00" in sbatch
    assert '[[ $(wc -l <"$PLAN") -eq 39 ]]' in sbatch
    loop = sbatch.split("while IFS=$'\\t'", 1)[1].split('done <"$PLAN"', 1)[0]
    assert loop.count("srun ") == 1
    assert "--input=/dev/null" in loop
    assert "sbatch " not in loop
    assert "--gres gpu:a100:1" in submit
    assert "--time \"$TIME_LIMIT\"" in submit


def test_non_private_period_logging_does_not_require_a_dp_mechanism() -> None:
    source = TRAINER.read_text(encoding="utf-8")
    assert "if self.dp_mechanism is not None" in source
    assert "else self.args.dpzero_clip_threshold" in source
    assert "else c_before_step" in source
    assert "else c_after_step" in source
