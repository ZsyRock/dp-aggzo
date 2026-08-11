import importlib.util
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
MANIFEST = SITE / "factorized-oracle-online-manifest.py"
SBATCH = SITE / "factorized-oracle-online-a100.sbatch"
RUNNER = SITE / "run_factorized_oracle_online_lane.sh"
SUBMIT = SITE / "submit_factorized_oracle_online.sh"
ANALYZER = ROOT / "scripts" / "analyze_factorized_oracle_online.py"
ENTRYPOINT = ROOT / "opt" / "run_dpaggzo.py"
PROFILE_ENTRYPOINT = ROOT / "opt" / "examples" / "dpaggzo.sh"


def _module():
    spec = importlib.util.spec_from_file_location("factorized_online_manifest", MANIFEST)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_manifest_preregisters_factorial_discovery_and_held_out_confirmation():
    module = _module()
    anchors = module.discovery_anchors()
    discovery = module.discovery_pairs()
    confirmation = module.confirmation_pairs()
    assert {(row["C"], row["eta"]) for row in anchors} == {
        (10.0, 2e-6), (10.0, 8e-6), (40.0, 2e-6), (40.0, 8e-6)
    }
    assert len(discovery) == 8
    assert all(row["steps"] == 20 for row in discovery)
    assert len(confirmation) == 3
    assert all(row["steps"] == 60 for row in confirmation)
    discovery_seeds = {tuple(sorted(row["seeds"].items())) for row in discovery}
    confirmation_seeds = {tuple(sorted(row["seeds"].items())) for row in confirmation}
    assert len(discovery_seeds) == 2
    assert len(confirmation_seeds) == 3
    assert discovery_seeds.isdisjoint(confirmation_seeds)


def test_single_a100_batch_is_serial_conditional_and_fail_closed():
    text = SBATCH.read_text()
    for token in (
        "#SBATCH --gres=gpu:a100:1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=32768M",
        "#SBATCH --time=16:00:00",
        "#SBATCH --signal=B:USR1@3600",
        "run_and_wait_lane",
        "wait_for_lane",
        "--gpu-bind=single:1",
        "discovery-lanes.tsv",
        'wc -l <"$DISCOVERY_PLAN"',
        "confirmation-pairs.tsv",
        'wc -l <"$CONFIRMATION_PLAN"',
        "CONFIRMATION_LANE_COUNT == 6",
        "authorized_confirmation",
        "complete_gate_failed",
        "complete_with_confirmation",
    ):
        assert token in text
    active = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "sbatch " not in active.lower()
    assert "--array" not in text
    assert "--dependency" not in text
    assert text.count("srun --exact --exclusive") == 1


def test_fresh_batch_creates_attempt_parent_then_rejects_leaf_reuse():
    text = SBATCH.read_text()
    parent = 'install -d -m 700 "$ATTEMPTS_ROOT"'
    leaf = 'mkdir -m 700 -- "$ATTEMPT"'
    assert 'ATTEMPTS_ROOT=$OUTPUT_ROOT/attempts' in text
    assert 'ATTEMPT=$ATTEMPTS_ROOT/${SLURM_JOB_ID:?}' in text
    assert parent in text and leaf in text
    assert text.index(parent) < text.index(leaf)
    assert 'install -d -m 700 "$ATTEMPT"' not in text
    assert "refusing to reuse job attempt" in text


def test_runner_uses_factorized_live_policy_and_checkpoint_resume_contract():
    text = RUNNER.read_text()
    for token in (
        "ORACLE_CETA_SELECTION_POLICY=factorized_local",
        "ORACLE_CETA_FACTORIZED_C_FACTOR=1.25",
        "ORACLE_CETA_FACTORIZED_ETA_FACTOR=2",
        "ORACLE_CETA_FACTORIZED_DEADBAND=0.01",
        "SIGNED_SLACLIP_ENABLED=true",
        "SIGNED_SLACLIP_CONTROLLER_ENABLED=false",
        "SIGNED_ORACLE_ENABLED=false",
        "ORACLE_CETA_SAVE_RAW_SCALES=true",
        "LOAD_BEST_MODEL_AT_END=false",
        "--save_on_interrupt",
        'SAVE_STEPS=10',
        'SAVE_TOTAL_LIMIT=2',
        "lane_config.json",
            "DPAGGZO_ONLINE_PAIR_ID",
        "source_tree_sha256",
        'for key in ("f1","dev_f1","em","dev_em")',
        '[[ -s "$SIGNAL_RELAY_MARKER" ]]',
        'record.get("forward_count") != 1',
        'record.get("source") != "atomic_shared_stop_marker"',
    ):
        assert token in text


def test_analysis_uses_double_nested_factorized_actions_not_legacy_primary():
    text = ANALYZER.read_text()
    assert 'outer = shadows[estimator]["factorized_decision"]' in text
    assert 'decision = outer["factorized_decision"]' in text
    assert 'choice = decision["families"][family]' in text
    assert "primary_one_noisy_release" in text
    assert "projected_PAVA_sensitivity_only" in text
    assert "curve-optimum selections are excluded" in text
    assert "privacy_accountant_updates_this_step" in text
    assert "C0_main_effect_C40_minus_C10" in text
    assert "eta0_main_effect_8e-6_minus_2e-6" in text
    assert "C0_by_eta0_difference_in_differences" in text
    assert "raw_oracle_efficacy_gate_passed" in text
    assert "signed_noisy_sufficiency_gate" in text
    assert "overall_signed_feasibility_pass" in text
    assert "actual_signed_online_controller_was_run" in text


def test_manifest_separates_raw_efficacy_and_noisy_signed_gates():
    text = MANIFEST.read_text()
    assert '"discovery_gate"' in text
    assert '"discovery_signed_screen"' in text
    assert '"confirmation_gate"' in text
    assert '"confirmation_signed_gate"' in text
    assert '"minimum_both_valid_coverage": 0.8' in text
    assert '"minimum_exact_action_pair_agreement": 0.6' in text
    assert '"expected_seed_count": 3' in text
    assert '"minimum_seed_pass_rate": 2.0 / 3.0' in text


def test_profile_evaluates_terminal_model_without_changing_baseline_default():
    entrypoint = PROFILE_ENTRYPOINT.read_text()
    runner = RUNNER.read_text()
    manifest = MANIFEST.read_text()
    assert "LOAD_BEST_MODEL_AT_END=${LOAD_BEST_MODEL_AT_END:-true}" in entrypoint
    assert "BEST_MODEL_ARGS=(--load_best_model_at_end)" in entrypoint
    assert '"${BEST_MODEL_ARGS[@]}"' in entrypoint
    assert entrypoint.count("--load_best_model_at_end") == 1
    assert "LOAD_BEST_MODEL_AT_END=false" in runner
    assert '"load_best_model_at_end":False' in runner
    assert '"load_best_model_at_end": False' in manifest
    assert '"terminal_model_metric_semantics"' in manifest


def test_submitter_snapshots_one_non_array_48h_allocation():
    text = SUBMIT.read_text()
    for token in (
        "GPU_COUNT=1",
        "TIME_LIMIT=16:00:00",
        "SIGNAL_SECONDS=3600",
        "--nodes 1 --ntasks 1",
        '--gres "gpu:${GRES_TYPE}:${GPU_COUNT}"',
        "--test-only",
        "--resume",
        "runtime_estimate=8-14h",
        "maximum_sequential_lanes",
    ):
        assert token in text
    assert "--array" not in text
    assert "--dependency" not in text


def test_squad_evaluation_em_reuses_existing_predictions():
    text = ENTRYPOINT.read_text()
    assert 'if self.args.task_name == "SQuAD" and metric_name == "f1"' in text
    assert 'metrics["em"] = calculate_metric(predictions, "em")' in text


def test_new_shell_and_python_entrypoints_parse():
    for path in (SBATCH, RUNNER, SUBMIT):
        subprocess.run(["bash", "-n", str(path)], check=True)
    for path in (MANIFEST, ANALYZER):
        compile(path.read_text(), str(path), "exec")
