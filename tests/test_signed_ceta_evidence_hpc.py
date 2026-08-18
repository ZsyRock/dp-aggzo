import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
SBATCH = SITE / "signed-ceta-evidence-a100.sbatch"
SUBMIT = SITE / "signed-ceta-evidence-submit.sh"
RUNNER = SITE / "signed-ceta-evidence-run-lane.sh"
MANIFEST = SITE / "signed-ceta-evidence-manifest.py"
GATE = SITE / "signed-ceta-evidence-gate.py"
DOCUMENT = SITE / "signed-ceta-evidence.md"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _module(path: Path, name: str):
    sys.path.insert(0, str(SITE))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_single_allocation_uses_one_a100_worker_without_nested_jobs() -> None:
    source = _text(SBATCH)
    for token in (
        "#SBATCH --partition=a100",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --gres=gpu:a100:1",
        "#SBATCH --cpus-per-task=6",
        "#SBATCH --mem=64000M",
        "#SBATCH --time=1-12:00:00",
        "#SBATCH --signal=B:USR1@7200",
        "#SBATCH --no-requeue",
        "run_lane_group gold 0",
        "run_lane_group live 4",
        "wave_start += LANE_CONCURRENCY",
        "srun --exact --exclusive",
        "wait_for_lane",
        'if kill -0 "$pid" 2>/dev/null',
    ):
        assert token in source
    active = "\n".join(
        line
        for line in source.splitlines()
        if not line.startswith("#SBATCH") and not line.lstrip().startswith("#")
    )
    assert "sbatch " not in active
    assert "--array" not in source
    assert "#SBATCH --exclusive" not in source


def test_stages_gate_raw_live_and_explicitly_block_online() -> None:
    source = _text(SBATCH)
    assert source.index("scripts/replay_oracle_ceta_policy.py") < source.index(
        "run_lane_group gold 0"
    )
    assert source.index("run_lane_group gold 0") < source.index(
        "run_lane_group live 4"
    )
    for token in (
        "frozen_oracle_gold",
        'if [[ "$(stage_status 1)" == passed ]]',
        "gates_A_B_C_passed",
        "blocked_by_preregistered_gate_and_not_implemented",
        "scripts/analyze_signed_oracle_feasibility.py",
        "scripts/analyze_oracle_ceta.py",
        "design.expansion_analysis.script",
        'analyze_signed_ceta_expansion "$GOLD/lanes" "$EXPANSION"',
        '--eta-only-run "$LIVE/lanes/eta_only"',
        "GPU stages were blocked and recorded",
        "offline_replay_complete",
        'reusing complete pending-stage replay',
        'len(rows) == len(payload["rows"])',
    ):
        assert token in source
    assert "SIGNED_SLACLIP_CONTROLLER_ENABLED=true" not in source


def test_batch_exports_immutable_source_provenance_to_every_lane() -> None:
    source = _text(SBATCH)
    assert "export DPAGGZO_SOURCE_COMMIT DPAGGZO_SOURCE_HASH" in source
    assert "DPAGGZO_SOURCE_COMMIT=$(manifest_get repository.commit)" in source
    assert (
        "DPAGGZO_SOURCE_HASH=$(manifest_get repository.checkout_tree_sha256)"
        in source
    )
    assert source.index("export DPAGGZO_SOURCE_COMMIT") < source.index(
        "run_lane_group gold 0"
    )


def test_wave_resume_distinguishes_complete_partial_and_unstarted_lanes() -> None:
    source = _text(SBATCH)
    for token in (
        '[[ "$DPAGGZO_RESUME" == 1 && -f "$root/LANE_COMPLETE" ]]',
        'lane_resume=$(lane_resume_mode "$root")',
        'DPAGGZO_RESUME="$lane_resume"',
        '! -name attempts',
        "ambiguous unstarted lane artifact",
        '[[ -e "$root/LANE_COMPLETE" || -e "$root/final_metrics.json" ||',
        '-e "$root/model_output" || -e "$root/signed_oracle_output"',
    ):
        assert token in source
    runner = _text(RUNNER)
    assert 'elif [[ ! -d "$MODEL_OUTPUT" ]]' in runner
    assert "resume requested but model output is absent" in runner
    group = source[source.index("run_lane_group()") : source.index(
        "offline_replay_complete()"
    )]
    assert group.count("stop_if_requested") >= 2


def test_lane_is_scalar_dpzo_oracle_with_resume_artifacts() -> None:
    source = _text(RUNNER)
    for token in (
        "N=1 METHOD=slaclip",
        "DP_EPS=2 DP_DELTA=1e-5",
        "DP_SAMPLE_RATE=0.064",
        "SIGNED_SLACLIP_ENABLED=true",
        "SIGNED_SLACLIP_CONTROLLER_ENABLED=false",
        "SIGNED_ORACLE_SIMULATE_NOISELESS_BINS=true",
        "SIGNED_ORACLE_SIMULATE_NOISY_RELEASE=true",
        "SIGNED_ORACLE_SAVE_RAW_SCALES=true",
        "SIGNED_ORACLE_CHECKPOINT_FRACTIONS=0",
        'ORACLE_CETA_MODE="$CETA_MODE"',
        "ORACLE_MSE_TRAINING_CONTROLLER=false",
        "--save_on_interrupt",
        "attempt_history.jsonl",
        "LANE_COMPLETE",
    ):
        assert token in source
    for mode in ("fixed", "joint", "c_only", "eta_only"):
        assert mode in source


def test_manifest_preregisters_factorial_design_and_no_online_claim(
    monkeypatch,
) -> None:
    module = _module(MANIFEST, "signed_ceta_evidence_manifest")
    for name in tuple(os.environ):
        if name.startswith("SIGNED_CETA_EVIDENCE_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("DPAGGZO_ACCOUNT", raising=False)
    monkeypatch.delenv("DPAGGZO_QOS", raising=False)
    design = module.resolved_design()
    execution = module.resolved_execution(Path("/tmp/signed-ceta-test"))
    assert execution["partition"] == "a100"
    assert execution["account"] == "ecs"
    assert execution["qos"] == "ecsgpu"
    assert execution["gpus"] == 1
    assert execution["lane_concurrency"] == 1
    assert execution["waves_per_four_lane_stage"] == 4
    assert execution["cpus"] == 6
    assert execution["memory"] == "64000M"
    assert execution["time_limit"] == "1-12:00:00"
    assert execution["job_exclusive"] is False
    assert design["initial_pairs"] == [
        {"C": 10.0, "eta": 2e-6},
        {"C": 10.0, "eta": 8e-6},
        {"C": 40.0, "eta": 2e-6},
        {"C": 40.0, "eta": 8e-6},
    ]
    assert design["num_directions"] == 1
    assert design["signed_slaclip_num_bins"] == 40
    assert design["surface_C_multipliers"] == [
        0.0625,
        0.125,
        0.25,
        0.5,
        0.8,
        1.0,
        1.25,
        1.5625,
        1.6,
        1.953125,
        2.0,
        2.5,
        3.2,
        4.0,
        5.0,
        8.0,
        16.0,
        32.0,
    ]
    assert design["surface_eta_multipliers"] == [
        0.0,
        0.125,
        0.25,
        0.5,
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
        32.0,
        64.0,
    ]
    assert design["gold_loss_noise_repeats"] == 12
    assert design["gold_confirmatory_noise_repeats"] == 24
    assert design["live_loss_noise_repeats"] == 4
    assert design["live_confirmatory_noise_repeats"] == 8
    assert design["expansion_analysis"] == {
        "script": "scripts/analyze_signed_ceta_expansion.py",
        "observation_window_multipliers": [1.0, 1.25, 1.5625, 2.0, 4.0],
        "noise_fractions": [0.0, 0.25, 0.5, 1.0],
        "action_factor": 1.25,
        "release_repeats": 512,
        "actual_noise_fraction_is_primary": True,
        "single_release_decision_is_primary": True,
    }
    assert design["surface_right_censoring_is_flagged"] is True
    assert design["surface_auto_expand_if_boundary"] is False
    assert design["live_log_ema_rate"] == 0.1
    assert design["live_steps"] == 40
    assert design["live_initial_C"] == 10.0
    assert design["live_initial_eta"] == 2e-6
    assert design["live_max_C_relative_change"] == 0.1
    assert design["live_max_eta_relative_change"] == 0.25
    assert design["live_warmup_steps"] == 5
    assert design["live_update_frequency"] == 5
    assert design["gate"]["minimum_state_metric_fraction"] == 0.75
    assert design["gate"]["minimum_noisy_metric_fraction"] == 0.8
    assert design["gate"]["maximum_noiseless_rho_relative_error"] == 0.1
    assert design["gate"]["minimum_noiseless_top1_overlap"] == 0.5
    assert design["gate"]["minimum_noisy_rho_spearman"] == 0.3
    assert design["gate"]["minimum_noisy_top1_overlap"] == 0.4
    assert design["gate"]["minimum_action_condition_rows"] == 8
    assert design["gate"]["minimum_action_states_per_class"] == 3
    assert design["gate"]["minimum_action_balanced_accuracy"] == 0.6
    assert design["gate"]["minimum_action_accuracy"] == 0.55
    assert design["gate"]["minimum_action_accuracy_margin_over_majority"] == 0.1
    assert design["gate"]["minimum_action_loss_headroom"] == 5e-4
    assert design["gate"]["maximum_action_regret_fraction"] == 0.5
    assert design["gate"]["minimum_live_signed_noiseless_valid_rate"] == 0.75
    assert (
        design["gate"][
            "minimum_live_signed_noiseless_eta_zero_pattern_agreement_rate"
        ]
        == 0.75
    )
    assert (
        design["gate"][
            "minimum_live_signed_noiseless_joint_distance_defined_rate"
        ]
        == 0.75
    )
    assert design["gate"]["minimum_live_signed_noisy_valid_rate"] == 0.6
    assert design["gate"]["minimum_live_signed_noisy_c_agreement_rate"] == 0.6
    assert (
        design["gate"][
            "minimum_live_signed_noisy_eta_zero_pattern_agreement_rate"
        ]
        == 0.6
    )
    assert (
        design["gate"][
            "minimum_live_signed_noisy_joint_distance_defined_rate"
        ]
        == 0.6
    )
    assert design["gate"]["maximum_live_final_loss_difference"] == 0.0
    assert design["gate"][
        "maximum_live_signed_noisy_median_joint_log_distance"
    ] == math.log(1.25)
    assert design["gate"][
        "maximum_live_signed_noisy_mean_joint_log_distance"
    ] == math.log(1.5)
    assert not any("top3" in key.lower() for key in design["gate"])
    assert design["online_signed_implemented"] is False
    assert design["privacy_claim_allowed"] is False
    offsets = design["log_C_candidate_offsets"]
    assert design["C_candidate_multipliers"] == [
        math.exp(value) for value in offsets
    ]


def test_execution_profile_and_resume_resources_follow_environment(
    monkeypatch,
) -> None:
    module = _module(MANIFEST, "signed_ceta_execution_manifest")
    values = {
        "SIGNED_CETA_EVIDENCE_PARTITION": "a100",
        "SIGNED_CETA_EVIDENCE_GRES_TYPE": "a100",
        "SIGNED_CETA_EVIDENCE_GPU_TYPE": "A100",
        "SIGNED_CETA_EVIDENCE_GPU_COUNT": "1",
        "SIGNED_CETA_EVIDENCE_CPUS_PER_TASK": "8",
        "SIGNED_CETA_EVIDENCE_MEMORY_PER_TASK_MIB": "96000",
        "SIGNED_CETA_EVIDENCE_TIME_LIMIT": "2-00:00:00",
        "SIGNED_CETA_EVIDENCE_SIGNAL_SECONDS": "7200",
        "DPAGGZO_ACCOUNT": "ecs",
        "DPAGGZO_QOS": "ecsgpu",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    execution = module.resolved_execution(Path("/tmp/resume-resource-test"))
    assert execution["gpus"] == 1
    assert execution["waves_per_four_lane_stage"] == 4
    assert execution["cpus"] == 8
    assert execution["memory"] == "96000M"
    resume = module._resume_environment(
        module.resolved_design(),
        module._seed_row(),
        execution,
        opt_model=Path("/model"),
        squad=Path("/dataset"),
        python_environment=Path("/environment"),
        replay_root=Path("/replay"),
    )
    for name, value in values.items():
        assert resume[name] == value


def test_gate_separates_replay_integrity_from_scientific_abc() -> None:
    module = _module(GATE, "signed_ceta_evidence_gate")
    replay = module.offline_replay_gate(
        {
            "lane_summaries": {
                "joint": {
                    "valid_event_count": 27,
                    "legacy_reproduces_logged_fraction": 1.0,
                }
            }
        }
    )
    assert replay["passed"] is True
    assert "no utility claim" in replay["interpretation"]

    rows = [
        {
            "metric_family": "correlation",
            "metric": "spearman_across_candidate_C",
            "method": "raw_exact",
            "comparison": "rho_fixed_vs_negative_eta_optimized_loss",
            "count": 12,
            "median": 0.5,
        },
        {
            "metric_family": "right_censoring",
            "metric": "loss_right_censoring_rate",
            "count": 12,
            "mean": 0.1,
        },
        {
            "metric_family": "selection_accuracy",
            "metric": "top_1_overlap",
            "method": "noiseless_signed_bins",
            "count": 12,
            "mean": 0.75,
        },
        {
            "metric_family": "moment_error",
            "metric": "rho_fixed.relative_error",
            "method": "noiseless_bins",
            "count": 120,
            "median": 0.01,
        },
        {
            "metric_family": "correlation",
            "metric": "spearman_across_candidate_C",
            "method": "noisy_analytically_debiased",
            "comparison": "noisy_rho_vs_exact_rho_fixed",
            "count": 6144,
            "median": 0.5,
        },
        {
            "metric_family": "selection_accuracy",
            "metric": "top_1_overlap",
            "method": "noisy_analytically_debiased",
            "count": 6144,
            "mean": 0.55,
        },
        {
            "metric_family": "method_regret",
            "metric": "one_step_loss_regret",
            "method": "baseline",
            "eta_policy": "baseline_eta",
            "count": 12,
            "median": 0.002,
        },
        {
            "metric_family": "method_regret",
            "metric": "one_step_loss_regret",
            "method": "raw_exact_rho_fixed",
            "eta_policy": "best_empirical_eta_on_grid",
            "count": 12,
            "median": 0.0002,
        },
        {
            "metric_family": "learning_rate_prediction",
            "metric": "validity_and_correlation",
            "method": "anchor_baseline_C",
            "invalid_rate": 0.2,
            "median_multiplicative_error": 1.5,
            "sign_invalid_rate": 0.1,
        },
    ]
    design = {
        "gold_signed_release_repeats": 512,
        "gate": {
            "minimum_report_count": 8,
            "minimum_state_metric_fraction": 0.75,
            "minimum_noisy_metric_fraction": 0.8,
            "minimum_raw_loss_spearman": 0.3,
            "minimum_empirical_headroom": 5e-4,
            "maximum_raw_regret_fraction_of_headroom": 0.5,
            "maximum_eta_anchor_invalid_rate": 0.5,
            "maximum_eta_anchor_multiplicative_error": 2.0,
            "maximum_eta_anchor_sign_invalid_rate": 0.2,
            "maximum_noiseless_rho_relative_error": 0.1,
            "minimum_noiseless_top1_overlap": 0.5,
            "minimum_noisy_rho_spearman": 0.3,
            "minimum_noisy_top1_overlap": 0.4,
            "maximum_loss_right_censoring_rate": 0.25,
            "maximum_live_auc_difference": 0.0,
            "minimum_live_lower_loss_rate": 0.5,
            "maximum_live_boundary_rate": 0.25,
            "maximum_live_flat_rate": 0.75,
        },
    }
    gold = module.frozen_gold_gate(
        {
            "input_report_count": 12,
            "scientific_metrics": {"aggregate_rows": rows},
        },
        design,
    )
    assert gold["passed"] is True
    assert gold["subgates"] == {
        "A_empirical_surface": True,
        "B_raw_moment_surrogate": True,
        "C_signed_information": True,
    }
    rows[0]["median"] = -0.5
    failed = module.frozen_gold_gate(
        {
            "input_report_count": 12,
            "scientific_metrics": {"aggregate_rows": rows},
        },
        design,
    )
    assert failed["passed"] is False
    assert failed["subgates"]["B_raw_moment_surrogate"] is False

    # With four common visible candidates, random top-3 overlap has expectation
    # 0.75.  It is deliberately not a gate: null noisy rank correlation and
    # chance-level top-1 must fail even if a misleading top-3 row looks large.
    rows[0]["median"] = 0.5
    noisy_rho = next(
        row
        for row in rows
        if row.get("comparison") == "noisy_rho_vs_exact_rho_fixed"
    )
    noisy_top1 = next(
        row
        for row in rows
        if row.get("method") == "noisy_analytically_debiased"
        and row.get("metric") == "top_1_overlap"
    )
    noisy_rho["median"] = 0.0
    noisy_top1["mean"] = 0.25
    rows.append(
        {
            "metric_family": "selection_accuracy",
            "metric": "top_3_overlap",
            "method": "noisy_analytically_debiased",
            "count": 6144,
            "mean": 0.76,
        }
    )
    null_rank = module.frozen_gold_gate(
        {
            "input_report_count": 12,
            "scientific_metrics": {"aggregate_rows": rows},
        },
        design,
    )
    assert null_rank["passed"] is False
    assert null_rank["subgates"]["C_signed_information"] is False
    assert all("top3" not in check["name"] for check in null_rank["checks"])

    noisy_rho["median"] = 0.5
    noisy_top1["mean"] = 0.55
    noisy_rho["count"] = 1
    insufficient = module.frozen_gold_gate(
        {
            "input_report_count": 12,
            "scientific_metrics": {"aggregate_rows": rows},
        },
        design,
    )
    coverage = next(
        check
        for check in insufficient["checks"]
        if check["name"] == "C.noisy_metric_coverage"
    )
    assert coverage["passed"] is False
    assert insufficient["subgates"]["C_signed_information"] is False


def test_local_action_gate_uses_state_support_and_not_dense_spearman() -> None:
    module = _module(GATE, "signed_ceta_local_action_gate")
    thresholds = {
        "minimum_action_condition_rows": 8,
        "minimum_action_valid_rate": 0.9,
        "minimum_action_states_per_class": 3,
        "minimum_action_balanced_accuracy": 0.6,
        "minimum_action_accuracy": 0.55,
        "minimum_action_accuracy_margin_over_majority": 0.1,
        "minimum_action_loss_headroom": 5e-4,
        "maximum_action_regret_fraction": 0.5,
        "maximum_action_vs_hold_delta": 0.0,
        "minimum_action_nonworse_rate": 0.6,
        "minimum_action_improve_when_move_rate": 0.55,
    }
    summary = {
        "primary_method": "noisy_pava_plugin",
        "primary_definition": "one actual-noise joint release",
        "primary_metrics": {
            "condition_row_count": 12,
            "valid_decision_rate": 0.97,
            "truth_state_support": {
                "decrease": 4,
                "hold": 4,
                "expand": 4,
            },
            "majority_truth_action_baseline_accuracy": 1 / 3,
            "action_accuracy": 0.7,
            "balanced_accuracy": 0.68,
            "mean_oracle_local_loss_headroom_vs_hold": 0.002,
            "mean_regret_fraction_of_headroom": 0.4,
            "mean_vs_hold_loss_delta": -0.0002,
            "probability_nonworse_than_hold": 0.72,
            "probability_improves_over_hold_when_oracle_moves": 0.61,
            # Dense ranking is deliberately poor and must remain diagnostic.
            "median_state_spearman_vs_raw_exact": 0.01,
        },
    }
    gate = module.signed_local_action_gate(summary, thresholds)
    assert gate["passed"] is True
    assert gate["observed"]["median_state_spearman_vs_raw_exact"] == 0.01
    assert not any("spearman" in check["name"].lower() for check in gate["checks"])

    summary["primary_metrics"]["truth_state_support"]["decrease"] = 0
    unsupported = module.signed_local_action_gate(summary, thresholds)
    assert unsupported["passed"] is False
    support_check = next(
        check
        for check in unsupported["checks"]
        if check["name"] == "C_action.three_state_support"
    )
    assert support_check["passed"] is False


def test_submitter_snapshots_and_restores_one_job() -> None:
    source = _text(SUBMIT)
    for token in (
        "git -C \"$DPAGGZO_REPO\" ls-files -co --exclude-standard -z",
        "source_snapshot",
        "--write-resume-env",
        "--verify-existing",
        'SIGNED_CETA_EVIDENCE_PARTITION:=a100',
        'SIGNED_CETA_EVIDENCE_GRES_TYPE:=a100',
        'SIGNED_CETA_EVIDENCE_GPU_TYPE:=A100',
        'SIGNED_CETA_EVIDENCE_GPU_COUNT:=1',
        'SIGNED_CETA_EVIDENCE_MEMORY_PER_TASK_MIB:=64000',
        'SIGNED_CETA_EVIDENCE_TIME_LIMIT:=1-12:00:00',
        '--partition "$SIGNED_CETA_EVIDENCE_PARTITION"',
        '"gpu:${SIGNED_CETA_EVIDENCE_GRES_TYPE}:${SIGNED_CETA_EVIDENCE_GPU_COUNT}"',
        '--time "$SIGNED_CETA_EVIDENCE_TIME_LIMIT"',
        '--account "$DPAGGZO_ACCOUNT" --qos "$DPAGGZO_QOS"',
        '"$SOURCE_SNAPSHOT/hpc/andyhpc/$SBATCH_NAME"',
    ):
        assert token in source
    assert "--array" not in source


def test_completion_status_does_not_conflate_frozen_and_live_gates() -> None:
    source = _text(MANIFEST)
    for field in (
        '"frozen_gate_passed"',
        '"live_gate_status"',
        '"live_gate_passed"',
        '"overall_scientific_gate_passed"',
    ):
        assert field in source
    assert '"scientific_gate_passed"' not in source
    for token in (
        '"pip", "freeze", "--all"',
        '"executable_sha256"',
        '"pip_freeze_sha256"',
        '"conda_history_sha256"',
        '"Python environment fingerprint changed"',
    ):
        assert token in source


def test_live_gate_reports_paired_loss_boundary_and_flat_rates(tmp_path) -> None:
    module = _module(GATE, "signed_ceta_evidence_live_gate")
    events = tmp_path / "privacy_events.jsonl"
    rows = []
    for step in range(4):
        rows.append(
            {
                "event_type": "training_mechanism_release",
                "oracle_ceta_non_private": {
                    "raw_oracle": {
                        "unrestricted": {
                            "valid": True,
                            "flat_objective": step == 0,
                            "selected_C_at_lower_bound": False,
                            "selected_C_at_upper_bound": step == 1,
                            "selected_eta_at_lower_bound": False,
                            "selected_eta_at_upper_bound": False,
                            "selected_at_right_boundary": False,
                        }
                    }
                },
            }
        )
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = {
        "paired_loss_comparisons": {
            "adaptive_vs_fixed": {
                "valid": True,
                "auc_difference_candidate_minus_reference": -0.1,
                "mean_step_loss_difference_candidate_minus_reference": -0.01,
                "final_loss_difference_candidate_minus_reference": -0.02,
                "candidate_lower_loss_step_rate": 0.75,
            },
            "adaptive_vs_c_only": {
                "valid": True,
                "auc_difference_candidate_minus_reference": -0.05,
                "mean_step_loss_difference_candidate_minus_reference": -0.005,
                "final_loss_difference_candidate_minus_reference": -0.01,
                "candidate_lower_loss_step_rate": 0.6,
            },
            "adaptive_vs_eta_only": {
                "valid": True,
                "auc_difference_candidate_minus_reference": -0.04,
                "mean_step_loss_difference_candidate_minus_reference": -0.004,
                "final_loss_difference_candidate_minus_reference": -0.008,
                "candidate_lower_loss_step_rate": 0.55,
            },
        },
        "lanes": {
            "adaptive": {
                "estimator_contract_audit": {
                    "all_shadows_current_contract_verified_every_nonempty_step": True
                },
                "primary_signed_vs_raw_common_visible": {
                    "signed_noiseless": {
                        "available_pair_count": 40,
                        "both_valid_pair_count": 36,
                        "eta_selection_agreement_rate": 0.1,
                        "eta_zero_pattern_agreement_rate": 0.9,
                        "joint_log_distance_defined_available_pair_rate": 0.9,
                        "median_joint_log_euclidean_distance": 0.01,
                    },
                    "signed_noisy_raw_affine": {
                        "available_pair_count": 40,
                        "both_valid_pair_count": 32,
                        "C_selection_agreement_rate": 0.75,
                        "eta_selection_agreement_rate": 0.0,
                        "eta_zero_pattern_agreement_rate": 0.7,
                        "joint_log_distance_defined_available_pair_rate": 0.65,
                        "median_joint_log_euclidean_distance": 0.1,
                        "mean_joint_log_euclidean_distance": 0.2,
                    },
                },
            }
        },
    }
    thresholds = {
        "maximum_live_auc_difference": 0.0,
        "minimum_live_lower_loss_rate": 0.5,
        "maximum_live_boundary_rate": 0.25,
        "maximum_live_flat_rate": 0.75,
        "minimum_live_signed_noiseless_valid_rate": 0.75,
        "minimum_live_signed_noiseless_eta_zero_pattern_agreement_rate": 0.75,
        "minimum_live_signed_noiseless_joint_distance_defined_rate": 0.75,
        "maximum_live_signed_noiseless_median_joint_log_distance": 0.05,
        "minimum_live_signed_noisy_valid_rate": 0.6,
        "minimum_live_signed_noisy_c_agreement_rate": 0.6,
        "minimum_live_signed_noisy_eta_zero_pattern_agreement_rate": 0.6,
        "minimum_live_signed_noisy_joint_distance_defined_rate": 0.6,
        "maximum_live_signed_noisy_median_joint_log_distance": math.log(1.25),
        "maximum_live_signed_noisy_mean_joint_log_distance": math.log(1.5),
        "maximum_live_final_loss_difference": 0.0,
    }
    gate = module.corrected_raw_live_gate(summary, events, thresholds)
    assert gate["passed"] is True
    assert gate["observed"]["boundary_rate"] == 0.25
    assert gate["observed"]["flat_rate"] == 0.25
    assert gate["observed"]["mean_loss_difference_joint_minus_fixed"] == -0.01
    assert gate["observed"]["signed_noisy_valid_pair_rate"] == 0.8
    assert gate["observed"]["signed_noisy_c_agreement_rate"] == 0.75
    assert (
        gate["observed"]["signed_noisy_eta_zero_pattern_agreement_rate"]
        == 0.7
    )
    assert gate["observed"]["signed_noisy_joint_distance_defined_rate"] == 0.65

    noisy = summary["lanes"]["adaptive"][
        "primary_signed_vs_raw_common_visible"
    ]["signed_noisy_raw_affine"]
    noisy["eta_zero_pattern_agreement_rate"] = 0.5
    zero_pattern_failed = module.corrected_raw_live_gate(
        summary, events, thresholds
    )
    assert not next(
        check
        for check in zero_pattern_failed["checks"]
        if check["name"]
        == "live.signed_noisy_eta_zero_pattern_agreement"
    )["passed"]
    noisy["eta_zero_pattern_agreement_rate"] = 0.7

    noisy["joint_log_distance_defined_available_pair_rate"] = 0.5
    coverage_failed = module.corrected_raw_live_gate(summary, events, thresholds)
    assert not next(
        check
        for check in coverage_failed["checks"]
        if check["name"] == "live.signed_noisy_joint_distance_coverage"
    )["passed"]
    noisy["joint_log_distance_defined_available_pair_rate"] = 0.65

    summary["paired_loss_comparisons"]["adaptive_vs_c_only"][
        "auc_difference_candidate_minus_reference"
    ] = 0.01
    component_failed = module.corrected_raw_live_gate(summary, events, thresholds)
    assert not next(
        check
        for check in component_failed["checks"]
        if check["name"] == "live.AUC_not_worse_than_c_only"
    )["passed"]
    summary["paired_loss_comparisons"]["adaptive_vs_c_only"][
        "auc_difference_candidate_minus_reference"
    ] = -0.05

    summary["paired_loss_comparisons"]["adaptive_vs_fixed"][
        "final_loss_difference_candidate_minus_reference"
    ] = 0.01
    final_loss_failed = module.corrected_raw_live_gate(summary, events, thresholds)
    assert not next(
        check
        for check in final_loss_failed["checks"]
        if check["name"] == "live.final_loss_not_worse"
    )["passed"]
    summary["paired_loss_comparisons"]["adaptive_vs_fixed"][
        "final_loss_difference_candidate_minus_reference"
    ] = -0.02

    summary["lanes"]["adaptive"]["primary_signed_vs_raw_common_visible"][
        "signed_noisy_raw_affine"
    ]["median_joint_log_euclidean_distance"] = 0.5
    failed = module.corrected_raw_live_gate(summary, events, thresholds)
    assert failed["passed"] is False
    assert not next(
        check
        for check in failed["checks"]
        if check["name"] == "live.signed_noisy_median_joint_distance"
    )["passed"]


def test_shell_syntax_and_documented_resume() -> None:
    for path in (SBATCH, SUBMIT, RUNNER):
        subprocess.run(["bash", "-n", str(path)], check=True)
    document = _text(DOCUMENT)
    for token in (
        "one non-exclusive node",
        "one 80 GB A100",
        "four waves",
        "2x2 factorial",
        "C0 in {10,40}",
        "C/C0 in {0.0625,...,32}",
        "eta/eta0 in {0,0.125,...,8,16,32,64}",
        "analyze_signed_ceta_expansion.py",
        "fixed, C-only, an eta-component ablation",
        "Release-only Signed online",
        "explicitly recorded as blocked",
        "reaps every live `srun`",
        "source commit and checkout-tree hash",
        "--resume",
    ):
        assert token in document
