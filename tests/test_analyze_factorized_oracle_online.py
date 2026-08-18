import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "scripts" / "analyze_factorized_oracle_online.py"


def _module():
    spec = importlib.util.spec_from_file_location("factorized_online_analysis", ANALYZER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _control(step, c_value, eta):
    return {"step": step, "C": c_value, "eta": eta}


def _choice(family, *, c_action="hold", eta_action="hold", valid=True):
    return {
        "family": family,
        "valid": valid,
        "reason": "ok" if valid else "invalid",
        "c_action": c_action,
        "eta_action": eta_action,
        "target_C": 10.0,
        "target_eta": 2e-6,
    }


def _shadow(family, *, c_action="hold", eta_action="hold"):
    families = {
        name: _choice(name, c_action=c_action, eta_action=eta_action)
        for name in ("c_only", "eta_only", "joint")
    }
    return {
        "factorized_decision": {
            "objective_scope": "conditional_fixed_realized_minibatch",
            "factorized_decision": {"valid": True, "families": families},
        }
    }


def _event(step, max_steps, mode, used, target, loss, *, noisy_action="hold"):
    family = "joint" if mode == "fixed" else mode
    shadows = {
        "raw_common_visible": _shadow(family),
        "signed_noiseless_k_bin": _shadow(family),
        "signed_release_raw_affine": _shadow(family, c_action=noisy_action),
        "signed_release_projected": _shadow(family),
    }
    return {
        "event_type": "training_mechanism_release",
        "step": step,
        "max_steps": max_steps,
        "clip_threshold_used": used["C"],
        "learning_rate": used["eta"],
        "accountant_steps": step,
        "privacy_accountant_updates_this_step": 1,
        "oracle_ceta_mode": mode,
        "oracle_ceta_selection_policy": "factorized_local",
        "post_update_private_batch_loss": loss,
        "oracle_ceta_non_private": {
            "selection_policy": "factorized_local",
            "source_step": step - 1,
            "target_step": step,
            "used_control": used,
            "target_control": target,
            "raw_oracle": {
                "privacy_classification": (
                    "NON_PRIVATE_RAW_SCALE_FACTORIZED_ORACLE_INVALIDATES_DP_CLAIM"
                ),
                "selected_family": family,
                "used_control": used,
                "target_control": target,
                "fallback": False,
                "fallback_reason": None,
                "empty_batch": False,
            },
            "shadows": shadows,
        },
    }


def _lane(root, mode, losses, *, c_path=None, eta_path=None, noisy_action="hold"):
    root.mkdir(parents=True)
    output = root / "model_output"
    output.mkdir()
    count = len(losses)
    c_path = c_path or [10.0] * (count + 1)
    eta_path = eta_path or [2e-6] * (count + 1)
    (root / "lane_config.json").write_text(json.dumps({
        "schema_version": 1, "pair_id": "synthetic-pair", "mode": mode,
        "initial_C": c_path[0], "initial_eta": eta_path[0], "steps": count,
        "load_best_model_at_end": False,
        "seeds": {"train_seed": 1, "direction_seed": 2, "sampler_seed": 3,
                  "dp_noise_seed": 4, "oracle_seed": 5},
        "source_commit": "abc", "source_tree_sha256": "def",
    }))
    with (output / "privacy_events.jsonl").open("w") as stream:
        for index, loss in enumerate(losses):
            stream.write(
                json.dumps(
                    _event(
                        index + 1,
                        count,
                        mode,
                        _control(index, c_path[index], eta_path[index]),
                        _control(index + 1, c_path[index + 1], eta_path[index + 1]),
                        loss,
                        noisy_action=noisy_action,
                    )
                )
                + "\n"
            )
    (root / "final_metrics.json").write_text(
        json.dumps({"f1": 0.3, "dev_f1": 0.2, "em": 0.1, "dev_em": 0.05})
    )


def test_pair_parser_enforces_factorized_schema_and_reports_action_fidelity(tmp_path):
    module = _module()
    fixed = tmp_path / "fixed"
    adaptive = tmp_path / "c_only"
    _lane(fixed, "fixed", [2.0, 1.9])
    _lane(
        adaptive,
        "c_only",
        [2.0, 1.8],
        c_path=[10.0, 8.0, 8.0],
        noisy_action="decrease",
    )
    result = module._pair_result(
        fixed_run=fixed,
        adaptive_run=adaptive,
        adaptive_mode="c_only",
        anchor_name="c10_eta2e-6",
        seed_index=0,
        c0=10.0,
        eta0=2e-6,
    )
    assert result["loss"]["normalized_improvement"] > 0
    fidelity = result["signed_factorized_action_fidelity"]
    assert fidelity["primary_finite_K"]["exact_action_pair_agreement_rate"] == 1.0
    assert fidelity["primary_one_noisy_release"]["c_action_agreement_rate"] == 0.0
    assert "legacy curve-optimum" in fidelity["semantics"]
    aggregate = module._aggregate_signed_fidelity([result])
    assert aggregate["primary_finite_K"][
        "exact_action_pair_agreement_rate_pooled"
    ] == 1.0
    assert aggregate["primary_one_noisy_release"][
        "c_action_agreement_rate_pooled"
    ] == 0.0
    assert aggregate["primary_one_noisy_release"][
        "both_valid_coverage_pooled"
    ] == 1.0
    gate = module._signed_noisy_sufficiency_gate(
        aggregate,
        {"minimum_both_valid_coverage": 0.8,
         "minimum_exact_action_pair_agreement": 0.6,
         "minimum_validity_agreement": 0.8,
         "expected_seed_count": 1,
         "minimum_seed_pass_rate": 1.0},
        role="test",
    )
    assert gate["passed"] is False
    assert "one_noisy_release_exact_action_agreement_below_threshold" in gate[
        "failure_reasons"
    ]


def test_signed_gate_requires_seed_replication_in_addition_to_pooled_metrics():
    module = _module()
    per_seed = [
        {"seed_index": 0, "both_valid_coverage": 0.9,
         "exact_action_pair_agreement_rate": 0.7,
         "validity_agreement_rate": 0.9},
        {"seed_index": 1, "both_valid_coverage": 0.9,
         "exact_action_pair_agreement_rate": 0.5,
         "validity_agreement_rate": 0.9},
        {"seed_index": 2, "both_valid_coverage": 0.9,
         "exact_action_pair_agreement_rate": 0.5,
         "validity_agreement_rate": 0.9},
    ]
    fidelity = {"primary_one_noisy_release": {
        "both_valid_coverage_pooled": 0.9,
        "exact_action_pair_agreement_rate_pooled": 0.7,
        "validity_agreement_rate_pooled": 0.9,
        "per_seed": per_seed,
    }}
    gate = module._signed_noisy_sufficiency_gate(
        fidelity,
        {"minimum_both_valid_coverage": 0.8,
         "minimum_exact_action_pair_agreement": 0.6,
         "minimum_validity_agreement": 0.8,
         "expected_seed_count": 3,
         "minimum_seed_pass_rate": 2.0 / 3.0},
        role="test",
    )
    assert gate["pooled_gate_passed"] is True
    assert gate["seed_gate_passed"] is False
    assert gate["passed"] is False
    assert gate["observed_seed_pass_count"] == 1
    assert "one_noisy_release_seed_pass_rate_below_threshold" in gate[
        "failure_reasons"
    ]


def test_parser_fails_closed_on_second_accountant_update(tmp_path):
    module = _module()
    lane = tmp_path / "lane"
    _lane(lane, "fixed", [2.0, 1.9])
    path = lane / "model_output/privacy_events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]["privacy_accountant_updates_this_step"] = 2
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(module.AnalysisError, match="exactly one accountant"):
        module._load_online_lane(lane, expected_mode="fixed")


def test_parser_fails_closed_when_fixed_or_c_only_contract_changes(tmp_path):
    module = _module()
    fixed = tmp_path / "fixed"
    _lane(fixed, "fixed", [2.0, 1.9], c_path=[10.0, 9.0, 9.0])
    with pytest.raises(module.AnalysisError, match="fixed lane changed"):
        module._load_online_lane(fixed, expected_mode="fixed")

    c_only = tmp_path / "c_only"
    _lane(c_only, "c_only", [2.0, 1.9], eta_path=[2e-6, 3e-6, 3e-6])
    with pytest.raises(module.AnalysisError, match="C-only lane changed eta"):
        module._load_online_lane(c_only, expected_mode="c_only")


def test_discovery_gate_and_factorial_effects_are_deterministic():
    module = _module()
    cells = []
    values = {
        "c_only": {(10.0, 2e-6): 0.01, (10.0, 8e-6): -0.01,
                   (40.0, 2e-6): 0.03, (40.0, 8e-6): 0.05},
        "joint": {(10.0, 2e-6): 0.02, (10.0, 8e-6): 0.00,
                  (40.0, 2e-6): -0.02, (40.0, 8e-6): 0.04},
    }
    for mode, scores in values.items():
        for (c0, eta0), score in scores.items():
            cells.append({
                "anchor": f"C{c0}-eta{eta0}", "adaptive_mode": mode,
                "initial_C": c0, "initial_eta": eta0,
                "mean_normalized_loss_auc_improvement": score,
                "loss_auc_win_rate": 1.0,
            })
    gate = module.choose_discovery_cell(
        cells, minimum_normalized_improvement=0.001, minimum_win_rate=1.0
    )
    assert gate["authorized_confirmation"] is True
    assert gate["selected_adaptive_mode"] == "c_only"
    effects = module._factorial_sensitivity(cells)
    assert effects["by_policy"]["c_only"]["anchor_sign_reversal"] is True
    assert effects["by_policy"]["joint"]["anchor_sign_reversal"] is True
    assert "n=2" in effects["interpretation"]


def test_end_to_end_synthetic_discovery_builds_eight_cells(tmp_path):
    module = _module()
    anchors = [
        {"name": "c10_eta2e-6", "C": 10.0, "eta": 2e-6},
        {"name": "c10_eta8e-6", "C": 10.0, "eta": 8e-6},
        {"name": "c40_eta2e-6", "C": 40.0, "eta": 2e-6},
        {"name": "c40_eta8e-6", "C": 40.0, "eta": 8e-6},
    ]
    pairs = []
    for anchor_index, anchor in enumerate(anchors):
        for seed in range(2):
            relative = f"discovery/{anchor['name']}/seed-{seed:02d}"
            pairs.append({
                "anchor": anchor["name"], "initial_C": anchor["C"],
                "initial_eta": anchor["eta"], "seed_index": seed,
                "relative_dir": relative,
            })
            common = {
                "c_path": [anchor["C"]] * 3,
                "eta_path": [anchor["eta"]] * 3,
            }
            _lane(tmp_path / relative / "fixed", "fixed", [2.0, 2.0], **common)
            # Make the final anchor the unique best cell while keeping every
            # adaptive cell evaluable.
            endpoint = 1.7 if anchor_index == 3 else 1.9
            _lane(
                tmp_path / relative / "c_only", "c_only", [2.0, endpoint], **common
            )
            _lane(
                tmp_path / relative / "joint", "joint", [2.0, endpoint + 0.05], **common
            )
    manifest = {
        "design": {
            "discovery_pairs": pairs,
            "discovery_anchors": anchors,
            "discovery_adaptive_modes": ["c_only", "joint"],
            "discovery_gate": {
                "minimum_mean_normalized_loss_auc_improvement": 0.001,
                "minimum_paired_loss_auc_win_rate": 1.0,
            },
            "discovery_signed_screen": {
                "minimum_both_valid_coverage": 0.7,
                "minimum_exact_action_pair_agreement": 0.55,
                "minimum_validity_agreement": 0.7,
                "expected_seed_count": 2,
                "minimum_seed_pass_rate": 1.0,
            },
        }
    }
    summary = module._discovery_summary(manifest, tmp_path)
    assert summary["pair_result_count"] == 16
    assert summary["cell_count"] == 8
    assert summary["gate"]["authorized_confirmation"] is True
    assert summary["gate"]["selected_anchor"] == "c40_eta8e-6"
    assert summary["gate"]["selected_adaptive_mode"] == "c_only"
    assert summary["gate"]["raw_oracle_efficacy_gate"]["passed"] is True
    assert summary["gate"]["overall_signed_feasibility_pass"] is False
    assert "signed_noisy_sufficiency_descriptive_screen" in summary["gate"]
