import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "hpc"
    / "andyhpc"
    / "factorized-local-action-gate.py"
)
SPEC = importlib.util.spec_from_file_location("factorized_local_action_gate", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _row(*, passing: bool, family: str) -> dict:
    accuracy = 0.8 if passing else 0.4
    if family == "c_only":
        pairs = {"decrease/hold": 3, "hold/hold": 3, "expand/hold": 3}
        eta_support = {"decrease": 0, "hold": 9, "increase": 0}
    elif family == "eta_only":
        pairs = {"hold/decrease": 3, "hold/hold": 3, "hold/increase": 3}
        eta_support = {"decrease": 3, "hold": 3, "increase": 3}
    else:
        pairs = {"decrease/decrease": 3, "hold/hold": 3, "expand/increase": 3}
        eta_support = {"decrease": 3, "hold": 3, "increase": 3}
    return {
        "family": family,
        "valid_decision_rate": 1.0,
        "exact_pair_accuracy": accuracy,
        "c_axis": {"accuracy": accuracy, "balanced_accuracy": accuracy},
        "eta_axis": {"accuracy": accuracy, "balanced_accuracy": accuracy},
        "truth_context_support": pairs,
        "truth_distinct_state_support": pairs,
        "truth_C_context_support": {"decrease": 3, "hold": 3, "expand": 3},
        "truth_eta_context_support": eta_support,
        "truth_C_distinct_state_support": {
            "decrease": 3,
            "hold": 3,
            "expand": 3,
        },
        "truth_eta_distinct_state_support": eta_support,
        "majority_truth_context_baseline_accuracy": 1.0 / 3.0,
        "majority_truth_C_baseline_accuracy": 1.0 / 3.0,
        "majority_truth_eta_baseline_accuracy": max(eta_support.values()) / 9.0,
        "mean_oracle_local_loss_headroom_vs_hold": 0.01,
        "mean_regret_fraction_of_headroom": 0.2 if passing else 0.8,
        "mean_vs_hold_loss_delta": -0.01 if passing else 0.01,
        "probability_nonworse_than_hold": 0.8 if passing else 0.4,
        "probability_improves_over_hold_when_oracle_moves": (
            0.7 if passing else 0.3
        ),
    }


def _summary(*, eta_passing: bool, joint_passing: bool = True) -> dict:
    primary = {}
    for family in ("c_only", "eta_only", "joint"):
        for method in (
            "raw_exact",
            "noiseless_signed",
            "noisy_raw_debiased",
            "noisy_pava_plugin",
        ):
            primary[f"{method}:{family}"] = _row(
                passing=(
                    eta_passing
                    if family == "eta_only"
                    else joint_passing
                    if family == "joint"
                    else True
                ),
                family=family,
            )
    return {
        "input_state_count": 9,
        "factorized": {"primary_actual_noise_all_anchor_metrics": primary},
    }


def test_eta_failure_does_not_erase_valid_c_only_result():
    result = MODULE.evaluate(_summary(eta_passing=False))
    assert result["passed"] is True
    assert result["c_only_go"] is True
    assert result["eta_identified"] is False
    assert result["joint_ceta_go"] is True


def test_joint_uses_paired_axis_gate_not_structural_eta_only_gate():
    result = MODULE.evaluate(_summary(eta_passing=True))
    assert result["c_only_go"] is True
    assert result["eta_identified"] is True
    assert result["joint_ceta_go"] is True


def test_joint_fails_when_paired_eta_actions_are_wrong():
    result = MODULE.evaluate(_summary(eta_passing=True, joint_passing=False))
    assert result["c_only_go"] is True
    assert result["eta_identified"] is True
    assert result["joint_ceta_go"] is False


def test_missing_c_action_class_fails_closed():
    summary = _summary(eta_passing=True)
    for method in (
        "raw_exact",
        "noiseless_signed",
        "noisy_raw_debiased",
        "noisy_pava_plugin",
    ):
        summary["factorized"]["primary_actual_noise_all_anchor_metrics"][
            f"{method}:c_only"
        ]["truth_C_distinct_state_support"]["expand"] = 0
    result = MODULE.evaluate(summary)
    assert result["subgates"]["design_and_oracle_support"] is False
    assert result["c_only_go"] is False
