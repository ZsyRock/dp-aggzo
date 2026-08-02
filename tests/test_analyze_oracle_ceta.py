import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_oracle_ceta.py"


def _module():
    name = "analyze_oracle_ceta_for_tests"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _control(step: int, c: float, eta: float) -> dict:
    return {"step": step, "C": c, "eta": eta}


def _selection(
    c: float,
    eta: float,
    *,
    valid: bool = True,
    right_boundary: bool = False,
) -> dict:
    return {
        "scope": "visible",
        "valid": valid,
        "fallback_reason": None if valid else "synthetic_invalid_moment_estimate",
        "selected_C": c,
        "selected_eta": eta,
        "selected_at_right_boundary": right_boundary,
        "selected_C_at_lower_bound": False,
        "selected_C_at_upper_bound": False,
        "selected_eta_at_lower_bound": eta == 0.0,
        "selected_eta_at_upper_bound": False,
    }


def _curves(shadow_key: str, *, modern_metadata: bool) -> dict:
    if not modern_metadata:
        return {"synthetic": True}
    semantics = {
        "raw_common_visible": (
            "raw_realized_batch_sum_over_B0_population_plugin:"
            "Poisson_mean_square_debiased"
        ),
        "signed_noiseless_k_bin": (
            "signed_noiseless_K_bin_sum_over_B0_piecewise_survival"
        ),
        "signed_release_raw_affine": (
            "signed_joint_release_raw_affine_piecewise_survival:"
            "analytic_mean_square_debiased"
        ),
        "signed_release_projected": (
            "signed_joint_release_projected_cdf_piecewise_survival"
        ),
    }
    square_semantics = {
        "raw_common_visible": (
            "sum_over_B0_Ahat_squared_minus_current_Poisson_variance_unclamped"
        ),
        "signed_noiseless_k_bin": (
            "sum_over_B0_Ahat_squared_minus_current_Poisson_variance_unclamped"
        ),
        "signed_release_raw_affine": (
            "analytic_raw_affine_Ahat_squared_minus_current_Poisson_"
            "and_derived_Gaussian_variance_unclamped"
        ),
        "signed_release_projected": "naive_first_moment_squared",
    }
    return {
        "semantics": semantics[shadow_key],
        "first_moment_square_semantics": square_semantics[shadow_key],
    }


def _event(
    *,
    mode: str,
    source_step: int,
    max_steps: int,
    used_c: float,
    used_eta: float,
    target_c: float,
    target_eta: float,
    loss: float,
    noisy_scale: float = 1.0,
    noisy_valid: bool = True,
    right_boundary: bool = False,
    modern_metadata: bool = False,
) -> dict:
    target_step = source_step + 1
    used = _control(source_step, used_c, used_eta)
    target = _control(target_step, target_c, target_eta)
    common = _selection(
        target_c, target_eta, right_boundary=right_boundary
    )
    noisy = _selection(
        target_c * noisy_scale,
        target_eta / noisy_scale,
        valid=noisy_valid,
        right_boundary=right_boundary,
    )
    raw_oracle = {
        "schema_version": 1,
        "privacy_classification": (
            "NON_PRIVATE_RAW_SCALE_ORACLE_INVALIDATES_DP_CLAIM"
        ),
        "source_step": source_step,
        "target_step": target_step,
        "used_control": used,
        "target_control": target,
        "mode": mode,
        "unrestricted": _selection(target_c * 1.25, target_eta * 1.1),
        "visible": dict(common),
        "fallback": False,
        "fallback_reason": None,
        "empty_batch": False,
    }
    shadows = {
        "raw_common_visible": {
            "curves": _curves(
                "raw_common_visible", modern_metadata=modern_metadata
            ),
            "selection": common,
        },
        "signed_noiseless_k_bin": {
            "curves": _curves(
                "signed_noiseless_k_bin", modern_metadata=modern_metadata
            ),
            "selection": dict(common),
        },
        "signed_release_raw_affine": {
            "curves": _curves(
                "signed_release_raw_affine", modern_metadata=modern_metadata
            ),
            "selection": dict(common),
        },
        "signed_release_projected": {
            "curves": _curves(
                "signed_release_projected", modern_metadata=modern_metadata
            ),
            "selection": noisy,
        },
    }
    return {
        "event_type": "training_mechanism_release",
        "step": target_step,
        "max_steps": max_steps,
        "clip_threshold_used": used_c,
        "learning_rate": used_eta,
        "post_update_private_batch_loss": loss,
        "oracle_ceta_non_private": {
            "source_step": source_step,
            "target_step": target_step,
            "used_control": used,
            "target_control": target,
            "raw_oracle": raw_oracle,
            "shadows": shadows,
            "next_control_installed": {"C": target_c, "eta": target_eta},
            "raw_scales_saved": True,
            # Deliberately unique values: the analyzer must not copy these into
            # its JSON or CSV products.
            "raw_scales": [123456.125, -654321.25],
        },
    }


def _events(
    mode: str,
    losses: list[float],
    *,
    modern_metadata: bool = False,
) -> list[dict]:
    if mode == "fixed":
        controls = [(10.0, 2.0), (10.0, 2.0), (10.0, 2.0), (10.0, 2.0)]
    elif mode == "joint":
        controls = [(10.0, 2.0), (8.0, 3.0), (6.0, 4.0), (5.0, 5.0)]
    elif mode == "c_only":
        controls = [(10.0, 2.0), (8.0, 2.0), (7.0, 2.0), (6.0, 2.0)]
    elif mode == "eta_only":
        controls = [(10.0, 2.0), (10.0, 3.0), (10.0, 4.0), (10.0, 5.0)]
    else:
        raise AssertionError(mode)
    result = []
    for source_step, loss in enumerate(losses):
        used_c, used_eta = controls[source_step]
        target_c, target_eta = controls[source_step + 1]
        result.append(
            _event(
                mode=mode,
                source_step=source_step,
                max_steps=len(losses),
                used_c=used_c,
                used_eta=used_eta,
                target_c=target_c,
                target_eta=target_eta,
                loss=loss,
                noisy_scale=2.0 if source_step == 1 else 1.0,
                noisy_valid=source_step != 2,
                right_boundary=source_step == 1,
                modern_metadata=modern_metadata,
            )
        )
    return result


def _write_lane(
    root: Path, events: list[dict], *, filename: str = "privacy_events.jsonl"
) -> Path:
    model_output = root / "model_output"
    model_output.mkdir(parents=True)
    path = model_output / filename
    path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )
    return path


def test_analyzer_reports_loss_auc_signed_distance_and_fallbacks(
    tmp_path: Path,
) -> None:
    module = _module()
    fixed = tmp_path / "fixed"
    adaptive = tmp_path / "adaptive"
    _write_lane(fixed, _events("fixed", [5.0, 4.0, 3.0]))
    _write_lane(
        adaptive,
        _events("joint", [4.5, 3.5, 2.5]),
        filename="dp_privacy_events.jsonl",
    )

    summary, lanes = module.analyze_runs(fixed, adaptive)

    assert summary["lanes"]["fixed"]["loss"]["loss_auc_trapezoid"] == 8.0
    assert summary["lanes"]["adaptive"]["loss"]["loss_auc_trapezoid"] == 7.0
    comparison = summary["paired_loss_comparisons"]["adaptive_vs_fixed"]
    assert comparison["auc_difference_candidate_minus_reference"] == -1.0
    assert comparison["candidate_lower_loss_step_rate"] == 1.0

    noisy_summary = summary["lanes"]["adaptive"]["selection_diagnostics"][
        "signed_noisy"
    ]
    assert noisy_summary["fallback_count"] == 1
    assert noisy_summary["fallback_rate"] == pytest.approx(1.0 / 3.0)
    signed_comparison = summary["lanes"]["adaptive"][
        "signed_vs_raw_common_visible"
    ]["signed_noisy"]
    assert signed_comparison["both_valid_pair_count"] == 2
    assert signed_comparison["joint_selection_agreement_rate"] == 0.5
    assert signed_comparison["mean_absolute_log_C_ratio"] == pytest.approx(
        math.log(2.0) / 2.0
    )
    noiseless = summary["lanes"]["adaptive"][
        "signed_vs_raw_common_visible"
    ]["signed_noiseless"]
    assert noiseless["joint_selection_agreement_rate"] == 1.0
    assert noiseless["mean_joint_log_euclidean_distance"] == 0.0
    assert set(
        summary["lanes"]["adaptive"][
            "primary_signed_vs_raw_common_visible"
        ]
    ) == {"signed_noiseless", "signed_noisy_raw_affine"}
    assert (
        summary["lanes"]["adaptive"][
            "projected_pava_sensitivity_vs_raw_common_visible"
        ]["candidate"]
        == "signed_noisy"
    )
    assert not summary["method_roles"]["signed_noisy"]["primary_comparator"]
    assert (
        summary["method_roles"]["signed_noisy"]["analysis_role"]
        == "nonlinear_projection_sensitivity_analysis_only"
    )
    legacy_audit = summary["lanes"]["adaptive"]["estimator_contract_audit"]
    assert not legacy_audit[
        "all_shadows_current_contract_verified_every_nonempty_step"
    ]
    assert legacy_audit["by_shadow"]["raw_common_visible"]["status_counts"] == {
        "metadata_absent_legacy_compatible": 3
    }

    output = tmp_path / "analysis"
    summary_path = module.write_analysis(summary, lanes, output)
    assert summary_path == output / "analysis_summary.json"
    assert (output / "per_step.csv").is_file()
    assert "123456.125" not in summary_path.read_text(encoding="utf-8")
    assert "123456.125" not in (output / "per_step.csv").read_text(
        encoding="utf-8"
    )


def test_selection_distance_treats_zero_eta_as_a_discrete_choice() -> None:
    module = _module()

    def selection(c: float, eta: float):
        return module.Selection(
            selected_c=c,
            selected_eta=eta,
            valid=True,
            fallback_reason=None,
            selected_at_right_boundary=False,
            c_at_lower_bound=False,
            c_at_upper_bound=False,
            eta_at_lower_bound=eta == 0.0,
            eta_at_upper_bound=False,
        )

    records = [
        SimpleNamespace(
            selections={
                "candidate": selection(20.0, 0.0),
                "reference": selection(10.0, 0.0),
            }
        ),
        SimpleNamespace(
            selections={
                "candidate": selection(10.0, 0.0),
                # This is within the generic absolute tolerance of zero, but
                # eta=0 is a distinct no-update action and must disagree.
                "reference": selection(10.0, 1e-16),
            }
        ),
        SimpleNamespace(
            selections={
                "candidate": selection(10.0, 2e-6),
                "reference": selection(10.0, 2e-6),
            }
        ),
    ]

    comparison = module._selection_comparison(
        records, "candidate", "reference"
    )

    assert comparison["eta_both_zero_pair_count"] == 1
    assert comparison["eta_exactly_one_zero_pair_count"] == 1
    assert comparison["eta_positive_pair_count"] == 1
    assert comparison["eta_log_distance_defined_pair_count"] == 2
    assert comparison["joint_log_distance_defined_pair_rate"] == pytest.approx(
        2.0 / 3.0
    )
    assert comparison["eta_selection_agreement_rate"] == pytest.approx(2.0 / 3.0)
    assert comparison["eta_zero_pattern_agreement_rate"] == pytest.approx(
        2.0 / 3.0
    )
    assert comparison["joint_selection_agreement_rate"] == pytest.approx(1.0 / 3.0)
    assert comparison["mean_absolute_log_eta_ratio"] == 0.0
    assert comparison["mean_joint_log_euclidean_distance"] == pytest.approx(
        math.log(2.0) / 2.0
    )


def test_current_estimator_contract_metadata_is_verified(tmp_path: Path) -> None:
    module = _module()
    fixed = tmp_path / "fixed"
    adaptive = tmp_path / "adaptive"
    _write_lane(
        fixed,
        _events("fixed", [5.0, 4.0, 3.0], modern_metadata=True),
    )
    _write_lane(
        adaptive,
        _events("joint", [4.5, 3.5, 2.5], modern_metadata=True),
    )

    summary, _ = module.analyze_runs(fixed, adaptive)

    audit = summary["lanes"]["adaptive"]["estimator_contract_audit"]
    assert audit["all_shadows_current_contract_verified_every_nonempty_step"]
    for shadow_key in (
        "raw_common_visible",
        "signed_noiseless_k_bin",
        "signed_release_raw_affine",
        "signed_release_projected",
    ):
        assert audit["by_shadow"][shadow_key][
            "current_contract_verified_every_nonempty_step"
        ]
        assert audit["by_shadow"][shadow_key]["status_counts"] == {
            "verified_current_estimator_contract": 3
        }
    assert (
        "joint-Gaussian"
        in summary["method_roles"]["signed_noisy_raw_affine"][
            "current_variance_debiasing"
        ]
    )
    assert (
        summary["method_roles"]["signed_noisy"]["unbiased_claim"]
        .lower()
        .startswith("none:")
    )


def test_optional_component_ablation_lanes_are_audited(tmp_path: Path) -> None:
    module = _module()
    fixed = tmp_path / "fixed"
    adaptive = tmp_path / "adaptive"
    c_only = tmp_path / "c-only"
    eta_only = tmp_path / "eta-only"
    _write_lane(fixed, _events("fixed", [5.0, 4.0, 3.0]))
    _write_lane(adaptive, _events("joint", [4.5, 3.5, 2.5]))
    _write_lane(c_only, _events("c_only", [4.8, 3.8, 2.8]))
    _write_lane(eta_only, _events("eta_only", [4.7, 3.7, 2.7]))

    summary, _ = module.analyze_runs(
        fixed,
        adaptive,
        c_only_run=c_only,
        eta_only_run=eta_only,
    )

    assert set(summary["lanes"]) == {
        "fixed",
        "adaptive",
        "c_only",
        "eta_only",
    }
    assert "c_only_vs_fixed" in summary["paired_loss_comparisons"]
    assert "adaptive_vs_c_only" in summary["paired_loss_comparisons"]
    assert summary["lanes"]["c_only"]["controls"]["used_eta_min"] == 2.0
    assert summary["lanes"]["c_only"]["controls"]["used_eta_max"] == 2.0
    assert "eta_only_vs_fixed" in summary["paired_loss_comparisons"]
    assert "adaptive_vs_eta_only" in summary["paired_loss_comparisons"]
    assert summary["lanes"]["eta_only"]["controls"]["used_C_min"] == 10.0
    assert summary["lanes"]["eta_only"]["controls"]["used_C_max"] == 10.0


@pytest.mark.parametrize(
    ("mutation", "expected_fragment"),
    [
        (
            lambda event: event.pop("post_update_private_batch_loss"),
            "post_update_private_batch_loss",
        ),
        (
            lambda event: event["oracle_ceta_non_private"]["shadows"].pop(
                "signed_release_projected"
            ),
            "signed_release_projected",
        ),
        (
            lambda event: event["oracle_ceta_non_private"]["raw_oracle"].pop(
                "visible"
            ),
            "raw_oracle.visible",
        ),
    ],
)
def test_missing_required_schema_is_reported_with_line_and_field(
    tmp_path: Path, mutation, expected_fragment: str
) -> None:
    module = _module()
    events = _events("joint", [4.5, 3.5, 2.5])
    mutation(events[1])
    lane = tmp_path / "adaptive"
    path = _write_lane(lane, events)

    with pytest.raises(module.SchemaError) as exc_info:
        module.load_lane(lane, lane="adaptive", expected_mode="joint")

    message = str(exc_info.value)
    assert str(path) in message
    assert "line 2" in message
    assert expected_fragment in message
