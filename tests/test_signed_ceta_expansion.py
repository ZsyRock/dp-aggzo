import copy
import json
import math

import pytest
import torch

from dp_aggzo.signed_ceta_expansion import (
    SignedCetaExpansionConfig,
    SignedCetaExpansionController,
    decide_local_c_action,
    project_eta_c_log_trust_region,
)


def _expand_decision(current_c=10.0, **kwargs):
    return decide_local_c_action(
        [0.5 * current_c, current_c],
        [2.0, 1.0],
        current_c=current_c,
        **kwargs,
    )


def _decrease_decision(current_c=10.0, **kwargs):
    return decide_local_c_action(
        [0.5 * current_c, current_c],
        [1.0, 2.0],
        current_c=current_c,
        **kwargs,
    )


@pytest.mark.parametrize(
    "objective_mode,objective",
    [("min", [2.0, 1.0]), ("max", [1.0, 2.0])],
)
def test_right_boundary_optimum_requests_explicit_exploratory_expansion(
    objective_mode, objective
):
    decision = decide_local_c_action(
        torch.tensor([2.5, 5.0], dtype=torch.float32),
        objective,
        current_c=5.0,
        objective_mode=objective_mode,
    )

    assert decision.action == "expand"
    assert decision.valid
    assert decision.selected_at_right_boundary
    assert decision.signed_evidence > 0.0
    assert decision.expand_is_exploration_heuristic
    assert "right_boundary" in decision.reason
    logged = decision.as_log_dict()
    assert logged["expand_is_exploration_heuristic"] is True
    assert logged["identification_scope"] == "current release identifies only C<=C_t"
    json.dumps(logged, allow_nan=False)


def test_deadband_and_flat_objective_hold_without_spurious_expansion():
    within_band = decide_local_c_action(
        [5.0, 10.0], [1.005, 1.0], current_c=10.0, deadband=0.01
    )
    exactly_flat = decide_local_c_action(
        [5.0, 10.0], [1.0, 1.0], current_c=10.0
    )

    assert within_band.action == "hold"
    assert within_band.reason == "right_boundary_gain_within_deadband"
    assert not within_band.expand_is_exploration_heuristic
    assert exactly_flat.action == "hold"
    assert exactly_flat.flat_objective
    assert exactly_flat.reason == "flat_objective"


def test_visible_lower_optimum_decreases_only_outside_deadband():
    decrease = _decrease_decision()
    within_band = decide_local_c_action(
        [5.0, 10.0], [1.0, 1.005], current_c=10.0, deadband=0.01
    )

    assert decrease.action == "decrease"
    assert decrease.best_c == pytest.approx(5.0)
    assert decrease.signed_evidence < 0.0
    assert not decrease.expand_is_exploration_heuristic
    assert within_band.action == "hold"
    assert within_band.reason == "visible_improvement_within_deadband"


def test_nonfinite_and_masked_objectives_fail_closed_to_hold():
    invalid_current = decide_local_c_action(
        [5.0, 10.0], [1.0, float("nan")], current_c=10.0
    )
    only_current = decide_local_c_action(
        [5.0, 10.0], [1.0, 2.0], current_c=10.0, valid_mask=[False, True]
    )

    assert invalid_current.action == "hold"
    assert not invalid_current.valid
    assert invalid_current.reason == "invalid_current_objective"
    assert only_current.action == "hold"
    assert not only_current.valid
    assert only_current.reason == "fewer_than_two_valid_candidates"
    json.dumps(invalid_current.as_log_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "candidate_c,objective,error",
    [
        ([5.0, 4.0], [1.0, 2.0], "strictly increasing"),
        ([5.0, 9.0], [1.0, 2.0], "contain current_c"),
        ([5.0, 10.0, 20.0], [1.0, 2.0, 3.0], "right boundary"),
        ([0.0, 10.0], [1.0, 2.0], "positive"),
    ],
)
def test_local_action_rejects_invalid_identification_grid(
    candidate_c, objective, error
):
    with pytest.raises(ValueError, match=error):
        decide_local_c_action(candidate_c, objective, current_c=10.0)


def test_default_controller_requires_three_consecutive_ema_supported_expansions():
    controller = SignedCetaExpansionController(SignedCetaExpansionConfig())
    outputs = [controller.step(10.0, _expand_decision()) for _ in range(3)]

    assert [item.update_applied for item in outputs] == [False, False, True]
    assert [item.consecutive_hits_for_step for item in outputs] == [1, 2, 3]
    assert outputs[0].threshold_next == pytest.approx(10.0)
    assert outputs[1].threshold_next == pytest.approx(10.0)
    assert outputs[2].threshold_next == pytest.approx(12.5)
    assert outputs[2].applied_action == "expand"
    assert outputs[2].expand_is_exploration_heuristic
    assert outputs[2].evidence_ema_after is None
    assert outputs[2].consecutive_hits_after == 0
    assert "no identification above C_t" in outputs[2].as_log_dict()[
        "expansion_claim"
    ]


def test_log_space_decrease_is_multiplicatively_symmetric():
    config = SignedCetaExpansionConfig(
        ema_rate=1.0, consecutive_patience=1, multiplicative_factor=1.25
    )
    controller = SignedCetaExpansionController(config)

    output = controller.step(10.0, _decrease_decision())

    assert output.update_applied
    assert output.applied_action == "decrease"
    assert output.threshold_next == pytest.approx(8.0)
    assert math.log(10.0 / output.threshold_next) == pytest.approx(math.log(1.25))


def test_invalid_and_flat_decisions_reset_patience_and_hold_safely():
    config = SignedCetaExpansionConfig(ema_rate=1.0, consecutive_patience=2)
    controller = SignedCetaExpansionController(config)

    first = controller.step(10.0, _expand_decision())
    flat = decide_local_c_action([5.0, 10.0], [1.0, 1.0], current_c=10.0)
    second = controller.step(10.0, flat)
    third = controller.step(10.0, _expand_decision())
    fourth = controller.step(10.0, _expand_decision())

    assert first.consecutive_hits_after == 1
    assert second.threshold_next == pytest.approx(10.0)
    assert second.fallback_reason == "flat_objective_hold"
    assert second.consecutive_hits_after == 0
    assert not third.update_applied
    assert third.consecutive_hits_after == 1
    assert fourth.update_applied
    assert fourth.threshold_next == pytest.approx(12.5)

    invalid_controller = SignedCetaExpansionController(config)
    invalid = decide_local_c_action(
        [5.0, 10.0], [1.0, float("inf")], current_c=10.0
    )
    result = invalid_controller.step(10.0, invalid)
    assert result.fallback
    assert result.threshold_next == pytest.approx(10.0)
    assert result.evidence_ema_after is None


def test_controller_clamps_log_updates_at_configured_threshold_bounds():
    expand = SignedCetaExpansionController(
        SignedCetaExpansionConfig(
            ema_rate=1.0,
            consecutive_patience=1,
            min_c=7.0,
            max_c=11.0,
        )
    ).step(10.0, _expand_decision())
    decrease = SignedCetaExpansionController(
        SignedCetaExpansionConfig(
            ema_rate=1.0,
            consecutive_patience=1,
            min_c=7.0,
            max_c=11.0,
        )
    ).step(8.0, _decrease_decision(current_c=8.0))

    assert expand.threshold_next == pytest.approx(11.0)
    assert expand.at_max_c
    assert decrease.threshold_next == pytest.approx(7.0)
    assert decrease.at_min_c


def test_controller_checkpoint_resume_is_exact_and_validated():
    config = SignedCetaExpansionConfig(ema_rate=0.3, consecutive_patience=3)
    original = SignedCetaExpansionController(config)
    original.step(10.0, _expand_decision())
    saved = original.state_dict()
    json.dumps(saved, allow_nan=False)

    resumed = SignedCetaExpansionController(config)
    resumed.load_state_dict(saved)
    for _ in range(2):
        expected = original.step(10.0, _expand_decision())
        actual = resumed.step(10.0, _expand_decision())
        assert actual == expected
    assert original.state_dict() == resumed.state_dict()
    assert expected.threshold_next == pytest.approx(12.5)

    wrong_config = SignedCetaExpansionController(
        SignedCetaExpansionConfig(ema_rate=0.4, consecutive_patience=3)
    )
    with pytest.raises(ValueError, match="configuration mismatch"):
        wrong_config.load_state_dict(saved)

    corrupt = copy.deepcopy(saved)
    corrupt["pending_action"] = "hold"
    with pytest.raises(ValueError, match="disagree"):
        SignedCetaExpansionController(config).load_state_dict(corrupt)


def test_eta_c_projection_preserves_c_and_limits_log_product_change():
    radius = math.log(1.25)
    projected = project_eta_c_log_trust_region(
        current_c=10.0,
        current_eta=0.1,
        target_c=20.0,
        target_eta=0.1,
        maximum_abs_log_product_change=radius,
    )

    assert projected.projected_c == pytest.approx(20.0)
    assert projected.projected_eta == pytest.approx(0.0625)
    assert projected.projected_c * projected.projected_eta == pytest.approx(1.25)
    assert projected.projected_log_product_change == pytest.approx(radius)
    assert projected.active
    json.dumps(projected.as_log_dict(), allow_nan=False)


def test_eta_c_projection_leaves_feasible_target_unchanged_and_checks_bounds():
    radius = math.log(1.25)
    unchanged = project_eta_c_log_trust_region(
        current_c=10.0,
        current_eta=0.1,
        target_c=12.0,
        target_eta=0.1,
        maximum_abs_log_product_change=radius,
    )
    assert unchanged.projected_eta == pytest.approx(0.1)
    assert not unchanged.active

    with pytest.raises(ValueError, match="eta_min makes"):
        project_eta_c_log_trust_region(
            current_c=10.0,
            current_eta=0.1,
            target_c=20.0,
            target_eta=0.1,
            maximum_abs_log_product_change=radius,
            eta_min=0.07,
        )
    with pytest.raises(ValueError, match="positive"):
        project_eta_c_log_trust_region(
            current_c=10.0,
            current_eta=0.0,
            target_c=10.0,
            target_eta=0.1,
            maximum_abs_log_product_change=radius,
        )
