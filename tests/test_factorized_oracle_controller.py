import copy
import json

import pytest
import torch

from dp_aggzo.factorized_oracle_controller import (
    FactorizedOracleCetaController,
    FactorizedOracleConfig,
)
from dp_aggzo.oracle_ceta_controller import CetaControllerConfig


def _controller(
    mode: str = "joint",
    *,
    warmup_steps: int = 0,
    update_frequency: int = 1,
    c_log_ema_rate: float = 1.0,
) -> FactorizedOracleCetaController:
    envelope = CetaControllerConfig(
        initial_c=10.0,
        initial_eta=2e-6,
        mode=mode,
        c_min=0.25,
        c_max=320.0,
        eta_min=0.0,
        eta_max=1e-3,
        c_log_ema_rate=c_log_ema_rate,
        eta_log_ema_rate=1.0,
        c_max_relative_change=None,
        eta_max_relative_change=None,
        warmup_steps=warmup_steps,
        update_frequency=update_frequency,
    )
    return FactorizedOracleCetaController(
        envelope,
        FactorizedOracleConfig(
            c_factor=1.25,
            eta_factor=2.0,
            deadband=0.0,
        ),
    )


def _observe(controller: FactorizedOracleCetaController, step: int = 0):
    return controller.observe(
        step,
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
        expected_batch_size=64.0,
        sampling_probability=0.064,
        noise_multiplier=4.4,
    )


def test_c_only_factorized_oracle_is_strict_lag_one_and_logs_local_curve() -> None:
    controller = _controller("c_only")
    initial = controller.control_for_step(0)
    observation = _observe(controller)

    assert initial.clipping_threshold == pytest.approx(10.0)
    assert initial.learning_rate == pytest.approx(2e-6)
    assert observation.source_step == 0
    assert observation.target_step == 1
    assert observation.used_control == initial
    assert observation.selected_family == "c_only"
    assert observation.decision is not None
    assert observation.selected_choice == observation.decision.c_only
    assert observation.target_control.step == 1
    assert observation.target_control.learning_rate == pytest.approx(2e-6)
    assert controller.control_for_step(1) == observation.target_control
    with pytest.raises(ValueError, match="expects step 1"):
        controller.control_for_step(0)

    report = observation.as_log_dict()
    assert report["selection_policy"] == "factorized_local"
    assert report["mode"] == "c_only"
    assert report["causal_semantics"].endswith("target_step_t_plus_1")
    assert report["moment_curves"]["semantics"] == (
        "raw_exact_fixed_realized_batch_sum_over_B0"
    )
    assert report["moment_curves"]["candidates"] == pytest.approx([8.0, 10.0])
    assert len(report["factorized_decision"]["families"]["c_only"]["alternatives"]) == 3
    json.dumps(report, allow_nan=False)


def test_joint_mode_applies_the_logged_requested_local_action() -> None:
    controller = _controller("joint")
    observation = _observe(controller)

    assert observation.selected_choice == observation.decision.joint
    assert observation.as_log_dict()["mode"] == "joint"
    assert observation.requested_control.clipping_threshold == pytest.approx(
        observation.selected_choice.target_c
    )
    assert observation.requested_control.learning_rate == pytest.approx(
        observation.selected_choice.target_eta
    )
    # Unit stabilization settings are identity, so the selected pair is what
    # the next optimizer step receives.
    assert observation.target_control.step == observation.requested_control.step
    assert observation.target_control.clipping_threshold == pytest.approx(
        observation.requested_control.clipping_threshold
    )
    assert observation.target_control.learning_rate == pytest.approx(
        observation.requested_control.learning_rate
    )
    assert observation.stabilization["applied"]


def test_fixed_mode_computes_counterfactual_but_never_changes_pair() -> None:
    controller = _controller("fixed")
    observation = _observe(controller)

    assert observation.decision is not None
    assert observation.as_log_dict()["mode"] == "fixed"
    assert observation.selected_choice == observation.decision.joint
    assert observation.scheduled_hold
    assert observation.scheduled_hold_reason == "fixed_mode"
    assert observation.target_control.clipping_threshold == pytest.approx(10.0)
    assert observation.target_control.learning_rate == pytest.approx(2e-6)


def test_warmup_and_update_frequency_hold_only_the_live_pair() -> None:
    controller = _controller("joint", warmup_steps=2, update_frequency=2)
    first = _observe(controller, 0)
    assert first.decision is not None
    assert first.scheduled_hold
    assert first.scheduled_hold_reason == "warmup"

    second = _observe(controller, 1)
    assert second.decision is not None
    assert not second.scheduled_hold

    third = _observe(controller, 2)
    assert third.decision is not None
    assert third.scheduled_hold
    assert third.scheduled_hold_reason == "update_frequency"


def test_empty_batch_holds_and_advances_without_fabricating_a_decision() -> None:
    controller = _controller("joint")
    observation = controller.observe(
        0,
        torch.empty(0, dtype=torch.float64),
        expected_batch_size=64.0,
        sampling_probability=0.064,
        noise_multiplier=4.4,
    )

    assert observation.empty_batch
    assert observation.fallback
    assert observation.fallback_reason == "empty_poisson_batch"
    assert observation.decision is None
    assert observation.target_control.clipping_threshold == pytest.approx(10.0)
    assert controller.next_step == 1


def test_unavailable_signed_anchor_holds_without_claiming_empty_batch() -> None:
    controller = _controller("joint")
    observation = controller.observe_unavailable(
        0, "period_anchor_has_no_scalar_signed_sketch"
    )
    assert observation.empty_batch is False
    assert observation.fallback is True
    assert observation.fallback_reason == "period_anchor_has_no_scalar_signed_sketch"
    assert observation.decision is None
    assert observation.target_control.clipping_threshold == pytest.approx(10.0)
    assert controller.next_step == 1


def test_checkpoint_resume_reproduces_pending_pair_and_next_decision() -> None:
    first = _controller("joint", c_log_ema_rate=0.5)
    _observe(first, 0)
    state = first.state_dict()
    json.dumps(state, allow_nan=False)

    resumed = _controller("joint", c_log_ema_rate=0.5)
    resumed.load_state_dict(copy.deepcopy(state))
    assert resumed.state_dict() == state
    assert resumed.control_for_step(1) == first.control_for_step(1)

    expected = _observe(first, 1)
    actual = _observe(resumed, 1)
    assert actual.as_log_dict() == expected.as_log_dict()
    assert resumed.state_dict() == first.state_dict()

    wrong = _controller("c_only", c_log_ema_rate=0.5)
    with pytest.raises(ValueError, match="envelope configuration mismatch"):
        wrong.load_state_dict(state)

    corrupted = copy.deepcopy(state)
    corrupted["pending_control"]["step"] = 99
    with pytest.raises(ValueError, match="pending control"):
        _controller("joint", c_log_ema_rate=0.5).load_state_dict(corrupted)


def test_period_reset_discards_pending_pair_without_changing_global_lag_one() -> None:
    controller = _controller("joint")
    observation = _observe(controller, 0)
    assert controller.next_step == 1

    discarded, anchor = controller.reset_control_at_step(1)
    assert discarded == observation.target_control
    assert anchor.step == 1
    assert anchor.clipping_threshold == pytest.approx(
        controller.config.initial_c
    )
    assert anchor.learning_rate == pytest.approx(controller.config.initial_eta)
    assert controller.next_step == 1

    resumed = _controller("joint")
    resumed.load_state_dict(controller.state_dict())
    assert resumed.control_for_step(1) == anchor


def test_period_reset_restarts_warmup_in_local_step_coordinates() -> None:
    controller = _controller("joint", warmup_steps=2, update_frequency=2)
    _observe(controller, 0)
    _observe(controller, 1)
    controller.reset_control_at_step(2)

    first_local_observation = _observe(controller, 2)
    assert first_local_observation.scheduled_hold
    assert first_local_observation.scheduled_hold_reason == "warmup"
    second_local_observation = _observe(controller, 3)
    assert not second_local_observation.scheduled_hold


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"c_factor": 1.0}, "factors"),
        ({"eta_factor": 0.5}, "factors"),
        ({"deadband": -0.1}, "deadband"),
        ({"deadband": 1.1}, "deadband"),
        ({"anchor_tolerance": -1.0}, "anchor_tolerance"),
    ],
)
def test_factorized_configuration_is_validated(kwargs, message) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        FactorizedOracleConfig(**kwargs)
