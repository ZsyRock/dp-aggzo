import copy
import json

import pytest
import torch

from dp_aggzo.oracle_ceta_controller import (
    CetaControllerConfig,
    OracleCetaController,
    poisson_plugin_from_estimated_moments,
    poisson_plugin_from_raw_scales,
    select_ceta_policy,
)


def _unconstrained_config(
    *,
    initial_c: float = 1.0,
    initial_eta: float = 0.1,
    mode: str = "joint",
    live_scope: str = "unrestricted",
    eta_max: float = 10.0,
    min_relative_improvement: float = 1e-2,
    warmup_steps: int = 0,
    update_frequency: int = 1,
) -> CetaControllerConfig:
    return CetaControllerConfig(
        initial_c=initial_c,
        initial_eta=initial_eta,
        mode=mode,
        live_scope=live_scope,
        candidate_multipliers=(0.5, 1.0, 2.0),
        c_min=1e-6,
        c_max=1e6,
        eta_min=0.0,
        eta_max=eta_max,
        c_log_ema_rate=1.0,
        eta_log_ema_rate=1.0,
        c_max_relative_change=None,
        eta_max_relative_change=None,
        min_relative_improvement=min_relative_improvement,
        warmup_steps=warmup_steps,
        update_frequency=update_frequency,
    )


def _step_zero_scale_curves(scale: float = 1.0):
    """Controlled curves at the O(1e-10) J scale seen in pilot step zero."""

    candidates = torch.tensor(
        [8.66025447845459, 10.0], dtype=torch.float64
    )
    current_j = -9.711685615386933e-11
    smaller_c_j = -9.6693188136312e-11
    eta = 2e-6
    q_value = -2.0 * current_j / eta**2
    kappa = eta * q_value
    smaller_c_first = (
        (-2.0 * smaller_c_j * q_value) / kappa**2
    ) ** 0.5
    first = scale * torch.tensor(
        [smaller_c_first, 1.0], dtype=torch.float64
    )
    q_scaled = scale**2 * q_value
    # B0=1 and q=.5 imply Q=A^2 + .5*nu when sigma=0.
    second = 2.0 * (q_scaled - first.square())
    curves = poisson_plugin_from_estimated_moments(
        first,
        second,
        candidates,
        expected_batch_size=1.0,
        sampling_probability=0.5,
        noise_multiplier=0.0,
        semantics="pilot_step_zero_magnitude_regression",
    )
    return curves


def test_poisson_plugin_formula_preserves_invalid_noisy_moments() -> None:
    first = torch.tensor([0.2, 0.5], dtype=torch.float64)
    second = torch.tensor([0.3, -0.1], dtype=torch.float64)
    candidates = torch.tensor([1.0, 2.0], dtype=torch.float64)
    result = poisson_plugin_from_estimated_moments(
        first,
        second,
        candidates,
        expected_batch_size=10.0,
        sampling_probability=0.2,
        noise_multiplier=0.5,
        semantics="synthetic_noisy_signed_release",
    )

    expected_noise = (0.5 * candidates / 10.0).square()
    expected_q = first.square() + 0.8 * second / 10.0 + expected_noise
    torch.testing.assert_close(result.noise_variance, expected_noise)
    torch.testing.assert_close(result.q_poisson_plugin, expected_q)
    assert result.valid.tolist() == [True, False]
    assert result.negative_second_moment.tolist() == [False, True]
    # The negative estimate remains available for diagnostics; it is not
    # silently projected into an apparently valid objective.
    assert result.second_moment[1].item() == pytest.approx(-0.1)
    report = result.as_log_dict()
    assert report["invalid_reasons"][1] == ["negative_second_moment"]
    json.dumps(report, allow_nan=False)


def test_poisson_plugin_uses_supplied_debiased_first_moment_square() -> None:
    first = torch.tensor([0.5, 0.25], dtype=torch.float64)
    second = torch.tensor([0.2, 0.3], dtype=torch.float64)
    first_square = torch.tensor([0.1, -0.01], dtype=torch.float64)
    candidates = torch.tensor([1.0, 2.0], dtype=torch.float64)
    result = poisson_plugin_from_estimated_moments(
        first,
        second,
        candidates,
        expected_batch_size=10.0,
        sampling_probability=0.2,
        noise_multiplier=0.5,
        semantics="synthetic_variance_debiased_release",
        first_moment_square=first_square,
        first_moment_square_semantics=(
            "Ahat_squared_minus_known_estimator_variance_unclamped"
        ),
    )

    expected_noise = (0.5 * candidates / 10.0).square()
    expected_q = first_square + 0.8 * second / 10.0 + expected_noise
    torch.testing.assert_close(result.first_moment_square, first_square)
    torch.testing.assert_close(result.q_poisson_plugin, expected_q)
    assert result.first_moment_square_semantics == (
        "Ahat_squared_minus_known_estimator_variance_unclamped"
    )

    # The corrected square, rather than the naive first-moment square, enters
    # both Q and rho.
    assert result.q_poisson_plugin[0].item() != pytest.approx(
        (
            first[0].square()
            + 0.8 * second[0] / 10.0
            + expected_noise[0]
        ).item()
    )
    assert result.rho_poisson_plugin[0].item() == pytest.approx(
        (first_square[0] / expected_q[0]).item()
    )

    # An unbiased square estimate can be negative after variance subtraction.
    # It must remain observable and invalidate that candidate even when the
    # resulting Q happens to stay positive; clamping it would bias selection.
    assert expected_q[1].item() > 0.0
    assert result.first_moment_square[1].item() == pytest.approx(-0.01)
    assert result.negative_first_moment_square.tolist() == [False, True]
    assert result.valid.tolist() == [True, False]
    assert torch.isnan(result.rho_poisson_plugin[1])
    report = result.as_log_dict()
    assert report["first_moment_square"][1] == pytest.approx(-0.01)
    assert report["invalid_reasons"][1] == [
        "negative_first_moment_square_estimate"
    ]
    json.dumps(report, allow_nan=False)


def test_raw_poisson_plugin_uses_realized_batch_means_and_public_b0() -> None:
    scales = torch.tensor([-3.0, -0.5, 0.25, 2.0], dtype=torch.float64)
    candidates = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    batch0 = 10.0
    probability = 0.2
    sigma = 0.7
    result = poisson_plugin_from_raw_scales(
        scales,
        candidates,
        expected_batch_size=batch0,
        sampling_probability=probability,
        noise_multiplier=sigma,
    )

    clipped = scales.sign().view(1, -1) * torch.minimum(
        scales.abs().view(1, -1), candidates.view(-1, 1)
    )
    mu = clipped.mean(dim=1)
    nu = clipped.square().mean(dim=1)
    expected_q = (
        mu.square()
        + (1.0 - probability) * nu / batch0
        + (sigma * candidates / batch0).square()
    )
    torch.testing.assert_close(result.first_moment, mu)
    torch.testing.assert_close(result.second_moment, nu)
    torch.testing.assert_close(result.q_poisson_plugin, expected_q)
    assert result.source_batch_size == scales.numel()


def test_pilot_step_zero_magnitude_does_not_turn_absolute_noise_into_tie() -> None:
    curves = _step_zero_scale_curves()
    config = CetaControllerConfig(
        initial_c=10.0,
        initial_eta=2e-6,
        candidate_multipliers=(0.866025447845459, 1.0),
        c_min=0.25,
        c_max=40.0,
        eta_max=1e-4,
        c_max_relative_change=None,
        eta_max_relative_change=None,
        tie_tolerance=1e-12,
        min_relative_improvement=0.0,
    )
    selection = select_ceta_policy(
        curves,
        current_c=10.0,
        current_eta=2e-6,
        config=config,
        scope="visible",
        descent_sign_reference=1.0,
    )

    assert selection.valid
    assert selection.local_surrogate_j.dtype == torch.float64
    assert selection.local_surrogate_j[1].item() == pytest.approx(
        -9.711685615386933e-11
    )
    # The old max(1, |J|) rule treated this 4.2e-13 difference as a tie and
    # deterministically chose the smaller C.  Its dimensionless regret is
    # about 4.36e-3, so it is not a 1e-12 relative tie.
    assert (
        selection.local_surrogate_j[0] - selection.local_surrogate_j[1]
    ).item() < 1e-12
    assert selection.normalized_regret[0].item() > 4e-3
    assert selection.near_tie_mask.tolist() == [False, True]
    assert selection.exact_min_c == pytest.approx(10.0)
    assert selection.selected_c == pytest.approx(10.0)
    assert selection.selection_reason == "exact_minimum_current_pair"


def test_relative_ties_are_scale_invariant_and_prefer_current_pair() -> None:
    base = _step_zero_scale_curves()
    # Make the smaller threshold only 5e-4 better in dimensionless J units.
    q_value = base.q_poisson_plugin[1].item()
    first = torch.tensor([(1.0005) ** 0.5, 1.0], dtype=torch.float64)
    second = 2.0 * (q_value - first.square())

    selected = []
    for scale in (1e-4, 1.0, 1e4):
        curves = poisson_plugin_from_estimated_moments(
            scale * first,
            scale**2 * second,
            base.candidates,
            expected_batch_size=1.0,
            sampling_probability=0.5,
            noise_multiplier=0.0,
            semantics="scale_invariance_regression",
        )
        config = CetaControllerConfig(
            initial_c=10.0,
            initial_eta=2e-6,
            candidate_multipliers=(0.866025447845459, 1.0),
            c_max_relative_change=None,
            eta_max_relative_change=None,
            tie_tolerance=1e-3,
            min_relative_improvement=0.0,
            flat_objective_tolerance=1e-3,
        )
        selection = select_ceta_policy(
            curves,
            current_c=10.0,
            current_eta=2e-6,
            config=config,
            scope="visible",
            descent_sign_reference=scale,
        )
        selected.append(selection.selected_c)
        assert selection.near_tie_mask.tolist() == [True, True]
        assert selection.selection_reason == "near_tie_current_pair"
        assert selection.flat_objective

    assert selected == pytest.approx([10.0, 10.0, 10.0])


def test_minimum_relative_improvement_deadband_holds_current_pair() -> None:
    base = _step_zero_scale_curves()
    q_value = base.q_poisson_plugin[1].item()
    first = torch.tensor([(1.005) ** 0.5, 1.0], dtype=torch.float64)
    second = 2.0 * (q_value - first.square())
    curves = poisson_plugin_from_estimated_moments(
        first,
        second,
        base.candidates,
        expected_batch_size=1.0,
        sampling_probability=0.5,
        noise_multiplier=0.0,
        semantics="deadband_regression",
    )
    config = CetaControllerConfig(
        initial_c=10.0,
        initial_eta=2e-6,
        candidate_multipliers=(0.866025447845459, 1.0),
        c_max_relative_change=None,
        eta_max_relative_change=None,
        tie_tolerance=1e-12,
        min_relative_improvement=1e-2,
    )
    selection = select_ceta_policy(
        curves,
        current_c=10.0,
        current_eta=2e-6,
        config=config,
        scope="visible",
        descent_sign_reference=1.0,
    )

    assert selection.exact_min_c == pytest.approx(8.66025447845459)
    assert selection.relative_improvement_over_current == pytest.approx(
        0.005 / 1.005
    )
    assert selection.deadband_applied
    assert selection.selection_reason == "minimum_relative_improvement_deadband"
    assert selection.selected_c == pytest.approx(10.0)
    assert selection.selected_eta == pytest.approx(2e-6)


def test_noncurrent_relative_tie_uses_minimum_joint_log_movement() -> None:
    candidates = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    q_value = 10.0
    first = torch.tensor(
        [2.0**0.5, (2.0 * (1.0 - 5e-4)) ** 0.5, 1.0],
        dtype=torch.float64,
    )
    second = 2.0 * (q_value - first.square())
    curves = poisson_plugin_from_estimated_moments(
        first,
        second,
        candidates,
        expected_batch_size=1.0,
        sampling_probability=0.5,
        noise_multiplier=0.0,
        semantics="minimum_log_movement_tie_regression",
    )
    config = CetaControllerConfig(
        initial_c=2.0,
        initial_eta=0.1,
        candidate_multipliers=(0.25, 0.5, 1.0),
        c_max_relative_change=None,
        eta_max_relative_change=None,
        eta_max=10.0,
        tie_tolerance=1e-3,
        min_relative_improvement=0.0,
    )
    selection = select_ceta_policy(
        curves,
        current_c=2.0,
        current_eta=0.1,
        config=config,
        scope="visible",
        descent_sign_reference=1.0,
    )

    assert selection.exact_min_c == pytest.approx(0.5)
    assert selection.near_tie_mask.tolist() == [True, True, False]
    assert selection.selection_reason == (
        "near_tie_minimum_joint_log_movement"
    )
    assert selection.selected_c == pytest.approx(1.0)


def test_bound_aware_selector_reselects_by_j_not_unconstrained_rho() -> None:
    # Unconstrained rho prefers C=.5.  Its eta*=1.818... is then capped at
    # .1, at which point the actual feasible quadratic surrogate prefers C=1.
    candidates = torch.tensor([0.5, 1.0], dtype=torch.float64)
    first = torch.tensor([0.1, 1.0], dtype=torch.float64)
    second = torch.tensor([1.0 / 9.0, 1000.0 / 9.0], dtype=torch.float64)
    curves = poisson_plugin_from_estimated_moments(
        first,
        second,
        candidates,
        expected_batch_size=100.0,
        sampling_probability=0.1,
        noise_multiplier=0.0,
        semantics="controlled_bound_test",
    )
    config = _unconstrained_config(eta_max=0.1)
    selection = select_ceta_policy(
        curves,
        current_c=1.0,
        current_eta=0.1,
        config=config,
        scope="visible",
        descent_sign_reference=1.0,
    )

    assert selection.valid
    assert selection.unconstrained_rho_threshold == pytest.approx(0.5)
    assert selection.selected_c == pytest.approx(1.0)
    assert selection.selected_eta == pytest.approx(0.1)
    assert selection.selected_eta_at_upper_bound
    assert selection.local_surrogate_j[1] < selection.local_surrogate_j[0]


def test_unrestricted_and_signed_visible_scopes_are_distinct() -> None:
    candidates = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    curves = poisson_plugin_from_estimated_moments(
        torch.tensor([0.1, 0.2, 1.0], dtype=torch.float64),
        torch.tensor([10.0, 10.0, 1.0], dtype=torch.float64),
        candidates,
        expected_batch_size=1.0,
        sampling_probability=0.5,
        noise_multiplier=0.0,
        semantics="controlled_visibility_test",
    )
    config = _unconstrained_config()
    unrestricted = select_ceta_policy(
        curves,
        current_c=1.0,
        current_eta=0.1,
        config=config,
        scope="unrestricted",
        descent_sign_reference=1.0,
    )
    visible = select_ceta_policy(
        curves,
        current_c=1.0,
        current_eta=0.1,
        config=config,
        scope="visible",
        descent_sign_reference=1.0,
    )

    assert unrestricted.selected_c == pytest.approx(2.0)
    assert visible.selected_c == pytest.approx(1.0)
    assert max(visible.requested_curves.candidates.tolist()) <= 1.0


def test_objective_tie_tolerance_never_expands_signed_visible_domain() -> None:
    candidates = torch.tensor([1.0, 1.0005], dtype=torch.float64)
    curves = poisson_plugin_from_estimated_moments(
        torch.tensor([0.1, 1.0], dtype=torch.float64),
        torch.tensor([10.0, 1.0], dtype=torch.float64),
        candidates,
        expected_batch_size=1.0,
        sampling_probability=0.5,
        noise_multiplier=0.0,
        semantics="visibility_is_not_policy_tolerance",
    )
    config = CetaControllerConfig(
        initial_c=1.0,
        initial_eta=0.1,
        candidate_multipliers=(1.0, 1.0005),
        c_min=0.5,
        c_max=2.0,
        eta_max=10.0,
        c_log_ema_rate=1.0,
        eta_log_ema_rate=1.0,
        c_max_relative_change=None,
        eta_max_relative_change=None,
        tie_tolerance=0.1,
        min_relative_improvement=0.0,
    )

    visible = select_ceta_policy(
        curves,
        current_c=1.0,
        current_eta=0.1,
        config=config,
        scope="visible",
        descent_sign_reference=0.1,
    )

    assert visible.requested_curves.candidates.tolist() == [1.0]
    assert visible.selected_c == pytest.approx(1.0)


def test_sign_gate_rejects_candidate_opposite_to_raw_descent_direction() -> None:
    candidates = torch.tensor([1.0, 100.0], dtype=torch.float64)
    curves = poisson_plugin_from_estimated_moments(
        torch.tensor([0.5, -24.25], dtype=torch.float64),
        torch.tensor([1.0, 2500.75], dtype=torch.float64),
        candidates,
        expected_batch_size=4.0,
        sampling_probability=0.5,
        noise_multiplier=0.0,
        semantics="controlled_sign_flip_test",
    )
    config = _unconstrained_config(initial_c=100.0)
    selection = select_ceta_policy(
        curves,
        current_c=100.0,
        current_eta=0.1,
        config=config,
        scope="visible",
        descent_sign_reference=-24.25,
    )

    assert selection.requested_sign_valid.tolist() == [False, True]
    assert selection.valid
    assert selection.selected_c == pytest.approx(100.0)


def test_controller_is_strictly_lag_one_and_step_zero_uses_initial_pair() -> None:
    config = _unconstrained_config(initial_c=2.0, initial_eta=0.1)
    controller = OracleCetaController(config)
    assert controller.control_for_step(0).clipping_threshold == pytest.approx(2.0)
    assert controller.control_for_step(0).learning_rate == pytest.approx(0.1)

    observation = controller.observe(
        0,
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
        expected_batch_size=3.0,
        sampling_probability=1.0,
        noise_multiplier=0.2,
    )
    assert observation.source_step == 0
    assert observation.target_step == 1
    assert observation.used_control.step == 0
    assert observation.target_control.step == 1
    assert controller.control_for_step(1) == observation.target_control
    with pytest.raises(ValueError, match="expects step 1"):
        controller.control_for_step(0)


def test_empty_poisson_batch_holds_pair_and_keeps_runtime_context() -> None:
    controller = OracleCetaController(_unconstrained_config())
    observation = controller.observe(
        0,
        torch.empty(0, dtype=torch.float32),
        expected_batch_size=64.0,
        sampling_probability=0.064,
        noise_multiplier=8.0,
    )

    assert observation.empty_batch
    assert observation.fallback
    assert observation.fallback_reason == "empty_poisson_batch"
    assert observation.realized_batch_size == 0
    assert observation.expected_batch_size == pytest.approx(64.0)
    assert observation.sampling_probability == pytest.approx(0.064)
    assert observation.noise_multiplier == pytest.approx(8.0)
    assert observation.target_control.clipping_threshold == pytest.approx(1.0)
    assert observation.target_control.learning_rate == pytest.approx(0.1)
    json.dumps(observation.as_log_dict(), allow_nan=False)


@pytest.mark.parametrize("mode", ["fixed", "c_only", "eta_only"])
def test_ablation_modes_still_compute_both_shadow_proposals(mode: str) -> None:
    controller = OracleCetaController(
        _unconstrained_config(initial_c=2.0, initial_eta=0.1, mode=mode)
    )
    observation = controller.observe(
        0,
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
        expected_batch_size=3.0,
        sampling_probability=1.0,
        noise_multiplier=0.2,
    )

    assert observation.unrestricted is not None
    assert observation.visible is not None
    assert observation.unrestricted.valid
    assert observation.visible.valid
    if mode != "eta_only":
        assert observation.target_control.learning_rate == pytest.approx(0.1)
    if mode == "fixed":
        assert observation.target_control.clipping_threshold == pytest.approx(2.0)
    if mode == "eta_only":
        assert observation.target_control.clipping_threshold == pytest.approx(2.0)


def test_eta_only_applies_joint_eta_proposal_but_holds_c() -> None:
    controller = OracleCetaController(
        _unconstrained_config(
            initial_c=2.0,
            initial_eta=0.1,
            mode="eta_only",
            min_relative_improvement=0.0,
        )
    )
    observation = controller.observe(
        0,
        torch.tensor([0.1, 0.2, 10.0], dtype=torch.float64),
        expected_batch_size=3.0,
        sampling_probability=0.5,
        noise_multiplier=0.7,
    )

    assert observation.unrestricted is not None
    assert observation.unrestricted.selected_c == pytest.approx(1.0)
    assert observation.unrestricted.selected_eta != pytest.approx(0.1)
    assert observation.target_control.clipping_threshold == pytest.approx(2.0)
    assert observation.target_control.learning_rate == pytest.approx(
        observation.unrestricted.selected_eta
    )


def test_warmup_and_update_frequency_compute_shadow_but_schedule_holds() -> None:
    controller = OracleCetaController(
        _unconstrained_config(
            initial_c=2.0,
            initial_eta=0.1,
            min_relative_improvement=0.0,
            warmup_steps=5,
            update_frequency=5,
        )
    )
    scales = torch.tensor([0.1, 0.2, 10.0], dtype=torch.float64)
    kwargs = {
        "expected_batch_size": 3.0,
        "sampling_probability": 0.5,
        "noise_multiplier": 0.7,
    }

    observations = [
        controller.observe(step, scales, **kwargs) for step in range(5)
    ]
    for observation in observations[:4]:
        assert observation.unrestricted is not None
        assert observation.unrestricted.valid
        assert observation.scheduled_hold
        assert observation.scheduled_hold_reason == "warmup"
        assert observation.target_control.clipping_threshold == pytest.approx(2.0)
        assert observation.target_control.learning_rate == pytest.approx(0.1)

    first_update = observations[4]
    assert not first_update.scheduled_hold
    assert first_update.scheduled_hold_reason is None
    assert first_update.target_control.clipping_threshold != pytest.approx(2.0)

    frequency_hold = controller.observe(5, scales, **kwargs)
    assert frequency_hold.scheduled_hold
    assert frequency_hold.scheduled_hold_reason == "update_frequency"
    assert frequency_hold.target_control == frequency_hold.used_control.__class__(
        step=6,
        clipping_threshold=frequency_hold.used_control.clipping_threshold,
        learning_rate=frequency_hold.used_control.learning_rate,
    )


def test_weak_anchor_falls_back_without_selecting_arbitrary_threshold() -> None:
    controller = OracleCetaController(_unconstrained_config())
    observation = controller.observe(
        0,
        torch.tensor([-1.0, 1.0], dtype=torch.float64),
        expected_batch_size=2.0,
        sampling_probability=1.0,
        noise_multiplier=0.1,
    )

    assert observation.fallback
    assert observation.fallback_reason == "weak_or_invalid_rolling_anchor"
    assert observation.target_control.clipping_threshold == pytest.approx(1.0)
    assert observation.target_control.learning_rate == pytest.approx(0.1)
    report = observation.as_log_dict()
    assert report["unrestricted"]["rolling_kappa"] is None
    json.dumps(report, allow_nan=False)


def test_state_dict_resume_is_exact_and_rejects_mismatched_config() -> None:
    config = _unconstrained_config(initial_c=2.0)
    first = OracleCetaController(config)
    first.observe(
        0,
        torch.tensor([0.25, 1.0, 3.0], dtype=torch.float64),
        expected_batch_size=3.0,
        sampling_probability=0.5,
        noise_multiplier=0.7,
    )
    saved = first.state_dict()
    json.dumps(saved, allow_nan=False)
    assert saved["version"] == 2

    resumed = OracleCetaController(config)
    resumed.load_state_dict(saved)
    assert resumed.state_dict() == saved
    assert resumed.control_for_step(1) == first.control_for_step(1)

    kwargs = {
        "expected_batch_size": 3.0,
        "sampling_probability": 0.5,
        "noise_multiplier": 0.7,
    }
    scales = torch.tensor([-0.5, 1.5, 2.0], dtype=torch.float64)
    expected = first.observe(1, scales, **kwargs)
    actual = resumed.observe(1, scales, **kwargs)
    assert actual.as_log_dict() == expected.as_log_dict()
    assert resumed.state_dict() == first.state_dict()

    wrong_config = _unconstrained_config(initial_c=3.0)
    with pytest.raises(ValueError, match="configuration mismatch"):
        OracleCetaController(wrong_config).load_state_dict(saved)

    corrupted = copy.deepcopy(saved)
    corrupted["pending_control"]["step"] = 99
    with pytest.raises(ValueError, match="pending control"):
        OracleCetaController(config).load_state_dict(corrupted)

    discarded, anchor = first.reset_control_at_step(2)
    assert discarded.step == 2
    assert anchor.clipping_threshold == pytest.approx(config.initial_c)
    assert anchor.learning_rate == pytest.approx(config.initial_eta)
    reset_resumed = OracleCetaController(config)
    reset_resumed.load_state_dict(first.state_dict())
    assert reset_resumed.control_for_step(2) == anchor

    legacy = copy.deepcopy(saved)
    legacy["version"] = 1
    for field in (
        "min_relative_improvement",
        "flat_objective_tolerance",
        "warmup_steps",
        "update_frequency",
    ):
        legacy["config"].pop(field)
    with pytest.raises(ValueError, match="legacy.*version 1"):
        OracleCetaController(config).load_state_dict(legacy)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("warmup_steps", -1, "warmup_steps"),
        ("warmup_steps", 1.5, "warmup_steps"),
        ("update_frequency", 0, "update_frequency"),
        ("update_frequency", True, "update_frequency"),
        ("min_relative_improvement", -0.1, "min_relative_improvement"),
        ("flat_objective_tolerance", -0.1, "flat_objective_tolerance"),
    ],
)
def test_hardening_configuration_is_validated(field, value, error) -> None:
    kwargs = {"initial_c": 1.0, "initial_eta": 0.1, field: value}
    with pytest.raises((TypeError, ValueError), match=error):
        CetaControllerConfig(**kwargs)
