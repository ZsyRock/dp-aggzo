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
    )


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


@pytest.mark.parametrize("mode", ["fixed", "c_only"])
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
    assert observation.target_control.learning_rate == pytest.approx(0.1)
    if mode == "fixed":
        assert observation.target_control.clipping_threshold == pytest.approx(2.0)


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
