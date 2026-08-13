from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "opt"))

from dp_aggzo.factorized_oracle_controller import (  # noqa: E402
    FactorizedOracleCetaController,
)
from dp_aggzo.mechanism import DPAggZOMechanism  # noqa: E402
from dp_aggzo.runtime import PrivacyTracker  # noqa: E402
from dp_aggzo.signed_slaclip import SignedSlaClipConfig  # noqa: E402
from src.dp_trainer_aggzo import OurTrainer  # noqa: E402


def _mechanism(seed: int = 17) -> DPAggZOMechanism:
    return DPAggZOMechanism(
        method="slaclip",
        clip_threshold=2.0,
        noise_multiplier=0.5,
        expected_batch_size=3.0,
        num_bins=4,
        c_min=0.25,
        c_max=4.0,
        seed=seed,
        signed_slaclip=SignedSlaClipConfig(
            enabled=True,
            num_bins=4,
            controller_enabled=False,
            cdf_projection=True,
            min_c=0.25,
            max_c=4.0,
        ),
    )


def _args(
    enabled: bool = True,
    mode: str = "joint",
    live_source: str = "raw",
) -> SimpleNamespace:
    return SimpleNamespace(
        oracle_ceta_enabled=enabled,
        oracle_ceta_mode=mode,
        oracle_ceta_selection_policy="factorized_local",
        oracle_ceta_factorized_c_factor=1.25,
        oracle_ceta_factorized_eta_factor=2.0,
        oracle_ceta_factorized_deadband=0.0,
        oracle_ceta_factorized_anchor_tolerance=1e-12,
        oracle_ceta_candidate_multipliers="0.5,1,2",
        oracle_ceta_absolute_candidates="",
        oracle_ceta_num_bins=4,
        oracle_ceta_c_min=0.25,
        oracle_ceta_c_max=4.0,
        oracle_ceta_eta_min=0.0,
        oracle_ceta_eta_max=1.0,
        oracle_ceta_c_ema_rate=1.0,
        oracle_ceta_eta_ema_rate=1.0,
        oracle_ceta_c_max_relative_change=1.0,
        oracle_ceta_eta_max_relative_change=1.0,
        oracle_ceta_weak_signal_tolerance=1e-12,
        oracle_ceta_tie_tolerance=1e-12,
        oracle_ceta_min_relative_improvement=0.0,
        oracle_ceta_flat_objective_tolerance=1e-2,
        oracle_ceta_warmup_steps=0,
        oracle_ceta_update_frequency=1,
        oracle_ceta_visible_only_live=False,
        oracle_ceta_live_source=live_source,
        oracle_ceta_save_raw_scales=True,
        oracle_ceta_reset_each_period=False,
        dpzero_clip_threshold=2.0,
        learning_rate=0.1,
        dp_sample_rate=0.5,
        random_direction_seed=17,
        zo_direction_period_length=1,
        n=1,
        privacy_rng_mode="reproducible_non_private",
    )


def _trainer(
    enabled: bool = True,
    mode: str = "joint",
    live_source: str = "raw",
) -> OurTrainer:
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = _args(enabled, mode, live_source)
    trainer.state = SimpleNamespace(global_step=0)
    trainer.dp_mechanism = _mechanism()
    trainer._setup_oracle_ceta_controller()
    return trainer


def test_setup_keeps_factorized_feature_fully_disabled_by_default_flag() -> None:
    trainer = _trainer(enabled=False)
    assert trainer._oracle_ceta_controller is None
    assert trainer.dp_mechanism.clip_threshold == pytest.approx(2.0)


def test_real_release_logs_matching_raw_noiseless_and_noisy_local_actions() -> None:
    trainer = _trainer(mode="joint")
    assert isinstance(
        trainer._oracle_ceta_controller, FactorizedOracleCetaController
    )
    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)
    released_update = release.update.clone()

    report = trainer._complete_oracle_ceta_source_step(
        coefficients,
        release,
        learning_rate_used=0.1,
    )

    assert report["selection_policy"] == "factorized_local"
    raw_online = report["raw_oracle"]
    assert raw_online["selection_policy"] == "factorized_local"
    assert raw_online["source_step"] == 0
    assert raw_online["target_step"] == 1
    assert raw_online["moment_curves"]["candidates"] == pytest.approx([1.6, 2.0])
    assert report["next_control_installed"]["step"] == 1
    assert trainer.dp_mechanism.clip_threshold == pytest.approx(
        report["target_control"]["C"]
    )
    # Completing the controller report must not mutate the already sampled
    # source-step Gaussian model update.
    assert torch.equal(release.update, released_update)

    shadows = report["shadows"]
    required = {
        "raw_common_visible": "raw_exact_fixed_realized_batch_sum_over_B0",
        "signed_noiseless_k_bin": (
            "noiseless_signed_K_bin_fixed_realized_batch_sum_over_B0"
        ),
        "signed_release_raw_affine": (
            "single_actual_noisy_signed_raw_affine_positive_part_fixed_batch"
        ),
        "signed_release_projected": (
            "single_actual_noisy_signed_PAVA_plugin_fixed_batch_sensitivity"
        ),
    }
    for name, source in required.items():
        local = shadows[name]["factorized_decision"]
        assert local["candidates"] == pytest.approx([1.6, 2.0])
        assert local["factorized_decision"]["source"] == source
        assert set(local["factorized_decision"]["families"]) == {
            "c_only",
            "eta_only",
            "joint",
        }

    # The live controller's raw decision and the independently logged raw
    # shadow use exactly the same moments and action selector.
    assert (
        shadows["raw_common_visible"]["factorized_decision"][
            "factorized_decision"
        ]["families"]
        == raw_online["factorized_decision"]["families"]
    )
    assert shadows["signed_release_raw_affine"]["factorized_decision"][
        "first_moment_square_correction"
    ]["positive_part_truncation_bias_warning"]
    assert "nonlinear_projection_warning" in shadows[
        "signed_release_projected"
    ]["factorized_decision"]


def test_actual_projected_signed_release_can_drive_lag_one_control() -> None:
    trainer = _trainer(mode="joint", live_source="signed_release_projected")
    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)
    report = trainer._complete_oracle_ceta_source_step(
        coefficients, release, learning_rate_used=0.1
    )

    expected = report["shadows"]["signed_release_projected"][
        "factorized_decision"
    ]["factorized_decision"]["families"]["joint"]
    live = report["live_controller"]
    assert report["live_source"] == "signed_release_projected"
    assert live["decision_source"].startswith("single_actual_noisy_signed")
    assert live["selected_choice"] == expected
    assert report["target_control"] == live["target_control"]
    assert report["next_control_installed"]["C"] == pytest.approx(
        live["target_control"]["C"]
    )


def test_release_only_signed_controller_never_builds_raw_or_noiseless_shadows() -> None:
    trainer = _trainer(mode="joint", live_source="signed_release_projected")
    trainer.args.oracle_ceta_visible_only_live = True
    trainer.args.oracle_ceta_save_raw_scales = False
    trainer.args.logging_mode = "dp_safe"
    trainer.args.privacy_rng_mode = "system"
    trainer.args.signed_slaclip_oracle_debug = False
    trainer.args.signed_oracle_enabled = False
    trainer.args.oracle_mse_training_controller = False
    trainer.args.oracle_mse_every_step_enabled = False
    assert trainer._oracle_ceta_is_release_only_private()

    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)
    report = trainer._complete_oracle_ceta_source_step(
        coefficients, release, learning_rate_used=0.1
    )

    assert report["privacy_classification"] == "DP_RELEASE_ONLY_POSTPROCESSING"
    assert report["uses_unreleased_coefficients_for_decision"] is False
    assert report["raw_oracle"] is None
    assert report["shadows"] is None
    assert report["raw_scales_saved"] is False
    assert report["live_controller"]["decision_source"].startswith(
        "single_actual_noisy_signed"
    )
    assert trainer.dp_mechanism.non_private_oracle_override_count == 0


def test_factorized_controller_state_round_trips_with_mechanism_artifact() -> None:
    trainer = _trainer(mode="c_only")
    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)
    trainer._complete_oracle_ceta_source_step(
        coefficients,
        release,
        learning_rate_used=0.1,
    )
    state = trainer._mechanism_state_for_artifact()

    resumed = _trainer(mode="c_only")
    resumed._restore_mechanism_state(state)
    assert resumed._oracle_ceta_controller.state_dict() == (
        trainer._oracle_ceta_controller.state_dict()
    )
    assert resumed._oracle_ceta_controller.control_for_step(1) == (
        trainer._oracle_ceta_controller.control_for_step(1)
    )
    assert resumed.dp_mechanism.clip_threshold == pytest.approx(
        trainer.dp_mechanism.clip_threshold
    )


def test_t1_without_reset_keeps_legacy_artifact_and_seed_path() -> None:
    from dp_aggzo.runtime import direction_seeds

    trainer = _trainer(mode="joint")
    assert trainer._period_features_active() is False
    context = trainer._direction_period_for_step(7)
    assert context.direction_seeds == tuple(direction_seeds(17, 7, 1))
    assert trainer._PERIOD_STATE_KEY not in trainer._mechanism_state_for_artifact()


def test_mid_period_direction_and_start_anchor_round_trip_in_artifact() -> None:
    trainer = _trainer(mode="joint")
    trainer.args.zo_direction_period_length = 4
    trainer.args.oracle_ceta_reset_each_period = True
    trainer._active_period_start_c = 2.0
    trainer._active_period_start_eta = 0.1

    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)
    trainer._complete_oracle_ceta_source_step(
        coefficients, release, learning_rate_used=0.1
    )
    trainer.state.global_step = 1
    state = trainer._mechanism_state_for_artifact()
    period = state[trainer._PERIOD_STATE_KEY]
    assert period["period_id"] == 0
    assert period["step_in_period"] == 1
    assert period["C_at_period_start"] == pytest.approx(2.0)

    resumed = _trainer(mode="joint")
    resumed.args.zo_direction_period_length = 4
    resumed.args.oracle_ceta_reset_each_period = True
    resumed.state.global_step = 1
    resumed._restore_mechanism_state(state)
    assert resumed._active_period_start_c == pytest.approx(2.0)
    assert resumed._active_period_start_eta == pytest.approx(0.1)
    assert resumed._direction_period_for_step(1).direction_seeds == (
        trainer._direction_period_for_step(0).direction_seeds
    )


def test_period_boundary_reset_changes_only_pending_control_not_noise_rng() -> None:
    trainer = _trainer(mode="joint")
    trainer.args.zo_direction_period_length = 2
    trainer.args.oracle_ceta_reset_each_period = True
    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)

    for source_step in (0, 1):
        trainer.state.global_step = source_step
        used = trainer._oracle_ceta_controller.control_for_step(source_step)
        release = trainer.dp_mechanism.release(coefficients)
        trainer._complete_oracle_ceta_source_step(
            coefficients,
            release,
            learning_rate_used=used.learning_rate,
        )
    trainer.state.global_step = 2
    trainer.privacy_tracker = PrivacyTracker(
        noise_multiplier=0.5, sample_rate=0.5, delta=1e-5
    )
    trainer.privacy_tracker.step()
    privacy_before = trainer.privacy_tracker.state_dict()
    before = trainer.dp_mechanism.state_dict()
    report = trainer._reset_oracle_ceta_at_period_boundary()
    after = trainer.dp_mechanism.state_dict()

    assert report["discarded_control"]["step"] == 2
    assert report["reset_control"] == {"step": 2, "C": 2.0, "eta": 0.1}
    assert torch.equal(
        before["update_generator_state"], after["update_generator_state"]
    )
    assert torch.equal(
        before["slack_generator_state"], after["slack_generator_state"]
    )
    assert trainer.privacy_tracker.state_dict() == privacy_before
    assert trainer._oracle_ceta_controller.control_for_step(
        2
    ).clipping_threshold == pytest.approx(2.0)


def test_dpaggzo_anchor_release_builds_resumable_release_only_direction() -> None:
    trainer = _trainer(mode="joint", live_source="signed_release_projected")
    trainer.args.zo_direction_period_length = 4
    trainer.args.zo_period_anchor_num_directions = 3
    trainer.args.oracle_ceta_visible_only_live = True
    trainer.args.oracle_ceta_save_raw_scales = False
    trainer.args.logging_mode = "dp_safe"
    trainer.args.privacy_rng_mode = "system"
    trainer.args.signed_slaclip_oracle_debug = False
    trainer.args.signed_oracle_enabled = False
    trainer.args.oracle_mse_training_controller = False
    trainer.args.oracle_mse_every_step_enabled = False
    context = trainer._direction_period_for_step(0)
    assert len(context.direction_seeds) == 3
    anchor_parameter = torch.nn.Parameter(torch.zeros(4096, dtype=torch.float32))
    trainer.named_parameters_to_optim = [("anchor", anchor_parameter)]

    coefficients = torch.tensor(
        [[3.0, 1.0, -0.5], [0.25, -2.0, 1.0], [4.0, 0.0, -1.0]],
        dtype=torch.float32,
    ) / 3.0
    release = trainer.dp_mechanism.release(
        coefficients, include_signed_auxiliary=False
    )
    direction = trainer._install_dp_anchor_direction(context, release.update)
    report = trainer._complete_period_anchor_controller_step(
        release, learning_rate_used=0.1
    )
    assert direction["additional_private_query"] is False
    assert direction["coefficient_unit_weight_l2"] == pytest.approx(1.0)
    assert direction["model_space_rms_after_rescaling"] == pytest.approx(1.0)
    assert direction["trainable_dimension"] == anchor_parameter.numel()
    trainer._apply_seed_mixture_direction(
        trainer._active_anchor_direction["seeds"],
        trainer._active_anchor_direction["weights"],
        1.0,
    )
    assert anchor_parameter.square().mean().sqrt().item() == pytest.approx(
        1.0, rel=2e-6
    )
    with torch.no_grad():
        anchor_parameter.zero_()
    assert report["signed_statistics_available"] is False
    assert report["uses_unreleased_coefficients_for_decision"] is False
    assert trainer.dp_mechanism.non_private_oracle_override_count == 0

    trainer._active_period_start_c = 2.0
    trainer._active_period_start_eta = 0.1
    trainer.state.global_step = 1
    state = trainer._mechanism_state_for_artifact()
    period = state[trainer._PERIOD_STATE_KEY]
    assert period["version"] == 3
    assert len(period["anchor_direction"]["weights"]) == 3

    resumed = _trainer(mode="joint", live_source="signed_release_projected")
    resumed.args.zo_direction_period_length = 4
    resumed.args.zo_period_anchor_num_directions = 3
    resumed.args.oracle_ceta_visible_only_live = True
    resumed.args.oracle_ceta_save_raw_scales = False
    resumed.args.logging_mode = "dp_safe"
    resumed.args.privacy_rng_mode = "system"
    resumed.args.signed_slaclip_oracle_debug = False
    resumed.args.signed_oracle_enabled = False
    resumed.args.oracle_mse_training_controller = False
    resumed.args.oracle_mse_every_step_enabled = False
    resumed.named_parameters_to_optim = [("anchor", anchor_parameter)]
    resumed.state.global_step = 1
    resumed._restore_mechanism_state(state)
    assert resumed._active_anchor_direction == trainer._active_anchor_direction


def test_seed_mixture_replays_exactly() -> None:
    trainer = _trainer(enabled=False)
    parameter = torch.nn.Parameter(torch.zeros(7, dtype=torch.float32))
    trainer.named_parameters_to_optim = [("p", parameter)]
    seeds = (11, 29, 47)
    weights = (0.5, -0.5, 2 ** -0.5)
    expected = torch.zeros_like(parameter)
    for seed, weight in zip(seeds, weights):
        generator = torch.Generator(device=parameter.device).manual_seed(seed)
        expected.add_(
            torch.normal(
                0,
                1,
                size=parameter.size(),
                generator=generator,
                dtype=parameter.dtype,
            ),
            alpha=weight,
        )
    trainer._apply_seed_mixture_direction(seeds, weights, 0.25)
    torch.testing.assert_close(parameter, 0.25 * expected)
    trainer._apply_seed_mixture_direction(seeds, weights, -0.25)
    torch.testing.assert_close(parameter, torch.zeros_like(parameter), atol=1e-7, rtol=0)
