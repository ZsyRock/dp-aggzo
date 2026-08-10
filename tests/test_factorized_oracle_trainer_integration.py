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


def _args(enabled: bool = True, mode: str = "joint") -> SimpleNamespace:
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
        oracle_ceta_save_raw_scales=True,
        dpzero_clip_threshold=2.0,
        learning_rate=0.1,
        dp_sample_rate=0.5,
        privacy_rng_mode="reproducible_non_private",
    )


def _trainer(enabled: bool = True, mode: str = "joint") -> OurTrainer:
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = _args(enabled, mode)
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
