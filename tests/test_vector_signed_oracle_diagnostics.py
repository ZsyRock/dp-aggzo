import copy
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import opt.src.dp_trainer_aggzo as trainer_module
from dp_aggzo.mechanism import DPAggZOMechanism
from dp_aggzo.vector_signed_oracle_diagnostics import (
    compute_vector_signed_oracle_diagnostics,
)
from opt.src.dp_trainer_aggzo import OurTrainer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "opt") not in sys.path:
    sys.path.insert(0, str(ROOT / "opt"))
from run_dpaggzo import OurArguments, validate_dp_aggzo_args


def _mechanism(*, batch0=6.0, noise=0.0, seed=123):
    return DPAggZOMechanism(
        method="slaclip",
        clip_threshold=2.0,
        noise_multiplier=noise,
        expected_batch_size=batch0,
        num_bins=4,
        eta=0.2,
        beta=0.5,
        c_min=1e-8,
        c_max=1e12,
        sample_rate=0.25,
        vector_signed_slaclip_enabled=True,
        seed=seed,
    )


def _diagnostics(coefficients, *, batch0=6.0, noise=0.0, seed=123):
    mechanism = _mechanism(batch0=batch0, noise=noise, seed=seed)
    release = mechanism.release(coefficients)
    controller = release.vector_signed_slaclip_result
    assert controller is not None
    result = compute_vector_signed_oracle_diagnostics(
        coefficients,
        controller.candidate_thresholds,
        current_threshold=release.threshold_used,
        expected_batch_size=batch0,
        sample_rate=0.25,
        noise_multiplier=noise,
        controller=controller,
    )
    return mechanism, release, result


def test_mu_raw_uses_sum_over_b0_not_realized_mean():
    coefficients = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    _, _, result = _diagnostics(coefficients, batch0=4.0)
    candidate = float(result.candidate_thresholds[-1].item())
    direct = torch.clamp(coefficients[0], min=-candidate, max=candidate).sum() / 4.0
    realized_mean = torch.clamp(
        coefficients[0], min=-candidate, max=candidate
    ).mean()
    torch.testing.assert_close(result.mu_raw_b0[-1, 0], direct)
    assert not torch.isclose(result.mu_raw_b0[-1, 0], realized_mean)


def test_direct_cv_and_realized_mass_identities():
    coefficients = torch.tensor(
        [[-2.5, -0.25, 0.5], [0.5, 0.0, 1.5]], dtype=torch.float64
    )
    batch0 = 5.0
    _, _, result = _diagnostics(coefficients, batch0=batch0)
    norms = torch.linalg.vector_norm(coefficients, dim=0)
    candidates = result.candidate_thresholds
    excess = torch.clamp(candidates[:, None] - norms[None, :], min=0.0)
    e_b0 = excess.sum(dim=1) / batch0
    e2_b0 = excess.square().sum(dim=1) / batch0
    expected_direct = (
        (coefficients.shape[1] / batch0) * candidates.square()
        - 2.0 * candidates * e_b0
        + e2_b0
    )
    expected_cv = candidates.square() - 2.0 * candidates * e_b0 + e2_b0
    expected_difference = (
        1.0 - coefficients.shape[1] / batch0
    ) * candidates.square()
    torch.testing.assert_close(result.nu_direct_b0, expected_direct)
    torch.testing.assert_close(result.nu_cv_b0, expected_cv)
    torch.testing.assert_close(
        result.nu_cv_b0 - result.nu_direct_b0, expected_difference
    )
    torch.testing.assert_close(
        result.nu_identity_residual,
        torch.zeros_like(result.nu_identity_residual),
        atol=2e-15,
        rtol=0.0,
    )


def test_direct_and_cv_equal_when_realized_batch_equals_b0():
    coefficients = torch.randn(
        3, 5, generator=torch.Generator().manual_seed(7), dtype=torch.float64
    )
    _, _, result = _diagnostics(coefficients, batch0=5.0)
    torch.testing.assert_close(result.nu_direct_b0, result.nu_cv_b0)


def test_no_release_noise_rho_uses_cv_semantics_and_matches_no_noise_release():
    coefficients = torch.tensor(
        [[-2.0, -0.4, 0.1, 0.8]], dtype=torch.float64
    )
    batch0 = 6.0
    _, release, result = _diagnostics(coefficients, batch0=batch0, noise=0.0)
    controller = release.vector_signed_slaclip_result
    assert controller is not None
    expected_signal = (
        result.mu_raw_b0.square().sum(dim=1)
        - (0.75 / batch0) * result.nu_cv_b0
    )
    expected_future = expected_signal + (0.75 / batch0) * result.nu_cv_b0
    torch.testing.assert_close(result.signal_sq_no_release_noise, expected_signal)
    torch.testing.assert_close(result.future_q_no_release_noise, expected_future)
    torch.testing.assert_close(
        result.rho_no_release_noise_same_estimator,
        expected_signal / expected_future,
    )
    torch.testing.assert_close(result.mu_abs_error, torch.zeros_like(result.mu_abs_error))
    torch.testing.assert_close(
        result.nu_cv_abs_error,
        torch.zeros_like(result.nu_cv_abs_error),
        atol=2e-12,
        rtol=0.0,
    )


def test_reconstruction_noise_inflation_and_component_variances():
    coefficients = torch.tensor([[0.1, 0.4, 1.2]], dtype=torch.float64)
    batch0 = 5.0
    sigma = 0.7
    _, release, result = _diagnostics(
        coefficients, batch0=batch0, noise=sigma
    )
    alpha = result.candidate_thresholds / release.threshold_used
    tau = sigma * release.threshold_used / batch0
    torch.testing.assert_close(
        result.v_mu_dp, tau**2 * (3.0 * alpha - 2.0 * alpha.square())
    )
    torch.testing.assert_close(
        result.v_future_direct, tau**2 * alpha.square()
    )
    torch.testing.assert_close(
        result.reconstruction_dp_noise_inflation, 3.0 / alpha - 2.0
    )


def test_live_float32_right_boundary_accepts_dtype_roundoff():
    coefficients = torch.tensor([[-0.7, 0.2, 1.1]], dtype=torch.float32)
    mechanism = _mechanism(batch0=4.0, noise=0.0)
    release = mechanism.release(coefficients)
    controller = release.vector_signed_slaclip_result
    assert controller is not None
    right_boundary = float(controller.candidate_thresholds[-1].item())

    result = compute_vector_signed_oracle_diagnostics(
        coefficients,
        controller.candidate_thresholds,
        current_threshold=right_boundary - 1e-7,
        expected_batch_size=mechanism.expected_batch_size,
        sample_rate=mechanism.sample_rate,
        noise_multiplier=mechanism.noise_multiplier,
        controller=controller,
    )

    assert result.candidate_thresholds[-1].item() == right_boundary


def test_diagnostics_do_not_modify_live_controller_or_mechanism():
    coefficients = torch.tensor(
        [[-2.0, -0.4, 0.1, 0.5, 1.2, 3.0]], dtype=torch.float64
    )
    mechanism = _mechanism(noise=0.4, seed=9123)
    release = mechanism.release(coefficients)
    controller = release.vector_signed_slaclip_result
    assert controller is not None
    selected_before = (controller.selected_index, controller.selected_next_c)
    state_before = copy.deepcopy(mechanism.state_dict())
    compute_vector_signed_oracle_diagnostics(
        coefficients,
        controller.candidate_thresholds,
        current_threshold=release.threshold_used,
        expected_batch_size=mechanism.expected_batch_size,
        sample_rate=mechanism.sample_rate,
        noise_multiplier=mechanism.noise_multiplier,
        controller=controller,
    )
    assert (controller.selected_index, controller.selected_next_c) == selected_before
    state_after = mechanism.state_dict()
    assert torch.equal(
        state_before["update_generator_state"], state_after["update_generator_state"]
    )
    assert torch.equal(
        state_before["slack_generator_state"], state_after["slack_generator_state"]
    )
    assert mechanism.clip_threshold == release.threshold_next


class _FakePrivacyTracker:
    def __init__(self):
        self.steps = 1

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        self.steps = int(state["steps"])


def _tiny_vector_trainer(tmp_path: Path):
    trainer = OurTrainer.__new__(OurTrainer)
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.25)
    trainer.args = SimpleNamespace(
        device=torch.device("cpu"),
        output_dir=str(tmp_path),
        dp_sample_rate=0.25,
        vector_signed_slaclip_oracle_loss_repeats=8,
        vector_signed_slaclip_oracle_seed=20260818,
        weight_decay=0.0,
    )
    trainer.state = SimpleNamespace(global_step=0, max_steps=3, epoch=0.0)
    trainer.control = SimpleNamespace(flag="unchanged")
    trainer.optimizer = None
    trainer.lr_scheduler = None
    trainer.scaler = None
    trainer.dp_mechanism = _mechanism(batch0=4.0, noise=0.5, seed=91)
    trainer.privacy_tracker = _FakePrivacyTracker()
    trainer.named_parameters_to_optim = list(model.named_parameters())

    def loss_for_batches(self, current_model, batches):
        target = float(batches[0]["target"].reshape(()).item())
        return float((current_model.weight.reshape(()) - target).square().item())

    trainer._oracle_probe_loss_for_batches = types.MethodType(
        loss_for_batches, trainer
    )
    return trainer, model


def test_n1_loss_surface_uses_one_eta_all_candidates_and_restores_state(
    tmp_path, monkeypatch
):
    trainer, model = _tiny_vector_trainer(tmp_path)
    coefficients = torch.tensor([[-1.0, -0.2, 0.4]], dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)
    controller = release.vector_signed_slaclip_result
    assert controller is not None
    captured = {}
    original_surface = trainer_module.run_c_eta_loss_surface

    def recording_surface(*args, **kwargs):
        captured.update(kwargs)
        return original_surface(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "run_c_eta_loss_surface", recording_surface)
    parameter_before = model.weight.detach().clone()
    rng_before = torch.random.get_rng_state().clone()
    mechanism_before = copy.deepcopy(trainer.dp_mechanism.state_dict())
    privacy_before = copy.deepcopy(trainer.privacy_tracker.state_dict())
    trainer_state_before = copy.deepcopy(trainer.state.__dict__)

    summary = trainer._run_vector_signed_slaclip_oracle_debug(
        model,
        coefficients,
        [777],
        release,
        {"target": torch.tensor(0.1)},
        learning_rate=0.02,
    )

    assert tuple(captured["learning_rates"]) == (0.02,)
    assert tuple(captured["thresholds"]) == tuple(
        float(value)
        for value in controller.candidate_thresholds.to(torch.float64)
    )
    assert captured["use_paired_noise"] is True
    assert captured["antithetic"] is True
    assert captured["step_mode"] == "native_optimizer_step"
    assert captured["objective_name"] == "frozen_train_minibatch"
    assert captured["nonprivate_reference"] is None
    torch.testing.assert_close(model.weight, parameter_before, rtol=0.0, atol=0.0)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert trainer._oracle_states_equal(
        trainer.dp_mechanism.state_dict(), mechanism_before
    )
    assert trainer.privacy_tracker.state_dict() == privacy_before
    assert trainer.state.__dict__ == trainer_state_before
    assert summary["restore_audit_passed"] is True

    output = tmp_path / "vector_signed_oracle_diagnostics.jsonl"
    rows = output.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    artifact = json.loads(rows[0])
    assert len(artifact["candidate_rows"]) == len(controller.candidate_thresholds)
    assert artifact["fixed_eta"] == 0.02
    assert artifact["loss_repeats"] == 8
    assert all(
        "one_step_loss_standard_error" in row
        for row in artifact["candidate_rows"]
    )


def _debug_args(tmp_path: Path) -> OurArguments:
    args = OurArguments(
        output_dir=str(tmp_path),
        trainer="zo",
        dpzero=True,
        dp_epsilon=2.0,
        dp_delta=1e-5,
        dp_sample_rate=0.064,
        dpzero_clip_threshold=10.0,
        n=1,
        method="slaclip",
        num_slack_bins=40,
        vector_signed_slaclip_enabled=True,
        vector_signed_slaclip_oracle_debug=True,
        logging_mode="diagnostic_non_private",
        privacy_rng_mode="reproducible_non_private",
        dp_noise_seed=20260818,
        sampler_seed=20260819,
        random_direction_seed=100,
        max_steps=3,
        dp_accounting_horizon_steps=1000,
        lr_scheduler_type="constant",
    )
    args._n_gpu = 1
    return args


def test_debug_validation_requires_nonprivate_logging_and_reproducible_rng(tmp_path):
    args = _debug_args(tmp_path)
    validate_dp_aggzo_args(args)

    wrong_logging = _debug_args(tmp_path)
    wrong_logging.logging_mode = "dp_safe"
    with pytest.raises(ValueError, match="diagnostic_non_private"):
        validate_dp_aggzo_args(wrong_logging)

    wrong_rng = _debug_args(tmp_path)
    wrong_rng.privacy_rng_mode = "system"
    wrong_rng.dp_noise_seed = None
    wrong_rng.sampler_seed = None
    with pytest.raises(ValueError, match="reproducible_non_private"):
        validate_dp_aggzo_args(wrong_rng)


@pytest.mark.parametrize("repeats", [0, 3])
def test_debug_validation_requires_positive_even_loss_repeats(tmp_path, repeats):
    args = _debug_args(tmp_path)
    args.vector_signed_slaclip_oracle_loss_repeats = repeats
    with pytest.raises(ValueError, match="positive and even"):
        validate_dp_aggzo_args(args)


def test_debug_disabled_and_cli_wiring_preserve_default_behavior():
    root = Path(__file__).resolve().parents[1]
    run_source = (root / "opt" / "run_dpaggzo.py").read_text(encoding="utf-8")
    trainer_source = (root / "opt" / "src" / "dp_trainer_aggzo.py").read_text(
        encoding="utf-8"
    )
    shell_source = (root / "opt" / "examples" / "dpaggzo.sh").read_text(
        encoding="utf-8"
    )
    assert "vector_signed_slaclip_oracle_debug: bool = False" in run_source
    assert "vector_signed_slaclip_oracle_loss_repeats: int = 8" in run_source
    assert "vector_signed_slaclip_oracle_seed: int = 20260818" in run_source
    assert "if bool(" in trainer_source
    assert '"vector_signed_slaclip_oracle_debug"' in trainer_source
    assert "VECTOR_SIGNED_SLACLIP_ORACLE_LOSS_REPEATS" in shell_source
    assert "VECTOR_SIGNED_SLACLIP_ORACLE_SEED" in shell_source
