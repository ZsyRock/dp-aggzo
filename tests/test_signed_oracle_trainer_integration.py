import inspect
import json
import random
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from dp_aggzo import DPAggZOMechanism
from dp_aggzo.oracle_artifacts import verify_snapshot
from dp_aggzo.runtime import PrivacyTracker
from opt.src.dp_trainer_aggzo import OurTrainer


class _FakeMechanism:
    def __init__(self):
        self.clip_threshold = 1.0
        self.expected_batch_size = 4.0
        self.noise_multiplier = 0.5
        self.value = 7

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = int(state["value"])


class _FakePrivacyTracker:
    def __init__(self):
        self.steps = 3

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        self.steps = int(state["steps"])


def _tiny_trainer(tmp_path: Path):
    trainer = OurTrainer.__new__(OurTrainer)
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.25)
    trainer.args = SimpleNamespace(
        device=torch.device("cpu"),
        world_size=1,
        output_dir=str(tmp_path),
        signed_oracle_output_dir=None,
        # Three bins produce non-binary boundaries (1/3, 2/3), exercising the
        # index-to-configured-grid mapping instead of fragile float-key lookup.
        signed_oracle_num_bins=3,
        signed_oracle_c_multipliers="0.5,1,2",
        signed_oracle_eta_multipliers="0.5,1,2",
        signed_oracle_num_noise_repeats=2,
        signed_oracle_eval_num_batches=1,
        signed_oracle_confirmatory_num_noise_repeats=2,
        signed_oracle_confirmatory_eval_num_batches=4,
        signed_oracle_confirmatory_seed=5678,
        signed_oracle_signed_release_repeats=2,
        signed_oracle_use_antithetic_noise=True,
        signed_oracle_use_paired_noise=True,
        signed_oracle_step_mode="plain_directional_step",
        signed_oracle_finite_difference_radii="0.01,0.02",
        signed_oracle_compute_quadratic_fit=False,
        signed_oracle_simulate_noiseless_bins=True,
        signed_oracle_simulate_noisy_release=True,
        signed_oracle_compute_iid_proxy=True,
        signed_oracle_cdf_projection=True,
        signed_oracle_save_raw_scales=False,
        signed_oracle_seed=1234,
        weight_decay=0.0,
        model_name="tiny-linear",
        task_name="synthetic",
        n=1,
        local_rank=-1,
        process_index=0,
        random_direction_seed=99,
        sampler_seed=100,
        dp_noise_seed=101,
    )
    trainer.state = SimpleNamespace(global_step=0, max_steps=1, epoch=0.0)
    trainer.control = SimpleNamespace(flag="unchanged")
    trainer.optimizer = None
    trainer.lr_scheduler = None
    trainer.scaler = None
    trainer.dp_mechanism = _FakeMechanism()
    trainer.privacy_tracker = _FakePrivacyTracker()
    trainer.dp_artifacts = None
    trainer.dp_privacy_contract = {"test": True}
    trainer.named_parameters_to_optim = list(model.named_parameters())

    def learning_rate(self):
        return 0.1

    def probe_batches(self):
        return [
            {"x": torch.tensor([[float(index)]])}
            for index in range(1, 6)
        ]

    def loss_for_batches(self, current_model, _batches):
        weight = current_model.weight.reshape(())
        return float((weight - 0.1).square().item())

    def model_saver(self, directory, _batch_sampler):
        torch.save(model.state_dict(), directory / "pytorch_model.bin")

    trainer._get_learning_rate = types.MethodType(learning_rate, trainer)
    trainer._signed_oracle_probe_batches = types.MethodType(probe_batches, trainer)
    trainer._oracle_probe_loss_for_batches = types.MethodType(
        loss_for_batches, trainer
    )
    trainer._oracle_model_saver = types.MethodType(model_saver, trainer)
    return trainer, model


def test_signed_oracle_probe_pool_reserves_sum_of_disjoint_segments():
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(
        signed_oracle_eval_num_batches=1,
        signed_oracle_confirmatory_eval_num_batches=4,
    )
    trainer.eval_dataset = object()
    trainer._signed_oracle_probe_batches_cache = None

    def eval_loader(self):
        return [
            {"input_ids": torch.tensor([[index]])}
            for index in range(5)
        ]

    trainer.get_eval_dataloader = types.MethodType(eval_loader, trainer)
    pool = trainer._signed_oracle_probe_batches()
    assert len(pool) == 5
    exploratory = pool[:1]
    confirmatory = pool[1:5]
    assert len(exploratory) == 1
    assert len(confirmatory) == 4
    assert int(exploratory[0]["input_ids"].item()) == 0
    assert [int(batch["input_ids"].item()) for batch in confirmatory] == [
        1,
        2,
        3,
        4,
    ]


def test_tiny_signed_oracle_snapshot_is_complete_and_side_effect_free(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DPAGGZO_RUN_ID", "synthetic-run")
    monkeypatch.setenv("DPAGGZO_TRAJECTORY_ID", "trajectory-7")
    monkeypatch.setenv("DPAGGZO_LANE", "7")
    trainer, model = _tiny_trainer(tmp_path)
    parameter_before = model.weight.detach().clone()
    rng_before = torch.random.get_rng_state().clone()
    privacy_steps_before = trainer.privacy_tracker.steps
    mechanism_before = trainer.dp_mechanism.state_dict()

    snapshot = trainer._run_signed_oracle_snapshot(
        model,
        {"input_ids": torch.tensor([[1], [2], [3], [4]])},
        torch.tensor([[0.2, 0.4, 0.7, 1.2]], dtype=torch.float32),
        [777],
        SimpleNamespace(generator=None),
    )

    assert verify_snapshot(snapshot)["ok"] is True
    torch.testing.assert_close(model.weight, parameter_before, rtol=0.0, atol=0.0)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert trainer.privacy_tracker.steps == privacy_steps_before
    assert trainer.dp_mechanism.state_dict() == mechanism_before
    assert not (snapshot / "analysis" / "raw_per_example_scales.pt").exists()

    report_path = snapshot / "analysis" / "signed_oracle_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["checkpoint_context"]["run_id"] == "synthetic-run"
    assert report["checkpoint_context"]["trajectory_id"] == "trajectory-7"
    assert report["checkpoint_context"]["lane"] == "7"
    assert report["checkpoint_context"]["normalization"] == (
        "sum clipped scales divided by public B0"
    )
    assert report["checkpoint_context"]["accountant_steps_before_and_after_diagnostic"] == 3
    assert report["restoration_audit"]["accountant_unchanged"] is True
    assert report["restoration_audit"]["global_rng_unchanged"] is True
    assert report["noisy_reconstruction"]["privacy_accountant_calls"] == 0
    assert report["noisy_reconstruction"]["reconstruction_level"] == (
        "conditional_fixed_batch_B0_joint_release"
    )
    assert report["selection_summary"]["empirical_joint_loss_optimum"] is not None
    required_methods = {
        "existing_baseline_pair",
        "previous_residual_MSE_optimum",
        "raw_exact_rho_fixed_optimum",
        "raw_exact_rho_iid_fixed_B_proxy_optimum",
        "noiseless_K_bin_rho_fixed_optimum",
        "noisy_signed_point_debiased_rho_optimum",
        "noisy_signed_conservative_LCB_rho_optimum",
        "empirical_one_step_loss_optimum",
    }
    method_rows = report["selection_summary"]["method_comparisons"]
    assert required_methods <= {row["method"] for row in method_rows}
    deterministic_methods = required_methods - {
        "noisy_signed_point_debiased_rho_optimum",
        "noisy_signed_conservative_LCB_rho_optimum",
    }
    assert all(
        row["primary_policy_evaluation"] is not None
        for row in method_rows
        if row["method"] in deterministic_methods
    )
    for row in method_rows:
        if row["method"] in required_methods - deterministic_methods:
            assert row["primary_policy_evaluation"] is not None or row[
                "selected_eta_summary"
            ]["valid_eta_count"] == 0
    assert report["selected_pair_counterfactuals"]["design"][
        "cartesian_product_evaluated"
    ] is False
    assert report["selected_pair_counterfactuals"]["design"][
        "function_calls_privacy_accountant"
    ] is False
    confirmatory = report["selected_pair_counterfactuals"][
        "confirmatory_design"
    ]
    assert confirmatory["streams_disjoint"] is True
    assert confirmatory["probe_segments_disjoint"] is True
    assert confirmatory["selection_surface_probe_batch_count"] == 1
    assert confirmatory["confirmatory_probe_batch_count"] == 4
    assert (
        confirmatory["selection_surface_probe_batches_sha256"]
        != confirmatory["confirmatory_probe_batches_sha256"]
    )
    assert (
        confirmatory["confirmatory_noise_seed"]
        != confirmatory["selection_surface_noise_seed"]
    )
    selected_pairs = report["selected_pair_counterfactuals"]
    assert selected_pairs["joint_best_pair"] is not None
    for row in method_rows:
        payload = row["primary_policy_evaluation"]
        if payload is None:
            continue
        assert payload["loss_regret_vs_full_C_eta_grid_optimum"] is None
        assert "not a shared objective" in payload[
            "loss_regret_vs_full_C_eta_grid_optimum_unavailable_reason"
        ]
        assert payload["mean_loss_regret_vs_joint_best_pair"] is not None
    assert report["checkpoint_context"]["raw_moment_candidate_count"] > report[
        "checkpoint_context"
    ]["sparse_loss_C_candidate_count"]
    boundaries = report["grid_boundary_diagnostics"]
    assert "joint_optimum_at_lower_boundary" in boundaries["loss_C_grid"]
    assert "joint_optimum_at_upper_boundary" in boundaries["eta_grid"]
    assert len(
        report["raw_exact"]["observation_window_sensitivity_raw_only"][
            "rows"
        ]
    ) == 1
    assert report["right_censoring"]["eta_optimized_one_step_loss"][
        "loss_regret_from_restriction"
    ] >= 0.0
    assert report["loss_surfaces"]["fixed_public_probe"][
        "plain_directional_step"
    ]["inputs"]["emulate_mechanism_dtype"] is True
    assert snapshot.parent.name == "oracle_checkpoints"
    assert snapshot.name.startswith("state-step-000000-signed-")

    for name in (
        "loss_surface_replicates.jsonl",
        "per_c_summary.jsonl",
        "signed_reconstruction.jsonl",
    ):
        path = snapshot / "analysis" / name
        assert path.exists() and path.stat().st_size > 0
        assert path.stat().st_mode & 0o077 == 0
        for line in path.read_text(encoding="utf-8").splitlines():
            json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-strict JSON constant: {value}")
            ))


def test_completed_pre_release_snapshot_is_reused_only_for_exact_identity(tmp_path):
    trainer, model = _tiny_trainer(tmp_path)
    inputs = {"input_ids": torch.tensor([[1], [2], [3], [4]])}
    coefficients = torch.tensor(
        [[0.2, 0.4, 0.7, 1.2]], dtype=torch.float32
    )
    seeds = [777]
    snapshot = trainer._run_signed_oracle_snapshot(
        model,
        inputs,
        coefficients,
        seeds,
        SimpleNamespace(generator=None),
    )
    created_at = snapshot.stat().st_mtime_ns

    def fail_if_recomputed(*_args, **_kwargs):
        raise AssertionError("a matching COMPLETE snapshot was recomputed")

    trainer._signed_oracle_loss_surface_reports = fail_if_recomputed
    reused = trainer._run_signed_oracle_snapshot(
        model,
        inputs,
        coefficients.clone(),
        list(seeds),
        SimpleNamespace(generator=None),
    )
    assert reused == snapshot
    assert snapshot.stat().st_mtime_ns == created_at
    verification = verify_snapshot(snapshot)
    identity = verification["metadata"]["resume_identity"]
    assert identity["coefficient_sha256"] == trainer._oracle_object_sha256(
        coefficients
    )
    assert identity["direction_seeds"] == seeds

    changed = coefficients.clone()
    changed[0, 0] += 0.01
    with pytest.raises(RuntimeError, match="mismatched keys=.*coefficient_sha256"):
        trainer._run_signed_oracle_snapshot(
            model,
            inputs,
            changed,
            seeds,
            SimpleNamespace(generator=None),
        )


def test_tiny_snapshot_exercises_both_surface_modes_and_direction_geometry(tmp_path):
    trainer, model = _tiny_trainer(tmp_path)
    trainer.args.signed_oracle_step_mode = "both"
    trainer.args.signed_oracle_compute_quadratic_fit = True

    snapshot = trainer._run_signed_oracle_snapshot(
        model,
        {"input_ids": torch.tensor([[1], [2], [3], [4]])},
        torch.tensor([[0.2, 0.4, 0.7, 1.2]], dtype=torch.float32),
        [777],
        SimpleNamespace(generator=None),
    )

    report = json.loads(
        (snapshot / "analysis" / "signed_oracle_report.json").read_text(
            encoding="utf-8"
        )
    )
    for objective in ("frozen_train_minibatch", "fixed_public_probe"):
        assert set(report["loss_surfaces"][objective]) == {
            "plain_directional_step",
            "native_optimizer_step",
        }
        geometry = report["direction_geometry"][objective]
        assert geometry["finite_difference"]["all_radii_invalid"] is False
        assert geometry["quadratic_fit"]["valid"] is True
        assert geometry["quadratic_fit"]["path_semantics"] == "psi(a)=L(theta-a*z)"


def test_signed_oracle_feature_gate_and_completed_step_resolution_are_pure():
    disabled = SimpleNamespace(
        signed_oracle_enabled=False,
        # These are deliberately malformed: disabled mode must return before
        # parsing and therefore cannot perturb the baseline path.
        signed_oracle_steps="not-an-integer",
        signed_oracle_checkpoint_fractions="not-a-float",
    )
    assert OurTrainer._signed_oracle_steps(disabled, 10) == ()
    assert OurTrainer._signed_oracle_should_run(disabled, 0, 10) is False

    enabled = SimpleNamespace(
        signed_oracle_enabled=True,
        signed_oracle_steps="1,3",
        signed_oracle_checkpoint_fractions="0,0.5",
    )
    assert OurTrainer._signed_oracle_steps(enabled, 6) == (0, 1, 3)
    assert OurTrainer._signed_oracle_should_run(enabled, 3, 6) is True
    assert OurTrainer._signed_oracle_should_run(enabled, 2, 6) is False


def test_training_hook_is_pre_release_and_empty_batches_only_record_skip():
    source = inspect.getsource(OurTrainer._inner_training_loop)
    scheduled = source.index("signed_oracle_scheduled =")
    resume_checkpoint = source.index(
        "self._signed_oracle_ensure_resume_checkpoint(", scheduled
    )
    snapshot_call = source.index("self._run_signed_oracle_snapshot(", scheduled)
    real_release = source.index("self.dp_mechanism.release(stacked_grads)", scheduled)
    accountant_step = source.index("self.privacy_tracker.step()", real_release)
    empty_guard = source.index("if empty_batch:", scheduled)
    skip_call = source.index("self._signed_oracle_record_skipped_state(", empty_guard)

    assert (
        scheduled
        < empty_guard
        < skip_call
        < resume_checkpoint
        < snapshot_call
        < real_release
    )
    assert real_release < accountant_step
    assert source.count("self._run_signed_oracle_snapshot(") == 1
    hook_block = source[scheduled:real_release]
    assert "if signed_oracle_scheduled:" in hook_block
    assert "else:" in hook_block
    assert "raw empirical moments are undefined" in hook_block


def test_signed_oracle_resume_checkpoint_is_saved_once_and_step_aligned(tmp_path):
    trainer, model = _tiny_trainer(tmp_path)
    trainer.state.global_step = 5
    trainer.args.should_save = True
    events = []

    class Artifacts:
        def __init__(self):
            self.step = 5

        def load_state(self):
            return {"global_step": self.step}

    trainer.dp_artifacts = Artifacts()

    def output_dir(self, trial=None):
        events.append(("resolve", trial))
        return str(tmp_path)

    def save_checkpoint(self, _model, trial, metrics=None):
        events.append(("save", int(self.state.global_step), trial, metrics))
        checkpoint = tmp_path / "checkpoint-5"
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / "trainer_state.json").write_text(
            json.dumps({"global_step": int(self.state.global_step)}),
            encoding="utf-8",
        )
        for filename in ("pytorch_model.bin", "rng_state.pth"):
            (checkpoint / filename).write_bytes(b"test")

    trainer._get_output_dir = types.MethodType(output_dir, trainer)
    trainer._save_checkpoint = types.MethodType(save_checkpoint, trainer)
    checkpoint = trainer._signed_oracle_ensure_resume_checkpoint(model, "trial")
    assert checkpoint == tmp_path / "checkpoint-5"
    assert events[-1] == ("save", 5, "trial", None)

    save_count = sum(event[0] == "save" for event in events)
    trainer._signed_oracle_ensure_resume_checkpoint(model, "trial")
    assert sum(event[0] == "save" for event in events) == save_count

    trainer.dp_artifacts.step = 4
    try:
        trainer._signed_oracle_ensure_resume_checkpoint(model, "trial")
    except RuntimeError as error:
        assert "DP runtime step mismatch" in str(error)
    else:
        raise AssertionError("mismatched DP runtime step was accepted")


def test_empty_batch_skip_record_is_strict_owner_only_json_and_no_runtime_step(
    tmp_path,
):
    trainer, _model = _tiny_trainer(tmp_path)
    trainer.args.signed_oracle_output_dir = str(tmp_path / "owner-analysis")
    privacy_before = trainer.privacy_tracker.steps
    mechanism_before = dict(trainer.dp_mechanism.state_dict())

    trainer._signed_oracle_record_skipped_state(
        state_step=4,
        reason="empty Poisson batch",
    )

    path = tmp_path / "owner-analysis" / "signed_oracle_skipped.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["state_step"] == 4
    assert row["mechanism_step_evaluated"] == 5
    assert row["reason"] == "empty Poisson batch"
    assert path.stat().st_mode & 0o077 == 0
    assert trainer.privacy_tracker.steps == privacy_before
    assert trainer.dp_mechanism.state_dict() == mechanism_before


def test_guard_restores_heterogeneous_module_modes_rng_and_runtime_state(tmp_path):
    del tmp_path  # The guard itself performs no filesystem writes.
    trainer = OurTrainer.__new__(OurTrainer)
    model = nn.Sequential(
        nn.Linear(2, 2),
        nn.BatchNorm1d(2),
        nn.Dropout(p=0.5),
    )
    model.train()
    model[2].eval()  # Deliberately heterogeneous submodule state.
    trainer.named_parameters_to_optim = list(model.named_parameters())
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
    trainer.lr_scheduler = torch.optim.lr_scheduler.StepLR(
        trainer.optimizer, step_size=1
    )
    trainer.scaler = None
    trainer.state = SimpleNamespace(
        global_step=2,
        max_steps=5,
        epoch=0.4,
        numpy_payload=np.array([1.0, np.nan]),
    )
    trainer.control = SimpleNamespace(flag="keep")
    trainer.dp_mechanism = _FakeMechanism()
    trainer.privacy_tracker = _FakePrivacyTracker()

    random.seed(71)
    np.random.seed(72)
    torch.manual_seed(73)
    frozen = trainer._signed_oracle_capture_guard_state(model)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(3.0)
        model[1].running_mean.add_(2.0)
    model.eval()
    trainer.optimizer.param_groups[0]["lr"] = 9.0
    trainer.lr_scheduler.last_epoch = 99
    trainer.state.global_step = 99
    trainer.control.flag = "changed"
    trainer.dp_mechanism.value = 100
    trainer.privacy_tracker.steps = 100
    random.random()
    np.random.rand()
    torch.rand(3)

    trainer._signed_oracle_restore_guard_state(model, frozen)
    audit = trainer._signed_oracle_guard_audit(model, frozen)

    assert all(audit.values()), audit
    assert model.training is True
    assert model[0].training is True
    assert model[1].training is True
    assert model[2].training is False
    assert audit["global_rng_unchanged"] is True


def test_snapshot_source_keeps_b_b0_lambda_and_projection_contracts_explicit():
    snapshot_source = inspect.getsource(OurTrainer._run_signed_oracle_snapshot)
    projected_source = inspect.getsource(OurTrainer._signed_oracle_projected_moments)

    assert "objectives_from_moments(" in snapshot_source
    assert "batch_size=realized_batch_size" in snapshot_source
    assert "objectives_from_fixed_b0_release_moments(" in snapshot_source
    assert "raw_linear_operator_for_simulation(" in snapshot_source
    assert "simulation, visible_c" in snapshot_source
    assert "total_mass=realized_batch_size / expected_batch_size" in snapshot_source
    assert "release[1 : 1 + num_bins] / lambda_t" in projected_source
    assert "release[1 + num_bins :] / lambda_t" in projected_source
    assert "no analytic unbiasedness" in projected_source


def test_strict_json_converter_maps_nonfinite_values_to_null():
    converted = OurTrainer._signed_oracle_jsonable(
        {
            "nan": float("nan"),
            "positive_infinity": torch.tensor(float("inf")),
            "negative_infinity": np.float64(float("-inf")),
            "finite": torch.tensor([1.0, 2.0]),
        }
    )
    assert converted == {
        "nan": None,
        "positive_infinity": None,
        "negative_infinity": None,
        "finite": [1.0, 2.0],
    }
    json.dumps(converted, allow_nan=False)


def test_k40_reconstruction_grid_is_separate_from_sparse_loss_grid(tmp_path):
    trainer, _model = _tiny_trainer(tmp_path)
    trainer.args.signed_oracle_num_bins = 40
    trainer.args.signed_oracle_c_multipliers = (
        "0.125,0.16666666666666666,0.25,0.3333333333333333,"
        "0.5,0.6666666666666666,1,1.5,2,3,4,6,8"
    )
    trainer.args.signed_oracle_loss_c_multipliers = (
        "0.0625,0.125,0.16666666666666666,0.25,"
        "0.3333333333333333,0.5,0.6666666666666666,"
        "1,1.5,2,3,4,6,8"
    )

    raw_grid, reconstruction_grid = trainer._signed_oracle_threshold_grids(10.0)
    loss_grid = trainer._signed_oracle_loss_thresholds(10.0)

    assert len(reconstruction_grid) == 40
    assert len(loss_grid) == 14
    assert len(raw_grid) > len(loss_grid)
    assert set(loss_grid) <= set(raw_grid)
    assert 0.25 in reconstruction_grid
    assert 0.25 not in loss_grid


def _baseline_trajectory_with_optional_disabled_oracle_gate(check_gate: bool):
    """Run the production release/account/update order on a tiny K=1 path."""

    mechanism = DPAggZOMechanism(
        method="baseline",
        clip_threshold=1.25,
        noise_multiplier=0.7,
        expected_batch_size=4.0,
        seed=20260729,
    )
    accountant = PrivacyTracker(
        noise_multiplier=0.7,
        sample_rate=0.25,
        delta=1e-5,
    )
    disabled = SimpleNamespace(
        signed_oracle_enabled=False,
        # Disabled mode must short-circuit before these malformed values are
        # parsed, exactly as the production training hook expects.
        signed_oracle_steps="invalid",
        signed_oracle_checkpoint_fractions="invalid",
    )
    coefficients = (
        torch.tensor([[-3.0, -0.2, 0.7, 2.0]], dtype=torch.float64),
        torch.tensor([[0.1, -0.4, 0.6]], dtype=torch.float64),
        torch.empty((1, 0), dtype=torch.float64),
        torch.tensor([[1.8, -2.2, 0.3, -0.9, 0.0]], dtype=torch.float64),
    )
    directions = (
        torch.tensor([0.2, -1.1, 0.7], dtype=torch.float64),
        torch.tensor([-0.8, 0.4, 1.3], dtype=torch.float64),
        torch.tensor([1.0, -0.5, 0.25], dtype=torch.float64),
        torch.tensor([-0.3, -0.9, 0.6], dtype=torch.float64),
    )
    learning_rate = 0.03
    parameters = torch.tensor([0.5, -0.25, 0.1], dtype=torch.float64)
    released_updates = []
    parameter_states = [parameters.clone()]
    update_rng_states = []
    release_metadata = []

    for state_step, (batch, direction) in enumerate(zip(coefficients, directions)):
        if check_gate:
            scheduled = OurTrainer._signed_oracle_should_run(
                disabled,
                state_step,
                len(coefficients),
            )
            assert scheduled is False

        # This is the order in _inner_training_loop: one joint mechanism
        # release, one accountant step, then the directional model update.
        release = mechanism.release(batch)
        accountant.step()
        parameters = parameters - learning_rate * release.update[0] * direction

        released_updates.append(release.update.detach().clone())
        parameter_states.append(parameters.clone())
        update_rng_states.append(
            mechanism.state_dict()["update_generator_state"].clone()
        )
        release_metadata.append(
            (release.threshold_used, release.threshold_next, release.noise_std)
        )

    return {
        "released_updates": torch.stack(released_updates),
        "parameter_states": torch.stack(parameter_states),
        "update_rng_states": torch.stack(update_rng_states),
        "release_metadata": tuple(release_metadata),
        "mechanism_state": mechanism.state_dict(),
        "accountant_state": accountant.state_dict(),
    }


def test_signed_oracle_disabled_preserves_baseline_trajectory_bitwise():
    """Disabled diagnostics cannot alter releases, accounting, or parameters."""

    global_rng_before = torch.random.get_rng_state().clone()
    legacy = _baseline_trajectory_with_optional_disabled_oracle_gate(False)
    assert torch.equal(torch.random.get_rng_state(), global_rng_before)
    feature_disabled = _baseline_trajectory_with_optional_disabled_oracle_gate(True)
    assert torch.equal(torch.random.get_rng_state(), global_rng_before)

    assert torch.equal(
        feature_disabled["released_updates"], legacy["released_updates"]
    )
    assert torch.equal(
        feature_disabled["parameter_states"], legacy["parameter_states"]
    )
    assert torch.equal(
        feature_disabled["update_rng_states"], legacy["update_rng_states"]
    )
    assert feature_disabled["release_metadata"] == legacy["release_metadata"]
    assert OurTrainer._oracle_states_equal(
        feature_disabled["mechanism_state"], legacy["mechanism_state"]
    )
    assert feature_disabled["accountant_state"] == legacy["accountant_state"]
    assert feature_disabled["accountant_state"]["steps"] == 4
