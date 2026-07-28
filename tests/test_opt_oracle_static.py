import ast
import json
import random
import sys
from copy import deepcopy
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "opt" / "run_dpaggzo.py"
TRAINER_PATH = ROOT / "opt" / "src" / "dp_trainer_aggzo.py"
SHELL_PATH = ROOT / "opt" / "examples" / "dpaggzo.sh"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_oracle_arguments_and_analysis_only_guards_are_exposed() -> None:
    source = _source(RUN_PATH)
    tree = ast.parse(source)
    arguments = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OurArguments"
    )
    fields = {
        node.target.id
        for node in arguments.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert {
        "oracle_mse_steps",
        "oracle_mse_noise_pairs",
        "oracle_mse_seed",
        "oracle_mse_probe_batches",
        "oracle_mse_c_min",
        "oracle_mse_c_max",
        "oracle_mse_save_final",
        "oracle_mse_primary_reference",
        "oracle_mse_snapshot_mode",
        "oracle_mse_training_controller",
        "oracle_mse_every_step_enabled",
        "oracle_mse_every_step_noise_pairs",
        "oracle_mse_every_step_probe_batches",
        "oracle_mse_every_step_probe_policy",
    } <= fields
    assert "oracle-MSE analysis exposes exact coefficients" in source
    assert "requires reproducible_non_private RNG mode" in source
    assert "0 <= step < max_steps" in source
    assert "if args.oracle_mse_c_min < 0:" in source
    assert "--oracle_mse_c_min must be non-negative" in source
    assert "NON-PRIVATE oracle controller" in source
    assert "every-step oracle-MSE shadow requires" in source


def test_oracle_training_selection_is_same_step_before_shadow_and_release() -> None:
    source = _source(TRAINER_PATH)
    selector = source.index("self._select_oracle_mse_training_threshold(stacked_grads)")
    every_step_shadow = source.index(
        "self._run_oracle_mse_every_step_shadow(", selector
    )
    strong_shadow = source.index("self._run_oracle_mse_snapshot(", every_step_shadow)
    release = source.index("self.dp_mechanism.release(stacked_grads)", strong_shadow)
    writer = source.index(
        "self._oracle_every_step_writer_instance().append(", release
    )
    assert selector < every_step_shadow < strong_shadow < release < writer
    assert "oracle-selected C was not used by the same-step release" in source
    assert "every-step shadow C_MSE does not match" in source
    assert "NON_PRIVATE_DATA_DEPENDENT_THRESHOLD_INVALIDATES_DP_CLAIM" in source


def test_shadow_runs_before_real_release_and_final_archive_precedes_best_load() -> None:
    source = _source(TRAINER_PATH)
    loop_call = source.index("self._run_oracle_mse_snapshot(")
    real_release = source.index("self.dp_mechanism.release(stacked_grads)", loop_call)
    assert loop_call < real_release

    method_start = source.index("def _run_oracle_mse_snapshot(")
    method_end = source.index("def _save_oracle_final_snapshot(", method_start)
    method = source[method_start:method_end]
    assert ".release(" not in method
    assert "self.privacy_tracker.step()" not in method
    assert "finally:" in method
    assert "failed to restore model parameters" in method
    assert "changed the privacy accountant" in method
    assert "changed the real DP mechanism state" in method

    final_archive = source.index("self._save_oracle_final_snapshot(", method_end)
    best_load = source.index("self._load_best_model()", final_archive)
    assert final_archive < best_load


def test_opt_shell_forwards_the_fixed_oracle_design() -> None:
    source = _source(SHELL_PATH)
    assert "ORACLE_MSE_STEPS=${ORACLE_MSE_STEPS:-}" in source
    assert '--oracle_mse_steps "$ORACLE_MSE_STEPS"' in source
    assert '--oracle_mse_noise_pairs "$ORACLE_MSE_NOISE_PAIRS"' in source
    assert '--oracle_mse_probe_batches "$ORACLE_MSE_PROBE_BATCHES"' in source
    assert '--oracle_mse_c_min "$ORACLE_MSE_C_MIN"' in source
    assert '--oracle_mse_primary_reference "$ORACLE_MSE_PRIMARY_REFERENCE"' in source
    assert '--oracle_mse_snapshot_mode "$ORACLE_MSE_SNAPSHOT_MODE"' in source
    assert "ORACLE_MSE_TRAINING_CONTROLLER=${ORACLE_MSE_TRAINING_CONTROLLER:-false}" in source
    assert 'PRIVACY_ARGS+=(--oracle_mse_training_controller)' in source
    assert "ORACLE_MSE_EVERY_STEP_ENABLED=${ORACLE_MSE_EVERY_STEP_ENABLED:-false}" in source
    assert '--oracle_mse_every_step_noise_pairs "$ORACLE_MSE_EVERY_STEP_NOISE_PAIRS"' in source
    assert '--oracle_mse_every_step_probe_batches "$ORACLE_MSE_EVERY_STEP_PROBE_BATCHES"' in source


def test_oracle_rng_snapshot_matches_pinned_transformers_resume_contract(
    tmp_path,
) -> None:
    sys.path.insert(0, str(ROOT / "opt"))
    from src.dp_trainer_aggzo import OurTrainer  # noqa: E402

    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(local_rank=-1, world_size=1, process_index=0)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()

    trainer._oracle_save_rng_state(tmp_path)

    saved = torch.load(tmp_path / "rng_state.pth")
    assert set(saved) >= {"python", "numpy", "cpu"}
    assert saved["python"] == python_state
    assert all(
        np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        for a, b in zip(saved["numpy"], numpy_state)
    )
    assert torch.equal(saved["cpu"], torch_state)
    if torch.cuda.is_available():
        assert isinstance(saved["cuda"], list)


def test_tiny_shadow_snapshot_is_state_neutral_and_verified(tmp_path) -> None:
    # Import from the OPT frontend only for this compact integration test.
    sys.path.insert(0, str(ROOT / "opt"))
    from src.dp_trainer_aggzo import OurTrainer  # noqa: E402

    class FakeMechanism:
        expected_batch_size = 2.0
        noise_multiplier = 0.5
        clip_threshold = 1.0

        def __init__(self):
            self.generator_state = torch.tensor([1, 2, 3], dtype=torch.uint8)

        def state_dict(self):
            return {
                "clip_threshold": self.clip_threshold,
                "generator_state": self.generator_state.clone(),
            }

    class FakePrivacy:
        steps = 0

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.25)
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(
        oracle_mse_noise_pairs=1,
        oracle_mse_seed=17,
        oracle_mse_c_min=1e-8,
        oracle_mse_c_max=None,
        oracle_mse_probe_batches=1,
        output_dir=str(tmp_path),
        weight_decay=0.1,
        device=torch.device("cpu"),
    )
    trainer.state = SimpleNamespace(global_step=0, max_steps=10)
    trainer.dp_mechanism = FakeMechanism()
    trainer.privacy_tracker = FakePrivacy()
    trainer.named_parameters_to_optim = list(model.named_parameters())
    trainer._oracle_probe_batches_cache = [{"probe": torch.tensor([1.0])}]
    trainer._get_learning_rate = MethodType(lambda self: 0.05, trainer)
    trainer._oracle_probe_batches = MethodType(
        lambda self: self._oracle_probe_batches_cache, trainer
    )
    trainer._oracle_probe_loss = MethodType(
        lambda self, active_model: float(
            (active_model.weight.detach().float().reshape(()) - 0.1).square().item()
        ),
        trainer,
    )
    trainer._oracle_snapshot_metadata = MethodType(
        lambda self, **kwargs: {
            "backend": "tiny-test",
            "state_step": kwargs["state_step"],
        },
        trainer,
    )

    def tiny_model_saver(self, model_directory, _batch_sampler):
        torch.save(model.state_dict(), model_directory / "pytorch_model.bin")

    trainer._oracle_model_saver = MethodType(tiny_model_saver, trainer)

    torch.manual_seed(991)
    np.random.seed(992)
    random.seed(993)
    torch_before = torch.random.get_rng_state().clone()
    numpy_before = np.random.get_state()
    python_before = random.getstate()
    weight_before = model.weight.detach().clone()
    mechanism_before = trainer.dp_mechanism.state_dict()

    snapshot = trainer._run_oracle_mse_snapshot(
        model,
        coefficients=torch.tensor([[2.0, -0.5]], dtype=torch.float32),
        random_seeds=[123],
        batch_sampler=SimpleNamespace(generator=torch.Generator().manual_seed(7)),
    )

    assert torch.equal(model.weight.detach(), weight_before)
    assert torch.equal(torch.random.get_rng_state(), torch_before)
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert all(
        np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        for a, b in zip(numpy_before, numpy_after)
    )
    assert trainer.privacy_tracker.steps == 0
    assert trainer._oracle_states_equal(
        trainer.dp_mechanism.state_dict(), mechanism_before
    )
    assert (snapshot / "COMPLETE").is_file()
    report = json.loads(
        (snapshot / "analysis" / "shadow_report.json").read_text(encoding="utf-8")
    )
    assert len(report["threshold_arms"]) == 5
    assert len(report["draw_rows"]) == 10
    assert report["checkpoint_context"]["state_step"] == 0
    assert report["references"]["decay_only"]["available"] is True
    assert report["references"]["decay_only"]["loss"] != report["references"][
        "no_update"
    ]["loss"]
    assert report["design"]["direction_weighted_parameter_error"]["available"] is True
    assert all(
        row[
            "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size"
        ]
        is not None
        for row in report["draw_rows"]
    )

    trainer.args.output_dir = str(tmp_path / "light")
    trainer.args.oracle_mse_snapshot_mode = "analysis_only"
    trainer.args.oracle_mse_primary_reference = "realized_batch_size"
    light_snapshot = trainer._run_oracle_mse_snapshot(
        model,
        coefficients=torch.tensor([[2.0, -0.5]], dtype=torch.float32),
        random_seeds=[123],
        batch_sampler=SimpleNamespace(generator=torch.Generator().manual_seed(7)),
    )
    assert not (light_snapshot / "model").exists()
    light_metadata = json.loads(
        (light_snapshot / "METADATA.json").read_text(encoding="utf-8")
    )
    assert light_metadata["model_payload_saved"] is False
    light_report = json.loads(
        (light_snapshot / "analysis" / "shadow_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert light_report["design"]["comparison_primary_reference"] == (
        "realized_batch_size"
    )
    assert all(
        row[
            "direction_weighted_parameter_squared_error_vs_unclipped_realized_batch_size"
        ]
        is not None
        for row in light_report["draw_rows"]
    )


def test_oracle_training_helper_selects_exact_realized_batch_c_without_rng_use() -> None:
    sys.path.insert(0, str(ROOT / "opt"))
    from src.dp_trainer_aggzo import OurTrainer  # noqa: E402

    class FakeMechanism:
        expected_batch_size = 1.0
        noise_multiplier = 1.0
        c_min = 0.1
        c_max = 10.0
        clip_threshold = 1.75
        non_private_oracle_override_count = 0

        def set_non_private_oracle_clip_threshold(self, threshold):
            self.clip_threshold = float(threshold)
            self.non_private_oracle_override_count += 1

    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(
        oracle_mse_training_controller=True,
        oracle_mse_c_min=0.1,
        oracle_mse_c_max=1.5,
    )
    trainer.dp_mechanism = FakeMechanism()
    coefficients = torch.tensor([[2.0]], dtype=torch.float32)
    torch.manual_seed(991)
    rng_before = torch.random.get_rng_state().clone()

    report = trainer._select_oracle_mse_training_threshold(coefficients)

    # J(C)=(C-2)^2+C^2 has exact global/constrained minimum C=1.
    assert report["C_before"] == 1.75
    assert report["C_oracle_global"] == pytest.approx(1.0)
    assert report["C_oracle_constrained"] == pytest.approx(1.0)
    assert report["C_used"] is None
    assert trainer.dp_mechanism.clip_threshold == pytest.approx(1.0)
    assert trainer.dp_mechanism.non_private_oracle_override_count == 1
    assert report["clipping_bias_squared"] == pytest.approx(1.0)
    assert report["noise_variance"] == pytest.approx(1.0)
    assert report["total_mse"] == pytest.approx(2.0)
    assert report["realized_batch_size"] == 1
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_every_step_shadow_is_state_neutral_and_matches_controller() -> None:
    sys.path.insert(0, str(ROOT / "opt"))
    from src.dp_trainer_aggzo import OurTrainer  # noqa: E402

    class FakeMechanism:
        expected_batch_size = 2.0
        noise_multiplier = 0.5
        c_min = 1e-6
        c_max = 10.0
        clip_threshold = 1.0
        non_private_oracle_override_count = 0

        def set_non_private_oracle_clip_threshold(self, threshold):
            self.clip_threshold = float(threshold)
            self.non_private_oracle_override_count += 1

        def state_dict(self):
            return {
                "clip_threshold": self.clip_threshold,
                "override_count": self.non_private_oracle_override_count,
            }

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.25)
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(
        oracle_mse_training_controller=True,
        oracle_mse_c_min=1e-6,
        oracle_mse_c_max=None,
        oracle_mse_every_step_noise_pairs=1,
        oracle_mse_every_step_probe_batches=1,
        oracle_mse_probe_batches=2,
        oracle_mse_seed=713,
        weight_decay=0.1,
        device=torch.device("cpu"),
    )
    trainer.state = SimpleNamespace(global_step=3)
    trainer.dp_mechanism = FakeMechanism()
    trainer.privacy_tracker = SimpleNamespace(steps=3)
    trainer.named_parameters_to_optim = list(model.named_parameters())
    trainer._oracle_probe_batches_cache = [
        {"probe": torch.tensor([1.0])},
        {"probe": torch.tensor([2.0])},
    ]
    trainer._get_learning_rate = MethodType(lambda self: 0.05, trainer)
    trainer._oracle_probe_loss_for_batches = MethodType(
        lambda self, active_model, batches: float(
            (
                active_model.weight.detach().float().reshape(())
                - 0.1 * float(batches[0]["probe"].reshape(()).item())
            )
            .square()
            .item()
        ),
        trainer,
    )

    coefficients = torch.tensor([[2.0, -0.5]], dtype=torch.float32)
    controller = trainer._select_oracle_mse_training_threshold(coefficients)
    mechanism_before = deepcopy(trainer.dp_mechanism.state_dict())
    weight_before = model.weight.detach().clone()
    torch.manual_seed(991)
    np.random.seed(992)
    random.seed(993)
    torch_before = torch.random.get_rng_state().clone()
    numpy_before = np.random.get_state()
    python_before = random.getstate()

    pending = trainer._run_oracle_mse_every_step_shadow(
        model,
        coefficients,
        random_seeds=[123],
        controller_step=controller,
    )

    shadow_c = pending["report"]["oracle"]["comparison_primary"]["threshold"]
    assert shadow_c == pytest.approx(controller["selected_threshold"])
    assert pending["probe_batch_count"] == 1
    # state_step=3 rotates a one-batch subset to pool index 1.
    assert pending["report"]["every_step_context"]["probe_subset_indices"] == [1]
    assert pending["raw_scalar_coefficients"].tolist() == [2.0, -0.5]
    assert torch.equal(model.weight.detach(), weight_before)
    assert trainer.dp_mechanism.state_dict() == mechanism_before
    assert trainer.privacy_tracker.steps == 3
    assert trainer.state.global_step == 3
    assert torch.equal(torch.random.get_rng_state(), torch_before)
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert all(
        np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        for a, b in zip(numpy_before, numpy_after)
    )


def test_every_step_probe_policy_supports_fixed_prefix_and_preserves_rotating_default() -> None:
    sys.path.insert(0, str(ROOT / "opt"))
    from src.dp_trainer_aggzo import OurTrainer  # noqa: E402

    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(
        oracle_mse_every_step_probe_batches=2,
        oracle_mse_every_step_probe_policy="fixed_prefix",
    )
    trainer._oracle_probe_batches_cache = [
        {"probe": torch.tensor([float(index)])} for index in range(4)
    ]

    _batches, fixed_indices_0 = trainer._oracle_every_step_probe_subset(0)
    _batches, fixed_indices_7 = trainer._oracle_every_step_probe_subset(7)
    assert fixed_indices_0 == [0, 1]
    assert fixed_indices_7 == [0, 1]

    trainer.args.oracle_mse_every_step_probe_policy = "rotating"
    _batches, rotating_indices = trainer._oracle_every_step_probe_subset(3)
    assert rotating_indices == [3, 0]

    # Old checkpoints/tests that predate the argument retain rotating behavior.
    del trainer.args.oracle_mse_every_step_probe_policy
    _batches, default_indices = trainer._oracle_every_step_probe_subset(2)
    assert default_indices == [2, 3]


def test_every_step_shadow_without_controller_keeps_fixed_training_threshold() -> None:
    sys.path.insert(0, str(ROOT / "opt"))
    from src.dp_trainer_aggzo import OurTrainer  # noqa: E402
    from dp_aggzo.oracle_every_step import summarize_shadow_report  # noqa: E402

    class FakeMechanism:
        expected_batch_size = 2.0
        noise_multiplier = 0.5
        c_min = 1e-6
        c_max = 100.0
        clip_threshold = 10.0
        non_private_oracle_override_count = 0

        def state_dict(self):
            return {
                "clip_threshold": self.clip_threshold,
                "override_count": self.non_private_oracle_override_count,
            }

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.25)
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(
        oracle_mse_training_controller=False,
        oracle_mse_c_min=1e-6,
        oracle_mse_c_max=None,
        oracle_mse_every_step_noise_pairs=1,
        oracle_mse_every_step_probe_batches=1,
        oracle_mse_every_step_probe_policy="fixed_prefix",
        oracle_mse_probe_batches=2,
        oracle_mse_seed=713,
        weight_decay=0.0,
        device=torch.device("cpu"),
    )
    trainer.state = SimpleNamespace(global_step=3)
    trainer.dp_mechanism = FakeMechanism()
    trainer.privacy_tracker = SimpleNamespace(steps=3)
    trainer.named_parameters_to_optim = list(model.named_parameters())
    trainer._oracle_probe_batches_cache = [
        {"probe": torch.tensor([1.0])},
        {"probe": torch.tensor([2.0])},
    ]
    trainer._get_learning_rate = MethodType(lambda self: 0.05, trainer)
    trainer._oracle_probe_loss_for_batches = MethodType(
        lambda self, active_model, batches: float(
            (
                active_model.weight.detach().float().reshape(())
                - 0.1 * float(batches[0]["probe"].reshape(()).item())
            )
            .square()
            .item()
        ),
        trainer,
    )

    coefficients = torch.tensor([[2.0, -0.5]], dtype=torch.float32)
    mechanism_before = deepcopy(trainer.dp_mechanism.state_dict())
    weight_before = model.weight.detach().clone()

    pending = trainer._run_oracle_mse_every_step_shadow(
        model,
        coefficients,
        random_seeds=[123],
        controller_step=None,
    )

    assert pending["controller_c_mse"] is None
    assert pending["diagnostic_c_mse"] > 0.0
    assert pending["report"]["every_step_context"]["probe_selection_policy"] == (
        "fixed_prefix"
    )
    assert pending["report"]["every_step_context"]["probe_subset_indices"] == [0]
    assert trainer.dp_mechanism.state_dict() == mechanism_before
    assert trainer.dp_mechanism.clip_threshold == 10.0
    assert torch.equal(model.weight.detach(), weight_before)
    assert trainer.privacy_tracker.steps == 3

    compact = summarize_shadow_report(
        pending["report"],
        state_step=3,
        probe_batch_count=1,
        controller_c_mse=None,
        training_threshold_used=trainer.dp_mechanism.clip_threshold,
        oracle_controller_enabled=False,
        probe_batches_sha256=pending["probe_batches_sha256"],
    )
    controller = compact["oracle_training_controller"]
    assert controller["enabled"] is False
    assert controller["target_exact_realized_batch_c_mse"] is None
    assert controller["threshold_used_by_same_mechanism_step"] == 10.0
    assert controller["threshold_matches_target"] is False


def test_direction_weighted_error_replays_actual_fixed_directions_without_rng_side_effect() -> None:
    sys.path.insert(0, str(ROOT / "opt"))
    from src.dp_trainer_aggzo import OurTrainer  # noqa: E402

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=False),
        torch.nn.Linear(2, 1, bias=False),
    )
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(device=torch.device("cpu"))
    trainer.named_parameters_to_optim = list(model.named_parameters())
    seeds = [101, 202]
    coefficient_error = torch.tensor([0.25, -0.5], dtype=torch.float64)

    expected = 0.0
    directions_by_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        directions_by_seed.append(
            [
                torch.normal(0, 1, size=parameter.shape, dtype=parameter.dtype)
                for parameter in model.parameters()
            ]
        )
    for parameter_index, _parameter in enumerate(model.parameters()):
        combined = sum(
            float(coefficient_error[index].to(torch.float32).item())
            * directions_by_seed[index][parameter_index].float()
            for index in range(len(seeds))
        )
        expected += float(combined.square().sum(dtype=torch.float64).item())

    torch.manual_seed(303)
    rng_before = torch.random.get_rng_state().clone()
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    actual = trainer._oracle_direction_weighted_error(coefficient_error, seeds)
    assert actual == pytest.approx(expected)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert all(
        torch.equal(parameter.detach(), before)
        for parameter, before in zip(model.parameters(), parameters_before)
    )


def test_early_stop_saves_explicit_partial_archive_and_mismatch_skips(tmp_path) -> None:
    sys.path.insert(0, str(ROOT / "opt"))
    from src.dp_trainer_aggzo import OurTrainer  # noqa: E402
    from dp_aggzo.oracle_artifacts import save_oracle_snapshot  # noqa: E402

    model = torch.nn.Linear(1, 1, bias=False)
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(
        oracle_mse_steps="0,2",
        oracle_mse_save_final=True,
        output_dir=str(tmp_path),
    )
    trainer.state = SimpleNamespace(global_step=3, max_steps=10)
    trainer.privacy_tracker = SimpleNamespace(steps=3)
    trainer._oracle_probe_batches_cache = None
    trainer._oracle_snapshot_metadata = MethodType(
        lambda self, **kwargs: {
            "backend": "partial-test",
            "state_step": kwargs["state_step"],
        },
        trainer,
    )

    def tiny_model_saver(self, model_directory, _batch_sampler):
        torch.save(model.state_dict(), model_directory / "pytorch_model.bin")

    trainer._oracle_model_saver = MethodType(tiny_model_saver, trainer)
    # A scheduled shadow at the same state uses a stage label, so the partial
    # trajectory archive must coexist rather than overwrite or collide with it.
    scheduled = save_oracle_snapshot(
        tmp_path,
        state_step=3,
        label="middle",
        state_semantics="theta_before_next_release",
    )
    snapshot = trainer._save_oracle_final_snapshot(
        model, SimpleNamespace(generator=None)
    )
    assert snapshot is not None
    assert snapshot.name == "state-step-000003-partial"
    metadata = json.loads(
        (snapshot / "METADATA.json").read_text(encoding="utf-8")
    )
    assert metadata["is_partial_trajectory"] is True
    assert metadata["training_completion_status"] == (
        "partial_global_step_below_configured_max_steps"
    )
    assert metadata["configured_max_steps"] == 10
    notes = json.loads(
        (snapshot / "analysis" / "checkpoint_notes.json").read_text(
            encoding="utf-8"
        )
    )
    assert notes["stage"] == "partial"
    assert notes["is_partial_trajectory"] is True
    assert scheduled.is_dir()

    # Re-entering finalization at the same partial state never overwrites the
    # immutable archive and, crucially, does not turn early stopping into a
    # training failure.
    assert trainer._save_oracle_final_snapshot(
        model, SimpleNamespace(generator=None)
    ) is None
    assert (snapshot / "COMPLETE").is_file()

    mismatch_dir = tmp_path / "mismatch"
    trainer.args.output_dir = str(mismatch_dir)
    trainer.privacy_tracker.steps = 2
    assert trainer._save_oracle_final_snapshot(
        model, SimpleNamespace(generator=None)
    ) is None
    assert not mismatch_dir.exists()
