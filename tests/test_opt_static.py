import ast
from pathlib import Path
from typing import Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "opt" / "run_dpaggzo.py"
TRAINER_PATH = ROOT / "opt" / "src" / "dp_trainer_aggzo.py"
UTILS_PATH = ROOT / "opt" / "src" / "utils.py"
SHELL_PATH = ROOT / "opt" / "examples" / "dpaggzo.sh"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_opt_sources_parse() -> None:
    ast.parse(_source(RUN_PATH), filename=str(RUN_PATH))
    ast.parse(_source(TRAINER_PATH), filename=str(TRAINER_PATH))
    ast.parse(_source(UTILS_PATH), filename=str(UTILS_PATH))


def test_non_differentiable_private_objective_returns_per_example_losses() -> None:
    source = _source(TRAINER_PATH)

    assert "f1s, dtype=torch.float32" in source
    assert "np.mean(f1s)" not in source


def test_opt_arguments_expose_the_shared_dp_contract() -> None:
    tree = ast.parse(_source(RUN_PATH))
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
        "method",
        "expected_batch_size",
        "dp_accounting_horizon_steps",
        "accountant",
        "adjacency",
        "num_slack_bins",
        "slaclip_eta",
        "slaclip_beta",
        "slaclip_c_min",
        "slaclip_c_max",
        "logging_mode",
        "privacy_rng_mode",
        "dp_noise_seed",
        "random_direction_seed",
        "sampler_seed",
        "signed_slaclip_enabled",
        "signed_slaclip_num_bins",
        "signed_slaclip_controller_enabled",
        "signed_slaclip_tail_mode",
        "signed_slaclip_selection_policy",
        "signed_slaclip_oracle_debug",
        "oracle_ceta_selection_policy",
        "oracle_ceta_factorized_c_factor",
        "oracle_ceta_factorized_eta_factor",
        "oracle_ceta_factorized_deadband",
        "oracle_ceta_factorized_anchor_tolerance",
    } <= fields

    validation = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_dp_aggzo_args"
    )
    validation_source = ast.get_source_segment(_source(RUN_PATH), validation)
    assert 'args.method not in {"baseline", "slaclip"}' in validation_source
    assert ".lower(" not in validation_source
    assert (
        "--sampler_seed is forbidden with --privacy_rng_mode system"
        in validation_source
    )
    assert "--dp_noise_seed and --sampler_seed" in validation_source
    assert "--slaclip_beta must be exactly 0.5" in validation_source
    assert "Only --adjacency add_remove is currently supported" in validation_source
    assert (
        "args.dpzero and args.dp_epsilon > 0 and args.linear_probing"
        in validation_source
    )
    assert (
        "resolve_dp_accounting_horizon_steps("
        in validation_source
    )


def test_dp_accounting_horizon_resolution_and_validation() -> None:
    source = _source(RUN_PATH)
    tree = ast.parse(source, filename=str(RUN_PATH))
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "resolve_dp_accounting_horizon_steps"
    )
    module = ast.Module(body=[helper], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"Optional": Optional}
    exec(compile(module, str(RUN_PATH), "exec"), namespace)
    resolve = namespace["resolve_dp_accounting_horizon_steps"]

    assert resolve(100, None) == 100
    assert resolve(100, 0) == 100
    assert resolve(100, 100) == 100
    assert resolve(100, 250) == 250

    for invalid in (True, 1.5, "100"):
        with pytest.raises(TypeError):
            resolve(100, invalid)
    with pytest.raises(ValueError, match="non-negative"):
        resolve(100, -1)
    with pytest.raises(ValueError, match="must be >="):
        resolve(100, 99)


def test_opt_trainer_uses_the_shared_release_and_independent_rngs() -> None:
    source = _source(TRAINER_PATH)

    assert "DPAggZOMechanism" in source
    assert "direction_seeds(" in source
    assert "make_noise_generators(" in source
    assert "self.dp_mechanism.release(\n                        stacked_grads," in source
    assert "include_signed_auxiliary=not anchor_step" in source
    assert "self.privacy_tracker.step()" in source
    assert "sampler_seed = secrets.randbits(63)" in source
    assert "_DistributedPoissonSamplerWithEmptyBatches" in source
    assert "torch.distributions.Laplace" not in source
    assert "target_epsilon=self.args.dp_epsilon* 0.95" not in source
    assert "empty batch, skip" not in source
    assert source.count("self.privacy_tracker.step()") == 1
    assert "release.signed_controller_step" in source
    assert "signed_oracle_diagnostics(" in source


def test_system_rng_state_is_redacted_and_refreshed_on_restore() -> None:
    source = _source(TRAINER_PATH)

    assert "state.pop(key, None)" in source
    assert "mechanism_state[key] = fresh_state[key]" in source
    assert "system-mode DP state must not contain persisted noise RNG state" in source
    assert "mechanism_state=self._mechanism_state_for_artifact()" in source


def test_resume_state_is_bound_to_contract_and_checked_before_metadata() -> None:
    source = _source(TRAINER_PATH)

    assert source.index("saved_state = self.dp_artifacts.load_state()") < source.index(
        "self.dp_artifacts.write_metadata(metadata)"
    )
    assert "self.dp_privacy_contract = {" in source
    for field in (
        '"privacy_rng_mode"',
        '"logging_mode"',
        '"adjacency"',
        '"accountant"',
        '"method"',
        '"num_directions"',
        '"random_direction_seed"',
        '"sampler_seed"',
        '"dp_noise_seed"',
        '"sample_rate"',
        '"delta"',
        '"target_epsilon"',
        '"expected_batch_size"',
        '"noise_multiplier"',
        '"total_steps"',
        '"pair_id"',
        '"pair_config_hash"',
        '"run_id"',
        '"signed_slaclip"',
    ):
        assert field in source
    assert "event_steps = self.dp_artifacts.event_steps()" in source
    assert 'saved_state.get("privacy_contract") != self.dp_privacy_contract' in source
    assert "event_steps[-1] > saved_step" in source
    assert "Cannot resume private training without dp_runtime_state.pt" in source
    assert "Refusing a fresh private run" in source
    assert '"event_type": "audit_gap_marker"' in source


def test_private_state_is_committed_before_events_and_logs() -> None:
    source = _source(TRAINER_PATH)
    start = source.index("if release is not None and self.dp_artifacts is not None:")
    block = source[start : source.index("del noisy_mean_grad", start)]

    assert "privacy_contract=self.dp_privacy_contract" in block
    assert block.index("self.dp_artifacts.save_state(") < block.index(
        "self.dp_artifacts.append_event(event)"
    )
    assert block.index("self.dp_artifacts.append_event(event)") < block.index(
        "self.log(scalar_logs)"
    )
    assert block.index("self.log(scalar_logs)") < block.index(
        "logger.info(str(scalar_logs))"
    )


def test_private_linear_probing_is_rejected_before_data_loading() -> None:
    source = _source(TRAINER_PATH)
    guard = source.index(
        "if args.linear_probing and args.dpzero and args.dp_epsilon > 0:"
    )
    data_loader = source.index("train_dataloader = self.get_train_dataloader()", guard)
    probing = source.index("if self.args.linear_probing:", guard)

    assert guard < data_loader < probing


def test_private_diagnostics_are_gated() -> None:
    source = _source(TRAINER_PATH)
    tree = ast.parse(source)
    diagnostic_blocks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.get_source_segment(source, node.test)
        == 'self.args.logging_mode == "diagnostic_non_private"'
    ]

    assert len(diagnostic_blocks) >= 3
    block_source = "\n".join(
        ast.get_source_segment(source, block) or "" for block in diagnostic_blocks
    )
    assert 'event["elapsed_seconds"]' in block_source
    assert 'event["realized_batch_size"]' in block_source
    assert 'event["non_private_diagnostics"]' in block_source
    assert 'event["post_update_private_batch_loss"]' in block_source
    assert 'event["diagnostic_schema_version"]' in block_source
    assert 'event["signed_slaclip_oracle_non_private"]' in block_source
    assert '"contains_non_private_data": (' in source
    assert '"whole_output_artifact_dp_status": "not_established"' in source
    assert "self.current_flos +=" in block_source
    assert source.count('event["elapsed_seconds"]') == 1
    assert source.count('event["realized_batch_size"]') == 1
    assert source.count('event["post_update_private_batch_loss"]') == 1
    assert '"post_update_private_batch_loss",' in source
    assert "Do not forward them to callbacks" in source
    assert 'metrics = {"train_steps": int(self.state.global_step)}' in source


def test_opt_launcher_separates_methods_and_preserves_outputs() -> None:
    source = _source(SHELL_PATH)

    assert "set -euo pipefail" in source
    assert "METHOD=${METHOD:-baseline}" in source
    assert "${METHOD}-" in source
    assert '--output_dir "$OUTPUT_DIR"' in source
    assert "--overwrite_output_dir" not in source
    assert '"$@"' in source
    assert 'if [[ "$LOGGING_MODE" == "diagnostic_non_private" ]]' in source
    assert "umask 077" in source
    assert "SIGNED_SLACLIP_NUM_BINS=${SIGNED_SLACLIP_NUM_BINS:-40}" in source
    assert "--signed_slaclip_enabled" in source
    assert "ORACLE_CETA_SELECTION_POLICY=${ORACLE_CETA_SELECTION_POLICY:-curve_optimum}" in source
    assert '--oracle_ceta_selection_policy "$ORACLE_CETA_SELECTION_POLICY"' in source


def test_only_release_only_ceta_can_be_labelled_as_a_private_artifact() -> None:
    source = _source(TRAINER_PATH)

    assert (
        '"clipping_threshold_and_learning_rate_selected_from_"\n'
        '                    "unreleased_prior_batch_coefficients"'
    ) in source
    assert source.count("and not self._oracle_ceta_is_release_only_private()") >= 3
    eligibility = source[
        source.index('"training_event_artifact_claim_eligible": (') :
        source.index('"whole_output_artifact_dp_status"', source.index(
            '"training_event_artifact_claim_eligible": ('
        ))
    ]
    assert "not self.args.oracle_ceta_enabled" in eligibility
    assert "or self._oracle_ceta_is_release_only_private()" in eligibility
    assert (
        "NON-PRIVATE ORACLE C/ETA CONTROLLER is enabled"
    ) in source
    assert "DP_RELEASE_ONLY_POSTPROCESSING" in source
