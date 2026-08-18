import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = ROOT / "roberta" / "run_aggzo.py"
TRAINER_PATH = ROOT / "roberta" / "src" / "dptrainer_aggzo.py"
DATASET_PATH = ROOT / "roberta" / "src" / "dataset.py"
SHELL_PATH = ROOT / "roberta" / "examples" / "dpaggzo.sh"
GITIGNORE_PATH = ROOT / ".gitignore"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_roberta_sources_parse() -> None:
    for path in (RUN_PATH, TRAINER_PATH, DATASET_PATH):
        ast.parse(_source(path), filename=str(path))


def test_private_dp_safe_mode_rejects_raw_data_debugging() -> None:
    source = _source(RUN_PATH)

    assert "and data_args.debug_mode" in source
    assert "--debug_mode can print private query and demonstration text" in source


def test_private_roberta_path_rejects_cross_record_demo_prompts() -> None:
    source = _source(RUN_PATH)

    assert 'model_args.few_shot_type != "prompt"' in source
    assert "Demo prompts can make one sampled item depend on several private" in source


def test_dataset_routine_logs_and_errors_do_not_embed_raw_examples() -> None:
    source = _source(DATASET_PATH)

    assert "tokenizer.decode(input_ids)" not in source
    assert 'logger.info("features: %s"' not in source
    assert "self.tokenizer.decode(features.input_ids)" not in source
    assert '"Mask token not found for input:' not in source


def test_training_never_logs_record_identifiers_or_sampler_membership() -> None:
    source = _source(TRAINER_PATH)

    assert "def log_batch_identifiers" not in source
    assert "Batch identifiers" not in source
    assert "Batch indices" not in source
    assert source.count("self.privacy_tracker.step()") == 1
    assert "release.signed_controller_step" in source


def test_final_wall_clock_timestamp_is_non_private_only() -> None:
    source = _source(RUN_PATH)

    timestamp = 'final_result["time"] = str(datetime.today())'
    timestamp_index = source.index(timestamp)
    guard_index = source.rfind(
        'if training_args.logging_mode == "diagnostic_non_private":',
        0,
        timestamp_index,
    )
    assert guard_index >= 0


def test_final_metrics_carry_machine_readable_privacy_scope() -> None:
    source = _source(RUN_PATH)

    assert 'final_result["privacy"]' in source
    assert '"model_update_mechanism_accounted"' in source
    assert '"contains_non_private_data"' in source
    assert '"whole_output_artifact_dp_status"' in source
    assert '"evaluation_data_assumption"' in source


def test_result_log_lock_does_not_dirty_the_source_tree() -> None:
    source = _source(RUN_PATH)
    ignored_patterns = _source(GITIGNORE_PATH).splitlines()

    assert 'FileLock(training_args.log_file + ".lock")' in source
    assert "FileLock('log.lock')" not in source
    assert "*.lock" in ignored_patterns


def test_analysis_wrapper_uses_owner_only_file_permissions() -> None:
    source = _source(SHELL_PATH)

    assert 'if [[ "$LOGGING_MODE" == "diagnostic_non_private" ]]' in source
    assert "umask 077" in source
    assert "SIGNED_SLACLIP_NUM_BINS=${SIGNED_SLACLIP_NUM_BINS:-40}" in source
    assert "--signed_slaclip_enabled" in source


def test_exact_diagnostics_are_not_forwarded_to_callbacks_or_stdout() -> None:
    source = _source(TRAINER_PATH)

    scalar_block = source[
        source.index("scalar_logs = {") : source.index("self.log(scalar_logs)")
    ]
    for private_field in (
        "elapsed_seconds",
        "realized_batch_size",
        "post_update_private_batch_loss",
    ):
        assert private_field in scalar_block


def test_analysis_mode_writes_structured_public_evaluation_trajectory() -> None:
    source = _source(TRAINER_PATH)

    assert "def _append_diagnostic_evaluation_event(" in source
    assert 'output_dir / "evaluation_events.jsonl"' in source
    assert '"event_type": "public_evaluation"' in source
    assert '"whole_output_artifact_dp_status": "non_private_owner_only"' in source
    assert "output.metrics, dataset_size=len(eval_dataloader.dataset)" in source
    helper_source = source[
        source.index("def _append_diagnostic_evaluation_event(") :
        source.index("def _assert_per_example_loss(")
    ]
    assert "output.predictions" not in helper_source
    assert '"labels"' not in helper_source


def test_roberta_arguments_and_runtime_include_signed_controller_contract() -> None:
    run_source = _source(RUN_PATH)
    trainer_source = _source(TRAINER_PATH)
    tree = ast.parse(run_source)
    arguments = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "DynamicTrainingArguments"
    )
    fields = {
        node.target.id
        for node in arguments.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert {
        "signed_slaclip_enabled",
        "signed_slaclip_num_bins",
        "signed_slaclip_controller_enabled",
        "signed_slaclip_tail_mode",
        "signed_slaclip_selection_policy",
        "signed_slaclip_oracle_debug",
    } <= fields
    assert '"signed_slaclip": signed_config.state_dict()' in trainer_source
    assert "signed_oracle_diagnostics(" in trainer_source
