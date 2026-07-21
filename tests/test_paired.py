import copy
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

import dp_aggzo.paired as paired_module
from dp_aggzo.paired import (
    ALLOWED_METHODS,
    PairConfigError,
    assert_pair_invariants,
    build_resolved_pair,
    load_and_resolve_pair,
    load_pair_config,
    run_resolved_pair,
    validate_method,
    write_resolved_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
DPZERO_CONFIG = ROOT / "configs" / "roberta" / "mnli_dpzero_n1.yaml"
DPAGGZO_CONFIG = ROOT / "configs" / "roberta" / "mnli_dpaggzo_n64.yaml"
ANALYSIS_CONFIG = ROOT / "configs" / "roberta" / "mnli_dpaggzo_n64_analysis.yaml"


@pytest.mark.parametrize(
    ("path", "base_algorithm", "num_directions"),
    [
        (DPZERO_CONFIG, "dpzero", 1),
        (DPAGGZO_CONFIG, "dpaggzo", 64),
    ],
)
def test_default_configs_expand_to_exactly_two_fair_arms(
    tmp_path, path, base_algorithm, num_directions
):
    pair = load_and_resolve_pair(path, ROOT, output_root=tmp_path)

    assert tuple(arm.method for arm in pair.arms) == ALLOWED_METHODS
    assert pair.shared_config["experiment"]["base_algorithm"] == base_algorithm
    assert pair.shared_config["zeroth_order"]["num_directions"] == num_directions
    assert pair.arms[0].shared_config == pair.arms[1].shared_config
    assert pair.arms[0].shared_env == pair.arms[1].shared_env
    assert pair.arms[0].env["METHOD"] == "baseline"
    assert pair.arms[1].env["METHOD"] == "slaclip"
    assert pair.shared_config["seeds"] == {
        "model_and_data": 42,
        "random_direction": 100,
        "sampler": None,
        "dp_noise": None,
    }
    assert pair.shared_config["runtime"]["cuda_visible_devices"] == "inherit"
    assert "CUDA_VISIBLE_DEVICES" not in pair.shared_env
    assert pair.shared_env["DP_NOISE_SEED"] == ""
    assert pair.shared_env["SAMPLER_SEED"] == ""
    assert pair.shared_env["ADJACENCY"] == "add_remove"
    assert pair.shared_env["PRIVACY_RNG_MODE"] == "system"
    assert pair.shared_env["LOGGING_MODE"] == "dp_safe"
    assert pair.shared_env["DIAGNOSTIC_HIST_BINS"] == "32"
    assert pair.shared_env["NUM_SLACK_BINS"] == ""
    assert pair.shared_env["SLACLIP_ETA"] == "0.2"
    assert pair.shared_env["SLACLIP_BETA"] == "0.5"
    assert pair.shared_env["SLACLIP_C_MIN"] == "1e-06"
    assert pair.shared_env["SLACLIP_C_MAX"] == "1000000000000"
    assert pair.shared_env["NUM_SHOTS"] == "512"
    assert pair.shared_env["PYTHON_BIN"] == "python"
    assert pair.shared_env["RUN_TEST"] == "0"
    assert pair.shared_env["TRAINER"] == "standard"
    assert pair.shared_env["OPT"] == "sgd"
    assert pair.shared_env["LOAD_KERNELS"] == ""
    assert pair.per_arm_privacy_claim is True


def test_pair_id_and_hash_are_canonical_and_output_location_independent(tmp_path):
    first = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path / "one")
    second = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path / "two")

    assert first.config_hash == second.config_hash
    assert first.pair_id == second.pair_id
    assert len(first.config_hash) == 64
    assert first.pair_id.endswith(first.config_hash[:12])


def test_hash_changes_when_a_shared_parameter_changes(tmp_path):
    config = load_pair_config(DPZERO_CONFIG)
    original = build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path / "original")
    changed = copy.deepcopy(config)
    changed["training"]["learning_rate"] *= 2
    modified = build_resolved_pair(changed, DPZERO_CONFIG, ROOT, tmp_path / "changed")

    assert modified.config_hash != original.config_hash
    assert modified.pair_id != original.pair_id


def test_custom_initial_threshold_is_identical_in_both_arms(tmp_path):
    config = load_pair_config(DPAGGZO_CONFIG)
    config["dp"]["clip_threshold"] = 7.5
    pair = build_resolved_pair(config, DPAGGZO_CONFIG, ROOT, tmp_path)

    assert pair.shared_config["dp"]["clip_threshold"] == 7.5
    assert pair.shared_env["DPZERO_THRESHOLD"] == "7.5"
    assert pair.arms[0].env["DPZERO_THRESHOLD"] == "7.5"
    assert pair.arms[1].env["DPZERO_THRESHOLD"] == "7.5"


def test_cuda_visibility_can_be_explicit_or_inherited_from_scheduler(tmp_path):
    inherited = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    assert "CUDA_VISIBLE_DEVICES" not in inherited.shared_env

    config = load_pair_config(DPZERO_CONFIG)
    config["runtime"]["cuda_visible_devices"] = "2"
    explicit = build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path / "explicit")
    assert explicit.shared_env["CUDA_VISIBLE_DEVICES"] == "2"


@pytest.mark.parametrize(
    ("section", "key", "replacement"),
    [
        ("training", "learning_rate", 9.0e-5),
        ("dp", "epsilon", 6.0),
        ("seeds", "sampler", 87),
        ("seeds", "random_direction", 101),
    ],
)
def test_any_shared_training_dp_or_seed_difference_fails_fast(
    tmp_path, section, key, replacement
):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    changed_shared = copy.deepcopy(pair.arms[1].shared_config)
    changed_shared[section][key] = replacement
    tampered = replace(pair.arms[1], shared_config=changed_shared)

    with pytest.raises(PairConfigError, match="shared training/DP/seed"):
        assert_pair_invariants((pair.arms[0], tampered))


def test_shared_environment_override_fails_fast(tmp_path):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    changed_env = dict(pair.arms[1].shared_env)
    changed_env["LR"] = "123"
    tampered = replace(pair.arms[1], shared_env=changed_env)

    with pytest.raises(PairConfigError, match="shared launcher environment"):
        assert_pair_invariants((pair.arms[0], tampered))


def test_identically_tampered_shared_environments_still_fail_fast(tmp_path):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    changed = []
    for arm in pair.arms:
        changed_env = dict(arm.shared_env)
        changed_env["LR"] = "123"
        changed.append(replace(arm, shared_env=changed_env))

    with pytest.raises(PairConfigError, match="does not match shared configuration"):
        assert_pair_invariants(tuple(changed))


def test_arm_command_cannot_override_shared_parameters(tmp_path):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    tampered = replace(
        pair.arms[1],
        command=pair.arms[1].command + ("--learning_rate", "999"),
    )

    with pytest.raises(PairConfigError, match="shared_env"):
        assert_pair_invariants((pair.arms[0], tampered))


def test_output_paths_and_tags_are_isolated_by_method(tmp_path):
    pair = load_and_resolve_pair(DPAGGZO_CONFIG, ROOT, output_root=tmp_path)
    baseline, slaclip = pair.arms

    assert baseline.output_dir != slaclip.output_dir
    assert "baseline" in baseline.output_dir.parts
    assert "slaclip" in slaclip.output_dir.parts
    assert baseline.env["TAG"] != slaclip.env["TAG"]
    assert baseline.result_log != slaclip.result_log
    assert baseline.env["OUTPUT_DIR"] == str(baseline.output_dir)
    assert slaclip.env["OUTPUT_DIR"] == str(slaclip.output_dir)


def test_manifest_contains_complete_pair_and_single_shared_source(tmp_path):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    manifest_path = write_resolved_manifest(pair)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert payload["pair_id"] == pair.pair_id
    assert payload["config_hash"] == pair.config_hash
    assert payload["code_provenance"] == pair.code_provenance
    assert len(payload["code_provenance"]["runtime_source_sha256"]) == 64
    assert payload["code_provenance"]["runtime_source_file_count"] > 0
    assert payload["privacy"] == {
        "accounting_scope": "per_arm_training_update_and_slack_releases",
        "model_update_accounting_enabled": True,
        "contains_non_private_data": False,
        "joint_release_requires_composition": True,
        "training_event_artifact_claim_eligible": True,
        "whole_output_artifact_dp_status": "not_established",
        "evaluation_data_assumption": "public_required_not_verified",
    }
    assert payload["manifest_version"] == 2
    assert payload["methods"] == ["baseline", "slaclip"]
    assert [arm["method"] for arm in payload["arms"]] == ["baseline", "slaclip"]
    assert payload["shared_config"]["dp"] == pair.shared_config["dp"]
    assert payload["shared_config"]["slaclip"] == pair.shared_config["slaclip"]
    assert payload["shared_config"]["seeds"] == pair.shared_config["seeds"]
    assert payload["arms"][0]["output_dir"] != payload["arms"][1]["output_dir"]


def test_manifest_is_idempotent_but_never_rewrites_provenance(tmp_path):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    path = write_resolved_manifest(pair)
    original = path.read_bytes()

    assert write_resolved_manifest(pair) == path
    assert path.read_bytes() == original

    copied_source = tmp_path / "same_config_different_source.yaml"
    copied_source.write_text(
        DPZERO_CONFIG.read_text(encoding="utf-8"), encoding="utf-8"
    )
    collision = load_and_resolve_pair(copied_source, ROOT, output_root=tmp_path)
    assert collision.pair_id == pair.pair_id
    with pytest.raises(PairConfigError, match="differs; refusing to overwrite"):
        write_resolved_manifest(collision)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "alias",
    [
        "SlaClip-Q",
        "slaclip_q",
        "slaclipq",
        "sla-clip",
        "SlaClip",
        "BASELINE",
        "control",
    ],
)
def test_method_aliases_are_rejected(alias):
    with pytest.raises(PairConfigError, match="exactly"):
        validate_method(alias)


@pytest.mark.parametrize("method", ALLOWED_METHODS)
def test_only_exact_method_names_are_accepted(method):
    assert validate_method(method) == method


@pytest.mark.parametrize(
    "legacy_field",
    [
        "method",
        "methods",
        "arms",
        "variant",
        "slaclip_q",
        "use-sla-clip-q",
        "random_direction_and_dp_noise",
    ],
)
def test_legacy_method_fields_are_rejected(tmp_path, legacy_field):
    raw = yaml.safe_load(DPZERO_CONFIG.read_text(encoding="utf-8"))
    raw[legacy_field] = "SlaClip-Q"
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(PairConfigError, match="forbidden"):
        load_pair_config(path)


def test_duplicate_yaml_keys_are_rejected(tmp_path):
    text = DPZERO_CONFIG.read_text(encoding="utf-8")
    path = tmp_path / "duplicate.yaml"
    path.write_text(text + "\nname: duplicate\n", encoding="utf-8")

    with pytest.raises(PairConfigError, match="duplicate key"):
        load_pair_config(path)


def test_base_algorithm_and_direction_count_must_agree(tmp_path):
    config = load_pair_config(DPZERO_CONFIG)
    config["zeroth_order"]["num_directions"] = 64

    with pytest.raises(PairConfigError, match="DPZero requires"):
        build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path)


def test_only_canonical_slaclip_controller_and_add_remove_adjacency_are_allowed(
    tmp_path,
):
    config = load_pair_config(DPZERO_CONFIG)
    config["slaclip"]["beta"] = 0.4
    with pytest.raises(PairConfigError, match="beta must be 0.5"):
        build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path / "beta")

    config = load_pair_config(DPZERO_CONFIG)
    config["dp"]["adjacency"] = "replace_one"
    with pytest.raises(PairConfigError, match="adjacency"):
        build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path / "adjacency")

    config = load_pair_config(DPZERO_CONFIG)
    config["slaclip"]["c_max"] = config["dp"]["clip_threshold"] / 2
    with pytest.raises(PairConfigError, match="initial dp.clip_threshold"):
        build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path / "bounds")


def test_seeded_dp_noise_is_explicitly_non_private(tmp_path):
    config = load_pair_config(DPZERO_CONFIG)
    config["runtime"]["privacy_rng_mode"] = "reproducible_non_private"
    config["seeds"]["sampler"] = 42
    config["seeds"]["dp_noise"] = 31415

    pair = build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path)

    assert pair.per_arm_privacy_claim is False
    assert pair.shared_env["PRIVACY_RNG_MODE"] == "reproducible_non_private"
    assert pair.shared_env["DP_NOISE_SEED"] == "31415"
    assert pair.arms[0].shared_env == pair.arms[1].shared_env


@pytest.mark.parametrize(
    ("mode", "sampler_seed", "noise_seed", "message"),
    [
        ("system", None, 123, "dp_noise must be null"),
        ("system", 42, None, "sampler must be null"),
        ("reproducible_non_private", None, 123, "explicit seeds.sampler"),
        ("reproducible_non_private", 42, None, "explicit seeds.dp_noise"),
    ],
)
def test_privacy_rng_mode_and_dp_noise_seed_must_agree(
    tmp_path, mode, sampler_seed, noise_seed, message
):
    config = load_pair_config(DPZERO_CONFIG)
    config["runtime"]["privacy_rng_mode"] = mode
    config["seeds"]["sampler"] = sampler_seed
    config["seeds"]["dp_noise"] = noise_seed

    with pytest.raises(PairConfigError, match=message):
        build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path)


def test_diagnostic_logging_disables_privacy_claim(tmp_path):
    config = load_pair_config(DPZERO_CONFIG)
    config["runtime"]["logging_mode"] = "diagnostic_non_private"

    pair = build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path)

    assert pair.per_arm_privacy_claim is False
    assert pair.shared_env["LOGGING_MODE"] == "diagnostic_non_private"


def test_analysis_config_enables_exact_diagnostics_for_both_matched_arms(tmp_path):
    pair = load_and_resolve_pair(ANALYSIS_CONFIG, ROOT, output_root=tmp_path)
    payload = pair.to_manifest()

    assert [arm.method for arm in pair.arms] == ["baseline", "slaclip"]
    assert pair.shared_config["runtime"]["logging_mode"] == ("diagnostic_non_private")
    assert pair.shared_env["DIAGNOSTIC_HIST_BINS"] == "32"
    assert pair.per_arm_privacy_claim is False
    assert payload["privacy"]["model_update_accounting_enabled"] is True
    assert payload["privacy"]["contains_non_private_data"] is True
    assert payload["privacy"]["training_event_artifact_claim_eligible"] is False


def test_only_runs_selected_arm_through_subprocess(monkeypatch, tmp_path):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    calls = []

    def fake_run(argv, *, cwd, env, check):
        calls.append({"argv": argv, "cwd": cwd, "env": env, "check": check})
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(paired_module.subprocess, "run", fake_run)
    selected = run_resolved_pair(pair, only="slaclip")

    assert [arm.method for arm in selected] == ["slaclip"]
    assert len(calls) == 1
    assert calls[0]["argv"][0] == "bash"
    assert calls[0]["env"]["METHOD"] == "slaclip"
    assert calls[0]["env"]["LR"] == pair.shared_env["LR"]
    assert calls[0]["cwd"] == str(pair.arms[1].cwd)
    assert calls[0]["check"] is True


@pytest.mark.parametrize("existing_kind", ["output", "log"])
def test_existing_arm_artifacts_are_never_overwritten(
    monkeypatch, tmp_path, existing_kind
):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)
    arm = pair.arms[0]
    if existing_kind == "output":
        arm.output_dir.mkdir(parents=True)
    else:
        arm.result_log.parent.mkdir(parents=True)
        arm.result_log.write_text("prior run\n", encoding="utf-8")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("an existing arm must fail before subprocess.run")

    monkeypatch.setattr(paired_module.subprocess, "run", fail_if_called)
    with pytest.raises(PairConfigError, match="refusing to mix or overwrite"):
        paired_module.run_arm(arm)


def test_dry_run_never_starts_subprocess(monkeypatch, tmp_path):
    pair = load_and_resolve_pair(DPZERO_CONFIG, ROOT, output_root=tmp_path)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("subprocess.run must not be called during dry-run")

    monkeypatch.setattr(paired_module.subprocess, "run", fail_if_called)
    selected = run_resolved_pair(pair, dry_run=True)

    assert [arm.method for arm in selected] == ["baseline", "slaclip"]


def test_real_legacy_wrapper_smoke_uses_resolved_environment(tmp_path):
    config = load_pair_config(DPZERO_CONFIG)
    # /bin/true accepts the generated run_aggzo.py argv without importing models
    # or touching a dataset, so this exercises both legacy shell wrappers only.
    config["runtime"]["python_bin"] = "/bin/true"
    pair = build_resolved_pair(config, DPZERO_CONFIG, ROOT, tmp_path)

    selected = run_resolved_pair(pair, only="baseline")

    assert [arm.method for arm in selected] == ["baseline"]
    assert pair.arms[0].output_dir.parent.is_dir()
