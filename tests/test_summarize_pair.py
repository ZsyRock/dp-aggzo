import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "summarize_pair.py"
SPEC = importlib.util.spec_from_file_location("summarize_pair", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
summarize_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summarize_module)


def _make_manifest(tmp_path, *, diagnostic=True):
    pair_id = "unit-pair-0123456789ab"
    config_hash = "0" * 64
    pair_root = tmp_path / pair_id
    pair_root.mkdir()
    arms = []
    for method in ("baseline", "slaclip"):
        output_dir = pair_root / method / "model_output"
        arms.append(
            {
                "method": method,
                "run_id": "{}-{}".format(pair_id, method),
                "pair_id": pair_id,
                "config_hash": config_hash,
                "output_dir": str(output_dir),
            }
        )
    manifest = {
        "manifest_version": 2,
        "pair_id": pair_id,
        "config_hash": config_hash,
        "methods": ["baseline", "slaclip"],
        "privacy": {
            "accounting_scope": "per_arm_training_update_and_slack_releases",
            "model_update_accounting_enabled": True,
            "contains_non_private_data": diagnostic,
            "training_event_artifact_claim_eligible": not diagnostic,
            "whole_output_artifact_dp_status": "not_established",
            "evaluation_data_assumption": "public_required_not_verified",
            "joint_release_requires_composition": True,
        },
        "shared_config": {
            "runtime": {
                "logging_mode": ("diagnostic_non_private" if diagnostic else "dp_safe"),
                "privacy_rng_mode": "system",
            },
            "training": {"steps": 2 if diagnostic else 1},
            "experiment": {"base_algorithm": "dpaggzo"},
            "zeroth_order": {"num_directions": 64},
        },
        "arms": arms,
    }
    manifest_path = pair_root / "resolved_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return pair_root, manifest


def _write_final_metrics(pair_root, manifest, method, accuracy, loss):
    output_dir = pair_root / method / "model_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": method,
        "baseline": "dpaggzo",
        "num_directions": 64,
        "pair_id": manifest["pair_id"],
        "pair_config_hash": manifest["config_hash"],
        "run_id": "{}-{}".format(manifest["pair_id"], method),
        "mnli_dev_accuracy": accuracy,
        "mnli_dev_loss": loss,
        "label": "kept but not subtracted",
        "privacy": {
            "model_update_mechanism_accounted": True,
            "accountant_scope": "per_arm_training_update_and_slack_releases",
            "epsilon_semantics": "cumulative_per_arm_at_final_mechanism_step",
            "accountant_steps": manifest["shared_config"]["training"]["steps"],
            "contains_non_private_data": manifest["privacy"][
                "contains_non_private_data"
            ],
            "training_event_artifact_claim_eligible": manifest["privacy"][
                "training_event_artifact_claim_eligible"
            ],
            "whole_output_artifact_dp_status": "not_established",
            "evaluation_data_assumption": "public_required_not_verified",
            "joint_pair_release_requires_composition": True,
        },
    }
    (output_dir / "final_metrics.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _diagnostic(step, method, epsilon, used, next_threshold, clipped_fraction):
    pair_id = "unit-pair-0123456789ab"
    return {
        "event_type": "training_mechanism_release",
        "step": step,
        "method": method,
        "pair_id": pair_id,
        "run_id": "{}-{}".format(pair_id, method),
        "max_steps": 2,
        "num_directions": 64,
        "accountant_steps": step,
        "model_update_mechanism_accounted": True,
        "contains_non_private_data": True,
        "training_event_artifact_claim_eligible": False,
        "whole_output_artifact_dp_status": "not_established",
        "accountant_scope": "per_arm_training_update_and_slack_releases",
        "epsilon_semantics": "cumulative_per_arm_through_mechanism_step",
        "diagnostic_schema_version": 1,
        "diagnostic_value_space": ("per_example_zeroth_order_directional_coefficients"),
        "epsilon": epsilon,
        "clip_threshold_used": used,
        "clip_threshold_next": next_threshold,
        "elapsed_seconds": step * 10,
        "realized_batch_size": 8,
        "post_update_private_batch_loss": 2.0 / step,
        "non_private_diagnostics": {
            "schema_version": 1,
            "privacy_status": "contains_exact_private_training_statistics",
            "realized_batch_size": 8,
            "exact_clipped_fraction": clipped_fraction,
            "coefficient_norm_summary": {"mean": used / 2.0, "std": 0.1},
            "per_example_coefficient_norms": [0.2, 0.4, 0.8],
        },
    }


def _write_events(pair_root, method, events):
    output_dir = pair_root / method / "model_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(event) + "\n" for event in events)
    (output_dir / "privacy_events.jsonl").write_text(text, encoding="utf-8")


def _write_complete_pair(pair_root, manifest, *, diagnostic=True):
    _write_final_metrics(pair_root, manifest, "baseline", 0.70, 1.2)
    _write_final_metrics(pair_root, manifest, "slaclip", 0.73, 1.0)
    if diagnostic:
        _write_events(
            pair_root,
            "baseline",
            [
                _diagnostic(1, "baseline", 0.8, 4.0, 4.0, 0.25),
                _diagnostic(2, "baseline", 1.2, 4.0, 4.0, 0.50),
            ],
        )
        _write_events(
            pair_root,
            "slaclip",
            [
                _diagnostic(1, "slaclip", 0.8, 4.0, 3.0, 0.25),
                _diagnostic(2, "slaclip", 1.2, 3.0, 2.5, 0.125),
            ],
        )
    else:
        for method in ("baseline", "slaclip"):
            _write_events(
                pair_root,
                method,
                [
                    {
                        "event_type": "training_mechanism_release",
                        "step": 1,
                        "method": method,
                        "pair_id": manifest["pair_id"],
                        "run_id": "{}-{}".format(manifest["pair_id"], method),
                        "max_steps": 1,
                        "num_directions": 64,
                        "accountant_steps": 1,
                        "model_update_mechanism_accounted": True,
                        "contains_non_private_data": False,
                        "training_event_artifact_claim_eligible": True,
                        "whole_output_artifact_dp_status": "not_established",
                        "accountant_scope": (
                            "per_arm_training_update_and_slack_releases"
                        ),
                        "epsilon_semantics": (
                            "cumulative_per_arm_through_mechanism_step"
                        ),
                        "epsilon": 0.8,
                        "clip_threshold_used": 4.0,
                        "clip_threshold_next": 4.0,
                    }
                ],
            )


def test_complete_pair_summarizes_metrics_privacy_and_non_private_series(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path, diagnostic=True)
    _write_complete_pair(pair_root, manifest)
    before = {
        path: path.read_bytes() for path in pair_root.rglob("*") if path.is_file()
    }

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "complete"
    assert report["missing_artifacts"] == []
    assert report["errors"] == []
    assert report["arms"]["baseline"]["final_metrics"]["mnli_dev_accuracy"] == 0.70
    assert report["slaclip_minus_baseline"]["definition"] == ("slaclip_minus_baseline")
    delta = report["slaclip_minus_baseline"]["numeric_final_metrics"]
    assert delta["mnli_dev_accuracy"] == pytest.approx(0.03)
    assert delta["mnli_dev_loss"] == pytest.approx(-0.2)
    assert "num_directions" not in delta
    assert "label" not in delta

    baseline = report["arms"]["baseline"]
    assert baseline["privacy_event_count"] == 2
    assert baseline["last_privacy_state"] == {
        "event_index": 2,
        "step": 2,
        "epsilon": 1.2,
        "clip_threshold_used": 4.0,
        "clip_threshold_next": 4.0,
    }
    diagnostics = baseline["diagnostics"]
    assert diagnostics["present"] is True
    assert diagnostics["classification"] == (
        "non_private_exact_training_statistics_for_analysis_only_not_a_dp_release"
    )
    clipped = diagnostics["scalar_series"]["exact_clipped_fraction"]
    assert clipped["count"] == 2
    assert clipped["mean"] == pytest.approx(0.375)
    assert not any(
        "per_example_coefficient_norms" in key for key in diagnostics["scalar_series"]
    )

    privacy = report["privacy"]
    assert privacy["model_update_accounting_enabled"] is True
    assert privacy["contains_non_private_data"] is True
    assert privacy["observed_audit_gap"] is False
    assert privacy["effective_training_event_artifact_claim_eligible"] is False
    assert privacy["non_private_diagnostics_are_dp_releases"] is False
    assert privacy["artifact_classification"] == (
        "contains_non_private_analysis_artifacts_not_eligible_for_dp_release"
    )
    after = {path: path.read_bytes() for path in before}
    assert after == before


def test_dp_safe_pair_does_not_invent_diagnostic_or_dp_claim(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path, diagnostic=False)
    _write_complete_pair(pair_root, manifest, diagnostic=False)

    report = summarize_module.summarize_pair(pair_root / "resolved_manifest.json")

    assert report["status"] == "complete"
    assert report["privacy"]["observed_non_private_diagnostics"] is False
    assert report["privacy"]["effective_training_event_artifact_claim_eligible"] is True
    assert report["privacy"]["whole_output_artifact_dp_status"] == ("not_established")
    assert report["privacy"]["artifact_classification"] == (
        "no_non_private_diagnostics_observed_whole_output_dp_not_established"
    )
    assert report["arms"]["slaclip"]["diagnostics"] == {
        "present": False,
        "classification": "none_observed",
        "non_private_event_count": 0,
        "first_step": None,
        "last_step": None,
        "scalar_series": {},
    }


def test_dp_safe_event_with_exact_batch_size_is_rejected(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path, diagnostic=False)
    _write_complete_pair(pair_root, manifest, diagnostic=False)
    events_path = pair_root / "baseline" / "model_output" / "privacy_events.jsonl"
    event = json.loads(events_path.read_text(encoding="utf-8"))
    event["realized_batch_size"] = 8
    _write_events(pair_root, "baseline", [event])

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "invalid"
    assert (
        report["privacy"]["effective_training_event_artifact_claim_eligible"] is False
    )
    assert "non-private diagnostic fields" in report["errors"][0]["message"]


def test_missing_files_are_reported_without_fabricating_delta(tmp_path):
    pair_root, _ = _make_manifest(tmp_path)

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "incomplete"
    assert report["errors"] == []
    assert len(report["missing_artifacts"]) == 4
    assert {
        (item["arm"], item["artifact"]) for item in report["missing_artifacts"]
    } == {
        ("baseline", "final_metrics.json"),
        ("baseline", "privacy_events.jsonl"),
        ("slaclip", "final_metrics.json"),
        ("slaclip", "privacy_events.jsonl"),
    }
    assert report["slaclip_minus_baseline"]["available"] is False
    assert report["arms"]["baseline"]["status"] == "incomplete"


def test_invalid_metric_identity_is_reported_and_excluded_from_delta(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path)
    _write_complete_pair(pair_root, manifest)
    metrics_path = pair_root / "slaclip" / "model_output" / "final_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["pair_id"] = "a-different-pair"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "invalid"
    assert report["arms"]["slaclip"]["status"] == "invalid"
    assert report["slaclip_minus_baseline"]["available"] is False
    assert "does not match" in report["errors"][0]["message"]


def test_duplicate_jsonl_key_is_rejected_without_eval(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path)
    _write_complete_pair(pair_root, manifest)
    events_path = pair_root / "baseline" / "model_output" / "privacy_events.jsonl"
    events_path.write_text(
        '{"step": 1, "method": "baseline", "method": "slaclip"}\n',
        encoding="utf-8",
    )

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "invalid"
    assert "duplicate JSON key" in report["errors"][0]["message"]
    assert "eval(" not in SCRIPT.read_text(encoding="utf-8")


def test_unaccounted_training_event_is_rejected(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path)
    _write_complete_pair(pair_root, manifest)
    events_path = pair_root / "baseline" / "model_output" / "privacy_events.jsonl"
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    events[0]["model_update_mechanism_accounted"] = False
    _write_events(pair_root, "baseline", events)

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "invalid"
    assert (
        report["privacy"]["effective_training_event_artifact_claim_eligible"] is False
    )
    assert "was not accounted" in report["errors"][0]["message"]


def test_truncated_ledger_cannot_match_completed_final_metrics(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path)
    _write_complete_pair(pair_root, manifest)
    events_path = pair_root / "baseline" / "model_output" / "privacy_events.jsonl"
    first_event = events_path.read_text(encoding="utf-8").splitlines()[0]
    events_path.write_text(first_event + "\n", encoding="utf-8")

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "invalid"
    assert "requires a final training event" in report["errors"][0]["message"]


def test_step_jump_without_audit_gap_marker_is_rejected(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path)
    _write_complete_pair(pair_root, manifest)
    events_path = pair_root / "baseline" / "model_output" / "privacy_events.jsonl"
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    events[0]["step"] = 0
    events[0]["accountant_steps"] = 0
    _write_events(pair_root, "baseline", events[1:])

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "invalid"
    assert "skips a step without an audit-gap marker" in report["errors"][0]["message"]


def test_diagnostic_mode_requires_exact_statistics_on_every_release(tmp_path):
    pair_root, manifest = _make_manifest(tmp_path)
    _write_complete_pair(pair_root, manifest)
    events_path = pair_root / "baseline" / "model_output" / "privacy_events.jsonl"
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    events[0].pop("non_private_diagnostics")
    _write_events(pair_root, "baseline", events)

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "invalid"
    assert "lacks its exact diagnostic object" in report["errors"][0]["message"]


@pytest.mark.parametrize(
    ("field", "value"),
    [("baseline", "dpzero"), ("num_directions", 1)],
)
def test_final_metric_scientific_identity_must_match_manifest(tmp_path, field, value):
    pair_root, manifest = _make_manifest(tmp_path)
    _write_complete_pair(pair_root, manifest)
    metrics_path = pair_root / "baseline" / "model_output" / "final_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics[field] = value
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    report = summarize_module.summarize_pair(pair_root)

    assert report["status"] == "invalid"
    assert "does not match" in report["errors"][0]["message"]


def test_version_one_manifest_is_rejected_clearly(tmp_path):
    pair_root, _ = _make_manifest(tmp_path)
    manifest_path = pair_root / "resolved_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["manifest_version"] = 1
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(summarize_module.SummaryError, match="manifest_version 2"):
        summarize_module.summarize_pair(pair_root)


def test_cli_prints_machine_readable_incomplete_report_and_returns_two(tmp_path):
    pair_root, _ = _make_manifest(tmp_path)

    completed = subprocess.run(
        [sys.executable, str(SCRIPT), str(pair_root)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["status"] == "incomplete"
    assert len(report["missing_artifacts"]) == 4
