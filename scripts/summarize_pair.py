#!/usr/bin/env python3
"""Read-only summarizer for a resolved baseline/SlaClip experiment pair.

The input is a ``resolved_manifest.json`` with ``manifest_version == 2``.
Training artifacts are discovered from the immutable pair layout next to the
manifest, rather than by following arbitrary paths embedded in the manifest.
The script writes nothing: its only output is a JSON document on stdout.

Exact diagnostic statistics are intentionally labelled as non-private
analysis artifacts.  Their presence makes the analyzed artifact set
ineligible for a DP release even when the model-update mechanism was DP
accounted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

METHODS: Tuple[str, str] = ("baseline", "slaclip")
SUMMARY_VERSION = 1
_FINAL_METRIC_METADATA = {
    "method",
    "baseline",
    "num_directions",
    "pair_id",
    "pair_config_hash",
    "run_id",
    "privacy",
}
_NON_PRIVATE_EVENT_FIELDS = {
    "diagnostic_schema_version",
    "diagnostic_value_space",
    "elapsed_seconds",
    "non_private_diagnostics",
    "post_update_private_batch_loss",
    "realized_batch_size",
}
_DIAGNOSTIC_EVENT_SCALARS = (
    "elapsed_seconds",
    "realized_batch_size",
    "post_update_private_batch_loss",
)


class SummaryError(ValueError):
    """Raised when an input cannot be analyzed without ambiguity."""


def _unique_object(pairs: Iterable[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SummaryError("duplicate JSON key {!r}".format(key))
        result[key] = value
    return result


def _reject_nonstandard_constant(value: str) -> Any:
    raise SummaryError("non-finite JSON number {!r} is forbidden".format(value))


def _loads_json(text: str, label: str) -> Any:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonstandard_constant,
        )
    except (json.JSONDecodeError, SummaryError) as exc:
        raise SummaryError("{} is not strict JSON: {}".format(label, exc)) from exc
    _validate_finite(value, label)
    return value


def _validate_finite(value: Any, path: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise SummaryError("{} contains a non-finite number".format(path))
    if isinstance(value, Mapping):
        for key, nested in value.items():
            _validate_finite(nested, "{}.{}".format(path, key))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            _validate_finite(nested, "{}[{}]".format(path, index))


def _read_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SummaryError("cannot read {} at {}: {}".format(label, path, exc)) from exc
    value = _loads_json(text, "{} ({})".format(label, path))
    if not isinstance(value, dict):
        raise SummaryError("{} at {} must be a JSON object".format(label, path))
    return value


def _required_string(value: Mapping[str, Any], key: str, path: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result:
        raise SummaryError("{}.{} must be a non-empty string".format(path, key))
    return result


def _required_bool(value: Mapping[str, Any], key: str, path: str) -> bool:
    result = value.get(key)
    if not isinstance(result, bool):
        raise SummaryError("{}.{} must be a boolean".format(path, key))
    return result


def _required_positive_int(value: Mapping[str, Any], key: str, path: str) -> int:
    result = value.get(key)
    if isinstance(result, bool) or not isinstance(result, int) or result <= 0:
        raise SummaryError("{}.{} must be a positive integer".format(path, key))
    return result


def _manifest_path(value: Path) -> Path:
    candidate = value / "resolved_manifest.json" if value.is_dir() else value
    try:
        return candidate.resolve(strict=True)
    except OSError as exc:
        raise SummaryError(
            "resolved manifest does not exist: {}".format(candidate)
        ) from exc


def _validate_manifest(path: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    manifest = _read_json_object(path, "resolved manifest")
    version = manifest.get("manifest_version")
    if isinstance(version, bool) or version != 2:
        raise SummaryError(
            "resolved manifest must have manifest_version 2 (got {!r})".format(version)
        )

    pair_id = _required_string(manifest, "pair_id", "manifest")
    config_hash = _required_string(manifest, "config_hash", "manifest")
    methods = manifest.get("methods")
    if methods != list(METHODS):
        raise SummaryError(
            "manifest.methods must be exactly {!r}".format(list(METHODS))
        )

    privacy = manifest.get("privacy")
    if not isinstance(privacy, dict):
        raise SummaryError("manifest.privacy must be a JSON object")
    if privacy.get("accounting_scope") != (
        "per_arm_training_update_and_slack_releases"
    ):
        raise SummaryError(
            "manifest.privacy.accounting_scope must describe the per-arm "
            "training update and slack releases"
        )
    for key in (
        "model_update_accounting_enabled",
        "contains_non_private_data",
        "training_event_artifact_claim_eligible",
        "joint_release_requires_composition",
    ):
        _required_bool(privacy, key, "manifest.privacy")
    if privacy["model_update_accounting_enabled"] is not True:
        raise SummaryError(
            "manifest.privacy.model_update_accounting_enabled must be true"
        )
    if privacy["joint_release_requires_composition"] is not True:
        raise SummaryError(
            "manifest.privacy.joint_release_requires_composition must be true"
        )

    shared_config = manifest.get("shared_config")
    if not isinstance(shared_config, dict):
        raise SummaryError("manifest.shared_config must be a JSON object")
    runtime = shared_config.get("runtime")
    if not isinstance(runtime, dict):
        raise SummaryError("manifest.shared_config.runtime must be a JSON object")
    logging_mode = runtime.get("logging_mode")
    if logging_mode not in {"dp_safe", "diagnostic_non_private"}:
        raise SummaryError(
            "manifest.shared_config.runtime.logging_mode is invalid: {!r}".format(
                logging_mode
            )
        )
    privacy_rng_mode = runtime.get("privacy_rng_mode")
    if privacy_rng_mode not in {"system", "reproducible_non_private"}:
        raise SummaryError(
            "manifest.shared_config.runtime.privacy_rng_mode is invalid: {!r}".format(
                privacy_rng_mode
            )
        )
    expected_non_private = logging_mode == "diagnostic_non_private"
    if privacy["contains_non_private_data"] != expected_non_private:
        raise SummaryError("manifest privacy flag disagrees with runtime.logging_mode")
    if privacy.get("whole_output_artifact_dp_status") != "not_established":
        raise SummaryError(
            "manifest.privacy.whole_output_artifact_dp_status must be "
            "'not_established'"
        )
    if privacy.get("evaluation_data_assumption") != "public_required_not_verified":
        raise SummaryError(
            "manifest.privacy.evaluation_data_assumption must be "
            "'public_required_not_verified'"
        )
    expected_claim_eligible = privacy_rng_mode == "system" and not expected_non_private
    if privacy["training_event_artifact_claim_eligible"] != expected_claim_eligible:
        raise SummaryError(
            "manifest training-event claim eligibility disagrees with its "
            "RNG/logging modes"
        )
    training = shared_config.get("training")
    if not isinstance(training, dict):
        raise SummaryError("manifest.shared_config.training must be a JSON object")
    _required_positive_int(training, "steps", "manifest.shared_config.training")
    experiment = shared_config.get("experiment")
    if not isinstance(experiment, dict):
        raise SummaryError("manifest.shared_config.experiment must be a JSON object")
    base_algorithm = experiment.get("base_algorithm")
    if base_algorithm not in {"dpzero", "dpaggzo"}:
        raise SummaryError(
            "manifest.shared_config.experiment.base_algorithm is invalid"
        )
    zeroth_order = shared_config.get("zeroth_order")
    if not isinstance(zeroth_order, dict):
        raise SummaryError("manifest.shared_config.zeroth_order must be a JSON object")
    num_directions = _required_positive_int(
        zeroth_order,
        "num_directions",
        "manifest.shared_config.zeroth_order",
    )
    if (base_algorithm == "dpzero") != (num_directions == 1):
        raise SummaryError(
            "manifest base_algorithm and num_directions are inconsistent"
        )

    raw_arms = manifest.get("arms")
    if not isinstance(raw_arms, list) or len(raw_arms) != len(METHODS):
        raise SummaryError("manifest.arms must contain exactly two entries")
    arms: Dict[str, Dict[str, Any]] = {}
    for index, arm in enumerate(raw_arms):
        arm_path = "manifest.arms[{}]".format(index)
        if not isinstance(arm, dict):
            raise SummaryError("{} must be a JSON object".format(arm_path))
        method = _required_string(arm, "method", arm_path)
        if method not in METHODS or method in arms:
            raise SummaryError(
                "{} has invalid or duplicate method {!r}".format(arm_path, method)
            )
        if arm.get("pair_id") != pair_id:
            raise SummaryError("{}.pair_id does not match manifest".format(arm_path))
        if arm.get("config_hash") != config_hash:
            raise SummaryError(
                "{}.config_hash does not match manifest".format(arm_path)
            )
        expected_run_id = "{}-{}".format(pair_id, method)
        if arm.get("run_id") != expected_run_id:
            raise SummaryError(
                "{}.run_id does not match the resolved pair".format(arm_path)
            )

        declared_output = Path(_required_string(arm, "output_dir", arm_path))
        if (
            declared_output.name != "model_output"
            or declared_output.parent.name != method
        ):
            raise SummaryError(
                "{}.output_dir must end in {}/model_output".format(arm_path, method)
            )
        arms[method] = arm

    if tuple(arm["method"] for arm in raw_arms) != METHODS:
        raise SummaryError("manifest arms must be ordered baseline, slaclip")
    return manifest, arms


def _read_events(
    path: Path,
    method: str,
    pair_id: str,
    run_id: str,
    expected_steps: int,
    expected_num_directions: int,
    expected_non_private: bool,
    expected_claim_eligible: bool,
) -> List[Dict[str, Any]]:
    try:
        handle = path.open("r", encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SummaryError(
            "cannot read privacy events at {}: {}".format(path, exc)
        ) from exc

    events: List[Dict[str, Any]] = []
    previous_step: Optional[int] = None
    try:
        with handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    raise SummaryError(
                        "privacy events {} contains a blank line at {}".format(
                            path, line_number
                        )
                    )
                event = _loads_json(
                    line, "privacy events {} line {}".format(path, line_number)
                )
                if not isinstance(event, dict):
                    raise SummaryError(
                        "privacy events {} line {} must be a JSON object".format(
                            path, line_number
                        )
                    )
                step = event.get("step")
                if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
                    raise SummaryError(
                        "privacy events {} line {} has an invalid step".format(
                            path, line_number
                        )
                    )
                if step > expected_steps:
                    raise SummaryError(
                        "privacy events {} line {} exceeds configured training "
                        "steps".format(path, line_number)
                    )

                is_gap_marker = event.get("event_type") == "audit_gap_marker"
                if not is_gap_marker and event.get("method") != method:
                    raise SummaryError(
                        "privacy events {} line {} has method {!r}, expected {!r}".format(
                            path, line_number, event.get("method"), method
                        )
                    )
                if is_gap_marker:
                    for key in (
                        "missing_event_steps_after",
                        "committed_accountant_steps",
                    ):
                        marker_value = event.get(key)
                        if (
                            isinstance(marker_value, bool)
                            or not isinstance(marker_value, int)
                            or marker_value < 0
                        ):
                            raise SummaryError(
                                "privacy events {} line {} has an invalid {}".format(
                                    path, line_number, key
                                )
                            )
                    previous_or_zero = 0 if previous_step is None else previous_step
                    if event["missing_event_steps_after"] != previous_or_zero:
                        raise SummaryError(
                            "privacy events {} line {} has an inconsistent audit-gap "
                            "starting step".format(path, line_number)
                        )
                    if event["committed_accountant_steps"] != step:
                        raise SummaryError(
                            "privacy events {} line {} has an inconsistent committed "
                            "accountant step".format(path, line_number)
                        )
                else:
                    if event.get("event_type") != "training_mechanism_release":
                        raise SummaryError(
                            "privacy events {} line {} has an invalid event_type".format(
                                path, line_number
                            )
                        )
                    if event.get("pair_id") != pair_id or event.get("run_id") != run_id:
                        raise SummaryError(
                            "privacy events {} line {} does not match pair/run "
                            "identity".format(path, line_number)
                        )
                    accounted = _required_bool(
                        event,
                        "model_update_mechanism_accounted",
                        "privacy events {} line {}".format(path, line_number),
                    )
                    if accounted is not True:
                        raise SummaryError(
                            "privacy events {} line {} says the model update was not "
                            "accounted".format(path, line_number)
                        )
                    contains_non_private = _required_bool(
                        event,
                        "contains_non_private_data",
                        "privacy events {} line {}".format(path, line_number),
                    )
                    if contains_non_private != expected_non_private:
                        raise SummaryError(
                            "privacy events {} line {} disagrees with the manifest's "
                            "non-private-data flag".format(path, line_number)
                        )
                    claim_eligible = _required_bool(
                        event,
                        "training_event_artifact_claim_eligible",
                        "privacy events {} line {}".format(path, line_number),
                    )
                    if claim_eligible != expected_claim_eligible:
                        raise SummaryError(
                            "privacy events {} line {} disagrees with the manifest's "
                            "training-event claim".format(path, line_number)
                        )
                    if (
                        event.get("whole_output_artifact_dp_status")
                        != "not_established"
                    ):
                        raise SummaryError(
                            "privacy events {} line {} must keep whole-output DP "
                            "status unestablished".format(path, line_number)
                        )
                    if event.get("accountant_scope") != (
                        "per_arm_training_update_and_slack_releases"
                    ):
                        raise SummaryError(
                            "privacy events {} line {} has an invalid accountant "
                            "scope".format(path, line_number)
                        )
                    if event.get("epsilon_semantics") != (
                        "cumulative_per_arm_through_mechanism_step"
                    ):
                        raise SummaryError(
                            "privacy events {} line {} has invalid epsilon "
                            "semantics".format(path, line_number)
                        )
                    accountant_steps = _required_positive_int(
                        event,
                        "accountant_steps",
                        "privacy events {} line {}".format(path, line_number),
                    )
                    if accountant_steps != step:
                        raise SummaryError(
                            "privacy events {} line {} has an accountant/ledger step "
                            "mismatch".format(path, line_number)
                        )
                    max_steps = _required_positive_int(
                        event,
                        "max_steps",
                        "privacy events {} line {}".format(path, line_number),
                    )
                    if max_steps != expected_steps:
                        raise SummaryError(
                            "privacy events {} line {} disagrees with configured "
                            "training steps".format(path, line_number)
                        )
                    expected_directions = _required_positive_int(
                        event,
                        "num_directions",
                        "privacy events {} line {}".format(path, line_number),
                    )
                    if expected_directions != expected_num_directions:
                        raise SummaryError(
                            "privacy events {} line {} disagrees with the configured "
                            "direction count".format(path, line_number)
                        )
                    if expected_non_private:
                        if event.get("diagnostic_schema_version") != 1:
                            raise SummaryError(
                                "privacy events {} line {} lacks diagnostic schema "
                                "version 1".format(path, line_number)
                            )
                        if event.get("diagnostic_value_space") != (
                            "per_example_zeroth_order_directional_coefficients"
                        ):
                            raise SummaryError(
                                "privacy events {} line {} has an invalid diagnostic "
                                "value space".format(path, line_number)
                            )
                        realized_batch_size = event.get("realized_batch_size")
                        if (
                            isinstance(realized_batch_size, bool)
                            or not isinstance(realized_batch_size, int)
                            or realized_batch_size < 0
                        ):
                            raise SummaryError(
                                "privacy events {} line {} has an invalid realized "
                                "batch size".format(path, line_number)
                            )
                        diagnostics = event.get("non_private_diagnostics")
                        if not isinstance(diagnostics, dict):
                            raise SummaryError(
                                "privacy events {} line {} lacks its exact diagnostic "
                                "object".format(path, line_number)
                            )
                        if diagnostics.get("schema_version") != 1:
                            raise SummaryError(
                                "privacy events {} line {} has an invalid nested "
                                "diagnostic schema".format(path, line_number)
                            )
                        if diagnostics.get("privacy_status") != (
                            "contains_exact_private_training_statistics"
                        ):
                            raise SummaryError(
                                "privacy events {} line {} does not label exact "
                                "diagnostics as private training statistics".format(
                                    path, line_number
                                )
                            )
                        if diagnostics.get("realized_batch_size") != (
                            realized_batch_size
                        ):
                            raise SummaryError(
                                "privacy events {} line {} has inconsistent diagnostic "
                                "batch sizes".format(path, line_number)
                            )
                    elif any(key in event for key in _NON_PRIVATE_EVENT_FIELDS):
                        raise SummaryError(
                            "privacy events {} line {} contains non-private diagnostic "
                            "fields in dp_safe mode".format(path, line_number)
                        )
                if previous_step is not None and step <= previous_step:
                    raise SummaryError(
                        "privacy events {} line {} is not strictly step ordered".format(
                            path, line_number
                        )
                    )
                if not is_gap_marker and step != (
                    1 if previous_step is None else previous_step + 1
                ):
                    raise SummaryError(
                        "privacy events {} line {} skips a step without an audit-gap "
                        "marker".format(path, line_number)
                    )
                previous_step = step
                marker = event.get("contains_non_private_data")
                if marker is not None and not isinstance(marker, bool):
                    raise SummaryError(
                        "privacy events {} line {} has a non-boolean "
                        "contains_non_private_data".format(path, line_number)
                    )
                diagnostics = event.get("non_private_diagnostics")
                if diagnostics is not None:
                    if not isinstance(diagnostics, dict):
                        raise SummaryError(
                            "privacy events {} line {} has non-object diagnostics".format(
                                path, line_number
                            )
                        )
                    if diagnostics.get("privacy_status") != (
                        "contains_exact_private_training_statistics"
                    ):
                        raise SummaryError(
                            "privacy events {} line {} does not label exact diagnostics "
                            "as private training statistics".format(path, line_number)
                        )
                    if marker is not True:
                        raise SummaryError(
                            "privacy events {} line {} contains exact diagnostics without "
                            "contains_non_private_data=true".format(path, line_number)
                        )
                events.append(event)
    except UnicodeError as exc:
        raise SummaryError(
            "privacy events {} is not UTF-8: {}".format(path, exc)
        ) from exc
    if not events:
        raise SummaryError("privacy events {} contains no events".format(path))
    return events


def _numeric_float(value: Any, path: str) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise SummaryError(
            "{} cannot be represented as a finite number".format(path)
        ) from exc
    if not math.isfinite(result):
        raise SummaryError("{} must be finite".format(path))
    return result


def _event_is_non_private(event: Mapping[str, Any]) -> bool:
    return event.get("contains_non_private_data") is True or any(
        key in event for key in _NON_PRIVATE_EVENT_FIELDS
    )


def _scalar_leaves(
    value: Mapping[str, Any], prefix: str = ""
) -> Iterable[Tuple[str, float]]:
    for key in sorted(value):
        nested = value[key]
        path = "{}.{}".format(prefix, key) if prefix else key
        number = _numeric_float(nested, path)
        if number is not None:
            yield path, number
        elif isinstance(nested, Mapping):
            yield from _scalar_leaves(nested, path)
        # Lists are deliberately omitted: raw per-example/vector diagnostics
        # must not be duplicated into a large summary artifact.


def _series_summary(values: List[float]) -> Dict[str, Any]:
    return {
        "count": len(values),
        "first": values[0],
        "last": values[-1],
        "min": min(values),
        "max": max(values),
        "mean": math.fsum(values) / len(values),
    }


def _summarize_diagnostics(events: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    diagnostic_events = [event for event in events if _event_is_non_private(event)]
    if not diagnostic_events:
        return {
            "present": False,
            "classification": "none_observed",
            "non_private_event_count": 0,
            "first_step": None,
            "last_step": None,
            "scalar_series": {},
        }

    series: Dict[str, List[float]] = {}
    steps: List[int] = []
    for event in diagnostic_events:
        step = event.get("step")
        if isinstance(step, int) and not isinstance(step, bool):
            steps.append(step)
        for field in _DIAGNOSTIC_EVENT_SCALARS:
            number = _numeric_float(event.get(field), "event.{}".format(field))
            if number is not None:
                series.setdefault("event.{}".format(field), []).append(number)
        diagnostics = event.get("non_private_diagnostics")
        if isinstance(diagnostics, Mapping):
            for path, number in _scalar_leaves(diagnostics):
                series.setdefault(path, []).append(number)

    return {
        "present": True,
        "classification": (
            "non_private_exact_training_statistics_for_analysis_only_not_a_dp_release"
        ),
        "non_private_event_count": len(diagnostic_events),
        "first_step": steps[0] if steps else None,
        "last_step": steps[-1] if steps else None,
        "scalar_series": {
            key: _series_summary(values) for key, values in sorted(series.items())
        },
    }


def _last_privacy_state(events: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    fields = ("epsilon", "clip_threshold_used", "clip_threshold_next")
    for reverse_index, event in enumerate(reversed(events)):
        if any(field in event for field in fields):
            result: Dict[str, Any] = {
                "event_index": len(events) - reverse_index,
                "step": event.get("step"),
            }
            for field in fields:
                value = event.get(field)
                number = _numeric_float(value, "privacy_event.{}".format(field))
                result[field] = number
            return result
    return {
        "event_index": None,
        "step": None,
        "epsilon": None,
        "clip_threshold_used": None,
        "clip_threshold_next": None,
    }


def _validate_final_metrics(
    metrics: Dict[str, Any], manifest: Mapping[str, Any], arm: Mapping[str, Any]
) -> None:
    expected = {
        "method": arm["method"],
        "baseline": manifest["shared_config"]["experiment"]["base_algorithm"],
        "num_directions": manifest["shared_config"]["zeroth_order"]["num_directions"],
        "pair_id": manifest["pair_id"],
        "pair_config_hash": manifest["config_hash"],
        "run_id": arm["run_id"],
    }
    for key, value in expected.items():
        if metrics.get(key) != value:
            raise SummaryError(
                "final_metrics.{}={!r} does not match {!r}".format(
                    key, metrics.get(key), value
                )
            )
    privacy = metrics.get("privacy")
    if not isinstance(privacy, dict):
        raise SummaryError("final_metrics.privacy must be a JSON object")
    if privacy.get("accountant_scope") != (
        "per_arm_training_update_and_slack_releases"
    ):
        raise SummaryError("final_metrics.privacy.accountant_scope is invalid")
    if privacy.get("whole_output_artifact_dp_status") != "not_established":
        raise SummaryError(
            "final_metrics.privacy.whole_output_artifact_dp_status must be "
            "'not_established'"
        )
    if privacy.get("evaluation_data_assumption") != "public_required_not_verified":
        raise SummaryError(
            "final_metrics.privacy.evaluation_data_assumption is invalid"
        )
    for key in (
        "model_update_mechanism_accounted",
        "contains_non_private_data",
        "training_event_artifact_claim_eligible",
        "joint_pair_release_requires_composition",
    ):
        _required_bool(privacy, key, "final_metrics.privacy")
    if privacy["model_update_mechanism_accounted"] is not True:
        raise SummaryError(
            "final_metrics says the model-update mechanism was not accounted"
        )
    if (
        privacy["contains_non_private_data"]
        != manifest["privacy"]["contains_non_private_data"]
    ):
        raise SummaryError(
            "final_metrics privacy flag disagrees with resolved manifest"
        )
    if (
        privacy["training_event_artifact_claim_eligible"]
        != manifest["privacy"]["training_event_artifact_claim_eligible"]
    ):
        raise SummaryError(
            "final_metrics training-event claim disagrees with resolved manifest"
        )
    if privacy["joint_pair_release_requires_composition"] is not True:
        raise SummaryError(
            "final_metrics must declare that a joint pair release requires composition"
        )
    if privacy.get("epsilon_semantics") != (
        "cumulative_per_arm_at_final_mechanism_step"
    ):
        raise SummaryError("final_metrics.privacy.epsilon_semantics is invalid")
    expected_steps = manifest["shared_config"]["training"]["steps"]
    accountant_steps = _required_positive_int(
        privacy, "accountant_steps", "final_metrics.privacy"
    )
    if accountant_steps != expected_steps:
        raise SummaryError(
            "final_metrics accountant_steps does not equal configured training steps"
        )


def _metric_delta(
    baseline: Optional[Mapping[str, Any]], slaclip: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    if baseline is None or slaclip is None:
        return {
            "available": False,
            "definition": "slaclip_minus_baseline",
            "numeric_final_metrics": {},
            "reason": "both validated final_metrics.json files are required",
        }

    deltas: Dict[str, Any] = {}
    common_keys = sorted(set(baseline) & set(slaclip) - _FINAL_METRIC_METADATA)
    for key in common_keys:
        left = baseline[key]
        right = slaclip[key]
        if (
            isinstance(left, bool)
            or isinstance(right, bool)
            or not isinstance(left, (int, float))
            or not isinstance(right, (int, float))
        ):
            continue
        if isinstance(left, int) and isinstance(right, int):
            deltas[key] = right - left
        else:
            delta = float(right) - float(left)
            if not math.isfinite(delta):
                raise SummaryError("metric delta for {!r} is not finite".format(key))
            deltas[key] = delta
    return {
        "available": True,
        "definition": "slaclip_minus_baseline",
        "numeric_final_metrics": deltas,
        "reason": None,
    }


def summarize_pair(value: Path) -> Dict[str, Any]:
    """Return a strict, machine-readable summary without modifying artifacts."""

    manifest_path = _manifest_path(Path(value))
    manifest, manifest_arms = _validate_manifest(manifest_path)
    pair_root = manifest_path.parent
    arm_reports: Dict[str, Dict[str, Any]] = {}
    validated_metrics: Dict[str, Optional[Dict[str, Any]]] = {}
    missing: List[Dict[str, str]] = []
    errors: List[Dict[str, str]] = []
    observed_non_private = False
    observed_audit_gap = False
    expected_steps = manifest["shared_config"]["training"]["steps"]
    expected_non_private = manifest["privacy"]["contains_non_private_data"]
    expected_claim_eligible = manifest["privacy"][
        "training_event_artifact_claim_eligible"
    ]

    for method in METHODS:
        arm = manifest_arms[method]
        output_dir = pair_root / method / "model_output"
        metrics_path = output_dir / "final_metrics.json"
        events_path = output_dir / "privacy_events.jsonl"
        report: Dict[str, Any] = {
            "method": method,
            "run_id": arm["run_id"],
            "status": "complete",
            "artifacts": {
                "final_metrics": {
                    "path": str(metrics_path),
                    "present": metrics_path.is_file(),
                },
                "privacy_events": {
                    "path": str(events_path),
                    "present": events_path.is_file(),
                },
            },
            "final_metrics": None,
            "privacy_event_count": None,
            "last_privacy_state": None,
            "diagnostics": None,
        }

        metrics: Optional[Dict[str, Any]] = None
        if not metrics_path.is_file():
            missing.append(
                {
                    "arm": method,
                    "artifact": "final_metrics.json",
                    "path": str(metrics_path),
                }
            )
            report["status"] = "incomplete"
        else:
            try:
                metrics = _read_json_object(metrics_path, "final metrics")
                _validate_final_metrics(metrics, manifest, arm)
                report["final_metrics"] = metrics
            except SummaryError as exc:
                errors.append(
                    {
                        "arm": method,
                        "artifact": "final_metrics.json",
                        "path": str(metrics_path),
                        "message": str(exc),
                    }
                )
                report["status"] = "invalid"
                metrics = None
        validated_metrics[method] = metrics

        if not events_path.is_file():
            missing.append(
                {
                    "arm": method,
                    "artifact": "privacy_events.jsonl",
                    "path": str(events_path),
                }
            )
            if report["status"] != "invalid":
                report["status"] = "incomplete"
        else:
            try:
                events = _read_events(
                    events_path,
                    method,
                    manifest["pair_id"],
                    arm["run_id"],
                    expected_steps,
                    manifest["shared_config"]["zeroth_order"]["num_directions"],
                    expected_non_private,
                    expected_claim_eligible,
                )
                if metrics is not None:
                    final_event = events[-1]
                    if (
                        final_event.get("event_type") != "training_mechanism_release"
                        or final_event.get("step") != expected_steps
                    ):
                        raise SummaryError(
                            "completed final_metrics requires a final training event at "
                            "the configured step"
                        )
                diagnostics = _summarize_diagnostics(events)
                report["privacy_event_count"] = len(events)
                report["last_privacy_state"] = _last_privacy_state(events)
                report["diagnostics"] = diagnostics
                observed_non_private = observed_non_private or diagnostics["present"]
                observed_audit_gap = observed_audit_gap or any(
                    event.get("event_type") == "audit_gap_marker" for event in events
                )
            except SummaryError as exc:
                errors.append(
                    {
                        "arm": method,
                        "artifact": "privacy_events.jsonl",
                        "path": str(events_path),
                        "message": str(exc),
                    }
                )
                report["status"] = "invalid"
        arm_reports[method] = report

    manifest_privacy = manifest["privacy"]
    if observed_non_private and not manifest_privacy["contains_non_private_data"]:
        errors.append(
            {
                "arm": "pair",
                "artifact": "privacy_consistency",
                "path": str(manifest_path),
                "message": (
                    "events contain non-private diagnostics but the manifest declares "
                    "contains_non_private_data=false"
                ),
            }
        )

    contains_non_private = bool(
        manifest_privacy["contains_non_private_data"] or observed_non_private
    )
    effective_claim_eligible = bool(
        manifest_privacy["training_event_artifact_claim_eligible"]
        and not contains_non_private
        and not observed_audit_gap
        and not errors
        and not missing
    )
    if errors:
        status = "invalid"
    elif missing:
        status = "incomplete"
    else:
        status = "complete"

    try:
        delta = _metric_delta(
            validated_metrics["baseline"], validated_metrics["slaclip"]
        )
    except SummaryError as exc:
        errors.append(
            {
                "arm": "pair",
                "artifact": "final_metric_delta",
                "path": str(manifest_path),
                "message": str(exc),
            }
        )
        status = "invalid"
        delta = {
            "available": False,
            "definition": "slaclip_minus_baseline",
            "numeric_final_metrics": {},
            "reason": str(exc),
        }

    return {
        "summary_version": SUMMARY_VERSION,
        "status": status,
        "manifest": str(manifest_path),
        "pair_id": manifest["pair_id"],
        "config_hash": manifest["config_hash"],
        "methods": list(METHODS),
        "privacy": {
            "accounting_scope": manifest_privacy["accounting_scope"],
            "model_update_accounting_enabled": manifest_privacy[
                "model_update_accounting_enabled"
            ],
            "manifest_contains_non_private_data": manifest_privacy[
                "contains_non_private_data"
            ],
            "observed_non_private_diagnostics": observed_non_private,
            "observed_audit_gap": observed_audit_gap,
            "contains_non_private_data": contains_non_private,
            "manifest_training_event_artifact_claim_eligible": manifest_privacy[
                "training_event_artifact_claim_eligible"
            ],
            "effective_training_event_artifact_claim_eligible": (
                effective_claim_eligible
            ),
            "whole_output_artifact_dp_status": manifest_privacy[
                "whole_output_artifact_dp_status"
            ],
            "evaluation_data_assumption": manifest_privacy[
                "evaluation_data_assumption"
            ],
            "joint_release_requires_composition": manifest_privacy[
                "joint_release_requires_composition"
            ],
            "artifact_classification": (
                "contains_non_private_analysis_artifacts_not_eligible_for_dp_release"
                if contains_non_private
                else (
                    "no_non_private_diagnostics_observed_"
                    "whole_output_dp_not_established"
                )
            ),
            "non_private_diagnostics_are_dp_releases": False,
        },
        "arms": arm_reports,
        "slaclip_minus_baseline": delta,
        "missing_artifacts": missing,
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read a version-2 resolved pair and print a read-only JSON summary "
            "of baseline and SlaClip artifacts."
        )
    )
    parser.add_argument(
        "pair",
        type=Path,
        help="Pair directory or its resolved_manifest.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = summarize_pair(args.pair)
    except SummaryError as exc:
        report = {
            "summary_version": SUMMARY_VERSION,
            "status": "invalid",
            "manifest": str(args.pair),
            "errors": [{"message": str(exc)}],
        }
    print(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
