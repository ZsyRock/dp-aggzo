#!/usr/bin/env python3
"""Aggregate a factorized, paired NON-PRIVATE oracle C/eta online pilot.

The discovery stage compares fixed DP-MeZO with raw-oracle ``c_only`` and
``joint`` lag-one controllers under common random numbers.  It selects one
controller/initialization cell using a preregistered paired loss-AUC gate.  A
separate held-out confirmation stage then reports 60-step loss, F1, and exact
match (EM) results.  These are pilot endpoints, not full-training claims.

All inputs contain private training diagnostics and raw-oracle decisions.  The
outputs are therefore owner-only and cannot be used as DP artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

CLASSIFICATION = (
    "NON_PRIVATE_RAW_ORACLE_ONLINE_PILOT_INVALIDATES_DIFFERENTIAL_PRIVACY_CLAIM"
)


class AnalysisError(ValueError):
    """Raised when an input cannot support the preregistered paired analysis."""


@dataclass(frozen=True)
class OnlineRecord:
    event_step: int
    source_step: int
    max_steps: int
    loss: Optional[float]
    used_c: float
    used_eta: float
    target_c: float
    target_eta: float
    fallback: bool
    fallback_reason: Optional[str]


def _events_path(run: Path) -> Path:
    candidates = [
        run / "model_output/privacy_events.jsonl",
        run / "model_output/dp_privacy_events.jsonl",
        run / "privacy_events.jsonl",
        run / "dp_privacy_events.jsonl",
    ]
    present = [path.resolve() for path in candidates if path.is_file()]
    if len(present) != 1:
        raise AnalysisError(
            f"expected exactly one mechanism ledger under {run}; found {present}"
        )
    return present[0]


def _control(value: Any, *, context: str) -> tuple[int, float, float]:
    if not isinstance(value, Mapping):
        raise AnalysisError(f"{context} must be an object")
    try:
        step = int(value["step"])
        c_value = _finite(value["C"], path=f"{context}.C")
        eta_value = _finite(value["eta"], path=f"{context}.eta")
    except (KeyError, TypeError, ValueError) as exc:
        raise AnalysisError(f"{context} is malformed") from exc
    if step < 0 or c_value <= 0.0 or eta_value < 0.0:
        raise AnalysisError(f"{context} has an invalid step/C/eta")
    return step, c_value, eta_value


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


def _load_online_lane(run: Path, *, expected_mode: str) -> list[OnlineRecord]:
    """Strictly parse the factorized schema without weakening legacy analysis."""

    source = _events_path(run)
    records = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise AnalysisError(f"{source}:line {line_number} is blank")
            event = json.loads(line)
            context = f"{source}:line {line_number}"
            if event.get("event_type") != "training_mechanism_release":
                raise AnalysisError(f"{context} has an unexpected event type")
            if event.get("oracle_ceta_selection_policy") != "factorized_local":
                raise AnalysisError(f"{context} is not factorized_local")
            if event.get("oracle_ceta_mode") != expected_mode:
                raise AnalysisError(f"{context} has the wrong oracle mode")
            event_step = int(event["step"])
            max_steps = int(event["max_steps"])
            if event.get("privacy_accountant_updates_this_step") != 1:
                raise AnalysisError(f"{context} did not record exactly one accountant update")
            if event.get("accountant_steps") != event_step:
                raise AnalysisError(f"{context} accountant step is not the committed step")
            oracle = event.get("oracle_ceta_non_private")
            if not isinstance(oracle, Mapping):
                raise AnalysisError(f"{context} lacks the oracle audit")
            if oracle.get("selection_policy") != "factorized_local":
                raise AnalysisError(f"{context} outer selection policy mismatch")
            source_step = int(oracle["source_step"])
            target_step = int(oracle["target_step"])
            if event_step != target_step or target_step != source_step + 1:
                raise AnalysisError(f"{context} violates strict lag-one semantics")
            used = _control(oracle.get("used_control"), context=f"{context}.used")
            target = _control(oracle.get("target_control"), context=f"{context}.target")
            if used[0] != source_step or target[0] != target_step:
                raise AnalysisError(f"{context} has inconsistent control step labels")
            if not _close(float(event["clip_threshold_used"]), used[1]) or not _close(
                float(event["learning_rate"]), used[2]
            ):
                raise AnalysisError(f"{context} release control does not match used control")
            raw = oracle.get("raw_oracle")
            if not isinstance(raw, Mapping):
                raise AnalysisError(f"{context} lacks the factorized raw oracle")
            if raw.get("privacy_classification") != (
                "NON_PRIVATE_RAW_SCALE_FACTORIZED_ORACLE_INVALIDATES_DP_CLAIM"
            ):
                raise AnalysisError(f"{context} has the wrong raw-oracle classification")
            expected_family = "joint" if expected_mode == "fixed" else expected_mode
            if raw.get("selected_family") != expected_family:
                raise AnalysisError(f"{context} raw selected family mismatch")
            raw_used = _control(raw.get("used_control"), context=f"{context}.raw.used")
            raw_target = _control(raw.get("target_control"), context=f"{context}.raw.target")
            if raw_used != used or raw_target != target:
                raise AnalysisError(f"{context} raw and outer controls disagree")
            fallback = raw.get("fallback")
            reason = raw.get("fallback_reason")
            if not isinstance(fallback, bool):
                raise AnalysisError(f"{context} fallback flag is malformed")
            if reason is not None and not isinstance(reason, str):
                raise AnalysisError(f"{context} fallback reason is malformed")
            if fallback != (reason is not None):
                raise AnalysisError(f"{context} fallback flag and reason disagree")
            # For non-empty releases, insist on all factorized Signed shadows.
            if not bool(raw.get("empty_batch")):
                shadows = oracle.get("shadows")
                if not isinstance(shadows, Mapping):
                    raise AnalysisError(f"{context} lacks factorized shadows")
                for key in (
                    "raw_common_visible",
                    "signed_noiseless_k_bin",
                    "signed_release_raw_affine",
                    "signed_release_projected",
                ):
                    _factorized_family_choice(shadows, key, expected_family)
            loss_value = event.get("post_update_private_batch_loss")
            loss = None if loss_value is None else _finite(loss_value, path=f"{context}.loss")
            records.append(
                OnlineRecord(
                    event_step=event_step,
                    source_step=source_step,
                    max_steps=max_steps,
                    loss=loss,
                    used_c=used[1],
                    used_eta=used[2],
                    target_c=target[1],
                    target_eta=target[2],
                    fallback=fallback,
                    fallback_reason=reason,
                )
            )
    if not records:
        raise AnalysisError(f"{source} is empty")
    expected_steps = records[0].max_steps
    if any(record.max_steps != expected_steps for record in records):
        raise AnalysisError(f"{source} max_steps changed within one lane")
    if len(records) != expected_steps:
        raise AnalysisError(
            f"{source} has {len(records)} events but declares {expected_steps}"
        )
    if [record.event_step for record in records] != list(range(1, expected_steps + 1)):
        raise AnalysisError(f"{source} event steps are not contiguous")
    for left, right in zip(records, records[1:]):
        if not _close(left.target_c, right.used_c) or not _close(
            left.target_eta, right.used_eta
        ):
            raise AnalysisError(f"{source} did not install a target on the next step")
    initial_c = records[0].used_c
    initial_eta = records[0].used_eta
    if expected_mode == "fixed" and any(
        not _close(value, anchor)
        for record in records
        for value, anchor in (
            (record.used_c, initial_c),
            (record.target_c, initial_c),
            (record.used_eta, initial_eta),
            (record.target_eta, initial_eta),
        )
    ):
        raise AnalysisError(f"{source} fixed lane changed C or eta")
    if expected_mode == "c_only" and any(
        not _close(value, initial_eta)
        for record in records
        for value in (record.used_eta, record.target_eta)
    ):
        raise AnalysisError(f"{source} C-only lane changed eta")
    return records


def _loss_summary(records: Sequence[OnlineRecord]) -> Dict[str, Any]:
    if any(record.loss is None for record in records):
        raise AnalysisError("loss AUC is undefined because a Poisson batch was empty")
    values = [float(record.loss) for record in records if record.loss is not None]
    auc = math.fsum(
        0.5 * (left + right)
        for left, right in zip(values, values[1:])
    )
    return {
        "event_count": len(records),
        "loss_discrete_mean": _mean(values),
        "loss_initial": values[0],
        "loss_final": values[-1],
        "loss_auc_trapezoid": float(auc),
    }


def _control_summary(records: Sequence[OnlineRecord]) -> Dict[str, Any]:
    return {
        "used_C_initial": records[0].used_c,
        "used_C_final": records[-1].used_c,
        "used_C_min": min(record.used_c for record in records),
        "used_C_max": max(record.used_c for record in records),
        "used_eta_initial": records[0].used_eta,
        "used_eta_final": records[-1].used_eta,
        "used_eta_min": min(record.used_eta for record in records),
        "used_eta_max": max(record.used_eta for record in records),
        "fallback_count": sum(record.fallback for record in records),
        "fallback_rate": sum(record.fallback for record in records) / len(records),
    }


def _read_json(path: Path) -> Mapping[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, Mapping):
        raise AnalysisError(f"{path} must contain a JSON object")
    return value


def _finite(value: Any, *, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisError(f"{path} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise AnalysisError(f"{path} must be finite")
    return result


def _optional_metric(metrics: Mapping[str, Any], *names: str) -> Optional[float]:
    for name in names:
        if name in metrics:
            return _finite(metrics[name], path=name)
    return None


def _final_metrics(run: Path) -> Dict[str, Optional[float]]:
    path = run / "final_metrics.json"
    values = _read_json(path)
    return {
        "f1": _optional_metric(values, "f1"),
        "dev_f1": _optional_metric(values, "dev_f1"),
        "em": _optional_metric(values, "em", "exact_match"),
        "dev_em": _optional_metric(values, "dev_em", "dev_exact_match"),
    }


def _audit_pair_configs(
    fixed_run: Path,
    adaptive_run: Path,
    *,
    adaptive_mode: str,
    c0: float,
    eta0: float,
) -> Mapping[str, Any]:
    fixed = _read_json(fixed_run / "lane_config.json")
    adaptive = _read_json(adaptive_run / "lane_config.json")
    if fixed.get("mode") != "fixed" or adaptive.get("mode") != adaptive_mode:
        raise AnalysisError("lane_config modes do not match the analyzed arms")
    for config, label in ((fixed, "fixed"), (adaptive, "adaptive")):
        if not _close(float(config.get("initial_C")), c0) or not _close(
            float(config.get("initial_eta")), eta0
        ):
            raise AnalysisError(f"{label} lane_config does not match manifest C0/eta0")
        if config.get("load_best_model_at_end") is not False:
            raise AnalysisError(
                f"{label} lane_config must disable load_best_model_at_end so final "
                "task metrics describe the terminal committed model"
            )
    shared_fields = (
        "pair_id",
        "steps",
        "seeds",
        "source_commit",
        "source_tree_sha256",
        "load_best_model_at_end",
    )
    mismatches = [name for name in shared_fields if fixed.get(name) != adaptive.get(name)]
    if mismatches:
        raise AnalysisError(
            "paired lane_config common-random/provenance mismatch: "
            + ", ".join(mismatches)
        )
    seeds = fixed.get("seeds")
    if not isinstance(seeds, Mapping) or set(seeds) != {
        "train_seed",
        "direction_seed",
        "sampler_seed",
        "dp_noise_seed",
        "oracle_seed",
    }:
        raise AnalysisError("lane_config does not contain all five seed streams")
    return {
        "verified": True,
        "pair_id": fixed["pair_id"],
        "seeds": dict(seeds),
        "source_commit": fixed["source_commit"],
        "source_tree_sha256": fixed["source_tree_sha256"],
        "steps": fixed["steps"],
        "load_best_model_at_end": fixed["load_best_model_at_end"],
    }


def _factorized_family_choice(
    shadows: Mapping[str, Any], estimator: str, family: str
) -> Mapping[str, Any]:
    try:
        # The first level is the estimator payload; its
        # ``factorized_decision`` member contains moment diagnostics plus the
        # actual FactorizedDecision under the same-named inner key.
        outer = shadows[estimator]["factorized_decision"]
        decision = outer["factorized_decision"]
        choice = decision["families"][family]
    except (KeyError, TypeError) as exc:
        raise AnalysisError(
            f"missing factorized shadow decision for {estimator}/{family}"
        ) from exc
    if not isinstance(choice, Mapping):
        raise AnalysisError(f"factorized choice for {estimator}/{family} is malformed")
    for key in ("valid", "reason", "c_action", "eta_action"):
        if key not in choice:
            raise AnalysisError(
                f"factorized choice for {estimator}/{family} lacks {key}"
            )
    if not isinstance(choice["valid"], bool):
        raise AnalysisError("factorized choice valid flag must be boolean")
    return choice


def _factorized_shadow_fidelity(run: Path, *, family: str) -> Dict[str, Any]:
    """Compare same-family factorized actions, not legacy curve optima."""

    source = _events_path(run)
    reference_key = "raw_common_visible"
    candidates = (
        "signed_noiseless_k_bin",
        "signed_release_raw_affine",
        "signed_release_projected",
    )
    observations: Dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = {
        key: [] for key in candidates
    }
    event_count = 0
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            event = json.loads(line)
            oracle = event.get("oracle_ceta_non_private")
            if not isinstance(oracle, Mapping):
                raise AnalysisError(f"{source}:line {line_number} lacks oracle payload")
            if oracle.get("selection_policy") != "factorized_local":
                raise AnalysisError(
                    f"{source}:line {line_number} is not a factorized_local event"
                )
            shadows = oracle.get("shadows")
            if shadows is None:
                # Explicit Poisson-empty batches have no release or action.
                continue
            if not isinstance(shadows, Mapping):
                raise AnalysisError(f"{source}:line {line_number} shadows are malformed")
            reference = _factorized_family_choice(shadows, reference_key, family)
            for key in candidates:
                observations[key].append(
                    (reference, _factorized_family_choice(shadows, key, family))
                )
            event_count += 1

    def summarize(
        key: str, pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]
    ) -> Dict[str, Any]:
        valid = [
            (reference, candidate)
            for reference, candidate in pairs
            if bool(reference["valid"]) and bool(candidate["valid"])
        ]
        c_agreement = sum(
            left["c_action"] == right["c_action"] for left, right in valid
        )
        eta_agreement = sum(
            left["eta_action"] == right["eta_action"] for left, right in valid
        )
        exact = sum(
            left["c_action"] == right["c_action"]
            and left["eta_action"] == right["eta_action"]
            for left, right in valid
        )
        fallback_agreement = sum(
            bool(left["valid"]) == bool(right["valid"]) for left, right in pairs
        )
        action_counts: Dict[str, int] = {}
        for _, candidate in valid:
            name = f"{candidate['c_action']}/{candidate['eta_action']}"
            action_counts[name] = action_counts.get(name, 0) + 1
        return {
            "candidate": key,
            "reference": reference_key,
            "family": family,
            "available_pair_count": len(pairs),
            "both_valid_pair_count": len(valid),
            "invalid_or_fallback_pair_count": len(pairs) - len(valid),
            "c_action_agreement_rate": None if not valid else c_agreement / len(valid),
            "eta_action_agreement_rate": (
                None if not valid else eta_agreement / len(valid)
            ),
            "exact_action_pair_agreement_rate": None if not valid else exact / len(valid),
            "validity_agreement_rate": (
                None if not pairs else fallback_agreement / len(pairs)
            ),
            "candidate_action_counts_on_valid_pairs": action_counts,
        }

    return {
        "source": str(source),
        "nonempty_event_count": event_count,
        "primary_reference": reference_key,
        "primary_finite_K": summarize(
            "signed_noiseless_k_bin", observations["signed_noiseless_k_bin"]
        ),
        "primary_one_noisy_release": summarize(
            "signed_release_raw_affine",
            observations["signed_release_raw_affine"],
        ),
        "projected_PAVA_sensitivity_only": summarize(
            "signed_release_projected",
            observations["signed_release_projected"],
        ),
        "semantics": (
            "factorized_decision.factorized_decision family actions; legacy "
            "curve-optimum selections are excluded from the primary comparison"
        ),
    }


def _difference(left: Optional[float], right: Optional[float]) -> Optional[float]:
    if left is None or right is None:
        return None
    return float(left - right)


def _pair_result(
    *,
    fixed_run: Path,
    adaptive_run: Path,
    adaptive_mode: str,
    anchor_name: str,
    seed_index: int,
    c0: float,
    eta0: float,
) -> Dict[str, Any]:
    pairing_audit = _audit_pair_configs(
        fixed_run,
        adaptive_run,
        adaptive_mode=adaptive_mode,
        c0=c0,
        eta0=eta0,
    )
    fixed = _load_online_lane(fixed_run, expected_mode="fixed")
    adaptive = _load_online_lane(adaptive_run, expected_mode=adaptive_mode)
    if [record.source_step for record in fixed] != [record.source_step for record in adaptive]:
        raise AnalysisError("paired lanes do not cover the same committed steps")
    if not math.isclose(fixed[0].used_c, c0) or not math.isclose(
        adaptive[0].used_c, c0
    ):
        raise AnalysisError("paired lanes do not use the manifest C0")
    if not math.isclose(fixed[0].used_eta, eta0) or not math.isclose(
        adaptive[0].used_eta, eta0
    ):
        raise AnalysisError("paired lanes do not use the manifest eta0")
    fixed_loss = _loss_summary(fixed)
    adaptive_loss = _loss_summary(adaptive)
    fixed_auc = _finite(fixed_loss["loss_auc_trapezoid"], path="fixed loss AUC")
    adaptive_auc = _finite(
        adaptive_loss["loss_auc_trapezoid"], path="adaptive loss AUC"
    )
    normalized_improvement = (fixed_auc - adaptive_auc) / max(abs(fixed_auc), 1e-12)
    fixed_final = _final_metrics(fixed_run)
    adaptive_final = _final_metrics(adaptive_run)
    paired_differences = [
        float(left.loss) - float(right.loss)
        for left, right in zip(adaptive, fixed)
        if left.loss is not None and right.loss is not None
    ]
    if len(paired_differences) != len(fixed):
        raise AnalysisError("paired loss difference is undefined at an empty batch")

    return {
        "anchor": anchor_name,
        "seed_index": seed_index,
        "adaptive_mode": adaptive_mode,
        "initial_C": c0,
        "initial_eta": eta0,
        "step_count": len(fixed),
        "common_random_and_provenance_audit": pairing_audit,
        "loss": {
            "fixed_auc": fixed_auc,
            "adaptive_auc": adaptive_auc,
            "adaptive_minus_fixed_auc": adaptive_auc - fixed_auc,
            "normalized_improvement": normalized_improvement,
            "adaptive_lower_auc": adaptive_auc < fixed_auc,
            "fixed_final_batch_loss": fixed_loss["loss_final"],
            "adaptive_final_batch_loss": adaptive_loss["loss_final"],
            "adaptive_minus_fixed_final_batch_loss": paired_differences[-1],
            "adaptive_lower_loss_step_rate": (
                sum(value < 0.0 for value in paired_differences)
                / len(paired_differences)
            ),
        },
        "task_metrics": {
            "fixed": fixed_final,
            "adaptive": adaptive_final,
            "adaptive_minus_fixed_f1": _difference(
                adaptive_final["f1"], fixed_final["f1"]
            ),
            "adaptive_minus_fixed_dev_f1": _difference(
                adaptive_final["dev_f1"], fixed_final["dev_f1"]
            ),
            "adaptive_minus_fixed_em": _difference(
                adaptive_final["em"], fixed_final["em"]
            ),
            "adaptive_minus_fixed_dev_em": _difference(
                adaptive_final["dev_em"], fixed_final["dev_em"]
            ),
        },
        "adaptive_controls": _control_summary(adaptive),
        "signed_factorized_action_fidelity": _factorized_shadow_fidelity(
            adaptive_run, family=adaptive_mode
        ),
        "paths": {
            "fixed": str(fixed_run),
            "adaptive": str(adaptive_run),
        },
    }


def _mean(values: Iterable[float]) -> float:
    rows = list(values)
    if not rows:
        raise AnalysisError("cannot average an empty metric")
    return float(statistics.fmean(rows))


def _optional_mean(values: Iterable[Optional[float]]) -> Optional[float]:
    rows = [float(value) for value in values if value is not None]
    return None if not rows else float(statistics.fmean(rows))


def _rate(flags: Iterable[bool]) -> float:
    values = list(flags)
    if not values:
        raise AnalysisError("cannot calculate a rate over zero pairs")
    return sum(bool(value) for value in values) / len(values)


def _aggregate_signed_fidelity(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for label in ("primary_finite_K", "primary_one_noisy_release"):
        entries = [row["signed_factorized_action_fidelity"][label] for row in rows]
        seed_indices = [int(row["seed_index"]) for row in rows]
        if len(set(seed_indices)) != len(seed_indices):
            raise AnalysisError("signed fidelity aggregation has duplicate seed indices")
        available = sum(int(entry["available_pair_count"]) for entry in entries)
        both_valid = sum(int(entry["both_valid_pair_count"]) for entry in entries)

        def pooled(rate_name: str, denominator_name: str) -> Optional[float]:
            denominator = sum(int(entry[denominator_name]) for entry in entries)
            if denominator == 0:
                return None
            numerator = math.fsum(
                float(entry[rate_name]) * int(entry[denominator_name])
                for entry in entries
                if entry[rate_name] is not None
            )
            return numerator / denominator

        def seed_mean(rate_name: str) -> Optional[float]:
            values = [
                float(entry[rate_name])
                for entry in entries
                if entry[rate_name] is not None
            ]
            return None if not values else _mean(values)

        result[label] = {
            "seed_count": len(entries),
            "available_pair_count_pooled": available,
            "both_valid_pair_count_pooled": both_valid,
            "both_valid_coverage_pooled": (
                None if available == 0 else both_valid / available
            ),
            "invalid_or_fallback_pair_count_pooled": available - both_valid,
            "exact_action_pair_agreement_rate_pooled": pooled(
                "exact_action_pair_agreement_rate", "both_valid_pair_count"
            ),
            "exact_action_pair_agreement_rate_mean_across_seeds": seed_mean(
                "exact_action_pair_agreement_rate"
            ),
            "c_action_agreement_rate_pooled": pooled(
                "c_action_agreement_rate", "both_valid_pair_count"
            ),
            "eta_action_agreement_rate_pooled": pooled(
                "eta_action_agreement_rate", "both_valid_pair_count"
            ),
            "validity_agreement_rate_pooled": pooled(
                "validity_agreement_rate", "available_pair_count"
            ),
            "validity_agreement_rate_mean_across_seeds": seed_mean(
                "validity_agreement_rate"
            ),
            "per_seed": [
                {
                    "seed_index": seed_index,
                    "available_pair_count": int(entry["available_pair_count"]),
                    "both_valid_pair_count": int(entry["both_valid_pair_count"]),
                    "both_valid_coverage": (
                        None
                        if int(entry["available_pair_count"]) == 0
                        else int(entry["both_valid_pair_count"])
                        / int(entry["available_pair_count"])
                    ),
                    "exact_action_pair_agreement_rate": entry[
                        "exact_action_pair_agreement_rate"
                    ],
                    "validity_agreement_rate": entry["validity_agreement_rate"],
                }
                for seed_index, entry in zip(seed_indices, entries)
            ],
        }
    result["semantics"] = (
        "pooled action agreement weights each nonempty optimizer-step decision; "
        "mean-across-seeds gives each trajectory equal weight"
    )
    return result


def _signed_noisy_sufficiency_gate(
    fidelity: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    role: str,
) -> Dict[str, Any]:
    noisy = fidelity["primary_one_noisy_release"]
    coverage = noisy["both_valid_coverage_pooled"]
    action = noisy["exact_action_pair_agreement_rate_pooled"]
    validity = noisy["validity_agreement_rate_pooled"]
    minimum_coverage = float(config["minimum_both_valid_coverage"])
    minimum_action = float(config["minimum_exact_action_pair_agreement"])
    minimum_validity = float(config["minimum_validity_agreement"])
    expected_seed_count = int(config["expected_seed_count"])
    minimum_seed_pass_rate = float(config["minimum_seed_pass_rate"])
    if expected_seed_count <= 0:
        raise AnalysisError("expected_seed_count must be positive")
    if not 0.0 <= minimum_seed_pass_rate <= 1.0:
        raise AnalysisError("minimum_seed_pass_rate must be in [0, 1]")

    seed_results = []
    for seed in noisy.get("per_seed", []):
        seed_coverage = seed.get("both_valid_coverage")
        seed_action = seed.get("exact_action_pair_agreement_rate")
        seed_validity = seed.get("validity_agreement_rate")
        seed_passed = bool(
            seed_coverage is not None
            and seed_action is not None
            and seed_validity is not None
            and float(seed_coverage) >= minimum_coverage
            and float(seed_action) >= minimum_action
            and float(seed_validity) >= minimum_validity
        )
        seed_results.append(
            {
                "seed_index": seed.get("seed_index"),
                "passed": seed_passed,
                "observed_both_valid_coverage": seed_coverage,
                "observed_exact_action_pair_agreement": seed_action,
                "observed_validity_agreement": seed_validity,
            }
        )
    observed_seed_count = len(seed_results)
    seed_pass_count = sum(bool(seed["passed"]) for seed in seed_results)
    seed_pass_rate = seed_pass_count / expected_seed_count
    pooled_passed = bool(
        coverage is not None
        and action is not None
        and validity is not None
        and float(coverage) >= minimum_coverage
        and float(action) >= minimum_action
        and float(validity) >= minimum_validity
    )
    seed_gate_passed = bool(
        observed_seed_count == expected_seed_count
        and seed_pass_rate >= minimum_seed_pass_rate
    )
    passed = pooled_passed and seed_gate_passed
    failures = []
    if coverage is None or float(coverage) < minimum_coverage:
        failures.append("one_noisy_release_both_valid_coverage_below_threshold")
    if action is None or float(action) < minimum_action:
        failures.append("one_noisy_release_exact_action_agreement_below_threshold")
    if validity is None or float(validity) < minimum_validity:
        failures.append("one_noisy_release_validity_agreement_below_threshold")
    if observed_seed_count != expected_seed_count:
        failures.append("one_noisy_release_seed_count_mismatch")
    if seed_pass_rate < minimum_seed_pass_rate:
        failures.append("one_noisy_release_seed_pass_rate_below_threshold")
    return {
        "role": role,
        "passed": passed,
        "observed_both_valid_coverage": coverage,
        "observed_exact_action_pair_agreement": action,
        "observed_validity_agreement": validity,
        "pooled_gate_passed": pooled_passed,
        "seed_gate_passed": seed_gate_passed,
        "observed_seed_count": observed_seed_count,
        "observed_seed_pass_count": seed_pass_count,
        "observed_seed_pass_rate": seed_pass_rate,
        "per_seed": seed_results,
        "thresholds": dict(config),
        "failure_reasons": failures,
        "estimator": "single_actual_noisy_signed_raw_affine_positive_part",
        "reference": "raw_common_visible_factorized_decision_same_family",
    }


def _cell_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        raise AnalysisError("discovery cell has no seeds")
    normalized = [float(row["loss"]["normalized_improvement"]) for row in rows]
    f1_differences = [row["task_metrics"]["adaptive_minus_fixed_f1"] for row in rows]
    em_differences = [row["task_metrics"]["adaptive_minus_fixed_em"] for row in rows]
    return {
        "anchor": rows[0]["anchor"],
        "adaptive_mode": rows[0]["adaptive_mode"],
        "initial_C": rows[0]["initial_C"],
        "initial_eta": rows[0]["initial_eta"],
        "seed_count": len(rows),
        "mean_normalized_loss_auc_improvement": _mean(normalized),
        "median_normalized_loss_auc_improvement": float(statistics.median(normalized)),
        "loss_auc_win_rate": _rate(
            bool(row["loss"]["adaptive_lower_auc"]) for row in rows
        ),
        "mean_adaptive_minus_fixed_f1": _optional_mean(f1_differences),
        "f1_win_rate": (
            None
            if any(value is None for value in f1_differences)
            else _rate(float(value) > 0.0 for value in f1_differences)
        ),
        "mean_adaptive_minus_fixed_em": _optional_mean(em_differences),
        "em_win_rate": (
            None
            if any(value is None for value in em_differences)
            else _rate(float(value) > 0.0 for value in em_differences)
        ),
        "signed_factorized_action_fidelity_aggregate": (
            _aggregate_signed_fidelity(rows)
        ),
        "per_seed": list(rows),
    }


def choose_discovery_cell(
    cells: Sequence[Mapping[str, Any]],
    *,
    minimum_normalized_improvement: float,
    minimum_win_rate: float,
) -> Dict[str, Any]:
    """Choose one cell deterministically and apply the preregistered gate."""

    if not cells:
        raise AnalysisError("no discovery cells were provided")
    preference = {
        ("c10_eta2e-6", "c_only"): 0,
        ("c10_eta2e-6", "joint"): 1,
    }
    ranked = sorted(
        cells,
        key=lambda row: (
            -float(row["mean_normalized_loss_auc_improvement"]),
            preference.get((str(row["anchor"]), str(row["adaptive_mode"])), 100),
            str(row["anchor"]),
            str(row["adaptive_mode"]),
        ),
    )
    selected = ranked[0]
    improvement = float(selected["mean_normalized_loss_auc_improvement"])
    win_rate = float(selected["loss_auc_win_rate"])
    authorized = bool(
        improvement >= minimum_normalized_improvement
        and win_rate >= minimum_win_rate
    )
    failures = []
    if improvement < minimum_normalized_improvement:
        failures.append("mean_normalized_loss_auc_improvement_below_threshold")
    if win_rate < minimum_win_rate:
        failures.append("paired_loss_auc_win_rate_below_threshold")
    return {
        "authorized_confirmation": authorized,
        "selected_anchor": selected["anchor"],
        "selected_adaptive_mode": selected["adaptive_mode"],
        "selected_initial_C": selected["initial_C"],
        "selected_initial_eta": selected["initial_eta"],
        "observed_mean_normalized_loss_auc_improvement": improvement,
        "observed_loss_auc_win_rate": win_rate,
        "minimum_normalized_loss_auc_improvement": minimum_normalized_improvement,
        "minimum_loss_auc_win_rate": minimum_win_rate,
        "failure_reasons": failures,
        "selection_rule": (
            "maximize mean paired normalized loss-AUC improvement; deterministic "
            "tie-break favors the established controlled scalar anchor and C-only"
        ),
    }


def _factorial_sensitivity(cells: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Descriptive 2x2 effects, kept separate for C-only and joint policies."""

    by_policy: Dict[str, Any] = {}
    for mode in ("c_only", "joint"):
        selected = [cell for cell in cells if cell["adaptive_mode"] == mode]
        if len(selected) != 4:
            raise AnalysisError(f"policy {mode} does not have four anchor cells")
        score = {
            (float(cell["initial_C"]), float(cell["initial_eta"])): float(
                cell["mean_normalized_loss_auc_improvement"]
            )
            for cell in selected
        }
        expected = {
            (10.0, 2e-6),
            (10.0, 8e-6),
            (40.0, 2e-6),
            (40.0, 8e-6),
        }
        if set(score) != expected:
            raise AnalysisError(f"policy {mode} does not form the preregistered 2x2")
        c10 = _mean(score[(10.0, eta)] for eta in (2e-6, 8e-6))
        c40 = _mean(score[(40.0, eta)] for eta in (2e-6, 8e-6))
        eta2 = _mean(score[(c, 2e-6)] for c in (10.0, 40.0))
        eta8 = _mean(score[(c, 8e-6)] for c in (10.0, 40.0))
        interaction = (
            score[(40.0, 8e-6)]
            - score[(40.0, 2e-6)]
            - score[(10.0, 8e-6)]
            + score[(10.0, 2e-6)]
        )
        values = list(score.values())
        by_policy[mode] = {
            "four_anchor_score_range": max(values) - min(values),
            "anchor_sign_reversal": min(values) < 0.0 < max(values),
            "C0_main_effect_C40_minus_C10": c40 - c10,
            "eta0_main_effect_8e-6_minus_2e-6": eta8 - eta2,
            "C0_by_eta0_difference_in_differences": interaction,
            "cell_scores": {
                f"C{c:g}_eta{eta:g}": value
                for (c, eta), value in sorted(score.items())
            },
        }
    return {
        "by_policy": by_policy,
        "interpretation": (
            "descriptive only: n=2 common-random-number seed blocks per cell; "
            "these contrasts do not identify population main effects or interactions"
        ),
    }


def _discovery_summary(
    manifest: Mapping[str, Any], output_root: Path
) -> Dict[str, Any]:
    design = manifest["design"]
    results = []
    for pair in design["discovery_pairs"]:
        pair_root = output_root / pair["relative_dir"]
        for mode in design["discovery_adaptive_modes"]:
            results.append(
                _pair_result(
                    fixed_run=pair_root / "fixed",
                    adaptive_run=pair_root / mode,
                    adaptive_mode=mode,
                    anchor_name=pair["anchor"],
                    seed_index=int(pair["seed_index"]),
                    c0=float(pair["initial_C"]),
                    eta0=float(pair["initial_eta"]),
                )
            )
    cells = []
    for anchor in design["discovery_anchors"]:
        for mode in design["discovery_adaptive_modes"]:
            rows = [
                row
                for row in results
                if row["anchor"] == anchor["name"] and row["adaptive_mode"] == mode
            ]
            cells.append(_cell_summary(rows))
    gate_cfg = design["discovery_gate"]
    gate = choose_discovery_cell(
        cells,
        minimum_normalized_improvement=float(
            gate_cfg["minimum_mean_normalized_loss_auc_improvement"]
        ),
        minimum_win_rate=float(gate_cfg["minimum_paired_loss_auc_win_rate"]),
    )
    selected_cell = next(
        cell
        for cell in cells
        if cell["anchor"] == gate["selected_anchor"]
        and cell["adaptive_mode"] == gate["selected_adaptive_mode"]
    )
    gate["raw_oracle_efficacy_gate"] = {
        "passed": gate["authorized_confirmation"],
        "observed_mean_normalized_loss_auc_improvement": gate[
            "observed_mean_normalized_loss_auc_improvement"
        ],
        "observed_loss_auc_win_rate": gate["observed_loss_auc_win_rate"],
        "failure_reasons": list(gate["failure_reasons"]),
        "sole_authorization_role": (
            "this raw-oracle gate alone authorizes held-out confirmation"
        ),
    }
    gate["signed_noisy_sufficiency_descriptive_screen"] = (
        _signed_noisy_sufficiency_gate(
            selected_cell["signed_factorized_action_fidelity_aggregate"],
            design["discovery_signed_screen"],
            role="descriptive_discovery_screen_not_confirmation_authorization",
        )
    )
    gate["overall_signed_feasibility_pass"] = False
    gate["overall_signed_feasibility_status"] = (
        "not_decisive_until_held_out_confirmation; raw-oracle efficacy never "
        "implies one-noisy-release Signed sufficiency"
    )
    gate["descriptive_hyperparameter_sensitivity"] = _factorial_sensitivity(cells)
    return {
        "phase": "discovery",
        "pair_result_count": len(results),
        "cell_count": len(cells),
        "cells": cells,
        "gate": gate,
    }


def _confirmation_summary(
    manifest: Mapping[str, Any], output_root: Path, selection: Mapping[str, Any]
) -> Dict[str, Any]:
    if not bool(selection.get("authorized_confirmation")):
        raise AnalysisError("confirmation cannot be analyzed after a failed discovery gate")
    mode = str(selection["selected_adaptive_mode"])
    anchor = str(selection["selected_anchor"])
    c0 = float(selection["selected_initial_C"])
    eta0 = float(selection["selected_initial_eta"])
    rows = []
    for pair in manifest["design"]["confirmation_pairs"]:
        pair_root = output_root / pair["relative_dir"]
        rows.append(
            _pair_result(
                fixed_run=pair_root / "fixed",
                adaptive_run=pair_root / mode,
                adaptive_mode=mode,
                anchor_name=anchor,
                seed_index=int(pair["seed_index"]),
                c0=c0,
                eta0=eta0,
            )
        )
    cell = _cell_summary(rows)
    cfg = manifest["design"]["confirmation_gate"]
    loss_pass = bool(
        cell["mean_normalized_loss_auc_improvement"]
        >= float(cfg["minimum_mean_normalized_loss_auc_improvement"])
        and cell["loss_auc_win_rate"] >= float(cfg["minimum_paired_loss_auc_win_rate"])
    )
    f1_available = cell["mean_adaptive_minus_fixed_f1"] is not None
    f1_pass = bool(
        f1_available
        and float(cell["mean_adaptive_minus_fixed_f1"])
        >= float(cfg["minimum_mean_f1_improvement"])
        and float(cell["f1_win_rate"]) >= float(cfg["minimum_f1_win_rate"])
    )
    em_available = cell["mean_adaptive_minus_fixed_em"] is not None
    signed_gate = _signed_noisy_sufficiency_gate(
        cell["signed_factorized_action_fidelity_aggregate"],
        manifest["design"]["confirmation_signed_gate"],
        role="decisive_held_out_60_step_action_sufficiency_gate",
    )
    raw_oracle_pass = loss_pass and f1_pass
    return {
        "phase": "held_out_confirmation",
        "selected_anchor": anchor,
        "selected_adaptive_mode": mode,
        "cell": cell,
        "gate": {
            "loss_gate_passed": loss_pass,
            "f1_gate_passed": f1_pass,
            "raw_oracle_efficacy_gate_passed": raw_oracle_pass,
            "pilot_accuracy_endpoint_passed": raw_oracle_pass,
            "signed_noisy_sufficiency_gate": signed_gate,
            "overall_signed_feasibility_pass": (
                raw_oracle_pass and bool(signed_gate["passed"])
            ),
            "supports_advancing_to_actual_signed_online_controller": (
                raw_oracle_pass and bool(signed_gate["passed"])
            ),
            "actual_signed_online_controller_was_run": False,
            "em_available": em_available,
            "thresholds": cfg,
            "claim_scope": (
                "60-step held-out paired pilot only; success does not establish "
                "full-training or population-level accuracy superiority. Raw-oracle "
                "efficacy and noisy-Signed action sufficiency are separate gates; "
                "even joint success only authorizes a future actual Signed-online run"
            ),
        },
    }


def analyze(
    manifest_path: Path,
    output_root: Path,
    *,
    phase: str,
    discovery_gate_path: Optional[Path] = None,
) -> Dict[str, Any]:
    manifest = _read_json(manifest_path)
    if phase == "discovery":
        body = _discovery_summary(manifest, output_root)
    elif phase == "confirmation":
        if discovery_gate_path is None:
            raise AnalysisError("confirmation requires --discovery-gate")
        body = _confirmation_summary(
            manifest, output_root, _read_json(discovery_gate_path)
        )
    else:
        raise AnalysisError(f"unsupported phase: {phase}")
    return {
        "schema_version": 1,
        "privacy_classification": CLASSIFICATION,
        "experiment_profile": manifest.get("profile"),
        "run_id": manifest.get("run_id"),
        "analysis": body,
        "metric_semantics": {
            "loss_auc": (
                "trapezoidal AUC of logged post-update private training-minibatch "
                "loss across committed steps; lower is better"
            ),
            "f1": (
                "repository SQuAD token-overlap F1 on the fixed evaluation set, "
                "evaluated from the terminal committed model because every audited "
                "lane disables load_best_model_at_end"
            ),
            "em": (
                "normalized SQuAD exact match on the same evaluation set and terminal "
                "committed model; null in legacy outputs that predate EM logging"
            ),
            "common_random_numbers": (
                "each fixed/adaptive pair shares initialization, minibatch sampler, "
                "random directions, and DP Gaussian-noise seed streams"
            ),
            "separate_gates": (
                "raw-oracle loss/F1 efficacy and one-noisy-release Signed action "
                "sufficiency are evaluated separately; oracle efficacy is never "
                "reported as evidence that noisy Signed information is sufficient"
            ),
        },
    }


def _rows(summary: Mapping[str, Any]) -> Iterable[Dict[str, Any]]:
    analysis = summary["analysis"]
    cells = analysis.get("cells")
    if cells is None:
        cells = [analysis["cell"]]
    for cell in cells:
        for pair in cell["per_seed"]:
            yield {
                "phase": analysis["phase"],
                "anchor": pair["anchor"],
                "adaptive_mode": pair["adaptive_mode"],
                "seed_index": pair["seed_index"],
                "initial_C": pair["initial_C"],
                "initial_eta": pair["initial_eta"],
                "steps": pair["step_count"],
                "fixed_loss_auc": pair["loss"]["fixed_auc"],
                "adaptive_loss_auc": pair["loss"]["adaptive_auc"],
                "normalized_loss_auc_improvement": pair["loss"][
                    "normalized_improvement"
                ],
                "adaptive_minus_fixed_f1": pair["task_metrics"][
                    "adaptive_minus_fixed_f1"
                ],
                "adaptive_minus_fixed_em": pair["task_metrics"][
                    "adaptive_minus_fixed_em"
                ],
            }


def write(summary: Mapping[str, Any], destination: Path) -> Path:
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    staging.mkdir(mode=0o700)
    try:
        with (staging / "analysis_summary.json").open("x", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        rows = list(_rows(summary))
        with (staging / "pair_metrics.csv").open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            os.fchmod(stream.fileno(), 0o600)
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        gate = summary["analysis"]["gate"]
        with (staging / "GATE.json").open("x", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(gate, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(staging, destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return destination / "analysis_summary.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("discovery", "confirmation"))
    parser.add_argument("--discovery-gate", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    summary = analyze(
        args.manifest,
        args.output_root.resolve(),
        phase=args.phase,
        discovery_gate_path=args.discovery_gate,
    )
    print(write(summary, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
