"""Owner-only JSONL records for an every-step coefficient-MSE shadow study.

This module is deliberately independent of a particular trainer.  A caller
first runs :func:`dp_aggzo.oracle_shadow.run_shadow_loss_experiment` at a
frozen training state, then passes its JSON-safe report here.  The compact
record retains the five candidate thresholds, their exact coefficient risks,
the antithetic-pair probe losses, and the within-step ranking diagnostics
needed to answer whether the exact realized-batch ``C_MSE`` also tends to
minimize one-step loss.

Both compact and full records are **non-private**.  In particular, ``C_MSE``
is a deterministic function of raw per-example coefficients.  The optional
oracle controller fields merely audit whether a trainer actually used that
non-private threshold for the mechanism step being studied; this module never
changes a model or a clipping threshold itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


SCHEMA_VERSION = 1
EXPECTED_MULTIPLIERS = (0.25, 0.5, 1.0, 1.5, 2.0)
REALIZED_BATCH_REFERENCE = "realized_batch_size"
PRIVACY_CLASSIFICATION = (
    "analysis_only_contains_exact_private_training_statistics"
)


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _nonnegative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _positive_int(name: str, value: Any) -> int:
    result = _nonnegative_int(name, value)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_json(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def _spearman(values_x: Sequence[float], values_y: Sequence[float]) -> Optional[float]:
    if len(values_x) != len(values_y):
        raise ValueError("Spearman inputs must have equal length")
    if len(values_x) < 2:
        return None
    ranks_x = _average_ranks(values_x)
    ranks_y = _average_ranks(values_y)
    mean_x = math.fsum(ranks_x) / len(ranks_x)
    mean_y = math.fsum(ranks_y) / len(ranks_y)
    centered_x = [value - mean_x for value in ranks_x]
    centered_y = [value - mean_y for value in ranks_y]
    denominator = math.sqrt(
        math.fsum(value * value for value in centered_x)
        * math.fsum(value * value for value in centered_y)
    )
    if denominator == 0.0:
        return None
    return float(
        math.fsum(x * y for x, y in zip(centered_x, centered_y)) / denominator
    )


def _concordance(values_x: Sequence[float], values_y: Sequence[float]) -> Dict[str, Any]:
    """Compare all unordered arms, excluding exact ties from the denominator."""

    if len(values_x) != len(values_y):
        raise ValueError("concordance inputs must have equal length")
    concordant = 0
    discordant = 0
    tied = 0
    for left in range(len(values_x)):
        for right in range(left + 1, len(values_x)):
            product = (values_x[left] - values_x[right]) * (
                values_y[left] - values_y[right]
            )
            if product > 0:
                concordant += 1
            elif product < 0:
                discordant += 1
            else:
                tied += 1
    comparable = concordant + discordant
    return {
        "concordant_arm_pairs": concordant,
        "discordant_arm_pairs": discordant,
        "tied_or_uninformative_arm_pairs": tied,
        "comparable_arm_pairs": comparable,
        "lower_mse_lower_loss_fraction": (
            None if comparable == 0 else concordant / comparable
        ),
    }


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return float(math.fsum(values) / len(values))


def _sample_summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "sample_std": None, "min": None, "max": None}
    mean = _mean(values)
    sample_std = (
        0.0
        if len(values) == 1
        else math.sqrt(
            math.fsum((value - mean) ** 2 for value in values)
            / (len(values) - 1)
        )
    )
    return {
        "count": len(values),
        "mean": mean,
        "sample_std": float(sample_std),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _validated_arms(report: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    if not isinstance(report, Mapping):
        raise TypeError("shadow_report must be a mapping")
    if report.get("privacy_classification") != PRIVACY_CLASSIFICATION:
        raise ValueError("shadow_report is missing its non-private classification")
    design = report.get("design")
    if not isinstance(design, Mapping):
        raise ValueError("shadow_report.design must be a mapping")
    if design.get("comparison_primary_reference") != REALIZED_BATCH_REFERENCE:
        raise ValueError(
            "every-step study requires exact realized-batch C_MSE; set "
            "oracle_mse_primary_reference=realized_batch_size"
        )
    arms = report.get("threshold_arms")
    if not isinstance(arms, list) or len(arms) != len(EXPECTED_MULTIPLIERS):
        raise ValueError("shadow_report must contain exactly five threshold arms")
    ordered = sorted(arms, key=lambda arm: int(arm["arm_index"]))
    for index, (arm, expected_ratio) in enumerate(zip(ordered, EXPECTED_MULTIPLIERS)):
        if int(arm.get("arm_index", -1)) != index:
            raise ValueError("threshold arm indexes must be exactly 0..4")
        ratio = _finite("threshold_ratio", arm.get("threshold_ratio"))
        if not math.isclose(ratio, expected_ratio, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("threshold arms do not use the preregistered five ratios")
        if bool(arm.get("is_c_mse")) != (index == 2):
            raise ValueError("only the ratio-1 arm may be marked C_MSE")
    return ordered


def _pair_losses(
    report: Mapping[str, Any], num_pairs: int
) -> Tuple[List[List[float]], List[List[Dict[str, float]]]]:
    rows = report.get("draw_rows")
    if not isinstance(rows, list):
        raise ValueError("shadow_report.draw_rows must be a list")
    grouped: Dict[Tuple[int, int], Dict[int, float]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("each draw row must be a mapping")
        arm = int(row.get("arm_index", -1))
        pair = int(row.get("antithetic_pair_index", -1))
        sign = int(row.get("antithetic_sign", 0))
        if arm not in range(5) or pair not in range(num_pairs) or sign not in {-1, 1}:
            raise ValueError("draw row has an invalid arm, pair, or antithetic sign")
        key = (arm, pair)
        signed = grouped.setdefault(key, {})
        if sign in signed:
            raise ValueError("duplicate antithetic sign in a threshold/pair cell")
        signed[sign] = _finite("probe_loss", row.get("probe_loss"))

    result: List[List[float]] = [[] for _ in range(5)]
    draws: List[List[Dict[str, float]]] = [[] for _ in range(5)]
    for arm in range(5):
        for pair in range(num_pairs):
            signed = grouped.get((arm, pair))
            if signed is None or set(signed) != {-1, 1}:
                raise ValueError("each threshold/pair cell must contain +/- antithetic draws")
            pair_mean = 0.5 * (signed[-1] + signed[1])
            result[arm].append(pair_mean)
            draws[arm].append(
                {
                    "antithetic_pair_index": pair,
                    "positive_standard_noise_probe_loss": signed[1],
                    "negative_standard_noise_probe_loss": signed[-1],
                    "pair_mean_probe_loss": pair_mean,
                }
            )
    if len(grouped) != 5 * num_pairs:
        raise ValueError("draw rows contain unexpected threshold/pair cells")
    return result, draws


def summarize_shadow_report(
    shadow_report: Mapping[str, Any],
    *,
    state_step: int,
    probe_batch_count: int,
    detail_tier: str = "every_step_minimal",
    controller_c_mse: Optional[float] = None,
    training_threshold_used: Optional[float] = None,
    oracle_controller_enabled: bool = False,
    probe_batches_sha256: Optional[str] = None,
    raw_scalar_coefficients: Optional[Sequence[Real]] = None,
) -> Dict[str, Any]:
    """Build one compact, JSON-safe record for a frozen pre-release state.

    ``state_step`` is the number of already committed optimizer/mechanism
    updates.  Consequently the evaluated and optionally oracle-controlled
    mechanism step is ``state_step + 1``.  ``training_threshold_used`` must be
    the threshold actually passed to that same real mechanism release, not the
    threshold left over from the preceding step.
    """

    step = _nonnegative_int("state_step", state_step)
    probes = _positive_int("probe_batch_count", probe_batch_count)
    if not isinstance(detail_tier, str) or not detail_tier.strip():
        raise ValueError("detail_tier must be a non-empty string")
    if probe_batches_sha256 is not None:
        if not isinstance(probe_batches_sha256, str) or len(probe_batches_sha256) != 64:
            raise ValueError("probe_batches_sha256 must be a 64-character hex digest")
        try:
            int(probe_batches_sha256, 16)
        except ValueError as exc:
            raise ValueError("probe_batches_sha256 must be hexadecimal") from exc

    arms = _validated_arms(shadow_report)
    inputs = shadow_report.get("inputs")
    if not isinstance(inputs, Mapping):
        raise ValueError("shadow_report.inputs must be a mapping")
    num_pairs = _positive_int("num_noise_pairs", inputs.get("num_noise_pairs"))
    pair_losses_by_arm, draws_by_arm = _pair_losses(shadow_report, num_pairs)
    raw_values: Optional[List[float]] = None
    raw_values_sha256: Optional[str] = None
    if raw_scalar_coefficients is not None:
        raw_values = [
            _finite("raw scalar coefficient", value)
            for value in raw_scalar_coefficients
        ]
        realized_count = _positive_int(
            "realized_batch_size", inputs.get("realized_batch_size")
        )
        if len(raw_values) != realized_count:
            raise ValueError(
                "raw scalar coefficient count must equal realized_batch_size"
            )
        raw_values_sha256 = _sha256_json({"values": raw_values})

    oracle = shadow_report.get("oracle")
    if not isinstance(oracle, Mapping) or not isinstance(
        oracle.get("comparison_primary"), Mapping
    ):
        raise ValueError("shadow_report lacks comparison_primary oracle data")
    primary = oracle["comparison_primary"]
    c_mse = _finite("C_MSE", primary.get("threshold"))
    if c_mse <= 0:
        raise ValueError("C_MSE must be positive")

    thresholds = [_finite("threshold", arm.get("threshold")) for arm in arms]
    if not math.isclose(thresholds[2], c_mse, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("ratio-1 threshold does not equal comparison-primary C_MSE")
    for threshold, ratio in zip(thresholds, EXPECTED_MULTIPLIERS):
        if not math.isclose(threshold, ratio * c_mse, rel_tol=1e-11, abs_tol=1e-12):
            raise ValueError("candidate threshold is not its declared C_MSE multiple")

    theory_mses: List[float] = []
    arm_records: List[Dict[str, Any]] = []
    mean_losses: List[float] = []
    for index, (ratio, threshold, arm, pair_losses) in enumerate(
        zip(
            EXPECTED_MULTIPLIERS,
            thresholds,
            arms,
            pair_losses_by_arm,
        )
    ):
        breakdown = arm.get("theory_primary_reference")
        if not isinstance(breakdown, Mapping):
            raise ValueError("each threshold arm requires a primary MSE breakdown")
        mse = _finite("theory total MSE", breakdown.get("total_mse"))
        mean_loss = _mean(pair_losses)
        theory_mses.append(mse)
        mean_losses.append(mean_loss)
        arm_records.append(
            {
                "arm_index": index,
                "threshold_ratio": ratio,
                "is_c_mse": index == 2,
                "threshold": threshold,
                "theory_primary_mse": mse,
                "theory_clipping_bias_squared": _finite(
                    "clipping bias squared", breakdown.get("clipping_bias_squared")
                ),
                "theory_noise_variance": _finite(
                    "noise variance", breakdown.get("noise_variance")
                ),
                "antithetic_pair_mean_probe_losses": pair_losses,
                "antithetic_draw_probe_losses": draws_by_arm[index],
                "mean_probe_loss_over_antithetic_pairs": mean_loss,
            }
        )

    # The exact oracle need not be the smallest of the five due only to a
    # malformed report or numerical failure; fail rather than silently study a
    # different objective.
    minimum_mse = min(theory_mses)
    if theory_mses[2] > minimum_mse and not math.isclose(
        theory_mses[2], minimum_mse, rel_tol=1e-10, abs_tol=1e-12
    ):
        raise ValueError("the exact C_MSE arm is not MSE-minimal among candidates")

    best_loss = min(mean_losses)
    loss_rel_tol = 1e-9
    loss_abs_tol = 1e-12
    best_arm_indices = [
        index
        for index, loss in enumerate(mean_losses)
        if math.isclose(loss, best_loss, rel_tol=loss_rel_tol, abs_tol=loss_abs_tol)
    ]
    pair_best_arm_indices: List[List[int]] = []
    for pair in range(num_pairs):
        losses = [pair_losses_by_arm[arm][pair] for arm in range(5)]
        minimum = min(losses)
        pair_best_arm_indices.append(
            [
                arm
                for arm, loss in enumerate(losses)
                if math.isclose(
                    loss, minimum, rel_tol=loss_rel_tol, abs_tol=loss_abs_tol
                )
            ]
        )

    supplied_controller_target = (
        None
        if controller_c_mse is None
        else _finite("controller_c_mse", controller_c_mse)
    )
    if supplied_controller_target is not None and not math.isclose(
        supplied_controller_target, c_mse, rel_tol=1e-11, abs_tol=1e-12
    ):
        raise ValueError(
            "core oracle controller C_MSE does not match shadow report C_MSE"
        )
    applied_threshold = (
        None
        if training_threshold_used is None
        else _finite("training_threshold_used", training_threshold_used)
    )
    if oracle_controller_enabled and (
        supplied_controller_target is None or applied_threshold is None
    ):
        raise ValueError(
            "an enabled oracle controller must report its C_MSE target and the "
            "threshold used by training"
        )
    controller_match = (
        None
        if applied_threshold is None
        else math.isclose(applied_threshold, c_mse, rel_tol=1e-11, abs_tol=1e-12)
    )
    if oracle_controller_enabled and not controller_match:
        raise ValueError("training threshold does not match exact realized-batch C_MSE")

    references = shadow_report.get("references")
    if not isinstance(references, Mapping):
        raise ValueError("shadow_report.references must be a mapping")
    no_update = references.get("no_update")
    non_dp_realized = references.get("unclipped_realized_batch_size")
    non_dp_expected = references.get("unclipped_expected_batch_size")
    decay_only = references.get("decay_only")
    if not all(
        isinstance(value, Mapping)
        for value in (no_update, non_dp_realized, non_dp_expected, decay_only)
    ):
        raise ValueError("shadow_report is missing one-step loss references")

    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "oracle_mse_every_step_shadow_summary",
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "contains_exact_private_training_statistics": True,
        "analysis_only_warning": (
            "OWNER-ONLY NON-PRIVATE diagnostic. C_MSE and all counterfactual "
            "losses depend on private per-example training coefficients."
        ),
        "state_step": step,
        "state_semantics": "theta_after_state_step_committed_updates",
        "mechanism_step_evaluated": step + 1,
        "detail_tier": detail_tier,
        "primary_mse_reference": REALIZED_BATCH_REFERENCE,
        "realized_batch_size": _positive_int(
            "realized_batch_size", inputs.get("realized_batch_size")
        ),
        "expected_batch_size": _finite(
            "expected_batch_size", inputs.get("expected_batch_size")
        ),
        "noise_multiplier": _finite(
            "noise_multiplier", inputs.get("noise_multiplier")
        ),
        "num_noise_pairs": num_pairs,
        "probe_batch_count": probes,
        "probe_batches_sha256": probe_batches_sha256,
        "raw_scalar_coefficients": {
            "count": (
                _positive_int("realized_batch_size", inputs.get("realized_batch_size"))
                if raw_values is None
                else len(raw_values)
            ),
            "sha256": raw_values_sha256,
            "values_stored_in_compact_jsonl": False,
            "values_stored_in_owner_full_jsonl": raw_values is not None,
            "serialization": (
                None if raw_values is None else "exact_finite_JSON_numbers"
            ),
        },
        "counterfactual_noise_design": {
            "common_random_numbers_across_five_thresholds": True,
            "antithetic_plus_minus_standard_gaussian_pairs": True,
            "independent_of_actual_training_release_noise": True,
            "semantics": (
                "Counterfactual branches use a local CRN/antithetic stream; "
                "they do not replay or consume the real DP release noise."
            ),
        },
        "one_step_probe_loss_references": {
            "no_update_frozen_theta": _finite("no-update loss", no_update.get("loss")),
            "non_dp_mezo_realized_batch": _finite(
                "realized-batch non-DP MeZO loss", non_dp_realized.get("loss")
            ),
            "non_dp_mezo_expected_batch_normalization": _finite(
                "expected-normalizer non-DP loss", non_dp_expected.get("loss")
            ),
            "decay_only": (
                None
                if not bool(decay_only.get("available"))
                else _finite("decay-only loss", decay_only.get("loss"))
            ),
        },
        "c_mse": c_mse,
        "arms": arm_records,
        "within_step": {
            "best_mean_probe_loss_arm_indices": best_arm_indices,
            "best_mean_probe_loss_threshold_ratios": [
                EXPECTED_MULTIPLIERS[index] for index in best_arm_indices
            ],
            "c_mse_is_best_or_tied_mean_probe_loss": 2 in best_arm_indices,
            "c_mse_is_unique_best_mean_probe_loss": best_arm_indices == [2],
            "c_mse_mean_probe_loss_regret": max(0.0, mean_losses[2] - best_loss),
            "spearman_theory_mse_vs_mean_probe_loss": _spearman(
                theory_mses, mean_losses
            ),
            "pairwise_concordance": _concordance(theory_mses, mean_losses),
            "best_arm_indices_by_antithetic_pair": pair_best_arm_indices,
            "c_mse_best_or_tied_antithetic_pair_count": sum(
                2 in winners for winners in pair_best_arm_indices
            ),
        },
        "oracle_training_controller": {
            "enabled": bool(oracle_controller_enabled),
            "target_exact_realized_batch_c_mse": supplied_controller_target,
            "target_matches_independent_shadow_recomputation": (
                None
                if supplied_controller_target is None
                else math.isclose(
                    supplied_controller_target,
                    c_mse,
                    rel_tol=1e-11,
                    abs_tol=1e-12,
                )
            ),
            "threshold_used_by_same_mechanism_step": applied_threshold,
            "threshold_matches_target": controller_match,
            "controller_is_non_private": bool(oracle_controller_enabled),
        },
    }


def full_owner_record(
    summary: Mapping[str, Any],
    shadow_report: Mapping[str, Any],
    raw_scalar_coefficients: Optional[Sequence[Real]] = None,
) -> Dict[str, Any]:
    """Combine a compact record and the complete shadow report for JSONL."""

    if not isinstance(summary, Mapping) or not isinstance(shadow_report, Mapping):
        raise TypeError("summary and shadow_report must be mappings")
    # Re-serialize now so a tensor or non-finite value fails before touching a
    # persistent result file.
    _canonical_json(summary)
    _canonical_json(shadow_report)
    raw_payload = None
    if raw_scalar_coefficients is not None:
        raw_values = [
            _finite("raw scalar coefficient", value)
            for value in raw_scalar_coefficients
        ]
        expected = summary.get("raw_scalar_coefficients")
        if not isinstance(expected, Mapping):
            raise ValueError("summary lacks raw scalar coefficient metadata")
        digest = _sha256_json({"values": raw_values})
        if len(raw_values) != int(expected.get("count", -1)):
            raise ValueError("owner-full raw scalar coefficient count mismatch")
        if digest != expected.get("sha256"):
            raise ValueError("owner-full raw scalar coefficient digest mismatch")
        raw_payload = {
            "warning": (
                "EXACT PRIVATE TRAINING STATISTIC. OWNER-ONLY NON-PRIVATE "
                "artifact; never publish as a DP output."
            ),
            "shape": [1, len(raw_values)],
            "value_space": "per_example_scalar_directional_finite_difference",
            "sha256": digest,
            "values": raw_values,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "oracle_mse_every_step_owner_full",
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "state_step": int(summary["state_step"]),
        "mechanism_step_evaluated": int(summary["mechanism_step_evaluated"]),
        "summary_sha256": _sha256_json(summary),
        "summary": dict(summary),
        "shadow_report": dict(shadow_report),
        "owner_only_raw_scalar_coefficients": raw_payload,
    }


def _append_owner_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _canonical_json(record) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _existing_steps(path: Path) -> List[int]:
    if not path.exists():
        return []
    steps: List[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                steps.append(_nonnegative_int("state_step", record["state_step"]))
            except Exception as exc:
                raise ValueError(
                    f"invalid JSONL record at {path}:{line_number}"
                ) from exc
    if any(right <= left for left, right in zip(steps, steps[1:])):
        raise ValueError(f"state_step values in {path} are not strictly increasing")
    return steps


@dataclass
class EveryStepShadowWriter:
    """Append synchronized compact and owner-full JSONL streams.

    Files are mode ``0600``.  The complete report is written first; therefore
    a process crash cannot publish a compact summary whose underlying full
    audit record was never persisted.  Initialization rejects inconsistent
    streams rather than guessing how to repair a partial write.
    """

    output_dir: Path
    compact_filename: str = "oracle_mse_every_step.jsonl"
    full_filename: str = "oracle_mse_every_step_owner_full.jsonl"

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.compact_path = self.output_dir / self.compact_filename
        self.full_path = self.output_dir / self.full_filename
        compact_steps = _existing_steps(self.compact_path)
        full_steps = _existing_steps(self.full_path)
        if compact_steps != full_steps:
            raise ValueError(
                "compact and owner-full every-step JSONL streams are inconsistent"
            )
        self._last_step = compact_steps[-1] if compact_steps else None

    def append(
        self,
        shadow_report: Mapping[str, Any],
        *,
        state_step: int,
        probe_batch_count: int,
        detail_tier: str = "every_step_minimal",
        controller_c_mse: Optional[float] = None,
        training_threshold_used: Optional[float] = None,
        oracle_controller_enabled: bool = False,
        probe_batches_sha256: Optional[str] = None,
        raw_scalar_coefficients: Optional[Sequence[Real]] = None,
    ) -> Mapping[str, Any]:
        summary = summarize_shadow_report(
            shadow_report,
            state_step=state_step,
            probe_batch_count=probe_batch_count,
            detail_tier=detail_tier,
            controller_c_mse=controller_c_mse,
            training_threshold_used=training_threshold_used,
            oracle_controller_enabled=oracle_controller_enabled,
            probe_batches_sha256=probe_batches_sha256,
            raw_scalar_coefficients=raw_scalar_coefficients,
        )
        step = int(summary["state_step"])
        if self._last_step is not None and step <= self._last_step:
            raise ValueError("every-step state_step values must be strictly increasing")
        complete = full_owner_record(
            summary,
            shadow_report,
            raw_scalar_coefficients=raw_scalar_coefficients,
        )
        _append_owner_jsonl(self.full_path, complete)
        _append_owner_jsonl(self.compact_path, summary)
        self._last_step = step
        return summary


def load_compact_records(path: Path) -> List[Dict[str, Any]]:
    """Load and minimally validate compact every-step JSONL records."""

    source = Path(path)
    records: List[Dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {source}:{line_number}") from exc
            if record.get("record_type") != "oracle_mse_every_step_shadow_summary":
                raise ValueError(f"unexpected record type at {source}:{line_number}")
            if record.get("privacy_classification") != PRIVACY_CLASSIFICATION:
                raise ValueError(f"missing privacy classification at {source}:{line_number}")
            records.append(record)
    steps = [int(record["state_step"]) for record in records]
    if any(right <= left for left, right in zip(steps, steps[1:])):
        raise ValueError("compact state_step values must be strictly increasing")
    return records


def analyze_compact_records(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return descriptive across-step alignment statistics.

    Consecutive states from one trajectory are statistically dependent.  This
    function intentionally reports frequencies and empirical summaries only;
    trajectory-level confidence intervals belong in the multi-run analyzer.
    """

    rows = list(records)
    if not rows:
        raise ValueError("at least one every-step record is required")
    steps = [_nonnegative_int("state_step", row.get("state_step")) for row in rows]
    if any(right <= left for left, right in zip(steps, steps[1:])):
        raise ValueError("state_step values must be strictly increasing")
    for row in rows:
        if row.get("primary_mse_reference") != REALIZED_BATCH_REFERENCE:
            raise ValueError("all records must use exact realized-batch C_MSE")
        arms = row.get("arms")
        if not isinstance(arms, list) or len(arms) != 5:
            raise ValueError("each compact record must contain five arms")

    best_counts = [0] * 5
    fractional_winner_shares = [0.0] * 5
    c_mse_best = 0
    c_mse_unique = 0
    regrets: List[float] = []
    spearmans: List[float] = []
    concordances: List[float] = []
    controller_enabled = 0
    controller_matched = 0
    for row in rows:
        within = row["within_step"]
        winners = [int(index) for index in within["best_mean_probe_loss_arm_indices"]]
        if not winners or any(index not in range(5) for index in winners):
            raise ValueError("invalid per-step winner set")
        for index in winners:
            best_counts[index] += 1
            fractional_winner_shares[index] += 1.0 / len(winners)
        c_mse_best += int(2 in winners)
        c_mse_unique += int(winners == [2])
        regrets.append(_finite("c_mse regret", within["c_mse_mean_probe_loss_regret"]))
        rho = within.get("spearman_theory_mse_vs_mean_probe_loss")
        if rho is not None:
            spearmans.append(_finite("Spearman", rho))
        concordance = within["pairwise_concordance"].get(
            "lower_mse_lower_loss_fraction"
        )
        if concordance is not None:
            concordances.append(_finite("concordance", concordance))
        controller = row.get("oracle_training_controller", {})
        if bool(controller.get("enabled")):
            controller_enabled += 1
            controller_matched += int(bool(controller.get("threshold_matches_target")))

    missing_steps = [
        step
        for step in range(steps[0], steps[-1] + 1)
        if step not in set(steps)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_type": "descriptive_every_step_oracle_mse_loss_alignment",
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "analysis_only_warning": (
            "NON-PRIVATE and descriptive. Consecutive steps from one trajectory "
            "are dependent and are not independent inferential replicates."
        ),
        "state_count": len(rows),
        "first_state_step": steps[0],
        "last_state_step": steps[-1],
        "missing_state_steps": missing_steps,
        "all_intermediate_steps_present": not missing_steps,
        "c_mse_best_or_tied_mean_probe_loss": {
            "count": c_mse_best,
            "fraction": c_mse_best / len(rows),
        },
        "c_mse_unique_best_mean_probe_loss": {
            "count": c_mse_unique,
            "fraction": c_mse_unique / len(rows),
        },
        "winner_by_threshold_ratio": [
            {
                "threshold_ratio": ratio,
                "best_or_tied_step_count": best_counts[index],
                "best_or_tied_step_fraction": best_counts[index] / len(rows),
                "fractional_winner_share": fractional_winner_shares[index],
                "fractional_winner_fraction": fractional_winner_shares[index]
                / len(rows),
            }
            for index, ratio in enumerate(EXPECTED_MULTIPLIERS)
        ],
        "c_mse_mean_probe_loss_regret": _sample_summary(regrets),
        "within_step_spearman": _sample_summary(spearmans),
        "within_step_lower_mse_lower_loss_concordance": _sample_summary(
            concordances
        ),
        "oracle_controller_audit": {
            "enabled_state_count": controller_enabled,
            "target_matched_state_count": controller_matched,
            "all_enabled_states_matched": controller_enabled == controller_matched,
        },
        "statistical_unit_warning": (
            "Use independent training trajectories, not steps, for confidence "
            "intervals or hypothesis tests."
        ),
    }


__all__ = [
    "EXPECTED_MULTIPLIERS",
    "EveryStepShadowWriter",
    "PRIVACY_CLASSIFICATION",
    "REALIZED_BATCH_REFERENCE",
    "analyze_compact_records",
    "full_owner_record",
    "load_compact_records",
    "summarize_shadow_report",
]
