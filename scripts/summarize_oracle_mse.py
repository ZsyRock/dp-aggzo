#!/usr/bin/env python3
"""Summarize five-C oracle shadow results across frozen model states."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dp_aggzo.oracle_artifacts import verify_snapshot  # noqa: E402


CLASSIFICATION = "analysis_only_contains_exact_private_training_statistics"


def _summary(values: Sequence[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "sample_std": None, "standard_error": None}
    mean = statistics.fmean(values)
    sample_std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "count": len(values),
        "mean": mean,
        "sample_std": sample_std,
        "standard_error": sample_std / math.sqrt(len(values)),
        "min": min(values),
        "max": max(values),
    }


def _average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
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


def _spearman(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_mean = statistics.fmean(left_ranks)
    right_mean = statistics.fmean(right_ranks)
    left_centered = [value - left_mean for value in left_ranks]
    right_centered = [value - right_mean for value in right_ranks]
    denominator = math.sqrt(
        math.fsum(value * value for value in left_centered)
        * math.fsum(value * value for value in right_centered)
    )
    if denominator == 0.0:
        return None
    return math.fsum(a * b for a, b in zip(left_centered, right_centered)) / denominator


def _snapshot_dirs(source: Path) -> List[Path]:
    checkpoint_root = source / "oracle_checkpoints"
    if not checkpoint_root.is_dir() and source.name == "oracle_checkpoints":
        checkpoint_root = source
    if not checkpoint_root.is_dir():
        candidates = sorted(source.rglob("oracle_checkpoints"))
        if len(candidates) != 1:
            raise ValueError(
                f"expected exactly one oracle_checkpoints directory under {source}"
            )
        checkpoint_root = candidates[0]
    return sorted(
        path for path in checkpoint_root.glob("state-step-*") if path.is_dir()
    )


def _pair_losses(rows: Iterable[Mapping[str, object]]) -> Dict[Tuple[int, int], float]:
    grouped: Dict[Tuple[int, int], List[float]] = {}
    for row in rows:
        key = (int(row["arm_index"]), int(row["antithetic_pair_index"]))
        grouped.setdefault(key, []).append(float(row["probe_loss"]))
    result = {}
    for key, values in grouped.items():
        if len(values) != 2:
            raise ValueError(f"pair {key} does not contain exactly two antithetic losses")
        result[key] = statistics.fmean(values)
    return result


def summarize(source: Path, *, expected_shadow_states: Optional[int] = None) -> dict:
    snapshots = _snapshot_dirs(source)
    if not snapshots:
        raise ValueError(f"no oracle snapshots found under {source}")
    state_reports = []
    final_archives = []
    ratios: Optional[Tuple[float, ...]] = None
    checkpoint_deltas: Dict[float, List[float]] = {}
    pooled_pair_deltas: Dict[float, List[float]] = {}
    flat_mse = []
    flat_loss_regret = []
    flat_direction_weighted_error = []
    flat_direction_weighted_loss_regret = []
    c_mse_best_state_count = 0

    for snapshot in snapshots:
        verification = verify_snapshot(snapshot)
        report_path = snapshot / "analysis" / "shadow_report.json"
        if not report_path.is_file():
            final_archives.append(
                {
                    "state_step": int(verification["state_step"]),
                    "snapshot": str(snapshot),
                }
            )
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("privacy_classification") != CLASSIFICATION:
            raise ValueError(f"unexpected privacy classification in {report_path}")
        arms = report["threshold_arms"]
        current_ratios = tuple(float(arm["threshold_ratio"]) for arm in arms)
        if ratios is None:
            ratios = current_ratios
        elif ratios != current_ratios:
            raise ValueError("threshold ratios differ across checkpoints")
        if current_ratios != (0.25, 0.5, 1.0, 1.5, 2.0):
            raise ValueError("oracle comparison does not contain the preregistered five C ratios")

        arm_mean_losses = [
            float(arm["antithetic_pair_summary"]["probe_loss"]["mean"])
            for arm in arms
        ]
        arm_mean_direction_weighted_errors: List[Optional[float]] = []
        arm_mean_release_only_regrets: List[Optional[float]] = []
        minimum = min(arm_mean_losses)
        c_mse_best = math.isclose(
            arm_mean_losses[2], minimum, rel_tol=1e-9, abs_tol=1e-12
        )
        c_mse_best_state_count += int(c_mse_best)
        pairs = _pair_losses(report["draw_rows"])
        num_pairs = int(report["cross_arm_summary"]["num_independent_pairs"])
        for arm_index, (ratio, arm) in enumerate(zip(current_ratios, arms)):
            delta = float(
                arm["antithetic_pair_summary"]["paired_probe_loss_delta_vs_c_mse"][
                    "mean"
                ]
            )
            checkpoint_deltas.setdefault(ratio, []).append(delta)
            pooled_pair_deltas.setdefault(ratio, []).extend(
                pairs[(arm_index, pair)] - pairs[(2, pair)]
                for pair in range(num_pairs)
            )
            flat_mse.append(float(arm["theory_expected_batch_reference"]["total_mse"]))
            flat_loss_regret.append(
                float(
                    arm["antithetic_pair_summary"][
                        "probe_loss_regret_vs_unclipped_expected_batch_size"
                    ]["mean"]
                )
            )
            pair_summary = arm["antithetic_pair_summary"]
            direction_summary = pair_summary.get(
                "direction_weighted_parameter_squared_error_vs_unclipped_expected_batch_size"
            )
            release_only_summary = pair_summary.get(
                "probe_loss_regret_vs_decay_only"
            )
            direction_mean = (
                None
                if not isinstance(direction_summary, Mapping)
                or direction_summary.get("mean") is None
                else float(direction_summary["mean"])
            )
            release_only_mean = (
                None
                if not isinstance(release_only_summary, Mapping)
                or release_only_summary.get("mean") is None
                else float(release_only_summary["mean"])
            )
            arm_mean_direction_weighted_errors.append(direction_mean)
            arm_mean_release_only_regrets.append(release_only_mean)
            if direction_mean is not None and release_only_mean is not None:
                flat_direction_weighted_error.append(direction_mean)
                flat_direction_weighted_loss_regret.append(release_only_mean)
        state_direction_loss_spearman = None
        if all(value is not None for value in arm_mean_direction_weighted_errors) and all(
            value is not None for value in arm_mean_release_only_regrets
        ):
            state_direction_loss_spearman = _spearman(
                [float(value) for value in arm_mean_direction_weighted_errors],
                [float(value) for value in arm_mean_release_only_regrets],
            )
        state_reports.append(
            {
                "state_step": int(report["checkpoint_context"]["state_step"]),
                "snapshot": str(snapshot),
                "c_mse": float(
                    report["oracle"]["primary_expected_batch_reference"]["threshold"]
                ),
                "c_mse_realized_batch_reference": float(
                    report["oracle"]["realized_mezo_reference_sensitivity"]["threshold"]
                ),
                "c_mse_is_best_or_tied_mean_probe_loss": c_mse_best,
                "arm_mean_probe_losses": arm_mean_losses,
                "arm_mean_direction_weighted_parameter_squared_errors": (
                    arm_mean_direction_weighted_errors
                ),
                "arm_mean_probe_loss_regrets_vs_decay_only": (
                    arm_mean_release_only_regrets
                ),
                "spearman_within_state": report["cross_arm_summary"].get(
                    "spearman_theory_total_mse_vs_mean_probe_loss_regret_to_unclipped_expected_batch_reference"
                ),
                "spearman_theory_coefficient_mse_vs_direction_weighted_parameter_error": report[
                    "cross_arm_summary"
                ].get(
                    "spearman_theory_coefficient_mse_vs_mean_direction_weighted_parameter_error"
                ),
                "spearman_direction_weighted_parameter_error_vs_probe_loss_regret_decay_only": state_direction_loss_spearman,
            }
        )

    if expected_shadow_states is not None and len(state_reports) != expected_shadow_states:
        raise ValueError(
            f"expected {expected_shadow_states} shadow states, found {len(state_reports)}"
        )
    if not state_reports or ratios is None:
        raise ValueError("snapshots contain no shadow reports")
    state_reports.sort(key=lambda item: item["state_step"])
    final_archives.sort(key=lambda item: item["state_step"])

    ratio_summaries = []
    for ratio in ratios:
        ratio_summaries.append(
            {
                "threshold_ratio": ratio,
                "is_c_mse": ratio == 1.0,
                "state_as_unit_paired_loss_delta_vs_c_mse": _summary(
                    checkpoint_deltas[ratio]
                ),
                "pooled_antithetic_pair_delta_descriptive_only": _summary(
                    pooled_pair_deltas[ratio]
                ),
            }
        )

    return {
        "schema_version": 1,
        "privacy_classification": CLASSIFICATION,
        "interpretation": (
            "Frozen one-step public-probe analysis. Each state is the primary "
            "cross-stage unit; pooled noise pairs are descriptive, not independent "
            "training trajectories."
        ),
        "source": str(source),
        "verified_snapshot_count": len(snapshots),
        "shadow_state_count": len(state_reports),
        "final_archive_count": len(final_archives),
        "threshold_ratios": list(ratios),
        "c_mse_best_or_tied_state_count": c_mse_best_state_count,
        "c_mse_not_best_state_count": len(state_reports) - c_mse_best_state_count,
        "spearman_all_state_arm_cells_theory_mse_vs_probe_loss_regret": _spearman(
            flat_mse, flat_loss_regret
        ),
        "spearman_all_state_arm_cells_direction_weighted_parameter_error_vs_probe_loss_regret_decay_only": _spearman(
            flat_direction_weighted_error,
            flat_direction_weighted_loss_regret,
        ),
        "ratio_summaries": ratio_summaries,
        "states": state_reports,
        "final_archives": final_archives,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--expected-shadow-states", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = summarize(
        args.source.resolve(), expected_shadow_states=args.expected_shadow_states
    )
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
