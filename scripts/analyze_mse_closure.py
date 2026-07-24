#!/usr/bin/env python3
"""Reproduce the analysis-only DP-AggZO coefficient-MSE closure check.

For one mechanism event, let ``u`` be the unclipped aggregate normalized by
the public expected batch size, ``u_C`` its clipped counterpart, and
``xi ~ N(0, s^2 I_K)`` the sampled mechanism noise.  The logged release is
``u_tilde = u_C + xi``.  Conditional on the frozen batch and directions,

    E ||u_tilde - u||^2 = ||u_C - u||^2 + K s^2.

This script compares that conditional expectation with the squared error of
the *actual* noise draws recorded during a diagnostic_non_private run.  It is
a runtime/accounting sanity check, not evidence that minimizing coefficient
MSE maximizes downstream task utility.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path
from typing import Iterable, List, Mapping, Sequence


ARTIFACT_CLASSIFICATION = (
    "analysis_only_contains_exact_private_training_statistics"
)


def _event_paths(source: Path) -> List[Path]:
    if source.is_file():
        return [source]
    return sorted(source.rglob("privacy_events.jsonl"))


def _squared_distance(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("diagnostic vectors have different dimensions")
    return math.fsum((float(a) - float(b)) ** 2 for a, b in zip(left, right))


def _training_events(source: Path) -> Iterable[Mapping[str, object]]:
    paths = _event_paths(source)
    if not paths:
        raise ValueError(f"no privacy_events.jsonl found under {source}")
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("event_type") != "training_mechanism_release":
                    continue
                event["_source"] = str(path)
                event["_line"] = line_number
                yield event


def analyze_source(source: Path, *, window_size: int = 100) -> dict:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    rows = []
    source_files = set()
    for event in _training_events(source):
        diagnostics = event.get("non_private_diagnostics")
        if not isinstance(diagnostics, dict):
            raise ValueError("event lacks non_private_diagnostics")
        vectors = diagnostics.get("direction_vectors")
        if not isinstance(vectors, dict):
            raise ValueError("event lacks diagnostic direction vectors")
        unclipped = vectors.get("unclipped_normalized_aggregate")
        clipped = vectors.get("clipped_normalized_aggregate")
        released = vectors.get("released_update")
        if not all(isinstance(value, list) for value in (unclipped, clipped, released)):
            raise ValueError(
                "event lacks unclipped/clipped/released coefficient vectors"
            )

        directions = int(event["num_directions"])
        noise_std = float(event["noise_std"])
        clipping_delta = float(diagnostics["clipping_delta_l2_norm"])
        clipping_bias_squared = clipping_delta * clipping_delta
        vector_clipping_bias_squared = _squared_distance(clipped, unclipped)
        expected_noise_energy = directions * noise_std * noise_std
        expected_mse = clipping_bias_squared + expected_noise_energy
        realized_noise_energy = _squared_distance(released, clipped)
        realized_mse = _squared_distance(released, unclipped)
        # For e=(u_C-u)+xi, this is exactly 2 (u_C-u)^T xi, up to
        # serialization/roundoff.  Its expectation is zero, but a single
        # realization can be large.
        realized_cross_term = (
            realized_mse - vector_clipping_bias_squared - realized_noise_energy
        )
        # Conditional on the frozen batch/directions, for isotropic Gaussian
        # noise xi~N(0,s^2 I_K):
        # Var(||d+xi||^2 - ||d||^2 - K*s^2)
        #   = 4*s^2*||d||^2 + 2*K*s^4.
        closure_residual_variance = (
            4.0 * noise_std * noise_std * vector_clipping_bias_squared
            + 2.0 * directions * noise_std**4
        )
        rows.append(
            {
                "step": int(event["step"]),
                "clipping_bias_squared": clipping_bias_squared,
                "vector_clipping_bias_squared": vector_clipping_bias_squared,
                "clipping_bias_squared_log_gap": (
                    clipping_bias_squared - vector_clipping_bias_squared
                ),
                "expected_noise_energy": expected_noise_energy,
                "realized_noise_energy": realized_noise_energy,
                "noise_energy_residual": (
                    realized_noise_energy - expected_noise_energy
                ),
                "realized_cross_term": realized_cross_term,
                "expected_mse": expected_mse,
                "realized_squared_error": realized_mse,
                "closure_residual": realized_mse - expected_mse,
                "closure_residual_variance": closure_residual_variance,
            }
        )
        source_files.add(str(event["_source"]))
    if not rows:
        raise ValueError(f"no training mechanism events found under {source}")

    def mean(key: str, items: Sequence[Mapping[str, float]] = rows) -> float:
        return statistics.fmean(float(item[key]) for item in items)

    residuals = [float(row["closure_residual"]) for row in rows]
    residual_std = statistics.stdev(residuals) if len(residuals) > 1 else 0.0
    residual_se = residual_std / math.sqrt(len(residuals))
    conditional_residual_se = math.sqrt(
        math.fsum(float(row["closure_residual_variance"]) for row in rows)
    ) / len(rows)
    expected_mean = mean("expected_mse")
    realized_mean = mean("realized_squared_error")
    windows = []
    for offset in range(0, len(rows), window_size):
        items = rows[offset : offset + window_size]
        windows.append(
            {
                "first_step": int(items[0]["step"]),
                "last_step": int(items[-1]["step"]),
                "events": len(items),
                "expected_mse_mean": mean("expected_mse", items),
                "realized_squared_error_mean": mean(
                    "realized_squared_error", items
                ),
                "realized_noise_energy_mean": mean(
                    "realized_noise_energy", items
                ),
                "realized_cross_term_mean": mean("realized_cross_term", items),
                "closure_residual_mean": mean("closure_residual", items),
            }
        )

    return {
        "schema_version": 1,
        "artifact_classification": ARTIFACT_CLASSIFICATION,
        "interpretation": (
            "conditional Gaussian MSE identity and implementation closure; "
            "not a downstream-utility validation"
        ),
        "source_files": sorted(source_files),
        "events": len(rows),
        "first_step": rows[0]["step"],
        "last_step": rows[-1]["step"],
        "mean_clipping_bias_squared": mean("clipping_bias_squared"),
        "mean_vector_clipping_bias_squared": mean(
            "vector_clipping_bias_squared"
        ),
        "max_abs_clipping_bias_squared_log_gap": max(
            abs(float(row["clipping_bias_squared_log_gap"])) for row in rows
        ),
        "mean_expected_noise_energy": mean("expected_noise_energy"),
        "mean_realized_noise_energy": mean("realized_noise_energy"),
        "mean_noise_energy_residual": mean("noise_energy_residual"),
        "mean_realized_cross_term": mean("realized_cross_term"),
        "mean_expected_mse": expected_mean,
        "mean_realized_squared_error": realized_mean,
        "mean_closure_residual": statistics.fmean(residuals),
        "relative_mean_closure_gap": (
            None
            if expected_mean == 0.0
            else (realized_mean - expected_mean) / expected_mean
        ),
        "closure_residual_standard_error": residual_se,
        "closure_residual_z_score": (
            None if residual_se == 0.0 else statistics.fmean(residuals) / residual_se
        ),
        "conditional_gaussian_residual_standard_error": conditional_residual_se,
        "conditional_gaussian_residual_z_score": (
            None
            if conditional_residual_se == 0.0
            else statistics.fmean(residuals) / conditional_residual_se
        ),
        "window_size": window_size,
        "windows": windows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = {
        "schema_version": 1,
        "artifact_classification": ARTIFACT_CLASSIFICATION,
        "runs": [
            analyze_source(source.resolve(), window_size=args.window_size)
            for source in args.sources
        ],
    }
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
