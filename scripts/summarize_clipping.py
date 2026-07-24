#!/usr/bin/env python3
"""Aggregate exact analysis-only clipping diagnostics from one training run."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Iterable, List, Mapping, Optional


def _finite(values: Iterable[object]) -> List[float]:
    result = []
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                result.append(number)
    return result


def _quantile(values: List[float], probability: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summary(values: Iterable[object]) -> Mapping[str, Optional[float]]:
    numbers = _finite(values)
    if not numbers:
        return {key: None for key in ("min", "p10", "p25", "median", "mean", "p75", "p90", "max", "std")}
    return {
        "min": min(numbers),
        "p10": _quantile(numbers, 0.10),
        "p25": _quantile(numbers, 0.25),
        "median": _quantile(numbers, 0.50),
        "mean": statistics.fmean(numbers),
        "p75": _quantile(numbers, 0.75),
        "p90": _quantile(numbers, 0.90),
        "max": max(numbers),
        "std": statistics.pstdev(numbers) if len(numbers) > 1 else 0.0,
    }


def _event_files(source: Path) -> List[Path]:
    if source.is_file():
        return [source]
    return sorted(source.rglob("privacy_events.jsonl"))


def summarize(source: Path) -> dict:
    files = _event_files(source)
    if not files:
        raise ValueError(f"no privacy_events.jsonl found under {source}")

    events = []
    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("event_type") == "training_mechanism_release":
                    event["_source"] = str(path)
                    event["_line"] = line_number
                    events.append(event)
    if not events:
        raise ValueError(f"no training mechanism events found under {source}")

    diagnostics = [event.get("non_private_diagnostics", {}) for event in events]
    if not all(isinstance(item, dict) for item in diagnostics):
        raise ValueError("malformed non_private_diagnostics payload")

    realized = [int(event.get("realized_batch_size", 0)) for event in events]
    clipped = [int(item.get("num_clipped", 0)) for item in diagnostics]
    total_realized = sum(realized)
    total_clipped = sum(clipped)
    final = events[-1]

    return {
        "schema_version": 1,
        "artifact_classification": "analysis_only_contains_exact_private_statistics",
        "source_files": [str(path) for path in files],
        "mechanism_steps": len(events),
        "first_step": int(events[0]["step"]),
        "last_step": int(final["step"]),
        "method": final.get("method"),
        "num_directions": final.get("num_directions"),
        "clip_threshold_used": final.get("clip_threshold_used"),
        "final_epsilon": final.get("epsilon"),
        "delta": final.get("delta"),
        "noise_multiplier": final.get("noise_multiplier"),
        "total_realized_examples": total_realized,
        "total_clipped_examples": total_clipped,
        "micro_average_exact_clipped_fraction": (
            None if total_realized == 0 else total_clipped / total_realized
        ),
        "per_step_exact_clipped_fraction": _summary(
            item.get("exact_clipped_fraction") for item in diagnostics
        ),
        "realized_batch_size": _summary(realized),
        "coefficient_norm_mean": _summary(
            item.get("coefficient_norm_summary", {}).get("mean")
            for item in diagnostics
        ),
        "coefficient_norm_p95": _summary(
            item.get("norm_quantiles", {}).get("p95") for item in diagnostics
        ),
        "clipping_relative_l2_error": _summary(
            item.get("clipping_relative_l2_error") for item in diagnostics
        ),
        "realized_signal_to_noise_l2_ratio": _summary(
            item.get("realized_signal_to_noise_l2_ratio") for item in diagnostics
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = summarize(args.source.resolve())
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
