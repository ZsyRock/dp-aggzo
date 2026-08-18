#!/usr/bin/env python3
"""Aggregate the direct 1000-step fresh-direction utility comparison."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean, stdev
from typing import Any


CONTRASTS = (
    ("signed_t8", "fixed_t1"), ("signed_t16", "fixed_t1"),
    ("fixed_t8", "fixed_t1"), ("fixed_t16", "fixed_t1"),
    ("signed_t8", "fixed_t8"), ("signed_t16", "fixed_t16"),
)


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".analysis-", dir=path.parent, text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600); json.dump(payload, stream, indent=2, sort_keys=True); stream.write("\n")
    os.replace(temporary, path)


def _summary(values: list[float]) -> dict[str, float]:
    return {"mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else 0.0, "sem": stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0, "min": min(values), "max": max(values)}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows: dict[int, dict[str, dict[str, Any]]] = {}
    for lane in manifest["design"]["lanes"]:
        root = args.output_root / lane["relative_dir"]
        if not (root / "LANE_COMPLETE").is_file(): raise SystemExit(f"incomplete lane: {lane['relative_dir']}")
        metrics = json.loads((root / "final_metrics.json").read_text(encoding="utf-8"))
        record = {key: float(metrics[key]) for key in ("f1", "em", "dev_f1", "dev_em")}
        if lane["arm"] == "signed":
            events = [json.loads(line) for line in (root / "model_output/privacy_events.jsonl").read_text(encoding="utf-8").splitlines() if line]
            record["C_min"] = min(float(event["C_before_step"]) for event in events)
            record["C_max"] = max(float(event["C_before_step"]) for event in events)
            record["eta_min"] = min(float(event["eta_before_step"]) for event in events)
            record["eta_max"] = max(float(event["eta_before_step"]) for event in events)
            record["fallback_rate"] = mean(bool((event.get("signed_release_ceta") or {}).get("live_controller", {}).get("fallback")) for event in events)
        rows.setdefault(int(lane["seed_index"]), {})[lane["name"]] = record
    expected = set(manifest["design"]["configs"])
    if any(set(group) != expected for group in rows.values()): raise SystemExit("incomplete seed block")

    methods = {}
    for name in sorted(expected):
        methods[name] = {metric: _summary([rows[seed][name][metric] for seed in sorted(rows)]) for metric in ("f1", "em", "dev_f1", "dev_em")}
    contrasts = {}
    for left, right in CONTRASTS:
        key = f"{left}_minus_{right}"
        contrasts[key] = {}
        for metric in ("f1", "em", "dev_f1", "dev_em"):
            deltas = [rows[seed][left][metric] - rows[seed][right][metric] for seed in sorted(rows)]
            contrasts[key][metric] = {**_summary(deltas), "positive_seed_rate": sum(value > 0 for value in deltas) / len(deltas), "values": deltas}
    primary = [contrasts[f"signed_t{period}_minus_fixed_t1"]["f1"] for period in (8, 16)]
    payload = {
        "schema_version": 1,
        "claim_scope": "1000-step OPT-1.3B/SQuAD, three independent DP runs per method",
        "primary_endpoint": "test F1",
        "seed_count": len(rows), "per_seed": rows, "method_summaries": methods, "contrasts": contrasts,
        "periodic_signed_beats_fresh_direction_fixed": any(item["mean"] > 0 and item["positive_seed_rate"] >= 2 / 3 for item in primary),
        "interpretation": (
            "The central claim receives pilot support only if Signed T=8 or T=16 exceeds original fresh-direction fixed T=1 in mean test F1 and in at least two of three seed blocks. "
            "Same-T contrasts isolate the controller contribution; fixed-T versus fixed-T1 contrasts isolate direction persistence."
        ),
    }
    _atomic(args.output, payload); print(json.dumps({"support": payload["periodic_signed_beats_fresh_direction_fixed"]}, sort_keys=True))


if __name__ == "__main__":
    main()
