#!/usr/bin/env python3
"""Analyze the periodic-direction causal decomposition study."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any


def _metric(payload: dict[str, Any], name: str) -> float | None:
    value = payload.get(name)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _latest_state(root: Path) -> dict[str, Any]:
    states = list((root / "model_output").glob("checkpoint-*/trainer_state.json"))
    if not states:
        raise FileNotFoundError(f"no checkpoint state in {root}")
    loaded = [json.loads(path.read_text(encoding="utf-8")) for path in states]
    return max(loaded, key=lambda row: int(row["global_step"]))


def _eval_curve(root: Path) -> list[dict[str, float]]:
    state = _latest_state(root)
    curve = []
    for row in state.get("log_history", []):
        if "eval_loss" in row and "step" in row:
            curve.append({"step": int(row["step"]), "eval_loss": float(row["eval_loss"])})
    if not curve:
        raise ValueError(f"missing evaluation curve in {root}")
    return curve


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".analysis-", dir=path.parent, text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _delta(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ("f1", "em", "dev_f1", "dev_em", "final_eval_loss"):
        a, b = left.get(key), right.get(key)
        result[f"{key}_delta"] = None if a is None or b is None else a - b
    left_curve = {row["step"]: row["eval_loss"] for row in left["eval_curve"]}
    right_curve = {row["step"]: row["eval_loss"] for row in right["eval_curve"]}
    common = sorted(set(left_curve) & set(right_curve))
    result["eval_steps_compared"] = common
    result["eval_loss_delta_by_step"] = [left_curve[x] - right_curve[x] for x in common]
    result["eval_loss_win_rate"] = (
        None
        if not common
        else sum(left_curve[x] < right_curve[x] for x in common) / len(common)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    loaded: dict[tuple[str, int, int], dict[str, Any]] = {}
    for lane in manifest["design"]["lanes"]:
        root = args.output_root / lane["relative_dir"]
        if not (root / "LANE_COMPLETE").is_file():
            raise SystemExit(f"incomplete lane {lane['relative_dir']}")
        metrics = json.loads((root / "final_metrics.json").read_text(encoding="utf-8"))
        curve = _eval_curve(root)
        row = {
            "kind": lane["kind"],
            "period_length_T": int(lane["period_length_T"]),
            "seed_index": int(lane["seed_index"]),
            "f1": _metric(metrics, "f1"),
            "em": _metric(metrics, "em"),
            "dev_f1": _metric(metrics, "dev_f1"),
            "dev_em": _metric(metrics, "dev_em"),
            "eval_curve": curve,
            "final_eval_loss": curve[-1]["eval_loss"],
        }
        loaded[(lane["kind"], int(lane["period_length_T"]), int(lane["seed_index"]))] = row

    comparisons = []
    for seed in range(int(manifest["design"]["seed_count"])):
        # Persistence main effects, private and non-private.
        for kind in ("dp_fixed", "non_dp_mezo"):
            base = loaded[(kind, 1, seed)]
            for period in (4, 8):
                treatment = loaded[(kind, period, seed)]
                comparisons.append({
                    "question": f"{kind}_persistence",
                    "seed_index": seed,
                    "period_length_T": period,
                    "left": treatment,
                    "right": base,
                    "left_minus_right": _delta(treatment, base),
                })
        # Does a one-step-lag Signed decision transfer to a fresh z?
        treatment = loaded[("dp_signed_carry", 1, seed)]
        base = loaded[("dp_fixed", 1, seed)]
        comparisons.append({
            "question": "signed_carry_without_persistence",
            "seed_index": seed,
            "period_length_T": 1,
            "left": treatment,
            "right": base,
            "left_minus_right": _delta(treatment, base),
        })
        # Factorized controller components against the matched periodic fixed arm.
        for period in (4, 8):
            base = loaded[("dp_fixed", period, seed)]
            for kind in (
                "dp_signed_c_only_reset",
                "dp_signed_eta_only_reset",
                "dp_signed_joint_noreset",
            ):
                treatment = loaded[(kind, period, seed)]
                comparisons.append({
                    "question": f"{kind}_versus_fixed",
                    "seed_index": seed,
                    "period_length_T": period,
                    "left": treatment,
                    "right": base,
                    "left_minus_right": _delta(treatment, base),
                })

    summaries = []
    keys = sorted({(row["question"], row["period_length_T"]) for row in comparisons})
    for question, period in keys:
        rows = [
            row for row in comparisons
            if row["question"] == question and row["period_length_T"] == period
        ]
        summary: dict[str, Any] = {
            "question": question,
            "period_length_T": period,
            "seed_count": len(rows),
        }
        for key in ("f1_delta", "em_delta", "dev_f1_delta", "dev_em_delta", "final_eval_loss_delta"):
            values = [row["left_minus_right"][key] for row in rows]
            finite = [float(value) for value in values if value is not None]
            summary[f"mean_{key}"] = None if not finite else mean(finite)
            summary[f"positive_utility_rate_{key}"] = (
                None
                if not finite
                else sum((value > 0 if "loss" not in key else value < 0) for value in finite) / len(finite)
            )
        summaries.append(summary)

    _atomic(args.output, {
        "schema_version": 1,
        "claim_scope": "OPT-1.3B/SQuAD 512-step causal ablation",
        "lanes": list(loaded.values()),
        "comparisons": comparisons,
        "summaries": summaries,
        "prior_joint_reset_reference": manifest["design"]["prior_joint_reset_reference"],
    })
    print(json.dumps({"lane_count": len(loaded), "comparison_count": len(comparisons)}, sort_keys=True))


if __name__ == "__main__":
    main()
