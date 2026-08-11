#!/usr/bin/env python3
"""Analyze paired periodic Signed-SlaClip fixed/joint trajectories."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean, median
from typing import Any, Optional


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _metric(
    metrics: dict[str, Any], names: tuple[str, ...]
) -> Optional[float]:
    for name in names:
        value = metrics.get(name)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def _auc(values: list[float]) -> float:
    if not values:
        raise ValueError("loss trajectory is empty")
    if len(values) == 1:
        return values[0]
    return sum((left + right) / 2 for left, right in zip(values, values[1:])) / (len(values) - 1)


def _action(row: dict[str, Any], source: str) -> tuple[str, str] | None:
    oracle = row.get("oracle_ceta_non_private") or {}
    if source == "raw":
        choice = (oracle.get("raw_oracle") or {}).get("selected_choice")
    else:
        try:
            choice = oracle["shadows"]["signed_release_projected"]["factorized_decision"]["factorized_decision"]["families"]["joint"]
        except (KeyError, TypeError):
            choice = None
    if not isinstance(choice, dict) or choice.get("valid") is not True:
        return None
    return str(choice.get("c_action")), str(choice.get("eta_action"))


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".analysis-", dir=path.parent, text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_key = {}
    for lane in manifest["design"]["lanes"]:
        key = (int(lane["period_length_T"]), int(lane["seed_index"]))
        by_key.setdefault(key, {})[lane["mode"]] = lane

    pairs = []
    for (period, seed_index), modes in sorted(by_key.items()):
        if set(modes) != {"fixed", "joint"}:
            raise SystemExit(f"incomplete pair T={period} seed={seed_index}")
        loaded = {}
        for mode, lane in modes.items():
            root = args.output_root / lane["relative_dir"]
            events = _events(root / "model_output/privacy_events.jsonl")
            metrics = json.loads((root / "final_metrics.json").read_text(encoding="utf-8"))
            losses = [float(row["post_update_private_batch_loss"]) for row in events]
            loaded[mode] = {"events": events, "metrics": metrics, "losses": losses}
        fixed, joint = loaded["fixed"], loaded["joint"]
        if len(fixed["losses"]) != len(joint["losses"]):
            raise SystemExit("paired trajectory lengths differ")
        deltas = [j - f for f, j in zip(fixed["losses"], joint["losses"])]
        raw_signed = [(_action(row, "raw"), _action(row, "signed")) for row in joint["events"]]
        valid = [(raw, signed) for raw, signed in raw_signed if raw is not None and signed is not None]
        agreement = None if not valid else sum(raw == signed for raw, signed in valid) / len(valid)
        c_values = [float(row["C_before_step"]) for row in joint["events"]]
        eta_values = [float(row["eta_before_step"]) for row in joint["events"]]
        period_loss = {}
        for row, delta in zip(joint["events"], deltas):
            period_loss.setdefault(int(row["period_id"]), []).append(delta)
        fixed_f1 = _metric(fixed["metrics"], ("f1", "dev_f1"))
        joint_f1 = _metric(joint["metrics"], ("f1", "dev_f1"))
        fixed_em = _metric(fixed["metrics"], ("em", "dev_em"))
        joint_em = _metric(joint["metrics"], ("em", "dev_em"))
        pairs.append({
            "period_length_T": period,
            "seed_index": seed_index,
            "loss": {
                "fixed_auc": _auc(fixed["losses"]),
                "joint_auc": _auc(joint["losses"]),
                "joint_minus_fixed_auc": _auc(joint["losses"]) - _auc(fixed["losses"]),
                "joint_better_step_rate": sum(value < 0 for value in deltas) / len(deltas),
                "joint_minus_fixed_by_period": {str(key): mean(value) for key, value in period_loss.items()},
            },
            "utility": {
                "fixed_f1": fixed_f1, "joint_f1": joint_f1,
                "joint_minus_fixed_f1": None if fixed_f1 is None or joint_f1 is None else joint_f1-fixed_f1,
                "fixed_em": fixed_em, "joint_em": joint_em,
                "joint_minus_fixed_em": None if fixed_em is None or joint_em is None else joint_em-fixed_em,
            },
            "signed_fidelity": {
                "both_valid_rate": len(valid) / len(raw_signed),
                "exact_joint_action_agreement": agreement,
            },
            "trajectory": {
                "C_min": min(c_values), "C_max": max(c_values),
                "eta_min": min(eta_values), "eta_max": max(eta_values),
                "period_reset_count": sum(row.get("period_reset") is not None for row in joint["events"]),
            },
        })

    summaries = []
    for period in manifest["design"]["period_lengths_T"]:
        rows = [row for row in pairs if row["period_length_T"] == period]
        auc = [row["loss"]["joint_minus_fixed_auc"] for row in rows]
        f1 = [row["utility"]["joint_minus_fixed_f1"] for row in rows if row["utility"]["joint_minus_fixed_f1"] is not None]
        agreements = [row["signed_fidelity"]["exact_joint_action_agreement"] for row in rows if row["signed_fidelity"]["exact_joint_action_agreement"] is not None]
        valid = [row["signed_fidelity"]["both_valid_rate"] for row in rows]
        utility_pass = period > 1 and mean(auc) < 0 and sum(value < 0 for value in auc) >= 2
        final_pass = bool(f1) and mean(f1) >= 0 and sum(value >= 0 for value in f1) >= 2
        fidelity_pass = bool(agreements) and mean(agreements) >= 0.6 and mean(valid) >= 0.8
        summaries.append({
            "period_length_T": period,
            "mean_joint_minus_fixed_loss_auc": mean(auc),
            "loss_auc_win_rate": sum(value < 0 for value in auc) / len(auc),
            "mean_joint_minus_fixed_f1": None if not f1 else mean(f1),
            "f1_nonworse_rate": None if not f1 else sum(value >= 0 for value in f1) / len(f1),
            "mean_signed_exact_action_agreement": None if not agreements else mean(agreements),
            "mean_signed_both_valid_rate": mean(valid),
            "utility_gate": utility_pass,
            "terminal_f1_gate": final_pass,
            "signed_fidelity_gate": fidelity_pass,
            "supports_periodic_signed_slaclip": utility_pass and final_pass and fidelity_pass,
        })
    candidates = [row for row in summaries if row["period_length_T"] > 1]
    best = min(candidates, key=lambda row: row["mean_joint_minus_fixed_loss_auc"])
    payload = {
        "schema_version": 1,
        "privacy_classification": "OWNER_ONLY_NON_PRIVATE_ORACLE_ANALYSIS",
        "claim_scope": "64-step OPT-1.3B/SQuAD pilot; not a full-training superiority claim",
        "pair_count": len(pairs),
        "pairs": pairs,
        "period_summaries": summaries,
        "best_period_by_loss_auc": best["period_length_T"],
        "overall_support": any(row["supports_periodic_signed_slaclip"] for row in candidates),
        "interpretation": (
            "Support requires paired loss-AUC improvement on at least 2/3 seeds, "
            "non-worse terminal F1 on at least 2/3 seeds, and adequate agreement "
            "between raw-oracle and one-release projected Signed actions."
        ),
    }
    _atomic(args.output, payload)
    print(json.dumps({"overall_support": payload["overall_support"], "best_T": payload["best_period_by_loss_auc"]}, sort_keys=True))


if __name__ == "__main__":
    main()
