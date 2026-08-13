#!/usr/bin/env python3
"""Analyze fixed/raw-oracle/noisy-Signed 512-step periodic triplets."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any, Optional


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _metric(metrics: dict[str, Any], names: tuple[str, ...]) -> Optional[float]:
    for name in names:
        value = metrics.get(name)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def _auc(values: list[float]) -> float:
    if len(values) < 2: raise ValueError("loss trajectory needs at least two points")
    return sum((a+b)/2 for a,b in zip(values,values[1:]))/(len(values)-1)


def _choice(row: dict[str, Any], source: str) -> tuple[str, str] | None:
    report = row.get("oracle_ceta_non_private") or {}
    if source == "live":
        choice = (report.get("live_controller") or {}).get("selected_choice")
    elif source == "raw_shadow":
        try:
            choice = report["shadows"]["raw_common_visible"]["factorized_decision"]["factorized_decision"]["families"]["joint"]
        except (KeyError, TypeError):
            choice = None
    else:
        raise ValueError(source)
    if not isinstance(choice, dict) or choice.get("valid") is not True: return None
    return str(choice.get("c_action")), str(choice.get("eta_action"))


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd,tmp=tempfile.mkstemp(prefix=".analysis-",dir=path.parent,text=True)
    with os.fdopen(fd,"w",encoding="utf-8") as stream:
        os.fchmod(stream.fileno(),0o600); json.dump(payload,stream,indent=2,sort_keys=True); stream.write("\n")
    os.replace(tmp,path)


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    grouped={}
    for lane in manifest["design"]["lanes"]:
        grouped.setdefault((int(lane["period_length_T"]),int(lane["seed_index"])),{})[lane["arm"]]=lane
    triplets=[]
    for (period,seed),arms in sorted(grouped.items()):
        if set(arms)!={"fixed","oracle","signed"}: raise SystemExit(f"incomplete triplet T={period} seed={seed}")
        loaded={}
        for arm,lane in arms.items():
            root=args.output_root/lane["relative_dir"]
            if not (root/"LANE_COMPLETE").is_file(): raise SystemExit(f"incomplete lane {lane['relative_dir']}")
            events=_events(root/"model_output/privacy_events.jsonl")
            metrics=json.loads((root/"final_metrics.json").read_text(encoding="utf-8"))
            losses=[float(row["post_update_private_batch_loss"]) for row in events]
            loaded[arm]={"events":events,"metrics":metrics,"losses":losses}
        if len({len(value["losses"]) for value in loaded.values()})!=1: raise SystemExit("triplet lengths differ")
        entry={"period_length_T":period,"seed_index":seed,"arms":{}}
        for arm,value in loaded.items():
            f1=_metric(value["metrics"],("f1","dev_f1")); em=_metric(value["metrics"],("em","dev_em"))
            entry["arms"][arm]={"loss_auc":_auc(value["losses"]),"f1":f1,"em":em}
        fixed=loaded["fixed"]; oracle=loaded["oracle"]; signed=loaded["signed"]
        comparisons={}
        for left,right,name in (("oracle","fixed","oracle_minus_fixed"),("signed","fixed","signed_minus_fixed"),("signed","oracle","signed_minus_oracle")):
            lv,rv=loaded[left],loaded[right]
            deltas=[a-b for a,b in zip(lv["losses"],rv["losses"])]
            lf=_metric(lv["metrics"],("f1","dev_f1")); rf=_metric(rv["metrics"],("f1","dev_f1"))
            le=_metric(lv["metrics"],("em","dev_em")); re=_metric(rv["metrics"],("em","dev_em"))
            comparisons[name]={
                "loss_auc_delta":_auc(lv["losses"])-_auc(rv["losses"]),
                "step_win_rate":sum(value<0 for value in deltas)/len(deltas),
                "f1_delta":None if lf is None or rf is None else lf-rf,
                "em_delta":None if le is None or re is None else le-re,
            }
        pairs=[(_choice(row,"raw_shadow"),_choice(row,"live")) for row in signed["events"]]
        valid=[pair for pair in pairs if pair[0] is not None and pair[1] is not None]
        comparisons["signed_action_fidelity"]={
            "both_valid_rate":len(valid)/len(pairs),
            "exact_joint_action_agreement":None if not valid else sum(a==b for a,b in valid)/len(valid),
        }
        entry["comparisons"]=comparisons
        entry["signed_trajectory"]={
            "C_min":min(float(row["C_before_step"]) for row in signed["events"]),
            "C_max":max(float(row["C_before_step"]) for row in signed["events"]),
            "eta_min":min(float(row["eta_before_step"]) for row in signed["events"]),
            "eta_max":max(float(row["eta_before_step"]) for row in signed["events"]),
            "reset_count":sum(row.get("period_reset") is not None for row in signed["events"]),
        }
        triplets.append(entry)

    summaries=[]
    for period in manifest["design"]["period_lengths_T"]:
        rows=[row for row in triplets if row["period_length_T"]==period]
        sf=[row["comparisons"]["signed_minus_fixed"] for row in rows]
        of=[row["comparisons"]["oracle_minus_fixed"] for row in rows]
        so=[row["comparisons"]["signed_minus_oracle"] for row in rows]
        fidelity=[row["comparisons"]["signed_action_fidelity"] for row in rows]
        sf_auc=[row["loss_auc_delta"] for row in sf]; sf_f1=[row["f1_delta"] for row in sf if row["f1_delta"] is not None]
        utility=mean(sf_auc)<0 and sum(value<0 for value in sf_auc)>=2
        terminal=bool(sf_f1) and mean(sf_f1)>=0 and sum(value>=0 for value in sf_f1)>=2
        agreement=[row["exact_joint_action_agreement"] for row in fidelity if row["exact_joint_action_agreement"] is not None]
        valid=[row["both_valid_rate"] for row in fidelity]
        fidelity_gate=bool(agreement) and mean(agreement)>=0.6 and mean(valid)>=0.8
        summaries.append({
            "period_length_T":period,"triplet_count":len(rows),
            "mean_signed_minus_fixed_loss_auc":mean(sf_auc),
            "signed_loss_auc_win_rate":sum(value<0 for value in sf_auc)/len(sf_auc),
            "mean_signed_minus_fixed_f1":None if not sf_f1 else mean(sf_f1),
            "signed_f1_nonworse_rate":None if not sf_f1 else sum(value>=0 for value in sf_f1)/len(sf_f1),
            "mean_oracle_minus_fixed_loss_auc":mean(row["loss_auc_delta"] for row in of),
            "mean_oracle_minus_fixed_f1":mean(row["f1_delta"] for row in of if row["f1_delta"] is not None),
            "mean_signed_minus_oracle_loss_auc":mean(row["loss_auc_delta"] for row in so),
            "mean_signed_action_agreement":None if not agreement else mean(agreement),
            "mean_signed_both_valid_rate":mean(valid),
            "signed_utility_gate":utility,"signed_terminal_f1_gate":terminal,
            "signed_fidelity_gate":fidelity_gate,
            "supports_release_driven_periodic_signed":utility and terminal and fidelity_gate,
        })
    best=min(summaries,key=lambda row:row["mean_signed_minus_fixed_loss_auc"])
    right=max(manifest["design"]["period_lengths_T"])
    payload={
        "schema_version":1,"privacy_classification":"OWNER_ONLY_NON_PRIVATE_CAUSAL_AUDIT",
        "claim_scope":"512-step OPT-1.3B/SQuAD three-seed pilot; not a final full-training claim",
        "triplet_count":len(triplets),"triplets":triplets,"period_summaries":summaries,
        "best_T_by_signed_loss_auc":best["period_length_T"],
        "right_boundary_best":best["period_length_T"]==right,
        "overall_release_driven_support":any(row["supports_release_driven_periodic_signed"] for row in summaries),
        "interpretation":(
            "Support requires noisy-Signed causal control to improve paired loss AUC on at least 2/3 seeds, "
            "produce non-worse terminal F1 on at least 2/3 seeds, and agree sufficiently with the raw oracle."
        ),
    }
    _atomic(args.output,payload)
    print(json.dumps({"overall_release_driven_support":payload["overall_release_driven_support"],"best_T":payload["best_T_by_signed_loss_auc"],"right_boundary_best":payload["right_boundary_best"]},sort_keys=True))


if __name__=="__main__": main()
