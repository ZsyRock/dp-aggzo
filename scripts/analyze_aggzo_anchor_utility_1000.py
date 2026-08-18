#!/usr/bin/env python3
"""Aggregate m=16 anchor utility results."""
import argparse,json,math,os,tempfile
from pathlib import Path
from statistics import mean,stdev
CONTRASTS=(("anchor_signed_t8","fixed_t1"),("anchor_signed_t16","fixed_t1"),("anchor_signed_t8","anchor_fixed_t8"),("anchor_signed_t16","anchor_fixed_t16"),("anchor_fixed_t8","fixed_t1"),("anchor_fixed_t16","fixed_t1"))
def summary(v): return {"mean":mean(v),"sample_sd":stdev(v) if len(v)>1 else 0.0,"sem":stdev(v)/math.sqrt(len(v)) if len(v)>1 else 0.0,"values":v}
def main():
 p=argparse.ArgumentParser(); p.add_argument("--manifest",type=Path,required=True); p.add_argument("--output-root",type=Path,required=True); p.add_argument("--output",type=Path,required=True); a=p.parse_args(); manifest=json.loads(a.manifest.read_text()); rows={}
 for lane in manifest["design"]["lanes"]:
  root=a.output_root/lane["relative_dir"]
  if not (root/"LANE_COMPLETE").is_file(): raise SystemExit(f"incomplete {lane['relative_dir']}")
  metrics=json.loads((root/"final_metrics.json").read_text()); rows.setdefault(lane["seed_index"],{})[lane["name"]]={k:float(metrics[k]) for k in ("f1","em","dev_f1","dev_em")}
 methods={name:{metric:summary([rows[s][name][metric] for s in sorted(rows)]) for metric in ("f1","em","dev_f1","dev_em")} for name in manifest["design"]["configs"]}
 contrasts={}
 for left,right in CONTRASTS:
  contrasts[f"{left}_minus_{right}"]={}
  for metric in ("f1","em","dev_f1","dev_em"):
   values=[rows[s][left][metric]-rows[s][right][metric] for s in sorted(rows)]; contrasts[f"{left}_minus_{right}"][metric]={**summary(values),"positive_seed_rate":sum(x>0 for x in values)/len(values)}
 primary=[contrasts[f"anchor_signed_t{T}_minus_fixed_t1"]["f1"] for T in (8,16)]
 payload={"schema_version":1,"claim_scope":"1000-step OPT-1.3B/SQuAD; m16 DP-AggZO period anchors; three seeds","primary_endpoint":"test F1","per_seed":rows,"method_summaries":methods,"contrasts":contrasts,"anchor_signed_beats_fresh_fixed":any(x["mean"]>0 and x["positive_seed_rate"]>=2/3 for x in primary),"interpretation":"Same-T anchor Signed-minus-fixed isolates release-only C/eta control; anchor fixed-minus-fresh fixed measures the DP-AggZO direction-anchor contribution; anchor Signed-minus-fresh fixed tests the complete method."}
 a.output.parent.mkdir(parents=True,exist_ok=True,mode=0o700); fd,tmp=tempfile.mkstemp(prefix=".analysis-",dir=a.output.parent,text=True)
 with os.fdopen(fd,"w") as f: os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
 os.replace(tmp,a.output); print(json.dumps({"support":payload["anchor_signed_beats_fresh_fixed"]}))
if __name__=="__main__": main()
