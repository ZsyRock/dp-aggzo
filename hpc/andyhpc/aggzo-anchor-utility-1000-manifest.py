#!/usr/bin/env python3
"""Manifest for m=16 DP-AggZO-anchor periodic utility experiments."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CONFIGS=(("fixed_t1","fixed",1,1),("anchor_fixed_t8","fixed",8,16),("anchor_signed_t8","signed",8,16),("anchor_fixed_t16","fixed",16,16),("anchor_signed_t16","signed",16,16))
SEEDS=3; STEPS=1000; PROFILE="opt1.3b-squad-dpaggzo-m16-rms-anchor-utility-1000-v2"
def git(repo,*args): return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
def source_hash(repo):
    names=subprocess.check_output(["git","-C",str(repo),"ls-files","-z"]).decode().split("\0"); h=hashlib.sha256(); count=total=0
    for name in sorted(x for x in names if x):
        path=repo/name
        if path.is_file():
            data=path.read_bytes(); h.update(name.encode()+b"\0"+hashlib.sha256(data).digest()); count+=1; total+=len(data)
    return {"file_count":count,"total_bytes":total,"tree_sha256":h.hexdigest()}
def lanes():
    result=[]
    for seed_index in range(SEEDS):
        base=311000+seed_index
        for name,arm,T,m in CONFIGS:
            result.append({"name":name,"arm":arm,"period_length_T":T,"anchor_m":m,"seed_index":seed_index,"train_seed":base,"direction_seed":base+10000,"relative_dir":f"lanes/seed-{seed_index:02d}/{name}","steps":STEPS,"initial_C":10.0,"initial_eta":2e-6})
    return result
def atomic(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700); fd,tmp=tempfile.mkstemp(prefix=".manifest-",dir=path.parent,text=True)
    with os.fdopen(fd,"w",encoding="utf-8") as f: os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
    os.replace(tmp,path)
def payload(args):
    repo=args.repo.resolve(strict=True); model=args.opt_model.resolve(strict=True); squad=args.squad.resolve(strict=True); env=args.python_environment.resolve(strict=True)
    missing=[str(p) for p in (model/"config.json",model/"pytorch_model.bin",squad/"dataset_dict.json",env/"bin/python") if not p.is_file()]
    if missing: raise FileNotFoundError(missing)
    rows=lanes()
    return {"schema_version":1,"profile":PROFILE,"run_id":args.run_id,"created_utc":datetime.now(timezone.utc).isoformat(),"privacy_classification":"DP_RELEASE_ONLY_TRAINING_EVENTS_UNDER_STATED_ASSUMPTIONS","repository":{"path":str(repo),"commit":git(repo,"rev-parse","HEAD"),"branch":git(repo,"rev-parse","--abbrev-ref","HEAD"),"status_porcelain":git(repo,"status","--porcelain"),"source_tree":source_hash(repo)},"assets":{"opt_model":str(model),"squad":str(squad),"python_environment":str(env)},"design":{"name":"m16 DP-AggZO model-space-RMS period anchor then m1 fixed or release-only Signed","lane_count":len(rows),"seed_count":SEEDS,"steps_per_lane":STEPS,"configs":[x[0] for x in CONFIGS],"lanes":rows,"anchor_semantics":"period step 0: one m=16 DP-AggZO joint release and unchanged model update; post-process the same release and public directions into a model-space coordinate-RMS-one anchor; steps 1..T-1: reuse that fixed anchor with m=1","controller_semantics":"anchor holds C0/eta0; first scalar Signed sketch at step 1 selects C/eta for step 2","primary_endpoint":"terminal SQuAD F1","contrasts":["anchor_signed_t8-fixed_t1","anchor_signed_t16-fixed_t1","anchor_signed_t8-anchor_fixed_t8","anchor_signed_t16-anchor_fixed_t16"],"checkpoint":{"save_steps":100,"eval_steps":100,"save_total_limit":2}},"execution":{"single_allocation":True,"job_array":False,"nodes":1,"gpus":1,"gpu_type":"A100","partition":"a100","cpus":4,"memory_mib":32768,"time_limit":"1-08:00:00","lane_count":len(rows),"lane_concurrency":1}}
def get(value,path):
    for token in path.split("."): value=value[int(token)] if isinstance(value,list) else value[token]
    return value
def main():
    p=argparse.ArgumentParser(); p.add_argument("--repo",type=Path,required=True); p.add_argument("--output-root",type=Path,required=True); p.add_argument("--run-id"); p.add_argument("--opt-model",type=Path); p.add_argument("--squad",type=Path); p.add_argument("--python-environment",type=Path); p.add_argument("--verify-existing",action="store_true"); p.add_argument("--emit-lanes",action="store_true"); p.add_argument("--get"); a=p.parse_args(); path=a.output_root/"submission_manifest.json"
    if path.exists():
        data=json.loads(path.read_text())
        if a.verify_existing and (data["profile"]!=PROFILE or data["repository"]["commit"]!=git(a.repo,"rev-parse","HEAD") or data["repository"]["source_tree"]!=source_hash(a.repo)): raise SystemExit("manifest/source mismatch")
    else:
        for name in ("run_id","opt_model","squad","python_environment"):
            if getattr(a,name) is None: p.error(f"--{name.replace('_','-')} required")
        data=payload(a); atomic(path,data)
    if a.emit_lanes:
        for row in data["design"]["lanes"]: print("\t".join(str(row[k]) for k in ("relative_dir","name","arm","period_length_T","anchor_m","initial_C","initial_eta","steps","train_seed","direction_seed")))
    if a.get:
        value=get(data,a.get); print(json.dumps(value) if isinstance(value,(dict,list)) else value)
if __name__=="__main__": main()
