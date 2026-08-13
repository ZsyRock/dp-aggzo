#!/usr/bin/env python3
"""Create and verify the 512-step periodic Signed-controller study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PERIODS = (4, 8, 16, 32, 64)
ARMS = ("fixed", "oracle", "signed")
SEED_COUNT = 3
STEPS = 512
INITIAL_C = 10.0
INITIAL_ETA = 2e-6
PROFILE = "opt1.3b-squad-periodic-signed-live-512-v1"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _source_hash(repo: Path) -> dict[str, Any]:
    names = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z"]).decode().split("\0")
    digest = hashlib.sha256(); count = total = 0
    for name in sorted(value for value in names if value):
        path = repo / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        digest.update(name.encode()); digest.update(b"\0")
        digest.update(hashlib.sha256(data).digest())
        count += 1; total += len(data)
    return {"file_count": count, "total_bytes": total, "tree_sha256": digest.hexdigest()}


def _seeds(index: int) -> dict[str, int]:
    base = 193000 + index
    return {
        "train_seed": base,
        "direction_seed": base + 10000,
        "sampler_seed": base + 20000,
        "dp_noise_seed": base + 30000,
        "oracle_seed": base + 40000,
    }


def _lanes() -> list[dict[str, Any]]:
    lanes = []
    for period in PERIODS:
        for seed_index in range(SEED_COUNT):
            for arm in ARMS:
                lanes.append({
                    "period_length_T": period,
                    "seed_index": seed_index,
                    "arm": arm,
                    "relative_dir": f"lanes/T{period}/seed-{seed_index:02d}/{arm}",
                    "steps": STEPS,
                    "initial_C": INITIAL_C,
                    "initial_eta": INITIAL_ETA,
                    "seeds": _seeds(seed_index),
                })
    return lanes


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".manifest-", dir=path.parent, text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(payload, stream, indent=2, sort_keys=True); stream.write("\n")
    os.replace(temporary, path)


def _payload(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo.resolve(strict=True)
    model = args.opt_model.resolve(strict=True)
    squad = args.squad.resolve(strict=True)
    environment = args.python_environment.resolve(strict=True)
    required = (model / "config.json", model / "pytorch_model.bin", squad / "dataset_dict.json", environment / "bin/python")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing required assets: {missing}")
    lanes = _lanes()
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "run_id": args.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "privacy_classification": "OWNER_ONLY_NON_PRIVATE_CAUSAL_AUDIT",
        "privacy_note": (
            "The signed arm is causally release-only, but raw oracle shadows and "
            "raw scales are retained for diagnosis, so the complete artifact is non-private."
        ),
        "repository": {
            "path": str(repo), "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": _git(repo, "status", "--porcelain"),
            "source_tree": _source_hash(repo),
        },
        "assets": {"opt_model": str(model), "squad": str(squad), "python_environment": str(environment)},
        "design": {
            "name": "512-step periodic Signed SlaClip causal study",
            "period_lengths_T": list(PERIODS), "arms": list(ARMS),
            "seed_count": SEED_COUNT, "steps_per_lane": STEPS,
            "lane_count": len(lanes), "initial_C0": INITIAL_C,
            "initial_eta0": INITIAL_ETA, "controller_reset_each_period": True,
            "num_directions": 1, "signed_bins_K": 40,
            "selection_policy": "factorized_local",
            "arm_semantics": {
                "fixed": "persistent direction with fixed C0 and eta0",
                "oracle": "raw current-batch moments causally control next-step C and eta",
                "signed": "one actual noisy projected Signed release causally controls next-step C and eta",
            },
            "common_random_numbers": (
                "Within each T/seed triplet, all arms share training, direction, "
                "sampler, DP-noise, and diagnostic seeds."
            ),
            "primary_endpoints": [
                "paired signed-minus-fixed held-out loss AUC",
                "terminal signed-minus-fixed SQuAD F1 and EM",
                "oracle-minus-fixed headroom",
                "signed-minus-oracle retained benefit",
                "raw-oracle versus Signed live action agreement",
            ],
            "lanes": lanes,
            "checkpoint": {"save_steps": 64, "eval_steps": 64, "save_total_limit": 2, "resume_same_lane": True},
        },
        "execution": {
            "single_allocation": True, "job_array": False, "nodes": 1,
            "gpus": 1, "gpu_type": "A100", "partition": "a100",
            "cpus": 4, "memory_mib": 32768, "time_limit": "1-16:00:00",
            "lane_concurrency": 1, "nested_submissions": False,
            "runtime_basis": (
                "64-step lanes measured 12.5 minutes including evaluation; 512-step "
                "lanes are budgeted at 35 minutes, so 45 lanes require about 26.25 hours "
                "plus preflight, analysis, filesystem, and retry margin."
            ),
        },
    }


def _get(value: Any, path: str) -> Any:
    for token in path.split("."):
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id"); parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path); parser.add_argument("--python-environment", type=Path)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--emit-lanes", action="store_true"); parser.add_argument("--get")
    args = parser.parse_args(); path = args.output_root / "submission_manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if args.verify_existing:
            if manifest["profile"] != PROFILE: raise SystemExit("manifest profile mismatch")
            if manifest["repository"]["commit"] != _git(args.repo, "rev-parse", "HEAD"): raise SystemExit("manifest commit mismatch")
            if manifest["repository"]["source_tree"] != _source_hash(args.repo): raise SystemExit("manifest source tree mismatch")
    else:
        for name in ("run_id", "opt_model", "squad", "python_environment"):
            if getattr(args, name) is None: parser.error(f"--{name.replace('_', '-')} is required when creating")
        manifest = _payload(args); _atomic(path, manifest)
    if args.emit_lanes:
        for lane in manifest["design"]["lanes"]:
            seeds = lane["seeds"]
            print("\t".join(str(value) for value in (
                lane["relative_dir"], lane["arm"], lane["period_length_T"],
                lane["initial_C"], lane["initial_eta"], lane["steps"],
                seeds["train_seed"], seeds["direction_seed"], seeds["sampler_seed"],
                seeds["dp_noise_seed"], seeds["oracle_seed"],
            )))
    if args.get:
        value = _get(manifest, args.get)
        print(json.dumps(value) if isinstance(value, (dict, list)) else value)


if __name__ == "__main__": main()
