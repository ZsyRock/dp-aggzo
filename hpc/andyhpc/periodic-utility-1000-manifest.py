#!/usr/bin/env python3
"""Create/verify the direct 1000-step periodic Signed utility study."""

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


CONFIGS = (
    ("fixed_t1", "fixed", 1),
    ("fixed_t8", "fixed", 8),
    ("signed_t8", "signed", 8),
    ("fixed_t16", "fixed", 16),
    ("signed_t16", "signed", 16),
)
SEED_COUNT = 3
STEPS = 1000
PROFILE = "opt1.3b-squad-periodic-release-only-utility-1000-v1"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _source_hash(repo: Path) -> dict[str, Any]:
    names = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z"]).decode().split("\0")
    digest = hashlib.sha256(); count = total = 0
    for name in sorted(item for item in names if item):
        path = repo / name
        if not path.is_file():
            continue
        data = path.read_bytes(); digest.update(name.encode()); digest.update(b"\0")
        digest.update(hashlib.sha256(data).digest()); count += 1; total += len(data)
    return {"file_count": count, "total_bytes": total, "tree_sha256": digest.hexdigest()}


def _lanes() -> list[dict[str, Any]]:
    lanes = []
    # One complete seed block finishes before the next, yielding an early but
    # fully interpretable five-arm comparison without another Slurm submission.
    for seed_index in range(SEED_COUNT):
        base = 271000 + seed_index
        for name, arm, period in CONFIGS:
            lanes.append({
                "name": name,
                "arm": arm,
                "period_length_T": period,
                "seed_index": seed_index,
                "train_seed": base,
                "direction_seed": base + 10000,
                "relative_dir": f"lanes/seed-{seed_index:02d}/{name}",
                "steps": STEPS,
                "initial_C": 10.0,
                "initial_eta": 2e-6,
            })
    return lanes


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".manifest-", dir=path.parent, text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600); json.dump(payload, stream, indent=2, sort_keys=True); stream.write("\n")
    os.replace(temporary, path)


def _payload(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo.resolve(strict=True); model = args.opt_model.resolve(strict=True)
    squad = args.squad.resolve(strict=True); environment = args.python_environment.resolve(strict=True)
    required = (model / "config.json", model / "pytorch_model.bin", squad / "dataset_dict.json", environment / "bin/python")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing required assets: {missing}")
    lanes = _lanes()
    return {
        "schema_version": 1, "profile": PROFILE, "run_id": args.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "privacy_classification": "DP_RELEASE_ONLY_TRAINING_EVENTS_UNDER_STATED_ASSUMPTIONS",
        "repository": {"path": str(repo), "commit": _git(repo, "rev-parse", "HEAD"), "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"), "status_porcelain": _git(repo, "status", "--porcelain"), "source_tree": _source_hash(repo)},
        "assets": {"opt_model": str(model), "squad": str(squad), "python_environment": str(environment)},
        "design": {
            "name": "1000-step fresh-direction baseline versus periodic fixed and release-only Signed",
            "lane_count": len(lanes), "seed_count": SEED_COUNT, "steps_per_lane": STEPS,
            "initial_C0": 10.0, "initial_eta0": 2e-6, "num_directions": 1,
            "signed_bins_K": 40, "controller_reset_each_period": True,
            "configs": [name for name, _, _ in CONFIGS], "lanes": lanes,
            "primary_endpoint": "terminal held-out SQuAD F1",
            "secondary_endpoints": ["terminal held-out exact match", "signed controller C/eta trajectories"],
            "contrasts": [
                "signed_t8 - fixed_t1", "signed_t16 - fixed_t1",
                "fixed_t8 - fixed_t1", "fixed_t16 - fixed_t1",
                "signed_t8 - fixed_t8", "signed_t16 - fixed_t16",
            ],
            "privacy_note": (
                "Signed decisions use only one projected joint Gaussian release from the preceding step; "
                "raw scales, noiseless shadows, and private training losses are not logged."
            ),
            "randomness_note": (
                "Training and public direction seeds are repeated by seed index. DP noise and Poisson "
                "sampling use independent system-entropy streams, as required for claim-eligible runs."
            ),
            "checkpoint": {"save_steps": 100, "eval_steps": 100, "save_total_limit": 2, "resume_same_lane": True},
        },
        "execution": {"single_allocation": True, "job_array": False, "nodes": 1, "gpus": 1, "gpu_type": "A100", "partition": "a100", "cpus": 4, "memory_mib": 32768, "time_limit": "20:00:00", "lane_concurrency": 1, "nested_submissions": False},
    }


def _get(value: Any, path: str) -> Any:
    for token in path.split("."):
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True); parser.add_argument("--run-id")
    parser.add_argument("--opt-model", type=Path); parser.add_argument("--squad", type=Path)
    parser.add_argument("--python-environment", type=Path); parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--emit-lanes", action="store_true"); parser.add_argument("--get")
    args = parser.parse_args(); path = args.output_root / "submission_manifest.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if args.verify_existing:
            if payload["profile"] != PROFILE: raise SystemExit("manifest profile mismatch")
            if payload["repository"]["commit"] != _git(args.repo, "rev-parse", "HEAD"): raise SystemExit("manifest commit mismatch")
            if payload["repository"]["source_tree"] != _source_hash(args.repo): raise SystemExit("manifest source mismatch")
    else:
        for name in ("run_id", "opt_model", "squad", "python_environment"):
            if getattr(args, name) is None: parser.error(f"--{name.replace('_', '-')} is required when creating")
        payload = _payload(args); _atomic(path, payload)
    if args.emit_lanes:
        for lane in payload["design"]["lanes"]:
            print("\t".join(str(lane[key]) for key in ("relative_dir", "name", "arm", "period_length_T", "initial_C", "initial_eta", "steps", "train_seed", "direction_seed")))
    if args.get:
        value = _get(payload, args.get); print(json.dumps(value) if isinstance(value, (dict, list)) else value)


if __name__ == "__main__":
    main()
