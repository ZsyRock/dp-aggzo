#!/usr/bin/env python3
"""Create and verify the periodic-direction causal ablation study."""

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


STEPS = 512
SEED_COUNT = 3
INITIAL_C = 10.0
INITIAL_ETA = 2e-6
PROFILE = "opt1.3b-squad-periodic-causal-ablation-512-v1"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True
    ).strip()


def _source_hash(repo: Path) -> dict[str, Any]:
    names = subprocess.check_output(
        ["git", "-C", str(repo), "ls-files", "-z"]
    ).decode().split("\0")
    digest = hashlib.sha256()
    count = total = 0
    for name in sorted(value for value in names if value):
        path = repo / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(data).digest())
        count += 1
        total += len(data)
    return {
        "file_count": count,
        "total_bytes": total,
        "tree_sha256": digest.hexdigest(),
    }


def _seeds(index: int) -> dict[str, int]:
    base = 193000 + index
    return {
        "train_seed": base,
        "direction_seed": base + 10000,
        "sampler_seed": base + 20000,
        "dp_noise_seed": base + 30000,
        "oracle_seed": base + 40000,
    }


def _lane(kind: str, period: int, seed_index: int) -> dict[str, Any]:
    settings = {
        "dp_fixed": ("dp", "fixed", False),
        "dp_signed_carry": ("dp", "joint", False),
        "dp_signed_c_only_reset": ("dp", "c_only", True),
        "dp_signed_eta_only_reset": ("dp", "eta_only", True),
        "dp_signed_joint_noreset": ("dp", "joint", False),
        "non_dp_mezo": ("non_dp", "fixed", False),
    }
    privacy, controller_mode, reset = settings[kind]
    return {
        "kind": kind,
        "privacy": privacy,
        "controller_mode": controller_mode,
        "reset_each_period": reset,
        "period_length_T": period,
        "seed_index": seed_index,
        "relative_dir": f"lanes/{kind}/T{period}/seed-{seed_index:02d}",
        "steps": STEPS,
        "initial_C": INITIAL_C,
        "initial_eta": INITIAL_ETA,
        "seeds": _seeds(seed_index),
    }


def _lanes() -> list[dict[str, Any]]:
    lanes: list[dict[str, Any]] = []
    for seed in range(SEED_COUNT):
        # T=1 separates original DP-MeZO from a release-driven controller
        # whose lag-one decision is intentionally carried to a fresh direction.
        lanes.append(_lane("dp_fixed", 1, seed))
        lanes.append(_lane("dp_signed_carry", 1, seed))
        # These DP arms isolate persistence, C-only, eta-only, and reset.
        for period in (4, 8):
            lanes.append(_lane("dp_fixed", period, seed))
            lanes.append(_lane("dp_signed_c_only_reset", period, seed))
            lanes.append(_lane("dp_signed_eta_only_reset", period, seed))
            lanes.append(_lane("dp_signed_joint_noreset", period, seed))
        # Ordinary MeZO establishes whether persistence helps without DP.
        for period in (1, 4, 8):
            lanes.append(_lane("non_dp_mezo", period, seed))
    return lanes


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(
        prefix=".manifest-", dir=path.parent, text=True
    )
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _payload(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo.resolve(strict=True)
    model = args.opt_model.resolve(strict=True)
    squad = args.squad.resolve(strict=True)
    environment = args.python_environment.resolve(strict=True)
    required = (
        model / "config.json",
        model / "pytorch_model.bin",
        squad / "dataset_dict.json",
        environment / "bin/python",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing required assets: {missing}")
    lanes = _lanes()
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "run_id": args.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "privacy_classification": "OWNER_ONLY_MIXED_CAUSAL_AUDIT",
        "repository": {
            "path": str(repo),
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": _git(repo, "status", "--porcelain"),
            "source_tree": _source_hash(repo),
        },
        "assets": {
            "opt_model": str(model),
            "squad": str(squad),
            "python_environment": str(environment),
        },
        "design": {
            "name": "periodic direction causal decomposition",
            "steps_per_lane": STEPS,
            "seed_count": SEED_COUNT,
            "lane_count": len(lanes),
            "initial_C0": INITIAL_C,
            "initial_eta0": INITIAL_ETA,
            "signed_bins_K": 40,
            "questions": {
                "persistence_without_privacy": "non_dp_mezo T={1,4,8}",
                "persistence_with_fixed_DP_control": "dp_fixed T={1,4,8}",
                "signed_without_direction_persistence": "dp_signed_carry T=1",
                "C_eta_components": "c_only_reset and eta_only_reset at T={4,8}",
                "period_reset": "joint_noreset versus prior joint_reset run",
            },
            "prior_joint_reset_reference": {
                "run_id": "20260813T011612-42ac9857-1xa100",
                "commit": "42ac98573641a464e1bfa3302ddb4b3c23ba8c61",
                "note": "Analysis joins by T and common-random-number seed after both runs complete.",
            },
            "lanes": lanes,
            "checkpoint": {
                "save_steps": 64,
                "eval_steps": 64,
                "save_total_limit": 2,
                "resume_same_lane": True,
            },
        },
        "execution": {
            "single_allocation": True,
            "job_array": False,
            "nodes": 1,
            "gpus": 1,
            "gpu_type": "A100",
            "partition": "a100",
            "cpus": 4,
            "memory_mib": 32768,
            "time_limit": "1-00:00:00",
            "lane_concurrency": 1,
            "nested_submissions": False,
            "runtime_basis": "39 sequential lanes at about 26 minutes each require about 17 hours plus preflight and margin.",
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
    parser.add_argument("--run-id")
    parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path)
    parser.add_argument("--python-environment", type=Path)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--emit-lanes", action="store_true")
    parser.add_argument("--get")
    args = parser.parse_args()
    path = args.output_root / "submission_manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if args.verify_existing:
            if manifest["profile"] != PROFILE:
                raise SystemExit("manifest profile mismatch")
            if manifest["repository"]["commit"] != _git(
                args.repo, "rev-parse", "HEAD"
            ):
                raise SystemExit("manifest commit mismatch")
            if manifest["repository"]["source_tree"] != _source_hash(args.repo):
                raise SystemExit("manifest source tree mismatch")
    else:
        for name in ("run_id", "opt_model", "squad", "python_environment"):
            if getattr(args, name) is None:
                parser.error(
                    f"--{name.replace('_', '-')} is required when creating"
                )
        manifest = _payload(args)
        _atomic(path, manifest)
    if args.emit_lanes:
        for lane in manifest["design"]["lanes"]:
            seeds = lane["seeds"]
            print(
                "\t".join(
                    str(value)
                    for value in (
                        lane["relative_dir"],
                        lane["kind"],
                        lane["period_length_T"],
                        lane["initial_C"],
                        lane["initial_eta"],
                        lane["steps"],
                        lane["controller_mode"],
                        str(lane["reset_each_period"]).lower(),
                        seeds["train_seed"],
                        seeds["direction_seed"],
                        seeds["sampler_seed"],
                        seeds["dp_noise_seed"],
                        seeds["oracle_seed"],
                    )
                )
            )
    if args.get:
        value = _get(manifest, args.get)
        print(json.dumps(value) if isinstance(value, (dict, list)) else value)


if __name__ == "__main__":
    main()
