#!/usr/bin/env python3
"""Write the immutable top-level manifest for the two smallest paper models."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes(repo: Path) -> dict[str, str]:
    """Hash versioned and untracked source/config files used by this checkout."""
    candidates = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "ls-files",
            "-co",
            "--exclude-standard",
            "-z",
        ]
    ).decode().split("\0")
    source_suffixes = {".py", ".sh", ".yaml", ".yml"}
    result = {}
    for relative in sorted(item for item in candidates if item):
        path = repo / relative
        if path.is_file() and path.suffix.lower() in source_suffixes:
            result[relative] = sha256(path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--opt-model", type=Path, required=True)
    parser.add_argument("--squad", type=Path, required=True)
    parser.add_argument("--augment-existing", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    output_root = args.output_root.resolve()
    manifest_path = output_root / "submission_manifest.json"
    if manifest_path.exists() and not args.augment_existing:
        raise SystemExit(f"refusing to overwrite {manifest_path}")

    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--short"], text=True
    ).splitlines()
    hashes = source_hashes(repo)
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["schema_version"] = 2
        payload["manifest_augmented_utc"] = datetime.now(timezone.utc).isoformat()
        payload["repository"]["runtime_source_sha256"] = hashes
        manifest_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return 0

    opt_weight = args.opt_model.resolve() / "pytorch_model.bin"
    payload = {
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_classification": "analysis_only_contains_exact_private_statistics",
        "repository": {
            "path": str(repo),
            "commit": head,
            "git_status": status,
            "runtime_source_sha256": hashes,
        },
        "assets": {
            "roberta_large_revision": "722cf37b1afa9454edce342e7895e588b6ff1d59",
            "opt_1_3b": {
                "path": str(args.opt_model.resolve()),
                "revision": "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62",
                "weight_bytes": opt_weight.stat().st_size,
                "weight_sha256": sha256(opt_weight),
            },
            "squad": {
                "path": str(args.squad.resolve()),
                "source_revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
                "split_sizes": {"train": 87599, "validation": 10570},
            },
        },
        "runs": {
            "roberta355m_mnli": {
                "method": "baseline",
                "K": 64,
                "epsilon": 2.0,
                "delta": 1e-5,
                "sample_rate": 0.0416,
                "steps": 1000,
                "learning_rate": 8e-5,
                "zo_eps": 1e-3,
                "clip_threshold": 5.0,
                "seed": 42,
                "random_direction_seed": 100,
            },
            "opt1_3b_squad": {
                "method": "baseline",
                "K": 16,
                "epsilon": 2.0,
                "delta": 1e-5,
                "sample_rate": 0.064,
                "steps": 1000,
                "learning_rate": 1e-5,
                "zo_eps": 1e-3,
                "clip_threshold": 7.5,
                "train_dev_eval": [1000, 500, 1000],
                "seed": 0,
                "random_direction_seed": 100,
            },
        },
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
