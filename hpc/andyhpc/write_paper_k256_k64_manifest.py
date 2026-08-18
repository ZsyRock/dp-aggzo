#!/usr/bin/env python3
"""Create or verify the immutable K=256/K=64 paper-follow-up manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


OFFICIAL_ARTIFACT_COMMIT = "99f64026cf744be804da3dedfe025a6e199df82f"
OFFICIAL_README = (
    "https://github.com/erguteb/dp-aggzo/blob/"
    + OFFICIAL_ARTIFACT_COMMIT
    + "/README.md"
)
PAPER_URL = (
    "https://www.usenix.org/system/files/usenixsecurity25-bao-ergute.pdf"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes(repo: Path) -> Dict[str, str]:
    """Hash all tracked or untracked Python, shell, and YAML runtime sources."""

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
    suffixes = {".py", ".sh", ".yaml", ".yml"}
    result: Dict[str, str] = {}
    for relative in sorted(item for item in candidates if item):
        path = repo / relative
        if path.is_file() and path.suffix.lower() in suffixes:
            result[relative] = sha256(path)
    return result


def git_commit(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def git_status(repo: Path) -> List[str]:
    return subprocess.check_output(
        ["git", "-C", str(repo), "status", "--short"], text=True
    ).splitlines()


def verify_existing(repo: Path, manifest_path: Path) -> None:
    if not manifest_path.is_file():
        raise SystemExit("missing submission manifest: {}".format(manifest_path))
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    repository = payload.get("repository", {})
    expected_commit = repository.get("commit")
    actual_commit = git_commit(repo)
    if actual_commit != expected_commit:
        raise SystemExit(
            "source snapshot commit drift: expected {}, found {}".format(
                expected_commit, actual_commit
            )
        )

    expected = repository.get("runtime_source_sha256", {})
    actual = source_hashes(repo)
    if actual != expected:
        changed = sorted(
            path
            for path in set(expected) | set(actual)
            if expected.get(path) != actual.get(path)
        )
        preview = ", ".join(changed[:20])
        raise SystemExit(
            "source snapshot hash drift in {} file(s): {}".format(
                len(changed), preview
            )
        )
    print(
        "source snapshot verified: commit={} files={}".format(
            actual_commit, len(actual)
        )
    )


def build_payload(repo: Path, opt_model: Path, squad: Path) -> dict:
    opt_weight = opt_model / "pytorch_model.bin"
    return {
        "schema_version": 3,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": "official-artifact-follow-up-k256-k64",
        "artifact_classification": (
            "analysis_only_contains_exact_private_statistics"
        ),
        "repository": {
            "path": str(repo),
            "commit": git_commit(repo),
            "git_status": git_status(repo),
            "runtime_source_sha256": source_hashes(repo),
            "is_per_run_source_snapshot": True,
        },
        "provenance": {
            "paper": PAPER_URL,
            "official_artifact_readme": OFFICIAL_README,
            "official_artifact_commit": OFFICIAL_ARTIFACT_COMMIT,
            "roberta_parameter_note": (
                "The official artifact README explicitly gives this K=256, "
                "epsilon=6 reproduction command. It is not presented as the "
                "undisclosed winning K=256, epsilon=2 grid-search tuple."
            ),
        },
        "assets": {
            "roberta_large_revision": (
                "722cf37b1afa9454edce342e7895e588b6ff1d59"
            ),
            "opt_1_3b": {
                "path": str(opt_model),
                "revision": "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62",
                "weight_bytes": opt_weight.stat().st_size,
                "weight_sha256": sha256(opt_weight),
            },
            "squad": {
                "path": str(squad),
                "source_revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
                "split_sizes": {"train": 87599, "validation": 10570},
            },
        },
        "runs": {
            "roberta355m_mnli": {
                "method": "baseline",
                "K": 256,
                "epsilon": 6.0,
                "delta": 1e-5,
                "sample_rate": 0.0416,
                "steps": 1000,
                "learning_rate": 1e-4,
                "zo_eps": 1e-3,
                "clip_threshold": 2.5,
                "seed": 42,
                "random_direction_seed": 100,
                "run_test": True,
                "paper_target_test_accuracy": 0.782,
            },
            "opt1_3b_squad": {
                "method": "baseline",
                "K": 64,
                "epsilon": 2.0,
                "delta": 1e-5,
                "sample_rate": 0.064,
                "steps": 1000,
                "learning_rate": 6e-5,
                "zo_eps": 1e-3,
                "clip_threshold": 2.0,
                "train_dev_eval": [1000, 500, 1000],
                "seed": 0,
                "random_direction_seed": 100,
                "paper_target_test_f1": 0.783,
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    manifest_path = args.output_root.resolve() / "submission_manifest.json"
    if args.verify_existing:
        verify_existing(repo, manifest_path)
        return 0
    if manifest_path.exists():
        raise SystemExit("refusing to overwrite {}".format(manifest_path))
    if args.opt_model is None or args.squad is None:
        parser.error("--opt-model and --squad are required when creating a manifest")

    payload = build_payload(
        repo, args.opt_model.resolve(), args.squad.resolve()
    )
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
