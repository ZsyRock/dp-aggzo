#!/usr/bin/env python3
"""Create or verify the immutable MNLI main-reproduction manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


OFFICIAL_ARTIFACT_COMMIT = "99f64026cf744be804da3dedfe025a6e199df82f"
PAPER_URL = "https://www.usenix.org/system/files/usenixsecurity25-bao-ergute.pdf"
ARTIFACT_URL = "https://zenodo.org/records/15594622"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes(repo: Path) -> Dict[str, str]:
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
    return {
        relative: sha256(repo / relative)
        for relative in sorted(item for item in candidates if item)
        if (repo / relative).is_file()
        and (repo / relative).suffix.lower() in suffixes
    }


def git_commit(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def git_status(repo: Path) -> List[str]:
    return subprocess.check_output(
        ["git", "-C", str(repo), "status", "--short"], text=True
    ).splitlines()


def build_payload(repo: Path) -> dict:
    configs = [
        "mnli_dpzero_n1_eps2_analysis_test.yaml",
        "mnli_dpaggzo_n64_eps05_analysis_test.yaml",
        "mnli_dpaggzo_n64_eps1_analysis_test.yaml",
        "mnli_dpzero_n1_eps6_analysis_test.yaml",
        "mnli_dpaggzo_n64_eps6_analysis_test.yaml",
    ]
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": "official-artifact-mnli-main-reproduction-gaps",
        "artifact_classification": (
            "analysis_only_contains_exact_private_training_statistics"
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
            "artifact": ARTIFACT_URL,
            "official_artifact_commit": OFFICIAL_ARTIFACT_COMMIT,
            "scope": (
                "Missing official-artifact MNLI main-claim configurations that "
                "can be run with the assets already staged on AndyHPC. Existing "
                "completed K=64/epsilon=2 and K=256/epsilon=6 runs are not repeated."
            ),
        },
        "execution": {
            "one_node": True,
            "one_a100": True,
            "slurm_array": False,
            "lane_order": configs,
            "completed_lanes_are_idempotently_skipped": True,
        },
        "diagnostics": {
            "per_step_private_training_ledger": "privacy_events.jsonl",
            "public_evaluation_trajectory": "evaluation_events.jsonl",
            "raw_per_example_coefficients_saved": False,
        },
        "configs": {
            name: {
                "path": "hpc/andyhpc/configs/" + name,
                "sha256": sha256(repo / "hpc" / "andyhpc" / "configs" / name),
            }
            for name in configs
        },
    }


def verify_existing(repo: Path, manifest_path: Path) -> None:
    if not manifest_path.is_file():
        raise SystemExit("missing submission manifest: {}".format(manifest_path))
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = payload["repository"]["runtime_source_sha256"]
    actual = source_hashes(repo)
    if git_commit(repo) != payload["repository"]["commit"] or actual != expected:
        changed = sorted(
            path
            for path in set(expected) | set(actual)
            if expected.get(path) != actual.get(path)
        )
        raise SystemExit(
            "source snapshot differs from manifest: {}".format(
                ", ".join(changed[:20]) or "git commit"
            )
        )
    print("source snapshot verified: {} files".format(len(actual)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    path = args.output_root.resolve() / "submission_manifest.json"
    if args.verify_existing:
        verify_existing(repo, path)
        return 0
    if path.exists():
        raise SystemExit("refusing to overwrite {}".format(path))
    path.write_text(
        json.dumps(build_payload(repo), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    path.chmod(0o600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
