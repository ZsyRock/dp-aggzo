#!/usr/bin/env python3
"""Resolve and launch fair baseline/SlaClip experiment pairs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dp_aggzo.paired import (  # noqa: E402
    ALLOWED_METHODS,
    PairConfigError,
    ResolvedPair,
    load_and_resolve_pair,
    run_resolved_pair,
    write_resolved_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Expand each base YAML into exactly baseline and slaclip arms, "
            "write a resolved manifest, and run the legacy RoBERTa wrapper."
        )
    )
    parser.add_argument(
        "configs",
        nargs="+",
        type=Path,
        help="One or more strict paired YAML configs.",
    )
    parser.add_argument(
        "--only",
        choices=ALLOWED_METHODS,
        default=None,
        help=(
            "Execute one arm only. The complete two-arm pair is still resolved "
            "and validated before execution."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write manifests and print commands without starting training.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Override launcher.output_root for every supplied config.",
    )
    return parser


def _dry_run_payload(pair: ResolvedPair, only: Optional[str]) -> dict:
    selected = pair.selected_arms(only)
    return {
        "pair_id": pair.pair_id,
        "config_hash": pair.config_hash,
        "privacy": {
            "accounting_scope": "per_arm_training_update_and_slack_releases",
            "model_update_accounting_enabled": True,
            "contains_non_private_data": (
                pair.shared_config["runtime"]["logging_mode"]
                == "diagnostic_non_private"
            ),
            "training_event_artifact_claim_eligible": (pair.per_arm_privacy_claim),
            "whole_output_artifact_dp_status": "not_established",
            "evaluation_data_assumption": "public_required_not_verified",
            "joint_release_requires_composition": True,
        },
        "manifest": str(pair.manifest_path),
        "selected_methods": [arm.method for arm in selected],
        "commands": [
            {
                "method": arm.method,
                "cwd": str(arm.cwd),
                "env": dict(sorted(arm.env.items())),
                "argv": list(arm.command),
            }
            for arm in selected
        ],
    }


def resolve_all(
    config_paths: Sequence[Path], output_root: Optional[Path]
) -> List[ResolvedPair]:
    """Resolve every config before allowing any subprocess to start."""

    return [
        load_and_resolve_pair(
            config_path,
            repo_root=REPO_ROOT,
            output_root=output_root,
        )
        for config_path in config_paths
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        pairs = resolve_all(args.configs, args.output_root)
        for pair in pairs:
            write_resolved_manifest(pair)

        if args.dry_run:
            print(
                json.dumps(
                    [_dry_run_payload(pair, args.only) for pair in pairs],
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
            return 0

        for pair in pairs:
            selected = pair.selected_arms(args.only)
            for arm in selected:
                print(
                    "Launching {} for pair {} from {}".format(
                        arm.method, arm.pair_id, pair.source_config
                    ),
                    flush=True,
                )
            run_resolved_pair(pair, only=args.only)
        return 0
    except PairConfigError as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        print(
            "paired run failed with exit code {}: {}".format(
                exc.returncode, " ".join(str(part) for part in exc.cmd)
            ),
            file=sys.stderr,
        )
        return int(exc.returncode or 1)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
