#!/usr/bin/env python3
"""Immutable preregistration and completion record for the K1 loss experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from write_oracle_mse_manifest import (
    OFFICIAL_ARTIFACT_COMMIT,
    OFFICIAL_README,
    PAPER_URL,
    _git,
    _sha256_file,
    _sha256_json,
    _write_json_exclusive,
    _write_text_exclusive,
    asset_inventory,
    checkout_hashes,
    git_status,
)


PROFILE = "opt1.3b-squad-k1-realized-b-loss-alignment-v1"
CLASSIFICATION = "analysis_only_contains_exact_private_training_statistics"
TRAJECTORY_COUNT = 12
SHADOW_STEPS = [0, 100, 500, 900, 999]
EXPECTED_SNAPSHOTS = [
    "state-step-000000-initial",
    "state-step-000100-early",
    "state-step-000500-middle",
    "state-step-000900-late",
    "state-step-000999-late",
]
SEED_DOMAINS = (
    "direction",
    "sampler",
    "dp_noise",
    "oracle_noise",
    "smoke_direction",
    "smoke_sampler",
    "smoke_dp_noise",
    "smoke_oracle_noise",
)


def _derived_seed(trajectory_id: int, domain: str) -> int:
    if trajectory_id not in range(TRAJECTORY_COUNT):
        raise ValueError("trajectory_id is out of range")
    if domain not in SEED_DOMAINS:
        raise ValueError(f"unknown seed domain: {domain}")
    payload = f"{PROFILE}:trajectory={trajectory_id}:domain={domain}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    value = int.from_bytes(digest, "big") & ((1 << 63) - 1)
    # The public direction path intentionally uses NumPy RandomState for
    # compatibility with the paper artifact, so leave headroom for +step.
    if domain in {"direction", "smoke_direction"}:
        return value % (2**32 - 10_000)
    return value


def _seed_table() -> list[dict[str, Any]]:
    return [
        {
            "trajectory_id": trajectory_id,
            **{
                domain: _derived_seed(trajectory_id, domain)
                for domain in SEED_DOMAINS
            },
        }
        for trajectory_id in range(TRAJECTORY_COUNT)
    ]


def _compact_inventory(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": value["path"],
        "file_count": value["file_count"],
        "total_bytes": value["total_bytes"],
        "tree_sha256": value["tree_sha256"],
    }


def build_payload(repo: Path, opt_model: Path, squad: Path) -> dict[str, Any]:
    lane_count = int(os.environ.get("ALIGN_LANE_COUNT", "1"))
    if lane_count not in {1, 2}:
        raise ValueError("ALIGN_LANE_COUNT must be 1 or 2")
    time_limit = os.environ.get("ALIGN_TIME_LIMIT", "12:00:00")
    memory = os.environ.get("ALIGN_MEMORY", f"{96 * lane_count}G")
    hashes = checkout_hashes(repo)
    opt_inventory = asset_inventory(opt_model)
    squad_inventory = asset_inventory(squad)
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_classification": CLASSIFICATION,
        "warning": (
            "Owner-only non-private diagnostic containing exact signed training "
            "coefficients and counterfactual losses."
        ),
        "repository": {
            "path": str(repo),
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "branch", "--show-current"),
            "git_status": git_status(repo),
            "checkout_file_sha256": hashes,
            "checkout_tree_sha256": _sha256_json(hashes),
            "is_complete_per_run_source_snapshot": True,
        },
        "provenance": {
            "paper": PAPER_URL,
            "official_artifact_readme": OFFICIAL_README,
            "official_artifact_commit": OFFICIAL_ARTIFACT_COMMIT,
            "configuration_note": (
                "The official artifact identifies K=1 as DP-ZO and publishes "
                "C=200, LR=2e-6 for its K1 RoBERTa/MNLI baseline, but publishes "
                "no OPT/SQuAD K1 hyperparameters. This controlled OPT experiment "
                "uses those K1 update-scale values and is a loss-alignment study, "
                "not a claimed paper OPT-K1 reproduction."
            ),
        },
        "assets": {
            "opt_1_3b": {
                **_compact_inventory(opt_inventory),
                "revision": "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62",
            },
            "squad": {
                **_compact_inventory(squad_inventory),
                "source_revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
                "split_sizes": {"train": 87599, "validation": 10570},
            },
        },
        "training": {
            "model": "OPT-1.3B",
            "task": "SQuAD",
            "method": "DP-ZO = DP-AggZO with K=1",
            "num_directions_K": 1,
            "target_epsilon": 2.0,
            "delta": 1e-5,
            "poisson_sample_rate": 0.064,
            "expected_batch_size": 64.0,
            "training_clip_threshold": 200.0,
            "learning_rate": 2e-6,
            "zo_eps": 1e-3,
            "max_steps": 1000,
            "train_dev_eval_examples": [1000, 500, 1000],
            "model_and_data_seed": 0,
            "privacy_rng_mode": "reproducible_non_private",
            "logging_mode": "diagnostic_non_private",
            "trajectory_count": TRAJECTORY_COUNT,
            "trajectory_seed_table": _seed_table(),
        },
        "preregistration": {
            "question": (
                "Does the exact coefficient-MSE threshold maximize, or at least "
                "reliably improve, the probability and magnitude of one-step "
                "public-probe loss decrease relative to other thresholds?"
            ),
            "primary_non_dp_target": (
                "ordinary MeZO coefficient sum(a_i)/realized_batch_size"
            ),
            "secondary_mechanism_target": (
                "DP mechanism normalization sum(a_i)/expected_batch_size"
            ),
            "threshold_ratios_to_selected_c_mse": [0.25, 0.5, 1.0, 1.5, 2.0],
            "shadow_state_steps": SHADOW_STEPS,
            "noise_pairs_per_state": 8,
            "noise_design": (
                "common-random-number Gaussian draws with 8 antithetic +/- pairs"
            ),
            "fixed_public_probe_batches": 4,
            "public_probe_eval_batch_size": 32,
            "independent_population_unit": "trajectory seed",
            "nested_non_independent_units": [
                "five checkpoints within trajectory",
                "eight antithetic noise pairs within checkpoint",
                "four fixed public-probe batches",
            ],
            "primary_estimands": [
                "trajectory-level equal-state mean loss delta: C_MSE minus each other arm",
                "trajectory-level actual-draw probability C_MSE is the lowest-loss arm",
                "trajectory-level actual-draw probability each arm decreases loss versus decay-only",
                "actual-draw mean absolute and squared loss distance to non-DP MeZO",
            ],
            "probability_estimation_rule": (
                "compute each event separately on the +/- Gaussian draws, average "
                "the two indicators within each antithetic pair, then use the "
                "pair as the independent Monte Carlo cluster; never use a Wilson "
                "interval or threshold the pair-average loss"
            ),
            "interpretation_limit": (
                "The experiment can support or refute an empirical distributional "
                "claim for this setup; it cannot prove a universal loss theorem."
            ),
            "snapshot_mode": (
                "analysis-only states omit model weights; the standard final "
                "Trainer checkpoint set preserves the selected best/last model"
            ),
        },
        "execution": {
            "single_slurm_allocation": True,
            "preflight_inside_same_allocation": True,
            "nodes": 1,
            "tasks": lane_count,
            "gpus": lane_count,
            "gpu_type": "H200",
            "partitions": ["quad_h200", "dual_h200"],
            "cpus_per_task": 8,
            "memory": memory,
            "time_limit": time_limit,
            "expected_snapshot_names_per_trajectory": EXPECTED_SNAPSHOTS,
        },
    }


def _load(output_root: Path) -> dict[str, Any]:
    manifest = output_root / "submission_manifest.json"
    digest = output_root / "submission_manifest.sha256"
    if not manifest.is_file() or not digest.is_file():
        raise SystemExit(f"missing manifest under {output_root}")
    expected = digest.read_text(encoding="utf-8").strip()
    actual = _sha256_file(manifest)
    if actual != expected:
        raise SystemExit("submission manifest hash drift")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("profile") != PROFILE:
        raise SystemExit("unexpected loss-alignment manifest schema/profile")
    return payload


def verify_existing(repo: Path, output_root: Path) -> dict[str, Any]:
    payload = _load(output_root)
    expected_repo = payload["repository"]
    hashes = checkout_hashes(repo)
    failures = []
    if _git(repo, "rev-parse", "HEAD") != expected_repo["commit"]:
        failures.append("source commit changed")
    if git_status(repo) != expected_repo["git_status"]:
        failures.append("source Git status changed")
    if _sha256_json(hashes) != expected_repo["checkout_tree_sha256"]:
        failures.append("source checkout content changed")
    for name in ("opt_1_3b", "squad"):
        expected_asset = payload["assets"][name]
        if asset_inventory(Path(expected_asset["path"]))["tree_sha256"] != expected_asset[
            "tree_sha256"
        ]:
            failures.append(f"{name} asset tree changed")
    if failures:
        raise SystemExit("verification failed: " + "; ".join(failures))
    print(
        "loss-alignment source verified: commit={} files={} tree_sha256={}".format(
            expected_repo["commit"], len(hashes), expected_repo["checkout_tree_sha256"]
        )
    )
    return payload


def _get(payload: Mapping[str, Any], dotted_name: str) -> Any:
    value: Any = payload
    for component in dotted_name.split("."):
        if not isinstance(value, Mapping) or component not in value:
            raise SystemExit(f"manifest field does not exist: {dotted_name}")
        value = value[component]
    if isinstance(value, (dict, list)):
        print(json.dumps(value, separators=(",", ":"), sort_keys=True))
    else:
        print(value)
    return value


def finalize(
    repo: Path,
    output_root: Path,
    *,
    smoke_exit_code: int,
    lanes_exit_code: int,
    analysis_exit_code: int,
) -> int:
    payload = _load(output_root)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from dp_aggzo.oracle_artifacts import verify_snapshot

    failures = []
    for name, code in (
        ("preflight", smoke_exit_code),
        ("trajectory lanes", lanes_exit_code),
        ("aggregate analysis", analysis_exit_code),
    ):
        if code != 0:
            failures.append(f"{name} exited with code {code}")

    verified_snapshots = 0
    completed_trajectories = 0
    for trajectory_id in range(TRAJECTORY_COUNT):
        run_root = output_root / f"trajectory-{trajectory_id:02d}"
        required = [
            run_root / "final_metrics.json",
            run_root / "oracle_loss_alignment_summary.json",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        checkpoint_weights = [
            path
            for path in sorted(
                (run_root / "model_output").glob("checkpoint-*/pytorch_model.bin")
            )
            if path.is_file() and path.stat().st_size > 1_000_000_000
        ]
        if not checkpoint_weights:
            missing.append(
                str(run_root / "model_output" / "checkpoint-*/pytorch_model.bin")
            )
        if missing:
            failures.append(
                f"trajectory {trajectory_id} missing outputs: " + ", ".join(missing)
            )
            continue
        trajectory_ok = True
        for snapshot_name in EXPECTED_SNAPSHOTS:
            snapshot = run_root / "model_output" / "oracle_checkpoints" / snapshot_name
            try:
                verify_snapshot(snapshot)
            except Exception as exc:
                failures.append(
                    f"trajectory {trajectory_id} snapshot {snapshot_name}: "
                    f"{type(exc).__name__}: {exc}"
                )
                trajectory_ok = False
            else:
                verified_snapshots += 1
        if trajectory_ok:
            completed_trajectories += 1

    aggregate = output_root / "aggregate_loss_alignment.json"
    if not aggregate.is_file():
        failures.append("missing aggregate_loss_alignment.json")
    completion = {
        "schema_version": 1,
        "profile": PROFILE,
        "artifact_classification": CLASSIFICATION,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": payload["repository"]["commit"],
        "source_tree_sha256": payload["repository"]["checkout_tree_sha256"],
        "preflight_exit_code": smoke_exit_code,
        "trajectory_lanes_exit_code": lanes_exit_code,
        "aggregate_analysis_exit_code": analysis_exit_code,
        "expected_trajectory_count": TRAJECTORY_COUNT,
        "completed_trajectory_count": completed_trajectories,
        "expected_shadow_snapshot_count": TRAJECTORY_COUNT * len(EXPECTED_SNAPSHOTS),
        "verified_shadow_snapshot_count": verified_snapshots,
        "failures": failures,
        "overall_success": not failures,
    }
    _write_json_exclusive(output_root / "completion_status.json", completion)
    print(json.dumps(completion, indent=2, sort_keys=True))
    return 0 if not failures else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--get")
    parser.add_argument("--get-seed", nargs=2, metavar=("TRAJECTORY_ID", "DOMAIN"))
    parser.add_argument("--smoke-exit-code", type=int, default=0)
    parser.add_argument("--lanes-exit-code", type=int, default=0)
    parser.add_argument("--analysis-exit-code", type=int, default=0)
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    selected = sum(
        bool(value)
        for value in (args.verify_existing, args.finalize, args.get, args.get_seed)
    )
    if selected > 1:
        parser.error("choose exactly one operation")
    if args.get_seed:
        _load(output_root)
        trajectory_id = int(args.get_seed[0])
        print(_derived_seed(trajectory_id, args.get_seed[1]))
        return 0
    if args.get:
        _get(_load(output_root), args.get)
        return 0
    if args.repo is None:
        parser.error("--repo is required for create, verify, and finalize")
    repo = args.repo.resolve()
    if args.verify_existing:
        verify_existing(repo, output_root)
        return 0
    if args.finalize:
        return finalize(
            repo,
            output_root,
            smoke_exit_code=args.smoke_exit_code,
            lanes_exit_code=args.lanes_exit_code,
            analysis_exit_code=args.analysis_exit_code,
        )
    if args.opt_model is None or args.squad is None:
        parser.error("--opt-model and --squad are required when creating")
    manifest = output_root / "submission_manifest.json"
    digest = output_root / "submission_manifest.sha256"
    if manifest.exists() or digest.exists():
        raise SystemExit(f"refusing to overwrite manifest under {output_root}")
    payload = build_payload(repo, args.opt_model.resolve(), args.squad.resolve())
    _write_json_exclusive(manifest, payload)
    _write_text_exclusive(digest, _sha256_file(manifest) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
