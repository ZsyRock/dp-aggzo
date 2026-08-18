#!/usr/bin/env python3
"""Immutable preregistration and finalizer for the fixed-C10 loss grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


PROFILE = "opt1.3b-squad-k1-fixed-c10-broad-grid-loss-alignment-v1"
CLASSIFICATION = "analysis_only_contains_exact_private_training_statistics"
TRAJECTORY_COUNT = 6
EVERY_STEP_COUNT = 1000
FIXED_TRAINING_THRESHOLD = 10.0
COMPARISON_MULTIPLIERS = [
    0.125,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    2.0,
    3.0,
    4.0,
]
ABSOLUTE_THRESHOLDS = [10.0]
SHADOW_STEPS = [
    0,
    1,
    2,
    5,
    10,
    20,
    50,
    100,
    200,
    300,
    400,
    500,
    600,
    700,
    800,
    900,
    999,
]
EXPECTED_SNAPSHOTS = [
    "state-step-000000-initial",
    "state-step-000001-early",
    "state-step-000002-early",
    "state-step-000005-early",
    "state-step-000010-early",
    "state-step-000020-early",
    "state-step-000050-early",
    "state-step-000100-early",
    "state-step-000200-early",
    "state-step-000300-middle",
    "state-step-000400-middle",
    "state-step-000500-middle",
    "state-step-000600-middle",
    "state-step-000700-late",
    "state-step-000800-late",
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
    lane_count = int(os.environ.get("C10_GRID_LANE_COUNT", "2"))
    trajectory_count = int(os.environ.get("C10_GRID_TRAJECTORY_COUNT", "6"))
    if lane_count != 2 or trajectory_count != TRAJECTORY_COUNT:
        raise ValueError("formal profile requires two lanes and six trajectories")
    hashes = checkout_hashes(repo)
    opt_inventory = asset_inventory(opt_model)
    squad_inventory = asset_inventory(squad)
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_classification": CLASSIFICATION,
        "warning": (
            "Owner-only NON-PRIVATE diagnostic. The real model mechanism uses a "
            "fixed C=10 and never consumes the exact oracle threshold, but the "
            "saved shadow records contain exact private-batch statistics and use "
            "reproducible diagnostic noise. Do not publish this artifact as DP."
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
                "The official artifact does not publish an OPT/SQuAD K=1 "
                "hyperparameter tuple. This is a controlled fixed-C10 loss-grid "
                "diagnostic, not a claimed paper reproduction."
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
            "target_epsilon_nominal": 2.0,
            "delta": 1e-5,
            "poisson_sample_rate": 0.064,
            "expected_batch_size": 64.0,
            "noise_multiplier": 4.47265625,
            "fixed_clip_threshold": FIXED_TRAINING_THRESHOLD,
            "training_clip_threshold_policy": "constant_C_10_all_mechanism_steps",
            "oracle_training_controller_enabled": False,
            "learning_rate": 2e-6,
            "zo_eps": 1e-3,
            "max_steps": EVERY_STEP_COUNT,
            "train_dev_eval_examples": [1000, 500, 1000],
            "data_subset_seed": 0,
            "privacy_rng_mode": "reproducible_non_private",
            "logging_mode": "diagnostic_non_private",
            "privacy_claim": "none_for_owner_only_diagnostic_bundle",
            "accountant_semantics": (
                "one nominal accountant update per real mechanism step; shadow "
                "branches do not call the accountant"
            ),
            "trajectory_count": TRAJECTORY_COUNT,
            "trajectory_seed_table": _seed_table(),
        },
        "preregistration": {
            "question": (
                "On states visited by fixed-C10 K=1 DP-ZO, how do theoretical "
                "coefficient MSE, expected one-step public-probe loss, and the "
                "same-state non-DP MeZO loss vary across a broad C grid?"
            ),
            "primary_non_dp_target": (
                "ordinary same-state MeZO coefficient sum(a_i)/realized_batch_size"
            ),
            "every_step_comparison_multipliers_to_exact_c_mse": (
                COMPARISON_MULTIPLIERS
            ),
            "every_step_absolute_comparison_thresholds": ABSOLUTE_THRESHOLDS,
            "duplicate_threshold_rule": (
                "retain equal numeric thresholds as separately labelled relative "
                "and absolute preregistered arms"
            ),
            "oracle_threshold_search_min": 1e-8,
            "oracle_threshold_search_max": None,
            "actual_training_controller": {
                "enabled": False,
                "fixed_threshold": FIXED_TRAINING_THRESHOLD,
                "required_all_nonempty_steps": True,
            },
            "every_step_shadow": {
                "state_steps": "all_integer_states_0_through_999",
                "state_count": EVERY_STEP_COUNT,
                "noise_pairs_per_state": 2,
                "probe_batches_per_state": 1,
                "probe_selection": "fixed_prefix",
                "same_probe_hash_required_at_every_state": True,
                "persistence": "owner_only_compact_and_full_JSONL",
            },
            "strong_validation_state_steps": SHADOW_STEPS,
            "strong_validation_threshold_multipliers": [
                0.25,
                0.5,
                1.0,
                1.5,
                2.0,
            ],
            "strong_validation_absolute_thresholds": [],
            "strong_noise_pairs_per_state": 16,
            "strong_fixed_public_probe_batches": 4,
            "public_probe_eval_batch_size": 32,
            "noise_design": (
                "common-random-number antithetic +/- Gaussian pairs across all C "
                "arms, domain-separated from the real mechanism noise"
            ),
            "independent_population_unit": "randomized fixed-C10 training trajectory",
            "trajectory_reduction_rule": (
                "reduce the 1000 dependent states to one summary row per trajectory; "
                "only six trajectory rows enter population-level intervals"
            ),
            "required_per_step_references": [
                "no_update_frozen_theta",
                "non_dp_mezo_realized_batch",
                "non_dp_mezo_expected_batch_normalization",
            ],
            "primary_estimands": [
                "within-step MSE-versus-pair-mean-loss Spearman and concordance",
                "grid loss winner frequency for each relative and absolute C arm",
                "loss regret of exact C_MSE to the observed grid winner",
                "absolute and squared loss distance from each arm to same-state non-DP MeZO",
            ],
            "interpretation_limit": (
                "Dense two-pair winners are noisy grid winners, not exact expected-"
                "loss optima. Strong states validate them with 16 pairs and four "
                "probes. Neither tier proves monotone final utility."
            ),
            "checkpoint_policy": {
                "trajectory_00": "retain checkpoints 250,500,750,1000",
                "trajectories_01_through_05": "save_total_limit_1",
                "state_step_zero": "pinned immutable pretrained model asset",
                "strong_snapshots": "analysis_only_without_duplicate_model_weights",
            },
        },
        "execution": {
            "single_slurm_allocation": True,
            "preflight_inside_same_allocation": True,
            "nodes": 1,
            "tasks": lane_count,
            "gpus": lane_count,
            "gpu_type": "H200",
            "partitions": ["quad_h200"],
            "cpus_per_task": 8,
            "memory": os.environ.get("C10_GRID_MEMORY", "192G"),
            "time_limit": os.environ.get("C10_GRID_TIME_LIMIT", "24:00:00"),
            "scheduler_dependency": (
                "runtime submission metadata only; intentionally excluded from "
                "the immutable scientific contract"
            ),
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
        raise SystemExit("unexpected C10-grid manifest schema/profile")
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
        actual = asset_inventory(Path(expected_asset["path"]))["tree_sha256"]
        if actual != expected_asset["tree_sha256"]:
            failures.append(f"{name} asset tree changed")
    if failures:
        raise SystemExit("verification failed: " + "; ".join(failures))
    print(
        "C10-grid source verified: commit={} files={} tree_sha256={}".format(
            expected_repo["commit"],
            len(hashes),
            expected_repo["checkout_tree_sha256"],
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


def _validate_every_step_stream(path: Path, *, full: bool = False) -> dict[str, Any]:
    """Validate complete state indexes and, for compact records, the C10 contract."""

    steps: list[int] = []
    probe_hashes: set[str] = set()
    arm_counts: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                step = int(record["state_step"])
                steps.append(step)
                if full:
                    continue
                controller = record["oracle_training_controller"]
                threshold = float(controller["threshold_used_by_same_mechanism_step"])
                arms = record["arms"]
                references = record["one_step_probe_loss_references"]
            except Exception as exc:
                raise ValueError(
                    f"invalid JSONL record {path}:{line_number}"
                ) from exc
            if bool(controller["enabled"]):
                raise ValueError(f"oracle controller enabled at state {step}")
            if not math.isclose(
                threshold, FIXED_TRAINING_THRESHOLD, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(f"training threshold is not C=10 at state {step}")
            if not any(
                math.isclose(
                    float(arm["threshold"]),
                    FIXED_TRAINING_THRESHOLD,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                for arm in arms
            ):
                raise ValueError(f"absolute C=10 arm missing at state {step}")
            if not any(bool(arm.get("is_c_mse")) for arm in arms):
                raise ValueError(f"C_MSE arm missing at state {step}")
            if "non_dp_mezo_realized_batch" not in references:
                raise ValueError(f"same-state non-DP MeZO loss missing at state {step}")
            probe_hashes.add(str(record["probe_batches_sha256"]))
            arm_counts.append(len(arms))

    if steps != list(range(EVERY_STEP_COUNT)):
        raise ValueError(
            f"{path} does not contain exactly optimizer states 0..{EVERY_STEP_COUNT - 1}"
        )
    if full:
        return {"steps": steps}
    if len(probe_hashes) != 1:
        raise ValueError("fixed_prefix probe hash changes across states")
    if min(arm_counts, default=0) < len(COMPARISON_MULTIPLIERS):
        raise ValueError("broad grid contains too few unique arms")
    return {
        "steps": steps,
        "probe_hash": next(iter(probe_hashes)),
        "minimum_arm_count": min(arm_counts),
        "maximum_arm_count": max(arm_counts),
    }


def _checkpoint_weight_files(model_output: Path) -> list[Path]:
    candidates = list(model_output.glob("checkpoint-*/pytorch_model.bin"))
    candidates.extend(model_output.glob("checkpoint-*/model.safetensors"))
    return sorted(
        path for path in candidates if path.is_file() and path.stat().st_size > 1_000_000_000
    )


def finalize(
    repo: Path,
    output_root: Path,
    *,
    smoke_exit_code: int,
    lanes_exit_code: int,
    every_analysis_exit_code: int,
    strong_analysis_exit_code: int,
) -> int:
    payload = _load(output_root)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from dp_aggzo.oracle_artifacts import verify_snapshot

    failures: list[str] = []
    for name, code in (
        ("preflight", smoke_exit_code),
        ("trajectory lanes", lanes_exit_code),
        ("every-step aggregate analysis", every_analysis_exit_code),
        ("strong-state aggregate analysis", strong_analysis_exit_code),
    ):
        if code != 0:
            failures.append(f"{name} exited with code {code}")

    verified_snapshots = 0
    completed_trajectories = 0
    fixed_probe_hashes: set[str] = set()
    for trajectory_id in range(TRAJECTORY_COUNT):
        run_root = output_root / f"trajectory-{trajectory_id:02d}"
        model_output = run_root / "model_output"
        required = [
            run_root / "final_metrics.json",
            run_root / "fixed_c10_every_step_audit.json",
            run_root / "oracle_loss_alignment_strong_summary.json",
            run_root / "oracle_mse_every_step_summary.json",
            model_output / "oracle_mse_every_step.jsonl",
            model_output / "oracle_mse_every_step_owner_full.jsonl",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        weights = _checkpoint_weight_files(model_output)
        minimum_checkpoints = 4 if trajectory_id == 0 else 1
        if len(weights) < minimum_checkpoints:
            missing.append(
                f"{model_output}/checkpoint-* weights (need {minimum_checkpoints}, found {len(weights)})"
            )
        if trajectory_id == 0:
            expected_checkpoint_dirs = {
                f"checkpoint-{step}" for step in (250, 500, 750, 1000)
            }
            actual_checkpoint_dirs = {path.parent.name for path in weights}
            missing_checkpoint_dirs = sorted(
                expected_checkpoint_dirs - actual_checkpoint_dirs
            )
            if missing_checkpoint_dirs:
                missing.append(
                    "trajectory-00 retained checkpoint weights: "
                    + ", ".join(missing_checkpoint_dirs)
                )
        if missing:
            failures.append(
                f"trajectory {trajectory_id} missing outputs: " + ", ".join(missing)
            )
            continue

        trajectory_ok = True
        try:
            compact = _validate_every_step_stream(
                model_output / "oracle_mse_every_step.jsonl"
            )
            full = _validate_every_step_stream(
                model_output / "oracle_mse_every_step_owner_full.jsonl", full=True
            )
            if compact["steps"] != full["steps"]:
                raise ValueError("compact and full state indexes differ")
            fixed_probe_hashes.add(compact["probe_hash"])
            audit = json.loads(
                (run_root / "fixed_c10_every_step_audit.json").read_text(
                    encoding="utf-8"
                )
            )
            if (
                int(audit["state_count"]) != EVERY_STEP_COUNT
                or bool(audit["oracle_training_controller_enabled"])
                or not math.isclose(
                    float(audit["fixed_training_threshold"]),
                    FIXED_TRAINING_THRESHOLD,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                or not bool(audit["all_checks_passed"])
            ):
                raise ValueError("fixed-C10 every-step audit failed")
        except Exception as exc:
            failures.append(
                f"trajectory {trajectory_id} every-step stream: "
                f"{type(exc).__name__}: {exc}"
            )
            trajectory_ok = False

        for snapshot_name in EXPECTED_SNAPSHOTS:
            snapshot = model_output / "oracle_checkpoints" / snapshot_name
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

    for aggregate_name in (
        "aggregate_oracle_mse_every_step.json",
        "aggregate_strong_loss_alignment.json",
        "every_step_c_loss_table.csv",
        "every_step_c_loss_draws.csv",
    ):
        if not (output_root / aggregate_name).is_file():
            failures.append(f"missing {aggregate_name}")

    completion = {
        "schema_version": 1,
        "profile": PROFILE,
        "artifact_classification": CLASSIFICATION,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": payload["repository"]["commit"],
        "source_tree_sha256": payload["repository"]["checkout_tree_sha256"],
        "preflight_exit_code": smoke_exit_code,
        "trajectory_lanes_exit_code": lanes_exit_code,
        "every_step_aggregate_analysis_exit_code": every_analysis_exit_code,
        "strong_state_aggregate_analysis_exit_code": strong_analysis_exit_code,
        "expected_trajectory_count": TRAJECTORY_COUNT,
        "completed_trajectory_count": completed_trajectories,
        "expected_shadow_snapshot_count": TRAJECTORY_COUNT * len(EXPECTED_SNAPSHOTS),
        "verified_shadow_snapshot_count": verified_snapshots,
        "expected_every_step_record_count": TRAJECTORY_COUNT * EVERY_STEP_COUNT,
        "fixed_probe_hash_count_across_trajectories": len(fixed_probe_hashes),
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
    parser.add_argument("--every-analysis-exit-code", type=int, default=0)
    parser.add_argument("--strong-analysis-exit-code", type=int, default=0)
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
        print(_derived_seed(int(args.get_seed[0]), args.get_seed[1]))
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
            every_analysis_exit_code=args.every_analysis_exit_code,
            strong_analysis_exit_code=args.strong_analysis_exit_code,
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
