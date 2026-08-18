#!/usr/bin/env python3
"""Preregister, verify, and finalize the OPT K=1 Signed-oracle run.

The immutable manifest fingerprints the complete Git-visible source snapshot
and the offline model/data assets.  Finalization is intentionally strict: a
successful Slurm job must contain every scheduled Signed-oracle state, its
``COMPLETE`` marker, and the four minimum machine-readable analysis files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

_SITE_DIR = str(Path(__file__).resolve().parent)
if _SITE_DIR not in sys.path:
    sys.path.insert(0, _SITE_DIR)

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


PROFILE = "opt1.3b-squad-k1-c10-signed-oracle-feasibility-v1"
CLASSIFICATION = "owner_only_non_private_exact_training_statistics"
RUN_RELATIVE_DIR = "opt1.3b-squad-k1-c10-signed-oracle-smoke-seed0"
MODEL_OUTPUT_RELATIVE_DIR = RUN_RELATIVE_DIR + "/model_output"
SIGNED_OUTPUT_RELATIVE_DIR = RUN_RELATIVE_DIR + "/signed_oracle_output"
REQUIRED_ANALYSIS_FILES = (
    "analysis/signed_oracle_report.json",
    "analysis/loss_surface_replicates.jsonl",
    "analysis/per_c_summary.jsonl",
    "analysis/signed_reconstruction.jsonl",
)
STATE_PATTERN = re.compile(r"^state-step-(\d+)-signed-.+$")


def _compact_inventory(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": value["path"],
        "file_count": value["file_count"],
        "total_bytes": value["total_bytes"],
        "tree_sha256": value["tree_sha256"],
    }


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _csv_floats(name: str, default: str, *, allow_empty: bool = False) -> list[float]:
    raw = os.environ.get(name, default).strip()
    if not raw:
        if allow_empty:
            return []
        raise ValueError(f"{name} must not be empty")
    try:
        values = [float(token.strip()) for token in raw.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated numbers") from exc
    if not values and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"{name} values must be finite")
    return values


def _csv_steps(max_steps: int) -> list[int]:
    raw = os.environ.get("SIGNED_ORACLE_STEPS", "").strip()
    if not raw:
        return []
    try:
        steps = [int(token.strip()) for token in raw.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError("SIGNED_ORACLE_STEPS must contain integers") from exc
    if len(steps) != len(set(steps)) or steps != sorted(steps):
        raise ValueError("SIGNED_ORACLE_STEPS must be unique and increasing")
    if any(step < 0 or step >= max_steps for step in steps):
        raise ValueError("SIGNED_ORACLE_STEPS must satisfy 0 <= step < max_steps")
    return steps


def resolved_design() -> dict[str, Any]:
    """Resolve and validate the exact diagnostic settings inherited by Slurm."""

    max_steps = _env_int("SIGNED_ORACLE_TRAINING_STEPS", 1)
    explicit_steps = _csv_steps(max_steps)
    fractions = _csv_floats(
        "SIGNED_ORACLE_CHECKPOINT_FRACTIONS", "0", allow_empty=True
    )
    if len(fractions) != len(set(fractions)) or fractions != sorted(fractions):
        raise ValueError(
            "SIGNED_ORACLE_CHECKPOINT_FRACTIONS must be unique and increasing"
        )
    if any(value < 0.0 or value >= 1.0 for value in fractions):
        raise ValueError(
            "SIGNED_ORACLE_CHECKPOINT_FRACTIONS must satisfy 0 <= f < 1"
        )
    fraction_steps = [
        min(max_steps - 1, int(math.floor(value * max_steps)))
        for value in fractions
    ]
    state_steps = sorted(set(explicit_steps) | set(fraction_steps))
    if not state_steps:
        raise ValueError("at least one Signed-oracle state must be scheduled")

    c_multipliers = _csv_floats("SIGNED_ORACLE_C_MULTIPLIERS", "0.5,1,2")
    eta_multipliers = _csv_floats("SIGNED_ORACLE_ETA_MULTIPLIERS", "0.5,1,2")
    fd_radii = _csv_floats(
        "SIGNED_ORACLE_FINITE_DIFFERENCE_RADII", "1e-5,3e-5,1e-4"
    )
    for name, values in (
        ("SIGNED_ORACLE_C_MULTIPLIERS", c_multipliers),
        ("SIGNED_ORACLE_ETA_MULTIPLIERS", eta_multipliers),
        ("SIGNED_ORACLE_FINITE_DIFFERENCE_RADII", fd_radii),
    ):
        if any(value <= 0 for value in values):
            raise ValueError(f"{name} values must be positive")
    for name, values in (
        ("SIGNED_ORACLE_C_MULTIPLIERS", c_multipliers),
        ("SIGNED_ORACLE_ETA_MULTIPLIERS", eta_multipliers),
    ):
        anchors = sum(math.isclose(value, 1.0, abs_tol=1e-12) for value in values)
        if anchors != 1:
            raise ValueError(f"{name} must contain exactly one 1.0 anchor")

    noise_repeats = _env_int("SIGNED_ORACLE_NUM_NOISE_REPEATS", 32)
    release_repeats = _env_int("SIGNED_ORACLE_SIGNED_RELEASE_REPEATS", 32)
    if noise_repeats % 2 or release_repeats % 2:
        raise ValueError("antithetic repeat counts must be even")
    step_mode = os.environ.get(
        "SIGNED_ORACLE_STEP_MODE", "plain_directional_step"
    )
    if step_mode not in {"plain_directional_step", "native_optimizer_step", "both"}:
        raise ValueError("SIGNED_ORACLE_STEP_MODE is invalid")

    return {
        "max_training_steps": max_steps,
        "explicit_state_steps": explicit_steps,
        "checkpoint_fractions": fractions,
        "resolved_state_steps": state_steps,
        "c_multipliers_to_c_mse": c_multipliers,
        "eta_multipliers_to_training_lr": eta_multipliers,
        "num_loss_noise_repeats": noise_repeats,
        "num_public_probe_batches": _env_int("SIGNED_ORACLE_EVAL_NUM_BATCHES", 1),
        "step_mode": step_mode,
        "signed_slaclip_num_bins": _env_int("SIGNED_ORACLE_NUM_BINS", 8),
        "signed_release_repeats": release_repeats,
        "finite_difference_radii": fd_radii,
        "oracle_seed": _env_int("SIGNED_ORACLE_SEED", 20260728, minimum=0),
        "paired_common_random_numbers": True,
        "antithetic_noise": True,
        "quadratic_fit": True,
        "simulate_noiseless_signed_bins": True,
        "simulate_noisy_signed_release": True,
        "compute_iid_proxy": True,
        "cdf_isotonic_projection": True,
        "save_raw_scales": False,
    }


def build_payload(
    repo: Path,
    opt_model: Path,
    squad: Path,
    *,
    gpu_type: str = "H200",
    partitions: str | None = None,
    cpus: int = 8,
    memory: str = "96G",
    time_limit: str = "04:00:00",
) -> dict[str, Any]:
    if gpu_type not in {"H200", "A100"}:
        raise ValueError("gpu_type must be H200 or A100")
    if cpus <= 0 or not memory or not time_limit:
        raise ValueError("invalid Slurm resource specification")
    design = resolved_design()
    hashes = checkout_hashes(repo)
    opt_inventory = asset_inventory(opt_model)
    squad_inventory = asset_inventory(squad)
    selected_partitions = partitions or (
        "dual_h200,quad_h200" if gpu_type == "H200" else "a100"
    )
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_classification": CLASSIFICATION,
        "warning": (
            "OWNER-ONLY NON-PRIVATE diagnostic: it observes exact private-batch "
            "DP-ZO scales and uses reproducible Gaussian draws. It is not a "
            "publishable DP release and cannot support a privacy claim."
        ),
        "repository": {
            "path": str(repo),
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "branch", "--show-current"),
            "git_status": git_status(repo),
            "checkout_file_sha256": hashes,
            "checkout_tree_sha256": _sha256_json(hashes),
            "is_complete_per_run_source_snapshot": True,
            "snapshot_is_owner_read_only_after_manifest_creation": True,
        },
        "provenance": {
            "paper": PAPER_URL,
            "official_artifact_readme": OFFICIAL_README,
            "official_artifact_commit": OFFICIAL_ARTIFACT_COMMIT,
            "configuration_note": (
                "OPT-1.3B/SQuAD is run as scalar DP-ZO (one direction). C=10 "
                "and lr=2e-6 are controlled feasibility-study settings, not a "
                "claim that the paper specifies a K=1 OPT/SQuAD tuple."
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
            "method": "baseline scalar DP-ZO (DP-AggZO n=1)",
            "num_zeroth_order_directions": 1,
            "initial_and_fixed_training_clip_threshold": 10.0,
            "learning_rate": 2e-6,
            "zo_finite_difference_epsilon": 1e-3,
            "target_epsilon_nominal": 2.0,
            "delta": 1e-5,
            "poisson_sample_rate": 0.064,
            "expected_batch_size": "sample_rate * public_train_subset = 64",
            "train_dev_eval_examples": [1000, 500, 1000],
            "model_and_subset_seed": 0,
            "random_direction_seed": 100,
            "sampler_seed": 314159,
            "dp_noise_seed": 271828,
            "privacy_rng_mode": "reproducible_non_private",
            "logging_mode": "diagnostic_non_private",
            "max_steps": design["max_training_steps"],
        },
        "diagnostic_preregistration": {
            **design,
            "signed_online_controller_enabled": False,
            "legacy_oracle_training_controller_enabled": False,
            "legacy_oracle_every_step_enabled": False,
            "real_model_update_uses_baseline_scalar_coordinate_only": True,
            "analysis_questions": [
                "Does exact coefficient-MSE rank C similarly to one-step loss?",
                "How closely does a noisy Signed-SlaClip reconstruction recover the oracle curve?",
                "How does the preferred learning rate vary jointly with clipping C?",
            ],
            "interpretation_limit": (
                "This frozen-state local diagnostic can establish feasibility and "
                "association, not monotonic final-training utility or causality."
            ),
        },
        "artifact_contract": {
            "signed_output_relative_dir": SIGNED_OUTPUT_RELATIVE_DIR,
            "state_directory_glob": "oracle_checkpoints/state-step-*-signed-*",
            "minimum_verified_complete_states": 1,
            "expected_state_steps": design["resolved_state_steps"],
            "required_complete_marker": "COMPLETE",
            "required_analysis_files": list(REQUIRED_ANALYSIS_FILES),
            "raw_scale_persistence_enabled": False,
        },
        "execution": {
            "run_relative_dir": RUN_RELATIVE_DIR,
            "model_output_relative_dir": MODEL_OUTPUT_RELATIVE_DIR,
            "signed_output_relative_dir": SIGNED_OUTPUT_RELATIVE_DIR,
            "runtime_metrics_relative_path": RUN_RELATIVE_DIR + "/runtime_metrics.json",
            "final_metrics_relative_path": RUN_RELATIVE_DIR + "/final_metrics.json",
            "single_slurm_allocation": True,
            "nodes": 1,
            "tasks": 1,
            "gpus": 1,
            "gpu_type": gpu_type,
            "partitions": [value for value in selected_partitions.split(",") if value],
            "cpus": cpus,
            "memory": memory,
            "time_limit": time_limit,
        },
    }


def _load_manifest(output_root: Path) -> dict[str, Any]:
    path = output_root / "submission_manifest.json"
    digest_path = output_root / "submission_manifest.sha256"
    if not path.is_file() or not digest_path.is_file():
        raise SystemExit(f"missing immutable submission manifest under {output_root}")
    expected = digest_path.read_text(encoding="utf-8").strip()
    actual = _sha256_file(path)
    if expected != actual:
        raise SystemExit(
            f"submission manifest hash drift: expected {expected}, found {actual}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("profile") != PROFILE:
        raise SystemExit("unexpected Signed-oracle manifest profile/schema")
    return payload


def verify_existing(repo: Path, output_root: Path) -> dict[str, Any]:
    payload = _load_manifest(output_root)
    expected_repo = payload["repository"]
    actual_commit = _git(repo, "rev-parse", "HEAD")
    actual_status = git_status(repo)
    actual_hashes = checkout_hashes(repo)
    actual_tree = _sha256_json(actual_hashes)
    failures: list[str] = []
    if actual_commit != expected_repo["commit"]:
        failures.append(
            f"commit expected {expected_repo['commit']} found {actual_commit}"
        )
    if actual_status != expected_repo["git_status"]:
        failures.append("Git dirty status changed after submission")
    if actual_tree != expected_repo["checkout_tree_sha256"]:
        changed = sorted(
            path
            for path in set(actual_hashes) | set(expected_repo["checkout_file_sha256"])
            if actual_hashes.get(path) != expected_repo["checkout_file_sha256"].get(path)
        )
        failures.append("checkout content hash changed: " + ", ".join(changed[:20]))
    for asset_name in ("opt_1_3b", "squad"):
        expected_asset = payload["assets"][asset_name]
        actual_asset = asset_inventory(Path(expected_asset["path"]))
        if actual_asset["tree_sha256"] != expected_asset["tree_sha256"]:
            failures.append(f"{asset_name} asset tree hash changed")
    if failures:
        raise SystemExit("source/asset verification failed: " + "; ".join(failures))
    print(
        "Signed-oracle source/assets verified: "
        f"commit={actual_commit} files={len(actual_hashes)} tree_sha256={actual_tree}"
    )
    return payload


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file {path}: {exc}") from exc


def _validate_jsonl(path: Path) -> int:
    count = 0
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, Mapping):
                    raise ValueError(f"line {line_number} is not a JSON object")
                count += 1
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSONL file {path}: {exc}") from exc
    if count == 0:
        raise ValueError(f"JSONL file has no records: {path}")
    return count


def _artifact_reports(
    repo: Path, output_root: Path, payload: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from dp_aggzo.oracle_artifacts import SnapshotVerificationError, verify_snapshot

    signed_root = output_root / str(payload["execution"]["signed_output_relative_dir"])
    checkpoint_root = signed_root / "oracle_checkpoints"
    state_dirs = sorted(
        path
        for path in checkpoint_root.glob("state-step-*-signed-*")
        if path.is_dir()
    )
    failures: list[str] = []
    reports: list[dict[str, Any]] = []
    if not state_dirs:
        failures.append(f"no Signed-oracle state directories under {checkpoint_root}")
        return reports, failures

    seen_steps: list[int] = []
    for state_dir in state_dirs:
        match = STATE_PATTERN.fullmatch(state_dir.name)
        if match is None:
            failures.append(f"invalid state directory name: {state_dir.name}")
            continue
        state_step = int(match.group(1))
        seen_steps.append(state_step)
        missing = []
        marker = state_dir / "COMPLETE"
        if not marker.is_file():
            missing.append("COMPLETE")
        for relative in REQUIRED_ANALYSIS_FILES:
            if not (state_dir / relative).is_file():
                missing.append(relative)
        if missing:
            failures.append(f"{state_dir.name} missing: {', '.join(missing)}")
            continue
        try:
            snapshot_verification = verify_snapshot(state_dir)
            report_value = _read_json(
                state_dir / "analysis" / "signed_oracle_report.json"
            )
            if not isinstance(report_value, Mapping):
                raise ValueError("signed_oracle_report.json is not a JSON object")
            record_counts = {
                relative: _validate_jsonl(state_dir / relative)
                for relative in REQUIRED_ANALYSIS_FILES
                if relative.endswith(".jsonl")
            }
        except (ValueError, SnapshotVerificationError) as exc:
            failures.append(f"{state_dir.name}: {exc}")
            continue

        private_paths = [state_dir, state_dir / "analysis", marker] + [
            state_dir / relative for relative in REQUIRED_ANALYSIS_FILES
        ]
        exposed = [
            str(path)
            for path in private_paths
            if path.exists() and path.stat().st_mode & 0o077
        ]
        if exposed:
            failures.append(
                f"{state_dir.name} contains group/world-accessible artifacts: "
                + ", ".join(exposed)
            )
            continue
        inventory = [
            {
                "path": path.relative_to(state_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
            for path in sorted(state_dir.rglob("*"))
            if path.is_file()
        ]
        reports.append(
            {
                "state_directory": state_dir.name,
                "state_step": state_step,
                "complete": True,
                "file_count": len(inventory),
                "total_bytes": sum(item["size_bytes"] for item in inventory),
                "tree_sha256": _sha256_json(inventory),
                "snapshot_manifest_sha256": snapshot_verification[
                    "manifest_sha256"
                ],
                "jsonl_record_counts": record_counts,
            }
        )

    expected_steps = list(payload["artifact_contract"]["expected_state_steps"])
    if sorted(seen_steps) != expected_steps:
        failures.append(
            f"state-step mismatch: expected {expected_steps}, found {sorted(seen_steps)}"
        )
    if len(reports) < int(
        payload["artifact_contract"]["minimum_verified_complete_states"]
    ):
        failures.append("fewer than one state passed the COMPLETE/report contract")
    return reports, failures


def _runtime_report(output_root: Path, payload: Mapping[str, Any]) -> tuple[Any, list[str]]:
    failures: list[str] = []
    path = output_root / str(payload["execution"]["runtime_metrics_relative_path"])
    if not path.is_file():
        return None, [f"missing runtime metrics: {path}"]
    try:
        metrics = _read_json(path)
    except ValueError as exc:
        return None, [str(exc)]
    if not isinstance(metrics, Mapping):
        return metrics, ["runtime metrics must be a JSON object"]
    expected_gpu = str(payload["execution"]["gpu_type"])
    device_name = str(metrics.get("cuda_device_name", ""))
    elapsed = metrics.get("elapsed_seconds")
    allocated = metrics.get("torch_cuda_max_memory_allocated_bytes")
    reserved = metrics.get("torch_cuda_max_memory_reserved_bytes")
    if (
        metrics.get("cuda_available") is not True
        or metrics.get("exit_code") != 0
        or expected_gpu not in device_name.upper()
        or isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or elapsed <= 0
        or isinstance(allocated, bool)
        or not isinstance(allocated, int)
        or allocated < 0
        or isinstance(reserved, bool)
        or not isinstance(reserved, int)
        or reserved < allocated
    ):
        failures.append("runtime CUDA metrics failed schema/device checks")
    return metrics, failures


def finalize(repo: Path, output_root: Path, *, training_exit_code: int) -> int:
    payload = _load_manifest(output_root)
    reports, failures = _artifact_reports(repo, output_root, payload)
    runtime_metrics, runtime_failures = _runtime_report(output_root, payload)
    failures.extend(runtime_failures)
    run_root = output_root / str(payload["execution"]["run_relative_dir"])
    required_run_files = (
        run_root / "final_metrics.json",
        run_root / "stdout.log",
        run_root / "stderr.log",
    )
    missing = [str(path) for path in required_run_files if not path.is_file()]
    if missing:
        failures.append("missing run outputs: " + ", ".join(missing))
    else:
        try:
            final_metrics = _read_json(run_root / "final_metrics.json")
        except ValueError as exc:
            failures.append(str(exc))
        else:
            if not isinstance(final_metrics, Mapping):
                failures.append("final_metrics.json must be a JSON object")
    if training_exit_code != 0:
        failures.append(f"training exited with code {training_exit_code}")

    index = {
        "schema_version": 1,
        "artifact_classification": CLASSIFICATION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "expected_state_steps": payload["artifact_contract"]["expected_state_steps"],
        "verified_complete_state_count": len(reports),
        "states": reports,
    }
    _write_json_exclusive(run_root / "signed_oracle_checkpoint_index.json", index)
    overall_success = not failures
    completion = {
        "schema_version": 1,
        "artifact_classification": CLASSIFICATION,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "profile": payload["profile"],
        "training_exit_code": training_exit_code,
        "verified_complete_state_count": len(reports),
        "minimum_verified_complete_states": payload["artifact_contract"][
            "minimum_verified_complete_states"
        ],
        "runtime_metrics": runtime_metrics,
        "failures": failures,
        "overall_success": overall_success,
        "run_root": str(run_root),
        "source_commit": payload["repository"]["commit"],
        "source_tree_sha256": payload["repository"]["checkout_tree_sha256"],
    }
    _write_json_exclusive(output_root / "completion_status.json", completion)
    print(json.dumps(completion, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if overall_success else 1


def _get_field(payload: Mapping[str, Any], dotted_name: str) -> Any:
    value: Any = payload
    for part in dotted_name.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise SystemExit(f"manifest field does not exist: {dotted_name}")
        value = value[part]
    if isinstance(value, (dict, list)):
        print(json.dumps(value, separators=(",", ":"), sort_keys=True))
    else:
        print(value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path)
    parser.add_argument("--gpu-type", choices=("H200", "A100"), default="H200")
    parser.add_argument("--partitions")
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument("--memory", default="96G")
    parser.add_argument("--time-limit", default="04:00:00")
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--training-exit-code", type=int, default=0)
    parser.add_argument("--get")
    args = parser.parse_args()

    repo = args.repo.resolve()
    output_root = args.output_root.resolve()
    selected_modes = sum(
        bool(value) for value in (args.verify_existing, args.finalize, args.get)
    )
    if selected_modes > 1:
        parser.error("choose only one of --verify-existing, --finalize, or --get")
    if args.get:
        _get_field(_load_manifest(output_root), args.get)
        return 0
    if args.verify_existing:
        verify_existing(repo, output_root)
        return 0
    if args.finalize:
        return finalize(
            repo, output_root, training_exit_code=args.training_exit_code
        )
    if args.opt_model is None or args.squad is None:
        parser.error("--opt-model and --squad are required when creating a manifest")
    manifest_path = output_root / "submission_manifest.json"
    digest_path = output_root / "submission_manifest.sha256"
    if manifest_path.exists() or digest_path.exists():
        raise SystemExit(f"refusing to overwrite manifest under {output_root}")
    payload = build_payload(
        repo,
        args.opt_model.resolve(),
        args.squad.resolve(),
        gpu_type=args.gpu_type,
        partitions=args.partitions,
        cpus=args.cpus,
        memory=args.memory,
        time_limit=args.time_limit,
    )
    _write_json_exclusive(manifest_path, payload)
    _write_text_exclusive(digest_path, _sha256_file(manifest_path) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
