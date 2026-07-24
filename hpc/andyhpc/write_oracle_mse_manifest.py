#!/usr/bin/env python3
"""Create, verify, and finalize the OPT oracle-MSE pilot manifest.

The submission manifest is immutable.  It fingerprints the complete Git-visible
dirty checkout copied into a per-run source snapshot, the local OPT model, and
the staged SQuAD dataset.  The batch worker verifies those fingerprints before
using the snapshot.  Finalization is deliberately separate and writes a compact
completion record after all preregistered oracle snapshots have been verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


CLASSIFICATION = "analysis_only_contains_exact_private_training_statistics"
PROFILE = "opt1.3b-squad-k16-oracle-mse-pilot-v1"
SMOKE_PROFILE = "opt1.3b-squad-k16-oracle-mse-smoke-v1"
OFFICIAL_ARTIFACT_COMMIT = "99f64026cf744be804da3dedfe025a6e199df82f"
OFFICIAL_README = (
    "https://github.com/erguteb/dp-aggzo/blob/"
    + OFFICIAL_ARTIFACT_COMMIT
    + "/README.md"
)
PAPER_URL = "https://www.usenix.org/system/files/usenixsecurity25-bao-ergute.pdf"

RUN_RELATIVE_DIR = "opt1.3b-squad-k16-eps2-seed0"
MODEL_OUTPUT_RELATIVE_DIR = RUN_RELATIVE_DIR + "/model_output"
EXPECTED_SHADOW_STEPS = [0, 100, 500, 900, 999]
EXPECTED_SNAPSHOTS = [
    "state-step-000000-initial",
    "state-step-000100-early",
    "state-step-000500-middle",
    "state-step-000900-late",
    "state-step-000999-late",
    "state-step-001000-final",
]
SMOKE_EXPECTED_SNAPSHOTS = [
    "state-step-000000-initial",
    "state-step-000001-final",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    rendered = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(rendered).hexdigest()


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    rendered = json.dumps(
        payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    ) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(rendered)


def _write_text_exclusive(path: Path, value: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(value)


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *arguments], text=True
    ).strip()


def git_status(repo: Path) -> List[str]:
    return subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        text=True,
    ).splitlines()


def checkout_hashes(repo: Path) -> Dict[str, str]:
    """Hash every tracked or non-ignored untracked file in the dirty checkout."""

    raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "ls-files",
            "-co",
            "--exclude-standard",
            "-z",
        ]
    )
    result: Dict[str, str] = {}
    for relative_bytes in sorted(item for item in raw.split(b"\0") if item):
        relative = relative_bytes.decode("utf-8")
        path = repo / relative
        if path.is_symlink():
            target = os.readlink(path).encode("utf-8")
            result[relative] = "symlink:" + hashlib.sha256(target).hexdigest()
        elif path.is_file():
            result[relative] = _sha256_file(path)
        else:
            raise SystemExit(f"Git-visible checkout entry is not a file: {path}")
    return result


def asset_inventory(root: Path) -> Dict[str, Any]:
    if not root.is_dir():
        raise SystemExit(f"asset directory is missing: {root}")
    files = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise SystemExit(f"asset tree must not contain symlinks: {path}")
        if not path.is_file():
            continue
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    if not files:
        raise SystemExit(f"asset directory contains no files: {root}")
    return {
        "path": str(root),
        "file_count": len(files),
        "total_bytes": sum(int(item["size_bytes"]) for item in files),
        "tree_sha256": _sha256_json(files),
        "files": files,
    }


def _compact_inventory(value: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "path": value["path"],
        "file_count": value["file_count"],
        "total_bytes": value["total_bytes"],
        "tree_sha256": value["tree_sha256"],
    }


def build_payload(
    repo: Path,
    opt_model: Path,
    squad: Path,
    *,
    smoke: bool = False,
    gpu_type: str = "H200",
) -> Dict[str, Any]:
    if gpu_type not in {"H200", "A100"}:
        raise ValueError("gpu_type must be H200 or A100")
    hashes = checkout_hashes(repo)
    opt_inventory = asset_inventory(opt_model)
    squad_inventory = asset_inventory(squad)
    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": SMOKE_PROFILE if smoke else PROFILE,
        "artifact_classification": CLASSIFICATION,
        "warning": (
            "This owner-only run contains exact signed coefficients and is not a "
            "DP-safe release. It is an offline scientific diagnostic only."
        ),
        "repository": {
            "path": str(repo),
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "branch", "--show-current"),
            "git_status": git_status(repo),
            "checkout_file_sha256": hashes,
            "checkout_tree_sha256": _sha256_json(hashes),
            "is_complete_per_run_dirty_source_snapshot": True,
        },
        "provenance": {
            "paper": PAPER_URL,
            "official_artifact_readme": OFFICIAL_README,
            "official_artifact_commit": OFFICIAL_ARTIFACT_COMMIT,
            "paper_configuration_note": (
                "The training trajectory is the official smallest OPT/SQuAD K=16 "
                "baseline configuration. Oracle shadow evaluation and checkpoint "
                "archiving are analysis-only additions that must leave the real "
                "DP mechanism, accountant, and model trajectory unchanged."
            ),
        },
        "assets": {
            "opt_1_3b": {
                **opt_inventory,
                "revision": "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62",
            },
            "squad": {
                **squad_inventory,
                "source_revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
                "split_sizes": {"train": 87599, "validation": 10570},
            },
        },
        "training": {
            "model": "OPT-1.3B",
            "task": "SQuAD",
            "method": "DP-AggZO baseline",
            "num_directions_K": 16,
            "target_epsilon": 2.0,
            "delta": 1e-5,
            "poisson_sample_rate": 0.064,
            "expected_batch_size": "auto=q*num_train=64",
            "training_clip_threshold": 7.5,
            "learning_rate": 1e-5,
            "zo_eps": 1e-3,
            "max_steps": 1000,
            "train_dev_eval_examples": [1000, 500, 1000],
            "model_and_data_seed": 0,
            "random_direction_seed": 100,
            "sampler_seed": 314159,
            "dp_noise_seed": 271828,
            "privacy_rng_mode": "reproducible_non_private",
            "logging_mode": "diagnostic_non_private",
            "weight_decay": 0.0,
        },
        "oracle_analysis_preregistration": {
            "analysis_kind": "frozen_state_one_step_shadow_counterfactual",
            "conditional_on": [
                "model parameters theta",
                "same sampled private batch",
                "same K public random directions",
                "same signed coefficient matrix",
            ],
            "reference_update": "unclipped aggregate sum_i(a_i)/B0",
            "oracle_objective": (
                "J(C)=||u_C-u||_2^2 + K*(sigma*C/B0)^2 in coefficient space"
            ),
            "oracle_threshold": "exact global minimizer C_MSE from signed coefficients",
            "threshold_ratios_to_c_mse": [0.25, 0.5, 1.0, 1.5, 2.0],
            "shadow_state_steps": EXPECTED_SHADOW_STEPS,
            "final_theta_archive_step": 1000,
            "num_noise_pairs": 8,
            "num_noise_draws_per_arm": 16,
            "noise_design": (
                "8 antithetic +/- pairs; common standard-normal draws across all arms"
            ),
            "oracle_noise_seed_base": 20260724,
            "fixed_public_probe_batches": 4,
            "primary_outcome": "mean one-step public-probe loss per threshold arm",
            "primary_pairing_unit": (
                "antithetic pair within frozen state; state is the cross-stage unit"
            ),
            "planned_summaries": [
                "paired probe-loss delta of each arm versus C_MSE",
                "whether C_MSE has the lowest or tied mean probe loss at each state",
                "Spearman association between analytic MSE and probe-loss regret",
                "clipping-bias-squared and Gaussian-noise-variance decomposition",
                "float32 coefficient error after the actual release downcast",
                "direction-weighted parameter-space error sum_param ||Z delta||^2",
                "probe-loss regret versus a decay-only reference",
            ],
            "interpretation_limit": (
                "A five-state one-step pilot can test alignment, not prove that "
                "MSE minimization maximizes final training utility."
            ),
            "privacy_limit": (
                "Exact coefficients, C_MSE, losses, and derived results remain "
                "owner-only and cannot drive an unaccounted private controller."
            ),
        },
        "execution": {
            "run_relative_dir": RUN_RELATIVE_DIR,
            "model_output_relative_dir": MODEL_OUTPUT_RELATIVE_DIR,
            "expected_snapshot_names": EXPECTED_SNAPSHOTS,
            "expected_shadow_snapshot_count": 5,
            "expected_final_archive_count": 1,
            "single_slurm_allocation": True,
            "nodes": 1,
            "tasks": 1,
            "gpus": 1,
            "gpu_type": "H200",
            "partitions": ["dual_h200", "quad_h200"],
            "cpus": 8,
            "memory": "96G",
            "time_limit": "1-00:00:00",
            "dependency_afterok_job_id": (
                os.environ.get("DPAGGZO_AFTEROK_JOB_ID") or None
            ),
        },
    }
    if smoke:
        payload["provenance"]["paper_configuration_note"] = (
            "One real DP-AggZO update using the paper-smallest OPT/SQuAD K=16 "
            "configuration. This is an integration/memory smoke test, not a "
            "paper-reproduction result."
        )
        payload["training"].update(
            {
                "max_steps": 1,
                "evaluation_steps": 1,
            }
        )
        payload["oracle_analysis_preregistration"].update(
            {
                "analysis_kind": "single_real_step_integration_smoke",
                "shadow_state_steps": [0],
                "final_theta_archive_step": 1,
                "num_noise_pairs": 1,
                "num_noise_draws_per_arm": 2,
                "noise_design": (
                    "1 antithetic +/- pair; common standard-normal draws across all arms"
                ),
                "fixed_public_probe_batches": 1,
                "runtime_measurements": [
                    "elapsed_seconds_monotonic",
                    "torch_cuda_max_memory_allocated_bytes",
                    "torch_cuda_max_memory_reserved_bytes",
                ],
                "interpretation_limit": (
                    "This single-update smoke validates integration and resource "
                    "feasibility only; it is not an MSE/utility conclusion."
                ),
            }
        )
        partitions = ["dual_h200", "quad_h200"] if gpu_type == "H200" else ["a100"]
        payload["execution"].update(
            {
                "expected_snapshot_names": SMOKE_EXPECTED_SNAPSHOTS,
                "expected_shadow_snapshot_count": 1,
                "expected_final_archive_count": 1,
                "gpu_type": gpu_type,
                "partitions": partitions,
                "time_limit": "02:00:00",
                "runtime_metrics_relative_path": (
                    RUN_RELATIVE_DIR + "/runtime_metrics.json"
                ),
            }
        )
    return payload


def _load_manifest(output_root: Path) -> Dict[str, Any]:
    path = output_root / "submission_manifest.json"
    digest_path = output_root / "submission_manifest.sha256"
    if not path.is_file() or not digest_path.is_file():
        raise SystemExit(f"missing immutable submission manifest under {output_root}")
    expected_digest = digest_path.read_text(encoding="utf-8").strip()
    actual_digest = _sha256_file(path)
    if expected_digest != actual_digest:
        raise SystemExit(
            f"submission manifest hash drift: expected {expected_digest}, found {actual_digest}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("profile") not in {PROFILE, SMOKE_PROFILE} or payload.get(
        "schema_version"
    ) != 1:
        raise SystemExit("unexpected oracle-MSE submission manifest profile/schema")
    return payload


def verify_existing(repo: Path, output_root: Path) -> Dict[str, Any]:
    payload = _load_manifest(output_root)
    repository = payload["repository"]
    actual_commit = _git(repo, "rev-parse", "HEAD")
    actual_status = git_status(repo)
    actual_hashes = checkout_hashes(repo)
    actual_tree = _sha256_json(actual_hashes)
    failures = []
    if actual_commit != repository["commit"]:
        failures.append(
            f"commit expected {repository['commit']} found {actual_commit}"
        )
    if actual_status != repository["git_status"]:
        failures.append("Git dirty status changed after submission")
    if actual_tree != repository["checkout_tree_sha256"]:
        changed = sorted(
            path
            for path in set(actual_hashes) | set(repository["checkout_file_sha256"])
            if actual_hashes.get(path)
            != repository["checkout_file_sha256"].get(path)
        )
        failures.append(
            "checkout content hash changed: " + ", ".join(changed[:20])
        )

    for asset_name in ("opt_1_3b", "squad"):
        expected = payload["assets"][asset_name]
        actual = asset_inventory(Path(expected["path"]))
        if actual["tree_sha256"] != expected["tree_sha256"]:
            failures.append(f"{asset_name} asset tree hash changed")
    if failures:
        raise SystemExit("source/asset verification failed: " + "; ".join(failures))
    print(
        "oracle source snapshot verified: commit={} files={} tree_sha256={}".format(
            actual_commit, len(actual_hashes), actual_tree
        )
    )
    return payload


def _snapshot_verification_reports(
    repo: Path, output_root: Path, payload: Mapping[str, Any]
) -> tuple[List[Dict[str, Any]], List[str]]:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from dp_aggzo.oracle_artifacts import verify_snapshot

    checkpoint_root = (
        output_root
        / str(payload["execution"]["model_output_relative_dir"])
        / "oracle_checkpoints"
    )
    reports: List[Dict[str, Any]] = []
    failures: List[str] = []
    for name in payload["execution"]["expected_snapshot_names"]:
        path = checkpoint_root / str(name)
        try:
            report = verify_snapshot(path)
        except Exception as exc:  # completion must report every missing/broken state
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        reports.append(
            {
                "snapshot_name": report["snapshot_name"],
                "state_step": report["state_step"],
                "file_count": report["file_count"],
                "total_bytes": report["total_bytes"],
                "manifest_sha256": report["manifest_sha256"],
                "complete": True,
            }
        )
    expected = set(payload["execution"]["expected_snapshot_names"])
    found = {
        path.name
        for path in checkpoint_root.glob("state-step-*")
        if path.is_dir()
    } if checkpoint_root.is_dir() else set()
    unexpected = sorted(found - expected)
    if unexpected:
        failures.append("unexpected snapshot directories: " + ", ".join(unexpected))
    return reports, failures


def finalize(
    repo: Path,
    output_root: Path,
    *,
    training_exit_code: int,
    summary_exit_code: int,
) -> int:
    payload = _load_manifest(output_root)
    reports, failures = _snapshot_verification_reports(repo, output_root, payload)
    run_root = output_root / str(payload["execution"]["run_relative_dir"])
    required_files = [
        run_root / "final_metrics.json",
        run_root / "oracle_mse_summary.json",
        run_root / "stdout.log",
        run_root / "stderr.log",
    ]
    runtime_metrics = None
    runtime_metrics_relative = payload["execution"].get(
        "runtime_metrics_relative_path"
    )
    if runtime_metrics_relative is not None:
        runtime_metrics_path = output_root / str(runtime_metrics_relative)
        if runtime_metrics_path.is_file():
            try:
                runtime_metrics = json.loads(
                    runtime_metrics_path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                failures.append(f"invalid runtime metrics: {exc}")
            if isinstance(runtime_metrics, dict):
                elapsed = runtime_metrics.get("elapsed_seconds")
                allocated = runtime_metrics.get(
                    "torch_cuda_max_memory_allocated_bytes"
                )
                reserved = runtime_metrics.get(
                    "torch_cuda_max_memory_reserved_bytes"
                )
                device_name = str(runtime_metrics.get("cuda_device_name", ""))
                expected_gpu = str(payload["execution"]["gpu_type"])
                if (
                    not isinstance(elapsed, (int, float))
                    or isinstance(elapsed, bool)
                    or elapsed <= 0
                    or not isinstance(allocated, int)
                    or isinstance(allocated, bool)
                    or allocated < 0
                    or not isinstance(reserved, int)
                    or isinstance(reserved, bool)
                    or reserved < allocated
                    or runtime_metrics.get("cuda_available") is not True
                    or runtime_metrics.get("exit_code") != 0
                    or expected_gpu not in device_name.upper()
                ):
                    failures.append("runtime CUDA metrics failed schema/device checks")
            else:
                failures.append("runtime metrics must be a JSON object")
        else:
            failures.append(f"missing runtime metrics: {runtime_metrics_path}")
    missing_outputs = [str(path) for path in required_files if not path.is_file()]
    if missing_outputs:
        failures.append("missing run outputs: " + ", ".join(missing_outputs))
    if training_exit_code != 0:
        failures.append(f"training exited with code {training_exit_code}")
    if summary_exit_code != 0:
        failures.append(f"oracle summary exited with code {summary_exit_code}")

    index = {
        "schema_version": 1,
        "artifact_classification": CLASSIFICATION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "expected_snapshot_count": len(
            payload["execution"]["expected_snapshot_names"]
        ),
        "verified_snapshot_count": len(reports),
        "snapshots": reports,
    }
    _write_json_exclusive(run_root / "oracle_checkpoint_index.json", index)
    expected_snapshot_count = len(payload["execution"]["expected_snapshot_names"])
    overall_success = not failures and len(reports) == expected_snapshot_count
    completion = {
        "schema_version": 1,
        "artifact_classification": CLASSIFICATION,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "training_exit_code": training_exit_code,
        "oracle_summary_exit_code": summary_exit_code,
        "profile": payload["profile"],
        "expected_snapshot_count": expected_snapshot_count,
        "verified_complete_snapshot_count": len(reports),
        "expected_shadow_snapshot_count": payload["execution"][
            "expected_shadow_snapshot_count"
        ],
        "expected_final_archive_count": payload["execution"][
            "expected_final_archive_count"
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
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--training-exit-code", type=int, default=0)
    parser.add_argument("--summary-exit-code", type=int, default=0)
    parser.add_argument("--get")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpu-type", choices=("H200", "A100"), default="H200")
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
            repo,
            output_root,
            training_exit_code=args.training_exit_code,
            summary_exit_code=args.summary_exit_code,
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
        smoke=args.smoke,
        gpu_type=args.gpu_type,
    )
    _write_json_exclusive(manifest_path, payload)
    _write_text_exclusive(digest_path, _sha256_file(manifest_path) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
