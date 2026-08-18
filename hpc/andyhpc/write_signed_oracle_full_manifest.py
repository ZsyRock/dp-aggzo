#!/usr/bin/env python3
"""Preregister, verify, monitor, and finalize the four-H200 oracle ensemble."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_SITE_DIR = str(Path(__file__).resolve().parent)
if _SITE_DIR not in sys.path:
    sys.path.insert(0, _SITE_DIR)

import write_signed_oracle_smoke_manifest as smoke


PROFILE = "opt1.3b-squad-k1-c10-signed-oracle-4xh200-full-v1"
CLASSIFICATION = smoke.CLASSIFICATION
LANE_COUNT = 4
_ENVIRONMENT_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
_ATTEMPT_ID = re.compile(r"^[A-Za-z0-9._-]+$")
_ATOMIC_SNAPSHOT_TEMP = re.compile(
    r"^\.state-step-[0-9]{6}-[A-Za-z0-9][A-Za-z0-9._-]*\.tmp-[A-Za-z0-9._-]+$"
)


def _runtime_source_hashes(repo: Path) -> dict[str, str]:
    """Hash every runtime-visible file in a copied source tree.

    The per-run source snapshot deliberately copies only Git tracked and
    non-ignored untracked files.  ``.git`` is retained solely so the immutable
    checkout can prove its commit/dirty status, but it is not Python- or
    shell-runtime source and is excluded here.  Unlike ``git ls-files``, this
    walk detects any accidentally copied ignored file that could shadow an
    import at runtime.
    """

    result: dict[str, str] = {}
    for path in sorted(repo.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(repo)
        if relative.parts and relative.parts[0] == ".git":
            continue
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        name = relative.as_posix()
        if stat.S_ISLNK(mode):
            target = os.readlink(path).encode("utf-8")
            result[name] = "symlink:" + hashlib.sha256(target).hexdigest()
        elif stat.S_ISREG(mode):
            result[name] = smoke._sha256_file(path)
        else:
            raise SystemExit(f"runtime source contains a special file: {path}")
    if not result:
        raise SystemExit(f"runtime source tree contains no files: {repo}")
    return result


def _csv(values: Sequence[Any]) -> str:
    rendered = []
    for value in values:
        if isinstance(value, bool):
            rendered.append("true" if value else "false")
        elif isinstance(value, int):
            rendered.append(str(value))
        elif isinstance(value, float):
            rendered.append(format(value, ".17g"))
        else:
            rendered.append(str(value))
    return ",".join(rendered)
TRAJECTORY_ANALYSIS_FILES = (
    "trajectory_state_metrics.csv",
    "trajectory_metrics.csv",
    "trajectory_ensemble_metrics.csv",
)


def _csv_ints(name: str, default: str, count: int = LANE_COUNT) -> list[int]:
    raw = os.environ.get(name, default)
    try:
        values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated integers") from exc
    if len(values) != count or len(set(values)) != count or any(value < 0 for value in values):
        raise ValueError(f"{name} must contain {count} unique non-negative integers")
    return values


def _full_design() -> dict[str, Any]:
    design = smoke.resolved_design()
    save_steps = smoke._env_int("SIGNED_ORACLE_SAVE_STEPS", 100)
    save_limit = smoke._env_int("SIGNED_ORACLE_SAVE_TOTAL_LIMIT", 12)
    eval_steps = smoke._env_int("SIGNED_ORACLE_EVAL_STEPS", 100)
    if save_steps > design["max_training_steps"]:
        raise ValueError("SIGNED_ORACLE_SAVE_STEPS cannot exceed training steps")
    return {
        **design,
        "loss_c_multipliers": smoke._csv_floats(
            "SIGNED_ORACLE_LOSS_C_MULTIPLIERS",
            "0.0625,0.125,0.16666666666666666,0.25,0.3333333333333333,"
            "0.5,0.6666666666666666,1,1.5,2,3,4,6,8",
        ),
        "confirmatory_num_noise_repeats": smoke._env_int(
            "SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS", 400
        ),
        "confirmatory_eval_num_batches": smoke._env_int(
            "SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES", 4
        ),
        "observation_sensitivity_multipliers": smoke._csv_floats(
            "SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS", "1,4"
        ),
        "save_raw_scales": True,
        "save_steps": save_steps,
        "save_total_limit": save_limit,
        "eval_steps": eval_steps,
        "graceful_timeout_signal_seconds": 64800,
        "resume_contract": (
            "SIGUSR1 requests a synchronized Hugging-Face checkpoint after the "
            "current optimizer step; DP runtime state and TrainerState must have "
            "the same global_step or the existing audited resume guard refuses"
        ),
        "partial_oracle_snapshot_resume": False,
    }


def _lane_seeds() -> list[dict[str, int]]:
    groups = {
        "train_seed": _csv_ints("SIGNED_ORACLE_TRAIN_SEEDS", "0,1,2,3"),
        "direction_seed": _csv_ints(
            "SIGNED_ORACLE_DIRECTION_SEEDS", "100,10100,20100,30100"
        ),
        "sampler_seed": _csv_ints(
            "SIGNED_ORACLE_SAMPLER_SEEDS", "314159,324159,334159,344159"
        ),
        "dp_noise_seed": _csv_ints(
            "SIGNED_ORACLE_DP_NOISE_SEEDS", "271828,281828,291828,301828"
        ),
        "oracle_seed": _csv_ints(
            "SIGNED_ORACLE_LANE_ORACLE_SEEDS",
            "20260728,20270728,20280728,20290728",
        ),
        "confirmatory_seed": _csv_ints(
            "SIGNED_ORACLE_LANE_CONFIRMATORY_SEEDS",
            "20260729,20270729,20280729,20290729",
        ),
    }
    return [
        {name: values[lane] for name, values in groups.items()}
        for lane in range(LANE_COUNT)
    ]


def _resume_environment(
    design: Mapping[str, Any],
    seed_rows: Sequence[Mapping[str, int]],
    *,
    opt_model: Path | None = None,
    squad: Path | None = None,
    python_environment: Path | None = None,
) -> dict[str, str]:
    """Return the canonical scientific environment for every later attempt."""

    seed_columns = {
        "SIGNED_ORACLE_TRAIN_SEEDS": "train_seed",
        "SIGNED_ORACLE_DIRECTION_SEEDS": "direction_seed",
        "SIGNED_ORACLE_SAMPLER_SEEDS": "sampler_seed",
        "SIGNED_ORACLE_DP_NOISE_SEEDS": "dp_noise_seed",
        "SIGNED_ORACLE_LANE_ORACLE_SEEDS": "oracle_seed",
        "SIGNED_ORACLE_LANE_CONFIRMATORY_SEEDS": "confirmatory_seed",
    }
    environment = {
        "SIGNED_ORACLE_TRAINING_STEPS": str(design["max_training_steps"]),
        "SIGNED_ORACLE_STEPS": _csv(design["resolved_state_steps"]),
        "SIGNED_ORACLE_CHECKPOINT_FRACTIONS": _csv(
            design["checkpoint_fractions"]
        ),
        "SIGNED_ORACLE_C_MULTIPLIERS": _csv(
            design["c_multipliers_to_c_mse"]
        ),
        "SIGNED_ORACLE_LOSS_C_MULTIPLIERS": _csv(
            design["loss_c_multipliers"]
        ),
        "SIGNED_ORACLE_ETA_MULTIPLIERS": _csv(
            design["eta_multipliers_to_training_lr"]
        ),
        "SIGNED_ORACLE_NUM_NOISE_REPEATS": str(
            design["num_loss_noise_repeats"]
        ),
        "SIGNED_ORACLE_EVAL_NUM_BATCHES": str(
            design["num_public_probe_batches"]
        ),
        "SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS": str(
            design["confirmatory_num_noise_repeats"]
        ),
        "SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES": str(
            design["confirmatory_eval_num_batches"]
        ),
        "SIGNED_ORACLE_STEP_MODE": str(design["step_mode"]),
        "SIGNED_ORACLE_NUM_BINS": str(design["signed_slaclip_num_bins"]),
        "SIGNED_ORACLE_SIGNED_RELEASE_REPEATS": str(
            design["signed_release_repeats"]
        ),
        "SIGNED_ORACLE_FINITE_DIFFERENCE_RADII": _csv(
            design["finite_difference_radii"]
        ),
        "SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS": _csv(
            design["observation_sensitivity_multipliers"]
        ),
        "SIGNED_ORACLE_SAVE_STEPS": str(design["save_steps"]),
        "SIGNED_ORACLE_SAVE_TOTAL_LIMIT": str(design["save_total_limit"]),
        "SIGNED_ORACLE_EVAL_STEPS": str(design["eval_steps"]),
    }
    environment.update(
        {
            environment_name: _csv(
                [row[seed_name] for row in seed_rows]
            )
            for environment_name, seed_name in seed_columns.items()
        }
    )
    if (opt_model is None) != (squad is None) or (
        opt_model is None
    ) != (python_environment is None):
        raise ValueError(
            "opt_model, squad, and python_environment must be supplied together"
        )
    if opt_model is not None and squad is not None and python_environment is not None:
        environment.update(
            {
                "DPAGGZO_OPT_MODEL_ROOT": str(opt_model.resolve()),
                "DPAGGZO_SQUAD_DATASET": str(squad.resolve()),
                "DPAGGZO_ENV": str(python_environment.resolve()),
                "PYTHON_BIN": str(
                    python_environment.resolve() / "bin" / "python"
                ),
            }
        )
    return environment


def _write_resume_environment(output_root: Path, destination: Path) -> None:
    """Write owner-only shell exports restored from the immutable manifest."""

    payload = _load_manifest(output_root)
    environment = payload.get("execution", {}).get("resume_environment")
    if not isinstance(environment, Mapping) or not environment:
        raise SystemExit("immutable manifest has no canonical resume environment")
    lines = []
    for name, value in sorted(environment.items()):
        if not isinstance(name, str) or not _ENVIRONMENT_NAME.fullmatch(name):
            raise SystemExit(f"invalid resume environment name: {name!r}")
        if not isinstance(value, str) or "\x00" in value or "\n" in value:
            raise SystemExit(f"invalid resume environment value for {name}")
        lines.append(f"export {name}={shlex.quote(value)}")
    smoke._write_text_exclusive(destination, "\n".join(lines) + "\n")


def build_payload(repo: Path, opt_model: Path, squad: Path, *, run_id: str) -> dict[str, Any]:
    if not run_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for character in run_id):
        raise ValueError("run_id contains unsupported characters")
    base = smoke.build_payload(
        repo,
        opt_model,
        squad,
        gpu_type="H200",
        partitions="quad_h200",
        cpus=48,
        memory="1400000M",
        time_limit="2-12:00:00",
    )
    design = _full_design()
    seed_rows = _lane_seeds()
    runtime_source_hashes = _runtime_source_hashes(repo)
    python_environment_raw = os.environ.get("DPAGGZO_ENV")
    if not python_environment_raw:
        raise ValueError("DPAGGZO_ENV must be set when building the full manifest")
    resume_environment = _resume_environment(
        design,
        seed_rows,
        opt_model=opt_model,
        squad=squad,
        python_environment=Path(python_environment_raw),
    )
    lanes = []
    for lane, seeds in enumerate(seed_rows):
        relative = f"lane-{lane}-trainseed-{seeds['train_seed']}"
        lanes.append(
            {
                "lane": lane,
                **seeds,
                "model_and_data_seed": seeds["train_seed"],
                "train_subset_seed": seeds["train_seed"],
                "trajectory_id": relative,
                "run_relative_dir": relative,
                "model_output_relative_dir": relative + "/model_output",
                "signed_output_relative_dir": relative + "/signed_oracle_output",
                "final_metrics_relative_path": relative + "/final_metrics.json",
                "complete_marker_relative_path": relative + "/LANE_COMPLETE",
            }
        )

    base.update(
        {
            "profile": PROFILE,
            "run_id": run_id,
            "warning": (
                "OWNER-ONLY NON-PRIVATE four-trajectory diagnostic. Exact private "
                "batch scales and reproducible Gaussian streams invalidate a DP claim."
            ),
            "repository": {
                **base["repository"],
                "runtime_source_file_sha256": runtime_source_hashes,
                "runtime_source_tree_sha256": smoke._sha256_json(
                    runtime_source_hashes
                ),
                "snapshot_copy_policy": (
                    "only Git tracked and non-ignored untracked files are copied; "
                    ".git metadata is retained for commit/status verification and "
                    "excluded from runtime source hashing"
                ),
            },
            "provenance": {
                **base["provenance"],
                "configuration_note": (
                    "OPT-1.3B/SQuAD n=1, C=10, lr=2e-6 is the established controlled "
                    "scalar-DP-ZO feasibility profile. The paper's smallest OPT tuple "
                    "is n=16, C=7.5, lr=1e-5; no paper K=1 OPT tuple is claimed."
                ),
            },
            "training": {
                **base["training"],
                "model_and_data_seed": "per-lane; see lanes.model_and_data_seed",
                "train_subset_seed": "per-lane; see lanes.train_subset_seed",
                "random_direction_seed": "per-lane; see lanes",
                "sampler_seed": "per-lane; see lanes",
                "dp_noise_seed": "per-lane; see lanes",
                "independent_trajectory_count": LANE_COUNT,
                "max_steps": design["max_training_steps"],
                "checkpoint_every_steps": design["save_steps"],
                "checkpoint_retention_limit": design["save_total_limit"],
                "evaluation_every_steps": design["eval_steps"],
                "load_best_model_at_end": True,
            },
            "diagnostic_preregistration": {
                **design,
                "oracle_seed": "per-lane; see lanes",
                "confirmatory_seed": "per-lane; see lanes",
                "signed_online_controller_enabled": False,
                "legacy_oracle_training_controller_enabled": False,
                "legacy_oracle_every_step_enabled": False,
                "real_model_update_uses_baseline_scalar_coordinate_only": True,
                "primary_scientific_unit": "independent_training_trajectory",
                "analysis_layers": [
                    "raw_exact_empirical_B objective validity",
                    "noiseless_K_bin discretization error",
                    "noisy_joint_signed_release estimation error",
                    "paired_antithetic_C_by_eta_one_step_loss_surface",
                    "unclipped_nonDP_same_state_reference",
                    "directional_quadratic_and_sign_geometry",
                ],
                "interpretation_limit": (
                    "Frozen-state association and Signed-SlaClip estimation feasibility "
                    "do not prove monotone final validation utility or causality."
                ),
            },
            "lanes": lanes,
            "artifact_contract": {
                "expected_state_steps": design["resolved_state_steps"],
                "required_analysis_files": list(smoke.REQUIRED_ANALYSIS_FILES),
                "required_complete_marker": "COMPLETE",
                "minimum_verified_complete_states_per_lane": len(
                    design["resolved_state_steps"]
                ),
                "raw_scale_persistence_enabled": True,
                "owner_only": True,
                "complete_signed_snapshots_are_immutable_across_resume": True,
                "expected_complete_state_directories_total": (
                    LANE_COUNT * len(design["resolved_state_steps"])
                ),
                "ensemble_analysis_summary_relative_path": (
                    "ensemble_analysis/analysis_summary.json"
                ),
                "required_trajectory_analysis_files": list(
                    TRAJECTORY_ANALYSIS_FILES
                ),
                "ensemble_reduction_rule": (
                    "reduce simulation rows within state, give dependent states "
                    "equal weight within trajectory, then describe exactly four "
                    "independent trajectory rows without a confidence interval"
                ),
                "stale_atomic_snapshot_temporary_policy": (
                    "on resume, atomically move matching hidden temporary trees "
                    "to owner-only forensic quarantine and hash every retained file"
                ),
            },
            "execution": {
                "single_slurm_job": True,
                "single_slurm_allocation": True,
                "nodes": 1,
                "tasks": 4,
                "concurrent_single_gpu_lanes": 4,
                "gpus": 4,
                "gpu_type": "H200",
                "partition": "quad_h200",
                "cpus": 48,
                "cpus_per_lane": 12,
                "memory": "1400000M",
                "memory_per_lane": "350000M",
                "exclusive_node": True,
                "time_limit": "2-12:00:00",
                "signal": "B:USR1@64800",
                "signal_topology": (
                    "batch-shell-only signal -> atomic shared stop marker -> "
                    "one deferred in-process wrapper relay per trainer"
                ),
                "requeue": False,
                "resume_uses_same_immutable_source_snapshot": True,
                "resume_environment": resume_environment,
                "runtime_gpu_identity_audit": (
                    "each successful lane records physical GPU UUID/name, "
                    "CUDA_VISIBLE_DEVICES, Slurm IDs, and trajectory ID; finalization "
                    "requires distinct physical UUIDs among lanes within each Slurm "
                    "allocation while retaining cross-resume UUID history"
                ),
            },
        }
    )
    return base


def _load_manifest(output_root: Path) -> dict[str, Any]:
    path = output_root / "submission_manifest.json"
    digest_path = output_root / "submission_manifest.sha256"
    if not path.is_file() or not digest_path.is_file():
        raise SystemExit(f"missing immutable submission manifest under {output_root}")
    expected = digest_path.read_text(encoding="utf-8").strip()
    actual = smoke._sha256_file(path)
    if expected != actual:
        raise SystemExit(f"submission manifest hash drift: expected {expected}, found {actual}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("profile") != PROFILE:
        raise SystemExit("unexpected full Signed-oracle manifest profile/schema")
    return payload


def verify_existing(repo: Path, output_root: Path) -> dict[str, Any]:
    payload = _load_manifest(output_root)
    expected_repo = payload["repository"]
    actual_hashes = smoke.checkout_hashes(repo)
    failures: list[str] = []
    if smoke._git(repo, "rev-parse", "HEAD") != expected_repo["commit"]:
        failures.append("Git commit changed")
    if smoke.git_status(repo) != expected_repo["git_status"]:
        failures.append("Git dirty status changed")
    if smoke._sha256_json(actual_hashes) != expected_repo["checkout_tree_sha256"]:
        failures.append("source snapshot content hash changed")
    actual_runtime_hashes = _runtime_source_hashes(repo)
    if (
        smoke._sha256_json(actual_runtime_hashes)
        != expected_repo.get("runtime_source_tree_sha256")
    ):
        failures.append("runtime-visible source tree changed or gained an unhashed file")
    for asset_name in ("opt_1_3b", "squad"):
        expected = payload["assets"][asset_name]
        actual = smoke.asset_inventory(Path(expected["path"]))
        if actual["tree_sha256"] != expected["tree_sha256"]:
            failures.append(f"{asset_name} asset tree hash changed")
    current_design = _full_design()
    expected_design = payload["diagnostic_preregistration"]
    for key in (
        "max_training_steps",
        "resolved_state_steps",
        "c_multipliers_to_c_mse",
        "eta_multipliers_to_training_lr",
        "num_loss_noise_repeats",
        "num_public_probe_batches",
        "step_mode",
        "signed_slaclip_num_bins",
        "signed_release_repeats",
        "finite_difference_radii",
        "loss_c_multipliers",
        "confirmatory_num_noise_repeats",
        "confirmatory_eval_num_batches",
        "observation_sensitivity_multipliers",
        "save_raw_scales",
        "save_steps",
        "save_total_limit",
        "eval_steps",
    ):
        if current_design[key] != expected_design[key]:
            failures.append(f"resume design drift for {key}")
    current_seeds = _lane_seeds()
    for lane, expected_lane in zip(current_seeds, payload["lanes"]):
        for key, value in lane.items():
            if value != expected_lane[key]:
                failures.append(
                    f"resume seed drift lane={expected_lane['lane']} field={key}"
                )
    try:
        current_resume_environment = _resume_environment(
            current_design,
            current_seeds,
            opt_model=Path(os.environ["DPAGGZO_OPT_MODEL_ROOT"]),
            squad=Path(os.environ["DPAGGZO_SQUAD_DATASET"]),
            python_environment=Path(os.environ["DPAGGZO_ENV"]),
        )
    except KeyError as exc:
        failures.append(f"resume environment is missing {exc.args[0]}")
    else:
        if current_resume_environment != payload.get("execution", {}).get(
            "resume_environment"
        ):
            failures.append("canonical resume environment drift")
    if failures:
        raise SystemExit("source/asset verification failed: " + "; ".join(failures))
    print(
        "Full Signed-oracle source/assets verified: "
        f"commit={expected_repo['commit']} tree={expected_repo['checkout_tree_sha256']}"
    )
    return payload


def _lane_artifacts(repo: Path, output_root: Path, payload: Mapping[str, Any], lane: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    pseudo = {
        "execution": {"signed_output_relative_dir": lane["signed_output_relative_dir"]},
        "artifact_contract": {
            "expected_state_steps": payload["artifact_contract"]["expected_state_steps"],
            "minimum_verified_complete_states": payload["artifact_contract"][
                "minimum_verified_complete_states_per_lane"
            ],
        },
    }
    return smoke._artifact_reports(repo, output_root, pseudo)


def _runtime_metrics(output_root: Path, lane: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    lane_root = output_root / str(lane["run_relative_dir"])
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for path in sorted(lane_root.glob("attempts/*/runtime_metrics.json")):
        try:
            value = smoke._read_json(path)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        if not isinstance(value, Mapping):
            failures.append(f"runtime metrics are not an object: {path}")
            continue
        records.append({"path": str(path), **dict(value)})
    successful = [
        row
        for row in records
        if row.get("cuda_available") is True
        and row.get("exit_code") == 0
        and "H200" in str(row.get("cuda_device_name", "")).upper()
        and bool(row.get("cuda_device_uuid"))
        and bool(row.get("cuda_visible_devices"))
        and row.get("slurm_local_id") is not None
        and row.get("slurm_process_id") is not None
        and row.get("trajectory_id") == lane.get("run_relative_dir")
    ]
    if not successful:
        failures.append(
            f"lane {lane['lane']} has no successful H200 runtime record with "
            "GPU UUID/visibility, Slurm IDs, and matching trajectory identity"
        )
    return records, failures


def _analysis_status(
    path: Path, *, expected_trajectory_count: int
) -> tuple[list[str], list[str]]:
    if not path.is_file():
        return [f"missing analysis summary: {path}"], []
    failures: list[str] = []
    warnings: list[str] = []
    try:
        value = smoke._read_json(path)
    except ValueError as exc:
        return [str(exc)], []
    if not isinstance(value, Mapping):
        failures.append(f"analysis summary is not a JSON object: {path}")
        return failures, warnings
    if value.get("plots_requested") is not True:
        failures.append(f"plots were not requested according to {path}")
    plots = value.get("plots")
    if not isinstance(plots, list) or len(plots) != 8:
        failures.append(f"analysis did not account for all eight plots: {path}")
        plots = []
    written = 0
    skipped = 0
    for item in plots:
        if not isinstance(item, Mapping):
            failures.append(f"analysis plot manifest contains a non-object: {path}")
            continue
        status = item.get("status")
        if status == "written":
            written += 1
            for field in ("filename", "data_filename"):
                relative = item.get(field)
                if not isinstance(relative, str) or not relative:
                    failures.append(
                        f"written plot lacks {field}: {item.get('plot')} in {path}"
                    )
                elif not (path.parent / relative).is_file():
                    failures.append(
                        f"written plot artifact is missing: {path.parent / relative}"
                    )
        elif status == "skipped":
            skipped += 1
            reason = item.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                failures.append(
                    f"skipped plot lacks an explicit scientific reason: {path}"
                )
            else:
                warnings.append(
                    f"analysis legitimately skipped plot {item.get('plot')!r}: {reason}"
                )
        else:
            failures.append(f"unknown plot status {status!r}: {path}")
    if value.get("plots_written") != written or value.get("plots_skipped") != skipped:
        failures.append(f"analysis plot counters disagree with manifest: {path}")

    trajectory = value.get("trajectory_analysis")
    if not isinstance(trajectory, Mapping):
        failures.append(f"analysis lacks trajectory-level reducer summary: {path}")
    elif trajectory.get("independent_trajectory_count") != expected_trajectory_count:
        failures.append(
            "analysis independent-trajectory count mismatch: "
            f"expected {expected_trajectory_count}, found "
            f"{trajectory.get('independent_trajectory_count')} in {path}"
        )
    output_files = value.get("output_files")
    if not isinstance(output_files, list):
        failures.append(f"analysis output_files is not an array: {path}")
        output_files = []
    for relative in TRAJECTORY_ANALYSIS_FILES:
        if relative not in output_files:
            failures.append(f"analysis did not register {relative}: {path}")
        if not (path.parent / relative).is_file():
            failures.append(f"analysis trajectory artifact is missing: {path.parent / relative}")
    if path.stat().st_mode & 0o077:
        failures.append(f"analysis summary is not owner-only: {path}")
    return failures, warnings


def _gpu_allocation_audit(
    lane_results: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Audit distinct physical GPUs per Slurm attempt, allowing resume moves.

    A trajectory may legitimately resume on another H200.  Uniqueness is
    therefore an allocation-local property: lanes participating in the same
    Slurm job must have distinct UUIDs, while one lane may have a UUID history
    across several jobs.
    """

    assignments: dict[str, dict[str, str]] = {}
    failures: list[str] = []
    for lane_result in lane_results:
        lane = str(lane_result["lane"])
        expected_trajectory = str(lane_result["trajectory_id"])
        for row in lane_result.get("runtime_attempts", []):
            if not (
                row.get("cuda_available") is True
                and "H200" in str(row.get("cuda_device_name", "")).upper()
                and bool(row.get("cuda_device_uuid"))
            ):
                continue
            if row.get("trajectory_id") != expected_trajectory:
                failures.append(
                    f"lane {lane} runtime trajectory mismatch in {row.get('path')}"
                )
                continue
            job_id = row.get("slurm_job_id")
            if not isinstance(job_id, str) or not job_id:
                failures.append(
                    f"lane {lane} H200 runtime record lacks Slurm job ID: "
                    f"{row.get('path')}"
                )
                continue
            gpu_uuid = str(row["cuda_device_uuid"])
            job_assignments = assignments.setdefault(job_id, {})
            previous = job_assignments.get(lane)
            if previous is not None and previous != gpu_uuid:
                failures.append(
                    f"lane {lane} reports two GPU UUIDs within Slurm job {job_id}: "
                    f"{previous} and {gpu_uuid}"
                )
            else:
                job_assignments[lane] = gpu_uuid

    summary: dict[str, dict[str, Any]] = {}
    for job_id, lane_to_uuid in sorted(assignments.items()):
        distinct = set(lane_to_uuid.values())
        if len(distinct) != len(lane_to_uuid):
            failures.append(
                f"Slurm job {job_id} did not use distinct physical GPU UUIDs "
                f"across participating lanes: {lane_to_uuid}"
            )
        summary[job_id] = {
            "lane_to_gpu_uuid": dict(sorted(lane_to_uuid.items())),
            "participating_lane_count": len(lane_to_uuid),
            "distinct_gpu_count": len(distinct),
        }
    if not summary:
        failures.append("no Slurm allocation contained auditable H200 UUID records")
    return summary, failures


def collect_progress(repo: Path, output_root: Path, payload: Mapping[str, Any], exit_codes: Sequence[int]) -> dict[str, Any]:
    lanes = []
    for lane in payload["lanes"]:
        reports, failures = _lane_artifacts(repo, output_root, payload, lane)
        run_root = output_root / str(lane["run_relative_dir"])
        lanes.append(
            {
                "lane": lane["lane"],
                "run_relative_dir": lane["run_relative_dir"],
                "verified_complete_state_steps": [row["state_step"] for row in reports],
                "artifact_failures": failures,
                "latest_checkpoint": _latest_checkpoint(run_root / "model_output"),
                "final_metrics_present": (run_root / "final_metrics.json").is_file(),
                "lane_complete": (run_root / "LANE_COMPLETE").is_file(),
                "attempt_exit_code": (
                    exit_codes[int(lane["lane"])] if len(exit_codes) == LANE_COUNT else None
                ),
            }
        )
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "artifact_classification": CLASSIFICATION,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": payload["run_id"],
        "lanes": lanes,
        "resume_command": (
            "bash hpc/andyhpc/submit_signed_oracle_full.sh --resume "
            + str(output_root)
        ),
    }


def _latest_checkpoint(model_output: Path) -> int | None:
    steps = []
    if model_output.is_dir():
        for path in model_output.glob("checkpoint-*"):
            try:
                steps.append(int(path.name.split("-", 1)[1]))
            except (IndexError, ValueError):
                continue
    return max(steps) if steps else None


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _owner_only_tree_inventory(root: Path) -> list[dict[str, Any]]:
    """Validate, lock down, and hash a quarantined partial snapshot tree."""

    inventory: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        mode = path.lstat().st_mode
        relative = path.relative_to(root).as_posix()
        if stat.S_ISLNK(mode):
            raise SystemExit(
                f"refusing to inventory a linked partial snapshot entry: {path}"
            )
        if stat.S_ISDIR(mode):
            path.chmod(0o700)
            continue
        if not stat.S_ISREG(mode):
            raise SystemExit(
                f"refusing to inventory a special partial snapshot entry: {path}"
            )
        path.chmod(0o600)
        inventory.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": smoke._sha256_file(path),
            }
        )
    root.chmod(0o700)
    return inventory


def _safe_relative_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str):
        raise SystemExit(f"manifest {field} must be a string")
    relative = Path(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise SystemExit(f"manifest {field} is not a safe relative path")
    return relative


def quarantine_stale_snapshot_temporaries(
    output_root: Path, payload: Mapping[str, Any], *, attempt_id: str
) -> dict[str, Any]:
    """Move hard-kill leftovers aside without deleting or reusing them.

    Atomic snapshot publication uses hidden sibling directories named
    ``.state-step-...tmp-*``.  A normal exception removes them, while a node
    loss can leave one behind.  Resume never treats such a directory as a
    checkpoint: it is atomically renamed into an attempt-specific forensic
    quarantine, recursively owner-locked, and fully inventoried.
    """

    if not _ATTEMPT_ID.fullmatch(attempt_id):
        raise SystemExit("attempt id contains unsupported characters")
    attempt_root = output_root / "attempts" / attempt_id
    if not attempt_root.is_dir() or attempt_root.is_symlink():
        raise SystemExit(f"attempt root must already exist: {attempt_root}")
    report_path = attempt_root / "quarantined_partial_snapshots.json"
    if report_path.exists() or report_path.is_symlink():
        raise SystemExit(f"refusing to overwrite quarantine report: {report_path}")

    candidates: list[tuple[int, Path]] = []
    for lane in payload.get("lanes", []):
        lane_number = int(lane["lane"])
        signed_relative = _safe_relative_path(
            lane["signed_output_relative_dir"],
            field=f"lanes.{lane_number}.signed_output_relative_dir",
        )
        checkpoint_root = output_root / signed_relative / "oracle_checkpoints"
        if not checkpoint_root.exists():
            continue
        if not checkpoint_root.is_dir() or checkpoint_root.is_symlink():
            raise SystemExit(f"invalid oracle checkpoint root: {checkpoint_root}")
        for candidate in sorted(checkpoint_root.iterdir(), key=lambda item: item.name):
            if not candidate.name.startswith("."):
                continue
            if not _ATOMIC_SNAPSHOT_TEMP.fullmatch(candidate.name):
                # Other hidden entries are not silently moved under a pattern
                # intended specifically for atomic snapshot leftovers.
                continue
            if candidate.is_symlink() or not candidate.is_dir():
                raise SystemExit(
                    f"partial snapshot candidate is not a real directory: {candidate}"
                )
            candidates.append((lane_number, candidate))

    records: list[dict[str, Any]] = []
    quarantine_attempt = (
        output_root / "quarantined_partial_snapshots" / f"attempt-{attempt_id}"
    )
    if candidates:
        quarantine_attempt.mkdir(parents=True, mode=0o700)
    for lane_number, source in candidates:
        lane_quarantine = quarantine_attempt / f"lane-{lane_number}"
        lane_quarantine.mkdir(mode=0o700, exist_ok=True)
        destination = lane_quarantine / source.name
        if destination.exists() or destination.is_symlink():
            raise SystemExit(f"quarantine target already exists: {destination}")
        os.rename(source, destination)
        inventory = _owner_only_tree_inventory(destination)
        records.append(
            {
                "lane": lane_number,
                "source_relative_path": str(source.relative_to(output_root)),
                "quarantine_relative_path": str(destination.relative_to(output_root)),
                "file_count": len(inventory),
                "total_bytes": sum(int(row["size_bytes"]) for row in inventory),
                "inventory_sha256": smoke._sha256_json(inventory),
                "files": inventory,
            }
        )

    report = {
        "schema_version": 1,
        "profile": PROFILE,
        "artifact_classification": CLASSIFICATION,
        "attempt_id": attempt_id,
        "quarantined_utc": datetime.now(timezone.utc).isoformat(),
        "quarantined_count": len(records),
        "policy": (
            "forensic owner-only quarantine; never interpreted as COMPLETE, "
            "never used for resume, and never deleted automatically"
        ),
        "records": records,
    }
    _atomic_json(report_path, report)
    return report


def finalize(repo: Path, output_root: Path, exit_codes: Sequence[int]) -> int:
    payload = _load_manifest(output_root)
    failures: list[str] = []
    warnings: list[str] = []
    lane_results = []
    if list(exit_codes) != [0] * LANE_COUNT:
        failures.append(f"lane exit codes are not all zero: {list(exit_codes)}")
    for lane in payload["lanes"]:
        reports, artifact_failures = _lane_artifacts(repo, output_root, payload, lane)
        runtime, runtime_failures = _runtime_metrics(output_root, lane)
        run_root = output_root / str(lane["run_relative_dir"])
        lane_failures = list(artifact_failures) + list(runtime_failures)
        analysis_failures, analysis_warnings = _analysis_status(
            run_root / "signed_oracle_analysis" / "analysis_summary.json",
            expected_trajectory_count=1,
        )
        lane_failures.extend(analysis_failures)
        lane_warnings = list(analysis_warnings)
        warnings.extend(
            f"lane {lane['lane']}: {warning}" for warning in lane_warnings
        )
        for required in (
            run_root / "final_metrics.json",
            run_root / "LANE_COMPLETE",
        ):
            if not required.is_file():
                lane_failures.append(f"missing final lane artifact: {required}")
        failures.extend(f"lane {lane['lane']}: {failure}" for failure in lane_failures)
        lane_results.append(
            {
                "lane": lane["lane"],
                "trajectory_id": lane["trajectory_id"],
                "seeds": {
                    key: lane[key]
                    for key in (
                        "train_seed",
                        "direction_seed",
                        "sampler_seed",
                        "dp_noise_seed",
                        "oracle_seed",
                        "confirmatory_seed",
                    )
                },
                "verified_states": reports,
                "runtime_attempts": runtime,
                "failures": lane_failures,
                "warnings": lane_warnings,
            }
        )
    ensemble_summary = output_root / str(
        payload["artifact_contract"]["ensemble_analysis_summary_relative_path"]
    )
    total_states = sum(len(row["verified_states"]) for row in lane_results)
    if total_states != int(
        payload["artifact_contract"]["expected_complete_state_directories_total"]
    ):
        failures.append(
            "ensemble COMPLETE-state count mismatch: "
            f"expected {payload['artifact_contract']['expected_complete_state_directories_total']}, "
            f"found {total_states}"
        )
    ensemble_failures, ensemble_warnings = _analysis_status(
        ensemble_summary, expected_trajectory_count=LANE_COUNT
    )
    failures.extend(ensemble_failures)
    warnings.extend(f"ensemble: {warning}" for warning in ensemble_warnings)
    gpu_assignments_by_job, gpu_audit_failures = _gpu_allocation_audit(lane_results)
    failures.extend(gpu_audit_failures)
    completion = {
        "schema_version": 1,
        "profile": PROFILE,
        "artifact_classification": CLASSIFICATION,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "overall_success": not failures,
        "source_commit": payload["repository"]["commit"],
        "source_tree_sha256": payload["repository"]["checkout_tree_sha256"],
        "lane_exit_codes": list(exit_codes),
        "lanes": lane_results,
        "verified_complete_state_directories_total": total_states,
        "ensemble_analysis_summary": str(ensemble_summary),
        "gpu_assignments_by_slurm_job": gpu_assignments_by_job,
        "failures": failures,
        "warnings": warnings,
    }
    if failures:
        _atomic_json(output_root / "finalization_failure_status.json", completion)
    else:
        smoke._write_json_exclusive(output_root / "completion_status.json", completion)
    print(json.dumps(completion, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if not failures else 1


def _parse_exit_codes(raw: str) -> list[int]:
    try:
        values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError("--lane-exit-codes must contain integers") from exc
    if len(values) != LANE_COUNT:
        raise ValueError(f"--lane-exit-codes must contain {LANE_COUNT} values")
    return values


def _get_field(payload: Any, dotted_name: str) -> Any:
    value = payload
    for part in dotted_name.split("."):
        if isinstance(value, Mapping):
            if part not in value:
                raise SystemExit(f"manifest field does not exist: {dotted_name}")
            value = value[part]
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and part.isdigit():
            index = int(part)
            if index >= len(value):
                raise SystemExit(f"manifest sequence index is out of range: {dotted_name}")
            value = value[index]
        else:
            raise SystemExit(f"manifest field does not exist: {dotted_name}")
    if isinstance(value, (dict, list)):
        print(json.dumps(value, separators=(",", ":"), sort_keys=True))
    else:
        print(value)
    return value


def _record_submission(output_root: Path, job_id: str, resume: int) -> None:
    if not job_id or any(character not in "0123456789;._-" for character in job_id):
        raise ValueError("submission id contains unsupported characters")
    path = output_root / "submission_attempts.jsonl"
    record = {
        "submitted_utc": datetime.now(timezone.utc).isoformat(),
        "job_id": job_id,
        "resume": bool(resume),
    }
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(
            descriptor,
            (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode(),
        )
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--lane-exit-codes", default="0,0,0,0")
    parser.add_argument("--get")
    parser.add_argument("--record-submission")
    parser.add_argument("--resume-attempt", type=int, choices=(0, 1), default=0)
    parser.add_argument("--write-resume-env", type=Path)
    parser.add_argument("--quarantine-partials", action="store_true")
    parser.add_argument("--attempt-id")
    args = parser.parse_args()
    repo = args.repo.resolve()
    output_root = args.output_root.resolve()
    selected = sum(
        bool(value)
        for value in (
            args.verify_existing,
            args.progress,
            args.finalize,
            args.get,
            args.record_submission,
            args.write_resume_env,
            args.quarantine_partials,
        )
    )
    if selected > 1:
        parser.error("select exactly one read/update mode")
    if args.get:
        _get_field(_load_manifest(output_root), args.get)
        return 0
    if args.record_submission:
        _load_manifest(output_root)
        _record_submission(output_root, args.record_submission, args.resume_attempt)
        return 0
    if args.write_resume_env:
        _write_resume_environment(output_root, args.write_resume_env.resolve())
        return 0
    if args.quarantine_partials:
        if not args.attempt_id:
            parser.error("--quarantine-partials requires --attempt-id")
        payload = _load_manifest(output_root)
        report = quarantine_stale_snapshot_temporaries(
            output_root, payload, attempt_id=args.attempt_id
        )
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if args.attempt_id:
        parser.error("--attempt-id is only valid with --quarantine-partials")
    if args.verify_existing:
        verify_existing(repo, output_root)
        return 0
    if args.progress:
        payload = _load_manifest(output_root)
        progress = collect_progress(
            repo, output_root, payload, _parse_exit_codes(args.lane_exit_codes)
        )
        _atomic_json(output_root / "progress_status.json", progress)
        print(json.dumps(progress, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if args.finalize:
        return finalize(repo, output_root, _parse_exit_codes(args.lane_exit_codes))
    if args.opt_model is None or args.squad is None or args.run_id is None:
        parser.error("--opt-model, --squad, and --run-id are required for creation")
    if (output_root / "submission_manifest.json").exists():
        raise SystemExit(f"refusing to overwrite manifest under {output_root}")
    payload = build_payload(
        repo, args.opt_model.resolve(), args.squad.resolve(), run_id=args.run_id
    )
    manifest = output_root / "submission_manifest.json"
    smoke._write_json_exclusive(manifest, payload)
    smoke._write_text_exclusive(
        output_root / "submission_manifest.sha256",
        smoke._sha256_file(manifest) + "\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
