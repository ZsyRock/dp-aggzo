#!/usr/bin/env python3
"""Preregister and audit the two-A100 oracle C/eta pilot.

The pilot is deliberately NON-PRIVATE: the raw-oracle lane observes exact
per-example DP-ZO coefficients.  This manifest makes that classification,
the paired policies, the immutable source snapshot, all seed streams, and the
resume contract explicit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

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


PROFILE = "opt1.3b-squad-k1-oracle-ceta-2xa100-pilot-v1"
CLASSIFICATION = "owner_only_non_private_oracle_controller"
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")

REQUIRED_POLICIES = ("fixed_dpzo", "raw_loss_surrogate_lag_one_rolling")
OPTIONAL_POLICY = "raw_loss_surrogate_lag_one_c_only"
ANALYSIS_RELATIVE_DIR = "analysis"
LANE_RELATIVE_DIRS = {
    "fixed_dpzo": "arms/fixed_dpzo",
    "raw_loss_surrogate_lag_one_rolling": (
        "arms/raw_loss_surrogate_lag_one_rolling"
    ),
    OPTIONAL_POLICY: "arms/raw_loss_surrogate_lag_one_c_only",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compact_inventory(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": value["path"],
        "file_count": value["file_count"],
        "total_bytes": value["total_bytes"],
        "tree_sha256": value["tree_sha256"],
    }


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _env_float(name: str, default: float, *, positive: bool = False) -> float:
    raw = os.environ.get(name, repr(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(value) or (positive and value <= 0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "1" if default else "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _csv_floats(
    name: str, default: str, *, allow_zero: bool = False
) -> list[float]:
    raw = os.environ.get(name, default).strip()
    try:
        values = [float(token.strip()) for token in raw.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated numbers") from exc
    lower_invalid = (
        (lambda value: value < 0)
        if allow_zero
        else (lambda value: value <= 0)
    )
    if not values or any(
        not math.isfinite(value) or lower_invalid(value) for value in values
    ):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must contain finite {qualifier} values")
    if values != sorted(set(values)):
        raise ValueError(f"{name} must be unique and increasing")
    if sum(math.isclose(value, 1.0, abs_tol=1e-12) for value in values) != 1:
        raise ValueError(f"{name} must contain exactly one 1.0 anchor")
    return values


def _optional_csv_floats(name: str, default: str = "") -> list[float]:
    raw = os.environ.get(name, default).strip()
    if not raw:
        return []
    try:
        values = [float(token.strip()) for token in raw.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated numbers") from exc
    if values != sorted(set(values)) or any(
        not math.isfinite(value) or value <= 0 for value in values
    ):
        raise ValueError(f"{name} must contain unique increasing positive values")
    return values


def _csv_steps(name: str, default: str, pilot_steps: int) -> list[int]:
    raw = os.environ.get(name, default).strip()
    try:
        values = [int(token.strip()) for token in raw.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated integers") from exc
    if not values or values != sorted(set(values)):
        raise ValueError(f"{name} must be unique and increasing")
    if any(value < 0 or value >= pilot_steps for value in values):
        raise ValueError(f"{name} values must satisfy 0 <= step < pilot_steps")
    return values


def resolved_design() -> dict[str, Any]:
    """Resolve the exact design inherited by every initial/resume attempt."""

    accounting_horizon = _env_int(
        "ORACLE_CETA_ACCOUNTING_HORIZON", 1000, minimum=1
    )
    pilot_steps = _env_int("ORACLE_CETA_PILOT_STEPS", 30, minimum=1)
    if pilot_steps > accounting_horizon:
        raise ValueError(
            "ORACLE_CETA_PILOT_STEPS cannot exceed accounting horizon"
        )
    snapshot_steps = _csv_steps(
        "ORACLE_CETA_SNAPSHOT_STEPS", "0,5,10,20,29", pilot_steps
    )
    eval_steps = _env_int("ORACLE_CETA_EVAL_STEPS", 10, minimum=1)
    save_steps = _env_int("ORACLE_CETA_SAVE_STEPS", 10, minimum=1)
    if save_steps % eval_steps != 0:
        raise ValueError(
            "ORACLE_CETA_SAVE_STEPS must be an integer multiple of "
            "ORACLE_CETA_EVAL_STEPS because load_best_model_at_end is enabled"
        )
    save_total_limit = _env_int(
        "ORACLE_CETA_SAVE_TOTAL_LIMIT", 8, minimum=1
    )
    candidate_multipliers = _csv_floats(
        "ORACLE_CETA_CANDIDATE_MULTIPLIERS",
        "0.25,0.375,0.5,0.625,0.75,0.875,1,1.25,1.5,2,3,4",
    )
    absolute_candidates = _optional_csv_floats(
        "ORACLE_CETA_ABSOLUTE_CANDIDATES"
    )
    surface_c_multipliers = _csv_floats(
        "ORACLE_CETA_SURFACE_C_MULTIPLIERS",
        "0.25,0.5,0.75,1,1.5,2,4",
    )
    surface_eta_multipliers = _csv_floats(
        "ORACLE_CETA_SURFACE_ETA_MULTIPLIERS",
        "0,0.25,0.5,0.75,1,1.5,2,4",
        allow_zero=True,
    )
    run_c_only = _env_bool("ORACLE_CETA_RUN_C_ONLY", False)
    design = {
        "accounting_horizon_steps": accounting_horizon,
        "pilot_committed_steps": pilot_steps,
        "snapshot_state_steps": snapshot_steps,
        "candidate_multipliers": candidate_multipliers,
        "absolute_candidates": absolute_candidates,
        "surface_c_multipliers": surface_c_multipliers,
        "surface_eta_multipliers": surface_eta_multipliers,
        "initial_clip_threshold": _env_float(
            "ORACLE_CETA_INITIAL_C", 10.0, positive=True
        ),
        "initial_learning_rate": _env_float(
            "ORACLE_CETA_INITIAL_ETA", 2e-6, positive=True
        ),
        "signed_slaclip_num_bins": _env_int(
            "ORACLE_CETA_NUM_BINS", 40, minimum=1
        ),
        "c_min": _env_float(
            "ORACLE_CETA_C_MIN", 0.25, positive=True
        ),
        "c_max": _env_float(
            "ORACLE_CETA_C_MAX", 40.0, positive=True
        ),
        "eta_min": _env_float("ORACLE_CETA_ETA_MIN", 0.0),
        "eta_max": _env_float(
            "ORACLE_CETA_ETA_MAX", 1e-4, positive=True
        ),
        "log_c_ema_rate": _env_float(
            "ORACLE_CETA_C_EMA_RATE", 0.5, positive=True
        ),
        "log_eta_ema_rate": _env_float(
            "ORACLE_CETA_ETA_EMA_RATE", 0.5, positive=True
        ),
        "max_c_relative_change": _env_float(
            "ORACLE_CETA_MAX_C_RELATIVE_CHANGE", 0.25
        ),
        "max_eta_relative_change": _env_float(
            "ORACLE_CETA_MAX_ETA_RELATIVE_CHANGE", 1.0
        ),
        "weak_signal_tolerance": _env_float(
            "ORACLE_CETA_WEAK_SIGNAL_TOLERANCE", 1e-12
        ),
        "visible_only_live": _env_bool(
            "ORACLE_CETA_VISIBLE_ONLY_LIVE", False
        ),
        "eval_steps": eval_steps,
        "save_steps": save_steps,
        "save_total_limit": save_total_limit,
        "run_optional_c_only": run_c_only,
        "required_policies": list(REQUIRED_POLICIES),
        "optional_policy": OPTIONAL_POLICY,
        "selection_timing": "rolling state statistics select the next live step",
        "signed_joint_release_enabled": True,
        "signed_online_controller_enabled": False,
        "legacy_mse_controller_enabled": False,
        "raw_scale_persistence_enabled": True,
        "full_surface_is_shadow_only": True,
        "step_zero_joint_snapshot_is_gate1": True,
    }
    if not design["c_min"] <= design["initial_clip_threshold"] <= design["c_max"]:
        raise ValueError("ORACLE_CETA C bounds must contain initial C")
    if not design["eta_min"] <= design["initial_learning_rate"] <= design["eta_max"]:
        raise ValueError("ORACLE_CETA eta bounds must contain initial eta")
    if design["eta_min"] < 0:
        raise ValueError("ORACLE_CETA_ETA_MIN must be non-negative")
    for name in ("log_c_ema_rate", "log_eta_ema_rate"):
        if design[name] > 1:
            raise ValueError(f"{name} must not exceed 1")
    for name in (
        "max_c_relative_change",
        "max_eta_relative_change",
        "weak_signal_tolerance",
    ):
        if design[name] < 0:
            raise ValueError(f"{name} must be non-negative")
    return design


def _seed_rows() -> dict[str, dict[str, int]]:
    shared = {
        "train_seed": _env_int("ORACLE_CETA_TRAIN_SEED", 0),
        "direction_seed": _env_int("ORACLE_CETA_DIRECTION_SEED", 100),
        "sampler_seed": _env_int("ORACLE_CETA_SAMPLER_SEED", 314159),
        "dp_noise_seed": _env_int("ORACLE_CETA_DP_NOISE_SEED", 271828),
        "oracle_seed": _env_int("ORACLE_CETA_ORACLE_SEED", 20260730),
    }
    return {
        "fixed_dpzo": dict(shared),
        "raw_loss_surrogate_lag_one_rolling": dict(shared),
        OPTIONAL_POLICY: dict(shared),
    }


def _resume_environment(
    design: Mapping[str, Any],
    seeds: Mapping[str, Mapping[str, int]],
    *,
    opt_model: Path,
    squad: Path,
    python_environment: Path,
) -> dict[str, str]:
    shared = seeds["fixed_dpzo"]
    values = {
        "ORACLE_CETA_ACCOUNTING_HORIZON": design["accounting_horizon_steps"],
        "ORACLE_CETA_PILOT_STEPS": design["pilot_committed_steps"],
        "ORACLE_CETA_SNAPSHOT_STEPS": ",".join(
            str(value) for value in design["snapshot_state_steps"]
        ),
        "ORACLE_CETA_CANDIDATE_MULTIPLIERS": ",".join(
            format(value, ".17g")
            for value in design["candidate_multipliers"]
        ),
        "ORACLE_CETA_ABSOLUTE_CANDIDATES": ",".join(
            format(value, ".17g")
            for value in design["absolute_candidates"]
        ),
        "ORACLE_CETA_SURFACE_C_MULTIPLIERS": ",".join(
            format(value, ".17g")
            for value in design["surface_c_multipliers"]
        ),
        "ORACLE_CETA_SURFACE_ETA_MULTIPLIERS": ",".join(
            format(value, ".17g")
            for value in design["surface_eta_multipliers"]
        ),
        "ORACLE_CETA_INITIAL_C": format(
            float(design["initial_clip_threshold"]), ".17g"
        ),
        "ORACLE_CETA_INITIAL_ETA": format(
            float(design["initial_learning_rate"]), ".17g"
        ),
        "ORACLE_CETA_NUM_BINS": design["signed_slaclip_num_bins"],
        "ORACLE_CETA_C_MIN": format(float(design["c_min"]), ".17g"),
        "ORACLE_CETA_C_MAX": format(float(design["c_max"]), ".17g"),
        "ORACLE_CETA_ETA_MIN": format(float(design["eta_min"]), ".17g"),
        "ORACLE_CETA_ETA_MAX": format(float(design["eta_max"]), ".17g"),
        "ORACLE_CETA_C_EMA_RATE": format(
            float(design["log_c_ema_rate"]), ".17g"
        ),
        "ORACLE_CETA_ETA_EMA_RATE": format(
            float(design["log_eta_ema_rate"]), ".17g"
        ),
        "ORACLE_CETA_MAX_C_RELATIVE_CHANGE": format(
            float(design["max_c_relative_change"]), ".17g"
        ),
        "ORACLE_CETA_MAX_ETA_RELATIVE_CHANGE": format(
            float(design["max_eta_relative_change"]), ".17g"
        ),
        "ORACLE_CETA_WEAK_SIGNAL_TOLERANCE": format(
            float(design["weak_signal_tolerance"]), ".17g"
        ),
        "ORACLE_CETA_VISIBLE_ONLY_LIVE": int(
            bool(design["visible_only_live"])
        ),
        "ORACLE_CETA_EVAL_STEPS": design["eval_steps"],
        "ORACLE_CETA_SAVE_STEPS": design["save_steps"],
        "ORACLE_CETA_SAVE_TOTAL_LIMIT": design["save_total_limit"],
        "ORACLE_CETA_RUN_C_ONLY": int(bool(design["run_optional_c_only"])),
        "ORACLE_CETA_TRAIN_SEED": shared["train_seed"],
        "ORACLE_CETA_DIRECTION_SEED": shared["direction_seed"],
        "ORACLE_CETA_SAMPLER_SEED": shared["sampler_seed"],
        "ORACLE_CETA_DP_NOISE_SEED": shared["dp_noise_seed"],
        "ORACLE_CETA_ORACLE_SEED": shared["oracle_seed"],
        "DPAGGZO_OPT_MODEL_ROOT": str(opt_model.resolve()),
        "DPAGGZO_SQUAD_DATASET": str(squad.resolve()),
        "DPAGGZO_ENV": str(python_environment.resolve()),
        "PYTHON_BIN": str(python_environment.resolve() / "bin" / "python"),
    }
    return {name: str(value) for name, value in values.items()}


def build_payload(
    repo: Path,
    output_root: Path,
    opt_model: Path,
    squad: Path,
    python_environment: Path,
    run_id: str,
) -> dict[str, Any]:
    if not _SAFE_ID.fullmatch(run_id):
        raise ValueError("run_id contains unsupported characters")
    design = resolved_design()
    seeds = _seed_rows()
    hashes = checkout_hashes(repo)
    opt_inventory = asset_inventory(opt_model)
    squad_inventory = asset_inventory(squad)
    lanes = [
        {
            "policy": policy,
            "oracle_ceta_mode": {
                "fixed_dpzo": "fixed",
                "raw_loss_surrogate_lag_one_rolling": "joint",
                OPTIONAL_POLICY: "c_only",
            }[policy],
            "required": policy in REQUIRED_POLICIES,
            "run_relative_dir": relative,
            "seeds": seeds[policy],
        }
        for policy, relative in LANE_RELATIVE_DIRS.items()
        if policy != OPTIONAL_POLICY or design["run_optional_c_only"]
    ]
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "run_id": run_id,
        "created_utc": _utc_now(),
        "artifact_classification": CLASSIFICATION,
        "warning": (
            "OWNER-ONLY NON-PRIVATE experiment. Exact per-example scales and a "
            "data-dependent oracle C/eta controller invalidate a DP claim."
        ),
        "repository": {
            "path": str(repo.resolve()),
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "branch", "--show-current"),
            "git_status": git_status(repo),
            "checkout_file_sha256": hashes,
            "checkout_tree_sha256": _sha256_json(hashes),
            "source_snapshot": True,
        },
        "provenance": {
            "paper": PAPER_URL,
            "official_artifact_readme": OFFICIAL_README,
            "official_artifact_commit": OFFICIAL_ARTIFACT_COMMIT,
            "configuration_note": (
                "C0=10 and eta0=2e-6 are the established controlled scalar "
                "DP-ZO feasibility initial values. They are not presented as "
                "the paper's OPT/SQuAD n=1 recommendation."
            ),
        },
        "assets": {
            "opt_1_3b": _compact_inventory(opt_inventory),
            "squad": _compact_inventory(squad_inventory),
            "python_environment": str(python_environment.resolve()),
        },
        "training": {
            "model": "OPT-1.3B",
            "task": "SQuAD",
            "method": "slaclip scalar DP-ZO with Signed joint release",
            "num_zeroth_order_directions": 1,
            "zo_finite_difference_epsilon": 1e-3,
            "target_epsilon_nominal": 2.0,
            "delta": 1e-5,
            "poisson_sample_rate": 0.064,
            "public_expected_batch_size": 64,
            "privacy_accounting_horizon_steps": design[
                "accounting_horizon_steps"
            ],
            "actual_pilot_committed_steps": design["pilot_committed_steps"],
            "privacy_rng_mode": "reproducible_non_private",
            "logging_mode": "diagnostic_non_private",
        },
        "design": design,
        "lanes": lanes,
        "artifact_contract": {
            "lane_complete_marker": "LANE_COMPLETE",
            "final_metrics": "final_metrics.json",
            "controller_jsonl": "model_output/privacy_events.jsonl",
            "signed_snapshot_root": (
                "signed_oracle_output/oracle_checkpoints"
            ),
            "gate1_definition": (
                "raw_loss_surrogate_lag_one_rolling state-step-000000 Signed-oracle "
                "snapshot"
            ),
            "analysis_summary": (
                f"{ANALYSIS_RELATIVE_DIR}/analysis_summary.json"
            ),
            "per_lane_signed_analysis_summary": (
                "signed_oracle_analysis/analysis_summary.json"
            ),
            "raw_artifacts_are_owner_only": True,
        },
        "execution": {
            "single_slurm_job": True,
            "single_slurm_allocation": True,
            "nodes": 1,
            "tasks": 2,
            "gpus": 2,
            "gpu_type": "A100",
            "partition": "a100",
            "cpus": 16,
            "cpus_per_task": 8,
            "memory": "192G",
            "memory_per_lane": "96G",
            "time_limit": "2-12:00:00",
            "signal": "B:USR1@21600",
            "requeue": False,
            "resume_uses_same_source_and_manifest": True,
            "output_root": str(output_root.resolve()),
            "analysis_relative_dir": ANALYSIS_RELATIVE_DIR,
            "resume_environment": _resume_environment(
                design,
                seeds,
                opt_model=opt_model,
                squad=squad,
                python_environment=python_environment,
            ),
        },
    }


def _load_manifest(output_root: Path) -> dict[str, Any]:
    path = output_root / "submission_manifest.json"
    digest_path = output_root / "submission_manifest.sha256"
    if not path.is_file() or not digest_path.is_file():
        raise SystemExit(f"missing immutable manifest under {output_root}")
    expected = digest_path.read_text(encoding="utf-8").strip()
    actual = _sha256_file(path)
    if expected != actual:
        raise SystemExit(
            f"submission manifest hash drift: expected {expected}, found {actual}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("profile") != PROFILE:
        raise SystemExit("unexpected oracle-C/eta manifest profile/schema")
    return payload


def verify_existing(repo: Path, output_root: Path) -> dict[str, Any]:
    payload = _load_manifest(output_root)
    expected = payload["repository"]
    hashes = checkout_hashes(repo)
    failures: list[str] = []
    if _git(repo, "rev-parse", "HEAD") != expected["commit"]:
        failures.append("repository commit changed")
    if git_status(repo) != expected["git_status"]:
        failures.append("repository dirty status changed")
    if _sha256_json(hashes) != expected["checkout_tree_sha256"]:
        failures.append("repository content hash changed")
    for key in ("opt_1_3b", "squad"):
        asset = payload["assets"][key]
        if asset_inventory(Path(asset["path"]))["tree_sha256"] != asset["tree_sha256"]:
            failures.append(f"{key} asset tree hash changed")
    if failures:
        raise SystemExit("; ".join(failures))
    print(
        "oracle-C/eta source/assets verified: "
        f"commit={expected['commit']} files={len(hashes)}"
    )
    return payload


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _dotted_get(payload: Mapping[str, Any], dotted: str) -> Any:
    value: Any = payload
    for token in dotted.split("."):
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            value = value[int(token)]
        elif isinstance(value, Mapping):
            value = value[token]
        else:
            raise KeyError(dotted)
    return value


def _write_resume_environment(output_root: Path, destination: Path) -> None:
    payload = _load_manifest(output_root)
    environment = payload["execution"]["resume_environment"]
    lines = []
    for name, value in sorted(environment.items()):
        if not _ENV_NAME.fullmatch(name):
            raise SystemExit(f"invalid environment name in manifest: {name}")
        lines.append(f"export {name}={shlex.quote(str(value))}")
    descriptor = os.open(
        destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _progress(output_root: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    lane_rows = []
    for lane in payload["lanes"]:
        root = output_root / lane["run_relative_dir"]
        lane_rows.append(
            {
                "policy": lane["policy"],
                "required": lane["required"],
                "complete": (root / "LANE_COMPLETE").is_file(),
                "final_metrics": (root / "final_metrics.json").is_file(),
                "controller_jsonl": (
                    root / "model_output" / "privacy_events.jsonl"
                ).is_file(),
                "signed_analysis": (
                    root
                    / "signed_oracle_analysis"
                    / "analysis_summary.json"
                ).is_file(),
            }
        )
    joint_state_zero = list(
        (
            output_root
            / LANE_RELATIVE_DIRS["raw_loss_surrogate_lag_one_rolling"]
            / "signed_oracle_output"
            / "oracle_checkpoints"
        ).glob("state-step-000000-signed-*")
    )
    return {
        "schema_version": 1,
        "updated_utc": _utc_now(),
        "gate1_complete": any(
            (state / "COMPLETE").is_file() for state in joint_state_zero
        ),
        "lanes": lane_rows,
        "analysis_complete": (
            output_root / ANALYSIS_RELATIVE_DIR / "analysis_summary.json"
        ).is_file(),
        "completion_status_exists": (
            output_root / "completion_status.json"
        ).is_file(),
    }


def finalize(output_root: Path) -> dict[str, Any]:
    payload = _load_manifest(output_root)
    progress = _progress(output_root, payload)
    failures = []
    if not progress["gate1_complete"]:
        failures.append("Gate-1 is incomplete")
    for row in progress["lanes"]:
        if not row["required"]:
            continue
        if not row["complete"]:
            failures.append(f"{row['policy']} lacks LANE_COMPLETE")
        if not row["final_metrics"]:
            failures.append(f"{row['policy']} lacks final_metrics.json")
        if not row["controller_jsonl"]:
            failures.append(f"{row['policy']} lacks privacy_events.jsonl")
        if not row["signed_analysis"]:
            failures.append(
                f"{row['policy']} lacks signed_oracle_analysis/analysis_summary.json"
            )
    if not progress["analysis_complete"]:
        failures.append("analysis_summary.json is absent")
    if failures:
        _write_json_atomic(
            output_root / "finalization_failure_status.json",
            {
                "schema_version": 1,
                "failed_utc": _utc_now(),
                "failures": failures,
                "progress": progress,
            },
        )
        raise SystemExit("; ".join(failures))
    result = {
        "schema_version": 1,
        "completed_utc": _utc_now(),
        "run_id": payload["run_id"],
        "profile": PROFILE,
        "artifact_classification": CLASSIFICATION,
        "success": True,
        "progress": progress,
    }
    _write_json_exclusive(output_root / "completion_status.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--opt-model", type=Path)
    parser.add_argument("--squad", type=Path)
    parser.add_argument("--python-environment", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--write-resume-env", type=Path)
    parser.add_argument("--get")
    parser.add_argument("--record-submission")
    parser.add_argument("--resume-attempt", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    output_root = args.output_root.resolve()
    actions = sum(
        bool(value)
        for value in (
            args.verify_existing,
            args.write_resume_env,
            args.get,
            args.record_submission,
            args.progress,
            args.finalize,
        )
    )
    if actions > 1:
        parser.error("select at most one manifest operation")

    if args.verify_existing:
        verify_existing(repo, output_root)
        return 0
    if args.write_resume_env:
        _write_resume_environment(output_root, args.write_resume_env.resolve())
        return 0

    if actions:
        payload = _load_manifest(output_root)
        if args.get:
            value = _dotted_get(payload, args.get)
            if isinstance(value, (dict, list)):
                print(json.dumps(value, sort_keys=True, allow_nan=False))
            else:
                print(value)
        elif args.record_submission:
            _append_jsonl(
                output_root / "submission_attempts.jsonl",
                {
                    "job_id": args.record_submission.split(";", 1)[0],
                    "resume": bool(args.resume_attempt),
                    "submitted_utc": _utc_now(),
                },
            )
        elif args.progress:
            _write_json_atomic(
                output_root / "progress_status.json",
                _progress(output_root, payload),
            )
        elif args.finalize:
            result = finalize(output_root)
            print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0

    if (
        args.opt_model is None
        or args.squad is None
        or args.python_environment is None
        or args.run_id is None
    ):
        parser.error(
            "--opt-model, --squad, --python-environment, and --run-id are "
            "required when creating a manifest"
        )
    payload = build_payload(
        repo,
        output_root,
        args.opt_model.resolve(),
        args.squad.resolve(),
        args.python_environment.resolve(),
        args.run_id,
    )
    output_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = output_root / "submission_manifest.json"
    digest = output_root / "submission_manifest.sha256"
    _write_json_exclusive(manifest, payload)
    _write_text_exclusive(digest, _sha256_file(manifest) + "\n")
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
