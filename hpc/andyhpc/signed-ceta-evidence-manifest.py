#!/usr/bin/env python3
"""Immutable manifest and progress ledger for the Signed-C/eta evidence job.

The job is an owner-only, non-private experiment.  In particular, its frozen
state oracle surfaces retain exact per-example coefficients.  The manifest
keeps the negative-result gates as first-class artifacts: a scientifically
failed gate is a completed experiment, not a reason to silently launch the
next online controller.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_SITE = Path(__file__).resolve().parent
if str(_SITE) not in sys.path:
    sys.path.insert(0, str(_SITE))

from write_oracle_mse_manifest import (  # noqa: E402
    OFFICIAL_ARTIFACT_COMMIT,
    OFFICIAL_README,
    PAPER_URL,
    _git,
    _sha256_file,
    _sha256_json,
    _write_json_exclusive,
    asset_inventory,
    checkout_hashes,
    git_status,
)


PROFILE = "opt1.3b-squad-k1-signed-ceta-expansion-single-a100-v3"
CLASSIFICATION = "owner_only_non_private_oracle_evidence"
STAGE_ORDER = (
    "offline_replay",
    "frozen_oracle_gold",
    "corrected_raw_live",
    "online_signed",
)
STAGE_DIRS = {
    "offline_replay": "stages/00-offline-replay",
    "frozen_oracle_gold": "stages/01-frozen-oracle-gold",
    "corrected_raw_live": "stages/02-corrected-raw-live",
    "online_signed": "stages/03-online-signed",
}
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
_STAGE_STATUS = {"passed", "failed", "blocked", "completed", "interrupted"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        qualifier = "finite positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "1" if default else "0").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be boolean")


def _env_token(name: str, default: str) -> str:
    value = os.environ.get(name, default).strip()
    if not value or not re.fullmatch(r"[A-Za-z0-9_.+-]+", value):
        raise ValueError(f"{name} contains unsupported characters")
    return value


def resolved_execution(output_root: Path) -> dict[str, Any]:
    """Resolve the immutable Slurm worker-pool contract for this run."""

    concurrency = _env_int(
        "SIGNED_CETA_EVIDENCE_GPU_COUNT", 1, minimum=1
    )
    if concurrency not in {1, 2, 4}:
        raise ValueError("SIGNED_CETA_EVIDENCE_GPU_COUNT must be 1, 2, or 4")
    cpus_per_task = _env_int(
        "SIGNED_CETA_EVIDENCE_CPUS_PER_TASK", 6, minimum=1
    )
    memory_per_task_mib = _env_int(
        "SIGNED_CETA_EVIDENCE_MEMORY_PER_TASK_MIB", 64000, minimum=1
    )
    signal_seconds = _env_int(
        "SIGNED_CETA_EVIDENCE_SIGNAL_SECONDS", 7200, minimum=60
    )
    time_limit = os.environ.get(
        "SIGNED_CETA_EVIDENCE_TIME_LIMIT", "1-12:00:00"
    ).strip()
    if not re.fullmatch(r"\d+-\d{2}:\d{2}:\d{2}", time_limit):
        raise ValueError("SIGNED_CETA_EVIDENCE_TIME_LIMIT must be D-HH:MM:SS")
    partition = _env_token("SIGNED_CETA_EVIDENCE_PARTITION", "a100")
    gres_type = _env_token("SIGNED_CETA_EVIDENCE_GRES_TYPE", "a100")
    gpu_type = _env_token("SIGNED_CETA_EVIDENCE_GPU_TYPE", "A100")
    account = _env_token("DPAGGZO_ACCOUNT", "ecs")
    qos = _env_token("DPAGGZO_QOS", "ecsgpu")
    return {
        "single_slurm_job": True,
        "single_slurm_allocation": True,
        "nested_jobs_forbidden": True,
        "partition": partition,
        "account": account,
        "qos": qos,
        "nodes": 1,
        "tasks": concurrency,
        "gpus": concurrency,
        "gpu_type": gpu_type,
        "gres_type": gres_type,
        "lane_concurrency": concurrency,
        "waves_per_four_lane_stage": math.ceil(4 / concurrency),
        "cpus_per_task": cpus_per_task,
        "cpus": concurrency * cpus_per_task,
        "memory_per_task_mib": memory_per_task_mib,
        "memory": f"{concurrency * memory_per_task_mib}M",
        "time_limit": time_limit,
        "signal_seconds": signal_seconds,
        "signal": f"B:USR1@{signal_seconds}",
        "job_exclusive": False,
        "requeue": False,
        "resume_uses_same_source_and_manifest": True,
        "output_root": str(output_root.resolve()),
    }


def _csv_floats(
    name: str, default: str, *, allow_zero: bool = False
) -> list[float]:
    raw = os.environ.get(name, default)
    try:
        values = [float(token.strip()) for token in raw.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated numbers") from exc
    if not values or values != sorted(set(values)):
        raise ValueError(f"{name} must be nonempty, unique, and increasing")
    if any(
        not math.isfinite(value)
        or value < 0
        or (not allow_zero and value == 0)
        for value in values
    ):
        raise ValueError(f"{name} contains an invalid value")
    return values


def _csv_steps(name: str, default: str, steps: int) -> list[int]:
    raw = os.environ.get(name, default)
    try:
        values = [int(token.strip()) for token in raw.split(",") if token.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated integers") from exc
    if not values or values != sorted(set(values)):
        raise ValueError(f"{name} must be nonempty, unique, and increasing")
    if values[0] != 0 or any(value < 0 or value >= steps for value in values):
        raise ValueError(f"{name} must start at zero and remain below {steps}")
    return values


def _initial_pairs() -> list[dict[str, float]]:
    raw = os.environ.get(
        "SIGNED_CETA_EVIDENCE_INITIAL_PAIRS",
        "10:2e-6,10:8e-6,40:2e-6,40:8e-6",
    )
    result = []
    seen: set[tuple[float, float]] = set()
    for token in raw.split(","):
        fields = token.strip().split(":")
        if len(fields) != 2:
            raise ValueError(
                "SIGNED_CETA_EVIDENCE_INITIAL_PAIRS entries must be C:eta"
            )
        try:
            clip, eta = (float(field) for field in fields)
        except ValueError as exc:
            raise ValueError("initial C/eta pairs must be numeric") from exc
        pair = (clip, eta)
        if (
            not all(math.isfinite(value) and value > 0 for value in pair)
            or pair in seen
        ):
            raise ValueError("initial C/eta pairs must be unique and positive")
        seen.add(pair)
        result.append({"C": clip, "eta": eta})
    if len(result) != 4:
        raise ValueError(
            "SIGNED_CETA_EVIDENCE_INITIAL_PAIRS must define exactly four pairs"
        )
    clips = sorted({row["C"] for row in result})
    etas = sorted({row["eta"] for row in result})
    expected = {(clip, eta) for clip in clips for eta in etas}
    if len(clips) != 2 or len(etas) != 2 or seen != expected:
        raise ValueError(
            "SIGNED_CETA_EVIDENCE_INITIAL_PAIRS must form a complete 2x2 factorial"
        )
    return result


def resolved_design() -> dict[str, Any]:
    """Resolve all scientific defaults before source snapshotting."""

    gold_steps = _env_int("SIGNED_CETA_EVIDENCE_GOLD_STEPS", 12, minimum=2)
    live_steps = _env_int("SIGNED_CETA_EVIDENCE_LIVE_STEPS", 40, minimum=2)
    gold_state_steps = _csv_steps(
        "SIGNED_CETA_EVIDENCE_GOLD_STATE_STEPS", "0,5,11", gold_steps
    )
    # _csv_floats rejects negatives, whereas log offsets need them. Resolve
    # these explicitly while retaining strict ordering checks.
    raw_offsets = os.environ.get(
        "SIGNED_CETA_EVIDENCE_LOG_C_OFFSETS",
        "-1,-0.5,-0.25,0,0.25,0.5,1",
    )
    log_c_offsets = [float(token.strip()) for token in raw_offsets.split(",")]
    if (
        log_c_offsets != sorted(set(log_c_offsets))
        or 0.0 not in log_c_offsets
        or any(not math.isfinite(value) for value in log_c_offsets)
    ):
        raise ValueError(
            "SIGNED_CETA_EVIDENCE_LOG_C_OFFSETS must be finite, unique, "
            "increasing, and contain zero"
        )
    c_multipliers = [math.exp(value) for value in log_c_offsets]
    surface_c = _csv_floats(
        "SIGNED_CETA_EVIDENCE_SURFACE_C_MULTIPLIERS",
        (
            "0.0625,0.125,0.25,0.5,0.8,1,1.25,1.5625,1.6,"
            "1.953125,2,2.5,3.2,4,5,8,16,32"
        ),
    )
    surface_eta = _csv_floats(
        "SIGNED_CETA_EVIDENCE_SURFACE_ETA_MULTIPLIERS",
        "0,0.125,0.25,0.5,1,2,4,8,16,32,64",
        allow_zero=True,
    )
    if 1.0 not in surface_c or 1.0 not in surface_eta:
        raise ValueError("surface grids must contain their 1.0 anchors")
    live_initial_c = _env_float(
        "SIGNED_CETA_EVIDENCE_LIVE_INITIAL_C", 10.0, positive=True
    )
    live_initial_eta = _env_float(
        "SIGNED_CETA_EVIDENCE_LIVE_INITIAL_ETA", 2e-6, positive=True
    )
    design = {
        "objective": (
            "test whether Signed-release statistics retain enough information "
            "for a future loss-coupled C/eta controller"
        ),
        "num_directions": 1,
        "signed_slaclip_num_bins": _env_int(
            "SIGNED_CETA_EVIDENCE_NUM_BINS", 40, minimum=1
        ),
        "accounting_horizon_steps": _env_int(
            "SIGNED_CETA_EVIDENCE_ACCOUNTING_HORIZON", 1000, minimum=1
        ),
        "initial_pairs": _initial_pairs(),
        "gold_steps": gold_steps,
        "gold_state_steps": gold_state_steps,
        "live_steps": live_steps,
        "gold_loss_noise_repeats": _env_int(
            "SIGNED_CETA_EVIDENCE_GOLD_LOSS_REPEATS", 12, minimum=1
        ),
        "gold_confirmatory_noise_repeats": _env_int(
            "SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_REPEATS", 24, minimum=1
        ),
        "gold_probe_batches": _env_int(
            "SIGNED_CETA_EVIDENCE_GOLD_PROBE_BATCHES", 2, minimum=1
        ),
        "gold_confirmatory_probe_batches": _env_int(
            "SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_BATCHES", 4, minimum=1
        ),
        "gold_signed_release_repeats": _env_int(
            "SIGNED_CETA_EVIDENCE_GOLD_RELEASE_REPEATS", 512, minimum=1
        ),
        "live_loss_noise_repeats": _env_int(
            "SIGNED_CETA_EVIDENCE_LIVE_LOSS_REPEATS", 4, minimum=1
        ),
        "live_confirmatory_noise_repeats": _env_int(
            "SIGNED_CETA_EVIDENCE_LIVE_CONFIRM_REPEATS", 8, minimum=1
        ),
        "live_probe_batches": _env_int(
            "SIGNED_CETA_EVIDENCE_LIVE_PROBE_BATCHES", 1, minimum=1
        ),
        "live_confirmatory_probe_batches": _env_int(
            "SIGNED_CETA_EVIDENCE_LIVE_CONFIRM_BATCHES", 2, minimum=1
        ),
        "live_signed_release_repeats": _env_int(
            "SIGNED_CETA_EVIDENCE_LIVE_RELEASE_REPEATS", 128, minimum=1
        ),
        "eval_steps": _env_int(
            "SIGNED_CETA_EVIDENCE_EVAL_STEPS", 10, minimum=1
        ),
        "save_steps": _env_int(
            "SIGNED_CETA_EVIDENCE_SAVE_STEPS", 10, minimum=1
        ),
        "save_total_limit": _env_int(
            "SIGNED_CETA_EVIDENCE_SAVE_TOTAL_LIMIT", 16, minimum=1
        ),
        "live_initial_C": live_initial_c,
        "live_initial_eta": live_initial_eta,
        "log_C_candidate_offsets": log_c_offsets,
        "C_candidate_multipliers": c_multipliers,
        "surface_C_multipliers": surface_c,
        "surface_eta_multipliers": surface_eta,
        "surface_auto_expand_if_boundary": False,
        "surface_right_censoring_is_flagged": True,
        "surface_boundary_policy": (
            "the preregistered 0.0625x--32x grid is deliberately broad; a "
            "boundary optimum fails Gate A rather than changing the grid after "
            "seeing private diagnostics"
        ),
        "expansion_analysis": {
            "script": "scripts/analyze_signed_ceta_expansion.py",
            "observation_window_multipliers": _csv_floats(
                "SIGNED_CETA_EVIDENCE_EXPANSION_WINDOW_MULTIPLIERS",
                "1,1.25,1.5625,2,4",
            ),
            "noise_fractions": _csv_floats(
                "SIGNED_CETA_EVIDENCE_EXPANSION_NOISE_FRACTIONS",
                "0,0.25,0.5,1",
                allow_zero=True,
            ),
            "action_factor": _env_float(
                "SIGNED_CETA_EVIDENCE_EXPANSION_ACTION_FACTOR",
                1.25,
                positive=True,
            ),
            "release_repeats": _env_int(
                "SIGNED_CETA_EVIDENCE_EXPANSION_RELEASE_REPEATS",
                512,
                minimum=1,
            ),
            "actual_noise_fraction_is_primary": True,
            "single_release_decision_is_primary": True,
        },
        "live_log_ema_rate": _env_float(
            "SIGNED_CETA_EVIDENCE_LIVE_EMA_RATE", 0.1, positive=True
        ),
        "live_max_C_relative_change": _env_float(
            "SIGNED_CETA_EVIDENCE_LIVE_MAX_C_CHANGE", 0.1, positive=True
        ),
        "live_max_eta_relative_change": _env_float(
            "SIGNED_CETA_EVIDENCE_LIVE_MAX_ETA_CHANGE", 0.25, positive=True
        ),
        "live_tie_tolerance": _env_float(
            "SIGNED_CETA_EVIDENCE_LIVE_TIE_TOLERANCE", 1e-3
        ),
        "live_min_relative_improvement": _env_float(
            "SIGNED_CETA_EVIDENCE_LIVE_MIN_RELATIVE_IMPROVEMENT", 0.01
        ),
        "live_flat_objective_tolerance": _env_float(
            "SIGNED_CETA_EVIDENCE_LIVE_FLAT_TOLERANCE", 0.01
        ),
        "live_warmup_steps": _env_int(
            "SIGNED_CETA_EVIDENCE_LIVE_WARMUP_STEPS", 5, minimum=0
        ),
        "live_update_frequency": _env_int(
            "SIGNED_CETA_EVIDENCE_LIVE_UPDATE_FREQUENCY", 5, minimum=1
        ),
        "gate": {
            "minimum_report_count": _env_int(
                "SIGNED_CETA_EVIDENCE_GATE_MIN_REPORTS", 8, minimum=1
            ),
            "minimum_raw_loss_spearman": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_RAW_SPEARMAN", 0.3
            ),
            "minimum_empirical_headroom": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_MIN_HEADROOM", 5e-4
            ),
            "maximum_raw_regret_fraction_of_headroom": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_MAX_RAW_REGRET_FRACTION", 0.5
            ),
            "maximum_eta_anchor_invalid_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_MAX_ETA_INVALID", 0.5
            ),
            "maximum_eta_anchor_multiplicative_error": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_MAX_ETA_ERROR", 2.0
            ),
            "maximum_eta_anchor_sign_invalid_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_MAX_ETA_SIGN_INVALID", 0.2
            ),
            "minimum_state_metric_fraction": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_STATE_COVERAGE", 0.75
            ),
            "minimum_noisy_metric_fraction": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_NOISY_COVERAGE", 0.8
            ),
            "maximum_noiseless_rho_relative_error": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_NOISELESS_RHO_ERROR", 0.1
            ),
            "minimum_noiseless_top1_overlap": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_NOISELESS_TOP1", 0.5
            ),
            "minimum_noisy_rho_spearman": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_NOISY_SPEARMAN", 0.3
            ),
            "minimum_noisy_top1_overlap": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_NOISY_TOP1", 0.4
            ),
            "minimum_action_condition_rows": _env_int(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_STATES", 8, minimum=1
            ),
            "minimum_action_valid_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_VALID_RATE", 0.9
            ),
            "minimum_action_states_per_class": _env_int(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_CLASS_STATES", 3, minimum=1
            ),
            "minimum_action_balanced_accuracy": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_BALANCED_ACCURACY", 0.6
            ),
            "minimum_action_accuracy": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_ACCURACY", 0.55
            ),
            "minimum_action_accuracy_margin_over_majority": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_MAJORITY_MARGIN", 0.1
            ),
            "minimum_action_loss_headroom": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_HEADROOM", 5e-4
            ),
            "maximum_action_regret_fraction": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_REGRET_FRACTION", 0.5
            ),
            "maximum_action_vs_hold_delta": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_VS_HOLD_DELTA", 0.0
            ),
            "minimum_action_nonworse_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_NONWORSE_RATE", 0.6
            ),
            "minimum_action_improve_when_move_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_ACTION_MOVE_WIN_RATE", 0.55
            ),
            "maximum_loss_right_censoring_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_MAX_CENSORING", 0.25
            ),
            "maximum_live_auc_difference": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_MAX_AUC_DIFF", 0.0
            ),
            "maximum_live_final_loss_difference": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_MAX_FINAL_LOSS_DIFF", 0.0
            ),
            "minimum_live_lower_loss_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_WIN_RATE", 0.5
            ),
            "maximum_live_boundary_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_MAX_BOUNDARY", 0.25
            ),
            "maximum_live_flat_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_MAX_FLAT", 0.75
            ),
            "minimum_live_signed_noiseless_valid_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISELESS_VALID", 0.75
            ),
            "minimum_live_signed_noiseless_eta_zero_pattern_agreement_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISELESS_ETA_ZERO_PATTERN",
                0.75,
            ),
            "minimum_live_signed_noiseless_joint_distance_defined_rate": (
                _env_float(
                    "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISELESS_JOINT_COVERAGE",
                    0.75,
                )
            ),
            "maximum_live_signed_noiseless_median_joint_log_distance": (
                _env_float(
                    "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISELESS_JOINT_LOG",
                    0.05,
                )
            ),
            "minimum_live_signed_noisy_valid_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISY_VALID", 0.6
            ),
            "minimum_live_signed_noisy_c_agreement_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISY_C_AGREEMENT", 0.6
            ),
            "minimum_live_signed_noisy_eta_zero_pattern_agreement_rate": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISY_ETA_ZERO_PATTERN", 0.6
            ),
            "minimum_live_signed_noisy_joint_distance_defined_rate": (
                _env_float(
                    "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISY_JOINT_COVERAGE",
                    0.6,
                )
            ),
            "maximum_live_signed_noisy_median_joint_log_distance": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISY_MEDIAN_JOINT_LOG",
                math.log(1.25),
            ),
            "maximum_live_signed_noisy_mean_joint_log_distance": _env_float(
                "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISY_MEAN_JOINT_LOG",
                math.log(1.5),
            ),
        },
        "offline_replay_required": True,
        "corrected_raw_live_requires_gold_gate": True,
        "online_signed_implemented": False,
        "online_signed_block_reason": (
            "preregistered plan forbids release-only online control until the "
            "offline, empirical-loss, raw-theory, noiseless-Signed, and noisy-"
            "shadow gates pass; a release-only loss-coupled controller is not "
            "implemented in this source snapshot"
        ),
        "privacy_claim_allowed": False,
    }
    if gold_steps > design["accounting_horizon_steps"]:
        raise ValueError("gold steps exceed accounting horizon")
    if live_steps > design["accounting_horizon_steps"]:
        raise ValueError("live steps exceed accounting horizon")
    if design["save_steps"] % design["eval_steps"] != 0:
        raise ValueError("save_steps must be a multiple of eval_steps")
    expansion = design["expansion_analysis"]
    if 1.0 not in expansion["observation_window_multipliers"]:
        raise ValueError("expansion windows must contain the 1.0 anchor")
    if (
        expansion["noise_fractions"][0] != 0.0
        or expansion["noise_fractions"][-1] != 1.0
    ):
        raise ValueError("expansion noise fractions must span zero through one")
    if expansion["action_factor"] <= 1.0:
        raise ValueError("expansion action factor must exceed one")
    required_local_loss_points = {
        candidate
        for window in expansion["observation_window_multipliers"]
        for candidate in (
            window / expansion["action_factor"],
            window,
            window * expansion["action_factor"],
        )
    }
    missing_local_loss_points = sorted(required_local_loss_points - set(surface_c))
    if missing_local_loss_points:
        raise ValueError(
            "surface C grid must contain every expansion decrease/hold/expand "
            f"point; missing {missing_local_loss_points}"
        )
    for key in (
        "live_log_ema_rate",
        "live_max_C_relative_change",
        "live_max_eta_relative_change",
    ):
        if design[key] > 1:
            raise ValueError(f"{key} must not exceed one")
    for key in (
        "live_tie_tolerance",
        "live_min_relative_improvement",
        "live_flat_objective_tolerance",
    ):
        if design[key] < 0:
            raise ValueError(f"{key} must be non-negative")
    probability_keys = {
        "minimum_raw_loss_spearman",
        "maximum_raw_regret_fraction_of_headroom",
        "maximum_eta_anchor_invalid_rate",
        "maximum_eta_anchor_sign_invalid_rate",
        "minimum_state_metric_fraction",
        "minimum_noisy_metric_fraction",
        "minimum_noiseless_top1_overlap",
        "minimum_noisy_rho_spearman",
        "minimum_noisy_top1_overlap",
        "minimum_action_valid_rate",
        "minimum_action_balanced_accuracy",
        "minimum_action_accuracy",
        "minimum_action_accuracy_margin_over_majority",
        "maximum_action_regret_fraction",
        "minimum_action_nonworse_rate",
        "minimum_action_improve_when_move_rate",
        "maximum_loss_right_censoring_rate",
        "minimum_live_lower_loss_rate",
        "maximum_live_boundary_rate",
        "maximum_live_flat_rate",
        "minimum_live_signed_noiseless_valid_rate",
        "minimum_live_signed_noiseless_eta_zero_pattern_agreement_rate",
        "minimum_live_signed_noiseless_joint_distance_defined_rate",
        "minimum_live_signed_noisy_valid_rate",
        "minimum_live_signed_noisy_c_agreement_rate",
        "minimum_live_signed_noisy_eta_zero_pattern_agreement_rate",
        "minimum_live_signed_noisy_joint_distance_defined_rate",
    }
    nonnegative_keys = {
        "minimum_empirical_headroom",
        "maximum_eta_anchor_multiplicative_error",
        "maximum_noiseless_rho_relative_error",
        "minimum_action_loss_headroom",
        "maximum_live_signed_noiseless_median_joint_log_distance",
        "maximum_live_signed_noisy_median_joint_log_distance",
        "maximum_live_signed_noisy_mean_joint_log_distance",
    }
    for key, value in design["gate"].items():
        if key == "minimum_report_count":
            continue
        if key in probability_keys and not 0 <= value <= 1:
            raise ValueError(f"gate threshold {key} must be in [0,1]")
        if key in nonnegative_keys and value < 0:
            raise ValueError(f"gate threshold {key} must be non-negative")
        if key not in probability_keys and not math.isfinite(value):
            raise ValueError(f"gate threshold {key} must be finite")
    return design


def _seed_row() -> dict[str, int]:
    return {
        "train_seed": _env_int("SIGNED_CETA_EVIDENCE_TRAIN_SEED", 0),
        "direction_seed": _env_int("SIGNED_CETA_EVIDENCE_DIRECTION_SEED", 100),
        "sampler_seed": _env_int("SIGNED_CETA_EVIDENCE_SAMPLER_SEED", 314159),
        "dp_noise_seed": _env_int("SIGNED_CETA_EVIDENCE_DP_NOISE_SEED", 271828),
        "oracle_seed": _env_int(
            "SIGNED_CETA_EVIDENCE_ORACLE_SEED", 20260802
        ),
    }


def _csv(values: Sequence[Any]) -> str:
    return ",".join(
        format(value, ".17g") if isinstance(value, float) else str(value)
        for value in values
    )


def _resume_environment(
    design: Mapping[str, Any],
    seeds: Mapping[str, int],
    execution: Mapping[str, Any],
    *,
    opt_model: Path,
    squad: Path,
    python_environment: Path,
    replay_root: Path,
) -> dict[str, str]:
    return {
        "SIGNED_CETA_EVIDENCE_GOLD_STEPS": str(design["gold_steps"]),
        "SIGNED_CETA_EVIDENCE_GOLD_STATE_STEPS": _csv(
            design["gold_state_steps"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_STEPS": str(design["live_steps"]),
        "SIGNED_CETA_EVIDENCE_GOLD_LOSS_REPEATS": str(
            design["gold_loss_noise_repeats"]
        ),
        "SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_REPEATS": str(
            design["gold_confirmatory_noise_repeats"]
        ),
        "SIGNED_CETA_EVIDENCE_GOLD_PROBE_BATCHES": str(
            design["gold_probe_batches"]
        ),
        "SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_BATCHES": str(
            design["gold_confirmatory_probe_batches"]
        ),
        "SIGNED_CETA_EVIDENCE_GOLD_RELEASE_REPEATS": str(
            design["gold_signed_release_repeats"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_LOSS_REPEATS": str(
            design["live_loss_noise_repeats"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_CONFIRM_REPEATS": str(
            design["live_confirmatory_noise_repeats"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_PROBE_BATCHES": str(
            design["live_probe_batches"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_CONFIRM_BATCHES": str(
            design["live_confirmatory_probe_batches"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_RELEASE_REPEATS": str(
            design["live_signed_release_repeats"]
        ),
        "SIGNED_CETA_EVIDENCE_EVAL_STEPS": str(design["eval_steps"]),
        "SIGNED_CETA_EVIDENCE_SAVE_STEPS": str(design["save_steps"]),
        "SIGNED_CETA_EVIDENCE_SAVE_TOTAL_LIMIT": str(
            design["save_total_limit"]
        ),
        "SIGNED_CETA_EVIDENCE_INITIAL_PAIRS": ",".join(
            f"{format(row['C'], '.17g')}:{format(row['eta'], '.17g')}"
            for row in design["initial_pairs"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_INITIAL_C": format(
            design["live_initial_C"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_INITIAL_ETA": format(
            design["live_initial_eta"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_LOG_C_OFFSETS": _csv(
            design["log_C_candidate_offsets"]
        ),
        "SIGNED_CETA_EVIDENCE_SURFACE_C_MULTIPLIERS": _csv(
            design["surface_C_multipliers"]
        ),
        "SIGNED_CETA_EVIDENCE_SURFACE_ETA_MULTIPLIERS": _csv(
            design["surface_eta_multipliers"]
        ),
        "SIGNED_CETA_EVIDENCE_EXPANSION_WINDOW_MULTIPLIERS": _csv(
            design["expansion_analysis"]["observation_window_multipliers"]
        ),
        "SIGNED_CETA_EVIDENCE_EXPANSION_NOISE_FRACTIONS": _csv(
            design["expansion_analysis"]["noise_fractions"]
        ),
        "SIGNED_CETA_EVIDENCE_EXPANSION_ACTION_FACTOR": format(
            design["expansion_analysis"]["action_factor"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_EXPANSION_RELEASE_REPEATS": str(
            design["expansion_analysis"]["release_repeats"]
        ),
        "SIGNED_CETA_EVIDENCE_NUM_BINS": str(
            design["signed_slaclip_num_bins"]
        ),
        "SIGNED_CETA_EVIDENCE_ACCOUNTING_HORIZON": str(
            design["accounting_horizon_steps"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_EMA_RATE": format(
            design["live_log_ema_rate"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_MAX_C_CHANGE": format(
            design["live_max_C_relative_change"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_MAX_ETA_CHANGE": format(
            design["live_max_eta_relative_change"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_TIE_TOLERANCE": format(
            design["live_tie_tolerance"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_MIN_RELATIVE_IMPROVEMENT": format(
            design["live_min_relative_improvement"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_FLAT_TOLERANCE": format(
            design["live_flat_objective_tolerance"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_WARMUP_STEPS": str(
            design["live_warmup_steps"]
        ),
        "SIGNED_CETA_EVIDENCE_LIVE_UPDATE_FREQUENCY": str(
            design["live_update_frequency"]
        ),
        "SIGNED_CETA_EVIDENCE_CANDIDATE_MULTIPLIERS": _csv(
            design["C_candidate_multipliers"]
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_STATES": str(
            design["gate"]["minimum_action_condition_rows"]
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_VALID_RATE": format(
            design["gate"]["minimum_action_valid_rate"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_CLASS_STATES": str(
            design["gate"]["minimum_action_states_per_class"]
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_BALANCED_ACCURACY": format(
            design["gate"]["minimum_action_balanced_accuracy"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_ACCURACY": format(
            design["gate"]["minimum_action_accuracy"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_MAJORITY_MARGIN": format(
            design["gate"]["minimum_action_accuracy_margin_over_majority"],
            ".17g",
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_HEADROOM": format(
            design["gate"]["minimum_action_loss_headroom"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_REGRET_FRACTION": format(
            design["gate"]["maximum_action_regret_fraction"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_VS_HOLD_DELTA": format(
            design["gate"]["maximum_action_vs_hold_delta"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_NONWORSE_RATE": format(
            design["gate"]["minimum_action_nonworse_rate"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_ACTION_MOVE_WIN_RATE": format(
            design["gate"]["minimum_action_improve_when_move_rate"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_LIVE_MAX_FINAL_LOSS_DIFF": format(
            design["gate"]["maximum_live_final_loss_difference"], ".17g"
        ),
        "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISELESS_ETA_ZERO_PATTERN": format(
            design["gate"][
                "minimum_live_signed_noiseless_eta_zero_pattern_agreement_rate"
            ],
            ".17g",
        ),
        "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISELESS_JOINT_COVERAGE": format(
            design["gate"][
                "minimum_live_signed_noiseless_joint_distance_defined_rate"
            ],
            ".17g",
        ),
        "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISY_ETA_ZERO_PATTERN": format(
            design["gate"][
                "minimum_live_signed_noisy_eta_zero_pattern_agreement_rate"
            ],
            ".17g",
        ),
        "SIGNED_CETA_EVIDENCE_GATE_LIVE_NOISY_JOINT_COVERAGE": format(
            design["gate"][
                "minimum_live_signed_noisy_joint_distance_defined_rate"
            ],
            ".17g",
        ),
        "SIGNED_CETA_EVIDENCE_REPLAY_ROOT": str(replay_root.resolve()),
        "SIGNED_CETA_EVIDENCE_TRAIN_SEED": str(seeds["train_seed"]),
        "SIGNED_CETA_EVIDENCE_DIRECTION_SEED": str(seeds["direction_seed"]),
        "SIGNED_CETA_EVIDENCE_SAMPLER_SEED": str(seeds["sampler_seed"]),
        "SIGNED_CETA_EVIDENCE_DP_NOISE_SEED": str(seeds["dp_noise_seed"]),
        "SIGNED_CETA_EVIDENCE_ORACLE_SEED": str(seeds["oracle_seed"]),
        "SIGNED_CETA_EVIDENCE_PARTITION": str(execution["partition"]),
        "SIGNED_CETA_EVIDENCE_GRES_TYPE": str(execution["gres_type"]),
        "SIGNED_CETA_EVIDENCE_GPU_TYPE": str(execution["gpu_type"]),
        "SIGNED_CETA_EVIDENCE_GPU_COUNT": str(execution["gpus"]),
        "SIGNED_CETA_EVIDENCE_CPUS_PER_TASK": str(
            execution["cpus_per_task"]
        ),
        "SIGNED_CETA_EVIDENCE_MEMORY_PER_TASK_MIB": str(
            execution["memory_per_task_mib"]
        ),
        "SIGNED_CETA_EVIDENCE_TIME_LIMIT": str(execution["time_limit"]),
        "SIGNED_CETA_EVIDENCE_SIGNAL_SECONDS": str(
            execution["signal_seconds"]
        ),
        "DPAGGZO_ACCOUNT": str(execution["account"]),
        "DPAGGZO_QOS": str(execution["qos"]),
        "DPAGGZO_OPT_MODEL_ROOT": str(opt_model.resolve()),
        "DPAGGZO_SQUAD_DATASET": str(squad.resolve()),
        "DPAGGZO_ENV": str(python_environment.resolve()),
        "PYTHON_BIN": str(python_environment.resolve() / "bin" / "python"),
    }


def _lanes(design: Mapping[str, Any], seeds: Mapping[str, int]) -> list[dict[str, Any]]:
    lanes: list[dict[str, Any]] = []
    for index, pair in enumerate(design["initial_pairs"]):
        lanes.append(
            {
                "stage": "frozen_oracle_gold",
                "lane": index,
                "name": f"gold-c{pair['C']:g}-eta{pair['eta']:.0e}",
                "mode": "fixed",
                "initial_C": pair["C"],
                "initial_eta": pair["eta"],
                "steps": design["gold_steps"],
                "state_steps": design["gold_state_steps"],
                "seeds": dict(seeds),
                "run_relative_dir": (
                    f"{STAGE_DIRS['frozen_oracle_gold']}/lanes/"
                    f"gold-{index}-c{pair['C']:g}-eta{pair['eta']:.0e}"
                ),
            }
        )
    modes = ("fixed", "c_only", "eta_only", "joint")
    for index, mode in enumerate(modes):
        lanes.append(
            {
                "stage": "corrected_raw_live",
                "lane": index,
                "name": f"raw-live-{mode}",
                "mode": mode,
                "initial_C": design["live_initial_C"],
                "initial_eta": design["live_initial_eta"],
                "steps": design["live_steps"],
                "state_steps": [0, design["live_steps"] // 2, design["live_steps"] - 1],
                "seeds": dict(seeds),
                "run_relative_dir": (
                    f"{STAGE_DIRS['corrected_raw_live']}/lanes/{mode}"
                ),
            }
        )
    return lanes


def _replay_input_hashes(replay_root: Path) -> dict[str, str]:
    paths = sorted(
        {
            *replay_root.rglob("privacy_events.jsonl"),
            *replay_root.rglob("dp_privacy_events.jsonl"),
            replay_root / "analysis" / "analysis_summary.json",
        }
    )
    result = {
        str(path.relative_to(replay_root)): _sha256_file(path)
        for path in paths
        if path.is_file()
    }
    if not any(name.endswith("privacy_events.jsonl") for name in result):
        raise ValueError(f"offline replay contains no privacy-event ledger: {replay_root}")
    return result


def python_environment_inventory(root: Path) -> dict[str, Any]:
    """Fingerprint the pinned interpreter and resolved package set.

    Only hashes and counts are retained, so an authenticated package URL can
    never be copied from ``pip freeze`` into the experiment manifest.
    """

    root = root.resolve()
    executable = root / "bin" / "python"
    if not executable.is_file():
        raise ValueError(f"Python environment lacks bin/python: {root}")
    try:
        completed = subprocess.run(
            [str(executable), "-m", "pip", "freeze", "--all"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"cannot fingerprint Python environment {root}") from exc
    packages = sorted(
        line.strip() for line in completed.stdout.splitlines() if line.strip()
    )
    history = root / "conda-meta" / "history"
    return {
        "path": str(root),
        "executable": str(executable.resolve()),
        "executable_sha256": _sha256_file(executable.resolve()),
        "package_count": len(packages),
        "pip_freeze_sha256": _sha256_json(packages),
        "conda_history_sha256": (
            _sha256_file(history) if history.is_file() else None
        ),
    }


def build_payload(
    repo: Path,
    output_root: Path,
    opt_model: Path,
    squad: Path,
    python_environment: Path,
    replay_root: Path,
    run_id: str,
) -> dict[str, Any]:
    if not _SAFE_ID.fullmatch(run_id):
        raise ValueError("run_id contains unsupported characters")
    if not replay_root.is_dir():
        raise ValueError(f"offline replay root is absent: {replay_root}")
    replay_summary = replay_root / "analysis" / "analysis_summary.json"
    if not replay_summary.is_file():
        raise ValueError(f"offline replay summary is absent: {replay_summary}")
    design = resolved_design()
    seeds = _seed_row()
    execution = resolved_execution(output_root)
    hashes = checkout_hashes(repo)
    replay_hashes = _replay_input_hashes(replay_root)
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "run_id": run_id,
        "created_utc": _utc_now(),
        "artifact_classification": CLASSIFICATION,
        "warning": (
            "OWNER-ONLY NON-PRIVATE experiment: raw per-example scales and "
            "frozen counterfactual loss surfaces invalidate a DP claim."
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
                "OPT-1.3B/SQuAD, n=1 is scalar DP-ZO. The four initial pairs "
                "are preregistered diagnostics, not claimed paper n=1 optima."
            ),
            "offline_replay": {
                "path": str(replay_root.resolve()),
                "analysis_summary": str(replay_summary.resolve()),
                "analysis_summary_sha256": _sha256_file(replay_summary),
                "input_file_sha256": replay_hashes,
                "input_tree_sha256": _sha256_json(replay_hashes),
            },
        },
        "assets": {
            "opt_1_3b": asset_inventory(opt_model),
            "squad": asset_inventory(squad),
            "python_environment": python_environment_inventory(
                python_environment
            ),
        },
        "design": design,
        "seeds": seeds,
        "lanes": _lanes(design, seeds),
        "stages": [
            {
                "name": stage,
                "order": index,
                "relative_dir": STAGE_DIRS[stage],
                "required_for_online": stage != "online_signed",
            }
            for index, stage in enumerate(STAGE_ORDER)
        ],
        "execution": {
            **execution,
            "resume_environment": _resume_environment(
                design,
                seeds,
                execution,
                opt_model=opt_model,
                squad=squad,
                python_environment=python_environment,
                replay_root=replay_root,
            ),
        },
    }


def _load(output_root: Path) -> dict[str, Any]:
    path = output_root / "submission_manifest.json"
    digest = output_root / "submission_manifest.sha256"
    if not path.is_file() or not digest.is_file():
        raise SystemExit(f"missing manifest under {output_root}")
    if _sha256_file(path) != digest.read_text(encoding="utf-8").strip():
        raise SystemExit("submission manifest hash drift")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("profile") != PROFILE:
        raise SystemExit("unexpected Signed-C/eta manifest profile/schema")
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _dotted_get(payload: Any, dotted: str) -> Any:
    value = payload
    for token in dotted.split("."):
        if isinstance(value, Mapping):
            value = value[token]
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            value = value[int(token)]
        else:
            raise KeyError(dotted)
    return value


def verify_existing(repo: Path, output_root: Path) -> dict[str, Any]:
    payload = _load(output_root)
    expected = payload["repository"]
    hashes = checkout_hashes(repo)
    failures = []
    if _git(repo, "rev-parse", "HEAD") != expected["commit"]:
        failures.append("repository commit changed")
    if git_status(repo) != expected["git_status"]:
        failures.append("repository dirty status changed")
    if _sha256_json(hashes) != expected["checkout_tree_sha256"]:
        failures.append("repository source content changed")
    replay = payload["provenance"]["offline_replay"]
    replay_root = Path(replay["path"])
    if _replay_input_hashes(replay_root) != replay["input_file_sha256"]:
        failures.append("offline replay inputs changed")
    for key in ("opt_1_3b", "squad"):
        expected_asset = payload["assets"][key]
        current_asset = asset_inventory(Path(expected_asset["path"]))
        if current_asset["tree_sha256"] != expected_asset["tree_sha256"]:
            failures.append(f"{key} asset tree changed")
    if python_environment_inventory(
        Path(payload["assets"]["python_environment"]["path"])
    ) != payload["assets"]["python_environment"]:
        failures.append("Python environment fingerprint changed")
    if failures:
        raise SystemExit("; ".join(failures))
    return payload


def _write_resume_env(output_root: Path, destination: Path) -> None:
    environment = _load(output_root)["execution"]["resume_environment"]
    lines = []
    for name, value in sorted(environment.items()):
        if not _ENV_NAME.fullmatch(name):
            raise SystemExit(f"invalid environment name: {name}")
        lines.append(f"export {name}={shlex.quote(str(value))}")
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _record_stage(
    output_root: Path, stage: str, status: str, detail: str | None
) -> None:
    if stage not in STAGE_ORDER:
        raise SystemExit(f"unknown stage: {stage}")
    if status not in _STAGE_STATUS:
        raise SystemExit(f"invalid stage status: {status}")
    path = output_root / STAGE_DIRS[stage] / "STAGE_STATUS.json"
    payload: dict[str, Any] = {
        "schema_version": 1,
        "stage": stage,
        "status": status,
        "recorded_utc": _utc_now(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
    }
    if detail:
        payload["detail"] = detail
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("status") == status and previous.get("detail") == detail:
            return
        raise SystemExit(f"refusing to overwrite stage status: {path}")
    _write_json_atomic(path, payload)


def _progress(output_root: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    stages = []
    for stage in STAGE_ORDER:
        path = output_root / STAGE_DIRS[stage] / "STAGE_STATUS.json"
        row: dict[str, Any] = {"stage": stage, "status": "pending"}
        if path.is_file():
            row.update(json.loads(path.read_text(encoding="utf-8")))
        stages.append(row)
    lane_rows = []
    for lane in payload["lanes"]:
        root = output_root / lane["run_relative_dir"]
        lane_rows.append(
            {
                "stage": lane["stage"],
                "name": lane["name"],
                "complete": (root / "LANE_COMPLETE").is_file(),
                "final_metrics": (root / "final_metrics.json").is_file(),
                "privacy_events": (
                    root / "model_output" / "privacy_events.jsonl"
                ).is_file(),
            }
        )
    return {
        "schema_version": 1,
        "updated_utc": _utc_now(),
        "stages": stages,
        "lanes": lane_rows,
        "completion_status_exists": (
            output_root / "completion_status.json"
        ).is_file(),
    }


def _finalize(output_root: Path) -> dict[str, Any]:
    payload = _load(output_root)
    progress = _progress(output_root, payload)
    status = {row["stage"]: row["status"] for row in progress["stages"]}
    failures = []
    if status["offline_replay"] not in {"passed", "failed"}:
        failures.append("offline_replay has no terminal implementation gate")
    if status["offline_replay"] == "failed":
        for stage in ("frozen_oracle_gold", "corrected_raw_live"):
            if status[stage] != "blocked":
                failures.append(f"failed offline replay must block {stage}")
    else:
        if status["frozen_oracle_gold"] not in {"passed", "failed"}:
            failures.append("frozen_oracle_gold has no terminal scientific gate")
        if status["frozen_oracle_gold"] == "passed":
            if status["corrected_raw_live"] not in {"passed", "failed"}:
                failures.append("corrected_raw_live was required but not completed")
        elif status["corrected_raw_live"] != "blocked":
            failures.append("failed gold gate must block corrected_raw_live")
    if status["online_signed"] != "blocked":
        failures.append("online_signed must remain preregistered-blocked")
    if failures:
        raise SystemExit("; ".join(failures))
    result = {
        "schema_version": 1,
        "completed_utc": _utc_now(),
        "profile": PROFILE,
        "run_id": payload["run_id"],
        "pipeline_completed": True,
        "frozen_gate_passed": status["frozen_oracle_gold"] == "passed",
        "live_gate_status": status["corrected_raw_live"],
        "live_gate_passed": status["corrected_raw_live"] == "passed",
        "overall_scientific_gate_passed": (
            status["frozen_oracle_gold"] == "passed"
            and status["corrected_raw_live"] == "passed"
        ),
        "online_controller_launched": False,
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
    parser.add_argument("--replay-root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--write-resume-env", type=Path)
    parser.add_argument("--get")
    parser.add_argument("--record-submission")
    parser.add_argument("--resume-attempt", action="store_true")
    parser.add_argument("--record-stage", choices=STAGE_ORDER)
    parser.add_argument("--stage-status", choices=sorted(_STAGE_STATUS))
    parser.add_argument("--stage-detail")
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
            args.record_stage,
            args.progress,
            args.finalize,
        )
    )
    if actions > 1:
        parser.error("select exactly one manifest operation")
    if args.verify_existing:
        verify_existing(repo, output_root)
        return 0
    if args.write_resume_env:
        _write_resume_env(output_root, args.write_resume_env.resolve())
        return 0
    if actions:
        payload = _load(output_root)
        if args.get:
            value = _dotted_get(payload, args.get)
            print(
                json.dumps(value, sort_keys=True, allow_nan=False)
                if isinstance(value, (dict, list))
                else value
            )
        elif args.record_submission:
            _append_jsonl(
                output_root / "submission_attempts.jsonl",
                {
                    "job_id": args.record_submission.split(";", 1)[0],
                    "resume": args.resume_attempt,
                    "submitted_utc": _utc_now(),
                },
            )
        elif args.record_stage:
            if not args.stage_status:
                parser.error("--record-stage requires --stage-status")
            _record_stage(
                output_root, args.record_stage, args.stage_status, args.stage_detail
            )
        elif args.progress:
            _write_json_atomic(
                output_root / "progress_status.json",
                _progress(output_root, payload),
            )
        elif args.finalize:
            print(json.dumps(_finalize(output_root), sort_keys=True))
        return 0

    required = (
        args.opt_model,
        args.squad,
        args.python_environment,
        args.replay_root,
        args.run_id,
    )
    if any(value is None for value in required):
        parser.error(
            "creation requires --opt-model, --squad, --python-environment, "
            "--replay-root, and --run-id"
        )
    payload = build_payload(
        repo,
        output_root,
        args.opt_model.resolve(),
        args.squad.resolve(),
        args.python_environment.resolve(),
        args.replay_root.resolve(),
        args.run_id,
    )
    manifest = output_root / "submission_manifest.json"
    _write_json_exclusive(manifest, payload)
    digest = _sha256_file(manifest)
    descriptor = os.open(
        output_root / "submission_manifest.sha256",
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(digest + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
