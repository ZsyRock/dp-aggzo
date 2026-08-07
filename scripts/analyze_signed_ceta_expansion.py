#!/usr/bin/env python3
"""Audit local Signed-SlaClip clipping actions under window expansion.

This is an owner-only, **NON-PRIVATE** diagnostic.  It consumes saved raw
per-example DP-ZO coefficients and counterfactual one-step loss surfaces.  For
each saved state it re-encodes the raw coefficients at alternative observation
windows, simulates the mechanism-faithful ``1 + 2K`` joint Gaussian release,
and asks only for a local clipping action: decrease, hold, or expand.

The primary noisy unit is one joint release.  Repeated releases estimate the
distribution of a single-release controller; their coordinates or objective
curves are never averaged before an action is selected.  In particular, 512
diagnostic repeats do not represent a privacy-free 512-release controller.
Only ``noise_fraction == 1`` uses the configured mechanism noise, and only the
unexpanded observation window represents the release that the saved state
actually used.  Every other condition is an explicitly labelled ablation or
alternative-mechanism counterfactual.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp_aggzo.signed_ceta_expansion import (  # noqa: E402
    LocalCAction,
    decide_local_c_action,
)
from dp_aggzo.signed_oracle_feasibility import (  # noqa: E402
    apply_raw_linear_moment_operator,
    objectives_from_fixed_b0_release_moments,
    projected_moments_from_joint_releases,
    raw_exact_empirical_b,
    raw_linear_operator_for_simulation,
    simulate_joint_signed_release,
    squared_mean_estimates,
)


CLASSIFICATION = "NON_PRIVATE_ORACLE_DIAGNOSTIC_CONTAINS_RAW_TRAINING_SCALES"
REPORT_NAME = "signed_oracle_report.json"
RAW_SCALES_NAME = "raw_per_example_scales.pt"
ACTIONS: tuple[LocalCAction, ...] = ("decrease", "hold", "expand")


def _strict_json_load(path: Path) -> Mapping[str, Any]:
    def reject(value: str) -> None:
        raise ValueError(f"non-finite JSON constant is forbidden: {value}")

    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, parse_constant=reject)
    if not isinstance(value, Mapping):
        raise ValueError(f"report root must be an object: {path}")
    return value


def _jsonable(value: Any) -> Any:
    as_log_dict = getattr(value, "as_log_dict", None)
    if callable(as_log_dict):
        return _jsonable(as_log_dict())
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return _jsonable(value.item())
        return _jsonable(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _json_text(value: Any, *, pretty: bool = False) -> str:
    return json.dumps(
        _jsonable(value),
        allow_nan=False,
        ensure_ascii=False,
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
        sort_keys=True,
    )


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _finite(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _csv_floats(
    name: str,
    value: str,
    *,
    positive: bool = False,
    include: float | None = None,
) -> tuple[float, ...]:
    try:
        result = tuple(float(token.strip()) for token in value.split(",") if token.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated numbers") from exc
    if not result or any(
        not math.isfinite(item) or (positive and item <= 0.0) or item < 0.0
        for item in result
    ):
        raise ValueError(f"{name} contains an invalid value")
    if tuple(sorted(set(result))) != result:
        raise ValueError(f"{name} must be unique and increasing")
    if include is not None and include not in result:
        raise ValueError(f"{name} must contain {include}")
    return result


def _resolve_report(source: Path) -> Path:
    source = source.expanduser()
    if source.is_file():
        if source.name != REPORT_NAME:
            raise FileNotFoundError(f"input file is not {REPORT_NAME}: {source}")
        return source.resolve()
    if source.is_dir():
        direct = source / "analysis" / REPORT_NAME
        if direct.is_file():
            return direct.resolve()
        direct = source / REPORT_NAME
        if direct.is_file():
            return direct.resolve()
    raise FileNotFoundError(f"cannot resolve Signed oracle report from {source}")


def discover_reports(
    sources: Sequence[Path], run_roots: Sequence[Path]
) -> tuple[Path, ...]:
    """Resolve explicit snapshots and recursively discover reports in run roots."""

    reports = [_resolve_report(source) for source in sources]
    for root in run_roots:
        root = root.expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"run root is not a directory: {root}")
        reports.extend(path.resolve() for path in root.rglob(REPORT_NAME))
    unique = tuple(sorted(set(reports)))
    if not unique:
        raise ValueError("no Signed oracle snapshots were found")
    return unique


def _load_scales(report_path: Path) -> torch.Tensor:
    path = report_path.with_name(RAW_SCALES_NAME)
    if not path.is_file():
        raise FileNotFoundError(f"raw scale tensor is missing beside report: {path}")
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - compatibility with old torch only.
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"raw scales must be a tensor: {path}")
    value = value.detach().reshape(-1)
    if value.numel() == 0 or not value.is_floating_point():
        raise ValueError(f"raw scales must be a nonempty floating vector: {path}")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"raw scales contain NaN or Inf: {path}")
    return value.to(dtype=torch.float64)


def _loss_curve(report: Mapping[str, Any], scope: str) -> tuple[list[float], list[float]]:
    surfaces = report.get("loss_surfaces")
    if not isinstance(surfaces, Mapping):
        raise ValueError("report is missing loss_surfaces")
    scoped = surfaces.get(scope)
    if not isinstance(scoped, Mapping):
        raise ValueError(f"report has no loss surface scope {scope!r}")
    surface = scoped.get("plain_directional_step")
    if not isinstance(surface, Mapping):
        raise ValueError("plain_directional_step loss surface is missing")
    rows = surface.get("empirical_eta_optimum_per_threshold")
    if not isinstance(rows, list):
        raise ValueError("loss surface has no per-threshold eta optimum rows")
    points: dict[float, float] = {}
    for row in rows:
        if not isinstance(row, Mapping) or row.get("valid") is not True:
            continue
        threshold = _finite("loss threshold", row.get("threshold"), positive=True)
        loss = _finite("eta-optimized loss", row.get("mean_loss"))
        if threshold in points:
            raise ValueError("loss surface contains a duplicate threshold")
        points[threshold] = loss
    if len(points) < 2:
        raise ValueError("at least two valid loss thresholds are required")
    thresholds = sorted(points)
    return thresholds, [points[item] for item in thresholds]


def _interpolate_log_c(
    threshold: float, grid: Sequence[float], values: Sequence[float]
) -> float | None:
    """Linearly interpolate in log C; never extrapolate a loss surface."""

    if threshold < grid[0] or threshold > grid[-1]:
        return None
    index = bisect.bisect_left(grid, threshold)
    if index < len(grid) and math.isclose(
        grid[index], threshold, rel_tol=1e-12, abs_tol=1e-12
    ):
        return float(values[index])
    if index == 0 or index == len(grid):
        return None
    left, right = grid[index - 1], grid[index]
    weight = (math.log(threshold) - math.log(left)) / (
        math.log(right) - math.log(left)
    )
    return float(values[index - 1] + weight * (values[index] - values[index - 1]))


def _oracle_local_action(
    *,
    current_c: float,
    factor: float,
    loss_grid: Sequence[float],
    loss_values: Sequence[float],
    deadband: float,
) -> dict[str, Any]:
    thresholds = {
        "decrease": current_c / factor,
        "hold": current_c,
        "expand": current_c * factor,
    }
    losses = {
        action: _interpolate_log_c(value, loss_grid, loss_values)
        for action, value in thresholds.items()
    }
    lookup_modes = {
        action: (
            "exact_saved_grid_point"
            if any(
                math.isclose(value, point, rel_tol=1e-12, abs_tol=1e-12)
                for point in loss_grid
            )
            else "piecewise_linear_log_C_interpolation"
        )
        for action, value in thresholds.items()
    }
    if any(value is None for value in losses.values()):
        return {
            "valid": False,
            "reason": "local_action_outside_saved_loss_surface",
            "thresholds": thresholds,
            "losses": losses,
            "loss_lookup_modes": lookup_modes,
            "action": None,
        }
    finite_losses = {key: float(value) for key, value in losses.items() if value is not None}
    best_value = min(finite_losses.values())
    hold = finite_losses["hold"]
    scale = max(abs(hold), abs(best_value), 1e-12)
    improvement = max(0.0, (hold - best_value) / scale)
    if improvement <= deadband:
        action: LocalCAction = "hold"
    else:
        tied = [
            item
            for item in ACTIONS
            if math.isclose(finite_losses[item], best_value, rel_tol=1e-12, abs_tol=1e-12)
        ]
        action = min(tied, key=lambda item: (abs(ACTIONS.index(item) - 1), ACTIONS.index(item)))
    return {
        "valid": True,
        "reason": None,
        "thresholds": thresholds,
        "losses": finite_losses,
        "loss_lookup_modes": lookup_modes,
        "all_actions_are_exact_saved_grid_points": all(
            mode == "exact_saved_grid_point" for mode in lookup_modes.values()
        ),
        "action": action,
        "best_loss": best_value,
        "hold_loss": hold,
        "normalized_improvement_over_hold": improvement,
        "interpolation": "piecewise_linear_in_log_C_no_extrapolation",
    }


def _average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = 0.5 * (start + end - 1)
        for offset in range(start, end):
            ranks[order[offset]] = rank
        start = end
    return ranks


def _spearman(first: torch.Tensor, second: torch.Tensor) -> float | None:
    one = first.detach().cpu().reshape(-1).tolist()
    two = second.detach().cpu().reshape(-1).tolist()
    pairs = [
        (float(left), float(right))
        for left, right in zip(one, two)
        if math.isfinite(float(left)) and math.isfinite(float(right))
    ]
    if len(pairs) < 2:
        return None
    left_rank = _average_ranks([item[0] for item in pairs])
    right_rank = _average_ranks([item[1] for item in pairs])
    left_mean = sum(left_rank) / len(left_rank)
    right_mean = sum(right_rank) / len(right_rank)
    numerator = sum(
        (left - left_mean) * (right - right_mean)
        for left, right in zip(left_rank, right_rank)
    )
    left_norm = sum((value - left_mean) ** 2 for value in left_rank)
    right_norm = sum((value - right_mean) ** 2 for value in right_rank)
    if left_norm <= 0.0 or right_norm <= 0.0:
        return None
    return numerator / math.sqrt(left_norm * right_norm)


def _local_loss_for_action(oracle: Mapping[str, Any], action: str) -> float | None:
    losses = oracle.get("losses")
    if not isinstance(losses, Mapping):
        return None
    value = losses.get(action)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _summarize_decisions(
    decisions: Sequence[Any],
    *,
    oracle: Mapping[str, Any],
    spearmans: Sequence[float | None],
    decision_unit: str,
) -> dict[str, Any]:
    truth = oracle.get("action") if oracle.get("valid") is True else None
    valid_actions: list[str] = []
    reasons: dict[str, int] = defaultdict(int)
    serialized = []
    for decision in decisions:
        row = _jsonable(decision)
        serialized.append(row)
        if isinstance(row, Mapping) and row.get("valid") is True and row.get("action") in ACTIONS:
            valid_actions.append(str(row["action"]))
        else:
            reason = row.get("reason") if isinstance(row, Mapping) else "malformed_decision"
            reasons[str(reason)] += 1
    counts = {action: valid_actions.count(action) for action in ACTIONS}
    confusion = {
        action: {
            predicted: (counts[predicted] if truth == action else 0)
            for predicted in ACTIONS
        }
        for action in ACTIONS
    }
    correct = counts.get(str(truth), 0) if truth in ACTIONS else 0
    valid_spearman = [
        float(value)
        for value in spearmans
        if value is not None and math.isfinite(value)
    ]
    regrets = []
    deltas = []
    nonworse = []
    strict_improvements = []
    for action in valid_actions:
        selected = _local_loss_for_action(oracle, action)
        hold = _local_loss_for_action(oracle, "hold")
        best = oracle.get("best_loss")
        if (
            selected is not None
            and hold is not None
            and isinstance(best, (int, float))
            and not isinstance(best, bool)
            and math.isfinite(float(best))
        ):
            # A deadband-defined oracle hold intentionally declines a tiny
            # continuous optimum.  Treating that hold as full regret would
            # punish the exact action the oracle labelled correct.  Regret and
            # exploitable headroom are therefore defined only when the oracle
            # itself asks the controller to move.
            if truth in ("decrease", "expand"):
                regrets.append(selected - float(best))
            deltas.append(selected - hold)
            comparison_tolerance = 1e-12 * max(abs(selected), abs(hold), 1.0)
            nonworse.append(selected <= hold + comparison_tolerance)
            strict_improvements.append(selected < hold - comparison_tolerance)
    headroom = None
    hold_loss = _local_loss_for_action(oracle, "hold")
    best_loss = oracle.get("best_loss")
    if (
        hold_loss is not None
        and isinstance(best_loss, (int, float))
        and not isinstance(best_loss, bool)
        and math.isfinite(float(best_loss))
    ):
        if truth in ("decrease", "expand"):
            headroom = max(0.0, hold_loss - float(best_loss))
    mean_regret = sum(regrets) / len(regrets) if regrets else None
    headroom_tolerance = (
        1e-12 * max(abs(hold_loss), abs(float(best_loss)), 1.0)
        if headroom is not None and hold_loss is not None
        else None
    )
    return {
        "decision_unit": decision_unit,
        "release_count": len(decisions),
        "valid_decision_count": len(valid_actions),
        "invalid_decision_count": len(decisions) - len(valid_actions),
        "valid_decision_rate": (
            len(valid_actions) / len(decisions) if decisions else None
        ),
        "invalid_reasons": dict(sorted(reasons.items())),
        "curve_averaged_before_decision": False,
        "action_counts": counts,
        "truth_action": truth,
        "confusion_counts": confusion,
        "action_accuracy": (
            correct / len(valid_actions) if truth in ACTIONS and valid_actions else None
        ),
        "balanced_accuracy": (
            correct / len(valid_actions) if truth in ACTIONS and valid_actions else None
        ),
        "oracle_local_loss_headroom_vs_hold": headroom,
        "mean_oracle_local_loss_regret": mean_regret,
        "mean_regret_fraction_of_headroom": (
            mean_regret / headroom
            if mean_regret is not None
            and headroom is not None
            and headroom_tolerance is not None
            and headroom > headroom_tolerance
            else None
        ),
        "mean_vs_hold_loss_delta": sum(deltas) / len(deltas) if deltas else None,
        "probability_improves_over_hold": (
            sum(strict_improvements) / len(strict_improvements)
            if strict_improvements
            else None
        ),
        "probability_improves_over_hold_when_oracle_moves": (
            sum(strict_improvements) / len(strict_improvements)
            if strict_improvements and truth in ("decrease", "expand")
            else None
        ),
        "probability_nonworse_than_hold": (
            sum(nonworse) / len(nonworse) if nonworse else None
        ),
        "spearman_vs_raw_exact": {
            "count": len(valid_spearman),
            "mean": sum(valid_spearman) / len(valid_spearman) if valid_spearman else None,
            "median": median(valid_spearman) if valid_spearman else None,
            "role": "secondary_curve-ranking_diagnostic",
        },
        # Deterministic methods retain their sole decision for auditability;
        # noisy methods are represented by counts, not a huge repeat list.
        "deterministic_decision": serialized[0] if len(serialized) == 1 else None,
    }


def _decisions_for_objective(
    candidates: torch.Tensor,
    objective: torch.Tensor,
    *,
    current_c: float,
    valid_mask: torch.Tensor | None,
    deadband: float,
    flat_tolerance: float,
) -> list[Any]:
    values = objective if objective.ndim > 1 else objective.unsqueeze(0)
    masks: Iterable[torch.Tensor | None]
    if valid_mask is None:
        masks = [None] * values.shape[0]
    else:
        valid = valid_mask if valid_mask.ndim > 1 else valid_mask.unsqueeze(0)
        masks = [valid[index] for index in range(valid.shape[0])]
    return [
        decide_local_c_action(
            candidates,
            values[index],
            current_c=current_c,
            objective_mode="max",
            valid_mask=mask,
            deadband=deadband,
            flat_tolerance=flat_tolerance,
        )
        for index, mask in zip(range(values.shape[0]), masks)
    ]


def _state_seed(seed: int, report_path: Path, window_index: int) -> int:
    token = f"{seed}\0{report_path}\0{window_index}".encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % (2**63)


def analyze_snapshot(
    report_path: Path,
    *,
    window_multipliers: Sequence[float],
    noise_fractions: Sequence[float],
    action_factor: float,
    release_repeats: int,
    seed: int,
    loss_scope: str,
    deadband: float,
    flat_tolerance: float,
) -> list[dict[str, Any]]:
    """Return one compact row per state/window/noise condition."""

    report = _strict_json_load(report_path)
    context = report.get("checkpoint_context")
    if not isinstance(context, Mapping):
        raise ValueError(f"report lacks checkpoint_context: {report_path}")
    scales = _load_scales(report_path)
    original_c = _finite(
        "observation_threshold_C_obs",
        context.get("observation_threshold_C_obs"),
        positive=True,
    )
    batch0 = _finite(
        "expected_batch_size_B0", context.get("expected_batch_size_B0"), positive=True
    )
    sigma = _finite("noise_multiplier", context.get("noise_multiplier"))
    if sigma < 0.0:
        raise ValueError("noise_multiplier must be non-negative")
    bins = _positive_int("num_bins", context.get("num_bins"))
    if scales.numel() != int(context.get("realized_batch_size", scales.numel())):
        raise ValueError("raw scale count disagrees with checkpoint_context")
    loss_grid, loss_values = _loss_curve(report, loss_scope)
    base_context = {
        "source_report": str(report_path),
        "raw_scales_path": str(report_path.with_name(RAW_SCALES_NAME)),
        "run_id": context.get("run_id"),
        "trajectory_id": context.get("trajectory_id"),
        "checkpoint_id": context.get("checkpoint_id"),
        "state_step": context.get("state_step"),
        "original_observation_threshold": original_c,
        "expected_batch_size_B0": batch0,
        "realized_batch_size": int(scales.numel()),
        "noise_multiplier": sigma,
        "num_bins": bins,
    }
    results = []
    for window_index, multiplier in enumerate(window_multipliers):
        window = original_c * multiplier
        candidates = torch.arange(1, bins + 1, dtype=torch.float64) * (window / bins)
        oracle = _oracle_local_action(
            current_c=window,
            factor=action_factor,
            loss_grid=loss_grid,
            loss_values=loss_values,
            deadband=deadband,
        )
        raw = raw_exact_empirical_b(
            scales,
            candidates,
            expected_batch_size=batch0,
            noise_multiplier=sigma,
        )
        raw_objective = raw.objectives.rho_fixed
        raw_decisions = _decisions_for_objective(
            candidates,
            raw_objective,
            current_c=window,
            valid_mask=raw.objectives.valid_fixed,
            deadband=deadband,
            flat_tolerance=flat_tolerance,
        )
        zero = simulate_joint_signed_release(
            scales,
            observation_threshold=window,
            num_bins=bins,
            expected_batch_size=batch0,
            noise_multiplier=0.0,
            num_repeats=1,
            seed=_state_seed(seed, report_path, window_index),
        )
        zero_operator = raw_linear_operator_for_simulation(zero, candidates)
        zero_reconstruction = apply_raw_linear_moment_operator(
            zero.releases, zero_operator, reconstruction_level="noiseless_window_reencoding"
        )
        zero_objective = objectives_from_fixed_b0_release_moments(
            zero_reconstruction.clipped_mean,
            zero_reconstruction.clipped_second_moment_midpoint,
            candidates,
            expected_batch_size=batch0,
            noise_multiplier=sigma,
        )
        zero_decisions = _decisions_for_objective(
            candidates,
            zero_objective.rho_fixed,
            current_c=window,
            valid_mask=zero_objective.valid_fixed,
            deadband=deadband,
            flat_tolerance=flat_tolerance,
        )
        zero_spearman = _spearman(zero_objective.rho_fixed[0], raw_objective)

        # Common random numbers compare noise fractions without turning their
        # repeats into an averaged release.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_state_seed(seed, report_path, window_index))
        normals = torch.randn(
            (release_repeats, 1 + 2 * bins), generator=generator, dtype=torch.float64
        )
        for noise_fraction in noise_fractions:
            effective_repeats = 1 if noise_fraction == 0.0 else release_repeats
            supplied_normals = normals[:effective_repeats]
            simulation = simulate_joint_signed_release(
                scales,
                observation_threshold=window,
                num_bins=bins,
                expected_batch_size=batch0,
                noise_multiplier=sigma * noise_fraction,
                num_repeats=effective_repeats,
                seed=_state_seed(seed, report_path, window_index),
                standard_normals=supplied_normals,
            )
            operator = raw_linear_operator_for_simulation(simulation, candidates)
            reconstruction = apply_raw_linear_moment_operator(
                simulation.releases,
                operator,
                reconstruction_level="single_noisy_joint_release_raw_affine",
            )
            square = squared_mean_estimates(
                reconstruction.clipped_mean,
                torch.diagonal(operator.clipped_mean_covariance),
            )
            debiased = objectives_from_fixed_b0_release_moments(
                reconstruction.clipped_mean,
                reconstruction.clipped_second_moment_midpoint,
                candidates,
                expected_batch_size=batch0,
                noise_multiplier=sigma,
                mean_square=square.analytically_debiased_square,
            )
            debiased_decisions = _decisions_for_objective(
                candidates,
                debiased.rho_fixed,
                current_c=window,
                valid_mask=debiased.valid_fixed,
                deadband=deadband,
                flat_tolerance=flat_tolerance,
            )
            debiased_spearman = [
                _spearman(debiased.rho_fixed[index], raw_objective)
                for index in range(effective_repeats)
            ]

            projected = projected_moments_from_joint_releases(
                simulation.releases,
                observation_threshold=window,
                num_bins=bins,
                total_mass=float(scales.numel()) / batch0,
                project=True,
            )
            projected_objective = objectives_from_fixed_b0_release_moments(
                projected["clipped_first_moment"],
                projected["clipped_second_moment_midpoint"],
                candidates,
                expected_batch_size=batch0,
                noise_multiplier=sigma,
            )
            projected_decisions = _decisions_for_objective(
                candidates,
                projected_objective.rho_fixed,
                current_c=window,
                valid_mask=projected_objective.valid_fixed,
                deadband=deadband,
                flat_tolerance=flat_tolerance,
            )
            projected_spearman = [
                _spearman(projected_objective.rho_fixed[index], raw_objective)
                for index in range(effective_repeats)
            ]
            primary = noise_fraction == 1.0 and multiplier == 1.0
            results.append(
                {
                    "schema_version": 1,
                    "privacy_classification": CLASSIFICATION,
                    "privacy_claim_allowed": False,
                    "context": base_context,
                    "condition": {
                        "observation_window_multiplier": multiplier,
                        "observation_threshold": window,
                        "noise_fraction": noise_fraction,
                        "coordinate_noise_std": simulation.coordinate_noise_std,
                        "release_repeats": effective_repeats,
                        "configured_release_repeats": release_repeats,
                        "primary_current_mechanism_condition": primary,
                        "condition_role": (
                            "actual_sigma_single_release_current_window"
                            if primary
                            else "nonprimary_ablation_or_alternative_window"
                        ),
                    },
                    "oracle_local_loss": oracle,
                    "methods": {
                        "raw_exact": _summarize_decisions(
                            raw_decisions,
                            oracle=oracle,
                            spearmans=[1.0],
                            decision_unit="one_exact_raw_scale_state",
                        ),
                        "noiseless_signed": _summarize_decisions(
                            zero_decisions,
                            oracle=oracle,
                            spearmans=[zero_spearman],
                            decision_unit="one_noiseless_joint_sketch",
                        ),
                        "noisy_raw_debiased": _summarize_decisions(
                            debiased_decisions,
                            oracle=oracle,
                            spearmans=debiased_spearman,
                            decision_unit="one_joint_gaussian_release",
                        ),
                        "noisy_pava_plugin": _summarize_decisions(
                            projected_decisions,
                            oracle=oracle,
                            spearmans=projected_spearman,
                            decision_unit="one_joint_gaussian_release",
                        ),
                    },
                    "primary_method": "noisy_pava_plugin",
                    "primary_method_reason": (
                        "monotone PAVA post-processing is the preregistered "
                        "single-release controller candidate; raw debiasing is "
                        "retained as an affine sensitivity comparison"
                    ),
                    "release_contract": {
                        "joint_dimension": 1 + 2 * bins,
                        "privacy_accountant_calls": simulation.privacy_accountant_calls,
                        "repeat_interpretation": (
                            "Monte Carlo distribution of independent single-release "
                            "actions; releases are never averaged before selection"
                        ),
                    },
                }
            )
    return results


def _add_summary(accumulator: dict[str, Any], method: Mapping[str, Any]) -> None:
    accumulator["condition_rows"] += 1
    accumulator["decision_count"] += int(method.get("release_count", 0))
    accumulator["valid_decision_count"] += int(method.get("valid_decision_count", 0))
    confusion = method.get("confusion_counts")
    truth_action = method.get("truth_action")
    if truth_action in ACTIONS:
        accumulator["truth_state_support"][truth_action] += 1
    if isinstance(confusion, Mapping):
        for truth in ACTIONS:
            row = confusion.get(truth)
            if not isinstance(row, Mapping):
                continue
            for predicted in ACTIONS:
                accumulator["confusion"][truth][predicted] += int(row.get(predicted, 0))
    valid = int(method.get("valid_decision_count", 0))
    for source, target in (
        ("mean_oracle_local_loss_regret", "regret_sum"),
        ("mean_regret_fraction_of_headroom", "regret_fraction_sum"),
        ("mean_vs_hold_loss_delta", "delta_sum"),
        ("probability_improves_over_hold", "improve_sum"),
        (
            "probability_improves_over_hold_when_oracle_moves",
            "move_improve_sum",
        ),
        ("probability_nonworse_than_hold", "nonworse_sum"),
    ):
        value = method.get(source)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            accumulator[target] += float(value) * valid
            accumulator[target + "_count"] += valid
    headroom = method.get("oracle_local_loss_headroom_vs_hold")
    if (
        isinstance(headroom, (int, float))
        and not isinstance(headroom, bool)
        and math.isfinite(float(headroom))
    ):
        # Headroom is a property of a saved state/condition, not of each Monte
        # Carlo release; add it once so release repeats do not inflate evidence.
        accumulator["headroom_sum"] += float(headroom)
        accumulator["headroom_count"] += 1
    spearman = method.get("spearman_vs_raw_exact")
    if isinstance(spearman, Mapping):
        value = spearman.get("median")
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            accumulator["state_spearman_medians"].append(float(value))


def aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate actions while retaining state-cluster caveats."""

    groups: dict[tuple[str, float, float], dict[str, Any]] = {}
    state_ids: set[tuple[Any, Any, Any]] = set()
    for row in rows:
        context = row["context"]
        condition = row["condition"]
        state_ids.add(
            (context.get("trajectory_id"), context.get("checkpoint_id"), context.get("state_step"))
        )
        for method_name, method in row["methods"].items():
            key = (
                method_name,
                float(condition["observation_window_multiplier"]),
                float(condition["noise_fraction"]),
            )
            if key not in groups:
                groups[key] = {
                    "condition_rows": 0,
                    "decision_count": 0,
                    "valid_decision_count": 0,
                    "confusion": {
                        truth: {predicted: 0 for predicted in ACTIONS} for truth in ACTIONS
                    },
                    "truth_state_support": {truth: 0 for truth in ACTIONS},
                    "regret_sum": 0.0,
                    "regret_sum_count": 0,
                    "regret_fraction_sum": 0.0,
                    "regret_fraction_sum_count": 0,
                    "delta_sum": 0.0,
                    "delta_sum_count": 0,
                    "improve_sum": 0.0,
                    "improve_sum_count": 0,
                    "move_improve_sum": 0.0,
                    "move_improve_sum_count": 0,
                    "nonworse_sum": 0.0,
                    "nonworse_sum_count": 0,
                    "headroom_sum": 0.0,
                    "headroom_count": 0,
                    "state_spearman_medians": [],
                }
            _add_summary(groups[key], method)
    aggregates = []
    for (method_name, window_multiplier, noise_fraction), item in sorted(groups.items()):
        support = {
            truth: sum(item["confusion"][truth].values()) for truth in ACTIONS
        }
        recalls = {
            truth: (
                item["confusion"][truth][truth] / support[truth]
                if support[truth]
                else None
            )
            for truth in ACTIONS
        }
        present = [value for value in recalls.values() if value is not None]
        correct = sum(item["confusion"][truth][truth] for truth in ACTIONS)
        valid = item["valid_decision_count"]
        spearmans = item["state_spearman_medians"]
        state_support = item["truth_state_support"]
        supported_states = sum(state_support.values())
        aggregates.append(
            {
                "method": method_name,
                "observation_window_multiplier": window_multiplier,
                "noise_fraction": noise_fraction,
                "primary_current_mechanism_condition": (
                    window_multiplier == 1.0 and noise_fraction == 1.0
                ),
                "condition_row_count": item["condition_rows"],
                "decision_count": item["decision_count"],
                "valid_decision_count": valid,
                "valid_decision_rate": (
                    valid / item["decision_count"] if item["decision_count"] else None
                ),
                "action_accuracy": correct / valid if valid else None,
                "balanced_accuracy": sum(present) / len(present) if present else None,
                "per_action_recall": recalls,
                "truth_action_support": support,
                "truth_state_support": state_support,
                "majority_truth_action_baseline_accuracy": (
                    max(state_support.values()) / supported_states
                    if supported_states
                    else None
                ),
                "confusion_counts": item["confusion"],
                "mean_oracle_local_loss_regret": (
                    item["regret_sum"] / item["regret_sum_count"]
                    if item["regret_sum_count"]
                    else None
                ),
                "mean_oracle_local_loss_headroom_vs_hold": (
                    item["headroom_sum"] / item["headroom_count"]
                    if item["headroom_count"]
                    else None
                ),
                "mean_regret_fraction_of_headroom": (
                    item["regret_fraction_sum"]
                    / item["regret_fraction_sum_count"]
                    if item["regret_fraction_sum_count"]
                    else None
                ),
                "mean_vs_hold_loss_delta": (
                    item["delta_sum"] / item["delta_sum_count"]
                    if item["delta_sum_count"]
                    else None
                ),
                "probability_improves_over_hold": (
                    item["improve_sum"] / item["improve_sum_count"]
                    if item["improve_sum_count"]
                    else None
                ),
                "probability_improves_over_hold_when_oracle_moves": (
                    item["move_improve_sum"] / item["move_improve_sum_count"]
                    if item["move_improve_sum_count"]
                    else None
                ),
                "probability_nonworse_than_hold": (
                    item["nonworse_sum"] / item["nonworse_sum_count"]
                    if item["nonworse_sum_count"]
                    else None
                ),
                "median_state_spearman_vs_raw_exact": (
                    median(spearmans) if spearmans else None
                ),
                "spearman_role": "secondary_curve-ranking_diagnostic",
            }
        )
    primary_comparisons = {
        row["method"]: row
        for row in aggregates
        if row["primary_current_mechanism_condition"]
    }
    primary_method = "noisy_pava_plugin"
    return {
        "schema_version": 1,
        "privacy_classification": CLASSIFICATION,
        "privacy_claim_allowed": False,
        "input_state_count": len(state_ids),
        "condition_row_count": len(rows),
        "primary_definition": (
            "noise_fraction=1 and observation_window_multiplier=1; every noisy "
            "decision uses one joint release, never an average of repeats"
        ),
        "primary_method": primary_method,
        "primary_metrics": primary_comparisons.get(primary_method),
        "primary_condition_method_comparisons": primary_comparisons,
        "aggregate_rows": aggregates,
        "statistical_unit_warning": (
            "release repeats estimate within-state single-release randomness; "
            "they are not independent training states or privacy-free releases"
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="*", type=Path)
    parser.add_argument("--run-root", action="append", default=[], type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--observation-window-multipliers", default="1,1.25,1.5625,2,4"
    )
    parser.add_argument("--noise-fractions", default="0,0.25,0.5,1")
    parser.add_argument("--action-factor", type=float, default=1.25)
    parser.add_argument("--release-repeats", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument(
        "--loss-scope",
        choices=("fixed_public_probe", "frozen_train_minibatch"),
        default="fixed_public_probe",
    )
    parser.add_argument("--deadband", type=float, default=0.01)
    parser.add_argument("--flat-tolerance", type=float, default=0.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reports = discover_reports(args.snapshots, args.run_root)
    window_multipliers = _csv_floats(
        "observation-window-multipliers",
        args.observation_window_multipliers,
        positive=True,
        include=1.0,
    )
    noise_fractions = _csv_floats(
        "noise-fractions", args.noise_fractions, include=1.0
    )
    action_factor = _finite("action-factor", args.action_factor, positive=True)
    if action_factor <= 1.0:
        raise ValueError("action-factor must exceed one")
    repeats = _positive_int("release-repeats", args.release_repeats)
    seed = int(args.seed)
    if seed < 0 or seed >= 2**63:
        raise ValueError("seed must lie in [0, 2**63)")
    deadband = _finite("deadband", args.deadband)
    flat_tolerance = _finite("flat-tolerance", args.flat_tolerance)
    if deadband < 0.0 or flat_tolerance < 0.0:
        raise ValueError("deadband and flat-tolerance must be non-negative")
    output_dir = args.output_dir.expanduser().resolve()
    per_state_path = output_dir / "per_state.jsonl"
    aggregate_path = output_dir / "aggregate.json"
    if per_state_path.exists() or aggregate_path.exists():
        raise FileExistsError("refusing to overwrite an existing analysis")
    rows: list[dict[str, Any]] = []
    for report in reports:
        rows.extend(
            analyze_snapshot(
                report,
                window_multipliers=window_multipliers,
                noise_fractions=noise_fractions,
                action_factor=action_factor,
                release_repeats=repeats,
                seed=seed,
                loss_scope=args.loss_scope,
                deadband=deadband,
                flat_tolerance=flat_tolerance,
            )
        )
    aggregate = aggregate_rows(rows)
    aggregate["configuration"] = {
        "reports": [str(path) for path in reports],
        "observation_window_multipliers": list(window_multipliers),
        "noise_fractions": list(noise_fractions),
        "action_factor": action_factor,
        "release_repeats": repeats,
        "seed": seed,
        "loss_scope": args.loss_scope,
        "deadband": deadband,
        "flat_tolerance": flat_tolerance,
    }
    _atomic_write(per_state_path, "".join(_json_text(row) + "\n" for row in rows))
    _atomic_write(aggregate_path, _json_text(aggregate, pretty=True) + "\n")
    print(_json_text({"aggregate": str(aggregate_path), "per_state": str(per_state_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
