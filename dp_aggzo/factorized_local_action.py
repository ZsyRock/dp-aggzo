"""Factorized local ``(C, eta)`` actions for frozen Signed-SlaClip audits.

This module deliberately contains no trainer, privacy accountant, or release
sampler.  It compares two objects at one frozen model state:

* an empirical one-step loss surface, used only as a NON-PRIVATE oracle label;
* the local quadratic surrogate reconstructed from exact or released clipped
  moments.

The Signed release identifies moments only for ``C <= C_t``.  Consequently an
``expand`` decision is inferred from an improving left derivative at ``C_t``
and is always labelled as an exploration heuristic.  It is not an identified
estimate of the objective at ``C_t * factor``.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Dict, Iterable, Literal, Mapping, Optional, Sequence, Tuple

import torch


CAction = Literal["decrease", "hold", "expand"]
EtaAction = Literal["decrease", "hold", "increase"]

_C_ACTIONS: Tuple[CAction, ...] = ("decrease", "hold", "expand")
_ETA_ACTIONS: Tuple[EtaAction, ...] = ("decrease", "hold", "increase")


def _finite(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: Real) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative(name: str, value: Real) -> float:
    result = _finite(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _json_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        detached = value.detach().cpu()
        return _json_safe(detached.item() if detached.ndim == 0 else detached.tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    raise TypeError(f"cannot serialize {type(value).__name__}")


@dataclass(frozen=True)
class LocalChoice:
    """A local action selected from explicitly logged alternatives."""

    family: Literal["c_only", "eta_only", "joint"]
    valid: bool
    reason: str
    c_action: CAction
    eta_action: EtaAction
    target_c: float
    target_eta: float
    hold_objective: Optional[float]
    selected_objective: Optional[float]
    best_objective: Optional[float]
    normalized_improvement_over_hold: Optional[float]
    alternatives: Tuple[Mapping[str, Any], ...]
    expand_is_exploration_heuristic: bool

    def as_log_dict(self) -> Dict[str, Any]:
        result = _json_safe(
            {
                "family": self.family,
                "valid": self.valid,
                "reason": self.reason,
                "c_action": self.c_action,
                "eta_action": self.eta_action,
                "target_C": self.target_c,
                "target_eta": self.target_eta,
                "hold_objective": self.hold_objective,
                "selected_objective": self.selected_objective,
                "best_objective": self.best_objective,
                "normalized_improvement_over_hold": (
                    self.normalized_improvement_over_hold
                ),
                "alternatives": self.alternatives,
                "expand_is_exploration_heuristic": (
                    self.expand_is_exploration_heuristic
                ),
                "identification_scope": "moments identify only C<=C_t",
            }
        )
        json.dumps(result, allow_nan=False)
        return result


@dataclass(frozen=True)
class FactorizedDecision:
    """C-only, eta-only, and joint decisions at one frozen state."""

    valid: bool
    reason: str
    current_c: float
    current_eta: float
    c_factor: float
    eta_factor: float
    anchor_kappa: Optional[float]
    c_only: LocalChoice
    eta_only: LocalChoice
    joint: LocalChoice
    source: str

    def as_log_dict(self) -> Dict[str, Any]:
        result = _json_safe(
            {
                "valid": self.valid,
                "reason": self.reason,
                "current_C": self.current_c,
                "current_eta": self.current_eta,
                "C_factor": self.c_factor,
                "eta_factor": self.eta_factor,
                "anchor_kappa": self.anchor_kappa,
                "families": {
                    "c_only": self.c_only.as_log_dict(),
                    "eta_only": self.eta_only.as_log_dict(),
                    "joint": self.joint.as_log_dict(),
                },
                "source": self.source,
            }
        )
        json.dumps(result, allow_nan=False)
        return result


def _invalid_choice(
    family: Literal["c_only", "eta_only", "joint"],
    *,
    current_c: float,
    current_eta: float,
    reason: str,
) -> LocalChoice:
    return LocalChoice(
        family=family,
        valid=False,
        reason=reason,
        c_action="hold",
        eta_action="hold",
        target_c=current_c,
        target_eta=current_eta,
        hold_objective=None,
        selected_objective=None,
        best_objective=None,
        normalized_improvement_over_hold=None,
        alternatives=(),
        expand_is_exploration_heuristic=False,
    )


def _normalized_gain(hold: float, best: float) -> float:
    scale = max(abs(hold), abs(best), torch.finfo(torch.float64).tiny)
    return max(0.0, (hold - best) / scale)


def _select_explicit(
    family: Literal["c_only", "eta_only", "joint"],
    alternatives: Sequence[Mapping[str, Any]],
    *,
    current_c: float,
    current_eta: float,
    deadband: float,
) -> LocalChoice:
    finite = []
    hold_row: Optional[Mapping[str, Any]] = None
    for row in alternatives:
        value = row.get("objective")
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            finite.append(row)
        if row.get("c_action") == "hold" and row.get("eta_action") == "hold":
            hold_row = row
    if hold_row is None or hold_row not in finite or not finite:
        return _invalid_choice(
            family,
            current_c=current_c,
            current_eta=current_eta,
            reason="missing_finite_hold_or_alternatives",
        )
    hold = float(hold_row["objective"])
    best_value = min(float(row["objective"]) for row in finite)
    tied = [
        row
        for row in finite
        if math.isclose(
            float(row["objective"]), best_value, rel_tol=1e-12, abs_tol=1e-15
        )
    ]
    # Prefer hold, then the smallest number of moved axes, then stable action order.
    selected = min(
        tied,
        key=lambda row: (
            int(row["c_action"] != "hold") + int(row["eta_action"] != "hold"),
            _C_ACTIONS.index(row["c_action"]),
            _ETA_ACTIONS.index(row["eta_action"]),
        ),
    )
    improvement = _normalized_gain(hold, best_value)
    if improvement <= deadband:
        selected = hold_row
        reason = "improvement_within_deadband"
    else:
        reason = "explicit_local_minimum"
    return LocalChoice(
        family=family,
        valid=True,
        reason=reason,
        c_action=selected["c_action"],
        eta_action=selected["eta_action"],
        target_c=float(selected["C"]),
        target_eta=float(selected["eta"]),
        hold_objective=hold,
        selected_objective=float(selected["objective"]),
        best_objective=best_value,
        normalized_improvement_over_hold=improvement,
        alternatives=tuple(dict(row) for row in alternatives),
        expand_is_exploration_heuristic=False,
    )


def _vector(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    result = value.detach().to(dtype=torch.float64, device="cpu")
    if result.ndim != 1 or result.numel() < 2:
        raise ValueError(f"{name} must be a one-dimensional tensor with >=2 entries")
    return result


def _index_for(candidates: torch.Tensor, value: float) -> int:
    close = torch.isclose(
        candidates,
        candidates.new_tensor(value),
        rtol=1e-10,
        atol=1e-12 * max(1.0, abs(value)),
    )
    if int(close.sum().item()) != 1:
        raise ValueError(f"candidate grid does not contain required C={value:.17g}")
    return int(torch.nonzero(close, as_tuple=False)[0].item())


def surrogate_factorized_decision(
    candidates: torch.Tensor,
    aggregate_first_moment: torch.Tensor,
    q_curve: torch.Tensor,
    *,
    current_c: Real,
    current_eta: Real,
    c_factor: Real = 1.25,
    eta_factor: Real = 1.25,
    valid_mask: Optional[torch.Tensor] = None,
    deadband: Real = 0.01,
    anchor_tolerance: Real = 1e-12,
    source: str = "unspecified_moment_estimator",
) -> FactorizedDecision:
    """Select factorized actions from one clipped-moment surrogate.

    ``aggregate_first_moment`` and ``q_curve`` are in the actual scalar update
    units used by the repository (sum divided by public ``B0``).  With
    ``kappa = eta_t Q(C_t) / A(C_t)`` the evaluated surrogate is

    ``J(C, eta) = -kappa A(C) eta + 0.5 Q(C) eta^2``.

    Only ``C_t/factor`` and ``C_t`` are evaluated.  If the latter is better,
    ``expand`` is a left-derivative exploration action; no moment at
    ``C_t*factor`` is invented.
    """

    candidate = _vector("candidates", candidates)
    first = _vector("aggregate_first_moment", aggregate_first_moment)
    q_value = _vector("q_curve", q_curve)
    if candidate.shape != first.shape or candidate.shape != q_value.shape:
        raise ValueError("candidate, first-moment, and Q tensors must match")
    if not bool(torch.isfinite(candidate).all().item()) or bool(
        (candidate <= 0.0).any().item()
    ):
        raise ValueError("candidates must be finite and positive")
    if bool((candidate[1:] <= candidate[:-1]).any().item()):
        raise ValueError("candidates must be strictly increasing")
    c0 = _positive("current_c", current_c)
    eta0 = _positive("current_eta", current_eta)
    cf = _positive("c_factor", c_factor)
    ef = _positive("eta_factor", eta_factor)
    if cf <= 1.0 or ef <= 1.0:
        raise ValueError("action factors must exceed one")
    band = _nonnegative("deadband", deadband)
    tolerance = _nonnegative("anchor_tolerance", anchor_tolerance)
    lower_c = c0 / cf
    lower_index = _index_for(candidate, lower_c)
    current_index = _index_for(candidate, c0)
    if current_index != candidate.numel() - 1:
        raise ValueError("current_c must be the right edge of the visible grid")
    valid = torch.isfinite(first) & torch.isfinite(q_value) & (q_value > 0.0)
    if valid_mask is not None:
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
            raise TypeError("valid_mask must be a boolean tensor")
        if valid_mask.shape != candidate.shape:
            raise ValueError("valid_mask must match candidates")
        valid &= valid_mask.detach().to(device="cpu")
    if not bool(valid[lower_index].item()) or not bool(valid[current_index].item()):
        reason = "invalid_required_moment"
        invalid = {
            family: _invalid_choice(
                family, current_c=c0, current_eta=eta0, reason=reason
            )
            for family in ("c_only", "eta_only", "joint")
        }
        return FactorizedDecision(
            valid=False,
            reason=reason,
            current_c=c0,
            current_eta=eta0,
            c_factor=cf,
            eta_factor=ef,
            anchor_kappa=None,
            c_only=invalid["c_only"],
            eta_only=invalid["eta_only"],
            joint=invalid["joint"],
            source=source,
        )
    anchor_a = float(first[current_index].item())
    anchor_q = float(q_value[current_index].item())
    if abs(anchor_a) <= tolerance:
        reason = "anchor_first_moment_too_small"
        invalid = {
            family: _invalid_choice(
                family, current_c=c0, current_eta=eta0, reason=reason
            )
            for family in ("c_only", "eta_only", "joint")
        }
        return FactorizedDecision(
            valid=False,
            reason=reason,
            current_c=c0,
            current_eta=eta0,
            c_factor=cf,
            eta_factor=ef,
            anchor_kappa=None,
            c_only=invalid["c_only"],
            eta_only=invalid["eta_only"],
            joint=invalid["joint"],
            source=source,
        )
    kappa = eta0 * anchor_q / anchor_a
    eta_targets = {
        "decrease": eta0 / ef,
        "hold": eta0,
        "increase": eta0 * ef,
    }

    def surrogate(index: int, eta: float) -> float:
        return float(
            -kappa * float(first[index].item()) * eta
            + 0.5 * float(q_value[index].item()) * eta * eta
        )

    hold_j = surrogate(current_index, eta0)
    lower_j = surrogate(lower_index, eta0)
    scale = max(abs(hold_j), abs(lower_j), torch.finfo(torch.float64).tiny)
    c_gain_decrease = (hold_j - lower_j) / scale
    c_gain_expand = (lower_j - hold_j) / scale
    if c_gain_decrease > band:
        c_action: CAction = "decrease"
        c_selected = lower_j
        c_reason = "lower_visible_C_improves_surrogate"
    elif c_gain_expand > band:
        c_action = "expand"
        c_selected = hold_j
        c_reason = "surrogate_improves_toward_right_boundary"
    else:
        c_action = "hold"
        c_selected = hold_j
        c_reason = "C_improvement_within_deadband"
    c_alternatives = (
        {
            "c_action": "decrease",
            "eta_action": "hold",
            "C": lower_c,
            "eta": eta0,
            "objective": lower_j,
        },
        {
            "c_action": "hold",
            "eta_action": "hold",
            "C": c0,
            "eta": eta0,
            "objective": hold_j,
        },
        {
            "c_action": "expand",
            "eta_action": "hold",
            "C": c0 * cf,
            "eta": eta0,
            "objective": None,
            "evidence": "left_derivative_only",
        },
    )
    c_choice = LocalChoice(
        family="c_only",
        valid=True,
        reason=c_reason,
        c_action=c_action,
        eta_action="hold",
        target_c={"decrease": lower_c, "hold": c0, "expand": c0 * cf}[c_action],
        target_eta=eta0,
        hold_objective=hold_j,
        selected_objective=c_selected,
        best_objective=min(hold_j, lower_j),
        normalized_improvement_over_hold=max(0.0, c_gain_decrease),
        alternatives=c_alternatives,
        expand_is_exploration_heuristic=c_action == "expand",
    )

    eta_rows = tuple(
        {
            "c_action": "hold",
            "eta_action": action,
            "C": c0,
            "eta": value,
            "objective": surrogate(current_index, value),
        }
        for action, value in eta_targets.items()
    )
    eta_choice = _select_explicit(
        "eta_only",
        eta_rows,
        current_c=c0,
        current_eta=eta0,
        deadband=band,
    )

    visible_rows = []
    for c_name, c_value, index in (
        ("decrease", lower_c, lower_index),
        ("hold", c0, current_index),
    ):
        for eta_name, eta_value in eta_targets.items():
            visible_rows.append(
                {
                    "c_action": c_name,
                    "eta_action": eta_name,
                    "C": c_value,
                    "eta": eta_value,
                    "objective": surrogate(index, eta_value),
                }
            )
    explicit_joint = _select_explicit(
        "joint",
        visible_rows,
        current_c=c0,
        current_eta=eta0,
        deadband=band,
    )
    if explicit_joint.valid and explicit_joint.c_action == "hold":
        best_lower = min(
            float(row["objective"])
            for row in visible_rows
            if row["c_action"] == "decrease"
        )
        best_boundary_row = min(
            (row for row in visible_rows if row["c_action"] == "hold"),
            key=lambda row: float(row["objective"]),
        )
        best_boundary = float(best_boundary_row["objective"])
        boundary_scale = max(
            abs(best_lower), abs(best_boundary), torch.finfo(torch.float64).tiny
        )
        boundary_gain = (best_lower - best_boundary) / boundary_scale
        total_gain = _normalized_gain(hold_j, best_boundary)
        if boundary_gain > band and max(boundary_gain, total_gain) > band:
            joint_choice = LocalChoice(
                family="joint",
                valid=True,
                reason="joint_surrogate_improves_toward_right_boundary",
                c_action="expand",
                eta_action=best_boundary_row["eta_action"],
                target_c=c0 * cf,
                target_eta=float(best_boundary_row["eta"]),
                hold_objective=hold_j,
                selected_objective=best_boundary,
                best_objective=best_boundary,
                normalized_improvement_over_hold=total_gain,
                alternatives=tuple(visible_rows)
                + (
                    {
                        "c_action": "expand",
                        "eta_action": best_boundary_row["eta_action"],
                        "C": c0 * cf,
                        "eta": float(best_boundary_row["eta"]),
                        "objective": None,
                        "evidence": "left_derivative_only",
                    },
                ),
                expand_is_exploration_heuristic=True,
            )
        else:
            joint_choice = explicit_joint
    else:
        joint_choice = explicit_joint
    return FactorizedDecision(
        valid=c_choice.valid and eta_choice.valid and joint_choice.valid,
        reason="ok",
        current_c=c0,
        current_eta=eta0,
        c_factor=cf,
        eta_factor=ef,
        anchor_kappa=float(kappa),
        c_only=c_choice,
        eta_only=eta_choice,
        joint=joint_choice,
        source=source,
    )


class EmpiricalLossSurface:
    """Rectangular positive-``eta`` one-step loss surface with log interpolation."""

    def __init__(self, rows: Iterable[Mapping[str, Any]]) -> None:
        points: Dict[Tuple[float, float], float] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            try:
                c_value = _positive("surface C", row.get("threshold"))
                eta_value = _positive("surface eta", row.get("learning_rate"))
            except (TypeError, ValueError):
                # eta=0 is a useful diagnostic arm but log interpolation never uses it.
                continue
            loss = row.get("mean_loss")
            if loss is None and isinstance(row.get("loss"), Mapping):
                loss = row["loss"].get("mean")
            loss_value = _finite("surface loss", loss)
            key = (c_value, eta_value)
            if key in points:
                raise ValueError("duplicate empirical loss-surface pair")
            points[key] = loss_value
        if len(points) < 4:
            raise ValueError("empirical loss surface has fewer than four valid points")
        self._points = points
        self.c_values = tuple(sorted({key[0] for key in points}))
        self.eta_values = tuple(sorted({key[1] for key in points}))

    @staticmethod
    def _bracket(value: float, grid: Sequence[float]) -> Tuple[float, float]:
        index = bisect.bisect_left(grid, value)
        if index < len(grid) and math.isclose(
            grid[index], value, rel_tol=1e-12, abs_tol=1e-15
        ):
            return grid[index], grid[index]
        if index == 0 or index == len(grid):
            raise ValueError("requested local pair lies outside empirical surface")
        return grid[index - 1], grid[index]

    def evaluate(self, c_value: Real, eta_value: Real) -> Tuple[float, str]:
        c = _positive("C", c_value)
        eta = _positive("eta", eta_value)
        c0, c1 = self._bracket(c, self.c_values)
        e0, e1 = self._bracket(eta, self.eta_values)
        if c0 == c1 and e0 == e1:
            return self._points[(c0, e0)], "exact_saved_grid_point"

        def along_eta(corner_c: float) -> float:
            left = self._points[(corner_c, e0)]
            if e0 == e1:
                return left
            right = self._points[(corner_c, e1)]
            weight = (math.log(eta) - math.log(e0)) / (math.log(e1) - math.log(e0))
            return left + weight * (right - left)

        lower = along_eta(c0)
        if c0 == c1:
            return float(lower), "linear_log_eta_interpolation"
        upper = along_eta(c1)
        weight = (math.log(c) - math.log(c0)) / (math.log(c1) - math.log(c0))
        mode = "bilinear_log_C_log_eta_interpolation" if e0 != e1 else "linear_log_C_interpolation"
        return float(lower + weight * (upper - lower)), mode


def empirical_factorized_decision(
    surface: EmpiricalLossSurface,
    *,
    current_c: Real,
    current_eta: Real,
    c_factor: Real = 1.25,
    eta_factor: Real = 1.25,
    deadband: Real = 0.01,
    source: str = "non_private_empirical_one_step_loss",
) -> FactorizedDecision:
    """Create NON-PRIVATE local oracle labels from a saved loss surface."""

    if not isinstance(surface, EmpiricalLossSurface):
        raise TypeError("surface must be EmpiricalLossSurface")
    c0 = _positive("current_c", current_c)
    eta0 = _positive("current_eta", current_eta)
    cf = _positive("c_factor", c_factor)
    ef = _positive("eta_factor", eta_factor)
    if cf <= 1.0 or ef <= 1.0:
        raise ValueError("action factors must exceed one")
    band = _nonnegative("deadband", deadband)
    c_targets = {
        "decrease": c0 / cf,
        "hold": c0,
        "expand": c0 * cf,
    }
    eta_targets = {
        "decrease": eta0 / ef,
        "hold": eta0,
        "increase": eta0 * ef,
    }

    def row(c_action: CAction, eta_action: EtaAction) -> Dict[str, Any]:
        c_value = c_targets[c_action]
        eta_value = eta_targets[eta_action]
        loss, lookup = surface.evaluate(c_value, eta_value)
        return {
            "c_action": c_action,
            "eta_action": eta_action,
            "C": c_value,
            "eta": eta_value,
            "objective": loss,
            "lookup": lookup,
        }

    c_rows = tuple(row(action, "hold") for action in _C_ACTIONS)
    eta_rows = tuple(row("hold", action) for action in _ETA_ACTIONS)
    joint_rows = tuple(
        row(c_action, eta_action)
        for c_action in _C_ACTIONS
        for eta_action in _ETA_ACTIONS
    )
    c_choice = _select_explicit(
        "c_only", c_rows, current_c=c0, current_eta=eta0, deadband=band
    )
    eta_choice = _select_explicit(
        "eta_only", eta_rows, current_c=c0, current_eta=eta0, deadband=band
    )
    joint_choice = _select_explicit(
        "joint", joint_rows, current_c=c0, current_eta=eta0, deadband=band
    )
    return FactorizedDecision(
        valid=c_choice.valid and eta_choice.valid and joint_choice.valid,
        reason="ok",
        current_c=c0,
        current_eta=eta0,
        c_factor=cf,
        eta_factor=ef,
        anchor_kappa=None,
        c_only=c_choice,
        eta_only=eta_choice,
        joint=joint_choice,
        source=source,
    )


__all__ = [
    "CAction",
    "EmpiricalLossSurface",
    "EtaAction",
    "FactorizedDecision",
    "LocalChoice",
    "empirical_factorized_decision",
    "surrogate_factorized_decision",
]
