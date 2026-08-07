"""Conservative local actions and exploratory window updates for Signed SlaClip.

The current Signed-SlaClip release identifies clipped-moment information only
for candidate thresholds ``0 < C <= C_t``.  Consequently a local objective
that is still improving at the right boundary can justify the diagnostic
statement "the optimum may be right censored", but it cannot identify an
optimum above ``C_t``.  The ``expand`` action in this module is therefore an
explicit *exploration heuristic*: it widens the next release's observation
window after persistent evidence.  It is not an identified conclusion from
the current release.

This module is deliberately independent of trainers, mechanisms, privacy
accountants, and raw per-example scales.  A caller may feed it an objective
curve obtained by post-processing one joint Signed release.  Selecting the
next public control from that release is post-processing; obtaining extra
private releases merely to stabilize the decision is outside this module and
would require the corresponding privacy accounting.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import dataclass
from numbers import Real
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Union

import torch


LocalCAction = Literal["decrease", "hold", "expand"]
ObjectiveMode = Literal["min", "max"]

_ACTIONS = {"decrease", "hold", "expand"}
_MODES = {"min", "max"}
_STATE_VERSION = 1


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


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _one_dimensional_float_tensor(
    name: str,
    values: Union[Sequence[Real], torch.Tensor],
    *,
    allow_nonfinite: bool,
) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        tensor = values.detach()
        if not tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float64)
        else:
            tensor = tensor.to(dtype=torch.float64)
    else:
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError(f"{name} must be a one-dimensional sequence or tensor")
        try:
            tensor = torch.tensor(list(values), dtype=torch.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must contain real numbers") from exc
    if tensor.ndim != 1 or tensor.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector")
    if not allow_nonfinite and not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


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
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


@dataclass(frozen=True)
class LocalActionDecision:
    """One local three-state decision on an objective observed for ``C<=C_t``.

    ``signed_evidence`` is dimensionless: positive values support exploratory
    expansion, negative values support a decrease, and zero means hold.  An
    ``expand`` result says only that the finite candidate curve is improving at
    its observable right boundary.  It does not estimate an optimum above that
    boundary.
    """

    action: LocalCAction
    valid: bool
    reason: str
    current_c: float
    best_c: Optional[float]
    best_index: Optional[int]
    current_index: int
    objective_mode: ObjectiveMode
    normalized_improvement_over_current: Optional[float]
    normalized_boundary_gain: Optional[float]
    signed_evidence: float
    flat_objective: bool
    selected_at_right_boundary: bool
    valid_candidate_count: int
    deadband: float
    flat_tolerance: float
    expand_is_exploration_heuristic: bool

    def as_log_dict(self) -> Dict[str, Any]:
        result = _json_safe(
            {
                "action": self.action,
                "valid": self.valid,
                "reason": self.reason,
                "current_C": self.current_c,
                "best_visible_C": self.best_c,
                "best_index": self.best_index,
                "current_index": self.current_index,
                "objective_mode": self.objective_mode,
                "normalized_improvement_over_current": (
                    self.normalized_improvement_over_current
                ),
                "normalized_boundary_gain": self.normalized_boundary_gain,
                "signed_evidence": self.signed_evidence,
                "flat_objective": self.flat_objective,
                "selected_at_right_boundary": self.selected_at_right_boundary,
                "valid_candidate_count": self.valid_candidate_count,
                "deadband": self.deadband,
                "flat_tolerance": self.flat_tolerance,
                "expand_is_exploration_heuristic": (
                    self.expand_is_exploration_heuristic
                ),
                "identification_scope": "current release identifies only C<=C_t",
            }
        )
        json.dumps(result, allow_nan=False)
        return result


def _hold_decision(
    *,
    reason: str,
    current_c: float,
    current_index: int,
    mode: ObjectiveMode,
    valid: bool,
    best_c: Optional[float],
    best_index: Optional[int],
    improvement: Optional[float],
    boundary_gain: Optional[float],
    flat: bool,
    valid_count: int,
    deadband: float,
    flat_tolerance: float,
) -> LocalActionDecision:
    return LocalActionDecision(
        action="hold",
        valid=valid,
        reason=reason,
        current_c=current_c,
        best_c=best_c,
        best_index=best_index,
        current_index=current_index,
        objective_mode=mode,
        normalized_improvement_over_current=improvement,
        normalized_boundary_gain=boundary_gain,
        signed_evidence=0.0,
        flat_objective=flat,
        selected_at_right_boundary=best_index == current_index,
        valid_candidate_count=valid_count,
        deadband=deadband,
        flat_tolerance=flat_tolerance,
        expand_is_exploration_heuristic=False,
    )


def decide_local_c_action(
    candidate_c: Union[Sequence[Real], torch.Tensor],
    objective: Union[Sequence[Real], torch.Tensor],
    *,
    current_c: Real,
    objective_mode: ObjectiveMode = "min",
    valid_mask: Optional[Union[Sequence[bool], torch.Tensor]] = None,
    deadband: Real = 0.01,
    flat_tolerance: Real = 0.0,
) -> LocalActionDecision:
    """Choose ``decrease``, ``hold``, or exploratory ``expand`` locally.

    Parameters are a strictly increasing visible candidate grid ending at
    ``current_c`` and an objective with the same shape.  ``objective_mode`` is
    ``"min"`` for a loss or local quadratic objective and ``"max"`` for a
    utility score.  Non-finite objective entries are treated as invalid rather
    than clamped.

    The objective is normalized by ``max(abs(best), abs(current), tiny)`` so
    the deadband is dimensionless even when the physical objective is very
    small.  If the current pair is within the deadband of the visible optimum,
    the decision holds.  If the right boundary is the strict visible optimum,
    expansion additionally requires a one-sided improvement over the nearest
    valid candidate to its left.  That expansion is explicitly heuristic:
    the current release contains no information identifying ``C>C_t``.
    """

    candidates = _one_dimensional_float_tensor(
        "candidate_c", candidate_c, allow_nonfinite=False
    )
    values = _one_dimensional_float_tensor(
        "objective", objective, allow_nonfinite=True
    ).to(device=candidates.device)
    if values.shape != candidates.shape:
        raise ValueError("candidate_c and objective must have matching shapes")
    if bool((candidates <= 0.0).any().item()):
        raise ValueError("candidate_c values must be positive")
    if candidates.numel() > 1 and bool(
        (candidates[1:] <= candidates[:-1]).any().item()
    ):
        raise ValueError("candidate_c must be strictly increasing")
    if objective_mode not in _MODES:
        raise ValueError("objective_mode must be exactly 'min' or 'max'")
    mode: ObjectiveMode = objective_mode
    clip = _positive("current_c", current_c)
    band = _nonnegative("deadband", deadband)
    flat_limit = _nonnegative("flat_tolerance", flat_tolerance)

    dtype_epsilon = 64.0 * torch.finfo(candidates.dtype).eps
    current_match = torch.isclose(
        candidates,
        candidates.new_tensor(clip),
        rtol=dtype_epsilon,
        atol=dtype_epsilon * max(1.0, abs(clip)),
    )
    if int(current_match.sum().item()) != 1:
        raise ValueError("candidate_c must contain current_c exactly once")
    current_index = int(torch.nonzero(current_match, as_tuple=False)[0].item())
    if current_index != int(candidates.numel()) - 1:
        raise ValueError("current_c must be the right boundary of the visible grid")
    if bool((candidates > clip * (1.0 + dtype_epsilon)).any().item()):
        raise ValueError("local Signed action candidates must satisfy C <= C_t")

    finite = torch.isfinite(values)
    if valid_mask is not None:
        if isinstance(valid_mask, torch.Tensor):
            supplied_mask = valid_mask.detach()
        else:
            if isinstance(valid_mask, (str, bytes)) or not isinstance(
                valid_mask, Sequence
            ):
                raise TypeError("valid_mask must be a boolean sequence or tensor")
            supplied_mask = torch.tensor(list(valid_mask), dtype=torch.bool)
        if supplied_mask.ndim != 1 or supplied_mask.shape != candidates.shape:
            raise ValueError("valid_mask must match the candidate grid")
        if supplied_mask.dtype != torch.bool:
            raise TypeError("valid_mask must have boolean dtype")
        finite = finite & supplied_mask.to(device=finite.device)
    valid_count = int(finite.sum().item())
    if not bool(finite[current_index].item()):
        return _hold_decision(
            reason="invalid_current_objective",
            current_c=clip,
            current_index=current_index,
            mode=mode,
            valid=False,
            best_c=None,
            best_index=None,
            improvement=None,
            boundary_gain=None,
            flat=False,
            valid_count=valid_count,
            deadband=band,
            flat_tolerance=flat_limit,
        )
    valid_indices = torch.nonzero(finite, as_tuple=False).view(-1)
    if valid_indices.numel() < 2:
        return _hold_decision(
            reason="fewer_than_two_valid_candidates",
            current_c=clip,
            current_index=current_index,
            mode=mode,
            valid=False,
            best_c=clip,
            best_index=current_index,
            improvement=0.0,
            boundary_gain=None,
            flat=False,
            valid_count=valid_count,
            deadband=band,
            flat_tolerance=flat_limit,
        )

    valid_values = values[finite]
    minimum = float(valid_values.min().item())
    maximum = float(valid_values.max().item())
    range_scale = max(abs(minimum), abs(maximum), torch.finfo(torch.float64).tiny)
    relative_range = max(0.0, (maximum - minimum) / range_scale)
    flat = relative_range <= flat_limit

    target_value = minimum if mode == "min" else maximum
    optimum_mask = finite & torch.isclose(
        values,
        values.new_tensor(target_value),
        rtol=0.0,
        atol=0.0,
    )
    # Prefer the current boundary on an exact tie.  The subsequent deadband
    # then safely holds instead of turning a tie into an exploratory expansion.
    if bool(optimum_mask[current_index].item()):
        best_index = current_index
    else:
        best_index = int(torch.nonzero(optimum_mask, as_tuple=False)[0].item())
    best_c = float(candidates[best_index].item())
    best_value = float(values[best_index].item())
    current_value = float(values[current_index].item())
    objective_scale = max(
        abs(best_value), abs(current_value), torch.finfo(torch.float64).tiny
    )
    raw_improvement = (
        current_value - best_value
        if mode == "min"
        else best_value - current_value
    )
    improvement = max(0.0, raw_improvement / objective_scale)

    left_indices = valid_indices[valid_indices < current_index]
    left_index = int(left_indices[-1].item())
    left_value = float(values[left_index].item())
    boundary_scale = max(
        abs(current_value), abs(left_value), torch.finfo(torch.float64).tiny
    )
    raw_boundary_gain = (
        left_value - current_value
        if mode == "min"
        else current_value - left_value
    )
    boundary_gain = raw_boundary_gain / boundary_scale

    if flat:
        return _hold_decision(
            reason="flat_objective",
            current_c=clip,
            current_index=current_index,
            mode=mode,
            valid=True,
            best_c=best_c,
            best_index=best_index,
            improvement=improvement,
            boundary_gain=boundary_gain,
            flat=True,
            valid_count=valid_count,
            deadband=band,
            flat_tolerance=flat_limit,
        )

    if best_index == current_index:
        if boundary_gain <= band:
            return _hold_decision(
                reason="right_boundary_gain_within_deadband",
                current_c=clip,
                current_index=current_index,
                mode=mode,
                valid=True,
                best_c=best_c,
                best_index=best_index,
                improvement=improvement,
                boundary_gain=boundary_gain,
                flat=False,
                valid_count=valid_count,
                deadband=band,
                flat_tolerance=flat_limit,
            )
        return LocalActionDecision(
            action="expand",
            valid=True,
            reason="visible_objective_improves_at_right_boundary",
            current_c=clip,
            best_c=best_c,
            best_index=best_index,
            current_index=current_index,
            objective_mode=mode,
            normalized_improvement_over_current=0.0,
            normalized_boundary_gain=float(boundary_gain),
            signed_evidence=float(boundary_gain),
            flat_objective=False,
            selected_at_right_boundary=True,
            valid_candidate_count=valid_count,
            deadband=band,
            flat_tolerance=flat_limit,
            expand_is_exploration_heuristic=True,
        )

    if improvement <= band:
        return _hold_decision(
            reason="visible_improvement_within_deadband",
            current_c=clip,
            current_index=current_index,
            mode=mode,
            valid=True,
            best_c=best_c,
            best_index=best_index,
            improvement=improvement,
            boundary_gain=boundary_gain,
            flat=False,
            valid_count=valid_count,
            deadband=band,
            flat_tolerance=flat_limit,
        )
    return LocalActionDecision(
        action="decrease",
        valid=True,
        reason="lower_visible_threshold_improves_objective",
        current_c=clip,
        best_c=best_c,
        best_index=best_index,
        current_index=current_index,
        objective_mode=mode,
        normalized_improvement_over_current=float(improvement),
        normalized_boundary_gain=float(boundary_gain),
        signed_evidence=-float(improvement),
        flat_objective=False,
        selected_at_right_boundary=False,
        valid_candidate_count=valid_count,
        deadband=band,
        flat_tolerance=flat_limit,
        expand_is_exploration_heuristic=False,
    )


@dataclass(frozen=True)
class SignedCetaExpansionConfig:
    """Stabilization for persistent three-state threshold evidence.

    ``multiplicative_factor`` is applied symmetrically and in log space:
    expansion adds ``log(factor)`` and decrease subtracts it.  Expansion is an
    exploration policy for the next observation window, never an identified
    estimate of a threshold beyond the current window.
    """

    ema_rate: float = 0.2
    consecutive_patience: int = 3
    multiplicative_factor: float = 1.25
    min_c: float = 1e-6
    max_c: float = 1e12
    minimum_abs_ema_evidence: float = 0.0

    def __post_init__(self) -> None:
        rate = _positive("ema_rate", self.ema_rate)
        if rate > 1.0:
            raise ValueError("ema_rate must lie in (0, 1]")
        patience = _positive_integer(
            "consecutive_patience", self.consecutive_patience
        )
        factor = _positive("multiplicative_factor", self.multiplicative_factor)
        if factor <= 1.0:
            raise ValueError("multiplicative_factor must be greater than one")
        minimum = _positive("min_c", self.min_c)
        maximum = _positive("max_c", self.max_c)
        if maximum < minimum:
            raise ValueError("threshold bounds must satisfy min_c <= max_c")
        evidence = _nonnegative(
            "minimum_abs_ema_evidence", self.minimum_abs_ema_evidence
        )
        object.__setattr__(self, "ema_rate", rate)
        object.__setattr__(self, "consecutive_patience", patience)
        object.__setattr__(self, "multiplicative_factor", factor)
        object.__setattr__(self, "min_c", minimum)
        object.__setattr__(self, "max_c", maximum)
        object.__setattr__(self, "minimum_abs_ema_evidence", evidence)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "ema_rate": self.ema_rate,
            "consecutive_patience": self.consecutive_patience,
            "multiplicative_factor": self.multiplicative_factor,
            "min_c": self.min_c,
            "max_c": self.max_c,
            "minimum_abs_ema_evidence": self.minimum_abs_ema_evidence,
        }


@dataclass(frozen=True)
class ExpansionStep:
    """One state transition of :class:`SignedCetaExpansionController`."""

    step_index: int
    threshold_current: float
    threshold_next: float
    raw_action: LocalCAction
    ema_action: LocalCAction
    applied_action: LocalCAction
    raw_signed_evidence: float
    evidence_ema_before: Optional[float]
    evidence_ema_for_decision: Optional[float]
    evidence_ema_after: Optional[float]
    consecutive_hits_before: int
    consecutive_hits_for_step: int
    consecutive_hits_after: int
    update_applied: bool
    fallback: bool
    fallback_reason: Optional[str]
    at_min_c: bool
    at_max_c: bool
    expand_is_exploration_heuristic: bool

    def as_log_dict(self) -> Dict[str, Any]:
        result = _json_safe(
            {
                "step_index": self.step_index,
                "C_current": self.threshold_current,
                "C_next": self.threshold_next,
                "raw_action": self.raw_action,
                "ema_action": self.ema_action,
                "applied_action": self.applied_action,
                "raw_signed_evidence": self.raw_signed_evidence,
                "evidence_ema_before": self.evidence_ema_before,
                "evidence_ema_for_decision": self.evidence_ema_for_decision,
                "evidence_ema_after": self.evidence_ema_after,
                "consecutive_hits_before": self.consecutive_hits_before,
                "consecutive_hits_for_step": self.consecutive_hits_for_step,
                "consecutive_hits_after": self.consecutive_hits_after,
                "update_applied": self.update_applied,
                "fallback": self.fallback,
                "fallback_reason": self.fallback_reason,
                "at_min_C": self.at_min_c,
                "at_max_C": self.at_max_c,
                "expand_is_exploration_heuristic": (
                    self.expand_is_exploration_heuristic
                ),
                "expansion_claim": (
                    "exploratory next-window expansion; no identification above C_t"
                    if self.applied_action == "expand"
                    else None
                ),
            }
        )
        json.dumps(result, allow_nan=False)
        return result


class SignedCetaExpansionController:
    """Checkpointable EMA/patience filter with strict log-space C updates."""

    def __init__(self, config: SignedCetaExpansionConfig) -> None:
        if not isinstance(config, SignedCetaExpansionConfig):
            raise TypeError("config must be SignedCetaExpansionConfig")
        self.config = config
        self._step_count = 0
        self._update_count = 0
        self._evidence_ema: Optional[float] = None
        self._pending_action: LocalCAction = "hold"
        self._consecutive_hits = 0
        self._last_threshold: Optional[float] = None
        self._last_step: Optional[Dict[str, Any]] = None

    @staticmethod
    def _action_for_evidence(
        evidence: Optional[float], threshold: float
    ) -> LocalCAction:
        if evidence is None or abs(evidence) <= threshold:
            return "hold"
        return "expand" if evidence > 0.0 else "decrease"

    def _reset_filter(self) -> None:
        self._evidence_ema = None
        self._pending_action = "hold"
        self._consecutive_hits = 0

    def step(
        self, current_c: Real, decision: LocalActionDecision
    ) -> ExpansionStep:
        """Filter one local action and, after patience, update ``C`` by a factor.

        Invalid estimates, flat objectives, deadband holds, sign-inconsistent
        evidence, and non-finite evidence all hold safely.  A completed update
        resets the EMA because the next release describes a different window.
        """

        clip = _positive("current_c", current_c)
        if not self.config.min_c <= clip <= self.config.max_c:
            raise ValueError("current_c lies outside configured threshold bounds")
        if self._last_threshold is not None and not math.isclose(
            clip, self._last_threshold, rel_tol=1e-12, abs_tol=1e-14
        ):
            raise ValueError("current_c does not match the controller's pending threshold")
        if not isinstance(decision, LocalActionDecision):
            raise TypeError("decision must be a LocalActionDecision")
        if not math.isclose(
            decision.current_c, clip, rel_tol=1e-12, abs_tol=1e-14
        ):
            raise ValueError("decision.current_c does not match current_c")

        step_index = self._step_count
        ema_before = self._evidence_ema
        hits_before = self._consecutive_hits
        raw_action: LocalCAction = decision.action
        ema_for_decision: Optional[float] = None
        ema_action: LocalCAction = "hold"
        applied_action: LocalCAction = "hold"
        next_c = clip
        update_applied = False
        fallback = False
        fallback_reason: Optional[str] = None
        hits_for_step = 0

        evidence = float(decision.signed_evidence)
        expected_sign = {
            "decrease": -1,
            "hold": 0,
            "expand": 1,
        }[raw_action]
        invalid_evidence = not math.isfinite(evidence) or (
            expected_sign != 0
            and (evidence == 0.0 or int(math.copysign(1.0, evidence)) != expected_sign)
        )

        if not decision.valid:
            fallback = True
            fallback_reason = f"invalid_local_decision:{decision.reason}"
            self._reset_filter()
        elif decision.flat_objective:
            fallback_reason = "flat_objective_hold"
            self._reset_filter()
        elif raw_action == "hold":
            fallback_reason = decision.reason
            # Ordinary holds decay evidence toward zero, but break the required
            # consecutive run.  Invalid/flat cases above reset it completely.
            if self._evidence_ema is not None:
                self._evidence_ema = (
                    (1.0 - self.config.ema_rate) * self._evidence_ema
                )
                if abs(self._evidence_ema) <= torch.finfo(torch.float64).eps:
                    self._evidence_ema = None
            self._pending_action = "hold"
            self._consecutive_hits = 0
        elif invalid_evidence:
            fallback = True
            fallback_reason = "invalid_or_action_inconsistent_signed_evidence"
            self._reset_filter()
        else:
            self._evidence_ema = (
                evidence
                if self._evidence_ema is None
                else (1.0 - self.config.ema_rate) * self._evidence_ema
                + self.config.ema_rate * evidence
            )
            ema_for_decision = self._evidence_ema
            ema_action = self._action_for_evidence(
                self._evidence_ema, self.config.minimum_abs_ema_evidence
            )
            if ema_action != raw_action:
                fallback_reason = "ema_deadband_or_action_disagreement"
                self._pending_action = "hold"
                self._consecutive_hits = 0
            else:
                if self._pending_action == raw_action:
                    self._consecutive_hits += 1
                else:
                    self._pending_action = raw_action
                    self._consecutive_hits = 1
                hits_for_step = self._consecutive_hits
                if self._consecutive_hits >= self.config.consecutive_patience:
                    direction = 1.0 if raw_action == "expand" else -1.0
                    proposed_log = math.log(clip) + direction * math.log(
                        self.config.multiplicative_factor
                    )
                    bounded_log = min(
                        math.log(self.config.max_c),
                        max(math.log(self.config.min_c), proposed_log),
                    )
                    next_c = math.exp(bounded_log)
                    next_c = max(self.config.min_c, min(self.config.max_c, next_c))
                    update_applied = not math.isclose(
                        next_c, clip, rel_tol=1e-15, abs_tol=0.0
                    )
                    if update_applied:
                        applied_action = raw_action
                        self._update_count += 1
                    else:
                        fallback_reason = (
                            "threshold_at_upper_bound"
                            if raw_action == "expand"
                            else "threshold_at_lower_bound"
                        )
                    self._reset_filter()

        ema_after = self._evidence_ema
        hits_after = self._consecutive_hits
        self._step_count += 1
        self._last_threshold = float(next_c)
        result = ExpansionStep(
            step_index=step_index,
            threshold_current=clip,
            threshold_next=float(next_c),
            raw_action=raw_action,
            ema_action=ema_action,
            applied_action=applied_action,
            raw_signed_evidence=(evidence if math.isfinite(evidence) else 0.0),
            evidence_ema_before=ema_before,
            evidence_ema_for_decision=ema_for_decision,
            evidence_ema_after=ema_after,
            consecutive_hits_before=hits_before,
            consecutive_hits_for_step=hits_for_step,
            consecutive_hits_after=hits_after,
            update_applied=update_applied,
            fallback=fallback,
            fallback_reason=fallback_reason,
            at_min_c=math.isclose(
                next_c, self.config.min_c, rel_tol=1e-12, abs_tol=1e-14
            ),
            at_max_c=math.isclose(
                next_c, self.config.max_c, rel_tol=1e-12, abs_tol=1e-14
            ),
            expand_is_exploration_heuristic=applied_action == "expand",
        )
        self._last_step = result.as_log_dict()
        return result

    def state_dict(self) -> Dict[str, Any]:
        state = _json_safe(
            {
                "version": _STATE_VERSION,
                "config": self.config.state_dict(),
                "step_count": self._step_count,
                "update_count": self._update_count,
                "evidence_ema": self._evidence_ema,
                "pending_action": self._pending_action,
                "consecutive_hits": self._consecutive_hits,
                "last_threshold": self._last_threshold,
                "last_step": copy.deepcopy(self._last_step),
            }
        )
        json.dumps(state, allow_nan=False)
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("controller state must be a mapping")
        if state.get("version") != _STATE_VERSION:
            raise ValueError("unsupported Signed C/eta expansion state version")
        saved_config = state.get("config")
        if not isinstance(saved_config, Mapping) or dict(saved_config) != self.config.state_dict():
            raise ValueError("Signed C/eta expansion configuration mismatch")
        step_count = state.get("step_count")
        update_count = state.get("update_count")
        hits = state.get("consecutive_hits")
        for name, value in (
            ("step_count", step_count),
            ("update_count", update_count),
            ("consecutive_hits", hits),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid {name} in controller state")
        if update_count > step_count:
            raise ValueError("update_count cannot exceed step_count")
        if hits >= self.config.consecutive_patience:
            raise ValueError("saved consecutive_hits must be below patience")
        pending = state.get("pending_action")
        if pending not in _ACTIONS:
            raise ValueError("invalid pending_action in controller state")
        if (hits == 0) != (pending == "hold"):
            raise ValueError("pending_action and consecutive_hits disagree")
        evidence_value = state.get("evidence_ema")
        evidence = (
            None
            if evidence_value is None
            else _finite("state evidence_ema", evidence_value)
        )
        if hits > 0 and evidence is None:
            raise ValueError("pending evidence run lacks evidence_ema")
        if pending == "expand" and evidence is not None and evidence <= 0.0:
            raise ValueError("expand pending action requires positive evidence EMA")
        if pending == "decrease" and evidence is not None and evidence >= 0.0:
            raise ValueError("decrease pending action requires negative evidence EMA")
        last_value = state.get("last_threshold")
        last_threshold = (
            None
            if last_value is None
            else _positive("state last_threshold", last_value)
        )
        if step_count == 0 and last_threshold is not None:
            raise ValueError("zero-step state must not contain last_threshold")
        if step_count > 0 and last_threshold is None:
            raise ValueError("nonzero-step state must contain last_threshold")
        if last_threshold is not None and not (
            self.config.min_c <= last_threshold <= self.config.max_c
        ):
            raise ValueError("saved last_threshold lies outside configured bounds")
        last_step = state.get("last_step")
        if step_count == 0 and last_step is not None:
            raise ValueError("zero-step state must not contain last_step")
        if step_count > 0:
            if not isinstance(last_step, Mapping):
                raise ValueError("nonzero-step state must contain last_step")
            json.dumps(last_step, allow_nan=False)
            if last_step.get("step_index") != step_count - 1:
                raise ValueError("last_step index does not match step_count")
        self._step_count = step_count
        self._update_count = update_count
        self._evidence_ema = evidence
        self._pending_action = pending
        self._consecutive_hits = hits
        self._last_threshold = last_threshold
        self._last_step = copy.deepcopy(last_step)


@dataclass(frozen=True)
class EtaCTrustProjection:
    """Result of preserving target C while projecting eta*C in log space."""

    current_c: float
    current_eta: float
    target_c: float
    target_eta: float
    projected_c: float
    projected_eta: float
    maximum_abs_log_product_change: float
    target_log_product_change: float
    projected_log_product_change: float
    active: bool

    def as_log_dict(self) -> Dict[str, Any]:
        result = _json_safe(
            {
                "current_C": self.current_c,
                "current_eta": self.current_eta,
                "target_C": self.target_c,
                "target_eta": self.target_eta,
                "projected_C": self.projected_c,
                "projected_eta": self.projected_eta,
                "maximum_abs_log_eta_C_change": (
                    self.maximum_abs_log_product_change
                ),
                "target_log_eta_C_change": self.target_log_product_change,
                "projected_log_eta_C_change": self.projected_log_product_change,
                "active": self.active,
                "projection_policy": "preserve_target_C_and_project_eta",
            }
        )
        json.dumps(result, allow_nan=False)
        return result


def project_eta_c_log_trust_region(
    *,
    current_c: Real,
    current_eta: Real,
    target_c: Real,
    target_eta: Real,
    maximum_abs_log_product_change: Real,
    eta_min: Optional[Real] = None,
    eta_max: Optional[Real] = None,
) -> EtaCTrustProjection:
    """Project a proposed pair onto ``|Delta log(eta*C)| <= radius``.

    The clipping-threshold target is preserved and only ``eta`` is changed.
    This is useful when exploratory window movement is the primary action and
    the parameter-space Gaussian noise scale ``eta*sigma*C/B0`` should not jump
    abruptly.  All four controls must be strictly positive; a zero-learning-
    rate arm needs a separate, explicitly non-logarithmic policy.

    Optional eta bounds are intersected with the trust-region interval.  An
    empty intersection raises instead of silently returning a pair that
    violates the requested trust region.
    """

    c0 = _positive("current_c", current_c)
    eta0 = _positive("current_eta", current_eta)
    c1 = _positive("target_c", target_c)
    eta1 = _positive("target_eta", target_eta)
    radius = _nonnegative(
        "maximum_abs_log_product_change", maximum_abs_log_product_change
    )
    lower_eta = None if eta_min is None else _positive("eta_min", eta_min)
    upper_eta = None if eta_max is None else _positive("eta_max", eta_max)
    if lower_eta is not None and upper_eta is not None and upper_eta < lower_eta:
        raise ValueError("eta bounds must satisfy eta_min <= eta_max")

    current_log_product = math.log(c0) + math.log(eta0)
    target_log_product = math.log(c1) + math.log(eta1)
    target_change = target_log_product - current_log_product
    projected_change = max(-radius, min(radius, target_change))
    projected_log_product = current_log_product + projected_change

    allowed_log_eta_lower = projected_log_product - math.log(c1)
    allowed_log_eta_upper = allowed_log_eta_lower
    if lower_eta is not None and allowed_log_eta_lower < math.log(lower_eta):
        raise ValueError("eta_min makes the eta*C trust region infeasible at target_c")
    if upper_eta is not None and allowed_log_eta_upper > math.log(upper_eta):
        raise ValueError("eta_max makes the eta*C trust region infeasible at target_c")
    if allowed_log_eta_lower > math.log(sys.float_info.max):
        raise OverflowError("projected eta exceeds the finite float range")
    if allowed_log_eta_lower < math.log(sys.float_info.min):
        raise FloatingPointError("projected eta is below the normal float range")
    projected_eta = math.exp(allowed_log_eta_lower)
    actual_change = math.log(c1) + math.log(projected_eta) - current_log_product
    tolerance = 64.0 * sys.float_info.epsilon * max(1.0, radius)
    if abs(actual_change) > radius + tolerance:
        raise FloatingPointError("eta*C trust projection violated its log radius")
    active = not math.isclose(
        projected_eta, eta1, rel_tol=1e-12, abs_tol=0.0
    )
    return EtaCTrustProjection(
        current_c=c0,
        current_eta=eta0,
        target_c=c1,
        target_eta=eta1,
        projected_c=c1,
        projected_eta=float(projected_eta),
        maximum_abs_log_product_change=radius,
        target_log_product_change=float(target_change),
        projected_log_product_change=float(actual_change),
        active=active,
    )


__all__ = [
    "EtaCTrustProjection",
    "ExpansionStep",
    "LocalActionDecision",
    "LocalCAction",
    "ObjectiveMode",
    "SignedCetaExpansionConfig",
    "SignedCetaExpansionController",
    "decide_local_c_action",
    "project_eta_c_log_trust_region",
]
