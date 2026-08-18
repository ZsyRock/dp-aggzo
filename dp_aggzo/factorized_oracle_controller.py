"""NON-PRIVATE strict-lag-one factorized ``(C, eta)`` oracle controller.

This module turns the frozen-state selector in :mod:`factorized_local_action`
into a deliberately small online research controller.  At source step ``t``
it observes the unreleased scalar per-example DP-ZO coefficients, evaluates
the *fixed realised minibatch* local surrogate at ``C_t / c_factor`` and
``C_t``, and installs the selected action only for step ``t + 1``.

The controller is an owner-only oracle diagnostic.  Its data-dependent
threshold and learning-rate choices are based on raw private coefficients and
therefore invalidate a differential-privacy claim, even though the underlying
Gaussian release and nominal accountant continue to run for diagnostics.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from .factorized_local_action import FactorizedDecision, LocalChoice, surrogate_factorized_decision
from .oracle_ceta_controller import CetaControl, CetaControllerConfig
from .signed_oracle_feasibility import raw_exact_empirical_b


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
class FactorizedOracleConfig:
    """Local-action settings layered on the existing controller envelope.

    ``c_factor`` and ``eta_factor`` are multiplicative action sizes.  The raw
    oracle evaluates the same factorized action families as the frozen audit;
    ``deadband`` is the dimensionless minimum normalized improvement needed to
    leave the hold action.  The anchor tolerance applies to the aggregate
    clipped first moment in the repository's ``sum / B0`` update units.
    """

    c_factor: float = 1.25
    eta_factor: float = 2.0
    deadband: float = 0.01
    anchor_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        c_factor = _positive("c_factor", self.c_factor)
        eta_factor = _positive("eta_factor", self.eta_factor)
        deadband = _nonnegative("deadband", self.deadband)
        anchor = _nonnegative("anchor_tolerance", self.anchor_tolerance)
        if c_factor <= 1.0 or eta_factor <= 1.0:
            raise ValueError("factorized action factors must exceed one")
        if deadband > 1.0:
            raise ValueError("deadband must not exceed one")
        object.__setattr__(self, "c_factor", c_factor)
        object.__setattr__(self, "eta_factor", eta_factor)
        object.__setattr__(self, "deadband", deadband)
        object.__setattr__(self, "anchor_tolerance", anchor)

    def state_dict(self) -> Dict[str, float]:
        return {
            "c_factor": self.c_factor,
            "eta_factor": self.eta_factor,
            "deadband": self.deadband,
            "anchor_tolerance": self.anchor_tolerance,
        }


@dataclass(frozen=True)
class FactorizedOracleObservation:
    """One factorized local decision and the control applied one step later."""

    source_step: int
    target_step: int
    used_control: CetaControl
    requested_control: CetaControl
    target_control: CetaControl
    realized_batch_size: int
    expected_batch_size: Optional[float]
    sampling_probability: Optional[float]
    noise_multiplier: Optional[float]
    decision: Optional[FactorizedDecision]
    decision_source: str
    mode: str
    selected_family: str
    selected_choice: Optional[LocalChoice]
    moment_curves: Optional[Mapping[str, Any]]
    fallback: bool
    fallback_reason: Optional[str]
    scheduled_hold: bool
    scheduled_hold_reason: Optional[str]
    stabilization: Mapping[str, Any]
    empty_batch: bool

    def as_log_dict(self) -> Dict[str, Any]:
        result = _json_safe(
            {
                "schema_version": 1,
                "privacy_classification": (
                    "RELEASE_ONLY_SIGNED_FACTORIZED_LIVE_DECISION"
                    if self.decision_source.startswith("single_actual_noisy_signed")
                    else "NON_PRIVATE_RAW_SCALE_FACTORIZED_ORACLE_INVALIDATES_DP_CLAIM"
                ),
                "causal_semantics": (
                    "source_step_t_decision_selects_only_target_step_t_plus_1"
                ),
                "decision_source": self.decision_source,
                "selection_policy": "factorized_local",
                "objective_scope": "conditional_fixed_realized_minibatch",
                "objective_formula": (
                    "J(C,eta)=-kappa*A(C)*eta+0.5*Q_fixed(C)*eta^2; "
                    "Q_fixed=A(C)^2+(sigma*C/B0)^2"
                ),
                "source_step": self.source_step,
                "target_step": self.target_step,
                "used_control": self.used_control.as_log_dict(),
                "requested_control": self.requested_control.as_log_dict(),
                "target_control": self.target_control.as_log_dict(),
                "realized_batch_size": self.realized_batch_size,
                "expected_batch_size_B0": self.expected_batch_size,
                "sampling_probability_q_logged_not_in_fixed_batch_Q": (
                    self.sampling_probability
                ),
                "noise_multiplier": self.noise_multiplier,
                "mode": self.mode,
                "selected_family": self.selected_family,
                "selected_choice": (
                    None
                    if self.selected_choice is None
                    else self.selected_choice.as_log_dict()
                ),
                "factorized_decision": (
                    None if self.decision is None else self.decision.as_log_dict()
                ),
                "moment_curves": self.moment_curves,
                "fallback": self.fallback,
                "fallback_reason": self.fallback_reason,
                "scheduled_hold": self.scheduled_hold,
                "scheduled_hold_reason": self.scheduled_hold_reason,
                "stabilization": self.stabilization,
                "empty_batch": self.empty_batch,
                "expansion_semantics": (
                    "exploration_from_improving_left_boundary_only; moments do not "
                    "identify C>C_t"
                ),
            }
        )
        json.dumps(result, allow_nan=False)
        return result


def _stabilize_positive(
    current: float,
    requested: float,
    *,
    minimum: float,
    maximum: float,
    log_ema_rate: float,
    max_relative_change: Optional[float],
) -> Tuple[float, Dict[str, Any]]:
    projected = max(minimum, min(maximum, requested))
    value = math.exp(
        (1.0 - log_ema_rate) * math.log(current)
        + log_ema_rate * math.log(projected)
    )
    before_relative_limit = value
    if max_relative_change is not None:
        factor = 1.0 + max_relative_change
        value = max(current / factor, min(current * factor, value))
    value = max(minimum, min(maximum, value))
    return float(value), {
        "requested": requested,
        "bounded_request": projected,
        "after_log_ema": before_relative_limit,
        "applied": float(value),
        "bound_active": not math.isclose(
            projected, requested, rel_tol=1e-12, abs_tol=1e-15
        ),
        "ema_active": not math.isclose(
            before_relative_limit, projected, rel_tol=1e-12, abs_tol=1e-15
        ),
        "relative_limit_active": not math.isclose(
            value, before_relative_limit, rel_tol=1e-12, abs_tol=1e-15
        ),
    }


class FactorizedOracleCetaController:
    """Checkpointable raw-scale factorized controller with strict lag one."""

    def __init__(
        self,
        config: CetaControllerConfig,
        factorized_config: FactorizedOracleConfig,
    ) -> None:
        if not isinstance(config, CetaControllerConfig):
            raise TypeError("config must be CetaControllerConfig")
        if not isinstance(factorized_config, FactorizedOracleConfig):
            raise TypeError("factorized_config must be FactorizedOracleConfig")
        self.config = config
        self.factorized_config = factorized_config
        self._next_step = 0
        self._current_c = config.initial_c
        self._current_eta = config.initial_eta
        self._schedule_origin_step = 0
        self._observation_count = 0
        self._fallback_count = 0
        self._last_observation: Optional[Dict[str, Any]] = None

    @property
    def next_step(self) -> int:
        return self._next_step

    def control_for_step(self, step: int) -> CetaControl:
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("step must be an integer")
        if step != self._next_step:
            raise ValueError(
                f"controller expects step {self._next_step}, received step {step}"
            )
        return CetaControl(step, self._current_c, self._current_eta)

    def reset_control_at_step(self, step: int) -> Tuple[CetaControl, CetaControl]:
        """Discard the pending pair and reinstall the configured anchor.

        This period-lifecycle operation is neither an observation nor an
        emergency fallback.  It preserves global lag-one step labels while
        restarting warm-up/update scheduling at local period step zero.
        """

        discarded = self.control_for_step(step)
        self._current_c = self.config.initial_c
        self._current_eta = self.config.initial_eta
        self._schedule_origin_step = step
        return discarded, self.control_for_step(step)

    def _scheduled_update_for_target(self, target_step: int) -> Tuple[bool, Optional[str]]:
        local_target_step = target_step - self._schedule_origin_step
        if local_target_step < self.config.warmup_steps:
            return False, "warmup"
        if (
            local_target_step - self.config.warmup_steps
        ) % self.config.update_frequency:
            return False, "update_frequency"
        return True, None

    def _choice(self, decision: FactorizedDecision) -> LocalChoice:
        if self.config.mode == "c_only":
            return decision.c_only
        if self.config.mode == "eta_only":
            return decision.eta_only
        # Fixed mode computes the same joint counterfactual as its paired arm.
        return decision.joint

    def _advance(
        self, observation: FactorizedOracleObservation
    ) -> FactorizedOracleObservation:
        if observation.source_step != self._next_step:
            raise RuntimeError("observation source step does not match controller")
        if observation.target_step != self._next_step + 1:
            raise RuntimeError("observation target is not strictly lag-one")
        self._current_c = float(observation.target_control.clipping_threshold)
        self._current_eta = float(observation.target_control.learning_rate)
        self._next_step += 1
        self._observation_count += 1
        if observation.fallback:
            self._fallback_count += 1
        self._last_observation = observation.as_log_dict()
        return observation

    def _apply_requested(
        self,
        used: CetaControl,
        requested: CetaControl,
    ) -> Tuple[CetaControl, Dict[str, Any]]:
        c_value, c_log = _stabilize_positive(
            used.clipping_threshold,
            requested.clipping_threshold,
            minimum=self.config.c_min,
            maximum=self.config.c_max,
            log_ema_rate=self.config.c_log_ema_rate,
            max_relative_change=self.config.c_max_relative_change,
        )
        eta_value, eta_log = _stabilize_positive(
            used.learning_rate,
            requested.learning_rate,
            minimum=max(self.config.eta_min, torch.finfo(torch.float64).tiny),
            maximum=self.config.eta_max,
            log_ema_rate=self.config.eta_log_ema_rate,
            max_relative_change=self.config.eta_max_relative_change,
        )
        if self.config.mode == "c_only":
            eta_value = used.learning_rate
            eta_log["applied"] = eta_value
            eta_log["forced_hold_by_mode"] = True
        if self.config.mode == "eta_only":
            c_value = used.clipping_threshold
            c_log["applied"] = c_value
            c_log["forced_hold_by_mode"] = True
        return CetaControl(requested.step, c_value, eta_value), {
            "C": c_log,
            "eta": eta_log,
        }

    def observe(
        self,
        step: int,
        scales: torch.Tensor,
        *,
        expected_batch_size: float,
        sampling_probability: float,
        noise_multiplier: float,
    ) -> FactorizedOracleObservation:
        """Observe raw scalar coefficients and install only step ``t+1``."""

        used = self.control_for_step(step)
        batch0 = _positive("expected_batch_size", expected_batch_size)
        probability = _finite("sampling_probability", sampling_probability)
        if not 0.0 < probability <= 1.0:
            raise ValueError("sampling_probability must lie in (0, 1]")
        sigma = _nonnegative("noise_multiplier", noise_multiplier)
        if not isinstance(scales, torch.Tensor):
            raise TypeError("scales must be a torch.Tensor")
        if scales.ndim != 1:
            raise ValueError("scales must be one-dimensional")
        if scales.numel() == 0:
            return self._observe_invalid(
                step,
                used,
                reason="empty_poisson_batch",
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
                empty_batch=True,
            )
        if not scales.is_floating_point():
            raise TypeError("scales must use a floating dtype")
        if not bool(torch.isfinite(scales).all().item()):
            return self._observe_invalid(
                step,
                used,
                reason="non_finite_raw_scales",
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
                realized_batch_size=int(scales.numel()),
            )

        work = scales.detach().to(dtype=torch.float64)
        candidates = work.new_tensor(
            [
                used.clipping_threshold / self.factorized_config.c_factor,
                used.clipping_threshold,
            ]
        )
        exact = raw_exact_empirical_b(
            work,
            candidates,
            expected_batch_size=batch0,
            noise_multiplier=sigma,
            tolerance=self.config.denominator_tolerance,
        )
        objectives = exact.objectives
        decision = surrogate_factorized_decision(
            objectives.candidates,
            objectives.aggregate_mean_b0,
            objectives.q_fixed,
            current_c=used.clipping_threshold,
            current_eta=used.learning_rate,
            c_factor=self.factorized_config.c_factor,
            eta_factor=self.factorized_config.eta_factor,
            valid_mask=objectives.valid_fixed,
            deadband=self.factorized_config.deadband,
            anchor_tolerance=self.factorized_config.anchor_tolerance,
            source="raw_exact_fixed_realized_batch_sum_over_B0",
        )
        return self.observe_decision(
            step,
            decision,
            realized_batch_size=int(work.numel()),
            expected_batch_size=batch0,
            sampling_probability=probability,
            noise_multiplier=sigma,
            moment_curves={
                "semantics": "raw_exact_fixed_realized_batch_sum_over_B0",
                "candidates": objectives.candidates,
                "aggregate_first_moment_A": objectives.aggregate_mean_b0,
                "aggregate_first_moment_square": objectives.aggregate_mean_square,
                "gaussian_noise_variance": objectives.noise_variance,
                "Q_fixed": objectives.q_fixed,
                "valid": objectives.valid_fixed,
                "realized_batch_size": int(work.numel()),
                "expected_batch_size_B0": batch0,
            },
            decision_source="raw_exact_fixed_realized_batch_sum_over_B0",
        )

    def observe_decision(
        self,
        step: int,
        decision: FactorizedDecision,
        *,
        realized_batch_size: int,
        expected_batch_size: float,
        sampling_probability: float,
        noise_multiplier: float,
        moment_curves: Mapping[str, Any],
        decision_source: str,
    ) -> FactorizedOracleObservation:
        """Install a lag-one action from an already reconstructed decision.

        This path lets the actual noisy Signed joint release drive the same
        stabilization and lifecycle used by the raw oracle.  The caller must
        supply a decision computed for the controller's current ``(C, eta)``.
        """

        used = self.control_for_step(step)
        if not isinstance(decision, FactorizedDecision):
            raise TypeError("decision must be a FactorizedDecision")
        if not isinstance(decision_source, str) or not decision_source.strip():
            raise ValueError("decision_source must be nonempty")
        if isinstance(realized_batch_size, bool) or realized_batch_size < 0:
            raise ValueError("realized_batch_size must be non-negative")
        batch0 = _positive("expected_batch_size", expected_batch_size)
        probability = _finite("sampling_probability", sampling_probability)
        if not 0.0 < probability <= 1.0:
            raise ValueError("sampling_probability must lie in (0, 1]")
        sigma = _nonnegative("noise_multiplier", noise_multiplier)
        if not isinstance(moment_curves, Mapping):
            raise TypeError("moment_curves must be a mapping")
        choice = self._choice(decision)
        update_allowed, hold_reason = self._scheduled_update_for_target(step + 1)
        fallback = not choice.valid
        fallback_reason = None if choice.valid else choice.reason
        if self.config.mode == "fixed":
            requested = CetaControl(
                step + 1, self.config.initial_c, self.config.initial_eta
            )
            target = requested
            scheduled_hold = True
            hold_reason = "fixed_mode"
            stabilization: Dict[str, Any] = {
                "applied": False,
                "reason": "fixed_mode",
            }
        elif fallback or not update_allowed:
            requested = CetaControl(
                step + 1, used.clipping_threshold, used.learning_rate
            )
            target = requested
            scheduled_hold = True
            if fallback:
                hold_reason = "invalid_factorized_decision"
            stabilization = {
                "applied": False,
                "reason": hold_reason,
            }
        else:
            requested = CetaControl(step + 1, choice.target_c, choice.target_eta)
            target, stabilization = self._apply_requested(used, requested)
            stabilization["applied"] = True
            scheduled_hold = False
            hold_reason = None

        observation = FactorizedOracleObservation(
            source_step=step,
            target_step=step + 1,
            used_control=used,
            requested_control=requested,
            target_control=target,
            realized_batch_size=int(realized_batch_size),
            expected_batch_size=batch0,
            sampling_probability=probability,
            noise_multiplier=sigma,
            decision=decision,
            decision_source=decision_source,
            mode=self.config.mode,
            selected_family=("joint" if self.config.mode == "fixed" else self.config.mode),
            selected_choice=choice,
            moment_curves=moment_curves,
            fallback=fallback,
            fallback_reason=fallback_reason,
            scheduled_hold=scheduled_hold,
            scheduled_hold_reason=hold_reason if scheduled_hold else None,
            stabilization=stabilization,
            empty_batch=False,
        )
        return self._advance(observation)

    def _observe_invalid(
        self,
        step: int,
        used: CetaControl,
        *,
        reason: str,
        expected_batch_size: Optional[float] = None,
        sampling_probability: Optional[float] = None,
        noise_multiplier: Optional[float] = None,
        realized_batch_size: int = 0,
        empty_batch: bool = False,
    ) -> FactorizedOracleObservation:
        requested = CetaControl(step + 1, used.clipping_threshold, used.learning_rate)
        observation = FactorizedOracleObservation(
            source_step=step,
            target_step=step + 1,
            used_control=used,
            requested_control=requested,
            target_control=requested,
            realized_batch_size=realized_batch_size,
            expected_batch_size=expected_batch_size,
            sampling_probability=sampling_probability,
            noise_multiplier=noise_multiplier,
            decision=None,
            decision_source=reason,
            mode=self.config.mode,
            selected_family=("joint" if self.config.mode == "fixed" else self.config.mode),
            selected_choice=None,
            moment_curves=None,
            fallback=True,
            fallback_reason=reason,
            scheduled_hold=True,
            scheduled_hold_reason=reason,
            stabilization={"applied": False, "reason": reason},
            empty_batch=empty_batch,
        )
        return self._advance(observation)

    def observe_empty(
        self, step: int, reason: str = "empty_poisson_batch"
    ) -> FactorizedOracleObservation:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("empty-batch reason must be a nonempty string")
        return self._observe_invalid(
            step,
            self.control_for_step(step),
            reason=reason,
            empty_batch=True,
        )

    def observe_unavailable(
        self,
        step: int,
        reason: str = "signed_moments_unavailable_by_design",
    ) -> FactorizedOracleObservation:
        """Advance with a public hold when a step has no scalar Signed sketch."""

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("unavailable-observation reason must be nonempty")
        return self._observe_invalid(
            step,
            self.control_for_step(step),
            reason=reason,
            empty_batch=False,
        )

    def state_dict(self) -> Dict[str, Any]:
        state = _json_safe(
            {
                "version": _STATE_VERSION,
                "selection_policy": "factorized_local",
                "controller_config": self.config.state_dict(),
                "factorized_config": self.factorized_config.state_dict(),
                "next_step": self._next_step,
                "schedule_origin_step": self._schedule_origin_step,
                "pending_control": {
                    "step": self._next_step,
                    "C": self._current_c,
                    "eta": self._current_eta,
                },
                "observation_count": self._observation_count,
                "fallback_count": self._fallback_count,
                "last_observation": copy.deepcopy(self._last_observation),
            }
        )
        json.dumps(state, allow_nan=False)
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("controller state must be a mapping")
        if state.get("version") != _STATE_VERSION:
            raise ValueError("unsupported factorized oracle controller state version")
        if state.get("selection_policy") != "factorized_local":
            raise ValueError("factorized controller state has the wrong policy")
        if state.get("controller_config") != self.config.state_dict():
            raise ValueError("factorized controller envelope configuration mismatch")
        if state.get("factorized_config") != self.factorized_config.state_dict():
            raise ValueError("factorized local-action configuration mismatch")
        next_step = state.get("next_step")
        schedule_origin_step = state.get("schedule_origin_step", 0)
        observations = state.get("observation_count")
        fallbacks = state.get("fallback_count")
        if (
            isinstance(next_step, bool)
            or not isinstance(next_step, int)
            or next_step < 0
            or isinstance(schedule_origin_step, bool)
            or not isinstance(schedule_origin_step, int)
            or not 0 <= schedule_origin_step <= next_step
            or isinstance(observations, bool)
            or not isinstance(observations, int)
            or observations != next_step
            or isinstance(fallbacks, bool)
            or not isinstance(fallbacks, int)
            or not 0 <= fallbacks <= observations
        ):
            raise ValueError("invalid factorized controller counters")
        pending = state.get("pending_control")
        if not isinstance(pending, Mapping) or pending.get("step") != next_step:
            raise ValueError("state lacks the expected pending control")
        current_c = _positive("pending_control.C", pending.get("C"))
        current_eta = _positive("pending_control.eta", pending.get("eta"))
        if not self.config.c_min <= current_c <= self.config.c_max:
            raise ValueError("pending C lies outside configured bounds")
        if not self.config.eta_min <= current_eta <= self.config.eta_max:
            raise ValueError("pending eta lies outside configured bounds")
        if self.config.mode == "fixed" and (
            current_c != self.config.initial_c
            or current_eta != self.config.initial_eta
        ):
            raise ValueError("fixed-mode pending control differs from initial pair")
        if self.config.mode == "c_only" and current_eta != self.config.initial_eta:
            raise ValueError("C-only pending eta differs from initial eta")
        if self.config.mode == "eta_only" and current_c != self.config.initial_c:
            raise ValueError("eta-only pending C differs from initial C")
        last = state.get("last_observation")
        if last is None and next_step:
            raise ValueError("nonzero controller state lacks last observation")
        if last is not None:
            if not isinstance(last, Mapping) or last.get("target_step") != next_step:
                raise ValueError("last observation target does not match next_step")
            json.dumps(last, allow_nan=False)
        self._next_step = next_step
        self._schedule_origin_step = schedule_origin_step
        self._current_c = current_c
        self._current_eta = current_eta
        self._observation_count = observations
        self._fallback_count = fallbacks
        self._last_observation = None if last is None else copy.deepcopy(dict(last))


__all__ = [
    "FactorizedOracleCetaController",
    "FactorizedOracleConfig",
    "FactorizedOracleObservation",
]
