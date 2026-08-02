#!/usr/bin/env python3
"""Audit paired NON-PRIVATE oracle C--eta trajectories.

The analyzer consumes the append-only mechanism ledgers produced by the
``fixed``, ``joint``, and optional ``c_only``/``eta_only`` oracle lanes.  The
eta-only mode is a component-attribution ablation: it holds C while applying
the eta component of the joint proposal; it is not a separately derived
fixed-C optimum.  The analyzer intentionally
fails on an incomplete or ambiguous schema: a missing per-step loss or
selection must not be silently turned into zero or dropped from a denominator.

The fair Signed-vs-raw reference is ``raw_common_visible`` because it uses the
same C<=C_t candidate window, public ``B0`` normalization, and current-sampling
variance debiasing as the primary Signed reconstructions.  The primary noisy
Signed comparison is the analytically debiased *raw affine* release.  The
nonlinear PAVA-projected release uses a naive squared first moment and is
reported only as a sensitivity analysis.  The unrestricted raw oracle is
retained as a separate diagnostic and is never substituted for the
common-domain reference.

All inputs and outputs are owner-only NON-PRIVATE research artifacts.  Raw
per-example scales may be present in the input ledger but are never copied to
the analyzer outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence


PRIVACY_CLASSIFICATION = (
    "NON_PRIVATE_ORACLE_CETA_ANALYSIS_INVALIDATES_DIFFERENTIAL_PRIVACY_CLAIM"
)
RAW_ORACLE_CLASSIFICATION = "NON_PRIVATE_RAW_SCALE_ORACLE_INVALIDATES_DP_CLAIM"
EVENT_FILENAMES = ("dp_privacy_events.jsonl", "privacy_events.jsonl")
SHADOW_KEYS = (
    "raw_common_visible",
    "signed_noiseless_k_bin",
    "signed_release_raw_affine",
    "signed_release_projected",
)
SHADOW_TO_METHOD = {
    "raw_common_visible": "raw_common_visible",
    "signed_noiseless_k_bin": "signed_noiseless",
    "signed_release_raw_affine": "signed_noisy_raw_affine",
    # Kept as ``signed_noisy`` in tabular output for compatibility with
    # already generated analyses.  It is not the primary noisy estimator.
    "signed_release_projected": "signed_noisy",
}
METHOD_SOURCES = {
    "raw_unrestricted": ("raw_oracle", "unrestricted"),
    "raw_visible": ("raw_oracle", "visible"),
    "raw_common_visible": ("shadows", "raw_common_visible"),
    "signed_noiseless": ("shadows", "signed_noiseless_k_bin"),
    "signed_noisy_raw_affine": ("shadows", "signed_release_raw_affine"),
    "signed_noisy": ("shadows", "signed_release_projected"),
}
PRIMARY_SIGNED_METHODS = ("signed_noiseless", "signed_noisy_raw_affine")
PROJECTED_SENSITIVITY_METHOD = "signed_noisy"

# Modern ledgers expose these exact estimator contracts in the curve payload.
# Older synthetic or pre-contract ledgers are accepted, but the analysis
# reports that their semantics could not be verified from embedded metadata.
SHADOW_CONTRACTS = {
    "raw_common_visible": {
        "normalization": "sum of current sampled clipped scales divided by public B0",
        "current_variance_debiasing": (
            "subtract current Poisson-sampling variance from A_hat^2; "
            "the corrected square is not clamped"
        ),
        "expected_semantics_fragment": "sum_over_B0",
        "expected_square_semantics": (
            "sum_over_B0_Ahat_squared_minus_current_Poisson_variance_unclamped"
        ),
        "analysis_role": "primary_raw_common_domain_reference",
        "unbiased_claim": (
            "analytic current-Poisson variance-debiased plug-in under the "
            "repository sampling/normalization model"
        ),
    },
    "signed_noiseless_k_bin": {
        "normalization": "noiseless K-bin reconstruction rescaled to current sum/B0",
        "current_variance_debiasing": (
            "subtract current Poisson-sampling variance from A_hat^2; "
            "the corrected square is not clamped"
        ),
        "expected_semantics_fragment": "sum_over_B0",
        "expected_square_semantics": (
            "sum_over_B0_Ahat_squared_minus_current_Poisson_variance_unclamped"
        ),
        "analysis_role": "primary_finite_K_comparator",
        "unbiased_claim": (
            "current-Poisson variance-debiased within the finite-K "
            "piecewise-constant survival model"
        ),
    },
    "signed_release_raw_affine": {
        "normalization": "actual joint Signed release in sum/B0 units",
        "current_variance_debiasing": (
            "subtract current Poisson-sampling and derived joint-Gaussian "
            "variance from A_hat^2; the corrected square is not clamped"
        ),
        "expected_semantics_fragment": "raw_affine",
        "expected_square_semantics": (
            "analytic_raw_affine_Ahat_squared_minus_current_Poisson_"
            "and_derived_Gaussian_variance_unclamped"
        ),
        "analysis_role": "primary_noisy_signed_comparator",
        "unbiased_claim": (
            "analytic current-observation variance-debiased affine plug-in "
            "under the logged Gaussian covariance model"
        ),
    },
    "signed_release_projected": {
        "normalization": "PAVA-projected Signed release in sum/B0 units",
        "current_variance_debiasing": "none for the squared first moment",
        "expected_semantics_fragment": "projected_cdf",
        "expected_square_semantics": "naive_first_moment_squared",
        "analysis_role": "nonlinear_projection_sensitivity_analysis_only",
        "unbiased_claim": (
            "none: nonlinear PAVA invalidates the raw-affine analytic "
            "variance subtraction"
        ),
    },
}


class SchemaError(ValueError):
    """Raised when an input ledger cannot support the requested audit."""


@dataclass(frozen=True)
class Control:
    step: int
    c: float
    eta: float


@dataclass(frozen=True)
class Selection:
    selected_c: float
    selected_eta: float
    valid: bool
    fallback_reason: Optional[str]
    selected_at_right_boundary: bool
    c_at_lower_bound: bool
    c_at_upper_bound: bool
    eta_at_lower_bound: bool
    eta_at_upper_bound: bool

    @property
    def fallback(self) -> bool:
        return not self.valid

    @property
    def any_boundary(self) -> bool:
        return bool(
            self.selected_at_right_boundary
            or self.c_at_lower_bound
            or self.c_at_upper_bound
            or self.eta_at_lower_bound
            or self.eta_at_upper_bound
        )


@dataclass(frozen=True)
class StepRecord:
    lane: str
    source: Path
    line_number: int
    event_step: int
    source_step: int
    target_step: int
    max_steps: int
    post_update_loss: Optional[float]
    empty_batch: bool
    used: Control
    target: Control
    raw_fallback: bool
    raw_fallback_reason: Optional[str]
    raw_scales_saved: bool
    selections: Mapping[str, Optional[Selection]]
    estimator_contract_status: Mapping[str, Optional[str]]


def _context(source: Path, line_number: int, path: str) -> str:
    suffix = f" at {path}" if path else ""
    return f"{source}:line {line_number}{suffix}"


def _field(
    node: Mapping[str, Any],
    key: str,
    *,
    source: Path,
    line_number: int,
    path: str,
) -> Any:
    if key not in node:
        raise SchemaError(
            f"{_context(source, line_number, path)} is missing required field {key!r}"
        )
    return node[key]


def _mapping(
    value: Any, *, source: Path, line_number: int, path: str
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaError(
            f"{_context(source, line_number, path)} must be a JSON object"
        )
    return value


def _bool(value: Any, *, source: Path, line_number: int, path: str) -> bool:
    if not isinstance(value, bool):
        raise SchemaError(f"{_context(source, line_number, path)} must be boolean")
    return value


def _int(
    value: Any,
    *,
    source: Path,
    line_number: int,
    path: str,
    minimum: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"{_context(source, line_number, path)} must be an integer")
    if minimum is not None and value < minimum:
        raise SchemaError(
            f"{_context(source, line_number, path)} must be >= {minimum}"
        )
    return value


def _finite(
    value: Any,
    *,
    source: Path,
    line_number: int,
    path: str,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(
            f"{_context(source, line_number, path)} must be a finite number"
        )
    result = float(value)
    if not math.isfinite(result):
        raise SchemaError(
            f"{_context(source, line_number, path)} must be a finite number"
        )
    if positive and result <= 0.0:
        raise SchemaError(f"{_context(source, line_number, path)} must be positive")
    if nonnegative and result < 0.0:
        raise SchemaError(
            f"{_context(source, line_number, path)} must be non-negative"
        )
    return result


def _optional_reason(
    value: Any, *, source: Path, line_number: int, path: str
) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SchemaError(
            f"{_context(source, line_number, path)} must be null or a non-empty string"
        )
    return value


def _close(left: float, right: float) -> bool:
    return math.isclose(
        left,
        right,
        rel_tol=1e-9,
        abs_tol=max(1e-14, 1e-12 * abs(left), 1e-12 * abs(right)),
    )


def _parse_control(
    value: Any, *, source: Path, line_number: int, path: str
) -> Control:
    node = _mapping(value, source=source, line_number=line_number, path=path)
    return Control(
        step=_int(
            _field(
                node,
                "step",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.step",
            minimum=0,
        ),
        c=_finite(
            _field(
                node,
                "C",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.C",
            positive=True,
        ),
        eta=_finite(
            _field(
                node,
                "eta",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.eta",
            nonnegative=True,
        ),
    )


def _parse_selection(
    value: Any, *, source: Path, line_number: int, path: str
) -> Selection:
    node = _mapping(value, source=source, line_number=line_number, path=path)
    valid = _bool(
        _field(
            node,
            "valid",
            source=source,
            line_number=line_number,
            path=path,
        ),
        source=source,
        line_number=line_number,
        path=f"{path}.valid",
    )
    reason = _optional_reason(
        _field(
            node,
            "fallback_reason",
            source=source,
            line_number=line_number,
            path=path,
        ),
        source=source,
        line_number=line_number,
        path=f"{path}.fallback_reason",
    )
    if valid and reason is not None:
        raise SchemaError(
            f"{_context(source, line_number, path)} is valid but has a fallback reason"
        )
    if not valid and reason is None:
        raise SchemaError(
            f"{_context(source, line_number, path)} is invalid but does not explain why"
        )
    return Selection(
        selected_c=_finite(
            _field(
                node,
                "selected_C",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.selected_C",
            positive=True,
        ),
        selected_eta=_finite(
            _field(
                node,
                "selected_eta",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.selected_eta",
            nonnegative=True,
        ),
        valid=valid,
        fallback_reason=reason,
        selected_at_right_boundary=_bool(
            _field(
                node,
                "selected_at_right_boundary",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.selected_at_right_boundary",
        ),
        c_at_lower_bound=_bool(
            _field(
                node,
                "selected_C_at_lower_bound",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.selected_C_at_lower_bound",
        ),
        c_at_upper_bound=_bool(
            _field(
                node,
                "selected_C_at_upper_bound",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.selected_C_at_upper_bound",
        ),
        eta_at_lower_bound=_bool(
            _field(
                node,
                "selected_eta_at_lower_bound",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.selected_eta_at_lower_bound",
        ),
        eta_at_upper_bound=_bool(
            _field(
                node,
                "selected_eta_at_upper_bound",
                source=source,
                line_number=line_number,
                path=path,
            ),
            source=source,
            line_number=line_number,
            path=f"{path}.selected_eta_at_upper_bound",
        ),
    )


def _shadow_contract_status(
    shadow_key: str,
    curves: Mapping[str, Any],
) -> str:
    """Classify embedded curve metadata without rejecting legacy ledgers."""

    contract = SHADOW_CONTRACTS[shadow_key]
    semantics = curves.get("semantics")
    square_semantics = curves.get("first_moment_square_semantics")
    if semantics is None and square_semantics is None:
        return "metadata_absent_legacy_compatible"
    if not isinstance(semantics, str) or not isinstance(square_semantics, str):
        return "metadata_present_but_malformed_or_incomplete"
    if (
        str(contract["expected_semantics_fragment"]) not in semantics
        or square_semantics != contract["expected_square_semantics"]
    ):
        return "metadata_present_but_contract_mismatch"
    return "verified_current_estimator_contract"


def _controls_match(left: Control, right: Control) -> bool:
    return left.step == right.step and _close(left.c, right.c) and _close(
        left.eta, right.eta
    )


def _parse_event(
    event: Mapping[str, Any],
    *,
    lane: str,
    expected_mode: str,
    source: Path,
    line_number: int,
) -> StepRecord:
    event_type = _field(
        event,
        "event_type",
        source=source,
        line_number=line_number,
        path="event",
    )
    if event_type != "training_mechanism_release":
        raise SchemaError(
            f"{_context(source, line_number, 'event.event_type')} is "
            f"{event_type!r}; a complete oracle audit cannot contain gap or unknown events"
        )

    event_step = _int(
        _field(
            event,
            "step",
            source=source,
            line_number=line_number,
            path="event",
        ),
        source=source,
        line_number=line_number,
        path="event.step",
        minimum=1,
    )
    max_steps = _int(
        _field(
            event,
            "max_steps",
            source=source,
            line_number=line_number,
            path="event",
        ),
        source=source,
        line_number=line_number,
        path="event.max_steps",
        minimum=1,
    )
    oracle = _mapping(
        _field(
            event,
            "oracle_ceta_non_private",
            source=source,
            line_number=line_number,
            path="event",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private",
    )
    source_step = _int(
        _field(
            oracle,
            "source_step",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.source_step",
        minimum=0,
    )
    target_step = _int(
        _field(
            oracle,
            "target_step",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.target_step",
        minimum=1,
    )
    if target_step != source_step + 1 or event_step != target_step:
        raise SchemaError(
            f"{_context(source, line_number, 'event.oracle_ceta_non_private')} "
            "does not prove source t -> target/event t+1 lag-one semantics"
        )

    used = _parse_control(
        _field(
            oracle,
            "used_control",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.used_control",
    )
    target = _parse_control(
        _field(
            oracle,
            "target_control",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.target_control",
    )
    if used.step != source_step or target.step != target_step:
        raise SchemaError(
            f"{_context(source, line_number, 'event.oracle_ceta_non_private')} "
            "control step labels disagree with source/target steps"
        )

    raw = _mapping(
        _field(
            oracle,
            "raw_oracle",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.raw_oracle",
    )
    classification = _field(
        raw,
        "privacy_classification",
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.raw_oracle",
    )
    if classification != RAW_ORACLE_CLASSIFICATION:
        raise SchemaError(
            f"{_context(source, line_number, 'event.oracle_ceta_non_private.raw_oracle.privacy_classification')} "
            "does not carry the required NON-PRIVATE classification"
        )
    raw_mode = _field(
        raw,
        "mode",
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.raw_oracle",
    )
    if raw_mode != expected_mode:
        raise SchemaError(
            f"{_context(source, line_number, 'event.oracle_ceta_non_private.raw_oracle.mode')} "
            f"is {raw_mode!r}; lane {lane!r} requires {expected_mode!r}"
        )
    for control_name, expected_control in (
        ("used_control", used),
        ("target_control", target),
    ):
        nested = _parse_control(
            _field(
                raw,
                control_name,
                source=source,
                line_number=line_number,
                path="event.oracle_ceta_non_private.raw_oracle",
            ),
            source=source,
            line_number=line_number,
            path=f"event.oracle_ceta_non_private.raw_oracle.{control_name}",
        )
        if not _controls_match(nested, expected_control):
            raise SchemaError(
                f"{_context(source, line_number, f'event.oracle_ceta_non_private.raw_oracle.{control_name}')} "
                "disagrees with the outer controller audit"
            )

    empty_batch = _bool(
        _field(
            raw,
            "empty_batch",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private.raw_oracle",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.raw_oracle.empty_batch",
    )
    raw_fallback = _bool(
        _field(
            raw,
            "fallback",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private.raw_oracle",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.raw_oracle.fallback",
    )
    raw_fallback_reason = _optional_reason(
        _field(
            raw,
            "fallback_reason",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private.raw_oracle",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.raw_oracle.fallback_reason",
    )
    if raw_fallback != (raw_fallback_reason is not None):
        raise SchemaError(
            f"{_context(source, line_number, 'event.oracle_ceta_non_private.raw_oracle')} "
            "fallback flag and fallback_reason disagree"
        )

    installed = _field(
        oracle,
        "next_control_installed",
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private",
    )
    if isinstance(installed, bool):
        if not installed:
            raise SchemaError(
                f"{_context(source, line_number, 'event.oracle_ceta_non_private.next_control_installed')} "
                "must be true for a committed event"
            )
    elif isinstance(installed, Mapping):
        installed_c = _finite(
            _field(
                installed,
                "C",
                source=source,
                line_number=line_number,
                path="event.oracle_ceta_non_private.next_control_installed",
            ),
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private.next_control_installed.C",
            positive=True,
        )
        installed_eta = _finite(
            _field(
                installed,
                "eta",
                source=source,
                line_number=line_number,
                path="event.oracle_ceta_non_private.next_control_installed",
            ),
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private.next_control_installed.eta",
            nonnegative=True,
        )
        if "step" in installed:
            installed_step = _int(
                installed["step"],
                source=source,
                line_number=line_number,
                path="event.oracle_ceta_non_private.next_control_installed.step",
                minimum=1,
            )
            if installed_step != target.step:
                raise SchemaError(
                    f"{_context(source, line_number, 'event.oracle_ceta_non_private.next_control_installed.step')} "
                    "does not match target_control.step"
                )
        if not _close(installed_c, target.c) or not _close(
            installed_eta, target.eta
        ):
            raise SchemaError(
                f"{_context(source, line_number, 'event.oracle_ceta_non_private.next_control_installed')} "
                "does not match target_control"
            )
    else:
        raise SchemaError(
            f"{_context(source, line_number, 'event.oracle_ceta_non_private.next_control_installed')} "
            "must be true or a control object"
        )

    raw_scales_saved = _bool(
        _field(
            oracle,
            "raw_scales_saved",
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private",
        ),
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private.raw_scales_saved",
    )
    raw_scales = oracle.get("raw_scales")
    if raw_scales_saved:
        if not isinstance(raw_scales, list):
            raise SchemaError(
                f"{_context(source, line_number, 'event.oracle_ceta_non_private.raw_scales')} "
                "must be an array when raw_scales_saved is true"
            )
        if not empty_batch and not raw_scales:
            raise SchemaError(
                f"{_context(source, line_number, 'event.oracle_ceta_non_private.raw_scales')} "
                "must not be empty for a non-empty batch"
            )
    elif raw_scales is not None:
        raise SchemaError(
            f"{_context(source, line_number, 'event.oracle_ceta_non_private.raw_scales')} "
            "is present although raw_scales_saved is false"
        )

    top_c = _finite(
        _field(
            event,
            "clip_threshold_used",
            source=source,
            line_number=line_number,
            path="event",
        ),
        source=source,
        line_number=line_number,
        path="event.clip_threshold_used",
        positive=True,
    )
    top_eta = _finite(
        _field(
            event,
            "learning_rate",
            source=source,
            line_number=line_number,
            path="event",
        ),
        source=source,
        line_number=line_number,
        path="event.learning_rate",
        nonnegative=True,
    )
    if not _close(top_c, used.c) or not _close(top_eta, used.eta):
        raise SchemaError(
            f"{_context(source, line_number, 'event')} actual release C/eta "
            "does not match oracle used_control"
        )

    selections: Dict[str, Optional[Selection]] = {}
    estimator_contract_status: Dict[str, Optional[str]] = {}
    raw_unrestricted = raw.get("unrestricted")
    raw_visible = raw.get("visible")
    shadows = _field(
        oracle,
        "shadows",
        source=source,
        line_number=line_number,
        path="event.oracle_ceta_non_private",
    )
    if empty_batch:
        if raw_unrestricted is not None or raw_visible is not None or shadows is not None:
            raise SchemaError(
                f"{_context(source, line_number, 'event.oracle_ceta_non_private')} "
                "empty batches must have null raw selections and null shadows"
            )
        for method in METHOD_SOURCES:
            selections[method] = None
        for shadow_key in SHADOW_KEYS:
            estimator_contract_status[shadow_key] = None
    else:
        selections["raw_unrestricted"] = _parse_selection(
            raw_unrestricted,
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private.raw_oracle.unrestricted",
        )
        selections["raw_visible"] = _parse_selection(
            raw_visible,
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private.raw_oracle.visible",
        )
        shadow_map = _mapping(
            shadows,
            source=source,
            line_number=line_number,
            path="event.oracle_ceta_non_private.shadows",
        )
        for shadow_key in SHADOW_KEYS:
            shadow = _mapping(
                _field(
                    shadow_map,
                    shadow_key,
                    source=source,
                    line_number=line_number,
                    path="event.oracle_ceta_non_private.shadows",
                ),
                source=source,
                line_number=line_number,
                path=f"event.oracle_ceta_non_private.shadows.{shadow_key}",
            )
            curves = _mapping(
                _field(
                    shadow,
                    "curves",
                    source=source,
                    line_number=line_number,
                    path=f"event.oracle_ceta_non_private.shadows.{shadow_key}",
                ),
                source=source,
                line_number=line_number,
                path=(
                    f"event.oracle_ceta_non_private.shadows.{shadow_key}.curves"
                ),
            )
            estimator_contract_status[shadow_key] = _shadow_contract_status(
                shadow_key, curves
            )
            method = SHADOW_TO_METHOD[shadow_key]
            selections[method] = _parse_selection(
                _field(
                    shadow,
                    "selection",
                    source=source,
                    line_number=line_number,
                    path=f"event.oracle_ceta_non_private.shadows.{shadow_key}",
                ),
                source=source,
                line_number=line_number,
                path=(
                    f"event.oracle_ceta_non_private.shadows.{shadow_key}.selection"
                ),
            )

    if empty_batch:
        if "post_update_private_batch_loss" in event:
            raise SchemaError(
                f"{_context(source, line_number, 'event.post_update_private_batch_loss')} "
                "must be absent for an explicitly empty batch"
            )
        post_loss = None
    else:
        post_loss = _finite(
            _field(
                event,
                "post_update_private_batch_loss",
                source=source,
                line_number=line_number,
                path="event",
            ),
            source=source,
            line_number=line_number,
            path="event.post_update_private_batch_loss",
        )

    return StepRecord(
        lane=lane,
        source=source,
        line_number=line_number,
        event_step=event_step,
        source_step=source_step,
        target_step=target_step,
        max_steps=max_steps,
        post_update_loss=post_loss,
        empty_batch=empty_batch,
        used=used,
        target=target,
        raw_fallback=raw_fallback,
        raw_fallback_reason=raw_fallback_reason,
        raw_scales_saved=raw_scales_saved,
        selections=selections,
        estimator_contract_status=estimator_contract_status,
    )


def resolve_events_path(run: Path) -> Path:
    """Resolve an arm root, model-output directory, or explicit ledger path."""

    path = Path(run).expanduser()
    if path.is_file():
        return path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"run path does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"run path is neither a file nor a directory: {path}")
    candidates = []
    for parent in (path / "model_output", path):
        for filename in EVENT_FILENAMES:
            candidate = parent / filename
            if candidate.is_file():
                candidates.append(candidate.resolve())
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        expected = ", ".join(
            str(path / "model_output" / filename) for filename in EVENT_FILENAMES
        )
        raise FileNotFoundError(
            f"no oracle mechanism ledger found under {path}; expected one of: {expected}"
        )
    if len(candidates) != 1:
        raise ValueError(
            "ambiguous oracle mechanism ledgers; pass one file explicitly: "
            + ", ".join(str(item) for item in candidates)
        )
    return candidates[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_lane(run: Path, *, lane: str, expected_mode: str) -> list[StepRecord]:
    source = resolve_events_path(run)
    records: list[StepRecord] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                raise SchemaError(
                    f"{source}:line {line_number} is blank; JSONL must be append-clean"
                )
            try:
                value = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise SchemaError(
                    f"{source}:line {line_number} is invalid JSON: {exc.msg}"
                ) from exc
            event = _mapping(
                value, source=source, line_number=line_number, path="event"
            )
            records.append(
                _parse_event(
                    event,
                    lane=lane,
                    expected_mode=expected_mode,
                    source=source,
                    line_number=line_number,
                )
            )
    if not records:
        raise SchemaError(f"{source} contains no events")

    max_steps = {record.max_steps for record in records}
    if len(max_steps) != 1:
        raise SchemaError(f"{source} changes max_steps within one trajectory")
    expected_count = next(iter(max_steps))
    observed_sources = [record.source_step for record in records]
    if observed_sources != list(range(expected_count)):
        raise SchemaError(
            f"{source} is incomplete or unordered: source steps are "
            f"{observed_sources}, expected 0..{expected_count - 1}"
        )

    for previous, current in zip(records, records[1:]):
        if not _controls_match(previous.target, current.used):
            raise SchemaError(
                f"{source}:line {current.line_number} used_control does not match "
                f"the prior line's installed target_control"
            )

    if expected_mode == "fixed":
        initial = records[0].used
        for record in records:
            if not _close(record.used.c, initial.c) or not _close(
                record.used.eta, initial.eta
            ):
                raise SchemaError(
                    f"{source}:line {record.line_number} changed the fixed lane's "
                    "actual C or eta"
                )
            if not _close(record.target.c, initial.c) or not _close(
                record.target.eta, initial.eta
            ):
                raise SchemaError(
                    f"{source}:line {record.line_number} changed the fixed lane's "
                    "target C or eta"
                )
    elif expected_mode == "c_only":
        initial_eta = records[0].used.eta
        for record in records:
            if not _close(record.used.eta, initial_eta) or not _close(
                record.target.eta, initial_eta
            ):
                raise SchemaError(
                    f"{source}:line {record.line_number} changed eta in the "
                    "C-only lane"
                )
    elif expected_mode == "eta_only":
        initial_c = records[0].used.c
        for record in records:
            if not _close(record.used.c, initial_c) or not _close(
                record.target.c, initial_c
            ):
                raise SchemaError(
                    f"{source}:line {record.line_number} changed C in the "
                    "eta-component lane"
                )
    return records


def _mean(values: Sequence[float]) -> Optional[float]:
    return None if not values else float(math.fsum(values) / len(values))


def _median(values: Sequence[float]) -> Optional[float]:
    return None if not values else float(statistics.median(values))


def _rate(count: int, denominator: int) -> Optional[float]:
    return None if denominator == 0 else float(count / denominator)


def _loss_summary(records: Sequence[StepRecord]) -> Dict[str, Any]:
    missing = [
        record.source_step for record in records if record.post_update_loss is None
    ]
    values = [
        float(record.post_update_loss)
        for record in records
        if record.post_update_loss is not None
    ]
    result: Dict[str, Any] = {
        "event_count": len(records),
        "observed_loss_count": len(values),
        "missing_loss_count": len(missing),
        "missing_loss_source_steps": missing,
        "loss_discrete_sum": None,
        "loss_discrete_mean": None,
        "loss_initial": None,
        "loss_final": None,
        "loss_auc_trapezoid": None,
        "loss_auc_per_step_span": None,
        "auc_valid": False,
        "auc_invalid_reason": None,
    }
    if missing:
        result["auc_invalid_reason"] = (
            "post-update loss is undefined at explicitly logged empty batches"
        )
        return result
    result.update(
        {
            "loss_discrete_sum": float(math.fsum(values)),
            "loss_discrete_mean": _mean(values),
            "loss_initial": values[0],
            "loss_final": values[-1],
        }
    )
    auc = math.fsum(
        0.5
        * (float(left.post_update_loss) + float(right.post_update_loss))
        * (right.event_step - left.event_step)
        for left, right in zip(records, records[1:])
    )
    span = records[-1].event_step - records[0].event_step
    result.update(
        {
            "loss_auc_trapezoid": float(auc),
            "loss_auc_per_step_span": None if span == 0 else float(auc / span),
            "auc_valid": True,
        }
    )
    return result


def _selection_summary(
    records: Sequence[StepRecord], method: str
) -> Dict[str, Any]:
    values = [
        record.selections[method]
        for record in records
        if record.selections[method] is not None
    ]
    selections = [value for value in values if value is not None]
    count = len(selections)
    valid = sum(item.valid for item in selections)
    fallback_reasons: Dict[str, int] = {}
    for item in selections:
        if item.fallback_reason is not None:
            fallback_reasons[item.fallback_reason] = (
                fallback_reasons.get(item.fallback_reason, 0) + 1
            )
    return {
        "available_step_count": count,
        "unavailable_empty_batch_count": len(records) - count,
        "valid_count": valid,
        "valid_rate": _rate(valid, count),
        "fallback_count": count - valid,
        "fallback_rate": _rate(count - valid, count),
        "fallback_reasons": fallback_reasons,
        "selected_C_min": (
            None if not selections else min(item.selected_c for item in selections)
        ),
        "selected_C_max": (
            None if not selections else max(item.selected_c for item in selections)
        ),
        "selected_eta_min": (
            None if not selections else min(item.selected_eta for item in selections)
        ),
        "selected_eta_max": (
            None if not selections else max(item.selected_eta for item in selections)
        ),
        "right_candidate_boundary_count": sum(
            item.selected_at_right_boundary for item in selections
        ),
        "right_candidate_boundary_rate": _rate(
            sum(item.selected_at_right_boundary for item in selections), count
        ),
        "any_boundary_count": sum(item.any_boundary for item in selections),
        "any_boundary_rate": _rate(
            sum(item.any_boundary for item in selections), count
        ),
        "C_lower_bound_rate": _rate(
            sum(item.c_at_lower_bound for item in selections), count
        ),
        "C_upper_bound_rate": _rate(
            sum(item.c_at_upper_bound for item in selections), count
        ),
        "eta_lower_bound_rate": _rate(
            sum(item.eta_at_lower_bound for item in selections), count
        ),
        "eta_upper_bound_rate": _rate(
            sum(item.eta_at_upper_bound for item in selections), count
        ),
    }


def _selection_comparison(
    records: Sequence[StepRecord], candidate: str, reference: str
) -> Dict[str, Any]:
    def eta_agrees(left: Selection, right: Selection) -> bool:
        left_zero = left.selected_eta == 0.0
        right_zero = right.selected_eta == 0.0
        if left_zero or right_zero:
            return left_zero and right_zero
        return _close(left.selected_eta, right.selected_eta)

    available: list[tuple[Selection, Selection]] = []
    valid: list[tuple[Selection, Selection]] = []
    for record in records:
        left = record.selections[candidate]
        right = record.selections[reference]
        if left is None or right is None:
            continue
        available.append((left, right))
        if left.valid and right.valid:
            valid.append((left, right))

    c_log = [
        abs(math.log(left.selected_c / right.selected_c)) for left, right in valid
    ]
    eta_positive = [
        (left, right)
        for left, right in valid
        if left.selected_eta > 0.0 and right.selected_eta > 0.0
    ]
    eta_both_zero = [
        (left, right)
        for left, right in valid
        if left.selected_eta == 0.0 and right.selected_eta == 0.0
    ]
    eta_exactly_one_zero = [
        (left, right)
        for left, right in valid
        if (left.selected_eta == 0.0) != (right.selected_eta == 0.0)
    ]
    eta_distance_defined = eta_positive + eta_both_zero
    eta_log = [
        abs(math.log(left.selected_eta / right.selected_eta))
        for left, right in eta_positive
    ] + [0.0] * len(eta_both_zero)
    joint_log = [
        math.hypot(
            math.log(left.selected_c / right.selected_c),
            math.log(left.selected_eta / right.selected_eta),
        )
        for left, right in eta_positive
    ] + [
        abs(math.log(left.selected_c / right.selected_c))
        for left, right in eta_both_zero
    ]
    c_matches = sum(_close(left.selected_c, right.selected_c) for left, right in valid)
    eta_matches = sum(eta_agrees(left, right) for left, right in valid)
    joint_matches = sum(
        _close(left.selected_c, right.selected_c)
        and eta_agrees(left, right)
        for left, right in valid
    )
    return {
        "candidate": candidate,
        "reference": reference,
        "available_pair_count": len(available),
        "both_valid_pair_count": len(valid),
        "invalid_or_fallback_pair_count": len(available) - len(valid),
        "C_selection_agreement_count": c_matches,
        "C_selection_agreement_rate": _rate(c_matches, len(valid)),
        "eta_selection_agreement_count": eta_matches,
        "eta_selection_agreement_rate": _rate(eta_matches, len(valid)),
        "eta_zero_pattern_agreement_count": len(eta_distance_defined),
        "eta_zero_pattern_agreement_rate": _rate(
            len(eta_distance_defined), len(valid)
        ),
        "joint_selection_agreement_count": joint_matches,
        "joint_selection_agreement_rate": _rate(joint_matches, len(valid)),
        "mean_absolute_log_C_ratio": _mean(c_log),
        "median_absolute_log_C_ratio": _median(c_log),
        "eta_both_zero_pair_count": len(eta_both_zero),
        "eta_exactly_one_zero_pair_count": len(eta_exactly_one_zero),
        "eta_positive_pair_count": len(eta_positive),
        "eta_log_distance_defined_pair_count": len(eta_distance_defined),
        "eta_log_distance_defined_pair_rate": _rate(
            len(eta_distance_defined), len(valid)
        ),
        "eta_log_distance_undefined_zero_count": len(eta_exactly_one_zero),
        "joint_log_distance_defined_pair_count": len(eta_distance_defined),
        "joint_log_distance_defined_pair_rate": _rate(
            len(eta_distance_defined), len(valid)
        ),
        "joint_log_distance_defined_available_pair_rate": _rate(
            len(eta_distance_defined), len(available)
        ),
        "mean_absolute_log_eta_ratio": _mean(eta_log),
        "median_absolute_log_eta_ratio": _median(eta_log),
        "mean_joint_log_euclidean_distance": _mean(joint_log),
        "median_joint_log_euclidean_distance": _median(joint_log),
        "log_distance_definition": (
            "absolute natural-log ratio per coordinate; joint is Euclidean "
            "distance in (log C, log eta); when both eta values are zero the "
            "eta distance is defined as zero and joint distance is the log-C "
            "distance; when exactly one eta is zero, eta/joint distance is "
            "undefined and the pair is explicitly counted as a zero-pattern "
            "disagreement. Exact eta agreement is descriptive; continuous "
            "positive eta fidelity is assessed by log distance"
        ),
    }


def _control_summary(records: Sequence[StepRecord]) -> Dict[str, Any]:
    return {
        "used_C_initial": records[0].used.c,
        "used_C_final": records[-1].used.c,
        "used_C_min": min(record.used.c for record in records),
        "used_C_max": max(record.used.c for record in records),
        "used_eta_initial": records[0].used.eta,
        "used_eta_final": records[-1].used.eta,
        "used_eta_min": min(record.used.eta for record in records),
        "used_eta_max": max(record.used.eta for record in records),
        "final_installed_target_C": records[-1].target.c,
        "final_installed_target_eta": records[-1].target.eta,
        "raw_live_fallback_count": sum(record.raw_fallback for record in records),
        "raw_live_fallback_rate": _rate(
            sum(record.raw_fallback for record in records), len(records)
        ),
        "raw_scales_saved_every_step": all(
            record.raw_scales_saved for record in records
        ),
    }


def _estimator_contract_summary(
    records: Sequence[StepRecord],
) -> Dict[str, Any]:
    by_shadow: Dict[str, Any] = {}
    all_available_statuses: list[str] = []
    for shadow_key in SHADOW_KEYS:
        statuses = [
            record.estimator_contract_status[shadow_key]
            for record in records
            if record.estimator_contract_status[shadow_key] is not None
        ]
        concrete = [status for status in statuses if status is not None]
        counts: Dict[str, int] = {}
        for status in concrete:
            counts[status] = counts.get(status, 0) + 1
        all_available_statuses.extend(concrete)
        by_shadow[shadow_key] = {
            "role": SHADOW_CONTRACTS[shadow_key]["analysis_role"],
            "normalization": SHADOW_CONTRACTS[shadow_key]["normalization"],
            "current_variance_debiasing": SHADOW_CONTRACTS[shadow_key][
                "current_variance_debiasing"
            ],
            "unbiased_claim": SHADOW_CONTRACTS[shadow_key]["unbiased_claim"],
            "nonempty_step_count": len(concrete),
            "status_counts": counts,
            "current_contract_verified_every_nonempty_step": bool(concrete)
            and all(
                status == "verified_current_estimator_contract"
                for status in concrete
            ),
        }
    return {
        "by_shadow": by_shadow,
        "all_shadows_current_contract_verified_every_nonempty_step": bool(
            all_available_statuses
        )
        and all(
            status == "verified_current_estimator_contract"
            for status in all_available_statuses
        ),
        "legacy_compatibility_note": (
            "metadata_absent_legacy_compatible means the ledger was accepted "
            "for backward compatibility, but this analyzer could not verify "
            "its normalization/debiasing contract from embedded curve metadata"
        ),
    }


def _lane_summary(records: Sequence[StepRecord]) -> Dict[str, Any]:
    source = records[0].source
    return {
        "source": str(source),
        "source_sha256": _sha256(source),
        "source_step_first": records[0].source_step,
        "source_step_last": records[-1].source_step,
        "max_steps": records[0].max_steps,
        "loss": _loss_summary(records),
        "controls": _control_summary(records),
        "estimator_contract_audit": _estimator_contract_summary(records),
        "selection_diagnostics": {
            method: _selection_summary(records, method)
            for method in METHOD_SOURCES
        },
        "primary_signed_vs_raw_common_visible": {
            method: _selection_comparison(
                records, method, "raw_common_visible"
            )
            for method in PRIMARY_SIGNED_METHODS
        },
        "projected_pava_sensitivity_vs_raw_common_visible": (
            _selection_comparison(
                records,
                PROJECTED_SENSITIVITY_METHOD,
                "raw_common_visible",
            )
        ),
        # Retain the original aggregate for consumers of schema version 1.
        "signed_vs_raw_common_visible": {
            method: _selection_comparison(
                records, method, "raw_common_visible"
            )
            for method in PRIMARY_SIGNED_METHODS
            + (PROJECTED_SENSITIVITY_METHOD,)
        },
        "raw_visible_vs_raw_common_visible": _selection_comparison(
            records, "raw_visible", "raw_common_visible"
        ),
        "raw_visible_vs_raw_unrestricted": _selection_comparison(
            records, "raw_visible", "raw_unrestricted"
        ),
    }


def _paired_loss_comparison(
    candidate: Sequence[StepRecord],
    reference: Sequence[StepRecord],
    *,
    candidate_name: str,
    reference_name: str,
) -> Dict[str, Any]:
    if [item.source_step for item in candidate] != [
        item.source_step for item in reference
    ]:
        raise SchemaError(
            f"{candidate_name} and {reference_name} do not cover identical source steps"
        )
    missing = [
        left.source_step
        for left, right in zip(candidate, reference)
        if left.post_update_loss is None or right.post_update_loss is None
    ]
    if missing:
        return {
            "candidate": candidate_name,
            "reference": reference_name,
            "valid": False,
            "invalid_reason": (
                "paired loss comparison is undefined at empty-batch source steps"
            ),
            "missing_source_steps": missing,
        }
    differences = [
        float(left.post_update_loss) - float(right.post_update_loss)
        for left, right in zip(candidate, reference)
    ]
    candidate_loss = _loss_summary(candidate)
    reference_loss = _loss_summary(reference)
    wins = sum(value < 0.0 and not _close(value, 0.0) for value in differences)
    ties = sum(_close(value, 0.0) for value in differences)
    return {
        "candidate": candidate_name,
        "reference": reference_name,
        "valid": True,
        "step_count": len(differences),
        "candidate_lower_loss_step_count": wins,
        "candidate_lower_loss_step_rate": _rate(wins, len(differences)),
        "tied_loss_step_count": ties,
        "tied_loss_step_rate": _rate(ties, len(differences)),
        "mean_step_loss_difference_candidate_minus_reference": _mean(differences),
        "final_loss_difference_candidate_minus_reference": (
            float(candidate[-1].post_update_loss)
            - float(reference[-1].post_update_loss)
        ),
        "auc_difference_candidate_minus_reference": (
            float(candidate_loss["loss_auc_trapezoid"])
            - float(reference_loss["loss_auc_trapezoid"])
        ),
    }


def analyze_runs(
    fixed_run: Path,
    adaptive_run: Path,
    *,
    c_only_run: Optional[Path] = None,
    eta_only_run: Optional[Path] = None,
) -> tuple[Dict[str, Any], Dict[str, Sequence[StepRecord]]]:
    lanes: Dict[str, Sequence[StepRecord]] = {
        "fixed": load_lane(fixed_run, lane="fixed", expected_mode="fixed"),
        "adaptive": load_lane(
            adaptive_run, lane="adaptive", expected_mode="joint"
        ),
    }
    if c_only_run is not None:
        lanes["c_only"] = load_lane(
            c_only_run, lane="c_only", expected_mode="c_only"
        )
    if eta_only_run is not None:
        lanes["eta_only"] = load_lane(
            eta_only_run, lane="eta_only", expected_mode="eta_only"
        )
    reference_steps = [record.source_step for record in lanes["fixed"]]
    reference_horizon = lanes["fixed"][0].max_steps
    for lane, records in lanes.items():
        if [record.source_step for record in records] != reference_steps:
            raise SchemaError(
                f"lane {lane!r} does not cover the same steps as the fixed lane"
            )
        if records[0].max_steps != reference_horizon:
            raise SchemaError(
                f"lane {lane!r} has a different max_steps than the fixed lane"
            )
    if not _close(lanes["fixed"][0].used.c, lanes["adaptive"][0].used.c) or not _close(
        lanes["fixed"][0].used.eta, lanes["adaptive"][0].used.eta
    ):
        raise SchemaError(
            "fixed and adaptive lanes do not share the same initial (C, eta)"
        )
    for lane in ("c_only", "eta_only"):
        if lane in lanes and (
            not _close(lanes["fixed"][0].used.c, lanes[lane][0].used.c)
            or not _close(lanes["fixed"][0].used.eta, lanes[lane][0].used.eta)
        ):
            raise SchemaError(
                f"fixed and {lane} lanes do not share the same initial (C, eta)"
            )

    paired = {
        "adaptive_vs_fixed": _paired_loss_comparison(
            lanes["adaptive"],
            lanes["fixed"],
            candidate_name="adaptive",
            reference_name="fixed",
        )
    }
    if "c_only" in lanes:
        paired["c_only_vs_fixed"] = _paired_loss_comparison(
            lanes["c_only"],
            lanes["fixed"],
            candidate_name="c_only",
            reference_name="fixed",
        )
        paired["adaptive_vs_c_only"] = _paired_loss_comparison(
            lanes["adaptive"],
            lanes["c_only"],
            candidate_name="adaptive",
            reference_name="c_only",
        )
    if "eta_only" in lanes:
        paired["eta_only_vs_fixed"] = _paired_loss_comparison(
            lanes["eta_only"],
            lanes["fixed"],
            candidate_name="eta_only",
            reference_name="fixed",
        )
        paired["adaptive_vs_eta_only"] = _paired_loss_comparison(
            lanes["adaptive"],
            lanes["eta_only"],
            candidate_name="adaptive",
            reference_name="eta_only",
        )
    summary = {
        "schema_version": 1,
        "privacy_classification": PRIVACY_CLASSIFICATION,
        "analysis_scope": (
            "paired completed lag-one raw-oracle C-eta trajectories and "
            "same-step Signed shadow selections"
        ),
        "trajectory_step_count": reference_horizon,
        "initial_control": {
            "C": lanes["fixed"][0].used.c,
            "eta": lanes["fixed"][0].used.eta,
        },
        "method_aliases": {
            "raw_unrestricted": "raw_oracle.unrestricted",
            "raw_visible": "raw_oracle.visible",
            "raw_common_visible": "shadows.raw_common_visible.selection",
            "signed_noiseless": "shadows.signed_noiseless_k_bin.selection",
            "signed_noisy_raw_affine": (
                "shadows.signed_release_raw_affine.selection"
            ),
            "signed_noisy": (
                "shadows.signed_release_projected.selection "
                "(legacy analyzer alias; projected sensitivity only)"
            ),
        },
        "method_roles": {
            "raw_common_visible": {
                **SHADOW_CONTRACTS["raw_common_visible"],
                "primary_comparator": True,
            },
            "signed_noiseless": {
                **SHADOW_CONTRACTS["signed_noiseless_k_bin"],
                "primary_comparator": True,
            },
            "signed_noisy_raw_affine": {
                **SHADOW_CONTRACTS["signed_release_raw_affine"],
                "primary_comparator": True,
            },
            "signed_noisy": {
                **SHADOW_CONTRACTS["signed_release_projected"],
                "primary_comparator": False,
                "preferred_display_name": (
                    "signed_projected_pava_naive_square_sensitivity"
                ),
            },
        },
        "lanes": {
            lane: _lane_summary(records) for lane, records in lanes.items()
        },
        "paired_loss_comparisons": paired,
        "interpretation": {
            "actual_loss": (
                "post_update_private_batch_loss is the realized training-minibatch "
                "loss after the actual used control, not a counterfactual surface"
            ),
            "target_control": (
                "source-step t statistics install target (C, eta) for optimizer "
                "step t+1; the next event audits that it was actually used"
            ),
            "signed_reference": (
                "Primary Signed selections are compared with raw_common_visible "
                "on the same C<=C_t domain and sum/B0 normalization, not with "
                "unrestricted raw selection"
            ),
            "primary_debiased_comparators": (
                "raw_common_visible and signed_noiseless_k_bin subtract the "
                "current Poisson-sampling contribution from A_hat^2; "
                "signed_release_raw_affine additionally subtracts the derived "
                "joint-Gaussian contribution. Corrected negative A^2 estimates "
                "remain visible and invalidate the affected candidate"
            ),
            "projected_pava_limit": (
                "signed_release_projected applies nonlinear PAVA and then uses "
                "a naive squared first moment. It is a sensitivity analysis, "
                "not an unbiased A^2 estimate and not the primary noisy Signed "
                "sufficiency result"
            ),
            "finite_K_integration": (
                "Signed moments use piecewise-constant survival with exact "
                "partial-bin integration within that model. Finite-K recovery "
                "is still an approximation to the unknown within-bin curve"
            ),
            "contract_audit": (
                "Estimator role statements describe the current producer "
                "contract. Consult each lane's estimator_contract_audit before "
                "applying them to a legacy ledger without embedded metadata"
            ),
            "causal_limit": (
                "descriptive paired pilot results do not by themselves establish "
                "final-task utility or a differential-privacy guarantee"
            ),
        },
    }
    return summary, lanes


def _csv_rows(lanes: Mapping[str, Sequence[StepRecord]]) -> Iterable[Dict[str, Any]]:
    for lane, records in lanes.items():
        for record in records:
            row: Dict[str, Any] = {
                "lane": lane,
                "source_jsonl": str(record.source),
                "source_line": record.line_number,
                "event_step": record.event_step,
                "source_step": record.source_step,
                "target_step": record.target_step,
                "post_update_private_batch_loss": record.post_update_loss,
                "empty_batch": record.empty_batch,
                "used_C": record.used.c,
                "used_eta": record.used.eta,
                "target_C": record.target.c,
                "target_eta": record.target.eta,
                "raw_live_fallback": record.raw_fallback,
                "raw_live_fallback_reason": record.raw_fallback_reason,
                "raw_scales_saved": record.raw_scales_saved,
            }
            for method in METHOD_SOURCES:
                selection = record.selections[method]
                prefix = method
                row[f"{prefix}_selected_C"] = (
                    None if selection is None else selection.selected_c
                )
                row[f"{prefix}_selected_eta"] = (
                    None if selection is None else selection.selected_eta
                )
                row[f"{prefix}_valid"] = (
                    None if selection is None else selection.valid
                )
                row[f"{prefix}_fallback"] = (
                    None if selection is None else selection.fallback
                )
                row[f"{prefix}_fallback_reason"] = (
                    None if selection is None else selection.fallback_reason
                )
                row[f"{prefix}_right_candidate_boundary"] = (
                    None
                    if selection is None
                    else selection.selected_at_right_boundary
                )
                row[f"{prefix}_any_boundary"] = (
                    None if selection is None else selection.any_boundary
                )
            yield row


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty per-step table")
    with path.open("x", encoding="utf-8", newline="") as handle:
        os.fchmod(handle.fileno(), 0o600)
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _generate_plots(
    output_dir: Path, lanes: Mapping[str, Sequence[StepRecord]]
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("--plots requires matplotlib") from exc

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(mode=0o700)
    written: list[str] = []

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 9.0), sharex=True)
    for lane, records in lanes.items():
        steps = [record.event_step for record in records]
        loss_steps = [
            record.event_step
            for record in records
            if record.post_update_loss is not None
        ]
        losses = [
            float(record.post_update_loss)
            for record in records
            if record.post_update_loss is not None
        ]
        axes[0].plot(loss_steps, losses, marker="o", markersize=2.5, label=lane)
        axes[1].plot(
            steps, [record.used.c for record in records], marker=".", label=lane
        )
        axes[2].plot(
            steps, [record.used.eta for record in records], marker=".", label=lane
        )
    axes[0].set_ylabel("post-update loss")
    axes[1].set_ylabel("used C")
    axes[2].set_ylabel("used eta")
    axes[2].set_xlabel("committed optimizer step")
    if all(record.used.c > 0.0 for records in lanes.values() for record in records):
        axes[1].set_yscale("log")
    if all(record.used.eta > 0.0 for records in lanes.values() for record in records):
        axes[2].set_yscale("log")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    path = plots_dir / "trajectory_loss_and_used_controls.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    os.chmod(path, 0o600)
    written.append(str(path.relative_to(output_dir)))

    for lane, records in lanes.items():
        fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.8), sharex=True)
        steps = [record.source_step for record in records]
        for method in (
            "raw_unrestricted",
            "raw_common_visible",
            "signed_noiseless",
            "signed_noisy_raw_affine",
            "signed_noisy",
        ):
            points = [
                (record.source_step, record.selections[method])
                for record in records
                if record.selections[method] is not None
            ]
            axes[0].plot(
                [step for step, _ in points],
                [selection.selected_c for _, selection in points],
                marker=".",
                label=(
                    "signed_projected_PAVA_naive_square_sensitivity"
                    if method == "signed_noisy"
                    else method
                ),
            )
            axes[1].plot(
                [step for step, _ in points],
                [selection.selected_eta for _, selection in points],
                marker=".",
                label=(
                    "signed_projected_PAVA_naive_square_sensitivity"
                    if method == "signed_noisy"
                    else method
                ),
            )
        axes[0].set_ylabel("selected C")
        axes[1].set_ylabel("selected eta")
        axes[1].set_xlabel("source step")
        axes[0].set_yscale("log")
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.legend(fontsize=7)
        fig.tight_layout()
        path = plots_dir / f"{lane}_shadow_selections.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        os.chmod(path, 0o600)
        written.append(str(path.relative_to(output_dir)))
    return written


def write_analysis(
    summary: Dict[str, Any],
    lanes: Mapping[str, Sequence[StepRecord]],
    output_dir: Path,
    *,
    plots: bool = False,
) -> Path:
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(
            f"output directory already exists; refusing to overwrite: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.tmp-{os.getpid()}"
    if staging.exists():
        raise FileExistsError(f"staging directory already exists: {staging}")
    staging.mkdir(mode=0o700)
    try:
        csv_rows = list(_csv_rows(lanes))
        _write_csv(staging / "per_step.csv", csv_rows)
        plot_files = _generate_plots(staging, lanes) if plots else []
        published = dict(summary)
        published["artifacts"] = {
            "per_step_csv": "per_step.csv",
            "plots_requested": bool(plots),
            "plot_files": plot_files,
        }
        _write_json(staging / "analysis_summary.json", published)
        os.replace(staging, destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return destination / "analysis_summary.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit fixed and lag-one adaptive NON-PRIVATE oracle C/eta trajectories"
        )
    )
    parser.add_argument(
        "--fixed-run",
        required=True,
        type=Path,
        help="fixed arm root, model_output directory, or event JSONL",
    )
    parser.add_argument(
        "--adaptive-run",
        required=True,
        type=Path,
        help="joint adaptive arm root, model_output directory, or event JSONL",
    )
    parser.add_argument(
        "--c-only-run",
        type=Path,
        help="optional C-only arm root, model_output directory, or event JSONL",
    )
    parser.add_argument(
        "--eta-only-run",
        type=Path,
        help=(
            "optional eta-component arm root, model_output directory, or event JSONL"
        ),
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--plots",
        action="store_true",
        help="write owner-only PNG trajectory and selection plots",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    summary, lanes = analyze_runs(
        args.fixed_run,
        args.adaptive_run,
        c_only_run=args.c_only_run,
        eta_only_run=args.eta_only_run,
    )
    summary_path = write_analysis(
        summary, lanes, args.output_dir, plots=bool(args.plots)
    )
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
