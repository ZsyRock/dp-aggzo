#!/usr/bin/env python3
"""Gate a fresh frozen-state factorized Signed-SlaClip audit.

The C-only, eta-only, and joint conclusions are intentionally separate.  In
particular, failure to identify eta cannot be hidden by a good C action, and it
does not erase a scientifically useful C-only result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


def _load(path: Path) -> Mapping[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(
            stream,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant: {token}")
            ),
        )
    if not isinstance(value, Mapping):
        raise ValueError("aggregate root must be an object")
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _metric(
    primary: Mapping[str, Any], method: str, family: str
) -> Mapping[str, Any] | None:
    value = primary.get(f"{method}:{family}")
    return value if isinstance(value, Mapping) else None


def _axis(row: Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    if row is None:
        return {}
    value = row.get(name)
    return value if isinstance(value, Mapping) else {}


def _check(name: str, observed: Any, required: str, passed: bool) -> dict[str, Any]:
    return {
        "name": name,
        "observed": observed,
        "required": required,
        "passed": bool(passed),
    }


def evaluate(summary: Mapping[str, Any]) -> dict[str, Any]:
    factorized = summary.get("factorized")
    if not isinstance(factorized, Mapping):
        raise ValueError("aggregate lacks factorized results")
    primary = factorized.get("primary_actual_noise_all_anchor_metrics")
    if not isinstance(primary, Mapping):
        raise ValueError("factorized aggregate lacks primary metrics")

    state_count = summary.get("input_state_count")
    raw_c = _metric(primary, "raw_exact", "c_only")
    noiseless_c = _metric(primary, "noiseless_signed", "c_only")
    noisy_c = _metric(primary, "noisy_raw_debiased", "c_only")
    pava_c = _metric(primary, "noisy_pava_plugin", "c_only")
    raw_eta = _metric(primary, "raw_exact", "eta_only")
    noiseless_eta = _metric(primary, "noiseless_signed", "eta_only")
    noisy_eta = _metric(primary, "noisy_raw_debiased", "eta_only")
    pava_eta = _metric(primary, "noisy_pava_plugin", "eta_only")
    raw_joint = _metric(primary, "raw_exact", "joint")
    noiseless_joint = _metric(primary, "noiseless_signed", "joint")
    noisy_joint = _metric(primary, "noisy_raw_debiased", "joint")
    pava_joint = _metric(primary, "noisy_pava_plugin", "joint")
    required_rows = (
        raw_c,
        noiseless_c,
        noisy_c,
        raw_eta,
        noiseless_eta,
        noisy_eta,
        raw_joint,
        noiseless_joint,
        noisy_joint,
        pava_c,
        pava_eta,
        pava_joint,
    )
    coverage = all(row is not None for row in required_rows)

    support = raw_c.get("truth_C_distinct_state_support", {}) if raw_c else {}
    c_state_support = {
        action: int(support.get(action, 0))
        for action in ("decrease", "hold", "expand")
    }
    c_classes_supported = min(c_state_support.values()) >= 3
    headroom = _finite(
        raw_c.get("mean_oracle_local_loss_headroom_vs_hold") if raw_c else None
    )

    def action_gate(
        row: Mapping[str, Any] | None,
        *,
        axis_name: str,
        prefix: str,
        require_loss: bool,
    ) -> tuple[bool, list[dict[str, Any]]]:
        axis = _axis(row, axis_name)
        valid = _finite(row.get("valid_decision_rate") if row else None)
        accuracy = _finite(axis.get("accuracy"))
        balanced = _finite(axis.get("balanced_accuracy"))
        majority = _finite(
            row.get(
                "majority_truth_C_baseline_accuracy"
                if axis_name == "c_axis"
                else "majority_truth_eta_baseline_accuracy"
            )
            if row
            else None
        )
        required_accuracy = (
            max(0.55, majority + 0.10) if majority is not None else None
        )
        regret = _finite(
            row.get("mean_regret_fraction_of_headroom") if row else None
        )
        delta = _finite(row.get("mean_vs_hold_loss_delta") if row else None)
        nonworse = _finite(
            row.get("probability_nonworse_than_hold") if row else None
        )
        improve = _finite(
            row.get("probability_improves_over_hold_when_oracle_moves")
            if row
            else None
        )
        checks = [
            _check(f"{prefix}.valid", valid, ">=0.9", valid is not None and valid >= 0.9),
            _check(
                f"{prefix}.balanced_accuracy",
                balanced,
                ">=0.6",
                balanced is not None and balanced >= 0.6,
            ),
            _check(
                f"{prefix}.accuracy_beats_majority",
                accuracy,
                f">={required_accuracy}" if required_accuracy is not None else "defined",
                accuracy is not None
                and required_accuracy is not None
                and accuracy >= required_accuracy,
            ),
        ]
        if require_loss:
            checks.extend(
                [
                    _check(
                        f"{prefix}.regret_fraction",
                        regret,
                        "<=0.5",
                        regret is not None and regret <= 0.5,
                    ),
                    _check(
                        f"{prefix}.mean_vs_hold_loss",
                        delta,
                        "<=0",
                        delta is not None and delta <= 0.0,
                    ),
                    _check(
                        f"{prefix}.nonworse",
                        nonworse,
                        ">=0.6",
                        nonworse is not None and nonworse >= 0.6,
                    ),
                    _check(
                        f"{prefix}.improves_when_oracle_moves",
                        improve,
                        ">=0.55",
                        improve is not None and improve >= 0.55,
                    ),
                ]
            )
        return all(row["passed"] for row in checks), checks

    def joint_gate(
        row: Mapping[str, Any] | None, *, prefix: str
    ) -> tuple[bool, list[dict[str, Any]]]:
        c_axis = _axis(row, "c_axis")
        eta_axis = _axis(row, "eta_axis")
        valid = _finite(row.get("valid_decision_rate") if row else None)
        exact = _finite(row.get("exact_pair_accuracy") if row else None)
        pair_majority = _finite(
            row.get("majority_truth_context_baseline_accuracy") if row else None
        )
        required_exact = (
            max(0.55, pair_majority + 0.10) if pair_majority is not None else None
        )
        c_balanced = _finite(c_axis.get("balanced_accuracy"))
        eta_balanced = _finite(eta_axis.get("balanced_accuracy"))
        regret = _finite(
            row.get("mean_regret_fraction_of_headroom") if row else None
        )
        delta = _finite(row.get("mean_vs_hold_loss_delta") if row else None)
        nonworse = _finite(
            row.get("probability_nonworse_than_hold") if row else None
        )
        improve = _finite(
            row.get("probability_improves_over_hold_when_oracle_moves")
            if row
            else None
        )
        checks = [
            _check(f"{prefix}.valid", valid, ">=0.9", valid is not None and valid >= 0.9),
            _check(
                f"{prefix}.exact_pair_accuracy_beats_majority",
                exact,
                f">={required_exact}" if required_exact is not None else "defined",
                exact is not None
                and required_exact is not None
                and exact >= required_exact,
            ),
            _check(
                f"{prefix}.C_balanced_accuracy",
                c_balanced,
                ">=0.6",
                c_balanced is not None and c_balanced >= 0.6,
            ),
            _check(
                f"{prefix}.eta_balanced_accuracy",
                eta_balanced,
                ">=0.6",
                eta_balanced is not None and eta_balanced >= 0.6,
            ),
            _check(
                f"{prefix}.regret_fraction",
                regret,
                "<=0.5",
                regret is not None and regret <= 0.5,
            ),
            _check(
                f"{prefix}.mean_vs_hold_loss",
                delta,
                "<=0",
                delta is not None and delta <= 0.0,
            ),
            _check(
                f"{prefix}.nonworse",
                nonworse,
                ">=0.6",
                nonworse is not None and nonworse >= 0.6,
            ),
            _check(
                f"{prefix}.improves_when_oracle_moves",
                improve,
                ">=0.55",
                improve is not None and improve >= 0.55,
            ),
        ]
        return all(check["passed"] for check in checks), checks

    raw_c_pass, raw_c_checks = action_gate(
        raw_c, axis_name="c_axis", prefix="C.raw", require_loss=True
    )
    noiseless_c_pass, noiseless_c_checks = action_gate(
        noiseless_c,
        axis_name="c_axis",
        prefix="C.noiseless",
        require_loss=True,
    )
    noisy_c_pass, noisy_c_checks = action_gate(
        noisy_c, axis_name="c_axis", prefix="C.noisy", require_loss=True
    )

    eta_truth = raw_eta.get("truth_eta_context_support", {}) if raw_eta else {}
    eta_move_contexts = sum(
        int(count) for action, count in eta_truth.items() if action != "hold"
    )
    raw_eta_pass, raw_eta_checks = action_gate(
        raw_eta, axis_name="eta_axis", prefix="eta.raw", require_loss=True
    )
    noiseless_eta_pass, noiseless_eta_checks = action_gate(
        noiseless_eta,
        axis_name="eta_axis",
        prefix="eta.noiseless",
        require_loss=True,
    )
    noisy_eta_pass, noisy_eta_checks = action_gate(
        noisy_eta, axis_name="eta_axis", prefix="eta.noisy", require_loss=True
    )
    eta_identified = (
        eta_move_contexts >= 3
        and raw_eta_pass
        and noiseless_eta_pass
        and noisy_eta_pass
    )

    raw_joint_pass, raw_joint_checks = joint_gate(raw_joint, prefix="joint.raw")
    noiseless_joint_pass, noiseless_joint_checks = joint_gate(
        noiseless_joint, prefix="joint.noiseless"
    )
    noisy_joint_pass, noisy_joint_checks = joint_gate(
        noisy_joint, prefix="joint.noisy"
    )
    joint_eta_support = (
        raw_joint.get("truth_eta_distinct_state_support", {}) if raw_joint else {}
    )
    joint_eta_move_state_support = max(
        (int(count) for action, count in joint_eta_support.items() if action != "hold"),
        default=0,
    )
    joint_eta_moves_supported = joint_eta_move_state_support >= 3

    design_checks = [
        _check(
            "design.fresh_state_count",
            state_count,
            ">=9",
            isinstance(state_count, int) and not isinstance(state_count, bool) and state_count >= 9,
        ),
        _check("design.metric_coverage", coverage, "true", coverage),
        _check(
            "design.C_action_distinct_state_support",
            c_state_support,
            "each>=3",
            c_classes_supported,
        ),
        _check(
            "design.oracle_move_headroom",
            headroom,
            ">=0.0005",
            headroom is not None and headroom >= 0.0005,
        ),
    ]
    design_pass = all(row["passed"] for row in design_checks)
    c_only_pass = design_pass and raw_c_pass and noiseless_c_pass and noisy_c_pass
    joint_support_check = _check(
        "design.joint_eta_move_distinct_state_support",
        joint_eta_move_state_support,
        ">=3",
        joint_eta_moves_supported,
    )
    joint_pass = (
        design_pass
        and joint_eta_moves_supported
        and raw_joint_pass
        and noiseless_joint_pass
        and noisy_joint_pass
    )
    checks = (
        design_checks
        + [joint_support_check]
        + raw_c_checks
        + noiseless_c_checks
        + noisy_c_checks
        + raw_eta_checks
        + noiseless_eta_checks
        + noisy_eta_checks
        + raw_joint_checks
        + noiseless_joint_checks
        + noisy_joint_checks
    )
    return {
        "schema_version": 1,
        "gate": "fresh_factorized_local_action",
        "passed": c_only_pass,
        "c_only_go": c_only_pass,
        "eta_identified": eta_identified,
        "joint_ceta_go": joint_pass,
        "subgates": {
            "design_and_oracle_support": design_pass,
            "raw_C_only": raw_c_pass,
            "noiseless_Signed_C_only": noiseless_c_pass,
            "actual_noise_single_release_C_only": noisy_c_pass,
            "eta_identifiability": eta_identified,
            "joint_C_eta": joint_pass,
            "PAVA_projection_sensitivity_available": all(
                row is not None for row in (pava_c, pava_eta, pava_joint)
            ),
        },
        "checks": checks,
        "observed": {
            "fresh_state_count": state_count,
            "C_truth_distinct_state_support": c_state_support,
            "mean_C_move_headroom": headroom,
            "eta_move_context_count": eta_move_contexts,
            "joint_eta_move_distinct_state_support": joint_eta_move_state_support,
        },
        "interpretation": (
            "C-only and joint C/eta are separate gates. Joint C/eta uses the initial "
            "eta as a curvature-scale calibration and requires correct paired C/eta "
            "actions; it does not require eta-only identifiability at fixed C."
        ),
        "eta_identifiability_limitation": (
            "The rolling moment anchor makes eta-only hold optimal by construction at "
            "fixed C. Any joint claim is conditional on the supplied initial eta "
            "calibration and concerns eta changes coupled to C, not independent eta control."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-c-pass", action="store_true")
    args = parser.parse_args(argv)
    result = evaluate(_load(args.input))
    result["input"] = str(args.input.resolve())
    result["input_aggregate_sha256"] = _sha256(args.input)
    _atomic_json(args.output, result)
    if args.require_c_pass and not result["c_only_go"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
