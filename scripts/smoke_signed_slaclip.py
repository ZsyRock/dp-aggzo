#!/usr/bin/env python3
"""Tiny CPU/CUDA smoke for signed SlaClip without model or data downloads."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dp_aggzo.mechanism import DPAggZOMechanism
from dp_aggzo.runtime import PrivacyTracker
from dp_aggzo.signed_slaclip import SignedSlaClipConfig


def _mechanism(
    method: str,
    device: torch.device,
    signed: SignedSlaClipConfig,
    *,
    noise_multiplier: float = 0.8,
):
    update_generator = torch.Generator(device=device).manual_seed(8001)
    slack_generator = torch.Generator(device=device).manual_seed(9001)
    return DPAggZOMechanism(
        method=method,
        clip_threshold=2.0,
        noise_multiplier=noise_multiplier,
        expected_batch_size=8.0,
        num_bins=None,
        c_min=1e-6,
        c_max=1e12,
        update_generator=update_generator,
        slack_generator=slack_generator,
        signed_slaclip=signed,
    )


def run(device: torch.device) -> dict:
    fixed = SignedSlaClipConfig(enabled=True, num_bins=40)
    baseline = _mechanism(
        "baseline", device, SignedSlaClipConfig(enabled=False)
    )
    signed = _mechanism("slaclip", device, fixed)
    baseline_accountant = PrivacyTracker(0.8, 0.1, 1e-5)
    signed_accountant = PrivacyTracker(0.8, 0.1, 1e-5)
    baseline_parameter = torch.tensor([1.0, -2.0, 0.5], device=device)
    signed_parameter = baseline_parameter.clone()
    public_direction = torch.tensor([0.25, -1.5, 2.0], device=device)
    learning_rate = 0.03
    inputs = [
        torch.tensor(
            [[-3.0, -0.5, 0.0, 0.25, 1.0, 4.0]],
            dtype=torch.float32,
            device=device,
        ),
        torch.empty((1, 0), dtype=torch.float32, device=device),
        torch.tensor([[0.1, -0.2, 2.2]], dtype=torch.float32, device=device),
    ]
    fixed_rows = []
    for coefficients in inputs:
        baseline_release = baseline.release(coefficients)
        signed_release = signed.release(coefficients)
        baseline_accountant.step()
        signed_accountant.step()
        torch.testing.assert_close(
            signed_release.update, baseline_release.update, rtol=0, atol=0
        )
        baseline_parameter.sub_(
            learning_rate * baseline_release.update[0] * public_direction
        )
        signed_parameter.sub_(
            learning_rate * signed_release.update[0] * public_direction
        )
        fixed_rows.append(
            {
                "C_used": signed_release.threshold_used,
                "C_next": signed_release.threshold_next,
                "main": float(signed_release.update[0].item()),
                "joint_dimension": signed_release.diagnostics["signed_slaclip"][
                    "joint_release_dimension"
                ],
            }
        )
    if baseline_accountant.steps != len(inputs) or signed_accountant.steps != len(inputs):
        raise RuntimeError("each release must advance each accountant exactly once")
    torch.testing.assert_close(signed_parameter, baseline_parameter, rtol=0, atol=0)

    adaptive_config = SignedSlaClipConfig(
        enabled=True,
        num_bins=40,
        controller_enabled=True,
        tail_mode="absolute",
        m_plus_lower=0.0,
        m_plus_upper=0.0,
        m_minus_lower=0.0,
        m_minus_upper=0.0,
        epsilon=0.0,
        relative_epsilon=False,
        ema_rate=0.5,
        min_c=1e-6,
        max_c=1e12,
        max_relative_change=0.25,
    )
    adaptive = _mechanism(
        "slaclip", device, adaptive_config, noise_multiplier=0.0
    )
    adaptive_input = torch.zeros((1, 8), dtype=torch.float32, device=device)
    first = adaptive.release(adaptive_input)
    second = adaptive.release(adaptive_input)
    if second.threshold_used != first.threshold_next:
        raise RuntimeError("C_{t+1} was not used by the next release")
    if first.threshold_next == first.threshold_used:
        raise RuntimeError("adaptive smoke did not exercise a threshold change")
    if first.diagnostics["signed_slaclip"]["accountant_steps_for_joint_release"] != 1:
        raise RuntimeError("signed joint release was not labelled as one accountant step")
    return {
        "ok": True,
        "device": str(device),
        "fixed_main_coordinate_regression": fixed_rows,
        "fixed_accountant_steps": signed_accountant.steps,
        "toy_model_update_max_abs_difference": float(
            (signed_parameter - baseline_parameter).abs().max().item()
        ),
        "adaptive": {
            "first_C_used": first.threshold_used,
            "first_C_next": first.threshold_next,
            "second_C_used": second.threshold_used,
            "second_C_next": second.threshold_next,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    print(json.dumps(run(torch.device(args.device)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
