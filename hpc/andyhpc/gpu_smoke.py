#!/usr/bin/env python3
"""Small CUDA smoke for the shared baseline/SlaClip release mechanism."""

from __future__ import annotations

import json

import torch

from dp_aggzo import DPAggZOMechanism


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable inside the allocated job")

    device = torch.device("cuda", 0)
    torch.manual_seed(17)
    coefficients = torch.randn(64, 32, device=device)
    reports = []
    for method in ("baseline", "slaclip"):
        mechanism = DPAggZOMechanism(
            method=method,
            clip_threshold=5.0,
            noise_multiplier=1.0,
            expected_batch_size=32.0,
            num_bins=8 if method == "slaclip" else None,
            eta=0.2,
            beta=0.5,
            seed=123,
        )
        release = mechanism.release(coefficients)
        if release.update.device.type != "cuda":
            raise RuntimeError("mechanism update left the CUDA device")
        if not bool(torch.isfinite(release.update).all().item()):
            raise RuntimeError("mechanism produced a non-finite update")
        if method == "baseline" and release.threshold_next != 5.0:
            raise RuntimeError("baseline threshold changed unexpectedly")
        if method == "slaclip" and release.slack_indicator is None:
            raise RuntimeError("SlaClip did not produce its joint slack release")
        reports.append(
            {
                "method": method,
                "update_norm": float(torch.linalg.vector_norm(release.update).item()),
                "threshold_used": release.threshold_used,
                "threshold_next": release.threshold_next,
                "noise_std": release.noise_std,
            }
        )

    torch.cuda.synchronize(device)
    properties = torch.cuda.get_device_properties(device)
    print(
        json.dumps(
            {
                "status": "pass",
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "device": properties.name,
                "compute_capability": [properties.major, properties.minor],
                "total_memory_bytes": properties.total_memory,
                "mechanisms": reports,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
