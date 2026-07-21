"""Runtime helpers shared by the RoBERTa and OPT experiment frontends."""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import torch
from opacus.accountants import RDPAccountant

from .mechanism import build_slack_vectors


def direction_seeds(base_seed: int, step: int, count: int) -> np.ndarray:
    """Return public perturbation seeds without touching global RNG state.

    For a non-negative ``base_seed`` this intentionally matches the legacy
    ``np.random.seed(base_seed + step); np.random.randint(...)`` sequence.
    ``-1`` requests fresh system entropy.
    """

    if count <= 0:
        raise ValueError("count must be positive")
    if step < 0:
        raise ValueError("step must be non-negative")
    if base_seed == -1:
        return np.asarray(
            [secrets.randbelow(1_000_000_000) for _ in range(count)],
            dtype=np.int64,
        )
    if base_seed < -1:
        raise ValueError("base_seed must be -1 or non-negative")
    rng = np.random.RandomState(base_seed + step)
    return rng.randint(1_000_000_000, size=count).astype(np.int64, copy=False)


def _domain_separated_seed(seed: int, domain: str) -> int:
    digest = hashlib.blake2b(f"{seed}:{domain}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def make_noise_generators(
    device: torch.device,
    *,
    mode: str,
    seed: Optional[int],
) -> Tuple[torch.Generator, torch.Generator]:
    """Create independent update/slack streams.

    Separate streams ensure that adding SlaClip coordinates does not consume
    values from the model-update stream. In reproducible mode the update stream
    is therefore exactly paired with the fixed-threshold baseline. The
    reproducible mode is deliberately labelled non-private because its seed is
    normally persisted in an experiment manifest.
    """

    if mode not in {"system", "reproducible_non_private"}:
        raise ValueError("mode must be system or reproducible_non_private")
    if mode == "system":
        if seed is not None:
            raise ValueError("system mode does not accept a persisted seed")
        update_seed = secrets.randbits(63)
        slack_seed = secrets.randbits(63)
        while slack_seed == update_seed:
            slack_seed = secrets.randbits(63)
    else:
        if seed is None or seed < 0:
            raise ValueError(
                "reproducible_non_private mode requires a non-negative seed"
            )
        update_seed = _domain_separated_seed(seed, "dp-update")
        slack_seed = _domain_separated_seed(seed, "slack")

    generator_device = device if device.type == "cuda" else torch.device("cpu")
    update_generator = torch.Generator(device=generator_device)
    slack_generator = torch.Generator(device=generator_device)
    update_generator.manual_seed(update_seed)
    slack_generator.manual_seed(slack_seed)
    return update_generator, slack_generator


def replay_batch_sampler(batch_sampler: Any, completed_steps: int) -> None:
    """Advance a deterministic batch sampler by completed mechanism steps.

    Hugging Face's generic resume logic only consumes one batch from some
    non-``RandomSampler`` epochs.  Poisson samplers own a separate generator,
    so reproducible debugging runs must replay every completed draw explicitly.
    This helper consumes indices only; it never loads or logs dataset records.
    """

    if isinstance(completed_steps, bool) or not isinstance(completed_steps, int):
        raise TypeError("completed_steps must be an integer")
    if completed_steps < 0:
        raise ValueError("completed_steps must be non-negative")

    remaining = completed_steps
    while remaining:
        iterator = iter(batch_sampler)
        advanced = 0
        while remaining:
            try:
                next(iterator)
            except StopIteration:
                break
            remaining -= 1
            advanced += 1
        if advanced == 0:
            raise RuntimeError(
                "batch sampler yielded no batches while replaying resume state"
            )


class PrivacyTracker:
    """Small RDP-accountant wrapper with a portable step-count state."""

    def __init__(self, noise_multiplier: float, sample_rate: float, delta: float):
        if noise_multiplier <= 0:
            raise ValueError("noise_multiplier must be positive")
        if not 0 < sample_rate <= 1:
            raise ValueError("sample_rate must be in (0, 1]")
        if not 0 < delta < 1:
            raise ValueError("delta must be in (0, 1)")
        self.noise_multiplier = float(noise_multiplier)
        self.sample_rate = float(sample_rate)
        self.delta = float(delta)
        self.steps = 0
        self._accountant = RDPAccountant()

    def step(self) -> None:
        self._accountant.step(
            noise_multiplier=self.noise_multiplier,
            sample_rate=self.sample_rate,
        )
        self.steps += 1

    def epsilon(self) -> float:
        if self.steps == 0:
            return 0.0
        return float(self._accountant.get_epsilon(delta=self.delta))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "noise_multiplier": self.noise_multiplier,
            "sample_rate": self.sample_rate,
            "delta": self.delta,
            "steps": self.steps,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for key, expected in (
            ("noise_multiplier", self.noise_multiplier),
            ("sample_rate", self.sample_rate),
            ("delta", self.delta),
        ):
            actual = float(state[key])
            if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(
                    f"privacy state {key}={actual} does not match {expected}"
                )
        steps = int(state["steps"])
        if steps < 0:
            raise ValueError("privacy state steps must be non-negative")
        self.steps = 0
        self._accountant = RDPAccountant()
        for _ in range(steps):
            self.step()


def non_private_diagnostics(
    coefficients: torch.Tensor,
    threshold: float,
    *,
    hist_bins: int,
    expected_batch_size: Optional[float] = None,
    released_update: Optional[torch.Tensor] = None,
    slaclip_num_bins: Optional[int] = None,
    released_slack_indicator: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Record exact private coefficient diagnostics for analysis-only runs.

    The returned values deliberately include data-dependent, pre-noise
    quantities.  They must only be written when ``logging_mode`` is
    ``diagnostic_non_private``.  ``released_update`` is the already-accounted
    model-update release; when supplied, the helper also separates its exact
    clipped aggregate and realized noise components.

    Aggregates use ``expected_batch_size`` when it is provided, matching the
    DP mechanism.  The realized batch size is used only as a convenient
    fallback for standalone diagnostics and unit tests.
    """

    if not isinstance(coefficients, torch.Tensor):
        raise TypeError("coefficients must be a torch.Tensor")
    if coefficients.ndim != 2:
        raise ValueError("coefficients must have shape [num_directions, batch]")
    if coefficients.shape[0] <= 0:
        raise ValueError("coefficients must contain at least one direction")
    if not coefficients.is_floating_point():
        raise TypeError("coefficients must use a floating dtype")
    if not bool(torch.isfinite(coefficients).all().item()):
        raise ValueError("coefficients must contain only finite values")
    if not isinstance(hist_bins, int) or isinstance(hist_bins, bool):
        raise TypeError("hist_bins must be an integer")
    if not math.isfinite(float(threshold)) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if hist_bins <= 0:
        raise ValueError("hist_bins must be positive")

    realized_batch_size = int(coefficients.shape[1])
    if expected_batch_size is None:
        normalization_denominator = float(max(realized_batch_size, 1))
        normalization_source = "realized_batch_size_fallback"
    else:
        normalization_denominator = float(expected_batch_size)
        if (
            not math.isfinite(normalization_denominator)
            or normalization_denominator <= 0
        ):
            raise ValueError("expected_batch_size must be finite and positive")
        normalization_source = "expected_batch_size"

    work_dtype = torch.float64 if coefficients.dtype == torch.float64 else torch.float32
    work = coefficients.detach().to(dtype=work_dtype)
    norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    denominator_floor = torch.finfo(work_dtype).tiny
    clip_factors = torch.clamp(
        float(threshold) / norms.clamp_min(denominator_floor), max=1.0
    )
    clipped = work * clip_factors.unsqueeze(0)
    unclipped_aggregate = work.sum(dim=1) / normalization_denominator
    clipped_aggregate = clipped.sum(dim=1) / normalization_denominator
    clipping_delta = unclipped_aggregate - clipped_aggregate

    released: Optional[torch.Tensor]
    noise_realization: Optional[torch.Tensor]
    if released_update is None:
        released = None
        noise_realization = None
    else:
        if not isinstance(released_update, torch.Tensor):
            raise TypeError("released_update must be a torch.Tensor")
        if released_update.ndim != 1 or released_update.shape[0] != work.shape[0]:
            raise ValueError("released_update must have shape [num_directions]")
        if not released_update.is_floating_point():
            raise TypeError("released_update must use a floating dtype")
        if not bool(torch.isfinite(released_update).all().item()):
            raise ValueError("released_update must contain only finite values")
        released = released_update.detach().to(device=work.device, dtype=work_dtype)
        noise_realization = released - clipped_aggregate

    def _summary(values: torch.Tensor) -> Dict[str, Optional[float]]:
        if values.numel() == 0:
            return {
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
                "rms": None,
            }
        return {
            "min": float(values.min().item()),
            "max": float(values.max().item()),
            "mean": float(values.mean().item()),
            "std": float(values.std(unbiased=False).item()),
            "rms": float(torch.sqrt(torch.mean(values.square())).item()),
        }

    def _per_direction_summary(
        values: torch.Tensor,
    ) -> Dict[str, List[Optional[float]]]:
        if values.shape[1] == 0:
            empty = [None] * int(values.shape[0])
            return {
                "min": list(empty),
                "max": list(empty),
                "mean": list(empty),
                "std": list(empty),
                "rms": list(empty),
            }

        def _values(tensor: torch.Tensor) -> List[Optional[float]]:
            return [float(value) for value in tensor.detach().cpu().tolist()]

        return {
            "min": _values(values.min(dim=1).values),
            "max": _values(values.max(dim=1).values),
            "mean": _values(values.mean(dim=1)),
            "std": _values(values.std(dim=1, unbiased=False)),
            "rms": _values(torch.sqrt(torch.mean(values.square(), dim=1))),
        }

    def _vector(values: Optional[torch.Tensor]) -> Optional[List[float]]:
        if values is None:
            return None
        return [float(value) for value in values.detach().cpu().tolist()]

    def _l2(values: Optional[torch.Tensor]) -> Optional[float]:
        if values is None:
            return None
        return float(torch.linalg.vector_norm(values).item())

    def _cosine(
        left: Optional[torch.Tensor], right: Optional[torch.Tensor]
    ) -> Optional[float]:
        if left is None or right is None:
            return None
        left_norm = torch.linalg.vector_norm(left)
        right_norm = torch.linalg.vector_norm(right)
        if left_norm.item() == 0.0 or right_norm.item() == 0.0:
            return None
        value = torch.dot(left, right) / (left_norm * right_norm)
        return float(torch.clamp(value, min=-1.0, max=1.0).item())

    unclipped_l2 = _l2(unclipped_aggregate)
    clipped_l2 = _l2(clipped_aggregate)
    clipping_delta_l2 = _l2(clipping_delta)
    released_l2 = _l2(released)
    noise_l2 = _l2(noise_realization)
    clipping_relative_l2_error = (
        None
        if unclipped_l2 in (None, 0.0) or clipping_delta_l2 is None
        else clipping_delta_l2 / unclipped_l2
    )
    signal_to_noise_ratio = (
        None if clipped_l2 is None or noise_l2 in (None, 0.0) else clipped_l2 / noise_l2
    )

    slaclip_exact: Optional[Dict[str, Any]] = None
    if slaclip_num_bins is not None:
        if isinstance(slaclip_num_bins, bool) or not isinstance(slaclip_num_bins, int):
            raise TypeError("slaclip_num_bins must be an integer")
        if slaclip_num_bins <= 0:
            raise ValueError("slaclip_num_bins must be positive")
        lambda_t = float(threshold) / math.sqrt(slaclip_num_bins)
        exact_slack_indicator = (
            build_slack_vectors(norms, float(threshold), slaclip_num_bins).sum(dim=1)
            / normalization_denominator
            / lambda_t
        )
        if released_slack_indicator is None:
            released_slack = None
            slack_noise = None
        else:
            if not isinstance(released_slack_indicator, torch.Tensor):
                raise TypeError("released_slack_indicator must be a torch.Tensor")
            if (
                released_slack_indicator.ndim != 1
                or released_slack_indicator.shape[0] != slaclip_num_bins
            ):
                raise ValueError(
                    "released_slack_indicator must have shape [slaclip_num_bins]"
                )
            if not released_slack_indicator.is_floating_point():
                raise TypeError("released_slack_indicator must use a floating dtype")
            if not bool(torch.isfinite(released_slack_indicator).all().item()):
                raise ValueError(
                    "released_slack_indicator must contain only finite values"
                )
            released_slack = released_slack_indicator.detach().to(
                device=work.device, dtype=work_dtype
            )
            slack_noise = released_slack - exact_slack_indicator
        slaclip_exact = {
            "num_bins": slaclip_num_bins,
            "lambda_t": lambda_t,
            "exact_noiseless_slack_indicator": _vector(exact_slack_indicator),
            "released_noisy_slack_indicator": _vector(released_slack),
            "slack_noise_realization": _vector(slack_noise),
            "exact_indicator_first": float(exact_slack_indicator[0].item()),
            "exact_indicator_last": float(exact_slack_indicator[-1].item()),
        }
    elif released_slack_indicator is not None:
        raise ValueError(
            "released_slack_indicator requires a positive slaclip_num_bins"
        )

    if norms.numel() == 0:
        return {
            "schema_version": 1,
            "privacy_status": "contains_exact_private_training_statistics",
            "threshold": float(threshold),
            "num_directions": int(work.shape[0]),
            "normalization_denominator": normalization_denominator,
            "normalization_source": normalization_source,
            "realized_batch_size": 0,
            "num_clipped": 0,
            "num_unclipped": 0,
            "exact_clipped_fraction": 0.0,
            "exact_unclipped_fraction": 0.0,
            "coefficient_norm_summary": _summary(norms),
            "clip_factor_summary": _summary(clip_factors),
            "per_direction_coefficient_summary": _per_direction_summary(work),
            "norm_quantiles": {},
            "normalized_norm_histogram": [0] * (hist_bins + 1),
            "normalized_norm_histogram_spec": {
                "in_range_edges": [index / hist_bins for index in range(hist_bins + 1)],
                "overflow_condition": "coefficient_norm / threshold > 1",
            },
            "unclipped_normalized_aggregate_l2_norm": unclipped_l2,
            "clipped_normalized_aggregate_l2_norm": clipped_l2,
            "clipping_delta_l2_norm": clipping_delta_l2,
            "clipping_relative_l2_error": clipping_relative_l2_error,
            "unclipped_to_clipped_cosine": _cosine(
                unclipped_aggregate, clipped_aggregate
            ),
            "released_update_l2_norm": released_l2,
            "noise_realization_l2_norm": noise_l2,
            "clipped_to_released_cosine": _cosine(clipped_aggregate, released),
            "realized_signal_to_noise_l2_ratio": signal_to_noise_ratio,
            "per_example_coefficient_norms": [],
            "direction_vectors": {
                "unclipped_normalized_aggregate": _vector(unclipped_aggregate),
                "clipped_normalized_aggregate": _vector(clipped_aggregate),
                "clipping_delta": _vector(clipping_delta),
                "released_update": _vector(released),
                "noise_realization": _vector(noise_realization),
            },
            "slaclip_exact_diagnostics": slaclip_exact,
        }

    ratios = norms / float(threshold)
    in_range = torch.clamp(ratios[ratios <= 1.0], min=0.0, max=1.0)
    histogram = torch.histc(in_range, bins=hist_bins, min=0.0, max=1.0).to(torch.int64)
    overflow = int((ratios > 1.0).sum().item())
    histogram_values = [int(value) for value in histogram.cpu().tolist()] + [overflow]
    quantile_levels = torch.tensor(
        [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
        device=norms.device,
    )
    quantiles = torch.quantile(norms, quantile_levels)
    num_clipped = int((norms > threshold).sum().item())
    return {
        "schema_version": 1,
        "privacy_status": "contains_exact_private_training_statistics",
        "threshold": float(threshold),
        "num_directions": int(work.shape[0]),
        "normalization_denominator": normalization_denominator,
        "normalization_source": normalization_source,
        "realized_batch_size": realized_batch_size,
        "num_clipped": num_clipped,
        "num_unclipped": realized_batch_size - num_clipped,
        "exact_clipped_fraction": float(num_clipped / realized_batch_size),
        "exact_unclipped_fraction": float(
            (realized_batch_size - num_clipped) / realized_batch_size
        ),
        "coefficient_norm_summary": _summary(norms),
        "clip_factor_summary": _summary(clip_factors),
        "per_direction_coefficient_summary": _per_direction_summary(work),
        "norm_quantiles": {
            name: float(value)
            for name, value in zip(
                ("p10", "p25", "p50", "p75", "p90", "p95", "p99"),
                quantiles.cpu().tolist(),
            )
        },
        "normalized_norm_histogram": histogram_values,
        "normalized_norm_histogram_spec": {
            "in_range_edges": [index / hist_bins for index in range(hist_bins + 1)],
            "overflow_condition": "coefficient_norm / threshold > 1",
        },
        "unclipped_normalized_aggregate_l2_norm": unclipped_l2,
        "clipped_normalized_aggregate_l2_norm": clipped_l2,
        "clipping_delta_l2_norm": clipping_delta_l2,
        "clipping_relative_l2_error": clipping_relative_l2_error,
        "unclipped_to_clipped_cosine": _cosine(unclipped_aggregate, clipped_aggregate),
        "released_update_l2_norm": released_l2,
        "noise_realization_l2_norm": noise_l2,
        "clipped_to_released_cosine": _cosine(clipped_aggregate, released),
        "realized_signal_to_noise_l2_ratio": signal_to_noise_ratio,
        "per_example_coefficient_norms": _vector(norms),
        "direction_vectors": {
            "unclipped_normalized_aggregate": _vector(unclipped_aggregate),
            "clipped_normalized_aggregate": _vector(clipped_aggregate),
            "clipping_delta": _vector(clipping_delta),
            "released_update": _vector(released),
            "noise_realization": _vector(noise_realization),
        },
        "slaclip_exact_diagnostics": slaclip_exact,
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "value"):
        return value.value
    return str(value)


class RunArtifacts:
    """Write resolved metadata, JSONL events, and resumable DP state."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "privacy_events.jsonl"
        self.metadata_path = self.output_dir / "resolved_config.json"
        self.state_path = self.output_dir / "dp_runtime_state.pt"

    def write_metadata(self, metadata: Dict[str, Any]) -> None:
        tmp_path = self.metadata_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            json.dump(metadata, handle, indent=2, sort_keys=True, default=_json_default)
            handle.write("\n")
        os.replace(tmp_path, self.metadata_path)

    def append_event(self, event: Dict[str, Any]) -> None:
        with self.events_path.open("a", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(json.dumps(event, sort_keys=True, default=_json_default))
            handle.write("\n")

    def save_state(
        self,
        *,
        global_step: int,
        mechanism_state: Dict[str, Any],
        privacy_state: Dict[str, Any],
        privacy_contract: Mapping[str, Any],
    ) -> None:
        if isinstance(global_step, bool) or not isinstance(global_step, int):
            raise TypeError("global_step must be an integer")
        if global_step <= 0:
            raise ValueError("global_step must be positive")
        if not isinstance(privacy_state, Mapping):
            raise TypeError("privacy_state must be a mapping")
        accounted_steps = privacy_state.get("steps")
        if isinstance(accounted_steps, bool) or not isinstance(accounted_steps, int):
            raise TypeError("privacy_state.steps must be an integer")
        if accounted_steps != global_step:
            raise ValueError(
                "privacy_state.steps must equal global_step before committing state"
            )
        tmp_path = self.state_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "schema_version": 2,
                "global_step": int(global_step),
                "mechanism": mechanism_state,
                "privacy": privacy_state,
                "privacy_contract": dict(privacy_contract),
            },
            tmp_path,
        )
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, self.state_path)

    def load_state(self) -> Optional[Dict[str, Any]]:
        if not self.state_path.exists():
            return None
        state = torch.load(self.state_path, map_location="cpu")
        if not isinstance(state, dict) or state.get("schema_version") != 2:
            raise RuntimeError(
                "unsupported or incomplete DP runtime state; refusing an unsafe resume"
            )
        global_step = state.get("global_step")
        privacy_state = state.get("privacy")
        if (
            isinstance(global_step, bool)
            or not isinstance(global_step, int)
            or global_step <= 0
            or not isinstance(privacy_state, Mapping)
            or isinstance(privacy_state.get("steps"), bool)
            or not isinstance(privacy_state.get("steps"), int)
            or privacy_state.get("steps") != global_step
        ):
            raise RuntimeError(
                "DP runtime state must bind privacy accountant steps to global_step"
            )
        return state

    def event_steps(self) -> List[int]:
        """Read and validate the monotone step sequence in the privacy ledger."""

        if not self.events_path.exists():
            return []
        steps: List[int] = []
        with self.events_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    step = event["step"]
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"invalid privacy ledger entry at line {line_number}"
                    ) from exc
                if isinstance(step, bool) or not isinstance(step, int):
                    raise RuntimeError(
                        f"invalid privacy ledger entry at line {line_number}"
                    )
                if step <= 0:
                    raise RuntimeError("privacy ledger steps must be positive")
                if steps and step <= steps[-1]:
                    raise RuntimeError(
                        "privacy ledger steps must be strictly increasing; "
                        "a duplicate can indicate an unaccounted repeated release"
                    )
                previous_step = steps[-1] if steps else 0
                if event.get("event_type") == "audit_gap_marker":
                    missing_after = event.get("missing_event_steps_after")
                    committed_steps = event.get("committed_accountant_steps")
                    if (
                        isinstance(missing_after, bool)
                        or not isinstance(missing_after, int)
                        or isinstance(committed_steps, bool)
                        or not isinstance(committed_steps, int)
                        or missing_after != previous_step
                        or committed_steps != step
                    ):
                        raise RuntimeError("invalid audit gap marker in privacy ledger")
                elif step != previous_step + 1:
                    raise RuntimeError(
                        "ordinary privacy ledger events must have contiguous steps"
                    )
                steps.append(step)
        return steps


__all__ = [
    "PrivacyTracker",
    "RunArtifacts",
    "direction_seeds",
    "make_noise_generators",
    "non_private_diagnostics",
    "replay_batch_sampler",
]
