"""Deterministic lifecycle helpers for blockwise-persistent ZO directions.

The direction itself is represented by the same public integer seeds already
used by the OPT DP-ZO trainer.  Replaying those seeds regenerates every tensor
of ``z`` exactly, so checkpoints do not need to duplicate a model-sized random
direction.  With ``period_length=1`` this module intentionally delegates to
the historical ``direction_seeds(base_seed, global_step, count)`` sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from .runtime import direction_seeds


@dataclass(frozen=True)
class DirectionPeriod:
    """Public direction context for one optimizer step.

    ``step_in_period`` is zero based.  ``direction_seeds`` are the canonical,
    checkpointable representation of the current Gaussian direction(s).
    """

    global_step: int
    period_length: int
    period_id: int
    step_in_period: int
    direction_id: int
    direction_seeds: Tuple[int, ...]

    @property
    def is_period_start(self) -> bool:
        return self.step_in_period == 0

    @property
    def is_period_end(self) -> bool:
        return self.step_in_period + 1 == self.period_length

    def as_log_dict(self) -> Dict[str, Any]:
        return {
            "period_id": self.period_id,
            "step_in_period": self.step_in_period,
            "period_length_T": self.period_length,
            "direction_id": self.direction_id,
            "direction_seeds": list(self.direction_seeds),
            "period_start": self.is_period_start,
            "period_end": self.is_period_end,
        }


def direction_period(
    base_seed: int,
    global_step: int,
    count: int,
    period_length: int,
) -> DirectionPeriod:
    """Return the persistent direction context for ``global_step``.

    A period draws from the original DP-ZO distribution by using the original
    seed function at the period index.  Hence every step in one period replays
    the same ``z`` while different periods use independently seeded draws.
    """

    for name, value in (
        ("global_step", global_step),
        ("count", count),
        ("period_length", period_length),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if global_step < 0:
        raise ValueError("global_step must be non-negative")
    if count <= 0:
        raise ValueError("count must be positive")
    if period_length <= 0:
        raise ValueError("period_length must be positive")
    if period_length > 1 and base_seed < 0:
        raise ValueError(
            "persistent directions require a non-negative reproducible base seed"
        )

    period_id, step_in_period = divmod(global_step, period_length)
    seeds = tuple(
        int(value)
        for value in direction_seeds(base_seed, period_id, count).tolist()
    )
    return DirectionPeriod(
        global_step=global_step,
        period_length=period_length,
        period_id=period_id,
        step_in_period=step_in_period,
        direction_id=period_id,
        direction_seeds=seeds,
    )


__all__ = ["DirectionPeriod", "direction_period"]
