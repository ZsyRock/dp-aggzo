import numpy as np
import pytest

from dp_aggzo.periodic_direction import direction_period
from dp_aggzo.runtime import direction_seeds


def test_t1_is_exact_legacy_direction_seed_sequence() -> None:
    for step in range(12):
        context = direction_period(731, step, count=3, period_length=1)
        expected = direction_seeds(731, step, count=3)
        assert context.period_id == step
        assert context.step_in_period == 0
        assert context.is_period_start and context.is_period_end
        assert np.array_equal(np.asarray(context.direction_seeds), expected)


@pytest.mark.parametrize("period_length", [2, 4, 8, 16])
def test_direction_is_constant_inside_period_and_changes_at_boundary(
    period_length: int,
) -> None:
    first = direction_period(991, 0, count=1, period_length=period_length)
    for step in range(period_length):
        current = direction_period(
            991, step, count=1, period_length=period_length
        )
        assert current.direction_seeds == first.direction_seeds
        assert current.period_id == 0
        assert current.step_in_period == step

    second = direction_period(
        991, period_length, count=1, period_length=period_length
    )
    assert second.period_id == 1
    assert second.step_in_period == 0
    assert second.direction_seeds == tuple(direction_seeds(991, 1, 1))
    assert second.direction_seeds != first.direction_seeds


@pytest.mark.parametrize("period_length", [1, 2, 4, 8, 16])
def test_all_t_share_the_same_period_start_direction_stream(
    period_length: int,
) -> None:
    for period_id in range(6):
        current = direction_period(
            44,
            period_id * period_length,
            count=2,
            period_length=period_length,
        )
        t1_reference = direction_period(
            44, period_id, count=2, period_length=1
        )
        assert current.direction_seeds == t1_reference.direction_seeds


def test_persistent_period_rejects_unpersisted_entropy_seed() -> None:
    with pytest.raises(ValueError, match="non-negative reproducible"):
        direction_period(-1, 0, count=1, period_length=2)
