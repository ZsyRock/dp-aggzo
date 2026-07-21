import json
import stat
import numpy as np
import pytest
import torch
from opacus.utils.uniform_sampler import UniformWithReplacementSampler

from dp_aggzo.runtime import (
    PrivacyTracker,
    RunArtifacts,
    direction_seeds,
    make_noise_generators,
    non_private_diagnostics,
    replay_batch_sampler,
)


def test_direction_seeds_match_legacy_sequence_without_global_side_effects() -> None:
    np.random.seed(999)
    before = np.random.get_state()
    actual = direction_seeds(100, step=7, count=4)
    after = np.random.get_state()

    legacy_rng = np.random.RandomState(107)
    expected = legacy_rng.randint(1_000_000_000, size=4)
    assert np.array_equal(actual, expected)
    assert all(
        np.array_equal(left, right) if isinstance(left, np.ndarray) else left == right
        for left, right in zip(before, after)
    )


def test_reproducible_noise_stream_is_domain_separated_and_repeatable() -> None:
    update_a, slack_a = make_noise_generators(
        torch.device("cpu"), mode="reproducible_non_private", seed=123
    )
    update_b, slack_b = make_noise_generators(
        torch.device("cpu"), mode="reproducible_non_private", seed=123
    )

    update_draw_a = torch.randn(8, generator=update_a)
    update_draw_b = torch.randn(8, generator=update_b)
    slack_draw_a = torch.randn(8, generator=slack_a)
    slack_draw_b = torch.randn(8, generator=slack_b)

    assert torch.equal(update_draw_a, update_draw_b)
    assert torch.equal(slack_draw_a, slack_draw_b)
    assert not torch.equal(update_draw_a, slack_draw_a)


def test_replay_batch_sampler_reaches_the_exact_next_draw_across_epochs() -> None:
    class FixedEpochSampler:
        def __init__(self, seed: int, batches_per_epoch: int):
            self.generator = torch.Generator().manual_seed(seed)
            self.batches_per_epoch = batches_per_epoch

        def __iter__(self):
            for _ in range(self.batches_per_epoch):
                yield torch.rand(6, generator=self.generator)

    uninterrupted = FixedEpochSampler(seed=77, batches_per_epoch=3)
    uninterrupted_draws = []
    for _ in range(3):
        uninterrupted_draws.extend(list(uninterrupted))

    resumed = FixedEpochSampler(seed=77, batches_per_epoch=3)
    replay_batch_sampler(resumed, completed_steps=7)
    actual_next = next(iter(resumed))

    torch.testing.assert_close(actual_next, uninterrupted_draws[7])


def test_replay_matches_opacus_poisson_sampler_across_epoch_boundaries() -> None:
    def make_sampler():
        return UniformWithReplacementSampler(
            num_samples=20,
            sample_rate=0.25,
            generator=torch.Generator().manual_seed(902),
        )

    uninterrupted = make_sampler()
    draws = []
    while len(draws) <= 7:
        draws.extend(list(uninterrupted))

    resumed = make_sampler()
    replay_batch_sampler(resumed, completed_steps=7)

    assert next(iter(resumed)) == draws[7]


def test_privacy_tracker_round_trip() -> None:
    tracker = PrivacyTracker(noise_multiplier=1.5, sample_rate=0.01, delta=1e-5)
    for _ in range(7):
        tracker.step()
    state = tracker.state_dict()

    restored = PrivacyTracker(noise_multiplier=1.5, sample_rate=0.01, delta=1e-5)
    restored.load_state_dict(state)

    assert restored.steps == 7
    assert restored.epsilon() == pytest.approx(tracker.epsilon())


def test_non_private_histogram_has_overflow_without_double_counting() -> None:
    coefficients = torch.tensor([[0.0, 0.5, 1.0, 2.0]])
    diagnostics = non_private_diagnostics(coefficients, 1.0, hist_bins=2)

    assert diagnostics["realized_batch_size"] == 4
    assert sum(diagnostics["normalized_norm_histogram"]) == 4
    assert diagnostics["normalized_norm_histogram"][-1] == 1
    assert diagnostics["exact_clipped_fraction"] == pytest.approx(0.25)


def test_non_private_diagnostics_expose_exact_clipping_and_noise_decomposition() -> (
    None
):
    coefficients = torch.tensor([[3.0, 0.0], [4.0, 2.0]])
    clipped_aggregate = torch.tensor([1.2, 2.6])
    released_update = clipped_aggregate + torch.tensor([0.1, -0.2])

    diagnostics = non_private_diagnostics(
        coefficients,
        4.0,
        hist_bins=4,
        expected_batch_size=2.0,
        released_update=released_update,
        slaclip_num_bins=4,
        released_slack_indicator=torch.zeros(4),
    )

    assert diagnostics["privacy_status"] == (
        "contains_exact_private_training_statistics"
    )
    assert diagnostics["num_directions"] == 2
    assert diagnostics["realized_batch_size"] == 2
    assert diagnostics["num_clipped"] == 1
    assert diagnostics["num_unclipped"] == 1
    assert diagnostics["exact_clipped_fraction"] == pytest.approx(0.5)
    assert diagnostics["exact_unclipped_fraction"] == pytest.approx(0.5)
    assert diagnostics["per_example_coefficient_norms"] == pytest.approx([5.0, 2.0])
    assert diagnostics["coefficient_norm_summary"] == pytest.approx(
        {
            "min": 2.0,
            "max": 5.0,
            "mean": 3.5,
            "std": 1.5,
            "rms": (29.0 / 2.0) ** 0.5,
        }
    )
    assert diagnostics["direction_vectors"][
        "unclipped_normalized_aggregate"
    ] == pytest.approx([1.5, 3.0])
    assert diagnostics["direction_vectors"][
        "clipped_normalized_aggregate"
    ] == pytest.approx([1.2, 2.6])
    assert diagnostics["direction_vectors"]["clipping_delta"] == pytest.approx(
        [0.3, 0.4]
    )
    assert diagnostics["direction_vectors"]["noise_realization"] == pytest.approx(
        [0.1, -0.2]
    )
    assert diagnostics["clipping_delta_l2_norm"] == pytest.approx(0.5)
    assert diagnostics["noise_realization_l2_norm"] == pytest.approx(5**0.5 / 10)
    assert diagnostics["slaclip_exact_diagnostics"]["num_bins"] == 4
    assert (
        len(diagnostics["slaclip_exact_diagnostics"]["exact_noiseless_slack_indicator"])
        == 4
    )


def test_non_private_diagnostics_handle_empty_poisson_batch() -> None:
    diagnostics = non_private_diagnostics(
        torch.empty((3, 0)),
        2.0,
        hist_bins=2,
        expected_batch_size=4.0,
        released_update=torch.tensor([0.1, -0.2, 0.3]),
    )

    assert diagnostics["realized_batch_size"] == 0
    assert diagnostics["per_example_coefficient_norms"] == []
    assert diagnostics["coefficient_norm_summary"]["mean"] is None
    assert diagnostics["direction_vectors"]["clipped_normalized_aggregate"] == [
        0.0,
        0.0,
        0.0,
    ]
    assert diagnostics["direction_vectors"]["noise_realization"] == pytest.approx(
        [0.1, -0.2, 0.3]
    )


def test_runtime_state_round_trip_binds_the_privacy_contract(tmp_path) -> None:
    artifacts = RunArtifacts(str(tmp_path))
    contract = {"privacy_rng_mode": "system", "logging_mode": "dp_safe"}
    artifacts.save_state(
        global_step=3,
        mechanism_state={"clip_threshold": 2.0},
        privacy_state={"steps": 3},
        privacy_contract=contract,
    )

    state = artifacts.load_state()
    assert state["schema_version"] == 2
    assert state["global_step"] == 3
    assert state["privacy_contract"] == contract


def test_runtime_artifacts_are_owner_only(tmp_path) -> None:
    artifacts = RunArtifacts(str(tmp_path))
    artifacts.write_metadata({"logging_mode": "diagnostic_non_private"})
    artifacts.append_event({"step": 1, "contains_non_private_data": True})
    artifacts.save_state(
        global_step=1,
        mechanism_state={"clip_threshold": 2.0},
        privacy_state={"steps": 1},
        privacy_contract={"logging_mode": "diagnostic_non_private"},
    )

    for path in (
        artifacts.metadata_path,
        artifacts.events_path,
        artifacts.state_path,
    ):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_runtime_state_rejects_accountant_step_mismatch(tmp_path) -> None:
    artifacts = RunArtifacts(str(tmp_path))
    with pytest.raises(ValueError, match="must equal global_step"):
        artifacts.save_state(
            global_step=3,
            mechanism_state={"clip_threshold": 2.0},
            privacy_state={"steps": 2},
            privacy_contract={"privacy_rng_mode": "system"},
        )

    torch.save(
        {
            "schema_version": 2,
            "global_step": 3,
            "mechanism": {"clip_threshold": 2.0},
            "privacy": {"steps": 2},
            "privacy_contract": {"privacy_rng_mode": "system"},
        },
        artifacts.state_path,
    )
    with pytest.raises(RuntimeError, match="accountant steps"):
        artifacts.load_state()


def test_privacy_ledger_rejects_duplicate_or_malformed_steps(tmp_path) -> None:
    artifacts = RunArtifacts(str(tmp_path))
    artifacts.events_path.write_text(
        "\n".join(
            [
                json.dumps({"step": 1}),
                json.dumps({"step": 1}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="strictly increasing"):
        artifacts.event_steps()

    artifacts.events_path.write_text('{"not_step": 2}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid privacy ledger"):
        artifacts.event_steps()


def test_privacy_ledger_rejects_unmarked_gaps_and_validates_gap_markers(
    tmp_path,
) -> None:
    artifacts = RunArtifacts(str(tmp_path))
    artifacts.events_path.write_text(
        json.dumps({"step": 1}) + "\n" + json.dumps({"step": 3}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="contiguous steps"):
        artifacts.event_steps()

    artifacts.events_path.write_text(
        json.dumps({"step": 1})
        + "\n"
        + json.dumps(
            {
                "step": 3,
                "event_type": "audit_gap_marker",
                "missing_event_steps_after": 1,
                "committed_accountant_steps": 3,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert artifacts.event_steps() == [1, 3]

    artifacts.events_path.write_text(
        json.dumps(
            {
                "step": 3,
                "event_type": "audit_gap_marker",
                "missing_event_steps_after": 1,
                "committed_accountant_steps": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="invalid audit gap marker"):
        artifacts.event_steps()
