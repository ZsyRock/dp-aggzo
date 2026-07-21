import math

import pytest
import torch

from dp_aggzo import (
    ALLOWED_METHODS,
    AUTO_NUM_BINS_SIGMA_ONE,
    DPAggZOMechanism,
    auto_num_bins,
    build_slack_vectors,
    validate_method,
)


def make_mechanism(method="baseline", **overrides):
    arguments = {
        "method": method,
        "clip_threshold": 2.0,
        "noise_multiplier": 0.0,
        "expected_batch_size": 2.0,
        "num_bins": 4 if method == "slaclip" else None,
        "eta": 0.2,
        "beta": 0.5,
        "c_min": 1e-6,
        "c_max": 1e12,
        "seed": 123,
    }
    arguments.update(overrides)
    return DPAggZOMechanism(**arguments)


def test_baseline_clips_each_example_then_uses_expected_batch_size():
    # Columns are [3, 4] and [0, 2].  With C=2 they become [1.2, 1.6]
    # and [0, 2], whose sum divided by expected batch size 2 is [0.6, 1.8].
    coefficients = torch.tensor([[3.0, 0.0], [4.0, 2.0]])

    release = make_mechanism().release(coefficients)

    torch.testing.assert_close(release.update, torch.tensor([0.6, 1.8]))
    assert release.threshold_used == 2.0
    assert release.threshold_next == 2.0
    assert release.noise_std == 0.0
    assert release.slack_indicator is None


def test_baseline_gaussian_scale_and_values_are_reproducible():
    coefficients = torch.zeros(3, 2)
    mechanism = make_mechanism(noise_multiplier=0.5, seed=7)

    release = mechanism.release(coefficients)

    expected_generator = torch.Generator().manual_seed(7)
    expected = torch.randn(3, generator=expected_generator) * 0.5
    # sigma*C/B = 0.5*2/2 = 0.5
    assert release.noise_std == 0.5
    torch.testing.assert_close(release.update, expected)


def test_update_noise_stream_is_identical_between_paired_arms():
    coefficients = torch.tensor([[0.25, 3.0], [0.5, 4.0], [0.75, 0.0]])
    baseline = make_mechanism(noise_multiplier=0.7, seed=41)
    slaclip = make_mechanism("slaclip", noise_multiplier=0.7, seed=41)

    first_baseline = baseline.release(coefficients)
    first_slaclip = slaclip.release(coefficients)
    torch.testing.assert_close(first_baseline.update[0], first_slaclip.update[0])
    torch.testing.assert_close(first_baseline.update, first_slaclip.update)

    # Slack noise has its own generator, so it also cannot shift the standard
    # normal update stream on later releases.  Actual noise scales differ once
    # SlaClip has adapted its threshold, so compare the standardized draws.
    second_baseline = baseline.release(coefficients)
    second_slaclip = slaclip.release(coefficients)

    def clipped_average(threshold):
        norms = torch.linalg.vector_norm(coefficients, dim=0)
        factors = torch.clamp(threshold / norms, max=1.0)
        return (coefficients * factors.unsqueeze(0)).sum(dim=1) / 2.0

    baseline_z = (
        second_baseline.update - clipped_average(second_baseline.threshold_used)
    ) / second_baseline.noise_std
    slaclip_z = (
        second_slaclip.update - clipped_average(second_slaclip.threshold_used)
    ) / second_slaclip.noise_std
    torch.testing.assert_close(baseline_z, slaclip_z)


def test_slack_extension_respects_the_original_l2_bound():
    threshold = 1.0
    norms = torch.tensor([0.0, 0.2, 0.5, 0.99, 1.0, 1.5], dtype=torch.float64)
    slack = build_slack_vectors(norms, threshold, num_bins=4)
    clipped_norms = torch.clamp(norms, max=threshold)
    extended_norms = torch.sqrt(clipped_norms.square() + slack.square().sum(dim=0))

    assert slack.shape == (4, 6)
    assert bool((slack >= 0).all())
    assert bool((slack <= threshold / 2).all())
    assert bool((extended_norms <= threshold + 1e-12).all())
    torch.testing.assert_close(slack[:, -1], torch.zeros(4, dtype=torch.float64))


def test_slaclip_threshold_follows_equation_13():
    # C=2, K=4 -> lambda=1.  Norms [0,2] produce a slack sum [1,1,1,1]
    # and s_hat=[0.5]*4 after normalization by lambda*B.
    coefficients = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    mechanism = make_mechanism("slaclip")

    release = mechanism.release(coefficients)

    expected_gamma = 1.0 - 0.5 * (1.0 - 0.5 / 2.0)
    expected_threshold = 2.0 * math.exp(0.2 * (expected_gamma - 0.5))
    assert release.diagnostics["gamma_t"] == pytest.approx(expected_gamma)
    assert release.threshold_next == pytest.approx(expected_threshold)
    assert mechanism.clip_threshold == pytest.approx(expected_threshold)
    torch.testing.assert_close(
        release.slack_indicator, torch.full((4,), 0.5, dtype=torch.float64)
    )


def test_noise_std_tracks_the_threshold_used_each_step():
    mechanism = make_mechanism(
        "slaclip", noise_multiplier=0.25, expected_batch_size=4.0, seed=9
    )
    coefficients = torch.tensor([[0.0, 0.5], [0.0, 0.5]])

    first = mechanism.release(coefficients)
    second = mechanism.release(coefficients)

    assert first.noise_std == pytest.approx(0.25 * first.threshold_used / 4.0)
    assert second.threshold_used == pytest.approx(first.threshold_next)
    assert second.noise_std == pytest.approx(0.25 * second.threshold_used / 4.0)
    assert second.noise_std != pytest.approx(first.noise_std)


@pytest.mark.parametrize("method", ALLOWED_METHODS)
def test_empty_batch_is_a_valid_noise_only_release(method):
    mechanism = make_mechanism(
        method,
        noise_multiplier=0.3,
        expected_batch_size=8.0,
        num_bins=4 if method == "slaclip" else None,
    )

    release = mechanism.release(torch.empty(3, 0))

    assert release.update.shape == (3,)
    assert bool(torch.isfinite(release.update).all())
    assert release.noise_std == pytest.approx(0.3 * 2.0 / 8.0)
    assert math.isfinite(release.threshold_next)
    if method == "slaclip":
        assert release.slack_indicator is not None
        assert release.slack_indicator.shape == (4,)
    else:
        assert release.slack_indicator is None


def test_threshold_updates_are_safely_bounded_without_exponential_overflow():
    # A large realized batch against B_expected=1 makes s_hat[0] very large
    # and drives the raw exponential update far below c_min.
    mechanism = make_mechanism(
        "slaclip",
        clip_threshold=1.0,
        expected_batch_size=1.0,
        num_bins=4,
        eta=100.0,
        c_min=0.5,
        c_max=2.0,
    )
    release = mechanism.release(torch.zeros(1, 100))
    assert release.threshold_next == 0.5

    # No slack gives positive feedback and reaches the upper bound.
    mechanism = make_mechanism(
        "slaclip",
        clip_threshold=1.0,
        expected_batch_size=1.0,
        num_bins=4,
        eta=100.0,
        c_min=0.5,
        c_max=2.0,
    )
    release = mechanism.release(torch.full((1, 1), 2.0))
    assert release.threshold_next == 2.0


def test_state_dict_restores_threshold_and_both_random_streams():
    coefficients = torch.tensor([[0.2, 1.0], [0.4, 3.0]])
    original = make_mechanism("slaclip", noise_multiplier=0.8, seed=91)
    original.release(coefficients)
    state = original.state_dict()

    expected = original.release(coefficients)
    resumed = make_mechanism("slaclip", noise_multiplier=0.8, seed=999)
    resumed.load_state_dict(state)
    actual = resumed.release(coefficients)

    torch.testing.assert_close(actual.update, expected.update)
    torch.testing.assert_close(actual.slack_indicator, expected.slack_indicator)
    assert actual.threshold_used == expected.threshold_used
    assert actual.threshold_next == expected.threshold_next


def test_state_restore_rejects_correlated_noise_streams():
    mechanism = make_mechanism("slaclip", noise_multiplier=0.8, seed=91)
    state = mechanism.state_dict()
    state["slack_generator_state"] = state["update_generator_state"].clone()

    with pytest.raises(ValueError, match="generators identical"):
        mechanism.load_state_dict(state)


def test_explicit_generators_are_copied_instead_of_aliased():
    update_generator = torch.Generator().manual_seed(101)
    slack_generator = torch.Generator().manual_seed(202)
    mechanism = make_mechanism(
        "slaclip",
        noise_multiplier=0.8,
        seed=None,
        update_generator=update_generator,
        slack_generator=slack_generator,
    )
    original_state = mechanism.state_dict()

    # Advancing caller-owned generators cannot silently alter the mechanism.
    torch.randn(5, generator=update_generator)
    torch.randn(5, generator=slack_generator)
    current_state = mechanism.state_dict()
    assert torch.equal(
        current_state["update_generator_state"],
        original_state["update_generator_state"],
    )
    assert torch.equal(
        current_state["slack_generator_state"],
        original_state["slack_generator_state"],
    )


def test_default_diagnostics_do_not_expose_exact_batch_statistics():
    mechanism = make_mechanism("slaclip")
    coefficients = torch.tensor([[0.0, 3.0]])

    safe = mechanism.release(coefficients)
    assert not any(key.startswith("non_private_") for key in safe.diagnostics)
    assert "mechanism_diagnostics_include_private_data" not in safe.diagnostics


@pytest.mark.parametrize(
    "method",
    [
        "slaclip-q",
        "SlaClip-Q",
        "slaclip_q",
        "sla_clip_q",
        "slaclipq",
        "SLACLIPQ",
        "SlaClipQ",
        "vanilla-clip",
        "Baseline",
        "SlaClip",
        "",
    ],
)
def test_removed_or_aliased_method_names_are_rejected(method):
    with pytest.raises(ValueError, match="exactly one of"):
        validate_method(method)
    with pytest.raises(ValueError, match="exactly one of"):
        make_mechanism(method)


def test_only_two_external_method_values_exist():
    assert ALLOWED_METHODS == ("baseline", "slaclip")


def test_automatic_bin_table_and_general_formula():
    assert {
        batch: auto_num_bins(batch, 1.0) for batch in AUTO_NUM_BINS_SIGMA_ONE
    } == dict(AUTO_NUM_BINS_SIGMA_ONE)

    upper_bound = (100.0 / (2.0 * 2.5758293035489004 * 2.0)) ** (2.0 / 3.0)
    assert 4.0 < upper_bound < 5.0
    assert auto_num_bins(100.0, 2.0) == 4
    general_upper_bound = (1000.0 / (2.0 * 2.5758293035489004 * 1.0)) ** (2.0 / 3.0)
    assert auto_num_bins(1000.0, 1.0) == math.floor(general_upper_bound)
    assert (
        make_mechanism(
            "slaclip",
            noise_multiplier=1.0,
            expected_batch_size=512.0,
            num_bins=None,
        ).num_bins
        == 20
    )


def test_automatic_bins_fail_when_equation_14_has_no_positive_integer_solution():
    with pytest.raises(ValueError, match="below one"):
        auto_num_bins(expected_batch_size=1.0, noise_multiplier=10.0)


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16])
def test_low_precision_inputs_produce_float32_private_releases(input_dtype):
    coefficients = torch.tensor([[0.25, 3.0], [0.5, 4.0]], dtype=input_dtype)
    baseline = make_mechanism(noise_multiplier=0.2)
    slaclip = make_mechanism("slaclip", noise_multiplier=0.2)

    baseline_release = baseline.release(coefficients)
    slaclip_release = slaclip.release(coefficients)

    assert baseline_release.update.dtype == torch.float32
    assert slaclip_release.update.dtype == torch.float32
    assert slaclip_release.slack_indicator.dtype == torch.float32


def test_release_refuses_a_noise_scale_that_underflows_its_dtype():
    mechanism = make_mechanism(
        clip_threshold=1e-40,
        c_min=1e-45,
        c_max=1.0,
        noise_multiplier=1.0,
        expected_batch_size=1e10,
    )
    with pytest.raises(FloatingPointError, match="too small"):
        mechanism.release(torch.zeros(1, 1, dtype=torch.float32))


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"clip_threshold": 0.0}, ValueError),
        ({"clip_threshold": float("inf")}, ValueError),
        ({"noise_multiplier": -0.1}, ValueError),
        ({"noise_multiplier": float("nan")}, ValueError),
        ({"noise_multiplier": "1.0"}, TypeError),
        ({"expected_batch_size": 0.0}, ValueError),
        ({"expected_batch_size": True}, TypeError),
        ({"eta": 0.0}, ValueError),
        ({"beta": -0.1}, ValueError),
        ({"beta": 0.4}, ValueError),
        ({"beta": 1.1}, ValueError),
        ({"c_min": 0.0}, ValueError),
        ({"c_min": 3.0, "c_max": 2.0}, ValueError),
        ({"num_bins": 0}, ValueError),
        ({"num_bins": 1.5}, TypeError),
        ({"seed": -1}, ValueError),
    ],
)
def test_invalid_configuration_is_rejected(overrides, error):
    with pytest.raises(error):
        make_mechanism("slaclip", **overrides)


def test_zero_noise_requires_explicit_bins_for_slaclip_auto_mode():
    with pytest.raises(ValueError, match="positive for automatic bins"):
        make_mechanism("slaclip", noise_multiplier=0.0, num_bins=None)


def test_main_slaclip_clips_the_complete_dynamic_target():
    mechanism = make_mechanism("slaclip", eta=0.2)
    next_threshold, gamma = mechanism._threshold_after_slack(
        2.0, torch.tensor([0.0, 0.0, 0.0, -100.0])
    )

    assert gamma == pytest.approx(0.0)
    assert next_threshold == pytest.approx(2.0)


@pytest.mark.parametrize(
    "coefficients, error",
    [
        (torch.tensor([1.0, 2.0]), ValueError),
        (torch.empty(0, 2), ValueError),
        (torch.ones(2, 2, dtype=torch.int64), TypeError),
        (torch.tensor([[float("nan")]]), ValueError),
        (torch.tensor([[float("inf")]]), ValueError),
    ],
)
def test_invalid_coefficients_are_rejected(coefficients, error):
    with pytest.raises(error):
        make_mechanism().release(coefficients)


def test_explicit_generators_must_be_distinct_and_not_mixed_with_seed():
    generator = torch.Generator().manual_seed(1)
    with pytest.raises(ValueError, match="independent"):
        DPAggZOMechanism(
            "slaclip",
            1.0,
            1.0,
            32,
            num_bins=4,
            update_generator=generator,
            slack_generator=generator,
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        DPAggZOMechanism(
            "baseline",
            1.0,
            1.0,
            32,
            seed=1,
            update_generator=torch.Generator(),
        )

    with pytest.raises(ValueError, match="identical states"):
        DPAggZOMechanism(
            "slaclip",
            1.0,
            1.0,
            32,
            num_bins=4,
            update_generator=torch.Generator().manual_seed(7),
            slack_generator=torch.Generator().manual_seed(7),
        )


def test_state_dict_rejects_a_different_mechanism_configuration():
    state = make_mechanism("slaclip", noise_multiplier=0.5).state_dict()
    different = make_mechanism("slaclip", noise_multiplier=0.6)
    with pytest.raises(ValueError, match="noise_multiplier"):
        different.load_state_dict(state)
