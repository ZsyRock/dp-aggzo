import json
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
    SignedSlaClipConfig,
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


def test_non_private_oracle_override_changes_next_baseline_release_only():
    coefficients = torch.tensor([[-3.0, 0.5]], dtype=torch.float64)
    mechanism = make_mechanism(noise_multiplier=0.0)
    rng_before = mechanism.state_dict()["update_generator_state"].clone()

    mechanism.set_non_private_oracle_clip_threshold(1.0)
    assert mechanism.non_private_oracle_override_count == 1
    assert mechanism.last_non_private_oracle_threshold == 1.0
    release = mechanism.release(coefficients)

    assert release.threshold_used == release.threshold_next == 1.0
    assert mechanism.clip_threshold == 1.0
    torch.testing.assert_close(
        release.update, torch.tensor([-0.25], dtype=torch.float64)
    )
    # Setting C itself consumes no Gaussian draw; release advances it once.
    reference = make_mechanism(noise_multiplier=0.0)
    assert torch.equal(reference.state_dict()["update_generator_state"], rng_before)
    reference.release(coefficients)
    assert torch.equal(
        mechanism.state_dict()["update_generator_state"],
        reference.state_dict()["update_generator_state"],
    )


def test_non_private_oracle_override_state_resumes_exactly():
    original = make_mechanism(noise_multiplier=0.4, seed=123)
    original.set_non_private_oracle_clip_threshold(0.75)
    original.release(torch.tensor([[2.0, -0.25]]))
    state = original.state_dict()

    resumed = make_mechanism(noise_multiplier=0.4, seed=999)
    resumed.load_state_dict(state)

    assert resumed.clip_threshold == 0.75
    assert resumed.non_private_oracle_override_count == 1
    assert resumed.last_non_private_oracle_threshold == 0.75
    expected = original.release(torch.tensor([[1.0, -3.0]]))
    actual = resumed.release(torch.tensor([[1.0, -3.0]]))
    torch.testing.assert_close(actual.update, expected.update, rtol=0, atol=0)


def test_release_postprocessing_threshold_does_not_mark_oracle_override():
    mechanism = make_mechanism(
        "slaclip",
        signed_slaclip=SignedSlaClipConfig(
            enabled=True,
            num_bins=4,
            controller_enabled=False,
            min_c=1e-6,
            max_c=1e12,
        ),
    )
    mechanism.set_postprocessed_clip_threshold(0.75)
    assert mechanism.clip_threshold == pytest.approx(0.75)
    assert mechanism.non_private_oracle_override_count == 0
    assert mechanism.last_non_private_oracle_threshold is None


def test_signed_mechanism_supports_vector_anchor_then_scalar_signed_release():
    mechanism = make_mechanism(
        "slaclip",
        signed_slaclip=SignedSlaClipConfig(
            enabled=True,
            num_bins=4,
            controller_enabled=False,
            min_c=1e-6,
            max_c=1e12,
        ),
    )
    anchor = mechanism.release(
        torch.ones(16, 3), include_signed_auxiliary=False
    )
    assert anchor.update.shape == (16,)
    assert anchor.signed_cdf is None
    assert anchor.diagnostics["signed_auxiliary_emitted"] is False
    assert anchor.threshold_next == pytest.approx(anchor.threshold_used)

    scalar = mechanism.release(torch.tensor([[0.25, -0.5, 3.0]]))
    assert scalar.update.shape == (1,)
    assert scalar.signed_cdf is not None
    assert scalar.diagnostics["signed_auxiliary_emitted"] is True


def test_non_private_oracle_override_is_bounded_and_baseline_only():
    baseline = make_mechanism(c_min=0.5, c_max=3.0)
    with pytest.raises(ValueError, match="within"):
        baseline.set_non_private_oracle_clip_threshold(0.25)
    with pytest.raises(ValueError, match="finite"):
        baseline.set_non_private_oracle_clip_threshold(float("nan"))

    slaclip = make_mechanism("slaclip")
    with pytest.raises(RuntimeError, match="fixed baseline"):
        slaclip.set_non_private_oracle_clip_threshold(1.0)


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


def _signed_config(*, controller=False, **overrides):
    arguments = {
        "enabled": True,
        "num_bins": 4,
        "controller_enabled": controller,
        "tail_mode": "normalized",
        "alpha_plus_lower": 0.0,
        "alpha_plus_upper": 0.0,
        "alpha_minus_lower": 0.0,
        "alpha_minus_upper": 0.0,
        "epsilon": 1e6,
        "relative_epsilon": False,
        "ema_rate": 1.0,
        "min_c": 1e-6,
        "max_c": 1e12,
        "max_relative_change": None,
    }
    arguments.update(overrides)
    return SignedSlaClipConfig(**arguments)


def test_signed_fixed_c_main_coordinate_matches_baseline_across_steps():
    coefficients = torch.tensor([[-3.0, -0.25, 0.0, 1.5, 4.0]])
    baseline = make_mechanism(noise_multiplier=0.7, seed=411)
    signed = make_mechanism(
        "slaclip",
        noise_multiplier=0.7,
        seed=411,
        signed_slaclip=_signed_config(),
    )

    for _ in range(3):
        baseline_release = baseline.release(coefficients)
        signed_release = signed.release(coefficients)
        torch.testing.assert_close(
            signed_release.update, baseline_release.update, rtol=0, atol=0
        )
        assert signed_release.threshold_used == baseline_release.threshold_used == 2.0
        assert signed_release.threshold_next == 2.0
        assert signed_release.signed_positive_indicator.shape == (4,)
        assert signed_release.signed_negative_indicator.shape == (4,)
        assert signed_release.slack_indicator is None
        assert signed_release.diagnostics["signed_slaclip"][
            "joint_release_dimension"
        ] == 9


def test_signed_release_requires_exactly_one_direction():
    mechanism = make_mechanism(
        "slaclip", signed_slaclip=_signed_config()
    )
    with pytest.raises(ValueError, match="num_directions must equal one"):
        mechanism.release(torch.ones(2, 3))


def test_signed_empty_batch_is_one_finite_joint_noise_release():
    mechanism = make_mechanism(
        "slaclip",
        noise_multiplier=0.5,
        signed_slaclip=_signed_config(),
    )
    release = mechanism.release(torch.empty(1, 0))
    assert release.update.shape == (1,)
    assert release.signed_positive_indicator.shape == (4,)
    assert release.signed_negative_indicator.shape == (4,)
    assert bool(torch.isfinite(release.signed_positive_indicator).all())
    assert bool(torch.isfinite(release.signed_negative_indicator).all())
    assert release.diagnostics["signed_slaclip"][
        "accountant_steps_for_joint_release"
    ] == 1


def test_signed_controller_threshold_and_phase_resume_exactly():
    config = _signed_config(controller=True, update_frequency=2, warmup_steps=1)
    coefficients = torch.tensor([[-3.0, -0.5, 0.25, 4.0]], dtype=torch.float64)
    original = make_mechanism(
        "slaclip",
        noise_multiplier=0.3,
        seed=777,
        signed_slaclip=config,
    )
    original.release(coefficients)
    original.release(coefficients)
    state = original.state_dict()
    expected = original.release(coefficients)

    resumed = make_mechanism(
        "slaclip",
        noise_multiplier=0.3,
        seed=999,
        signed_slaclip=config,
    )
    resumed.load_state_dict(state)
    actual = resumed.release(coefficients)

    torch.testing.assert_close(actual.update, expected.update, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.signed_positive_indicator,
        expected.signed_positive_indicator,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        actual.signed_negative_indicator,
        expected.signed_negative_indicator,
        rtol=0,
        atol=0,
    )
    assert actual.threshold_used == expected.threshold_used
    assert actual.threshold_next == expected.threshold_next
    assert (
        actual.signed_controller_step.release_index
        == expected.signed_controller_step.release_index
    )


def test_signed_private_diagnostics_log_bound_not_exact_observed_max():
    release = make_mechanism(
        "slaclip", signed_slaclip=_signed_config(oracle_debug=False)
    ).release(torch.tensor([[-0.5, 0.75]]))
    diagnostics = release.diagnostics["signed_slaclip"]
    assert diagnostics["extended_vector_norm_invariant_checked"] is True
    assert diagnostics["extended_vector_norm_certified_upper_bound"] == 2.0
    assert diagnostics["max_observed_extended_vector_norm"] is None
    assert diagnostics["contains_non_private_extended_norm"] is False


def test_legacy_v1_baseline_checkpoint_remains_loadable():
    coefficients = torch.tensor([[0.2, -3.0], [0.4, 1.0]])
    original = make_mechanism("baseline", noise_multiplier=0.4, seed=1234)
    original.release(coefficients)
    legacy_state = original.state_dict()
    legacy_state["version"] = 1
    legacy_state.pop("signed_slaclip")
    legacy_state.pop("signed_controller_state")
    expected = original.release(coefficients)

    resumed = make_mechanism("baseline", noise_multiplier=0.4, seed=9999)
    resumed.load_state_dict(legacy_state)
    actual = resumed.release(coefficients)

    torch.testing.assert_close(actual.update, expected.update, rtol=0, atol=0)
    assert actual.threshold_used == expected.threshold_used


def test_signed_structured_diagnostics_are_strict_json_serializable():
    release = make_mechanism(
        "slaclip",
        noise_multiplier=0.2,
        signed_slaclip=_signed_config(controller=True),
    ).release(torch.tensor([[-2.0, -0.1, 0.0, 0.4, 3.0]]))

    encoded = json.dumps(dict(release.diagnostics), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["signed_slaclip"]["cdf"]["pi_plus"] is not None
    assert decoded["signed_slaclip"]["controller"]["candidate_C"]
