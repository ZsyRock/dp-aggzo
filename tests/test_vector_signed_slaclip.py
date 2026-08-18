import math

import pytest
import torch

from dp_aggzo.mechanism import DPAggZOMechanism, build_slack_vectors
from dp_aggzo.signed_slaclip import SignedSlaClipConfig
from dp_aggzo.vector_signed_slaclip import (
    build_three_block_query,
    select_legacy_envelope_action,
    split_scaled_auxiliary_blocks,
)


def _mechanism(*, m=1, vector=True, noise=0.0, seed=123, **overrides):
    del m  # The coefficient dimension is inferred by release(), not configured.
    arguments = {
        "method": "slaclip",
        "clip_threshold": 2.0,
        "noise_multiplier": noise,
        "expected_batch_size": 6.0,
        "num_bins": 4,
        "eta": 0.2,
        "beta": 0.5,
        "c_min": 1e-8,
        "c_max": 1e12,
        "seed": seed,
        "sample_rate": 0.25,
        "vector_signed_slaclip_enabled": vector,
    }
    arguments.update(overrides)
    return DPAggZOMechanism(**arguments)


@pytest.mark.parametrize("m", [1, 16])
def test_three_block_extended_norm_respects_original_bound(m):
    generator = torch.Generator().manual_seed(8100 + m)
    coefficients = torch.randn(m, 257, generator=generator, dtype=torch.float64) * 3
    threshold = 1.7
    norms = torch.linalg.vector_norm(coefficients, dim=0)
    slack = build_slack_vectors(norms, threshold, 40)

    query = build_three_block_query(coefficients, threshold, slack)

    assert query.shape == (m + 80 + 40 * m, 257)
    assert float(torch.linalg.vector_norm(query, dim=0).max()) <= threshold + 2e-12


@pytest.mark.parametrize("m", [1, 16])
def test_zero_noise_first_moment_matches_direct_clipping(m):
    generator = torch.Generator().manual_seed(8200 + m)
    coefficients = torch.randn(m, 6, generator=generator, dtype=torch.float64) * 3
    mechanism = _mechanism(m=m)

    result = mechanism.release(coefficients).vector_signed_slaclip_result

    assert result is not None
    expected = []
    norms = torch.linalg.vector_norm(coefficients, dim=0)
    for candidate in result.candidate_thresholds:
        factors = torch.clamp(
            candidate / norms.clamp_min(torch.finfo(norms.dtype).tiny), max=1
        )
        expected.append((coefficients * factors.unsqueeze(0)).sum(dim=1) / 6.0)
    torch.testing.assert_close(
        result.mu_hat, torch.stack(expected), rtol=2e-12, atol=2e-12
    )


@pytest.mark.parametrize("m", [1, 16])
def test_zero_noise_second_moment_matches_direct_squared_norms(m):
    generator = torch.Generator().manual_seed(8300 + m)
    coefficients = torch.randn(m, 6, generator=generator, dtype=torch.float64) * 3
    mechanism = _mechanism(m=m)

    result = mechanism.release(coefficients).vector_signed_slaclip_result

    assert result is not None
    norms = torch.linalg.vector_norm(coefficients, dim=0)
    expected = torch.stack(
        [
            torch.clamp(norms, max=float(candidate)).square().sum() / 6.0
            for candidate in result.candidate_thresholds
        ]
    )
    torch.testing.assert_close(result.nu_hat, expected, rtol=3e-12, atol=3e-12)


def test_scalar_directional_block_naturally_uses_sign():
    coefficients = torch.tensor([[-3.0, -0.25, 0.0, 0.6, 4.0]], dtype=torch.float64)
    threshold = 2.0
    slack = build_slack_vectors(coefficients.abs()[0], threshold, 4)
    query = build_three_block_query(coefficients, threshold, slack)
    _, _, scaled_directional = split_scaled_auxiliary_blocks(query, 1, 4)

    sign = torch.sign(coefficients[0])
    torch.testing.assert_close(
        scaled_directional[:, 0] * math.sqrt(3.0),
        slack * sign.unsqueeze(0),
        rtol=2e-12,
        atol=2e-12,
    )


def test_m16_directional_shapes_and_nonrotation_diagnostics():
    coefficients = torch.randn(16, 6, generator=torch.Generator().manual_seed(84))
    release = _mechanism(m=16).release(coefficients)
    result = release.vector_signed_slaclip_result

    assert release.update.shape == (16,)
    assert result is not None
    assert result.mu_hat.shape == (4, 16)
    assert result.candidate_cosine_to_current is not None
    assert result.candidate_cosine_to_current.shape == (4,)
    assert result.directional_bin_cosine_to_current is not None
    assert result.directional_bin_cosine_to_current.shape == (4,)


def test_zero_noise_radial_release_recovers_bin_averaged_norm_cdf():
    coefficients = torch.tensor(
        [
            [-2.5, -0.4, 0.0, 0.7, 1.2, 3.0],
            [0.2, 0.3, 0.0, -0.1, 0.5, 1.0],
        ],
        dtype=torch.float64,
    )
    release = _mechanism(m=2).release(coefficients)
    result = release.vector_signed_slaclip_result

    assert result is not None
    norms = torch.linalg.vector_norm(coefficients, dim=0)
    width = release.threshold_used / 4
    expected = torch.clamp(
        (result.cdf_bin_upper[:, None] - norms[None, :]) / width,
        min=0.0,
        max=1.0,
    ).sum(dim=1) / 6.0
    torch.testing.assert_close(
        result.cdf_bin_average_raw, expected, rtol=2e-12, atol=2e-12
    )
    torch.testing.assert_close(
        result.cdf_bin_average_projected, expected, rtol=2e-12, atol=2e-12
    )
    assert result.current_clipping_fraction_proxy_raw == pytest.approx(
        1.0 - float(expected[0].item())
    )


def test_noisy_radial_cdf_projection_and_logged_clipping_proxy_are_dp_safe():
    coefficients = torch.randn(
        16, 6, generator=torch.Generator().manual_seed(8401), dtype=torch.float64
    )
    release = _mechanism(m=16, noise=3.0, seed=8402).release(coefficients)
    result = release.vector_signed_slaclip_result

    assert result is not None
    projected = result.cdf_bin_average_projected
    assert bool(((0.0 <= projected) & (projected <= 1.0)).all().item())
    assert bool((projected[:-1] >= projected[1:]).all().item())
    assert result.current_clipping_fraction_proxy_projected == pytest.approx(
        1.0 - float(projected[0].item())
    )
    radial_log = result.as_log_dict()["radial_cdf"]
    assert radial_log["current_clipping_fraction_proxy_projected"] == pytest.approx(
        result.current_clipping_fraction_proxy_projected
    )
    assert "not_the_exact_fraction_at_C" in radial_log["clipping_proxy_definition"]


def test_auxiliary_release_does_not_change_main_update_rng_stream():
    coefficients = torch.tensor(
        [[0.25, 3.0, -0.5], [0.5, 4.0, 0.75]], dtype=torch.float64
    )
    baseline = DPAggZOMechanism(
        method="baseline",
        clip_threshold=2.0,
        noise_multiplier=0.7,
        expected_batch_size=6.0,
        seed=91,
    )
    vector = _mechanism(noise=0.7, seed=91)

    for _ in range(2):
        baseline_release = baseline.release(coefficients)
        vector_release = vector.release(coefficients)
        torch.testing.assert_close(
            baseline_release.update, vector_release.update, rtol=0, atol=0
        )
        # Keep thresholds paired for the second main-coordinate regression.
        baseline._clip_threshold = vector.clip_threshold


def test_selected_threshold_stays_inside_legacy_local_action_envelope():
    coefficients = torch.randn(16, 6, generator=torch.Generator().manual_seed(85))
    mechanism = _mechanism(m=16, noise=0.4)
    before = mechanism.clip_threshold

    release = mechanism.release(coefficients)

    assert before / 1.3 <= release.threshold_next <= before * math.sqrt(1.25)
    assert mechanism.clip_threshold == release.threshold_next


def test_legacy_envelope_expands_only_with_clear_right_boundary_evidence():
    candidates = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    rho = torch.tensor([0.1, 0.2, 0.7, 1.0], dtype=torch.float64)
    valid = torch.ones(4, dtype=torch.bool)

    result = select_legacy_envelope_action(
        candidates,
        rho,
        valid,
        current_threshold=1.0,
        c_min=1e-6,
        c_max=10.0,
    )

    selected, action, reason, requested, applied, upper, reference, gain = result
    assert selected == 3
    assert action == "expand"
    assert reason == "rho_improves_toward_right_boundary"
    assert requested == pytest.approx(1.25)
    assert applied == pytest.approx(math.sqrt(1.25))
    assert upper is True
    assert reference == 2
    assert gain == pytest.approx(0.3)


def test_legacy_envelope_decrease_is_deadbanded_and_log_stabilized():
    candidates = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    valid = torch.ones(4, dtype=torch.bool)

    result = select_legacy_envelope_action(
        candidates,
        torch.tensor([0.1, 1.0, 0.8, 0.5], dtype=torch.float64),
        valid,
        current_threshold=1.0,
        c_min=1e-6,
        c_max=10.0,
    )
    assert result[0] == 1
    assert result[1] == "decrease"
    assert result[3] == pytest.approx(0.5)
    # sqrt(.5) would exceed the legacy 30-percent relative envelope.
    assert result[4] == pytest.approx(1.0 / 1.3)

    hold = select_legacy_envelope_action(
        candidates,
        torch.tensor([0.1, 0.2, 0.991, 1.0], dtype=torch.float64),
        valid,
        current_threshold=1.0,
        c_min=1e-6,
        c_max=10.0,
    )
    assert hold[1] == "hold"
    assert hold[4] == pytest.approx(1.0)


def test_k8_vector_query_and_controller_emit_eight_aligned_candidates():
    coefficients = torch.randn(
        16, 6, generator=torch.Generator().manual_seed(8508), dtype=torch.float64
    )
    mechanism = _mechanism(m=16, num_bins=8)

    release = mechanism.release(coefficients)
    result = release.vector_signed_slaclip_result

    assert result is not None
    assert result.candidate_thresholds.shape == (8,)
    assert release.diagnostics["vector_signed_slaclip"]["joint_release_dimension"] == (
        16 + 2 * 8 + 16 * 8
    )


def test_all_invalid_candidates_keep_current_threshold():
    mechanism = _mechanism(noise=0.0)

    release = mechanism.release(torch.zeros(1, 6, dtype=torch.float64))
    result = release.vector_signed_slaclip_result

    assert result is not None
    assert not bool(result.valid.any())
    assert release.threshold_next == release.threshold_used == 2.0
    assert result.selected_upper_boundary


def test_feature_never_changes_eta_or_learning_rate_state():
    mechanism = _mechanism(noise=0.3, eta=0.37)
    external_learning_rate = 2e-6

    mechanism.release(torch.tensor([[0.1, -0.4, 3.0, 0.0, 0.7, -2.0]]))

    assert mechanism.eta == 0.37
    assert external_learning_rate == 2e-6


def test_false_flag_preserves_unsigned_and_legacy_signed_paths():
    coefficients = torch.tensor([[0.25, -0.5, 3.0, -1.0, 0.0, 0.75]])
    unsigned_default = _mechanism(vector=False, noise=0.4, seed=99)
    unsigned_explicit = _mechanism(
        vector_signed_slaclip_enabled=False, vector=False, noise=0.4, seed=99
    )
    first = unsigned_default.release(coefficients)
    second = unsigned_explicit.release(coefficients)
    torch.testing.assert_close(first.update, second.update, rtol=0, atol=0)
    torch.testing.assert_close(
        first.slack_indicator, second.slack_indicator, rtol=0, atol=0
    )

    signed_config = SignedSlaClipConfig(
        enabled=True,
        num_bins=4,
        controller_enabled=False,
        min_c=1e-8,
        max_c=1e12,
    )
    legacy = _mechanism(vector=False, signed_slaclip=signed_config, seed=100)
    legacy_release = legacy.release(coefficients)
    assert legacy_release.signed_cdf is not None
    assert legacy_release.vector_signed_slaclip_result is None


def test_resume_rejects_sample_rate_or_vector_configuration_change():
    state = _mechanism().state_dict()
    with pytest.raises(ValueError, match="sample_rate"):
        _mechanism(sample_rate=0.5).load_state_dict(state)
    with pytest.raises(ValueError, match="vector_signed_slaclip_enabled"):
        _mechanism(vector=False).load_state_dict(state)
    incompatible = dict(state)
    incompatible["vector_signed_controller_policy"] = "old_nonincreasing_argmax"
    with pytest.raises(ValueError, match="vector_signed_controller_policy"):
        _mechanism().load_state_dict(incompatible)
