from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "opt"))

from dp_aggzo.mechanism import DPAggZOMechanism  # noqa: E402
from dp_aggzo.oracle_ceta_controller import (  # noqa: E402
    CetaControllerConfig,
    OracleCetaController,
)
from dp_aggzo.signed_oracle_feasibility import (  # noqa: E402
    build_raw_linear_moment_operator,
)
from dp_aggzo.signed_slaclip import SignedSlaClipConfig  # noqa: E402
from src.dp_trainer_aggzo import OurTrainer  # noqa: E402


def _mechanism(seed: int = 17) -> DPAggZOMechanism:
    return DPAggZOMechanism(
        method="slaclip",
        clip_threshold=2.0,
        noise_multiplier=0.5,
        expected_batch_size=3.0,
        num_bins=4,
        c_min=0.25,
        c_max=4.0,
        seed=seed,
        signed_slaclip=SignedSlaClipConfig(
            enabled=True,
            num_bins=4,
            controller_enabled=False,
            cdf_projection=True,
            min_c=0.25,
            max_c=4.0,
        ),
    )


def _trainer(
    mode: str = "joint", *, c_log_ema_rate: float = 1.0
) -> OurTrainer:
    trainer = OurTrainer.__new__(OurTrainer)
    trainer.args = SimpleNamespace(
        dp_sample_rate=0.5,
        oracle_ceta_num_bins=4,
        oracle_ceta_mode=mode,
        oracle_ceta_save_raw_scales=True,
    )
    trainer.state = SimpleNamespace(global_step=0)
    trainer.dp_mechanism = _mechanism()
    trainer._oracle_ceta_controller = OracleCetaController(
        CetaControllerConfig(
            initial_c=2.0,
            initial_eta=0.1,
            mode=mode,
            live_scope="unrestricted",
            candidate_multipliers=(0.5, 1.0, 2.0),
            c_min=0.25,
            c_max=4.0,
            eta_min=0.0,
            eta_max=1.0,
            c_log_ema_rate=c_log_ema_rate,
            eta_log_ema_rate=1.0,
            c_max_relative_change=1.0,
            eta_max_relative_change=1.0,
        )
    )
    return trainer


def test_piecewise_survival_moments_integrate_partial_bins_analytically() -> None:
    bin_lower = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    bin_upper = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    signed_survival = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    absolute_survival = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64)
    candidates = torch.tensor([0.5, 1.5, 2.25, 3.0], dtype=torch.float64)

    first, second, lengths = OurTrainer._oracle_ceta_piecewise_survival_moments(
        candidates,
        bin_lower=bin_lower,
        bin_upper=bin_upper,
        signed_survival=signed_survival,
        absolute_survival=absolute_survival,
    )

    # A(C) = integral_0^C D(u) du. For example, C=2.25 integrates two
    # complete bins plus one quarter of the third: 1 + 2 + .25*3 = 3.75.
    expected_first = torch.tensor(
        [0.5, 2.0, 3.75, 6.0], dtype=torch.float64
    )
    # nu(C) = 2*integral_0^C u*S_abs(u) du. On each constant-survival
    # segment this is S_abs * (upper^2 - lower^2), including partial bins.
    expected_second = torch.tensor(
        [1.0, 10.25, 25.375, 49.0], dtype=torch.float64
    )
    expected_lengths = torch.tensor(
        [
            [0.5, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [1.0, 1.0, 0.25],
            [1.0, 1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(first, expected_first)
    torch.testing.assert_close(second, expected_second)
    torch.testing.assert_close(lengths, expected_lengths)


def test_real_joint_release_drives_lag_one_oracle_and_signed_shadows() -> None:
    trainer = _trainer("joint")
    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)
    update_before = release.update.clone()

    report = trainer._complete_oracle_ceta_source_step(
        coefficients,
        release,
        learning_rate_used=0.1,
    )

    assert report["source_step"] == 0
    assert report["target_step"] == 1
    assert report["used_control"] == {"step": 0, "C": 2.0, "eta": 0.1}
    assert report["raw_oracle"]["causal_semantics"].endswith(
        "target_step_t_plus_1"
    )
    assert trainer._oracle_ceta_controller.next_step == 1
    assert trainer.dp_mechanism.clip_threshold == pytest.approx(
        report["target_control"]["C"]
    )
    assert report["raw_scales"] == pytest.approx([3.0, 1.0, -0.5])
    assert torch.equal(release.update, update_before)

    shadows = report["shadows"]
    assert set(shadows) >= {
        "raw_common_visible",
        "signed_noiseless_k_bin",
        "signed_release_raw_affine",
        "signed_release_projected",
        "signed_release_cdf",
    }
    assert shadows["raw_common_visible"]["selection"]["scope"] == "visible"
    assert shadows["signed_noiseless_k_bin"]["selection"]["scope"] == "visible"
    assert shadows["signed_release_projected"]["selection"]["scope"] == "visible"
    assert (
        shadows["max_non_private_extended_vector_norm"]
        <= shadows["certified_extended_vector_norm_bound"] + 1e-6
    )


def test_raw_affine_signed_square_subtracts_derived_gaussian_variance() -> None:
    mechanism = _mechanism(seed=101)
    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)
    release = mechanism.release(coefficients)
    reconstruction = release.signed_cdf
    assert reconstruction is not None
    candidates = reconstruction.bin_upper.clone()
    candidates[-1] = candidates.new_tensor(release.threshold_used)

    curves = OurTrainer._oracle_ceta_curves_from_signed_cdf(
        reconstruction,
        candidates,
        projected=False,
        expected_batch_size=mechanism.expected_batch_size,
        sampling_probability=1.0,
        noise_multiplier=mechanism.noise_multiplier,
        denominator_tolerance=0.0,
        coordinate_noise_std=release.noise_std,
        analytic_debias_raw_affine_square=True,
    )
    first, _second, lengths = (
        OurTrainer._oracle_ceta_piecewise_survival_moments(
            candidates,
            bin_lower=reconstruction.bin_lower,
            bin_upper=reconstruction.bin_upper,
            signed_survival=(
                float(reconstruction.sign_imbalance_raw)
                - reconstruction.raw_f_plus
                + reconstruction.raw_f_minus
            ),
            absolute_survival=(
                float(reconstruction.total_mass)
                - reconstruction.raw_f_plus
                - reconstruction.raw_f_minus
            ),
        )
    )
    operator = build_raw_linear_moment_operator(
        observation_threshold=release.threshold_used,
        num_bins=int(candidates.numel()),
        candidates=reconstruction.bin_upper,
        coordinate_noise_variance=release.noise_std**2,
        total_mass_assumption=reconstruction.total_mass,
    )
    mean_weights = lengths @ operator.signed_survival_weights
    derived_variance = (
        release.noise_std**2 * mean_weights.square().sum(dim=1)
    )

    torch.testing.assert_close(
        curves.first_moment_square,
        first.square() - derived_variance,
    )
    torch.testing.assert_close(
        curves.q_poisson_plugin,
        curves.first_moment_square + curves.noise_variance,
    )
    assert (
        curves.first_moment_square_semantics
        == "analytic_raw_affine_Ahat_squared_minus_current_Poisson_"
        "and_derived_Gaussian_variance_unclamped"
    )


def test_fixed_lane_keeps_initial_pair_but_computes_all_shadow_proposals() -> None:
    trainer = _trainer("fixed")
    coefficients = torch.tensor([[3.0, 1.0, -0.5]], dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)

    report = trainer._complete_oracle_ceta_source_step(
        coefficients,
        release,
        learning_rate_used=0.1,
    )

    assert report["target_control"] == {"step": 1, "C": 2.0, "eta": 0.1}
    assert trainer.dp_mechanism.clip_threshold == 2.0
    assert trainer._oracle_ceta_controller.control_for_step(1).learning_rate == 0.1
    assert report["raw_oracle"]["unrestricted"] is not None
    assert report["shadows"]["signed_release_projected"]["selection"] is not None


def test_empty_poisson_batch_advances_with_hold_and_no_fake_signed_shadow() -> None:
    trainer = _trainer("joint")
    coefficients = torch.empty((1, 0), dtype=torch.float32)
    release = trainer.dp_mechanism.release(coefficients)

    report = trainer._complete_oracle_ceta_source_step(
        coefficients,
        release,
        learning_rate_used=0.1,
    )

    assert report["raw_oracle"]["empty_batch"] is True
    assert report["raw_oracle"]["fallback_reason"] == "empty_poisson_batch"
    assert report["shadows"] is None
    assert report["target_control"] == {"step": 1, "C": 2.0, "eta": 0.1}


def test_two_real_signed_releases_accept_nonround_dynamic_c_anchor() -> None:
    trainer = _trainer("joint", c_log_ema_rate=0.5)

    first_coefficients = torch.tensor(
        # This fixture has a scale-meaningful (>1% normalized-J) improvement
        # away from the current pair.  The historical fixture moved only
        # because the old absolute near-tie bug preferred the smallest C.
        [[10.0, 10.0, -1.0]], dtype=torch.float32
    )
    first_release = trainer.dp_mechanism.release(first_coefficients)
    first_report = trainer._complete_oracle_ceta_source_step(
        first_coefficients,
        first_release,
        learning_rate_used=0.1,
    )
    step_one = trainer._oracle_ceta_controller.control_for_step(1)

    assert step_one.clipping_threshold != pytest.approx(2.0)
    assert step_one.clipping_threshold == pytest.approx(8.0**0.5, rel=1e-6)
    # The lag-one controller installs the stabilized, non-bin-aligned C before
    # the next real joint Signed release.
    assert trainer.dp_mechanism.clip_threshold == pytest.approx(
        step_one.clipping_threshold
    )
    assert first_report["next_control_installed"]["step"] == 1

    trainer.state.global_step = 1
    second_coefficients = torch.tensor(
        [[2.5, 0.8, -0.25]], dtype=torch.float32
    )
    second_release = trainer.dp_mechanism.release(second_coefficients)
    assert second_release.signed_cdf is not None
    assert second_release.threshold_used == pytest.approx(
        step_one.clipping_threshold
    )
    second_report = trainer._complete_oracle_ceta_source_step(
        second_coefficients,
        second_release,
        learning_rate_used=step_one.learning_rate,
    )

    assert second_report["source_step"] == 1
    assert second_report["target_step"] == 2
    assert second_report["used_control"]["C"] == pytest.approx(
        step_one.clipping_threshold
    )
    assert trainer._oracle_ceta_controller.next_step == 2
    # These selectors all search for C_t in float32 grids produced by an
    # actual Signed release. Reaching this report proves the non-round anchor
    # was retained through raw, noiseless-bin, affine, and projected paths.
    for name in (
        "raw_common_visible",
        "signed_noiseless_k_bin",
        "signed_release_raw_affine",
        "signed_release_projected",
    ):
        selection = second_report["shadows"][name]["selection"]
        assert selection["current_C"] == pytest.approx(
            step_one.clipping_threshold
        )
