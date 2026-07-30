import json

import pytest
import torch

from dp_aggzo.oracle_shadow import (
    NATIVE_OPTIMIZER_STEP,
    PLAIN_DIRECTIONAL_STEP,
    directional_finite_differences,
    eta_quad_from_geometry,
    fit_directional_quadratic,
    run_c_eta_loss_surface,
    run_selected_c_eta_pairs,
)


def test_joint_surface_uses_crn_across_c_and_reuses_release_across_eta() -> None:
    coefficients = torch.tensor([[2.0, -1.0]], dtype=torch.float64)
    calls = []

    def loss_callback(update, eta, context):
        calls.append((update.clone(), eta, context))
        return float((1.0 - eta * update.reshape(())).square().item())

    torch.manual_seed(991)
    rng_before = torch.random.get_rng_state().clone()
    result = run_c_eta_loss_surface(
        coefficients,
        thresholds=(0.5, 1.0),
        learning_rates=(0.1, 0.2),
        expected_batch_size=2,
        noise_multiplier=0.5,
        num_noise_repeats=4,
        noise_seed=17,
        loss_callback=loss_callback,
        antithetic=True,
        loss_before=1.0,
        objective_context={"probe_sha256": "abc"},
    )

    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert result.standard_noises.shape == (4, 1)
    assert torch.equal(result.standard_noises[2:], -result.standard_noises[:2])
    assert result.thresholds.tolist() == pytest.approx([0.5, 1.0])
    assert result.learning_rates.tolist() == pytest.approx([0.1, 0.2])

    report = result.report
    assert len(report["draw_rows"]) == 2 * 2 * 4
    assert report["design"]["common_standard_normal_across_thresholds"] is True
    assert report["design"]["same_release_shared_across_learning_rates"] is True
    assert report["design"]["learning_rate_parameterization"] == (
        "standard_eta_multiplies_released_scale_without_extra_C"
    )

    # For these coefficients both candidate clipped aggregates are zero.  Once
    # divided by each arm's sigma*C/B0, the same base zeta is recovered.
    for draw_index in range(4):
        normalized = []
        for threshold_index, threshold in enumerate((0.5, 1.0)):
            matching = [
                row
                for row in report["draw_rows"]
                if row["threshold_index"] == threshold_index
                and row["noise_draw_index"] == draw_index
            ]
            assert len(matching) == 2
            # A fixed (C, noise) release is reused exactly across both eta arms.
            assert matching[0]["noisy_scale"] == matching[1]["noisy_scale"]
            normalized.append(
                matching[0]["noisy_scale"] / (0.5 * threshold / 2.0)
            )
        assert normalized[0] == pytest.approx(normalized[1])
        assert normalized[0] == pytest.approx(
            float(result.standard_noises[draw_index, 0].item())
        )

    # Same-state non-private MeZO uses sum(Delta)/realized_B = 0.5 and is
    # evaluated separately for each eta.
    references = report["references"]["nonprivate_same_state"]
    assert references["normalization"] == "realized_batch_size"
    assert references["unclipped_update"] == pytest.approx(0.5)
    assert [row["loss"] for row in references["rows"]] == pytest.approx(
        [(1 - 0.1 * 0.5) ** 2, (1 - 0.2 * 0.5) ** 2]
    )
    nonprivate_by_eta = {
        row["learning_rate_index"]: row["loss"] for row in references["rows"]
    }
    assert report["design"]["draw_row_loss_regret_semantics"].startswith(
        "loss_after_minus_nonprivate_same_state_loss_at_identical_eta"
    )
    for row in report["draw_rows"]:
        expected = row["loss_after"] - nonprivate_by_eta[row["learning_rate_index"]]
        assert row["loss_regret_vs_nonprivate_same_eta"] == pytest.approx(
            expected
        )

    # Surface means use antithetic pairs as the independent units.  With all
    # draws valid this is also the ordinary draw mean, and both agree with the
    # existing cell-level regret against the same-eta non-DP reference.
    pair_count = report["inputs"]["num_independent_noise_repeats"]
    for cell in report["surface_summary"]:
        cell_rows = sorted(
            (
                row
                for row in report["draw_rows"]
                if row["threshold_index"] == cell["threshold_index"]
                and row["learning_rate_index"] == cell["learning_rate_index"]
            ),
            key=lambda row: row["noise_draw_index"],
        )
        draw_regrets = [
            row["loss_regret_vs_nonprivate_same_eta"] for row in cell_rows
        ]
        pair_regrets = [
            0.5 * (draw_regrets[index] + draw_regrets[index + pair_count])
            for index in range(pair_count)
        ]
        expected_pair_mean = sum(pair_regrets) / pair_count
        assert sum(draw_regrets) / len(draw_regrets) == pytest.approx(
            expected_pair_mean
        )
        assert cell[
            "mean_loss_regret_vs_nonprivate_same_eta"
        ] == pytest.approx(expected_pair_mean)
    assert report["empirical_joint_optimum"] is not None
    assert len(report["empirical_eta_optimum_per_threshold"]) == 2
    assert all(
        cell["loss"]["count"] == 2 for cell in report["surface_summary"]
    )
    json.dumps(report, allow_nan=False)

    branch_contexts = [
        context for _update, _eta, context in calls if context.reference_kind == "noisy_private_like"
    ]
    assert {context.step_mode for context in branch_contexts} == {
        PLAIN_DIRECTIONAL_STEP
    }
    assert {context.objective_name for context in branch_contexts} == {
        "fixed_probe"
    }
    assert all(context.objective_context["probe_sha256"] == "abc" for context in branch_contexts)


def test_joint_surface_non_antithetic_draws_and_expected_batch_reference() -> None:
    result = run_c_eta_loss_surface(
        torch.tensor([[1.0, 3.0]], dtype=torch.float32),
        thresholds=(0.5, 1.0),
        learning_rates=(0.25,),
        expected_batch_size=4,
        noise_multiplier=1.0,
        num_noise_repeats=3,
        noise_seed=9,
        loss_callback=lambda update, eta, _context: float(
            (eta * update).square().sum().item()
        ),
        use_paired_noise=False,
        antithetic=False,
        step_mode=NATIVE_OPTIMIZER_STEP,
        loss_before=0.0,
        nonprivate_reference="expected_batch_size",
    )

    assert result.standard_noises.shape == (2, 3, 1)
    assert result.standard_noises.dtype == torch.float64
    assert not torch.equal(result.standard_noises[0], result.standard_noises[1])
    report = result.report
    assert len(report["draw_rows"]) == 2 * 1 * 3
    assert report["design"]["common_standard_normal_across_thresholds"] is False
    assert report["design"]["independent_standard_normal_stream_per_threshold"] is True
    assert len(set(report["inputs"]["noise_seeds_by_threshold"])) == 2
    assert all(
        cell["independent_unit"] == "independent_noise_draw"
        and cell["loss"]["count"] == 3
        for cell in report["surface_summary"]
    )
    assert report["references"]["nonprivate_same_state"]["unclipped_update"] == pytest.approx(1.0)
    assert report["inputs"]["step_mode"] == NATIVE_OPTIMIZER_STEP
    assert report["inputs"]["emulate_mechanism_dtype"] is False
    assert report["inputs"]["release_arithmetic_dtype"] == "torch.float64"
    assert report["design"]["release_arithmetic_contract"] == (
        "legacy_oracle_float64"
    )
    for cell in report["surface_summary"]:
        regrets = [
            row["loss_regret_vs_nonprivate_same_eta"]
            for row in report["draw_rows"]
            if row["threshold_index"] == cell["threshold_index"]
            and row["learning_rate_index"] == cell["learning_rate_index"]
        ]
        assert cell[
            "mean_loss_regret_vs_nonprivate_same_eta"
        ] == pytest.approx(sum(regrets) / len(regrets))


def test_joint_surface_allows_zero_eta_as_no_update_and_grid_optimum() -> None:
    loss_before = 5.0

    def loss_callback(update, eta, _context):
        # Every positive eta is strictly worse, while eta=0 is independent of
        # both the clipped aggregate and its Gaussian draw.
        return float(loss_before + eta + (eta * update).square().sum().item())

    result = run_c_eta_loss_surface(
        torch.tensor([[1.0, -0.25]], dtype=torch.float64),
        thresholds=(0.5, 1.0),
        learning_rates=(0.0, 0.25),
        expected_batch_size=2,
        noise_multiplier=0.5,
        num_noise_repeats=4,
        noise_seed=91,
        loss_callback=loss_callback,
        antithetic=True,
        loss_before=loss_before,
    )

    report = result.report
    assert result.learning_rates.tolist() == pytest.approx([0.0, 0.25])
    assert report["design"]["zero_learning_rate_is_no_update_candidate"] is True
    zero_rows = [
        row for row in report["draw_rows"] if row["learning_rate"] == 0.0
    ]
    assert zero_rows
    assert all(row["loss_after"] == pytest.approx(loss_before) for row in zero_rows)
    assert all(row["loss_delta"] == pytest.approx(0.0) for row in zero_rows)
    assert report["empirical_joint_optimum"]["learning_rate"] == pytest.approx(0.0)
    assert all(
        row["learning_rate"] == pytest.approx(0.0)
        for row in report["empirical_eta_optimum_per_threshold"]
    )


@pytest.mark.parametrize(
    ("input_dtype", "expected_work_dtype"),
    (
        (torch.float16, torch.float32),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
    ),
)
def test_joint_surface_mechanism_dtype_matches_controlled_release_arithmetic(
    input_dtype, expected_work_dtype
) -> None:
    coefficients = torch.tensor(
        [[1.125, -0.625, 0.03125]], dtype=input_dtype
    )
    observed_noisy_updates = {}

    def loss_callback(update, eta, context):
        if context.reference_kind == "noisy_private_like":
            observed_noisy_updates[
                (context.threshold_index, context.noise_draw_index)
            ] = update.detach().clone()
        return float((eta * update).square().sum().item())

    thresholds = (0.3, 0.9)
    expected_batch_size = 2.75
    noise_multiplier = 0.7
    result = run_c_eta_loss_surface(
        coefficients,
        thresholds=thresholds,
        learning_rates=(0.2,),
        expected_batch_size=expected_batch_size,
        noise_multiplier=noise_multiplier,
        num_noise_repeats=4,
        noise_seed=73,
        loss_callback=loss_callback,
        antithetic=True,
        emulate_mechanism_dtype=True,
        loss_before=0.0,
    )

    assert result.standard_noises.dtype == expected_work_dtype
    assert torch.equal(
        result.standard_noises[2:], -result.standard_noises[:2]
    )
    report = result.report
    assert report["inputs"]["coefficient_input_dtype"] == str(input_dtype)
    assert report["inputs"]["emulate_mechanism_dtype"] is True
    assert report["inputs"]["release_arithmetic_dtype"] == str(
        expected_work_dtype
    )
    assert report["inputs"]["standard_noises_dtype"] == str(
        expected_work_dtype
    )
    assert report["design"]["release_arithmetic_contract"] == (
        "baseline_mechanism_dtype_float64_iff_input_float64_else_float32"
    )
    assert report["design"][
        "pre_generated_standard_normals_cast_before_noise_multiplication"
    ] is True

    # Controlled, stateless replay of DPAggZOMechanism.release arithmetic.
    # This intentionally does not instantiate/call the stateful mechanism.
    work = coefficients.detach().to(dtype=expected_work_dtype)
    norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    denominator_floor = torch.finfo(expected_work_dtype).tiny
    for threshold_index, threshold in enumerate(thresholds):
        factors = torch.clamp(
            threshold / norms.clamp_min(denominator_floor), max=1.0
        )
        aggregate = (work * factors.unsqueeze(0)).sum(
            dim=1
        ) / expected_batch_size
        noise_std = noise_multiplier * threshold / expected_batch_size
        expected_updates = (
            aggregate.unsqueeze(0) + noise_std * result.standard_noises
        )
        for draw_index in range(result.standard_noises.shape[0]):
            observed = observed_noisy_updates[(threshold_index, draw_index)]
            assert observed.dtype == expected_work_dtype
            assert torch.equal(observed, expected_updates[draw_index])
            row = next(
                row
                for row in report["draw_rows"]
                if row["threshold_index"] == threshold_index
                and row["noise_draw_index"] == draw_index
            )
            assert row["noisy_scale"] == float(
                expected_updates[draw_index, 0].item()
            )


def test_mechanism_dtype_emulation_preserves_independent_c_noise_streams() -> None:
    coefficients = torch.tensor([[0.75, -0.25]], dtype=torch.float32)
    result = run_c_eta_loss_surface(
        coefficients,
        thresholds=(0.25, 0.75),
        learning_rates=(0.1,),
        expected_batch_size=2,
        noise_multiplier=0.4,
        num_noise_repeats=3,
        noise_seed=19,
        loss_callback=lambda update, eta, _context: float(
            (eta * update).square().sum().item()
        ),
        use_paired_noise=False,
        antithetic=False,
        emulate_mechanism_dtype=True,
        loss_before=0.0,
    )

    assert result.standard_noises.shape == (2, 3, 1)
    assert result.standard_noises.dtype == torch.float32
    assert not torch.equal(result.standard_noises[0], result.standard_noises[1])
    work = coefficients.to(torch.float32)
    norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    for threshold_index, threshold in enumerate((0.25, 0.75)):
        factors = torch.clamp(
            threshold / norms.clamp_min(torch.finfo(torch.float32).tiny),
            max=1.0,
        )
        aggregate = (work * factors.unsqueeze(0)).sum(dim=1) / 2.0
        expected = (
            aggregate.unsqueeze(0)
            + (0.4 * threshold / 2.0)
            * result.standard_noises[threshold_index]
        )
        rows = sorted(
            (
                row
                for row in result.report["draw_rows"]
                if row["threshold_index"] == threshold_index
            ),
            key=lambda row: row["noise_draw_index"],
        )
        assert [row["noisy_scale"] for row in rows] == [
            float(value) for value in expected[:, 0].tolist()
        ]


def test_selected_pairs_evaluate_only_named_combinations_with_shared_crn() -> None:
    coefficients = torch.tensor([[2.0, -1.0]], dtype=torch.float32)
    named_pairs = {
        "small_slow": (0.25, 0.05),
        "middle": (0.5, 0.1),
        "large_fast": (1.0, 0.2),
    }
    calls = []

    def loss_callback(update, eta, context):
        calls.append((update.detach().clone(), eta, context))
        return float((1.0 - eta * update.reshape(())).square().item())

    torch.manual_seed(812)
    rng_before = torch.random.get_rng_state().clone()
    result = run_selected_c_eta_pairs(
        coefficients,
        named_pairs,
        expected_batch_size=2,
        noise_multiplier=0.5,
        num_noise_repeats=4,
        noise_seed=29,
        loss_callback=loss_callback,
        antithetic=True,
        emulate_mechanism_dtype=True,
        loss_before=1.0,
        objective_context={"snapshot": "state-10"},
    )

    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert result.standard_noises.shape == (4, 1)
    assert result.standard_noises.dtype == torch.float32
    assert torch.equal(result.standard_noises[2:], -result.standard_noises[:2])
    report = result.report
    assert report["design"]["selected_pairs_only"] is True
    assert report["design"]["cartesian_product_evaluated"] is False
    assert report["design"]["common_standard_normal_across_pairs"] is True
    assert report["design"]["function_calls_stateful_mechanism"] is False
    assert report["design"]["function_calls_privacy_accountant"] is False
    assert len(report["draw_rows"]) == len(named_pairs) * 4
    assert len(report["pair_summary"]) == len(named_pairs)

    noisy_calls = [
        (update, eta, context)
        for update, eta, context in calls
        if context.reference_kind == "noisy_private_like"
    ]
    assert len(noisy_calls) == len(named_pairs) * 4
    assert {
        (context.pair_name, context.threshold, eta)
        for _update, eta, context in noisy_calls
    } == {
        (name, threshold, eta)
        for name, (threshold, eta) in named_pairs.items()
    }
    assert all(
        context.pair_index is not None
        and context.objective_context["snapshot"] == "state-10"
        for _update, _eta, context in noisy_calls
    )

    # All three scalar clipped aggregates are zero, so normalizing by each
    # pair's own sigma*C/B0 recovers the exact same CRN draw.
    for draw_index in range(4):
        normalized = []
        for pair_index, (_name, (threshold, _eta)) in enumerate(
            named_pairs.items()
        ):
            row = next(
                row
                for row in report["draw_rows"]
                if row["pair_index"] == pair_index
                and row["noise_draw_index"] == draw_index
            )
            normalized.append(row["noisy_scale"] / (0.5 * threshold / 2.0))
        assert normalized == pytest.approx(
            [float(result.standard_noises[draw_index, 0].item())] * 3
        )

    nonprivate_loss_by_eta = {
        row["learning_rate"]: row["loss"]
        for row in report["references"]["nonprivate_same_state"]["rows"]
    }
    for summary in report["pair_summary"]:
        pair_rows = sorted(
            (
                row
                for row in report["draw_rows"]
                if row["pair_index"] == summary["pair_index"]
            ),
            key=lambda row: row["noise_draw_index"],
        )
        losses = [row["loss_after"] for row in pair_rows]
        pair_means = [0.5 * (losses[index] + losses[index + 2]) for index in range(2)]
        expected_mean = sum(pair_means) / 2.0
        expected_sample_std = abs(pair_means[0] - pair_means[1]) / (2.0**0.5)
        assert summary["loss"]["count"] == 2
        assert summary["loss"]["mean"] == pytest.approx(expected_mean)
        assert summary["loss"]["sample_std"] == pytest.approx(
            expected_sample_std
        )
        assert summary["loss"]["standard_error"] == pytest.approx(
            expected_sample_std / (2.0**0.5)
        )
        assert summary[
            "probability_one_step_loss_increases"
        ] == pytest.approx(
            sum(row["loss_increased"] for row in pair_rows) / len(pair_rows)
        )
        assert summary[
            "probability_noisy_aggregate_sign_flip"
        ] == pytest.approx(
            sum(
                row["sign_flip_vs_unclipped_realized_batch_mean"]
                for row in pair_rows
            )
            / len(pair_rows)
        )
        assert summary[
            "mean_loss_regret_vs_nonprivate_same_eta"
        ] == pytest.approx(
            expected_mean
            - nonprivate_loss_by_eta[summary["learning_rate"]]
        )

    best_loss = min(
        summary["loss"]["mean"] for summary in report["pair_summary"]
    )
    expected_best = next(
        summary
        for summary in report["pair_summary"]
        if summary["loss"]["mean"] == best_loss
    )
    assert report["joint_best_pair"]["pair_name"] == expected_best["pair_name"]
    for summary in report["pair_summary"]:
        expected_regret = summary["loss"]["mean"] - best_loss
        assert summary["joint_best_loss_regret"] == pytest.approx(
            expected_regret
        )
        assert summary[
            "mean_loss_regret_vs_joint_best_pair"
        ] == pytest.approx(expected_regret)
    json.dumps(report, allow_nan=False)


def test_selected_pairs_support_independent_pair_streams_and_dtype_replay() -> None:
    coefficients = torch.tensor([[0.75, -0.25]], dtype=torch.float16)
    named_pairs = {"first": (0.3, 0.1), "second": (0.8, 0.1)}
    result = run_selected_c_eta_pairs(
        coefficients,
        named_pairs,
        expected_batch_size=2,
        noise_multiplier=0.4,
        num_noise_repeats=3,
        noise_seed=101,
        loss_callback=lambda update, eta, _context: float(
            (eta * update).square().sum().item()
        ),
        use_paired_noise=False,
        antithetic=False,
        emulate_mechanism_dtype=True,
        loss_before=0.0,
    )

    assert result.standard_noises.shape == (2, 3, 1)
    assert result.standard_noises.dtype == torch.float32
    assert not torch.equal(result.standard_noises[0], result.standard_noises[1])
    assert len(result.report["draw_rows"]) == 6
    # The same eta has one deterministic non-DP reference evaluation, not one
    # redundant evaluation per named pair.
    assert len(
        result.report["references"]["nonprivate_same_state"]["rows"]
    ) == 1

    work = coefficients.to(torch.float32)
    norms = torch.linalg.vector_norm(work, ord=2, dim=0)
    for pair_index, (_name, (threshold, _eta)) in enumerate(named_pairs.items()):
        factors = torch.clamp(
            threshold / norms.clamp_min(torch.finfo(torch.float32).tiny),
            max=1.0,
        )
        aggregate = (work * factors.unsqueeze(0)).sum(dim=1) / 2.0
        expected = (
            aggregate.unsqueeze(0)
            + (0.4 * threshold / 2.0) * result.standard_noises[pair_index]
        )
        rows = sorted(
            (
                row
                for row in result.report["draw_rows"]
                if row["pair_index"] == pair_index
            ),
            key=lambda row: row["noise_draw_index"],
        )
        assert [row["noisy_scale"] for row in rows] == [
            float(value) for value in expected[:, 0].tolist()
        ]


def test_selected_pairs_keep_invalid_pair_explicit() -> None:
    def callback(update, eta, context):
        if (
            context.reference_kind == "noisy_private_like"
            and context.pair_name == "invalid"
        ):
            raise FloatingPointError("synthetic selected-pair failure")
        return float((1.0 - eta * update).square().sum().item())

    report = run_selected_c_eta_pairs(
        torch.tensor([[1.0]], dtype=torch.float64),
        {"valid": (0.5, 0.1), "invalid": (1.0, 0.2)},
        expected_batch_size=1,
        noise_multiplier=0.2,
        num_noise_repeats=4,
        noise_seed=7,
        loss_callback=callback,
        antithetic=True,
        loss_before=1.0,
    ).report

    invalid_rows = [
        row for row in report["draw_rows"] if row["pair_name"] == "invalid"
    ]
    assert all(not row["valid"] for row in invalid_rows)
    assert all(
        row["loss_regret_vs_nonprivate_same_eta"] is None
        and "synthetic selected-pair failure" in row["invalid_reason"]
        for row in invalid_rows
    )
    invalid_summary = next(
        summary
        for summary in report["pair_summary"]
        if summary["pair_name"] == "invalid"
    )
    assert invalid_summary["loss"]["mean"] is None
    assert invalid_summary["joint_best_loss_regret"] is None
    assert report["all_pair_branches_invalid"] is False
    assert report["joint_best_pair"]["pair_name"] == "valid"


def test_selected_pair_configuration_validation_is_explicit() -> None:
    common = {
        "coefficients": torch.tensor([[1.0]], dtype=torch.float64),
        "expected_batch_size": 1,
        "noise_multiplier": 0.1,
        "num_noise_repeats": 2,
        "noise_seed": 1,
        "loss_callback": lambda update, eta, _context: float(
            (eta * update).square().sum().item()
        ),
    }
    with pytest.raises(ValueError, match="must not be empty"):
        run_selected_c_eta_pairs(named_pairs={}, **common)
    with pytest.raises(ValueError, match="two-item"):
        run_selected_c_eta_pairs(named_pairs={"bad": (1.0,)}, **common)
    zero = run_selected_c_eta_pairs(
        named_pairs={"no_update": (1.0, 0.0)}, **common
    ).report
    assert zero["design"]["zero_learning_rate_is_no_update_candidate"] is True
    assert zero["joint_best_pair"]["learning_rate"] == pytest.approx(0.0)
    assert all(row["loss_after"] == pytest.approx(0.0) for row in zero["draw_rows"])
    with pytest.raises(ValueError, match="positive C and non-negative eta"):
        run_selected_c_eta_pairs(named_pairs={"bad": (1.0, -0.1)}, **common)
    with pytest.raises(ValueError, match="positive C and non-negative eta"):
        run_selected_c_eta_pairs(named_pairs={"bad": (0.0, 0.0)}, **common)
    with pytest.raises(ValueError, match="requires use_paired_noise"):
        run_selected_c_eta_pairs(
            named_pairs={"one": (1.0, 0.1)},
            use_paired_noise=False,
            antithetic=True,
            **common,
        )


def test_invalid_surface_branch_is_recorded_without_aborting_other_cells() -> None:
    def partly_invalid(update, eta, context):
        if (
            context.reference_kind == "noisy_private_like"
            and context.threshold == 1.0
            and eta == 0.2
        ):
            raise FloatingPointError("synthetic overflow")
        return float((eta * update).square().sum().item())

    result = run_c_eta_loss_surface(
        torch.tensor([[2.0]], dtype=torch.float64),
        thresholds=(0.5, 1.0),
        learning_rates=(0.1, 0.2),
        expected_batch_size=1,
        noise_multiplier=0.25,
        num_noise_repeats=4,
        noise_seed=3,
        loss_callback=partly_invalid,
        loss_before=0.0,
    )
    report = result.report

    invalid_rows = [row for row in report["draw_rows"] if not row["valid"]]
    assert len(invalid_rows) == 4
    assert all("synthetic overflow" in row["invalid_reason"] for row in invalid_rows)
    assert all(
        row["loss_regret_vs_nonprivate_same_eta"] is None
        for row in invalid_rows
    )
    invalid_cell = next(
        cell
        for cell in report["surface_summary"]
        if cell["threshold"] == 1.0 and cell["learning_rate"] == 0.2
    )
    assert invalid_cell["loss"]["mean"] is None
    assert invalid_cell["mean_loss_regret_vs_nonprivate_same_eta"] is None
    assert invalid_cell["invalid_draw_count"] == 4
    assert report["all_surface_branches_invalid"] is False
    assert report["empirical_joint_optimum"] is not None
    per_c = report["empirical_eta_optimum_per_threshold"]
    assert all(item["valid"] for item in per_c)


def test_antithetic_regret_summary_excludes_an_incomplete_pair() -> None:
    def one_invalid_antithetic_partner(update, eta, context):
        if (
            context.reference_kind == "noisy_private_like"
            and context.noise_draw_index == 2
        ):
            return float("nan")
        return float((1.0 - eta * update.reshape(())).square().item())

    report = run_c_eta_loss_surface(
        torch.tensor([[1.0]], dtype=torch.float64),
        thresholds=(1.0,),
        learning_rates=(0.1,),
        expected_batch_size=1,
        noise_multiplier=0.5,
        num_noise_repeats=4,
        noise_seed=31,
        loss_callback=one_invalid_antithetic_partner,
        antithetic=True,
        loss_before=1.0,
    ).report

    rows = sorted(report["draw_rows"], key=lambda row: row["noise_draw_index"])
    regrets = [row["loss_regret_vs_nonprivate_same_eta"] for row in rows]
    assert regrets[2] is None
    assert all(regrets[index] is not None for index in (0, 1, 3))

    # Draws 0 and 2 form one incomplete pair and must not contribute to the
    # declared Monte Carlo mean.  Draws 1 and 3 are the only complete pair.
    expected_complete_pair_regret = 0.5 * (regrets[1] + regrets[3])
    cell = report["surface_summary"][0]
    assert cell["loss"]["count"] == 1
    assert cell["valid_draw_count"] == 3
    assert cell["invalid_draw_count"] == 1
    assert cell["valid_independent_unit_count"] == 1
    assert cell["invalid_independent_unit_count"] == 1
    assert cell[
        "mean_loss_regret_vs_nonprivate_same_eta"
    ] == pytest.approx(expected_complete_pair_regret)


def test_surface_can_record_invalid_no_update_and_nonprivate_references() -> None:
    def callback(update, eta, context):
        if context.reference_kind != "noisy_private_like":
            return float("nan")
        return float(update.square().sum().item() + eta)

    result = run_c_eta_loss_surface(
        torch.tensor([[1.0]], dtype=torch.float64),
        thresholds=(1.0,),
        learning_rates=(0.1,),
        expected_batch_size=1,
        noise_multiplier=0.0,
        num_noise_repeats=1,
        noise_seed=1,
        loss_callback=callback,
        antithetic=False,
    )
    report = result.report
    assert report["references"]["frozen_theta"]["valid"] is False
    assert report["references"]["nonprivate_same_state"]["rows"][0]["valid"] is False
    assert all(
        row["valid"]
        and row["loss_regret_vs_nonprivate_same_eta"] is None
        for row in report["draw_rows"]
    )
    assert report["surface_summary"][0]["mean_loss_delta_from_frozen_theta"] is None
    assert report["surface_summary"][0][
        "mean_loss_regret_vs_nonprivate_same_eta"
    ] is None
    assert report["empirical_joint_optimum"] is not None


def test_directional_finite_difference_and_quadratic_fit_use_correct_sign() -> None:
    # psi(a)=3-4a+2a^2 corresponds to d=grad(L)^T z=4 and h=4 under
    # psi(a)=L(theta-a*z).
    contexts = []

    def psi(displacement, context):
        contexts.append(context)
        return 3.0 - 4.0 * displacement + 2.0 * displacement**2

    finite = directional_finite_differences(
        psi,
        radii=(0.1, 0.5),
        objective_context={"probe": "fixed"},
    ).report
    assert finite["path_semantics"] == "psi(a)=L(theta-a*z)"
    for row in finite["rows"]:
        assert row["valid"] is True
        assert row["directional_derivative_d_grad_dot_z"] == pytest.approx(4.0)
        assert row["directional_curvature_z_hessian_z"] == pytest.approx(4.0)
        assert row["positive_curvature"] is True
    assert finite["directional_derivative_stability"]["range"] == pytest.approx(0.0, abs=1e-12)
    assert any(
        context.evaluation_kind == "theta_plus_r_z" and context.displacement < 0
        for context in contexts
    )

    displacements = (-2.0, -1.0, 0.0, 1.0, 2.0)
    losses = tuple(3.0 - 4.0 * value + 2.0 * value**2 for value in displacements)
    fit = fit_directional_quadratic(displacements, losses)
    assert fit.valid is True
    assert fit.intercept == pytest.approx(3.0)
    assert fit.psi_prime_zero == pytest.approx(-4.0)
    assert fit.directional_derivative == pytest.approx(4.0)
    assert fit.directional_curvature == pytest.approx(4.0)
    assert fit.r_squared == pytest.approx(1.0)
    assert fit.max_abs_residual == pytest.approx(0.0, abs=1e-12)
    json.dumps(fit.as_report(), allow_nan=False)


def test_directional_invalid_radius_and_eta_quad_failures_are_explicit() -> None:
    def psi(displacement, context):
        if context.radius == 0.5:
            raise RuntimeError("outside stable window")
        return (1.0 - displacement) ** 2

    report = directional_finite_differences(psi, radii=(0.1, 0.5)).report
    assert report["rows"][0]["valid"] is True
    assert report["rows"][1]["valid"] is False
    assert "outside stable window" in report["rows"][1]["invalid_reasons"]["theta_plus_r_z"]
    assert report["all_radii_invalid"] is False

    prediction = eta_quad_from_geometry(
        directional_derivative=4.0,
        mean_clipped_scale=2.0,
        directional_curvature=4.0,
        q_fixed=4.0,
    )
    assert prediction.valid is True
    assert prediction.eta == pytest.approx(0.5)
    assert prediction.as_report()["learning_rate_parameterization"].startswith(
        "standard_eta"
    )

    assert eta_quad_from_geometry(4.0, -2.0, 4.0, 4.0).reason == (
        "directional_sign_is_not_descent_compatible"
    )
    assert eta_quad_from_geometry(4.0, 2.0, -1.0, 4.0).reason == (
        "non_positive_or_unstable_directional_curvature"
    )
    assert eta_quad_from_geometry(4.0, 2.0, 4.0, 0.0).reason == (
        "non_positive_or_unstable_Q_fixed"
    )


def test_quadratic_fit_reports_degenerate_inputs_without_fabrication() -> None:
    too_few = fit_directional_quadratic((0.0, 1.0), (1.0, 2.0))
    assert too_few.valid is False
    assert too_few.directional_derivative is None
    assert too_few.reason == "at_least_three_unique_displacements_required"

    nonfinite = fit_directional_quadratic(
        (0.0, 1.0, 2.0), (1.0, float("nan"), 3.0)
    )
    assert nonfinite.valid is False
    assert nonfinite.reason == "non_finite_input"
