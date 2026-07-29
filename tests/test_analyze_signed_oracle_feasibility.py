import csv
import importlib.util
import json
import os
import stat
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analyze_signed_oracle_feasibility.py"
)
SPEC = importlib.util.spec_from_file_location(
    "analyze_signed_oracle_feasibility", SCRIPT
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _surface(step):
    thresholds = (5.0, 10.0)
    etas = (0.01, 0.02)
    cells = []
    draws = []
    optima = []
    for threshold_index, threshold in enumerate(thresholds):
        best_loss = None
        best_eta_index = None
        for eta_index, eta in enumerate(etas):
            mean_loss = 4.0 - 0.04 * threshold + (eta_index - threshold_index) ** 2 * 0.1
            cells.append(
                {
                    "threshold_index": threshold_index,
                    "threshold": threshold,
                    "learning_rate_index": eta_index,
                    "learning_rate": eta,
                    "loss": {
                        "count": 1,
                        "mean": mean_loss,
                        "sample_std": 0.0,
                        "standard_error": 0.0,
                    },
                    "probability_noisy_aggregate_sign_flip": 0.2 / (threshold_index + 1),
                    "valid_draw_count": 2,
                    "invalid_draw_count": 0,
                }
            )
            if best_loss is None or mean_loss < best_loss:
                best_loss = mean_loss
                best_eta_index = eta_index
            for draw_index, sign in enumerate((1, -1)):
                draws.append(
                    {
                        "threshold_index": threshold_index,
                        "threshold": threshold,
                        "learning_rate_index": eta_index,
                        "learning_rate": eta,
                        "noise_draw_index": draw_index,
                        "independent_repeat_index": 0,
                        "antithetic_sign": sign,
                        "standard_normal": 0.5 * sign,
                        "noisy_scale": 1.0 + 0.1 * sign,
                        "loss_before": 4.2,
                        "loss_after": mean_loss + 0.01 * sign,
                    "loss_delta": mean_loss + 0.01 * sign - 4.2,
                    "loss_regret_vs_nonprivate_same_eta": (
                        mean_loss + 0.01 * sign - (3.7 - 0.1 * eta_index)
                    ),
                    "valid": True,
                    "invalid_reason": None,
                    }
                )
        optima.append(
            {
                "threshold_index": threshold_index,
                "threshold": threshold,
                "valid": True,
                "learning_rate_index": best_eta_index,
                "learning_rate": etas[best_eta_index],
                "mean_loss": best_loss,
                "learning_rate_at_grid_edge": False,
            }
        )
    best = min(optima, key=lambda row: row["mean_loss"])
    return {
        "schema_version": 1,
        "inputs": {
            "step_mode": "plain_directional_step",
            "num_noise_repeats": 2,
            "antithetic": True,
        },
        "draw_rows": draws,
        "surface_summary": cells,
        "empirical_eta_optimum_per_threshold": optima,
        "empirical_joint_optimum": {
            "threshold": best["threshold"],
            "learning_rate": best["learning_rate"],
            "mean_loss": best["mean_loss"],
        },
        "all_surface_branches_invalid": False,
        "references": {
            "frozen_theta": {"loss": 4.2, "valid": True},
            "nonprivate_same_state": {
                "enabled": True,
                "rows": [
                    {"learning_rate": 0.01, "loss": 3.7},
                    {"learning_rate": 0.02, "loss": 3.6},
                ],
            },
        },
    }


def _report(
    step,
    checkpoint_id,
    *,
    trajectory_id="trajectory-0",
    lane=0,
    run_id="synthetic-ensemble",
):
    exact = []
    noiseless = []
    noisy = []
    for index, threshold in enumerate((5.0, 10.0)):
        exact.append(
            {
                "reconstruction_level": "raw_exact_empirical_B",
                "threshold": threshold,
                "clipped_mean_empirical_B": 1.0 + 0.1 * index,
                "clipped_second_moment_empirical_B": 2.0 + index,
                "aggregate_mean_sum_over_B0": 0.8 + 0.1 * index,
                "noise_variance": 0.01 * (index + 1),
                "Q_fixed_actual": 1.5 + 0.2 * index,
                "Q_iid_fixed_B_proxy": 1.8 + 0.2 * index,
                "rho_fixed_actual": 0.42 + 0.1 * index,
                "rho_iid_fixed_B_proxy": 0.35 + 0.1 * index,
                "lr_factor_fixed_standard": 0.5,
                "lr_factor_iid_standard": 0.4,
                "anchor_sign_valid": True,
                "anchor_predicted_eta": 0.012 + 0.007 * index,
                "anchor_sensitivity": {
                    "half_C_obs": {
                        "valid": True,
                        "predicted_eta": 0.01 + 0.008 * index,
                    },
                    "double_C_obs": {
                        "valid": True,
                        "predicted_eta": 0.014 + 0.006 * index,
                    },
                },
                "quadratic_eta_prediction": {
                    "valid": True,
                    "eta_quad": 0.011 + 0.008 * index,
                },
                "exact_gaussian_sign_flip_probability": 0.15 - 0.05 * index,
                "empirical_gaussian_sign_flip_probability": 0.2 / (index + 1),
                "cantelli_fixed_upper_bound": 0.3 - 0.08 * index,
                "cantelli_iid_proxy_upper_bound": 0.4 - 0.08 * index,
                "same_sign_as_unclipped_realized_batch_mean": True,
                "descent_sign_consistent_with_directional_derivative": True,
                "empirical_best_eta_decreases_probe_loss": True,
            }
        )
        noiseless.append(
            {
                "reconstruction_level": "noiseless_bin_empirical_B",
                "threshold": threshold,
                "exact_clipped_mean": 1.0 + 0.1 * index,
                "estimated_clipped_mean": 0.98 + 0.1 * index,
                "exact_clipped_second_moment": 2.0 + index,
                "estimated_clipped_second_moment_midpoint": 1.9 + index,
                "rho_fixed": 0.40 + 0.1 * index,
                "rho_iid_fixed_B_proxy": 0.33 + 0.1 * index,
            }
        )
        for repeat in range(2):
            noisy.append(
                {
                    "reconstruction_level": "conditional_fixed_batch_B0_joint_release",
                    "threshold": threshold,
                    "release_repeat": repeat,
                    "raw_affine_first_moment_sum_over_B0": 0.78
                    + 0.1 * index
                    + 0.01 * repeat,
                    "raw_affine_second_moment_sum_over_B0_midpoint": 1.55
                    + 0.8 * index
                    + 0.01 * repeat,
                    "first_moment_variance": 0.02,
                    "mean_square_raw": 1.42 + 0.2 * index + 0.01 * repeat,
                    "mean_square_debiased": 1.40
                    + 0.2 * index
                    + 0.01 * repeat,
                    "mean_square_confidence_lower": 1.25 + 0.2 * index,
                    "projected_plugin_first_moment_sum_over_B0": 0.79
                    + 0.1 * index
                    + 0.01 * repeat,
                    "projected_plugin_second_moment_sum_over_B0": 1.58
                    + 0.8 * index
                    + 0.01 * repeat,
                    "rho_raw_square": 0.38 + 0.1 * index + 0.01 * repeat,
                    "rho_debiased": 0.37 + 0.1 * index + 0.01 * repeat,
                    "rho_confidence_lower": 0.3 + 0.1 * index,
                    "rho_projected_plugin": 0.39 + 0.1 * index,
                    "valid": True,
                }
            )
    return {
        "schema_version": 1,
        "privacy_classification": MODULE.CLASSIFICATION,
        "checkpoint_context": {
            "checkpoint_id": checkpoint_id,
            "run_id": run_id,
            "trajectory_id": trajectory_id,
            "lane": lane,
            "state_step": step,
            "epoch": step / 10.0,
            "realized_batch_size": 8,
            "expected_batch_size_B0": 10.0,
            "realized_mass_B_over_B0": 0.8,
            "observation_threshold_C_obs": 5.0,
            "anchor_learning_rate": 0.01,
        },
        "raw_exact": {
            "rows": exact,
            "previous_residual_MSE_oracle_threshold": 5.0,
        },
        "noiseless_bin": {"rows": noiseless, "selected_threshold": 10.0},
        "noisy_reconstruction": {
            "rows": noisy,
            "selected_thresholds": {
                "raw_square": [10.0, 10.0],
                "analytically_debiased": [10.0, 10.0],
                "confidence_lower": [10.0, 10.0],
                "projected_plugin": [10.0, 10.0],
            },
        },
        "loss_surfaces": {
            "fixed_probe": {"plain_directional_step": _surface(step)}
        },
        "direction_geometry": {
            "fixed_probe": {
                "plain_directional_step": {
                    "finite_difference": {
                        "objective_name": "fixed_probe",
                        "step_mode": "plain_directional_step",
                        "rows": [
                            {
                                "radius": 0.01,
                                "directional_derivative_d_grad_dot_z": 1.1,
                                "directional_curvature_z_hessian_z": 2.0,
                                "valid": True,
                            },
                            {
                                "radius": 0.02,
                                "directional_derivative_d_grad_dot_z": 1.05,
                                "directional_curvature_z_hessian_z": 2.1,
                                "valid": True,
                            },
                        ],
                    },
                    "quadratic_fit": {
                        "valid": True,
                        "directional_derivative": 1.08,
                        "directional_curvature": 2.05,
                        "r_squared": 0.99,
                        "max_abs_residual": 0.02,
                    },
                }
            }
        },
        "selection_summary": {
            "empirical_joint_loss_optimum": {
                "threshold": 10.0,
                "learning_rate": 0.02,
                "mean_loss": 3.6,
            },
            "raw_exact_rho_fixed_optimum": 10.0,
            "spearman_rho_fixed_vs_negative_eta_optimized_loss": 1.0,
        },
        "right_censoring": {
            "observation_threshold": 5.0,
            "full_optimum_beyond_window": True,
            "restricted_optimum_at_visible_right_boundary": True,
            "objective_still_improving_at_right_boundary": True,
            "objective_regret_from_restriction": 0.1,
            "empirical_tail_mass": 0.25,
        },
        "restoration_audit": {
            "parameters_unchanged": True,
            "optimizer_unchanged": True,
            "accountant_unchanged": True,
        },
    }


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


def _csv_rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exports_multiple_reports_without_pandas_or_plots(tmp_path):
    direct = tmp_path / "direct-report.json"
    snapshot = tmp_path / "snapshot-10"
    _write_report(direct, _report(0, "initial"))
    _write_report(
        snapshot / "analysis" / "signed_oracle_report.json",
        _report(10, "late"),
    )
    output = tmp_path / "analysis-output"

    summary = MODULE.analyze([direct, snapshot], output)

    assert summary["input_report_count"] == 2
    assert {key: summary["table_rows"][key] for key in (
        "loss_replicates",
        "per_c",
        "reconstruction",
        "checkpoint_summary",
        "direction_geometry",
    )} == {
        "loss_replicates": 16,
        "per_c": 4,
        "reconstruction": 16,
        "checkpoint_summary": 2,
        "direction_geometry": 6,
    }
    for table_name in (
        "correlations",
        "learning_rate_errors",
        "moment_errors",
        "method_regrets",
        "selection_accuracy",
        "flip_calibration",
        "right_censoring_metrics",
        "quadratic_validity",
        "aggregate_metrics",
        "trajectory_state_metrics",
        "trajectory_metrics",
        "trajectory_ensemble_metrics",
    ):
        assert summary["table_rows"][table_name] > 0
        assert len(_csv_rows(output / f"{table_name}.csv")) == summary["table_rows"][table_name]
    assert summary["plots_requested"] is False
    assert summary["plots"] == []
    assert len(_csv_rows(output / "loss_replicates.csv")) == 16
    per_c = _csv_rows(output / "per_c.csv")
    assert {row["checkpoint_id"] for row in per_c} == {"initial", "late"}
    assert {float(row["threshold"]) for row in per_c} == {5.0, 10.0}
    assert len(_csv_rows(output / "reconstruction.csv")) == 16
    assert {
        row["reconstruction_section"]
        for row in _csv_rows(output / "reconstruction.csv")
    } == {"raw_exact", "noiseless_bin", "noisy_reconstruction"}
    assert len(_csv_rows(output / "checkpoint_summary.csv")) == 2
    assert len(_csv_rows(output / "direction_geometry.csv")) == 6
    trajectory_rows = _csv_rows(output / "trajectory_metrics.csv")
    ensemble_rows = _csv_rows(output / "trajectory_ensemble_metrics.csv")
    assert trajectory_rows
    assert ensemble_rows
    assert {row["trajectory_id"] for row in trajectory_rows} == {"trajectory-0"}
    available_counts = {
        int(row["independent_trajectory_count"])
        for row in ensemble_rows
        if row["independent_trajectory_count"]
    }
    assert available_counts <= {0, 1}
    assert 1 in available_counts

    correlations = _csv_rows(output / "correlations.csv")
    fixed = [
        row
        for row in correlations
        if row["comparison"] == "rho_fixed_vs_negative_eta_optimized_loss"
    ]
    iid = [
        row
        for row in correlations
        if row["comparison"] == "rho_iid_vs_negative_eta_optimized_loss"
    ]
    assert len(fixed) == len(iid) == 2
    assert {float(row["spearman"]) for row in fixed + iid} == {1.0}
    assert any(
        row["comparison"] == "noisy_rho_vs_exact_rho_fixed"
        and row["reconstruction_method"] == "noisy_analytically_debiased"
        and float(row["spearman"]) == pytest.approx(1.0)
        for row in correlations
    )

    lr_rows = _csv_rows(output / "learning_rate_errors.csv")
    assert {
        "anchor_baseline_C",
        "anchor_half_C",
        "anchor_double_C",
        "local_quadratic",
    } <= {row["prediction_method"] for row in lr_rows}
    assert all(row["multiplicative_error"] for row in lr_rows)

    selection = _csv_rows(output / "selection_accuracy.csv")
    raw_fixed = [
        row for row in selection if row["method"] == "raw_exact_rho_fixed"
    ]
    assert len(raw_fixed) == 2
    assert all(row["exact_grid_equality"] == "true" for row in raw_fixed)
    assert all(float(row["top_1_overlap"]) == pytest.approx(1.0) for row in raw_fixed)
    assert all(
        row["selected_c_in_epsilon_near_optimal_loss_set"] == "true"
        for row in raw_fixed
    )

    flips = _csv_rows(output / "flip_calibration.csv")
    assert len(flips) == 4
    assert {round(float(row["gaussian_calibration_error"]), 8) for row in flips} == {
        0.0,
        0.05,
    }
    assert all(row["cantelli_covers_empirical"] == "true" for row in flips)

    censoring = _csv_rows(output / "right_censoring_metrics.csv")
    assert len(censoring) == 2
    assert all(
        float(row["loss_regret_from_restriction"]) == pytest.approx(0.2)
        for row in censoring
    )
    quadratic = _csv_rows(output / "quadratic_validity.csv")
    assert all(row["positive_curvature"] == "true" for row in quadratic)

    persisted = json.loads(
        (output / "analysis_summary.json").read_text(encoding="utf-8")
    )
    assert persisted["privacy_classification"] == MODULE.CLASSIFICATION
    assert persisted["missing_or_invalid_data"] == []
    assert persisted["scientific_metrics"]["scope"].startswith(
        "dependent-checkpoint descriptive"
    )
    aggregate_rows = persisted["scientific_metrics"]["aggregate_rows"]

    def aggregate(family, metric):
        matches = [
            row
            for row in aggregate_rows
            if row["metric_family"] == family and row["metric"] == metric
        ]
        assert len(matches) == 1
        return matches[0]

    assert aggregate(
        "flip_calibration", "cantelli_empirical_coverage_rate"
    )["mean"] == pytest.approx(1.0)
    assert aggregate("right_censoring", "loss_right_censoring_rate")[
        "mean"
    ] == pytest.approx(1.0)
    assert aggregate("quadratic_validity", "positive_curvature_fraction")[
        "mean"
    ] == pytest.approx(1.0)
    assert persisted["trajectory_analysis"]["independent_trajectory_count"] == 1
    assert persisted["trajectory_analysis"]["states_per_trajectory"] == {
        "trajectory-0": 2
    }
    assert "no population confidence interval" in persisted["trajectory_analysis"][
        "inferential_scope"
    ]


def test_ensemble_reducer_uses_four_trajectory_rows_not_eight_states(tmp_path):
    sources = []
    for lane in range(4):
        for step in (0, 100):
            snapshot = (
                tmp_path
                / f"lane-{lane}-trainseed-{lane}"
                / f"state-step-{step:06d}-signed-test"
            )
            _write_report(
                snapshot / "analysis" / "signed_oracle_report.json",
                _report(
                    step,
                    f"lane-{lane}-state-{step}",
                    trajectory_id=str(lane),
                    lane=lane,
                    run_id="four-lane-test",
                ),
            )
            sources.append(snapshot)
    output = tmp_path / "four-trajectory-analysis"

    summary = MODULE.analyze(sources, output)

    reducer = summary["trajectory_analysis"]
    assert reducer["independent_trajectory_count"] == 4
    assert reducer["states_per_trajectory"] == {
        "0": 2,
        "1": 2,
        "2": 2,
        "3": 2,
    }
    assert "n=4" in reducer["inferential_scope"]
    trajectory_rows = _csv_rows(output / "trajectory_metrics.csv")
    assert {row["trajectory_id"] for row in trajectory_rows} == {
        "0",
        "1",
        "2",
        "3",
    }
    dependent_counts = {
        int(row["dependent_state_count"])
        for row in trajectory_rows
        if row["dependent_state_count"]
    }
    assert dependent_counts <= {0, 2}
    assert 2 in dependent_counts
    ensemble_rows = _csv_rows(output / "trajectory_ensemble_metrics.csv")
    assert ensemble_rows
    independent_counts = {
        int(row["independent_trajectory_count"])
        for row in ensemble_rows
        if row["independent_trajectory_count"]
    }
    assert independent_counts <= {0, 4}
    assert 4 in independent_counts
    assert all("no confidence interval" in row["inferential_status"] for row in ensemble_rows)


def test_duplicate_state_within_trajectory_is_rejected(tmp_path):
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    _write_report(left, _report(100, "left"))
    _write_report(right, _report(100, "right"))

    with pytest.raises(ValueError, match="duplicate state within trajectory"):
        MODULE.analyze([left, right], tmp_path / "not-published")


def test_owner_only_permissions_and_explicit_overwrite(tmp_path):
    report = tmp_path / "report.json"
    _write_report(report, _report(0, "initial"))
    output = tmp_path / "private-analysis"

    MODULE.analyze([report], output)

    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    for path in output.iterdir():
        assert path.is_file()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError, match="--overwrite"):
        MODULE.analyze([report], output)

    summary = MODULE.analyze([report], output, overwrite=True)
    assert summary["input_report_count"] == 1
    assert stat.S_IMODE(output.stat().st_mode) == 0o700


def test_strict_json_rejects_nan_and_does_not_publish(tmp_path):
    report = tmp_path / "invalid.json"
    report.write_text('{"checkpoint_context": {"state_step": NaN}}', encoding="utf-8")
    output = tmp_path / "should-not-exist"

    with pytest.raises(ValueError, match="non-standard/non-finite"):
        MODULE.analyze([report], output)

    assert not output.exists()


def test_partial_report_exports_empty_tables_and_records_skips(tmp_path):
    report = tmp_path / "partial.json"
    _write_report(
        report,
        {"checkpoint_context": {"checkpoint_id": "partial", "state_step": 3}},
    )
    output = tmp_path / "partial-output"

    summary = MODULE.analyze([report], output)

    assert summary["table_rows"]["loss_replicates"] == 0
    assert summary["table_rows"]["reconstruction"] == 0
    sections = {item["section"] for item in summary["missing_or_invalid_data"]}
    assert "loss_surfaces" in sections
    assert "raw_exact" in sections
    assert "direction_geometry" in sections
    assert "selection_summary" in sections
    assert _csv_rows(output / "loss_replicates.csv") == []


def test_synthetic_report_generates_all_eight_plot_types_when_available(tmp_path):
    pytest.importorskip("matplotlib")
    report_a = tmp_path / "report-a.json"
    report_b = tmp_path / "report-b.json"
    _write_report(report_a, _report(0, "initial"))
    _write_report(report_b, _report(10, "late"))
    output = tmp_path / "with-plots"

    summary = MODULE.analyze([report_a, report_b], output, plots=True)

    assert len(summary["plots"]) == 8
    assert summary["plots_written"] == 8
    assert summary["plots_skipped"] == 0
    assert {item["status"] for item in summary["plots"]} == {"written"}
    for item in summary["plots"]:
        path = output / item["filename"]
        assert path.is_file()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        data_path = output / item["data_filename"]
        assert data_path.is_file()
        assert stat.S_IMODE(data_path.stat().st_mode) == 0o600
        assert _csv_rows(data_path)
        assert item["semantics"]
    assert stat.S_IMODE((output / "plots").stat().st_mode) == 0o700
    assert stat.S_IMODE((output / "plot_data").stat().st_mode) == 0o700

    manifest = {item["plot"]: item for item in summary["plots"]}
    heatmap = manifest["loss_heatmap"]["semantics"]
    assert heatmap["x_axis"] == "clipping threshold C"
    assert heatmap["y_axis"] == "learning rate eta"
    assert set(heatmap["required_overlays"]) == {
        "baseline pair",
        "empirical loss optimum",
        "exact rho-selected C",
        "anchor eta at rho C",
        "quadratic eta at rho C",
    }
    heatmap_rows = _csv_rows(output / manifest["loss_heatmap"]["data_filename"])
    assert {row["overlay_name"] for row in heatmap_rows if row["record_type"].startswith("overlay")} == set(
        heatmap["required_overlays"]
    )

    moment_rows = _csv_rows(output / manifest["moment_curves"]["data_filename"])
    assert {row["series"] for row in moment_rows} == {
        "clipped mean",
        "clipped second moment",
        "Q fixed",
        "Q iid fixed-B proxy",
        "rho fixed",
        "rho iid fixed-B proxy",
    }
    reconstruction_rows = _csv_rows(
        output / manifest["exact_vs_reconstructed"]["data_filename"]
    )
    assert {row["metric"] for row in reconstruction_rows} == {
        "clipped mean",
        "clipped second moment",
        "Q fixed",
        "rho fixed",
    }
    assert any(int(row["repeat_count"]) == 2 for row in reconstruction_rows)

    scatter_rows = _csv_rows(
        output / manifest["rho_vs_optimized_loss"]["data_filename"]
    )
    assert {row["checkpoint_id"] for row in scatter_rows} == {"initial", "late"}
    flip_rows = _csv_rows(output / manifest["sign_flip"]["data_filename"])
    assert all(row["cantelli_covers_empirical"] == "true" for row in flip_rows)
    summary_rows = _csv_rows(
        output / manifest["checkpoint_summary"]["data_filename"]
    )
    assert {row["stage_label"] for row in summary_rows} == {"early", "late"}
