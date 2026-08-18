import csv
import importlib.util
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "export_oracle_every_step_table.py"
)
SPEC = importlib.util.spec_from_file_location("export_oracle_table", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _arm(
    index,
    *,
    label,
    source,
    configured,
    ratio,
    threshold,
    is_c_mse,
    pair_losses,
    bias_squared,
    noise_variance,
):
    draws = []
    for pair_index, pair_mean in enumerate(pair_losses):
        draws.append(
            {
                "antithetic_pair_index": pair_index,
                "positive_standard_noise_probe_loss": pair_mean - 0.1,
                "negative_standard_noise_probe_loss": pair_mean + 0.1,
                "pair_mean_probe_loss": pair_mean,
            }
        )
    return {
        "arm_index": index,
        "arm_label": label,
        "threshold_source": source,
        "configured_value": configured,
        "threshold_ratio": ratio,
        "is_c_mse": is_c_mse,
        "threshold": threshold,
        "in_controller_search_domain": threshold <= 8.0,
        "theory_primary_mse": bias_squared + noise_variance,
        "theory_clipping_bias_squared": bias_squared,
        "theory_noise_variance": noise_variance,
        "antithetic_pair_mean_probe_losses": pair_losses,
        "antithetic_draw_probe_losses": draws,
        "mean_probe_loss_over_antithetic_pairs": sum(pair_losses)
        / len(pair_losses),
    }


def _record(step=0):
    offset = 0.01 * step
    arms = [
        _arm(
            0,
            label="ratio:0.5",
            source="c_mse_multiplier",
            configured=0.5,
            ratio=0.5,
            threshold=2.0,
            is_c_mse=False,
            pair_losses=[4.0 + offset, 6.0 + offset],
            bias_squared=4.0,
            noise_variance=1.0,
        ),
        _arm(
            1,
            label="ratio:1",
            source="c_mse_multiplier",
            configured=1.0,
            ratio=1.0,
            threshold=4.0,
            is_c_mse=True,
            pair_losses=[1.0 + offset, 3.0 + offset],
            bias_squared=1.0,
            noise_variance=2.0,
        ),
        _arm(
            2,
            label="ratio:2",
            source="c_mse_multiplier",
            configured=2.0,
            ratio=2.0,
            threshold=8.0,
            is_c_mse=False,
            pair_losses=[3.0 + offset, 5.0 + offset],
            bias_squared=0.25,
            noise_variance=4.0,
        ),
        _arm(
            3,
            label="absolute:10",
            source="absolute_threshold",
            configured=10.0,
            ratio=2.5,
            threshold=10.0,
            is_c_mse=False,
            pair_losses=[2.0 + offset, 4.0 + offset],
            bias_squared=0.0,
            noise_variance=6.25,
        ),
    ]
    return {
        "schema_version": 3,
        "record_type": "oracle_mse_every_step_shadow_summary",
        "privacy_classification": (
            "analysis_only_contains_exact_private_training_statistics"
        ),
        "state_step": step,
        "mechanism_step_evaluated": step + 1,
        "detail_tier": "every_step_minimal",
        "realized_batch_size": 61 + step,
        "expected_batch_size": 64.0,
        "num_noise_pairs": 2,
        "probe_batch_count": 3,
        "probe_batches_sha256": f"{step + 1:064x}",
        "c_mse": 4.0,
        "one_step_probe_loss_references": {
            "no_update_frozen_theta": 4.0 + offset,
            "non_dp_mezo_realized_batch": 1.5 + offset,
        },
        "oracle_training_controller": {
            "enabled": False,
            "threshold_used_by_same_mechanism_step": 10.0,
        },
        "arms": arms,
        "within_step": {"best_mean_probe_loss_arm_indices": [1]},
    }


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, allow_nan=True) + "\n" for record in records),
        encoding="utf-8",
    )


def test_export_long_and_draw_tables_support_variable_arms_and_absolute_c(
    tmp_path,
):
    source = tmp_path / "trajectory-07" / "oracle_mse_every_step.jsonl"
    _write(source, [_record(0), _record(1)])
    output = tmp_path / "tables" / "per_step_c.csv"
    draw_output = tmp_path / "tables" / "per_draw_c.csv"

    report = MODULE.export_tables(
        [MODULE.TrajectorySource("trajectory-07", source)],
        output=output,
        draw_output=draw_output,
        expected_states=2,
    )

    assert report["trajectory_count"] == 1
    assert report["state_count"] == 2
    assert report["arm_row_count"] == 8
    assert report["draw_row_count"] == 32
    assert len(report["output_sha256"]) == 64
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == MODULE.LONG_COLUMNS
    assert {row["arm_label"] for row in rows} == {
        "ratio:0.5",
        "ratio:1",
        "ratio:2",
        "absolute:10",
    }
    absolute = next(
        row
        for row in rows
        if row["state_step"] == "0" and row["arm_label"] == "absolute:10"
    )
    assert absolute["threshold_source"] == "absolute_threshold"
    assert float(absolute["configured_value"]) == 10.0
    assert float(absolute["candidate_c"]) == 10.0
    assert float(absolute["threshold_ratio"]) == 2.5
    c_mse = next(
        row
        for row in rows
        if row["state_step"] == "0" and row["is_c_mse"] == "true"
    )
    assert float(c_mse["mean_loss"]) == 2.0
    assert float(c_mse["loss_standard_error"]) == pytest.approx(1.0)
    assert float(c_mse["non_dp_loss"]) == 1.5
    assert float(c_mse["loss_minus_non_dp"]) == 0.5
    assert float(c_mse["no_update_loss"]) == 4.0
    assert float(c_mse["loss_change_from_no_update"]) == -2.0
    assert c_mse["is_winner"] == "true"
    assert c_mse["probe_batches_sha256"] == f"{1:064x}"
    assert c_mse["probe_batch_count"] == "3"

    with draw_output.open(newline="", encoding="utf-8") as handle:
        draws = list(csv.DictReader(handle))
    assert tuple(draws[0]) == MODULE.DRAW_COLUMNS
    selected = next(
        row
        for row in draws
        if row["state_step"] == "0"
        and row["arm_label"] == "ratio:1"
        and row["antithetic_pair_index"] == "0"
        and row["antithetic_sign"] == "positive"
    )
    assert float(selected["probe_loss"]) == pytest.approx(0.9)
    assert float(selected["pair_mean_loss"]) == 1.0
    assert float(selected["loss_minus_non_dp"]) == pytest.approx(-0.6)


def test_schema_v2_relative_arm_provenance_is_reconstructed(tmp_path):
    record = _record(0)
    for arm in record["arms"][:3]:
        del arm["arm_label"]
        del arm["threshold_source"]
        del arm["configured_value"]
    source = tmp_path / "trajectory-00" / "oracle_mse_every_step.jsonl"
    _write(source, [record])

    rows, _draws = MODULE.build_tables(
        [MODULE.TrajectorySource("trajectory-00", source)], expected_states=1
    )

    assert rows[0]["arm_label"] == "ratio:0.5"
    assert rows[0]["threshold_source"] == "c_mse_multiplier"
    assert rows[0]["configured_value"] == 0.5


@pytest.mark.parametrize(
    "records, message",
    [
        ([_record(0), _record(0)], "duplicate state steps"),
        ([_record(0), _record(2)], "missing state steps"),
    ],
)
def test_export_fails_fast_on_duplicate_or_missing_steps(
    tmp_path, records, message
):
    source = tmp_path / "trajectory-00" / "oracle_mse_every_step.jsonl"
    _write(source, records)

    with pytest.raises(ValueError, match=message):
        MODULE.build_tables(
            [MODULE.TrajectorySource("trajectory-00", source)],
            expected_states=3 if records[-1]["state_step"] == 2 else 1,
        )


def test_export_fails_fast_on_nonfinite_number(tmp_path):
    record = _record(0)
    record["arms"][0]["theory_primary_mse"] = math.nan
    source = tmp_path / "trajectory-00" / "oracle_mse_every_step.jsonl"
    _write(source, [record])

    with pytest.raises(ValueError, match="non-finite"):
        MODULE.build_tables(
            [MODULE.TrajectorySource("trajectory-00", source)], expected_states=1
        )


def test_export_rejects_duplicate_arm_identity_and_trajectory_id(tmp_path):
    record = _record(0)
    record["arms"][1]["arm_label"] = record["arms"][0]["arm_label"]
    source = tmp_path / "trajectory-00" / "oracle_mse_every_step.jsonl"
    _write(source, [record])

    with pytest.raises(ValueError, match="duplicate arm label"):
        MODULE.build_tables(
            [MODULE.TrajectorySource("trajectory-00", source)], expected_states=1
        )

    second = tmp_path / "trajectory-01" / "oracle_mse_every_step.jsonl"
    _write(second, [_record(0)])
    with pytest.raises(ValueError, match="identifiers must be unique"):
        MODULE.build_tables(
            [
                MODULE.TrajectorySource("same", source),
                MODULE.TrajectorySource("same", second),
            ],
            expected_states=1,
        )


def test_infer_trajectory_id_uses_nearest_trajectory_directory():
    path = Path(
        "/runs/trajectory-09/model_output/oracle_mse_every_step.jsonl"
    )
    assert MODULE._parse_source(str(path)).trajectory_id == "trajectory-09"
    explicit = MODULE._parse_source(f"seed-nine={path}")
    assert explicit.trajectory_id == "seed-nine"
    assert explicit.path == path
