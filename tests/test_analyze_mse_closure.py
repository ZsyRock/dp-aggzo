import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_mse_closure.py"
SPEC = importlib.util.spec_from_file_location("analyze_mse_closure", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _event(step, released):
    return {
        "event_type": "training_mechanism_release",
        "step": step,
        "num_directions": 2,
        "noise_std": 0.5,
        "non_private_diagnostics": {
            "clipping_delta_l2_norm": 1.0,
            "direction_vectors": {
                "unclipped_normalized_aggregate": [2.0, 0.0],
                "clipped_normalized_aggregate": [1.0, 0.0],
                "released_update": released,
            },
        },
    }


def test_analyze_source_reconstructs_expected_and_realized_mse(tmp_path):
    # Expected MSE is 1^2 + 2*0.5^2 = 1.5.  These two realized errors have
    # squared norms 1 and 2, so their mean closes exactly at 1.5.
    path = tmp_path / "privacy_events.jsonl"
    path.write_text(
        json.dumps(_event(1, [1.0, 0.0]))
        + "\n"
        + json.dumps(_event(2, [2.0, 2.0**0.5]))
        + "\n",
        encoding="utf-8",
    )

    result = MODULE.analyze_source(tmp_path, window_size=1)

    assert result["events"] == 2
    assert result["mean_clipping_bias_squared"] == pytest.approx(1.0)
    assert result["mean_expected_noise_energy"] == pytest.approx(0.5)
    assert result["mean_realized_noise_energy"] == pytest.approx(1.5)
    assert result["mean_realized_cross_term"] == pytest.approx(-1.0)
    assert result["mean_expected_mse"] == pytest.approx(1.5)
    assert result["mean_realized_squared_error"] == pytest.approx(1.5)
    assert result["mean_closure_residual"] == pytest.approx(0.0)
    assert result["max_abs_clipping_bias_squared_log_gap"] == pytest.approx(0.0)
    assert result["conditional_gaussian_residual_standard_error"] > 0.0
    assert len(result["windows"]) == 2


def test_analysis_requires_exact_diagnostic_vectors(tmp_path):
    path = tmp_path / "privacy_events.jsonl"
    path.write_text(
        json.dumps({"event_type": "training_mechanism_release", "step": 1})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non_private_diagnostics"):
        MODULE.analyze_source(tmp_path)
