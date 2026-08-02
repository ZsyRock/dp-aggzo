import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "replay_oracle_ceta_policy.py"


def _module():
    name = "replay_oracle_ceta_policy_for_tests"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _selection(
    candidates,
    etas,
    objective,
    *,
    current_c,
    current_eta,
    selected_index=0,
    valid=None,
):
    return {
        "valid": True,
        "fallback_reason": None,
        "current_C": current_c,
        "current_eta": current_eta,
        "feasible": {"candidates": candidates},
        "feasible_sign_valid": valid or [True] * len(candidates),
        "stabilized_eta": etas,
        "local_surrogate_J": objective,
        "selected_index": selected_index,
    }


def _event(selection, *, step=0, lane_mode="joint"):
    used = {
        "step": step,
        "C": selection["current_C"],
        "eta": selection["current_eta"],
    }
    installed_index = selection["selected_index"]
    installed_c = selection["feasible"]["candidates"][installed_index]
    installed_eta = selection["stabilized_eta"][installed_index]
    return {
        "event_type": "training_mechanism_release",
        "step": step + 1,
        "oracle_ceta_non_private": {
            "source_step": step,
            "target_step": step + 1,
            "used_control": used,
            "target_control": {
                "step": step + 1,
                "C": installed_c,
                "eta": installed_eta,
            },
            "raw_scales": [123456.125, -654321.25],
            "raw_oracle": {
                "mode": lane_mode,
                "unrestricted": selection,
                "visible": selection,
            },
        },
    }


def _write_run(root: Path, selections) -> Path:
    path = root / "arms" / "adaptive" / "model_output" / "privacy_events.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "".join(
            json.dumps(_event(selection, step=step), sort_keys=True) + "\n"
            for step, selection in enumerate(selections)
        ),
        encoding="utf-8",
    )
    return path


def test_replay_exposes_legacy_small_c_bias_and_robust_hold():
    module = _module()
    selection = _selection(
        [8.0, 8.660254, 10.0],
        [2.23e-6, 2.14e-6, 2.0e-6],
        [-9.611e-11, -9.669e-11, -9.711e-11],
        current_c=10.0,
        current_eta=2.0e-6,
        # Historical code selected the first candidate inside its oversized
        # absolute near-tie set.
        selected_index=0,
    )
    replay = module.replay_selection(selection)

    assert replay["valid"] is True
    assert replay["legacy"]["C"] == 8.0
    assert replay["exact_argmin"]["C"] == 10.0
    assert replay["robust_hold"]["C"] == 10.0
    assert replay["legacy_selects_lower_C_than_exact"] is True
    assert replay["legacy_selects_lower_C_than_current"] is True
    assert replay["exact_holds_current"] is True
    assert replay["robust_holds_current"] is True
    assert replay["legacy_reproduces_logged"] is True
    assert replay["legacy"]["absolute_J_regret"] == pytest.approx(1.0e-12)


def test_robust_rule_moves_only_for_scale_meaningful_improvement():
    module = _module()
    selection = _selection(
        [5.0, 8.0, 10.0],
        [3.0e-6, 2.2e-6, 2.0e-6],
        [-1.2e-10, -1.05e-10, -1.0e-10],
        current_c=10.0,
        current_eta=2.0e-6,
        selected_index=0,
    )
    replay = module.replay_selection(selection, relative_tolerance=0.15)

    # C=8 is within 15% of the minimum and closer in log-control space than
    # C=5.  Current C=10 is outside the near-optimal set.
    assert replay["exact_argmin"]["C"] == 5.0
    assert replay["robust_hold"]["C"] == 8.0
    assert replay["robust_holds_current"] is False
    assert replay["robust_decision"] == "move_to_nearest_scale_aware_near_optimum"
    assert replay["robust_hold"]["relative_J_regret"] == pytest.approx(0.125)


def test_analyze_and_write_owner_only_products_without_raw_scales(tmp_path: Path):
    module = _module()
    first = _selection(
        [8.0, 10.0],
        [2.2e-6, 2.0e-6],
        [-9.95e-11, -1.0e-10],
        current_c=10.0,
        current_eta=2.0e-6,
        selected_index=0,
    )
    second = _selection(
        [7.0, 8.0],
        [2.4e-6, 2.2e-6],
        [-1.1e-10, -1.0e-10],
        current_c=8.0,
        current_eta=2.2e-6,
        selected_index=0,
    )
    run = tmp_path / "run"
    _write_run(run, [first, second])

    payload = module.analyze_source(run)
    summary = payload["lane_summaries"]["adaptive"]
    assert summary["events"] == 2
    assert summary["valid_events"] == 2
    assert summary["legacy_not_exact_count"] == 1
    assert summary["legacy_lower_than_exact_count"] == 1
    assert summary["realized_final_to_initial_C_ratio"] == pytest.approx(0.7)

    output_dir = tmp_path / "products"
    json_path, csv_path = module.write_outputs(payload, output_dir)
    assert json_path.name == "analysis_summary.json"
    assert csv_path.name == "per_step.csv"
    assert json_path.is_file()
    assert csv_path.is_file()
    assert os.stat(output_dir).st_mode & 0o777 == 0o700
    assert os.stat(json_path).st_mode & 0o777 == 0o600
    assert os.stat(csv_path).st_mode & 0o777 == 0o600
    combined = json_path.read_text() + csv_path.read_text()
    assert "123456.125" not in combined
    assert "-654321.25" not in combined
    assert "one-step selector replay" in json_path.read_text()


def test_invalid_selection_is_reported_without_candidate_arrays():
    module = _module()
    replay = module.replay_selection(
        {"valid": False, "fallback_reason": "weak_or_invalid_rolling_anchor"}
    )
    assert replay == {
        "valid": False,
        "fallback_reason": "weak_or_invalid_rolling_anchor",
    }


@pytest.mark.parametrize(
    "keyword,value",
    [
        ("relative_tolerance", -1.0),
        ("absolute_tolerance", math.inf),
        ("legacy_tie_tolerance", -1.0e-12),
    ],
)
def test_replay_rejects_invalid_tolerances(keyword, value):
    module = _module()
    selection = _selection(
        [10.0],
        [2.0e-6],
        [-1.0e-10],
        current_c=10.0,
        current_eta=2.0e-6,
    )
    with pytest.raises(ValueError, match=keyword):
        module.replay_selection(selection, **{keyword: value})
