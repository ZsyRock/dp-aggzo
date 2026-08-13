import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "hpc" / "andyhpc"
MANIFEST = SITE / "periodic-signed-512-manifest.py"
RUNNER = SITE / "run_periodic_signed_512_lane.sh"
SBATCH = SITE / "periodic-signed-512-a100.sbatch"
ANALYZER = ROOT / "scripts" / "analyze_periodic_signed_512.py"


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_manifest_is_one_a100_allocation_with_45_triplet_lanes() -> None:
    module = _module(MANIFEST, "periodic_signed_512_manifest")
    lanes = module._lanes()
    assert module.PERIODS == (4, 8, 16, 32, 64)
    assert module.ARMS == ("fixed", "oracle", "signed")
    assert module.STEPS == 512
    assert len(lanes) == 45
    assert len({lane["relative_dir"] for lane in lanes}) == 45
    for period in module.PERIODS:
        for seed in range(3):
            arms = {lane["arm"] for lane in lanes if lane["period_length_T"] == period and lane["seed_index"] == seed}
            assert arms == {"fixed", "oracle", "signed"}


def test_runner_and_sbatch_preserve_causal_sources_and_one_manifest_stream() -> None:
    runner = RUNNER.read_text(encoding="utf-8")
    sbatch = SBATCH.read_text(encoding="utf-8")
    assert 'LIVE_SOURCE=signed_release_projected' in runner
    assert 'ORACLE_CETA_LIVE_SOURCE="$LIVE_SOURCE"' in runner
    assert 'ORACLE_CETA_SAVE_RAW_SCALES=true' in runner
    assert "--input=/dev/null" in sbatch
    assert "--gres=gpu:a100:1" in sbatch
    assert "--time=1-16:00:00" in sbatch
    assert "[[ $(wc -l <\"$PLAN\") -eq 45 ]]" in sbatch
    assert "sbatch " not in sbatch.split("while IFS=$'\\t'", 1)[1]


def test_analyzer_accepts_complete_synthetic_triplets(tmp_path, monkeypatch) -> None:
    manifest_module = _module(MANIFEST, "periodic_signed_512_manifest_synth")
    analyzer = _module(ANALYZER, "analyze_periodic_signed_512_synth")
    lanes = manifest_module._lanes()
    manifest = {"design": {"lanes": lanes, "period_lengths_T": list(manifest_module.PERIODS)}}
    manifest_path = tmp_path / "submission_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    for lane in lanes:
        root = tmp_path / lane["relative_dir"]
        (root / "model_output").mkdir(parents=True)
        (root / "LANE_COMPLETE").write_text("ok\n", encoding="utf-8")
        arm = lane["arm"]
        loss = {"fixed": 2.0, "oracle": 1.7, "signed": 1.8}[arm]
        f1 = {"fixed": 0.30, "oracle": 0.34, "signed": 0.33}[arm]
        action = {"valid": True, "c_action": "hold", "eta_action": "increase"}
        events = []
        for step in range(2):
            events.append({
                "post_update_private_batch_loss": loss - 0.01 * step,
                "oracle_ceta_non_private": {
                    "live_controller": {"selected_choice": action},
                    "shadows": {"raw_common_visible": {"factorized_decision": {"factorized_decision": {"families": {"joint": action}}}}},
                },
                "C_before_step": 10.0, "eta_before_step": 2e-6,
                "period_reset": None,
            })
        (root / "model_output/privacy_events.jsonl").write_text("".join(json.dumps(row)+"\n" for row in events), encoding="utf-8")
        (root / "final_metrics.json").write_text(json.dumps({"f1": f1, "em": f1/2}), encoding="utf-8")
    output = tmp_path / "analysis/aggregate.json"
    monkeypatch.setattr("sys.argv", ["analyze", "--manifest", str(manifest_path), "--output-root", str(tmp_path), "--output", str(output)])
    analyzer.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["triplet_count"] == 15
    assert result["overall_release_driven_support"] is True
    assert all(row["supports_release_driven_periodic_signed"] for row in result["period_summaries"])
