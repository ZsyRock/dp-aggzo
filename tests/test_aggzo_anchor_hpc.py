import importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/"hpc/andyhpc/aggzo-anchor-utility-1000-manifest.py"
RUNNER=ROOT/"hpc/andyhpc/run_aggzo_anchor_utility_1000_lane.sh"
SBATCH=ROOT/"hpc/andyhpc/aggzo-anchor-utility-1000-a100.sbatch"
SUBMIT=ROOT/"hpc/andyhpc/submit_aggzo_anchor_utility_1000.sh"
SMOKE=ROOT/"hpc/andyhpc/run_aggzo_anchor_smoke.sh"
def module():
 spec=importlib.util.spec_from_file_location("anchor_manifest",MANIFEST); value=importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value
def test_manifest_has_requested_m16_t8_t16_and_direct_baseline():
 rows=module().lanes(); assert len(rows)==15
 assert {(x["name"],x["period_length_T"],x["anchor_m"]) for x in rows}=={("fixed_t1",1,1),("anchor_fixed_t8",8,16),("anchor_signed_t8",8,16),("anchor_fixed_t16",16,16),("anchor_signed_t16",16,16)}
 assert {x["steps"] for x in rows}=={1000}
def test_runner_enforces_anchor_then_scalar_signed_without_oracle():
 source=RUNNER.read_text(); assert "ZO_PERIOD_ANCHOR_NUM_DIRECTIONS=\"$ANCHOR_M\"" in source
 assert "PRIVACY_RNG_MODE=system" in source and "LOGGING_MODE=dp_safe" in source
 assert 'row.get("signed_auxiliary_emitted") is not False' in source
 assert 'row.get("signed_auxiliary_emitted") is not True' in source
 assert "ORACLE_CETA_VISIBLE_ONLY_LIVE=true" in source and "ORACLE_CETA_SAVE_RAW_SCALES=false" in source
 assert "model_space_rms_after_rescaling" in source
def test_one_a100_one_allocation_no_arrays_or_nested_submission():
 batch=SBATCH.read_text(); submit=SUBMIT.read_text(); runner=RUNNER.read_text()
 assert "#SBATCH --gres=gpu:a100:1" in batch and "#SBATCH --array" not in batch
 assert "--gres gpu:a100:1" in submit and "lane_count\":15" in submit
 assert batch.count("srun ")==2 and "sbatch" not in runner
 assert "run_aggzo_anchor_smoke.sh" in batch
def test_gpu_smoke_supplies_distinct_cuda_metrics_outputs():
 source=SMOKE.read_text()
 assert 'DPAGGZO_CUDA_METRICS_FILE="$OUT/training_runtime_metrics.json"' in source
 assert 'DPAGGZO_CUDA_METRICS_FILE="$OUT/validation_runtime_metrics.json"' in source
 assert source.index("training_runtime_metrics.json") < source.index("validation_runtime_metrics.json")
 assert 'DPAGGZO_SIGNAL_RELAY_MARKER="$OUT/SIGNAL_RELAY_SENT.json"' in source
 assert 'DPAGGZO_TRAINER_PID_FILE="$OUT/trainer.pid"' in source
 assert '"model_space_rms_after_rescaling"' in source
