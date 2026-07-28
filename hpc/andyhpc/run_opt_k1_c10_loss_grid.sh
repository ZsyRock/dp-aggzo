#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?usage: run_opt_k1_c10_loss_grid.sh RUN_ROOT TRAJECTORY_ID DIRECTION_SEED SAMPLER_SEED DP_NOISE_SEED ORACLE_SEED}
TRAJECTORY_ID=${2:?missing trajectory id}
RANDOM_DIRECTION_SEED=${3:?missing random-direction seed}
SAMPLER_SEED=${4:?missing sampler seed}
DP_NOISE_SEED=${5:?missing DP-noise seed}
ORACLE_MSE_SEED=${6:?missing oracle-noise seed}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

STEPS=${C10_GRID_STEPS:-1000}
EVAL_STEPS=${C10_GRID_EVAL_STEPS:-250}
ORACLE_STEPS=${C10_GRID_ORACLE_STEPS:-0,1,2,5,10,20,50,100,200,300,400,500,600,700,800,900,999}
ORACLE_PAIRS=${C10_GRID_ORACLE_PAIRS:-16}
ORACLE_PROBES=${C10_GRID_ORACLE_PROBES:-4}
EVERY_STEP_PAIRS=${C10_GRID_EVERY_STEP_PAIRS:-2}
EVERY_STEP_PROBES=${C10_GRID_EVERY_STEP_PROBES:-1}
EXPECTED_SHADOW_STATES=${C10_GRID_EXPECTED_SHADOW_STATES:-17}
EXPECTED_EVERY_STEPS=${C10_GRID_EXPECTED_EVERY_STEPS:-$STEPS}
EVAL_BATCH_SIZE=${C10_GRID_EVAL_BATCH_SIZE:-32}
COMPARISON_MULTIPLIERS=${ORACLE_MSE_EVERY_STEP_COMPARISON_MULTIPLIERS:-0.125,0.25,0.5,0.75,1,1.25,1.5,2,3,4}
ABSOLUTE_THRESHOLDS=${ORACLE_MSE_EVERY_STEP_ABSOLUTE_THRESHOLDS:-10}
PROBE_POLICY=${ORACLE_MSE_EVERY_STEP_PROBE_POLICY:-fixed_prefix}
FIXED_TRAINING_THRESHOLD=${C10_GRID_TRAINING_THRESHOLD:-10}

if [[ "$FIXED_TRAINING_THRESHOLD" != "10" ]]; then
    echo "Formal C10 profile requires C10_GRID_TRAINING_THRESHOLD=10" >&2
    exit 2
fi
if [[ "$PROBE_POLICY" != "fixed_prefix" ]]; then
    echo "Formal C10 profile requires fixed_prefix every-step probes" >&2
    exit 2
fi
if [[ -e "$RUN_ROOT/model_output" || -e "$RUN_ROOT/final_metrics.json" ]]; then
    echo "Refusing to overwrite C10 broad-grid run under $RUN_ROOT" >&2
    exit 2
fi
install -d -m 700 "$RUN_ROOT"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Only the first formal trajectory keeps all four 250-step Trainer checkpoints.
# Every other trajectory uses the repository default save_total_limit=1.  The
# immutable pretrained model asset is the reproducible state-step-zero source.
CHECKPOINT_ARGS=()
if [[ "$TRAJECTORY_ID" == "00" || "$TRAJECTORY_ID" == "0" ]]; then
    CHECKPOINT_ARGS+=(--save_steps 250 --save_total_limit 4)
else
    CHECKPOINT_ARGS+=(--save_steps "$EVAL_STEPS" --save_total_limit 1)
fi

cd "$DPAGGZO_REPO"
MODEL="$DPAGGZO_OPT_MODEL_ROOT" \
TASK=SQuAD \
MODE=ft \
LR=2e-6 \
EPS=1e-3 \
SEED=0 \
TRAIN=1000 \
DEV=500 \
EVAL=1000 \
STEPS="$STEPS" \
EVAL_STEPS="$EVAL_STEPS" \
DP_EPS=2 \
DP_DELTA=1e-5 \
DP_CLIP="$FIXED_TRAINING_THRESHOLD" \
DP_SAMPLE_RATE=0.064 \
EXPECTED_BATCH_SIZE= \
N=1 \
METHOD=baseline \
RANDOM_DIRECTION_SEED="$RANDOM_DIRECTION_SEED" \
SAMPLER_SEED="$SAMPLER_SEED" \
DP_NOISE_SEED="$DP_NOISE_SEED" \
PRIVACY_RNG_MODE=reproducible_non_private \
LOGGING_MODE=diagnostic_non_private \
DIAGNOSTIC_HIST_BINS=32 \
ORACLE_MSE_STEPS="$ORACLE_STEPS" \
ORACLE_MSE_NOISE_PAIRS="$ORACLE_PAIRS" \
ORACLE_MSE_SEED="$ORACLE_MSE_SEED" \
ORACLE_MSE_PROBE_BATCHES="$ORACLE_PROBES" \
ORACLE_MSE_C_MIN=1e-8 \
ORACLE_MSE_C_MAX= \
ORACLE_MSE_SAVE_FINAL=false \
ORACLE_MSE_PRIMARY_REFERENCE=realized_batch_size \
ORACLE_MSE_SNAPSHOT_MODE=analysis_only \
ORACLE_MSE_TRAINING_CONTROLLER=false \
ORACLE_MSE_EVERY_STEP_ENABLED=true \
ORACLE_MSE_EVERY_STEP_NOISE_PAIRS="$EVERY_STEP_PAIRS" \
ORACLE_MSE_EVERY_STEP_PROBE_BATCHES="$EVERY_STEP_PROBES" \
ORACLE_MSE_EVERY_STEP_PROBE_POLICY="$PROBE_POLICY" \
ORACLE_MSE_EVERY_STEP_COMPARISON_MULTIPLIERS="$COMPARISON_MULTIPLIERS" \
ORACLE_MSE_EVERY_STEP_ABSOLUTE_THRESHOLDS="$ABSOLUTE_THRESHOLDS" \
TAG="k1-fixed-c10-broad-grid-trajectory-${TRAJECTORY_ID}" \
OUTPUT_DIR="$RUN_ROOT/model_output" \
RESULT_FILE="$RUN_ROOT/final_metrics.json" \
PYTHON_BIN="$PYTHON_BIN" \
bash opt/examples/dpaggzo.sh \
    --per_device_eval_batch_size "$EVAL_BATCH_SIZE" \
    "${CHECKPOINT_ARGS[@]}"

"$PYTHON_BIN" "$DPAGGZO_REPO/scripts/analyze_oracle_loss_alignment.py" \
    "$RUN_ROOT/model_output" \
    --expected-shadow-states "$EXPECTED_SHADOW_STATES" \
    --output "$RUN_ROOT/oracle_loss_alignment_strong_summary.json" \
    >"$RUN_ROOT/oracle_loss_alignment_strong_summary.stdout" \
    2>"$RUN_ROOT/oracle_loss_alignment_strong_summary.stderr"

"$PYTHON_BIN" "$DPAGGZO_REPO/scripts/analyze_oracle_every_step.py" \
    "$RUN_ROOT/model_output/oracle_mse_every_step.jsonl" \
    --output "$RUN_ROOT/oracle_mse_every_step_summary.json" \
    >"$RUN_ROOT/oracle_mse_every_step_summary.stdout" \
    2>"$RUN_ROOT/oracle_mse_every_step_summary.stderr"

# Independently verify the contract that matters for this profile.  In
# particular, no exact oracle C may have replaced the real mechanism's C=10.
"$PYTHON_BIN" - \
    "$RUN_ROOT/model_output/oracle_mse_every_step.jsonl" \
    "$RUN_ROOT/fixed_c10_every_step_audit.json" \
    "$EXPECTED_EVERY_STEPS" <<'PY'
import json
import math
import os
import sys
from pathlib import Path

stream = Path(sys.argv[1])
output = Path(sys.argv[2])
expected = int(sys.argv[3])
steps = []
probe_hashes = set()
arm_counts = []
for line_number, line in enumerate(stream.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
        continue
    try:
        record = json.loads(line)
        step = int(record["state_step"])
        controller = record["oracle_training_controller"]
        threshold = float(controller["threshold_used_by_same_mechanism_step"])
        arms = record["arms"]
        non_dp_mezo_loss = float(
            record["one_step_probe_loss_references"][
                "non_dp_mezo_realized_batch"
            ]
        )
    except Exception as exc:
        raise SystemExit(f"invalid every-step record at line {line_number}: {exc}")
    if bool(controller["enabled"]):
        raise SystemExit(f"oracle training controller enabled at state {step}")
    if not math.isclose(threshold, 10.0, rel_tol=0.0, abs_tol=1e-12):
        raise SystemExit(f"real mechanism threshold drifted from C=10 at state {step}: {threshold}")
    if not any(math.isclose(float(arm["threshold"]), 10.0, rel_tol=0.0, abs_tol=1e-12) for arm in arms):
        raise SystemExit(f"absolute C=10 comparison arm missing at state {step}")
    if not any(bool(arm.get("is_c_mse")) for arm in arms):
        raise SystemExit(f"C_MSE comparison arm missing at state {step}")
    if not math.isfinite(non_dp_mezo_loss):
        raise SystemExit(f"non-DP MeZO reference loss is non-finite at state {step}")
    steps.append(step)
    arm_counts.append(len(arms))
    probe_hashes.add(str(record["probe_batches_sha256"]))

if steps != list(range(expected)):
    raise SystemExit(f"every-step stream is not exactly states 0..{expected - 1}")
if len(probe_hashes) != 1:
    raise SystemExit("fixed_prefix probe hash changed across optimizer states")
if min(arm_counts, default=0) < 10:
    raise SystemExit("broad comparison grid unexpectedly has fewer than ten unique arms")

payload = {
    "schema_version": 1,
    "profile": "fixed-c10-broad-grid",
    "state_count": len(steps),
    "first_state_step": steps[0],
    "last_state_step": steps[-1],
    "oracle_training_controller_enabled": False,
    "fixed_training_threshold": 10.0,
    "fixed_probe_hash": next(iter(probe_hashes)),
    "minimum_unique_arm_count": min(arm_counts),
    "maximum_unique_arm_count": max(arm_counts),
    "all_checks_passed": True,
}
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
fd = os.open(output, flags, 0o600)
with os.fdopen(fd, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")
PY
