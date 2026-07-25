#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?usage: run_opt_k1_loss_alignment.sh RUN_ROOT TRAJECTORY_ID DIRECTION_SEED SAMPLER_SEED DP_NOISE_SEED ORACLE_SEED}
TRAJECTORY_ID=${2:?missing trajectory id}
RANDOM_DIRECTION_SEED=${3:?missing random-direction seed}
SAMPLER_SEED=${4:?missing sampler seed}
DP_NOISE_SEED=${5:?missing DP-noise seed}
ORACLE_MSE_SEED=${6:?missing oracle-noise seed}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

STEPS=${ALIGN_STEPS:-1000}
EVAL_STEPS=${ALIGN_EVAL_STEPS:-250}
ORACLE_STEPS=${ALIGN_ORACLE_STEPS:-0,100,500,900,999}
ORACLE_PAIRS=${ALIGN_ORACLE_PAIRS:-8}
ORACLE_PROBES=${ALIGN_ORACLE_PROBES:-4}
EXPECTED_SHADOW_STATES=${ALIGN_EXPECTED_SHADOW_STATES:-5}
EVAL_BATCH_SIZE=${ALIGN_EVAL_BATCH_SIZE:-32}

if [[ -e "$RUN_ROOT/model_output" || -e "$RUN_ROOT/final_metrics.json" ]]; then
    echo "Refusing to overwrite K1 loss-alignment run under $RUN_ROOT" >&2
    exit 2
fi
install -d -m 700 "$RUN_ROOT"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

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
DP_CLIP=200 \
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
TAG="k1-loss-alignment-realized-b-trajectory-${TRAJECTORY_ID}" \
OUTPUT_DIR="$RUN_ROOT/model_output" \
RESULT_FILE="$RUN_ROOT/final_metrics.json" \
PYTHON_BIN="$PYTHON_BIN" \
bash opt/examples/dpaggzo.sh --per_device_eval_batch_size "$EVAL_BATCH_SIZE"

"$PYTHON_BIN" "$DPAGGZO_REPO/scripts/analyze_oracle_loss_alignment.py" \
    "$RUN_ROOT/model_output" \
    --expected-shadow-states "$EXPECTED_SHADOW_STATES" \
    --output "$RUN_ROOT/oracle_loss_alignment_summary.json" \
    >"$RUN_ROOT/oracle_loss_alignment_summary.stdout" \
    2>"$RUN_ROOT/oracle_loss_alignment_summary.stderr"
