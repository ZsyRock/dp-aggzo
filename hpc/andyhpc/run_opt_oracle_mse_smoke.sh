#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?usage: run_opt_oracle_mse_smoke.sh RUN_ROOT}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

if [[ -e "$RUN_ROOT/model_output" || -e "$RUN_ROOT/runtime_metrics.json" ]]; then
    echo "Refusing to overwrite an existing oracle smoke run under $RUN_ROOT" >&2
    exit 2
fi
install -d -m 700 "$RUN_ROOT"
export DPAGGZO_CUDA_METRICS_FILE=$RUN_ROOT/runtime_metrics.json
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd "$DPAGGZO_REPO"
MODEL="$DPAGGZO_OPT_MODEL_ROOT" \
TASK=SQuAD \
MODE=ft \
LR=1e-5 \
EPS=1e-3 \
SEED=0 \
TRAIN=1000 \
DEV=500 \
EVAL=1000 \
STEPS=1 \
EVAL_STEPS=1 \
DP_EPS=2 \
DP_DELTA=1e-5 \
DP_CLIP=7.5 \
DP_SAMPLE_RATE=0.064 \
EXPECTED_BATCH_SIZE= \
N=16 \
METHOD=baseline \
RANDOM_DIRECTION_SEED=100 \
SAMPLER_SEED=314159 \
DP_NOISE_SEED=271828 \
PRIVACY_RNG_MODE=reproducible_non_private \
LOGGING_MODE=diagnostic_non_private \
DIAGNOSTIC_HIST_BINS=32 \
ORACLE_MSE_STEPS=0 \
ORACLE_MSE_NOISE_PAIRS=1 \
ORACLE_MSE_SEED=20260724 \
ORACLE_MSE_PROBE_BATCHES=1 \
ORACLE_MSE_C_MIN=1e-8 \
ORACLE_MSE_C_MAX= \
ORACLE_MSE_SAVE_FINAL=true \
TAG=oracle-mse-real-step-smoke-v1 \
OUTPUT_DIR="$RUN_ROOT/model_output" \
RESULT_FILE="$RUN_ROOT/final_metrics.json" \
PYTHON_BIN="$SCRIPT_DIR/python_with_cuda_metrics.sh" \
bash opt/examples/dpaggzo.sh
