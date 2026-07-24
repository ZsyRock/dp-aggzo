#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT=${1:?usage: run_opt_paper_baseline.sh RUN_ROOT}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/env.sh"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

mkdir -p "$RUN_ROOT"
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
STEPS=1000 \
EVAL_STEPS=250 \
DP_EPS=2 \
DP_DELTA=1e-5 \
DP_CLIP=7.5 \
DP_SAMPLE_RATE=0.064 \
N=16 \
METHOD=baseline \
RANDOM_DIRECTION_SEED=100 \
SAMPLER_SEED=-1 \
PRIVACY_RNG_MODE=system \
LOGGING_MODE=diagnostic_non_private \
DIAGNOSTIC_HIST_BINS=32 \
OUTPUT_DIR="$RUN_ROOT/model_output" \
RESULT_FILE="$RUN_ROOT/final_metrics.json" \
PYTHON_BIN="$PYTHON_BIN" \
bash opt/examples/dpaggzo.sh
