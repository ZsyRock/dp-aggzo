#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT=${1:?usage: run_roberta_paper_k256_eps6.sh RUN_ROOT}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/env.sh"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd "$DPAGGZO_REPO"
"$PYTHON_BIN" scripts/hpc_preflight.py \
    --require-cuda \
    --require-roberta-data \
    hpc/andyhpc/configs/mnli_dpaggzo_n256_eps6_analysis_test.yaml
"$PYTHON_BIN" scripts/run_paired.py \
    hpc/andyhpc/configs/mnli_dpaggzo_n256_eps6_analysis_test.yaml \
    --only baseline \
    --output-root "$RUN_ROOT"
