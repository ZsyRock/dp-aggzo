#!/usr/bin/env bash
set -euo pipefail

: "${DPAGGZO_ENV:?DPAGGZO_ENV must point to the pinned Python environment}"
: "${DPAGGZO_CUDA_METRICS_FILE:?DPAGGZO_CUDA_METRICS_FILE must be set}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$DPAGGZO_ENV/bin/python" "$SCRIPT_DIR/run_with_cuda_metrics.py" \
    --output "$DPAGGZO_CUDA_METRICS_FILE" -- "$@"
