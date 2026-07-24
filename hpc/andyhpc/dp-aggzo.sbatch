#!/usr/bin/env bash
#SBATCH --job-name=dp-aggzo-pair
#SBATCH --partition=quad_h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-12:00:00
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
module purge
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export TMPDIR=$SCRATCH/tmp/${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR" "$OUTPUT_ROOT" "$HF_HUB_CACHE" \
    "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"
cleanup() {
    case "$TMPDIR" in
        "$SCRATCH/tmp/$SLURM_JOB_ID") rmdir "$TMPDIR" 2>/dev/null || true ;;
    esac
}
trap cleanup EXIT

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Experiment Python is missing: $PYTHON_BIN" >&2
    exit 2
fi
if [[ "$(command -v python)" != "$PYTHON_BIN" ]]; then
    echo "python resolves outside the pinned environment: $(command -v python)" >&2
    exit 2
fi
MODEL_LINK=$DPAGGZO_REPO/roberta/data/models/roberta-large
if [[ ! -s "$MODEL_LINK/pytorch_model.bin" ]]; then
    echo "Local RoBERTa-large weights are missing: $MODEL_LINK/pytorch_model.bin" >&2
    exit 2
fi
ACTUAL_COMMIT=$(git -C "$DPAGGZO_REPO" rev-parse HEAD)
if [[ "$ACTUAL_COMMIT" != "$DPAGGZO_COMMIT" ]]; then
    echo "Checkout mismatch: expected $DPAGGZO_COMMIT, found $ACTUAL_COMMIT" >&2
    exit 2
fi

case "${RUN_MODE:?}" in
    pair) RUN_ARGS=() ;;
    baseline|slaclip) RUN_ARGS=(--only "$RUN_MODE") ;;
    *)
        echo "RUN_MODE must be pair, baseline, or slaclip" >&2
        exit 2
        ;;
esac

cd "$DPAGGZO_REPO"
printf 'job=%s host=%s mode=%s commit=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$RUN_MODE" "$ACTUAL_COMMIT"
nvidia-smi
"$PYTHON_BIN" scripts/hpc_preflight.py \
    --require-cuda \
    --require-roberta-data \
    "$CONFIG_PATH"

"$PYTHON_BIN" scripts/run_paired.py \
    "$CONFIG_PATH" \
    "${RUN_ARGS[@]}" \
    --output-root "$OUTPUT_ROOT"

if [[ "$RUN_MODE" == "pair" ]]; then
    "$PYTHON_BIN" scripts/summarize_pair.py "$OUTPUT_ROOT" \
        | tee "$OUTPUT_ROOT/pair_summary.json"
fi
