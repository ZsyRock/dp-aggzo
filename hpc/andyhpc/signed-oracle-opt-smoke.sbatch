#!/usr/bin/env bash
#SBATCH --job-name=dpaggzo-soracle
#SBATCH --partition=dual_h200,quad_h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?DPAGGZO_REPO must point to the per-run source snapshot}"
: "${DPAGGZO_ENV:?DPAGGZO_ENV must point to the pinned Python environment}"
: "${OUTPUT_ROOT:?OUTPUT_ROOT must be the new per-run Scratch directory}"
: "${DPAGGZO_RUN_ID:?DPAGGZO_RUN_ID must be exported by the submitter}"
: "${DPAGGZO_EXPECTED_GPU:?DPAGGZO_EXPECTED_GPU must be H200 or A100}"
: "${DPAGGZO_JOB_MEMORY:?DPAGGZO_JOB_MEMORY must match the allocation}"

SITE_DIR=$DPAGGZO_REPO/hpc/andyhpc
module purge
# shellcheck source=env.sh
source "$SITE_DIR/env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TMPDIR=$SCRATCH/tmp/${SLURM_JOB_ID:?}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
install -d -m 700 "$TMPDIR"
chmod 700 "$OUTPUT_ROOT"
chmod 500 "$DPAGGZO_REPO"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT

MANIFEST_TOOL=$SITE_DIR/write_signed_oracle_smoke_manifest.py
"$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --verify-existing
"$PYTHON_BIN" "$SITE_DIR/verify_paper_assets.py"

MANIFEST_GPU=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" \
    --get execution.gpu_type)
if [[ "$MANIFEST_GPU" != "$DPAGGZO_EXPECTED_GPU" ]]; then
    echo "GPU preregistration mismatch: manifest=$MANIFEST_GPU request=$DPAGGZO_EXPECTED_GPU" >&2
    exit 2
fi

export DPAGGZO_SOURCE_COMMIT
DPAGGZO_SOURCE_COMMIT=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" \
    --get repository.commit)
export DPAGGZO_SOURCE_HASH
DPAGGZO_SOURCE_HASH=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" \
    --get repository.checkout_tree_sha256)
export DPAGGZO_SUBMISSION_MANIFEST=$OUTPUT_ROOT/submission_manifest.json

RUN_RELATIVE=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" \
    --get execution.run_relative_dir)
if [[ -z "$RUN_RELATIVE" || "$RUN_RELATIVE" == /* || "$RUN_RELATIVE" == *..* ]]; then
    echo "Unsafe run-relative path in manifest: $RUN_RELATIVE" >&2
    exit 2
fi
RUN_ROOT=$OUTPUT_ROOT/$RUN_RELATIVE
if ! mkdir -m 700 "$RUN_ROOT"; then
    echo "Refusing to reuse Signed-oracle run directory: $RUN_ROOT" >&2
    exit 2
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "${GPU_NAME^^}" != *"$DPAGGZO_EXPECTED_GPU"* ]]; then
    echo "Allocated GPU does not match request: expected=$DPAGGZO_EXPECTED_GPU found=$GPU_NAME" >&2
    exit 2
fi
printf 'job=%s host=%s gpu=%s commit=%s source_hash=%s output=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$GPU_NAME" "$DPAGGZO_SOURCE_COMMIT" \
    "$DPAGGZO_SOURCE_HASH" "$OUTPUT_ROOT"
nvidia-smi >"$OUTPUT_ROOT/nvidia-smi.txt"

set +e
srun --exact --exclusive --nodes=1 --ntasks=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
    --gpus-per-task=1 --gpu-bind=single:1 --mem="$DPAGGZO_JOB_MEMORY" \
    --unbuffered --output="$RUN_ROOT/stdout.log" --error="$RUN_ROOT/stderr.log" \
    bash "$SITE_DIR/run_opt_signed_oracle_smoke.sh" "$RUN_ROOT"
TRAINING_RC=$?

# Finalization is the success gate.  It requires at least one verified
# state-step-*-signed-* directory and, for every scheduled state, COMPLETE plus
# signed_oracle_report.json and all three required JSONL analysis streams.
"$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --finalize \
    --training-exit-code "$TRAINING_RC"
FINALIZE_RC=$?
set -e

if ((TRAINING_RC != 0 || FINALIZE_RC != 0)); then
    echo "Signed-oracle smoke failed: training=$TRAINING_RC finalize=$FINALIZE_RC" >&2
    exit 1
fi
printf 'Signed-oracle smoke completed with verified COMPLETE reports: %s\n' \
    "$OUTPUT_ROOT"
