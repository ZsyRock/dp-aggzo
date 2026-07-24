#!/usr/bin/env bash
#SBATCH --job-name=dpaggzo-k256k64
#SBATCH --partition=dual_h200,quad_h200
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=2-12:00:00
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?DPAGGZO_REPO must point to the per-run source snapshot}"
: "${OUTPUT_ROOT:?OUTPUT_ROOT must be exported by the submitter}"
SITE_DIR=$DPAGGZO_REPO/hpc/andyhpc
module purge
source "$SITE_DIR/env.sh"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TMPDIR=$SCRATCH/tmp/${SLURM_JOB_ID:?}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
mkdir -p "$TMPDIR" "$OUTPUT_ROOT"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT

ACTUAL_COMMIT=$(git -C "$DPAGGZO_REPO" rev-parse HEAD)
if [[ "$ACTUAL_COMMIT" != "$DPAGGZO_COMMIT" ]]; then
    echo "Checkout mismatch: expected $DPAGGZO_COMMIT, found $ACTUAL_COMMIT" >&2
    exit 2
fi
"$PYTHON_BIN" "$SITE_DIR/write_paper_k256_k64_manifest.py" \
    --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" \
    --verify-existing

ROBERTA_ROOT=$OUTPUT_ROOT/roberta355m-mnli-k256-eps6-seed42
OPT_ROOT=$OUTPUT_ROOT/opt1.3b-squad-k64-eps2-seed0
mkdir "$ROBERTA_ROOT" "$OPT_ROOT"

printf 'job=%s host=%s commit=%s source=%s output=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$ACTUAL_COMMIT" \
    "$DPAGGZO_REPO" "$OUTPUT_ROOT"
nvidia-smi

srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --gpus-per-task=1 --gpu-bind=single:1 --mem=96G --unbuffered \
    --output="$ROBERTA_ROOT/stdout.log" --error="$ROBERTA_ROOT/stderr.log" \
    "$SITE_DIR/run_roberta_paper_k256_eps6.sh" "$ROBERTA_ROOT" &
ROBERTA_PID=$!

srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --gpus-per-task=1 --gpu-bind=single:1 --mem=96G --unbuffered \
    --output="$OPT_ROOT/stdout.log" --error="$OPT_ROOT/stderr.log" \
    "$SITE_DIR/run_opt_paper_k64_eps2.sh" "$OPT_ROOT" &
OPT_PID=$!

set +e
wait "$ROBERTA_PID"
ROBERTA_RC=$?
wait "$OPT_PID"
OPT_RC=$?

"$PYTHON_BIN" "$DPAGGZO_REPO/scripts/summarize_clipping.py" \
    "$ROBERTA_ROOT" --output "$ROBERTA_ROOT/clipping_summary.json" \
    >"$ROBERTA_ROOT/clipping_summary.stdout" \
    2>"$ROBERTA_ROOT/clipping_summary.stderr"
ROBERTA_SUMMARY_RC=$?
"$PYTHON_BIN" "$DPAGGZO_REPO/scripts/summarize_clipping.py" \
    "$OPT_ROOT" --output "$OPT_ROOT/clipping_summary.json" \
    >"$OPT_ROOT/clipping_summary.stdout" \
    2>"$OPT_ROOT/clipping_summary.stderr"
OPT_SUMMARY_RC=$?
set -e

OVERALL_SUCCESS=false
if ((ROBERTA_RC == 0 && OPT_RC == 0 && ROBERTA_SUMMARY_RC == 0 && OPT_SUMMARY_RC == 0)); then
    OVERALL_SUCCESS=true
fi
printf '{\n  "roberta_exit_code": %d,\n  "opt_exit_code": %d,\n  "roberta_summary_exit_code": %d,\n  "opt_summary_exit_code": %d,\n  "overall_success": %s\n}\n' \
    "$ROBERTA_RC" "$OPT_RC" "$ROBERTA_SUMMARY_RC" "$OPT_SUMMARY_RC" \
    "$OVERALL_SUCCESS" >"$OUTPUT_ROOT/completion_status.json"

if [[ "$OVERALL_SUCCESS" != true ]]; then
    echo "Failure: roberta=$ROBERTA_RC opt=$OPT_RC roberta_summary=$ROBERTA_SUMMARY_RC opt_summary=$OPT_SUMMARY_RC" >&2
    exit 1
fi
