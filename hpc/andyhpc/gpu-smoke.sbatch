#!/usr/bin/env bash
#SBATCH --job-name=dp-aggzo-smoke
#SBATCH --partition=quad_h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
module purge
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export TMPDIR=$SCRATCH/tmp/${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR" "$DPAGGZO_RUN_ROOT/slurm"
cleanup() {
    case "$TMPDIR" in
        "$SCRATCH/tmp/$SLURM_JOB_ID") rmdir "$TMPDIR" 2>/dev/null || true ;;
    esac
}
trap cleanup EXIT

cd "$DPAGGZO_REPO"
printf 'job=%s host=%s commit=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$(git rev-parse HEAD)"
nvidia-smi
"$PYTHON_BIN" scripts/hpc_preflight.py --require-cuda "$CONFIG_PATH"
"$PYTHON_BIN" "$SCRIPT_DIR/gpu_smoke.py"
