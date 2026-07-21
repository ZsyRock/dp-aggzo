#!/usr/bin/env bash
#SBATCH --job-name=dp-aggzo-pair
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}
CONFIG_PATH=${CONFIG_PATH:-configs/roberta/mnli_dpaggzo_n64.yaml}
CONDA_ENV_NAME=${CONDA_ENV_NAME:-dpzero}
PYTHON_BIN=${PYTHON_BIN:-python}

# CONDA_SH is the most portable explicit override for clusters whose login
# shell does not initialize Conda.  Otherwise derive it from an active Conda
# executable, a discoverable base, or the two common per-user installations.
CONDA_SH=${CONDA_SH:-}
if [[ -z "$CONDA_SH" && -n "${CONDA_EXE:-}" ]]; then
    CONDA_BASE=$(cd -- "$(dirname -- "$CONDA_EXE")/.." && pwd)
    CONDA_SH=$CONDA_BASE/etc/profile.d/conda.sh
fi
if [[ -z "$CONDA_SH" ]] && command -v conda >/dev/null 2>&1; then
    CONDA_BASE=$(conda info --base)
    CONDA_SH=$CONDA_BASE/etc/profile.d/conda.sh
fi
if [[ -z "$CONDA_SH" ]]; then
    for CANDIDATE in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh"; do
        if [[ -f "$CANDIDATE" ]]; then
            CONDA_SH=$CANDIDATE
            break
        fi
    done
fi
if [[ ! -f "$CONDA_SH" ]]; then
    echo "Conda initialization script not found; submit with CONDA_SH=/path/to/conda.sh" >&2
    exit 2
fi
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$CONDA_ENV_NAME"

# Put large, reusable downloads on persistent scratch by default.  Every path
# can be supplied by the submit environment (for example: sbatch --export=ALL,CACHE_ROOT=...).
STORAGE_ROOT=${STORAGE_ROOT:-${SCRATCH:-$REPO_ROOT/outputs}}
CACHE_ROOT=${CACHE_ROOT:-$STORAGE_ROOT/dp-aggzo-cache}
OUTPUT_ROOT=${OUTPUT_ROOT:-$STORAGE_ROOT/dp-aggzo-paired}
export HF_HOME=${HF_HOME:-$CACHE_ROOT/huggingface}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$HF_HOME/transformers}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$HF_HOME/datasets}
export TORCH_HOME=${TORCH_HOME:-$CACHE_ROOT/torch}
export HF_HUB_DISABLE_TELEMETRY=${HF_HUB_DISABLE_TELEMETRY:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
mkdir -p "$HF_HUB_CACHE" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" "$OUTPUT_ROOT"

METHODS=(baseline slaclip)
ARRAY_INDEX=${SLURM_ARRAY_TASK_ID:?run this file as the 0-1 Slurm array declared above}
if (( ARRAY_INDEX < 0 || ARRAY_INDEX >= ${#METHODS[@]} )); then
    echo "SLURM_ARRAY_TASK_ID must be 0 (baseline) or 1 (slaclip)" >&2
    exit 2
fi
METHOD=${METHODS[$ARRAY_INDEX]}

cd "$REPO_ROOT"
echo "job=${SLURM_JOB_ID:-unknown} array_index=$ARRAY_INDEX method=$METHOD config=$CONFIG_PATH"
"$PYTHON_BIN" scripts/hpc_preflight.py \
    --require-cuda \
    --require-roberta-data \
    "$CONFIG_PATH"

# Materialize the shared immutable manifest under a short lock before both
# array arms launch.  This avoids a partial-file read if the two tasks resolve
# the same pair at precisely the same time; training itself is not serialized.
if ! command -v flock >/dev/null 2>&1; then
    echo "flock is required to coordinate the paired manifest" >&2
    exit 2
fi
MANIFEST_LOCK=$OUTPUT_ROOT/.paired-manifest.lock
(
    flock -x 9
    "$PYTHON_BIN" scripts/run_paired.py \
        "$CONFIG_PATH" \
        --only "$METHOD" \
        --dry-run \
        --output-root "$OUTPUT_ROOT" >/dev/null
) 9>"$MANIFEST_LOCK"

"$PYTHON_BIN" scripts/run_paired.py \
    "$CONFIG_PATH" \
    --only "$METHOD" \
    --output-root "$OUTPUT_ROOT"
