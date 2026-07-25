#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

TEST_ONLY=0
GPUS=${DPAGGZO_GPUS:-1}
while (($#)); do
    case "$1" in
        --test-only) TEST_ONLY=1 ;;
        --gpus)
            shift
            GPUS=${1:?--gpus requires 1 or 2}
            ;;
        -h|--help)
            echo "Usage: hpc/andyhpc/submit_k1_loss_alignment.sh [--gpus 1|2] [--test-only]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
if [[ ! "$GPUS" =~ ^[12]$ ]]; then
    echo "--gpus must be 1 or 2" >&2
    exit 2
fi
export ALIGN_LANE_COUNT=$GPUS

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"

RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)}
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_ID contains unsupported characters: $RUN_ID" >&2
    exit 2
fi
PROFILE_ROOT=${DPAGGZO_LOSS_ALIGNMENT_RUN_ROOT:-$DPAGGZO_RUN_ROOT/experiments/k1-loss-alignment}
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot

PARTITIONS=${DPAGGZO_PARTITIONS:-quad_h200,dual_h200}
TIME_LIMIT=${DPAGGZO_TIME:-12:00:00}
CPUS_PER_TASK=${DPAGGZO_CPUS_PER_TASK:-8}
MEMORY=${DPAGGZO_MEM:-$((96 * GPUS))G}
export ALIGN_TIME_LIMIT=$TIME_LIMIT
export ALIGN_MEMORY=$MEMORY

if ((TEST_ONLY == 0)); then
    install -d -m 700 "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"
    if ! mkdir -m 700 "$OUTPUT_ROOT"; then
        echo "Refusing to reuse output root: $OUTPUT_ROOT" >&2
        exit 2
    fi
    install -d -m 700 "$SOURCE_SNAPSHOT"
    rsync -a \
        --exclude='.pytest_cache/' \
        --exclude='__pycache__/' \
        "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
    chmod 700 "$SOURCE_SNAPSHOT"
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_loss_alignment_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --opt-model "$DPAGGZO_OPT_MODEL_ROOT" --squad "$DPAGGZO_SQUAD_DATASET"
else
    SOURCE_SNAPSHOT=$DPAGGZO_REPO
fi

SBATCH_ARGS=(
    --parsable
    --job-name dpzo-mse-loss
    --partition "$PARTITIONS"
    --nodes 1
    --ntasks "$GPUS"
    --gres "gpu:$GPUS"
    --cpus-per-task "$CPUS_PER_TASK"
    --mem "$MEMORY"
    --time "$TIME_LIMIT"
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
)
if [[ -n "${DPAGGZO_ACCOUNT:-}" ]]; then
    SBATCH_ARGS+=(--account "$DPAGGZO_ACCOUNT")
fi
if ((TEST_ONLY)); then
    SBATCH_ARGS+=(--test-only)
fi

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID,ALIGN_LANE_COUNT=$GPUS,ALIGN_TIME_LIMIT=$TIME_LIMIT,ALIGN_MEMORY=$MEMORY"
printf 'profile=OPT-1.3B/SQuAD K1 realized-B coefficient-MSE/loss alignment\n'
printf 'trajectories=12 states=0,100,500,900,999 ratios=0.25,0.5,1,1.5,2 pairs=8 probes=4 eval_batch=32\n'
printf 'training=steps1000,epsilon2,C200,LR2e-6,K1 primary_reference=realized_batch_size\n'
printf 'partition=%s gpus=%s tasks=%s cpus_per_task=%s mem=%s time=%s\n' \
    "$PARTITIONS" "$GPUS" "$GPUS" "$CPUS_PER_TASK" "$MEMORY" "$TIME_LIMIT"
printf 'output=%s\nsource_snapshot=%s\n' "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! SUBMISSION=$(
    "$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
        "$SOURCE_SNAPSHOT/hpc/andyhpc/k1-loss-alignment.sbatch"
); then
    if ((TEST_ONLY == 0)); then
        printf 'sbatch failed at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
            >"$OUTPUT_ROOT/submission_failed.txt"
    fi
    exit 1
fi
printf '%s\n' "$SUBMISSION"
if ((TEST_ONLY == 0)); then
    printf '%s\n' "$SUBMISSION" >"$OUTPUT_ROOT/slurm_job_id.txt"
    chmod 600 "$OUTPUT_ROOT/slurm_job_id.txt"
fi
