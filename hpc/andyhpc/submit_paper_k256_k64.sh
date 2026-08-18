#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/env.sh"

TEST_ONLY=0
case "${1:-}" in
    "") ;;
    --test-only) TEST_ONLY=1 ;;
    -h|--help)
        echo "Usage: hpc/andyhpc/submit_paper_k256_k64.sh [--test-only]"
        exit 0
        ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac

ACTUAL_COMMIT=$(git -C "$DPAGGZO_REPO" rev-parse HEAD)
if [[ "$ACTUAL_COMMIT" != "$DPAGGZO_COMMIT" ]]; then
    echo "Checkout mismatch: expected $DPAGGZO_COMMIT, found $ACTUAL_COMMIT" >&2
    exit 2
fi

"$PYTHON_BIN" scripts/hpc_preflight.py \
    --require-roberta-data \
    hpc/andyhpc/configs/mnli_dpaggzo_n256_eps6_analysis_test.yaml
"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"

RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)}
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_ID contains unsupported characters: $RUN_ID" >&2
    exit 2
fi
PROFILE_ROOT=$DPAGGZO_PAPER_RUN_ROOT/k256-k64
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}

PARTITIONS=${DPAGGZO_PARTITIONS:-dual_h200,quad_h200}
TIME_LIMIT=${DPAGGZO_TIME:-2-12:00:00}
CPUS=${DPAGGZO_CPUS:-8}
MEMORY=${DPAGGZO_MEM:-192G}
mkdir -p "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"

SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
if ((TEST_ONLY == 0)); then
    if ! mkdir -m 700 "$OUTPUT_ROOT"; then
        echo "Refusing to reuse output root: $OUTPUT_ROOT" >&2
        exit 2
    fi
    install -d -m 700 "$SOURCE_SNAPSHOT"
    rsync -a \
        --exclude='.pytest_cache/' \
        --exclude='__pycache__/' \
        "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_paper_k256_k64_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" \
        --output-root "$OUTPUT_ROOT" \
        --opt-model "$DPAGGZO_OPT_MODEL_ROOT" \
        --squad "$DPAGGZO_SQUAD_DATASET"
else
    SOURCE_SNAPSHOT=$DPAGGZO_REPO
fi

SBATCH_ARGS=(
    --parsable
    --job-name dpaggzo-k256k64
    --partition "$PARTITIONS"
    --nodes 1
    --ntasks 2
    --gres gpu:2
    --cpus-per-task "$CPUS"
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

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT"
printf 'models=roberta-large-355m,opt-1.3b method=baseline K=256,64\n'
printf 'roberta=MNLI,epsilon6,C2.5,LR1e-4 opt=SQuAD,epsilon2,C2,LR6e-5\n'
printf 'partition=%s gpus=2 cpus_per_task=%s mem=%s time=%s\n' \
    "$PARTITIONS" "$CPUS" "$MEMORY" "$TIME_LIMIT"
printf 'output=%s\n' "$OUTPUT_ROOT"
printf 'source_snapshot=%s\n' "$SOURCE_SNAPSHOT"

SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! SUBMISSION=$(
    "$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
        "$SOURCE_SNAPSHOT/hpc/andyhpc/paper-k256-k64-baselines.sbatch"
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
fi
