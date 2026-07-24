#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

TEST_ONLY=0
case "${1:-}" in
    "") ;;
    --test-only) TEST_ONLY=1 ;;
    -h|--help)
        echo "Usage: hpc/andyhpc/submit_oracle_mse_pilot.sh [--test-only]"
        exit 0
        ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"

RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)}
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_ID contains unsupported characters: $RUN_ID" >&2
    exit 2
fi
PROFILE_ROOT=${DPAGGZO_ORACLE_RUN_ROOT:-$DPAGGZO_RUN_ROOT/experiments/oracle-mse-pilot}
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot

PARTITIONS=${DPAGGZO_PARTITIONS:-dual_h200,quad_h200}
TIME_LIMIT=${DPAGGZO_TIME:-1-00:00:00}
CPUS=${DPAGGZO_CPUS:-8}
MEMORY=${DPAGGZO_MEM:-96G}
AFTEROK_JOB_ID=${DPAGGZO_AFTEROK_JOB_ID:-}
if [[ -n "$AFTEROK_JOB_ID" && ! "$AFTEROK_JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "DPAGGZO_AFTEROK_JOB_ID must be a numeric Slurm job id" >&2
    exit 2
fi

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
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_oracle_mse_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" \
        --output-root "$OUTPUT_ROOT" \
        --opt-model "$DPAGGZO_OPT_MODEL_ROOT" \
        --squad "$DPAGGZO_SQUAD_DATASET"
else
    # Slurm --test-only validates the request but never starts the worker, so
    # it must not create a formal experiment or a source snapshot.
    SOURCE_SNAPSHOT=$DPAGGZO_REPO
fi

SBATCH_ARGS=(
    --parsable
    --job-name dpaggzo-oracle
    --partition "$PARTITIONS"
    --nodes 1
    --ntasks 1
    --gres gpu:1
    --cpus-per-task "$CPUS"
    --mem "$MEMORY"
    --time "$TIME_LIMIT"
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
)
if [[ -n "${DPAGGZO_ACCOUNT:-}" ]]; then
    SBATCH_ARGS+=(--account "$DPAGGZO_ACCOUNT")
fi
if [[ -n "$AFTEROK_JOB_ID" ]]; then
    SBATCH_ARGS+=(--dependency "afterok:$AFTEROK_JOB_ID")
fi
if ((TEST_ONLY)); then
    SBATCH_ARGS+=(--test-only)
fi

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID"
printf 'profile=OPT-1.3B/SQuAD K16 oracle-MSE pilot\n'
printf 'states=0,100,500,900,999 final=1000 ratios=0.25,0.5,1,1.5,2 pairs=8 probes=4\n'
printf 'partition=%s gpus=1 cpus=%s mem=%s time=%s\n' \
    "$PARTITIONS" "$CPUS" "$MEMORY" "$TIME_LIMIT"
printf 'dependency_afterok=%s\n' "${AFTEROK_JOB_ID:-none}"
printf 'output=%s\nsource_snapshot=%s\n' "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! SUBMISSION=$(
    "$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
        "$SOURCE_SNAPSHOT/hpc/andyhpc/oracle-mse-opt-k16.sbatch"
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
