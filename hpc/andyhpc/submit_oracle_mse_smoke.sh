#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

TEST_ONLY=0
GPU_PROFILE=h200
while (($#)); do
    case "$1" in
        --test-only) TEST_ONLY=1; shift ;;
        --gpu)
            if (($# < 2)); then
                echo "--gpu requires h200 or a100" >&2
                exit 2
            fi
            GPU_PROFILE=${2,,}
            shift 2
            ;;
        -h|--help)
            echo "Usage: hpc/andyhpc/submit_oracle_mse_smoke.sh [--gpu h200|a100] [--test-only]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

case "$GPU_PROFILE" in
    h200)
        GPU_TYPE=H200
        DEFAULT_PARTITIONS=dual_h200,quad_h200
        GRES=gpu:h200:1
        ;;
    a100)
        GPU_TYPE=A100
        DEFAULT_PARTITIONS=a100
        GRES=gpu:a100:1
        ;;
    *) echo "--gpu must be h200 or a100" >&2; exit 2 ;;
esac

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"
RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)-${GPU_PROFILE}}
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_ID contains unsupported characters: $RUN_ID" >&2
    exit 2
fi
PROFILE_ROOT=${DPAGGZO_ORACLE_SMOKE_ROOT:-$DPAGGZO_RUN_ROOT/experiments/oracle-mse-smoke}
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
PARTITIONS=${DPAGGZO_PARTITIONS:-$DEFAULT_PARTITIONS}
TIME_LIMIT=${DPAGGZO_TIME:-02:00:00}
CPUS=${DPAGGZO_CPUS:-8}
MEMORY=${DPAGGZO_MEM:-96G}

if ((TEST_ONLY == 0)); then
    install -d -m 700 "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"
    if ! mkdir -m 700 "$OUTPUT_ROOT"; then
        echo "Refusing to reuse output root: $OUTPUT_ROOT" >&2
        exit 2
    fi
    install -d -m 700 "$SOURCE_SNAPSHOT"
    rsync -a --exclude='.pytest_cache/' --exclude='__pycache__/' \
        "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
    chmod 700 "$SOURCE_SNAPSHOT"
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_oracle_mse_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --opt-model "$DPAGGZO_OPT_MODEL_ROOT" \
        --squad "$DPAGGZO_SQUAD_DATASET" \
        --smoke --gpu-type "$GPU_TYPE"
else
    SOURCE_SNAPSHOT=$DPAGGZO_REPO
fi

SBATCH_ARGS=(
    --parsable
    --job-name dpaggzo-osmoke
    --partition "$PARTITIONS"
    --nodes 1
    --ntasks 1
    --gres "$GRES"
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

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID,DPAGGZO_EXPECTED_GPU=$GPU_TYPE"
printf 'profile=OPT-1.3B/SQuAD K16 real-step oracle smoke\n'
printf 'steps=1 oracle_state=0 final=1 pairs=1 probes=1 gpu=%s\n' "$GPU_TYPE"
printf 'partition=%s gres=%s cpus=%s mem=%s time=%s\n' \
    "$PARTITIONS" "$GRES" "$CPUS" "$MEMORY" "$TIME_LIMIT"
printf 'output=%s\nsource_snapshot=%s\n' "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! SUBMISSION=$(
    "$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
        "$SOURCE_SNAPSHOT/hpc/andyhpc/oracle-mse-opt-smoke.sbatch"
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
