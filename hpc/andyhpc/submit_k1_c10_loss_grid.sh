#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

TEST_ONLY=0
while (($#)); do
    case "$1" in
        --test-only) TEST_ONLY=1 ;;
        -h|--help)
            echo "Usage: hpc/andyhpc/submit_k1_c10_loss_grid.sh [--test-only]"
            echo "Set DPAGGZO_C10_DEPENDENCY_JOB_ID=none to disable the default afterany dependency."
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
export C10_GRID_LANE_COUNT=2
export C10_GRID_TRAJECTORY_COUNT=6

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"

RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)}
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_ID contains unsupported characters: $RUN_ID" >&2
    exit 2
fi
PROFILE_ROOT=${DPAGGZO_C10_GRID_RUN_ROOT:-$DPAGGZO_RUN_ROOT/experiments/k1-fixed-c10-broad-grid}
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot

PARTITION=quad_h200
TIME_LIMIT=${DPAGGZO_TIME:-24:00:00}
CPUS_PER_TASK=${DPAGGZO_CPUS_PER_TASK:-8}
MEMORY=${DPAGGZO_MEM:-192G}
export C10_GRID_TIME_LIMIT=$TIME_LIMIT
export C10_GRID_MEMORY=$MEMORY

# The current v3 experiment owns this account's two-H200 quota.  Default to an
# afterany dependency so this submission cannot contend with it.  This runtime
# scheduling choice is deliberately not embedded in the scientific manifest.
DEPENDENCY_JOB_ID=${DPAGGZO_C10_DEPENDENCY_JOB_ID:-1329532}
DEPENDENCY_ARG=()
if [[ -n "$DEPENDENCY_JOB_ID" && "$DEPENDENCY_JOB_ID" != "none" ]]; then
    if [[ ! "$DEPENDENCY_JOB_ID" =~ ^[0-9]+$ ]]; then
        echo "DPAGGZO_C10_DEPENDENCY_JOB_ID must be a numeric job id or none" >&2
        exit 2
    fi
    DEPENDENCY_ARG=(--dependency "afterany:$DEPENDENCY_JOB_ID")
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
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_c10_loss_grid_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --opt-model "$DPAGGZO_OPT_MODEL_ROOT" --squad "$DPAGGZO_SQUAD_DATASET"
else
    SOURCE_SNAPSHOT=$DPAGGZO_REPO
fi

SBATCH_ARGS=(
    --parsable
    --job-name dpzo-c10-lossgrid
    --partition "$PARTITION"
    --nodes 1
    --ntasks 2
    --gres gpu:2
    --cpus-per-task "$CPUS_PER_TASK"
    --mem "$MEMORY"
    --time "$TIME_LIMIT"
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
    "${DEPENDENCY_ARG[@]}"
)
if [[ -n "${DPAGGZO_ACCOUNT:-}" ]]; then
    SBATCH_ARGS+=(--account "$DPAGGZO_ACCOUNT")
fi
if ((TEST_ONLY)); then
    SBATCH_ARGS+=(--test-only)
fi

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID,C10_GRID_LANE_COUNT=2,C10_GRID_TRAJECTORY_COUNT=6,C10_GRID_TIME_LIMIT=$TIME_LIMIT,C10_GRID_MEMORY=$MEMORY"
printf 'profile=OPT-1.3B/SQuAD K1 fixed-C10 broad-grid one-step loss alignment (NON-PRIVATE)\n'
printf 'trajectories=6 every_steps=0..999 ratios=0.125,0.25,0.5,0.75,1,1.25,1.5,2,3,4 absolute=10 every_pairs=2 every_probes=1 probe_policy=fixed_prefix\n'
printf 'strong_states=0,1,2,5,10,20,50,100,200,300,400,500,600,700,800,900,999 strong_ratios=0.25,0.5,1,1.5,2 strong_pairs=16 strong_probes=4 eval_batch=32\n'
printf 'training=steps1000,epsilon2-nominal,C_fixed10,LR2e-6,K1 primary_reference=realized_batch_size oracle_controller=false\n'
printf 'partition=%s gpus=%s tasks=%s cpus_per_task=%s mem=%s time=%s\n' \
    "$PARTITION" 2 2 "$CPUS_PER_TASK" "$MEMORY" "$TIME_LIMIT"
printf 'dependency=%s\n' "${DEPENDENCY_ARG[*]:-none}"
printf 'output=%s\nsource_snapshot=%s\n' "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! SUBMISSION=$(
    "$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
        "$SOURCE_SNAPSHOT/hpc/andyhpc/k1-c10-loss-grid.sbatch"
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
    printf '%s\n' "${DEPENDENCY_ARG[*]:-none}" >"$OUTPUT_ROOT/slurm_dependency.txt"
    chmod 600 "$OUTPUT_ROOT/slurm_job_id.txt" "$OUTPUT_ROOT/slurm_dependency.txt"
fi
