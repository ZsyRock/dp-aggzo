#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
export PYTHONDONTWRITEBYTECODE=1

TEST_ONLY=0
RESUME_ROOT=
while (($#)); do
    case "$1" in
        --test-only) TEST_ONLY=1; shift ;;
        --resume)
            (($# >= 2)) || { echo "--resume requires OUTPUT_ROOT" >&2; exit 2; }
            RESUME_ROOT=$2
            shift 2
            ;;
        -h|--help)
            echo "Usage: hpc/andyhpc/submit_oracle_ceta_a100.sh [--test-only] [--resume OUTPUT_ROOT]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if ((TEST_ONLY)) && [[ -n "$RESUME_ROOT" ]]; then
    echo "--test-only and --resume are mutually exclusive" >&2
    exit 2
fi

# Resolve every scientific default before source snapshotting. Resume attempts
# restore these values from the immutable manifest, not from a changed shell.
export ORACLE_CETA_ACCOUNTING_HORIZON=${ORACLE_CETA_ACCOUNTING_HORIZON:-1000}
export ORACLE_CETA_PILOT_STEPS=${ORACLE_CETA_PILOT_STEPS:-30}
export ORACLE_CETA_SNAPSHOT_STEPS=${ORACLE_CETA_SNAPSHOT_STEPS:-0,5,10,20,29}
export ORACLE_CETA_CANDIDATE_MULTIPLIERS=${ORACLE_CETA_CANDIDATE_MULTIPLIERS:-0.25,0.375,0.5,0.625,0.75,0.875,1,1.25,1.5,2,3,4}
export ORACLE_CETA_ABSOLUTE_CANDIDATES=${ORACLE_CETA_ABSOLUTE_CANDIDATES:-}
export ORACLE_CETA_SURFACE_C_MULTIPLIERS=${ORACLE_CETA_SURFACE_C_MULTIPLIERS:-0.25,0.5,0.75,1,1.5,2,4}
export ORACLE_CETA_SURFACE_ETA_MULTIPLIERS=${ORACLE_CETA_SURFACE_ETA_MULTIPLIERS:-0,0.25,0.5,0.75,1,1.5,2,4}
export ORACLE_CETA_INITIAL_C=${ORACLE_CETA_INITIAL_C:-10}
export ORACLE_CETA_INITIAL_ETA=${ORACLE_CETA_INITIAL_ETA:-2e-6}
export ORACLE_CETA_NUM_BINS=${ORACLE_CETA_NUM_BINS:-40}
export ORACLE_CETA_C_MIN=${ORACLE_CETA_C_MIN:-0.25}
export ORACLE_CETA_C_MAX=${ORACLE_CETA_C_MAX:-40}
export ORACLE_CETA_ETA_MIN=${ORACLE_CETA_ETA_MIN:-0}
export ORACLE_CETA_ETA_MAX=${ORACLE_CETA_ETA_MAX:-1e-4}
export ORACLE_CETA_C_EMA_RATE=${ORACLE_CETA_C_EMA_RATE:-0.5}
export ORACLE_CETA_ETA_EMA_RATE=${ORACLE_CETA_ETA_EMA_RATE:-0.5}
export ORACLE_CETA_MAX_C_RELATIVE_CHANGE=${ORACLE_CETA_MAX_C_RELATIVE_CHANGE:-0.25}
export ORACLE_CETA_MAX_ETA_RELATIVE_CHANGE=${ORACLE_CETA_MAX_ETA_RELATIVE_CHANGE:-1}
export ORACLE_CETA_WEAK_SIGNAL_TOLERANCE=${ORACLE_CETA_WEAK_SIGNAL_TOLERANCE:-1e-12}
export ORACLE_CETA_VISIBLE_ONLY_LIVE=${ORACLE_CETA_VISIBLE_ONLY_LIVE:-0}
export ORACLE_CETA_EVAL_STEPS=${ORACLE_CETA_EVAL_STEPS:-10}
export ORACLE_CETA_SAVE_STEPS=${ORACLE_CETA_SAVE_STEPS:-10}
export ORACLE_CETA_SAVE_TOTAL_LIMIT=${ORACLE_CETA_SAVE_TOTAL_LIMIT:-8}
export ORACLE_CETA_RUN_C_ONLY=${ORACLE_CETA_RUN_C_ONLY:-0}
export ORACLE_CETA_TRAIN_SEED=${ORACLE_CETA_TRAIN_SEED:-0}
export ORACLE_CETA_DIRECTION_SEED=${ORACLE_CETA_DIRECTION_SEED:-100}
export ORACLE_CETA_SAMPLER_SEED=${ORACLE_CETA_SAMPLER_SEED:-314159}
export ORACLE_CETA_DP_NOISE_SEED=${ORACLE_CETA_DP_NOISE_SEED:-271828}
export ORACLE_CETA_ORACLE_SEED=${ORACLE_CETA_ORACLE_SEED:-20260730}
export GIT_OPTIONAL_LOCKS=0

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"

MANIFEST_NAME=write_oracle_ceta_manifest.py
PROFILE_ROOT=${DPAGGZO_ORACLE_CETA_ROOT:-$DPAGGZO_RUN_ROOT/experiments/oracle-ceta-coupled}
if [[ -n "$RESUME_ROOT" ]]; then
    OUTPUT_ROOT=$(realpath -e -- "$RESUME_ROOT")
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    [[ -d "$SOURCE_SNAPSHOT" ]] || {
        echo "Missing resume source snapshot: $SOURCE_SNAPSHOT" >&2
        exit 2
    }
    [[ ! -f "$OUTPUT_ROOT/completion_status.json" ]] || {
        echo "Run is already complete; refusing resume" >&2
        exit 2
    }
    RESUME_ENV=$OUTPUT_ROOT/.resume-env-${BASHPID}
    [[ ! -e "$RESUME_ENV" ]] || {
        echo "Refusing to overwrite resume environment: $RESUME_ENV" >&2
        exit 2
    }
    trap 'rm -f -- "$RESUME_ENV"' EXIT
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --write-resume-env "$RESUME_ENV"
    # shellcheck disable=SC1090
    source "$RESUME_ENV"
    rm -f -- "$RESUME_ENV"
    trap - EXIT
    DPAGGZO_RESUME=1
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --verify-existing
    RUN_ID=$("$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --get run_id)
else
    DPAGGZO_RESUME=0
    RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)-2xa100}
    [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || {
        echo "Unsafe RUN_ID: $RUN_ID" >&2
        exit 2
    }
    OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    if ((TEST_ONLY == 0)); then
        install -d -m 700 "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"
        mkdir -m 700 "$OUTPUT_ROOT"
        install -d -m 700 "$SOURCE_SNAPSHOT"
        SOURCE_FILE_LIST=$OUTPUT_ROOT/.source-files-${BASHPID}.nul
        [[ ! -e "$SOURCE_FILE_LIST" ]] || {
            echo "Refusing to overwrite source list: $SOURCE_FILE_LIST" >&2
            exit 2
        }
        trap 'rm -f -- "$SOURCE_FILE_LIST"' EXIT
        git -C "$DPAGGZO_REPO" ls-files -co --exclude-standard -z \
            >"$SOURCE_FILE_LIST"
        rsync -a --from0 --files-from="$SOURCE_FILE_LIST" \
            "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
        rm -f -- "$SOURCE_FILE_LIST"
        trap - EXIT
        rsync -a "$DPAGGZO_REPO/.git/" "$SOURCE_SNAPSHOT/.git/"
        "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
            --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
            --opt-model "$DPAGGZO_OPT_MODEL_ROOT" \
            --squad "$DPAGGZO_SQUAD_DATASET" \
            --python-environment "$DPAGGZO_ENV" \
            --run-id "$RUN_ID"
        chmod -R go-rwx,u-w "$SOURCE_SNAPSHOT"
    else
        SOURCE_SNAPSHOT=$DPAGGZO_REPO
    fi
fi

SBATCH_ARGS=(
    --parsable
    --job-name dpzo-ceta-oracle
    --partition a100
    --nodes 1
    --ntasks 2
    --gres gpu:a100:2
    --cpus-per-task 8
    --mem 192G
    --time 2-12:00:00
    --signal B:USR1@21600
    --no-requeue
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
)
[[ -z "${DPAGGZO_ACCOUNT:-}" ]] || SBATCH_ARGS+=(--account "$DPAGGZO_ACCOUNT")
if ((TEST_ONLY)); then SBATCH_ARGS+=(--test-only); fi

printf 'profile=OPT-1.3B/SQuAD scalar-DP-ZO oracle coupled C/eta pilot\n'
printf 'allocation=1 node,2xA100,16 CPU,192G,60h; one Slurm job\n'
printf 'C0=%s eta0=%s horizon=%s pilot=%s K=%s snapshots=%s\n' \
    "$ORACLE_CETA_INITIAL_C" "$ORACLE_CETA_INITIAL_ETA" \
    "$ORACLE_CETA_ACCOUNTING_HORIZON" "$ORACLE_CETA_PILOT_STEPS" \
    "$ORACLE_CETA_NUM_BINS" "$ORACLE_CETA_SNAPSHOT_STEPS"
printf 'required=fixed_dpzo,raw_loss_surrogate_lag_one_rolling optional_c_only=%s\n' \
    "$ORACLE_CETA_RUN_C_ONLY"
printf 'resume=%s output=%s source=%s\n' \
    "$DPAGGZO_RESUME" "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID,DPAGGZO_RESUME=$DPAGGZO_RESUME"
SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! SUBMISSION=$(
    "$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
        "$SOURCE_SNAPSHOT/hpc/andyhpc/oracle-ceta-a100.sbatch"
); then
    if ((TEST_ONLY == 0)); then
        printf 'sbatch failed at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
            >"$OUTPUT_ROOT/submission_failed.txt"
        chmod 600 "$OUTPUT_ROOT/submission_failed.txt"
    fi
    exit 1
fi
printf '%s\n' "$SUBMISSION"
if ((TEST_ONLY == 0)); then
    RECORD_ARGS=(
        --repo "$SOURCE_SNAPSHOT"
        --output-root "$OUTPUT_ROOT"
        --record-submission "$SUBMISSION"
    )
    if [[ "$DPAGGZO_RESUME" == 1 ]]; then
        RECORD_ARGS+=(--resume-attempt)
    fi
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
        "${RECORD_ARGS[@]}"
fi
