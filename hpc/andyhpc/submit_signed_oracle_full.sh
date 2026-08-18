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
            echo "Usage: hpc/andyhpc/submit_signed_oracle_full.sh [--test-only] [--resume OUTPUT_ROOT]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if ((TEST_ONLY)) && [[ -n "$RESUME_ROOT" ]]; then
    echo "--test-only and --resume are mutually exclusive" >&2
    exit 2
fi

# Resolve the complete preregistered design before snapshotting source.
export SIGNED_ORACLE_TRAINING_STEPS=${SIGNED_ORACLE_TRAINING_STEPS:-1000}
export SIGNED_ORACLE_STEPS=${SIGNED_ORACLE_STEPS:-0,100,500,900,999}
export SIGNED_ORACLE_CHECKPOINT_FRACTIONS=
export SIGNED_ORACLE_C_MULTIPLIERS=${SIGNED_ORACLE_C_MULTIPLIERS:-0.125,0.16666666666666666,0.25,0.3333333333333333,0.5,0.6666666666666666,1,1.5,2,3,4,6,8}
export SIGNED_ORACLE_LOSS_C_MULTIPLIERS=${SIGNED_ORACLE_LOSS_C_MULTIPLIERS:-0.0625,0.125,0.16666666666666666,0.25,0.3333333333333333,0.5,0.6666666666666666,1,1.5,2,3,4,6,8}
export SIGNED_ORACLE_ETA_MULTIPLIERS=${SIGNED_ORACLE_ETA_MULTIPLIERS:-0.0625,0.125,0.25,0.5,1,2,4,8,16}
export SIGNED_ORACLE_NUM_NOISE_REPEATS=${SIGNED_ORACLE_NUM_NOISE_REPEATS:-200}
export SIGNED_ORACLE_EVAL_NUM_BATCHES=${SIGNED_ORACLE_EVAL_NUM_BATCHES:-1}
export SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS=${SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS:-400}
export SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES=${SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES:-4}
export SIGNED_ORACLE_STEP_MODE=${SIGNED_ORACLE_STEP_MODE:-plain_directional_step}
export SIGNED_ORACLE_NUM_BINS=${SIGNED_ORACLE_NUM_BINS:-40}
export SIGNED_ORACLE_SIGNED_RELEASE_REPEATS=${SIGNED_ORACLE_SIGNED_RELEASE_REPEATS:-1000}
export SIGNED_ORACLE_FINITE_DIFFERENCE_RADII=${SIGNED_ORACLE_FINITE_DIFFERENCE_RADII:-1e-5,3e-5,1e-4}
export SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS=${SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS:-1,4}
export SIGNED_ORACLE_SAVE_STEPS=${SIGNED_ORACLE_SAVE_STEPS:-100}
export SIGNED_ORACLE_SAVE_TOTAL_LIMIT=${SIGNED_ORACLE_SAVE_TOTAL_LIMIT:-12}
export SIGNED_ORACLE_EVAL_STEPS=${SIGNED_ORACLE_EVAL_STEPS:-100}
export SIGNED_ORACLE_TRAIN_SEEDS=${SIGNED_ORACLE_TRAIN_SEEDS:-0,1,2,3}
export SIGNED_ORACLE_DIRECTION_SEEDS=${SIGNED_ORACLE_DIRECTION_SEEDS:-100,10100,20100,30100}
export SIGNED_ORACLE_SAMPLER_SEEDS=${SIGNED_ORACLE_SAMPLER_SEEDS:-314159,324159,334159,344159}
export SIGNED_ORACLE_DP_NOISE_SEEDS=${SIGNED_ORACLE_DP_NOISE_SEEDS:-271828,281828,291828,301828}
export SIGNED_ORACLE_LANE_ORACLE_SEEDS=${SIGNED_ORACLE_LANE_ORACLE_SEEDS:-20260728,20270728,20280728,20290728}
export SIGNED_ORACLE_LANE_CONFIRMATORY_SEEDS=${SIGNED_ORACLE_LANE_CONFIRMATORY_SEEDS:-20260729,20270729,20280729,20290729}
export GIT_OPTIONAL_LOCKS=0

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"
PROFILE_ROOT=${DPAGGZO_SIGNED_ORACLE_FULL_ROOT:-$DPAGGZO_RUN_ROOT/experiments/signed-oracle-feasibility-full}
if [[ -n "$RESUME_ROOT" ]]; then
    OUTPUT_ROOT=$(realpath -e -- "$RESUME_ROOT")
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    [[ -d "$SOURCE_SNAPSHOT" ]] || { echo "Missing resume source snapshot" >&2; exit 2; }
    [[ ! -f "$OUTPUT_ROOT/completion_status.json" ]] || {
        echo "Run already has a completion status; refusing resume" >&2
        exit 2
    }
    # Resume semantics come from the immutable manifest, not from this
    # submitter's current defaults or the caller's ambient environment.  This
    # is essential when a preregistered run used an explicit override.
    RESUME_ENV_FILE=$OUTPUT_ROOT/.resume-env-${BASHPID}
    [[ ! -e "$RESUME_ENV_FILE" ]] || {
        echo "Refusing to overwrite resume environment file: $RESUME_ENV_FILE" >&2
        exit 2
    }
    trap 'rm -f -- "$RESUME_ENV_FILE"' EXIT
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_signed_oracle_full_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --write-resume-env "$RESUME_ENV_FILE"
    # shellcheck disable=SC1090
    source "$RESUME_ENV_FILE"
    rm -f -- "$RESUME_ENV_FILE"
    trap - EXIT
    DPAGGZO_RESUME=1
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_signed_oracle_full_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --verify-existing
    RUN_ID=$("$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_signed_oracle_full_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --get run_id)
else
    DPAGGZO_RESUME=0
    RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)-4xh200}
    [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Unsafe RUN_ID" >&2; exit 2; }
    OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    if ((TEST_ONLY == 0)); then
        install -d -m 700 "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"
        mkdir -m 700 "$OUTPUT_ROOT"
        install -d -m 700 "$SOURCE_SNAPSHOT"
        SOURCE_FILE_LIST=$OUTPUT_ROOT/.source-file-list-${BASHPID}.nul
        [[ ! -e "$SOURCE_FILE_LIST" ]] || {
            echo "Refusing to overwrite source file list: $SOURCE_FILE_LIST" >&2
            exit 2
        }
        trap 'rm -f -- "$SOURCE_FILE_LIST"' EXIT
        # Copy exactly the audited Git tracked + non-ignored untracked set.
        # Ignored caches or local modules can therefore never shadow imports.
        git -C "$DPAGGZO_REPO" ls-files -co --exclude-standard -z \
            >"$SOURCE_FILE_LIST"
        rsync -a --from0 --files-from="$SOURCE_FILE_LIST" \
            "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
        rm -f -- "$SOURCE_FILE_LIST"
        trap - EXIT
        # Git metadata is non-runtime provenance; retain it separately so the
        # snapshot can verify commit, branch, and dirty status in isolation.
        rsync -a "$DPAGGZO_REPO/.git/" "$SOURCE_SNAPSHOT/.git/"
        "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_signed_oracle_full_manifest.py" \
            --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
            --opt-model "$DPAGGZO_OPT_MODEL_ROOT" --squad "$DPAGGZO_SQUAD_DATASET" \
            --run-id "$RUN_ID"
        chmod -R go-rwx,u-w "$SOURCE_SNAPSHOT"
    else
        SOURCE_SNAPSHOT=$DPAGGZO_REPO
    fi
fi

SBATCH_ARGS=(
    --parsable --job-name dpzo-soracle-full --partition quad_h200
    --nodes 1 --ntasks 4 --gres gpu:h200:4 --cpus-per-task 12
    --mem 1400000M --time 2-12:00:00 --signal B:USR1@64800 --no-requeue --exclusive
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
)
[[ -z "${DPAGGZO_ACCOUNT:-}" ]] || SBATCH_ARGS+=(--account "$DPAGGZO_ACCOUNT")
if ((TEST_ONLY)); then SBATCH_ARGS+=(--test-only); fi

printf 'profile=OPT-1.3B/SQuAD scalar-DP-ZO Signed-oracle full ensemble\n'
printf 'allocation=1 exclusive node, 4xH200, 48 CPU, 1400000M, 60h; lanes=4 concurrent\n'
printf 'states=%s bins=%s loss_draws=%s confirmatory_draws=%s signed_draws=%s probes=%s/%s\n' \
    "$SIGNED_ORACLE_STEPS" "$SIGNED_ORACLE_NUM_BINS" \
    "$SIGNED_ORACLE_NUM_NOISE_REPEATS" \
    "$SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS" \
    "$SIGNED_ORACLE_SIGNED_RELEASE_REPEATS" \
    "$SIGNED_ORACLE_EVAL_NUM_BATCHES" \
    "$SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES"
printf 'resume=%s output=%s source=%s\n' "$DPAGGZO_RESUME" "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID,DPAGGZO_RESUME=$DPAGGZO_RESUME"
SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! SUBMISSION=$("$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
    "$SOURCE_SNAPSHOT/hpc/andyhpc/signed-oracle-opt-full.sbatch"); then
    if ((TEST_ONLY == 0)); then
        printf 'sbatch failed at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
            >"$OUTPUT_ROOT/submission_failed.txt"
        chmod 600 "$OUTPUT_ROOT/submission_failed.txt"
    fi
    exit 1
fi
printf '%s\n' "$SUBMISSION"
if ((TEST_ONLY == 0)); then
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_signed_oracle_full_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --record-submission "$SUBMISSION" --resume-attempt "$DPAGGZO_RESUME"
fi
