#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0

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
            echo "Usage: hpc/andyhpc/signed-ceta-evidence-submit.sh [--test-only] [--resume OUTPUT_ROOT]"
            exit 0
            ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
if ((TEST_ONLY)) && [[ -n "$RESUME_ROOT" ]]; then
    echo "--test-only and --resume are mutually exclusive" >&2
    exit 2
fi

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"
MANIFEST_NAME=signed-ceta-evidence-manifest.py
SBATCH_NAME=signed-ceta-evidence-a100.sbatch
PROFILE_ROOT=${DPAGGZO_SIGNED_CETA_EVIDENCE_ROOT:-$DPAGGZO_RUN_ROOT/experiments/signed-ceta-evidence}

resolve_replay_root() {
    if [[ -n "${SIGNED_CETA_EVIDENCE_REPLAY_ROOT:-}" ]]; then
        realpath -e -- "$SIGNED_CETA_EVIDENCE_REPLAY_ROOT"
        return
    fi
    local base=$DPAGGZO_RUN_ROOT/experiments/oracle-ceta-coupled
    local -a candidates=()
    local marker
    while IFS= read -r marker; do candidates+=("$(dirname -- "$marker")"); done < <(
        find "$base" -mindepth 2 -maxdepth 2 -type f \
            -name completion_status.json -print 2>/dev/null | sort -r
    )
    ((${#candidates[@]} > 0)) || {
        echo "no completed oracle-C/eta run found below $base" >&2
        return 2
    }
    realpath -e -- "${candidates[0]}"
}

if [[ -n "$RESUME_ROOT" ]]; then
    OUTPUT_ROOT=$(realpath -e -- "$RESUME_ROOT")
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    [[ -d "$SOURCE_SNAPSHOT" ]] || { echo "missing source snapshot" >&2; exit 2; }
    [[ ! -f "$OUTPUT_ROOT/completion_status.json" ]] || {
        echo "run is already complete" >&2
        exit 2
    }
    RESUME_ENV=$OUTPUT_ROOT/.resume-env-${BASHPID}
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
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --verify-existing
    RUN_ID=$("$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --get run_id)
else
    DPAGGZO_RESUME=0
    REPLAY_ROOT=$(resolve_replay_root)
    RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)-4xa100}
    [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "unsafe RUN_ID" >&2; exit 2; }
    OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    if ((TEST_ONLY == 0)); then
        install -d -m 700 "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"
        mkdir -m 700 "$OUTPUT_ROOT"
        install -d -m 700 "$SOURCE_SNAPSHOT"
        SOURCE_LIST=$OUTPUT_ROOT/.source-files-${BASHPID}.nul
        trap 'rm -f -- "$SOURCE_LIST"' EXIT
        git -C "$DPAGGZO_REPO" ls-files -co --exclude-standard -z >"$SOURCE_LIST"
        rsync -a --from0 --files-from="$SOURCE_LIST" \
            "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
        rm -f -- "$SOURCE_LIST"
        trap - EXIT
        rsync -a "$DPAGGZO_REPO/.git/" "$SOURCE_SNAPSHOT/.git/"
        "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
            --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
            --opt-model "$DPAGGZO_OPT_MODEL_ROOT" \
            --squad "$DPAGGZO_SQUAD_DATASET" \
            --python-environment "$DPAGGZO_ENV" \
            --replay-root "$REPLAY_ROOT" --run-id "$RUN_ID"
        chmod -R go-rwx,u-w "$SOURCE_SNAPSHOT"
    else
        SOURCE_SNAPSHOT=$DPAGGZO_REPO
    fi
fi

SBATCH_ARGS=(
    --parsable --job-name dpzo-signed-ceta-evidence --partition swarm_a100
    --nodes 1 --ntasks 4 --gres gpu:a100swarm:4 --cpus-per-task 20
    --mem 800000M --time 5-00:00:00 --signal B:USR1@21600
    --no-requeue --exclusive
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
)
[[ -z "${DPAGGZO_ACCOUNT:-}" ]] || SBATCH_ARGS+=(--account "$DPAGGZO_ACCOUNT")
if ((TEST_ONLY)); then SBATCH_ARGS+=(--test-only); fi

printf 'profile=OPT-1.3B/SQuAD K=1 Signed-C/eta staged evidence\n'
printf 'allocation=one job, one exclusive swarm_a100 node, 4xA100, 80 CPU, 800000M, 5 days\n'
printf 'stages=offline replay -> 2x2 frozen oracle gold -> gated fixed/C-only/eta-component/joint -> online blocked\n'
printf 'resume=%s output=%s source=%s\n' \
    "$DPAGGZO_RESUME" "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID,DPAGGZO_RESUME=$DPAGGZO_RESUME"
SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! SUBMISSION=$("$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
    "$SOURCE_SNAPSHOT/hpc/andyhpc/$SBATCH_NAME"); then
    if ((TEST_ONLY == 0)); then
        printf 'sbatch failed at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
            >"$OUTPUT_ROOT/submission_failed.txt"
        chmod 600 "$OUTPUT_ROOT/submission_failed.txt"
    fi
    exit 1
fi
printf '%s\n' "$SUBMISSION"
if ((TEST_ONLY == 0)); then
    ARGS=(--repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --record-submission "$SUBMISSION")
    [[ "$DPAGGZO_RESUME" == 0 ]] || ARGS+=(--resume-attempt)
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" "${ARGS[@]}"
fi
