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
            RESUME_ROOT=$2; shift 2 ;;
        -h|--help)
            echo "Usage: hpc/andyhpc/submit_factorized_local_action.sh [--test-only] [--resume OUTPUT_ROOT]"
            exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
if ((TEST_ONLY)) && [[ -n "$RESUME_ROOT" ]]; then
    echo "--test-only and --resume are mutually exclusive" >&2
    exit 2
fi

PARTITION=a100
GRES_TYPE=a100
GPU_TYPE=A100
GPU_COUNT=1
CPUS=4
MEMORY_MIB=32768
TIME_LIMIT=16:00:00
SIGNAL_SECONDS=3600
ACCOUNT=${DPAGGZO_ACCOUNT:-ecs}
QOS=${DPAGGZO_QOS:-ecsgpu}
MANIFEST_NAME=factorized-local-action-manifest.py
SBATCH_NAME=factorized-local-action-a100.sbatch
PROFILE_ROOT=${DPAGGZO_FACTOR_AUDIT_ROOT:-$DPAGGZO_RUN_ROOT/experiments/factorized-local-action}
PRIOR_ROOT=${FACTOR_AUDIT_PRIOR_ROOT:-/scratch/ans1v23/runs/dp-aggzo/experiments/signed-ceta-evidence/20260807T110138-71e1c45c-1xa100}

run_profile_preflight() {
    local repository=$1
    (
        cd "$repository"
        PYTHONPATH="$repository${PYTHONPATH:+:$PYTHONPATH}" \
            "$PYTHON_BIN" -m pytest -q -p no:cacheprovider \
            tests/test_factorized_local_action_hpc.py \
            tests/test_signed_oracle_config_static.py \
            tests/test_signed_oracle_trainer_integration.py
    )
}

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"

if [[ -n "$RESUME_ROOT" ]]; then
    OUTPUT_ROOT=$(realpath -e -- "$RESUME_ROOT")
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    [[ -d "$SOURCE_SNAPSHOT" ]] || { echo "missing source snapshot" >&2; exit 2; }
    [[ ! -f "$OUTPUT_ROOT/completion_status.json" ]] || {
        echo "run is already complete" >&2; exit 2
    }
    RESUME_ENV=$OUTPUT_ROOT/.resume-env-${BASHPID}
    trap 'rm -f -- "$RESUME_ENV"' EXIT
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --write-resume-env "$RESUME_ENV" --verify-existing
    # shellcheck disable=SC1090
    source "$RESUME_ENV"
    rm -f -- "$RESUME_ENV"
    trap - EXIT
    run_profile_preflight "$SOURCE_SNAPSHOT"
    DPAGGZO_RESUME=1
    RUN_ID=$DPAGGZO_RUN_ID
elif ((TEST_ONLY)); then
    SOURCE_SNAPSHOT=$DPAGGZO_REPO
    OUTPUT_ROOT=$PROFILE_ROOT/test-only-not-created
    RUN_ID=test-only
    DPAGGZO_RESUME=0
    run_profile_preflight "$SOURCE_SNAPSHOT"
else
    [[ -d "$PRIOR_ROOT" ]] || { echo "missing fixed prior evidence: $PRIOR_ROOT" >&2; exit 2; }
    [[ -z "$(git -C "$DPAGGZO_REPO" status --porcelain)" ]] || {
        echo "refusing submission from a dirty worktree" >&2; exit 2
    }
    run_profile_preflight "$DPAGGZO_REPO"
    SHORT_COMMIT=$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)
    RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$SHORT_COMMIT-1xa100}
    [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "unsafe RUN_ID" >&2; exit 2; }
    OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    install -d -m 700 "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"
    mkdir -m 700 "$OUTPUT_ROOT"
    install -d -m 700 "$SOURCE_SNAPSHOT"
    SOURCE_LIST=$OUTPUT_ROOT/.source-files-${BASHPID}.nul
    trap 'rm -f -- "$SOURCE_LIST"' EXIT
    git -C "$DPAGGZO_REPO" ls-files -z >"$SOURCE_LIST"
    rsync -a --from0 --files-from="$SOURCE_LIST" \
        "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
    rm -f -- "$SOURCE_LIST"
    trap - EXIT
    rsync -a "$DPAGGZO_REPO/.git/" "$SOURCE_SNAPSHOT/.git/"
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" \
        --run-id "$RUN_ID" --opt-model "$DPAGGZO_OPT_MODEL_ROOT" \
        --squad "$DPAGGZO_SQUAD_DATASET" \
        --python-environment "$DPAGGZO_ENV" --prior-root "$PRIOR_ROOT"
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST_NAME" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --verify-existing
    chmod -R go-rwx,u-w "$SOURCE_SNAPSHOT"
    DPAGGZO_RESUME=0
fi

SBATCH_ARGS=(
    --parsable --job-name dpzo-factor-local --partition "$PARTITION"
    --nodes 1 --ntasks 1 --gres "gpu:${GRES_TYPE}:${GPU_COUNT}"
    --cpus-per-task "$CPUS" --mem "${MEMORY_MIB}M" --time "$TIME_LIMIT"
    --signal "B:USR1@${SIGNAL_SECONDS}" --no-requeue
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
    --account "$ACCOUNT" --qos "$QOS"
)
if ((TEST_ONLY)); then SBATCH_ARGS+=(--test-only); fi

printf 'profile=OPT-1.3B/SQuAD m=1 fresh factorized local-action audit\n'
printf 'allocation=one non-array job, 1x%s, %s CPU, %s MiB, %s\n' \
    "$GPU_TYPE" "$CPUS" "$MEMORY_MIB" "$TIME_LIMIT"
printf 'schedule=preflight -> nine sequential fresh frozen lanes -> compact analysis -> split scientific gates\n'
printf 'nested_submissions=forbidden; every lane is an srun inside this allocation\n'
printf 'resume=%s output=%s source=%s\n' \
    "$DPAGGZO_RESUME" "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID,DPAGGZO_RESUME=$DPAGGZO_RESUME,FACTOR_AUDIT_PRIOR_ROOT=$PRIOR_ROOT"
SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
SUBMISSION=$(
    "$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
        "$SOURCE_SNAPSHOT/hpc/andyhpc/$SBATCH_NAME"
)
printf '%s\n' "$SUBMISSION"
if ((TEST_ONLY == 0)); then
    "$PYTHON_BIN" - "$OUTPUT_ROOT/submission.json" "$SUBMISSION" \
        "$PARTITION" "$TIME_LIMIT" "$QOS" <<'PY'
import json,os,sys,tempfile
from datetime import datetime,timezone
path,job,partition,time_limit,qos=sys.argv[1:]
payload={"schema_version":1,"job_id":job.split(";")[0],
         "submitted_utc":datetime.now(timezone.utc).isoformat(),
         "single_allocation":True,"gpus":1,"gpu_type":"A100",
         "partition":partition,"time_limit":time_limit,"qos":qos or None}
fd,tmp=tempfile.mkstemp(prefix=".submission-",dir=os.path.dirname(path),text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f:
    os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,path)
PY
fi
