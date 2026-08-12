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
        --resume) RESUME_ROOT=${2:?--resume requires OUTPUT_ROOT}; shift 2 ;;
        -h|--help) echo "Usage: $0 [--test-only | --resume OUTPUT_ROOT]"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
if ((TEST_ONLY)) && [[ -n "$RESUME_ROOT" ]]; then echo "test-only and resume conflict" >&2; exit 2; fi

PARTITION=a100
TIME_LIMIT=2-12:00:00
CPUS=4
MEMORY_MIB=32768
ACCOUNT=${DPAGGZO_ACCOUNT:-ecs}
QOS=${DPAGGZO_QOS:-ecsgpu}
MANIFEST=periodic-signed-oracle-manifest.py
SBATCH=periodic-signed-oracle-a100.sbatch
PROFILE_ROOT=${DPAGGZO_PERIODIC_SIGNED_ROOT:-$DPAGGZO_RUN_ROOT/experiments/periodic-signed-oracle}

preflight() {
    local repo=$1
    (
        cd "$repo"
        bash -n hpc/andyhpc/run_periodic_signed_oracle_lane.sh \
            hpc/andyhpc/submit_periodic_signed_oracle.sh \
            hpc/andyhpc/periodic-signed-oracle-a100.sbatch
        "$PYTHON_BIN" -m py_compile \
            hpc/andyhpc/periodic-signed-oracle-manifest.py \
            scripts/analyze_periodic_signed_oracle.py \
            dp_aggzo/periodic_direction.py
        PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -m pytest -q -p no:cacheprovider \
            tests/test_periodic_direction.py \
            tests/test_periodic_hpc_runner.py \
            tests/test_factorized_oracle_controller.py \
            tests/test_factorized_oracle_trainer_integration.py
    )
}

"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"
if [[ -n "$RESUME_ROOT" ]]; then
    OUTPUT_ROOT=$(realpath -e -- "$RESUME_ROOT")
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    [[ -d "$SOURCE_SNAPSHOT" && ! -f "$OUTPUT_ROOT/completion_status.json" ]] || {
        echo "resume root is missing/ineligible" >&2; exit 2;
    }
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --verify-existing
    preflight "$SOURCE_SNAPSHOT"
    RUN_ID=$("$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --get run_id)
elif ((TEST_ONLY)); then
    SOURCE_SNAPSHOT=$DPAGGZO_REPO
    OUTPUT_ROOT=$PROFILE_ROOT/test-only-not-created
    RUN_ID=test-only
    preflight "$SOURCE_SNAPSHOT"
else
    [[ -z "$(git -C "$DPAGGZO_REPO" status --porcelain)" ]] || {
        echo "refusing submission from dirty worktree" >&2; exit 2;
    }
    preflight "$DPAGGZO_REPO"
    SHORT=$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)
    RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$SHORT-1xa100}
    [[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "unsafe run id" >&2; exit 2; }
    OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
    SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    install -d -m 700 "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"
    mkdir -m 700 "$OUTPUT_ROOT"
    install -d -m 700 "$SOURCE_SNAPSHOT"
    LIST=$OUTPUT_ROOT/.source-files-${BASHPID}.nul
    trap 'rm -f -- "$LIST"' EXIT
    git -C "$DPAGGZO_REPO" ls-files -z >"$LIST"
    rsync -a --from0 --files-from="$LIST" "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
    rsync -a "$DPAGGZO_REPO/.git/" "$SOURCE_SNAPSHOT/.git/"
    rm -f -- "$LIST"; trap - EXIT
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --run-id "$RUN_ID" \
        --opt-model "$DPAGGZO_OPT_MODEL_ROOT" --squad "$DPAGGZO_SQUAD_DATASET" \
        --python-environment "$DPAGGZO_ENV"
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --verify-existing
    chmod -R go-rwx,u-w "$SOURCE_SNAPSHOT"
fi

ARGS=(--parsable --job-name dpzo-periodic-signed --partition "$PARTITION"
    --nodes 1 --ntasks 1 --gres gpu:a100:1 --cpus-per-task "$CPUS"
    --mem "${MEMORY_MIB}M" --time "$TIME_LIMIT" --signal B:USR1@3600 --no-requeue
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err" --account "$ACCOUNT" --qos "$QOS")
if ((TEST_ONLY)); then ARGS+=(--test-only); fi
printf 'profile=periodic Signed SlaClip oracle, T={1,2,4,8,16}, 3 CRN seeds, fixed/joint\n'
printf 'allocation=one non-array job; 1xA100; 4 CPU; 32 GiB; %s; 30 sequential lanes\n' "$TIME_LIMIT"
printf 'output=%s source=%s\n' "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"
EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID"
SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
SUBMISSION=$("$SBATCH_BIN" "${ARGS[@]}" --export "$EXPORTS" "$SOURCE_SNAPSHOT/hpc/andyhpc/$SBATCH")
printf '%s\n' "$SUBMISSION"
if ((TEST_ONLY == 0)); then
    "$PYTHON_BIN" - "$OUTPUT_ROOT/submission.json" "$SUBMISSION" "$TIME_LIMIT" <<'PY'
import json,os,sys,tempfile
from datetime import datetime,timezone
path,job,time_limit=sys.argv[1:]
payload={"schema_version":1,"job_id":job.split(";")[0],"submitted_utc":datetime.now(timezone.utc).isoformat(),
         "single_allocation":True,"job_array":False,"gpus":1,"gpu_type":"A100","time_limit":time_limit,
         "lane_count":30,"lane_concurrency":1}
fd,tmp=tempfile.mkstemp(prefix=".submission-",dir=os.path.dirname(path),text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f:
    os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,path)
PY
fi
