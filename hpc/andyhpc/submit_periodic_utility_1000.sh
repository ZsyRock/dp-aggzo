#!/usr/bin/env bash
set -euo pipefail
umask 077
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
TEST_ONLY=0
while (($#)); do case "$1" in --test-only) TEST_ONLY=1; shift ;; -h|--help) echo "Usage: $0 [--test-only]"; exit 0 ;; *) echo "unknown option: $1" >&2; exit 2 ;; esac; done
MANIFEST=periodic-utility-1000-manifest.py; SBATCH=periodic-utility-1000-a100.sbatch
PROFILE_ROOT=${DPAGGZO_PERIODIC_UTILITY_1000_ROOT:-$DPAGGZO_RUN_ROOT/experiments/periodic-utility-1000}
preflight() { local repo=$1; (cd "$repo"; bash -n hpc/andyhpc/run_periodic_utility_1000_lane.sh hpc/andyhpc/submit_periodic_utility_1000.sh hpc/andyhpc/periodic-utility-1000-a100.sbatch; "$PYTHON_BIN" -m py_compile hpc/andyhpc/periodic-utility-1000-manifest.py scripts/analyze_periodic_utility_1000.py opt/src/dp_trainer_aggzo.py opt/run_dpaggzo.py dp_aggzo/mechanism.py; "$PYTHON_BIN" -m pytest -q -p no:cacheprovider tests/test_mechanism.py tests/test_factorized_oracle_trainer_integration.py tests/test_periodic_utility_1000_hpc.py); }
"$PYTHON_BIN" "$SCRIPT_DIR/verify_paper_assets.py"
if ((TEST_ONLY)); then
    SOURCE_SNAPSHOT=$DPAGGZO_REPO; OUTPUT_ROOT=$PROFILE_ROOT/test-only-not-created; RUN_ID=test-only; preflight "$SOURCE_SNAPSHOT"
else
    [[ -z "$(git -C "$DPAGGZO_REPO" status --porcelain)" ]] || { echo "refusing dirty worktree" >&2; exit 2; }
    preflight "$DPAGGZO_REPO"; SHORT=$(git -C "$DPAGGZO_REPO" rev-parse --short=8 HEAD)
    RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%S)-$SHORT-1xa100}; OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}; SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot
    install -d -m 700 "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"; mkdir -m 700 "$OUTPUT_ROOT"; install -d -m 700 "$SOURCE_SNAPSHOT"
    LIST=$OUTPUT_ROOT/.source-files-${BASHPID}.nul; trap 'rm -f -- "$LIST"' EXIT
    git -C "$DPAGGZO_REPO" ls-files -z >"$LIST"; rsync -a --from0 --files-from="$LIST" "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"; rsync -a "$DPAGGZO_REPO/.git/" "$SOURCE_SNAPSHOT/.git/"; rm -f -- "$LIST"; trap - EXIT
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST" --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --run-id "$RUN_ID" --opt-model "$DPAGGZO_OPT_MODEL_ROOT" --squad "$DPAGGZO_SQUAD_DATASET" --python-environment "$DPAGGZO_ENV"
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/$MANIFEST" --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT" --verify-existing; chmod -R go-rwx,u-w "$SOURCE_SNAPSHOT"
fi
ARGS=(--parsable --job-name dpzo-utility-1000 --partition a100 --nodes 1 --ntasks 1 --gres gpu:a100:1 --cpus-per-task 4 --mem 32768M --time 20:00:00 --signal B:USR1@3600 --no-requeue --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out" --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err" --account "${DPAGGZO_ACCOUNT:-ecs}" --qos "${DPAGGZO_QOS:-ecsgpu}")
if ((TEST_ONLY)); then ARGS+=(--test-only); fi
printf 'profile=1000-step utility; fixed T=1/8/16 and release-only Signed T=8/16; 3 seeds\n'
printf 'allocation=one non-array job; 1xA100; 4 CPU; 32 GiB; 20h; 15 sequential lanes\n'
printf 'output=%s source=%s\n' "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"
EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT,DPAGGZO_RUN_ID=$RUN_ID"
SUBMISSION=$(${DPAGGZO_SBATCH_BIN:-sbatch} "${ARGS[@]}" --export "$EXPORTS" "$SOURCE_SNAPSHOT/hpc/andyhpc/$SBATCH"); printf '%s\n' "$SUBMISSION"
if ((TEST_ONLY==0)); then "$PYTHON_BIN" - "$OUTPUT_ROOT/submission.json" "$SUBMISSION" <<'PY'
import json,os,sys,tempfile
from datetime import datetime,timezone
path,job=sys.argv[1:]; payload={"schema_version":1,"job_id":job.split(";")[0],"submitted_utc":datetime.now(timezone.utc).isoformat(),"single_allocation":True,"job_array":False,"gpus":1,"gpu_type":"A100","time_limit":"20:00:00","lane_count":15,"lane_concurrency":1}
fd,tmp=tempfile.mkstemp(prefix=".submission-",dir=os.path.dirname(path),text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f: os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,path)
PY
fi
