#!/usr/bin/env bash
#SBATCH --job-name=dpzo-periodic-signed
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32768M
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077
: "${DPAGGZO_REPO:?immutable source snapshot required}"
: "${DPAGGZO_ENV:?pinned environment required}"
: "${OUTPUT_ROOT:?output root required}"
: "${DPAGGZO_RUN_ID:?run id required}"

SITE=$DPAGGZO_REPO/hpc/andyhpc
MANIFEST=$SITE/periodic-signed-oracle-manifest.py
RUNNER=$SITE/run_periodic_signed_oracle_lane.sh
ANALYZER=$DPAGGZO_REPO/scripts/analyze_periodic_signed_oracle.py
module purge
# shellcheck source=env.sh
source "$SITE/env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --verify-existing
"$PYTHON_BIN" "$SITE/verify_paper_assets.py"
get_manifest() { "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --get "$1"; }
export DPAGGZO_SOURCE_COMMIT DPAGGZO_SOURCE_HASH
DPAGGZO_SOURCE_COMMIT=$(get_manifest repository.commit)
DPAGGZO_SOURCE_HASH=$(get_manifest repository.source_tree.tree_sha256)
[[ "$(get_manifest execution.gpus)" == 1 ]] || { echo "manifest requires one GPU" >&2; exit 2; }
[[ "${SLURM_JOB_PARTITION:?}" == a100 ]] || { echo "wrong partition" >&2; exit 2; }
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
((${#GPU_NAMES[@]} == 1)) && [[ "${GPU_NAMES[0]^^}" == *A100* ]] || {
    echo "expected exactly one A100, found: ${GPU_NAMES[*]}" >&2; exit 2;
}

install -d -m 700 "$OUTPUT_ROOT/attempts"
ATTEMPT=$OUTPUT_ROOT/attempts/${SLURM_JOB_ID:?}
if ! mkdir -m 700 "$ATTEMPT"; then echo "attempt already exists: $ATTEMPT" >&2; exit 2; fi
export TMPDIR=$ATTEMPT/tmp
install -d -m 700 "$TMPDIR" "$ATTEMPT/lanes"
nvidia-smi >"$ATTEMPT/nvidia-smi.txt"
export DPAGGZO_SHARED_STOP_MARKER=$ATTEMPT/STOP_REQUESTED
publish_stop() {
    if mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null; then
        printf 'utc=%s job=%s reason=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SLURM_JOB_ID" "$1" >"$DPAGGZO_SHARED_STOP_MARKER/request.txt"
    fi
}
trap 'publish_stop USR1' USR1
trap 'publish_stop TERM' TERM
trap 'publish_stop INT' INT

PREFLIGHT=$OUTPUT_ROOT/preflight
if [[ ! -f "$PREFLIGHT/PASSED" ]]; then
    install -d -m 700 "$PREFLIGHT"
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" -m pytest -q -p no:cacheprovider \
            tests/test_periodic_direction.py \
            tests/test_periodic_hpc_runner.py \
            tests/test_factorized_oracle_controller.py \
            tests/test_factorized_oracle_trainer_integration.py \
            tests/test_mechanism.py tests/test_signed_slaclip.py \
            >"$PREFLIGHT/pytest.log" 2>&1
    )
    date -u +%Y-%m-%dT%H:%M:%SZ >"$PREFLIGHT/PASSED"
fi

PLAN=$ATTEMPT/lanes.tsv
"$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --emit-lanes >"$PLAN"
[[ $(wc -l <"$PLAN") -eq 30 ]] || { echo "manifest must emit 30 lanes" >&2; exit 2; }

while IFS=$'\t' read -r relative mode period c0 eta0 steps train direction sampler noise oracle; do
    [[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || exit 75
    label=${relative//\//__}
    set +e
    srun --exact --exclusive --kill-on-bad-exit=1 \
        --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-task=1 \
        --gpu-bind=single:1 --mem=32768M --unbuffered \
        --input=/dev/null \
        --output="$ATTEMPT/lanes/${label}.stdout.log" \
        --error="$ATTEMPT/lanes/${label}.stderr.log" \
        bash "$RUNNER" "$OUTPUT_ROOT/$relative" "$mode" "$period" "$c0" "$eta0" "$steps" \
        "$train" "$direction" "$sampler" "$noise" "$oracle"
    rc=$?
    set -e
    [[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || exit 75
    ((rc == 0)) || { echo "lane failed ($rc): $relative" >&2; exit "$rc"; }
done <"$PLAN"

"$PYTHON_BIN" "$ANALYZER" --manifest "$OUTPUT_ROOT/submission_manifest.json" \
    --output-root "$OUTPUT_ROOT" --output "$OUTPUT_ROOT/analysis/aggregate.json"
"$PYTHON_BIN" - "$OUTPUT_ROOT/completion_status.json" "$OUTPUT_ROOT/analysis/aggregate.json" <<'PY'
import json,os,sys,tempfile
from datetime import datetime,timezone
path,analysis=sys.argv[1:]
payload={"schema_version":1,"status":"complete","completed_utc":datetime.now(timezone.utc).isoformat(),
         "analysis":json.load(open(analysis,encoding="utf-8"))}
fd,tmp=tempfile.mkstemp(prefix=".complete-",dir=os.path.dirname(path),text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f:
    os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,path)
PY
trap - USR1 TERM INT
chmod -R go-rwx "$OUTPUT_ROOT"
printf 'Periodic Signed-SlaClip oracle study completed: %s\n' "$OUTPUT_ROOT"
