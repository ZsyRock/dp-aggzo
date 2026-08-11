#!/usr/bin/env bash
#SBATCH --job-name=dpzo-factor-online
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32768M
#SBATCH --time=16:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?immutable source snapshot is required}"
: "${DPAGGZO_ENV:?pinned environment is required}"
: "${OUTPUT_ROOT:?output root is required}"
: "${DPAGGZO_RUN_ID:?run id is required}"
: "${DPAGGZO_RESUME:?resume flag is required}"

SITE=$DPAGGZO_REPO/hpc/andyhpc
MANIFEST=$SITE/factorized-oracle-online-manifest.py
RUNNER=$SITE/run_factorized_oracle_online_lane.sh
ANALYZER=$DPAGGZO_REPO/scripts/analyze_factorized_oracle_online.py
module purge
# shellcheck source=env.sh
source "$SITE/env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export DPAGGZO_SUBMISSION_MANIFEST=$OUTPUT_ROOT/submission_manifest.json

"$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" --verify-existing
"$PYTHON_BIN" "$SITE/verify_paper_assets.py"

manifest_get() {
    "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --get "$1"
}

export DPAGGZO_SOURCE_COMMIT DPAGGZO_SOURCE_HASH
DPAGGZO_SOURCE_COMMIT=$(manifest_get repository.commit)
DPAGGZO_SOURCE_HASH=$(manifest_get repository.source_tree.tree_sha256)

[[ "$(manifest_get execution.gpus)" == 1 ]] || {
    echo "profile requires exactly one GPU" >&2; exit 2
}
[[ "${SLURM_JOB_PARTITION:?}" == "$(manifest_get execution.partition)" ]] || {
    echo "allocated partition does not match manifest" >&2; exit 2
}
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
((${#GPU_NAMES[@]} == 1)) || { echo "expected one allocated GPU" >&2; exit 2; }
[[ "${GPU_NAMES[0]^^}" == *A100* ]] || {
    echo "expected A100; found ${GPU_NAMES[0]}" >&2; exit 2
}

ATTEMPTS_ROOT=$OUTPUT_ROOT/attempts
install -d -m 700 "$ATTEMPTS_ROOT"
ATTEMPT=$ATTEMPTS_ROOT/${SLURM_JOB_ID:?}
if ! mkdir -m 700 -- "$ATTEMPT"; then
    echo "refusing to reuse job attempt: $ATTEMPT" >&2
    exit 2
fi
export TMPDIR=$ATTEMPT/tmp
install -d -m 700 "$TMPDIR"
nvidia-smi >"$ATTEMPT/nvidia-smi.txt"
export DPAGGZO_SHARED_STOP_MARKER=$ATTEMPT/STOP_REQUESTED

publish_stop() {
    local reason=${1:-unknown}
    if mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null; then
        printf 'utc=%s reason=%s job=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$reason" "$SLURM_JOB_ID" \
            >"$DPAGGZO_SHARED_STOP_MARKER/request.txt"
        chmod 600 "$DPAGGZO_SHARED_STOP_MARKER/request.txt"
    fi
}
trap 'publish_stop USR1' USR1
trap 'publish_stop TERM' TERM
trap 'publish_stop INT' INT

stop_if_requested() {
    [[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || exit 75
}

write_stage() {
    local directory=$1 status=$2 detail=$3
    install -d -m 700 "$directory"
    "$PYTHON_BIN" - "$directory/STAGE_STATUS.json" "$status" "$detail" <<'PY'
import json,os,sys,tempfile
from datetime import datetime,timezone
path,status,detail=sys.argv[1:]
payload={"schema_version":1,"status":status,"detail":detail,
         "job_id":os.environ["SLURM_JOB_ID"],
         "recorded_utc":datetime.now(timezone.utc).isoformat()}
fd,tmp=tempfile.mkstemp(prefix=".stage-",dir=os.path.dirname(path),text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f:
    os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,path)
PY
}

run_lane() {
    local relative=$1 mode=$2 c0=$3 eta0=$4 steps=$5
    local train_seed=$6 direction_seed=$7 sampler_seed=$8 noise_seed=$9 oracle_seed=${10}
    local run_root=$OUTPUT_ROOT/$relative
    local lane_resume=0
    if [[ -f "$run_root/LANE_COMPLETE" || -d "$run_root/model_output" ]]; then
        # The runner validates a completed marker and exits before model load;
        # never let the batch layer silently trust a stale/corrupt marker.
        lane_resume=1
    fi
    install -d -m 700 "$run_root" "$ATTEMPT/lanes"
    local label=${relative//\//__}
    srun --exact --exclusive --kill-on-bad-exit=1 \
        --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-task=1 \
        --gpu-bind=single:1 --mem=32768M --unbuffered \
        --output="$ATTEMPT/lanes/${label}.stdout.log" \
        --error="$ATTEMPT/lanes/${label}.stderr.log" \
        env DPAGGZO_LANE_RESUME="$lane_resume" \
        DPAGGZO_ONLINE_PAIR_ID="${relative%/*}" \
        bash "$RUNNER" "$run_root" "$mode" "$c0" "$eta0" "$steps" \
        "$train_seed" "$direction_seed" "$sampler_seed" "$noise_seed" \
        "$oracle_seed"
}

wait_for_lane() {
    local pid=$1 lane_rc
    while true; do
        wait "$pid"
        lane_rc=$?
        # B:USR1 interrupts wait while the background srun may still own the
        # step.  Continue reaping; the shared marker prevents another lane.
        if kill -0 "$pid" 2>/dev/null; then continue; fi
        return "$lane_rc"
    done
}

run_and_wait_lane() {
    local relative=$1
    run_lane "$@" &
    local lane_pid=$!
    set +e
    wait_for_lane "$lane_pid"
    local rc=$?
    set -e
    if [[ -d "$DPAGGZO_SHARED_STOP_MARKER" ]]; then exit 75; fi
    ((rc == 0)) || { echo "lane failed ($rc): $relative" >&2; exit "$rc"; }
}

PREFLIGHT=$OUTPUT_ROOT/stages/00-preflight
if [[ ! -f "$PREFLIGHT/STAGE_STATUS.json" ]]; then
    install -d -m 700 "$PREFLIGHT"
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" -m pytest -q -p no:cacheprovider \
            tests/test_factorized_oracle_online_hpc.py \
            tests/test_analyze_factorized_oracle_online.py \
            tests/test_factorized_oracle_controller.py \
            tests/test_factorized_oracle_trainer_integration.py \
            tests/test_factorized_local_action.py \
            tests/test_signed_slaclip.py tests/test_mechanism.py \
            >"$PREFLIGHT/pytest.log" 2>&1
    )
    write_stage "$PREFLIGHT" passed "factorized online profile tests passed"
fi
stop_if_requested

DISCOVERY=$OUTPUT_ROOT/stages/01-discovery
if [[ ! -f "$DISCOVERY/STAGE_STATUS.json" ]]; then
    DISCOVERY_PLAN=$ATTEMPT/discovery-lanes.tsv
    "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --emit-lanes discovery >"$DISCOVERY_PLAN"
    [[ $(wc -l <"$DISCOVERY_PLAN") -eq 24 ]] || {
        echo "discovery plan must contain exactly 24 lanes" >&2; exit 2
    }
    while IFS=$'\t' read -r relative mode c0 eta0 steps train_seed \
            direction_seed sampler_seed noise_seed oracle_seed; do
        stop_if_requested
        run_and_wait_lane "$relative" "$mode" "$c0" "$eta0" "$steps" \
            "$train_seed" "$direction_seed" "$sampler_seed" "$noise_seed" \
            "$oracle_seed"
    done <"$DISCOVERY_PLAN"
    write_stage "$DISCOVERY" passed \
        "24 sequential lanes completed: 4 anchors x 2 CRN seeds x fixed/C-only/joint"
fi
stop_if_requested

DISCOVERY_ANALYSIS=$OUTPUT_ROOT/stages/02-discovery-analysis
if [[ ! -f "$DISCOVERY_ANALYSIS/analysis_summary.json" ]]; then
    [[ ! -e "$DISCOVERY_ANALYSIS" ]] || {
        echo "refusing to overwrite incomplete discovery analysis" >&2; exit 2
    }
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" "$ANALYZER" --manifest "$OUTPUT_ROOT/submission_manifest.json" \
            --output-root "$OUTPUT_ROOT" --phase discovery \
            --output-dir "$DISCOVERY_ANALYSIS"
    )
fi

GATE=$DISCOVERY_ANALYSIS/GATE.json
AUTHORIZED=$("$PYTHON_BIN" - "$GATE" <<'PY'
import json,sys
print("1" if json.load(open(sys.argv[1],encoding="utf-8"))["authorized_confirmation"] else "0")
PY
)
GATE_STAGE=$OUTPUT_ROOT/stages/03-conditional-gate
if [[ ! -f "$GATE_STAGE/STAGE_STATUS.json" ]]; then
    if [[ "$AUTHORIZED" == 1 ]]; then
        write_stage "$GATE_STAGE" passed "discovery loss-AUC gate authorized held-out confirmation"
    else
        write_stage "$GATE_STAGE" failed_closed "discovery loss-AUC gate rejected confirmation"
    fi
fi

if [[ "$AUTHORIZED" != 1 ]]; then
    write_stage "$OUTPUT_ROOT/stages/04-confirmation" skipped \
        "fail-closed discovery gate; no confirmation GPU lanes launched"
    "$PYTHON_BIN" - "$OUTPUT_ROOT/completion_status.json" "$GATE" <<'PY'
import json,os,sys,tempfile
from datetime import datetime,timezone
path,gate_path=sys.argv[1:]
payload={"schema_version":1,"status":"complete_gate_failed",
         "completed_utc":datetime.now(timezone.utc).isoformat(),
         "discovery_gate":json.load(open(gate_path,encoding="utf-8")),
         "confirmation_run":False}
fd,tmp=tempfile.mkstemp(prefix=".complete-",dir=os.path.dirname(path),text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f:
    os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,path)
PY
    chmod -R go-rwx "$OUTPUT_ROOT"
    exit 0
fi

read -r SELECTED_MODE SELECTED_C SELECTED_ETA < <(
    "$PYTHON_BIN" - "$GATE" <<'PY'
import json,sys
g=json.load(open(sys.argv[1],encoding="utf-8"))
print(g["selected_adaptive_mode"],g["selected_initial_C"],g["selected_initial_eta"])
PY
)
case "$SELECTED_MODE" in c_only|joint) ;; *) echo "invalid selected mode" >&2; exit 2 ;; esac

CONFIRMATION=$OUTPUT_ROOT/stages/04-confirmation
if [[ ! -f "$CONFIRMATION/STAGE_STATUS.json" ]]; then
    CONFIRMATION_PLAN=$ATTEMPT/confirmation-pairs.tsv
    "$PYTHON_BIN" - "$OUTPUT_ROOT/submission_manifest.json" \
        >"$CONFIRMATION_PLAN" <<'PY'
import json,sys
m=json.load(open(sys.argv[1],encoding="utf-8"))
for pair in m["design"]["confirmation_pairs"]:
    s=pair["seeds"]
    print("\t".join(str(v) for v in (
        pair["relative_dir"],pair["steps"],s["train_seed"],
        s["direction_seed"],s["sampler_seed"],s["dp_noise_seed"],s["oracle_seed"])))
PY
    [[ $(wc -l <"$CONFIRMATION_PLAN") -eq 3 ]] || {
        echo "confirmation plan must contain exactly three CRN pairs" >&2; exit 2
    }
    CONFIRMATION_LANE_COUNT=0
    while IFS=$'\t' read -r relative steps train_seed direction_seed \
            sampler_seed noise_seed oracle_seed; do
        for mode in fixed "$SELECTED_MODE"; do
            stop_if_requested
            run_and_wait_lane "$relative/$mode" "$mode" "$SELECTED_C" "$SELECTED_ETA" \
                "$steps" "$train_seed" "$direction_seed" "$sampler_seed" \
                "$noise_seed" "$oracle_seed"
            ((CONFIRMATION_LANE_COUNT += 1))
        done
    done <"$CONFIRMATION_PLAN"
    ((CONFIRMATION_LANE_COUNT == 6)) || {
        echo "confirmation must execute exactly six lanes" >&2; exit 2
    }
    write_stage "$CONFIRMATION" passed \
        "six held-out sequential lanes completed: 3 CRN seeds x fixed/selected"
fi
stop_if_requested

CONFIRMATION_ANALYSIS=$OUTPUT_ROOT/stages/05-confirmation-analysis
if [[ ! -f "$CONFIRMATION_ANALYSIS/analysis_summary.json" ]]; then
    [[ ! -e "$CONFIRMATION_ANALYSIS" ]] || {
        echo "refusing to overwrite incomplete confirmation analysis" >&2; exit 2
    }
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" "$ANALYZER" --manifest "$OUTPUT_ROOT/submission_manifest.json" \
            --output-root "$OUTPUT_ROOT" --phase confirmation \
            --discovery-gate "$GATE" --output-dir "$CONFIRMATION_ANALYSIS"
    )
fi

"$PYTHON_BIN" - "$OUTPUT_ROOT/completion_status.json" \
    "$GATE" "$CONFIRMATION_ANALYSIS/GATE.json" <<'PY'
import json,os,sys,tempfile
from datetime import datetime,timezone
path,discovery,confirmation=sys.argv[1:]
payload={"schema_version":1,"status":"complete_with_confirmation",
         "completed_utc":datetime.now(timezone.utc).isoformat(),
         "discovery_gate":json.load(open(discovery,encoding="utf-8")),
         "confirmation_gate":json.load(open(confirmation,encoding="utf-8")),
         "confirmation_run":True}
fd,tmp=tempfile.mkstemp(prefix=".complete-",dir=os.path.dirname(path),text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f:
    os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,path)
PY
trap - USR1 TERM INT
chmod -R go-rwx "$OUTPUT_ROOT"
printf 'Factorized oracle online pilot completed: %s\n' "$OUTPUT_ROOT"
