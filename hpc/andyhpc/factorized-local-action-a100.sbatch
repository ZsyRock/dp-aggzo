#!/usr/bin/env bash
#SBATCH --job-name=dpzo-factor-local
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
MANIFEST=$SITE/factorized-local-action-manifest.py
GATE=$SITE/factorized-local-action-gate.py
RUNNER=$SITE/signed-ceta-evidence-run-lane.sh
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
    echo "factorized audit requires exactly one GPU" >&2
    exit 2
}
[[ "${SLURM_JOB_PARTITION:?}" == "$(manifest_get execution.partition)" ]] || {
    echo "allocated partition does not match immutable manifest" >&2
    exit 2
}
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
((${#GPU_NAMES[@]} == 1)) || { echo "expected one allocated GPU" >&2; exit 2; }
[[ "${GPU_NAMES[0]^^}" == *A100* ]] || {
    echo "expected A100; found ${GPU_NAMES[0]}" >&2
    exit 2
}

ATTEMPT=$OUTPUT_ROOT/attempts/${SLURM_JOB_ID:?}
install -d -m 700 "$ATTEMPT"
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

# The trainer runner already implements exact mechanism/accountant/RNG and
# sampler checkpoint restoration.  This profile turns off its redundant dense
# Signed simulations because the compact analyzer below reconstructs all four
# preregistered anchors from the saved raw scale tensor.
export SIGNED_CETA_EVIDENCE_ACCOUNTING_HORIZON=1000
export SIGNED_CETA_EVIDENCE_NUM_BINS=40
export SIGNED_CETA_EVIDENCE_CANDIDATE_MULTIPLIERS=0.8,1,1.25,3.2,4,5,12.8,16,20
export SIGNED_CETA_EVIDENCE_SURFACE_C_MULTIPLIERS=0.8,1,1.25,3.2,4,5,12.8,16,20
export SIGNED_CETA_EVIDENCE_SURFACE_ETA_MULTIPLIERS=0.5,1,2,4,8,16,32,64
export SIGNED_CETA_EVIDENCE_GOLD_LOSS_REPEATS=32
export SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_REPEATS=8
export SIGNED_CETA_EVIDENCE_GOLD_PROBE_BATCHES=2
export SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_BATCHES=2
export SIGNED_CETA_EVIDENCE_GOLD_RELEASE_REPEATS
SIGNED_CETA_EVIDENCE_GOLD_RELEASE_REPEATS=$(
    manifest_get design.trainer_signed_release_repeats
)
export SIGNED_CETA_EVIDENCE_CHECKPOINT_FRACTIONS=
export SIGNED_CETA_EVIDENCE_SAVE_STEPS=5
export SIGNED_CETA_EVIDENCE_EVAL_STEPS=5
export SIGNED_CETA_EVIDENCE_SAVE_TOTAL_LIMIT=2
export SIGNED_CETA_EVIDENCE_COMPUTE_QUADRATIC_FIT=false
export SIGNED_CETA_EVIDENCE_SIMULATE_NOISELESS_BINS=false
export SIGNED_CETA_EVIDENCE_SIMULATE_NOISY_RELEASE=false
export SIGNED_CETA_EVIDENCE_COMPUTE_IID_PROXY=false
export SIGNED_CETA_EVIDENCE_OBSERVATION_SENSITIVITY_MULTIPLIERS=1

validate_antithetic_repeat() {
    local name=$1 value=${!1}
    if [[ ! "$value" =~ ^[0-9]+$ ]] || \
            ((10#$value <= 0 || 10#$value % 2 != 0)); then
        echo "$name must be a positive even integer with antithetic noise; found $value" >&2
        exit 2
    fi
}
for REPEAT_NAME in \
    SIGNED_CETA_EVIDENCE_GOLD_LOSS_REPEATS \
    SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_REPEATS \
    SIGNED_CETA_EVIDENCE_GOLD_RELEASE_REPEATS; do
    validate_antithetic_repeat "$REPEAT_NAME"
done

PREFLIGHT=$OUTPUT_ROOT/stages/00-preflight
if [[ ! -f "$PREFLIGHT/STAGE_STATUS.json" ]]; then
    install -d -m 700 "$PREFLIGHT"
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" -m pytest -q -p no:cacheprovider \
            tests/test_factorized_local_action_hpc.py \
            tests/test_signed_oracle_config_static.py \
            tests/test_signed_oracle_trainer_integration.py \
            tests/test_factorized_local_action.py \
            tests/test_analyze_signed_ceta_expansion.py \
            tests/test_factorized_local_action_gate.py \
            tests/test_signed_slaclip.py tests/test_mechanism.py \
            >"$PREFLIGHT/pytest.log" 2>&1
        "$PYTHON_BIN" - "$FACTOR_AUDIT_PRIOR_ROOT/completion_status.json" \
            "$FACTOR_AUDIT_PRIOR_ROOT/stages/01-frozen-oracle-gold/GATE.json" \
            >"$PREFLIGHT/prior_evidence_check.json" <<'PY'
import json,sys
completion=json.load(open(sys.argv[1],encoding="utf-8"))
gate=json.load(open(sys.argv[2],encoding="utf-8"))
assert completion["pipeline_completed"] is True
assert gate["passed"] is False
print(json.dumps({"prior_pipeline_completed":True,"prior_gate_passed":False,
                  "role":"calibration_only_not_confirmatory"},sort_keys=True))
PY
    )
    write_stage "$PREFLIGHT" passed tests_and_prior_provenance_verified
fi
stop_if_requested

FRESH=$OUTPUT_ROOT/stages/01-fresh-frozen-states
install -d -m 700 "$FRESH/lanes"
LANE_COUNT=$(manifest_get lanes | "$PYTHON_BIN" -c 'import json,sys; print(len(json.load(sys.stdin)))')
((LANE_COUNT == 9)) || { echo "manifest must define nine fresh lanes" >&2; exit 2; }

lane_value() { manifest_get "lanes.$1.$2"; }
lane_resume_mode() {
    local root=$1 unexpected
    if [[ ! -e "$root" ]]; then printf '0\n'; return; fi
    if [[ -f "$root/LANE_COMPLETE" ]]; then printf 'complete\n'; return; fi
    if [[ -e "$root/final_metrics.json" || -e "$root/model_output" || \
          -e "$root/signed_oracle_output" ]]; then
        printf '1\n'
        return
    fi
    unexpected=$(find "$root" -mindepth 1 -maxdepth 1 \
        ! -name attempts ! -name attempt_history.jsonl -print -quit)
    if [[ -n "$unexpected" ]]; then
        echo "ambiguous unstarted lane artifact: $unexpected" >&2
        return 2
    fi
    printf '0\n'
}

run_lane() {
    local index=$1 root mode name
    root=$OUTPUT_ROOT/$(lane_value "$index" run_relative_dir)
    name=$(lane_value "$index" name)
    mode=$(lane_resume_mode "$root")
    [[ "$mode" != complete ]] || { echo "skipping completed $name"; return 0; }
    install -d -m 700 "$root"
    srun --exact --exclusive --kill-on-bad-exit=1 --nodes=1 --ntasks=1 \
        --cpus-per-task=4 --gpus-per-task=1 --gpu-bind=single:1 --mem=32768M \
        --unbuffered --output="$ATTEMPT/${name}.stdout.log" \
        --error="$ATTEMPT/${name}.stderr.log" \
        env DPAGGZO_TRAJECTORY_ID="$(lane_value "$index" run_relative_dir)" \
        DPAGGZO_RESUME="$mode" \
        bash "$RUNNER" "$root" gold fixed \
        "$(lane_value "$index" training_C)" \
        "$(lane_value "$index" training_eta)" \
        "$(lane_value "$index" steps)" \
        "$(lane_value "$index" state_steps | tr -d '[] ')" \
        "$(lane_value "$index" seeds.train_seed)" \
        "$(lane_value "$index" seeds.direction_seed)" \
        "$(lane_value "$index" seeds.sampler_seed)" \
        "$(lane_value "$index" seeds.dp_noise_seed)" \
        "$(lane_value "$index" seeds.oracle_seed)"
}

wait_for_lane() {
    local pid=$1 lane_rc
    while true; do
        wait "$pid"
        lane_rc=$?
        # A batch-shell signal interrupts wait while the background srun remains
        # alive.  Keep reaping it after the shared stop marker reaches the trainer.
        if kill -0 "$pid" 2>/dev/null; then
            continue
        fi
        return "$lane_rc"
    done
}

for ((INDEX=0; INDEX<LANE_COUNT; INDEX++)); do
    stop_if_requested
    run_lane "$INDEX" &
    LANE_PID=$!
    set +e
    wait_for_lane "$LANE_PID"
    LANE_RC=$?
    set -e
    stop_if_requested
    if ((LANE_RC != 0)); then
        echo "fresh lane $INDEX failed with exit code $LANE_RC" >&2
        exit "$LANE_RC"
    fi
done
write_stage "$FRESH" passed nine_fresh_seeded_frozen_states_completed
stop_if_requested

# Resolve the one preregistered state from each lane explicitly.  Never hand a
# broad run root to the analyzer: an accidental or forensic checkpoint must
# fail the contract instead of silently becoming an extra statistical unit.
SNAPSHOT_ARGS=()
ALL_SIGNED_REPORTS=()
for ((INDEX=0; INDEX<LANE_COUNT; INDEX++)); do
    LANE_ROOT=$OUTPUT_ROOT/$(lane_value "$INDEX" run_relative_dir)
    CHECKPOINT_ROOT=$LANE_ROOT/signed_oracle_output/oracle_checkpoints
    mapfile -t HIDDEN_TEMP_SNAPSHOTS < <(
        find "$CHECKPOINT_ROOT" -mindepth 1 -maxdepth 1 -type d \
            -name '.state-step-*.tmp-*' -print 2>/dev/null
    )
    if ((${#HIDDEN_TEMP_SNAPSHOTS[@]})); then
        echo "warning: lane $INDEX has ${#HIDDEN_TEMP_SNAPSHOTS[@]} unpublished " \
             "atomic snapshot temporary directories; ignoring them" >&2
    fi
    mapfile -t PUBLISHED_SNAPSHOTS < <(
        find "$CHECKPOINT_ROOT" -mindepth 1 -maxdepth 1 -type d \
            -name 'state-step-*-signed-*' ! -name '.*' -print
    )
    for SNAPSHOT_DIR in "${PUBLISHED_SNAPSHOTS[@]}"; do
        REPORT=$SNAPSHOT_DIR/analysis/signed_oracle_report.json
        [[ -f "$SNAPSHOT_DIR/COMPLETE" && -s "$REPORT" ]] || {
            echo "lane $INDEX has a non-atomic published Signed snapshot: " \
                 "$SNAPSHOT_DIR" >&2
            exit 2
        }
        mapfile -t STATE_REPORTS < <(
            find "$SNAPSHOT_DIR" -type f -name signed_oracle_report.json -print
        )
        if ((${#STATE_REPORTS[@]} != 1)) || \
            [[ "${STATE_REPORTS[0]:-}" != "$REPORT" ]]; then
            echo "lane $INDEX published snapshot must contain exactly its direct " \
                 "report: $SNAPSHOT_DIR (found ${#STATE_REPORTS[@]})" >&2
            exit 2
        fi
        ALL_SIGNED_REPORTS+=("$REPORT")
    done
    SNAPSHOT_STEP=$(lane_value "$INDEX" state_steps.0)
    mapfile -t MATCHING_SNAPSHOTS < <(
        find "$CHECKPOINT_ROOT" \
            -mindepth 1 -maxdepth 1 -type d \
            -name "state-step-$(printf '%06d' "$SNAPSHOT_STEP")-signed-*" \
            ! -name '.*' \
            -print
    )
    ((${#MATCHING_SNAPSHOTS[@]} == 1)) || {
        echo "lane $INDEX must contain one state-$SNAPSHOT_STEP snapshot; " \
             "found ${#MATCHING_SNAPSHOTS[@]}" >&2
        exit 2
    }
    SNAPSHOT_DIR=${MATCHING_SNAPSHOTS[0]}
    REPORT=$SNAPSHOT_DIR/analysis/signed_oracle_report.json
    [[ -f "$SNAPSHOT_DIR/COMPLETE" && -s "$REPORT" && \
       -s "$SNAPSHOT_DIR/analysis/raw_per_example_scales.pt" ]] || {
        echo "lane $INDEX has an incomplete selected Signed snapshot: $SNAPSHOT_DIR" >&2
        exit 2
    }
    SNAPSHOT_ARGS+=("$REPORT")
done
((${#SNAPSHOT_ARGS[@]} == 9 && ${#ALL_SIGNED_REPORTS[@]} == 9)) || {
    echo "factorized audit requires exactly nine selected and total Signed reports; " \
         "selected ${#SNAPSHOT_ARGS[@]}, found ${#ALL_SIGNED_REPORTS[@]} total" >&2
    exit 2
}

ANALYSIS=$OUTPUT_ROOT/stages/02-factorized-analysis
ANALYSIS_COMPLETE=$ANALYSIS/ANALYSIS_COMPLETE.json
analysis_complete_valid() {
    [[ -s "$ANALYSIS_COMPLETE" && -s "$ANALYSIS/results/aggregate.json" && \
       -s "$ANALYSIS/results/per_state.jsonl" ]] || return 1
    "$PYTHON_BIN" - "$ANALYSIS_COMPLETE" "$ANALYSIS/results/aggregate.json" \
        "$ANALYSIS/results/per_state.jsonl" <<'PY'
import hashlib,json,sys
marker,aggregate,rows_path=sys.argv[1:]
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""): h.update(chunk)
    return h.hexdigest()
record=json.load(open(marker,encoding="utf-8"))
payload=json.load(open(aggregate,encoding="utf-8"))
with open(rows_path,encoding="utf-8") as f: row_count=sum(bool(line.strip()) for line in f)
assert record["input_state_count"] == payload["input_state_count"] == 9
assert record["condition_row_count"] == row_count
assert record["aggregate_sha256"] == sha(aggregate)
assert record["per_state_sha256"] == sha(rows_path)
PY
}
if ! analysis_complete_valid; then
    if [[ -e "$ANALYSIS" ]]; then
        mv -- "$ANALYSIS" "$ATTEMPT/incomplete-factorized-analysis-$(date -u +%s)"
    fi
    install -d -m 700 "$ANALYSIS"
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" scripts/analyze_signed_ceta_expansion.py \
            "${SNAPSHOT_ARGS[@]}" --output-dir "$ANALYSIS/results" \
            --observation-window-multipliers 1 \
            --anchor-pairs \
                'default:10:2e-6,wide:40:8e-6,high_eta:40:6.4e-5,high_c:160:3.2e-5' \
            --noise-fractions 0,1 --action-factor 1.25 \
            --eta-action-factor 2 --release-repeats 256 \
            --seed 20260809 --loss-scope fixed_public_probe \
            --deadband 0.00025 --flat-tolerance 0 \
            >"$ANALYSIS/stdout.log" 2>"$ANALYSIS/stderr.log"
    )
    "$PYTHON_BIN" - "$ANALYSIS/results/aggregate.json" \
        "$ANALYSIS/results/per_state.jsonl" "$ANALYSIS_COMPLETE" <<'PY'
import hashlib,json,os,sys,tempfile
from datetime import datetime,timezone
aggregate,rows_path,output=sys.argv[1:]
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""): h.update(chunk)
    return h.hexdigest()
payload=json.load(open(aggregate,encoding="utf-8"))
with open(rows_path,encoding="utf-8") as f: row_count=sum(bool(line.strip()) for line in f)
assert payload["input_state_count"] == 9
record={"schema_version":1,"completed_utc":datetime.now(timezone.utc).isoformat(),
        "input_state_count":9,"condition_row_count":row_count,
        "aggregate_sha256":sha(aggregate),"per_state_sha256":sha(rows_path)}
fd,tmp=tempfile.mkstemp(prefix=".analysis-",dir=os.path.dirname(output),text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f:
    os.fchmod(f.fileno(),0o600); json.dump(record,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,output)
PY
    write_stage "$ANALYSIS" passed compact_factorized_analysis_completed
fi
analysis_complete_valid
stop_if_requested

GATE_DIR=$OUTPUT_ROOT/stages/03-scientific-gate
gate_valid() {
    [[ -s "$GATE_DIR/GATE.json" ]] || return 1
    "$PYTHON_BIN" - "$GATE_DIR/GATE.json" "$ANALYSIS/results/aggregate.json" <<'PY'
import hashlib,json,sys
gate_path,aggregate=sys.argv[1:]
h=hashlib.sha256()
with open(aggregate,"rb") as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b""): h.update(chunk)
gate=json.load(open(gate_path,encoding="utf-8"))
assert gate["input_aggregate_sha256"] == h.hexdigest()
PY
}
if ! gate_valid; then
    if [[ -e "$GATE_DIR" ]]; then
        mv -- "$GATE_DIR" "$ATTEMPT/stale-scientific-gate-$(date -u +%s)"
    fi
    install -d -m 700 "$GATE_DIR"
    "$PYTHON_BIN" "$GATE" --input "$ANALYSIS/results/aggregate.json" \
        --output "$GATE_DIR/GATE.json"
fi
gate_valid
write_stage "$GATE_DIR" completed c_eta_and_joint_gates_reported_separately

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$GATE_DIR/GATE.json" <<'PY'
import json,os,sys,tempfile
from datetime import datetime,timezone
root,gate_path=sys.argv[1:]
gate=json.load(open(gate_path,encoding="utf-8"))
payload={"schema_version":1,"pipeline_completed":True,
         "completed_utc":datetime.now(timezone.utc).isoformat(),
         "run_id":os.environ["DPAGGZO_RUN_ID"],"job_id":os.environ["SLURM_JOB_ID"],
         "c_only_go":gate["c_only_go"],"eta_identified":gate["eta_identified"],
         "joint_ceta_go":gate["joint_ceta_go"],
         "online_controller_launched":False,
         "next_stage":("paired joint C/eta causal pilot" if gate["joint_ceta_go"] else
                       "paired C-only causal pilot" if gate["c_only_go"] else
                       "method redesign")}
path=os.path.join(root,"completion_status.json")
fd,tmp=tempfile.mkstemp(prefix=".completion-",dir=root,text=True)
with os.fdopen(fd,"w",encoding="utf-8") as f:
    os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
os.replace(tmp,path)
PY
trap - USR1 TERM INT
chmod -R go-rwx "$OUTPUT_ROOT"
printf 'Fresh factorized local-action audit completed: %s\n' "$OUTPUT_ROOT"
