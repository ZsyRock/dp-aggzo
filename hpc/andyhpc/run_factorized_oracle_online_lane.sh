#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?usage: run_factorized_oracle_online_lane.sh RUN_ROOT MODE C0 ETA0 STEPS TRAIN_SEED DIRECTION_SEED SAMPLER_SEED DP_NOISE_SEED ORACLE_SEED}
CETA_MODE=${2:?missing mode}
INITIAL_C=${3:?missing C0}
INITIAL_ETA=${4:?missing eta0}
PILOT_STEPS=${5:?missing steps}
TRAIN_SEED=${6:?missing train seed}
DIRECTION_SEED=${7:?missing direction seed}
SAMPLER_SEED=${8:?missing sampler seed}
DP_NOISE_SEED=${9:?missing DP-noise seed}
ORACLE_SEED=${10:?missing oracle seed}

case "$CETA_MODE" in
    fixed|c_only|joint) ;;
    *) echo "mode must be fixed, c_only, or joint" >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
: "${SLURM_JOB_ID:?lane must execute inside Slurm}"
: "${DPAGGZO_SHARED_STOP_MARKER:?batch must export shared stop marker}"
: "${DPAGGZO_SOURCE_COMMIT:?batch must export immutable source commit}"
: "${DPAGGZO_SOURCE_HASH:?batch must export immutable source hash}"
: "${DPAGGZO_ONLINE_PAIR_ID:?batch must export common-random pair id}"

MODEL_OUTPUT=$RUN_ROOT/model_output
ATTEMPT_ROOT=$RUN_ROOT/attempts/$SLURM_JOB_ID
RUNTIME_METRICS=$ATTEMPT_ROOT/runtime_metrics.json
SIGNAL_RELAY_MARKER=$ATTEMPT_ROOT/SIGNAL_RELAY_SENT.json
TRAINER_PID_FILE=$ATTEMPT_ROOT/trainer.pid
RESUME_MODE=${DPAGGZO_LANE_RESUME:-0}
install -d -m 700 "$RUN_ROOT"
if ! mkdir -m 700 "$ATTEMPT_ROOT"; then
    echo "refusing to reuse lane attempt directory: $ATTEMPT_ROOT" >&2
    exit 2
fi

"$PYTHON_BIN" - "$RUN_ROOT/lane_config.json" "$CETA_MODE" "$INITIAL_C" \
    "$INITIAL_ETA" "$PILOT_STEPS" "$TRAIN_SEED" "$DIRECTION_SEED" \
    "$SAMPLER_SEED" "$DP_NOISE_SEED" "$ORACLE_SEED" <<'PY'
import json,os,sys,tempfile
path,mode,c0,eta0,steps,train,direction,sampler,noise,oracle=sys.argv[1:]
payload={"schema_version":1,"pair_id":os.environ["DPAGGZO_ONLINE_PAIR_ID"],
         "mode":mode,"initial_C":float(c0),"initial_eta":float(eta0),
         "load_best_model_at_end":False,
         "steps":int(steps),"seeds":{"train_seed":int(train),
         "direction_seed":int(direction),"sampler_seed":int(sampler),
         "dp_noise_seed":int(noise),"oracle_seed":int(oracle)},
         "source_commit":os.environ["DPAGGZO_SOURCE_COMMIT"],
         "source_tree_sha256":os.environ["DPAGGZO_SOURCE_HASH"]}
if os.path.exists(path):
    existing=json.load(open(path,encoding="utf-8"))
    if existing != payload: raise SystemExit("lane_config.json does not match resume request")
else:
    fd,tmp=tempfile.mkstemp(prefix=".lane-config-",dir=os.path.dirname(path),text=True)
    with os.fdopen(fd,"w",encoding="utf-8") as f:
        os.fchmod(f.fileno(),0o600); json.dump(payload,f,indent=2,sort_keys=True); f.write("\n")
    os.replace(tmp,path)
PY

ACCOUNTING_HORIZON=1000
NUM_BINS=40
SAVE_STEPS=10
EVAL_STEPS=10
SAVE_TOTAL_LIMIT=2

validate_complete() {
    [[ -f "$RUN_ROOT/final_metrics.json" ]] || {
        echo "missing final_metrics.json for $RUN_ROOT" >&2
        return 1
    }
    [[ -s "$MODEL_OUTPUT/privacy_events.jsonl" ]] || {
        echo "missing privacy_events.jsonl for $RUN_ROOT" >&2
        return 1
    }
    "$PYTHON_BIN" - "$MODEL_OUTPUT/privacy_events.jsonl" \
        "$RUN_ROOT/final_metrics.json" "$CETA_MODE" "$PILOT_STEPS" <<'PY'
import json,sys
ledger,metrics_path,mode,steps=sys.argv[1:]
events=[]
with open(ledger,encoding="utf-8") as stream:
    for number,line in enumerate(stream,1):
        event=json.loads(line)
        oracle=event.get("oracle_ceta_non_private")
        if not isinstance(oracle,dict):
            raise SystemExit(f"event {number} lacks oracle_ceta_non_private")
        if oracle.get("selection_policy") != "factorized_local":
            raise SystemExit(f"event {number} is not factorized_local")
        raw=oracle.get("raw_oracle")
        expected_family="joint" if mode == "fixed" else mode
        if event.get("oracle_ceta_mode") != mode or not isinstance(raw,dict) or raw.get("selected_family") != expected_family:
            raise SystemExit(f"event {number} mode mismatch")
        if raw.get("privacy_classification") != "NON_PRIVATE_RAW_SCALE_FACTORIZED_ORACLE_INVALIDATES_DP_CLAIM":
            raise SystemExit(f"event {number} raw-oracle classification mismatch")
        if event.get("privacy_accountant_updates_this_step") != 1 or event.get("accountant_steps") != event.get("step"):
            raise SystemExit(f"event {number} accountant update mismatch")
        if oracle.get("shadows") is not None:
            for key in ("raw_common_visible","signed_noiseless_k_bin",
                        "signed_release_raw_affine","signed_release_projected"):
                try:
                    oracle["shadows"][key]["factorized_decision"]["factorized_decision"]
                except (KeyError,TypeError):
                    raise SystemExit(f"event {number} lacks {key} factorized decision")
        events.append(event)
expected=int(steps)
if len(events) != expected or [row.get("step") for row in events] != list(range(1,expected+1)):
    raise SystemExit(f"expected {expected} contiguous events, found {len(events)}")
metrics=json.load(open(metrics_path,encoding="utf-8"))
for key in ("f1","dev_f1","em","dev_em"):
    if key not in metrics:
        raise SystemExit(f"final metrics lack {key}")
PY
}

mark_complete() {
    validate_complete
    printf 'completed_utc=%s mode=%s C0=%s eta0=%s steps=%s job=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CETA_MODE" "$INITIAL_C" \
        "$INITIAL_ETA" "$PILOT_STEPS" "$SLURM_JOB_ID" \
        >"$RUN_ROOT/LANE_COMPLETE"
    chmod 600 "$RUN_ROOT/LANE_COMPLETE"
    chmod -R go-rwx "$RUN_ROOT"
}

case "$RESUME_MODE" in 0|1) ;; *) echo "DPAGGZO_LANE_RESUME must be 0 or 1" >&2; exit 2 ;; esac
if [[ "$RESUME_MODE" == 0 ]]; then
    for path in "$MODEL_OUTPUT" "$RUN_ROOT/final_metrics.json" "$RUN_ROOT/LANE_COMPLETE"; do
        [[ ! -e "$path" ]] || {
            echo "refusing to overwrite fresh lane artifact: $path" >&2
            exit 2
        }
    done
elif [[ -f "$RUN_ROOT/LANE_COMPLETE" ]]; then
    validate_complete
    printf 'lane already complete: %s\n' "$RUN_ROOT"
    exit 0
elif [[ -f "$RUN_ROOT/final_metrics.json" ]]; then
    mark_complete
    exit 0
elif [[ ! -d "$MODEL_OUTPUT" ]]; then
    echo "resume requested but model output is absent: $MODEL_OUTPUT" >&2
    exit 2
fi

export DPAGGZO_CUDA_METRICS_FILE=$RUNTIME_METRICS
export DPAGGZO_SIGNAL_RELAY_MARKER=$SIGNAL_RELAY_MARKER
export DPAGGZO_TRAINER_PID_FILE=$TRAINER_PID_FILE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false

publish_stop() {
    if mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null; then
        printf 'lane_utc=%s mode=%s job=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CETA_MODE" "$SLURM_JOB_ID" \
            >"$DPAGGZO_SHARED_STOP_MARKER/lane-request.txt"
        chmod 600 "$DPAGGZO_SHARED_STOP_MARKER/lane-request.txt"
    fi
}
trap publish_stop USR1 TERM INT

cd "$DPAGGZO_REPO"
set +e
MODEL="$DPAGGZO_OPT_MODEL_ROOT" \
TASK=SQuAD MODE=ft LR="$INITIAL_ETA" EPS=1e-3 SEED="$TRAIN_SEED" \
TRAIN=1000 DEV=500 EVAL=1000 STEPS="$PILOT_STEPS" EVAL_STEPS="$EVAL_STEPS" \
LOAD_BEST_MODEL_AT_END=false \
DP_EPS=2 DP_DELTA=1e-5 DP_CLIP="$INITIAL_C" DP_SAMPLE_RATE=0.064 \
EXPECTED_BATCH_SIZE= DP_ACCOUNTING_HORIZON_STEPS="$ACCOUNTING_HORIZON" \
N=1 METHOD=slaclip RANDOM_DIRECTION_SEED="$DIRECTION_SEED" \
SAMPLER_SEED="$SAMPLER_SEED" DP_NOISE_SEED="$DP_NOISE_SEED" \
PRIVACY_RNG_MODE=reproducible_non_private LOGGING_MODE=diagnostic_non_private \
DIAGNOSTIC_HIST_BINS=32 \
SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_NUM_BINS="$NUM_BINS" \
SIGNED_SLACLIP_CONTROLLER_ENABLED=false SIGNED_SLACLIP_ORACLE_DEBUG=true \
SIGNED_ORACLE_ENABLED=false SIGNED_ORACLE_STEPS= \
ORACLE_MSE_STEPS= ORACLE_MSE_TRAINING_CONTROLLER=false \
ORACLE_MSE_EVERY_STEP_ENABLED=false ORACLE_CETA_ENABLED=true \
ORACLE_CETA_MODE="$CETA_MODE" ORACLE_CETA_SELECTION_POLICY=factorized_local \
ORACLE_CETA_FACTORIZED_C_FACTOR=1.25 ORACLE_CETA_FACTORIZED_ETA_FACTOR=2 \
ORACLE_CETA_FACTORIZED_DEADBAND=0.01 \
ORACLE_CETA_FACTORIZED_ANCHOR_TOLERANCE=1e-12 \
ORACLE_CETA_CANDIDATE_MULTIPLIERS=0.25,0.5,0.8,1,1.25,2,4 \
ORACLE_CETA_ABSOLUTE_CANDIDATES= ORACLE_CETA_NUM_BINS="$NUM_BINS" \
ORACLE_CETA_C_MIN=0.25 ORACLE_CETA_C_MAX=320 \
ORACLE_CETA_ETA_MIN=0 ORACLE_CETA_ETA_MAX=1e-3 \
ORACLE_CETA_C_EMA_RATE=0.5 ORACLE_CETA_ETA_EMA_RATE=0.5 \
ORACLE_CETA_C_MAX_RELATIVE_CHANGE=0.3 \
ORACLE_CETA_ETA_MAX_RELATIVE_CHANGE=0.5 \
ORACLE_CETA_TIE_TOLERANCE=1e-12 ORACLE_CETA_MIN_RELATIVE_IMPROVEMENT=0.01 \
ORACLE_CETA_FLAT_OBJECTIVE_TOLERANCE=0.01 \
ORACLE_CETA_WARMUP_STEPS=2 ORACLE_CETA_UPDATE_FREQUENCY=1 \
ORACLE_CETA_WEAK_SIGNAL_TOLERANCE=1e-12 ORACLE_CETA_VISIBLE_ONLY_LIVE=false \
ORACLE_CETA_SAVE_RAW_SCALES=true \
TAG="factorized-online-${CETA_MODE}-c${INITIAL_C}-eta${INITIAL_ETA}-seed${TRAIN_SEED}" \
OUTPUT_DIR="$MODEL_OUTPUT" RESULT_FILE="$RUN_ROOT/final_metrics.json" \
PYTHON_BIN="$SCRIPT_DIR/python_with_cuda_metrics.sh" \
bash opt/examples/dpaggzo.sh --save_on_interrupt --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT"
TRAINING_RC=$?
set -e
trap - USR1 TERM INT

STOP_REQUESTED=0
[[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || STOP_REQUESTED=1
printf '{"job_id":"%s","finished_utc":"%s","mode":"%s","resume":%s,"signal_requested":%s,"training_exit_code":%s}\n' \
    "$SLURM_JOB_ID" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CETA_MODE" \
    "$RESUME_MODE" "$STOP_REQUESTED" "$TRAINING_RC" \
    >>"$RUN_ROOT/attempt_history.jsonl"
chmod 600 "$RUN_ROOT/attempt_history.jsonl"

if ((STOP_REQUESTED)); then
    if [[ -f "$RUN_ROOT/final_metrics.json" ]]; then mark_complete; exit 0; fi
    [[ -s "$SIGNAL_RELAY_MARKER" ]] || {
        echo "stop requested but trainer signal relay was not recorded" >&2
        exit 1
    }
    "$PYTHON_BIN" - "$SIGNAL_RELAY_MARKER" "$DPAGGZO_SHARED_STOP_MARKER" <<'PY'
import json,pathlib,sys
marker_path,stop_path=sys.argv[1:]
record=json.load(open(marker_path,encoding="utf-8"))
expected=pathlib.Path(stop_path).resolve()
if record.get("schema_version") != 1:
    raise SystemExit("signal relay marker schema mismatch")
if record.get("signal") != "SIGUSR1" or record.get("forward_count") != 1:
    raise SystemExit("signal relay marker does not prove exactly one USR1 relay")
if record.get("source") != "atomic_shared_stop_marker":
    raise SystemExit("signal relay marker source mismatch")
if pathlib.Path(record.get("stop_marker", "")).resolve() != expected:
    raise SystemExit("signal relay marker points to a different stop marker")
if not isinstance(record.get("claimed_utc"),str) or not record["claimed_utc"]:
    raise SystemExit("signal relay marker lacks claimed_utc")
PY
    printf 'resume_required_utc=%s job=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SLURM_JOB_ID" \
        >"$ATTEMPT_ROOT/RESUME_REQUIRED"
    chmod 600 "$ATTEMPT_ROOT/RESUME_REQUIRED"
    exit 75
fi
((TRAINING_RC == 0)) || exit "$TRAINING_RC"
mark_complete
