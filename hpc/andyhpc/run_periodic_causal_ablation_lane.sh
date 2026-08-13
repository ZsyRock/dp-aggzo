#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?RUN_ROOT KIND T C0 ETA0 STEPS MODE RESET TRAIN DIRECTION SAMPLER DP_NOISE ORACLE}
KIND=${2:?missing kind}; PERIOD_T=${3:?missing T}; INITIAL_C=${4:?missing C0}
INITIAL_ETA=${5:?missing eta0}; STEPS=${6:?missing steps}; CETA_MODE=${7:?missing mode}
RESET_EACH_PERIOD=${8:?missing reset}; TRAIN_SEED=${9:?missing train seed}
DIRECTION_SEED=${10:?missing direction seed}; SAMPLER_SEED=${11:?missing sampler seed}
DP_NOISE_SEED=${12:?missing DP-noise seed}; ORACLE_SEED=${13:?missing oracle seed}

case "$PERIOD_T" in 1|4|8) ;; *) echo "unsupported T=$PERIOD_T" >&2; exit 2 ;; esac
[[ "$STEPS" == 512 ]] || { echo "profile requires 512 steps" >&2; exit 2; }
case "$RESET_EACH_PERIOD" in true|false) ;; *) echo "reset must be boolean" >&2; exit 2 ;; esac

DP_EPS=2; METHOD=slaclip; SIGNED=true; CETA_ENABLED=true
LIVE_SOURCE=signed_release_projected; PRIVACY_KIND=dp
case "$KIND" in
    dp_fixed)
        [[ "$CETA_MODE" == fixed && "$RESET_EACH_PERIOD" == false ]] || exit 2
        LIVE_SOURCE=raw
        ;;
    dp_signed_carry)
        [[ "$PERIOD_T" == 1 && "$CETA_MODE" == joint && "$RESET_EACH_PERIOD" == false ]] || exit 2
        ;;
    dp_signed_c_only_reset)
        [[ "$CETA_MODE" == c_only && "$RESET_EACH_PERIOD" == true && "$PERIOD_T" != 1 ]] || exit 2
        ;;
    dp_signed_eta_only_reset)
        [[ "$CETA_MODE" == eta_only && "$RESET_EACH_PERIOD" == true && "$PERIOD_T" != 1 ]] || exit 2
        ;;
    dp_signed_joint_noreset)
        [[ "$CETA_MODE" == joint && "$RESET_EACH_PERIOD" == false && "$PERIOD_T" != 1 ]] || exit 2
        ;;
    non_dp_mezo)
        [[ "$CETA_MODE" == fixed && "$RESET_EACH_PERIOD" == false ]] || exit 2
        DP_EPS=0; METHOD=baseline; SIGNED=false; CETA_ENABLED=false
        LIVE_SOURCE=raw; PRIVACY_KIND=non_dp
        ;;
    *) echo "unknown kind=$KIND" >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
: "${SLURM_JOB_ID:?lane must run inside Slurm}"
: "${DPAGGZO_SHARED_STOP_MARKER:?shared stop marker required}"
: "${DPAGGZO_SOURCE_COMMIT:?source commit required}"
: "${DPAGGZO_SOURCE_HASH:?source hash required}"

MODEL_OUTPUT=$RUN_ROOT/model_output
RESULT_FILE=$RUN_ROOT/final_metrics.json
install -d -m 700 "$RUN_ROOT" "$RUN_ROOT/attempts"
ATTEMPT=$RUN_ROOT/attempts/$SLURM_JOB_ID
if ! mkdir -m 700 "$ATTEMPT"; then
    echo "refusing reused lane attempt: $ATTEMPT" >&2
    exit 2
fi

validate_complete() {
    [[ -s "$RESULT_FILE" ]] || return 1
    "$PYTHON_BIN" - "$RUN_ROOT" "$KIND" "$PERIOD_T" "$STEPS" \
        "$INITIAL_C" "$INITIAL_ETA" "$CETA_MODE" "$RESET_EACH_PERIOD" <<'PY'
import json, math, pathlib, sys
root,kind,t_value,steps_value,c0_value,eta0_value,mode,reset_value=sys.argv[1:]
root=pathlib.Path(root); T=int(t_value); steps=int(steps_value)
c0=float(c0_value); eta0=float(eta0_value); reset=reset_value=="true"
metrics=json.load(open(root/"final_metrics.json",encoding="utf-8"))
if not any(key in metrics for key in ("f1","dev_f1")):
    raise SystemExit("final metrics lack F1")
if kind=="non_dp_mezo":
    checkpoints=list((root/"model_output").glob("checkpoint-*/trainer_state.json"))
    if not checkpoints:
        raise SystemExit("non-DP lane lacks a committed checkpoint")
    state=max((json.load(open(path,encoding="utf-8")) for path in checkpoints),key=lambda x:int(x["global_step"]))
    if int(state["global_step"])!=steps:
        raise SystemExit("non-DP lane did not reach max_steps")
    return
config_path=root/"model_output/resolved_config.json"
if not config_path.is_file(): raise SystemExit("DP lane lacks resolved config")
config=json.load(open(config_path,encoding="utf-8"))["training_args"]
if int(config["max_steps"])!=steps or int(config["zo_direction_period_length"])!=T:
    raise SystemExit("resolved step/period mismatch")
ledger=root/"model_output/privacy_events.jsonl"
if not ledger.is_file(): raise SystemExit("DP lane lacks ledger")
events=[json.loads(line) for line in open(ledger,encoding="utf-8") if line.strip()]
if len(events)!=steps or [row.get("step") for row in events]!=list(range(1,steps+1)):
    raise SystemExit("DP ledger is not contiguous")
period_seed={}
for row in events:
    source=row["step"]-1; period=source//T; within=source%T
    if row.get("period_id") is not None:
        if row["period_id"]!=period or row["step_in_period"]!=within:
            raise SystemExit("period metadata mismatch")
    seeds=tuple(row.get("direction_seeds") or ())
    if not seeds: raise SystemExit("missing direction seed")
    if period in period_seed and period_seed[period]!=seeds:
        raise SystemExit("direction changed inside period")
    period_seed[period]=seeds
    if row.get("privacy_accountant_updates_this_step")!=1:
        raise SystemExit("accountant update mismatch")
    report=row.get("oracle_ceta_non_private") or {}
    live=report.get("live_controller") or {}
    source_name=str(live.get("decision_source", ""))
    if kind=="dp_fixed":
        if row.get("oracle_ceta_mode")!="fixed": raise SystemExit("fixed mode mismatch")
        if not math.isclose(float(row["clip_threshold_used"]),c0): raise SystemExit("fixed C drift")
        if not math.isclose(float(row["learning_rate"]),eta0): raise SystemExit("fixed eta drift")
    else:
        if row.get("oracle_ceta_mode")!=mode: raise SystemExit("controller mode mismatch")
        if not source_name.startswith("single_actual_noisy_signed") and source_name!="empty_poisson_batch":
            raise SystemExit("Signed lane was not driven by noisy release")
    boundary=within==T-1
    if reset:
        if boundary:
            if not isinstance(row.get("period_reset"),dict): raise SystemExit("missing reset")
            if not math.isclose(float(row["C_for_next_step"]),c0): raise SystemExit("C reset mismatch")
            if not math.isclose(float(row["eta_for_next_step"]),eta0): raise SystemExit("eta reset mismatch")
        elif row.get("period_reset") is not None: raise SystemExit("mid-period reset")
    elif row.get("period_reset") is not None:
        raise SystemExit("unexpected reset")
PY
}

if [[ -f "$RUN_ROOT/LANE_COMPLETE" ]]; then validate_complete; exit 0; fi
RESUME=0; [[ ! -d "$MODEL_OUTPUT" ]] || RESUME=1
if ((RESUME==0)) && [[ -e "$RESULT_FILE" ]]; then echo "fresh lane refuses metrics" >&2; exit 2; fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export DPAGGZO_SIGNAL_RELAY_MARKER=$ATTEMPT/SIGNAL_RELAY_SENT.json
export DPAGGZO_TRAINER_PID_FILE=$ATTEMPT/trainer.pid
export DPAGGZO_CUDA_METRICS_FILE=$ATTEMPT/runtime_metrics.json
publish_stop() {
    if mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null; then
        printf 'lane_utc=%s kind=%s T=%s job=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$KIND" "$PERIOD_T" "$SLURM_JOB_ID" >"$DPAGGZO_SHARED_STOP_MARKER/lane-request.txt"
    fi
}
trap publish_stop USR1 TERM INT

cd "$DPAGGZO_REPO"
set +e
MODEL="$DPAGGZO_OPT_MODEL_ROOT" TASK=SQuAD MODE=ft LR="$INITIAL_ETA" EPS=1e-3 SEED="$TRAIN_SEED" \
TRAIN=1000 DEV=500 EVAL=1000 STEPS="$STEPS" EVAL_STEPS=64 LOAD_BEST_MODEL_AT_END=false \
DP_EPS="$DP_EPS" DP_DELTA=1e-5 DP_CLIP="$INITIAL_C" DP_SAMPLE_RATE=0.064 DP_ACCOUNTING_HORIZON_STEPS=1000 \
N=1 METHOD="$METHOD" RANDOM_DIRECTION_SEED="$DIRECTION_SEED" ZO_DIRECTION_PERIOD_LENGTH="$PERIOD_T" \
SAMPLER_SEED="$SAMPLER_SEED" DP_NOISE_SEED="$DP_NOISE_SEED" PRIVACY_RNG_MODE=reproducible_non_private \
LOGGING_MODE=diagnostic_non_private DIAGNOSTIC_HIST_BINS=32 \
SIGNED_SLACLIP_ENABLED="$SIGNED" SIGNED_SLACLIP_NUM_BINS=40 SIGNED_SLACLIP_CONTROLLER_ENABLED=false \
SIGNED_SLACLIP_ORACLE_DEBUG="$SIGNED" SIGNED_ORACLE_ENABLED=false ORACLE_MSE_STEPS= \
ORACLE_MSE_TRAINING_CONTROLLER=false ORACLE_MSE_EVERY_STEP_ENABLED=false ORACLE_CETA_ENABLED="$CETA_ENABLED" \
ORACLE_CETA_MODE="$CETA_MODE" ORACLE_CETA_LIVE_SOURCE="$LIVE_SOURCE" ORACLE_CETA_SELECTION_POLICY=factorized_local \
ORACLE_CETA_FACTORIZED_C_FACTOR=1.25 ORACLE_CETA_FACTORIZED_ETA_FACTOR=2 \
ORACLE_CETA_FACTORIZED_DEADBAND=0.01 ORACLE_CETA_FACTORIZED_ANCHOR_TOLERANCE=1e-12 \
ORACLE_CETA_CANDIDATE_MULTIPLIERS=0.25,0.5,0.8,1,1.25,2,4 ORACLE_CETA_ABSOLUTE_CANDIDATES= \
ORACLE_CETA_NUM_BINS=40 ORACLE_CETA_C_MIN=0.25 ORACLE_CETA_C_MAX=320 \
ORACLE_CETA_ETA_MIN=0 ORACLE_CETA_ETA_MAX=1e-3 ORACLE_CETA_C_EMA_RATE=0.5 ORACLE_CETA_ETA_EMA_RATE=0.5 \
ORACLE_CETA_C_MAX_RELATIVE_CHANGE=0.3 ORACLE_CETA_ETA_MAX_RELATIVE_CHANGE=0.5 \
ORACLE_CETA_TIE_TOLERANCE=1e-12 ORACLE_CETA_MIN_RELATIVE_IMPROVEMENT=0.01 \
ORACLE_CETA_FLAT_OBJECTIVE_TOLERANCE=0.01 ORACLE_CETA_WARMUP_STEPS=0 ORACLE_CETA_UPDATE_FREQUENCY=1 \
ORACLE_CETA_WEAK_SIGNAL_TOLERANCE=1e-12 ORACLE_CETA_VISIBLE_ONLY_LIVE=false \
ORACLE_CETA_SAVE_RAW_SCALES="$CETA_ENABLED" ORACLE_CETA_RESET_EACH_PERIOD="$RESET_EACH_PERIOD" \
TAG="causal-${KIND}-T${PERIOD_T}-seed${TRAIN_SEED}" OUTPUT_DIR="$MODEL_OUTPUT" RESULT_FILE="$RESULT_FILE" \
PYTHON_BIN="$SCRIPT_DIR/python_with_cuda_metrics.sh" \
bash opt/examples/dpaggzo.sh --save_on_interrupt --save_steps 64 --save_total_limit 2
RC=$?
set -e
trap - USR1 TERM INT

printf '{"job_id":"%s","finished_utc":"%s","kind":"%s","T":%s,"resume":%s,"exit_code":%s}\n' \
    "$SLURM_JOB_ID" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$KIND" "$PERIOD_T" "$RESUME" "$RC" >>"$RUN_ROOT/attempt_history.jsonl"
if [[ -d "$DPAGGZO_SHARED_STOP_MARKER" ]]; then exit 75; fi
((RC==0)) || exit "$RC"
validate_complete
printf 'completed_utc=%s kind=%s T=%s steps=%s job=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$KIND" "$PERIOD_T" "$STEPS" "$SLURM_JOB_ID" >"$RUN_ROOT/LANE_COMPLETE"
chmod -R go-rwx "$RUN_ROOT"
