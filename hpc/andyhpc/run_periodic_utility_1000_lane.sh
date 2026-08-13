#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?RUN_ROOT NAME ARM T C0 ETA0 STEPS TRAIN DIRECTION}
NAME=${2:?missing name}; ARM=${3:?missing arm}; PERIOD_T=${4:?missing T}
INITIAL_C=${5:?missing C0}; INITIAL_ETA=${6:?missing eta0}; STEPS=${7:?missing steps}
TRAIN_SEED=${8:?missing train seed}; DIRECTION_SEED=${9:?missing direction seed}
case "$NAME:$ARM:$PERIOD_T" in
    fixed_t1:fixed:1|fixed_t8:fixed:8|signed_t8:signed:8|fixed_t16:fixed:16|signed_t16:signed:16) ;;
    *) echo "unsupported lane $NAME:$ARM:T$PERIOD_T" >&2; exit 2 ;;
esac
[[ "$STEPS" == 1000 ]] || { echo "profile requires 1000 steps" >&2; exit 2; }

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
: "${SLURM_JOB_ID:?lane must run inside Slurm}" "${DPAGGZO_SHARED_STOP_MARKER:?}" \
  "${DPAGGZO_SOURCE_COMMIT:?}" "${DPAGGZO_SOURCE_HASH:?}"

MODEL_OUTPUT=$RUN_ROOT/model_output; RESULT_FILE=$RUN_ROOT/final_metrics.json
install -d -m 700 "$RUN_ROOT" "$RUN_ROOT/attempts"
ATTEMPT=$RUN_ROOT/attempts/$SLURM_JOB_ID
if ! mkdir -m 700 "$ATTEMPT"; then echo "refusing reused attempt: $ATTEMPT" >&2; exit 2; fi

validate_complete() {
    [[ -s "$MODEL_OUTPUT/privacy_events.jsonl" && -s "$RESULT_FILE" ]] || return 1
    "$PYTHON_BIN" - "$MODEL_OUTPUT/privacy_events.jsonl" "$RESULT_FILE" "$NAME" "$ARM" "$PERIOD_T" "$STEPS" "$INITIAL_C" "$INITIAL_ETA" <<'PY'
import json,math,sys
ledger,metrics_path,name,arm,t_value,steps_value,c0_value,eta0_value=sys.argv[1:]
T,steps=int(t_value),int(steps_value); c0,eta0=float(c0_value),float(eta0_value)
rows=[json.loads(line) for line in open(ledger,encoding="utf-8") if line.strip()]
if len(rows)!=steps or [row.get("step") for row in rows]!=list(range(1,steps+1)):
    raise SystemExit(f"expected {steps} contiguous events, found {len(rows)}")
period_seeds={}
for row in rows:
    source=row["step"]-1
    if row.get("accountant_steps")!=row["step"] or row.get("privacy_accountant_updates_this_step")!=1:
        raise SystemExit(f"step {source}: accountant mismatch")
    if row.get("accountant_is_privacy_guarantee") is not True or row.get("training_event_artifact_claim_eligible") is not True:
        raise SystemExit(f"step {source}: event is not claim eligible")
    if "post_update_private_batch_loss" in row or "non_private_diagnostics" in row or "oracle_ceta_non_private" in row:
        raise SystemExit(f"step {source}: private diagnostic leaked into DP-safe ledger")
    if T>1:
        period,within=source//T,source%T
        for key,value in {"period_id":period,"step_in_period":within,"period_length_T":T,"direction_id":period}.items():
            if row.get(key)!=value: raise SystemExit(f"step {source}: {key} mismatch")
        seeds=tuple(row.get("direction_seeds") or ())
        if not seeds: raise SystemExit("missing public direction seed")
        if period in period_seeds and period_seeds[period]!=seeds: raise SystemExit("direction changed within period")
        period_seeds[period]=seeds
    if arm=="fixed":
        if row.get("method")!="baseline" or row.get("oracle_ceta_enabled") is not False:
            raise SystemExit("fixed lane did not use the original baseline mechanism")
        if not math.isclose(row["clip_threshold_used"],c0) or not math.isclose(row["learning_rate"],eta0):
            raise SystemExit("fixed C/eta drifted")
    else:
        report=row.get("signed_release_ceta") or {}
        if row.get("method")!="slaclip" or report.get("privacy_classification")!="DP_RELEASE_ONLY_POSTPROCESSING":
            raise SystemExit("Signed lane is not release-only post-processing")
        if report.get("uses_unreleased_coefficients_for_decision") is not False or report.get("shadows") is not None or report.get("raw_oracle") is not None:
            raise SystemExit("Signed report contains oracle information")
        live=report.get("live_controller") or {}; source_name=str(live.get("decision_source", ""))
        if live.get("empty_batch") is not True and not source_name.startswith("single_actual_noisy_signed"):
            raise SystemExit("Signed action source mismatch")
        reset=row.get("period_reset")
        if source%T==T-1:
            if not isinstance(reset,dict) or reset.get("applied") is not True: raise SystemExit("period reset missing")
            if not math.isclose(row["C_for_next_step"],c0) or not math.isclose(row["eta_for_next_step"],eta0): raise SystemExit("period anchor mismatch")
        elif reset is not None: raise SystemExit("unexpected mid-period reset")
metrics=json.load(open(metrics_path,encoding="utf-8"))
for key in ("f1","em","dev_f1","dev_em"):
    if key not in metrics or not math.isfinite(float(metrics[key])): raise SystemExit(f"missing metric {key}")
PY
}

if [[ -f "$RUN_ROOT/LANE_COMPLETE" ]]; then validate_complete; exit 0; fi
RESUME=0; [[ ! -d "$MODEL_OUTPUT" ]] || RESUME=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export DPAGGZO_SIGNAL_RELAY_MARKER=$ATTEMPT/SIGNAL_RELAY_SENT.json
export DPAGGZO_TRAINER_PID_FILE=$ATTEMPT/trainer.pid
export DPAGGZO_CUDA_METRICS_FILE=$ATTEMPT/runtime_metrics.json
publish_stop() { if mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null; then printf 'lane=%s utc=%s job=%s\n' "$NAME" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SLURM_JOB_ID" >"$DPAGGZO_SHARED_STOP_MARKER/lane-request.txt"; fi; }
trap publish_stop USR1 TERM INT

COMMON=(MODEL="$DPAGGZO_OPT_MODEL_ROOT" TASK=SQuAD MODE=ft LR="$INITIAL_ETA" EPS=1e-3 SEED="$TRAIN_SEED"
    TRAIN=1000 DEV=500 EVAL=1000 STEPS="$STEPS" EVAL_STEPS=100 LOAD_BEST_MODEL_AT_END=false
    DP_EPS=2 DP_DELTA=1e-5 DP_CLIP="$INITIAL_C" DP_SAMPLE_RATE=0.064 DP_ACCOUNTING_HORIZON_STEPS=1000
    N=1 RANDOM_DIRECTION_SEED="$DIRECTION_SEED" ZO_DIRECTION_PERIOD_LENGTH="$PERIOD_T"
    PRIVACY_RNG_MODE=system LOGGING_MODE=dp_safe SIGNED_ORACLE_ENABLED=false
    ORACLE_MSE_STEPS= ORACLE_MSE_TRAINING_CONTROLLER=false ORACLE_MSE_EVERY_STEP_ENABLED=false
    TAG="utility-1000-${NAME}-seed${TRAIN_SEED}" OUTPUT_DIR="$MODEL_OUTPUT" RESULT_FILE="$RESULT_FILE"
    PYTHON_BIN="$SCRIPT_DIR/python_with_cuda_metrics.sh")
if [[ "$ARM" == signed ]]; then
    SPECIFIC=(METHOD=slaclip SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_NUM_BINS=40
        SIGNED_SLACLIP_CONTROLLER_ENABLED=false SIGNED_SLACLIP_ORACLE_DEBUG=false
        ORACLE_CETA_ENABLED=true ORACLE_CETA_MODE=joint ORACLE_CETA_LIVE_SOURCE=signed_release_projected
        ORACLE_CETA_SELECTION_POLICY=factorized_local ORACLE_CETA_FACTORIZED_C_FACTOR=1.25
        ORACLE_CETA_FACTORIZED_ETA_FACTOR=2 ORACLE_CETA_FACTORIZED_DEADBAND=0.01
        ORACLE_CETA_FACTORIZED_ANCHOR_TOLERANCE=1e-12 ORACLE_CETA_NUM_BINS=40
        ORACLE_CETA_C_MIN=0.25 ORACLE_CETA_C_MAX=320 ORACLE_CETA_ETA_MIN=0 ORACLE_CETA_ETA_MAX=1e-3
        ORACLE_CETA_C_EMA_RATE=0.5 ORACLE_CETA_ETA_EMA_RATE=0.5
        ORACLE_CETA_C_MAX_RELATIVE_CHANGE=0.3 ORACLE_CETA_ETA_MAX_RELATIVE_CHANGE=0.5
        ORACLE_CETA_TIE_TOLERANCE=1e-12 ORACLE_CETA_MIN_RELATIVE_IMPROVEMENT=0.01
        ORACLE_CETA_FLAT_OBJECTIVE_TOLERANCE=0.01 ORACLE_CETA_WARMUP_STEPS=0
        ORACLE_CETA_UPDATE_FREQUENCY=1 ORACLE_CETA_WEAK_SIGNAL_TOLERANCE=1e-12
        ORACLE_CETA_VISIBLE_ONLY_LIVE=true ORACLE_CETA_SAVE_RAW_SCALES=false ORACLE_CETA_RESET_EACH_PERIOD=true)
else
    SPECIFIC=(METHOD=baseline SIGNED_SLACLIP_ENABLED=false ORACLE_CETA_ENABLED=false ORACLE_CETA_RESET_EACH_PERIOD=false)
fi

cd "$DPAGGZO_REPO"; set +e
env "${COMMON[@]}" "${SPECIFIC[@]}" bash opt/examples/dpaggzo.sh --save_on_interrupt --save_steps 100 --save_total_limit 2
RC=$?; set -e; trap - USR1 TERM INT
printf '{"job_id":"%s","finished_utc":"%s","name":"%s","resume":%s,"exit_code":%s}\n' "$SLURM_JOB_ID" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$NAME" "$RESUME" "$RC" >>"$RUN_ROOT/attempt_history.jsonl"
[[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || exit 75
((RC==0)) || exit "$RC"
validate_complete
printf 'completed_utc=%s name=%s steps=%s job=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$NAME" "$STEPS" "$SLURM_JOB_ID" >"$RUN_ROOT/LANE_COMPLETE"
chmod -R go-rwx "$RUN_ROOT"
