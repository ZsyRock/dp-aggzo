#!/usr/bin/env bash
set -euo pipefail
umask 077
RUN_ROOT=${1:?}; NAME=${2:?}; ARM=${3:?}; T=${4:?}; ANCHOR_M=${5:?}; C0=${6:?}; ETA0=${7:?}; STEPS=${8:?}; TRAIN_SEED=${9:?}; DIRECTION_SEED=${10:?}
case "$NAME:$ARM:$T:$ANCHOR_M" in fixed_t1:fixed:1:1|anchor_fixed_t8:fixed:8:16|anchor_signed_t8:signed:8:16|anchor_fixed_t16:fixed:16:16|anchor_signed_t16:signed:16:16) ;; *) echo "bad lane" >&2; exit 2;; esac
[[ "$STEPS" == 1000 ]] || exit 2
SITE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd); source "$SITE/env.sh"
: "${SLURM_JOB_ID:?}" "${DPAGGZO_SHARED_STOP_MARKER:?}"
OUT=$RUN_ROOT/model_output; RESULT=$RUN_ROOT/final_metrics.json; install -d -m 700 "$RUN_ROOT" "$RUN_ROOT/attempts"; ATTEMPT=$RUN_ROOT/attempts/$SLURM_JOB_ID; mkdir -m 700 "$ATTEMPT"
validate() {
  [[ -s "$OUT/privacy_events.jsonl" && -s "$RESULT" ]] || return 1
  "$PYTHON_BIN" - "$OUT/privacy_events.jsonl" "$RESULT" "$ARM" "$T" "$ANCHOR_M" "$STEPS" "$C0" "$ETA0" <<'PY'
import json,math,sys
ledger,result,arm,T,m,steps,c0,eta0=sys.argv[1:]; T=int(T); m=int(m); steps=int(steps); c0=float(c0); eta0=float(eta0)
rows=[json.loads(x) for x in open(ledger) if x.strip()]
if len(rows)!=steps or [x.get("step") for x in rows]!=list(range(1,steps+1)): raise SystemExit("noncontiguous ledger")
seeds={}
for row in rows:
  source=row["step"]-1
  if row.get("accountant_steps")!=row["step"] or row.get("privacy_accountant_updates_this_step")!=1 or row.get("accountant_is_privacy_guarantee") is not True: raise SystemExit("accountant mismatch")
  if row.get("training_event_artifact_claim_eligible") is not True or any(k in row for k in ("post_update_private_batch_loss","non_private_diagnostics","oracle_ceta_non_private")): raise SystemExit("non-private event")
  if T==1:
    if row.get("num_directions")!=1 or row.get("method")!="baseline": raise SystemExit("T1 baseline changed")
    continue
  period,within=divmod(source,T)
  if row.get("period_id")!=period or row.get("step_in_period")!=within or row.get("period_length_T")!=T: raise SystemExit("period mismatch")
  current=tuple(row.get("direction_seeds") or ())
  if len(current)!=m: raise SystemExit("anchor seed count mismatch")
  if period in seeds and seeds[period]!=current: raise SystemExit("seeds changed in period")
  seeds[period]=current
  if within==0:
    if row.get("num_directions")!=m or row.get("direction_source")!="DP_AggZO_m_anchor_joint_release": raise SystemExit("anchor query mismatch")
    if row.get("signed_auxiliary_emitted") is not False: raise SystemExit("anchor emitted Signed query")
    anchor=row.get("dp_aggzo_period_anchor") or {}
    if anchor.get("anchor_num_directions")!=m or anchor.get("additional_private_query") is not False: raise SystemExit("invalid anchor direction")
    if not math.isclose(anchor.get("coefficient_unit_weight_l2",0),1,rel_tol=1e-6) or not math.isclose(anchor.get("model_space_rms_after_rescaling",0),1,rel_tol=1e-12): raise SystemExit("invalid model-space RMS anchor")
    if anchor.get("trainable_dimension",0)<=0 or anchor.get("anchor_rescale_factor",0)<=0: raise SystemExit("invalid anchor normalization metadata")
  else:
    if row.get("num_directions")!=1 or row.get("direction_source")!="RMS_normalized_previous_DP_AggZO_release": raise SystemExit("scalar direction mismatch")
    if arm=="signed":
      if row.get("signed_auxiliary_emitted") is not True: raise SystemExit("missing Signed release")
      report=row.get("signed_release_ceta") or {}
      if report.get("uses_unreleased_coefficients_for_decision") is not False or report.get("shadows") is not None: raise SystemExit("oracle contamination")
  if arm=="fixed":
    if row.get("method")!="baseline" or row.get("oracle_ceta_enabled") is not False or not math.isclose(row["clip_threshold_used"],c0) or not math.isclose(row["learning_rate"],eta0): raise SystemExit("fixed arm drift")
  else:
    if row.get("method")!="slaclip": raise SystemExit("wrong Signed mechanism")
    report=row.get("signed_release_ceta") or {}
    if report.get("privacy_classification")!="DP_RELEASE_ONLY_POSTPROCESSING": raise SystemExit("wrong controller privacy class")
    if within==0 and report.get("signed_statistics_available") is not False: raise SystemExit("anchor invented Signed stats")
    reset=row.get("period_reset")
    if within==T-1:
      if not isinstance(reset,dict) or reset.get("applied") is not True or not math.isclose(row["C_for_next_step"],c0) or not math.isclose(row["eta_for_next_step"],eta0): raise SystemExit("reset mismatch")
    elif reset is not None: raise SystemExit("midperiod reset")
metrics=json.load(open(result))
for key in ("f1","em","dev_f1","dev_em"):
  if key not in metrics or not math.isfinite(float(metrics[key])): raise SystemExit(f"missing {key}")
PY
}
if [[ -f "$RUN_ROOT/LANE_COMPLETE" ]]; then validate; exit 0; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export DPAGGZO_SIGNAL_RELAY_MARKER=$ATTEMPT/SIGNAL_RELAY_SENT.json DPAGGZO_TRAINER_PID_FILE=$ATTEMPT/trainer.pid DPAGGZO_CUDA_METRICS_FILE=$ATTEMPT/runtime_metrics.json
stop(){ mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null || true; }; trap stop USR1 TERM INT
COMMON=(MODEL="$DPAGGZO_OPT_MODEL_ROOT" TASK=SQuAD MODE=ft LR="$ETA0" EPS=1e-3 SEED="$TRAIN_SEED" TRAIN=1000 DEV=500 EVAL=1000 STEPS="$STEPS" EVAL_STEPS=100 LOAD_BEST_MODEL_AT_END=false DP_EPS=2 DP_DELTA=1e-5 DP_CLIP="$C0" DP_SAMPLE_RATE=0.064 DP_ACCOUNTING_HORIZON_STEPS=1000 N=1 RANDOM_DIRECTION_SEED="$DIRECTION_SEED" ZO_DIRECTION_PERIOD_LENGTH="$T" ZO_PERIOD_ANCHOR_NUM_DIRECTIONS="$ANCHOR_M" PRIVACY_RNG_MODE=system LOGGING_MODE=dp_safe SIGNED_ORACLE_ENABLED=false ORACLE_MSE_STEPS= ORACLE_MSE_TRAINING_CONTROLLER=false ORACLE_MSE_EVERY_STEP_ENABLED=false OUTPUT_DIR="$OUT" RESULT_FILE="$RESULT" PYTHON_BIN="$SITE/python_with_cuda_metrics.sh")
if [[ "$ARM" == signed ]]; then SPECIFIC=(METHOD=slaclip SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_NUM_BINS=40 SIGNED_SLACLIP_CONTROLLER_ENABLED=false SIGNED_SLACLIP_ORACLE_DEBUG=false ORACLE_CETA_ENABLED=true ORACLE_CETA_MODE=joint ORACLE_CETA_LIVE_SOURCE=signed_release_projected ORACLE_CETA_SELECTION_POLICY=factorized_local ORACLE_CETA_FACTORIZED_C_FACTOR=1.25 ORACLE_CETA_FACTORIZED_ETA_FACTOR=2 ORACLE_CETA_FACTORIZED_DEADBAND=0.01 ORACLE_CETA_NUM_BINS=40 ORACLE_CETA_C_MIN=0.25 ORACLE_CETA_C_MAX=320 ORACLE_CETA_ETA_MIN=0 ORACLE_CETA_ETA_MAX=1e-3 ORACLE_CETA_C_EMA_RATE=0.5 ORACLE_CETA_ETA_EMA_RATE=0.5 ORACLE_CETA_C_MAX_RELATIVE_CHANGE=0.3 ORACLE_CETA_ETA_MAX_RELATIVE_CHANGE=0.5 ORACLE_CETA_MIN_RELATIVE_IMPROVEMENT=0.01 ORACLE_CETA_FLAT_OBJECTIVE_TOLERANCE=0.01 ORACLE_CETA_VISIBLE_ONLY_LIVE=true ORACLE_CETA_SAVE_RAW_SCALES=false ORACLE_CETA_RESET_EACH_PERIOD=true); else SPECIFIC=(METHOD=baseline SIGNED_SLACLIP_ENABLED=false ORACLE_CETA_ENABLED=false ORACLE_CETA_RESET_EACH_PERIOD=false); fi
cd "$DPAGGZO_REPO"; set +e; env "${COMMON[@]}" "${SPECIFIC[@]}" TAG="anchor-${NAME}-seed${TRAIN_SEED}" bash opt/examples/dpaggzo.sh --save_on_interrupt --save_steps 100 --save_total_limit 2; rc=$?; set -e; trap - USR1 TERM INT
[[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || exit 75; ((rc==0)) || exit "$rc"; validate
printf 'completed=%s job=%s\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" >"$RUN_ROOT/LANE_COMPLETE"; chmod -R go-rwx "$RUN_ROOT"
