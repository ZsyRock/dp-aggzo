#!/usr/bin/env bash
set -euo pipefail
umask 077
OUT=${1:?smoke output}
SITE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SITE/env.sh"
install -d -m 700 "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export DPAGGZO_CUDA_METRICS_FILE="$OUT/training_runtime_metrics.json"
export DPAGGZO_SIGNAL_RELAY_MARKER="$OUT/SIGNAL_RELAY_SENT.json"
export DPAGGZO_TRAINER_PID_FILE="$OUT/trainer.pid"
cd "$DPAGGZO_REPO"
MODEL="$DPAGGZO_OPT_MODEL_ROOT" TASK=SQuAD MODE=ft LR=2e-6 EPS=1e-3 SEED=399001 TRAIN=64 DEV=32 EVAL=32 STEPS=2 EVAL_STEPS=2 LOAD_BEST_MODEL_AT_END=false DP_EPS=2 DP_DELTA=1e-5 DP_CLIP=10 DP_SAMPLE_RATE=0.064 DP_ACCOUNTING_HORIZON_STEPS=1000 N=1 METHOD=slaclip RANDOM_DIRECTION_SEED=409001 ZO_DIRECTION_PERIOD_LENGTH=2 ZO_PERIOD_ANCHOR_NUM_DIRECTIONS=16 PRIVACY_RNG_MODE=system LOGGING_MODE=dp_safe SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_NUM_BINS=40 SIGNED_SLACLIP_CONTROLLER_ENABLED=false SIGNED_SLACLIP_ORACLE_DEBUG=false SIGNED_ORACLE_ENABLED=false ORACLE_MSE_STEPS= ORACLE_MSE_TRAINING_CONTROLLER=false ORACLE_MSE_EVERY_STEP_ENABLED=false ORACLE_CETA_ENABLED=true ORACLE_CETA_MODE=joint ORACLE_CETA_LIVE_SOURCE=signed_release_projected ORACLE_CETA_SELECTION_POLICY=factorized_local ORACLE_CETA_FACTORIZED_C_FACTOR=1.25 ORACLE_CETA_FACTORIZED_ETA_FACTOR=2 ORACLE_CETA_FACTORIZED_DEADBAND=0.01 ORACLE_CETA_NUM_BINS=40 ORACLE_CETA_C_MIN=0.25 ORACLE_CETA_C_MAX=320 ORACLE_CETA_ETA_MIN=0 ORACLE_CETA_ETA_MAX=1e-3 ORACLE_CETA_C_EMA_RATE=0.5 ORACLE_CETA_ETA_EMA_RATE=0.5 ORACLE_CETA_C_MAX_RELATIVE_CHANGE=0.3 ORACLE_CETA_ETA_MAX_RELATIVE_CHANGE=0.5 ORACLE_CETA_VISIBLE_ONLY_LIVE=true ORACLE_CETA_SAVE_RAW_SCALES=false ORACLE_CETA_RESET_EACH_PERIOD=true OUTPUT_DIR="$OUT/model_output" RESULT_FILE="$OUT/final_metrics.json" TAG=anchor-smoke PYTHON_BIN="$SITE/python_with_cuda_metrics.sh" bash opt/examples/dpaggzo.sh --save_steps 2 --save_total_limit 1
export DPAGGZO_CUDA_METRICS_FILE="$OUT/validation_runtime_metrics.json"
"$PYTHON_BIN" - "$OUT/model_output/privacy_events.jsonl" <<'PY'
import json,sys
rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
assert len(rows)==2
assert rows[0]["num_directions"]==16 and rows[0]["signed_auxiliary_emitted"] is False
assert rows[0]["dp_aggzo_period_anchor"]["additional_accountant_step"] is False
assert abs(rows[0]["dp_aggzo_period_anchor"]["model_space_rms_after_rescaling"]-1.0) < 1e-12
assert rows[0]["dp_aggzo_period_anchor"]["trainable_dimension"] > 0
assert rows[0]["signed_release_ceta"]["signed_statistics_available"] is False
assert rows[1]["num_directions"]==1 and rows[1]["signed_auxiliary_emitted"] is True
assert rows[1]["direction_source"]=="RMS_normalized_previous_DP_AggZO_release"
assert all(row["accountant_is_privacy_guarantee"] is True for row in rows)
PY
date -u +%FT%TZ >"$OUT/PASSED"
