#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR/.."

MODEL=${MODEL:-facebook/opt-1.3b}
MODEL_NAME=${MODEL##*/}
PYTHON_BIN=${PYTHON_BIN:-python}
TASK=${TASK:-SST2}
MODE=${MODE:-ft}

LR=${LR:-1e-5}
EPS=${EPS:-1e-3}
SEED=${SEED:-0}
TRAIN=${TRAIN:-1000}
DEV=${DEV:-500}
EVAL=${EVAL:-1000}
STEPS=${STEPS:-20000}
EVAL_STEPS=${EVAL_STEPS:-4000}

DP_EPS=${DP_EPS:-6.0}
DP_DELTA=${DP_DELTA:-1e-5}
DP_CLIP=${DP_CLIP:-10.0}
DP_SAMPLE_RATE=${DP_SAMPLE_RATE:-0.008}
EXPECTED_BATCH_SIZE=${EXPECTED_BATCH_SIZE:-}
ACCOUNTANT=${ACCOUNTANT:-rdp}
ADJACENCY=${ADJACENCY:-add_remove}
N=${N:-10}

METHOD=${METHOD:-baseline}
NUM_SLACK_BINS=${NUM_SLACK_BINS:-}
SLACLIP_ETA=${SLACLIP_ETA:-0.2}
SLACLIP_BETA=${SLACLIP_BETA:-0.5}
SLACLIP_C_MIN=${SLACLIP_C_MIN:-1e-6}
SLACLIP_C_MAX=${SLACLIP_C_MAX:-1e12}

PRIVACY_RNG_MODE=${PRIVACY_RNG_MODE:-system}
DP_NOISE_SEED=${DP_NOISE_SEED:-}
RANDOM_DIRECTION_SEED=${RANDOM_DIRECTION_SEED:--1}
SAMPLER_SEED=${SAMPLER_SEED:--1}
LOGGING_MODE=${LOGGING_MODE:-dp_safe}
DIAGNOSTIC_HIST_BINS=${DIAGNOSTIC_HIST_BINS:-32}

# Optional owner-only oracle-MSE pilot. Values are completed-update states,
# for example "0,100,500,900".  The final theta is archived separately.
ORACLE_MSE_STEPS=${ORACLE_MSE_STEPS:-}
ORACLE_MSE_NOISE_PAIRS=${ORACLE_MSE_NOISE_PAIRS:-8}
ORACLE_MSE_SEED=${ORACLE_MSE_SEED:-20260724}
ORACLE_MSE_PROBE_BATCHES=${ORACLE_MSE_PROBE_BATCHES:-1}
ORACLE_MSE_C_MIN=${ORACLE_MSE_C_MIN:-1e-8}
ORACLE_MSE_C_MAX=${ORACLE_MSE_C_MAX:-}
ORACLE_MSE_SAVE_FINAL=${ORACLE_MSE_SAVE_FINAL:-true}
ORACLE_MSE_PRIMARY_REFERENCE=${ORACLE_MSE_PRIMARY_REFERENCE:-expected_batch_size}
ORACLE_MSE_SNAPSHOT_MODE=${ORACLE_MSE_SNAPSHOT_MODE:-full}

if [[ "$METHOD" != "baseline" && "$METHOD" != "slaclip" ]]; then
    echo "METHOD must be exactly baseline or slaclip" >&2
    exit 2
fi
if [[ "$LOGGING_MODE" == "diagnostic_non_private" ]]; then
    # Analysis artifacts contain exact private training statistics.
    umask 077
fi

MODE_ARGS=()
case "$MODE" in
    ft)
        ;;
    prefix)
        MODE_ARGS+=(--prefix_tuning --num_prefix 5 --no_reparam --prefix_init_by_real_act)
        ;;
    lora)
        MODE_ARGS+=(--lora)
        ;;
    *)
        echo "MODE must be ft, prefix, or lora" >&2
        exit 2
        ;;
esac

TASK_ARGS=()
case "$TASK" in
    CB)
        DEV=100
        ;;
    Copa)
        DEV=100
        TASK_ARGS+=(--train_as_classification False)
        ;;
    ReCoRD|DROP|SQuAD)
        TASK_ARGS+=(--train_as_classification False)
        ;;
esac

BATCH_TAG=${EXPECTED_BATCH_SIZE:-auto}
BINS_TAG=${NUM_SLACK_BINS:-auto}
TAG=${TAG:-${METHOD}-${MODE}-n${N}-steps${STEPS}-q${DP_SAMPLE_RATE}-b${BATCH_TAG}-lr${LR}-zoeps${EPS}-seed${SEED}-eps${DP_EPS}-delta${DP_DELTA}-adj${ADJACENCY}-c0${DP_CLIP}-bins${BINS_TAG}-eta${SLACLIP_ETA}-beta${SLACLIP_BETA}-cmin${SLACLIP_C_MIN}-cmax${SLACLIP_C_MAX}-rdir${RANDOM_DIRECTION_SEED}-sampler${SAMPLER_SEED}-rng${PRIVACY_RNG_MODE}-dnoise${DP_NOISE_SEED:-none}-log${LOGGING_MODE}-hist${DIAGNOSTIC_HIST_BINS}}
OUTPUT_DIR=${OUTPUT_DIR:-result/${TASK}-${MODEL_NAME}-${TAG}}
RESULT_FILE=${RESULT_FILE:-$OUTPUT_DIR/final_metrics.json}

PRIVACY_ARGS=(
    --method "$METHOD"
    --accountant "$ACCOUNTANT"
    --adjacency "$ADJACENCY"
    --privacy_rng_mode "$PRIVACY_RNG_MODE"
    --logging_mode "$LOGGING_MODE"
    --diagnostic_hist_bins "$DIAGNOSTIC_HIST_BINS"
    --slaclip_eta "$SLACLIP_ETA"
    --slaclip_beta "$SLACLIP_BETA"
    --slaclip_c_min "$SLACLIP_C_MIN"
    --slaclip_c_max "$SLACLIP_C_MAX"
    --random_direction_seed "$RANDOM_DIRECTION_SEED"
    --sampler_seed "$SAMPLER_SEED"
)
if [[ -n "$EXPECTED_BATCH_SIZE" ]]; then
    PRIVACY_ARGS+=(--expected_batch_size "$EXPECTED_BATCH_SIZE")
fi
if [[ -n "$NUM_SLACK_BINS" ]]; then
    PRIVACY_ARGS+=(--num_slack_bins "$NUM_SLACK_BINS")
fi
if [[ -n "$DP_NOISE_SEED" ]]; then
    PRIVACY_ARGS+=(--dp_noise_seed "$DP_NOISE_SEED")
fi
if [[ -n "$ORACLE_MSE_STEPS" ]]; then
    PRIVACY_ARGS+=(
        --oracle_mse_steps "$ORACLE_MSE_STEPS"
        --oracle_mse_noise_pairs "$ORACLE_MSE_NOISE_PAIRS"
        --oracle_mse_seed "$ORACLE_MSE_SEED"
        --oracle_mse_probe_batches "$ORACLE_MSE_PROBE_BATCHES"
        --oracle_mse_c_min "$ORACLE_MSE_C_MIN"
        --oracle_mse_save_final "$ORACLE_MSE_SAVE_FINAL"
        --oracle_mse_primary_reference "$ORACLE_MSE_PRIMARY_REFERENCE"
        --oracle_mse_snapshot_mode "$ORACLE_MSE_SNAPSHOT_MODE"
    )
    if [[ -n "$ORACLE_MSE_C_MAX" ]]; then
        PRIVACY_ARGS+=(--oracle_mse_c_max "$ORACLE_MSE_C_MAX")
    fi
fi

echo "Tag: $TAG"
echo "Output: $OUTPUT_DIR"
echo "Task/model: $TASK / $MODEL"
echo "Method/directions: $METHOD / $N"
echo "DP epsilon/delta/sample rate: $DP_EPS / $DP_DELTA / $DP_SAMPLE_RATE"
echo "Expected batch size: ${EXPECTED_BATCH_SIZE:-sample_rate*public_train_size}"

"$PYTHON_BIN" run_dpaggzo.py \
    --model_name "$MODEL" \
    --task_name "$TASK" \
    --output_dir "$OUTPUT_DIR" \
    --result_file "$RESULT_FILE" \
    --tag "$TAG" \
    --train_set_seed "$SEED" \
    --num_train "$TRAIN" \
    --num_dev "$DEV" \
    --num_eval "$EVAL" \
    --logging_steps 10 \
    --max_steps "$STEPS" \
    --trainer zo \
    --load_float16 \
    --learning_rate "$LR" \
    --zo_eps "$EPS" \
    --lr_scheduler_type constant \
    --load_best_model_at_end \
    --evaluation_strategy steps \
    --save_strategy steps \
    --save_total_limit 1 \
    --eval_steps "$EVAL_STEPS" \
    --save_steps "$EVAL_STEPS" \
    --train_as_classification \
    --dpzero \
    --dpzero_clip_threshold "$DP_CLIP" \
    --dp_epsilon "$DP_EPS" \
    --dp_delta "$DP_DELTA" \
    --dp_sample_rate "$DP_SAMPLE_RATE" \
    --n "$N" \
    "${PRIVACY_ARGS[@]}" \
    "${MODE_ARGS[@]}" \
    "${TASK_ARGS[@]}" \
    "$@"
