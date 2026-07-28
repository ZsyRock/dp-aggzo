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

SIGNED_SLACLIP_ENABLED=${SIGNED_SLACLIP_ENABLED:-false}
SIGNED_SLACLIP_NUM_BINS=${SIGNED_SLACLIP_NUM_BINS:-40}
SIGNED_SLACLIP_CDF_PROJECTION=${SIGNED_SLACLIP_CDF_PROJECTION:-true}
SIGNED_SLACLIP_CONTROLLER_ENABLED=${SIGNED_SLACLIP_CONTROLLER_ENABLED:-false}
SIGNED_SLACLIP_UPDATE_FREQUENCY=${SIGNED_SLACLIP_UPDATE_FREQUENCY:-1}
SIGNED_SLACLIP_WARMUP_STEPS=${SIGNED_SLACLIP_WARMUP_STEPS:-0}
SIGNED_SLACLIP_TAIL_MODE=${SIGNED_SLACLIP_TAIL_MODE:-normalized}
SIGNED_SLACLIP_M_PLUS_LOWER=${SIGNED_SLACLIP_M_PLUS_LOWER:-}
SIGNED_SLACLIP_M_PLUS_UPPER=${SIGNED_SLACLIP_M_PLUS_UPPER:-}
SIGNED_SLACLIP_M_MINUS_LOWER=${SIGNED_SLACLIP_M_MINUS_LOWER:-}
SIGNED_SLACLIP_M_MINUS_UPPER=${SIGNED_SLACLIP_M_MINUS_UPPER:-}
SIGNED_SLACLIP_ALPHA_PLUS_LOWER=${SIGNED_SLACLIP_ALPHA_PLUS_LOWER:-}
SIGNED_SLACLIP_ALPHA_PLUS_UPPER=${SIGNED_SLACLIP_ALPHA_PLUS_UPPER:-}
SIGNED_SLACLIP_ALPHA_MINUS_LOWER=${SIGNED_SLACLIP_ALPHA_MINUS_LOWER:-}
SIGNED_SLACLIP_ALPHA_MINUS_UPPER=${SIGNED_SLACLIP_ALPHA_MINUS_UPPER:-}
SIGNED_SLACLIP_TAIL_PROBABILITY_PLUS_LOWER=${SIGNED_SLACLIP_TAIL_PROBABILITY_PLUS_LOWER:-}
SIGNED_SLACLIP_TAIL_PROBABILITY_PLUS_UPPER=${SIGNED_SLACLIP_TAIL_PROBABILITY_PLUS_UPPER:-}
SIGNED_SLACLIP_TAIL_PROBABILITY_MINUS_LOWER=${SIGNED_SLACLIP_TAIL_PROBABILITY_MINUS_LOWER:-}
SIGNED_SLACLIP_TAIL_PROBABILITY_MINUS_UPPER=${SIGNED_SLACLIP_TAIL_PROBABILITY_MINUS_UPPER:-}
SIGNED_SLACLIP_CONDITIONAL_EXCESS_PLUS_LOWER=${SIGNED_SLACLIP_CONDITIONAL_EXCESS_PLUS_LOWER:-}
SIGNED_SLACLIP_CONDITIONAL_EXCESS_PLUS_UPPER=${SIGNED_SLACLIP_CONDITIONAL_EXCESS_PLUS_UPPER:-}
SIGNED_SLACLIP_CONDITIONAL_EXCESS_MINUS_LOWER=${SIGNED_SLACLIP_CONDITIONAL_EXCESS_MINUS_LOWER:-}
SIGNED_SLACLIP_CONDITIONAL_EXCESS_MINUS_UPPER=${SIGNED_SLACLIP_CONDITIONAL_EXCESS_MINUS_UPPER:-}
SIGNED_SLACLIP_TAIL_GRID_SIZE=${SIGNED_SLACLIP_TAIL_GRID_SIZE:-5}
SIGNED_SLACLIP_CANDIDATE_GRID=${SIGNED_SLACLIP_CANDIDATE_GRID:-bin_boundaries}
SIGNED_SLACLIP_DENSE_GRID_SIZE=${SIGNED_SLACLIP_DENSE_GRID_SIZE:-161}
SIGNED_SLACLIP_SELECTION_POLICY=${SIGNED_SLACLIP_SELECTION_POLICY:-minimax_regret}
SIGNED_SLACLIP_EPSILON=${SIGNED_SLACLIP_EPSILON:-0.1}
SIGNED_SLACLIP_RELATIVE_EPSILON=${SIGNED_SLACLIP_RELATIVE_EPSILON:-true}
SIGNED_SLACLIP_TAIL_PRIOR_WEIGHTS=${SIGNED_SLACLIP_TAIL_PRIOR_WEIGHTS:-}
SIGNED_SLACLIP_EMA_RATE=${SIGNED_SLACLIP_EMA_RATE:-0.2}
SIGNED_SLACLIP_MIN_C=${SIGNED_SLACLIP_MIN_C:-$SLACLIP_C_MIN}
SIGNED_SLACLIP_MAX_C=${SIGNED_SLACLIP_MAX_C:-$SLACLIP_C_MAX}
SIGNED_SLACLIP_MAX_RELATIVE_CHANGE=${SIGNED_SLACLIP_MAX_RELATIVE_CHANGE-0.25}
SIGNED_SLACLIP_EXPAND_IF_CENSORED=${SIGNED_SLACLIP_EXPAND_IF_CENSORED:-false}
SIGNED_SLACLIP_EXPANSION_FACTOR=${SIGNED_SLACLIP_EXPANSION_FACTOR:-1.25}
SIGNED_SLACLIP_EXPANSION_PATIENCE=${SIGNED_SLACLIP_EXPANSION_PATIENCE:-2}
SIGNED_SLACLIP_ORACLE_DEBUG=${SIGNED_SLACLIP_ORACLE_DEBUG:-false}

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
ORACLE_MSE_TRAINING_CONTROLLER=${ORACLE_MSE_TRAINING_CONTROLLER:-false}
ORACLE_MSE_EVERY_STEP_ENABLED=${ORACLE_MSE_EVERY_STEP_ENABLED:-false}
ORACLE_MSE_EVERY_STEP_NOISE_PAIRS=${ORACLE_MSE_EVERY_STEP_NOISE_PAIRS:-1}
ORACLE_MSE_EVERY_STEP_PROBE_BATCHES=${ORACLE_MSE_EVERY_STEP_PROBE_BATCHES:-1}
ORACLE_MSE_EVERY_STEP_PROBE_POLICY=${ORACLE_MSE_EVERY_STEP_PROBE_POLICY:-rotating}
ORACLE_MSE_COMPARISON_MULTIPLIERS=${ORACLE_MSE_COMPARISON_MULTIPLIERS:-0.25,0.5,1,1.5,2}
ORACLE_MSE_ABSOLUTE_THRESHOLDS=${ORACLE_MSE_ABSOLUTE_THRESHOLDS:-}
ORACLE_MSE_EVERY_STEP_COMPARISON_MULTIPLIERS=${ORACLE_MSE_EVERY_STEP_COMPARISON_MULTIPLIERS:-}
ORACLE_MSE_EVERY_STEP_ABSOLUTE_THRESHOLDS=${ORACLE_MSE_EVERY_STEP_ABSOLUTE_THRESHOLDS:-}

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
SIGNED_TAG=sgn${SIGNED_SLACLIP_ENABLED}-sk${SIGNED_SLACLIP_NUM_BINS}-ctrl${SIGNED_SLACLIP_CONTROLLER_ENABLED}-${SIGNED_SLACLIP_SELECTION_POLICY}
TAG=${TAG:-${METHOD}-${MODE}-n${N}-steps${STEPS}-q${DP_SAMPLE_RATE}-b${BATCH_TAG}-lr${LR}-zoeps${EPS}-seed${SEED}-eps${DP_EPS}-delta${DP_DELTA}-adj${ADJACENCY}-c0${DP_CLIP}-bins${BINS_TAG}-${SIGNED_TAG}-octrl${ORACLE_MSE_TRAINING_CONTROLLER}-oevery${ORACLE_MSE_EVERY_STEP_ENABLED}-eta${SLACLIP_ETA}-beta${SLACLIP_BETA}-cmin${SLACLIP_C_MIN}-cmax${SLACLIP_C_MAX}-rdir${RANDOM_DIRECTION_SEED}-sampler${SAMPLER_SEED}-rng${PRIVACY_RNG_MODE}-dnoise${DP_NOISE_SEED:-none}-log${LOGGING_MODE}-hist${DIAGNOSTIC_HIST_BINS}}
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
    --signed_slaclip_num_bins "$SIGNED_SLACLIP_NUM_BINS"
    --signed_slaclip_cdf_projection "$SIGNED_SLACLIP_CDF_PROJECTION"
    --signed_slaclip_update_frequency "$SIGNED_SLACLIP_UPDATE_FREQUENCY"
    --signed_slaclip_warmup_steps "$SIGNED_SLACLIP_WARMUP_STEPS"
    --signed_slaclip_tail_mode "$SIGNED_SLACLIP_TAIL_MODE"
    --signed_slaclip_tail_grid_size "$SIGNED_SLACLIP_TAIL_GRID_SIZE"
    --signed_slaclip_candidate_grid "$SIGNED_SLACLIP_CANDIDATE_GRID"
    --signed_slaclip_dense_grid_size "$SIGNED_SLACLIP_DENSE_GRID_SIZE"
    --signed_slaclip_selection_policy "$SIGNED_SLACLIP_SELECTION_POLICY"
    --signed_slaclip_epsilon "$SIGNED_SLACLIP_EPSILON"
    --signed_slaclip_relative_epsilon "$SIGNED_SLACLIP_RELATIVE_EPSILON"
    --signed_slaclip_ema_rate "$SIGNED_SLACLIP_EMA_RATE"
    --signed_slaclip_min_c "$SIGNED_SLACLIP_MIN_C"
    --signed_slaclip_max_c "$SIGNED_SLACLIP_MAX_C"
    --signed_slaclip_expansion_factor "$SIGNED_SLACLIP_EXPANSION_FACTOR"
    --signed_slaclip_expansion_patience "$SIGNED_SLACLIP_EXPANSION_PATIENCE"
)
if [[ -n "$SIGNED_SLACLIP_MAX_RELATIVE_CHANGE" ]]; then
    PRIVACY_ARGS+=(--signed_slaclip_max_relative_change "$SIGNED_SLACLIP_MAX_RELATIVE_CHANGE")
else
    PRIVACY_ARGS+=(--signed_slaclip_max_relative_change -1)
fi
if [[ "$SIGNED_SLACLIP_ENABLED" == "true" ]]; then
    PRIVACY_ARGS+=(--signed_slaclip_enabled)
fi
if [[ "$SIGNED_SLACLIP_CONTROLLER_ENABLED" == "true" ]]; then
    PRIVACY_ARGS+=(--signed_slaclip_controller_enabled)
fi
if [[ "$SIGNED_SLACLIP_EXPAND_IF_CENSORED" == "true" ]]; then
    PRIVACY_ARGS+=(--signed_slaclip_expand_if_censored)
fi
if [[ "$SIGNED_SLACLIP_ORACLE_DEBUG" == "true" ]]; then
    PRIVACY_ARGS+=(--signed_slaclip_oracle_debug)
fi
for SIGNED_BOUND in \
    M_PLUS_LOWER M_PLUS_UPPER M_MINUS_LOWER M_MINUS_UPPER \
    ALPHA_PLUS_LOWER ALPHA_PLUS_UPPER ALPHA_MINUS_LOWER ALPHA_MINUS_UPPER \
    TAIL_PROBABILITY_PLUS_LOWER TAIL_PROBABILITY_PLUS_UPPER \
    TAIL_PROBABILITY_MINUS_LOWER TAIL_PROBABILITY_MINUS_UPPER \
    CONDITIONAL_EXCESS_PLUS_LOWER CONDITIONAL_EXCESS_PLUS_UPPER \
    CONDITIONAL_EXCESS_MINUS_LOWER CONDITIONAL_EXCESS_MINUS_UPPER; do
    SIGNED_VALUE_NAME="SIGNED_SLACLIP_${SIGNED_BOUND}"
    SIGNED_VALUE=${!SIGNED_VALUE_NAME}
    if [[ -n "$SIGNED_VALUE" ]]; then
        SIGNED_ARG=$(printf '%s' "$SIGNED_BOUND" | tr '[:upper:]' '[:lower:]')
        PRIVACY_ARGS+=("--signed_slaclip_${SIGNED_ARG}" "$SIGNED_VALUE")
    fi
done
if [[ -n "$SIGNED_SLACLIP_TAIL_PRIOR_WEIGHTS" ]]; then
    PRIVACY_ARGS+=(--signed_slaclip_tail_prior_weights "$SIGNED_SLACLIP_TAIL_PRIOR_WEIGHTS")
fi
if [[ -n "$EXPECTED_BATCH_SIZE" ]]; then
    PRIVACY_ARGS+=(--expected_batch_size "$EXPECTED_BATCH_SIZE")
fi
if [[ -n "$NUM_SLACK_BINS" ]]; then
    PRIVACY_ARGS+=(--num_slack_bins "$NUM_SLACK_BINS")
fi
if [[ -n "$DP_NOISE_SEED" ]]; then
    PRIVACY_ARGS+=(--dp_noise_seed "$DP_NOISE_SEED")
fi
if [[ -n "$ORACLE_MSE_STEPS" || "$ORACLE_MSE_TRAINING_CONTROLLER" == "true" || "$ORACLE_MSE_EVERY_STEP_ENABLED" == "true" ]]; then
    PRIVACY_ARGS+=(
        --oracle_mse_c_min "$ORACLE_MSE_C_MIN"
        --oracle_mse_primary_reference "$ORACLE_MSE_PRIMARY_REFERENCE"
        --oracle_mse_comparison_multipliers "$ORACLE_MSE_COMPARISON_MULTIPLIERS"
        --oracle_mse_absolute_thresholds "$ORACLE_MSE_ABSOLUTE_THRESHOLDS"
        --oracle_mse_every_step_comparison_multipliers "$ORACLE_MSE_EVERY_STEP_COMPARISON_MULTIPLIERS"
        --oracle_mse_every_step_absolute_thresholds "$ORACLE_MSE_EVERY_STEP_ABSOLUTE_THRESHOLDS"
    )
    if [[ -n "$ORACLE_MSE_C_MAX" ]]; then
        PRIVACY_ARGS+=(--oracle_mse_c_max "$ORACLE_MSE_C_MAX")
    fi
fi
if [[ -n "$ORACLE_MSE_STEPS" ]]; then
    PRIVACY_ARGS+=(
        --oracle_mse_steps "$ORACLE_MSE_STEPS"
        --oracle_mse_noise_pairs "$ORACLE_MSE_NOISE_PAIRS"
        --oracle_mse_seed "$ORACLE_MSE_SEED"
        --oracle_mse_probe_batches "$ORACLE_MSE_PROBE_BATCHES"
        --oracle_mse_save_final "$ORACLE_MSE_SAVE_FINAL"
        --oracle_mse_snapshot_mode "$ORACLE_MSE_SNAPSHOT_MODE"
    )
fi
if [[ "$ORACLE_MSE_TRAINING_CONTROLLER" == "true" ]]; then
    PRIVACY_ARGS+=(--oracle_mse_training_controller)
fi
if [[ "$ORACLE_MSE_EVERY_STEP_ENABLED" == "true" ]]; then
    PRIVACY_ARGS+=(
        --oracle_mse_every_step_enabled
        --oracle_mse_every_step_noise_pairs "$ORACLE_MSE_EVERY_STEP_NOISE_PAIRS"
        --oracle_mse_every_step_probe_batches "$ORACLE_MSE_EVERY_STEP_PROBE_BATCHES"
        --oracle_mse_every_step_probe_policy "$ORACLE_MSE_EVERY_STEP_PROBE_POLICY"
    )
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
