#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR/.."

# Public random directions, data sampling, and private-update noise use separate RNG controls.
# HF_ENDPOINT=https://hf-mirror.com CUDA_VISIBLE_DEVICES=0 DPZERO_PRIVACY_EPS=6 DP_SAMPLE_RATE=0.0625 STEP=1000 SEED=42 NUM_DIRECTION=64 RANDOM_DIRECTION_SEED=100 LR=4e-5 DPZERO_THRESHOLD=15  TASK="RTE" bash examples/dpaggzo.sh

TASK=${TASK:-SST-2}
NUM_SHOTS=${NUM_SHOTS:-${K:-512}}
SEED=${SEED:-42}
BS=${BS:-64}
LR=${LR:-1e-6}
EPS=${EPS:-1e-3}
WD=${WD:-0}
STEP=${STEP:-1000}
EVAL_STEP=${EVAL_STEP:-100}
MODEL=${MODEL:-roberta-large}

DPZERO_THRESHOLD=${DPZERO_THRESHOLD:-200.0}
DPZERO_PRIVACY_EPS=${DPZERO_PRIVACY_EPS:-6.0} # -1 means non-DP, clipping threshold is then set to inf and no noise is injected
DPZERO_PRIVACY_DELTA=${DPZERO_PRIVACY_DELTA:-1e-5}
DP_SAMPLE_RATE=${DP_SAMPLE_RATE:-0.0416}
# 0.0416 for MNLI for expected BS=64
# 0.062 for SST-2 for expected BS=64
NUM_DIRECTION=${NUM_DIRECTION:-64} # number of random directions
RANDOM_DIRECTION_SEED=${RANDOM_DIRECTION_SEED:--1} # public random directions only
SAMPLER_SEED=${SAMPLER_SEED:-} # empty => unpersisted system entropy in formal runs

METHOD=${METHOD:-baseline}
EXPECTED_BATCH_SIZE=${EXPECTED_BATCH_SIZE:-}
PRIVACY_RNG_MODE=${PRIVACY_RNG_MODE:-system}
ADJACENCY=${ADJACENCY:-add_remove}
DP_NOISE_SEED=${DP_NOISE_SEED:-}
LOGGING_MODE=${LOGGING_MODE:-dp_safe}
DIAGNOSTIC_HIST_BINS=${DIAGNOSTIC_HIST_BINS:-32}
NUM_SLACK_BINS=${NUM_SLACK_BINS:-}
SLACLIP_ETA=${SLACLIP_ETA:-0.2}
SLACLIP_BETA=${SLACLIP_BETA:-0.5}
SLACLIP_C_MIN=${SLACLIP_C_MIN:-1e-6}
SLACLIP_C_MAX=${SLACLIP_C_MAX:-1e12}

if [[ "$METHOD" != "baseline" && "$METHOD" != "slaclip" ]]; then
    echo "METHOD must be exactly baseline or slaclip" >&2
    exit 2
fi
if [[ "$LOGGING_MODE" == "diagnostic_non_private" ]]; then
    # Analysis artifacts contain exact private training statistics.
    umask 077
fi

# SST-2 sst-5 SNLI MNLI trec RTE

# GR_TAG=seed$SEED-bs$BS-lr$LR-eps$EPS-wd$WD-step$STEP-evalstep$EVAL_STEP
GR_TAG=seed$SEED-lr$LR-eps$EPS-wd$WD-step$STEP-evalstep$EVAL_STEP
EXTRA_TAG=${EXTRA_TAG:-ft-}
TAG=${TAG:-shots${NUM_SHOTS}-dir${NUM_DIRECTION}-${MODEL}-${TASK}-${METHOD}-eps${DPZERO_PRIVACY_EPS}-delta${DPZERO_PRIVACY_DELTA}-q${DP_SAMPLE_RATE}-c0${DPZERO_THRESHOLD}-seed${SEED}-${EXTRA_TAG}}
echo "Grid search tag: $GR_TAG"
echo "Tag: $TAG"

METHOD_ARGS=(
    --method "$METHOD"
    --privacy_rng_mode "$PRIVACY_RNG_MODE"
    --adjacency "$ADJACENCY"
    --logging_mode "$LOGGING_MODE"
    --diagnostic_hist_bins "$DIAGNOSTIC_HIST_BINS"
    --slaclip_eta "$SLACLIP_ETA"
    --slaclip_beta "$SLACLIP_BETA"
    --slaclip_c_min "$SLACLIP_C_MIN"
    --slaclip_c_max "$SLACLIP_C_MAX"
)
if [[ -n "$NUM_SLACK_BINS" ]]; then
    METHOD_ARGS+=(--num_slack_bins "$NUM_SLACK_BINS")
fi
if [[ -n "$EXPECTED_BATCH_SIZE" ]]; then
    METHOD_ARGS+=(--expected_batch_size "$EXPECTED_BATCH_SIZE")
fi
if [[ -n "$DP_NOISE_SEED" ]]; then
    METHOD_ARGS+=(--dp_noise_seed "$DP_NOISE_SEED")
fi
if [[ -n "$SAMPLER_SEED" ]]; then
    METHOD_ARGS+=(--sampler_seed "$SAMPLER_SEED")
fi

TYPE=prompt GRID_TAG=$GR_TAG TAG=$TAG STEPS=$STEP TASK=$TASK SEED=$SEED MODEL=$MODEL K=$NUM_SHOTS \
    bash examples/run_fewshot_aggzo.sh \
    --per_device_train_batch_size $BS \
    --learning_rate $LR \
    --eval_steps $EVAL_STEP \
    --weight_decay $WD \
    --zero_order_eps $EPS \
    --zero_order_optim \
    --lr_scheduler_type "constant" \
    --optimizer "sgd" \
    --efficient_zero_order \
    --dpzero \
    --dpzero_clip_threshold $DPZERO_THRESHOLD \
    --dp_epsilon $DPZERO_PRIVACY_EPS \
    --dp_delta $DPZERO_PRIVACY_DELTA \
    --dp_sample_rate $DP_SAMPLE_RATE \
    --num_directions $NUM_DIRECTION \
    --random_direction_seed $RANDOM_DIRECTION_SEED \
    "${METHOD_ARGS[@]}" \
    "$@"
