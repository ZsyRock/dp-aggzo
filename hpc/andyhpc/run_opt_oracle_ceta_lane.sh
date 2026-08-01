#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?usage: run_opt_oracle_ceta_lane.sh RUN_ROOT CETA_MODE TRAIN_SEED DIRECTION_SEED SAMPLER_SEED DP_NOISE_SEED ORACLE_SEED}
CETA_MODE=${2:?missing oracle_ceta_mode}
TRAIN_SEED=${3:?missing train seed}
DIRECTION_SEED=${4:?missing direction seed}
SAMPLER_SEED=${5:?missing sampler seed}
DP_NOISE_SEED=${6:?missing DP-noise seed}
ORACLE_SEED=${7:?missing oracle seed}

case "$CETA_MODE" in
    fixed) POLICY=fixed_dpzo ;;
    joint) POLICY=raw_loss_surrogate_lag_one_rolling ;;
    c_only) POLICY=raw_loss_surrogate_lag_one_c_only ;;
    *) echo "CETA_MODE must be fixed, joint, or c_only" >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

: "${SLURM_JOB_ID:?this runner must execute inside Slurm}"
: "${DPAGGZO_SHARED_STOP_MARKER:?batch must export shared stop marker}"

MODEL_OUTPUT=$RUN_ROOT/model_output
SIGNED_OUTPUT=$RUN_ROOT/signed_oracle_output
ATTEMPT_ROOT=$RUN_ROOT/attempts/$SLURM_JOB_ID
RUNTIME_METRICS=$ATTEMPT_ROOT/runtime_metrics.json
SIGNAL_RELAY_MARKER=$ATTEMPT_ROOT/SIGNAL_RELAY_SENT.json
TRAINER_PID_FILE=$ATTEMPT_ROOT/trainer.pid
RESUME_MODE=${DPAGGZO_RESUME:-0}
install -d -m 700 "$RUN_ROOT" "$ATTEMPT_ROOT"

ACCOUNTING_HORIZON=${ORACLE_CETA_ACCOUNTING_HORIZON:-1000}
PILOT_STEPS=${ORACLE_CETA_PILOT_STEPS:-30}
SNAPSHOT_STEPS=${ORACLE_CETA_SNAPSHOT_STEPS:-0,5,10,20,29}
CANDIDATE_MULTIPLIERS=${ORACLE_CETA_CANDIDATE_MULTIPLIERS:-0.25,0.375,0.5,0.625,0.75,0.875,1,1.25,1.5,2,3,4}
ABSOLUTE_CANDIDATES=${ORACLE_CETA_ABSOLUTE_CANDIDATES:-}
SURFACE_C_MULTIPLIERS=${ORACLE_CETA_SURFACE_C_MULTIPLIERS:-0.25,0.5,0.75,1,1.5,2,4}
SURFACE_ETA_MULTIPLIERS=${ORACLE_CETA_SURFACE_ETA_MULTIPLIERS:-0,0.25,0.5,0.75,1,1.5,2,4}
INITIAL_C=${ORACLE_CETA_INITIAL_C:-10}
INITIAL_ETA=${ORACLE_CETA_INITIAL_ETA:-2e-6}
NUM_BINS=${ORACLE_CETA_NUM_BINS:-40}
C_MIN=${ORACLE_CETA_C_MIN:-0.25}
C_MAX=${ORACLE_CETA_C_MAX:-40}
ETA_MIN=${ORACLE_CETA_ETA_MIN:-0}
ETA_MAX=${ORACLE_CETA_ETA_MAX:-1e-4}
C_EMA_RATE=${ORACLE_CETA_C_EMA_RATE:-0.5}
ETA_EMA_RATE=${ORACLE_CETA_ETA_EMA_RATE:-0.5}
MAX_C_CHANGE=${ORACLE_CETA_MAX_C_RELATIVE_CHANGE:-0.25}
MAX_ETA_CHANGE=${ORACLE_CETA_MAX_ETA_RELATIVE_CHANGE:-1}
WEAK_SIGNAL_TOLERANCE=${ORACLE_CETA_WEAK_SIGNAL_TOLERANCE:-1e-12}
VISIBLE_ONLY_LIVE=${ORACLE_CETA_VISIBLE_ONLY_LIVE:-0}
EVAL_STEPS=${ORACLE_CETA_EVAL_STEPS:-10}
SAVE_STEPS=${ORACLE_CETA_SAVE_STEPS:-10}
SAVE_TOTAL_LIMIT=${ORACLE_CETA_SAVE_TOTAL_LIMIT:-8}
if ((SAVE_STEPS % EVAL_STEPS != 0)); then
    echo "ORACLE_CETA_SAVE_STEPS must be a multiple of ORACLE_CETA_EVAL_STEPS" >&2
    exit 2
fi
case "${VISIBLE_ONLY_LIVE,,}" in
    1|true|yes|on) VISIBLE_ONLY_LIVE_BOOL=true ;;
    0|false|no|off) VISIBLE_ONLY_LIVE_BOOL=false ;;
    *) echo "ORACLE_CETA_VISIBLE_ONLY_LIVE must be boolean" >&2; exit 2 ;;
esac

IFS=',' read -r -a EXPECTED_SNAPSHOT_STEPS <<<"$SNAPSHOT_STEPS"
mark_complete() {
    [[ -f "$RUN_ROOT/final_metrics.json" ]] || {
        echo "Cannot complete $POLICY without final_metrics.json" >&2
        return 1
    }
    [[ -s "$MODEL_OUTPUT/privacy_events.jsonl" ]] || {
        echo "Cannot complete $POLICY without privacy_events.jsonl" >&2
        return 1
    }
    local state_step match_count
    for state_step in "${EXPECTED_SNAPSHOT_STEPS[@]}"; do
        match_count=0
        while IFS= read -r state_dir; do
            [[ -f "$state_dir/COMPLETE" ]] || continue
            ((match_count += 1))
        done < <(
            find "$SIGNED_OUTPUT/oracle_checkpoints" \
                -mindepth 1 -maxdepth 1 -type d \
                -name "state-step-$(printf '%06d' "$state_step")-signed-*" \
                -print 2>/dev/null
        )
        if ((match_count != 1)); then
            echo "Expected one COMPLETE Signed snapshot at state $state_step, found $match_count" >&2
            return 1
        fi
    done
    printf 'completed_utc=%s mode=%s policy=%s job=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CETA_MODE" "$POLICY" \
        "$SLURM_JOB_ID" >"$RUN_ROOT/LANE_COMPLETE"
    chmod 600 "$RUN_ROOT/LANE_COMPLETE"
    chmod -R go-rwx "$RUN_ROOT"
}

if [[ "$RESUME_MODE" == 0 ]]; then
    for path in "$MODEL_OUTPUT" "$SIGNED_OUTPUT" \
        "$RUN_ROOT/final_metrics.json" "$RUN_ROOT/LANE_COMPLETE"; do
        if [[ -e "$path" ]]; then
            echo "Refusing to overwrite fresh lane artifact: $path" >&2
            exit 2
        fi
    done
else
    if [[ -f "$RUN_ROOT/LANE_COMPLETE" ]]; then
        printf 'mode=%s policy=%s already complete; skipping on resume\n' \
            "$CETA_MODE" "$POLICY"
        exit 0
    fi
    if [[ -f "$RUN_ROOT/final_metrics.json" ]]; then
        mark_complete
        exit 0
    fi
    [[ -d "$MODEL_OUTPUT" ]] || {
        echo "Resume requested but model output is absent: $MODEL_OUTPUT" >&2
        exit 2
    }
fi
[[ ! -e "$RUNTIME_METRICS" ]] || {
    echo "Attempt runtime metrics already exist: $RUNTIME_METRICS" >&2
    exit 2
}

export DPAGGZO_CUDA_METRICS_FILE=$RUNTIME_METRICS
export DPAGGZO_SIGNAL_RELAY_MARKER=$SIGNAL_RELAY_MARKER
export DPAGGZO_TRAINER_PID_FILE=$TRAINER_PID_FILE
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

publish_local_stop_request() {
    if mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null; then
        printf 'lane_fallback_utc=%s mode=%s policy=%s job=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CETA_MODE" "$POLICY" \
            "$SLURM_JOB_ID" >"$DPAGGZO_SHARED_STOP_MARKER/lane-fallback.txt"
        chmod 600 "$DPAGGZO_SHARED_STOP_MARKER/lane-fallback.txt"
    fi
}
trap publish_local_stop_request USR1 TERM INT

cd "$DPAGGZO_REPO"
set +e
MODEL="$DPAGGZO_OPT_MODEL_ROOT" \
TASK=SQuAD \
MODE=ft \
LR="$INITIAL_ETA" \
EPS=1e-3 \
SEED="$TRAIN_SEED" \
TRAIN=1000 \
DEV=500 \
EVAL=1000 \
STEPS="$PILOT_STEPS" \
EVAL_STEPS="$EVAL_STEPS" \
DP_EPS=2 \
DP_DELTA=1e-5 \
DP_CLIP="$INITIAL_C" \
DP_SAMPLE_RATE=0.064 \
EXPECTED_BATCH_SIZE= \
DP_ACCOUNTING_HORIZON_STEPS="$ACCOUNTING_HORIZON" \
N=1 \
METHOD=slaclip \
RANDOM_DIRECTION_SEED="$DIRECTION_SEED" \
SAMPLER_SEED="$SAMPLER_SEED" \
DP_NOISE_SEED="$DP_NOISE_SEED" \
PRIVACY_RNG_MODE=reproducible_non_private \
LOGGING_MODE=diagnostic_non_private \
DIAGNOSTIC_HIST_BINS=32 \
SIGNED_SLACLIP_ENABLED=true \
SIGNED_SLACLIP_NUM_BINS="$NUM_BINS" \
SIGNED_SLACLIP_CONTROLLER_ENABLED=false \
SIGNED_SLACLIP_ORACLE_DEBUG=true \
SIGNED_ORACLE_ENABLED=true \
SIGNED_ORACLE_STEPS="$SNAPSHOT_STEPS" \
SIGNED_ORACLE_CHECKPOINT_FRACTIONS= \
SIGNED_ORACLE_C_MULTIPLIERS="$SURFACE_C_MULTIPLIERS" \
SIGNED_ORACLE_LOSS_C_MULTIPLIERS="$SURFACE_C_MULTIPLIERS" \
SIGNED_ORACLE_ETA_MULTIPLIERS="$SURFACE_ETA_MULTIPLIERS" \
SIGNED_ORACLE_NUM_NOISE_REPEATS=8 \
SIGNED_ORACLE_EVAL_NUM_BATCHES=1 \
SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS=16 \
SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES=2 \
SIGNED_ORACLE_CONFIRMATORY_SEED="$((ORACLE_SEED + 1))" \
SIGNED_ORACLE_STEP_MODE=plain_directional_step \
SIGNED_ORACLE_NUM_BINS="$NUM_BINS" \
SIGNED_ORACLE_SIGNED_RELEASE_REPEATS=128 \
SIGNED_ORACLE_FINITE_DIFFERENCE_RADII=1e-5,3e-5,1e-4 \
SIGNED_ORACLE_USE_PAIRED_NOISE=true \
SIGNED_ORACLE_USE_ANTITHETIC_NOISE=true \
SIGNED_ORACLE_COMPUTE_QUADRATIC_FIT=true \
SIGNED_ORACLE_SIMULATE_NOISELESS_BINS=true \
SIGNED_ORACLE_SIMULATE_NOISY_RELEASE=true \
SIGNED_ORACLE_COMPUTE_IID_PROXY=true \
SIGNED_ORACLE_OUTPUT_DIR="$SIGNED_OUTPUT" \
SIGNED_ORACLE_SAVE_RAW_SCALES=true \
SIGNED_ORACLE_SEED="$ORACLE_SEED" \
SIGNED_ORACLE_CDF_PROJECTION=true \
SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS=1,4 \
ORACLE_MSE_STEPS= \
ORACLE_MSE_TRAINING_CONTROLLER=false \
ORACLE_MSE_EVERY_STEP_ENABLED=false \
ORACLE_CETA_ENABLED=true \
ORACLE_CETA_MODE="$CETA_MODE" \
ORACLE_CETA_CANDIDATE_MULTIPLIERS="$CANDIDATE_MULTIPLIERS" \
ORACLE_CETA_ABSOLUTE_CANDIDATES="$ABSOLUTE_CANDIDATES" \
ORACLE_CETA_NUM_BINS="$NUM_BINS" \
ORACLE_CETA_C_MIN="$C_MIN" \
ORACLE_CETA_C_MAX="$C_MAX" \
ORACLE_CETA_ETA_MIN="$ETA_MIN" \
ORACLE_CETA_ETA_MAX="$ETA_MAX" \
ORACLE_CETA_C_EMA_RATE="$C_EMA_RATE" \
ORACLE_CETA_ETA_EMA_RATE="$ETA_EMA_RATE" \
ORACLE_CETA_C_MAX_RELATIVE_CHANGE="$MAX_C_CHANGE" \
ORACLE_CETA_ETA_MAX_RELATIVE_CHANGE="$MAX_ETA_CHANGE" \
ORACLE_CETA_WEAK_SIGNAL_TOLERANCE="$WEAK_SIGNAL_TOLERANCE" \
ORACLE_CETA_VISIBLE_ONLY_LIVE="$VISIBLE_ONLY_LIVE_BOOL" \
ORACLE_CETA_SAVE_RAW_SCALES=true \
TAG="opt-k1-ceta-${CETA_MODE}-seed${TRAIN_SEED}" \
OUTPUT_DIR="$MODEL_OUTPUT" \
RESULT_FILE="$RUN_ROOT/final_metrics.json" \
PYTHON_BIN="$SCRIPT_DIR/python_with_cuda_metrics.sh" \
bash opt/examples/dpaggzo.sh \
    --save_on_interrupt \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT"
TRAINING_RC=$?
set -e
trap - USR1 TERM INT

STOP_REQUESTED=0
[[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || STOP_REQUESTED=1
printf '{"attempt_job_id":"%s","finished_utc":"%s","mode":"%s","policy":"%s","resume":%s,"signal_requested":%s,"training_exit_code":%s}\n' \
    "$SLURM_JOB_ID" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    "$CETA_MODE" "$POLICY" "$RESUME_MODE" "$STOP_REQUESTED" "$TRAINING_RC" \
    >>"$RUN_ROOT/attempt_history.jsonl"
chmod 600 "$RUN_ROOT/attempt_history.jsonl"

if ((STOP_REQUESTED)); then
    if [[ -f "$RUN_ROOT/final_metrics.json" ]]; then
        mark_complete
        exit 0
    fi
    [[ -f "$SIGNAL_RELAY_MARKER" ]] || {
        echo "Stop requested but trainer relay was not recorded" >&2
        exit 1
    }
    printf 'resume_required_utc=%s job=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SLURM_JOB_ID" \
        >"$ATTEMPT_ROOT/RESUME_REQUIRED"
    chmod 600 "$ATTEMPT_ROOT/RESUME_REQUIRED"
    exit 75
fi
if ((TRAINING_RC != 0)); then
    exit "$TRAINING_RC"
fi
mark_complete
