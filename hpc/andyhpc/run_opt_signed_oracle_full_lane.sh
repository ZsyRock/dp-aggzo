#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?usage: run_opt_signed_oracle_full_lane.sh RUN_ROOT LANE TRAIN_SEED DIRECTION_SEED SAMPLER_SEED DP_NOISE_SEED ORACLE_SEED CONFIRMATORY_SEED}
LANE=${2:?missing lane index}
TRAIN_SEED=${3:?missing train seed}
DIRECTION_SEED=${4:?missing direction seed}
SAMPLER_SEED=${5:?missing sampler seed}
DP_NOISE_SEED=${6:?missing DP-noise seed}
ORACLE_SEED=${7:?missing oracle seed}
CONFIRMATORY_SEED=${8:?missing confirmatory seed}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

MODEL_OUTPUT=$RUN_ROOT/model_output
SIGNED_OUTPUT=$RUN_ROOT/signed_oracle_output
ATTEMPT_ROOT=$RUN_ROOT/attempts/${SLURM_JOB_ID:?}
RUNTIME_METRICS=$ATTEMPT_ROOT/runtime_metrics.json
SHARED_STOP_MARKER=${DPAGGZO_SHARED_STOP_MARKER:?batch must export the shared stop marker}
SIGNAL_RELAY_MARKER=$ATTEMPT_ROOT/SIGNAL_RELAY_SENT.json
TRAINER_PID_FILE=$ATTEMPT_ROOT/trainer.pid
RESUME_MODE=${DPAGGZO_RESUME:-0}
install -d -m 700 "$RUN_ROOT" "$ATTEMPT_ROOT"

publish_lane_analysis() {
    local analysis_output=$RUN_ROOT/signed_oracle_analysis
    if [[ -e "$analysis_output" ]]; then
        if [[ -f "$analysis_output/analysis_summary.json" ]]; then
            return 0
        fi
        echo "Refusing to overwrite an incomplete analysis directory: $analysis_output" >&2
        return 2
    fi
    local -a state_dirs
    mapfile -t state_dirs < <(
        find "$SIGNED_OUTPUT/oracle_checkpoints" -mindepth 1 -maxdepth 1 \
            -type d -name 'state-step-*-signed-*' -print | sort
    )
    if ((${#state_dirs[@]} == 0)); then
        echo "No completed Signed-oracle state directories were produced" >&2
        return 1
    fi
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" scripts/analyze_signed_oracle_feasibility.py \
            "${state_dirs[@]}" --output-dir "$analysis_output" --plots
    )
    [[ -f "$analysis_output/analysis_summary.json" ]] || {
        echo "Signed-oracle analyzer did not publish analysis_summary.json" >&2
        return 1
    }
}

mark_lane_complete() {
    printf 'completed_utc=%s lane=%s train_seed=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$LANE" "$TRAIN_SEED" \
        >"$RUN_ROOT/LANE_COMPLETE"
    chmod 600 "$RUN_ROOT/LANE_COMPLETE"
    chmod -R go-rwx "$RUN_ROOT"
}

if [[ "$RESUME_MODE" == 0 ]]; then
    for target in "$MODEL_OUTPUT" "$SIGNED_OUTPUT" "$RUN_ROOT/final_metrics.json"; do
        if [[ -e "$target" ]]; then
            echo "Refusing to overwrite a fresh full-oracle lane artifact: $target" >&2
            exit 2
        fi
    done
else
    if [[ -f "$RUN_ROOT/LANE_COMPLETE" && -f "$RUN_ROOT/final_metrics.json" ]]; then
        printf 'lane=%s already complete; resume attempt has nothing to do\n' "$LANE"
        exit 0
    fi
    if [[ ! -d "$MODEL_OUTPUT" ]]; then
        echo "Resume requested but model output is absent: $MODEL_OUTPUT" >&2
        exit 2
    fi
    if [[ -f "$RUN_ROOT/final_metrics.json" ]]; then
        # Training finished in an earlier allocation but post-run plotting did
        # not.  Resume analysis only; never rerun or overwrite the trajectory.
        publish_lane_analysis
        mark_lane_complete
        exit 0
    fi
fi
if [[ -e "$RUNTIME_METRICS" ]]; then
    echo "Attempt-specific runtime metrics already exist: $RUNTIME_METRICS" >&2
    exit 2
fi

TRAINING_STEPS=${SIGNED_ORACLE_TRAINING_STEPS:-1000}
ORACLE_STEPS=${SIGNED_ORACLE_STEPS:-0,100,500,900,999}
C_MULTIPLIERS=${SIGNED_ORACLE_C_MULTIPLIERS:-0.125,0.16666666666666666,0.25,0.3333333333333333,0.5,0.6666666666666666,1,1.5,2,3,4,6,8}
LOSS_C_MULTIPLIERS=${SIGNED_ORACLE_LOSS_C_MULTIPLIERS:-0.0625,0.125,0.16666666666666666,0.25,0.3333333333333333,0.5,0.6666666666666666,1,1.5,2,3,4,6,8}
ETA_MULTIPLIERS=${SIGNED_ORACLE_ETA_MULTIPLIERS:-0.0625,0.125,0.25,0.5,1,2,4,8,16}
NOISE_REPEATS=${SIGNED_ORACLE_NUM_NOISE_REPEATS:-200}
PROBE_BATCHES=${SIGNED_ORACLE_EVAL_NUM_BATCHES:-1}
CONFIRMATORY_REPEATS=${SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS:-400}
CONFIRMATORY_PROBE_BATCHES=${SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES:-4}
STEP_MODE=${SIGNED_ORACLE_STEP_MODE:-plain_directional_step}
NUM_BINS=${SIGNED_ORACLE_NUM_BINS:-40}
RELEASE_REPEATS=${SIGNED_ORACLE_SIGNED_RELEASE_REPEATS:-1000}
FD_RADII=${SIGNED_ORACLE_FINITE_DIFFERENCE_RADII:-1e-5,3e-5,1e-4}
OBSERVATION_SENSITIVITY=${SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS:-1,4}
SAVE_STEPS=${SIGNED_ORACLE_SAVE_STEPS:-100}
SAVE_TOTAL_LIMIT=${SIGNED_ORACLE_SAVE_TOTAL_LIMIT:-12}
EVAL_STEPS=${SIGNED_ORACLE_EVAL_STEPS:-100}

export DPAGGZO_CUDA_METRICS_FILE=$RUNTIME_METRICS
export DPAGGZO_SHARED_STOP_MARKER=$SHARED_STOP_MARKER
export DPAGGZO_SIGNAL_RELAY_MARKER=$SIGNAL_RELAY_MARKER
export DPAGGZO_TRAINER_PID_FILE=$TRAINER_PID_FILE
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

publish_local_stop_request() {
    # Normal wall-time delivery targets only the batch shell.  This trap is a
    # fault-tolerant fallback for an explicit signal sent directly to a lane;
    # mkdir is the same atomic, idempotent publication primitive.
    if mkdir -m 700 "$SHARED_STOP_MARKER" 2>/dev/null; then
        printf 'lane_fallback_utc=%s lane=%s job=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$LANE" "$SLURM_JOB_ID" \
            >"$SHARED_STOP_MARKER/lane-fallback.txt"
        chmod 600 "$SHARED_STOP_MARKER/lane-fallback.txt"
    fi
}
trap publish_local_stop_request USR1 TERM INT

cd "$DPAGGZO_REPO"
set +e
MODEL="$DPAGGZO_OPT_MODEL_ROOT" \
TASK=SQuAD \
MODE=ft \
LR=2e-6 \
EPS=1e-3 \
SEED="$TRAIN_SEED" \
TRAIN=1000 \
DEV=500 \
EVAL=1000 \
STEPS="$TRAINING_STEPS" \
EVAL_STEPS="$EVAL_STEPS" \
DP_EPS=2 \
DP_DELTA=1e-5 \
DP_CLIP=10 \
DP_SAMPLE_RATE=0.064 \
EXPECTED_BATCH_SIZE= \
N=1 \
METHOD=baseline \
RANDOM_DIRECTION_SEED="$DIRECTION_SEED" \
SAMPLER_SEED="$SAMPLER_SEED" \
DP_NOISE_SEED="$DP_NOISE_SEED" \
PRIVACY_RNG_MODE=reproducible_non_private \
LOGGING_MODE=diagnostic_non_private \
DIAGNOSTIC_HIST_BINS=32 \
SIGNED_SLACLIP_ENABLED=false \
SIGNED_SLACLIP_CONTROLLER_ENABLED=false \
SIGNED_SLACLIP_ORACLE_DEBUG=false \
ORACLE_MSE_STEPS= \
ORACLE_MSE_TRAINING_CONTROLLER=false \
ORACLE_MSE_EVERY_STEP_ENABLED=false \
SIGNED_ORACLE_ENABLED=true \
SIGNED_ORACLE_STEPS="$ORACLE_STEPS" \
SIGNED_ORACLE_CHECKPOINT_FRACTIONS= \
SIGNED_ORACLE_C_MULTIPLIERS="$C_MULTIPLIERS" \
SIGNED_ORACLE_LOSS_C_MULTIPLIERS="$LOSS_C_MULTIPLIERS" \
SIGNED_ORACLE_ETA_MULTIPLIERS="$ETA_MULTIPLIERS" \
SIGNED_ORACLE_NUM_NOISE_REPEATS="$NOISE_REPEATS" \
SIGNED_ORACLE_EVAL_NUM_BATCHES="$PROBE_BATCHES" \
SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS="$CONFIRMATORY_REPEATS" \
SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES="$CONFIRMATORY_PROBE_BATCHES" \
SIGNED_ORACLE_CONFIRMATORY_SEED="$CONFIRMATORY_SEED" \
SIGNED_ORACLE_STEP_MODE="$STEP_MODE" \
SIGNED_ORACLE_NUM_BINS="$NUM_BINS" \
SIGNED_ORACLE_SIGNED_RELEASE_REPEATS="$RELEASE_REPEATS" \
SIGNED_ORACLE_FINITE_DIFFERENCE_RADII="$FD_RADII" \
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
SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS="$OBSERVATION_SENSITIVITY" \
TAG="opt-k1-c10-signed-oracle-full-lane${LANE}-seed${TRAIN_SEED}" \
OUTPUT_DIR="$MODEL_OUTPUT" \
RESULT_FILE="$RUN_ROOT/final_metrics.json" \
PYTHON_BIN="$SCRIPT_DIR/python_with_cuda_metrics.sh" \
bash opt/examples/dpaggzo.sh \
    --save_on_interrupt \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT" &
TRAIN_SHELL_PID=$!
while true; do
    wait "$TRAIN_SHELL_PID"
    TRAINING_RC=$?
    # A fallback lane signal can interrupt Bash's wait while the in-process
    # wrapper continues checkpointing.  Reap only after the child exits.
    if kill -0 "$TRAIN_SHELL_PID" 2>/dev/null; then
        continue
    fi
    break
done
set -e
trap - USR1 TERM INT

STOP_REQUESTED=0
if [[ -d "$SHARED_STOP_MARKER" ]]; then
    STOP_REQUESTED=1
fi

printf '{"attempt_job_id":"%s","finished_utc":"%s","lane":%s,"resume":%s,"signal_requested":%s,"training_exit_code":%s}\n' \
    "$SLURM_JOB_ID" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$LANE" \
    "$RESUME_MODE" "$STOP_REQUESTED" "$TRAINING_RC" \
    >>"$RUN_ROOT/attempt_history.jsonl"
chmod 600 "$RUN_ROOT/attempt_history.jsonl"

if ((STOP_REQUESTED)); then
    if [[ -f "$RUN_ROOT/final_metrics.json" ]]; then
        publish_lane_analysis
        mark_lane_complete
        exit 0
    fi
    if [[ ! -f "$SIGNAL_RELAY_MARKER" ]]; then
        echo "Shared stop was requested but the wrapper did not record a USR1 relay" >&2
        exit 1
    fi
    printf 'graceful checkpoint requested; resume this OUTPUT_ROOT in a new allocation\n' \
        >"$ATTEMPT_ROOT/RESUME_REQUIRED"
    chmod 600 "$ATTEMPT_ROOT/RESUME_REQUIRED"
    exit 75
fi
if ((TRAINING_RC != 0)); then
    exit "$TRAINING_RC"
fi
if [[ ! -f "$RUN_ROOT/final_metrics.json" ]]; then
    echo "Training returned success without final metrics" >&2
    exit 1
fi
publish_lane_analysis
mark_lane_complete
