#!/usr/bin/env bash
set -euo pipefail
umask 077

RUN_ROOT=${1:?usage: signed-ceta-evidence-run-lane.sh RUN_ROOT PHASE MODE C0 ETA0 STEPS SNAPSHOTS TRAIN_SEED DIRECTION_SEED SAMPLER_SEED DP_NOISE_SEED ORACLE_SEED}
PHASE=${2:?missing phase}
CETA_MODE=${3:?missing C/eta mode}
INITIAL_C=${4:?missing initial C}
INITIAL_ETA=${5:?missing initial eta}
PILOT_STEPS=${6:?missing steps}
SNAPSHOT_STEPS=${7:?missing snapshot steps}
TRAIN_SEED=${8:?missing train seed}
DIRECTION_SEED=${9:?missing direction seed}
SAMPLER_SEED=${10:?missing sampler seed}
DP_NOISE_SEED=${11:?missing DP noise seed}
ORACLE_SEED=${12:?missing oracle seed}

case "$PHASE" in gold|live) ;; *) echo "PHASE must be gold or live" >&2; exit 2 ;; esac
case "$CETA_MODE" in
    fixed|joint|c_only|eta_only) ;;
    *) echo "MODE must be fixed, joint, c_only, or eta_only" >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
: "${SLURM_JOB_ID:?lane must execute inside Slurm}"
: "${DPAGGZO_SHARED_STOP_MARKER:?batch must export a shared stop marker}"

MODEL_OUTPUT=$RUN_ROOT/model_output
SIGNED_OUTPUT=$RUN_ROOT/signed_oracle_output
ATTEMPT_ROOT=$RUN_ROOT/attempts/$SLURM_JOB_ID
RUNTIME_METRICS=$ATTEMPT_ROOT/runtime_metrics.json
SIGNAL_RELAY_MARKER=$ATTEMPT_ROOT/SIGNAL_RELAY_SENT.json
TRAINER_PID_FILE=$ATTEMPT_ROOT/trainer.pid
RESUME_MODE=${DPAGGZO_RESUME:-0}
install -d -m 700 "$RUN_ROOT" "$ATTEMPT_ROOT"

ACCOUNTING_HORIZON=${SIGNED_CETA_EVIDENCE_ACCOUNTING_HORIZON:-1000}
NUM_BINS=${SIGNED_CETA_EVIDENCE_NUM_BINS:-40}
CANDIDATE_MULTIPLIERS=${SIGNED_CETA_EVIDENCE_CANDIDATE_MULTIPLIERS:-0.36787944117144233,0.60653065971263342,0.77880078307140488,1,1.2840254166877414,1.6487212707001282,2.7182818284590451}
SURFACE_C_MULTIPLIERS=${SIGNED_CETA_EVIDENCE_SURFACE_C_MULTIPLIERS:-0.0625,0.125,0.25,0.5,0.8,1,1.25,1.5625,1.6,1.953125,2,2.5,3.2,4,5,8,16,32}
SURFACE_ETA_MULTIPLIERS=${SIGNED_CETA_EVIDENCE_SURFACE_ETA_MULTIPLIERS:-0,0.125,0.25,0.5,1,2,4,8,16,32,64}
C_EMA_RATE=${SIGNED_CETA_EVIDENCE_LIVE_EMA_RATE:-0.1}
ETA_EMA_RATE=${SIGNED_CETA_EVIDENCE_LIVE_EMA_RATE:-0.1}
MAX_C_CHANGE=${SIGNED_CETA_EVIDENCE_LIVE_MAX_C_CHANGE:-0.1}
MAX_ETA_CHANGE=${SIGNED_CETA_EVIDENCE_LIVE_MAX_ETA_CHANGE:-0.25}
TIE_TOLERANCE=${SIGNED_CETA_EVIDENCE_LIVE_TIE_TOLERANCE:-1e-3}
MIN_RELATIVE_IMPROVEMENT=${SIGNED_CETA_EVIDENCE_LIVE_MIN_RELATIVE_IMPROVEMENT:-0.01}
FLAT_OBJECTIVE_TOLERANCE=${SIGNED_CETA_EVIDENCE_LIVE_FLAT_TOLERANCE:-0.01}
WARMUP_STEPS=${SIGNED_CETA_EVIDENCE_LIVE_WARMUP_STEPS:-5}
UPDATE_FREQUENCY=${SIGNED_CETA_EVIDENCE_LIVE_UPDATE_FREQUENCY:-5}
SAVE_STEPS=${SIGNED_CETA_EVIDENCE_SAVE_STEPS:-10}
EVAL_STEPS=${SIGNED_CETA_EVIDENCE_EVAL_STEPS:-10}
SAVE_TOTAL_LIMIT=${SIGNED_CETA_EVIDENCE_SAVE_TOTAL_LIMIT:-16}
COMPUTE_QUADRATIC_FIT=${SIGNED_CETA_EVIDENCE_COMPUTE_QUADRATIC_FIT:-true}
COMPUTE_IID_PROXY=${SIGNED_CETA_EVIDENCE_COMPUTE_IID_PROXY:-true}
OBSERVATION_SENSITIVITY_MULTIPLIERS=${SIGNED_CETA_EVIDENCE_OBSERVATION_SENSITIVITY_MULTIPLIERS:-1,4}
if [[ -v SIGNED_CETA_EVIDENCE_SIMULATE_NOISELESS_BINS ]]; then
    SIGNED_ORACLE_SIMULATE_NOISELESS_BINS=$SIGNED_CETA_EVIDENCE_SIMULATE_NOISELESS_BINS
else
    SIGNED_ORACLE_SIMULATE_NOISELESS_BINS=true
fi
if [[ -v SIGNED_CETA_EVIDENCE_SIMULATE_NOISY_RELEASE ]]; then
    SIGNED_ORACLE_SIMULATE_NOISY_RELEASE=$SIGNED_CETA_EVIDENCE_SIMULATE_NOISY_RELEASE
else
    SIGNED_ORACLE_SIMULATE_NOISY_RELEASE=true
fi
if [[ -v SIGNED_CETA_EVIDENCE_CHECKPOINT_FRACTIONS ]]; then
    SIGNED_ORACLE_CHECKPOINT_FRACTIONS=$SIGNED_CETA_EVIDENCE_CHECKPOINT_FRACTIONS
else
    SIGNED_ORACLE_CHECKPOINT_FRACTIONS=0
fi
if ((SAVE_STEPS % EVAL_STEPS != 0)); then
    echo "save steps must be an integer multiple of eval steps" >&2
    exit 2
fi

if [[ "$PHASE" == gold ]]; then
    LOSS_REPEATS=${SIGNED_CETA_EVIDENCE_GOLD_LOSS_REPEATS:-12}
    CONFIRM_REPEATS=${SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_REPEATS:-24}
    PROBE_BATCHES=${SIGNED_CETA_EVIDENCE_GOLD_PROBE_BATCHES:-2}
    CONFIRM_BATCHES=${SIGNED_CETA_EVIDENCE_GOLD_CONFIRM_BATCHES:-4}
    RELEASE_REPEATS=${SIGNED_CETA_EVIDENCE_GOLD_RELEASE_REPEATS:-512}
else
    LOSS_REPEATS=${SIGNED_CETA_EVIDENCE_LIVE_LOSS_REPEATS:-4}
    CONFIRM_REPEATS=${SIGNED_CETA_EVIDENCE_LIVE_CONFIRM_REPEATS:-8}
    PROBE_BATCHES=${SIGNED_CETA_EVIDENCE_LIVE_PROBE_BATCHES:-1}
    CONFIRM_BATCHES=${SIGNED_CETA_EVIDENCE_LIVE_CONFIRM_BATCHES:-2}
    RELEASE_REPEATS=${SIGNED_CETA_EVIDENCE_LIVE_RELEASE_REPEATS:-128}
fi

IFS=',' read -r -a EXPECTED_SNAPSHOT_STEPS <<<"$SNAPSHOT_STEPS"
mark_complete() {
    [[ -f "$RUN_ROOT/final_metrics.json" ]] || {
        echo "missing final_metrics.json for $RUN_ROOT" >&2
        return 1
    }
    [[ -s "$MODEL_OUTPUT/privacy_events.jsonl" ]] || {
        echo "missing privacy events for $RUN_ROOT" >&2
        return 1
    }
    local step count state_dir report report_count=0 complete_count=0
    local expected_count=${#EXPECTED_SNAPSHOT_STEPS[@]}
    local -a hidden_temporary_snapshots=() reports=()
    mapfile -t hidden_temporary_snapshots < <(
        find "$SIGNED_OUTPUT/oracle_checkpoints" -mindepth 1 -maxdepth 1 \
            -type d -name '.state-step-*.tmp-*' -print 2>/dev/null
    )
    if ((${#hidden_temporary_snapshots[@]})); then
        echo "warning: ignoring ${#hidden_temporary_snapshots[@]} unpublished " \
             "atomic Signed snapshot temporary directories" >&2
    fi
    for step in "${EXPECTED_SNAPSHOT_STEPS[@]}"; do
        count=0
        while IFS= read -r state_dir; do
            [[ -f "$state_dir/COMPLETE" ]] || continue
            [[ -s "$state_dir/analysis/signed_oracle_report.json" ]] || {
                echo "complete Signed snapshot lacks its report: $state_dir" >&2
                return 1
            }
            ((count += 1))
        done < <(
            find "$SIGNED_OUTPUT/oracle_checkpoints" -mindepth 1 -maxdepth 1 \
                -type d -name "state-step-$(printf '%06d' "$step")-signed-*" \
                ! -name '.*' \
                -print 2>/dev/null
        )
        if ((count != 1)); then
            echo "expected one complete Signed snapshot at state $step; found $count" >&2
            return 1
        fi
    done
    while IFS= read -r state_dir; do
        [[ -f "$state_dir/COMPLETE" ]] || {
            echo "published Signed snapshot lacks COMPLETE: $state_dir" >&2
            return 1
        }
        report=$state_dir/analysis/signed_oracle_report.json
        [[ -s "$report" ]] || {
            echo "published Signed snapshot lacks its report: $state_dir" >&2
            return 1
        }
        mapfile -t reports < <(
            find "$state_dir" -type f -name signed_oracle_report.json \
                -print 2>/dev/null
        )
        if ((${#reports[@]} != 1)) || [[ "${reports[0]:-}" != "$report" ]]; then
            echo "published Signed snapshot must contain exactly its direct report: " \
                 "$state_dir (found ${#reports[@]})" >&2
            return 1
        fi
        ((complete_count += 1))
        ((report_count += 1))
    done < <(
        find "$SIGNED_OUTPUT/oracle_checkpoints" -mindepth 1 -maxdepth 1 \
            -type d -name 'state-step-*-signed-*' ! -name '.*' \
            -print 2>/dev/null
    )
    if ((complete_count != expected_count || report_count != expected_count)); then
        echo "expected exactly $expected_count complete Signed snapshots/reports; " \
             "found $complete_count complete snapshots and $report_count reports" >&2
        return 1
    fi
    printf 'completed_utc=%s phase=%s mode=%s C0=%s eta0=%s job=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PHASE" "$CETA_MODE" \
        "$INITIAL_C" "$INITIAL_ETA" "$SLURM_JOB_ID" >"$RUN_ROOT/LANE_COMPLETE"
    chmod 600 "$RUN_ROOT/LANE_COMPLETE"
}

if [[ "$RESUME_MODE" == 0 ]]; then
    for path in "$MODEL_OUTPUT" "$SIGNED_OUTPUT" \
        "$RUN_ROOT/final_metrics.json" "$RUN_ROOT/LANE_COMPLETE"; do
        [[ ! -e "$path" ]] || {
            echo "refusing to overwrite fresh lane artifact: $path" >&2
            exit 2
        }
    done
elif [[ -f "$RUN_ROOT/LANE_COMPLETE" ]]; then
    printf 'already complete; skipping %s\n' "$RUN_ROOT"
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
        printf 'lane_utc=%s phase=%s mode=%s job=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PHASE" "$CETA_MODE" \
            "$SLURM_JOB_ID" >"$DPAGGZO_SHARED_STOP_MARKER/lane-request.txt"
        chmod 600 "$DPAGGZO_SHARED_STOP_MARKER/lane-request.txt"
    fi
}
trap publish_stop USR1 TERM INT

cd "$DPAGGZO_REPO"
set +e
MODEL="$DPAGGZO_OPT_MODEL_ROOT" \
TASK=SQuAD MODE=ft LR="$INITIAL_ETA" EPS=1e-3 SEED="$TRAIN_SEED" \
TRAIN=1000 DEV=500 EVAL=1000 STEPS="$PILOT_STEPS" EVAL_STEPS="$EVAL_STEPS" \
DP_EPS=2 DP_DELTA=1e-5 DP_CLIP="$INITIAL_C" DP_SAMPLE_RATE=0.064 \
EXPECTED_BATCH_SIZE= DP_ACCOUNTING_HORIZON_STEPS="$ACCOUNTING_HORIZON" \
N=1 METHOD=slaclip RANDOM_DIRECTION_SEED="$DIRECTION_SEED" \
SAMPLER_SEED="$SAMPLER_SEED" DP_NOISE_SEED="$DP_NOISE_SEED" \
PRIVACY_RNG_MODE=reproducible_non_private LOGGING_MODE=diagnostic_non_private \
DIAGNOSTIC_HIST_BINS=32 \
SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_NUM_BINS="$NUM_BINS" \
SIGNED_SLACLIP_CONTROLLER_ENABLED=false SIGNED_SLACLIP_ORACLE_DEBUG=true \
SIGNED_ORACLE_ENABLED=true SIGNED_ORACLE_STEPS="$SNAPSHOT_STEPS" \
SIGNED_ORACLE_CHECKPOINT_FRACTIONS="$SIGNED_ORACLE_CHECKPOINT_FRACTIONS" \
SIGNED_ORACLE_C_MULTIPLIERS="$SURFACE_C_MULTIPLIERS" \
SIGNED_ORACLE_LOSS_C_MULTIPLIERS="$SURFACE_C_MULTIPLIERS" \
SIGNED_ORACLE_ETA_MULTIPLIERS="$SURFACE_ETA_MULTIPLIERS" \
SIGNED_ORACLE_NUM_NOISE_REPEATS="$LOSS_REPEATS" \
SIGNED_ORACLE_EVAL_NUM_BATCHES="$PROBE_BATCHES" \
SIGNED_ORACLE_CONFIRMATORY_NUM_NOISE_REPEATS="$CONFIRM_REPEATS" \
SIGNED_ORACLE_CONFIRMATORY_EVAL_NUM_BATCHES="$CONFIRM_BATCHES" \
SIGNED_ORACLE_CONFIRMATORY_SEED="$((ORACLE_SEED + 1))" \
SIGNED_ORACLE_STEP_MODE=plain_directional_step SIGNED_ORACLE_NUM_BINS="$NUM_BINS" \
SIGNED_ORACLE_SIGNED_RELEASE_REPEATS="$RELEASE_REPEATS" \
SIGNED_ORACLE_FINITE_DIFFERENCE_RADII=1e-5,3e-5,1e-4 \
SIGNED_ORACLE_USE_PAIRED_NOISE=true SIGNED_ORACLE_USE_ANTITHETIC_NOISE=true \
SIGNED_ORACLE_COMPUTE_QUADRATIC_FIT="$COMPUTE_QUADRATIC_FIT" \
SIGNED_ORACLE_SIMULATE_NOISELESS_BINS="$SIGNED_ORACLE_SIMULATE_NOISELESS_BINS" \
SIGNED_ORACLE_SIMULATE_NOISY_RELEASE="$SIGNED_ORACLE_SIMULATE_NOISY_RELEASE" \
SIGNED_ORACLE_COMPUTE_IID_PROXY="$COMPUTE_IID_PROXY" \
SIGNED_ORACLE_OUTPUT_DIR="$SIGNED_OUTPUT" SIGNED_ORACLE_SAVE_RAW_SCALES=true \
SIGNED_ORACLE_SEED="$ORACLE_SEED" SIGNED_ORACLE_CDF_PROJECTION=true \
SIGNED_ORACLE_OBSERVATION_SENSITIVITY_MULTIPLIERS="$OBSERVATION_SENSITIVITY_MULTIPLIERS" \
ORACLE_MSE_STEPS= ORACLE_MSE_TRAINING_CONTROLLER=false \
ORACLE_MSE_EVERY_STEP_ENABLED=false ORACLE_CETA_ENABLED=true \
ORACLE_CETA_MODE="$CETA_MODE" \
ORACLE_CETA_CANDIDATE_MULTIPLIERS="$CANDIDATE_MULTIPLIERS" \
ORACLE_CETA_ABSOLUTE_CANDIDATES= ORACLE_CETA_NUM_BINS="$NUM_BINS" \
ORACLE_CETA_C_MIN=0.25 ORACLE_CETA_C_MAX=320 \
ORACLE_CETA_ETA_MIN=0 ORACLE_CETA_ETA_MAX=1e-3 \
ORACLE_CETA_C_EMA_RATE="$C_EMA_RATE" ORACLE_CETA_ETA_EMA_RATE="$ETA_EMA_RATE" \
ORACLE_CETA_C_MAX_RELATIVE_CHANGE="$MAX_C_CHANGE" \
ORACLE_CETA_ETA_MAX_RELATIVE_CHANGE="$MAX_ETA_CHANGE" \
ORACLE_CETA_TIE_TOLERANCE="$TIE_TOLERANCE" \
ORACLE_CETA_MIN_RELATIVE_IMPROVEMENT="$MIN_RELATIVE_IMPROVEMENT" \
ORACLE_CETA_FLAT_OBJECTIVE_TOLERANCE="$FLAT_OBJECTIVE_TOLERANCE" \
ORACLE_CETA_WARMUP_STEPS="$WARMUP_STEPS" \
ORACLE_CETA_UPDATE_FREQUENCY="$UPDATE_FREQUENCY" \
ORACLE_CETA_WEAK_SIGNAL_TOLERANCE=1e-12 ORACLE_CETA_VISIBLE_ONLY_LIVE=false \
ORACLE_CETA_SAVE_RAW_SCALES=true \
TAG="signed-ceta-evidence-${PHASE}-${CETA_MODE}-c${INITIAL_C}-eta${INITIAL_ETA}" \
OUTPUT_DIR="$MODEL_OUTPUT" RESULT_FILE="$RUN_ROOT/final_metrics.json" \
PYTHON_BIN="$SCRIPT_DIR/python_with_cuda_metrics.sh" \
bash opt/examples/dpaggzo.sh --save_on_interrupt --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT"
TRAINING_RC=$?
set -e
trap - USR1 TERM INT

STOP_REQUESTED=0
[[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || STOP_REQUESTED=1
printf '{"job_id":"%s","finished_utc":"%s","phase":"%s","mode":"%s","resume":%s,"signal_requested":%s,"training_exit_code":%s}\n' \
    "$SLURM_JOB_ID" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PHASE" \
    "$CETA_MODE" "$RESUME_MODE" "$STOP_REQUESTED" "$TRAINING_RC" \
    >>"$RUN_ROOT/attempt_history.jsonl"
chmod 600 "$RUN_ROOT/attempt_history.jsonl"

if ((STOP_REQUESTED)); then
    if [[ -f "$RUN_ROOT/final_metrics.json" ]]; then mark_complete; exit 0; fi
    [[ -f "$SIGNAL_RELAY_MARKER" ]] || {
        echo "stop requested but trainer signal relay was not recorded" >&2
        exit 1
    }
    printf 'resume_required_utc=%s job=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SLURM_JOB_ID" \
        >"$ATTEMPT_ROOT/RESUME_REQUIRED"
    chmod 600 "$ATTEMPT_ROOT/RESUME_REQUIRED"
    exit 75
fi
((TRAINING_RC == 0)) || exit "$TRAINING_RC"
mark_complete
