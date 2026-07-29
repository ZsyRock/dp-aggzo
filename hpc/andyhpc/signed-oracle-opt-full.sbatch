#!/usr/bin/env bash
#SBATCH --job-name=dpzo-soracle-full
#SBATCH --partition=quad_h200
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=12
#SBATCH --mem=1400000M
#SBATCH --exclusive
#SBATCH --time=2-12:00:00
#SBATCH --signal=B:USR1@64800
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?DPAGGZO_REPO must be the immutable source snapshot}"
: "${DPAGGZO_ENV:?DPAGGZO_ENV must be the pinned Python environment}"
: "${OUTPUT_ROOT:?OUTPUT_ROOT must be the full ensemble root}"
: "${DPAGGZO_RUN_ID:?DPAGGZO_RUN_ID must be set}"
: "${DPAGGZO_RESUME:?DPAGGZO_RESUME must be 0 or 1}"

SITE_DIR=$DPAGGZO_REPO/hpc/andyhpc
module purge
# shellcheck source=env.sh
source "$SITE_DIR/env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export DPAGGZO_SOURCE_COMMIT DPAGGZO_SOURCE_HASH

MANIFEST_TOOL=$SITE_DIR/write_signed_oracle_full_manifest.py
"$PYTHON_BIN" "$MANIFEST_TOOL" --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" --verify-existing
"$PYTHON_BIN" "$SITE_DIR/verify_paper_assets.py"
DPAGGZO_SOURCE_COMMIT=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --get repository.commit)
DPAGGZO_SOURCE_HASH=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" \
    --get repository.checkout_tree_sha256)
export DPAGGZO_SUBMISSION_MANIFEST=$OUTPUT_ROOT/submission_manifest.json

mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
if ((${#GPU_NAMES[@]} != 4)); then
    echo "Expected exactly four allocated GPUs, found ${#GPU_NAMES[@]}" >&2
    exit 2
fi
for gpu_name in "${GPU_NAMES[@]}"; do
    if [[ "${gpu_name^^}" != *H200* ]]; then
        echo "Expected four H200 GPUs, found: ${GPU_NAMES[*]}" >&2
        exit 2
    fi
done

ATTEMPT_ROOT=$OUTPUT_ROOT/attempts/${SLURM_JOB_ID:?}
if ! mkdir -m 700 "$ATTEMPT_ROOT"; then
    echo "Refusing to reuse attempt directory: $ATTEMPT_ROOT" >&2
    exit 2
fi
if [[ "$DPAGGZO_RESUME" == 1 ]]; then
    "$PYTHON_BIN" "$MANIFEST_TOOL" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --quarantine-partials \
        --attempt-id "$SLURM_JOB_ID"
fi
nvidia-smi >"$ATTEMPT_ROOT/nvidia-smi.txt"
chmod 600 "$ATTEMPT_ROOT/nvidia-smi.txt"
export DPAGGZO_SHARED_STOP_MARKER=$ATTEMPT_ROOT/STOP_REQUESTED

publish_shared_stop_marker() {
    local reason=${1:-unknown}
    # Directory creation is an atomic cross-process publication.  Every lane's
    # in-process wrapper watches this one path and independently claims exactly
    # one per-lane relay; the batch shell never signals srun or Python directly.
    if mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null; then
        printf 'requested_utc=%s reason=%s job=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$reason" "$SLURM_JOB_ID" \
            >"$DPAGGZO_SHARED_STOP_MARKER/request.txt"
        chmod 600 "$DPAGGZO_SHARED_STOP_MARKER/request.txt"
    fi
}
trap 'publish_shared_stop_marker USR1' USR1
trap 'publish_shared_stop_marker TERM' TERM
trap 'publish_shared_stop_marker INT' INT

IFS=',' read -r -a TRAIN_SEEDS <<<"${SIGNED_ORACLE_TRAIN_SEEDS:?}"
IFS=',' read -r -a DIRECTION_SEEDS <<<"${SIGNED_ORACLE_DIRECTION_SEEDS:?}"
IFS=',' read -r -a SAMPLER_SEEDS <<<"${SIGNED_ORACLE_SAMPLER_SEEDS:?}"
IFS=',' read -r -a DP_NOISE_SEEDS <<<"${SIGNED_ORACLE_DP_NOISE_SEEDS:?}"
IFS=',' read -r -a ORACLE_SEEDS <<<"${SIGNED_ORACLE_LANE_ORACLE_SEEDS:?}"
IFS=',' read -r -a CONFIRMATORY_SEEDS <<<"${SIGNED_ORACLE_LANE_CONFIRMATORY_SEEDS:?}"
for values in TRAIN_SEEDS DIRECTION_SEEDS SAMPLER_SEEDS DP_NOISE_SEEDS ORACLE_SEEDS CONFIRMATORY_SEEDS; do
    declare -n ref=$values
    if ((${#ref[@]} != 4)); then
        echo "$values must contain exactly four seeds" >&2
        exit 2
    fi
done

PIDS=()
for lane in 0 1 2 3; do
    RUN_RELATIVE=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
        --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" \
        --get "lanes.$lane.run_relative_dir")
    RUN_ROOT=$OUTPUT_ROOT/$RUN_RELATIVE
    install -d -m 700 "$RUN_ROOT" "$RUN_ROOT/attempts/$SLURM_JOB_ID"
    srun --exact --exclusive --kill-on-bad-exit=0 \
        --nodes=1 --ntasks=1 --cpus-per-task=12 --gpus-per-task=1 \
        --gpu-bind=single:1 --mem=350000M --unbuffered \
        --output="$ATTEMPT_ROOT/lane${lane}.stdout.log" \
        --error="$ATTEMPT_ROOT/lane${lane}.stderr.log" \
        env DPAGGZO_TRAJECTORY_ID="$RUN_RELATIVE" DPAGGZO_LANE="$lane" \
        bash "$SITE_DIR/run_opt_signed_oracle_full_lane.sh" \
        "$RUN_ROOT" "$lane" "${TRAIN_SEEDS[$lane]}" \
        "${DIRECTION_SEEDS[$lane]}" "${SAMPLER_SEEDS[$lane]}" \
        "${DP_NOISE_SEEDS[$lane]}" "${ORACLE_SEEDS[$lane]}" \
        "${CONFIRMATORY_SEEDS[$lane]}" &
    PIDS+=("$!")
done

EXIT_CODES=()
set +e
for pid in "${PIDS[@]}"; do
    while true; do
        wait "$pid"
        WAIT_RC=$?
        # A batch-only signal interrupts wait, but the srun child remains live
        # while its trainer checkpoints.  Reap it only after the child exits.
        if kill -0 "$pid" 2>/dev/null; then
            continue
        fi
        EXIT_CODES+=("$WAIT_RC")
        break
    done
done
set -e
EXIT_CSV=$(IFS=,; printf '%s' "${EXIT_CODES[*]}")
chmod -R go-rwx "$ATTEMPT_ROOT"

"$PYTHON_BIN" "$MANIFEST_TOOL" --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" --progress --lane-exit-codes "$EXIT_CSV"

ALL_OK=1
for code in "${EXIT_CODES[@]}"; do
    if ((code != 0)); then ALL_OK=0; fi
done
if ((ALL_OK == 0)); then
    echo "One or more lanes stopped or failed: $EXIT_CSV; resume root=$OUTPUT_ROOT" >&2
    exit 1
fi

# Pool all 20 dependent checkpoint reports only after every trajectory has
# completed.  This remains inside the same allocation.  The analyzer labels
# checkpoint rows separately; the four trajectories, not the 20 states, are
# the independent scientific units.
ENSEMBLE_ANALYSIS=$OUTPUT_ROOT/ensemble_analysis
if [[ ! -f "$ENSEMBLE_ANALYSIS/analysis_summary.json" ]]; then
    if [[ -e "$ENSEMBLE_ANALYSIS" ]]; then
        echo "Refusing to overwrite incomplete ensemble analysis: $ENSEMBLE_ANALYSIS" >&2
        exit 1
    fi
    STATE_DIRS=()
    for lane in 0 1 2 3; do
        RUN_RELATIVE=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
            --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" \
            --get "lanes.$lane.run_relative_dir")
        while IFS= read -r state_dir; do
            STATE_DIRS+=("$state_dir")
        done < <(
            find "$OUTPUT_ROOT/$RUN_RELATIVE/signed_oracle_output/oracle_checkpoints" \
                -mindepth 1 -maxdepth 1 -type d \
                -name 'state-step-*-signed-*' -print | sort
        )
    done
    if ((${#STATE_DIRS[@]} != 20)); then
        echo "Expected 20 COMPLETE state directories for ensemble analysis, found ${#STATE_DIRS[@]}" >&2
        exit 1
    fi
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" scripts/analyze_signed_oracle_feasibility.py \
            "${STATE_DIRS[@]}" --output-dir "$ENSEMBLE_ANALYSIS" --plots
    ) &
    ANALYZER_PID=$!
    set +e
    while true; do
        wait "$ANALYZER_PID"
        ANALYZER_RC=$?
        # Keep waiting if the batch-only pre-timeout signal interrupted Bash's
        # wait.  The analyzer itself is not signalled and can use the full
        # eighteen-hour checkpointing grace window to publish atomically.
        if kill -0 "$ANALYZER_PID" 2>/dev/null; then
            continue
        fi
        break
    done
    set -e
    if ((ANALYZER_RC != 0)); then
        echo "Ensemble analyzer failed with exit code $ANALYZER_RC" >&2
        exit "$ANALYZER_RC"
    fi
fi
if [[ ! -f "$ENSEMBLE_ANALYSIS/analysis_summary.json" ]]; then
    echo "Ensemble analyzer did not publish analysis_summary.json" >&2
    exit 1
fi
chmod -R go-rwx "$ENSEMBLE_ANALYSIS"

"$PYTHON_BIN" "$MANIFEST_TOOL" --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" --finalize --lane-exit-codes "$EXIT_CSV" &
FINALIZER_PID=$!
set +e
while true; do
    wait "$FINALIZER_PID"
    FINALIZER_RC=$?
    if kill -0 "$FINALIZER_PID" 2>/dev/null; then
        continue
    fi
    break
done
set -e
trap - USR1 TERM INT
if ((FINALIZER_RC != 0)); then
    exit "$FINALIZER_RC"
fi
printf 'All four full Signed-oracle lanes completed: %s\n' "$OUTPUT_ROOT"
