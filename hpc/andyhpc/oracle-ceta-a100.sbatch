#!/usr/bin/env bash
#SBATCH --job-name=dpzo-ceta-oracle
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=2-12:00:00
#SBATCH --signal=B:USR1@21600
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?DPAGGZO_REPO must be the immutable source snapshot}"
: "${DPAGGZO_ENV:?DPAGGZO_ENV must be the pinned Python environment}"
: "${OUTPUT_ROOT:?OUTPUT_ROOT must be set}"
: "${DPAGGZO_RUN_ID:?DPAGGZO_RUN_ID must be set}"
: "${DPAGGZO_RESUME:?DPAGGZO_RESUME must be 0 or 1}"

SITE_DIR=$DPAGGZO_REPO/hpc/andyhpc
MANIFEST_TOOL=$SITE_DIR/write_oracle_ceta_manifest.py
module purge
# shellcheck source=env.sh
source "$SITE_DIR/env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export DPAGGZO_SUBMISSION_MANIFEST=$OUTPUT_ROOT/submission_manifest.json

"$PYTHON_BIN" "$MANIFEST_TOOL" --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" --verify-existing
"$PYTHON_BIN" "$SITE_DIR/verify_paper_assets.py"

mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
if ((${#GPU_NAMES[@]} != 2)); then
    echo "Expected exactly two allocated GPUs, found ${#GPU_NAMES[@]}" >&2
    exit 2
fi
for gpu_name in "${GPU_NAMES[@]}"; do
    if [[ "${gpu_name^^}" != *A100* ]]; then
        echo "Expected two A100 GPUs, found: ${GPU_NAMES[*]}" >&2
        exit 2
    fi
done

ATTEMPTS_ROOT=$OUTPUT_ROOT/attempts
install -d -m 700 "$ATTEMPTS_ROOT"
ATTEMPT_ROOT=$ATTEMPTS_ROOT/${SLURM_JOB_ID:?}
if ! mkdir -m 700 "$ATTEMPT_ROOT"; then
    echo "Refusing to reuse attempt directory: $ATTEMPT_ROOT" >&2
    exit 2
fi
export TMPDIR=$ATTEMPT_ROOT/tmp
install -d -m 700 "$TMPDIR"
nvidia-smi >"$ATTEMPT_ROOT/nvidia-smi.txt"
chmod 600 "$ATTEMPT_ROOT/nvidia-smi.txt"

export DPAGGZO_SHARED_STOP_MARKER=$ATTEMPT_ROOT/STOP_REQUESTED
publish_shared_stop_marker() {
    local reason=${1:-unknown}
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

manifest_get() {
    "$PYTHON_BIN" "$MANIFEST_TOOL" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --get "$1"
}

export DPAGGZO_SOURCE_COMMIT
DPAGGZO_SOURCE_COMMIT=$(manifest_get repository.commit)
export DPAGGZO_SOURCE_HASH
DPAGGZO_SOURCE_HASH=$(manifest_get repository.checkout_tree_sha256)

run_lane_srun() {
    local run_relative=$1
    local ceta_mode=$2
    local seed_prefix=$3
    local log_label=$4
    local run_root=$OUTPUT_ROOT/$run_relative
    install -d -m 700 "$run_root" "$run_root/attempts/$SLURM_JOB_ID"
    srun --exact --exclusive --kill-on-bad-exit=0 \
        --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 \
        --gpu-bind=single:1 --mem=96G --unbuffered \
        --output="$ATTEMPT_ROOT/${log_label}.stdout.log" \
        --error="$ATTEMPT_ROOT/${log_label}.stderr.log" \
        env DPAGGZO_TRAJECTORY_ID="$run_relative" \
        bash "$SITE_DIR/run_opt_oracle_ceta_lane.sh" \
        "$run_root" "$ceta_mode" \
        "$(manifest_get "$seed_prefix.train_seed")" \
        "$(manifest_get "$seed_prefix.direction_seed")" \
        "$(manifest_get "$seed_prefix.sampler_seed")" \
        "$(manifest_get "$seed_prefix.dp_noise_seed")" \
        "$(manifest_get "$seed_prefix.oracle_seed")"
}

wait_for_pid() {
    local pid=$1
    local rc
    while true; do
        wait "$pid"
        rc=$?
        if kill -0 "$pid" 2>/dev/null; then
            continue
        fi
        break
    done
    return "$rc"
}

record_progress() {
    "$PYTHON_BIN" "$MANIFEST_TOOL" --repo "$DPAGGZO_REPO" \
        --output-root "$OUTPUT_ROOT" --progress
    chmod -R go-rwx "$OUTPUT_ROOT" "$ATTEMPT_ROOT"
}

analyze_signed_snapshots() {
    local run_relative=$1
    local run_root=$OUTPUT_ROOT/$run_relative
    local analysis_root=$run_root/signed_oracle_analysis
    if [[ -f "$analysis_root/analysis_summary.json" ]]; then
        return 0
    fi
    if [[ -e "$analysis_root" ]]; then
        echo "Refusing to overwrite incomplete Signed analysis: $analysis_root" >&2
        return 1
    fi
    local -a state_dirs=()
    local state_dir
    while IFS= read -r state_dir; do
        [[ -f "$state_dir/COMPLETE" ]] || continue
        state_dirs+=("$state_dir")
    done < <(
        find "$run_root/signed_oracle_output/oracle_checkpoints" \
            -mindepth 1 -maxdepth 1 -type d \
            -name 'state-step-*-signed-*' -print | sort
    )
    if ((${#state_dirs[@]} == 0)); then
        echo "No COMPLETE Signed snapshots found for $run_relative" >&2
        return 1
    fi
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" scripts/analyze_signed_oracle_feasibility.py \
            "${state_dirs[@]}" --output-dir "$analysis_root" --plots
    )
    [[ -f "$analysis_root/analysis_summary.json" ]] || {
        echo "Signed analyzer did not publish $analysis_root/analysis_summary.json" >&2
        return 1
    }
}

# The required scientific comparison is paired: both policies start from the
# same initial weights and consume the same batch/direction/noise seed streams.
# The joint lane's immutable step-0 Signed-oracle snapshot is Gate-1; avoiding
# a separate gate trajectory saves one full model load and repeated queue time.
run_lane_srun "arms/fixed_dpzo" fixed \
    "lanes.0.seeds" fixed_dpzo &
FIXED_PID=$!
run_lane_srun "arms/raw_loss_surrogate_lag_one_rolling" joint \
    "lanes.1.seeds" raw_loss_surrogate &
RAW_PID=$!

set +e
wait_for_pid "$FIXED_PID"
FIXED_RC=$?
wait_for_pid "$RAW_PID"
RAW_RC=$?
set -e
if [[ -d "$DPAGGZO_SHARED_STOP_MARKER" ]]; then
    record_progress
    exit 75
fi
if ((FIXED_RC != 0 || RAW_RC != 0)); then
    record_progress
    echo "Required lanes failed: fixed=$FIXED_RC raw=$RAW_RC" >&2
    exit 1
fi

# Analyze the frozen-state C-by-eta surfaces for both diverging trajectories
# before the allocation is released. These reports answer the same-state
# raw-moment/noiseless-Signed/noisy-Signed feasibility questions; the later
# trajectory analyzer answers the causal fixed-vs-lag-one question.
analyze_signed_snapshots "arms/fixed_dpzo"
analyze_signed_snapshots "arms/raw_loss_surrogate_lag_one_rolling"

# The C-only ablation is optional and remains in this allocation. It is never
# submitted as a nested job and is not allowed to delay the two required arms.
if [[ "$(manifest_get design.run_optional_c_only)" == True ]]; then
    set +e
    run_lane_srun "arms/raw_loss_surrogate_lag_one_c_only" c_only \
        "lanes.2.seeds" c_only
    C_ONLY_RC=$?
    set -e
    if [[ -d "$DPAGGZO_SHARED_STOP_MARKER" ]]; then
        record_progress
        exit 75
    fi
    if ((C_ONLY_RC != 0)); then
        record_progress
        echo "Optional configured C-only lane failed: $C_ONLY_RC" >&2
        exit "$C_ONLY_RC"
    fi
    analyze_signed_snapshots "arms/raw_loss_surrogate_lag_one_c_only"
fi

# Analysis also stays inside this allocation. The analyzer is expected to
# publish its output directory atomically.
ANALYSIS_ROOT=$OUTPUT_ROOT/analysis
if [[ ! -f "$ANALYSIS_ROOT/analysis_summary.json" ]]; then
    if [[ -e "$ANALYSIS_ROOT" ]]; then
        echo "Refusing to overwrite incomplete analysis: $ANALYSIS_ROOT" >&2
        exit 1
    fi
    ANALYZER=$DPAGGZO_REPO/scripts/analyze_oracle_ceta.py
    [[ -f "$ANALYZER" ]] || {
        echo "Missing oracle C/eta analyzer: $ANALYZER" >&2
        exit 2
    }
    ANALYZER_ARGS=(
        --fixed-run "$OUTPUT_ROOT/arms/fixed_dpzo"
        --adaptive-run "$OUTPUT_ROOT/arms/raw_loss_surrogate_lag_one_rolling"
        --output-dir "$ANALYSIS_ROOT"
        --plots
    )
    if [[ "$(manifest_get design.run_optional_c_only)" == True ]]; then
        ANALYZER_ARGS+=(
            --c-only-run "$OUTPUT_ROOT/arms/raw_loss_surrogate_lag_one_c_only"
        )
    fi
    (
        cd "$DPAGGZO_REPO"
        "$PYTHON_BIN" "$ANALYZER" "${ANALYZER_ARGS[@]}"
    )
fi
[[ -f "$ANALYSIS_ROOT/analysis_summary.json" ]] || {
    echo "Analyzer did not publish analysis_summary.json" >&2
    exit 1
}

record_progress
"$PYTHON_BIN" "$MANIFEST_TOOL" --repo "$DPAGGZO_REPO" \
    --output-root "$OUTPUT_ROOT" --finalize
trap - USR1 TERM INT
chmod -R go-rwx "$OUTPUT_ROOT"
printf 'Oracle C/eta A100 pilot completed: %s\n' "$OUTPUT_ROOT"
