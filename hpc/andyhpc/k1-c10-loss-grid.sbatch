#!/usr/bin/env bash
#SBATCH --job-name=dpzo-c10-lossgrid
#SBATCH --partition=quad_h200
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?DPAGGZO_REPO must point to the per-run source snapshot}"
: "${DPAGGZO_ENV:?DPAGGZO_ENV must point to the pinned Python environment}"
: "${OUTPUT_ROOT:?OUTPUT_ROOT must be the new per-run Scratch directory}"
: "${DPAGGZO_RUN_ID:?DPAGGZO_RUN_ID must be exported by the submitter}"

SITE_DIR=$DPAGGZO_REPO/hpc/andyhpc
module purge
# shellcheck source=env.sh
source "$SITE_DIR/env.sh"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TMPDIR=$SCRATCH/tmp/${SLURM_JOB_ID:?}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export DPAGGZO_C10_GRID_MANIFEST=$OUTPUT_ROOT/submission_manifest.json
export C10_GRID_LANE_COUNT=${C10_GRID_LANE_COUNT:-${SLURM_NTASKS:-2}}
export C10_GRID_TRAJECTORY_COUNT=${C10_GRID_TRAJECTORY_COUNT:-6}
if [[ "$C10_GRID_LANE_COUNT" != "2" || "$C10_GRID_TRAJECTORY_COUNT" != "6" ]]; then
    echo "C10 broad-grid allocation requires two lanes and six trajectories" >&2
    exit 2
fi
install -d -m 700 "$TMPDIR"
chmod 700 "$OUTPUT_ROOT" "$DPAGGZO_REPO"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT

MANIFEST_TOOL=$SITE_DIR/write_c10_loss_grid_manifest.py
"$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --verify-existing
"$PYTHON_BIN" "$SITE_DIR/verify_paper_assets.py"

export DPAGGZO_SOURCE_COMMIT
DPAGGZO_SOURCE_COMMIT=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --output-root "$OUTPUT_ROOT" --get repository.commit)
export DPAGGZO_SOURCE_HASH
DPAGGZO_SOURCE_HASH=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --output-root "$OUTPUT_ROOT" --get repository.checkout_tree_sha256)
export DPAGGZO_SUBMISSION_MANIFEST=$OUTPUT_ROOT/submission_manifest.json

printf 'job=%s host=%s commit=%s source_hash=%s source=%s output=%s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$DPAGGZO_SOURCE_COMMIT" \
    "$DPAGGZO_SOURCE_HASH" "$DPAGGZO_REPO" "$OUTPUT_ROOT"
nvidia-smi >"$OUTPUT_ROOT/nvidia-smi.txt"

# A five-update preflight exercises the real fixed-C mechanism, broad grid,
# disabled controller, fixed probes, analyzers, and final per-step audit before
# either formal lane begins.  It stays in this allocation to avoid re-queueing.
SMOKE_ROOT=$OUTPUT_ROOT/preflight-smoke
SMOKE_DIRECTION=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --output-root "$OUTPUT_ROOT" --get-seed 0 smoke_direction)
SMOKE_SAMPLER=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --output-root "$OUTPUT_ROOT" --get-seed 0 smoke_sampler)
SMOKE_DP=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --output-root "$OUTPUT_ROOT" --get-seed 0 smoke_dp_noise)
SMOKE_ORACLE=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
    --output-root "$OUTPUT_ROOT" --get-seed 0 smoke_oracle_noise)

set +e
C10_GRID_STEPS=5 \
C10_GRID_EVAL_STEPS=5 \
C10_GRID_ORACLE_STEPS=0,1,2 \
C10_GRID_ORACLE_PAIRS=1 \
C10_GRID_ORACLE_PROBES=1 \
C10_GRID_EVERY_STEP_PAIRS=1 \
C10_GRID_EVERY_STEP_PROBES=1 \
C10_GRID_EXPECTED_SHADOW_STATES=3 \
C10_GRID_EXPECTED_EVERY_STEPS=5 \
srun --exact --exclusive --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --gpus-per-task=1 --gpu-bind=single:1 --mem=96G --unbuffered \
    --output="$SMOKE_ROOT.stdout.log" --error="$SMOKE_ROOT.stderr.log" \
    bash "$SITE_DIR/run_opt_k1_c10_loss_grid.sh" \
    "$SMOKE_ROOT" smoke "$SMOKE_DIRECTION" "$SMOKE_SAMPLER" \
    "$SMOKE_DP" "$SMOKE_ORACLE"
SMOKE_RC=$?

LANES_RC=125
EVERY_ANALYSIS_RC=125
STRONG_ANALYSIS_RC=125
TABLE_EXPORT_RC=125
if ((SMOKE_RC == 0)); then
    srun --exact --exclusive --nodes=1 --ntasks="$C10_GRID_LANE_COUNT" \
        --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 \
        --kill-on-bad-exit=1 --unbuffered \
        --output="$OUTPUT_ROOT/lane-%t.stdout.log" \
        --error="$OUTPUT_ROOT/lane-%t.stderr.log" \
        bash "$SITE_DIR/run_k1_c10_loss_grid_lane.sh"
    LANES_RC=$?
fi

if ((SMOKE_RC == 0 && LANES_RC == 0)); then
    TRAJECTORY_ARGS=()
    EVERY_STEP_ARGS=()
    for TRAJECTORY_ID in $(seq 0 5); do
        TRAJECTORY_ARGS+=("$(printf '%s/trajectory-%02d/model_output' "$OUTPUT_ROOT" "$TRAJECTORY_ID")")
        EVERY_STEP_ARGS+=("$(printf '%s/trajectory-%02d/model_output/oracle_mse_every_step.jsonl' "$OUTPUT_ROOT" "$TRAJECTORY_ID")")
    done
    "$PYTHON_BIN" "$DPAGGZO_REPO/scripts/export_oracle_every_step_table.py" \
        "${EVERY_STEP_ARGS[@]}" --expected-states 1000 \
        --output "$OUTPUT_ROOT/every_step_c_loss_table.csv" \
        --draw-output "$OUTPUT_ROOT/every_step_c_loss_draws.csv" \
        >"$OUTPUT_ROOT/every_step_c_loss_table.stdout" \
        2>"$OUTPUT_ROOT/every_step_c_loss_table.stderr"
    TABLE_EXPORT_RC=$?

    if ((TABLE_EXPORT_RC == 0)); then
        "$PYTHON_BIN" "$DPAGGZO_REPO/scripts/analyze_oracle_every_step_trajectories.py" \
            "${EVERY_STEP_ARGS[@]}" --expected-states 1000 \
            --training-policy fixed --expected-training-threshold 10 \
            --output "$OUTPUT_ROOT/aggregate_oracle_mse_every_step.json" \
            >"$OUTPUT_ROOT/aggregate_oracle_mse_every_step.stdout" \
            2>"$OUTPUT_ROOT/aggregate_oracle_mse_every_step.stderr"
        EVERY_ANALYSIS_RC=$?
    else
        EVERY_ANALYSIS_RC=$TABLE_EXPORT_RC
    fi

    if ((EVERY_ANALYSIS_RC == 0)); then
        "$PYTHON_BIN" "$DPAGGZO_REPO/scripts/analyze_oracle_loss_alignment.py" \
            "${TRAJECTORY_ARGS[@]}" --expected-shadow-states 17 \
            --output "$OUTPUT_ROOT/aggregate_strong_loss_alignment.json" \
            >"$OUTPUT_ROOT/aggregate_strong_loss_alignment.stdout" \
            2>"$OUTPUT_ROOT/aggregate_strong_loss_alignment.stderr"
        STRONG_ANALYSIS_RC=$?
    fi
fi

"$PYTHON_BIN" "$MANIFEST_TOOL" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --finalize \
    --smoke-exit-code "$SMOKE_RC" --lanes-exit-code "$LANES_RC" \
    --every-analysis-exit-code "$EVERY_ANALYSIS_RC" \
    --strong-analysis-exit-code "$STRONG_ANALYSIS_RC"
FINALIZE_RC=$?
set -e

if ((SMOKE_RC != 0 || LANES_RC != 0 || TABLE_EXPORT_RC != 0 || EVERY_ANALYSIS_RC != 0 || STRONG_ANALYSIS_RC != 0 || FINALIZE_RC != 0)); then
    echo "K1 fixed-C10 broad-grid experiment failed: smoke=$SMOKE_RC lanes=$LANES_RC table_export=$TABLE_EXPORT_RC every_analysis=$EVERY_ANALYSIS_RC strong_analysis=$STRONG_ANALYSIS_RC finalize=$FINALIZE_RC" >&2
    exit 1
fi
printf 'K1 fixed-C10 broad-grid experiment completed: %s\n' "$OUTPUT_ROOT"
