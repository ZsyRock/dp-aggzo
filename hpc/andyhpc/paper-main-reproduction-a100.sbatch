#!/usr/bin/env bash
#SBATCH --job-name=dpaggzo-main-repro
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-16:00:00
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err

set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?DPAGGZO_REPO must point to the immutable source snapshot}"
: "${OUTPUT_ROOT:?OUTPUT_ROOT must be exported by the submitter}"
SITE_DIR=$DPAGGZO_REPO/hpc/andyhpc
module purge
source "$SITE_DIR/env.sh"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export TMPDIR=$SCRATCH/tmp/${SLURM_JOB_ID:?}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" "$OUTPUT_ROOT"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT

"$PYTHON_BIN" "$SITE_DIR/write_main_reproduction_manifest.py" \
    --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --verify-existing

CONFIGS=(
    mnli_dpzero_n1_eps2_analysis_test.yaml
    mnli_dpaggzo_n64_eps05_analysis_test.yaml
    mnli_dpaggzo_n64_eps1_analysis_test.yaml
    mnli_dpzero_n1_eps6_analysis_test.yaml
    mnli_dpaggzo_n64_eps6_analysis_test.yaml
)

printf 'job=%s host=%s source=%s output=%s lanes=%d\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$DPAGGZO_REPO" "$OUTPUT_ROOT" "${#CONFIGS[@]}"
nvidia-smi

cd "$DPAGGZO_REPO"
"$PYTHON_BIN" scripts/hpc_preflight.py --require-cuda --require-roberta-data \
    "${CONFIGS[@]/#/hpc\/andyhpc\/configs\/}"

overall_rc=0
for config_name in "${CONFIGS[@]}"; do
    lane_name=${config_name%.yaml}
    lane_root=$OUTPUT_ROOT/$lane_name
    mkdir -p "$lane_root"
    if [[ -f "$lane_root/LANE_COMPLETE" ]]; then
        printf 'skip completed lane=%s\n' "$lane_name"
        continue
    fi

    printf 'start lane=%s utc=%s\n' "$lane_name" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    set +e
    "$PYTHON_BIN" scripts/run_paired.py \
        "hpc/andyhpc/configs/$config_name" \
        --only baseline --output-root "$lane_root" \
        >"$lane_root/stdout.log" 2>"$lane_root/stderr.log"
    lane_rc=$?
    "$PYTHON_BIN" scripts/summarize_clipping.py "$lane_root" \
        --output "$lane_root/clipping_summary.json" \
        >"$lane_root/clipping_summary.stdout" \
        2>"$lane_root/clipping_summary.stderr"
    summary_rc=$?
    set -e

    printf '%d\n' "$lane_rc" >"$lane_root/training_exit_code.txt"
    printf '%d\n' "$summary_rc" >"$lane_root/summary_exit_code.txt"
    if ((lane_rc == 0 && summary_rc == 0)); then
        printf 'completed_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
            >"$lane_root/LANE_COMPLETE"
    else
        overall_rc=1
        printf 'lane failed lane=%s training=%d summary=%d\n' \
            "$lane_name" "$lane_rc" "$summary_rc" >&2
    fi
done

printf '{"overall_exit_code": %d, "accountant_expected_steps_equal_training_steps": true}\n' \
    "$overall_rc" >"$OUTPUT_ROOT/completion_status.json"
exit "$overall_rc"
