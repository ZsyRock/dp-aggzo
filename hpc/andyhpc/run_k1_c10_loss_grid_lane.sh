#!/usr/bin/env bash
set -euo pipefail
umask 077

: "${DPAGGZO_REPO:?missing per-run source snapshot}"
: "${OUTPUT_ROOT:?missing output root}"
: "${DPAGGZO_C10_GRID_MANIFEST:?missing C10-grid manifest path}"

SITE_DIR=$DPAGGZO_REPO/hpc/andyhpc
MANIFEST_TOOL=$SITE_DIR/write_c10_loss_grid_manifest.py
LANE=${SLURM_PROCID:?this runner must be launched as an srun task}
LANE_COUNT=${C10_GRID_LANE_COUNT:-2}
TRAJECTORY_COUNT=${C10_GRID_TRAJECTORY_COUNT:-6}
if [[ "$LANE_COUNT" != "2" ]] || ((LANE < 0 || LANE >= LANE_COUNT)); then
    echo "Unexpected C10-grid lane: $LANE" >&2
    exit 2
fi
if [[ "$TRAJECTORY_COUNT" != "6" ]]; then
    echo "Formal C10-grid profile requires exactly six trajectories" >&2
    exit 2
fi

BASE_TMPDIR=${TMPDIR:?missing allocation TMPDIR}
export TMPDIR=$BASE_TMPDIR/lane-$LANE
install -d -m 700 "$TMPDIR"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT

LANE_RC=0
for TRAJECTORY_ID in $(seq "$LANE" "$LANE_COUNT" 5); do
    RUN_ROOT=$(printf '%s/trajectory-%02d' "$OUTPUT_ROOT" "$TRAJECTORY_ID")
    DIRECTION_SEED=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
        --output-root "$OUTPUT_ROOT" --get-seed "$TRAJECTORY_ID" direction)
    SAMPLER_SEED=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
        --output-root "$OUTPUT_ROOT" --get-seed "$TRAJECTORY_ID" sampler)
    DP_NOISE_SEED=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
        --output-root "$OUTPUT_ROOT" --get-seed "$TRAJECTORY_ID" dp_noise)
    ORACLE_SEED=$("$PYTHON_BIN" "$MANIFEST_TOOL" \
        --output-root "$OUTPUT_ROOT" --get-seed "$TRAJECTORY_ID" oracle_noise)
    printf 'lane=%s trajectory=%s gpu=%s run_root=%s\n' \
        "$LANE" "$TRAJECTORY_ID" "${CUDA_VISIBLE_DEVICES:-unknown}" "$RUN_ROOT"
    if ! bash "$SITE_DIR/run_opt_k1_c10_loss_grid.sh" \
        "$RUN_ROOT" "$(printf '%02d' "$TRAJECTORY_ID")" \
        "$DIRECTION_SEED" "$SAMPLER_SEED" "$DP_NOISE_SEED" "$ORACLE_SEED"; then
        LANE_RC=1
        printf 'trajectory=%s failed; continuing remaining lane assignments\n' \
            "$TRAJECTORY_ID" >&2
    fi
done
exit "$LANE_RC"
