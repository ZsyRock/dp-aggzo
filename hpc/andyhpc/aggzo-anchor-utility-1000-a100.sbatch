#!/usr/bin/env bash
#SBATCH --job-name=dpzo-m16-anchor
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32768M
#SBATCH --time=1-08:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.out
#SBATCH --error=/scratch/%u/runs/dp-aggzo/slurm/%x-%j.err
set -euo pipefail; umask 077
: "${DPAGGZO_REPO:?}" "${OUTPUT_ROOT:?}" "${DPAGGZO_RUN_ID:?}"
SITE=$DPAGGZO_REPO/hpc/andyhpc; MANIFEST=$SITE/aggzo-anchor-utility-1000-manifest.py; RUNNER=$SITE/run_aggzo_anchor_utility_1000_lane.sh; ANALYZER=$DPAGGZO_REPO/scripts/analyze_aggzo_anchor_utility_1000.py
module purge; source "$SITE/env.sh"; export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
"$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --verify-existing; "$PYTHON_BIN" "$SITE/verify_paper_assets.py"
get(){ "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --get "$1"; }; export DPAGGZO_SOURCE_COMMIT=$(get repository.commit) DPAGGZO_SOURCE_HASH=$(get repository.source_tree.tree_sha256)
[[ "${SLURM_JOB_PARTITION:?}" == a100 ]] || exit 2; mapfile -t GPU < <(nvidia-smi --query-gpu=name --format=csv,noheader); ((${#GPU[@]}==1)) && [[ "${GPU[0]^^}" == *A100* ]] || exit 2
install -d -m 700 "$OUTPUT_ROOT/attempts"; ATTEMPT=$OUTPUT_ROOT/attempts/${SLURM_JOB_ID:?}; mkdir -m 700 "$ATTEMPT"; export TMPDIR=$ATTEMPT/tmp DPAGGZO_SHARED_STOP_MARKER=$ATTEMPT/STOP_REQUESTED; install -d -m 700 "$TMPDIR" "$ATTEMPT/lanes"; nvidia-smi >"$ATTEMPT/nvidia-smi.txt"
stop(){ mkdir -m 700 "$DPAGGZO_SHARED_STOP_MARKER" 2>/dev/null || true; }; trap stop USR1 TERM INT
PREFLIGHT=$OUTPUT_ROOT/preflight
if [[ ! -f "$PREFLIGHT/PASSED" ]]; then install -d -m 700 "$PREFLIGHT"; (cd "$DPAGGZO_REPO"; "$PYTHON_BIN" -m pytest -q -p no:cacheprovider tests/test_mechanism.py tests/test_factorized_oracle_controller.py tests/test_factorized_oracle_trainer_integration.py tests/test_aggzo_anchor_hpc.py >"$PREFLIGHT/pytest.log" 2>&1); date -u +%FT%TZ >"$PREFLIGHT/PASSED"; fi
if [[ ! -f "$PREFLIGHT/gpu-smoke/PASSED" ]]; then
 srun --exact --exclusive --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-task=1 --gpu-bind=single:1 --mem=32768M --unbuffered --input=/dev/null --output="$PREFLIGHT/gpu-smoke.out" --error="$PREFLIGHT/gpu-smoke.err" bash "$SITE/run_aggzo_anchor_smoke.sh" "$PREFLIGHT/gpu-smoke"
fi
PLAN=$ATTEMPT/lanes.tsv; "$PYTHON_BIN" "$MANIFEST" --repo "$DPAGGZO_REPO" --output-root "$OUTPUT_ROOT" --emit-lanes >"$PLAN"; [[ $(wc -l <"$PLAN") -eq 15 ]] || exit 2
while IFS=$'\t' read -r relative name arm T m c eta steps train direction; do
 [[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || exit 75; label=${relative//\//__}; set +e
 srun --exact --exclusive --kill-on-bad-exit=1 --nodes=1 --ntasks=1 --cpus-per-task=4 --gpus-per-task=1 --gpu-bind=single:1 --mem=32768M --unbuffered --input=/dev/null --output="$ATTEMPT/lanes/${label}.out" --error="$ATTEMPT/lanes/${label}.err" bash "$RUNNER" "$OUTPUT_ROOT/$relative" "$name" "$arm" "$T" "$m" "$c" "$eta" "$steps" "$train" "$direction"; rc=$?; set -e
 [[ ! -d "$DPAGGZO_SHARED_STOP_MARKER" ]] || exit 75; ((rc==0)) || exit "$rc"
done <"$PLAN"
"$PYTHON_BIN" "$ANALYZER" --manifest "$OUTPUT_ROOT/submission_manifest.json" --output-root "$OUTPUT_ROOT" --output "$OUTPUT_ROOT/analysis/aggregate.json"
"$PYTHON_BIN" - "$OUTPUT_ROOT/completion_status.json" <<'PY'
import json,sys; json.dump({"status":"complete"},open(sys.argv[1],"w"))
PY
trap - USR1 TERM INT; chmod -R go-rwx "$OUTPUT_ROOT"
