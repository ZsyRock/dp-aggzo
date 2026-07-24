#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

usage() {
    cat <<'EOF'
Usage: hpc/andyhpc/submit.sh {pair|baseline|slaclip|smoke} [--test-only]

Environment overrides:
  CONFIG_PATH          Paired YAML (default: MNLI n=64 analysis config)
  RUN_ID               Unique fresh-run label (default: UTC timestamp)
  OUTPUT_ROOT          Exact run output directory
  DPAGGZO_PARTITION    Slurm GPU partition (default: quad_h200)
  DPAGGZO_ACCOUNT      Optional Slurm account; omitted by default
  DPAGGZO_TIME         Walltime (default: 2-12:00:00; smoke: 00:10:00)
  DPAGGZO_CPUS         CPUs per task (default: 8; smoke: 4)
  DPAGGZO_MEM          Host memory (default: 96G; smoke: 16G)

The recommended comparison is `pair`: baseline and SlaClip run sequentially
inside one allocation, so the scheduler is entered only once.
EOF
}

RUN_MODE=${1:-}
if [[ -z "$RUN_MODE" ]]; then
    usage >&2
    exit 2
fi
shift

TEST_ONLY=0
while (($#)); do
    case "$1" in
        --test-only) TEST_ONLY=1 ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

case "$RUN_MODE" in
    pair|baseline|slaclip|smoke) ;;
    *)
        echo "Mode must be pair, baseline, slaclip, or smoke" >&2
        exit 2
        ;;
esac

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Experiment Python is missing: $PYTHON_BIN" >&2
    echo "Create the environment described in hpc/andyhpc/RUNBOOK.md first." >&2
    exit 2
fi

ACTUAL_COMMIT=$(git -C "$DPAGGZO_REPO" rev-parse HEAD)
if [[ "$ACTUAL_COMMIT" != "$DPAGGZO_COMMIT" ]]; then
    echo "Checkout mismatch: expected $DPAGGZO_COMMIT, found $ACTUAL_COMMIT" >&2
    exit 2
fi

CONFIG_PATH=${CONFIG_PATH:-hpc/andyhpc/configs/mnli_dpaggzo_n64_analysis.yaml}
if [[ "$CONFIG_PATH" != /* ]]; then
    CONFIG_PATH=$DPAGGZO_REPO/$CONFIG_PATH
fi
CONFIG_PATH=$(realpath -e "$CONFIG_PATH")

RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_ID may contain only letters, digits, dot, underscore, and hyphen" >&2
    exit 2
fi
CONFIG_STEM=$(basename "$CONFIG_PATH")
CONFIG_STEM=${CONFIG_STEM%.*}
OUTPUT_ROOT=${OUTPUT_ROOT:-$DPAGGZO_RUN_ROOT/experiments/$CONFIG_STEM/$RUN_ID}

mkdir -p "$DPAGGZO_RUN_ROOT/slurm" "$DPAGGZO_RUN_ROOT/experiments"

cd "$DPAGGZO_REPO"
if [[ "$RUN_MODE" == "smoke" ]]; then
    "$PYTHON_BIN" scripts/hpc_preflight.py "$CONFIG_PATH"
else
    MODEL_LINK=$DPAGGZO_REPO/roberta/data/models/roberta-large
    if [[ ! -s "$MODEL_LINK/pytorch_model.bin" ]]; then
        echo "Local RoBERTa-large weights are missing: $MODEL_LINK/pytorch_model.bin" >&2
        echo "Run hpc/andyhpc/stage_assets.sh first." >&2
        exit 2
    fi
    "$PYTHON_BIN" scripts/hpc_preflight.py \
        --require-roberta-data \
        "$CONFIG_PATH"
fi

DPAGGZO_PARTITION=${DPAGGZO_PARTITION:-quad_h200}
if [[ "$RUN_MODE" == "smoke" ]]; then
    DPAGGZO_TIME=${DPAGGZO_TIME:-00:10:00}
    DPAGGZO_CPUS=${DPAGGZO_CPUS:-4}
    DPAGGZO_MEM=${DPAGGZO_MEM:-16G}
    WORKER=$SCRIPT_DIR/gpu-smoke.sbatch
else
    DPAGGZO_TIME=${DPAGGZO_TIME:-2-12:00:00}
    DPAGGZO_CPUS=${DPAGGZO_CPUS:-8}
    DPAGGZO_MEM=${DPAGGZO_MEM:-96G}
    WORKER=$SCRIPT_DIR/dp-aggzo.sbatch
fi

SBATCH_ARGS=(
    --partition "$DPAGGZO_PARTITION"
    --nodes 1
    --ntasks 1
    --gres gpu:1
    --cpus-per-task "$DPAGGZO_CPUS"
    --mem "$DPAGGZO_MEM"
    --time "$DPAGGZO_TIME"
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
)
if [[ -n "${DPAGGZO_ACCOUNT:-}" ]]; then
    SBATCH_ARGS+=(--account "$DPAGGZO_ACCOUNT")
fi
if ((TEST_ONLY)); then
    SBATCH_ARGS+=(--test-only)
fi

EXPORTS="ALL,DPAGGZO_REPO=$DPAGGZO_REPO,DPAGGZO_ENV=$DPAGGZO_ENV,CONFIG_PATH=$CONFIG_PATH,RUN_MODE=$RUN_MODE,RUN_ID=$RUN_ID,OUTPUT_ROOT=$OUTPUT_ROOT"
SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}

printf 'mode=%s partition=%s time=%s cpus=%s mem=%s\n' \
    "$RUN_MODE" "$DPAGGZO_PARTITION" "$DPAGGZO_TIME" "$DPAGGZO_CPUS" "$DPAGGZO_MEM"
printf 'config=%s\noutput=%s\n' "$CONFIG_PATH" "$OUTPUT_ROOT"
"$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" "$WORKER"
