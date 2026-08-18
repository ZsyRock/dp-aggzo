#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/env.sh"

TEST_ONLY=0
case "${1:-}" in
    "") ;;
    --test-only) TEST_ONLY=1 ;;
    -h|--help)
        echo "Usage: hpc/andyhpc/submit_paper_main_reproduction.sh [--test-only]"
        exit 0
        ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac

CONFIGS=(
    hpc/andyhpc/configs/mnli_dpzero_n1_eps2_analysis_test.yaml
    hpc/andyhpc/configs/mnli_dpaggzo_n64_eps05_analysis_test.yaml
    hpc/andyhpc/configs/mnli_dpaggzo_n64_eps1_analysis_test.yaml
    hpc/andyhpc/configs/mnli_dpzero_n1_eps6_analysis_test.yaml
    hpc/andyhpc/configs/mnli_dpaggzo_n64_eps6_analysis_test.yaml
)

cd "$DPAGGZO_REPO"
"$PYTHON_BIN" scripts/hpc_preflight.py --require-roberta-data "${CONFIGS[@]}"

RUN_ID=${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short=8 HEAD)}
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_ID contains unsupported characters: $RUN_ID" >&2
    exit 2
fi
PROFILE_ROOT=$DPAGGZO_RUN_ROOT/experiments/paper-main-reproduction
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROFILE_ROOT/$RUN_ID}
SOURCE_SNAPSHOT=$OUTPUT_ROOT/source_snapshot

if ((TEST_ONLY == 0)); then
    if ! mkdir -m 700 -p "$OUTPUT_ROOT" || [[ -e "$SOURCE_SNAPSHOT" ]]; then
        echo "Refusing to overwrite source snapshot: $SOURCE_SNAPSHOT" >&2
        exit 2
    fi
    install -d -m 700 "$SOURCE_SNAPSHOT"
    rsync -a --exclude='.pytest_cache/' --exclude='__pycache__/' \
        "$DPAGGZO_REPO/" "$SOURCE_SNAPSHOT/"
    "$PYTHON_BIN" "$SOURCE_SNAPSHOT/hpc/andyhpc/write_main_reproduction_manifest.py" \
        --repo "$SOURCE_SNAPSHOT" --output-root "$OUTPUT_ROOT"
else
    SOURCE_SNAPSHOT=$DPAGGZO_REPO
fi

PARTITION=${DPAGGZO_PARTITION:-a100}
TIME_LIMIT=${DPAGGZO_TIME:-1-16:00:00}
CPUS=${DPAGGZO_CPUS:-4}
MEMORY=${DPAGGZO_MEM:-32G}
mkdir -p "$DPAGGZO_RUN_ROOT/slurm" "$PROFILE_ROOT"

SBATCH_ARGS=(
    --parsable
    --job-name dpaggzo-main-repro
    --partition "$PARTITION"
    --nodes 1
    --ntasks 1
    --gres gpu:1
    --cpus-per-task "$CPUS"
    --mem "$MEMORY"
    --time "$TIME_LIMIT"
    --output "$DPAGGZO_RUN_ROOT/slurm/%x-%j.out"
    --error "$DPAGGZO_RUN_ROOT/slurm/%x-%j.err"
)
if [[ -n "${DPAGGZO_ACCOUNT:-}" ]]; then
    SBATCH_ARGS+=(--account "$DPAGGZO_ACCOUNT")
fi
if ((TEST_ONLY)); then
    SBATCH_ARGS+=(--test-only)
fi

printf 'profile=paper-main-reproduction-mnli-gaps\n'
printf 'resources=one_node,one_A100,one_task,sequential_lanes\n'
printf 'lanes=%s\n' "${CONFIGS[*]}"
printf 'partition=%s cpus=%s mem=%s time=%s\n' \
    "$PARTITION" "$CPUS" "$MEMORY" "$TIME_LIMIT"
printf 'output=%s\nsource_snapshot=%s\n' "$OUTPUT_ROOT" "$SOURCE_SNAPSHOT"

EXPORTS="ALL,DPAGGZO_REPO=$SOURCE_SNAPSHOT,DPAGGZO_ENV=$DPAGGZO_ENV,OUTPUT_ROOT=$OUTPUT_ROOT"
SBATCH_BIN=${DPAGGZO_SBATCH_BIN:-sbatch}
if ! submission=$("$SBATCH_BIN" "${SBATCH_ARGS[@]}" --export "$EXPORTS" \
    "$SOURCE_SNAPSHOT/hpc/andyhpc/paper-main-reproduction-a100.sbatch"); then
    if ((TEST_ONLY == 0)); then
        printf 'sbatch failed at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
            >"$OUTPUT_ROOT/submission_failed.txt"
    fi
    exit 1
fi
printf '%s\n' "$submission"
if ((TEST_ONLY == 0)); then
    printf '%s\n' "$submission" >"$OUTPUT_ROOT/slurm_job_id.txt"
fi
