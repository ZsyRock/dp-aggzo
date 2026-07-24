#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

STAGE_DATA=1
STAGE_MODEL=1
case "${1:-}" in
    "") ;;
    --data-only) STAGE_MODEL=0 ;;
    --model-only) STAGE_DATA=0 ;;
    -h|--help)
        echo "Usage: hpc/andyhpc/stage_assets.sh [--data-only|--model-only]"
        exit 0
        ;;
    *)
        echo "Unknown option: $1" >&2
        exit 2
        ;;
esac

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Experiment Python is missing: $PYTHON_BIN" >&2
    exit 2
fi

# These revisions are part of the deployment provenance, alongside the pinned
# DP-AggZO commit and Conda environment.
GLUE_COMMIT=bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c
ROBERTA_COMMIT=722cf37b1afa9454edce342e7895e588b6ff1d59
GIT_LFS_DIR=/iridisfs/ixsoftware/git-lfs/3.6.1/install/bin
if [[ -x "$GIT_LFS_DIR/git-lfs" ]]; then
    export PATH="$GIT_LFS_DIR:$PATH"
elif ! command -v git-lfs >/dev/null 2>&1; then
    echo "git-lfs 3.6.1 is unavailable" >&2
    exit 2
fi

assert_commit() {
    local checkout=$1
    local expected=$2
    local actual
    actual=$(git -C "$checkout" rev-parse HEAD)
    if [[ "$actual" != "$expected" ]]; then
        echo "Asset checkout mismatch: $checkout" >&2
        echo "expected $expected, found $actual" >&2
        exit 2
    fi
}

if ((STAGE_DATA)); then
    mkdir -p "$DPAGGZO_DATA_ROOT"
    if [[ ! -d "$DPAGGZO_GLUE_ROOT/.git" ]]; then
        git clone --depth 1 \
            -c 'lfs.fetchinclude=mnli/**' \
            https://huggingface.co/datasets/nyu-mll/glue \
            "$DPAGGZO_GLUE_ROOT"
    fi
    assert_commit "$DPAGGZO_GLUE_ROOT" "$GLUE_COMMIT"

    MNLI_PARQUET=$DPAGGZO_GLUE_ROOT/mnli/train-00000-of-00001.parquet
    if [[ ! -s "$MNLI_PARQUET" || $(stat -c %s "$MNLI_PARQUET") -lt 50000000 ]]; then
        git -C "$DPAGGZO_GLUE_ROOT" lfs pull \
            --include 'mnli/**' --exclude ''
    fi
    if [[ $(stat -c %s "$MNLI_PARQUET") -lt 50000000 ]]; then
        echo "MNLI Parquet is still an LFS pointer: $MNLI_PARQUET" >&2
        exit 2
    fi

    TARGET=$DPAGGZO_REPO/roberta/data/k-shot-1k-test/MNLI/512-42
    "$PYTHON_BIN" "$SCRIPT_DIR/prepare_mnli.py" \
        --source "$DPAGGZO_GLUE_ROOT/mnli" \
        --output "$TARGET" \
        --k 512 \
        --seed 42
    printf 'MNLI data ready: %s\n' "$TARGET"
fi

if ((STAGE_MODEL)); then
    mkdir -p "$(dirname -- "$DPAGGZO_MODEL_ROOT")"
    if [[ ! -d "$DPAGGZO_MODEL_ROOT/.git" ]]; then
        git clone --depth 1 \
            -c lfs.fetchinclude=pytorch_model.bin \
            https://huggingface.co/FacebookAI/roberta-large \
            "$DPAGGZO_MODEL_ROOT"
    fi
    assert_commit "$DPAGGZO_MODEL_ROOT" "$ROBERTA_COMMIT"

    MODEL_WEIGHTS=$DPAGGZO_MODEL_ROOT/pytorch_model.bin
    if [[ ! -s "$MODEL_WEIGHTS" || $(stat -c %s "$MODEL_WEIGHTS") -lt 1000000000 ]]; then
        git -C "$DPAGGZO_MODEL_ROOT" lfs pull \
            --include pytorch_model.bin --exclude ''
    fi
    if [[ $(stat -c %s "$MODEL_WEIGHTS") -lt 1000000000 ]]; then
        echo "RoBERTa weights are still an LFS pointer: $MODEL_WEIGHTS" >&2
        exit 2
    fi

    MODEL_LINK=$DPAGGZO_REPO/roberta/data/models/roberta-large
    mkdir -p "$(dirname -- "$MODEL_LINK")"
    if [[ -e "$MODEL_LINK" && ! -L "$MODEL_LINK" ]]; then
        echo "Refusing to replace non-symlink model path: $MODEL_LINK" >&2
        exit 2
    fi
    ln -sfn "$DPAGGZO_MODEL_ROOT" "$MODEL_LINK"

    "$PYTHON_BIN" - "$MODEL_LINK" <<'PY'
import sys
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

root = Path(sys.argv[1])
config = AutoConfig.from_pretrained(str(root), local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(
    str(root), local_files_only=True, use_fast=False
)
print(
    "model_ready={} architecture={} vocab={} weight_bytes={}".format(
        root,
        config.model_type,
        len(tokenizer),
        (root / "pytorch_model.bin").stat().st_size,
    )
)
PY
    sha256sum "$MODEL_WEIGHTS"
fi
