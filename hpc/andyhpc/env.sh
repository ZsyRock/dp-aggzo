#!/usr/bin/env bash

# Shared paths for the AndyHPC deployment of commit a1122e3.  This file only
# exports variables; callers decide which directories to create.
if [[ -f "$HOME/hpc/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/hpc/env.sh"
fi

# Codex's restricted login context can expose the numeric UID as USER even
# though normal SSH and Slurm use the account name.  Recover the stable login
# name without changing USER itself, and repair only numeric scratch defaults.
_DPAGGZO_LOGIN=${SLURM_JOB_USER:-${LOGNAME:-${USER:-}}}
if [[ -z "$_DPAGGZO_LOGIN" || "$_DPAGGZO_LOGIN" =~ ^[0-9]+$ ]]; then
    _DPAGGZO_LOGIN=$(basename -- "$HOME")
fi
if [[ "${SCRATCH:-}" =~ ^/scratch/[0-9]+$ ]]; then
    export SCRATCH=/scratch/$_DPAGGZO_LOGIN
    unset HPC_PROJECTS HPC_DATASETS HPC_ENVS HPC_RUNS
fi

_DPAGGZO_SITE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export DPAGGZO_REPO=${DPAGGZO_REPO:-$(cd -- "$_DPAGGZO_SITE_DIR/../.." && pwd)}
unset _DPAGGZO_SITE_DIR

export SCRATCH=${SCRATCH:-/scratch/$USER}
export HPC_DATASETS=${HPC_DATASETS:-$SCRATCH/datasets}
export HPC_ENVS=${HPC_ENVS:-$SCRATCH/envs}
export HPC_RUNS=${HPC_RUNS:-$SCRATCH/runs}
unset _DPAGGZO_LOGIN

export DPAGGZO_COMMIT=a1122e373781b4da2033cffc6ca330dad3a69881
export DPAGGZO_ENV=${DPAGGZO_ENV:-$HPC_ENVS/dp-aggzo-a1122e3}
export DPAGGZO_DATA_ROOT=${DPAGGZO_DATA_ROOT:-$HPC_DATASETS/dp-aggzo/lm-bff}
export DPAGGZO_RUN_ROOT=${DPAGGZO_RUN_ROOT:-$HPC_RUNS/dp-aggzo}
export DPAGGZO_GLUE_ROOT=${DPAGGZO_GLUE_ROOT:-$DPAGGZO_DATA_ROOT/glue-hf}
export DPAGGZO_MODEL_ROOT=${DPAGGZO_MODEL_ROOT:-$SCRATCH/cache/dp-aggzo/roberta-large-bin}
export DPAGGZO_OPT_MODEL_ROOT=${DPAGGZO_OPT_MODEL_ROOT:-$SCRATCH/cache/dp-aggzo/opt-1.3b}
export DPAGGZO_SQUAD_DATASET=${DPAGGZO_SQUAD_DATASET:-$HPC_DATASETS/dp-aggzo/squad-hf}
export DPAGGZO_PAPER_RUN_ROOT=${DPAGGZO_PAPER_RUN_ROOT:-$DPAGGZO_RUN_ROOT/experiments/paper-smallest-models}
if [[ -z "${DPAGGZO_CACHE_ROOT:-}" ]]; then
    if [[ -w "$SCRATCH/cache" ]]; then
        export DPAGGZO_CACHE_ROOT=$SCRATCH/cache/dp-aggzo
    else
        # Codex's login-node sandbox cannot write Scratch even though normal
        # SSH and Slurm jobs can. This fallback keeps read-only preflight usable
        # without changing the batch-job placement.
        export DPAGGZO_CACHE_ROOT=$HOME/.cache/dp-aggzo
    fi
fi
export PYTHON_BIN=${PYTHON_BIN:-$DPAGGZO_ENV/bin/python}

# Paired configs intentionally use the portable command name `python`.  Put the
# pinned prefix first so the legacy wrapper cannot fall back to a login-node or
# module Python after it resolves the paired configuration.
case ":${PATH:-}:" in
    *":$DPAGGZO_ENV/bin:"*) ;;
    *) export PATH="$DPAGGZO_ENV/bin${PATH:+:$PATH}" ;;
esac
export PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-1}

# Keep the checkout importable even when the Scratch environment is immutable
# to the current execution sandbox. Batch jobs therefore use this exact source
# tree without requiring an editable-install metadata write.
case ":${PYTHONPATH:-}:" in
    *":$DPAGGZO_REPO:"*) ;;
    *) export PYTHONPATH="$DPAGGZO_REPO${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

export HF_HOME=${DPAGGZO_HF_HOME:-$DPAGGZO_CACHE_ROOT/huggingface}
export HF_HUB_CACHE=${DPAGGZO_HF_HUB_CACHE:-$HF_HOME/hub}
export TRANSFORMERS_CACHE=${DPAGGZO_TRANSFORMERS_CACHE:-$HF_HOME/transformers}
export HF_DATASETS_CACHE=${DPAGGZO_HF_DATASETS_CACHE:-$HF_HOME/datasets}
export TORCH_HOME=${DPAGGZO_TORCH_HOME:-$DPAGGZO_CACHE_ROOT/torch}
export HF_HUB_DISABLE_TELEMETRY=${HF_HUB_DISABLE_TELEMETRY:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
