# DP-AggZO on AndyHPC

This deployment is pinned to branch `codex/diagnostic-hpc-ready`, commit
`a1122e373781b4da2033cffc6ca330dad3a69881`. The Git checkout and the small
generated few-shot split stay in Home; the Conda environment, full source
dataset, model weights, temporary files, logs, and results stay under
`/scratch/$USER`.

## Installed layout

- Repository: `$HOME/src/dp-aggzo`
- Environment: `/scratch/$USER/envs/dp-aggzo-a1122e3`
- Official GLUE source: `/scratch/$USER/datasets/dp-aggzo/lm-bff/glue-hf`
- Generated MNLI split: `$HOME/src/dp-aggzo/roberta/data/k-shot-1k-test`
- Offline RoBERTa-large: `/scratch/$USER/cache/dp-aggzo/roberta-large-bin`
- Hugging Face cache: `/scratch/$USER/cache/dp-aggzo/huggingface`
- Runs and Slurm logs: `/scratch/$USER/runs/dp-aggzo`

Load the common variables in an interactive shell with:

```bash
source "$HOME/src/dp-aggzo/hpc/andyhpc/env.sh"
```

## Rebuild the environment

```bash
cd "$HOME/src/dp-aggzo"
source "$HOME/hpc/env.sh"
module purge
module load conda/python3
conda env create \
  --prefix "$HPC_ENVS/dp-aggzo-a1122e3" \
  --file environments.yml
```

The AndyHPC launcher exports the pinned checkout through `PYTHONPATH`, so an
editable install is not required. This also makes the exact source tree used by
each job explicit in the resolved manifest.

## Stage public data and model weights

```bash
cd "$HOME/src/dp-aggzo"
hpc/andyhpc/stage_assets.sh
```

The script pins the official GLUE snapshot at
`bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`, generates only the MNLI
512-shot/seed-42 split required by the n=64 configs, and pins the
RoBERTa-large snapshot at `722cf37b1afa9454edce342e7895e588b6ff1d59`.
Only `pytorch_model.bin` is materialized because the locked Transformers 4.28.1
environment does not include the optional Safetensors package. Unused
TensorFlow, Flax, ONNX, and Safetensors copies stay as tiny Git-LFS pointers.
Compute jobs use a local
symlink and therefore do not need internet access. Re-running is idempotent.

The official LM-BFF Git repository does not contain its data archive. This
deployment instead pins the NYU `nyu-mll/glue` Hugging Face snapshot, retains
the source row order, sentences, labels, and LM-BFF sampling procedure, and
records all source/output SHA-256 values in `source_manifest.json`. Parse and
genre columns unused by this frontend are intentionally blank.

## Validate without consuming a GPU

```bash
cd "$HOME/src/dp-aggzo"
source hpc/andyhpc/env.sh
"$PYTHON_BIN" -m pytest -q
"$PYTHON_BIN" scripts/hpc_preflight.py \
  --require-roberta-data \
  hpc/andyhpc/configs/mnli_dpaggzo_n64_analysis.yaml
"$PYTHON_BIN" scripts/run_paired.py \
  hpc/andyhpc/configs/mnli_dpaggzo_n64_analysis.yaml \
  --dry-run \
  --output-root /tmp/dp-aggzo-dry-run
hpc/andyhpc/submit.sh smoke --test-only
hpc/andyhpc/submit.sh pair --test-only
```

## Submit work

The recommended command enters the scheduler once, then runs the matched
baseline and SlaClip arms sequentially in the same allocation:

```bash
hpc/andyhpc/submit.sh pair
```

Individual arms are also available:

```bash
hpc/andyhpc/submit.sh baseline
hpc/andyhpc/submit.sh slaclip
```

The default config is `mnli_dpaggzo_n64_analysis.yaml`, which writes exact
non-private diagnostic statistics for research analysis. Its complete output
directory is not a DP release artifact. To use privacy-safe event logging:

```bash
CONFIG_PATH=hpc/andyhpc/configs/mnli_dpaggzo_n64.yaml \
  hpc/andyhpc/submit.sh pair
```

Useful overrides:

```bash
DPAGGZO_PARTITION=quad_h200 hpc/andyhpc/submit.sh pair --test-only
DPAGGZO_ACCOUNT=ecs hpc/andyhpc/submit.sh pair --test-only
RUN_ID=mnli-n64-seed42 hpc/andyhpc/submit.sh pair
```

The current `ans1v23` association is account `ecs`, default QoS `ecsgpu`.
`quad_h200`, `dual_h200`, and `a100` are active and do not deny that account;
all have a 60-hour partition limit. The launcher defaults to one `quad_h200`
GPU and the full 60-hour limit because the training code is single-GPU and the
paired launcher is fresh-run only. It does not request a second idle GPU.

The launcher is intentionally fresh-run only. Use a new `RUN_ID` after an
interruption; do not point a new job at a partial output directory. A joint
release of both trained arms also requires composition of their privacy loss.

After a job, inspect it with:

```bash
squeue -u "$USER"
sacct -j JOB_ID
seff JOB_ID
```

## Fresh factorized Signed local-action audit

The fresh-state screening audit uses one A100 and one non-array allocation.
Its nine seeded lanes, compact single-release analysis, and split C/eta/joint
gates all execute inside that allocation:

```bash
hpc/andyhpc/submit_factorized_local_action.sh --test-only
hpc/andyhpc/submit_factorized_local_action.sh
```

Resume an interrupted run without changing its manifest or source snapshot:

```bash
hpc/andyhpc/submit_factorized_local_action.sh --resume /scratch/$USER/runs/dp-aggzo/experiments/factorized-local-action/RUN_ID
```

This is an owner-only non-private oracle diagnostic. A passing C-only gate
authorizes a later C-only causal pilot; a separately passing paired-action gate
authorizes a joint C/eta pilot conditional on the initial eta calibration. See
`docs/FACTORIZED_LOCAL_ACTION_AUDIT.md`.
