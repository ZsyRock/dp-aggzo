# AndyHPC Signed-SlaClip oracle feasibility entry point

This entry point is ready for the first real GPU integration run of the
owner-only Signed-SlaClip feasibility diagnostic.  It does **not** enable the
online Signed-SlaClip controller: the live one-step model trajectory remains
the fixed-`C=10`, scalar (`n=1`) DP-ZO baseline.  The frozen-state branches
observe exact per-example scales, use reproducible Gaussian draws, and are
therefore **NON-PRIVATE**.  Keep the complete output owner-only; neither its
nominal epsilon nor its artifacts are a DP release claim.

## Default smoke profile

The default profile uses one H200 GPU in one Slurm allocation:

- OPT-1.3B on the staged offline SQuAD dataset;
- `METHOD=baseline`, one zeroth-order direction, `C=10`, `lr=2e-6`, and
  finite-difference epsilon `1e-3`;
- one real training update and a frozen initial-state (`state_step=0`) oracle
  analysis;
- `C/C_baseline = {0.5, 1, 2}` and `eta/eta_train = {0.5, 1, 2}`;
- 32 total loss/noise repeats, 32 simulated Signed-SlaClip releases, one public
  probe batch, and three finite-difference radii;
- eight Signed-SlaClip bins for the smoke only;
- paired common random numbers, antithetic noise, quadratic fitting, noiseless
  and noisy signed reconstruction, and the i.i.d.-batch MSE proxy;
- no raw-scale persistence;
- the online Signed-SlaClip controller, legacy oracle training controller, and
  legacy every-step oracle are all disabled.

`C=10` and `lr=2e-6` are controlled K=1 feasibility settings.  They are not
presented as an OPT/SQuAD K=1 tuple specified by the DP-AggZO paper.

## Preflight and submission

From the repository root, ask Slurm to validate the request without creating a
formal source snapshot or run directory:

```bash
bash hpc/andyhpc/submit_signed_oracle_smoke.sh --gpu h200 --test-only
```

Submit the default H200 job only after the code/tests and offline assets pass:

```bash
bash hpc/andyhpc/submit_signed_oracle_smoke.sh --gpu h200
```

The explicit A100 fallback is:

```bash
bash hpc/andyhpc/submit_signed_oracle_smoke.sh --gpu a100
```

H200 uses `dual_h200,quad_h200` and `gpu:h200:1`; A100 uses `a100` and
`gpu:a100:1`.  `DPAGGZO_PARTITIONS`, `DPAGGZO_TIME`, `DPAGGZO_CPUS`,
`DPAGGZO_MEM`, and `DPAGGZO_ACCOUNT` retain the normal AndyHPC overrides.
There is exactly one `srun` inside the allocation and no nested `sbatch`, so
the diagnostic branches do not repeatedly return to the queue.

The submitter copies the complete dirty Git-visible checkout to a unique
per-run `source_snapshot`, fingerprints it and the staged OPT/SQuAD assets in
`submission_manifest.json`, then removes write permission from the source
snapshot.  The worker verifies those hashes before starting.  Output roots,
state artifacts, logs created by the worker, and manifests use owner-only
permissions. Existing output directories and manifest files are never reused.

## Required completion contract

The run directory is

```text
$OUTPUT_ROOT/opt1.3b-squad-k1-c10-signed-oracle-smoke-seed0/
```

The diagnostic writes states below `signed_oracle_output/oracle_checkpoints/`.
Every scheduled `state-step-*-signed-*` directory must contain:

```text
COMPLETE
analysis/signed_oracle_report.json
analysis/loss_surface_replicates.jsonl
analysis/per_c_summary.jsonl
analysis/signed_reconstruction.jsonl
```

The batch job succeeds only if the manifest finalizer verifies at least one
complete state, all scheduled state steps, valid nonempty JSONL streams, the
report JSON, CUDA runtime metrics, final metrics, and owner-only permissions.
It writes `signed_oracle_checkpoint_index.json` in the run directory and
`completion_status.json` at the output root.  A global aggregate or plot is not
required from this training entry point; those are downstream analysis
products.

Generate all CSV summaries and the eight protocol plots after completion:

```bash
STATE_DIR="$OUTPUT_ROOT/opt1.3b-squad-k1-c10-signed-oracle-smoke-seed0/signed_oracle_output/oracle_checkpoints/state-step-000000-signed-initial"
python scripts/analyze_signed_oracle_feasibility.py \
  "$STATE_DIR" \
  --output-dir "$OUTPUT_ROOT/signed-oracle-analysis" --plots
```

For a multi-state run, pass all desired `state-step-*-signed-*` directories as
positional inputs.  The analyzer refuses to overwrite an existing output
directory unless `--overwrite` is supplied and preserves the owner-only
NON-PRIVATE classification.

## Expanded feasibility example

The same entry point can retain several frozen states while keeping a single
training allocation.  A serious feasibility run should use the established
`K=40` signed sketch and at least 200 repeats for both loss/noise and signed
release simulation.  For example:

```bash
SIGNED_ORACLE_TRAINING_STEPS=1000 \
SIGNED_ORACLE_STEPS=0,100,500,900,999 \
SIGNED_ORACLE_CHECKPOINT_FRACTIONS= \
SIGNED_ORACLE_C_MULTIPLIERS=0.25,0.5,1,1.5,2,3,4 \
SIGNED_ORACLE_ETA_MULTIPLIERS=0.25,0.5,1,2,4 \
SIGNED_ORACLE_NUM_BINS=40 \
SIGNED_ORACLE_NUM_NOISE_REPEATS=200 \
SIGNED_ORACLE_SIGNED_RELEASE_REPEATS=200 \
SIGNED_ORACLE_EVAL_NUM_BATCHES=4 \
DPAGGZO_TIME=24:00:00 \
bash hpc/andyhpc/submit_signed_oracle_smoke.sh --gpu h200
```

Explicit steps and fractional checkpoints are unioned and de-duplicated.  Each
must resolve to a completed-step state in `[0, max_steps)`.  The manifest
records the resolved state list and exact grids before the allocation starts.
The expanded run is still a local frozen-state utility experiment: correlation
between the signed-moment score and one-step loss does not by itself prove
monotonic final validation utility or causal optimality of the score.
