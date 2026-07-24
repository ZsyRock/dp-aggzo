# OPT oracle-MSE pilot on AndyHPC

This profile runs the paper's smallest OPT baseline (`OPT-1.3B`, SQuAD,
`K=16`, epsilon 2) and performs an owner-only frozen-state oracle analysis.
The real DP-AggZO release still uses the fixed training threshold `C=7.5`.
Counterfactual thresholds are shadow updates only; they are restored before the
real mechanism release and do not change the accountant or training trajectory.

## Preregistered design

- Training: 1,000 steps, `q=0.064`, automatic `B0=64`, delta `1e-5`, learning
  rate `1e-5`, MeZO perturbation `1e-3`, model/data seed 0, direction seed 100.
- Reproducible analysis trajectory: sampler seed 314159 and DP-noise seed
  271828. This mode is explicitly non-private because exact statistics and RNG
  seeds are retained for diagnosis.
- Frozen pre-release states: theta after 0, 100, 500, 900, and 999 committed
  updates. The final theta after update 1,000 is archived separately.
- At every frozen state, the code finds the exact signed-coefficient minimizer
  `C_MSE` and compares `0.25 C_MSE`, `0.5 C_MSE`, `C_MSE`, `1.5 C_MSE`, and
  `2 C_MSE` on four fixed public probe batches.
- Every arm shares eight standard-normal draws and their eight exact negatives.
  Antithetic pairs, not the 16 individual signs, are the within-state Monte
  Carlo units.

This pilot asks whether coefficient MSE and one-step probe loss are aligned. It
does not establish that the MSE-optimal threshold maximizes final task F1; that
would require independent multi-step/full-training branches.

## Submission

Run from the repository root:

```bash
bash hpc/andyhpc/submit_oracle_mse_pilot.sh --test-only
bash hpc/andyhpc/submit_oracle_mse_pilot.sh
```

To queue the full H200 pilot behind a successful smoke job without any manual
handoff, set `DPAGGZO_AFTEROK_JOB_ID` to that numeric Slurm job id. The
submitter emits `--dependency=afterok:<job>`; the expensive pilot therefore
cannot start if the smoke exits unsuccessfully.

```bash
DPAGGZO_AFTEROK_JOB_ID=<smoke_job_id> \
  bash hpc/andyhpc/submit_oracle_mse_pilot.sh
```

`--test-only` asks Slurm to validate the single-H200 request and creates no
formal run directory. A real submission creates exactly one new directory:

```text
/scratch/$USER/runs/dp-aggzo/experiments/oracle-mse-pilot/<run_id>/
```

The submitter refuses to reuse it, copies the complete tracked/untracked dirty
checkout to `source_snapshot/`, and writes an immutable manifest containing the
Git HEAD/status, per-file source hashes, asset hashes, and the full design
above. The compute worker verifies the manifest instead of trusting the legacy
commit pin in `env.sh`. The job uses one allocation, one H200, eight CPUs, 96 GB
RAM, and a 24-hour limit; it launches no child Slurm jobs.

### One-real-step smoke test

Before spending a full allocation, the separate smoke entry point exercises
the actual OPT model, SQuAD loader, one private DP-AggZO update, state-0 oracle
shadow, checkpoint writer, final-theta writer, and result summarizer:

```bash
# H200 is the default and preferred profile.
bash hpc/andyhpc/submit_oracle_mse_smoke.sh --test-only
bash hpc/andyhpc/submit_oracle_mse_smoke.sh

# Explicit A100 alternative.
bash hpc/andyhpc/submit_oracle_mse_smoke.sh --gpu a100 --test-only
bash hpc/andyhpc/submit_oracle_mse_smoke.sh --gpu a100
```

The smoke configuration is fixed at `STEPS=1`, oracle state 0, one antithetic
noise pair, one public probe batch, and final-theta archive state 1. It uses a
single GPU in `dual_h200,quad_h200` by default or the `a100` partition when
selected explicitly. `--test-only` still creates no formal experiment.

Smoke results use the separate Scratch namespace
`experiments/oracle-mse-smoke/<run_id>`. The in-process PyTorch wrapper writes
`runtime_metrics.json`, including monotonic elapsed seconds,
`torch.cuda.max_memory_allocated()` and `torch.cuda.max_memory_reserved()`.
The same values are printed to `stderr.log` and embedded in the final
`completion_status.json`. Completion requires both verified snapshots:
`state-step-000000-initial` and `state-step-000001-final`.

## Results and checkpoints

The model run lives at:

```text
<run_id>/opt1.3b-squad-k16-eps2-seed0/
```

Important files are `stdout.log`, `stderr.log`, `final_metrics.json`,
`oracle_mse_summary.json`, and `oracle_checkpoint_index.json`. Six immutable
snapshot directories live beneath `model_output/oracle_checkpoints/`:

```text
state-step-000000-initial
state-step-000100-early
state-step-000500-middle
state-step-000900-late
state-step-000999-late
state-step-001000-final
```

Each complete snapshot has `METADATA.json`, `MANIFEST.json`, `COMPLETE`, model
state, and analysis notes. The first five also contain the signed coefficients,
directions, common noises, probe batches, and five-arm shadow report. They are
valid for frozen analysis or an explicitly new branch initialization.
Exact resume of the original private trajectory is not yet certified and must
not be claimed from these checkpoints.

At job end, `completion_status.json` is successful only if training and summary
both exit cleanly and all six owner-only snapshots pass size/hash verification.
No artifact from this directory should be treated as a publicly releasable
DP-safe statistic.
