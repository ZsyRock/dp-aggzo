# K=1 fixed-C10 broad-grid one-step loss experiment

This owner-only experiment follows six independent OPT-1.3B/SQuAD K=1
DP-ZO trajectories for 1,000 optimizer steps.  The real mechanism uses
`C=10` at every step.  The exact oracle MSE threshold is diagnostic only and
must never replace the threshold used by the real release.

The experiment is **NON-PRIVATE as an artifact**.  The fixed-C training path
still invokes the original Gaussian mechanism and accountant exactly once per
real optimizer step, but the owner-only analysis streams retain exact private
batch statistics and use reproducible diagnostic RNG.  Counterfactual shadow
branches do not invoke the accountant or alter the real model/RNG state.

## Every-step comparison

Before each real update, the experiment freezes `theta_t`, the realized
Poisson minibatch, the public random direction `z_t`, learning rate, and a
fixed public probe batch.  It computes the exact realized-batch
coefficient-MSE minimizer `C_MSE,t` and compares:

```text
0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4 × C_MSE,t
absolute C = 10
```

If a relative arm happens to equal 10 numerically, it and the explicitly
labelled absolute `C=10` arm are both retained.  This preserves the
preregistered absolute audit point instead of silently dropping it.

At every state, each C arm is evaluated with two common-random-number
antithetic Gaussian pairs.  The dense tier always uses the same first cached
public probe batch (`fixed_prefix`), so its absolute loss series is comparable
across optimizer steps.  Every compact record includes the individual draw
losses, pair means, mean loss, coefficient-MSE decomposition, and the
same-state unclipped non-DP MeZO loss.  The owner-full stream additionally
retains the exact raw scalar coefficients.

The same 17 preregistered states used by the v3 study receive a stronger check:

```text
0,1,2,5,10,20,50,100,200,300,400,500,600,700,800,900,999
```

These states retain the historical five-arm grid
`{0.25,0.5,1,1.5,2} × C_MSE`, use 16 antithetic pairs, and use all four fixed
public probe batches.  Keeping this tier on the already validated schema makes
it directly comparable with v3.  The dense broad-grid winner is a noisy
descriptive estimate; the strong tier provides a lower-Monte-Carlo-noise check
around `C_MSE` but does not evaluate the absolute C=10 or 3×/4× arms.

## What “non-DP MeZO loss” means

`non_dp_mezo_realized_batch` is the primary local reference.  From the same
frozen `theta_t`, it applies the unclipped, noiseless coefficient
`sum_i Delta_i / B_realized` along the same direction and evaluates the same
probe data.  It is not a separately trained non-DP trajectory and should not
be mislabeled as one.

For every C, the output therefore supports direct plots of:

- one-step probe loss and all noise draws;
- loss change from frozen `theta_t`;
- loss distance to same-state non-DP MeZO;
- coefficient MSE, clipping bias squared, and Gaussian noise variance;
- the observed grid loss winner and the regret of `C_MSE`.

The 1,000 states within one trajectory are dependent.  Population-level
intervals first reduce each trajectory to one row and use only the six
trajectory rows as independent units.

## Fixed execution profile

One `quad_h200` allocation requests one node, two H200 GPUs, two tasks, eight
CPUs per task, 192 GB host memory, and 24 hours.  A real five-update preflight
runs in the allocation, then two lanes each run three trajectories.  Only
trajectory 00 retains the 250/500/750/1000 Trainer checkpoints; trajectories
01–05 retain one checkpoint each.  The pinned pretrained asset is the exact
state-step-zero source.

By default, submission uses `afterany:1329532` so it cannot contend with the
currently running two-H200 v3 experiment.  Override the runtime dependency
without changing the scientific manifest:

```bash
DPAGGZO_C10_DEPENDENCY_JOB_ID=none \
  bash hpc/andyhpc/submit_k1_c10_loss_grid.sh
```

Placement check and formal submission:

```bash
bash hpc/andyhpc/submit_k1_c10_loss_grid.sh --test-only
bash hpc/andyhpc/submit_k1_c10_loss_grid.sh
```

Each formal submission creates a fresh Scratch run directory under
`experiments/k1-fixed-c10-broad-grid`, an immutable source snapshot, asset and
source hashes, a seed table, owner-only JSONL streams, per-trajectory audits,
aggregate reports, a long CSV with one row per step/C arm, a draw-level CSV,
and a final completion record.  The finalizer rejects a
run unless all six compact/full streams contain states 0–999, the probe hash
is fixed within each trajectory, the real mechanism threshold is 10 at every
recorded step, and the oracle controller remains disabled.

## Interpretation limit

This design tests whether coefficient MSE is a useful local utility surrogate
on states visited by a deliberately low fixed threshold.  It does not prove
that MSE-minimizing C must minimize one-step loss, and neither one-step result
alone establishes final SQuAD F1 or general utility.
