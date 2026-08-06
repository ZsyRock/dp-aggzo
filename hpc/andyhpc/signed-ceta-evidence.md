# Signed SlaClip coupled-C/eta evidence allocation

This profile answers a narrower question than a full adaptive training claim:
does the existing Signed release preserve enough information about a useful
one-step loss objective to justify implementing a release-only online
controller? It is an owner-only **NON-PRIVATE** experiment because frozen
oracle snapshots retain exact per-example DP-ZO coefficients and
counterfactual losses.

## One allocation

The launcher submits exactly one non-array Slurm job to `l40`. The default job
requests one non-exclusive node, two L40 GPUs, 16 CPU cores, 192000 MB memory,
and the partition maximum of 2.5 days. Four single-GPU lanes run in two waves
inside that allocation with `srun`; the scripts never call `sbatch` from a
compute node.  The smaller, non-exclusive allocation was selected because a
live queue probe could start it immediately, while the available A100 profiles
had substantially later predicted starts.  The measured 33.8 GB peak of the
preceding OPT-1.3B pilot fits in an L40's 48 GB memory.

```bash
cd "$HOME/src/dp-aggzo"
hpc/andyhpc/signed-ceta-evidence-submit.sh --test-only
hpc/andyhpc/signed-ceta-evidence-submit.sh
```

## Preregistered sequence

1. **Offline replay.** Replay the historical two-A100 pilot and run controller,
   replay, and HPC contract tests. The old selector must reproduce every
   logged selection exactly. This is an implementation gate, not evidence of
   utility.
2. **Frozen oracle gold.** Run a 2x2 factorial design with
   `C0 in {10,40}` and `eta0 in {2e-6,8e-6}` in two two-lane waves. All other seed
   streams are paired. Each lane records empirical one-step loss surfaces,
   exact raw-moment predictions, K=40 noiseless Signed reconstruction, and
   actual noisy Signed shadow releases. The broad grids cover 0.0625x--8x the
   initial controls; boundary optima are reported as right-censored and fail
   the surface-quality subgate rather than changing the grid after observing
   private diagnostics.
3. **Corrected raw live ablation.** This stage runs only if all frozen gates
   pass. Four paired lanes compare fixed, C-only, an eta-component ablation,
   and coupled joint control from `(C0,eta0)=(10,2e-6)`. This is the established
   controlled K=1 repository pair and reproduces the prior failed pilot's
   starting point; the paper does not publish an OPT/SQuAD K=1 tuple. The eta-component
   lane applies the eta component of the joint proposal while holding C; it
   is an attribution experiment, not an independently derived eta optimum.
   Candidate C values are geometric
   (`exp` of fixed log offsets). Log-EMA is 0.1, the per-update C change is at
   most 10%, and the eta change is at most 25%.
4. **Release-only Signed online.** It is explicitly recorded as blocked. The
   authoritative research plan does not permit this stage until the previous
   gates pass and a loss-coupled release-only controller has been separately
   implemented and audited. The existing MSE controller is not substituted.

The frozen gate has three parts:

- A: enough valid empirical surfaces and at most 25% right-censored loss
  optima;
- B: median Spearman correlation between exact raw-moment score and negative
  eta-optimized one-step loss is at least 0.3;
- C: K=40 noiseless rho reconstruction has at most 10% median relative error
  and at least 0.5 top-1 loss-selection agreement; the analytically debiased
  noisy shadow has median Signed-vs-raw rho Spearman at least 0.3 and top-1
  loss-selection agreement at least 0.4. State metrics require 75% coverage
  and noisy-repeat metrics require 80% coverage. Top-3 overlap is retained
  only as a descriptive statistic because, with four common candidates, its
  random-ranking expectation is already 0.75.

These are necessary screening thresholds, not proof of final-task utility.
Failure is preserved as a valid negative result and prevents a longer live or
online claim.  The 40-step live gate additionally checks that the actual
raw-affine Signed shadow reconstructs the raw common-visible **joint**
`(C,eta)` proposal: at least 60% valid pairs, at least 60% C agreement,
at least 60% eta-zero-pattern agreement, and defined joint distances for at
least 60% of all available pairs. Median joint log-distance must be at most
`log(1.25)`, and mean distance at most `log(1.5)`. Both-zero eta selections
have zero eta distance; exactly one
zero is an explicit disagreement with undefined log distance.  The
corresponding noiseless K=40 comparison requires at least 75% valid pairs,
75% eta-zero-pattern agreement, defined joint distances for at least 75% of
all available pairs, and median joint log-distance at most 0.05. The live
joint trajectory must also be non-inferior in AUC, final loss, and paired
step-win rate to fixed, C-only,
and eta-component lanes. Thus a passing status cannot be produced from C
ranking alone or by silently omitting zero-eta mismatches.

## Artifacts and resume

The launcher copies a read-only source snapshot and writes an immutable
manifest before submission. The manifest fingerprints the Python executable,
resolved `pip freeze --all` package set, and Conda history, so a long queue
delay cannot silently change the runtime environment. Every lane has
independent stdout/stderr,
`attempt_history.jsonl`, runtime CUDA metrics, Hugging Face checkpoints,
Signed snapshots, `final_metrics.json`, and `LANE_COMPLETE`. Stage reports are
stored under:

```text
stages/00-offline-replay/
stages/01-frozen-oracle-gold/
stages/02-corrected-raw-live/
stages/03-online-signed/
```

Six hours before the walltime, `SIGUSR1` requests a synchronized checkpoint
from every active lane. The batch shell re-waits and reaps every live `srun`
after a trapped signal rather than mistaking the interrupted shell `wait` for
a finished lane. A complete Stage-0 replay is also reused if interruption
occurs after its files are durable but before stage status is recorded. The
source commit and checkout-tree hash are exported from the immutable manifest
into every trainer event. Resume uses the same immutable source and manifest:

```bash
hpc/andyhpc/signed-ceta-evidence-submit.sh --resume /scratch/$USER/runs/dp-aggzo/experiments/signed-ceta-evidence/RUN_ID
```

Completed lanes and stages are skipped. Each lane is classified independently
on resume: a checkpointed lane resumes, while a later-wave lane that never
started begins fresh. Ambiguous partial artifacts fail closed. An incomplete
attempt is never silently overwritten, and a completed run cannot be resumed.
