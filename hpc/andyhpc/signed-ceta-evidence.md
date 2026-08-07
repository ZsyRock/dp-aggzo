# Signed SlaClip coupled-C/eta evidence allocation

This profile answers a narrower question than a full adaptive training claim:
does the existing Signed release preserve enough information about a useful
one-step loss objective to justify implementing a release-only online
controller? It is an owner-only **NON-PRIVATE** experiment because frozen
oracle snapshots retain exact per-example DP-ZO coefficients and
counterfactual losses.

## One allocation

The launcher submits exactly one non-array Slurm job to `a100`. The default job
requests one non-exclusive node, one 80 GB A100, six CPU cores, 64000 MB host
memory, and a 36-hour walltime. All four single-GPU lanes run sequentially in
four waves inside that allocation with `srun`; the scripts never call `sbatch`
from a compute node. This right-sized request avoids waiting for several GPUs
that the single-lane implementation cannot use concurrently. The measured
33.8 GB peak of the preceding OPT-1.3B pilot leaves ample A100 memory margin.
A live `sbatch --test-only` probe gave the same predicted start for 12-, 24-,
36-, and 48-hour single-A100 requests, so 36 hours adds checkpoint margin
without a currently visible backfill penalty.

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
   `C0 in {10,40}` and `eta0 in {2e-6,8e-6}` in four sequential waves. All
   other seed streams are paired. Each lane records empirical one-step loss
   surfaces, exact raw-moment predictions, K=40 noiseless Signed
   reconstruction, and actual noisy Signed shadow releases. The oracle surface
   spans
   `C/C0 in {0.0625,...,32}` and
   `eta/eta0 in {0,0.125,...,8,16,32,64}`. Boundary optima are reported as
   right-censored and fail the surface-quality subgate rather than changing
   the grid after observing private diagnostics. Because the Cartesian grid
   contains 198 points. It includes every exact
   `C/1.25, C, 1.25*C` triple used by the expansion analysis, so the primary
   local loss action never depends on interpolation. The gold loss/noise
   repeats are reduced from 32/64 to 12/24 and the
   live repeats from 8/16 to 4/8. This keeps the dominant counterfactual-loss
   work per saved state close to the previous budget while retaining
   antithetic pairs. Explicit snapshot scheduling also reduces the number of
   saved states from the previous run's accidental 28 to 12.
   The Signed release repeats remain 512/128 because estimating single-release
   selection reliability is the purpose of the experiment. Checkpoint fraction
   zero is passed explicitly, preventing the command-line default fractions
   from being re-enabled by an empty shell value.
3. **Signed expansion analysis.** In the same Slurm allocation, after all
   frozen lanes finish, `scripts/analyze_signed_ceta_expansion.py` evaluates
   observation-window multipliers `{1,1.25,1.5625,2,4}`, noise fractions
   `{0,0.25,0.5,1}`, and a multiplicative action factor of 1.25. Actual
   Gaussian noise (`noise_fraction=1`) and one release per state form the
   primary result; repeated releases characterize the selection distribution
   and are not treated as free releases in a private run. This analysis tests
   whether a conservative `decrease/hold/expand` action is recoverable. It
   does not claim that a window-external optimum is identified. The oracle
   action compares the eta-optimized loss at `C/1.25`, `C`, and `1.25*C`, so
   it is a local coupled-C/eta target rather than a fixed-eta C-only target;
   the separate Gate-B eta-anchor checks remain required because the Signed
   action estimator does not receive an oracle eta at deployment.
4. **Corrected raw live ablation.** This stage runs only if all frozen gates
   pass. Four paired lanes compare fixed, C-only, an eta-component ablation,
   and coupled joint control from `(C0,eta0)=(10,2e-6)`. This is the established
   controlled K=1 repository pair and reproduces the prior failed pilot's
   starting point; the paper does not publish an OPT/SQuAD K=1 tuple. The
   eta-component lane applies the eta component of the joint proposal while
   holding C; it is an attribution experiment, not an independently derived
   eta optimum. Candidate C values are geometric
   (`exp` of fixed log offsets). Log-EMA is 0.1, the per-update C change is at
   most 10%, and the eta change is at most 25%.
5. **Release-only Signed online.** It is explicitly recorded as blocked. The
   authoritative research plan does not permit this stage until the previous
   gates pass and a loss-coupled release-only controller has been separately
   implemented and audited. The existing MSE controller is not substituted.

The frozen gate has three parts:

- A: enough valid empirical surfaces and at most 25% right-censored loss
  optima;
- B: median Spearman correlation between exact raw-moment score and negative
  eta-optimized one-step loss is at least 0.3;
- C: the preregistered primary estimator is the PAVA/plugin post-processing of
  one joint release at the actual Gaussian noise and current observation
  window. At least eight frozen states and 90% valid release decisions are
  required. Each of `decrease/hold/expand` needs support from at least three
  distinct states; release repeats never count as extra states. Balanced
  action accuracy must be at least 0.60, and overall accuracy must exceed both
  0.55 and the majority-action baseline by 0.10. On oracle-move states, mean
  available loss headroom must be at least `5e-4` and selected-action regret
  at most half that headroom. Mean loss may not exceed hold, at least 60% of
  actions must be non-worse than hold, and at least 55% must strictly improve
  when the oracle says to move.

Dense-grid Signed-vs-raw Spearman, top-1 selection, the raw analytically
debiased estimator, and zero/partial-noise ablations remain in the report but
are not the action go/no-go criterion. This matters because a controller may
recover a useful coarse action even when it cannot reproduce the complete
ordering of forty closely spaced thresholds.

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

The expansion analysis is stored below
`stages/01-frozen-oracle-gold/signed-ceta-expansion/analysis/` as
`aggregate.json` and `per_state.jsonl`. An interrupted partial analysis is
quarantined under that Slurm attempt before being recomputed.

Two hours before the walltime, `SIGUSR1` requests a synchronized checkpoint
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
