# Signed SlaClip coupled-C/eta evidence protocol

This document preregisters the staged, owner-only experiment used to decide
whether Signed SlaClip contains enough information for a useful lag-one
clipping-threshold and learning-rate controller.  Every phase that retains
raw per-example scales or scans counterfactual losses is **NON-PRIVATE**.  A
successful diagnostic is evidence for a later release-only implementation;
it is not itself a differential-privacy claim.

## Mechanism and units

The scalar (`n=1`) OPT path uses the standard, unnormalised coefficient units.
For a Poisson-sampled batch and public expected-batch normaliser `B0=qN`, the
first coordinate released by the implementation is

```text
G_C = sum_i clip_C(Delta_i) / B0 + (sigma C / B0) Z.
```

The direct MeZO update is `theta <- theta - eta G_C z`, followed by the
repository's separately logged decoupled-weight-decay operation.  Therefore
the user-facing learning rate is the standard `eta`; it is not a normalised
learning rate that has absorbed `C`.

For a fixed realised batch, only Gaussian noise is random:

```text
A_fixed(C) = sum_i clip_C(Delta_i) / B0
Q_fixed(C) = A_fixed(C)^2 + (sigma C / B0)^2.
```

For a future independent Poisson batch, the current realised batch supplies
only a plug-in estimate:

```text
Q_poisson(C) = A(C)^2
             + (1-q) nu(C) / B0
             + (sigma C / B0)^2.
```

Fixed-state loss-surface validation uses `Q_fixed`; causal lag-one control
uses the explicitly labelled `Q_poisson` plug-in.  Neither is silently
substituted for the other.

## Four distinct information levels

The experiment keeps the following names and roles separate:

1. `empirical_loss_oracle`: scans a frozen-state `C x eta` surface and reads
   counterfactual post-update loss.  This is the non-private performance
   upper bound and never selects a run presented as private.
2. `raw_moment_theory_oracle`: uses exact raw coefficients to calculate the
   clipped first and second moments and the theoretical score.  It does not
   read candidate loss when selecting.
3. `noiseless_signed_sketch_oracle`: replaces raw moments with the K=40
   Signed SlaClip reconstruction, isolating finite-bin error.
4. `noisy_signed_controller_shadow`: uses one actual joint Gaussian Signed
   release, isolating private-estimation error.  It remains a shadow until the
   preceding levels pass their gates.

The noisy release-only controller is intentionally not enabled by this
protocol before the first three levels pass.  This prevents a failed raw
objective from being misdiagnosed as a Signed-noise failure.

## Corrected control policy

The historical selector compared objectives of order `1e-13` to `1e-10`
with an effective absolute tolerance of `1e-12`, then chose the smallest-C
member of the near-tie set.  The corrected policy:

- evaluates a dimensionless, float64-normalised objective;
- treats tolerances as relative to the objective scale;
- retains the current `(C, eta)` when it is near optimal;
- otherwise chooses the near-optimal pair with minimum distance in
  `(log C, log eta)`;
- requires a configured minimum relative improvement before moving;
- reports a flat-objective diagnostic and holds on scheduled/warm-up steps.

Stabilisation is multiplicative.  For rate `r`,

```text
C_next   = exp((1-r) log C_t   + r log C_target)
eta_next = exp((1-r) log eta_t + r log eta_target).
```

This is the controlled exponential-step interpretation suggested for the
experiment.  The evidence profile uses warm-up, updates every few steps, a
small log-EMA rate, and a per-update relative-change cap.  Invalid objectives
hold.  A near-flat optimum is explicitly flagged; the current pair holds when
it is within the relative tie/deadband set, otherwise the closest
near-optimal pair in joint log-space is used.

## One-allocation experimental sequence

All phases execute inside one Slurm allocation.  The queue-aware default uses
two L40 workers, so each four-lane phase runs in two waves without submitting
arrays, dependencies, or nested jobs.

### Stage 0: implementation and replay gate

Replay the completed legacy ledger with the legacy, exact-argmin, and robust
selectors.  This verifies the historical failure mode and the corrected
decision rule without claiming a counterfactual training trajectory.

### Stage 1: frozen-state objective and initial-condition gate

Run a two-by-two factorial diagnostic over

```text
C0   in {10, 40}
eta0 in {2e-6, 8e-6}.
```

Two GPUs run two lanes at a time until all four finish. Frozen states use geometric
`C` and `eta` grids broad enough to expose right-censored optima, include
`eta=0`, paired common random numbers, antithetic Gaussian draws, and disjoint
confirmatory draws.  Per-state metrics are aggregated only after computing
within-state correlations and regrets.

Stage 1 asks, in order:

1. Does the empirical loss oracle show material dynamic headroom?
2. Does exact raw-moment ranking select a loss-near-optimal C in the same
   state?
3. Does a same-state oracle-calibrated anchor predict the relative eta curve?
4. Does K=40 preserve those moments and selections?
5. Does a single noisy joint release retain a useful fraction of that signal?

Any optimum on a grid boundary is reported as censored and cannot satisfy a
strong identification gate.

### Stage 2: reduced causal closed loop

Only after the objective gate passes, run four paired, one-seed short lanes:

- fixed DP-ZO;
- corrected C-only control;
- eta-component attribution (apply the joint proposal's eta while holding C;
  this is not an independently derived fixed-C eta optimum);
- corrected joint C/eta raw-moment lag-one control.

All lanes share initial weights and the sampler, direction, and DP-noise seed
domains.  Statistics from step `t` can affect only step `t+1` or the next
preregistered update interval.  Sparse frozen-state loss surfaces remain
shadow diagnostics and never select final F1/EM.

### Follow-up Stage 3: replicated causal evidence (not in this allocation)

The submitted allocation stops and reports after the reduced pilot; it does
not silently launch the larger experiment.  Only after its report has been
reviewed and the reduced joint lane is stable and improves the preregistered
loss AUC should a later allocation run paired fixed-versus-joint trajectories
over multiple seeds and a longer horizon.  Report every seed, not only the
best one.  This future stage tests trajectory utility and lag-one transfer;
it does not yet test a private-only controller.

### Follow-up Stage 4: release-only Signed control (not in this allocation)

Finite-K and noisy Signed **shadow transfer gates are already evaluated** on
the Stage 1 frozen states and Stage 2 raw-policy states by comparing:

```text
raw common-domain moments
  -> noiseless K=40 Signed reconstruction
  -> one noisy raw-affine Signed release.
```

The primary noisy estimator uses the analytic current-observation variance
subtraction and preserves invalid negative estimates.  PAVA/projected values
remain a nonlinear sensitivity analysis.  The current allocation writes an
explicit blocked marker for noisy online control even if all shadow gates
pass.  A later Stage 4 allocation may enable release-only control only after
the reduced report is reviewed, the replicated raw pilot succeeds, and the
release-only controller receives a separate implementation audit.

## Preregistered interpretation gates

The machine-readable gate report distinguishes `pass`, `fail`, and
`insufficient_data`.  At minimum it checks:

- empirical-loss headroom relative to fixed with paired uncertainty;
- within-state raw-score/loss rank correlation and selected-pair loss regret;
- relative-eta validity, sign validity, multiplicative error, and boundary
  hit rate;
- right-censoring rate;
- corrected live loss AUC, final loss, and control-boundary/flat-objective
  rates, with joint control required to be non-inferior to fixed, C-only, and
  eta-component trajectories;
- noiseless moment/selection fidelity;
- noisy estimator valid rate, eta-zero-pattern agreement, defined joint-log-
  distance coverage, Signed-to-raw joint `(C, eta)` log distance, and retained
  raw-policy improvement. Both-zero eta pairs have zero eta distance; pairs
  with exactly one zero eta are explicit disagreements and have undefined log
  distance rather than being silently dropped.

No single C-selection agreement statistic is sufficient: a flat objective
can make agreement look high while carrying almost no usable information.
In particular, top-3 overlap is not a gate because its random expectation is
0.75 when only four candidate thresholds share the Signed-visible and loss
grids.  The Signed gate instead combines finite-K rho error, top-1 agreement,
noisy Signed-vs-raw rank correlation, and explicit metric coverage.  The
report always includes curve ranking, validity, uncertainty, and regret.

## Resume and stopping contract

Every lane has its own completion marker, structured ledger, model/runtime
checkpoint, and attempt history.  The batch shell receives the wall-time
signal, publishes one shared stop marker, and each active trainer saves its
model, mechanism/accountant state, pending C/eta control, scheduler and RNG
state at the same committed step.  Resubmitting the same run skips completed
lanes and resumes incomplete ones from its immutable source snapshot.

If a scientific gate fails, later phases are recorded as skipped with the
failed prerequisite.  The allocation then performs all available analyses
and exits successfully; it does not spend GPU time trying to manufacture a
positive conclusion.

## Current theoretical limitation

Signed SlaClip supplies the signed clipped-moment curves targeted by this
study.  Those curves do not by themselves prove that the rolling current pair
is a correctly calibrated absolute loss-optimal learning-rate anchor.  The
same-state oracle anchor, rolling anchor, and global-initial-anchor ablation
must therefore be reported separately.  If the empirical-loss oracle has
headroom but exact raw moments cannot predict it, the present control law has
failed before finite-K or Gaussian Signed noise enters the comparison.
