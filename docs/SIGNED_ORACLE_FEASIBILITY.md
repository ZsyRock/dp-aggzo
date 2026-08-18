# Signed SlaClip joint-\(C,\eta\) oracle feasibility study

This document describes the **non-private oracle diagnostic** used to decide
whether a scalar Signed SlaClip release contains enough information to select a
clipping threshold and a learning rate.  It is deliberately not an online
controller.  Raw per-example training scales are accessed only by the oracle
study, and its artifacts must not be presented as DP-safe outputs.

## Repository update and normalization

For `n=1`, the OPT trainer computes one per-example finite-difference scale

\[
\Delta_i = \frac{\ell_i(\theta+\phi z)-\ell_i(\theta-\phi z)}{2\phi}.
\]

The general DP-AggZO path divides the stacked scales by `n` before clipping;
therefore this division is the identity in the scalar experiment.  The random
direction is represented by a public seed and regenerated tensor-by-tensor.
The implementation uses Poisson sampling, so the realized batch size \(B_t\)
is random.  Its public mechanism normalizer is the expected batch size
\(B_0=Nq\).  At threshold \(c\), the actual scalar release is

\[
\widetilde\Delta(c)=\frac{1}{B_0}\sum_{i\in S_t}
\operatorname{clip}_c(\Delta_i)
+\frac{\sigma c}{B_0}\zeta,
\qquad \zeta\sim\mathcal N(0,1).
\]

This is the standard, unnormalized learning-rate parameterization.  The model
step is `theta -= eta * released_scale * z`.  The native trainer then applies
decoupled weight decay as

\[
\theta'=(1-\eta w)\bigl(\theta-eta\widetilde\Delta z\bigr)
\]

to eligible parameters.  The formal experiment uses
`plain_directional_step`; `native_optimizer_step` reproduces this exact
direction-then-decay order.  The live DP path does not call Adam or momentum.

For comparison with normalized notation only, dividing the released scalar by
the candidate threshold requires `eta_norm = c * eta_std`; a unit test verifies
that this conversion gives the same parameter update.  The feasibility study
stores and evaluates `eta_std` everywhere and never mixes the two meanings.

## Three distinct scientific layers

The report never folds the following errors together.

1. `raw_exact_empirical_B` uses the complete realized scale vector and
   empirical normalization \(1/B_t\).  It tests the objective itself.
2. `noiseless_bin_empirical_B` encodes and reconstructs the same realized
   distribution with no Gaussian noise and total mass one.  Its error is the
   finite-\(K\) discretization error.
3. `conditional_fixed_batch_B0_joint_release` uses `sum/B0`, the production
   coordinate noise \(\sigma C_{obs}/B_0\), and conditional total mass
   \(B_t/B_0\).  It keeps the realized batch fixed and tests only Gaussian
   private-estimation error.  It is not labelled a population estimator.

The pure-math simulator separately supports
`mechanism_faithful_B0_population_estimator`: it re-samples Poisson inclusion
masks from a supplied finite population, has population mass one in
expectation, and includes both sampling and Gaussian covariance.  The trainer
integration does not use that label because its frozen minibatch is not the
underlying training population.

The fixed-\(B\) i.i.d. formula below is a documented analytical proxy under
Poisson sampling, not an exact Poisson identity.  A fixed frozen-batch result
and a population/future-batch estimate must therefore be compared as different
quantities.

The pure population emulator can additionally report the exact Poisson second
moment when a genuine finite population and inclusion probability (q) are
supplied:

\[
Q_{Poisson}(c)=\mu(c)^2+\frac{1-q}{B_0}\nu(c)
+\left(\frac{\sigma c}{B_0}\right)^2.
\]

The trainer's frozen minibatch is not silently treated as that population.

## Raw exact moments and scores

Let \(Y_i(c)=\operatorname{clip}_c(\Delta_i)\),
\(\mu(c)=B_t^{-1}\sum_iY_i(c)\), and
\(\nu(c)=B_t^{-1}\sum_iY_i(c)^2\).  The mechanism-normalized fixed aggregate is

\[
A(c)=\frac{1}{B_0}\sum_iY_i(c)=\frac{B_t}{B_0}\mu(c),
\qquad v(c)=\left(\frac{\sigma c}{B_0}\right)^2.
\]

For repeated Gaussian draws on the frozen batch,

\[
Q_{fixed}^{actual}(c)=A(c)^2+v(c),\qquad
\rho_{fixed}^{actual}(c)=\frac{A(c)^2}{Q_{fixed}^{actual}(c)}.
\]

For a fixed-size future minibatch proxy of size \(B\), under the repository's
actual `sum/B0` normalization,

\[
Q_{iid}^{actual}(c)=
\left(\frac{B}{B_0}\right)^2
\left[\left(1-\frac1B\right)\mu(c)^2+\frac1B\nu(c)\right]
+v(c),
\]

\[
\rho_{iid}^{actual}(c)=
\frac{[(B/B_0)\mu(c)]^2}{Q_{iid}^{actual}(c)}.
\]

The standard-parameterization learning-rate factor is signed:
\(f(c)=A(c)/Q_{fixed}^{actual}(c)\) (or
\((B/B_0)\mu/Q_{iid}^{actual}\) for the i.i.d. proxy).  It is not multiplied by
\(c\).  Given a valid anchor,

\[
\eta_{pred}(c)=\eta_{anchor}\frac{f(c)}{f(C_{anchor})}.
\]

Near-zero denominators, near-zero means, and sign-inconsistent candidates are
reported as invalid; absolute values are never substituted silently.

## Signed SlaClip encoding and moments

At observation threshold \(C_{obs}\), use \(K\) fixed bins and
\(\lambda=C_{obs}/\sqrt K\).  The water-filled slack is split into mutually
exclusive positive and negative blocks:

\[
q_i=[\operatorname{clip}_{C_{obs}}(\Delta_i);s_i^+;s_i^-].
\]

Only one signed block is nonzero, so
\(\lVert q_i\rVert_2\le C_{obs}\).  The identity

\[
\operatorname{clip}_{C_{obs}}(\Delta_i)
+\frac1{\sqrt K}\sum_k(s^+_{i,k}-s^-_{i,k})
=C_{obs}\,h(\Delta_i)
\]

provides aggregate sign mass from the same joint release.  The main coordinate
is the ordinary DP-ZO scalar.  The auxiliary coordinates are used only for
post-processing.  Simulated diagnostic releases add independent isotropic
Gaussian coordinates with raw-coordinate standard deviation
\(\sigma C_{obs}/B_0\); they do not invoke the mechanism or accountant.

For \(c\le C_{obs}\), signed bin averages reconstruct

\[
\mu(c)=\int_0^c D(u)\,du,
\qquad
\nu(c)=2\int_0^c uS_{abs}(u)\,du.
\]

The first integral is exact for aligned bin boundaries given exact bin
averages.  The weighted second integral is not.  Reports therefore retain a
midpoint estimate and, for aligned candidates, endpoint lower and upper
bounds.  No finite-\(K\) result is called exact.

For the raw linear noisy reconstruction, the known Gaussian covariance yields
\(\operatorname{Var}(\widehat\mu(c))\).  The report stores all of

\[
\widehat\mu^2,\qquad
\max(\widehat\mu^2-\operatorname{Var}\widehat\mu,0),\qquad
\max(|\widehat\mu|-z\,\operatorname{sd}\widehat\mu,0)^2.
\]

The debiasing statement applies only to the raw linear estimator.  Projected
or isotonic estimates are plugin estimates and receive no linear-unbiasedness
claim.

## Frozen loss surface and direction geometry

At configured states the diagnostic freezes parameters, buffers, gradients,
optimizer, scheduler, scaler, trainer state, model mode, RNG streams, current
minibatch, fixed public probe batches, direction seed, anchor \(C\), and anchor
\(\eta\).  Every `(c, eta, Gaussian replicate)` branch starts from this same
state.  A replicate uses the same standard Gaussian value across all `c`, and
the same `(c, noise)` release across all `eta`.  Each branch records frozen
training loss and fixed-probe loss.  The original state is restored even after
an invalid branch or exception.  Counterfactual branches neither call the real
release nor advance the privacy accountant.

The primary comparison is `plain_directional_step`; the native weight-decay
variant is secondary.  The empirical targets are the joint minimum
`(c_loss_star, eta_loss_star)` and the best `eta_loss_star(c)` for every `c`.
Same-state non-DP MeZO references are evaluated separately.

For the same objective, the diagnostic can evaluate
\(\psi(a)=L(\theta-a z)\), use several finite-difference radii, and fit a local
quadratic over the actual displacement range.  It reports directional
derivative and curvature, curvature sign, \(R^2\), and maximum residual.  If
the curvature and sign checks are valid,

\[
\eta_{quad}(c)=\frac{d\,A(c)}{h\,Q_{fixed}^{actual}(c)}.
\]

A local curvature estimate is not a certified global smoothness constant.

## Reliability and censoring

For the frozen Gaussian release, the exact sign-flip probability is

\[
\Phi\!\left(-\frac{|A(c)|}{\sigma c/B_0}\right),
\]

and `1-rho_fixed` is the Cantelli upper bound.  Both are compared with repeated
draws.  Mean signs are compared with the non-private batch mean, the directional
finite difference, and observed loss-decreasing directions.

The raw oracle may inspect \(c>C_{obs}\), but Signed SlaClip cannot reconstruct
it.  Every checkpoint reports the full and visible optima, tail mass, boundary
slope, boundary-hit flag, and restriction regret.  A boundary optimum is
right-censored; this study does not turn it into an online expansion rule.
Both objective censoring and the directly observed, eta-optimized one-step-loss
censoring are recorded.  The latter reports the full-grid and visible-grid loss
optima and their loss regret; it is not inferred from rho regret.  A second
restriction uses only the actually implemented bin-aligned reconstruction grid,
so non-aligned oracle candidates inside the numeric window cannot make the
Signed-sketch result look artificially better.

## Selection methods and exact policy-pair evaluation

Every state reports one table containing the existing baseline, the earlier
residual-MSE optimum, raw `rho_fixed`, raw fixed-B `rho_iid`, noiseless-bin rho,
noisy debiased point rho, noisy conservative lower-confidence rho, and the
empirical loss optimum.  Raw-square and projected-plugin noisy variants are
retained as additional rows.  For each selected threshold the table compares:

- the empirical best learning rate on the configured grid;
- the baseline learning rate;
- the anchor-predicted learning rate;
- the local-quadratic learning rate when valid.

Off-grid predicted learning rates are actually evaluated with a selected-pair
counterfactual routine.  It evaluates only the named pairs (no Cartesian
product), restores the state for every branch, and reports regret against
same-eta non-DP MeZO and against the best pair in that confirmatory set.
Confirmatory selected-pair
evaluation uses a domain-separated Gaussian seed and a disjoint fixed segment
of public-probe batches, and may use more repeats than the exploratory surface.
It therefore does not evaluate the grid-selected empirical winner on either
the same Monte Carlo draws or the same probe examples that selected it.  A
confirmatory mean loss is consequently never subtracted from the exploratory
full-grid minimum: those are different probe objectives.  The retained
`mean_loss_regret_vs_joint_best_pair` field is the valid, same-objective
confirmatory comparison.
Predictions from the `0.5*C_obs`, `C_obs`, and `2*C_obs` anchors
are similarly evaluated at the raw-rho-selected threshold.

The (K) positive bin boundaries remain the complete candidate grid for raw,
noiseless-bin, and noisy joint-release moment reconstruction.  They are not
silently added to the expensive model-loss Cartesian product.  The latter uses
the separately configured sparse `signed_oracle_loss_c_multipliers` grid.
Signed-selected bin-boundary policies are still evaluated exactly by the
selected-pair routine; this separation changes compute cost, not the released
CDF resolution.  Reports retain explicit lower- and upper-boundary hits for
both the loss-(C) and learning-rate grids.  A boundary hit is censoring, not
an unconstrained optimum.

`signed_oracle_observation_sensitivity_multipliers` additionally performs a
cheap raw-only window audit (the controlled (C_{obs}=10) profile defaults to
also checking (C_{obs}=40)).  It reports tail mass and rho right-censoring but
does not pretend to simulate the alternative joint release or its loss
surface.

## Outputs and intended use

Each immutable owner-only checkpoint contains machine-readable reports for:

- per-replicate `(c, eta)` losses and update scales;
- per-`c` raw exact moments, scores, reliability, and LR predictions;
- noiseless-bin and repeated noisy-release reconstructions;
- direction geometry and fit diagnostics;
- selection/regret/correlation/right-censor summaries;
- hashes and restoration audits for the frozen inputs and state.

Before every scheduled state enters the expensive oracle snapshot, the
trainer creates (or validates and preserves) the standard
`checkpoint-<state_step>` model/optimizer/scheduler/RNG bundle and verifies that
the committed DP runtime has the same step for every nonzero state.  State zero
correctly has no committed private release.  A wall-time kill during a snapshot
therefore loses at most that snapshot computation: resume returns to the same
frozen state and recomputes it.

Raw scales are kept in memory and are saved only when the explicit
`signed_oracle_save_raw_scales` flag is enabled.  All artifacts remain
`NON_PRIVATE ORACLE DIAGNOSTIC`, regardless of whether the raw tensor is saved.
The plotting/export scripts preserve the underlying numeric tables.

For one or more completed state directories:

```bash
python scripts/analyze_signed_oracle_feasibility.py \
  /path/to/state-step-000000-signed-early \
  /path/to/state-step-000500-signed-middle \
  --output-dir /path/to/signed-oracle-analysis --plots
```

The analyzer writes strict JSON, CSV tables, the eight protocol figure entries,
and the plotted numeric data.  It also writes
`trajectory_state_metrics.csv`, `trajectory_metrics.csv`, and
`trajectory_ensemble_metrics.csv`.  Simulation rows are first reduced within
state, dependent states are then equally weighted within trajectory, and only
the resulting trajectory rows are summarized across independent seeds.  The
four-H200 profile has only four independent units, so this final layer is
descriptive and deliberately has no confidence interval or hypothesis test.
Reports persist `run_id`, `trajectory_id`, and scheduling `lane`; older
immutable artifacts may use the analyzer's explicitly labelled path-derived
identity fallback.  It refuses to overwrite an existing output unless the
explicit overwrite flag is supplied.  A scientifically inapplicable figure is
recorded as skipped with a reason; malformed analysis or a missing artifact is
still an error.

This study can establish correlation and one-step regret at frozen states.  It
cannot by itself prove monotone final accuracy, certify a global smoothness
bound, estimate an optimum beyond \(C_{obs}\), or validate a production online
controller.  The persisted bundle is owner-only and sufficient to audit the
reported branch data, but it is deliberately labelled
`exact_resume_certified=false`: raw scales are not saved by default and no
bitwise continuation claim is made.  The current integration is single-process
only; a distributed coefficient gather is not implemented.  Reports preserve
failed sign checks, non-positive curvature, eta-grid-edge anchors, right
censoring, and low Monte Carlo repeat counts rather than replacing them with a
valid-looking value.
