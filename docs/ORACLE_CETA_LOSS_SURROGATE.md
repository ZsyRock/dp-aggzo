# Oracle coupled clipping-threshold and learning-rate pilot

This document describes the owner-only, **NON-PRIVATE** experiment implemented
by `dp_aggzo.oracle_ceta_controller` and the OPT trainer integration. It is not
the legacy coefficient-MSE clipping controller and it is not yet a private
Signed-SlaClip controller.

The runtime exposes two explicitly named selection policies. The historical
`curve_optimum` policy uses the future-Poisson objective described below. The
new `factorized_local` policy in
`dp_aggzo.factorized_oracle_controller` matches the frozen local-action audit:

```text
C actions   = {C_t / f_C, C_t, exploration toward f_C C_t}
eta actions = {eta_t / f_eta, eta_t, f_eta eta_t}
Q_fixed(C)  = [sum_i clip_C(Delta_i) / B0]^2
              + (sigma C / B0)^2.
```

It constructs `kappa_t = eta_t Q_fixed(C_t) / A(C_t)` and ranks C-only,
eta-only, and joint actions using the same `J_t` formula. Only the raw exact
decision controls the trajectory, strictly at `t+1`. The same local selector
is also logged for the noiseless K-bin sketch, the actual noisy raw-affine
Signed reconstruction, and the projected/PAVA sensitivity reconstruction.
The noisy raw-affine fixed-batch primary uses
`max(A_hat^2 - Var_Gaussian(A_hat), 0)` and records the positive-part bias;
it does not subtract a Poisson term because this diagnostic conditions on the
already realised source minibatch. Expansion remains a labelled left-boundary
exploration heuristic rather than an identified estimate above `C_t`.

Both policies are checkpointable and strictly lag one, but their objectives
must not be pooled or described as interchangeable.

## Question and causal protocol

For scalar DP-ZO, let

```text
Y_C(Delta) = clip_C(Delta)
A(C)       = E[Y_C(Delta)]
nu(C)      = E[Y_C(Delta)^2].
```

The repository releases

```text
sum_i Y_C(Delta_i) / B0 + (sigma C / B0) Z,
```

where Poisson sampling has rate `q`, `B0=qN` is the public expected-batch
normalizer, and `Z` is standard Gaussian. The future-Poisson plug-in second
moment used by the pilot is

```text
Q(C) = A(C)^2 + (1-q) nu(C) / B0 + (sigma C / B0)^2.
```

In code, the first term is an estimate of `A(C)^2`, not necessarily the
naive square of an estimated `A(C)`. The primary common-domain comparisons
remove the variance of the *current observation* before adding the sampling
and Gaussian variances of the *future update* represented by `Q`.

At source step `t`, the rolling scale is anchored at the pair actually used:

```text
kappa_t = eta_t Q_t(C_t) / A_t(C_t).
```

Candidate pairs are ranked by the local quadratic loss surrogate

```text
J_t(C, eta) =
    -kappa_t A_t(C) eta
    + 0.5 Q_t(C) eta^2.
```

The controller applies configured C/eta bounds, log-EMA, and maximum relative
changes before ranking the feasible candidates by `J`. Thus a constrained
candidate is not ranked using only its unconstrained `A^2/Q` value.

Statistics observed at state `theta_t` select only the pair used at
`theta_{t+1}`. Step zero always uses the preregistered `(C0, eta0)`. Empty
Poisson batches and invalid or weak anchors hold the current pair. Controller
state, the pending next pair, DP mechanism state, nominal accountant state, and
RNG streams are checkpointed at the same committed optimizer step.

## Information levels logged every step

Every non-empty source step logs selections on these levels:

1. `raw_oracle.unrestricted`: exact per-example scales and candidates on both
   sides of `C_t`. This is the live policy in the default adaptive arm and is
   an explicitly non-private upper-bound experiment.
2. `raw_common_visible`: exact raw scales restricted to `0 < C <= C_t`,
   expressed as the current sampled sum divided by public `B0`. Its estimate
   of `A^2` subtracts the current Poisson-sampling variance. This is the
   primary fair raw reference for Signed comparisons.
3. `signed_noiseless_k_bin`: the same signed water-filling sketch with fixed
   `K`, before Gaussian noise, also rescaled to current sum/`B0` and with the
   current Poisson-sampling variance subtracted from the squared first-moment
   estimate. This is the primary finite-`K` comparison.
4. `signed_release_raw_affine`: moment estimates from the unprojected affine
   coordinates of the actual joint Gaussian release. Its squared first-moment
   estimate subtracts both current Poisson-sampling variance and the
   analytically derived variance of the relevant joint-Gaussian linear
   combination. This is the primary noisy Signed comparison.
5. `signed_release_projected`: the PAVA/CDF-projected reconstruction. Because
   PAVA is nonlinear, the affine Gaussian variance correction does not remain
   valid after projection. This path uses the naive squared projected first
   moment and is logged only as a projection sensitivity analysis; it is not
   claimed to estimate `A^2` without bias.

Empirical-`B` and naive-square variants are additionally logged under explicit
suffixes. They isolate normalization and square-debiasing choices, but they are
not substituted for the three primary `B0`-normalized comparisons above.

For bins `[l_k, u_k]`, define the length of the portion below candidate `C` as

```text
ell_k(C) = max(0, min(C, u_k) - l_k).
```

Treating each reconstructed signed and absolute survival value as constant
inside its bin gives

```text
A_hat(C) =
    sum_k ell_k(C) D_hat_k

nu_hat(C) =
    sum_k max(0, min(C, u_k)^2 - l_k^2) S_abs_hat,k.
```

These expressions integrate partial bins exactly **within the
piecewise-constant survival model**. They do not make finite-`K` recovery exact
for the unknown within-bin survival curve. In particular, this is no longer
described as a center-of-bin quadrature rule. At bin boundaries, the
first-moment integral directly uses the released bin averages; the
survival-weighted second moment still inherits the piecewise-constant
within-bin approximation.

For the `B0` raw and noiseless estimators, the primary squared-mean plug-in is

```text
A2_hat_debiased(C) =
    A_hat(C)^2 - (1-q) nu_hat(C) / B0.
```

For the raw affine Gaussian release, it is

```text
A2_hat_debiased(C) =
    A_hat(C)^2
    - (1-q) nu_hat(C) / B0
    - Var_current_joint_Gaussian[A_hat(C)].
```

The Gaussian term is calculated from the logged linear reconstruction
operator and the actual coordinate noise variance. Corrected negative `A^2`
estimates and impossible noisy second moments remain visible and invalidate
the affected candidate; they are not silently clamped. The projected/PAVA
path has no corresponding unbiasedness claim and deliberately retains the
naive square.

Only the first coordinate of the actual `1+2K` joint release updates the
model. Signed coordinates are policy shadows in this pilot. There is one
nominal privacy-accountant update per optimizer step, but the raw-scale
controller and owner diagnostics mean that the complete pilot artifact has no
differential-privacy claim.

## What the experiment can establish

The paired fixed and adaptive trajectories test whether the raw-information
local surrogate is useful over multiple updates. Frozen-state C-by-eta loss
surfaces at preregistered checkpoints test the surrogate against realized
one-step losses without changing the live trajectory. Comparing the three
visible information levels measures how much selection error comes from:

- the `C <= C_t` observation window;
- finite `K`;
- Gaussian release noise;
- CDF projection;
- C/eta stabilization.

The primary attribution chain is
`raw_common_visible -> signed_noiseless_k_bin ->
signed_release_raw_affine`. `signed_release_projected` is a separate nonlinear
post-processing sensitivity check, not the endpoint from which Signed
sufficiency should be claimed.

This pilot does **not** prove that final validation utility is monotone in
`J`, nor that the same controller will work using only private Signed
coordinates. It also cannot identify candidates above `C_t` from the current
Signed release. A successful result is evidence to implement and test a
strictly release-only controller; an unsuccessful raw-oracle result is
evidence against spending a larger private sweep on this particular surrogate
and stabilization rule.
