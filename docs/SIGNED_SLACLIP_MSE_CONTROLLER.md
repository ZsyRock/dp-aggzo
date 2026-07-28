# Signed SlaClip and the MSE clipping controller

This document describes the scalar (`num_directions = 1`) signed-SlaClip
variant in `dp_aggzo/signed_slaclip.py` and `dp_aggzo/mechanism.py`. It also
separates the private training mechanism from deliberately non-private oracle
diagnostics.

The feature is a variant of the existing `slaclip` experiment arm:

- `method=baseline` is the unchanged fixed-threshold DP-ZO baseline;
- `method=slaclip, signed_slaclip_enabled=false` is canonical SlaClip;
- `method=slaclip, signed_slaclip_enabled=true` is signed SlaClip.

Signed SlaClip fails closed unless there is exactly one ZO direction. Its slack
dimension is fixed and configurable, with default `K=40`; the controller does
not attempt to tune the number of bins.

## Scalar query and exact normalization

For one public random direction \(z_t\), example \(x_i\) produces

\[
\Delta_i=
\frac{L(\theta_t+\phi z_t;x_i)-L(\theta_t-\phi z_t;x_i)}{2\phi}.
\]

The scalar trainer input has shape `[1, realized_batch_size]`. DP-AggZO's
division by the number of directions has already happened; division by one
does not change the value. Thus \(\Delta_i\), \(C_t\), and all tail mean-excess
bounds below have the same units.

The repository clips the unnormalized scalar but releases a sum divided by the
public expected-batch normalizer \(B_0\):

\[
Y_C=\frac1{B_0}\sum_{i\in S}\operatorname{clip}_C(\Delta_i)
    +\frac{\sigma C}{B_0}Z,
\qquad Z\sim N(0,1).
\]

`expected_batch_size = B_0` normally equals public dataset size times Poisson
sample rate; it is not the realized Poisson batch size. The exact model-update
coordinate noise variance is therefore

\[
V_{\mathrm{noise}}(C)=\left(\frac{\sigma C}{B_0}\right)^2.
\]

Only \(Y_C\) is multiplied by \(z_t\) and applied to the model. Auxiliary
coordinates never directly update model parameters.

## Signed water filling and the sensitivity bound

Set \(\lambda_t=C_t/\sqrt K\). The vectorized encoder constructs

\[
s_{i,k}=\min\!\left(\lambda_t,
 [\sqrt K(C_t-|\Delta_i|)_+-(k-1)\lambda_t]_+\right),
\quad k=1,\ldots,K,
\]

and mutually exclusive signed blocks

\[
s^+_{i,k}=\mathbf1\{\Delta_i\ge0\}s_{i,k},\qquad
s^-_{i,k}=\mathbf1\{\Delta_i<0\}s_{i,k}.
\]

Zero follows \(h(0)=+1\). The extended query is

\[
q_i^{\mathrm{ext}}=
[\operatorname{clip}_{C_t}(\Delta_i);s_i^+;s_i^-]\in\mathbb R^{1+2K}.
\]

Water filling gives

\[
\frac1{\sqrt K}\sum_k s_{i,k}=(C_t-|\Delta_i|)_+
\]

and, because only one signed block is nonzero,

\[
\|q_i^{\mathrm{ext}}\|_2^2
=|\operatorname{clip}_{C_t}(\Delta_i)|^2+\|s_i\|_2^2
\le C_t^2.
\]

The mechanism checks this invariant numerically before aggregation.

## One joint Gaussian and one accountant step

Under the required add/remove adjacency, the normalized joint query has L2
sensitivity at most \(C_t/B_0\). Every raw coordinate receives independent
Gaussian noise with standard deviation \(\sigma C_t/B_0\). The main coordinate
uses the pre-existing update RNG stream and the auxiliary coordinates use the
independent slack RNG stream. Together they have the distribution of one
isotropic \((1+2K)\)-dimensional Gaussian release, while fixed-\(C\) regression
can preserve the baseline main-coordinate stream.

The trainer calls the RDP accountant once after this complete release; it does
not account the two signed blocks separately. Selecting \(C_{t+1}\) is
post-processing. Conditioned on prior releases, the next mechanism again uses
sensitivity \(C/B_0\) and coordinate noise \(\sigma C/B_0\), so its accountant
noise multiplier remains \(\sigma\).

## Aggregate sign mass

Per example,

\[
\operatorname{clip}_{C_t}(\Delta_i)
+\frac1{\sqrt K}\sum_k(s^+_{i,k}-s^-_{i,k})=C_t h(\Delta_i).
\]

Let \(A_k^\pm\) denote a released slack sum divided by public \(B_0\) and then
by \(\lambda_t\), which is the representation stored by the mechanism. Then

\[
\widehat d_t=\frac{Y_{C_t}}{C_t}+\frac1K\sum_k(A_k^+-A_k^-).
\]

The factor is `1/K`, not `1/sqrt(K)`, because the stored coordinates have
already been divided by \(\lambda_t=C_t/\sqrt K\). Reconstruction clips
\(\widehat d_t\) to \([-1,1]\) and sets

\[
\widehat\pi_+=(1+\widehat d_t)/2,\qquad
\widehat\pi_-=1-\widehat\pi_+.
\]

With \(B_0\) normalization the noiseless sampled identity estimates
\(B_0^{-1}\sum_{i\in S}h(\Delta_i)\). Under Poisson sampling it is unbiased for
population sign imbalance in expectation, not the exact sign proportion of a
realized variable-size minibatch. It exposes aggregate sign mass, never
individual signs.

## Signed bin-averaged CDF and PAVA

Define unconditional sub-CDFs

\[
F_+(u)=\Pr(0\le\Delta\le u),\qquad
F_-(u)=\Pr(-u\le\Delta<0).
\]

Encoding coordinate \(k\) corresponds to

\[
I_k=[C_t-kC_t/K,\ C_t-(k-1)C_t/K].
\]

After division by \(\lambda_t\), a coordinate estimates the interval average
of \(F_+\) or \(F_-\). Encoding order starts near \(C_t\) (`k=1`) and ends near
zero (`k=K`), so reconstruction reverses coordinates into increasing-\(u\)
order.

Gaussian noise can violate CDF constraints. With projection enabled (default),
the implementation separately:

1. clips positive values to \([0,\widehat\pi_+]\) and negative values to
   \([0,\widehat\pi_-]\);
2. applies internal equal-weight nondecreasing PAVA;
3. clips again for numerical safety.

Raw and projected arrays are both logged. The chosen arrays define

\[
S_+=\pi_+-F_+,\quad S_-=\pi_--F_-,\quad
S_{\mathrm{abs}}=S_++S_-,\quad D=S_+-S_-.
\]

They remain noisy bin averages. In particular, the highest bin is an average
near \(C_t\), not an exact endpoint tail-probability observation.

## Expected-minibatch MSE

For

\[
r_C(\Delta)=\Delta-\operatorname{clip}_C(\Delta)
=\operatorname{sign}(\Delta)(|\Delta|-C)_+,
\]

let \(\mu(C)=\mathbb E[r_C]\) and \(\nu(C)=\mathbb E[r_C^2]\). The implemented
default is the requested fixed-iid future-batch surrogate with batch size set to
the public normalizer \(B=B_0\):

\[
R_{\mathrm{iid}}(C)=
(1-1/B_0)\mu(C)^2+\nu(C)/B_0+(\sigma C/B_0)^2.
\]

This is exact for a fixed iid batch of size \(B_0\) divided by \(B_0\), but it
is a documented surrogate for the repository's variable-size Poisson sampler.
For a fixed iid batch of size \(b\) divided by \(B_0\), the exact expression is

\[
R_b(C)=\frac{b(b-1)\mu(C)^2+b\nu(C)+\sigma^2C^2}{B_0^2}.
\]

For independent Poisson inclusion with rate \(q\), \(B_0=qN\), and finite
population moments, the exact unconditional mechanism-normalized risk is

\[
R_{\mathrm{Poisson}}(C)=
\mu(C)^2+\frac{1-q}{B_0}\nu(C)+(\sigma C/B_0)^2.
\]

The current controller implements the fixed-iid-\(B_0\) surrogate, not this
Poisson alternative. Reports must retain that distinction.

## External tail assumptions and candidates

The sketch contains signed CDF information only inside \([0,C_t]\). It cannot
determine how far examples beyond the window extend. Define unconditional tail
mean excesses

\[
M_+=\mathbb E[(\Delta-C_t)_+],\qquad
M_-=\mathbb E[(-\Delta-C_t)_+].
\]

Signed SlaClip does **not** estimate these quantities. Finite lower and upper
bounds must be supplied from an explicit external assumption, such as public
data or separately justified exploration. Supported modes are absolute bounds,
normalized \(\alpha_\pm=M_\pm/C_t\) bounds (recommended for transfer), and
tail-probability times conditional-mean-excess bounds converted to unconditional
\(M_\pm\).

For \(0<C\le C_t\),

\[
\mu(C;M_+,M_-)=\int_C^{C_t}D(u)\,du+M_+-M_-,
\]

and, up to a candidate-independent term,

\[
\nu_{\mathrm{reduced}}(C;M_+,M_-)=
2\int_C^{C_t}(u-C)S_{\mathrm{abs}}(u)\,du
+2(C_t-C)(M_++M_-).
\]

The omitted \(\mathbb E[(|\Delta|-C_t)_+^2]\) must be finite, but it does not
affect within-step argmins, differences, or regret. Reduced-risk levels must not
be treated as comparable absolute MSE values across different training steps.

Candidates above \(C_t\) are not identified. The default grid contains positive
SlaClip bin boundaries no smaller than `min_c`, including \(C_t\). Dense mode
uses piecewise-constant interpolation. For aligned candidates, \(\int D\) is an
exact sum of released bin averages. The weighted survival integral uses an
isolated piecewise-constant/midpoint-equivalent approximation. Finite-\(K\)
reconstruction is not exact recovery of the continuous distribution.

## Identified interval and robust regret

A configured tail scenario grid is evaluated for logs and the
`grid_identified_interval`. A coarse grid cannot represent every point in the
continuous rectangle. The primary `identified_interval` therefore uses an
exact continuous-box calculation on the discrete candidate set.

For any two candidates, the common quadratic \((M_+-M_-)^2\) cancels from their
risk difference, leaving an affine function of \((M_+,M_-)\). A candidate is
possibly optimal exactly when its pairwise-optimal half-planes have nonempty
intersection with the tail rectangle. The minimum and maximum possible
candidates form the reported identified interval. It is conditional on the
realized private sketch and tail box; it is neither a Bayesian credible interval
nor a frequentist confidence interval and does not include a Gaussian-sketch
uncertainty band.

Worst-case regret is

\[
\operatorname{Regret}(C)=
\max_s[R_s(C)-\min_{C'}R_s(C')].
\]

It is a maximum of affine pairwise differences, so its rectangle maximum is
attained at a corner. Continuous-box regret is therefore calculated exactly
from the four corners. The larger scenario grid remains useful for
representative risk-curve logs.

The robust set is

\[
\mathcal C_\epsilon=
\{C:\operatorname{Regret}(C)\le\epsilon_{\mathrm{effective}}\}.
\]

Absolute epsilon is used directly. Relative epsilon uses the identifiable
worst-case-regret spread, not an unknown full-risk minimum:

\[
\epsilon_{\mathrm{effective}}=
R_{\mathrm{minimax}}+\epsilon_{\mathrm{relative}}
\left(\max_C\operatorname{Regret}(C)-R_{\mathrm{minimax}}\right).
\]

Thus relative zero keeps all exact minimax-regret ties, while the default 0.1
admits the lowest ten percent of the attainable regret spread. The full
discrete set, contiguity, and smallest containing interval are logged. An empty
absolute-epsilon set safely keeps \(C_t\).

## Policy, stabilization, and right censoring

Policies are:

- `minimax_regret` (default);
- `identified_interval_midpoint`;
- `robust_interval_midpoint`;
- `tail_prior_expected_risk`, only with explicit weights for every scenario.

Bounds alone never imply a tail probability distribution. A valid target is
stabilized as

\[
\log C_{t+1}=(1-\rho)\log C_t+\rho\log C_{\mathrm{target}},
\]

then projected through absolute and maximum-relative-change guards. Warmup and
frequency count mechanism releases. The new threshold applies at the next
optimizer step. Controller counters and configuration are checkpointed and
bound into the privacy contract.

`right_censored_optimum=true` means \(C_t\) remains a possible optimum somewhere
in the continuous tail box, so the available CDF window may be too small. This
diagnostic alone does not trigger an update. The default does not extrapolate.
With `expand_if_censored=true`, the policy-selected target must itself equal the
right boundary for `expansion_patience` consecutive controller updates (default
2). Only then is `min(max_c, expansion_factor * C_t)` used as an explicitly
labelled exploration heuristic; the hit counter resets after expansion. This is
not an MSE-identified conclusion. Invalid/non-finite estimates, negative signed
survival, invalid bounds, an empty robust set, or invalid policy input keep
\(C_t\) and log the fallback.

## MSE is a local surrogate, not an accuracy guarantee

Let \(g_t\) be the non-private MeZO update direction and
\(e_t(C)=g_t^{\mathrm{private}}(C)-g_t\) its parameter-space error before the
learning rate. Under \(\beta\)-smoothness, applying the smoothness inequality at
the non-private next point, Cauchy--Schwarz, and Jensen gives

\[
\mathbb E[L_{\mathrm{private}}]\le L_{\mathrm{nonprivate}}
+\eta\|\nabla L_{\mathrm{nonprivate}}\|\sqrt{\mathbb E\|e_t(C)\|^2}
+\frac{\beta\eta^2}{2}\mathbb E\|e_t(C)\|^2.
\]

Minimizing update MSE minimizes this monotone local upper bound. For scalar
DP-ZO, coefficient error \(\varepsilon_C\) satisfies

\[
e_t(C)=\varepsilon_Cz_t,\qquad
\mathbb E\|e_t(C)\|^2=\|z_t\|^2\mathbb E[\varepsilon_C^2].
\]

A bound written in scalar coefficient MSE must therefore include \(\|z_t\|\)
and \(\|z_t\|^2\). This motivates coefficient MSE as a local fidelity surrogate;
it does not prove monotonic one-step loss, long-horizon training loss, F1, or
final validation accuracy.

## Private logs versus NON-PRIVATE oracle diagnostics

Normal logs contain public configuration, released DP coordinates, and their
post-processing: raw/projected CDF bins, survival, sign masses, configured tail
bounds, risk/regret curves, intervals, target, next threshold, noise scale,
accountant metadata, and fallbacks. They never contain raw per-example scales.

The exact observed maximum extended-vector norm is data-dependent. `dp_safe`
records only `extended_vector_norm_certified_upper_bound=C_t` and an invariant
check. The exact maximum appears only in oracle debug.

`signed_slaclip_oracle_debug=true` retains raw scales and computes exact
fixed-current-batch and empirical expected-iid-batch oracle curves. It requires
`logging_mode=diagnostic_non_private` and
`privacy_rng_mode=reproducible_non_private` and invalidates a private-artifact
claim. Existing `ORACLE_MSE_STEPS` additionally freezes model, minibatch,
directions, learning rate, and probes, repeatedly draws antithetic Gaussian
noise, evaluates one-step loss, and reports MSE/loss rankings. Neither oracle
diagnostic may be used as an unaccounted controller in a claimed private run.
The signed oracle record distinguishes `signed_raw_mse_target_C`, the
pre-stabilization target, from `signed_selected_C`, the actual checkpointed
`C_next`; oracle risk and regret are evaluated at the latter exactly, even when
EMA or a change guard places it between released-grid candidates.

## Runnable OPT experiments

Run these commands from the repository root. Outputs must be new. The numerical
normalized tail bounds below are runnable **illustrative assumptions only**;
replace them with public-data-justified bounds for scientific use.

```bash
source hpc/andyhpc/env.sh
cd "$DPAGGZO_REPO"
export SIGNED_RUN_ROOT=${SIGNED_RUN_ROOT:-$SCRATCH/runs/dp-aggzo/signed-slaclip-manual}

OPT_COMMON=(
  "MODEL=$DPAGGZO_OPT_MODEL_ROOT" "TASK=SQuAD" "MODE=ft"
  "LR=2e-6" "EPS=1e-3" "SEED=0"
  "TRAIN=1000" "DEV=500" "EVAL=1000"
  "STEPS=1000" "EVAL_STEPS=250"
  "DP_EPS=2" "DP_DELTA=1e-5" "DP_CLIP=200"
  "DP_SAMPLE_RATE=0.064" "EXPECTED_BATCH_SIZE=64" "N=1"
  "RANDOM_DIRECTION_SEED=100" "SAMPLER_SEED=-1"
  "PRIVACY_RNG_MODE=system" "LOGGING_MODE=dp_safe"
  "SIGNED_SLACLIP_NUM_BINS=40"
  "SLACLIP_C_MIN=1e-6" "SLACLIP_C_MAX=1000"
  "SIGNED_SLACLIP_MIN_C=1e-6" "SIGNED_SLACLIP_MAX_C=1000"
  "PYTHON_BIN=$PYTHON_BIN"
)
```

Unchanged baseline:

```bash
env "${OPT_COMMON[@]}" METHOD=baseline TAG=dpzo-baseline-fixed-c \
  OUTPUT_DIR="$SIGNED_RUN_ROOT/baseline/model_output" \
  RESULT_FILE="$SIGNED_RUN_ROOT/baseline/final_metrics.json" \
  bash opt/examples/dpaggzo.sh
```

Signed release with fixed \(C\):

```bash
env "${OPT_COMMON[@]}" METHOD=slaclip \
  SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_CONTROLLER_ENABLED=false \
  TAG=signed-fixed-c \
  OUTPUT_DIR="$SIGNED_RUN_ROOT/signed-fixed/model_output" \
  RESULT_FILE="$SIGNED_RUN_ROOT/signed-fixed/final_metrics.json" \
  bash opt/examples/dpaggzo.sh
```

Signed minimax-regret controller:

```bash
env "${OPT_COMMON[@]}" METHOD=slaclip \
  SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_CONTROLLER_ENABLED=true \
  SIGNED_SLACLIP_TAIL_MODE=normalized \
  SIGNED_SLACLIP_ALPHA_PLUS_LOWER=0.05 \
  SIGNED_SLACLIP_ALPHA_PLUS_UPPER=0.15 \
  SIGNED_SLACLIP_ALPHA_MINUS_LOWER=0.05 \
  SIGNED_SLACLIP_ALPHA_MINUS_UPPER=0.15 \
  SIGNED_SLACLIP_SELECTION_POLICY=minimax_regret \
  SIGNED_SLACLIP_EPSILON=0.1 SIGNED_SLACLIP_RELATIVE_EPSILON=true \
  SIGNED_SLACLIP_WARMUP_STEPS=10 SIGNED_SLACLIP_UPDATE_FREQUENCY=10 \
  TAG=signed-mse-minimax \
  OUTPUT_DIR="$SIGNED_RUN_ROOT/minimax/model_output" \
  RESULT_FILE="$SIGNED_RUN_ROOT/minimax/final_metrics.json" \
  bash opt/examples/dpaggzo.sh
```

The relative `epsilon=0.1` is the implementation default. A research run should
still preregister this tolerance together with its public tail assumptions.

Signed identified-interval midpoint controller:

```bash
env "${OPT_COMMON[@]}" METHOD=slaclip \
  SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_CONTROLLER_ENABLED=true \
  SIGNED_SLACLIP_TAIL_MODE=normalized \
  SIGNED_SLACLIP_ALPHA_PLUS_LOWER=0.05 \
  SIGNED_SLACLIP_ALPHA_PLUS_UPPER=0.15 \
  SIGNED_SLACLIP_ALPHA_MINUS_LOWER=0.05 \
  SIGNED_SLACLIP_ALPHA_MINUS_UPPER=0.15 \
  SIGNED_SLACLIP_SELECTION_POLICY=identified_interval_midpoint \
  SIGNED_SLACLIP_EPSILON=0.1 SIGNED_SLACLIP_RELATIVE_EPSILON=true \
  SIGNED_SLACLIP_WARMUP_STEPS=10 SIGNED_SLACLIP_UPDATE_FREQUENCY=10 \
  TAG=signed-mse-identified-midpoint \
  OUTPUT_DIR="$SIGNED_RUN_ROOT/identified/model_output" \
  RESULT_FILE="$SIGNED_RUN_ROOT/identified/final_metrics.json" \
  bash opt/examples/dpaggzo.sh
```

NON-PRIVATE signed oracle plus existing frozen one-step loss validation:

```bash
env "${OPT_COMMON[@]}" METHOD=slaclip \
  SIGNED_SLACLIP_ENABLED=true SIGNED_SLACLIP_CONTROLLER_ENABLED=true \
  SIGNED_SLACLIP_TAIL_MODE=normalized \
  SIGNED_SLACLIP_ALPHA_PLUS_LOWER=0.05 \
  SIGNED_SLACLIP_ALPHA_PLUS_UPPER=0.15 \
  SIGNED_SLACLIP_ALPHA_MINUS_LOWER=0.05 \
  SIGNED_SLACLIP_ALPHA_MINUS_UPPER=0.15 \
  SIGNED_SLACLIP_SELECTION_POLICY=minimax_regret \
  SIGNED_SLACLIP_EPSILON=0.1 SIGNED_SLACLIP_ORACLE_DEBUG=true \
  PRIVACY_RNG_MODE=reproducible_non_private SAMPLER_SEED=200 DP_NOISE_SEED=300 \
  LOGGING_MODE=diagnostic_non_private \
  ORACLE_MSE_STEPS=0 ORACLE_MSE_NOISE_PAIRS=8 \
  ORACLE_MSE_PROBE_BATCHES=4 ORACLE_MSE_SEED=20260727 \
  ORACLE_MSE_PRIMARY_REFERENCE=expected_batch_size \
  ORACLE_MSE_SNAPSHOT_MODE=analysis_only ORACLE_MSE_SAVE_FINAL=false \
  TAG=signed-mse-oracle-non-private \
  OUTPUT_DIR="$SIGNED_RUN_ROOT/oracle/model_output" \
  RESULT_FILE="$SIGNED_RUN_ROOT/oracle/final_metrics.json" \
  bash opt/examples/dpaggzo.sh
```

After the oracle snapshots are complete, summarize the one-step MSE/loss
alignment without changing training state:

```bash
python scripts/analyze_oracle_loss_alignment.py \
  "$SIGNED_RUN_ROOT/oracle/model_output" \
  --output "$SIGNED_RUN_ROOT/oracle/loss_alignment.json"
```

The report includes Spearman MSE/loss ranking, the probability that the
MSE-selected arm is best or tied, pairwise loss differences, and the loss regret
of the MSE arm. Boundary-censored oracle optima are labelled rather than rejected.

## RoBERTa configs

The strict launcher validates and hashes the full signed configuration. The
intended config names and commands are:

```bash
SIGNED_PAIR_ROOT="${SCRATCH:?}/runs/dp-aggzo/signed-slaclip"
python scripts/run_paired.py configs/roberta/mnli_dpzero_n1.yaml \
  --output-root "$SIGNED_PAIR_ROOT"
python scripts/run_paired.py configs/roberta/mnli_dpzero_n1_signed_fixed.yaml \
  --output-root "$SIGNED_PAIR_ROOT"
python scripts/run_paired.py configs/roberta/mnli_dpzero_n1_signed_minimax.yaml \
  --output-root "$SIGNED_PAIR_ROOT"
python scripts/run_paired.py configs/roberta/mnli_dpzero_n1_signed_identified.yaml \
  --output-root "$SIGNED_PAIR_ROOT"
python scripts/run_paired.py \
  configs/roberta/mnli_dpzero_n1_signed_oracle.yaml --only slaclip \
  --output-root "$SIGNED_PAIR_ROOT"
```

The pair is fully resolved before `--only` selects an arm. Oracle output remains
analysis-only. Run these commands inside a Slurm compute allocation, not on the
login node.

## Tests and short GPU regression

All CPU tests:

```bash
source hpc/andyhpc/env.sh
cd "$DPAGGZO_REPO"
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$PYTHON_BIN" -m pytest -p no:cacheprovider -q
```

Focused tests:

```bash
source hpc/andyhpc/env.sh
cd "$DPAGGZO_REPO"
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$PYTHON_BIN" -m pytest -p no:cacheprovider -q \
  tests/test_signed_slaclip.py tests/test_mechanism.py
```

Direct CPU mechanism/model-update smoke:

```bash
"$PYTHON_BIN" scripts/smoke_signed_slaclip.py --device cpu
```

For a short baseline-versus-signed GPU regression, reuse the first two OPT
commands with `STEPS=2`, `EVAL_STEPS=2`, fresh directories, and
`reproducible_non_private` with identical explicit sampler and DP-noise seeds.
The fixed-\(C\) main scalar release must match and both arms must report two
accountant steps. That reproducible RNG mode is regression-only, not eligible
for a formal private artifact claim.
