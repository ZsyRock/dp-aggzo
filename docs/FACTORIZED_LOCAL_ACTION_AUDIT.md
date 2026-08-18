# Fresh factorized local-action audit

This experiment is the fresh-state screening follow-up to job `1365335`.  It is a
NON-PRIVATE frozen-state diagnostic, not an online Signed-SlaClip controller
and not a privacy claim. The local-cell oracle labels use the discovery loss
surface rather than a second held-out surface, so this pilot can decide what
to test next but cannot by itself establish the final paper claim.

## Question and experimental unit

At a frozen DP-ZO state, the experiment compares local exponential actions

\[
C'=C\exp(a_C\log 1.25),\qquad
\eta'=\eta\exp(a_\eta\log 2),
\quad a_C,a_\eta\in\{-1,0,1\}.
\]

The direct empirical one-step loss is evaluated separately for:

- C-only: three C actions with eta fixed;
- eta-only: three eta actions with C fixed;
- joint: the Cartesian 3 by 3 action grid.

Nine distinct seeded trajectories each contribute one frozen state.  Gaussian
release repeats are repeated measurements within that state, not independent
training samples.  Four preregistered counterfactual control anchors are also
repeated contexts within a state:

| anchor | C | eta |
|---|---:|---:|
| default | 10 | 2e-6 |
| wide | 40 | 8e-6 |
| high_eta | 40 | 6.4e-5 |
| high_c | 160 | 3.2e-5 |

The old twelve states from job `1365335` were used to choose these anchors and
are excluded from the new fresh-state gate.

Each lane records exactly one Signed oracle snapshot, at state step 5.  This
profile explicitly disables fraction-derived checkpoints; an empty checkpoint
fraction setting is preserved as empty rather than replaced by shell defaults.
Lane completion fails if any extra complete snapshot or Signed report exists.
The factorized analyzer receives the nine exact step-5 report paths, never a
recursively discovered run root, so unintended checkpoints cannot silently
inflate the number of physical states.

## Four information levels

Every decision is evaluated at four levels:

1. empirical one-step loss, which supplies the non-private oracle label;
2. exact raw per-example scales;
3. the noiseless finite-K Signed reconstruction with K=40;
4. one actual-noise `1+2K` joint Gaussian release with the baseline
   `B0=64` and `sigma=4.47265625` convention.

The calibrated noisy primary is the raw affine reconstruction with the
positive-part correction `max(A_hat^2 - Var(A_hat), 0)`. Subtracting the known
Gaussian variance removes the untruncated square bias, while clipping at zero
introduces a documented finite-sample truncation bias. The nonlinear PAVA
reconstruction is logged as a projection-sensitivity estimator; its naive
squared first moment is not claimed to be unbiased.

For levels 2--4, let A(C) be the released aggregate first moment and Q(C) its
frozen-batch aggregate square plus Gaussian variance.  The audited surrogate
is

\[
J(C,\eta)=-\kappa A(C)\eta+\tfrac12Q(C)\eta^2,
\qquad
\kappa=\eta_tQ(C_t)/A(C_t).
\]

All levels use the same selector.  Monte Carlo releases estimate how a
controller that receives exactly one joint release would behave.  They are
never averaged into a lower-noise controller input.

## Identification limits

The Signed release identifies moment information only for `C <= C_t`.
Therefore a decrease is directly evaluated, while an expansion is a
left-derivative exploration heuristic.  No result calls `C_t*1.25` identified
from the current release.

The rolling kappa definition also makes eta at fixed C optimal at the current
eta by construction. Consequently eta-only is an identifiability diagnostic,
not a promised independent adaptive capability. A joint action can still
change eta when C changes because the initial eta calibrates the otherwise
unknown curvature scale. The joint gate therefore tests the full paired action
directly and any positive conclusion is explicitly conditional on that initial
eta calibration.

The primary objective is conditional on the frozen realized minibatch and
repeated Gaussian noise.  It uses

\[
Q_{\rm fixed}(C)=A(C)^2+(\sigma C/B_0)^2.
\]

It must not be described as the future-Poisson objective, which additionally
contains a sampling second-moment term.

## Gates

The gate fails closed unless all three C actions occur in at least three
distinct physical states and mean actionable loss headroom is at least
`5e-4`.  Raw, noiseless Signed, and actual-noise Signed C-only layers must each
meet:

- valid decision rate at least 0.9;
- balanced accuracy at least 0.6;
- accuracy at least `max(0.55, majority baseline + 0.10)`;
- regret/headroom at most 0.5;
- mean loss delta relative to hold at most zero;
- non-worse probability at least 0.6;
- improvement probability when the oracle moves at least 0.55.

Eta-only and joint gates are reported separately. The joint gate checks exact
pair accuracy, both C and eta balanced accuracy, distinct-state support for a
non-hold eta action, and the same regret/loss safeguards. A passing C-only gate
authorizes a paired C-only causal pilot; a separately passing joint gate
authorizes a paired joint causal pilot. Neither launches or validates an online
controller in this job.

## AndyHPC execution

`hpc/andyhpc/submit_factorized_local_action.sh` creates one immutable source
snapshot and submits one non-array Slurm job requesting one A100.  Inside that
single allocation it runs preflight tests, nine lanes sequentially, compact
analysis, and the split gate.  No stage calls `sbatch`.

The run saves an immutable manifest, per-lane model and DP runtime state,
structured logs, raw owner-only oracle artifacts, compact JSONL analysis, and
an atomic analysis-completion checksum.  `--resume OUTPUT_ROOT` continues the
same run and skips committed lanes.

Snapshot directories become statistical inputs only after their non-hidden
`state-step-*` directory has been atomically published with `COMPLETE` and
exactly one direct analysis report. Interrupted hidden
`.state-step-*.tmp-*` siblings are retained for diagnosis, warned about, and
ignored; they are never counted as extra states or deleted during resume.

The manifest records the non-preemptible `a100` partition, one-A100 resource
profile, QOS, and wall time. Normal wall-time expiry is protected by the
one-hour signal and checkpoint path; completed lanes remain committed across
resume allocations.

The login-node submission wrapper and the allocation preflight both run the
static HPC-profile contract tests.  In particular, every repeat count passed
to the trainer while antithetic noise is enabled must be positive and even.
The trainer's redundant dense Signed simulations are disabled in this profile,
so it receives the minimum valid count of two; the analyzer's 256 Monte Carlo
releases still estimate the behavior of one release and are never averaged
into a lower-noise controller input.

## 512-step causal periodic follow-up

The follow-up profile `periodic-signed-512` separates three causal arms for
each `T` and common-random-number seed:

1. fixed `C0=10`, `eta0=2e-6`;
2. a non-private raw-moment oracle controller;
3. a controller driven by one actual noisy, projected Signed release.

The third arm uses `oracle_ceta_live_source=signed_release_projected`. Its live
choice is computed exclusively from the already generated joint Signed
release; raw scales remain diagnostic shadows and cannot affect the installed
next-step `C` or `eta`. The whole artifact is nevertheless labelled
`OWNER_ONLY_NON_PRIVATE_CAUSAL_AUDIT`, because it deliberately stores those raw
oracle shadows for scientific comparison.

The experiment scans `T={4,8,16,32,64}` for 512 steps with three seeds. All 45
lanes execute sequentially in one one-A100 Slurm allocation. At each period
boundary the direction is resampled and both controller states return to the
same anchor. Checkpoints are written every 64 steps, retain the most recent two
committed states, and support resuming the same lane and manifest after a wall
time interruption.

The primary claim gate is intentionally stronger than an oracle-only result:
the noisy-Signed arm must improve paired held-out loss AUC on at least two of
three seeds, be non-worse in terminal F1 on at least two of three seeds, and
retain adequate valid-decision rate and agreement with the raw oracle. This is
still a 512-step single-model/single-task pilot, not a final generalization or
full-training claim.
