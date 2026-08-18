# Factorized raw-oracle online pilot

This profile is an owner-only, **NON-PRIVATE** go/no-go experiment. It tests
whether the fixed-realized-minibatch factorized local surrogate can control a
strict-lag-one DP-MeZO trajectory, and whether the factorized actions recovered
from Signed SlaClip retain the raw-oracle action signal. The raw per-example
coefficients control the adaptive arms, so a nominal accountant trace from this
run is not a privacy guarantee.

## One-allocation design

`hpc/andyhpc/submit_factorized_oracle_online.sh` submits one non-array Slurm
job on one A100. Every lane is a sequential `srun` in that allocation.

Discovery is a 2x2 initialization screen over
`C0 in {10, 40}` and `eta0 in {2e-6, 8e-6}`. Two common-random-number seed
blocks run three arms at each cell: fixed, raw-oracle C-only, and raw-oracle
joint C/eta. Each arm commits 20 steps. The primary discovery endpoint is the
paired normalized post-update training-loss AUC. A cell must improve on both
discovery seeds and exceed the preregistered 0.1% mean normalized improvement
threshold before any confirmation lane is allowed to run.

This authorization gate is deliberately only a **raw-oracle efficacy gate**.
At the selected discovery cell, the analyzer also reports a descriptive noisy
Signed screen (both-valid coverage, exact same-family action agreement, and
validity agreement). It reports both step-pooled metrics and per-seed metrics,
and labels the descriptive screen successful only when both discovery seed
trajectories independently pass. The screen does not authorize confirmation and
raw oracle success is never presented as Signed sufficiency.

If the gate passes, the best anchor/policy cell is evaluated on three held-out
seed blocks. Each block runs fixed and selected-adaptive arms for 60 steps.
Loss AUC, final batch loss, SQuAD F1, and normalized exact match are reported.
This profile explicitly sets `LOAD_BEST_MODEL_AT_END=false`: F1 and exact match
therefore describe the terminal committed model at step 20 or 60, not a
retrospectively selected best checkpoint. The repository entry point retains
its baseline-compatible default (`true`) outside this profile.
Success is only a 60-step pilot result; it is not a full-training accuracy
superiority claim.

The held-out report keeps two decisive questions separate. The raw-oracle gate
requires paired loss-AUC and F1 improvement. The one-noisy-release Signed gate
requires at least 80% both-valid coverage, 60% exact factorized action-pair
agreement, and 80% validity agreement against raw common-visible actions. These
thresholds must hold in the pooled decisions and independently in at least two
of the three held-out seed trajectories, so one long/easy trajectory cannot
mask failures in the others.
Only their conjunction is labelled as support for advancing to a future actual
Signed-online controller run. This experiment never lets Signed shadows control
the live trajectory, so even joint success is not a claim that a Signed
controller already beats fixed DP-MeZO.

The maximum schedule is 24 discovery lanes plus 6 confirmation lanes. Frozen
Signed-oracle checkpoint surfaces are disabled; only the lightweight per-step
factorized shadows and normal checkpoints are retained. The evidence-based
runtime estimate is 8--14 hours, so the allocation requests 16 hours with a
one-hour warning. Model/optimizer, factorized controller, nominal accountant,
sampler, and RNG state are checkpointed every 10 steps. Resume uses the same
run root and immutable manifest.
An interrupted unfinished lane is resumable only if the CUDA wrapper's atomic
relay marker proves that the shared stop request was forwarded exactly once as
SIGUSR1 to the checkpoint callback; a missing or malformed relay fails closed.

## Live action and Signed shadows

The live factorized controller compares `C_t / 1.25` with `C_t`. Moving to
`1.25 C_t` is explicitly labelled a left-boundary exploration heuristic; it is
not claimed to be identified by the release. Joint eta actions compare
`eta_t / 2`, `eta_t`, and `2 eta_t`. A 1% normalized deadband, log-space EMA,
relative-change limits, and a two-step warm-up stabilize the trajectory.

At each nonempty step, the ledger stores the same-family factorized decisions
from:

- raw moments on the common visible domain;
- noiseless finite-K Signed reconstruction;
- one actual noisy raw-affine Signed release (primary noisy comparator); and
- projected PAVA Signed reconstruction (sensitivity analysis only).

The online analyzer reads the nested `factorized_decision` payload directly.
Legacy curve-optimum selections are not used as the primary Signed-sufficiency
metric. It reports pooled and seed-level C-action, eta-action, exact action-pair,
and validity agreement.

## Pairing and audit contract

Every lane atomically records `lane_config.json` with its C0, eta0, mode,
committed steps, all five seed streams, pair ID, source commit, source-tree
hash, and the disabled best-model reload flag. The analyzer requires
fixed/adaptive pair configs to match in every field except mode and fails closed
unless both lanes disable best-model reload. It also rejects a ledger unless:

- source step `t` installs the control used at `t+1`;
- there is exactly one nominal accountant update per committed step;
- fixed arms keep C and eta unchanged;
- C-only arms keep eta unchanged;
- all expected factorized Signed shadows exist; and
- the event sequence is complete and contiguous.

The 2x2 sensitivity contrasts (C0 main effect, eta0 main effect, and their
difference-in-differences) are descriptive because discovery has only two seed
blocks per cell.

## Commands

Scheduler validation without creating a run:

```bash
bash hpc/andyhpc/submit_factorized_oracle_online.sh --test-only
```

Submit a fresh run:

```bash
bash hpc/andyhpc/submit_factorized_oracle_online.sh
```

Resume an interrupted immutable run:

```bash
bash hpc/andyhpc/submit_factorized_oracle_online.sh --resume /scratch/ans1v23/runs/dp-aggzo/experiments/factorized-oracle-online/<run-id>
```

Primary outputs are `stages/02-discovery-analysis/analysis_summary.json`, its
`GATE.json`, and, when authorized,
`stages/05-confirmation-analysis/analysis_summary.json`. The root
`completion_status.json` distinguishes a scientifically valid fail-closed run
from a completed held-out confirmation.
