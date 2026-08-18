# K=1 same-step oracle-MSE/loss experiment (v3)

This owner-only experiment follows twelve independent K=1 DP-ZO trajectories.
At every non-empty optimizer step it computes the exact realized-batch
coefficient-MSE minimizer from the current raw per-example scales and uses that
threshold for the real noisy update of the same batch and public direction.
This is the requested “God's-eye” controller, not a private training method.

The nominal RDP counter still advances once per mechanism step for audit
continuity, but it is **not a privacy guarantee**: the current private batch is
used to choose the current release threshold without an additional private
mechanism.

## Per-step comparison

Before committing each of the 1,000 updates, the frozen state compares

`0.25 C_MSE, 0.5 C_MSE, C_MSE, 1.5 C_MSE, 2 C_MSE`.

The lightweight tier uses two antithetic Gaussian-noise pairs and one public
probe batch per step. The probe deterministically rotates over four cached
public probes. Compact and full owner-only JSONL streams retain all steps
`0..999`, including the exact coefficient MSE decomposition, pair-mean losses,
winner, Spearman rank association, lower-MSE/lower-loss concordance, regret,
and an audit that the same-step mechanism really used `C_MSE`.
The compact stream stores only a hash of each raw scale vector; the mode-0600
owner-full stream stores the exact scales so every oracle curve is auditable.

The five multiples are deliberately left unclamped. If constrained `C_MSE`
hits the configured search boundary, some diagnostic multiples can lie outside
the controller domain and can even have lower unconstrained MSE. Such a state
is marked boundary-censored rather than misreported as a global optimum.
Controller winner/regret inference uses only in-domain scopes containing at
least two eligible arms; all-five results are also reported for all states and
separately for non-censored states as sensitivity analyses.

Seventeen preregistered states receive a stronger check:

`0,1,2,5,10,20,50,100,200,300,400,500,600,700,800,900,999`.

Those states use 16 antithetic pairs and all four fixed public probes and keep
the existing verified analysis-only snapshot format. Counterfactual noise is
domain-separated from the real mechanism noise. This 17-state tier is the
lower-Monte-Carlo-noise validation tier; it is not pooled as if it were the
same measurement as the dense two-pair/one-probe every-step tier. Actual-draw
win/decrease probabilities and absolute/squared loss fidelity to non-DP MeZO
belong to this strong tier; the dense tier reports pair-mean loss, rank
association, concordance, winner share, and regret at every step.

## Statistical interpretation

The 1,000 steps in one trajectory are dependent repeated observations, not
1,000 independent samples. Each trajectory is first reduced to one row. Only
the resulting 12 rows enter population-level confidence intervals.

Support for coefficient MSE as a local loss surrogate requires directionally
coherent evidence:

- positive within-step Spearman correlation between theoretical MSE and mean
  one-step loss;
- lower-MSE/lower-loss concordance above `0.5`;
- frequent `C_MSE` wins or ties, low loss regret, and favorable comparisons to
  each of the other four arms.

The strong-state analysis independently checks the same quantities with much
lower Monte Carlo noise. A mixed or negative result remains a mixed or
negative result. Even a positive result is local evidence for this setup, not
a theorem that coefficient MSE monotonically determines final F1 or accuracy.

## Fixed execution profile

One `quad_h200` allocation requests one node, two H200 GPUs, two Slurm tasks,
eight CPUs per task, 192 GB host memory, and 24 hours. A real five-update
oracle-controller/every-step preflight runs inside that allocation. If it
passes, two lanes each run six trajectories, avoiding a second queue wait.

Every submitted run creates an immutable Scratch source snapshot and manifest
containing the complete Git-visible dirty tree hash, asset hashes, seed table,
analysis contract, and resource contract. The finalizer requires:

- 1,000 synchronized compact/full every-step records per trajectory;
- all same-step controller target/use audits to match;
- all 17 strong snapshots to verify;
- a normal final Trainer checkpoint;
- per-trajectory and 12-trajectory aggregate reports.

Exact commands are:

```bash
bash hpc/andyhpc/submit_k1_loss_alignment.sh --test-only
bash hpc/andyhpc/submit_k1_loss_alignment.sh
```

The first command asks Slurm only for a placement estimate. The second creates
the immutable snapshot and submits the single formal allocation.

## Configuration provenance

The official artifact identifies K=1 as DP-ZO and publishes `C=200` and
`LR=2e-6` for its K=1 RoBERTa/MNLI baseline, but does not publish an OPT/SQuAD
K=1 configuration. This controlled OPT-1.3B/SQuAD experiment uses those K=1
update-scale values as the initial condition; it is a loss-alignment study, not
a claimed reproduction of an undocumented paper configuration.
