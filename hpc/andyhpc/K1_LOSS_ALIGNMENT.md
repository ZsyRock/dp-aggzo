# K=1 coefficient-MSE versus loss experiment

This owner-only experiment tests a narrower claim than final training utility:
at frozen states from independent DP-ZO trajectories, does the exact
coefficient-MSE threshold also make a one-step public-probe loss decrease more
likely or larger than `0.25C*`, `0.5C*`, `1.5C*`, and `2C*`?

The primary non-DP target is ordinary MeZO's `sum(a_i)/B`, where `B` is the
realized Poisson batch size. The report separately retains the DP mechanism's
`sum(a_i)/B0` reference. These two objectives must not be described as the
same threshold.

## What is and is not implied by coefficient MSE

Let `u` be the selected non-DP coefficient, `u_C_tilde` the clipped/noisy
release, `e_C = u_C_tilde-u`, and `z` the one public direction. For `K=1`,

`E ||Delta_C-Delta_nonDP||^2 = learning_rate^2 * ||z||^2 * E[e_C^2]`.

Thus the exact `C_MSE` also exactly minimizes expected squared parameter-update
distance. If the public-probe loss is locally `G`-Lipschitz and the non-DP step
has positive decrease margin `m`, Markov's inequality gives

`P(loss_C >= loss_before) <= G^2 * E||Delta_C-Delta_nonDP||^2 / m^2`.

Therefore `C_MSE` maximizes this distribution-free *lower bound* on the
probability that a decrease survives. It does not generally maximize the
actual probability or amount of loss decrease: loss also depends on the
orientation of the error, local gradient/curvature, and effective step size.
The experiment below directly measures that missing empirical link rather than
assuming it.

The preregistered design uses 12 independent RNG trajectories, five states per
trajectory, eight antithetic Gaussian-noise pairs per state, and four fixed
public probe batches with evaluation batch size 32. The trajectory is the
population-level independent unit; states and noise pairs are nested repeated
measurements. All 12 trajectories run in one H200 Slurm allocation, after a
one-update real-GPU preflight in that same allocation. One H200 is the default
because it currently has an earlier scheduler reservation and the preregistered
work fits the twelve-hour limit; `--gpus 2` enables two parallel lanes when that
request has a better queue estimate.

The official artifact gives `C=200`, `LR=2e-6` for its K=1 RoBERTa/MNLI
baseline but does not disclose OPT/SQuAD K=1 hyperparameters. Those values are
used here to control the K=1 update scale; this is an OPT loss-alignment study,
not a claimed reproduction of an undocumented paper configuration.

```bash
bash hpc/andyhpc/submit_k1_loss_alignment.sh --test-only
bash hpc/andyhpc/submit_k1_loss_alignment.sh
bash hpc/andyhpc/submit_k1_loss_alignment.sh --gpus 2
```

The immutable Scratch run contains `submission_manifest.json`, a source
snapshot, per-trajectory final metrics and light oracle reports,
`aggregate_loss_alignment.json`, and `completion_status.json`. The light
intermediate snapshots intentionally omit model weights; each trajectory's
normal best/last Trainer checkpoint set is retained.
