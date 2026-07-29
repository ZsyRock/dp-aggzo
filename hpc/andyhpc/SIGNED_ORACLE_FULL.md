# Four-H200 full Signed-SlaClip oracle experiment

This is the owner-only, NON-PRIVATE feasibility experiment for scalar DP-ZO
and Signed SlaClip.  It submits one Slurm job and obtains one four-H200
allocation.  Four independent single-GPU training processes run concurrently
inside that allocation; no lane submits a nested job and no counterfactual
branch returns to the queue.

## Scientific profile

Every lane trains OPT-1.3B on SQuAD for 1,000 baseline scalar-DP-ZO updates:

- one zeroth-order direction (`n=1`), finite-difference radius `1e-3`;
- initial and fixed live-trajectory clipping threshold `C=10`;
- standard learning rate `2e-6`, Poisson rate `q=0.064`, public `B0=64`;
- nominal epsilon 2, delta `1e-5`, and add/remove adjacency;
- independent model/data (`--seed`), train-subset (`--train_set_seed`),
  direction, sampler, DP-noise, and oracle streams; each lane deliberately
  uses the same lane seed for model/data and subset selection and records both
  names separately in the immutable manifest;
- frozen oracle states after 0, 100, 500, 900, and 999 committed updates;
- `K=40`, the complete moment C grid, a sparse model-loss C grid, and the full
  eta grid; 200 paired antithetic exploratory loss draws, 400 independent
  confirmatory draws on four public probe batches, 1,000 noisy joint
  Signed-SlaClip releases, and observation-window sensitivity at `C_obs` and
  `4 C_obs` per state;
- exact raw moments, noiseless finite-K reconstruction, noisy joint-release
  reconstruction, train-minibatch and public-probe C-by-eta surfaces, the
  unclipped same-state MeZO reference, sign/curvature diagnostics, selected-C
  regret, and right-censoring diagnostics;
- online Signed SlaClip and all training-time oracle controllers disabled.

`C=10` and `lr=2e-6` are the established controlled K=1 feasibility settings,
not a claim that the paper specifies an OPT/SQuAD K=1 tuple.  The paper's
smallest OPT/SQuAD setting is `n=16`, `C=7.5`, and `lr=1e-5`.  The K=1 profile
is intentionally used here because the research question concerns scalar
DP-ZO/DP-MeZO and a signed scalar sketch.

The two loss surfaces answer different questions.  Frozen-private-minibatch
loss measures exact local alignment with the coefficient objective.  A fixed
public-probe loss tests whether that alignment transfers outside the batch.
Four complete training trajectories expose between-trajectory variability.
They still cannot prove that a local score monotonically determines final F1.
The pooled analyzer receives 20 checkpoint reports, but those states are
longitudinally dependent.  The independent scientific unit is each of the four
training trajectories, not each checkpoint.  Every report persists `run_id`,
`trajectory_id`, and `lane`; the analyzer also has a documented path-based
fallback for immutable snapshots created before those fields existed.

The ensemble reducer is deliberately two-stage.  It first reduces simulated
release rows within each frozen state, then gives the five dependent states
equal weight within their own trajectory.  Only the resulting four
one-row-per-trajectory values are summarized across lanes.  With `n=4`, those
summaries (mean, median, sample standard deviation, range, and the four raw
trajectory values) are descriptive only: no population confidence interval,
p-value, or state-level pseudo-replication is reported.

Raw per-example scales are persisted inside the immutable owner-only oracle
snapshots.  This is intentional: it allows later estimators and grids to be
tested without repeating OPT training.  These artifacts are therefore always
non-private research outputs and must never be published as a DP release.

## Resources and one-allocation execution

The request matches the largest healthy H200 node class currently available
through `quad_h200`:

```text
1 exclusive node, 4 x H200, 48 CPUs, 1,400,000 MiB requested RAM, 60 hours
4 concurrent srun steps, each 1 GPU, 12 CPUs, and 350,000 MiB RAM
```

The Slurm pre-timeout signal is sent to the batch shell only, eighteen hours
before the 60-hour limit.  This deliberately large grace window is necessary
because one scheduled state evaluates roughly 50,400 exploratory model-loss
branches plus confirmatory branches, and the Trainer callback can only act at
`on_step_end` after the current indivisible oracle snapshot finishes.  The
batch shell atomically publishes one shared stop-marker directory; it never
fans signals out to `srun` tasks.  Each in-process CUDA
wrapper waits until its trainer has registered the `SIGUSR1` callback, claims
one owner-only per-lane relay marker, and signals its trainer PID exactly once.
The callback finishes the current optimizer step, saves a Trainer checkpoint,
commits the matching DP mechanism/accountant state, and stops.  Complete
immutable oracle state directories are never deleted or overwritten.

The recovery guarantee is deliberately narrow:

- graceful `SIGUSR1` recovery is supported when TrainerState and
  `dp_runtime_state.pt` have the same global step;
- the trainer refuses a mismatched DP resume instead of silently resetting the
  accountant;
- a partially evaluated oracle state is not internally resumable and is never
  labelled `COMPLETE`;
- a hard node failure between synchronized checkpoints may require a manual
  audit; the scripts do not claim an uncertified exact resume.

Every retry restores the complete scientific environment (grids, repeats,
state schedule, checkpoint settings, and all six seed streams) from the
immutable submission manifest before verification and submission.  Current
shell defaults and caller overrides cannot silently change a resumed run.
Hard-kill leftovers matching the atomic snapshot writer's hidden
`.state-step-*.tmp-*` pattern are never deleted or interpreted as checkpoints.
Before trainers start, they are atomically moved into an owner-only forensic
quarantine and every retained file is hashed in an attempt report.  Unknown
hidden entries and completed immutable state directories are left untouched.

The source snapshot likewise contains only the explicit
`git ls-files -co --exclude-standard` set.  Its manifest hashes every
runtime-visible file, not
only Git-visible files, so an ignored cache or local module cannot silently
shadow an audited import.  `.git` metadata is copied separately only to prove
the exact commit and dirty status and is excluded from the runtime source
inventory.

Normal checkpoints are written every 100 updates and the newest 12 are kept;
the interrupt callback additionally saves the exact current step even when it
is not a multiple of 100.
Every scheduled Signed-oracle state is an immutable full frozen-state bundle
with model, optimizer, scheduler, RNG, DP state, minibatch/probe tensors,
reports, hashes, and `COMPLETE`.  These bundles are useful for later frozen
counterfactual analysis but retain their explicit `not resume certified`
semantics.

## Submit, observe, and resume

Validate resources without submitting:

```bash
bash hpc/andyhpc/submit_signed_oracle_full.sh --test-only
```

Submit the complete ensemble:

```bash
bash hpc/andyhpc/submit_signed_oracle_full.sh
```

The submitter prints the immutable output root and job ID.  If the attempt
stops after its eighteen-hour warning, resume all unfinished lanes in one new
four-H200 allocation using the same source snapshot and artifacts:

```bash
bash hpc/andyhpc/submit_signed_oracle_full.sh --resume /scratch/$USER/runs/dp-aggzo/experiments/signed-oracle-feasibility-full/<run-id>
```

Completed lanes are skipped.  Unfinished lanes autodetect their newest normal
Trainer checkpoint.  Existing `COMPLETE` Signed-oracle states remain in place;
the manifest and trainer consistency guards reject configuration or DP-state
drift.

Useful monitoring commands are:

```bash
squeue -j <job-id> -o '%.18i %.12P %.30j %.2t %.10M %.10l %.3D %R'
tail -f /scratch/$USER/runs/dp-aggzo/slurm/dpzo-soracle-full-<job-id>.out
```

## Output contract

The immutable root contains:

```text
submission_manifest.json
submission_manifest.sha256
submission_attempts.jsonl
progress_status.json
source_snapshot/
attempts/<job-id>/nvidia-smi.txt
attempts/<job-id>/quarantined_partial_snapshots.json   # resume attempts
attempts/<job-id>/lane{0..3}.{stdout,stderr}.log
quarantined_partial_snapshots/attempt-<job-id>/        # only if found
lane-{0..3}-trainseed-*/
ensemble_analysis/
```

Each lane retains:

```text
model_output/checkpoint-*/
model_output/dp_runtime_state.pt
model_output/privacy_events.jsonl
signed_oracle_output/oracle_checkpoints/state-step-*-signed-*/
attempts/<job-id>/runtime_metrics.json
attempts/<job-id>/RESUME_REQUIRED                     # graceful-stop lanes only
attempt_history.jsonl
final_metrics.json
signed_oracle_analysis/analysis_summary.json
signed_oracle_analysis/plots/
signed_oracle_analysis/plot_data/
signed_oracle_analysis/trajectory_state_metrics.csv
signed_oracle_analysis/trajectory_metrics.csv
signed_oracle_analysis/trajectory_ensemble_metrics.csv
LANE_COMPLETE
```

After a successful lane, the existing analyzer runs inside the same Slurm
allocation and creates all protocol CSVs and eight plots.  After all lanes
succeed, it runs once more over all 20 state directories and publishes
`ensemble_analysis/`, still within the same allocation.  Overall
`completion_status.json` is created only after all four lanes, every scheduled
Signed-oracle state, runtime metrics, final metrics, and per-lane analyses pass
their integrity checks.  Runtime finalization requires each lane to record its
H200 name and UUID, `CUDA_VISIBLE_DEVICES`, Slurm local/process IDs, and stable
trajectory ID, and verifies that the four successful lanes used four distinct
physical GPU UUIDs when they run together.  On resume, a lane may legitimately
move to another H200; UUID uniqueness is checked within each Slurm allocation
and the completion record retains the full lane-to-UUID history by job ID.

If the batch shell reaches its normal collection phase, it writes
`progress_status.json`.  Only an unfinished lane that observed the shared
graceful-stop marker *and* confirmed an in-process `SIGUSR1` relay writes
`lane-*/attempts/<job-id>/RESUME_REQUIRED`; the marker is advisory evidence of
that graceful-stop path, not by itself resume certification.  A hard node loss
or unrelated failure may produce neither file, so the next attempt must rely on
the immutable manifest, checkpoint/DP-state guards, and logs.  No interrupted
path manufactures a successful completion marker.  Likewise, an integrity
failure writes `finalization_failure_status.json` instead of blocking a later
audited retry with a false completion marker.
If a plot is scientifically inapplicable because its required numeric fields
are absent, the analyzer records a `skipped` entry with an explicit reason and
the finalizer preserves it as a warning.  A missing analysis summary, malformed
plot manifest, missing written plot/data file, or failed trajectory reducer is
still fatal.  Thus a legitimate visualization omission cannot invalidate an
otherwise complete expensive run, while a real analyzer failure cannot be
mistaken for success.
