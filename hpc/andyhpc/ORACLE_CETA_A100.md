# Oracle C–eta coupled pilot on two A100 GPUs

This profile is an owner-only, **NON-PRIVATE** scalar DP-ZO experiment. It
uses exact per-example scales in one live training arm to test whether the
quantities targeted by Signed SlaClip contain enough information to adapt the
clipping threshold `C` and learning rate `eta`. Its outputs cannot be claimed
as a differentially private release.

`C0=10` and `eta0=2e-6` are the established controlled starting values for the
repository's scalar OPT-1.3B/SQuAD feasibility experiments. They are not
presented as a paper-recommended `n=1` tuple. Noise is calibrated against the
1,000-step accounting horizon even though the default live pilot commits only
30 steps.

The exact Poisson objective, rolling loss-surrogate anchor, strict lag-one
timing, and four Signed-information levels are specified in
`docs/ORACLE_CETA_LOSS_SURROGATE.md`.

## One-allocation protocol

One Slurm job requests one A100 node, two A100 GPUs, 16 CPUs, 192 GiB of host
memory, and the 60-hour partition maximum. It never submits a nested job.

1. Verify the immutable source snapshot, offline OPT-1.3B/SQuAD assets, and
   the two physical A100 devices.
2. Run two paired single-GPU arms concurrently:
   - `fixed_dpzo`: keeps `C=C0` and `eta=eta0`;
   - `raw_loss_surrogate_lag_one_rolling`: exact raw statistics at state `t` choose the
     stabilized live `C` and `eta`.
3. In both arms, use `METHOD=slaclip`, release the `1+2K` Signed SlaClip
   vector with `K=40`, keep the
   Signed online controller and legacy MSE controller disabled, and record
   raw-oracle, noiseless-K40, and noisy-Signed shadow selections.
4. Treat the joint lane's immutable step-0 Signed-oracle snapshot as Gate-1;
   no redundant third model trajectory is loaded merely to repeat that state.
5. Optionally run `raw_loss_surrogate_lag_one_c_only` after both required arms, still in
   the same allocation.
6. Analyze all completed artifacts and finalize the run before releasing the
   allocation.

The paired arms use identical initial model/data, minibatch sampler, random
direction, and DP-noise seeds. Full C-by-eta surfaces are scheduled at the
preregistered frozen states `0,5,10,20,29`; lightweight selected-candidate
comparisons and controller statistics are retained at every step.

## Submit and resume

Check schedulability without creating a run:

```bash
bash hpc/andyhpc/submit_oracle_ceta_a100.sh --test-only
```

Submit:

```bash
bash hpc/andyhpc/submit_oracle_ceta_a100.sh
```

Enable the optional C-only ablation:

```bash
ORACLE_CETA_RUN_C_ONLY=1 \
  bash hpc/andyhpc/submit_oracle_ceta_a100.sh
```

Six hours before the wall-time limit, Slurm signals only the batch shell. The
shell publishes a shared stop marker, and each in-process CUDA wrapper relays
exactly one `SIGUSR1` after its Trainer callback is ready. A resumable
checkpoint must bind the model, Trainer step, DP mechanism/accountant state,
current and pending `C/eta`, controller state, and controller RNG streams to
the same committed step.

Resume an incomplete run with its immutable source and manifest:

```bash
bash hpc/andyhpc/submit_oracle_ceta_a100.sh \
  --resume /scratch/$USER/runs/dp-aggzo/experiments/oracle-ceta-coupled/<run-id>
```

Completed Gate-1 or lane directories are skipped. Existing per-step records
must be append-idempotent; a resumed process must reject controller,
accountant, or Trainer step mismatches rather than resetting them.

## Output layout

All large and non-private artifacts remain owner-only under Scratch:

```text
submission_manifest.json
submission_manifest.sha256
submission_attempts.jsonl
source_snapshot/
attempts/<job-id>/nvidia-smi.txt
arms/fixed_dpzo/
arms/raw_loss_surrogate_lag_one_rolling/
arms/raw_loss_surrogate_lag_one_c_only/        # optional
arms/*/signed_oracle_analysis/analysis_summary.json
analysis/analysis_summary.json
progress_status.json
completion_status.json
```

Normal checkpoints are saved every ten committed steps (the same cadence as
evaluation, as required by `load_best_model_at_end`), with at most eight
retained per lane. A signal checkpoint also saves the exact current step.
Raw per-example scales must never be printed to Slurm stdout/stderr; they may
only appear in the owner-readable oracle output.

Before releasing the allocation, the existing Signed-oracle analyzer processes
every COMPLETE frozen-state snapshot in each lane. These per-lane reports
compare empirical one-step loss surfaces against raw moments, noiseless K-bin
reconstruction, and the actual noisy Signed release. The top-level trajectory
analysis separately compares fixed and strict lag-one closed-loop training.

## Validated implementation boundary

The HPC runner centralizes the tested `--oracle_ceta_*` interface. The Python
trainer implements:

- `--dp_accounting_horizon_steps 1000` while `--max_steps` remains 30;
- `oracle_ceta_mode=fixed|joint|c_only`;
- the shared candidate multiplier/absolute grids, C/eta bounds, EMA,
  maximum-relative-change and weak-signal controls;
- exact checkpoint/restore of dynamic `C`, dynamic `eta`, pending lag-one
  targets, stabilization state, and diagnostic RNG;
- auditable per-step raw/noiseless/noisy selections in
  `model_output/privacy_events.jsonl`;
- `scripts/analyze_oracle_ceta.py`.

Submission is gated on controller, main-coordinate regression, serialization,
static HPC-profile, and local smoke tests. Runtime Gate-1 is the immutable
state-0 oracle snapshot produced inside the allocation.
