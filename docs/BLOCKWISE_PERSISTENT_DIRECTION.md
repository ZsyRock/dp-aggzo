# Blockwise Persistent-Direction Oracle Experiment

This experiment changes only two lifecycles in the existing scalar DP-ZO +
Signed-SlaClip oracle trainer. It does not change finite-difference scales,
Signed coordinates, moment reconstruction, the theoretical or empirical
oracle, Gaussian noise, or privacy-accountant calls.

## Direction lifecycle

Set `--zo_direction_period_length T`. At global optimizer step `t`, the trainer
uses period `r = floor(t / T)` and obtains the public direction seed from the
existing function as `direction_seeds(random_direction_seed, r, n)`. Replaying
that seed regenerates the exact model-sized Gaussian direction `z`.

Thus all steps in period `r` use the same `z`, while every step still recomputes

```text
[L(theta + phi z; x_i) - L(theta - phi z; x_i)] / (2 phi)
```

at its current parameters and minibatch. For `T=1`, the seed call is exactly
the historical `direction_seeds(base_seed, global_step, n)` call. The supported
study grid is `T in {1, 2, 4, 8, 16}`; the implementation accepts any positive
integer. Persistent periods require a non-negative public direction seed.

When `--zo_period_anchor_num_directions m` is greater than one, period step
zero instead executes the ordinary vector DP-AggZO query and model update with
`m` public Gaussian directions. Let `a_tilde` be that same already-private
released coefficient vector. The direction retained for steps `1,...,T-1` is

```text
v_anchor = sum_j a_tilde[j] z_j
z_anchor = v_anchor / RMS_model(v_anchor),
RMS_model(v) = ||v||_2 / sqrt(number of trainable parameters).
```

This is model-space normalization, not merely normalization of `a_tilde`.
Consequently `z_anchor` has coordinate RMS one, matching the original MeZO
convention `z ~ N(0,I)` (whose expected coordinate RMS is one and whose
expected L2 norm is `sqrt(d)`). The implementation streams over parameters
and regenerates the public directions from seeds, so no model-sized anchor is
stored. Only public seeds, post-processed DP weights, the rescale factor, and
normalization metadata enter a checkpoint. The period-start update itself is
unchanged; constructing and normalizing the persistent direction is only
post-processing and does not add a private query or accountant step.

## Controller lifecycle

Set `--oracle_ceta_reset_each_period true` to make every period an independent
local episode. The first update uses the configured
`(dpzero_clip_threshold, learning_rate)`. Existing source-step statistics still
select a strict lag-one target. At a period boundary, the final target is first
logged, then explicitly discarded, and the next step is reset to the same
anchor. Warm-up and update-frequency scheduling also restart at the boundary.

The direction and reset switches are independent:

- `T=1, reset=false` is the strict old-code numerical regression path.
- `T=1, reset=true` is a sequence of one-step episodes. Every actual update
  uses the anchor because each newly selected lag-one target is discarded.
- `T>1, reset=true` applies adaptation within a persistent-direction episode
  and prevents controller state from leaking into the next episode.

The reset does not call or modify the privacy accountant. The run remains an
explicitly non-private oracle diagnostic because the existing live oracle uses
raw per-example scales.

## Logging and resume

When either period feature is active, every mechanism event adds both flat
fields and a `blockwise_direction_period` object containing:

```text
period_id, step_in_period, period_length_T, direction_id, direction_seeds,
C_at_period_start, eta_at_period_start, C_before_step, eta_before_step,
C_target, eta_target, C_after_step, eta_after_step,
C_for_next_step, eta_for_next_step, period_reset
```

`C_after_step` and `eta_after_step` are the pending lag-one target before an
optional boundary reset. `C_for_next_step` and `eta_for_next_step` are the
actual post-reset controls. This distinction makes
`stats_t -> control_(t+1) -> optional reset` unambiguous.

`dp_runtime_state.pt` stores the next global step, period position, public
direction seeds, RMS-normalized anchor weights and rescale metadata,
period-start control anchor, and controller state. A mid-period resume therefore
regenerates the same direction and continues without mixing the previous or
next period's controller state.

## Recommended comparison

For each `T` run a common-random-number pair with `ORACLE_CETA_MODE=fixed` and
`ORACLE_CETA_MODE=joint`, both with period reset enabled. Join their
`privacy_events.jsonl` records by training seed, period, and step. The existing
`post_update_private_batch_loss`, oracle/shadow loss diagnostics, controller
curves, and final metrics provide the fixed-versus-adaptive comparisons without
adding a new loss oracle.

The strict compatibility check is:

```bash
ZO_DIRECTION_PERIOD_LENGTH=1 \
ORACLE_CETA_RESET_EACH_PERIOD=false \
bash opt/examples/dpaggzo.sh
```

For one period-aware arm, keep all established oracle settings and add:

```bash
ZO_DIRECTION_PERIOD_LENGTH=8 \
ORACLE_CETA_RESET_EACH_PERIOD=true \
ORACLE_CETA_ENABLED=true \
ORACLE_CETA_MODE=joint \
bash opt/examples/dpaggzo.sh
```

Use a distinct `OUTPUT_DIR` for every `(T, mode, seed)` tuple. On AndyHPC, run
the finite set of arms sequentially inside one Slurm allocation so the study
queues once; checkpoint/resume remains per output directory.
