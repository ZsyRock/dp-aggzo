# DP-AggZO + SlaClip: strictly matched experiments

This repository studies one controlled question: for a fixed DPZero or
DP-AggZO experiment, what changes when SlaClip is added to the same baseline?
Every experiment pair therefore contains exactly two arms:

1. `baseline`: the selected base algorithm with a fixed clipping threshold;
2. `slaclip`: SlaClip plus that same base algorithm, with a privately adapted
   clipping threshold.

All public training, sampling, privacy, model, data, and seed settings are
shared by the two arms. Only the method selector and output identity differ.
There is no third arm: **SlaClip-Q is not implemented or evaluated in this
revision**. Legacy spellings and aliases are rejected rather than silently
mapped to another method.

## Experiment identity

The number of zeroth-order random directions is denoted by `n` in the OPT
frontend and by `num_directions` in the strict configuration:

| Base algorithm | Required directions | Paired comparison |
| --- | ---: | --- |
| DPZero | `n = 1` | DPZero vs. SlaClip+DPZero |
| DP-AggZO | `n > 1` | DP-AggZO vs. SlaClip+DP-AggZO |

Changing `n` changes the base algorithm. It is not the SlaClip treatment.
Consequently, the supplied `n=1` and `n=64` YAML files define two separate
pairs; comparing those files directly does not isolate the effect of SlaClip.

Within one pair, the resolver hashes a single shared configuration and checks
that both arms have identical hyperparameters, privacy settings, public random
direction seeds, sampling mode, and DP-noise mode. When an explicitly seeded
non-private mode is selected, its sampler and noise seeds are shared too.
SlaClip parameters are also part of the shared configuration, although the
baseline arm does not use its slack coordinates. Each arm receives a distinct
method name, tag, result log, and model-output directory.

## Mechanism summary

The shared mechanism consumes a matrix of per-example zeroth-order
coefficients with shape `[num_directions, batch]`. It clips each column to the
current L2 threshold, sums the clipped columns, divides by the public expected
batch size, and adds calibrated Gaussian noise.

- `baseline` keeps the configured threshold fixed.
- `slaclip` jointly releases noisy slack coordinates and uses only that private
  release to update the next threshold, bounded by `c_min` and `c_max`.
- Model-update noise and slack noise use independent, domain-separated random
  streams. Adding slack coordinates therefore does not advance the update
  stream.
- A Poisson-sampled empty minibatch is a valid mechanism step: it releases
  pure noise and is still counted by the privacy accountant.
- If `expected_batch_size` is omitted, it is computed as the public training
  set size multiplied by `sample_rate`.
- If `num_slack_bins` is omitted, the implementation uses the SlaClip paper's
  table values when applicable and otherwise the documented automatic bound.

The implemented `C / expected_batch_size` sensitivity convention assumes
add/remove adjacency, equivalently a fixed public universe in which an empty
record and one bounded record are adjacent. Under replace-one adjacency, the
generic bound is normally `2C / expected_batch_size`; use of that neighboring
relation therefore requires a corresponding mechanism and accounting
recalibration. Strict YAML configs must record `dp.adjacency: add_remove` and
the canonical SlaClip setting `slaclip.beta: 0.5`; alternatives are rejected
rather than silently receiving the same privacy label.

### Which clipping threshold is configurable?

`dp.clip_threshold` has one deliberately shared meaning inside a pair:

- for `baseline`, it is the fixed clipping threshold `C` for every step;
- for `slaclip`, it is the initial threshold `C_0`, after which canonical
  SlaClip adapts `C_t` privately;
- `slaclip.c_min` and `slaclip.c_max` bound that adaptive trajectory, while
  `slaclip.eta` controls its update speed.

The SlaClip starting threshold and bounds are therefore configurable. There is
no separate fixed "target clipping quantile" knob: adding one would define a
different algorithm, and this repository does not implement or emulate
SlaClip-Q. The shared `C_0` is intentional; giving only SlaClip a different
initial threshold would no longer be a same-parameter baseline comparison.

The Opacus RDP accountant calibrates the noise multiplier from the requested
epsilon, delta, sample rate, and number of steps. The same calibration is used
for both arms; there is no separate dataset-size query or hidden privacy-budget
split. The YAML `epsilon` and `delta` are **per-arm targets**. If both models or
other arm-specific outputs are released from the same private training data,
their privacy losses must be composed; the pair as a whole cannot be described
using one arm's epsilon and delta. Basic sequential composition gives the
conservative sum of arm epsilons and deltas, while a joint RDP analysis may give
a tighter bound.

### Signed SlaClip and MSE-based threshold control

Scalar DP-ZO (`n = 1`) also supports an explicit signed-SlaClip variant inside
the existing `slaclip` arm. It jointly releases the original model-update
coordinate and two mutually exclusive signed slack blocks, reconstructs a
private signed bin-averaged CDF, and can select the next threshold with a
tail-bound robust MSE controller. The per-example extended vector retains the
same L2 bound, so this remains one joint Gaussian release and one accountant
step; only the original scalar coordinate updates the model.

The release cannot determine mean excess beyond the current clipping window.
Adaptive runs must supply explicit positive and negative tail mean-excess
bounds, normally calibrated from public data. The full construction,
normalization, privacy argument, controller semantics, limitations, runnable
commands, and oracle boundary are documented in
[`docs/SIGNED_SLACLIP_MSE_CONTROLLER.md`](docs/SIGNED_SLACLIP_MSE_CONTROLLER.md).

## Installation

The pinned environment targets Python 3.9.18, PyTorch 2.4.0 with CUDA 12.1,
Transformers 4.28.1, and Opacus 1.4.0:

```bash
conda env create -f environments.yml
conda activate dpzero
python -m pip install -e .
```

The editable install is important because both model frontends import the
shared `dp_aggzo` package. Model and dataset downloads require network access
and sufficient local storage. The CUDA wheel also requires a compatible NVIDIA
driver; CPU unit tests do not establish that a particular GPU can complete a
full training run.

For RoBERTa, obtain the
[LM-BFF dataset archive](https://nlp.cs.princeton.edu/projects/lm-bff/datasets.tar),
place `datasets.tar` in `roberta/data/`, then prepare its layout once from a
clean data directory:

```bash
cd roberta/data
bash prepare_datasets.sh
cd ../..
```

OPT tasks and model weights are obtained through the Hugging Face loaders and
do not use the RoBERTa data-preparation script.

### HPC preflight and scheduler template

After cloning on the HPC, environment creation and data/model availability are
still required; cloning alone cannot verify a GPU driver or populate private
cluster storage. Run the offline preflight after activating the pinned
environment:

```bash
python scripts/hpc_preflight.py \
  --require-cuda \
  --require-roberta-data \
  configs/roberta/mnli_dpaggzo_n64_analysis.yaml
```

The preflight performs no downloads and writes no files. It checks the exact
Python and critical package pins, imports both the shared package and the real
RoBERTa entry point/custom Trainer from this checkout, validates the strict
config and wrapper, inspects CUDA, checks the expected `TASK/K-SEED` RoBERTa
files, and reports Hugging Face/Torch cache placement. Add `--json` for batch
automation.

Set caches on persistent project or scratch storage before downloading model
weights:

```bash
export HF_HOME=/path/to/persistent/dp-aggzo-cache/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME=/path/to/persistent/dp-aggzo-cache/torch
```

`scripts/slurm/run_paired.sbatch` is a portable starting template. It uses a
two-task array (`0=baseline`, `1=slaclip`), initializes Conda explicitly,
preflights each allocation, and safely shares one immutable pair manifest.
Cluster-specific partition, account, module, and time/memory settings remain
the user's responsibility. Its 24-hour walltime is only a template value;
choose a limit from a short benchmark that leaves enough margin to finish the
arm, because the current strict launcher does not resume interrupted arms.
Supplied YAMLs set
`runtime.cuda_visible_devices: inherit`, so Slurm's assigned visibility is not
overwritten. For a local single-GPU run, set `CUDA_VISIBLE_DEVICES=0` in the
shell before launching. Submit the analysis pair, for example, with:

```bash
sbatch \
  --export=ALL,CONFIG_PATH=configs/roberta/mnli_dpaggzo_n64_analysis.yaml,\
OUTPUT_ROOT=/path/to/scratch/dp-aggzo-analysis \
  scripts/slurm/run_paired.sbatch
```

On compute nodes without network access, populate the Hugging Face caches on a
network-enabled login or transfer node first, then enable the cluster's normal
offline settings. Hold model revisions and prepared data fixed as experiment
provenance.

## Strict RoBERTa pairs

The strict paired runner currently targets the RoBERTa frontend. Two
privacy-safe logging examples and one analysis-only example are included:

- `configs/roberta/mnli_dpzero_n1.yaml`
- `configs/roberta/mnli_dpaggzo_n64.yaml`
- `configs/roberta/mnli_dpaggzo_n64_analysis.yaml`

Start with a dry run. It validates every supplied config, expands exactly the
`baseline` and `slaclip` arms, writes the resolved manifest, and prints the
commands without starting model training:

```bash
python scripts/run_paired.py \
  configs/roberta/mnli_dpzero_n1.yaml \
  configs/roberta/mnli_dpaggzo_n64.yaml \
  --dry-run
```

Run one complete pair with:

```bash
python scripts/run_paired.py configs/roberta/mnli_dpaggzo_n64.yaml
```

For the requested analysis workflow, the dedicated config keeps the DP
mechanism and accountant active while enabling exact, non-private diagnostics:

```bash
# Baseline only, using the config's fixed C.
python scripts/run_paired.py \
  configs/roberta/mnli_dpaggzo_n64_analysis.yaml \
  --only baseline

# SlaClip+DP-AggZO only, starting from that same C_0.
python scripts/run_paired.py \
  configs/roberta/mnli_dpaggzo_n64_analysis.yaml \
  --only slaclip
```

Running the two commands against the same output root completes one matched
pair. To choose another initial threshold, copy the analysis YAML to a new
experiment config, give it a new `name`, change `dp.clip_threshold`, and keep
it within `[slaclip.c_min, slaclip.c_max]`. The content hash and output path
then change automatically.

An alternate root keeps another run tree separate:

```bash
python scripts/run_paired.py \
  configs/roberta/mnli_dpaggzo_n64.yaml \
  --output-root outputs/another-study
```

`--only baseline` or `--only slaclip` is available for debugging or scheduling
one arm separately. The runner still resolves and validates the complete pair,
but a single executed arm is not by itself a completed comparison.

The YAML schema is strict. Unknown sections, duplicate keys, legacy method
fields, unsupported backends, and inconsistent base-algorithm/direction pairs
fail before either subprocess starts. The current paired examples also use one
process, gradient accumulation of one, and a constant learning-rate schedule,
which are the audited constraints of the custom DP-AggZO update path. Formal
RoBERTa runs additionally require plain `few_shot_type=prompt`; prompt
demonstrations are rejected because a sampled item could otherwise depend on
multiple private records. RoBERTa already materializes each training record
once, independently of its public evaluation-time `num_sample` setting.

## OPT pairs

OPT uses the same mechanism and accepts only `METHOD=baseline` or
`METHOD=slaclip`, but it does not yet have a strict YAML resolver. Run its
wrapper twice with one immutable set of public settings and change only
`METHOD`, `TAG`, and `OUTPUT_DIR`. For example:

```bash
common=(
  CUDA_VISIBLE_DEVICES=0
  MODEL=facebook/opt-1.3b
  TASK=SST2
  MODE=ft
  N=16
  TRAIN=1000
  DEV=500
  EVAL=1000
  STEPS=1000
  EVAL_STEPS=250
  LR=1e-5
  EPS=1e-3
  DP_EPS=2
  DP_DELTA=1e-5
  DP_CLIP=7.5
  DP_SAMPLE_RATE=0.064
  RANDOM_DIRECTION_SEED=100
  PRIVACY_RNG_MODE=system
  LOGGING_MODE=dp_safe
)

env "${common[@]}" \
  METHOD=baseline \
  TAG=sst2-n16-baseline \
  OUTPUT_DIR=result/sst2-n16/baseline \
  bash opt/examples/dpaggzo.sh

env "${common[@]}" \
  METHOD=slaclip \
  TAG=sst2-n16-slaclip \
  OUTPUT_DIR=result/sst2-n16/slaclip \
  bash opt/examples/dpaggzo.sh
```

This is a manual pair: unlike `scripts/run_paired.py`, the OPT wrapper cannot
detect an accidental public-hyperparameter difference between the two shell
commands. Preserve the printed arguments and resolved metadata for review.
Use `N=1` for a DPZero pair and `N>1` for a DP-AggZO pair. Relative output
paths are interpreted from the `opt/` directory because the wrapper changes to
that directory before launching Python. The OPT mechanism has the same
add/remove-adjacency assumption; its manual wrapper does not provide a
replace-one mode.

## Randomness and logging modes

Public random directions, Poisson sampling, private update noise, and SlaClip
slack noise have separate controls. The paired YAML shares the public
model/data and direction seeds across arms. The private sampling/noise behavior
is selected explicitly:

| `privacy_rng_mode` | Sampler / DP-noise seeds | Pairing behavior | Per-arm claim eligibility |
| --- | --- | --- | --- |
| `system` | Both must be absent/`null` | Each process draws fresh, unpersisted system entropy for Poisson sampling and for update/slack noise. Arms share the mode and distribution, not individual draws | Eligible only with `dp_safe` logging |
| `reproducible_non_private` | Both are required and shared | Sampler and update-noise draws can match across arms; the independent slack stream cannot shift the update stream | Disabled by design |

The system-mode restriction keeps the sampling randomness internal to the
subsampling-amplified mechanism. A formal pair deliberately does not promise
draw-by-draw matching between arms. The reproducible mode is intended for
public-data debugging, exact controlled comparisons, and mechanism tests. A
persisted or published sampler or DP-noise seed must not be used to support a
formal privacy statement.

In `system` mode, Python's `secrets` module supplies the hidden seeds, but the
Gaussian and Poisson draws themselves come from ordinary `torch.Generator`
instances. This is not Opacus `secure_mode` and is not a CSPRNG-backed,
information-theoretic defense against RNG-state compromise. Per-arm
eligibility assumes the pseudorandom streams remain unpredictable to the
adversary and their process state is protected.

Logging has a separate mode switch:

| `logging_mode` | Contents | Training-event artifact status |
| --- | --- | --- |
| `dp_safe` | Public configuration, cumulative accountant values, and post-processing of released DP values | Conditionally eligible under the stated external assumptions |
| `diagnostic_non_private` | Also includes elapsed timing, exact private coefficient/norm/clipping data, clipping/noise decomposition, and post-update private minibatch loss | Ineligible; analysis only |

Manifest v2 therefore sets
`privacy.training_event_artifact_claim_eligible: true` only for the `system` +
`dp_safe` combination. It separately records that model-update accounting is
enabled, whether exact non-private data is present, the per-arm training
accountant scope, composition requirements, and
`whole_output_artifact_dp_status: not_established`. Eligibility is not a proof
that external privacy assumptions were satisfied and never assigns one arm's
bound to the pair or the entire output directory.

In `diagnostic_non_private`, every private mechanism step records a versioned
analysis block containing:

- every per-example L2 norm in the `[num_directions, batch]` zeroth-order
  coefficient space, plus min/max/mean/std/RMS, quantiles, exact clipped and
  unclipped counts, configurable normalized histogram edges, and clip-factor
  statistics;
- per-direction coefficient min/max/mean/std/RMS;
- exact unclipped aggregate, clipped aggregate, clipping delta, released
  update, and realized noise vectors, with L2 norms, cosine similarities,
  relative clipping error, and realized signal-to-noise ratio;
- for SlaClip, the exact no-noise slack indicator beside its released noisy
  indicator, plus lower/upper threshold-bound hits;
- the post-update private minibatch loss, realized batch size, and elapsed
  time.

These quantities are directional-derivative coefficient statistics, not the
full model-parameter gradient tensor. They are exact with respect to the
implemented DP-AggZO query, and they are highly private. The model update can
still be clipped, noised, and accounted while this switch is enabled, but the
diagnostic event log and any directory containing it are not a DP release.
Keep them access-controlled and do not publish them with a DP claim. The
wrappers switch new analysis files to owner-only permissions (`umask 077`),
and the runtime writes its ledger/config/state files as mode `0600`; scheduler
logs, copied summaries, backups, and external trackers still need separate
access controls.

## Outputs and continuation

For a strict RoBERTa config, outputs are isolated as follows:

```text
<output_root>/<name>-<config_hash_prefix>/
├── resolved_manifest.json
├── baseline/
│   ├── results.jsonl
│   └── model_output/
└── slaclip/
    ├── results.jsonl
    └── model_output/
```

The manifest records the canonical shared configuration, full hash, pair ID,
Git commit when available, a content hash of the runtime source tree,
structured per-arm/composition privacy metadata, per-arm environment, command,
and output paths. Manifest v2 explicitly distinguishes an accounted training
mechanism from the unestablished DP status of the complete directory. Older
ignored local v1 manifests are not compatible with this schema; use a new
`--output-root` after upgrading rather than mixing old and new artifacts. A
model output directory can additionally contain:

- `resolved_config.json`: backend-resolved DP and training metadata;
- `privacy_events.jsonl`: one event per private mechanism release, including
  threshold and accountant state permitted by the selected logging mode;
- `dp_runtime_state.pt`: current SlaClip threshold, privacy-accountant state,
  global step, and the resumable mechanism state allowed by the RNG mode;
- backend checkpoints/tokenizer files and evaluation result files;
- `final_metrics.json` on the RoBERTa frontend.

After both arms finish, create a read-only JSON summary with:

```bash
# The summary can contain exact private diagnostic aggregates. Shell
# redirection uses the current umask, so make the new file owner-only.
umask 077
python scripts/summarize_pair.py \
  /path/to/<pair-id>/resolved_manifest.json \
  > pair_summary.json
```

The summarizer strictly validates v2 identity and JSON/JSONL structure, reports
missing arms without inventing a comparison, extracts final epsilon/threshold
state, computes numeric `slaclip - baseline` metric deltas, and summarizes
diagnostic scalar time series without copying raw per-example arrays. Its
output keeps non-private diagnostics labelled as analysis-only, not as a DP
release. Because the summarizer writes to stdout, the shell's umask controls
the permissions of a redirected output file; keep `umask 077` (or an
equivalent access-control policy) in effect for diagnostic summaries.

The same YAML produces the same pair ID and output paths. The strict paired
launcher is a fresh-run launcher: it refuses to start an arm if that arm's
model-output directory or result log already exists. Use a new `--output-root`
for a separate run rather than mixing or overwriting evidence.

The current RoBERTa paired path does **not** create a same-step model,
optimizer, scheduler, Trainer, mechanism, and accountant checkpoint bundle.
`dp_runtime_state.pt` protects and audits the mechanism/accountant state, but
by itself is not a complete training checkpoint and must not be used to resume
an interrupted arm. If an arm is interrupted, retain its directory for audit
and restart it under a new `--output-root`. Do not delete only selected privacy
artifacts or point a fresh model at the old ledger. Safe continuation would
require an explicit atomic bundle whose model/Trainer step and DP state match,
plus launcher support that verifies its manifest/config identity; that feature
is intentionally not claimed in this revision. Each completed mechanism step
still commits DP runtime state before writing its event, so a crash cannot make
the event ledger look more fully accounted than the committed state.

## Classification metrics

The RoBERTa classification path reports five common metrics from model logits:

- `accuracy`;
- `macro_precision`;
- `macro_recall`;
- `macro_f1`;
- `macro_auroc`.

Macro precision, recall, and F1 include every class represented by a logit
column and use zero for undefined per-class divisions. Binary AUROC uses the
positive-class softmax probability; multiclass AUROC is macro one-vs-rest. If
the evaluated split omits a required class, AUROC is undefined and recorded as
`NaN` by the metric helper and as JSON `null` in the strict final artifact.
RoBERTa may prefix these names with an evaluation split, task, or `eval_`
namespace in its final files.

OPT retains its task-native evaluator and does not currently promise this
five-metric set. That evaluator covers both classification and generation, and
its classification path does not expose a stable `[num_examples, num_classes]`
logit matrix to the shared helper. In particular, do not derive AUROC from its
discrete argmax predictions.

The strict examples set `runtime.run_test: false`; this maps to `RUN_TEST=0` in
the RoBERTa wrapper. Enable test evaluation only when the test labels and the
decision to evaluate are public under the experiment's threat model.

## Privacy boundary

Every epsilon/delta value in this repository means the cumulative accountant
value for one arm through the stated Poisson-sampled training step, covering
the model-update release and, for SlaClip, its jointly accounted slack release.
It does not by itself certify `final_metrics.json`, the full output directory,
the surrounding run, or the joint release of both arms.

The following conditions are required before describing an artifact as a DP
run:

- use `privacy_rng_mode: system` and `logging_mode: dp_safe`;
- keep the dataset size or explicit expected batch size public and fixed;
- state and use the add/remove (or fixed-universe empty-to-record) adjacency
  relation assumed by the `C / expected_batch_size` sensitivity calibration;
- define one materialized training item as one private record; on RoBERTa this
  requires plain prompts without private demonstrations;
- use the configured Poisson sample rate, clipping rule, noise calibration,
  accountant, delta, and total mechanism-step count;
- interpret configured and logged epsilon/delta as per-arm values, and compose
  every independently trained/re-run arm or additional mechanism that used the
  same private records;
- include empty sampled batches as noised and accounted mechanism steps;
- do not release exact private coefficient norms, private minibatch loss, or
  other unaccounted training-data diagnostics;
- do not persist or publish secret Poisson-sampler or DP-noise seeds/states;
- treat every validation and test split used during training, checkpoint
  selection, hyperparameter tuning, or final evaluation as public.

`dp_safe` is a content policy for the repository's intentional event fields;
it is not side-channel hardening. Data-dependent wall-clock timing, hardware
telemetry, memory behavior, exceptions, core dumps, and external profiler logs
are outside the accountant and must be controlled separately.

If validation or test records are private, evaluating repeatedly, selecting a
checkpoint, tuning hyperparameters, or publishing metrics can consume privacy
that this training accountant does not include. Such data needs a separately
specified and accounted release mechanism; simply setting `RUN_TEST=0` after
private validation does not repair the earlier leakage.

The accountant and manifests make the implemented assumptions auditable, but
they are not an independent privacy proof or certification of the surrounding
data pipeline.

## Tests and current limitations

Run the CPU test suite from the repository root:

```bash
python -m pytest -q
```

On migrated Conda installations where system `libstdc++` or auto-loaded pytest
plugins conflict with the pinned environment, use the environment's libraries
and disable third-party plugin discovery explicitly:

```bash
LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -p no:cacheprovider -q
```

Useful no-training checks are:

```bash
bash -n roberta/examples/dpaggzo.sh
bash -n opt/examples/dpaggzo.sh
python scripts/run_paired.py \
  configs/roberta/mnli_dpaggzo_n64_analysis.yaml \
  --dry-run \
  --output-root /tmp/dp-aggzo-dry-run
python scripts/hpc_preflight.py --json
```

The unit tests exercise mechanism math, empty batches, RNG separation, privacy
accounting state, strict pair validation, output isolation, exact diagnostic
decomposition, manifest/result summarization, HPC preflight behavior, logging
boundaries, and classification metrics without downloading a model or dataset. This
revision has not established new end-to-end GPU accuracy, runtime, or memory
numbers, so none are claimed here. Full runs remain sensitive to the pinned
software stack, model/data availability, GPU memory, and backend checkpoint
semantics. The audited strict YAML launcher currently covers RoBERTa only; OPT
pairs remain a manual two-command procedure.
