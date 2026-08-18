import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

import argparse
import math
import time
import src.tasks
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, Trainer, HfArgumentParser, Trainer, TrainingArguments, DataCollatorWithPadding, DataCollatorForTokenClassification
from typing import Union, Optional
import torch
from torch.nn.parameter import Parameter
import numpy as np
from dataclasses import dataclass, is_dataclass, asdict
from tqdm import tqdm
from src.tasks import get_task
import json
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from src.metrics import calculate_metric
from src.utils import *
from src.dp_trainer_aggzo import OurTrainer
from dp_aggzo.signed_slaclip import signed_slaclip_config_from_namespace
import random
from functools import partial

@dataclass
class OurArguments(TrainingArguments):
    # dataset and sampling strategy
    task_name: str = "SST2" # task name should match the string before Dataset in the Dataset class name. We support the following task_name: SST2, RTE, CB, BoolQ, WSC, WIC, MultiRC, Copa, ReCoRD, SQuAD, DROP

    # Number of examples
    num_train: int = 0 # ICL mode: number of demonstrations; training mode: number of training samples
    num_dev: int = None # (only enabled with training) number of development samples
    num_eval: int = None # number of evaluation samples
    num_train_sets: int = None # how many sets of training samples/demos to sample; if None and train_set_seed is None, then we will sample one set for each evaluation sample
    train_set_seed: int = None # designated seed to sample training samples/demos
    result_file: str = None # file name for saving performance; if None, then use the task name, model name, and config

    # Model loading
    model_name: str = "facebook/opt-125m" # HuggingFace model name
    load_float16: bool = False # load model parameters as float16
    load_bfloat16: bool = False # load model parameters as bfloat16
    load_int8: bool = False # load model parameters as int8
    max_length: int = 2048 # max length the model can take
    no_auto_device: bool = False # do not load model by auto device; should turn this on when using FSDP

    # Calibration
    sfc: bool = False # whether to use SFC calibration
    icl_sfc: bool = False # whether to use SFC calibration for ICL samples

    # Training
    trainer: str = "none" 
    ## options
    ## - none: no training -- for zero-shot or in-context learning (ICL)
    ## - regular: regular huggingface trainer -- for fine-tuning
    ## - zo: zeroth-order (MeZO) training
    only_train_option: bool = True # whether to only train the option part of the input
    train_as_classification: bool = False # take the log likelihood of all options and train as classification 

    # MeZO
    zo_eps: float = 1e-3 # eps in MeZO

    # Prefix tuning
    prefix_tuning: bool = False # whether to use prefix tuning
    num_prefix: int = 5 # number of prefixes to use
    no_reparam: bool = True # do not use reparameterization trick
    prefix_init_by_real_act: bool = True # initialize prefix by real activations of random words

    # LoRA
    lora: bool = False # whether to use LoRA
    lora_alpha: int = 16 # alpha in LoRA
    lora_r: int = 8 # r in LoRA

    # Generation
    sampling: bool = False # whether to use sampling
    temperature: float = 1.0 # temperature for generation
    num_beams: int = 1 # number of beams for generation
    top_k: int = None # top-k for generation
    top_p: float = 0.95 # top-p for generation
    max_new_tokens: int = 50 # max number of new tokens to generate
    eos_token: str = "\n" # end of sentence token

    # Saving
    save_model: bool = False # whether to save the model
    no_eval: bool = False # whether to skip evaluation
    tag: str = "" # saving tag

    # Linear probing
    linear_probing: bool = False # whether to do linear probing
    lp_early_stopping: bool = False # whether to do early stopping in linear probing
    head_tuning: bool = False # head tuning: only tune the LM head

    # Untie emb/lm_head weights
    untie_emb: bool = False # untie the embeddings and LM head

    # Display
    verbose: bool = False # verbose output

    # Non-diff objective
    non_diff: bool = False # use non-differentiable objective (only support F1 for SQuAD for now)

    # Auto saving when interrupted
    save_on_interrupt: bool = False # save model when interrupted (useful for long training)
    
    # DPZero / DP-AggZO privacy arguments
    dpzero: bool = False # 'whether to use DPZero in training'}
    # Fixed baseline threshold C and SlaClip initial threshold C_0.
    dpzero_clip_threshold: float = 1.0
    dp_epsilon: float = 6.0
    dp_delta: float = 1e-5
    
    # Poisson sample
    dp_sample_rate: float = 0.008
    # number of directions
    n: int = 64

    expected_batch_size: Optional[float] = None
    # Optional privacy-accounting horizon.  None/0 means the configured
    # training max_steps; a positive override may reserve privacy budget for a
    # longer continuation but must never be shorter than max_steps.
    dp_accounting_horizon_steps: Optional[int] = None
    accountant: str = "rdp"
    adjacency: str = "add_remove"
    random_direction_seed: int = -1
    # Blockwise-persistent ZO direction experiment.  One retains the original
    # per-step direction lifecycle exactly.
    zo_direction_period_length: int = 1
    # Optional DP-AggZO anchor: the first step of each period uses this many
    # public Gaussian directions.  The same noisy vector release is combined
    # with those directions and model-space RMS-normalized to the original
    # coordinate-wise standard-Gaussian MeZO scale for later steps.
    # One disables the anchor and preserves the historical periodic path.
    zo_period_anchor_num_directions: int = 1
    sampler_seed: Optional[int] = None
    dp_noise_seed: Optional[int] = None
    privacy_rng_mode: str = "system"

    # The only comparison switch. DPZero/DP-AggZO is selected by n.
    method: str = "baseline"
    num_slack_bins: Optional[int] = None
    slaclip_eta: float = 0.2
    slaclip_beta: float = 0.5
    slaclip_c_min: float = 1e-6
    slaclip_c_max: float = 1e12
    logging_mode: str = "dp_safe"
    diagnostic_hist_bins: int = 32

    # Shared Vector Signed SlaClip supports any coefficient dimension.  The
    # legacy Signed variant below remains scalar-only.
    vector_signed_slaclip_enabled: bool = False
    vector_signed_slaclip_oracle_debug: bool = False
    vector_signed_slaclip_oracle_loss_repeats: int = 8
    vector_signed_slaclip_oracle_seed: int = 20260818
    signed_slaclip_enabled: bool = False
    signed_slaclip_num_bins: int = 40
    signed_slaclip_cdf_projection: bool = True
    signed_slaclip_controller_enabled: bool = False
    signed_slaclip_update_frequency: int = 1
    signed_slaclip_warmup_steps: int = 0
    signed_slaclip_tail_mode: str = "normalized"
    signed_slaclip_m_plus_lower: Optional[float] = None
    signed_slaclip_m_plus_upper: Optional[float] = None
    signed_slaclip_m_minus_lower: Optional[float] = None
    signed_slaclip_m_minus_upper: Optional[float] = None
    signed_slaclip_alpha_plus_lower: Optional[float] = None
    signed_slaclip_alpha_plus_upper: Optional[float] = None
    signed_slaclip_alpha_minus_lower: Optional[float] = None
    signed_slaclip_alpha_minus_upper: Optional[float] = None
    signed_slaclip_tail_probability_plus_lower: Optional[float] = None
    signed_slaclip_tail_probability_plus_upper: Optional[float] = None
    signed_slaclip_tail_probability_minus_lower: Optional[float] = None
    signed_slaclip_tail_probability_minus_upper: Optional[float] = None
    signed_slaclip_conditional_excess_plus_lower: Optional[float] = None
    signed_slaclip_conditional_excess_plus_upper: Optional[float] = None
    signed_slaclip_conditional_excess_minus_lower: Optional[float] = None
    signed_slaclip_conditional_excess_minus_upper: Optional[float] = None
    signed_slaclip_tail_grid_size: int = 5
    signed_slaclip_candidate_grid: str = "bin_boundaries"
    signed_slaclip_dense_grid_size: int = 161
    signed_slaclip_selection_policy: str = "minimax_regret"
    signed_slaclip_epsilon: float = 0.1
    signed_slaclip_relative_epsilon: bool = True
    signed_slaclip_tail_prior_weights: Optional[str] = None
    signed_slaclip_ema_rate: float = 0.2
    signed_slaclip_min_c: float = 1e-6
    signed_slaclip_max_c: float = 1e12
    signed_slaclip_max_relative_change: Optional[float] = 0.25
    signed_slaclip_expand_if_censored: bool = False
    signed_slaclip_expansion_factor: float = 1.25
    signed_slaclip_expansion_patience: int = 2
    signed_slaclip_oracle_debug: bool = False

    # Analysis-only oracle-MSE experiment.  The comma-separated values denote
    # completed optimizer steps, so step 0 is the initial task model and step
    # 100 is the model after exactly 100 private updates.  At each selected
    # state the trainer freezes theta, the sampled batch, and the public random
    # directions, then compares five clipping thresholds with paired noise.
    oracle_mse_steps: str = ""
    oracle_mse_noise_pairs: int = 8
    oracle_mse_seed: int = 20260724
    oracle_mse_probe_batches: int = 1
    oracle_mse_c_min: float = 1e-8
    oracle_mse_c_max: Optional[float] = None
    oracle_mse_save_final: bool = True
    oracle_mse_primary_reference: str = "expected_batch_size"
    oracle_mse_snapshot_mode: str = "full"

    # NON-PRIVATE oracle controller.  When enabled for scalar DP-ZO, every
    # non-empty optimizer step selects the exact clipping-MSE minimizer from
    # that step's unreleased coefficients before making the real noisy update.
    # This is a research "God's-eye" trajectory and has no DP claim.
    oracle_mse_training_controller: bool = False

    # Lightweight configurable-arm counterfactual study at every nonempty state
    # of a K=1 trajectory.  It may accompany either the NON-PRIVATE oracle
    # controller or an otherwise fixed-C training mechanism.  In both cases
    # the shadow itself is owner-only/NON-PRIVATE because it examines exact
    # per-example coefficients.  Probe selection is rotating by default for
    # backward compatibility; ``fixed_prefix`` gives a directly comparable
    # absolute loss series over optimizer steps.
    oracle_mse_every_step_enabled: bool = False
    oracle_mse_every_step_noise_pairs: int = 1
    oracle_mse_every_step_probe_batches: int = 1
    oracle_mse_every_step_probe_policy: str = "rotating"
    oracle_mse_comparison_multipliers: str = "0.25,0.5,1,1.5,2"
    oracle_mse_absolute_thresholds: str = ""
    oracle_mse_every_step_comparison_multipliers: str = ""
    oracle_mse_every_step_absolute_thresholds: str = ""

    # OWNER-ONLY/NON-PRIVATE feasibility study for joint clipping-threshold and
    # learning-rate selection from a scalar Signed SlaClip sketch.  This is a
    # separate diagnostic from the online signed controller above.  Keeping the
    # feature disabled by default is part of the baseline regression contract.
    # Fractions denote pre-release states floor(fraction * max_steps), with
    # 0 <= fraction < 1.  The implementation may union these with explicit
    # completed-update ``signed_oracle_steps``.
    signed_oracle_enabled: bool = False
    signed_oracle_steps: str = ""
    signed_oracle_checkpoint_fractions: str = "0,0.25,0.5,0.75,0.9"
    signed_oracle_c_multipliers: str = (
        "0.125,0.16666666666666666,0.25,0.3333333333333333,"
        "0.5,0.6666666666666666,1,1.5,2,3,4,6,8"
    )
    # The complete K-bin boundary grid is always retained for cheap moment and
    # reconstruction calculations.  Model-based counterfactual loss branches
    # use this deliberately sparse grid instead; otherwise K=40 would turn one
    # five-state run into roughly a million OPT forward evaluations.
    signed_oracle_loss_c_multipliers: str = (
        "0.0625,0.125,0.16666666666666666,0.25,"
        "0.3333333333333333,0.5,0.6666666666666666,"
        "1,1.5,2,3,4,6,8"
    )
    signed_oracle_eta_multipliers: str = "0,0.0625,0.125,0.25,0.5,1,2,4,8,16"
    signed_oracle_num_noise_repeats: int = 32
    signed_oracle_eval_num_batches: int = 1
    # Confirmatory selected-policy pairs use a disjoint Gaussian stream and a
    # potentially larger fixed public-probe prefix.  This avoids evaluating a
    # grid-selected winner on the same Monte Carlo draws that selected it.
    signed_oracle_confirmatory_num_noise_repeats: int = 400
    signed_oracle_confirmatory_eval_num_batches: int = 4
    signed_oracle_confirmatory_seed: int = 20260729
    signed_oracle_step_mode: str = "plain_directional_step"
    signed_oracle_num_bins: int = 40
    signed_oracle_signed_release_repeats: int = 32
    signed_oracle_finite_difference_radii: str = "1e-5,3e-5,1e-4"
    signed_oracle_use_paired_noise: bool = True
    signed_oracle_use_antithetic_noise: bool = True
    signed_oracle_compute_quadratic_fit: bool = True
    signed_oracle_simulate_noiseless_bins: bool = True
    signed_oracle_simulate_noisy_release: bool = True
    signed_oracle_compute_iid_proxy: bool = True
    signed_oracle_output_dir: Optional[str] = None
    signed_oracle_save_raw_scales: bool = False
    signed_oracle_seed: int = 20260728
    signed_oracle_cdf_projection: bool = True
    # Cheap raw-only window sensitivity.  With the controlled C_obs=10 profile,
    # multiplier four audits C_obs=40 without adding model-loss branches.
    signed_oracle_observation_sensitivity_multipliers: str = "1,4"

    # OWNER-ONLY/NON-PRIVATE causal C--eta pilot.  Raw current-batch moments
    # select the pair installed at the *next* mechanism step.  The fixed mode
    # keeps the live pair unchanged while producing the same raw/noiseless/
    # noisy-Signed policy shadows for a paired control trajectory.
    oracle_ceta_enabled: bool = False
    oracle_ceta_mode: str = "fixed"
    # ``curve_optimum`` preserves the historical future-Poisson controller.
    # ``factorized_local`` is the NON-PRIVATE strict-lag-one online analogue
    # of the preregistered frozen-state local-action audit.
    oracle_ceta_selection_policy: str = "curve_optimum"
    oracle_ceta_factorized_c_factor: float = 1.25
    oracle_ceta_factorized_eta_factor: float = 2.0
    oracle_ceta_factorized_deadband: float = 1e-2
    oracle_ceta_factorized_anchor_tolerance: float = 1e-12
    oracle_ceta_candidate_multipliers: str = (
        "0.25,0.375,0.5,0.625,0.75,0.875,1,"
        "1.25,1.5,2,3,4"
    )
    oracle_ceta_absolute_candidates: str = ""
    oracle_ceta_num_bins: int = 40
    oracle_ceta_c_min: float = 0.25
    oracle_ceta_c_max: float = 40.0
    oracle_ceta_eta_min: float = 0.0
    oracle_ceta_eta_max: float = 1e-4
    oracle_ceta_c_ema_rate: float = 0.5
    oracle_ceta_eta_ema_rate: float = 0.5
    oracle_ceta_c_max_relative_change: float = 0.25
    oracle_ceta_eta_max_relative_change: float = 1.0
    oracle_ceta_weak_signal_tolerance: float = 1e-12
    # Scale-free policy hardening.  The objective itself is commonly only
    # O(1e-13)--O(1e-10), so these values must never be interpreted as an
    # absolute tolerance in J units.
    oracle_ceta_tie_tolerance: float = 1e-12
    oracle_ceta_min_relative_improvement: float = 1e-2
    oracle_ceta_flat_objective_tolerance: float = 1e-2
    oracle_ceta_warmup_steps: int = 0
    oracle_ceta_update_frequency: int = 1
    oracle_ceta_visible_only_live: bool = False
    # Which estimator causally installs the lag-one control.  The signed
    # option uses only the already released projected Signed coordinates;
    # raw statistics may still be logged in explicitly non-private audits.
    oracle_ceta_live_source: str = "raw"
    oracle_ceta_save_raw_scales: bool = False
    # Experimental period boundary: discard the pending lag-one control and
    # reinstall (dpzero_clip_threshold, learning_rate).  This is independent
    # of direction persistence so T=1/reset=false remains a strict regression.
    oracle_ceta_reset_each_period: bool = False


def _oracle_grid_values(name: str, value: str, *, allow_empty: bool) -> tuple:
    if not isinstance(value, str):
        raise TypeError(f"--{name} must be a comma-separated string")
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    if not tokens and not allow_empty:
        raise ValueError(f"--{name} must not be empty")
    try:
        values = tuple(float(token) for token in tokens)
    except ValueError as exc:
        raise ValueError(f"--{name} contains a non-numeric value") from exc
    if any(not math.isfinite(item) or item <= 0.0 for item in values):
        raise ValueError(f"--{name} values must be finite and positive")
    if len(set(values)) != len(values):
        raise ValueError(f"--{name} values must be unique")
    return values


def _signed_oracle_strict_positive_grid(name: str, value: str) -> tuple:
    """Parse a nonempty, strictly increasing positive oracle grid."""

    values = _oracle_grid_values(name, value, allow_empty=False)
    if values != tuple(sorted(values)):
        raise ValueError(f"--{name} values must be strictly increasing")
    return values


def _signed_oracle_nonnegative_grid(name: str, value: str) -> tuple:
    """Parse a nonempty, strictly increasing grid that may include zero."""

    if not isinstance(value, str):
        raise TypeError(f"--{name} must be a comma-separated string")
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    if not tokens:
        raise ValueError(f"--{name} must not be empty")
    try:
        values = tuple(float(token) for token in tokens)
    except ValueError as exc:
        raise ValueError(f"--{name} contains a non-numeric value") from exc
    if any(not math.isfinite(item) or item < 0.0 for item in values):
        raise ValueError(f"--{name} values must be finite and non-negative")
    if len(set(values)) != len(values):
        raise ValueError(f"--{name} values must be unique")
    if values != tuple(sorted(values)):
        raise ValueError(f"--{name} values must be strictly increasing")
    return values


def _signed_oracle_step_values(value: str, max_steps: int) -> tuple:
    """Parse explicit pre-release states without silently rounding values."""

    if not isinstance(value, str):
        raise TypeError("--signed_oracle_steps must be a comma-separated string")
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    try:
        steps = tuple(int(token) for token in tokens)
    except ValueError as exc:
        raise ValueError(
            "--signed_oracle_steps must be a comma-separated list of integers"
        ) from exc
    if len(set(steps)) != len(steps):
        raise ValueError("--signed_oracle_steps values must be unique")
    if steps != tuple(sorted(steps)):
        raise ValueError("--signed_oracle_steps values must be strictly increasing")
    if any(step < 0 or step >= max_steps for step in steps):
        raise ValueError(
            "--signed_oracle_steps values must satisfy 0 <= step < max_steps"
        )
    return steps


def _signed_oracle_fraction_values(value: str) -> tuple:
    """Parse strictly increasing checkpoint fractions in the half-open unit interval."""

    if not isinstance(value, str):
        raise TypeError(
            "--signed_oracle_checkpoint_fractions must be a comma-separated string"
        )
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    try:
        fractions = tuple(float(token) for token in tokens)
    except ValueError as exc:
        raise ValueError(
            "--signed_oracle_checkpoint_fractions contains a non-numeric value"
        ) from exc
    if any(not math.isfinite(item) or item < 0.0 or item >= 1.0 for item in fractions):
        raise ValueError(
            "--signed_oracle_checkpoint_fractions values must satisfy 0 <= value < 1"
        )
    if len(set(fractions)) != len(fractions):
        raise ValueError("--signed_oracle_checkpoint_fractions values must be unique")
    if fractions != tuple(sorted(fractions)):
        raise ValueError(
            "--signed_oracle_checkpoint_fractions values must be strictly increasing"
        )
    return fractions


def resolve_dp_accounting_horizon_steps(
    max_steps: int, configured_horizon: Optional[int]
) -> int:
    """Resolve the accountant horizon without changing the training horizon.

    ``None`` and zero retain the existing behavior and use ``max_steps``.
    Positive values permit accounting for a planned continuation, but a
    horizon shorter than the configured training run is invalid.
    """

    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise TypeError("--max_steps must be an integer")
    if configured_horizon is None:
        return max_steps
    if isinstance(configured_horizon, bool) or not isinstance(
        configured_horizon, int
    ):
        raise TypeError("--dp_accounting_horizon_steps must be an integer or None")
    if configured_horizon < 0:
        raise ValueError("--dp_accounting_horizon_steps must be non-negative")
    if configured_horizon == 0:
        return max_steps
    if configured_horizon < max_steps:
        raise ValueError(
            "--dp_accounting_horizon_steps must be >= --max_steps when positive"
        )
    return configured_horizon


def validate_dp_aggzo_args(args: OurArguments) -> None:
    """Fail fast on configurations that invalidate a paired DP experiment."""

    if args.method not in {"baseline", "slaclip"}:
        raise ValueError("--method must be exactly one of: baseline, slaclip")
    if args.n <= 0:
        raise ValueError("--n/num_directions must be a positive integer")
    resolve_dp_accounting_horizon_steps(
        args.max_steps, args.dp_accounting_horizon_steps
    )
    if not 0 < args.dp_sample_rate <= 1:
        raise ValueError("--dp_sample_rate must be in (0, 1]")
    if not 0 < args.dp_delta < 1:
        raise ValueError("--dp_delta must be in (0, 1)")
    if args.dpzero_clip_threshold <= 0:
        raise ValueError("--dpzero_clip_threshold must be > 0")
    if args.expected_batch_size is not None and args.expected_batch_size <= 0:
        raise ValueError("--expected_batch_size must be > 0")
    if args.accountant != "rdp":
        raise ValueError("Only --accountant rdp is currently supported")
    if args.adjacency != "add_remove":
        raise ValueError("Only --adjacency add_remove is currently supported")

    if args.sampler_seed == -1:
        args.sampler_seed = None
    if args.sampler_seed is not None and args.sampler_seed < 0:
        raise ValueError("--sampler_seed must be -1 or a non-negative integer")
    if args.random_direction_seed < -1:
        raise ValueError("--random_direction_seed must be -1 or a non-negative integer")
    if (
        isinstance(args.zo_direction_period_length, bool)
        or not isinstance(args.zo_direction_period_length, int)
        or args.zo_direction_period_length <= 0
    ):
        raise ValueError("--zo_direction_period_length must be a positive integer")
    if args.zo_direction_period_length > 1 and args.random_direction_seed < 0:
        raise ValueError(
            "persistent directions require a non-negative --random_direction_seed"
        )
    if (
        isinstance(args.zo_period_anchor_num_directions, bool)
        or not isinstance(args.zo_period_anchor_num_directions, int)
        or args.zo_period_anchor_num_directions <= 0
    ):
        raise ValueError("--zo_period_anchor_num_directions must be positive")
    if args.zo_period_anchor_num_directions > 1:
        if args.zo_direction_period_length <= 1 or args.n != 1:
            raise ValueError(
                "a DP-AggZO period anchor requires period length > 1 and --n 1 "
                "for every subsequent scalar Signed/DP-MeZO step"
            )
        if not args.dpzero or args.dp_epsilon <= 0:
            raise ValueError("a DP-AggZO period anchor requires private DP-ZO")
    if args.dp_noise_seed == -1:
        args.dp_noise_seed = None
    if args.dp_noise_seed is not None and args.dp_noise_seed < 0:
        raise ValueError("--dp_noise_seed must be -1 or a non-negative integer")
    if args.privacy_rng_mode not in {"system", "reproducible_non_private"}:
        raise ValueError("--privacy_rng_mode must be system or reproducible_non_private")
    if args.privacy_rng_mode == "system" and args.dp_noise_seed is not None:
        raise ValueError("--dp_noise_seed is forbidden with --privacy_rng_mode system")
    if args.privacy_rng_mode == "system" and args.sampler_seed is not None:
        raise ValueError("--sampler_seed is forbidden with --privacy_rng_mode system")
    if args.privacy_rng_mode == "reproducible_non_private" and (
        args.dp_noise_seed is None or args.sampler_seed is None
    ):
        raise ValueError(
            "reproducible_non_private mode requires --dp_noise_seed and --sampler_seed"
        )

    if args.logging_mode not in {"dp_safe", "diagnostic_non_private"}:
        raise ValueError("--logging_mode must be dp_safe or diagnostic_non_private")
    if args.diagnostic_hist_bins <= 0:
        raise ValueError("--diagnostic_hist_bins must be positive")
    if args.num_slack_bins is not None and args.num_slack_bins <= 0:
        raise ValueError("--num_slack_bins must be positive")
    if args.method == "slaclip":
        if not args.dpzero or args.dp_epsilon <= 0:
            raise ValueError("SlaClip requires a private DPZero/DP-AggZO run")
        if args.slaclip_eta <= 0:
            raise ValueError("--slaclip_eta must be > 0")
        if args.slaclip_beta != 0.5:
            raise ValueError("--slaclip_beta must be exactly 0.5")
        if not 0 < args.slaclip_c_min <= args.dpzero_clip_threshold <= args.slaclip_c_max:
            raise ValueError(
                "SlaClip bounds must satisfy 0 < c_min <= initial threshold <= c_max"
            )

    if args.vector_signed_slaclip_enabled:
        if args.method != "slaclip":
            raise ValueError("vector signed SlaClip requires --method slaclip")
        if args.signed_slaclip_enabled:
            raise ValueError(
                "vector signed SlaClip and legacy signed SlaClip are mutually exclusive"
            )
        if not args.dpzero or args.dp_epsilon <= 0:
            raise ValueError("vector signed SlaClip requires private DP-ZO")
        if args.zo_direction_period_length != 1:
            raise ValueError(
                "vector signed SlaClip requires --zo_direction_period_length 1"
            )
        if args.zo_period_anchor_num_directions != 1:
            raise ValueError(
                "vector signed SlaClip requires --zo_period_anchor_num_directions 1"
            )
    if args.vector_signed_slaclip_oracle_debug:
        if not args.vector_signed_slaclip_enabled:
            raise ValueError(
                "vector signed oracle debug requires "
                "--vector_signed_slaclip_enabled"
            )
        if args.logging_mode != "diagnostic_non_private":
            raise ValueError(
                "vector signed oracle debug requires "
                "--logging_mode diagnostic_non_private"
            )
        if args.privacy_rng_mode != "reproducible_non_private":
            raise ValueError(
                "vector signed oracle debug requires "
                "--privacy_rng_mode reproducible_non_private"
            )
        if args.max_steps <= 0 or args.max_steps > 3:
            raise ValueError(
                "vector signed oracle debug requires 1 <= --max_steps <= 3"
            )
        if args.world_size != 1:
            raise ValueError("vector signed oracle debug requires world_size == 1")
        repeats = args.vector_signed_slaclip_oracle_loss_repeats
        if isinstance(repeats, bool) or not isinstance(repeats, int):
            raise TypeError(
                "--vector_signed_slaclip_oracle_loss_repeats must be an integer"
            )
        if repeats <= 0 or repeats % 2 != 0:
            raise ValueError(
                "--vector_signed_slaclip_oracle_loss_repeats must be positive and even"
            )
        oracle_seed = args.vector_signed_slaclip_oracle_seed
        if (
            isinstance(oracle_seed, bool)
            or not isinstance(oracle_seed, int)
            or oracle_seed < 0
            or oracle_seed > 2**63 - 1
        ):
            raise ValueError(
                "--vector_signed_slaclip_oracle_seed must lie in [0, 2**63 - 1]"
            )

    signed_config = signed_slaclip_config_from_namespace(args)
    if signed_config.enabled:
        if args.method != "slaclip":
            raise ValueError("signed SlaClip requires --method slaclip")
        if args.n != 1:
            raise ValueError("signed SlaClip currently requires --n 1")
        if args.num_slack_bins is not None and args.num_slack_bins != signed_config.num_bins:
            raise ValueError(
                "--num_slack_bins and --signed_slaclip_num_bins must agree"
            )
        if not (
            args.slaclip_c_min
            <= signed_config.min_c
            <= args.dpzero_clip_threshold
            <= signed_config.max_c
            <= args.slaclip_c_max
        ):
            raise ValueError(
                "signed threshold bounds must lie within SlaClip bounds and contain C_0"
            )
    if (
        args.method == "slaclip"
        and args.signed_slaclip_controller_enabled
        and not args.signed_slaclip_enabled
    ):
        raise ValueError("signed controller requires --signed_slaclip_enabled")
    if (
        args.method == "slaclip"
        and args.signed_slaclip_oracle_debug
        and not args.signed_slaclip_enabled
    ):
        raise ValueError("signed oracle debug requires --signed_slaclip_enabled")
    if signed_config.oracle_debug:
        if args.logging_mode != "diagnostic_non_private":
            raise ValueError(
                "signed oracle debug requires --logging_mode diagnostic_non_private"
            )
        if args.privacy_rng_mode != "reproducible_non_private":
            raise ValueError(
                "signed oracle debug requires reproducible_non_private RNG mode"
            )

    if args.dpzero and args.dp_epsilon <= 0 and args.method != "baseline":
        raise ValueError("Non-private runs only support --method baseline")
    if args.trainer == "zo" and args.dp_epsilon > 0 and not args.dpzero:
        raise ValueError("Private zero-order training requires --dpzero")
    if args.dpzero and args.trainer != "zo":
        raise ValueError("--dpzero requires --trainer zo")
    if args.dpzero and args.gradient_accumulation_steps != 1:
        raise ValueError("The custom DP-AggZO loop requires gradient_accumulation_steps=1")
    if args.dpzero and args.world_size != 1:
        raise ValueError("The audited DP-AggZO path currently supports one process only")
    if args.dpzero and args.n_gpu > 1:
        raise ValueError("The audited DP-AggZO path currently supports at most one GPU")
    if args.dpzero and args.dp_epsilon > 0 and args.linear_probing:
        raise ValueError(
            "Private DP-AggZO runs forbid --linear_probing because it fits on "
            "private training data before the DP runtime is initialized"
        )
    scheduler_name = getattr(args.lr_scheduler_type, "value", str(args.lr_scheduler_type))
    if args.trainer == "zo" and scheduler_name != "constant":
        raise ValueError("The custom DP-AggZO loop currently requires a constant LR schedule")

    oracle_steps = []
    if args.oracle_mse_steps.strip():
        try:
            oracle_steps = [
                int(value.strip())
                for value in args.oracle_mse_steps.split(",")
                if value.strip()
            ]
        except ValueError as exc:
            raise ValueError(
                "--oracle_mse_steps must be a comma-separated list of integers"
            ) from exc
        if not oracle_steps or len(set(oracle_steps)) != len(oracle_steps):
            raise ValueError("--oracle_mse_steps must contain unique integers")
        if any(step < 0 or step >= args.max_steps for step in oracle_steps):
            raise ValueError(
                "--oracle_mse_steps values must satisfy 0 <= step < max_steps; "
                "the final state is archived separately"
            )
        if oracle_steps != sorted(oracle_steps):
            raise ValueError("--oracle_mse_steps must be strictly increasing")
        if not args.dpzero or args.dp_epsilon <= 0 or args.trainer != "zo":
            raise ValueError("oracle-MSE analysis requires private DP-AggZO training")
        if args.logging_mode != "diagnostic_non_private":
            raise ValueError(
                "oracle-MSE analysis exposes exact coefficients and requires "
                "--logging_mode diagnostic_non_private"
            )
        if args.privacy_rng_mode != "reproducible_non_private":
            raise ValueError(
                "oracle-MSE analysis requires reproducible_non_private RNG mode"
            )
        if args.random_direction_seed < 0:
            raise ValueError(
                "oracle-MSE analysis requires a persisted random-direction seed"
            )
    if args.oracle_mse_noise_pairs <= 0:
        raise ValueError("--oracle_mse_noise_pairs must be positive")
    if args.oracle_mse_probe_batches <= 0:
        raise ValueError("--oracle_mse_probe_batches must be positive")
    if args.oracle_mse_seed < 0:
        raise ValueError("--oracle_mse_seed must be non-negative")
    if args.oracle_mse_c_min < 0:
        raise ValueError("--oracle_mse_c_min must be non-negative")
    if (
        args.oracle_mse_c_max is not None
        and args.oracle_mse_c_max < args.oracle_mse_c_min
    ):
        raise ValueError("--oracle_mse_c_max must be >= --oracle_mse_c_min")
    if args.oracle_mse_primary_reference not in {
        "expected_batch_size",
        "realized_batch_size",
    }:
        raise ValueError(
            "--oracle_mse_primary_reference must be expected_batch_size or "
            "realized_batch_size"
        )
    if args.oracle_mse_snapshot_mode not in {"full", "analysis_only"}:
        raise ValueError(
            "--oracle_mse_snapshot_mode must be full or analysis_only"
        )
    if args.oracle_mse_training_controller:
        if (
            not args.dpzero
            or args.dp_epsilon <= 0
            or args.trainer != "zo"
            or args.method != "baseline"
            or args.n != 1
        ):
            raise ValueError(
                "oracle-MSE training controller requires private-mechanism "
                "scalar DP-ZO (--dpzero, --trainer zo, --method baseline, --n 1)"
            )
        if args.logging_mode != "diagnostic_non_private":
            raise ValueError(
                "oracle-MSE training controller exposes and uses exact private "
                "coefficients and requires --logging_mode diagnostic_non_private"
            )
        if args.privacy_rng_mode != "reproducible_non_private":
            raise ValueError(
                "oracle-MSE training controller requires reproducible_non_private "
                "RNG mode"
            )
        if args.random_direction_seed < 0:
            raise ValueError(
                "oracle-MSE training controller requires a persisted "
                "random-direction seed"
            )
        if args.oracle_mse_primary_reference != "realized_batch_size":
            raise ValueError(
                "oracle-MSE training controller requires "
                "--oracle_mse_primary_reference realized_batch_size so shadow "
                "loss comparisons target the same non-DP MeZO update"
            )
        effective_c_min = max(args.oracle_mse_c_min, args.slaclip_c_min)
        if effective_c_min <= 0:
            raise ValueError(
                "oracle-MSE training controller requires a strictly positive "
                "effective C minimum"
            )
        if (
            args.oracle_mse_c_max is not None
            and args.oracle_mse_c_max < effective_c_min
        ):
            raise ValueError(
                "--oracle_mse_c_max is below the mechanism-compatible oracle C minimum"
            )
    if args.oracle_mse_every_step_noise_pairs <= 0:
        raise ValueError("--oracle_mse_every_step_noise_pairs must be positive")
    if args.oracle_mse_every_step_probe_batches <= 0:
        raise ValueError("--oracle_mse_every_step_probe_batches must be positive")
    if args.oracle_mse_every_step_probe_batches > args.oracle_mse_probe_batches:
        raise ValueError(
            "--oracle_mse_every_step_probe_batches cannot exceed the cached "
            "--oracle_mse_probe_batches pool"
        )
    if args.oracle_mse_every_step_probe_policy not in {"rotating", "fixed_prefix"}:
        raise ValueError(
            "--oracle_mse_every_step_probe_policy must be rotating or fixed_prefix"
        )
    comparison_multipliers = _oracle_grid_values(
        "oracle_mse_comparison_multipliers",
        args.oracle_mse_comparison_multipliers,
        allow_empty=False,
    )
    if sum(
        math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for value in comparison_multipliers
    ) != 1:
        raise ValueError(
            "--oracle_mse_comparison_multipliers must contain exactly one 1.0"
        )
    _oracle_grid_values(
        "oracle_mse_absolute_thresholds",
        args.oracle_mse_absolute_thresholds,
        allow_empty=True,
    )
    every_step_multipliers = (
        args.oracle_mse_every_step_comparison_multipliers
        or args.oracle_mse_comparison_multipliers
    )
    parsed_every_step = _oracle_grid_values(
        "oracle_mse_every_step_comparison_multipliers",
        every_step_multipliers,
        allow_empty=False,
    )
    if sum(
        math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for value in parsed_every_step
    ) != 1:
        raise ValueError(
            "--oracle_mse_every_step_comparison_multipliers must contain "
            "exactly one 1.0"
        )
    _oracle_grid_values(
        "oracle_mse_every_step_absolute_thresholds",
        args.oracle_mse_every_step_absolute_thresholds,
        allow_empty=True,
    )
    if args.oracle_mse_every_step_enabled:
        # These constraints are intentionally explicit here: the shadow may be
        # decoupled from the oracle training controller, but it still consumes
        # exact current-batch coefficients and is never a private output.
        if (
            not args.dpzero
            or args.dp_epsilon <= 0
            or args.trainer != "zo"
            or args.method != "baseline"
            or args.n != 1
            or args.oracle_mse_primary_reference != "realized_batch_size"
            or args.logging_mode != "diagnostic_non_private"
            or args.privacy_rng_mode != "reproducible_non_private"
            or args.random_direction_seed < 0
        ):
            raise ValueError(
                "every-step oracle-MSE shadow requires private-mechanism "
                "baseline K=1 ZO, the realized-batch reference, a persisted "
                "direction seed, diagnostic_non_private logging, and "
                "reproducible_non_private RNG"
            )
        effective_c_min = max(args.oracle_mse_c_min, args.slaclip_c_min)
        if effective_c_min <= 0:
            raise ValueError(
                "every-step oracle-MSE shadow requires a strictly positive "
                "effective C minimum"
            )
        if (
            args.oracle_mse_c_max is not None
            and args.oracle_mse_c_max < effective_c_min
        ):
            raise ValueError(
                "--oracle_mse_c_max is below the mechanism-compatible oracle C minimum"
            )

    # Parse the entire Signed-SlaClip feasibility-study contract even while it
    # is disabled.  This keeps malformed experiment manifests from becoming
    # latent failures while the all-default baseline remains behaviorally
    # unchanged because no trainer hook is enabled here.
    signed_oracle_c_multipliers = _signed_oracle_strict_positive_grid(
        "signed_oracle_c_multipliers", args.signed_oracle_c_multipliers
    )
    signed_oracle_loss_c_multipliers = _signed_oracle_strict_positive_grid(
        "signed_oracle_loss_c_multipliers",
        args.signed_oracle_loss_c_multipliers,
    )
    signed_oracle_eta_multipliers = _signed_oracle_nonnegative_grid(
        "signed_oracle_eta_multipliers", args.signed_oracle_eta_multipliers
    )
    signed_oracle_fd_radii = _signed_oracle_strict_positive_grid(
        "signed_oracle_finite_difference_radii",
        args.signed_oracle_finite_difference_radii,
    )
    signed_oracle_observation_sensitivity = _signed_oracle_strict_positive_grid(
        "signed_oracle_observation_sensitivity_multipliers",
        args.signed_oracle_observation_sensitivity_multipliers,
    )
    if sum(
        math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for value in signed_oracle_c_multipliers
    ) != 1:
        raise ValueError(
            "--signed_oracle_c_multipliers must contain exactly one 1.0 anchor"
        )
    if sum(
        math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for value in signed_oracle_loss_c_multipliers
    ) != 1:
        raise ValueError(
            "--signed_oracle_loss_c_multipliers must contain exactly one 1.0 anchor"
        )
    if sum(
        math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for value in signed_oracle_eta_multipliers
    ) != 1:
        raise ValueError(
            "--signed_oracle_eta_multipliers must contain exactly one 1.0 anchor"
        )
    if args.max_steps > 0:
        signed_oracle_steps = _signed_oracle_step_values(
            args.signed_oracle_steps, args.max_steps
        )
    elif args.signed_oracle_steps.strip():
        raise ValueError(
            "--signed_oracle_steps requires a positive --max_steps"
        )
    else:
        signed_oracle_steps = ()
    signed_oracle_fractions = _signed_oracle_fraction_values(
        args.signed_oracle_checkpoint_fractions
    )

    if args.signed_oracle_num_noise_repeats <= 0:
        raise ValueError("--signed_oracle_num_noise_repeats must be positive")
    if args.signed_oracle_eval_num_batches <= 0:
        raise ValueError("--signed_oracle_eval_num_batches must be positive")
    if args.signed_oracle_confirmatory_num_noise_repeats <= 0:
        raise ValueError(
            "--signed_oracle_confirmatory_num_noise_repeats must be positive"
        )
    if args.signed_oracle_confirmatory_eval_num_batches <= 0:
        raise ValueError(
            "--signed_oracle_confirmatory_eval_num_batches must be positive"
        )
    if args.signed_oracle_num_bins <= 0:
        raise ValueError("--signed_oracle_num_bins must be positive")
    if args.signed_oracle_signed_release_repeats <= 0:
        raise ValueError("--signed_oracle_signed_release_repeats must be positive")
    if args.signed_oracle_seed < 0:
        raise ValueError("--signed_oracle_seed must be non-negative")
    if args.signed_oracle_confirmatory_seed < 0:
        raise ValueError("--signed_oracle_confirmatory_seed must be non-negative")
    if sum(
        math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for value in signed_oracle_observation_sensitivity
    ) != 1:
        raise ValueError(
            "--signed_oracle_observation_sensitivity_multipliers must contain "
            "exactly one 1.0 anchor"
        )
    if args.signed_oracle_step_mode not in {
        "plain_directional_step",
        "native_optimizer_step",
        "both",
    }:
        raise ValueError(
            "--signed_oracle_step_mode must be plain_directional_step, "
            "native_optimizer_step, or both"
        )
    if (
        args.signed_oracle_use_antithetic_noise
        and not args.signed_oracle_use_paired_noise
    ):
        raise ValueError(
            "--signed_oracle_use_antithetic_noise requires "
            "--signed_oracle_use_paired_noise"
        )
    if args.signed_oracle_use_antithetic_noise:
        if args.signed_oracle_num_noise_repeats % 2:
            raise ValueError(
                "--signed_oracle_num_noise_repeats must be even with antithetic noise"
            )
        if args.signed_oracle_signed_release_repeats % 2:
            raise ValueError(
                "--signed_oracle_signed_release_repeats must be even with "
                "antithetic noise"
            )
        if args.signed_oracle_confirmatory_num_noise_repeats % 2:
            raise ValueError(
                "--signed_oracle_confirmatory_num_noise_repeats must be even "
                "with antithetic noise"
            )
    if args.signed_oracle_output_dir is not None:
        if not args.signed_oracle_output_dir.strip():
            raise ValueError("--signed_oracle_output_dir must not be blank")
        if "\x00" in args.signed_oracle_output_dir:
            raise ValueError("--signed_oracle_output_dir must not contain NUL")

    oracle_ceta_multipliers = _signed_oracle_strict_positive_grid(
        "oracle_ceta_candidate_multipliers",
        args.oracle_ceta_candidate_multipliers,
    )
    _oracle_grid_values(
        "oracle_ceta_absolute_candidates",
        args.oracle_ceta_absolute_candidates,
        allow_empty=True,
    )
    if sum(
        math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
        for value in oracle_ceta_multipliers
    ) != 1:
        raise ValueError(
            "--oracle_ceta_candidate_multipliers must contain exactly one 1.0 anchor"
        )
    if args.oracle_ceta_mode not in {
        "fixed",
        "joint",
        "c_only",
        "eta_only",
    }:
        raise ValueError(
            "--oracle_ceta_mode must be fixed, joint, c_only, or eta_only"
        )
    if args.oracle_ceta_selection_policy not in {
        "curve_optimum",
        "factorized_local",
    }:
        raise ValueError(
            "--oracle_ceta_selection_policy must be curve_optimum or "
            "factorized_local"
        )
    if args.oracle_ceta_live_source not in {"raw", "signed_release_projected"}:
        raise ValueError(
            "--oracle_ceta_live_source must be raw or signed_release_projected"
        )
    if (
        args.oracle_ceta_live_source == "signed_release_projected"
        and args.oracle_ceta_selection_policy != "factorized_local"
    ):
        raise ValueError(
            "release-only Signed live control requires factorized_local selection"
        )
    for name in (
        "oracle_ceta_factorized_c_factor",
        "oracle_ceta_factorized_eta_factor",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value <= 1.0:
            raise ValueError(f"--{name} must be finite and greater than one")
    for name in (
        "oracle_ceta_factorized_deadband",
        "oracle_ceta_factorized_anchor_tolerance",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"--{name} must be finite and non-negative")
    if args.oracle_ceta_factorized_deadband > 1.0:
        raise ValueError(
            "--oracle_ceta_factorized_deadband must not exceed one"
        )
    if args.oracle_ceta_num_bins <= 0:
        raise ValueError("--oracle_ceta_num_bins must be positive")
    if not 0.0 < args.oracle_ceta_c_min <= args.dpzero_clip_threshold:
        raise ValueError(
            "--oracle_ceta_c_min must be positive and no greater than C0"
        )
    if args.oracle_ceta_c_max < args.dpzero_clip_threshold:
        raise ValueError("--oracle_ceta_c_max must contain C0")
    if not 0.0 <= args.oracle_ceta_eta_min <= args.learning_rate:
        raise ValueError(
            "--oracle_ceta_eta_min must be non-negative and no greater than eta0"
        )
    if args.oracle_ceta_eta_max < args.learning_rate:
        raise ValueError("--oracle_ceta_eta_max must contain eta0")
    for name in ("oracle_ceta_c_ema_rate", "oracle_ceta_eta_ema_rate"):
        value = float(getattr(args, name))
        if not 0.0 < value <= 1.0:
            raise ValueError(f"--{name} must lie in (0, 1]")
    for name in (
        "oracle_ceta_c_max_relative_change",
        "oracle_ceta_eta_max_relative_change",
        "oracle_ceta_weak_signal_tolerance",
        "oracle_ceta_tie_tolerance",
        "oracle_ceta_min_relative_improvement",
        "oracle_ceta_flat_objective_tolerance",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"--{name} must be finite and non-negative")
    for name in (
        "oracle_ceta_tie_tolerance",
        "oracle_ceta_min_relative_improvement",
        "oracle_ceta_flat_objective_tolerance",
    ):
        if float(getattr(args, name)) > 1.0:
            raise ValueError(f"--{name} must not exceed one")
    if args.oracle_ceta_warmup_steps < 0:
        raise ValueError("--oracle_ceta_warmup_steps must be non-negative")
    if args.oracle_ceta_update_frequency <= 0:
        raise ValueError("--oracle_ceta_update_frequency must be positive")
    if args.oracle_ceta_reset_each_period and not args.oracle_ceta_enabled:
        raise ValueError(
            "--oracle_ceta_reset_each_period requires --oracle_ceta_enabled"
        )
    release_only_ceta = bool(
        args.oracle_ceta_enabled
        and args.oracle_ceta_live_source == "signed_release_projected"
        and args.oracle_ceta_visible_only_live
        and not args.oracle_ceta_save_raw_scales
        and args.oracle_ceta_selection_policy == "factorized_local"
        and args.logging_mode == "dp_safe"
        and args.privacy_rng_mode == "system"
        and not args.signed_slaclip_oracle_debug
        and not args.signed_oracle_enabled
        and not args.oracle_mse_training_controller
        and not args.oracle_mse_every_step_enabled
    )
    if args.oracle_ceta_enabled:
        if (
            not args.dpzero
            or args.dp_epsilon <= 0
            or args.trainer != "zo"
            or args.n != 1
            or args.max_steps <= 0
        ):
            raise ValueError(
                "oracle C-eta pilot requires private-mechanism scalar DP-ZO "
                "with positive max_steps"
            )
        if not release_only_ceta and (
            args.logging_mode != "diagnostic_non_private"
            or args.privacy_rng_mode != "reproducible_non_private"
            or args.random_direction_seed < 0
        ):
            raise ValueError(
                "raw/shadow oracle C-eta pilots require owner-only diagnostics "
                "and persisted reproducible research RNG streams; a private "
                "run must use the projected Signed release, visible-only live "
                "control, no raw scales/debug shadows, system RNG, and dp_safe logging"
            )
        if (
            args.method != "slaclip"
            or not args.signed_slaclip_enabled
            or args.signed_slaclip_controller_enabled
        ):
            raise ValueError(
                "oracle C-eta pilot requires a real Signed-SlaClip joint release "
                "with its legacy MSE controller disabled"
            )
        if args.signed_slaclip_num_bins != args.oracle_ceta_num_bins:
            raise ValueError(
                "Signed release and oracle C-eta shadow must use the same K"
            )
        if args.oracle_mse_training_controller:
            raise ValueError(
                "legacy MSE and oracle C-eta live controllers are mutually exclusive"
            )

    if args.signed_oracle_enabled:
        if (
            not args.dpzero
            or args.dp_epsilon <= 0
            or args.trainer != "zo"
            or args.n != 1
        ):
            raise ValueError(
                "signed oracle feasibility analysis requires private-mechanism "
                "scalar DP-ZO (--dpzero, --trainer zo, --n 1)"
            )
        if args.max_steps <= 0:
            raise ValueError(
                "signed oracle feasibility analysis requires positive --max_steps"
            )
        if not signed_oracle_steps and not signed_oracle_fractions:
            raise ValueError(
                "signed oracle feasibility analysis requires at least one explicit "
                "step or checkpoint fraction"
            )
        if args.logging_mode != "diagnostic_non_private":
            raise ValueError(
                "signed oracle feasibility analysis exposes exact coefficients and "
                "requires --logging_mode diagnostic_non_private"
            )
        if args.privacy_rng_mode != "reproducible_non_private":
            raise ValueError(
                "signed oracle feasibility analysis requires "
                "--privacy_rng_mode reproducible_non_private"
            )
        if args.random_direction_seed < 0:
            raise ValueError(
                "signed oracle feasibility analysis requires a persisted "
                "random-direction seed"
            )
        if args.oracle_ceta_enabled:
            if (
                args.method != "slaclip"
                or not args.signed_slaclip_enabled
                or args.signed_slaclip_controller_enabled
            ):
                raise ValueError(
                    "C-eta snapshots require the same controller-disabled joint "
                    "Signed release as the live pilot"
                )
        else:
            if args.method != "baseline":
                raise ValueError(
                    "standalone signed oracle feasibility analysis must run the "
                    "reproduced baseline mechanism"
                )
            if (
                args.signed_slaclip_enabled
                or args.signed_slaclip_controller_enabled
            ):
                raise ValueError(
                    "standalone signed oracle feasibility analysis simulates "
                    "Signed SlaClip offline"
                )
        if args.oracle_mse_training_controller:
            raise ValueError(
                "signed oracle feasibility analysis requires a fixed baseline C; "
                "disable the raw-scale oracle training controller"
            )
        if args.signed_oracle_compute_quadratic_fit and not signed_oracle_fd_radii:
            raise ValueError(
                "quadratic fitting requires --signed_oracle_finite_difference_radii"
            )
        if args.signed_oracle_save_raw_scales:
            logger.warning(
                "Signed oracle raw-scale saving is enabled. Outputs are OWNER-ONLY "
                "NON-PRIVATE diagnostics and cannot support a privacy claim."
            )
        if args.weight_decay:
            logger.warning(
                "Signed oracle weight_decay is nonzero. Native-step results must be "
                "marked as learning-rate-dependent weight-decay branches; the plain "
                "directional mode remains the primary theory diagnostic."
            )


def parse_args():
    parser = argparse.ArgumentParser()
    parser = HfArgumentParser(OurArguments)
    args = parser.parse_args_into_dataclasses()[0]
    validate_dp_aggzo_args(args)
    print(args)
    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Framework:

    def __init__(self, args, task):
        self.args = args
        self.task = task
        self.model, self.tokenizer = self.load_model()


    def load_model(self):
        """
        Load HuggingFace models
        """
        with count_time("Loading model with FP%d" % (16 if self.args.load_float16 else 32)):
            free_in_GB = int(torch.cuda.mem_get_info()[0]/1024**3)
            config = AutoConfig.from_pretrained(self.args.model_name)
            if self.args.untie_emb:
                # Untie embeddings/LM head
                logger.warn("Untie embeddings and LM head")
                config.tie_word_embeddings = False
            if self.args.head_tuning:
                # Head tuning
                from src.ht_opt import OPTForCausalLM
                model = OPTForCausalLM.from_pretrained(
                    self.args.model_name,
                    config=config,
                )
            elif self.args.no_auto_device:
                # No auto device (use for FSDP)
                model = AutoModelForCausalLM.from_pretrained(
                    self.args.model_name,
                    config=config,
                )
            else:
                # Auto device loading
                torch_dtype = torch.float32
                if self.args.load_float16:
                    torch_dtype = torch.float16
                elif self.args.load_bfloat16:
                    torch_dtype = torch.bfloat16
                model = AutoModelForCausalLM.from_pretrained(
                    self.args.model_name,
                    config=config,
                    device_map='auto',
                    torch_dtype=torch_dtype,
                    max_memory={i: f'{free_in_GB-5}GB' for i in range(torch.cuda.device_count())},
                    load_in_8bit=self.args.load_int8,
                )

            model.eval()

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.args.model_name, use_fast=False)

        # HF tokenizer bug fix
        if "opt" in self.args.model_name:
            tokenizer.bos_token_id = 0
        
        if "llama" in self.args.model_name:
            # LLaMA padding token
            tokenizer.pad_token_id = 0 # technically <unk>

        # Prefix tuning/LoRA
        if self.args.prefix_tuning:
            from src.prefix import PrefixTuning
            PrefixTuning(model, num_prefix=self.args.num_prefix, reparam=not self.args.no_reparam, float16=self.args.load_float16, init_by_real_act=self.args.prefix_init_by_real_act)
        if self.args.lora:
            from src.lora import LoRA
            LoRA(model, r=self.args.lora_r, alpha=self.args.lora_alpha, float16=self.args.load_float16)

        if self.args.head_tuning:
            if model.config.model_type == "opt":
                head_name = "lm_head" if self.args.untie_emb else "embed_tokens"
            else:
                raise NotImplementedError
            for n, p in model.named_parameters():
                if head_name not in n:
                    p.requires_grad = False
                else:
                    logger.info(f"Only tuning {n}")

        return model, tokenizer


    def forward(self, input_ids, option_len=None, generation=False):
        """
        Given input_ids and the length of the option, return the log-likelihood of each token in the option.
        For generation tasks, return the generated text.
        This function is only for inference
        """
        input_ids = torch.tensor([input_ids]).to(self.model.device)
        

        if generation:
            args = self.args
            # Autoregressive generation
            outputs = self.model.generate(
                input_ids, do_sample=args.sampling, temperature=args.temperature, 
                num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k, max_new_tokens=min(args.max_new_tokens, args.max_length - input_ids.size(1)), 
                num_return_sequences=1, eos_token_id=[self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1], self.tokenizer.eos_token_id],
            )
            # For generation, directly return the text output
            output_text = self.tokenizer.decode(outputs[0][input_ids.size(1):], skip_special_tokens=True).strip()
            return output_text
        else:
            with torch.inference_mode():
                self.model.eval()
                logits = self.model(input_ids=input_ids).logits
            labels = input_ids[0, 1:]
            logits = logits[0, :-1] 
            log_probs = F.log_softmax(logits, dim=-1)

            selected_log_probs = log_probs[torch.arange(len(labels)).to(labels.device), labels]
            selected_log_probs = selected_log_probs.cpu().detach()
            # Only return the option (candidate) part
            return selected_log_probs[-option_len:]


    def one_step_pred(self, train_samples, eval_sample, verbose=False):
        """
        Return the prediction on the eval sample. In ICL, use train_samples as demonstrations
        """

        verbose = verbose or self.args.verbose
        if verbose:
            logger.info("========= Example =========")
            logger.info(f"Candidate: {eval_sample.candidates}")
            logger.info(f"Correct candidate: {eval_sample.correct_candidate}")

        # Encode (add prompt and tokenize) the sample; if multiple-choice/classification, encode all candidates (options)
        encoded_candidates, option_lens = encode_prompt(
            self.task, self.task.get_template(), train_samples, eval_sample, self.tokenizer, max_length=self.args.max_length, 
            generation=self.task.generation, max_new_tokens=self.args.max_new_tokens
        )

        # Calibration
        if self.args.sfc or self.args.icl_sfc:
            sfc_encoded_candidates, sfc_option_lens = encode_prompt(self.task, self.task.get_template(), 
                train_samples, eval_sample, self.tokenizer, max_length=self.args.max_length,
                sfc=self.args.sfc, icl_sfc=self.args.icl_sfc, generation=self.task.generation, 
                max_new_tokens=self.args.max_new_tokens
            )

        outputs = []
        if self.task.generation:
            # For generation tasks, return the autoregressively-generated text
            output_text = self.forward(encoded_candidates[0], generation=True)
            if verbose:
                logger.info("=== Prompt ===")
                logger.info(self.tokenizer.decode(encoded_candidates[0]))
                logger.info(f"Output: {output_text}") 
            return Prediction(correct_candidate=eval_sample.correct_candidate, predicted_candidate=output_text)
        else:
            # For classification/multiple-choice, calculate the probabilities of all candidates
            for candidate_id, encoded_candidate in enumerate(encoded_candidates):
                selected_log_probs = self.forward(encoded_candidate, option_len=option_lens[candidate_id])
                if verbose:
                    if candidate_id == 0:
                        logger.info("=== Candidate %d ===" % candidate_id)
                        logger.info(self.tokenizer.decode(encoded_candidate))
                    else:
                        logger.info("=== Candidate %d (without context)===" % candidate_id)
                        logger.info(self.tokenizer.decode(encoded_candidate).split(self.task.train_sep)[-1])
                    logger.info(f"Log probabilities of the option tokens: {selected_log_probs}")

                if self.args.sfc or self.args.icl_sfc:
                    sfc_selected_log_probs = self.forward(sfc_encoded_candidates[candidate_id], option_len=sfc_option_lens[candidate_id])
                    if verbose:
                        logger.info("=== Candidate %d (without context) SFC ===" % candidate_id)
                        logger.info(self.tokenizer.decode(sfc_encoded_candidates[candidate_id]).split(self.task.train_sep)[-1])
                        logger.info(f"Log probabilities of the option tokens: {sfc_selected_log_probs}")

                outputs.append({"log_probs": selected_log_probs, "sfc_log_probs": sfc_selected_log_probs if self.args.sfc or self.args.icl_sfc else None})

            if self.args.sfc or self.args.icl_sfc:
                # Calibrated probabilities (surface form competition; https://arxiv.org/pdf/2104.08315.pdf)
                # log p(candidate | input) = log p_lm(candidate | input) - log p_lm(candidate | sfc prompt)
                scores = [x['log_probs'].sum().item() - x['sfc_log_probs'].sum().item() for x in outputs]
            else:
                # (Default) length-normalized log probabilities
                # log p(candidate | input) = log p_lm(candidate | input) / |candidate #tokens|
                scores = [x['log_probs'].mean().item() for x in outputs]

            if verbose:
                logger.info(f"Prediction scores: {scores}")

            if isinstance(eval_sample.correct_candidate, list):
                # For some datasets there are multiple correct answers
                correct_candidate_id = [eval_sample.candidates.index(c) for c in eval_sample.correct_candidate]
            else:
                correct_candidate_id = eval_sample.candidates.index(eval_sample.correct_candidate)

            return Prediction(correct_candidate=correct_candidate_id, predicted_candidate=int(np.argmax(scores)))


    def evaluate(self, train_samples, eval_samples, one_train_set_per_eval_sample=False):
        """
        Evaluate function. If one_train_set_per_eval_sample is True, then each eval sample has its own training (demonstration) set.
        """
        if one_train_set_per_eval_sample:
            logger.info(f"There are {len(eval_samples)} validation samples and one train set per eval sample")
        else:
            logger.info(f"There are {len(train_samples)} training samples and {len(eval_samples)} validation samples")

        # Prediction loop
        predictions = []  
        for eval_id, eval_sample in enumerate(tqdm(eval_samples)):
            predictions.append(
                self.one_step_pred(train_samples[eval_id] if one_train_set_per_eval_sample else train_samples, eval_sample, verbose=(eval_id < 3))
            )

        # Calculate metrics 
        metric_name = getattr(self.task, "metric_name", "accuracy")
        metrics = {metric_name: calculate_metric(predictions, metric_name)}
        # SQuAD convention reports token-overlap F1 together with normalized
        # exact match.  EM reuses the predictions above and adds no model pass.
        if self.args.task_name == "SQuAD" and metric_name == "f1":
            metrics["em"] = calculate_metric(predictions, "em")
        return metrics


    def train(self, train_samples, eval_samples):
        """
        Training function
        """
        # Set tokenizer to left padding (so that all the options are right aligned)
        self.tokenizer.padding_side = "left"

        class HFDataset(Dataset):

            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx]


        def _convert(samples):
            """
            Convert samples to HF-compatible dataset
            """
            data = []
            for sample in samples:
                encoded_candidates, option_lens = encode_prompt(
                    self.task, self.task.get_template(), [], sample, self.tokenizer, 
                    max_length=self.args.max_length, generation=self.task.generation, generation_with_gold=True, 
                    max_new_tokens=self.args.max_new_tokens
                )
                if self.task.generation:
                    correct_candidate_id = 0
                elif isinstance(sample.correct_candidate, list):
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate[0])
                else:
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate)
                
                if self.args.non_diff:
                    # For non-differentiable objective, there is no teacher forcing thus the 
                    # current answer part is removed
                    encoded_candidates[correct_candidate_id] = encoded_candidates[correct_candidate_id][:-option_lens[correct_candidate_id]]

                if self.args.train_as_classification:
                    # For classification, we provide the label as the correct candidate id
                    data.append([{"input_ids": encoded_candidates[_i], "labels": correct_candidate_id, "option_len": option_lens[_i], "num_options": len(sample.candidates)} for _i in range(len(encoded_candidates))])
                elif self.args.only_train_option:
                    # Otherwise, it is just LM-style teacher forcing
                    if self.args.non_diff:
                        # For non-differentiable objective, we need to provide the gold answer to calculate F1/acc
                        data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id], "option_len": option_lens[correct_candidate_id], "gold": sample.correct_candidate})
                    else:
                        data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id], "option_len": option_lens[correct_candidate_id]})
                else:
                    data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id]})
            return data

        with count_time("Tokenizing training samples"):
            train_dataset = HFDataset(_convert(train_samples))
            eval_dataset = HFDataset(_convert(eval_samples))
        
        if self.args.only_train_option and not self.args.non_diff:
            # If --only_train_option and not with a non-differentiable objective, we wrap the forward function
            self.model.original_forward = self.model.forward
            self.model.forward = partial(forward_wrap_with_option_len_dpzero.__get__(self.model, type(self.model)), dpzero=self.args.dpzero)


        if self.args.non_diff:
            collator = NondiffCollator
        else:
            collator = DataCollatorForTokenClassification

        trainer = OurTrainer(
            model=self.model, 
            args=self.args,
            train_dataset=train_dataset, 
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorWithPaddingAndNesting(self.tokenizer, pad_to_multiple_of=8) if self.args.train_as_classification else collator(self.tokenizer, pad_to_multiple_of=8),
        )
        if self.args.save_on_interrupt:
            trainer.add_callback(SIGUSR1Callback())

        # Resume training from a last checkpoint
        last_checkpoint = None
        from transformers.trainer_utils import get_last_checkpoint
        if os.path.isdir(self.args.output_dir) and not self.args.overwrite_output_dir:
            last_checkpoint = get_last_checkpoint(self.args.output_dir)
        if last_checkpoint is not None and self.args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )
        if self.args.resume_from_checkpoint is not None:
            last_checkpoint = self.args.resume_from_checkpoint
        trainer.train(resume_from_checkpoint=last_checkpoint)

        # Explicitly save the model
        if self.args.save_model:
            logger.warn("Save model..")
            trainer.save_model()
        
        # FSDP compatibility
        self.model = trainer.model 
        
        # Reset the forward function for evaluation
        if self.args.only_train_option and not self.args.non_diff:
            if type(self.model) == FSDP:
                logger.info("This is an FSDP model now. Be careful when assigning back the original forward function")
                self.model._fsdp_wrapped_module.forward = self.model._fsdp_wrapped_module.original_forward
            else:
                self.model.forward = self.model.original_forward


def result_file_tag(args):
    """
    Get the result file tag
    """
    save_model_name = args.model_name.split("/")[-1]
    sfc_tag = "-sfc" if args.sfc else ""
    icl_sfc_tag = "-icl_sfc" if args.icl_sfc else ""
    sample_eval_tag = "-sampleeval%d" % args.num_eval if args.num_eval is not None else ""
    sample_train_tag = "-ntrain%d" % args.num_train if args.num_train > 0 else ""
    sample_dev_tag = "-ndev%d" % args.num_dev if args.num_dev is not None else ""
    customized_tag = f"-{args.tag}" if len(args.tag) > 0 else ""
    return f"{args.task_name}-{save_model_name}" + sfc_tag + icl_sfc_tag + sample_eval_tag + sample_train_tag + sample_dev_tag + customized_tag


def main():
    args = parse_args()

    set_seed(args.seed)
    task = get_task(args.task_name)
    train_sets = task.sample_train_sets(num_train=args.num_train, num_dev=args.num_dev, num_eval=args.num_eval, num_train_sets=args.num_train_sets, seed=args.train_set_seed)

    # Initialize trainer and load model
    framework = Framework(args, task)

    if args.train_set_seed is not None or args.num_train_sets is not None:
        # Eval samples share one (or multiple) training set(s)
        for train_set_id, train_samples in enumerate(train_sets):
            train_set_seed = train_set_id if args.train_set_seed is None else args.train_set_seed

            # Sample eval samples
            if args.num_eval is not None:
                eval_samples = task.sample_subset(data_split="valid", seed=train_set_seed, num=args.num_eval)
            else:
                eval_samples = task.valid_samples

            if args.trainer != "none":
                if args.num_dev is not None:
                    # Dev samples
                    dev_samples = train_samples[-args.num_dev:] 
                    train_samples = train_samples[:-args.num_dev]
                else:
                    dev_samples = None

                # Training
                framework.train(train_samples, dev_samples if dev_samples is not None else eval_samples)

                if not args.no_eval:
                    metrics = framework.evaluate([], eval_samples) # No in-context learning if there is training
                    if dev_samples is not None:
                        dev_metrics = framework.evaluate([], dev_samples) 
                        for m in dev_metrics:
                            metrics["dev_" + m] = dev_metrics[m]
            else:
                assert args.num_dev is None
                # Zero-shot / in-context learning
                metrics = framework.evaluate(train_samples, eval_samples)

            if not args.no_eval:
                logger.info("===== Train set %d =====" % train_set_seed)
                logger.info(metrics)
                if args.local_rank <= 0:
                    write_metrics_to_file(metrics, "result/" +  result_file_tag(args) + f"-trainset{train_set_id}.json" if args.result_file is None else args.result_file)

    else:
        # For each eval sample, there is a training set. no training is allowed
        # This is for in-context learning (ICL)
        assert args.trainer == "none"
        if args.num_eval is not None:
            eval_samples = task.sample_subset(data_split="valid", seed=0, num=args.num_eval)
        else:
            eval_samples = task.valid_samples

        metrics = framework.evaluate(train_sets, eval_samples, one_train_set_per_eval_sample=True)
        logger.info(metrics)
        if args.local_rank <= 0:
            write_metrics_to_file(metrics, "result/" + result_file_tag(args) + "-onetrainpereval.json" if args.result_file is None else args.result_file)

if __name__ == "__main__": 
    main()
