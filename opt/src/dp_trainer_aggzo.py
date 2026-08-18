# coding=utf-8
# Copyright 2020-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The Trainer class, to easily train a 🤗 Transformers from scratch or finetune it on a new task.
"""

import contextlib
import functools
import glob
import hashlib
import io
import inspect
import json
import math
import os
import random
import re
import secrets
import shutil
import sys
import time
import warnings
import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import copy
from .metrics import f1
import numpy as np

from tqdm.auto import tqdm
from transformers import Trainer
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV

# Integrations must be imported before ML frameworks:
from transformers.integrations import (  # isort: split
    default_hp_search_backend,
    get_reporting_integration_callbacks,
    hp_params,
    is_fairscale_available,
    is_optuna_available,
    is_ray_tune_available,
    is_sigopt_available,
    is_wandb_available,
    run_hp_search_optuna,
    run_hp_search_ray,
    run_hp_search_sigopt,
    run_hp_search_wandb,
)

import numpy as np
import torch
import torch.distributed as dist
from packaging import version
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from huggingface_hub import Repository

from transformers import __version__
from transformers.configuration_utils import PretrainedConfig
from transformers.data.data_collator import DataCollator, DataCollatorWithPadding, default_data_collator
from transformers.debug_utils import DebugOption, DebugUnderflowOverflow
from transformers.deepspeed import deepspeed_init, is_deepspeed_zero3_enabled
from transformers.dependency_versions_check import dep_version_check
from transformers.modelcard import TrainingSummary
from transformers.modeling_utils import PreTrainedModel, load_sharded_checkpoint, unwrap_model
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES, MODEL_MAPPING_NAMES
from transformers.optimization import Adafactor, get_scheduler
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS, is_torch_greater_or_equal_than_1_10, is_torch_less_than_1_11
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import (
    CallbackHandler,
    DefaultFlowCallback,
    PrinterCallback,
    ProgressCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from transformers.trainer_pt_utils import (
    DistributedLengthGroupedSampler,
    DistributedSamplerWithLoop,
    DistributedTensorGatherer,
    IterableDatasetShard,
    LabelSmoother,
    LengthGroupedSampler,
    SequentialDistributedSampler,
    ShardSampler,
    distributed_broadcast_scalars,
    distributed_concat,
    find_batch_size,
    get_module_class_from_name,
    get_parameter_names,
    nested_concat,
    nested_detach,
    nested_numpify,
    nested_truncate,
    nested_xla_mesh_reduce,
    reissue_pt_warnings,
)
from transformers.trainer_utils import (
    PREFIX_CHECKPOINT_DIR,
    BestRun,
    EvalLoopOutput,
    EvalPrediction,
    FSDPOption,
    HPSearchBackend,
    HubStrategy,
    IntervalStrategy,
    PredictionOutput,
    RemoveColumnsCollator,
    ShardedDDPOption,
    TrainerMemoryTracker,
    TrainOutput,
    default_compute_objective,
    default_hp_space,
    denumpify_detensorize,
    enable_full_determinism,
    find_executable_batch_size,
    get_last_checkpoint,
    has_length,
    number_of_arguments,
    seed_worker,
    set_seed,
    speed_metrics,
)
from transformers.training_args import OptimizerNames, ParallelMode, TrainingArguments
from transformers.utils import (
    CONFIG_NAME,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    find_labels,
    get_full_repo_name,
    is_apex_available,
    is_datasets_available,
    is_in_notebook,
    is_ipex_available,
    is_sagemaker_dp_enabled,
    is_sagemaker_mp_enabled,
    is_torch_tensorrt_fx_available,
    is_torch_tpu_available,
    is_torchdynamo_available,
    logging,
)
from transformers.utils.generic import ContextManagers
from opacus.accountants.utils import get_noise_multiplier
from dp_aggzo.mechanism import DPAggZOMechanism
from dp_aggzo.vector_signed_oracle_diagnostics import (
    compute_vector_signed_oracle_diagnostics,
)
from dp_aggzo.oracle_every_step import EveryStepShadowWriter
from dp_aggzo.oracle_mse import realized_batch_oracle_step
from dp_aggzo.oracle_ceta_controller import (
    CetaControllerConfig,
    OracleCetaController,
    poisson_plugin_from_estimated_moments,
    poisson_plugin_from_raw_scales,
    select_ceta_policy,
)
from dp_aggzo.factorized_local_action import (
    FactorizedDecision,
    surrogate_factorized_decision,
)
from dp_aggzo.factorized_oracle_controller import (
    FactorizedOracleCetaController,
    FactorizedOracleConfig,
)
from dp_aggzo.signed_oracle_feasibility import (
    apply_raw_linear_moment_operator,
    build_raw_linear_moment_operator,
    direction_reliability,
    empirical_eta_optimized_loss_right_censoring_summary,
    noiseless_bin_empirical_b,
    objectives_from_fixed_b0_release_moments,
    objectives_from_moments,
    raw_exact_empirical_b,
    raw_linear_operator_for_simulation,
    right_censoring_summary,
    sign_consistency,
    simulate_joint_signed_release,
    squared_mean_estimates,
    summarize_candidate_optimum,
)
from dp_aggzo.signed_slaclip import (
    reconstruct_signed_cdf,
    signed_oracle_diagnostics,
    signed_slaclip_config_from_namespace,
)
from dp_aggzo.oracle_artifacts import save_oracle_snapshot, verify_snapshot
from dp_aggzo.oracle_shadow import (
    directional_finite_differences,
    eta_quad_from_geometry,
    fit_directional_quadratic,
    run_c_eta_loss_surface,
    run_selected_c_eta_pairs,
    run_shadow_loss_experiment,
)
from dp_aggzo.runtime import (
    PrivacyTracker,
    RunArtifacts,
    direction_seeds,
    make_noise_generators,
    non_private_diagnostics,
    replay_batch_sampler,
)
from dp_aggzo.periodic_direction import DirectionPeriod, direction_period

# for poison sampling
from opacus.utils.uniform_sampler import (
    DistributedUniformWithReplacementSampler,
    UniformWithReplacementSampler,
)

_is_native_cpu_amp_available = is_torch_greater_or_equal_than_1_10

DEFAULT_CALLBACKS = [DefaultFlowCallback]
DEFAULT_PROGRESS_CALLBACK = ProgressCallback

if is_in_notebook():
    from .utils.notebook import NotebookProgressCallback

    DEFAULT_PROGRESS_CALLBACK = NotebookProgressCallback

if is_apex_available():
    from apex import amp

if is_datasets_available():
    import datasets

if is_torch_tpu_available(check_device=False):
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    import torch_xla.distributed.parallel_loader as pl

if is_fairscale_available():
    dep_version_check("fairscale")
    import fairscale
    from fairscale.nn.data_parallel import FullyShardedDataParallel as FullyShardedDDP
    from fairscale.nn.data_parallel import ShardedDataParallel as ShardedDDP
    from fairscale.nn.wrap import auto_wrap
    from fairscale.optim import OSS
    from fairscale.optim.grad_scaler import ShardedGradScaler


if is_sagemaker_mp_enabled():
    import smdistributed.modelparallel.torch as smp
    from smdistributed.modelparallel import __version__ as SMP_VERSION

    IS_SAGEMAKER_MP_POST_1_10 = version.parse(SMP_VERSION) >= version.parse("1.10")

    from .trainer_pt_utils import smp_forward_backward, smp_forward_only, smp_gather, smp_nested_concat
else:
    IS_SAGEMAKER_MP_POST_1_10 = False


if TYPE_CHECKING:
    import optuna

logger = logging.get_logger(__name__)




# Name of the files used for checkpointing
TRAINING_ARGS_NAME = "training_args.bin"
TRAINER_STATE_NAME = "trainer_state.json"
OPTIMIZER_NAME = "optimizer.pt"
SCHEDULER_NAME = "scheduler.pt"
SCALER_NAME = "scaler.pt"


class _EmptyBatchCollator:
    """Allow every OPT training collator to accept an empty Poisson sample."""

    def __init__(self, collator):
        self.collator = collator

    def __call__(self, features):
        if not features:
            return {}
        return self.collator(features)


class _DistributedPoissonSamplerWithEmptyBatches(
    DistributedUniformWithReplacementSampler
):
    """Keep empty distributed Poisson draws as real mechanism steps."""

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.shuffle_seed + self.epoch)
            indices = torch.randperm(self.total_size, generator=generator)
        else:
            indices = torch.arange(self.total_size)
        indices = indices[self.rank : self.total_size : self.num_replicas]

        for _ in range(self.num_batches):
            mask = (
                torch.rand(self.num_samples, generator=self.generator)
                < self.sample_rate
            )
            selected_examples = mask.nonzero(as_tuple=False).reshape(-1)
            yield indices[selected_examples]


class OurTrainer(Trainer):

    from transformers.trainer_pt_utils import _get_learning_rate, log_metrics, metrics_format, save_metrics, save_state

    _DP_GENERATOR_STATE_KEYS = (
        "update_generator_state",
        "slack_generator_state",
    )
    _ORACLE_CETA_STATE_KEY = "non_private_oracle_ceta_controller_state"
    _PERIOD_STATE_KEY = "blockwise_direction_period_state"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dp_mechanism = None
        self.privacy_tracker = None
        self.dp_artifacts = None
        self.dp_privacy_contract = None
        self._oracle_probe_batches_cache = None
        self._oracle_every_step_writer = None
        self._signed_oracle_probe_batches_cache = None
        self._oracle_ceta_controller = None
        self._oracle_ceta_step_report = None
        self._active_period_start_c = None
        self._active_period_start_eta = None
        self._active_anchor_direction = None

    def _period_anchor_num_directions(self) -> int:
        return int(getattr(self.args, "zo_period_anchor_num_directions", 1))

    def _period_anchor_enabled(self) -> bool:
        return self._period_anchor_num_directions() > 1

    def _period_features_active(self) -> bool:
        return bool(
            int(getattr(self.args, "zo_direction_period_length", 1)) != 1
            or self._period_anchor_enabled()
            or bool(
                getattr(self.args, "oracle_ceta_reset_each_period", False)
            )
        )

    def _direction_period_for_step(self, step: int) -> DirectionPeriod:
        """Return the exact public direction lifecycle for an optimizer step."""

        period_length = int(
            getattr(self.args, "zo_direction_period_length", 1)
        )
        # Keep the historical call physically present as the strict T=1 fast
        # path.  This guards both numerical behavior and the repository's
        # static shared-runtime contract.
        if period_length == 1:
            seeds = tuple(
                int(value)
                for value in direction_seeds(
                    int(self.args.random_direction_seed),
                    int(step),
                    int(self.args.n),
                ).tolist()
            )
            return DirectionPeriod(
                global_step=int(step),
                period_length=1,
                period_id=int(step),
                step_in_period=0,
                direction_id=int(step),
                direction_seeds=seeds,
            )
        direction_count = (
            self._period_anchor_num_directions()
            if self._period_anchor_enabled()
            else int(self.args.n)
        )
        return direction_period(
            int(self.args.random_direction_seed),
            int(step),
            direction_count,
            period_length,
        )

    def _period_state_for_artifact(self) -> Dict[str, Any]:
        """Serialize the next-step direction and current local-episode anchor."""

        next_step = int(self.state.global_step)
        context = self._direction_period_for_step(next_step)
        mid_period = context.step_in_period != 0
        start_c = getattr(self, "_active_period_start_c", None)
        start_eta = getattr(self, "_active_period_start_eta", None)
        if mid_period and (start_c is None or start_eta is None):
            raise RuntimeError("mid-period checkpoint lacks its start control")
        anchor = getattr(self, "_active_anchor_direction", None)
        if self._period_anchor_enabled() and mid_period and anchor is None:
            raise RuntimeError("mid-period anchor checkpoint lacks its DP direction")
        return {
            "version": 3 if self._period_anchor_enabled() else 1,
            "next_global_step": next_step,
            "period_length_T": context.period_length,
            "period_id": context.period_id,
            "step_in_period": context.step_in_period,
            "direction_id": context.direction_id,
            "current_direction_seeds": list(context.direction_seeds),
            "direction_state_representation": (
                "DP_release_model_space_RMS_normalized_public_seed_mixture"
                if self._period_anchor_enabled()
                else "public_seeds_regenerate_exact_model_sized_gaussian_z"
            ),
            "anchor_num_directions": self._period_anchor_num_directions(),
            "anchor_direction": (
                None
                if not mid_period or anchor is None
                else {
                    "seeds": list(anchor["seeds"]),
                    "weights": list(anchor["weights"]),
                    "normalization": anchor["normalization"],
                    "source_period_id": int(anchor["source_period_id"]),
                    "trainable_dimension": int(anchor["trainable_dimension"]),
                    "model_space_rms_before": float(
                        anchor["model_space_rms_before"]
                    ),
                    "anchor_rescale_factor": float(
                        anchor["anchor_rescale_factor"]
                    ),
                }
            ),
            "C_at_period_start": float(start_c) if mid_period else None,
            "eta_at_period_start": float(start_eta) if mid_period else None,
            "reset_each_period": bool(
                getattr(self.args, "oracle_ceta_reset_each_period", False)
            ),
        }

    def _restore_period_state(self, state: Mapping[str, Any]) -> None:
        """Validate and restore the period-local metadata at resume."""

        expected_version = 3 if self._period_anchor_enabled() else 1
        if not isinstance(state, Mapping) or state.get("version") != expected_version:
            raise RuntimeError("unsupported blockwise direction period state")
        expected = self._direction_period_for_step(int(self.state.global_step))
        fixed_fields = {
            "next_global_step": int(self.state.global_step),
            "period_length_T": expected.period_length,
            "period_id": expected.period_id,
            "step_in_period": expected.step_in_period,
            "direction_id": expected.direction_id,
            "current_direction_seeds": list(expected.direction_seeds),
            "reset_each_period": bool(
                getattr(self.args, "oracle_ceta_reset_each_period", False)
            ),
            "anchor_num_directions": self._period_anchor_num_directions(),
        }
        for name, value in fixed_fields.items():
            if state.get(name) != value:
                raise RuntimeError(f"period checkpoint mismatch for {name}")
        if expected.step_in_period:
            start_c = state.get("C_at_period_start")
            start_eta = state.get("eta_at_period_start")
            if start_c is None or start_eta is None:
                raise RuntimeError("mid-period resume lacks the period anchor")
            self._active_period_start_c = float(start_c)
            self._active_period_start_eta = float(start_eta)
            if self._period_anchor_enabled():
                anchor = state.get("anchor_direction")
                if not isinstance(anchor, Mapping):
                    raise RuntimeError("mid-period resume lacks DP anchor direction")
                seeds = tuple(int(value) for value in anchor.get("seeds", ()))
                weights = tuple(float(value) for value in anchor.get("weights", ()))
                if len(seeds) != self._period_anchor_num_directions() or len(weights) != len(seeds):
                    raise RuntimeError("checkpoint DP anchor direction shape mismatch")
                if not all(math.isfinite(value) for value in weights):
                    raise RuntimeError("checkpoint DP anchor weights are non-finite")
                trainable_dimension = int(anchor.get("trainable_dimension", 0))
                model_space_rms_before = float(
                    anchor.get("model_space_rms_before", float("nan"))
                )
                anchor_rescale_factor = float(
                    anchor.get("anchor_rescale_factor", float("nan"))
                )
                if trainable_dimension <= 0:
                    raise RuntimeError("checkpoint DP anchor dimension is invalid")
                if not math.isfinite(model_space_rms_before) or model_space_rms_before <= 0:
                    raise RuntimeError("checkpoint DP anchor RMS is invalid")
                if not math.isfinite(anchor_rescale_factor) or anchor_rescale_factor <= 0:
                    raise RuntimeError("checkpoint DP anchor rescale factor is invalid")
                self._active_anchor_direction = {
                    "seeds": seeds,
                    "weights": weights,
                    "normalization": str(anchor.get("normalization")),
                    "source_period_id": int(anchor.get("source_period_id")),
                    "trainable_dimension": trainable_dimension,
                    "model_space_rms_before": model_space_rms_before,
                    "anchor_rescale_factor": anchor_rescale_factor,
                }
        else:
            self._active_period_start_c = None
            self._active_period_start_eta = None
            self._active_anchor_direction = None

    def _reset_oracle_ceta_at_period_boundary(self) -> Dict[str, Any]:
        """Discard a pending target and atomically reinstall ``(C0, eta0)``."""

        controller = self._oracle_ceta_controller
        if controller is None:
            raise RuntimeError("period C/eta reset requires an oracle controller")
        target_step = int(self.state.global_step)
        discarded, anchor = controller.reset_control_at_step(target_step)
        setter = (
            self.dp_mechanism.set_postprocessed_clip_threshold
            if self._oracle_ceta_is_release_only_private()
            else self.dp_mechanism.set_non_private_oracle_clip_threshold
        )
        setter(float(anchor.clipping_threshold))
        return {
            "applied": True,
            "semantics": (
                "period_design_reset_not_emergency_fallback; pending lag-one "
                "target is discarded before the next period"
            ),
            "at_global_step": target_step,
            "discarded_control": discarded.as_log_dict(),
            "reset_control": anchor.as_log_dict(),
            "accountant_updates": 0,
        }

    def _current_mezo_learning_rate(self) -> float:
        """Return the LR installed for the current mechanism step.

        The ordinary path remains the Hugging Face constant/scheduled learning
        rate.  A lag-one C--eta controller may instead own the pair for
        ``global_step``.  Its source is either an owner-only raw oracle or
        post-processing of the previous joint Signed DP release.
        """

        controller = getattr(self, "_oracle_ceta_controller", None)
        if controller is None:
            return float(self._get_learning_rate())
        pair = controller.control_for_step(int(self.state.global_step))
        value = float(pair.learning_rate)
        if not math.isfinite(value) or value < 0.0:
            raise RuntimeError("oracle C-eta controller produced an invalid LR")
        return value

    def _apply_seed_mixture_direction(
        self,
        seeds: Sequence[int],
        weights: Sequence[float],
        scalar: float,
    ) -> None:
        """Apply ``scalar * sum_j weights[j] z(seed_j)`` in-place."""

        if len(seeds) == 0 or len(seeds) != len(weights):
            raise ValueError("direction seeds and weights must be nonempty and aligned")
        if not math.isfinite(float(scalar)):
            raise ValueError("direction scalar must be finite")
        values = tuple(float(weight) for weight in weights)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("direction weights must be finite")
        # Preserve the historical one-seed numerical path exactly.  Mixtures
        # are accumulated per parameter and applied once, avoiding 16 rounds
        # of fp16 parameter quantization for one logical direction.
        if len(seeds) == 1:
            torch.manual_seed(int(seeds[0]))
            for _name, param in self.named_parameters_to_optim:
                z = torch.normal(
                    mean=0,
                    std=1,
                    size=param.data.size(),
                    device=param.data.device,
                    dtype=param.data.dtype,
                )
                param.data.add_(z, alpha=float(scalar) * values[0])
                del z
            return

        generators: Dict[str, Tuple[torch.Generator, ...]] = {}
        for _name, param in self.named_parameters_to_optim:
            device = param.data.device
            key = str(device)
            if key not in generators:
                streams = []
                for seed in seeds:
                    generator = torch.Generator(device=device)
                    generator.manual_seed(int(seed))
                    streams.append(generator)
                generators[key] = tuple(streams)
            accumulation_dtype = (
                torch.float32
                if param.data.dtype in {torch.float16, torch.bfloat16}
                else param.data.dtype
            )
            direction = torch.zeros_like(param.data, dtype=accumulation_dtype)
            for generator, value in zip(generators[key], values):
                z = torch.normal(
                    mean=0,
                    std=1,
                    size=param.data.size(),
                    generator=generator,
                    device=device,
                    dtype=param.data.dtype,
                )
                direction.add_(z.to(accumulation_dtype), alpha=value)
                del z
            param.data.add_(direction.to(param.data.dtype), alpha=float(scalar))
            del direction

    def _seed_mixture_model_space_norm(
        self,
        seeds: Sequence[int],
        weights: Sequence[float],
    ) -> Tuple[float, float, int]:
        """Return ``(||v||_2, RMS(v), d)`` for ``v=sum_j w_j z_j``.

        The public Gaussian directions are replayed from their seeds without
        materializing a model-sized persistent vector.  Accumulation and the
        final parameter-dtype cast match :meth:`_apply_seed_mixture_direction`.
        This is post-processing of public directions and already-DP weights.
        """

        if len(seeds) <= 1 or len(seeds) != len(weights):
            raise ValueError("model-space anchor normalization requires a seed mixture")
        values = tuple(float(weight) for weight in weights)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("direction weights must be finite")
        if not self.named_parameters_to_optim:
            raise RuntimeError("model-space anchor normalization has no trainable parameters")

        generators: Dict[str, Tuple[torch.Generator, ...]] = {}
        squared_norm = 0.0
        dimension = 0
        for _name, param in self.named_parameters_to_optim:
            device = param.data.device
            key = str(device)
            if key not in generators:
                streams = []
                for seed in seeds:
                    generator = torch.Generator(device=device)
                    generator.manual_seed(int(seed))
                    streams.append(generator)
                generators[key] = tuple(streams)
            accumulation_dtype = (
                torch.float32
                if param.data.dtype in {torch.float16, torch.bfloat16}
                else param.data.dtype
            )
            direction = torch.zeros_like(param.data, dtype=accumulation_dtype)
            for generator, value in zip(generators[key], values):
                z = torch.normal(
                    mean=0,
                    std=1,
                    size=param.data.size(),
                    generator=generator,
                    device=device,
                    dtype=param.data.dtype,
                )
                direction.add_(z.to(accumulation_dtype), alpha=value)
                del z
            applied = direction.to(param.data.dtype)
            squared_norm += float(applied.to(torch.float64).square().sum().item())
            dimension += int(applied.numel())
            del applied, direction

        if dimension <= 0 or not math.isfinite(squared_norm) or squared_norm <= 0.0:
            raise RuntimeError("model-space anchor direction has an invalid norm")
        norm = math.sqrt(squared_norm)
        return norm, norm / math.sqrt(dimension), dimension

    def _install_dp_anchor_direction(
        self,
        period_context: DirectionPeriod,
        released_coefficients: torch.Tensor,
    ) -> Dict[str, Any]:
        """Normalize one DP-AggZO release into a checkpointable direction."""

        if not self._period_anchor_enabled() or not period_context.is_period_start:
            raise RuntimeError("DP anchor direction can only be installed at period start")
        values = released_coefficients.detach().to(torch.float64).cpu()
        expected = self._period_anchor_num_directions()
        if values.ndim != 1 or values.numel() != expected:
            raise ValueError("DP anchor release has the wrong number of coordinates")
        coefficient_norm = float(torch.linalg.vector_norm(values).item())
        fallback = (
            not math.isfinite(coefficient_norm)
            or coefficient_norm <= torch.finfo(torch.float64).tiny
        )
        if fallback:
            coefficient_unit_weights = torch.zeros_like(values)
            coefficient_unit_weights[0] = 1.0
        else:
            coefficient_unit_weights = values / coefficient_norm
        seeds = tuple(int(seed) for seed in period_context.direction_seeds)
        model_norm_before, model_rms_before, dimension = (
            self._seed_mixture_model_space_norm(
                seeds, tuple(float(value) for value in coefficient_unit_weights.tolist())
            )
        )
        rescale = 1.0 / model_rms_before
        weights = coefficient_unit_weights * rescale
        if not math.isfinite(rescale) or rescale <= 0.0:
            raise RuntimeError("model-space anchor rescale factor is invalid")
        if not bool(torch.isfinite(weights).all().item()):
            raise RuntimeError("model-space RMS-normalized anchor weights are invalid")
        self._active_anchor_direction = {
            "seeds": seeds,
            "weights": tuple(float(value) for value in weights.tolist()),
            "normalization": "released_DP_surrogate_model_space_RMS_one",
            "source_period_id": int(period_context.period_id),
            "trainable_dimension": dimension,
            "model_space_rms_before": model_rms_before,
            "anchor_rescale_factor": rescale,
        }
        return {
            "enabled": True,
            "anchor_num_directions": expected,
            "source": "same_noisy_DP_AggZO_vector_release_used_for_model_update",
            "raw_released_coefficient_l2": (
                coefficient_norm if math.isfinite(coefficient_norm) else None
            ),
            "coefficient_unit_weight_l2": float(
                torch.linalg.vector_norm(coefficient_unit_weights).item()
            ),
            "direction_weight_l2": float(torch.linalg.vector_norm(weights).item()),
            "normalization": (
                "v=sum_j(a_tilde_j/||a_tilde||_2)z_j; "
                "z_anchor=v/RMS_model(v)"
            ),
            "trainable_dimension": dimension,
            "model_space_l2_before": model_norm_before,
            "model_space_rms_before": model_rms_before,
            "anchor_rescale_factor": rescale,
            "model_space_l2_target": math.sqrt(dimension),
            "model_space_rms_target": 1.0,
            "model_space_rms_after_rescaling": model_rms_before * rescale,
            "zero_norm_public_fallback": fallback,
            "additional_private_query": False,
            "additional_accountant_step": False,
        }

    def _complete_period_anchor_controller_step(
        self,
        release,
        *,
        learning_rate_used: float,
    ) -> Optional[Dict[str, Any]]:
        """Advance the lag-one controller without inventing Signed moments."""

        controller = self._oracle_ceta_controller
        if controller is None:
            return None
        if not self._oracle_ceta_is_release_only_private() or not isinstance(
            controller, FactorizedOracleCetaController
        ):
            raise RuntimeError("period anchor hold requires release-only factorized control")
        source_step = int(self.state.global_step)
        used = controller.control_for_step(source_step)
        if not math.isclose(float(release.threshold_used), float(used.clipping_threshold)):
            raise RuntimeError("period anchor did not use the pending clipping threshold")
        if not math.isclose(float(learning_rate_used), float(used.learning_rate), abs_tol=1e-18):
            raise RuntimeError("period anchor did not use the pending learning rate")
        observation = controller.observe_unavailable(
            source_step,
            reason="period_anchor_is_vector_DP_AggZO_without_scalar_signed_sketch",
        )
        target = observation.target_control
        self.dp_mechanism.set_postprocessed_clip_threshold(
            float(target.clipping_threshold)
        )
        return {
            "schema_version": 1,
            "privacy_classification": "DP_RELEASE_ONLY_POSTPROCESSING",
            "causal_semantics": "anchor_step_holds_C_eta_for_first_scalar_step",
            "selection_policy": "factorized_local",
            "live_source": "signed_release_projected",
            "source_step": source_step,
            "target_step": int(target.step),
            "used_control": used.as_log_dict(),
            "target_control": target.as_log_dict(),
            "raw_oracle": None,
            "live_controller": observation.as_log_dict(),
            "shadows": None,
            "next_control_installed": {
                "step": int(target.step),
                "C": float(target.clipping_threshold),
                "eta": float(target.learning_rate),
            },
            "raw_scales_saved": False,
            "uses_unreleased_coefficients_for_decision": False,
            "signed_statistics_available": False,
        }

    def _oracle_ceta_config(self) -> CetaControllerConfig:
        """Build the owner-only coupled-controller configuration from CLI args."""

        return CetaControllerConfig(
            initial_c=float(self.args.dpzero_clip_threshold),
            initial_eta=float(self.args.learning_rate),
            mode=str(self.args.oracle_ceta_mode),
            live_scope=(
                "visible"
                if bool(self.args.oracle_ceta_visible_only_live)
                else "unrestricted"
            ),
            candidate_multipliers=self._signed_oracle_csv_floats(
                self.args, "oracle_ceta_candidate_multipliers"
            ),
            absolute_candidates=self._signed_oracle_csv_floats(
                self.args, "oracle_ceta_absolute_candidates"
            ),
            c_min=float(self.args.oracle_ceta_c_min),
            c_max=float(self.args.oracle_ceta_c_max),
            eta_min=float(self.args.oracle_ceta_eta_min),
            eta_max=float(self.args.oracle_ceta_eta_max),
            c_log_ema_rate=float(self.args.oracle_ceta_c_ema_rate),
            eta_log_ema_rate=float(self.args.oracle_ceta_eta_ema_rate),
            c_max_relative_change=float(
                self.args.oracle_ceta_c_max_relative_change
            ),
            eta_max_relative_change=float(
                self.args.oracle_ceta_eta_max_relative_change
            ),
            weak_signal_tolerance=float(
                self.args.oracle_ceta_weak_signal_tolerance
            ),
            tie_tolerance=float(
                self.args.oracle_ceta_tie_tolerance
            ),
            min_relative_improvement=float(
                self.args.oracle_ceta_min_relative_improvement
            ),
            flat_objective_tolerance=float(
                self.args.oracle_ceta_flat_objective_tolerance
            ),
            warmup_steps=int(self.args.oracle_ceta_warmup_steps),
            update_frequency=int(self.args.oracle_ceta_update_frequency),
            weak_signal_policy="freeze",
        )

    def _setup_oracle_ceta_controller(self) -> None:
        """Create the strict lag-one oracle controller before state restoration."""

        if not bool(getattr(self.args, "oracle_ceta_enabled", False)):
            self._oracle_ceta_controller = None
            return
        envelope = self._oracle_ceta_config()
        if str(
            getattr(self.args, "oracle_ceta_selection_policy", "curve_optimum")
        ) == "factorized_local":
            self._oracle_ceta_controller = FactorizedOracleCetaController(
                envelope,
                FactorizedOracleConfig(
                    c_factor=float(
                        getattr(
                            self.args,
                            "oracle_ceta_factorized_c_factor",
                            1.25,
                        )
                    ),
                    eta_factor=float(
                        getattr(
                            self.args,
                            "oracle_ceta_factorized_eta_factor",
                            2.0,
                        )
                    ),
                    deadband=float(
                        getattr(
                            self.args,
                            "oracle_ceta_factorized_deadband",
                            0.01,
                        )
                    ),
                    anchor_tolerance=float(
                        getattr(
                            self.args,
                            "oracle_ceta_factorized_anchor_tolerance",
                            1e-12,
                        )
                    ),
                ),
            )
        else:
            self._oracle_ceta_controller = OracleCetaController(envelope)

    def _oracle_ceta_is_release_only_private(self) -> bool:
        """Whether online C/eta control is DP-release-only post-processing."""

        return bool(
            getattr(self.args, "oracle_ceta_enabled", False)
            and getattr(self.args, "oracle_ceta_live_source", "raw")
            == "signed_release_projected"
            and getattr(self.args, "oracle_ceta_visible_only_live", False)
            and not getattr(self.args, "oracle_ceta_save_raw_scales", False)
            and getattr(self.args, "oracle_ceta_selection_policy", "")
            == "factorized_local"
            and getattr(self.args, "logging_mode", "") == "dp_safe"
            and getattr(self.args, "privacy_rng_mode", "") == "system"
            and not getattr(self.args, "signed_slaclip_oracle_debug", False)
            and not getattr(self.args, "signed_oracle_enabled", False)
            and not getattr(self.args, "oracle_mse_training_controller", False)
            and not getattr(self.args, "oracle_mse_every_step_enabled", False)
        )

    def _signed_release_only_factorized_decision(
        self,
        release,
        *,
        used_c: float,
        used_eta: float,
    ) -> Tuple[Dict[str, Any], FactorizedDecision]:
        """Select a local action using only the projected joint DP release."""

        if release.signed_cdf is None:
            raise RuntimeError("release-only C/eta control requires a Signed CDF")
        if not isinstance(
            self._oracle_ceta_controller, FactorizedOracleCetaController
        ):
            raise RuntimeError("release-only C/eta control requires factorized_local")
        cdf = release.signed_cdf
        config = self._oracle_ceta_controller.factorized_config
        candidates = torch.tensor(
            [used_c / config.c_factor, used_c],
            dtype=torch.float64,
            device=cdf.bin_lower.device,
        )
        values = candidates.to(dtype=cdf.bin_lower.dtype)
        first, second, _ = self._oracle_ceta_piecewise_survival_moments(
            values,
            bin_lower=cdf.bin_lower,
            bin_upper=cdf.bin_upper,
            signed_survival=cdf.signed_survival_imbalance,
            absolute_survival=cdf.s_abs,
        )
        objectives = objectives_from_fixed_b0_release_moments(
            first.to(torch.float64),
            second.to(torch.float64),
            candidates,
            expected_batch_size=float(self.dp_mechanism.expected_batch_size),
            noise_multiplier=float(self.dp_mechanism.noise_multiplier),
            tolerance=float(self._oracle_ceta_controller.config.denominator_tolerance),
        )
        source = "single_actual_noisy_signed_PAVA_plugin_fixed_batch_sensitivity"
        decision = surrogate_factorized_decision(
            candidates.detach().cpu(),
            objectives.aggregate_mean_b0.detach().cpu(),
            objectives.q_fixed.detach().cpu(),
            current_c=used_c,
            current_eta=used_eta,
            c_factor=config.c_factor,
            eta_factor=config.eta_factor,
            valid_mask=objectives.valid_fixed.detach().cpu(),
            deadband=config.deadband,
            anchor_tolerance=config.anchor_tolerance,
            source=source,
        )
        payload = {
            "objective_scope": "conditional_fixed_realized_minibatch",
            "moment_units": "sum_over_public_expected_batch_size_B0",
            "moment_source": "projected_coordinates_of_one_joint_DP_release",
            "Q_formula": "A(C)^2 + (sigma*C/B0)^2",
            "candidates": candidates.detach().cpu().tolist(),
            "aggregate_first_moment_A": (
                objectives.aggregate_mean_b0.detach().cpu().tolist()
            ),
            "aggregate_first_moment_square": (
                objectives.aggregate_mean_square.detach().cpu().tolist()
            ),
            "gaussian_noise_variance": (
                objectives.noise_variance.detach().cpu().tolist()
            ),
            "Q_fixed": objectives.q_fixed.detach().cpu().tolist(),
            "valid": objectives.valid_fixed.detach().cpu().tolist(),
            "factorized_decision": decision.as_log_dict(),
            "nonlinear_projection_warning": (
                "PAVA/plugin square is a sensitivity estimator, not an unbiased "
                "estimate of A(C)^2"
            ),
        }
        return payload, decision

    @staticmethod
    def _oracle_ceta_piecewise_survival_moments(
        candidates: torch.Tensor,
        *,
        bin_lower: torch.Tensor,
        bin_upper: torch.Tensor,
        signed_survival: torch.Tensor,
        absolute_survival: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Integrate piecewise-constant Signed survival, including partial bins."""

        values = candidates.detach().to(
            device=bin_lower.device, dtype=bin_lower.dtype
        )
        if (
            values.ndim != 1
            or values.numel() == 0
            or not bool(torch.isfinite(values).all().item())
            or bool((values <= 0.0).any().item())
        ):
            raise ValueError("Signed candidate thresholds must be positive")
        if values.numel() > 1 and bool(
            (values[1:] <= values[:-1]).any().item()
        ):
            raise ValueError("Signed candidate thresholds must increase")
        maximum = float(bin_upper[-1].item())
        tolerance = 64.0 * torch.finfo(values.dtype).eps * max(1.0, maximum)
        if bool((values > maximum + tolerance).any().item()):
            raise ValueError("Signed release identifies only candidates C <= C_t")

        widths = bin_upper - bin_lower
        lengths = torch.clamp(
            values.view(-1, 1) - bin_lower.view(1, -1),
            min=0.0,
        )
        lengths = torch.minimum(lengths, widths.view(1, -1))
        first = lengths @ signed_survival
        partial_upper = torch.minimum(
            torch.maximum(
                values.view(-1, 1), bin_lower.view(1, -1)
            ),
            bin_upper.view(1, -1),
        )
        squared_lengths = torch.clamp(
            partial_upper.square() - bin_lower.view(1, -1).square(),
            min=0.0,
        )
        second = squared_lengths @ absolute_survival
        return first, second, lengths

    @classmethod
    def _oracle_ceta_curves_from_signed_cdf(
        cls,
        reconstruction,
        candidates: torch.Tensor,
        *,
        projected: bool,
        expected_batch_size: float,
        sampling_probability: float,
        noise_multiplier: float,
        denominator_tolerance: float,
        coordinate_noise_std: Optional[float] = None,
        analytic_debias_raw_affine_square: bool = False,
    ):
        """Convert a released Signed-SlaClip CDF into clipped-moment curves.

        Piecewise-constant survival is integrated exactly even when C falls
        inside a bin.  For an unprojected affine release, the optional primary
        path subtracts the current estimator's Poisson and derived-coordinate
        Gaussian variance from ``A_hat**2`` before adding future-batch
        variances. Negative corrected squares are preserved and invalidated.
        PAVA projection is nonlinear, so its square remains explicitly naive.
        """

        if projected:
            signed_survival = reconstruction.signed_survival_imbalance
            absolute_survival = reconstruction.s_abs
            semantics = "signed_joint_release_projected_cdf_piecewise_survival"
        else:
            raw_plus = reconstruction.raw_f_plus
            raw_minus = reconstruction.raw_f_minus
            signed_survival = (
                float(reconstruction.sign_imbalance_raw)
                - raw_plus
                + raw_minus
            )
            absolute_survival = (
                float(reconstruction.total_mass) - raw_plus - raw_minus
            )
            semantics = "signed_joint_release_raw_affine_piecewise_survival"
        first_moment, second_moment, lengths = (
            cls._oracle_ceta_piecewise_survival_moments(
                candidates,
                bin_lower=reconstruction.bin_lower,
                bin_upper=reconstruction.bin_upper,
                signed_survival=signed_survival,
                absolute_survival=absolute_survival,
            )
        )
        square = None
        square_semantics = "naive_first_moment_squared"
        if analytic_debias_raw_affine_square:
            if projected:
                raise ValueError(
                    "analytic affine debiasing is invalid after CDF projection"
                )
            if coordinate_noise_std is None:
                raise ValueError(
                    "raw-affine debiasing requires coordinate_noise_std"
                )
            coordinate_variance = float(coordinate_noise_std) ** 2
            operator = build_raw_linear_moment_operator(
                observation_threshold=float(
                    reconstruction.bin_upper[-1].item()
                ),
                num_bins=int(reconstruction.bin_upper.numel()),
                candidates=reconstruction.bin_upper,
                coordinate_noise_variance=coordinate_variance,
                total_mass_assumption=float(reconstruction.total_mass),
            )
            mean_weights = lengths @ operator.signed_survival_weights
            derived_gaussian_variance = (
                coordinate_variance * mean_weights.square().sum(dim=1)
            )
            current_poisson_variance = (
                (1.0 - float(sampling_probability))
                * second_moment
                / float(expected_batch_size)
            )
            square = (
                first_moment.square()
                - current_poisson_variance
                - derived_gaussian_variance
            )
            square_semantics = (
                "analytic_raw_affine_Ahat_squared_minus_current_Poisson_"
                "and_derived_Gaussian_variance_unclamped"
            )
            semantics += ":analytic_mean_square_debiased"
        return poisson_plugin_from_estimated_moments(
            first_moment,
            second_moment,
            candidates,
            expected_batch_size=expected_batch_size,
            sampling_probability=sampling_probability,
            noise_multiplier=noise_multiplier,
            semantics=semantics,
            denominator_tolerance=denominator_tolerance,
            first_moment_square=square,
            first_moment_square_semantics=square_semantics,
        )

    def _oracle_ceta_signed_shadows(
        self,
        scales: torch.Tensor,
        release,
        *,
        used_c: float,
        used_eta: float,
    ) -> Tuple[Dict[str, Any], Optional[FactorizedDecision]]:
        """Compare raw, noiseless-K, and actual noisy-Signed visible policies."""

        if release.signed_cdf is None:
            raise RuntimeError(
                "oracle C-eta pilot requires the actual joint Signed-SlaClip release"
            )
        if scales.ndim != 1 or scales.numel() == 0:
            raise ValueError("Signed C-eta shadows require non-empty scalar scales")
        config = self._oracle_ceta_controller.config
        batch0 = float(self.dp_mechanism.expected_batch_size)
        probability = float(self.args.dp_sample_rate)
        sigma = float(self.dp_mechanism.noise_multiplier)
        tolerance = float(config.denominator_tolerance)
        cdf = release.signed_cdf
        candidates = cdf.bin_upper.detach().clone()
        # Repeated float32 bin-width addition can miss the Python-double C_t
        # by one ulp. The last boundary is semantically C_t, so bind it to the
        # actual threshold before the selector searches for its anchor.
        candidates[-1] = candidates.new_tensor(float(used_c))

        raw_empirical_curves = poisson_plugin_from_raw_scales(
            scales,
            candidates,
            expected_batch_size=batch0,
            sampling_probability=probability,
            noise_multiplier=sigma,
            denominator_tolerance=tolerance,
        )

        def exact_raw_empirical(values: torch.Tensor):
            return poisson_plugin_from_raw_scales(
                scales,
                values,
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
                denominator_tolerance=tolerance,
            )

        realized_mass_b0 = float(scales.numel()) / batch0

        def raw_b0_curves(values: torch.Tensor, *, debias_square: bool):
            exact = raw_exact_empirical_b(
                scales,
                values,
                expected_batch_size=batch0,
                noise_multiplier=sigma,
                tolerance=tolerance,
            )
            first = realized_mass_b0 * exact.clipped_mean_empirical_b
            second = (
                realized_mass_b0
                * exact.clipped_second_moment_empirical_b
            )
            mean_square = (
                first.square() - (1.0 - probability) * second / batch0
                if debias_square
                else None
            )
            return poisson_plugin_from_estimated_moments(
                first,
                second,
                exact.candidates,
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
                semantics=(
                    "raw_realized_batch_sum_over_B0_population_plugin:"
                    + (
                        "Poisson_mean_square_debiased"
                        if debias_square
                        else "naive_square"
                    )
                ),
                source_batch_size=int(scales.numel()),
                denominator_tolerance=tolerance,
                first_moment_square=mean_square,
                first_moment_square_semantics=(
                    "sum_over_B0_Ahat_squared_minus_current_Poisson_"
                    "variance_unclamped"
                    if debias_square
                    else "naive_sum_over_B0_Ahat_squared"
                ),
            )

        def exact_raw_b0(values: torch.Tensor):
            return raw_b0_curves(values, debias_square=True)

        def exact_raw_b0_naive(values: torch.Tensor):
            return raw_b0_curves(values, debias_square=False)

        raw_b0_curves_primary = exact_raw_b0(candidates)
        raw_b0_naive_curves = exact_raw_b0_naive(candidates)
        raw_mean = float(scales.detach().to(torch.float64).mean().item())
        raw_empirical_selection = select_ceta_policy(
            raw_empirical_curves,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            descent_sign_reference=raw_mean,
            moment_evaluator=exact_raw_empirical,
        )
        raw_b0_selection = select_ceta_policy(
            raw_b0_curves_primary,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            descent_sign_reference=realized_mass_b0 * raw_mean,
            moment_evaluator=exact_raw_b0,
        )
        raw_b0_naive_selection = select_ceta_policy(
            raw_b0_naive_curves,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            descent_sign_reference=realized_mass_b0 * raw_mean,
            moment_evaluator=exact_raw_b0_naive,
        )

        binned = noiseless_bin_empirical_b(
            scales,
            observation_threshold=used_c,
            num_bins=int(self.args.oracle_ceta_num_bins),
            candidates=candidates,
        )

        def noiseless_curves(
            values: torch.Tensor,
            *,
            normalization_scale: float,
            label: str,
            debias_poisson_square: bool,
        ):
            first, second, _lengths = (
                self._oracle_ceta_piecewise_survival_moments(
                    values,
                    bin_lower=binned.reconstruction.operator.bin_lower,
                    bin_upper=binned.reconstruction.operator.bin_upper,
                    signed_survival=(
                        binned.reconstruction.signed_survival_imbalance
                    ),
                    absolute_survival=(
                        binned.reconstruction.absolute_survival
                    ),
                )
            )
            first = normalization_scale * first
            second = normalization_scale * second
            mean_square = (
                first.square()
                - (1.0 - probability) * second / batch0
                if debias_poisson_square
                else None
            )
            return poisson_plugin_from_estimated_moments(
                first,
                second,
                values,
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
                semantics=label,
                source_batch_size=int(scales.numel()),
                denominator_tolerance=tolerance,
                first_moment_square=mean_square,
                first_moment_square_semantics=(
                    "sum_over_B0_Ahat_squared_minus_current_Poisson_"
                    "variance_unclamped"
                    if debias_poisson_square
                    else "empirical_B_first_moment_squared"
                ),
            )

        noiseless_empirical_curves = noiseless_curves(
            candidates,
            normalization_scale=1.0,
            label="signed_noiseless_K_bin_empirical_B_piecewise_survival",
            debias_poisson_square=False,
        )
        noiseless_b0_curves = noiseless_curves(
            candidates,
            normalization_scale=realized_mass_b0,
            label="signed_noiseless_K_bin_sum_over_B0_piecewise_survival",
            debias_poisson_square=True,
        )
        noiseless_b0_naive_curves = noiseless_curves(
            candidates,
            normalization_scale=realized_mass_b0,
            label=(
                "signed_noiseless_K_bin_sum_over_B0_"
                "piecewise_survival:naive_square"
            ),
            debias_poisson_square=False,
        )
        noiseless_empirical_selection = select_ceta_policy(
            noiseless_empirical_curves,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            moment_evaluator=lambda values: noiseless_curves(
                values,
                normalization_scale=1.0,
                label=(
                    "signed_noiseless_K_bin_empirical_B_"
                    "piecewise_survival"
                ),
                debias_poisson_square=False,
            ),
        )
        noiseless_b0_selection = select_ceta_policy(
            noiseless_b0_curves,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            moment_evaluator=lambda values: noiseless_curves(
                values,
                normalization_scale=realized_mass_b0,
                label=(
                    "signed_noiseless_K_bin_sum_over_B0_"
                    "piecewise_survival"
                ),
                debias_poisson_square=True,
            ),
        )
        noiseless_b0_naive_selection = select_ceta_policy(
            noiseless_b0_naive_curves,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            moment_evaluator=lambda values: noiseless_curves(
                values,
                normalization_scale=realized_mass_b0,
                label=(
                    "signed_noiseless_K_bin_sum_over_B0_"
                    "piecewise_survival:naive_square"
                ),
                debias_poisson_square=False,
            ),
        )

        raw_affine_curves = self._oracle_ceta_curves_from_signed_cdf(
            cdf,
            candidates,
            projected=False,
            expected_batch_size=batch0,
            sampling_probability=probability,
            noise_multiplier=sigma,
            denominator_tolerance=tolerance,
            coordinate_noise_std=float(release.noise_std),
            analytic_debias_raw_affine_square=True,
        )
        raw_affine_selection = select_ceta_policy(
            raw_affine_curves,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            moment_evaluator=lambda values: (
                self._oracle_ceta_curves_from_signed_cdf(
                    cdf,
                    values,
                    projected=False,
                    expected_batch_size=batch0,
                    sampling_probability=probability,
                    noise_multiplier=sigma,
                    denominator_tolerance=tolerance,
                    coordinate_noise_std=float(release.noise_std),
                    analytic_debias_raw_affine_square=True,
                )
            ),
        )
        raw_affine_naive_curves = (
            self._oracle_ceta_curves_from_signed_cdf(
                cdf,
                candidates,
                projected=False,
                expected_batch_size=batch0,
                sampling_probability=probability,
                noise_multiplier=sigma,
                denominator_tolerance=tolerance,
            )
        )
        raw_affine_naive_selection = select_ceta_policy(
            raw_affine_naive_curves,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            moment_evaluator=lambda values: (
                self._oracle_ceta_curves_from_signed_cdf(
                    cdf,
                    values,
                    projected=False,
                    expected_batch_size=batch0,
                    sampling_probability=probability,
                    noise_multiplier=sigma,
                    denominator_tolerance=tolerance,
                )
            ),
        )
        projected_curves = self._oracle_ceta_curves_from_signed_cdf(
            cdf,
            candidates,
            projected=True,
            expected_batch_size=batch0,
            sampling_probability=probability,
            noise_multiplier=sigma,
            denominator_tolerance=tolerance,
        )
        projected_selection = select_ceta_policy(
            projected_curves,
            current_c=used_c,
            current_eta=used_eta,
            config=config,
            scope="visible",
            moment_evaluator=lambda values: (
                self._oracle_ceta_curves_from_signed_cdf(
                    cdf,
                    values,
                    projected=True,
                    expected_batch_size=batch0,
                    sampling_probability=probability,
                    noise_multiplier=sigma,
                    denominator_tolerance=tolerance,
                )
            ),
        )

        # The online factorized oracle and all of its Signed shadows must use
        # exactly the same two-point local action definition.  The legacy
        # selectors above use a future-Poisson objective and are retained for
        # historical comparability; they are not substitutes for this
        # fixed-realized-batch factorized diagnostic.
        factorized_payloads: Dict[str, Dict[str, Any]] = {}
        factorized_decisions: Dict[str, FactorizedDecision] = {}
        if isinstance(
            self._oracle_ceta_controller, FactorizedOracleCetaController
        ):
            factor_config = self._oracle_ceta_controller.factorized_config
            factor_candidates = torch.tensor(
                [used_c / factor_config.c_factor, used_c],
                dtype=torch.float64,
                device=scales.device,
            )

            def fixed_payload(objectives, source: str) -> Dict[str, Any]:
                first = objectives.aggregate_mean_b0.to(torch.float64)
                q_fixed = objectives.q_fixed.to(torch.float64)
                valid = objectives.valid_fixed.to(device="cpu")
                decision = surrogate_factorized_decision(
                    factor_candidates.detach().cpu(),
                    first.detach().cpu(),
                    q_fixed.detach().cpu(),
                    current_c=used_c,
                    current_eta=used_eta,
                    c_factor=factor_config.c_factor,
                    eta_factor=factor_config.eta_factor,
                    valid_mask=valid,
                    deadband=factor_config.deadband,
                    anchor_tolerance=factor_config.anchor_tolerance,
                    source=source,
                )
                factorized_decisions[source] = decision
                return {
                    "objective_scope": "conditional_fixed_realized_minibatch",
                    "moment_units": "sum_over_public_expected_batch_size_B0",
                    "Q_formula": "A(C)^2 + (sigma*C/B0)^2",
                    "candidates": factor_candidates.detach().cpu().tolist(),
                    "aggregate_first_moment_A": first.detach().cpu().tolist(),
                    "aggregate_first_moment_square": (
                        objectives.aggregate_mean_square.detach()
                        .to(torch.float64)
                        .cpu()
                        .tolist()
                    ),
                    "gaussian_noise_variance": (
                        objectives.noise_variance.detach()
                        .to(torch.float64)
                        .cpu()
                        .tolist()
                    ),
                    "Q_fixed": q_fixed.detach().cpu().tolist(),
                    "valid": valid.tolist(),
                    "factorized_decision": decision.as_log_dict(),
                }

            raw_factor_objectives = raw_exact_empirical_b(
                scales.detach().to(torch.float64),
                factor_candidates,
                expected_batch_size=batch0,
                noise_multiplier=sigma,
                tolerance=tolerance,
            ).objectives
            factorized_payloads["raw"] = fixed_payload(
                raw_factor_objectives,
                "raw_exact_fixed_realized_batch_sum_over_B0",
            )

            factor_values = factor_candidates.to(
                device=binned.reconstruction.operator.bin_lower.device,
                dtype=binned.reconstruction.operator.bin_lower.dtype,
            )
            noiseless_first, noiseless_second, _ = (
                self._oracle_ceta_piecewise_survival_moments(
                    factor_values,
                    bin_lower=binned.reconstruction.operator.bin_lower,
                    bin_upper=binned.reconstruction.operator.bin_upper,
                    signed_survival=(
                        binned.reconstruction.signed_survival_imbalance
                    ),
                    absolute_survival=(
                        binned.reconstruction.absolute_survival
                    ),
                )
            )
            noiseless_fixed = objectives_from_fixed_b0_release_moments(
                (realized_mass_b0 * noiseless_first).to(torch.float64),
                (realized_mass_b0 * noiseless_second).to(torch.float64),
                factor_candidates,
                expected_batch_size=batch0,
                noise_multiplier=sigma,
                tolerance=tolerance,
            )
            factorized_payloads["noiseless"] = fixed_payload(
                noiseless_fixed,
                "noiseless_signed_K_bin_fixed_realized_batch_sum_over_B0",
            )

            cdf_values = factor_candidates.to(
                device=cdf.bin_lower.device, dtype=cdf.bin_lower.dtype
            )
            raw_signed_survival = (
                float(cdf.sign_imbalance_raw)
                - cdf.raw_f_plus
                + cdf.raw_f_minus
            )
            raw_absolute_survival = (
                float(cdf.total_mass) - cdf.raw_f_plus - cdf.raw_f_minus
            )
            raw_first, raw_second, raw_lengths = (
                self._oracle_ceta_piecewise_survival_moments(
                    cdf_values,
                    bin_lower=cdf.bin_lower,
                    bin_upper=cdf.bin_upper,
                    signed_survival=raw_signed_survival,
                    absolute_survival=raw_absolute_survival,
                )
            )
            affine_operator = build_raw_linear_moment_operator(
                observation_threshold=used_c,
                num_bins=int(cdf.bin_upper.numel()),
                candidates=cdf.bin_upper,
                coordinate_noise_variance=float(release.noise_std) ** 2,
                total_mass_assumption=float(cdf.total_mass),
            )
            mean_weights = (
                raw_lengths.to(affine_operator.signed_survival_weights)
                @ affine_operator.signed_survival_weights
            )
            derived_variance = (
                float(release.noise_std) ** 2
                * mean_weights.square().sum(dim=1)
            )
            # Match the frozen audit's preregistered positive-part correction.
            raw_affine_square = torch.clamp(
                raw_first.square()
                - derived_variance.to(raw_first),
                min=0.0,
            )
            raw_affine_fixed = objectives_from_fixed_b0_release_moments(
                raw_first.to(torch.float64),
                raw_second.to(torch.float64),
                factor_candidates,
                expected_batch_size=batch0,
                noise_multiplier=sigma,
                mean_square=raw_affine_square.to(torch.float64),
                tolerance=tolerance,
            )
            factorized_payloads["raw_affine"] = fixed_payload(
                raw_affine_fixed,
                "single_actual_noisy_signed_raw_affine_positive_part_fixed_batch",
            )
            factorized_payloads["raw_affine"][
                "first_moment_square_correction"
            ] = {
                "formula": "max(A_hat^2 - Var_Gaussian(A_hat), 0)",
                "derived_gaussian_variance": (
                    derived_variance.detach().to(torch.float64).cpu().tolist()
                ),
                "positive_part_truncation_bias_warning": True,
            }

            projected_first, projected_second, _ = (
                self._oracle_ceta_piecewise_survival_moments(
                    cdf_values,
                    bin_lower=cdf.bin_lower,
                    bin_upper=cdf.bin_upper,
                    signed_survival=cdf.signed_survival_imbalance,
                    absolute_survival=cdf.s_abs,
                )
            )
            projected_fixed = objectives_from_fixed_b0_release_moments(
                projected_first.to(torch.float64),
                projected_second.to(torch.float64),
                factor_candidates,
                expected_batch_size=batch0,
                noise_multiplier=sigma,
                tolerance=tolerance,
            )
            factorized_payloads["projected"] = fixed_payload(
                projected_fixed,
                "single_actual_noisy_signed_PAVA_plugin_fixed_batch_sensitivity",
            )
            factorized_payloads["projected"]["nonlinear_projection_warning"] = (
                "PAVA/plugin square is a sensitivity estimator, not an unbiased "
                "estimate of A(C)^2"
            )

        max_extended_norm = float(
            binned.per_example_extended_norms.max().item()
        )

        def payload(
            curves, selection, factorized: Optional[Mapping[str, Any]] = None
        ) -> Dict[str, Any]:
            result = {
                "curves": curves.as_log_dict(),
                "selection": selection.as_log_dict(),
            }
            if factorized is not None:
                result["factorized_decision"] = factorized
            return result

        payloads = {
            "comparison_grid_semantics": (
                "positive Signed-SlaClip bin boundaries; all C <= C_t"
            ),
            "finite_K_second_moment_semantics": (
                "piecewise-constant survival integrated through partial bins"
            ),
            "normalization_comparison": (
                "primary raw/noiseless comparators use current sum/B0, while "
                "empirical-B variants isolate realized batch-size normalization"
            ),
            "raw_common_visible": payload(
                raw_b0_curves_primary,
                raw_b0_selection,
                factorized_payloads.get("raw"),
            ),
            "raw_common_visible_b0_naive_square": payload(
                raw_b0_naive_curves, raw_b0_naive_selection
            ),
            "raw_common_visible_empirical_b": payload(
                raw_empirical_curves, raw_empirical_selection
            ),
            "signed_noiseless_k_bin": payload(
                noiseless_b0_curves,
                noiseless_b0_selection,
                factorized_payloads.get("noiseless"),
            ),
            "signed_noiseless_k_bin_b0_naive_square": payload(
                noiseless_b0_naive_curves, noiseless_b0_naive_selection
            ),
            "signed_noiseless_k_bin_empirical_b": payload(
                noiseless_empirical_curves, noiseless_empirical_selection
            ),
            "signed_release_raw_affine": payload(
                raw_affine_curves,
                raw_affine_selection,
                factorized_payloads.get("raw_affine"),
            ),
            "signed_release_raw_affine_naive_square": payload(
                raw_affine_naive_curves, raw_affine_naive_selection
            ),
            "signed_release_projected": payload(
                projected_curves,
                projected_selection,
                factorized_payloads.get("projected"),
            ),
            "signed_release_projected_square_warning": (
                "PAVA is nonlinear; projected A_hat squared is a naive "
                "plug-in sensitivity analysis, not an unbiased A^2 estimate"
            ),
            "signed_release_cdf": cdf.as_log_dict(),
            "max_non_private_extended_vector_norm": max_extended_norm,
            "certified_extended_vector_norm_bound": float(used_c),
        }
        return (
            payloads,
            factorized_decisions.get(
                "single_actual_noisy_signed_PAVA_plugin_fixed_batch_sensitivity"
            ),
        )

    def _complete_oracle_ceta_source_step(
        self,
        stacked_grads: torch.Tensor,
        release,
        *,
        learning_rate_used: float,
    ) -> Optional[Dict[str, Any]]:
        """Observe source step ``t`` and install only the pair for ``t+1``."""

        controller = self._oracle_ceta_controller
        if controller is None:
            return None
        if release is None:
            raise RuntimeError("oracle C-eta control requires a Gaussian release")
        source_step = int(self.state.global_step)
        used = controller.control_for_step(source_step)
        if not math.isclose(
            float(release.threshold_used),
            float(used.clipping_threshold),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise RuntimeError("lag-one oracle C was not used by the source release")
        if not math.isclose(
            float(learning_rate_used),
            float(used.learning_rate),
            rel_tol=1e-12,
            abs_tol=1e-18,
        ):
            raise RuntimeError("lag-one oracle eta was not used by the source update")

        if stacked_grads.shape[1] == 0:
            shadows = None
            if self._oracle_ceta_is_release_only_private() and isinstance(
                controller, FactorizedOracleCetaController
            ):
                observation = controller.observe_empty(source_step)
            else:
                observation = controller.observe(
                    source_step,
                    stacked_grads[0].detach(),
                    expected_batch_size=float(
                        self.dp_mechanism.expected_batch_size
                    ),
                    sampling_probability=float(self.args.dp_sample_rate),
                    noise_multiplier=float(self.dp_mechanism.noise_multiplier),
                )
            scales = None
        else:
            if stacked_grads.shape[0] != 1:
                raise RuntimeError("oracle C-eta pilot supports scalar DP-ZO only")
            scales = stacked_grads[0].detach()
            live_source = str(
                getattr(self.args, "oracle_ceta_live_source", "raw")
            )
            if live_source == "signed_release_projected":
                if self._oracle_ceta_is_release_only_private():
                    signed_payload, signed_live_decision = (
                        self._signed_release_only_factorized_decision(
                            release,
                            used_c=float(used.clipping_threshold),
                            used_eta=float(used.learning_rate),
                        )
                    )
                    shadows = None
                else:
                    shadows, signed_live_decision = self._oracle_ceta_signed_shadows(
                        scales,
                        release,
                        used_c=float(used.clipping_threshold),
                        used_eta=float(used.learning_rate),
                    )
                    if signed_live_decision is None:
                        raise RuntimeError("projected Signed live decision is missing")
                    signed_payload = shadows["signed_release_projected"][
                        "factorized_decision"
                    ]
                observation = controller.observe_decision(
                    source_step,
                    signed_live_decision,
                    realized_batch_size=int(scales.numel()),
                    expected_batch_size=float(
                        self.dp_mechanism.expected_batch_size
                    ),
                    sampling_probability=float(self.args.dp_sample_rate),
                    noise_multiplier=float(self.dp_mechanism.noise_multiplier),
                    moment_curves=signed_payload,
                    decision_source=(
                        "single_actual_noisy_signed_PAVA_plugin_fixed_batch_"
                        "sensitivity"
                    ),
                )
            else:
                shadows, _ = self._oracle_ceta_signed_shadows(
                    scales,
                    release,
                    used_c=float(used.clipping_threshold),
                    used_eta=float(used.learning_rate),
                )
                observation = controller.observe(
                    source_step,
                    scales,
                    expected_batch_size=float(
                        self.dp_mechanism.expected_batch_size
                    ),
                    sampling_probability=float(self.args.dp_sample_rate),
                    noise_multiplier=float(self.dp_mechanism.noise_multiplier),
                )

        target = observation.target_control
        if str(self.args.oracle_ceta_mode) != "fixed":
            setter = (
                self.dp_mechanism.set_postprocessed_clip_threshold
                if self._oracle_ceta_is_release_only_private()
                else self.dp_mechanism.set_non_private_oracle_clip_threshold
            )
            setter(float(target.clipping_threshold))
        if not math.isclose(
            float(self.dp_mechanism.clip_threshold),
            float(target.clipping_threshold),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise RuntimeError("oracle C for target step was not installed")

        release_only_private = self._oracle_ceta_is_release_only_private()
        report: Dict[str, Any] = {
            "schema_version": 1,
            "privacy_classification": (
                "DP_RELEASE_ONLY_POSTPROCESSING"
                if release_only_private
                else "OWNER_ONLY_NON_PRIVATE_RAW_SCALE_ORACLE_INVALIDATES_DP_CLAIM"
            ),
            "causal_semantics": (
                "source_step_t_statistics_select_only_target_step_t_plus_1"
            ),
            "selection_policy": str(
                getattr(
                    self.args,
                    "oracle_ceta_selection_policy",
                    "curve_optimum",
                )
            ),
            "live_source": str(
                getattr(self.args, "oracle_ceta_live_source", "raw")
            ),
            "source_step": source_step,
            "target_step": int(target.step),
            "used_control": used.as_log_dict(),
            "target_control": target.as_log_dict(),
            "raw_oracle": None if release_only_private else observation.as_log_dict(),
            "raw_oracle_field_is_live_controller_legacy_alias": (
                str(getattr(self.args, "oracle_ceta_live_source", "raw"))
                != "raw"
            ),
            "live_controller": observation.as_log_dict(),
            "shadows": shadows,
            "next_control_installed": {
                "step": int(target.step),
                "C": float(self.dp_mechanism.clip_threshold),
                "eta": float(target.learning_rate),
            },
            "raw_scales_saved": bool(
                self.args.oracle_ceta_save_raw_scales and scales is not None
            ),
            "uses_unreleased_coefficients_for_decision": not release_only_private,
        }
        if bool(self.args.oracle_ceta_save_raw_scales) and scales is not None:
            report["raw_scales"] = [
                float(value)
                for value in scales.detach().to(torch.float32).cpu().tolist()
            ]
        return report

    @staticmethod
    def _oracle_steps(args) -> Tuple[int, ...]:
        value = str(getattr(args, "oracle_mse_steps", "")).strip()
        if not value:
            return ()
        return tuple(int(item.strip()) for item in value.split(",") if item.strip())

    @staticmethod
    def _signed_oracle_csv_floats(args, name: str) -> Tuple[float, ...]:
        value = str(getattr(args, name, "")).strip()
        if not value:
            return ()
        return tuple(
            float(item.strip()) for item in value.split(",") if item.strip()
        )

    @classmethod
    def _signed_oracle_steps(cls, args, max_steps: int) -> Tuple[int, ...]:
        """Resolve explicit completed-step states and fractional checkpoints."""

        if not bool(getattr(args, "signed_oracle_enabled", False)):
            return ()
        explicit = {
            int(item.strip())
            for item in str(getattr(args, "signed_oracle_steps", "")).split(",")
            if item.strip()
        }
        fractions = cls._signed_oracle_csv_floats(
            args, "signed_oracle_checkpoint_fractions"
        )
        resolved = explicit | {
            min(int(max_steps) - 1, int(math.floor(value * int(max_steps))))
            for value in fractions
        }
        return tuple(sorted(step for step in resolved if 0 <= step < int(max_steps)))

    @classmethod
    def _signed_oracle_should_run(cls, args, state_step: int, max_steps: int) -> bool:
        return int(state_step) in cls._signed_oracle_steps(args, max_steps)

    def _signed_oracle_ensure_resume_checkpoint(
        self, model: nn.Module, trial: Any
    ) -> Optional[Path]:
        """Ensure a resumable Trainer checkpoint exists before a long snapshot.

        The model at ``state.global_step == t`` and the root DP runtime committed
        after mechanism step ``t`` must be checkpointed together before the
        potentially multi-hour, pre-release oracle branch for step ``t + 1``.
        State zero has no prior private release, but is checkpointed as well so
        that a wall-time kill during its oracle branch restarts at the same
        explicit frozen-state boundary.
        """

        state_step = int(self.state.global_step)
        if not bool(getattr(self.args, "should_save", True)):
            raise RuntimeError(
                "signed oracle resumability requires TrainingArguments.should_save"
            )

        run_dir = Path(self._get_output_dir(trial=trial))
        checkpoint_dir = run_dir / f"{PREFIX_CHECKPOINT_DIR}-{state_step}"

        def validate() -> Tuple[bool, str]:
            state_path = checkpoint_dir / TRAINER_STATE_NAME
            if not state_path.is_file():
                return False, f"missing {TRAINER_STATE_NAME}"
            try:
                saved_trainer_state = json.loads(
                    state_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError) as error:
                return False, f"unreadable {TRAINER_STATE_NAME}: {error}"
            saved_step = int(saved_trainer_state.get("global_step", -1))
            if saved_step != state_step:
                raise RuntimeError(
                    "signed oracle checkpoint TrainerState step mismatch: "
                    f"{saved_step} != {state_step} at {checkpoint_dir}"
                )

            model_names = (
                WEIGHTS_NAME,
                WEIGHTS_INDEX_NAME,
                "model.safetensors",
                "model.safetensors.index.json",
            )
            if not any((checkpoint_dir / name).is_file() for name in model_names):
                return False, "missing model weights"
            rng_name = (
                "rng_state.pth"
                if int(self.args.world_size) <= 1
                else f"rng_state_{int(self.args.process_index)}.pth"
            )
            if not (checkpoint_dir / rng_name).is_file():
                return False, f"missing {rng_name}"
            if self.optimizer is not None and not (
                checkpoint_dir / OPTIMIZER_NAME
            ).is_file():
                return False, f"missing {OPTIMIZER_NAME}"
            if self.lr_scheduler is not None and not (
                checkpoint_dir / SCHEDULER_NAME
            ).is_file():
                return False, f"missing {SCHEDULER_NAME}"
            return True, "complete"

        if self.dp_artifacts is None:
            raise RuntimeError(
                "signed oracle resumability requires initialized DP artifacts"
            )
        committed_dp_state = self.dp_artifacts.load_state()
        if state_step > 0 and committed_dp_state is None:
            raise RuntimeError(
                "signed oracle cannot checkpoint a nonzero state without a "
                "committed DP runtime"
            )
        if state_step == 0 and committed_dp_state is not None:
            raise RuntimeError(
                "signed oracle state zero unexpectedly has a committed DP runtime"
            )
        committed_dp_step = (
            None
            if committed_dp_state is None
            else int(committed_dp_state.get("global_step", -1))
        )
        if state_step > 0 and committed_dp_step != state_step:
            raise RuntimeError(
                "signed oracle pre-snapshot DP runtime step mismatch: "
                f"{committed_dp_step} != {state_step}"
            )

        complete, reason = validate() if checkpoint_dir.exists() else (
            False,
            "checkpoint directory absent",
        )
        if not complete:
            logger.info(
                "Creating pre-snapshot resume checkpoint at state %d (%s)",
                state_step,
                reason,
            )
            self._save_checkpoint(model, trial, metrics=None)
            complete, reason = validate()
            if not complete:
                raise RuntimeError(
                    "Trainer checkpoint remained incomplete after save: "
                    f"{checkpoint_dir}: {reason}"
                )
        else:
            logger.info(
                "Preserving validated pre-snapshot resume checkpoint %s",
                checkpoint_dir,
            )
        return checkpoint_dir

    def _signed_oracle_record_skipped_state(
        self, *, state_step: int, reason: str
    ) -> None:
        """Append an owner-only record when a scheduled Poisson batch is empty."""

        output_dir = Path(
            self.args.output_dir
            if self.args.signed_oracle_output_dir is None
            else self.args.signed_oracle_output_dir
        )
        output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        output_dir.chmod(0o700)
        path = output_dir / "signed_oracle_skipped.jsonl"
        payload = json.dumps(
            {
                "schema_version": 1,
                "privacy_classification": "NON_PRIVATE_ORACLE_DIAGNOSTIC",
                "state_step": int(state_step),
                "mechanism_step_evaluated": int(state_step) + 1,
                "reason": str(reason),
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ) + "\n"
        descriptor = os.open(
            str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
        )
        try:
            os.write(descriptor, payload.encode("utf-8"))
        finally:
            os.close(descriptor)
        path.chmod(0o600)

    def _select_oracle_mse_training_threshold(
        self, coefficients: torch.Tensor
    ) -> Dict[str, Any]:
        """Select and install the exact realized-batch oracle threshold.

        This is deliberately NON-PRIVATE. ``coefficients`` is the exact
        ``[1, B]`` scalar DP-ZO query from the current model, Poisson batch and
        already sampled public direction.  The target reference is ordinary
        non-private MeZO, ``sum_i Delta_i / B``.  Candidate DP updates retain
        the implementation's real normalization and noise convention,
        ``sum_i clip_C(Delta_i) / B_0 + N(0, (sigma C/B_0)^2)``.

        The chosen threshold is installed before the caller invokes the real
        mechanism, so this same batch and direction are used for both oracle
        selection and the actual model update.  Since the selection examines
        unreleased per-example values, its accountant is only nominal and the
        resulting trajectory must never be claimed as DP.
        """

        if not bool(getattr(self.args, "oracle_mse_training_controller", False)):
            raise RuntimeError("oracle-MSE training controller is not enabled")
        if self.dp_mechanism is None:
            raise RuntimeError("oracle-MSE training controller requires a mechanism")
        if coefficients.ndim != 2 or coefficients.shape[0] != 1:
            raise ValueError(
                "oracle-MSE training controller requires coefficients with shape [1, B]"
            )
        realized_batch_size = int(coefficients.shape[1])
        if realized_batch_size <= 0:
            raise ValueError(
                "oracle-MSE training threshold is undefined for an empty batch"
            )
        if not bool(torch.isfinite(coefficients).all().item()):
            raise ValueError("oracle-MSE training coefficients must be finite")

        threshold_before = float(self.dp_mechanism.clip_threshold)
        lower, upper = self._oracle_mse_search_bounds(coefficients)
        step_result = realized_batch_oracle_step(
            coefficients,
            expected_batch_size=float(self.dp_mechanism.expected_batch_size),
            noise_multiplier=float(self.dp_mechanism.noise_multiplier),
            c_min=lower,
            c_max=upper,
        )
        oracle = step_result.constrained_optimum
        global_oracle = step_result.global_optimum
        realized_reference = step_result.realized_reference
        self.dp_mechanism.set_non_private_oracle_clip_threshold(oracle.threshold)
        breakdown = oracle.breakdown
        return {
            "privacy_classification": (
                "NON_PRIVATE_DATA_DEPENDENT_THRESHOLD_INVALIDATES_DP_CLAIM"
            ),
            "objective": (
                "conditional_coefficient_MSE_to_unclipped_realized_batch_MeZO"
            ),
            "release_normalization": "sum_clipped_coefficients_divided_by_B0",
            "reference_normalization": "sum_unclipped_coefficients_divided_by_B",
            "noise_variance_formula": "(noise_multiplier*C/B0)^2",
            "realized_batch_size": realized_batch_size,
            "expected_batch_size": float(self.dp_mechanism.expected_batch_size),
            "threshold_before_selection": threshold_before,
            "selected_threshold": float(oracle.threshold),
            "C_before": threshold_before,
            "C_oracle_global": float(global_oracle.threshold),
            "C_oracle_constrained": float(oracle.threshold),
            "C_used": None,
            "global_optimal_threshold": float(global_oracle.threshold),
            "global_clipping_bias_squared": float(
                global_oracle.breakdown.clipping_bias_squared
            ),
            "global_noise_variance": float(
                global_oracle.breakdown.noise_variance
            ),
            "global_total_mse": float(global_oracle.breakdown.total_mse),
            "global_search_lower": float(global_oracle.c_min),
            "global_search_upper": float(global_oracle.c_max),
            "search_lower": float(oracle.c_min),
            "search_upper": float(oracle.c_max),
            "search_interval_count": int(oracle.interval_count),
            "clipping_bias_squared": float(breakdown.clipping_bias_squared),
            "noise_variance": float(breakdown.noise_variance),
            "total_mse": float(breakdown.total_mse),
            "noise_std": float(breakdown.noise_std),
            "realized_mezo_reference_coefficient": float(
                realized_reference.reshape(()).item()
            ),
            "selected_clipped_aggregate_coefficient": float(
                breakdown.clipped_aggregate.reshape(()).item()
            ),
            "empty_batch_fallback": False,
            "accountant_is_privacy_guarantee": False,
            "oracle_override_count": int(
                self.dp_mechanism.non_private_oracle_override_count
            ),
        }

    def _oracle_mse_search_bounds(
        self, coefficients: torch.Tensor
    ) -> Tuple[float, float]:
        """Return the mechanism-compatible exact-oracle search interval.

        This helper is side-effect free.  Both the same-step NON-PRIVATE
        controller and a decoupled fixed-C every-step shadow use it, ensuring
        that diagnostic ``C_MSE`` values have identical search semantics.  In
        particular, invoking it never installs a threshold in the real
        mechanism.
        """

        if self.dp_mechanism is None:
            raise RuntimeError("oracle-MSE search requires a mechanism")
        if coefficients.ndim != 2 or coefficients.shape[0] != 1:
            raise ValueError(
                "oracle-MSE search requires coefficients with shape [1, B]"
            )
        if coefficients.shape[1] <= 0:
            raise ValueError("oracle-MSE search requires a nonempty batch")
        if not bool(torch.isfinite(coefficients).all().item()):
            raise ValueError("oracle-MSE search coefficients must be finite")

        lower = max(
            float(self.args.oracle_mse_c_min),
            float(self.dp_mechanism.c_min),
        )
        observed_upper = float(
            coefficients.detach().to(dtype=torch.float64).abs().max().item()
        )
        configured_upper = (
            float(self.dp_mechanism.c_max)
            if self.args.oracle_mse_c_max is None
            else min(
                float(self.args.oracle_mse_c_max),
                float(self.dp_mechanism.c_max),
            )
        )
        return lower, max(lower, min(observed_upper, configured_upper))

    @staticmethod
    def _oracle_stage_label(state_step: int, max_steps: int) -> str:
        if state_step == 0:
            return "initial"
        if state_step >= max_steps:
            return "final"
        fraction = state_step / max_steps
        if fraction <= 0.2:
            return "early"
        if fraction <= 0.65:
            return "middle"
        return "late"

    @classmethod
    def _oracle_cpu_clone(cls, value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, Mapping):
            return {
                key: cls._oracle_cpu_clone(item) for key, item in value.items()
            }
        if isinstance(value, tuple):
            return tuple(cls._oracle_cpu_clone(item) for item in value)
        if isinstance(value, list):
            return [cls._oracle_cpu_clone(item) for item in value]
        return copy.deepcopy(value)

    @staticmethod
    def _oracle_object_sha256(value: Any) -> str:
        buffer = io.BytesIO()
        torch.save(value, buffer)
        return hashlib.sha256(buffer.getvalue()).hexdigest()

    def _signed_oracle_resume_identity(
        self,
        inputs: Mapping[str, Any],
        coefficients: torch.Tensor,
        random_seeds: Sequence[int],
    ) -> Tuple[Path, Dict[str, Any]]:
        """Build the immutable identity used to reuse a completed snapshot.

        A Signed-oracle snapshot is published before the corresponding real DP
        update.  A preemption in that small interval legitimately resumes from
        the same Trainer checkpoint and re-enters the same pre-release state.
        Reusing the already COMPLETE snapshot is safe only when the frozen
        minibatch, coefficients, direction and every scientific input agree.
        This identity deliberately excludes the Slurm job id, which changes on
        a resume allocation, and includes the immutable run/source identity.
        """

        state_step = int(self.state.global_step)
        output_dir = Path(
            self.args.output_dir
            if self.args.signed_oracle_output_dir is None
            else self.args.signed_oracle_output_dir
        )
        stage = self._oracle_stage_label(state_step, int(self.state.max_steps))
        target = (
            output_dir
            / "oracle_checkpoints"
            / f"state-step-{state_step:06d}-signed-{stage}"
        )

        owner_inputs = self._oracle_cpu_clone(inputs)
        probe_pool = self._signed_oracle_probe_batches()
        surface_count = int(self.args.signed_oracle_eval_num_batches)
        confirmatory_count = int(
            getattr(
                self.args,
                "signed_oracle_confirmatory_eval_num_batches",
                surface_count,
            )
        )
        required_probe_count = surface_count + confirmatory_count
        if len(probe_pool) != required_probe_count:
            raise RuntimeError(
                "signed oracle resume identity requires exactly the configured "
                f"probe pool ({required_probe_count}), found {len(probe_pool)}"
            )
        surface_probes = probe_pool[:surface_count]
        confirmatory_probes = probe_pool[surface_count:]

        seed_digest = hashlib.blake2b(
            f"signed-oracle-v1:{int(self.args.signed_oracle_seed)}:{state_step}".encode(
                "utf-8"
            ),
            digest_size=8,
        ).digest()
        diagnostic_seed = int.from_bytes(seed_digest, "big") & ((1 << 63) - 1)

        config_names = (
            "signed_oracle_steps",
            "signed_oracle_checkpoint_fractions",
            "signed_oracle_c_multipliers",
            "signed_oracle_loss_c_multipliers",
            "signed_oracle_eta_multipliers",
            "signed_oracle_num_noise_repeats",
            "signed_oracle_eval_num_batches",
            "signed_oracle_confirmatory_num_noise_repeats",
            "signed_oracle_confirmatory_eval_num_batches",
            "signed_oracle_confirmatory_seed",
            "signed_oracle_step_mode",
            "signed_oracle_num_bins",
            "signed_oracle_signed_release_repeats",
            "signed_oracle_finite_difference_radii",
            "signed_oracle_use_paired_noise",
            "signed_oracle_use_antithetic_noise",
            "signed_oracle_compute_quadratic_fit",
            "signed_oracle_simulate_noiseless_bins",
            "signed_oracle_simulate_noisy_release",
            "signed_oracle_compute_iid_proxy",
            "signed_oracle_save_raw_scales",
            "signed_oracle_seed",
            "signed_oracle_cdf_projection",
            "signed_oracle_observation_sensitivity_multipliers",
        )
        scientific_config = {
            name: self._signed_oracle_jsonable(getattr(self.args, name, None))
            for name in config_names
        }
        identity = {
            "schema_version": 1,
            "run_id": os.environ.get("DPAGGZO_RUN_ID"),
            "trajectory_id": os.environ.get("DPAGGZO_TRAJECTORY_ID"),
            "source_commit": os.environ.get("DPAGGZO_SOURCE_COMMIT"),
            "source_snapshot_hash": os.environ.get("DPAGGZO_SOURCE_HASH"),
            "state_step": state_step,
            "mechanism_step_evaluated": state_step + 1,
            "model": str(self.args.model_name),
            "task": str(self.args.task_name),
            "method": str(getattr(self.args, "method", "baseline")),
            "num_directions": int(self.args.n),
            "model_and_data_seed": int(getattr(self.args, "seed", 0)),
            "train_set_seed": getattr(self.args, "train_set_seed", None),
            "random_direction_seed": int(self.args.random_direction_seed),
            "sampler_seed": self.args.sampler_seed,
            "dp_noise_seed": getattr(self.args, "dp_noise_seed", None),
            "direction_seeds": [int(seed) for seed in random_seeds],
            "coefficient_shape": list(coefficients.shape),
            "coefficient_sha256": self._oracle_object_sha256(
                coefficients.detach().cpu()
            ),
            "training_minibatch_sha256": self._oracle_object_sha256(owner_inputs),
            "surface_probe_batches_sha256": self._oracle_object_sha256(
                surface_probes
            ),
            "confirmatory_probe_batches_sha256": self._oracle_object_sha256(
                confirmatory_probes
            ),
            "training_clip_threshold": float(self.dp_mechanism.clip_threshold),
            "learning_rate": self._current_mezo_learning_rate(),
            "expected_batch_size": float(self.dp_mechanism.expected_batch_size),
            "noise_multiplier": float(self.dp_mechanism.noise_multiplier),
            "privacy_accountant_steps": int(self.privacy_tracker.steps),
            "target_epsilon": float(getattr(self.args, "dp_epsilon", 0.0)),
            "delta": float(getattr(self.args, "dp_delta", 0.0)),
            "sample_rate": float(getattr(self.args, "dp_sample_rate", 0.0)),
            "zo_eps": float(getattr(self.args, "zo_eps", 0.0)),
            "weight_decay": float(self.args.weight_decay),
            "diagnostic_seed": diagnostic_seed,
            "scientific_config": scientific_config,
        }
        # Round-trip through the strict converter now so equality does not
        # depend on Python, NumPy or tensor scalar subclasses.
        return target, self._signed_oracle_jsonable(identity)

    def _signed_oracle_reuse_completed_snapshot(
        self,
        inputs: Mapping[str, Any],
        coefficients: torch.Tensor,
        random_seeds: Sequence[int],
    ) -> Tuple[Path, Dict[str, Any], bool]:
        """Verify and reuse an identical COMPLETE pre-release snapshot.

        Returns ``(target, expected_identity, reused)``.  Existing incomplete,
        corrupted or non-identical targets are fatal: the diagnostic never
        overwrites them and never silently associates results with a different
        private minibatch.
        """

        target, expected = self._signed_oracle_resume_identity(
            inputs, coefficients, random_seeds
        )
        if not os.path.lexists(target):
            return target, expected, False
        verification = verify_snapshot(target)
        stored = verification["metadata"].get("resume_identity")
        if stored != expected:
            stored = stored if isinstance(stored, Mapping) else {}
            mismatch_keys = sorted(
                key
                for key in set(expected) | set(stored)
                if expected.get(key) != stored.get(key)
            )
            raise RuntimeError(
                "refusing to reuse an existing Signed-oracle snapshot with a "
                "different pre-release identity at "
                f"{target}; mismatched keys={mismatch_keys}"
            )
        logger.info(
            "Reusing verified COMPLETE Signed-oracle snapshot for state %d at %s",
            int(self.state.global_step),
            target,
        )
        return target, expected, True

    @classmethod
    def _signed_oracle_jsonable(cls, value: Any) -> Any:
        """Convert diagnostic dataclasses/tensors to strict finite JSON values."""

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {
                field.name: cls._signed_oracle_jsonable(getattr(value, field.name))
                for field in dataclasses.fields(value)
            }
        if isinstance(value, torch.Tensor):
            detached = value.detach().cpu()
            if detached.ndim == 0:
                return cls._signed_oracle_jsonable(detached.item())
            return cls._signed_oracle_jsonable(detached.tolist())
        if isinstance(value, np.ndarray):
            return cls._signed_oracle_jsonable(value.tolist())
        if isinstance(value, np.generic):
            return cls._signed_oracle_jsonable(value.item())
        if isinstance(value, Mapping):
            return {
                str(key): cls._signed_oracle_jsonable(item)
                for key, item in value.items()
            }
        if isinstance(value, (tuple, list)):
            return [cls._signed_oracle_jsonable(item) for item in value]
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, (str, int, bool)) or value is None:
            return value
        raise TypeError(
            f"unsupported Signed-oracle JSON value: {type(value).__name__}"
        )

    @classmethod
    def _signed_oracle_jsonl(cls, rows: Sequence[Mapping[str, Any]]) -> str:
        rendered = [
            json.dumps(
                cls._signed_oracle_jsonable(dict(row)),
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            for row in rows
        ]
        return "".join(line + "\n" for line in rendered)

    @staticmethod
    def _signed_oracle_spearman(
        left: Sequence[float], right: Sequence[float]
    ) -> Optional[float]:
        """Small dependency-free Spearman correlation with average tie ranks."""

        if len(left) != len(right) or len(left) < 2:
            return None

        def ranks(values):
            order = sorted(range(len(values)), key=lambda index: values[index])
            result = [0.0] * len(values)
            start = 0
            while start < len(order):
                end = start + 1
                while end < len(order) and values[order[end]] == values[order[start]]:
                    end += 1
                rank = ((start + 1) + end) / 2.0
                for position in range(start, end):
                    result[order[position]] = rank
                start = end
            return result

        left_rank = ranks(left)
        right_rank = ranks(right)
        left_mean = math.fsum(left_rank) / len(left_rank)
        right_mean = math.fsum(right_rank) / len(right_rank)
        left_centered = [value - left_mean for value in left_rank]
        right_centered = [value - right_mean for value in right_rank]
        denominator = math.sqrt(
            math.fsum(value * value for value in left_centered)
            * math.fsum(value * value for value in right_centered)
        )
        if denominator == 0.0:
            return None
        return float(
            math.fsum(
                x * y for x, y in zip(left_centered, right_centered)
            )
            / denominator
        )

    @classmethod
    def _oracle_states_equal(cls, left: Any, right: Any) -> bool:
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            return bool(torch.equal(left.detach().cpu(), right.detach().cpu()))
        if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
            return bool(np.array_equal(left, right, equal_nan=True))
        if isinstance(left, np.generic) and isinstance(right, np.generic):
            if bool(left == right):
                return True
            return bool(
                np.issubdtype(type(left), np.inexact)
                and np.issubdtype(type(right), np.inexact)
                and np.isnan(left)
                and np.isnan(right)
            )
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return set(left) == set(right) and all(
                cls._oracle_states_equal(left[key], right[key]) for key in left
            )
        if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
            return len(left) == len(right) and all(
                cls._oracle_states_equal(a, b) for a, b in zip(left, right)
            )
        return left == right

    def _oracle_probe_batches(self) -> List[Dict[str, Any]]:
        if self._oracle_probe_batches_cache is not None:
            return self._oracle_probe_batches_cache
        if self.eval_dataset is None:
            raise RuntimeError("oracle-MSE analysis requires a public probe/eval dataset")

        requested = int(self.args.oracle_mse_probe_batches)
        batches = []
        for batch in self.get_eval_dataloader():
            if not batch:
                continue
            batches.append(self._oracle_cpu_clone(batch))
            if len(batches) == requested:
                break
        if len(batches) != requested:
            raise RuntimeError(
                f"oracle-MSE requested {requested} probe batches but found {len(batches)}"
            )
        self._oracle_probe_batches_cache = batches
        return batches

    def _signed_oracle_probe_batches(self) -> List[Dict[str, Any]]:
        """Return the largest fixed probe prefix needed by signed diagnostics.

        The exhaustive surface consumes the leading
        ``signed_oracle_eval_num_batches`` entries.  Confirmatory selected-pair
        evaluation consumes the following disjoint fixed segment.  Both remain
        deterministic and identical across checkpoints in one trajectory.
        """

        if self._signed_oracle_probe_batches_cache is not None:
            return self._signed_oracle_probe_batches_cache
        if self.eval_dataset is None:
            raise RuntimeError(
                "signed oracle feasibility analysis requires a public probe dataset"
            )
        surface_requested = int(self.args.signed_oracle_eval_num_batches)
        confirmatory_requested = int(
            getattr(
                self.args,
                "signed_oracle_confirmatory_eval_num_batches",
                surface_requested,
            )
        )
        requested = surface_requested + confirmatory_requested
        batches: List[Dict[str, Any]] = []
        for batch in self.get_eval_dataloader():
            if not batch:
                continue
            batches.append(self._oracle_cpu_clone(batch))
            if len(batches) == requested:
                break
        if len(batches) != requested:
            raise RuntimeError(
                f"signed oracle requested {requested} probe batches but found "
                f"{len(batches)}"
            )
        self._signed_oracle_probe_batches_cache = batches
        return batches

    def _oracle_probe_loss_for_batches(
        self,
        model: nn.Module,
        probe_batches: Sequence[Mapping[str, Any]],
    ) -> float:
        """Evaluate mean loss on an explicit cached public-probe subset."""

        total = 0.0
        count = 0
        for cached_batch in probe_batches:
            batch = self._oracle_cpu_clone(cached_batch)
            loss = self.zo_forward(model, batch)
            if not isinstance(loss, torch.Tensor) or not loss.is_floating_point():
                raise RuntimeError("oracle probe loss must be a floating tensor")
            values = loss.detach().float().reshape(-1)
            if values.numel() == 0 or not bool(torch.isfinite(values).all().item()):
                raise RuntimeError("oracle probe loss is empty or non-finite")
            total += float(values.sum().item())
            count += int(values.numel())
        if count == 0:
            raise RuntimeError("oracle probe subset must contain at least one value")
        return total / count

    def _oracle_probe_loss(self, model: nn.Module) -> float:
        return self._oracle_probe_loss_for_batches(
            model,
            self._oracle_probe_batches(),
        )

    def _oracle_every_step_probe_subset(
        self, state_step: int
    ) -> Tuple[List[Dict[str, Any]], List[int]]:
        """Select a deterministic subset of the cached public-probe pool.

        ``rotating`` preserves the original design.  ``fixed_prefix`` evaluates
        the same leading probe batches at every state, so absolute loss values
        form a directly comparable time series rather than interleaved curves.
        All threshold arms and non-DP references within one state always share
        exactly the same selected probe subset.
        """

        pool = self._oracle_probe_batches()
        requested = int(self.args.oracle_mse_every_step_probe_batches)
        if requested <= 0 or requested > len(pool):
            raise RuntimeError(
                "every-step probe subset must be nonempty and no larger than "
                "the cached oracle_mse_probe_batches pool"
            )
        policy = str(
            getattr(self.args, "oracle_mse_every_step_probe_policy", "rotating")
        )
        if policy == "fixed_prefix":
            indices = list(range(requested))
        elif policy == "rotating":
            start = int(state_step) % len(pool)
            indices = [(start + offset) % len(pool) for offset in range(requested)]
        else:
            raise RuntimeError(
                "oracle_mse_every_step_probe_policy must be rotating or fixed_prefix"
            )
        return [pool[index] for index in indices], indices

    def _oracle_every_step_writer_instance(self) -> EveryStepShadowWriter:
        writer = getattr(self, "_oracle_every_step_writer", None)
        if writer is None:
            writer = EveryStepShadowWriter(Path(self.args.output_dir))
            self._oracle_every_step_writer = writer
        return writer

    def _oracle_mse_comparison_grid(
        self, *, every_step: bool = False
    ) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """Return validated relative arms and absolute-C anchors."""

        def values(name: str) -> Tuple[float, ...]:
            default = (
                "0.25,0.5,1,1.5,2"
                if name == "oracle_mse_comparison_multipliers"
                else ""
            )
            raw = str(getattr(self.args, name, default))
            return tuple(
                float(token.strip())
                for token in raw.split(",")
                if token.strip()
            )

        shared = (
            values("oracle_mse_comparison_multipliers"),
            values("oracle_mse_absolute_thresholds"),
        )
        if not every_step:
            return shared
        every_multipliers = values(
            "oracle_mse_every_step_comparison_multipliers"
        )
        if not every_multipliers:
            return shared
        return (
            every_multipliers,
            values("oracle_mse_every_step_absolute_thresholds"),
        )

    @staticmethod
    def _oracle_capture_global_rng() -> Dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.random.get_rng_state().clone(),
            "torch_cuda": (
                [state.clone() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else None
            ),
        }

    @staticmethod
    def _oracle_restore_global_rng(state: Mapping[str, Any]) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.random.set_rng_state(state["torch_cpu"])
        if state["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all(state["torch_cuda"])

    def _signed_oracle_capture_guard_state(self, model: nn.Module) -> Dict[str, Any]:
        """Capture every mutable state surface relevant to an oracle branch.

        The Signed-SlaClip feasibility experiment is an analysis-only fork of
        the current step.  It is not allowed to advance the live model,
        optimizer, scheduler, scaler, trainer, mechanism, accountant, or RNG
        streams.  Direction tensors remain seed-generated; only ordinary model
        state and the small optimizer metadata are cloned here.
        """

        named_parameters = list(self.named_parameters_to_optim)
        return {
            "named_parameters": named_parameters,
            "parameters": [
                parameter.detach().clone(memory_format=torch.preserve_format)
                for _name, parameter in named_parameters
            ],
            "gradients": [
                None
                if parameter.grad is None
                else parameter.grad.detach().clone(
                    memory_format=torch.preserve_format
                )
                for _name, parameter in named_parameters
            ],
            "named_buffers": list(model.named_buffers()),
            "buffers": [
                buffer.detach().clone(memory_format=torch.preserve_format)
                for _name, buffer in model.named_buffers()
            ],
            "optimizer": (
                None
                if self.optimizer is None
                else copy.deepcopy(self.optimizer.state_dict())
            ),
            "scheduler": (
                None
                if self.lr_scheduler is None
                else copy.deepcopy(self.lr_scheduler.state_dict())
            ),
            "scaler": (
                None
                if getattr(self, "scaler", None) is None
                else copy.deepcopy(self.scaler.state_dict())
            ),
            "trainer_state": copy.deepcopy(self.state.__dict__),
            "trainer_control": copy.deepcopy(self.control.__dict__),
            "model_training": bool(model.training),
            "module_training_modes": [
                (module, bool(module.training)) for module in model.modules()
            ],
            "global_rng": self._oracle_capture_global_rng(),
            "mechanism": (
                None
                if self.dp_mechanism is None
                else copy.deepcopy(self.dp_mechanism.state_dict())
            ),
            "privacy": (
                None
                if self.privacy_tracker is None
                else copy.deepcopy(self.privacy_tracker.state_dict())
            ),
            "oracle_ceta_controller": (
                None
                if getattr(self, "_oracle_ceta_controller", None) is None
                else copy.deepcopy(
                    self._oracle_ceta_controller.state_dict()
                )
            ),
        }

    def _signed_oracle_restore_guard_state(
        self, model: nn.Module, frozen: Mapping[str, Any]
    ) -> None:
        """Restore a state captured by `_signed_oracle_capture_guard_state`."""

        self._oracle_restore_parameters(
            frozen["named_parameters"], frozen["parameters"]
        )
        with torch.no_grad():
            for (_name, parameter), gradient in zip(
                frozen["named_parameters"], frozen["gradients"]
            ):
                if gradient is None:
                    parameter.grad = None
                elif parameter.grad is None:
                    parameter.grad = gradient.detach().clone()
                else:
                    parameter.grad.copy_(gradient)
            for (_name, buffer), saved in zip(
                frozen["named_buffers"], frozen["buffers"]
            ):
                buffer.copy_(saved)
        if self.optimizer is not None and frozen["optimizer"] is not None:
            self.optimizer.load_state_dict(copy.deepcopy(frozen["optimizer"]))
        if self.lr_scheduler is not None and frozen["scheduler"] is not None:
            self.lr_scheduler.load_state_dict(copy.deepcopy(frozen["scheduler"]))
        if getattr(self, "scaler", None) is not None and frozen["scaler"] is not None:
            self.scaler.load_state_dict(copy.deepcopy(frozen["scaler"]))
        self.state.__dict__.clear()
        self.state.__dict__.update(copy.deepcopy(frozen["trainer_state"]))
        self.control.__dict__.clear()
        self.control.__dict__.update(copy.deepcopy(frozen["trainer_control"]))
        for module, training in frozen["module_training_modes"]:
            module.training = bool(training)
        if self.dp_mechanism is not None and frozen["mechanism"] is not None:
            self.dp_mechanism.load_state_dict(copy.deepcopy(frozen["mechanism"]))
        if self.privacy_tracker is not None and frozen["privacy"] is not None:
            # Loading is normally a no-op in this diagnostic.  Keeping the
            # restore explicit makes exception paths safe if a future callback
            # accidentally touches the accountant.
            if not self._oracle_states_equal(
                self.privacy_tracker.state_dict(), frozen["privacy"]
            ):
                self.privacy_tracker.load_state_dict(
                    copy.deepcopy(frozen["privacy"])
                )
        if (
            getattr(self, "_oracle_ceta_controller", None) is not None
            and frozen["oracle_ceta_controller"] is not None
            and not self._oracle_states_equal(
                self._oracle_ceta_controller.state_dict(),
                frozen["oracle_ceta_controller"],
            )
        ):
            self._oracle_ceta_controller.load_state_dict(
                copy.deepcopy(frozen["oracle_ceta_controller"])
            )
        self._oracle_restore_global_rng(frozen["global_rng"])

    def _signed_oracle_guard_audit(
        self, model: nn.Module, frozen: Mapping[str, Any]
    ) -> Dict[str, bool]:
        """Return a strict post-restore equality audit for the live trajectory."""

        checks = {
            "parameters_unchanged": all(
                torch.equal(parameter.detach(), saved)
                for (_name, parameter), saved in zip(
                    frozen["named_parameters"], frozen["parameters"]
                )
            ),
            "buffers_unchanged": all(
                torch.equal(buffer.detach(), saved)
                for (_name, buffer), saved in zip(
                    frozen["named_buffers"], frozen["buffers"]
                )
            ),
            "gradients_unchanged": all(
                (parameter.grad is None and saved is None)
                or (
                    parameter.grad is not None
                    and saved is not None
                    and torch.equal(parameter.grad.detach(), saved)
                )
                for (_name, parameter), saved in zip(
                    frozen["named_parameters"], frozen["gradients"]
                )
            ),
            "optimizer_unchanged": (
                frozen["optimizer"] is None
                or self._oracle_states_equal(
                    self.optimizer.state_dict(), frozen["optimizer"]
                )
            ),
            "scheduler_unchanged": (
                frozen["scheduler"] is None
                or self._oracle_states_equal(
                    self.lr_scheduler.state_dict(), frozen["scheduler"]
                )
            ),
            "scaler_unchanged": (
                frozen["scaler"] is None
                or self._oracle_states_equal(
                    self.scaler.state_dict(), frozen["scaler"]
                )
            ),
            "trainer_state_unchanged": self._oracle_states_equal(
                self.state.__dict__, frozen["trainer_state"]
            ),
            "trainer_control_unchanged": self._oracle_states_equal(
                self.control.__dict__, frozen["trainer_control"]
            ),
            "model_mode_unchanged": all(
                bool(module.training) == bool(training)
                for module, training in frozen["module_training_modes"]
            ),
            "mechanism_unchanged": (
                frozen["mechanism"] is None
                or self._oracle_states_equal(
                    self.dp_mechanism.state_dict(), frozen["mechanism"]
                )
            ),
            "accountant_unchanged": (
                frozen["privacy"] is None
                or self._oracle_states_equal(
                    self.privacy_tracker.state_dict(), frozen["privacy"]
                )
            ),
            "oracle_ceta_controller_unchanged": (
                frozen["oracle_ceta_controller"] is None
                or self._oracle_states_equal(
                    self._oracle_ceta_controller.state_dict(),
                    frozen["oracle_ceta_controller"],
                )
            ),
            "global_rng_unchanged": self._oracle_states_equal(
                self._oracle_capture_global_rng(), frozen["global_rng"]
            ),
        }
        return checks

    def _signed_oracle_threshold_grids(
        self, observation_threshold: float
    ) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """Return cheap raw-moment and reconstructible K-bin grids.

        This grid intentionally includes every positive K-bin boundary.  It is
        not the model-based loss grid; keeping those two grids separate is what
        makes a K=40 multi-state study computationally feasible.
        """

        clip = float(observation_threshold)
        bins = int(self.args.signed_oracle_num_bins)
        multipliers = self._signed_oracle_csv_floats(
            self.args, "signed_oracle_c_multipliers"
        )
        loss_multipliers = self._signed_oracle_csv_floats(
            self.args,
            (
                "signed_oracle_loss_c_multipliers"
                if hasattr(self.args, "signed_oracle_loss_c_multipliers")
                else "signed_oracle_c_multipliers"
            ),
        )
        boundaries = tuple(clip * index / bins for index in range(1, bins + 1))
        # Raw moments also cover every sparse loss candidate so correlations do
        # not rely on interpolation. Exact de-duplication is scale-stabilized.
        # Put sparse loss values last so a near-identical bin-boundary spelling
        # resolves to the exact float key emitted by the loss surface.
        values = (
            list(boundaries)
            + [clip * multiplier for multiplier in multipliers]
            + [clip * multiplier for multiplier in loss_multipliers]
        )
        scale = max(1.0, abs(clip))
        unique: Dict[int, float] = {}
        for value in values:
            key = int(round(value / scale * 10**14))
            unique[key] = float(value)
        full = tuple(sorted(unique.values()))
        return full, boundaries

    def _signed_oracle_loss_thresholds(
        self, observation_threshold: float
    ) -> Tuple[float, ...]:
        """Return only the sparse thresholds that incur model loss branches."""

        name = (
            "signed_oracle_loss_c_multipliers"
            if hasattr(self.args, "signed_oracle_loss_c_multipliers")
            else "signed_oracle_c_multipliers"
        )
        multipliers = self._signed_oracle_csv_floats(self.args, name)
        return tuple(float(observation_threshold) * value for value in multipliers)

    def _signed_oracle_learning_rates(self, anchor_learning_rate: float) -> Tuple[float, ...]:
        multipliers = self._signed_oracle_csv_floats(
            self.args, "signed_oracle_eta_multipliers"
        )
        return tuple(float(anchor_learning_rate) * value for value in multipliers)

    def _signed_oracle_restore_branch_state(
        self, model: nn.Module, frozen: Mapping[str, Any]
    ) -> None:
        """Cheap per-branch restore; full optimizer/runtime restore occurs outside."""

        self._oracle_restore_parameters(
            frozen["named_parameters"], frozen["parameters"]
        )
        with torch.no_grad():
            for (_name, buffer), saved in zip(
                frozen["named_buffers"], frozen["buffers"]
            ):
                buffer.copy_(saved)
            for (_name, parameter), gradient in zip(
                frozen["named_parameters"], frozen["gradients"]
            ):
                if gradient is None:
                    parameter.grad = None
                elif parameter.grad is None:
                    parameter.grad = gradient.detach().clone()
                else:
                    parameter.grad.copy_(gradient)
        for module, training in frozen["module_training_modes"]:
            module.training = bool(training)
        self._oracle_restore_global_rng(frozen["global_rng"])

    def _signed_oracle_projected_moments(
        self,
        releases: torch.Tensor,
        *,
        observation_threshold: float,
        num_bins: int,
        total_mass: float,
        project: bool,
    ) -> Dict[str, Any]:
        """PAVA/plugin moment curves for fixed-B0 joint releases.

        This loop is over diagnostic Gaussian repeats, never over examples.
        Raw affine moments and their analytic covariance are computed by
        :mod:`signed_oracle_feasibility`; values returned here are explicitly
        nonlinear plugin estimates and carry no unbiasedness claim.
        """

        if releases.ndim != 2 or releases.shape[1] != 1 + 2 * num_bins:
            raise ValueError("signed joint releases must have shape [R, 1+2K]")
        lambda_t = float(observation_threshold) / math.sqrt(num_bins)
        width = float(observation_threshold) / num_bins
        dtype = releases.dtype
        device = releases.device
        midpoint = (
            torch.arange(num_bins, dtype=dtype, device=device) + 0.5
        ) * width
        lower = torch.arange(num_bins, dtype=dtype, device=device) * width
        upper = lower + width
        means = []
        second_mid = []
        second_lower = []
        second_upper = []
        cdf_logs = []
        for release in releases:
            reconstruction = reconstruct_signed_cdf(
                release[0],
                release[1 : 1 + num_bins] / lambda_t,
                release[1 + num_bins :] / lambda_t,
                float(observation_threshold),
                project=bool(project),
                total_mass=float(total_mass),
            )
            means.append(torch.cumsum(reconstruction.signed_survival_imbalance * width, 0))
            second_mid.append(
                torch.cumsum(2.0 * width * midpoint * reconstruction.s_abs, 0)
            )
            second_lower.append(
                torch.cumsum(2.0 * width * lower * reconstruction.s_abs, 0)
            )
            second_upper.append(
                torch.cumsum(2.0 * width * upper * reconstruction.s_abs, 0)
            )
            cdf_logs.append(reconstruction.as_log_dict())
        return {
            "clipped_first_moment": torch.stack(means, dim=0),
            "clipped_second_moment_midpoint": torch.stack(second_mid, dim=0),
            "clipped_second_moment_bin_endpoint_lower": torch.stack(
                second_lower, dim=0
            ),
            "clipped_second_moment_bin_endpoint_upper": torch.stack(
                second_upper, dim=0
            ),
            "cdf_repeats": cdf_logs,
            "projection_applied": bool(project),
            "statistical_claim": (
                "nonlinear PAVA/plugin estimator; no analytic unbiasedness or "
                "raw-linear covariance claim"
            ),
        }

    def _signed_oracle_loss_surface_reports(
        self,
        model: nn.Module,
        *,
        coefficients: torch.Tensor,
        random_seeds: Sequence[int],
        frozen: Mapping[str, Any],
        frozen_train_batches: Sequence[Mapping[str, Any]],
        probe_batches: Sequence[Mapping[str, Any]],
        thresholds: Sequence[float],
        learning_rates: Sequence[float],
        noise_seed: int,
    ) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
        """Run train/probe C-by-eta surfaces from one immutable state."""

        configured_mode = str(self.args.signed_oracle_step_mode)
        step_modes = (
            ("plain_directional_step", "native_optimizer_step")
            if configured_mode == "both"
            else (configured_mode,)
        )
        objectives = {
            "frozen_train_minibatch": frozen_train_batches,
            "fixed_public_probe": probe_batches,
        }
        total_draws = int(self.args.signed_oracle_num_noise_repeats)
        antithetic = bool(self.args.signed_oracle_use_antithetic_noise)
        paired = bool(self.args.signed_oracle_use_paired_noise)
        reports: Dict[str, Any] = {}
        tensors: Dict[str, torch.Tensor] = {}

        for objective_name, batches in objectives.items():
            reports[objective_name] = {}
            self._signed_oracle_restore_branch_state(model, frozen)
            loss_before = self._oracle_probe_loss_for_batches(model, batches)
            self._signed_oracle_restore_branch_state(model, frozen)

            for step_mode in step_modes:
                apply_decay = step_mode == "native_optimizer_step"

                def branch_loss(update, learning_rate, _context):
                    self._signed_oracle_restore_branch_state(model, frozen)
                    try:
                        self._oracle_apply_update(
                            update,
                            random_seeds,
                            float(learning_rate),
                            apply_weight_decay=apply_decay,
                        )
                        return self._oracle_probe_loss_for_batches(model, batches)
                    finally:
                        self._signed_oracle_restore_branch_state(model, frozen)

                surface = run_c_eta_loss_surface(
                    coefficients,
                    thresholds,
                    learning_rates,
                    expected_batch_size=float(
                        self.dp_mechanism.expected_batch_size
                    ),
                    noise_multiplier=float(self.dp_mechanism.noise_multiplier),
                    num_noise_repeats=total_draws,
                    noise_seed=int(noise_seed),
                    loss_callback=branch_loss,
                    antithetic=antithetic,
                    use_paired_noise=paired,
                    emulate_mechanism_dtype=True,
                    step_mode=step_mode,
                    objective_name=objective_name,
                    objective_context={
                        "state_step": int(self.state.global_step),
                        "probe_batches_sha256": self._oracle_object_sha256(batches),
                    },
                    loss_before=loss_before,
                    nonprivate_reference="realized_batch_size",
                )
                reports[objective_name][step_mode] = dict(surface.report)
                tensors[
                    f"analysis/surface_noises_{objective_name}_{step_mode}.pt"
                ] = surface.standard_noises.detach().cpu()
        self._signed_oracle_restore_branch_state(model, frozen)
        return reports, tensors

    def _signed_oracle_selected_pair_report(
        self,
        model: nn.Module,
        *,
        coefficients: torch.Tensor,
        random_seeds: Sequence[int],
        frozen: Mapping[str, Any],
        probe_batches: Sequence[Mapping[str, Any]],
        named_pairs: Mapping[str, Tuple[float, float]],
        noise_seed: int,
        step_mode: str,
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        """Evaluate selected policy pairs on a disjoint confirmatory stream."""

        self._signed_oracle_restore_branch_state(model, frozen)
        loss_before = self._oracle_probe_loss_for_batches(model, probe_batches)
        self._signed_oracle_restore_branch_state(model, frozen)
        apply_decay = step_mode == "native_optimizer_step"

        def branch_loss(update, learning_rate, _context):
            self._signed_oracle_restore_branch_state(model, frozen)
            try:
                self._oracle_apply_update(
                    update,
                    random_seeds,
                    float(learning_rate),
                    apply_weight_decay=apply_decay,
                )
                return self._oracle_probe_loss_for_batches(model, probe_batches)
            finally:
                self._signed_oracle_restore_branch_state(model, frozen)

        result = run_selected_c_eta_pairs(
            coefficients,
            named_pairs,
            expected_batch_size=float(self.dp_mechanism.expected_batch_size),
            noise_multiplier=float(self.dp_mechanism.noise_multiplier),
            num_noise_repeats=int(
                getattr(
                    self.args,
                    "signed_oracle_confirmatory_num_noise_repeats",
                    self.args.signed_oracle_num_noise_repeats,
                )
            ),
            noise_seed=int(noise_seed),
            loss_callback=branch_loss,
            use_paired_noise=bool(self.args.signed_oracle_use_paired_noise),
            antithetic=bool(self.args.signed_oracle_use_antithetic_noise),
            emulate_mechanism_dtype=True,
            step_mode=step_mode,
            objective_name="confirmatory_fixed_public_probe",
            objective_context={
                "state_step": int(self.state.global_step),
                "purpose": "independent_confirmatory_selected_policy_pair_evaluation",
                "probe_batches_sha256": self._oracle_object_sha256(probe_batches),
                "selection_and_confirmation_noise_streams_disjoint": True,
            },
            loss_before=loss_before,
            nonprivate_reference="realized_batch_size",
        )
        self._signed_oracle_restore_branch_state(model, frozen)
        return dict(result.report), result.standard_noises.detach().cpu()

    def _signed_oracle_direction_geometry(
        self,
        model: nn.Module,
        *,
        random_seeds: Sequence[int],
        frozen: Mapping[str, Any],
        frozen_train_batches: Sequence[Mapping[str, Any]],
        probe_batches: Sequence[Mapping[str, Any]],
        plain_surface_reports: Mapping[str, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Estimate directional derivatives/curvature and fit observed paths."""

        radii = self._signed_oracle_csv_floats(
            self.args, "signed_oracle_finite_difference_radii"
        )
        objectives = {
            "frozen_train_minibatch": frozen_train_batches,
            "fixed_public_probe": probe_batches,
        }
        reports: Dict[str, Any] = {}
        for objective_name, batches in objectives.items():
            self._signed_oracle_restore_branch_state(model, frozen)
            center_loss = self._oracle_probe_loss_for_batches(model, batches)

            def directional_loss(displacement, _context):
                self._signed_oracle_restore_branch_state(model, frozen)
                try:
                    self._oracle_apply_update(
                        torch.ones(1, dtype=torch.float64, device=self.args.device),
                        random_seeds,
                        float(displacement),
                        apply_weight_decay=False,
                    )
                    return self._oracle_probe_loss_for_batches(model, batches)
                finally:
                    self._signed_oracle_restore_branch_state(model, frozen)

            finite_difference = directional_finite_differences(
                directional_loss,
                radii,
                step_mode="plain_directional_step",
                objective_name=objective_name,
                objective_context={
                    "state_step": int(self.state.global_step),
                    "path": "psi(a)=L(theta-a*z)",
                },
                center_loss=center_loss,
            )
            surface_report = plain_surface_reports[objective_name][
                "plain_directional_step"
            ]
            valid_rows = [
                row
                for row in surface_report["draw_rows"]
                if row.get("valid") and row.get("loss_after") is not None
            ]
            displacements = [
                float(row["learning_rate"]) * float(row["noisy_scale"])
                for row in valid_rows
            ]
            observed_losses = [float(row["loss_after"]) for row in valid_rows]
            # Include the exact centre once; repeated noisy displacements remain
            # legitimate weighted observations of the same directional path.
            displacements.append(0.0)
            observed_losses.append(float(center_loss))
            fit = fit_directional_quadratic(displacements, observed_losses)
            reports[objective_name] = {
                "finite_difference": dict(finite_difference.report),
                "quadratic_fit": fit.as_report(),
                "fit_source": (
                    "valid plain-directional Cxeta noisy branches plus frozen centre"
                ),
                "fit_displacement_count": len(displacements),
            }
        self._signed_oracle_restore_branch_state(model, frozen)
        return reports

    @staticmethod
    def _oracle_restore_parameters(
        named_parameters: Sequence[Tuple[str, nn.Parameter]],
        frozen_parameters: Sequence[torch.Tensor],
    ) -> None:
        with torch.no_grad():
            for (_, parameter), frozen in zip(named_parameters, frozen_parameters):
                parameter.data.copy_(frozen)

    def _oracle_apply_update(
        self,
        coefficient_update: torch.Tensor,
        random_seeds: Sequence[int],
        learning_rate: float,
        *,
        apply_weight_decay: bool = True,
    ) -> None:
        if coefficient_update.ndim != 1 or coefficient_update.shape[0] != len(random_seeds):
            raise ValueError("oracle coefficient update/direction shape mismatch")
        # The real mechanism emits float32 for the fp16 OPT coefficient path.
        update = coefficient_update.detach().to(
            device=self.args.device, dtype=torch.float32
        )
        with torch.no_grad():
            for direction_index, random_seed in enumerate(random_seeds):
                scalar = learning_rate * update[direction_index]
                torch.manual_seed(int(random_seed))
                for _name, parameter in self.named_parameters_to_optim:
                    direction = torch.normal(
                        mean=0,
                        std=1,
                        size=parameter.data.size(),
                        device=parameter.data.device,
                        dtype=parameter.data.dtype,
                    )
                    parameter.data.sub_(scalar * direction)
                    del direction

            if apply_weight_decay:
                self._oracle_apply_weight_decay(learning_rate)

    def _oracle_apply_weight_decay(self, learning_rate: float) -> None:
        """Replay only the decoupled weight-decay part of one training step."""

        if not self.args.weight_decay:
            return
        decay = 1.0 - learning_rate * float(self.args.weight_decay)
        with torch.no_grad():
            for name, parameter in self.named_parameters_to_optim:
                normalized_name = name.lower().replace("_", "")
                if "bias" not in normalized_name and "layernorm" not in normalized_name:
                    parameter.data.mul_(decay)

    def _oracle_direction_weighted_error(
        self,
        coefficient_error: torch.Tensor,
        random_seeds: Sequence[int],
    ) -> float:
        """Return ``sum_param ||Z delta||^2`` for the actual fixed directions.

        The release and reference have already been independently downcast by
        :mod:`dp_aggzo.oracle_shadow`; this method repeats that float32 contract
        defensively.  Local per-seed generators reproduce ``torch.manual_seed``
        without advancing the real training RNG.  One float32 accumulator is
        held per parameter tensor, avoiding a full-model direction matrix.
        """

        if coefficient_error.ndim != 1 or coefficient_error.shape[0] != len(
            random_seeds
        ):
            raise ValueError("oracle coefficient error/direction shape mismatch")
        downcast = coefficient_error.detach().to(
            device=self.args.device, dtype=torch.float32
        )
        if not bool(torch.isfinite(downcast).all().item()):
            raise ValueError("oracle coefficient error must be finite")
        coefficient_values = [
            float(value) for value in downcast.detach().cpu().tolist()
        ]
        generators_by_device: Dict[str, List[torch.Generator]] = {}
        squared_norm = 0.0
        with torch.no_grad():
            for _name, parameter in self.named_parameters_to_optim:
                device_key = str(parameter.data.device)
                if device_key not in generators_by_device:
                    generators = []
                    for random_seed in random_seeds:
                        generator = torch.Generator(device=parameter.data.device)
                        generator.manual_seed(int(random_seed))
                        generators.append(generator)
                    generators_by_device[device_key] = generators

                accumulator = torch.zeros_like(
                    parameter.data, dtype=torch.float32, memory_format=torch.preserve_format
                )
                for scalar, generator in zip(
                    coefficient_values, generators_by_device[device_key]
                ):
                    # Generate even for scalar==0 so each seed remains aligned
                    # with the parameter order used by the real update path.
                    direction = torch.normal(
                        mean=0,
                        std=1,
                        size=parameter.data.size(),
                        generator=generator,
                        device=parameter.data.device,
                        dtype=parameter.data.dtype,
                    )
                    accumulator.add_(direction, alpha=scalar)
                    del direction
                squared_norm += float(
                    accumulator.square().sum(dtype=torch.float64).item()
                )
                del accumulator
        if not math.isfinite(squared_norm):
            raise RuntimeError("direction-weighted parameter error is non-finite")
        return squared_norm

    def _run_oracle_mse_every_step_shadow(
        self,
        model: nn.Module,
        coefficients: torch.Tensor,
        random_seeds: Sequence[int],
        controller_step: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run the configurable multi-arm shadow at one pre-release state.

        If the real NON-PRIVATE controller is enabled, it has already installed
        its same-step threshold when this method is called.  Otherwise the
        actual mechanism threshold is left untouched and ``C_MSE`` is a pure
        diagnostic.  This method independently recomputes the exact
        realized-batch oracle through
        :func:`run_shadow_loss_experiment`, uses a domain-separated local
        antithetic-noise stream, and evaluates the configured deterministic
        subset of cached public probes.  Model parameters, global RNG streams,
        the real mechanism, the accountant, and ``TrainerState.global_step``
        are restored exactly before returning.
        """

        state_step = int(self.state.global_step)
        if coefficients.ndim != 2 or coefficients.shape[0] != 1:
            raise ValueError("every-step oracle shadow requires K=1 coefficients")
        if coefficients.shape[1] == 0:
            raise ValueError("every-step oracle shadow is undefined for an empty batch")
        if self.dp_mechanism is None or self.privacy_tracker is None:
            raise RuntimeError("every-step oracle shadow requires the private runtime")

        global_step_before = state_step
        privacy_steps_before = int(self.privacy_tracker.steps)
        mechanism_state_before = copy.deepcopy(self.dp_mechanism.state_dict())
        global_rng_before = self._oracle_capture_global_rng()
        model_was_training = bool(model.training)
        named_parameters = list(self.named_parameters_to_optim)
        frozen_parameters = [
            parameter.detach().clone(memory_format=torch.preserve_format)
            for _name, parameter in named_parameters
        ]
        probe_batches, probe_indices = self._oracle_every_step_probe_subset(state_step)
        probe_batches_sha256 = self._oracle_object_sha256(probe_batches)
        probe_policy = str(
            getattr(self.args, "oracle_mse_every_step_probe_policy", "rotating")
        )
        learning_rate = self._current_mezo_learning_rate()
        seed_domain = "oracle-mse-every-step-antithetic-v1"
        seed_digest = hashlib.blake2b(
            (
                f"{seed_domain}:{int(self.args.oracle_mse_seed)}:"
                f"state:{state_step}"
            ).encode("utf-8"),
            digest_size=8,
        ).digest()
        noise_seed = int.from_bytes(seed_digest, "big") & ((1 << 63) - 1)
        reference_call_index = 0
        decay_only_call_count = 0

        def evaluate_update(
            update: torch.Tensor,
            *,
            apply_direction_update: bool,
            apply_weight_decay: bool,
        ) -> float:
            self._oracle_restore_parameters(named_parameters, frozen_parameters)
            try:
                if apply_direction_update:
                    self._oracle_apply_update(
                        update,
                        random_seeds,
                        learning_rate,
                        apply_weight_decay=apply_weight_decay,
                    )
                elif apply_weight_decay:
                    self._oracle_apply_weight_decay(learning_rate)
                return self._oracle_probe_loss_for_batches(model, probe_batches)
            finally:
                self._oracle_restore_parameters(named_parameters, frozen_parameters)
                model.train(model_was_training)

        def branch_loss(update: torch.Tensor) -> float:
            return evaluate_update(
                update,
                apply_direction_update=True,
                apply_weight_decay=True,
            )

        def reference_loss(update: torch.Tensor) -> float:
            nonlocal reference_call_index
            apply_direction_update = reference_call_index != 0
            reference_call_index += 1
            return evaluate_update(
                update,
                apply_direction_update=apply_direction_update,
                apply_weight_decay=apply_direction_update,
            )

        def decay_only_loss(_update: torch.Tensor) -> float:
            nonlocal decay_only_call_count
            decay_only_call_count += 1
            return evaluate_update(
                torch.zeros(1, dtype=torch.float64, device=coefficients.device),
                apply_direction_update=False,
                apply_weight_decay=True,
            )

        search_lower, search_upper = (
            self._oracle_mse_search_bounds(coefficients)
            if controller_step is None
            else (
                float(controller_step["search_lower"]),
                float(controller_step["search_upper"]),
            )
        )
        comparison_multipliers, absolute_thresholds = (
            self._oracle_mse_comparison_grid(every_step=True)
        )

        try:
            shadow = run_shadow_loss_experiment(
                coefficients,
                expected_batch_size=float(self.dp_mechanism.expected_batch_size),
                noise_multiplier=float(self.dp_mechanism.noise_multiplier),
                num_noise_pairs=int(self.args.oracle_mse_every_step_noise_pairs),
                noise_seed=noise_seed,
                branch_loss_callback=branch_loss,
                reference_loss_callback=reference_loss,
                decay_only_loss_callback=decay_only_loss,
                primary_reference="realized_batch_size",
                c_min=search_lower,
                c_max=search_upper,
                comparison_multipliers=comparison_multipliers,
                absolute_thresholds=absolute_thresholds,
            )
            if reference_call_index != 3:
                raise RuntimeError(
                    "every-step shadow reference callback contract changed"
                )
            if decay_only_call_count != 1:
                raise RuntimeError(
                    "every-step shadow decay-only callback contract changed"
                )
            report = dict(shadow.report)
            report["every_step_context"] = {
                "state_step": state_step,
                "mechanism_step_evaluated": state_step + 1,
                "direction_seeds": [int(seed) for seed in random_seeds],
                "learning_rate": learning_rate,
                "weight_decay": float(self.args.weight_decay),
                "probe_pool_batch_count": int(self.args.oracle_mse_probe_batches),
                "probe_subset_indices": probe_indices,
                "probe_selection_policy": probe_policy,
                "probe_batches_sha256": probe_batches_sha256,
                "noise_seed_domain": seed_domain,
                "noise_seed": noise_seed,
                "actual_release_noise_stream_consumed": False,
                "direction_weighted_parameter_error_omitted": (
                    "lightweight every-step tier; strong configured snapshots "
                    "retain the full diagnostic"
                ),
            }
            independent_c_mse = float(
                report["oracle"]["comparison_primary"]["threshold"]
            )
            controller_c_mse = (
                None
                if controller_step is None
                else float(controller_step["selected_threshold"])
            )
            if controller_c_mse is not None and not math.isclose(
                independent_c_mse,
                controller_c_mse,
                rel_tol=1e-11,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    "every-step shadow C_MSE does not match the independently "
                    "selected same-step controller threshold"
                )
            return {
                "state_step": state_step,
                "report": report,
                "probe_batch_count": len(probe_batches),
                "probe_batches_sha256": probe_batches_sha256,
                "controller_c_mse": controller_c_mse,
                "diagnostic_c_mse": independent_c_mse,
                "noise_seed": noise_seed,
                # Owner-only full JSONL stores these exact raw coefficients so
                # every C/MSE curve can be independently reconstructed later.
                "raw_scalar_coefficients": (
                    coefficients.detach().to(dtype=torch.float64).cpu().reshape(-1)
                ),
            }
        finally:
            self._oracle_restore_parameters(named_parameters, frozen_parameters)
            model.train(model_was_training)
            self._oracle_restore_global_rng(global_rng_before)
            for (_name, parameter), frozen in zip(
                named_parameters, frozen_parameters
            ):
                if not torch.equal(parameter.detach(), frozen):
                    raise RuntimeError(
                        "every-step oracle shadow failed to restore model parameters"
                    )
            if int(self.state.global_step) != global_step_before:
                raise RuntimeError("every-step oracle shadow changed global_step")
            if int(self.privacy_tracker.steps) != privacy_steps_before:
                raise RuntimeError("every-step oracle shadow changed the accountant")
            if not self._oracle_states_equal(
                self.dp_mechanism.state_dict(), mechanism_state_before
            ):
                raise RuntimeError("every-step oracle shadow changed the mechanism")
            del frozen_parameters
            torch.cuda.empty_cache()

    def _run_vector_signed_slaclip_oracle_debug(
        self,
        model: nn.Module,
        coefficients: torch.Tensor,
        random_seeds: Sequence[int],
        release,
        owner_inputs: Mapping[str, Any],
        *,
        learning_rate: float,
    ) -> Dict[str, Any]:
        """Write one owner-only diagnostic object for the completed release.

        The live controller result is read verbatim. Raw B0-normalized moments
        and scalar frozen-minibatch losses are analysis-only and never alter C,
        eta, model state, mechanism state, RNG streams, or accounting.
        """

        controller = release.vector_signed_slaclip_result
        if controller is None:
            raise RuntimeError("vector signed oracle debug requires its DP release")
        if coefficients.ndim != 2 or coefficients.shape[1] == 0:
            raise ValueError("vector signed oracle debug requires a nonempty batch")
        if coefficients.shape[0] != controller.mu_hat.shape[1]:
            raise ValueError("oracle coefficient dimension does not match release")
        if len(random_seeds) != coefficients.shape[0]:
            raise ValueError("oracle direction seeds do not match coefficients")
        if self.dp_mechanism is None or self.privacy_tracker is None:
            raise RuntimeError("vector signed oracle debug requires private runtime")

        state_step = int(self.state.global_step)
        mechanism_step = state_step + 1
        current_c = float(release.threshold_used)
        candidates = controller.candidate_thresholds
        raw = compute_vector_signed_oracle_diagnostics(
            coefficients,
            candidates,
            current_threshold=current_c,
            expected_batch_size=float(self.dp_mechanism.expected_batch_size),
            sample_rate=float(self.args.dp_sample_rate),
            noise_multiplier=float(self.dp_mechanism.noise_multiplier),
            controller=controller,
        )

        loss_rows: Dict[int, Mapping[str, Any]] = {}
        selected_loss_index: Optional[int] = None
        diagnostic_noise_seed: Optional[int] = None
        guard_audit: Optional[Dict[str, bool]] = None
        if coefficients.shape[0] == 1:
            repeats = int(self.args.vector_signed_slaclip_oracle_loss_repeats)
            base_seed = int(self.args.vector_signed_slaclip_oracle_seed)
            seed_digest = hashlib.blake2b(
                (
                    "vector-signed-fixed-eta-loss-v2:"
                    f"state:{state_step}:seed:{base_seed}"
                ).encode("utf-8"),
                digest_size=8,
            ).digest()
            diagnostic_noise_seed = int.from_bytes(seed_digest, "big") & (
                (1 << 63) - 1
            )
            frozen_train_batches = [self._oracle_cpu_clone(owner_inputs)]
            frozen = self._signed_oracle_capture_guard_state(model)
            try:
                self._signed_oracle_restore_branch_state(model, frozen)
                loss_before = self._oracle_probe_loss_for_batches(
                    model, frozen_train_batches
                )
                self._signed_oracle_restore_branch_state(model, frozen)

                def branch_loss(update, eta, _context):
                    self._signed_oracle_restore_branch_state(model, frozen)
                    try:
                        self._oracle_apply_update(
                            update,
                            random_seeds,
                            float(eta),
                            apply_weight_decay=True,
                        )
                        return self._oracle_probe_loss_for_batches(
                            model, frozen_train_batches
                        )
                    finally:
                        self._signed_oracle_restore_branch_state(model, frozen)

                surface = run_c_eta_loss_surface(
                    coefficients=coefficients,
                    thresholds=tuple(
                        float(value)
                        for value in candidates.detach().to(torch.float64).cpu()
                    ),
                    learning_rates=(float(learning_rate),),
                    expected_batch_size=float(
                        self.dp_mechanism.expected_batch_size
                    ),
                    noise_multiplier=float(self.dp_mechanism.noise_multiplier),
                    num_noise_repeats=repeats,
                    noise_seed=diagnostic_noise_seed,
                    loss_callback=branch_loss,
                    use_paired_noise=True,
                    antithetic=True,
                    emulate_mechanism_dtype=True,
                    step_mode="native_optimizer_step",
                    objective_name="frozen_train_minibatch",
                    objective_context={
                        "state_step": state_step,
                        "owner_inputs_sha256": self._oracle_object_sha256(
                            frozen_train_batches
                        ),
                    },
                    loss_before=loss_before,
                    nonprivate_reference=None,
                )
                for cell in surface.report["surface_summary"]:
                    if int(cell["learning_rate_index"]) != 0:
                        raise RuntimeError(
                            "vector signed fixed-eta diagnostic emitted another eta"
                        )
                    loss_rows[int(cell["threshold_index"])] = cell
                optimum = surface.report["empirical_joint_optimum"]
                if optimum is not None:
                    selected_loss_index = int(optimum["threshold_index"])
            finally:
                self._signed_oracle_restore_guard_state(model, frozen)
                guard_audit = self._signed_oracle_guard_audit(model, frozen)
                if not all(guard_audit.values()):
                    failed = sorted(
                        key for key, passed in guard_audit.items() if not passed
                    )
                    raise RuntimeError(
                        "vector signed oracle debug failed state isolation: "
                        + ", ".join(failed)
                    )
                del frozen
                torch.cuda.empty_cache()

        candidates_cpu = candidates.detach().to(torch.float64).cpu()
        bins = int(self.dp_mechanism.num_bins)

        def number(tensor: torch.Tensor, index: int) -> Optional[float]:
            value = float(tensor[index].detach().to(torch.float64).cpu().item())
            return value if math.isfinite(value) else None

        candidate_rows: List[Dict[str, Any]] = []
        for index in range(candidates_cpu.numel()):
            candidate = float(candidates_cpu[index].item())
            loss_cell = loss_rows.get(index)
            loss_summary = None if loss_cell is None else loss_cell["loss"]
            row = {
                "candidate_index": index,
                "candidate_C": candidate,
                "alpha": candidate / current_c,
                "mu_hat_norm": number(
                    torch.linalg.vector_norm(controller.mu_hat, dim=1), index
                ),
                "mu_raw_b0_norm": number(
                    torch.linalg.vector_norm(raw.mu_raw_b0, dim=1), index
                ),
                "mu_abs_error": number(raw.mu_abs_error, index),
                "mu_rel_error": number(raw.mu_rel_error, index),
                "nu_hat": number(controller.nu_hat, index),
                "nu_cv_b0": number(raw.nu_cv_b0, index),
                "nu_direct_b0": number(raw.nu_direct_b0, index),
                "nu_cv_minus_direct_expected": number(
                    raw.nu_cv_minus_direct_expected, index
                ),
                "nu_cv_minus_direct_actual": number(
                    raw.nu_cv_minus_direct_actual, index
                ),
                "nu_identity_residual": number(raw.nu_identity_residual, index),
                "nu_cv_abs_error": number(raw.nu_cv_abs_error, index),
                "nu_cv_rel_error": number(raw.nu_cv_rel_error, index),
                "nu_direct_abs_difference": number(
                    raw.nu_direct_abs_difference, index
                ),
                "signal_sq_hat": number(controller.signal_sq_hat, index),
                "signal_sq_no_release_noise": number(
                    raw.signal_sq_no_release_noise, index
                ),
                "signal_sq_abs_error": number(raw.signal_sq_abs_error, index),
                "future_Q_hat": number(controller.future_q_hat, index),
                "future_Q_no_release_noise": number(
                    raw.future_q_no_release_noise, index
                ),
                "rho_hat": number(controller.rho, index),
                "rho_no_release_noise_same_estimator": number(
                    raw.rho_no_release_noise_same_estimator, index
                ),
                "rho_abs_error": number(raw.rho_abs_error, index),
                "valid_hat": bool(controller.valid[index].item()),
                "valid_no_release_noise": bool(
                    raw.valid_no_release_noise[index].item()
                ),
                "v_mu_dp": number(raw.v_mu_dp, index),
                "v_future_direct": number(raw.v_future_direct, index),
                "reconstruction_dp_noise_inflation": number(
                    raw.reconstruction_dp_noise_inflation, index
                ),
                "cosine_mu_raw_to_current_raw": (
                    None
                    if raw.cosine_mu_raw_to_current_raw is None
                    else number(raw.cosine_mu_raw_to_current_raw, index)
                ),
                "cosine_mu_hat_to_current_hat": (
                    None
                    if controller.candidate_cosine_to_current is None
                    else number(controller.candidate_cosine_to_current, index)
                ),
            }
            if coefficients.shape[0] == 1:
                row.update(
                    {
                        "one_step_loss_mean": (
                            None if loss_summary is None else loss_summary["mean"]
                        ),
                        "one_step_loss_sample_std": (
                            None
                            if loss_summary is None
                            else loss_summary["sample_std"]
                        ),
                        "one_step_loss_standard_error": (
                            None
                            if loss_summary is None
                            else loss_summary["standard_error"]
                        ),
                        "one_step_loss_delta": (
                            None
                            if loss_cell is None
                            else loss_cell["mean_loss_delta_from_frozen_theta"]
                        ),
                        "probability_loss_increases": (
                            None
                            if loss_cell is None
                            else loss_cell[
                                "probability_one_step_loss_increases"
                            ]
                        ),
                    }
                )
            candidate_rows.append(row)

        selected_dp = int(controller.selected_index)
        selected_no_noise = int(raw.selected_index_no_release_noise)
        artifact = {
            "schema_version": 1,
            "privacy_classification": (
                "analysis_only_contains_exact_private_training_statistics"
            ),
            "whole_output_artifact_dp_status": "non_private_owner_only",
            "step": mechanism_step,
            "m": int(coefficients.shape[0]),
            "K": bins,
            "realized_batch_size": int(coefficients.shape[1]),
            "expected_batch_size": float(self.dp_mechanism.expected_batch_size),
            "sample_rate": float(self.args.dp_sample_rate),
            "noise_multiplier": float(self.dp_mechanism.noise_multiplier),
            "threshold_used": current_c,
            "live_selected_C_next": float(controller.selected_next_c),
            "no_release_noise_selected_C": float(
                raw.selected_c_no_release_noise
            ),
            "fixed_eta_loss_selected_C": (
                None
                if selected_loss_index is None
                else float(candidates_cpu[selected_loss_index].item())
            ),
            "restore_audit": guard_audit,
            "candidate_rows": candidate_rows,
            "live_selected_index": selected_dp,
            "no_release_noise_selected_index": selected_no_noise,
            "fixed_eta_loss_selected_index": selected_loss_index,
            "live_selected_upper_boundary": bool(
                controller.selected_upper_boundary
            ),
            "no_release_noise_selected_upper_boundary": bool(
                raw.selected_upper_boundary_no_release_noise
            ),
            "fixed_eta": float(learning_rate),
            "loss_repeats": (
                int(self.args.vector_signed_slaclip_oracle_loss_repeats)
                if coefficients.shape[0] == 1
                else 0
            ),
            "diagnostic_noise_seed": diagnostic_noise_seed,
            "loss_objective": (
                "frozen_train_minibatch" if coefficients.shape[0] == 1 else None
            ),
            "live_controller_selection_unchanged": math.isclose(
                float(release.threshold_next),
                float(controller.selected_next_c),
                rel_tol=0.0,
                abs_tol=0.0,
            ),
        }
        path = Path(self.args.output_dir) / "vector_signed_oracle_diagnostics.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(
                json.dumps(artifact, allow_nan=False, sort_keys=True) + "\n"
            )

        max_mu_rel = max(
            value
            for value in (
                number(raw.mu_rel_error, index)
                for index in range(candidates_cpu.numel())
            )
            if value is not None
        )
        max_nu_rel = max(
            value
            for value in (
                number(raw.nu_cv_rel_error, index)
                for index in range(candidates_cpu.numel())
            )
            if value is not None
        )
        summary = {
            "step": mechanism_step,
            "current_C": current_c,
            "B": int(coefficients.shape[1]),
            "B0": float(self.dp_mechanism.expected_batch_size),
            "argmax_rho_hat_C": float(candidates_cpu[selected_dp].item()),
            "argmax_rho_no_release_noise_C": float(
                candidates_cpu[selected_no_noise].item()
            ),
            "argmin_fixed_eta_loss_C": artifact[
                "fixed_eta_loss_selected_C"
            ],
            "rho_hat_selected_alpha": (
                float(candidates_cpu[selected_dp].item()) / current_c
            ),
            "rho_no_release_noise_selected_alpha": (
                float(candidates_cpu[selected_no_noise].item()) / current_c
            ),
            "max_mu_rel_error": max_mu_rel,
            "max_nu_cv_rel_error": max_nu_rel,
            "restore_audit_passed": (
                None if guard_audit is None else all(guard_audit.values())
            ),
        }
        logger.info("Vector Signed oracle diagnostic summary: %s", summary)
        return summary

    def _oracle_save_rng_state(self, model_directory: Path) -> None:
        """Persist RNG state using the Transformers 4.28 resume contract.

        Transformers 4.28 only implements the matching save logic inline in
        ``Trainer._save_checkpoint``; newer releases expose a private
        ``_save_rng_state`` helper.  The pinned paper environment uses 4.28.1,
        so keep this compatibility implementation local instead of depending
        on a version-specific private method.
        """

        rng_states = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "cpu": torch.random.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_states["cuda"] = (
                torch.cuda.random.get_rng_state_all()
                if int(self.args.local_rank) == -1
                else torch.cuda.random.get_rng_state()
            )
        filename = (
            "rng_state.pth"
            if int(self.args.world_size) <= 1
            else f"rng_state_{int(self.args.process_index)}.pth"
        )
        torch.save(rng_states, model_directory / filename)

    def _oracle_model_saver(self, model_directory: Path, batch_sampler: Any) -> None:
        """Save a state-consistent analysis bundle beneath ``model_directory``."""

        self.save_model(str(model_directory), _internal_call=True)
        self.state.save_to_json(str(model_directory / TRAINER_STATE_NAME))
        if self.optimizer is not None:
            torch.save(self.optimizer.state_dict(), model_directory / OPTIMIZER_NAME)
        if self.lr_scheduler is not None:
            torch.save(self.lr_scheduler.state_dict(), model_directory / SCHEDULER_NAME)
        if getattr(self, "scaler", None) is not None:
            torch.save(self.scaler.state_dict(), model_directory / SCALER_NAME)
        self._oracle_save_rng_state(model_directory)

        sampler_generator = getattr(batch_sampler, "generator", None)
        torch.save(
            {
                "schema_version": 1,
                "sampler_seed": self.args.sampler_seed,
                "completed_mechanism_steps": int(self.state.global_step),
                "generator_state_after_current_draw": (
                    None
                    if sampler_generator is None
                    else sampler_generator.get_state().detach().cpu().clone()
                ),
                "resume_contract": (
                    "replay sampler_seed for completed_mechanism_steps; a pre-update "
                    "snapshot also stores the already-drawn coefficient batch"
                ),
            },
            model_directory / "sampler_state.pt",
        )

        if self.dp_mechanism is not None and self.privacy_tracker is not None:
            torch.save(
                {
                    "schema_version": 2,
                    "global_step": int(self.state.global_step),
                    "mechanism": self._mechanism_state_for_artifact(),
                    "privacy": self.privacy_tracker.state_dict(),
                    "privacy_contract": dict(self.dp_privacy_contract),
                },
                model_directory / "dp_runtime_state.pt",
            )
        if self.dp_artifacts is not None:
            if self.dp_artifacts.events_path.exists():
                shutil.copy2(
                    self.dp_artifacts.events_path,
                    model_directory / "privacy_events_prefix.jsonl",
                )
            else:
                (model_directory / "privacy_events_prefix.jsonl").touch()
            if self.dp_artifacts.metadata_path.exists():
                shutil.copy2(
                    self.dp_artifacts.metadata_path,
                    model_directory / "resolved_config.json",
                )

    def _oracle_snapshot_metadata(
        self,
        *,
        state_step: int,
        batch_sampler: Any,
        direction_seed_values: Optional[Sequence[int]],
        probe_batches: Optional[Sequence[Mapping[str, Any]]],
        shadow_report: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        event_steps = self.dp_artifacts.event_steps() if self.dp_artifacts is not None else []
        return {
            "backend": "opt",
            "run_id": os.environ.get("DPAGGZO_RUN_ID"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "source_commit": os.environ.get("DPAGGZO_SOURCE_COMMIT"),
            "source_snapshot_hash": os.environ.get("DPAGGZO_SOURCE_HASH"),
            "parent_submission_manifest": os.environ.get("DPAGGZO_SUBMISSION_MANIFEST"),
            "model": str(self.args.model_name),
            "task": str(self.args.task_name),
            "method": str(self.args.method),
            "num_directions": int(self.args.n),
            "target_epsilon": float(self.args.dp_epsilon),
            "delta": float(self.args.dp_delta),
            "sample_rate": float(self.args.dp_sample_rate),
            "expected_batch_size": float(self.dp_mechanism.expected_batch_size),
            "noise_multiplier": float(self.dp_mechanism.noise_multiplier),
            "training_clip_threshold": float(self.dp_mechanism.clip_threshold),
            "learning_rate": self._current_mezo_learning_rate(),
            "zo_eps": float(self.args.zo_eps),
            "weight_decay": float(self.args.weight_decay),
            "model_update_dtype": "float32_coefficient_release_into_model_parameter_dtype",
            "model_and_data_seed": int(self.args.seed),
            "train_set_seed": self.args.train_set_seed,
            "random_direction_seed": int(self.args.random_direction_seed),
            "sampler_seed": self.args.sampler_seed,
            "dp_noise_seed": self.args.dp_noise_seed,
            "oracle_noise_seed_base": int(self.args.oracle_mse_seed),
            "oracle_mse_primary_reference": str(
                getattr(
                    self.args,
                    "oracle_mse_primary_reference",
                    "expected_batch_size",
                )
            ),
            "oracle_mse_snapshot_mode": str(
                getattr(self.args, "oracle_mse_snapshot_mode", "full")
            ),
            "state_step": int(state_step),
            "privacy_accountant_steps": int(self.privacy_tracker.steps),
            "privacy_epsilon_at_state": float(self.privacy_tracker.epsilon()),
            "privacy_ledger_last_step": int(event_steps[-1]) if event_steps else 0,
            "direction_seeds": (
                None if direction_seed_values is None else [int(seed) for seed in direction_seed_values]
            ),
            "probe_batches": 0 if probe_batches is None else len(probe_batches),
            "probe_batches_sha256": (
                None if probe_batches is None else self._oracle_object_sha256(probe_batches)
            ),
            "shadow_report_sha256": (
                None if shadow_report is None else self._oracle_object_sha256(dict(shadow_report))
            ),
            "sampler_has_generator_state": bool(
                getattr(batch_sampler, "generator", None) is not None
            ),
            "evaluation_data_assumption": "public_probe_required_not_verified",
            "exact_resume_certified": False,
        }

    def _run_signed_oracle_snapshot(
        self,
        model: nn.Module,
        inputs: Mapping[str, Any],
        coefficients: torch.Tensor,
        random_seeds: Sequence[int],
        batch_sampler: Any,
    ) -> Path:
        """Run the NON-PRIVATE Signed-SlaClip C/LR feasibility study.

        The hook is called after the scalar finite-difference coefficients have
        been measured and before the real mechanism release.  Every branch is
        restored to this exact implementation state; no branch calls the real
        mechanism or privacy accountant.
        """

        if coefficients.ndim != 2 or coefficients.shape[0] != 1:
            raise ValueError("signed oracle requires scalar coefficients [1, B]")
        if coefficients.shape[1] <= 0:
            raise ValueError("signed oracle requires a nonempty realized batch")
        if self.dp_mechanism is None or self.privacy_tracker is None:
            raise RuntimeError("signed oracle requires an initialized DP runtime")
        if int(self.args.world_size) != 1:
            raise RuntimeError(
                "signed oracle feasibility snapshots currently require one process; "
                "distributed shards would need an explicit coefficient gather"
            )

        snapshot_target, resume_identity, reused = (
            self._signed_oracle_reuse_completed_snapshot(
                inputs, coefficients, random_seeds
            )
        )
        if reused:
            return snapshot_target

        state_step = int(self.state.global_step)
        frozen = self._signed_oracle_capture_guard_state(model)
        owner_inputs = self._oracle_cpu_clone(inputs)
        frozen_train_batches = [owner_inputs]
        tensors: Dict[str, Any] = {
            "analysis/current_training_minibatch.pt": owner_inputs,
            "analysis/direction_seeds.pt": torch.tensor(
                [int(seed) for seed in random_seeds], dtype=torch.int64
            ),
        }
        try:
            probe_pool = self._signed_oracle_probe_batches()
            surface_probe_count = int(
                getattr(
                    self.args,
                    "signed_oracle_eval_num_batches",
                    len(probe_pool),
                )
            )
            confirmatory_probe_count = int(
                getattr(
                    self.args,
                    "signed_oracle_confirmatory_eval_num_batches",
                    surface_probe_count,
                )
            )
            probe_batches = probe_pool[:surface_probe_count]
            confirmatory_probe_batches = probe_pool[
                surface_probe_count:
                surface_probe_count + confirmatory_probe_count
            ]
            if len(probe_batches) != surface_probe_count:
                raise RuntimeError(
                    "signed oracle probe pool does not contain the requested "
                    "exploratory surface segment"
                )
            if len(confirmatory_probe_batches) != confirmatory_probe_count:
                raise RuntimeError(
                    "signed oracle probe pool does not contain the requested "
                    "disjoint confirmatory segment"
                )
            observation_threshold = float(self.dp_mechanism.clip_threshold)
            anchor_learning_rate = self._current_mezo_learning_rate()
            expected_batch_size = float(self.dp_mechanism.expected_batch_size)
            noise_multiplier = float(self.dp_mechanism.noise_multiplier)
            realized_batch_size = int(coefficients.shape[1])
            num_bins = int(self.args.signed_oracle_num_bins)
            iid_proxy_enabled = bool(self.args.signed_oracle_compute_iid_proxy)
            scales = coefficients[0].detach()
            full_thresholds, visible_thresholds = (
                self._signed_oracle_threshold_grids(observation_threshold)
            )
            loss_thresholds = self._signed_oracle_loss_thresholds(
                observation_threshold
            )
            learning_rates = self._signed_oracle_learning_rates(
                anchor_learning_rate
            )
            full_c = torch.tensor(
                full_thresholds,
                dtype=torch.float64,
                device=scales.device,
            )
            visible_c = torch.tensor(
                visible_thresholds,
                dtype=torch.float64,
                device=scales.device,
            )
            loss_c = torch.tensor(
                loss_thresholds,
                dtype=torch.float64,
                device=scales.device,
            )
            tensors["analysis/full_threshold_grid.pt"] = full_c.detach().cpu()
            tensors["analysis/visible_bin_threshold_grid.pt"] = (
                visible_c.detach().cpu()
            )
            tensors["analysis/sparse_loss_threshold_grid.pt"] = (
                loss_c.detach().cpu()
            )

            seed_digest = hashlib.blake2b(
                f"signed-oracle-v1:{int(self.args.signed_oracle_seed)}:{state_step}".encode(
                    "utf-8"
                ),
                digest_size=8,
            ).digest()
            diagnostic_seed = int.from_bytes(seed_digest, "big") & ((1 << 63) - 1)

            raw = raw_exact_empirical_b(
                scales,
                full_c,
                expected_batch_size=expected_batch_size,
                noise_multiplier=noise_multiplier,
            )
            raw_visible = raw_exact_empirical_b(
                scales,
                visible_c,
                expected_batch_size=expected_batch_size,
                noise_multiplier=noise_multiplier,
            )
            reliability = direction_reliability(
                raw.objectives.aggregate_mean_b0,
                raw.objectives.noise_variance,
                raw.objectives.q_iid_fixed_b_proxy,
            )
            full_rho_optimum = summarize_candidate_optimum(
                full_c,
                raw.objectives.rho_fixed,
                mode="max",
                objective_name="raw_exact_rho_fixed",
            )
            full_rho_iid_optimum = (
                summarize_candidate_optimum(
                    full_c,
                    raw.objectives.rho_iid_fixed_b_proxy,
                    mode="max",
                    objective_name="raw_exact_rho_iid_fixed_B_proxy",
                )
                if iid_proxy_enabled
                else None
            )
            raw_visible_rho_optimum = summarize_candidate_optimum(
                visible_c,
                raw_visible.objectives.rho_fixed,
                mode="max",
                objective_name="raw_exact_bin_aligned_visible_rho_fixed",
            )
            full_rho_selected_c = float(
                full_thresholds[int(full_rho_optimum.indices.item())]
            )
            full_rho_iid_selected_c = (
                None
                if full_rho_iid_optimum is None
                else float(
                    full_thresholds[
                        int(full_rho_iid_optimum.indices.item())
                    ]
                )
            )
            raw_visible_rho_selected_c = float(
                visible_thresholds[int(raw_visible_rho_optimum.indices.item())]
            )
            raw_bin_aligned_rho_censoring = {
                "restriction": (
                    "positive Signed-SlaClip bin boundaries at or below C_obs"
                ),
                "full_grid_optimum_threshold": full_rho_selected_c,
                "full_grid_optimum_rho": float(full_rho_optimum.values.item()),
                "restricted_optimum_threshold": raw_visible_rho_selected_c,
                "restricted_optimum_rho": float(
                    raw_visible_rho_optimum.values.item()
                ),
                "rho_regret_from_bin_aligned_restriction": float(
                    full_rho_optimum.values.item()
                    - raw_visible_rho_optimum.values.item()
                ),
                "restricted_optimum_at_C_obs": bool(
                    raw_visible_rho_optimum.at_right_boundary.item()
                ),
                "restricted_optimum_at_left_boundary": bool(
                    raw_visible_rho_optimum.at_left_boundary.item()
                ),
                "full_optimum_at_left_boundary": bool(
                    full_rho_optimum.at_left_boundary.item()
                ),
                "full_optimum_at_right_boundary": bool(
                    full_rho_optimum.at_right_boundary.item()
                ),
            }
            censoring = right_censoring_summary(
                scales,
                full_c,
                raw.objectives.rho_fixed,
                observation_threshold=observation_threshold,
                mode="max",
                objective_name="raw_exact_rho_fixed",
            )

            # A cheap raw-only window sensitivity distinguishes a failure of
            # Signed reconstruction from an observation window that is simply
            # too narrow.  It performs no model branch and no simulated joint
            # release; C_obs=40 is therefore inexpensive when the live
            # controlled profile uses C_obs=10.
            sensitivity_name = (
                "signed_oracle_observation_sensitivity_multipliers"
                if hasattr(
                    self.args,
                    "signed_oracle_observation_sensitivity_multipliers",
                )
                else None
            )
            observation_multipliers = (
                self._signed_oracle_csv_floats(self.args, sensitivity_name)
                if sensitivity_name is not None
                else (1.0,)
            )
            raw_window_sensitivity = []
            for observation_multiplier in observation_multipliers:
                alternative_observation = (
                    observation_threshold * float(observation_multiplier)
                )
                alternative_values = list(full_thresholds) + [
                    alternative_observation * index / num_bins
                    for index in range(1, num_bins + 1)
                ]
                scale_key = max(1.0, abs(alternative_observation))
                alternative_unique = {}
                for value in alternative_values:
                    key = int(round(float(value) / scale_key * 10**14))
                    alternative_unique[key] = float(value)
                alternative_thresholds = tuple(
                    sorted(alternative_unique.values())
                )
                alternative_c = torch.tensor(
                    alternative_thresholds,
                    dtype=torch.float64,
                    device=scales.device,
                )
                alternative_raw = raw_exact_empirical_b(
                    scales,
                    alternative_c,
                    expected_batch_size=expected_batch_size,
                    noise_multiplier=noise_multiplier,
                )
                alternative_summary = right_censoring_summary(
                    scales,
                    alternative_c,
                    alternative_raw.objectives.rho_fixed,
                    observation_threshold=alternative_observation,
                    mode="max",
                    objective_name=(
                        "raw_exact_rho_fixed_window_sensitivity"
                    ),
                )
                raw_window_sensitivity.append(
                    {
                        "observation_multiplier": float(
                            observation_multiplier
                        ),
                        "observation_threshold": alternative_observation,
                        "coordinate_noise_std": (
                            noise_multiplier
                            * alternative_observation
                            / expected_batch_size
                        ),
                        "candidate_count": len(alternative_thresholds),
                        "full_optimum_threshold": float(
                            alternative_summary.full_optimum.thresholds.item()
                        ),
                        "full_optimum_rho": float(
                            alternative_summary.full_optimum.values.item()
                        ),
                        "visible_optimum_threshold": float(
                            alternative_summary.restricted_optimum.thresholds.item()
                        ),
                        "visible_optimum_rho": float(
                            alternative_summary.restricted_optimum.values.item()
                        ),
                        "full_optimum_beyond_window": bool(
                            alternative_summary.full_optimum_beyond_window
                        ),
                        "visible_optimum_at_left_boundary": bool(
                            alternative_summary.restricted_optimum.at_left_boundary.item()
                        ),
                        "visible_optimum_at_right_boundary": bool(
                            alternative_summary.restricted_optimum_at_visible_right_boundary
                        ),
                        "rho_regret_from_window_restriction": float(
                            alternative_summary.objective_regret_from_restriction
                        ),
                        "empirical_tail_mass": float(
                            alternative_summary.empirical_tail_mass
                        ),
                    }
                )

            noiseless_report: Optional[Dict[str, Any]] = None
            noiseless_objectives = None
            noiseless_optimum = None
            if bool(self.args.signed_oracle_simulate_noiseless_bins):
                noiseless = noiseless_bin_empirical_b(
                    scales,
                    observation_threshold=observation_threshold,
                    num_bins=num_bins,
                    candidates=visible_c,
                )
                noiseless_objectives = objectives_from_moments(
                    noiseless.reconstruction.clipped_mean.to(torch.float64),
                    noiseless.reconstruction.clipped_second_moment_midpoint.to(
                        torch.float64
                    ),
                    visible_c,
                    batch_size=realized_batch_size,
                    expected_batch_size=expected_batch_size,
                    noise_multiplier=noise_multiplier,
                )
                noiseless_rows = []
                for index, threshold in enumerate(visible_thresholds):
                    exact_mu = float(
                        raw_visible.clipped_mean_empirical_b[index].item()
                    )
                    exact_nu = float(
                        raw_visible.clipped_second_moment_empirical_b[index].item()
                    )
                    estimate_mu = float(
                        noiseless.reconstruction.clipped_mean[index].item()
                    )
                    estimate_nu = float(
                        noiseless.reconstruction.clipped_second_moment_midpoint[
                            index
                        ].item()
                    )
                    noiseless_rows.append(
                        {
                            "reconstruction_level": "noiseless_bin_empirical_B",
                            "threshold_index": index,
                            "threshold": float(threshold),
                            "threshold_ratio_to_C_obs": float(
                                threshold / observation_threshold
                            ),
                            "exact_clipped_mean": exact_mu,
                            "estimated_clipped_mean": estimate_mu,
                            "clipped_mean_error": estimate_mu - exact_mu,
                            "clipped_mean_absolute_error": abs(
                                estimate_mu - exact_mu
                            ),
                            "clipped_mean_relative_error": (
                                None
                                if abs(exact_mu) <= 1e-15
                                else abs(estimate_mu - exact_mu) / abs(exact_mu)
                            ),
                            "exact_clipped_second_moment": exact_nu,
                            "estimated_clipped_second_moment_midpoint": estimate_nu,
                            "clipped_second_moment_error": estimate_nu - exact_nu,
                            "clipped_second_moment_absolute_error": abs(
                                estimate_nu - exact_nu
                            ),
                            "clipped_second_moment_relative_error": (
                                None
                                if abs(exact_nu) <= 1e-15
                                else abs(estimate_nu - exact_nu) / abs(exact_nu)
                            ),
                            "finite_bin_lower": float(
                                noiseless.reconstruction.clipped_second_moment_bin_endpoint_lower[
                                    index
                                ].item()
                            ),
                            "finite_bin_upper": float(
                                noiseless.reconstruction.clipped_second_moment_bin_endpoint_upper[
                                    index
                                ].item()
                            ),
                            "rho_fixed": float(
                                noiseless_objectives.rho_fixed[index].item()
                            ),
                            "exact_Q_fixed_actual": float(
                                raw_visible.objectives.q_fixed[index].item()
                            ),
                            "estimated_Q_fixed_actual": float(
                                noiseless_objectives.q_fixed[index].item()
                            ),
                            "Q_fixed_error": float(
                                (
                                    noiseless_objectives.q_fixed[index]
                                    - raw_visible.objectives.q_fixed[index]
                                ).item()
                            ),
                            "exact_rho_fixed_actual": float(
                                raw_visible.objectives.rho_fixed[index].item()
                            ),
                            "rho_fixed_error": float(
                                (
                                    noiseless_objectives.rho_fixed[index]
                                    - raw_visible.objectives.rho_fixed[index]
                                ).item()
                            ),
                            "lr_factor_fixed_standard": float(
                                noiseless_objectives.lr_factor_fixed_standard[
                                    index
                                ].item()
                            ),
                            "exact_lr_factor_fixed_standard": float(
                                raw_visible.objectives.lr_factor_fixed_standard[
                                    index
                                ].item()
                            ),
                            "rho_iid_fixed_B_proxy": float(
                                noiseless_objectives.rho_iid_fixed_b_proxy[
                                    index
                                ].item()
                            ) if iid_proxy_enabled else None,
                        }
                    )
                noiseless_optimum = summarize_candidate_optimum(
                    visible_c,
                    noiseless_objectives.rho_fixed,
                    mode="max",
                    objective_name="noiseless_bin_rho_fixed",
                )
                noiseless_report = {
                    "reconstruction_level": "noiseless_bin_empirical_B",
                    "normalization": "empirical realized B; isolates finite-K error",
                    "rows": noiseless_rows,
                    "selected_threshold": float(
                        visible_thresholds[
                            int(noiseless_optimum.indices.item())
                        ]
                    ),
                    "selected_at_C_obs": bool(
                        noiseless_optimum.at_right_boundary.item()
                    ),
                    "max_extended_vector_norm": float(
                        noiseless.per_example_extended_norms.max().item()
                    ),
                    "norm_bound_C_obs": observation_threshold,
                    "first_moment_boundary_identity": (
                        "exact from noiseless bin averages at aligned boundaries"
                    ),
                    "second_moment_quadrature": (
                        "midpoint estimate with bin-endpoint lower/upper values"
                    ),
                }

            noisy_report: Optional[Dict[str, Any]] = None
            noisy_reconstruction_rows: List[Dict[str, Any]] = []
            noisy_optimum_objects: Dict[str, Any] = {}
            noisy_objective_curves: Dict[str, Any] = {}
            if bool(self.args.signed_oracle_simulate_noisy_release):
                simulation = simulate_joint_signed_release(
                    scales,
                    observation_threshold=observation_threshold,
                    num_bins=num_bins,
                    expected_batch_size=expected_batch_size,
                    noise_multiplier=noise_multiplier,
                    num_repeats=int(
                        self.args.signed_oracle_signed_release_repeats
                    ),
                    seed=diagnostic_seed ^ 0x534C41434C4950,
                    sampling_mode="fixed_realized_batch",
                    antithetic=bool(
                        self.args.signed_oracle_use_antithetic_noise
                    ),
                )
                operator = raw_linear_operator_for_simulation(
                    simulation, visible_c
                )
                raw_reconstruction = apply_raw_linear_moment_operator(
                    simulation.releases,
                    operator,
                    reconstruction_level=simulation.reconstruction_level,
                )
                mean_variance = torch.diagonal(
                    operator.clipped_mean_covariance
                )
                squared = squared_mean_estimates(
                    raw_reconstruction.clipped_mean,
                    mean_variance,
                )
                noisy_objectives_raw = objectives_from_fixed_b0_release_moments(
                    raw_reconstruction.clipped_mean,
                    raw_reconstruction.clipped_second_moment_midpoint,
                    operator.candidates,
                    expected_batch_size=expected_batch_size,
                    noise_multiplier=noise_multiplier,
                    mean_square=squared.raw_square,
                )
                noisy_objectives_debiased = (
                    objectives_from_fixed_b0_release_moments(
                        raw_reconstruction.clipped_mean,
                        raw_reconstruction.clipped_second_moment_midpoint,
                        operator.candidates,
                        expected_batch_size=expected_batch_size,
                        noise_multiplier=noise_multiplier,
                        mean_square=squared.analytically_debiased_square,
                    )
                )
                noisy_objectives_lcb = objectives_from_fixed_b0_release_moments(
                    raw_reconstruction.clipped_mean,
                    raw_reconstruction.clipped_second_moment_midpoint,
                    operator.candidates,
                    expected_batch_size=expected_batch_size,
                    noise_multiplier=noise_multiplier,
                    mean_square=squared.confidence_lower_square,
                )
                projected = self._signed_oracle_projected_moments(
                    simulation.releases,
                    observation_threshold=observation_threshold,
                    num_bins=num_bins,
                    total_mass=realized_batch_size / expected_batch_size,
                    project=bool(self.args.signed_oracle_cdf_projection),
                )
                projected_objectives = objectives_from_fixed_b0_release_moments(
                    projected["clipped_first_moment"],
                    projected["clipped_second_moment_midpoint"],
                    operator.candidates,
                    expected_batch_size=expected_batch_size,
                    noise_multiplier=noise_multiplier,
                )
                raw_optima = summarize_candidate_optimum(
                    operator.candidates,
                    noisy_objectives_raw.rho_fixed,
                    mode="max",
                    objective_name="noisy_raw_square_rho_fixed",
                )
                debiased_optima = summarize_candidate_optimum(
                    operator.candidates,
                    noisy_objectives_debiased.rho_fixed,
                    mode="max",
                    objective_name="noisy_debiased_rho_fixed",
                )
                lcb_optima = summarize_candidate_optimum(
                    operator.candidates,
                    noisy_objectives_lcb.rho_fixed,
                    mode="max",
                    objective_name="noisy_confidence_lower_rho_fixed",
                )
                projected_optima = summarize_candidate_optimum(
                    operator.candidates,
                    projected_objectives.rho_fixed,
                    mode="max",
                    objective_name="noisy_projected_plugin_rho_fixed",
                )
                exact_visible_optimum = raw_visible_rho_optimum
                noisy_optimum_objects = {
                    "raw_square": raw_optima,
                    "analytically_debiased": debiased_optima,
                    "confidence_lower": lcb_optima,
                    "projected_plugin": projected_optima,
                }
                noisy_objective_curves = {
                    "raw_square": noisy_objectives_raw,
                    "analytically_debiased": noisy_objectives_debiased,
                    "confidence_lower": noisy_objectives_lcb,
                    "projected_plugin": projected_objectives,
                }

                exact_first_b0 = raw_visible.objectives.aggregate_mean_b0
                exact_second_b0 = (
                    raw_visible.clipped_second_moment_empirical_b
                    * (realized_batch_size / expected_batch_size)
                )
                exact_q_fixed = raw_visible.objectives.q_fixed
                exact_rho_fixed = raw_visible.objectives.rho_fixed
                visible_anchor_index = min(
                    range(len(visible_thresholds)),
                    key=lambda candidate_index: abs(
                        visible_thresholds[candidate_index]
                        - observation_threshold
                    ),
                )

                def finite_or_none(value):
                    result = float(value)
                    return result if math.isfinite(result) else None

                def noisy_anchor_eta(objectives, repeat, index):
                    numerator = float(
                        objectives.lr_factor_fixed_standard[repeat, index].item()
                    )
                    denominator = float(
                        objectives.lr_factor_fixed_standard[
                            repeat, visible_anchor_index
                        ].item()
                    )
                    if (
                        not math.isfinite(numerator)
                        or not math.isfinite(denominator)
                        or abs(denominator) <= 1e-15
                        or numerator * denominator <= 0.0
                    ):
                        return None
                    prediction = anchor_learning_rate * numerator / denominator
                    return prediction if prediction > 0.0 and math.isfinite(prediction) else None

                def noisy_selection_metrics(selected):
                    target = raw_visible_rho_selected_c
                    indices = selected.indices.detach().to(torch.long)
                    valid = selected.valid.detach().to(torch.bool)
                    values = torch.tensor(
                        [
                            float(visible_thresholds[int(index)])
                            for index in indices.cpu().tolist()
                        ],
                        dtype=torch.float64,
                        device=indices.device,
                    )
                    equality = valid & torch.isclose(
                        values,
                        values.new_tensor(target),
                        rtol=1e-9,
                        atol=1e-12,
                    )
                    log_errors = torch.abs(
                        torch.log(values[valid] / target)
                    ) if bool(valid.any().item()) else values.new_empty((0,))
                    return {
                        "target_raw_exact_visible_threshold": target,
                        "valid_repeat_count": int(valid.sum().item()),
                        "exact_grid_match_rate": (
                            None
                            if not bool(valid.any().item())
                            else float(equality[valid].to(torch.float64).mean().item())
                        ),
                        "median_absolute_log_C_error": (
                            None
                            if log_errors.numel() == 0
                            else float(torch.median(log_errors).item())
                        ),
                    }
                repeat_count = int(simulation.releases.shape[0])
                noisy_selected_pairs: List[Dict[str, Any]] = []
                for repeat in range(repeat_count):
                    for method_name, optimum in noisy_optimum_objects.items():
                        optimum_index = int(optimum.indices[repeat].item())
                        objective_for_method = noisy_objective_curves[method_name]
                        noisy_selected_pairs.append(
                            {
                                "repeat": repeat,
                                "method": method_name,
                                "threshold_index": optimum_index,
                                "selected_threshold": float(
                                    visible_thresholds[optimum_index]
                                ),
                                "anchor_predicted_eta": noisy_anchor_eta(
                                    objective_for_method, repeat, optimum_index
                                ),
                                "selected_at_C_obs": bool(
                                    optimum_index == visible_anchor_index
                                ),
                            }
                        )
                    for index, threshold in enumerate(visible_thresholds):
                        first_estimate = float(
                            raw_reconstruction.clipped_mean[repeat, index].item()
                        )
                        second_estimate = float(
                            raw_reconstruction.clipped_second_moment_midpoint[
                                repeat, index
                            ].item()
                        )
                        first_target = float(exact_first_b0[index].item())
                        second_target = float(exact_second_b0[index].item())
                        first_se = float(torch.sqrt(mean_variance[index]).item())
                        z_value = float(squared.gaussian_two_sided_z)
                        q_raw_value = float(
                            noisy_objectives_raw.q_fixed[repeat, index].item()
                        )
                        q_debiased_value = float(
                            noisy_objectives_debiased.q_fixed[repeat, index].item()
                        )
                        q_lcb_value = float(
                            noisy_objectives_lcb.q_fixed[repeat, index].item()
                        )
                        q_projected_value = float(
                            projected_objectives.q_fixed[repeat, index].item()
                        )
                        exact_q_value = float(exact_q_fixed[index].item())
                        exact_rho_value = float(exact_rho_fixed[index].item())
                        noisy_reconstruction_rows.append(
                            {
                                "reconstruction_level": simulation.reconstruction_level,
                                "sampling_scope": "fixed_realized_batch_Gaussian_only",
                                "repeat": repeat,
                                "threshold_index": index,
                                "threshold": float(threshold),
                                "raw_affine_first_moment_sum_over_B0": float(
                                    raw_reconstruction.clipped_mean[
                                        repeat, index
                                    ].item()
                                ),
                                "exact_first_moment_sum_over_B0": first_target,
                                "first_moment_error": first_estimate - first_target,
                                "first_moment_absolute_error": abs(
                                    first_estimate - first_target
                                ),
                                "first_moment_relative_error": (
                                    None
                                    if abs(first_target) <= 1e-15
                                    else abs(first_estimate - first_target)
                                    / abs(first_target)
                                ),
                                "first_moment_pointwise_95_lower": (
                                    first_estimate - z_value * first_se
                                ),
                                "first_moment_pointwise_95_upper": (
                                    first_estimate + z_value * first_se
                                ),
                                "raw_affine_second_moment_sum_over_B0_midpoint": float(
                                    raw_reconstruction.clipped_second_moment_midpoint[
                                        repeat, index
                                    ].item()
                                ),
                                "raw_affine_second_moment_sum_over_B0_endpoint_lower": float(
                                    raw_reconstruction.clipped_second_moment_bin_endpoint_lower[
                                        repeat, index
                                    ].item()
                                ),
                                "raw_affine_second_moment_sum_over_B0_endpoint_upper": float(
                                    raw_reconstruction.clipped_second_moment_bin_endpoint_upper[
                                        repeat, index
                                    ].item()
                                ),
                                "exact_second_moment_sum_over_B0": second_target,
                                "second_moment_midpoint_error": (
                                    second_estimate - second_target
                                ),
                                "second_moment_midpoint_absolute_error": abs(
                                    second_estimate - second_target
                                ),
                                "second_moment_midpoint_relative_error": (
                                    None
                                    if abs(second_target) <= 1e-15
                                    else abs(second_estimate - second_target)
                                    / abs(second_target)
                                ),
                                "first_moment_variance": float(
                                    mean_variance[index].item()
                                ),
                                "mean_square_raw": float(
                                    squared.raw_square[repeat, index].item()
                                ),
                                "mean_square_debiased": float(
                                    squared.analytically_debiased_square[
                                        repeat, index
                                    ].item()
                                ),
                                "mean_square_confidence_lower": float(
                                    squared.confidence_lower_square[
                                        repeat, index
                                    ].item()
                                ),
                                "rho_raw_square": float(
                                    noisy_objectives_raw.rho_fixed[
                                        repeat, index
                                    ].item()
                                ),
                                "rho_debiased": float(
                                    noisy_objectives_debiased.rho_fixed[
                                        repeat, index
                                    ].item()
                                ),
                                "rho_confidence_lower": float(
                                    noisy_objectives_lcb.rho_fixed[
                                        repeat, index
                                    ].item()
                                ),
                                "projected_plugin_first_moment_sum_over_B0": float(
                                    projected["clipped_first_moment"][
                                        repeat, index
                                    ].item()
                                ),
                                "projected_plugin_second_moment_sum_over_B0": float(
                                    projected[
                                        "clipped_second_moment_midpoint"
                                    ][repeat, index].item()
                                ),
                                "rho_projected_plugin": float(
                                    projected_objectives.rho_fixed[
                                        repeat, index
                                    ].item()
                                ),
                                "exact_Q_fixed_actual": exact_q_value,
                                "Q_fixed_raw_square": q_raw_value,
                                "Q_fixed_debiased": q_debiased_value,
                                "Q_fixed_confidence_lower": q_lcb_value,
                                "Q_fixed_projected_plugin": q_projected_value,
                                "Q_fixed_raw_error": q_raw_value - exact_q_value,
                                "Q_fixed_debiased_error": (
                                    q_debiased_value - exact_q_value
                                ),
                                "Q_fixed_confidence_lower_error": (
                                    q_lcb_value - exact_q_value
                                ),
                                "Q_fixed_projected_error": (
                                    q_projected_value - exact_q_value
                                ),
                                "exact_rho_fixed_actual": exact_rho_value,
                                "rho_raw_error": finite_or_none(
                                    noisy_objectives_raw.rho_fixed[
                                        repeat, index
                                    ].item()
                                    - exact_rho_value
                                ),
                                "rho_debiased_error": finite_or_none(
                                    noisy_objectives_debiased.rho_fixed[
                                        repeat, index
                                    ].item()
                                    - exact_rho_value
                                ),
                                "rho_confidence_lower_error": finite_or_none(
                                    noisy_objectives_lcb.rho_fixed[
                                        repeat, index
                                    ].item()
                                    - exact_rho_value
                                ),
                                "rho_projected_error": finite_or_none(
                                    projected_objectives.rho_fixed[
                                        repeat, index
                                    ].item()
                                    - exact_rho_value
                                ),
                                "selected_by_raw_square": bool(
                                    int(raw_optima.indices[repeat].item()) == index
                                ),
                                "selected_by_analytically_debiased": bool(
                                    int(debiased_optima.indices[repeat].item())
                                    == index
                                ),
                                "selected_by_confidence_lower": bool(
                                    int(lcb_optima.indices[repeat].item()) == index
                                ),
                                "selected_by_projected_plugin": bool(
                                    int(projected_optima.indices[repeat].item())
                                    == index
                                ),
                            }
                        )
                tensors.update(
                    {
                        "analysis/signed_joint_standard_normals.pt": simulation.standard_normals.detach().cpu(),
                        "analysis/signed_joint_releases.pt": simulation.releases.detach().cpu(),
                    }
                )
                noisy_report = {
                    "reconstruction_level": simulation.reconstruction_level,
                    "conditional_scope": "fixed realized batch; Gaussian randomness only",
                    "realized_mass_B_over_B0": realized_batch_size
                    / expected_batch_size,
                    "coordinate_noise_std": simulation.coordinate_noise_std,
                    "joint_dimension": 1 + 2 * num_bins,
                    "privacy_accountant_calls": simulation.privacy_accountant_calls,
                    "analytic_covariance_scope": operator.covariance_claim,
                    "cdf_projection": {
                        "enabled": bool(self.args.signed_oracle_cdf_projection),
                        "claim": projected["statistical_claim"],
                        "repeats": projected["cdf_repeats"],
                    },
                    "selected_thresholds": {
                        "raw_square": raw_optima.thresholds,
                        "analytically_debiased": debiased_optima.thresholds,
                        "confidence_lower": lcb_optima.thresholds,
                        "projected_plugin": projected_optima.thresholds,
                    },
                    "selection_accuracy_vs_raw_exact_visible": {
                        "raw_square": noisy_selection_metrics(raw_optima),
                        "analytically_debiased": noisy_selection_metrics(
                            debiased_optima
                        ),
                        "confidence_lower": noisy_selection_metrics(lcb_optima),
                        "projected_plugin": noisy_selection_metrics(
                            projected_optima
                        ),
                    },
                    "selected_pairs_by_repeat": noisy_selected_pairs,
                    "rows": noisy_reconstruction_rows,
                }

            surface_reports, surface_tensors = (
                self._signed_oracle_loss_surface_reports(
                    model,
                    coefficients=coefficients,
                    random_seeds=random_seeds,
                    frozen=frozen,
                    frozen_train_batches=frozen_train_batches,
                    probe_batches=probe_batches,
                    thresholds=loss_thresholds,
                    learning_rates=learning_rates,
                    noise_seed=diagnostic_seed ^ 0x4C4F5353,
                )
            )
            tensors.update(surface_tensors)

            direction_geometry: Optional[Dict[str, Any]] = None
            if bool(self.args.signed_oracle_compute_quadratic_fit):
                if "plain_directional_step" not in next(
                    iter(surface_reports.values())
                ):
                    direction_geometry = {
                        "valid": False,
                        "reason": (
                            "plain_directional_step surface required for theory geometry"
                        ),
                    }
                else:
                    direction_geometry = self._signed_oracle_direction_geometry(
                        model,
                        random_seeds=random_seeds,
                        frozen=frozen,
                        frozen_train_batches=frozen_train_batches,
                        probe_batches=probe_batches,
                        plain_surface_reports=surface_reports,
                    )

            # Assemble exact per-C rows after the loss surface so empirical eta
            # optima and regret can be placed beside the theoretical curves.
            primary_mode = (
                "plain_directional_step"
                if "plain_directional_step"
                in surface_reports["fixed_public_probe"]
                else "native_optimizer_step"
            )
            primary_surface = surface_reports["fixed_public_probe"][primary_mode]
            empirical_eta_by_c = {
                float(row["threshold"]): row
                for row in primary_surface[
                    "empirical_eta_optimum_per_threshold"
                ]
            }
            def lookup_threshold(mapping, threshold):
                """Lookup numerically identical configured C spellings safely."""

                direct = mapping.get(float(threshold))
                if direct is not None:
                    return direct
                return next(
                    (
                        value
                        for candidate, value in mapping.items()
                        if math.isclose(
                            float(candidate),
                            float(threshold),
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    ),
                    None,
                )
            empirical_flip_cell_by_c = {
                float(cell["threshold"]): cell
                for cell in primary_surface["surface_summary"]
                if int(cell["learning_rate_index"]) == 0
            }
            anchor_index = min(
                range(len(full_thresholds)),
                key=lambda index: abs(
                    full_thresholds[index] - observation_threshold
                ),
            )
            anchor_factor = float(
                raw.objectives.lr_factor_fixed_standard[anchor_index].item()
            )
            sign_check = sign_consistency(
                raw.objectives.aggregate_mean_b0,
                raw.objectives.aggregate_mean_b0[anchor_index],
            )
            anchor_thresholds = (
                0.5 * observation_threshold,
                observation_threshold,
                2.0 * observation_threshold,
            )
            anchor_names = ("half_C_obs", "baseline_C_obs", "double_C_obs")
            anchor_curve = raw_exact_empirical_b(
                scales,
                torch.tensor(
                    anchor_thresholds,
                    dtype=torch.float64,
                    device=scales.device,
                ),
                expected_batch_size=expected_batch_size,
                noise_multiplier=noise_multiplier,
            )
            anchor_factors = anchor_curve.objectives.lr_factor_fixed_standard
            anchor_sign_checks = [
                sign_consistency(
                    raw.objectives.aggregate_mean_b0,
                    anchor_curve.objectives.aggregate_mean_b0[anchor_position],
                )
                for anchor_position in range(len(anchor_thresholds))
            ]
            fd_d = None
            fd_h = None
            if (
                direction_geometry is not None
                and direction_geometry.get("fixed_public_probe") is not None
            ):
                fd_report = direction_geometry["fixed_public_probe"][
                    "finite_difference"
                ]
                fd_d = fd_report["directional_derivative_stability"]["mean"]
                fd_h = fd_report["directional_curvature_stability"]["mean"]

            exact_rows: List[Dict[str, Any]] = []
            unclipped_realized_mean = float(scales.to(torch.float64).mean().item())
            frozen_probe_loss = primary_surface["references"]["frozen_theta"][
                "loss"
            ]
            for index, threshold in enumerate(full_thresholds):
                factor = float(
                    raw.objectives.lr_factor_fixed_standard[index].item()
                )
                anchor_valid = bool(
                    sign_check.valid_for_positive_lr_transfer[index].item()
                ) and math.isfinite(anchor_factor) and abs(anchor_factor) > 1e-15
                eta_pred = (
                    anchor_learning_rate * factor / anchor_factor
                    if anchor_valid and math.isfinite(factor)
                    else None
                )
                anchor_sensitivity = {}
                for anchor_position, (anchor_name, anchor_threshold) in enumerate(
                    zip(anchor_names, anchor_thresholds)
                ):
                    alternative_factor = float(
                        anchor_factors[anchor_position].item()
                    )
                    sign_valid = bool(
                        anchor_sign_checks[
                            anchor_position
                        ].valid_for_positive_lr_transfer[index].item()
                    )
                    factor_finite = math.isfinite(factor)
                    anchor_factor_valid = math.isfinite(
                        alternative_factor
                    ) and abs(alternative_factor) > 1e-15
                    alternative_valid = (
                        sign_valid and factor_finite and anchor_factor_valid
                    )
                    invalid_reasons = []
                    if not sign_valid:
                        invalid_reasons.append("sign_inconsistent")
                    if not factor_finite:
                        invalid_reasons.append("candidate_lr_factor_non_finite")
                    if not anchor_factor_valid:
                        invalid_reasons.append("anchor_lr_factor_near_zero_or_non_finite")
                    anchor_sensitivity[anchor_name] = {
                        "anchor_threshold": float(anchor_threshold),
                        "anchor_learning_rate": anchor_learning_rate,
                        "anchor_lr_factor": alternative_factor,
                        "valid": alternative_valid,
                        "invalid_reasons": invalid_reasons,
                        "predicted_eta": (
                            anchor_learning_rate * factor / alternative_factor
                            if alternative_valid and math.isfinite(factor)
                            else None
                        ),
                    }
                quadratic = None
                if fd_d is not None and fd_h is not None:
                    quadratic = eta_quad_from_geometry(
                        fd_d,
                        float(raw.objectives.aggregate_mean_b0[index].item()),
                        fd_h,
                        float(raw.objectives.q_fixed[index].item()),
                    ).as_report()
                empirical = lookup_threshold(
                    empirical_eta_by_c, float(threshold)
                )
                empirical_eta = (
                    None
                    if empirical is None
                    else empirical.get("learning_rate")
                )
                empirical_eta_at_edge = (
                    None
                    if empirical is None
                    else empirical.get("learning_rate_at_grid_edge")
                )
                empirical_eta_at_lower_edge = (
                    None
                    if empirical is None
                    or empirical.get("learning_rate_index") is None
                    else int(empirical["learning_rate_index"]) == 0
                )
                empirical_eta_at_upper_edge = (
                    None
                    if empirical is None
                    or empirical.get("learning_rate_index") is None
                    else int(empirical["learning_rate_index"])
                    == len(learning_rates) - 1
                )
                if quadratic is not None:
                    quadratic_eta = quadratic.get("eta_quad")
                    quadratic["ratio_to_empirical_eta_optimum"] = (
                        None
                        if quadratic_eta is None
                        or empirical_eta is None
                        or float(empirical_eta) <= 0.0
                        else float(quadratic_eta) / float(empirical_eta)
                    )
                    quadratic["absolute_log_eta_error"] = (
                        None
                        if quadratic_eta is None
                        or float(quadratic_eta) <= 0.0
                        or empirical_eta is None
                        or float(empirical_eta) <= 0.0
                        else abs(
                            math.log(float(quadratic_eta) / float(empirical_eta))
                        )
                    )
                for anchor_result in anchor_sensitivity.values():
                    predicted = anchor_result["predicted_eta"]
                    anchor_result["ratio_to_empirical_eta_optimum"] = (
                        None
                        if predicted is None
                        or empirical_eta is None
                        or float(empirical_eta) <= 0.0
                        else float(predicted) / float(empirical_eta)
                    )
                    anchor_result["absolute_log_eta_error"] = (
                        None
                        if predicted is None
                        or float(predicted) <= 0.0
                        or empirical_eta is None
                        or float(empirical_eta) <= 0.0
                        else abs(math.log(float(predicted) / float(empirical_eta)))
                    )
                    anchor_result["empirical_eta_optimum_at_grid_edge"] = (
                        empirical_eta_at_edge
                    )
                    anchor_result["valid_for_anchor_accuracy_claim"] = bool(
                        anchor_result["valid"]
                        and empirical_eta_at_edge is not True
                    )
                    if empirical_eta_at_edge is True:
                        anchor_result["invalid_reasons"].append(
                            "empirical_eta_optimum_at_grid_edge"
                        )
                flip_cell = lookup_threshold(
                    empirical_flip_cell_by_c, float(threshold)
                )
                empirical_flip = (
                    None
                    if flip_cell is None
                    else flip_cell.get(
                        "probability_noisy_aggregate_sign_flip"
                    )
                )
                flip_count = (
                    0 if flip_cell is None else int(flip_cell["valid_draw_count"])
                )
                exact_flip = float(
                    reliability.exact_gaussian_sign_flip_probability[
                        index
                    ].item()
                )
                flip_mc_se = (
                    None
                    if empirical_flip is None or flip_count <= 0
                    else math.sqrt(
                        float(empirical_flip)
                        * (1.0 - float(empirical_flip))
                        / flip_count
                    )
                )
                cantelli_fixed = float(
                    reliability.cantelli_fixed_upper_bound[index].item()
                )
                exact_rows.append(
                    {
                        "reconstruction_level": "raw_exact_empirical_B",
                        "threshold_index": index,
                        "threshold": float(threshold),
                        "threshold_ratio_to_C_obs": float(
                            threshold / observation_threshold
                        ),
                        "inside_signed_observation_window": bool(
                            threshold <= observation_threshold * (1.0 + 1e-12)
                        ),
                        "clipped_mean_empirical_B": float(
                            raw.clipped_mean_empirical_b[index].item()
                        ),
                        "clipped_second_moment_empirical_B": float(
                            raw.clipped_second_moment_empirical_b[index].item()
                        ),
                        "aggregate_mean_sum_over_B0": float(
                            raw.objectives.aggregate_mean_b0[index].item()
                        ),
                        "noise_variance": float(
                            raw.objectives.noise_variance[index].item()
                        ),
                        "Q_fixed_actual": float(
                            raw.objectives.q_fixed[index].item()
                        ),
                        "rho_fixed_actual": float(
                            raw.objectives.rho_fixed[index].item()
                        ),
                        "Q_iid_fixed_B_proxy": float(
                            raw.objectives.q_iid_fixed_b_proxy[index].item()
                        ) if iid_proxy_enabled else None,
                        "rho_iid_fixed_B_proxy": float(
                            raw.objectives.rho_iid_fixed_b_proxy[index].item()
                        ) if iid_proxy_enabled else None,
                        "lr_factor_fixed_standard": factor,
                        "lr_factor_iid_standard": float(
                            raw.objectives.lr_factor_iid_standard[index].item()
                        ) if iid_proxy_enabled else None,
                        "anchor_sign_valid": anchor_valid,
                        "same_sign_as_unclipped_realized_batch_mean": (
                            float(raw.clipped_mean_empirical_b[index].item())
                            * unclipped_realized_mean
                            > 0.0
                        ),
                        "descent_sign_consistent_with_directional_derivative": (
                            None
                            if fd_d is None
                            else fd_d
                            * float(raw.objectives.aggregate_mean_b0[index].item())
                            > 0.0
                        ),
                        "same_sign_as_empirical_loss_decreasing_direction": (
                            None
                            if fd_d is None or abs(float(fd_d)) <= 1e-15
                            else fd_d
                            * float(raw.objectives.aggregate_mean_b0[index].item())
                            > 0.0
                        ),
                        "anchor_predicted_eta": eta_pred,
                        "anchor_sensitivity": anchor_sensitivity,
                        "quadratic_eta_prediction": quadratic,
                        "exact_gaussian_sign_flip_probability": exact_flip,
                        "empirical_gaussian_sign_flip_probability": empirical_flip,
                        "empirical_flip_valid_draw_count": flip_count,
                        "empirical_flip_monte_carlo_standard_error": flip_mc_se,
                        "empirical_minus_exact_flip_probability": (
                            None
                            if empirical_flip is None
                            else float(empirical_flip) - exact_flip
                        ),
                        "exact_flip_within_empirical_normal_95_interval": (
                            None
                            if empirical_flip is None or flip_mc_se is None
                            else abs(float(empirical_flip) - exact_flip)
                            <= 1.96 * flip_mc_se + 1e-15
                        ),
                        "cantelli_fixed_upper_bound": cantelli_fixed,
                        "cantelli_covers_exact_gaussian_flip": bool(
                            exact_flip <= cantelli_fixed + 1e-12
                        ),
                        "cantelli_covers_empirical_flip": (
                            None
                            if empirical_flip is None
                            else float(empirical_flip)
                            <= cantelli_fixed + 1e-12
                        ),
                        "cantelli_iid_proxy_upper_bound": float(
                            reliability.cantelli_iid_proxy_upper_bound[index].item()
                        ) if iid_proxy_enabled else None,
                        "empirical_eta_optimum": (
                            empirical_eta
                        ),
                        "empirical_minimum_expected_loss": (
                            None if empirical is None else empirical.get("mean_loss")
                        ),
                        "empirical_eta_optimum_at_grid_edge": empirical_eta_at_edge,
                        "empirical_eta_optimum_at_lower_grid_boundary": (
                            empirical_eta_at_lower_edge
                        ),
                        "empirical_eta_optimum_at_upper_grid_boundary": (
                            empirical_eta_at_upper_edge
                        ),
                        "empirical_best_eta_decreases_probe_loss": (
                            None
                            if empirical is None
                            or frozen_probe_loss is None
                            or empirical.get("mean_loss") is None
                            else float(empirical["mean_loss"])
                            < float(frozen_probe_loss)
                        ),
                    }
                )

            valid_loss_by_c = {
                float(row["threshold"]): float(row["mean_loss"])
                for row in primary_surface[
                    "empirical_eta_optimum_per_threshold"
                ]
                if row.get("valid") and row.get("mean_loss") is not None
            }
            empirical_loss_curve = torch.tensor(
                [
                    valid_loss_by_c.get(float(threshold), float("nan"))
                    for threshold in loss_thresholds
                ],
                dtype=torch.float64,
                device=scales.device,
            )
            loss_right_censoring = (
                empirical_eta_optimized_loss_right_censoring_summary(
                    loss_c,
                    empirical_loss_curve,
                    observation_threshold=observation_threshold,
                )
            )
            empirical_joint = primary_surface["empirical_joint_optimum"]
            exact_selected_c = full_rho_selected_c
            exact_selected_loss = lookup_threshold(
                valid_loss_by_c, exact_selected_c
            )
            empirical_selected_c = (
                None
                if empirical_joint is None
                else float(empirical_joint["threshold"])
            )
            empirical_min_loss = (
                None
                if empirical_joint is None
                else float(empirical_joint["mean_loss"])
            )
            epsilon_loss = (
                None
                if empirical_min_loss is None
                else 0.01 * max(abs(empirical_min_loss), 1e-12)
            )
            visible_loss_rows = [
                (float(threshold), valid_loss_by_c[float(threshold)])
                for threshold in loss_thresholds
                if threshold <= observation_threshold * (1.0 + 1e-12)
                if float(threshold) in valid_loss_by_c
            ]
            if not visible_loss_rows or empirical_min_loss is None:
                bin_aligned_loss_censoring = {
                    "valid": False,
                    "reason": "no_valid_bin_aligned_eta_optimized_loss",
                }
            else:
                visible_best_c, visible_best_loss = min(
                    visible_loss_rows, key=lambda item: (item[1], item[0])
                )
                right_c, right_loss = visible_loss_rows[-1]
                still_decreasing = (
                    len(visible_loss_rows) >= 2
                    and right_loss < visible_loss_rows[-2][1] - 1e-12
                )
                bin_aligned_loss_censoring = {
                    "valid": True,
                    "restriction": (
                        "sparse model-loss grid candidates at or below C_obs; "
                        "K-bin boundaries remain in the reconstruction grid"
                    ),
                    "full_grid_optimum_threshold": empirical_selected_c,
                    "full_grid_optimum_loss": empirical_min_loss,
                    "restricted_optimum_threshold": visible_best_c,
                    "restricted_optimum_loss": visible_best_loss,
                    "restricted_optimum_at_C_obs": math.isclose(
                        visible_best_c,
                        observation_threshold,
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    ),
                    "restricted_optimum_at_left_boundary": math.isclose(
                        visible_best_c,
                        visible_loss_rows[0][0],
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    ),
                    "loss_still_decreasing_at_C_obs": still_decreasing,
                    "loss_regret_from_bin_aligned_restriction": (
                        visible_best_loss - empirical_min_loss
                    ),
                    "visible_right_boundary_threshold": right_c,
                    "visible_right_boundary_loss": right_loss,
                    "visible_candidate_count": len(visible_loss_rows),
                }

            # Boundary hits make a finite-grid optimum censored rather than a
            # well-identified optimum.  Preserve the older aggregate edge flag
            # while adding explicit lower/upper sides for C and eta.
            eta_boundary_rows = []
            for row in primary_surface[
                "empirical_eta_optimum_per_threshold"
            ]:
                eta_index = row.get("learning_rate_index")
                lower_hit = bool(eta_index == 0) if eta_index is not None else None
                upper_hit = (
                    bool(eta_index == len(learning_rates) - 1)
                    if eta_index is not None
                    else None
                )
                row["learning_rate_at_lower_grid_boundary"] = lower_hit
                row["learning_rate_at_upper_grid_boundary"] = upper_hit
                eta_boundary_rows.append(
                    {
                        "threshold": float(row["threshold"]),
                        "valid": bool(row.get("valid")),
                        "selected_learning_rate": row.get("learning_rate"),
                        "at_lower_boundary": lower_hit,
                        "at_upper_boundary": upper_hit,
                    }
                )
            joint_c_index = (
                None
                if empirical_joint is None
                else int(empirical_joint["threshold_index"])
            )
            joint_eta_index = (
                None
                if empirical_joint is None
                else int(empirical_joint["learning_rate_index"])
            )
            if empirical_joint is not None:
                empirical_joint["threshold_at_lower_grid_boundary"] = bool(
                    joint_c_index == 0
                )
                empirical_joint["threshold_at_upper_grid_boundary"] = bool(
                    joint_c_index == len(loss_thresholds) - 1
                )
                empirical_joint["learning_rate_at_lower_grid_boundary"] = bool(
                    joint_eta_index == 0
                )
                empirical_joint["learning_rate_at_upper_grid_boundary"] = bool(
                    joint_eta_index == len(learning_rates) - 1
                )
            valid_eta_boundary_rows = [
                row for row in eta_boundary_rows if row["valid"]
            ]
            grid_boundary_diagnostics = {
                "loss_C_grid": {
                    "minimum": float(loss_thresholds[0]),
                    "maximum": float(loss_thresholds[-1]),
                    "joint_optimum_at_lower_boundary": (
                        None if empirical_joint is None else bool(joint_c_index == 0)
                    ),
                    "joint_optimum_at_upper_boundary": (
                        None
                        if empirical_joint is None
                        else bool(joint_c_index == len(loss_thresholds) - 1)
                    ),
                    "raw_rho_full_optimum_at_left_boundary": bool(
                        full_rho_optimum.at_left_boundary.item()
                    ),
                    "raw_rho_full_optimum_at_right_boundary": bool(
                        full_rho_optimum.at_right_boundary.item()
                    ),
                    "raw_rho_visible_optimum_at_left_boundary": bool(
                        raw_visible_rho_optimum.at_left_boundary.item()
                    ),
                    "raw_rho_visible_optimum_at_right_boundary": bool(
                        raw_visible_rho_optimum.at_right_boundary.item()
                    ),
                },
                "eta_grid": {
                    "minimum": float(learning_rates[0]),
                    "maximum": float(learning_rates[-1]),
                    "joint_optimum_at_lower_boundary": (
                        None
                        if empirical_joint is None
                        else bool(joint_eta_index == 0)
                    ),
                    "joint_optimum_at_upper_boundary": (
                        None
                        if empirical_joint is None
                        else bool(joint_eta_index == len(learning_rates) - 1)
                    ),
                    "valid_threshold_count": len(valid_eta_boundary_rows),
                    "per_C_lower_boundary_hit_count": sum(
                        row["at_lower_boundary"] is True
                        for row in valid_eta_boundary_rows
                    ),
                    "per_C_upper_boundary_hit_count": sum(
                        row["at_upper_boundary"] is True
                        for row in valid_eta_boundary_rows
                    ),
                    "per_C_rows": eta_boundary_rows,
                },
                "interpretation": (
                    "a boundary hit is grid censoring and cannot be reported as "
                    "an identified unconstrained optimum"
                ),
            }
            loss_ranked_c = [
                threshold
                for threshold, _loss in sorted(
                    valid_loss_by_c.items(), key=lambda item: (item[1], item[0])
                )
            ]
            rho_ranked_c = [
                float(full_thresholds[index])
                for index in sorted(
                    range(len(full_thresholds)),
                    key=lambda candidate_index: (
                        -float(raw.objectives.rho_fixed[candidate_index].item()),
                        float(full_thresholds[candidate_index]),
                    ),
                )
                if float(full_thresholds[index]) in valid_loss_by_c
            ]
            top_k_overlap = {}
            for requested_k in (1, 3, 5):
                k = min(requested_k, len(loss_ranked_c), len(rho_ranked_c))
                top_k_overlap[str(requested_k)] = (
                    None
                    if k == 0
                    else len(set(loss_ranked_c[:k]) & set(rho_ranked_c[:k])) / k
                )
            exact_vs_loss_selection = {
                "exact_grid_equality": (
                    None
                    if empirical_selected_c is None
                    else math.isclose(
                        exact_selected_c,
                        empirical_selected_c,
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                ),
                "absolute_log_C_distance": (
                    None
                    if empirical_selected_c is None
                    else abs(math.log(exact_selected_c / empirical_selected_c))
                ),
                "top_k_overlap": top_k_overlap,
                "best_eta_loss_regret": (
                    None
                    if exact_selected_loss is None or empirical_min_loss is None
                    else exact_selected_loss - empirical_min_loss
                ),
                "relative_one_percent_epsilon": epsilon_loss,
                "selected_C_in_epsilon_near_optimal_loss_set": (
                    None
                    if exact_selected_loss is None
                    or empirical_min_loss is None
                    or epsilon_loss is None
                    else exact_selected_loss <= empirical_min_loss + epsilon_loss
                ),
            }

            # Place every per-C reconstruction beside the empirical loss
            # target.  These fields make moment accuracy and decision utility
            # independently aggregatable across checkpoints.
            for row in exact_rows:
                threshold = float(row["threshold"])
                selected_loss = lookup_threshold(valid_loss_by_c, threshold)
                row["one_step_loss_at_empirical_best_grid_eta"] = selected_loss
                row["one_step_loss_regret_at_empirical_best_grid_eta"] = (
                    None
                    if selected_loss is None or empirical_min_loss is None
                    else selected_loss - empirical_min_loss
                )
            if noiseless_report is not None:
                for row in noiseless_report["rows"]:
                    threshold = float(row["threshold"])
                    selected_loss = lookup_threshold(
                        valid_loss_by_c, threshold
                    )
                    row["one_step_loss_at_empirical_best_grid_eta"] = selected_loss
                    row["one_step_loss_regret_at_empirical_best_grid_eta"] = (
                        None
                        if selected_loss is None or empirical_min_loss is None
                        else selected_loss - empirical_min_loss
                    )

            def selected_threshold_loss_metrics(values):
                finite_values = [
                    float(value)
                    for value in values
                    if math.isfinite(float(value))
                ]
                regrets = [
                    valid_loss_by_c[value] - empirical_min_loss
                    for value in finite_values
                    if value in valid_loss_by_c and empirical_min_loss is not None
                ]
                ranks = {
                    threshold: rank + 1
                    for rank, threshold in enumerate(loss_ranked_c)
                }
                log_errors = (
                    []
                    if empirical_selected_c is None
                    else [
                        abs(math.log(value / empirical_selected_c))
                        for value in finite_values
                    ]
                )
                return {
                    "repeat_count": len(finite_values),
                    "exact_loss_grid_match_rate": (
                        None
                        if not finite_values or empirical_selected_c is None
                        else sum(
                            math.isclose(
                                value,
                                empirical_selected_c,
                                rel_tol=1e-9,
                                abs_tol=1e-12,
                            )
                            for value in finite_values
                        )
                        / len(finite_values)
                    ),
                    "top_k_loss_hit_rate": {
                        str(k): (
                            None
                            if not finite_values
                            else sum(ranks.get(value, math.inf) <= k for value in finite_values)
                            / len(finite_values)
                        )
                        for k in (1, 3, 5)
                    },
                    "epsilon_near_optimal_loss_hit_rate": (
                        None
                        if not regrets or epsilon_loss is None
                        else sum(regret <= epsilon_loss for regret in regrets)
                        / len(regrets)
                    ),
                    "mean_best_eta_loss_regret": (
                        None if not regrets else math.fsum(regrets) / len(regrets)
                    ),
                    "median_best_eta_loss_regret": (
                        None if not regrets else float(np.median(regrets))
                    ),
                    "median_absolute_log_C_distance_to_loss_optimum": (
                        None if not log_errors else float(np.median(log_errors))
                    ),
                }

            if noisy_report is not None:
                noisy_loss_metrics = {}
                noisy_rho_spearman = {}
                exact_visible_rho_values = [
                    float(value)
                    for value in raw_visible.objectives.rho_fixed.detach()
                    .cpu()
                    .tolist()
                ]
                for method_name, optimum in noisy_optimum_objects.items():
                    selected_values = [
                        float(visible_thresholds[int(index)])
                        for index, valid in zip(
                            optimum.indices.detach().cpu().tolist(),
                            optimum.valid.detach().cpu().tolist(),
                        )
                        if bool(valid)
                    ]
                    noisy_loss_metrics[method_name] = (
                        selected_threshold_loss_metrics(selected_values)
                    )
                    curve = noisy_objective_curves[method_name].rho_fixed
                    per_repeat_correlation = [
                        self._signed_oracle_spearman(
                            [float(value) for value in curve[repeat].detach().cpu().tolist()],
                            exact_visible_rho_values,
                        )
                        for repeat in range(curve.shape[0])
                    ]
                    valid_correlations = [
                        value
                        for value in per_repeat_correlation
                        if value is not None and math.isfinite(float(value))
                    ]
                    noisy_rho_spearman[method_name] = {
                        "per_repeat": per_repeat_correlation,
                        "mean": (
                            None
                            if not valid_correlations
                            else math.fsum(valid_correlations)
                            / len(valid_correlations)
                        ),
                        "median": (
                            None
                            if not valid_correlations
                            else float(np.median(valid_correlations))
                        ),
                    }
                for row in noisy_reconstruction_rows:
                    threshold = float(row["threshold"])
                    selected_loss = lookup_threshold(
                        valid_loss_by_c, threshold
                    )
                    row["one_step_loss_at_empirical_best_grid_eta"] = selected_loss
                    row["one_step_loss_regret_at_empirical_best_grid_eta"] = (
                        None
                        if selected_loss is None or empirical_min_loss is None
                        else selected_loss - empirical_min_loss
                    )
                for pair in noisy_report["selected_pairs_by_repeat"]:
                    threshold = float(pair["selected_threshold"])
                    empirical = lookup_threshold(
                        empirical_eta_by_c, threshold
                    )
                    pair["empirical_best_grid_eta"] = (
                        None if empirical is None else empirical.get("learning_rate")
                    )
                    pair["best_grid_eta_expected_loss"] = lookup_threshold(
                        valid_loss_by_c, threshold
                    )
                    pair["best_grid_eta_loss_regret"] = (
                        None
                        if lookup_threshold(valid_loss_by_c, threshold) is None
                        or empirical_min_loss is None
                        else lookup_threshold(valid_loss_by_c, threshold)
                        - empirical_min_loss
                    )
                noisy_report["selection_loss_metrics"] = noisy_loss_metrics
                noisy_report[
                    "spearman_estimated_rho_vs_raw_exact_visible_rho"
                ] = noisy_rho_spearman

            optimized_pairs = [
                (
                    float(row["rho_fixed_actual"]),
                    -float(row["empirical_minimum_expected_loss"]),
                )
                for row in exact_rows
                if row["empirical_minimum_expected_loss"] is not None
            ]
            rho_loss_spearman = self._signed_oracle_spearman(
                [left for left, _right in optimized_pairs],
                [right for _left, right in optimized_pairs],
            )
            optimized_iid_pairs = [
                (
                    float(row["rho_iid_fixed_B_proxy"]),
                    -float(row["empirical_minimum_expected_loss"]),
                )
                for row in exact_rows
                if row["rho_iid_fixed_B_proxy"] is not None
                and row["empirical_minimum_expected_loss"] is not None
            ]
            rho_iid_loss_spearman = self._signed_oracle_spearman(
                [left for left, _right in optimized_iid_pairs],
                [right for _left, right in optimized_iid_pairs],
            )
            previous_mse = realized_batch_oracle_step(
                coefficients,
                expected_batch_size=expected_batch_size,
                noise_multiplier=noise_multiplier,
                c_min=min(full_thresholds),
                c_max=max(full_thresholds),
            )

            def nearest_grid_threshold(value):
                if value is None or not math.isfinite(float(value)):
                    return None
                return min(
                    full_thresholds,
                    key=lambda threshold: (
                        abs(math.log(float(threshold) / float(value))),
                        float(threshold),
                    ),
                )

            surface_cells = {
                (float(cell["threshold"]), float(cell["learning_rate"])): cell
                for cell in primary_surface["surface_summary"]
            }

            def grid_loss_payload(threshold, learning_rate):
                if threshold is None or learning_rate is None:
                    return {
                        "evaluated": False,
                        "reason": "threshold_or_learning_rate_unavailable",
                        "threshold": threshold,
                        "learning_rate": learning_rate,
                    }
                matching = next(
                    (
                        cell
                        for (cell_c, cell_eta), cell in surface_cells.items()
                        if math.isclose(
                            cell_c, float(threshold), rel_tol=1e-9, abs_tol=1e-12
                        )
                        and math.isclose(
                            cell_eta,
                            float(learning_rate),
                            rel_tol=1e-9,
                            abs_tol=1e-18,
                        )
                    ),
                    None,
                )
                if matching is None:
                    return {
                        "evaluated": False,
                        "reason": "off_grid_pair_requires_selected_pair_evaluation",
                        "threshold": float(threshold),
                        "learning_rate": float(learning_rate),
                    }
                mean_loss = matching["loss"]["mean"]
                return {
                    "evaluated": mean_loss is not None,
                    "reason": None if mean_loss is not None else "all_branches_invalid",
                    "threshold": float(threshold),
                    "learning_rate": float(learning_rate),
                    "mean_loss": mean_loss,
                    "standard_error": matching["loss"]["standard_error"],
                    "loss_regret_vs_joint_optimum": (
                        None
                        if mean_loss is None or empirical_min_loss is None
                        else float(mean_loss) - empirical_min_loss
                    ),
                    "probability_one_step_loss_increases": matching[
                        "probability_one_step_loss_increases"
                    ],
                    "probability_sign_flip": matching[
                        "probability_noisy_aggregate_sign_flip"
                    ],
                }

            def noisy_representative(method_name):
                optimum = noisy_optimum_objects.get(method_name)
                if optimum is None:
                    return None, None
                values = [
                    float(visible_thresholds[int(index)])
                    for index, valid in zip(
                        optimum.indices.detach().cpu().tolist(),
                        optimum.valid.detach().cpu().tolist(),
                    )
                    if bool(valid)
                ]
                if not values:
                    return None, None
                counts = {
                    value: values.count(value) for value in sorted(set(values))
                }
                representative = min(
                    counts,
                    key=lambda value: (-counts[value], value),
                )
                distribution = [
                    {
                        "threshold": value,
                        "count": counts[value],
                        "frequency": counts[value] / len(values),
                    }
                    for value in sorted(counts)
                ]
                return representative, distribution

            raw_noisy_c, raw_noisy_distribution = noisy_representative(
                "raw_square"
            )
            debiased_noisy_c, debiased_noisy_distribution = noisy_representative(
                "analytically_debiased"
            )
            lcb_noisy_c, lcb_noisy_distribution = noisy_representative(
                "confidence_lower"
            )
            projected_noisy_c, projected_noisy_distribution = noisy_representative(
                "projected_plugin"
            )

            def representative_noisy_eta(method_name, representative_c):
                if noisy_report is None or representative_c is None:
                    return None, None
                relevant = [
                    row
                    for row in noisy_report["selected_pairs_by_repeat"]
                    if row["method"] == method_name
                    and math.isclose(
                        float(row["selected_threshold"]),
                        float(representative_c),
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                ]
                valid_eta = [
                    float(row["anchor_predicted_eta"])
                    for row in relevant
                    if row.get("anchor_predicted_eta") is not None
                    and math.isfinite(float(row["anchor_predicted_eta"]))
                    and float(row["anchor_predicted_eta"]) > 0.0
                ]
                summary = {
                    "rule": (
                        "median noisy anchor-predicted eta conditional on the "
                        "modal selected C"
                    ),
                    "conditional_repeat_count": len(relevant),
                    "valid_eta_count": len(valid_eta),
                    "invalid_eta_count": len(relevant) - len(valid_eta),
                    "median_eta": (
                        None if not valid_eta else float(np.median(valid_eta))
                    ),
                    "eta_empirical_5th_percentile": (
                        None if not valid_eta else float(np.quantile(valid_eta, 0.05))
                    ),
                    "eta_empirical_95th_percentile": (
                        None if not valid_eta else float(np.quantile(valid_eta, 0.95))
                    ),
                }
                return summary["median_eta"], summary

            raw_noisy_eta, raw_noisy_eta_summary = representative_noisy_eta(
                "raw_square", raw_noisy_c
            )
            debiased_noisy_eta, debiased_noisy_eta_summary = (
                representative_noisy_eta(
                    "analytically_debiased", debiased_noisy_c
                )
            )
            lcb_noisy_eta, lcb_noisy_eta_summary = representative_noisy_eta(
                "confidence_lower", lcb_noisy_c
            )
            projected_noisy_eta, projected_noisy_eta_summary = (
                representative_noisy_eta(
                    "projected_plugin", projected_noisy_c
                )
            )
            method_specs = [
                {
                    "method": "existing_baseline_pair",
                    "requested_threshold": observation_threshold,
                    "selection_distribution": None,
                    "primary_eta_policy": "baseline_eta",
                },
                {
                    "method": "previous_residual_MSE_optimum",
                    "requested_threshold": float(
                        previous_mse.constrained_optimum.threshold
                    ),
                    "selection_distribution": None,
                    "primary_eta_policy": "empirical_best_grid_eta",
                    "definition": (
                        "coefficient residual MSE to unclipped realized-B MeZO; "
                        "continuous optimum mapped to nearest evaluated C"
                    ),
                },
                {
                    "method": "raw_exact_rho_fixed_optimum",
                    "requested_threshold": full_rho_selected_c,
                    "selection_distribution": None,
                    "primary_eta_policy": "anchor_predicted_eta",
                },
                {
                    "method": "raw_exact_rho_iid_fixed_B_proxy_optimum",
                    "requested_threshold": (
                        full_rho_iid_selected_c
                    ),
                    "selection_distribution": None,
                    "primary_eta_policy": "anchor_predicted_eta",
                },
                {
                    "method": "noiseless_K_bin_rho_fixed_optimum",
                    "requested_threshold": (
                        None
                        if noiseless_optimum is None
                        else float(
                            visible_thresholds[
                                int(noiseless_optimum.indices.item())
                            ]
                        )
                    ),
                    "selection_distribution": None,
                    "primary_eta_policy": "anchor_predicted_eta",
                },
                {
                    "method": "noisy_signed_point_debiased_rho_optimum",
                    "requested_threshold": debiased_noisy_c,
                    "selection_distribution": debiased_noisy_distribution,
                    "primary_eta_policy": "anchor_predicted_eta",
                    "representative_rule": "modal selected C across joint-release repeats",
                    "selected_eta_override": debiased_noisy_eta,
                    "selected_eta_summary": debiased_noisy_eta_summary,
                },
                {
                    "method": "noisy_signed_conservative_LCB_rho_optimum",
                    "requested_threshold": lcb_noisy_c,
                    "selection_distribution": lcb_noisy_distribution,
                    "primary_eta_policy": "anchor_predicted_eta",
                    "representative_rule": "modal selected C across joint-release repeats",
                    "selected_eta_override": lcb_noisy_eta,
                    "selected_eta_summary": lcb_noisy_eta_summary,
                },
                {
                    "method": "empirical_one_step_loss_optimum",
                    "requested_threshold": empirical_selected_c,
                    "selection_distribution": None,
                    "primary_eta_policy": "empirical_best_grid_eta",
                },
                # Additional estimators retained so debiasing and PAVA effects
                # cannot be hidden by the eight required headline methods.
                {
                    "method": "noisy_signed_raw_square_rho_optimum",
                    "requested_threshold": raw_noisy_c,
                    "selection_distribution": raw_noisy_distribution,
                    "primary_eta_policy": "anchor_predicted_eta",
                    "representative_rule": "modal selected C across joint-release repeats",
                    "selected_eta_override": raw_noisy_eta,
                    "selected_eta_summary": raw_noisy_eta_summary,
                },
                {
                    "method": "noisy_signed_projected_plugin_rho_optimum",
                    "requested_threshold": projected_noisy_c,
                    "selection_distribution": projected_noisy_distribution,
                    "primary_eta_policy": "anchor_predicted_eta",
                    "representative_rule": "modal selected C across joint-release repeats",
                    "selected_eta_override": projected_noisy_eta,
                    "selected_eta_summary": projected_noisy_eta_summary,
                },
            ]
            exact_row_by_c = {
                float(row["threshold"]): row for row in exact_rows
            }
            method_comparisons = []
            for spec in method_specs:
                requested_threshold = spec.get("requested_threshold")
                evaluated_threshold = nearest_grid_threshold(requested_threshold)
                exact_row = exact_row_by_c.get(evaluated_threshold)
                empirical_at_c = empirical_eta_by_c.get(evaluated_threshold)
                empirical_eta = (
                    None
                    if empirical_at_c is None
                    else empirical_at_c.get("learning_rate")
                )
                if "selected_eta_override" in spec:
                    anchor_eta = spec["selected_eta_override"]
                else:
                    anchor_eta = (
                        None
                        if exact_row is None
                        else exact_row.get("anchor_predicted_eta")
                    )
                quadratic_payload = (
                    None
                    if exact_row is None
                    else exact_row.get("quadratic_eta_prediction")
                )
                quadratic_eta = (
                    None
                    if quadratic_payload is None
                    else quadratic_payload.get("eta_quad")
                )
                method_comparisons.append(
                    {
                        **spec,
                        "valid": evaluated_threshold is not None,
                        "invalid_reason": (
                            None
                            if evaluated_threshold is not None
                            else "selection_method_unavailable_or_invalid"
                        ),
                        "evaluated_threshold": evaluated_threshold,
                        "threshold_mapping_absolute_log_error": (
                            None
                            if evaluated_threshold is None
                            or requested_threshold is None
                            else abs(
                                math.log(
                                    float(evaluated_threshold)
                                    / float(requested_threshold)
                                )
                            )
                        ),
                        "eta_policy_results": {
                            "empirical_best_grid_eta": grid_loss_payload(
                                evaluated_threshold, empirical_eta
                            ),
                            "baseline_eta": grid_loss_payload(
                                evaluated_threshold, anchor_learning_rate
                            ),
                            "anchor_predicted_eta": grid_loss_payload(
                                evaluated_threshold, anchor_eta
                            ),
                            "local_quadratic_eta": grid_loss_payload(
                                evaluated_threshold, quadratic_eta
                            ),
                        },
                    }
                )

            named_policy_pairs: Dict[str, Tuple[float, float]] = {}
            pair_name_by_value: Dict[Tuple[float, float], str] = {}

            def register_policy_pair(threshold, learning_rate):
                if threshold is None or learning_rate is None:
                    return None
                threshold = float(threshold)
                learning_rate = float(learning_rate)
                if (
                    not math.isfinite(threshold)
                    or not math.isfinite(learning_rate)
                    or threshold <= 0.0
                    or learning_rate <= 0.0
                ):
                    return None
                value_key = (threshold, learning_rate)
                existing = pair_name_by_value.get(value_key)
                if existing is not None:
                    return existing
                pair_name = f"selected-pair-{len(named_policy_pairs):03d}"
                named_policy_pairs[pair_name] = value_key
                pair_name_by_value[value_key] = pair_name
                return pair_name

            for method in method_comparisons:
                for policy_payload in method["eta_policy_results"].values():
                    policy_payload["selected_pair_name"] = register_policy_pair(
                        policy_payload.get("threshold"),
                        policy_payload.get("learning_rate"),
                    )

            # H.4 anchor sensitivity is evaluated at the raw-rho-selected C,
            # not merely predicted numerically.  Invalid anchors remain in the
            # report with no registered counterfactual branch.
            anchor_selected_c = full_rho_selected_c
            anchor_selected_row = exact_row_by_c[anchor_selected_c]
            anchor_selected_pair_sensitivity = {}
            for anchor_name, anchor_payload in anchor_selected_row[
                "anchor_sensitivity"
            ].items():
                pair_name = register_policy_pair(
                    anchor_selected_c, anchor_payload.get("predicted_eta")
                )
                anchor_selected_pair_sensitivity[anchor_name] = {
                    **anchor_payload,
                    "selected_threshold": anchor_selected_c,
                    "selected_pair_name": pair_name,
                }

            confirmatory_seed_base = int(
                getattr(
                    self.args,
                    "signed_oracle_confirmatory_seed",
                    int(self.args.signed_oracle_seed) + 1,
                )
            )
            confirmatory_seed_digest = hashlib.blake2b(
                (
                    "signed-oracle-confirmatory-v1:"
                    f"{confirmatory_seed_base}:{state_step}"
                ).encode("utf-8"),
                digest_size=8,
            ).digest()
            confirmatory_noise_seed = (
                int.from_bytes(confirmatory_seed_digest, "big")
                & ((1 << 63) - 1)
            )
            selection_surface_noise_seed = diagnostic_seed ^ 0x4C4F5353
            if confirmatory_noise_seed == selection_surface_noise_seed:
                raise RuntimeError(
                    "confirmatory and selection loss streams unexpectedly collide"
                )

            selected_pair_report, selected_pair_noises = (
                self._signed_oracle_selected_pair_report(
                    model,
                    coefficients=coefficients,
                    random_seeds=random_seeds,
                    frozen=frozen,
                    probe_batches=confirmatory_probe_batches,
                    named_pairs=named_policy_pairs,
                    noise_seed=confirmatory_noise_seed,
                    step_mode=primary_mode,
                )
            )
            selected_pair_report["confirmatory_design"] = {
                "selection_surface_noise_seed": selection_surface_noise_seed,
                "confirmatory_noise_seed": confirmatory_noise_seed,
                "streams_disjoint": True,
                "probe_segments_disjoint": True,
                "selection_surface_probe_batch_count": len(probe_batches),
                "confirmatory_probe_batch_count": len(
                    confirmatory_probe_batches
                ),
                "selection_surface_probe_batches_sha256": (
                    self._oracle_object_sha256(probe_batches)
                ),
                "confirmatory_probe_batches_sha256": (
                    self._oracle_object_sha256(confirmatory_probe_batches)
                ),
                "selection_surface_total_noise_draws": int(
                    self.args.signed_oracle_num_noise_repeats
                ),
                "confirmatory_total_noise_draws": int(
                    getattr(
                        self.args,
                        "signed_oracle_confirmatory_num_noise_repeats",
                        self.args.signed_oracle_num_noise_repeats,
                    )
                ),
                "interpretation": (
                    "selected policies are compared only against one another on "
                    "Gaussian draws and public-probe examples that did not select "
                    "the empirical grid winner; exploratory and confirmatory "
                    "absolute losses are different objectives"
                ),
            }
            tensors[
                "analysis/selected_pair_standard_normals.pt"
            ] = selected_pair_noises
            selected_summary_by_name = {
                str(row["pair_name"]): row
                for row in selected_pair_report["pair_summary"]
            }

            def selected_pair_payload(pair_name):
                if pair_name is None:
                    return None
                row = selected_summary_by_name.get(pair_name)
                if row is None:
                    return None
                result = dict(row)
                result["loss_regret_vs_full_C_eta_grid_optimum"] = None
                result[
                    "loss_regret_vs_full_C_eta_grid_optimum_unavailable_reason"
                ] = (
                    "exploratory full-grid and confirmatory selected-pair losses "
                    "use disjoint public-probe examples and independent Gaussian "
                    "draws, so their absolute means are not a shared objective; "
                    "use mean_loss_regret_vs_joint_best_pair for confirmatory "
                    "same-objective comparisons"
                )
                return result

            for method in method_comparisons:
                for policy_payload in method["eta_policy_results"].values():
                    policy_payload["selected_pair_evaluation"] = (
                        selected_pair_payload(
                            policy_payload.get("selected_pair_name")
                        )
                    )
                primary_policy = method["primary_eta_policy"]
                method["primary_policy_evaluation"] = method[
                    "eta_policy_results"
                ][primary_policy]["selected_pair_evaluation"]
            for anchor_payload in anchor_selected_pair_sensitivity.values():
                anchor_payload["selected_pair_evaluation"] = selected_pair_payload(
                    anchor_payload.get("selected_pair_name")
                )

            loss_rows: List[Dict[str, Any]] = []
            for objective_name, modes in surface_reports.items():
                for step_mode, surface in modes.items():
                    for row in surface["draw_rows"]:
                        loss_rows.append(
                            {
                                "checkpoint_id": f"state-{state_step:06d}",
                                "state_step": state_step,
                                "objective": objective_name,
                                "step_mode": step_mode,
                                "method": "raw_exact_counterfactual_release",
                                **dict(row),
                            }
                        )
            for row in selected_pair_report["draw_rows"]:
                loss_rows.append(
                    {
                        "checkpoint_id": f"state-{state_step:06d}",
                        "state_step": state_step,
                        "objective": "confirmatory_fixed_public_probe",
                        "step_mode": primary_mode,
                        "method": "selected_policy_pair_counterfactual",
                        **dict(row),
                    }
                )

            self._signed_oracle_restore_guard_state(model, frozen)
            restoration_audit = self._signed_oracle_guard_audit(model, frozen)
            if not all(restoration_audit.values()):
                raise RuntimeError(
                    f"signed oracle state restoration failed: {restoration_audit}"
                )

            report = {
                "schema_version": 1,
                "privacy_classification": (
                    "NON_PRIVATE_ORACLE_DIAGNOSTIC_CONTAINS_PRIVATE_TRAINING_STATISTICS"
                ),
                "scientific_scope": (
                    "frozen-state objective, finite-K, and private-like estimation feasibility; "
                    "not an online controller"
                ),
                "checkpoint_context": {
                    "checkpoint_id": f"state-{state_step:06d}",
                    "run_id": os.environ.get("DPAGGZO_RUN_ID"),
                    "trajectory_id": os.environ.get("DPAGGZO_TRAJECTORY_ID"),
                    "lane": os.environ.get("DPAGGZO_LANE"),
                    "state_step": state_step,
                    "mechanism_step_evaluated": state_step + 1,
                    "epoch": (
                        None if self.state.epoch is None else float(self.state.epoch)
                    ),
                    "realized_batch_size": realized_batch_size,
                    "expected_batch_size_B0": expected_batch_size,
                    "realized_mass_B_over_B0": realized_batch_size
                    / expected_batch_size,
                    "observation_threshold_C_obs": observation_threshold,
                    "anchor_learning_rate": anchor_learning_rate,
                    "noise_multiplier": noise_multiplier,
                    "scalar_coordinate_noise_std_at_C_obs": noise_multiplier
                    * observation_threshold
                    / expected_batch_size,
                    "num_bins": num_bins,
                    "direction_seeds": [int(seed) for seed in random_seeds],
                    "diagnostic_seed": diagnostic_seed,
                    "coefficient_shape": list(coefficients.shape),
                    "coefficient_units": (
                        "finite-difference loss derivative after division by n=1; same as C"
                    ),
                    "coefficient_sha256": self._oracle_object_sha256(
                        coefficients.detach().cpu()
                    ),
                    "training_minibatch_sha256": self._oracle_object_sha256(
                        owner_inputs
                    ),
                    "probe_batches_sha256": self._oracle_object_sha256(
                        probe_batches
                    ),
                    "surface_probe_batch_count": len(probe_batches),
                    "confirmatory_probe_batch_count": len(
                        confirmatory_probe_batches
                    ),
                    "confirmatory_probe_batches_sha256": (
                        self._oracle_object_sha256(confirmatory_probe_batches)
                    ),
                    "raw_moment_candidate_count": len(full_thresholds),
                    "signed_reconstruction_candidate_count": len(
                        visible_thresholds
                    ),
                    "sparse_loss_C_candidate_count": len(loss_thresholds),
                    "sparse_loss_C_grid": list(loss_thresholds),
                    "eta_grid": list(learning_rates),
                    "normalization": "sum clipped scales divided by public B0",
                    "noise_variance": "(noise_multiplier*C/B0)^2",
                    "learning_rate_parameterization": "standard",
                    "native_update_order": "directional_step_then_decoupled_weight_decay",
                    "accountant_steps_before_and_after_diagnostic": int(
                        self.privacy_tracker.steps
                    ),
                },
                "raw_exact": {
                    "normalization_layers": {
                        "empirical_moments": "mean over realized B",
                        "actual_fixed_release_mean": "sum over realized B divided by B0",
                        "iid_proxy": (
                            "fixed realized-B analytical proxy; not exact for Poisson sampling"
                            if iid_proxy_enabled
                            else "disabled by signed_oracle_compute_iid_proxy"
                        ),
                    },
                    "rows": exact_rows,
                    "selected_threshold_rho_fixed_full": float(
                        full_rho_selected_c
                    ),
                    "previous_residual_MSE_oracle_threshold": float(
                        previous_mse.constrained_optimum.threshold
                    ),
                    "observation_window_sensitivity_raw_only": {
                        "rows": raw_window_sensitivity,
                        "claim_scope": (
                            "raw exact score/right-censoring sensitivity only; "
                            "does not simulate the alternative joint release or "
                            "add model-loss branches"
                        ),
                    },
                },
                "noiseless_bin": noiseless_report,
                "noisy_reconstruction": noisy_report,
                "loss_surfaces": surface_reports,
                "selected_pair_counterfactuals": selected_pair_report,
                "direction_geometry": direction_geometry,
                "selection_summary": {
                    "empirical_joint_loss_optimum": empirical_joint,
                    "raw_exact_rho_fixed_optimum": float(
                        full_rho_selected_c
                    ),
                    "noiseless_bin_rho_fixed_optimum": (
                        None
                        if noiseless_report is None
                        else noiseless_report["selected_threshold"]
                    ),
                    "spearman_rho_fixed_vs_negative_eta_optimized_loss": rho_loss_spearman,
                    "spearman_rho_iid_fixed_B_proxy_vs_negative_eta_optimized_loss": (
                        rho_iid_loss_spearman
                    ),
                    "raw_exact_rho_vs_empirical_loss_selection": exact_vs_loss_selection,
                    "method_comparisons": method_comparisons,
                    "raw_rho_selected_C_anchor_sensitivity": (
                        anchor_selected_pair_sensitivity
                    ),
                    "method_comparison_contract": (
                        "each selected C is compared under empirical-best-grid, "
                        "baseline, anchor-predicted, and local-quadratic eta using "
                        "exact selected-pair counterfactual branches with paired "
                        "confirmatory CRN disjoint from surface selection"
                    ),
                },
                "grid_boundary_diagnostics": grid_boundary_diagnostics,
                "right_censoring": {
                    **self._signed_oracle_jsonable(censoring),
                    "eta_optimized_one_step_loss": self._signed_oracle_jsonable(
                        loss_right_censoring
                    ),
                    "eta_optimized_one_step_loss_bin_aligned_grid": (
                        bin_aligned_loss_censoring
                    ),
                    "eta_optimized_one_step_loss_sparse_visible_grid": (
                        bin_aligned_loss_censoring
                    ),
                    "rho_fixed_bin_aligned_grid": raw_bin_aligned_rho_censoring,
                },
                "restoration_audit": restoration_audit,
                "limitations": {
                    "poisson": (
                        "Q_iid is a fixed-B proxy; noisy reconstruction conditions on the "
                        "realized batch and isolates Gaussian private-estimation error"
                    ),
                    "optimizer": (
                        "plain directional mode is theory-primary; native mode adds "
                        "learning-rate-dependent decoupled weight decay"
                    ),
                    "right_censoring": "Signed reconstruction identifies only C<=C_obs",
                    "quadratic_curvature": (
                        "local directional estimate, not a certified global smoothness constant"
                    ),
                },
            }
            report = self._signed_oracle_jsonable(report)
            json.dumps(report, allow_nan=False)

            if bool(self.args.signed_oracle_save_raw_scales):
                tensors["analysis/raw_per_example_scales.pt"] = scales.detach().cpu()
            tensors["analysis/probe_batches.pt"] = self._oracle_cpu_clone(
                probe_pool
            )
            output_dir = (
                self.args.output_dir
                if self.args.signed_oracle_output_dir is None
                else self.args.signed_oracle_output_dir
            )
            stage = self._oracle_stage_label(state_step, int(self.state.max_steps))
            snapshot = save_oracle_snapshot(
                output_dir,
                state_step=state_step,
                label=f"signed-{stage}",
                state_semantics=(
                    "theta_after_state_step_committed_updates_after_current_scales_"
                    "measured_before_mechanism_release"
                ),
                reuse_mode=(
                    "owner_only_frozen_counterfactual_replay; never a DP-safe artifact"
                ),
                metadata={
                    "backend": "opt",
                    "study": "signed_slaclip_joint_C_eta_feasibility",
                    "trajectory_id": os.environ.get("DPAGGZO_TRAJECTORY_ID"),
                    "resume_identity": resume_identity,
                    "mechanism_step_evaluated": state_step + 1,
                    "model": str(self.args.model_name),
                    "task": str(self.args.task_name),
                    "num_directions": int(self.args.n),
                    "expected_batch_size": expected_batch_size,
                    "realized_batch_size": realized_batch_size,
                    "noise_multiplier": noise_multiplier,
                    "observation_threshold": observation_threshold,
                    "learning_rate": anchor_learning_rate,
                    "raw_moment_candidate_count": len(full_thresholds),
                    "sparse_loss_candidate_count": len(loss_thresholds),
                    "surface_noise_repeats": int(
                        self.args.signed_oracle_num_noise_repeats
                    ),
                    "confirmatory_noise_repeats": int(
                        getattr(
                            self.args,
                            "signed_oracle_confirmatory_num_noise_repeats",
                            self.args.signed_oracle_num_noise_repeats,
                        )
                    ),
                    "surface_probe_batch_count": len(probe_batches),
                    "confirmatory_probe_batch_count": len(
                        confirmatory_probe_batches
                    ),
                    "raw_scales_saved": bool(
                        self.args.signed_oracle_save_raw_scales
                    ),
                    "accountant_invocations_by_diagnostic": 0,
                    "source_commit": os.environ.get("DPAGGZO_SOURCE_COMMIT"),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                },
                model_saver=lambda directory: self._oracle_model_saver(
                    directory, batch_sampler
                ),
                tensors=tensors,
                json_artifacts={
                    "analysis/signed_oracle_report.json": report,
                },
                text_artifacts={
                    "analysis/loss_surface_replicates.jsonl": self._signed_oracle_jsonl(
                        loss_rows
                    ),
                    "analysis/per_c_summary.jsonl": self._signed_oracle_jsonl(
                        exact_rows
                    ),
                    "analysis/signed_reconstruction.jsonl": self._signed_oracle_jsonl(
                        (
                            ([] if noiseless_report is None else noiseless_report["rows"])
                            + noisy_reconstruction_rows
                        )
                    ),
                    "README.txt": (
                        "OWNER-ONLY NON-PRIVATE SIGNED SLACLIP ORACLE DIAGNOSTIC\n"
                        "The diagnostic reads exact per-example training scales. It does not\n"
                        "call the real Gaussian mechanism or privacy accountant, and its\n"
                        "selected hyperparameters must not be used in a claimed private run.\n"
                    ),
                },
            )
            verification = verify_snapshot(snapshot)
            if not verification.get("ok"):
                raise RuntimeError(
                    f"signed oracle snapshot verification failed: {snapshot}"
                )
            logger.info(
                "Saved verified Signed-SlaClip joint-C/LR oracle state %d at %s",
                state_step,
                snapshot,
            )
            return snapshot
        finally:
            self._signed_oracle_restore_guard_state(model, frozen)
            audit = self._signed_oracle_guard_audit(model, frozen)
            if not all(audit.values()):
                raise RuntimeError(
                    f"signed oracle failed final state restoration: {audit}"
                )
            del frozen
            torch.cuda.empty_cache()

    def _run_oracle_mse_snapshot(
        self,
        model: nn.Module,
        coefficients: torch.Tensor,
        random_seeds: Sequence[int],
        batch_sampler: Any,
    ) -> Path:
        """Evaluate five counterfactual C values without touching training state."""

        state_step = int(self.state.global_step)
        if coefficients.shape[1] == 0:
            raise RuntimeError(
                f"oracle-MSE state {state_step} received an empty Poisson batch"
            )
        if self.dp_mechanism is None or self.privacy_tracker is None:
            raise RuntimeError("oracle-MSE requires an initialized private runtime")

        global_step_before = int(self.state.global_step)
        privacy_steps_before = int(self.privacy_tracker.steps)
        mechanism_state_before = copy.deepcopy(self.dp_mechanism.state_dict())
        global_rng_before = self._oracle_capture_global_rng()
        model_was_training = bool(model.training)
        named_parameters = list(self.named_parameters_to_optim)
        frozen_parameters = [
            parameter.detach().clone(memory_format=torch.preserve_format)
            for _name, parameter in named_parameters
        ]
        probe_batches = self._oracle_probe_batches()
        learning_rate = self._current_mezo_learning_rate()
        seed_digest = hashlib.blake2b(
            f"{int(self.args.oracle_mse_seed)}:state:{state_step}".encode("utf-8"),
            digest_size=8,
        ).digest()
        oracle_noise_seed = int.from_bytes(seed_digest, "big") & ((1 << 63) - 1)
        reference_call_index = 0
        decay_only_call_count = 0

        def evaluate_update(
            update: torch.Tensor,
            *,
            apply_direction_update: bool,
            apply_weight_decay: bool,
        ) -> float:
            self._oracle_restore_parameters(named_parameters, frozen_parameters)
            try:
                if apply_direction_update:
                    self._oracle_apply_update(
                        update,
                        random_seeds,
                        learning_rate,
                        apply_weight_decay=apply_weight_decay,
                    )
                elif apply_weight_decay:
                    self._oracle_apply_weight_decay(learning_rate)
                return self._oracle_probe_loss(model)
            finally:
                self._oracle_restore_parameters(named_parameters, frozen_parameters)
                model.train(model_was_training)

        def branch_loss(update: torch.Tensor) -> float:
            return evaluate_update(
                update,
                apply_direction_update=True,
                apply_weight_decay=True,
            )

        def reference_loss(update: torch.Tensor) -> float:
            nonlocal reference_call_index
            # oracle_shadow calls no-update first, followed by the B0 and
            # realized-B unclipped updates. Only the latter two include the
            # training path's decoupled weight decay.
            apply_direction_update = reference_call_index != 0
            reference_call_index += 1
            return evaluate_update(
                update,
                apply_direction_update=apply_direction_update,
                apply_weight_decay=apply_direction_update,
            )

        def decay_only_loss(update: torch.Tensor) -> float:
            nonlocal decay_only_call_count
            decay_only_call_count += 1
            return evaluate_update(
                update,
                apply_direction_update=False,
                apply_weight_decay=True,
            )

        def direction_weighted_error(coefficient_error: torch.Tensor) -> float:
            return self._oracle_direction_weighted_error(
                coefficient_error,
                random_seeds,
            )

        comparison_multipliers, absolute_thresholds = (
            self._oracle_mse_comparison_grid()
        )
        try:
            shadow = run_shadow_loss_experiment(
                coefficients,
                expected_batch_size=float(self.dp_mechanism.expected_batch_size),
                noise_multiplier=float(self.dp_mechanism.noise_multiplier),
                num_noise_pairs=int(self.args.oracle_mse_noise_pairs),
                noise_seed=oracle_noise_seed,
                branch_loss_callback=branch_loss,
                reference_loss_callback=reference_loss,
                decay_only_loss_callback=decay_only_loss,
                direction_weighted_error_callback=direction_weighted_error,
                primary_reference=str(
                    getattr(
                        self.args,
                        "oracle_mse_primary_reference",
                        "expected_batch_size",
                    )
                ),
                c_min=float(self.args.oracle_mse_c_min),
                c_max=(
                    None
                    if self.args.oracle_mse_c_max is None
                    else float(self.args.oracle_mse_c_max)
                ),
                comparison_multipliers=comparison_multipliers,
                absolute_thresholds=absolute_thresholds,
            )
            if reference_call_index != 3:
                raise RuntimeError("oracle shadow reference callback contract changed")
            if decay_only_call_count != 1:
                raise RuntimeError("oracle shadow decay-only callback contract changed")
            report = dict(shadow.report)
            report["checkpoint_context"] = {
                "state_step": state_step,
                "state_semantics": "theta_after_state_step_committed_private_updates",
                "mechanism_step_evaluated": state_step + 1,
                "direction_seeds": [int(seed) for seed in random_seeds],
                "probe_batches_sha256": self._oracle_object_sha256(probe_batches),
                "learning_rate": learning_rate,
                "weight_decay": float(self.args.weight_decay),
                "model_update_coefficient_dtype": "float32",
                "loss_regret_reference_for_release_only_effect": "decay_only",
                "direction_weighted_parameter_error": (
                    "sum_param_norm_squared_Z_times_float32_coefficient_error; "
                    "multiply by learning_rate_squared for the pre-decay step"
                ),
            }
            # Model branches use torch.manual_seed to replay public directions.
            # Put the real training RNG streams back before serializing the
            # checkpoint so rng_state.pth describes the untouched trajectory.
            self._oracle_restore_global_rng(global_rng_before)
            metadata = self._oracle_snapshot_metadata(
                state_step=state_step,
                batch_sampler=batch_sampler,
                direction_seed_values=random_seeds,
                probe_batches=probe_batches,
                shadow_report=report,
            )
            metadata.update(
                {
                    "mechanism_step_evaluated": state_step + 1,
                    "oracle_noise_seed": oracle_noise_seed,
                    "coefficients_sha256": self._oracle_object_sha256(
                        coefficients.detach().cpu()
                    ),
                    "standard_noises_sha256": self._oracle_object_sha256(
                        shadow.standard_noises.detach().cpu()
                    ),
                    "thresholds": [
                        float(value)
                        for value in shadow.thresholds.detach().cpu().tolist()
                    ],
                    "model_payload_saved": bool(
                        getattr(self.args, "oracle_mse_snapshot_mode", "full")
                        == "full"
                    ),
                }
            )
            label = self._oracle_stage_label(state_step, int(self.state.max_steps))
            full_snapshot = bool(
                getattr(self.args, "oracle_mse_snapshot_mode", "full") == "full"
            )
            snapshot = save_oracle_snapshot(
                self.args.output_dir,
                state_step=state_step,
                label=label,
                state_semantics="theta_after_state_step_committed_private_updates_before_next_release",
                reuse_mode=(
                    (
                        "frozen_shadow_and_fresh_branch_initialization; exact "
                        "trajectory resume requires an explicit audited restore procedure"
                    )
                    if full_snapshot
                    else "analysis_only_statistics_without_model_payload_not_replayable"
                ),
                metadata=metadata,
                model_saver=(
                    (lambda directory: self._oracle_model_saver(directory, batch_sampler))
                    if full_snapshot
                    else None
                ),
                tensors={
                    "analysis/coefficients.pt": coefficients.detach().cpu(),
                    "analysis/standard_noises.pt": shadow.standard_noises.detach().cpu(),
                    "analysis/thresholds.pt": shadow.thresholds.detach().cpu(),
                    "analysis/probe_batches.pt": self._oracle_cpu_clone(probe_batches),
                    "analysis/direction_seeds.pt": torch.tensor(
                        [int(seed) for seed in random_seeds], dtype=torch.int64
                    ),
                },
                json_artifacts={
                    "analysis/shadow_report.json": report,
                    "analysis/checkpoint_notes.json": {
                        "stage": label,
                        "state_step": state_step,
                        "mechanism_step_evaluated": state_step + 1,
                        "primary_question": (
                            "Does the exact coefficient-MSE oracle also minimize "
                            "conditional one-step public-probe loss?"
                        ),
                        "threshold_multipliers": list(comparison_multipliers),
                        "absolute_thresholds": list(absolute_thresholds),
                        "primary_mse_reference": str(
                            getattr(
                                self.args,
                                "oracle_mse_primary_reference",
                                "expected_batch_size",
                            )
                        ),
                        "model_payload_saved": full_snapshot,
                    },
                },
                text_artifacts={
                    "README.txt": (
                        "OWNER-ONLY NON-PRIVATE ORACLE SNAPSHOT\n"
                        "Contains exact signed training coefficients and counterfactual losses.\n"
                        + (
                            "The model directory is reusable for frozen analysis or as an explicit\n"
                            "fresh-branch initialization. Exact private-trajectory resume is not yet\n"
                            "certified by an automated restore test.\n"
                            if full_snapshot
                            else "This lightweight snapshot intentionally omits model weights and is\n"
                            "not replayable; the normal trainer checkpoint preserves the final model.\n"
                        )
                    )
                },
            )
            verification = verify_snapshot(snapshot)
            if not verification.get("ok"):
                raise RuntimeError(f"oracle snapshot verification failed: {snapshot}")
            logger.info(
                "Saved verified oracle-MSE snapshot for state %d at %s",
                state_step,
                snapshot,
            )
            return snapshot
        finally:
            self._oracle_restore_parameters(named_parameters, frozen_parameters)
            model.train(model_was_training)
            self._oracle_restore_global_rng(global_rng_before)
            for (_name, parameter), frozen in zip(named_parameters, frozen_parameters):
                if not torch.equal(parameter.detach(), frozen):
                    raise RuntimeError("oracle shadow failed to restore model parameters")
            if int(self.state.global_step) != global_step_before:
                raise RuntimeError("oracle shadow changed TrainerState.global_step")
            if int(self.privacy_tracker.steps) != privacy_steps_before:
                raise RuntimeError("oracle shadow changed the privacy accountant")
            if not self._oracle_states_equal(
                self.dp_mechanism.state_dict(), mechanism_state_before
            ):
                raise RuntimeError("oracle shadow changed the real DP mechanism state")
            del frozen_parameters
            torch.cuda.empty_cache()

    def _save_oracle_final_snapshot(
        self, model: nn.Module, batch_sampler: Any
    ) -> Optional[Path]:
        if not self._oracle_steps(self.args) or not bool(self.args.oracle_mse_save_final):
            return None
        state_step = int(self.state.global_step)
        configured_max_steps = int(self.state.max_steps)
        if state_step > configured_max_steps:
            logger.warning(
                "Skipping oracle trajectory archive: global_step=%d exceeds max_steps=%d",
                state_step,
                configured_max_steps,
            )
            return None
        is_partial = state_step < configured_max_steps
        if self.privacy_tracker is None or int(self.privacy_tracker.steps) != state_step:
            logger.warning(
                "Skipping %s oracle trajectory archive because accountant steps "
                "do not match global_step=%d",
                "partial" if is_partial else "final",
                state_step,
            )
            return None
        if is_partial:
            logger.warning(
                "Training stopped at global_step=%d before configured max_steps=%d; "
                "saving an explicitly partial oracle trajectory archive",
                state_step,
                configured_max_steps,
            )
        try:
            metadata = self._oracle_snapshot_metadata(
                state_step=state_step,
                batch_sampler=batch_sampler,
                direction_seed_values=None,
                probe_batches=self._oracle_probe_batches_cache,
                shadow_report=None,
            )
            archived_probe_batches = (
                None
                if self._oracle_probe_batches_cache is None
                else {
                    "analysis/probe_batches.pt": self._oracle_cpu_clone(
                        self._oracle_probe_batches_cache
                    )
                }
            )
        except Exception:
            if not is_partial:
                raise
            logger.exception(
                "Could not assemble partial oracle archive metadata at step %d; "
                "skipping the optional archive",
                state_step,
            )
            return None
        metadata.update(
            {
                "archive_role": (
                    "partial_trajectory_state_without_new_oracle_batch"
                    if is_partial
                    else "final_trajectory_state_without_new_oracle_batch"
                ),
                "training_completion_status": (
                    "partial_global_step_below_configured_max_steps"
                    if is_partial
                    else "completed_configured_max_steps"
                ),
                "is_partial_trajectory": is_partial,
                "configured_max_steps": configured_max_steps,
                "completed_steps": state_step,
                "remaining_configured_steps": configured_max_steps - state_step,
                "next_mechanism_step_evaluated": None,
                "model_payload_saved": bool(
                    getattr(self.args, "oracle_mse_snapshot_mode", "full")
                    == "full"
                ),
            }
        )
        full_snapshot = bool(
            getattr(self.args, "oracle_mse_snapshot_mode", "full") == "full"
        )
        snapshot_kwargs = {
            "state_step": state_step,
            "label": "partial" if is_partial else "final",
            "state_semantics": (
                "theta_after_partial_private_training_termination"
                if is_partial
                else "theta_after_all_configured_private_updates"
            ),
            "reuse_mode": (
                (
                    ("partial" if is_partial else "final")
                    + "_frozen_analysis_and_fresh_branch_initialization; exact "
                    "trajectory resume requires an explicit audited restore procedure"
                )
                if full_snapshot
                else "analysis_only_statistics_without_model_payload_not_replayable"
            ),
            "metadata": metadata,
            "model_saver": (
                (lambda directory: self._oracle_model_saver(directory, batch_sampler))
                if full_snapshot
                else None
            ),
            "tensors": archived_probe_batches,
            "json_artifacts": {
                "analysis/checkpoint_notes.json": {
                    "stage": "partial" if is_partial else "final",
                    "state_step": state_step,
                    "configured_max_steps": configured_max_steps,
                    "is_partial_trajectory": is_partial,
                    "training_completion_status": (
                        "partial_global_step_below_configured_max_steps"
                        if is_partial
                        else "completed_configured_max_steps"
                    ),
                    "oracle_evaluated_here": False,
                    "model_payload_saved": full_snapshot,
                    "reason": (
                        "The online oracle uses the already-computed next-step "
                        "coefficients; the archive has no next training batch."
                    ),
                }
            },
        }
        try:
            snapshot = save_oracle_snapshot(
                self.args.output_dir,
                **snapshot_kwargs,
            )
            verify_snapshot(snapshot)
        except Exception:
            if not is_partial:
                raise
            logger.exception(
                "Could not save the partial oracle trajectory archive at step %d; "
                "leaving the completed training state untouched",
                state_step,
            )
            return None
        logger.info(
            "Saved verified %s oracle archive at %s",
            "partial" if is_partial else "final",
            snapshot,
        )
        return snapshot

    @staticmethod
    def _assert_per_example_loss(
        loss: torch.Tensor, batch_name: str, expected_batch_size: int
    ) -> None:
        if not isinstance(loss, torch.Tensor):
            raise TypeError(f"{batch_name} loss must be a torch.Tensor")
        if loss.ndim != 1 or loss.shape[0] != expected_batch_size:
            raise RuntimeError(
                f"{batch_name} loss must have shape [{expected_batch_size}] in DP mode; "
                f"got {tuple(loss.shape)}"
            )
        if not bool(torch.isfinite(loss).all().item()):
            raise RuntimeError(f"{batch_name} loss contains NaN or infinity")

    @staticmethod
    def _private_batch_size(inputs: Dict[str, Any]) -> int:
        if "num_options" not in inputs:
            input_ids = inputs.get("input_ids")
            if not isinstance(input_ids, torch.Tensor) or input_ids.ndim == 0:
                raise RuntimeError("DP batches must contain a batched input_ids tensor")
            return int(input_ids.shape[0])

        values = inputs["num_options"]
        if isinstance(values, torch.Tensor):
            option_counts = [int(value) for value in values.detach().cpu().view(-1)]
        else:
            option_counts = [int(value) for value in values]
        cursor = 0
        examples = 0
        while cursor < len(option_counts):
            count = option_counts[cursor]
            if count <= 0 or cursor + count > len(option_counts):
                raise RuntimeError("num_options does not describe valid example groups")
            if any(value != count for value in option_counts[cursor : cursor + count]):
                raise RuntimeError("num_options is inconsistent within an example group")
            cursor += count
            examples += 1
        return examples

    def _mechanism_state_for_artifact(self) -> Dict[str, Any]:
        state = dict(self.dp_mechanism.state_dict())
        if self._oracle_ceta_controller is not None:
            state[self._ORACLE_CETA_STATE_KEY] = (
                self._oracle_ceta_controller.state_dict()
            )
        if self._period_features_active():
            state[self._PERIOD_STATE_KEY] = self._period_state_for_artifact()
        if self.args.privacy_rng_mode == "system":
            for key in self._DP_GENERATOR_STATE_KEYS:
                state.pop(key, None)
        return state

    def _restore_mechanism_state(self, saved_state: Dict[str, Any]) -> None:
        mechanism_state = dict(saved_state)
        oracle_ceta_state = mechanism_state.pop(
            self._ORACLE_CETA_STATE_KEY, None
        )
        period_state = mechanism_state.pop(self._PERIOD_STATE_KEY, None)
        if (self._oracle_ceta_controller is None) != (
            oracle_ceta_state is None
        ):
            raise RuntimeError(
                "oracle C-eta controller state does not match this invocation"
            )
        if self.args.privacy_rng_mode == "system":
            if any(key in mechanism_state for key in self._DP_GENERATOR_STATE_KEYS):
                raise RuntimeError(
                    "system-mode DP state must not contain persisted noise RNG state"
                )
            # The freshly initialized mechanism owns two new system-entropy
            # streams. Merge those states with the persisted public/adaptive
            # mechanism state instead of restoring sensitive RNG material.
            fresh_state = self.dp_mechanism.state_dict()
            for key in self._DP_GENERATOR_STATE_KEYS:
                mechanism_state[key] = fresh_state[key]
        self.dp_mechanism.load_state_dict(mechanism_state)
        if self._oracle_ceta_controller is not None:
            self._oracle_ceta_controller.load_state_dict(oracle_ceta_state)
        if self._period_features_active():
            if period_state is None:
                raise RuntimeError(
                    "period-aware resume requires blockwise direction state"
                )
            self._restore_period_state(period_state)
        elif period_state is not None:
            raise RuntimeError(
                "checkpoint enables period-aware directions but invocation does not"
            )

    def _setup_private_runtime(self, total_steps: int) -> None:
        if not self.args.dpzero or self.args.dp_epsilon <= 0:
            return

        expected_batch_size = self.args.expected_batch_size
        if expected_batch_size is None:
            expected_batch_size = len(self.train_dataset) * self.args.dp_sample_rate
        expected_batch_size = float(expected_batch_size)
        if expected_batch_size <= 0:
            raise ValueError("The public expected batch size must be positive")

        configured_horizon = int(
            getattr(self.args, "dp_accounting_horizon_steps", 0) or total_steps
        )
        if configured_horizon < int(total_steps):
            raise ValueError(
                "dp_accounting_horizon_steps must be at least the executed "
                "training max_steps"
            )
        noise_multiplier = get_noise_multiplier(
            target_epsilon=self.args.dp_epsilon,
            target_delta=self.args.dp_delta,
            steps=configured_horizon,
            sample_rate=self.args.dp_sample_rate,
            accountant=self.args.accountant,
        )
        update_generator, slack_generator = make_noise_generators(
            torch.device(self.args.device),
            mode=self.args.privacy_rng_mode,
            seed=self.args.dp_noise_seed,
        )
        signed_config = signed_slaclip_config_from_namespace(self.args)
        self.dp_mechanism = DPAggZOMechanism(
            method=self.args.method,
            clip_threshold=self.args.dpzero_clip_threshold,
            noise_multiplier=noise_multiplier,
            expected_batch_size=expected_batch_size,
            num_bins=self.args.num_slack_bins,
            eta=self.args.slaclip_eta,
            beta=self.args.slaclip_beta,
            c_min=self.args.slaclip_c_min,
            c_max=self.args.slaclip_c_max,
            update_generator=update_generator,
            slack_generator=slack_generator,
            signed_slaclip=signed_config,
            sample_rate=self.args.dp_sample_rate,
            vector_signed_slaclip_enabled=(
                self.args.vector_signed_slaclip_enabled
            ),
        )
        self._setup_oracle_ceta_controller()
        self.privacy_tracker = PrivacyTracker(
            noise_multiplier=noise_multiplier,
            sample_rate=self.args.dp_sample_rate,
            delta=self.args.dp_delta,
        )
        self.dp_artifacts = RunArtifacts(self.args.output_dir)
        self.dp_privacy_contract = {
            "contract_version": 2,
            "privacy_rng_mode": self.args.privacy_rng_mode,
            "logging_mode": self.args.logging_mode,
            "adjacency": self.args.adjacency,
            "accountant": self.args.accountant,
            "method": self.args.method,
            "num_directions": int(self.args.n),
            "initial_clip_threshold": float(self.args.dpzero_clip_threshold),
            "num_slack_bins": self.dp_mechanism.num_bins,
            "vector_signed_slaclip_enabled": bool(
                self.args.vector_signed_slaclip_enabled
            ),
            "vector_signed_slaclip_oracle_debug": {
                "enabled": bool(
                    getattr(
                        self.args,
                        "vector_signed_slaclip_oracle_debug",
                        False,
                    )
                ),
                "privacy_classification": (
                    "NON_PRIVATE_RAW_COEFFICIENT_ORACLE"
                    if getattr(
                        self.args,
                        "vector_signed_slaclip_oracle_debug",
                        False,
                    )
                    else "disabled"
                ),
                "training_decision_source": "dp_release_only",
            },
            "slaclip_eta": float(self.args.slaclip_eta),
            "slaclip_beta": float(self.args.slaclip_beta),
            "slaclip_c_min": float(self.args.slaclip_c_min),
            "slaclip_c_max": float(self.args.slaclip_c_max),
            "diagnostic_hist_bins": int(self.args.diagnostic_hist_bins),
            "random_direction_seed": int(self.args.random_direction_seed),
            "sampler_seed": self.args.sampler_seed,
            "dp_noise_seed": self.args.dp_noise_seed,
            "sample_rate": float(self.args.dp_sample_rate),
            "delta": float(self.args.dp_delta),
            "target_epsilon": float(self.args.dp_epsilon),
            "expected_batch_size": expected_batch_size,
            "noise_multiplier": float(noise_multiplier),
            "total_steps": int(total_steps),
            "accounting_horizon_steps": configured_horizon,
            "accounting_horizon_semantics": (
                "noise calibrated for this many Poisson mechanism steps; "
                "a shorter pilot executes only a prefix of that mechanism"
            ),
            "pair_id": os.environ.get("DPAGGZO_PAIR_ID"),
            "pair_config_hash": os.environ.get("DPAGGZO_CONFIG_HASH"),
            "run_id": os.environ.get("DPAGGZO_RUN_ID"),
            "oracle_mse_training_controller": {
                "enabled": bool(self.args.oracle_mse_training_controller),
                "privacy_classification": (
                    "NON_PRIVATE_DATA_DEPENDENT_THRESHOLD"
                    if self.args.oracle_mse_training_controller
                    else "disabled"
                ),
                "reference": "realized_batch_size",
                "c_min": float(self.args.oracle_mse_c_min),
                "c_max": (
                    None
                    if self.args.oracle_mse_c_max is None
                    else float(self.args.oracle_mse_c_max)
                ),
            },
            "oracle_mse_every_step": {
                "enabled": bool(self.args.oracle_mse_every_step_enabled),
                "privacy_classification": (
                    "OWNER_ONLY_NON_PRIVATE_EXACT_TRAINING_STATISTICS"
                    if self.args.oracle_mse_every_step_enabled
                    else "disabled"
                ),
                "primary_reference": "realized_batch_size",
                "noise_pairs": int(self.args.oracle_mse_every_step_noise_pairs),
                "probe_batches_per_state": int(
                    self.args.oracle_mse_every_step_probe_batches
                ),
                "probe_selection_policy": str(
                    self.args.oracle_mse_every_step_probe_policy
                ),
                "cached_probe_pool_batches": int(self.args.oracle_mse_probe_batches),
                "threshold_multipliers": list(
                    self._oracle_mse_comparison_grid(every_step=True)[0]
                ),
                "absolute_thresholds": list(
                    self._oracle_mse_comparison_grid(every_step=True)[1]
                ),
                "compact_jsonl": "oracle_mse_every_step.jsonl",
                "owner_full_jsonl": "oracle_mse_every_step_owner_full.jsonl",
                "raw_coefficients_only_in_owner_full": True,
            },
            "oracle_ceta": {
                "enabled": bool(self.args.oracle_ceta_enabled),
                "privacy_classification": (
                    (
                        "DP_RELEASE_ONLY_POSTPROCESSING"
                        if self._oracle_ceta_is_release_only_private()
                        else "OWNER_ONLY_NON_PRIVATE_RAW_SCALE_ORACLE_INVALIDATES_DP_CLAIM"
                    )
                    if self.args.oracle_ceta_enabled
                    else "disabled"
                ),
                "causal_semantics": (
                    "source_step_t_statistics_select_only_target_step_t_plus_1"
                ),
                "selection_policy": str(
                    getattr(
                        self.args,
                        "oracle_ceta_selection_policy",
                        "curve_optimum",
                    )
                ),
                "objective": (
                    "fixed_realized_batch_factorized_local_quadratic_surrogate"
                    if getattr(
                        self.args,
                        "oracle_ceta_selection_policy",
                        "curve_optimum",
                    )
                    == "factorized_local"
                    else "Poisson_future_batch_local_quadratic_loss_surrogate"
                ),
                "Q_formula": (
                    "A(C)^2 + (noise_multiplier*C/B0)^2"
                    if getattr(
                        self.args,
                        "oracle_ceta_selection_policy",
                        "curve_optimum",
                    )
                    == "factorized_local"
                    else (
                        "A(C)^2 + (1-q)*nu(C)/B0 + "
                        "(noise_multiplier*C/B0)^2"
                    )
                ),
                "controller": (
                    None
                    if self._oracle_ceta_controller is None
                    else self._oracle_ceta_controller.config.state_dict()
                ),
                "factorized_local_action": (
                    self._oracle_ceta_controller.factorized_config.state_dict()
                    if isinstance(
                        self._oracle_ceta_controller,
                        FactorizedOracleCetaController,
                    )
                    else None
                ),
                "signed_shadow_levels": (
                    []
                    if self._oracle_ceta_is_release_only_private()
                    else [
                        "raw_common_visible",
                        "signed_noiseless_k_bin",
                        "signed_release_raw_affine",
                        "signed_release_projected",
                    ]
                ),
                "raw_scales_saved": bool(
                    self.args.oracle_ceta_save_raw_scales
                ),
                "online_signed_controller": bool(
                    self._oracle_ceta_is_release_only_private()
                ),
                "accountant_updates_per_optimizer_step": 1,
            },
        }
        if self._period_features_active():
            self.dp_privacy_contract["blockwise_direction_period"] = {
                "period_length_T": int(self.args.zo_direction_period_length),
                "direction_seed_index": "period_id=floor(global_step/T)",
                "direction_distribution": (
                    "period_start_m_direction_DP_AggZO_then_released_"
                    "model_space_RMS_normalized_seed_mixture"
                    if self._period_anchor_enabled()
                    else "unchanged_original_DP_ZO_Gaussian"
                ),
                "period_anchor_num_directions": (
                    self._period_anchor_num_directions()
                    if self._period_anchor_enabled()
                    else 1
                ),
                "period_anchor_release": (
                    "one_joint_Gaussian_vector_release_no_Signed_auxiliary"
                    if self._period_anchor_enabled()
                    else None
                ),
                "subsequent_query_num_directions": int(self.args.n),
                "anchor_direction_postprocessing": (
                    "v=sum_j a_tilde_j*z_j; "
                    "z_anchor=v/(||v||_2/sqrt(trainable_dimension))"
                    if self._period_anchor_enabled()
                    else None
                ),
                "controller_reset_each_period": bool(
                    self.args.oracle_ceta_reset_each_period
                ),
                "controller_anchor_C0": float(self.args.dpzero_clip_threshold),
                "controller_anchor_eta0": float(self.args.learning_rate),
                "privacy_accountant_changes": 0,
            }
        if signed_config.enabled:
            self.dp_privacy_contract["signed_slaclip"] = signed_config.state_dict()
        if bool(self.args.signed_oracle_enabled):
            self.dp_privacy_contract["signed_oracle_feasibility"] = {
                "enabled": True,
                "privacy_classification": (
                    "OWNER_ONLY_NON_PRIVATE_EXACT_TRAINING_STATISTICS"
                ),
                "steps": list(
                    self._signed_oracle_steps(self.args, int(total_steps))
                ),
                "c_multipliers": list(
                    self._signed_oracle_csv_floats(
                        self.args, "signed_oracle_c_multipliers"
                    )
                ),
                "loss_c_multipliers": list(
                    self._signed_oracle_csv_floats(
                        self.args,
                        (
                            "signed_oracle_loss_c_multipliers"
                            if hasattr(
                                self.args,
                                "signed_oracle_loss_c_multipliers",
                            )
                            else "signed_oracle_c_multipliers"
                        ),
                    )
                ),
                "eta_multipliers": list(
                    self._signed_oracle_csv_floats(
                        self.args, "signed_oracle_eta_multipliers"
                    )
                ),
                "num_loss_noise_draws": int(
                    self.args.signed_oracle_num_noise_repeats
                ),
                "num_confirmatory_loss_noise_draws": int(
                    getattr(
                        self.args,
                        "signed_oracle_confirmatory_num_noise_repeats",
                        self.args.signed_oracle_num_noise_repeats,
                    )
                ),
                "num_surface_probe_batches": int(
                    self.args.signed_oracle_eval_num_batches
                ),
                "num_confirmatory_probe_batches": int(
                    getattr(
                        self.args,
                        "signed_oracle_confirmatory_eval_num_batches",
                        self.args.signed_oracle_eval_num_batches,
                    )
                ),
                "num_signed_release_draws": int(
                    self.args.signed_oracle_signed_release_repeats
                ),
                "num_bins": int(self.args.signed_oracle_num_bins),
                "step_mode": str(self.args.signed_oracle_step_mode),
                "accountant_invocations_per_counterfactual_branch": 0,
                "signed_mse_online_controller": False,
                "oracle_ceta_live_controller": bool(
                    self.args.oracle_ceta_enabled
                ),
            }

        saved_state = self.dp_artifacts.load_state()
        current_step = int(self.state.global_step)
        event_steps = self.dp_artifacts.event_steps()
        if current_step > 0 and saved_state is None:
            raise RuntimeError(
                "Cannot resume private training without dp_runtime_state.pt; "
                "the privacy accountant would reset"
            )
        if current_step == 0 and (saved_state is not None or event_steps):
            raise RuntimeError(
                "Refusing a fresh private run in an output directory containing "
                "DP runtime state or privacy events"
            )
        if saved_state is not None:
            saved_step = int(saved_state["global_step"])
            if saved_step != current_step:
                raise RuntimeError(
                    "DP runtime checkpoint step does not match TrainerState: "
                    f"{saved_step} != {current_step}"
                )
            if saved_state.get("privacy_contract") != self.dp_privacy_contract:
                raise RuntimeError(
                    "DP runtime privacy contract does not match this invocation; "
                    "RNG, logging, adjacency, method, seeds, and accounting settings "
                    "are immutable across resume"
                )
            if event_steps and event_steps[-1] > saved_step:
                raise RuntimeError(
                    "privacy ledger is ahead of dp_runtime_state.pt; a prior release "
                    "may be unaccounted, so resume is refused"
                )
            self._restore_mechanism_state(saved_state["mechanism"])
            self.privacy_tracker.load_state_dict(saved_state["privacy"])

            last_event_step = event_steps[-1] if event_steps else 0
            if last_event_step < current_step:
                logger.warning(
                    "Privacy ledger ended at step %d while the committed DP state is %d; "
                    "recording a conservative audit-gap marker",
                    last_event_step,
                    current_step,
                )
                self.dp_artifacts.append_event(
                    {
                        "step": current_step,
                        "event_type": "audit_gap_marker",
                        "missing_event_steps_after": int(last_event_step),
                        "committed_accountant_steps": int(self.privacy_tracker.steps),
                    }
                )

        if self._oracle_ceta_controller is not None:
            resumed_control = self._oracle_ceta_controller.control_for_step(
                current_step
            )
            if not math.isclose(
                float(self.dp_mechanism.clip_threshold),
                float(resumed_control.clipping_threshold),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    "resumed oracle C-eta controller and mechanism thresholds differ"
                )

        metadata = {
            "schema_version": 2,
            "method": self.args.method,
            "method_label": (
                (
                    "Release-only adaptive SignedSlaClip+DPZero"
                    if self._oracle_ceta_is_release_only_private()
                    else "NON-PRIVATE Oracle-Ceta-controlled SignedSlaClip+DPZero"
                )
                if self.args.oracle_ceta_enabled
                else (
                    "NON-PRIVATE Oracle-MSE-controlled DPZero"
                    if self.args.oracle_mse_training_controller
                    else (
                        ("DPZero" if self.args.n == 1 else "DP-AggZO")
                        if self.args.method == "baseline"
                        else (
                            "SignedSlaClip+DPZero"
                            if signed_config.enabled
                            else (
                                "SlaClip+DPZero"
                                if self.args.n == 1
                                else "SlaClip+DP-AggZO"
                            )
                        )
                    )
                )
            ),
            "num_directions": int(self.args.n),
            "num_slack_bins": (
                None
                if self.dp_mechanism.num_bins is None
                else int(self.dp_mechanism.num_bins)
            ),
            "signed_slaclip": signed_config.state_dict(),
            "expected_batch_size": expected_batch_size,
            "noise_multiplier": float(noise_multiplier),
            "target_epsilon": float(self.args.dp_epsilon),
            "delta": float(self.args.dp_delta),
            "sample_rate": float(self.args.dp_sample_rate),
            "accountant": self.args.accountant,
            "adjacency": self.args.adjacency,
            "privacy_rng_mode": self.args.privacy_rng_mode,
            "dp_rng_state_persisted": self.args.privacy_rng_mode
            == "reproducible_non_private",
            "logging_mode": self.args.logging_mode,
            "model_update_mechanism_accounted": not bool(
                self.args.oracle_mse_training_controller
                or (
                    self.args.oracle_ceta_enabled
                    and not self._oracle_ceta_is_release_only_private()
                )
            ),
            "nominal_accountant_updates_recorded": True,
            "accountant_is_privacy_guarantee": not bool(
                self.args.oracle_mse_training_controller
                or (
                    self.args.oracle_ceta_enabled
                    and not self._oracle_ceta_is_release_only_private()
                )
            ),
            "oracle_ceta_enabled": bool(self.args.oracle_ceta_enabled),
            "oracle_ceta_mode": str(self.args.oracle_ceta_mode),
            "oracle_ceta_selection_policy": str(
                getattr(
                    self.args,
                    "oracle_ceta_selection_policy",
                    "curve_optimum",
                )
            ),
            "oracle_mse_training_controller_enabled": bool(
                self.args.oracle_mse_training_controller
            ),
            "oracle_mse_every_step_enabled": bool(
                self.args.oracle_mse_every_step_enabled
            ),
            "oracle_mse_every_step_noise_pairs": int(
                self.args.oracle_mse_every_step_noise_pairs
            ),
            "oracle_mse_every_step_probe_batches": int(
                self.args.oracle_mse_every_step_probe_batches
            ),
            "signed_oracle_feasibility": {
                "enabled": bool(self.args.signed_oracle_enabled),
                "privacy_classification": (
                    "OWNER_ONLY_NON_PRIVATE_EXACT_TRAINING_STATISTICS"
                    if self.args.signed_oracle_enabled
                    else "disabled"
                ),
                "states": list(
                    self._signed_oracle_steps(self.args, int(total_steps))
                ),
                "num_bins": int(self.args.signed_oracle_num_bins),
                "loss_noise_draws": int(
                    self.args.signed_oracle_num_noise_repeats
                ),
                "confirmatory_loss_noise_draws": int(
                    getattr(
                        self.args,
                        "signed_oracle_confirmatory_num_noise_repeats",
                        self.args.signed_oracle_num_noise_repeats,
                    )
                ),
                "surface_probe_batches": int(
                    self.args.signed_oracle_eval_num_batches
                ),
                "confirmatory_probe_batches": int(
                    getattr(
                        self.args,
                        "signed_oracle_confirmatory_eval_num_batches",
                        self.args.signed_oracle_eval_num_batches,
                    )
                ),
                "signed_release_draws": int(
                    self.args.signed_oracle_signed_release_repeats
                ),
                "step_mode": str(self.args.signed_oracle_step_mode),
                "raw_scales_saved": bool(
                    self.args.signed_oracle_save_raw_scales
                ),
                "online_controller": False,
            },
            "oracle_mse_every_step_probe_policy": str(
                self.args.oracle_mse_every_step_probe_policy
            ),
            "privacy_claim_invalid_reason": (
                (
                    "clipping_threshold_and_learning_rate_selected_from_"
                    "unreleased_prior_batch_coefficients"
                )
                if (
                    self.args.oracle_ceta_enabled
                    and not self._oracle_ceta_is_release_only_private()
                )
                else (
                    "threshold_selected_from_unreleased_current_batch_coefficients"
                    if self.args.oracle_mse_training_controller
                    else None
                )
            ),
            "contains_non_private_data": (
                self.args.logging_mode == "diagnostic_non_private"
            ),
            "training_event_artifact_claim_eligible": (
                not self.args.oracle_mse_training_controller
                and (
                    not self.args.oracle_ceta_enabled
                    or self._oracle_ceta_is_release_only_private()
                )
                and self.args.privacy_rng_mode == "system"
                and self.args.logging_mode == "dp_safe"
            ),
            "whole_output_artifact_dp_status": "not_established",
            "accountant_scope": (
                "nominal_only_not_a_privacy_guarantee"
                if (
                    self.args.oracle_mse_training_controller
                    or (
                        self.args.oracle_ceta_enabled
                        and not self._oracle_ceta_is_release_only_private()
                    )
                )
                else "per_arm_training_update_and_slack_releases"
            ),
            "epsilon_semantics": (
                "nominal_counter_only_non_private_oracle_controller"
                if (
                    self.args.oracle_mse_training_controller
                    or (
                        self.args.oracle_ceta_enabled
                        and not self._oracle_ceta_is_release_only_private()
                    )
                )
                else "cumulative_per_arm_through_mechanism_step"
            ),
            "evaluation_data_assumption": "public_required_not_verified",
            "joint_pair_release_requires_composition": True,
            "training_event_artifact_status": (
                "ineligible_data_dependent_non_private_oracle_controller"
                if (
                    self.args.oracle_mse_training_controller
                    or (
                        self.args.oracle_ceta_enabled
                        and not self._oracle_ceta_is_release_only_private()
                    )
                )
                else (
                    "eligible_under_stated_rng_and_data_assumptions"
                    if self.args.privacy_rng_mode == "system"
                and self.args.logging_mode == "dp_safe"
                    else (
                        "ineligible_reproducible_rng_and_exact_private_data"
                        if self.args.privacy_rng_mode == "reproducible_non_private"
                        and self.args.logging_mode == "diagnostic_non_private"
                        else (
                            "ineligible_reproducible_rng"
                            if self.args.privacy_rng_mode == "reproducible_non_private"
                            else "ineligible_contains_exact_private_data"
                        )
                    )
                )
            ),
            "rng_implementation": (
                "system_entropy_seeded_torch_generator"
                if self.args.privacy_rng_mode == "system"
                else "explicit_seed_domain_separated_torch_generator"
            ),
            "cryptographically_secure_rng": False,
            "privacy_contract": self.dp_privacy_contract,
            "training_args": vars(self.args),
        }
        self.dp_artifacts.write_metadata(metadata)
        if self.args.logging_mode == "diagnostic_non_private":
            logger.warning(
                "ANALYSIS-ONLY diagnostics are enabled: model-update releases "
                "remain accounted, but this output directory contains exact "
                "private training statistics and is not a DP release artifact."
            )
        if signed_config.oracle_debug:
            logger.warning(
                "NON-PRIVATE SIGNED-SLACLIP ORACLE DEBUG is enabled: exact "
                "per-batch extended-norm diagnostics may be retained."
            )
        if self.args.oracle_mse_training_controller:
            logger.warning(
                "NON-PRIVATE ORACLE-MSE TRAINING CONTROLLER is enabled: every "
                "non-empty step selects C from exact unreleased coefficients. "
                "The reported accountant/epsilon values are nominal diagnostics "
                "and provide no DP guarantee for this trajectory."
            )
        if (
            self.args.oracle_ceta_enabled
            and not self._oracle_ceta_is_release_only_private()
        ):
            logger.warning(
                "NON-PRIVATE ORACLE C/ETA CONTROLLER is enabled: exact "
                "unreleased coefficients from step t select the clipping "
                "threshold and learning rate used at step t+1. Accountant and "
                "epsilon values are nominal diagnostics and provide no DP "
                "guarantee for this trajectory."
            )
        elif self._oracle_ceta_is_release_only_private():
            logger.info(
                "Signed C/eta control is release-only DP post-processing: no "
                "raw/noiseless shadows are computed or retained and the joint "
                "mechanism accountant is updated exactly once per step."
            )
        if self.args.oracle_mse_every_step_enabled:
            logger.warning(
                "OWNER-ONLY NON-PRIVATE EVERY-STEP SHADOW is enabled: each "
                "nonempty pre-release state evaluates the configured C grid and the "
                "0600 full JSONL retains exact raw scalar coefficients."
            )

        logger.info(
            "DP mechanism=%s, directions=%d, slack_bins=%s, expected_batch_size=%.6f, "
            "noise_multiplier=%.6f",
            self.args.method,
            self.args.n,
            str(self.dp_mechanism.num_bins),
            expected_batch_size,
            noise_multiplier,
        )

    def get_train_dataloader(self) -> DataLoader:
        # combine poisson sampler
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(
                train_dataset, description="training"
            )
        else:
            data_collator = self._get_collator_with_removed_columns(
                data_collator, description="training"
            )

        if self.args.privacy_rng_mode == "system":
            sampler_seed = secrets.randbits(63)
        else:
            if self.args.sampler_seed is None:
                raise RuntimeError(
                    "reproducible_non_private sampling requires an explicit seed"
                )
            sampler_seed = int(self.args.sampler_seed)
            logger.info("Using explicit Poisson sampler seed %d", sampler_seed)

        generator = torch.Generator()
        rank_offset = int(getattr(self.args, "process_index", 0))
        generator.manual_seed((sampler_seed + rank_offset) % (2**63 - 1))

        seed = (
            self.args.data_seed if self.args.data_seed is not None else self.args.seed
        )

        if self.args.world_size <= 1:
            train_batch_sampler = UniformWithReplacementSampler(
                num_samples=len(train_dataset),  # type: ignore[assignment, arg-type]
                sample_rate=self.args.dp_sample_rate,
                generator=generator,
            )
        else:
            train_batch_sampler = _DistributedPoissonSamplerWithEmptyBatches(
                total_size=len(train_dataset),  # type: ignore[assignment, arg-type]
                sample_rate=self.args.dp_sample_rate,
                shuffle_seed=sampler_seed,
                generator=generator,
            )

        return DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            collate_fn=_EmptyBatchCollator(data_collator),
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=seed_worker,
        )
    
    
    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        """
        We overload the original training loop to add linear probing, MeZO, and DPZero.
        """
        self._train_batch_size = batch_size
        if args.linear_probing and args.dpzero and args.dp_epsilon > 0:
            raise RuntimeError(
                "Private DP-AggZO runs cannot perform non-private linear probing "
                "on the training data"
            )
        # Data loader and number of training steps
        train_dataloader = self.get_train_dataloader()

        # MeZO added: Linear probing
        if self.args.linear_probing:

            def _get_token_prediction_layer(model):
                if model.config.model_type == "opt":
                    return model.lm_head
                else:
                    raise NotImplementedError(model.config.model_type)

            def _extract_features(model, *args, **kwargs):
                """some magic for getting features pre last layer"""
                features = {}
                def __hook(model_, input_, output_):
                    features["features"] = input_[0].detach()

                _get_token_prediction_layer(model).register_forward_hook(__hook)
                model.forward(*args, **kwargs)
                return features["features"]

            logger.info("Linear probing")
            logger.info("Starting to get features for training dataset")
            targets = []
            features = []
            with torch.inference_mode():
                for step, inputs in enumerate(tqdm(train_dataloader)):
                    for k, v in inputs.items():
                        if isinstance(v, torch.Tensor):
                            inputs[k] = v.to(self.model.device)
                        
                    feature = _extract_features(self.model, **inputs)
                    target = inputs["labels"]

                    # Shift the target (bc it's autoregressive LM) and add the corresponding part
                    assert not self.args.train_as_classification and self.args.only_train_option
                    feature, target = feature[:, :-1], target[:, 1:]
                    for _i, _len in enumerate(inputs["option_len"]):
                        features.append(feature[_i, -_len:])
                        targets.append(target[_i, -_len:])

            logger.info("Finished getting features for training dataset")

            features = torch.cat(features, dim=0).cpu().numpy()
            targets = torch.cat(targets, dim=0).cpu().numpy()
            # Whether to use bias
            if self.model.config.model_type in ["opt", "gpt2"]:
                use_bias = False
            else:
                raise NotImplementedError
            # Set early stopping
            tol = 0.01 if self.args.lp_early_stopping else 1e-4 # 1e-4 is scipy default
            max_iter = 1000 if self.args.lp_early_stopping else 5000

            logger.info("Fitting logistic regression...")
            reg = LogisticRegressionCV(max_iter=max_iter, fit_intercept=use_bias, multi_class="multinomial", random_state=0, tol=tol, n_jobs=-1).fit(features, targets)
            logger.info("Done")

            logger.info("Assigning weights to model")
            decoder = _get_token_prediction_layer(self.model)
            coef_torch = torch.tensor(reg.coef_, device=decoder.weight.device, dtype=decoder.weight.dtype)
            if use_bias:
                bias_torch = torch.tensor(reg.intercept_, device=decoder.weight.device, dtype=decoder.weight.dtype)
            if coef_torch.shape[0] == 1: # The regressor only detects two classes
                assert len(reg.classes_) == 2
                coef_torch = torch.cat([-coef_torch / 2, coef_torch / 2], dim=0)
                if use_bias:
                    bias_torch = torch.cat([-bias_torch / 2, bias_torch / 2], dim=0)

            for _i, token_id in enumerate(reg.classes_):
                decoder.weight.data[token_id] = coef_torch[_i]
                if use_bias:
                    decoder.bias.data[token_id] = bias_torch[_i]

            return None

        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        total_train_batch_size = args.train_batch_size * args.gradient_accumulation_steps * args.world_size

        len_dataloader = None
        if has_length(train_dataloader):
            len_dataloader = len(train_dataloader)
            num_update_steps_per_epoch = len_dataloader // args.gradient_accumulation_steps
            num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
            num_examples = self.num_examples(train_dataloader)
            if args.max_steps > 0:
                max_steps = args.max_steps
                num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                    args.max_steps % num_update_steps_per_epoch > 0
                )
                # May be slightly incorrect if the last batch in the training dataloader has a smaller size but it's
                # the best we can do.
                num_train_samples = args.max_steps * total_train_batch_size
            else:
                max_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
                num_train_epochs = math.ceil(args.num_train_epochs)
                num_train_samples = self.num_examples(train_dataloader) * args.num_train_epochs
        elif args.max_steps > 0:  # Rely on max_steps when dataloader does not have a working size
            max_steps = args.max_steps
            # Setting a very large number of epochs so we go as many times as necessary over the iterator.
            num_train_epochs = sys.maxsize
            num_update_steps_per_epoch = max_steps
            num_examples = total_train_batch_size * args.max_steps
            num_train_samples = args.max_steps * total_train_batch_size
        else:
            raise ValueError(
                "args.max_steps must be set to a positive value if dataloader does not have a length, was"
                f" {args.max_steps}"
            )

        if DebugOption.UNDERFLOW_OVERFLOW in self.args.debug:
            if self.args.n_gpu > 1:
                # nn.DataParallel(model) replicates the model, creating new variables and module
                # references registered here no longer work on other gpus, breaking the module
                raise ValueError(
                    "Currently --debug underflow_overflow is not supported under DP. Please use DDP"
                    " (torch.distributed.launch)."
                )
            else:
                debug_overflow = DebugUnderflowOverflow(self.model)  # noqa

        delay_optimizer_creation = (
            self.sharded_ddp is not None
            and self.sharded_ddp != ShardedDDPOption.SIMPLE
            or is_sagemaker_mp_enabled()
            or self.fsdp is not None
        )
        self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        self.state = TrainerState()
        self.state.is_hyper_param_search = trial is not None

        # Activate gradient checkpointing if needed
        if args.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        model = self._wrap_model(self.model_wrapped)

        if is_sagemaker_mp_enabled() and resume_from_checkpoint is not None:
            self._load_from_checkpoint(resume_from_checkpoint, model)

        # for the rest of this function `model` is the outside model, whether it was wrapped or not
        if model is not self.model:
            self.model_wrapped = model

        if delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        # Check if saved optimizer or scheduler states exist
        self._load_optimizer_and_scheduler(resume_from_checkpoint)

        # Train!
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {num_examples}")
        logger.info(f"  Num Epochs = {num_train_epochs}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {max_steps}")
        logger.info(
            f"  Number of trainable parameters = {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
        )

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = None

        # Check if continuing training from a checkpoint
        if resume_from_checkpoint is not None and os.path.isfile(
            os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
        ):
            self.state = TrainerState.load_from_json(os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME))
            epochs_trained = self.state.global_step // num_update_steps_per_epoch
            if not args.ignore_data_skip:
                steps_trained_in_current_epoch = self.state.global_step % (num_update_steps_per_epoch)
                steps_trained_in_current_epoch *= args.gradient_accumulation_steps
            else:
                steps_trained_in_current_epoch = 0

            logger.info("  Continuing training from checkpoint, will skip to saved global_step")
            logger.info(f"  Continuing training from epoch {epochs_trained}")
            logger.info(f"  Continuing training from global step {self.state.global_step}")
            if not args.ignore_data_skip:
                logger.info(
                    f"  Will skip the first {epochs_trained} epochs then the first {steps_trained_in_current_epoch} "
                    "batches in the first epoch. If this takes a lot of time, you can add the `--ignore_data_skip` "
                    "flag to your launch command, but you will resume the training on data already seen by your model."
                )
                if self.is_local_process_zero() and not args.disable_tqdm:
                    steps_trained_progress_bar = tqdm(total=steps_trained_in_current_epoch)
                    steps_trained_progress_bar.set_description("Skipping the first batches")

        # Update the references
        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        if self.hp_name is not None and self._trial is not None:
            # use self._trial because the SigOpt/Optuna hpo only call `_hp_search_setup(trial)` instead of passing trial
            # parameter to Train when using DDP.
            self.state.trial_name = self.hp_name(self._trial)
        if trial is not None:
            assignments = trial.assignments if self.hp_search_backend == HPSearchBackend.SIGOPT else trial
            self.state.trial_params = hp_params(assignments)
        else:
            self.state.trial_params = None
        # This should be the same if the state has been saved but in case the training arguments changed, it's safer
        # to set this after the load.
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        # Dataset size or an explicitly supplied B is public. Both comparison
        # arms use the same accountant without a separate size query.
        self._setup_private_runtime(max_steps)
        sampler_replayed = False
        if (
            self.args.privacy_rng_mode == "reproducible_non_private"
            and self.state.global_step > 0
        ):
            replay_batch_sampler(
                train_dataloader.batch_sampler, int(self.state.global_step)
            )
            steps_trained_in_current_epoch = 0
            sampler_replayed = True
            if steps_trained_progress_bar is not None:
                steps_trained_progress_bar.close()
                steps_trained_progress_bar = None
            logger.info(
                "Replayed %d deterministic Poisson sampler draws for resume",
                self.state.global_step,
            )

        # tr_loss is a tensor to avoid synchronization of TPUs through .item()
        tr_loss = torch.tensor(0.0).to(args.device)
        # _total_loss_scalar is updated everytime .item() has to be called on tr_loss and stores the sum of all losses
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()

        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        # Skip the first epochs_trained epochs to get the random state of the dataloader at the right point.
        if not args.ignore_data_skip and not sampler_replayed:
            for epoch in range(epochs_trained):
                is_random_sampler = hasattr(train_dataloader, "sampler") and isinstance(
                    train_dataloader.sampler, RandomSampler
                )
                if is_torch_less_than_1_11 or not is_random_sampler:
                    # We just need to begin an iteration to create the randomization of the sampler.
                    # That was before PyTorch 1.11 however...
                    for _ in train_dataloader:
                        break
                else:
                    # Otherwise we need to call the whooooole sampler cause there is some random operation added
                    # AT THE VERY END!
                    _ = list(train_dataloader.sampler)

        for epoch in range(epochs_trained, num_train_epochs):
            if isinstance(train_dataloader, DataLoader) and isinstance(train_dataloader.sampler, DistributedSampler):
                train_dataloader.sampler.set_epoch(epoch)
            elif hasattr(train_dataloader, "dataset") and isinstance(train_dataloader.dataset, IterableDatasetShard):
                train_dataloader.dataset.set_epoch(epoch)

            epoch_iterator = train_dataloader

            # Reset the past mems state at the beginning of each epoch if necessary.
            if args.past_index >= 0:
                self._past = None

            steps_in_epoch = (
                len(epoch_iterator)
                if len_dataloader is not None
                else args.max_steps * args.gradient_accumulation_steps
            )
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)

            if epoch == epochs_trained and resume_from_checkpoint is not None and steps_trained_in_current_epoch == 0:
                self._load_rng_state(resume_from_checkpoint)

            step = -1
            for step, inputs in enumerate(epoch_iterator):
                # Skip past any already trained steps if resuming training
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    if steps_trained_progress_bar is not None:
                        steps_trained_progress_bar.update(1)
                    if steps_trained_in_current_epoch == 0:
                        self._load_rng_state(resume_from_checkpoint)
                    continue
                elif steps_trained_progress_bar is not None:
                    steps_trained_progress_bar.close()
                    steps_trained_progress_bar = None

                if step % args.gradient_accumulation_steps == 0:
                    self.control = self.callback_handler.on_step_begin(args, self.state, self.control)

                # count layers
                self.named_parameters_to_optim = []
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.named_parameters_to_optim.append((name, param))

                period_context = self._direction_period_for_step(
                    int(self.state.global_step)
                )
                all_random_seeds = period_context.direction_seeds
                anchor_step = bool(
                    self._period_anchor_enabled()
                    and period_context.is_period_start
                )
                directions_this_step = (
                    self._period_anchor_num_directions()
                    if anchor_step
                    else int(self.args.n)
                )
                if self._period_anchor_enabled() and not anchor_step:
                    if self._active_anchor_direction is None:
                        raise RuntimeError(
                            "period scalar step lacks its DP-AggZO anchor direction"
                        )
                    if int(self._active_anchor_direction["source_period_id"]) != int(
                        period_context.period_id
                    ):
                        raise RuntimeError("stale DP-AggZO anchor direction")
                empty_batch = not inputs
                grads = []
                if not empty_batch:
                    private_batch_size = self._private_batch_size(inputs)
                    for multi_d_idx in range(directions_this_step):
                        if self._period_anchor_enabled() and not anchor_step:
                            seeds = self._active_anchor_direction["seeds"]
                            weights = self._active_anchor_direction["weights"]
                        else:
                            seeds = (int(all_random_seeds[multi_d_idx]),)
                            weights = (1.0,)
                        self._apply_seed_mixture_direction(
                            seeds, weights, float(self.args.zo_eps)
                        )
                        loss1 = self.zo_forward(model, inputs)
                        self._apply_seed_mixture_direction(
                            seeds, weights, -2.0 * float(self.args.zo_eps)
                        )
                        loss2 = self.zo_forward(model, inputs)
                        self._apply_seed_mixture_direction(
                            seeds, weights, float(self.args.zo_eps)
                        )

                        self._assert_per_example_loss(
                            loss1, "positive perturbation", private_batch_size
                        )
                        self._assert_per_example_loss(
                            loss2, "negative perturbation", private_batch_size
                        )
                        if loss1.shape != loss2.shape:
                            raise RuntimeError("The two perturbed losses have different shapes")
                        projected_grad = (loss1 - loss2) / (2 * self.args.zo_eps)
                        grads.append(projected_grad)

                    # Columns are per-example coefficient vectors. The division
                    # by n is part of the DP-AggZO query definition.
                    stacked_grads = (
                        torch.stack(grads, dim=0) / directions_this_step
                    )
                    if self.args.logging_mode == "diagnostic_non_private":
                        self.current_flos += float(self.floating_point_ops(inputs))
                else:
                    # An empty Poisson sample is still a mechanism invocation.
                    stacked_grads = torch.empty(
                        (directions_this_step, 0),
                        dtype=torch.float32,
                        device=self.args.device,
                    )

                signed_oracle_scheduled = self._signed_oracle_should_run(
                    self.args,
                    int(self.state.global_step),
                    int(self.state.max_steps),
                )
                if signed_oracle_scheduled:
                    if empty_batch:
                        reason = (
                            "scheduled frozen state received an empty Poisson batch; "
                            "raw empirical moments are undefined"
                        )
                        self._signed_oracle_record_skipped_state(
                            state_step=int(self.state.global_step), reason=reason
                        )
                        logger.warning(
                            "Skipped Signed-SlaClip oracle state %d: %s",
                            int(self.state.global_step),
                            reason,
                        )
                    else:
                        self._signed_oracle_ensure_resume_checkpoint(
                            model, trial
                        )
                        self._run_signed_oracle_snapshot(
                            model,
                            inputs,
                            stacked_grads,
                            [int(seed) for seed in all_random_seeds],
                            train_dataloader.batch_sampler,
                        )

                oracle_mse_training_step = None
                oracle_mse_every_step_pending = None
                if bool(self.args.oracle_mse_training_controller):
                    state_step = int(self.state.global_step)
                    mechanism_step = state_step + 1
                    if empty_batch:
                        threshold_before = float(self.dp_mechanism.clip_threshold)
                        oracle_mse_training_step = {
                            "privacy_classification": (
                                "NON_PRIVATE_DATA_DEPENDENT_THRESHOLD_INVALIDATES_DP_CLAIM"
                            ),
                            "objective": (
                                "conditional_coefficient_MSE_to_unclipped_realized_batch_MeZO"
                            ),
                            "state_step": state_step,
                            "mechanism_step": mechanism_step,
                            "realized_batch_size": 0,
                            "expected_batch_size": float(
                                self.dp_mechanism.expected_batch_size
                            ),
                            "noise_multiplier": float(
                                self.dp_mechanism.noise_multiplier
                            ),
                            "threshold_before_selection": threshold_before,
                            "selected_threshold": threshold_before,
                            "threshold_used": threshold_before,
                            "C_before": threshold_before,
                            "C_oracle_global": None,
                            "C_oracle_constrained": None,
                            "C_used": threshold_before,
                            "global_optimal_threshold": None,
                            "global_clipping_bias_squared": None,
                            "global_noise_variance": None,
                            "global_total_mse": None,
                            "clipping_bias_squared": None,
                            "noise_variance": None,
                            "total_mse": None,
                            "empty_batch_fallback": True,
                            "fallback_reason": (
                                "realized-B MeZO reference is undefined for an empty Poisson batch"
                            ),
                            "accountant_is_privacy_guarantee": False,
                            "oracle_override_count": int(
                                self.dp_mechanism.non_private_oracle_override_count
                            ),
                        }
                    else:
                        oracle_mse_training_step = (
                            self._select_oracle_mse_training_threshold(stacked_grads)
                        )
                        oracle_mse_training_step.update(
                            {
                                "state_step": state_step,
                                "mechanism_step": mechanism_step,
                                "noise_multiplier": float(
                                    self.dp_mechanism.noise_multiplier
                                ),
                                "fallback_reason": None,
                            }
                        )

                if bool(self.args.oracle_mse_every_step_enabled) and not empty_batch:
                    oracle_mse_every_step_pending = (
                        self._run_oracle_mse_every_step_shadow(
                            model,
                            stacked_grads,
                            [int(seed) for seed in all_random_seeds],
                            oracle_mse_training_step,
                        )
                    )

                if int(self.state.global_step) in self._oracle_steps(self.args):
                    self._run_oracle_mse_snapshot(
                        model,
                        stacked_grads,
                        [int(seed) for seed in all_random_seeds],
                        train_dataloader.batch_sampler,
                    )

                # Capture the pair for source step t before the strict lag-one
                # controller is advanced to t+1.
                learning_rate = self._current_mezo_learning_rate()
                period_step_log = None
                if self._period_features_active():
                    # A persistent public direction is also a meaningful
                    # non-private MeZO ablation.  In that case no Gaussian DP
                    # mechanism exists, so log the configured C anchor only as
                    # inert experiment metadata.  The private path is bit-for-
                    # bit unchanged and continues to read the live mechanism C.
                    c_before_step = float(
                        self.dp_mechanism.clip_threshold
                        if self.dp_mechanism is not None
                        else self.args.dpzero_clip_threshold
                    )
                    if period_context.is_period_start:
                        self._active_period_start_c = c_before_step
                        self._active_period_start_eta = float(learning_rate)
                    if (
                        self._active_period_start_c is None
                        or self._active_period_start_eta is None
                    ):
                        raise RuntimeError(
                            "period-local start control is missing before release"
                        )
                    period_step_log = {
                        **period_context.as_log_dict(),
                        "directions_in_private_query": directions_this_step,
                        "direction_source": (
                            "DP_AggZO_m_anchor_joint_release"
                            if anchor_step
                            else (
                                "RMS_normalized_previous_DP_AggZO_release"
                                if self._period_anchor_enabled()
                                else "public_period_start_Gaussian_seed"
                            )
                        ),
                        "C_at_period_start": float(
                            self._active_period_start_c
                        ),
                        "eta_at_period_start": float(
                            self._active_period_start_eta
                        ),
                        "C_before_step": c_before_step,
                        "eta_before_step": float(learning_rate),
                        "control_timing": (
                            "stats_at_this_source_step_select_only_the_pending_"
                            "control_for_the_next_global_step"
                        ),
                    }
                release = None
                if self.args.dp_epsilon > 0:
                    if self.dp_mechanism is None or self.privacy_tracker is None:
                        raise RuntimeError("Private runtime was not initialized")
                    release = self.dp_mechanism.release(
                        stacked_grads,
                        include_signed_auxiliary=not anchor_step,
                    )
                    if oracle_mse_training_step is not None:
                        oracle_mse_training_step["threshold_used"] = float(
                            release.threshold_used
                        )
                        oracle_mse_training_step["C_used"] = float(
                            release.threshold_used
                        )
                        if not math.isclose(
                            float(release.threshold_used),
                            float(oracle_mse_training_step["selected_threshold"]),
                            rel_tol=0.0,
                            abs_tol=0.0,
                        ):
                            raise RuntimeError(
                                "oracle-selected C was not used by the same-step release"
                            )
                    noisy_mean_grad = release.update
                    self.privacy_tracker.step()
                    if bool(
                        getattr(
                            self.args,
                            "vector_signed_slaclip_oracle_debug",
                            False,
                        )
                    ):
                        self._run_vector_signed_slaclip_oracle_debug(
                            model,
                            stacked_grads,
                            [int(seed) for seed in all_random_seeds],
                            release,
                            inputs,
                            learning_rate=float(learning_rate),
                        )
                    anchor_direction_log = None
                    if anchor_step:
                        anchor_direction_log = self._install_dp_anchor_direction(
                            period_context, release.update
                        )
                    if (
                        release.signed_controller_step is not None
                        and release.signed_controller_step.fallback
                    ):
                        logger.warning(
                            "Signed SlaClip controller kept C_t at mechanism step %d: %s",
                            int(self.state.global_step) + 1,
                            release.signed_controller_step.fallback_reason,
                        )
                    self._oracle_ceta_step_report = (
                        self._complete_period_anchor_controller_step(
                            release,
                            learning_rate_used=learning_rate,
                        )
                        if anchor_step
                        else self._complete_oracle_ceta_source_step(
                            stacked_grads,
                            release,
                            learning_rate_used=learning_rate,
                        )
                    )
                else:
                    anchor_direction_log = None
                    if self._oracle_ceta_controller is not None:
                        raise RuntimeError(
                            "oracle C-eta pilot requires the configured Gaussian "
                            "DP-ZO mechanism"
                        )
                    if stacked_grads.shape[1] == 0:
                        noisy_mean_grad = torch.zeros(
                            self.args.n, device=self.args.device
                        )
                    else:
                        noisy_mean_grad = stacked_grads.mean(dim=1)

                if (step + 1) % args.gradient_accumulation_steps == 0 or (
                    # last step in epoch but step is always smaller than gradient_accumulation_steps
                    steps_in_epoch <= args.gradient_accumulation_steps
                    and (step + 1) == steps_in_epoch
                ):
                    if self._period_anchor_enabled() and not anchor_step:
                        self._apply_seed_mixture_direction(
                            self._active_anchor_direction["seeds"],
                            self._active_anchor_direction["weights"],
                            -float(learning_rate) * float(noisy_mean_grad[0].item()),
                        )
                    else:
                        for j in range(directions_this_step):
                            self._apply_seed_mixture_direction(
                                (int(all_random_seeds[j]),),
                                (1.0,),
                                -float(learning_rate)
                                * float(noisy_mean_grad[j].item()),
                            )

                    # Decoupled weight decay is applied once per optimizer step.
                    if self.args.weight_decay:
                        decay = 1.0 - learning_rate * float(self.args.weight_decay)
                        for name, param in self.named_parameters_to_optim:
                            normalized_name = name.lower().replace("_", "")
                            if "bias" not in normalized_name and "layernorm" not in normalized_name:
                                param.data.mul_(decay)

                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch

                    period_reset_log = None
                    if period_step_log is not None:
                        if self._oracle_ceta_controller is not None:
                            pending_control = (
                                self._oracle_ceta_controller.control_for_step(
                                    int(self.state.global_step)
                                )
                            )
                            c_after_step = float(
                                pending_control.clipping_threshold
                            )
                            eta_after_step = float(
                                pending_control.learning_rate
                            )
                        else:
                            c_after_step = float(
                                self.dp_mechanism.clip_threshold
                                if self.dp_mechanism is not None
                                else c_before_step
                            )
                            eta_after_step = float(learning_rate)
                        period_step_log.update(
                            {
                                "C_target": c_after_step,
                                "eta_target": eta_after_step,
                                "C_after_step": c_after_step,
                                "eta_after_step": eta_after_step,
                                "target_control_semantics": (
                                    "pending_lag_one_control_before_optional_"
                                    "period_boundary_reset"
                                ),
                            }
                        )
                        if (
                            period_context.is_period_end
                            and bool(
                                self.args.oracle_ceta_reset_each_period
                            )
                        ):
                            period_reset_log = (
                                self._reset_oracle_ceta_at_period_boundary()
                            )
                        if period_context.is_period_end:
                            self._active_period_start_c = None
                            self._active_period_start_eta = None
                            self._active_anchor_direction = None
                        period_step_log["period_reset"] = period_reset_log
                        period_step_log["C_for_next_step"] = float(
                            self.dp_mechanism.clip_threshold
                            if self.dp_mechanism is not None
                            else c_after_step
                        )
                        period_step_log["eta_for_next_step"] = (
                            float(
                                self._oracle_ceta_controller.control_for_step(
                                    int(self.state.global_step)
                                ).learning_rate
                            )
                            if self._oracle_ceta_controller is not None
                            else float(learning_rate)
                        )

                    oracle_mse_every_step_summary = None
                    if oracle_mse_every_step_pending is not None:
                        if release is None:
                            raise RuntimeError(
                                "every-step shadow cannot be committed without the "
                                "real same-step mechanism release"
                            )
                        if (
                            int(oracle_mse_every_step_pending["state_step"]) + 1
                            != int(self.state.global_step)
                        ):
                            raise RuntimeError(
                                "every-step shadow state does not match committed update"
                            )
                        oracle_mse_every_step_summary = (
                            self._oracle_every_step_writer_instance().append(
                                oracle_mse_every_step_pending["report"],
                                state_step=int(
                                    oracle_mse_every_step_pending["state_step"]
                                ),
                                probe_batch_count=int(
                                    oracle_mse_every_step_pending["probe_batch_count"]
                                ),
                                detail_tier="every_step_minimal",
                                controller_c_mse=(
                                    oracle_mse_every_step_pending["controller_c_mse"]
                                ),
                                training_threshold_used=float(
                                    release.threshold_used
                                ),
                                oracle_controller_enabled=bool(
                                    self.args.oracle_mse_training_controller
                                ),
                                probe_batches_sha256=str(
                                    oracle_mse_every_step_pending[
                                        "probe_batches_sha256"
                                    ]
                                ),
                                raw_scalar_coefficients=(
                                    oracle_mse_every_step_pending[
                                        "raw_scalar_coefficients"
                                    ].tolist()
                                ),
                            )
                        )

                    event = {
                        "event_type": "training_mechanism_release",
                        "step": int(self.state.global_step),
                        "epoch": float(self.state.epoch),
                        "max_steps": int(self.state.max_steps),
                        "method": self.args.method,
                        "num_directions": int(directions_this_step),
                        "configured_scalar_num_directions": int(self.args.n),
                        "period_anchor_num_directions": (
                            self._period_anchor_num_directions()
                            if self._period_anchor_enabled()
                            else 1
                        ),
                        "learning_rate": learning_rate,
                        "accountant_steps": (
                            None
                            if self.privacy_tracker is None
                            else int(self.privacy_tracker.steps)
                        ),
                        "pair_id": os.environ.get("DPAGGZO_PAIR_ID"),
                        "run_id": os.environ.get("DPAGGZO_RUN_ID"),
                        "model_update_mechanism_accounted": (
                            release is not None
                            and not self.args.oracle_mse_training_controller
                            and (
                                not self.args.oracle_ceta_enabled
                                or self._oracle_ceta_is_release_only_private()
                            )
                        ),
                        "nominal_accountant_update_recorded": release is not None,
                        "accountant_is_privacy_guarantee": (
                            release is not None
                            and not self.args.oracle_mse_training_controller
                            and (
                                not self.args.oracle_ceta_enabled
                                or self._oracle_ceta_is_release_only_private()
                            )
                        ),
                        "oracle_ceta_enabled": bool(
                            self.args.oracle_ceta_enabled
                        ),
                        "oracle_ceta_mode": str(self.args.oracle_ceta_mode),
                        "oracle_ceta_selection_policy": str(
                            getattr(
                                self.args,
                                "oracle_ceta_selection_policy",
                                "curve_optimum",
                            )
                        ),
                        "oracle_mse_training_controller_enabled": bool(
                            self.args.oracle_mse_training_controller
                        ),
                        "oracle_mse_every_step_enabled": bool(
                            self.args.oracle_mse_every_step_enabled
                        ),
                        "oracle_mse_every_step_state_recorded": bool(
                            oracle_mse_every_step_summary is not None
                        ),
                        "oracle_mse_every_step_missing_reason": (
                            "empty_poisson_batch_has_no_realized_batch_oracle"
                            if self.args.oracle_mse_every_step_enabled and empty_batch
                            else None
                        ),
                        "oracle_mse_every_step_compact_jsonl": (
                            "oracle_mse_every_step.jsonl"
                            if self.args.oracle_mse_every_step_enabled
                            else None
                        ),
                        "oracle_mse_every_step_owner_full_jsonl": (
                            "oracle_mse_every_step_owner_full.jsonl"
                            if self.args.oracle_mse_every_step_enabled
                            else None
                        ),
                        "contains_non_private_data": (
                            self.args.logging_mode == "diagnostic_non_private"
                        ),
                        "training_event_artifact_claim_eligible": (
                            release is not None
                            and not self.args.oracle_mse_training_controller
                            and (
                                not self.args.oracle_ceta_enabled
                                or self._oracle_ceta_is_release_only_private()
                            )
                            and self.args.privacy_rng_mode == "system"
                            and self.args.logging_mode == "dp_safe"
                        ),
                        "whole_output_artifact_dp_status": "not_established",
                    }
                    if period_step_log is not None:
                        event.update(period_step_log)
                        event["blockwise_direction_period"] = dict(
                            period_step_log
                        )
                    if anchor_direction_log is not None:
                        event["dp_aggzo_period_anchor"] = anchor_direction_log
                    if release is not None:
                        event.update(
                            {
                                "clip_threshold_used": float(release.threshold_used),
                                "clip_threshold_next": float(
                                    self.dp_mechanism.clip_threshold
                                ),
                                "mechanism_threshold_next_before_non_private_oracle": (
                                    float(release.threshold_next)
                                ),
                                "noise_std": float(release.noise_std),
                                "noise_multiplier": float(
                                    self.dp_mechanism.noise_multiplier
                                ),
                                "epsilon": float(self.privacy_tracker.epsilon()),
                                "epsilon_semantics": (
                                    "nominal_counter_only_non_private_oracle_controller"
                                    if (
                                        self.args.oracle_mse_training_controller
                                        or (
                                            self.args.oracle_ceta_enabled
                                            and not self._oracle_ceta_is_release_only_private()
                                        )
                                    )
                                    else "cumulative_per_arm_through_mechanism_step"
                                ),
                                "accountant_scope": (
                                    "nominal_only_not_a_privacy_guarantee"
                                    if (
                                        self.args.oracle_mse_training_controller
                                        or (
                                            self.args.oracle_ceta_enabled
                                            and not self._oracle_ceta_is_release_only_private()
                                        )
                                    )
                                    else "per_arm_training_update_and_slack_releases"
                                ),
                                "delta": float(self.args.dp_delta),
                                "sample_rate": float(self.args.dp_sample_rate),
                                "accountant": self.args.accountant,
                                "adjacency": self.args.adjacency,
                                "privacy_accountant_updates_this_step": 1,
                                "expected_batch_size": float(
                                    self.dp_mechanism.expected_batch_size
                                ),
                            }
                        )
                        event.update(release.diagnostics)
                        if release.slack_indicator is not None:
                            slack_indicator = (
                                release.slack_indicator.detach().float().cpu()
                            )
                            event["slack_indicator"] = slack_indicator.tolist()
                            event["approx_unclipped_fraction"] = float(
                                slack_indicator[0].item()
                            )
                    if oracle_mse_training_step is not None:
                        event["oracle_mse_training_non_private"] = (
                            oracle_mse_training_step
                        )
                    if self._oracle_ceta_step_report is not None:
                        if (
                            int(self._oracle_ceta_step_report["source_step"]) + 1
                            != int(self.state.global_step)
                        ):
                            raise RuntimeError(
                                "oracle C-eta report does not match committed step"
                            )
                        report_key = (
                            "signed_release_ceta"
                            if self._oracle_ceta_is_release_only_private()
                            else "oracle_ceta_non_private"
                        )
                        event[report_key] = self._oracle_ceta_step_report

                    if self.args.logging_mode == "diagnostic_non_private":
                        event["diagnostic_schema_version"] = 1
                        event["elapsed_seconds"] = int(time.time() - start_time)
                        event["realized_batch_size"] = int(stacked_grads.shape[1])
                        event["diagnostic_value_space"] = (
                            "per_example_zeroth_order_directional_coefficients"
                        )
                        event["non_private_diagnostics"] = non_private_diagnostics(
                            stacked_grads,
                            (
                                float(release.threshold_used)
                                if release is not None
                                else float(self.args.dpzero_clip_threshold)
                            ),
                            hist_bins=self.args.diagnostic_hist_bins,
                            expected_batch_size=(
                                None
                                if release is None
                                else self.dp_mechanism.expected_batch_size
                            ),
                            released_update=(
                                None if release is None else release.update
                            ),
                            slaclip_num_bins=(
                                None
                                if release is None
                                else self.dp_mechanism.num_bins
                            ),
                            released_slack_indicator=(
                                None
                                if release is None
                                else release.slack_indicator
                            ),
                        )
                        if (
                            release is not None
                            and self.dp_mechanism.signed_slaclip.oracle_debug
                        ):
                            event["signed_slaclip_oracle_non_private"] = (
                                signed_oracle_diagnostics(
                                    stacked_grads[0],
                                    release.signed_cdf,
                                    release.signed_controller_step,
                                    self.dp_mechanism.signed_slaclip,
                                    current_threshold=release.threshold_used,
                                    expected_batch_size=(
                                        self.dp_mechanism.expected_batch_size
                                    ),
                                    noise_multiplier=self.dp_mechanism.noise_multiplier,
                                )
                            )
                        event["clip_threshold_at_lower_bound"] = bool(
                            release is not None
                            and math.isclose(
                                release.threshold_next,
                                self.args.slaclip_c_min,
                                rel_tol=0.0,
                                abs_tol=0.0,
                            )
                        )
                        event["clip_threshold_at_upper_bound"] = bool(
                            release is not None
                            and math.isclose(
                                release.threshold_next,
                                self.args.slaclip_c_max,
                                rel_tol=0.0,
                                abs_tol=0.0,
                            )
                        )
                        if not empty_batch:
                            with torch.no_grad():
                                private_batch_loss = self.zo_forward(model, inputs).mean()
                            event["post_update_private_batch_loss"] = float(
                                private_batch_loss.item()
                            )

                    if release is not None and self.dp_artifacts is not None:
                        self.dp_artifacts.save_state(
                            global_step=self.state.global_step,
                            mechanism_state=self._mechanism_state_for_artifact(),
                            privacy_state=self.privacy_tracker.state_dict(),
                            privacy_contract=self.dp_privacy_contract,
                        )
                        # Persist the non-rollbackable accountant/mechanism state
                        # before exposing any DP-derived event or callback log.
                        self.dp_artifacts.append_event(event)

                    scalar_logs = {
                        key: value
                        for key, value in event.items()
                        if key
                        not in {
                            "elapsed_seconds",
                            "realized_batch_size",
                            "post_update_private_batch_loss",
                        }
                        and isinstance(value, (int, float))
                        and math.isfinite(float(value))
                    }
                    self.log(scalar_logs)
                    logger.info(str(scalar_logs))

                    del noisy_mean_grad
                    del stacked_grads
                    del grads
                    torch.cuda.empty_cache()

                    self.control = self.callback_handler.on_step_end(args, self.state, self.control)

                    self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)
                else:
                    self.control = self.callback_handler.on_substep_end(args, self.state, self.control)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break
            if step < 0:
                logger.warning(
                    "There seems to be not a single sample in your epoch_iterator, stopping training at step"
                    f" {self.state.global_step}! This is expected if you're using an IterableDataset and set"
                    f" num_steps ({max_steps}) higher than the number of available samples."
                )
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)
            self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)

            if DebugOption.TPU_METRICS_DEBUG in self.args.debug:
                if is_torch_tpu_available():
                    # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
                    xm.master_print(met.metrics_report())
                else:
                    logger.warning(
                        "You enabled PyTorch/XLA debug metrics but you don't have a TPU "
                        "configured. Check your training configuration if this is unexpected."
                    )
            if self.control.should_training_stop:
                break

        if args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        # Archive theta_T before Hugging Face optionally replaces it with the
        # best validation checkpoint. This directory is outside checkpoint-*
        # rotation and remains bound to the final DP accountant/ledger state.
        self._save_oracle_final_snapshot(model, train_dataloader.batch_sampler)

        logger.info("\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n")
        if args.load_best_model_at_end and self.state.best_model_checkpoint is not None:
            # Wait for everyone to get here so we are sur the model has been saved by process 0.
            if is_torch_tpu_available():
                xm.rendezvous("load_best_model_at_end")
            elif args.local_rank != -1:
                dist.barrier()
            elif is_sagemaker_mp_enabled():
                smp.barrier()

            self._load_best_model()

        # Exact loss/timing/batch-size values stay only in the owner-readable
        # privacy ledger. Do not forward them to callbacks, stdout, or remote
        # experiment trackers, even in analysis mode.
        train_loss = 0.0
        metrics = {"train_steps": int(self.state.global_step)}
        self._memory_tracker.stop_and_update_metrics({})

        self.is_in_train = False

        self.log(metrics)

        run_dir = self._get_output_dir(trial)
        checkpoints_sorted = self._sorted_checkpoints(use_mtime=False, output_dir=run_dir)

        # Delete the last checkpoint when save_total_limit=1 if it's different from the best checkpoint.
        if self.state.best_model_checkpoint is not None and self.args.save_total_limit == 1:
            for checkpoint in checkpoints_sorted:
                if checkpoint != self.state.best_model_checkpoint:
                    logger.info(f"Deleting older checkpoint [{checkpoint}] due to args.save_total_limit")
                    shutil.rmtree(checkpoint)

        self.control = self.callback_handler.on_train_end(args, self.state, self.control)

        return TrainOutput(self.state.global_step, train_loss, metrics)


    ############## MeZO ##############

    def zo_perturb_parameters(self, random_seed=None, scaling_factor=1):
        """
        Perturb the parameters with random vector z.
        Input: 
        - random_seed: random seed for MeZO in-place perturbation (if it's None, we will use self.zo_random_seed)
        - scaling_factor: theta = theta + scaling_factor * z * eps
        """

        # Set the random seed to ensure that we sample the same z for perturbation/update
        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
        
        for name, param in self.named_parameters_to_optim:
            z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
            param.data = param.data + scaling_factor * z * self.args.zo_eps


    def zo_forward(self, model, inputs):
        """
        Get (no gradient) loss from the model. Dropout is turned off too.
        """
        model.eval()
        if self.args.non_diff:
            # Non-differentiable objective (may require autoregressive generation)
            return self.zo_forward_nondiff(model, inputs)

        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            if self.args.n_gpu > 1 and not self.args.dpzero:
                # Warning: this is copied from the original Huggingface Trainer. Untested.
                loss = loss.mean()  # mean() to average on multi-gpu parallel training
        return loss.detach()


    def zo_forward_nondiff(self, model, inputs):
        """
        Get (no gradient) non-diffiable loss from the model.
        """
        model.eval()
        assert self.args.task_name == "SQuAD", "Non differentiable objective only supports SQuAD for now."

        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
            args = self.args
            outputs = self.model.generate(
                inputs["input_ids"], do_sample=args.sampling, temperature=args.temperature, 
                num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k, max_new_tokens=min(args.max_new_tokens, args.max_length - inputs["input_ids"].size(1)), 
                num_return_sequences=1, eos_token_id=[self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1], self.tokenizer.eos_token_id],
            )
            output_text = []
            for i in range(len(outputs)):
                output_text.append(self.tokenizer.decode(outputs[i][inputs["input_ids"].size(1):], skip_special_tokens=True).strip())
            f1s = [f1(output_text[i], inputs['gold'][i]) for i in range(len(output_text))]
        
        return -torch.tensor(
            f1s, dtype=torch.float32, device=inputs["input_ids"].device
        )
    

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """
        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        outputs = model(**inputs)
        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is not None:
            if unwrap_model(model)._get_name() in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
            

        return (loss, outputs) if return_outputs else loss

    
    def zo_step(self, model, inputs):
        """
        Estimate gradient by MeZO. Return the loss from f(theta + z)
        """
        args = self.args

        # What parameters to optimize 
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        # Sample the random seed for sampling z
        self.zo_random_seed = np.random.randint(1000000000)

        # First function evaluation
        self.zo_perturb_parameters(scaling_factor=1)
        loss1 = self.zo_forward(model, inputs)

        # Second function evaluation
        self.zo_perturb_parameters(scaling_factor=-2)
        loss2 = self.zo_forward(model, inputs)

        self.projected_grad = ((loss1 - loss2) / (2 * self.args.zo_eps)).item()

        # No gradient accumulation support
        assert self.args.gradient_accumulation_steps == 1

        # Reset model back to its parameters at start of step
        self.zo_perturb_parameters(scaling_factor=1)
        
        return loss1

    def zo_update(self, model):
        """
        Update the parameters with the estimated gradients.
        """
        args = self.args

        # Reset the random seed for sampling zs
        torch.manual_seed(self.zo_random_seed)     

        for name, param in self.named_parameters_to_optim:
            # Resample z
            z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                param.data = param.data - self._get_learning_rate() * (self.projected_grad * z + args.weight_decay * param.data)
            else:
                param.data = param.data - self._get_learning_rate() * (self.projected_grad * z)

        self.lr_scheduler.step()

    ############## Misc overload functions ##############

    def _set_signature_columns_if_needed(self):
        """
        We overload this function for non-differentiable objective training to pass "gold" -- the gold text for the task
        """
        if self._signature_columns is None:
            # Inspect model forward signature to keep only the arguments it accepts.
            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())
            # Labels may be named label or label_ids, the default data collator handles that.
            self._signature_columns += list(set(["label", "label_ids"] + self.label_names))
            self._signature_columns += ["gold"]

    
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """
        We overload this function to fix an FSDP saving bug (before fix, it will likely cause OOM) 
        """

        if output_dir is None:
            output_dir = self.args.output_dir

        if is_torch_tpu_available():
            self._save_tpu(output_dir)
        elif is_sagemaker_mp_enabled():
            # Calling the state_dict needs to be done on the wrapped model and on all processes.
            os.makedirs(output_dir, exist_ok=True)
            state_dict = self.model_wrapped.state_dict()
            if self.args.should_save:
                self._save(output_dir, state_dict=state_dict)
            if IS_SAGEMAKER_MP_POST_1_10:
                # 'user_content.pt' indicates model state_dict saved with smp >= 1.10
                Path(os.path.join(output_dir, "user_content.pt")).touch()
        elif (
            ShardedDDPOption.ZERO_DP_2 in self.args.sharded_ddp
            or ShardedDDPOption.ZERO_DP_3 in self.args.sharded_ddp
            or self.fsdp is not None
        ):
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig
            full_state_dict_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

            # Fix the FSDP loading bug
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, full_state_dict_config):
                state_dict = self.model.state_dict()
            # state_dict = self.model.state_dict()

            if self.args.should_save:
                self._save(output_dir, state_dict=state_dict)
        
        elif self.args.should_save:
            self._save(output_dir)

        # Push to the Hub when `save_model` is called by the user.
        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(commit_message="Model save")
