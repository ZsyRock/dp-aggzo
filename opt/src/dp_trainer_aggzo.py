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
import math
import os
import random
import re
import secrets
import shutil
import sys
import time
import warnings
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
from dp_aggzo.oracle_every_step import EveryStepShadowWriter
from dp_aggzo.oracle_mse import realized_batch_oracle_step
from dp_aggzo.signed_slaclip import (
    signed_oracle_diagnostics,
    signed_slaclip_config_from_namespace,
)
from dp_aggzo.oracle_artifacts import save_oracle_snapshot, verify_snapshot
from dp_aggzo.oracle_shadow import run_shadow_loss_experiment
from dp_aggzo.runtime import (
    PrivacyTracker,
    RunArtifacts,
    direction_seeds,
    make_noise_generators,
    non_private_diagnostics,
    replay_batch_sampler,
)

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

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dp_mechanism = None
        self.privacy_tracker = None
        self.dp_artifacts = None
        self.dp_privacy_contract = None
        self._oracle_probe_batches_cache = None
        self._oracle_every_step_writer = None

    @staticmethod
    def _oracle_steps(args) -> Tuple[int, ...]:
        value = str(getattr(args, "oracle_mse_steps", "")).strip()
        if not value:
            return ()
        return tuple(int(item.strip()) for item in value.split(",") if item.strip())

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

    @classmethod
    def _oracle_states_equal(cls, left: Any, right: Any) -> bool:
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            return bool(torch.equal(left.detach().cpu(), right.detach().cpu()))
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
        learning_rate = float(self._get_learning_rate())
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
            "learning_rate": float(self._get_learning_rate()),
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
        learning_rate = float(self._get_learning_rate())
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
        if self.args.privacy_rng_mode == "system":
            for key in self._DP_GENERATOR_STATE_KEYS:
                state.pop(key, None)
        return state

    def _restore_mechanism_state(self, saved_state: Dict[str, Any]) -> None:
        mechanism_state = dict(saved_state)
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

    def _setup_private_runtime(self, total_steps: int) -> None:
        if not self.args.dpzero or self.args.dp_epsilon <= 0:
            return

        expected_batch_size = self.args.expected_batch_size
        if expected_batch_size is None:
            expected_batch_size = len(self.train_dataset) * self.args.dp_sample_rate
        expected_batch_size = float(expected_batch_size)
        if expected_batch_size <= 0:
            raise ValueError("The public expected batch size must be positive")

        noise_multiplier = get_noise_multiplier(
            target_epsilon=self.args.dp_epsilon,
            target_delta=self.args.dp_delta,
            steps=total_steps,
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
        )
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
        }
        if signed_config.enabled:
            self.dp_privacy_contract["signed_slaclip"] = signed_config.state_dict()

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

        metadata = {
            "schema_version": 2,
            "method": self.args.method,
            "method_label": (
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
            ),
            "nominal_accountant_updates_recorded": True,
            "accountant_is_privacy_guarantee": not bool(
                self.args.oracle_mse_training_controller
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
            "oracle_mse_every_step_probe_policy": str(
                self.args.oracle_mse_every_step_probe_policy
            ),
            "privacy_claim_invalid_reason": (
                "threshold_selected_from_unreleased_current_batch_coefficients"
                if self.args.oracle_mse_training_controller
                else None
            ),
            "contains_non_private_data": (
                self.args.logging_mode == "diagnostic_non_private"
            ),
            "training_event_artifact_claim_eligible": (
                not self.args.oracle_mse_training_controller
                and self.args.privacy_rng_mode == "system"
                and self.args.logging_mode == "dp_safe"
            ),
            "whole_output_artifact_dp_status": "not_established",
            "accountant_scope": (
                "nominal_only_not_a_privacy_guarantee"
                if self.args.oracle_mse_training_controller
                else "per_arm_training_update_and_slack_releases"
            ),
            "epsilon_semantics": (
                "nominal_counter_only_non_private_oracle_controller"
                if self.args.oracle_mse_training_controller
                else "cumulative_per_arm_through_mechanism_step"
            ),
            "evaluation_data_assumption": "public_required_not_verified",
            "joint_pair_release_requires_composition": True,
            "training_event_artifact_status": (
                "ineligible_data_dependent_non_private_oracle_controller"
                if self.args.oracle_mse_training_controller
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

                all_random_seeds = direction_seeds(
                    self.args.random_direction_seed,
                    self.state.global_step,
                    self.args.n,
                )
                empty_batch = not inputs
                grads = []
                if not empty_batch:
                    private_batch_size = self._private_batch_size(inputs)
                    for multi_d_idx in range(self.args.n):
                        random_seed = int(all_random_seeds[multi_d_idx])
                        torch.manual_seed(random_seed)
                        scalar = self.args.zo_eps
                        for name, param in self.named_parameters_to_optim:
                            z = torch.normal(
                                mean=0,
                                std=1,
                                size=param.data.size(),
                                device=param.data.device,
                                dtype=param.data.dtype,
                            )
                            param.data = param.data + scalar * z
                            del z
                        loss1 = self.zo_forward(model, inputs)

                        torch.manual_seed(random_seed)
                        scalar = -2 * self.args.zo_eps
                        for name, param in self.named_parameters_to_optim:
                            z = torch.normal(
                                mean=0,
                                std=1,
                                size=param.data.size(),
                                device=param.data.device,
                                dtype=param.data.dtype,
                            )
                            param.data = param.data + scalar * z
                            del z
                        loss2 = self.zo_forward(model, inputs)

                        torch.manual_seed(random_seed)
                        scalar = self.args.zo_eps
                        for name, param in self.named_parameters_to_optim:
                            z = torch.normal(
                                mean=0,
                                std=1,
                                size=param.data.size(),
                                device=param.data.device,
                                dtype=param.data.dtype,
                            )
                            param.data = param.data + scalar * z
                            del z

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
                    stacked_grads = torch.stack(grads, dim=0) / self.args.n
                    if self.args.logging_mode == "diagnostic_non_private":
                        self.current_flos += float(self.floating_point_ops(inputs))
                else:
                    # An empty Poisson sample is still a mechanism invocation.
                    stacked_grads = torch.empty(
                        (self.args.n, 0),
                        dtype=torch.float32,
                        device=self.args.device,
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

                release = None
                if self.args.dp_epsilon > 0:
                    if self.dp_mechanism is None or self.privacy_tracker is None:
                        raise RuntimeError("Private runtime was not initialized")
                    release = self.dp_mechanism.release(stacked_grads)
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
                    if (
                        release.signed_controller_step is not None
                        and release.signed_controller_step.fallback
                    ):
                        logger.warning(
                            "Signed SlaClip controller kept C_t at mechanism step %d: %s",
                            int(self.state.global_step) + 1,
                            release.signed_controller_step.fallback_reason,
                        )
                else:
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
                    learning_rate = float(self._get_learning_rate())
                    for j in range(self.args.n):
                        random_seed = int(all_random_seeds[j])
                        scalar = learning_rate * noisy_mean_grad[j]
                        torch.manual_seed(random_seed)
                        for name, param in self.named_parameters_to_optim:
                            z = torch.normal(
                                mean=0,
                                std=1,
                                size=param.data.size(),
                                device=param.data.device,
                                dtype=param.data.dtype,
                            )
                            param.data = param.data - scalar * z
                            del z

                    # Decoupled weight decay is applied once per optimizer step.
                    if self.args.weight_decay:
                        decay = 1.0 - learning_rate * float(self.args.weight_decay)
                        for name, param in self.named_parameters_to_optim:
                            normalized_name = name.lower().replace("_", "")
                            if "bias" not in normalized_name and "layernorm" not in normalized_name:
                                param.data.mul_(decay)

                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch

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
                        "num_directions": int(self.args.n),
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
                        ),
                        "nominal_accountant_update_recorded": release is not None,
                        "accountant_is_privacy_guarantee": (
                            release is not None
                            and not self.args.oracle_mse_training_controller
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
                            and self.args.privacy_rng_mode == "system"
                            and self.args.logging_mode == "dp_safe"
                        ),
                        "whole_output_artifact_dp_status": "not_established",
                    }
                    if release is not None:
                        event.update(
                            {
                                "clip_threshold_used": float(release.threshold_used),
                                "clip_threshold_next": float(release.threshold_next),
                                "noise_std": float(release.noise_std),
                                "noise_multiplier": float(
                                    self.dp_mechanism.noise_multiplier
                                ),
                                "epsilon": float(self.privacy_tracker.epsilon()),
                                "epsilon_semantics": (
                                    "nominal_counter_only_non_private_oracle_controller"
                                    if self.args.oracle_mse_training_controller
                                    else "cumulative_per_arm_through_mechanism_step"
                                ),
                                "accountant_scope": (
                                    "nominal_only_not_a_privacy_guarantee"
                                    if self.args.oracle_mse_training_controller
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
