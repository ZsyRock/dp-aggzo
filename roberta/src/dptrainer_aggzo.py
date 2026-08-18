"""The Trainer class, to easily train a 🤗 Transformers from scratch or finetune it on a new task."""

import collections
import inspect
import json
import math
import os
import re
import secrets
import shutil
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from packaging import version
from torch import nn
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.sampler import RandomSampler, SequentialSampler
from torch.optim.lr_scheduler import LambdaLR
import math
import time

import transformers
from transformers.file_utils import (
    is_datasets_available,
    is_in_notebook,
    is_torch_tpu_available,
)
from transformers.integrations import (
    is_comet_available,
    is_optuna_available,
    is_ray_available,
    is_tensorboard_available,
    is_wandb_available,
)
from transformers.optimization import (
    AdamW,
    get_linear_schedule_with_warmup,
    get_scheduler,
)

from transformers.trainer_callback import (
    DefaultFlowCallback,
    ProgressCallback,
)
from transformers.trainer_utils import (
    default_compute_objective,
)
from transformers.training_args import TrainingArguments
from transformers.utils import logging
from transformers.trainer_utils import TrainOutput

from tqdm import tqdm, trange
from torch.optim import SGD
import torch.nn.functional as F

from src.linearhead_trainer import LinearHeadTrainer
from transformers.trainer_callback import TrainerState

import copy

from opacus.accountants.utils import get_noise_multiplier
from dp_aggzo.mechanism import DPAggZOMechanism
from dp_aggzo.signed_slaclip import (
    signed_oracle_diagnostics,
    signed_slaclip_config_from_namespace,
)
from dp_aggzo.runtime import (
    PrivacyTracker,
    RunArtifacts,
    direction_seeds,
    make_noise_generators,
    non_private_diagnostics,
    replay_batch_sampler,
)
from transformers.trainer_pt_utils import DistributedSamplerWithLoop

from transformers.training_args import ParallelMode
from transformers.trainer_utils import has_length
from opacus.data_loader import DPDataLoader
from transformers.trainer_utils import seed_worker
from opacus.utils.uniform_sampler import (
    DistributedUniformWithReplacementSampler,
    UniformWithReplacementSampler,
)

_use_native_amp = False
_use_apex = False

DEFAULT_CALLBACKS = [DefaultFlowCallback]
DEFAULT_PROGRESS_CALLBACK = ProgressCallback

# this is tmd the code to run.
if is_in_notebook():
    from transformers.utils.notebook import NotebookProgressCallback

    DEFAULT_PROGRESS_CALLBACK = NotebookProgressCallback

# Check if Pytorch version >= 1.6 to switch between Native AMP and Apex
if version.parse(torch.__version__) < version.parse("1.6"):
    from transformers.file_utils import is_apex_available

    if is_apex_available():
        from apex import amp
    _use_apex = True
else:
    _use_native_amp = True
    from torch.cuda.amp import autocast

if version.parse(torch.__version__) < version.parse("1.2"):
    _use_ddp_no_sync = False
else:
    _use_ddp_no_sync = True

if is_datasets_available():
    import datasets

if is_torch_tpu_available():
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    import torch_xla.distributed.parallel_loader as pl

if is_tensorboard_available():
    from transformers.integrations import TensorBoardCallback

    DEFAULT_CALLBACKS.append(TensorBoardCallback)


if is_wandb_available():
    from transformers.integrations import WandbCallback

    DEFAULT_CALLBACKS.append(WandbCallback)

if is_comet_available():
    from transformers.integrations import CometCallback

    DEFAULT_CALLBACKS.append(CometCallback)

if is_optuna_available():
    import optuna

if is_ray_available():
    from ray import tune

logger = logging.get_logger(__name__)
logger.setLevel(logging.INFO)

########## The above part is copied from Transformers' trainer (3.4.0) ##########


def default_dev_objective(metrics):
    """
    Objective used for picking the best model on development sets
    """
    if "eval_mnli/acc" in metrics:
        return metrics["eval_mnli/acc"]
    elif "eval_mnli-mm/acc" in metrics:
        return metrics["eval_mnli-mm/acc"]
    elif "eval_f1" in metrics:
        return metrics["eval_f1"]
    elif "eval_mcc" in metrics:
        return metrics["eval_mcc"]
    elif "eval_pearson" in metrics:
        return metrics["eval_pearson"]
    elif "eval_acc" in metrics:
        return metrics["eval_acc"]

    raise Exception("No metric founded for {}".format(metrics))


def dpzero_clip(loss_diff, C=1.0):
    tmp = torch.min(
        torch.ones_like(loss_diff),
        torch.div(C * torch.ones_like(loss_diff), torch.abs(loss_diff)),
    )
    return torch.mul(tmp, loss_diff)


class Trainer(LinearHeadTrainer):
    """
    Adding some functions based on Transformers' Trainer class.
    """

    def __init__(self, model=None, args=None, data_collator=None, train_dataset=None, 
                 eval_dataset=None, tokenizer=None, model_init=None, compute_metrics=None,
                 callbacks=None, optimizers=(None, None), task_name=None, **kwargs):
        super().__init__(model=model, args=args, data_collator=data_collator, train_dataset=train_dataset,
                          eval_dataset=eval_dataset, tokenizer=tokenizer, model_init=model_init, 
                          compute_metrics=compute_metrics, callbacks=callbacks, optimizers=optimizers)
        self.task_name = task_name
        self.dp_mechanism = None
        self.privacy_tracker = None
        self.dp_artifacts = None
        self.dp_privacy_contract = None
        self._diagnostic_evaluation_call_index = 0

    def _append_diagnostic_evaluation_event(
        self, metrics: Dict[str, Any], dataset_size: int
    ) -> None:
        """Append public evaluation metrics to the owner-only analysis ledger.

        This is deliberately separate from ``privacy_events.jsonl``: an
        analysis run already contains exact private-training diagnostics, while
        the evaluation data is assumed public by the repository privacy
        contract.  No examples, logits, labels, or per-example losses are
        retained here.
        """

        if (
            not getattr(self.args, "dpzero", False)
            or self.args.logging_mode != "diagnostic_non_private"
        ):
            return

        self._diagnostic_evaluation_call_index += 1
        json_metrics: Dict[str, Any] = {}
        for key, value in metrics.items():
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, (bool, int, float, str)) or value is None:
                json_metrics[str(key)] = value
            else:
                json_metrics[str(key)] = str(value)

        event = {
            "schema_version": 1,
            "event_type": "public_evaluation",
            "privacy_classification": (
                "analysis_only_run_with_public_evaluation_metrics"
            ),
            "whole_output_artifact_dp_status": "non_private_owner_only",
            "evaluation_call_index": self._diagnostic_evaluation_call_index,
            "step": int(getattr(self.state, "global_step", 0)),
            "epoch": float(getattr(self, "epoch", 0.0)),
            "dataset_size": int(dataset_size),
            "metrics": json_metrics,
        }
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "evaluation_events.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")

    @staticmethod
    def _assert_per_example_loss(
        loss: torch.Tensor, batch_name: str, expected_batch_size: int
    ) -> None:
        if not isinstance(loss, torch.Tensor):
            raise TypeError(f"{batch_name} loss must be a torch.Tensor")
        if loss.ndim != 1 or loss.shape[0] != expected_batch_size:
            raise RuntimeError(
                f"{batch_name} loss must have shape [{expected_batch_size}] in DP "
                f"mode; got {tuple(loss.shape)}"
            )
        if not torch.isfinite(loss).all():
            raise RuntimeError(f"{batch_name} loss contains NaN or infinity")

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
        }
        if signed_config.enabled:
            self.dp_privacy_contract["signed_slaclip"] = signed_config.state_dict()

        saved_state = self.dp_artifacts.load_state()
        event_steps = self.dp_artifacts.event_steps()
        if self.state.global_step > 0 and saved_state is None:
            raise RuntimeError(
                "Cannot resume a private run without dp_runtime_state.pt; "
                "the clipping threshold and accountant state would be lost"
            )
        if self.state.global_step == 0 and (
            saved_state is not None or event_steps
        ):
            raise RuntimeError(
                "Refusing to start a fresh private run in an output directory "
                "that already contains DP runtime artifacts"
            )
        if saved_state is not None:
            saved_step = int(saved_state["global_step"])
            if saved_step != int(self.state.global_step):
                raise RuntimeError(
                    "DP runtime checkpoint step does not match TrainerState: "
                    f"{saved_step} != {self.state.global_step}"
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
            mechanism_state = saved_state.get("mechanism", {})
            if self.args.privacy_rng_mode == "system" and any(
                key in mechanism_state
                for key in ("update_generator_state", "slack_generator_state")
            ):
                raise RuntimeError(
                    "system-mode DP state must not contain persisted noise RNG state"
                )

        metadata = {
            "schema_version": 2,
            "method": self.args.method,
            "method_label": (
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
            "adjacency": self.args.adjacency,
            "privacy_rng_mode": self.args.privacy_rng_mode,
            "dp_rng_state_persisted": self.args.privacy_rng_mode
            == "reproducible_non_private",
            "logging_mode": self.args.logging_mode,
            "model_update_mechanism_accounted": True,
            "contains_non_private_data": (
                self.args.logging_mode == "diagnostic_non_private"
            ),
            "training_event_artifact_claim_eligible": (
                self.args.privacy_rng_mode == "system"
                and self.args.logging_mode == "dp_safe"
            ),
            "whole_output_artifact_dp_status": "not_established",
            "accountant_scope": "per_arm_training_update_and_slack_releases",
            "epsilon_semantics": "cumulative_per_arm_through_mechanism_step",
            "evaluation_data_assumption": "public_required_not_verified",
            "joint_pair_release_requires_composition": True,
            "training_event_artifact_status": (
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
        ledger_gap = None
        if saved_state is not None:
            mechanism_state = dict(saved_state["mechanism"])
            if self.args.privacy_rng_mode == "system":
                # A formal run never writes its secret DP RNG state. Resume
                # with fresh independent randomness while restoring C_t.
                fresh_state = self.dp_mechanism.state_dict()
                fresh_state.update(mechanism_state)
                mechanism_state = fresh_state
            self.dp_mechanism.load_state_dict(mechanism_state)
            self.privacy_tracker.load_state_dict(saved_state["privacy"])
            last_event_step = event_steps[-1] if event_steps else 0
            if last_event_step < int(self.state.global_step):
                ledger_gap = (last_event_step, int(self.state.global_step))

        # Do not overwrite prior provenance until every immutable state and
        # mechanism check above has succeeded.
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

        if ledger_gap is not None:
            last_event_step, committed_step = ledger_gap
            logger.warning(
                "Privacy ledger ended at step %d while the committed DP state is %d; "
                "recording a conservative audit-gap marker",
                last_event_step,
                committed_step,
            )
            self.dp_artifacts.append_event(
                {
                    "step": committed_step,
                    "event_type": "audit_gap_marker",
                    "missing_event_steps_after": int(last_event_step),
                    "committed_accountant_steps": int(self.privacy_tracker.steps),
                }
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

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        """
        Based on Transformers' default one, we add fixing layer option where the bottom n layers' parameters
        are fixed and only the top layers are further fine-tuned.
        """
        if self.args.hf_inference_model:
            return

        if self.optimizer is None:
            params = {}
            for n, p in self.model.named_parameters():
                if self.args.fix_layers > 0:
                    if "encoder.layer" in n:
                        try:
                            layer_num = int(
                                n[n.find("encoder.layer") + 14 :].split(".")[0]
                            )
                        except:
                            print(n)
                            raise Exception("")
                        if layer_num >= self.args.fix_layers:
                            print("yes", n)
                            params[n] = p
                        else:
                            print("no ", n)
                    elif "embeddings" in n:
                        print("no ", n)
                    else:
                        print("yes", n)
                        params[n] = p
                else:
                    params[n] = p
            no_decay = ["bias", "LayerNorm.weight"]
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in params.items()
                        if not any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in params.items() if any(nd in n for nd in no_decay)
                    ],
                    "weight_decay": 0.0,
                },
            ]
            if self.args.optimizer == "adam":
                self.optimizer = AdamW(
                    optimizer_grouped_parameters,
                    lr=self.args.learning_rate,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
            elif self.args.optimizer == "sgd":
                self.optimizer = SGD(
                    optimizer_grouped_parameters, lr=self.args.learning_rate
                )
            else:
                raise NotImplementedError
        if self.lr_scheduler is None:
            self.lr_scheduler = get_scheduler(
                self.args.lr_scheduler_type,
                optimizer=self.optimizer,
                num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                num_training_steps=num_training_steps,
            )

    def should_optim(self, name, param):
        return (
            not self.args.layer_wise_optim
            or f".{self.state.global_step % self.model.config.num_hidden_layers}."
            in name
        ) and param.requires_grad

    def zo_forward(
        self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]]
    ) -> torch.Tensor:
        model.eval()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        self.state.zo_forward_step += 1
        return loss.detach()
    
    def compute_model_loss(self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]]) -> torch.Tensor:
        model.eval()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        return loss.detach()
    
    def efficient_perturb_parameters(
        self, model: nn.Module, random_seed: int, scaling_factor=1
    ):
        scalar = scaling_factor * self.args.zero_order_eps   
        torch.manual_seed(random_seed)
        for name, param in self.named_parameters_to_optim:
            z = torch.normal(mean=0,std=1,size=param.data.size(),device=param.data.device,dtype=param.data.dtype)
            param.data = param.data + scalar * z 
            del z
        return model

    def perturb_parameters(
        self, model: nn.Module, random_vector=None, scaling_factor=1
    ):
        if random_vector is None:
            random_vector = {}

        for name, param in self.named_parameters_to_optim:
            if name in random_vector:
                z = random_vector[name]
            else:
                z = torch.normal(mean=0,std=1,size=param.data.size(),device=param.data.device,dtype=param.data.dtype)
                random_vector[name] = z
            param.data = param.data + (scaling_factor * self.args.zero_order_eps) * z 
            del z
        return model, random_vector

    def get_num_samples(self):
        if self.args.zero_order_sample_scheduler is None:
            noise_sample_time = 1
        elif self.args.zero_order_sample_scheduler == "linear":
            noise_sample_time = max(
                1,
                int(
                    self.state.global_step
                    / self.args.max_steps
                    * self.args.zero_order_sample
                ),
            )
        elif self.args.zero_order_sample_scheduler == "constant":
            noise_sample_time = int(self.args.zero_order_sample)
        else:
            raise NotImplementedError

        return noise_sample_time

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

        generator = None
        if self.args.world_size <= 1:
            generator = torch.Generator()
            if self.args.privacy_rng_mode == "system":
                # Poisson-sampling randomness must remain internal for the
                # subsampling-amplified accountant.  Never persist or log it.
                seed = secrets.randbits(63)
            elif self.args.sampler_seed is not None:
                seed = self.args.sampler_seed
            else:
                raise ValueError(
                    "reproducible_non_private mode requires an explicit sampler_seed"
                )
            generator.manual_seed(seed)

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
            train_batch_sampler = DistributedUniformWithReplacementSampler(
                total_size=len(train_dataset),  # type: ignore[assignment, arg-type]
                sample_rate=self.args.dp_sample_rate,
                generator=generator,
            )

        return DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            collate_fn=data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=seed_worker,
        )

    def train(self, model_path=None, dev_objective=None):
        """
        Main training entry point.

        The training logic is directly borrowed from transformers.Trainer (version 3.0.2).
        Add early stopping.
        """
        if self.args.from_linearhead and model_path is None:
            super().train(
                model_path, dev_objective
            )  # Train output layer using LinearHeadTrainer

        self.best_dir = None
        self.objective = -float("inf")
        self.dev_objective = (
            dev_objective if dev_objective is not None else default_dev_objective
        )

        # Data loading.
        train_dataloader = self.get_train_dataloader()
        
        num_update_steps_per_epoch = (
            len(train_dataloader) // self.args.gradient_accumulation_steps
        )
        if num_update_steps_per_epoch == 0:
            num_update_steps_per_epoch = 1
        if self.args.max_steps > 0:
            t_total = self.args.max_steps
            num_train_epochs = self.args.max_steps // num_update_steps_per_epoch + int(
                self.args.max_steps % num_update_steps_per_epoch > 0
            )
        else:
            t_total = int(
                len(train_dataloader)
                // self.args.gradient_accumulation_steps
                * self.args.num_train_epochs
            )
            num_train_epochs = self.args.num_train_epochs

        self.create_optimizer_and_scheduler(num_training_steps=t_total)
        optimizer = self.optimizer
        scheduler = self.lr_scheduler

        # Check if saved optimizer or scheduler states exist
        if (
            model_path is not None
            and os.path.isfile(os.path.join(model_path, "optimizer.pt"))
            and os.path.isfile(os.path.join(model_path, "scheduler.pt"))
        ):
            # Load in optimizer and scheduler states
            optimizer.load_state_dict(
                torch.load(
                    os.path.join(model_path, "optimizer.pt"),
                    map_location=self.args.device,
                )
            )
            scheduler.load_state_dict(
                torch.load(os.path.join(model_path, "scheduler.pt"))
            )

        model = self.model

        if self.args.fp16 and _use_apex:
            if not transformers.is_apex_available():
                raise ImportError(
                    "Please install apex from https://www.github.com/nvidia/apex to use fp16 training."
                )
            model, optimizer = amp.initialize(
                model, optimizer, opt_level=self.args.fp16_opt_level
            )

        # Multi-gpu training (should be after apex fp16 initialization)
        if self.args.n_gpu > 1:
            model = torch.nn.DataParallel(model)

        # Distributed training (should be after apex fp16 initialization)
        if self.args.local_rank != -1:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.args.local_rank],
                output_device=self.args.local_rank,
                find_unused_parameters=True,
            )

        # Train
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", self.num_examples(train_dataloader))
        logger.info("  Num Epochs = %d", num_train_epochs)
        logger.info("  Total optimization steps = %d", t_total)

        self.state = TrainerState()
        self.state.global_step = 0
        start_time = time.time()
        self.state.zo_forward_step = 0
        self.epoch = 0
        epochs_trained = 0
        steps_trained_in_current_epoch = 0

        if self.args.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        # Check if continuing training from a checkpoint
        if model_path is not None:
            # set global_step to global_step of last saved checkpoint from model path
            try:
                self.state.global_step = int(model_path.split("-")[-1].split("/")[0])
                epochs_trained = self.state.global_step // (
                    len(train_dataloader) // self.args.gradient_accumulation_steps
                )
                steps_trained_in_current_epoch = self.state.global_step % (
                    len(train_dataloader) // self.args.gradient_accumulation_steps
                )

                logger.info(
                    "  Continuing training from checkpoint, will skip to saved global_step"
                )
                logger.info("  Continuing training from epoch %d", epochs_trained)
                logger.info(
                    "  Continuing training from global step %d", self.state.global_step
                )
                logger.info(
                    "  Will skip the first %d steps in the first epoch",
                    steps_trained_in_current_epoch,
                )
            except ValueError:
                self.state.global_step = 0
                logger.info("  Starting fine-tuning.")

        tr_loss = torch.tensor(0.0).to(self.args.device)
        logging_loss_scalar = 0.0
        model.zero_grad()
        metrics = None

        # Use one calibrated accountant for both arms. Dataset size is treated as
        # public (or B is supplied explicitly), so there is no separate Laplace
        # release and no hidden 5% privacy-budget split.
        self._setup_private_runtime(t_total)
        if (
            self.args.privacy_rng_mode == "reproducible_non_private"
            and self.state.global_step > 0
        ):
            replay_batch_sampler(
                train_dataloader.batch_sampler, int(self.state.global_step)
            )
            steps_trained_in_current_epoch = 0
            logger.info(
                "Replayed %d deterministic Poisson sampler draws for resume",
                self.state.global_step,
            )
            
        for epoch in range(epochs_trained, int(num_train_epochs)):

            if isinstance(train_dataloader, DataLoader) and isinstance(
                train_dataloader.sampler, DistributedSampler
            ):
                train_dataloader.sampler.set_epoch(epoch)

            epoch_iterator = tqdm(train_dataloader, desc="Iteration", disable=True)

            # Reset the past mems state at the beginning of each epoch if necessary.
            if self.args.past_index >= 0:
                self._past = None

            for step, inputs in enumerate(epoch_iterator):
                if self.args.sync_embedding_layers:
                    assert (
                        model.module.model_type == "opt"
                    ), "did not implement embedding layer synchronization for non-OPT models"
                    model.module.model.decoder.embed_tokens.weight = (
                        model.module.lm_head.weight
                    )

                # Skip past any already trained steps if resuming training
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    continue

                if self.args.zero_order_optim:
                    # Get parameters that should be optimized (for layer-wise optimization and prefix-tuning)
                    total_params = 0
                    self.named_parameters_to_optim = []
                    for name, param in model.named_parameters():
                        if self.should_optim(name, param):
                            self.named_parameters_to_optim.append((name, param))
                            total_params += 1
                    # print(f"Total number of parameters to optimize: {total_params}")

                    all_random_seeds = direction_seeds(
                        self.args.random_direction_seed,
                        self.state.global_step,
                        self.args.n,
                    )
                    empty_batch = not inputs
                    grads = []
                    if not empty_batch:
                        input_ids = inputs.get("input_ids")
                        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim == 0:
                            raise RuntimeError(
                                "DP batches must contain a batched input_ids tensor"
                            )
                        private_batch_size = int(input_ids.shape[0])
                        for multi_d_idx in range(self.args.n):
                            random_seed = int(all_random_seeds[multi_d_idx])
                            with torch.no_grad():
                                model = self.efficient_perturb_parameters(
                                    model, random_seed
                                )
                                loss1 = self.zo_forward(model, inputs)
                                model = self.efficient_perturb_parameters(
                                    model, random_seed, scaling_factor=-2
                                )
                                loss2 = self.zo_forward(model, inputs)
                            model = self.efficient_perturb_parameters(model, random_seed)

                            self._assert_per_example_loss(
                                loss1, "positive perturbation", private_batch_size
                            )
                            self._assert_per_example_loss(
                                loss2, "negative perturbation", private_batch_size
                            )
                            if loss1.shape != loss2.shape:
                                raise RuntimeError("The two perturbed losses have different shapes")
                            projected_grad = (loss1 - loss2) / (
                                2 * self.args.zero_order_eps
                            )
                            grads.append(projected_grad)

                        # Shape: [num_directions, realized_batch]. Division by
                        # num_directions is part of the DP-AggZO query definition.
                        stacked_grads = torch.stack(grads, dim=0) / self.args.n
                    else:
                        # An empty Poisson minibatch is still one Gaussian
                        # mechanism invocation and therefore one accountant step.
                        stacked_grads = torch.empty(
                            (self.args.n, 0),
                            dtype=torch.float32,
                            device=self.args.device,
                        )

                    release = None
                    if self.args.dp_epsilon > 0:
                        if self.dp_mechanism is None or self.privacy_tracker is None:
                            raise RuntimeError("Private runtime was not initialized")
                        release = self.dp_mechanism.release(stacked_grads)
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

                    learning_rate = float(self.args.learning_rate)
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

                    # Apply decoupled weight decay once per optimizer step, not
                    # once per random direction.
                    if self.args.weight_decay:
                        decay = 1.0 - learning_rate * float(self.args.weight_decay)
                        for name, param in self.named_parameters_to_optim:
                            normalized_name = name.lower().replace("_", "")
                            if "bias" not in normalized_name and "layernorm" not in normalized_name:
                                param.data.mul_(decay)

                    self.state.global_step += 1
                    self.epoch = epoch + (step + 1) / len(epoch_iterator)

                    event = {
                        "event_type": "training_mechanism_release",
                        "step": int(self.state.global_step),
                        "epoch": float(self.epoch),
                        "max_steps": int(self.args.max_steps),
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
                        "model_update_mechanism_accounted": release is not None,
                        "contains_non_private_data": (
                            self.args.logging_mode == "diagnostic_non_private"
                        ),
                        "training_event_artifact_claim_eligible": (
                            release is not None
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
                                    "cumulative_per_arm_through_mechanism_step"
                                ),
                                "accountant_scope": (
                                    "per_arm_training_update_and_slack_releases"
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
                                eval_loss = self.compute_model_loss(model, inputs)
                            event["post_update_private_batch_loss"] = float(
                                eval_loss.mean().item()
                            )

                    if release is not None and self.dp_artifacts is not None:
                        mechanism_state = dict(self.dp_mechanism.state_dict())
                        if self.args.privacy_rng_mode == "system":
                            mechanism_state.pop("update_generator_state", None)
                            mechanism_state.pop("slack_generator_state", None)
                        self.dp_artifacts.save_state(
                            global_step=self.state.global_step,
                            mechanism_state=mechanism_state,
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

                    if (
                        self.args.eval_steps > 0
                        and self.state.global_step % self.args.eval_steps == 0
                    ):
                        self.evaluate()

                if self.state.global_step >= self.args.max_steps:
                    epoch_iterator.close()
                    break
            if self.state.global_step >= self.args.max_steps:
                break

            if self.args.tpu_metrics_debug or self.args.debug:
                # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
                xm.master_print(met.metrics_report())

        self.evaluate()

        if self.args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        logger.info(
            "\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n"
        )
        return (
            TrainOutput(
                self.state.global_step, tr_loss / self.state.global_step, metrics
            ),
            self.objective,
        )

    """
    Difference compared to original implementation: return output instead of output.metrics (so there is also the logits)
    """

    def evaluate(self, eval_dataset: Optional[Dataset] = None) -> Dict[str, float]:
        """
        Run evaluation and returns metrics.

        The calling script will be responsible for providing a method to compute metrics, as they are
        task-dependent (pass it to the init :obj:`compute_metrics` argument).

        You can also subclass and override this method to inject custom behavior.

        Args:
            eval_dataset (:obj:`Dataset`, `optional`):
                Pass a dataset if you wish to override :obj:`self.eval_dataset`. If it is an :obj:`datasets.Dataset`,
                columns not accepted by the ``model.forward()`` method are automatically removed. It must implement
                the :obj:`__len__` method.

        Returns:
            A dictionary containing the evaluation loss and the potential metrics computed from the predictions.
        """
        if eval_dataset is not None and not isinstance(
            eval_dataset, collections.abc.Sized
        ):
            raise ValueError("eval_dataset must implement __len__")

        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        output = self.prediction_loop(eval_dataloader, description="Evaluation")

        self.log(output.metrics)
        logger.info(output.metrics)
        self._append_diagnostic_evaluation_event(
            output.metrics, dataset_size=len(eval_dataloader.dataset)
        )

        if self.args.tpu_metrics_debug or self.args.debug:
            # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
            xm.master_print(met.metrics_report())

        return output
