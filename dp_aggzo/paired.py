"""Strict paired-experiment planning for the legacy RoBERTa launcher.

Every base configuration expands to exactly two runs: the unmodified baseline
and SlaClip applied to that same baseline.  Scientific parameters live only in
the base configuration; an arm is allowed to add method identity and output
metadata, but cannot override training, privacy, or seed settings.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import yaml

from .signed_slaclip import SignedSlaClipConfig

SCHEMA_VERSION = 1
ALLOWED_METHODS: Tuple[str, str] = ("baseline", "slaclip")
ALLOWED_BASE_ALGORITHMS: Tuple[str, str] = ("dpzero", "dpaggzo")
ALLOWED_PRIVACY_RNG_MODES: Tuple[str, str] = (
    "system",
    "reproducible_non_private",
)

# These keys represented older, independently configurable arms.  Accepting
# them would reintroduce the possibility that the two methods silently receive
# different hyperparameters.
_LEGACY_FIELD_NAMES = {
    "arm",
    "arms",
    "comparison",
    "comparisons",
    "method",
    "methods",
    "methodname",
    "variant",
    "variants",
    "baseline",
    "slaclipq",
    "useslaclip",
    "useslaclipq",
    "randomdirectionanddpnoise",
}
_ARM_ENV_KEYS = {
    "METHOD",
    "TAG",
    "DPAGGZO_PAIR_ID",
    "DPAGGZO_CONFIG_HASH",
    "DPAGGZO_RUN_ID",
    "OUTPUT_DIR",
    "SIGNED_SLACLIP_ENABLED",
}


class PairConfigError(ValueError):
    """Raised when a base config cannot define a fair experiment pair."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate keys instead of taking the last."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.nodes.MappingNode, deep: bool = False
) -> Dict[Any, Any]:
    mapping: Dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found duplicate key {!r}".format(key),
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def validate_method(method: str) -> str:
    """Return an allowed method without accepting case or punctuation aliases."""

    if method not in ALLOWED_METHODS:
        raise PairConfigError(
            "method must be exactly one of {}; aliases and SlaClip-Q are not "
            "supported (got {!r})".format(ALLOWED_METHODS, method)
        )
    return method


def _normalized_identifier(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _reject_legacy_fields(value: Any, path: str = "config") -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise PairConfigError(
                    "{} contains a non-string key: {!r}".format(path, key)
                )
            normalized = _normalized_identifier(key)
            if normalized in _LEGACY_FIELD_NAMES or "slaclipq" in normalized:
                raise PairConfigError(
                    "legacy or method-specific field {!r} is forbidden at {}; "
                    "the pair generator owns the two method arms".format(key, path)
                )
            _reject_legacy_fields(nested, "{}.{}".format(path, key))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            _reject_legacy_fields(nested, "{}[{}]".format(path, index))


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PairConfigError("{} must be a mapping".format(path))
    return value


def _expect_keys(
    value: Mapping[str, Any],
    path: str,
    required: Iterable[str],
    optional: Iterable[str] = (),
) -> None:
    required_set = set(required)
    allowed = required_set | set(optional)
    missing = sorted(required_set - set(value))
    unknown = sorted(set(value) - allowed)
    if missing:
        raise PairConfigError(
            "{} is missing required fields: {}".format(path, ", ".join(missing))
        )
    if unknown:
        raise PairConfigError(
            "{} contains unknown fields: {}".format(path, ", ".join(unknown))
        )


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PairConfigError("{} must be a non-empty string".format(path))
    return value.strip()


def _integer(value: Any, path: str, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PairConfigError("{} must be an integer".format(path))
    if minimum is not None and value < minimum:
        raise PairConfigError("{} must be >= {}".format(path, minimum))
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise PairConfigError("{} must be a boolean".format(path))
    return value


def _number(value: Any, path: str, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PairConfigError("{} must be numeric".format(path))
    result = float(value)
    if not (result == result and abs(result) != float("inf")):
        raise PairConfigError("{} must be finite".format(path))
    if minimum is not None and result < minimum:
        raise PairConfigError("{} must be >= {}".format(path, minimum))
    return result


def _positive_number(value: Any, path: str) -> float:
    result = _number(value, path)
    if result <= 0:
        raise PairConfigError("{} must be > 0".format(path))
    return result


def _optional_number(
    value: Any, path: str, minimum: Optional[float] = None
) -> Optional[float]:
    """Validate an optional finite numeric YAML scalar."""

    if value is None:
        return None
    return _number(value, path, minimum)


def _env_boolean(value: bool) -> str:
    """Render booleans in the spelling expected by the shell wrappers."""

    return "true" if value else "false"


def _env_optional_number(value: Optional[Union[int, float]]) -> str:
    return "" if value is None else _env_number(value)


def _relative_path(value: Any, path: str) -> str:
    text = _string(value, path)
    candidate = PurePosixPath(text)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise PairConfigError("{} must stay within the repository".format(path))
    return str(candidate)


_SIGNED_SLACLIP_FIELDS: Tuple[str, ...] = (
    "enabled",
    "num_bins",
    "cdf_projection",
    "controller_enabled",
    "update_frequency",
    "warmup_steps",
    "tail_mode",
    "m_plus_lower",
    "m_plus_upper",
    "m_minus_lower",
    "m_minus_upper",
    "alpha_plus_lower",
    "alpha_plus_upper",
    "alpha_minus_lower",
    "alpha_minus_upper",
    "tail_probability_plus_lower",
    "tail_probability_plus_upper",
    "tail_probability_minus_lower",
    "tail_probability_minus_upper",
    "conditional_excess_plus_lower",
    "conditional_excess_plus_upper",
    "conditional_excess_minus_lower",
    "conditional_excess_minus_upper",
    "tail_grid_size",
    "candidate_grid",
    "dense_grid_size",
    "selection_policy",
    "epsilon",
    "relative_epsilon",
    "tail_prior_weights",
    "ema_rate",
    "min_c",
    "max_c",
    "max_relative_change",
    "expand_if_censored",
    "expansion_factor",
    "expansion_patience",
    "oracle_debug",
)

_SIGNED_OPTIONAL_BOUND_FIELDS: Tuple[str, ...] = (
    "m_plus_lower",
    "m_plus_upper",
    "m_minus_lower",
    "m_minus_upper",
    "alpha_plus_lower",
    "alpha_plus_upper",
    "alpha_minus_lower",
    "alpha_minus_upper",
    "tail_probability_plus_lower",
    "tail_probability_plus_upper",
    "tail_probability_minus_lower",
    "tail_probability_minus_upper",
    "conditional_excess_plus_lower",
    "conditional_excess_plus_upper",
    "conditional_excess_minus_lower",
    "conditional_excess_minus_upper",
)


def _normalize_signed_slaclip(
    raw: Mapping[str, Any],
    *,
    base_algorithm: str,
    num_directions: int,
    initial_threshold: float,
    canonical_num_bins: Optional[int],
    canonical_c_min: float,
    canonical_c_max: float,
    privacy_rng_mode: str,
    logging_mode: str,
) -> Dict[str, Any]:
    """Normalize the optional signed-SlaClip scientific configuration.

    The YAML block mirrors :class:`SignedSlaClipConfig`.  It is optional so
    schema-v1 configurations written before the signed extension retain their
    original behavior.  When present, unknown keys and ambiguous scalar types
    fail before either experiment arm starts.
    """

    defaults = SignedSlaClipConfig()
    if "signed_slaclip" not in raw:
        return defaults.state_dict()

    block = _mapping(raw["signed_slaclip"], "signed_slaclip")
    _expect_keys(block, "signed_slaclip", required=(), optional=_SIGNED_SLACLIP_FIELDS)

    values: Dict[str, Any] = {
        "enabled": _boolean(
            block.get("enabled", defaults.enabled), "signed_slaclip.enabled"
        ),
        "num_bins": _integer(
            block.get("num_bins", defaults.num_bins),
            "signed_slaclip.num_bins",
            minimum=1,
        ),
        "cdf_projection": _boolean(
            block.get("cdf_projection", defaults.cdf_projection),
            "signed_slaclip.cdf_projection",
        ),
        "controller_enabled": _boolean(
            block.get("controller_enabled", defaults.controller_enabled),
            "signed_slaclip.controller_enabled",
        ),
        "update_frequency": _integer(
            block.get("update_frequency", defaults.update_frequency),
            "signed_slaclip.update_frequency",
            minimum=1,
        ),
        "warmup_steps": _integer(
            block.get("warmup_steps", defaults.warmup_steps),
            "signed_slaclip.warmup_steps",
            minimum=0,
        ),
        "tail_mode": _string(
            block.get("tail_mode", defaults.tail_mode),
            "signed_slaclip.tail_mode",
        ),
        "tail_grid_size": _integer(
            block.get("tail_grid_size", defaults.tail_grid_size),
            "signed_slaclip.tail_grid_size",
            minimum=1,
        ),
        "candidate_grid": _string(
            block.get("candidate_grid", defaults.candidate_grid),
            "signed_slaclip.candidate_grid",
        ),
        "dense_grid_size": _integer(
            block.get("dense_grid_size", defaults.dense_grid_size),
            "signed_slaclip.dense_grid_size",
            minimum=1,
        ),
        "selection_policy": _string(
            block.get("selection_policy", defaults.selection_policy),
            "signed_slaclip.selection_policy",
        ),
        "epsilon": _number(
            block.get("epsilon", defaults.epsilon),
            "signed_slaclip.epsilon",
            minimum=0.0,
        ),
        "relative_epsilon": _boolean(
            block.get("relative_epsilon", defaults.relative_epsilon),
            "signed_slaclip.relative_epsilon",
        ),
        "ema_rate": _positive_number(
            block.get("ema_rate", defaults.ema_rate),
            "signed_slaclip.ema_rate",
        ),
        "min_c": _positive_number(
            block.get("min_c", defaults.min_c), "signed_slaclip.min_c"
        ),
        "max_c": _positive_number(
            block.get("max_c", defaults.max_c), "signed_slaclip.max_c"
        ),
        "max_relative_change": _optional_number(
            block.get("max_relative_change", defaults.max_relative_change),
            "signed_slaclip.max_relative_change",
            minimum=0.0,
        ),
        "expand_if_censored": _boolean(
            block.get("expand_if_censored", defaults.expand_if_censored),
            "signed_slaclip.expand_if_censored",
        ),
        "expansion_factor": _positive_number(
            block.get("expansion_factor", defaults.expansion_factor),
            "signed_slaclip.expansion_factor",
        ),
        "expansion_patience": _integer(
            block.get("expansion_patience", defaults.expansion_patience),
            "signed_slaclip.expansion_patience",
            minimum=1,
        ),
        "oracle_debug": _boolean(
            block.get("oracle_debug", defaults.oracle_debug),
            "signed_slaclip.oracle_debug",
        ),
    }
    for field_name in _SIGNED_OPTIONAL_BOUND_FIELDS:
        parsed = _optional_number(
            block.get(field_name, getattr(defaults, field_name)),
            "signed_slaclip.{}".format(field_name),
            minimum=0.0,
        )
        if field_name.startswith("tail_probability_") and parsed is not None:
            if parsed > 1.0:
                raise PairConfigError(
                    "signed_slaclip.{} must be <= 1".format(field_name)
                )
        values[field_name] = parsed

    raw_weights = block.get("tail_prior_weights", defaults.tail_prior_weights)
    if raw_weights is None:
        weights: Optional[Tuple[float, ...]] = None
    else:
        if not isinstance(raw_weights, (list, tuple)):
            raise PairConfigError(
                "signed_slaclip.tail_prior_weights must be a YAML sequence or null"
            )
        weights = tuple(
            _number(
                item,
                "signed_slaclip.tail_prior_weights[{}]".format(index),
                minimum=0.0,
            )
            for index, item in enumerate(raw_weights)
        )
    values["tail_prior_weights"] = weights

    try:
        config = SignedSlaClipConfig(**values)
    except (TypeError, ValueError) as exc:
        raise PairConfigError("invalid signed_slaclip configuration: {}".format(exc)) from exc

    if config.controller_enabled and not config.enabled:
        raise PairConfigError(
            "signed_slaclip.controller_enabled requires signed_slaclip.enabled"
        )
    if config.enabled:
        if base_algorithm != "dpzero" or num_directions != 1:
            raise PairConfigError(
                "signed_slaclip is supported only for DPZero with exactly one direction"
            )
        if canonical_num_bins is not None and canonical_num_bins != config.num_bins:
            raise PairConfigError(
                "slaclip.num_slack_bins must equal signed_slaclip.num_bins when set"
            )
        if not (
            canonical_c_min
            <= config.min_c
            <= initial_threshold
            <= config.max_c
            <= canonical_c_max
        ):
            raise PairConfigError(
                "signed_slaclip threshold bounds must lie within slaclip bounds "
                "and contain dp.clip_threshold"
            )
    if config.oracle_debug:
        if not config.enabled:
            raise PairConfigError(
                "signed_slaclip.oracle_debug requires signed_slaclip.enabled"
            )
        if logging_mode != "diagnostic_non_private":
            raise PairConfigError(
                "signed_slaclip.oracle_debug requires diagnostic_non_private logging"
            )
        if privacy_rng_mode != "reproducible_non_private":
            raise PairConfigError(
                "signed_slaclip.oracle_debug requires reproducible_non_private RNG"
            )
    if config.tail_prior_weights is not None:
        expected_weights = config.tail_grid_size * config.tail_grid_size
        if len(config.tail_prior_weights) != expected_weights:
            raise PairConfigError(
                "signed_slaclip.tail_prior_weights must contain tail_grid_size^2 values"
            )

    return config.state_dict()


def _normalize_config(raw: Mapping[str, Any]) -> Dict[str, Any]:
    _reject_legacy_fields(raw)
    _expect_keys(
        raw,
        "config",
        required=(
            "schema_version",
            "name",
            "backend",
            "launcher",
            "runtime",
            "experiment",
            "training",
            "zeroth_order",
            "dp",
            "slaclip",
            "seeds",
        ),
        optional=("description", "signed_slaclip"),
    )

    schema_version = _integer(raw["schema_version"], "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise PairConfigError(
            "schema_version must be {} (got {})".format(SCHEMA_VERSION, schema_version)
        )
    name = _string(raw["name"], "name")
    if "slaclipq" in _normalized_identifier(name):
        raise PairConfigError("SlaClip-Q names and aliases are forbidden")
    backend = _string(raw["backend"], "backend")
    if backend != "roberta":
        raise PairConfigError("backend must be exactly 'roberta'")

    launcher = _mapping(raw["launcher"], "launcher")
    _expect_keys(launcher, "launcher", ("workdir", "wrapper", "output_root"))
    normalized_launcher = {
        "workdir": _relative_path(launcher["workdir"], "launcher.workdir"),
        "wrapper": _relative_path(launcher["wrapper"], "launcher.wrapper"),
        "output_root": _relative_path(launcher["output_root"], "launcher.output_root"),
    }

    runtime = _mapping(raw["runtime"], "runtime")
    _expect_keys(
        runtime,
        "runtime",
        (
            "cuda_visible_devices",
            "num_gpu",
            "python_bin",
            "run_test",
            "privacy_rng_mode",
            "logging_mode",
        ),
        ("hf_endpoint", "diagnostic_hist_bins"),
    )
    privacy_rng_mode = _string(runtime["privacy_rng_mode"], "runtime.privacy_rng_mode")
    if privacy_rng_mode not in ALLOWED_PRIVACY_RNG_MODES:
        raise PairConfigError(
            "runtime.privacy_rng_mode must be exactly one of {}".format(
                ALLOWED_PRIVACY_RNG_MODES
            )
        )
    logging_mode = _string(runtime["logging_mode"], "runtime.logging_mode")
    if logging_mode not in {"dp_safe", "diagnostic_non_private"}:
        raise PairConfigError(
            "runtime.logging_mode must be exactly 'dp_safe' or "
            "'diagnostic_non_private'"
        )
    normalized_runtime: Dict[str, Any] = {
        "cuda_visible_devices": _string(
            str(runtime["cuda_visible_devices"]),
            "runtime.cuda_visible_devices",
        ),
        "num_gpu": _integer(runtime["num_gpu"], "runtime.num_gpu", minimum=0),
        "python_bin": _string(runtime["python_bin"], "runtime.python_bin"),
        "run_test": _boolean(runtime["run_test"], "runtime.run_test"),
        "privacy_rng_mode": privacy_rng_mode,
        "logging_mode": logging_mode,
        "diagnostic_hist_bins": _integer(
            runtime.get("diagnostic_hist_bins", 32),
            "runtime.diagnostic_hist_bins",
            minimum=1,
        ),
    }
    if "hf_endpoint" in runtime:
        normalized_runtime["hf_endpoint"] = _string(
            runtime["hf_endpoint"], "runtime.hf_endpoint"
        )

    experiment = _mapping(raw["experiment"], "experiment")
    _expect_keys(
        experiment,
        "experiment",
        ("base_algorithm", "task", "model", "num_k_shot"),
    )
    base_algorithm = _string(experiment["base_algorithm"], "experiment.base_algorithm")
    if base_algorithm not in ALLOWED_BASE_ALGORITHMS:
        raise PairConfigError(
            "experiment.base_algorithm must be exactly one of {}".format(
                ALLOWED_BASE_ALGORITHMS
            )
        )
    normalized_experiment = {
        "base_algorithm": base_algorithm,
        "task": _string(experiment["task"], "experiment.task"),
        "model": _string(experiment["model"], "experiment.model"),
        "num_k_shot": _integer(
            experiment["num_k_shot"], "experiment.num_k_shot", minimum=1
        ),
    }

    training = _mapping(raw["training"], "training")
    _expect_keys(
        training,
        "training",
        (
            "steps",
            "eval_steps",
            "batch_size",
            "learning_rate",
            "zero_order_eps",
            "weight_decay",
        ),
    )
    normalized_training = {
        "steps": _integer(training["steps"], "training.steps", minimum=1),
        "eval_steps": _integer(
            training["eval_steps"], "training.eval_steps", minimum=1
        ),
        "batch_size": _integer(
            training["batch_size"], "training.batch_size", minimum=1
        ),
        "learning_rate": _positive_number(
            training["learning_rate"], "training.learning_rate"
        ),
        "zero_order_eps": _positive_number(
            training["zero_order_eps"], "training.zero_order_eps"
        ),
        "weight_decay": _number(training["weight_decay"], "training.weight_decay", 0.0),
    }

    zeroth_order = _mapping(raw["zeroth_order"], "zeroth_order")
    _expect_keys(zeroth_order, "zeroth_order", ("num_directions",))
    num_directions = _integer(
        zeroth_order["num_directions"], "zeroth_order.num_directions", minimum=1
    )
    if base_algorithm == "dpzero" and num_directions != 1:
        raise PairConfigError("DPZero requires zeroth_order.num_directions == 1")
    if base_algorithm == "dpaggzo" and num_directions <= 1:
        raise PairConfigError("DP-AggZO requires zeroth_order.num_directions > 1")
    normalized_zeroth_order = {"num_directions": num_directions}

    dp = _mapping(raw["dp"], "dp")
    _expect_keys(
        dp,
        "dp",
        (
            "clip_threshold",
            "epsilon",
            "delta",
            "sample_rate",
            "expected_batch_size",
            "adjacency",
        ),
    )
    delta = _positive_number(dp["delta"], "dp.delta")
    sample_rate = _positive_number(dp["sample_rate"], "dp.sample_rate")
    if delta >= 1:
        raise PairConfigError("dp.delta must be < 1")
    if sample_rate > 1:
        raise PairConfigError("dp.sample_rate must be <= 1")
    raw_expected_batch_size = dp["expected_batch_size"]
    expected_batch_size = (
        None
        if raw_expected_batch_size is None
        else _positive_number(raw_expected_batch_size, "dp.expected_batch_size")
    )
    normalized_dp = {
        "clip_threshold": _positive_number(dp["clip_threshold"], "dp.clip_threshold"),
        "epsilon": _positive_number(dp["epsilon"], "dp.epsilon"),
        "delta": delta,
        "sample_rate": sample_rate,
        "expected_batch_size": expected_batch_size,
        "adjacency": _string(dp["adjacency"], "dp.adjacency"),
    }
    if normalized_dp["adjacency"] != "add_remove":
        raise PairConfigError("dp.adjacency must be exactly 'add_remove'")

    slaclip = _mapping(raw["slaclip"], "slaclip")
    _expect_keys(
        slaclip, "slaclip", ("num_slack_bins", "eta", "beta", "c_min", "c_max")
    )
    raw_num_slack_bins = slaclip["num_slack_bins"]
    num_slack_bins = (
        None
        if raw_num_slack_bins is None
        else _integer(raw_num_slack_bins, "slaclip.num_slack_bins", minimum=1)
    )
    beta = _number(slaclip["beta"], "slaclip.beta")
    if not math.isclose(beta, 0.5, rel_tol=0.0, abs_tol=1e-12):
        raise PairConfigError("slaclip.beta must be 0.5 for canonical SlaClip")
    c_min = _positive_number(slaclip["c_min"], "slaclip.c_min")
    c_max = _positive_number(slaclip["c_max"], "slaclip.c_max")
    if c_max < c_min:
        raise PairConfigError("slaclip.c_max must be >= slaclip.c_min")
    if not c_min <= normalized_dp["clip_threshold"] <= c_max:
        raise PairConfigError(
            "the initial dp.clip_threshold must lie within "
            "[slaclip.c_min, slaclip.c_max]"
        )
    normalized_slaclip = {
        "num_slack_bins": num_slack_bins,
        "eta": _positive_number(slaclip["eta"], "slaclip.eta"),
        "beta": beta,
        "c_min": c_min,
        "c_max": c_max,
    }

    normalized_signed_slaclip = _normalize_signed_slaclip(
        raw,
        base_algorithm=base_algorithm,
        num_directions=num_directions,
        initial_threshold=normalized_dp["clip_threshold"],
        canonical_num_bins=num_slack_bins,
        canonical_c_min=c_min,
        canonical_c_max=c_max,
        privacy_rng_mode=privacy_rng_mode,
        logging_mode=logging_mode,
    )

    seeds = _mapping(raw["seeds"], "seeds")
    _expect_keys(
        seeds,
        "seeds",
        ("model_and_data", "random_direction", "sampler", "dp_noise"),
    )
    raw_dp_noise_seed = seeds["dp_noise"]
    if raw_dp_noise_seed is None:
        dp_noise_seed = None
    else:
        dp_noise_seed = _integer(raw_dp_noise_seed, "seeds.dp_noise", minimum=0)
    if privacy_rng_mode == "system" and dp_noise_seed is not None:
        raise PairConfigError(
            "seeds.dp_noise must be null when runtime.privacy_rng_mode is system"
        )
    if privacy_rng_mode == "reproducible_non_private" and dp_noise_seed is None:
        raise PairConfigError(
            "reproducible_non_private mode requires an explicit seeds.dp_noise"
        )
    raw_sampler_seed = seeds["sampler"]
    sampler_seed = (
        None
        if raw_sampler_seed is None
        else _integer(raw_sampler_seed, "seeds.sampler", minimum=0)
    )
    if privacy_rng_mode == "system" and sampler_seed is not None:
        raise PairConfigError(
            "seeds.sampler must be null when runtime.privacy_rng_mode is system"
        )
    if privacy_rng_mode == "reproducible_non_private" and sampler_seed is None:
        raise PairConfigError(
            "reproducible_non_private mode requires an explicit seeds.sampler"
        )

    normalized_seeds = {
        "model_and_data": _integer(
            seeds["model_and_data"], "seeds.model_and_data", minimum=0
        ),
        "random_direction": _integer(
            seeds["random_direction"],
            "seeds.random_direction",
            minimum=0,
        ),
        "sampler": sampler_seed,
        "dp_noise": dp_noise_seed,
    }

    return {
        "schema_version": schema_version,
        "name": name,
        "description": str(raw.get("description", "")).strip(),
        "backend": backend,
        "launcher": normalized_launcher,
        "runtime": normalized_runtime,
        "experiment": normalized_experiment,
        "training": normalized_training,
        "zeroth_order": normalized_zeroth_order,
        "dp": normalized_dp,
        "slaclip": normalized_slaclip,
        "signed_slaclip": normalized_signed_slaclip,
        "seeds": normalized_seeds,
    }


def load_pair_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load and strictly validate one base YAML configuration."""

    config_path = Path(path)
    try:
        raw = yaml.load(
            config_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader
        )
    except (OSError, yaml.YAMLError) as exc:
        raise PairConfigError("could not load {}: {}".format(config_path, exc)) from exc
    if not isinstance(raw, Mapping):
        raise PairConfigError("{} must contain a YAML mapping".format(config_path))
    return _normalize_config(raw)


def _shared_payload(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Select fields that define scientific identity, excluding output placement."""

    return {
        "schema_version": config["schema_version"],
        "backend": config["backend"],
        "launcher": {
            "workdir": config["launcher"]["workdir"],
            "wrapper": config["launcher"]["wrapper"],
        },
        "runtime": copy.deepcopy(config["runtime"]),
        "experiment": copy.deepcopy(config["experiment"]),
        "training": copy.deepcopy(config["training"]),
        "zeroth_order": copy.deepcopy(config["zeroth_order"]),
        "dp": copy.deepcopy(config["dp"]),
        "slaclip": copy.deepcopy(config["slaclip"]),
        "signed_slaclip": copy.deepcopy(config["signed_slaclip"]),
        "seeds": copy.deepcopy(config["seeds"]),
    }


def _config_hash_payload(shared_config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the version-compatible scientific identity used for pair hashes.

    Before signed SlaClip existed, otherwise identical schema-v1 files did not
    contain a ``signed_slaclip`` member.  Omit only the exact disabled defaults
    from the hash input so resolving an old configuration retains its historic
    identity. Any effective or non-default signed setting is hashed in full.
    The resolved manifest still records the complete normalized block.
    """

    payload = copy.deepcopy(dict(shared_config))
    if payload.get("signed_slaclip") == SignedSlaClipConfig().state_dict():
        payload.pop("signed_slaclip", None)
    return payload


def canonical_json(value: Mapping[str, Any]) -> str:
    """Serialize a validated mapping deterministically for hashing and auditing."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_hash(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _code_provenance(repo_root: Path) -> Dict[str, Any]:
    """Fingerprint runtime source independently of the scientific config hash."""

    source_suffixes = {".py", ".sh", ".toml", ".yml", ".yaml"}
    source_roots = ("dp_aggzo", "scripts", "roberta", "opt")
    paths: List[Path] = []
    for source_root in source_roots:
        directory = repo_root / source_root
        if not directory.is_dir():
            continue
        paths.extend(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix in source_suffixes
            and "__pycache__" not in path.parts
        )
    for filename in ("pyproject.toml", "environments.yml"):
        path = repo_root / filename
        if path.is_file():
            paths.append(path)

    digest = hashlib.sha256()
    unique_paths = sorted(
        set(paths), key=lambda path: path.relative_to(repo_root).as_posix()
    )
    for path in unique_paths:
        relative = path.relative_to(repo_root).as_posix().encode("utf-8")
        contents = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(contents).to_bytes(8, "big"))
        digest.update(contents)

    git_commit: Optional[str] = None
    working_tree_dirty: Optional[bool] = None
    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        git_commit = commit_result.stdout.strip()
        working_tree_dirty = bool(status_result.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        # The content hash remains sufficient to identify the executed source
        # even when the repository was copied without its .git directory.
        pass

    return {
        "git_commit": git_commit,
        "working_tree_dirty": working_tree_dirty,
        "runtime_source_sha256": digest.hexdigest(),
        "runtime_source_file_count": len(unique_paths),
    }


def _slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not result:
        raise PairConfigError("name must contain at least one ASCII letter or number")
    return result


def _env_number(value: Union[int, float]) -> str:
    if isinstance(value, int):
        return str(value)
    return format(value, ".15g")


def render_shared_env(config: Mapping[str, Any]) -> Dict[str, str]:
    """Translate the single shared config into the legacy wrapper's environment."""

    experiment = config["experiment"]
    training = config["training"]
    zeroth_order = config["zeroth_order"]
    dp = config["dp"]
    slaclip = config["slaclip"]
    signed = config["signed_slaclip"]
    seeds = config["seeds"]
    runtime = config["runtime"]
    env = {
        "TASK": experiment["task"],
        "MODEL": experiment["model"],
        "K": _env_number(experiment["num_k_shot"]),
        "NUM_SHOTS": _env_number(experiment["num_k_shot"]),
        "SEED": _env_number(seeds["model_and_data"]),
        "BS": _env_number(training["batch_size"]),
        "LR": _env_number(training["learning_rate"]),
        "EPS": _env_number(training["zero_order_eps"]),
        "WD": _env_number(training["weight_decay"]),
        "STEP": _env_number(training["steps"]),
        "EVAL_STEP": _env_number(training["eval_steps"]),
        "DPZERO_THRESHOLD": _env_number(dp["clip_threshold"]),
        "DPZERO_PRIVACY_EPS": _env_number(dp["epsilon"]),
        "DPZERO_PRIVACY_DELTA": _env_number(dp["delta"]),
        "DP_SAMPLE_RATE": _env_number(dp["sample_rate"]),
        "EXPECTED_BATCH_SIZE": (
            ""
            if dp["expected_batch_size"] is None
            else _env_number(dp["expected_batch_size"])
        ),
        "ADJACENCY": dp["adjacency"],
        "NUM_DIRECTION": _env_number(zeroth_order["num_directions"]),
        "RANDOM_DIRECTION_SEED": _env_number(seeds["random_direction"]),
        "SAMPLER_SEED": (
            "" if seeds["sampler"] is None else _env_number(seeds["sampler"])
        ),
        "DP_NOISE_SEED": (
            "" if seeds["dp_noise"] is None else _env_number(seeds["dp_noise"])
        ),
        "PRIVACY_RNG_MODE": runtime["privacy_rng_mode"],
        "LOGGING_MODE": runtime["logging_mode"],
        "DIAGNOSTIC_HIST_BINS": _env_number(runtime["diagnostic_hist_bins"]),
        "NUM_SLACK_BINS": (
            ""
            if slaclip["num_slack_bins"] is None
            else _env_number(slaclip["num_slack_bins"])
        ),
        "SLACLIP_ETA": _env_number(slaclip["eta"]),
        "SLACLIP_BETA": _env_number(slaclip["beta"]),
        "SLACLIP_C_MIN": _env_number(slaclip["c_min"]),
        "SLACLIP_C_MAX": _env_number(slaclip["c_max"]),
        # SIGNED_SLACLIP_ENABLED is deliberately arm-specific: the baseline
        # carries the same scientific configuration but must not release the
        # signed auxiliary coordinates.
        "SIGNED_SLACLIP_NUM_BINS": _env_number(signed["num_bins"]),
        "SIGNED_SLACLIP_CDF_PROJECTION": _env_boolean(
            signed["cdf_projection"]
        ),
        "SIGNED_SLACLIP_CONTROLLER_ENABLED": _env_boolean(
            signed["controller_enabled"]
        ),
        "SIGNED_SLACLIP_UPDATE_FREQUENCY": _env_number(
            signed["update_frequency"]
        ),
        "SIGNED_SLACLIP_WARMUP_STEPS": _env_number(signed["warmup_steps"]),
        "SIGNED_SLACLIP_TAIL_MODE": signed["tail_mode"],
        "SIGNED_SLACLIP_M_PLUS_LOWER": _env_optional_number(
            signed["m_plus_lower"]
        ),
        "SIGNED_SLACLIP_M_PLUS_UPPER": _env_optional_number(
            signed["m_plus_upper"]
        ),
        "SIGNED_SLACLIP_M_MINUS_LOWER": _env_optional_number(
            signed["m_minus_lower"]
        ),
        "SIGNED_SLACLIP_M_MINUS_UPPER": _env_optional_number(
            signed["m_minus_upper"]
        ),
        "SIGNED_SLACLIP_ALPHA_PLUS_LOWER": _env_optional_number(
            signed["alpha_plus_lower"]
        ),
        "SIGNED_SLACLIP_ALPHA_PLUS_UPPER": _env_optional_number(
            signed["alpha_plus_upper"]
        ),
        "SIGNED_SLACLIP_ALPHA_MINUS_LOWER": _env_optional_number(
            signed["alpha_minus_lower"]
        ),
        "SIGNED_SLACLIP_ALPHA_MINUS_UPPER": _env_optional_number(
            signed["alpha_minus_upper"]
        ),
        "SIGNED_SLACLIP_TAIL_PROBABILITY_PLUS_LOWER": _env_optional_number(
            signed["tail_probability_plus_lower"]
        ),
        "SIGNED_SLACLIP_TAIL_PROBABILITY_PLUS_UPPER": _env_optional_number(
            signed["tail_probability_plus_upper"]
        ),
        "SIGNED_SLACLIP_TAIL_PROBABILITY_MINUS_LOWER": _env_optional_number(
            signed["tail_probability_minus_lower"]
        ),
        "SIGNED_SLACLIP_TAIL_PROBABILITY_MINUS_UPPER": _env_optional_number(
            signed["tail_probability_minus_upper"]
        ),
        "SIGNED_SLACLIP_CONDITIONAL_EXCESS_PLUS_LOWER": _env_optional_number(
            signed["conditional_excess_plus_lower"]
        ),
        "SIGNED_SLACLIP_CONDITIONAL_EXCESS_PLUS_UPPER": _env_optional_number(
            signed["conditional_excess_plus_upper"]
        ),
        "SIGNED_SLACLIP_CONDITIONAL_EXCESS_MINUS_LOWER": _env_optional_number(
            signed["conditional_excess_minus_lower"]
        ),
        "SIGNED_SLACLIP_CONDITIONAL_EXCESS_MINUS_UPPER": _env_optional_number(
            signed["conditional_excess_minus_upper"]
        ),
        "SIGNED_SLACLIP_TAIL_GRID_SIZE": _env_number(signed["tail_grid_size"]),
        "SIGNED_SLACLIP_CANDIDATE_GRID": signed["candidate_grid"],
        "SIGNED_SLACLIP_DENSE_GRID_SIZE": _env_number(
            signed["dense_grid_size"]
        ),
        "SIGNED_SLACLIP_SELECTION_POLICY": signed["selection_policy"],
        "SIGNED_SLACLIP_EPSILON": _env_number(signed["epsilon"]),
        "SIGNED_SLACLIP_RELATIVE_EPSILON": _env_boolean(
            signed["relative_epsilon"]
        ),
        "SIGNED_SLACLIP_TAIL_PRIOR_WEIGHTS": (
            ""
            if signed["tail_prior_weights"] is None
            else ",".join(
                _env_number(value) for value in signed["tail_prior_weights"]
            )
        ),
        "SIGNED_SLACLIP_EMA_RATE": _env_number(signed["ema_rate"]),
        "SIGNED_SLACLIP_MIN_C": _env_number(signed["min_c"]),
        "SIGNED_SLACLIP_MAX_C": _env_number(signed["max_c"]),
        "SIGNED_SLACLIP_MAX_RELATIVE_CHANGE": _env_optional_number(
            signed["max_relative_change"]
        ),
        "SIGNED_SLACLIP_EXPAND_IF_CENSORED": _env_boolean(
            signed["expand_if_censored"]
        ),
        "SIGNED_SLACLIP_EXPANSION_FACTOR": _env_number(
            signed["expansion_factor"]
        ),
        "SIGNED_SLACLIP_EXPANSION_PATIENCE": _env_number(
            signed["expansion_patience"]
        ),
        "SIGNED_SLACLIP_ORACLE_DEBUG": _env_boolean(signed["oracle_debug"]),
        "NUM_GPU": _env_number(runtime["num_gpu"]),
        "PYTHON_BIN": runtime["python_bin"],
        "RUN_TEST": "1" if runtime["run_test"] else "0",
        "TYPE": "prompt",
        "TRAINER": "standard",
        "OPT": "sgd",
        "LOAD_KERNELS": "",
        "PYTHONHASHSEED": _env_number(seeds["model_and_data"]),
    }
    if runtime["cuda_visible_devices"] != "inherit":
        env["CUDA_VISIBLE_DEVICES"] = runtime["cuda_visible_devices"]
    if "hf_endpoint" in runtime:
        env["HF_ENDPOINT"] = runtime["hf_endpoint"]
    return env


@dataclass(frozen=True)
class ResolvedArm:
    method: str
    run_id: str
    pair_id: str
    config_hash: str
    shared_config: Mapping[str, Any]
    shared_env: Mapping[str, str]
    env: Mapping[str, str]
    cwd: Path
    wrapper: Path
    output_dir: Path
    result_log: Path
    command: Tuple[str, ...]

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "run_id": self.run_id,
            "pair_id": self.pair_id,
            "config_hash": self.config_hash,
            "cwd": str(self.cwd),
            "wrapper": str(self.wrapper),
            "output_dir": str(self.output_dir),
            "result_log": str(self.result_log),
            "command": list(self.command),
            "env": dict(sorted(self.env.items())),
        }


@dataclass(frozen=True)
class ResolvedPair:
    source_config: Path
    name: str
    pair_id: str
    config_hash: str
    code_provenance: Mapping[str, Any]
    per_arm_privacy_claim: bool
    pair_root: Path
    shared_config: Mapping[str, Any]
    shared_env: Mapping[str, str]
    arms: Tuple[ResolvedArm, ResolvedArm]

    @property
    def manifest_path(self) -> Path:
        return self.pair_root / "resolved_manifest.json"

    def selected_arms(self, only: Optional[str] = None) -> Tuple[ResolvedArm, ...]:
        if only is None:
            return self.arms
        validate_method(only)
        selected = tuple(arm for arm in self.arms if arm.method == only)
        if len(selected) != 1:
            raise PairConfigError(
                "pair does not contain requested method {!r}".format(only)
            )
        return selected

    def to_manifest(self) -> Dict[str, Any]:
        contains_non_private_data = (
            self.shared_config["runtime"]["logging_mode"] == "diagnostic_non_private"
        )
        return {
            "manifest_version": 2,
            "source_config": str(self.source_config),
            "name": self.name,
            "pair_id": self.pair_id,
            "config_hash": self.config_hash,
            "code_provenance": dict(self.code_provenance),
            "privacy": {
                "accounting_scope": ("per_arm_training_update_and_slack_releases"),
                "model_update_accounting_enabled": True,
                "contains_non_private_data": contains_non_private_data,
                "training_event_artifact_claim_eligible": (self.per_arm_privacy_claim),
                "whole_output_artifact_dp_status": "not_established",
                "evaluation_data_assumption": "public_required_not_verified",
                "joint_release_requires_composition": True,
            },
            "pair_root": str(self.pair_root),
            "methods": list(ALLOWED_METHODS),
            "shared_config": copy.deepcopy(dict(self.shared_config)),
            "shared_env": dict(sorted(self.shared_env.items())),
            "arms": [arm.to_manifest() for arm in self.arms],
        }


def assert_pair_invariants(arms: Sequence[ResolvedArm]) -> None:
    """Fail fast if two resolved arms differ in any shared setting."""

    if len(arms) != len(ALLOWED_METHODS):
        raise PairConfigError(
            "a complete pair must contain exactly {} arms".format(len(ALLOWED_METHODS))
        )
    if tuple(arm.method for arm in arms) != ALLOWED_METHODS:
        raise PairConfigError(
            "pair methods must be exactly {} in order".format(ALLOWED_METHODS)
        )
    for arm in arms:
        validate_method(arm.method)

    reference = arms[0]
    expected_hash = canonical_hash(_config_hash_payload(reference.shared_config))
    if reference.config_hash != expected_hash:
        raise PairConfigError(
            "config_hash does not match the canonical shared configuration"
        )
    expected_shared_env = render_shared_env(reference.shared_config)
    if dict(reference.shared_env) != expected_shared_env:
        raise PairConfigError(
            "shared launcher environment does not match shared configuration"
        )

    for arm in arms[1:]:
        if arm.pair_id != reference.pair_id:
            raise PairConfigError("paired arms have different pair_id values")
        if arm.config_hash != reference.config_hash:
            raise PairConfigError("paired arms have different config hashes")
        if canonical_json(arm.shared_config) != canonical_json(reference.shared_config):
            raise PairConfigError(
                "paired arms differ in shared training/DP/seed configuration"
            )
        if dict(arm.shared_env) != dict(reference.shared_env):
            raise PairConfigError(
                "paired arms differ in their shared launcher environment"
            )
        if arm.cwd != reference.cwd or arm.wrapper != reference.wrapper:
            raise PairConfigError("paired arms use different launchers")

    if len({str(arm.output_dir) for arm in arms}) != len(arms):
        raise PairConfigError("paired arms must use distinct output directories")
    if len({str(arm.result_log) for arm in arms}) != len(arms):
        raise PairConfigError("paired arms must use distinct result logs")
    for arm in arms:
        if arm.method not in arm.output_dir.parts:
            raise PairConfigError("output directory is not isolated by method")
        for key, shared_value in arm.shared_env.items():
            if arm.env.get(key) != shared_value:
                raise PairConfigError(
                    "arm {!r} overrides shared env {}".format(arm.method, key)
                )
        unexpected = set(arm.env) - set(arm.shared_env) - _ARM_ENV_KEYS
        if unexpected:
            raise PairConfigError(
                "arm {!r} introduces non-method env fields: {}".format(
                    arm.method, ", ".join(sorted(unexpected))
                )
            )
        if arm.env.get("METHOD") != arm.method:
            raise PairConfigError("METHOD env does not match resolved arm")
        expected_signed_treatment = _env_boolean(
            arm.method == "slaclip"
            and bool(arm.shared_config["signed_slaclip"]["enabled"])
        )
        if arm.env.get("SIGNED_SLACLIP_ENABLED") != expected_signed_treatment:
            raise PairConfigError(
                "SIGNED_SLACLIP_ENABLED does not match the resolved treatment arm"
            )
        if arm.env.get("OUTPUT_DIR") != str(arm.output_dir):
            raise PairConfigError("OUTPUT_DIR env does not match the isolated arm path")
        if arm.env.get("TAG") != arm.run_id:
            raise PairConfigError("TAG env does not match resolved arm")
        if arm.env.get("DPAGGZO_PAIR_ID") != arm.pair_id:
            raise PairConfigError("DPAGGZO_PAIR_ID env does not match resolved arm")
        if arm.env.get("DPAGGZO_CONFIG_HASH") != arm.config_hash:
            raise PairConfigError("DPAGGZO_CONFIG_HASH env does not match resolved arm")
        if arm.env.get("DPAGGZO_RUN_ID") != arm.run_id:
            raise PairConfigError("DPAGGZO_RUN_ID env does not match resolved arm")
        if arm.run_id != "{}-{}".format(arm.pair_id, arm.method):
            raise PairConfigError("run_id is not derived from pair_id and method")
        if arm.method not in arm.result_log.parts:
            raise PairConfigError("result log is not isolated by method")
        try:
            relative_wrapper = arm.wrapper.relative_to(arm.cwd)
        except ValueError as exc:
            raise PairConfigError("wrapper is outside its launch cwd") from exc
        expected_command = (
            "bash",
            str(relative_wrapper),
            "--log_file",
            str(arm.result_log),
        )
        if arm.command != expected_command:
            raise PairConfigError(
                "arm command may only select its isolated result log; shared "
                "parameters must come from shared_env"
            )


def build_resolved_pair(
    config: Mapping[str, Any],
    source_config: Union[str, Path],
    repo_root: Union[str, Path],
    output_root: Optional[Union[str, Path]] = None,
) -> ResolvedPair:
    """Resolve a validated base config into exactly two immutable arm plans."""

    # Re-normalize caller-provided dictionaries so this API cannot bypass strict
    # loading merely by avoiding ``load_pair_config``.
    normalized = _normalize_config(config)
    shared_config = _shared_payload(normalized)
    config_hash = canonical_hash(_config_hash_payload(shared_config))
    pair_id = "{}-{}".format(_slug(normalized["name"]), config_hash[:12])

    root = Path(repo_root).resolve()
    launcher = normalized["launcher"]
    cwd = (root / launcher["workdir"]).resolve()
    wrapper = (cwd / launcher["wrapper"]).resolve()
    try:
        cwd.relative_to(root)
        wrapper.relative_to(cwd)
    except ValueError as exc:
        raise PairConfigError("launcher paths escape the repository") from exc
    if not cwd.is_dir():
        raise PairConfigError("launcher workdir does not exist: {}".format(cwd))
    if not wrapper.is_file():
        raise PairConfigError("launcher wrapper does not exist: {}".format(wrapper))

    if output_root is None:
        resolved_output_root = (root / launcher["output_root"]).resolve()
    else:
        requested_output_root = Path(output_root)
        resolved_output_root = (
            requested_output_root.resolve()
            if requested_output_root.is_absolute()
            else (root / requested_output_root).resolve()
        )
    pair_root = resolved_output_root / pair_id
    shared_env = render_shared_env(normalized)

    arms: List[ResolvedArm] = []
    for method in ALLOWED_METHODS:
        run_id = "{}-{}".format(pair_id, method)
        arm_root = pair_root / method
        model_output = arm_root / "model_output"
        result_log = arm_root / "results.jsonl"
        arm_env = dict(shared_env)
        arm_env.update(
            {
                "METHOD": method,
                "TAG": run_id,
                "DPAGGZO_PAIR_ID": pair_id,
                "DPAGGZO_CONFIG_HASH": config_hash,
                "DPAGGZO_RUN_ID": run_id,
                "OUTPUT_DIR": str(model_output),
                "SIGNED_SLACLIP_ENABLED": _env_boolean(
                    method == "slaclip"
                    and bool(normalized["signed_slaclip"]["enabled"])
                ),
            }
        )
        command = (
            "bash",
            str(Path(launcher["wrapper"])),
            "--log_file",
            str(result_log),
        )
        arms.append(
            ResolvedArm(
                method=method,
                run_id=run_id,
                pair_id=pair_id,
                config_hash=config_hash,
                shared_config=copy.deepcopy(shared_config),
                shared_env=dict(shared_env),
                env=arm_env,
                cwd=cwd,
                wrapper=wrapper,
                output_dir=model_output,
                result_log=result_log,
                command=command,
            )
        )

    resolved = ResolvedPair(
        source_config=Path(source_config).resolve(),
        name=normalized["name"],
        pair_id=pair_id,
        config_hash=config_hash,
        code_provenance=_code_provenance(root),
        per_arm_privacy_claim=(
            normalized["runtime"]["privacy_rng_mode"] == "system"
            and normalized["runtime"]["logging_mode"] == "dp_safe"
        ),
        pair_root=pair_root,
        shared_config=shared_config,
        shared_env=shared_env,
        arms=(arms[0], arms[1]),
    )
    assert_pair_invariants(resolved.arms)
    return resolved


def load_and_resolve_pair(
    config_path: Union[str, Path],
    repo_root: Union[str, Path],
    output_root: Optional[Union[str, Path]] = None,
) -> ResolvedPair:
    config = load_pair_config(config_path)
    return build_resolved_pair(config, config_path, repo_root, output_root=output_root)


def write_resolved_manifest(pair: ResolvedPair) -> Path:
    """Persist the plan once; an existing manifest is never overwritten."""

    assert_pair_invariants(pair.arms)
    expected_privacy_claim = (
        pair.shared_config["runtime"]["privacy_rng_mode"] == "system"
        and pair.shared_config["runtime"]["logging_mode"] == "dp_safe"
    )
    if pair.per_arm_privacy_claim != expected_privacy_claim:
        raise PairConfigError(
            "per_arm_privacy_claim does not match the resolved RNG/logging modes"
        )
    pair.pair_root.mkdir(parents=True, exist_ok=True)
    payload = pair.to_manifest()
    if pair.manifest_path.exists():
        try:
            existing = json.loads(pair.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PairConfigError(
                "existing resolved manifest is unreadable; refusing to overwrite {}".format(
                    pair.manifest_path
                )
            ) from exc
        if existing != payload:
            raise PairConfigError(
                "existing resolved manifest differs; refusing to overwrite {}".format(
                    pair.manifest_path
                )
            )
        return pair.manifest_path

    try:
        fd = os.open(
            str(pair.manifest_path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        # A concurrent resolver won the creation race. Re-enter the immutable
        # comparison path rather than replacing its provenance.
        return write_resolved_manifest(pair)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException as exc:
        raise PairConfigError(
            "failed while creating immutable manifest {}; the partial file was "
            "left in place for audit".format(pair.manifest_path)
        ) from exc
    return pair.manifest_path


def run_arm(arm: ResolvedArm) -> subprocess.CompletedProcess:
    """Run one resolved arm through the existing shell wrapper."""

    validate_method(arm.method)
    if arm.result_log.exists():
        raise PairConfigError(
            "refusing to mix or overwrite an existing arm; choose a new "
            "--output-root (found {})".format(arm.result_log)
        )
    arm.output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Reserving the actual model directory is atomic across concurrent
        # runners and is compatible with the backend's overwrite flag because
        # the winner sees an empty directory.
        arm.output_dir.mkdir()
    except FileExistsError as exc:
        raise PairConfigError(
            "refusing to mix or overwrite, or concurrently launch, an existing "
            "arm; choose a new --output-root (found {})".format(arm.output_dir)
        ) from exc
    environment = os.environ.copy()
    environment.update(arm.env)
    return subprocess.run(
        list(arm.command),
        cwd=str(arm.cwd),
        env=environment,
        check=True,
    )


def run_resolved_pair(
    pair: ResolvedPair, only: Optional[str] = None, dry_run: bool = False
) -> Tuple[ResolvedArm, ...]:
    """Validate the full pair, then optionally execute all or one selected arm."""

    assert_pair_invariants(pair.arms)
    selected = pair.selected_arms(only)
    if not dry_run:
        for arm in selected:
            run_arm(arm)
    return selected
