"""Pure DP-AggZO releases with optional SlaClip threshold adaptation.

The mechanism operates on per-example zeroth-order coefficients with shape
``[num_directions, batch]``.  Columns are therefore the per-example vectors
whose L2 contribution is bounded before aggregation.

SlaClip follows Equations (6)--(13) of *SlaClip: Gradient Norm Slacks can be
Indicator for Adaptive Clipping in DP-SGD*.  The model-update coordinates and
the slack coordinates use independent random generators.  This is equivalent
to drawing one isotropic Gaussian vector over the joint release, while keeping
the update stream identical to the baseline stream for paired experiments.
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from .signed_slaclip import (
    ControllerStep,
    SignedCDFReconstruction,
    SignedMSEController,
    SignedSlaClipConfig,
    build_signed_slack_vectors,
    extended_vector_norms,
    reconstruct_signed_cdf,
)
from .vector_signed_slaclip import (
    VectorSignedSlaClipResult,
    build_three_block_query,
    reconstruct_and_select_threshold,
    split_scaled_auxiliary_blocks,
)

ALLOWED_METHODS: Tuple[str, str] = ("baseline", "slaclip")
"""The complete set of externally supported mechanism names."""

Z_0995 = 2.5758293035489004

# Paper Table 3: practical nearby choices below the Eq. (14) upper bound for
# noise multiplier sigma=1.  Kept public so experiment manifests can record
# whether a table default or the general formula was used.
AUTO_NUM_BINS_SIGMA_ONE: Mapping[int, int] = MappingProxyType(
    {128: 8, 256: 10, 512: 20, 1024: 30, 2048: 50}
)


def validate_method(method: str) -> str:
    """Validate an external method name without aliases or normalization.

    In particular, legacy ``SlaClip-Q`` spellings are deliberately rejected.
    Keeping validation exact prevents a removed comparison arm from silently
    reappearing through case folding, punctuation changes, or old configs.
    """

    if method not in ALLOWED_METHODS:
        allowed = ", ".join(ALLOWED_METHODS)
        raise ValueError(f"method must be exactly one of: {allowed}; got {method!r}")
    return method


def _finite_real(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def auto_num_bins(expected_batch_size: float, noise_multiplier: float) -> int:
    """Choose the SlaClip slack dimension using the paper's Eq. (14).

    The 99% marginal SNR upper bound is

    ``K_max = (B / (2 * z_0.995 * sigma)) ** (2 / 3)``.

    For the five ``sigma=1`` batch sizes reported by the paper, its practical
    Table 3 values are returned verbatim.  Elsewhere, the official formula is
    rounded down to the largest positive integer below the upper bound.
    """

    batch_size = _finite_real("expected_batch_size", expected_batch_size)
    sigma = _finite_real("noise_multiplier", noise_multiplier)
    if batch_size <= 0:
        raise ValueError("expected_batch_size must be positive")
    if sigma <= 0:
        raise ValueError("noise_multiplier must be positive for automatic bins")

    rounded_batch = int(batch_size)
    if (
        math.isclose(batch_size, rounded_batch, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(sigma, 1.0, rel_tol=0.0, abs_tol=1e-12)
        and rounded_batch in AUTO_NUM_BINS_SIGMA_ONE
    ):
        return AUTO_NUM_BINS_SIGMA_ONE[rounded_batch]

    upper_bound = (batch_size / (2.0 * Z_0995 * sigma)) ** (2.0 / 3.0)
    if upper_bound < 1.0:
        raise ValueError(
            "the Eq. (14) upper bound is below one; no positive automatic "
            "num_bins value satisfies it"
        )
    return int(math.floor(upper_bound))


def build_slack_vectors(
    norms: torch.Tensor,
    threshold: float,
    num_bins: int,
) -> torch.Tensor:
    """Encode gradient-norm slack as a ``[num_bins, batch]`` tensor.

    For ``lambda_t = C_t / sqrt(K)`` and
    ``L_ti = sqrt(K) * max(C_t - ||g_ti||, 0)``, each sample receives ``a``
    full coordinates of value ``lambda_t`` followed by one residual coordinate.
    This is the construction in SlaClip Equations (6)--(8).
    """

    if not isinstance(norms, torch.Tensor):
        raise TypeError("norms must be a torch.Tensor")
    if norms.ndim != 1:
        raise ValueError("norms must have shape [batch]")
    if not norms.is_floating_point():
        raise TypeError("norms must use a floating dtype")
    if not bool(torch.isfinite(norms).all().item()):
        raise ValueError("norms must contain only finite values")
    if bool((norms < 0).any().item()):
        raise ValueError("norms must be non-negative")

    clip = _finite_real("threshold", threshold)
    if clip <= 0:
        raise ValueError("threshold must be positive")
    bins = _positive_int("num_bins", num_bins)

    work_dtype = torch.float64 if norms.dtype == torch.float64 else torch.float32
    work_norms = norms.to(dtype=work_dtype)
    lambda_t = clip / math.sqrt(bins)
    slack_amount = torch.clamp(clip - work_norms, min=0.0)
    encoded_length = slack_amount * math.sqrt(bins)

    full_bins = torch.floor(encoded_length / lambda_t).to(torch.int64)
    full_bins = torch.clamp(full_bins, min=0, max=bins)
    residual = encoded_length - full_bins.to(work_dtype) * lambda_t
    residual = torch.where(full_bins >= bins, torch.zeros_like(residual), residual)
    # Remove tiny negative residuals caused by floating-point boundary error.
    residual = torch.clamp(residual, min=0.0, max=lambda_t)

    coordinates = torch.arange(bins, device=norms.device).view(bins, 1)
    slack = (coordinates < full_bins.view(1, -1)).to(work_dtype) * lambda_t
    has_residual = full_bins < bins
    if bool(has_residual.any().item()):
        columns = torch.nonzero(has_residual, as_tuple=False).flatten()
        rows = full_bins[columns]
        slack[rows, columns] = residual[columns]
    return slack


@dataclass(frozen=True)
class MechanismRelease:
    """One private mechanism release and privacy-safe diagnostics.

    ``slack_indicator`` is itself part of SlaClip's joint DP release.  The
    ``diagnostics`` mapping contains only public configuration or
    post-processing of released values. Exact private statistics are owned by
    the separately gated runtime diagnostic helper, so this mechanism API
    cannot accidentally mix them into a privacy-safe release.
    """

    update: torch.Tensor
    threshold_used: float
    threshold_next: float
    noise_std: float
    slack_indicator: Optional[torch.Tensor]
    signed_positive_indicator: Optional[torch.Tensor]
    signed_negative_indicator: Optional[torch.Tensor]
    signed_cdf: Optional[SignedCDFReconstruction]
    signed_controller_step: Optional[ControllerStep]
    vector_signed_slaclip_result: Optional[VectorSignedSlaClipResult]
    diagnostics: Mapping[str, Any]


class DPAggZOMechanism:
    """Stateful baseline/SlaClip Gaussian release for DP-AggZO coefficients."""

    _STATE_VERSION = 5
    _VECTOR_SIGNED_CONTROLLER_POLICY = "legacy_local_exponential_envelope_v1"
    _SLACK_SEED_OFFSET = 0x1E3779B97F4A7C15
    _MAX_SEED = 2**63 - 1

    def __init__(
        self,
        method: str,
        clip_threshold: float,
        noise_multiplier: float,
        expected_batch_size: float,
        *,
        num_bins: Optional[int] = None,
        eta: float = 0.2,
        beta: float = 0.5,
        c_min: float = 1e-6,
        c_max: float = 1e12,
        seed: Optional[int] = None,
        update_generator: Optional[torch.Generator] = None,
        slack_generator: Optional[torch.Generator] = None,
        signed_slaclip: Optional[SignedSlaClipConfig] = None,
        sample_rate: float = 1.0,
        vector_signed_slaclip_enabled: bool = False,
    ) -> None:
        self.method = validate_method(method)
        self.noise_multiplier = _finite_real("noise_multiplier", noise_multiplier)
        self.expected_batch_size = _finite_real(
            "expected_batch_size", expected_batch_size
        )
        self.eta = _finite_real("eta", eta)
        self.beta = _finite_real("beta", beta)
        self.c_min = _finite_real("c_min", c_min)
        self.c_max = _finite_real("c_max", c_max)
        self.sample_rate = _finite_real("sample_rate", sample_rate)
        if not isinstance(vector_signed_slaclip_enabled, bool):
            raise TypeError("vector_signed_slaclip_enabled must be boolean")
        self.vector_signed_slaclip_enabled = vector_signed_slaclip_enabled
        initial_clip = _finite_real("clip_threshold", clip_threshold)

        if self.noise_multiplier < 0:
            raise ValueError("noise_multiplier must be non-negative")
        if self.expected_batch_size <= 0:
            raise ValueError("expected_batch_size must be positive")
        if not 0 < self.sample_rate <= 1:
            raise ValueError("sample_rate must lie in (0, 1]")
        if self.eta <= 0:
            raise ValueError("eta must be positive")
        if not math.isclose(self.beta, 0.5, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("beta must be 0.5 for the canonical SlaClip controller")
        if self.c_min <= 0:
            raise ValueError("c_min must be positive")
        if self.c_max < self.c_min:
            raise ValueError("c_max must be greater than or equal to c_min")
        if not self.c_min <= initial_clip <= self.c_max:
            raise ValueError("clip_threshold must lie within [c_min, c_max]")

        if signed_slaclip is None:
            signed_slaclip = SignedSlaClipConfig(enabled=False)
        if not isinstance(signed_slaclip, SignedSlaClipConfig):
            raise TypeError("signed_slaclip must be SignedSlaClipConfig")
        self.signed_slaclip = signed_slaclip
        if self.signed_slaclip.enabled and self.method != "slaclip":
            raise ValueError("signed SlaClip is a variant of method='slaclip'")
        if self.signed_slaclip.controller_enabled and not self.signed_slaclip.enabled:
            raise ValueError("the signed controller requires signed SlaClip")
        if self.vector_signed_slaclip_enabled:
            if self.method != "slaclip":
                raise ValueError("vector signed SlaClip requires method='slaclip'")
            if self.signed_slaclip.enabled:
                raise ValueError(
                    "vector signed SlaClip and legacy signed SlaClip are mutually exclusive"
                )

        if num_bins is not None:
            num_bins = _positive_int("num_bins", num_bins)
        if self.signed_slaclip.enabled:
            if num_bins is not None and num_bins != self.signed_slaclip.num_bins:
                raise ValueError(
                    "num_bins and signed_slaclip.num_bins must agree when both are set"
                )
            self.num_bins = self.signed_slaclip.num_bins
            if not (
                self.c_min
                <= self.signed_slaclip.min_c
                <= initial_clip
                <= self.signed_slaclip.max_c
                <= self.c_max
            ):
                raise ValueError(
                    "signed controller bounds must lie within mechanism bounds and "
                    "contain the initial threshold"
                )
        elif self.method == "slaclip":
            if num_bins is None:
                num_bins = auto_num_bins(
                    self.expected_batch_size, self.noise_multiplier
                )
            self.num_bins: Optional[int] = num_bins
        else:
            # Accept a common paired-experiment config, but baseline never
            # allocates or releases slack coordinates.
            self.num_bins = None

        if seed is not None and (
            update_generator is not None or slack_generator is not None
        ):
            raise ValueError("seed cannot be combined with explicit generators")
        if update_generator is not None and not isinstance(
            update_generator, torch.Generator
        ):
            raise TypeError("update_generator must be a torch.Generator")
        if slack_generator is not None and not isinstance(
            slack_generator, torch.Generator
        ):
            raise TypeError("slack_generator must be a torch.Generator")
        if update_generator is not None and update_generator is slack_generator:
            raise ValueError("update and slack generators must be independent")
        if (
            update_generator is not None
            and slack_generator is not None
            and torch.equal(
                update_generator.get_state().detach().cpu(),
                slack_generator.get_state().detach().cpu(),
            )
        ):
            raise ValueError(
                "update and slack generators must not start from identical states"
            )

        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer")
            if seed < 0:
                raise ValueError("seed must be non-negative")
            update_seed = seed % self._MAX_SEED
            slack_seed = (update_seed + self._SLACK_SEED_OFFSET) % self._MAX_SEED
            self._update_generator = self._make_generator(update_seed)
            self._slack_generator = self._make_generator(slack_seed)
        else:
            if update_generator is None:
                update_generator = self._make_generator(secrets.randbits(63))
            self._update_generator = self._clone_generator(update_generator)
            if slack_generator is None:
                slack_seed = (
                    int(self._update_generator.initial_seed()) + self._SLACK_SEED_OFFSET
                ) % self._MAX_SEED
                slack_generator = self._make_generator(slack_seed)
            self._slack_generator = self._clone_generator(slack_generator)

        self._clip_threshold = initial_clip
        self._non_private_oracle_override_count = 0
        self._last_non_private_oracle_threshold: Optional[float] = None
        self._signed_controller = (
            SignedMSEController(self.signed_slaclip)
            if self.signed_slaclip.enabled
            else None
        )

    @staticmethod
    def _make_generator(seed: int) -> torch.Generator:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        return generator

    @staticmethod
    def _clone_generator(generator: torch.Generator) -> torch.Generator:
        """Take ownership of an RNG stream without retaining a caller alias."""

        cloned = torch.Generator(device=generator.device)
        cloned.set_state(generator.get_state().detach().cpu().clone())
        return cloned

    @property
    def clip_threshold(self) -> float:
        """The threshold that will be used by the next release."""

        return self._clip_threshold

    def set_non_private_oracle_clip_threshold(self, threshold: float) -> None:
        """Override the threshold for the next release in an oracle run.

        This hook exists only for explicitly NON-PRIVATE research diagnostics
        in which ``threshold`` was computed from unreleased per-example
        coefficients.  Calling it on a data-dependent value invalidates the
        mechanism's DP claim: neither this setter nor the ordinary privacy
        accountant privatizes the threshold selection.  Production/private
        controllers must instead update ``C`` solely by post-processing a DP
        release (as the signed-SlaClip controller does).

        The method deliberately changes no random-generator or controller
        state.  Consequently the following :meth:`release` consumes the same
        next Gaussian draw as the fixed-threshold baseline, scaled by the
        supplied threshold.  It is also permitted for a Signed-SlaClip shadow
        release when that mechanism's private MSE controller is disabled.  In
        that research mode the main coordinate remains the model update and
        the signed coordinates are observed only as lag-one policy shadows.
        """

        value = _finite_real("non-private oracle clip threshold", threshold)
        if not self.c_min <= value <= self.c_max:
            raise ValueError(
                "non-private oracle clip threshold must lie within [c_min, c_max]"
            )
        signed_shadow_release = (
            self.method == "slaclip"
            and self.signed_slaclip.enabled
            and not self.signed_slaclip.controller_enabled
        )
        if self.method != "baseline" and not signed_shadow_release:
            raise RuntimeError(
                "non-private oracle threshold override requires either the "
                "fixed baseline mechanism or Signed SlaClip with its private "
                "MSE controller disabled"
            )
        self._clip_threshold = value
        self._non_private_oracle_override_count += 1
        self._last_non_private_oracle_threshold = value

    def set_postprocessed_clip_threshold(self, threshold: float) -> None:
        """Install a threshold obtained solely from a previous DP release.

        Adaptive clipping does not require another accountant event when the
        threshold is a deterministic post-processing of already released
        coordinates.  This setter deliberately does *not* increment the
        non-private-oracle counters.  It is restricted to the joint Signed
        SlaClip mechanism with its built-in MSE controller disabled, because
        the external release-only C/eta controller owns the threshold state.
        """

        value = _finite_real("postprocessed clip threshold", threshold)
        if not self.c_min <= value <= self.c_max:
            raise ValueError(
                "postprocessed clip threshold must lie within [c_min, c_max]"
            )
        if not (
            self.method == "slaclip"
            and self.signed_slaclip.enabled
            and not self.signed_slaclip.controller_enabled
        ):
            raise RuntimeError(
                "postprocessed threshold installation requires Signed SlaClip "
                "with its built-in MSE controller disabled"
            )
        self._clip_threshold = value

    @property
    def non_private_oracle_override_count(self) -> int:
        """Number of NON-PRIVATE threshold installations (resume-persistent)."""

        return self._non_private_oracle_override_count

    @property
    def last_non_private_oracle_threshold(self) -> Optional[float]:
        """Last data-dependent oracle threshold, or ``None`` when unused."""

        return self._last_non_private_oracle_threshold

    def _draw_standard_normal(
        self,
        shape: Sequence[int],
        generator: torch.Generator,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        generator_device = getattr(generator, "device", torch.device("cpu"))
        sample_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        sample = torch.randn(
            tuple(shape),
            dtype=sample_dtype,
            device=generator_device,
            generator=generator,
        )
        return sample.to(device=device, dtype=dtype)

    @staticmethod
    def _validate_coefficients(coefficients: torch.Tensor) -> None:
        if not isinstance(coefficients, torch.Tensor):
            raise TypeError("coefficients must be a torch.Tensor")
        if coefficients.ndim != 2:
            raise ValueError("coefficients must have shape [num_directions, batch]")
        if coefficients.shape[0] <= 0:
            raise ValueError("coefficients must contain at least one direction")
        if not coefficients.is_floating_point():
            raise TypeError("coefficients must use a floating dtype")
        if not bool(torch.isfinite(coefficients).all().item()):
            raise ValueError("coefficients must contain only finite values")

    def _threshold_after_slack(
        self, threshold: float, slack_indicator: torch.Tensor
    ) -> Tuple[float, float]:
        if self.num_bins is None or slack_indicator.numel() != self.num_bins:
            raise RuntimeError("slack indicator shape does not match num_bins")
        if not bool(torch.isfinite(slack_indicator).all().item()):
            raise FloatingPointError("slack indicator contains a non-finite value")

        near_threshold = float(slack_indicator[0].item())
        near_zero = float(slack_indicator[-1].item())
        gamma_t = 1.0 - self.beta * (1.0 - near_zero / threshold)
        gamma_t = max(0.0, min(1.0, gamma_t))

        exponent = self.eta * (gamma_t - near_threshold)
        # Algebraically equivalent to clipping C*exp(exponent), while avoiding
        # overflow for an extreme but finite Gaussian realization.
        exponent = max(
            math.log(self.c_min / threshold),
            min(math.log(self.c_max / threshold), exponent),
        )
        next_threshold = threshold * math.exp(exponent)
        next_threshold = max(self.c_min, min(self.c_max, next_threshold))
        return float(next_threshold), float(gamma_t)

    @torch.no_grad()
    def release(
        self,
        coefficients: torch.Tensor,
        *,
        include_signed_auxiliary: bool = True,
    ) -> MechanismRelease:
        """Clip, aggregate, noise, and optionally adapt the threshold.

        Empty batches are valid: their aggregate is zero, but the Gaussian
        mechanism still emits noise calibrated to ``expected_batch_size``.
        ``include_signed_auxiliary=False`` is reserved for a vector-valued
        DP-AggZO period anchor.  It releases only the clipped/noisy update
        vector and leaves the Signed controller threshold unchanged.
        """

        self._validate_coefficients(coefficients)
        if not isinstance(include_signed_auxiliary, bool):
            raise TypeError("include_signed_auxiliary must be boolean")

        threshold = self._clip_threshold
        work_dtype = (
            torch.float64 if coefficients.dtype == torch.float64 else torch.float32
        )
        work = coefficients.detach().to(dtype=work_dtype)
        norms = torch.linalg.vector_norm(work, ord=2, dim=0)
        denominator_floor = torch.finfo(work_dtype).tiny
        factors = torch.clamp(threshold / norms.clamp_min(denominator_floor), max=1.0)
        clipped = work * factors.unsqueeze(0)
        aggregate = clipped.sum(dim=1) / self.expected_batch_size

        noise_std = self.noise_multiplier * threshold / self.expected_batch_size
        if not math.isfinite(noise_std):
            raise FloatingPointError("dynamic noise_std is not finite")
        dtype_info = torch.finfo(work_dtype)
        if self.noise_multiplier > 0 and noise_std < dtype_info.tiny:
            raise FloatingPointError(
                "dynamic noise_std is too small for the release dtype and could "
                "silently lose the calibrated noise"
            )
        if noise_std > dtype_info.max:
            raise FloatingPointError("dynamic noise_std exceeds the release dtype")
        update_noise = self._draw_standard_normal(
            (work.shape[0],),
            self._update_generator,
            dtype=work_dtype,
            device=work.device,
        )
        update = aggregate + noise_std * update_noise
        if not bool(torch.isfinite(update).all().item()):
            raise FloatingPointError("private update contains a non-finite value")

        slack_indicator: Optional[torch.Tensor] = None
        signed_positive_indicator: Optional[torch.Tensor] = None
        signed_negative_indicator: Optional[torch.Tensor] = None
        signed_cdf: Optional[SignedCDFReconstruction] = None
        signed_controller_step: Optional[ControllerStep] = None
        vector_signed_result: Optional[VectorSignedSlaClipResult] = None
        gamma_t: Optional[float] = None
        lambda_t: Optional[float] = None
        next_threshold = threshold
        signed_diagnostics: Optional[Dict[str, Any]] = None
        vector_signed_diagnostics: Optional[Dict[str, Any]] = None
        if self.vector_signed_slaclip_enabled:
            if self.num_bins is None:
                raise RuntimeError("vector signed SlaClip requires num_bins")
            slack_vectors = build_slack_vectors(norms, threshold, self.num_bins)
            joint_query = build_three_block_query(work, threshold, slack_vectors)
            joint_norms = torch.linalg.vector_norm(joint_query, ord=2, dim=0)
            tolerance = 64.0 * torch.finfo(work_dtype).eps * max(1.0, threshold)
            if bool((joint_norms > threshold + tolerance).any().item()):
                raise RuntimeError(
                    "vector signed SlaClip joint query violated its certified L2 bound"
                )

            scaled_radial, scaled_quadratic, scaled_directional = (
                split_scaled_auxiliary_blocks(
                    joint_query, work.shape[0], self.num_bins
                )
            )
            auxiliary_dimension = (
                2 * self.num_bins + self.num_bins * work.shape[0]
            )
            auxiliary_noise = self._draw_standard_normal(
                (auxiliary_dimension,),
                self._slack_generator,
                dtype=work_dtype,
                device=work.device,
            )
            cursor = 0
            radial_noise = auxiliary_noise[cursor : cursor + self.num_bins]
            cursor += self.num_bins
            quadratic_noise = auxiliary_noise[cursor : cursor + self.num_bins]
            cursor += self.num_bins
            directional_noise = auxiliary_noise[cursor:].reshape(
                self.num_bins, work.shape[0]
            )
            scaled_radial_release = (
                scaled_radial.sum(dim=1) / self.expected_batch_size
                + noise_std * radial_noise
            )
            scaled_quadratic_release = (
                scaled_quadratic.sum(dim=1) / self.expected_batch_size
                + noise_std * quadratic_noise
            )
            scaled_directional_release = (
                scaled_directional.sum(dim=2) / self.expected_batch_size
                + noise_std * directional_noise
            )
            vector_signed_result = reconstruct_and_select_threshold(
                update,
                scaled_radial_release,
                scaled_quadratic_release,
                scaled_directional_release,
                current_threshold=threshold,
                c_min=self.c_min,
                c_max=self.c_max,
                expected_batch_size=self.expected_batch_size,
                sample_rate=self.sample_rate,
                noise_multiplier=self.noise_multiplier,
            )
            next_threshold = vector_signed_result.selected_next_c
            self._clip_threshold = next_threshold
            vector_signed_diagnostics = {
                "schema_version": 1,
                "value_space": "dp_aggzo_coefficient_space",
                "coefficient_dimension": int(work.shape[0]),
                "joint_release_dimension": int(
                    work.shape[0] + 2 * self.num_bins + work.shape[0] * self.num_bins
                ),
                "main_coordinate_only_updates_model": True,
                "auxiliary_coordinates_are_postprocessing_only": True,
                "accountant_steps_for_joint_release": 1,
                "coordinate_noise_std": float(noise_std),
                "normalization_denominator": float(self.expected_batch_size),
                "normalization_source": "public_expected_batch_size",
                "poisson_sample_rate": float(self.sample_rate),
                "num_bins": int(self.num_bins),
                "auxiliary_energy_split": "three_equal_scaled_blocks",
                "extended_vector_norm_invariant_checked": True,
                "extended_vector_norm_certified_upper_bound": float(threshold),
                "max_observed_extended_vector_norm": None,
                "contains_non_private_extended_norm": False,
                "selection_interpretation": (
                    "scalar_clipping_efficiency_with_fixed_eta"
                    if work.shape[0] == 1
                    else "coefficient_space_surrogate_with_fixed_eta"
                ),
                "controller": vector_signed_result.as_log_dict(),
            }
        elif self.signed_slaclip.enabled and include_signed_auxiliary:
            if work.shape[0] != 1:
                raise ValueError(
                    "signed SlaClip currently supports scalar DP-ZO only; "
                    "num_directions must equal one"
                )
            if self.num_bins is None or self._signed_controller is None:
                raise RuntimeError("signed SlaClip was not initialized")
            encoding = build_signed_slack_vectors(
                work[0], threshold, self.num_bins
            )
            lambda_t = encoding.lambda_t
            norms_ext = extended_vector_norms(work[0], encoding, threshold)
            tolerance = 64.0 * torch.finfo(work_dtype).eps * max(1.0, threshold)
            if bool((norms_ext > threshold + tolerance).any().item()):
                raise RuntimeError(
                    "signed SlaClip extended query violated its certified L2 bound"
                )
            slack_noise = self._draw_standard_normal(
                (2, self.num_bins),
                self._slack_generator,
                dtype=work_dtype,
                device=work.device,
            )
            positive_average = (
                encoding.positive.sum(dim=1) / self.expected_batch_size
                + noise_std * slack_noise[0]
            )
            negative_average = (
                encoding.negative.sum(dim=1) / self.expected_batch_size
                + noise_std * slack_noise[1]
            )
            signed_positive_indicator = positive_average / lambda_t
            signed_negative_indicator = negative_average / lambda_t
            signed_cdf = reconstruct_signed_cdf(
                update[0],
                signed_positive_indicator,
                signed_negative_indicator,
                threshold,
                project=self.signed_slaclip.cdf_projection,
            )
            signed_controller_step = self._signed_controller.step(
                signed_cdf,
                current_threshold=threshold,
                expected_batch_size=self.expected_batch_size,
                noise_multiplier=self.noise_multiplier,
            )
            next_threshold = signed_controller_step.threshold_next
            self._clip_threshold = next_threshold
            signed_diagnostics = {
                "schema_version": 1,
                "value_space": "scalar_per_example_directional_finite_difference",
                "joint_release_dimension": 1 + 2 * self.num_bins,
                "main_coordinate_only_updates_model": True,
                "auxiliary_coordinates_are_postprocessing_only": True,
                "accountant_steps_for_joint_release": 1,
                "coordinate_noise_std": float(noise_std),
                "normalization_denominator": float(self.expected_batch_size),
                "normalization_source": "public_expected_batch_size",
                "lambda_t": float(lambda_t),
                "num_bins": int(self.num_bins),
                "extended_vector_norm_invariant_checked": True,
                # The exact observed maximum is itself private.  A formal log
                # records only the deterministic certified bound.
                "extended_vector_norm_certified_upper_bound": float(threshold),
                "max_observed_extended_vector_norm": None,
                "contains_non_private_extended_norm": False,
                "cdf": signed_cdf.as_log_dict(),
                "controller": signed_controller_step.as_log_dict(),
                "tail_excess_not_estimated_by_release": True,
            }
        elif self.method == "slaclip" and not self.signed_slaclip.enabled:
            if self.num_bins is None:  # Defensive; resolved in __init__.
                raise RuntimeError("slaclip requires num_bins")
            lambda_t = threshold / math.sqrt(self.num_bins)
            slack_vectors = build_slack_vectors(norms, threshold, self.num_bins)
            slack_sum = slack_vectors.sum(dim=1)
            slack_noise = self._draw_standard_normal(
                (self.num_bins,),
                self._slack_generator,
                dtype=work_dtype,
                device=work.device,
            )
            # Release the averaged slack coordinates with the same sigma*C/B
            # scale as the update coordinates, then normalize by lambda_t.
            # Averaging before adding noise also avoids an unnecessary
            # sigma*C intermediate that can overflow at extreme public bounds.
            noisy_slack_average = (
                slack_sum / self.expected_batch_size + noise_std * slack_noise
            )
            slack_indicator = noisy_slack_average / lambda_t
            next_threshold, gamma_t = self._threshold_after_slack(
                threshold, slack_indicator
            )
            self._clip_threshold = next_threshold

        diagnostics: Dict[str, Any] = {
            "method": self.method,
            "num_bins": self.num_bins,
            "lambda_t": lambda_t,
            "gamma_t": gamma_t,
            "signed_auxiliary_requested": bool(include_signed_auxiliary),
            "signed_auxiliary_emitted": bool(signed_cdf is not None),
            "slack_indicator_first": (
                None if slack_indicator is None else float(slack_indicator[0].item())
            ),
            "slack_indicator_last": (
                None if slack_indicator is None else float(slack_indicator[-1].item())
            ),
            "signed_slaclip_enabled": self.signed_slaclip.enabled,
            "signed_slaclip": signed_diagnostics,
            "vector_signed_slaclip_enabled": self.vector_signed_slaclip_enabled,
            "vector_signed_controller_policy": (
                self._VECTOR_SIGNED_CONTROLLER_POLICY
            ),
            "vector_signed_auxiliary_emitted": bool(
                vector_signed_result is not None
            ),
            "vector_signed_slaclip": vector_signed_diagnostics,
        }

        return MechanismRelease(
            # DP noise and a dynamic threshold should not be quantized merely
            # because an OPT forward pass supplied fp16/bfloat16 coefficients.
            # Non-float64 inputs intentionally produce a float32 release.
            update=update,
            threshold_used=float(threshold),
            threshold_next=float(next_threshold),
            noise_std=float(noise_std),
            slack_indicator=(None if slack_indicator is None else slack_indicator),
            signed_positive_indicator=signed_positive_indicator,
            signed_negative_indicator=signed_negative_indicator,
            signed_cdf=signed_cdf,
            signed_controller_step=signed_controller_step,
            vector_signed_slaclip_result=vector_signed_result,
            diagnostics=MappingProxyType(diagnostics),
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return threshold and RNG state needed for exact continuation."""

        return {
            "version": self._STATE_VERSION,
            "method": self.method,
            "clip_threshold": self._clip_threshold,
            "noise_multiplier": self.noise_multiplier,
            "expected_batch_size": self.expected_batch_size,
            "sample_rate": self.sample_rate,
            "num_bins": self.num_bins,
            "eta": self.eta,
            "beta": self.beta,
            "c_min": self.c_min,
            "c_max": self.c_max,
            "signed_slaclip": self.signed_slaclip.state_dict(),
            "vector_signed_slaclip_enabled": self.vector_signed_slaclip_enabled,
            "vector_signed_controller_policy": (
                self._VECTOR_SIGNED_CONTROLLER_POLICY
            ),
            "signed_controller_state": (
                None
                if self._signed_controller is None
                else self._signed_controller.state_dict()
            ),
            "non_private_oracle_override_count": (
                self._non_private_oracle_override_count
            ),
            "last_non_private_oracle_threshold": (
                self._last_non_private_oracle_threshold
            ),
            "update_generator_state": self._update_generator.get_state().clone(),
            "slack_generator_state": self._slack_generator.get_state().clone(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a state produced by :meth:`state_dict`.

        Configuration mismatches fail loudly so a checkpoint cannot be resumed
        under a different privacy mechanism by accident.
        """

        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        version = state.get("version")
        if version not in {1, 2, 3, 4, self._STATE_VERSION}:
            raise ValueError("unsupported mechanism state version")
        if version == 1 and self.signed_slaclip.enabled:
            raise ValueError("legacy mechanism state cannot restore signed SlaClip")
        if version < self._STATE_VERSION and self.vector_signed_slaclip_enabled:
            raise ValueError(
                "legacy mechanism state cannot restore vector signed SlaClip"
            )

        expected = {
            "method": self.method,
            "noise_multiplier": self.noise_multiplier,
            "expected_batch_size": self.expected_batch_size,
            "num_bins": self.num_bins,
            "eta": self.eta,
            "beta": self.beta,
            "c_min": self.c_min,
            "c_max": self.c_max,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"state configuration mismatch for {key}")
        if version >= 2:
            if state.get("signed_slaclip") != self.signed_slaclip.state_dict():
                raise ValueError("state configuration mismatch for signed_slaclip")
        if version == self._STATE_VERSION:
            if state.get("sample_rate") != self.sample_rate:
                raise ValueError("state configuration mismatch for sample_rate")
            saved_vector_enabled = state.get("vector_signed_slaclip_enabled")
            if saved_vector_enabled != self.vector_signed_slaclip_enabled:
                raise ValueError(
                    "state configuration mismatch for vector_signed_slaclip_enabled"
                )
            if (
                state.get("vector_signed_controller_policy")
                != self._VECTOR_SIGNED_CONTROLLER_POLICY
            ):
                raise ValueError(
                    "state configuration mismatch for "
                    "vector_signed_controller_policy"
                )

        threshold = _finite_real("state clip_threshold", state.get("clip_threshold"))
        if not self.c_min <= threshold <= self.c_max:
            raise ValueError("state clip_threshold lies outside configured bounds")
        update_state = state.get("update_generator_state")
        slack_state = state.get("slack_generator_state")
        if not isinstance(update_state, torch.Tensor) or not isinstance(
            slack_state, torch.Tensor
        ):
            raise TypeError("generator states must be tensors")

        update_state = update_state.detach().cpu().clone()
        slack_state = slack_state.detach().cpu().clone()
        if torch.equal(update_state, slack_state):
            raise ValueError("state would make update and slack generators identical")

        self._update_generator.set_state(update_state)
        self._slack_generator.set_state(slack_state)
        self._clip_threshold = threshold
        if version >= 3:
            override_count = state.get("non_private_oracle_override_count")
            last_override = state.get("last_non_private_oracle_threshold")
            if (
                isinstance(override_count, bool)
                or not isinstance(override_count, int)
                or override_count < 0
            ):
                raise ValueError("invalid non-private oracle override count")
            if last_override is None:
                if override_count != 0:
                    raise ValueError(
                        "nonzero oracle override count requires a last threshold"
                    )
            else:
                last_override = _finite_real(
                    "last non-private oracle threshold", last_override
                )
                if override_count == 0 or not self.c_min <= last_override <= self.c_max:
                    raise ValueError("invalid last non-private oracle threshold")
            self._non_private_oracle_override_count = override_count
            self._last_non_private_oracle_threshold = last_override
        else:
            self._non_private_oracle_override_count = 0
            self._last_non_private_oracle_threshold = None
        if self._signed_controller is not None:
            controller_state = state.get("signed_controller_state")
            if controller_state is None:
                raise ValueError("signed mechanism state lacks controller state")
            self._signed_controller.load_state_dict(controller_state)


__all__ = [
    "ALLOWED_METHODS",
    "AUTO_NUM_BINS_SIGMA_ONE",
    "DPAggZOMechanism",
    "MechanismRelease",
    "auto_num_bins",
    "build_slack_vectors",
    "validate_method",
]
