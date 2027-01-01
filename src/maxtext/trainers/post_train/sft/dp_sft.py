# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Foundational primitives for record-level Differentially Private LoRA SFT.

Provides batch-axis logical-rule sanitization for per-example ``jax.vmap``,
strictly per-example SFT cross-entropy loss normalization (avoiding batch-wide
``total_weights`` token coupling), static-shape Poisson batch padding,
PLD-verified BandMF ``DPExecutionPlan`` calibration via ``jax_privacy``, and
a MaxText NNX per-example clipped-gradient adapter.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import sharding
import numpy as np

# Physical mesh axes that shard the batch dimension in MaxText logical rules.
_BATCH_PHYSICAL_AXES = frozenset({"data", "stage", "fsdp", "fsdp_transpose", "expert"})


def sanitize_dp_logical_axis_rules(
    rules: Sequence[tuple[str, str | Sequence[str] | None]],
) -> list[tuple[str, str | tuple[str, ...] | None]]:
  """Strips batch-sharding axes from batch logical rules for per-example ``vmap``.

  Inside ``jax.vmap(..., spmd_axis_name="data")``, each traced example has a
  leading dimension of size 1, so mapping batch activation rules onto ``fsdp``
  or ``data`` raises ``IndivisibleError``. Removing batch physical axes from
  batch rules keeps frozen base weights FSDP/TP-sharded while preserving
  sequence/context axes (such as ``context`` and ``context_usp_ulysses``).

  Args:
    rules: Sequence of ``(logical_name, physical_axes)`` pairs from config.

  Returns:
    Sanitized logical axis rules safe for per-example ``vmap`` execution.
  """
  sanitized: list[tuple[str, str | tuple[str, ...] | None]] = []
  for logical_name, phys in rules:
    if "batch" not in logical_name:
      normalized: str | tuple[str, ...] | None = phys if (phys is None or isinstance(phys, str)) else tuple(phys)
      sanitized.append((logical_name, normalized))
      continue
    if phys is None:
      sanitized.append((logical_name, None))
    elif isinstance(phys, str):
      sanitized.append((logical_name, () if phys in _BATCH_PHYSICAL_AXES else phys))
    else:
      kept = tuple(axis for axis in phys if axis not in _BATCH_PHYSICAL_AXES)
      sanitized.append((logical_name, kept))
  return sanitized


def _as_single_example_2d(name: str, arr: jax.Array) -> jax.Array:
  """Normalizes a single example array to shape ``[1, L]``."""
  if arr.ndim == 1:
    return arr[None, :]
  if arr.ndim == 2 and arr.shape[0] == 1:
    return arr
  raise ValueError(f"Expected single example for {name!r} with shape [L] or [1, L], got {arr.shape}.")


def _require_single_example_2d(single_example: Mapping[str, jax.Array | None], key: str) -> jax.Array:
  """Extracts a required single-example array normalized to shape ``[1, L]``."""
  val = single_example.get(key)
  if val is None:
    raise ValueError(f"Expected non-None single example for {key!r}.")
  return _as_single_example_2d(key, val)


def compute_maxtext_per_example_loss(
    model: nnx.Module,
    config: pyconfig.HyperParameters,
    single_example: Mapping[str, jax.Array | None],
) -> tuple[jax.Array, jax.Array]:
  """Computes normalized scalar SFT loss for a single ``[L]`` or ``[1, L]`` example.

  Unlike ``pre_train/train.py:loss_fn``, which divides by the whole batch's
  realized ``total_weights`` token count (coupling every example's gradient to
  its neighbors' sequence lengths), this function normalizes strictly per
  example using either ``max(n_i, 1)`` or the public ``max_target_length``.

  Args:
    model: MaxText NNX model to evaluate (dropout disabled).
    config: Typed MaxText configuration.
    single_example: Mapping containing ``inputs``, ``inputs_position``,
      ``inputs_segmentation``, ``targets``, ``targets_segmentation``, and
      optional ``targets_loss_mask`` (may be omitted or ``None``).

  Returns:
    Tuple ``(loss_i, active_token_count)`` of scalar float32 arrays.

  Raises:
    ValueError: If an input array is not single-example shaped, ``model(...)``
      does not return a logits array, or ``dp_loss_normalization`` is unsupported.
  """
  inputs = _require_single_example_2d(single_example, "inputs")
  positions = _require_single_example_2d(single_example, "inputs_position")
  seg_ids = _require_single_example_2d(single_example, "inputs_segmentation")
  targets = _require_single_example_2d(single_example, "targets")
  target_seg = _require_single_example_2d(single_example, "targets_segmentation")
  loss_mask_val = single_example.get("targets_loss_mask")
  loss_mask_raw = _as_single_example_2d("targets_loss_mask", loss_mask_val) if loss_mask_val is not None else target_seg

  logits = model(
      decoder_input_tokens=inputs,
      decoder_positions=positions,
      decoder_segment_ids=seg_ids,
      enable_dropout=False,
      decoder_target_tokens=targets,
      decoder_target_mask=target_seg,
  )
  nnx.pop(model, nnx.Intermediate)
  if logits is None or isinstance(logits, tuple):
    raise ValueError(
        f"compute_maxtext_per_example_loss expects model(...) to return a logits array; got {type(logits).__name__}."
    )

  mask = (loss_mask_raw != 0) & (target_seg != 0)
  # Map masked positions to -1 so vocab-parallel one-hot comparison yields all zeros
  # regardless of out-of-bounds ignore/padding sentinels (e.g., -100 or -1).
  safe_targets = jnp.where(mask, targets.astype(jnp.int32), -1)

  mesh = getattr(model, "mesh", None)
  if mesh is not None:
    logits_logical_axes = (
        sharding.lm_head_logical_axes(vocab_parallel=True)[2]
        if config.lm_head_fsdp_as_vocab_tp
        else ("activation_embed_and_logits_batch", "activation_length", "activation_vocab")
    )
    one_hot_targets = sharding.vocab_parallel_one_hot(
        safe_targets,
        config.vocab_size,
        mesh,
        logits_logical_axes,
        config.shard_mode,
    )
  else:
    one_hot_targets = jax.nn.one_hot(safe_targets, config.vocab_size, dtype=jnp.float32)

  logits_f32 = logits.astype(jnp.float32)
  residual_dtype = jnp.dtype(config.dtype) if config.ce_bf16_logits_residual else None
  token_nll, _ = max_utils.cross_entropy_with_logits(
      logits_f32,
      one_hot_targets,
      z_loss=0.0,
      residual_dtype=residual_dtype,
  )
  if mesh is not None:
    token_nll = sharding.maybe_shard_with_logical(
        token_nll,
        ("activation_embed_and_logits_batch", "activation_length"),
        mesh,
        config.shard_mode,
        debug_sharding=config.debug_sharding,
    )
    if config.shard_mode in (sharding.ShardMode.EXPLICIT, sharding.ShardMode.EXPLICIT.value):
      mask = sharding.maybe_shard_with_logical(
          mask,
          ("activation_embed_and_logits_batch", "activation_length"),
          mesh,
          sharding.ShardMode.EXPLICIT,
          debug_sharding=config.debug_sharding,
      )

  mask_f32 = mask.astype(jnp.float32)
  active_tokens = jnp.sum(mask_f32)
  masked_sum = jnp.sum(jnp.where(mask, token_nll, 0.0))

  if config.dp_loss_normalization == "per_example_tokens":
    loss_i = jnp.where(active_tokens > 0.0, masked_sum / jnp.maximum(active_tokens, 1.0), 0.0)
  elif config.dp_loss_normalization == "fixed_sequence_length":
    loss_i = masked_sum / float(config.max_target_length)
  else:
    raise ValueError(f"Unsupported dp_loss_normalization={config.dp_loss_normalization!r}.")
  return loss_i, active_tokens


def pad_dp_batch_to_multiple(
    batch: Mapping[str, np.ndarray | jax.Array],
    multiple_of: int,
) -> dict[str, np.ndarray]:
  """Zero-pads a Poisson batch to a size divisible by ``multiple_of``.

  Attaches a boolean ``is_padding_example`` mask marking padded rows so
  downstream per-example gradient clipping zeros out their contributions.

  Args:
    batch: Non-empty mapping of arrays sharing a leading batch axis.
    multiple_of: Positive target divisor for the padded batch size.

  Returns:
    Dictionary of zero-padded NumPy arrays plus boolean ``is_padding_example``.

  Raises:
    ValueError: If ``multiple_of < 1``, the batch is empty or already has an
      ``is_padding_example`` mask, or array leading dimensions do not match.
  """
  if multiple_of < 1:
    raise ValueError(f"multiple_of must be >= 1, got {multiple_of}.")
  if not batch:
    raise ValueError("batch must be non-empty.")
  if "is_padding_example" in batch:
    raise ValueError("batch already contains 'is_padding_example'; avoid double-padding.")

  arrays: dict[str, np.ndarray] = {}
  n_real: int | None = None
  for key, val in batch.items():
    arr = np.asarray(val)
    if arr.ndim < 1:
      raise ValueError(f"Expected at least 1D array for {key!r}, got shape {arr.shape}.")
    if n_real is None:
      n_real = int(arr.shape[0])
    elif int(arr.shape[0]) != n_real:
      raise ValueError(f"Inconsistent batch size for {key!r}: expected {n_real}, got {arr.shape[0]}.")
    arrays[key] = arr

  assert n_real is not None
  target = max(1, math.ceil(n_real / multiple_of)) * multiple_of
  pad_rows = target - n_real

  out: dict[str, np.ndarray] = {}
  for key, arr in arrays.items():
    if pad_rows > 0:
      pad_spec = [(0, pad_rows)] + [(0, 0)] * (arr.ndim - 1)
      out[key] = np.pad(arr, pad_spec, mode="constant", constant_values=0)
    else:
      out[key] = arr

  is_pad = np.zeros((target,), dtype=bool)
  if pad_rows > 0:
    is_pad[n_real:] = True
  out["is_padding_example"] = is_pad
  return out


@dataclasses.dataclass(frozen=True, kw_only=True)
class MaxTextDPCalibration:
  """PLD-verified BandMF privacy calibration summary for MaxText DP-SFT."""

  epsilon: float
  verified_epsilon: float
  delta: float
  noise_multiplier: float
  l2_clip_norm: float
  num_bands: int
  iterations: int
  expected_participations: float
  sampling_prob: float
  expected_batch_size: int
  strategy_coeffs: tuple[float, ...]
  neighboring_relation: str


def _import_dp_libraries() -> tuple[Any, Any, Any]:
  """Lazily imports optional DP dependencies with an actionable error message."""
  try:
    import dp_accounting  # pylint: disable=import-outside-toplevel
    from jax_privacy import execution_plan  # pylint: disable=import-outside-toplevel
    from jax_privacy import noise_addition  # pylint: disable=import-outside-toplevel
  except ImportError as exc:
    raise ImportError(
        "DP-SFT calibration and execution plans require optional packages "
        "'jax-privacy' and 'dp-accounting'. Install them with "
        "`pip install jax-privacy dp-accounting`."
    ) from exc
  return dp_accounting, execution_plan, noise_addition


def _validate_microbatch_batch_axis_divisibility(
    config: pyconfig.HyperParameters,
    batch_axis_name: str | tuple[str, ...] | None,
    mesh: jax.sharding.Mesh | None,
) -> None:
  """Validates ``batch_axis_name`` and ``dp_microbatch_size`` mesh divisibility."""
  if batch_axis_name is None:
    return
  axes = (batch_axis_name,) if isinstance(batch_axis_name, str) else tuple(batch_axis_name)
  if not axes:
    return

  if mesh is not None:
    unknown = [axis for axis in axes if axis not in mesh.shape]
    if unknown:
      raise ValueError(f"Unknown batch_axis_name {unknown!r}; mesh axes are {tuple(mesh.shape.keys())}.")
    axis_size = math.prod(int(mesh.shape[axis]) for axis in axes)
  else:
    mesh_axes = tuple(config.mesh_axes)
    unknown = [axis for axis in axes if axis not in mesh_axes]
    if unknown:
      raise ValueError(f"Unknown batch_axis_name {unknown!r}; config mesh_axes are {mesh_axes}.")
    axis_size = config_types.resolve_mesh_axes_size(config, axes)

  if config.dp_microbatch_size is not None and axis_size > 1 and config.dp_microbatch_size % axis_size != 0:
    raise ValueError(
        f"dp_microbatch_size ({config.dp_microbatch_size}) must be divisible by "
        f"batch_axis_name={batch_axis_name!r} mesh axis size ({axis_size})."
    )


def build_dp_sft_execution_plan(
    config: pyconfig.HyperParameters,
    *,
    batch_axis_name: str | tuple[str, ...] | None = "data",
    param_specs: Any = None,
    mesh: jax.sharding.Mesh | None = None,
    strategy: Sequence[float] | np.ndarray | None = None,
    strategy_optimization_steps: int = 500,
    rescale_to_unit_norm: bool = False,
    noise_multiplier: float | None = None,
    calibration_tol: float | None = None,
    accountant_fn: Any = None,
) -> tuple[Any, MaxTextDPCalibration]:
  """Calibrates and builds a verified ``jax_privacy.DPExecutionPlan`` for DP-SFT.

  Uses ``jax_privacy.execution_plan.BandMFConfig`` with cyclic Poisson
  subsampling (``num_bands=1`` yields standard i.i.d. Gaussian DP-SGD;
  ``num_bands > 1`` optimizes or applies a banded Toeplitz strategy) and
  independently re-verifies the plan's ``dp_event`` via ``dp_accounting`` PLD
  accounting before returning.

  Args:
    config: Typed MaxText configuration with ``use_dp_sft=True``.
    batch_axis_name: Mesh axis name(s) for SPMD per-example ``vmap`` sharding.
    param_specs: Optional PyTree of ``PartitionSpec`` or ``NamedSharding``
      matching trainable parameters to enable zero-redundancy distributed noise
      via ``ShardingStrategies.ZERO`` on ``AxisType.Auto`` meshes.
    mesh: Optional realized ``jax.sharding.Mesh`` used to validate
      ``batch_axis_name`` and ``dp_microbatch_size`` divisibility. When
      omitted, axis sizes (including auto-inferred ``-1`` entries) are resolved
      from ``config.ici_parallelism``, ``config.dcn_parallelism``,
      ``config.num_target_devices``, and ``config.num_slices``.
    strategy: Optional 1-D Toeplitz strategy coefficients of length
      ``dp_num_bands``. When omitted, uses ``[1.0]`` for ``dp_num_bands == 1``
      and ``BandMFConfig.default(...)`` otherwise.
    strategy_optimization_steps: Optimizer steps for ``BandMFConfig.default``
      when ``dp_num_bands > 1`` and ``strategy`` is omitted.
    rescale_to_unit_norm: Whether to rescale clipped gradients by
      ``1 / dp_clip_norm``.
    noise_multiplier: Optional explicit noise multiplier (> 0). When omitted,
      calibrates ``noise_multiplier`` to ``(config.dp_epsilon, config.dp_delta)``
      via ``BandMFConfig.calibrate``. When provided, calibration is skipped,
      ``calibration.epsilon`` is set to the independently PLD-verified epsilon
      for the given ``noise_multiplier``, and a warning is logged if that
      verified epsilon exceeds ``config.dp_epsilon``.
    calibration_tol: Optional binary-search tolerance forwarded to
      ``BandMFConfig.calibrate``.
    accountant_fn: Optional callable ``(NeighboringRelation) -> PrivacyAccountant``
      used for calibration and verification (defaults to ``PLDAccountant``).

  Returns:
    Tuple ``(dp_plan, calibration)`` where ``dp_plan`` is a
    ``jax_privacy.execution_plan.DPExecutionPlan`` and ``calibration`` is a
    ``MaxTextDPCalibration`` summary.

  Raises:
    ValueError: If ``use_dp_sft`` is False or DP parameters / custom strategy /
      ``dp_microbatch_size`` mesh divisibility are invalid.
    RuntimeError: If calibration fails or independent PLD verification exceeds
      the configured target epsilon.
  """
  if not config.use_dp_sft:
    raise ValueError("build_dp_sft_execution_plan requires config.use_dp_sft=True.")
  if noise_multiplier is not None and (not math.isfinite(noise_multiplier) or noise_multiplier <= 0.0):
    raise ValueError(f"noise_multiplier must be finite and > 0 when provided, got {noise_multiplier}.")
  _validate_microbatch_batch_axis_divisibility(config, batch_axis_name, mesh)

  dp_accounting, execution_plan, noise_addition = _import_dp_libraries()
  resolved_accountant_fn = dp_accounting.pld.PLDAccountant if accountant_fn is None else accountant_fn

  iterations = int(config.steps)
  if iterations < 1:
    raise ValueError(f"config.steps must be >= 1 for DP calibration, got {iterations}.")
  num_bands = int(config.dp_num_bands)
  expected_participations = float(config.dp_expected_participations)
  target_epsilon = float(config.dp_epsilon)
  target_delta = float(config.dp_delta)
  clip_norm = float(config.dp_clip_norm)

  expected_batch_size = (
      int(config.dp_expected_batch_size)
      if int(config.dp_expected_batch_size) > 0
      else int(config.global_batch_size_to_train_on)
  )
  if expected_batch_size < 1:
    raise ValueError(f"Resolved expected_batch_size must be >= 1, got {expected_batch_size}.")

  if strategy is not None:
    strategy_arr = np.asarray(strategy, dtype=np.float64)
    if strategy_arr.ndim != 1 or strategy_arr.size != num_bands:
      raise ValueError(f"Expected 1-D strategy of length dp_num_bands={num_bands}, got shape {strategy_arr.shape}.")
    if not np.all(np.isfinite(strategy_arr)) or float(np.linalg.norm(strategy_arr)) <= 0.0:
      raise ValueError("strategy coefficients must be finite with positive L2 norm.")
    if float(strategy_arr[0]) == 0.0:
      raise ValueError("strategy[0] must be non-zero so the Toeplitz strategy matrix is invertible.")
    bandmf_cfg = execution_plan.BandMFConfig(
        iterations=iterations,
        expected_participations=expected_participations,
        strategy=strategy_arr,
        noise_multiplier=noise_multiplier,
        l2_clip_norm=clip_norm,
        rescale_to_unit_norm=rescale_to_unit_norm,
        normalize_by=float(expected_batch_size),
    )
  elif num_bands == 1:
    bandmf_cfg = execution_plan.BandMFConfig(
        iterations=iterations,
        expected_participations=expected_participations,
        strategy=np.array([1.0], dtype=np.float64),
        noise_multiplier=noise_multiplier,
        l2_clip_norm=clip_norm,
        rescale_to_unit_norm=rescale_to_unit_norm,
        normalize_by=float(expected_batch_size),
    )
  else:
    bandmf_cfg = execution_plan.BandMFConfig.default(
        num_bands=num_bands,
        iterations=iterations,
        expected_participations=expected_participations,
        strategy_optimization_steps=strategy_optimization_steps,
        noise_multiplier=noise_multiplier,
        l2_clip_norm=clip_norm,
        rescale_to_unit_norm=rescale_to_unit_norm,
        normalize_by=float(expected_batch_size),
    )

  if noise_multiplier is None:
    calibrated = bandmf_cfg.calibrate(
        epsilon=target_epsilon,
        delta=target_delta,
        tol=calibration_tol,
        accountant_fn=resolved_accountant_fn,
    )
  else:
    calibrated = bandmf_cfg
  if calibrated.noise_multiplier is None:
    raise RuntimeError("BandMFConfig.calibrate returned noise_multiplier=None.")
  resolved_sigma = float(calibrated.noise_multiplier)

  intermediate_strategy = (
      noise_addition.ShardingStrategies.ZERO if param_specs is not None else noise_addition.ShardingStrategies.DEFAULT
  )
  perf_flags = execution_plan.PerformanceFlags(
      dtype=jnp.float32,
      intermediate_strategy=intermediate_strategy,
      microbatch_size=config.dp_microbatch_size,
      batch_axis_name=batch_axis_name,
      keep_batch_dim=True,
      param_specs=param_specs,
  )
  plan = calibrated.make(performance_flags=perf_flags, rng=config.dp_noise_seed)

  accountant = resolved_accountant_fn(plan.neighboring_relation)
  accountant.compose(plan.dp_event)
  verified_epsilon = float(accountant.get_epsilon(target_delta))
  if not math.isfinite(verified_epsilon):
    raise RuntimeError(f"PLD verification produced non-finite epsilon: {verified_epsilon}.")
  if noise_multiplier is None and verified_epsilon > target_epsilon:
    raise RuntimeError(f"PLD verification failed: verified epsilon {verified_epsilon} exceeds target {target_epsilon}.")
  if noise_multiplier is not None and verified_epsilon > target_epsilon:
    max_logging.warning(
        f"Explicit noise_multiplier={resolved_sigma} yields verified epsilon={verified_epsilon:.6g} "
        f"exceeding config.dp_epsilon={target_epsilon:.6g} at delta={target_delta:.6g}; "
        "returning verified epsilon in calibration.epsilon."
    )

  sampling_prob = expected_participations * float(num_bands) / float(iterations)
  coeffs = tuple(float(x) for x in np.asarray(calibrated.strategy, dtype=np.float64))
  calibration = MaxTextDPCalibration(
      epsilon=target_epsilon if noise_multiplier is None else verified_epsilon,
      verified_epsilon=verified_epsilon,
      delta=target_delta,
      noise_multiplier=resolved_sigma,
      l2_clip_norm=clip_norm,
      num_bands=num_bands,
      iterations=iterations,
      expected_participations=expected_participations,
      sampling_prob=sampling_prob,
      expected_batch_size=expected_batch_size,
      strategy_coeffs=coeffs,
      neighboring_relation=str(plan.neighboring_relation.name),
  )
  return plan, calibration


def make_dp_clipped_grad_fn(
    graphdef: nnx.GraphDef,
    config: pyconfig.HyperParameters,
    dp_plan: Any,
    *,
    sanitized_rules: Sequence[tuple[str, str | tuple[str, ...] | None]] | None = None,
) -> Any:
  """Builds a ``jax_privacy`` per-example clipped-gradient callable for MaxText.

  Differentiates strictly with respect to ``trainable_params`` (for example,
  ``nnx.LoRAParam``) while keeping frozen base weights sharded via
  ``non_trainable_state``, sanitizing batch logical axis rules inside
  per-example ``vmap``, and delegating L2 clipping, ``is_padding_example`` zero
  masking, microbatching, and ``normalize_by`` scaling to ``dp_plan``.

  Args:
    graphdef: Static ``nnx.GraphDef`` from ``nnx.split(model, wrt, ...)``.
    config: Typed MaxText configuration with ``use_dp_sft=True``.
    dp_plan: ``jax_privacy.execution_plan.DPExecutionPlan`` from
      ``build_dp_sft_execution_plan``.
    sanitized_rules: Optional logical axis rules override (idempotently passed
      through ``sanitize_dp_logical_axis_rules``). Defaults to
      ``config.logical_axis_rules`` when omitted.

  Returns:
    A ``BoundedSensitivityCallable`` invoked as
    ``fn(trainable_params, batch, non_trainable_state, is_padding_example=...)``
    returning ``(clipped_grads, AuxiliaryOutput)``. Note that
    ``AuxiliaryOutput`` (``values``, ``grad_norms``, and per-example active
    token counts in ``aux``) contains raw, unclipped, non-privatized
    per-example quantities and must not be logged, checkpointed, or released
    without a separate DP mechanism.

  Raises:
    ValueError: If ``config.use_dp_sft`` is False.
  """
  if not config.use_dp_sft:
    raise ValueError("make_dp_clipped_grad_fn requires config.use_dp_sft=True.")
  rules = sanitize_dp_logical_axis_rules(config.logical_axis_rules if sanitized_rules is None else sanitized_rules)

  def _single_example_loss(
      trainable_params: nnx.State,
      single_example: Mapping[str, jax.Array | None],
      non_trainable_state: nnx.State,
  ) -> tuple[jax.Array, jax.Array]:
    """Evaluates per-example DP-SFT loss under sanitized logical axis rules."""
    local_model = nnx.merge(graphdef, trainable_params, non_trainable_state, copy=True)
    with logical_axis_rules(rules):
      return compute_maxtext_per_example_loss(local_model, config, single_example)

  return dp_plan.clipped_grad(
      _single_example_loss,
      argnums=0,
      batch_argnums=1,
      has_aux=True,
      return_values=True,
      return_grad_norms=True,
  )
