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
``total_weights`` token coupling), and static-shape Poisson batch padding.
"""

from collections.abc import Mapping, Sequence
import math

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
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
