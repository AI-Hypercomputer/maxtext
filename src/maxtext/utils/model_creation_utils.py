#  Copyright 2023–2026 Google LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

# Copyright 2023–2025 Google LLC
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

# pylint: disable=bare-except, consider-using-generator
"""Utils that are only interesting for creating a model in MaxText."""

import collections
from collections.abc import Sequence
import dataclasses
from functools import partial
import math
import os
import subprocess
import sys
import threading
from typing import Any, Callable, overload
from etils import epath
from flax import nnx
from flax.core.meta import Partitioned
from flax.core.spmd import logical_axis_rules
from huggingface_hub import get_token
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common import checkpointing
from maxtext.common.common_types import (
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_TRAIN,
    is_fp8_dtype,
    is_quantized_weight_dtype,
)
from maxtext.configs import pyconfig
from maxtext.experimental.lineage import lineage_adapter
from maxtext.integration.tunix.tunix_adapter import TunixMaxTextAdapter
from maxtext.integration.vllm.convert_utils import _partition_size
from maxtext.layers import nnx_wrappers
from maxtext.layers import quantizations
from maxtext.models import models
from maxtext.m3.core import checkpoint as m3_checkpoint
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils, maxtext_utils_nnx, sharding
import numpy as np
from orbax import checkpoint as ocp

_OrbaxStepMetadata = ocp.metadata.StepMetadata

try:
  from orbax.checkpoint.metadata import ArrayMetadata as _OrbaxArrayMetadata

  def _is_orbax_array_metadata(x):
    return isinstance(x, _OrbaxArrayMetadata)

except ImportError:

  def _is_orbax_array_metadata(x):
    return hasattr(x, "shape") and hasattr(x, "sharding") and hasattr(x, "dtype") and not isinstance(x, jax.Array)


def _is_array_meta_or_qtensor(node: Any) -> bool:
  """Returns True if `node` is an ArrayMetadata leaf or an AQT `QTensor` dict of ArrayMetadata.

  A `QTensor` is recognized by its `qvalue` key, so a parameter subtree under a
  submodule that is itself named `value` (e.g. the attention V projection,
  `{"kernel": ArrayMetadata}`) is not mistaken for a `'value'`-wrapped leaf.
  """
  if _is_orbax_array_metadata(node):
    return True
  if not isinstance(node, dict) or "qvalue" not in node:
    return False
  return all(_is_orbax_array_metadata(x) for x in jax.tree.leaves(node, is_leaf=_is_orbax_array_metadata))


def _checkpoint_uses_value_wrapper(meta_tree: Any, param_state: Any) -> bool:
  """Returns whether an NNX checkpoint metadata tree wraps leaves under `'value'`.

  Standard NNX checkpoints and quantized checkpoints written by
  `layerwise_quantization._load_and_quantize_nnx` wrap every variable as
  `{"value": node}` — including AQT serve-mode `QTensor` leaves whose on-disk
  structure is `{"value": {"qvalue": ArrayMetadata, "scale": ...}}`. Pure-dict
  checkpoints store `ArrayMetadata` directly at each parameter path without an
  intermediate `'value'` dictionary.

  Resolves the first `nnx.Param` path from `param_state.flat_state()` in
  `meta_tree`: if that node is an `ArrayMetadata` leaf, returns `False`; if it
  is a `dict` containing `'value'`, returns `True`. If no `nnx.Param` path
  resolves (e.g. under fused-MoE `wi` vs `wi_0`/`wi_1` renames), falls back to
  scanning `meta_tree` for any `dict` whose `'value'` child is an
  `ArrayMetadata` leaf or an AQT `QTensor` dict (see `_is_array_meta_or_qtensor`).
  """
  if not isinstance(meta_tree, dict) or not meta_tree:
    return False

  if param_state is not None and hasattr(param_state, "flat_state"):
    for path, var in param_state.flat_state():
      if not isinstance(var, nnx.Param):
        continue
      node = meta_tree
      resolved = True
      for key in path:
        if not isinstance(node, dict):
          resolved = False
          break
        if key in node:
          node = node[key]
        elif str(key) in node:
          node = node[str(key)]
        else:
          resolved = False
          break
      if not resolved:
        continue
      if _is_orbax_array_metadata(node):
        return False
      if isinstance(node, dict) and "value" in node:
        return True

  def _has_wrapped_value(node: Any) -> bool:
    if not isinstance(node, dict):
      return False
    if "value" in node and _is_array_meta_or_qtensor(node["value"]):
      return True
    return any(_has_wrapped_value(v) for v in node.values())

  return _has_wrapped_value(meta_tree)


# Logical axis names whose padding semantics are "replicate the existing values"
# (e.g. KV-head replication for GQA with TP > num_kv_heads).
_VLLM_REPEAT_AXES = frozenset({"kv_heads"})

# Logical axis names whose padding semantics are "append zeros at the end"
# (e.g. MoE MLP-dim padding to satisfy the GMM_v2 kernel's per-shard size
# constraint, set in src/maxtext/integration/vllm/maxtext_vllm_adapter/adapter.py).
_VLLM_ZERO_PAD_AXES = frozenset({"mlp_moe", "mlp_moe_out", "activation_mlp"})


def _normalize_logical_axes(axes):
  """Coerce an axes value (PartitionSpec / tuple / None / leaf marker) to a plain tuple or None.

  ``nnx.get_partition_spec`` returns a tree of :class:`jax.sharding.PartitionSpec`
  leaves whose entries are logical axis names, ``None`` (unsharded), or nested
  tuples (multi-axis sharding).  PartitionSpec is iterable, so ``tuple(spec)``
  yields the per-axis entries directly.
  """
  if axes is None:
    return None
  if isinstance(axes, jax.sharding.PartitionSpec):
    return tuple(axes)
  if isinstance(axes, (tuple, list)):
    return tuple(axes)
  return None


def _logical_partition_specs(abstract_state):
  """Returns a nested dict of logical-name PartitionSpecs, one per Variable in ``abstract_state``.

  ``nnx.get_partition_spec`` rewrites each Variable's ``out_sharding`` through the ambient
  ``flax.core.spmd`` rules and any per-Variable ``sharding_rules``. Callers of
  ``from_pretrained`` (the vLLM adapter, Tunix) hold their rules open, which would turn
  ``"mlp_moe"`` into mesh axes and defeat the zero-pad dispatch in
  ``_align_checkpoint_to_model_shapes``. Reading ``out_sharding`` directly is immune to both.
  """

  def _spec(v):
    axes = v.get_metadata().get("out_sharding")
    return jax.sharding.PartitionSpec(*axes) if axes else None

  return nnx.to_pure_dict(abstract_state, extract_fn=_spec)


def _zero_pad_axis(arr, axis, extra, target_sharding=None):
  """Append ``extra`` zeros at the end of ``axis``.

  When ``arr`` is sharded along ``axis`` with a NamedSharding, this pads each
  *local* shard via ``shard_map`` so we never materialize the full replicated
  tensor — critical for large MoE weights where the global pad would re-OOM.
  The resulting layout has zeros interleaved at each shard's tail rather than
  all at the global tail. Both layouts are mathematically equivalent for any
  matmul along the padded axis with a matching pad on the consuming weight,
  which is exactly the MoE wi/wo + GMM_v2 kernel case (the only consumer that
  triggers ``_ZERO_PAD_AXES`` today).

  When ``arr`` is unsharded along ``axis`` (for example, a replicated block-wise
  FP8 scale grid whose unpadded block count is smaller than the target TP shard
  count) but ``target_sharding`` partitions ``axis`` across ``target_shards > 1``,
  this aligns each shard's real blocks (repeating when ``target_shards`` is a
  multiple of ``arr.shape[axis]``) and zero-pads each shard's tail so the scale
  layout matches the per-shard padded weight layout.
  """
  if extra == 0:
    return arr

  arr_sharding = getattr(arr, "sharding", None)
  pad_width = [(0, 0)] * arr.ndim

  if isinstance(arr_sharding, jax.sharding.NamedSharding):
    spec = arr_sharding.spec
    partition = spec[axis] if axis < len(spec) else None
    shards_along_axis = _partition_size(partition, arr_sharding.mesh)
    if shards_along_axis > 1:
      if extra % shards_along_axis != 0:
        raise ValueError(
            f"Cannot per-shard zero-pad axis {axis}: extra={extra} not divisible by "
            f"shards_along_axis={shards_along_axis} (sharding spec entry {partition!r})."
        )
      per_shard_extra = extra // shards_along_axis
      pad_width[axis] = (0, per_shard_extra)

      def _pad_local(x):
        return jnp.pad(x, pad_width)

      return jax.shard_map(
          _pad_local,
          mesh=arr_sharding.mesh,
          in_specs=spec,
          out_specs=spec,
          check_vma=False,
      )(arr)

  if isinstance(target_sharding, jax.sharding.NamedSharding):
    target_spec = target_sharding.spec
    target_partition = target_spec[axis] if axis < len(target_spec) else None
    target_shards = _partition_size(target_partition, target_sharding.mesh)
    if target_shards > 1:
      ckpt_dim = arr.shape[axis]
      target_dim = ckpt_dim + extra
      if target_dim % target_shards != 0:
        raise ValueError(
            f"Cannot align axis {axis} to target_dim={target_dim}: not divisible by "
            f"target_shards={target_shards} (sharding spec entry {target_partition!r})."
        )
      target_chunk = target_dim // target_shards
      if ckpt_dim % target_shards == 0:
        chunk = ckpt_dim // target_shards
        aligned = arr
      elif target_shards % ckpt_dim == 0:
        chunk = 1
        aligned = jnp.repeat(arr, target_shards // ckpt_dim, axis=axis)
      else:
        raise ValueError(
            f"Cannot align unsharded axis {axis} of size {ckpt_dim} across target_shards={target_shards} "
            f"(neither divisible nor an exact factor of target_shards)."
        )
      if chunk > target_chunk:
        raise ValueError(
            f"Cannot align axis {axis}: source chunk {chunk} exceeds target chunk {target_chunk} "
            f"(target_shards={target_shards})."
        )
      reshaped = aligned.reshape(*aligned.shape[:axis], target_shards, chunk, *aligned.shape[axis + 1 :])
      if target_chunk > chunk:
        shard_pad = [(0, 0)] * reshaped.ndim
        shard_pad[axis + 1] = (0, target_chunk - chunk)
        reshaped = jnp.pad(reshaped, shard_pad)
      return reshaped.reshape(*aligned.shape[:axis], target_dim, *aligned.shape[axis + 1 :])

  pad_width[axis] = (0, extra)
  return jnp.pad(arr, pad_width)


def _align_checkpoint_to_model_shapes(ckpt_arr, model_arr, logical_axes=None):
  """Align ckpt_arr to model_arr's shape and re-shard to model_arr's sharding.

  Per-axis dispatch (driven by ``logical_axes``, the tuple of logical axis names
  for ``model_arr``):

    - axis name in ``_VLLM_REPEAT_AXES`` (e.g. ``"kv_heads"``): replicate the
      checkpoint values along that axis with ``jnp.repeat``. For GQA with TP,
      device ``i`` needs KV head ``i // ratio``, so the correct layout is e.g.
      ``[h0, h0, h1, h1]`` rather than ``[h0, h1, h0, h1]``. Requires the
      model dim to be an integer multiple of the checkpoint dim.

    - axis name in ``_VLLM_ZERO_PAD_AXES`` (e.g. ``"mlp_moe"``,
      ``"activation_mlp"``): append zeros at the end of the axis with
      ``jnp.pad``. This is the right semantics for MoE MLP-dim padding done by
      the vLLM adapter to satisfy the GMM_v2 kernel's size constraint.

    - any other axis name (or when ``logical_axes`` is None): fall back to
      ``jnp.repeat`` if the model dim divides evenly (preserving prior
      behavior), otherwise raise.

  Logical axis names are defined by the rules in ``configs/base.yml``. New
  axes that need a non-default expansion semantics must be registered in
  ``_VLLM_REPEAT_AXES`` or ``_VLLM_ZERO_PAD_AXES`` above.
  """
  ckpt_shape = ckpt_arr.shape
  model_shape = model_arr.shape
  if ckpt_shape == model_shape:
    return jax.device_put(ckpt_arr, model_arr.sharding)
  if len(ckpt_shape) != len(model_shape):
    raise ValueError(
        f"Checkpoint and model arrays have different ranks: {ckpt_shape} vs {model_shape}. "
        "If the checkpoint was saved with scan_layers=True (stacked layers), convert it to "
        "unscanned format before loading with vLLM (vllm.yml sets scan_layers=False)."
    )
  if len(ckpt_shape) == 2 and ckpt_shape == model_shape[::-1]:
    return jax.device_put(jnp.transpose(ckpt_arr), model_arr.sharding)

  axes = _normalize_logical_axes(logical_axes)
  if axes is None or len(axes) != len(model_shape):
    axes = (None,) * len(model_shape)

  result = ckpt_arr
  for axis, (ckpt_dim, model_dim, axis_name) in enumerate(zip(ckpt_shape, model_shape, axes)):
    if model_dim == ckpt_dim:
      continue
    if axis_name in _VLLM_ZERO_PAD_AXES:
      if model_dim < ckpt_dim:
        raise ValueError(
            f"axis {axis} (logical={axis_name!r}): model_dim={model_dim} smaller than "
            f"ckpt_dim={ckpt_dim}; shapes ckpt={ckpt_shape} model={model_shape}"
        )
      result = _zero_pad_axis(result, axis, model_dim - ckpt_dim, target_sharding=getattr(model_arr, "sharding", None))
    elif axis_name in _VLLM_REPEAT_AXES:
      if model_dim % ckpt_dim != 0:
        raise ValueError(
            f"axis {axis} (logical={axis_name!r}): model_dim={model_dim} not divisible by "
            f"ckpt_dim={ckpt_dim}; shapes ckpt={ckpt_shape} model={model_shape}"
        )
      result = jnp.repeat(result, model_dim // ckpt_dim, axis=axis)
    else:
      if model_dim % ckpt_dim != 0:
        raise ValueError(
            f"Cannot align axis {axis} (logical={axis_name!r}): model_dim={model_dim} not "
            f"divisible by ckpt_dim={ckpt_dim}, and axis is not registered in _VLLM_REPEAT_AXES "
            f"({sorted(str(x) for x in _VLLM_REPEAT_AXES)}) or "
            f"_VLLM_ZERO_PAD_AXES ({sorted(str(x) for x in _VLLM_ZERO_PAD_AXES)}). "
            f"Full shapes ckpt={ckpt_shape} model={model_shape}"
        )
      result = jnp.repeat(result, model_dim // ckpt_dim, axis=axis)
  return jax.device_put(result, model_arr.sharding)


def _intersect_with_metadata(target, meta_tree):
  """Returns the sub-tree of `target` whose paths exist in checkpoint `meta_tree`."""
  if not hasattr(target, "items"):
    return target
  if not hasattr(meta_tree, "items"):
    return {}
  out = {}
  for k, v in target.items():
    if k in meta_tree:
      sub_meta = meta_tree[k]
    elif isinstance(k, int) and str(k) in meta_tree:
      sub_meta = meta_tree[str(k)]
    else:
      continue
    sub_tree = _intersect_with_metadata(v, sub_meta)
    if not hasattr(sub_tree, "items") or sub_tree:
      out[k] = sub_tree
  return out


# Attention types whose MoE layers run through tpu-inference's fused MoE kernel
# (`RoutedMoE.fused_moe_matmul`).
_VLLM_FUSED_MOE_ATTENTION = ("vllm_rpa", "vllm_batched_rpa")
# Mesh axes that `RoutedMoE` multiplies into its expert parallelism size on that path. It adds "dcp" only when
# its size is > 1, which a product over the axis sizes already accounts for.
_VLLM_EXPERT_PARALLELISM_AXES = ("attn_dp_expert", "expert", "dcp")


def _fused_moe_kernel_uses_ep(config, mesh) -> bool:
  """Whether tpu-inference's fused MoE kernel runs expert-parallel for this config and mesh.

  Mirrors `use_ep = self.get_expert_parallelism_size() > 1` in `RoutedMoE.fused_moe_matmul`.
  """
  if config is None or mesh is None or getattr(config, "attention", None) not in _VLLM_FUSED_MOE_ATTENTION:
    return False
  return math.prod(mesh.shape.get(axis, 1) for axis in _VLLM_EXPERT_PARALLELISM_AXES) > 1


# `_fuse_moe_halves_concatenated` builds the fused wi in this many slices of the embed axis.
_FUSE_MOE_NUM_EMBED_SLICES = 8


@partial(jax.jit, static_argnames=("shape", "dtype", "out_sharding"))
def _sharded_zeros(shape, dtype, out_sharding):
  return jax.lax.with_sharding_constraint(jnp.zeros(shape, dtype), out_sharding)


@partial(jax.jit, donate_argnums=0)
def _write_embed_slice(fused, part, start):
  """Writes `part` into `fused` at `start` along the embed (second-to-last) axis, reusing `fused`'s buffer."""
  return jax.lax.dynamic_update_slice_in_dim(fused, part, start, axis=fused.ndim - 2)


def _pad_moe_half_per_shard(arr, half_dim, n_shards):
  """Aligns and zero-pads one MoE gate/up half to shape ``(*arr.shape[:-1], n_shards, half_dim // n_shards)``.

  Handles both normal chunks (``arr.shape[-1] % n_shards == 0``) and block-wise FP8 scales with
  fewer blocks than shards (``n_shards % arr.shape[-1] == 0``), where adjacent shards share the
  same original scale block and each shard's padded tail is zero-filled.
  """
  if half_dim % n_shards != 0:
    raise ValueError(f"Target MoE half dim {half_dim} must be divisible by n_shards={n_shards}.")
  current_total = arr.shape[-1]
  target_chunk = half_dim // n_shards
  if current_total % n_shards == 0:
    chunk = current_total // n_shards
    arr_reshaped = arr.reshape(*arr.shape[:-1], n_shards, chunk)
  elif n_shards % current_total == 0:
    chunk = 1
    arr_reshaped = jnp.repeat(arr, n_shards // current_total, axis=-1).reshape(*arr.shape[:-1], n_shards, 1)
  else:
    raise ValueError(
        f"Cannot align MoE axis of size {current_total} across n_shards={n_shards} "
        f"(neither divisible nor an exact factor of n_shards)."
    )
  if chunk > target_chunk:
    raise ValueError(f"Source MoE chunk size {chunk} exceeds target chunk size {target_chunk} (n_shards={n_shards}).")
  pad_amount = target_chunk - chunk
  if pad_amount > 0:
    arr_reshaped = jnp.pad(arr_reshaped, [(0, 0)] * (arr_reshaped.ndim - 1) + [(0, pad_amount)])
  return arr_reshaped


@partial(jax.jit, static_argnames=("n_shards", "half_dim", "out_sharding"))
def _concat_halves_padded_per_shard(wi_0, wi_1, n_shards, half_dim, out_sharding):
  """Returns [wi_0 | wi_1] along the last axis, each half zero-padded to `half_dim` at the tail of each shard."""

  def _pad(arr):
    return _pad_moe_half_per_shard(arr, half_dim, n_shards).reshape(*arr.shape[:-1], half_dim)

  return jax.lax.with_sharding_constraint(jnp.concatenate([_pad(wi_0), _pad(wi_1)], axis=-1), out_sharding)


def _fuse_moe_halves_concatenated(wi_0, wi_1, wi_model, n_shards, num_slices=_FUSE_MOE_NUM_EMBED_SLICES):
  """Fuses wi_0/wi_1 into a [gate | up] wi with `wi_model`'s shape and NamedSharding.

  Each half keeps the per-shard padding of the interleaved layout, but the halves now land on other shards of
  the fused axis than they come from. That data movement needs temporary buffers, so the result is built in
  slices of the embed axis, each written into the result buffer in place, to bound the extra memory.
  """
  wi_sharding = wi_model.sharding
  embed_axis = wi_model.ndim - 2
  embed_dim = wi_model.shape[embed_axis]
  if embed_axis < len(wi_sharding.spec) and wi_sharding.spec[embed_axis] is not None:
    num_slices = 1  # Slices of a sharded embed axis would not match `wi_sharding`.
  fused = _sharded_zeros(wi_model.shape, jnp.dtype(wi_0.dtype), wi_sharding)
  step = -(-embed_dim // num_slices)
  for start in range(0, embed_dim, step):
    stop = min(start + step, embed_dim)
    part = _concat_halves_padded_per_shard(
        jax.lax.slice_in_dim(wi_0, start, stop, axis=embed_axis),
        jax.lax.slice_in_dim(wi_1, start, stop, axis=embed_axis),
        n_shards=n_shards,
        half_dim=wi_model.shape[-1] // 2,
        out_sharding=wi_sharding,
    )
    fused = _write_embed_slice(fused, part, start)
  return fused


def _fuse_moe_weights(ckpt_tree, model_arrays_tree, config=None):
  """Fuse separate wi_0/wi_1 checkpoint entries into a single wi when model uses fused layout.

  This properly interleaves the gate and up projections based on the target tensor
  parallelism (TP) sharding, ensuring that each device receives its respective
  slice of both wi_0 and wi_1. It also applies any necessary MLP-dim padding
  on a per-shard basis to satisfy kernel constraints.

  The per-shard interleave is the layout tpu-inference's TP fused MoE kernel
  expects: it shards the fused axis and splits each shard into gate/up. When
  that kernel runs expert-parallel instead (vLLM attention with an expert
  parallelism size > 1), it does not shard the fused axis and splits the whole
  axis in half (`gate = wi[..., :H]`, `up = wi[..., H:]`), so the gate and up
  halves are concatenated rather than interleaved. Each half still keeps the
  per-shard padding, which matches how `wo` is padded along the MLP dim.

  Args:
    ckpt_tree: Restored checkpoint tree, possibly holding wi_0/wi_1 pairs.
    model_arrays_tree: Model arrays tree; a fused model holds `wi` instead.
    config: Model config, used to detect the expert-parallel fused MoE kernel.
      When None, the per-shard interleaved layout is used.
  """
  is_vllm_rpa = config is None or config.attention in _VLLM_FUSED_MOE_ATTENTION

  def _has_pair(node, k0, k1):
    return k0 in node and k1 in node and not isinstance(node[k0], dict) and not isinstance(node[k1], dict)

  def _is_fusion_site(node):
    """A ckpt-side dict holding wi_0/wi_1 and/or wi_0_scale/wi_1_scale leaf siblings."""
    return isinstance(node, dict) and (_has_pair(node, "wi_0", "wi_1") or _has_pair(node, "wi_0_scale", "wi_1_scale"))

  def _key_str(key):
    if hasattr(key, "key"):
      return key.key
    if hasattr(key, "attr"):
      return key.attr
    if hasattr(key, "name"):
      return key.name
    return key

  def _lookup_model(path):
    node = model_arrays_tree
    for key in path:
      name = _key_str(key)
      if isinstance(node, dict) and name in node:
        node = node[name]
      else:
        return None
    return node

  def _fuse_pair(arr_0, arr_1, target_model, *, is_scale: bool = False):
    if is_scale and target_model.ndim < 3:
      raise ValueError(
          f"Cannot fuse separate wi_0_scale/wi_1_scale into {target_model.ndim}D per-expert wi_scale of shape "
          f"{target_model.shape}; use block-wise FP8 scales (weight_block_size) or prefuse_moe_weights=False."
      )
    if target_model.shape[-1] % 2 != 0:
      raise ValueError(f"Fused MoE target axis must be even, got shape {target_model.shape}.")
    axis = target_model.ndim - 1

    # Determine the number of shards (TP degree) along the concatenated axis
    n_shards = 1
    use_ep = False
    target_sharding = getattr(target_model, "sharding", None)
    if is_vllm_rpa and isinstance(target_sharding, jax.sharding.NamedSharding):
      spec = target_sharding.spec
      partition = spec[axis] if axis < len(spec) else None
      n_shards = _partition_size(partition, target_sharding.mesh)
      use_ep = _fused_moe_kernel_uses_ep(config, target_sharding.mesh)

    # Target size for a single half (wi_0/wi_1 or wi_0_scale/wi_1_scale) AFTER padding
    target_half_dim = target_model.shape[-1] // 2

    # Expert-parallel kernel: [gate | up] instead of the per-shard interleave below.
    if use_ep:
      return _fuse_moe_halves_concatenated(arr_0, arr_1, target_model, n_shards)

    # Apply per-shard padding and chunking, then concatenate along inner chunk dim to interleave shards.
    padded_chunked_0 = _pad_moe_half_per_shard(arr_0, target_half_dim, n_shards)
    padded_chunked_1 = _pad_moe_half_per_shard(arr_1, target_half_dim, n_shards)
    fused_interleaved = jnp.concatenate([padded_chunked_0, padded_chunked_1], axis=-1)
    return fused_interleaved.reshape(*target_model.shape)

  def _maybe_fuse(path, ckpt_node):
    if not _is_fusion_site(ckpt_node):
      return ckpt_node
    model_node = _lookup_model(path)
    if not isinstance(model_node, dict):
      return ckpt_node

    drop_keys = set()
    fused_entries = {}
    if _has_pair(ckpt_node, "wi_0", "wi_1") and "wi" in model_node:
      drop_keys.update(("wi_0", "wi_1"))
      fused_entries["wi"] = _fuse_pair(ckpt_node["wi_0"], ckpt_node["wi_1"], model_node["wi"])
    if _has_pair(ckpt_node, "wi_0_scale", "wi_1_scale") and "wi_scale" in model_node:
      drop_keys.update(("wi_0_scale", "wi_1_scale"))
      fused_entries["wi_scale"] = _fuse_pair(
          ckpt_node["wi_0_scale"], ckpt_node["wi_1_scale"], model_node["wi_scale"], is_scale=True
      )
    if not fused_entries:
      return ckpt_node

    new_node = {k: v for k, v in ckpt_node.items() if k not in drop_keys}
    new_node.update(fused_entries)
    return new_node

  return jax.tree_util.tree_map_with_path(_maybe_fuse, ckpt_tree, is_leaf=_is_fusion_site)


def _stored_shape_evenly_shardable(restore_arg, stored_shape):
  """Whether the restore_arg's NamedSharding evenly partitions the stored shape.

  When True, we can load the checkpoint with the model's logical sharding intact
  (each device receives only its local slice), avoiding the multi-GB replicated
  fanout that fully-replicated loading produces for large MoE weights.
  """
  restore_sharding = restore_arg.sharding
  if not isinstance(restore_sharding, jax.sharding.NamedSharding):
    return False
  spec = restore_sharding.spec
  for axis_idx, dim in enumerate(stored_shape):
    partition = spec[axis_idx] if axis_idx < len(spec) else None
    if dim % _partition_size(partition, restore_sharding.mesh) != 0:
      return False
  return True


def _fix_restore_args_for_shape_mismatch(restore_args, stored_metadata_tree, mesh):
  """Adjust restore_args for arrays whose checkpoint shape differs from the model shape.

  When the model is initialized with padded shapes (e.g. KV heads padded to match
  TP size, or MoE MLP dim padded for the GMM_v2 kernel) but the checkpoint was
  saved with smaller shapes, Orbax will reject the restore because the provided
  ``global_shape`` is incompatible with the stored shape.

  Two cases:

  1. **Stored shape divides evenly across the model's NamedSharding** (typical
     for MoE MLP-dim padding: stored 768 / TP=4 = 192). Keep the model's
     sharding and pass the stored shape so Orbax loads each device's local
     slice directly — no replicated fanout.
     ``_align_checkpoint_to_model_shapes`` then pads each local shard.

  2. **Stored shape doesn't divide evenly** (typical for KV-head padding:
     stored 2 KV heads / TP=8 = 0.25). Fall back to fully-replicated loading
     and let alignment expand-then-reshard. This matches the original behavior
     and is required for correctness when sharded loading is impossible.

  Uses tree_map_with_path so each ArrayRestoreArgs is looked up by path in the
  metadata dict — avoids ordering/count mismatches from flattening two trees with
  different pytree node types (e.g. nnx.State vs plain dict) independently.
  """
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

  def _key_str(key):
    """Extract string name from a JAX path key (DictKey, GetAttrKey, etc.)."""
    if hasattr(key, "key"):
      return str(key.key)
    if hasattr(key, "attr"):
      return str(key.attr)
    if hasattr(key, "name"):
      return str(key.name)
    return str(key)

  def _lookup_stored_meta(path):
    """Navigate stored_metadata_tree using path keys from the restore_args tree."""
    # Try the clean name (e.g. `qvalue`) first, then fall back to `str(key)`
    # (e.g. `.qvalue`) — orbax may use either form for GetAttrKey. SequenceKey
    # indexes into lists/tuples (e.g. QTensor.scale is `list[ArrayMetadata]`).
    node = stored_metadata_tree
    for key in path:
      if isinstance(key, jax.tree_util.SequenceKey):
        if isinstance(node, (list, tuple)) and 0 <= key.idx < len(node):
          node = node[key.idx]
          continue
        return None
      if not isinstance(node, dict):
        return None
      name = _key_str(key)
      if name in node:
        node = node[name]
        continue
      raw = str(key)
      if raw in node:
        node = node[raw]
        continue
      return None
    return node

  mismatched_paths_sharded = []
  mismatched_paths_replicated = []
  rank_mismatched_paths = []
  missing_paths = []  # paths in model that are absent from the checkpoint tree
  found_array_count = [0]

  def _fix_one(path, restore_arg):
    if not isinstance(restore_arg, ocp.ArrayRestoreArgs):
      return restore_arg
    stored_meta = _lookup_stored_meta(path)
    if stored_meta is None:
      missing_paths.append(f"  {'.'.join(_key_str(k) for k in path)}")
      return restore_arg
    if _is_orbax_array_metadata(stored_meta):
      stored_shape = tuple(stored_meta.shape)
      if restore_arg.global_shape is not None and restore_arg.global_shape != stored_shape:
        # Check for scanned vs unscanned rank mismatch
        if len(stored_shape) != len(restore_arg.global_shape):
          rank_mismatched_paths.append(
              f"  {'.'.join(_key_str(k) for k in path)}: "
              f"checkpoint shape {stored_shape} (rank {len(stored_shape)}) "
              f"vs model shape {restore_arg.global_shape} (rank {len(restore_arg.global_shape)})"
          )
        else:
          # Handle the shape mismatch logic for padding/sharding
          found_array_count[0] += 1
          path_str = f"  {'.'.join(_key_str(k) for k in path)}: stored={stored_shape} -> model={restore_arg.global_shape}"
          if _stored_shape_evenly_shardable(restore_arg, stored_shape):
            mismatched_paths_sharded.append(path_str)
            return dataclasses.replace(restore_arg, global_shape=stored_shape, shape=stored_shape)

          mismatched_paths_replicated.append(path_str)
          # Pass the stored shape: `ocp.args.PyTreeRestore` fills a None `global_shape` from the padded target.
          return dataclasses.replace(
              restore_arg, global_shape=stored_shape, shape=stored_shape, sharding=replicated, mesh=None, mesh_axes=None
          )
      else:
        found_array_count[0] += 1
    return restore_arg

  fixed = jax.tree_util.tree_map_with_path(_fix_one, restore_args, is_leaf=lambda x: isinstance(x, ocp.ArrayRestoreArgs))

  if rank_mismatched_paths:
    sample = "\n".join(rank_mismatched_paths[:5])
    more = f"\n  ... and {len(rank_mismatched_paths) - 5} more" if len(rank_mismatched_paths) > 5 else ""
    raise ValueError(f"Checkpoint rank mismatches detected ({len(rank_mismatched_paths)}" f" arrays):\n{sample}{more}")

  # Detect structural mismatch (e.g. scanned checkpoint loaded into unscanned model).
  # In that case the checkpoint tree has "layers" (all layers stacked) but the model
  # expects "layers_0", "layers_1", etc., so _lookup_stored_meta returns None for every
  # layer parameter and nearly all paths end up in missing_paths.
  total_arrays = found_array_count[0] + len(rank_mismatched_paths) + len(missing_paths)
  if total_arrays > 0 and len(missing_paths) / total_arrays > 0.8:
    sample = "\n".join(missing_paths[:5])
    more = f"\n  ... and {len(missing_paths) - 5} more" if len(missing_paths) > 5 else ""
    raise ValueError(
        f"Checkpoint structure mismatch: {len(missing_paths)} of {total_arrays}"
        " model parameter paths were not found in the checkpoint.\nExample"
        f" missing paths:\n{sample}{more}"
    )

  if mismatched_paths_sharded:
    max_logging.log(
        f"Checkpoint shape mismatches ({len(mismatched_paths_sharded)} arrays): loading sharded at "
        "stored shape and padding each local shard after restore.\n" + "\n".join(mismatched_paths_sharded)
    )
  if mismatched_paths_replicated:
    max_logging.log(
        f"Checkpoint shape mismatches ({len(mismatched_paths_replicated)} arrays): loading with replicated "
        "sharding (stored shape not evenly partitionable across mesh) and expanding after restore.\n"
        + "\n".join(mismatched_paths_replicated)
    )
  return fixed


@overload
def from_config(
    config: pyconfig.HyperParameters,
    devices: Sequence[jax.Device] | None = None,
    mesh: Mesh | None = None,
    *,
    model_mode: str = MODEL_MODE_TRAIN,
    rngs: None = None,
    quant_mode_str: str = "train",
) -> nnx_wrappers.ToLinen:
  ...


@overload
def from_config(
    config: pyconfig.HyperParameters,
    devices: Sequence[jax.Device] | None = None,
    mesh: Mesh | None = None,
    *,
    model_mode: str = MODEL_MODE_TRAIN,
    rngs: nnx.Rngs,
    quant_mode_str: str = "train",
) -> models.Transformer:
  ...


def from_config(
    config: pyconfig.HyperParameters,
    devices: Sequence[jax.Device] | None = None,
    mesh: Mesh | None = None,
    *,
    model_mode: str = MODEL_MODE_TRAIN,
    rngs: nnx.Rngs | None = None,
    quant_mode_str: str = "train",
) -> nnx_wrappers.ToLinen | models.Transformer:
  """Load a pretrained MaxText model from checkpoint.

  With `rngs` this returns the NNX `Transformer`. Without it, it returns the
  Linen-wrapped model from `models.transformer_as_linen`, which is deprecated.

  `quant_mode_str` is one of "train", "convert", "serve" — controls the AQT
  quantization mode at model construction time. NNX layers freeze their
  param shape on `quant_mode_str` (e.g. SERVE skips the full-precision kernel),
  so callers loading a pre-quantized checkpoint must pass `"serve"`.
  """
  if mesh is None:
    mesh = maxtext_utils.get_mesh_from_config(config, devices)
  model = create_model(config, mesh, model_mode=model_mode, rngs=rngs, quant_mode_str=quant_mode_str)

  # Return only the model
  return model


def get_transformer_model(config, mesh, quant, model_mode: str = MODEL_MODE_TRAIN, rngs: nnx.Rngs | None = None):
  """Returns the transformer model based on the configuration."""
  if rngs is not None and lineage_adapter.is_native(config):
    return lineage_adapter.LineageTransformer(config, mesh, quant=quant, rngs=rngs, model_mode=model_mode)
  if rngs is not None:
    return models.Transformer(config, mesh, quant=quant, rngs=rngs, model_mode=model_mode)
  else:
    return models.transformer_as_linen(config, mesh, quant=quant, model_mode=model_mode)


def create_model(
    config, mesh, model_mode: str = MODEL_MODE_TRAIN, rngs: nnx.Rngs | None = None, *, quant_mode_str: str = "train"
):
  """Instantiates and returns the model object, sharded across the mesh."""
  if config.use_m3_model:
    from maxtext.m3 import models as m3_models  # pylint: disable=import-outside-toplevel
    from maxtext.m3.infra import offload as m3_offload  # pylint: disable=import-outside-toplevel
    from maxtext.m3.infra import pipeline as m3_pipeline  # pylint: disable=import-outside-toplevel
    from maxtext.m3.infra import remat as m3_remat  # pylint: disable=import-outside-toplevel
    from maxtext.m3.infra import scan as m3_scan  # pylint: disable=import-outside-toplevel
    from maxtext.m3.infra.named_scopes import add_named_scopes  # pylint: disable=import-outside-toplevel

    m3_models.validate_attention_config(config, mesh=mesh)
    m3_models.validate_model_moe_config(config, mesh=mesh)
    with m3_models.enter_mesh_scope(
        mesh if jax.sharding.get_abstract_mesh().empty else None,
        shard_mode=getattr(config, "shard_mode", "auto"),
    ):
      model = m3_models.create_model(config, mesh, rngs=rngs, quant_mode_str=quant_mode_str)
      model = m3_pipeline.maybe_apply_pipeline(model, config, mesh, sharding=getattr(model, "sharding", None))
      model = m3_scan.maybe_apply_scan(model, config)
      model = m3_remat.maybe_apply_remat(model, config, model_mode=model_mode)
      if model_mode == MODEL_MODE_TRAIN:
        m3_remat.check_model_tags(model, config, mesh=mesh)
      if getattr(config, "quantization", "") and m3_models.ambient_mesh_is_explicit():
        raise ValueError(
            "quantization is not supported with shard_mode='explicit' yet: qwix drops out_sharding on quantized "
            "matmuls. Use shard_mode='auto'."
        )
      model = quantizations.maybe_quantize_model(model, config)
      model = add_named_scopes(model)
      if model_mode == MODEL_MODE_TRAIN:
        model = m3_offload.maybe_offload_parameters(model, config)
    return model

  # Model definition
  quant = quantizations.configure_quantization(config, quant_mode_str=quant_mode_str)
  model = get_transformer_model(config, mesh, quant, model_mode=model_mode, rngs=rngs)
  model = quantizations.maybe_quantize_model(model, config)
  return model


def get_nnx_create_model_fn(
    config, mesh=None, devices=None, model_mode=MODEL_MODE_TRAIN, rng_key=None, *, quant_mode_str: str = "train"
) -> Callable:

  def _create_model():
    rngs = maxtext_utils_nnx.create_nnx_rngs(config, model_mode=model_mode, rng_key=rng_key)
    return from_config(config, devices, mesh, rngs=rngs, model_mode=model_mode, quant_mode_str=quant_mode_str)

  return _create_model


_apply_m3_default_named_sharding = sharding.apply_m3_default_named_sharding


def create_nnx_abstract_model(
    config, mesh=None, devices=None, model_mode=MODEL_MODE_TRAIN, rng_key=None, *, quant_mode_str: str = "train"
) -> tuple[Callable, nnx.Module]:
  """Creates an abstract NNX model.

  `quant_mode_str` is forwarded to model construction so AQT layers freeze
  the right param shape (e.g. SERVE skips the full-precision kernel).

  Returns:
    A tuple containing (create_model_fn, abstract_model):
      create_model_fn: A zero-argument callable that produces a new model instance.
      abstract_model: The stateful NNX model instance in an abstract state.
  """

  with logical_axis_rules(config.logical_axis_rules):
    # Resolve `mesh` up front when none was passed so `m3.models.create_model`
    # has a mesh to enter for parameter placement during `nnx.eval_shape`.
    if getattr(config, "use_m3_model", False) and mesh is None:
      mesh = maxtext_utils.get_mesh_from_config(config, devices)
    _create_model = get_nnx_create_model_fn(config, mesh, devices, model_mode, rng_key, quant_mode_str=quant_mode_str)
    # Use nnx.eval_shape + our scan-axis-aware sharding helper instead of
    # nnx.get_abstract_model, which uses get_var_pspec internally and ignores
    # param_scan_axis / nnx.PARTITION_NAME metadata set by _create_scanned_layers,
    # causing the stacked layers axis to be missing from the PartitionSpec.
    # Wrapping in `jax.set_mesh(mesh)` trips Flax 0.12.6's `_to_variable` for
    # serve-mode AQT variables (NamedSharding with `spec=None` rejected under
    # AbstractMesh), and wrapping in `use_abstract_mesh` runs post-construction
    # Qwix forward-pass tracing under `AbstractMesh`'s default `Explicit` axes.
    # `m3_models.create_model` enters `mesh.abstract_mesh` for construction
    # alone, and sharding is resolved afterwards via the helper below.
    abs_model = nnx.eval_shape(_create_model)
    if mesh is None:
      mesh = abs_model.mesh
    graphdef, abs_var_state = nnx.split(abs_model)
    named_sharding_state = sharding.nnx_construct_named_sharding(abs_var_state, mesh)
    if getattr(config, "use_m3_model", False) and mesh is not None and getattr(mesh, "size", 1) > 1:
      named_sharding_state = _apply_m3_default_named_sharding(abs_var_state, named_sharding_state, mesh)
    if bool(getattr(config, "selective_host_offload", False)):
      from maxtext.m3.infra import offload as m3_offload  # pylint: disable=import-outside-toplevel

      named_sharding_state = m3_offload.apply_selective_memory_kind_to_shardings(abs_var_state, named_sharding_state)
    abstract_state = jax.tree.map(
        lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s),
        abs_var_state,
        named_sharding_state,
    )
    return _create_model, nnx.merge(graphdef, abstract_state)


def setup_configs_and_devices(
    argv: list[str] | None = None,
    kwargs: dict | None = None,
    *,
    config_class: type[Any],
    **extra_kwargs,
):
  """Setup device allocation and configs for training and inference.
  This API is particularly useful for Reinforcement Learning where we might split the available
  devices into separate mesh for trainer and sampler
  """
  if argv is None:
    argv = [""]

  combined_kwargs = dict(kwargs) if kwargs else {}
  combined_kwargs.update(extra_kwargs)
  config = pyconfig.initialize_pydantic(argv, config_class=config_class, **combined_kwargs)
  devices = jax.devices()
  if config.num_trainer_slices == -1 and config.num_samplers_slices == -1:
    max_logging.log("Running on a single slice")
    num_vms = len(devices) // config.chips_per_vm
    trainer_devices = devices
    sampler_devices = devices
    if num_vms >= 2 and config.use_pathways:
      # Multiple hosts with Pathways - potentially split devices for trainer and sampler
      # based on trainer_devices_fraction and sampler_devices_fraction
      max_logging.log(f"{num_vms} VMs detected, allocating trainer and sampler devices, and using Pathways.")
      num_devices = len(devices)
      num_trainer_devices = int(num_devices * config.trainer_devices_fraction)
      num_sampler_devices = int(num_devices * config.sampler_devices_fraction)
      trainer_devices = devices[:num_trainer_devices]
      sampler_devices = devices[num_devices - num_sampler_devices :]
      if config.trainer_devices_fraction != 1.0:
        max_logging.log(f"Using first {len(trainer_devices)} devices as Trainer devices")
      if config.sampler_devices_fraction != 1.0:
        max_logging.log(f"Using last {len(sampler_devices)} devices as Sampler devices")
    trainer_config = config
    sampler_config = config
  elif config.num_trainer_slices > 0 and config.num_samplers_slices > 0:
    max_logging.log("Running with Multislice")
    devices_by_slice = collections.defaultdict(list)
    for d in devices:
      devices_by_slice[d.slice_index].append(d)
    slice_indices = sorted(devices_by_slice.keys())

    if len(slice_indices) < config.num_trainer_slices + config.num_samplers_slices:
      raise ValueError("Not enough slices for trainer and samplers")

    trainer_devices = []
    for i in range(config.num_trainer_slices):
      trainer_devices.extend(devices_by_slice[slice_indices[i]])

    sampler_devices = []
    for i in range(config.num_trainer_slices, config.num_trainer_slices + config.num_samplers_slices):
      sampler_devices.extend(devices_by_slice[slice_indices[i]])

    trainer_devices_per_slice = len(trainer_devices) // config.num_trainer_slices
    trainer_fsdp = trainer_devices_per_slice
    tp = config.ici_tensor_parallelism
    if tp > 1:
      if trainer_devices_per_slice % tp != 0:
        raise ValueError(
            f"trainer_devices_per_slice ({trainer_devices_per_slice}) must be divisible by tensor parallelism ({tp})"
        )
      if config.ici_fsdp_parallelism != -1 and config.ici_fsdp_parallelism * tp != trainer_devices_per_slice:
        raise ValueError(
            f"ici_fsdp_parallelism ({config.ici_fsdp_parallelism}) * ici_tensor_parallelism ({tp}) must equal "
            f"devices_per_slice ({trainer_devices_per_slice})"
        )
      trainer_fsdp = trainer_devices_per_slice // tp

    trainer_kwargs = dict(combined_kwargs)
    trainer_kwargs.update(
        {
            "num_slices": config.num_trainer_slices,
            "ici_fsdp_parallelism": trainer_fsdp,
            "ici_tensor_parallelism": tp,
            "dcn_data_parallelism": config.num_trainer_slices,
        }
    )

    sampler_kwargs = dict(combined_kwargs)
    sampler_kwargs.update(
        {
            "num_slices": config.num_samplers_slices,
            "ici_fsdp_parallelism": len(sampler_devices) // config.num_samplers_slices,
            "ici_tensor_parallelism": -1,
            "dcn_data_parallelism": config.num_samplers_slices,
        }
    )

    trainer_config = pyconfig.initialize_pydantic(argv, config_class=config_class, **trainer_kwargs)
    sampler_config = pyconfig.initialize_pydantic(argv, config_class=config_class, **sampler_kwargs)

  else:
    raise ValueError("num_trainer_slices and num_samplers_slices should be both -1 or positive")

  return trainer_config, sampler_config, trainer_devices, sampler_devices


def get_rollout_kwargs_for_parallelism(sampler_config, num_sampler_devices):
  """Get rollout kwargs for vLLM rollout when using data parallelism."""
  dp = sampler_config.rollout_data_parallelism
  tp = sampler_config.rollout_tensor_parallelism
  ep = sampler_config.rollout_expert_parallelism

  # -1 means "auto-derive from the other two". At most one can be -1.
  num_auto = sum(1 for x in [tp, dp, ep] if x == -1)
  if num_auto > 1:
    raise ValueError(
        "At most one of rollout_tensor_parallelism, rollout_data_parallelism, "
        "rollout_expert_parallelism can be -1 (auto-derived).\n"
        f"Currently resolved values:\n"
        f"  - rollout_tensor_parallelism = {tp}\n"
        f"  - rollout_data_parallelism = {dp}\n"
        f"  - rollout_expert_parallelism = {ep}\n\n"
        "To fix this, you must explicitly define at least two of these parameters in your command line arguments.\n"
        "For example, try adding 'rollout_tensor_parallelism=4' to your command."
    )

  if dp == -1:
    if num_sampler_devices % (tp * ep) != 0:
      raise ValueError(
          f"num_sampler_devices({num_sampler_devices}) must be divisible by "
          f"rollout_tensor_parallelism({tp}) * rollout_expert_parallelism({ep}) "
          f"when rollout_data_parallelism is -1."
      )
    dp = num_sampler_devices // tp // ep
  elif tp == -1:
    if num_sampler_devices % (dp * ep) != 0:
      raise ValueError(
          f"num_sampler_devices({num_sampler_devices}) must be divisible by "
          f"rollout_data_parallelism({dp}) * rollout_expert_parallelism({ep}) "
          f"when rollout_tensor_parallelism is -1."
      )
    tp = num_sampler_devices // dp // ep
  elif ep == -1:
    if num_sampler_devices % (tp * dp) != 0:
      raise ValueError(
          f"num_sampler_devices({num_sampler_devices}) must be divisible by "
          f"rollout_tensor_parallelism({tp}) * rollout_data_parallelism({dp}) "
          f"when rollout_expert_parallelism is -1."
      )
    ep = num_sampler_devices // tp // dp
  elif tp * dp * ep != num_sampler_devices:
    raise ValueError(
        f"rollout_tensor_parallelism({tp}) * "
        f"rollout_data_parallelism({dp}) * "
        f"rollout_expert_parallelism({ep}) "
        f"!= len(sampler_devices)({num_sampler_devices})"
    )

  rollout_kwargs = {}
  rollout_kwargs["tensor_parallel_size"] = tp
  rollout_kwargs["data_parallel_size"] = dp
  rollout_kwargs["expert_parallel_size"] = ep

  return rollout_kwargs


def create_models_and_meshes(trainer_config, sampler_config, trainer_devices, sampler_devices, tokenizer_pad_id=None):
  """Create reference and actor models and their respective meshes.
  This API is particularly useful for Reinforcement Learning (RL) where we need 2 models (wrapped in TunixMaxTextAdapter
  so that they are compatible with default Tunix APIs) and meshes for reference, actor and rollout (which can be disjoint
  in case of disaggreggated RL training).

  `tokenizer_pad_id`: optional pad token id. When provided, plumbs through to
  TunixMaxTextAdapter so it can synthesize segment_ids that mask pad positions
  from attention (otherwise trainer attends to pad tokens, corrupting log-probs).
  """
  max_logging.log("Creating reference model and also meshes for reference and rollout")
  reference_model, reference_mesh = from_pretrained(
      trainer_config,
      devices=trainer_devices,
      wrap_with_tunix_adapter=True,
      tokenizer_pad_id=tokenizer_pad_id,
  )
  devices_array = maxtext_utils.create_device_mesh(sampler_config, sampler_devices)
  rollout_mesh = Mesh(devices_array, sampler_config.mesh_axes)

  if trainer_config.load_checkpoint_only_once:
    max_logging.log("Creating policy model by copying reference model instead of restoring from checkpoint again.")
    with reference_mesh:
      actor_base_model = nnx.clone(reference_model.base)
      use_no_op_mappings = "maxtext_config" in trainer_config.vllm_additional_config
      # TunixMaxTextAdapter wraps MaxText models to be compatible with Tunix's default APIs
      # The weight mappings for vllm (which is interfaced to from MaxText via Tunix) are model specific.
      # The mappings are defined inside src/maxtext/integration/tunix/weight_mapping
      actor_model = TunixMaxTextAdapter(
          base_model=actor_base_model,
          use_no_op_mappings=use_no_op_mappings,
          pad_id=tokenizer_pad_id,
      )
      actor_model.config = None  # pyrefly: ignore[missing-attribute]
    actor_mesh = reference_mesh
  else:
    max_logging.log("Creating policy model with same config as reference model on trainer mesh")
    actor_model, actor_mesh = from_pretrained(
        trainer_config,
        devices=trainer_devices,
        wrap_with_tunix_adapter=True,
        tokenizer_pad_id=tokenizer_pad_id,
    )

  return reference_model, reference_mesh, actor_model, actor_mesh, rollout_mesh


def verify_and_sync_scan_layers(config):
  """Verify and sync scan_layers based on checkpoint metadata."""
  # A safetensors_dynamic source has no Orbax metadata, and reading it from an hf:// path would call the
  # HF API from every host.
  if not config.load_parameters_path or config.source_checkpoint_layout == "safetensors_dynamic":
    return config

  custom_metadata = checkpointing.load_checkpoint_metadata(config.load_parameters_path)
  saved_scan_layers = custom_metadata.get("scan_layers")
  if not isinstance(saved_scan_layers, bool):
    return config

  if saved_scan_layers == config.scan_layers:
    return config

  # Extract the Pydantic config (or use direct config if already a Pydantic model)
  pydantic_config = getattr(config, "_pydantic_config", config)
  model_fields_set = getattr(pydantic_config, "model_fields_set", None)

  # If model metadata tracking isn't supported, fall back to matching check (True)
  is_explicit = "scan_layers" in model_fields_set if model_fields_set is not None else True

  if is_explicit:
    if saved_scan_layers != config.scan_layers:
      raise ValueError(
          f"Configuration mismatch: Your run specifies scan_layers={config.scan_layers}, "
          f"but the checkpoint was saved with scan_layers={saved_scan_layers}."
      )
  else:
    max_logging.log(f"Setting scan_layers={saved_scan_layers} loaded from checkpoint metadata.")
    # pyrefly: ignore[missing-attribute]
    new_pydantic_config = pydantic_config.model_copy(update={"scan_layers": saved_scan_layers})
    # Wrap back in HyperParameters if the original config was wrapped
    if getattr(config, "_pydantic_config", None) is not None:
      config = pyconfig.HyperParameters(new_pydantic_config)
    else:
      config = new_pydantic_config

  return config


def _free_device_memory(sharded_state):
  """Frees the device memory of the model's initial weights, to make room for the loaded ones.

  Skips transient runtime variables (RngState, Cache, Intermediate, BatchStat), which hold runtime state that
  is not in the checkpoint and must stay valid after the load. Also skips custom layers (`custom_linear`, e.g.
  a newly attached vision projector), which no checkpoint holds and which keep their random init.
  """

  def _free(path, node):
    is_custom = any("custom_linear" in str(getattr(p, "key", p)) for p in path)
    if (
        isinstance(node, nnx.Variable)
        and not isinstance(node, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat))
        and not is_custom
    ):
      inner = node.get_value() if hasattr(node, "get_value") else node[...]
      # AQT serve-mode `qrhs.frozen` wraps a QTensor (composite pytree) rather
      # than a single jax.Array. Walking via tree_leaves frees the qvalue/scale
      # arrays too; the single-leaf case is a 1-element tree.
      for leaf in jax.tree_util.tree_leaves(inner):
        if isinstance(leaf, jax.Array) and not leaf.is_deleted():
          leaf.delete()
    elif isinstance(node, jax.Array) and not node.is_deleted() and not is_custom:
      node.delete()

    return node

  jax.tree_util.tree_map_with_path(_free, sharded_state, is_leaf=lambda n: isinstance(n, nnx.Variable))


def _load_safetensors_dynamic(model, sharded_state, config):
  """Loads HF safetensors into `model` with the on-the-fly converter (`source_checkpoint_layout=safetensors_dynamic`).

  Uses the same loader as training (`checkpointing.load_state_if_possible`). The model's initial weights are
  freed first, as the Orbax path does, so only the loaded copy is held on device.
  """
  param_state = sharded_state.filter(
      lambda path, var: not isinstance(var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat))
  )
  abstract_state = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), param_state)
  _free_device_memory(sharded_state)
  _, restored_state = checkpointing.load_state_if_possible(
      None,
      None,
      config.load_parameters_path,
      "",
      config.checkpoint_storage_concurrent_gb,
      abstract_state,
      source_checkpoint_layout="safetensors_dynamic",
      maxtext_config=config,
  )
  # The loader returns the leaves it has no HF weights for (a custom vision projector) unmaterialized. The
  # model keeps their initial values.
  nnx.update(model, restored_state.filter(lambda path, var: not isinstance(var.get_value(), jax.ShapeDtypeStruct)))


_PATHWAYS_REGISTRY_LOCK = threading.Lock()
_PATHWAYS_PERSISTENCE_ARRAY_HANDLER_NAMES = frozenset(
    {
        "CloudPathwaysArrayHandler",
        "PathwaysPersistenceArrayHandler",
    }
)


def _snapshot_global_type_handlers() -> list[tuple[Any, Any]]:
  """Returns a snapshot of all handlers in Orbax's global type registry."""
  handlers = []
  for handler_type in ocp.type_handlers.supported_types():
    handlers.append(
        (handler_type, ocp.type_handlers.get_type_handler(handler_type)),
    )
  return handlers


def _is_pathways_backend() -> bool:
  """Returns whether any JAX device runs on a Pathways client or runtime."""
  clients = [getattr(device, "client", None) for device in jax.devices()]
  return any(hasattr(client, "pathways") or getattr(client, "runtime_type", None) == "pathways" for client in clients)


def _create_pathways_registry(
    config: Any,
    *,
    use_ocdbt: bool | None = None,
    use_zarr3: bool | None = None,
) -> ocp.type_handlers.TypeHandlerRegistry | None:
  """Builds a scoped Pathways TypeHandlerRegistry that restores on the workers.

  Colocated Python (`colocated_python_checkpointing`) reads OCDBT, Zarr3 and
  plain Zarr v2 checkpoints. Pathways persistence only reads plain Zarr v2.

  Args:
    config: MaxText configuration containing checkpoint storage flags.
    use_ocdbt: Effective OCDBT setting for the checkpoint being restored, or
      ``None`` to fall back to ``config.checkpoint_storage_use_ocdbt``.
    use_zarr3: Effective Zarr3 setting for the checkpoint being restored, or
      ``None`` to fall back to ``config.checkpoint_storage_use_zarr3``.

  Returns:
    A checkpointer-scoped ``TypeHandlerRegistry`` configured with Pathways
    handlers, or ``None`` when the checkpoint is OCDBT or Zarr3 and colocated
    Python is off, when no Pathways client/runtime is active, or when Pathways
    handler registration fails.
  """
  effective_use_ocdbt = config.checkpoint_storage_use_ocdbt if use_ocdbt is None else use_ocdbt
  effective_use_zarr3 = config.checkpoint_storage_use_zarr3 if use_zarr3 is None else use_zarr3
  use_colocated = getattr(config, "colocated_python_checkpointing", False)
  if (effective_use_ocdbt or effective_use_zarr3) and not use_colocated:
    return None
  if not _is_pathways_backend():
    return None
  with _PATHWAYS_REGISTRY_LOCK:
    previous_handlers = _snapshot_global_type_handlers()
    try:
      checkpointing_impl = ocp.pathways.CheckpointingImpl.from_options(
          use_colocated_python=use_colocated,
          use_persistence_array_handler=True,
      )
      # Keep `use_single_replica_array_handler=False`: `from_pretrained` builds
      # `ArrayRestoreArgs` via `construct_restore_args`, whereas
      # `SingleReplicaArrayHandler` requires `SingleReplicaArrayRestoreArgs`.
      ocp.pathways.register_type_handlers(
          use_single_replica_array_handler=False,
          checkpointing_impl=checkpointing_impl,
      )
      pathways_handlers = _snapshot_global_type_handlers()
      return ocp.type_handlers.create_type_handler_registry(*pathways_handlers)
    except (ImportError, NotImplementedError, ValueError, RuntimeError) as exc:
      max_logging.log(
          f"Falling back to default Orbax array handler on Pathways: {exc}",
      )
      return None
    finally:
      for handler_type, handler in previous_handlers:
        ocp.type_handlers.register_type_handler(
            handler_type,
            handler,
            override=True,
        )


def _is_conversion_host(multiprocessing_options: ocp.options.MultiprocessingOptions | None) -> bool:
  """Returns whether this process should run on-the-fly HF->Orbax conversion."""
  if multiprocessing_options is None or multiprocessing_options.active_processes is None:
    return jax.process_index() == 0
  active_processes = multiprocessing_options.active_processes
  if not active_processes:
    raise ValueError("active_processes must be non-empty.")
  primary_host = multiprocessing_options.primary_host
  if primary_host is not None and primary_host not in active_processes:
    raise ValueError(f"primary_host={primary_host} must be in active_processes={sorted(active_processes)}.")
  converter_host = primary_host if primary_host is not None else min(active_processes)
  return ocp.multihost.is_primary_host(converter_host)


def _sync_conversion_processes(multiprocessing_options: ocp.options.MultiprocessingOptions | None) -> None:
  """Waits for all processes participating in on-the-fly conversion to reach the barrier."""
  barrier_name = "from_pretrained_convert_checkpoint"
  if multiprocessing_options is not None and multiprocessing_options.active_processes is not None:
    ocp.multihost.sync_global_processes(
        ocp.multihost.unique_barrier_key(barrier_name, prefix=multiprocessing_options.barrier_sync_key_prefix),
        processes=multiprocessing_options.active_processes,
    )
  else:
    jax.experimental.multihost_utils.sync_global_devices(barrier_name)


def _build_pretrained_restore_type_handler_registry(
    config: Any,
    *,
    use_ocdbt: bool,
    use_zarr3: bool,
) -> ocp.type_handlers.TypeHandlerRegistry | None:
  """Builds a scoped TypeHandlerRegistry for `load_parameters_path`.

  - Colocated Python (`colocated_python_checkpointing=True`) with any format,
    or plain Zarr v2 with Pathways persistence: attaches a scoped Pathways
    registry so TPU workers read shards directly from storage without staging
    through controller host RAM.
  - OCDBT or Zarr3 without colocated Python: Pathways persistence handlers
    (`CloudPathwaysArrayHandler`, `PathwaysPersistenceArrayHandler`) only read
    plain Zarr v2 `.zarray` files and fail on OCDBT/Zarr3. If one is registered
    globally (e.g. via `ENABLE_PATHWAYS_PERSISTENCE=1`), returns a scoped
    registry substituting standard `ArrayHandler` for `jax.Array` without
    mutating the global registry used by training saves. On Pathways this
    restores through the controller, so it logs a warning.

  Args:
    config: MaxText configuration containing checkpoint storage flags.
    use_ocdbt: Effective OCDBT flag detected for `load_parameters_path`.
    use_zarr3: Effective Zarr3 flag detected for `load_parameters_path`.

  Returns:
    A checkpointer-scoped ``TypeHandlerRegistry`` for the detected checkpoint
    format, or ``None`` to use Orbax's global registry unchanged.
  """
  registry = _create_pathways_registry(config, use_ocdbt=use_ocdbt, use_zarr3=use_zarr3)
  if registry is not None or not (use_ocdbt or use_zarr3):
    return registry

  handler_name = type(ocp.type_handlers.get_type_handler(jax.Array)).__name__
  has_persistence_handler = handler_name in _PATHWAYS_PERSISTENCE_ARRAY_HANDLER_NAMES
  if has_persistence_handler or _is_pathways_backend():
    max_logging.warning(
        f"load_parameters_path uses use_ocdbt={use_ocdbt}, use_zarr3={use_zarr3}, which Pathways persistence cannot"
        " read. Restoring it with the standard Orbax ArrayHandler, which reads through the controller: this is slow"
        " and can exhaust controller memory for large models. Set colocated_python_checkpointing=True to restore on"
        " the workers."
    )
  if not has_persistence_handler:
    return None
  handlers = [
      (ty, ocp.type_handlers.ArrayHandler() if ty is jax.Array else handler)
      for ty, handler in _snapshot_global_type_handlers()
  ]
  return ocp.type_handlers.create_type_handler_registry(*handlers)


def _has_pytree_metadata(load_parameters_path: epath.PathLike) -> bool:
  """Returns True if the checkpoint at `load_parameters_path` has a PyTree `_METADATA` file."""
  return (epath.Path(load_parameters_path) / "_METADATA").exists()


def _create_pretrained_restore_checkpointer(
    config: Any,
    *,
    use_ocdbt: bool,
    use_zarr3: bool,
    multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
) -> ocp.Checkpointer:
  """Creates an Orbax checkpointer for `load_parameters_path`."""
  restore_registry = _build_pretrained_restore_type_handler_registry(
      config,
      use_ocdbt=use_ocdbt,
      use_zarr3=use_zarr3,
  )
  handler_kwargs: dict[str, Any] = {
      "restore_concurrent_gb": config.checkpoint_storage_concurrent_gb,
      "save_concurrent_gb": config.checkpoint_storage_concurrent_gb,
      "use_ocdbt": use_ocdbt,
      "use_zarr3": use_zarr3,
  }
  if restore_registry is not None:
    handler_kwargs["type_handler_registry"] = restore_registry
  checkpointer_kwargs: dict[str, Any] = {}
  if multiprocessing_options is not None:
    handler_kwargs["multiprocessing_options"] = multiprocessing_options
    checkpointer_kwargs["multiprocessing_options"] = multiprocessing_options
  return ocp.Checkpointer(ocp.PyTreeCheckpointHandler(**handler_kwargs), **checkpointer_kwargs)


def _resolve_pretrained_restore_checkpointer_and_metadata(
    config: Any,
    *,
    multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
) -> tuple[ocp.Checkpointer, Any]:
  """Resolves an Orbax checkpointer for `load_parameters_path`.

  Training runs with `ENABLE_PATHWAYS_PERSISTENCE=1` set
  `checkpoint_storage_use_ocdbt=False` and `checkpoint_storage_use_zarr3=False`
  for training saves, while the read-only pretrained checkpoint at
  `load_parameters_path` may use OCDBT and/or Zarr3. Detecting OCDBT from
  `manifest.ocdbt` and Zarr3 from `_METADATA` decouples pretrained restore from
  training save settings.

  Args:
    config: MaxText configuration containing `load_parameters_path` and
      checkpoint storage settings.
    multiprocessing_options: Optional Orbax multiprocessing options for
      restoring `load_parameters_path`.

  Returns:
    A ``(checkpointer, metadata)`` tuple configured for the on-disk format of
    ``config.load_parameters_path``.
  """
  ckpt_path = epath.Path(config.load_parameters_path)
  detected_ocdbt = ocp.type_handlers.is_ocdbt_checkpoint(ckpt_path)
  restore_use_ocdbt = detected_ocdbt if isinstance(detected_ocdbt, bool) else config.checkpoint_storage_use_ocdbt
  restore_use_zarr3 = config.checkpoint_storage_use_zarr3
  ckptr = _create_pretrained_restore_checkpointer(
      config,
      use_ocdbt=restore_use_ocdbt,
      use_zarr3=restore_use_zarr3,
      multiprocessing_options=multiprocessing_options,
  )
  metadata = ckptr.metadata(config.load_parameters_path)
  if (
      isinstance(metadata, _OrbaxStepMetadata)
      and metadata.item_metadata is not None
      and not isinstance(metadata.item_metadata, dict)
  ):
    meta_zarr3 = metadata.item_metadata.use_zarr3
    if meta_zarr3 is not None and meta_zarr3 != restore_use_zarr3:
      ckptr = _create_pretrained_restore_checkpointer(
          config,
          use_ocdbt=restore_use_ocdbt,
          use_zarr3=meta_zarr3,
          multiprocessing_options=multiprocessing_options,
      )
  return ckptr, metadata


# Quantized weights that carry a companion `<weight>_scale` leaf in FP8 models.
_FP8_SCALED_WEIGHTS = ("wi", "wi_0", "wi_1", "wo", "kernel")


def _unquantized_ckpt_dtype(target, meta_tree, weight_key):
  """Stored dtype of an unquantized checkpoint weight that the model holds in FP8 with a scale, else None.

  The model holds `weight_key` and `<weight_key>_scale`; the checkpoint holds the weight (or `wi_0`/`wi_1` for a
  fused `wi`) in a non-quantized dtype and no scale. Such a weight restores in its stored dtype, since casting it to
  FP8 without a scale would saturate it, and `_quantize_unquantized_fp8_weights` quantizes it after restore.
  """
  if (
      weight_key not in _FP8_SCALED_WEIGHTS
      or weight_key not in target
      or f"{weight_key}_scale" not in target
      or f"{weight_key}_scale" in meta_tree
  ):
    return None
  # Only FP8 model weights are quantized after restore; other scaled weights (e.g. FP4 MoE experts) keep the plain
  # restore path, which then fails loudly on the missing scale instead of after a full-precision restore.
  tgt_entry = target[weight_key]
  if isinstance(tgt_entry, dict) and "value" in tgt_entry:
    tgt_entry = tgt_entry["value"]
  tgt_dtype = getattr(tgt_entry, "dtype", None) or getattr(getattr(tgt_entry, "value", None), "dtype", None)
  if not is_fp8_dtype(tgt_dtype):
    return None
  ckpt_key = "wi_0" if weight_key == "wi" and "wi" not in meta_tree and "wi_1" in meta_tree else weight_key
  meta_entry = meta_tree.get(ckpt_key)
  if isinstance(meta_entry, dict) and "value" in meta_entry:
    meta_entry = meta_entry["value"]
  stored = getattr(meta_entry, "dtype", None)
  return None if stored is None or is_quantized_weight_dtype(stored) else stored


def _quantize_unquantized_fp8_weights(ckpt_tree, model_arrays_tree, compute_dtype=None, scan_axis=None):
  """Quantizes unquantized checkpoint weights to the model's FP8 dtype and fills their missing `*_scale` leaves.

  Runs after fusion and shape alignment, on every `_FP8_SCALED_WEIGHTS` leaf whose model weight is FP8 and whose
  `<weight>_scale` the model holds but the checkpoint lacks (see `_unquantized_ckpt_dtype`). The scale takes the
  model's scale shape (per-tensor, block-wise or per-channel), so the result is what `dequantize_weight` expects.

  Args:
    ckpt_tree: The restored checkpoint (nested dicts).
    model_arrays_tree: The model's arrays, same structure.
    compute_dtype: The weights are cast to this dtype (`config.dtype`) before quantizing, as the WeightConverter and
      the trainer's FP8 fake quantization do, so all three give the same bytes.
    scan_axis: `param_scan_axis` of a scanned model. A scanned per-tensor scale is `(num_layers,)` while its kernel
      is `(K, num_layers, N)`; it is quantized per layer along this axis.
  """
  if not isinstance(ckpt_tree, dict) or not isinstance(model_arrays_tree, dict):
    return ckpt_tree
  new_node = {}
  for k, v in ckpt_tree.items():
    new_node[k] = (
        _quantize_unquantized_fp8_weights(v, model_arrays_tree[k], compute_dtype, scan_axis) if isinstance(v, dict) else v
    )
  for weight_key in _FP8_SCALED_WEIGHTS:
    scale_key = f"{weight_key}_scale"
    if weight_key not in new_node or scale_key in new_node or scale_key not in model_arrays_tree:
      continue
    w_model, scale_model = model_arrays_tree[weight_key], model_arrays_tree[scale_key]
    w_ckpt = new_node[weight_key]
    if not is_fp8_dtype(w_model.dtype) or is_quantized_weight_dtype(w_ckpt.dtype):
      continue
    w_src = w_ckpt.astype(compute_dtype) if compute_dtype is not None else w_ckpt
    scale_shape = _scanned_per_tensor_scale_shape(w_model.shape, scale_model.shape, scan_axis) or scale_model.shape
    q_w, scale = quantizations.quantize_weight_for_scale(w_src, scale_shape, w_model.dtype, scale_model.dtype)
    new_node[weight_key] = jax.device_put(q_w, w_model.sharding)
    new_node[scale_key] = jax.device_put(scale.reshape(scale_model.shape), scale_model.sharding)
    if isinstance(w_ckpt, jax.Array):
      w_ckpt.delete()  # Free the high-precision copy before quantizing the next weight.
  return new_node


def _scanned_per_tensor_scale_shape(weight_shape, scale_shape, scan_axis):
  """The full-rank scale shape `(1, .., L, .., 1)` of a scanned per-tensor `(L,)` scale, or None for other scales.

  `create_scanned_layers` stacks a per-tensor `()` scale to `(L,)` but the kernel to `(..., L at scan_axis, ...)`;
  `quantize_weight_for_scale` would right-align `(L,)` with the last kernel axis instead.
  """
  # A scanned DenseGeneral kernel has at least 3 axes; unscanned layers never hold a 1D scale.
  if scan_axis is None or len(scale_shape) != 1 or len(weight_shape) < 3 or len(weight_shape) <= scan_axis:
    return None
  if weight_shape[scan_axis] != scale_shape[0]:
    return None
  return (1,) * scan_axis + tuple(scale_shape) + (1,) * (len(weight_shape) - scan_axis - 1)


# pylint: disable=too-many-positional-arguments
def _adjust_target_for_moe_fusion(target, meta_tree, is_nnx, use_value_wrapper=True):
  """Adjusts the model's restore target to the checkpoint layout for Orbax restore.

  Splits fused `wi` / 3D `wi_scale` targets back into `wi_0`/`wi_1` (+ scales). For an FP8 model loading an
  unquantized checkpoint, drops the `*_scale` leaves the checkpoint lacks and restores the weights in their stored
  dtype (see `_unquantized_ckpt_dtype`).
  """
  if not hasattr(target, "items") or not hasattr(meta_tree, "items"):
    return target
  new_target = {}
  for k, v in target.items():
    if k.endswith("_scale") and _unquantized_ckpt_dtype(target, meta_tree, k[: -len("_scale")]) is not None:
      continue  # Populated by `_quantize_unquantized_fp8_weights` after restore.
    unquantized_dtype = _unquantized_ckpt_dtype(target, meta_tree, k)
    if k == "wi" and "wi" not in meta_tree and "wi_0" in meta_tree and "wi_1" in meta_tree:
      arr = v if (not is_nnx or not use_value_wrapper) else v["value"]
      half_dim = arr.shape[-1] // 2
      half_spec = jax.ShapeDtypeStruct(
          shape=arr.shape[:-1] + (half_dim,),
          dtype=arr.dtype if unquantized_dtype is None else unquantized_dtype,
          sharding=arr.sharding,
      )
      if not is_nnx or not use_value_wrapper:
        new_target["wi_0"] = half_spec
        new_target["wi_1"] = half_spec
      else:
        new_target["wi_0"] = {"value": half_spec}
        new_target["wi_1"] = {"value": half_spec}
    elif k == "wi_scale" and "wi_scale" not in meta_tree and "wi_0_scale" in meta_tree and "wi_1_scale" in meta_tree:
      arr = v if (not is_nnx or not use_value_wrapper) else v["value"]
      if arr.ndim < 3:
        raise ValueError(
            f"Cannot split 1D/2D per-expert wi_scale (shape={arr.shape}) into wi_0_scale/wi_1_scale "
            "for prefuse_moe_weights=True."
        )
      half_dim = arr.shape[-1] // 2
      half_spec = jax.ShapeDtypeStruct(shape=arr.shape[:-1] + (half_dim,), dtype=arr.dtype, sharding=arr.sharding)
      if not is_nnx or not use_value_wrapper:
        new_target["wi_0_scale"] = half_spec
        new_target["wi_1_scale"] = half_spec
      else:
        new_target["wi_0_scale"] = {"value": half_spec}
        new_target["wi_1_scale"] = {"value": half_spec}
    elif unquantized_dtype is not None:
      arr = v if (not is_nnx or not use_value_wrapper) else v["value"]
      spec = jax.ShapeDtypeStruct(shape=arr.shape, dtype=unquantized_dtype, sharding=arr.sharding)
      new_target[k] = spec if (not is_nnx or not use_value_wrapper) else {"value": spec}
    else:
      new_target[k] = _adjust_target_for_moe_fusion(
          v,
          meta_tree.get(k, {}),
          is_nnx,
          use_value_wrapper=use_value_wrapper,
      )
  return new_target


def from_pretrained(
    config,
    mesh=None,
    devices=None,
    model_mode=MODEL_MODE_TRAIN,
    rng_key=None,
    wrap_with_tunix_adapter=False,
    tokenizer_pad_id=None,
    *,
    quant_mode_str: str = "train",
    multiprocessing_options: ocp.options.MultiprocessingOptions | None = None,
):
  """Creates a NNX model with sharded parameters, possibly loading from a checkpoint.

  `quant_mode_str` is forwarded to model construction. Pass `"serve"` when
  loading a pre-quantized checkpoint so AQT layers materialize the on-disk
  scale factors instead of full-precision kernels.

  `multiprocessing_options` configures Orbax checkpoint restoration for
  `load_parameters_path` and on-the-fly `convert_checkpoint_if_possible`
  conversion (running conversion on `primary_host` and scoping the barrier to
  `active_processes`). None keeps all-process defaults.
  """
  original_mesh = mesh
  loads_safetensors_dynamic = config.source_checkpoint_layout == "safetensors_dynamic"
  if config.convert_checkpoint_if_possible and not config.load_parameters_path and not loads_safetensors_dynamic:
    if not (epath.Path(config.base_output_directory) / "0" / "items").exists():
      # Try to convert checkpoint on the fly
      hf_access_token = config.hf_access_token or get_token()
      if not hf_access_token:
        raise ValueError(
            "hf_access_token must be provided (or authenticate via"
            " huggingface-cli) when not providing a pre-existing checkpoint"
        )

      # Only one process performs the conversion; other participating processes wait at the barrier below.
      # Otherwise every host would race to download from HF and concurrently write the same
      # GCS checkpoint, wasting work and risking corruption.
      if _is_conversion_host(multiprocessing_options):
        max_logging.warning("Checkpoint path is not provided, converting checkpoint to orbax format for MaxText")

        # This is an empirically derived value. This simulated devices is needed such that orbax creates multiple
        # shards of the checkpoint. Without simulating multiple devices, when running on CPU orbax created a single
        # giant checkpoint file, which could lead to OOM on TPU generations with smaller memory.
        simulated_cpu_devices_count = 16

        # Run the conversion in a completely isolated subprocess so its CPU
        # JAX/XLA requirements do not interfere with the parent's Pathways TPU mesh.
        conversion_env = os.environ.copy()
        conversion_env["JAX_PLATFORMS"] = "cpu"
        # conversion_env["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={simulated_cpu_devices_count}"
        if hf_access_token:
          conversion_env["HF_TOKEN"] = hf_access_token

        to_maxtext_cmd = [
            sys.executable,
            "-m",
            "maxtext.checkpoint_conversion.to_maxtext",
        ] + [
            f"model_name={config.model_name}",
            f"base_output_directory={config.base_output_directory}",
            f"scan_layers={config.scan_layers}",
            "use_multimodal=false",
            "skip_jax_distributed_system=True",
            "--lazy_load_tensors=True",
            f"--simulated_cpu_devices_count={simulated_cpu_devices_count}",
            f"checkpoint_storage_use_ocdbt={config.checkpoint_storage_use_ocdbt}",
            f"checkpoint_storage_use_zarr3={config.checkpoint_storage_use_zarr3}",
        ]

        try:
          subprocess.run(to_maxtext_cmd, env=conversion_env, check=True)
        except subprocess.CalledProcessError as e:
          raise RuntimeError(f"Checkpoint conversion failed with exit code {e.returncode}") from e

      _sync_conversion_processes(multiprocessing_options)
    load_parameters_path = epath.Path(config.base_output_directory) / "0" / "items"
    # Create a copied Pydantic model with the updated values
    pydantic_config = getattr(config, "_pydantic_config", config)
    new_config = pydantic_config.model_copy(  # pyrefly: ignore[missing-attribute]
        update={
            "load_parameters_path": load_parameters_path,
        }
    )
    config = pyconfig.HyperParameters(new_config)

  config = verify_and_sync_scan_layers(config)

  # Compute abstract model and logical-axis specs for downstream checkpoint alignment.
  # We invoke create_nnx_abstract_model once (a lightweight abstract trace with no physical memory cost)
  # both to initialize pure NNX sharded models and to cleanly extract the logical PartitionSpec tree
  # (e.g., axis names like "kv_heads", "mlp_moe") required by _align_checkpoint_to_model_shapes.
  _create_model, abstract_model = create_nnx_abstract_model(
      config, mesh, devices, model_mode, rng_key, quant_mode_str=quant_mode_str
  )
  _, _abs_state_for_specs = nnx.split(abstract_model)
  specs = _logical_partition_specs(_abs_state_for_specs)

  with logical_axis_rules(config.logical_axis_rules):
    model = maxtext_utils_nnx.create_nnx_sharded_model(abstract_model, _create_model, mesh=mesh)
  # TODO: print debug_sharding info

  sharded_state = nnx.state(model)

  if mesh is None:
    mesh = model.mesh  # pyrefly: ignore[missing-attribute]

  with mesh:
    if loads_safetensors_dynamic:
      _load_safetensors_dynamic(model, sharded_state, config)
    elif config.load_parameters_path:
      # Decouple read-only pretrained restore from training save format flags
      # (e.g. ENABLE_PATHWAYS_PERSISTENCE=1 forces save use_ocdbt/use_zarr3 to
      # False and uses a Zarr v2-only Pathways persistence handler).
      ckptr, metadata = _resolve_pretrained_restore_checkpointer_and_metadata(
          config,
          multiprocessing_options=multiprocessing_options,
      )
      if metadata is None or metadata.item_metadata is None:
        max_logging.log(
            f"ERROR: No valid Orbax checkpoint found at '{config.load_parameters_path}'. "
            "Please check your load_parameters_path, the path may be missing, empty, "
            "or point to a parent directory rather than the checkpoint step directory "
        )
        raise ValueError(
            f"No valid Orbax checkpoint found at '{config.load_parameters_path}'. "
            "Please check your load_parameters_path."
        )

      # Filter out transient runtime variables and rngs from NNX state before constructing target_for_restore.
      # Checkpoints on disk only store persistent weight-like parameters. If we pass the full
      # sharded_state directly, Orbax checks the disk for transient runtime state (like the layer
      # dropout RNG seeds) and throws a structure mismatch error when it fails to find them.
      # Note: We cannot use `nnx.split_state(sharded_state, nnx.Param)` to isolate weights because AQT
      # serve-mode quantized models store their scale factors and integer payloads in custom AQT variable
      # types (e.g. `qrhs.frozen`), which are NOT subclasses of `nnx.Param`. Negative filtering with
      # `not isinstance(...)` safely retains all weight-like leaves while excluding transient runtime state.
      param_state = sharded_state.filter(
          lambda path, var: not isinstance(var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat))
      )
      is_nnx_checkpoint = True
      has_base_key = False
      use_value_wrapper = False
      if (
          "params" in metadata.item_metadata.tree.keys()
          and "params" in metadata.item_metadata.tree.get("params", {}).keys()
      ):
        # structure of linen checkpoint: {'params': {'params': {'decoder': ...}}}
        is_nnx_checkpoint = False
        target_for_restore = nnx.to_pure_dict(param_state)

        if config.use_m3_model:
          target_for_restore = m3_checkpoint.match_checkpoint_layer_names(
              target_for_restore, metadata.item_metadata.tree["params"]["params"]
          )
        target_for_restore = _adjust_target_for_moe_fusion(
            target_for_restore, metadata.item_metadata.tree["params"]["params"], False
        )

        # Linen checkpoints keep non-trainable variables (e.g. `Tid2EidVar`) in
        # collections beside "params"; restore the model leaves they hold too.
        ckpt_collections = metadata.item_metadata.tree["params"]
        item_to_restore = {
            "params": {
                "params": _intersect_with_metadata(target_for_restore, ckpt_collections["params"])
                if len(ckpt_collections) > 1
                else target_for_restore
            }
        }
        for col, col_meta in ckpt_collections.items():
          if col != "params":
            col_target = _intersect_with_metadata(target_for_restore, col_meta)
            if col_target:
              item_to_restore["params"][col] = col_target
        if len(ckpt_collections) > 1:
          # Every model leaf (except newly attached custom vision projector layers) must come from some
          # checkpoint collection; never silently keep init values.
          restored_paths = set()
          for col_target in item_to_restore["params"].values():
            restored_paths.update(nnx.traversals.flatten_mapping(col_target).keys())
          missing_paths = sorted(
              (
                  p
                  for p in set(nnx.traversals.flatten_mapping(target_for_restore).keys()) - restored_paths
                  if not checkpointing._is_custom_projector_problem(  # pylint: disable=protected-access
                      "/".join(map(str, p)), target_for_restore
                  )
              ),
              key=lambda p: tuple(map(str, p)),
          )
          if missing_paths:
            raise ValueError(
                f"Checkpoint {config.load_parameters_path} is missing {len(missing_paths)} model leaves, e.g."
                f" {['/'.join(map(str, p)) for p in missing_paths[:5]]}"
            )
        restore_args = {
            "params": {
                col: _fix_restore_args_for_shape_mismatch(
                    ocp.checkpoint_utils.construct_restore_args(col_target),
                    ckpt_collections[col],
                    mesh,
                )
                for col, col_target in item_to_restore["params"].items()
            }
        }
        # Train-state checkpoints keep non-Param NNX variables (e.g. the MoE router bias `MoEBiasVar`)
        # under `nnx_aux/model/...` rather than in a `params/<collection>`; restore those leaves too so a
        # full train state can be loaded as decode params without a params-only conversion.
        aux_meta = metadata.item_metadata.tree.get("nnx_aux")
        aux_model_meta = aux_meta.get("model") if isinstance(aux_meta, dict) else None
        if isinstance(aux_model_meta, dict):
          aux_target = _intersect_with_metadata(target_for_restore, aux_model_meta)
          if aux_target:
            item_to_restore["nnx_aux"] = {"model": aux_target}
            restore_args["nnx_aux"] = {
                "model": _fix_restore_args_for_shape_mismatch(
                    ocp.checkpoint_utils.construct_restore_args(aux_target), aux_model_meta, mesh
                )
            }
      else:
        # NNX checkpoint: {'decoder': {'value': ...}}, or NNX-RL with extra 'base' nesting.
        # Restore only nnx.Param — RNG variable shapes may differ between checkpoint and model,
        # and pure-dict checkpoints written by `layerwise_quantization._load_and_quantize_nnx`
        # don't carry RNG/dropout state at all (they only persist weight-like leaves, including
        # AQT serve-mode `qrhs.frozen` which is not an aqt Variable subclass).
        has_base_key = "base" in metadata.item_metadata.tree
        meta_tree_for_params = metadata.item_metadata.tree.get("base", metadata.item_metadata.tree)
        use_value_wrapper = _checkpoint_uses_value_wrapper(meta_tree_for_params, param_state)

        def _build_value_target(v):
          # `v[...]` (a.k.a. `v.get_value(index=...)`) descends into the inner
          # value with `value[Ellipsis]`. AQT serve-mode `qrhs.frozen` variables
          # wrap a QTensor whose `__getitem__` calls `qvalue[idx]` on a
          # `LogicallyPartitioned` wrapper — that fails, and `HostOffloadedParam`
          # stages `pinned_host` weights onto `Space.Device` on `[...]`. Use the
          # unwrapped `inner` directly so restore targets keep `pinned_host`
          # shardings off HBM and preserve QTensor sub-structure.
          inner = v.get_value() if hasattr(v, "get_value") else v[...]
          if hasattr(inner, "shape"):
            return {"value": inner} if use_value_wrapper else inner
          # AQT QTensor: qvalue/scale leaves come back wrapped in flax
          # `Partitioned` (a logical-axis sharding box). The on-disk save in
          # `_load_and_quantize_nnx` flushes the QTensor as plain arrays —
          # paths look like `qrhs.frozen.value.qvalue` / `...scale.0`. If we
          # leave Partitioned in place, jax.tree adds an extra `.value` key
          # under each leaf (`qrhs.frozen.value.qvalue.value`) and orbax
          # silently fills with zeros because that path doesn't exist on
          # disk. Strip Partitioned wrappers so the target tree matches.
          inner = jax.tree.map(
              lambda x: x.value if isinstance(x, Partitioned) else x,
              inner,
              is_leaf=lambda x: isinstance(x, Partitioned),
          )
          return {"value": inner} if use_value_wrapper else inner

        # Keep persisted weight-like leaves: `nnx.Param` plus AQT serve-mode
        # `qrhs.frozen` (a separate `aqt` Variable type, NOT a Param subclass).
        # Excluded: `nnx.RngState` (regenerated per load, shapes can drift),
        # `nnx.Cache` (PREFILL/AR scratch, not persisted), `nnx.Intermediate`
        # (transient forward-pass activations), and `nnx.BatchStat` (runtime statistics).
        # Pure-dict checkpoints written by `layerwise_quantization._load_and_quantize_nnx`
        # carry both Param kernels and `aqt`-typed `qrhs.frozen` quantized payloads.
        target_for_restore = jax.tree.map(
            _build_value_target,
            param_state,
            is_leaf=lambda n: isinstance(n, nnx.Variable),
        )
        if config.use_m3_model:
          target_for_restore = m3_checkpoint.match_checkpoint_layer_names(target_for_restore, meta_tree_for_params)
        target_for_restore = _adjust_target_for_moe_fusion(
            target_for_restore,
            meta_tree_for_params,
            True,
            use_value_wrapper=use_value_wrapper,
        )
        item_to_restore = {"base": target_for_restore} if has_base_key else target_for_restore
        restore_args = _fix_restore_args_for_shape_mismatch(
            ocp.checkpoint_utils.construct_restore_args(target_for_restore), meta_tree_for_params, mesh
        )
        restore_args = {"base": restore_args} if has_base_key else restore_args

      load_dir = epath.Path(config.load_parameters_path)
      has_pytree_metadata = _has_pytree_metadata(load_dir)
      _free_device_memory(sharded_state)

      if has_pytree_metadata:
        restored = ckptr.restore(
            load_dir,
            args=ocp.args.PyTreeRestore(
                item=item_to_restore,
                restore_args=restore_args,
                partial_restore=True,
            ),
        )
      else:
        restored = ckptr.restore(
            load_dir,
            item=item_to_restore,
            transforms={},
            restore_args=restore_args,
        )

      if is_nnx_checkpoint:
        restored_root = restored["base"] if has_base_key else restored
        if use_value_wrapper:
          checkpoint = jax.tree.map(
              lambda v: v["value"],
              restored_root,
              is_leaf=lambda x: isinstance(x, dict) and "value" in x and not isinstance(x.get("value"), dict),
          )
        else:
          checkpoint = restored_root
        # Drop this reference to the restored tree. Otherwise it keeps the arrays restored at their stored
        # shapes alive after they are padded, expanded or fused below, for as long as this frame lives.
        del restored_root
      else:
        checkpoint = restored["params"]["params"]
        for col, col_tree in restored["params"].items():
          if col != "params":
            checkpoint = checkpointing._deep_merge_dicts(checkpoint, col_tree)  # pylint: disable=protected-access
        if "nnx_aux" in restored:
          checkpoint = checkpointing._deep_merge_dicts(checkpoint, restored["nnx_aux"]["model"])  # pylint: disable=protected-access

      if checkpoint:
        if config.use_m3_model:
          checkpoint = m3_checkpoint.from_legacy_layer_names(checkpoint, sharded_state)

        # Same QTensor caveat as `_build_value_target` / `_free_device_memory`:
        # `v[...]` fails on Variables wrapping QTensors. Use `get_value()` to
        # access the inner value directly without index-style descent.
        def _unwrap_for_align(v):
          return v.get_value() if hasattr(v, "get_value") else v[...]

        model_arrays = jax.tree.map(
            _unwrap_for_align,
            sharded_state,
            is_leaf=lambda n: isinstance(n, nnx.Variable),
        )

        def to_dict(tree):
          if hasattr(tree, "items"):
            return {k: to_dict(v) for k, v in tree.items()}
          return tree

        model_arrays = to_dict(model_arrays)
        checkpoint = to_dict(checkpoint)

        checkpoint = _fuse_moe_weights(checkpoint, model_arrays, config)
        # Release the raw restored buffers now that wi_0/wi_1 have been fused (if needed).
        # This prevents the replicated intermediate copies from persisting until function return.
        del restored

        def _filter_to_model_keys(ckpt, model):
          """Recursively keep only keys present in model, dropping checkpoint-only fields (e.g. to_nnx__rngs)."""
          if not hasattr(ckpt, "items") or not hasattr(model, "items"):
            return ckpt
          return {k: _filter_to_model_keys(ckpt[k], model[k]) for k in model if k in ckpt}

        checkpoint = _filter_to_model_keys(checkpoint, model_arrays)

        def _walk_align(ckpt, model_arr, axes):
          if isinstance(ckpt, dict):
            return {
                k: _walk_align(
                    v,
                    model_arr[k],
                    axes.get(k) if isinstance(axes, dict) else None,
                )
                for k, v in ckpt.items()
            }
          # AQT serve-mode `qrhs.frozen` wraps a QTensor (composite pytree of
          # qvalue+scale arrays), not a single jax.Array. Shape alignment
          # only makes sense for full-precision kernels — quantized payloads
          # are saved in the exact shape the model expects, so pass through.
          if not isinstance(ckpt, (jax.Array, jax.ShapeDtypeStruct, np.ndarray)):
            return ckpt
          return _align_checkpoint_to_model_shapes(ckpt, model_arr, axes)

        checkpoint = _walk_align(checkpoint, model_arrays, specs)
        checkpoint = _quantize_unquantized_fp8_weights(
            checkpoint,
            model_arrays,
            compute_dtype=config.dtype,
            scan_axis=config.param_scan_axis if config.scan_layers else None,
        )
        nnx.update(model, checkpoint)
        unrestored = [
            jax.tree_util.keystr(path)
            for path, leaf in jax.tree_util.tree_flatten_with_path(nnx.state(model))[0]
            if isinstance(leaf, jax.Array) and leaf.is_deleted()
        ]
        if unrestored:
          raise ValueError(
              f"Checkpoint '{config.load_parameters_path}' has no value for {len(unrestored)} model "
              f"variables: {unrestored[:5]}"
          )
      else:
        raise ValueError(
            f"Checkpoint restore from '{config.load_parameters_path}' yielded no parameters. "
            "This usually means the checkpoint format is incompatible with the model configuration "
            "(e.g. a scanned checkpoint loaded with scan_layers=False, or vice versa). "
            "Please ensure the checkpoint format matches the scan_layers setting."
        )

    if wrap_with_tunix_adapter:
      model = apply_tunix_adapter(model, config, tokenizer_pad_id)

    if original_mesh:
      return model
    else:
      return model, mesh


def apply_tunix_adapter(model, config, pad_id):
  """Wraps `model` in `TunixMaxTextAdapter`."""
  use_no_op_mappings = "maxtext_config" in config.vllm_additional_config
  wrapped = TunixMaxTextAdapter(
      base_model=model,  # pyrefly: ignore[bad-argument-type]
      use_no_op_mappings=use_no_op_mappings,
      pad_id=pad_id,
  )
  wrapped.config = None  # pyrefly: ignore[missing-attribute]
  return wrapped


def setup_decode_state_from_nnx(model, config, rng, mesh):
  """Setup decode state by loading an NNX or NNX-RL checkpoint into a linen TrainState.

  Calls from_pretrained (which handles NNX and NNX-RL 'base'-nested checkpoints and
  applies mesh sharding internally), then extracts nnx.Param values into a plain dict
  for the linen TrainState. For linen checkpoints, use maxtext_utils.setup_decode_state instead.

  Args:
    model: the flax linen model to initialize
    config: config object
    rng: jax.prng key
    mesh: jax.devices() mesh

  Returns:
    state: linen TrainState with params loaded from the NNX checkpoint
    state_mesh_annotations: the mesh annotations for the state
  """
  init_state_fn = partial(maxtext_utils.init_initial_state, model, None, config, False, rng)
  _, state_mesh_annotations, _ = maxtext_utils.get_abstract_state(config, mesh, init_state_fn, False)

  # Load the NNX model; from_pretrained handles sharding via jax.jit(out_shardings=...).
  nnx_model = from_pretrained(config, mesh=mesh, model_mode=MODEL_MODE_AUTOREGRESSIVE)

  # Extract nnx.Param values, converting the State pytree to a plain nested dict.
  def _state_to_dict(tree):
    if isinstance(tree, nnx.Variable):
      return tree.get_value()
    if hasattr(tree, "items") and not isinstance(tree, jax.Array):
      return {k: _state_to_dict(v) for k, v in tree.items()}
    return tree

  nnx_param_state = nnx.state(nnx_model, nnx.Param)
  raw_params = _state_to_dict(nnx_param_state)
  if config.use_m3_model:
    raw_params = m3_checkpoint.to_legacy_layer_names(raw_params)  # The linen decode model uses `layers_<i>`.
  del nnx_model, nnx_param_state  # free memory

  params = {"params": raw_params}

  state = maxtext_utils.init_decode_state(model.apply, params)
  return state, state_mesh_annotations
