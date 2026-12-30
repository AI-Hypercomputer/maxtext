#  Copyright 2023 Google LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#       https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""MLA Attention Layer."""

import math
from typing import Any, NamedTuple, Optional, Tuple
import copy

import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import layout
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec

Layout = layout.Format
if jax.__version_info__ >= (0, 6, 3):
  DLL = layout.Layout
else:
  DLL = layout.DeviceLocalLayout  # type: ignore

from flax import nnx

from maxtext.common.common_types import (
    Array,
    AxisIdxes,
    AxisNames,
    BATCH,
    BATCH_ATTN,
    CACHE_BATCH,
    CACHE_BATCH_PREFILL,
    CACHE_SEQUENCE,
    CACHE_HEADS_NONE,
    CACHE_KV,
    Config,
    DECODE_BATCH,
    DECODE_LENGTH,
    D_KV,
    DType,
    EMBED,
    HEAD,
    Q_LORA_UP_PROJ,
    KV_BATCH,
    KV_HEAD,
    KV_HEAD_DIM,
    KV_LORA_UP_PROJ,
    LENGTH,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    ShardMode,
    PREFILL_KV_BATCH,
    PREFILL_LENGTH,
    Q_LENGTH,
    AttentionType,
    DEFAULT_MASK_VALUE,
)

from maxtext.layers.attentions import Attention
from maxtext.layers.initializers import nd_dense_init, NdInitializer
from maxtext.layers.linears import DenseGeneral
from maxtext.layers.normalizations import RMSNorm
from maxtext.layers import quantizations
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.inference import kvcache
from maxtext.inference.kvcache import KVQuant
from maxtext.utils.sharding import (
    create_sharding,
    get_logical_axis_rules,
    logical_to_mesh_axes,
    maybe_shard_with_name,
    mesh_axes_for_dim,
)
from maxtext.utils.globals import EPS
from maxtext.utils import index_share_utils

PLACEHOLDER_SEQ_LEN = 1

# KV sequence axis is partitioned into 128-token (power-of-2) tiles matching TPU's 128-lane width.
_INDEXER_KV_TILE_SIZE = 128
_INDEXER_KV_TILE_SHIFT = _INDEXER_KV_TILE_SIZE.bit_length() - 1
_INDEXER_KV_TILE_MASK = _INDEXER_KV_TILE_SIZE - 1
# TPU VMEM target for bf16 tile/offset one-hot indicators per query chunk; falls back to
# `scatter_topk_mask` when even a single query exceeds this budget (e.g. kv_len > 245,760 at K=2048).
_INDEXER_MASK_VMEM_TARGET_BYTES = 8 * 1024 * 1024
_INDEXER_MASK_Q_BLOCK_CANDIDATES = (64, 32, 16, 8, 4, 2, 1)


def _select_query_block_size(num_kv_tiles: int, k_len: int) -> Optional[int]:
  """Picks the largest query chunk size whose bf16 indicators fit the TPU VMEM target, or None if over budget."""
  bytes_per_query = jnp.dtype(jnp.bfloat16).itemsize * k_len * (num_kv_tiles + _INDEXER_KV_TILE_SIZE)
  for candidate in _INDEXER_MASK_Q_BLOCK_CANDIDATES:
    if candidate * bytes_per_query <= _INDEXER_MASK_VMEM_TARGET_BYTES:
      return candidate
  return None


def _reconstruct_indexer_mask_radix_mxu(
    topk_indices: Array,
    kv_len: int,
    *,
    dtype: DType,
    batch_shards: int = 1,
    q_shards: int = 1,
) -> Array:
  """Reconstructs a dense `[batch, q_len, kv_len]` sparse attention mask via 2D KV-tile MXU matmul.

  Partitions the KV axis into tiles of `_INDEXER_KV_TILE_SIZE` (128) tokens so each index `s` maps to
  `(tile_idx, offset_idx) = (s // 128, s % 128)`. Contracting K-minor one-hot indicators
  `[..., num_kv_tiles, K]` and `[..., 128, K]` on the MXU counts hits per `(tile, offset)` without
  slow VPU scatter. Local queries `(local_batch, local_q_len)` are merged and chunked via `jax.lax.map`
  targeting `_INDEXER_MASK_VMEM_TARGET_BYTES` (8 MiB) while keeping `(batch_shards, q_shards)` factored
  inside the mapped body so reconstruction stays device-local with zero cross-device collectives and
  avoids serializing over `local_batch` in multi-request decode (`local_q_len == 1, local_batch > 1`).
  When a single query's indicators exceed `_INDEXER_MASK_VMEM_TARGET_BYTES` (e.g. `kv_len > 245,760`
  at `K = 2048`), falls back to `scatter_topk_mask`.

  Bit-exact with `scatter_topk_mask` on valid `[0, kv_len)` top-k indices (as produced by `top_k` /
  `approx_max_k`). On out-of-range or negative indices, the radix-MXU path wraps `[-kv_len, -1]` once
  by `+kv_len` and ignores remaining out-of-range entries, whereas the `scatter_topk_mask` fallback uses
  `jax.lax.GatherScatterMode.CLIP` (clamping to `[0, kv_len - 1]`).

  Args:
    topk_indices: Integer selected KV indices of shape `[batch, q_len, k_len]`.
    kv_len: Key/value sequence length.
    dtype: Output mask dtype (`0.0` at selected positions, `DEFAULT_MASK_VALUE` elsewhere).
    batch_shards: Number of mesh shards partitioning the `batch` axis (resolved from active
      `logical_axis_rules`). Must be positive and divide `batch`.
    q_shards: Number of mesh shards partitioning the `q_len` axis (resolved from active
      `logical_axis_rules`). Must be positive and divide `q_len`.

  Returns:
    Mask array of shape `[batch, q_len, kv_len]` and `dtype`.
  """
  batch, q_len, k_len = topk_indices.shape
  if batch_shards <= 0 or q_shards <= 0:
    raise ValueError(f"batch_shards and q_shards must be positive, got {batch_shards=}, {q_shards=}.")
  if batch % batch_shards != 0 or q_len % q_shards != 0:
    raise ValueError(
        f"Expected batch ({batch}) and q_len ({q_len}) to be divisible by "
        f"batch_shards ({batch_shards}) and q_shards ({q_shards})."
    )
  selected_value = jnp.array(0.0, dtype=dtype)
  masked_value = jnp.array(DEFAULT_MASK_VALUE, dtype=dtype)
  if batch == 0 or q_len == 0 or kv_len == 0 or k_len == 0:
    return jnp.full((batch, q_len, kv_len), masked_value, dtype=dtype)

  num_kv_tiles = math.ceil(kv_len / _INDEXER_KV_TILE_SIZE)
  block_q = _select_query_block_size(num_kv_tiles, k_len)
  if block_q is None:
    return scatter_topk_mask(topk_indices, kv_len=kv_len, dtype=dtype)

  tile_ids = jnp.arange(num_kv_tiles, dtype=jnp.int32)
  tile_offsets = jnp.arange(_INDEXER_KV_TILE_SIZE, dtype=jnp.int32)
  padded_kv_len = num_kv_tiles * _INDEXER_KV_TILE_SIZE

  def _chunk_to_mask(idx_chunk: Array) -> Array:
    # Wrap [-kv_len, -1] once; INT32_MIN stays negative and is ignored rather than clipped to 0.
    idx = idx_chunk if idx_chunk.dtype == jnp.int32 else idx_chunk.astype(jnp.int32)
    idx = jnp.where(idx < 0, idx + kv_len, idx)

    # Signed arithmetic right shift maps idx < 0 to tile_idx <= -1 and idx >= padded_kv_len to
    # tile_idx >= num_kv_tiles, neither matching tile_ids in [0, num_kv_tiles). Entries in
    # [kv_len, padded_kv_len) land only in the tail padding that is sliced off below.
    tile_idx = idx >> _INDEXER_KV_TILE_SHIFT
    offset_idx = idx & _INDEXER_KV_TILE_MASK

    # K-minor layout ([..., num_kv_tiles, K] and [..., 128, K]) aligns K with TPU's 128-lane minor dim.
    tile_one_hot = (tile_idx[..., None, :] == tile_ids[:, None]).astype(jnp.bfloat16)
    offset_one_hot = (offset_idx[..., None, :] == tile_offsets[:, None]).astype(jnp.bfloat16)
    # bf16 inputs -> fp32 accumulation runs natively on MXU and counts duplicate hits exactly.
    hit_counts = jnp.einsum(
        "...tk,...ok->...to",
        tile_one_hot,
        offset_one_hot,
        precision=jax.lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    hit_counts = hit_counts.reshape(*idx_chunk.shape[:-1], padded_kv_len)
    if padded_kv_len > kv_len:
      hit_counts = hit_counts[..., :kv_len]
    return jnp.where(hit_counts > 0.0, selected_value, masked_value)

  local_batch = batch // batch_shards
  local_q_len = q_len // q_shards
  local_total_q = local_batch * local_q_len

  if local_total_q <= block_q:
    return _chunk_to_mask(topk_indices)

  num_q_chunks = math.ceil(local_total_q / block_q)
  padded_local_q = num_q_chunks * block_q
  q_pad = padded_local_q - local_total_q

  if q_shards == 1:
    # Keep rank-4 scan layout when query axis is unsharded (avoids unit q_shards dim and swapaxes)
    # while still merging (local_batch, local_q_len) so multi-request decode batches up to `block_q`.
    idx = topk_indices.reshape(batch_shards, local_total_q, k_len)
    if q_pad:
      idx = jnp.pad(idx, ((0, 0), (0, q_pad), (0, 0)))
    idx_chunks = idx.reshape(batch_shards, num_q_chunks, block_q, k_len).swapaxes(0, 1)
    mask_chunks = jax.lax.map(_chunk_to_mask, idx_chunks)
    mask = mask_chunks.swapaxes(0, 1).reshape(batch_shards, padded_local_q, kv_len)
    if q_pad:
      mask = mask[:, :local_total_q, :]
    return mask.reshape(batch, q_len, kv_len)

  # Factor out sharded (batch_shards, q_shards) dims and merge only local (local_batch, local_q_len)
  # before chunking so reconstruction stays device-local (zero cross-device collectives) while
  # avoiding serialization across `local_batch` when `local_q_len < block_q`.
  idx = topk_indices.reshape(batch_shards, local_batch, q_shards, local_q_len, k_len)
  idx = jnp.swapaxes(idx, 1, 2).reshape(batch_shards, q_shards, local_total_q, k_len)
  if q_pad:
    idx = jnp.pad(idx, ((0, 0), (0, 0), (0, q_pad), (0, 0)))
  idx = idx.reshape(batch_shards, q_shards, num_q_chunks, block_q, k_len)
  # Move `num_q_chunks` to the leading map axis; `(batch_shards, q_shards)` stay inside.
  idx = jnp.moveaxis(idx, 2, 0)
  mask_chunks = jax.lax.map(_chunk_to_mask, idx)
  mask = jnp.moveaxis(mask_chunks, 0, 2).reshape(batch_shards, q_shards, padded_local_q, kv_len)
  if q_pad:
    mask = mask[:, :, :local_total_q, :]
  mask = mask.reshape(batch_shards, q_shards, local_batch, local_q_len, kv_len)
  return jnp.swapaxes(mask, 1, 2).reshape(batch, q_len, kv_len)


class HeadChunkPlan(NamedTuple):
  """Trace-time sharding and local chunk dimensions for grouped-carry head chunking."""

  active_mesh: Optional[Mesh]
  head_axes: Any
  batch_len_axes: tuple[Any, Any]
  shard_mode: Any
  num_head_shards: int
  num_chunks: int
  local_chunk_size: int


def resolve_head_chunk_plan(
    tensor: Array,
    config: Any,
    mesh: Optional[Mesh],
    logical_head_axis: str,
    head_chunk_size: int,
) -> HeadChunkPlan:
  """Resolves head-shard count and local chunking dims for grouped-carry head chunking.

  Args:
    tensor: `[batch, q_len, heads, ...]` tensor whose axis 2 is chunked.
    config: Model/training config holding `logical_axis_rules` and `shard_mode`.
    mesh: Optional explicit `Mesh`; falls back to the ambient abstract mesh.
    logical_head_axis: Logical axis name for `tensor.shape[2]` (e.g. `HEAD` or `KV_HEAD`).
    head_chunk_size: Configured global head chunk size (`> 0`).

  Returns:
    A `HeadChunkPlan` describing active mesh, axes, `shard_mode`, `num_head_shards`,
    `num_chunks`, and `local_chunk_size`.
  """
  num_heads = tensor.shape[2]
  active_mesh = mesh if mesh is not None else jax.sharding.get_abstract_mesh()
  if active_mesh is not None and getattr(active_mesh, "empty", False):
    active_mesh = None

  shard_mode = getattr(config, "shard_mode", ShardMode.AUTO)
  head_axes = None
  batch_len_axes: tuple[Any, Any] = (
      (None, None) if shard_mode == ShardMode.EXPLICIT else (PartitionSpec.UNCONSTRAINED, PartitionSpec.UNCONSTRAINED)
  )

  if active_mesh is not None:
    if shard_mode == ShardMode.EXPLICIT:
      spec = getattr(getattr(jax.typeof(tensor), "sharding", None), "spec", None)
      if spec is not None and len(spec) > 2:
        head_axes = spec[2]
        batch_len_axes = (spec[0], spec[1])
    else:
      rules = getattr(config, "logical_axis_rules", None)
      resolved = logical_to_mesh_axes((logical_head_axis,), active_mesh, rules=rules)
      head_axes = resolved[0] if resolved is not None else None

  num_head_shards = 1
  if head_axes is not None and active_mesh is not None:
    axes = (head_axes,) if isinstance(head_axes, str) else tuple(head_axes)
    num_head_shards = math.prod(active_mesh.shape.get(a, 1) for a in axes)
    if num_head_shards <= 1 or num_heads % num_head_shards != 0:
      head_axes = None
      num_head_shards = 1

  local_heads = num_heads // num_head_shards
  target_chunk = max(1, head_chunk_size // num_head_shards)
  local_chunk_size = math.gcd(local_heads, target_chunk)
  num_chunks = local_heads // local_chunk_size
  return HeadChunkPlan(
      active_mesh=active_mesh,
      head_axes=head_axes,
      batch_len_axes=batch_len_axes,
      shard_mode=shard_mode,
      num_head_shards=num_head_shards,
      num_chunks=num_chunks,
      local_chunk_size=local_chunk_size,
  )


def reshape_head_chunks(tensor: Array, plan: HeadChunkPlan) -> Array:
  """Reshapes `[b, t, h, ...]` into `[num_chunks, num_head_shards, local_chunk_size, b, t, ...]`.

  Placing `num_chunks` outside `num_head_shards` keeps the scanned axis unsharded while preserving
  head-shard locality on `num_head_shards` in both `AUTO` and `EXPLICIT` sharding modes.
  """
  perm = (2, 0, 1) + tuple(range(3, tensor.ndim))
  transposed = jnp.transpose(tensor, perm)
  grouped_shape = (plan.num_head_shards, plan.num_chunks, plan.local_chunk_size) + transposed.shape[1:]
  tail_axes = (None,) * (tensor.ndim - 3)
  if plan.shard_mode == ShardMode.EXPLICIT and plan.active_mesh is not None:
    spec = getattr(getattr(jax.typeof(tensor), "sharding", None), "spec", None)
    in_head_ax = spec[2] if spec is not None and len(spec) > 2 else None
    in_bl_axes = (spec[0], spec[1]) if spec is not None and len(spec) >= 2 else (None, None)
    if in_head_ax != plan.head_axes:
      transposed = jax.sharding.reshard(
          transposed, NamedSharding(plan.active_mesh, PartitionSpec(plan.head_axes, *in_bl_axes, *tail_axes))
      )
    out_spec = PartitionSpec(plan.head_axes, None, None, *in_bl_axes, *tail_axes)
    grouped = jax.lax.reshape(transposed, grouped_shape, out_sharding=NamedSharding(plan.active_mesh, out_spec))
    return jnp.swapaxes(grouped, 0, 1)

  swapped = jnp.swapaxes(transposed.reshape(grouped_shape), 0, 1)
  if plan.active_mesh is not None and plan.head_axes is not None:
    out_spec = PartitionSpec(None, plan.head_axes, None, *plan.batch_len_axes, *tail_axes)
    swapped = jax.lax.with_sharding_constraint(swapped, NamedSharding(plan.active_mesh, out_spec))
  return swapped


def init_grouped_head_carry(batch: int, q_len: int, kv_len: int, plan: HeadChunkPlan) -> Array:
  """Allocates a float32 `[num_head_shards, batch, q_len, kv_len]` carry sharded on `plan.head_axes`."""
  carry = jnp.zeros((plan.num_head_shards, batch, q_len, kv_len), dtype=jnp.float32)
  if plan.active_mesh is not None and (plan.head_axes is not None or plan.shard_mode == ShardMode.EXPLICIT):
    sharding = NamedSharding(plan.active_mesh, PartitionSpec(plan.head_axes, *plan.batch_len_axes, None))
    if plan.shard_mode == ShardMode.EXPLICIT:
      carry = jax.sharding.reshard(carry, sharding)
    else:
      carry = jax.lax.with_sharding_constraint(carry, sharding)
  return carry


def finalize_grouped_head_carry(carry: Array, plan: HeadChunkPlan) -> Array:
  """Reduces `[num_head_shards, batch, q_len, kv_len]` partial sums once after the chunk scan."""
  reduced = jnp.sum(carry, axis=0)
  if plan.shard_mode == ShardMode.EXPLICIT and plan.active_mesh is not None and plan.head_axes is not None:
    reduced = jax.sharding.reshard(reduced, NamedSharding(plan.active_mesh, PartitionSpec(*plan.batch_len_axes, None)))
  return reduced


class indexer_losses(nnx.Intermediate):  # pylint: disable=invalid-name
  """Variable type for storing Indexer loss components."""


class IndexerShareState(NamedTuple):
  """Compact cross-layer IndexShare state carried from Full (donor) to Shared DSA layers."""

  topk_indices: Array
  indexer_score: Optional[Array] = None


def scatter_topk_mask(
    topk_indices: Array,
    kv_len: int,
    dtype: DType,
    out_sharding: Optional[NamedSharding] = None,
) -> Array:
  """Builds a `[batch, q_len, kv_len]` additive mask from `[batch, q_len, k]` indices.

  Args:
    topk_indices: Integer key indices of shape `[batch, q_len, k]`.
    kv_len: Key/value sequence length for the output mask's last axis.
    dtype: Floating dtype for the returned additive mask.
    out_sharding: Optional explicit sharding for the scattered mask under
      `ShardMode.EXPLICIT`.

  Returns:
    Additive mask of shape `[batch, q_len, kv_len]` with `0.0` at selected
    indices and `DEFAULT_MASK_VALUE` elsewhere.
  """
  batch, q_len, _ = topk_indices.shape
  zeros = jnp.zeros((batch, q_len, kv_len), dtype=jnp.bool_, out_sharding=out_sharding)
  # Use explicit batching dims (0, 1) rather than stacked arange coordinates so
  # XLA SPMD keeps batch and query axes sharded without an all-gather and JAX's
  # scatter sharding rule propagates `zeros`/`topk_indices` sharding without
  # needing `jax.lax.scatter(..., out_sharding=)` (absent in JAX <= 0.12).
  dnums = jax.lax.ScatterDimensionNumbers(
      update_window_dims=(),
      inserted_window_dims=(2,),
      scatter_dims_to_operand_dims=(2,),
      operand_batching_dims=(0, 1),
      scatter_indices_batching_dims=(0, 1),
  )
  selected = jax.lax.scatter(
      zeros,
      topk_indices[..., None],
      jnp.ones_like(topk_indices, dtype=jnp.bool_),
      dnums,
      mode=jax.lax.GatherScatterMode.CLIP,
  )
  return jnp.where(
      selected,
      jnp.array(0.0, dtype=dtype),
      jnp.array(DEFAULT_MASK_VALUE, dtype=dtype),
  )


class Indexer(nnx.Module):
  """Indexer for DeepSeek Sparse Attention (DSA).

  This module implements the sparse attention indexer introduced in DeepSeek
  V3.2.
  It computes relevance scores to select the top-k most relevant tokens for
  attention.

  References:
    DeepSeek-AI, `DeepSeek-V3.2: Pushing the Frontier of Open Large Language
    Models
      <https://arxiv.org/pdf/2512.02556>`_, 2026
    Implementation:
    https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py
  """

  def __init__(
      self,
      config: Any,
      rotary_embedding,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "normal"),
      quant: Optional[Quant] = None,
      model_mode: str = MODEL_MODE_TRAIN,
      rngs: Optional[nnx.Rngs] = None,
      *,
      mesh: Optional[Mesh] = None,
  ):
    self.config = config
    self.mesh = mesh
    self.rotary_embedding = rotary_embedding
    self.quant = quant
    self.kernel_init = kernel_init
    self.model_mode = model_mode
    self.rngs = rngs
    self.dtype = config.dtype
    self.weight_dtype = config.weight_dtype
    self.max_target_length = config.max_target_length

    self.n_heads = config.indexer_n_heads
    self.head_dim = config.indexer_head_dim
    self.indexer_topk = config.indexer_topk
    self.emb_dim = config.emb_dim
    self.rope_head_dim = config.qk_rope_head_dim
    self.q_lora_rank = config.q_lora_rank
    # scale head weights for numerical stability
    self.softmax_scale = self.head_dim**-0.5

    # Query Projection: Latent Query -> Indexer Query
    self.wq_b = DenseGeneral(
        in_features_shape=self.q_lora_rank,
        out_features_shape=(self.n_heads, self.head_dim),
        axis=-1,
        kernel_init=self.kernel_init,
        kernel_axes=("q_lora", "q_heads", "kv"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        quant=self.quant,
        matmul_precision=self.config.matmul_precision,
        shard_mode=self.config.shard_mode,
        weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
        rngs=self.rngs,
    )

    # Key Projection: Input -> Shared Indexer Key
    self.wk = DenseGeneral(
        in_features_shape=self.emb_dim,
        out_features_shape=self.head_dim,
        axis=-1,
        kernel_init=self.kernel_init,
        kernel_axes=("embed_attn", "kv"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        quant=self.quant,
        matmul_precision=self.config.matmul_precision,
        shard_mode=self.config.shard_mode,
        weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
        rngs=self.rngs,
    )

    # Key Normalization with Bias
    self.k_norm = nnx.LayerNorm(num_features=self.head_dim, use_bias=True, dtype=self.weight_dtype, rngs=rngs)

    # Projection: Input -> Importance Weights for Heads
    # deepseek3.2 enforces FP32 and does not quantize, for precision and stability.
    self.weights_proj = DenseGeneral(
        in_features_shape=self.emb_dim,
        out_features_shape=self.n_heads,
        axis=-1,
        kernel_init=self.kernel_init,
        kernel_axes=("embed_attn", "q_heads"),
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        quant=None,
        matmul_precision=self.config.matmul_precision,
        shard_mode=self.config.shard_mode,
        weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
        rngs=self.rngs,
    )

  def update_indexer_cache(self, kv_cache, k, decoder_segment_ids, model_mode, previous_chunk):
    """Updates Indexer buffers by processing KV cache results."""
    k_expanded = k[:, :, jnp.newaxis, :]
    p_res, a_res = kv_cache(
        key=k_expanded,
        value=k_expanded,
        decoder_segment_ids=decoder_segment_ids,
        model_mode=model_mode,
        use_ragged_attention=self.config.use_ragged_attention,
        previous_chunk=previous_chunk,
    )

    # Filter out None values to handle PREFILL vs AR modes uniformly
    active_results = [res for res in [p_res, a_res] if res is not None]

    if not active_results:
      return None, None

    # Extract keys (index 0) and segment IDs (index 2)
    keys = jnp.concatenate([res[0] for res in active_results], axis=1)
    segs = jnp.concatenate([res[2] for res in active_results], axis=1)

    # squeeze(2) removes the jnp.newaxis added above
    return keys.squeeze(2), segs

  def apply_partial_rope(
      self,
      inputs: Array,
      inputs_positions: Optional[Array | None] = None,
  ):
    """Applies partial RoPE to the indexer query or key

    The Indexer's RoPE implementation differs from MLA's in two key aspects:
    1. Split Order: Indexer splits the head dimension into [rope, nope], whereas MLA uses [nope, rope].
    2. Input Layout: Indexer uses concatenated layout (interleave=False), whereas MLA uses interleaved (interleave=True).

    Args:
      inputs: Input array of shape [batch, seqlen, indexer_n_heads, indexer_head_dim].
      positions: Position array of shape [batch, seqlen].

    Returns:
      Array with partial RoPE applied, with shape [batch, seqlen, indexer_n_heads, indexer_head_dim]
    """
    # indexer_head_dim -> [rope_head_dim, indexer_head_dim - rope_head_dim]
    x_pe, x_nope = jnp.split(inputs, [self.rope_head_dim], axis=-1)
    # x_pe [B, S, H, rope_head_dim], positions [B, S]
    x_pe = self.rotary_embedding(x_pe, position=inputs_positions)
    x = jnp.concatenate([x_pe, x_nope], axis=-1)
    return x

  def generate_mask(
      self,
      indexer_score: Array,
      topk_values: Array,
      topk_indices: Optional[Array] = None,
  ) -> Array:
    """Creates a sparse additive mask for top-k selected tokens.

    Args:
      indexer_score: `[b, t, s]` float relevance scores for all tokens.
      topk_values: `[b, t, k]` float top-k score values from `jax.lax.top_k`.
      topk_indices: `[b, t, k]` integer top-k indices. Required when
        `indexer_mask_exact_topk=True` and `remat_policy='custom'` saves or
        offloads `indexer_cutoff_threshold`.

    Returns:
      mask: `[b, t, s]` with `0.0` for selected tokens and `DEFAULT_MASK_VALUE`
        elsewhere.
    """
    save_indexer_residual = self.config.remat_policy == "custom" and self.config.indexer_cutoff_threshold in (
        "device",
        "offload",
    )
    if self.config.indexer_mask_exact_topk and save_indexer_residual:
      if topk_indices is None:
        raise ValueError(
            "topk_indices must be provided when indexer_mask_exact_topk=True "
            "and indexer_cutoff_threshold is saved or offloaded."
        )
      # Tag locally before scatter on the direct path; under use_index_share,
      # `_apply_index_share` discards this mask and `_reconstruct_indexer_mask`
      # tags its local scatter input without mutating the scan carry.
      if not self.config.use_index_share:
        topk_indices = checkpoint_name(topk_indices, "indexer_cutoff_threshold")
      scatter_out_sharding = jax.typeof(topk_indices).sharding if self.config.shard_mode == ShardMode.EXPLICIT else None
      return scatter_topk_mask(
          topk_indices,
          kv_len=indexer_score.shape[-1],
          dtype=self.dtype,
          out_sharding=scatter_out_sharding,
      )

    cutoff = topk_values[..., -1]
    if not self.config.use_index_share:
      cutoff = checkpoint_name(cutoff, "indexer_cutoff_threshold")
    indexer_cutoff_threshold = cutoff[..., None]

    val_true = jnp.array(0.0, dtype=self.dtype)
    val_false = jnp.array(DEFAULT_MASK_VALUE, dtype=self.dtype)

    if self.config.indexer_mask_exact_topk:
      # Prune ties by keeping only the first k unmasked tokens along sequence dimension.
      # Kept on the remat path because TensorCore scatter is much slower on TPU when
      # `indexer_cutoff_threshold` is not saved or offloaded.
      k = topk_values.shape[-1]
      is_strictly_greater = indexer_score > indexer_cutoff_threshold
      is_equal = indexer_score == indexer_cutoff_threshold

      # Use cumsum to rank both strictly greater and equal tokens (XLA fuses these scans).
      sg_rank = jnp.cumsum(is_strictly_greater.astype(jnp.int32), axis=-1)
      eq_rank = jnp.cumsum(is_equal.astype(jnp.int32), axis=-1)

      # Cap strictly greater elements to exactly k.
      sg_kept = is_strictly_greater & (sg_rank <= k)

      # Calculate how many equals we still have room for.
      num_sg_kept = jnp.minimum(sg_rank[..., -1:], k)
      num_eq_to_keep = k - num_sg_kept

      selected = sg_kept | (is_equal & (eq_rank <= num_eq_to_keep))
      return jnp.where(selected, val_true, val_false)

    # Raw threshold cutoff masking (optional: may unmask > k tokens under ties).
    raw_mask = indexer_score >= indexer_cutoff_threshold
    return jnp.where(raw_mask, val_true, val_false)

  def __call__(
      self,
      inputs_q: Array,
      low_rank_q: Array,
      inputs_kv: Array,
      inputs_positions: Optional[Array | None] = None,
      attention_mask: Optional[Array | None] = None,
      decoder_segment_ids: Optional[Array | None] = None,
      previous_chunk: Any = None,
      kv_cache: Any = None,
      model_mode: str = MODEL_MODE_TRAIN,
  ):
    """Computes the index score to determine the top-k relevant tokens.

    This uses a ReLU-based similarity for QK with MQA-style broadcasting (shared K).
    It uses weighted aggregation over heads to produce a single score per token pair.

    Steps:
      1. Q = RoPE(Wq @ q_lora)
      2. K = RoPE(Norm(Wk @ X))
      3. Logits = ReLU(Q @ K.T)                      # Pairwise similarity
      4. Head_Weights = (W_proj @ X) * scale         # Dynamic head importance, scale for stability
      5. Score = Logits @ Head_Weights               # Aggregate heads
      6. Indices = ArgTopk(Score)

    Args:
      inputs_q: Input of shape [b, t, embed_dim].
      low_rank_q: Low-rank latent query representations of shape [b, t, q_lora_rank].
      inputs_kv: Input of shape [b, s, embed_dim], same as inputs_q
      inputs_positions: Position indices of shape [b, s].
      attention_mask: Optional attention mask of shape [b, t, s].
        Positions with `0.0` allow attention, while positions with
        `DEFAULT_MASK_VALUE` (a large negative number) prevent it.
        Returns `None` if no masking is determined to be necessary based on
        the inputs and configuration.
      decoder_segment_ids: Segment IDs for decoder masking.
      previous_chunk: Previous chunk info for prefill.
      kv_cache: Key-value cache used when serving models.
      model_mode: "train", "prefill", or "autoregressive".

    Returns:
      indexer_mask: A sparse mask [b, t, s] with 0.0 for top-k selected tokens
        and large negative values otherwise.
      topk_indices: Indices of the top-k selected tokens [b, t, k].
      indexer_score: The computed relevance scores [b, t, s].

    Notation:
      b: Batch size
      t: Query Sequence Length (Target), note t = s here
      s: Key/Value Sequence Length (Source)
      h: Number of Indexer Heads (indexer_n_heads)
      d: Indexer Head Dimension (indexer_head_dim)
    """
    bsz, seqlen, _ = inputs_q.shape  # s = t = seqlen
    # ==============================================================================
    # Gradient Isolation Strategy: Main Model vs. Indexer
    # ==============================================================================
    # This creates a barrier to train both components independently, and applies
    # for both Dense Warm-up and Sparse Training stages:
    #
    # Forward Pass:
    # - The Indexer receives a detached copy of the inputs (via `stop_gradient`)
    #   to independently calculate its scores and `indexer_loss`.
    #
    # Backward Pass (Main Model):
    # - The main model optimizes its weights based solely on the LM loss.
    # - The `indexer_mask` in the Attention layer prevents gradients from the main
    #   loss from flowing into the Indexer's weights.
    #
    # Backward Pass (Indexer):
    # - Gradients from the `indexer_loss` flow back to update the Indexer's weights.
    # - The `stop_gradient` applied to the inputs acts as a mathematical wall, dropping
    #   gradients to 0.0 and preventing the Indexer loss from altering the main model's
    #   earlier layers.
    inputs_q = jax.lax.stop_gradient(inputs_q)
    low_rank_q = jax.lax.stop_gradient(low_rank_q)
    inputs_kv = jax.lax.stop_gradient(inputs_kv)

    # Query Processing: Project from Latent low_rank_q
    q = self.wq_b(low_rank_q)  # [b, t, q_lora_rank] -> [b, t, h * d]
    q = q.reshape(bsz, seqlen, self.n_heads, self.head_dim)  # [b, t, h, d]
    q = self.apply_partial_rope(q, inputs_positions=inputs_positions)

    # Key Processing: Project from Input
    k = self.wk(inputs_kv)  # [b, s, embed_dim] -> [b, s, d]
    k = self.k_norm(k)
    k = k[:, :, None, :]  # [b, s, d] -> [b, s, 1, d]
    k = self.apply_partial_rope(k, inputs_positions=inputs_positions)
    k = k.squeeze(2)  # [b, s, 1, d] -> [b, s, d]

    # Update and retrieve from cache if not training
    cached_s = None
    if model_mode != MODEL_MODE_TRAIN:
      k_cached, cached_s = self.update_indexer_cache(kv_cache, k, decoder_segment_ids, model_mode, previous_chunk)
      k = k_cached if k_cached is not None else k

    if attention_mask is not None and attention_mask.shape[-1] not in (k.shape[1], 1):
      raise ValueError(f"Expected attention_mask last dim to be kv_len ({k.shape[1]}) or 1, got {attention_mask.shape}.")

    # NOTE: If the total available sequence length <= topk, indexer always selects all tokens.
    if k.shape[1] <= self.indexer_topk:
      if not self.config.use_index_share:
        # AR attention_mask has last dim 1 (single query token); AttentionOp applies KV-cache masks directly.
        if model_mode == MODEL_MODE_AUTOREGRESSIVE:
          return None, cached_s, None
        return attention_mask, cached_s, attention_mask
      if self.config.indexer_loss_scaling_factor <= 0.0 or model_mode != MODEL_MODE_TRAIN:
        batch, q_len = inputs_q.shape[0], inputs_q.shape[1]
        kv_len = k.shape[1]
        all_indices = jnp.broadcast_to(jnp.arange(kv_len, dtype=jnp.int32), (batch, q_len, kv_len))
        if attention_mask is None and cached_s is None:
          return None, all_indices, None
        full_mask = jnp.zeros((batch, q_len, kv_len), dtype=self.dtype)
        if attention_mask is not None:
          full_mask = full_mask + attention_mask
        if cached_s is not None:
          internal_padding_mask = jnp.where(cached_s > 0, 0.0, DEFAULT_MASK_VALUE)
          full_mask = full_mask + internal_padding_mask[:, None, :]
        return full_mask, all_indices, None

    # Compute head weights: project from input, [b, t, embed_dim] -> [b, t, h]
    weights = self.weights_proj(inputs_q)
    # Weights scaling affect indexer_score, but does not affect topk_indices. Keep scaling for numerical stability.
    # https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py#L478-L480
    weights = weights * (self.n_heads**-0.5) * self.softmax_scale

    # Compute Index Scores
    # When qk_head_chunk_size > 0, compute Index Scores by chunking the 'heads' dimension to reduce memory
    # The naive evaluation materializes [b, t, s, h].
    # We use jax.lax.scan to compute the score iteratively over head chunks.
    b, t, _, _ = q.shape
    # Control the HBM footprint of QK tensor: [batch, q_len, s_len, heads]
    # If set to 0 (defaults), it falls back to native materialization.
    head_chunk_size = getattr(self.config, "mla_qk_head_chunk_size", 0)

    def chunked_head_loop(chunk_size):
      plan = resolve_head_chunk_plan(q, self.config, self.mesh, HEAD, chunk_size)
      q_h = reshape_head_chunks(q, plan)
      w_h = reshape_head_chunks(weights, plan)

      def scan_body_indexer(carry, xs):
        q_c = xs["q"]  # [num_head_shards, local_chunk, b, t, d]
        w_c = xs["w"]  # [num_head_shards, local_chunk, b, t]

        logits_inner = jnp.einsum("ghbtd, bsd -> gbtsh", q_c, k, precision=self.config.matmul_precision)
        logits_inner = jax.nn.relu(logits_inner)

        score_chunk = jnp.einsum(
            "gbtsh, ghbt -> gbts",
            logits_inner,
            w_c,
            precision=self.config.matmul_precision,
        )
        return carry + score_chunk.astype(jnp.float32), None

      init_score = init_grouped_head_carry(b, t, k.shape[1], plan)
      idx_score, _ = jax.lax.scan(jax.checkpoint(scan_body_indexer), init_score, {"q": q_h, "w": w_h})
      idx_score = finalize_grouped_head_carry(idx_score, plan)
      return idx_score.astype(q.dtype)

    if head_chunk_size > 0:
      indexer_score = chunked_head_loop(head_chunk_size)

    else:
      # Aggregate head-wise logits: logits @ weights natively
      logits = jnp.einsum("bthd, bsd -> btsh", q, k, precision=self.config.matmul_precision)
      logits = jax.nn.relu(logits)
      indexer_score = jnp.einsum("btsh, bth -> bts", logits, weights, precision=self.config.matmul_precision)

    internal_padding_mask = None
    if cached_s is not None:
      # cached_s marks valid tokens from the original prefill step and all subsequent AR steps
      internal_padding_mask = jnp.where(cached_s > 0, 0.0, DEFAULT_MASK_VALUE)
      indexer_score += internal_padding_mask[:, None, :]

    # Apply attention mask before TopK
    if attention_mask is not None:
      indexer_score += attention_mask

    # TopK selection based on index score
    effective_topk = min(self.indexer_topk, k.shape[1]) if self.config.use_index_share else self.indexer_topk
    if self.config.indexer_use_approx_top_k:
      topk_values, topk_indices = jax.lax.approx_max_k(
          indexer_score,
          k=effective_topk,
          recall_target=self.config.indexer_approx_top_k_recall,
      )
    else:
      topk_values, topk_indices = jax.lax.top_k(indexer_score, k=effective_topk)  # [b, t, k]

    # Create Sparse Index Mask: 0 and large negatives
    indexer_mask = self.generate_mask(indexer_score, topk_values, topk_indices)  # [b, t, s]

    # Re-apply attention mask after TopK: in case number of unmasked tokens < TopK
    if attention_mask is not None:
      indexer_mask += attention_mask

    if internal_padding_mask is not None:
      indexer_mask += internal_padding_mask[:, None, :]

    return indexer_mask, topk_indices, indexer_score


class MLA(Attention):
  """Multi-Head Latent Attention (MLA) layer."""

  def __init__(
      self,
      config: Config,
      num_query_heads: int,
      num_kv_heads: int,
      head_dim: int,
      max_target_length: int,
      mesh: Mesh,
      attention_kernel: str,
      inputs_q_shape: Tuple,
      inputs_kv_shape: Tuple,
      dtype: DType = jnp.float32,
      weight_dtype: DType = jnp.float32,
      max_prefill_predict_length: int = -1,
      dropout_rate: float = 0.0,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "normal"),
      float32_qk_product: bool = False,  # computes logits in float32 for stability.
      float32_logits: bool = False,  # cast logits in float32 for stability.
      quant: Optional[Quant] = None,
      kv_quant: Optional[KVQuant] = None,
      attention_type: AttentionType = AttentionType.MLA,  # Default to MLA attention
      attn_logits_soft_cap: float | None = None,
      sliding_window_size: int | None = None,
      use_ragged_attention: bool = False,
      ragged_block_size: int = 256,
      use_qk_norm: bool = False,
      query_pre_attn_scalar: float | None = None,
      use_bias_in_projections: bool = False,  # Set to True will enable bias in q, k, v, o projections
      # Temperature tuning parameters used for Llama4
      temperature_tuning: bool = False,
      temperature_tuning_scale: float = 0.1,
      temperature_tuning_floor_scale: float = 8192.0,
      # Shard the query activation as the same as the key and value.
      # TODO: Find a better sharding axis name.
      # TODO: Further break down the Training and Inference axes for the q, k, v.
      prefill_query_axis_names: AxisNames = (PREFILL_KV_BATCH, PREFILL_LENGTH, KV_HEAD, KV_HEAD_DIM),
      prefill_key_axis_names: AxisNames = (PREFILL_KV_BATCH, PREFILL_LENGTH, KV_HEAD, KV_HEAD_DIM),
      prefill_value_axis_names: AxisNames = (PREFILL_KV_BATCH, PREFILL_LENGTH, KV_HEAD, KV_HEAD_DIM),
      query_axis_names: AxisNames = (KV_BATCH, LENGTH, KV_HEAD, KV_HEAD_DIM),
      key_axis_names: AxisNames = (KV_BATCH, LENGTH, KV_HEAD, KV_HEAD_DIM),
      value_axis_names: AxisNames = (KV_BATCH, LENGTH, KV_HEAD, KV_HEAD_DIM),
      input_axis_names: AxisNames = (BATCH_ATTN, LENGTH, EMBED),
      out_axis_names: AxisNames = (BATCH_ATTN, LENGTH, HEAD, D_KV),
      prefill_input_axis_names: AxisNames = (PREFILL_KV_BATCH, PREFILL_LENGTH, EMBED),
      decode_input_axis_names: AxisNames = (DECODE_BATCH, DECODE_LENGTH, EMBED),
      prefill_out_axis_names: AxisNames = (PREFILL_KV_BATCH, PREFILL_LENGTH, HEAD, D_KV),
      decode_out_axis_names: AxisNames = (DECODE_BATCH, DECODE_LENGTH, HEAD, D_KV),
      prefill_cache_axis_order: AxisIdxes = (1, 2, 0, 3),
      ar_cache_axis_order: AxisIdxes = (1, 2, 0, 3),
      compute_axis_order: AxisIdxes = (0, 1, 2, 3),
      reshape_q: bool = False,
      is_nope_layer: bool = False,
      is_vision: bool = False,
      model_mode: str = MODEL_MODE_TRAIN,
      q_lora_rank: int = 0,
      kv_lora_rank: int = 512,
      qk_nope_head_dim: int = 128,
      qk_rope_head_dim: int = 64,
      v_head_dim: int = 128,
      max_position_embeddings: int = 4096 * 4,
      original_max_position_embeddings: int = 4096,
      mscale: float = 1.0,  # scaling factor for softmax
      rope_factor: float = 40.0,  # rotary embedding factor
      name: str | None = None,
      is_shared_layer: bool = False,
      served_group_size: int = 1,
      rngs: Optional[nnx.Rngs] = None,
      mla_use_output_gate: bool = False,
      lora_norm_epsilon: float | None = None,
  ):
    """Initializes the MLA module.

    Args:
      config: The model configuration.
      ... and other configuration parameters for MLA attention.
      is_nope_layer: If True, the rotary transform is skipped for the `qk_rope_head_dim`
        slices of the query and key (the slices are still projected and attended over).
      rngs: The random number generators for initialization, passed by the nnx.to_linen wrapper.
      mla_use_output_gate: If True, adds a per-head sigmoid output gate before the output
        projection: `out = out_proj(attn * sigmoid(g_proj(inputs_q)))`.
      lora_norm_epsilon: Optional epsilon override for the `q_norm` and `kv_norm` low-rank
        RMSNorms; defaults to `config.normalization_layer_epsilon` when None.
    """
    base_kv_cache = config.attention != "paged" and config.mla_naive_kvcache

    # Setting these before call to super because a field is used in super
    self.use_absorbed_mqa = getattr(config, "use_mla_absorbed_mqa", False)
    self.q_lora_rank = q_lora_rank
    self.kv_lora_rank = kv_lora_rank
    self.qk_nope_head_dim = qk_nope_head_dim
    self.qk_rope_head_dim = qk_rope_head_dim
    self.v_head_dim = v_head_dim
    self.max_position_embeddings = max_position_embeddings
    self.original_max_position_embeddings = original_max_position_embeddings
    self.mscale = mscale
    self.rope_factor = rope_factor
    self.use_output_gate = mla_use_output_gate
    self.lora_norm_epsilon = config.normalization_layer_epsilon if lora_norm_epsilon is None else lora_norm_epsilon

    self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

    super().__init__(
        config=config,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_target_length=max_target_length,
        mesh=mesh,
        attention_kernel=attention_kernel,
        inputs_q_shape=inputs_q_shape,
        inputs_kv_shape=inputs_kv_shape,
        dtype=dtype,
        weight_dtype=weight_dtype,
        max_prefill_predict_length=max_prefill_predict_length,
        dropout_rate=dropout_rate,
        kernel_init=kernel_init,
        float32_qk_product=float32_qk_product,
        float32_logits=float32_logits,
        quant=quant,
        kv_quant=kv_quant,
        attention_type=attention_type,
        attn_logits_soft_cap=attn_logits_soft_cap,
        sliding_window_size=sliding_window_size,
        use_ragged_attention=use_ragged_attention,
        ragged_block_size=ragged_block_size,
        use_qk_norm=use_qk_norm,
        query_pre_attn_scalar=query_pre_attn_scalar,
        use_bias_in_projections=use_bias_in_projections,
        temperature_tuning=temperature_tuning,
        temperature_tuning_scale=temperature_tuning_scale,
        temperature_tuning_floor_scale=temperature_tuning_floor_scale,
        prefill_query_axis_names=prefill_query_axis_names,
        prefill_key_axis_names=prefill_key_axis_names,
        prefill_value_axis_names=prefill_value_axis_names,
        query_axis_names=query_axis_names,
        key_axis_names=key_axis_names,
        value_axis_names=value_axis_names,
        input_axis_names=input_axis_names,
        out_axis_names=out_axis_names,
        prefill_input_axis_names=prefill_input_axis_names,
        decode_input_axis_names=decode_input_axis_names,
        prefill_out_axis_names=prefill_out_axis_names,
        decode_out_axis_names=decode_out_axis_names,
        prefill_cache_axis_order=prefill_cache_axis_order,
        ar_cache_axis_order=ar_cache_axis_order,
        compute_axis_order=compute_axis_order,
        reshape_q=reshape_q,
        is_nope_layer=is_nope_layer,
        is_vision=is_vision,
        model_mode=model_mode,
        base_kv_cache=base_kv_cache,
        rngs=rngs,
    )

    # Initialize Indexer
    self.use_indexer = config.use_indexer
    self.is_shared_layer = is_shared_layer
    self.served_group_size = served_group_size
    if config.use_index_share:
      pattern = index_share_utils.parse_index_share_pattern(config.index_share_pattern, config.num_decoder_layers)
      self._index_share_schedule: Optional[tuple[tuple[bool, ...], tuple[float, ...]]] = (
          tuple(role == "F" for role in pattern),
          tuple(float(g) for g in index_share_utils.get_served_group_sizes(pattern)),
      )
    else:
      self._index_share_schedule = None
    # Under `scan_layers=True`, Shared (S) layer indexer parameters are retained for PyTree
    # homogeneity across the scanned stack: they are never executed and receive zero gradient,
    # still carry optimizer state and weight decay during training, and are dropped on HF export
    # and on the unscanned pruned unroll (`scan_layers=False` with `prune_shared_indexers=True`).
    is_pruned = (
        config.use_index_share and config.prune_shared_indexers and not config.scan_layers and self.is_shared_layer
    )
    if self.use_indexer and not is_pruned:
      # Need two versions of rope: MLA uses rope_interleave, while Indexer uses indexer_rope_interleave.
      indexer_rope = copy.copy(self.rotary_embedding)
      indexer_rope.interleave = config.indexer_rope_interleave
      self.indexer = Indexer(
          config,
          rngs=rngs,
          rotary_embedding=indexer_rope,
          kernel_init=kernel_init,
          quant=quant,
          model_mode=model_mode,
          mesh=self.mesh,
      )
      self.IndexerKVCache_0 = self.init_indexer_cache(inputs_kv_shape) if model_mode != MODEL_MODE_TRAIN else None
    else:
      self.indexer = None
      self.IndexerKVCache_0 = None

    # Module attribute names must match names previously passed to Linen for checkpointing
    self.MlaKVCache_0 = self.init_mla_kv_caches(inputs_kv_shape) if model_mode != MODEL_MODE_TRAIN else None

  def init_indexer_cache(self, inputs_kv_shape: Tuple):
    """Initializes Indexer Cache."""
    batch_size, _, _ = inputs_kv_shape
    # Use standard KVCache to store keys. Values are unused but required by KVCache API.
    # KVCache expects key_heads and value_heads. Since k is shared (MQA-like for Indexer),
    # we use key_heads=1, value_heads=1.
    return kvcache.KVCache(
        max_prefill_length=self.max_prefill_predict_length,
        max_target_length=self.max_target_length,
        batch=batch_size,
        key_seq_len=PLACEHOLDER_SEQ_LEN,
        value_seq_len=PLACEHOLDER_SEQ_LEN,
        key_heads=1,
        value_heads=1,
        key_head_size=self.config.indexer_head_dim,
        value_head_size=self.config.indexer_head_dim,
        dtype=self.dtype,
        kv_quant=None,  # Quantization is not yet supported by the indexer.
        prefill_cache_logical_axis_names=(CACHE_BATCH_PREFILL, CACHE_SEQUENCE, CACHE_HEADS_NONE, CACHE_KV),
        cache_logical_axis_names=(CACHE_BATCH, CACHE_SEQUENCE, CACHE_HEADS_NONE, CACHE_KV),
        prefill_cache_axis_order=(1, 2, 0, 3),
        ar_cache_axis_order=(1, 2, 0, 3),
        use_chunked_prefill=self.config.use_chunked_prefill,
        model_mode=self.model_mode,
        rngs=self.rngs,
    )

  def _init_projections(self, inputs_q_shape: Tuple, inputs_kv_shape: Tuple) -> None:
    """Initializes the MLA-specific projections."""
    # Assert required configuration parameters for MLA attention.
    assert (
        self.config.attention_type == AttentionType.MLA.value
    ), f"MLA requires MLA attention type {AttentionType.MLA.value}"
    assert self.kv_lora_rank > 0, "KV LoRA rank must be > 0"
    assert self.qk_nope_head_dim > 0, "QK NoPe head dim must be > 0"
    assert self.qk_rope_head_dim > 0, "QK RoPE head dim must be > 0"
    assert self.v_head_dim > 0, "V head dim must be > 0"
    assert self.num_query_heads == self.num_kv_heads, "MLA requires equal number of query and kv heads"
    assert not self.config.fused_qkv, "Fused QKV is not supported for MLA"

    if self.q_lora_rank == 0:
      # Standard Q projection (without LoRA).
      self.query = DenseGeneral(
          in_features_shape=self.config.emb_dim,
          out_features_shape=(self.num_query_heads, self.qk_head_dim),
          axis=-1,
          kernel_init=self.kernel_init,
          kernel_axes=("embed_attn", "q_heads", "kv"),
          dtype=self.dtype,
          weight_dtype=self.weight_dtype,
          quant=self.quant,
          matmul_precision=self.config.matmul_precision,
          shard_mode=self.config.shard_mode,
          weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
          rngs=self.rngs,
      )
    else:
      # LoRA path for Q.
      self.wq_a = DenseGeneral(
          in_features_shape=self.config.emb_dim,
          out_features_shape=self.q_lora_rank,
          axis=-1,
          kernel_init=self.kernel_init,
          kernel_axes=("embed_attn", "q_lora_up_proj"),
          dtype=self.dtype,
          weight_dtype=self.weight_dtype,
          quant=self.quant,
          matmul_precision=self.config.matmul_precision,
          shard_mode=self.config.shard_mode,
          weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
          rngs=self.rngs,
      )
      self.q_norm = RMSNorm(
          num_features=self.q_lora_rank,
          dtype=self.config.dtype,
          weight_dtype=self.config.weight_dtype,
          epsilon=self.lora_norm_epsilon,
          kernel_axes=("norm",),
          rngs=self.rngs,
      )
      self.wq_b = DenseGeneral(
          in_features_shape=self.q_lora_rank,
          out_features_shape=(self.num_query_heads, self.qk_head_dim),
          axis=-1,
          kernel_init=self.kernel_init,
          kernel_axes=("q_lora", "q_heads", "kv"),
          dtype=self.dtype,
          weight_dtype=self.weight_dtype,
          quant=self.quant,
          matmul_precision=self.config.matmul_precision,
          shard_mode=self.config.shard_mode,
          weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
          rngs=self.rngs,
      )

    # KV LoRA path.
    self.wkv_a = DenseGeneral(
        in_features_shape=self.config.emb_dim,
        out_features_shape=self.kv_lora_rank + self.qk_rope_head_dim,
        axis=-1,
        kernel_init=self.kernel_init,
        kernel_axes=("embed_attn", "kv_lora_up_proj"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        quant=self.quant,
        matmul_precision=self.config.matmul_precision,
        shard_mode=self.config.shard_mode,
        weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
        rngs=self.rngs,
    )
    self.kv_norm = RMSNorm(
        num_features=self.kv_lora_rank,
        dtype=self.config.dtype,
        weight_dtype=self.config.weight_dtype,
        epsilon=self.lora_norm_epsilon,
        kernel_axes=("norm",),
        rngs=self.rngs,
    )
    self.wkv_b = DenseGeneral(
        in_features_shape=self.kv_lora_rank,
        out_features_shape=(
            self.num_query_heads,
            (self.qk_nope_head_dim + self.v_head_dim),
        ),
        axis=-1,
        kernel_init=self.kernel_init,
        kernel_axes=("kv_lora", "kv_heads", "kv_head_dim"),
        dtype=self.dtype,
        weight_dtype=self.weight_dtype,
        quant=self.quant,
        matmul_precision=self.config.matmul_precision,
        shard_mode=self.config.shard_mode,
        weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
        rngs=self.rngs,
    )

    # Set softmax scaling.
    self.softmax_scale = self.qk_head_dim**-0.5
    # YaRN mscale only applies to rotary layers; NoPE layers use plain qk_head_dim**-0.5 (as in HF Kimi).
    if not self.is_nope_layer and self.max_position_embeddings > self.original_max_position_embeddings:
      mscale = 0.1 * self.mscale * math.log(self.rope_factor) + 1.0
      self.softmax_scale = self.softmax_scale * mscale * mscale

    if self.use_output_gate:
      self.g_proj = DenseGeneral(
          in_features_shape=self.config.emb_dim,
          out_features_shape=(self.num_query_heads, self.v_head_dim),
          axis=-1,
          kernel_init=self.kernel_init,
          kernel_axes=("embed_attn", "q_heads", "kv"),
          dtype=self.dtype,
          weight_dtype=self.weight_dtype,
          quant=self.quant,
          matmul_precision=self.config.matmul_precision,
          shard_mode=self.config.shard_mode,
          weight_grad_in_kernel_order=self.config.dense_weight_grad_in_kernel_order,
          rngs=self.rngs,
      )
    # No `else: self.g_proj = None`: NNX would register `g_proj` as a static attribute, and subclasses
    # that assign their own gate (e.g. `MingMLA`) could no longer set it. `mla_apply` checks
    # `self.use_output_gate` before touching `g_proj`.

    self.out = self.init_out_w(output_dim=inputs_q_shape[-1])

  def _attention_op_num_kv_heads(self) -> int:
    if self.use_absorbed_mqa:
      return 1
    return self.num_kv_heads

  @property
  def out_head_dim(self) -> int:
    return self.v_head_dim

  def _absorbed_weights(self, dtype: DType) -> tuple[Array, Array]:
    """Splits wkv_b kernel cleanly into W_UK and W_UV with logical sharding."""
    w_uk, w_uv = jnp.split(self.wkv_b.kernel.astype(dtype), [self.qk_nope_head_dim], axis=-1)
    w_uk = self._maybe_shard_with_logical(w_uk, ("kv_lora", "q_heads", None))
    w_uv = self._maybe_shard_with_logical(w_uv, ("kv_lora", "q_heads", None))
    return w_uk, w_uv

  def absorb_query(self, q_nope: Array, q_pe: Array, w_uk: Optional[Array] = None) -> Array:
    """Absorbs W_UK into Query: Q_absorbed = Q_nope @ W_UK -> [B, T, H, D_c + D_rope]."""
    if w_uk is None:
      w_uk, _ = self._absorbed_weights(q_nope.dtype)
    q_absorbed = jnp.einsum("bthd, chd -> bthc", q_nope, w_uk, precision=self.config.matmul_precision)
    q_absorbed = q_absorbed.astype(q_nope.dtype)
    q_absorbed = self._maybe_shard_with_logical(
        q_absorbed, ("activation_batch", "activation_length", "activation_heads", None)
    )
    return jnp.concatenate([q_absorbed, q_pe], axis=-1)

  def get_kv_latent(self, low_rank_main: Array, key_rope: Array) -> tuple[Array, Array]:
    """Constructs 1-head compressed latent KV: [B, S, 1, D_c + D_rope] and value [B, S, 1, D_c]."""
    c_kv = low_rank_main[:, :, None, :]
    key = jnp.concatenate([c_kv, key_rope], axis=-1)
    return key, c_kv

  def absorb_output(self, out_latent: Array, w_uv: Optional[Array] = None) -> Array:
    """Absorbs W_UV into Output: O = O_latent @ W_UV -> [B, T, H, D_v]."""
    if w_uv is None:
      _, w_uv = self._absorbed_weights(out_latent.dtype)
    out = jnp.einsum("bthc, chv -> bthv", out_latent, w_uv, precision=self.config.matmul_precision)
    out = out.astype(out_latent.dtype)
    return self._maybe_shard_with_logical(
        out, ("activation_batch", "activation_length", "activation_heads", "activation_kv")
    )

  def _build_key_value(self, low_rank_main: Array, key_rope: Array, model_mode: str) -> tuple[Array, Array]:
    """Dispatches key and value construction based on absorption mode."""
    if self.use_absorbed_mqa:
      return self.get_kv_latent(low_rank_main, key_rope)
    return self.mla_get_key_value(low_rank_main, key_rope, model_mode)

  def mla_query_projection(
      self, inputs_q: Array, inputs_positions: Array, model_mode
  ) -> tuple[jax.Array, Optional[jax.Array]]:
    """Query projection for MLA, e.g. includes LoRA if q_lora_rank > 0."""
    # specify query logical name
    if model_mode == MODEL_MODE_PREFILL:
      query_logical_name = self.prefill_query_axis_names
      wqa_logical_name = (PREFILL_KV_BATCH, PREFILL_LENGTH, Q_LORA_UP_PROJ)
    else:
      query_logical_name = self.query_axis_names
      wqa_logical_name = (KV_BATCH, LENGTH, Q_LORA_UP_PROJ)
    query_sharding = create_sharding(self.mesh, query_logical_name)
    wqa_out_sharding = create_sharding(self.mesh, wqa_logical_name)
    # Set softmax scaling.
    self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
    self.softmax_scale = self.qk_head_dim**-0.5
    # YaRN mscale only applies to rotary layers; NoPE layers use plain qk_head_dim**-0.5 (as in HF Kimi).
    if not self.is_nope_layer and self.max_position_embeddings > self.original_max_position_embeddings:
      mscale = 0.1 * self.mscale * math.log(self.rope_factor) + 1.0
      self.softmax_scale = self.softmax_scale * mscale * mscale

    # Low-rank latent vector for queries. This is also accessed by indexer.
    low_rank_q = None

    if self.q_lora_rank == 0:
      q = self.query(inputs_q, out_sharding=query_sharding)
      q_nope, q_pe = jnp.split(q, [self.qk_nope_head_dim], axis=-1)
    else:
      # LoRA path
      low_rank_q = self.wq_a(inputs_q, out_sharding=wqa_out_sharding)  # [B, L, q_lora_rank]
      low_rank_q = checkpoint_name(low_rank_q, "query_wa_proj")
      low_rank_q = self.q_norm(low_rank_q)  # RMSNorm on low rank
      low_rank_q = checkpoint_name(low_rank_q, "mla_q")
      if self.config.use_sliced_mla_proj and (
          self.wq_b.quant is None or getattr(self.wq_b.quant, "supports_sliced_contraction", False) is True
      ):
        q_nope = self.wq_b(
            low_rank_q,
            out_sharding=query_sharding,
            slice_bounds=(0, self.qk_nope_head_dim),
        )  # [B, L, n_heads, qk_nope_head_dim]
        q_pe = self.wq_b(
            low_rank_q,
            out_sharding=query_sharding,
            slice_bounds=(self.qk_nope_head_dim, self.qk_head_dim),
        )  # [B, L, n_heads, qk_rope_head_dim]
      else:
        q = self.wq_b(low_rank_q, out_sharding=query_sharding)  # [B, L, n_heads, qk_head_dim]
        q_nope, q_pe = jnp.split(q, [self.qk_nope_head_dim], axis=-1)

    # Partial RoPE: Split into non-positional and rotary parts.
    # last dimension: qk_nope_head_dim, qk_rope_head_dim
    q_nope = self._maybe_shard_with_logical(q_nope, query_logical_name)
    # NoPE layers (e.g. Kimi-K3) still carry a `qk_rope_head_dim` slice through the
    # projections, but never apply the rotary transform to it.
    if not self.is_nope_layer:
      q_pe = self.apply_rotary_embedding(q_pe, inputs_positions=inputs_positions)
    q_pe = self._maybe_shard_with_logical(q_pe, query_logical_name)
    # Query projection is scaled by self.softmax_scale to be consistent MaxText implementation.
    # DeepSeek v3 was doing it in attention score computation.
    if self.use_absorbed_mqa:
      query = self.absorb_query(q_nope, q_pe) * self.softmax_scale
      query_logical_name = query_logical_name[:-1] + (None,)
    else:
      query = jnp.concatenate([q_nope, q_pe], axis=-1) * self.softmax_scale

    query = self._maybe_shard_with_logical(query, query_logical_name)
    if self._hybrid_ulysses_active(model_mode):
      # Single AllToAll (seq <-> heads) across context axis so each CP rank holds full seq for H/CP heads.
      # Placed here (symmetric with `mla_kv_projection`) so MLA subclasses overriding `__call__` stay in sync.
      query = self._reshard_hybrid_ulysses_query(query, query_logical_name)
    return query, low_rank_q

  def _reshard_hybrid_ulysses_query(self, query: Array, query_logical_name: AxisNames) -> Array:
    """Reshards `query` from sequence-sharded to head-sharded, optionally quantizing backward `dQ` to FP8."""
    q_head_sh = self._hybrid_ulysses_head_sharding(BATCH_ATTN)
    if self.config.mla_ulysses_quantize_out_a2a:
      bwd_s = float(quantizations.get_static_scale(jnp.float8_e5m2, self.config.bwd_quantization_calibration_method))
      q_seq_sh = create_sharding(self.mesh, query_logical_name)
      sm = self.config.shard_mode
      dbg = self.config.debug_sharding

      @jax.custom_vjp
      def _ulysses_q_fp8_bwd_a2a(x):
        return maybe_shard_with_name(x, q_head_sh, sm, dbg)

      def _ulysses_q_fp8_bwd_a2a_fwd(x):
        return _ulysses_q_fp8_bwd_a2a(x), None

      def _ulysses_q_fp8_bwd_a2a_bwd(_, g):
        bfmax = float(jnp.finfo(jnp.float8_e5m2).max)
        qg = jnp.clip(g.astype(jnp.float32) * (1.0 / bwd_s), -bfmax, bfmax).astype(jnp.float8_e5m2)
        if sm != ShardMode.EXPLICIT:
          qg = jax.lax.optimization_barrier(maybe_shard_with_name(qg, q_head_sh, sm, dbg))
        qg = maybe_shard_with_name(qg, q_seq_sh, sm, dbg)
        return ((qg.astype(jnp.float32) * bwd_s).astype(g.dtype),)

      _ulysses_q_fp8_bwd_a2a.defvjp(_ulysses_q_fp8_bwd_a2a_fwd, _ulysses_q_fp8_bwd_a2a_bwd)
      return _ulysses_q_fp8_bwd_a2a(query)
    return maybe_shard_with_name(query, q_head_sh, self.config.shard_mode, self.config.debug_sharding)

  def _reshard_hybrid_ulysses_out(self, out: Array, out_logical_name: AxisNames, model_mode) -> Array:
    """Reshards attention output `O` from head-sharded to sequence-sharded, optionally quantizing `O`/`dO` to FP8."""
    if self._hybrid_ulysses_active(model_mode) and self.config.mla_ulysses_quantize_out_a2a:
      act_s = float(quantizations.get_static_scale(jnp.float8_e4m3fn, self.config.act_quantization_calibration_method))
      bwd_s = float(quantizations.get_static_scale(jnp.float8_e5m2, self.config.bwd_quantization_calibration_method))
      out_sh = create_sharding(self.mesh, out_logical_name)
      in_sh = self._hybrid_ulysses_head_sharding(BATCH_ATTN)
      sm = self.config.shard_mode
      dbg = self.config.debug_sharding

      @jax.custom_vjp
      def _ulysses_out_fp8_a2a(x):
        fmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
        q = jnp.clip(x.astype(jnp.float32) * (1.0 / act_s), -fmax, fmax).astype(jnp.float8_e4m3fn)
        if sm != ShardMode.EXPLICIT:
          q = jax.lax.optimization_barrier(maybe_shard_with_name(q, in_sh, sm, dbg))
        q = maybe_shard_with_name(q, out_sh, sm, dbg)
        return (q.astype(jnp.float32) * act_s).astype(x.dtype)

      def _ulysses_out_fp8_a2a_fwd(x):
        return _ulysses_out_fp8_a2a(x), None

      def _ulysses_out_fp8_a2a_bwd(_, g):
        bfmax = float(jnp.finfo(jnp.float8_e5m2).max)
        qg = jnp.clip(g.astype(jnp.float32) * (1.0 / bwd_s), -bfmax, bfmax).astype(jnp.float8_e5m2)
        if sm != ShardMode.EXPLICIT:
          qg = jax.lax.optimization_barrier(maybe_shard_with_name(qg, out_sh, sm, dbg))
        qg = maybe_shard_with_name(qg, in_sh, sm, dbg)
        return ((qg.astype(jnp.float32) * bwd_s).astype(g.dtype),)

      _ulysses_out_fp8_a2a.defvjp(_ulysses_out_fp8_a2a_fwd, _ulysses_out_fp8_a2a_bwd)
      return _ulysses_out_fp8_a2a(out)
    return self._maybe_shard_with_logical(out, out_logical_name)

  def _hybrid_ulysses_active(self, model_mode) -> bool:
    """Returns True when MLA-Aware Hybrid Ulysses CP is active for this call."""
    if not getattr(self.config, "mla_hybrid_ulysses", False) or model_mode != MODEL_MODE_TRAIN or self.mesh is None:
      return False
    if get_logical_axis_rules():
      return self.attention_op._context_parallel_size() > 1  # pylint: disable=protected-access
    q_seq_axes = logical_to_mesh_axes((Q_LENGTH,), mesh=self.mesh, rules=self.config.logical_axis_rules)[0]
    if q_seq_axes is None:
      return False
    axes = (q_seq_axes,) if isinstance(q_seq_axes, str) else q_seq_axes
    cp_size = 1
    for ax in axes:
      if ax is not None and ax != self.config.ulysses_context_sharding:
        cp_size *= int(self.mesh.shape.get(ax, 1))
    return cp_size > 1

  def _hybrid_ulysses_head_sharding(self, batch_logical: str, head_logical: str = HEAD) -> NamedSharding:
    """Sharding `[B, S_full, (head_axes, context), D]` for MLA-Aware Hybrid Ulysses."""
    batch_spec, head_spec = create_sharding(self.mesh, (batch_logical, head_logical)).spec
    ctx_axis = self.config.context_sharding
    if head_spec is None:
      combined_head = ctx_axis
    elif isinstance(head_spec, tuple):
      combined_head = head_spec if ctx_axis in head_spec else (*head_spec, ctx_axis)
    else:
      combined_head = head_spec if head_spec == ctx_axis else (head_spec, ctx_axis)
    return jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(batch_spec, None, combined_head, None))

  def mla_get_key_value(self, low_rank_main, key_rope, model_mode):
    """get (key,value) pair from mla"""
    if model_mode == MODEL_MODE_PREFILL:
      key_logical_name = self.prefill_key_axis_names
      value_logical_name = self.prefill_value_axis_names
    else:
      key_logical_name = self.key_axis_names
      value_logical_name = self.value_axis_names

    use_hybrid_ulysses = self._hybrid_ulysses_active(model_mode)
    if use_hybrid_ulysses:
      wkva_out_sharding = self._hybrid_ulysses_head_sharding(KV_BATCH)
    else:
      wkva_out_sharding = create_sharding(self.mesh, key_logical_name)
    if self.config.use_sliced_mla_proj and (
        self.wkv_b.quant is None or getattr(self.wkv_b.quant, "supports_sliced_contraction", False) is True
    ):
      key_nope = self.wkv_b(
          low_rank_main,
          out_sharding=wkva_out_sharding,
          slice_bounds=(0, self.qk_nope_head_dim),
      )  # [B, L, n_heads, qk_nope_head_dim]
      value = self.wkv_b(
          low_rank_main,
          out_sharding=wkva_out_sharding,
          slice_bounds=(
              self.qk_nope_head_dim,
              self.qk_nope_head_dim + self.v_head_dim,
          ),
      )  # [B, L, n_heads, v_head_dim]
    else:
      kv_out = self.wkv_b(low_rank_main, out_sharding=wkva_out_sharding)
      # Split kv_out into key_nope and value parts.
      key_nope, value = jnp.split(kv_out, [self.qk_nope_head_dim], axis=-1)
    key_rope = jnp.broadcast_to(key_rope, (key_nope.shape[0], key_nope.shape[1], self.num_query_heads, key_rope.shape[3]))
    if use_hybrid_ulysses:
      key_nope = maybe_shard_with_name(key_nope, wkva_out_sharding, self.config.shard_mode, self.config.debug_sharding)
      key_rope = maybe_shard_with_name(key_rope, wkva_out_sharding, self.config.shard_mode, self.config.debug_sharding)
    else:
      key_nope = self._maybe_shard_with_logical(key_nope, key_logical_name)
      key_rope = self._maybe_shard_with_logical(key_rope, key_logical_name)

    key = jnp.concatenate([key_nope, key_rope], axis=-1)

    if use_hybrid_ulysses:
      key = maybe_shard_with_name(key, wkva_out_sharding, self.config.shard_mode, self.config.debug_sharding)
      value = maybe_shard_with_name(value, wkva_out_sharding, self.config.shard_mode, self.config.debug_sharding)
    else:
      key = self._maybe_shard_with_logical(key, key_logical_name)
      value = self._maybe_shard_with_logical(value, value_logical_name)
    return key, value

  def init_mla_kv_caches(self, inputs_kv_shape: Tuple):
    """Initializes MlaKVCache.

    Args:
      inputs_kv_shape: Key/value inputs shape for initialization.

    Returns:
      An MlaKVCache module instance.

    Raises:
      ValueError: If the configuration is invalid.

    """
    batch_size, _, _ = inputs_kv_shape
    # During initialization, seq_len of inputs_kv is max_target_length,
    # which is not always correct for some functions in MlaKVCache.
    # However, MlaKVCache internal cache shapes are based on max_prefill_length
    # and max_target_length, not the passed seq_len.
    # We can use a placeholder value. The correct fix might involve refactoring
    # MlaKVCache.

    return kvcache.MlaKVCache(
        max_prefill_length=self.max_prefill_predict_length,
        max_target_length=self.max_target_length,
        batch=batch_size,
        key_seq_len=PLACEHOLDER_SEQ_LEN,
        value_seq_len=PLACEHOLDER_SEQ_LEN,
        key_head_size=self.kv_lora_rank,
        value_head_size=self.qk_rope_head_dim,
        dtype=self.dtype,
        kv_quant=self.kv_quant,
        prefill_cache_axis_order=self.prefill_cache_axis_order,
        ar_cache_axis_order=self.ar_cache_axis_order,
        model_mode=self.model_mode,
        use_chunked_prefill=self.config.use_chunked_prefill,
        rngs=self.rngs,
    )

  def update_mla_kv_caches(self, low_rank_main, key_rope, decoder_segment_ids, model_mode, previous_chunk=None):
    """Updates the MLA (Multi-Head Latent Attention) KV caches.

    This method is specific to the MLA attention mechanism. It calls the
    `mla_kv_cache_as_linen` module to update and retrieve the caches, which
    store latent representations (`low_rank_main`) and RoPE-applied keys
    (`key_rope`). It then reconstructs the full key and value tensors from
    the cached components.

    Args:
      low_rank_main: The main latent component of the key.
      key_rope: The RoPE-applied component of the key.
      decoder_segment_ids: Segment IDs for decoder masking.
      model_mode: The operational mode ('train', 'prefill', 'autoregressive').
      previous_chunk: Information about previously processed chunks, for
        chunked prefill.

    Returns:
      A list containing two elements:
      - The prefill key-value cache, reconstructed from the MLA cache, or None.
      - The autoregressive key-value cache, reconstructed from the MLA cache, or None.
    """

    prefill_mla_cache, ar_mla_cache = self.MlaKVCache_0(
        key_latent=low_rank_main,
        key_rope=key_rope,
        decoder_segment_ids=decoder_segment_ids,
        model_mode=model_mode,
        use_ragged_attention=self.use_ragged_attention,
        previous_chunk=previous_chunk,
    )

    if prefill_mla_cache:
      low_rank_main, key_rope, decoder_segment_ids = prefill_mla_cache
      key, value = self._build_key_value(low_rank_main, key_rope, model_mode)
      prefill_kv_cache = key, value, decoder_segment_ids
    else:
      prefill_kv_cache = None

    if ar_mla_cache:
      low_rank_main, key_rope, decoder_segment_ids, lengths = ar_mla_cache
      key, value = self._build_key_value(low_rank_main, key_rope, model_mode)
      ar_kv_cache = key, value, decoder_segment_ids, lengths
    else:
      ar_kv_cache = None
    return [prefill_kv_cache, ar_kv_cache]

  def mla_kv_projection(self, inputs: Array, inputs_positions: Array, decoder_segment_ids, model_mode, previous_chunk):
    """MLA key/value projection with integrated rotary embedding."""
    if model_mode == MODEL_MODE_PREFILL:
      wka_logical_name = (PREFILL_KV_BATCH, PREFILL_LENGTH, KV_LORA_UP_PROJ)
    else:
      wka_logical_name = (KV_BATCH, LENGTH, KV_LORA_UP_PROJ)
    wkva_out_sharding = create_sharding(self.mesh, wka_logical_name)
    low_rank = self.wkv_a(inputs, out_sharding=wkva_out_sharding)
    low_rank = checkpoint_name(low_rank, "kv_wa_proj")
    low_rank_main, low_rank_rope = jnp.split(low_rank, [self.kv_lora_rank], axis=-1)
    low_rank_main = self.kv_norm(low_rank_main)
    low_rank_main = checkpoint_name(low_rank_main, "mla_kv")
    # Apply rotary embedding to key_rope (skipped entirely for NoPE layers).
    key_rope = jnp.expand_dims(low_rank_rope, axis=2)
    if not self.is_nope_layer:
      key_rope = self.apply_rotary_embedding(key_rope, inputs_positions=inputs_positions)

    if self._hybrid_ulysses_active(model_mode):
      # MLA-Aware Hybrid Ulysses: gather compressed [c_kv, k_rope] latents across the context axis
      # before head-sharded wkv_b expansion instead of gathering expanded K/V.
      batch_spec = create_sharding(self.mesh, (KV_BATCH,)).spec[0]
      low_rank_main = maybe_shard_with_name(
          low_rank_main,
          jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(batch_spec, None, None)),
          self.config.shard_mode,
          self.config.debug_sharding,
      )
      key_rope = maybe_shard_with_name(
          key_rope,
          jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(batch_spec, None, None, None)),
          self.config.shard_mode,
          self.config.debug_sharding,
      )

    key, value = self._build_key_value(low_rank_main, key_rope, model_mode)
    cached_values = [None, None]
    if self.config.attention != "paged" and model_mode != MODEL_MODE_TRAIN:
      if self.config.mla_naive_kvcache:
        cached_values = self.update_kv_caches(key, value, decoder_segment_ids, model_mode, previous_chunk)
      else:
        cached_values = self.update_mla_kv_caches(
            low_rank_main, key_rope, decoder_segment_ids, model_mode, previous_chunk
        )

    return key, value, cached_values

  def calculate_indexer_loss(
      self,
      indexer_score: Array,
      query: Array,
      key: Array,
      attention_mask: Optional[Array | None],
      indexer_mask: Array,
      sparse_loss: bool,
      scaling_factor: float,
  ) -> Array:
    """Calculates the indexer KL divergence loss.

    This loss trains the indexer to predict which tokens are important by matching
    the distribution of true attention scores from the main model.

    The target distribution is derived through the following steps:
    1. Compute raw attention scores via Q @ K^T.
    2. Aggregate scores by summing across all attention heads.
    3. Apply L1-normalization across the sequence dimension.

    target_distribution = L1_Normalize(Sum_h(Softmax(Q @ K^T)))

    Reference:
    DeepSeek-V3.2 - https://arxiv.org/pdf/2512.02556

    Args:
      indexer_score: Scores predicted by indexer [batch, q_len, kv_len].
      query: Query tensor from main model [batch, q_len, heads, dim].
      key: Key tensor from main model [batch, kv_len, heads, dim].
      attention_mask: Attention mask [batch, q_len, kv_len] or None.
      indexer_mask: Indexer mask [batch, q_len, kv_len].
      sparse_loss: Whether to use sparse loss.
      scaling_factor: The scaling factor for the loss.

    Returns:
      The computed KL divergence loss.
    """
    # Detach main model components from the computational graph.
    # The indexer should match the main model, but the main model should not be influenced
    # by the indexer's learning progress via this loss in sparse training stage.
    # We also apply this during the Dense Warm-up stage to save compute and memory.
    query = jax.lax.stop_gradient(query)
    key = jax.lax.stop_gradient(key)

    # Ensure indexer_score updates identically in all branches
    if sparse_loss:
      indexer_score = indexer_score + indexer_mask
    indexer_probs = jax.nn.softmax(indexer_score.astype(jnp.float32), axis=-1)

    batch, q_len, _, _ = query.shape
    # is_1_kv_head is True when:
    # 1. use_mla_absorbed_mqa is active: the key is the 1-head compressed latent [B, S, 1, D_c + D_rope].
    # 2. Any single-KV-head configuration (e.g. num_query_heads == 1).
    # In these cases, contracting query against squeezed key [B, S, D] directly ("bthd, bsd -> bhts")
    # avoids materializing a broadcasted [B, S, H, D] key tensor in HBM.
    is_1_kv_head = key.shape[2] == 1

    # Chunk across the 'heads' dimension manually using jax.lax.scan
    # Control the HBM footprint of QK tensor: [batch, q_len, s_len, heads]
    # If set to 0, it falls back to native implementation.
    head_chunk_size = getattr(self.config, "mla_qk_head_chunk_size", 0)
    if head_chunk_size > 0:
      plan = resolve_head_chunk_plan(query, self.config, self.mesh, KV_HEAD, head_chunk_size)
      q_h = reshape_head_chunks(query, plan)

      if is_1_kv_head:
        k_squeezed = key.squeeze(2)  # [b, s, d]
        scan_inputs = {"q": q_h}
      else:
        # Reuse query's chunk plan so q_c and k_c share identical (shards, chunks, local_chunk, head_axes).
        k_h = reshape_head_chunks(key, plan)
        scan_inputs = {"q": q_h, "k": k_h}

      def scan_body_heads(carry, xs):
        q_c = xs["q"]  # [num_head_shards, local_chunk, b, t, d]
        if is_1_kv_head:
          attn_chunk = jnp.einsum(
              "ghbtd, bsd -> gbhts",
              q_c,
              k_squeezed,
              precision=self.config.matmul_precision,
          )
        else:
          k_c = xs["k"]  # [num_head_shards, local_chunk, b, s, d]
          attn_chunk = jnp.einsum(
              "ghbtd, ghbsd -> gbhts",
              q_c,
              k_c,
              precision=self.config.matmul_precision,
          )

        if sparse_loss:
          attn_chunk = attn_chunk + indexer_mask[None, :, None, :, :]
        elif attention_mask is not None:
          attn_chunk = attn_chunk + attention_mask[None, :, None, :, :]

        probs_chunk = jax.nn.softmax(attn_chunk.astype(jnp.float32), axis=-1)
        probs_chunk_sum = jnp.sum(probs_chunk, axis=2)  # [num_head_shards, b, t, s]

        return carry + probs_chunk_sum, None

      init_probs = init_grouped_head_carry(batch, q_len, key.shape[1], plan)
      attention_probs, _ = jax.lax.scan(scan_body_heads, init_probs, scan_inputs)
      attention_probs = finalize_grouped_head_carry(attention_probs, plan)

    else:
      # Native implementation (default) if chunking is disabled
      if is_1_kv_head:
        attention_scores = jnp.einsum(
            "bthd, bsd -> bhts",
            query,
            key.squeeze(2),
            precision=self.config.matmul_precision,
        )
      else:
        attention_scores = jnp.einsum(
            "bthd, bshd -> bhts",
            query,
            key,
            precision=self.config.matmul_precision,
        )
      if sparse_loss:
        attention_scores = attention_scores + indexer_mask[:, None, :, :]
      elif attention_mask is not None:
        attention_scores = attention_scores + attention_mask[:, None, :, :]
      attention_probs = jnp.sum(jax.nn.softmax(attention_scores.astype(jnp.float32), axis=-1), axis=1)
      attention_probs = jax.lax.optimization_barrier(attention_probs)
    # L1 normalize aggregated target distribution
    attention_probs = attention_probs / (jnp.sum(attention_probs, axis=-1, keepdims=True) + EPS)

    # KL Divergence: KL(attention || indexer)
    log_attention_probs = jnp.log(attention_probs + EPS)
    log_indexer_probs = jnp.log(indexer_probs + EPS)
    kl_per_token = attention_probs * (log_attention_probs - log_indexer_probs)
    indexer_loss = jnp.mean(jnp.sum(kl_per_token, axis=-1))

    return indexer_loss * scaling_factor

  def _resolve_indexer_mask_shards(self, batch: int, q_len: int, model_mode: str) -> Optional[tuple[int, int]]:
    """Resolves `(batch_shards, q_shards)` for `[batch, q_len, k_len]` from active logical axis rules.

    Walks each dimension's active mesh axes left-to-right while their cumulative product divides the
    dimension size. Returns `None` if an active sharded axis cannot be evenly factored and leaves a
    local dim > 1 (signaling fallback to `scatter_topk_mask` so `jax.lax.map` does not all-gather a
    partially sharded axis).
    """
    rules = get_logical_axis_rules() or self.config.logical_axis_rules
    rule_names = {rule[0] for rule in rules}
    if model_mode == MODEL_MODE_PREFILL:
      batch_axis = (
          self.prefill_input_axis_names[0]
          if self.prefill_input_axis_names[0] in rule_names
          else (BATCH_ATTN if BATCH_ATTN in rule_names else BATCH)
      )
      q_axis = self.prefill_input_axis_names[1]
    elif model_mode == MODEL_MODE_AUTOREGRESSIVE:
      batch_axis = (
          self.decode_input_axis_names[0]
          if self.decode_input_axis_names[0] in rule_names
          else (BATCH_ATTN if BATCH_ATTN in rule_names else BATCH)
      )
      q_axis = self.decode_input_axis_names[1]
    else:
      batch_axis = self.input_axis_names[0] if self.input_axis_names[0] in rule_names else BATCH
      q_axis = Q_LENGTH if Q_LENGTH in rule_names else self.input_axis_names[1]

    spec = logical_to_mesh_axes((batch_axis, q_axis), mesh=self.mesh, rules=rules)

    def _dim_shards(dim_axes: Any, dim_size: int) -> Optional[int]:
      if dim_axes is None or dim_axes == PartitionSpec.UNCONSTRAINED:
        return 1
      shards = 1
      for axis in mesh_axes_for_dim(dim_axes):
        axis_size = self.mesh.shape[axis]
        if dim_size % (shards * axis_size) == 0:
          shards *= axis_size
        else:
          # Only safe to stop at a compound prefix when it exhausts `dim_size` (`local_dim == 1`,
          # e.g. `fsdp=8, expert=4, batch=8` -> `shards=8`), so nothing on this dim enters `lax.map`.
          return shards if shards == dim_size else None
      return shards

    batch_shards = _dim_shards(spec.partitions[0], batch)
    q_shards = _dim_shards(spec.partitions[1], q_len)
    if batch_shards is None or q_shards is None:
      return None
    return batch_shards, q_shards

  def _reconstruct_indexer_mask(
      self,
      topk_indices: Array,
      kv_len: int,
      attention_mask: Optional[Array],
      internal_padding_mask: Optional[Array],
      model_mode: str = MODEL_MODE_TRAIN,
  ) -> Optional[Array]:
    """Reconstructs [batch, q_len, kv_len] sparse attention mask from compact top-k indices."""
    if kv_len <= self.config.indexer_topk:
      if attention_mask is None and internal_padding_mask is None:
        return None
      indexer_mask = jnp.zeros((topk_indices.shape[0], topk_indices.shape[1], kv_len), dtype=self.dtype)
    else:
      # Tag only the local mask-reconstruction input so remat saves/offloads it regardless
      # of `indexer_mask_exact_topk` without offloading the `topk_indices` carry.
      mask_indices = checkpoint_name(topk_indices, "indexer_cutoff_threshold")
      shards = (
          self._resolve_indexer_mask_shards(topk_indices.shape[0], topk_indices.shape[1], model_mode)
          if self.config.use_fast_index_share_mask and self.config.hardware == "tpu"
          else None
      )
      if shards is not None:
        batch_shards, q_shards = shards
        indexer_mask = _reconstruct_indexer_mask_radix_mxu(
            mask_indices,
            kv_len,
            dtype=self.dtype,
            batch_shards=batch_shards,
            q_shards=q_shards,
        )
      else:
        scatter_out_sharding = jax.typeof(mask_indices).sharding if self.config.shard_mode == ShardMode.EXPLICIT else None
        indexer_mask = scatter_topk_mask(
            mask_indices,
            kv_len=kv_len,
            dtype=self.dtype,
            out_sharding=scatter_out_sharding,
        )

    if attention_mask is not None:
      indexer_mask = indexer_mask + attention_mask
    if internal_padding_mask is not None:
      indexer_mask = indexer_mask + internal_padding_mask[:, None, :]
    return indexer_mask

  def _extract_and_validate_donor_state(
      self,
      cached_indexer_state: Any,
      batch: int,
      q_len: int,
      expected_k: int,
      kv_len: int,
      need_score: bool,
      require_donor: bool,
  ) -> Optional[IndexerShareState]:
    """Validates cross-layer IndexShare donor state and fails fast on missing or mismatched shapes."""
    if cached_indexer_state is None:
      if require_donor:
        raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
      return None

    if not isinstance(cached_indexer_state, tuple) or len(cached_indexer_state) != 2:
      raise ValueError(
          "Expected cached_indexer_state to be a 2-tuple IndexerShareState "
          f"(topk_indices, indexer_score), got {type(cached_indexer_state)}."
      )

    donor_indices, donor_score = cached_indexer_state
    if (
        donor_indices is None
        or not hasattr(donor_indices, "shape")
        or donor_indices.shape != (batch, q_len, expected_k)
        or not jnp.issubdtype(donor_indices.dtype, jnp.integer)
    ):
      got_info = (
          None
          if donor_indices is None
          else (getattr(donor_indices, "shape", None), getattr(donor_indices, "dtype", None))
      )
      raise ValueError(f"Expected cached topk_indices of integer shape {(batch, q_len, expected_k)}, got {got_info}.")

    validated_score = None
    if need_score:
      if donor_score is None or not hasattr(donor_score, "shape") or donor_score.shape != (batch, q_len, kv_len):
        got_score = None if donor_score is None else getattr(donor_score, "shape", None)
        raise ValueError(
            f"Expected cached indexer_score of shape {(batch, q_len, kv_len)} when indexer_loss_scaling_factor > 0, "
            f"got {got_score}."
        )
      validated_score = donor_score.astype(jnp.float32)

    return IndexerShareState(
        topk_indices=donor_indices.astype(jnp.int32),
        indexer_score=validated_score,
    )

  def _apply_index_share(
      self,
      *,
      inputs_q: Array,
      low_rank_q: Optional[Array],
      inputs_kv: Array,
      inputs_positions: Optional[Array],
      query: Array,
      key: Array,
      cached_values: list[Any],
      attention_mask: Optional[Array],
      decoder_segment_ids: Optional[Array],
      previous_chunk: Any,
      model_mode: str,
      cached_indexer_state: Optional[Any],
      layer_idx: Optional[Any],
  ) -> tuple[Optional[Array], IndexerShareState]:
    """Executes Cross-Layer IndexShare for Full (donor) and Shared (consumer) DSA layers."""
    batch, q_len = query.shape[0], query.shape[1]
    active_caches = [c for c in cached_values if c is not None]
    if active_caches:
      kv_len = sum(c[0].shape[1] for c in active_caches)
      cached_s = jnp.concatenate([c[2] for c in active_caches], axis=1)
      internal_padding_mask = jnp.where(cached_s > 0, 0.0, DEFAULT_MASK_VALUE)
    else:
      kv_len = key.shape[1]
      internal_padding_mask = None

    if attention_mask is not None and attention_mask.shape[-1] not in (kv_len, 1):
      raise ValueError(f"Expected attention_mask last dim to be kv_len ({kv_len}) or 1, got {attention_mask.shape}.")

    expected_k = min(self.config.indexer_topk, kv_len)
    need_score = self.config.indexer_loss_scaling_factor > 0.0 and model_mode == MODEL_MODE_TRAIN
    is_dynamic_layer_idx = layer_idx is not None and isinstance(layer_idx, jax.core.Tracer)
    is_static_shared = False

    if is_dynamic_layer_idx:
      if self._index_share_schedule is None:
        raise ValueError("Missing precomputed _index_share_schedule when use_index_share=True.")
    elif layer_idx is not None and self._index_share_schedule is not None:
      static_idx = int(layer_idx)
      is_full_schedule, _ = self._index_share_schedule
      num_layers = len(is_full_schedule)
      if static_idx < 0 or static_idx >= num_layers:
        raise ValueError(f"layer_idx={static_idx} out of bounds for num_decoder_layers={num_layers}.")
      is_static_shared = not is_full_schedule[static_idx]
    else:
      is_static_shared = bool(self.is_shared_layer)

    donor_state = self._extract_and_validate_donor_state(
        cached_indexer_state,
        batch=batch,
        q_len=q_len,
        expected_k=expected_k,
        kv_len=kv_len,
        need_score=need_score,
        require_donor=is_dynamic_layer_idx or is_static_shared,
    )

    def _compute_full_indices_and_score(
        indexer_mod: Optional[Indexer], kv_cache_mod: Any
    ) -> tuple[Array, Optional[Array]]:
      if indexer_mod is None:
        raise ValueError("Full DSA layer requires an initialized self.indexer module.")
      _, indices, score = indexer_mod(
          inputs_q=inputs_q,
          low_rank_q=low_rank_q,
          inputs_kv=inputs_kv,
          inputs_positions=inputs_positions,
          attention_mask=attention_mask,
          decoder_segment_ids=decoder_segment_ids,
          previous_chunk=previous_chunk,
          kv_cache=kv_cache_mod,
          model_mode=model_mode,
      )
      if indices is None or indices.shape != (batch, q_len, expected_k):
        raise ValueError(
            f"Full DSA indexer produced topk_indices of shape {None if indices is None else indices.shape}, "
            f"expected {(batch, q_len, expected_k)}."
        )
      indices = checkpoint_name(indices.astype(jnp.int32), "topk_indices")
      if need_score:
        if score is None or score.shape != (batch, q_len, kv_len):
          raise ValueError(
              f"Full DSA indexer produced indexer_score of shape {None if score is None else score.shape}, "
              f"expected {(batch, q_len, kv_len)}."
          )
        score = score.astype(jnp.float32)
      else:
        score = None
      return indices, score

    if is_dynamic_layer_idx:
      assert donor_state is not None
      assert self._index_share_schedule is not None
      if self.indexer is None:
        raise ValueError("Full DSA layer requires an initialized self.indexer module.")
      is_full_schedule, _ = self._index_share_schedule
      is_full = jnp.asarray(is_full_schedule, dtype=jnp.bool_)[layer_idx]
      active_kv_cache = self.IndexerKVCache_0 if model_mode != MODEL_MODE_TRAIN else None
      use_chunked_prefill = self.config.use_chunked_prefill
      indexer_head_dim = self.config.indexer_head_dim

      def _run_full(indexer_mod: Indexer, kv_cache_mod: Any) -> tuple[Array, Optional[Array]]:
        return _compute_full_indices_and_score(indexer_mod, kv_cache_mod)

      def _run_shared(indexer_mod: Indexer, kv_cache_mod: Any) -> tuple[Array, Optional[Array]]:
        # Discarding Shared (S) layer indexer cache contents here is safe because an S layer
        # never reads its own `IndexerKVCache_0` (it reuses its donor Full layer's `topk_indices`
        # and `indexer_score` from `cached_indexer_state`), and the S-layer cache slots exist
        # solely to keep the scanned layer PyTree homogeneous. In non-chunked prefill, the Full
        # branch (`kv_cache_prefill`) resizes the prefill cache variables to the prompt shape, so
        # the Shared branch zero-fills them to the same shape for both `nnx.cond` branches to agree.
        del indexer_mod
        if kv_cache_mod is not None and model_mode == MODEL_MODE_PREFILL and not use_chunked_prefill:
          expected_k_shape = (q_len, 1, batch, indexer_head_dim)
          cur_k = kv_cache_mod.cached_prefill_key.get_value()
          if cur_k.shape != expected_k_shape:
            z_k = jnp.zeros(expected_k_shape, dtype=cur_k.dtype)
            kv_cache_mod.cached_prefill_key.set_value(z_k)
            kv_cache_mod.cached_prefill_value.set_value(z_k)
          if decoder_segment_ids is not None and kv_cache_mod.cache_prefill_segment_id is not None:
            if kv_cache_mod.cache_prefill_segment_id.get_value().shape != decoder_segment_ids.shape:
              kv_cache_mod.cache_prefill_segment_id.set_value(jnp.zeros_like(decoder_segment_ids))
        return donor_state.topk_indices, donor_state.indexer_score

      topk_indices, indexer_score = nnx.cond(
          is_full,
          _run_full,
          _run_shared,
          self.indexer,
          active_kv_cache,
      )
    elif is_static_shared:
      assert donor_state is not None
      topk_indices = donor_state.topk_indices
      indexer_score = donor_state.indexer_score
    else:
      topk_indices, indexer_score = _compute_full_indices_and_score(self.indexer, self.IndexerKVCache_0)

    indexer_mask = self._reconstruct_indexer_mask(
        topk_indices=topk_indices,
        kv_len=kv_len,
        attention_mask=attention_mask,
        internal_padding_mask=internal_padding_mask,
        model_mode=model_mode,
    )
    new_indexer_state = IndexerShareState(
        topk_indices=topk_indices,
        indexer_score=indexer_score,
    )

    if indexer_mask is not None and need_score and indexer_score is not None:
      # Multi-layer distillation loss for each donor Full layer f and its served group
      # Served(f) = {j : donor(j) == f} (comprising f itself and its downstream Shared layers):
      #   L_f = (indexer_loss_scaling_factor / |Served(f)|) * sum_{j in Served(f)} KL(p_j || q_f)
      # Both Full and Shared layers compute KL(p_j || q_f) against the donor's un-detached
      # `indexer_score` (q_f), scaled by 1 / |Served(f)|. Because `indexer_score` is carried
      # across layers without `stop_gradient` while main-attention `query` and `key` are
      # detached inside `calculate_indexer_loss`, gradients from Shared-layer KL terms route
      # back to the donor Full layer's indexer parameters (and are zero on all other layers'
      # indexer parameters).
      group_size = (
          jnp.asarray(self._index_share_schedule[1], dtype=jnp.float32)[layer_idx]
          if layer_idx is not None and self._index_share_schedule is not None
          else float(self.served_group_size)
      )
      loss_scale = self.config.indexer_loss_scaling_factor / jnp.maximum(group_size, 1.0)
      indexer_loss = self.calculate_indexer_loss(
          indexer_score=indexer_score,
          query=query,
          key=key,
          attention_mask=attention_mask,
          indexer_mask=indexer_mask,
          sparse_loss=self.config.indexer_sparse_training,
          scaling_factor=loss_scale,
      )
      self.indexer_loss = indexer_losses(indexer_loss)

    return indexer_mask, new_indexer_state

  def __call__(
      self,
      inputs_q: Array,
      inputs_kv: Array,
      inputs_positions: Array | None = None,
      decoder_segment_ids: Array | None = None,
      out_sharding: NamedSharding | None = None,
      *,
      model_mode: str = MODEL_MODE_TRAIN,
      deterministic: bool = False,
      previous_chunk: Any = None,
      slot: Optional[int] = None,
      bidirectional_mask: Optional[Any] = None,
      rope_kwargs: dict | None = None,
      kv_cache: Optional[Array] = None,
      attention_metadata: Optional[dict[str, Any]] = None,
      cached_indexer_state: Optional[Any] = None,
      layer_idx: Optional[Any] = None,
      return_indexer_state: bool = False,
  ) -> tuple[Array, Optional[Array]] | tuple[Array, Optional[Array], Optional[IndexerShareState]]:
    """Forward pass for MLA, reusing `AttentionOp` for the actual attention.

    Args:
      inputs_q: Query input [batch, q_length, embed_dim].
      inputs_kv: KV input   [batch, kv_length, embed_dim].
      inputs_positions: Positions for rotary embeddings or similar.
      decoder_segment_ids: Segment IDs for masking, if any.
      model_mode: "train", "prefill", or "autoregressive".
      deterministic: Disables dropout if set to True.
      previous_chunk: Information about previously processed chunks for chunked prefill.
      slot: The batch slot index for paged attention.
      bidirectional_mask: A mask for bidirectional attention, used in multimodal models.
      kv_cache: Optional key-value cache used when serving models with vLLM.
      attention_metadata: Optional attention-related metadata used when serving models with vLLM.
      cached_indexer_state: Optional IndexerShareState from donor F-layer when use_index_share=True.
      layer_idx: Optional layer index for scanned IndexShare role resolution.
      return_indexer_state: Whether to return `new_indexer_state` as a 3rd tuple element.

    Returns:
      `(out, kv_cache)` by default, or `(out, kv_cache, new_indexer_state)` when
      `return_indexer_state=True`, where `out` has shape `[batch, length, embed_dim]`
      and `new_indexer_state` is `None` when `use_index_share` is disabled.
    """
    if model_mode == MODEL_MODE_PREFILL:
      inputs_q = self._maybe_shard_with_logical(inputs_q, self.prefill_input_axis_names)
      inputs_kv = self._maybe_shard_with_logical(inputs_kv, self.prefill_input_axis_names)
      out_logical_name = (PREFILL_KV_BATCH, PREFILL_LENGTH, HEAD, D_KV)
    else:
      inputs_q = self._maybe_shard_with_logical(inputs_q, self.input_axis_names)
      inputs_kv = self._maybe_shard_with_logical(inputs_kv, self.input_axis_names)
      out_logical_name = (BATCH_ATTN, LENGTH, HEAD, D_KV)

    if model_mode != MODEL_MODE_TRAIN and decoder_segment_ids is None:
      decoder_segment_ids = jnp.ones(inputs_q.shape[:2], dtype=jnp.int32)

    query, low_rank_q = self.mla_query_projection(inputs_q, inputs_positions, model_mode)
    if self.config.force_q_layout:
      query = layout.with_layout_constraint(query, DLL(major_to_minor=(0, 2, 3, 1)))
    key, value, cached_values = self.mla_kv_projection(
        inputs_kv, inputs_positions, decoder_segment_ids, model_mode, previous_chunk
    )
    query = checkpoint_name(query, "query_proj")
    key = checkpoint_name(key, "key_proj")
    value = checkpoint_name(value, "value_proj")

    # Indexer Logic
    indexer_mask = None
    new_indexer_state = None
    if self.use_indexer:
      # generate mask: with 0 and large negative, [b, 1, 1, q_len, kv_len] -> [b, q_len, kv_len]
      attention_mask = self.attention_op.generate_attention_mask(
          query,
          key,
          decoder_segment_ids,
          model_mode,
          previous_chunk,
          bidirectional_mask,
          segment_positions=inputs_positions,
      )
      if attention_mask is not None:
        attention_mask = attention_mask.squeeze(axis=(1, 2))
      if not self.config.use_index_share:
        # apply indexer, indexer_mask [b, q_len, kv_len]
        indexer_mask, _, indexer_score = self.indexer(
            inputs_q=inputs_q,
            low_rank_q=low_rank_q,
            inputs_kv=inputs_kv,
            inputs_positions=inputs_positions,
            attention_mask=attention_mask,
            decoder_segment_ids=decoder_segment_ids,
            previous_chunk=previous_chunk,
            kv_cache=self.IndexerKVCache_0,
            model_mode=model_mode,
        )

        if indexer_mask is not None and self.config.indexer_loss_scaling_factor > 0.0:
          indexer_loss = self.calculate_indexer_loss(
              indexer_score=indexer_score,
              query=query,
              key=key,
              attention_mask=attention_mask,
              indexer_mask=indexer_mask,
              sparse_loss=self.config.indexer_sparse_training,
              scaling_factor=self.config.indexer_loss_scaling_factor,
          )
          self.indexer_loss = indexer_losses(indexer_loss)
      else:
        indexer_mask, new_indexer_state = self._apply_index_share(
            inputs_q=inputs_q,
            low_rank_q=low_rank_q,
            inputs_kv=inputs_kv,
            inputs_positions=inputs_positions,
            query=query,
            key=key,
            cached_values=cached_values,
            attention_mask=attention_mask,
            decoder_segment_ids=decoder_segment_ids,
            previous_chunk=previous_chunk,
            model_mode=model_mode,
            cached_indexer_state=cached_indexer_state,
            layer_idx=layer_idx,
        )

    # Check if we need QK Clip stats
    use_qk_clip = self.model_mode == MODEL_MODE_TRAIN and self.config.use_qk_clip

    out = self.attention_op(
        query,
        key,
        value,
        decoder_segment_ids,
        inputs_positions,
        model_mode,
        cached_values,
        indexer_mask=indexer_mask,
        record_max_logits=use_qk_clip,
    )

    if self.use_absorbed_mqa:
      out = self.absorb_output(out)

    out = self._reshard_hybrid_ulysses_out(out, self.out_axis_names, model_mode)
    out = jax.ad_checkpoint.checkpoint_name(out, "attention_out")

    if self.use_output_gate:
      # Matches the HF reference: the sigmoid is computed in the activation dtype.
      g = jax.nn.sigmoid(self.g_proj(inputs_q))
      g = self._maybe_shard_with_logical(g, self.out_axis_names)
      # Tag the gate with the same name so remat policies that save "attention_out" also keep
      # the gate and do not recompute the g_proj GEMM in the backward pass.
      g = jax.ad_checkpoint.checkpoint_name(g, "attention_out")
      out = out * g

    caller_out_sharding = out_sharding
    dot_out_sharding = create_sharding(self.mesh, out_logical_name)
    need_post_reshard = False
    # Batch split hands each microbatch's caller sharding down; follow it with an unreduced dot + reshard.
    if (
        getattr(self.config, "enable_batch_split", False)
        and self.config.shard_mode == ShardMode.EXPLICIT
        and caller_out_sharding is not None
    ):
      in_sharding = getattr(jax.typeof(out), "sharding", None)
      if isinstance(in_sharding, NamedSharding):
        in_parts = in_sharding.spec.partitions + (None,) * max(0, 4 - len(in_sharding.spec.partitions))
        tgt_parts = caller_out_sharding.spec.partitions + (None,) * max(0, 3 - len(caller_out_sharding.spec.partitions))
        if in_parts[:2] != tgt_parts[:2]:

          def _flat_axes(entry):
            if entry is None:
              return ()
            return tuple(entry) if isinstance(entry, (tuple, list)) else (entry,)

          kept = set(_flat_axes(in_parts[0])) | set(_flat_axes(in_parts[1]))
          contract_axes = tuple(
              dict.fromkeys(
                  a for e in in_parts[2:] for a in _flat_axes(e) if self.mesh.shape.get(a, 1) > 1 and a not in kept
              )
          )
          if contract_axes:
            contract_set = frozenset(contract_axes)
            rem_embed = tuple(a for a in _flat_axes(tgt_parts[2]) if a not in contract_set and a not in kept)
            out_embed = None if not rem_embed else (rem_embed[0] if len(rem_embed) == 1 else rem_embed)
            dot_out_sharding = NamedSharding(
                self.mesh,
                jax.sharding.PartitionSpec(in_parts[0], in_parts[1], out_embed, unreduced=contract_set),
            )
            need_post_reshard = True
    out = self.out_projection(out, out_sharding=dot_out_sharding)
    if need_post_reshard:
      out = jax.sharding.reshard(out, caller_out_sharding)
    out = checkpoint_name(out, "out_proj")
    if not return_indexer_state:
      return out, kv_cache
    return out, kv_cache, new_indexer_state
