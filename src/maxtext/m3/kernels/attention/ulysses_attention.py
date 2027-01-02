# Copyright 2023–2026 Google LLC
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

"""Ulysses sequence-parallel attention (optionally chunked along the head axis)."""

import jax
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from maxtext.m3.kernels.attention.common import (
    CONTEXT,
    BlockSizes,
    build_padding_segment_ids,
    mesh_axis_in_spec,
    pad_data_for_flash,
    prepare_attention_mask_for_shard_map,
    reshape_data_for_flash,
    reshape_heads_to_head_dim,
    select_flash_block_sizes,
)
from maxtext.utils import max_logging


def _ulysses_head_chunk_ranges(num_heads: int, ulysses_shards: int, num_chunks: int):
  """Build head-axis ranges for chunked Ulysses all-to-all.

  The Ulysses all-to-all splits each local chunk's head axis over
  `ulysses_shards`, so every returned range length is a multiple of
  `ulysses_shards`. When `num_chunks` does not evenly divide the number of
  Ulysses-sized head groups, earlier chunks get the floor-sized range and the
  final chunk carries the remainder.

  Returns:
    A list of `(start, end)` half-open ranges over the head axis. Concatenating
    tensors sliced with these ranges along the head axis restores the original
    head layout. For `num_chunks <= 1`, returns `[(0, num_heads)]`, which is the
    unchunked all-to-all path.
  """
  if num_chunks <= 1:
    return [(0, num_heads)]
  if num_heads % ulysses_shards != 0:
    raise ValueError(
        "Ulysses attention requires the number of heads to be divisible by the"
        f" Ulysses shard count, got heads={num_heads} and"
        f" ulysses_shards={ulysses_shards}."
    )

  head_groups = num_heads // ulysses_shards
  num_chunks = min(num_chunks, head_groups)
  regular_groups_per_chunk = max(1, head_groups // num_chunks)

  ranges = []
  start_group = 0
  for chunk_idx in range(num_chunks):
    end_group = head_groups if chunk_idx == num_chunks - 1 else min(start_group + regular_groups_per_chunk, head_groups)
    if start_group >= end_group:
      break
    ranges.append((start_group * ulysses_shards, end_group * ulysses_shards))
    start_group = end_group
  return ranges


def run_chunked_ulysses_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    num_heads: int,
    ulysses_shards: int,
    ulysses_attention_chunks: int,
    attention_fn,
) -> jax.Array:
  """Runs Ulysses attention chunked or unchunked along the head axis.

  Splits the attention compute and communication into head-group chunks so XLA
  can overlap communication and compute.

  Args:
    query: The query tensor, [B, H, S, D].
    key: The key tensor, [B, H, S, D].
    value: The value tensor, [B, H, S, D].
    num_heads: The number of heads in query.
    ulysses_shards: The Ulysses/context shard count.
    ulysses_attention_chunks: Number of head-group chunks to split into.
    attention_fn: The local Ulysses attention function to call on each chunk,
      taking (query, key, value) and returning the attention output.

  Returns:
    The concatenated attention output tensor.
  """
  head_chunk_ranges = _ulysses_head_chunk_ranges(num_heads, ulysses_shards, ulysses_attention_chunks)
  if len(head_chunk_ranges) > 1:
    chunk_outputs = [
        attention_fn(
            query[:, start:end],
            key[:, start:end],
            value[:, start:end],
        )
        for start, end in head_chunk_ranges
    ]
    return jnp.concatenate(chunk_outputs, axis=1)
  else:
    return attention_fn(query, key, value)


def ulysses_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    heads: int,
    mesh: Mesh,
    q_spec: P,
    kv_spec: P,
    flash_block_sizes: BlockSizes,
    dtype: jnp.dtype = jnp.float32,
    mask_padding_tokens: bool = True,
    residual_checkpoint_name: str | None = None,
    attention_mask: jax.Array = None,
    ulysses_attention_chunks: int = 1,
    mask_spec: P | None = None,
    out_spec: P | None = None,
    context_axis: str = CONTEXT,
) -> jax.Array:
  """Ulysses sequence-parallel attention.

  Tensors arrive sequence-sharded on the context axis.  Inside a shard_map the
  all-to-all collectives trade sequence shards for head shards, run local
  splash attention on the full sequence with a subset of heads, then
  all-to-all back.

  `q_spec` / `kv_spec` / `mask_spec` / `out_spec` and `context_axis` are as in `splash_attention.tpu_flash_attention`.
  """
  axis_name = context_axis
  num_shards = mesh.shape[axis_name]

  query, orig_q_seq_len = reshape_data_for_flash(query, heads, num_shards)
  key, _ = reshape_data_for_flash(key, heads, num_shards)
  value, _ = reshape_data_for_flash(value, heads, num_shards)
  attention_mask = prepare_attention_mask_for_shard_map(attention_mask, query.shape[0], key.shape[2])
  num_heads = query.shape[1]
  # Ulysses only redistributes existing heads across the context mesh; unlike
  # the earlier draft, we fail fast instead of padding synthetic heads.
  if num_heads % num_shards != 0:
    raise ValueError(
        "Ulysses attention requires the number of heads to be divisible by the"
        f" context shard count, got heads={num_heads} and"
        f" context_shards={num_shards}."
    )

  block_sizes = select_flash_block_sizes(
      query,
      key,
      flash_block_sizes,
      dtype,
      "flash",
  )

  q_axis_names = q_spec
  kv_axis_names = kv_spec
  mask_axis_names = mask_spec if mask_spec is not None else P(kv_spec[0], kv_spec[2])
  mask_needs_ulysses_gather = mesh_axis_in_spec(kv_axis_names[2], axis_name)

  def wrap_ulysses_attention(query, key, value, attention_mask):
    # Swap sharding: each device gives up a slice of heads and gathers
    # a slice of sequence, so the local kernel sees the full sequence.
    query = jax.lax.all_to_all(query, axis_name=axis_name, split_axis=1, concat_axis=2, tiled=True)
    key = jax.lax.all_to_all(key, axis_name=axis_name, split_axis=1, concat_axis=2, tiled=True)
    value = jax.lax.all_to_all(value, axis_name=axis_name, split_axis=1, concat_axis=2, tiled=True)
    if attention_mask is not None and mask_needs_ulysses_gather:
      attention_mask = jax.lax.all_gather(attention_mask, axis_name=axis_name, axis=1, tiled=True)

    # Run the same local splash kernel as standard TPU flash attention, but now
    # on full-sequence / fewer-heads tensors produced by the all-to-all above.
    uses_fused_kernel = block_sizes.use_fused_bwd_kernel
    block_q_sizes = (block_sizes.block_q, block_sizes.block_q_dkv)
    block_kv_sizes = (block_sizes.block_kv, block_sizes.block_kv_dkv)
    if uses_fused_kernel:
      block_q_sizes += (block_sizes.block_q_dkv,)
      block_kv_sizes += (block_sizes.block_kv_dkv,)
    else:
      block_q_sizes += (block_sizes.block_q_dq,)
      block_kv_sizes += (block_sizes.block_kv_dq,)

    block_q = max(*block_q_sizes)
    query, kv_size, query_seq_len = pad_data_for_flash(query, heads, block_q)
    block_kv = max(*block_kv_sizes)
    key, _, key_seq_len = pad_data_for_flash(key, heads, block_kv)
    value, _, _ = pad_data_for_flash(value, heads, block_kv)

    mask = splash_attention_mask.FullMask(_shape=(query.shape[2], key.shape[2]))
    multi_head_mask = splash_attention_mask.MultiHeadMask(masks=(mask,) * query.shape[1])

    segment_ids = build_padding_segment_ids(
        query_seq_len,
        query.shape[2],
        key_seq_len,
        key.shape[2],
        attention_mask,
    )
    if not mask_padding_tokens and attention_mask is None:
      segment_ids = None

    splash_kernel = splash_attention_kernel.make_splash_mha(
        mask=multi_head_mask,
        head_shards=1,
        q_seq_shards=1,
        block_sizes=block_sizes,
        save_residuals=False,
        residual_checkpoint_name=residual_checkpoint_name,
    )
    segment_ids_in_axes = 0 if attention_mask is not None else None
    vmapped_splash = jax.vmap(splash_kernel, in_axes=(0, 0, 0, segment_ids_in_axes))
    attention_output = vmapped_splash(query, key, value, segment_ids)
    attention_output = attention_output[:, :, :query_seq_len, :kv_size].astype(query.dtype)

    # Restore original layout: head-sharded/full-sequence -> sequence-sharded/full-heads.
    attention_output = jax.lax.all_to_all(
        attention_output,
        axis_name=axis_name,
        split_axis=2,
        concat_axis=1,
        tiled=True,
    )
    return attention_output

  devices_in_batch_sharding = mesh.shape["data"] * (mesh.shape["fsdp"] if "fsdp" in mesh.shape else 1)
  if not (query.shape[0] / devices_in_batch_sharding).is_integer():
    max_logging.log(
        "Warning, batch dimension should be shardable among the devices in"
        f" data and fsdp axis, batch dimension: {query.shape[0]},"
        f" devices_in_batch_sharding: {devices_in_batch_sharding}"
    )
  # Fold the (CFG) batch into the heads axis around the Ulysses exchange.
  # Each (batch, head) pair is an independent attention problem, so
  # [B, H, S, D] -> [1, B*H, S, D] is mathematically identity — but it makes
  # XLA compile the attention path as the batch=1 case. At batch=2 XLA
  # otherwise places the size-2 batch in the tile sublanes ({3,0,1,2:T(2,128)}
  # instead of T(8,128)) which quadruples the cost of every op touching the
  # a2a tensors inside the scanned layers (measured 7.0 -> expected ~3.5
  # s/step at 720p 81f cp8 CFG).
  batch = query.shape[0]
  # Only foldable when nothing else shards the batch: with data/fsdp > 1 the
  # shard_map still maps axis 0 onto those mesh axes, and a folded (size-1)
  # batch is not divisible by them. Those configs are already batch=1 per
  # device inside the shard_map, so they never hit the T(2,128) tiling problem
  # the fold exists to avoid.
  # Folding batch into heads destroys the one-mask-per-example association.
  # Keep the optimization for the common unmasked path only.
  fold_batch = (
      attention_mask is None and batch > 1 and devices_in_batch_sharding == 1 and (batch * num_heads) % num_shards == 0
  )
  if fold_batch:
    query = query.reshape(1, batch * num_heads, *query.shape[2:])
    key = key.reshape(1, batch * num_heads, *key.shape[2:])
    value = value.reshape(1, batch * num_heads, *value.shape[2:])
    effective_num_heads = batch * num_heads
  else:
    effective_num_heads = num_heads

  if attention_mask is None:
    sharded_ulysses_attention = jax.shard_map(
        lambda q, k, v: wrap_ulysses_attention(q, k, v, None),
        mesh=mesh,
        in_specs=(q_axis_names, kv_axis_names, kv_axis_names),
        out_specs=q_axis_names,
        check_vma=False,
    )

    def run_ulysses_attention(q, k, v):
      return sharded_ulysses_attention(q, k, v)

  else:
    sharded_ulysses_attention = jax.shard_map(
        wrap_ulysses_attention,
        mesh=mesh,
        in_specs=(q_axis_names, kv_axis_names, kv_axis_names, mask_axis_names),
        out_specs=q_axis_names,
        check_vma=False,
    )

    def run_ulysses_attention(q, k, v):
      return sharded_ulysses_attention(q, k, v, attention_mask)

  x = run_chunked_ulysses_attention(
      query,
      key,
      value,
      effective_num_heads,
      num_shards,
      ulysses_attention_chunks,
      run_ulysses_attention,
  )

  if fold_batch:
    x = x.reshape(batch, num_heads, *x.shape[2:])
  x = x[:, :, :orig_q_seq_len, :]
  x = reshape_heads_to_head_dim(x, out_spec)

  return x


# Kernel adapter: (q, k, v, context dict) -> output, as used by the model's kernel table.
def ulysses_kernel(q, k, v, context):
  return ulysses_attention(
      q,
      k * context["scale"],
      v,
      context["heads"],
      context["mesh"],
      context["q_spec"],
      context["kv_spec"],
      context["flash_block_sizes"],
      context["dtype"],
      mask_padding_tokens=context["mask_padding_tokens"],
      residual_checkpoint_name=context["residual_checkpoint_name"],
      attention_mask=context["attention_mask"],
      ulysses_attention_chunks=context["ulysses_attention_chunks"],
      mask_spec=context.get("mask_spec"),
      out_spec=context.get("out_spec"),
      context_axis=context.get("context_axis", CONTEXT),
  )
