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

"""Shared attention-kernel helpers: padding, block sizes, Tokamax config and segment ids.

The kernels never name logical axes: callers pass resolved `PartitionSpec`s (the model resolves its logical axes
through its `maxtext.m3.core.sharding.Sharding`) and the sequence-parallel mesh axis (`context_axis`).
"""

from typing import Any

import jax
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

try:
  from tokamax._src.ops.splash_attention import splash_attention_kernel as tokamax_splash_attention_kernel
except ImportError:
  from tokamax._src.ops.experimental.tpu.splash_attention import (
      splash_attention_kernel as tokamax_splash_attention_kernel,
  )

Array = jax.Array

BlockSizes = splash_attention_kernel.BlockSizes

# Default sequence-parallel mesh axis (the callers' `context_axis`).
CONTEXT = "context"


def _coerce_tokamax_block_sizes(block_sizes):
  """Return block sizes with use_fused_bwd_kernel=True, as Tokamax requires."""
  # Tokamax requires fused bwd; convert if needed.
  if getattr(block_sizes, "use_fused_bwd_kernel", False):
    return block_sizes

  # Fall back if some fields are missing.
  bq = block_sizes.block_q
  bkv = getattr(block_sizes, "block_kv", bq)
  bkv_compute = getattr(block_sizes, "block_kv_compute", bkv)
  bq_dkv = getattr(block_sizes, "block_q_dkv", bq)
  bkv_dkv = getattr(block_sizes, "block_kv_dkv", bkv)
  bkv_dkv_compute = getattr(block_sizes, "block_kv_dkv_compute", bkv_compute)
  return splash_attention_kernel.BlockSizes(
      block_q=bq,
      block_kv=bkv,
      block_kv_compute=bkv_compute,
      block_q_dkv=bq_dkv,
      block_kv_dkv=bkv_dkv,
      block_kv_dkv_compute=bkv_dkv_compute,
      block_q_dq=None,
      block_kv_dq=None,
      use_fused_bwd_kernel=True,
  )


def constrain_to(x, spec: P | None):
  """`jax.lax.with_sharding_constraint(x, spec)`, or `x` unchanged when `spec` is None (no sharding requested)."""
  return x if spec is None else jax.lax.with_sharding_constraint(x, spec)


def reshape_heads_to_head_dim(tensor, out_spec: P | None = None):
  # takes a tensor of shape [b, h, s, d] and reshapes to [b, s, h * d]
  # This is used to transform the output of flash attention back into the format of other attention outputs
  b, h, _, d = tensor.shape
  tensor = jnp.transpose(tensor, axes=[0, 2, 1, 3])
  reshaped_tensor = jnp.reshape(tensor, (b, -1, h * d))
  return constrain_to(reshaped_tensor, out_spec)


def unflatten_heads(tensor, heads):
  # reshapes from [b, s, h * d] to [b, h, s, d] (input format to flash format)
  batch, seq, heads_and_dim_head = tensor.shape
  tensor = tensor.reshape(batch, seq, heads, heads_and_dim_head // heads)
  # Transpose to ('batch', 'heads', 'length', 'kv')
  tensor = jnp.transpose(tensor, (0, 2, 1, 3))
  return tensor


def reshape_data_for_flash(tensor, heads, num_context_shards=1):
  """Reshapes tensors for pallas flash attention adding padding to both seq_len and head_dim.

  Pads seq_len to a multiple of flash_block_size, and ensures the resulting
  number of blocks is divisible by the number of shards.
  """
  if tensor.ndim != 4:
    tensor = unflatten_heads(tensor, heads)

  org_seq_len = tensor.shape[2]

  # Pad sequence dimension so it is evenly divisible by the context mesh axis,
  # which shard_map requires.
  if num_context_shards <= 1:
    return tensor, org_seq_len
  rem = org_seq_len % num_context_shards
  if rem == 0:
    return tensor, org_seq_len
  pad_width = [(0, 0)] * tensor.ndim
  pad_width[2] = (0, num_context_shards - rem)
  return jnp.pad(tensor, pad_width), org_seq_len


def pad_data_for_flash(tensor, heads, flash_block_size, num_shards: int = 1):
  """Reshapes tensors for pallas flash attention adding padding to both seq_len and head_dim.

  Pads seq_len to a multiple of flash_block_size, and ensures the resulting
  number of blocks is divisible by the number of shards.
  """
  tensor, _ = reshape_data_for_flash(tensor, heads)

  # Pad head_dim to 128 if less than that.
  kv_size = tensor.shape[-1]
  head_dim_pad = 0
  if kv_size < 128:
    head_dim_pad = 128 - kv_size

  # Pad seq_len with sharding constraints.
  seq_len = tensor.shape[2]

  # 1. First, pad seq_len to be a multiple of flash_block_size
  rem = seq_len % flash_block_size
  if rem != 0:
    seq_len_padded_pre = seq_len + (flash_block_size - rem)
  else:
    seq_len_padded_pre = seq_len

  # 2. Ensure num_blocks is divisible by num_shards
  num_blocks = seq_len_padded_pre // flash_block_size
  if num_blocks % num_shards != 0:
    num_blocks += num_shards - (num_blocks % num_shards)

  final_padded_len = num_blocks * flash_block_size
  seq_len_pad = final_padded_len - seq_len

  if kv_size < 128 or seq_len_pad != 0:
    npad = ((0, 0), (0, 0), (0, seq_len_pad), (0, head_dim_pad))
    tensor = jnp.pad(tensor, npad)

  return tensor, kv_size, seq_len


def _flash_sequence_length(tensor: Array) -> int:
  if tensor.ndim == 3:
    return tensor.shape[1]
  if tensor.ndim == 4:
    return tensor.shape[2]
  raise ValueError("Flash attention expects rank-3 or rank-4 inputs, got rank" f" {tensor.ndim}.")


def select_flash_block_sizes(
    query: Array,
    key: Array,
    flash_block_sizes: BlockSizes,
    dtype: jnp.dtype,
    attention_kernel: str,
) -> BlockSizes:
  """Select Flash/Splash block sizes."""
  query_seq_len = _flash_sequence_length(query)
  key_seq_len = _flash_sequence_length(key)

  q_max_block_size = 1024 if dtype == jnp.bfloat16 else 512

  if key_seq_len != query_seq_len:
    kv_max_block_size = ((key_seq_len + 127) // 128) * 128
  else:
    kv_max_block_size = q_max_block_size

  # Preserve the existing Tokamax conversion behavior.
  if flash_block_sizes is not None and not hasattr(flash_block_sizes, "use_fused_bwd_kernel"):
    flash_block_sizes = _coerce_tokamax_block_sizes(flash_block_sizes)

  # Existing self-attention behavior: configured values are returned unchanged.
  if flash_block_sizes is not None and key_seq_len == query_seq_len:
    if attention_kernel in ("tokamax_flash", "tokamax_ring"):
      return _coerce_tokamax_block_sizes(flash_block_sizes)
    return flash_block_sizes

  # Existing MaxDiffusion cross-attention behavior.
  block_size_q = flash_block_sizes.block_q if flash_block_sizes is not None else q_max_block_size

  use_tokamax = attention_kernel in ("tokamax_flash", "tokamax_ring")

  return splash_attention_kernel.BlockSizes(
      block_q=block_size_q,
      block_kv_compute=min(kv_max_block_size, key_seq_len),
      block_kv=min(kv_max_block_size, key_seq_len),
      block_q_dkv=block_size_q,
      block_kv_dkv=min(kv_max_block_size, key_seq_len),
      block_kv_dkv_compute=min(kv_max_block_size, query_seq_len),
      block_q_dq=None if use_tokamax else block_size_q,
      block_kv_dq=None if use_tokamax else min(kv_max_block_size, query_seq_len),
      use_fused_bwd_kernel=use_tokamax,
  )


def convert_to_tokamax_splash_config(
    block_sizes: BlockSizes,
    q_layout: Any = "HEAD_DIM_MINOR",
    k_layout: Any = "HEAD_DIM_MINOR",
    v_layout: Any = "HEAD_DIM_MINOR",
    residual_checkpoint_name: str | None = None,
    attn_logits_soft_cap: float | None = None,
    fuse_reciprocal: bool = True,
    use_base2_exp: bool = False,
    use_experimental_scheduler: bool = False,
    max_logit_const: float | None = None,
    interpret: bool = False,
    dq_reduction_steps: int | None = None,
) -> Any:
  """Convert splash BlockSizes into a Tokamax SplashConfig."""
  assert block_sizes.use_fused_bwd_kernel, "Tokamax Splash attention only supports fused bwd kernel."
  return tokamax_splash_attention_kernel.SplashConfig(
      block_q=block_sizes.block_q,
      block_kv=block_sizes.block_kv,
      block_kv_compute=block_sizes.block_kv_compute,
      block_q_dkv=block_sizes.block_q_dkv,
      block_kv_dkv=block_sizes.block_kv_dkv,
      block_kv_dkv_compute=block_sizes.block_kv_dkv_compute,
      block_q_dq=None if block_sizes.use_fused_bwd_kernel else block_sizes.block_q_dq,
      block_kv_dq=None if block_sizes.use_fused_bwd_kernel else block_sizes.block_kv_dq,
      use_fused_bwd_kernel=block_sizes.use_fused_bwd_kernel,
      q_layout=q_layout,
      k_layout=k_layout,
      v_layout=v_layout,
      residual_checkpoint_name=residual_checkpoint_name,
      attn_logits_soft_cap=attn_logits_soft_cap,
      fuse_reciprocal=fuse_reciprocal,
      use_base2_exp=use_base2_exp,
      use_experimental_scheduler=use_experimental_scheduler,
      max_logit_const=max_logit_const,
      interpret=interpret,
      dq_reduction_steps=dq_reduction_steps,
  )


def build_padding_segment_ids(
    query_seq_len: int,
    q_padded_len: int,
    key_seq_len: int,
    kv_padded_len: int,
    attention_mask: jax.Array | None,
    segment_ids_cls=splash_attention_kernel.SegmentIds,
):
  """Build splash segment ids that mask q/kv padding and the attention mask.

  Padding tokens get segment id 0, valid tokens 1. An optional attention_mask
  (batch, kv_len) is folded into the kv segment ids. Positions beyond an
  explicit mask are invalid, including sequence padding introduced before the
  local flash kernel. Shared by flash, Ulysses, and Ulysses+ring kernels.
  """
  q_indices = jax.lax.broadcasted_iota(jnp.int32, (q_padded_len,), 0)
  q_segment_ids = (q_indices < query_seq_len).astype(jnp.int32)

  kv_indices = jax.lax.broadcasted_iota(jnp.int32, (kv_padded_len,), 0)
  kv_segment_ids = (kv_indices < key_seq_len).astype(jnp.int32)

  if attention_mask is not None:
    if attention_mask.ndim != 2:
      raise ValueError("attention_mask must have shape [batch, kv_length], got" f" {attention_mask.shape}.")
    mask_len = min(key_seq_len, attention_mask.shape[1])
    kv_mask_for_batch = attention_mask[:, :mask_len].astype(jnp.int32)
    # An explicit mask is authoritative. This also masks sequence padding
    # introduced before shard_map to make the KV length context-divisible.
    if key_seq_len > mask_len:
      kv_mask_for_batch = jnp.concatenate(
          [
              kv_mask_for_batch,
              jnp.zeros((attention_mask.shape[0], key_seq_len - mask_len), jnp.int32),
          ],
          axis=1,
      )
    # Tokens past key_seq_len are padding.
    if kv_padded_len > key_seq_len:
      kv_mask_for_batch = jnp.concatenate(
          [
              kv_mask_for_batch,
              jnp.zeros(
                  (attention_mask.shape[0], kv_padded_len - key_seq_len),
                  jnp.int32,
              ),
          ],
          axis=1,
      )
    kv_segment_ids = (kv_segment_ids[None, :] * kv_mask_for_batch).astype(jnp.int32)
    q_segment_ids = jnp.broadcast_to(q_segment_ids[None, :], (attention_mask.shape[0], q_padded_len))

  return segment_ids_cls(q=q_segment_ids, kv=kv_segment_ids)


def prepare_attention_mask_for_shard_map(
    attention_mask: jax.Array | None,
    batch_size: int,
    padded_kv_len: int,
) -> jax.Array | None:
  """Broadcasts and pads a canonical keep mask before entering shard_map."""
  if attention_mask is None:
    return None
  if attention_mask.ndim != 2:
    raise ValueError("attention_mask must have shape [batch, kv_length], got" f" {attention_mask.shape}.")
  if attention_mask.shape[0] == 1 and batch_size != 1:
    attention_mask = jnp.broadcast_to(attention_mask, (batch_size, attention_mask.shape[1]))
  elif attention_mask.shape[0] != batch_size:
    raise ValueError(
        "attention_mask batch dimension must be 1 or match the attention batch"
        f" ({batch_size}), got {attention_mask.shape[0]}."
    )

  attention_mask = attention_mask.astype(jnp.bool_)

  # `attention_mask.shape[1]` represents the true original sequence length of the KV states,
  # while `padded_kv_len` represents the padded sequence length required for XLA compilation/divisibility.
  # We pad the mask with `False` (masked out) to cover the padded dummy tokens.
  if attention_mask.shape[1] < padded_kv_len:
    attention_mask = jnp.pad(
        attention_mask,
        ((0, 0), (0, padded_kv_len - attention_mask.shape[1])),
        constant_values=False,
    )
  elif attention_mask.shape[1] > padded_kv_len:
    # If the user-provided mask exceeds the required length, we truncate it.
    attention_mask = attention_mask[:, :padded_kv_len]
  return attention_mask


def mesh_axis_in_spec(axis_spec, mesh_axis: str) -> bool:
  """Returns whether a logical-to-mesh axis entry contains mesh_axis."""
  if isinstance(axis_spec, tuple):
    return mesh_axis in axis_spec
  return axis_spec == mesh_axis
