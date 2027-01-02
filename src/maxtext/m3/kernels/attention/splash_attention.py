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

"""TPU flash (splash) attention: Pallas splash and the Tokamax flash/ring kernels."""

import jax
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

try:
  from tokamax._src.ops.splash_attention import ring_attention_kernel as tokamax_ring_attention_kernel
  from tokamax._src.ops.splash_attention import splash_attention_kernel as tokamax_splash_attention_kernel
  from tokamax._src.ops.splash_attention import splash_attention_mask as tokamax_splash_attention_mask
except ImportError:
  from tokamax._src.ops.experimental.tpu.splash_attention import (
      ring_attention_kernel as tokamax_ring_attention_kernel,
      splash_attention_kernel as tokamax_splash_attention_kernel,
      splash_attention_mask as tokamax_splash_attention_mask,
  )

from maxtext.m3.kernels.attention.common import (
    CONTEXT,
    BlockSizes,
    build_padding_segment_ids,
    convert_to_tokamax_splash_config,
    pad_data_for_flash,
    prepare_attention_mask_for_shard_map,
    reshape_data_for_flash,
    reshape_heads_to_head_dim,
    select_flash_block_sizes,
)
from maxtext.utils import max_logging


def tpu_flash_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    heads: int,
    mesh: Mesh,
    q_spec: P,
    kv_spec: P,
    flash_block_sizes: BlockSizes,
    dtype: jnp.dtype = jnp.float32,
    attention_kernel: str = "flash",
    mask_padding_tokens: bool = True,
    residual_checkpoint_name: str | None = None,
    attention_mask: jax.Array = None,
    use_base2_exp: bool = False,
    use_experimental_scheduler: bool = False,
    is_causal: bool = False,
    mask_spec: P | None = None,
    out_spec: P | None = None,
    context_axis: str = CONTEXT,
) -> jax.Array:
  """TPU Flash Attention.

  `q_spec` / `kv_spec` shard the [B, H, S, D] q and k/v over `mesh`, `mask_spec` the [B, KV] mask (default: the
  batch and length entries of `kv_spec`), and `out_spec` constrains the [B, S, H * D] output (none when None).
  `context_axis` is the sequence-parallel mesh axis the ring kernels rotate over.
  """

  num_context_shards = mesh.shape[context_axis] if context_axis in mesh.shape else 1
  query, orig_q_seq_len = reshape_data_for_flash(query, heads, num_context_shards)
  key, _ = reshape_data_for_flash(key, heads, num_context_shards)
  value, _ = reshape_data_for_flash(value, heads, num_context_shards)
  attention_mask = prepare_attention_mask_for_shard_map(attention_mask, query.shape[0], key.shape[2])
  block_sizes = select_flash_block_sizes(
      query,
      key,
      flash_block_sizes,
      dtype,
      attention_kernel,
  )

  q_axis_names = q_spec
  kv_axis_names = kv_spec
  mask_axis_names = mask_spec if mask_spec is not None else P(kv_spec[0], kv_spec[2])

  def wrap_flash_attention(query, key, value, attention_mask):
    uses_fused_kernel = block_sizes.use_fused_bwd_kernel
    block_q_sizes = (
        block_sizes.block_q,
        block_sizes.block_q_dkv,
    )
    block_kv_sizes = (
        block_sizes.block_kv,
        block_sizes.block_kv_dkv,
    )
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

    if is_causal:
      mask = splash_attention_mask.CausalMask((query.shape[2], key.shape[2]))
      multi_head_mask = splash_attention_mask.MultiHeadMask(masks=(mask,) * query.shape[1])
    else:
      mask = splash_attention_mask.FullMask(_shape=(query.shape[2], key.shape[2]))
      multi_head_mask = splash_attention_mask.MultiHeadMask(masks=(mask,) * query.shape[1])

    segment_ids_cls = (
        tokamax_ring_attention_kernel.SegmentIds
        if attention_kernel == "tokamax_ring"
        else splash_attention_kernel.SegmentIds
    )
    segment_ids = build_padding_segment_ids(
        query_seq_len,
        query.shape[2],
        key_seq_len,
        key.shape[2],
        attention_mask,
        segment_ids_cls,
    )

    # make_splash_mha is wrapped around shardmap and seq and head is already
    # sharded based on in_specs, therefore setting head_shards=1 and q_seq_shards=1.
    if attention_kernel == "tokamax_flash":
      if is_causal:
        mask = tokamax_splash_attention_mask.CausalMask(
            (query.shape[2], key.shape[2]),
        )
      else:
        mask = tokamax_splash_attention_mask.FullMask(
            _shape=(query.shape[2], key.shape[2]),
        )
      splash_kernel = tokamax_splash_attention_kernel.make_splash_mha(
          mask=mask,
          q_seq_shards=1,  # the sizes of the axis is sharding over seq_len
          config=convert_to_tokamax_splash_config(
              block_sizes,
              residual_checkpoint_name=residual_checkpoint_name,
              use_base2_exp=use_base2_exp,
              use_experimental_scheduler=use_experimental_scheduler,
          ),
          save_residuals=False,
      )
    elif attention_kernel == "tokamax_ring":
      mask = tokamax_splash_attention_mask.FullMask(
          _shape=(query.shape[2], key.shape[2]),
      )
      splash_kernel = tokamax_ring_attention_kernel.make_ring_attention(
          mask=mask,
          is_mqa=False,
          config=convert_to_tokamax_splash_config(
              block_sizes,
              residual_checkpoint_name=residual_checkpoint_name,
              use_base2_exp=use_base2_exp,
              use_experimental_scheduler=use_experimental_scheduler,
          ),
          save_residuals=False,
          ring_axis=context_axis,
          # The Tokamax ring kernel always rotates the KV segment ids with K/V. Explicit masks differ by KV shard
          # and need that; padding-only IDs are identical on each shard, so rotating them is a no-op.
      )
    else:
      splash_kernel = splash_attention_kernel.make_splash_mha(
          mask=multi_head_mask,
          head_shards=1,  # the sizes of the axis is sharding over heads
          q_seq_shards=1,  # the sizes of the axis is sharding over seq_len
          block_sizes=block_sizes,
          save_residuals="ring" in attention_kernel,
          residual_checkpoint_name=residual_checkpoint_name,
      )

    segment_ids_in_axes = 0 if attention_mask is not None else None
    vmapped_splash = jax.vmap(splash_kernel, in_axes=(0, 0, 0, segment_ids_in_axes))

    if not mask_padding_tokens and attention_mask is None:
      segment_ids = None
    if attention_kernel in ["flash", "tokamax_flash", "tokamax_ring"]:
      attention_output = vmapped_splash(query, key, value, segment_ids)
    else:
      if num_context_shards > 1:
        out, (lse,) = vmapped_splash(query, key, value, segment_ids)
        m = lse.astype(jnp.float32)
        l = jnp.exp(lse - m)
        o = out.astype(jnp.float32) * l[..., None]

        perm = [(j, (j + 1) % num_context_shards) for j in range(num_context_shards)]

        k1 = jax.lax.ppermute(key, axis_name=context_axis, perm=perm)
        v1 = jax.lax.ppermute(value, axis_name=context_axis, perm=perm)

        def ring_scan_body(carry, _):
          m, l, o, k_current, v_current = carry
          k_next = jax.lax.ppermute(k_current, axis_name=context_axis, perm=perm)
          v_next = jax.lax.ppermute(v_current, axis_name=context_axis, perm=perm)

          out_chunk, (lse_chunk,) = vmapped_splash(query, k_current, v_current, segment_ids)

          m_chunk = lse_chunk.astype(jnp.float32)
          m_old = m
          m = jnp.maximum(m_old, m_chunk)

          exp_m_diff = jnp.exp(m_old - m)
          exp_m_chunk_diff = jnp.exp(m_chunk - m)

          l = l * exp_m_diff + jnp.exp(lse_chunk - m)
          o = o * exp_m_diff[..., None]
          o += exp_m_chunk_diff[..., None] * out_chunk.astype(jnp.float32)

          # Return the updated state for the next iteration
          return (m, l, o, k_next, v_next), None

        initial_carry = (m, l, o, k1, v1)
        (_, l_final, o_final, _, _), _ = jax.lax.scan(ring_scan_body, initial_carry, None, length=num_context_shards - 1)

        attention_output = o_final / l_final[..., None]
      else:
        raise ValueError("ring attention requires context > 1")
    return attention_output[:, :, :query_seq_len, :kv_size].astype(query.dtype)

  data_dim = mesh.shape["data"] if "data" in mesh.shape else 1
  fsdp_dim = mesh.shape["fsdp"] if "fsdp" in mesh.shape else 1
  devices_in_batch_sharding = data_dim * fsdp_dim
  # This warning might show up when doing model eval for example, when calculating model flops
  # and that is expected.
  if not (query.shape[0] / devices_in_batch_sharding).is_integer():
    max_logging.log(
        "Warning, batch dimension should be shardable among the devices in"
        f" data and fsdp axis, batch dimension: {query.shape[0]},"
        f" devices_in_batch_sharding: {devices_in_batch_sharding}"
    )
  if attention_mask is None:
    sharded_flash_attention = jax.shard_map(
        lambda q, k, v: wrap_flash_attention(q, k, v, None),
        mesh=mesh,
        in_specs=(q_axis_names, kv_axis_names, kv_axis_names),
        out_specs=q_axis_names,
        check_vma=False,
    )
    x = sharded_flash_attention(query, key, value)
  else:
    sharded_flash_attention = jax.shard_map(
        wrap_flash_attention,
        mesh=mesh,
        in_specs=(q_axis_names, kv_axis_names, kv_axis_names, mask_axis_names),
        out_specs=q_axis_names,
        check_vma=False,
    )
    x = sharded_flash_attention(query, key, value, attention_mask)
  # Trim back to original sequence length after context-axis padding.
  x = x[:, :, :orig_q_seq_len, :]
  x = reshape_heads_to_head_dim(x, out_spec)

  return x


# Kernel adapters: (q, k, v, context dict) -> output, as used by the model's kernel table.
def flash_kernel(q, k, v, context):
  return tpu_flash_attention(
      q,
      k * context["scale"],
      v,
      context["heads"],
      context["mesh"],
      context["q_spec"],
      context["kv_spec"],
      context["flash_block_sizes"],
      context["dtype"],
      attention_kernel="flash",
      mask_padding_tokens=context["mask_padding_tokens"],
      residual_checkpoint_name=context["residual_checkpoint_name"],
      attention_mask=context["attention_mask"],
      use_base2_exp=context["use_base2_exp"],
      use_experimental_scheduler=context["use_experimental_scheduler"],
      is_causal=context.get("is_causal", False),
      mask_spec=context.get("mask_spec"),
      out_spec=context.get("out_spec"),
      context_axis=context.get("context_axis", CONTEXT),
  )


def tokamax_flash_kernel(q, k, v, context):
  return tpu_flash_attention(
      q,
      k * context["scale"],
      v,
      context["heads"],
      context["mesh"],
      context["q_spec"],
      context["kv_spec"],
      context["flash_block_sizes"],
      context["dtype"],
      attention_kernel="tokamax_flash",
      mask_padding_tokens=context["mask_padding_tokens"],
      residual_checkpoint_name=context["residual_checkpoint_name"],
      attention_mask=context["attention_mask"],
      use_base2_exp=context["use_base2_exp"],
      use_experimental_scheduler=context["use_experimental_scheduler"],
      is_causal=context.get("is_causal", False),
      mask_spec=context.get("mask_spec"),
      out_spec=context.get("out_spec"),
      context_axis=context.get("context_axis", CONTEXT),
  )
