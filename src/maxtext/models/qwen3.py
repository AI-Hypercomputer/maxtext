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

"""Qwen3 family of model decoder layers."""

# pylint: disable=arguments-differ
# pylint: disable=no-name-in-module

import functools
import math
import os
from typing import Any, cast

from flax import nnx
import jax
from jax import lax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import xla_metadata
import jax.nn
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
from maxtext.common.common_types import (
    Array,
    AttentionType,
    BATCH,
    Config,
    DType,
    EMBED,
    HEAD,
    KV_BATCH,
    KV_HEAD,
    LENGTH,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_TRAIN,
    ShardMode,
    get_quant,
    get_weight_dtype,
)
from maxtext.inference import kvcache
from maxtext.kernels.attention import gdn_cp
from maxtext.kernels.attention import gdn_fp8_projections
from maxtext.kernels.attention import gdn_packing
from maxtext.kernels.attention import tokamax_gdn
from maxtext.layers import attentions
from maxtext.layers import initializers as max_initializers
from maxtext.layers import moe
from maxtext.layers import nnx_scan
from maxtext.layers import quantizations
from maxtext.layers.attentions import Attention
from maxtext.layers.embeddings import PositionalEmbedding, Qwen3OmniMoeVisionPosEmbedInterpolate
from maxtext.layers.initializers import nd_dense_init
from maxtext.layers.linears import DenseGeneral, MlpBlock
from maxtext.layers.moe import RoutedMoE
from maxtext.layers.normalizations import Qwen3NextRMSNorm, Qwen3NextRMSNormGated, RMSNorm, l2norm
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils.sharding import (
    create_sharding,
    get_logical_axis_rules,
    logical_to_mesh_axes,
    maybe_shard_with_logical,
    maybe_shard_with_name,
    pin_row_major_layout,
    pin_row_major_with_cotangent,
    remove_incompatible_mesh_axes_from_partition_spec,
)

# -----------------------------------------
# Qwen3-Next Layer Implementations
# -----------------------------------------


def gdn_context_axes(cfg) -> tuple[str, ...]:
  """Mesh axes carrying the GatedDeltaNet sequence, empty when it is replicated.

  Either context knob can carry it, and both can be live at once, so this
  returns a tuple that `lax` collectives accept directly.
  """
  return tuple(
      name
      for name, size in (
          ("context", getattr(cfg, "ici_context_parallelism", 1) * getattr(cfg, "dcn_context_parallelism", 1)),
          (
              "context_usp_ulysses",
              getattr(cfg, "ici_context_usp_ulysses_parallelism", 1)
              * getattr(cfg, "dcn_context_usp_ulysses_parallelism", 1),
          ),
      )
      if size > 1
  )


def get_gdn_cp_sharding_info(
    cfg: Config,
    mesh: Mesh | None,
) -> tuple[Any, tuple[str, ...], str | tuple[str, ...] | None, str | None]:
  """Returns `(logical_rules, cp_axes_active, cp_axis_for_pspec, cp_len)` for GDN CP sharding."""
  logical_rules = get_logical_axis_rules() or getattr(cfg, "logical_axis_rules", ())
  cp_axes_active = tuple(
      ax for ax in gdn_context_axes(cfg) if mesh is not None and ax in mesh.axis_names and mesh.shape[ax] > 1
  )
  cp_axis_for_pspec = cp_axes_active[0] if len(cp_axes_active) == 1 else (cp_axes_active if cp_axes_active else None)
  cp_len = LENGTH if cp_axes_active else None
  return logical_rules, cp_axes_active, cp_axis_for_pspec, cp_len


def resolve_gdn_cp_mode(
    cfg: Config,
    cp_size: int,
    num_k_heads: int,
    model_mode: str = MODEL_MODE_TRAIN,
    *,
    prefer_head_cp: bool = False,
) -> tuple[bool, bool]:
  """Resolves `(use_head_sharded_cp, use_seq_sharded_cp)` and validates CP constraints."""
  gdn_cp_mode = getattr(cfg, "gdn_cp_mode", "auto")
  if gdn_cp_mode not in ("auto", "seq", "head"):
    raise ValueError(f"Invalid gdn_cp_mode={gdn_cp_mode!r}; must be one of ('auto', 'seq', 'head').")

  if gdn_cp_mode == "head":
    if cp_size > 1 and (cp_size > num_k_heads or num_k_heads % cp_size != 0):
      raise ValueError(
          f"GDN head-sharded CP requires num_k_heads ({num_k_heads}) to be divisible by cp_size ({cp_size})."
      )
    use_head_sharded_cp = cp_size > 1 and model_mode != MODEL_MODE_AUTOREGRESSIVE
    use_seq_sharded_cp = False
  elif gdn_cp_mode == "auto":
    use_head_sharded_cp = (
        prefer_head_cp
        and 1 < cp_size <= min(2, num_k_heads)
        and (num_k_heads % cp_size == 0)
        and model_mode != MODEL_MODE_AUTOREGRESSIVE
    )
    use_seq_sharded_cp = cp_size > 1 and model_mode != MODEL_MODE_AUTOREGRESSIVE and not use_head_sharded_cp
  else:
    use_head_sharded_cp = False
    use_seq_sharded_cp = cp_size > 1 and model_mode != MODEL_MODE_AUTOREGRESSIVE

  if (use_head_sharded_cp or use_seq_sharded_cp) and getattr(cfg, "context_parallel_load_balance", False):
    raise ValueError("GDN does not support context_parallel_load_balance.")
  return use_head_sharded_cp, use_seq_sharded_cp


_GDN_FP8_LOGGED: set[str] = set()
_GDN_GATED_NORM_LAYOUT_LOGGED: set[str] = set()
_GDN_IN_PROJ_KERNEL_ORDER_LOGGED: set[str] = set()


def _pin_gdn_gated_norm_layout(x: Array, mode: str) -> Array:
  """Applies `gdn_gated_norm_layout` around `Qwen3NextRMSNormGated` in training (`x` has shape `(B, S, H_v, D_v)`)."""
  if mode not in _GDN_GATED_NORM_LAYOUT_LOGGED:
    _GDN_GATED_NORM_LAYOUT_LOGGED.add(mode)
    if mode == "token_minor":
      msg = "GDN output pinned token-minor (0, 2, 3, 1) before the gated norm in forward only"
    else:
      where = "in forward and on its cotangent" if mode == "natural_fwd_bwd" else "in forward only"
      msg = f"GDN gated-norm output pinned row-major {where}"
    max_logging.log(f"[gdn_gated_norm_layout] mode={mode}: {msg}")
  if mode == "token_minor":
    return max_utils.forward_layout_constraint(x, (0, 2, 3, 1))
  if mode == "natural":
    return max_utils.forward_row_major(x)
  if mode == "natural_fwd_bwd":
    return pin_row_major_with_cotangent(x)
  raise ValueError(f"gdn_gated_norm_layout must be 'auto', 'natural', 'natural_fwd_bwd' or 'token_minor', got {mode!r}.")


def _gdn_in_proj_kernel_order_dx(d_qkv: Array, d_z: Array, w_qkv: Array, w_z: Array, precision) -> Array:
  """Input gradient of the two kernel-order projections as a single float32 sum of both partial products."""
  dims = (((d_qkv.ndim - 1,), (1,)), ((), ()))
  return lax.dot_general(d_qkv, w_qkv, dims, precision=precision, preferred_element_type=jnp.float32) + lax.dot_general(
      d_z, w_z, dims, precision=precision, preferred_element_type=jnp.float32
  )


def _gdn_in_proj_kernel_order_dkernel(x: Array, d_qkv: Array, d_z: Array, w_qkv: Array, w_z: Array, precision) -> Array:
  """Kernel gradient of the two kernel-order projections concatenated by column."""
  dims = (((x.ndim - 1,), (0,)), ((), ()))

  def dot(rhs):
    return lax.dot_general(x, rhs, dims, precision=precision)

  (dw_qkv,) = jax.linear_transpose(dot, w_qkv)(d_qkv)
  (dw_z,) = jax.linear_transpose(dot, w_z)(d_z)
  return jnp.concatenate([dw_qkv, dw_z], axis=-1)


def _gdn_in_proj_kernel_order_gather(
    kernel: Array,
    gathered_sharding,
    col_perm_groups: tuple[int, tuple[int, ...]] | None = None,
    col_sharded: bool = False,
) -> Array:
  """Permutes and gathers `kernel` in an order that avoids cross-shard column communication."""

  def _gather_only(w: Array) -> Array:
    if gathered_sharding is None:
      return w
    return jax.lax.with_sharding_constraint(w, gathered_sharding)

  if col_perm_groups is None:
    return _gather_only(kernel)
  num_groups, part_sizes = col_perm_groups
  if col_sharded:
    return gdn_fp8_projections.permute_grouped_columns(_gather_only(kernel), num_groups, part_sizes)
  return _gather_only(gdn_fp8_projections.permute_grouped_columns(kernel, num_groups, part_sizes))


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6))
def _gdn_in_proj_kernel_order_dot(x, kernel, num_qkv, col_perm_groups, col_sharded, precision, gathered_sharding):
  """Computes `(x @ w_perm[:, :num_qkv], x @ w_perm[:, num_qkv:])` sharing one gather while saving unpermuted `kernel`."""
  return _gdn_in_proj_kernel_order_dot_fwd(
      x, kernel, num_qkv, col_perm_groups, col_sharded, precision, gathered_sharding
  )[0]


def _gdn_in_proj_kernel_order_dot_fwd(x, kernel, num_qkv, col_perm_groups, col_sharded, precision, gathered_sharding):
  """Forward rule of `_gdn_in_proj_kernel_order_dot`."""
  gathered = _gdn_in_proj_kernel_order_gather(kernel, gathered_sharding, col_perm_groups, col_sharded)
  dims = (((x.ndim - 1,), (0,)), ((), ()))
  qkv = lax.dot_general(x, gathered[:, :num_qkv], dims, precision=precision)
  z = lax.dot_general(x, gathered[:, num_qkv:], dims, precision=precision)
  return (qkv, z), (x, kernel)


def _gdn_in_proj_kernel_order_dot_bwd(
    num_qkv, col_perm_groups, col_sharded, precision, gathered_sharding, residuals, cotangents
):
  """Backward rule of `_gdn_in_proj_kernel_order_dot`."""
  x, kernel = residuals
  d_qkv, d_z = cotangents
  gathered = _gdn_in_proj_kernel_order_gather(kernel, gathered_sharding, col_perm_groups, col_sharded)
  w_qkv, w_z = gathered[:, :num_qkv], gathered[:, num_qkv:]
  d_x = _gdn_in_proj_kernel_order_dx(d_qkv, d_z, w_qkv, w_z, precision).astype(x.dtype)
  d_kernel = _gdn_in_proj_kernel_order_dkernel(x, d_qkv, d_z, w_qkv, w_z, precision)
  if col_perm_groups is not None:
    num_groups, part_sizes = col_perm_groups
    d_kernel = gdn_fp8_projections.unpermute_grouped_columns(d_kernel, num_groups, part_sizes)
  return d_x, d_kernel.astype(kernel.dtype)


_gdn_in_proj_kernel_order_dot.defvjp(_gdn_in_proj_kernel_order_dot_fwd, _gdn_in_proj_kernel_order_dot_bwd)


def naive_jax_chunk_gated_delta_rule(
    query, key, value, g, beta, chunk_size=64, initial_state=None, use_qk_norm_in_gdn=False
):
  """Naive implementation of the Gated Delta Rule in jax."""
  initial_dtype = query.dtype
  if use_qk_norm_in_gdn:
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)

  query = jnp.transpose(query, (0, 2, 1, 3)).astype(jnp.float32)
  key = jnp.transpose(key, (0, 2, 1, 3)).astype(jnp.float32)
  value = jnp.transpose(value, (0, 2, 1, 3)).astype(jnp.float32)
  beta = jnp.transpose(beta, (0, 2, 1)).astype(jnp.float32)
  g = jnp.transpose(g, (0, 2, 1)).astype(jnp.float32)

  batch_size, num_heads, sequence_length, k_head_dim = key.shape
  v_head_dim = value.shape[-1]
  pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size

  if pad_size > 0:
    query = jnp.pad(query, ((0, 0), (0, 0), (0, pad_size), (0, 0)))
    key = jnp.pad(key, ((0, 0), (0, 0), (0, pad_size), (0, 0)))
    value = jnp.pad(value, ((0, 0), (0, 0), (0, pad_size), (0, 0)))
    beta = jnp.pad(beta, ((0, 0), (0, 0), (0, pad_size)))
    g = jnp.pad(g, ((0, 0), (0, 0), (0, pad_size)))

  total_sequence_length = sequence_length + pad_size
  scale = jax.lax.rsqrt(jnp.array(query.shape[-1]).astype(jnp.float32))
  query = query * scale

  v_beta = value * jnp.expand_dims(beta, -1)
  k_beta = key * jnp.expand_dims(beta, -1)

  num_chunks = total_sequence_length // chunk_size
  query_c = query.reshape(batch_size, num_heads, num_chunks, chunk_size, k_head_dim)
  key_c = key.reshape(batch_size, num_heads, num_chunks, chunk_size, k_head_dim)
  k_beta_c = k_beta.reshape(batch_size, num_heads, num_chunks, chunk_size, k_head_dim)
  v_beta_c = v_beta.reshape(batch_size, num_heads, num_chunks, chunk_size, v_head_dim)
  g_c = g.reshape(batch_size, num_heads, num_chunks, chunk_size)

  mask = jnp.triu(jnp.ones((chunk_size, chunk_size), dtype=bool), k=0)

  g_cumsum = jnp.cumsum(g_c, axis=-1)
  g_diff = jnp.expand_dims(g_cumsum, -1) - jnp.expand_dims(g_cumsum, -2)
  g_diff_tril = jnp.tril(g_diff)
  g_diff_exp = jnp.exp(g_diff_tril).astype(jnp.float32)
  decay_mask = g_diff_exp

  prec = jax.lax.Precision.HIGHEST
  attn = -jnp.matmul(k_beta_c, jnp.swapaxes(key_c, -1, -2), precision=prec) * decay_mask
  attn = jnp.where(mask, 0.0, attn)

  def inner_attn_body(i, attn_val):
    indices = jnp.arange(chunk_size)
    col_mask = indices < i
    row = attn_val[..., i, :] * col_mask
    sub_mask = jnp.expand_dims(indices < i, -1) & (indices < i)
    sub = attn_val * sub_mask
    row_exp = jnp.expand_dims(row, -1)
    term = row_exp * sub
    summed = jnp.sum(term, axis=-2)
    update_val = row + summed
    original_row = attn_val[..., i, :]
    new_row = jnp.where(col_mask, update_val, original_row)
    return attn_val.at[..., i, :].set(new_row)

  attn = jax.lax.fori_loop(1, chunk_size, inner_attn_body, attn)
  attn = attn + jnp.eye(chunk_size, dtype=attn.dtype)
  value_intra = jnp.matmul(attn, v_beta_c, precision=prec)
  k_cumdecay = jnp.matmul(attn, (k_beta_c * jnp.expand_dims(jnp.exp(g_cumsum), -1)), precision=prec)

  output_final_state = initial_state is not None
  if initial_state is None:
    last_recurrent_state = jnp.zeros((batch_size, num_heads, k_head_dim, v_head_dim), dtype=value_intra.dtype)
  else:
    last_recurrent_state = initial_state.astype(value_intra.dtype)

  mask_inter = jnp.triu(jnp.ones((chunk_size, chunk_size), dtype=bool), k=1)

  query_scan = jnp.transpose(query_c, (2, 0, 1, 3, 4))
  key_scan = jnp.transpose(key_c, (2, 0, 1, 3, 4))
  value_scan = jnp.transpose(value_intra, (2, 0, 1, 3, 4))
  k_cumdecay_scan = jnp.transpose(k_cumdecay, (2, 0, 1, 3, 4))
  g_scan = jnp.transpose(g_cumsum, (2, 0, 1, 3))
  decay_mask_scan = jnp.transpose(decay_mask, (2, 0, 1, 3, 4))

  xs = (query_scan, key_scan, value_scan, k_cumdecay_scan, g_scan, decay_mask_scan)

  def scan_body(prev_state, x):
    q_i, k_i, v_i, k_cumdecay_i, g_i, decay_mask_i = x
    last_recurrent_state = prev_state
    prec = jax.lax.Precision.HIGHEST

    attn_i = jnp.matmul(q_i, jnp.swapaxes(k_i, -1, -2), precision=prec) * decay_mask_i
    attn_i = jnp.where(mask_inter, 0.0, attn_i)

    v_prime = jnp.matmul(k_cumdecay_i, last_recurrent_state, precision=prec)
    v_new = v_i - v_prime

    g_i_exp = jnp.exp(g_i)
    attn_inter = jnp.matmul(q_i * jnp.expand_dims(g_i_exp, -1), last_recurrent_state, precision=prec)

    core_attn_out_i = attn_inter + jnp.matmul(attn_i, v_new, precision=prec)

    g_i_last_exp = jnp.exp(g_i[..., -1, None, None])
    new_last_recurrent_state = last_recurrent_state * g_i_last_exp

    g_diff_exp = jnp.expand_dims(jnp.exp(jnp.expand_dims(g_i[..., -1], -1) - g_i), -1)
    k_i_g_diff = k_i * g_diff_exp

    update_term = jnp.matmul(jnp.swapaxes(k_i_g_diff, -1, -2), v_new, precision=prec)
    new_last_recurrent_state = new_last_recurrent_state + update_term

    return new_last_recurrent_state, core_attn_out_i

  final_state, core_attn_out_stacked = jax.lax.scan(scan_body, last_recurrent_state, xs)

  core_attn_out = jnp.transpose(core_attn_out_stacked, (1, 2, 0, 3, 4))
  core_attn_out = core_attn_out.reshape(batch_size, num_heads, -1, v_head_dim)
  core_attn_out = core_attn_out[:, :, :sequence_length, :]
  core_attn_out = jnp.transpose(core_attn_out, (0, 2, 1, 3)).astype(initial_dtype)

  return core_attn_out, final_state if output_final_state else None


def segmented_causal_depthwise_conv1d(
    qkv: Array,
    conv_weight: Array,
    conv_bias: None | Array = None,
    segment_ids: None | Array | DType = None,
    kernel_size: int | None = None,
    conv_state: None | Array = None,
    conv_halo_seg: None | Array = None,
    dtype: DType | None = None,
) -> Array:
  """Causal depthwise Conv1D with per-tap same-document masking and zero output on padding."""
  return gdn_packing.segmented_causal_depthwise_conv1d(
      qkv=qkv,
      conv_weight=conv_weight,
      conv_bias=conv_bias,
      segment_ids=segment_ids,
      kernel_size=kernel_size,
      conv_state=conv_state,
      conv_halo_seg=conv_halo_seg,
      dtype=dtype,
  )


def jax_chunk_gated_delta_rule(
    query: Array,
    key: Array,
    value: Array,
    g: Array,
    beta: Array,
    chunk_size: int = 64,
    initial_state: None | Array = None,
    use_qk_norm_in_gdn: bool = False,
    cp_axis: None | str | tuple[str, ...] = None,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    segment_ids: None | Array = None,
    init_seg: None | Array = None,
    has_initial_state: None | bool = None,
    chunk_inverse: str = "block_doubling",
) -> tuple[Array, None | Array]:
  """Optimized JAX implementation of Gated Delta Rule.

  With `segment_ids`, raw IDs are canonicalized (non-adjacent repeats of one ID
  are separate documents). When `has_initial_state` (default:
  `initial_state is not None`), `initial_state` continues the first document.
  """
  if chunk_inverse not in ("solve", "block_doubling"):
    raise ValueError(f"Expected chunk_inverse in ('solve', 'block_doubling'), got {chunk_inverse!r}.")
  if has_initial_state is None:
    has_initial_state = initial_state is not None
  # =========================================================================
  # STAGE 1: PREPARATION & PADDING
  # =========================================================================
  initial_dtype = query.dtype

  if use_qk_norm_in_gdn:
    # Normalize in the wider of the input and compute dtypes, so a float32 `compute_dtype` (gdn_float32_compute)
    # also gets a float32 L2 norm, as in the HF reference and the tpu_inference Pallas GDN kernel.
    norm_dtype = jnp.promote_types(query.dtype, compute_dtype)
    query = l2norm(query.astype(norm_dtype), dim=-1, eps=1e-6)
    key = l2norm(key.astype(norm_dtype), dim=-1, eps=1e-6)

  g = g.astype(jnp.float32)

  # 2. Cast inputs to the requested compute_dtype (cfg.dtype, or float32 with gdn_float32_compute)
  query = query.astype(compute_dtype)
  key = key.astype(compute_dtype)
  value = value.astype(compute_dtype)
  beta = beta.astype(compute_dtype)

  # Scale Query (keep in compute_dtype)
  scale = jax.lax.rsqrt(jnp.array(query.shape[-1], dtype=jnp.float32)).astype(compute_dtype)
  query = query * scale

  B, seq_len, H_k, K_dim = key.shape
  H = value.shape[2]
  V_dim = value.shape[-1]
  if H % H_k != 0:
    raise ValueError(f"Expected value heads ({H}) to be divisible by key heads ({H_k}).")
  repeats = H // H_k

  pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
  if pad_len > 0:

    def pad_fn(x, val=0.0):
      return jnp.pad(
          x,
          ((0, 0), (0, pad_len)) + ((0, 0),) * (x.ndim - 2),
          constant_values=val,
      )

    query = pad_fn(query)
    key = pad_fn(key)
    value = pad_fn(value)
    g = pad_fn(g)
    beta = pad_fn(beta)

  num_chunks = query.shape[1] // chunk_size

  # Helper: (B, S, H_x, D) -> (B, N, H_x, C, D)
  def to_chunk(x):
    return x.reshape(B, num_chunks, chunk_size, x.shape[2], -1).transpose(0, 1, 3, 2, 4)

  # Helper for scalars: (B, S, H) -> (B, N, H, C)
  def to_chunk_scalar(x):
    return x.reshape(B, num_chunks, chunk_size, H).transpose(0, 1, 3, 2)

  q_c = to_chunk(query)
  k_c = to_chunk(key)
  v_c = to_chunk(value)
  g_c = to_chunk_scalar(g)
  beta_c = to_chunk_scalar(beta)

  # =========================================================================
  # STAGE 2: INTRA-CHUNK PRE-COMPUTATION (Parallel)
  # =========================================================================
  if segment_ids is not None:
    (
        q_c,
        k_c,
        v_c,
        g_c,
        beta_c,
        g_cumsum,
        mask_strict,
        mask_causal,
        m_in,
        m_out,
        m_keep,
        valid_c,
    ) = gdn_packing.prepare_jax_gdn_segment_masks(
        segment_ids,
        q_c,
        k_c,
        v_c,
        g_c,
        beta_c,
        batch_size=B,
        seq_len=seq_len,
        num_chunks=num_chunks,
        chunk_size=chunk_size,
        cp_axis=cp_axis,
        init_seg=init_seg,
        has_initial_state=has_initial_state,
    )
  else:
    # Cumulative decay (Must be float32)
    g_cumsum = jnp.cumsum(g_c, axis=-1)
    mask_strict = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=-1)
    mask_causal = None
    m_in = None
    m_out = None
    m_keep = None
    valid_c = None

  # Compute k_c @ k_c^T at H_k key heads before expanding across grouped value heads.
  kk = jnp.matmul(k_c, k_c.swapaxes(-1, -2), precision=jax.lax.Precision.HIGHEST).astype(jnp.float32)
  if repeats > 1:
    kk = jnp.repeat(kk, repeats, axis=2)

  # Apply mask BEFORE exp to prevent 'inf' gradients
  g_diff = g_cumsum[..., :, None] - g_cumsum[..., None, :]
  g_diff = jnp.where(mask_strict, g_diff, -1e30)

  S = kk * (beta_c.astype(jnp.float32)[..., :, None] * jnp.exp(g_diff))
  S = jnp.where(mask_strict, S, 0.0)

  # Inversion (A) - Strictly float32
  if chunk_inverse == "block_doubling":
    A = gdn_packing.block_doubling_unit_lower_inverse(S, chunk_size)
  else:
    identity = jnp.eye(chunk_size, dtype=jnp.float32)
    identity_broadcasted = jnp.broadcast_to(identity, S.shape)
    A = jax.scipy.linalg.solve_triangular(identity + S, identity_broadcasted, lower=True, unit_diagonal=True)
  A = checkpoint_name(A, "gdn_t_inv")

  # 5. WY Factors
  v_beta = v_c * beta_c[..., None]
  u_chunks = jnp.matmul(A, v_beta.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)
  u_chunks = checkpoint_name(u_chunks.astype(compute_dtype), "gdn_chunk_states")

  k_c_v = jnp.repeat(k_c, repeats, axis=2) if repeats > 1 else k_c
  k_beta = k_c_v * beta_c[..., None]
  g_fwd_factor = jnp.exp(g_cumsum) * m_in if m_in is not None else jnp.exp(g_cumsum)
  k_beta_g = k_beta.astype(jnp.float32) * g_fwd_factor[..., None]
  w_chunks = jnp.matmul(A, k_beta_g, precision=jax.lax.Precision.HIGHEST)
  w_chunks = checkpoint_name(w_chunks.astype(compute_dtype), "gdn_chunk_states")

  # =========================================================================
  # STAGE 3: INTER-CHUNK RECURRENCE (Scan)
  # =========================================================================
  scan_perm_vec = (1, 0, 2, 3, 4)
  scan_perm_scl = (1, 0, 2, 3)

  w_scan = w_chunks.transpose(scan_perm_vec)
  u_scan = u_chunks.transpose(scan_perm_vec)
  k_scan = k_c.transpose(scan_perm_vec)
  q_scan = q_c.transpose(scan_perm_vec)
  g_scan = g_cumsum.transpose(scan_perm_scl)

  if initial_state is None:
    h_init = jnp.zeros((B, H, K_dim, V_dim), dtype=jnp.float32)
  else:
    h_init = initial_state.astype(jnp.float32)

  if segment_ids is not None:
    m_in_scan = m_in.transpose(scan_perm_scl)
    m_out_scan = m_out.transpose(scan_perm_scl)
    m_keep_scan = m_keep.transpose(scan_perm_scl)
    mask_causal_scan = mask_causal.transpose(scan_perm_vec)
    valid_c_scan = valid_c.transpose(scan_perm_scl)
    xs = (
        w_scan,
        u_scan,
        q_scan,
        k_scan,
        g_scan,
        m_in_scan,
        m_out_scan,
        m_keep_scan,
        mask_causal_scan,
        valid_c_scan,
    )
  else:
    m_out_scan = None
    m_keep_scan = None
    xs = (w_scan, u_scan, q_scan, k_scan, g_scan)

  def scan_body(h, args):
    if segment_ids is not None:
      w, u, q, k, g, m_in_i, m_out_i, m_keep_i, mask_intra, valid_c_i = args
    else:
      w, u, q, k, g = args
      m_in_i = None
      m_out_i = None
      m_keep_i = None
      mask_intra = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool))
      valid_c_i = None
    prec = jax.lax.Precision.HIGHEST

    # Compute intra-chunk q @ k^T at H_k key heads before expanding to H value heads.
    attn = jnp.matmul(q, k.swapaxes(-1, -2), precision=prec).astype(jnp.float32)
    if repeats > 1:
      attn = jnp.repeat(attn, repeats, axis=1)
      q_v = jnp.repeat(q, repeats, axis=1)
      k_v = jnp.repeat(k, repeats, axis=1)
    else:
      q_v = q
      k_v = k

    # --- Output Computation ---
    # 1. Inter-chunk: q(dtype) * exp(g)(f32) -> f32
    g_exp_fwd = jnp.exp(g) * m_in_i if m_in_i is not None else jnp.exp(g)
    q_g = q_v.astype(jnp.float32) * g_exp_fwd[..., None]
    attn_inter = jnp.matmul(q_g, h, precision=prec)

    # 2. Delta Rule Subtraction (v_prime and v_new)
    # w serves as k_cumdecay, u serves as value_intra
    v_prime = jnp.matmul(w.astype(jnp.float32), h, precision=prec)
    v_new = u.astype(jnp.float32) - v_prime

    # 3. Intra-chunk decay mask
    g_diff = g[..., :, None] - g[..., None, :]
    g_diff = jnp.where(mask_intra, g_diff, -1e30)

    attn_i = attn * jnp.exp(g_diff)
    attn_i = jnp.where(mask_intra, attn_i, 0.0)

    # Note: We do NOT multiply attn_i by beta here. The Delta rule mathematically
    # absorbed beta inside v_new (via u).

    # 4. Combine Core Output
    term2 = jnp.matmul(attn_i, v_new, precision=prec)
    o_c = attn_inter + term2
    if valid_c_i is not None:
      o_c = jnp.where(valid_c_i[..., None], o_c, 0.0)

    # --- State Update ---
    g_i_last_exp = jnp.exp(g[..., -1, None, None])
    if m_keep_i is not None:
      g_i_last_exp = g_i_last_exp * m_keep_i[..., None]
    h_new = h * g_i_last_exp

    # Apply Delta Rule K decay to state
    if m_out_i is not None:
      bwd_diff = jnp.where(m_out_i > 0.5, g[..., -1, None] - g, -1e30)
      g_diff_exp_state = (jnp.exp(bwd_diff) * m_out_i)[..., None]
    else:
      g_diff_exp_state = jnp.exp(g[..., -1, None] - g)[..., None]
    k_i_g_diff = k_v.astype(jnp.float32) * g_diff_exp_state

    update_term = jnp.matmul(k_i_g_diff.swapaxes(-1, -2), v_new, precision=prec)
    h_new = h_new + update_term

    return h_new, o_c

  if cp_axis is None:
    final_h, o_chunks = lax.scan(scan_body, h_init, xs)
  else:
    # Sequence is sharded over cp_axis, so a sequential scan over chunks is not
    # available. Fold the local chunks into one affine map, exchange those, then
    # replay locally from the correct incoming state. See kernels/attention/gdn_cp.py.
    k_v_scan = jnp.repeat(k_scan, repeats, axis=2) if repeats > 1 else k_scan
    A_loc, B_loc = gdn_cp.compose_local(w_scan, u_scan, k_v_scan, g_scan, m_out=m_out_scan, m_keep=m_keep_scan)
    h_in, final_h = gdn_cp.incoming_state(A_loc, B_loc, h_init, cp_axis)
    _, o_chunks = lax.scan(scan_body, h_in, xs)

  # =========================================================================
  # STAGE 4: FINALIZATION
  # =========================================================================
  o = o_chunks.transpose(1, 0, 3, 2, 4)
  o = o.reshape(B, -1, H, V_dim)

  if pad_len > 0:
    o = o[:, :seq_len, :, :]

  o = o.astype(initial_dtype)

  return o, (final_h.astype(compute_dtype) if initial_state is not None else None)


def jax_ar_gated_delta_rule(
    query: Array,
    key: Array,
    value: Array,
    g: Array,
    beta: Array,
    initial_state: Array,
    use_qk_norm_in_gdn: bool = False,
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[Array, Array]:
  """Highly optimized step for Autoregressive Decoding (seq_len == 1)."""
  # Shapes: q, k (B, 1, H, K_dim) | v (B, 1, H, V_dim) | g, beta (B, 1, H)
  initial_dtype = query.dtype

  if use_qk_norm_in_gdn:
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)

  query = query.astype(compute_dtype)
  key = key.astype(compute_dtype)
  value = value.astype(compute_dtype)
  beta = beta.astype(compute_dtype)
  g = g.astype(jnp.float32)

  # Strip the seq_len=1 dimension to avoid broadcast overhead
  q = query.squeeze(1)
  k = key.squeeze(1)
  v = value.squeeze(1)
  g = g.squeeze(1)
  beta = beta.squeeze(1)

  scale = jax.lax.rsqrt(jnp.array(q.shape[-1], dtype=jnp.float32)).astype(compute_dtype)
  q = q * scale

  attn_intra = jnp.sum(q.astype(jnp.float32) * k.astype(jnp.float32), axis=-1, keepdims=True)
  if v.shape[1] != q.shape[1]:
    if v.shape[1] % q.shape[1] != 0:
      raise ValueError(f"Expected value heads ({v.shape[1]}) to be divisible by key heads ({q.shape[1]}).")
    repeats = v.shape[1] // q.shape[1]
    q = jnp.repeat(q, repeats, axis=1)
    k = jnp.repeat(k, repeats, axis=1)
    attn_intra = jnp.repeat(attn_intra, repeats, axis=1)

  g_exp = jnp.exp(g)[..., None]
  beta_exp = beta[..., None]

  k_beta = k * beta_exp
  v_beta = v * beta_exp

  state = initial_state.astype(jnp.float32)

  # v_prime = state @ (k_beta * exp(g))
  k_cumdecay = (k_beta.astype(jnp.float32) * g_exp)[..., None, :]  # (B, H, 1, K)
  v_prime = jnp.matmul(k_cumdecay, state, precision=jax.lax.Precision.HIGHEST).squeeze(-2)

  v_new = v_beta.astype(jnp.float32) - v_prime

  # Core Output
  q_g = (q.astype(jnp.float32) * g_exp)[..., None, :]  # (B, H, 1, K)
  attn_inter = jnp.matmul(q_g, state, precision=jax.lax.Precision.HIGHEST).squeeze(-2)

  core_attn_out = attn_inter + attn_intra * v_new

  # State Update: new_state = state * exp(g) + k^T @ v_new
  new_state = state * g_exp[..., None] + jnp.matmul(
      k.astype(jnp.float32)[..., None],
      v_new[..., None, :],
      precision=jax.lax.Precision.HIGHEST,
  )

  # Restore sequence dimension
  core_attn_out = core_attn_out[:, None, :, :].astype(initial_dtype)

  return core_attn_out, new_state


def resolve_mamba_state_indices(attention_metadata: Any) -> jax.Array | None:
  """Returns vLLM's per-request recurrent-state slot ids, or None.

  tpu-inference has exposed these as `attention_metadata.mamba_state_indices`
  and, in newer revisions, as `attention_metadata.mamba.state_indices`
  (`MambaMetadata`). Both are None under mamba prefix caching
  (`mamba_cache_mode="align"`), where the slot is looked up in the block table
  instead. Not specific to GDN: any recurrent layer served by vLLM can use it.
  """
  if attention_metadata is None:
    return None
  state_indices = getattr(attention_metadata, "mamba_state_indices", None)
  if state_indices is None:
    mamba_metadata = getattr(attention_metadata, "mamba", None)
    if mamba_metadata is not None:
      state_indices = getattr(mamba_metadata, "state_indices", None)
  return state_indices


class Qwen3NextGatedDeltaNet(nnx.Module):
  """
  This module implements the full end-to-end logic of a Gated Delta Network layer.

  End-to-End Equations Implemented:
  Let `x` be the input `hidden_states`.

  Step A: Input Projections
  1. (q_raw, k_raw, v_raw, z) = Linear_qkvz(x)
  2. (b, a) = Linear_ba(x)

  Step B: 1D Convolution
  1. qkv_conv = silu(Conv1D(concatenate(q_raw, k_raw, v_raw)))
  2. (q, k, v) = split(qkv_conv)

  Step C: Gated Delta Rule (Recurrent Core)
  1. Gates: β=sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias)
  2. Core Calculation: core_attn_out = jax_chunk_gated_delta_rule(q, k, v, g, β)

  Step D: Final Output Stage
  1. y = RMSNorm(core_attn_out) * silu(z)
  2. output = Linear_out(y)
  """

  def __init__(
      self,
      config: Config,
      inputs_shape: tuple | None = None,
      mesh=None,
      dtype: DType = jnp.float32,
      model_mode: str = MODEL_MODE_TRAIN,
      quant: None | Quant = None,
      *,
      rngs: nnx.Rngs,
  ):
    """
    Args:
      config: MaxText configuration object.
      mesh: Optional JAX device mesh (required for vLLM paged-state path).
      quant: Optional quantization configuration.
      rngs: The random number generators for initialization, passed by the nnx.to_linen wrapper.
    """
    self.config = config
    self.mesh = mesh
    self.quant = quant

    self._gdn_replicate_expert = os.environ.get("MAXTEXT_GDN_REPLICATE_EXPERT", "False").lower() == "true"
    cfg = self.config

    in_features = cfg.emb_dim
    self.num_v_heads = cfg.gdn_num_value_heads
    self.num_k_heads = cfg.gdn_num_key_heads
    self.head_k_dim = cfg.gdn_key_head_dim
    self.head_v_dim = cfg.gdn_value_head_dim
    self.key_dim = self.head_k_dim * self.num_k_heads
    self.value_dim = self.head_v_dim * self.num_v_heads
    conv_dim = self.key_dim * 2 + self.value_dim
    conv_kernel_size = cfg.gdn_conv_kernel_dim
    self.v_heads_per_k_head = self.num_v_heads // self.num_k_heads

    if model_mode != MODEL_MODE_TRAIN and inputs_shape is not None:
      runtime_batch_size = inputs_shape[0]

      self.cache = kvcache.KVCache(
          max_prefill_length=cfg.max_prefill_predict_length,
          max_target_length=cfg.max_target_length,
          batch=runtime_batch_size,
          key_seq_len=1,
          value_seq_len=1,
          key_heads=self.num_v_heads,
          value_heads=self.num_v_heads,
          key_head_size=self.head_k_dim,
          value_head_size=self.head_v_dim,
          dtype=dtype,
          is_gdn=True,
          conv_kernel_size=conv_kernel_size,
          conv_dim=conv_dim,
          model_mode=model_mode,
          rngs=rngs,
      )
    else:
      self.cache = None  # No cache for train mode or when inputs_shape not provided

    block_size = getattr(cfg, "weight_block_size", None)
    logical_rules_cfg = getattr(cfg, "logical_axis_rules", ()) or ()
    gdn_embed_axis = "embed_gdn" if any(rule[0] == "embed_gdn" for rule in logical_rules_cfg) else "embed_attn"

    train_fp8_projections = bool(getattr(cfg, "gdn_fp8_projections", False)) and model_mode == MODEL_MODE_TRAIN

    # Submodule instantiations
    self.in_proj_qkvz = DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=(self.key_dim * 2 + self.value_dim * 2),
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "in_proj_qkvz"),
        kernel_axes=(gdn_embed_axis, "gdn_head"),
        matmul_precision=cfg.matmul_precision,
        shard_mode=cfg.shard_mode,
        block_size=block_size,
        quant=None if train_fp8_projections else get_quant(cfg, "in_proj_qkvz", self.quant),
        rngs=rngs,
    )
    self.in_proj_ba = DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=(self.num_v_heads * 2),
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "in_proj_ba"),
        kernel_axes=(gdn_embed_axis, "gdn_head"),
        matmul_precision=cfg.matmul_precision,
        shard_mode=cfg.shard_mode,
        quant=get_quant(cfg, "in_proj_ba", self.quant),
        rngs=rngs,
    )

    def conv_kernel_init(key, shape, dtype=jnp.float32):
      sample_dtype = jnp.float32 if jnp.dtype(dtype).itemsize < 2 else dtype
      return jax.nn.initializers.lecun_normal()(key, shape, sample_dtype).astype(dtype)

    self.conv1d = nnx.Conv(
        in_features=conv_dim,
        out_features=conv_dim,
        kernel_size=(conv_kernel_size,),
        feature_group_count=conv_dim,  # Depthwise
        padding="CAUSAL",
        use_bias=False,
        dtype=cfg.dtype,
        param_dtype=get_weight_dtype(cfg, "conv1d"),
        kernel_init=conv_kernel_init,
        precision=cfg.matmul_precision,
        rngs=rngs,
    )

    # Initialize A_log to match torch.log(torch.uniform(0, 16))
    def a_log_init(key, shape, dtype=jnp.float32):
      # Sample from Uniform(epsilon, 16) to avoid log(0)
      a_vals = jax.random.uniform(key, shape=shape, dtype=jnp.float32, minval=1e-9, maxval=16.0)
      return jnp.log(a_vals).astype(dtype)

    self.A_log = nnx.Param(a_log_init(rngs.params(), (self.num_v_heads,), dtype=get_weight_dtype(cfg, "A_log")))
    self.dt_bias = nnx.Param(
        nnx.initializers.ones(
            rngs.params(),
            (self.num_v_heads,),
            dtype=get_weight_dtype(cfg, "dt_bias"),
        )
    )

    self.norm = Qwen3NextRMSNormGated(
        num_features=self.head_v_dim,  # Normalize over the head dimension (D_v)
        epsilon=cfg.normalization_layer_epsilon,
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "norm"),
        shard_mode=cfg.shard_mode,
        rngs=rngs,
    )
    self.out_proj = DenseGeneral(
        in_features_shape=self.value_dim,
        out_features_shape=(in_features,),
        dtype=cfg.dtype,
        weight_dtype=get_weight_dtype(cfg, "out_proj"),
        kernel_axes=("gdn_head", gdn_embed_axis),
        matmul_precision=cfg.matmul_precision,
        shard_mode=cfg.shard_mode,
        block_size=block_size,
        quant=None if train_fp8_projections else get_quant(cfg, "out_proj", self.quant),
        rngs=rngs,
    )

  def _explicit_activation_shardings(self, batch: int):
    """Physical layouts for the GatedDeltaNet activations under explicit sharding.

    Explicit sharding cannot infer a layout across the reshapes, the head repeat
    or the
    shard_map boundary in `__call__`, so every intermediate is pinned to the
    logical
    axes the auto path already asks GSPMD for.

    Returns:
      `(flat, head, state)` shardings for `(B, S, H*D)`, `(B, S, H, D)` and
      `(B, H, D_k, D_v)` shaped activations, all `None` under `ShardMode.AUTO`.
    """
    if self.config.shard_mode != ShardMode.EXPLICIT or self.mesh is None:
      return None, None, None

    logical_rules = get_logical_axis_rules()
    # Same sequence axis the shard_map specs below use: replicated unless a
    # context axis carries it.
    cp_len = LENGTH if gdn_context_axes(self.config) else None

    def _sharding(logical_axes):
      pspec = logical_to_mesh_axes(logical_axes, mesh=self.mesh, rules=logical_rules)
      # Training microbatches can be smaller than the physical batch partition.
      # Only dim 0 is inspected, so the trailing sizes are placeholders.
      shape = (batch,) + (1,) * (len(logical_axes) - 1)
      pspec = remove_incompatible_mesh_axes_from_partition_spec(
          pspec, shape, self.mesh, dims=(0,), allow_remove_axes=True
      )
      return jax.sharding.NamedSharding(self.mesh, pspec)

    gdn_head_axis = HEAD if self.config.attention in ("vllm_rpa", "vllm_batched_rpa") else KV_HEAD
    return (
        _sharding((KV_BATCH, cp_len, gdn_head_axis)),
        _sharding((KV_BATCH, cp_len, gdn_head_axis, None)),
        _sharding((KV_BATCH, gdn_head_axis, None, None)),
    )

  @staticmethod
  def _custom_vjp_dense_kernel(dense: DenseGeneral, option: str, name: str) -> Array:
    """Reads `dense.kernel` cast to `dense.dtype` for custom-VJP projection paths (`gdn_in_proj_kernel_order`, FP8)."""
    if (
        dense.quant is not None
        or getattr(dense, "kernel_scale", None) is not None
        or getattr(dense, "bias", None) is not None
        or getattr(dense, "parameter_memory_host_offload", False)
        or getattr(dense, "use_two_stage_all_gather", False)
        or getattr(dense, "gathered_kernel_axes", None) is not None
        or dense.shard_mode == ShardMode.EXPLICIT
        or len(dense.in_features_shape) != 1
        or len(dense.out_features_shape) != 1
    ):
      raise ValueError(
          f"{option}=True supports only an unquantized {name} kernel without bias, kept on device,"
          " without two-stage or gather-once kernel all-gather, in auto shard mode."
      )
    if isinstance(dense.kernel, nnx.Variable):
      kernel = dense.kernel[...]
    elif hasattr(dense.kernel, "get_value"):
      kernel = dense.kernel.get_value()
    elif isinstance(dense.kernel, (dict, nnx.State)) and "value" in dense.kernel:
      kernel = dense.kernel["value"]
    else:
      kernel = dense.kernel
    return jnp.asarray(kernel, dense.dtype)

  def _gathered_kernel_sharding(self, ndim: int):
    """Sharding a projection kernel is gathered to before its matmul: replicated, or `None` without a mesh."""
    return None if self.mesh is None else jax.sharding.NamedSharding(self.mesh, P(*((None,) * ndim)))

  def _is_gdn_head_sharded(self, kernel_shape: tuple[int, ...]) -> bool:
    """Returns True when `in_proj_qkvz`'s `gdn_head` column axis is sharded across >1 mesh devices."""
    if self.mesh is None:
      return False
    logical_rules = get_logical_axis_rules() or getattr(self.config, "logical_axis_rules", ())
    pspec = logical_to_mesh_axes(self.in_proj_qkvz.kernel_axes, mesh=self.mesh, rules=logical_rules)
    pspec = remove_incompatible_mesh_axes_from_partition_spec(pspec, kernel_shape, self.mesh, allow_remove_axes=True)
    col_entry = pspec[1]
    if col_entry is None:
      return False
    axes = col_entry if isinstance(col_entry, tuple) else (col_entry,)
    return any(ax in self.mesh.axis_names and self.mesh.shape[ax] > 1 for ax in axes)

  def _fp8_projection_layout(
      self,
      batch: int,
      *,
      col_perm_groups: tuple[int, tuple[int, ...]] | None = None,
      col_sharded: bool = False,
  ) -> gdn_fp8_projections.ProjectionLayout:
    """Builds `ProjectionLayout` (kernel gather sharding + token PartitionSpec) for `gdn_fp8_projections`."""
    if self.mesh is None:
      return gdn_fp8_projections.ProjectionLayout(col_perm_groups=col_perm_groups, col_sharded=col_sharded)
    logical_rules, cp_axes_active, cp_axis_for_pspec, cp_len = get_gdn_cp_sharding_info(self.config, self.mesh)
    token_spec = logical_to_mesh_axes((KV_BATCH, cp_len), mesh=self.mesh, rules=logical_rules)
    if cp_axes_active and token_spec[1] is None:
      token_spec = P(token_spec[0], cp_axis_for_pspec)
    token_spec = remove_incompatible_mesh_axes_from_partition_spec(
        token_spec, (batch, 1), self.mesh, dims=(0,), allow_remove_axes=True
    )
    return gdn_fp8_projections.ProjectionLayout(
        gathered_sharding=self._gathered_kernel_sharding(2),
        mesh=self.mesh,
        token_spec=token_spec,
        col_perm_groups=col_perm_groups,
        col_sharded=col_sharded,
    )

  def _fp8_projection(self, dense: DenseGeneral, inputs: Array, name: str) -> Array:
    """Runs `dense(inputs)` as a dynamic-absmax FP8 matmul (`gdn_fp8_projections`)."""
    kernel = self._custom_vjp_dense_kernel(dense, "gdn_fp8_projections", name)
    if inputs.shape[-1] != kernel.shape[0]:
      raise ValueError(f"{name}: input dimension {inputs.shape[-1]} does not match kernel {kernel.shape[0]}.")
    x = jnp.asarray(inputs, dense.dtype)
    (output,) = quantizations.without_qwix_interception(gdn_fp8_projections.fp8_projection)(
        x, kernel, (), self._fp8_projection_layout(x.shape[0])
    )
    if name not in _GDN_FP8_LOGGED:
      _GDN_FP8_LOGGED.add(name)
      max_logging.log(
          f"[gdn_fp8_projections] {name} {x.shape} x {kernel.shape} -> {output.shape}: FP8 matmuls (fwd E4M3 x E4M3,"
          " dgrad E5M2 x E4M3 reusing forward kernel, wgrad with folded per-token scales)"
      )
    return output

  def _in_proj_qkvz_kernel_order(self, hidden_states: Array, head_sharding, fp8: bool = False) -> tuple[Array, Array]:
    """Runs `in_proj_qkvz` directly in flat `[q | k | v]` + `z` order sharing one kernel gather."""
    dense = self.in_proj_qkvz
    kernel = self._custom_vjp_dense_kernel(dense, "gdn_in_proj_kernel_order", "in_proj_qkvz")
    v_dim_per_k_head = self.v_heads_per_k_head * self.head_v_dim
    col_perm_groups = (
        self.num_k_heads,
        (self.head_k_dim, self.head_k_dim, v_dim_per_k_head, v_dim_per_k_head),
    )
    col_sharded = self._is_gdn_head_sharded(kernel.shape)
    num_qkv = 2 * self.key_dim + self.value_dim
    gathered_sharding = self._gathered_kernel_sharding(kernel.ndim)
    x = jnp.asarray(hidden_states, dense.dtype)
    if fp8:
      layout = self._fp8_projection_layout(x.shape[0], col_perm_groups=col_perm_groups, col_sharded=col_sharded)
      qkv, z = quantizations.without_qwix_interception(gdn_fp8_projections.fp8_projection)(x, kernel, (num_qkv,), layout)
    else:
      qkv, z = _gdn_in_proj_kernel_order_dot(
          x,
          kernel,
          num_qkv,
          col_perm_groups,
          col_sharded,
          lax.Precision(dense.matmul_precision),
          gathered_sharding,
      )
    if "logged" not in _GDN_IN_PROJ_KERNEL_ORDER_LOGGED:
      _GDN_IN_PROJ_KERNEL_ORDER_LOGGED.add("logged")
      max_logging.log(
          f"[gdn_in_proj_kernel_order] in_proj_qkvz -> qkv {qkv.shape} + z {z.shape}: one gathered kernel,"
          " float32-sum input gradient" + (" (FP8 matmuls, gdn_fp8_projections)" if fp8 else "")
      )
    qkv = checkpoint_name(qkv, "qkv_proj")
    z = checkpoint_name(z, "qkv_proj")
    batch, seq_len = hidden_states.shape[:2]
    z = jnp.reshape(z, (batch, seq_len, self.num_v_heads, self.head_v_dim), out_sharding=head_sharding)
    return qkv, z

  @staticmethod
  def _mamba_block_table_slots(
      attention_metadata,
      seq_lens,
      query_start_loc,
      mamba_block_size: int,
      padded_num_reqs_per_dp: int,
      dp_size: int,
      local_rows: int,
  ):
    """Fallback slot resolver for older tpu-inference pins lacking `resolve_gdn_state_slots`."""
    block_tables = attention_metadata.block_tables
    num_reqs_total = attention_metadata.seq_lens.shape[0]
    block_tables = jnp.reshape(block_tables, (num_reqs_total, -1))
    max_num_reqs_per_dp = num_reqs_total // dp_size
    block_tables_sliced = jnp.reshape(
        jnp.reshape(block_tables, (dp_size, max_num_reqs_per_dp, -1))[:, :padded_num_reqs_per_dp, :],
        (-1, block_tables.shape[-1]),
    )

    query_start_loc_reshaped = jnp.reshape(query_start_loc, (dp_size, padded_num_reqs_per_dp + 1))
    query_lens = jnp.reshape(query_start_loc_reshaped[:, 1:] - query_start_loc_reshaped[:, :-1], (-1,))
    num_computed = seq_lens - query_lens

    read_col = jnp.maximum(num_computed - 1, 0) // mamba_block_size
    write_col = jnp.maximum(seq_lens - 1, 0) // mamba_block_size
    batch_idx = jnp.arange(seq_lens.shape[0])

    write_state_indices = jnp.clip(block_tables_sliced[batch_idx, write_col], 0, local_rows - 1)
    read_state_indices = jnp.clip(block_tables_sliced[batch_idx, read_col], 0, local_rows - 1)
    return write_state_indices.astype(jnp.int32), read_state_indices.astype(jnp.int32)

  def _try_fused_tokamax_qkv(
      self,
      *,
      qkv: Array,
      a: Array,
      b: Array,
      packed_segment_ids: Array | None,
      conv_kernel_size: int,
      model_mode: str,
      active_cache: Any,
      gdn_head_axis: str,
      head_sharding: jax.sharding.NamedSharding | None,
  ) -> Array | None:
    """Runs fused 3D qkv+conv1d+gate Tokamax GDN if eligible, else None."""
    cfg = self.config
    if not (
        cfg.use_tokamax_gdn
        and model_mode == MODEL_MODE_TRAIN
        and active_cache is None
        # Gate fused 3D qkv+conv1d+gate to packed training
        # (`packed_segment_ids is not None`) to avoid unpacked HBM regressions
        # (`remat_policy=none` saving both `qkv_raw` and `qkv_conv`) and
        # preserve `_chunk_gdn_fwd_single_kernel`.
        and packed_segment_ids is not None
        and 1 <= conv_kernel_size <= 4
        and tokamax_gdn.supports_fused_qkv()
    ):
      return None

    conv_bias_val = (
        self.conv1d.bias[...]
        if getattr(self.conv1d, "bias", None) is not None
        else None
    )
    conv_weight_2d = self.conv1d.kernel[...][:, 0, :]
    a_log = jnp.asarray(self.A_log[...], dtype=jnp.float32)
    dt_bias = jnp.asarray(self.dt_bias[...], dtype=jnp.float32)

    bs_needs_concrete_mesh = (
        getattr(cfg, "enable_batch_split", False)
        and jax.sharding.get_abstract_mesh().empty
    )
    a_sharding = getattr(jax.typeof(a), "sharding", None)
    has_active_mesh = isinstance(a_sharding, jax.sharding.NamedSharding) and (
        not bs_needs_concrete_mesh
        or (
            self.mesh is not None
            and not getattr(
                a_sharding, "mesh", jax.sharding.AbstractMesh((), ())
            ).empty
        )
    )
    use_mesh = self.mesh is not None and (
        cfg.shard_mode != ShardMode.EXPLICIT or has_active_mesh
    )
    if use_mesh:
      assert self.mesh is not None
      logical_rules, cp_axes_active, cp_axis_for_pspec, cp_len = (
          get_gdn_cp_sharding_info(cfg, self.mesh)
      )
      cp_size = (
          math.prod(self.mesh.shape[ax] for ax in cp_axes_active)
          if cp_axes_active
          else 1
      )
      use_head_cp, _ = resolve_gdn_cp_mode(
          cfg, cp_size, self.num_k_heads, model_mode, prefer_head_cp=True
      )
      g_beta_pspec = logical_to_mesh_axes(
          (KV_BATCH, cp_len, gdn_head_axis),
          mesh=self.mesh,
          rules=logical_rules,
      )
      if cp_axes_active and g_beta_pspec[1] is None:
        g_beta_pspec = jax.sharding.PartitionSpec(
            g_beta_pspec[0], cp_axis_for_pspec, *g_beta_pspec[2:]
        )
      g_beta_pspec = remove_incompatible_mesh_axes_from_partition_spec(
          g_beta_pspec,
          a.shape,
          self.mesh,
          dims=(0,),
          allow_remove_axes=True,
      )
      if use_head_cp or g_beta_pspec[2] is not None:
        return None

      qkv_flat_pspec = jax.sharding.PartitionSpec(
          g_beta_pspec[0], g_beta_pspec[1], None
      )
      out_4d_pspec = jax.sharding.PartitionSpec(
          g_beta_pspec[0], g_beta_pspec[1], None, None
      )
      conv_w_pspec = jax.sharding.PartitionSpec(None, None)
      conv_b_pspec = (
          jax.sharding.PartitionSpec(None)
          if conv_bias_val is not None
          else jax.sharding.PartitionSpec()
      )
      head_1d_pspec = jax.sharding.PartitionSpec(None)
      seg_pspec = jax.sharding.PartitionSpec(g_beta_pspec[0], g_beta_pspec[1])

      qkv_sharded = qkv
      a_sharded = a
      b_sharded = b
      seg_sharded = packed_segment_ids
      if cfg.shard_mode == ShardMode.EXPLICIT:

        def _reshard_fast(arr, spec):
          target = (
              jax.sharding.NamedSharding(self.mesh, spec)
              if bs_needs_concrete_mesh
              else spec
          )
          return jax.sharding.reshard(arr, target)

        qkv_sharded = _reshard_fast(qkv, qkv_flat_pspec)
        conv_weight_2d = _reshard_fast(conv_weight_2d, conv_w_pspec)
        if conv_bias_val is not None:
          conv_bias_val = _reshard_fast(conv_bias_val, conv_b_pspec)
        a_sharded = _reshard_fast(a, g_beta_pspec)
        b_sharded = _reshard_fast(b, g_beta_pspec)
        a_log = _reshard_fast(a_log, head_1d_pspec)
        dt_bias = _reshard_fast(dt_bias, head_1d_pspec)
        seg_sharded = _reshard_fast(seg_sharded, seg_pspec)

      cp_axes_for_scan = cp_axes_active or None

      @functools.partial(
          jax.shard_map,
          mesh=self.mesh,
          in_specs=(
              qkv_flat_pspec,
              conv_w_pspec,
              conv_b_pspec,
              g_beta_pspec,
              g_beta_pspec,
              head_1d_pspec,
              head_1d_pspec,
              seg_pspec,
          ),
          out_specs=out_4d_pspec,
          check_vma=False,
      )
      def _shard_mapped_fused_tokamax(
          qkv_l, cw_l, cb_l, a_l, b_l, alog_l, dtb_l, seg_l
      ):
        out, _ = tokamax_gdn.tokamax_fused_gated_delta_rule(
            qkv=qkv_l,
            conv_weight=cw_l,
            conv_bias=cb_l,
            a=a_l,
            b=b_l,
            a_log=alog_l,
            delta_time_bias=dtb_l,
            num_k_heads=self.num_k_heads,
            num_v_heads=self.num_v_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            chunk_size=cfg.gdn_chunk_size,
            use_qk_norm_in_gdn=cfg.use_qk_norm_in_gdn,
            compute_dtype=cfg.dtype,
            two_pass_bf16=cfg.gdn_two_pass_bf16,
            mesh=self.mesh,
            cp_axis=cp_axes_for_scan,
            segment_ids=seg_l,
        )
        return out

      core_attn_out = _shard_mapped_fused_tokamax(
          qkv_sharded,
          conv_weight_2d,
          conv_bias_val,
          a_sharded,
          b_sharded,
          a_log,
          dt_bias,
          seg_sharded,
      )
      if cfg.shard_mode == ShardMode.EXPLICIT and head_sharding is not None:
        core_attn_out = jax.sharding.reshard(core_attn_out, head_sharding)
    else:
      core_attn_out, _ = tokamax_gdn.tokamax_fused_gated_delta_rule(
          qkv=qkv,
          conv_weight=conv_weight_2d,
          conv_bias=conv_bias_val,
          a=a,
          b=b,
          a_log=a_log,
          delta_time_bias=dt_bias,
          num_k_heads=self.num_k_heads,
          num_v_heads=self.num_v_heads,
          head_k_dim=self.head_k_dim,
          head_v_dim=self.head_v_dim,
          chunk_size=cfg.gdn_chunk_size,
          use_qk_norm_in_gdn=cfg.use_qk_norm_in_gdn,
          compute_dtype=cfg.dtype,
          two_pass_bf16=cfg.gdn_two_pass_bf16,
          segment_ids=packed_segment_ids,
      )
    return checkpoint_name(core_attn_out, "gdn_core_attn_out")

  def _finish_gdn_output(
      self,
      *,
      core_attn_out: Array,
      z: Array,
      batch: int,
      seq_len: int,
      model_mode: str,
      use_fp8_projections: bool,
      head_sharding: jax.sharding.NamedSharding | None,
      flat_sharding: jax.sharding.NamedSharding | None,
      out_sharding: jax.sharding.NamedSharding | None,
      active_cache: Any,
  ) -> tuple[Array, Any | None]:
    """Applies gated RMSNorm and output projection (STEP D)."""
    cfg = self.config
    out_proj_token_minor = model_mode == MODEL_MODE_TRAIN and getattr(
        cfg, "gdn_out_proj_token_minor", False
    )
    gated_norm_layout = (
        getattr(cfg, "gdn_gated_norm_layout", "auto")
        if out_proj_token_minor
        else "auto"
    )
    if gated_norm_layout == "token_minor":
      core_attn_out = _pin_gdn_gated_norm_layout(
          core_attn_out, gated_norm_layout
      )

    # Apply the norm and gate. Output shape: (B, S, H_v, D_v)
    gated_output_reshaped = self.norm(
        core_attn_out, z, out_sharding=head_sharding
    )
    if gated_norm_layout in ("natural", "natural_fwd_bwd"):
      gated_output_reshaped = _pin_gdn_gated_norm_layout(
          gated_output_reshaped, gated_norm_layout
      )

    # Reshape back to a single feature dimension for the final projection.
    # Shape from (B, S, H_v, D_v) -> (B, S, value_dim)
    gated_output = jnp.reshape(
        gated_output_reshaped,
        (batch, seq_len, -1),
        out_sharding=flat_sharding,
    )
    if out_proj_token_minor:
      gated_output = max_utils.forward_layout_constraint(
          gated_output, (0, 2, 1)
      )

    # Final output shape: (B, S, E)
    if use_fp8_projections:
      output = self._fp8_projection(self.out_proj, gated_output, "out_proj")
    else:
      output = self.out_proj(gated_output, out_sharding=out_sharding)
    output = checkpoint_name(output, "out_proj")

    return output, active_cache

  def __call__(
      self,
      hidden_states: Array,
      model_mode: str = MODEL_MODE_TRAIN,
      kv_cache=None,
      decoder_segment_ids: None | Array = None,
      attention_metadata=None,
      out_sharding: jax.sharding.NamedSharding | None = None,
      **kwargs,
  ) -> tuple[Array, Any | None]:
    # hidden_states: (B, S, E)
    cfg = self.config
    batch, seq_len, _ = hidden_states.shape
    (
        flat_sharding,
        head_sharding,
        state_sharding,
    ) = self._explicit_activation_shardings(batch)
    gdn_head_axis = HEAD if cfg.attention in ("vllm_rpa", "vllm_batched_rpa") else KV_HEAD

    active_cache = kv_cache if kv_cache is not None else self.cache

    # When kv_cache is a 2-tuple of paged mamba state arrays from vLLM, use
    # run_jax_gdn_attention from tpu_inference for correct sequential token processing.
    # vLLM addresses the recurrent state one of two ways, and only one of them
    # is present at a time: a resident per-request slot in the mamba state
    # indices (see `resolve_mamba_state_indices`), or -- under mamba prefix
    # caching, where those are None -- a block id looked up in the mamba block
    # table, which needs `gdn_mamba_block_size`.
    mamba_block_size = cfg.gdn_mamba_block_size
    mamba_state_indices = resolve_mamba_state_indices(attention_metadata)
    use_paged_state = (
        kv_cache is not None
        and isinstance(kv_cache, tuple)
        and len(kv_cache) == 2
        and attention_metadata is not None
        and (
            mamba_state_indices is not None
            or (mamba_block_size and getattr(attention_metadata, "block_tables", None) is not None)
        )
        and self.mesh is not None
    )

    # =========================================================================
    # STEP A: Input Projections
    # =========================================================================
    in_proj_kernel_order = (
        getattr(cfg, "gdn_in_proj_kernel_order", False) and model_mode == MODEL_MODE_TRAIN and not use_paged_state
    )
    use_fp8_projections = (
        getattr(cfg, "gdn_fp8_projections", False) and model_mode == MODEL_MODE_TRAIN and not use_paged_state
    )
    # ba: (B, S, 2 * H_v)
    ba = self.in_proj_ba(hidden_states, out_sharding=flat_sharding)

    qkv_kernel_order = None
    if in_proj_kernel_order:
      qkv_kernel_order, z = self._in_proj_qkvz_kernel_order(hidden_states, head_sharding, fp8=use_fp8_projections)
      query = key = value = value_raw = None
    else:
      # qkvz: (B, S, 2 * K_dim + 2 * V_dim)
      if use_fp8_projections:
        qkvz = self._fp8_projection(self.in_proj_qkvz, hidden_states, "in_proj_qkvz")
      else:
        qkvz = self.in_proj_qkvz(hidden_states, out_sharding=flat_sharding)
      if use_paged_state and getattr(cfg, "gdn_pin_in_proj_output_layout", True):
        qkvz = pin_row_major_layout(qkvz)
      qkvz = checkpoint_name(qkvz, "qkv_proj")

      # =========================================================================
      # QKVZ Reshaping and Splitting
      # =========================================================================
      # Per-K_head group dim: 2 * D_k + 2 * D_v * V_per_K
      new_shape_qkvz = (
          batch,
          seq_len,
          self.num_k_heads,  # H_k
          2 * self.head_k_dim + 2 * self.head_v_dim * self.v_heads_per_k_head,
      )
      # mixed_qkvz: (B, S, H_k, 2*D_k + 2*D_v*V_per_K)
      mixed_qkvz = jnp.reshape(qkvz, new_shape_qkvz, out_sharding=head_sharding)
      if self.mesh is not None:
        logical_rules = get_logical_axis_rules()
        # LENGTH, not None. This with_sharding_constraint told XLA to gather the
        # full sequence onto every device for the qkvz projection. With ctx=2 at
        # seq 32,768 that is six live bf16[2, 32768, 16, 512] buffers of 1.07 GB
        # each -- found by diffing XLA buffer assignment between ctx=1 and ctx=2,
        # and the reason the first version of this patch cut GDN memory but still
        # lost overall.
        cp_len = LENGTH if gdn_context_axes(cfg) else None
        qkvz_pspec = logical_to_mesh_axes(
            (KV_BATCH, cp_len, gdn_head_axis, None),
            mesh=self.mesh,
            rules=logical_rules,
        )
        # Training microbatches can be smaller than the physical KV_BATCH mesh partition.
        qkvz_pspec = remove_incompatible_mesh_axes_from_partition_spec(
            qkvz_pspec,
            mixed_qkvz.shape,
            self.mesh,
            dims=(0,),
            allow_remove_axes=True,
        )
        qkvz_sharding = jax.sharding.NamedSharding(self.mesh, qkvz_pspec)
        # Under ShardMode.EXPLICIT `with_sharding_constraint` is an assertion rather than
        # a hint and rejects any layout it has to change, so reshard through the helper.
        mixed_qkvz = maybe_shard_with_name(
            mixed_qkvz,
            qkvz_sharding,
            shard_mode=cfg.shard_mode,
            debug_sharding=cfg.debug_sharding,
        )

      split_indices_qkvz = [
          self.head_k_dim,  # D_k
          2 * self.head_k_dim,  # 2 * D_k
          2 * self.head_k_dim + (self.v_heads_per_k_head * self.head_v_dim),  # 2 * D_k + V_per_K * D_v
      ]
      # query: (B, S, H_k, D_k)
      # key: (B, S, H_k, D_k)
      # value_raw: (B, S, H_k, V_per_K * D_v)
      # z_raw: (B, S, H_k, V_per_K * D_v)
      query, key, value_raw, z_raw = jnp.split(mixed_qkvz, split_indices_qkvz, axis=3)

      # value: (B, S, H_v, D_v)
      value = jnp.reshape(
          value_raw,
          (batch, seq_len, self.num_v_heads, self.head_v_dim),
          out_sharding=head_sharding,
      )
      # z: (B, S, H_v, D_v)
      z = jnp.reshape(
          z_raw,
          (batch, seq_len, self.num_v_heads, self.head_v_dim),
          out_sharding=head_sharding,
      )

    # BA Reshaping and Splitting
    new_shape_ba = (
        batch,
        seq_len,
        self.num_k_heads,  # H_k
        2 * self.v_heads_per_k_head,
    )
    # mixed_ba: (B, S, H_k, 2 * V_per_K)
    mixed_ba = jnp.reshape(ba, new_shape_ba, out_sharding=head_sharding)

    split_indices_ba = [self.v_heads_per_k_head]
    # b_raw: (B, S, H_k, V_per_K)
    # a_raw: (B, S, H_k, V_per_K)
    b_raw, a_raw = jnp.split(mixed_ba, split_indices_ba, axis=3)

    # b: (B, S, H_v)
    b = checkpoint_name(jnp.reshape(b_raw, (batch, seq_len, self.num_v_heads), out_sharding=flat_sharding), "gdn_b")
    # a: (B, S, H_v)
    a = checkpoint_name(jnp.reshape(a_raw, (batch, seq_len, self.num_v_heads), out_sharding=flat_sharding), "gdn_a")

    if use_paged_state:
      # =========================================================================
      # vLLM PAGED STATE PATH: use tpu_inference fused conv + ragged delta-rule.
      # =========================================================================
      try:
        from tpu_inference.layers.common import gdn_attention as tpu_gdn_attention  # pylint: disable=import-outside-toplevel # pytype: disable=import-error
        from tpu_inference.layers.common.sharding import ShardingAxisName  # pylint: disable=import-outside-toplevel # pytype: disable=import-error
        from tpu_inference.layers.common.utils import (  # pylint: disable=import-outside-toplevel # pytype: disable=import-error
            reorder_concatenated_tensor_for_sharding,
            truncate_sharded_tensor,
        )
        from tpu_inference.utils import get_mesh_shape_product  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

        run_jax_gdn_attention = tpu_gdn_attention.run_jax_gdn_attention
      except (ImportError, AttributeError) as e:
        raise ImportError(
            "GDN attention kernel require the vllm-tpu package. Please install it with `pip install vllm-tpu`."
        ) from e
      resolve_gdn_state_slots = getattr(tpu_gdn_attention, "resolve_gdn_state_slots", None)

      attn_data = ShardingAxisName.ATTN_DATA
      # Head axis for the GDN kernel + the producer-side reshapes. Default ATTN_HEAD
      # (model*expert); the experimental MAXTEXT_GDN_REPLICATE_EXPERT path uses 'model' only
      # so GDN replicates over the expert axis (no expert-axis transpose all-to-all).
      attn_head = ShardingAxisName.MODEL if self._gdn_replicate_expert else ShardingAxisName.ATTN_HEAD
      tp_size = get_mesh_shape_product(self.mesh, attn_head)
      num_tokens = batch * seq_len

      # Build mixed_qkv in the kernel's per-shard layout via shard_map concatenation.
      # Each TP shard already holds its local q/k/v head slices → concatenate locally
      # to get [q_local | k_local | v_local] with no cross-device communication.
      q_flat = query.reshape(num_tokens, self.key_dim)  # (T, key_dim) sharded on ATTN_HEAD
      k_flat = key.reshape(num_tokens, self.key_dim)
      v_flat = value_raw.reshape(num_tokens, self.value_dim)  # (T, value_dim) sharded on ATTN_HEAD
      mixed_qkv = jax.shard_map(
          lambda q, k, v: jnp.concatenate([q, k, v], axis=-1),
          mesh=self.mesh,
          in_specs=(P(attn_data, attn_head),) * 3,
          out_specs=P(attn_data, attn_head),
          check_vma=False,
      )(q_flat, k_flat, v_flat)

      b_flat = b.reshape(num_tokens, self.num_v_heads)
      a_flat = a.reshape(num_tokens, self.num_v_heads)

      # Conv weight: transpose from (kernel_size, 1, conv_dim) → (conv_dim, 1, kernel_size),
      # then reorder so each TP shard gets its local [q_local | k_local | v_local] channels.
      conv_weight = jnp.transpose(self.conv1d.kernel.value, (2, 1, 0))
      conv_weight = reorder_concatenated_tensor_for_sharding(
          conv_weight, [self.key_dim, self.key_dim, self.value_dim], tp_size, 0
      )

      conv_state_paged, recurrent_state_paged = kv_cache

      # Compile against the active request bucket rather than the runner's
      # maximum-size metadata buffers.
      dp_size = get_mesh_shape_product(self.mesh, attn_data)
      padded_num_reqs_per_dp = attention_metadata.padded_num_reqs // dp_size  # pyrefly: ignore[missing-attribute]
      query_start_loc = truncate_sharded_tensor(
          attention_metadata.query_start_loc,  # pyrefly: ignore[missing-attribute]
          padded_num_reqs_per_dp + 1,
          dp_size,
      )
      seq_lens = truncate_sharded_tensor(
          attention_metadata.seq_lens,  # pyrefly: ignore[missing-attribute]
          padded_num_reqs_per_dp,
          dp_size,
      )

      num_spec_tokens = cfg.vllm_num_spec_tokens
      local_rows = max(conv_state_paged.shape[0] // dp_size, 1)
      if resolve_gdn_state_slots is not None:
        slots = resolve_gdn_state_slots(
            attention_metadata,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            padded_num_reqs_per_dp=padded_num_reqs_per_dp,
            dp_size=dp_size,
            num_local_rows=local_rows,
            mamba_block_size=mamba_block_size or 0,
            num_spec_tokens=num_spec_tokens,
        )
        state_indices = slots.state_indices
        kernel_kwargs = slots.kernel_kwargs()
      else:
        if num_spec_tokens > 0:
          raise ImportError("GDN speculative decoding requires tpu-inference with `resolve_gdn_state_slots`.")
        slots = None
        if mamba_state_indices is not None:
          state_indices = truncate_sharded_tensor(
              mamba_state_indices.astype(jnp.int32),
              padded_num_reqs_per_dp,
              dp_size,
          )
          read_state_indices = state_indices
        else:
          state_indices, read_state_indices = self._mamba_block_table_slots(
              attention_metadata,
              seq_lens,
              query_start_loc,
              mamba_block_size,
              padded_num_reqs_per_dp,
              dp_size,
              local_rows=local_rows,
          )
        kernel_kwargs = {"read_state_indices": read_state_indices}

      (
          new_conv_state_paged,
          new_recurrent_state_paged,
      ), gdn_output = run_jax_gdn_attention(
          mixed_qkv,
          b_flat,
          a_flat,
          conv_state_paged,
          recurrent_state_paged,
          conv_weight,
          None,  # conv_bias: MaxText conv1d uses use_bias=False.
          jnp.asarray(self.A_log[...], dtype=cfg.dtype),
          jnp.asarray(self.dt_bias[...], dtype=cfg.dtype),
          state_indices,
          query_start_loc,
          attention_metadata.request_distribution,  # pyrefly: ignore[missing-attribute]
          seq_lens,
          self.num_k_heads,
          self.num_v_heads,
          self.head_k_dim,
          self.head_v_dim,
          cfg.gdn_conv_kernel_dim,
          mesh=self.mesh,
          **kernel_kwargs,
      )
      if slots is not None:
        new_conv_state_paged, new_recurrent_state_paged = slots.apply_boundary_copies(
            new_conv_state_paged, new_recurrent_state_paged, self.mesh
        )

      # Reshape GDN output and apply gated norm + out projection.
      gdn_output = gdn_output.reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)
      gated_output = self.norm(gdn_output, z)
      gated_output = gated_output.reshape(batch, seq_len, -1)
      output = self.out_proj(gated_output)

      return output, (new_conv_state_paged, new_recurrent_state_paged)

    # =========================================================================
    # STEP B: 1D Convolution
    # =========================================================================
    if qkv_kernel_order is not None:
      qkv = qkv_kernel_order
    else:
      # Flatten head dimensions for concatenation before conv
      # q: (B, S, K_dim)
      q = jnp.reshape(query, (batch, seq_len, -1), out_sharding=flat_sharding)
      # k: (B, S, K_dim)
      k = jnp.reshape(key, (batch, seq_len, -1), out_sharding=flat_sharding)
      # v: (B, S, V_dim)
      v = jnp.reshape(value, (batch, seq_len, -1), out_sharding=flat_sharding)
      qkv = jnp.concatenate([q, k, v], axis=-1)
    if decoder_segment_ids is not None:
      decoder_segment_ids = jnp.broadcast_to(decoder_segment_ids, (batch, seq_len))
      if cfg.shard_mode == ShardMode.EXPLICIT and flat_sharding is not None:
        seg_spec = jax.sharding.PartitionSpec(flat_sharding.spec[0], flat_sharding.spec[1])
        decoder_segment_ids = jax.sharding.reshard(decoder_segment_ids, seg_spec)
      # Mask pad positions (segment 0) BEFORE the causal 1D convolution.
      # Step C masks key/value/g before the delta-rule recurrence, but without
      # masking here first, conv1d (kernel size 4) smears non-zero pad-token qkv
      # across the left-padding boundary into the first 3 real tokens, corrupting
      # the recurrent state S_t across the sequence.
      qkv = jnp.where((decoder_segment_ids != 0)[..., None], qkv, 0.0)
    qkv = checkpoint_name(qkv, "gdn_qkv")
    batch, seq_len, _ = qkv.shape
    conv_kernel_size = self.config.gdn_conv_kernel_dim
    # With packing=False in training, each row holds a single sequence whose padding
    # positions are already zeroed above, so skip per-tap/per-chunk document resets.
    # Non-train modes keep segment tracking so carried conv/recurrent states end at
    # the last valid token.
    use_packed_segments = decoder_segment_ids is not None and (
        model_mode != MODEL_MODE_TRAIN or getattr(cfg, "packing", True)
    )
    packed_segment_ids = decoder_segment_ids if use_packed_segments else None
    _, cp_axes_active_conv, _, _ = get_gdn_cp_sharding_info(cfg, self.mesh)

    core_attn_out = self._try_fused_tokamax_qkv(
        qkv=qkv,
        a=a,
        b=b,
        packed_segment_ids=packed_segment_ids,
        conv_kernel_size=conv_kernel_size,
        model_mode=model_mode,
        active_cache=active_cache,
        gdn_head_axis=gdn_head_axis,
        head_sharding=head_sharding,
    )
    if core_attn_out is not None:
      return self._finish_gdn_output(
          core_attn_out=core_attn_out,
          z=z,
          batch=batch,
          seq_len=seq_len,
          model_mode=model_mode,
          use_fp8_projections=use_fp8_projections,
          head_sharding=head_sharding,
          flat_sharding=flat_sharding,
          out_sharding=out_sharding,
          active_cache=active_cache,
      )

    conv_state = None
    recurrent_state = None
    next_conv_state = None
    conv_input = None
    if model_mode != MODEL_MODE_TRAIN and active_cache is not None:
      recurrent_state, conv_state = active_cache.get_gdn_states()
      orig_cache_batch = conv_state.shape[0]

      # 1. Safely shrink/expand conv_state to match incoming qkv (e.g. 16 -> 1)
      if conv_state.shape[0] != batch:
        if conv_state.shape[0] == 1:
          conv_state = jnp.broadcast_to(conv_state, (batch,) + conv_state.shape[1:])
        elif conv_state.shape[0] < batch:
          pad_amt = batch - conv_state.shape[0]
          conv_state = jnp.pad(conv_state, ((0, pad_amt), (0, 0), (0, 0)))
        else:
          conv_state = conv_state[:batch]

      # 2. Safely shrink/expand recurrent_state to match incoming qkv
      if recurrent_state.shape[0] != batch:
        if recurrent_state.shape[0] == 1:
          recurrent_state = jnp.broadcast_to(recurrent_state, (batch,) + recurrent_state.shape[1:])
        elif recurrent_state.shape[0] < batch:
          pad_amt = batch - recurrent_state.shape[0]
          recurrent_state = jnp.pad(recurrent_state, ((0, pad_amt), (0, 0), (0, 0), (0, 0)))
        else:
          recurrent_state = recurrent_state[:batch]

      conv_input = jnp.concatenate([conv_state, qkv], axis=1)

      if decoder_segment_ids is not None:
        next_conv_state = gdn_packing.segment_next_conv_state(
            conv_state,
            qkv,
            decoder_segment_ids,
            conv_kernel_size,
            sequence_packing=getattr(cfg, "packing", True),
        ).astype(conv_input.dtype)
      else:
        next_conv_state = conv_input[:, -(conv_kernel_size - 1) :, :]
    elif packed_segment_ids is None and not (
        cp_axes_active_conv and self.mesh is not None and model_mode != MODEL_MODE_AUTOREGRESSIVE
    ):
      conv_input = jnp.pad(qkv, ((0, 0), (conv_kernel_size - 1, 0), (0, 0)))

    # Perform the convolution.
    conv_bias_val = self.conv1d.bias[...] if getattr(self.conv1d, "bias", None) is not None else None
    if packed_segment_ids is not None:
      conv_out = gdn_packing.segmented_causal_depthwise_conv1d(
          qkv=qkv,
          conv_weight=self.conv1d.kernel[...],
          conv_bias=conv_bias_val,
          segment_ids=packed_segment_ids,
          kernel_size=conv_kernel_size,
          conv_state=conv_state,
          dtype=cfg.dtype,
          mesh=self.mesh,
          cp_axes=cp_axes_active_conv,
          shard_mode=cfg.shard_mode,
          gdn_head_axis=gdn_head_axis,
      )
      if flat_sharding is not None:
        conv_out = jax.sharding.reshard(conv_out, flat_sharding)
    elif cp_axes_active_conv and self.mesh is not None and conv_state is None and model_mode != MODEL_MODE_AUTOREGRESSIVE:
      conv_out = gdn_packing.cp_causal_depthwise_conv1d(
          qkv=qkv,
          conv_weight=self.conv1d.kernel[...],
          conv_bias=conv_bias_val,
          kernel_size=conv_kernel_size,
          dtype=cfg.dtype,
          mesh=self.mesh,
          cp_axes=cp_axes_active_conv,
          shard_mode=cfg.shard_mode,
          gdn_head_axis=gdn_head_axis,
      )
      if flat_sharding is not None:
        conv_out = jax.sharding.reshard(conv_out, flat_sharding)
    else:
      conv_out = self.conv1d(conv_input, out_sharding=flat_sharding)
      # Slice the output to match the original input sequence length.
      conv_out = conv_out[:, -seq_len:, :]
    qkv_conv = jax.nn.silu(conv_out.astype(jnp.float32)).astype(cfg.dtype)
    # q_conv shape: (B, S, key_dim), k_conv shape: (B, S, key_dim), v_conv shape: (B, S, value_dim)
    q_conv, k_conv, v_conv = jnp.split(qkv_conv, [self.key_dim, 2 * self.key_dim], axis=-1)

    # Reshape for multi-head processing
    # query shape: (B, S, H_k, D_k)
    query = jnp.reshape(
        q_conv,
        (batch, seq_len, self.num_k_heads, self.head_k_dim),
        out_sharding=head_sharding,
    )
    # key shape: (B, S, H_k, D_k)
    key = jnp.reshape(
        k_conv,
        (batch, seq_len, self.num_k_heads, self.head_k_dim),
        out_sharding=head_sharding,
    )
    # value shape: (B, S, H_v, D_v)
    value = jnp.reshape(
        v_conv,
        (batch, seq_len, self.num_v_heads, self.head_v_dim),
        out_sharding=head_sharding,
    )

    # =========================================================================
    # STEP C: Gated Delta Rule Recurrence
    # =========================================================================
    A_log = jnp.asarray(self.A_log[...], dtype=jnp.float32)
    dt_bias = jnp.asarray(self.dt_bias[...], dtype=jnp.float32)
    # Batch split can trace this layer without an ambient abstract mesh; only then fall back to `self.mesh`.
    bs_needs_concrete_mesh = getattr(cfg, "enable_batch_split", False) and jax.sharding.get_abstract_mesh().empty
    a_sharding = getattr(jax.typeof(a), "sharding", None)
    has_active_mesh = isinstance(a_sharding, jax.sharding.NamedSharding) and (
        not bs_needs_concrete_mesh
        or (self.mesh is not None and not getattr(a_sharding, "mesh", jax.sharding.AbstractMesh((), ())).empty)
    )

    def _reshard_pspec(arr, spec):
      target = jax.sharding.NamedSharding(self.mesh, spec) if bs_needs_concrete_mesh else spec
      return jax.sharding.reshard(arr, target)

    if cfg.shard_mode == ShardMode.EXPLICIT and has_active_mesh:
      # Both are stored replicated but broadcast against (B, S, H_v) activations whose
      # head axis is sharded, and explicit sharding requires broadcast operands to
      # agree -- the same fix `align_scale_with_normalized_axis` applies to the norm
      # scales.
      head_spec = jax.sharding.PartitionSpec(jax.typeof(a).sharding.spec[-1])
      A_log = _reshard_pspec(A_log, head_spec)
      dt_bias = _reshard_pspec(dt_bias, head_spec)
    is_ar_decode = seq_len == 1 and model_mode == MODEL_MODE_AUTOREGRESSIVE
    use_tokamax = False
    if cfg.use_tokamax_gdn and model_mode != MODEL_MODE_AUTOREGRESSIVE:
      if model_mode == MODEL_MODE_TRAIN:
        use_tokamax = True
      else:
        if self.mesh is not None:
          _, prefill_cp_axes, _, _ = get_gdn_cp_sharding_info(cfg, self.mesh)
          prefill_cp_size = math.prod(self.mesh.shape[ax] for ax in prefill_cp_axes) if prefill_cp_axes else 1
          prefill_head_cp, prefill_seq_cp = resolve_gdn_cp_mode(
              cfg, prefill_cp_size, self.num_k_heads, model_mode, prefer_head_cp=True
          )
        else:
          prefill_cp_axes = ()
          prefill_cp_size = 1
          prefill_head_cp = False
          prefill_seq_cp = False
        allowed_prefill_chunks = (
            tokamax_gdn.TOKAMAX_GDN_PACKED_OR_SEQ_CP_CHUNK_SIZES
            if (packed_segment_ids is not None or prefill_seq_cp)
            else tokamax_gdn.TOKAMAX_GDN_UNPACKED_CHUNK_SIZES
        )
        local_prefill_seq_len = seq_len // prefill_cp_size if prefill_seq_cp else seq_len
        use_tokamax = (
            cfg.gdn_chunk_size in allowed_prefill_chunks
            and (not prefill_seq_cp or seq_len % prefill_cp_size == 0)
            and local_prefill_seq_len > 0
            and local_prefill_seq_len % cfg.gdn_chunk_size == 0
            and (
                prefill_cp_size == 1
                or prefill_head_cp
                or (recurrent_state is None and active_cache is None and len(prefill_cp_axes) == 1)
            )
        )
    # gdn_float32_compute (train mode, jax kernel): beta and the chunked delta rule run in float32 to match the
    # rollout's tpu_inference Pallas GDN kernel. Not used for prefill/decode, so the recurrent state keeps `dtype`.
    gdn_float32 = cfg.gdn_float32_compute and model_mode == MODEL_MODE_TRAIN and not use_tokamax
    gdn_compute_dtype = jnp.float32 if gdn_float32 else cfg.dtype
    # beta shape: (B, S, H_v)
    beta = None if use_tokamax else jax.nn.sigmoid(b.astype(jnp.float32) if gdn_float32 else b)
    # g shape: (B, S, H_v), computed in float32 to preserve precision for g_cumsum and A_log/dt_bias gradients
    g = -jnp.exp(A_log) * jax.nn.softplus(a.astype(jnp.float32) + dt_bias)

    if decoder_segment_ids is not None:
      mask = decoder_segment_ids != 0
      # Apply mask by broadcasting to respective shapes
      key = jnp.where(mask[..., None, None], key, 0.0)
      value = jnp.where(mask[..., None, None], value, 0.0)
      g = jnp.where(mask[..., None], g, 0.0)

    # GQA key/query expansion across value-head groups is deferred inside
    # `jax_chunk_gated_delta_rule` and `jax_ar_gated_delta_rule` so L2 norm,
    # query scaling, and intra-chunk K @ K^T / Q @ K^T matmuls run at H_k heads.
    chunk_inverse = getattr(cfg, "gdn_chunk_inverse", "block_doubling")
    if is_ar_decode:
      assert beta is not None
      core_attn_out, next_recurrent_state = jax_ar_gated_delta_rule(
          query,
          key,
          value,
          g,
          beta,
          initial_state=recurrent_state,  # pyrefly: ignore[bad-argument-type]
          use_qk_norm_in_gdn=cfg.use_qk_norm_in_gdn,
          compute_dtype=cfg.dtype,
      )
    elif self.mesh is not None and (cfg.shard_mode != ShardMode.EXPLICIT or has_active_mesh):
      logical_rules, cp_axes_active, cp_axis_for_pspec, cp_len = get_gdn_cp_sharding_info(cfg, self.mesh)
      cp_size = math.prod(self.mesh.shape[ax] for ax in cp_axes_active) if cp_axes_active else 1
      use_head_cp, _ = resolve_gdn_cp_mode(cfg, cp_size, self.num_k_heads, model_mode, prefer_head_cp=use_tokamax)
      if use_head_cp and seq_len % cp_size != 0:
        raise ValueError(
            f"GDN head-sharded CP requires sequence length ({seq_len}) to be divisible by cp_size ({cp_size})."
        )
      has_initial_state = recurrent_state is not None
      if use_tokamax:
        recurrent_state_arg = recurrent_state
      else:
        recurrent_state_arg = (
            recurrent_state
            if recurrent_state is not None
            else jnp.zeros(
                (batch, self.num_v_heads, self.head_k_dim, self.head_v_dim),
                dtype=cfg.dtype,
                out_sharding=state_sharding,
            )
        )
      if use_head_cp:
        base_qkv_pspec = logical_to_mesh_axes((KV_BATCH, None, gdn_head_axis, None), mesh=self.mesh, rules=logical_rules)
        mesh_batch = base_qkv_pspec[0]
        mesh_head = base_qkv_pspec[2]
        head_axes: list[str] = []
        if mesh_head is not None:
          head_axes.extend((mesh_head,) if isinstance(mesh_head, str) else mesh_head)
        for ax in cp_axes_active:
          if ax not in head_axes:
            head_axes.append(ax)
        head_shards = math.prod(self.mesh.shape[ax] for ax in head_axes) if head_axes else 1
        if self.num_k_heads % head_shards != 0:
          raise ValueError(
              f"GDN head-sharded CP requires num_k_heads ({self.num_k_heads}) to be divisible by total head shards "
              f"({head_shards}) across {tuple(head_axes)}."
          )
        head_spec = head_axes[0] if len(head_axes) == 1 else (tuple(head_axes) if head_axes else None)
        qkv_pspec = P(mesh_batch, None, head_spec, None)
        g_beta_pspec = P(mesh_batch, None, head_spec)
        state_pspec = P(mesh_batch, head_spec, None, None)
        out_qkv_pspec = P(mesh_batch, cp_axis_for_pspec, mesh_head, None)
        out_state_pspec = P(mesh_batch, mesh_head, None, None) if has_initial_state else state_pspec
        cp_axes_for_scan = None
      else:
        # LENGTH, not None. The sequence axis was hardcoded to replicated, so
        # ici_context_parallelism could never shard the GDN sequence while still
        # consuming the context axis from the mesh -- which is why raising ctx
        # made memory worse instead of better. The scan handles a sharded
        # sequence via the two-pass affine composition in kernels/attention/gdn_cp.py.
        # Either context axis can carry the sequence. LENGTH maps to both in the
        # logical rules, so this is correct whichever one is configured.
        qkv_pspec = logical_to_mesh_axes(
            (KV_BATCH, cp_len, gdn_head_axis, None),
            mesh=self.mesh,
            rules=logical_rules,
        )
        g_beta_pspec = logical_to_mesh_axes((KV_BATCH, cp_len, gdn_head_axis), mesh=self.mesh, rules=logical_rules)
        state_pspec = logical_to_mesh_axes(
            (KV_BATCH, gdn_head_axis, None, None),
            mesh=self.mesh,
            rules=logical_rules,
        )
        if cp_axes_active:
          if qkv_pspec[1] is None:
            qkv_pspec = P(qkv_pspec[0], cp_axis_for_pspec, *qkv_pspec[2:])
          if g_beta_pspec[1] is None:
            g_beta_pspec = P(g_beta_pspec[0], cp_axis_for_pspec, *g_beta_pspec[2:])
        cp_axes_for_scan = cp_axes_active or None
      # Keep every shard_map input/output batch spec consistent when replication is required.
      qkv_pspec = remove_incompatible_mesh_axes_from_partition_spec(
          qkv_pspec,
          query.shape,
          self.mesh,
          dims=(0,),
          allow_remove_axes=True,
      )
      g_beta_pspec = remove_incompatible_mesh_axes_from_partition_spec(
          g_beta_pspec,
          g.shape,
          self.mesh,
          dims=(0,),
          allow_remove_axes=True,
      )
      if recurrent_state_arg is not None:
        state_pspec = remove_incompatible_mesh_axes_from_partition_spec(
            state_pspec,
            recurrent_state_arg.shape,
            self.mesh,
            dims=(0,),
            allow_remove_axes=True,
        )
      if use_head_cp:
        out_qkv_pspec = remove_incompatible_mesh_axes_from_partition_spec(
            out_qkv_pspec,
            value.shape,
            self.mesh,
            dims=(0,),
            allow_remove_axes=True,
        )
        if recurrent_state_arg is not None:
          out_state_pspec = remove_incompatible_mesh_axes_from_partition_spec(
              out_state_pspec,
              recurrent_state_arg.shape,
              self.mesh,
              dims=(0,),
              allow_remove_axes=True,
          )
      else:
        out_qkv_pspec = qkv_pspec
        out_state_pspec = state_pspec

      if use_tokamax:
        b_sharded = b
        # `g_beta_pspec` already stripped incompatible batch axes for `g.shape[0] == packed_segment_ids.shape[0]`.
        seg_pspec = (
            jax.sharding.PartitionSpec(g_beta_pspec[0], g_beta_pspec[1])
            if packed_segment_ids is not None
            else jax.sharding.PartitionSpec()
        )

        if cfg.shard_mode == ShardMode.EXPLICIT:
          query = _reshard_pspec(query, qkv_pspec)
          key = _reshard_pspec(key, qkv_pspec)
          value = _reshard_pspec(value, qkv_pspec)
          g = _reshard_pspec(g, g_beta_pspec)
          b_sharded = _reshard_pspec(b, g_beta_pspec)
          if recurrent_state_arg is not None:
            recurrent_state_arg = _reshard_pspec(recurrent_state_arg, state_pspec)
          if packed_segment_ids is not None:
            packed_segment_ids = _reshard_pspec(packed_segment_ids, seg_pspec)

        if not has_initial_state:

          @functools.partial(
              jax.shard_map,
              mesh=self.mesh,
              in_specs=(
                  qkv_pspec,  # query
                  qkv_pspec,  # key
                  qkv_pspec,  # value
                  g_beta_pspec,  # g
                  g_beta_pspec,  # b
                  seg_pspec,  # segment_ids
              ),
              out_specs=out_qkv_pspec,
              check_vma=False,
          )
          def shard_mapped_tokamax_delta_rule(q, k, v, g_val, b_val, seg_val):
            out, _ = tokamax_gdn.tokamax_chunk_gated_delta_rule(
                query=q,
                key=k,
                value=v,
                g=g_val,
                b=b_val,
                chunk_size=cfg.gdn_chunk_size,
                initial_state=None,
                output_final_state=False,
                use_qk_norm_in_gdn=cfg.use_qk_norm_in_gdn,
                compute_dtype=cfg.dtype,
                two_pass_bf16=cfg.gdn_two_pass_bf16,
                mesh=self.mesh,
                cp_axis=cp_axes_for_scan,
                segment_ids=seg_val,
            )
            if use_head_cp:
              out = jax.lax.all_to_all(out, axis_name=cp_axis_for_pspec, split_axis=1, concat_axis=2, tiled=True)
            return out

          core_attn_out = shard_mapped_tokamax_delta_rule(query, key, value, g, b_sharded, packed_segment_ids)
          next_recurrent_state = None
        else:
          assert recurrent_state_arg is not None

          @functools.partial(
              jax.shard_map,
              mesh=self.mesh,
              in_specs=(
                  qkv_pspec,  # query
                  qkv_pspec,  # key
                  qkv_pspec,  # value
                  g_beta_pspec,  # g
                  g_beta_pspec,  # b
                  state_pspec,  # initial_state
                  seg_pspec,  # segment_ids
              ),
              out_specs=(
                  out_qkv_pspec,  # core_attn_out
                  out_state_pspec,  # final_state
              ),
              check_vma=False,
          )
          def shard_mapped_tokamax_delta_rule_with_state(q, k, v, g_val, b_val, init_h, seg_val):
            out, next_state = tokamax_gdn.tokamax_chunk_gated_delta_rule(
                query=q,
                key=k,
                value=v,
                g=g_val,
                b=b_val,
                chunk_size=cfg.gdn_chunk_size,
                initial_state=init_h,
                output_final_state=True,
                use_qk_norm_in_gdn=cfg.use_qk_norm_in_gdn,
                compute_dtype=cfg.dtype,
                two_pass_bf16=cfg.gdn_two_pass_bf16,
                mesh=self.mesh,
                cp_axis=cp_axes_for_scan,
                segment_ids=seg_val,
            )
            if use_head_cp:
              out = jax.lax.all_to_all(out, axis_name=cp_axis_for_pspec, split_axis=1, concat_axis=2, tiled=True)
              if next_state is not None:
                next_state = jax.lax.all_gather(next_state, axis_name=cp_axis_for_pspec, axis=1, tiled=True)
            return out, next_state

          core_attn_out, next_recurrent_state = shard_mapped_tokamax_delta_rule_with_state(
              query, key, value, g, b_sharded, recurrent_state_arg, packed_segment_ids
          )
      else:
        assert beta is not None
        assert recurrent_state_arg is not None
        if packed_segment_ids is not None:
          seg_pspec = remove_incompatible_mesh_axes_from_partition_spec(
              jax.sharding.PartitionSpec(qkv_pspec[0], qkv_pspec[1]),
              packed_segment_ids.shape,
              self.mesh,
              dims=(0,),
              allow_remove_axes=True,
          )
        else:
          seg_pspec = jax.sharding.PartitionSpec()

        if cfg.shard_mode == ShardMode.EXPLICIT:
          # shard_map manualises the mesh axes it is given and will not insert a reshard
          # for an operand whose layout differs from `in_specs`, so hand it arrays that
          # already match.
          query = _reshard_pspec(query, qkv_pspec)
          key = _reshard_pspec(key, qkv_pspec)
          value = _reshard_pspec(value, qkv_pspec)
          g = _reshard_pspec(g, g_beta_pspec)
          beta = _reshard_pspec(beta, g_beta_pspec)
          recurrent_state_arg = _reshard_pspec(recurrent_state_arg, state_pspec)
          if packed_segment_ids is not None:
            packed_segment_ids = _reshard_pspec(packed_segment_ids, seg_pspec)

        @functools.partial(
            jax.shard_map,
            mesh=self.mesh,
            in_specs=(
                qkv_pspec,  # query
                qkv_pspec,  # key
                qkv_pspec,  # value
                g_beta_pspec,  # g
                g_beta_pspec,  # beta
                state_pspec,  # initial_state
                seg_pspec,  # segment_ids
            ),
            out_specs=(
                out_qkv_pspec,  # core_attn_out
                out_state_pspec,  # final_state
            ),
            check_vma=False,
        )
        def shard_mapped_delta_rule(q, k, v, g_val, beta_val, init_h, seg_val):
          out, next_state = jax_chunk_gated_delta_rule(
              query=q,
              key=k,
              value=v,
              g=g_val,
              beta=beta_val,
              chunk_size=cfg.gdn_chunk_size,
              initial_state=init_h,
              use_qk_norm_in_gdn=cfg.use_qk_norm_in_gdn,
              compute_dtype=gdn_compute_dtype,
              cp_axis=cp_axes_for_scan,
              segment_ids=seg_val,
              has_initial_state=has_initial_state,
              chunk_inverse=chunk_inverse,
          )
          if use_head_cp:
            out = jax.lax.all_to_all(out, axis_name=cp_axis_for_pspec, split_axis=1, concat_axis=2, tiled=True)
            if has_initial_state and next_state is not None:
              next_state = jax.lax.all_gather(next_state, axis_name=cp_axis_for_pspec, axis=1, tiled=True)
          return out, next_state

        core_attn_out, next_recurrent_state = shard_mapped_delta_rule(
            query, key, value, g, beta, recurrent_state_arg, packed_segment_ids
        )
      if cfg.shard_mode == ShardMode.EXPLICIT and head_sharding is not None:
        core_attn_out = jax.sharding.reshard(core_attn_out, head_sharding)
    elif use_tokamax:
      core_attn_out, next_recurrent_state = tokamax_gdn.tokamax_chunk_gated_delta_rule(
          query,
          key,
          value,
          g,
          b,
          chunk_size=cfg.gdn_chunk_size,
          initial_state=recurrent_state,
          output_final_state=recurrent_state is not None,
          use_qk_norm_in_gdn=cfg.use_qk_norm_in_gdn,
          compute_dtype=cfg.dtype,
          two_pass_bf16=cfg.gdn_two_pass_bf16,
          segment_ids=packed_segment_ids,
      )
    else:
      assert beta is not None
      core_attn_out, next_recurrent_state = jax_chunk_gated_delta_rule(
          query,
          key,
          value,
          g,
          beta,
          chunk_size=cfg.gdn_chunk_size,
          initial_state=recurrent_state,
          use_qk_norm_in_gdn=cfg.use_qk_norm_in_gdn,
          compute_dtype=gdn_compute_dtype,
          segment_ids=packed_segment_ids,
          chunk_inverse=chunk_inverse,
      )

    core_attn_out = checkpoint_name(core_attn_out, "gdn_core_attn_out")

    if model_mode != MODEL_MODE_TRAIN and active_cache is not None:
      assert next_conv_state is not None
      assert next_recurrent_state is not None
      if next_conv_state.shape[0] != orig_cache_batch:  # pyrefly: ignore[unbound-name]
        if next_conv_state.shape[0] == 1:
          next_conv_state = jnp.broadcast_to(next_conv_state, (orig_cache_batch,) + next_conv_state.shape[1:])
          next_recurrent_state = jnp.broadcast_to(
              next_recurrent_state,
              (orig_cache_batch,) + next_recurrent_state.shape[1:],
          )
        elif next_conv_state.shape[0] < orig_cache_batch:
          pad_amt = orig_cache_batch - next_conv_state.shape[0]
          next_conv_state = jnp.pad(next_conv_state, ((0, pad_amt), (0, 0), (0, 0)))
          next_recurrent_state = jnp.pad(next_recurrent_state, ((0, pad_amt), (0, 0), (0, 0), (0, 0)))
        else:
          next_conv_state = next_conv_state[:orig_cache_batch]
          next_recurrent_state = next_recurrent_state[:orig_cache_batch]

    # `jax_chunk_gated_delta_rule` returns `None` for the final state when it is
    # called without an `initial_state` (the unsharded `self.mesh is None` train
    # path), so only cast when a state was actually produced.
    if next_recurrent_state is not None:
      next_recurrent_state = next_recurrent_state.astype(cfg.dtype)
    if model_mode != MODEL_MODE_TRAIN and active_cache is not None:
      active_cache.update_gdn_states(next_recurrent_state, next_conv_state)  # pyrefly: ignore[bad-argument-type]

    # =========================================================================
    # STEP D: Final Output Stage
    # =========================================================================
    return self._finish_gdn_output(
        core_attn_out=core_attn_out,
        z=z,
        batch=batch,
        seq_len=seq_len,
        model_mode=model_mode,
        use_fp8_projections=use_fp8_projections,
        head_sharding=head_sharding,
        flat_sharding=flat_sharding,
        out_sharding=out_sharding,
        active_cache=active_cache,
    )

  def init_kv_caches(self, batch_size: int):
    """Initializes KVCache dynamically using the traced runtime batch size."""
    cfg = self.config
    conv_dim = self.key_dim * 2 + self.value_dim
    conv_kernel_size = cfg.gdn_conv_kernel_dim

    return kvcache.KVCache(
        max_prefill_length=cfg.max_prefill_predict_length,
        max_target_length=cfg.max_target_length,
        batch=batch_size,
        key_seq_len=1,
        value_seq_len=1,
        key_heads=self.num_v_heads,
        value_heads=self.num_v_heads,
        key_head_size=self.head_k_dim,
        value_head_size=self.head_v_dim,
        dtype=self.dtype,  # pyrefly: ignore[missing-attribute]
        is_gdn=True,
        conv_kernel_size=conv_kernel_size,
        conv_dim=conv_dim,
        model_mode=self.model_mode,  # pyrefly: ignore[missing-attribute]
        rngs=self.rngs,  # pyrefly: ignore[missing-attribute]
    )


class Qwen3NextFullAttention(nnx.Module):
  """Qwen3-Next Full Attention Layer.

  This module implements the full self-attention mechanism as used in
  Qwen3-Next models for layers that do not use the Gated Delta Network.
  It wraps the main `attentions.Attention` class, which handles the core attention operation,
  including the query, key, value, and output projections.

  Qwen3 Next Attention differs from standard attention by the following features:
    - Query and Gate splitting from a single q projection.
    - Application of a sigmoid gate to the attention output.
    - Usage of `Qwen3NextRMSNorm` for query and key normalization.
    - Usage of `PartialRotaryEmbedding` for partial rotary position embeddings.
      - Partial ROPE is applied to the first 25% of head dimensions

  Attributes:
    config: MaxText configuration object.
    mesh: The device mesh for sharding.
    model_mode: The operational mode (e.g., 'train', 'prefill').
    layer_idx: The index of the current layer.
    quant: Optional quantization configuration.
    attention: An instance of `attentions.Attention` which contains the
      learnable parameters for query, key, value, and output projections
      (e.g., `attention.query`, `attention.key`, etc.), and performs
      the attention calculation.
  """

  def __init__(
      self, config: Config, mesh: Mesh, model_mode: str, layer_idx: int, quant: None | Quant = None, *, rngs: nnx.Rngs
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.layer_idx = layer_idx
    self.quant = quant
    cfg = self.config

    scaling_factor = self.config.head_dim**-0.5
    batch_size, seq_len = max_utils.get_batch_seq_len_for_mode(config, model_mode)
    dummy_inputs_shape = (batch_size, seq_len, config.emb_dim)

    self.attention = attentions.Attention(
        config=cfg,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        float32_qk_product=cfg.float32_qk_product,
        float32_logits=cfg.float32_logits,
        attention_kernel=cfg.attention,
        inputs_q_shape=dummy_inputs_shape,
        inputs_kv_shape=dummy_inputs_shape,
        out_axis_names=(BATCH, LENGTH, EMBED),
        mesh=self.mesh,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        dropout_rate=cfg.dropout_rate,
        name="self_attention",
        quant=self.quant,
        kv_quant=quantizations.configure_kv_quant(cfg),
        use_qk_norm=cfg.use_qk_norm,
        query_pre_attn_scalar=scaling_factor,
        model_mode=model_mode,
        use_mrope=cfg.use_mrope,
        mrope_section=cfg.mrope_section,
        rngs=rngs,
    )

  def __call__(
      self,
      inputs: jnp.ndarray,
      decoder_segment_ids: None | jnp.ndarray,
      decoder_positions: None | jnp.ndarray,
      deterministic: bool,
      model_mode: str,
      kv_cache: None | jnp.ndarray = None,
      attention_metadata: None | dict[str, Any] = None,
      out_sharding: jax.sharding.NamedSharding | None = None,
  ):
    attention_output, kv_cache = self.attention(
        inputs_q=inputs,
        inputs_kv=inputs,
        inputs_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        deterministic=deterministic,
        model_mode=model_mode,
        kv_cache=kv_cache,
        attention_metadata=attention_metadata,
        out_sharding=out_sharding,
    )
    return attention_output, kv_cache


class Qwen3NextSparseMoeBlock(nnx.Module):
  """
  This module encapsulates the unique MoE structure of Qwen3-Next, which includes:
  1. A set of routed experts, where each token is sent to a subset of experts.
  2. A single shared expert, which all tokens pass through.
  3. A learnable gate that determines the contribution of the shared expert.

  Attributes:
    config: The model configuration object.
    mesh: The device mesh for sharding.
    quant: Optional quantization configuration.
  """

  def __init__(self, config: Config, mesh: Mesh, quant: None | Quant = None, *, rngs: nnx.Rngs):
    self.config = config
    self.mesh = mesh
    self.quant = quant
    cfg = self.config

    # 1. Instantiate and apply the routed experts block.
    self.routed_experts = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=self.mesh,
        kernel_init=max_initializers.nd_dense_init(cfg.dense_init_scale, "fan_in", "truncated_normal"),
        kernel_axes=("embed", None),
        intermediate_dim=cfg.moe_mlp_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        quant=self.quant,
        rngs=rngs,
    )

    # 2. Instantiate and apply the shared expert, if the config asks for one.
    # cfg.shared_experts defaults to 0. Building the expert every time puts an
    # extra full-size MLP in every layer of a dense configuration.
    self.use_shared_expert = cfg.shared_experts > 0
    if self.use_shared_expert:
      self.shared_expert = MlpBlock(
          config=cfg,
          mesh=mesh,
          in_features=cfg.emb_dim,
          intermediate_dim=cfg.moe_mlp_dim,
          activations=cfg.mlp_activations,
          intermediate_dropout_rate=cfg.dropout_rate,
          dtype=cfg.dtype,
          weight_dtype=get_weight_dtype(cfg, "shared_expert"),
          quant=get_quant(cfg, "shared_expert", self.quant),
          model_mode=config.model_call_mode,
          rngs=rngs,
      )

      # 3. Instantiate and apply the gate for the shared expert.
      self.shared_expert_gate = DenseGeneral(
          in_features_shape=cfg.emb_dim,
          out_features_shape=1,
          use_bias=False,  # Qwen3-Next shared_expert_gate does not have a bias
          dtype=jnp.float32 if cfg.float32_gate_logits else cfg.dtype,
          weight_dtype=get_weight_dtype(cfg, "shared_expert_gate"),
          quant=get_quant(cfg, "shared_expert_gate", self.quant),
          kernel_init=max_initializers.nd_dense_init(cfg.dense_init_scale, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          matmul_precision=cfg.matmul_precision,
          shard_mode=cfg.shard_mode,
          rngs=rngs,
      )
    else:
      self.shared_expert = None
      self.shared_expert_gate = None

  def __call__(
      self,
      hidden_states: Array,
      deterministic: bool,
      forced_routed_experts: jnp.ndarray | None = None,
      intermediate_sharding: jax.sharding.NamedSharding | None = None,
      out_sharding: jax.sharding.NamedSharding | None = None,
      token_mask: jnp.ndarray | None = None,
      moe_qwag_weight_amax: tuple[jax.Array, jax.Array, jax.Array] | None = None,
  ) -> tuple[Array, Array | None]:
    """Applies the sparse MoE block to the input hidden states.

    Args:
      hidden_states: The input array from the previous layer. Shape: (batch,
        seq, embed_dim)
      deterministic: If True, disables dropout.
      intermediate_sharding: Optional layout for the shared expert's
        intermediate activation, honoured only under `ShardMode.EXPLICIT`.
      out_sharding: Optional layout for the block output, honoured only under
        `ShardMode.EXPLICIT`.
      token_mask: Optional (batch, seq) bool, True for real tokens; see
        `RoutedMoE.__call__`.
      moe_qwag_weight_amax: Optional precomputed `(wi_0, wi_1, wo)` amax for
        dynamic QWAG weight quantization.

    Returns:
      A tuple containing:
        - The output array of the MoE block.
        - The load balancing loss from the routed experts, if applicable during
        training.
    """
    # 1. Apply the routed experts block.
    routed_output, load_balance_loss, _ = self.routed_experts(
        hidden_states,
        out_sharding=out_sharding,
        forced_routed_experts=forced_routed_experts,
        token_mask=token_mask,
        moe_qwag_weight_amax=moe_qwag_weight_amax,
    )

    if not self.use_shared_expert:
      return routed_output, load_balance_loss

    # 2. Apply the shared expert.
    shared_expert_output = self.shared_expert(
        hidden_states,
        deterministic=deterministic,
        intermediate_sharding=intermediate_sharding,
        out_sharding=out_sharding,
    )

    # 3. Apply the gate for the shared expert. The output is (batch, seq, 1). Under
    # tensor parallelism `hidden_states` carries `embed` on `tensor` while the kernel
    # carries it on `fsdp`/`expert`, and explicit sharding will not pick a layout for a
    # contraction sharded on both sides, so keep the block's batch and length layout
    # and replicate the size-1 feature axis.
    gate_sharding = None
    if out_sharding is not None:
      gate_sharding = jax.sharding.NamedSharding(
          out_sharding.mesh, jax.sharding.PartitionSpec(*out_sharding.spec[:2], None)
      )
    gate_inputs = hidden_states.astype(jnp.float32) if self.config.float32_gate_logits else hidden_states
    shared_gate_output = self.shared_expert_gate(gate_inputs, out_sharding=gate_sharding)

    # 4. Combine the outputs.
    if self.config.float32_gate_logits and self.config.float32_weight_sum:
      final_output = (
          routed_output.astype(jnp.float32)
          + jax.nn.sigmoid(shared_gate_output) * shared_expert_output.astype(jnp.float32)
      ).astype(self.config.dtype)
    else:
      final_output = routed_output + jax.nn.sigmoid(shared_gate_output).astype(routed_output.dtype) * shared_expert_output

    return final_output, load_balance_loss


class Qwen3NextScannableBlock(nnx.Module):
  """A scannable block of Qwen3-Next decoder layers with hierarchical nested scans.

  One block covers a single period of the attention pattern defined by
  `config.inhomogeneous_layer_cycle_interval`: several linear-attention
  (GatedDeltaNet) layers plus one full-attention layer. The linear-attention
  layers are homogeneous, so they are stacked and run through
  `nnx_scan.apply_scanned_layers`; the lone full-attention layer runs inside a
  trip-count-one `jax.lax.scan` that acts as an XLA scheduling barrier.

  Nesting the scans this way lets each sub-layer be rematerialized on its own
  (`apply_internal_remat`) instead of rematerializing the whole block, so only
  one sub-layer's activations are live at a time.

  Attributes:
    config: The model configuration object.
    mesh: The device mesh for sharding.
    model_mode: The operational mode (e.g., 'train', 'prefill').
    quant: Optional quantization configuration.
  """

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      quant: None | Quant = None,
      *,
      num_of_layers: int | None = None,
      layer_idx_offset: int = 0,
      remat_policy_fn: Any | None = None,
      apply_internal_remat: bool = False,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.quant = quant
    self.rngs = rngs
    self.remat_policy_fn = remat_policy_fn
    self.apply_internal_remat = apply_internal_remat
    cfg = self.config
    if num_of_layers is None:
      num_of_layers = cfg.inhomogeneous_layer_cycle_interval
    self.num_of_layers = num_of_layers
    self.layer_idx_offset = layer_idx_offset

    cycle_interval = cfg.inhomogeneous_layer_cycle_interval
    # Qwen3-Next puts the full-attention layer last in every cycle, which is what
    # Qwen3NextDecoderLayer derives from layer_idx when it is not told explicitly.
    full_attention_offset = cycle_interval - 1

    positions = [(layer_idx_offset + i) % cycle_interval for i in range(num_of_layers)]
    self.num_local = sum(1 for p in positions if p != full_attention_offset)
    self.num_global = sum(1 for p in positions if p == full_attention_offset)
    if self.num_global > 1:
      raise ValueError(
          f"A Qwen3-Next scannable block spans {num_of_layers} layers starting at offset {layer_idx_offset}, which "
          f"covers {self.num_global} full-attention layers; the block supports at most one."
      )
    # The local scan runs before the global layer, so the block only reproduces the
    # model's layer order when the full-attention layer is last in the period.
    if self.num_global == 1 and positions[-1] != full_attention_offset:
      raise ValueError(
          f"Qwen3-Next scannable block expects the full-attention layer last in the block, but a block of "
          f"{num_of_layers} layers starting at layer_idx_offset={layer_idx_offset} lands it at block position "
          f"{positions.index(full_attention_offset)}. Blocks must start on a cycle boundary."
      )

    if self.num_local > 0:
      self.local_layers = nnx_scan.create_scanned_layers(
          lambda layer_rngs: self._make_decoder_layer(
              layer_idx=0,
              is_full_attention_layer=False,
              rngs=layer_rngs,
          ),
          length=self.num_local,
          param_scan_axis=self.config.param_scan_axis,
          metadata_axis_name="local_layers",
          rngs=self.rngs,
      )
    else:
      self.local_layers = None

    if self.num_global > 0:
      self.global_layer = self._make_decoder_layer(
          layer_idx=full_attention_offset,
          is_full_attention_layer=True,
          rngs=self.rngs,
      )
    else:
      self.global_layer = None

    self.activation_axis_names = (
        "activation_batch",
        "activation_norm_length",
        "activation_embed",
    )
    # Same convention as Qwen3NextDecoderLayer: pin the carry under ShardMode.EXPLICIT,
    # and leave the AUTO path free of sharding constraints so XLA keeps its fusions.
    if cfg.shard_mode == ShardMode.EXPLICIT:
      self._maybe_shard_with_logical = functools.partial(
          maybe_shard_with_logical,
          mesh=mesh,
          shard_mode=cfg.shard_mode,
          debug_sharding=cfg.debug_sharding,
      )
    else:
      self._maybe_shard_with_logical = lambda inputs, *args, **kwargs: inputs

  def _make_decoder_layer(self, *, layer_idx, is_full_attention_layer, rngs):
    """Builds one sub-layer of the block."""
    return Qwen3NextDecoderLayer(
        config=self.config,
        mesh=self.mesh,
        model_mode=self.model_mode,
        quant=self.quant,
        layer_idx=layer_idx,
        is_full_attention_layer=is_full_attention_layer,
        rngs=rngs,
    )

  def _run_layer(
      self,
      layer,
      y,
      layer_kwargs,
      kv_cache=None,
      forced_routed_experts=None,
      moe_qwag_weight_amax=None,
  ):
    """Invokes one Qwen3NextDecoderLayer, returning (output, updated_kv_cache)."""
    call_kwargs = dict(layer_kwargs)
    if moe_qwag_weight_amax is not None:
      call_kwargs["moe_qwag_weight_amax"] = moe_qwag_weight_amax
    out = layer(y, **call_kwargs, kv_cache=kv_cache, forced_routed_experts=forced_routed_experts)
    return out if isinstance(out, tuple) else (out, None)

  @property
  def _remat_enabled(self):
    """Whether the block rematerializes its own layers."""
    override = getattr(self, "remat_policy_override", None)
    remat_policy = self.config.remat_policy if override is None else override
    return self.apply_internal_remat and bool(remat_policy) and remat_policy != "none"

  def _scan_local_layers(self, y, layer_kwargs, forced_routed_experts=None, moe_qwag_weight_amax=None):
    """Runs the local (linear attention / GatedDeltaNet) layers via a per-layer rematerialized jax.lax.scan."""
    remat = self._remat_enabled
    override = getattr(self, "remat_policy_override", None)
    if override is None:
      local_remat_policy = self.remat_policy_fn
    else:
      local_remat_policy = getattr(self, "remat_policy_fn_override", None)
    if forced_routed_experts is None and moe_qwag_weight_amax is None:
      xs = None

      def apply_fn(layer, carry):
        return self._run_layer(layer, carry, layer_kwargs)[0]

    else:
      xs = (forced_routed_experts, moe_qwag_weight_amax)

      def apply_fn(layer, carry, layer_xs):
        routing, amax = layer_xs
        return self._run_layer(layer, carry, layer_kwargs, forced_routed_experts=routing, moe_qwag_weight_amax=amax)[0]

    return nnx_scan.apply_scanned_layers(
        self.local_layers,
        y,
        length=self.num_local,
        param_scan_axis=self.config.param_scan_axis,
        apply_fn=apply_fn,
        xs=xs,
        remat=remat,
        remat_policy=local_remat_policy if remat else None,
        prevent_cse=maxtext_utils.should_prevent_cse_in_remat(self.config) if remat else True,
    )

  def _scan_global_layer(self, y, layer_kwargs, forced_routed_experts=None, moe_qwag_weight_amax=None):
    """Runs the single global-attention layer inside a length-1 jax.lax.scan."""
    cfg = self.config
    graphdef_g, params_g, intermediate_g, other_g = nnx.split(self.global_layer, nnx.Param, nnx.Intermediate, ...)
    # The params (and optional precomputed amax) ride in as scan xs rather than in the carry: a carried value
    # the body returns unchanged is a loop invariant, so XLA may hoist the layer's FSDP weight all-gathers out of
    # the trip-count-one loop into the enclosing block scan, where they no longer overlap this layer.
    params_xs = jax.tree.map(lambda x: x[None], params_g)
    intermediate_xs = jax.tree.map(lambda x: x[None], intermediate_g)
    amax_xs = None if moe_qwag_weight_amax is None else jax.tree.map(lambda x: x[None], moe_qwag_weight_amax)
    carried_param_paths = {path for path, _ in nnx.to_flat_state(params_g)}

    def run_global_layer(carry, xs):
      hidden_states, other = carry
      params_slice, intermediate_slice, amax_slice = xs
      layer = nnx.merge(graphdef_g, params_slice, intermediate_slice, other)
      new_hidden_states = self._run_layer(
          layer,
          hidden_states,
          layer_kwargs,
          forced_routed_experts=forced_routed_experts,
          moe_qwag_weight_amax=amax_slice,
      )[0]
      _, new_params, new_intermediate, new_other = nnx.split(layer, nnx.Param, nnx.Intermediate, ...)
      # As in `nnx_scan.apply_scanned_layers`: the params fed in come back unchanged and are dropped,
      # but params created while tracing the layer (e.g. Qwix LoRA adapters) must leave the scan.
      created_params = nnx.from_flat_state(
          [(path, value) for path, value in nnx.to_flat_state(new_params) if path not in carried_param_paths]
      )
      return (new_hidden_states, new_other), (new_intermediate, created_params)

    override = getattr(self, "remat_policy_override", None)
    if override is not None:
      global_remat_policy = getattr(self, "scan_safe_remat_policy_fn_override", None)
    else:
      global_remat_policy = self.remat_policy_fn
      offload_names = maxtext_utils.get_save_and_offload_names(cfg)
      if offload_names[0] or offload_names[1]:
        save_names, offload_to_device = offload_names
        global_remat_policy = jax.checkpoint_policies.save_only_these_names(*(save_names + offload_to_device))

    if self._remat_enabled:
      prevent_cse = maxtext_utils.should_prevent_cse_in_remat(self.config)
      run_global_layer = jax.checkpoint(
          run_global_layer,
          policy=global_remat_policy,
          prevent_cse=prevent_cse,
      )

    with xla_metadata.set_xla_metadata(**{"skip-simplify-while-loops_trip-count-one": "true"}):
      (y, final_other), (stacked_intermediate, stacked_created_params) = jax.lax.scan(
          run_global_layer,
          (y, other_g),
          (params_xs, intermediate_xs, amax_xs),
          length=1,
      )

    intermediate_state = jax.tree.map(lambda x: x[0], stacked_intermediate)
    created_params = jax.tree.map(lambda x: x[0], stacked_created_params)
    nnx.update(self.global_layer, final_other, intermediate_state, created_params)
    return y

  def _forward_with_external_kv_cache(self, y, kv_cache, layer_kwargs, sub_layer_attention_metadata=None):
    """Runs the block with externally-supplied per-layer kv caches.

    Inference KV caches are a Python list of per-layer entries, so this path
    unrolls the local layers statically rather than scanning them.

    Args:
      y: The block input.
      kv_cache: Per-sub-layer caches, the local layers first and the
        full-attention layer last.
      layer_kwargs: Keyword arguments for every sub-layer call.
      sub_layer_attention_metadata: Optional per-sub-layer attention metadata,
        ordered like `kv_cache`; entry i replaces `layer_kwargs`'s
        `attention_metadata` for sub-layer i.

    Returns:
      The block output and the tuple of updated per-sub-layer caches.
    """

    def sub_layer_kwargs(position):
      if sub_layer_attention_metadata is None:
        return layer_kwargs
      return {**layer_kwargs, "attention_metadata": sub_layer_attention_metadata[position]}

    updated_kvs = []
    if self.local_layers is not None:
      graphdef, params, state = nnx.split(self.local_layers, nnx.Param, ...)
      scan_axis = self.config.param_scan_axis
      if scan_axis != 0:
        params = jax.tree.map(lambda x: jnp.moveaxis(x, scan_axis, 0), params)
      per_layer_states = []
      for i in range(self.num_local):
        current_params = jax.tree.map(lambda x, i=i: x[i], params)
        current_state = jax.tree.map(lambda x, i=i: x[i], state)
        layer = nnx.merge(graphdef, current_params, current_state)
        current_kv = kv_cache[i] if (kv_cache is not None and i < len(kv_cache)) else None
        y, new_kv = self._run_layer(layer, y, sub_layer_kwargs(i), current_kv)
        updated_kvs.append(new_kv)
        # Collect only non-Param state: parameters are read-only here, so stacking
        # them back would allocate a second copy of every layer weight. Non-Param
        # state is stacked on axis 0, matching nnx_scan.create_scanned_layers.
        _, _, updated_state = nnx.split(layer, nnx.Param, ...)
        per_layer_states.append(updated_state)

      nnx.update(self.local_layers, jax.tree.map(lambda *xs: jnp.stack(xs), *per_layer_states))

    if self.global_layer is not None:
      global_kv = kv_cache[self.num_local] if (kv_cache is not None and self.num_local < len(kv_cache)) else None
      y, new_kv = self._run_layer(self.global_layer, y, sub_layer_kwargs(self.num_local), global_kv)
      updated_kvs.append(new_kv)

    return y, tuple(updated_kvs)

  def __call__(
      self,
      carry: jnp.ndarray,
      decoder_segment_ids: None | jnp.ndarray = None,
      decoder_positions: None | jnp.ndarray = None,
      deterministic: bool = False,
      model_mode: str = "train",
      previous_chunk=None,
      slot: None | int = None,
      kv_cache=None,
      attention_metadata=None,
      forced_routed_experts=None,
      moe_qwag_weight_amax=None,
  ) -> tuple[Array, None]:
    """Applies the block of decoder layers to the input carry.

    Args:
      carry: The input tensor from the previous scan iteration.
      kv_cache: Optional externally-managed (vLLM) caches, one per sub-layer,
        in block order (the local layers first, the full-attention layer last).
      attention_metadata: Optional attention metadata: either one object shared
        by every sub-layer or, together with `kv_cache`, a tuple holding one
        entry per sub-layer in block order. vLLM's per-layer dict (keyed by
        global layer) has to be resolved into that tuple by the caller, as
        NNXDecoder._apply_qwen3_hybrid_scanned_blocks does, because the
        sub-layers of a scanned block do not know their global layer index.
      forced_routed_experts: Optional router replay indices for this block,
        shaped `[num_of_layers, batch, seq, top_k]` -- one slice per sub-layer,
        in block order (the local layers first, the full-attention layer last).
      moe_qwag_weight_amax: Optional `(local_amax, global_amax)` precomputed
        dynamic-QWAG amax tuple for this block, where `local_amax` holds
        `(wi_0, wi_1, wo)` stacked along leading axis `num_local` (or `None`)
        and `global_amax` holds `(wi_0, wi_1, wo)` for the global layer (or
        `None`).
      # ... other arguments are broadcasted to each iteration.

    Returns:
      A tuple containing the output of the block (the new carry) and an empty
      value for the scan's `y` collection.
    """
    cfg = self.config
    inputs = carry
    inputs = self._maybe_shard_with_logical(inputs, self.activation_axis_names)

    layer_kwargs = {
        "decoder_segment_ids": decoder_segment_ids,
        "decoder_positions": decoder_positions,
        "deterministic": deterministic,
        "model_mode": model_mode,
        "slot": slot,
        "previous_chunk": previous_chunk,
        "attention_metadata": attention_metadata,
    }

    if forced_routed_experts is not None and forced_routed_experts.shape[0] != self.num_of_layers:
      raise ValueError(
          f"forced_routed_experts must carry one slice per sub-layer of the block: expected leading axis "
          f"{self.num_of_layers}, got {forced_routed_experts.shape[0]} (shape {forced_routed_experts.shape})."
      )
    if isinstance(attention_metadata, dict):
      # Such metadata is keyed by global layer index, which the sub-layers of a scanned block do not have (every local
      # layer is built with layer_idx=0), so a `layer.{i}` lookup here would read another layer's entry. With external
      # kv caches the decoder resolves it and hands the block a per-sub-layer tuple instead.
      raise NotImplementedError(
          "Per-layer attention_metadata (a dict keyed by layer) cannot be resolved inside a scanned block; pass a "
          "tuple with one entry per sub-layer together with externally-managed kv caches, or use scan_layers=False."
      )
    sub_layer_attention_metadata = None
    if isinstance(attention_metadata, tuple):
      if kv_cache is None:
        raise NotImplementedError(
            "Per-sub-layer attention_metadata is only supported together with externally-managed kv caches."
        )
      if len(attention_metadata) != self.num_of_layers:
        raise ValueError(
            f"attention_metadata must carry one entry per sub-layer of the block: expected {self.num_of_layers}, "
            f"got {len(attention_metadata)}."
        )
      sub_layer_attention_metadata = attention_metadata

    if kv_cache is not None:
      if forced_routed_experts is not None:
        raise NotImplementedError("Forced routing is not supported together with externally-managed kv caches.")
      return self._forward_with_external_kv_cache(inputs, kv_cache, layer_kwargs, sub_layer_attention_metadata)

    local_amax, global_amax = (None, None) if moe_qwag_weight_amax is None else moe_qwag_weight_amax
    y = inputs
    if self.local_layers is not None:
      local_routing = None if forced_routed_experts is None else forced_routed_experts[: self.num_local]
      y = self._scan_local_layers(y, layer_kwargs, local_routing, moe_qwag_weight_amax=local_amax)
    if self.global_layer is not None:
      global_routing = None if forced_routed_experts is None else forced_routed_experts[self.num_local]
      y = self._scan_global_layer(y, layer_kwargs, global_routing, moe_qwag_weight_amax=global_amax)

    if cfg.scan_layers:
      return y, None
    return y


class Qwen3NextDecoderLayer(nnx.Module):
  """
  This layer is a hybrid, capable of functioning as either:
  1. A standard attention + MoE layer.
  2. A linear attention + MoE layer.

  NOTE: This implementation assumes every layer contains a MoE block, which is true for
  models like Qwen3-Next-80B-A3B where `decoder_sparse_step=1`. For models that
  interleave dense and sparse MLP layers, conditional logic would be needed here.

  Attributes:
    config: The model configuration object.
    mesh: The device mesh for sharding.
    model_mode: The operational mode (e.g., 'train', 'prefill').
    layer_idx: The index of the current layer in the transformer stack.
    quant: Optional quantization configuration.
  """

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      layer_idx: int,
      quant: None | Quant = None,
      *,
      is_full_attention_layer: bool | None = None,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.layer_idx = layer_idx
    self.quant = quant
    cfg = self.config
    self.activation_axis_names = ("activation_batch", "activation_norm_length", "activation_embed")
    self.mlp_activation_axis_names = (
        "activation_batch",
        "activation_length",
        "activation_mlp",
    )

    # Physical shardings used to pin sublayer outputs under ShardMode.EXPLICIT. In
    # ShardMode.AUTO the callees ignore these and let GSPMD infer the layout.
    if cfg.shard_mode == ShardMode.EXPLICIT:
      self.out_sharding = create_sharding(mesh, self.activation_axis_names, rules=get_logical_axis_rules())
      self.mlp_intermediate_sharding = create_sharding(
          mesh, self.mlp_activation_axis_names, rules=get_logical_axis_rules()
      )
      self._maybe_shard_with_logical = functools.partial(
          maybe_shard_with_logical,
          mesh=mesh,
          shard_mode=cfg.shard_mode,
          debug_sharding=cfg.debug_sharding,
      )
    else:
      self.out_sharding = None
      self.mlp_intermediate_sharding = None
      self._maybe_shard_with_logical = lambda inputs, *args, **kwargs: inputs

    # First LayerNorm, applied before the attention block.
    self.input_layernorm = Qwen3NextRMSNorm(
        num_features=cfg.emb_dim,
        epsilon=cfg.normalization_layer_epsilon,
        dtype=cfg.dtype,
        weight_dtype=self._norm_weight_dtype(),
        shard_mode=cfg.shard_mode,
        rngs=rngs,
    )

    # Determine the type of attention mechanism for the current layer. A scanned block
    # knows each sub-layer's role up front and passes it explicitly, because inside a
    # scan the layer's position is not recoverable from layer_idx.
    if is_full_attention_layer is None:
      is_full_attention_layer = (self.layer_idx + 1) % cfg.inhomogeneous_layer_cycle_interval == 0
    self.is_full_attention_layer = is_full_attention_layer

    # Conditionally instantiate either the Linear Attention or Full Attention block.
    if is_full_attention_layer:
      self.attention = self._make_full_attention(rngs=rngs)
    else:
      self.attention = self._make_linear_attention(rngs=rngs)

    # Second LayerNorm, applied before the MoE block.
    self.post_attention_layernorm = Qwen3NextRMSNorm(
        num_features=cfg.emb_dim,
        epsilon=cfg.normalization_layer_epsilon,
        dtype=cfg.dtype,
        weight_dtype=self._norm_weight_dtype(),
        shard_mode=cfg.shard_mode,
        rngs=rngs,
    )

    self.mlp = self._make_mlp(rngs=rngs)

  def _norm_weight_dtype(self):
    """Storage dtype of the two RMSNorm scales."""
    return self.config.weight_dtype

  def _make_full_attention(self, *, rngs: nnx.Rngs):
    """Builds the full-attention sub-block used on the last layer of every cycle."""
    return Qwen3NextFullAttention(
        config=self.config,
        mesh=self.mesh,
        quant=self.quant,
        model_mode=self.model_mode,
        layer_idx=self.layer_idx,
        rngs=rngs,
    )

  def _make_linear_attention(self, *, rngs: nnx.Rngs):
    """Builds the linear-attention (GatedDeltaNet) sub-block used on all other layers."""
    cfg = self.config
    batch_size, seq_len = max_utils.get_batch_seq_len_for_mode(cfg, self.model_mode)
    dummy_inputs_shape = (batch_size, seq_len, cfg.emb_dim)
    return Qwen3NextGatedDeltaNet(
        config=cfg,
        inputs_shape=dummy_inputs_shape,
        mesh=self.mesh,
        dtype=cfg.dtype,
        model_mode=self.model_mode,
        quant=self.quant,
        rngs=rngs,
    )

  def _make_mlp(self, *, rngs: nnx.Rngs):
    """Builds the sparse MoE block."""
    return Qwen3NextSparseMoeBlock(config=self.config, mesh=self.mesh, quant=self.quant, rngs=rngs)

  def _apply_mlp(
      self,
      hidden_states,
      deterministic,
      forced_routed_experts,
      token_mask=None,
      moe_qwag_weight_amax=None,
  ):
    """Runs the block built by `_make_mlp`, returning `(output, load_balance_loss)`."""
    return self.mlp(
        hidden_states,
        deterministic=deterministic,
        forced_routed_experts=forced_routed_experts,
        intermediate_sharding=self.mlp_intermediate_sharding,
        out_sharding=self.out_sharding,
        token_mask=token_mask,
        moe_qwag_weight_amax=moe_qwag_weight_amax,
    )

  def __call__(
      self,
      inputs: jnp.ndarray,
      decoder_segment_ids: None | jnp.ndarray,
      decoder_positions: None | jnp.ndarray,
      deterministic: bool,
      model_mode: str,
      previous_chunk=None,
      slot: None | int = None,
      kv_cache: None | dict[str, Array] = None,
      attention_metadata: None | dict[str, Any] = None,
      forced_routed_experts: jnp.ndarray | None = None,
      moe_qwag_weight_amax: tuple[jax.Array, jax.Array, jax.Array] | None = None,
  ):
    # Unpack inputs if it's a tuple (e.g. from a previous layer returning (hidden_states, kv_cache))
    if isinstance(inputs, tuple):
      inputs = inputs[0]
    inputs = self._maybe_shard_with_logical(inputs, self.activation_axis_names)
    inputs = checkpoint_name(inputs, "decoder_layer_input")
    residual = inputs

    if isinstance(attention_metadata, dict):
      attention_metadata = attention_metadata.get(f"layer.{self.layer_idx}", attention_metadata.get(self.layer_idx))

    # First LayerNorm, applied before the attention block.
    hidden_states = self.input_layernorm(inputs, out_sharding=self.out_sharding)
    hidden_states = self._maybe_shard_with_logical(hidden_states, self.activation_axis_names)

    # Conditionally apply either the Linear Attention or Full Attention block.
    if isinstance(self.attention, Qwen3NextFullAttention):
      attention_output, new_kv_cache = cast(Qwen3NextFullAttention, self.attention)(
          hidden_states,
          decoder_segment_ids,
          decoder_positions,
          deterministic,
          model_mode,
          kv_cache=kv_cache,  # pyrefly: ignore[bad-argument-type]
          attention_metadata=attention_metadata,
          out_sharding=self.out_sharding,
      )
    else:
      attention_output, new_kv_cache = cast(Qwen3NextGatedDeltaNet, self.attention)(
          hidden_states,
          model_mode=model_mode,
          kv_cache=kv_cache,
          decoder_segment_ids=decoder_segment_ids,
          attention_metadata=attention_metadata,
          out_sharding=self.out_sharding,
      )

    # First residual connection after attention
    attention_output = self._maybe_shard_with_logical(attention_output, self.activation_axis_names)
    hidden_states = residual + attention_output
    hidden_states = self._maybe_shard_with_logical(hidden_states, self.activation_axis_names)

    # Prepare for the MoE block by capturing the new residual
    residual = hidden_states

    # Second LayerNorm, applied before the MoE block.
    hidden_states = self.post_attention_layernorm(hidden_states, out_sharding=self.out_sharding)
    hidden_states = self._maybe_shard_with_logical(hidden_states, self.activation_axis_names)

    # Instantiate and call our `Qwen3NextSparseMoeBlock`.
    mlp_output, load_balance_loss = self._apply_mlp(
        hidden_states,
        deterministic,
        forced_routed_experts,
        token_mask=moe.routing_token_mask(self.config, decoder_segment_ids, model_mode),
        moe_qwag_weight_amax=moe_qwag_weight_amax,
    )

    # Keep the load balancing loss so it can be collected and added to the total loss during training. It is
    # assigned rather than sown: `sow` appends, so Intermediate would grow per call, which a scan body cannot express.
    if self.config.load_balance_loss_weight > 0.0 and load_balance_loss is not None:
      self.moe_lb_loss = nnx.Intermediate(load_balance_loss)

    # Final residual connection (after the MoE block)
    mlp_output = self._maybe_shard_with_logical(mlp_output, self.activation_axis_names)
    layer_output = residual + mlp_output
    layer_output = self._maybe_shard_with_logical(
        layer_output,
        self.activation_axis_names,
    )
    return layer_output, new_kv_cache


# -----------------------------------------
# The Base Decoder Layer for Qwen3
# -----------------------------------------
class AttentionWithNorm(nnx.Module):
  """Base class with shared common components: self-attention block with normalization."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      quant: None | Quant,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.quant = quant

    batch_size, seq_len = max_utils.get_batch_seq_len_for_mode(config, model_mode)
    dummy_inputs_shape = (batch_size, seq_len, config.emb_dim)
    self.activation_axis_names = ("activation_batch", "activation_norm_length", "activation_embed")
    self.mlp_activation_axis_names = ("activation_batch", "activation_length", "activation_mlp")

    # Physical shardings used to pin sublayer outputs under ShardMode.EXPLICIT. In
    # ShardMode.AUTO the callees ignore these and let GSPMD infer the layout.
    if config.shard_mode == ShardMode.EXPLICIT:
      self.out_sharding = create_sharding(mesh, self.activation_axis_names, rules=get_logical_axis_rules())
      self.mlp_intermediate_sharding = create_sharding(
          mesh, self.mlp_activation_axis_names, rules=get_logical_axis_rules()
      )
      self._maybe_shard_with_logical = functools.partial(
          maybe_shard_with_logical,
          mesh=mesh,
          shard_mode=config.shard_mode,
          debug_sharding=config.debug_sharding,
      )
    else:
      self.out_sharding = None
      self.mlp_intermediate_sharding = None
      self._maybe_shard_with_logical = lambda inputs, *args, **kwargs: inputs

    # Corresponds to Qwen3's `input_layernorm`
    self.pre_self_attention_layer_norm = RMSNorm(
        num_features=config.emb_dim,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        kernel_axes=("norm",),
        epsilon=config.normalization_layer_epsilon,
        mesh=mesh,
        rngs=rngs,
    )

    # Self-attention block
    query_pre_attn_scalar = config.head_dim**-0.5  # Qwen3 specific scaling
    self.self_attention = Attention(
        config=config,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        max_target_length=config.max_target_length,
        max_prefill_predict_length=config.max_prefill_predict_length,
        attention_kernel=config.attention,
        inputs_q_shape=dummy_inputs_shape,
        inputs_kv_shape=dummy_inputs_shape,
        mesh=mesh,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        dropout_rate=config.dropout_rate,
        float32_qk_product=config.float32_qk_product,
        float32_logits=config.float32_logits,
        quant=quant,
        kv_quant=quantizations.configure_kv_quant(config),
        use_ragged_attention=config.use_ragged_attention,
        ragged_block_size=config.ragged_block_size,
        use_qk_norm=config.use_qk_norm,
        query_pre_attn_scalar=query_pre_attn_scalar,
        model_mode=model_mode,
        use_mrope=config.use_mrope,
        mrope_section=config.mrope_section,
        rngs=rngs,
    )

    # Post Attention LayerNorm (corresponds to Qwen3's `post_attention_layernorm`)
    self.post_self_attention_layer_norm = RMSNorm(
        num_features=config.emb_dim,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        kernel_axes=("norm",),
        epsilon=config.normalization_layer_epsilon,
        mesh=mesh,
        rngs=rngs,
    )

  def apply_attention_with_norm(
      self,
      inputs: jnp.ndarray,
      decoder_segment_ids: None | jnp.ndarray,
      decoder_positions: None | jnp.ndarray,
      deterministic: bool,
      model_mode: str,
      kv_cache: None | jnp.ndarray = None,
      attention_metadata: None | dict[str, Any] = None,
  ):
    """Applies self-attention with pre and post-layer normalization."""
    inputs = self._maybe_shard_with_logical(inputs, self.activation_axis_names)
    inputs = checkpoint_name(inputs, "decoder_layer_input")
    if getattr(self.config, "decoder_layer_input_unalias", False) and model_mode == MODEL_MODE_TRAIN:
      inputs = _unalias_decoder_layer_input(inputs)
    # Pre attention norm
    lnx = self.pre_self_attention_layer_norm(inputs, out_sharding=self.out_sharding)
    lnx = self._maybe_shard_with_logical(lnx, self.activation_axis_names)
    # Self attention
    attention_lnx, kv_cache = self.self_attention(
        lnx,
        lnx,
        decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        deterministic=deterministic,
        model_mode=model_mode,
        out_sharding=self.out_sharding,
        kv_cache=kv_cache,
        attention_metadata=attention_metadata,
    )
    attention_lnx = self._maybe_shard_with_logical(attention_lnx, self.activation_axis_names)
    # Residual connection after attention
    intermediate_inputs = inputs + attention_lnx
    # Post attention norm
    hidden_states = self.post_self_attention_layer_norm(intermediate_inputs, out_sharding=self.out_sharding)
    hidden_states = self._maybe_shard_with_logical(hidden_states, self.activation_axis_names)
    return hidden_states, intermediate_inputs, kv_cache


@jax.custom_vjp
def _unalias_decoder_layer_input(x: jnp.ndarray) -> jnp.ndarray:
  """Materializes a distinct HBM buffer after `decoder_layer_input` prefetch."""
  one = jax.lax.optimization_barrier(jnp.ones((), dtype=x.dtype))
  return jax.lax.optimization_barrier(x * one)


def _unalias_decoder_layer_input_fwd(x: jnp.ndarray):
  return _unalias_decoder_layer_input(x), None


def _unalias_decoder_layer_input_bwd(_, g: jnp.ndarray):
  return (g,)


_unalias_decoder_layer_input.defvjp(_unalias_decoder_layer_input_fwd, _unalias_decoder_layer_input_bwd)


# -----------------------------------------
# The Dense Decoder Layer for Qwen3
# -----------------------------------------
class Qwen3DecoderLayer(AttentionWithNorm):
  """Qwen3 Transformer decoder layer (dense)."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      quant: None | Quant,
      rngs: nnx.Rngs,
  ):
    super().__init__(config, mesh, model_mode, quant, rngs)
    self.mlp = MlpBlock(
        in_features=config.emb_dim,
        intermediate_dim=config.mlp_dim,
        activations=config.mlp_activations,
        intermediate_dropout_rate=config.dropout_rate,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        config=config,
        mesh=mesh,
        quant=quant,
        model_mode=model_mode,
        rngs=rngs,
    )

  def __call__(
      self,
      inputs: jnp.ndarray,
      decoder_segment_ids: None | jnp.ndarray,
      decoder_positions: None | jnp.ndarray,
      deterministic: bool,
      model_mode: str,
      previous_chunk=None,
      slot: None | int = None,
      kv_cache: None | jnp.ndarray = None,
      attention_metadata: None | dict[str, Any] = None,
  ):
    # Unpack inputs if it's a tuple (e.g. from a previous layer returning (hidden_states, kv_cache))
    if isinstance(inputs, tuple):
      inputs = inputs[0]
    hidden_states, intermediate_inputs, kv_cache = self.apply_attention_with_norm(
        inputs,
        decoder_segment_ids,
        decoder_positions,
        deterministic,
        model_mode,
        kv_cache=kv_cache,
        attention_metadata=attention_metadata,
    )

    mlp_lnx = self.mlp(
        hidden_states,
        deterministic=deterministic,
        intermediate_sharding=self.mlp_intermediate_sharding,
        out_sharding=self.out_sharding,
    )
    mlp_lnx = self._maybe_shard_with_logical(mlp_lnx, self.activation_axis_names)

    layer_output = intermediate_inputs + mlp_lnx
    layer_output = self._maybe_shard_with_logical(layer_output, self.activation_axis_names)

    return layer_output, kv_cache


# -----------------------------------------
# The MoE Decoder Layer for Qwen3
# -----------------------------------------
class Qwen3MoeDecoderLayer(AttentionWithNorm):
  """Qwen3 Transformer decoder layer (MoE)."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      quant: None | Quant,
      rngs: nnx.Rngs,
  ):
    super().__init__(config, mesh, model_mode, quant, rngs)
    self.moe_block = RoutedMoE(
        config=config,
        num_experts=config.num_experts,
        num_experts_per_tok=config.num_experts_per_tok,
        mesh=mesh,
        kernel_init=max_initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
        kernel_axes=("embed_router", None) if getattr(config, "moe_use_fused_gmm3d", False) else ("embed", None),
        intermediate_dim=config.moe_mlp_dim,  # same as config.mlp_dim
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        quant=quant,
        rngs=rngs,
    )

  def __call__(
      self,
      inputs: jnp.ndarray,
      decoder_segment_ids: None | jnp.ndarray,
      decoder_positions: None | jnp.ndarray,
      deterministic: bool,
      model_mode: str,
      previous_chunk=None,
      slot: None | int = None,
      kv_cache: None | jnp.ndarray = None,
      attention_metadata: None | dict[str, Any] = None,
  ):
    # Unpack inputs if it's a tuple (e.g. from a previous layer returning (hidden_states, kv_cache))
    is_scan_carry = False
    if isinstance(inputs, tuple) and len(inputs) == 3:
      hidden_states, stacked_kv_cache, layer_idx = inputs
      kv_cache = stacked_kv_cache[layer_idx]
      inputs = hidden_states
      is_scan_carry = True
    elif isinstance(inputs, tuple):
      inputs = inputs[0]
    if isinstance(inputs, tuple):
      inputs = inputs[0]
    hidden_states, intermediate_inputs, kv_cache = self.apply_attention_with_norm(
        inputs,
        decoder_segment_ids,
        decoder_positions,
        deterministic,
        model_mode,
        kv_cache=kv_cache,
        attention_metadata=attention_metadata,
    )

    mlp_lnx, load_balance_loss, moe_bias_updates = self.moe_block(
        hidden_states,
        out_sharding=self.out_sharding,
        token_mask=moe.routing_token_mask(self.config, decoder_segment_ids, model_mode),
    )
    mlp_lnx = self._maybe_shard_with_logical(mlp_lnx, self.activation_axis_names)
    if self.config.load_balance_loss_weight > 0.0 and load_balance_loss is not None:
      self.moe_lb_loss = nnx.Intermediate(load_balance_loss)
    if self.config.te_moe_block and moe_bias_updates is not None:
      total_recv_tokens, recv_capacity_per_rank, _ = moe_bias_updates
      self.sow(nnx.Intermediate, "te_moe_total_recv_tokens", total_recv_tokens)
      self.sow(nnx.Intermediate, "te_moe_recv_capacity_per_rank", recv_capacity_per_rank)
      self.sow(
          nnx.Intermediate,
          "te_moe_capacity_overflow",
          jnp.any(total_recv_tokens > recv_capacity_per_rank),
      )

    layer_output = intermediate_inputs + mlp_lnx
    layer_output = self._maybe_shard_with_logical(layer_output, self.activation_axis_names)

    if is_scan_carry:

      def update_cache(cache, val):
        if jnp.size(val) > 0:
          return cache.at[layer_idx].set(val)
        return cache

      stacked_kv_cache = jax.tree_util.tree_map(update_cache, stacked_kv_cache, kv_cache)  # pyrefly: ignore[unbound-name]
      return (layer_output, stacked_kv_cache, layer_idx + 1), None  # pyrefly: ignore[unbound-name]
    else:
      return layer_output, kv_cache


class Qwen3OmniMoeVisionPatchMerger(nnx.Module):
  """Vision patch merger that spatially merges patches using an MLP.

  Attributes:
      config: Config containing model parameters
      hidden_size: Hidden dimension after spatial merging
      use_postshuffle_norm: Whether to apply normalization after spatial shuffle
      dtype: Data type for computation
      weight_dtype: Data type for weights
      kernel_init: Initializer for kernel weights
      rngs: RNG state for initialization
      ln_q: LayerNorm before MLP
      mlp_0: First MLP layer
      mlp_2: Second MLP layer
  """

  def __init__(
      self,
      config: Config,
      use_postshuffle_norm: bool = False,
      dtype: DType = jnp.float32,
      weight_dtype: DType = jnp.float32,
      kernel_init: max_initializers.NdInitializer = max_initializers.nd_dense_init(1.0, "fan_in", "normal"),
      rngs: nnx.Rngs = None,  # pyrefly: ignore[bad-function-definition]
  ):
    """Initializes the Qwen3Omni vision patch merger.

    Args:
        config: Config containing model parameters
        use_postshuffle_norm: Whether to apply normalization after spatial shuffle
        dtype: Data type for computation
        weight_dtype: Data type for weights
        kernel_init: Initializer for kernel weights
        rngs: RNG state for initialization
    """
    self.config = config
    self.use_postshuffle_norm = use_postshuffle_norm
    self.dtype = dtype
    self.weight_dtype = weight_dtype
    self.kernel_init = kernel_init
    self.rngs = rngs

    # Calculate hidden_size after spatial merge
    spatial_merge_size = config.spatial_merge_size_for_vit
    base_hidden_size = config.hidden_size_for_vit
    out_hidden_size = config.out_hidden_size_for_vit

    self.hidden_size = base_hidden_size * (spatial_merge_size**2)

    # LayerNorm before MLP
    ln_features = self.hidden_size if use_postshuffle_norm else base_hidden_size
    self.ln_q = nnx.LayerNorm(
        num_features=ln_features,
        epsilon=config.normalization_layer_epsilon,
        dtype=dtype,
        rngs=rngs,
    )

    # MLP layers: Linear -> GELU -> Linear
    self.mlp_0 = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.hidden_size,
        use_bias=True,
        dtype=dtype,
        weight_dtype=weight_dtype,
        kernel_init=kernel_init,
        matmul_precision=config.matmul_precision,
        rngs=rngs,
    )

    self.mlp_2 = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=out_hidden_size,
        use_bias=True,
        dtype=dtype,
        weight_dtype=weight_dtype,
        kernel_init=kernel_init,
        matmul_precision=config.matmul_precision,
        rngs=rngs,
    )

  def __call__(self, hidden: Array) -> Array:
    """
    Args:
        hidden: Input tensor of shape (batch, seq_len, base_hidden_size) after spatial reordering

    Returns:
        Output tensor of shape (batch, seq_len//merge_size**2, out_hidden_size) - spatially merged
    """
    # Get dimensions
    spatial_merge_size = self.config.spatial_merge_size_for_vit
    base_hidden_size = self.config.hidden_size_for_vit
    tokens_per_block = spatial_merge_size**2

    batch_size = hidden.shape[0]
    seq_len = hidden.shape[1]
    num_blocks = seq_len // tokens_per_block

    hidden = hidden.reshape(batch_size, num_blocks, tokens_per_block * base_hidden_size)

    # Apply layer norm
    if self.use_postshuffle_norm:
      hidden = self.ln_q(hidden)
    else:
      hidden_unmerged = hidden.reshape(batch_size, seq_len, base_hidden_size)
      hidden_unmerged = self.ln_q(hidden_unmerged)
      hidden = hidden_unmerged.reshape(batch_size, num_blocks, tokens_per_block * base_hidden_size)

    # MLP: Linear -> GELU -> Linear
    hidden = self.mlp_0(hidden)
    hidden = jax.nn.gelu(hidden)
    hidden = self.mlp_2(hidden)

    return hidden


class Qwen3OmniMoeVisionMLP(nnx.Module):
  """Vision MLP block with GELU activation.

  Attributes:
      config: Config containing model parameters
      hidden_size: Hidden dimension size
      intermediate_size: Intermediate dimension size
      dtype: Data type for computation
      weight_dtype: Data type for weights
      kernel_init: Initializer for kernel weights
      rngs: RNG state for initialization
      linear_fc1: First linear layer
      linear_fc2: Second linear layer
  """

  def __init__(
      self,
      config: Config,
      dtype: DType = jnp.float32,
      weight_dtype: DType = jnp.float32,
      kernel_init: max_initializers.NdInitializer = max_initializers.nd_dense_init(1.0, "fan_in", "normal"),
      rngs: nnx.Rngs = None,  # pyrefly: ignore[bad-function-definition]
  ):
    """Initializes the Qwen3Omni vision MLP.

    Args:
        config: Config containing model parameters
        dtype: Data type for computation
        weight_dtype: Data type for weights
        kernel_init: Initializer for kernel weights
        rngs: RNG state for initialization
    """
    self.config = config
    self.dtype = dtype
    self.weight_dtype = weight_dtype
    self.kernel_init = kernel_init
    self.rngs = rngs

    self.hidden_size = config.hidden_size_for_vit
    self.intermediate_size = config.intermediate_size_for_vit

    self.linear_fc1 = DenseGeneral(
        in_features_shape=self.hidden_size,
        out_features_shape=self.intermediate_size,
        use_bias=True,
        dtype=dtype,
        weight_dtype=weight_dtype,
        kernel_init=kernel_init,
        matmul_precision=config.matmul_precision,
        rngs=rngs,
    )

    self.linear_fc2 = DenseGeneral(
        in_features_shape=self.intermediate_size,
        out_features_shape=self.hidden_size,
        use_bias=True,
        dtype=dtype,
        weight_dtype=weight_dtype,
        kernel_init=kernel_init,
        matmul_precision=config.matmul_precision,
        rngs=rngs,
    )

  def __call__(self, hidden_state: Array) -> Array:
    """
    Args:
        hidden_state: Input tensor of shape (..., hidden_size) - supports packed sequences

    Returns:
        Output tensor of shape (..., hidden_size)
    """
    hidden_state = self.linear_fc1(hidden_state)
    hidden_state = jax.nn.gelu(hidden_state)
    hidden_state = self.linear_fc2(hidden_state)
    return hidden_state


class Qwen3OmniMoeVisionPatchEmbed(nnx.Module):
  """3D convolution-based patch embedding for vision inputs.

  Attributes:
      config: Config containing model parameters
      patch_size: Spatial patch size
      temporal_patch_size: Temporal patch size
      in_channels: Number of input channels
      embed_dim: Embedding dimension
      dtype: Data type for computation
      weight_dtype: Data type for weights
      rngs: RNG state for initialization
      proj: Convolution projection layer
  """

  def __init__(
      self,
      config: Config,
      # Default to float32 for numerical stability in 3D convolutions on image/video inputs
      dtype: DType = jnp.float32,
      weight_dtype: DType = jnp.float32,
      rngs: nnx.Rngs = None,  # pyrefly: ignore[bad-function-definition]
  ):
    """Initializes the Qwen3Omni vision patch embedding.

    Args:
        config: Config containing model parameters
        dtype: Data type for computation (defaults to float32 for numerical stability)
        weight_dtype: Data type for weights (defaults to float32 for numerical stability)
        rngs: RNG state for initialization
    """
    self.config = config
    self.dtype = dtype
    self.weight_dtype = weight_dtype
    self.rngs = rngs

    self.patch_size = config.patch_size_for_vit
    self.temporal_patch_size = config.temporal_patch_size_for_vit
    self.in_channels = config.num_channels_for_vit
    self.embed_dim = config.hidden_size_for_vit

    kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)

    self.proj = nnx.Conv(
        in_features=self.in_channels,
        out_features=self.embed_dim,
        kernel_size=kernel_size,
        strides=kernel_size,
        use_bias=True,
        dtype=dtype,
        param_dtype=weight_dtype,
        rngs=rngs,
    )

  def __call__(self, hidden_states: Array, video_mask: Array | None = None) -> tuple[Array, Array | None]:
    """
    Args:
        hidden_states: Input tensor of shape (batch, in_channels, temporal*patch_size, height*patch_size, width*patch_size)
        video_mask: Optional pixel-level mask with shape
          (batch, 1, temporal*patch_size, height*patch_size, width*patch_size).
    Returns:
        Tuple of:
        - Output tensor of shape (batch, T*H*W, embed_dim) where T, H, W are the number of patches
        - Attention mask of shape (batch, T*H*W), or None when video_mask is not provided
    """
    hidden_states = jnp.transpose(hidden_states, (0, 2, 3, 4, 1))
    hidden_states = self.proj(hidden_states)
    batch_size = hidden_states.shape[0]
    seq_len = hidden_states.shape[1] * hidden_states.shape[2] * hidden_states.shape[3]
    hidden_states = hidden_states.reshape(batch_size, seq_len, self.embed_dim)

    attention_mask = None
    if video_mask is not None:
      mask_patch_elements = self.temporal_patch_size * self.patch_size * self.patch_size
      attention_mask = video_mask.reshape(video_mask.shape[0], -1, mask_patch_elements).max(axis=-1).astype(jnp.int32)

    return hidden_states, attention_mask


class Qwen3OmniMoeVisionAttention(nnx.Module):
  """Vision attention layer wrapper.

  Attributes:
      config: Config containing model parameters
      attn: Underlying attention module
  """

  def __init__(self, config: Config, *, mesh=None, rngs: nnx.Rngs = None):  # pyrefly: ignore[bad-function-definition]
    """Initializes the Qwen3Omni vision attention layer.

    Args:
        config: Config containing model parameters
        mesh: JAX device mesh for sharding
        rngs: RNG state for initialization
    """
    self.config = config
    head_dim = self.config.hidden_size_for_vit // self.config.num_attention_heads_for_vit
    # Vision uses full SA, no kv cache
    self.attn = Attention(
        config=self.config,
        num_query_heads=self.config.num_attention_heads_for_vit,
        num_kv_heads=self.config.num_attention_heads_for_vit,
        head_dim=head_dim,
        max_target_length=self.config.num_position_embeddings_for_vit,
        attention_kernel=self.config.attention_for_vit,
        inputs_q_shape=(1, 1, self.config.hidden_size_for_vit),
        inputs_kv_shape=(1, 1, self.config.hidden_size_for_vit),
        float32_qk_product=self.config.float32_qk_product,
        float32_logits=self.config.float32_logits,
        dtype=self.config.dtype_mm,
        weight_dtype=self.config.weight_dtype,
        mesh=mesh,  # pyrefly: ignore[bad-argument-type]
        dropout_rate=0.0,
        attention_type=AttentionType.FULL,
        is_nope_layer=False,
        use_bias_in_projections=True,
        is_vision=True,
        use_qk_norm=False,
        query_pre_attn_scalar=head_dim ** (-0.5),
        model_mode="train",
        rngs=rngs,
    )

  def __call__(
      self,
      hidden_states: Array,
      num_frames: int,
      height: int,
      width: int,
      attention_mask: Array | None = None,
      valid_grid: tuple[int, int, int] | None = None,
      deterministic: bool = True,
  ) -> Array:
    """
    Args:
        hidden_states: Input tensor of shape (batch, T*H*W, hidden_size)
        num_frames: Number of temporal frames (static)
        height: Height in patches (static)
        width: Width in patches (static)
        attention_mask: Optional mask identifying valid tokens in the padded sequence.
        valid_grid: Optional unpadded `(frames, height, width)` grid used for vision RoPE.
        deterministic: Whether to use deterministic mode (disable dropout)

    Returns:
        Output tensor of shape (batch, T*H*W, hidden_size)
    """
    # Pass through attention with static dimensions via rope_kwargs
    rope_kwargs = {
        "num_frames": num_frames,
        "height": height,
        "width": width,
        "token_mask": attention_mask,
        "valid_grid": valid_grid,
    }
    output, _ = self.attn(
        inputs_q=hidden_states,
        inputs_kv=hidden_states,
        deterministic=deterministic,
        decoder_segment_ids=attention_mask,
        rope_kwargs=rope_kwargs,
    )

    return output


class Qwen3OmniMoeVisionBlock(nnx.Module):
  """Vision transformer block with attention and MLP.

  Attributes:
      config: Config containing model parameters
      ln1: LayerNorm before attention
      ln2: LayerNorm before MLP
      attn: Attention module
      mlp: First MLP layer
      mlp_out: Second MLP layer
  """

  def __init__(self, config: Config, *, mesh=None, rngs: nnx.Rngs = None):  # pyrefly: ignore[bad-function-definition]
    """Initializes the Qwen3Omni vision transformer block.

    Args:
        config: Config containing model parameters
        mesh: JAX device mesh for sharding
        rngs: RNG state for initialization
    """
    self.config = config
    hs = self.config.hidden_size_for_vit
    self.ln1 = nnx.LayerNorm(num_features=hs, epsilon=config.normalization_layer_epsilon, rngs=rngs)
    self.ln2 = nnx.LayerNorm(num_features=hs, epsilon=config.normalization_layer_epsilon, rngs=rngs)
    self.attn = Qwen3OmniMoeVisionAttention(config=config, mesh=mesh, rngs=rngs)
    self.mlp = DenseGeneral(
        in_features_shape=hs,
        out_features_shape=self.config.intermediate_size_for_vit,
        use_bias=True,
        matmul_precision=config.matmul_precision,
        rngs=rngs,
    )
    self.mlp_out = DenseGeneral(
        in_features_shape=self.config.intermediate_size_for_vit,
        out_features_shape=hs,
        use_bias=True,
        matmul_precision=config.matmul_precision,
        rngs=rngs,
    )

  def __call__(
      self,
      x: Array,
      num_frames: int,
      height: int,
      width: int,
      attention_mask: Array | None = None,
      valid_grid: tuple[int, int, int] | None = None,
  ) -> Array:
    """
    Args:
        x: Input tensor of shape (batch, T*H*W, hidden_size)
        num_frames: Number of temporal frames (static)
        height: Height in patches (static)i
        width: Width in patches (static)

    Returns:
        Output tensor of shape (batch, T*H*W, hidden_size)
    """
    x = x + self.attn(
        self.ln1(x),
        num_frames=num_frames,
        height=height,
        width=width,
        attention_mask=attention_mask,
        valid_grid=valid_grid,
    )
    y = self.ln2(x)
    y = self.mlp(y)
    y = jax.nn.gelu(y)
    y = self.mlp_out(y)
    return x + y


class Qwen3OmniMoeVisionEncoder(nnx.Module):
  """Vision encoder with patch embedding, positional embedding, and transformer blocks.

  Attributes:
      config: Config containing model parameters
      patch_embed: Patch embedding module
      pos_embed_interpolate: Position embedding interpolation module
      blocks: List of transformer blocks
      merger_list: List of patch mergers for deep supervision
      spatial_merge_size: Size of spatial merging
      deep_idx: Indices of layers to extract deep features from
  """

  def __init__(self, config: Config, *, mesh=None, rngs: nnx.Rngs = None):  # pyrefly: ignore[bad-function-definition]
    """Initializes the Qwen3Omni vision encoder.

    Args:
        config: Config containing model parameters
        mesh: JAX device mesh for sharding
        rngs: RNG state for initialization
    """
    self.config = config
    self.patch_embed = Qwen3OmniMoeVisionPatchEmbed(config=config, rngs=rngs)

    num_pos = config.num_position_embeddings_for_vit
    hs = config.hidden_size_for_vit
    self.spatial_merge_size = config.spatial_merge_size_for_vit

    self.pos_embed_interpolate = Qwen3OmniMoeVisionPosEmbedInterpolate(
        num_position_embeddings=num_pos,
        hidden_size=hs,
        spatial_merge_size=self.spatial_merge_size,
        rngs=rngs,
    )

    self.depth = config.num_hidden_layers_for_vit

    # Use setattr with string names instead of nnx.List to avoid Orbax integer key bug
    for i in range(self.depth):
      block_name = f"blocks_{i}"
      block = Qwen3OmniMoeVisionBlock(config=config, mesh=mesh, rngs=rngs)
      setattr(self, block_name, block)

    self.deep_idx = tuple(config.deepstack_visual_indexes_for_vit)
    # Use setattr with string names instead of nnx.List to avoid Orbax integer key bug
    for i, _ in enumerate(self.deep_idx):
      merger_name = f"merger_{i}"
      merger = Qwen3OmniMoeVisionPatchMerger(config=config, use_postshuffle_norm=True, rngs=rngs)
      setattr(self, merger_name, merger)

  def __call__(
      self,
      hidden_states: Array,
      video_mask: Array | None = None,
      video_grid_thw: Array | tuple[int, int, int] | None = None,
      deterministic: bool = True,
  ):
    """
    Args:
        hidden_states: Input visual tokens of shape (batch, in_channels, T*patch_size, H*patch_size, W*patch_size)
        deterministic: Whether to use deterministic mode

    Returns:
        Tuple of:
        - encoder_output: shape (batch, T*H*W, hidden_size_for_vit)
        - deep_features: List of intermediate features, each of shape (batch, T*H*W, out_hidden_size)
    """
    batch_size, _, num_frames, height, width = hidden_states.shape
    num_frames = num_frames // self.config.temporal_patch_size_for_vit
    height = height // self.config.patch_size_for_vit
    width = width // self.config.patch_size_for_vit
    attention_mask = None
    if video_mask is not None:
      mask_patch_elements = (
          self.config.temporal_patch_size_for_vit * self.config.patch_size_for_vit * self.config.patch_size_for_vit
      )
      attention_mask = video_mask.reshape(batch_size, -1, mask_patch_elements).max(axis=-1).astype(jnp.int32)
    hidden_states = hidden_states.reshape(
        -1,
        self.config.num_channels_for_vit,
        self.config.temporal_patch_size_for_vit,
        self.config.patch_size_for_vit,
        self.config.patch_size_for_vit,
    )

    x, _ = self.patch_embed(hidden_states)
    x = x.reshape(batch_size, -1, self.config.hidden_size_for_vit)
    if attention_mask is not None and video_grid_thw is None:
      raise ValueError("video_grid_thw is required when video_mask is provided.")
    pos = self.pos_embed_interpolate(
        num_frames,
        height,
        width,
        video_grid_thw=video_grid_thw,  # pyrefly: ignore[bad-argument-type]
        attention_mask=attention_mask,
    )
    x = x + pos
    valid_grid = video_grid_thw

    h_traj = []
    for i in range(self.depth):
      block_name = f"blocks_{i}"
      blk = getattr(self, block_name)
      x = blk(
          x,
          num_frames=num_frames,
          height=height,
          width=width,
          attention_mask=attention_mask,
          valid_grid=valid_grid,
      )
      h_traj.append(x)

    deep_feats = []
    for i, idx in enumerate(self.deep_idx):
      h = h_traj[idx]
      merger_name = f"merger_{i}"
      merger = getattr(self, merger_name)
      deep_feat = merger(h)
      deep_feats.append(deep_feat)

    return x, deep_feats


class Qwen3OmniMoeVisionProjector(nnx.Module):
  """Projection layer that converts vision encoder output to model embedding space.

  Attributes:
      config: Config containing model parameters
      merger: Patch merger for spatial reduction
  """

  def __init__(self, config: Config, *, rngs: nnx.Rngs = None):  # pyrefly: ignore[bad-function-definition]
    """Initializes the Qwen3Omni vision projector.

    Args:
        config: Config containing model parameters
        rngs: RNG state for initialization
    """
    self.config = config
    self.merger = Qwen3OmniMoeVisionPatchMerger(config=config, use_postshuffle_norm=False, rngs=rngs)

  def __call__(self, hidden_states: Array) -> Array:
    """
    Args:
        hidden_states: Encoder output of shape (batch, T*H*W, hidden_size_for_vit)

    Returns:
        Projected output of shape (batch, T*H*W//merge_size**2, out_hidden_size_for_vit)
    """
    output = self.merger(hidden_states)
    return output


class Qwen3OmniAudioEncoderLayer(nnx.Module):
  """Transformer encoder layer for audio model."""

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs = None):  # pyrefly: ignore[bad-function-definition]
    self.config = config
    self.mesh = mesh
    self.rngs = rngs

    self.hidden_states_shape = (
        self.config.per_device_batch_size,
        self.config.max_source_positions_for_audio,
        self.config.d_model_for_audio,
    )

    self.input_layer_norm = nnx.LayerNorm(
        num_features=self.config.d_model_for_audio,
        epsilon=1e-5,
        dtype=self.config.dtype_mm,
        rngs=self.rngs,
    )

    self.self_attention_audio = Attention(
        config=self.config,
        num_query_heads=self.config.encoder_attention_heads_for_audio,
        num_kv_heads=self.config.encoder_attention_heads_for_audio,
        head_dim=self.config.d_model_for_audio // self.config.encoder_attention_heads_for_audio,
        max_target_length=self.config.max_source_positions_for_audio,
        attention_kernel="dot_product",
        inputs_q_shape=self.hidden_states_shape,
        inputs_kv_shape=self.hidden_states_shape,
        float32_qk_product=self.config.float32_qk_product,
        float32_logits=self.config.float32_logits,
        dtype=self.config.dtype_mm,
        weight_dtype=self.config.weight_dtype,
        mesh=self.mesh,
        dropout_rate=self.config.attention_dropout_for_audio,
        name="self_attention_audio",
        attention_type=AttentionType.FULL,
        is_nope_layer=True,  # No rotary position embeddings for audio
        use_bias_in_projections=True,
        use_qk_norm=False,
        query_pre_attn_scalar=1
        / math.sqrt(self.config.d_model_for_audio // self.config.encoder_attention_heads_for_audio),
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.rngs,
    )

    self.post_attention_layer_norm = nnx.LayerNorm(
        num_features=self.config.d_model_for_audio,
        epsilon=1e-5,
        dtype=self.config.dtype_mm,
        rngs=self.rngs,
    )

    self.AudioMLP = MlpBlock(
        config=self.config,
        mesh=self.mesh,
        in_features=self.config.d_model_for_audio,
        intermediate_dim=self.config.encoder_ffn_dim_for_audio,
        activations=("gelu",),  # Single GELU activation
        kernel_init=max_initializers.nd_dense_init(self.config.dense_init_scale, "fan_in", "truncated_normal"),
        intermediate_dropout_rate=0.0,  # No dropout to match AudioMLP
        dtype=self.config.dtype_mm,
        weight_dtype=self.config.weight_dtype,
        use_bias=True,  # AudioMLP uses bias
        use_pre_norm=False,  # Norm is handled outside
        quant=None,  # No quantization
        model_mode=None,  # Not needed for encoder
        rngs=rngs,
    )

  def __call__(
      self,
      hidden_states: Array,
      deterministic: bool = False,
  ):
    """Apply transformer encoder layer to audio hidden states.

    Args:
        hidden_states: Input tensor of shape (batch, seq_len, d_model_for_audio)
        deterministic: Whether to use deterministic mode (disable dropout)

    Returns:
        Output tensor of shape (batch, seq_len, d_model_for_audio)
    """
    residual = hidden_states
    hidden_states = self.input_layer_norm(hidden_states)
    hidden_states, _ = self.self_attention_audio(
        inputs_q=hidden_states,
        inputs_kv=hidden_states,
        deterministic=deterministic,
    )
    hidden_states = residual + hidden_states
    residual = hidden_states
    hidden_states = self.post_attention_layer_norm(hidden_states)
    hidden_states = self.AudioMLP(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


class Qwen3OmniAudioEncoder(nnx.Module):
  """Full audio encoder with convs, positional embeddings, and transformer layers.

  Attributes:
      config: Config containing model parameters
      mesh: Mesh, JAX device mesh (used for sharding)
  """

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs = None):  # pyrefly: ignore[bad-function-definition]
    self.config = config
    self.mesh = mesh
    self.rngs = rngs

    self.positional_embedding = PositionalEmbedding(
        embedding_dims=self.config.d_model_for_audio,
        max_wavelength=self.config.max_timescale_for_audio,
        cast_as_fprop_dtype=True,
        fprop_dtype=self.config.dtype_mm,
    )

    self.layernorm_post = nnx.LayerNorm(
        num_features=self.config.d_model_for_audio,
        epsilon=1e-5,
        dtype=self.config.dtype_mm,
        rngs=self.rngs,
    )

    # Convolutional downsampling layers
    self.conv2d1 = nnx.Conv(
        in_features=1,
        out_features=self.config.downsample_hidden_size_for_audio,
        kernel_size=(3, 3),
        strides=(2, 2),
        padding=((1, 1), (1, 1)),
        use_bias=True,
        dtype=self.config.dtype_mm,
        param_dtype=self.config.weight_dtype,
        precision=self.config.matmul_precision,
        rngs=self.rngs,
    )

    self.conv2d2 = nnx.Conv(
        in_features=self.config.downsample_hidden_size_for_audio,
        out_features=self.config.downsample_hidden_size_for_audio,
        kernel_size=(3, 3),
        strides=(2, 2),
        padding=((1, 1), (1, 1)),
        use_bias=True,
        dtype=self.config.dtype_mm,
        param_dtype=self.config.weight_dtype,
        precision=self.config.matmul_precision,
        rngs=self.rngs,
    )

    self.conv2d3 = nnx.Conv(
        in_features=self.config.downsample_hidden_size_for_audio,
        out_features=self.config.downsample_hidden_size_for_audio,
        kernel_size=(3, 3),
        strides=(2, 2),
        padding=((1, 1), (1, 1)),
        use_bias=True,
        dtype=self.config.dtype_mm,
        param_dtype=self.config.weight_dtype,
        precision=self.config.matmul_precision,
        rngs=self.rngs,
    )

    conv_out_dim = self.config.downsample_hidden_size_for_audio * (
        (((self.config.num_mel_bins_for_audio + 1) // 2 + 1) // 2 + 1) // 2
    )
    self.conv_out = DenseGeneral(
        in_features_shape=conv_out_dim,
        out_features_shape=self.config.d_model_for_audio,
        use_bias=False,
        dtype=self.config.dtype_mm,
        weight_dtype=self.config.weight_dtype,
        kernel_init=nd_dense_init(self.config.dense_init_scale, "fan_in", "normal"),
        matmul_precision=self.config.matmul_precision,
        rngs=self.rngs,
    )

    # Transformer encoder layers
    for lyr in range(self.config.encoder_layers_for_audio):
      layer_name = f"layers_{lyr}"
      layer = Qwen3OmniAudioEncoderLayer(
          config=self.config,
          mesh=self.mesh,
          rngs=self.rngs,
      )
      setattr(self, layer_name, layer)

  def __call__(
      self,
      audio_features: Array,
      deterministic: bool = False,
  ):
    """Process audio features through convs + transformer encoder.

    Args:
        audio_features: Input of shape (batch, num_mel_bins, audio_length)
        deterministic: Whether to use deterministic mode

    Returns:
        Encoded features of shape (batch, seq_len, d_model_for_audio)
    """
    batch_size, num_mel_bins, audio_length = audio_features.shape
    chunk_size = self.config.n_window_for_audio * 2

    # Reshape to chunks
    num_chunks = audio_length // chunk_size
    audio_chunks = audio_features.reshape(batch_size, num_mel_bins, num_chunks, chunk_size)
    audio_chunks = audio_chunks.transpose(0, 2, 1, 3)
    audio_chunks = audio_chunks.reshape(batch_size * num_chunks, num_mel_bins, chunk_size)

    # Add channel dimension
    hidden_states = audio_chunks[:, :, :, jnp.newaxis]

    # Apply convolutional layers
    hidden_states = self.conv2d1(hidden_states)
    hidden_states = jax.nn.gelu(hidden_states)
    hidden_states = self.conv2d2(hidden_states)
    hidden_states = jax.nn.gelu(hidden_states)
    hidden_states = self.conv2d3(hidden_states)
    hidden_states = jax.nn.gelu(hidden_states)

    # Reshape conv output
    bc, f, t, c = hidden_states.shape
    hidden_states = hidden_states.transpose(0, 2, 3, 1)
    hidden_states = hidden_states.reshape(bc, t, c * f)
    hidden_states = self.conv_out(hidden_states)

    # Add positional embeddings
    seq_len_per_chunk = hidden_states.shape[1]
    pos_emb = self.positional_embedding(seq_len_per_chunk)
    pos_emb = jnp.broadcast_to(
        pos_emb[None, :, :], (batch_size * num_chunks, seq_len_per_chunk, self.config.d_model_for_audio)
    )
    hidden_states = hidden_states + pos_emb

    # Apply transformer encoder layers
    for lyr in range(self.config.encoder_layers_for_audio):
      layer_name = f"layers_{lyr}"
      layer = getattr(self, layer_name)
      hidden_states = layer(
          hidden_states,
          deterministic=deterministic,
      )

    hidden_states = self.layernorm_post(hidden_states)

    # Reshape back: (batch*chunks, seq_len_per_chunk, d_model) -> (batch, chunks*seq_len_per_chunk, d_model)
    hidden_states = hidden_states.reshape(batch_size, num_chunks * seq_len_per_chunk, self.config.d_model_for_audio)

    return hidden_states


class Qwen3OmniAudioProjector(nnx.Module):
  """Projection layer that converts audio encoder output to model embedding space."""

  def __init__(self, config: Config, *, rngs: nnx.Rngs = None):  # pyrefly: ignore[bad-function-definition]
    self.config = config
    self.proj1 = DenseGeneral(
        in_features_shape=config.d_model_for_audio,
        out_features_shape=config.d_model_for_audio,
        use_bias=True,
        dtype=config.dtype_mm,
        weight_dtype=config.weight_dtype,
        kernel_init=nd_dense_init(config.dense_init_scale, "fan_in", "normal"),
        matmul_precision=config.matmul_precision,
        rngs=rngs,
    )

    self.proj2 = DenseGeneral(
        in_features_shape=config.d_model_for_audio,
        out_features_shape=config.output_dim_for_audio,
        use_bias=True,
        dtype=config.dtype_mm,
        weight_dtype=config.weight_dtype,
        kernel_init=nd_dense_init(config.dense_init_scale, "fan_in", "normal"),
        matmul_precision=config.matmul_precision,
        rngs=rngs,
    )

  def __call__(self, hidden_states: Array) -> Array:
    """
    Args:
        hidden_states: Encoder output of shape (num_chunks, seq_len, d_model_for_audio)

    Returns:
        Projected output of shape (num_chunks, seq_len, output_dim_for_audio)
    """
    hidden_states = self.proj1(hidden_states)
    hidden_states = jax.nn.gelu(hidden_states)
    hidden_states = self.proj2(hidden_states)
    return hidden_states
