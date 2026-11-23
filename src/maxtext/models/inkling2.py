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

"""Inkling 2 (looped MoE + Block AttnRes) decoder layers and execution helpers."""

# pylint: disable=arguments-differ,too-many-positional-arguments

from __future__ import annotations

import functools
import math
from typing import Any, Callable, NamedTuple

from flax import nnx
import jax
from jax import lax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.common.common_types import (
    Array,
    BATCH,
    BATCH_ATTN,
    Config,
    EMBED,
    HEAD,
    KV_HEAD,
    LENGTH,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_TRAIN,
    ShardMode,
)
from maxtext.layers import initializers
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers.normalizations import RMSNorm
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils.sharding import create_sharding


def total_logical_layers(config: Config) -> int:
  """Returns total logical layer visits (48 for Inkling 2 Mini)."""
  num_core = config.inkling2_core_end - config.inkling2_core_start
  return config.num_decoder_layers + (config.inkling2_num_passes - 1) * num_core


def _unweighted_rms_norm(x: Array, eps: float = 1e-6) -> Array:
  """Unweighted RMSNorm computed in float32, returning float32."""
  x32 = x.astype(jnp.float32)
  return x32 * lax.rsqrt(jnp.mean(lax.square(x32), axis=-1, keepdims=True) + eps)


def _l2_clip(x: Array, threshold: float, eps: float = 1e-6) -> Array:
  """Clips per-vector L2 norm to `threshold` in float32, returning input dtype."""
  x32 = x.astype(jnp.float32)
  norm = jnp.sqrt(jnp.sum(lax.square(x32), axis=-1, keepdims=True))
  return (x32 * jnp.minimum(1.0, threshold / (norm + eps))).astype(x.dtype)


def _log_scale(x: Array, positions: Array, n_floor: float, alpha: float) -> Array:
  """Full-attention position scaling `tau(p) = 1 + alpha * log(max((p + 1) / n_floor, 1.0))`."""
  pos_f32 = (positions.astype(jnp.float32) + 1.0) / n_floor
  tau = 1.0 + alpha * jnp.log(jnp.maximum(pos_f32, 1.0))
  return (x.astype(jnp.float32) * tau[..., None, None]).astype(x.dtype)


def _explicit_reshard(
    x: Array,
    logical_axes: tuple[str | None, ...],
    mesh: Mesh | None,
    shard_mode: ShardMode,
    debug_sharding: bool = False,
) -> Array:
  """Applies `maybe_shard_with_logical` when `mesh` is present."""
  if mesh is None:
    return x
  return sharding.maybe_shard_with_logical(x, logical_axes, mesh, shard_mode, debug_sharding=debug_sharding)


def _dot_general_out_sharding(mesh: Mesh | None, shard_mode: ShardMode, logical_axes: tuple[str | None, ...]):
  """Returns `NamedSharding` for `lax.dot_general` in explicit mode, else `None`."""
  if mesh is None or shard_mode != ShardMode.EXPLICIT:
    return None
  return create_sharding(mesh, logical_axes)


def _causal_shift_right(x: Array, lag: int, axis: int = 1) -> Array:
  """Shifts `x` right by `lag` steps along `axis`, zero-padding on the left."""
  if lag == 0:
    return x
  pad_width = [(0, 0)] * x.ndim
  pad_width[axis] = (lag, 0)
  return lax.slice_in_dim(jnp.pad(x, pad_width), 0, x.shape[axis], axis=axis)


def _masked_causal_lag(x_masked: Array, lag: int, decoder_segment_ids: Array | None) -> Array:
  """Returns the `lag`-step causal shift of `x_masked`, zeroed across packed segment boundaries."""
  x_lag = _causal_shift_right(x_masked, lag, axis=1)
  if decoder_segment_ids is None:
    return x_lag
  seg_lag = _causal_shift_right(decoder_segment_ids, lag, axis=1)
  tap_valid = (decoder_segment_ids != 0) & (seg_lag == decoder_segment_ids)
  extra_dims = (1,) * (x_masked.ndim - tap_valid.ndim)
  return jnp.where(tap_valid.reshape(tap_valid.shape + extra_dims), x_lag, 0.0)


def _nd_zeros_init(key, shape, dtype, in_axis, out_axis):
  """Zero `NdInitializer` compatible with `linears.DenseGeneral`."""
  del key, in_axis, out_axis
  return jnp.zeros(shape, dtype=dtype)


# =============================================================================
# Block Attention Residuals & Cross-Pass Message Controllers
# =============================================================================


class Inkling2AttnResBuffer(NamedTuple):
  """Fixed-shape AttnRes block buffer (`[B, T, max_blocks, H]`, valid `count`) for `jax.lax.scan`."""

  blocks: Array
  count: Array


def init_inkling2_attn_res_buffer(
    hidden_states: Array,
    max_blocks: int,
    mesh: Mesh | None = None,
    shard_mode: ShardMode = ShardMode.AUTO,
    debug_sharding: bool = False,
) -> Inkling2AttnResBuffer:
  """Allocates an empty fixed-shape `Inkling2AttnResBuffer`."""
  b, t, h = hidden_states.shape
  blocks = _explicit_reshard(
      jnp.zeros((b, t, max_blocks, h), dtype=hidden_states.dtype),
      (BATCH, "activation_norm_length", None, EMBED),
      mesh,
      shard_mode,
      debug_sharding=debug_sharding,
  )
  return Inkling2AttnResBuffer(blocks=blocks, count=jnp.asarray(0, dtype=jnp.int32))


def commit_block_state(
    block_states: Array | Inkling2AttnResBuffer,
    block_residual: Array,
) -> Array | Inkling2AttnResBuffer:
  """Commits `block_residual` (`[B, T, H]`) into dynamic or fixed `block_states`."""
  if isinstance(block_states, Inkling2AttnResBuffer):
    new_blocks = lax.dynamic_update_slice_in_dim(
        block_states.blocks,
        block_residual[:, :, None, :].astype(block_states.blocks.dtype),
        block_states.count,
        axis=2,
    )
    return Inkling2AttnResBuffer(blocks=new_blocks, count=block_states.count + jnp.asarray(1, dtype=jnp.int32))
  return jnp.concatenate([block_states, block_residual[:, :, None, :].astype(block_states.dtype)], axis=2)


def _pool_attn_res(
    query_2d: Array,
    blocks: Array,
    partial_state: Array,
    *,
    eps: float,
    valid_count: Array | None = None,
    mesh: Mesh | None = None,
    shard_mode: ShardMode = ShardMode.AUTO,
) -> Array:
  """Pools `[blocks, partial_state]` against `query_2d` (`[Q, H]`) in FP32, returning `[B, T, Q, H]`."""
  stacked = jnp.concatenate(
      [blocks.astype(jnp.float32), partial_state[:, :, None, :].astype(jnp.float32)],
      axis=2,
  )
  stacked_norm = _unweighted_rms_norm(stacked, eps=eps)
  emb_dim = query_2d.shape[-1]

  logits = lax.dot_general(
      query_2d,
      stacked_norm,
      dimension_numbers=(((1,), (3,)), ((), ())),
      precision=lax.Precision.HIGHEST,
      out_sharding=_dot_general_out_sharding(mesh, shard_mode, (None, BATCH, "activation_norm_length", None)),
  )  # [Q, B, T, S]
  logits = jnp.transpose(logits, (1, 2, 0, 3)) * (emb_dim**-0.5)  # [B, T, Q, S]

  if valid_count is not None:
    max_blocks = blocks.shape[2]
    slot_idx = jnp.arange(max_blocks + 1, dtype=jnp.int32)
    valid_slots = (slot_idx < valid_count) | (slot_idx == max_blocks)
    logits = jnp.where(valid_slots[None, None, None, :], logits, -jnp.inf)

  probs = jax.nn.softmax(logits, axis=-1)
  return lax.dot_general(
      probs,
      stacked_norm,
      dimension_numbers=(((3,), (2,)), ((0, 1), (0, 1))),
      precision=lax.Precision.HIGHEST,
      out_sharding=_dot_general_out_sharding(mesh, shard_mode, (BATCH, "activation_norm_length", None, EMBED)),
  )


class Inkling2BlockAttnRes(nnx.Module):
  """Block Attention Residual pooling (normalizes both K and V, `1/sqrt(H)` scaling, FP32)."""

  def __init__(
      self,
      emb_dim: int,
      num_queries: int = 1,
      eps: float = 1e-6,
      mesh: Mesh | None = None,
      shard_mode: ShardMode = ShardMode.AUTO,
      debug_sharding: bool = False,
  ):
    del debug_sharding
    self.emb_dim = emb_dim
    self.num_queries = num_queries
    self.eps = eps
    self.mesh = mesh
    self.shard_mode = shard_mode

    shape = (emb_dim,) if num_queries == 1 else (num_queries, emb_dim)
    axes = ("norm",) if num_queries == 1 else (None, "norm")
    self.query = nnx.Param(jnp.zeros(shape, dtype=jnp.float32), out_sharding=axes)

  def __call__(
      self,
      block_states: Array | Inkling2AttnResBuffer,
      partial_block_states: Array,
  ) -> Array | tuple[Array, ...]:
    """Pools `[block_states, partial_block_states]` into `[B, T, H]` (or `num_queries` tuple) in FP32."""
    if isinstance(block_states, Inkling2AttnResBuffer):
      blocks, valid_count = block_states.blocks, block_states.count
    else:
      blocks, valid_count = block_states, None
    q = self.query[...].astype(jnp.float32)
    if self.num_queries == 1:
      q = q[None, :]
    out = _pool_attn_res(
        q, blocks, partial_block_states, eps=self.eps, valid_count=valid_count, mesh=self.mesh, shard_mode=self.shard_mode
    )
    if self.num_queries == 1:
      return out[:, :, 0, :]
    return tuple(out[:, :, i, :] for i in range(self.num_queries))


class Inkling2MessageAttnRes(nnx.Module):
  """Cross-pass Message Attention Residual pooling over the previous pass's core blocks."""

  def __init__(
      self,
      num_core_layers: int,
      emb_dim: int,
      eps: float = 1e-6,
      mesh: Mesh | None = None,
      shard_mode: ShardMode = ShardMode.AUTO,
      debug_sharding: bool = False,
  ):
    del debug_sharding
    self.num_core_layers = num_core_layers
    self.emb_dim = emb_dim
    self.eps = eps
    self.mesh = mesh
    self.shard_mode = shard_mode
    self.query = nnx.Param(jnp.zeros((num_core_layers, 4, emb_dim), dtype=jnp.float32), out_sharding=(None, None, "norm"))

  def __call__(self, previous_block_states: Array, previous_hidden_states: Array) -> Array:
    """Computes `[B, T, num_core_layers, 4, H]` FP32 messages for all core layers at once."""
    q_flat = self.query[...].astype(jnp.float32).reshape(self.num_core_layers * 4, self.emb_dim)
    out = _pool_attn_res(
        q_flat, previous_block_states, previous_hidden_states, eps=self.eps, mesh=self.mesh, shard_mode=self.shard_mode
    )
    return out.reshape(out.shape[0], out.shape[1], self.num_core_layers, 4, out.shape[3])


class Inkling2MessageGate(nnx.Module):
  """Cross-pass low-rank message controller: `(1 - f) * dest + g * message` in FP32."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      rngs: nnx.Rngs,
      quant: Quant | None = None,
  ):
    self.config = config
    self.mesh = mesh
    self.eps = config.normalization_layer_epsilon
    h = config.emb_dim
    rank = config.inkling2_message_gate_rank
    kernel_init = initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal")

    self.down_proj = linears.DenseGeneral(
        in_features_shape=2 * h,
        out_features_shape=rank,
        use_bias=False,
        kernel_init=kernel_init,
        kernel_axes=(None, None),
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        matmul_precision=config.matmul_precision,
        shard_mode=config.shard_mode,
        quant=quant,
        rngs=rngs,
    )
    # Strict FP32 output gates (matching HF `_keep_in_fp32_modules_strict`), zero-initialized so
    # multi-pass training (and 1-pass -> multi-pass Orbax warm-start) starts at 1-pass identity.
    gate_proj = functools.partial(
        linears.DenseGeneral,
        in_features_shape=rank,
        out_features_shape=h,
        use_bias=False,
        kernel_init=_nd_zeros_init,
        kernel_axes=(None, "norm"),
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        matmul_precision=config.matmul_precision,
        shard_mode=config.shard_mode,
        quant=None,
        rngs=rngs,
    )
    self.forget_gate_proj = gate_proj()
    self.message_gate_proj = gate_proj()

  def __call__(self, hidden_states: Array, message: Array) -> Array:
    """Mixes `hidden_states` and `message` in FP32."""
    cfg = self.config
    dest32 = hidden_states.astype(jnp.float32)
    msg32 = message.astype(jnp.float32)

    norm_dest = _unweighted_rms_norm(dest32, eps=self.eps).astype(cfg.dtype)
    norm_msg = _unweighted_rms_norm(msg32, eps=self.eps).astype(cfg.dtype)
    if cfg.shard_mode == ShardMode.EXPLICIT:
      # Unshard embed dim before concatenating along axis=-1 so explicit sharding stays valid under TP > 1.
      norm_dest = _explicit_reshard(
          norm_dest, (BATCH, "activation_norm_length", None), self.mesh, cfg.shard_mode, cfg.debug_sharding
      )
      norm_msg = _explicit_reshard(
          norm_msg, (BATCH, "activation_norm_length", None), self.mesh, cfg.shard_mode, cfg.debug_sharding
      )
    u = jnp.concatenate([norm_dest, norm_msg], axis=-1)

    down_out_sharding = _dot_general_out_sharding(self.mesh, cfg.shard_mode, (BATCH, "activation_norm_length", None))
    gate_out_sharding = _dot_general_out_sharding(self.mesh, cfg.shard_mode, (BATCH, "activation_norm_length", EMBED))
    z = self.down_proj(u, out_sharding=down_out_sharding).astype(jnp.float32)
    forget_gate = jnp.tanh(self.forget_gate_proj(z, out_sharding=gate_out_sharding))
    message_gate = jnp.tanh(self.message_gate_proj(z, out_sharding=gate_out_sharding))
    return (1.0 - forget_gate) * dest32 + message_gate * msg32


# =============================================================================
# Short Causal Convolutions (Static & Dynamic, Packed-Segment Exact)
# =============================================================================


class Inkling2ShortConvolution(nnx.Module):
  """Static depthwise causal short convolution with FP32 residual and `1/sqrt(K + 1)` scale.

  Kernel layout `(K, *feature_shape)` (FP32) matches PyTorch `Conv1d`: `kernel[K - 1]` weights
  lag 0 (current token) and `kernel[0]` weights lag `K - 1`.
  """

  def __init__(
      self,
      feature_shape: tuple[int, ...],
      kernel_size: int,
      kernel_axes: tuple[str | None, ...],
  ):
    self.feature_shape = feature_shape
    self.kernel_size = kernel_size
    self.scale = 1.0 / math.sqrt(kernel_size + 1)
    self.kernel = nnx.Param(
        jnp.zeros((kernel_size,) + feature_shape, dtype=jnp.float32),
        out_sharding=(None,) + kernel_axes,
    )

  def __call__(self, x: Array, decoder_segment_ids: Array | None = None) -> Array:
    """Applies causal short convolution with segment-boundary masking."""
    x32 = x.astype(jnp.float32)
    k = self.kernel_size
    w = self.kernel[...].astype(jnp.float32)
    extra_dims = (1,) * len(self.feature_shape)
    x_masked = (
        jnp.where((decoder_segment_ids != 0).reshape(decoder_segment_ids.shape + extra_dims), x32, 0.0)
        if decoder_segment_ids is not None
        else x32
    )
    y = jnp.zeros_like(x32)
    for lag in range(k):
      x_lag = _masked_causal_lag(x_masked, lag, decoder_segment_ids)
      y = y + x_lag * w[k - 1 - lag][None, None, ...]
    return ((y + x32) * self.scale).astype(x.dtype)


class Inkling2DynamicShortConvolution(nnx.Module):
  """Dynamic per-KV-head causal short convolution for full-attention K and V.

  Tap order is reversed relative to `Inkling2ShortConvolution`: `static_w[0]` and `dyn_w[..., 0]`
  weight lag 0, `static_w[K - 1]` weights lag `K - 1`, and output scale is `1/sqrt(2 * K + 1)`.
  """

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      rngs: nnx.Rngs,
      quant: Quant | None = None,
  ):
    self.config = config
    self.mesh = mesh
    self.num_kv_heads = config.num_kv_heads
    self.head_dim = config.head_dim
    self.kernel_size = config.short_conv_kernel_size
    self.scale = 1.0 / math.sqrt(2 * self.kernel_size + 1)
    kernel_init = initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal")

    self.static_w = nnx.Param(
        jnp.zeros((self.kernel_size, self.num_kv_heads, self.head_dim), dtype=config.weight_dtype),
        out_sharding=(None, "kv_heads", "kv"),
    )
    self.weight_proj = linears.DenseGeneral(
        in_features_shape=config.emb_dim,
        out_features_shape=(self.num_kv_heads, self.kernel_size),
        use_bias=False,
        kernel_init=kernel_init,
        kernel_axes=("embed_attn", "kv_heads", None),
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        matmul_precision=config.matmul_precision,
        shard_mode=config.shard_mode,
        quant=quant,
        rngs=rngs,
    )

  def __call__(self, x: Array, dynamic_input: Array, decoder_segment_ids: Array | None = None) -> Array:
    """Applies dynamic causal short convolution to `x` (`[B, T, Hkv, D]`)."""
    cfg = self.config
    wp_out_sharding = _dot_general_out_sharding(self.mesh, cfg.shard_mode, (BATCH_ATTN, LENGTH, KV_HEAD, None))
    dyn_w = self.weight_proj(dynamic_input, out_sharding=wp_out_sharding).astype(jnp.float32)
    static_w = self.static_w[...].astype(jnp.float32)

    x32 = x.astype(jnp.float32)
    x_masked = (
        jnp.where((decoder_segment_ids != 0)[:, :, None, None], x32, 0.0) if decoder_segment_ids is not None else x32
    )
    y = jnp.zeros_like(x32)
    for lag in range(self.kernel_size):
      x_lag = _masked_causal_lag(x_masked, lag, decoder_segment_ids)
      y = y + x_lag * (static_w[lag][None, None, :, :] + dyn_w[:, :, :, lag : lag + 1])
    return ((y + x32) * self.scale).astype(x.dtype)


# =============================================================================
# Inkling 2 Attention (NoPE + L2Clip + LogScale + RelPosBias + Per-Token Sinks)
# =============================================================================


class Inkling2Attention(nnx.Module):
  """Inkling 2 sliding-window or full-causal GQA attention with per-token sinks and `B_rel`."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      is_full_layer: bool,
      rngs: nnx.Rngs,
      quant: Quant | None = None,
  ):
    self.config = config
    self.mesh = mesh
    self.is_full_layer = is_full_layer
    self.num_query_heads = config.num_query_heads
    self.num_kv_heads = config.num_kv_heads
    self.num_kv_groups = self.num_query_heads // self.num_kv_heads
    self.head_dim = config.head_dim
    self.d_rel = config.inkling2_d_rel
    self.rel_extent = config.inkling2_rel_extent if is_full_layer else config.sliding_window_size
    self.sliding_window_size = None if is_full_layer else config.sliding_window_size
    self.scaling = self.head_dim**-0.5

    dense = functools.partial(
        linears.DenseGeneral,
        use_bias=False,
        kernel_init=initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        matmul_precision=config.matmul_precision,
        shard_mode=config.shard_mode,
        quant=quant,
        rngs=rngs,
    )
    self.query = dense(
        in_features_shape=config.emb_dim,
        out_features_shape=(self.num_query_heads, self.head_dim),
        kernel_axes=("embed_attn", "q_heads", "kv"),
    )
    self.key = dense(
        in_features_shape=config.emb_dim,
        out_features_shape=(self.num_kv_heads, self.head_dim),
        kernel_axes=("embed_attn", "kv_heads", "kv"),
    )
    self.value = dense(
        in_features_shape=config.emb_dim,
        out_features_shape=(self.num_kv_heads, self.head_dim),
        kernel_axes=("embed_attn", "kv_heads", "kv"),
    )
    self.rel_proj = dense(
        in_features_shape=config.emb_dim,
        out_features_shape=(self.num_query_heads, self.d_rel),
        kernel_axes=("embed_attn", "q_heads", None),
    )
    self.out = dense(
        in_features_shape=(self.num_query_heads, self.head_dim),
        out_features_shape=config.emb_dim,
        axis=(-2, -1),
        kernel_axes=("q_heads", "kv", "embed_attn"),
    )
    self.gate_attn = dense(
        in_features_shape=config.emb_dim,
        out_features_shape=(self.num_query_heads, self.head_dim),
        kernel_axes=("embed_attn", "q_heads", "kv"),
    )
    self.sink_proj = dense(
        in_features_shape=config.emb_dim,
        out_features_shape=self.num_query_heads,
        kernel_axes=("embed_attn", "q_heads"),
    )

    self.q_l2_clip_scale = nnx.Param(
        jnp.ones((self.num_query_heads, self.head_dim), dtype=config.weight_dtype),
        out_sharding=("q_heads", "kv"),
    )
    self.rel_l2_clip_scale = nnx.Param(
        jnp.ones((self.num_query_heads, self.d_rel), dtype=config.weight_dtype),
        out_sharding=("q_heads", None),
    )
    self.rel_logits_proj = nnx.Param(
        jax.nn.initializers.normal(stddev=0.02)(rngs.params(), (self.d_rel, self.rel_extent), dtype=config.weight_dtype),
        out_sharding=(None, None),
    )

    if is_full_layer:
      self.k_sconv = Inkling2DynamicShortConvolution(config, mesh, rngs=rngs, quant=quant)
      self.v_sconv = Inkling2DynamicShortConvolution(config, mesh, rngs=rngs, quant=quant)
    else:
      self.k_sconv = Inkling2ShortConvolution(
          feature_shape=(self.num_kv_heads, self.head_dim),
          kernel_size=config.short_conv_kernel_size,
          kernel_axes=("kv_heads", "kv"),
      )
      self.v_sconv = Inkling2ShortConvolution(
          feature_shape=(self.num_kv_heads, self.head_dim),
          kernel_size=config.short_conv_kernel_size,
          kernel_axes=("kv_heads", "kv"),
      )

  def __call__(
      self,
      q_in: Array,
      k_in: Array,
      v_in: Array,
      decoder_segment_ids: Array | None,
      decoder_positions: Array | None,
  ) -> Array:
    """Runs Inkling 2 self-attention over `[B, T, H]`."""
    cfg = self.config
    b, t, _ = q_in.shape
    if decoder_positions is None:
      decoder_positions = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))
    else:
      decoder_positions = decoder_positions.astype(jnp.int32)

    q_sharding = _dot_general_out_sharding(self.mesh, cfg.shard_mode, (BATCH_ATTN, LENGTH, HEAD, None))
    kv_sharding = _dot_general_out_sharding(self.mesh, cfg.shard_mode, (BATCH_ATTN, LENGTH, KV_HEAD, None))
    sink_sharding = _dot_general_out_sharding(self.mesh, cfg.shard_mode, (BATCH_ATTN, LENGTH, HEAD))

    q = checkpoint_name(self.query(q_in, out_sharding=q_sharding), "query_proj")
    k = checkpoint_name(self.key(k_in, out_sharding=kv_sharding), "key_proj")
    v = checkpoint_name(self.value(v_in, out_sharding=kv_sharding), "value_proj")
    r = self.rel_proj(q_in, out_sharding=q_sharding)
    sinks = self.sink_proj(q_in, out_sharding=sink_sharding)
    gate_attn = self.gate_attn(q_in, out_sharding=q_sharding)

    if self.is_full_layer:
      k = self.k_sconv(k, k_in, decoder_segment_ids=decoder_segment_ids)
      v = self.v_sconv(v, v_in, decoder_segment_ids=decoder_segment_ids)
    else:
      k = self.k_sconv(k, decoder_segment_ids=decoder_segment_ids)
      v = self.v_sconv(v, decoder_segment_ids=decoder_segment_ids)

    q_scaled = q.astype(jnp.float32) * self.q_l2_clip_scale[...].astype(jnp.float32)[None, None, :, :]
    q = _l2_clip(q_scaled, cfg.inkling2_qk_l2_clip_threshold).astype(cfg.dtype)
    if self.is_full_layer:
      q = _log_scale(q, decoder_positions, cfg.inkling2_log_scaling_n_floor, cfg.inkling2_log_scaling_alpha)

    k = _l2_clip(k, cfg.inkling2_qk_l2_clip_threshold).astype(cfg.dtype)
    v = _unweighted_rms_norm(v, eps=cfg.normalization_layer_epsilon).astype(cfg.dtype)

    r_scaled = r.astype(jnp.float32) * self.rel_l2_clip_scale[...].astype(jnp.float32)[None, None, :, :]
    r = _l2_clip(r_scaled, cfg.inkling2_rel_l2_clip_threshold).astype(cfg.dtype)
    if self.is_full_layer:
      r = _log_scale(r, decoder_positions, cfg.inkling2_log_scaling_n_floor, cfg.inkling2_log_scaling_alpha)

    # Causal + packed-segment + optional sliding-window mask.
    idx = jnp.arange(t, dtype=jnp.int32)
    attn_mask = jnp.broadcast_to((idx[:, None] >= idx[None, :])[None, :, :], (b, t, t))
    if decoder_segment_ids is not None:
      seg_q, seg_kv = decoder_segment_ids[:, :, None], decoder_segment_ids[:, None, :]
      attn_mask = attn_mask & (seg_q == seg_kv) & (seg_q != 0) & (seg_kv != 0)
    if self.sliding_window_size is not None:
      delta = decoder_positions[:, :, None] - decoder_positions[:, None, :]
      attn_mask = attn_mask & (delta >= 0) & (delta < self.sliding_window_size)

    # Hidden-state-conditioned relative bias via static `T + 1` pad-and-slice skew (zero gather/scatter).
    rel_logits = lax.dot_general(
        r,
        self.rel_logits_proj[...].astype(cfg.dtype),
        dimension_numbers=(((3,), (0,)), ((), ())),
        precision=cfg.matmul_precision,
        out_sharding=q_sharding,
    )
    rel_logits = jnp.transpose(rel_logits, (0, 2, 1, 3))  # [B, Hq, T, Re]
    w = min(t, self.rel_extent)
    padded = jnp.pad(rel_logits[..., :w][..., ::-1], ((0, 0), (0, 0), (0, 0), (0, t + 1 - w)))
    flat = padded.reshape(b, self.num_query_heads, t * (t + 1))
    pos_bias = lax.slice_in_dim(flat, w - 1, w - 1 + t * t, axis=-1).reshape(b, self.num_query_heads, t, t)

    # GQA attention scores + finite per-token sink softmax (padding-NaN-free).
    q_g = jnp.transpose(q, (0, 2, 1, 3)).reshape(b, self.num_kv_heads, self.num_kv_groups, t, self.head_dim)
    k_g = jnp.transpose(k, (0, 2, 1, 3))
    v_g = jnp.transpose(v, (0, 2, 1, 3))
    gqa_sharding = _dot_general_out_sharding(self.mesh, cfg.shard_mode, (BATCH_ATTN, KV_HEAD, None, LENGTH, None))

    attn_weights = lax.dot_general(
        q_g,
        k_g,
        dimension_numbers=(((4,), (3,)), ((0, 1), (0, 1))),
        precision=cfg.matmul_precision,
        out_sharding=gqa_sharding,
    )
    attn_weights = attn_weights.reshape(b, self.num_query_heads, t, t) * jnp.asarray(self.scaling, attn_weights.dtype)
    attn_weights_f32 = jnp.where(attn_mask[:, None, :, :], (attn_weights + pos_bias).astype(jnp.float32), -jnp.inf)

    sinks_f32 = jnp.transpose(sinks, (0, 2, 1))[..., None].astype(jnp.float32)
    probs = jax.nn.softmax(jnp.concatenate([attn_weights_f32, sinks_f32], axis=-1), axis=-1)[..., :-1].astype(cfg.dtype)

    ctx = lax.dot_general(
        probs.reshape(b, self.num_kv_heads, self.num_kv_groups, t, t),
        v_g,
        dimension_numbers=(((4,), (2,)), ((0, 1), (0, 1))),
        precision=cfg.matmul_precision,
        out_sharding=gqa_sharding,
    )
    ctx = checkpoint_name(jnp.transpose(ctx.reshape(b, self.num_query_heads, t, self.head_dim), (0, 2, 1, 3)), "context")

    gated_ctx = (ctx.astype(jnp.float32) * jax.nn.sigmoid(gate_attn.astype(jnp.float32))).astype(cfg.dtype)
    out_sharding = _dot_general_out_sharding(self.mesh, cfg.shard_mode, (BATCH, "activation_norm_length", EMBED))
    return checkpoint_name(self.out(gated_ctx, out_sharding=out_sharding), "out_proj")


# =============================================================================
# Inkling 2 Decoder Layer, Scannable Core Block & Decoder Orchestration
# =============================================================================


class Inkling2DecoderLayer(nnx.Module):
  """Single physical Inkling 2 decoder layer (zero dummy parameters)."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      rngs: nnx.Rngs,
      *,
      is_full_layer: bool,
      is_loop_layer: bool,
      has_attention_input: bool,
      is_block_boundary: bool,
      quant: Quant | None = None,
  ):
    self.config = config
    self.mesh = mesh
    self.is_full_layer = is_full_layer
    self.is_loop_layer = is_loop_layer
    self.is_block_boundary = is_block_boundary

    self.attention_input = (
        Inkling2BlockAttnRes(
            emb_dim=config.emb_dim,
            num_queries=3 if is_full_layer else 1,
            eps=config.normalization_layer_epsilon,
            mesh=mesh,
            shard_mode=config.shard_mode,
        )
        if has_attention_input
        else None
    )
    self.mlp_input = Inkling2BlockAttnRes(
        emb_dim=config.emb_dim,
        num_queries=1,
        eps=config.normalization_layer_epsilon,
        mesh=mesh,
        shard_mode=config.shard_mode,
    )

    norm = functools.partial(
        RMSNorm,
        num_features=config.emb_dim,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        kernel_axes=("norm",),
        epsilon=config.normalization_layer_epsilon,
        shard_mode=config.shard_mode,
        mesh=mesh,
        rngs=rngs,
    )
    if is_full_layer:
      self.q_input_layernorm = norm()
      self.k_input_layernorm = norm()
      self.v_input_layernorm = norm()
    else:
      self.input_layernorm = norm()
    self.post_attention_layernorm = norm()

    self.self_attention = Inkling2Attention(config=config, mesh=mesh, is_full_layer=is_full_layer, rngs=rngs, quant=quant)
    self.post_attention_convolution = Inkling2ShortConvolution(
        feature_shape=(config.emb_dim,), kernel_size=config.short_conv_kernel_size, kernel_axes=("norm",)
    )

    # Reuses MaxText `RoutedMoE` (`moe_block` in `MOE_BLOCK_NAMES`), storing `gate.kernel` in strict FP32
    # to match HF `Inkling2Loop._keep_in_fp32_modules_strict` without altering non-Inkling models.
    self.moe_block = moe.RoutedMoE(
        config=config,
        num_experts=config.num_experts,
        num_experts_per_tok=config.num_experts_per_tok,
        mesh=mesh,
        kernel_init=initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
        kernel_axes=("embed", None),
        intermediate_dim=config.moe_mlp_dim,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        gate_weight_dtype=jnp.float32,
        quant=quant,
        rngs=rngs,
    )
    self.post_mlp_convolution = Inkling2ShortConvolution(
        feature_shape=(config.emb_dim,), kernel_size=config.short_conv_kernel_size, kernel_axes=("norm",)
    )

    if is_loop_layer:
      self.q_message_gate = Inkling2MessageGate(config, mesh, rngs=rngs, quant=quant)
      self.k_message_gate = Inkling2MessageGate(config, mesh, rngs=rngs, quant=quant)
      self.v_message_gate = Inkling2MessageGate(config, mesh, rngs=rngs, quant=quant)
      self.mlp_message_gate = Inkling2MessageGate(config, mesh, rngs=rngs, quant=quant)

    self.out_sharding = _dot_general_out_sharding(mesh, config.shard_mode, (BATCH, "activation_norm_length", EMBED))

  def _norm(self, norm_layer: RMSNorm, x: Array, dtype: Any) -> Array:
    return norm_layer(x, out_sharding=self.out_sharding).astype(dtype)

  def __call__(
      self,
      hidden_states: Array,
      block_states: Array | Inkling2AttnResBuffer,
      decoder_segment_ids: Array | None,
      decoder_positions: Array | None,
      deterministic: bool,
      model_mode: str = MODEL_MODE_TRAIN,
      *,
      layer_messages: Array | None = None,
      forced_routed_experts: Array | None = None,
  ) -> tuple[Array, Array | Inkling2AttnResBuffer]:
    """Executes one logical visit, returning `(new_hidden_states, new_block_states)`."""
    del deterministic
    cfg = self.config
    in_dtype = hidden_states.dtype
    hidden_states = _explicit_reshard(
        hidden_states, (BATCH, "activation_norm_length", EMBED), self.mesh, cfg.shard_mode, cfg.debug_sharding
    )
    hidden_states = checkpoint_name(hidden_states, "decoder_layer_input")
    block_residual = hidden_states

    if self.attention_input is None:
      q_res = k_res = v_res = hidden_states
    elif self.is_full_layer:
      q_res, k_res, v_res = self.attention_input(block_states, hidden_states)
    else:
      q_res = k_res = v_res = self.attention_input(block_states, hidden_states)

    if self.is_loop_layer and layer_messages is not None:
      q_res = self.q_message_gate(q_res, layer_messages[:, :, 0, :])
      k_res = self.k_message_gate(k_res, layer_messages[:, :, 1, :])
      v_res = self.v_message_gate(v_res, layer_messages[:, :, 2, :])

    if self.is_full_layer:
      q_in = self._norm(self.q_input_layernorm, q_res, in_dtype)
      k_in = self._norm(self.k_input_layernorm, k_res, in_dtype)
      v_in = self._norm(self.v_input_layernorm, v_res, in_dtype)
    elif self.is_loop_layer and layer_messages is not None:
      q_in = self._norm(self.input_layernorm, q_res, in_dtype)
      k_in = self._norm(self.input_layernorm, k_res, in_dtype)
      v_in = self._norm(self.input_layernorm, v_res, in_dtype)
    else:
      q_in = k_in = v_in = self._norm(self.input_layernorm, q_res, in_dtype)

    attn_out = self.self_attention(q_in, k_in, v_in, decoder_segment_ids, decoder_positions)
    attn_out = self.post_attention_convolution(attn_out, decoder_segment_ids=decoder_segment_ids)

    # At block boundaries, commit `block_residual` and reset partial residual to `attn_out`.
    residual = attn_out.astype(jnp.float32)
    if self.is_block_boundary:
      block_states = commit_block_state(block_states, block_residual)
    else:
      residual = block_residual.astype(jnp.float32) + residual

    mlp_res = self.mlp_input(block_states, residual)
    if self.is_loop_layer and layer_messages is not None:
      mlp_res = self.mlp_message_gate(mlp_res, layer_messages[:, :, 3, :])
    mlp_in = self._norm(self.post_attention_layernorm, mlp_res, in_dtype)

    token_mask = moe.routing_token_mask(cfg, decoder_segment_ids, model_mode)
    mlp_out, lb_loss, _ = self.moe_block(
        mlp_in,
        out_sharding=self.out_sharding,
        forced_routed_experts=forced_routed_experts,
        token_mask=token_mask,
    )
    mlp_out = checkpoint_name(mlp_out, "mlpwo")
    if lb_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)

    mlp_out = self.post_mlp_convolution(mlp_out, decoder_segment_ids=decoder_segment_ids)
    return (residual + mlp_out.astype(jnp.float32)).astype(in_dtype), block_states


def _call_inkling2_layer(
    layer: Inkling2DecoderLayer,
    hidden_states: Array,
    block_states: Array | Inkling2AttnResBuffer,
    *,
    decoder_segment_ids: Array | None,
    decoder_positions: Array | None,
    deterministic: bool,
    model_mode: str,
    layer_messages: Array | None = None,
    forced_routed_experts: Array | None = None,
    remat_enabled: bool = False,
    remat_policy_fn: Any = None,
    prevent_cse: bool = True,
) -> tuple[Array, Array | Inkling2AttnResBuffer]:
  """Calls `layer`, wrapping in `jax.checkpoint` when training remat is enabled.

  Propagates newly created `nnx.Param` subclasses (e.g., lazy Qwix LoRA adapters) and sown
  `nnx.Intermediate` leaves while keeping carried `nnx.Param` and `MoEBiasVar` read-only.
  """
  if not (remat_enabled and model_mode == MODEL_MODE_TRAIN):
    return layer(
        hidden_states,
        block_states,
        decoder_segment_ids,
        decoder_positions,
        deterministic,
        model_mode,
        layer_messages=layer_messages,
        forced_routed_experts=forced_routed_experts,
    )

  graphdef, params, rest = nnx.split(layer, nnx.Param, ...)
  carried_param_paths = {path for path, _ in nnx.to_flat_state(params)}

  def _pure_fn(p_in, r_in, h_in, b_in, msgs_in, fre_in):
    merged = nnx.merge(graphdef, p_in, r_in)
    out = merged(
        h_in,
        b_in,
        decoder_segment_ids,
        decoder_positions,
        deterministic,
        model_mode,
        layer_messages=msgs_in,
        forced_routed_experts=fre_in,
    )
    _, updated_params, new_intermediates, _ = nnx.split(merged, nnx.Param, nnx.Intermediate, ...)
    new_params = nnx.from_flat_state(
        [(path, val) for path, val in nnx.to_flat_state(updated_params) if path not in carried_param_paths]
    )
    return out, (new_params, new_intermediates)

  ckpt_fn = jax.checkpoint(_pure_fn, policy=remat_policy_fn, prevent_cse=prevent_cse)
  (h_out, b_out), (new_params, new_intermediates) = ckpt_fn(
      params, rest, hidden_states, block_states, layer_messages, forced_routed_experts
  )
  if list(new_params.flat_state()):
    nnx.update(layer, new_params)
  if list(new_intermediates.flat_state()):
    nnx.update(layer, new_intermediates)
  return h_out, b_out


class Inkling2CoreScannableBlock(nnx.Module):
  """Homogeneous `attn_res_block_size`-layer core block (`B - 1` sliding + `1` full) for 1-level scan."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      quant: Quant | None,
      rngs: nnx.Rngs,
      *,
      remat_enabled: bool = False,
      remat_policy_fn: Any = None,
      prevent_cse: bool = True,
  ):
    del model_mode
    self.config = config
    self.mesh = mesh
    self.block_size = config.attn_res_block_size
    self.remat_enabled = remat_enabled
    self.remat_policy_fn = remat_policy_fn
    self.prevent_cse = prevent_cse

    for j in range(self.block_size):
      setattr(
          self,
          f"sub_layer_{j}",
          Inkling2DecoderLayer(
              config=config,
              mesh=mesh,
              rngs=rngs,
              is_full_layer=(j == self.block_size - 1),
              is_loop_layer=True,
              has_attention_input=True,
              is_block_boundary=(j == 0),
              quant=quant,
          ),
      )

  def __call__(
      self,
      carry: tuple[Array, Inkling2AttnResBuffer],
      decoder_segment_ids: Array | None,
      decoder_positions: Array | None,
      deterministic: bool,
      model_mode: str = MODEL_MODE_TRAIN,
      *,
      block_messages: Array | None = None,
      block_forced_routed_experts: Array | None = None,
  ) -> tuple[Array, Inkling2AttnResBuffer]:
    """Runs all `block_size` sub-layers sequentially inside one scanned core block."""
    hidden_states, block_states = carry
    for j in range(self.block_size):
      hidden_states, block_states = _call_inkling2_layer(
          getattr(self, f"sub_layer_{j}"),
          hidden_states,
          block_states,
          decoder_segment_ids=decoder_segment_ids,
          decoder_positions=decoder_positions,
          deterministic=deterministic,
          model_mode=model_mode,
          layer_messages=None if block_messages is None else block_messages[:, :, j, :, :],
          forced_routed_experts=None if block_forced_routed_experts is None else block_forced_routed_experts[j],
          remat_enabled=self.remat_enabled,
          remat_policy_fn=self.remat_policy_fn,
          prevent_cse=self.prevent_cse,
      )
    return hidden_states, block_states


def init_inkling2_decoder(
    decoder: nnx.Module,
    rngs: nnx.Rngs,
    mesh: Mesh,
    *,
    scanned: bool,
    create_scanned_fn: Callable[..., nnx.Module] | None = None,
    remat_enabled: bool = False,
    scan_remat_policy_fn: Any = None,
) -> None:
  """Initializes Inkling 2 layers (unrolled or 1-level core scan) and top-level AttnRes/norm modules."""
  cfg = decoder.config
  block_size = cfg.attn_res_block_size
  core_start, core_end = cfg.inkling2_core_start, cfg.inkling2_core_end
  unrolled_indices = (
      (*range(core_start), *range(core_end, cfg.num_decoder_layers)) if scanned else range(cfg.num_decoder_layers)
  )
  for lyr in unrolled_indices:
    setattr(
        decoder,
        f"layers_{lyr}",
        Inkling2DecoderLayer(
            config=cfg,
            mesh=mesh,
            rngs=rngs,
            is_full_layer=((lyr + 1) % block_size == 0),
            is_loop_layer=(not scanned and core_start <= lyr < core_end),
            has_attention_input=(lyr > 0),
            is_block_boundary=(lyr % block_size == 0),
            quant=decoder.quant,
        ),
    )

  num_core_blocks = (core_end - core_start) // block_size
  if scanned and num_core_blocks > 0:
    assert create_scanned_fn is not None
    decoder.scanned_blocks = create_scanned_fn(
        Inkling2CoreScannableBlock,
        length=num_core_blocks,
        metadata_axis_name="scanned_blocks",
        rngs=rngs,
        remat_enabled=remat_enabled,
        remat_policy_fn=scan_remat_policy_fn,
        prevent_cse=maxtext_utils.should_prevent_cse_in_remat(cfg),
    )

  decoder.embed_norm = RMSNorm(
      num_features=cfg.emb_dim,
      dtype=cfg.dtype,
      weight_dtype=cfg.weight_dtype,
      kernel_axes=("norm",),
      epsilon=cfg.normalization_layer_epsilon,
      shard_mode=cfg.shard_mode,
      mesh=mesh,
      rngs=rngs,
  )
  decoder.final_input = Inkling2BlockAttnRes(
      emb_dim=cfg.emb_dim,
      num_queries=1,
      eps=cfg.normalization_layer_epsilon,
      mesh=mesh,
      shard_mode=cfg.shard_mode,
  )
  decoder.message_input = Inkling2MessageAttnRes(
      num_core_layers=core_end - core_start,
      emb_dim=cfg.emb_dim,
      eps=cfg.normalization_layer_epsilon,
      mesh=mesh,
      shard_mode=cfg.shard_mode,
  )


def _is_var_leaf(x: Any) -> bool:
  """Returns True for Flax NNX variable/metadata box leaves."""
  return isinstance(x, (nnx.Variable, nnx.VariableMetadata)) or (hasattr(x, "replace") and hasattr(x, "get_metadata"))


def _strip_scan_metadata(leaf: Any) -> Any:
  """Removes the outer scanned-axis metadata inside a `jax.lax.scan` body."""
  if not _is_var_leaf(leaf):
    return leaf
  replace_kwargs = dict(leaf.get_metadata()) if hasattr(leaf, "get_metadata") else {}
  replace_kwargs.pop(nnx.PARTITION_NAME, None)
  replace_kwargs.pop("param_scan_axis", None)
  raw_val = leaf.get_value() if hasattr(leaf, "get_value") else getattr(leaf, "raw_value", None)
  val_ndim = getattr(raw_val, "ndim", None)
  for key in ("out_sharding", "kernel_axes"):
    value = getattr(leaf, key, None)
    if value is None:
      value = replace_kwargs.get(key)
    if value is not None:
      if isinstance(value, str):
        value = (value,)
      if isinstance(value, tuple) and val_ndim is not None and len(value) > val_ndim:
        filtered = tuple(
            axis for axis in value if axis not in ("local_layers", "layers", "scanned_blocks", "decoder_layers")
        )
        replace_kwargs[key] = filtered[:val_ndim] if len(filtered) > val_ndim else filtered
  return leaf.replace(**replace_kwargs)


def _apply_inkling2_scanned_core(
    scanned_blocks: nnx.Module,
    init_carry: tuple[Array, Inkling2AttnResBuffer],
    *,
    length: int,
    param_scan_axis: int,
    apply_fn: Callable[..., tuple[Array, Inkling2AttnResBuffer]],
    xs: Any = None,
):
  """Scans over `scanned_blocks` keeping `nnx.Param` and `MoEBiasVar` read-only."""
  layer_graphdef, params, rest = nnx.split(scanned_blocks, nnx.Param, ...)
  if param_scan_axis != 0:
    params = jax.tree.map(lambda x: jnp.moveaxis(x, param_scan_axis, 0) if x.ndim > param_scan_axis else x, params)
  carried_param_paths = {path for path, _ in nnx.to_flat_state(params)}
  rest = jax.tree.map(lambda x: jnp.broadcast_to(x, (length,)) if hasattr(x, "ndim") and x.ndim == 0 else x, rest)

  def _scan_body(current_carry, scanned_state):
    if xs is None:
      current_params, current_rest = scanned_state
      apply_args = ()
    else:
      current_params, current_rest, current_xs = scanned_state
      apply_args = (current_xs,)
    current_layer = nnx.merge(
        layer_graphdef,
        jax.tree.map(_strip_scan_metadata, current_params, is_leaf=_is_var_leaf),
        jax.tree.map(_strip_scan_metadata, current_rest, is_leaf=_is_var_leaf),
    )
    nnx.pop(current_layer, nnx.Intermediate)
    next_carry = apply_fn(current_layer, current_carry, *apply_args)
    _, updated_params, new_intermediates, _ = nnx.split(current_layer, nnx.Param, nnx.Intermediate, ...)
    new_params = nnx.from_flat_state(
        [(path, val) for path, val in nnx.to_flat_state(updated_params) if path not in carried_param_paths]
    )
    return next_carry, (new_params, new_intermediates)

  scan_xs = (params, rest) if xs is None else (params, rest, xs)
  final_carry, (scanned_new_params, scanned_intermediates) = jax.lax.scan(_scan_body, init_carry, scan_xs, length=length)
  if param_scan_axis != 0 and list(scanned_new_params.flat_state()):
    scanned_new_params = jax.tree.map(
        lambda x: jnp.moveaxis(x, 0, param_scan_axis) if x.ndim > param_scan_axis else x,
        scanned_new_params,
    )
  return final_carry, scanned_new_params, scanned_intermediates


def apply_inkling2_layers(
    decoder: nnx.Module,
    y: Array,
    *,
    decoder_segment_ids: Array | None,
    decoder_positions: Array | None,
    deterministic: bool,
    model_mode: str,
    forced_routed_experts_by_visit: Array | None = None,
    remat_enabled: bool = False,
    unrolled_remat_policy_fn: Any = None,
    scan_remat_policy_fn: Any = None,
) -> Array:
  """Executes Inkling 2 prelude, `num_passes` looped core with cross-pass messages, coda, and `final_input`."""
  if model_mode == MODEL_MODE_AUTOREGRESSIVE:
    raise NotImplementedError("decoder_block=inkling2 does not support MODEL_MODE_AUTOREGRESSIVE decode yet.")

  cfg = decoder.config
  block_size = cfg.attn_res_block_size
  core_start, core_end = cfg.inkling2_core_start, cfg.inkling2_core_end
  num_core_layers = core_end - core_start
  num_core_blocks = num_core_layers // block_size
  num_pre_loop_blocks = core_start // block_size
  # Unrolled prelude/coda sit outside `lax.scan`; only disable `prevent_cse` for GPU gradient accumulation.
  unrolled_prevent_cse = not (cfg.gradient_accumulation_steps > 1 and cfg.hardware in ("gpu", "gpu_multiprocess"))

  def _run_unrolled(lyr: int, h: Array, b_state, visit: int, msgs: Array | None = None):
    return _call_inkling2_layer(
        getattr(decoder, f"layers_{lyr}"),
        h,
        b_state,
        decoder_segment_ids=decoder_segment_ids,
        decoder_positions=decoder_positions,
        deterministic=deterministic,
        model_mode=model_mode,
        layer_messages=msgs,
        forced_routed_experts=None if forced_routed_experts_by_visit is None else forced_routed_experts_by_visit[visit],
        remat_enabled=remat_enabled,
        remat_policy_fn=unrolled_remat_policy_fn,
        prevent_cse=unrolled_prevent_cse,
    )

  if cfg.scan_layers:
    block_states: Array | Inkling2AttnResBuffer = init_inkling2_attn_res_buffer(
        y,
        max_blocks=cfg.num_decoder_layers // block_size,
        mesh=decoder.mesh,
        shard_mode=cfg.shard_mode,
        debug_sharding=cfg.debug_sharding,
    )
  else:
    block_states = _explicit_reshard(
        jnp.zeros((y.shape[0], y.shape[1], 0, y.shape[2]), dtype=y.dtype),
        (BATCH, "activation_norm_length", None, EMBED),
        decoder.mesh,
        cfg.shard_mode,
        debug_sharding=cfg.debug_sharding,
    )

  visit_idx = 0
  for lyr in range(core_start):
    y, block_states = _run_unrolled(lyr, y, block_states, visit_idx)
    visit_idx += 1

  pre_loop_y, pre_loop_block_states = y, block_states
  prev_pass_y, prev_pass_block_states = y, block_states
  scanned_pass_intermediates = []

  for pass_idx in range(cfg.inkling2_num_passes):
    if pass_idx == 0:
      pass_messages = None
    else:
      prev_blocks = (
          prev_pass_block_states.blocks
          if isinstance(prev_pass_block_states, Inkling2AttnResBuffer)
          else prev_pass_block_states
      )
      # Skip prelude blocks and the first core boundary commit (which holds `pre_loop_y`).
      prev_core_blocks = prev_blocks[:, :, num_pre_loop_blocks + 1 : num_pre_loop_blocks + num_core_blocks, :]
      pass_messages = decoder.message_input(prev_core_blocks, prev_pass_y)

    y, block_states = pre_loop_y, pre_loop_block_states
    if cfg.scan_layers and num_core_blocks > 0:
      decoder.scanned_blocks.remat_enabled = remat_enabled
      decoder.scanned_blocks.remat_policy_fn = scan_remat_policy_fn
      decoder.scanned_blocks.prevent_cse = maxtext_utils.should_prevent_cse_in_remat(cfg)

      msg_blocks = (
          pass_messages.reshape(y.shape[0], y.shape[1], num_core_blocks, block_size, 4, y.shape[2]).transpose(
              2, 0, 1, 3, 4, 5
          )
          if pass_messages is not None
          else None
      )
      fre_blocks = (
          forced_routed_experts_by_visit[visit_idx : visit_idx + num_core_layers].reshape(
              num_core_blocks, block_size, y.shape[0], y.shape[1], cfg.num_experts_per_tok
          )
          if forced_routed_experts_by_visit is not None
          else None
      )
      scan_xs = (msg_blocks, fre_blocks) if (msg_blocks is not None or fre_blocks is not None) else None

      def _scan_apply(block_module, carry, block_xs=None):
        b_msgs, b_fre = block_xs if block_xs is not None else (None, None)
        return block_module(
            carry,
            decoder_segment_ids,
            decoder_positions,
            deterministic,
            model_mode,
            block_messages=b_msgs,
            block_forced_routed_experts=b_fre,
        )

      (y, block_states), pass_new_params, pass_inter = _apply_inkling2_scanned_core(
          decoder.scanned_blocks,
          (y, block_states),
          length=num_core_blocks,
          param_scan_axis=cfg.param_scan_axis,
          apply_fn=_scan_apply,
          xs=scan_xs,
      )
      if list(pass_new_params.flat_state()):
        nnx.update(decoder.scanned_blocks, pass_new_params)
      if list(pass_inter.flat_state()):
        scanned_pass_intermediates.append(pass_inter)
      visit_idx += num_core_layers
    else:
      for offset, lyr in enumerate(range(core_start, core_end)):
        msg_l = None if pass_messages is None else pass_messages[:, :, offset, :, :]
        y, block_states = _run_unrolled(lyr, y, block_states, visit_idx, msgs=msg_l)
        visit_idx += 1

    prev_pass_y, prev_pass_block_states = y, block_states

  if scanned_pass_intermediates:
    combined_inter = (
        scanned_pass_intermediates[0]
        if len(scanned_pass_intermediates) == 1
        else jax.tree.map(lambda *vals: jnp.stack(vals, axis=0), *scanned_pass_intermediates)
    )
    nnx.update(decoder.scanned_blocks, combined_inter)

  y, block_states = prev_pass_y, prev_pass_block_states
  for lyr in range(core_end, cfg.num_decoder_layers):
    y, block_states = _run_unrolled(lyr, y, block_states, visit_idx)
    visit_idx += 1

  return decoder.final_input(block_states, y).astype(cfg.dtype)
