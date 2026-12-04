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

"""Classic (non-M3) MaxText implementation of Qwen4-35B-A3B (text-only + PLE).

Architecture summary (Qwen/Qwen4-35B-A3B, 40L = 10 x [3 GDN + 1 QSA], PLE at layers_1):
  * GroupedZeroCenteredRMSNorm: zero-centered (1 + scale) RMSNorm with optional group_size.
  * Qwen4HyperConnection: 4-stream gated residual mixer (NOT Sinkhorn mHC).
  * Qwen4NGramEmbedding & Qwen4PLELayer: uint32-emulated 64-bit SplitMix64 n-gram hashing
    (EOS + packed segment reset), zero-init ple_vocab-sharded table, signed-sqrt dot gate,
    segment-aware dilated depthwise conv1d (k=4, d=3), and autoregressive decode caches.
  * Qwen4GatedDeltaNet: subclasses Qwen3NextGatedDeltaNet with sigmoid RMSNormGated.
  * Qwen4QSAIndexer & Qwen4SparseAttention: shared partial interleaved MRoPE, block-4 MQA
    indexer, AttentionOp (S <= budget), standalone Q-chunked sparse GQA (S > budget),
    forced_selected_blocks replay, and autoregressive decode KV + indexer caches.
  * Qwen4SparseMoeBlock: subclasses Qwen3NextSparseMoeBlock.
  * Qwen4DecoderLayer & Qwen4ScannableBlock: inhomogeneous scan with unrolled layers_0..3
    PLE prefix + scanned homogeneous [3xGDN + 1xQSA] cycles (param_scan_axis=1).
"""

from collections.abc import Sequence
import functools
import math
from typing import Any

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import xla_metadata
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from maxtext.common.common_types import (
    Array,
    AttentionType,
    Config,
    DECODING_ACTIVE_SEQUENCE_INDICATOR,
    DType,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    ShardMode,
    get_quant,
    get_weight_dtype,
)
from maxtext.inference import kvcache
from maxtext.layers import attention_op
from maxtext.layers import initializers as max_initializers
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import nnx_scan
from maxtext.layers.normalizations import (
    Qwen3NextRMSNorm,
    Qwen3NextRMSNormGated,
    align_scale_with_normalized_axis,
)
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.models import qwen3
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils.sharding import (
    create_sharding,
    get_logical_axis_rules,
    maybe_shard_with_logical,
    truncate_out_sharding,
)

# ------------------------------------------------------------------------------
# Scan layout helper
# ------------------------------------------------------------------------------


def scan_layout(config: Config) -> tuple[int, int, int]:
  """Returns `(num_prefix, num_blocks, remainder_start)` for Qwen4 inhomogeneous scanning.

  When PLE is enabled at `ple_layer_id` (default 1), the entire cycle containing PLE
  (`layers_0..3`) is unrolled as a prefix and every subsequent complete cycle of length
  `inhomogeneous_layer_cycle_interval` (4) is stacked into `scanned_blocks`.
  """
  cycle = int(config.inhomogeneous_layer_cycle_interval)
  num_layers = int(config.num_decoder_layers)
  if bool(config.use_ple_layer) and 0 <= int(config.ple_layer_id) < num_layers:
    num_prefix = min(num_layers, ((int(config.ple_layer_id) // cycle) + 1) * cycle)
  else:
    num_prefix = 0
  num_blocks = (num_layers - num_prefix) // cycle
  remainder_start = num_prefix + num_blocks * cycle
  return num_prefix, num_blocks, remainder_start


# ------------------------------------------------------------------------------
# Grouped zero-centered RMSNorm and 4-stream Hyper-Connections
# ------------------------------------------------------------------------------


class GroupedZeroCenteredRMSNorm(nnx.Module):
  """Zero-centered `(1.0 + scale)` RMSNorm with optional channel grouping."""

  def __init__(
      self,
      num_features: int,
      group_size: int | None = None,
      epsilon: float = 1e-6,
      dtype: DType = jnp.bfloat16,
      weight_dtype: DType = jnp.float32,
      shard_mode: ShardMode = ShardMode.AUTO,
      kernel_axes: tuple[str | None, ...] = ("norm",),
      *,
      rngs: nnx.Rngs,
  ):
    del rngs
    if group_size is not None and num_features % group_size != 0:
      raise ValueError(f"num_features ({num_features}) must be divisible by group_size ({group_size}).")
    self.num_features = num_features
    self.group_size = group_size
    self.epsilon = float(epsilon)
    self.dtype = dtype
    self.weight_dtype = weight_dtype
    self.shard_mode = shard_mode
    self.scale = nnx.Param(
        jnp.zeros((num_features,), dtype=weight_dtype),
        out_sharding=kernel_axes,
    )

  def __call__(self, x: Array, out_sharding: NamedSharding | None = None) -> Array:
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    if self.group_size is not None and self.group_size < self.num_features:
      n_groups = self.num_features // self.group_size
      x_g = x_f32.reshape(*x.shape[:-1], n_groups, self.group_size)
      inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_g), axis=-1, keepdims=True) + self.epsilon)
      normed = (x_g * inv_rms).reshape(x.shape)
    else:
      inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + self.epsilon)
      normed = x_f32 * inv_rms

    scale_f32 = jnp.asarray(self.scale[...], dtype=jnp.float32)
    effective_scale = 1.0 + scale_f32
    if self.shard_mode == ShardMode.EXPLICIT:
      effective_scale = align_scale_with_normalized_axis(effective_scale, normed)
      if out_sharding is not None:
        out_sharding = truncate_out_sharding(out_sharding, normed.ndim)
      out = jnp.einsum("...k,k->...k", normed, effective_scale, out_sharding=out_sharding)
    else:
      out = normed * effective_scale
    return out.astype(orig_dtype)


class Qwen4HyperConnection(nnx.Module):
  """4-stream gated residual mixer (`Qwen4MoeTextGatedResidual`)."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      *,
      use_combine: bool = True,
      quant: None | Quant = None,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.use_combine = use_combine
    self.emb_dim = int(config.emb_dim)
    self.hc_count = int(config.hc_count)
    self.hc_lowrank = int(config.hc_lowrank)
    self.hc_dim = self.hc_count * self.emb_dim
    self.dtype = config.dtype

    self.hc_norm = GroupedZeroCenteredRMSNorm(
        num_features=self.hc_dim,
        group_size=self.emb_dim,
        epsilon=config.normalization_layer_epsilon,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        kernel_axes=(None,),
        rngs=rngs,
    )
    linear_kw = {
        "use_bias": False,
        "dtype": config.dtype,
        "matmul_precision": config.matmul_precision,
        "shard_mode": config.shard_mode,
        "kernel_init": max_initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
        "rngs": rngs,
    }
    self.input_mix_weight_down = linears.DenseGeneral(
        in_features_shape=self.hc_dim,
        out_features_shape=self.hc_lowrank,
        weight_dtype=get_weight_dtype(config, "input_mix_weight_down"),
        quant=get_quant(config, "input_mix_weight_down", quant),
        kernel_axes=("embed", None),
        **linear_kw,
    )
    self.input_mix_weight_up = linears.DenseGeneral(
        in_features_shape=self.hc_lowrank,
        out_features_shape=self.hc_dim,
        weight_dtype=get_weight_dtype(config, "input_mix_weight_up"),
        quant=get_quant(config, "input_mix_weight_up", quant),
        kernel_axes=(None, "embed"),
        **linear_kw,
    )
    if use_combine:
      self.block_inject_weight = linears.DenseGeneral(
          in_features_shape=self.hc_dim,
          out_features_shape=self.hc_count,
          weight_dtype=get_weight_dtype(config, "block_inject_weight"),
          quant=get_quant(config, "block_inject_weight", quant),
          kernel_axes=("embed", None),
          **linear_kw,
      )

  def _shard_3d(self, x: Array) -> Array:
    return maybe_shard_with_logical(
        x,
        ("activation_batch", "activation_length", "activation_embed"),
        mesh=self.mesh,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
    )

  def prepare(self, streams: Array) -> tuple[Array, Array | None]:
    """Mixes 4-stream residual `[B, S, C, D]` into `[B, S, D]` and optional `[B, S, C]` injection gate."""
    b, s = streams.shape[:2]
    orig_dtype = streams.dtype
    flat = streams.reshape(b, s, self.hc_dim)
    normed = self.hc_norm(flat)

    down = self.input_mix_weight_down(normed) * (1.0 / self.hc_count)
    down_act = jax.nn.silu(down.astype(jnp.float32)).astype(orig_dtype)
    up = self.input_mix_weight_up(down_act)
    mix_gate = jax.nn.sigmoid(up.astype(jnp.float32)).astype(orig_dtype)
    # Multiplies mix_gate by pre-normalized `normed` (matching HF Qwen4MoeTextGatedResidual).
    branch_in = jnp.mean((mix_gate * normed).reshape(b, s, self.hc_count, self.emb_dim), axis=2).astype(orig_dtype)
    branch_in = self._shard_3d(branch_in)

    inject = None
    if self.use_combine:
      inj_logits = self.block_inject_weight(normed) * (1.0 / self.hc_count)
      inject = (2.0 * jax.nn.sigmoid(inj_logits.astype(jnp.float32))).astype(orig_dtype)
    return branch_in, inject

  def combine(self, streams: Array, branch_out: Array, inject: Array) -> Array:
    """Injects `[B, S, D]` sublayer output into `[B, S, C, D]` streams via `[B, S, C]` gates."""
    return (streams + inject[..., None] * branch_out[:, :, None, :]).astype(streams.dtype)

  def __call__(self, streams: Array) -> Array:
    """Collapses `[B, S, C, D]` streams to `[B, S, D]` (used by final `hyper_connection_mixer`)."""
    branch_in, _ = self.prepare(streams)
    return branch_in


# ------------------------------------------------------------------------------
# SplitMix64 N-Gram Hashing & Per-Layer Embedding (PLE)
# ------------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
  """Exact 64-bit SplitMix64 integer hash."""
  value = (value + _SPLITMIX_GAMMA) & _MASK64
  value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
  value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
  return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
  if value < 2 or value % 2 == 0:
    return value == 2
  return all(value % d != 0 for d in range(3, math.isqrt(value) + 1, 2))


def _find_nth_prime_after(start: int, count: int) -> int:
  prime = start
  for _ in range(count):
    prime += 1
    while not _is_prime(prime):
      prime += 1
  return prime


def compute_ple_buffers(
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ngram_vocab_size_base: int = 10_000_000,
    make_ngram_vocab_size_divisible_by: int = 512,
    vocab_size: int = 248320,
    ple_layer_index: int = 0,
    seed: int = 1234,
) -> tuple[list[int], list[int], list[int], int]:
  """Computes deterministic PLE buffers `(multipliers, head_vocab_sizes, head_offsets, padded_vocab_size)`."""
  half_bound = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
  base_seed = seed + _PRIME_1 * ple_layer_index
  multipliers = [
      2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1 for i in range(ngram_size)
  ]
  ngram_heads = (ngram_size - 1) * heads_per_ngram
  moduli: list[int] = []
  table_offsets: list[int] = []
  total = 0
  for h in range(ngram_heads):
    sz = _find_nth_prime_after(ngram_vocab_size_base - 1, ple_layer_index * ngram_heads + h + 1)
    moduli.append(sz)
    table_offsets.append(total)
    total += sz
  padded_vocab_size = math.ceil(total / make_ngram_vocab_size_divisible_by) * make_ngram_vocab_size_divisible_by
  return multipliers, moduli, table_offsets, padded_vocab_size


def _shift_right_ignore_eos(
    token_history: Array,
    shift: int,
    eos_token_id: int,
    segment_ids: Array | None = None,
) -> Array:
  """Shifts token history right by `shift`, resetting to `eos_token_id` across EOS or packed segment boundaries."""
  if shift == 0:
    return token_history
  b, s = token_history.shape
  pos = jnp.arange(s, dtype=jnp.int32)
  eos_pos = jnp.where(token_history == eos_token_id, pos[None, :], -1)
  prev_eos = jnp.concatenate([jnp.full((b, 1), -1, dtype=jnp.int32), jax.lax.cummax(eos_pos, axis=1)[:, :-1]], axis=1)
  seg_start = prev_eos + 1
  if segment_ids is not None:
    prefix_len = s - segment_ids.shape[1]
    if segment_ids.shape[1] > 1:
      is_start = jnp.pad(
          (segment_ids[:, 1:] != segment_ids[:, :-1]) | (segment_ids[:, 1:] == 0),
          ((0, 0), (prefix_len + 1, 0)),
          constant_values=False,
      )
    else:
      is_start = jnp.zeros((b, s), dtype=jnp.bool_)
    packed_start = jax.lax.cummax(jnp.where(is_start, pos[None, :], 0), axis=1)
    seg_start = jnp.maximum(seg_start, packed_start)
  src = pos - shift
  shifted = jnp.take_along_axis(token_history, jnp.maximum(src, 0)[None, :], axis=1)
  valid = (pos[None, :] - seg_start >= shift) & (src[None, :] >= 0)
  return jnp.where(valid, shifted, jnp.full_like(shifted, eos_token_id))


def _mul_u64_bytes(tokens: Array, mult_bytes: Array) -> Array:
  """Exact 64-bit multiplication of `< 2^24` tokens by 8-byte multiplier in uint32 with carry propagation."""
  t = tokens.astype(jnp.uint32)
  carry = jnp.zeros_like(t, dtype=jnp.uint32)
  out = []
  for b_idx in range(8):
    prod = t * mult_bytes[b_idx] + carry
    out.append(prod & jnp.uint32(0xFF))
    carry = prod >> jnp.uint32(8)
  return jnp.stack(out, axis=-1)


class Qwen4NGramEmbedding(nnx.Module):
  """SplitMix64 hashed n-gram embedding table sharded across `ple_vocab`."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      *,
      ple_layer_index: int = 0,
      model_mode: str = MODEL_MODE_TRAIN,
      rngs: nnx.Rngs,
  ):
    del rngs
    self.config = config
    self.mesh = mesh
    self.ple_embed_dim = int(config.ple_embed_dim)
    self.ngram_size = int(config.ngram_size)
    self.context_len = self.ngram_size - 1
    self.heads_per_ngram = int(config.heads_per_ngram)
    self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
    self.eos_token_id = int(config.ple_eos_token_id)

    if self.ple_embed_dim % self.ngram_heads != 0:
      raise ValueError(f"ple_embed_dim ({self.ple_embed_dim}) not divisible by ngram_heads ({self.ngram_heads}).")
    self.head_dim_per_ngram = self.ple_embed_dim // self.ngram_heads

    (
        self.layer_multipliers,
        self.head_vocab_sizes,
        self.head_offsets,
        self.padded_vocab_size,
    ) = compute_ple_buffers(
        ngram_size=self.ngram_size,
        heads_per_ngram=self.heads_per_ngram,
        ngram_vocab_size_base=int(config.ngram_vocab_size_base),
        make_ngram_vocab_size_divisible_by=int(config.make_ngram_vocab_size_divisible_by),
        vocab_size=int(config.vocab_size),
        ple_layer_index=ple_layer_index,
        seed=int(config.ple_seed),
    )

    if (
        max(self.head_vocab_sizes) > (1 << 28)
        or self.padded_vocab_size >= (1 << 31)
        or int(config.vocab_size) > (1 << 24)
        or self.eos_token_id >= (1 << 24)
    ):
      raise ValueError(
          "PLE uint32 hashing bounds exceeded: head vocab <= 2**28, padded vocab < 2**31, "
          f"vocab_size/eos_token_id < 2**24; got max head {max(self.head_vocab_sizes)}, "
          f"padded {self.padded_vocab_size}, vocab_size {config.vocab_size}, eos_token_id {self.eos_token_id}."
      )

    self._mult_bytes_tuple = tuple(tuple((m >> (8 * b)) & 0xFF for b in range(8)) for m in self.layer_multipliers)

    # Zero-initialized so JAX never materializes a 38.15 GiB PRNG buffer on each chip during init.
    self.embedding = nnx.Param(
        jnp.zeros((self.padded_vocab_size, self.head_dim_per_ngram), dtype=config.weight_dtype),
        out_sharding=("ple_vocab", None),
    )

    if model_mode != MODEL_MODE_TRAIN:
      batch_size, _ = max_utils.get_batch_seq_len_for_mode(config, model_mode)
      self.token_history_cache = nnx.Cache(
          jnp.full((batch_size, self.context_len), self.eos_token_id, dtype=jnp.int32)
      )
    else:
      self.token_history_cache = None

  def compute_ngram_ids(
      self,
      input_ids: Array,
      segment_ids: Array | None = None,
      previous_context: Array | None = None,
  ) -> Array:
    """Computes exact 64-bit SplitMix64 n-gram indices `[B, S, ngram_heads]` using uint32 arithmetic."""
    b, s = input_ids.shape
    mult_bytes = jnp.array(self._mult_bytes_tuple, dtype=jnp.uint32)
    head_vocab_sizes_arr = jnp.array(self.head_vocab_sizes, dtype=jnp.uint32)
    head_offsets_arr = jnp.array(self.head_offsets, dtype=jnp.uint32)

    if previous_context is None:
      context = jnp.full((b, self.context_len), self.eos_token_id, dtype=input_ids.dtype)
    else:
      context = previous_context.astype(input_ids.dtype)

    eff_ids = input_ids if segment_ids is None else jnp.where(segment_ids != 0, input_ids, self.eos_token_id)
    history = jnp.concatenate([context, eff_ids], axis=-1)
    shifted_tokens = [
        _shift_right_ignore_eos(history, sh, self.eos_token_id, segment_ids=segment_ids)
        for sh in range(self.ngram_size)
    ]
    shifted_bytes = [_mul_u64_bytes(shifted_tokens[p], mult_bytes[p]) for p in range(self.ngram_size)]

    blocks = []
    mixed = shifted_bytes[0]
    for ngram in range(2, self.ngram_size + 1):
      s_idx = (ngram - 2) * self.heads_per_ngram
      e_idx = s_idx + self.heads_per_ngram
      mixed = jnp.bitwise_xor(mixed, shifted_bytes[ngram - 1])

      v = head_vocab_sizes_arr[s_idx:e_idx][None, None, :]
      rem = jnp.zeros((b, history.shape[1], v.shape[-1]), dtype=jnp.uint32)
      for b_idx in range(7, -1, -1):
        byte = mixed[:, :, b_idx : b_idx + 1]
        rem = (rem * jnp.uint32(16) + ((byte >> jnp.uint32(4)) & jnp.uint32(0xF))) % v
        rem = (rem * jnp.uint32(16) + (byte & jnp.uint32(0xF))) % v

      blocks.append((rem + head_offsets_arr[s_idx:e_idx][None, None, :]).astype(jnp.int32))

    return jnp.concatenate(blocks, axis=-1)[:, self.context_len : self.context_len + s, :]

  def _extract_tail_context(self, input_ids: Array, segment_ids: Array | None) -> Array:
    """Extracts the last `context_len` valid tokens (left-padded with EOS) for decode cache."""
    b, s = input_ids.shape
    pad_prefix = jnp.full((b, self.context_len), self.eos_token_id, dtype=jnp.int32)
    eff_ids = (
        input_ids.astype(jnp.int32)
        if segment_ids is None
        else jnp.where(segment_ids != 0, input_ids.astype(jnp.int32), self.eos_token_id)
    )
    padded = jnp.concatenate([pad_prefix, eff_ids], axis=1)  # [B, context_len + s]
    if segment_ids is None:
      return padded[:, -self.context_len :]
    valid_lens = jnp.sum((segment_ids != 0).astype(jnp.int32), axis=1)  # [B]
    offsets = jnp.arange(self.context_len, dtype=jnp.int32)[None, :]  # [1, context_len]
    gather_idx = valid_lens[:, None] + offsets  # [B, context_len]
    return jnp.take_along_axis(padded, gather_idx, axis=1)

  def __call__(
      self,
      input_ids: Array,
      segment_ids: Array | None = None,
      model_mode: str = MODEL_MODE_TRAIN,
  ) -> Array:
    previous_context = None
    if model_mode == MODEL_MODE_AUTOREGRESSIVE and self.token_history_cache is not None:
      previous_context = self.token_history_cache.get_value()

    ngram_ids = self.compute_ngram_ids(input_ids, segment_ids=segment_ids, previous_context=previous_context)

    if model_mode == MODEL_MODE_PREFILL and self.token_history_cache is not None:
      self.token_history_cache.set_value(self._extract_tail_context(input_ids, segment_ids))
    elif model_mode == MODEL_MODE_AUTOREGRESSIVE and self.token_history_cache is not None:
      assert previous_context is not None
      updated_ctx = jnp.concatenate([previous_context, input_ids.astype(jnp.int32)], axis=1)[:, -self.context_len :]
      self.token_history_cache.set_value(updated_ctx)

    # Sharded local gather + reduce over `ple_vocab` without all-gathering the 38.15 GiB table.
    embeds = jnp.take(self.embedding[...], ngram_ids, axis=0).astype(self.config.dtype)
    embeds = embeds.reshape(input_ids.shape[0], input_ids.shape[1], self.ple_embed_dim)
    return maybe_shard_with_logical(
        embeds,
        ("activation_batch", "activation_length", "activation_embed"),
        mesh=self.mesh,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
    )


class Qwen4PLELayer(nnx.Module):
  """Per-Layer N-Gram Embedding layer (`layers_1` only) with signed-sqrt gate and dilated conv1d."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      *,
      ple_layer_index: int = 0,
      model_mode: str = MODEL_MODE_TRAIN,
      quant: None | Quant = None,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.emb_dim = int(config.emb_dim)
    self.hc_count = int(config.hc_count)
    self.hc_dim = self.emb_dim * self.hc_count
    self.ple_embed_dim = int(config.ple_embed_dim)
    self.conv_kernel_size = int(config.ple_conv_kernel_size)
    self.conv_dilation = int(config.ngram_size)
    self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation
    self.gate_scale = 1.0 / math.sqrt(self.emb_dim)

    self.ple_embedding = Qwen4NGramEmbedding(
        config=config,
        mesh=mesh,
        ple_layer_index=ple_layer_index,
        model_mode=model_mode,
        rngs=rngs,
    )

    linear_kw = {
        "use_bias": False,
        "dtype": config.dtype,
        "matmul_precision": config.matmul_precision,
        "shard_mode": config.shard_mode,
        "kernel_init": max_initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
        "rngs": rngs,
    }
    self.key_proj = linears.DenseGeneral(
        in_features_shape=self.ple_embed_dim,
        out_features_shape=self.hc_dim,
        weight_dtype=get_weight_dtype(config, "key_proj"),
        quant=get_quant(config, "key_proj", quant),
        kernel_axes=("embed", "mlp"),
        **linear_kw,
    )
    self.value_proj = linears.DenseGeneral(
        in_features_shape=self.ple_embed_dim,
        out_features_shape=self.emb_dim,
        weight_dtype=get_weight_dtype(config, "value_proj"),
        quant=get_quant(config, "value_proj", quant),
        kernel_axes=("embed", "mlp"),
        **linear_kw,
    )

    norm_kw = {
        "num_features": self.hc_dim,
        "group_size": self.emb_dim,
        "epsilon": config.normalization_layer_epsilon,
        "dtype": config.dtype,
        "weight_dtype": config.weight_dtype,
        "shard_mode": config.shard_mode,
        "kernel_axes": (None,),
        "rngs": rngs,
    }
    self.norm_key = GroupedZeroCenteredRMSNorm(**norm_kw)
    self.norm_query = GroupedZeroCenteredRMSNorm(**norm_kw)
    self.norm_conv = GroupedZeroCenteredRMSNorm(**norm_kw)

    # Unsharded 64 KiB depthwise conv1d kernel (mirrors qwen3.py:912 & engram.py:506 for AUTO/EXPLICIT safety).
    self.conv1d = nnx.Conv(
        in_features=self.hc_dim,
        out_features=self.hc_dim,
        kernel_size=(self.conv_kernel_size,),
        feature_group_count=self.hc_dim,
        kernel_dilation=(self.conv_dilation,),
        padding="VALID",
        use_bias=False,
        kernel_init=nnx.initializers.zeros_init(),
        dtype=config.dtype,
        param_dtype=get_weight_dtype(config, "conv1d"),
        precision=config.matmul_precision,
        rngs=rngs,
    )

    if model_mode != MODEL_MODE_TRAIN:
      batch_size, _ = max_utils.get_batch_seq_len_for_mode(config, model_mode)
      self.conv_state_cache = nnx.Cache(
          jnp.zeros((batch_size, self.short_conv_state_len, self.hc_dim), dtype=config.dtype)
      )
    else:
      self.conv_state_cache = None

  def _extract_tail_conv_state(self, gated_norm: Array, segment_ids: Array | None) -> Array:
    """Extracts last `short_conv_state_len` valid frames of `gated_norm` (left-padded with zeros)."""
    b, _, c = gated_norm.shape
    pad_prefix = jnp.zeros((b, self.short_conv_state_len, c), dtype=gated_norm.dtype)
    padded = jnp.concatenate([pad_prefix, gated_norm], axis=1)
    if segment_ids is None:
      return padded[:, -self.short_conv_state_len :, :]
    valid_lens = jnp.sum((segment_ids != 0).astype(jnp.int32), axis=1)  # [B]
    offsets = jnp.arange(self.short_conv_state_len, dtype=jnp.int32)[None, :]  # [1, L_state]
    gather_idx = valid_lens[:, None] + offsets  # [B, L_state]
    return jax.vmap(lambda arr, idx: arr[idx])(padded, gather_idx)

  def _short_conv(
      self,
      gated_norm: Array,
      segment_ids: Array | None = None,
      model_mode: str = MODEL_MODE_TRAIN,
  ) -> Array:
    """Applies dilated causal depthwise conv1d + SiLU with packed-segment isolation and decode caching."""
    if model_mode == MODEL_MODE_AUTOREGRESSIVE and self.conv_state_cache is not None:
      prev_state = self.conv_state_cache.get_value()  # [B, L_state, C]
      conv_in = jnp.concatenate([prev_state, gated_norm], axis=1)  # [B, L_state + 1, C]
      self.conv_state_cache.set_value(conv_in[:, -self.short_conv_state_len :, :])
      conv_raw = self.conv1d(conv_in)
      return jax.nn.silu(conv_raw.astype(jnp.float32)).astype(gated_norm.dtype)

    if model_mode == MODEL_MODE_PREFILL and self.conv_state_cache is not None:
      self.conv_state_cache.set_value(self._extract_tail_conv_state(gated_norm, segment_ids))

    padded = jnp.pad(gated_norm, ((0, 0), (self.short_conv_state_len, 0), (0, 0)))
    if segment_ids is None:
      conv_raw = self.conv1d(padded)
      return jax.nn.silu(conv_raw.astype(jnp.float32)).astype(gated_norm.dtype)

    s = gated_norm.shape[1]
    seg_pad = jnp.pad(segment_ids, ((0, 0), (self.short_conv_state_len, 0)), constant_values=0)
    kernel = self.conv1d.kernel[...].astype(gated_norm.dtype)  # [K, 1, C]
    acc = jnp.zeros_like(gated_norm, dtype=jnp.float32)
    for m in range(self.conv_kernel_size):
      offset = m * self.conv_dilation
      x_tap = padded[:, offset : offset + s, :]
      seg_tap = seg_pad[:, offset : offset + s]
      same_seg = (seg_tap == segment_ids) & (segment_ids != 0)
      acc = acc + jnp.where(same_seg[:, :, None], x_tap, 0.0).astype(jnp.float32) * kernel[m, 0, :].astype(jnp.float32)
    return jax.nn.silu(acc).astype(gated_norm.dtype)

  def __call__(
      self,
      streams: Array,
      input_ids: Array,
      decoder_segment_ids: Array | None = None,
      model_mode: str = MODEL_MODE_TRAIN,
  ) -> Array:
    """Computes `[B, S, hc_count, emb_dim]` PLE delta to add to hyper-connection residual streams."""
    is_4d = streams.ndim == 4
    b, s = streams.shape[:2]
    orig_dtype = streams.dtype
    hidden_flat = streams.reshape(b, s, self.hc_dim) if is_4d else streams

    embeds = self.ple_embedding(input_ids, segment_ids=decoder_segment_ids, model_mode=model_mode)
    key_normed = self.norm_key(self.key_proj(embeds)).reshape(b, s, self.hc_count, self.emb_dim)
    value = self.value_proj(embeds)
    query_normed = self.norm_query(hidden_flat).reshape(b, s, self.hc_count, self.emb_dim)

    gate = jnp.sum(key_normed.astype(jnp.float32) * query_normed.astype(jnp.float32), axis=-1, keepdims=True)
    gate = jnp.sqrt(jnp.maximum(jnp.abs(gate * self.gate_scale), 1e-6)) * jnp.sign(gate)
    gated_val = (jax.nn.sigmoid(gate) * value[:, :, None, :].astype(jnp.float32)).astype(orig_dtype)

    gated_flat = gated_val.reshape(b, s, self.hc_dim)
    gated_norm = self.norm_conv(gated_flat)

    if decoder_segment_ids is not None:
      mask = (decoder_segment_ids != 0)[:, :, None].astype(orig_dtype)
      gated_flat = gated_flat * mask
      gated_norm = gated_norm * mask

    conv_out = self._short_conv(gated_norm, segment_ids=decoder_segment_ids, model_mode=model_mode)
    out_flat = gated_flat + conv_out
    if decoder_segment_ids is not None:
      out_flat = out_flat * mask

    if is_4d:
      out = out_flat.reshape(b, s, self.hc_count, self.emb_dim)
      return maybe_shard_with_logical(
          out,
          ("activation_batch", "activation_length", "mhc", "activation_embed"),
          mesh=self.mesh,
          shard_mode=self.config.shard_mode,
          debug_sharding=self.config.debug_sharding,
      )
    return out_flat


# ------------------------------------------------------------------------------
# Gated DeltaNet (30 layers) — reuses Qwen3NextGatedDeltaNet with sigmoid gate
# ------------------------------------------------------------------------------


class Qwen4GatedDeltaNet(qwen3.Qwen3NextGatedDeltaNet):
  """Qwen4 Gated DeltaNet: reuses Qwen3NextGatedDeltaNet with configurable sigmoid output gate."""

  def __init__(
      self,
      config: Config,
      inputs_shape: tuple | None = None,
      mesh: Mesh | None = None,
      dtype: DType = jnp.float32,
      model_mode: str = MODEL_MODE_TRAIN,
      quant: None | Quant = None,
      *,
      rngs: nnx.Rngs,
  ):
    super().__init__(
        config=config,
        inputs_shape=inputs_shape,
        mesh=mesh,
        dtype=dtype,
        model_mode=model_mode,
        quant=quant,
        rngs=rngs,
    )
    self.norm = Qwen3NextRMSNormGated(
        num_features=self.head_v_dim,
        epsilon=config.normalization_layer_epsilon,
        dtype=config.dtype,
        weight_dtype=get_weight_dtype(config, "norm"),
        shard_mode=config.shard_mode,
        activation=config.gdn_output_gate_activation,
        rngs=rngs,
    )


# ------------------------------------------------------------------------------
# Partial Interleaved MRoPE, QSA Micro-Block Indexer & Qwen4SparseAttention
# ------------------------------------------------------------------------------


def _rotate_half(x: Array) -> Array:
  half = x.shape[-1] // 2
  return jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def _compute_qwen4_rope_cos_sin(
    position_ids: Array,
    *,
    head_dim: int,
    partial_rotary_factor: float,
    rope_theta: float,
    mrope_section: Sequence[int],
    dtype: DType,
) -> tuple[Array, Array]:
  """Computes partial interleaved MRoPE `(cos, sin)` of shape `[B, S, rotary_dim]`."""
  rotary_dim = int(head_dim * partial_rotary_factor)
  sec = tuple(int(v) for v in mrope_section)
  if len(sec) != 3 or sum(sec) != rotary_dim // 2:
    raise ValueError(f"Expected 3 mrope_section entries summing to {rotary_dim // 2}, got {sec}.")
  inv_freq = 1.0 / (float(rope_theta) ** (jnp.arange(0, rotary_dim, 2, dtype=jnp.float32) / rotary_dim))

  if position_ids.ndim == 2:
    pos_3d = jnp.broadcast_to(position_ids[None, ...], (3, *position_ids.shape))
  elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
    pos_3d = position_ids
  elif position_ids.ndim == 3 and position_ids.shape[-1] == 3:
    pos_3d = jnp.moveaxis(position_ids, -1, 0)
  else:
    raise ValueError(f"Expected position_ids of shape [B, S], [3, B, S], or [B, S, 3]; got {position_ids.shape}.")

  freqs = pos_3d[:, :, :, None].astype(jnp.float32) * inv_freq[None, None, None, :]
  freqs_t = freqs[0]
  for dim, offset in enumerate((1, 2), start=1):
    idx = slice(offset, sec[dim] * 3, 3)
    freqs_t = freqs_t.at[..., idx].set(freqs[dim, ..., idx])
  emb = jnp.concatenate((freqs_t, freqs_t), axis=-1)
  return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)


def _apply_partial_rope(x: Array, cos: Array, sin: Array) -> Array:
  """Applies partial rotary embedding on first `cos.shape[-1]` dims of `x [B, S, H, D]`."""
  d = cos.shape[-1]
  cos_e = jnp.expand_dims(cos, axis=2)
  sin_e = jnp.expand_dims(sin, axis=2)
  x_rot = (x[..., :d] * cos_e) + (_rotate_half(x[..., :d]) * sin_e)
  return jnp.concatenate((x_rot, x[..., d:]), axis=-1)


def _compute_doc_start(seg: Array) -> Array:
  """Computes O(B*S) document start index for each token without O(S^2) allocation."""
  s = seg.shape[1]
  if s <= 1:
    return jnp.zeros_like(seg, dtype=jnp.int32)
  pos = jnp.arange(s, dtype=jnp.int32)[None, :]
  is_start = jnp.pad(seg[:, 1:] != seg[:, :-1], ((0, 0), (1, 0)), constant_values=True)
  return jnp.where(seg != 0, jax.lax.cummax(jnp.where(is_start, pos, 0), axis=1), 0)


class Qwen4QSAIndexer(nnx.Module):
  """MQA micro-block indexer (block size 4, top-512 blocks = budget 2048) with decode cache."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      *,
      model_mode: str = MODEL_MODE_TRAIN,
      quant: None | Quant = None,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.index_n_heads = int(config.index_n_heads)
    self.index_kv_heads = int(config.index_kv_heads)
    self.index_head_dim = int(config.index_head_dim)
    self.compress_ratio = int(config.index_select_block_size)
    self.token_budget = int(config.index_select_budget)
    self.block_topk = self.token_budget // self.compress_ratio
    self.rotary_dim = int(int(config.head_dim) * float(config.partial_rotary_factor))
    if self.index_kv_heads != 1:
      raise ValueError(f"Expected index_kv_heads == 1 (MQA indexer), got {self.index_kv_heads}.")
    if self.compress_ratio <= 0 or self.token_budget < self.compress_ratio:
      raise ValueError(
          f"Expected compress_ratio > 0 and token_budget >= compress_ratio, "
          f"got {self.compress_ratio}, {self.token_budget}."
      )

    self.index_qk_proj = linears.DenseGeneral(
        in_features_shape=int(config.emb_dim),
        out_features_shape=(self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
        use_bias=False,
        dtype=config.dtype,
        weight_dtype=get_weight_dtype(config, "index_qk_proj"),
        quant=get_quant(config, "index_qk_proj", quant),
        kernel_init=max_initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
        kernel_axes=("embed_attn", None),
        matmul_precision=config.matmul_precision,
        shard_mode=config.shard_mode,
        rngs=rngs,
    )
    self.q_layernorm = Qwen3NextRMSNorm(
        num_features=self.index_head_dim,
        epsilon=config.normalization_layer_epsilon,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        rngs=rngs,
    )
    self.k_layernorm = Qwen3NextRMSNorm(
        num_features=self.index_head_dim,
        epsilon=config.normalization_layer_epsilon,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        rngs=rngs,
    )

    if model_mode != MODEL_MODE_TRAIN:
      batch_size, _ = max_utils.get_batch_seq_len_for_mode(config, model_mode)
      max_blocks = max(1, int(config.max_target_length) // self.compress_ratio)
      self.indexer_compressed_k = nnx.Cache(
          jnp.zeros((batch_size, max_blocks, self.index_head_dim), dtype=config.dtype)
      )
      self.indexer_tail_k = nnx.Cache(
          jnp.zeros((batch_size, self.compress_ratio, self.index_head_dim), dtype=config.dtype)
      )
      self.indexer_tail_cos = nnx.Cache(
          jnp.zeros((batch_size, self.compress_ratio, self.rotary_dim), dtype=config.dtype)
      )
      self.indexer_tail_sin = nnx.Cache(
          jnp.zeros((batch_size, self.compress_ratio, self.rotary_dim), dtype=config.dtype)
      )
      self.indexer_valid_len = nnx.Cache(jnp.zeros((batch_size,), dtype=jnp.int32))
      self.indexer_prefill_len = nnx.Cache(jnp.zeros((batch_size,), dtype=jnp.int32))
    else:
      self.indexer_compressed_k = None
      self.indexer_tail_k = None
      self.indexer_tail_cos = None
      self.indexer_tail_sin = None
      self.indexer_valid_len = None
      self.indexer_prefill_len = None

  def _project_q_k(self, hidden_states: Array, cos: Array, sin: Array) -> tuple[Array, Array]:
    b, s, _ = hidden_states.shape
    qk = self.index_qk_proj(hidden_states)
    q_dim = self.index_n_heads * self.index_head_dim
    q = self.q_layernorm(qk[..., :q_dim].reshape(b, s, self.index_n_heads, self.index_head_dim))
    q_rot = _apply_partial_rope(q, cos, sin)
    raw_k = qk[..., q_dim:].reshape(b, s, self.index_head_dim)
    return q_rot, raw_k

  def _compress_blocks(
      self,
      raw_keys: Array,
      cos: Array,
      sin: Array,
      segment_ids: Array,
  ) -> tuple[Array, Array, Array, Array, Array]:
    """Compresses complete in-doc blocks of length `compress_ratio`."""
    _, s = segment_ids.shape
    c = self.compress_ratio
    doc_start = _compute_doc_start(segment_ids)
    num_blocks = max(1, s // c)
    local_pos = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start
    end_t = jnp.clip(jnp.arange(s, dtype=jnp.int32) + c - 1, 0, s - 1)
    is_block_start = (
        (segment_ids != 0)
        & ((local_pos % c) == 0)
        & ((jnp.arange(s, dtype=jnp.int32) + c - 1 < s)[None, :])
        & (segment_ids[:, end_t] == segment_ids)
    )

    group_starts = jax.vmap(lambda m: jnp.nonzero(m, size=num_blocks, fill_value=0)[0])(is_block_start)
    block_valid = jnp.arange(num_blocks)[None, :] < jnp.sum(is_block_start.astype(jnp.int32), axis=-1, keepdims=True)
    block_seg_ids = jnp.take_along_axis(segment_ids, group_starts, axis=1)

    block_token_idx = jnp.clip(group_starts[:, :, None] + jnp.arange(c, dtype=jnp.int32)[None, None, :], 0, s - 1)
    block_keys_raw = jax.vmap(lambda k, idx: k[idx])(raw_keys, block_token_idx)
    pooled = self.k_layernorm(jnp.mean(block_keys_raw.astype(jnp.float32), axis=2).astype(raw_keys.dtype))

    cos_blk = jax.vmap(lambda cb, idx: cb[idx])(cos, group_starts)
    sin_blk = jax.vmap(lambda sb, idx: sb[idx])(sin, group_starts)
    block_keys = _apply_partial_rope(pooled[:, :, None, :], cos_blk, sin_blk).squeeze(2)
    return block_keys, group_starts, block_valid, block_seg_ids, doc_start

  def _score_and_select_blocks(
      self,
      q_rot: Array,
      block_keys: Array,
      group_starts: Array,
      block_valid: Array,
      block_seg_ids: Array,
      doc_start: Array,
      seg: Array,
  ) -> Array:
    """Scores query tokens against compressed blocks and returns `[B, S, block_topk]` doc-local IDs."""
    b, s = seg.shape
    c = self.compress_ratio
    num_blocks = block_keys.shape[1]
    k_top = min(self.block_topk, num_blocks)
    inv_sqrt_d = 1.0 / math.sqrt(float(self.index_head_dim))
    q_chunk = int(self.config.qsa_q_chunk_size)

    if s <= max(self.token_budget, q_chunk):
      raw_scores = jnp.einsum(
          "bthd,bmd->bthm",
          q_rot.astype(jnp.float32),
          block_keys.astype(jnp.float32),
          precision=self.config.matmul_precision,
      )
      scores = jnp.sum(jax.nn.relu(raw_scores), axis=2) * inv_sqrt_d
      valid_q_block = (
          block_valid[:, None, :]
          & (block_seg_ids[:, None, :] == seg[:, :, None])
          & ((group_starts + c - 1)[:, None, :] <= jnp.arange(s, dtype=jnp.int32)[None, :, None])
          & (seg[:, :, None] != 0)
      )
      top_vals, top_indices = jax.lax.top_k(jnp.where(valid_q_block, scores, -1e9), k_top)
      doc_local = (jnp.take_along_axis(group_starts[:, None, :], top_indices, axis=2) - doc_start[:, :, None]) // c
      selected = jnp.where(top_vals > -1e8, doc_local, -1).astype(jnp.int32)
    else:
      # Q-chunked indexer scoring avoids materializing [B, H, S, M] in HBM for long sequences.
      qc = min(q_chunk, s)
      pad_q = (-s) % qc
      num_chunks = (s + pad_q) // qc
      q_pad = jnp.pad(q_rot, ((0, 0), (0, pad_q), (0, 0), (0, 0))).reshape(
          b, num_chunks, qc, self.index_n_heads, self.index_head_dim
      )
      q_scan = jnp.swapaxes(q_pad, 0, 1)  # [num_chunks, B, qc, H, D]
      seg_scan = jnp.swapaxes(jnp.pad(seg, ((0, 0), (0, pad_q)), constant_values=0).reshape(b, num_chunks, qc), 0, 1)
      doc_scan = jnp.swapaxes(
          jnp.pad(doc_start, ((0, 0), (0, pad_q)), constant_values=0).reshape(b, num_chunks, qc), 0, 1
      )
      starts = jnp.arange(num_chunks, dtype=jnp.int32) * jnp.int32(qc)
      bk_f32 = block_keys.astype(jnp.float32)

      def _score_chunk(carry, xs):
        q_c, seg_c, doc_c, q_start = xs
        q_pos = q_start + jnp.arange(qc, dtype=jnp.int32)
        raw_sc = jnp.einsum(
            "bthd,bmd->bthm",
            q_c.astype(jnp.float32),
            bk_f32,
            precision=self.config.matmul_precision,
        )
        sc = jnp.sum(jax.nn.relu(raw_sc), axis=2) * inv_sqrt_d
        valid_c = (
            block_valid[:, None, :]
            & (block_seg_ids[:, None, :] == seg_c[:, :, None])
            & ((group_starts + c - 1)[:, None, :] <= q_pos[None, :, None])
            & (seg_c[:, :, None] != 0)
        )
        tv, ti = jax.lax.top_k(jnp.where(valid_c, sc, -1e9), k_top)
        dl = (jnp.take_along_axis(group_starts[:, None, :], ti, axis=2) - doc_c[:, :, None]) // c
        sel_c = jnp.where(tv > -1e8, dl, -1).astype(jnp.int32)
        return carry, sel_c

      _, sel_scan = jax.lax.scan(_score_chunk, None, (q_scan, seg_scan, doc_scan, starts))
      selected = jnp.swapaxes(sel_scan, 0, 1).reshape(b, num_chunks * qc, k_top)[:, :s, :]

    if self.block_topk > k_top:
      selected = jnp.pad(selected, ((0, 0), (0, 0), (0, self.block_topk - k_top)), constant_values=-1)
    return checkpoint_name(selected, "indexer_cutoff_threshold")

  def select_blocks_train(
      self,
      hidden_states: Array,
      cos: Array,
      sin: Array,
      segment_ids: Array | None = None,
      forced_selected_blocks: Array | None = None,
  ) -> Array:
    """Computes doc-local selected block indices `[B, S, block_topk]` (Q-chunked when `S > token_budget`)."""
    b, s, _ = hidden_states.shape
    if forced_selected_blocks is not None:
      if forced_selected_blocks.ndim != 3 or forced_selected_blocks.shape[:2] != (b, s):
        raise ValueError(
            f"Expected forced_selected_blocks shape ({b}, {s}, K), got {forced_selected_blocks.shape}."
        )
      return checkpoint_name(forced_selected_blocks.astype(jnp.int32), "indexer_cutoff_threshold")

    seg = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
    q_rot, raw_keys = self._project_q_k(hidden_states, cos, sin)
    block_keys, group_starts, block_valid, block_seg_ids, doc_start = self._compress_blocks(raw_keys, cos, sin, seg)
    return self._score_and_select_blocks(q_rot, block_keys, group_starts, block_valid, block_seg_ids, doc_start, seg)

  def prefill_cache(
      self,
      hidden_states: Array,
      cos: Array,
      sin: Array,
      segment_ids: Array | None = None,
      forced_selected_blocks: Array | None = None,
  ) -> Array:
    """Populates indexer caches during `MODEL_MODE_PREFILL` and returns selected block indices."""
    b, s, _ = hidden_states.shape
    c = self.compress_ratio
    seg = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
    q_rot, raw_keys = self._project_q_k(hidden_states, cos, sin)
    block_keys, group_starts, block_valid, block_seg_ids, doc_start = self._compress_blocks(raw_keys, cos, sin, seg)

    if self.indexer_compressed_k is not None:
      comp_k = self.indexer_compressed_k.get_value()
      max_blocks = comp_k.shape[1]
      valid_lens = jnp.sum((seg != 0).astype(jnp.int32), axis=1)  # [B]
      n_full = valid_lens // c

      # Scatter complete prefill blocks into slots 0..n_full-1.
      n_src = min(block_keys.shape[1], max_blocks)
      blk_mask = (jnp.arange(n_src, dtype=jnp.int32)[None, :] < n_full[:, None])[:, :, None]
      new_comp_k = jnp.zeros_like(comp_k)
      new_comp_k = new_comp_k.at[:, :n_src, :].set(jnp.where(blk_mask, block_keys[:, :n_src, :], 0.0))
      self.indexer_compressed_k.set_value(new_comp_k)

      # Populate trailing incomplete tail slots 0..(valid_lens % c - 1).
      tail_starts = n_full * c  # [B]
      rem = valid_lens % c  # [B]
      offsets = jnp.arange(c, dtype=jnp.int32)[None, :]  # [1, c]
      gather_idx = jnp.clip(tail_starts[:, None] + offsets, 0, max(s - 1, 0))
      tail_mask = (offsets < rem[:, None])[:, :, None]
      tail_k = jnp.where(tail_mask, jax.vmap(lambda a, i: a[i])(raw_keys, gather_idx), 0.0)
      tail_cos = jnp.where(tail_mask, jax.vmap(lambda a, i: a[i])(cos, gather_idx), 0.0)
      tail_sin = jnp.where(tail_mask, jax.vmap(lambda a, i: a[i])(sin, gather_idx), 0.0)
      self.indexer_tail_k.set_value(tail_k)
      self.indexer_tail_cos.set_value(tail_cos)
      self.indexer_tail_sin.set_value(tail_sin)
      self.indexer_valid_len.set_value(valid_lens)
      self.indexer_prefill_len.set_value(valid_lens)

    if forced_selected_blocks is not None:
      return checkpoint_name(forced_selected_blocks.astype(jnp.int32), "indexer_cutoff_threshold")

    return self._score_and_select_blocks(q_rot, block_keys, group_starts, block_valid, block_seg_ids, doc_start, seg)

  def autoregressive_step(
      self,
      hidden_states: Array,
      cos: Array,
      sin: Array,
      *,
      forced_selected_blocks: Array | None = None,
  ) -> tuple[Array, Array, Array]:
    """Updates indexer decode cache for `S=1` and returns `(selected_blocks, new_valid_len, prefill_len)`."""
    assert self.indexer_compressed_k is not None
    b = hidden_states.shape[0]
    c = self.compress_ratio
    q_rot, raw_k = self._project_q_k(hidden_states, cos, sin)  # q_rot: [B, 1, H, D], raw_k: [B, 1, D]

    valid_len = self.indexer_valid_len.get_value()  # [B]
    prefill_len = self.indexer_prefill_len.get_value()  # [B]
    slot = valid_len % c  # [B]
    blk_idx = valid_len // c  # [B]

    tail_k = self.indexer_tail_k.get_value()
    tail_cos = self.indexer_tail_cos.get_value()
    tail_sin = self.indexer_tail_sin.get_value()

    slot_oh = jax.nn.one_hot(slot, c, dtype=jnp.bool_)[:, :, None]  # [B, c, 1]
    tail_k = jnp.where(slot_oh, raw_k, tail_k)
    tail_cos = jnp.where(slot_oh, cos, tail_cos)
    tail_sin = jnp.where(slot_oh, sin, tail_sin)

    new_len = valid_len + 1
    completed = (new_len % c) == 0  # [B]

    pooled = self.k_layernorm(jnp.mean(tail_k.astype(jnp.float32), axis=1).astype(raw_k.dtype))  # [B, D]
    comp_entry = _apply_partial_rope(
        pooled[:, None, None, :], tail_cos[:, 0:1, :], tail_sin[:, 0:1, :]
    )[:, 0, 0, :]  # [B, D]

    comp_k = self.indexer_compressed_k.get_value()  # [B, M, D]
    max_blocks = comp_k.shape[1]
    blk_oh = jax.nn.one_hot(blk_idx, max_blocks, dtype=jnp.bool_)[:, :, None] & completed[:, None, None]
    comp_k = jnp.where(blk_oh, comp_entry[:, None, :], comp_k)

    # Clear tail when a block just completed (branch-free).
    tail_k_next = jnp.where(completed[:, None, None], 0.0, tail_k)
    tail_cos_next = jnp.where(completed[:, None, None], 0.0, tail_cos)
    tail_sin_next = jnp.where(completed[:, None, None], 0.0, tail_sin)

    self.indexer_compressed_k.set_value(comp_k)
    self.indexer_tail_k.set_value(tail_k_next)
    self.indexer_tail_cos.set_value(tail_cos_next)
    self.indexer_tail_sin.set_value(tail_sin_next)
    self.indexer_valid_len.set_value(new_len)

    if forced_selected_blocks is not None:
      return forced_selected_blocks.astype(jnp.int32), new_len, prefill_len

    num_complete = new_len // c  # [B]
    valid_blks = jnp.arange(max_blocks, dtype=jnp.int32)[None, :] < num_complete[:, None]  # [B, M]
    raw_scores = jnp.einsum(
        "bthd,bmd->bthm",
        q_rot.astype(jnp.float32),
        comp_k.astype(jnp.float32),
        precision=self.config.matmul_precision,
    )
    scores = jnp.sum(jax.nn.relu(raw_scores), axis=2) / math.sqrt(float(self.index_head_dim))  # [B, 1, M]
    k_top = min(self.block_topk, max_blocks)
    top_vals, top_indices = jax.lax.top_k(jnp.where(valid_blks[:, None, :], scores, -1e9), k_top)
    selected = jnp.where(top_vals > -1e8, top_indices, -1).astype(jnp.int32)  # [B, 1, k_top]
    if self.block_topk > k_top:
      selected = jnp.pad(selected, ((0, 0), (0, 0), (0, self.block_topk - k_top)), constant_values=-1)
    return selected, new_len, prefill_len


def _qsa_chunked_sparse_gqa(
    query: Array,
    key: Array,
    value: Array,
    selected_blocks: Array,
    segment_ids: Array | None,
    *,
    compress_ratio: int,
    q_chunk_size: int,
    prevent_cse: bool,
    matmul_precision: Any = None,
) -> Array:
  """Standalone Q-chunked rematerialized sparse causal GQA for `S > token_budget` or forced block replay."""
  b, s, num_q, head_dim = query.shape
  num_kv = key.shape[2]
  groups = num_q // num_kv
  c = compress_ratio
  num_blocks = max(1, s // c)

  seg = jnp.ones((b, s), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
  doc_start = _compute_doc_start(seg)  # [B, S]
  k_local_pos = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start  # [B, S]
  k_blk_idx = jnp.clip(k_local_pos // c, 0, num_blocks - 1)  # [B, S]
  k_idx = jnp.arange(s, dtype=jnp.int32)[None, :]

  qc = min(q_chunk_size, s)
  pad_q = (-s) % qc
  num_chunks = (s + pad_q) // qc

  q_scan = jnp.transpose(
      jnp.pad(query, ((0, 0), (0, pad_q), (0, 0), (0, 0))).reshape(b, num_chunks, qc, num_kv, groups, head_dim),
      (1, 0, 3, 4, 2, 5),
  )  # [num_chunks, B, H_kv, G, qc, D]
  sel_scan = jnp.swapaxes(
      jnp.pad(selected_blocks, ((0, 0), (0, pad_q), (0, 0)), constant_values=-1).reshape(
          b, num_chunks, qc, selected_blocks.shape[-1]
      ),
      0,
      1,
  )  # [num_chunks, B, qc, K]
  seg_scan = jnp.swapaxes(jnp.pad(seg, ((0, 0), (0, pad_q)), constant_values=0).reshape(b, num_chunks, qc), 0, 1)
  doc_scan = jnp.swapaxes(jnp.pad(doc_start, ((0, 0), (0, pad_q)), constant_values=0).reshape(b, num_chunks, qc), 0, 1)
  chunk_starts = jnp.arange(num_chunks, dtype=jnp.int32) * jnp.int32(qc)

  k_t = jnp.swapaxes(key, 1, 2)  # [B, H_kv, S, D]
  v_t = jnp.swapaxes(value, 1, 2)  # [B, H_kv, S, D]
  scale = 1.0 / math.sqrt(float(head_dim))
  min_val = jnp.finfo(jnp.float32).min
  b_scatter_idx = jnp.arange(b, dtype=jnp.int32)[:, None, None]
  q_scatter_idx = jnp.arange(qc, dtype=jnp.int32)[None, :, None]

  @functools.partial(jax.checkpoint, prevent_cse=prevent_cse, policy=jax.checkpoint_policies.nothing_saveable)
  def _q_chunk(q_c: Array, sel_c: Array, seg_c: Array, doc_c: Array, q_start: Array) -> Array:
    q_pos = q_start + jnp.arange(qc, dtype=jnp.int32)  # [qc]
    causal = q_pos[:, None] >= k_idx  # [qc, S]
    same_doc_c = (seg_c[:, :, None] == seg[:, None, :]) & (seg_c[:, :, None] != 0)  # [B, qc, S]

    # O(B * qc * K) boolean scatter (sink slot `num_blocks` absorbs invalid/-1 entries).
    safe_sel = jnp.where((sel_c >= 0) & (sel_c < num_blocks), sel_c, num_blocks)
    in_topk = (
        jnp.zeros((b, qc, num_blocks + 1), dtype=jnp.bool_)
        .at[b_scatter_idx, q_scatter_idx, safe_sel]
        .set(True)[..., :num_blocks]
    )  # [B, qc, M]
    is_sel = jnp.take_along_axis(in_topk, jnp.broadcast_to(k_blk_idx[:, None, :], (b, qc, s)), axis=-1)
    q_local = q_pos[None, :] - doc_c  # [B, qc]
    tail_start = doc_c + ((q_local + 1) // c) * c  # [B, qc]
    in_tail = k_idx[None, :, :] >= tail_start[:, :, None]  # [B, qc, S]

    valid = same_doc_c & causal[None, :, :] & (is_sel | in_tail)
    # Guard padded query rows (all False -> avoid degenerate softmax) with causal self-slot.
    any_valid = jnp.any(valid, axis=-1, keepdims=True)
    valid = jnp.where(any_valid, valid, causal[None, :, :])

    scores = jnp.einsum("bhgqd,bhkd->bhgqk", q_c, k_t, precision=matmul_precision) * scale
    scores_f32 = jnp.where(valid[:, None, None, :, :], scores.astype(jnp.float32), min_val)
    probs = jax.nn.softmax(scores_f32, axis=-1).astype(value.dtype)
    probs = jnp.where(any_valid[:, None, None, :, :], probs, 0.0)
    return jnp.einsum("bhgqk,bhkd->bhgqd", probs, v_t, precision=matmul_precision)

  _, out_scan = jax.lax.scan(
      lambda carry, xs: (carry, _q_chunk(*xs)),
      None,
      (q_scan, sel_scan, seg_scan, doc_scan, chunk_starts),
  )
  return jnp.transpose(out_scan, (1, 0, 4, 2, 3, 5)).reshape(b, num_chunks * qc, num_q, head_dim)[:, :s]


class Qwen4SparseAttention(nnx.Module):
  """Qwen Sparse Attention (QSA) with gated query, zero-centered QK-norm, MRoPE, indexer, and decode KV cache."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      *,
      model_mode: str = MODEL_MODE_TRAIN,
      quant: None | Quant = None,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.num_query_heads = int(config.num_query_heads)
    self.num_kv_heads = int(config.num_kv_heads)
    self.head_dim = int(config.head_dim)
    self.emb_dim = int(config.emb_dim)
    if self.num_query_heads % self.num_kv_heads != 0:
      raise ValueError(
          f"num_query_heads ({self.num_query_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})."
      )

    dense_kw = {
        "use_bias": False,
        "dtype": config.dtype,
        "matmul_precision": config.matmul_precision,
        "shard_mode": config.shard_mode,
        "kernel_init": max_initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
        "rngs": rngs,
    }
    # Projections named query/key/value/out on `self_attention` for automatic Muon classification.
    self.query = linears.DenseGeneral(
        in_features_shape=self.emb_dim,
        out_features_shape=(self.num_query_heads, 2 * self.head_dim),
        weight_dtype=get_weight_dtype(config, "query"),
        quant=get_quant(config, "query", quant),
        kernel_axes=("embed_attn", "q_heads", "kv"),
        **dense_kw,
    )
    self.key = linears.DenseGeneral(
        in_features_shape=self.emb_dim,
        out_features_shape=(self.num_kv_heads, self.head_dim),
        weight_dtype=get_weight_dtype(config, "key"),
        quant=get_quant(config, "key", quant),
        kernel_axes=("embed_attn", "kv_heads", "kv"),
        **dense_kw,
    )
    self.value = linears.DenseGeneral(
        in_features_shape=self.emb_dim,
        out_features_shape=(self.num_kv_heads, self.head_dim),
        weight_dtype=get_weight_dtype(config, "value"),
        quant=get_quant(config, "value", quant),
        kernel_axes=("embed_attn", "kv_heads", "kv"),
        **dense_kw,
    )
    self.out = linears.DenseGeneral(
        in_features_shape=(self.num_query_heads, self.head_dim),
        out_features_shape=self.emb_dim,
        axis=(-2, -1),
        weight_dtype=get_weight_dtype(config, "out"),
        quant=get_quant(config, "out", quant),
        kernel_axes=("q_heads", "kv", "embed_attn"),
        **dense_kw,
    )

    self.query_norm = Qwen3NextRMSNorm(
        num_features=self.head_dim,
        epsilon=config.normalization_layer_epsilon,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        rngs=rngs,
    )
    self.key_norm = Qwen3NextRMSNorm(
        num_features=self.head_dim,
        epsilon=config.normalization_layer_epsilon,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        rngs=rngs,
    )
    self.indexer = Qwen4QSAIndexer(
        config=config,
        mesh=mesh,
        model_mode=model_mode,
        quant=quant,
        rngs=rngs,
    )

    self.attention_op = attention_op.AttentionOp(
        config=config,
        mesh=mesh,
        attention_kernel=config.attention,
        max_target_length=int(config.max_target_length),
        max_prefill_predict_length=int(config.max_prefill_predict_length),
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        float32_qk_product=bool(config.float32_qk_product),
        float32_logits=bool(config.float32_logits),
        dtype=config.dtype,
        quant=quant,
        attention_type=AttentionType.GLOBAL,
        rngs=rngs,
    )

    if model_mode != MODEL_MODE_TRAIN:
      batch_size, _ = max_utils.get_batch_seq_len_for_mode(config, model_mode)
      self.KVCache_0 = kvcache.KVCache(
          max_prefill_length=int(config.max_prefill_predict_length),
          max_target_length=int(config.max_target_length),
          batch=batch_size,
          key_seq_len=1,
          value_seq_len=1,
          key_heads=self.num_kv_heads,
          value_heads=self.num_kv_heads,
          key_head_size=self.head_dim,
          value_head_size=self.head_dim,
          dtype=config.dtype,
          prefill_cache_axis_order=tuple(int(x) for x in config.prefill_cache_axis_order.split(",")),
          ar_cache_axis_order=tuple(int(x) for x in config.ar_cache_axis_order.split(",")),
          use_chunked_prefill=bool(config.use_chunked_prefill),
          model_mode=model_mode,
          rngs=rngs,
      )
    else:
      self.KVCache_0 = None

  def _decode_sparse_gqa(
      self,
      query_states: Array,
      cached_prefill: tuple[Array, Array, Array],
      cached_ar: tuple[Array, Array, Array, Array],
      selected_blocks: Array,
      new_len: Array,
      prefill_len: Array,
  ) -> Array:
    """Computes single-step sparse causal GQA over concatenated prefill + AR KV cache."""
    k_pre, v_pre, seg_pre = cached_prefill
    k_ar, v_ar, seg_ar, _ = cached_ar
    b = query_states.shape[0]
    l_pre = k_pre.shape[1]
    l_ar = k_ar.shape[1]
    l_tot = l_pre + l_ar
    c = self.indexer.compress_ratio

    k_full = jnp.concatenate([k_pre, k_ar], axis=1)  # [B, L_tot, H_kv, D]
    v_full = jnp.concatenate([v_pre, v_ar], axis=1)  # [B, L_tot, H_kv, D]

    # Map physical slot indices to logical sequence positions (handles right-padded prefill).
    phys = jnp.arange(l_tot, dtype=jnp.int32)[None, :]  # [1, L_tot]
    in_pre = phys < l_pre
    pre_valid = (seg_pre != 0) if seg_pre is not None else jnp.ones((b, l_pre), dtype=jnp.bool_)
    ar_valid = seg_ar != 0
    phys_valid = jnp.concatenate([pre_valid, ar_valid], axis=1)  # [B, L_tot]

    log_pos = jnp.where(in_pre, phys, prefill_len[:, None] + (phys - l_pre))  # [B, L_tot]
    n_complete_tok = (new_len // c) * c  # [B]
    log_blk = log_pos // c  # [B, L_tot]
    # O(B * K) scatter into [B, max_blocks + 1] avoids [B, K, L_tot] broadcast.
    max_blocks = max(1, (l_tot + c - 1) // c)
    sel_row = selected_blocks[:, 0, :]  # [B, K]
    safe_sel = jnp.where((sel_row >= 0) & (sel_row < max_blocks), sel_row, max_blocks)
    b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
    blk_mask = jnp.zeros((b, max_blocks + 1), dtype=jnp.bool_).at[b_idx, safe_sel].set(True)[:, :max_blocks]
    in_selected = jnp.take_along_axis(blk_mask, jnp.clip(log_blk, 0, max_blocks - 1), axis=1) & (
        log_pos < n_complete_tok[:, None]
    )
    in_tail = (log_pos >= n_complete_tok[:, None]) & (log_pos < new_len[:, None])
    valid_mask = phys_valid & (in_selected | in_tail)  # [B, L_tot]

    groups = self.num_query_heads // self.num_kv_heads
    q_gqa = query_states.reshape(b, 1, self.num_kv_heads, groups, self.head_dim)
    q_gqa = jnp.transpose(q_gqa, (0, 2, 3, 1, 4))  # [B, H_kv, G, 1, D]
    k_t = jnp.swapaxes(k_full, 1, 2)  # [B, H_kv, L_tot, D]
    v_t = jnp.swapaxes(v_full, 1, 2)  # [B, H_kv, L_tot, D]

    scale = 1.0 / math.sqrt(float(self.head_dim))
    scores = jnp.einsum("bhgqd,bhkd->bhgqk", q_gqa, k_t, precision=self.config.matmul_precision) * scale
    scores_f32 = jnp.where(valid_mask[:, None, None, None, :], scores.astype(jnp.float32), jnp.finfo(jnp.float32).min)
    probs = jax.nn.softmax(scores_f32, axis=-1).astype(v_full.dtype)
    out = jnp.einsum("bhgqk,bhkd->bhgqd", probs, v_t, precision=self.config.matmul_precision)  # [B, H_kv, G, 1, D]
    return jnp.transpose(out, (0, 3, 1, 2, 4)).reshape(b, 1, self.num_query_heads, self.head_dim)

  def __call__(
      self,
      inputs: Array,
      decoder_segment_ids: Array | None = None,
      decoder_positions: Array | None = None,
      deterministic: bool = False,
      model_mode: str = MODEL_MODE_TRAIN,
      previous_chunk: Any = None,
      slot: int | None = None,
      kv_cache: Any = None,
      attention_metadata: Any = None,
      out_sharding: NamedSharding | None = None,
      forced_selected_blocks: Array | None = None,
      return_selected_blocks: bool = False,
  ) -> tuple[Array, Any] | tuple[Array, Any, Array]:
    del deterministic, slot, kv_cache, attention_metadata
    cfg = self.config
    b, s, _ = inputs.shape

    if decoder_positions is None:
      positions = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
    else:
      positions = decoder_positions

    cos, sin = _compute_qwen4_rope_cos_sin(
        positions,
        head_dim=self.head_dim,
        partial_rotary_factor=float(cfg.partial_rotary_factor),
        rope_theta=float(cfg.rope_max_timescale),
        mrope_section=cfg.mrope_section,
        dtype=inputs.dtype,
    )

    q_and_gate = checkpoint_name(self.query(inputs), "query_proj")  # [B, S, H_q, 2*D]
    query_states = self.query_norm(q_and_gate[..., : self.head_dim])
    gate = q_and_gate[..., self.head_dim :]  # [B, S, H_q, D]
    key_states = self.key_norm(checkpoint_name(self.key(inputs), "key_proj"))
    value_states = checkpoint_name(self.value(inputs), "value_proj")

    query_states = maybe_shard_with_logical(
        _apply_partial_rope(query_states, cos, sin),
        ("activation_batch", "activation_length", "activation_heads", "activation_kv"),
        mesh=self.mesh,
        shard_mode=cfg.shard_mode,
        debug_sharding=cfg.debug_sharding,
    )
    key_states = maybe_shard_with_logical(
        _apply_partial_rope(key_states, cos, sin),
        ("activation_batch", "activation_length", "activation_kv_heads", "activation_kv"),
        mesh=self.mesh,
        shard_mode=cfg.shard_mode,
        debug_sharding=cfg.debug_sharding,
    )
    value_states = maybe_shard_with_logical(
        value_states,
        ("activation_batch", "activation_length", "activation_kv_heads", "activation_kv"),
        mesh=self.mesh,
        shard_mode=cfg.shard_mode,
        debug_sharding=cfg.debug_sharding,
    )

    selected_blocks: Array | None = None
    if model_mode == MODEL_MODE_TRAIN:
      if s <= self.indexer.token_budget and forced_selected_blocks is None:
        if return_selected_blocks:
          selected_blocks = self.indexer.select_blocks_train(inputs, cos, sin, segment_ids=decoder_segment_ids)
        # Every causal in-doc block fits within budget: QSA == causal GQA via AttentionOp.
        q_scaled = (query_states * (1.0 / math.sqrt(float(self.head_dim)))).astype(query_states.dtype)
        attn_out = self.attention_op(
            q_scaled,
            key_states,
            value_states,
            decoder_segment_ids,
            positions,
            model_mode=model_mode,
        )
      else:
        selected_blocks = self.indexer.select_blocks_train(
            inputs,
            cos,
            sin,
            segment_ids=decoder_segment_ids,
            forced_selected_blocks=forced_selected_blocks,
        )
        attn_out = _qsa_chunked_sparse_gqa(
            query_states,
            key_states,
            value_states,
            selected_blocks,
            decoder_segment_ids,
            compress_ratio=self.indexer.compress_ratio,
            q_chunk_size=int(cfg.qsa_q_chunk_size),
            prevent_cse=maxtext_utils.should_prevent_cse_in_remat(cfg),
            matmul_precision=cfg.matmul_precision,
        )
    elif model_mode == MODEL_MODE_PREFILL:
      assert self.KVCache_0 is not None
      seg_for_cache = (
          jnp.ones((b, s), dtype=jnp.int32) * DECODING_ACTIVE_SEQUENCE_INDICATOR
          if decoder_segment_ids is None
          else decoder_segment_ids
      )
      self.KVCache_0(
          key=key_states,
          value=value_states,
          decoder_segment_ids=seg_for_cache,
          model_mode=model_mode,
          previous_chunk=previous_chunk,
      )
      selected_blocks = self.indexer.prefill_cache(
          inputs,
          cos,
          sin,
          segment_ids=decoder_segment_ids,
          forced_selected_blocks=forced_selected_blocks,
      )
      if s <= self.indexer.token_budget and forced_selected_blocks is None:
        q_scaled = (query_states * (1.0 / math.sqrt(float(self.head_dim)))).astype(query_states.dtype)
        attn_out = self.attention_op(
            q_scaled,
            key_states,
            value_states,
            decoder_segment_ids,
            positions,
            model_mode=MODEL_MODE_TRAIN,
        )
      else:
        attn_out = _qsa_chunked_sparse_gqa(
            query_states,
            key_states,
            value_states,
            selected_blocks,
            decoder_segment_ids,
            compress_ratio=self.indexer.compress_ratio,
            q_chunk_size=int(cfg.qsa_q_chunk_size),
            prevent_cse=maxtext_utils.should_prevent_cse_in_remat(cfg),
            matmul_precision=cfg.matmul_precision,
        )
    elif model_mode == MODEL_MODE_AUTOREGRESSIVE:
      assert self.KVCache_0 is not None
      cached_prefill, cached_ar = self.KVCache_0(
          key=key_states,
          value=value_states,
          decoder_segment_ids=decoder_segment_ids,
          model_mode=model_mode,
          previous_chunk=previous_chunk,
      )
      selected_blocks, new_len, prefill_len = self.indexer.autoregressive_step(
          inputs,
          cos,
          sin,
          forced_selected_blocks=forced_selected_blocks,
      )
      attn_out = self._decode_sparse_gqa(
          query_states,
          cached_prefill,
          cached_ar,
          selected_blocks,
          new_len,
          prefill_len,
      )
    else:
      raise ValueError(f"Unsupported model_mode for Qwen4SparseAttention: {model_mode!r}")

    attn_out = checkpoint_name(attn_out, "context")
    attn_out = (attn_out * jax.nn.sigmoid(gate.astype(jnp.float32)).astype(attn_out.dtype)).astype(attn_out.dtype)
    output = checkpoint_name(self.out(attn_out, out_sharding=out_sharding), "out_proj")
    output = maybe_shard_with_logical(
        output,
        ("activation_batch", "activation_length", "activation_embed"),
        mesh=self.mesh,
        shard_mode=cfg.shard_mode,
        debug_sharding=cfg.debug_sharding,
    )
    if return_selected_blocks:
      return output, None, selected_blocks
    return output, None


# ------------------------------------------------------------------------------
# Sparse MoE Block — reuses Qwen3NextSparseMoeBlock
# ------------------------------------------------------------------------------


class Qwen4SparseMoeBlock(qwen3.Qwen3NextSparseMoeBlock):
  """Qwen4 Sparse MoE block: 256 routed experts (top-8) + 1 sigmoid-gated shared expert."""


# ------------------------------------------------------------------------------
# Decoder Layer & Scannable 4-Layer Cycle Block
# ------------------------------------------------------------------------------


class Qwen4DecoderLayer(nnx.Module):
  """Single Qwen4 decoder layer: optional PLE + HC-Attention (GDN or QSA) + HC-MoE."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      layer_idx: int = 0,
      quant: None | Quant = None,
      *,
      is_full_attention_layer: bool | None = None,
      has_ple: bool | None = None,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.layer_idx = layer_idx
    self.quant = quant
    cfg = self.config

    self.stream_axis_names = ("activation_batch", "activation_norm_length", "mhc", "activation_embed")
    self.activation_axis_names = ("activation_batch", "activation_norm_length", "activation_embed")
    self.mlp_activation_axis_names = ("activation_batch", "activation_length", "activation_mlp")

    if cfg.shard_mode == ShardMode.EXPLICIT:
      self.out_sharding = create_sharding(mesh, self.activation_axis_names, rules=get_logical_axis_rules())
      self.mlp_intermediate_sharding = create_sharding(
          mesh, self.mlp_activation_axis_names, rules=get_logical_axis_rules()
      )
    else:
      self.out_sharding = None
      self.mlp_intermediate_sharding = None

    if has_ple is None:
      has_ple = bool(cfg.use_ple_layer) and layer_idx == int(cfg.ple_layer_id)
    if has_ple:
      self.ple = Qwen4PLELayer(
          config=cfg,
          mesh=mesh,
          ple_layer_index=0,
          model_mode=model_mode,
          quant=quant,
          rngs=rngs,
      )
    else:
      self.ple = None

    self.attn_hyper_connection = Qwen4HyperConnection(
        config=cfg,
        mesh=mesh,
        use_combine=True,
        quant=quant,
        rngs=rngs,
    )

    if is_full_attention_layer is None:
      is_full_attention_layer = (layer_idx + 1) % int(cfg.inhomogeneous_layer_cycle_interval) == 0
    self.is_full_attention_layer = bool(is_full_attention_layer)

    # Mount QSA as `self_attention` (so muon_utils.py:261 classifies both 3D unscanned and 4D scanned
    # out-kernel cleanly without edits to muon_utils.py) and GDN as `attention`.
    if self.is_full_attention_layer:
      self.self_attention = Qwen4SparseAttention(
          config=cfg,
          mesh=mesh,
          model_mode=model_mode,
          quant=quant,
          rngs=rngs,
      )
    else:
      batch_size, seq_len = max_utils.get_batch_seq_len_for_mode(cfg, model_mode)
      self.attention = Qwen4GatedDeltaNet(
          config=cfg,
          inputs_shape=(batch_size, seq_len, int(cfg.emb_dim)),
          mesh=mesh,
          dtype=cfg.dtype,
          model_mode=model_mode,
          quant=quant,
          rngs=rngs,
      )

    self.mlp_hyper_connection = Qwen4HyperConnection(
        config=cfg,
        mesh=mesh,
        use_combine=True,
        quant=quant,
        rngs=rngs,
    )
    self.mlp = Qwen4SparseMoeBlock(config=cfg, mesh=mesh, quant=quant, rngs=rngs)

  def _shard_streams(self, x: Array) -> Array:
    return maybe_shard_with_logical(
        x,
        self.stream_axis_names,
        mesh=self.mesh,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
    )

  def __call__(
      self,
      inputs: Array,
      decoder_segment_ids: Array | None,
      decoder_positions: Array | None,
      deterministic: bool,
      model_mode: str,
      previous_chunk: Any = None,
      slot: int | None = None,
      kv_cache: Any = None,
      attention_metadata: Any = None,
      decoder_input_tokens: Array | None = None,
      forced_routed_experts: Array | None = None,
      forced_selected_blocks: Array | None = None,
  ) -> tuple[Array, Any]:
    if isinstance(inputs, tuple):
      inputs = inputs[0]
    if inputs.ndim == 3:
      # Auto-expand [B, S, D] -> [B, S, hc_count, D] when invoked directly in unit tests.
      streams = jnp.broadcast_to(
          inputs[:, :, None, :], (inputs.shape[0], inputs.shape[1], int(self.config.hc_count), inputs.shape[2])
      )
    else:
      streams = inputs

    streams = checkpoint_name(self._shard_streams(streams), "decoder_layer_input")

    if self.ple is not None:
      if decoder_input_tokens is None:
        raise ValueError("Qwen4DecoderLayer with PLE requires decoder_input_tokens.")
      streams = streams + self.ple(
          streams,
          decoder_input_tokens,
          decoder_segment_ids=decoder_segment_ids,
          model_mode=model_mode,
      )
      streams = self._shard_streams(streams)

    attn_in, attn_inj = self.attn_hyper_connection.prepare(streams)
    assert attn_inj is not None
    if self.is_full_attention_layer:
      attn_out, new_kv_cache = self.self_attention(
          attn_in,
          decoder_segment_ids=decoder_segment_ids,
          decoder_positions=decoder_positions,
          deterministic=deterministic,
          model_mode=model_mode,
          previous_chunk=previous_chunk,
          slot=slot,
          kv_cache=kv_cache,
          attention_metadata=attention_metadata,
          out_sharding=self.out_sharding,
          forced_selected_blocks=forced_selected_blocks,
      )
    else:
      attn_out, new_kv_cache = self.attention(
          attn_in,
          model_mode=model_mode,
          kv_cache=kv_cache,
          decoder_segment_ids=decoder_segment_ids,
          attention_metadata=attention_metadata,
          out_sharding=self.out_sharding,
      )
    streams = self._shard_streams(self.attn_hyper_connection.combine(streams, attn_out, attn_inj))

    mlp_in, mlp_inj = self.mlp_hyper_connection.prepare(streams)
    assert mlp_inj is not None
    mlp_out, load_balance_loss = self.mlp(
        mlp_in,
        deterministic=deterministic,
        forced_routed_experts=forced_routed_experts,
        intermediate_sharding=self.mlp_intermediate_sharding,
        out_sharding=self.out_sharding,
        token_mask=moe.routing_token_mask(self.config, decoder_segment_ids, model_mode),
    )
    if model_mode == MODEL_MODE_TRAIN and self.config.load_balance_loss_weight > 0.0 and load_balance_loss is not None:
      self.moe_lb_loss = nnx.Intermediate(load_balance_loss)

    streams = self._shard_streams(self.mlp_hyper_connection.combine(streams, mlp_out, mlp_inj))
    return streams, new_kv_cache


class Qwen4ScannableBlock(nnx.Module):
  """Scannable 4-layer cycle block: nested scan over 3 GDN `local_layers` + trip-count-1 `global_layer` QSA."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      model_mode: str,
      quant: None | Quant = None,
      *,
      num_of_layers: int | None = None,
      remat_policy_fn: Any | None = None,
      apply_internal_remat: bool = False,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.quant = quant
    self.remat_policy_fn = remat_policy_fn
    self.apply_internal_remat = apply_internal_remat

    cycle = int(config.inhomogeneous_layer_cycle_interval)
    self.num_of_layers = cycle if num_of_layers is None else int(num_of_layers)
    if self.num_of_layers != cycle:
      raise ValueError(f"Qwen4ScannableBlock expects num_of_layers == {cycle}, got {self.num_of_layers}.")
    self.num_local = cycle - 1
    self.num_global = 1

    self.local_layers = nnx_scan.create_scanned_layers(
        lambda layer_rngs: Qwen4DecoderLayer(
            config=config,
            mesh=mesh,
            model_mode=model_mode,
            layer_idx=0,
            quant=quant,
            is_full_attention_layer=False,
            has_ple=False,
            rngs=layer_rngs,
        ),
        length=self.num_local,
        param_scan_axis=config.param_scan_axis,
        metadata_axis_name="local_layers",
        rngs=rngs,
    )
    self.global_layer = Qwen4DecoderLayer(
        config=config,
        mesh=mesh,
        model_mode=model_mode,
        layer_idx=cycle - 1,
        quant=quant,
        is_full_attention_layer=True,
        has_ple=False,
        rngs=rngs,
    )

    self.stream_axis_names = ("activation_batch", "activation_norm_length", "mhc", "activation_embed")

  @property
  def _remat_enabled(self) -> bool:
    override = getattr(self, "remat_policy_override", None)
    remat_policy = self.config.remat_policy if override is None else override
    return self.apply_internal_remat and bool(remat_policy) and remat_policy != "none"

  def _run_layer(
      self,
      layer: Qwen4DecoderLayer,
      y: Array,
      layer_kwargs: dict[str, Any],
      *,
      forced_routed_experts: Array | None = None,
      forced_selected_blocks: Array | None = None,
  ) -> Array:
    out = layer(
        y,
        **layer_kwargs,
        forced_routed_experts=forced_routed_experts,
        forced_selected_blocks=forced_selected_blocks,
    )
    return out[0] if isinstance(out, tuple) else out

  def _scan_local_layers(
      self,
      y: Array,
      layer_kwargs: dict[str, Any],
      forced_routed_experts: Array | None = None,
  ) -> Array:
    remat = self._remat_enabled
    override = getattr(self, "remat_policy_override", None)
    local_remat_policy = (
        self.remat_policy_fn if override is None else getattr(self, "remat_policy_fn_override", None)
    )
    if forced_routed_experts is None:

      def apply_fn(layer, carry):
        return self._run_layer(layer, carry, layer_kwargs)

    else:

      def apply_fn(layer, carry, routing):
        return self._run_layer(layer, carry, layer_kwargs, forced_routed_experts=routing)

    return nnx_scan.apply_scanned_layers(
        self.local_layers,
        y,
        length=self.num_local,
        param_scan_axis=self.config.param_scan_axis,
        apply_fn=apply_fn,
        xs=forced_routed_experts,
        remat=remat,
        remat_policy=local_remat_policy if remat else None,
        prevent_cse=maxtext_utils.should_prevent_cse_in_remat(self.config) if remat else True,
    )

  def _scan_global_layer(
      self,
      y: Array,
      layer_kwargs: dict[str, Any],
      forced_routed_experts: Array | None = None,
      forced_selected_blocks: Array | None = None,
  ) -> Array:
    cfg = self.config
    graphdef_g, params_g, intermediate_g, other_g = nnx.split(self.global_layer, nnx.Param, nnx.Intermediate, ...)
    params_xs = jax.tree.map(lambda x: x[None], params_g)
    intermediate_xs = jax.tree.map(lambda x: x[None], intermediate_g)
    carried_param_paths = {path for path, _ in nnx.to_flat_state(params_g)}

    def run_global_layer(carry, xs):
      hidden_states, other = carry
      params_slice, intermediate_slice = xs
      layer = nnx.merge(graphdef_g, params_slice, intermediate_slice, other)
      new_hidden_states = self._run_layer(
          layer,
          hidden_states,
          layer_kwargs,
          forced_routed_experts=forced_routed_experts,
          forced_selected_blocks=forced_selected_blocks,
      )
      _, new_params, new_intermediate, new_other = nnx.split(layer, nnx.Param, nnx.Intermediate, ...)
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
      run_global_layer = jax.checkpoint(
          run_global_layer,
          policy=global_remat_policy,
          prevent_cse=maxtext_utils.should_prevent_cse_in_remat(cfg),
      )

    with xla_metadata.set_xla_metadata(**{"skip-simplify-while-loops_trip-count-one": "true"}):
      (y, final_other), (stacked_intermediate, stacked_created_params) = jax.lax.scan(
          run_global_layer,
          (y, other_g),
          (params_xs, intermediate_xs),
          length=1,
      )

    intermediate_state = jax.tree.map(lambda x: x[0], stacked_intermediate)
    created_params = jax.tree.map(lambda x: x[0], stacked_created_params)
    nnx.update(self.global_layer, final_other, intermediate_state, created_params)
    return y

  def __call__(
      self,
      carry: Array,
      decoder_segment_ids: Array | None = None,
      decoder_positions: Array | None = None,
      deterministic: bool = False,
      model_mode: str = MODEL_MODE_TRAIN,
      previous_chunk: Any = None,
      slot: int | None = None,
      kv_cache: Any = None,
      attention_metadata: Any = None,
      forced_routed_experts: Array | None = None,
      forced_selected_blocks: Array | None = None,
  ) -> tuple[Array, None]:
    del kv_cache
    y = maybe_shard_with_logical(
        carry,
        self.stream_axis_names,
        mesh=self.mesh,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
    )
    layer_kwargs = {
        "decoder_segment_ids": decoder_segment_ids,
        "decoder_positions": decoder_positions,
        "deterministic": deterministic,
        "model_mode": model_mode,
        "previous_chunk": previous_chunk,
        "slot": slot,
        "attention_metadata": attention_metadata,
    }
    if forced_routed_experts is not None and forced_routed_experts.shape[0] != self.num_of_layers:
      raise ValueError(
          f"forced_routed_experts leading dim must equal {self.num_of_layers}, got {forced_routed_experts.shape}."
      )
    local_routing = None if forced_routed_experts is None else forced_routed_experts[: self.num_local]
    global_routing = None if forced_routed_experts is None else forced_routed_experts[self.num_local]
    y = self._scan_local_layers(y, layer_kwargs, local_routing)
    y = self._scan_global_layer(y, layer_kwargs, global_routing, forced_selected_blocks)
    return y, None
