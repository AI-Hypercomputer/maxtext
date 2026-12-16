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

"""Kimi-K3 in m3 format.

Kimi-K3 combines four architectural components in a single self-contained m3 model:

  * **Hybrid KDA / NoPE MLA attention.** Most layers use Kimi Delta Attention
    (KDA: 3 depthwise causal 1D convolutions, data-dependent channel-wise log
    decay, L2-normalized Q/K, chunked WY linear attention or Tokamax Mosaic KDA,
    and fp32 output-gated RMSNorm). Full-attention layers (`full_attn_layers`,
    every 4th layer plus the final layer in the 93L release) use NoPE
    Multi-Head Latent Attention (MLA with `lora_norm_epsilon=1e-6`, no rotary
    transform, plain `1 / sqrt(qk_head_dim)` softmax scale, and a per-head
    sigmoid output gate).
  * **Attention Residuals (AttnRes) highway.** Replaces the standard residual
    addition with learned fp32 softmax pooling over committed block residuals
    plus the running prefix sum (`attn_res_block_size` layers per block), plus
    a final `output_attn_res` pool before `decoder_norm`.
  * **Latent MoE with SiTU activations.** Layer 0 uses a dense SiTU MLP; all
    subsequent layers route tokens using the full hidden state (`float32` gate
    logits with sigmoid scores and an auxiliary-loss-free `RouterBias`) while
    executing the routed experts on a down-projected latent (`routed_expert_hidden_size`)
    through `maxtext.m3.core.moe.MoEExecutor`, followed by `routed_expert_norm`,
    up-projection, and always-active SiTU shared experts.
  * **Periodic cycle scanning.** Unrolled prefix layers, repeating
    `KimiK3CycleBlock` cycles (automatically collapsed into a single
    `ScannedKimiK3CycleBlock` by `maxtext.m3.infra.scan`), and unrolled suffix
    layers live in one `nnx.Sequential`, carrying a fixed-shape `KimiCarry`
    pytree (`hidden`, `AttnResBuffer`, `layer_idx`).
"""

from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Any, Optional

from flax import nnx
import jax
from jax import lax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from maxtext.common.common_types import Config
from maxtext.m3.core import kernels
from maxtext.m3.core import moe
from maxtext.m3.core.sharding import (
    DefaultSharding,
    MeshAxes,
    Sharding,
    TensorType,
    check_mesh,
    ordered_mesh_axes,
    param_metadata,
)
from maxtext.m3.models.kimi_k3.kimi_k3_config import KimiK3Config

# Mesh axes this model implements (`KimiK3Config.supported_mesh_axes()`), checked against an ambient mesh.
KIMI_K3_MESH_AXES = ordered_mesh_axes(KimiK3Config.kimi_k3().supported_mesh_axes())

# SiTU betas shipped by Kimi-K3 (HF `activation_situ_beta=4.0`, `activation_situ_linear_beta=25.0`).
KIMI_K3_SITU_BETA = 4.0
KIMI_K3_SITU_LINEAR_BETA = 25.0

# HF `KimiMLAAttention` builds `q_a_layernorm` / `kv_a_layernorm` with `eps=1e-6` rather than `rms_norm_eps=1e-5`.
_MLA_LORA_NORM_EPS = 1e-6

# The only chunk size supported by tokamax KDA backends.
_TOKAMAX_KDA_CHUNK_SIZE = 64


@dataclasses.dataclass(frozen=True)
class KimiK3Sharding(DefaultSharding):
  """Default rules plus MLA's low-rank latent axes.

  In MLA up-projections (`wq_b`, `wkv_b`), the latent dimension takes the place
  of `embed` and shards over FSDP; in down-projections (`wq_a`, `wkv_a`), `embed`
  already carries FSDP and the latent dimension stays replicated.
  """

  def map_axis(self, axis: str, tensor_name: str, tensor_type: TensorType) -> MeshAxes:
    if axis in ("q_lora", "kv_lora"):
      return super().map_axis("embed", tensor_name, tensor_type)
    if axis in ("q_lora_up_proj", "kv_lora_up_proj"):
      return None
    return super().map_axis(axis, tensor_name, tensor_type)


class RouterBias(nnx.Variable):  # pylint: disable=abstract-method
  """Per-expert routing bias for auxiliary-loss-free load balancing.

  Deliberately not an `nnx.Param`: it steers top-k expert selection without
  receiving optimizer gradients.
  """


def unsupported_settings(config: Config) -> dict[str, Any]:
  """Kimi-K3 settings this m3 model does not implement, as `{field: value}`."""
  unsupported: dict[str, Any] = {}
  if config.logits_via_embedding:
    unsupported["logits_via_embedding"] = config.logits_via_embedding
  if config.load_balance_loss_weight > 0:
    unsupported["load_balance_loss_weight"] = config.load_balance_loss_weight
  if config.routed_bias_update_rate > 0:
    unsupported["routed_bias_update_rate"] = config.routed_bias_update_rate
  if config.mtp_num_layers > 0:
    unsupported["mtp_num_layers"] = config.mtp_num_layers
  if config.use_indexer:
    unsupported["use_indexer"] = config.use_indexer
  if config.mhc_expansion_rate > 1:
    unsupported["mhc_expansion_rate"] = config.mhc_expansion_rate
  if config.mlp_activations_limit > 0:
    unsupported["mlp_activations_limit"] = config.mlp_activations_limit
  if config.engram_layers:
    unsupported["engram_layers"] = config.engram_layers
  if config.enable_dropout and config.dropout_rate > 0:
    unsupported["dropout_rate"] = config.dropout_rate
  if config.routed_score_func != "sigmoid":
    unsupported["routed_score_func"] = config.routed_score_func
  if not config.routed_bias:
    unsupported["routed_bias"] = config.routed_bias
  if tuple(config.mlp_activations) != ("situ_gate", "situ_linear"):
    unsupported["mlp_activations"] = tuple(config.mlp_activations)
  return unsupported


def _norm_kwargs(
    config: Config,
    sharding: Sharding,
    name: str,
    rngs: nnx.Rngs,
    *,
    epsilon: Optional[float] = None,
    dtype: Any = None,
    param_dtype: Any = None,
    axes: Sequence[str | None] = ("norm",),
) -> dict[str, Any]:
  """Shared `nnx.RMSNorm` keyword arguments with resolved scale sharding metadata."""
  return {
      "epsilon": config.normalization_layer_epsilon if epsilon is None else epsilon,
      "dtype": config.dtype if dtype is None else dtype,
      "param_dtype": config.weight_dtype if param_dtype is None else param_dtype,
      "scale_metadata": param_metadata(sharding, name, axes),
      "rngs": rngs,
  }


def _resolve_moe_dims(config: Config) -> tuple[int, int, int, int]:
  """Returns `(routed_expert_hidden_size, moe_intermediate_size, num_shared_experts, shared_intermediate_size)`."""
  latent_dim = config.routed_expert_hidden_size
  if latent_dim <= 0:
    raise ValueError(f"Kimi-K3 requires routed_expert_hidden_size > 0; got {latent_dim}.")
  moe_intermediate = config.moe_intermediate_size if config.moe_intermediate_size is not None else config.moe_mlp_dim
  num_shared = config.num_shared_experts if config.num_shared_experts is not None else config.shared_experts
  shared_intermediate = (
      config.shared_intermediate_size if config.shared_intermediate_size is not None else moe_intermediate * num_shared
  )
  return latent_dim, moe_intermediate, num_shared, shared_intermediate


# ----------------------------------------------------------------------------
# SiTU Activation
# ----------------------------------------------------------------------------


def situ_and_mul(
    gate: jax.Array,
    up: jax.Array,
    *,
    gate_beta: float = KIMI_K3_SITU_BETA,
    linear_beta: float | None = KIMI_K3_SITU_LINEAR_BETA,
    dtype: Any = None,
) -> jax.Array:
  """Fused SiTU GLU: `(gate_beta * tanh(g / gate_beta) * sigmoid(g)) * (linear_beta * tanh(u / linear_beta))`.

  Both branches and their product are evaluated in float32 with a single cast to
  `dtype` at the end, matching legacy `linears.situ_and_mul` and HF `SituAndMul`.
  """
  g32 = gate.astype(jnp.float32)
  u32 = up.astype(jnp.float32)
  situ_a = gate_beta * jnp.tanh(g32 / gate_beta) * jax.nn.sigmoid(g32)
  if linear_beta is not None:
    u32 = linear_beta * jnp.tanh(u32 / linear_beta)
  return (situ_a * u32).astype(gate.dtype if dtype is None else dtype)


# ----------------------------------------------------------------------------
# Attention Residuals (AttnRes) highway primitives
# ----------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class AttnResBuffer:
  """Fixed-shape AttnRes highway state carried across decoder layers and scans."""

  blocks: jax.Array
  count: jax.Array
  pending: Optional[jax.Array] = None
  has_pending: Optional[jax.Array] = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class KimiCarry:
  """Single-argument carry pytree for `nnx.Sequential`, `RematSequential`, and `ScannedLayers`.

  Using a registered dataclass (rather than a `tuple` or `NamedTuple`) prevents
  `nnx.Sequential` / `RematSequential` from unpacking the carry into positional
  arguments between layers.
  """

  hidden: jax.Array
  attn_res: AttnResBuffer
  layer_idx: jax.Array


def attn_res_num_buffer_slots(num_decoder_layers: int, attn_res_block_size: int) -> int:
  """Static slot count for `AttnResBuffer` (one spare slot prevents out-of-range speculative writes)."""
  return math.ceil(num_decoder_layers / attn_res_block_size) + 1


def init_attn_res_buffer(prefix_sum: jax.Array, num_slots: int) -> AttnResBuffer:
  """Creates an empty static-shape `AttnResBuffer` matching `prefix_sum`."""
  shape = prefix_sum.shape[:-1] + (num_slots, prefix_sum.shape[-1])
  return AttnResBuffer(blocks=jnp.zeros(shape, prefix_sum.dtype), count=jnp.zeros((), jnp.int32))


def commit_attn_res_block(buffer: AttnResBuffer, prefix_sum: jax.Array, is_commit: Any) -> AttnResBuffer:
  """Appends `prefix_sum` into slot `count` (or `pending` inside a cycle) when `is_commit` is true."""
  if buffer.pending is not None:
    is_commit_arr = jnp.asarray(is_commit)
    return dataclasses.replace(
        buffer,
        pending=jnp.where(is_commit_arr, prefix_sum.astype(buffer.pending.dtype), buffer.pending),
        has_pending=jnp.logical_or(buffer.has_pending, is_commit_arr),
    )
  value = jnp.expand_dims(prefix_sum.astype(buffer.blocks.dtype), axis=-2)
  blocks = lax.dynamic_update_slice_in_dim(buffer.blocks, value, buffer.count, axis=-2)
  count = buffer.count + jnp.asarray(is_commit, jnp.int32)
  return AttnResBuffer(blocks=blocks, count=count)


def flush_attn_res_pending(buffer: AttnResBuffer) -> AttnResBuffer:
  """Flushes a cycle-local `pending` block into `blocks` and drops the pending slot."""
  if buffer.pending is None:
    return buffer
  return commit_attn_res_block(AttnResBuffer(buffer.blocks, buffer.count), buffer.pending, buffer.has_pending)


def apply_attn_res_masked(
    prefix_sum: jax.Array,
    block_buffer: jax.Array,
    num_committed: jax.Array,
    proj_weight: jax.Array,
    norm_weight: jax.Array,
    *,
    epsilon: float = 1e-5,
    pending: Optional[jax.Array] = None,
    has_pending: Optional[jax.Array] = None,
) -> jax.Array:
  """Static-shape fp32 softmax pooling over committed blocks, optional pending block, and `prefix_sum`."""
  num_slots = block_buffer.shape[-2]
  parts = [block_buffer]
  valid = [jnp.arange(num_slots) < num_committed]
  if pending is not None:
    parts.append(jnp.expand_dims(pending.astype(block_buffer.dtype), axis=-2))
    valid.append(jnp.reshape(jnp.asarray(has_pending, dtype=jnp.bool_), (1,)))
  parts.append(jnp.expand_dims(prefix_sum, axis=-2))
  valid.append(jnp.ones((1,), dtype=jnp.bool_))

  v = jnp.concatenate(parts, axis=-2)
  valid_mask = jnp.concatenate(valid)

  v_float = v.astype(jnp.float32)
  k = v_float * lax.rsqrt(jnp.mean(jnp.square(v_float), axis=-1, keepdims=True) + epsilon)
  score_weight = norm_weight.astype(jnp.float32) * proj_weight.astype(jnp.float32)[:, 0]
  scores = jnp.sum(k * score_weight, axis=-1)
  scores = jnp.where(valid_mask, scores, -jnp.inf)
  probs = jax.nn.softmax(scores, axis=-1)
  pooled = jnp.einsum("...k,...kd->...d", probs, v_float, precision=lax.Precision.HIGHEST)
  return pooled.astype(v.dtype)


# ----------------------------------------------------------------------------
# Kimi Delta Attention (KDA) linear attention
# ----------------------------------------------------------------------------


def _l2norm(x: jax.Array, *, eps: float = 1e-6) -> jax.Array:
  """L2 normalization along the last axis."""
  return x * lax.rsqrt(jnp.sum(lax.square(x), axis=-1, keepdims=True) + eps)


def kda_gate(
    g_raw: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    lower_bound: Optional[float],
) -> jax.Array:
  """Per-channel log-space KDA decay `g` in float32, matching legacy `attention_kda.kda_gate`."""
  num_heads, head_dim = g_raw.shape[-2:]
  x = g_raw.astype(jnp.float32) + dt_bias.astype(jnp.float32).reshape(num_heads, head_dim)
  rate = jnp.exp(a_log.astype(jnp.float32)).reshape(num_heads, 1)
  if lower_bound is not None:
    return lower_bound * jax.nn.sigmoid(rate * x)
  return -rate * jax.nn.softplus(x)


def _jax_chunk_kimi_delta_rule(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    *,
    chunk_size: int = 64,
    compute_dtype: Any = jnp.float32,
) -> jax.Array:
  """Pure-JAX chunked WY KDA recurrence (checkpointed per chunk, fp32 solve and state)."""
  initial_dtype = query.dtype
  b, seq_len, h, d = key.shape
  v_dim = value.shape[-1]
  prec = lax.Precision.HIGHEST
  f32 = jnp.float32

  query = query.astype(compute_dtype)
  key = key.astype(compute_dtype)
  value = value.astype(compute_dtype)
  g = g.astype(f32)
  beta = beta.astype(f32)

  pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
  if pad_len > 0:

    def pad_fn(x: jax.Array, val: float = 0.0) -> jax.Array:
      return jnp.pad(x, ((0, 0), (0, pad_len)) + ((0, 0),) * (x.ndim - 2), constant_values=val)

    query = pad_fn(query)
    key = pad_fn(key)
    value = pad_fn(value)
    g = pad_fn(g, val=0.0)
    beta = pad_fn(beta)

  total_len = query.shape[1]
  num_chunks = total_len // chunk_size

  def to_chunk_vec(x: jax.Array) -> jax.Array:
    return x.reshape(b, num_chunks, chunk_size, h, -1).transpose(1, 0, 3, 2, 4)

  def to_chunk_scl(x: jax.Array) -> jax.Array:
    return x.reshape(b, num_chunks, chunk_size, h).transpose(1, 0, 3, 2)

  xs = (
      to_chunk_vec(query),
      to_chunk_vec(key),
      to_chunk_vec(value),
      to_chunk_vec(g),
      to_chunk_scl(beta),
  )

  h_init = jnp.zeros((b, h, d, v_dim), dtype=f32)
  identity = jnp.eye(chunk_size, dtype=f32)
  strict_mask_b = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=-1)[None, None, :, :, None]
  causal_mask_b = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=0)[None, None, :, :, None]

  def masked_exp_diff(g_cumsum_i: jax.Array, mask_b: jax.Array) -> jax.Array:
    g_diff = g_cumsum_i[:, :, :, None, :] - g_cumsum_i[:, :, None, :, :]
    return jnp.where(mask_b, jnp.exp(jnp.where(mask_b, g_diff, 0.0)), 0.0)

  @jax.checkpoint
  def scan_body(h_prev: jax.Array, args: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
    q_i, k_i, v_i, g_i, beta_i = args
    g_cumsum = jnp.cumsum(g_i, axis=2)

    exp_g_diff = masked_exp_diff(g_cumsum, strict_mask_b)
    kk = k_i[:, :, :, None, :] * k_i[:, :, None, :, :]
    s_mat = beta_i[..., None] * jnp.sum(kk * exp_g_diff, axis=-1)

    identity_broadcasted = jnp.broadcast_to(identity, s_mat.shape)
    a_mat = jax.scipy.linalg.solve_triangular(identity + s_mat, identity_broadcasted, lower=True, unit_diagonal=True)

    v_beta = beta_i[..., None] * v_i
    u_i = jnp.matmul(a_mat, v_beta, precision=prec)
    k_beta_decay = beta_i[..., None] * k_i * jnp.exp(g_cumsum)
    w_i = jnp.matmul(a_mat, k_beta_decay, precision=prec)

    v_prime_carry = jnp.matmul(w_i, h_prev, precision=prec)
    v_new = u_i - v_prime_carry

    q_decay_i = q_i * jnp.exp(g_cumsum)
    attn_inter = jnp.matmul(q_decay_i, h_prev, precision=prec)

    exp_g_diff_i = masked_exp_diff(g_cumsum, causal_mask_b)
    qk = q_i[:, :, :, None, :] * k_i[:, :, None, :, :]
    attn_intra = jnp.sum(qk * exp_g_diff_i, axis=-1)

    o_i = attn_inter + jnp.matmul(attn_intra, v_new, precision=prec)

    g_last = g_cumsum[..., -1, :]
    h_decayed = jnp.exp(g_last[..., :, None]) * h_prev
    k_end = k_i * jnp.exp(g_last[..., None, :] - g_cumsum)
    h_new = h_decayed + jnp.matmul(k_end.swapaxes(-1, -2), v_new, precision=prec)
    return h_new, o_i

  _, o_chunks = lax.scan(scan_body, h_init, xs)
  o = o_chunks.transpose(1, 0, 3, 2, 4).reshape(b, total_len, h, v_dim)
  if pad_len > 0:
    o = o[:, :seq_len, :, :]
  return o.astype(initial_dtype)


def _disable_tokamax_kda_input_checks() -> None:
  """Disables tokamax KDA's effectful debug checkify beta validation (process-wide, idempotent)."""
  from tokamax._src.ops.kda import base as tokamax_kda_base  # pylint: disable=import-outside-toplevel

  if not hasattr(tokamax_kda_base, "_validate_beta"):
    raise RuntimeError(
        "tokamax KDA no longer defines `_src.ops.kda.base._validate_beta`; set kda_tokamax_remat_safe=False."
    )
  if not getattr(tokamax_kda_base, "_maxtext_input_checks_disabled", False):
    tokamax_kda_base._validate_beta = lambda beta: None  # pylint: disable=protected-access
    tokamax_kda_base._maxtext_input_checks_disabled = True  # pylint: disable=protected-access


def _tokamax_kimi_delta_rule(  # pylint: disable=too-many-positional-arguments
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    g_raw: jax.Array,
    beta: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    *,
    lower_bound: float,
    implementation: str = "auto",
    segment_ids: Optional[jax.Array] = None,
    max_num_segments: Optional[int] = None,
    disable_input_checks: bool = False,
) -> jax.Array:
  """Tokamax KDA chunked core in `[B, T, H, D]` layout."""
  try:
    from tokamax import ops as tokamax_ops  # pylint: disable=import-outside-toplevel

    kimi_delta_attention = tokamax_ops.kimi_delta_attention
  except (ImportError, AttributeError) as e:
    raise ImportError(
        "kda_kernel='tokamax' requires tokamax with `tokamax.ops.kimi_delta_attention` (tokamax>=0.0.17)."
    ) from e

  if disable_input_checks:
    _disable_tokamax_kda_input_checks()
  if lower_bound is None:
    raise ValueError("kda_kernel='tokamax' requires kda_gate_lower_bound.")

  seq_len = query.shape[1]
  if segment_ids is None and seq_len % _TOKAMAX_KDA_CHUNK_SIZE:
    segment_ids = jnp.ones(query.shape[:2], dtype=jnp.int32)
    max_num_segments = 1

  def head_first(x: jax.Array) -> jax.Array:
    return jnp.moveaxis(x, 2, 0)

  def _call_tokamax(impl: Any) -> tuple[jax.Array, Any]:
    return kimi_delta_attention(
        head_first(query),
        head_first(key),
        head_first(value),
        head_first(g_raw),
        head_first(beta),
        a_log=a_log,
        delta_time_bias=dt_bias,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm=True,
        use_gate_in_kernel=True,
        segment_ids=segment_ids,
        lower_bound=lower_bound,
        max_num_segments=max_num_segments,
        implementation=impl,
    )

  if implementation == "auto":
    try:
      out, _ = _call_tokamax(("mosaic", "xla_chunked"))
    except ValueError as e:
      if "Unknown implementation" not in str(e):
        raise
      out, _ = _call_tokamax(("xla_chunked",))
  else:
    out, _ = _call_tokamax(implementation)
  return jnp.moveaxis(out, 0, 2).astype(value.dtype)


class KimiK3ShortConv1d(nnx.Module):
  """1D causal depthwise short convolution in float32 with SiLU activation."""

  def __init__(
      self,
      hidden_size: int,
      kernel_size: int = 4,
      *,
      dtype: Any = jnp.float32,
      sharding: Sharding,
      name: str,
      rngs: nnx.Rngs,
  ):
    self.hidden_size = hidden_size
    self.kernel_size = kernel_size
    self.dtype = dtype
    # Released Kimi-K3 stores short-conv weights in float32, shape `[kernel_size, 1, hidden_size]`.
    self.kernel = nnx.Param(
        nnx.initializers.lecun_normal()(rngs.params(), (kernel_size, 1, hidden_size), jnp.float32),
        **param_metadata(sharding, name, (None, None, "heads")),
    )

  def __call__(self, x: jax.Array, valid_mask: Optional[jax.Array] = None) -> jax.Array:
    _, _, c = x.shape
    f32 = jnp.float32
    kernel = self.kernel[...].astype(f32)
    x_f32 = x.astype(f32)
    if valid_mask is not None:
      x_f32 = jnp.where(valid_mask[..., None], x_f32, 0.0)
    x_cat = jnp.pad(x_f32, ((0, 0), (self.kernel_size - 1, 0), (0, 0)))
    out = lax.conv_general_dilated(
        lhs=x_cat,
        rhs=kernel,
        window_strides=(1,),
        padding="VALID",
        dimension_numbers=("NWC", "WIO", "NWC"),
        feature_group_count=c,
    )
    return jax.nn.silu(out).astype(self.dtype)


class KimiK3DeltaAttention(nnx.Module):
  """Kimi Delta Attention (KDA) linear attention module."""

  def __init__(self, config: Config, mesh: Optional[Mesh] = None, *, rngs: nnx.Rngs, sharding: Sharding):
    self.config = config
    self.mesh = mesh
    self.sharding = sharding
    s = sharding

    self.hidden_size = config.emb_dim
    self.num_heads = config.num_query_heads
    self.head_dim = config.head_dim
    self.projection_size = self.num_heads * self.head_dim
    self.conv_size = config.short_conv_kernel_size
    self.chunk_size = config.kda_chunk_size
    self.gate_lower_bound = config.kda_gate_lower_bound
    self.compute_dtype = jnp.dtype(config.kda_compute_dtype)
    self.dtype = config.dtype
    self.kda_kernel = config.kda_kernel
    self.kda_tokamax_implementation = config.kda_tokamax_implementation
    self.kda_max_num_segments = config.kda_max_num_segments
    self.kda_tokamax_remat_safe = config.kda_tokamax_remat_safe

    init = nnx.initializers.variance_scaling(config.dense_init_scale, "fan_in", "truncated_normal")
    linear_kw = {
        "use_bias": False,
        "dtype": config.dtype,
        "param_dtype": config.weight_dtype,
        "kernel_init": init,
        "rngs": rngs,
    }

    self.q_proj = nnx.Linear(
        self.hidden_size,
        self.projection_size,
        kernel_metadata=param_metadata(s, "q_proj", ("embed", "heads")),
        **linear_kw,
    )
    self.k_proj = nnx.Linear(
        self.hidden_size,
        self.projection_size,
        kernel_metadata=param_metadata(s, "k_proj", ("embed", "heads")),
        **linear_kw,
    )
    self.v_proj = nnx.Linear(
        self.hidden_size,
        self.projection_size,
        kernel_metadata=param_metadata(s, "v_proj", ("embed", "heads")),
        **linear_kw,
    )

    self.q_conv1d = KimiK3ShortConv1d(
        self.projection_size, self.conv_size, dtype=config.dtype, sharding=s, name="q_conv1d", rngs=rngs
    )
    self.k_conv1d = KimiK3ShortConv1d(
        self.projection_size, self.conv_size, dtype=config.dtype, sharding=s, name="k_conv1d", rngs=rngs
    )
    self.v_conv1d = KimiK3ShortConv1d(
        self.projection_size, self.conv_size, dtype=config.dtype, sharding=s, name="v_conv1d", rngs=rngs
    )

    self.f_a_proj = nnx.Linear(
        self.hidden_size,
        self.head_dim,
        kernel_metadata=param_metadata(s, "f_a_proj", ("embed", None)),
        **linear_kw,
    )
    self.f_b_proj = nnx.Linear(
        self.head_dim,
        self.projection_size,
        kernel_metadata=param_metadata(s, "f_b_proj", (None, "heads")),
        **linear_kw,
    )

    a_log_val = jnp.log(jax.random.uniform(rngs.params(), (self.num_heads,), minval=1.0, maxval=16.0, dtype=jnp.float32))
    dt_bias_val = jax.random.uniform(rngs.params(), (self.projection_size,), minval=-1.0, maxval=1.0, dtype=jnp.float32)
    self.A_log = nnx.Param(a_log_val, **param_metadata(s, "A_log", ("heads",)))
    self.dt_bias = nnx.Param(dt_bias_val, **param_metadata(s, "dt_bias", ("heads",)))

    self.b_proj = nnx.Linear(
        self.hidden_size,
        self.num_heads,
        kernel_metadata=param_metadata(s, "b_proj", ("embed", "heads")),
        **linear_kw,
    )
    self.g_proj = nnx.Linear(
        self.hidden_size,
        self.projection_size,
        kernel_metadata=param_metadata(s, "g_proj", ("embed", "heads")),
        **linear_kw,
    )
    # Output norm + sigmoid gate run in float32 (matching fla's FusedRMSNormGated and released checkpoints).
    self.o_norm = nnx.RMSNorm(
        self.head_dim,
        **_norm_kwargs(
            config,
            s,
            "o_norm",
            rngs,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            axes=(None,),
        ),
    )
    self.out = nnx.Linear(
        self.projection_size,
        self.hidden_size,
        kernel_metadata=param_metadata(s, "out", ("heads", "embed")),
        **linear_kw,
    )

  def _tokamax_core(
      self,
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      g_raw: jax.Array,
      beta: jax.Array,
      *,
      segment_ids: Optional[jax.Array],
  ) -> jax.Array:
    """Runs `tokamax.ops.kimi_delta_attention` inside a batch x head `shard_map` when a mesh is active."""
    a_log = self.A_log[...]
    dt_bias = self.dt_bias[...].reshape(self.num_heads, self.head_dim)
    max_num_segments = self.kda_max_num_segments if segment_ids is not None else None

    def core(q_l, k_l, v_l, g_l, beta_l, a_log_l, dt_bias_l, seg_l):  # pylint: disable=too-many-positional-arguments
      return _tokamax_kimi_delta_rule(
          q_l,
          k_l,
          v_l,
          g_l,
          beta_l,
          a_log_l,
          dt_bias_l.reshape(-1),
          lower_bound=self.gate_lower_bound,
          implementation=self.kda_tokamax_implementation,
          segment_ids=seg_l,
          max_num_segments=max_num_segments,
          disable_input_checks=self.kda_tokamax_remat_safe,
      )

    ambient = jax.sharding.get_abstract_mesh()
    active_mesh = self.mesh if self.mesh is not None else (None if ambient.empty else kernels.mesh_in_scope())
    if active_mesh is None:
      return core(q, k, v, g_raw, beta, a_log, dt_bias, segment_ids)

    raw_spec = self.sharding("kda_act", ("batch", None, "heads", None), TensorType.ACTIVATION)
    batch_ax = kernels.resolve_mesh_axes(active_mesh, raw_spec[0])
    head_ax = kernels.resolve_mesh_axes(active_mesh, raw_spec[2])
    if q.shape[0] % kernels.mesh_axis_size(active_mesh, batch_ax) != 0:
      batch_ax = None
    if q.shape[2] % kernels.mesh_axis_size(active_mesh, head_ax) != 0:
      head_ax = None

    act_spec = P(batch_ax, None, head_ax, None)
    beta_spec = P(batch_ax, None, head_ax)
    head_spec = P(head_ax)
    head_ch_spec = P(head_ax, None)
    seg_spec = P(batch_ax, None)

    operands = (q, k, v, g_raw, beta, a_log, dt_bias, segment_ids)
    in_specs = (act_spec, act_spec, act_spec, act_spec, beta_spec, head_spec, head_ch_spec, seg_spec)
    present = [x is not None for x in operands]

    @functools.partial(
        jax.shard_map,
        mesh=active_mesh,
        in_specs=tuple(sp for sp, p in zip(in_specs, present) if p),
        out_specs=act_spec,
        check_vma=False,
    )
    def sharded_core(*args):
      it = iter(args)
      full = [next(it) if p else None for p in present]
      return core(*full)

    return sharded_core(*(x for x in operands if x is not None))

  def __call__(
      self,
      hidden_states: jax.Array,
      decoder_segment_ids: Optional[jax.Array] = None,
  ) -> jax.Array:
    s = self.sharding
    hidden_states = s.constrain(hidden_states, "kda_in", ("batch", "length", "embed"))
    b, seq_len, _ = hidden_states.shape
    valid_mask = None if decoder_segment_ids is None else decoder_segment_ids != 0

    q_proj_states = checkpoint_name(self.q_proj(hidden_states), "query_proj")
    k_proj_states = checkpoint_name(self.k_proj(hidden_states), "key_proj")
    v_proj_states = checkpoint_name(self.v_proj(hidden_states), "value_proj")

    q_conv = self.q_conv1d(q_proj_states, valid_mask=valid_mask)
    k_conv = self.k_conv1d(k_proj_states, valid_mask=valid_mask)
    v_conv = self.v_conv1d(v_proj_states, valid_mask=valid_mask)

    g_raw = self.f_b_proj(self.f_a_proj(hidden_states)).reshape(b, seq_len, self.num_heads, self.head_dim)
    beta = jax.nn.sigmoid(self.b_proj(hidden_states).astype(jnp.float32))
    if valid_mask is not None:
      beta = jnp.where(valid_mask[:, :, None], beta, 0.0)

    q = q_conv.reshape(b, seq_len, self.num_heads, self.head_dim)
    k = k_conv.reshape(b, seq_len, self.num_heads, self.head_dim)
    v = v_conv.reshape(b, seq_len, self.num_heads, self.head_dim)

    if self.kda_kernel == "tokamax":
      segment_ids = (
          decoder_segment_ids.astype(jnp.int32)
          if self.kda_max_num_segments > 0 and decoder_segment_ids is not None
          else None
      )
      g_raw_f32 = g_raw.astype(jnp.float32)
      if valid_mask is not None:
        g_raw_f32 = jnp.where(valid_mask[:, :, None, None], g_raw_f32, -1e30)
      o = self._tokamax_core(
          q.astype(self.compute_dtype),
          k.astype(self.compute_dtype),
          v.astype(self.compute_dtype),
          g_raw_f32,
          beta,
          segment_ids=segment_ids,
      )
    else:
      g = kda_gate(g_raw, self.A_log[...], self.dt_bias[...], self.gate_lower_bound)
      if valid_mask is not None:
        g = jnp.where(valid_mask[:, :, None, None], g, 0.0)
      scale = 1.0 / math.sqrt(self.head_dim)
      q = (_l2norm(q.astype(jnp.float32), eps=1e-6) * scale).astype(self.compute_dtype)
      k = _l2norm(k.astype(jnp.float32), eps=1e-6).astype(self.compute_dtype)
      o = _jax_chunk_kimi_delta_rule(
          q,
          k,
          v,
          g,
          beta,
          chunk_size=self.chunk_size,
          compute_dtype=self.compute_dtype,
      )

    o = o.astype(v.dtype)
    o = s.constrain(o, "attention_out", ("batch", "length", "heads", "head_dim"))
    o = checkpoint_name(o, "attention_out")

    g_out = self.g_proj(hidden_states).reshape(b, seq_len, self.num_heads, self.head_dim)
    o_normed = self.o_norm(o)
    o_gated = (o_normed * jax.nn.sigmoid(g_out.astype(jnp.float32))).astype(self.dtype)
    o_flat = o_gated.reshape(b, seq_len, self.projection_size)
    return checkpoint_name(self.out(o_flat), "out_proj")


# ----------------------------------------------------------------------------
# Multi-Head Latent Attention (NoPE MLA with per-head output gate)
# ----------------------------------------------------------------------------


class KimiK3MLAAttention(nnx.Module):
  """NoPE Multi-Head Latent Attention with per-head sigmoid output gate."""

  def __init__(self, config: Config, mesh: Optional[Mesh] = None, *, rngs: nnx.Rngs, sharding: Sharding):
    self.config = config
    self.sharding = sharding
    s = sharding

    self.attention_kernel = kernels.attention_from_config(config, s, mesh=mesh)
    self.num_heads = config.num_query_heads
    self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    # Kimi-K3 MLA is NoPE: plain 1/sqrt(qk_head_dim) softmax scale (no YaRN mscale).
    self.softmax_scale = self.qk_head_dim**-0.5

    linear_kw = {"use_bias": False, "dtype": config.dtype, "param_dtype": config.weight_dtype, "rngs": rngs}
    einsum_kw = {"bias_shape": None, "dtype": config.dtype, "param_dtype": config.weight_dtype, "rngs": rngs}
    emb, heads = config.emb_dim, self.num_heads

    if config.q_lora_rank == 0:
      self.query = nnx.Einsum(
          "...e,ehd->...hd",
          (emb, heads, self.qk_head_dim),
          kernel_metadata=param_metadata(s, "query", ("embed", "heads", "head_dim")),
          **einsum_kw,
      )
    else:
      self.wq_a = nnx.Linear(
          emb,
          config.q_lora_rank,
          kernel_metadata=param_metadata(s, "wq_a", ("embed", "q_lora_up_proj")),
          **linear_kw,
      )
      self.q_norm = nnx.RMSNorm(config.q_lora_rank, **_norm_kwargs(config, s, "q_norm", rngs, epsilon=_MLA_LORA_NORM_EPS))
      self.wq_b = nnx.Einsum(
          "...r,rhd->...hd",
          (config.q_lora_rank, heads, self.qk_head_dim),
          kernel_metadata=param_metadata(s, "wq_b", ("q_lora", "heads", "head_dim")),
          **einsum_kw,
      )

    self.wkv_a = nnx.Linear(
        emb,
        config.kv_lora_rank + config.qk_rope_head_dim,
        kernel_metadata=param_metadata(s, "wkv_a", ("embed", "kv_lora_up_proj")),
        **linear_kw,
    )
    self.kv_norm = nnx.RMSNorm(
        config.kv_lora_rank, **_norm_kwargs(config, s, "kv_norm", rngs, epsilon=_MLA_LORA_NORM_EPS)
    )
    self.wkv_b = nnx.Einsum(
        "...r,rhd->...hd",
        (config.kv_lora_rank, heads, config.qk_nope_head_dim + config.v_head_dim),
        kernel_metadata=param_metadata(s, "wkv_b", ("kv_lora", "heads", "head_dim")),
        **einsum_kw,
    )
    self.g_proj = nnx.Einsum(
        "...e,ehd->...hd",
        (emb, heads, config.v_head_dim),
        kernel_metadata=param_metadata(s, "g_proj", ("embed", "heads", "head_dim")),
        **einsum_kw,
    )
    self.out = nnx.Einsum(
        "...hd,hde->...e",
        (heads, config.v_head_dim, emb),
        kernel_metadata=param_metadata(s, "out", ("heads", "head_dim", "embed")),
        **einsum_kw,
    )

  def _query(self, x: jax.Array) -> jax.Array:
    """Computes low-rank NoPE queries with plain `1 / sqrt(qk_head_dim)` scaling folded in."""
    cfg = self.config
    if cfg.q_lora_rank == 0:
      q = self.query(x)
    else:
      latent = checkpoint_name(self.wq_a(x), "query_wa_proj")
      latent = checkpoint_name(self.q_norm(latent), "mla_q")
      q = self.wq_b(latent)
    q = self.sharding.constrain(q, "query", ("batch", "length", "heads", "head_dim"))
    # NoPE: no rotation on the rope slice; fold plain softmax_scale into Q.
    return (q * self.softmax_scale).astype(q.dtype)

  def _key_value(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    cfg = self.config
    latent = checkpoint_name(self.wkv_a(x), "kv_wa_proj")
    latent, k_pe = jnp.split(latent, [cfg.kv_lora_rank], axis=-1)
    latent = checkpoint_name(self.kv_norm(latent), "mla_kv")
    kv = self.sharding.constrain(self.wkv_b(latent), "key_value", ("batch", "length", "heads", "head_dim"))
    k_nope, value = jnp.split(kv, [cfg.qk_nope_head_dim], axis=-1)
    # Shared unrotated PE slice broadcast across heads.
    k_pe_b = jnp.broadcast_to(k_pe[:, :, None, :], k_nope.shape[:-1] + (cfg.qk_rope_head_dim,))
    return jnp.concatenate([k_nope, k_pe_b], axis=-1), value

  def __call__(
      self,
      inputs: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
  ) -> jax.Array:
    s = self.sharding
    is_default_positions = decoder_positions is None
    inputs = s.constrain(inputs, "attn_in", ("batch", "length", "embed"))
    query = checkpoint_name(self._query(inputs), "query_proj")
    key, value = self._key_value(inputs)
    key = checkpoint_name(key, "key_proj")
    value = checkpoint_name(value, "value_proj")

    use_mask_positions = not is_default_positions and decoder_segment_ids is not None
    out = self.attention_kernel(
        query,
        key,
        value,
        segment_ids=decoder_segment_ids,
        positions=decoder_positions if use_mask_positions else None,
    )
    out = s.constrain(out.astype(self.config.dtype), "attention_out", ("batch", "length", "heads", "head_dim"))
    out = checkpoint_name(out, "attention_out")

    # Output gate sigmoid is computed in activation dtype (matching legacy MLA and HF reference).
    g = jax.nn.sigmoid(self.g_proj(inputs))
    g = s.constrain(g, "attention_gate", ("batch", "length", "heads", "head_dim"))
    g = checkpoint_name(g, "attention_out")
    out = out * g
    return checkpoint_name(self.out(out), "out_proj")


# ----------------------------------------------------------------------------
# Feed-forward: SiTU Dense MLP, Sigmoid Router, Latent MoE
# ----------------------------------------------------------------------------


class KimiK3DenseMLP(nnx.Module):
  """Dense SiTU GLU MLP (used for Layer 0 and the MoE shared experts)."""

  def __init__(self, config: Config, intermediate_dim: int, *, rngs: nnx.Rngs, sharding: Sharding):
    self.config = config
    self.sharding = sharding
    s = sharding
    kw = {"use_bias": False, "dtype": config.dtype, "param_dtype": config.weight_dtype, "rngs": rngs}
    emb = config.emb_dim
    self.wi_0 = nnx.Linear(emb, intermediate_dim, kernel_metadata=param_metadata(s, "wi_0", ("embed", "mlp")), **kw)
    self.wi_1 = nnx.Linear(emb, intermediate_dim, kernel_metadata=param_metadata(s, "wi_1", ("embed", "mlp")), **kw)
    self.wo = nnx.Linear(intermediate_dim, emb, kernel_metadata=param_metadata(s, "wo", ("mlp", "embed")), **kw)

  def __call__(self, x: jax.Array) -> jax.Array:
    gate = checkpoint_name(self.wi_0(x), "mlpwi_0")
    up = checkpoint_name(self.wi_1(x), "mlpwi_1")
    hidden = situ_and_mul(gate, up, dtype=self.config.dtype)
    hidden = self.sharding.constrain(hidden, "mlp_hidden", ("batch", "length", "mlp"))
    return checkpoint_name(self.wo(hidden), "mlpwo")


class KimiK3Router(nnx.Module):
  """Sigmoid router with optional float32 gate logits and auxiliary-loss-free bias."""

  def __init__(self, config: Config, *, rngs: nnx.Rngs, sharding: Sharding):
    self.config = config
    self.sharding = sharding
    use_f32_gate = bool(config.float32_gate_logits)
    gate_dtype = jnp.dtype(config.dtype) if (not use_f32_gate or jnp.dtype(config.dtype) == jnp.float64) else jnp.float32
    bias_dtype = jnp.float32 if use_f32_gate else jnp.dtype(config.weight_dtype)
    init = nnx.initializers.variance_scaling(config.dense_init_scale, "fan_in", "truncated_normal")

    self.linear = nnx.Linear(
        config.emb_dim,
        config.num_experts,
        use_bias=False,
        dtype=gate_dtype,
        param_dtype=config.weight_dtype,
        kernel_init=init,
        kernel_metadata=param_metadata(sharding, "gate", ("embed", None)),
        rngs=rngs,
    )
    self.bias = RouterBias(
        jnp.zeros((config.num_experts,), bias_dtype),
        **param_metadata(sharding, "gate_bias", (None,)),
    )

  def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Returns `(scores_for_selection, scores_for_weights)` where weights exclude `bias`."""
    logits = self.linear(x)
    logits = self.sharding.constrain(logits, "router_logits", ("batch", "length", None))
    scores = jax.nn.sigmoid(logits)
    return scores + self.bias[...].astype(scores.dtype), scores


class KimiK3RoutedExperts(nnx.Module):
  """Latent-space routed experts (router reads full hidden state; experts run on latent)."""

  def __init__(self, config: Config, *, rngs: nnx.Rngs, sharding: Sharding):
    self.config = config
    self.sharding = sharding
    s = sharding
    self.executor = moe.moe_from_config(config, s, allow_float32_gate_logits=True)
    self.gate = KimiK3Router(config, rngs=rngs, sharding=s)

    latent_dim, moe_mlp_dim, _, _ = _resolve_moe_dims(config)
    num_experts = config.num_experts
    init = nnx.initializers.variance_scaling(config.dense_init_scale, "fan_in", "truncated_normal", in_axis=0, out_axis=1)
    wi_axes = ("experts", "expert_embed", "expert_mlp")
    self.wi_0 = nnx.Param(
        init(rngs.params(), (num_experts, latent_dim, moe_mlp_dim), config.weight_dtype),
        **param_metadata(s, "wi_0", wi_axes),
    )
    self.wi_1 = nnx.Param(
        init(rngs.params(), (num_experts, latent_dim, moe_mlp_dim), config.weight_dtype),
        **param_metadata(s, "wi_1", wi_axes),
    )
    self.wo = nnx.Param(
        init(rngs.params(), (num_experts, moe_mlp_dim, latent_dim), config.weight_dtype),
        **param_metadata(s, "wo", ("experts", "expert_mlp", "expert_embed")),
    )

  def route(self, gate_inputs: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Computes normalized sigmoid top-k routing `(weights, indices)` from full `gate_inputs`."""
    cfg = self.config
    selection, unbiased = self.gate(gate_inputs)
    _, indices = jax.lax.top_k(selection, k=cfg.num_experts_per_tok)
    weights = jnp.take_along_axis(unbiased, indices, axis=-1)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20)
    weights = weights * cfg.routed_scaling_factor
    return weights.astype(cfg.dtype), indices

  def __call__(self, x_latent: jax.Array, gate_inputs: jax.Array) -> jax.Array:
    x_latent = x_latent.astype(self.config.dtype)
    weights, indices = self.route(gate_inputs)
    out = self.executor(
        x_latent,
        weights,
        indices,
        self.wi_0[...],
        self.wi_1[...],
        self.wo[...],
        gated_activation=functools.partial(situ_and_mul, dtype=self.config.dtype),
    )
    return checkpoint_name(out, "mlpwo")


class KimiK3LatentMoE(nnx.Module):
  """Kimi-K3 Latent MoE: down-proj -> routed experts -> norm -> up-proj + shared experts."""

  def __init__(self, config: Config, *, rngs: nnx.Rngs, sharding: Sharding):
    self.config = config
    self.sharding = sharding
    s = sharding
    latent_dim, _, num_shared, shared_dim = _resolve_moe_dims(config)
    kw = {"use_bias": False, "dtype": config.dtype, "param_dtype": config.weight_dtype, "rngs": rngs}

    self.routed_expert_down_proj = nnx.Linear(
        config.emb_dim,
        latent_dim,
        kernel_metadata=param_metadata(s, "routed_expert_down_proj", ("embed", None)),
        **kw,
    )
    self.routed_experts = KimiK3RoutedExperts(config, rngs=rngs, sharding=s)
    self.routed_expert_norm = nnx.RMSNorm(
        latent_dim,
        **_norm_kwargs(config, s, "routed_expert_norm", rngs, axes=(None,)),
    )
    self.routed_expert_up_proj = nnx.Linear(
        latent_dim,
        config.emb_dim,
        kernel_metadata=param_metadata(s, "routed_expert_up_proj", (None, "embed")),
        **kw,
    )
    self.shared_expert = (
        KimiK3DenseMLP(config, shared_dim, rngs=rngs, sharding=s) if num_shared > 0 and shared_dim > 0 else None
    )

  def __call__(self, hidden_states: jax.Array) -> jax.Array:
    x_latent = self.routed_expert_down_proj(hidden_states)
    x_latent = self.sharding.constrain(x_latent, "latent_moe_in", ("batch", "length", None))
    y_routed = self.routed_experts(x_latent, gate_inputs=hidden_states)
    y_routed = self.routed_expert_norm(y_routed)
    y_routed = self.routed_expert_up_proj(y_routed)
    if self.shared_expert is not None:
      y_routed = y_routed + self.shared_expert(hidden_states)
    return y_routed.astype(self.config.dtype)


# ----------------------------------------------------------------------------
# Layer schedule, decoder layer, repeating cycle block, decoder, and model
# ----------------------------------------------------------------------------


LayerSpec = tuple[bool, bool]  # (is_linear_attn, is_moe)


def _build_kimi_layer_spec(
    num_decoder_layers: int,
    full_attn_layers: Sequence[int],
    first_num_dense_layers: int,
) -> list[LayerSpec]:
  """Returns `(is_linear_attn, is_moe)` for each layer index `0 .. num_decoder_layers - 1`."""
  full_attn_set = set(full_attn_layers)
  return [(idx not in full_attn_set, idx >= first_num_dense_layers) for idx in range(num_decoder_layers)]


def _compute_cycle_layout(
    spec: Sequence[LayerSpec],
    first_num_dense_layers: int,
    cycle: int,
) -> tuple[int, int, int, tuple[LayerSpec, ...], bool]:
  """Splits `spec` into `(num_prefix, num_blocks, suffix_start, pattern, is_periodic)`."""
  num_layers = len(spec)
  num_prefix = min(-(-first_num_dense_layers // cycle) * cycle, num_layers)
  pattern = tuple(spec[num_prefix : num_prefix + cycle])
  num_blocks = 0
  if len(pattern) == cycle:
    while (
        num_prefix + (num_blocks + 1) * cycle <= num_layers
        and tuple(spec[num_prefix + num_blocks * cycle : num_prefix + (num_blocks + 1) * cycle]) == pattern
    ):
      num_blocks += 1
  suffix_start = num_prefix + num_blocks * cycle
  is_periodic = (num_layers - suffix_start) < cycle
  return num_prefix, num_blocks, suffix_start, pattern, is_periodic


class KimiK3DecoderLayer(nnx.Module):
  """Single Kimi-K3 decoder layer (KDA or NoPE MLA, Dense SiTU MLP or Latent MoE, AttnRes)."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      is_linear_attn: bool,
      is_moe: bool,
      rngs: nnx.Rngs,
      sharding: Sharding,
  ):
    self.config = config
    self.sharding = sharding
    self.is_linear_attn = is_linear_attn
    self.is_moe = is_moe
    self.eps = config.normalization_layer_epsilon
    self.attn_res_block_size = config.attn_res_block_size
    s = sharding
    emb = config.emb_dim

    res_proj_kw = {"use_bias": False, "dtype": config.dtype, "param_dtype": config.weight_dtype, "rngs": rngs}
    self.pre_self_attention_layer_norm = nnx.RMSNorm(
        emb, **_norm_kwargs(config, s, "pre_self_attention_layer_norm", rngs)
    )
    self.post_self_attention_layer_norm = nnx.RMSNorm(
        emb, **_norm_kwargs(config, s, "post_self_attention_layer_norm", rngs)
    )
    self.self_attention_res_norm = nnx.RMSNorm(emb, **_norm_kwargs(config, s, "self_attention_res_norm", rngs))
    self.self_attention_res_proj = nnx.Linear(
        emb, 1, kernel_metadata=param_metadata(s, "self_attention_res_proj", ("embed", None)), **res_proj_kw
    )
    self.mlp_res_norm = nnx.RMSNorm(emb, **_norm_kwargs(config, s, "mlp_res_norm", rngs))
    self.mlp_res_proj = nnx.Linear(
        emb, 1, kernel_metadata=param_metadata(s, "mlp_res_proj", ("embed", None)), **res_proj_kw
    )

    if is_linear_attn:
      self.self_attention: nnx.Module = KimiK3DeltaAttention(config, mesh, rngs=rngs, sharding=s)
    else:
      self.self_attention = KimiK3MLAAttention(config, mesh, rngs=rngs, sharding=s)

    if is_moe:
      self.mlp: nnx.Module = KimiK3LatentMoE(config, rngs=rngs, sharding=s)
    else:
      self.mlp = KimiK3DenseMLP(config, config.mlp_dim, rngs=rngs, sharding=s)

  def _pool(self, prefix_sum: jax.Array, attn_res: AttnResBuffer, proj: nnx.Linear, norm: nnx.RMSNorm) -> jax.Array:
    return apply_attn_res_masked(
        prefix_sum=prefix_sum,
        block_buffer=attn_res.blocks,
        num_committed=attn_res.count,
        proj_weight=proj.kernel[...],
        norm_weight=norm.scale[...],
        epsilon=self.eps,
        pending=attn_res.pending,
        has_pending=attn_res.has_pending,
    )

  def __call__(
      self,
      carry: KimiCarry,
      decoder_segment_ids: Optional[jax.Array] = None,
      decoder_positions: Optional[jax.Array] = None,
  ) -> KimiCarry:
    s = self.sharding
    x = s.constrain(carry.hidden, "decoder_layer_input", ("batch", "length", "embed"))
    x = checkpoint_name(x, "decoder_layer_input")
    prefix_sum = x
    attn_res = carry.attn_res
    layer_idx = carry.layer_idx
    is_commit = (layer_idx % self.attn_res_block_size) == 0

    # 1. Pre-attention AttnRes pooling (identity when count == 0).
    hidden_states = self._pool(prefix_sum, attn_res, self.self_attention_res_proj, self.self_attention_res_norm)

    # 2. Block-boundary commit.
    attn_res = commit_attn_res_block(attn_res, prefix_sum, is_commit)

    # 3. Attention (KDA or NoPE MLA).
    normed_attn_in = self.pre_self_attention_layer_norm(hidden_states)
    if self.is_linear_attn:
      attn_out = self.self_attention(normed_attn_in, decoder_segment_ids=decoder_segment_ids)
    else:
      attn_out = self.self_attention(
          normed_attn_in,
          decoder_positions=decoder_positions,
          decoder_segment_ids=decoder_segment_ids,
      )
    attn_out = s.constrain(attn_out.astype(self.config.dtype), "attn_out", ("batch", "length", "embed"))

    # 4. A commit restarts the prefix sum at the attention output.
    prefix_sum = jnp.where(is_commit, attn_out, (prefix_sum + attn_out).astype(self.config.dtype))

    # 5. Pre-MLP AttnRes pooling (always runs with updated block state).
    pooled = self._pool(prefix_sum, attn_res, self.mlp_res_proj, self.mlp_res_norm)

    # 6. Feed-forward (Dense SiTU MLP or Latent MoE).
    mlp_out = self.mlp(self.post_self_attention_layer_norm(pooled))
    mlp_out = s.constrain(mlp_out.astype(self.config.dtype), "mlp_out", ("batch", "length", "embed"))

    # 7. Residual accumulation.
    prefix_sum = (prefix_sum + mlp_out).astype(self.config.dtype)
    return KimiCarry(hidden=prefix_sum, attn_res=attn_res, layer_idx=layer_idx + 1)


class KimiK3CycleBlock(nnx.Module):
  """One repeating hybrid cycle (e.g. `[KDA, KDA, KDA, MLA]`, all Latent MoE).

  Consecutive `KimiK3CycleBlock` instances share an identical `nnx.graphdef`, so
  `maxtext.m3.infra.scan.apply_scan` collapses them into a single
  `ScannedKimiK3CycleBlock` (matching legacy `KimiK3ScannableBlock`).
  """

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      layer_pattern: Sequence[LayerSpec],
      rngs: nnx.Rngs,
      sharding: Sharding,
  ):
    self.config = config
    self.num_of_layers = len(layer_pattern)
    for j, (is_linear_attn, is_moe) in enumerate(layer_pattern):
      layer = KimiK3DecoderLayer(
          config,
          mesh,
          is_linear_attn=is_linear_attn,
          is_moe=is_moe,
          rngs=rngs,
          sharding=sharding,
      )
      setattr(self, f"layers_{j}", layer)

  def __call__(
      self,
      carry: KimiCarry,
      decoder_segment_ids: Optional[jax.Array] = None,
      decoder_positions: Optional[jax.Array] = None,
  ) -> KimiCarry:
    y = carry.hidden
    attn_res = carry.attn_res
    idx0 = carry.layer_idx
    n = self.num_of_layers
    block_size = self.config.attn_res_block_size
    # When at most one AttnRes commit can happen within a cycle, route it through the
    # small cycle-local `pending` slot and flush once into `blocks` at cycle exit.
    use_pending = block_size >= n

    if use_pending:
      attn_res = dataclasses.replace(attn_res, pending=y, has_pending=jnp.bool_(False))

    for j in range(n):
      layer = getattr(self, f"layers_{j}")
      out = layer(
          KimiCarry(hidden=y, attn_res=attn_res, layer_idx=idx0 + j),
          decoder_segment_ids=decoder_segment_ids,
          decoder_positions=decoder_positions,
      )
      y = out.hidden
      attn_res = out.attn_res

    if use_pending:
      attn_res = flush_attn_res_pending(attn_res)

    return KimiCarry(hidden=y, attn_res=attn_res, layer_idx=idx0 + n)


class KimiK3Decoder(nnx.Module):
  """Hybrid Kimi-K3 decoder stack with AttnRes highway, final norm, and untied LM head."""

  def __init__(self, config: Config, mesh: Optional[Mesh] = None, *, rngs: nnx.Rngs, sharding: Sharding):
    self.config = config
    self.sharding = sharding
    s = sharding
    kw = {"rngs": rngs, "sharding": s}

    spec = _build_kimi_layer_spec(config.num_decoder_layers, config.full_attn_layers, config.first_num_dense_layers)
    cycle = config.inhomogeneous_layer_cycle_interval
    num_prefix, num_blocks, suffix_start, pattern, is_periodic = _compute_cycle_layout(
        spec, config.first_num_dense_layers, cycle
    )
    if not is_periodic and config.scan_layers:
      raise ValueError(
          f"Kimi-K3 scan_layers=True needs a periodic layer pattern: layers {num_prefix}..{suffix_start - 1} "
          f"repeat cycle {pattern} (inhomogeneous_layer_cycle_interval={cycle}), but the remaining "
          f"{config.num_decoder_layers - suffix_start} layers from {suffix_start} on do not "
          f"(full_attn_layers={sorted(config.full_attn_layers)})."
      )

    children: list[nnx.Module] = []
    if is_periodic and num_blocks > 0:
      for i in range(num_prefix):
        is_lin, is_moe = spec[i]
        children.append(KimiK3DecoderLayer(config, mesh, is_linear_attn=is_lin, is_moe=is_moe, **kw))
      for _ in range(num_blocks):
        children.append(KimiK3CycleBlock(config, mesh, layer_pattern=pattern, **kw))
      for i in range(suffix_start, config.num_decoder_layers):
        is_lin, is_moe = spec[i]
        children.append(KimiK3DecoderLayer(config, mesh, is_linear_attn=is_lin, is_moe=is_moe, **kw))
    else:
      for is_lin, is_moe in spec:
        children.append(KimiK3DecoderLayer(config, mesh, is_linear_attn=is_lin, is_moe=is_moe, **kw))

    self.layers = nnx.Sequential(*children)
    self.output_attn_res_norm = nnx.RMSNorm(config.emb_dim, **_norm_kwargs(config, s, "output_attn_res_norm", rngs))
    self.output_attn_res_proj = nnx.Linear(
        config.emb_dim,
        1,
        use_bias=False,
        dtype=config.dtype,
        param_dtype=config.weight_dtype,
        kernel_metadata=param_metadata(s, "output_attn_res_proj", ("embed", None)),
        rngs=rngs,
    )
    self.decoder_norm = nnx.RMSNorm(config.emb_dim, **_norm_kwargs(config, s, "decoder_norm", rngs))
    self.logits_dense = nnx.Linear(
        config.emb_dim,
        config.vocab_size,
        use_bias=False,
        dtype=jnp.float32 if config.logits_dot_in_fp32 else config.dtype,
        param_dtype=config.weight_dtype,
        kernel_metadata=param_metadata(s, "logits_dense", ("embed", "vocab")),
        rngs=rngs,
    )

  def logits_from_hidden_states(self, hidden_states: jax.Array) -> jax.Array:
    """Applies `decoder_norm`, untied `logits_dense`, and optional float32 cast (supports 2D or 3D)."""
    s = self.sharding
    normed = self.decoder_norm(hidden_states)
    logits = self.logits_dense(normed)
    if logits.ndim == 3:
      logits = s.constrain(logits, "logits", ("batch", "length", "vocab"))
    elif logits.ndim == 2:
      logits = s.constrain(logits, "logits", ("batch", "vocab"))
    if self.config.cast_logits_to_fp32:
      logits = logits.astype(jnp.float32)
    return logits

  def __call__(
      self,
      y: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
  ) -> jax.Array:
    s = self.sharding
    num_slots = attn_res_num_buffer_slots(self.config.num_decoder_layers, self.config.attn_res_block_size)
    attn_res = init_attn_res_buffer(y, num_slots)
    attn_res = dataclasses.replace(
        attn_res,
        blocks=s.constrain(attn_res.blocks, "attn_res_blocks", ("batch", "length", None, "embed")),
    )
    carry = KimiCarry(hidden=y, attn_res=attn_res, layer_idx=jnp.zeros((), dtype=jnp.int32))
    carry = self.layers(carry, decoder_segment_ids=decoder_segment_ids, decoder_positions=decoder_positions)

    y = apply_attn_res_masked(
        prefix_sum=carry.hidden,
        block_buffer=carry.attn_res.blocks,
        num_committed=carry.attn_res.count,
        proj_weight=self.output_attn_res_proj.kernel[...],
        norm_weight=self.output_attn_res_norm.scale[...],
        epsilon=self.config.normalization_layer_epsilon,
    )
    y = s.constrain(y, "pre_logits", ("batch", "length", "embed"))
    return self.logits_from_hidden_states(y)


class KimiK3Model(nnx.Module):
  """Kimi-K3 language model in MaxText m3 format."""

  # Depthwise 1D convs, scalar AttnRes pooling projections (read via `.kernel`),
  # and 3D grouped-matmul routed experts are exempt from dense Qwix interception.
  _m3_quantization_skip_submodules = frozenset(
      {
          "self_attention_res_proj",
          "mlp_res_proj",
          "q_conv1d",
          "k_conv1d",
          "v_conv1d",
          "routed_experts",
      }
  )

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Optional[Sharding] = None,
      **kwargs,
  ):
    del kwargs
    unsupported = unsupported_settings(config)
    if unsupported:
      raise ValueError(f"m3 Kimi-K3 does not implement {unsupported} yet.")
    ambient = jax.sharding.get_abstract_mesh()
    if sharding is None and not ambient.empty:
      check_mesh(ambient, KIMI_K3_MESH_AXES)
    self.config = config
    self.mesh = mesh
    self.sharding = sharding or KimiK3Sharding()
    self.token_embedder = nnx.Embed(
        config.vocab_size,
        config.emb_dim,
        dtype=config.dtype,
        param_dtype=config.weight_dtype,
        embedding_metadata=param_metadata(self.sharding, "token_embedder", ("vocab", "embed")),
        rngs=rngs,
    )
    self.decoder = KimiK3Decoder(config, mesh, rngs=rngs, sharding=self.sharding)

  def logits_from_hidden_states_for_vocab_tiling(
      self,
      hidden_states: jax.Array,
      deterministic: bool = True,
      **kwargs,
  ) -> jax.Array:
    """Applies the output head to vocab-tiled hidden states `(tile, emb)` or `(batch, length, emb)`."""
    del deterministic, kwargs
    return self.decoder.logits_from_hidden_states(hidden_states)

  def __call__(
      self,
      decoder_input_tokens: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
      **kwargs,
  ) -> jax.Array:
    """Returns logits of shape `(batch, length, vocab_size)`. Other keyword arguments are ignored."""
    del kwargs
    s = self.sharding
    decoder_input_tokens = s.constrain(decoder_input_tokens, "decoder_input_tokens", ("batch", "length"))
    return self.decoder(
        self.token_embedder(decoder_input_tokens),
        decoder_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
    )


def create_kimi_k3_model(
    config: Config,
    mesh: Optional[Mesh] = None,
    *,
    rngs: Optional[nnx.Rngs] = None,
    **kwargs,
) -> KimiK3Model:
  """Registry entry point; see `maxtext.m3.models.create_model`."""
  if rngs is None:
    rngs = nnx.Rngs(0)
  return KimiK3Model(config, mesh, rngs=rngs, **kwargs)
