# Copyright 2023–2027 Google LLC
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

"""LLaMA 3 dense model in m3 format.

Self-contained implementation of LLaMA 3.1 and 3.3 dense models (`llama3.1-8b`,
`llama3.1-70b`, `llama3.1-405b`, `llama3.3-70b`):

  * **Grouped-query attention** without QK-norm, dispatched through
    `maxtext.m3.core.kernels`, with `1 / sqrt(head_dim)` folded into
    `query.kernel` at init (matching legacy `LlamaDecoderLayer` and existing
    MaxText LLaMA 3 checkpoints).
  * **RoPE:** LLaMA 3.1 extended-context frequency scaling (interleaved pairs,
    matching legacy `LLaMARotaryEmbedding`) when `rope_scaling='llama3.1'`, and
    standard half-split RoPE (`maxtext.m3.core.rope.apply_rope`) otherwise.
  * **SwiGLU MLP** (`wi_0`, `wi_1`, `wo`) and **untied output head**
    (`logits_dense`).
  * Supports both `shard_mode=auto` and `shard_mode=explicit` across
    `DefaultSharding` axes.

Not implemented, and refused by name when a config asks for it: non-zero
dropout (`dropout_rate`), fused QKV (`fused_qkv`), QK-norm (`use_qk_norm`),
attention/final logits soft-capping, unsupported `rope_type` (only `default`
and `llama3.1`), vocab tiling (`num_vocab_tiling > 1`), and tied embeddings
(`logits_via_embedding`).
"""

from collections.abc import Mapping
from typing import Any, Optional

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.common.common_types import Config
from maxtext.m3.core import kernels
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from maxtext.m3.core.rope import apply_rope
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.core.sharding import (
    Sharding,
    check_mesh,
    end_eager_placement,
    enter_mesh_scope,
    param_metadata,
    sharding_from_config,
)
from maxtext.m3.models.llama3.llama3_config import Llama3Config

# LLaMA 3.1 RoPE scaling constants (matching Meta reference and legacy LLaMARotaryEmbedding).
_LLAMA3_ROPE_SCALE_FACTOR = 8.0
_LLAMA3_ROPE_LOW_FREQ_FACTOR = 1.0
_LLAMA3_ROPE_HIGH_FREQ_FACTOR = 4.0
_LLAMA3_ROPE_OLD_CONTEXT_LEN = 8192.0


def unsupported_settings(config: Config) -> dict[str, Any]:
  """Legacy `pyconfig` LLaMA 3 settings this model does not implement, as `{field: value}`."""
  if isinstance(config, Llama3Config):
    return {}
  unsupported = {}
  if config.enable_dropout and config.dropout_rate > 0:
    unsupported["dropout_rate"] = config.dropout_rate
  if config.fused_qkv:
    unsupported["fused_qkv"] = config.fused_qkv
  if config.use_qk_norm:
    unsupported["use_qk_norm"] = config.use_qk_norm
  if config.attn_logits_soft_cap:
    unsupported["attn_logits_soft_cap"] = config.attn_logits_soft_cap
  if config.final_logits_soft_cap:
    unsupported["final_logits_soft_cap"] = config.final_logits_soft_cap
  rope_type = getattr(config.rope_type, "value", config.rope_type).lower()
  if rope_type not in ("default", "llama3.1"):
    unsupported["rope_type"] = config.rope_type
  if config.num_vocab_tiling > 1:
    unsupported["num_vocab_tiling"] = config.num_vocab_tiling
  return unsupported


def norm_kwargs(config: Config, sharding: Sharding, name: str, rngs: nnx.Rngs) -> dict[str, Any]:
  """Keyword arguments shared by every `nnx.RMSNorm` in the model, with the scale's sharding."""
  cfg = Llama3Config.from_config(config)
  return {
      "epsilon": cfg.rms_norm_eps,
      "dtype": jnp.dtype(cfg.compute_dtype.value),
      "param_dtype": jnp.dtype(cfg.param_dtype.value),
      "scale_metadata": param_metadata(sharding, name, ("norm",)),
      "rngs": rngs,
  }


def apply_llama3_rope(
    x: jax.Array,
    positions: jax.Array,
    *,
    max_timescale: float = 500_000.0,
    min_timescale: float = 1.0,
    use_scale: bool = True,
) -> jax.Array:
  """Applies LLaMA 3.1 interleaved RoPE with optional extended-context frequency scaling.

  Matches legacy `LLaMARotaryEmbedding`: adjacent pairs `(x[..., 2i], x[..., 2i+1])`
  are rotated in float32 and cast back to `x.dtype`.
  """
  head_dim = x.shape[-1]
  half_dim = head_dim // 2
  fraction = 2 * jnp.arange(0, half_dim) / head_dim
  timescale = min_timescale * (max_timescale / min_timescale) ** fraction

  if use_scale:
    freq = 1.0 / timescale
    wavelen = 2.0 * jnp.pi / freq
    low_freq_wavelen = _LLAMA3_ROPE_OLD_CONTEXT_LEN / _LLAMA3_ROPE_LOW_FREQ_FACTOR
    high_freq_wavelen = _LLAMA3_ROPE_OLD_CONTEXT_LEN / _LLAMA3_ROPE_HIGH_FREQ_FACTOR
    smooth = (_LLAMA3_ROPE_OLD_CONTEXT_LEN / wavelen - _LLAMA3_ROPE_LOW_FREQ_FACTOR) / (
        _LLAMA3_ROPE_HIGH_FREQ_FACTOR - _LLAMA3_ROPE_LOW_FREQ_FACTOR
    )
    mid_freq = (1.0 - smooth) * freq / _LLAMA3_ROPE_SCALE_FACTOR + smooth * freq
    scaled_freq = jnp.where(
        wavelen < high_freq_wavelen,
        freq,
        jnp.where(wavelen > low_freq_wavelen, freq / _LLAMA3_ROPE_SCALE_FACTOR, mid_freq),
    )
    timescale = 1.0 / scaled_freq

  angles = positions[:, :, None, None].astype(jnp.float32) / timescale[None, None, None, :]
  sin = jnp.sin(angles)
  cos = jnp.cos(angles)

  pairs = jnp.reshape(x, x.shape[:-1] + (half_dim, 2))
  x_even, x_odd = pairs[..., 0], pairs[..., 1]
  out_even = x_even * cos - x_odd * sin
  out_odd = x_odd * cos + x_even * sin
  out = jnp.stack([out_even, out_odd], axis=-1)
  return jnp.reshape(out, x.shape).astype(x.dtype)


class Llama3MLP(nnx.Module):
  """LLaMA 3 SwiGLU feed-forward network (`wi_0`, `wi_1`, `wo`)."""

  def __init__(self, config: Config, *, rngs: nnx.Rngs, sharding: Sharding):
    cfg = Llama3Config.from_config(config)
    self.config = cfg
    self.dtype = jnp.dtype(cfg.compute_dtype.value)
    self.sharding = sharding
    s = sharding
    kw = {"use_bias": False, "dtype": self.dtype, "param_dtype": jnp.dtype(cfg.param_dtype.value), "rngs": rngs}
    self.wi_0 = nnx.Linear(
        cfg.hidden_size, cfg.intermediate_size, kernel_metadata=param_metadata(s, "wi_0", ("embed", "mlp")), **kw
    )
    self.wi_1 = nnx.Linear(
        cfg.hidden_size, cfg.intermediate_size, kernel_metadata=param_metadata(s, "wi_1", ("embed", "mlp")), **kw
    )
    self.wo = nnx.Linear(
        cfg.intermediate_size, cfg.hidden_size, kernel_metadata=param_metadata(s, "wo", ("mlp", "embed")), **kw
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    s = self.sharding
    x = s.constrain(x, "mlp_in", ("batch", "length", "embed"))
    wi_0 = checkpoint_name(s.project(self.wi_0, x, "wi_0_out", ("batch", "length", "mlp")), "mlpwi_0")
    wi_1 = checkpoint_name(s.project(self.wi_1, x, "wi_1_out", ("batch", "length", "mlp")), "mlpwi_1")
    hidden = (jax.nn.silu(wi_0) * wi_1).astype(self.dtype)
    hidden = s.constrain(hidden, "mlp_hidden", ("batch", "length", "mlp"))
    return checkpoint_name(s.project(self.wo, hidden, "mlp_out", ("batch", "norm_length", "embed")), "mlpwo")


class Llama3Attention(nnx.Module):
  """Grouped-query attention with LLaMA 3 RoPE (`1 / sqrt(head_dim)` folded into `query.kernel` init)."""

  def __init__(self, config: Config, mesh: Optional[Mesh] = None, *, rngs: nnx.Rngs, sharding: Sharding):
    cfg = Llama3Config.from_config(config)
    self.config = cfg
    self.dtype = jnp.dtype(cfg.compute_dtype.value)
    self.sharding = sharding
    s = sharding
    self.attention_kernel = kernels.attention_from_config(config, s, mesh=mesh)
    self.num_query_heads = cfg.num_attention_heads
    self.num_kv_heads = cfg.num_key_value_heads
    self.head_dim = cfg.head_dim
    self.use_llama3_rope = cfg.rope_scaling == "llama3.1"

    kw = {"bias_shape": None, "dtype": self.dtype, "param_dtype": jnp.dtype(cfg.param_dtype.value), "rngs": rngs}
    # Fold `1 / sqrt(head_dim)` into `query.kernel` at init (matching legacy
    # `Attention.init_query_w`, `to_maxtext.py`, and existing MaxText LLaMA 3
    # checkpoints) so forward skips runtime query scaling.
    self.query = nnx.Einsum(
        "...e,ehd->...hd",
        (cfg.hidden_size, self.num_query_heads, self.head_dim),
        kernel_init=nnx.initializers.variance_scaling(1.0 / self.head_dim, "fan_in", "truncated_normal"),
        kernel_metadata=param_metadata(s, "query", ("embed", "heads", "head_dim")),
        **kw,
    )
    self.key = nnx.Einsum(
        "...e,ehd->...hd",
        (cfg.hidden_size, self.num_kv_heads, self.head_dim),
        kernel_metadata=param_metadata(s, "key", ("embed", "kv_heads", "head_dim")),
        **kw,
    )
    self.value = nnx.Einsum(
        "...e,ehd->...hd",
        (cfg.hidden_size, self.num_kv_heads, self.head_dim),
        kernel_metadata=param_metadata(s, "value", ("embed", "kv_heads", "head_dim")),
        **kw,
    )
    self.out = nnx.Einsum(
        "...hd,hde->...e",
        (self.num_query_heads, self.head_dim, cfg.hidden_size),
        kernel_metadata=param_metadata(s, "out", ("heads", "head_dim", "embed")),
        **kw,
    )

  def _rope(self, x: jax.Array, positions: jax.Array) -> jax.Array:
    if self.use_llama3_rope:
      return apply_llama3_rope(
          x,
          positions,
          max_timescale=self.config.rope_theta,
          min_timescale=self.config.rope_min_timescale,
          use_scale=self.config.rope_use_scale,
      )
    return apply_rope(
        x,
        positions,
        max_timescale=self.config.rope_theta,
        min_timescale=self.config.rope_min_timescale,
    )

  def __call__(
      self,
      inputs: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
  ) -> jax.Array:
    s = self.sharding
    is_default_positions = decoder_positions is None
    inputs = s.constrain(inputs, "attn_in", ("batch", "length", "embed"))
    query = checkpoint_name(
        s.project(self.query, inputs, "query", ("batch", "length", "heads", "head_dim")),
        "query_proj",
    )
    key = checkpoint_name(
        s.project(self.key, inputs, "key", ("batch", "length", "kv_heads", "head_dim")),
        "key_proj",
    )
    value = checkpoint_name(
        s.project(self.value, inputs, "value", ("batch", "length", "kv_heads", "head_dim")),
        "value_proj",
    )

    if decoder_positions is None:
      batch, length = query.shape[:2]
      decoder_positions = s.constrain(
          jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32)[None, :], (batch, length)),
          "decoder_positions",
          ("batch", "length"),
      )
    query = self._rope(query, decoder_positions)
    key = self._rope(key, decoder_positions)

    use_mask_positions = not is_default_positions and (decoder_segment_ids is not None or query.shape[1] != key.shape[1])
    attn_out = self.attention_kernel(
        query,
        key,
        value,
        segment_ids=decoder_segment_ids,
        positions=decoder_positions if use_mask_positions else None,
    )
    attn_out = s.constrain(attn_out.astype(self.dtype), "attention_out", ("batch", "length", "heads", "head_dim"))
    return checkpoint_name(
        s.project(self.out, attn_out, "attn_proj", ("batch", "norm_length", "embed")),
        "out_proj",
    )


class Llama3DecoderLayer(nnx.Module):
  """Pre-norm LLaMA 3 Transformer decoder layer."""

  def __init__(self, config: Config, mesh: Optional[Mesh] = None, *, rngs: nnx.Rngs, sharding: Sharding):
    cfg = Llama3Config.from_config(config)
    self.config = cfg
    self.dtype = jnp.dtype(cfg.compute_dtype.value)
    self.sharding = sharding
    self.pre_self_attention_layer_norm = nnx.RMSNorm(
        cfg.hidden_size, **norm_kwargs(cfg, sharding, "pre_self_attention_layer_norm", rngs)
    )
    self.self_attention = Llama3Attention(config, mesh, rngs=rngs, sharding=sharding)
    self.post_self_attention_layer_norm = nnx.RMSNorm(
        cfg.hidden_size, **norm_kwargs(cfg, sharding, "post_self_attention_layer_norm", rngs)
    )
    self.mlp = Llama3MLP(cfg, rngs=rngs, sharding=sharding)

  def __call__(
      self,
      inputs: jax.Array,
      decoder_segment_ids: Optional[jax.Array] = None,
      decoder_positions: Optional[jax.Array] = None,
  ) -> jax.Array:
    inputs = checkpoint_name(
        self.sharding.constrain(inputs, "decoder_layer_input", ("batch", "norm_length", "embed")),
        "decoder_layer_input",
    )
    attn_out = self.self_attention(
        self.pre_self_attention_layer_norm(inputs),
        decoder_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
    )
    x = (inputs + attn_out).astype(self.dtype)
    mlp_out = self.mlp(self.post_self_attention_layer_norm(x))
    return (x + mlp_out).astype(self.dtype)


class Llama3Decoder(nnx.Module):
  """Stack of LLaMA 3 decoder layers, final RMSNorm, and untied output head."""

  def __init__(self, config: Config, mesh: Optional[Mesh] = None, *, rngs: nnx.Rngs, sharding: Sharding):
    cfg = Llama3Config.from_config(config)
    self.config = cfg
    self.dtype = jnp.dtype(cfg.compute_dtype.value)
    self.sharding = sharding
    s = sharding
    self.layers = nnx.Sequential(
        *(Llama3DecoderLayer(config, mesh, rngs=rngs, sharding=s) for _ in range(cfg.num_hidden_layers))
    )
    self.decoder_norm = nnx.RMSNorm(cfg.hidden_size, **norm_kwargs(cfg, s, "decoder_norm", rngs))
    self.logits_dense = nnx.Linear(
        cfg.hidden_size,
        cfg.vocab_size,
        use_bias=False,
        dtype=jnp.float32 if cfg.logits_dot_in_fp32 else self.dtype,
        param_dtype=jnp.dtype(cfg.param_dtype.value),
        kernel_metadata=param_metadata(s, "logits_dense", ("embed", "vocab")),
        rngs=rngs,
    )

  def apply_output_head(self, y: jax.Array) -> jax.Array:
    """Applies final decoder norm and untied output projection."""
    s = self.sharding
    if y.ndim == 3:
      norm_axes: tuple[str, ...] = ("batch", "norm_length", "embed")
      pre_axes: tuple[str, ...] = ("batch", "length", "embed")
      logits_axes: tuple[str, ...] = ("batch", "length", "vocab")
    elif y.ndim == 2:
      norm_axes = ("batch", "embed")
      pre_axes = ("batch", "embed")
      logits_axes = ("batch", "vocab")
    elif y.ndim == 1:
      norm_axes = ("embed",)
      pre_axes = ("embed",)
      logits_axes = ("vocab",)
    else:
      raise ValueError(f"Expected 1D, 2D, or 3D hidden_states, got shape {y.shape}.")
    y = s.constrain(y, "pre_logits_norm", norm_axes)
    y = self.decoder_norm(y)
    y = s.constrain(y, "pre_logits", pre_axes)
    logits = s.project(self.logits_dense, y, "logits", logits_axes)
    logits = s.constrain(logits, "logits", logits_axes)
    if self.config.cast_logits_to_fp32:
      logits = logits.astype(jnp.float32)
    return logits

  def __call__(
      self,
      y: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
      *,
      return_logits: bool = True,
  ) -> tuple[jax.Array | None, jax.Array]:
    y = self.layers(y, decoder_segment_ids=decoder_segment_ids, decoder_positions=decoder_positions)
    logits = self.apply_output_head(y) if return_logits else None
    return logits, y


class Llama3Model(CausalLM):
  """Top-level LLaMA 3 autoregressive language model in m3 format."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Optional[Sharding] = None,
      **kwargs,
  ):
    """Builds the model.

    Args:
      config: Model configuration.
      mesh: Device mesh of the driver, stored for drivers that read `model.mesh`.
      rngs: NNX random number generators.
      sharding: Resolves logical axis names to the mesh; `sharding_from_config(config)` if omitted.
      **kwargs: Ignored; accepted so every registered constructor takes the same call.
    """
    del kwargs
    unsupported = unsupported_settings(config)
    if unsupported:
      raise ValueError(f"m3 LLaMA 3 does not implement {unsupported} yet.")
    cfg = Llama3Config.from_config(config)
    if cfg.tie_word_embeddings:
      raise ValueError("LLaMA 3 has an untied output head; set logits_via_embedding=false.")
    entered_mesh = mesh is not None and jax.sharding.get_abstract_mesh().empty
    shard_mode = m3_sharding.get_enum(config, "shard_mode", m3_sharding.ShardMode.AUTO)
    with enter_mesh_scope(mesh, shard_mode=shard_mode):
      ambient = jax.sharding.get_abstract_mesh()
      if sharding is None and not ambient.empty:
        check_mesh(ambient, m3_sharding.DEFAULT_SHARDING_AXES)
      # Keep the caller's config (a `pyconfig` or a `Llama3Config`), as in `Qwen3Model`.
      self.config = config
      self.mesh = mesh
      self.sharding = sharding or sharding_from_config(config)
      self.token_embedder = nnx.Embed(
          cfg.vocab_size,
          cfg.hidden_size,
          dtype=jnp.dtype(cfg.compute_dtype.value),
          param_dtype=jnp.dtype(cfg.param_dtype.value),
          embedding_metadata=param_metadata(self.sharding, "token_embedder", ("vocab", "embed")),
          rngs=rngs,
      )
      self.decoder = Llama3Decoder(config, mesh, rngs=rngs, sharding=self.sharding)
    if entered_mesh:
      end_eager_placement(self)

  def apply_output_head(self, hidden_states: jax.Array) -> jax.Array:
    """Projects pre-head hidden states to vocabulary logits."""
    return self.decoder.apply_output_head(hidden_states)

  def __call__(
      self,
      inputs: jax.Array,
      positions: Optional[jax.Array] = None,
      segment_ids: Optional[jax.Array] = None,
      *,
      targets: Optional[jax.Array] = None,
      weights: Optional[jax.Array] = None,
      extras: Optional[Mapping[str, jax.Array]] = None,
      return_logits: bool = True,
      deterministic: bool = True,
  ) -> CausalLMOutput:
    """Runs the LLaMA 3 forward pass and returns `CausalLMOutput`."""
    del targets, weights, extras, deterministic
    s = self.sharding
    inputs = s.constrain(inputs, "decoder_input_tokens", ("batch", "length"))
    if positions is not None:
      positions = s.constrain(positions, "decoder_positions", ("batch", "length"))
    if segment_ids is not None:
      segment_ids = s.constrain(segment_ids, "decoder_segment_ids", ("batch", "length"))
    y = s.project(self.token_embedder, inputs, "embedded_inputs", ("batch", "norm_length", "embed"))
    logits, hidden_states = self.decoder(
        y,
        decoder_positions=positions,
        decoder_segment_ids=segment_ids,
        return_logits=return_logits,
    )
    return CausalLMOutput(logits=logits, hidden_states=hidden_states)


def create_llama3_model(
    config: Config,
    mesh: Optional[Mesh] = None,
    *,
    rngs: Optional[nnx.Rngs] = None,
    **kwargs,
) -> Llama3Model:
  """Registry entry point; see `maxtext.m3.models.create_model`."""
  if rngs is None:
    rngs = nnx.Rngs(0)
  return Llama3Model(config, mesh, rngs=rngs, **kwargs)
