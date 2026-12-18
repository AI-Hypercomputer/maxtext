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

"""Qwen3-MoE in m3 format.

Self-contained implementation of Qwen3 sparse MoE models (`qwen3-30b-a3b`,
`qwen3-30b-a3b-base`, `qwen3-235b-a22b`, `qwen3-480b-a35b`):

  * **Grouped-query attention with QK-norm** and standard RoPE
    (`maxtext.m3.core.rope`), dispatched through `maxtext.m3.core.kernels`.
  * **Top-k softmax-routed sparse MoE** in every decoder layer (no shared
    experts, no dense prefix layers), dispatched through `maxtext.m3.core.moe`.
  * **Untied output head** (`logits_dense`).

Not implemented, and refused by name when a config asks for it: load-balance
auxiliary loss (`load_balance_loss_weight`), shared experts (`shared_experts`),
non-zero dropout (`dropout_rate`), unnormalized top-k routing
(`norm_topk_prob=False`), disabled QK-norm (`use_qk_norm=False`), fused QKV
(`fused_qkv`), final logits soft-capping (`final_logits_soft_cap`), vocab
tiling (`num_vocab_tiling > 1`), and non-default RoPE (`rope_type != "default"`).
"""

from typing import Any, Optional

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.common.common_types import Config
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.core import kernels
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core.rope import apply_rope
from maxtext.m3.core.sharding import DefaultSharding, Sharding, check_mesh, ordered_mesh_axes, param_metadata
from maxtext.m3.models.qwen3_moe.qwen3_moe_config import Qwen3MoeConfig

# Mesh axes this model implements (`Qwen3MoeConfig.supported_mesh_axes()`), checked against an ambient mesh.
QWEN3_MOE_MESH_AXES = ordered_mesh_axes(Qwen3MoeConfig.qwen3_30b_a3b().supported_mesh_axes())


def unsupported_settings(config: Config) -> dict[str, Any]:
  """Qwen3-MoE settings this model does not implement, as `{field: value}`."""
  unsupported = {}
  if config.load_balance_loss_weight > 0:
    unsupported["load_balance_loss_weight"] = config.load_balance_loss_weight
  if config.shared_experts > 0:
    unsupported["shared_experts"] = config.shared_experts
  if config.enable_dropout and config.dropout_rate > 0:
    unsupported["dropout_rate"] = config.dropout_rate
  if not config.norm_topk_prob:
    unsupported["norm_topk_prob"] = config.norm_topk_prob
  if not config.use_qk_norm:
    unsupported["use_qk_norm"] = config.use_qk_norm
  if config.fused_qkv:
    unsupported["fused_qkv"] = config.fused_qkv
  if config.final_logits_soft_cap:
    unsupported["final_logits_soft_cap"] = config.final_logits_soft_cap
  if config.num_vocab_tiling > 1:
    unsupported["num_vocab_tiling"] = config.num_vocab_tiling
  rope_type = getattr(config.rope_type, "value", config.rope_type)
  if str(rope_type).lower() != "default":
    unsupported["rope_type"] = rope_type
  return unsupported


def norm_kwargs(config: Config, sharding: Sharding, name: str, rngs: nnx.Rngs) -> dict[str, Any]:
  """Keyword arguments shared by every `nnx.RMSNorm` in the model, with the scale's sharding."""
  return {
      "epsilon": config.normalization_layer_epsilon,
      "dtype": config.dtype,
      "param_dtype": config.weight_dtype,
      "scale_metadata": param_metadata(sharding, name, ("norm",)),
      "rngs": rngs,
  }


class Qwen3MoeAttention(nnx.Module):
  """Grouped-query attention with QK-norm and RoPE.

  Submodule names (`query`, `key`, `value`, `out`, `query_norm`, `key_norm`)
  match the legacy checkpoint layout.
  """

  def __init__(self, config: Config, mesh: Optional[Mesh] = None, *, rngs: nnx.Rngs, sharding: Sharding):
    self.config = config
    self.sharding = sharding
    s = sharding
    self.attention_kernel = kernels.attention_from_config(config, s, mesh=mesh)
    self.num_query_heads = config.num_query_heads
    self.num_kv_heads = config.num_kv_heads
    self.head_dim = config.head_dim

    kw = {
        "bias_shape": None,
        "dtype": config.dtype,
        "param_dtype": config.weight_dtype,
        "rngs": rngs,
    }
    self.query = nnx.Einsum(
        "...e,ehd->...hd",
        (config.emb_dim, self.num_query_heads, self.head_dim),
        kernel_metadata=param_metadata(s, "query", ("embed", "heads", "head_dim")),
        **kw,
    )
    self.key = nnx.Einsum(
        "...e,ehd->...hd",
        (config.emb_dim, self.num_kv_heads, self.head_dim),
        kernel_metadata=param_metadata(s, "key", ("embed", "kv_heads", "head_dim")),
        **kw,
    )
    self.value = nnx.Einsum(
        "...e,ehd->...hd",
        (config.emb_dim, self.num_kv_heads, self.head_dim),
        kernel_metadata=param_metadata(s, "value", ("embed", "kv_heads", "head_dim")),
        **kw,
    )
    self.out = nnx.Einsum(
        "...hd,hde->...e",
        (self.num_query_heads, self.head_dim, config.emb_dim),
        kernel_metadata=param_metadata(s, "out", ("heads", "head_dim", "embed")),
        **kw,
    )
    self.query_norm = nnx.RMSNorm(num_features=self.head_dim, **norm_kwargs(config, s, "query_norm", rngs))
    self.key_norm = nnx.RMSNorm(num_features=self.head_dim, **norm_kwargs(config, s, "key_norm", rngs))

  def __call__(
      self,
      inputs: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
  ) -> jax.Array:
    s = self.sharding
    is_default_positions = decoder_positions is None
    inputs = s.constrain(inputs, "attn_in", ("batch", "length", "embed"))
    query = checkpoint_name(self.query(inputs), "query_proj")
    key = checkpoint_name(self.key(inputs), "key_proj")
    value = checkpoint_name(self.value(inputs), "value_proj")

    query = self.query_norm(query)
    key = self.key_norm(key)

    if decoder_positions is None:
      batch, length = query.shape[:2]
      decoder_positions = s.constrain(
          jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32)[None, :], (batch, length)),
          "decoder_positions",
          ("batch", "length"),
      )
    query = apply_rope(
        query,
        decoder_positions,
        max_timescale=self.config.rope_max_timescale,
        min_timescale=self.config.rope_min_timescale,
    )
    key = apply_rope(
        key,
        decoder_positions,
        max_timescale=self.config.rope_max_timescale,
        min_timescale=self.config.rope_min_timescale,
    )
    query = query * (self.head_dim**-0.5)

    use_mask_positions = not is_default_positions and (decoder_segment_ids is not None or query.shape[1] != key.shape[1])
    attn_out = self.attention_kernel(
        query,
        key,
        value,
        segment_ids=decoder_segment_ids,
        positions=decoder_positions if use_mask_positions else None,
    )
    attn_out = s.constrain(attn_out.astype(self.config.dtype), "attention_out", ("batch", "length", "heads", "head_dim"))
    attn_out = checkpoint_name(attn_out, "context")
    return checkpoint_name(self.out(attn_out), "out_proj")


class Qwen3MoeRouter(nnx.Module):
  """Linear router projecting hidden states to per-expert logits (`gate.linear`)."""

  def __init__(self, config: Config, *, rngs: nnx.Rngs, sharding: Sharding):
    self.sharding = sharding
    init = nnx.initializers.variance_scaling(config.dense_init_scale, "fan_in", "truncated_normal")
    # Replicated over the expert dimension so every device has all expert logits.
    self.linear = nnx.Linear(
        config.emb_dim,
        config.num_experts,
        use_bias=False,
        dtype=config.dtype,
        param_dtype=config.weight_dtype,
        kernel_init=init,
        kernel_metadata=param_metadata(sharding, "gate", ("embed", None)),
        rngs=rngs,
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    logits = self.linear(x)
    return self.sharding.constrain(logits, "router_logits", ("batch", "length", None))


class Qwen3MoeBlock(nnx.Module):
  """Top-k softmax-routed sparse MoE block backed by `maxtext.m3.core.moe`."""

  def __init__(self, config: Config, *, rngs: nnx.Rngs, sharding: Sharding, moe: MoEConfig | None = None):
    self.config = config
    self.sharding = sharding
    s = sharding
    self.executor = m3_moe.resolve_executor(config, s, moe=moe, default_kernel="gmm_v2")
    self.gate = Qwen3MoeRouter(config, rngs=rngs, sharding=s)
    num_experts, emb, mlp = config.num_experts, config.emb_dim, config.moe_mlp_dim
    # Legacy's axes for the expert kernels (`layers/moe.py`: in_axis 0, out_axis 1).
    init = nnx.initializers.variance_scaling(config.dense_init_scale, "fan_in", "truncated_normal", in_axis=0, out_axis=1)
    wi_axes = ("experts", "expert_embed", "expert_mlp")
    self.wi_0 = nnx.Param(
        init(rngs.params(), (num_experts, emb, mlp), config.weight_dtype), **param_metadata(s, "wi_0", wi_axes)
    )
    self.wi_1 = nnx.Param(
        init(rngs.params(), (num_experts, emb, mlp), config.weight_dtype), **param_metadata(s, "wi_1", wi_axes)
    )
    self.wo = nnx.Param(
        init(rngs.params(), (num_experts, mlp, emb), config.weight_dtype),
        **param_metadata(s, "wo", ("experts", "expert_mlp", "expert_embed")),
    )

  def route(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Selects top-k experts per token and computes normalized softmax routing weights."""
    cfg = self.config
    logits = self.gate(x)
    top_k_logits, top_k_indices = jax.lax.top_k(logits, k=cfg.num_experts_per_tok)
    weights = jax.nn.softmax(top_k_logits.astype(jnp.float32), axis=-1).astype(cfg.dtype)
    return weights, top_k_indices

  def __call__(self, x: jax.Array) -> jax.Array:
    x = x.astype(self.config.dtype)
    weights, indices = self.route(x)
    out = self.executor(x, weights, indices, self.wi_0[...], self.wi_1[...], self.wo[...])
    return checkpoint_name(out, "mlpwo")


class Qwen3MoeDecoderLayer(nnx.Module):
  """Pre-norm Qwen3-MoE decoder layer: GQA with QK-norm followed by sparse MoE."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Sharding,
      moe: MoEConfig | None = None,
  ):
    self.config = config
    self.sharding = sharding
    self.pre_self_attention_layer_norm = nnx.RMSNorm(
        config.emb_dim, **norm_kwargs(config, sharding, "pre_self_attention_layer_norm", rngs)
    )
    self.self_attention = Qwen3MoeAttention(config, mesh, rngs=rngs, sharding=sharding)
    self.post_self_attention_layer_norm = nnx.RMSNorm(
        config.emb_dim, **norm_kwargs(config, sharding, "post_self_attention_layer_norm", rngs)
    )
    self.moe_block = Qwen3MoeBlock(config, rngs=rngs, sharding=sharding, moe=moe)

  def __call__(
      self,
      inputs: jax.Array,
      decoder_segment_ids: Optional[jax.Array] = None,
      decoder_positions: Optional[jax.Array] = None,
  ) -> jax.Array:
    inputs = self.sharding.constrain(inputs, "decoder_layer_input", ("batch", "length", "embed"))
    inputs = checkpoint_name(inputs, "decoder_layer_input")
    attn_out = self.self_attention(
        self.pre_self_attention_layer_norm(inputs),
        decoder_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
    )
    x = (inputs + attn_out).astype(self.config.dtype)
    moe_out = self.moe_block(self.post_self_attention_layer_norm(x))
    return (x + moe_out).astype(self.config.dtype)


class Qwen3MoeDecoder(nnx.Module):
  """Stack of Qwen3-MoE decoder layers, final RMSNorm, and untied output head."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Sharding,
      moe: MoEConfig | None = None,
  ):
    self.config = config
    self.sharding = sharding
    s = sharding
    self.layers = nnx.Sequential(
        *(Qwen3MoeDecoderLayer(config, mesh, rngs=rngs, sharding=s, moe=moe) for _ in range(config.num_decoder_layers))
    )
    self.decoder_norm = nnx.RMSNorm(config.emb_dim, **norm_kwargs(config, s, "decoder_norm", rngs))
    self.logits_dense = nnx.Linear(
        config.emb_dim,
        config.vocab_size,
        use_bias=False,
        dtype=jnp.float32 if config.logits_dot_in_fp32 else config.dtype,
        param_dtype=config.weight_dtype,
        kernel_metadata=param_metadata(s, "logits_dense", ("embed", "vocab")),
        rngs=rngs,
    )

  def apply_output_head(self, y: jax.Array) -> jax.Array:
    """Applies final decoder norm and untied output projection."""
    s = self.sharding
    y = s.constrain(y, "pre_logits", ("batch", "length", "embed"))
    logits = self.logits_dense(self.decoder_norm(y))
    logits = s.constrain(logits, "logits", ("batch", "length", "vocab"))
    if self.config.cast_logits_to_fp32:
      logits = logits.astype(jnp.float32)
    return logits

  def __call__(
      self,
      y: jax.Array,
      decoder_positions: Optional[jax.Array] = None,
      decoder_segment_ids: Optional[jax.Array] = None,
  ) -> jax.Array:
    y = self.layers(y, decoder_segment_ids=decoder_segment_ids, decoder_positions=decoder_positions)
    return self.apply_output_head(y)


class Qwen3MoeModel(nnx.Module):
  """Qwen3 sparse MoE language model."""

  def __init__(
      self,
      config: Config,
      mesh: Optional[Mesh] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Optional[Sharding] = None,
      moe: MoEConfig | None = None,
      **kwargs,
  ):
    """Builds the model.

    Args:
      config: Model configuration.
      mesh: Device mesh of the driver, stored for drivers that read `model.mesh`.
      rngs: NNX random number generators.
      sharding: Resolves logical axis names to the mesh; `DefaultSharding` if omitted.
      moe: Typed MoE executor settings (`TrainingConfig.moe`); None reads `config`'s legacy MoE settings.
      **kwargs: Ignored; accepted so every registered constructor takes the same call.
    """
    del kwargs
    if config.logits_via_embedding:
      raise ValueError("Qwen3-MoE has an untied output head; set logits_via_embedding=false.")
    unsupported = unsupported_settings(config)
    if unsupported:
      raise ValueError(f"m3 Qwen3-MoE does not implement {unsupported} yet.")
    ambient = jax.sharding.get_abstract_mesh()
    if sharding is None and not ambient.empty:
      check_mesh(ambient, QWEN3_MOE_MESH_AXES)
    self.config = config
    self.mesh = mesh
    self.sharding = sharding or DefaultSharding()
    self.token_embedder = nnx.Embed(
        config.vocab_size,
        config.emb_dim,
        dtype=config.dtype,
        param_dtype=config.weight_dtype,
        embedding_metadata=param_metadata(self.sharding, "token_embedder", ("vocab", "embed")),
        rngs=rngs,
    )
    self.decoder = Qwen3MoeDecoder(config, mesh, rngs=rngs, sharding=self.sharding, moe=moe)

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


def create_qwen3_moe_model(
    config: Config,
    mesh: Optional[Mesh] = None,
    *,
    rngs: Optional[nnx.Rngs] = None,
    **kwargs,
) -> Qwen3MoeModel:
  """Registry entry point; see `maxtext.m3.models.create_model`."""
  if rngs is None:
    rngs = nnx.Rngs(0)
  return Qwen3MoeModel(config, mesh, rngs=rngs, **kwargs)
