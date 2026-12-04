# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ming-Image-0.1-TinyV3 MLLM text path: the BailingMoeV3 language model as a text-conditioning encoder (Flax NNX).

Port of the text decoder of `BailingMoeV3VLForConditionalGeneration` (mllm `model_type: bailing_moe_v3_vl`). Its
`text_config` is the `BailingMoeV3Model` of the public `inclusionAI/Ming-3.0-audio-tiny` (`modeling_bailing_moe_v3.py`),
which is the reference for every layer here:

* layer `i` is gated MLA when `(i + 1) % layer_group_size == 0` (or in the trailing partial group), Kimi Delta Attention
  (KDA) otherwise;
* KDA (`BailingMoeV3KimiDeltaAttention`, `no_kda_lora`): q / k / v projections + causal depthwise short convolution
  (kernel `short_conv_kernel_size`) + SiLU, per-channel forget gate `kda_lower_bound * sigmoid(exp(A_log) * (f_proj(x) +
  dt_bias))` (`kda_safe_gate`; the plain KDA gate `-exp(A_log) * softplus(f_proj(x) + dt_bias)` without a lower bound),
  `beta = sigmoid(b_proj(x))`, L2-normalized q / k, the delta-rule recurrence (fla `naive_recurrent_kda`, computed with
  a token scan), then a sigmoid-gated RMSNorm (`o_norm`, gate `g_proj(x)`) and `o_proj`. The reference KDA ignores the
  attention mask; it is causal, so right padding never affects valid tokens;
* gated MLA (`BailingMoeV3MultiLatentAttention`): low-rank q (`q_a_proj` -> `q_a_layernorm` -> `q_b_proj`), compressed
  kv (`kv_a_proj_with_mqa` -> `kv_a_layernorm` -> `kv_b_proj`) with a shared rotary key, interleaved RoPE
  (`rope_interleave`) on the `qk_rope_head_dim` channels, softmax scale `qk_head_dim ** -0.5`, head-wise sigmoid output
  gate `g_proj` (`gated_attention_proj_granularity_type`), `dense` output projection;
* MLP: dense SwiGLU for the first `first_k_dense_replace` layers, then the BailingMoeV3 MoE (sigmoid router with
  `expert_bias` for selection, group-limited top-k, normalized top-k weights x `routed_scaling_factor`, shared experts
  of width `moe_shared_expert_intermediate_size * num_shared_experts`);
* `hidden_states[i]` semantics of HF (same as `BailingMoeV3Model(output_hidden_states=True)`): index 0 is the input
  embeddings, index i < num_layers the output of layer i - 1 (before any norm), index num_layers the final-normed
  output.

VL conventions. The public inclusionAI/Ling-3.2-air (`modeling_bailing_moe_v3_vl.py`, the same `bailing_moe_v3_vl` /
`qwen3_moe_vit` architecture) is the reference for the VL wrapper (1 and the edit inputs); the T2I generation glue
(2-4) has no public TinyV3 reference and follows Ming-Image-0.1-Design / the checkpoint's chat template:

1. 3D RoPE: the MLA rotary channels use the `video_rope` layout (`BailingMoeV3VLRotaryEmbedding.apply_video_rope`, also
   Design's `text_encoder_ming.py`) with the top-level `mrope_section` ([8, 12, 12]) and `rope_theta` of `text_config`:
   rotary frequency i (= channel pair (2i, 2i + 1) of V3's interleaved layout) takes its position from axis
   `video_rope_axes(mrope_section)[i]`: pairs 0..23 alternate h / w, pairs 24..31 use t. Positions: `get_t_scale_rope_index`
   (scale_factor 2), which equals the reference `BailingMoeV3VLModel.get_rope_index` (body-diagonal image positions).
   Text tokens have t = h = w, so for them this is exactly the 1D RoPE. KDA layers have no positional encoding.
2. The generation query block is Design's: `<|vision_start|>` (157158) + 256 x `<|image_pad|>` (157157, the
   `image_token_id`) + `<|vision_end|>` (157159); the conditioner's `query_tokens` replace the `<|image_pad|>`
   embeddings (`embed`), placed as a 1 x 256 image grid.
3. A single router (`mlp.gate`) for every token (the checkpoint has no `image_gate`, as the reference VL model);
   `image_mask` only selects the query-embedding slots.
4. Prompt: the TinyV3 `mllm/chat_template.jinja` rendered for one user turn with `add_generation_prompt=True` and the
   template defaults (no system message -> the template still emits `<role>SYSTEM</role>detailed thinking off`;
   `enable_thinking=False` -> the generation prompt ends with `\\n<think></think>`):
   `<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>{prompt}<|role_end|><role>ASSISTANT</role>
   \\n<think></think>` (no BOS), then the query block, then right padding with `pad_token_id` (156892,
   `<|endoftext|>`). For image editing the user turn is `[image, instruction]`, the image placeholder expanded to the
   vision encoder's tokens + a newline as the reference processor (`edit_prompt_text`, `build_edit_inputs`).

Also: the host-side T2I / edit input builders (`build_t2i_inputs`, `build_edit_inputs`), the prompt templates
(`format_t2i_prompt`, `format_edit_prompt`, `load_tokenizer`) and the HF -> MaxText parameter mapping
(`mllm_param_mapping`).
"""

from collections.abc import Sequence
import os
from typing import Any, Optional

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.m3.core.sharding import Sharding
from maxtext.m3.models.ming_image.text_encoder_ming import (
    MingExperts,
    MingGate,
    MingMLP,
    MingRMSNorm,
    _linear,
    attention_mask_4d,
    default_inv_freq,
    get_t_scale_rope_index,
    video_rope_cos_sin,
)
from maxtext.m3.models.wan.utils_wan import constrain, param_metadata

# NNX modules take model-specific `__call__` arguments; architecture kwargs mirror the HF configs.
# pylint: disable=arguments-differ,too-many-positional-arguments

BATCH = "activation_batch"
LENGTH = "activation_length"
EMBED = "activation_embed"
HEADS = "activation_heads"

# Top-level `mrope_section` of the TinyV3 mllm/config.json.
MROPE_SECTION = (8, 12, 12)

# `BailingMoeV3Config` defaults of the keys this port reads (the TinyV3 text_config omits some of them).
V3_DEFAULTS = {
    "hidden_act": "silu",
    "use_qkv_bias": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 600000.0,
    "rope_scaling": None,
    "pad_token_id": 156892,
    "num_shared_experts": 1,
    "n_group": 8,
    "topk_group": 4,
    "moe_shared_expert_intermediate_size": 512,
    "expert_swiglu_limit_list": None,
    "share_expert_swiglu_limit_list": None,
    "first_k_dense_replace": 1,
    "head_dim": 128,
    "routed_scaling_factor": 1.0,
    "layer_group_size": 5,
    "kv_lora_rank": 512,
    "q_lora_rank": None,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "qk_nope_head_dim": 128,
    "rope_interleave": True,
    "gated_attention_proj_granularity_type": None,
    "no_kda_lora": False,
    "kda_lower_bound": None,
    "short_conv_kernel_size": 4,
}

# T2I prompt: TinyV3 mllm/chat_template.jinja, one user turn, add_generation_prompt=True, template defaults.
T2I_TEMPLATE = (
    "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>{prompt}<|role_end|>"
    "<role>ASSISTANT</role>\n<think></think>"
)
# mllm/special_tokens_map.json.
BOS_TOKEN = "<|startoftext|>"
EOS_TOKEN = "<|role_end|>"
PAD_TOKEN = "<|endoftext|>"
PAD_TOKEN_ID = 156892
# Generation query block tokens (mllm/config.json `image_token_id`, `vision_start_token_id`, `vision_end_token_id`).
IMAGE_PATCH_TOKEN_ID = 157157
VISION_START_TOKEN_ID = 157158
VISION_END_TOKEN_ID = 157159
IMAGE_PAD_TOKEN = "<|image_pad|>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"


def text_cfg(config: dict) -> dict:
  """The BailingMoeV3 text config with `BailingMoeV3Config` defaults: `config["text_config"]` or `config` itself."""
  cfg = {**V3_DEFAULTS, **config.get("text_config", config)}
  cfg["head_dim"] = cfg["head_dim"] or cfg["hidden_size"] // cfg["num_attention_heads"]
  return cfg


def is_mla_layer(layer_idx: int, cfg: dict) -> bool:
  """`BailingMoeV3DecoderLayer.attention_layer_type == "attention"`."""
  group, num_layers = cfg["layer_group_size"], cfg["num_hidden_layers"]
  return (layer_idx + 1) % group == 0 or layer_idx >= num_layers // group * group


def is_moe_layer(layer_idx: int, cfg: dict) -> bool:
  return cfg.get("num_experts") is not None and layer_idx >= cfg["first_k_dense_replace"]


# ==============================================================================
# Building blocks
# ==============================================================================


def rope_interleave(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
  """`apply_rotary_pos_emb_interleave`: rotates channel pairs (2i, 2i + 1) by frequency i.

  Args:
    x: `[B, L, H, D]`.
    cos: `[B, L, D]` in the `cat(freqs, freqs)` layout (only the first `D // 2` entries are used, like the reference).
    sin: same as `cos`.
  """
  half = x.shape[-1] // 2
  c, s = cos[:, :, None, :half], sin[:, :, None, :half]
  pairs = x.reshape(*x.shape[:-1], half, 2)
  even, odd = pairs[..., 0], pairs[..., 1]
  return jnp.stack([even * c - odd * s, odd * c + even * s], axis=-1).reshape(x.shape)


def l2_normalize(x: jax.Array, eps: float = 1e-6) -> jax.Array:
  """fla `l2norm`: `x / sqrt(sum(x^2) + eps)` in float32."""
  x = x.astype(jnp.float32)
  return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + eps)


def kda_recurrence(q: jax.Array, k: jax.Array, v: jax.Array, g: jax.Array, beta: jax.Array) -> jax.Array:
  """fla `naive_recurrent_kda` from a zero state, float32 (q already scaled).

  `S_t = diag(exp(g_t)) S_{t-1}; S_t += beta_t k_t (v_t - k_t^T S_t)^T; o_t = q_t^T S_t`.

  Args:
    q, k: `[B, L, H, K]`, v: `[B, L, H, V]`, g: `[B, L, H, K]` log decay, beta: `[B, L, H]`.

  Returns:
    o `[B, L, H, V]` float32.
  """
  hp = jax.lax.Precision.HIGHEST
  batch, _, heads, dk = q.shape
  dv = v.shape[-1]

  def step(state, xs):
    q_t, k_t, v_t, g_t, b_t = xs
    state = state * jnp.exp(g_t)[..., None]
    kv_mem = jnp.einsum("bhk,bhkv->bhv", k_t, state, precision=hp)
    state = state + jnp.einsum("bhk,bhv->bhkv", k_t, b_t[..., None] * (v_t - kv_mem), precision=hp)
    return state, jnp.einsum("bhk,bhkv->bhv", q_t, state, precision=hp)

  xs = tuple(jnp.moveaxis(x.astype(jnp.float32), 1, 0) for x in (q, k, v, g, beta))
  _, o = jax.lax.scan(step, jnp.zeros((batch, heads, dk, dv), jnp.float32), xs)
  return jnp.moveaxis(o, 0, 1)


class MingShortConvolution(nnx.Module):
  """fla `ShortConvolution` (causal depthwise conv1d, no bias, SiLU). `weight` is `[kernel, channels]`.

  HF stores `[channels, 1, kernel]`; `out[t] = silu(sum_j weight[j] * x[t - kernel + 1 + j])` with zero history.
  """

  def __init__(self, channels: int, kernel_size: int, name: str, weights_dtype, *, rngs, sharding=None):
    self.weight = nnx.Param(
        nnx.initializers.normal(0.2)(rngs.params(), (kernel_size, channels), weights_dtype),
        **param_metadata(sharding, name, (None, "heads")),
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    """`[B, L, C]` -> `[B, L, C]` float32."""
    kernel_size, length = self.weight.shape[0], x.shape[1]
    w = self.weight[...].astype(jnp.float32)
    xp = jnp.pad(x.astype(jnp.float32), ((0, 0), (kernel_size - 1, 0), (0, 0)))
    out = sum(xp[:, j : j + length] * w[j] for j in range(kernel_size))
    return jax.nn.silu(out)


class MingGatedRMSNorm(nnx.Module):
  """fla `FusedRMSNormGated(activation="sigmoid")`: `rmsnorm(x) * weight * sigmoid(g)`, float32 math."""

  def __init__(self, dim: int, eps: float, weights_dtype=jnp.float32, sharding: Sharding | None = None):
    self.eps = eps
    self.weight = nnx.Param(jnp.ones((dim,), weights_dtype), **param_metadata(sharding, "norm_scale", ("norm",)))

  def __call__(self, x: jax.Array, gate: jax.Array) -> jax.Array:
    x32 = x.astype(jnp.float32)
    y = x32 * jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + self.eps)
    return y * self.weight[...].astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))


# ==============================================================================
# BailingMoeV3 attention
# ==============================================================================


class MingKimiDeltaAttention(nnx.Module):
  """`BailingMoeV3KimiDeltaAttention` (prefill, no cache; the attention mask is ignored like the reference)."""

  def __init__(self, cfg: dict, *, dtype, weights_dtype, precision, rngs, sharding=None):
    hidden = cfg["hidden_size"]
    self.num_heads, self.head_dim = cfg["num_attention_heads"], cfg["head_dim"]
    proj = self.num_heads * self.head_dim
    self.no_kda_lora = bool(cfg["no_kda_lora"])
    self.lower_bound = cfg["kda_lower_bound"]
    self.dtype = dtype
    self.sharding = sharding
    kw = {"use_bias": False, "dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs}
    kw["sharding"] = sharding
    for name in ("q", "k", "v"):
      setattr(self, f"{name}_proj", _linear(hidden, proj, f"kda_{name}", ("embed", "heads"), **kw))
    kernel = cfg["short_conv_kernel_size"]
    self.q_conv1d = MingShortConvolution(proj, kernel, "kda_q_conv", weights_dtype, rngs=rngs, sharding=sharding)
    self.k_conv1d = MingShortConvolution(proj, kernel, "kda_k_conv", weights_dtype, rngs=rngs, sharding=sharding)
    self.v_conv1d = MingShortConvolution(proj, kernel, "kda_v_conv", weights_dtype, rngs=rngs, sharding=sharding)
    a_log = jnp.log(jax.random.uniform(rngs.params(), (self.num_heads,), jnp.float32, 1.0, 16.0))
    self.A_log = nnx.Param(a_log, **param_metadata(sharding, "kda_a_log", ("heads",)))  # pylint: disable=invalid-name
    self.dt_bias = nnx.Param(jnp.zeros((proj,), jnp.float32), **param_metadata(sharding, "kda_dt_bias", ("heads",)))
    for name in ("f", "g"):
      if self.no_kda_lora:
        setattr(self, f"{name}_proj", _linear(hidden, proj, f"kda_{name}", ("embed", "heads"), **kw))
      else:
        setattr(self, f"{name}_a_proj", _linear(hidden, self.head_dim, f"kda_{name}_a", ("embed", None), **kw))
        setattr(self, f"{name}_b_proj", _linear(self.head_dim, proj, f"kda_{name}_b", (None, "heads"), **kw))
    self.b_proj = _linear(hidden, self.num_heads, "kda_beta", ("embed", "heads"), **kw)
    self.o_norm = MingGatedRMSNorm(self.head_dim, cfg["rms_norm_eps"], weights_dtype, sharding)
    self.o_proj = _linear(proj, hidden, "kda_out", ("heads", "embed"), **kw)

  def _lowrank(self, name: str, x: jax.Array) -> jax.Array:
    if self.no_kda_lora:
      return getattr(self, f"{name}_proj")(x)
    return getattr(self, f"{name}_b_proj")(getattr(self, f"{name}_a_proj")(x))

  def _heads(self, x: jax.Array) -> jax.Array:
    x = x.reshape(*x.shape[:2], self.num_heads, self.head_dim)
    return constrain(self.sharding, x, "kda_heads", (BATCH, LENGTH, HEADS, None))

  def __call__(self, x: jax.Array) -> jax.Array:
    batch, length, _ = x.shape
    q = self._heads(self.q_conv1d(self.q_proj(x)))
    k = self._heads(self.k_conv1d(self.k_proj(x)))
    v = self._heads(self.v_conv1d(self.v_proj(x)))
    g = self._heads(self._lowrank("f", x)).astype(jnp.float32)
    g = g + self.dt_bias[...].astype(jnp.float32).reshape(self.num_heads, self.head_dim)
    a = jnp.exp(self.A_log[...].astype(jnp.float32))[:, None]
    if self.lower_bound is not None:  # fla `naive_kda_lowerbound_gate`.
      g = self.lower_bound * jax.nn.sigmoid(a * g)
    else:  # fla `naive_kda_gate`.
      g = -a * jax.nn.softplus(g)
    beta = jax.nn.sigmoid(self.b_proj(x).astype(jnp.float32))
    q = l2_normalize(q) * (self.head_dim**-0.5)
    k = l2_normalize(k)
    o = kda_recurrence(q, k, v, g, beta)
    o = self.o_norm(o, self._heads(self._lowrank("g", x)))
    return self.o_proj(o.astype(self.dtype).reshape(batch, length, self.num_heads * self.head_dim))


class MingMLA(nnx.Module):
  """`BailingMoeV3MultiLatentAttention` (eager, no cache) with interleaved 3D RoPE and the head-wise output gate."""

  def __init__(self, cfg: dict, *, dtype, weights_dtype, precision, rngs, sharding=None):
    hidden = cfg["hidden_size"]
    self.num_heads = cfg["num_attention_heads"]
    self.nope, self.rope, self.v_dim = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    self.qk_dim = self.nope + self.rope
    self.kv_lora_rank = cfg["kv_lora_rank"]
    self.q_lora_rank = cfg["q_lora_rank"]
    self.gate_type = cfg["gated_attention_proj_granularity_type"]
    if (cfg.get("rope_scaling") or {}).get("mscale_all_dim"):
      raise NotImplementedError("YaRN mscale (rope_scaling.mscale_all_dim) is not supported.")
    self.scaling = self.qk_dim**-0.5
    self.precision = precision
    self.sharding = sharding
    bias = bool(cfg["use_qkv_bias"])
    kw = {"dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs, "sharding": sharding}
    h = self.num_heads
    if self.q_lora_rank is None:
      self.q_proj = _linear(hidden, h * self.qk_dim, "mla_q", ("embed", "heads"), use_bias=False, **kw)
    else:
      self.q_a_proj = _linear(hidden, self.q_lora_rank, "mla_q_a", ("embed", None), use_bias=bias, **kw)
      self.q_a_layernorm = MingRMSNorm(self.q_lora_rank, 1e-6, weights_dtype, sharding)
      self.q_b_proj = _linear(self.q_lora_rank, h * self.qk_dim, "mla_q_b", (None, "heads"), use_bias=False, **kw)
    self.kv_a_proj_with_mqa = _linear(
        hidden, self.kv_lora_rank + self.rope, "mla_kv_a", ("embed", None), use_bias=bias, **kw
    )
    self.kv_a_layernorm = MingRMSNorm(self.kv_lora_rank, 1e-6, weights_dtype, sharding)
    self.kv_b_proj = _linear(
        self.kv_lora_rank, h * (self.nope + self.v_dim), "mla_kv_b", (None, "heads"), use_bias=False, **kw
    )
    if self.gate_type == "head_wise":
      self.g_proj = _linear(hidden, h, "mla_gate", ("embed", "heads"), use_bias=False, **kw)
    elif self.gate_type == "element_wise":
      self.g_proj = _linear(hidden, h * self.v_dim, "mla_gate", ("embed", "heads"), use_bias=False, **kw)
    elif self.gate_type is not None:
      raise ValueError(f"Unknown gated_attention_proj_granularity_type {self.gate_type!r}")
    self.dense = _linear(h * self.v_dim, hidden, "attn_out", ("heads", "embed"), use_bias=bias, **kw)

  def __call__(self, x: jax.Array, cos: jax.Array, sin: jax.Array, mask: jax.Array) -> jax.Array:
    batch, length, _ = x.shape
    h = self.num_heads
    q = self.q_proj(x) if self.q_lora_rank is None else self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
    q = constrain(self.sharding, q.reshape(batch, length, h, self.qk_dim), "attn_heads", (BATCH, LENGTH, HEADS, None))
    compressed = self.kv_a_proj_with_mqa(x)
    k_pass, k_rot = compressed[..., : self.kv_lora_rank], compressed[..., self.kv_lora_rank :]
    kv = self.kv_b_proj(self.kv_a_layernorm(k_pass)).reshape(batch, length, h, self.nope + self.v_dim)
    kv = constrain(self.sharding, kv, "attn_heads", (BATCH, LENGTH, HEADS, None))
    k_nope, value = kv[..., : self.nope], kv[..., self.nope :]
    q_rot = rope_interleave(q[..., self.nope :], cos, sin)
    k_rot = rope_interleave(k_rot[:, :, None, :], cos, sin)
    query = jnp.concatenate([q[..., : self.nope], q_rot], axis=-1)
    key = jnp.concatenate([k_nope, jnp.broadcast_to(k_rot, (batch, length, h, self.rope))], axis=-1)
    scores = jnp.einsum("bqhd,bkhd->bhqk", query, key, precision=self.precision) * self.scaling
    scores = jnp.where(mask, scores.astype(jnp.float32), jnp.finfo(jnp.float32).min)
    weights = jax.nn.softmax(scores, axis=-1).astype(value.dtype)
    out = jnp.einsum("bhqk,bkhd->bqhd", weights, value, precision=self.precision)
    if self.gate_type is not None:
      gate = jax.nn.sigmoid(self.g_proj(x).astype(jnp.float32))
      gate = gate[..., None] if self.gate_type == "head_wise" else gate.reshape(batch, length, h, self.v_dim)
      out = (out.astype(jnp.float32) * gate).astype(out.dtype)
    out = constrain(self.sharding, out, "attn_heads", (BATCH, LENGTH, HEADS, None))
    return self.dense(out.reshape(batch, length, h * self.v_dim))


# ==============================================================================
# BailingMoeV3 layers
# ==============================================================================


class MingSparseMoeBlockV3(nnx.Module):
  """`BailingMoeV3SparseMoeBlock` (eval): routed experts (single `gate`) + shared experts."""

  def __init__(self, cfg: dict, *, dtype, weights_dtype, precision, rngs, sharding=None):
    kw = {"dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs, "sharding": sharding}
    self.experts = MingExperts(cfg, **kw)
    self.gate = MingGate(cfg, rngs=rngs, sharding=sharding)
    self.has_shared_experts = cfg["num_shared_experts"] is not None
    if self.has_shared_experts:
      shared = cfg["moe_shared_expert_intermediate_size"] * cfg["num_shared_experts"]
      self.shared_experts = MingMLP(cfg["hidden_size"], shared, **kw)

  def __call__(self, x: jax.Array) -> jax.Array:
    batch, length, hidden = x.shape
    x_flat = x.reshape(-1, hidden)
    topk_idx, topk_weight = self.gate(x_flat)
    out = self.experts(x_flat, topk_idx, topk_weight).reshape(batch, length, hidden)
    if self.has_shared_experts:
      out = out + self.shared_experts(x)
    return out


class MingDecoderLayerV3(nnx.Module):
  """`BailingMoeV3DecoderLayer`: pre-norm (KDA | gated MLA) and (dense | MoE) MLP residual blocks."""

  def __init__(self, cfg: dict, layer_idx: int, *, dtype, weights_dtype, precision, rngs, sharding=None):
    kw = {"dtype": dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs, "sharding": sharding}
    self.sharding = sharding
    self.is_mla = is_mla_layer(layer_idx, cfg)
    self.attention = MingMLA(cfg, **kw) if self.is_mla else MingKimiDeltaAttention(cfg, **kw)
    self.is_moe = is_moe_layer(layer_idx, cfg)
    if self.is_moe:
      self.mlp = MingSparseMoeBlockV3(cfg, **kw)
    else:
      self.mlp = MingMLP(cfg["hidden_size"], cfg["intermediate_size"], **kw)
    eps = cfg["rms_norm_eps"]
    self.input_layernorm = MingRMSNorm(cfg["hidden_size"], eps, weights_dtype, sharding)
    self.post_attention_layernorm = MingRMSNorm(cfg["hidden_size"], eps, weights_dtype, sharding)

  def __call__(self, x, cos, sin, mask):
    hidden = self.input_layernorm(x)
    x = x + (self.attention(hidden, cos, sin, mask) if self.is_mla else self.attention(hidden))
    x = constrain(self.sharding, x, "residual", (BATCH, LENGTH, EMBED))
    x = x + self.mlp(self.post_attention_layernorm(x))
    return constrain(self.sharding, x, "residual", (BATCH, LENGTH, EMBED))


class MingTextEncoderV3(nnx.Module):
  """Flax NNX port of the Ming-Image-0.1-TinyV3 MLLM language model (BailingMoeV3, text path) for T2I conditioning.

  `MingTextEncoderV3(text_config=<mllm/config.json "text_config">, mrope_section=<top-level "mrope_section">, rngs=...)`
  matches the config stored by the checkpoint converter. NNX param paths mirror the HF keys `model.<path>` (linear
  kernels transposed, short-conv weights `[kernel, channels]`, experts stacked `[E, in, out]`, router weight
  `[hidden, E]`). Same call contract as `MingTextEncoder` (Design).

  Sharding (`sharding=None`: no annotations, for CPU / conversion): parameter logical axes `vocab`, `embed`, `heads`
  (KDA channels / heads, MLA heads), `mlp`, `expert`, `norm` (low-rank MLA dims, short-conv taps and router expert dims
  replicated); activation axes `activation_batch`, `activation_length`, `activation_embed`, `activation_heads`,
  `activation_mlp`.
  """

  def __init__(
      self,
      text_config: dict,
      mrope_section: Sequence[int] = MROPE_SECTION,
      dtype: jnp.dtype = jnp.float32,
      weights_dtype: jnp.dtype = jnp.float32,
      precision: Optional[jax.lax.Precision] = None,
      *,
      rngs: nnx.Rngs,
      sharding: Sharding | None = None,
  ):
    cfg = text_cfg(text_config)
    rope_scaling = cfg["rope_scaling"] or {}
    if rope_scaling.get("rope_type", rope_scaling.get("type", "default")) != "default":
      raise NotImplementedError(f"Only default RoPE is supported, got rope_scaling={rope_scaling!r}.")
    if not cfg["rope_interleave"]:
      raise NotImplementedError("Only rope_interleave=True is supported (the reference fails otherwise).")
    if cfg["expert_swiglu_limit_list"] or cfg["share_expert_swiglu_limit_list"]:
      raise NotImplementedError("SwiGLU limits are not supported.")
    if cfg["hidden_act"] != "silu":
      raise NotImplementedError(f"Only silu MLPs are supported, got {cfg['hidden_act']!r}.")
    self.mrope_section = tuple(int(s) for s in mrope_section)
    if 2 * sum(self.mrope_section) != cfg["qk_rope_head_dim"]:
      raise ValueError(f"2 * sum(mrope_section={self.mrope_section}) != qk_rope_head_dim={cfg['qk_rope_head_dim']}")
    self.dtype = jnp.dtype(dtype)
    self.sharding = sharding
    weights_dtype = jnp.dtype(weights_dtype)
    self.vocab_size = cfg["vocab_size"]
    self.hidden_size = cfg["hidden_size"]
    self.num_layers = cfg["num_hidden_layers"]
    self.rope_theta = float(cfg["rope_theta"])
    self.rope_dim = cfg["qk_rope_head_dim"]
    self.word_embeddings = nnx.Embed(
        self.vocab_size,
        self.hidden_size,
        dtype=self.dtype,
        param_dtype=weights_dtype,
        embedding_init=nnx.initializers.normal(0.02),
        embedding_metadata=param_metadata(sharding, "word_embeddings", ("vocab", "embed")),
        rngs=rngs,
    )
    kw = {"dtype": self.dtype, "weights_dtype": weights_dtype, "precision": precision, "rngs": rngs}
    self.layers = nnx.List([MingDecoderLayerV3(cfg, i, sharding=sharding, **kw) for i in range(self.num_layers)])
    self.norm = MingRMSNorm(self.hidden_size, cfg["rms_norm_eps"], weights_dtype, sharding)

  def embed(
      self,
      input_ids: jax.Array,
      image_mask: Optional[jax.Array] = None,
      query_embeds: Optional[jax.Array] = None,
      vision_mask: Optional[jax.Array] = None,
      vision_embeds: Optional[jax.Array] = None,
  ) -> jax.Array:
    """Word embeddings with the k-th `image_mask` position of each row replaced by `query_embeds[k]`.

    `query_embeds` is `[Q, hidden]` (shared by every sample) or per-sample `[B, Q, hidden]`. Likewise the k-th
    `vision_mask` position takes `vision_embeds[k]` (`[N, hidden]` or `[B, N, hidden]`: an input image's
    `MingVisionEncoderV3` embeddings, as the reference `masked_scatter` into the `<|image_pad|>` slots).
    """
    input_ids = jnp.clip(input_ids, 0, self.vocab_size - 1)
    x = self.word_embeddings(input_ids)
    for mask, values in ((image_mask, query_embeds), (vision_mask, vision_embeds)):
      if values is None or mask is None:
        continue
      mask = mask.astype(jnp.bool_)
      num = values.shape[-2]
      slot = jnp.clip(jnp.cumsum(mask, axis=-1) - 1, 0, num - 1)
      if values.ndim == 2:
        injected = values[slot]
      else:
        injected = jnp.take_along_axis(values, slot[..., None], axis=1)
      x = jnp.where(mask[..., None], injected.astype(x.dtype), x)
    return x

  def __call__(
      self,
      input_ids: jax.Array,
      position_ids: jax.Array,
      attention_mask: Optional[jax.Array] = None,
      image_mask: Optional[jax.Array] = None,
      query_embeds: Optional[jax.Array] = None,
      output_layers: Sequence[int] = (6, 14, 24),
      inputs_embeds: Optional[jax.Array] = None,
      vision_mask: Optional[jax.Array] = None,
      vision_embeds: Optional[jax.Array] = None,
  ) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Runs the LLM and returns `(tuple(hidden_states[i] for i in output_layers), hidden_states[-1])`.

    Args:
      input_ids: `[B, L]` token ids (from `build_t2i_inputs` / `build_edit_inputs`).
      position_ids: `[3, B, L]` (t, h, w) positions (from `build_t2i_inputs`); only the MLA layers use them.
      attention_mask: `[B, L]`, nonzero for real tokens; key-padding + causal mask of the MLA layers (KDA is causal and
        ignores it, like the reference). Defaults to all ones.
      image_mask: `[B, L]` bool, positions of the query tokens whose embeddings come from `query_embeds`.
      query_embeds: `[Q, hidden]` (the conditioner's `query_tokens`) or `[B, Q, hidden]`.
      output_layers: HF `hidden_states` indices to return (0 = embeddings, i = output of layer i - 1, num_layers =
        output after the final norm; negative indices count from the end like python).
      inputs_embeds: optional precomputed `[B, L, hidden]` embeddings (skips `embed`).
      vision_mask: `[B, L]` bool, positions of an input image's `<|image_pad|>` tokens (image editing).
      vision_embeds: `[N, hidden]` or `[B, N, hidden]` input-image embeddings (`MingVisionEncoderV3`).

    Returns:
      (selected hidden states, last hidden state after the final norm), each `[B, L, hidden]`.
    """
    if attention_mask is None:
      attention_mask = jnp.ones(input_ids.shape, dtype=jnp.bool_)
    if inputs_embeds is None:
      x = self.embed(input_ids, image_mask, query_embeds, vision_mask, vision_embeds)
    else:
      x = inputs_embeds.astype(self.dtype)
    x = constrain(self.sharding, x, "residual", (BATCH, LENGTH, EMBED))
    inv_freq = default_inv_freq(self.rope_theta, self.rope_dim)
    cos, sin = video_rope_cos_sin(position_ids, inv_freq, self.mrope_section, self.dtype)
    mask = attention_mask_4d(attention_mask, causal=True)
    wanted = {i % (self.num_layers + 1) for i in output_layers}
    hidden_states = {0: x} if 0 in wanted else {}
    for i, layer in enumerate(self.layers):
      x = layer(x, cos, sin, mask)
      if i + 1 in wanted and i + 1 < self.num_layers:
        hidden_states[i + 1] = x
    last = self.norm(x)
    hidden_states[self.num_layers] = last
    return tuple(hidden_states[i % (self.num_layers + 1)] for i in output_layers), last


# ==============================================================================
# Host-side T2I inputs (numpy)
# ==============================================================================


def _special_tokens(config: dict) -> tuple[int, int, int, int]:
  """(patch, start, end, pad) token ids from mllm/config.json (top level + text_config) or a bare text_config."""
  cfg = config.get("text_config", config)
  patch = config.get("image_token_id", cfg.get("image_patch_token", IMAGE_PATCH_TOKEN_ID))
  start = config.get("vision_start_token_id", cfg.get("image_start_token", patch + 1))
  end = config.get("vision_end_token_id", cfg.get("image_end_token", patch + 2))
  pad = cfg.get("pad_token_id", PAD_TOKEN_ID)
  return int(patch), int(start), int(end), int(pad)


def build_t2i_inputs(token_ids: Sequence[int], max_length: int, config: dict, img_gen_scales=(16,)) -> dict:
  """Per-sample LLM inputs of the T2I condition path, padded to the static `max_length` (best-effort convention).

  The prompt is followed, per scale s, by `<|vision_start|>`, s*s `<|image_pad|>` and `<|vision_end|>`, then right
  padding (`pad_token_id`). Positions follow Ming-Image-0.1-Design (`get_t_scale_rope_index` with each scale's query
  block as a 1 x (s*s) image grid). Trailing padding never changes the valid outputs (causal KDA / MLA, per-token
  MoE), so the static length is exact.

  Args:
    token_ids: prompt token ids after the chat template (`format_t2i_prompt`), without padding.
    max_length: static sequence length L (>= len(token_ids) + sum(s*s + 2)).
    config: mllm/config.json (top-level token ids + "text_config") or its "text_config".
    img_gen_scales: `img_gen_scales` of mlp/config.json.

  Returns:
    numpy dict: `input_ids [L]` int32, `attention_mask [L]` int32, `position_ids [3, L]` int32, `image_mask [L]`
    bool (query-token slots), `gen_mask [L]` bool (query-token positions whose last hidden state feeds `proj_in`),
    `prompt_mask [L]` bool (the prompt tokens).
  """
  patch, start, end, pad_id = _special_tokens(config)
  token_ids = [int(t) for t in token_ids]
  n = len(token_ids)
  gen_ids, gen = [], []
  for s in img_gen_scales:
    gen_ids += [start] + [patch] * (s * s) + [end]
    gen += [False] + [True] * (s * s) + [False]
  valid = n + len(gen_ids)
  if valid > max_length:
    raise ValueError(f"Prompt of {n} tokens + {len(gen_ids)} generation tokens exceeds max_length={max_length}.")
  pad = max_length - valid
  input_ids = np.asarray(token_ids + gen_ids + [pad_id] * pad, dtype=np.int32)
  attention_mask = np.asarray([1] * valid + [0] * pad, dtype=np.int32)
  gen_mask = np.asarray([False] * n + gen + [False] * pad)
  prompt_mask = np.asarray([True] * n + [False] * (max_length - n))
  image_mask = np.asarray([False] * n + gen + [False] * pad)
  grid = [[1, 2, s * s * 2] for s in img_gen_scales]  # A 1 x (s*s) row of patches after the 2x2 spatial merge.
  position_ids = get_t_scale_rope_index(
      input_ids[None], attention_mask[None], grid, image_start_token=start, image_patch_token=patch, spatial_merge_size=2
  )[:, 0]
  return {
      "input_ids": input_ids,
      "attention_mask": attention_mask,
      "position_ids": position_ids,
      "image_mask": image_mask,
      "gen_mask": gen_mask,
      "prompt_mask": prompt_mask,
  }


def t2i_prompt_text(prompt: str) -> str:
  """The T2I chat text: TinyV3 `chat_template.jinja` for one user turn, `add_generation_prompt=True`, no thinking."""
  return T2I_TEMPLATE.format(prompt=prompt)


def edit_prompt_text(prompt: str, num_image_tokens: int) -> str:
  """The image-edit chat text: one user turn with the input image first, then the instruction.

  As the BailingMoeV3VL processor (`processing_bailingmm2.BailingMM2Processor` of inclusionAI/LingSante-3.1-air-VL):
  the template's `<|vision_start|><|image_pad|><|vision_end|>` placeholder is expanded to `num_image_tokens` (merged
  ViT tokens) `<|image_pad|>` followed by a newline.
  """
  image = VISION_START_TOKEN + IMAGE_PAD_TOKEN * num_image_tokens + VISION_END_TOKEN + "\n"
  return T2I_TEMPLATE.format(prompt=image + prompt)


def build_edit_inputs(
    token_ids: Sequence[int],
    max_length: int,
    config: dict,
    image_grid_thw: Sequence[int],
    img_gen_scales=(16,),
    spatial_merge_size: int = 2,
) -> dict:
  """`build_t2i_inputs` for an edit prompt (`format_edit_prompt`) holding one input image's `<|image_pad|>` tokens.

  Positions: `get_t_scale_rope_index` over [input image grid, query grids], i.e. the BailingMoeV3VL `get_rope_index`
  body-diagonal layout for the input image (inclusionAI/Ling-3.2-air `modeling_bailing_moe_v3_vl.py`). Masks:
  `vision_mask` marks the input-image slots (filled with the vision encoder's embeddings), `image_mask` / `gen_mask`
  the query slots, and `prompt_mask` every token before the query block, image tokens included (the directvlm
  condition of the Ming-Image edit path reads all of them).
  """
  patch, start, end, pad_id = _special_tokens(config)
  token_ids = [int(t) for t in token_ids]
  n = len(token_ids)
  num_image_tokens = int(np.prod(image_grid_thw)) // spatial_merge_size**2
  vision = [t == patch for t in token_ids]
  if sum(vision) != num_image_tokens:
    raise ValueError(
        f"The prompt has {sum(vision)} image tokens, the image grid {image_grid_thw} needs {num_image_tokens}."
    )
  gen_ids, gen = [], []
  for s in img_gen_scales:
    gen_ids += [start] + [patch] * (s * s) + [end]
    gen += [False] + [True] * (s * s) + [False]
  valid = n + len(gen_ids)
  if valid > max_length:
    raise ValueError(f"Prompt of {n} tokens + {len(gen_ids)} generation tokens exceeds max_length={max_length}.")
  pad = max_length - valid
  input_ids = np.asarray(token_ids + gen_ids + [pad_id] * pad, dtype=np.int32)
  attention_mask = np.asarray([1] * valid + [0] * pad, dtype=np.int32)
  gen_mask = np.asarray([False] * n + gen + [False] * pad)
  grids = [list(image_grid_thw)] + [[1, 2, s * s * 2] for s in img_gen_scales]
  position_ids = get_t_scale_rope_index(
      input_ids[None],
      attention_mask[None],
      grids,
      image_start_token=start,
      image_patch_token=patch,
      spatial_merge_size=spatial_merge_size,
  )[:, 0]
  return {
      "input_ids": input_ids,
      "attention_mask": attention_mask,
      "position_ids": position_ids,
      "image_mask": gen_mask.copy(),
      "gen_mask": gen_mask,
      "prompt_mask": np.asarray([True] * n + [False] * (max_length - n)),
      "vision_mask": np.asarray(vision + [False] * (max_length - n)),
  }


def load_tokenizer(mllm_dir: str):
  """The TinyV3 tokenizer (`PreTrainedTokenizerFast`, no added BOS / EOS) from `mllm/tokenizer.json`."""
  import transformers  # pylint: disable=import-outside-toplevel

  return transformers.PreTrainedTokenizerFast(
      tokenizer_file=os.path.join(mllm_dir, "tokenizer.json"),
      bos_token=BOS_TOKEN,
      eos_token=EOS_TOKEN,
      pad_token=PAD_TOKEN,
      cls_token="[CLS]",
  )


def format_t2i_prompt(prompt: str, tokenizer: Any) -> list[int]:
  """Token ids of `prompt` after the T2I chat template (without the generation query block)."""
  return list(tokenizer(t2i_prompt_text(prompt), add_special_tokens=False)["input_ids"])


def format_edit_prompt(prompt: str, num_image_tokens: int, tokenizer: Any) -> list[int]:
  """Token ids of the edit chat text (`edit_prompt_text`), without the generation query block."""
  return list(tokenizer(edit_prompt_text(prompt, num_image_tokens), add_special_tokens=False)["input_ids"])


# ==============================================================================
# HF -> MaxText parameter mapping
# ==============================================================================


def mllm_param_mapping(hf_config: dict) -> tuple[dict, dict]:
  """`({maxtext_key: hf_key | [hf_keys]}, {maxtext_key: hook})` for `MingTextEncoderV3` from the mllm checkpoint.

  `hf_config` is `{"text_config": {...}, ...}` (the converter's `model_init_config`) or the text config itself. List
  values (stacked experts) are stacked along axis 0 by the converter; hooks see each list entry with
  `target_shape[1:]`. The vision tower (`model.visual.*`), `linear_proj.*`, `lm_head` and any MTP layers are skipped.
  """
  cfg = text_cfg(hf_config)
  mapping, hooks = {}, {}

  def transpose(x, target_shape):
    del target_shape
    return x.T

  def conv(x, target_shape):  # [C, 1, K] -> [K, C]
    del target_shape
    return x[:, 0, :].T

  def add(key, hf, hook=None):
    mapping[key] = hf
    if hook is not None:
      hooks[key] = hook

  def linear(mt, hf, bias=False):
    add(f"{mt}-kernel", f"{hf}.weight", transpose)
    if bias:
      add(f"{mt}-bias", f"{hf}.bias")

  add("word_embeddings-embedding", "model.word_embeddings.weight")
  add("norm-weight", "model.norm.weight")
  qkv_bias = bool(cfg["use_qkv_bias"])
  for i in range(cfg["num_hidden_layers"]):
    mt, hf = f"layers-{i}", f"model.layers.{i}"
    for norm in ("input_layernorm", "post_attention_layernorm"):
      add(f"{mt}-{norm}-weight", f"{hf}.{norm}.weight")
    at_mt, at_hf = f"{mt}-attention", f"{hf}.attention"
    if is_mla_layer(i, cfg):
      if cfg["q_lora_rank"] is None:
        linear(f"{at_mt}-q_proj", f"{at_hf}.q_proj")
      else:
        linear(f"{at_mt}-q_a_proj", f"{at_hf}.q_a_proj", qkv_bias)
        add(f"{at_mt}-q_a_layernorm-weight", f"{at_hf}.q_a_layernorm.weight")
        linear(f"{at_mt}-q_b_proj", f"{at_hf}.q_b_proj")
      linear(f"{at_mt}-kv_a_proj_with_mqa", f"{at_hf}.kv_a_proj_with_mqa", qkv_bias)
      add(f"{at_mt}-kv_a_layernorm-weight", f"{at_hf}.kv_a_layernorm.weight")
      linear(f"{at_mt}-kv_b_proj", f"{at_hf}.kv_b_proj")
      if cfg["gated_attention_proj_granularity_type"] is not None:
        linear(f"{at_mt}-g_proj", f"{at_hf}.g_proj")
      linear(f"{at_mt}-dense", f"{at_hf}.dense", qkv_bias)
    else:
      names = ["q_proj", "k_proj", "v_proj", "b_proj", "o_proj"]
      names += ["f_proj", "g_proj"] if cfg["no_kda_lora"] else ["f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj"]
      for name in names:
        linear(f"{at_mt}-{name}", f"{at_hf}.{name}")
      for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        add(f"{at_mt}-{name}-weight", f"{at_hf}.{name}.weight", conv)
      add(f"{at_mt}-A_log", f"{at_hf}.A_log")
      add(f"{at_mt}-dt_bias", f"{at_hf}.dt_bias")
      add(f"{at_mt}-o_norm-weight", f"{at_hf}.o_norm.weight")
    if is_moe_layer(i, cfg):
      add(f"{mt}-mlp-gate-weight", f"{hf}.mlp.gate.weight", transpose)
      add(f"{mt}-mlp-gate-expert_bias", f"{hf}.mlp.gate.expert_bias")
      for proj in ("gate_proj", "up_proj", "down_proj"):
        experts = [f"{hf}.mlp.experts.{e}.{proj}.weight" for e in range(cfg["num_experts"])]
        add(f"{mt}-mlp-experts-{proj}", experts, transpose)
      mlp = ("mlp-shared_experts", "mlp.shared_experts") if cfg["num_shared_experts"] is not None else None
    else:
      mlp = ("mlp", "mlp")
    if mlp is not None:
      for proj in ("gate_proj", "up_proj", "down_proj"):
        linear(f"{mt}-{mlp[0]}-{proj}", f"{hf}.{mlp[1]}.{proj}")
  return mapping, hooks
