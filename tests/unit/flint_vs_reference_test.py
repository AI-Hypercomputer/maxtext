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

"""Unit and mini-model verification tests for MaxText Flint (`flint-v1.1`) vs PyTorch reference."""

from __future__ import annotations

import dataclasses
import os
import tempfile
import types
import unittest

import pytest

try:
  from safetensors.numpy import save_file as save_safetensors_np
  import torch
  from torch import nn
  import torch.nn.functional as F

  HAS_TORCH = True
except ImportError:
  HAS_TORCH = False

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import flax.traverse_util
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import optax

from maxtext.checkpoint_conversion.utils import hf_model_configs, hf_shape, load_dynamic, param_mapping, utils as ckpt_utils

from maxtext.common.common_types import (
    AttentionType,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    ShardMode,
)
from maxtext.configs import pyconfig
from maxtext.layers.attentions import Attention
from maxtext.layers.normalizations import RMSNorm
from maxtext.models import flint
from maxtext.utils import maxtext_utils, model_creation_utils, sharding
from maxtext.utils.globals import MAXTEXT_REPO_ROOT

BASE_CONFIG = os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")

# Tiny dimensions for fast CI execution while preserving the exact 49-layer Flint topology:
# 13 layers = 2 dense Full+NoPE prefix + 2x4 scanned MoE cycles [SWA, SWA, SWA, Full] + 3 MoE tail [SWA, SWA, Full].
EMB, Q_HEADS, KV_HEADS, HEAD_DIM = 32, 4, 2, 8
MLP_DIM, MOE_MLP_DIM, EXPERTS, TOPK, SHARED_EXPERTS = 48, 16, 4, 2, 2
CYCLE, FIRST_DENSE, SWA_WINDOW, VOCAB = 4, 2, 5, 64
MINI_LAYERS = 13
ATOL, RTOL = 2e-4, 1e-4


# ----------------------------------------------------------------------
# Self-contained PyTorch reference matching `transformers/main`:
# `src/transformers/models/flint/{configuration_flint,modeling_flint}.py`.
# Kept self-contained so CI runs all parity checks even before `transformers`
# ships `transformers.models.flint`.
# ----------------------------------------------------------------------
@dataclasses.dataclass
class FlintConfigPT:
  """PyTorch reference config matching `FlintConfig`."""

  vocab_size: int = VOCAB
  hidden_size: int = EMB
  intermediate_size: int = MLP_DIM
  moe_intermediate_size: int = MOE_MLP_DIM
  shared_expert_intermediate_size: int = SHARED_EXPERTS * MOE_MLP_DIM
  num_hidden_layers: int = MINI_LAYERS
  num_attention_heads: int = Q_HEADS
  num_key_value_heads: int = KV_HEADS
  head_dim: int = HEAD_DIM
  num_experts: int = EXPERTS
  num_experts_per_tok: int = TOPK
  norm_topk_prob: bool = True
  sliding_window: int = SWA_WINDOW
  rms_norm_eps: float = 1e-6
  rope_theta: float = 10000.0
  first_num_dense_layers: int = FIRST_DENSE
  cycle_interval: int = CYCLE

  @property
  def layer_types(self) -> list[str]:
    """Per-layer attention types: full on dense prefix, every 4th MoE layer, and final layer."""
    types_list = []
    for i in range(self.num_hidden_layers):
      is_full = (
          i < self.first_num_dense_layers
          or i == self.num_hidden_layers - 1
          or (i - self.first_num_dense_layers) % self.cycle_interval == self.cycle_interval - 1
      )
      types_list.append("full_attention" if is_full else "sliding_attention")
    return types_list

  @property
  def mlp_only_layers(self) -> list[int]:
    """Dense MLP layer indices."""
    return list(range(min(self.num_hidden_layers, self.first_num_dense_layers)))


if HAS_TORCH:

  class FlintRMSNormPT(nn.Module):
    """Exact match to `FlintRMSNorm`: fp32 variance and fp32 weight multiply before output cast."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
      super().__init__()
      self.weight = nn.Parameter(torch.ones(hidden_size))
      self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      input_dtype = hidden_states.dtype
      x = hidden_states.to(torch.float32)
      variance = x.pow(2).mean(-1, keepdim=True)
      x = x * torch.rsqrt(variance + self.variance_epsilon)
      return (self.weight.to(torch.float32) * x).to(input_dtype)

  class FlintMLPPT(nn.Module):
    """SwiGLU MLP without bias."""

    def __init__(self, hidden_size: int, intermediate_size: int):
      super().__init__()
      self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
      self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
      self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

  class FlintTopKRouterPT(nn.Module):
    """FP32 sigmoid top-k router with renormalization and optional forced routing."""

    def __init__(self, config: FlintConfigPT):
      super().__init__()
      self.top_k = config.num_experts_per_tok
      self.num_experts = config.num_experts
      self.norm_topk_prob = config.norm_topk_prob
      self.hidden_dim = config.hidden_size
      self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, forced_experts: torch.Tensor | None = None):
      """Computes fp32 router logits, normalized sigmoid top-k weights, and expert indices."""
      flat = hidden_states.reshape(-1, self.hidden_dim)
      router_logits = flat.float() @ self.weight.float().T
      probs = router_logits.sigmoid()
      if forced_experts is not None:
        selected_experts = forced_experts.reshape(-1, self.top_k).to(torch.long)
        valid = (selected_experts >= 0) & (selected_experts < self.num_experts)
        gather_idx = torch.where(valid, selected_experts, torch.zeros_like(selected_experts))
        routing_weights = torch.gather(probs, dim=-1, index=gather_idx)
        routing_weights = torch.where(valid, routing_weights, torch.zeros_like(routing_weights))
        if self.norm_topk_prob:
          denom = routing_weights.sum(dim=-1, keepdim=True)
          denom = torch.where(denom == 0, torch.ones_like(denom), denom)
          routing_weights = routing_weights / denom
      else:
        routing_weights, selected_experts = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
          routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
      return router_logits, routing_weights, selected_experts

  class FlintSparseMoeBlockPT(nn.Module):
    """Sigmoid-routed sparse MoE + always-active ungated shared expert."""

    def __init__(self, config: FlintConfigPT):
      super().__init__()
      self.num_experts = config.num_experts
      self.gate = FlintTopKRouterPT(config)
      self.experts = nn.ModuleList(
          [FlintMLPPT(config.hidden_size, config.moe_intermediate_size) for _ in range(config.num_experts)]
      )
      self.shared_expert = FlintMLPPT(config.hidden_size, config.shared_expert_intermediate_size)

    def forward(self, hidden_states: torch.Tensor, forced_experts: torch.Tensor | None = None) -> torch.Tensor:
      """Applies routed experts plus ungated shared expert."""
      batch_size, seq_len, hidden_dim = hidden_states.shape
      flat = hidden_states.reshape(-1, hidden_dim)
      _, routing_weights, selected_experts = self.gate(flat, forced_experts=forced_experts)
      out = torch.zeros_like(flat)
      for expert_idx in range(self.num_experts):
        mask = selected_experts == expert_idx
        if mask.any():
          token_idx, topk_pos = torch.where(mask)
          expert_out = self.experts[expert_idx](flat[token_idx])
          weighted = expert_out * routing_weights[token_idx, topk_pos, None].to(expert_out.dtype)
          out = out.index_add(0, token_idx, weighted.to(out.dtype))
      out = out + self.shared_expert(flat)
      return out.reshape(batch_size, seq_len, hidden_dim)

  def rotate_half_pt(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

  def compute_rope_pt(position_ids: torch.Tensor, head_dim: int, rope_theta: float, dtype: torch.dtype):
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = position_ids[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)

  def build_attention_mask_pt(
      seq_len: int,
      sliding_window: int | None,
      segment_ids: torch.Tensor | None = None,
      position_ids: torch.Tensor | None = None,
      batch_size: int = 1,
  ) -> torch.Tensor:
    """Builds `(B, 1, S, S)` additive fp32 causal / sliding-window / document mask matching MaxText."""
    q_idx = torch.arange(seq_len)[:, None]
    k_idx = torch.arange(seq_len)[None, :]
    allow = k_idx <= q_idx
    if sliding_window is not None:
      allow = allow & ((q_idx - k_idx) < sliding_window)
    allow = allow[None, None, :, :].expand(batch_size, 1, seq_len, seq_len).clone()
    if segment_ids is not None:
      seg_q = segment_ids[:, None, :, None]
      seg_k = segment_ids[:, None, None, :]
      allow = allow & (seg_q == seg_k) & (seg_q != 0) & (seg_k != 0)
    if position_ids is not None and segment_ids is not None:
      # Respect within-document positions when packed sequences are supplied.
      pos_q = position_ids[:, None, :, None]
      pos_k = position_ids[:, None, None, :]
      allow = allow & (pos_k <= pos_q)
      if sliding_window is not None:
        allow = allow & ((pos_q - pos_k) < sliding_window)
    mask = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=torch.float32)
    mask = mask.masked_fill(~allow, float("-inf"))
    return mask

  class FlintAttentionPT(nn.Module):
    """GQA attention with per-head QK RMSNorm, SWA+RoPE / Full+NoPE, and learned sinks."""

    def __init__(self, config: FlintConfigPT, layer_idx: int):
      super().__init__()
      self.layer_idx = layer_idx
      self.head_dim = config.head_dim
      self.num_heads = config.num_attention_heads
      self.num_kv_heads = config.num_key_value_heads
      self.num_kv_groups = self.num_heads // self.num_kv_heads
      self.scaling = self.head_dim**-0.5
      self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
      self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
      self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
      self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
      self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
      self.q_norm = FlintRMSNormPT(self.head_dim, eps=config.rms_norm_eps)
      self.k_norm = FlintRMSNormPT(self.head_dim, eps=config.rms_norm_eps)
      self.sinks = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
      """Applies QK-normed GQA attention with optional RoPE and learned softmax sinks."""
      bsz, seq_len, _ = hidden_states.shape
      q = self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
      k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
      v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

      if self.sliding_window is not None:
        cos, sin = position_embeddings
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q = (q * cos) + (rotate_half_pt(q) * sin)
        k = (k * cos) + (rotate_half_pt(k) * sin)

      k = k[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim)
      k = k.reshape(bsz, self.num_heads, seq_len, self.head_dim)
      v = v[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim)
      v = v.reshape(bsz, self.num_heads, seq_len, self.head_dim)

      attn_weights = torch.matmul(q.float(), k.float().transpose(2, 3)) * self.scaling
      attn_weights = attn_weights + attention_mask
      sinks = self.sinks.float().reshape(1, -1, 1, 1).expand(*attn_weights.shape[:-1], 1)
      attn_probs = F.softmax(torch.cat([attn_weights, sinks], dim=-1), dim=-1)[..., :-1].to(v.dtype)
      attn_out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
      return self.o_proj(attn_out)

  class FlintDecoderLayerPT(nn.Module):
    """Single Flint decoder layer (dense or sparse MoE)."""

    def __init__(self, config: FlintConfigPT, layer_idx: int):
      super().__init__()
      self.layer_idx = layer_idx
      self.is_moe = layer_idx not in config.mlp_only_layers
      self.input_layernorm = FlintRMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
      self.post_attention_layernorm = FlintRMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
      self.self_attn = FlintAttentionPT(config, layer_idx)
      if self.is_moe:
        self.mlp = FlintSparseMoeBlockPT(config)
      else:
        self.mlp = FlintMLPPT(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        forced_experts: torch.Tensor | None = None,
    ) -> torch.Tensor:
      """Applies pre-norm attention and dense/MoE FFN with residual connections."""
      residual = hidden_states
      hidden_states = self.self_attn(self.input_layernorm(hidden_states), position_embeddings, attention_mask)
      hidden_states = residual + hidden_states
      residual = hidden_states
      normed = self.post_attention_layernorm(hidden_states)
      if self.is_moe:
        mlp_out = self.mlp(normed, forced_experts=forced_experts)
      else:
        mlp_out = self.mlp(normed)
      return residual + mlp_out

  class FlintForCausalLMPT(nn.Module):
    """Full PyTorch reference Flint causal LM."""

    def __init__(self, config: FlintConfigPT):
      super().__init__()
      self.config = config
      self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
      self.layers = nn.ModuleList([FlintDecoderLayerPT(config, i) for i in range(config.num_hidden_layers)])
      self.norm = FlintRMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
      self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        forced_routed_experts: torch.Tensor | None = None,
    ) -> torch.Tensor:
      """Runs embedding, all decoder layers, final RMSNorm, and LM head."""
      bsz, seq_len = input_ids.shape
      if position_ids is None:
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
      hidden_states = self.embed_tokens(input_ids)
      position_embeddings = compute_rope_pt(
          position_ids, self.config.head_dim, self.config.rope_theta, hidden_states.dtype
      )
      masks = {
          "full_attention": build_attention_mask_pt(seq_len, None, segment_ids, position_ids, bsz),
          "sliding_attention": build_attention_mask_pt(
              seq_len, self.config.sliding_window, segment_ids, position_ids, bsz
          ),
      }
      for i, layer in enumerate(self.layers):
        layer_forced = None
        if forced_routed_experts is not None:
          layer_forced = forced_routed_experts[:, :, i, :] if forced_routed_experts.ndim == 4 else forced_routed_experts
        hidden_states = layer(
            hidden_states,
            position_embeddings,
            masks[self.config.layer_types[i]],
            forced_experts=layer_forced,
        )
      hidden_states = self.norm(hidden_states)
      return self.lm_head(hidden_states)


def t2j(tensor) -> jnp.ndarray:
  return jnp.asarray(tensor.detach().cpu().float().numpy())


def assert_close(actual, expected, atol=ATOL, rtol=RTOL, msg=""):
  actual_np = np.asarray(actual, dtype=np.float32)
  expected_np = (
      expected.detach().cpu().float().numpy()
      if HAS_TORCH and isinstance(expected, torch.Tensor)
      else np.asarray(expected, dtype=np.float32)
  )
  np.testing.assert_allclose(actual_np, expected_np, atol=atol, rtol=rtol, err_msg=msg)


def randomize_pt_(module, seed: int = 0, std: float = 0.08):
  """Seeds deterministic random weights into a PyTorch module (norm weights near 1, sinks non-zero)."""
  gen = torch.Generator().manual_seed(seed)
  norm_suffixes = (
      "input_layernorm.weight",
      "post_attention_layernorm.weight",
      "q_norm.weight",
      "k_norm.weight",
      "norm.weight",
  )
  with torch.no_grad():
    for name, p in module.named_parameters():
      noise = std * torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype)
      if name.endswith(norm_suffixes):
        p.copy_(1.0 + noise)
      elif name.endswith("sinks"):
        # Use non-trivial sink magnitudes so attention-sink parity is actively exercised.
        p.copy_(0.5 * torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype))
      else:
        p.copy_(noise)


def make_config(**kwargs):
  """Builds a small MaxText flint-v1.1 config for fast unit tests."""
  overrides = dict(  # pylint: disable=use-dict-literal
      model_name="flint-v1.1",
      override_model_config=True,
      base_emb_dim=EMB,
      base_num_query_heads=Q_HEADS,
      base_num_kv_heads=KV_HEADS,
      head_dim=HEAD_DIM,
      base_mlp_dim=MLP_DIM,
      base_moe_mlp_dim=MOE_MLP_DIM,
      num_experts=EXPERTS,
      num_experts_per_tok=TOPK,
      shared_experts=SHARED_EXPERTS,
      first_num_dense_layers=FIRST_DENSE,
      inhomogeneous_layer_cycle_interval=CYCLE,
      sliding_window_size=SWA_WINDOW,
      vocab_size=VOCAB,
      base_num_decoder_layers=MINI_LAYERS,
      per_device_batch_size=1,
      max_target_length=16,
      max_prefill_predict_length=8,
      max_position_embeddings=64,
      scan_layers=False,
      attention="dot_product",
      sparse_matmul=False,
      capacity_factor=-1,
      load_balance_loss_weight=0.0,
      matmul_precision="highest",
      dtype="float32",
      weight_dtype="float32",
      float32_logits=True,
      float32_qk_product=True,
      float32_gate_logits=True,
      logits_dot_in_fp32=True,
      dropout_rate=0.0,
      skip_jax_distributed_system=True,
      hardware="cpu",
  )
  overrides.update(kwargs)
  return pyconfig.initialize(["", BASE_CONFIG], **overrides)


def copy_attention(pt_attn, mt_attn: Attention):
  """Copies PyTorch FlintAttention weights into MaxText Attention."""
  q_heads, kv_heads, hd, emb = pt_attn.num_heads, pt_attn.num_kv_heads, pt_attn.head_dim, pt_attn.q_proj.in_features
  mt_attn.query.kernel.set_value(t2j(pt_attn.q_proj.weight.T).reshape(emb, q_heads, hd))
  mt_attn.key.kernel.set_value(t2j(pt_attn.k_proj.weight.T).reshape(emb, kv_heads, hd))
  mt_attn.value.kernel.set_value(t2j(pt_attn.v_proj.weight.T).reshape(emb, kv_heads, hd))
  mt_attn.out.kernel.set_value(t2j(pt_attn.o_proj.weight.T).reshape(q_heads, hd, emb))
  mt_attn.query_norm.scale.set_value(t2j(pt_attn.q_norm.weight))
  mt_attn.key_norm.scale.set_value(t2j(pt_attn.k_norm.weight))
  mt_attn.sinks.set_value(t2j(pt_attn.sinks))


def copy_dense_mlp(pt_mlp, mt_mlp):
  mt_mlp.wi_0.kernel.set_value(t2j(pt_mlp.gate_proj.weight.T))
  mt_mlp.wi_1.kernel.set_value(t2j(pt_mlp.up_proj.weight.T))
  mt_mlp.wo.kernel.set_value(t2j(pt_mlp.down_proj.weight.T))


def copy_moe_block(pt_moe, mt_moe):
  mt_moe.MoeBlock_0.gate.kernel.set_value(t2j(pt_moe.gate.weight.T))
  wi0 = np.stack([e.gate_proj.weight.detach().cpu().float().numpy().T for e in pt_moe.experts], axis=0)
  wi1 = np.stack([e.up_proj.weight.detach().cpu().float().numpy().T for e in pt_moe.experts], axis=0)
  wo = np.stack([e.down_proj.weight.detach().cpu().float().numpy().T for e in pt_moe.experts], axis=0)
  mt_moe.MoeBlock_0.wi_0.set_value(jnp.asarray(wi0))
  mt_moe.MoeBlock_0.wi_1.set_value(jnp.asarray(wi1))
  mt_moe.MoeBlock_0.wo.set_value(jnp.asarray(wo))
  copy_dense_mlp(pt_moe.shared_expert, mt_moe.shared_experts)


def copy_decoder_layer(pt_layer, mt_layer: flint.FlintDecoderLayer):
  mt_layer.pre_self_attention_layer_norm.scale.set_value(t2j(pt_layer.input_layernorm.weight))
  mt_layer.post_self_attention_layer_norm.scale.set_value(t2j(pt_layer.post_attention_layernorm.weight))
  copy_attention(pt_layer.self_attn, mt_layer.self_attention)
  if mt_layer.is_moe:
    copy_moe_block(pt_layer.mlp, mt_layer.moe_block)
  else:
    copy_dense_mlp(pt_layer.mlp, mt_layer.mlp)


def copy_full_model_unscanned(pt_model, mt_model):
  mt_model.token_embedder.embedding.set_value(t2j(pt_model.embed_tokens.weight))
  mt_model.decoder.decoder_norm.scale.set_value(t2j(pt_model.norm.weight))
  mt_model.decoder.logits_dense.kernel.set_value(t2j(pt_model.lm_head.weight.T))
  for i, pt_layer in enumerate(pt_model.layers):
    copy_decoder_layer(pt_layer, getattr(mt_model.decoder, f"layers_{i}"))


def copy_unscanned_to_scanned(mt_unscanned, mt_scanned, cfg_s):
  """Stacks unscanned NNX Transformer weights into a scanned (`scan_layers=True`) Flint Transformer."""
  num_prefix, num_blocks, _ = flint.scan_layout(cfg_s)
  cycle = cfg_s.inhomogeneous_layer_cycle_interval
  src = {tuple(map(str, k)): v for k, v in nnx.to_flat_state(nnx.state(mt_unscanned, nnx.Param))}
  dst_state = nnx.state(mt_scanned, nnx.Param)
  new_flat = []
  for path, var in nnx.to_flat_state(dst_state):
    key = tuple(map(str, path))
    if "scanned_blocks" in key:
      i = key.index("scanned_blocks")
      sub_id = int(key[i + 1].split("_")[1])
      slices = [
          src[key[:i] + (f"layers_{num_prefix + b * cycle + sub_id}",) + key[i + 2 :]].get_value()
          for b in range(num_blocks)
      ]
      value = jnp.stack(slices, axis=0)
      if value.ndim > cfg_s.param_scan_axis:
        value = jnp.moveaxis(value, 0, cfg_s.param_scan_axis)
    else:
      value = src[key].get_value()
    assert value.shape == var.get_value().shape, f"Shape mismatch at {key}: {value.shape} vs {var.get_value().shape}"
    new_flat.append((path, var.replace(value)))
  nnx.update(mt_scanned, nnx.from_flat_state(new_flat))


class FlintScheduleAndFlopsTest(unittest.TestCase):
  """Pure-JAX tests for Flint layer schedule, scan layout, and training FLOP calculation."""

  def test_layer_schedule_and_scan_layout(self):
    def stub(num_layers: int):
      return types.SimpleNamespace(
          first_num_dense_layers=2,
          inhomogeneous_layer_cycle_interval=4,
          num_decoder_layers=num_layers,
          num_experts=256,
      )

    for num_layers in (1, 2, 3, 6, 9, 10, 13, 49):
      cfg = stub(num_layers)
      pt_cfg = FlintConfigPT(num_hidden_layers=num_layers, num_experts=256)
      for i in range(num_layers):
        self.assertEqual(
            flint.is_full_attention_layer(i, cfg),
            pt_cfg.layer_types[i] == "full_attention",
            f"N={num_layers} layer {i}",
        )
        self.assertEqual(
            flint.is_moe_layer(i, cfg),
            i not in pt_cfg.mlp_only_layers,
            f"N={num_layers} layer {i}",
        )

      # Verify scanned layout maps every layer index to the exact same (is_full, is_moe) tuple.
      num_prefix, num_blocks, rem_start = flint.scan_layout(cfg)
      self.assertEqual(rem_start, num_prefix + num_blocks * 4)
      for b in range(num_blocks):
        for sub_id in range(4):
          lyr = num_prefix + b * 4 + sub_id
          self.assertEqual(flint.is_full_attention_layer(lyr, cfg), sub_id == 3, f"N={num_layers} scanned lyr {lyr}")
          self.assertTrue(flint.is_moe_layer(lyr, cfg), f"N={num_layers} scanned lyr {lyr}")

    self.assertEqual(flint.scan_layout(stub(49)), (2, 11, 46))
    self.assertEqual(flint.scan_layout(stub(13)), (2, 2, 10))
    self.assertEqual(flint.scan_layout(stub(6)), (2, 1, 6))
    self.assertEqual(flint.scan_layout(stub(1)), (1, 0, 1))

    # Full 49-layer Flint 1.1: 14 full (0,1,5,9,13,17,21,25,29,33,37,41,45,48) and 35 sliding.
    cfg49 = stub(49)
    full_indices = [i for i in range(49) if flint.is_full_attention_layer(i, cfg49)]
    self.assertEqual(full_indices, [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48])

  def test_flops_calculation_full_and_proxy(self):
    for num_layers, expected_global, expected_local in ((49, 14, 35), (13, 5, 8)):
      cfg = pyconfig.initialize(
          ["", BASE_CONFIG],
          model_name="flint-v1.1",
          override_model_config=True,
          base_num_decoder_layers=num_layers,
          per_device_batch_size=2,
          max_target_length=4096,
          skip_jax_distributed_system=True,
          hardware="cpu",
      )
      total_tflops, learnable_tflops, attn_tflops = maxtext_utils.calculate_tflops_training_per_device(cfg, log=False)
      self.assertAlmostEqual(total_tflops, attn_tflops + learnable_tflops, places=6)

      b, s, d = cfg.per_device_batch_size, cfg.max_target_length, cfg.emb_dim
      q, kv, hd = cfg.num_query_heads, cfg.num_kv_heads, cfg.head_dim
      w = min(cfg.sliding_window_size, s)
      num_dense, num_moe = 2, num_layers - 2

      expected_global_attn = 2 * b * (s**2) * q * hd * expected_global
      expected_local_attn = 4 * b * (s * w - 0.5 * w**2) * q * hd * expected_local
      expected_attn_tflops = (expected_global_attn + expected_local_attn) * 3 / 1e12

      qkv_proj = 2 * b * s * d * (q + 2 * kv) * hd
      o_proj = 2 * b * s * d * q * hd
      dense_ffn = 6 * b * s * d * cfg.mlp_dim * num_dense
      gate_ffn = 2 * b * s * d * cfg.num_experts
      shared_ffn = 6 * b * s * d * (cfg.shared_experts * cfg.moe_mlp_dim)
      routed_ffn = 6 * b * s * d * cfg.moe_mlp_dim * cfg.num_experts_per_tok
      moe_ffn = (gate_ffn + shared_ffn + routed_ffn) * num_moe
      lm_head = 2 * b * s * d * cfg.vocab_size
      expected_learnable_tflops = ((qkv_proj + o_proj) * num_layers + dense_ffn + moe_ffn + lm_head) * 3 / 1e12

      self.assertAlmostEqual(attn_tflops, expected_attn_tflops, places=6)
      self.assertAlmostEqual(learnable_tflops, expected_learnable_tflops, places=6)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not available")
class FlintParityAndMiniVerificationTest(unittest.TestCase):
  """Comprehensive layer-wise, mini-model, inference, backward, and sharding parity suite."""

  def setUp(self):
    super().setUp()
    self.config = make_config()
    self.pt_cfg = FlintConfigPT()
    self.mesh = Mesh(
        np.array(jax.devices()[:1]).reshape((1,) * len(self.config.mesh_axes)),
        self.config.mesh_axes,
    )

  def test_rmsnorm_scale_in_fp32_parity(self):
    # Test fp32 and bf16 with large scale values where bf16-order vs fp32-order differs.
    rng = np.random.RandomState(7)
    x_np = rng.randn(2, 6, EMB).astype(np.float32) * 3.0
    w_np = rng.randn(EMB).astype(np.float32) * 5.0 + 10.0

    for dtype_name, pt_dtype, jnp_dtype, atol in (
        ("float32", torch.float32, jnp.float32, 1e-5),
        ("bfloat16", torch.bfloat16, jnp.bfloat16, 1e-2),
    ):
      pt_norm = FlintRMSNormPT(EMB, eps=1e-6).to(pt_dtype)
      with torch.no_grad():
        pt_norm.weight.copy_(torch.tensor(w_np, dtype=pt_dtype))
      mt_norm = RMSNorm(
          num_features=EMB,
          dtype=jnp_dtype,
          weight_dtype=jnp_dtype,
          epsilon=1e-6,
          scale_in_fp32=True,
          rngs=nnx.Rngs(0),
      )
      mt_norm.scale.set_value(jnp.asarray(w_np, dtype=jnp_dtype))
      pt_out = pt_norm(torch.tensor(x_np, dtype=pt_dtype))
      mt_out = mt_norm(jnp.asarray(x_np, dtype=jnp_dtype))
      assert_close(mt_out, pt_out, atol=atol, rtol=1e-3, msg=f"RMSNorm(scale_in_fp32=True) {dtype_name}")

  def test_attention_swa_rope_and_full_nope_and_sinks(self):
    seq = 12  # > SWA_WINDOW=5 to verify sliding window truncation
    x_np = np.random.RandomState(11).randn(1, seq, EMB).astype(np.float32)
    pos_np = np.arange(seq, dtype=np.int32)[None]
    # Scale relative spacings (not a constant shift, since RoPE is relative/shift-invariant).
    pos_scaled_np = pos_np * 3
    seg_j = jnp.ones((1, seq), dtype=jnp.int32)

    for layer_idx, is_full in ((0, True), (2, False)):
      pt_attn = FlintAttentionPT(self.pt_cfg, layer_idx=layer_idx).eval()
      randomize_pt_(pt_attn, seed=100 + layer_idx)

      mt_attn = Attention(
          config=self.config,
          num_query_heads=Q_HEADS,
          num_kv_heads=KV_HEADS,
          head_dim=HEAD_DIM,
          max_target_length=self.config.max_target_length,
          max_prefill_predict_length=self.config.max_prefill_predict_length,
          attention_kernel="dot_product",
          inputs_q_shape=(1, seq, EMB),
          inputs_kv_shape=(1, seq, EMB),
          mesh=self.mesh,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          float32_qk_product=True,
          float32_logits=True,
          use_bias_in_projections=False,
          attention_type=AttentionType.GLOBAL if is_full else AttentionType.LOCAL_SLIDING,
          sliding_window_size=None if is_full else SWA_WINDOW,
          query_pre_attn_scalar=HEAD_DIM**-0.5,
          use_qk_norm=True,
          qk_norm_scale_in_fp32=True,
          sinks_dtype=jnp.float32,
          is_nope_layer=is_full,
          model_mode=MODEL_MODE_TRAIN,
          rngs=nnx.Rngs(params=0, dropout=1),
      )
      copy_attention(pt_attn, mt_attn)

      x_pt = torch.tensor(x_np)
      rope_pt = compute_rope_pt(torch.tensor(pos_np), HEAD_DIM, self.pt_cfg.rope_theta, torch.float32)
      mask_pt = build_attention_mask_pt(seq, None if is_full else SWA_WINDOW)
      ref_out = pt_attn(x_pt, rope_pt, mask_pt)

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.config.logical_axis_rules):
        mt_out, _ = mt_attn(
            jnp.asarray(x_np),
            jnp.asarray(x_np),
            jnp.asarray(pos_np),
            decoder_segment_ids=seg_j,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        mt_out_shifted, _ = mt_attn(
            jnp.asarray(x_np),
            jnp.asarray(x_np),
            jnp.asarray(pos_scaled_np),
            decoder_segment_ids=seg_j,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
      assert_close(mt_out, ref_out, msg=f"Attention parity layer {layer_idx} (is_full={is_full})")

      # Verify NoPE position invariance on Full layers vs RoPE sensitivity on SWA layers.
      if is_full:
        assert_close(mt_out_shifted, mt_out, atol=1e-6, rtol=0.0, msg="Full+NoPE must be position-invariant")
      else:
        self.assertGreater(float(jnp.max(jnp.abs(mt_out_shifted - mt_out))), 1e-3, "SWA+RoPE must depend on positions")

      # Verify learned sinks actively affect output.
      orig_sinks = mt_attn.sinks.get_value()
      mt_attn.sinks.set_value(orig_sinks + 3.0)
      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.config.logical_axis_rules):
        mt_out_sink, _ = mt_attn(
            jnp.asarray(x_np),
            jnp.asarray(x_np),
            jnp.asarray(pos_np),
            decoder_segment_ids=seg_j,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
      self.assertGreater(float(jnp.max(jnp.abs(mt_out_sink - mt_out))), 1e-2, "Learned sinks must affect attention")

  def test_decoder_layer_dense_and_moe_sparse_and_dense_matmul(self):
    # seq=2 with EXPERTS=4 also exercises starved experts (more experts than tokens).
    for sparse_matmul in (False, True):
      cfg = make_config(sparse_matmul=sparse_matmul)
      for layer_idx, seq in ((0, 8), (2, 10), (5, 2)):
        pt_layer = FlintDecoderLayerPT(self.pt_cfg, layer_idx=layer_idx).eval()
        randomize_pt_(pt_layer, seed=200 + layer_idx)
        mt_layer = flint.FlintDecoderLayer(
            config=cfg, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, layer_idx=layer_idx, rngs=nnx.Rngs(0)
        )
        copy_decoder_layer(pt_layer, mt_layer)

        x_np = np.random.RandomState(300 + layer_idx).randn(1, seq, EMB).astype(np.float32)
        pos_np = np.arange(seq, dtype=np.int32)[None]
        seg_j = jnp.ones((1, seq), dtype=jnp.int32)

        rope_pt = compute_rope_pt(torch.tensor(pos_np), HEAD_DIM, self.pt_cfg.rope_theta, torch.float32)
        mask_pt = build_attention_mask_pt(seq, None if flint.is_full_attention_layer(layer_idx, cfg) else SWA_WINDOW)
        ref_out = pt_layer(torch.tensor(x_np), rope_pt, mask_pt)

        with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
          mt_out, _ = mt_layer(
              jnp.asarray(x_np),
              decoder_segment_ids=seg_j,
              decoder_positions=jnp.asarray(pos_np),
              deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
          )
        assert_close(mt_out, ref_out, msg=f"FlintDecoderLayer lyr={layer_idx} sparse_matmul={sparse_matmul}")

  def _build_matched_models(self, seed: int = 20, **cfg_overrides):
    """Builds PyTorch, unscanned MaxText, and scanned MaxText 13L models with identical weights."""
    pt_model = FlintForCausalLMPT(self.pt_cfg).eval()  # pylint: disable=possibly-used-before-assignment
    randomize_pt_(pt_model, seed=seed)

    cfg_u = make_config(scan_layers=False, **cfg_overrides)
    cfg_s = make_config(scan_layers=True, **cfg_overrides)
    mu = model_creation_utils.from_config(cfg_u, mesh=self.mesh, rngs=nnx.Rngs(params=0, dropout=1))
    ms = model_creation_utils.from_config(cfg_s, mesh=self.mesh, rngs=nnx.Rngs(params=1, dropout=1))
    copy_full_model_unscanned(pt_model, mu)
    copy_unscanned_to_scanned(mu, ms, cfg_s)
    return pt_model, mu, ms, cfg_u, cfg_s

  def test_full_13layer_forward_scanned_unscanned_and_seq1(self):
    pt_model, mu, ms, cfg_u, cfg_s = self._build_matched_models(seed=20)
    for seq in (12, 1):
      ids_np = np.random.RandomState(42 + seq).randint(0, VOCAB, (1, seq))
      ref_logits = pt_model(torch.tensor(ids_np, dtype=torch.long))
      ids_j = jnp.asarray(ids_np, jnp.int32)
      pos_j = jnp.arange(seq, dtype=jnp.int32)[None]
      seg_j = jnp.ones((1, seq), jnp.int32)

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_u.logical_axis_rules):
        out_u = mu(decoder_input_tokens=ids_j, decoder_positions=pos_j, decoder_segment_ids=seg_j, enable_dropout=False)
      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_s.logical_axis_rules):
        out_s = ms(decoder_input_tokens=ids_j, decoder_positions=pos_j, decoder_segment_ids=seg_j, enable_dropout=False)

      assert_close(out_u, ref_logits, msg=f"13L unscanned vs PyTorch (seq={seq})")
      assert_close(out_s, out_u, atol=1e-5, rtol=1e-5, msg=f"13L scanned vs unscanned (seq={seq})")
      assert_close(out_s, ref_logits, msg=f"13L scanned vs PyTorch (seq={seq})")

  def test_padded_batch_invariance_and_packed_documents(self):
    pt_model, _, ms, _, cfg_s = self._build_matched_models(
        seed=25, per_device_batch_size=3, moe_exclude_padding_from_routing=True
    )
    seq = 16
    lengths = [7, 13, 4]
    rng = np.random.RandomState(77)
    ids_a = rng.randint(1, VOCAB, (3, seq)).astype(np.int32)
    ids_b = ids_a.copy()
    seg = np.zeros((3, seq), dtype=np.int32)
    pos = np.zeros((3, seq), dtype=np.int32)
    for b, length in enumerate(lengths):
      seg[b, :length] = 1
      pos[b, :length] = np.arange(length, dtype=np.int32)
      ids_b[b, length:] = (ids_a[b, length:] + 13) % VOCAB

    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_s.logical_axis_rules):
      logits_a = ms(
          decoder_input_tokens=jnp.asarray(ids_a),
          decoder_positions=jnp.asarray(pos),
          decoder_segment_ids=jnp.asarray(seg),
          enable_dropout=False,
      )
      logits_b = ms(
          decoder_input_tokens=jnp.asarray(ids_b),
          decoder_positions=jnp.asarray(pos),
          decoder_segment_ids=jnp.asarray(seg),
          enable_dropout=False,
      )

    for b, length in enumerate(lengths):
      assert_close(
          logits_a[b, :length],
          logits_b[b, :length],
          atol=1e-5,
          rtol=1e-5,
          msg=f"Padded batch row {b} mutated when padding tokens changed",
      )
      ref_row = pt_model(torch.tensor(ids_a[b : b + 1, :length], dtype=torch.long))
      assert_close(logits_a[b, :length], ref_row[0], msg=f"Padded batch row {b} vs single-row PyTorch")

    # Packed documents: two independent documents in one sequence + trailing padding.
    pt_model2, _, ms_pack, _, cfg_pack = self._build_matched_models(
        seed=26, per_device_batch_size=1, moe_exclude_padding_from_routing=True
    )
    doc1 = rng.randint(1, VOCAB, (1, 6)).astype(np.int32)
    doc2 = rng.randint(1, VOCAB, (1, 6)).astype(np.int32)
    doc1_alt = (doc1 + 7) % VOCAB
    packed_a = np.concatenate([doc1, doc2, np.zeros((1, 4), dtype=np.int32)], axis=1)
    packed_b = np.concatenate([doc1_alt, doc2, np.zeros((1, 4), dtype=np.int32)], axis=1)
    seg_pack = np.array([[1] * 6 + [2] * 6 + [0] * 4], dtype=np.int32)
    pos_pack = np.array([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0]], dtype=np.int32)

    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_pack.logical_axis_rules):
      out_pack_a = ms_pack(
          decoder_input_tokens=jnp.asarray(packed_a),
          decoder_positions=jnp.asarray(pos_pack),
          decoder_segment_ids=jnp.asarray(seg_pack),
          enable_dropout=False,
      )
      out_pack_b = ms_pack(
          decoder_input_tokens=jnp.asarray(packed_b),
          decoder_positions=jnp.asarray(pos_pack),
          decoder_segment_ids=jnp.asarray(seg_pack),
          enable_dropout=False,
      )
    assert_close(out_pack_a[0, 6:12], out_pack_b[0, 6:12], atol=1e-5, rtol=1e-5, msg="Cross-doc leakage in packed seq")
    assert_close(out_pack_a[0, :6], pt_model2(torch.tensor(doc1, dtype=torch.long))[0], msg="Packed doc 1 vs PyTorch")
    assert_close(out_pack_a[0, 6:12], pt_model2(torch.tensor(doc2, dtype=torch.long))[0], msg="Packed doc 2 vs PyTorch")

  def test_kv_cache_prefill_and_autoregressive_parity(self):
    # Prefill 4 tokens (padded to 8) + AR decode 6 tokens = 10 total (> SWA_WINDOW=5).
    total, prompt, pad = 10, 4, 8
    pt_model = FlintForCausalLMPT(self.pt_cfg).eval()
    randomize_pt_(pt_model, seed=30)
    ids_np = np.random.RandomState(88).randint(0, VOCAB, (1, total)).astype(np.int32)
    ref_logits = pt_model(torch.tensor(ids_np, dtype=torch.long))

    for scan_layers in (False, True):
      cfg_u_ref = make_config(scan_layers=False, max_prefill_predict_length=pad, max_target_length=16)
      mu_ref = model_creation_utils.from_config(
          cfg_u_ref, mesh=self.mesh, model_mode=MODEL_MODE_PREFILL, rngs=nnx.Rngs(0)
      )
      copy_full_model_unscanned(pt_model, mu_ref)

      if scan_layers:
        cfg_inf = make_config(scan_layers=True, max_prefill_predict_length=pad, max_target_length=16)
        m_inf = model_creation_utils.from_config(cfg_inf, mesh=self.mesh, model_mode=MODEL_MODE_PREFILL, rngs=nnx.Rngs(1))
        copy_unscanned_to_scanned(mu_ref, m_inf, cfg_inf)
      else:
        cfg_inf, m_inf = cfg_u_ref, mu_ref

      ids_p = jnp.concatenate([jnp.asarray(ids_np[:, :prompt]), jnp.zeros((1, pad - prompt), jnp.int32)], axis=1)
      pos_p = jnp.arange(pad, dtype=jnp.int32)[None]
      seg_p = (jnp.arange(pad) < prompt).astype(jnp.int32)[None]

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_inf.logical_axis_rules):
        logits_p = m_inf(
            decoder_input_tokens=ids_p,
            decoder_positions=pos_p,
            decoder_segment_ids=seg_p,
            enable_dropout=False,
            model_mode=MODEL_MODE_PREFILL,
        )
        assert_close(logits_p[:, :prompt], ref_logits[:, :prompt], msg=f"Prefill scan={scan_layers}")

        for t in range(prompt, total):
          logits_t = m_inf(
              decoder_input_tokens=jnp.asarray(ids_np[:, t : t + 1]),
              decoder_positions=jnp.array([[t]], dtype=jnp.int32),
              decoder_segment_ids=None,
              enable_dropout=False,
              model_mode=MODEL_MODE_AUTOREGRESSIVE,
          )
          assert_close(logits_t[:, 0], ref_logits[:, t], msg=f"AR step {t} scan={scan_layers}")

  def test_forced_routed_experts_router_replay(self):
    pt_model, mu, ms, cfg_u, cfg_s = self._build_matched_models(seed=35)
    seq = 8
    ids_np = np.random.RandomState(91).randint(0, VOCAB, (1, seq)).astype(np.int32)
    pos_j = jnp.arange(seq, dtype=jnp.int32)[None]
    seg_j = jnp.ones((1, seq), dtype=jnp.int32)

    # 4D forced routing [B, S, N, K] with dense layers set to -1 and MoE layers forced to distinct valid experts.
    forced_a = np.full((1, seq, MINI_LAYERS, TOPK), -1, dtype=np.int32)
    forced_b = np.full((1, seq, MINI_LAYERS, TOPK), -1, dtype=np.int32)
    for lyr in range(FIRST_DENSE, MINI_LAYERS):
      for t in range(seq):
        e0 = (lyr + t) % EXPERTS
        e1 = (e0 + 1) % EXPERTS
        forced_a[0, t, lyr] = [e0, e1]
        forced_b[0, t, lyr] = [(e0 + 2) % EXPERTS, (e0 + 3) % EXPERTS]
    # Include a single -1 unused slot on the last token to verify padding-slot handling.
    forced_a[0, -1, FIRST_DENSE:, 1] = -1

    ref_a = pt_model(torch.tensor(ids_np, dtype=torch.long), forced_routed_experts=torch.tensor(forced_a))
    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_u.logical_axis_rules):
      out_u_a = mu(
          decoder_input_tokens=jnp.asarray(ids_np),
          decoder_positions=pos_j,
          decoder_segment_ids=seg_j,
          enable_dropout=False,
          forced_routed_experts=jnp.asarray(forced_a),
      )
    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_s.logical_axis_rules):
      out_s_a = ms(
          decoder_input_tokens=jnp.asarray(ids_np),
          decoder_positions=pos_j,
          decoder_segment_ids=seg_j,
          enable_dropout=False,
          forced_routed_experts=jnp.asarray(forced_a),
      )
      out_s_b = ms(
          decoder_input_tokens=jnp.asarray(ids_np),
          decoder_positions=pos_j,
          decoder_segment_ids=seg_j,
          enable_dropout=False,
          forced_routed_experts=jnp.asarray(forced_b),
      )

    assert_close(out_u_a, ref_a, msg="Router replay unscanned vs PyTorch")
    assert_close(out_s_a, out_u_a, atol=1e-5, rtol=1e-5, msg="Router replay scanned vs unscanned")
    self.assertGreater(float(jnp.max(jnp.abs(out_s_a - out_s_b))), 1e-3, "Distinct forced routings must differ")

  def test_backward_grads_and_remat_and_multi_step_adamw(self):
    # Use a 6-layer Flint model (2 dense + 1x4 scanned MoE cycle) for fast, exact backward + AdamW checks.
    pt_cfg6 = FlintConfigPT(num_hidden_layers=6)
    pt_model = FlintForCausalLMPT(pt_cfg6).train()
    randomize_pt_(pt_model, seed=40)

    cfg_none = make_config(base_num_decoder_layers=6, scan_layers=True, remat_policy="none")
    cfg_full = make_config(base_num_decoder_layers=6, scan_layers=True, remat_policy="full")
    cfg_u = make_config(base_num_decoder_layers=6, scan_layers=False, remat_policy="none")

    mu = model_creation_utils.from_config(cfg_u, mesh=self.mesh, rngs=nnx.Rngs(0))
    ms_none = model_creation_utils.from_config(cfg_none, mesh=self.mesh, rngs=nnx.Rngs(1))
    ms_full = model_creation_utils.from_config(cfg_full, mesh=self.mesh, rngs=nnx.Rngs(2))
    copy_full_model_unscanned(pt_model, mu)
    copy_unscanned_to_scanned(mu, ms_none, cfg_none)
    copy_unscanned_to_scanned(mu, ms_full, cfg_full)

    seq = 8
    ids_np = np.random.RandomState(55).randint(0, VOCAB, (1, seq)).astype(np.int32)
    targets_np = np.random.RandomState(56).randint(0, VOCAB, (1, seq)).astype(np.int32)
    ids_j = jnp.asarray(ids_np)
    targets_j = jnp.asarray(targets_np)
    pos_j = jnp.arange(seq, dtype=jnp.int32)[None]
    seg_j = jnp.ones((1, seq), dtype=jnp.int32)

    # PyTorch loss + backward
    pt_logits = pt_model(torch.tensor(ids_np, dtype=torch.long))
    pt_loss = F.cross_entropy(pt_logits.reshape(-1, VOCAB), torch.tensor(targets_np, dtype=torch.long).reshape(-1))
    pt_loss.backward()

    def loss_and_grads(model, cfg):
      nnx.pop(model, nnx.RngState, nnx.RngCount)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss_fn(p):
        m = nnx.merge(graphdef, p, rest, copy=True)
        logits = m(decoder_input_tokens=ids_j, decoder_positions=pos_j, decoder_segment_ids=seg_j, enable_dropout=False)
        return optax.softmax_cross_entropy_with_integer_labels(logits, targets_j).mean()

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        return jax.value_and_grad(loss_fn)(params)

    loss_u, grads_u = loss_and_grads(mu, cfg_u)
    loss_none, grads_none = loss_and_grads(ms_none, cfg_none)
    loss_full, grads_full = loss_and_grads(ms_full, cfg_full)

    assert_close(loss_u, pt_loss, atol=1e-4, msg="Train loss unscanned vs PyTorch")
    assert_close(loss_none, loss_u, atol=1e-5, msg="Train loss scanned vs unscanned")
    assert_close(loss_full, loss_none, atol=1e-5, msg="Train loss remat=full vs none")

    # Verify every single nnx.Param gradient is finite and remat=full matches remat=none.
    for (p_n, g_n), (_, g_f) in zip(nnx.to_flat_state(grads_none), nnx.to_flat_state(grads_full), strict=True):
      gn_val, gf_val = np.asarray(g_n.get_value()), np.asarray(g_f.get_value())
      self.assertTrue(np.all(np.isfinite(gn_val)), f"Non-finite grad at {p_n}")
      assert_close(gf_val, gn_val, atol=1e-5, rtol=1e-4, msg=f"remat=full grad mismatch at {p_n}")

    # Verify representative gradients match PyTorch closely (embeddings, norm, head, sinks, q_norm, router, shared).
    u_grad_map = {tuple(map(str, k)): np.asarray(v.get_value()) for k, v in nnx.to_flat_state(grads_u)}
    assert_close(u_grad_map[("token_embedder", "embedding")], pt_model.embed_tokens.weight.grad, msg="embed grad")
    assert_close(u_grad_map[("decoder", "decoder_norm", "scale")], pt_model.norm.weight.grad, msg="decoder_norm grad")
    assert_close(u_grad_map[("decoder", "logits_dense", "kernel")], pt_model.lm_head.weight.grad.T, msg="lm_head grad")
    assert_close(
        u_grad_map[("decoder", "layers_0", "self_attention", "sinks")],
        pt_model.layers[0].self_attn.sinks.grad,
        msg="layer 0 sinks grad",
    )
    assert_close(
        u_grad_map[("decoder", "layers_2", "self_attention", "query_norm", "scale")],
        pt_model.layers[2].self_attn.q_norm.weight.grad,
        msg="layer 2 q_norm grad",
    )
    assert_close(
        u_grad_map[("decoder", "layers_2", "moe_block", "MoeBlock_0", "gate", "kernel")],
        pt_model.layers[2].mlp.gate.weight.grad.T,
        msg="layer 2 router gate grad",
    )
    assert_close(
        u_grad_map[("decoder", "layers_2", "moe_block", "shared_experts", "wi_0", "kernel")],
        pt_model.layers[2].mlp.shared_expert.gate_proj.weight.grad.T,
        msg="layer 2 shared_expert grad",
    )

    # 3-step AdamW optimizer parity (scanned MaxText vs PyTorch).
    pt_opt = torch.optim.AdamW(pt_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    pt_opt.step()  # step 1 already backpropagated above
    pt_opt.zero_grad()

    tx = optax.adamw(learning_rate=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0)
    graphdef, params, rest = nnx.split(ms_none, nnx.Param, ...)
    opt_state = tx.init(params)
    updates, opt_state = tx.update(grads_none, opt_state, params)
    params = optax.apply_updates(params, updates)

    for step in range(2, 4):
      pt_logits = pt_model(torch.tensor(ids_np, dtype=torch.long))
      pt_l = F.cross_entropy(pt_logits.reshape(-1, VOCAB), torch.tensor(targets_np, dtype=torch.long).reshape(-1))
      pt_l.backward()
      pt_opt.step()
      pt_opt.zero_grad()

      def step_loss(p):
        m = nnx.merge(graphdef, p, rest, copy=True)
        logits = m(decoder_input_tokens=ids_j, decoder_positions=pos_j, decoder_segment_ids=seg_j, enable_dropout=False)
        return optax.softmax_cross_entropy_with_integer_labels(logits, targets_j).mean()

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_none.logical_axis_rules):
        mt_l, g = jax.value_and_grad(step_loss)(params)
      updates, opt_state = tx.update(g, opt_state, params)
      params = optax.apply_updates(params, updates)
      assert_close(mt_l, pt_l, atol=2e-4, msg=f"AdamW step {step} loss parity")

  def test_multi_device_sharding_auto_and_explicit(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 JAX devices for 2x2 sharding test; found {jax.device_count()}")

    pt_model, mu_1d, _, _, _ = self._build_matched_models(seed=50)
    seq = 8
    ids_np = np.random.RandomState(123).randint(0, VOCAB, (2, seq)).astype(np.int32)
    ref_logits = pt_model(torch.tensor(ids_np, dtype=torch.long))
    ids_j = jnp.asarray(ids_np)
    pos_j = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None], (2, seq))
    seg_j = jnp.ones((2, seq), dtype=jnp.int32)

    for shard_mode_str in (ShardMode.AUTO.value, ShardMode.EXPLICIT.value):
      cfg_sharded = make_config(
          scan_layers=True,
          per_device_batch_size=0.5,
          ici_fsdp_parallelism=2,
          ici_tensor_parallelism=2,
          shard_mode=shard_mode_str,
          sparse_matmul=True,
          megablox=False,
          use_tokamax_gmm=False,
          use_tokamax_splash=False,
      )
      mesh_4 = maxtext_utils.get_mesh_from_config(cfg_sharded)
      with jax.set_mesh(mesh_4), nn_partitioning.axis_rules(cfg_sharded.logical_axis_rules):
        m_sharded = model_creation_utils.from_config(cfg_sharded, mesh=mesh_4, rngs=nnx.Rngs(params=0, dropout=1))
        copy_unscanned_to_scanned(mu_1d, m_sharded, cfg_sharded)
        nnx.pop(m_sharded, nnx.RngState, nnx.RngCount)
        graphdef, params, rest = nnx.split(m_sharded, nnx.Param, ...)
        params = jax.tree.map(jax.device_put, params, sharding.nnx_construct_named_sharding(params, mesh_4))
        rest = jax.tree.map(jax.device_put, rest, sharding.nnx_construct_named_sharding(rest, mesh_4))
        ids_in, pos_in, seg_in = ids_j, pos_j, seg_j
        if shard_mode_str == ShardMode.EXPLICIT.value:
          tok_sharding = sharding.create_sharding(mesh_4, ("activation_batch", "activation_length"))
          ids_in = jax.device_put(ids_in, tok_sharding)
          pos_in = jax.device_put(pos_in, tok_sharding)
          seg_in = jax.device_put(seg_in, tok_sharding)

        @jax.jit
        def _run(p, s, ids, pos, seg, gd=graphdef):
          m_exec = nnx.merge(gd, p, s, copy=True)
          return m_exec(
              decoder_input_tokens=ids,
              decoder_positions=pos,
              decoder_segment_ids=seg,
              enable_dropout=False,
          )

        out = jax.device_get(_run(params, rest, ids_in, pos_in, seg_in))
      assert_close(out, ref_logits, msg=f"4-device sharded forward ({shard_mode_str})")


def export_pt_state_to_hf_dict(pt_model) -> dict[str, np.ndarray]:
  """Exports a `FlintForCausalLMPT` into the exact HF safetensors key/shape convention."""
  hf = {
      "model.embed_tokens.weight": pt_model.embed_tokens.weight.detach().cpu().float().numpy(),
      "model.norm.weight": pt_model.norm.weight.detach().cpu().float().numpy(),
      "lm_head.weight": pt_model.lm_head.weight.detach().cpu().float().numpy(),
  }
  for i, layer in enumerate(pt_model.layers):
    pfx = f"model.layers.{i}"
    hf[f"{pfx}.input_layernorm.weight"] = layer.input_layernorm.weight.detach().cpu().float().numpy()
    hf[f"{pfx}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.detach().cpu().float().numpy()
    hf[f"{pfx}.self_attn.q_proj.weight"] = layer.self_attn.q_proj.weight.detach().cpu().float().numpy()
    hf[f"{pfx}.self_attn.k_proj.weight"] = layer.self_attn.k_proj.weight.detach().cpu().float().numpy()
    hf[f"{pfx}.self_attn.v_proj.weight"] = layer.self_attn.v_proj.weight.detach().cpu().float().numpy()
    hf[f"{pfx}.self_attn.o_proj.weight"] = layer.self_attn.o_proj.weight.detach().cpu().float().numpy()
    hf[f"{pfx}.self_attn.q_norm.weight"] = layer.self_attn.q_norm.weight.detach().cpu().float().numpy()
    hf[f"{pfx}.self_attn.k_norm.weight"] = layer.self_attn.k_norm.weight.detach().cpu().float().numpy()
    hf[f"{pfx}.self_attn.softmax_offset"] = layer.self_attn.sinks.detach().cpu().float().numpy()
    if not layer.is_moe:
      hf[f"{pfx}.mlp.gate_proj.weight"] = layer.mlp.gate_proj.weight.detach().cpu().float().numpy()
      hf[f"{pfx}.mlp.up_proj.weight"] = layer.mlp.up_proj.weight.detach().cpu().float().numpy()
      hf[f"{pfx}.mlp.down_proj.weight"] = layer.mlp.down_proj.weight.detach().cpu().float().numpy()
    else:
      hf[f"{pfx}.mlp.gate.weight"] = layer.mlp.gate.weight.detach().cpu().float().numpy()
      hf[f"{pfx}.mlp.shared_expert.gate_proj.weight"] = (
          layer.mlp.shared_expert.gate_proj.weight.detach().cpu().float().numpy()
      )
      hf[f"{pfx}.mlp.shared_expert.up_proj.weight"] = (
          layer.mlp.shared_expert.up_proj.weight.detach().cpu().float().numpy()
      )
      hf[f"{pfx}.mlp.shared_expert.down_proj.weight"] = (
          layer.mlp.shared_expert.down_proj.weight.detach().cpu().float().numpy()
      )
      for e, exp in enumerate(layer.mlp.experts):
        hf[f"{pfx}.mlp.experts.{e}.gate_proj.weight"] = exp.gate_proj.weight.detach().cpu().float().numpy()
        hf[f"{pfx}.mlp.experts.{e}.up_proj.weight"] = exp.up_proj.weight.detach().cpu().float().numpy()
        hf[f"{pfx}.mlp.experts.{e}.down_proj.weight"] = exp.down_proj.weight.detach().cpu().float().numpy()
  return hf


class FlintCheckpointConversionTest(unittest.TestCase):
  """Tests HF shape/param mappings, safetensors_dynamic streaming load, and MT<->HF round-trip."""

  def test_full_49layer_hf_shape_and_mapping_coverage(self):
    hf_cfg = hf_model_configs.HF_MODEL_CONFIGS["flint-v1.1"].to_dict()
    shapes = hf_shape.HF_SHAPE["flint-v1.1"](hf_cfg)
    # 3 global + 2 * 12 dense + 47 * (9 attn/norm + 1 gate + 3 shared + 256*3 experts) = 36,734 tensors.
    self.assertEqual(len(shapes), 36734)

    def _collect_hf_keys(node):
      if isinstance(node, list):
        out = []
        for x in node:
          out.extend(_collect_hf_keys(x))
        return out
      return [node]

    for scan_layers in (False, True):
      pmap = param_mapping.PARAM_MAPPING["flint-v1.1"](hf_cfg, None, scan_layers=scan_layers)
      mapped_keys = []
      for v in pmap.values():
        mapped_keys.extend(_collect_hf_keys(v))
      self.assertEqual(len(mapped_keys), 36734, f"scan_layers={scan_layers}")
      self.assertEqual(set(mapped_keys), set(shapes.keys()), f"scan_layers={scan_layers}")

  @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch / safetensors not available")
  def test_safetensors_dynamic_streaming_and_roundtrip_scanned_and_unscanned(self):
    pt_cfg = FlintConfigPT()
    pt_model = FlintForCausalLMPT(pt_cfg).eval()
    randomize_pt_(pt_model, seed=60)
    hf_weights = export_pt_state_to_hf_dict(pt_model)

    tiny_hf_cfg = {
        "hidden_size": EMB,
        "vocab_size": VOCAB,
        "num_hidden_layers": MINI_LAYERS,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": MLP_DIM,
        "moe_intermediate_size": MOE_MLP_DIM,
        "shared_expert_intermediate_size": SHARED_EXPERTS * MOE_MLP_DIM,
        "num_experts": EXPERTS,
        "mlp_only_layers": list(range(FIRST_DENSE)),
    }
    shape_map = hf_shape.FLINT_HF_WEIGHTS_TO_SHAPE(tiny_hf_cfg)
    self.assertEqual(set(hf_weights.keys()), set(shape_map.keys()))
    for k, arr in hf_weights.items():
      self.assertEqual(list(arr.shape), shape_map[k], f"HF shape mismatch for {k}")

    batch, seq = jax.device_count(), 10
    ids_np = np.random.RandomState(61).randint(0, VOCAB, (batch, seq)).astype(np.int32)
    ref_logits = pt_model(torch.tensor(ids_np, dtype=torch.long))
    pos_j = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None], (batch, seq))
    seg_j = jnp.ones((batch, seq), dtype=jnp.int32)

    with tempfile.TemporaryDirectory() as tmpdir:
      save_safetensors_np(hf_weights, os.path.join(tmpdir, "model.safetensors"))

      for scan_layers in (False, True):
        cfg_nonstream = make_config(scan_layers=scan_layers, safetensors_dynamic_streaming=False)
        cfg_stream = make_config(scan_layers=scan_layers, safetensors_dynamic_streaming=True)
        mesh = maxtext_utils.get_mesh_from_config(cfg_stream)
        _, abstract_model = model_creation_utils.create_nnx_abstract_model(cfg_stream, mesh=mesh)
        abstract_params = nnx.state(abstract_model, nnx.Param)
        _, nonstream_out = load_dynamic.load_safetensors_dynamic_state(tmpdir, abstract_params, cfg_nonstream)
        _, stream_out = load_dynamic.load_safetensors_dynamic_state(tmpdir, abstract_params, cfg_stream)

        flat_ns = flax.traverse_util.flatten_dict(nonstream_out["params"], sep="-")
        flat_st = flax.traverse_util.flatten_dict(stream_out["params"], sep="-")
        self.assertEqual(set(flat_ns.keys()), set(flat_st.keys()))
        for k, ns_val in flat_ns.items():
          np.testing.assert_array_equal(
              np.asarray(jax.device_get(flat_st[k])),
              np.asarray(jax.device_get(ns_val)),
              err_msg=f"Streaming vs non-streaming diff at {k} (scan_layers={scan_layers})",
          )

        # Run forward pass with streamed weights and verify logits match PyTorch.
        with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_stream.logical_axis_rules):
          loaded_model = model_creation_utils.from_config(cfg_stream, mesh=mesh, rngs=nnx.Rngs(0))
          nnx.update(loaded_model, nnx.State(stream_out["params"]))
          mt_logits = loaded_model(
              decoder_input_tokens=jnp.asarray(ids_np),
              decoder_positions=pos_j,
              decoder_segment_ids=seg_j,
              enable_dropout=False,
          )
        assert_close(mt_logits, ref_logits, msg=f"Streamed HF->MaxText logits vs PyTorch (scan={scan_layers})")

        # Export back to HF via process_maxtext_param (saving_to_hf=True) and assert bit-exact round-trip.
        pmap = param_mapping.FLINT_MAXTEXT_TO_HF_PARAM_MAPPING(tiny_hf_cfg, cfg_stream, scan_layers=scan_layers)
        hooks_to_hf = param_mapping.FLINT_MAXTEXT_TO_HF_PARAM_HOOK_FN(
            tiny_hf_cfg, cfg_stream, scan_layers=scan_layers, saving_to_hf=True
        )
        exported_hf = {}
        for mt_key in pmap:
          flat_key = mt_key[len("params-") :] if mt_key.startswith("params-") else mt_key
          weight = jax.device_get(flat_st[flat_key])
          for hf_k, hf_arr in ckpt_utils.process_maxtext_param(mt_key, weight, pmap, hooks_to_hf, shape_map, cfg_stream):
            exported_hf[hf_k] = np.asarray(hf_arr)

        self.assertEqual(set(exported_hf.keys()), set(hf_weights.keys()), f"Exported HF keys (scan={scan_layers})")
        for hf_k, orig_arr in hf_weights.items():
          np.testing.assert_array_equal(
              exported_hf[hf_k],
              orig_arr,
              err_msg=f"Round-trip mismatch for {hf_k} (scan_layers={scan_layers})",
          )


if __name__ == "__main__":
  unittest.main()
