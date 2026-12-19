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

"""PyTorch-reference parity tests for MaxText Flint (`flint-v1.1`).

Pure-JAX/NumPy tests live in `flint_layers_test.py` and `flint_checkpoint_conversion_test.py`
and run on every PR `cpu-unit` job. This module is kept out of `pytest.ini --ignore` so
scheduled `cpu-unit` runs (where `install_torch_cpu` is enabled) execute it automatically.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import os
import unittest

import pytest

try:
  import torch
  from torch import nn
  import torch.nn.functional as F

  HAS_TORCH = True
except ImportError:
  HAS_TORCH = False

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import optax

from maxtext.common.common_types import (
    AttentionType,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
)
from maxtext.configs import pyconfig
from maxtext.layers.attentions import Attention
from maxtext.layers.normalizations import RMSNorm
from maxtext.models import flint
from maxtext.trainers.pre_train import train as train_lib
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

BASE_CONFIG = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")

# 13 layers preserves the full 49-layer Flint topology: 2 dense + 2x4 scanned MoE cycles + 3 MoE tail.
EMB, Q_HEADS, KV_HEADS, HEAD_DIM = 32, 4, 2, 8
MLP_DIM, MOE_MLP_DIM, EXPERTS, TOPK, SHARED_EXPERTS = 48, 16, 4, 2, 2
CYCLE, FIRST_DENSE, SWA_WINDOW, VOCAB = 4, 2, 5, 64
MINI_LAYERS = 13
# Minimal layout hitting dense prefix, 1x2 scanned MoE cycle [SWA+RoPE, Full+NoPE], and MoE tail: (1, 1, 3).
COMPACT_FIRST_DENSE, COMPACT_CYCLE, COMPACT_SWA_WINDOW, COMPACT_LAYERS = 1, 2, 3, 4
ATOL, RTOL = 2e-4, 1e-4

# Provenance of the in-test PyTorch reference (transcribed from `src/transformers/models/flint/`).
REFERENCE_PROVENANCE = {
    "transformers_commit": "16c40148f9221c948bdf09d872e8ee6c0e59ec4c",
    "modeling_flint.py": "70ff5316663e7c578c829e09fa47004720c0255c017be6b5b4c5622be7566c34",
    "configuration_flint.py": "17867c0caaa9eb2cf84684c54b3e8721eb779919bc74eb45f9f3e0372f61783c",
    "hf_checkpoint": "RecursiveSI/flint-v1.1@db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469",
}


@dataclasses.dataclass
class FlintConfigPT:
  """PyTorch reference config matching upstream `transformers.models.flint.FlintConfig`."""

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
    """Per-layer attention types: full on dense prefix, every cycle-th MoE layer, and final layer."""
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
    return list(range(min(self.num_hidden_layers, self.first_num_dense_layers)))


if HAS_TORCH:

  def upcast_pt(t: torch.Tensor) -> torch.Tensor:
    """Upcasts to at least fp32 (preserving fp64 so `.double()` acts as a true fp64 ground truth)."""
    return t.to(torch.promote_types(t.dtype, torch.float32))

  class FlintRMSNormPT(nn.Module):
    """Exact match to `FlintRMSNorm`: fp32 variance and fp32 weight multiply before output cast."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
      super().__init__()
      self.weight = nn.Parameter(torch.ones(hidden_size))
      self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      input_dtype = hidden_states.dtype
      x = upcast_pt(hidden_states)
      x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
      return (upcast_pt(self.weight) * x).to(input_dtype)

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
      router_logits = upcast_pt(flat) @ upcast_pt(self.weight).T
      probs = router_logits.sigmoid()
      if forced_experts is not None:
        selected_experts = forced_experts.reshape(-1, self.top_k).to(torch.long)
        valid = (selected_experts >= 0) & (selected_experts < self.num_experts)
        gather_idx = torch.where(valid, selected_experts, torch.zeros_like(selected_experts))
        routing_weights = torch.where(
            valid, torch.gather(probs, dim=-1, index=gather_idx), torch.zeros_like(probs[:, : self.top_k])
        )
        if self.norm_topk_prob:
          denom = routing_weights.sum(dim=-1, keepdim=True)
          routing_weights = routing_weights / torch.where(denom == 0, torch.ones_like(denom), denom)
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
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)

  def compute_rope_pt(position_ids: torch.Tensor, head_dim: int, rope_theta: float, dtype: torch.dtype):
    compute_dtype = torch.promote_types(dtype, torch.float32)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=compute_dtype) / head_dim))
    freqs = position_ids[..., None].to(compute_dtype) * inv_freq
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
      seg_q, seg_k = segment_ids[:, None, :, None], segment_ids[:, None, None, :]
      allow = allow & (seg_q == seg_k) & (seg_q != 0) & (seg_k != 0)
    if position_ids is not None and segment_ids is not None:
      pos_q, pos_k = position_ids[:, None, :, None], position_ids[:, None, None, :]
      allow = allow & (pos_k <= pos_q)
      if sliding_window is not None:
        allow = allow & ((pos_q - pos_k) < sliding_window)
    return torch.zeros((batch_size, 1, seq_len, seq_len), dtype=torch.float32).masked_fill(~allow, float("-inf"))

  class FlintAttentionPT(nn.Module):
    """GQA attention with per-head QK RMSNorm, SWA+RoPE / Full+NoPE, and learned sinks."""

    def __init__(self, config: FlintConfigPT, layer_idx: int):
      super().__init__()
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

    def forward(self, hidden_states: torch.Tensor, position_embeddings, attention_mask: torch.Tensor) -> torch.Tensor:
      """Applies QK-normed GQA attention with optional RoPE and learned softmax sinks."""
      bsz, seq_len, _ = hidden_states.shape
      q = self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
      k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
      v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
      if self.sliding_window is not None:
        cos, sin = position_embeddings[0].unsqueeze(1), position_embeddings[1].unsqueeze(1)
        q = (q * cos) + (rotate_half_pt(q) * sin)
        k = (k * cos) + (rotate_half_pt(k) * sin)
      k = k[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim)
      k = k.reshape(bsz, self.num_heads, seq_len, self.head_dim)
      v = v[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim)
      v = v.reshape(bsz, self.num_heads, seq_len, self.head_dim)
      attn_weights = torch.matmul(upcast_pt(q), upcast_pt(k).transpose(2, 3)) * self.scaling + attention_mask
      sinks = upcast_pt(self.sinks).reshape(1, -1, 1, 1).expand(*attn_weights.shape[:-1], 1)
      attn_probs = F.softmax(torch.cat([attn_weights, sinks], dim=-1), dim=-1)[..., :-1].to(v.dtype)
      attn_out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
      return self.o_proj(attn_out)

  class FlintDecoderLayerPT(nn.Module):
    """Single Flint decoder layer (dense or sparse MoE)."""

    def __init__(self, config: FlintConfigPT, layer_idx: int):
      super().__init__()
      self.is_moe = layer_idx not in config.mlp_only_layers
      self.input_layernorm = FlintRMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
      self.post_attention_layernorm = FlintRMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
      self.self_attn = FlintAttentionPT(config, layer_idx)
      self.mlp = (
          FlintSparseMoeBlockPT(config) if self.is_moe else FlintMLPPT(config.hidden_size, config.intermediate_size)
      )

    def forward(self, hidden_states: torch.Tensor, position_embeddings, attention_mask, forced_experts=None):
      hidden_states = hidden_states + self.self_attn(
          self.input_layernorm(hidden_states), position_embeddings, attention_mask
      )
      normed = self.post_attention_layernorm(hidden_states)
      mlp_out = self.mlp(normed, forced_experts=forced_experts) if self.is_moe else self.mlp(normed)
      return hidden_states + mlp_out

  class FlintForCausalLMPT(nn.Module):
    """Full PyTorch reference Flint causal LM."""

    def __init__(self, config: FlintConfigPT):
      super().__init__()
      self.config = config
      self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
      self.layers = nn.ModuleList([FlintDecoderLayerPT(config, i) for i in range(config.num_hidden_layers)])
      self.norm = FlintRMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
      self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, position_ids=None, segment_ids=None, forced_routed_experts=None) -> torch.Tensor:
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
            hidden_states, position_embeddings, masks[self.config.layer_types[i]], forced_experts=layer_forced
        )
      return self.lm_head(self.norm(hidden_states))


def t2np(tensor, dtype=None) -> np.ndarray:
  t = tensor.detach().cpu()
  if dtype == np.float64:
    t = t.double()
  elif dtype == np.float32 or (HAS_TORCH and t.dtype == torch.bfloat16):
    t = t.float()
  arr = t.numpy()
  return arr.astype(dtype) if dtype is not None else arr


def t2j(tensor) -> jnp.ndarray:
  return jnp.asarray(t2np(tensor, np.float32))


def assert_close(actual, expected, atol=ATOL, rtol=RTOL, msg=""):
  actual_np = np.asarray(actual, dtype=np.float32)
  expected_np = (
      t2np(expected, np.float32) if HAS_TORCH and isinstance(expected, torch.Tensor) else np.asarray(expected, np.float32)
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
        p.copy_(0.5 * torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype))
      else:
        p.copy_(noise)


def make_config(**kwargs):
  """Builds a small MaxText `flint-v1.1` config for fast PyTorch-parity tests."""
  overrides = {
      "model_name": "flint-v1.1",
      "override_model_config": True,
      "base_emb_dim": EMB,
      "base_num_query_heads": Q_HEADS,
      "base_num_kv_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "base_mlp_dim": MLP_DIM,
      "base_moe_mlp_dim": MOE_MLP_DIM,
      "num_experts": EXPERTS,
      "num_experts_per_tok": TOPK,
      "shared_experts": SHARED_EXPERTS,
      "first_num_dense_layers": FIRST_DENSE,
      "inhomogeneous_layer_cycle_interval": CYCLE,
      "sliding_window_size": SWA_WINDOW,
      "vocab_size": VOCAB,
      "base_num_decoder_layers": MINI_LAYERS,
      "per_device_batch_size": 1,
      "max_target_length": 16,
      "max_prefill_predict_length": 8,
      "max_position_embeddings": 64,
      "scan_layers": False,
      "attention": "dot_product",
      "sparse_matmul": False,
      "megablox": False,
      "use_tokamax_gmm": False,
      "use_tokamax_splash": False,
      "remat_policy": "none",
      "capacity_factor": -1,
      "load_balance_loss_weight": 0.0,
      "matmul_precision": "highest",
      "dtype": "float32",
      "weight_dtype": "float32",
      "float32_logits": True,
      "float32_qk_product": True,
      "float32_gate_logits": True,
      "logits_dot_in_fp32": True,
      "dropout_rate": 0.0,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
  }
  overrides.update(kwargs)
  return pyconfig.initialize(["", BASE_CONFIG], **overrides)


def make_single_mesh(cfg) -> Mesh:
  return Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(cfg.mesh_axes)), cfg.mesh_axes)


def copy_attention(pt_attn, mt_attn: Attention):
  q_heads, kv_heads, hd, emb = pt_attn.num_heads, pt_attn.num_kv_heads, pt_attn.head_dim, pt_attn.q_proj.in_features
  mt_attn.query.kernel.set_value(t2j(pt_attn.q_proj.weight.T).reshape(emb, q_heads, hd))
  mt_attn.key.kernel.set_value(t2j(pt_attn.k_proj.weight.T).reshape(emb, kv_heads, hd))
  mt_attn.value.kernel.set_value(t2j(pt_attn.v_proj.weight.T).reshape(emb, kv_heads, hd))
  mt_attn.out.kernel.set_value(t2j(pt_attn.o_proj.weight.T).reshape(q_heads, hd, emb))
  mt_attn.query_norm.scale.set_value(t2j(pt_attn.q_norm.weight))
  mt_attn.key_norm.scale.set_value(t2j(pt_attn.k_norm.weight))
  mt_attn.sinks.set_value(t2j(pt_attn.sinks))


def pt_layer_tensors_to_mt_map(pt_layer, prefix: tuple[str, ...], tensors: dict[str, np.ndarray], pt_prefix: str = ""):
  """Maps a PyTorch `FlintDecoderLayerPT` parameter/gradient dict to MaxText NNX flat keys (preserving dtype)."""
  p = f"{pt_prefix}." if pt_prefix else ""
  q_h, kv_h, hd, emb = (
      pt_layer.self_attn.num_heads,
      pt_layer.self_attn.num_kv_heads,
      pt_layer.self_attn.head_dim,
      pt_layer.self_attn.q_proj.in_features,
  )
  out = {
      prefix + ("pre_self_attention_layer_norm", "scale"): tensors[f"{p}input_layernorm.weight"],
      prefix + ("post_self_attention_layer_norm", "scale"): tensors[f"{p}post_attention_layernorm.weight"],
      prefix + ("self_attention", "query", "kernel"): tensors[f"{p}self_attn.q_proj.weight"].T.reshape(emb, q_h, hd),
      prefix + ("self_attention", "key", "kernel"): tensors[f"{p}self_attn.k_proj.weight"].T.reshape(emb, kv_h, hd),
      prefix + ("self_attention", "value", "kernel"): tensors[f"{p}self_attn.v_proj.weight"].T.reshape(emb, kv_h, hd),
      prefix + ("self_attention", "out", "kernel"): tensors[f"{p}self_attn.o_proj.weight"].T.reshape(q_h, hd, emb),
      prefix + ("self_attention", "query_norm", "scale"): tensors[f"{p}self_attn.q_norm.weight"],
      prefix + ("self_attention", "key_norm", "scale"): tensors[f"{p}self_attn.k_norm.weight"],
      prefix + ("self_attention", "sinks"): tensors[f"{p}self_attn.sinks"],
  }
  if pt_layer.is_moe:
    out[prefix + ("moe_block", "MoeBlock_0", "gate", "kernel")] = tensors[f"{p}mlp.gate.weight"].T
    n_exp = pt_layer.mlp.num_experts
    out[prefix + ("moe_block", "MoeBlock_0", "wi_0")] = np.stack(
        [tensors[f"{p}mlp.experts.{e}.gate_proj.weight"].T for e in range(n_exp)], axis=0
    )
    out[prefix + ("moe_block", "MoeBlock_0", "wi_1")] = np.stack(
        [tensors[f"{p}mlp.experts.{e}.up_proj.weight"].T for e in range(n_exp)], axis=0
    )
    out[prefix + ("moe_block", "MoeBlock_0", "wo")] = np.stack(
        [tensors[f"{p}mlp.experts.{e}.down_proj.weight"].T for e in range(n_exp)], axis=0
    )
    out[prefix + ("moe_block", "shared_experts", "wi_0", "kernel")] = tensors[f"{p}mlp.shared_expert.gate_proj.weight"].T
    out[prefix + ("moe_block", "shared_experts", "wi_1", "kernel")] = tensors[f"{p}mlp.shared_expert.up_proj.weight"].T
    out[prefix + ("moe_block", "shared_experts", "wo", "kernel")] = tensors[f"{p}mlp.shared_expert.down_proj.weight"].T
  else:
    out[prefix + ("mlp", "wi_0", "kernel")] = tensors[f"{p}mlp.gate_proj.weight"].T
    out[prefix + ("mlp", "wi_1", "kernel")] = tensors[f"{p}mlp.up_proj.weight"].T
    out[prefix + ("mlp", "wo", "kernel")] = tensors[f"{p}mlp.down_proj.weight"].T
  return out


def pt_model_tensors_to_mt_map(
    pt_model, tensors: dict[str, np.ndarray] | None = None, dtype=None
) -> dict[tuple[str, ...], np.ndarray]:
  """Maps all PyTorch `FlintForCausalLMPT` weights (or a supplied tensor/grad dict) to unscanned MaxText keys."""
  if tensors is None:
    tensors = {name: t2np(param, dtype=dtype) for name, param in pt_model.named_parameters()}
  out = {
      ("token_embedder", "embedding"): tensors["embed_tokens.weight"],
      ("decoder", "decoder_norm", "scale"): tensors["norm.weight"],
      ("decoder", "logits_dense", "kernel"): tensors["lm_head.weight"].T,
  }
  for i, pt_layer in enumerate(pt_model.layers):
    out.update(pt_layer_tensors_to_mt_map(pt_layer, ("decoder", f"layers_{i}"), tensors, f"layers.{i}"))
  return out


def stack_unscanned_to_scanned_map(src_map: dict[tuple[str, ...], np.ndarray], dst_flat, cfg):
  """Stacks unscanned flat arrays into scanned Flint layout when `cfg.scan_layers=True`."""
  if not cfg.scan_layers:
    return {tuple(map(str, path)): src_map[tuple(map(str, path))] for path, _ in dst_flat}
  num_prefix, num_blocks, _ = flint.scan_layout(cfg)
  cycle = cfg.inhomogeneous_layer_cycle_interval
  out = {}
  for path, var in dst_flat:
    key = tuple(map(str, path))
    if "scanned_blocks" in key:
      idx = key.index("scanned_blocks")
      sub_id = int(key[idx + 1].split("_")[1])
      slices = [
          src_map[key[:idx] + (f"layers_{num_prefix + b * cycle + sub_id}",) + key[idx + 2 :]] for b in range(num_blocks)
      ]
      value = np.stack(slices, axis=0)
      if value.ndim > cfg.param_scan_axis:
        value = np.moveaxis(value, 0, cfg.param_scan_axis)
    else:
      value = src_map[key]
    assert value.shape == var.get_value().shape, f"Shape mismatch at {key}: {value.shape} vs {var.get_value().shape}"
    out[key] = value
  return out


def build_mt_from_pt(pt_model, cfg, mesh: Mesh, model_mode: str = MODEL_MODE_TRAIN):
  """Materializes an unscanned or scanned MaxText Flint model directly from `pt_model` via abstract graphdef."""
  _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh, model_mode=model_mode)
  nnx.pop(abs_model, nnx.RngState, nnx.RngCount)
  graphdef, abs_params, abs_rest = nnx.split(abs_model, nnx.Param, ...)
  src_map = pt_model_tensors_to_mt_map(pt_model, dtype=np.float32)
  abs_flat = list(nnx.to_flat_state(abs_params))
  mapped = stack_unscanned_to_scanned_map(src_map, abs_flat, cfg)

  def _place(arr, spec):
    val = jnp.asarray(arr, dtype=spec.dtype)
    return jax.device_put(val, spec.sharding) if getattr(spec, "sharding", None) is not None else val

  params_flat = [(path, var.replace(_place(mapped[tuple(map(str, path))], var.get_value()))) for path, var in abs_flat]
  rest_flat = [
      (path, var.replace(_place(np.zeros(var.get_value().shape, dtype=np.float32), var.get_value())))
      for path, var in nnx.to_flat_state(abs_rest)
  ]
  return nnx.merge(graphdef, nnx.from_flat_state(params_flat), nnx.from_flat_state(rest_flat))


def _compact_overrides(**extra) -> dict:
  """Returns compact `(1, 1, 3)` topology overrides for fast PyTorch-parity tests."""
  overrides = {
      "base_num_decoder_layers": COMPACT_LAYERS,
      "first_num_dense_layers": COMPACT_FIRST_DENSE,
      "inhomogeneous_layer_cycle_interval": COMPACT_CYCLE,
      "sliding_window_size": COMPACT_SWA_WINDOW,
  }
  overrides.update(extra)
  return overrides


def build_matched_models(
    mesh: Mesh,
    *,
    seed: int = 20,
    num_layers: int = MINI_LAYERS,
    compact: bool = False,
    build_unscanned: bool = True,
    build_scanned: bool = True,
    train: bool = False,
    **cfg_overrides,
):
  """Builds PyTorch and requested unscanned/scanned MaxText models without constructing unused variants."""
  if compact:
    first_dense = cfg_overrides.setdefault("first_num_dense_layers", COMPACT_FIRST_DENSE)
    cycle = cfg_overrides.setdefault("inhomogeneous_layer_cycle_interval", COMPACT_CYCLE)
    swa = cfg_overrides.setdefault("sliding_window_size", COMPACT_SWA_WINDOW)
  else:
    first_dense = cfg_overrides.get("first_num_dense_layers", FIRST_DENSE)
    cycle = cfg_overrides.get("inhomogeneous_layer_cycle_interval", CYCLE)
    swa = cfg_overrides.get("sliding_window_size", SWA_WINDOW)
  pt_cfg = FlintConfigPT(
      num_hidden_layers=num_layers, first_num_dense_layers=first_dense, cycle_interval=cycle, sliding_window=swa
  )
  pt_model = FlintForCausalLMPT(pt_cfg)  # pylint: disable=possibly-used-before-assignment
  pt_model.train(train)
  randomize_pt_(pt_model, seed=seed)
  cfg_u = make_config(base_num_decoder_layers=num_layers, scan_layers=False, **cfg_overrides) if build_unscanned else None
  cfg_s = make_config(base_num_decoder_layers=num_layers, scan_layers=True, **cfg_overrides) if build_scanned else None
  mu = build_mt_from_pt(pt_model, cfg_u, mesh) if build_unscanned else None
  ms = build_mt_from_pt(pt_model, cfg_s, mesh) if build_scanned else None
  return pt_model, mu, ms, cfg_u, cfg_s


def make_jit_forward(model, cfg, mesh: Mesh):
  """Returns `(run, params, rest)` for stateless `enable_dropout=False` calls without mutating `model`."""
  view = nnx.merge(*nnx.split(model), copy=True)
  nnx.pop(view, nnx.RngState, nnx.RngCount)
  graphdef, params, rest = nnx.split(view, nnx.Param, ...)

  @jax.jit
  def _run(p, r, kw):
    return nnx.merge(graphdef, p, r, copy=True)(**kw, enable_dropout=False)

  def run(p=params, r=rest, /, **call_kwargs):
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return _run(p, r, call_kwargs)

  return run, params, rest


def make_jit_cached_step(model, cfg, mesh: Mesh, model_mode: str):
  """Returns a jitted `(p, r, **kw) -> (logits, new_r)` runner preserving updated KV-cache state."""
  view = nnx.merge(*nnx.split(model), copy=True)
  nnx.pop(view, nnx.RngState, nnx.RngCount)
  graphdef, params, rest = nnx.split(view, nnx.Param, ...)

  @jax.jit
  def _run(p, r, kw):
    mod = nnx.merge(graphdef, p, r, copy=True)
    logits = mod(**kw, enable_dropout=False, model_mode=model_mode)
    _, _, new_r = nnx.split(mod, nnx.Param, ...)
    return logits, new_r

  def run(p, r, /, **call_kwargs):
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return _run(p, r, call_kwargs)

  return run, params, rest


def make_jit_module_call(module, cfg, mesh: Mesh, fn):
  """Returns a jitted runner executing `fn(merged_module, *args, **kwargs)` without mutating `module`."""
  view = nnx.merge(*nnx.split(module), copy=True)
  nnx.pop(view, nnx.RngState, nnx.RngCount)
  graphdef, params, rest = nnx.split(view, nnx.Param, ...)

  @jax.jit
  def _run(p, r, args, kw):
    return fn(nnx.merge(graphdef, p, r, copy=True), *args, **kw)

  def run(*args, p=params, r=rest, **kw):
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return _run(p, r, args, kw)

  return run, params, rest


@unittest.skipUnless(HAS_TORCH, "PyTorch not available")
@pytest.mark.scheduled_only
class FlintLayerReferenceParityTest(unittest.TestCase):
  """Layer-wise parity against PyTorch reference (`RMSNorm`, `Attention`, `FlintDecoderLayer`)."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = make_config()
    cls.pt_cfg = FlintConfigPT()
    cls.mesh = make_single_mesh(cls.config)

  def test_rmsnorm_scale_in_fp32_parity(self):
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
          num_features=EMB, dtype=jnp_dtype, weight_dtype=jnp_dtype, epsilon=1e-6, scale_in_fp32=True, rngs=nnx.Rngs(0)
      )
      mt_norm.scale.set_value(jnp.asarray(w_np, dtype=jnp_dtype))
      assert_close(
          mt_norm(jnp.asarray(x_np, dtype=jnp_dtype)),
          pt_norm(torch.tensor(x_np, dtype=pt_dtype)),
          atol=atol,
          rtol=1e-3,
          msg=dtype_name,
      )

  def test_attention_swa_rope_and_full_nope_parity(self):
    seq = 8
    x_np = np.random.RandomState(11).randn(1, seq, EMB).astype(np.float32)
    pos_np = np.arange(seq, dtype=np.int32)[None]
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
      ref_out = pt_attn(
          torch.tensor(x_np),
          compute_rope_pt(torch.tensor(pos_np), HEAD_DIM, self.pt_cfg.rope_theta, torch.float32),
          build_attention_mask_pt(seq, None if is_full else SWA_WINDOW),
      )
      run_attn, _, _ = make_jit_module_call(
          mt_attn, self.config, self.mesh, lambda m, x, p, s: m(x, x, p, decoder_segment_ids=s, deterministic=True)[0]
      )
      mt_out = run_attn(jnp.asarray(x_np), jnp.asarray(pos_np), seg_j)
      assert_close(mt_out, ref_out, msg=f"Attention parity layer {layer_idx} (is_full={is_full})")

  def test_decoder_layer_dense_and_moe_sparse_and_dense_matmul_parity(self):
    # Dense layer 0 ignores `sparse_matmul`, so test it once; MoE layers check both dense and sparse matmul.
    cases = ((False, 0, 4), (False, 2, 6), (False, 5, 2), (True, 2, 6), (True, 5, 2))
    cfgs = {sm: make_config(sparse_matmul=sm) for sm in (False, True)}
    for sparse_matmul, layer_idx, seq in cases:
      cfg = cfgs[sparse_matmul]
      pt_layer = FlintDecoderLayerPT(self.pt_cfg, layer_idx=layer_idx).eval()
      randomize_pt_(pt_layer, seed=200 + layer_idx)
      mt_layer = flint.FlintDecoderLayer(
          config=cfg, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, layer_idx=layer_idx, rngs=nnx.Rngs(0)
      )
      tensors = {n: t2np(p, np.float32) for n, p in pt_layer.named_parameters()}
      mapped = pt_layer_tensors_to_mt_map(pt_layer, (), tensors)
      nnx.update(
          mt_layer,
          nnx.from_flat_state(
              [
                  (path, var.replace(jnp.asarray(mapped[tuple(map(str, path))])))
                  for path, var in nnx.to_flat_state(nnx.state(mt_layer, nnx.Param))
              ]
          ),
      )
      x_np = np.random.RandomState(300 + layer_idx).randn(1, seq, EMB).astype(np.float32)
      pos_np = np.arange(seq, dtype=np.int32)[None]
      ref_out = pt_layer(
          torch.tensor(x_np),
          compute_rope_pt(torch.tensor(pos_np), HEAD_DIM, self.pt_cfg.rope_theta, torch.float32),
          build_attention_mask_pt(seq, None if flint.is_full_attention_layer(layer_idx, cfg) else SWA_WINDOW),
      )
      run_layer, _, _ = make_jit_module_call(
          mt_layer,
          cfg,
          self.mesh,
          lambda m, x, p, s: m(
              x, decoder_segment_ids=s, decoder_positions=p, deterministic=True, model_mode=MODEL_MODE_TRAIN
          )[0],
      )
      mt_out = run_layer(jnp.asarray(x_np), jnp.asarray(pos_np), jnp.ones((1, seq), dtype=jnp.int32))
      assert_close(mt_out, ref_out, msg=f"FlintDecoderLayer lyr={layer_idx} sparse_matmul={sparse_matmul}")


@unittest.skipUnless(HAS_TORCH, "PyTorch not available")
@pytest.mark.scheduled_only
class FlintForwardReferenceParityTest(unittest.TestCase):
  """Full-model forward, padding/packing, KV-cache, and router-replay parity against PyTorch."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.mesh = make_single_mesh(make_config())
    cls.pt13, cls.mu13, cls.ms13, cls.cfg_u13, cls.cfg_s13 = build_matched_models(
        cls.mesh, seed=20, num_layers=MINI_LAYERS
    )
    cls.pt_c, _, cls.ms_c, _, cls.cfg_sc = build_matched_models(
        cls.mesh, seed=30, num_layers=COMPACT_LAYERS, compact=True, build_unscanned=False
    )
    cls.run_u13 = staticmethod(make_jit_forward(cls.mu13, cls.cfg_u13, cls.mesh)[0])
    cls.run_s13 = staticmethod(make_jit_forward(cls.ms13, cls.cfg_s13, cls.mesh)[0])
    cls.run_sc = staticmethod(make_jit_forward(cls.ms_c, cls.cfg_sc, cls.mesh)[0])

  def test_full_13layer_forward_scanned_unscanned_and_seq1(self):
    seq = 8
    ids_np = np.random.RandomState(42 + seq).randint(0, VOCAB, (1, seq))
    ref_logits = self.pt13(torch.tensor(ids_np, dtype=torch.long))
    kw = {
        "decoder_input_tokens": jnp.asarray(ids_np, jnp.int32),
        "decoder_positions": jnp.arange(seq, dtype=jnp.int32)[None],
        "decoder_segment_ids": jnp.ones((1, seq), jnp.int32),
    }
    out_u = self.run_u13(**kw)
    out_s = self.run_s13(**kw)
    assert_close(out_u, ref_logits, msg=f"13L unscanned vs PyTorch (seq={seq})")
    assert_close(out_s, out_u, atol=1e-5, rtol=1e-5, msg=f"13L scanned vs unscanned (seq={seq})")

    # Check seq=1 on the scanned 13L model against PyTorch (unscanned seq=1 has no distinct branch).
    ids1 = np.random.RandomState(43).randint(0, VOCAB, (1, 1))
    out_s1 = self.run_s13(
        decoder_input_tokens=jnp.asarray(ids1, jnp.int32),
        decoder_positions=jnp.zeros((1, 1), jnp.int32),
        decoder_segment_ids=jnp.ones((1, 1), jnp.int32),
    )
    assert_close(out_s1, self.pt13(torch.tensor(ids1, dtype=torch.long)), msg="13L scanned vs PyTorch (seq=1)")

  def test_padded_batch_and_packed_documents_parity(self):
    cfg_pad = make_config(
        **_compact_overrides(scan_layers=True, per_device_batch_size=2), moe_exclude_padding_from_routing=True
    )
    run_pad, _, _ = make_jit_forward(build_mt_from_pt(self.pt_c, cfg_pad, self.mesh), cfg_pad, self.mesh)
    rng = np.random.RandomState(77)
    doc1 = rng.randint(1, VOCAB, (1, 4)).astype(np.int32)
    doc2 = rng.randint(1, VOCAB, (1, 4)).astype(np.int32)
    doc3 = rng.randint(1, VOCAB, (1, 7)).astype(np.int32)
    # Row 0: two packed docs + non-zero padding. Row 1: single right-padded doc + non-zero padding.
    ids = np.stack(
        [
            np.concatenate([doc1[0], doc2[0], rng.randint(1, VOCAB, (2,), dtype=np.int32)]),
            np.concatenate([doc3[0], rng.randint(1, VOCAB, (3,), dtype=np.int32)]),
        ]
    )
    seg = jnp.asarray([[1] * 4 + [2] * 4 + [0] * 2, [1] * 7 + [0] * 3], dtype=jnp.int32)
    pos = jnp.asarray([[0, 1, 2, 3, 0, 1, 2, 3, 0, 0], list(range(7)) + [0, 0, 0]], dtype=jnp.int32)
    out = run_pad(decoder_input_tokens=jnp.asarray(ids), decoder_positions=pos, decoder_segment_ids=seg)
    assert_close(out[0, :4], self.pt_c(torch.tensor(doc1, dtype=torch.long))[0], msg="Packed doc 1 vs PyTorch")
    assert_close(out[0, 4:8], self.pt_c(torch.tensor(doc2, dtype=torch.long))[0], msg="Packed doc 2 vs PyTorch")
    assert_close(out[1, :7], self.pt_c(torch.tensor(doc3, dtype=torch.long))[0], msg="Padded row 1 vs PyTorch")

  def test_kv_cache_prefill_and_autoregressive_parity(self):
    # Keeps both scan_layers=False and True so unscanned KV-cache parity stays covered on scheduled CI.
    total, prompt, pad = 6, 3, 4  # total > COMPACT_SWA_WINDOW=3
    ids_np = np.random.RandomState(88).randint(0, VOCAB, (1, total)).astype(np.int32)
    ref_logits = self.pt_c(torch.tensor(ids_np, dtype=torch.long))
    ids_p = jnp.concatenate([jnp.asarray(ids_np[:, :prompt]), jnp.zeros((1, pad - prompt), jnp.int32)], axis=1)
    pos_p = jnp.arange(pad, dtype=jnp.int32)[None]
    seg_p = (jnp.arange(pad) < prompt).astype(jnp.int32)[None]

    for scan_layers in (False, True):
      cfg_inf = make_config(**_compact_overrides(scan_layers=scan_layers, max_prefill_predict_length=pad))
      m_inf = build_mt_from_pt(self.pt_c, cfg_inf, self.mesh, model_mode=MODEL_MODE_PREFILL)
      run_prefill, p_inf, r_inf = make_jit_cached_step(m_inf, cfg_inf, self.mesh, MODEL_MODE_PREFILL)
      run_ar, _, _ = make_jit_cached_step(m_inf, cfg_inf, self.mesh, MODEL_MODE_AUTOREGRESSIVE)
      logits_p, r_inf = run_prefill(
          p_inf, r_inf, decoder_input_tokens=ids_p, decoder_positions=pos_p, decoder_segment_ids=seg_p
      )
      assert_close(logits_p[:, :prompt], ref_logits[:, :prompt], msg=f"Prefill scan={scan_layers}")
      for t in range(prompt, total):
        logits_t, r_inf = run_ar(
            p_inf,
            r_inf,
            decoder_input_tokens=jnp.asarray(ids_np[:, t : t + 1]),
            decoder_positions=jnp.array([[t]], dtype=jnp.int32),
            decoder_segment_ids=None,
        )
        assert_close(logits_t[:, 0], ref_logits[:, t], msg=f"AR step {t} scan={scan_layers}")

  def test_forced_routed_experts_router_replay_parity(self):
    seq = 6
    ids_np = np.random.RandomState(91).randint(0, VOCAB, (1, seq)).astype(np.int32)
    forced = np.full((1, seq, COMPACT_LAYERS, TOPK), -1, dtype=np.int32)
    for lyr in range(COMPACT_FIRST_DENSE, COMPACT_LAYERS):
      for t in range(seq):
        forced[0, t, lyr] = [(lyr + t) % EXPERTS, (lyr + t + 1) % EXPERTS]
    forced[0, -1, COMPACT_FIRST_DENSE:, 1] = -1
    ref = self.pt_c(torch.tensor(ids_np, dtype=torch.long), forced_routed_experts=torch.tensor(forced))
    out_s = self.run_sc(
        decoder_input_tokens=jnp.asarray(ids_np),
        decoder_positions=jnp.arange(seq, dtype=jnp.int32)[None],
        decoder_segment_ids=jnp.ones((1, seq), jnp.int32),
        forced_routed_experts=jnp.asarray(forced),
    )
    assert_close(out_s, ref, msg="Router replay scanned vs PyTorch")


@unittest.skipUnless(HAS_TORCH, "PyTorch not available")
@pytest.mark.scheduled_only
class FlintBackwardReferenceParityTest(unittest.TestCase):
  """Scanned all-leaf backward and 3-step AdamW parity against PyTorch.

  Unscanned-vs-scanned/remat=full gradient parity and 4-device AUTO/EXPLICIT sharding parity run on every
  PR in `flint_layers_test.py::FlintGradAndShardingTest`.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.mesh = make_single_mesh(make_config())

  def test_backward_all_leaves_and_multi_step_adamw(self):
    pt_model, _, ms_none, _, cfg_none = build_matched_models(
        self.mesh, seed=40, num_layers=COMPACT_LAYERS, compact=True, build_unscanned=False, train=True
    )

    seq = 6
    ids_np = np.random.RandomState(55).randint(0, VOCAB, (1, seq)).astype(np.int32)
    targets_np = np.random.RandomState(56).randint(0, VOCAB, (1, seq)).astype(np.int32)
    ids_j, targets_j = jnp.asarray(ids_np), jnp.asarray(targets_np)
    pos_j = jnp.arange(seq, dtype=jnp.int32)[None]
    seg_j = jnp.ones((1, seq), dtype=jnp.int32)

    pt_opt = torch.optim.AdamW(pt_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    pt_loss = F.cross_entropy(
        pt_model(torch.tensor(ids_np, dtype=torch.long)).reshape(-1, VOCAB),
        torch.tensor(targets_np, dtype=torch.long).reshape(-1),
    )
    pt_loss.backward()
    pt_grad_dict = {
        name: (t2np(p.grad, np.float32) if p.grad is not None else np.zeros(p.shape, dtype=np.float32))
        for name, p in pt_model.named_parameters()
    }
    pt_u_grads = pt_model_tensors_to_mt_map(pt_model, pt_grad_dict)
    pt_opt.step()
    pt_opt.zero_grad()

    tx = optax.adamw(learning_rate=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0)
    view = nnx.merge(*nnx.split(ms_none), copy=True)
    nnx.pop(view, nnx.RngState, nnx.RngCount)
    gd, p_none, r_none = nnx.split(view, nnx.Param, ...)

    @jax.jit
    def step_none(p, r, opt_state):
      def loss_fn(pi):
        logits = nnx.merge(gd, pi, r, copy=True)(
            decoder_input_tokens=ids_j, decoder_positions=pos_j, decoder_segment_ids=seg_j, enable_dropout=False
        )
        return optax.softmax_cross_entropy_with_integer_labels(logits, targets_j).mean()

      loss, grads = jax.value_and_grad(loss_fn)(p)
      updates, new_opt_state = tx.update(grads, opt_state, p)
      return loss, grads, optax.apply_updates(p, updates), new_opt_state

    opt_state = jax.jit(tx.init)(p_none)
    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_none.logical_axis_rules):
      loss_none, grads_none, p_none, opt_state = step_none(p_none, r_none, opt_state)

    assert_close(loss_none, pt_loss, atol=1e-4, msg="Train loss scanned vs PyTorch")
    none_flat = list(nnx.to_flat_state(grads_none))
    stacked_pt = stack_unscanned_to_scanned_map(pt_u_grads, none_flat, cfg_none)
    self.assertEqual({tuple(map(str, k)) for k, _ in none_flat}, set(stacked_pt.keys()))
    for path, var in none_flat:
      key = tuple(map(str, path))
      gn = np.asarray(var.get_value())
      self.assertTrue(np.all(np.isfinite(gn)), f"Non-finite grad at {key}")
      assert_close(gn, stacked_pt[key], atol=5e-4, rtol=5e-4, msg=f"Scanned grad mismatch at {key}")

    for step in range(2, 4):
      pt_l = F.cross_entropy(
          pt_model(torch.tensor(ids_np, dtype=torch.long)).reshape(-1, VOCAB),
          torch.tensor(targets_np, dtype=torch.long).reshape(-1),
      )
      pt_l.backward()
      pt_opt.step()
      pt_opt.zero_grad()
      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg_none.logical_axis_rules):
        mt_l, _, p_none, opt_state = step_none(p_none, r_none, opt_state)
      assert_close(mt_l, pt_l, atol=2e-4, msg=f"AdamW step {step} loss parity")


def _rel_fro(actual, expected) -> float:
  """Relative Frobenius error `||actual - expected|| / ||expected||` in float64."""
  a, e = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
  return float(np.linalg.norm(a - e) / max(np.linalg.norm(e), 1e-30))


def _flat_values(state) -> dict[tuple[str, ...], np.ndarray]:
  return {tuple(map(str, k)): np.asarray(v.get_value()) for k, v in nnx.to_flat_state(state)}


def _maxtext_switch_lb_loss_reference(router_logs, token_mask, num_experts, top_k, weight) -> float:
  """Recomputes MaxText's Switch-style `moe_lb_loss` for Flint's sigmoid router from PyTorch router outputs."""
  mask = np.asarray(token_mask, np.float64)
  bsz, seq = mask.shape
  valid_rows = mask.sum(axis=1) > 0
  losses = []
  for logits, selected in router_logs:
    logits_np = t2np(logits, np.float64).reshape(bsz, seq, num_experts)
    selected_np = t2np(selected).reshape(bsz, seq, top_k)
    probs = torch.softmax(torch.sigmoid(torch.tensor(logits_np)), dim=-1).numpy()
    counts = np.zeros((bsz, seq, num_experts))
    for slot in range(top_k):
      counts += np.eye(num_experts)[selected_np[..., slot]]
    denom = np.maximum(mask.sum(axis=1), 1.0)[:, None]
    density = (counts * mask[..., None]).sum(axis=1) / denom / top_k
    mean_probs = (probs * mask[..., None]).sum(axis=1) / denom
    per_seq = np.where(valid_rows, (density * mean_probs).sum(axis=-1), 0.0)
    losses.append(per_seq.sum() / (max(valid_rows.sum(), 1) * num_experts) * num_experts**2 * weight)
  return float(np.mean(losses))


def _load_pt_layer_into_mt(pt_layer, mt_layer):
  tensors = {n: t2np(p, np.float32) for n, p in pt_layer.named_parameters()}
  mapped = pt_layer_tensors_to_mt_map(pt_layer, (), tensors)
  nnx.update(
      mt_layer,
      nnx.from_flat_state(
          [
              (path, var.replace(jnp.asarray(mapped[tuple(map(str, path))])))
              for path, var in nnx.to_flat_state(nnx.state(mt_layer, nnx.Param))
          ]
      ),
  )


@unittest.skipUnless(HAS_TORCH, "PyTorch not available")
@pytest.mark.scheduled_only
class FlintExtendedReferenceParityTest(unittest.TestCase):
  """Extended PyTorch-reference parity: masks, router top-k, extreme routing, HF loss, and block VJPs."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = make_config(**_compact_overrides())
    cls.pt_cfg = FlintConfigPT(
        num_hidden_layers=COMPACT_LAYERS,
        first_num_dense_layers=COMPACT_FIRST_DENSE,
        cycle_interval=COMPACT_CYCLE,
        sliding_window=COMPACT_SWA_WINDOW,
    )
    cls.mesh = make_single_mesh(cls.config)

  def test_attention_mask_parity_zero_mismatches(self):
    """Causal, sliding-window, and packed-document masks match PyTorch with zero mismatches + neg controls."""
    seq = 10
    seg = np.array([[1] * seq, [1] * 4 + [2] * 4 + [0] * 2], dtype=np.int32)
    pos = np.array([list(range(seq)), list(range(4)) + list(range(4)) + [0] * 2], dtype=np.int32)
    query = jnp.zeros((2, seq, Q_HEADS, HEAD_DIM), jnp.float32)
    key = jnp.zeros((2, seq, KV_HEADS, HEAD_DIM), jnp.float32)
    valid_q = seg != 0

    def ref_allowed(window, use_segments=True):
      mask = build_attention_mask_pt(
          seq,
          window,
          torch.tensor(seg) if use_segments else None,
          torch.tensor(pos) if use_segments else None,
          batch_size=2,
      )
      return torch.isfinite(mask[:, 0]).numpy()

    def num_mismatches(mt_allow, ref_allow):
      return int(np.sum((mt_allow != ref_allow) & valid_q[:, :, None]))

    for layer_idx, window in ((0, None), (1, COMPACT_SWA_WINDOW)):
      # Build just the single layer rather than a full Transformer.
      layer = flint.FlintDecoderLayer(self.config, mesh=self.mesh, layer_idx=layer_idx, rngs=nnx.Rngs(0))
      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.config.logical_axis_rules):
        mt_mask = np.asarray(
            layer.self_attention.attention_op.generate_attention_mask(query, key, jnp.asarray(seg), MODEL_MODE_TRAIN)
        )
      mt_mask = mt_mask.reshape(2, seq, seq)
      mt_allow = mt_mask if mt_mask.dtype == np.bool_ else mt_mask == 0
      self.assertEqual(num_mismatches(mt_allow, ref_allowed(window)), 0, f"Layer {layer_idx} mask mismatches")
      self.assertGreater(num_mismatches(mt_allow, ref_allowed(window, use_segments=False)), 0)
      if window is not None:
        self.assertGreater(num_mismatches(mt_allow, ref_allowed(window + 1)), 0)

  def test_router_topk_agreement_with_tie_margin(self):
    """Top-k expert ids agree on >= 99% of non-tied (> 8 ULP) tokens and weights match, with neg control."""
    num_experts, top_k, tokens = 16, 4, 512
    cfg = make_config(**_compact_overrides(num_experts=num_experts, num_experts_per_tok=top_k))
    pt_router = FlintTopKRouterPT(FlintConfigPT(num_experts=num_experts, num_experts_per_tok=top_k))  # pylint: disable=possibly-used-before-assignment
    randomize_pt_(pt_router, seed=71, std=0.3)
    moe_block = flint.FlintDecoderLayer(cfg, mesh=self.mesh, layer_idx=1, rngs=nnx.Rngs(0)).moe_block.MoeBlock_0
    moe_block.gate.kernel.set_value(t2j(pt_router.weight.T))

    x_np = np.random.RandomState(72).randn(1, tokens, EMB).astype(np.float32)
    ref_logits, ref_w, ref_idx = pt_router(torch.tensor(x_np))
    ref_w_np, ref_idx_np = t2np(ref_w), t2np(ref_idx)
    sorted_probs = -np.sort(-t2np(torch.sigmoid(ref_logits)), axis=-1)
    boundary = sorted_probs[:, top_k - 1].astype(np.float32)
    not_tied = (boundary - sorted_probs[:, top_k]) > 8 * np.spacing(boundary)
    self.assertGreater(float(not_tied.mean()), 0.9)

    def maxtext_topk():
      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        gate_logits, pre_bias = moe_block.gate(jnp.asarray(x_np))
        weights, indices = moe_block.get_topk(gate_logits, pre_bias)
      return np.asarray(weights).reshape(tokens, top_k), np.asarray(indices).reshape(tokens, top_k)

    def agreement(mt_idx):
      same = np.all(np.sort(mt_idx, axis=-1) == np.sort(ref_idx_np, axis=-1), axis=-1)
      return float(same[not_tied].mean()), same

    mt_w, mt_idx = maxtext_topk()
    rate, same = agreement(mt_idx)
    self.assertGreaterEqual(rate, 0.99, f"Top-k agreement {rate:.4f} on non-tied tokens")
    np.testing.assert_allclose(
        np.take_along_axis(mt_w, np.argsort(mt_idx, axis=-1), axis=-1)[same],
        np.take_along_axis(ref_w_np, np.argsort(ref_idx_np, axis=-1), axis=-1)[same],
        atol=1e-6,
        rtol=1e-5,
    )
    orig = moe_block.gate.kernel.get_value()
    moe_block.gate.kernel.set_value(orig + 0.3 * jnp.asarray(np.random.RandomState(73).randn(*orig.shape), jnp.float32))
    self.assertLess(agreement(maxtext_topk()[1])[0], 0.9)
    moe_block.gate.kernel.set_value(orig)

  def test_forced_routing_extreme_patterns_dense_and_sparse(self):
    """All tokens on the same/last experts and single-slot routing match PyTorch for dense and sparse paths."""
    num_layers, seq = 3, 4  # 1 dense Full + 1 MoE SWA + 1 MoE Full (> COMPACT_SWA_WINDOW=3)
    ids_np = np.random.RandomState(74).randint(0, VOCAB, (1, seq)).astype(np.int32)
    pos_j = jnp.arange(seq, dtype=jnp.int32)[None]
    seg_j = jnp.ones((1, seq), dtype=jnp.int32)
    patterns = {
        "all on [0, 1]": [0, 1],
        "all on last two": [EXPERTS - 1, EXPERTS - 2],
        "single slot on last": [EXPERTS - 1, -1],
    }
    pt_model, _, _, _, _ = build_matched_models(
        self.mesh, seed=75, num_layers=num_layers, compact=True, build_unscanned=False, build_scanned=False
    )
    refs = {}
    forced_j = {}
    for name, slots in patterns.items():
      forced = np.full((1, seq, num_layers, TOPK), -1, dtype=np.int32)
      forced[:, :, COMPACT_FIRST_DENSE:, :] = slots
      refs[name] = pt_model(torch.tensor(ids_np, dtype=torch.long), forced_routed_experts=torch.tensor(forced))
      forced_j[name] = jnp.asarray(forced)
    for sparse_matmul in (False, True):
      cfg_u = make_config(
          **_compact_overrides(base_num_decoder_layers=num_layers, scan_layers=False), sparse_matmul=sparse_matmul
      )
      run_u, _, _ = make_jit_forward(build_mt_from_pt(pt_model, cfg_u, self.mesh), cfg_u, self.mesh)
      for name in patterns:
        out = run_u(
            decoder_input_tokens=jnp.asarray(ids_np),
            decoder_positions=pos_j,
            decoder_segment_ids=seg_j,
            forced_routed_experts=forced_j[name],
        )
        assert_close(out, refs[name], msg=f"{name} (sparse_matmul={sparse_matmul})")

  def test_hf_labels_ignore_index_and_lb_loss_reference_parity(self):
    """`train.loss_fn` matches HF `labels=` (`ignore_index=-100`) and reference Switch `moe_lb_loss`."""
    bsz, seq, lb_weight = 2, 8, 0.01
    pt_model, _, _, _, _ = build_matched_models(
        self.mesh, seed=76, num_layers=COMPACT_LAYERS, compact=True, build_unscanned=False, build_scanned=False
    )
    router_logs = []
    for layer in pt_model.layers:
      if layer.is_moe:
        layer.mlp.gate.register_forward_hook(lambda _m, _i, out: router_logs.append((out[0], out[2])))

    ids = np.random.RandomState(77).randint(1, VOCAB, (bsz, seq + 1)).astype(np.int32)
    seg = np.array([[1] * 3 + [2] * 3 + [0] * 2, [1] * 6 + [0] * 2], dtype=np.int32)
    pos = np.array([list(range(3)) * 2 + [0, 0], list(range(6)) + [0, 0]], dtype=np.int32)
    comp_mask = seg.copy()
    comp_mask[1, :3] = 0

    def make_batch(s_arr, p_arr, t_mask):
      return {
          "inputs": jnp.asarray(ids[:, :seq], jnp.int32),
          "targets": jnp.asarray(ids[:, 1 : seq + 1], jnp.int32),
          "inputs_position": jnp.asarray(p_arr, jnp.int32),
          "inputs_segmentation": jnp.asarray(s_arr, jnp.int32),
          "targets_segmentation": jnp.asarray(t_mask, jnp.int32),
      }

    def run_ref(batch):
      router_logs.clear()
      logits = pt_model(
          torch.tensor(np.asarray(batch["inputs"]), dtype=torch.long),
          position_ids=torch.tensor(np.asarray(batch["inputs_position"]), dtype=torch.long),
          segment_ids=torch.tensor(np.asarray(batch["inputs_segmentation"])),
      )
      targets = torch.tensor(np.asarray(batch["targets"]), dtype=torch.long)
      mask = torch.tensor(np.asarray(batch["targets_segmentation"]) != 0)
      hf_labels = torch.where(mask, targets, torch.full_like(targets, -100))
      hf_loss = F.cross_entropy(logits.reshape(-1, VOCAB), hf_labels.reshape(-1), ignore_index=-100)
      return float(hf_loss), float(mask.sum()), list(router_logs)

    def make_mt_runner(lb, exclude_pad):
      cfg = make_config(
          **_compact_overrides(scan_layers=True, per_device_batch_size=bsz),
          load_balance_loss_weight=lb,
          moe_exclude_padding_from_routing=exclude_pad,
      )
      mod = build_mt_from_pt(pt_model, cfg, self.mesh)
      gd, params, rest = nnx.split(mod, nnx.Param, ...)

      @jax.jit
      def _run(p, r, data):
        loss, aux = train_lib.loss_fn(nnx.merge(gd, p, r, copy=True), cfg, data, None, None, is_train=True)
        return loss, aux["xent_sum"], aux["total_weights"], aux["moe_lb_loss"]

      def run(batch):
        with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
          return tuple(float(v) for v in _run(params, rest, dict(batch)))

      return run

    batch = make_batch(seg, pos, comp_mask)
    hf_loss, weights_ref, r_logs = run_ref(batch)
    loss, xent, weights, lb = make_mt_runner(0.0, False)(batch)
    self.assertEqual(weights, weights_ref)
    np.testing.assert_allclose(loss, hf_loss, rtol=1e-5)
    np.testing.assert_allclose(xent / weights, hf_loss, rtol=1e-5)
    self.assertEqual(lb, 0.0)

    loss_m, _, _, lb_m = make_mt_runner(lb_weight, True)(batch)
    lb_ref = _maxtext_switch_lb_loss_reference(r_logs, seg != 0, EXPERTS, TOPK, lb_weight)
    np.testing.assert_allclose(lb_m, lb_ref, rtol=1e-5)
    np.testing.assert_allclose(loss_m, hf_loss + lb_ref, rtol=1e-5)

    seg_full = np.ones_like(seg)
    batch_full = make_batch(seg_full, np.tile(np.arange(seq, dtype=np.int32), (bsz, 1)), seg_full)
    _, _, r_logs_full = run_ref(batch_full)
    _, _, _, lb_full = make_mt_runner(lb_weight, False)(batch_full)
    np.testing.assert_allclose(
        lb_full, _maxtext_switch_lb_loss_reference(r_logs_full, seg_full, EXPERTS, TOPK, lb_weight), rtol=1e-5
    )

  def test_decoder_block_vjp_with_random_cotangent(self):
    """Block-level JIT VJP (input `dx` and every param grad) matches PyTorch autograd (dense & sparse)."""
    # Dense layer 0 ignores `sparse_matmul`; layer 1 is MoE SWA (> COMPACT_SWA_WINDOW=3), layer 2 is starved MoE Full.
    cfgs = {sm: make_config(**_compact_overrides(sparse_matmul=sm)) for sm in (False, True)}
    for sparse_matmul, layer_idx, seq in ((False, 0, 4), (False, 1, 6), (False, 2, 2), (True, 1, 6), (True, 2, 2)):
      cfg = cfgs[sparse_matmul]
      pt_layer = FlintDecoderLayerPT(self.pt_cfg, layer_idx=layer_idx).train()  # pylint: disable=possibly-used-before-assignment
      randomize_pt_(pt_layer, seed=500 + layer_idx)
      mt_layer = flint.FlintDecoderLayer(cfg, mesh=self.mesh, layer_idx=layer_idx, rngs=nnx.Rngs(0))
      _load_pt_layer_into_mt(pt_layer, mt_layer)

      rng = np.random.RandomState(600 + layer_idx)
      x_np = rng.randn(1, seq, EMB).astype(np.float32)
      dy_np = rng.randn(1, seq, EMB).astype(np.float32)
      pos_np = np.arange(seq, dtype=np.int32)[None]
      seg_j = jnp.ones((1, seq), dtype=jnp.int32)
      pos_j = jnp.asarray(pos_np)

      x_pt = torch.tensor(x_np, requires_grad=True)
      out_pt = pt_layer(
          x_pt,
          compute_rope_pt(torch.tensor(pos_np), HEAD_DIM, self.pt_cfg.rope_theta, torch.float32),
          build_attention_mask_pt(seq, None if flint.is_full_attention_layer(layer_idx, cfg) else COMPACT_SWA_WINDOW),
      )
      out_pt.backward(torch.tensor(dy_np))

      view = nnx.merge(*nnx.split(mt_layer), copy=True)
      nnx.pop(view, nnx.RngState, nnx.RngCount)
      gd, params, rest = nnx.split(view, nnx.Param, ...)

      @jax.jit
      def _vjp_step(p, r, x, dy, graphdef=gd, seg=seg_j, pos=pos_j):
        def apply_fn(pi, xi):
          out, _ = nnx.merge(graphdef, pi, r, copy=True)(
              xi, decoder_segment_ids=seg, decoder_positions=pos, deterministic=True, model_mode=MODEL_MODE_TRAIN
          )
          return out

        out, vjp_fn = jax.vjp(apply_fn, p, x)
        return out, vjp_fn(dy)

      with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        out_mt, (d_params, d_x) = _vjp_step(params, rest, jnp.asarray(x_np), jnp.asarray(dy_np))

      tag = f"layer {layer_idx} sparse_matmul={sparse_matmul}"
      assert_close(out_mt, out_pt, msg=f"Forward {tag}")
      assert_close(d_x, x_pt.grad, msg=f"Input dx {tag}")
      pt_grads = {
          n: (t2np(p.grad, np.float32) if p.grad is not None else np.zeros(p.shape, dtype=np.float32))
          for n, p in pt_layer.named_parameters()
      }
      ref_grads = pt_layer_tensors_to_mt_map(pt_layer, (), pt_grads)
      for key, grad in _flat_values(d_params).items():
        assert_close(grad, ref_grads[key], msg=f"Param grad {key} {tag}")


@unittest.skipUnless(HAS_TORCH, "PyTorch not available")
@pytest.mark.scheduled_only
class FlintFp64NoiseFloorReferenceTest(unittest.TestCase):
  """Verifies MaxText fp32 error sits within 10x of PyTorch's fp32-vs-fp64 noise floor in true float64."""

  def test_fp64_noise_floor_forward_and_all_param_grads(self):
    num_layers, bsz, seq = COMPACT_LAYERS, 2, 6
    mesh = make_single_mesh(make_config())
    pt32, mu, _, cfg_u, _ = build_matched_models(
        mesh, seed=80, num_layers=num_layers, compact=True, build_scanned=False, train=True, per_device_batch_size=bsz
    )
    pt64 = copy.deepcopy(pt32).double()

    rng = np.random.RandomState(81)
    ids = rng.randint(0, VOCAB, (bsz, seq)).astype(np.int32)
    targets = rng.randint(0, VOCAB, (bsz, seq)).astype(np.int32)
    pos_j = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None], (bsz, seq))
    seg_j = jnp.ones((bsz, seq), dtype=jnp.int32)

    def ref_loss_and_grads(model, grad_dtype):
      model.zero_grad()
      logits = model(torch.tensor(ids, dtype=torch.long))
      loss = F.cross_entropy(logits.reshape(-1, VOCAB), torch.tensor(targets, dtype=torch.long).reshape(-1))
      loss.backward()
      grads = {
          n: (t2np(p.grad, grad_dtype) if p.grad is not None else np.zeros(p.shape, dtype=grad_dtype))
          for n, p in model.named_parameters()
      }
      return t2np(logits, np.float64), float(loss.item()), pt_model_tensors_to_mt_map(model, grads)

    logits32, _, grads32_mt = ref_loss_and_grads(pt32, np.float32)
    logits64, loss64, grads64_mt = ref_loss_and_grads(pt64, np.float64)

    view = nnx.merge(*nnx.split(mu), copy=True)
    nnx.pop(view, nnx.RngState, nnx.RngCount)
    gd, params, rest = nnx.split(view, nnx.Param, ...)

    @jax.jit
    def _mt_step(p, r):
      def loss_fn(q):
        logits = nnx.merge(gd, q, r, copy=True)(
            decoder_input_tokens=jnp.asarray(ids),
            decoder_positions=pos_j,
            decoder_segment_ids=seg_j,
            enable_dropout=False,
        )
        return optax.softmax_cross_entropy_with_integer_labels(logits, jnp.asarray(targets)).mean(), logits

      return jax.value_and_grad(loss_fn, has_aux=True)(p)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_u.logical_axis_rules):
      (loss_mt, logits_mt), grads_mt_state = _mt_step(params, rest)

    noise_floor = float(np.max(np.abs(logits32 - logits64)))
    err_mt = float(np.max(np.abs(np.asarray(logits_mt, np.float64) - logits64)))
    self.assertLess(noise_floor, 1e-4)
    self.assertLessEqual(err_mt, max(10 * noise_floor, 1e-6), f"MaxText err {err_mt:.2e} vs floor {noise_floor:.2e}")
    self.assertLess(err_mt, ATOL / 10)
    self.assertLess(abs(float(loss_mt) - loss64), 1e-5)

    grads_mt = _flat_values(grads_mt_state)
    self.assertEqual(set(grads_mt), set(grads64_mt))
    for key, grad in grads_mt.items():
      self.assertEqual(grads64_mt[key].dtype, np.float64, f"grads64_mt downcast at {key}")
      self.assertGreater(float(np.linalg.norm(grads64_mt[key])), 0.0, f"Zero reference grad at {key}")
      self.assertGreater(float(np.linalg.norm(grad)), 0.0, f"Zero MaxText grad at {key}")
      leaf_floor = _rel_fro(grads32_mt[key], grads64_mt[key])
      self.assertLess(leaf_floor, 1e-3, f"Unexpectedly large fp32 noise floor {leaf_floor:.2e} at {key}")
      self.assertLessEqual(_rel_fro(grad, grads64_mt[key]), max(10 * leaf_floor, 1e-5), f"Grad error at {key}")

    # Negative control: perturbing the router gate must trigger a large gradient discrepancy.
    perturbed = nnx.merge(*nnx.split(mu), copy=True)
    nnx.pop(perturbed, nnx.RngState, nnx.RngCount)
    _, p_pert, r_pert = nnx.split(perturbed, nnx.Param, ...)
    router = p_pert["decoder"]["layers_1"]["moe_block"]["MoeBlock_0"]["gate"]["kernel"]
    router.set_value(router.get_value() + 0.5)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_u.logical_axis_rules):
      _, grads_pert_state = _mt_step(p_pert, r_pert)
    grads_pert = _flat_values(grads_pert_state)
    self.assertGreater(max(_rel_fro(grads_pert[k], grads64_mt[k]) for k in grads_pert), 1e-3)


@unittest.skipUnless(
    bool(os.environ.get("FLINT_TRANSFORMERS_SRC_DIR")),
    "Set FLINT_TRANSFORMERS_SRC_DIR to verify upstream `transformers/models/flint` SHA-256 provenance.",
)
@pytest.mark.scheduled_only
class FlintReferenceProvenanceTest(unittest.TestCase):
  """Pins the upstream source that the in-test PyTorch reference was transcribed from."""

  def test_reference_source_sha256(self):
    src_dir = os.environ["FLINT_TRANSFORMERS_SRC_DIR"]
    for filename in ("modeling_flint.py", "configuration_flint.py"):
      with open(os.path.join(src_dir, filename), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
      self.assertEqual(
          digest,
          REFERENCE_PROVENANCE[filename],
          f"{filename} changed upstream; re-audit the in-test reference.",
      )


if __name__ == "__main__":
  unittest.main()
