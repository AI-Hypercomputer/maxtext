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

"""Tests the MaxText DeepSeek-V4.1 modules against minimal plain-PyTorch reference components.

The PyTorch reference components below are cherry-picked and adapted for CPU/fp32 from the upstream
DeepSeek-V4.1-Flash inference code:
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/engram.py

The engram tests need the DeepSeek-V4.1 tokenizer: set DEEPSEEK_V41_TOKENIZER to a local directory holding
tokenizer.json / tokenizer_config.json (defaults to the HuggingFace repo id).

Needs PyTorch; skipped in regular CI (ignored in pytest.ini, marked scheduled_only). Tests that need neither
PyTorch nor a tokenizer are in deepseek_v41_test.py.

  python -m pytest tests/unit/deepseek_v41_vs_reference_test.py
"""

from dataclasses import dataclass
import math
import os
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from maxtext.configs import pyconfig
from maxtext.layers import attention_deepseek41
from maxtext.layers import engram_deepseek41
from maxtext.models import deepseek41

torch = pytest.importorskip("torch")
# pylint: disable=wrong-import-position
from torch import nn
import torch.nn.functional as F

# pylint: enable=wrong-import-position

pytestmark = [pytest.mark.cpu_only, pytest.mark.scheduled_only]

TOKENIZER = os.environ.get("DEEPSEEK_V41_TOKENIZER", "deepseek-ai/DeepSeek-V4.1-Flash")

# -----------------------------------------------------------------------------
# Minimal plain-PyTorch reference components (cherry-picked from upstream
# DeepSeek-V4.1-Flash inference/{model,engram}.py, adapted to CPU / fp32).
# -----------------------------------------------------------------------------
# pylint: disable=missing-class-docstring,missing-function-docstring


@dataclass
class _RefArgs:
  """Minimal configuration for the inline PyTorch reference components."""

  max_seq_len: int = 64
  vocab_size: int = 129280
  dim: int = 64
  moe_inter_dim: int = 32
  n_layers: int = 8
  n_heads: int = 4
  n_routed_experts: int = 4
  n_shared_experts: int = 1
  n_activated_experts: int = 2
  score_func: str = "sqrtsoftplus"
  route_scale: float = 1.5
  swiglu_limit: float = 10.0
  q_lora_rank: int = 16
  head_dim: int = 32
  rope_head_dim: int = 8
  norm_eps: float = 1e-20
  o_groups: int = 2
  o_lora_rank: int = 8
  window_size: int = 8
  compress_ratios: tuple[int, ...] = ()
  kv_source_layers: tuple[int, ...] = ()
  index_source_layers: tuple[int, ...] = ()
  compress_rope_theta: float = 160000.0
  original_seq_len: int = 65536
  rope_theta: float = 10000.0
  rope_factor: float = 16.0
  beta_fast: int = 32
  beta_slow: int = 1
  index_n_heads: int = 16
  index_head_dim: int = 16
  index_topk: int = 3
  candidate_source_layer: int = -1
  candidate_topk_blocks: int = 2
  candidate_block_size: int = 4
  hc_mult: int = 4
  hc_sinkhorn_iters: int = 20
  hc_eps: float = 1e-6
  engram_layer_ids: tuple[int, ...] = ()
  engram_num_embeddings: tuple[int, ...] = ()
  engram_max_ngram_size: int = 3
  engram_vocab_size: int = 50
  engram_n_heads: int = 2
  engram_head_dim: int = 8
  engram_pad_id: int = 2
  engram_compressed_vocab_size: int = 99092


def _ref_precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
  """Upstream YaRN / plain RoPE complex exponentials."""
  freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
  if original_seq_len > 0:

    def corrected_dim(rotations):
      return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(corrected_dim(beta_fast)), 0)
    high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
    smooth = 1 - ramp
    freqs = freqs / factor * (1 - smooth) + freqs * smooth
  angles = torch.outer(torch.arange(seqlen), freqs)
  return torch.polar(torch.ones_like(angles), angles)


def _ref_apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
  """In-place interleaved RoPE rotation (or inverse conjugate rotation)."""
  c = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
  fc = freqs_cis.conj() if inverse else freqs_cis
  fc = fc.view(1, c.size(1), c.size(-1)) if c.ndim == 3 else fc.view(1, c.size(1), 1, c.size(-1))
  x.copy_(torch.view_as_real(c * fc).flatten(-2))
  return x


def _ref_select_candidate_blocks(logits: torch.Tensor, compress_lens: torch.Tensor, topk_blocks: int, block_size: int):
  """Level-1 candidate block selection mask [B, S, C]."""
  width = logits.size(-1)
  scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
  scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
  num_blocks = scores.size(-1)
  last = (compress_lens - 1) // block_size
  scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
  top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
  keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
  return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def _ref_sinkhorn(t: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
  """Row softmax followed by alternating column/row normalization."""
  t = t.softmax(dim=-1) + eps
  t = t / (t.sum(dim=-2, keepdim=True) + eps)
  for _ in range(iters - 1):
    t = t / (t.sum(dim=-1, keepdim=True) + eps)
    t = t / (t.sum(dim=-2, keepdim=True) + eps)
  return t


class _RefRMSNorm(nn.Module):

  def __init__(self, dim: int, eps: float = 1e-20):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class _RefNgramHasher:
  """Minimal int64 n-gram hasher mirroring upstream `NgramHashState`."""

  def __init__(self, args: _RefArgs, tokenizer):
    token_map, vocab_size = engram_deepseek41.build_compressed_token_map(tokenizer)
    self.token_map = torch.tensor(token_map, dtype=torch.long)
    self.pad_id = int(token_map[args.engram_pad_id])
    self.max_ngram_size = args.engram_max_ngram_size
    self.n_heads = args.engram_n_heads
    primes = engram_deepseek41.engram_primes(
        args.engram_layer_ids, args.engram_max_ngram_size, args.engram_n_heads, args.engram_vocab_size
    )
    self.primes = torch.tensor([[p for g in layer for p in g] for layer in primes], dtype=torch.long)
    offsets = []
    for layer in primes:
      flat = [p for g in layer for p in g]
      offsets.append([0] + list(np.cumsum(flat)[:-1]))
    self.offsets = torch.tensor(offsets, dtype=torch.long)
    self.multipliers = torch.tensor(
        engram_deepseek41.compute_hash_multipliers(args.engram_layer_ids, args.engram_max_ngram_size, vocab_size),
        dtype=torch.long,
    )

  def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
    """[B, S] -> [B, S, num_engram_layers, (max_ngram_size - 1) * n_heads] int64."""
    comp = self.token_map[input_ids]  # [B, S]
    b, s = comp.shape
    num_layers = self.multipliers.size(0)
    out = []
    for li in range(num_layers):
      rolling = comp * self.multipliers[li, 0]
      cols = []
      for shift in range(1, self.max_ngram_size):
        pad = torch.full((b, min(shift, s)), self.pad_id, dtype=torch.long)
        shifted = torch.cat([pad, comp[:, : max(0, s - shift)]], dim=1)[:, :s]
        rolling = rolling ^ (shifted * self.multipliers[li, shift])
        p = self.primes[li, (shift - 1) * self.n_heads : shift * self.n_heads]
        cols.append(rolling.unsqueeze(-1) % p)
      out.append(torch.cat(cols, dim=-1) + self.offsets[li])
    return torch.stack(out, dim=2)


class _RefEngram(nn.Module):
  """Minimal plain-PyTorch Engram layer."""

  def __init__(self, layer_hash_index: int, num_embeddings: int, args: _RefArgs):
    super().__init__()
    self.layer_hash_index = layer_hash_index
    self.dim = args.dim
    self.hc_mult = args.hc_mult
    self.eps = args.norm_eps
    n_cols = (args.engram_max_ngram_size - 1) * args.engram_n_heads
    self.embed = nn.Embedding(num_embeddings, args.engram_head_dim)
    self.wkv = nn.Linear(n_cols * args.engram_head_dim, args.dim * (args.hc_mult + 1), bias=False)
    self.q_weight = nn.Parameter(torch.ones(args.hc_mult, args.dim))
    self.k_weight = nn.Parameter(torch.ones(args.hc_mult, args.dim))

  def forward(self, x: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
    b, s = hash_ids.shape[:2]
    kv = self.wkv(self.embed(hash_ids).reshape(b, s, -1))
    key = kv[..., : self.hc_mult * self.dim].float().reshape(b, s, self.hc_mult, self.dim)
    value = kv[..., self.hc_mult * self.dim :].float()
    weight = self.q_weight.float() * self.k_weight.float()
    h = x.float()
    rstd = torch.rsqrt(h.pow(2).mean(-1) + self.eps) * torch.rsqrt(key.pow(2).mean(-1) + self.eps)
    dot = (h * weight * key).sum(-1) * rstd * (self.dim**-0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(x.dtype)


class _RefCompressor(nn.Module):
  """Minimal plain-PyTorch KV compressor (ratio 1 or >1)."""

  def __init__(self, compress_ratio: int, args: _RefArgs):
    super().__init__()
    self.compress_ratio = compress_ratio
    self.head_dim = args.head_dim
    self.wkv = nn.Linear(args.dim, args.head_dim, bias=False)
    if compress_ratio > 1:
      self.wgate = nn.Linear(args.dim, args.head_dim, bias=False)
    self.norm = _RefRMSNorm(args.head_dim, args.norm_eps)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r = self.compress_ratio
    if r == 1:
      return self.norm(self.wkv(x))
    b, s, _ = x.shape
    usable = (s // r) * r
    xf = x[:, :usable].float()
    kv = F.linear(xf, self.wkv.weight.float()).reshape(b, usable // r, r, self.head_dim)
    score = F.linear(xf, self.wgate.weight.float()).reshape(b, usable // r, r, self.head_dim)
    pooled = (kv * score.softmax(dim=2)).sum(dim=2)
    return self.norm(pooled.to(x.dtype))


class _RefIndexer(nn.Module):
  """Minimal plain-PyTorch two-level sparse attention indexer."""

  def __init__(self, layer_id: int, compress_ratio: int, owns_k: bool, args: _RefArgs):
    super().__init__()
    self.compress_ratio = compress_ratio
    self.owns_k = owns_k
    self.n_heads = args.index_n_heads
    self.index_head_dim = args.index_head_dim
    self.rope_head_dim = args.rope_head_dim
    self.index_topk = args.index_topk
    self.is_candidate_source = layer_id == args.candidate_source_layer
    self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
    self.candidate_topk_blocks = args.candidate_topk_blocks
    self.candidate_block_size = args.candidate_block_size
    self.wq_b = nn.Linear(args.q_lora_rank, self.n_heads * self.index_head_dim, bias=False)
    self.weights_proj = nn.Linear(args.dim, self.n_heads, bias=False)
    if owns_k:
      self.wk = nn.Linear(args.head_dim, self.index_head_dim, bias=False)
      self.k_norm = _RefRMSNorm(self.index_head_dim, args.norm_eps)

  def index_keys(self, latent: torch.Tensor, block_freqs: torch.Tensor) -> torch.Tensor:
    k = self.k_norm(self.wk(latent))
    _ref_apply_rotary_emb(k[..., -self.rope_head_dim :], block_freqs)
    return k

  def forward(self, x: torch.Tensor, qr: torch.Tensor, freqs: torch.Tensor, shared: dict) -> torch.Tensor:
    b, s, _ = x.shape
    index_k = shared["index_k"]
    c = index_k.size(1)
    q = self.wq_b(qr).reshape(b, s, self.n_heads, self.index_head_dim)
    _ref_apply_rotary_emb(q[..., -self.rope_head_dim :], freqs)
    w = self.weights_proj(x).float() * (self.index_head_dim**-0.5 * self.n_heads**-0.5)
    scores = torch.einsum("bshd,btd->bsht", q.float(), index_k.float())
    scores = (F.relu(scores) * w.unsqueeze(-1)).sum(dim=2)
    lens = ((torch.arange(s, device=x.device) + 1) // self.compress_ratio).view(1, s, 1)
    scores = scores.masked_fill(torch.arange(c, device=x.device) >= lens, -torch.inf)
    if self.is_candidate_source:
      shared["candidates"] = _ref_select_candidate_blocks(
          scores, lens, self.candidate_topk_blocks, self.candidate_block_size
      )
    elif self.uses_candidates:
      scores = scores.masked_fill(~shared["candidates"], -torch.inf)
    top_idx = scores.topk(min(self.index_topk, c), dim=-1).indices
    mask = torch.zeros((b, s, c), dtype=torch.bool, device=x.device)
    return mask.scatter_(-1, top_idx, top_idx < lens)


class _RefAttention(nn.Module):
  """Minimal plain-PyTorch DeepSeek-V4.1 attention (sliding window + shared compressed KV + sinks)."""

  def __init__(self, layer_id: int, args: _RefArgs):
    super().__init__()
    self.compress_ratio = args.compress_ratios[layer_id]
    self.is_kv_source = self.compress_ratio > 0 and layer_id in args.kv_source_layers
    self.is_index_source = self.compress_ratio > 0 and layer_id in args.index_source_layers
    self.n_heads = args.n_heads
    self.head_dim = args.head_dim
    self.rope_head_dim = args.rope_head_dim
    self.window_size = args.window_size
    self.n_groups = args.o_groups
    self.o_lora_rank = args.o_lora_rank
    self.softmax_scale = args.head_dim**-0.5
    self.wq_a = nn.Linear(args.dim, args.q_lora_rank, bias=False)
    self.q_norm = _RefRMSNorm(args.q_lora_rank, args.norm_eps)
    self.wq_b = nn.Linear(args.q_lora_rank, args.n_heads * args.head_dim, bias=False)
    self.wkv = nn.Linear(args.dim, args.head_dim, bias=False)
    self.kv_norm = _RefRMSNorm(args.head_dim, args.norm_eps)
    self.wo_a = nn.Linear((args.n_heads * args.head_dim) // args.o_groups, args.o_groups * args.o_lora_rank, bias=False)
    self.wo_b = nn.Linear(args.o_groups * args.o_lora_rank, args.dim, bias=False)
    self.attn_sink = nn.Parameter(torch.zeros(args.n_heads))
    self.compressor = _RefCompressor(self.compress_ratio, args) if self.is_kv_source else None
    self.indexer = _RefIndexer(layer_id, self.compress_ratio, self.is_kv_source, args) if self.is_index_source else None

  def forward(self, x: torch.Tensor, freqs: torch.Tensor, shared: dict) -> torch.Tensor:
    b, s, _ = x.shape
    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).reshape(b, s, self.n_heads, self.head_dim)
    _ref_apply_rotary_emb(q[..., -self.rope_head_dim :], freqs)
    kv = self.kv_norm(self.wkv(x))
    _ref_apply_rotary_emb(kv[..., -self.rope_head_dim :], freqs)

    pos = torch.arange(s, device=x.device)
    delta = pos[:, None] - pos[None, :]
    mask = ((delta >= 0) & (delta < self.window_size)).unsqueeze(0).expand(b, -1, -1)
    keys = kv
    if self.compress_ratio > 0:
      if self.compressor is not None:
        latent = self.compressor(x)
        c = latent.size(1)
        block_freqs = freqs[: c * self.compress_ratio : self.compress_ratio]
        if self.indexer is not None:
          shared["index_k"] = self.indexer.index_keys(latent, block_freqs)
        rot_latent = latent.clone()
        _ref_apply_rotary_emb(rot_latent[..., -self.rope_head_dim :], block_freqs)
        shared["compress_kv"] = rot_latent
      if self.indexer is not None:
        shared["topk_mask"] = self.indexer(x, qr, freqs, shared)
      keys = torch.cat([kv, shared["compress_kv"].to(kv.dtype)], dim=1)
      mask = torch.cat([mask, shared["topk_mask"]], dim=-1)

    logits = torch.einsum("bshd,btd->bhst", q.float(), keys.float()) * self.softmax_scale
    logits = logits.masked_fill(~mask.unsqueeze(1), -torch.inf)
    sink = self.attn_sink.float().view(1, self.n_heads, 1, 1).expand(b, -1, s, 1)
    probs = torch.cat([logits, sink], dim=-1).softmax(dim=-1)[..., :-1]
    out = torch.einsum("bhst,btd->bshd", probs, keys.float()).to(x.dtype)
    _ref_apply_rotary_emb(out[..., -self.rope_head_dim :], freqs, inverse=True)
    grouped = out.reshape(b, s, self.n_groups, -1)
    wo_a = self.wo_a.weight.reshape(self.n_groups, self.o_lora_rank, -1)
    return self.wo_b(torch.einsum("bsgd,grd->bsgr", grouped, wo_a.to(out.dtype)).flatten(2))


class _RefExpert(nn.Module):

  def __init__(self, dim: int, inter_dim: int, swiglu_limit: float):
    super().__init__()
    self.w1 = nn.Linear(dim, inter_dim, bias=False)
    self.w2 = nn.Linear(inter_dim, dim, bias=False)
    self.w3 = nn.Linear(dim, inter_dim, bias=False)
    self.swiglu_limit = swiglu_limit

  def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    gate, up = self.w1(x).float(), self.w3(x).float()
    if self.swiglu_limit > 0:
      up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
      gate = gate.clamp(max=self.swiglu_limit)
    h = F.silu(gate) * up
    if weights is not None:
      h = weights * h
    return self.w2(h.to(x.dtype))


class _RefGate(nn.Module):

  def __init__(self, args: _RefArgs):
    super().__init__()
    self.topk = args.n_activated_experts
    self.route_scale = args.route_scale
    self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
    self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))

  def forward(self, x: torch.Tensor):
    scores = F.softplus(F.linear(x.float(), self.weight.float())).sqrt()
    indices = (scores + self.bias).topk(self.topk, dim=-1).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * self.route_scale
    return weights, indices


class _RefMoE(nn.Module):

  def __init__(self, args: _RefArgs):
    super().__init__()
    self.dim = args.dim
    self.gate = _RefGate(args)
    self.experts = nn.ModuleList(
        [_RefExpert(args.dim, args.moe_inter_dim, args.swiglu_limit) for _ in range(args.n_routed_experts)]
    )
    self.shared_experts = _RefExpert(args.dim, args.moe_inter_dim, args.swiglu_limit)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    shape = x.size()
    xf = x.view(-1, self.dim)
    weights, indices = self.gate(xf)
    y = torch.zeros_like(xf, dtype=torch.float32)
    for i, expert in enumerate(self.experts):
      idx, top = torch.where(indices == i)
      if idx.numel():
        y[idx] += expert(xf[idx], weights[idx, top, None])
    y += self.shared_experts(xf)
    return y.to(x.dtype).view(shape)


class _RefBlock(nn.Module):
  """Minimal plain-PyTorch DeepSeek-V4.1 decoder block (hyper-connections + attention + MoE + optional Engram)."""

  def __init__(self, layer_id: int, args: _RefArgs):
    super().__init__()
    self.hc_mult = args.hc_mult
    self.hc_iters = args.hc_sinkhorn_iters
    self.hc_eps = args.hc_eps
    self.norm_eps = args.norm_eps
    self.attn_norm = _RefRMSNorm(args.dim, args.norm_eps)
    self.ffn_norm = _RefRMSNorm(args.dim, args.norm_eps)
    self.attn = _RefAttention(layer_id, args)
    self.ffn = _RefMoE(args)
    mix_hc = (2 + args.hc_mult) * args.hc_mult
    for name in ("hc_attn", "hc_ffn"):
      setattr(self, f"{name}_fn", nn.Parameter(torch.empty(mix_hc, args.hc_mult * args.dim)))
      setattr(self, f"{name}_base", nn.Parameter(torch.zeros(mix_hc)))
      setattr(self, f"{name}_scale", nn.Parameter(torch.ones(3)))
    if layer_id in args.engram_layer_ids:
      idx = args.engram_layer_ids.index(layer_id)
      self.engram = _RefEngram(idx, args.engram_num_embeddings[idx], args)
    else:
      self.engram = None

  def _hc_mixes(self, h: torch.Tensor, prefix: str):
    hc = self.hc_mult
    fn, base, scale = (getattr(self, f"{prefix}_{p}").float() for p in ("fn", "base", "scale"))
    xf = h.flatten(2).float()
    mixes = F.linear(xf, fn) * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.norm_eps)
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + self.hc_eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    return pre, post, _ref_sinkhorn(comb, self.hc_iters, self.hc_eps)

  def forward(self, h: torch.Tensor, pre_mix: torch.Tensor, freqs: torch.Tensor, shared: dict):
    attn_pre, attn_post, attn_comb = self._hc_mixes(h, "hc_attn")
    x = self.attn(self.attn_norm((pre_mix.unsqueeze(-1) * h.float()).sum(2).to(h.dtype)), freqs, shared)
    h = (attn_post.unsqueeze(-1) * x.float().unsqueeze(2) + torch.einsum("bsjk,bsjd->bskd", attn_comb, h.float())).to(
        h.dtype
    )
    ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h, "hc_ffn")
    x = self.ffn(self.ffn_norm((attn_pre.unsqueeze(-1) * h.float()).sum(2).to(h.dtype)))
    h = (ffn_post.unsqueeze(-1) * x.float().unsqueeze(2) + torch.einsum("bsjk,bsjd->bskd", ffn_comb, h.float())).to(
        h.dtype
    )
    return h, ffn_pre


class _RefTransformer(nn.Module):
  """Minimal plain-PyTorch wrapper over `_RefBlock` for checkpoint parity tests."""

  def __init__(self, args: _RefArgs, tokenizer):
    super().__init__()
    self.args = args
    self.embed = nn.Embedding(args.vocab_size, args.dim)
    self.layers = nn.ModuleList([_RefBlock(i, args) for i in range(args.n_layers)])
    self.norm = _RefRMSNorm(args.dim, args.norm_eps)
    self.head = nn.Linear(args.dim, args.vocab_size, bias=False)
    self.engram_hash = _RefNgramHasher(args, tokenizer)
    self.base_freqs = _ref_precompute_freqs_cis(args.rope_head_dim, args.max_seq_len, 0, args.rope_theta, 1.0, 32, 1)
    self.comp_freqs = _ref_precompute_freqs_cis(
        args.rope_head_dim,
        args.max_seq_len,
        args.original_seq_len,
        args.compress_rope_theta,
        args.rope_factor,
        args.beta_fast,
        args.beta_slow,
    )

  def freqs_for(self, layer_id: int, seqlen: int) -> torch.Tensor:
    return (self.comp_freqs if self.args.compress_ratios[layer_id] > 0 else self.base_freqs)[:seqlen]

  def forward(self, tokens: torch.Tensor) -> torch.Tensor:
    b, s = tokens.shape
    hashes = self.engram_hash(tokens)
    h = self.embed(tokens).unsqueeze(2).repeat(1, 1, self.args.hc_mult, 1)
    pre_mix = torch.zeros((b, s, self.args.hc_mult), dtype=torch.float32)
    pre_mix[..., 0] = 1.0
    shared: dict = {}
    for i, layer in enumerate(self.layers):
      if layer.engram is not None:
        h = layer.engram(h, hashes[:, :, layer.engram.layer_hash_index, :])
      h, pre_mix = layer(h, pre_mix, self.freqs_for(i, s), shared)
    y = (pre_mix.unsqueeze(-1) * h.float()).sum(2).to(h.dtype)
    return self.head(self.norm(y))


# pylint: enable=missing-class-docstring,missing-function-docstring

# -----------------------------------------------------------------------------
# Test fixtures and MaxText vs reference parity tests.
# -----------------------------------------------------------------------------

# A tiny model with every DeepSeek-V4.1 layer type:
#   0: sliding window      1: sliding window + engram
#   2: r2 KV/index source + engram   3: r2 consumer
#   4: r1 KV/index/candidate source  5: r1 consumer
#   6: r1 index source (uses candidates)   7: r1 consumer
SEQ = 40
COMPRESS_RATIOS = [0, 0, 2, 2, 1, 1, 1, 1]
KV_SOURCES = [2, 4]
INDEX_SOURCES = [2, 4, 6]
CANDIDATE_SOURCE = 4
ENGRAM_LAYERS = [1, 2]

REF_ARGS = {
    "max_seq_len": 64,
    "vocab_size": 129280,
    "dim": 64,
    "moe_inter_dim": 32,
    "n_layers": len(COMPRESS_RATIOS),
    "n_heads": 4,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "n_activated_experts": 2,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 16,
    "head_dim": 32,
    "rope_head_dim": 8,
    "norm_eps": 1e-20,
    "o_groups": 2,
    "o_lora_rank": 8,
    "window_size": 8,
    "compress_ratios": tuple(COMPRESS_RATIOS),
    "kv_source_layers": tuple(KV_SOURCES),
    "index_source_layers": tuple(INDEX_SOURCES),
    "compress_rope_theta": 160000.0,
    "original_seq_len": 65536,
    "rope_theta": 10000.0,
    "rope_factor": 16.0,
    "beta_fast": 32,
    "beta_slow": 1,
    "index_n_heads": 16,
    "index_head_dim": 16,
    "index_topk": 3,
    "candidate_source_layer": CANDIDATE_SOURCE,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 4,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "engram_layer_ids": tuple(ENGRAM_LAYERS),
    "engram_max_ngram_size": 3,
    "engram_vocab_size": 50,
    "engram_n_heads": 2,
    "engram_head_dim": 8,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 99092,
}
REF_ARGS["engram_num_embeddings"] = tuple(
    sum(sum(per_ngram) for per_ngram in layer)
    for layer in engram_deepseek41.engram_primes(
        ENGRAM_LAYERS, REF_ARGS["engram_max_ngram_size"], REF_ARGS["engram_n_heads"], REF_ARGS["engram_vocab_size"]
    )
)


_SAVED_MATMUL_PRECISION = None


def setUpModule():
  global _SAVED_MATMUL_PRECISION  # pylint: disable=global-statement
  _SAVED_MATMUL_PRECISION = jax.config.jax_default_matmul_precision
  jax.config.update("jax_default_matmul_precision", "highest")


def tearDownModule():
  jax.config.update("jax_default_matmul_precision", _SAVED_MATMUL_PRECISION)


def _maxtext_config(**overrides):
  """A MaxText config matching REF_ARGS (the tiny reference model), with `overrides`."""
  args = {
      "run_name": "deepseek41_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "model_name": "deepseek4.1-flash-mini",
      "override_model_config": True,
      "per_device_batch_size": 1.0,
      "max_target_length": SEQ,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "base_emb_dim": REF_ARGS["dim"],
      "base_num_query_heads": REF_ARGS["n_heads"],
      "head_dim": REF_ARGS["head_dim"],
      "qk_rope_head_dim": REF_ARGS["rope_head_dim"],
      "q_lora_rank": REF_ARGS["q_lora_rank"],
      "o_groups": REF_ARGS["o_groups"],
      "o_lora_rank": REF_ARGS["o_lora_rank"],
      "base_mlp_dim": REF_ARGS["moe_inter_dim"],
      "base_moe_mlp_dim": REF_ARGS["moe_inter_dim"],
      "num_experts": REF_ARGS["n_routed_experts"],
      "num_experts_per_tok": REF_ARGS["n_activated_experts"],
      "sparse_matmul": False,
      "capacity_factor": -1,
      "sliding_window_size": REF_ARGS["window_size"],
      "base_num_decoder_layers": len(COMPRESS_RATIOS),
      "compress_ratios": COMPRESS_RATIOS,
      "ds41_kv_source_layers": KV_SOURCES,
      "ds41_index_source_layers": INDEX_SOURCES,
      "indexer_n_heads": REF_ARGS["index_n_heads"],
      "indexer_head_dim": REF_ARGS["index_head_dim"],
      "indexer_topk": REF_ARGS["index_topk"],
      "ds41_candidate_source_layer": CANDIDATE_SOURCE,
      "ds41_candidate_topk_blocks": REF_ARGS["candidate_topk_blocks"],
      "ds41_candidate_block_size": REF_ARGS["candidate_block_size"],
      "ds41_engram_layers": ENGRAM_LAYERS,
      "ds41_engram_vocab_size": REF_ARGS["engram_vocab_size"],
      "ds41_engram_max_ngram_size": REF_ARGS["engram_max_ngram_size"],
      "ds41_engram_n_heads": REF_ARGS["engram_n_heads"],
      "ds41_engram_head_dim": REF_ARGS["engram_head_dim"],
      "tokenizer_path": TOKENIZER,
  }
  args.update(overrides)
  return pyconfig.initialize([sys.argv[0], "src/maxtext/configs/base.yml"], **args)


def _t2j(t: torch.Tensor) -> jnp.ndarray:
  return jnp.asarray(t.detach().float().numpy())


def _j2np(x) -> np.ndarray:
  return np.asarray(jax.device_get(x), dtype=np.float32)


def _set(param, value):
  assert param[...].shape == value.shape, (param[...].shape, value.shape)
  param[...] = value


def _copy_linear(mt_dense, pt_linear, out_shape=None):
  """torch [out, in] -> DenseGeneral kernel [in, *out_shape]."""
  w = _t2j(pt_linear.weight).T
  if out_shape is not None:
    w = w.reshape((w.shape[0],) + tuple(out_shape))
  _set(mt_dense.kernel, w)


def _copy_norm(mt_norm, pt_norm):
  _set(mt_norm.scale, _t2j(pt_norm.weight))


def copy_layer(mt: deepseek41.DeepSeek41DecoderLayer, ref: _RefBlock):
  """Copies a reference `_RefBlock`'s weights into a MaxText `DeepSeek41DecoderLayer`."""
  _copy_norm(mt.pre_self_attention_layer_norm, ref.attn_norm)
  _copy_norm(mt.post_self_attention_layer_norm, ref.ffn_norm)
  for name in ("hc_attn", "hc_ffn"):
    _set(getattr(mt, f"{name}_fn"), _t2j(getattr(ref, f"{name}_fn")).T)
    _set(getattr(mt, f"{name}_base"), _t2j(getattr(ref, f"{name}_base")))
    _set(getattr(mt, f"{name}_scale"), _t2j(getattr(ref, f"{name}_scale")))

  a, ra = mt.self_attention, ref.attn
  _copy_linear(a.wq_a, ra.wq_a)
  _copy_norm(a.q_norm, ra.q_norm)
  _copy_linear(a.wq_b, ra.wq_b, (ra.n_heads, ra.head_dim))
  _copy_linear(a.wkv, ra.wkv)
  _copy_norm(a.kv_norm, ra.kv_norm)
  g = ra.n_groups
  _set(a.o_a_proj.kernel, _t2j(ra.wo_a.weight).reshape(g, ra.o_lora_rank, -1).transpose(0, 2, 1))
  _copy_linear(a.o_b_proj, ra.wo_b)
  _set(a.sinks, _t2j(ra.attn_sink))
  if ra.compressor is not None:
    _copy_linear(a.compressor.wkv, ra.compressor.wkv)
    if ra.compressor.compress_ratio > 1:
      _copy_linear(a.compressor.wgate, ra.compressor.wgate)
    _copy_norm(a.compressor.norm, ra.compressor.norm)
  if ra.indexer is not None:
    _copy_linear(a.indexer.wq_b, ra.indexer.wq_b, (ra.indexer.n_heads, ra.indexer.index_head_dim))
    _copy_linear(a.indexer.weights_proj, ra.indexer.weights_proj)
    if ra.indexer.owns_k:
      _copy_linear(a.indexer.wk, ra.indexer.wk)
      _copy_norm(a.indexer.k_norm, ra.indexer.k_norm)

  moe_block, rf = mt.mlp.MoeBlock_0, ref.ffn
  _set(moe_block.gate.kernel, _t2j(rf.gate.weight).T)
  moe_block.gate.bias[...] = _t2j(rf.gate.bias)
  _set(moe_block.wi_0, jnp.stack([_t2j(e.w1.weight).T for e in rf.experts]))
  _set(moe_block.wi_1, jnp.stack([_t2j(e.w3.weight).T for e in rf.experts]))
  _set(moe_block.wo, jnp.stack([_t2j(e.w2.weight).T for e in rf.experts]))
  _copy_linear(mt.mlp.shared_experts.wi_0, rf.shared_experts.w1)
  _copy_linear(mt.mlp.shared_experts.wi_1, rf.shared_experts.w3)
  _copy_linear(mt.mlp.shared_experts.wo, rf.shared_experts.w2)

  if ref.engram is not None:
    table = _t2j(ref.engram.embed.weight)
    rows = mt.engram.embed[...].shape[0]
    _set(mt.engram.embed, jnp.pad(table, ((0, rows - table.shape[0]), (0, 0))))
    _copy_linear(mt.engram.wkv, ref.engram.wkv)
    _set(mt.engram.q_weight, _t2j(ref.engram.q_weight))
    _set(mt.engram.k_weight, _t2j(ref.engram.k_weight))


def _init_reference(model: torch.nn.Module, seed: int = 0):
  """Random weights in a realistic range (norm scales around 1)."""
  g = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, p in model.named_parameters():
      r = torch.randn(p.shape, generator=g)
      if name.endswith("norm.weight") or name.endswith(("q_weight", "k_weight")):
        p.copy_(1.0 + 0.1 * r)
      elif name.endswith("attn_sink"):
        p.copy_(0.5 * r)
      elif name.endswith(("_base",)):
        p.copy_(0.1 * r)
      elif name.endswith(("_scale",)) and "hc_" in name:
        p.copy_(0.5 + 0.1 * r)
      elif name.endswith("gate.bias"):
        p.copy_(0.1 * r)
      elif "embed" in name:
        p.copy_(r)
      else:
        p.copy_(r / p.shape[-1] ** 0.5)


class DeepSeek41RotaryTest(unittest.TestCase):
  """YaRN / plain interleaved partial RoPE against `_ref_precompute_freqs_cis` + `_ref_apply_rotary_emb`."""

  def _check(self, original_seq_len, theta):
    """MaxText RoPE (plain or YaRN) equals the reference on random queries."""
    head_dim, rd, seq = 32, 8, 50
    freqs_cis = _ref_precompute_freqs_cis(rd, seq, original_seq_len, theta, 16, 32, 1)
    x = torch.randn(2, seq, 3, head_dim)
    ref = x.clone()
    _ref_apply_rotary_emb(ref[..., -rd:], freqs_cis)
    rope = attention_deepseek41.DeepSeek41RotaryEmbedding(
        head_dim=head_dim,
        partial_rotary_factor=rd / head_dim,
        rope_theta=theta,
        rope_type="yarn" if original_seq_len > 0 else "default",
        original_max_position_embeddings=original_seq_len,
        rope_factor=16,
        beta_fast=32,
        beta_slow=1,
    )
    positions = jnp.broadcast_to(jnp.arange(seq), (2, seq))
    out = rope(_t2j(x), positions, unsqueeze_dim=-2)
    np.testing.assert_allclose(_j2np(out), ref.numpy(), rtol=1e-5, atol=1e-5)
    back = rope(out, positions, unsqueeze_dim=-2, reverse=True)
    np.testing.assert_allclose(_j2np(back), x.numpy(), rtol=1e-5, atol=1e-5)

  def test_yarn(self):
    self._check(65536, 160000.0)

  def test_plain(self):
    self._check(0, 10000.0)


class DeepSeek41CandidateBlocksTest(unittest.TestCase):

  def test_select_candidate_blocks(self):
    torch.manual_seed(0)
    s, c = 30, 30
    logits = torch.randn(2, s, c)
    lens = (torch.arange(1, s + 1)).unsqueeze(-1)
    logits = logits.masked_fill(torch.arange(c) >= lens, float("-inf"))
    ref = _ref_select_candidate_blocks(logits, lens, 3, 4)
    out = attention_deepseek41.select_candidate_blocks(_t2j(logits), jnp.broadcast_to(jnp.arange(1, s + 1), (2, s)), 3, 4)
    np.testing.assert_array_equal(np.asarray(out), ref.numpy())


class DeepSeek41EngramHashTest(unittest.TestCase):

  def test_hash_ids_match_reference(self):
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    args = _RefArgs(**{**REF_ARGS, "engram_vocab_size": 16_000_000})  # real bucket sizes (< 2**24)
    ref_hasher = _RefNgramHasher(args, tokenizer)
    ids = torch.randint(0, 129280, (2, SEQ))
    ref = ref_hasher(ids)  # [B, S, n_layers, cols]

    token_map, vocab = engram_deepseek41.build_compressed_token_map(tokenizer)
    self.assertEqual(vocab, args.engram_compressed_vocab_size)
    for li, layer_id in enumerate(args.engram_layer_ids):
      hasher = engram_deepseek41.DeepSeek41NgramHasher(
          token_map,
          vocab,
          args.engram_pad_id,
          args.engram_layer_ids,
          layer_id,
          args.engram_max_ngram_size,
          args.engram_n_heads,
          args.engram_vocab_size,
      )
      out = hasher(jnp.asarray(ids.numpy()))
      np.testing.assert_array_equal(np.asarray(out), ref[:, :, li].numpy())


class DeepSeek41DequantTest(unittest.TestCase):
  """The MaxText loader hook dequantizes the released FP8 / FP4 formats identically to PyTorch."""

  def _check(self, weight, scale, expected):
    from maxtext.checkpoint_conversion.utils import param_mapping  # pylint: disable=import-outside-toplevel

    w_j = jnp.asarray(weight.view(torch.int8).numpy()) if weight.dtype == torch.int8 else None
    if w_j is None:
      w_j = jnp.asarray(weight.float().numpy()).astype(jnp.float8_e4m3fn)
    s_j = jnp.asarray(scale.float().numpy()).astype(jnp.float8_e8m0fnu)
    got = param_mapping.dequantize_block_scaled((w_j, s_j))
    self.assertEqual(got.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(_j2np(got), expected.numpy())

  def test_fp8_block_32x32(self):
    torch.manual_seed(0)
    weight = (torch.randn(96, 160) * 4).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-8, 4, (3, 5)).float()).to(torch.float8_e8m0fnu)
    expected = weight.float() * scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    self._check(weight, scale, expected)

  def test_fp8_rows_1x32(self):
    torch.manual_seed(1)
    weight = torch.randn(200, 64).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-8, 4, (200, 2)).float()).to(torch.float8_e8m0fnu)
    expected = weight.float() * scale.float().repeat_interleave(32, 1)
    self._check(weight, scale, expected)

  def test_fp4_packed(self):
    from maxtext.checkpoint_conversion.utils import param_mapping  # pylint: disable=import-outside-toplevel

    torch.manual_seed(2)
    codes = torch.randint(0, 16, (64, 128))
    table = torch.tensor(param_mapping._FP4_E2M1_VALUES, dtype=torch.float32)  # pylint: disable=protected-access
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)
    scale = torch.exp2(torch.randint(-8, 4, (64, 4)).float()).to(torch.float8_e8m0fnu)
    expected = table[codes] * scale.float().repeat_interleave(32, 1)
    self._check(packed, scale, expected)


class DeepSeek41LayersTest(unittest.TestCase):
  """Runs every layer type of a tiny model, layer by layer, against `_RefBlock`."""

  @classmethod
  def setUpClass(cls):
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    torch.manual_seed(0)
    cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    cls.ref = _RefTransformer(_RefArgs(**REF_ARGS), cls.tokenizer)
    _init_reference(cls.ref)
    cls.config = _maxtext_config()

  def test_layers_match_reference(self):
    ref = self.ref
    ids = torch.randint(0, REF_ARGS["vocab_size"], (2, SEQ))
    with torch.inference_mode():
      hashes = ref.engram_hash(ids)
      h = ref.embed(ids).unsqueeze(2).repeat(1, 1, REF_ARGS["hc_mult"], 1)
      pre_mix = torch.zeros((2, SEQ, REF_ARGS["hc_mult"]), dtype=torch.float32)
      pre_mix[..., 0] = 1.0
      shared: dict = {}
      ref_outs = []
      for i, layer in enumerate(ref.layers):
        if layer.engram is not None:
          h = layer.engram(h, hashes[:, :, layer.engram.layer_hash_index, :])
        h, pre_mix = layer(h, pre_mix, ref.freqs_for(i, SEQ), shared)
        ref_outs.append((h.clone(), pre_mix.clone()))

    specs = deepseek41.build_layer_specs(self.config)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    tokens = jnp.asarray(ids.numpy(), jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(SEQ), (2, SEQ))
    carry = deepseek41.initial_carry(_t2j(ref.embed(ids)), REF_ARGS["hc_mult"])
    with mesh:
      for i, spec in enumerate(specs):
        layer = deepseek41.DeepSeek41DecoderLayer(self.config, mesh, "train", spec, rngs=nnx.Rngs(i))
        copy_layer(layer, ref.layers[i])
        carry = layer(carry, positions, tokens)
        ref_h, ref_pre = ref_outs[i]
        np.testing.assert_allclose(
            _j2np(carry["h"]), ref_h.numpy(), rtol=2e-3, atol=2e-3, err_msg=f"hidden mismatch at layer {i}"
        )
        np.testing.assert_allclose(
            _j2np(carry["pre_mix"]), ref_pre.numpy(), rtol=2e-3, atol=2e-3, err_msg=f"pre_mix mismatch at layer {i}"
        )


# The mini layout (14 layers, each repeating group twice) at tiny widths, so scanned stacks really stack.
MINI_COMPRESS_RATIOS = [0, 0, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]
MINI_LAYOUT = {
    "n_layers": len(MINI_COMPRESS_RATIOS),
    "compress_ratios": tuple(MINI_COMPRESS_RATIOS),
    "kv_source_layers": (2, 4, 6, 8),
    "index_source_layers": (2, 4, 6, 8, 10, 12),
    "candidate_source_layer": 8,
    "engram_layer_ids": (1, 6),
}


class DeepSeek41CheckpointTest(unittest.TestCase):
  """Saves a tiny random checkpoint in the upstream layout, streams it into MaxText through the param mapping
  (`safetensors_dynamic`), and compares the logits with the reference for scanned and unscanned layers."""

  @classmethod
  def setUpClass(cls):
    import tempfile  # pylint: disable=import-outside-toplevel
    from safetensors.torch import save_file  # pylint: disable=import-outside-toplevel
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    args = {**REF_ARGS, **MINI_LAYOUT}
    args["engram_num_embeddings"] = tuple(
        sum(sum(per_ngram) for per_ngram in layer)
        for layer in engram_deepseek41.engram_primes(
            args["engram_layer_ids"], args["engram_max_ngram_size"], args["engram_n_heads"], args["engram_vocab_size"]
        )
    )
    cls.ref = _RefTransformer(_RefArgs(**args), tokenizer)
    _init_reference(cls.ref, seed=1)
    cls.ckpt_dir = tempfile.mkdtemp(prefix="dsv41_tiny_")
    state = {k: v.contiguous() for k, v in cls.ref.state_dict().items()}
    save_file(state, os.path.join(cls.ckpt_dir, "model-00001-of-00001.safetensors"), metadata={"format": "pt"})

  def _maxtext_logits(self, ids, scan_layers):
    """Logits of the mini checkpoint streamed into MaxText via safetensors_dynamic."""
    from maxtext.common.common_types import MODEL_MODE_TRAIN  # pylint: disable=import-outside-toplevel
    from maxtext.utils import maxtext_utils, model_creation_utils  # pylint: disable=import-outside-toplevel

    config = _maxtext_config(
        base_num_decoder_layers=MINI_LAYOUT["n_layers"],
        compress_ratios=MINI_COMPRESS_RATIOS,
        ds41_kv_source_layers=list(MINI_LAYOUT["kv_source_layers"]),
        ds41_index_source_layers=list(MINI_LAYOUT["index_source_layers"]),
        ds41_candidate_source_layer=MINI_LAYOUT["candidate_source_layer"],
        ds41_engram_layers=list(MINI_LAYOUT["engram_layer_ids"]),
        scan_layers=scan_layers,
        load_parameters_path=self.ckpt_dir,
        source_checkpoint_layout="safetensors_dynamic",
    )
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    model = model_creation_utils.from_pretrained(config, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
    tokens = jnp.asarray(ids.numpy(), jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(SEQ), tokens.shape)
    logits = model(
        decoder_input_tokens=tokens,
        decoder_positions=positions,
        decoder_segment_ids=jnp.ones_like(tokens),
        enable_dropout=False,
    )
    return _j2np(logits)

  def _check(self, scan_layers):
    ids = torch.randint(0, REF_ARGS["vocab_size"], (1, SEQ))
    with torch.inference_mode():
      ref_logits = self.ref(ids).numpy()
    logits = self._maxtext_logits(ids, scan_layers)[:1]
    np.testing.assert_allclose(logits, ref_logits, rtol=2e-3, atol=2e-3)

  def test_unscanned(self):
    self._check(scan_layers=False)

  def test_scanned(self):
    self._check(scan_layers=True)


if __name__ == "__main__":
  unittest.main()
