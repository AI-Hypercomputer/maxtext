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

"""Clean-room plain-PyTorch DeepSeek-V4.1 text backbone reference helpers.

Follows the minimal Apache-2.0 `_Ref*` style in
`tests/unit/deepseek_v41_vs_reference_test.py`, extended with:
  * `image_mask` / `bias_vl` MoE routing and Engram `token_mask` DEAD barriers,
  * differentiable (non-inplace when `requires_grad`) RoPE and autograd support,
  * upcast-only (`promote_types(dtype, float32)`) math so float64 parity runs
    without silent float32 downcasts,
  * optional FP8/FP4 activation quantize-dequantize round trips via `quant.py`.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from maxtext.layers import engram_deepseek41
from tests.utils.deepseek_v41.reference import quant

act_quant = quant.act_quant
fp4_act_quant = quant.fp4_act_quant

compute_fp32: bool = True
fp8_block_size: int = 32
scale_fmt: str | None = "ue8m0"
scale_dtype: torch.dtype = torch.float32


def build_compressed_token_map(tokenizer: Any) -> tuple[np.ndarray, int]:
  """Builds the compressed-vocabulary token lookup table via `engram_deepseek41`."""
  return engram_deepseek41.build_compressed_token_map(tokenizer)


def _is_prime(n: int) -> bool:
  """Returns True if `n` is prime."""
  if n < 2:
    return False
  if n % 2 == 0:
    return n == 2
  d = 3
  while d * d <= n:
    if n % d == 0:
      return False
    d += 2
  return True


def find_next_prime(start: int, seen: set[int]) -> int:
  """Returns the smallest prime `> start` not already in `seen`."""
  cand = start + 1
  while cand in seen or not _is_prime(cand):
    cand += 1
  return cand


@dataclasses.dataclass
class ModelArgs:
  """Configuration for the clean-room plain-PyTorch DeepSeek-V4.1 reference."""

  dtype: str = "fp32"
  fp32_compute: bool = True
  max_batch_size: int = 2
  max_seq_len: int = 64
  vocab_size: int = 129280
  dim: int = 64
  moe_inter_dim: int = 32
  n_layers: int = 8
  n_mtp_layers: int = 0
  n_heads: int = 4
  n_routed_experts: int = 4
  n_shared_experts: int = 1
  n_activated_experts: int = 2
  score_func: str = "sqrtsoftplus"
  route_scale: float = 1.5
  gate_temp: float = 1.0
  norm_topk_prob: bool = True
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
  dspark_block_size: int = 0
  dspark_noise_token_id: int = 0
  dspark_target_layer_ids: tuple[int, ...] = ()
  dspark_markov_rank: int = 256
  dspark_n_routed_experts: int = 0
  dspark_n_activated_experts: int = 0
  vision_n_layers: int = 0
  vision_dim: int = 128
  vision_n_heads: int = 2
  vision_inter_dim: int = 352
  vision_patch_size: int = 14
  vision_rope_theta: float = 10000.0
  vision_downsample_ratio: int = 3
  vision_max_n_token: int = 1024
  vision_min_pixels: int = 0
  vision_max_wh_ratio: float | None = None
  image_token_id: int = 129264
  temperature: float = 0.0
  target_layer_ids: tuple[int, ...] = ()

  @property
  def vision_enabled(self) -> bool:
    return self.vision_n_layers > 0

  def get_moe_config(self, layer_id: int) -> tuple[int, int]:
    del layer_id
    return self.n_routed_experts, self.n_shared_experts


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
  """Floating-point linear op with optional FP8 activation QDQ and float32+ compute."""
  if bias is not None:
    raise ValueError("DeepSeek-V4.1 text linear layers do not use bias.")
  if (
      x.dtype != torch.float64
      and weight.dtype != torch.float64
      and getattr(weight, "quantized_input", False)
      and getattr(act_quant, "enabled", False)
  ):
    x = act_quant(x.clone(), fp8_block_size, scale_fmt, scale_dtype, True)
  if compute_fp32:
    work_dtype = torch.promote_types(x.dtype, torch.float32)
    return F.linear(x.to(work_dtype), weight.to(work_dtype)).to(x.dtype)
  return F.linear(x.to(weight.dtype), weight)


class Linear(nn.Module):
  """Bias-free linear layer that records whether upstream quantizes its input."""

  def __init__(self, in_features: int, out_features: int, *, quantized_input: bool = True) -> None:
    super().__init__()
    self.in_features = in_features
    self.out_features = out_features
    self.weight = nn.Parameter(torch.empty(out_features, in_features))
    self.weight.quantized_input = quantized_input  # type: ignore[attr-defined]

  def forward(self, x: torch.Tensor, full_logits: bool = True) -> torch.Tensor:
    if not full_logits:
      x = x[:, -1:]
    return linear(x, self.weight)


def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: int,
    beta_slow: int,
) -> torch.Tensor:
  """Computes YaRN (when `original_seq_len > 0`) or plain RoPE complex exponentials."""
  freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
  if original_seq_len > 0:

    def _corrected_dim(rotations: int) -> float:
      return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(_corrected_dim(beta_fast)), 0)
    high = min(math.ceil(_corrected_dim(beta_slow)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
    smooth = 1.0 - ramp
    freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
  angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
  return torch.polar(torch.ones_like(angles), angles)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
  """Applies interleaved complex RoPE rotation (differentiable, non-inplace)."""
  orig_dtype = x.dtype
  work_dtype = torch.promote_types(orig_dtype, torch.float32)
  if work_dtype == torch.float64:
    fc = freqs_cis.to(torch.complex128)
  else:
    fc = freqs_cis.to(torch.complex64)
  if inverse:
    fc = fc.conj()
  xw = x.to(work_dtype)
  c = torch.view_as_complex((xw if xw.stride(-1) == 1 else xw.contiguous()).unflatten(-1, (-1, 2)))
  fc_view = fc.view(1, c.size(1), c.size(-1)) if c.ndim == 3 else fc.view(1, c.size(1), 1, c.size(-1))
  return torch.view_as_real(c * fc_view).flatten(-2).to(orig_dtype)


def select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
  """Selects top-k level-1 candidate blocks `[B, S, C]` from indexer logits."""
  width = logits.size(-1)
  scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
  scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
  num_blocks = scores.size(-1)
  last_block = (compress_lens - 1) // block_size
  scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last_block, torch.inf)
  top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
  keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
  return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def sinkhorn(t: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
  """Row softmax followed by alternating column and row Sinkhorn normalizations."""
  t = t.softmax(dim=-1) + eps
  t = t / (t.sum(dim=-2, keepdim=True) + eps)
  for _ in range(iters - 1):
    t = t / (t.sum(dim=-1, keepdim=True) + eps)
    t = t / (t.sum(dim=-2, keepdim=True) + eps)
  return t


def make_identity_pre_mix(h: torch.Tensor, hc_mult: int) -> torch.Tensor:
  """Returns the initial `[B, S, hc_mult]` one-hot hyper-connection pre-mix."""
  work_dtype = torch.promote_types(h.dtype, torch.float32)
  pre_mix = torch.zeros((*h.shape[:2], hc_mult), dtype=work_dtype, device=h.device)
  pre_mix[..., 0] = 1.0
  return pre_mix


def sample(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
  """Greedy (temperature <= 0) or Gumbel-max sampling from `[B, 1, V]` logits."""
  if temperature <= 0.0:
    return logits.argmax(dim=-1)
  probs = (logits.float() / temperature).softmax(dim=-1)
  return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


class RMSNorm(nn.Module):
  """RMSNorm with epsilon `1e-20` and upcast-only float32+ accumulation."""

  def __init__(self, dim: int, eps: float = 1e-20) -> None:
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    work_dtype = torch.promote_types(x.dtype, torch.float32)
    xw = x.to(work_dtype)
    return (xw * torch.rsqrt(xw.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight.to(work_dtype)).to(x.dtype)


class NgramHashState:
  """Int64 n-gram hasher with `token_mask` DEAD barriers for multimodal sequences."""

  def __init__(self, args: ModelArgs, tokenizer: Any) -> None:
    token_map, vocab_size = engram_deepseek41.build_compressed_token_map(tokenizer)
    self.token_map = torch.tensor(token_map, dtype=torch.long)
    self.pad_id = int(token_map[args.engram_pad_id])
    self.max_ngram_size = args.engram_max_ngram_size
    self.n_heads = args.engram_n_heads
    primes = engram_deepseek41.engram_primes(
        args.engram_layer_ids,
        args.engram_max_ngram_size,
        args.engram_n_heads,
        args.engram_vocab_size,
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

  def __call__(
      self,
      input_ids: torch.Tensor,
      start_pos: int = 0,
      token_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Computes `[B, S, num_engram_layers, (max_ngram_size - 1) * n_heads]` int64 hashes."""
    del start_pos
    comp = self.token_map.to(input_ids.device)[input_ids]
    b, s = comp.shape
    num_layers = self.multipliers.size(0)
    img_mask = None if token_mask is None else (~token_mask.to(dtype=torch.bool, device=input_ids.device))
    per_shift_tokens: list[torch.Tensor] = []
    blocked = img_mask.clone() if img_mask is not None else None
    for shift in range(self.max_ngram_size):
      if shift == 0:
        toks = comp
      else:
        pad = torch.full((b, min(shift, s)), self.pad_id, dtype=torch.long, device=input_ids.device)
        toks = torch.cat([pad, comp[:, : max(0, s - shift)]], dim=1)[:, :s]
      if blocked is not None and img_mask is not None:
        if shift > 0:
          img_pad = torch.zeros((b, min(shift, s)), dtype=torch.bool, device=input_ids.device)
          shifted_img = torch.cat([img_pad, img_mask[:, : max(0, s - shift)]], dim=1)[:, :s]
          blocked = blocked | shifted_img
        toks = torch.where(blocked, self.pad_id, toks)
      per_shift_tokens.append(toks)

    out = []
    mult = self.multipliers.to(input_ids.device)
    primes = self.primes.to(input_ids.device)
    offsets = self.offsets.to(input_ids.device)
    for li in range(num_layers):
      rolling = per_shift_tokens[0] * mult[li, 0]
      cols = []
      for shift in range(1, self.max_ngram_size):
        rolling = rolling ^ (per_shift_tokens[shift] * mult[li, shift])
        p = primes[li, (shift - 1) * self.n_heads : shift * self.n_heads]
        cols.append(rolling.unsqueeze(-1) % p)
      out.append(torch.cat(cols, dim=-1) + offsets[li])
    return torch.stack(out, dim=2)


class Engram(nn.Module):
  """DeepSeek-V4.1 Engram memory lookup and gated residual injection."""

  def __init__(self, layer_hash_index: int, num_embeddings: int, args: ModelArgs) -> None:
    super().__init__()
    self.layer_hash_index = layer_hash_index
    self.dim = args.dim
    self.hc_mult = args.hc_mult
    self.eps = args.norm_eps
    self.clamp_value = 1e-6
    n_cols = (args.engram_max_ngram_size - 1) * args.engram_n_heads
    self.embed = nn.Embedding(num_embeddings, args.engram_head_dim)
    self.wkv = Linear(n_cols * args.engram_head_dim, args.dim * (args.hc_mult + 1), quantized_input=True)
    self.q_weight = nn.Parameter(torch.ones(args.hc_mult, args.dim))
    self.k_weight = nn.Parameter(torch.ones(args.hc_mult, args.dim))

  def forward(
      self,
      x: torch.Tensor,
      hash_ids: torch.Tensor,
      token_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Applies gated Engram lookup and residual injection."""
    work_dtype = torch.promote_types(x.dtype, torch.float32)
    kv = self.wkv(self.embed(hash_ids).flatten(-2))
    key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
    key = key.to(work_dtype).unflatten(-1, (self.hc_mult, self.dim))
    weight = self.q_weight.to(work_dtype) * self.k_weight.to(work_dtype)
    h = x.to(work_dtype)
    rstd = torch.rsqrt(h.square().mean(dim=-1) + self.eps) * torch.rsqrt(key.square().mean(dim=-1) + self.eps)
    dot = (h * weight * key).sum(dim=-1) * rstd * (self.dim**-0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
    if token_mask is not None:
      gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0.0)
    return (h + gate.unsqueeze(-1) * value.to(work_dtype).unsqueeze(-2)).to(x.dtype)


class Compressor(nn.Module):
  """DeepSeek-V4.1 KV compressor (ratio 1 or softmax-pooled ratio > 1)."""

  def __init__(self, compress_ratio: int, args: ModelArgs) -> None:
    super().__init__()
    self.compress_ratio = compress_ratio
    self.head_dim = args.head_dim
    self.wkv = Linear(args.dim, args.head_dim, quantized_input=False)
    if compress_ratio > 1:
      self.wgate = Linear(args.dim, args.head_dim, quantized_input=False)
    self.norm = RMSNorm(args.head_dim, args.norm_eps)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Compresses token states along the sequence dimension."""
    r = self.compress_ratio
    if r == 1:
      return self.norm(self.wkv(x))
    b, s, _ = x.shape
    usable = (s // r) * r
    work_dtype = torch.promote_types(x.dtype, torch.float32)
    xw = x[:, :usable].to(work_dtype)
    kv = F.linear(xw, self.wkv.weight.to(work_dtype)).reshape(b, usable // r, r, self.head_dim)
    score = F.linear(xw, self.wgate.weight.to(work_dtype)).reshape(b, usable // r, r, self.head_dim)
    pooled = (kv * score.softmax(dim=2)).sum(dim=2)
    return self.norm(pooled.to(x.dtype))


class Indexer(nn.Module):
  """Two-level sparse-attention indexer over compressed KV blocks."""

  def __init__(self, layer_id: int, compress_ratio: int, owns_k: bool, args: ModelArgs) -> None:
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
    self.wq_b = Linear(args.q_lora_rank, self.n_heads * self.index_head_dim, quantized_input=True)
    self.weights_proj = Linear(args.dim, self.n_heads, quantized_input=False)
    if owns_k:
      self.wk = Linear(args.head_dim, self.index_head_dim, quantized_input=False)
      self.k_norm = RMSNorm(self.index_head_dim, args.norm_eps)

  def index_keys(self, latent: torch.Tensor, block_freqs: torch.Tensor) -> torch.Tensor:
    """Computes rotary-encoded compressed index keys."""
    k = self.k_norm(self.wk(latent))
    k_rope = apply_rotary_emb(k[..., -self.rope_head_dim :], block_freqs)
    k = torch.cat([k[..., : -self.rope_head_dim], k_rope], dim=-1)
    if k.dtype != torch.float64:
      k = fp4_act_quant(k.clone(), 32, True, scale_dtype=torch.float8_e8m0fnu)
    return k

  def forward(self, x: torch.Tensor, qr: torch.Tensor, freqs: torch.Tensor, shared: dict[str, Any]) -> torch.Tensor:
    """Selects top-k compressed KV block masks."""
    b, s, _ = x.shape
    index_k = shared["index_k"]
    c = index_k.size(1)
    q = self.wq_b(qr).reshape(b, s, self.n_heads, self.index_head_dim)
    q_rope = apply_rotary_emb(q[..., -self.rope_head_dim :], freqs)
    q = torch.cat([q[..., : -self.rope_head_dim], q_rope], dim=-1)
    if q.dtype != torch.float64:
      q = fp4_act_quant(q.clone(), 32, True, scale_dtype=torch.float8_e8m0fnu)
    work_dtype = torch.promote_types(x.dtype, torch.float32)
    w = self.weights_proj(x).to(work_dtype) * (self.index_head_dim**-0.5 * self.n_heads**-0.5)
    scores = torch.einsum("bshd,btd->bsht", q.to(work_dtype), index_k.to(work_dtype))
    scores = (F.relu(scores) * w.unsqueeze(-1)).sum(dim=2)
    lens = ((torch.arange(s, device=x.device) + 1) // self.compress_ratio).view(1, s, 1)
    scores = scores.masked_fill(torch.arange(c, device=x.device) >= lens, -torch.inf)
    if self.is_candidate_source:
      shared["candidates"] = select_candidate_blocks(scores, lens, self.candidate_topk_blocks, self.candidate_block_size)
    elif self.uses_candidates:
      scores = scores.masked_fill(~shared["candidates"], -torch.inf)
    top_idx = scores.topk(min(self.index_topk, c), dim=-1).indices
    mask = torch.zeros((b, s, c), dtype=torch.bool, device=x.device)
    return mask.scatter_(-1, top_idx, top_idx < lens)


class Attention(nn.Module):
  """DeepSeek-V4.1 attention (sliding window + shared compressed KV + attention sinks)."""

  def __init__(self, layer_id: int, args: ModelArgs) -> None:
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
    self.wq_a = Linear(args.dim, args.q_lora_rank, quantized_input=True)
    self.q_norm = RMSNorm(args.q_lora_rank, args.norm_eps)
    self.wq_b = Linear(args.q_lora_rank, args.n_heads * args.head_dim, quantized_input=True)
    self.wkv = Linear(args.dim, args.head_dim, quantized_input=True)
    self.kv_norm = RMSNorm(args.head_dim, args.norm_eps)
    self.wo_a = Linear((args.n_heads * args.head_dim) // args.o_groups, args.o_groups * args.o_lora_rank)
    self.wo_b = Linear(args.o_groups * args.o_lora_rank, args.dim, quantized_input=True)
    self.attn_sink = nn.Parameter(torch.zeros(args.n_heads))
    self.compressor = Compressor(self.compress_ratio, args) if self.is_kv_source else None
    self.indexer = Indexer(layer_id, self.compress_ratio, self.is_kv_source, args) if self.is_index_source else None

  def forward(self, x: torch.Tensor, freqs: torch.Tensor, shared: dict[str, Any]) -> torch.Tensor:
    """Runs sliding-window + sparse compressed-KV attention with sinks."""
    b, s, _ = x.shape
    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).reshape(b, s, self.n_heads, self.head_dim)
    q_rope = apply_rotary_emb(q[..., -self.rope_head_dim :], freqs)
    q = torch.cat([q[..., : -self.rope_head_dim], q_rope], dim=-1)

    kv = self.kv_norm(self.wkv(x))
    kv_rope = apply_rotary_emb(kv[..., -self.rope_head_dim :], freqs)
    kv = torch.cat([kv[..., : -self.rope_head_dim], kv_rope], dim=-1)
    if kv.dtype != torch.float64 and getattr(act_quant, "enabled", False):
      kv = act_quant(kv.clone(), fp8_block_size, scale_fmt, scale_dtype, True)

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
        rot_rope = apply_rotary_emb(latent[..., -self.rope_head_dim :], block_freqs)
        rot_latent = torch.cat([latent[..., : -self.rope_head_dim], rot_rope], dim=-1)
        if rot_latent.dtype != torch.float64:
          rot_latent = fp4_act_quant(rot_latent.clone(), 16, True, scale_dtype=torch.float8_e4m3fn)
        shared["compress_kv"] = rot_latent
      if self.indexer is not None:
        shared["topk_mask"] = self.indexer(x, qr, freqs, shared)
      keys = torch.cat([kv, shared["compress_kv"].to(kv.dtype)], dim=1)
      mask = torch.cat([mask, shared["topk_mask"]], dim=-1)

    work_dtype = torch.promote_types(x.dtype, torch.float32)
    logits = torch.einsum("bshd,btd->bhst", q.to(work_dtype), keys.to(work_dtype)) * self.softmax_scale
    logits = logits.masked_fill(~mask.unsqueeze(1), -torch.inf)
    sink = self.attn_sink.to(work_dtype).view(1, self.n_heads, 1, 1).expand(b, -1, s, 1)
    probs = torch.cat([logits, sink], dim=-1).softmax(dim=-1)[..., :-1]
    out = torch.einsum("bhst,btd->bshd", probs, keys.to(work_dtype)).to(x.dtype)
    out_rope = apply_rotary_emb(out[..., -self.rope_head_dim :], freqs, inverse=True)
    out = torch.cat([out[..., : -self.rope_head_dim], out_rope], dim=-1)
    grouped = out.reshape(b, s, self.n_groups, -1)
    if grouped.dtype != torch.float64 and getattr(act_quant, "enabled", False):
      grouped = act_quant(grouped.clone(), fp8_block_size, scale_fmt, scale_dtype, True)
    wo_a = self.wo_a.weight.reshape(self.n_groups, self.o_lora_rank, -1)
    o_mid = torch.einsum("bsgd,grd->bsgr", grouped.to(work_dtype), wo_a.to(work_dtype)).flatten(2).to(x.dtype)
    return self.wo_b(o_mid)


class Expert(nn.Module):
  """Clamped SwiGLU expert MLP."""

  def __init__(self, dim: int, inter_dim: int, swiglu_limit: float) -> None:
    super().__init__()
    self.w1 = Linear(dim, inter_dim, quantized_input=True)
    self.w2 = Linear(inter_dim, dim, quantized_input=True)
    self.w3 = Linear(dim, inter_dim, quantized_input=True)
    self.swiglu_limit = swiglu_limit

  def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Applies clamped SwiGLU expert MLP."""
    work_dtype = torch.promote_types(x.dtype, torch.float32)
    gate, up = self.w1(x).to(work_dtype), self.w3(x).to(work_dtype)
    if self.swiglu_limit > 0:
      up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
      gate = gate.clamp(max=self.swiglu_limit)
    h = F.silu(gate) * up
    if weights is not None:
      h = weights.to(work_dtype) * h
    return self.w2(h.to(x.dtype))


class Gate(nn.Module):
  """DeepSeek-V4.1 MoE router supporting optional multimodal `bias_vl`."""

  def __init__(self, args: ModelArgs) -> None:
    super().__init__()
    self.topk = args.n_activated_experts
    self.route_scale = args.route_scale
    self.gate_temp = args.gate_temp
    self.score_func = args.score_func
    self.norm_topk_prob = args.norm_topk_prob
    self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
    self.weight.quantized_input = False  # type: ignore[attr-defined]
    self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))
    if args.vision_enabled:
      self.bias_vl: nn.Parameter | None = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))
    else:
      self.bias_vl = None

  def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes top-k routing weights and expert indices."""
    work_dtype = torch.promote_types(x.dtype, torch.float32)
    scores = linear(x.to(work_dtype), self.weight.to(work_dtype)) / self.gate_temp
    if self.score_func == "softmax":
      scores = scores.softmax(dim=-1)
    elif self.score_func == "sigmoid":
      scores = scores.sigmoid()
    else:
      scores = F.softplus(scores).sqrt()
    bias = self.bias.to(work_dtype)
    if image_mask is not None and self.bias_vl is not None:
      bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl.to(work_dtype), bias)
    indices = (scores + bias).topk(self.topk, dim=-1).indices
    weights = scores.gather(1, indices)
    if self.norm_topk_prob and self.topk > 1:
      weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * self.route_scale
    return weights, indices


class MoE(nn.Module):
  """Routed + shared expert MoE layer with `image_mask` support."""

  def __init__(self, args: ModelArgs) -> None:
    super().__init__()
    self.dim = args.dim
    self.gate = Gate(args)
    self.experts = nn.ModuleList(
        [Expert(args.dim, args.moe_inter_dim, args.swiglu_limit) for _ in range(args.n_routed_experts)]
    )
    self.shared_experts = Expert(args.dim, args.moe_inter_dim * args.n_shared_experts, args.swiglu_limit)

  def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Runs routed and shared experts."""
    shape = x.size()
    xf = x.reshape(-1, self.dim)
    flat_mask = None if image_mask is None else image_mask.reshape(-1)
    weights, indices = self.gate(xf, image_mask=flat_mask)
    work_dtype = torch.promote_types(x.dtype, torch.float32)
    y = torch.zeros_like(xf, dtype=work_dtype)
    for i, expert in enumerate(self.experts):
      idx, top = torch.where(indices == i)
      if idx.numel():
        y[idx] = y[idx] + expert(xf[idx], weights[idx, top, None]).to(work_dtype)
    y = y + self.shared_experts(xf).to(work_dtype)
    return y.to(x.dtype).reshape(shape)


class Block(nn.Module):
  """DeepSeek-V4.1 decoder block (mHC hyper-connections + attention + MoE + optional Engram)."""

  def __init__(
      self,
      layer_id: int,
      args: ModelArgs,
      *,
      freqs: torch.Tensor,
      shared: dict[str, Any],
  ) -> None:
    super().__init__()
    self.layer_id = layer_id
    self.hc_mult = args.hc_mult
    self.hc_iters = args.hc_sinkhorn_iters
    self.hc_eps = args.hc_eps
    self.norm_eps = args.norm_eps
    self._shared = shared
    self._freqs_cis = freqs
    self.attn_norm = RMSNorm(args.dim, args.norm_eps)
    self.ffn_norm = RMSNorm(args.dim, args.norm_eps)
    self.attn = Attention(layer_id, args)
    self.ffn = MoE(args)
    mix_hc = (2 + args.hc_mult) * args.hc_mult
    for name in ("hc_attn", "hc_ffn"):
      setattr(self, f"{name}_fn", nn.Parameter(torch.empty(mix_hc, args.hc_mult * args.dim)))
      setattr(self, f"{name}_base", nn.Parameter(torch.zeros(mix_hc)))
      setattr(self, f"{name}_scale", nn.Parameter(torch.ones(3)))
    if layer_id in args.engram_layer_ids:
      idx = args.engram_layer_ids.index(layer_id)
      self.engram: Engram | None = Engram(idx, args.engram_num_embeddings[idx], args)
    else:
      self.engram = None

  @staticmethod
  def hc_pre(h: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapses the hyper-connection residual copies with `pre_mix`."""
    work_dtype = torch.promote_types(h.dtype, torch.float32)
    return (pre_mix.to(work_dtype).unsqueeze(-1) * h.to(work_dtype)).sum(dim=2).to(h.dtype)

  def _hc_mixes(self, h: torch.Tensor, prefix: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs module forward pass."""
    hc = self.hc_mult
    work_dtype = torch.promote_types(h.dtype, torch.float32)
    fn = getattr(self, f"{prefix}_fn").to(work_dtype)
    base = getattr(self, f"{prefix}_base").to(work_dtype)
    scale = getattr(self, f"{prefix}_scale").to(work_dtype)
    xf = h.flatten(2).to(work_dtype)
    mixes = F.linear(xf, fn) * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.norm_eps)
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + self.hc_eps
    post = 2.0 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    return pre, post, sinkhorn(comb, self.hc_iters, self.hc_eps)

  def forward(
      self,
      h: torch.Tensor,
      start_pos: int,
      pre_mix: torch.Tensor,
      image_mask: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies attention and MoE sublayers with hyper-connection mixing."""
    if self.layer_id == 0:
      self._shared.clear()
    s = h.size(1)
    freqs = self._freqs_cis[start_pos : start_pos + s].to(h.device)
    work_dtype = torch.promote_types(h.dtype, torch.float32)
    attn_pre, attn_post, attn_comb = self._hc_mixes(h, "hc_attn")
    x = self.attn(self.attn_norm(self.hc_pre(h, pre_mix)), freqs, self._shared)
    h = (
        attn_post.unsqueeze(-1) * x.to(work_dtype).unsqueeze(2)
        + torch.einsum("bsjk,bsjd->bskd", attn_comb, h.to(work_dtype))
    ).to(h.dtype)
    ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h, "hc_ffn")
    x = self.ffn(self.ffn_norm(self.hc_pre(h, attn_pre)), image_mask=image_mask)
    h = (
        ffn_post.unsqueeze(-1) * x.to(work_dtype).unsqueeze(2)
        + torch.einsum("bsjk,bsjd->bskd", ffn_comb, h.to(work_dtype))
    ).to(h.dtype)
    return h, ffn_pre


class Transformer(nn.Module):
  """Clean-room plain-PyTorch DeepSeek-V4.1 text Transformer."""

  def __init__(self, args: ModelArgs, tokenizer: Any = None) -> None:
    super().__init__()
    self.args = args
    self.hc_mult = args.hc_mult
    self.temperature = args.temperature
    self.target_layer_ids = tuple(args.target_layer_ids)
    self.embed = nn.Embedding(args.vocab_size, args.dim)
    self._shared: dict[str, Any] = {}
    base_freqs = precompute_freqs_cis(args.rope_head_dim, args.max_seq_len, 0, args.rope_theta, 1.0, 32, 1)
    comp_freqs = precompute_freqs_cis(
        args.rope_head_dim,
        args.max_seq_len,
        args.original_seq_len,
        args.compress_rope_theta,
        args.rope_factor,
        args.beta_fast,
        args.beta_slow,
    )
    self.base_freqs = base_freqs
    self.comp_freqs = comp_freqs
    self.layers = nn.ModuleList(
        [
            Block(
                i,
                args,
                freqs=(comp_freqs if args.compress_ratios[i] > 0 else base_freqs),
                shared=self._shared,
            )
            for i in range(args.n_layers)
        ]
    )
    self.norm = RMSNorm(args.dim, args.norm_eps)
    self.head = Linear(args.dim, args.vocab_size, quantized_input=False)
    self.engram_hash = NgramHashState(args, tokenizer) if (args.engram_layer_ids and tokenizer is not None) else None
    if args.dspark_target_layer_ids:
      self.target_layer_ids = tuple(args.dspark_target_layer_ids)
    self.mtp = nn.ModuleList()
    if args.dspark_block_size > 0 and args.n_mtp_layers > 0:
      from tests.utils.deepseek_v41.reference.dspark import DSparkBlock  # pylint: disable=import-outside-toplevel

      for s in range(args.n_mtp_layers):
        self.mtp.append(DSparkBlock(args.n_layers + s, args, freqs=base_freqs, shared=self._shared))

  def forward(
      self,
      input_ids: torch.Tensor,
      start_pos: int = 0,
      full_logits: bool = True,
      *,
      return_main_hidden: bool = False,
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Runs text-only forward pass and returns logits (or `(logits, main_hidden)` when requested)."""
    engram_hashes = self.engram_hash(input_ids, start_pos) if self.engram_hash is not None else None
    h = self.embed(input_ids).unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
    pre_mix = make_identity_pre_mix(h, self.hc_mult)
    main_hiddens = []
    for i, layer in enumerate(self.layers):
      if layer.engram is not None and engram_hashes is not None:
        h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :])
      if return_main_hidden and i in self.target_layer_ids:
        main_hiddens.append(h.mean(dim=2))
      h, pre_mix = layer(h, start_pos, pre_mix, None)
    y = self.layers[-1].hc_pre(h, pre_mix)
    logits = self.head(self.norm(y), full_logits=full_logits)
    if return_main_hidden:
      main_hidden = torch.cat(main_hiddens, dim=-1) if main_hiddens else None
      return logits, main_hidden
    return logits

  def forward_spec(
      self,
      input_ids: torch.Tensor,
      main_hidden: torch.Tensor,
      start_pos: int = 0,
      *,
      forced_draft_ids: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Runs DSpark speculative draft stages (`None` on `start_pos == 0`, else `(output_ids, logits, confidence)`)."""
    h, main_x = self.mtp[0].forward_embed(main_hidden, input_ids, self.embed)
    pre_mix = make_identity_pre_mix(h, self.hc_mult)
    for stage in self.mtp:
      h, pre_mix = stage(h, start_pos, pre_mix, main_x)
    if start_pos == 0:
      return None
    return self.mtp[-1].forward_head(h, pre_mix, input_ids, self.head, forced_draft_ids=forced_draft_ids)
