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

"""Clean-room Apache-2.0 plain-PyTorch DSpark (`mtp.*`) reference helpers for DeepSeek-V4.1 tests."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from tests.utils.deepseek_v41.reference.text import (
    Attention,
    Block,
    Linear,
    ModelArgs,
    MoE,
    RMSNorm,
    act_quant,
    apply_rotary_emb,
    fp8_block_size,
    sample,
    scale_dtype,
    scale_fmt,
)


def _maybe_fp8_act(x: torch.Tensor) -> torch.Tensor:
  """Applies simulated FP8 activation QDQ when enabled and not running in float64."""
  if x.dtype != torch.float64 and getattr(act_quant, "enabled", False):
    return act_quant(x.clone(), fp8_block_size, scale_fmt, scale_dtype, True)
  return x


def _apply_partial_rope(x: torch.Tensor, freqs: torch.Tensor, rope_dim: int, *, inverse: bool = False) -> torch.Tensor:
  """Rotates the trailing `rope_dim` channels of `x` without mutating inputs in place."""
  rotated = apply_rotary_emb(x[..., -rope_dim:], freqs, inverse=inverse)
  return torch.cat([x[..., :-rope_dim], rotated], dim=-1)


class _RefDSparkAttention(Attention):
  """Sliding-window-only DSpark attention with per-stage KV ring buffer and bidirectional draft mask."""

  def __init__(self, layer_id: int, args: ModelArgs) -> None:
    dspark_args = dataclasses.replace(
        args, compress_ratios=tuple(args.compress_ratios) + (0,) * max(0, layer_id + 1 - len(args.compress_ratios))
    )
    super().__init__(layer_id, dspark_args)
    if self.compress_ratio != 0:
      raise ValueError(f"DSpark attention requires compress_ratio == 0, got {self.compress_ratio}.")
    self.window_kv_cache: torch.Tensor
    self.register_buffer(
        "window_kv_cache",
        torch.zeros(args.max_batch_size, args.window_size, args.head_dim),
        persistent=False,
    )

  def forward(  # type: ignore[override]  # pylint: disable=arguments-differ
      self,
      x: torch.Tensor,
      start_pos: int,
      main_x: torch.Tensor,
      freqs_cis: torch.Tensor,
  ) -> torch.Tensor:
    """Seeds `window_kv_cache` at `start_pos == 0`, or runs bidirectional draft attention at `start_pos > 0`."""
    bsz, s_main, _ = main_x.shape
    win = self.window_size
    cache = self._buffers["window_kv_cache"]
    assert cache is not None
    if cache.dtype != main_x.dtype or cache.device != main_x.device:
      self._buffers["window_kv_cache"] = cache.to(device=main_x.device, dtype=main_x.dtype)

    main_freqs = freqs_cis[start_pos : start_pos + s_main].to(main_x.device)
    main_kv = _apply_partial_rope(self.kv_norm(self.wkv(main_x)), main_freqs, self.rope_head_dim)
    main_kv = _maybe_fp8_act(main_kv)

    if start_pos == 0:
      if s_main <= win:
        self.window_kv_cache[:bsz, :s_main] = main_kv
      else:
        cutoff = s_main % win
        self.window_kv_cache[:bsz] = torch.roll(main_kv[:, -win:], shifts=cutoff, dims=1)
      return x

    if s_main != 1:
      raise ValueError(f"DSpark decode requires s_main == 1 when start_pos > 0, got {s_main}.")

    _, block_size, _ = x.shape
    draft_freqs = freqs_cis[start_pos + 1 : start_pos + 1 + block_size].to(x.device)

    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).reshape(bsz, block_size, self.n_heads, self.head_dim)
    q = _apply_partial_rope(q, draft_freqs, self.rope_head_dim)

    draft_kv = _apply_partial_rope(self.kv_norm(self.wkv(x)), draft_freqs, self.rope_head_dim)
    draft_kv = _maybe_fp8_act(draft_kv)

    self.window_kv_cache[:bsz, start_pos % win] = main_kv[:, 0]
    kv = torch.cat([self.window_kv_cache[:bsz], draft_kv], dim=1)  # [B, win + block_size, D]

    cache_valid = torch.arange(win, device=x.device) < min(win, start_pos + 1)
    draft_valid = torch.ones(block_size, dtype=torch.bool, device=x.device)
    visible = torch.cat([cache_valid, draft_valid], dim=0).view(1, 1, 1, win + block_size)

    work_dtype = torch.promote_types(x.dtype, torch.float32)
    qf = q.to(work_dtype)
    kf = kv.to(work_dtype)
    scores = torch.einsum("bshd,btd->bhst", qf, kf) * self.softmax_scale
    scores = scores.masked_fill(~visible, float("-inf"))
    sink = self.attn_sink.to(work_dtype).view(1, self.n_heads, 1, 1).expand(bsz, self.n_heads, block_size, 1)
    probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
    out = torch.einsum("bhst,btd->bshd", probs, kf).to(x.dtype)

    out = _apply_partial_rope(out, draft_freqs, self.rope_head_dim, inverse=True)
    grouped = _maybe_fp8_act(out.reshape(bsz, block_size, self.n_groups, -1))
    wo_a = self.wo_a.weight.reshape(self.n_groups, self.o_lora_rank, -1)
    projected = (
        torch.einsum("bsgd,grd->bsgr", grouped.to(work_dtype), wo_a.to(work_dtype))
        .reshape(bsz, block_size, -1)
        .to(x.dtype)
    )
    return self.wo_b(projected)


class _RefDSparkMarkovHead(nn.Module):
  """Low-rank sequential Markov logit-bias head."""

  def __init__(self, vocab_size: int, markov_rank: int) -> None:
    super().__init__()
    self.embed = nn.Embedding(vocab_size, markov_rank)
    self.head = Linear(markov_rank, vocab_size, quantized_input=False)

  def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(logits_bias [B, V] fp32+, markov_embed [B, R])`."""
    embed = self.embed(token_ids)
    work_dtype = torch.promote_types(embed.dtype, torch.float32)
    logits = F.linear(embed.to(work_dtype), self.head.weight.to(work_dtype))  # pylint: disable=not-callable
    return logits, embed


class _RefDSparkConfidenceHead(nn.Module):
  """FP32 confidence projection consuming pre-norm hidden states concatenated with Markov embeddings."""

  def __init__(self, input_dim: int) -> None:
    super().__init__()
    self.proj = Linear(input_dim, 1, quantized_input=False)

  def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
    """Computes `[B, block_size]` confidence scores in float32+ precision."""
    work_dtype = torch.promote_types(hidden.dtype, torch.float32)
    combined = torch.cat([hidden, markov_embed], dim=-1).to(work_dtype)
    return F.linear(combined, self.proj.weight.to(work_dtype)).squeeze(-1)  # pylint: disable=not-callable


class _RefDSparkBlock(Block):
  """One DSpark stage under `mtp.{0..n_mtp_layers-1}`."""

  def __init__(
      self,
      layer_id: int,
      args: ModelArgs,
      *,
      freqs: torch.Tensor,
      shared: dict[str, Any],
  ) -> None:
    dspark_experts = args.dspark_n_routed_experts or args.n_routed_experts
    dspark_topk = args.dspark_n_activated_experts or args.n_activated_experts
    stage_args = dataclasses.replace(
        args,
        n_routed_experts=dspark_experts,
        n_activated_experts=dspark_topk,
        engram_layer_ids=(),
        compress_ratios=tuple(args.compress_ratios) + (0,) * max(0, layer_id + 1 - len(args.compress_ratios)),
    )
    super().__init__(layer_id, stage_args, freqs=freqs, shared=shared)
    self.attn = _RefDSparkAttention(layer_id, stage_args)
    self.ffn = MoE(stage_args)
    stage_id = layer_id - args.n_layers
    self.stage_id = stage_id
    self.block_size = args.dspark_block_size
    self.noise_token_id = args.dspark_noise_token_id
    self.temperature = args.temperature
    if stage_id == 0:
      if not args.dspark_target_layer_ids:
        raise ValueError("DSpark requires non-empty dspark_target_layer_ids.")
      self.main_proj = Linear(args.dim * len(args.dspark_target_layer_ids), args.dim, quantized_input=True)
      self.main_norm = RMSNorm(args.dim, args.norm_eps)
    if stage_id == args.n_mtp_layers - 1:
      self.norm = RMSNorm(args.dim, args.norm_eps)
      self.markov_head = _RefDSparkMarkovHead(args.vocab_size, args.dspark_markov_rank)
      self.confidence_head = _RefDSparkConfidenceHead(args.dim + args.dspark_markov_rank)

  def forward_embed(
      self,
      main_hidden: torch.Tensor,
      input_ids: torch.Tensor,
      embed_layer: nn.Embedding,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Projects `main_hidden` and builds the `[B, block_size, hc, D]` draft canvas."""
    main_x = self.main_norm(self.main_proj(main_hidden))
    draft_ids = input_ids.new_full((input_ids.size(0), self.block_size), self.noise_token_id)
    draft_ids[:, 0] = input_ids
    x = embed_layer(draft_ids).unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
    return x, main_x

  def forward(  # type: ignore[override]  # pylint: disable=arguments-renamed
      self,
      h: torch.Tensor,
      start_pos: int,
      pre_mix: torch.Tensor,
      main_x: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeds KV cache at `start_pos == 0`, or runs full DSpark mHC + attention + text-only MoE."""
    if start_pos == 0:
      self.attn(h, start_pos, main_x, self._freqs_cis)
      return h, pre_mix
    work_dtype = torch.promote_types(h.dtype, torch.float32)
    attn_pre, attn_post, attn_comb = self._hc_mixes(h, "hc_attn")
    x = self.attn(self.attn_norm(self.hc_pre(h, pre_mix)), start_pos, main_x, self._freqs_cis)
    h = (
        attn_post.unsqueeze(-1) * x.to(work_dtype).unsqueeze(2)
        + torch.einsum("bsjk,bsjd->bskd", attn_comb, h.to(work_dtype))
    ).to(h.dtype)
    ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h, "hc_ffn")
    x = self.ffn(self.ffn_norm(self.hc_pre(h, attn_pre)), image_mask=None)
    h = (
        ffn_post.unsqueeze(-1) * x.to(work_dtype).unsqueeze(2)
        + torch.einsum("bsjk,bsjd->bskd", ffn_comb, h.to(work_dtype))
    ).to(h.dtype)
    return h, ffn_pre

  def forward_head(
      self,
      h: torch.Tensor,
      pre_mix: torch.Tensor,
      input_ids: torch.Tensor,
      lm_head: Linear,
      *,
      forced_draft_ids: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Applies tied LM head, sequential Markov head, and pre-norm confidence head."""
    x = self.hc_pre(h, pre_mix)  # pre-norm hidden state consumed by confidence_head
    x_norm = self.norm(x)
    work_dtype = torch.promote_types(x_norm.dtype, torch.float32)
    logits = F.linear(x_norm.to(work_dtype), lm_head.weight.to(work_dtype)).clone()  # pylint: disable=not-callable
    bsz = input_ids.size(0)
    output_ids = input_ids.new_empty((bsz, self.block_size + 1))
    output_ids[:, 0] = input_ids
    markov_embeds = []
    for i in range(self.block_size):
      logits_bias, markov_embed = self.markov_head(output_ids[:, i])
      logits[:, i] = logits[:, i] + logits_bias
      markov_embeds.append(markov_embed)
      if forced_draft_ids is not None:
        output_ids[:, i + 1] = forced_draft_ids[:, i]
      else:
        output_ids[:, i + 1] = sample(logits[:, i], self.temperature)
    markov_embed_all = torch.stack(markov_embeds, dim=1)
    confidence = self.confidence_head(x, markov_embed_all)
    return output_ids, logits, confidence


DSparkAttention = _RefDSparkAttention
DSparkMarkovHead = _RefDSparkMarkovHead
DSparkConfidenceHead = _RefDSparkConfidenceHead
DSparkBlock = _RefDSparkBlock
