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

"""Clean-room plain-PyTorch DeepSeek-V4.1 vision encoder (ViT + 2D RoPE) and Aligner."""

from __future__ import annotations

import functools
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


@functools.lru_cache(maxsize=64)
def get_vision_cos_sin(
    n_h: int,
    n_w: int,
    dim: int,
    theta: float,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Returns 2D `[row, col]` rotary `(cos, sin)` tables of shape `(n_h * n_w, 1, dim)`."""
  work_dtype = torch.float32 if dtype is None else torch.promote_types(dtype, torch.float32)
  inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=work_dtype) / dim))
  row_pos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
  col_pos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
  angles = (torch.stack([row_pos, col_pos], dim=-1).reshape(-1, 2, 1).to(work_dtype) * inv_freq).flatten(1)
  return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
  """Applies half-split 2D rotary embedding to `x` of shape `(tokens, heads, head_dim)`."""
  orig_dtype = x.dtype
  work_dtype = torch.promote_types(orig_dtype, torch.float32)
  x1, x2 = x.to(work_dtype).chunk(2, dim=-1)
  cos_w = cos.to(work_dtype)
  sin_w = sin.to(work_dtype)
  return torch.cat([x1 * cos_w - x2 * sin_w, x2 * cos_w + x1 * sin_w], dim=-1).to(orig_dtype)


class RMSNorm(nn.Module):
  """Vision RMSNorm with epsilon 1e-6 and float32+ accumulation."""

  def __init__(self, dim: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    work_dtype = torch.promote_types(orig_dtype, torch.float32)
    xw = x.to(work_dtype)
    normed = xw * torch.rsqrt(xw.square().mean(dim=-1, keepdim=True) + self.eps)
    return (self.weight.to(work_dtype) * normed).to(orig_dtype)


class PatchEmbed(nn.Module):
  """Linear projection from `(N, 3, patch_size, patch_size)` RGB patches to `dim`."""

  def __init__(self, patch_size: int, dim: int) -> None:
    super().__init__()
    self.proj = nn.Linear(3 * patch_size * patch_size, dim, bias=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.proj(x.flatten(1))


class Attention(nn.Module):
  """Bidirectional multi-head self-attention with 2D RoPE on queries and keys."""

  def __init__(self, dim: int, n_heads: int) -> None:
    super().__init__()
    self.n_heads = n_heads
    self.head_dim = dim // n_heads
    self.scale = self.head_dim**-0.5
    self.wqkv = nn.Linear(dim, 3 * dim, bias=True)
    self.wo = nn.Linear(dim, dim, bias=True)

  def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies bidirectional self-attention with 2D RoPE."""
    n_tokens, _ = x.shape
    qkv = self.wqkv(x).reshape(n_tokens, 3, self.n_heads, self.head_dim)
    q, k, v = qkv.unbind(dim=1)
    q = apply_rotary(q, cos, sin)
    k = apply_rotary(k, cos, sin)
    q_h = q.transpose(0, 1).unsqueeze(0)
    k_h = k.transpose(0, 1).unsqueeze(0)
    v_h = v.transpose(0, 1).unsqueeze(0)
    out = F.scaled_dot_product_attention(q_h, k_h, v_h, scale=self.scale)
    out = out.squeeze(0).transpose(0, 1).reshape(n_tokens, -1)
    return self.wo(out)


class MLP(nn.Module):
  """SwiGLU feed-forward block with fused `[gate | up]` projection."""

  def __init__(self, dim: int, inter_dim: int) -> None:
    super().__init__()
    self.w1 = nn.Linear(dim, 2 * inter_dim, bias=False)
    self.w2 = nn.Linear(inter_dim, dim, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    gate, up = self.w1(x).chunk(2, dim=-1)
    return self.w2(F.silu(gate) * up)


class Block(nn.Module):
  """Pre-norm ViT transformer block."""

  def __init__(self, dim: int, n_heads: int, inter_dim: int) -> None:
    super().__init__()
    self.norm1 = RMSNorm(dim)
    self.attn = Attention(dim, n_heads)
    self.norm2 = RMSNorm(dim)
    self.mlp = MLP(dim, inter_dim)

  def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x = x + self.attn(self.norm1(x), cos, sin)
    x = x + self.mlp(self.norm2(x))
    return x


class ViT(nn.Module):
  """DeepSeek-V4.1 vision transformer encoder."""

  def __init__(self, args: Any) -> None:
    super().__init__()
    self.rope_theta = float(args.vision_rope_theta)
    self.head_dim = int(args.vision_dim) // int(args.vision_n_heads)
    self.rope_dim = self.head_dim // 2
    self.patch_embed = PatchEmbed(int(args.vision_patch_size), int(args.vision_dim))
    self.blocks = nn.ModuleList(
        [
            Block(int(args.vision_dim), int(args.vision_n_heads), int(args.vision_inter_dim))
            for _ in range(int(args.vision_n_layers))
        ]
    )
    self.norm = RMSNorm(int(args.vision_dim))

  def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
    x = self.patch_embed(patches)
    cos, sin = get_vision_cos_sin(n_h, n_w, self.head_dim // 2, self.rope_theta)
    cos = cos.to(device=x.device)
    sin = sin.to(device=x.device)
    for block in self.blocks:
      x = block(x, cos, sin)
    return self.norm(x)


class Aligner(nn.Module):
  """Spatial `r x r` patch-merging aligner projecting ViT features to LLM dimension."""

  def __init__(self, args: Any) -> None:
    super().__init__()
    r = int(args.vision_downsample_ratio)
    self.downsample_ratio = r
    self.w1 = nn.Linear(int(args.vision_dim) * r * r, int(args.dim), bias=True)
    self.w2 = nn.Linear(int(args.dim), int(args.dim), bias=True)

  def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
    r = self.downsample_ratio
    dim = x.shape[-1]
    grid = x.reshape(n_h, n_w, dim).permute(2, 0, 1).unsqueeze(0)
    pad_h = (-n_h) % r
    pad_w = (-n_w) % r
    if pad_h or pad_w:
      grid = F.pad(grid, (0, pad_w, 0, pad_h))
    unfolded = F.unfold(grid, kernel_size=r, stride=r).squeeze(0).transpose(0, 1)
    return self.w2(F.gelu(self.w1(unfolded)))
