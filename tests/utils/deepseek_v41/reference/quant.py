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

"""Clean-room plain-PyTorch block-wise FP8/FP4 activation quantize-dequantize helpers."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib

import torch

activation_quant: bool = False


def _pow2_ceil(values: torch.Tensor) -> torch.Tensor:
  """Computes `2 ** ceil(log2(values))` for positive finite float32 tensors."""
  mantissa, exp = torch.frexp(values)
  return torch.ldexp(torch.ones_like(values), torch.where(mantissa > 0.5, exp, exp - 1))


def _round_e2m1(values: torch.Tensor) -> torch.Tensor:
  """Rounds finite values to nearest-even on the symmetric FP4 E2M1 grid `[-6, 6]`."""
  mag = values.abs()
  rounded = torch.zeros_like(mag)
  for midpoint, level, tie_up in (
      (0.25, 0.5, False),
      (0.75, 1.0, True),
      (1.25, 1.5, False),
      (1.75, 2.0, True),
      (2.5, 3.0, False),
      (3.5, 4.0, True),
      (5.0, 6.0, False),
  ):
    rounded = torch.where((mag >= midpoint) if tie_up else (mag > midpoint), level, rounded)
  return torch.where(values < 0, -rounded, rounded)


def act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    scale_fmt: str | None = "ue8m0",
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
) -> torch.Tensor:
  """Block-wise FP8 E4M3 activation quantize-dequantize (no-op when disabled)."""
  del scale_dtype
  if not inplace:
    raise NotImplementedError("Non-inplace act_quant is unused by the plain-PyTorch reference.")
  if not activation_quant:
    return x
  if x.size(-1) % block_size != 0:
    raise ValueError(f"Last dim {x.size(-1)} must be divisible by block_size={block_size}.")
  grouped = x.float().unflatten(-1, (-1, block_size))
  raw_scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) * (1.0 / 448.0)
  scale = _pow2_ceil(raw_scale) if scale_fmt is not None else raw_scale
  deq = (grouped / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
  out = deq.flatten(-2).to(x.dtype)
  if x.requires_grad:
    return out
  x.copy_(out)
  return x


act_quant.enabled = False  # type: ignore[attr-defined]


def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    inplace: bool = False,
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
) -> torch.Tensor:
  """Block-wise FP4 E2M1 activation quantize-dequantize (no-op when disabled)."""
  if not inplace:
    raise NotImplementedError("Non-inplace fp4_act_quant is unused by the plain-PyTorch reference.")
  if not activation_quant:
    return x
  if scale_dtype not in (torch.float8_e8m0fnu, torch.float8_e4m3fn):
    raise ValueError(f"Unsupported FP4 scale_dtype: {scale_dtype}")
  if x.size(-1) % block_size != 0:
    raise ValueError(f"Last dim {x.size(-1)} must be divisible by block_size={block_size}.")
  grouped = x.float().unflatten(-1, (-1, block_size))
  amax = grouped.abs().amax(dim=-1, keepdim=True)
  if scale_dtype == torch.float8_e4m3fn:
    scale = (amax.clamp_min(6.0 * 2.0**-9) / 6.0).clamp_max(448.0).to(torch.float8_e4m3fn).float()
  else:
    scale = _pow2_ceil(amax.clamp_min(6.0 * 2.0**-126) * (1.0 / 6.0))
  deq = _round_e2m1((grouped / scale).clamp(-6.0, 6.0)) * scale
  out = deq.flatten(-2).to(x.dtype)
  if x.requires_grad:
    return out
  x.copy_(out)
  return x


@contextlib.contextmanager
def set_activation_quant(enabled: bool = True) -> Iterator[None]:
  """Temporarily enables or disables FP8/FP4 activation QDQ round trips."""
  global activation_quant  # pylint: disable=global-statement
  prev = activation_quant
  activation_quant = enabled
  act_quant.enabled = enabled  # type: ignore[attr-defined]
  try:
    yield
  finally:
    activation_quant = prev
    act_quant.enabled = prev  # type: ignore[attr-defined]
