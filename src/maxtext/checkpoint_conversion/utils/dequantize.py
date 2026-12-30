# Copyright 2026 Google LLC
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

"""Standalone block-wise weight dequantization helpers for checkpoint conversion."""

import jax.numpy as jnp
import numpy as np

# GLM-5.1 / GLM-5.2 FP8 checkpoints (`weight_block_size = [128, 128]`): FP8 E4M3 weights with a float32
# `weight_scale_inv` per 128 x 128 block; trailing blocks may be partial (e.g. `[576, 6144]` -> `[5, 48]`).
FP8_SCALE_INV_BLOCK_SIZE = (128, 128)
_FP8_DEQUANT_TILE_ELEMS = 1 << 20
FP8_SCALE_INV_DTYPES = (
    np.dtype(np.float16),
    np.dtype(jnp.bfloat16),
    np.dtype(np.float32),
    np.dtype(np.float64),
)


def dequantize_fp8_scale_inv(weight, scale_inv, block_size=FP8_SCALE_INV_BLOCK_SIZE) -> np.ndarray:
  """Multiplies FP8 `weight` [..., out, in] by float `scale_inv` [..., ceil(out/bh), ceil(in/bw)] in float32."""
  w_raw, s_raw = np.asarray(weight), np.asarray(scale_inv)
  if w_raw.dtype != np.dtype(jnp.float8_e4m3fn):
    raise ValueError(f"Expected float8_e4m3fn weight, got {w_raw.dtype}.")
  if s_raw.dtype not in FP8_SCALE_INV_DTYPES:
    raise ValueError(
        f"Expected floating-point weight_scale_inv (float16, bfloat16, float32, or float64), got {s_raw.dtype}."
    )
  if w_raw.ndim < 2:
    raise ValueError(f"Expected weight with at least 2 dimensions, got shape {tuple(w_raw.shape)}.")
  if not isinstance(block_size, (tuple, list)) or len(block_size) != 2:
    raise ValueError(f"block_size must be a 2-tuple of positive integers, got {block_size!r}.")
  block_rows, block_cols = block_size
  if any(isinstance(b, bool) or not isinstance(b, (int, np.integer)) or b <= 0 for b in (block_rows, block_cols)):
    raise ValueError(f"block_size must contain positive integers, got {block_size!r}.")
  block_rows, block_cols = int(block_rows), int(block_cols)
  rows, cols = w_raw.shape[-2:]
  n_block_rows, n_block_cols = -(-rows // block_rows), -(-cols // block_cols)
  expected = tuple(w_raw.shape[:-2]) + (n_block_rows, n_block_cols)
  if tuple(s_raw.shape) != expected:
    raise ValueError(
        f"weight_scale_inv shape {tuple(s_raw.shape)} does not match weight shape {tuple(w_raw.shape)} with "
        f"{block_rows}x{block_cols} blocks (expected {expected})."
    )
  if w_raw.size == 0:
    return np.empty(w_raw.shape, dtype=np.float32)
  w = np.ascontiguousarray(w_raw, dtype=np.float32)
  s = np.ascontiguousarray(s_raw, dtype=np.float32)
  if rows % block_rows == 0 and cols % block_cols == 0:
    leading = w.shape[:-2]
    blocks = w.reshape(*leading, n_block_rows, block_rows, n_block_cols, block_cols)
    blocks *= s.reshape(*leading, n_block_rows, 1, n_block_cols, 1)
    return w
  # Scale partial trailing blocks in bounded tiles so padded rows/cols and full expanded scales are never allocated.
  tile_elems = _FP8_DEQUANT_TILE_ELEMS
  lead_size = int(np.prod(w.shape[:-2], dtype=np.int64))
  c_step = max(1, min(cols, tile_elems // max(1, lead_size)))
  r_step = max(1, min(rows, tile_elems // max(1, lead_size * c_step)))
  for r0 in range(0, rows, r_step):
    r1 = min(r0 + r_step, rows)
    br0, br1 = r0 // block_rows, (r1 - 1) // block_rows + 1
    r_idx = (np.arange(r0, r1) // block_rows) - br0
    for c0 in range(0, cols, c_step):
      c1 = min(c0 + c_step, cols)
      bc0, bc1 = c0 // block_cols, (c1 - 1) // block_cols + 1
      c_idx = (np.arange(c0, c1) // block_cols) - bc0
      s_tile = np.take(np.take(s[..., br0:br1, bc0:bc1], r_idx, axis=-2), c_idx, axis=-1)
      w[..., r0:r1, c0:c1] *= s_tile
  return w
