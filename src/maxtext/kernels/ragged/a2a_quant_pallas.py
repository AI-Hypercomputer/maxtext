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

"""Fused rank-2 Mosaic TPU Pallas kernels for MoE EP ragged_all_to_all FP8 quantization.

Provides single-HBM-pass quantize and dequantize over `(R, H)` rows for `rowwise`,
`block,<k>`, and `fixed,<bound>` scaling, with two dynamic scale layouts:

- Unpacked (`pack_scales=False`): `qvalue: qtype[R, H]` and
  `scale_pad: f32[R, align_to(nb, 128)]`, with trailing unused lanes `[nb:]` zeroed.
- Packed (`pack_scales=True`): `packed: u8[R, H + 4 * align_to(nb, 128)]`, where
  bitcast `qvalue` bytes occupy `[0:H]` and byte plane `p in 0..3` of little-endian
  IEEE-754 `f32` scales for scale group `g` (128 scales per group) occupies
  `[H + g * 512 + p * 128 : H + g * 512 + (p + 1) * 128]`, with unused trailing
  scale lanes zeroed.
"""

from __future__ import annotations

import functools
import math
import re
from typing import Callable, Literal, overload

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

_LANES = 128
_SUBLANE_ALIGN = 32
# 4 * tiny TPU FTZ margin vs Qwix's `tiny` floor so subnormal scales flush to zero under TPU FTZ (avoiding 1/0 -> inf/NaN).
SCALE_FLOOR_F32 = 4.0 * float(np.finfo(np.float32).tiny)
_SUPPORTED_IN_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))
_SUPPORTED_QTYPES = (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2))
# Leaves 4 MiB headroom inside default scoped VMEM (16 MiB on TPU v4/v5e/v5p, 32 MiB on v6e/v7x+).
_V5_VMEM_BUDGET_BYTES = 12 * 1024 * 1024
_DEFAULT_VMEM_BUDGET_BYTES = 28 * 1024 * 1024
_MAX_BLOCK_ROWS = 2048
_MAX_UNROLL_ROW_TILES = 16
_SUPPORTED_LANE_MODES = ("sum_mask", "max_mask", "slice")
_TPU_GEN_RE = re.compile(r"\btpu[\s_-]*v?(\d+)", re.IGNORECASE)


def _align_to(n: int, align: int) -> int:
  return ((n + align - 1) // align) * align


def scale_padded_cols(num_blocks: int) -> int:
  """Returns `num_blocks` rounded up to a full 128-lane TPU scale tile."""
  return _align_to(num_blocks, _LANES)


def packed_row_width(features: int, num_blocks: int) -> int:
  """Returns the byte width of one packed `u8` row (`qvalue` + byte-plane `f32` scales)."""
  return features + 4 * scale_padded_cols(num_blocks)


def tpu_generation_from_device_kind(device_kind: str) -> int | None:
  """Parses the integer TPU generation from a JAX `device_kind` string, or `None` if unrecognized."""
  if not device_kind:
    return None
  match = _TPU_GEN_RE.search(device_kind)
  return int(match.group(1)) if match else None


def _manual_axis_type(x: jax.Array | jax.ShapeDtypeStruct):
  if isinstance(x, jax.ShapeDtypeStruct):
    return getattr(x, "manual_axis_type", None)
  return getattr(jax.typeof(x), "manual_axis_type", None)


def _merge_manual_axis_type(a, b):
  """Merges manual axis types `a` and `b`, raising on pairwise axis or `unreduced_kind` overlap."""
  if a is None:
    return b
  if b is None:
    return a
  varying = a.varying | b.varying
  reduced = a.reduced | b.reduced
  unreduced = a.unreduced | b.unreduced
  overlap = (varying & reduced) | (varying & unreduced) | (reduced & unreduced)
  if overlap:
    raise ValueError(
        f"Cannot merge manual axis types {a!r} and {b!r}: "
        f"axes {sorted(overlap, key=repr)} overlap across varying/reduced/unreduced."
    )
  a_kind = getattr(a, "unreduced_kind", None) if a.unreduced else None
  b_kind = getattr(b, "unreduced_kind", None) if b.unreduced else None
  if a_kind is not None and b_kind is not None and a_kind != b_kind:
    raise ValueError(
        f"Cannot merge manual axis types {a!r} and {b!r}: conflicting unreduced_kind ({a_kind!r} vs {b_kind!r})."
    )
  unreduced_kind = a_kind if a_kind is not None else b_kind
  if (
      varying == a.varying
      and reduced == a.reduced
      and unreduced == a.unreduced
      and unreduced_kind == getattr(a, "unreduced_kind", None)
  ):
    return a
  if hasattr(a, "unreduced_kind"):
    return a.update(varying=varying, reduced=reduced, unreduced=unreduced, unreduced_kind=unreduced_kind)
  return a.update(varying=varying, reduced=reduced, unreduced=unreduced)


def default_vmem_budget_bytes(tpu_generation: int | None = None) -> int:
  """Returns the default scoped VMEM tile budget for `tpu_generation` (auto-detected if `None`)."""
  if tpu_generation is None:
    try:
      tpu_generation = int(pltpu.get_tpu_info().generation)
    except (RuntimeError, ValueError, AttributeError):
      return _DEFAULT_VMEM_BUDGET_BYTES
  return _V5_VMEM_BUDGET_BYTES if tpu_generation <= 5 else _DEFAULT_VMEM_BUDGET_BYTES


def _validate_scale_dtype(scale_dtype: jax.typing.DTypeLike) -> None:
  if jnp.dtype(scale_dtype) != jnp.dtype(jnp.float32):
    raise NotImplementedError(f"Unsupported scale_dtype={scale_dtype!r}; only float32 is currently supported.")


def fixed_scale_f32(bound: float, qmax: float) -> float:
  """Returns the positive static `float32` scale `bound / qmax`, clamped to `1.0` at underflow."""
  f32_max = float(np.finfo(np.float32).max)
  if not math.isfinite(bound) or bound <= 0 or bound > f32_max:
    raise ValueError(f"bound must be positive and float32-finite, got {bound!r}.")
  if not math.isfinite(qmax) or qmax <= 0:
    raise ValueError(f"qmax must be positive and finite, got {qmax!r}.")
  fixed_scale = float(np.float32(bound) / np.float32(qmax))
  if fixed_scale <= SCALE_FLOOR_F32:
    return 1.0
  return fixed_scale


def can_use_pallas_a2a_quant(
    x: jax.Array | jax.ShapeDtypeStruct,
    qtype: jax.typing.DTypeLike,
    scaling: str,
    *,
    block_size: int | None = None,
    bound: float | None = None,
    is_tpu: bool | None = None,
    vmem_budget_bytes: int | None = None,
    tpu_generation: int | None = None,
) -> bool:
  """Returns whether `x` and the requested quantization mode satisfy the Pallas kernel contract."""
  if is_tpu is None:
    is_tpu = bool(jax.devices() and jax.devices()[0].platform == "tpu")
  if not is_tpu:
    return False
  if x.ndim != 2:
    return False
  vma = _manual_axis_type(x)
  if vma is not None and getattr(vma, "unreduced", None):
    return False
  rows, features = x.shape
  if rows <= 0 or features <= 0 or rows % _SUBLANE_ALIGN != 0 or features % _LANES != 0:
    return False
  if jnp.dtype(x.dtype) not in _SUPPORTED_IN_DTYPES or jnp.dtype(qtype) not in _SUPPORTED_QTYPES:
    return False
  if scaling == "rowwise":
    scale_cols = _LANES
  elif scaling == "block":
    if block_size is None or block_size <= 0 or block_size % _LANES != 0 or features % block_size != 0:
      return False
    scale_cols = scale_padded_cols(features // block_size)
  elif scaling == "fixed":
    f32_max = float(np.finfo(np.float32).max)
    if bound is None or not math.isfinite(bound) or bound <= 0 or bound > f32_max:
      return False
    scale_cols = 0
  else:
    return False
  budget = default_vmem_budget_bytes(tpu_generation) if vmem_budget_bytes is None else vmem_budget_bytes
  if budget <= 0:
    return False
  bytes_per_row = 2 * (features * jnp.dtype(x.dtype).itemsize + features + 4 * scale_cols)
  return _SUBLANE_ALIGN * bytes_per_row <= budget


def _select_block_rows(
    rows: int,
    features: int,
    in_itemsize: int,
    scale_cols: int,
    *,
    requested_br: int | None = None,
    budget_bytes: int | None = None,
) -> int:
  """Selects a sublane-aligned row tile height `br` that divides `rows` and fits `budget_bytes`.

  If `requested_br` is provided, it overrides a positive `budget_bytes` (`budget_bytes <= 0` is still rejected).
  """
  if budget_bytes is not None and budget_bytes <= 0:
    raise ValueError(f"vmem_budget_bytes must be positive, got {budget_bytes}.")
  if requested_br is not None:
    if requested_br <= 0 or requested_br % _SUBLANE_ALIGN != 0:
      raise ValueError(f"br must be a positive multiple of {_SUBLANE_ALIGN}, got {requested_br}.")
    eff = min(requested_br, rows)
    if rows % eff != 0:
      raise ValueError(f"rows ({rows}) must be divisible by br ({eff}).")
    return eff
  budget = default_vmem_budget_bytes() if budget_bytes is None else budget_bytes
  if budget <= 0:
    raise ValueError(f"vmem_budget_bytes must be positive, got {budget}.")
  # Double-buffered input + output tiles (packed and unpacked have identical scale byte count).
  bytes_per_row = 2 * (features * in_itemsize + features + 4 * scale_cols)
  min_tile_bytes = _SUBLANE_ALIGN * bytes_per_row
  if min_tile_bytes > budget:
    raise ValueError(
        f"Row width features={features} requires at least {min_tile_bytes} B for a {_SUBLANE_ALIGN}-row "
        f"double-buffered tile, exceeding the {budget} B scoped VMEM budget."
    )
  max_br = (budget // bytes_per_row // _SUBLANE_ALIGN) * _SUBLANE_ALIGN
  target = min(_MAX_BLOCK_ROWS, max_br, rows)
  cand = target
  while cand >= _SUBLANE_ALIGN:
    if rows % cand == 0:
      return cand
    cand -= _SUBLANE_ALIGN
  return _SUBLANE_ALIGN


def _select_sublane_rows(sr: int, br_eff: int) -> int:
  if sr <= 0 or sr % _SUBLANE_ALIGN != 0:
    raise ValueError(f"sr must be a positive multiple of {_SUBLANE_ALIGN}, got {sr}.")
  return math.gcd(sr, br_eff)


def _select_col_chunk(width: int) -> int:
  """Returns the largest power-of-two chunk in {1024, 512, 256, 128} dividing `width`."""
  for cw in (1024, 512, 256, _LANES):
    if width % cw == 0:
      return cw
  return _LANES


def _for_row_tiles(br: int, sr: int, body_fn: Callable[[pl.Slice], None]) -> None:
  """Iterates over `sr`-row slices of a `br`-row tile, unrolling small counts."""
  num_row_tiles = br // sr
  if num_row_tiles <= _MAX_UNROLL_ROW_TILES:
    for ri in range(num_row_tiles):
      body_fn(pl.ds(ri * sr, sr))
  else:

    def _loop(ri, _):
      body_fn(pl.ds(pl.multiple_of(ri * sr, sr), sr))

    lax.fori_loop(0, num_row_tiles, _loop, None)


def _extract_lane(s_tile: jax.Array, lane_idx: int, lane_ids: jax.Array | None, mode: str) -> jax.Array:
  """Extracts a single broadcastable `[sr, 1]` scale lane from a `[sr, 128]` scale tile."""
  if mode == "slice":
    return s_tile[:, lane_idx : lane_idx + 1]
  if mode == "sum_mask":
    assert lane_ids is not None
    return jnp.sum(
        jnp.where(lane_ids == jnp.int32(lane_idx), s_tile, jnp.float32(0.0)),
        axis=-1,
        keepdims=True,
    )
  if mode == "max_mask":
    assert lane_ids is not None
    return jnp.max(
        jnp.where(lane_ids == jnp.int32(lane_idx), s_tile, jnp.float32(0.0)),
        axis=-1,
        keepdims=True,
    )
  raise ValueError(f"Unknown lane_mode={mode!r}; expected one of {_SUPPORTED_LANE_MODES}.")


def _compute_safe_scale(
    amax: jax.Array,
    qmax: float,
    *,
    use_recip: bool,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """Computes `(is_tiny, safe_scale, inv_scale)` from a dynamic block `amax` with FTZ-safe clamping."""
  scale = amax / jnp.float32(qmax)
  is_tiny = scale <= jnp.float32(SCALE_FLOOR_F32)
  safe_scale = jnp.where(is_tiny, jnp.float32(1.0), scale)
  inv_scale = jnp.where(is_tiny, jnp.float32(0.0), jnp.float32(1.0) / safe_scale) if use_recip else None
  return is_tiny, safe_scale, inv_scale


def _scale_block_f32(
    v_f32: jax.Array,
    qmax: float,
    is_tiny: jax.Array,
    safe_scale: jax.Array,
    inv_scale: jax.Array | None,
) -> jax.Array:
  """Scales and clips `v_f32` into `[-qmax, qmax]` (`float32`, unrounded)."""
  qmax_f32 = jnp.float32(qmax)
  if inv_scale is not None:
    return jnp.clip(v_f32 * inv_scale, -qmax_f32, qmax_f32)
  return jnp.where(
      is_tiny,
      jnp.float32(0.0),
      jnp.clip(v_f32 / safe_scale, -qmax_f32, qmax_f32),
  )


def _quantize_block_f32(
    v: jax.Array,
    qmax: float,
    qtype: jnp.dtype,
    use_recip: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Dynamically quantizes an `f32` block along its last axis with zero/tiny-row scale clamping."""
  amax = jnp.max(jnp.abs(v), axis=-1, keepdims=True)
  is_tiny, safe_scale, inv_scale = _compute_safe_scale(amax, qmax, use_recip=use_recip)
  q = _scale_block_f32(v, qmax, is_tiny, safe_scale, inv_scale).astype(qtype)
  return q, safe_scale


def _store_scale_tile_packed(packed_ref, r_sl, base_col: int, s_tile: jax.Array) -> None:
  s_u32 = lax.bitcast_convert_type(s_tile, jnp.uint32)
  mask = jnp.uint32(0xFF)
  packed_ref[r_sl, pl.ds(base_col, _LANES)] = (s_u32 & mask).astype(jnp.uint8)
  packed_ref[r_sl, pl.ds(base_col + _LANES, _LANES)] = ((s_u32 >> jnp.uint32(8)) & mask).astype(jnp.uint8)
  packed_ref[r_sl, pl.ds(base_col + 2 * _LANES, _LANES)] = ((s_u32 >> jnp.uint32(16)) & mask).astype(jnp.uint8)
  packed_ref[r_sl, pl.ds(base_col + 3 * _LANES, _LANES)] = ((s_u32 >> jnp.uint32(24)) & mask).astype(jnp.uint8)


def _load_scale_tile_packed(packed_ref, r_sl, base_col: int) -> jax.Array:
  b0 = packed_ref[r_sl, pl.ds(base_col, _LANES)].astype(jnp.uint32)
  b1 = packed_ref[r_sl, pl.ds(base_col + _LANES, _LANES)].astype(jnp.uint32)
  b2 = packed_ref[r_sl, pl.ds(base_col + 2 * _LANES, _LANES)].astype(jnp.uint32)
  b3 = packed_ref[r_sl, pl.ds(base_col + 3 * _LANES, _LANES)].astype(jnp.uint32)
  s_u32 = b0 | (b1 << jnp.uint32(8)) | (b2 << jnp.uint32(16)) | (b3 << jnp.uint32(24))
  return lax.bitcast_convert_type(s_u32, jnp.float32)


def _quantize_kernel(
    x_ref,
    *out_refs,
    features: int,
    block_size: int,
    qtype: jnp.dtype,
    qmax: float,
    br: int,
    sr: int,
    pack_scales: bool,
    fixed_scale: float | None,
    use_recip: bool,
) -> None:
  """Pallas kernel body for fused rank-2 FP8 quantization and optional uint8 scale packing."""
  qmin_f32 = jnp.float32(-qmax)
  qmax_f32 = jnp.float32(qmax)

  if fixed_scale is not None:
    (q_ref,) = out_refs
    cw = _select_col_chunk(features)
    scale_f32 = jnp.float32(fixed_scale)

    def _fixed_row_body(r_sl: pl.Slice) -> None:
      for c0 in range(0, features, cw):
        c_sl = pl.ds(c0, cw)
        v = x_ref[r_sl, c_sl].astype(jnp.float32)
        q_ref[r_sl, c_sl] = jnp.clip(v / scale_f32, qmin_f32, qmax_f32).astype(qtype)

    _for_row_tiles(br, sr, _fixed_row_body)
    return

  if pack_scales:
    (packed_ref,) = out_refs
    q_ref = packed_ref
    s_ref = None
  else:
    q_ref, s_ref = out_refs

  num_blocks = features // block_size
  num_groups = scale_padded_cols(num_blocks) // _LANES
  cw = _select_col_chunk(block_size)

  def _store_q(r_sl, c_sl, q):
    if pack_scales:
      q_ref[r_sl, c_sl] = lax.bitcast_convert_type(q, jnp.uint8)
    else:
      q_ref[r_sl, c_sl] = q

  def _row_body(r_sl: pl.Slice) -> None:
    for g in range(num_groups):
      g_start = g * _LANES
      g_count = min(_LANES, num_blocks - g_start)
      scales_list: list[jax.Array] = []
      for lane in range(g_count):
        col0 = (g_start + lane) * block_size
        if block_size <= 512:
          c_sl = pl.ds(col0, block_size)
          v = x_ref[r_sl, c_sl].astype(jnp.float32)
          q, safe_scale = _quantize_block_f32(v, qmax, qtype, use_recip=use_recip)
          _store_q(r_sl, c_sl, q)
        else:
          amax = jnp.zeros((sr, 1), jnp.float32)
          for c0 in range(0, block_size, cw):
            c_sl = pl.ds(col0 + c0, cw)
            v = x_ref[r_sl, c_sl].astype(jnp.float32)
            amax = jnp.maximum(amax, jnp.max(jnp.abs(v), axis=-1, keepdims=True))
          is_tiny, safe_scale, inv_scale = _compute_safe_scale(amax, qmax, use_recip=use_recip)
          for c0 in range(0, block_size, cw):
            c_sl = pl.ds(col0 + c0, cw)
            v = x_ref[r_sl, c_sl].astype(jnp.float32)
            q = _scale_block_f32(v, qmax, is_tiny, safe_scale, inv_scale).astype(qtype)
            _store_q(r_sl, c_sl, q)
        scales_list.append(safe_scale)
      if g_count < _LANES:
        scales_list.append(jnp.zeros((sr, _LANES - g_count), jnp.float32))
      s_tile = jnp.concatenate(scales_list, axis=-1)
      if pack_scales:
        _store_scale_tile_packed(q_ref, r_sl, features + g * 512, s_tile)
      else:
        assert s_ref is not None
        s_ref[r_sl, pl.ds(g * _LANES, _LANES)] = s_tile

  _for_row_tiles(br, sr, _row_body)


def _dequantize_kernel(
    *refs,
    features: int,
    block_size: int,
    qtype: jnp.dtype,
    out_dtype: jnp.dtype,
    br: int,
    sr: int,
    pack_scales: bool,
    fixed_scale: float | None,
    lane_mode: str,
) -> None:
  """Pallas kernel body for fused rank-2 FP8 dequantization and optional uint8 scale unpacking."""
  if fixed_scale is not None:
    q_ref, y_ref = refs
    cw = _select_col_chunk(features)
    scale_f32 = jnp.float32(fixed_scale)

    def _fixed_row_body(r_sl: pl.Slice) -> None:
      for c0 in range(0, features, cw):
        c_sl = pl.ds(c0, cw)
        y_ref[r_sl, c_sl] = (q_ref[r_sl, c_sl].astype(jnp.float32) * scale_f32).astype(out_dtype)

    _for_row_tiles(br, sr, _fixed_row_body)
    return

  if pack_scales:
    packed_ref, y_ref = refs
    q_ref = packed_ref
    s_ref = None
  else:
    q_ref, s_ref, y_ref = refs

  num_blocks = features // block_size
  num_groups = scale_padded_cols(num_blocks) // _LANES
  lane_ids = None if lane_mode == "slice" else lax.broadcasted_iota(jnp.int32, (sr, _LANES), 1)
  cw = _select_col_chunk(block_size)

  def _load_q(r_sl, c_sl):
    raw = q_ref[r_sl, c_sl]
    if pack_scales:
      return lax.bitcast_convert_type(raw, qtype)
    return raw

  def _row_body(r_sl: pl.Slice) -> None:
    for g in range(num_groups):
      g_start = g * _LANES
      g_count = min(_LANES, num_blocks - g_start)
      if pack_scales:
        s_tile = _load_scale_tile_packed(q_ref, r_sl, features + g * 512)
      else:
        assert s_ref is not None
        s_tile = s_ref[r_sl, pl.ds(g * _LANES, _LANES)]
      for lane in range(g_count):
        col0 = (g_start + lane) * block_size
        s_lane = _extract_lane(s_tile, lane, lane_ids, lane_mode)
        for c0 in range(0, block_size, cw):
          c_sl = pl.ds(col0 + c0, cw)
          y_ref[r_sl, c_sl] = (_load_q(r_sl, c_sl).astype(jnp.float32) * s_lane).astype(out_dtype)

  _for_row_tiles(br, sr, _row_body)


@overload
def pallas_a2a_quantize(
    x: jax.Array,
    qtype: jax.typing.DTypeLike,
    *,
    block_size: int | None = None,
    bound: None = None,
    pack_scales: Literal[True],
    scale_dtype: jax.typing.DTypeLike = jnp.float32,
    br: int | None = None,
    sr: int = 128,
    use_recip: bool = True,
    vmem_budget_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
  ...


@overload
def pallas_a2a_quantize(
    x: jax.Array,
    qtype: jax.typing.DTypeLike,
    *,
    block_size: int | None = None,
    bound: float | None = None,
    pack_scales: Literal[False] = False,
    scale_dtype: jax.typing.DTypeLike = jnp.float32,
    br: int | None = None,
    sr: int = 128,
    use_recip: bool = True,
    vmem_budget_bytes: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  ...


@overload
def pallas_a2a_quantize(
    x: jax.Array,
    qtype: jax.typing.DTypeLike,
    *,
    block_size: int | None = None,
    bound: float | None = None,
    pack_scales: bool = False,
    scale_dtype: jax.typing.DTypeLike = jnp.float32,
    br: int | None = None,
    sr: int = 128,
    use_recip: bool = True,
    vmem_budget_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  ...


def pallas_a2a_quantize(
    x: jax.Array,
    qtype: jax.typing.DTypeLike,
    *,
    block_size: int | None = None,
    bound: float | None = None,
    pack_scales: bool = False,
    scale_dtype: jax.typing.DTypeLike = jnp.float32,
    br: int | None = None,
    sr: int = 128,
    use_recip: bool = True,
    vmem_budget_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Quantizes rank-2 `[rows, features]` `x` to FP8 in a single HBM pass via Mosaic TPU Pallas.

  The optional keyword arguments (`br`, `sr`, `use_recip`, `scale_dtype`, `vmem_budget_bytes`) are retained with
  tuned defaults for microbenchmarking and cross-generation TPU/Mosaic tuning:
    - `br`: Optional row tile height (positive multiple of 32 dividing `rows`); when set, overrides a positive
      `vmem_budget_bytes`. `None` auto-sizes within the scoped VMEM tile budget (`12 MiB` inside `16 MiB` default on
      TPU `v4`/`v5e`/`v5p`, `28 MiB` inside `32 MiB` on TPU `v6e`/`v7x` and newer).
    - `sr`: Sublane row slice height per inner loop step (positive multiple of 32, clamped to `gcd(sr, br)`).
    - `use_recip`: Uses reciprocal multiply (`x * (1 / safe_scale)`) when `True` or division (`x / safe_scale`)
      when `False` for dynamic modes (`rowwise` and `block,<k>`).
    - `scale_dtype`: Reserved `float32` slot for future scale formats; non-`float32` raises
      `NotImplementedError`.
    - `vmem_budget_bytes`: Optional override for the auto-detected double-buffered scoped VMEM tile budget (must be
      positive; ignored for tile sizing when `br` is explicitly provided).
  """
  _validate_scale_dtype(scale_dtype)
  if x.ndim != 2:
    raise ValueError(f"Expected rank-2 input, got shape {x.shape}.")
  rows, features = x.shape
  if rows <= 0 or rows % _SUBLANE_ALIGN != 0:
    raise ValueError(f"rows must be a positive multiple of {_SUBLANE_ALIGN}, got {rows}.")
  if features <= 0 or features % _LANES != 0:
    raise ValueError(f"features must be a positive multiple of {_LANES}, got {features}.")
  in_dtype = jnp.dtype(x.dtype)
  if in_dtype not in _SUPPORTED_IN_DTYPES:
    raise ValueError(f"Unsupported input dtype {in_dtype}; expected one of {_SUPPORTED_IN_DTYPES}.")
  qt = jnp.dtype(qtype)
  if qt not in _SUPPORTED_QTYPES:
    raise ValueError(f"Unsupported qtype {qt}; expected one of {_SUPPORTED_QTYPES}.")

  qmax = float(jnp.finfo(qt).max)
  vma = _manual_axis_type(x)
  if vma is not None and getattr(vma, "unreduced", None):
    raise ValueError(
        f"pallas_a2a_quantize does not support unreduced manual axes {sorted(vma.unreduced, key=repr)}; "
        "reduce them before quantization."
    )
  # Bounds checks are safe to disable because rows % br_eff == 0, br_eff % sr_eff == 0,
  # features % 128 == 0, block_size % 128 == 0, and chunk width divides block_size/features.
  compiler_params = pltpu.CompilerParams(dimension_semantics=("parallel",), disable_bounds_checks=True)

  if bound is not None:
    if block_size is not None:
      raise ValueError("Cannot specify both bound and block_size.")
    if pack_scales:
      raise ValueError("pack_scales=True is not supported for fixed-bound quantization.")
    fixed_scale = fixed_scale_f32(bound, qmax)
    scale_arr = jnp.full((1, 1), np.float32(fixed_scale), jnp.float32)
    br_eff = _select_block_rows(rows, features, in_dtype.itemsize, 0, requested_br=br, budget_bytes=vmem_budget_bytes)
    sr_eff = _select_sublane_rows(sr, br_eff)
    assert rows % br_eff == 0 and br_eff % sr_eff == 0
    q_out = pl.pallas_call(
        functools.partial(
            _quantize_kernel,
            features=features,
            block_size=features,
            qtype=qt,
            qmax=qmax,
            br=br_eff,
            sr=sr_eff,
            pack_scales=False,
            fixed_scale=fixed_scale,
            use_recip=False,
        ),
        out_shape=jax.ShapeDtypeStruct((rows, features), qt, manual_axis_type=vma),
        grid=(rows // br_eff,),
        in_specs=[pl.BlockSpec((br_eff, features), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((br_eff, features), lambda i: (i, 0)),
        compiler_params=compiler_params,
        cost_estimate=pl.CostEstimate(
            flops=rows * features * 3,
            bytes_accessed=rows * features * (in_dtype.itemsize + 1),
            transcendentals=0,
        ),
        interpret=interpret,
        name="pallas_a2a_quantize_fixed",
    )(x)
    return q_out, scale_arr

  eff_block = features if block_size is None else block_size
  if eff_block <= 0 or eff_block % _LANES != 0 or features % eff_block != 0:
    raise ValueError(
        f"block_size must be a positive multiple of {_LANES} dividing features ({features}), got {block_size!r}."
    )
  num_blocks = features // eff_block
  s_pad = scale_padded_cols(num_blocks)
  br_eff = _select_block_rows(rows, features, in_dtype.itemsize, s_pad, requested_br=br, budget_bytes=vmem_budget_bytes)
  sr_eff = _select_sublane_rows(sr, br_eff)
  assert rows % br_eff == 0 and br_eff % sr_eff == 0

  fn = functools.partial(
      _quantize_kernel,
      features=features,
      block_size=eff_block,
      qtype=qt,
      qmax=qmax,
      br=br_eff,
      sr=sr_eff,
      pack_scales=pack_scales,
      fixed_scale=None,
      use_recip=use_recip,
  )
  bytes_accessed = rows * (features * (in_dtype.itemsize + 1) + s_pad * 4)
  if pack_scales:
    w_pad = packed_row_width(features, num_blocks)
    return pl.pallas_call(
        fn,
        out_shape=jax.ShapeDtypeStruct((rows, w_pad), jnp.uint8, manual_axis_type=vma),
        grid=(rows // br_eff,),
        in_specs=[pl.BlockSpec((br_eff, features), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((br_eff, w_pad), lambda i: (i, 0)),
        compiler_params=compiler_params,
        cost_estimate=pl.CostEstimate(
            flops=rows * features * 5,
            bytes_accessed=bytes_accessed,
            transcendentals=0,
        ),
        interpret=interpret,
        name=f"pallas_a2a_quantize_packed_b{eff_block}",
    )(x)

  return pl.pallas_call(
      fn,
      out_shape=(
          jax.ShapeDtypeStruct((rows, features), qt, manual_axis_type=vma),
          jax.ShapeDtypeStruct((rows, s_pad), jnp.float32, manual_axis_type=vma),
      ),
      grid=(rows // br_eff,),
      in_specs=[pl.BlockSpec((br_eff, features), lambda i: (i, 0))],
      out_specs=(
          pl.BlockSpec((br_eff, features), lambda i: (i, 0)),
          pl.BlockSpec((br_eff, s_pad), lambda i: (i, 0)),
      ),
      compiler_params=compiler_params,
      cost_estimate=pl.CostEstimate(
          flops=rows * features * 5,
          bytes_accessed=bytes_accessed,
          transcendentals=0,
      ),
      interpret=interpret,
      name=f"pallas_a2a_quantize_b{eff_block}",
  )(x)


def pallas_a2a_dequantize(
    qvalue_or_packed: jax.Array,
    scale_pad: jax.Array | None,
    out_dtype: jax.typing.DTypeLike,
    *,
    features: int | None = None,
    qtype: jax.typing.DTypeLike | None = None,
    block_size: int | None = None,
    bound: float | None = None,
    pack_scales: bool = False,
    scale_dtype: jax.typing.DTypeLike = jnp.float32,
    br: int | None = None,
    sr: int = 128,
    lane_mode: str = "slice",
    vmem_budget_bytes: int | None = None,
    interpret: bool = False,
) -> jax.Array:
  """Inverse of `pallas_a2a_quantize`: dequantizes FP8 values (unpacked, packed, or fixed) to `out_dtype`.

  The optional keyword arguments (`br`, `sr`, `lane_mode`, `scale_dtype`, `vmem_budget_bytes`) are retained with
  tuned defaults for microbenchmarking and cross-generation TPU/Mosaic tuning:
    - `br`: Optional row tile height (positive multiple of 32 dividing `rows`); when set, overrides a positive
      `vmem_budget_bytes`. `None` auto-sizes within the scoped VMEM tile budget (`12 MiB` inside `16 MiB` default on
      TPU `v4`/`v5e`/`v5p`, `28 MiB` inside `32 MiB` on TPU `v6e`/`v7x` and newer).
    - `sr`: Sublane row slice height per inner loop step (positive multiple of 32, clamped to `gcd(sr, br)`).
    - `lane_mode`: Scale-lane extraction mode: `"slice"` (default), `"sum_mask"`, or `"max_mask"`. `"max_mask"`
      assumes non-negative dynamic scales (guaranteed by `pallas_a2a_quantize`).
    - `scale_dtype`: Reserved `float32` slot for future scale formats; non-`float32` raises
      `NotImplementedError`.
    - `vmem_budget_bytes`: Optional override for the auto-detected double-buffered scoped VMEM tile budget (must be
      positive; ignored for tile sizing when `br` is explicitly provided).
  """
  _validate_scale_dtype(scale_dtype)
  if lane_mode not in _SUPPORTED_LANE_MODES:
    raise ValueError(f"Unknown lane_mode={lane_mode!r}; expected one of {_SUPPORTED_LANE_MODES}.")
  if qvalue_or_packed.ndim != 2:
    raise ValueError(f"Expected rank-2 input, got shape {qvalue_or_packed.shape}.")
  rows = qvalue_or_packed.shape[0]
  if rows <= 0 or rows % _SUBLANE_ALIGN != 0:
    raise ValueError(f"rows must be a positive multiple of {_SUBLANE_ALIGN}, got {rows}.")
  out_dt = jnp.dtype(out_dtype)
  if out_dt not in _SUPPORTED_IN_DTYPES:
    raise ValueError(f"Unsupported out_dtype {out_dt}; expected one of {_SUPPORTED_IN_DTYPES}.")
  vma = _manual_axis_type(qvalue_or_packed)
  if vma is not None and getattr(vma, "unreduced", None):
    raise ValueError(
        f"pallas_a2a_dequantize does not support unreduced manual axes {sorted(vma.unreduced, key=repr)}; "
        "reduce them before dequantizing."
    )
  compiler_params = pltpu.CompilerParams(dimension_semantics=("parallel",), disable_bounds_checks=True)

  if bound is not None:
    if block_size is not None:
      raise ValueError("Cannot specify both bound and block_size.")
    if pack_scales:
      raise ValueError("pack_scales=True is not supported for fixed-bound dequantization.")
    if scale_pad is not None:
      raise ValueError("scale_pad must be None for fixed-bound dequantization (scale is derived from bound).")
    feat = qvalue_or_packed.shape[1]
    if features is not None and features != feat:
      raise ValueError(f"features ({features}) does not match input width ({feat}).")
    if feat <= 0 or feat % _LANES != 0:
      raise ValueError(f"features must be a positive multiple of {_LANES}, got {feat}.")
    qt = jnp.dtype(qvalue_or_packed.dtype)
    if qt not in _SUPPORTED_QTYPES:
      raise ValueError(f"Unsupported qtype {qt}; expected one of {_SUPPORTED_QTYPES}.")
    if qtype is not None and jnp.dtype(qtype) != qt:
      raise ValueError(f"qtype ({jnp.dtype(qtype)}) does not match input dtype ({qt}).")
    qmax = float(jnp.finfo(qt).max)
    fixed_scale = fixed_scale_f32(bound, qmax)
    br_eff = _select_block_rows(rows, feat, out_dt.itemsize, 0, requested_br=br, budget_bytes=vmem_budget_bytes)
    sr_eff = _select_sublane_rows(sr, br_eff)
    assert rows % br_eff == 0 and br_eff % sr_eff == 0
    return pl.pallas_call(
        functools.partial(
            _dequantize_kernel,
            features=feat,
            block_size=feat,
            qtype=qt,
            out_dtype=out_dt,
            br=br_eff,
            sr=sr_eff,
            pack_scales=False,
            fixed_scale=fixed_scale,
            lane_mode=lane_mode,
        ),
        out_shape=jax.ShapeDtypeStruct((rows, feat), out_dt, manual_axis_type=vma),
        grid=(rows // br_eff,),
        in_specs=[pl.BlockSpec((br_eff, feat), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((br_eff, feat), lambda i: (i, 0)),
        compiler_params=compiler_params,
        cost_estimate=pl.CostEstimate(
            flops=rows * feat * 2,
            bytes_accessed=rows * feat * (1 + out_dt.itemsize),
            transcendentals=0,
        ),
        interpret=interpret,
        name="pallas_a2a_dequantize_fixed",
    )(qvalue_or_packed)

  if pack_scales:
    if scale_pad is not None:
      raise ValueError("scale_pad must be None when pack_scales=True (scales are embedded in packed rows).")
    if features is None or qtype is None:
      raise ValueError("pack_scales=True requires explicit features and qtype.")
    if jnp.dtype(qvalue_or_packed.dtype) != jnp.dtype(jnp.uint8):
      raise ValueError(f"Packed input must have dtype uint8, got {qvalue_or_packed.dtype}.")
    feat = features
    qt = jnp.dtype(qtype)
    if feat <= 0 or feat % _LANES != 0:
      raise ValueError(f"features must be a positive multiple of {_LANES}, got {feat}.")
    if qt not in _SUPPORTED_QTYPES:
      raise ValueError(f"Unsupported qtype {qt}; expected one of {_SUPPORTED_QTYPES}.")
    eff_block = feat if block_size is None else block_size
    if eff_block <= 0 or eff_block % _LANES != 0 or feat % eff_block != 0:
      raise ValueError(
          f"block_size must be a positive multiple of {_LANES} dividing features ({feat}), got {block_size!r}."
      )
    num_blocks = feat // eff_block
    s_pad = scale_padded_cols(num_blocks)
    w_pad = packed_row_width(feat, num_blocks)
    if qvalue_or_packed.shape[1] != w_pad:
      raise ValueError(f"Packed input width must be {w_pad}, got {qvalue_or_packed.shape[1]}.")
    br_eff = _select_block_rows(rows, feat, out_dt.itemsize, s_pad, requested_br=br, budget_bytes=vmem_budget_bytes)
    sr_eff = _select_sublane_rows(sr, br_eff)
    assert rows % br_eff == 0 and br_eff % sr_eff == 0
    return pl.pallas_call(
        functools.partial(
            _dequantize_kernel,
            features=feat,
            block_size=eff_block,
            qtype=qt,
            out_dtype=out_dt,
            br=br_eff,
            sr=sr_eff,
            pack_scales=True,
            fixed_scale=None,
            lane_mode=lane_mode,
        ),
        out_shape=jax.ShapeDtypeStruct((rows, feat), out_dt, manual_axis_type=vma),
        grid=(rows // br_eff,),
        in_specs=[pl.BlockSpec((br_eff, w_pad), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((br_eff, feat), lambda i: (i, 0)),
        compiler_params=compiler_params,
        cost_estimate=pl.CostEstimate(
            flops=rows * feat * 2,
            bytes_accessed=rows * (feat * (1 + out_dt.itemsize) + s_pad * 4),
            transcendentals=0,
        ),
        interpret=interpret,
        name=f"pallas_a2a_dequantize_packed_b{eff_block}",
    )(qvalue_or_packed)

  if scale_pad is None:
    raise ValueError("Unpacked dynamic dequantization requires scale_pad.")
  if jnp.dtype(scale_pad.dtype) != jnp.dtype(jnp.float32):
    raise ValueError(f"scale_pad must have dtype float32, got {scale_pad.dtype}.")
  feat = qvalue_or_packed.shape[1]
  if features is not None and features != feat:
    raise ValueError(f"features ({features}) does not match input width ({feat}).")
  if feat <= 0 or feat % _LANES != 0:
    raise ValueError(f"features must be a positive multiple of {_LANES}, got {feat}.")
  qt = jnp.dtype(qvalue_or_packed.dtype)
  if qt not in _SUPPORTED_QTYPES:
    raise ValueError(f"Unsupported qtype {qt}; expected one of {_SUPPORTED_QTYPES}.")
  if qtype is not None and jnp.dtype(qtype) != qt:
    raise ValueError(f"qtype ({jnp.dtype(qtype)}) does not match input dtype ({qt}).")
  eff_block = feat if block_size is None else block_size
  if eff_block <= 0 or eff_block % _LANES != 0 or feat % eff_block != 0:
    raise ValueError(
        f"block_size must be a positive multiple of {_LANES} dividing features ({feat}), got {block_size!r}."
    )
  num_blocks = feat // eff_block
  s_pad = scale_padded_cols(num_blocks)
  if scale_pad.shape != (rows, s_pad):
    raise ValueError(f"scale_pad must have shape {(rows, s_pad)}, got {scale_pad.shape}.")
  scale_vma = _manual_axis_type(scale_pad)
  if scale_vma is not None and getattr(scale_vma, "unreduced", None):
    raise ValueError(
        "pallas_a2a_dequantize does not support unreduced manual axes on scale_pad "
        f"{sorted(scale_vma.unreduced, key=repr)}; reduce them before dequantizing."
    )
  out_vma = _merge_manual_axis_type(vma, scale_vma)
  br_eff = _select_block_rows(rows, feat, out_dt.itemsize, s_pad, requested_br=br, budget_bytes=vmem_budget_bytes)
  sr_eff = _select_sublane_rows(sr, br_eff)
  assert rows % br_eff == 0 and br_eff % sr_eff == 0
  return pl.pallas_call(
      functools.partial(
          _dequantize_kernel,
          features=feat,
          block_size=eff_block,
          qtype=qt,
          out_dtype=out_dt,
          br=br_eff,
          sr=sr_eff,
          pack_scales=False,
          fixed_scale=None,
          lane_mode=lane_mode,
      ),
      out_shape=jax.ShapeDtypeStruct((rows, feat), out_dt, manual_axis_type=out_vma),
      grid=(rows // br_eff,),
      in_specs=[
          pl.BlockSpec((br_eff, feat), lambda i: (i, 0)),
          pl.BlockSpec((br_eff, s_pad), lambda i: (i, 0)),
      ],
      out_specs=pl.BlockSpec((br_eff, feat), lambda i: (i, 0)),
      compiler_params=compiler_params,
      cost_estimate=pl.CostEstimate(
          flops=rows * feat * 2,
          bytes_accessed=rows * (feat * (1 + out_dt.itemsize) + s_pad * 4),
          transcendentals=0,
      ),
      interpret=interpret,
      name=f"pallas_a2a_dequantize_b{eff_block}",
  )(qvalue_or_packed, scale_pad)
