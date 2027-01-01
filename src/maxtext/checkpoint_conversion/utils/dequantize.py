# Copyright 2023–2027 Google LLC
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

import functools
import jax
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


def _multiply_blocked_tiles_inplace(w: np.ndarray, s: np.ndarray, block_rows: int, block_cols: int) -> None:
  """Multiplies `w[..., rows, cols]` by `s[..., br, bc]` in bounded tiles without expanding `s`."""
  rows, cols = w.shape[-2:]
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
  _multiply_blocked_tiles_inplace(w, s, block_rows, block_cols)
  return w


# FP4 E2M1 code -> value (sign bit is the high bit of each nibble).
_FP4_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
DS4_BLOCK_WEIGHT_DTYPES = (np.dtype(jnp.float8_e4m3fn), np.dtype(np.int8))
DS4_BLOCK_SCALE_DTYPES = (np.dtype(np.uint8), np.dtype(jnp.float8_e8m0fnu))


def _validate_block_scaled_shapes(weight, scale) -> tuple[int, int, int, int]:
  """Validates 2D `(weight, scale)` shapes and returns `(rows, cols, s_rows, s_cols)`."""
  if weight.ndim != 2 or scale.ndim != 2:
    raise ValueError(f"Expected 2D weight and scale, got weight {tuple(weight.shape)} and scale {tuple(scale.shape)}.")
  rows = int(weight.shape[0])
  cols = int(weight.shape[1]) * (2 if np.dtype(weight.dtype) == np.int8 else 1)
  if cols > int(np.iinfo(np.intp).max):
    raise ValueError(f"Unpacked weight column count {cols} exceeds platform limit.")
  s_rows, s_cols = int(scale.shape[0]), int(scale.shape[1])
  if rows == 0 or cols == 0:
    if (s_rows == 0) != (rows == 0) or (s_cols == 0) != (cols == 0):
      raise ValueError(f"Scale shape {(s_rows, s_cols)} does not match empty unpacked weight shape {(rows, cols)}.")
    if s_rows > rows or s_cols > cols:
      raise ValueError(f"Scale shape {(s_rows, s_cols)} exceeds unpacked weight shape {(rows, cols)}.")
    return rows, cols, s_rows, s_cols
  if not (1 <= s_rows <= rows and 1 <= s_cols <= cols):
    raise ValueError(f"Scale shape {(s_rows, s_cols)} is out of bounds for unpacked weight shape {(rows, cols)}.")
  block_rows, block_cols = -(-rows // s_rows), -(-cols // s_cols)
  if -(-rows // block_rows) != s_rows or -(-cols // block_cols) != s_cols:
    raise ValueError(
        f"Scale shape {(s_rows, s_cols)} has trailing unused entries for unpacked weight shape {(rows, cols)}."
    )
  return rows, cols, s_rows, s_cols


def _unpack_to_bf16(xp, weight):
  """FP8 E4M3 weight, or int8 holding two FP4 E2M1 codes per byte (low nibble first) -> bf16 (`xp`: np / jnp)."""
  if weight.dtype != np.int8:
    return weight.astype(jnp.bfloat16)
  packed = jax.lax.bitcast_convert_type(weight, jnp.uint8) if xp is jnp else weight.view(np.uint8)
  codes = xp.stack([packed & 0xF, packed >> 4], axis=-1).reshape(weight.shape[0], weight.shape[1] * 2)
  return xp.take(xp.asarray(_FP4_E2M1_VALUES, dtype=jnp.bfloat16), codes.astype(xp.int32))


def _dequantize_block_scaled(xp, weight, scale, broadcast_scales=True):
  """See `dequantize_block_scaled`; `xp` is `np` or `jnp`."""
  w = _unpack_to_bf16(xp, weight)
  s = scale.astype(jnp.float32).astype(jnp.bfloat16)
  rows, cols = w.shape
  block_rows, block_cols = -(-rows // s.shape[0]), -(-cols // s.shape[1])
  if broadcast_scales and rows == block_rows * s.shape[0] and cols == block_cols * s.shape[1]:
    # Broadcast the scales instead of materializing them at full size (the engram tables are ~100 GB).
    blocks = w.reshape(s.shape[0], block_rows, s.shape[1], block_cols)
    return (blocks * s[:, None, :, None]).reshape(rows, cols)
  if xp is np:
    w = np.ascontiguousarray(w)
    _multiply_blocked_tiles_inplace(w, s, block_rows, block_cols)
    return w
  s = xp.repeat(s, block_rows, axis=0)[:rows]
  s = xp.repeat(s, block_cols, axis=1)[:, :cols]
  return w * s


# On device the dequantization runs per shard (`shard_map`): each chip expands the scales for its own rows of the
# (row-split) weight, so XLA never partitions the block arithmetic. Letting XLA partition a jitted version silently
# zeroed 3/4 of some tensors on a 64-chip v5p slice (DeepSeek-V4.1-Flash `wq_b` / `wo_a`, whose 512 / 128 rows per
# chip line up with the 32-row scale blocks), and moving E8M0 scales between chips has produced NaNs. Every element
# format times a power of two is exact in bf16, so the result is bit-identical to the numpy path.


def _local_dequantize(weight, scale, rows, row_offset, local_scale):
  """Dequantizes local rows [row_offset, row_offset + weight.shape[0]) of a weight with `rows` rows in total.

  `local_scale`: `scale` holds exactly these rows' scales (one scale row per weight row). Otherwise it is the full
  scale tensor, and each local row picks its block's row. This must come from the global shapes: comparing the
  local row count with the scale's would misread e.g. 32x32 blocks split over 32 chips (rows / 32 of each).
  """
  w = _unpack_to_bf16(jnp, weight)
  s = scale.astype(jnp.float32).astype(jnp.bfloat16)
  local_rows, cols = w.shape
  if not local_scale:  # Full scale tensor: pick each local row's block.
    block_rows = -(-rows // s.shape[0])
    s = jnp.take(s, (row_offset + jnp.arange(local_rows)) // block_rows, axis=0)
  block_cols = -(-cols // s.shape[1])
  s = jnp.repeat(s, block_cols, axis=1)[:, :cols]
  return w * s


def _row_axis(sharding):
  """The mesh axis a load sharding splits dim 0 over, or None (see `hf_streaming_load.choose_load_sharding`)."""
  spec = sharding.spec if isinstance(sharding, jax.sharding.NamedSharding) else ()
  return spec[0] if len(spec) and spec[0] is not None else None


@functools.lru_cache(maxsize=64)
def _dequantize_shard_map_fn(mesh, weight_spec, scale_spec, rows, scale_rows):
  """A jitted per-shard dequantization for one layout (weight / scale specs and global row counts)."""
  row_axis = weight_spec[0] if len(weight_spec) else None
  scale_split = len(scale_spec) > 0 and scale_spec[0] is not None

  one_scale_per_row = scale_rows == rows

  def local(weight, scale):
    offset = jax.lax.axis_index(row_axis) * weight.shape[0] if row_axis is not None else 0
    if one_scale_per_row and not scale_split:
      # One scale row per weight row, held in full: slice out this shard's rows.
      scale = jax.lax.dynamic_slice_in_dim(scale, offset, weight.shape[0], axis=0)
    return _local_dequantize(weight, scale, rows, offset, local_scale=one_scale_per_row)

  return jax.jit(
      jax.shard_map(local, mesh=mesh, in_specs=(weight_spec, scale_spec), out_specs=weight_spec, check_vma=False)
  )


def _dequantize_on_device(weight, scale):
  """Dequantizes a row-split (or replicated) weight in place, each chip on its own rows; keeps its sharding."""
  mesh = weight.sharding.mesh
  if any(axis is not None for axis in tuple(weight.sharding.spec)[1:]):
    # The per-shard function only splits dim 0: any other split would be all-gathered into a full copy per chip.
    raise ValueError(f"Per-shard dequantization expects a weight split along dim 0 only, got {weight.sharding.spec}.")
  weight_row_axis = _row_axis(weight.sharding)
  scale_row_axis = _row_axis(scale.sharding)
  weight_spec = jax.sharding.PartitionSpec(weight_row_axis)
  scale_spec = jax.sharding.PartitionSpec()
  if (
      isinstance(scale.sharding, jax.sharding.NamedSharding)
      and scale.sharding.mesh == mesh
      and weight_row_axis is not None
      and scale_row_axis == weight_row_axis
      and not any(axis is not None for axis in tuple(scale.sharding.spec)[1:])
  ):
    if scale.shape[0] != weight.shape[0]:
      raise ValueError(
          f"Row-split scales {scale.shape} must have one row per weight row {weight.shape} to dequantize per shard."
      )
    scale_spec = jax.sharding.PartitionSpec(scale_row_axis)
  elif scale.sharding != jax.sharding.NamedSharding(mesh, scale_spec):
    if not scale.is_fully_replicated:
      raise ValueError(f"Scales with sharding {scale.sharding} cannot be dequantized per shard of {weight.sharding}.")
    # A full copy on every chip already: rebuild it on the weight's mesh from the local copies (no collective;
    # at most a device-to-device copy for chips whose copy lives on another device object).
    scale = jax.make_array_from_single_device_arrays(
        scale.shape,
        jax.sharding.NamedSharding(mesh, scale_spec),
        [jax.device_put(scale.addressable_shards[0].data, d) for d in mesh.local_devices],
    )
  fn = _dequantize_shard_map_fn(mesh, weight_spec, scale_spec, weight.shape[0], scale.shape[0])
  return fn(weight, scale)


def dequantize_block_scaled(pair, target_shape=None):
  """(weight, scale) -> bf16 weight, for block-scaled FP8 / packed FP4 checkpoints (DeepSeek-V4.1 format).

  `weight` is FP8 E4M3 [out, in], or int8 [out, in / 2] holding two FP4 E2M1 codes per byte (low nibble first).
  `scale` holds one power-of-two (E8M0) scale per block; the block size follows from the two shapes, e.g.
  32 x 32 blocks for FP8 linears and 1 x 32 for FP4 experts and the FP8 engram table rows. Both element formats
  times a power of two are exact in bf16.
  """
  weight, scale = pair
  del target_shape  # Row padding, if any, is done by the reader or a later hook.
  rows, cols, _, _ = _validate_block_scaled_shapes(weight, scale)
  if isinstance(weight, jax.Array):
    if not isinstance(weight.sharding, jax.sharding.NamedSharding):
      weight = jax.device_put(
          weight,
          jax.sharding.NamedSharding(
              jax.sharding.Mesh(np.array(sorted(weight.sharding.device_set, key=lambda d: d.id)), ("copies",)),
              jax.sharding.PartitionSpec(),
          ),
      )
    if rows == 0 or cols == 0:
      if any(axis is not None for axis in tuple(weight.sharding.spec)[1:]):
        raise ValueError(f"Per-shard dequantization expects a weight split along dim 0 only, got {weight.sharding.spec}.")
      empty_sharding = jax.sharding.NamedSharding(
          weight.sharding.mesh, jax.sharding.PartitionSpec(_row_axis(weight.sharding))
      )
      return jax.make_array_from_callback(
          (rows, cols),
          empty_sharding,
          lambda idx: np.empty(tuple(len(range(*sl.indices(d))) for sl, d in zip(idx, (rows, cols))), dtype=jnp.bfloat16),
      )
    return _dequantize_on_device(weight, scale)
  if rows == 0 or cols == 0:
    return np.empty((rows, cols), dtype=jnp.bfloat16)
  return _dequantize_block_scaled(np, weight, scale)


def dequantize_deepseek_v4_block_scaled(pair, target_shape=None):
  """Dequantizes a DeepSeek-V4 `(weight, scale)` pair, decoding `uint8` scales as biased UE8M0 exponents.

  DeepSeek-V4 checkpoints can store UE8M0 exponents as raw `uint8` (`2**(s - 127)`, `0xFF` -> `NaN`), whereas
  `dequantize_block_scaled` casts `uint8` numerically for DeepSeek-V4.1 compatibility.

  Args:
    pair: Tuple of matching 2D `(weight, scale)` NumPy or JAX arrays (`float8_e4m3fn`/`int8` weight and
      `uint8`/`float8_e8m0fnu` scale).
    target_shape: Optional target shape forwarded to `dequantize_block_scaled`.

  Returns:
    The dequantized `bfloat16` weight array.
  """
  weight, scale = pair
  is_jax_w, is_jax_s = isinstance(weight, jax.Array), isinstance(scale, jax.Array)
  if is_jax_w != is_jax_s or (not is_jax_w and not (isinstance(weight, np.ndarray) and isinstance(scale, np.ndarray))):
    raise TypeError(
        "Expected matching NumPy or JAX arrays for (weight, scale), "
        f"got ({type(weight).__name__}, {type(scale).__name__})."
    )
  if np.dtype(weight.dtype) not in DS4_BLOCK_WEIGHT_DTYPES:
    raise ValueError(f"Expected float8_e4m3fn or int8 weight, got {weight.dtype}.")
  if np.dtype(scale.dtype) not in DS4_BLOCK_SCALE_DTYPES:
    raise ValueError(f"Expected uint8 or float8_e8m0fnu scale, got {scale.dtype}.")
  rows, cols, s_rows, s_cols = _validate_block_scaled_shapes(weight, scale)
  if rows > 0 and cols > 0 and (rows % s_rows != 0 or cols % s_cols != 0):
    raise ValueError(f"Unpacked weight shape {(rows, cols)} is not divisible by scale shape {(s_rows, s_cols)}.")
  if scale.dtype == np.uint8:
    if is_jax_s:
      scale = jax.lax.bitcast_convert_type(scale, jnp.float8_e8m0fnu)
    else:
      scale = np.ascontiguousarray(scale).view(np.dtype(jnp.float8_e8m0fnu))
  return dequantize_block_scaled((weight, scale), target_shape)
