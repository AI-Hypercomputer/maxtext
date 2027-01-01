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

"""Fused spill-free Pallas VMEM kernel for Muse Spark `post_expert_norm`.

Executes `MuseSparkInputScaledRMSNorm` (plus optional per-row routing-weight
scaling) in 1 forward HBM pass and 1 backward HBM pass over ONLY the valid rows
`[0, count)` of a ragged MoE expert buffer (`[cap, D]` or `[cap, D // 128, 128]`),
matching `muse_spark.py` `_input_scaled_rms_norm_save_rstd` on TPU:

  s_f32    = ((1.0 in scale.dtype) + scale).astype(float32)
  sf       = (x.astype(float32) * s_f32).astype(x.dtype).astype(float32)
  var_eps  = mean(square(sf)) + epsilon
  rstd     = rsqrt(var_eps)
  norm     = (sf * rstd).astype(x.dtype)
  out      = (norm.astype(float32) * sorted_weights).astype(x.dtype)  # or norm

In 3D `{2, 1, 0: T(8, 128)}` VMEM layout (`[M, D // 128, 128]`), each `(1, 8, 128)`
tile maps to one native `(8, 128)` vector register. Double-buffered HBM <-> VMEM
DMA transfers `block_m` rows (`256` rows = `2 MiB`) per grid step while an inner
`(8, 8, 128)` (`8` vector registers per chunk) loop accumulates `sum(sf^2)` and
`p = sum(g * sf)` in a single pass with `0` VMEM register spills.
"""

import functools
import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

_NUM_SUBLANES = 8
_NUM_LANES = 128
_MIB = 1024 * 1024
_DEFAULT_TPU_VMEM_BYTES = 64 * _MIB
_VMEM_BUDGET_FRACTION = 0.85
_VMEM_COMPILER_SLACK_BYTES = 512 * 1024


def _union_manual_axis_type(*arrays: jax.Array | None):
  """Returns the union of `manual_axis_type.varying` across non-None inputs, or `None` if none set it."""
  mats = [
      mat for arr in arrays if arr is not None and (mat := getattr(jax.typeof(arr), "manual_axis_type", None)) is not None
  ]
  if not mats:
    return None
  unreduced = frozenset().union(*(mat.unreduced for mat in mats))
  reduced = frozenset().union(*(mat.reduced for mat in mats))
  if unreduced or reduced:
    raise NotImplementedError(
        "fused_ragged_post_expert_norm does not support "
        f"unreduced={sorted(unreduced)} or reduced={sorted(reduced)} manual axes."
    )
  varying = frozenset().union(*(mat.varying for mat in mats))
  return jax.sharding.ManualAxisType(varying=varying)


def _match_cotangent_vma(ct: jax.Array, primal: jax.Array) -> jax.Array:
  """Matches cotangent `ct`'s manual-axis type to `primal`'s `to_ct_aval()` under `shard_map(check_vma=True)`."""
  ct_mat = getattr(jax.typeof(ct), "manual_axis_type", None)
  primal_mat = getattr(jax.typeof(primal), "manual_axis_type", None)
  if ct_mat is None or primal_mat is None:
    return ct
  if ct_mat.unreduced or ct_mat.reduced:
    raise NotImplementedError(f"Kernel cotangent has unreduced/reduced axes: {ct_mat}.")
  if primal_mat.unreduced or primal_mat.reduced:
    raise NotImplementedError(f"Unreduced/reduced primal inputs are not supported: {primal_mat}.")
  want_varying = primal_mat.varying
  have_varying = ct_mat.varying
  if extra := have_varying - want_varying:
    ct = jax.lax.psum(ct, tuple(sorted(extra)))
  if missing := want_varying - jax.typeof(ct).manual_axis_type.varying:
    ct = jax.lax.pcast(ct, tuple(sorted(missing)), to="varying")
  return ct


def _tpu_vmem_capacity_bytes(default_bytes: int = _DEFAULT_TPU_VMEM_BYTES) -> int:
  """Returns active TPU VMEM capacity in bytes, or `default_bytes` when tracing off TPU (e.g. AOT)."""
  try:
    return int(pltpu.get_tpu_info().vmem_capacity_bytes)
  except (ValueError, RuntimeError):
    return default_bytes


def _sublane_step_rows(*dtypes: jax.typing.DTypeLike) -> int:
  """Returns the 2D row-loop step (a multiple of 8) aligned to TPU sublane tiling for `dtypes`."""
  try:
    tpu_info = pltpu.get_tpu_info()
  except (ValueError, RuntimeError):
    tpu_info = None

  step_rows = _NUM_SUBLANES
  for dtype in dtypes:
    dt = jnp.dtype(dtype)
    # Keep a 16-row floor for 16-bit dtypes so behavior is unchanged off-TPU and on chips whose default
    # query reports 8 while large second-minor tiling is enabled.
    min_step = 2 * _NUM_SUBLANES if dt.itemsize == 2 else _NUM_SUBLANES
    if tpu_info is None:
      tiling = min_step
    else:
      try:
        tiling = max(min_step, int(tpu_info.get_sublane_tiling(dt)))
      except (NotImplementedError, AttributeError):
        num_sublanes = max(_NUM_SUBLANES, int(tpu_info.num_sublanes))
        tiling = max(min_step, num_sublanes * max(1, 4 // dt.itemsize))
    step_rows = math.lcm(step_rows, tiling)
  return step_rows


def _vmem_footprint_bytes(
    block_m: int,
    *,
    dim: int,
    x_itemsize: int,
    is_3d: bool,
    has_weights: bool,
    is_bwd: bool,
) -> int:
  """Estimates VMEM bytes for double-buffered BlockSpecs plus scratch buffers."""
  # Fwd double-buffers x_ref + o_ref (4 buffers); bwd double-buffers x_ref + g_ref + dx_ref (6 buffers).
  if is_3d:
    num_col_tiles = dim // _NUM_LANES
    # Mosaic pads 3D second-minor `num_col_tiles` to whole 8-sublane tiles.
    padded_dim = pl.cdiv(num_col_tiles, _NUM_SUBLANES) * _NUM_SUBLANES * _NUM_LANES
  else:
    padded_dim = dim
  row_bytes = (6 if is_bwd else 4) * block_m * padded_dim * x_itemsize
  s_rows = 1 if is_3d else _NUM_SUBLANES
  # Fwd double-buffers s_ref (2); bwd double-buffers s_ref + ds_out_ref plus ds_acc scratch (5).
  scale_bytes = (5 if is_bwd else 2) * s_rows * padded_dim * 4
  if has_weights:
    w_buf_bytes = (4 if is_bwd else 2) * _NUM_SUBLANES * block_m * 4
    w_scratch_bytes = (2 if is_bwd else 1) * block_m * _NUM_LANES * 4
  else:
    w_buf_bytes = 0
    w_scratch_bytes = 0
  return row_bytes + scale_bytes + w_buf_bytes + w_scratch_bytes + _VMEM_COMPILER_SLACK_BYTES


def _select_block_m_and_vmem_limit(
    requested_block_m: int,
    *,
    dim: int,
    x_itemsize: int,
    is_3d: bool,
    has_weights: bool,
    is_bwd: bool,
    block_m_align: int = _NUM_LANES,
) -> tuple[int, int]:
  """Clamps `block_m` (in multiples of `lcm(128, block_m_align)`) to fit TPU VMEM capacity."""
  if block_m_align <= 0:
    raise ValueError(f"block_m_align must be positive, got {block_m_align}.")
  vmem_limit = int(_tpu_vmem_capacity_bytes() * _VMEM_BUDGET_FRACTION)
  align = math.lcm(_NUM_LANES, block_m_align)
  eff_block_m = max(align, (requested_block_m // align) * align)
  while (
      eff_block_m > align
      and _vmem_footprint_bytes(
          eff_block_m, dim=dim, x_itemsize=x_itemsize, is_3d=is_3d, has_weights=has_weights, is_bwd=is_bwd
      )
      > vmem_limit
  ):
    eff_block_m -= align
  footprint = _vmem_footprint_bytes(
      eff_block_m, dim=dim, x_itemsize=x_itemsize, is_3d=is_3d, has_weights=has_weights, is_bwd=is_bwd
  )
  if footprint > vmem_limit:
    raise ValueError(
        f"fused_ragged_post_expert_norm VMEM footprint ({footprint / _MIB:.1f} MiB at block_m={eff_block_m}, "
        f"D={dim}, itemsize={x_itemsize}, is_bwd={is_bwd}) exceeds VMEM budget ({vmem_limit / _MIB:.1f} MiB)."
    )
  return eff_block_m, vmem_limit


def _centered_scale_fp32(scale: jax.Array) -> jax.Array:
  """Computes `(1.0 + scale).float()` in `scale.dtype` first, matching PyTorch even under XLA excess precision."""
  is_bf16 = jnp.dtype(scale.dtype) == jnp.bfloat16
  one = jnp.ones_like(scale, dtype=jnp.float32 if is_bf16 else scale.dtype, shape=())
  scale_mat = getattr(jax.typeof(scale), "manual_axis_type", None)
  one_mat = getattr(jax.typeof(one), "manual_axis_type", None)
  if scale_mat is not None and one_mat is not None and (missing_red := scale_mat.reduced - one_mat.reduced):
    one = jax.lax.pcast(one, tuple(sorted(missing_red)), to="reduced")
  if is_bf16:
    return lax.reduce_precision(one + scale.astype(jnp.float32), 8, 7)
  return jnp.asarray(one + scale, jnp.float32)


def _jax_reference_fwd(
    expert_out: jax.Array,
    scale: jax.Array,
    count: jax.Array,
    sorted_weights: jax.Array | None,
    epsilon: float,
) -> jax.Array:
  """Pure-JAX reference matching `muse_spark.py` over valid rows `[0, count)`."""
  cap = expert_out.shape[0]
  valid_1d = jnp.arange(cap, dtype=jnp.int32) < jnp.asarray(count, jnp.int32)
  valid = valid_1d.reshape(-1, *([1] * (expert_out.ndim - 1)))
  x_safe = jnp.where(valid, expert_out, jnp.zeros((), expert_out.dtype))

  s_f32 = _centered_scale_fp32(scale).reshape(1, *expert_out.shape[1:])
  is_bf16 = jnp.dtype(expert_out.dtype) == jnp.bfloat16
  scaled_f32 = jnp.asarray(x_safe, jnp.float32) * s_f32
  if is_bf16:
    scaled_f32 = lax.reduce_precision(scaled_f32, 8, 7)
  else:
    scaled_f32 = scaled_f32.astype(expert_out.dtype).astype(jnp.float32)
  reduce_axes = tuple(range(1, expert_out.ndim))
  dim = float(expert_out.shape[1] * (expert_out.shape[2] if expert_out.ndim == 3 else 1))
  var_eps = (
      lax.div(jnp.sum(lax.square(scaled_f32), axis=reduce_axes, keepdims=True), jnp.asarray(dim, jnp.float32)) + epsilon
  )
  rstd = lax.rsqrt(var_eps)
  norm_f32 = scaled_f32 * rstd
  if sorted_weights is not None:
    if is_bf16:
      norm_f32 = lax.reduce_precision(norm_f32, 8, 7)
    else:
      norm_f32 = norm_f32.astype(expert_out.dtype).astype(jnp.float32)
    w_safe = jnp.where(valid_1d, sorted_weights.astype(jnp.float32), 0.0)
    w_bcast = w_safe.reshape(-1, *([1] * (expert_out.ndim - 1)))
    out = (norm_f32 * w_bcast).astype(expert_out.dtype)
  else:
    out = norm_f32.astype(expert_out.dtype)
  return jnp.where(valid, out, jnp.zeros((), expert_out.dtype))


def _unpack_weights_to_rows(w_sublane: jax.Array, block_m: int) -> jax.Array:
  """Transposes `(8, block_m)` lane-packed weights into `(block_m, 128)` row-replicated VMEM."""
  chunks = []
  for k in range(block_m // _NUM_LANES):
    sub = w_sublane[:, k * _NUM_LANES : (k + 1) * _NUM_LANES]
    chunks.append(jnp.tile(sub, (_NUM_LANES // _NUM_SUBLANES, 1)).T)
  return chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=0)


def _pack_rows_to_weights(row_rep_128: jax.Array, block_m: int) -> jax.Array:
  """Transposes `(block_m, 128)` row-replicated VMEM sums into `(8, block_m)` lane-packed output."""
  chunks = []
  for k in range(block_m // _NUM_LANES):
    sub = row_rep_128[k * _NUM_LANES : (k + 1) * _NUM_LANES, :]
    chunks.append(sub.T[:_NUM_SUBLANES, :])
  return chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=1)


def _col_chunk_ranges_3d(num_col_tiles: int) -> tuple[tuple[int, int], ...]:
  """Splits `[0, num_col_tiles)` into 8-sublane-aligned chunks (`<= 8` tiles each) for 0 VMEM spills."""
  return tuple((c0, min(_NUM_SUBLANES, num_col_tiles - c0)) for c0 in range(0, num_col_tiles, _NUM_SUBLANES))


def _sum_2d_col_tiles(val_2d: jax.Array, col_chunk_tiles: int) -> jax.Array:
  """Sums `(8, col_chunk_tiles * 128)` into `(8, 128)` using direct lane slices."""
  acc = val_2d[:, :_NUM_LANES]
  for t in range(1, col_chunk_tiles):
    acc = acc + val_2d[:, t * _NUM_LANES : (t + 1) * _NUM_LANES]
  return acc


def _tile_2d_cols(arr: jax.Array, col_chunk_tiles: int) -> jax.Array:
  """Tiles `(8, 128)` row stats across `col_chunk_tiles` horizontal tiles."""
  return arr if col_chunk_tiles == 1 else jnp.tile(arr, (1, col_chunk_tiles))


def _split_2d_slices(buf: jax.Array, num_slices: int) -> tuple[jax.Array, ...]:
  """Splits a `(num_slices * 8, col_chunk)` VMEM slice into `num_slices` `(8, col_chunk)` slices."""
  if num_slices == 1:
    return (buf,)
  return tuple(buf[h * _NUM_SUBLANES : (h + 1) * _NUM_SUBLANES, :] for h in range(num_slices))


def _round_to_dtype_f32(val_f32: jax.Array, target_dtype) -> jax.Array:
  """Rounds a float32 intermediate through `target_dtype`, matching PyTorch `type_as(x)`."""
  if jnp.dtype(target_dtype) == jnp.float32:
    return val_f32
  return val_f32.astype(target_dtype).astype(jnp.float32)


def _x_index_map_3d(i, count_ref):
  del count_ref
  return (i, 0, 0)


def _s_index_map_3d(i, count_ref):
  del i, count_ref
  return (0, 0, 0)


def _x_index_map_2d(i, count_ref):
  del count_ref
  return (i, 0)


def _s_index_map_2d(i, count_ref):
  del i, count_ref
  return (0, 0)


def _w_index_map(i, count_ref):
  del count_ref
  return (0, i)


def _pallas_fwd(
    expert_out: jax.Array,
    scale: jax.Array,
    count: jax.Array,
    sorted_weights: jax.Array | None,
    *,
    epsilon: float,
    block_m: int,
) -> jax.Array:
  """1-pass spill-free Pallas VMEM forward over valid rows `[0, count)`."""
  orig_cap = expert_out.shape[0]
  is_3d = expert_out.ndim == 3
  dim = expert_out.shape[1] * (expert_out.shape[2] if is_3d else 1)
  if dim % _NUM_LANES != 0:
    raise ValueError(f"fused_ragged_post_expert_norm requires D % 128 == 0, got D={dim}.")
  if is_3d and expert_out.shape[2] != _NUM_LANES:
    raise ValueError(f"3D expert_out must have trailing dim 128, got {expert_out.shape}.")

  num_col_tiles = dim // _NUM_LANES
  has_weights = sorted_weights is not None
  step_rows = _NUM_SUBLANES if is_3d else _sublane_step_rows(expert_out.dtype)
  eff_block_m, vmem_limit = _select_block_m_and_vmem_limit(
      block_m,
      dim=dim,
      x_itemsize=jnp.dtype(expert_out.dtype).itemsize,
      is_3d=is_3d,
      has_weights=has_weights,
      is_bwd=False,
      block_m_align=step_rows,
  )
  aligned_cap = max(eff_block_m, pl.cdiv(max(orig_cap, 1), eff_block_m) * eff_block_m)
  pad_m = aligned_cap - orig_cap
  x_in = jnp.pad(expert_out, ((0, pad_m),) + ((0, 0),) * (expert_out.ndim - 1)) if pad_m > 0 else expert_out

  s_f32 = _centered_scale_fp32(scale)
  out_mat = _union_manual_axis_type(expert_out, scale, count, sorted_weights)
  w_in = None
  if sorted_weights is not None:
    w_f32 = sorted_weights.astype(jnp.float32)
    if pad_m > 0:
      w_f32 = jnp.pad(w_f32, (0, pad_m))
    w_in = jnp.broadcast_to(w_f32[None, :], (_NUM_SUBLANES, aligned_cap))

  count_1d = jnp.reshape(jnp.clip(jnp.asarray(count, jnp.int32), 0, orig_cap), (1,))
  num_steps = pl.cdiv(count_1d[0], eff_block_m)
  inv_dim = 1.0 / float(dim)

  if is_3d:
    col_chunks = _col_chunk_ranges_3d(num_col_tiles)
    s_in = s_f32.reshape(1, num_col_tiles, _NUM_LANES)
    x_block_shape = (eff_block_m, num_col_tiles, _NUM_LANES)
    s_block_shape = (1, num_col_tiles, _NUM_LANES)

    def _fwd_kernel_3d(count_ref, *refs):
      if has_weights:
        x_ref, s_ref, w_ref, o_ref, w_scratch_ref = refs
        w_scratch_ref[...] = _unpack_weights_to_rows(w_ref[...], eff_block_m)
      else:
        x_ref, s_ref, o_ref = refs
        w_scratch_ref = None

      pid = pl.program_id(0)
      n_valid = count_ref[0]
      inv_dim_f32 = jnp.asarray(inv_dim, jnp.float32)
      sub_iota = lax.broadcasted_iota(jnp.int32, (_NUM_SUBLANES, _NUM_LANES), 0)

      @pl.loop(0, eff_block_m // _NUM_SUBLANES)
      def _sub_step(sub_idx):
        r0 = pl.multiple_of(sub_idx * _NUM_SUBLANES, _NUM_SUBLANES)
        valid_8 = (pid * eff_block_m + r0 + sub_iota) < n_valid
        valid_3d = jnp.expand_dims(valid_8, axis=1)

        sq_128 = jnp.zeros((_NUM_SUBLANES, _NUM_LANES), jnp.float32)
        for c0, chunk_t in col_chunks:
          col_sl = slice(None) if len(col_chunks) == 1 else pl.ds(c0, chunk_t)
          x_c = jnp.where(valid_3d, x_ref[pl.ds(r0, _NUM_SUBLANES), col_sl, :], jnp.zeros((), x_ref.dtype))
          s_c = s_ref[:, col_sl, :]
          sf_c = _round_to_dtype_f32(x_c.astype(jnp.float32) * s_c, x_ref.dtype)
          sq_128 = sq_128 + jnp.sum(lax.square(sf_c), axis=1)

        row_sq = jnp.broadcast_to(jnp.sum(sq_128, axis=-1, keepdims=True), (_NUM_SUBLANES, _NUM_LANES))
        rstd_8 = lax.rsqrt(row_sq * inv_dim_f32 + epsilon)
        rstd_3d = jnp.expand_dims(rstd_8, axis=1)
        if w_scratch_ref is not None:
          w_8 = jnp.where(valid_8, w_scratch_ref[pl.ds(r0, _NUM_SUBLANES), :], 0.0)
          w_3d = jnp.expand_dims(w_8, axis=1)
        else:
          w_3d = None

        for c0, chunk_t in col_chunks:
          col_sl = slice(None) if len(col_chunks) == 1 else pl.ds(c0, chunk_t)
          x_c = jnp.where(valid_3d, x_ref[pl.ds(r0, _NUM_SUBLANES), col_sl, :], jnp.zeros((), x_ref.dtype))
          s_c = s_ref[:, col_sl, :]
          sf_c = _round_to_dtype_f32(x_c.astype(jnp.float32) * s_c, x_ref.dtype)
          norm_c = (sf_c * rstd_3d).astype(x_ref.dtype)
          raw_out_c = (norm_c.astype(jnp.float32) * w_3d).astype(x_ref.dtype) if w_3d is not None else norm_c
          out_c = jnp.where(valid_3d, raw_out_c, jnp.zeros((), x_ref.dtype))
          o_ref[pl.ds(r0, _NUM_SUBLANES), col_sl, :] = out_c

    in_specs = [
        pl.BlockSpec(x_block_shape, _x_index_map_3d),
        pl.BlockSpec(s_block_shape, _s_index_map_3d),
    ]
    inputs = [x_in, s_in]
    scratch_shapes = []
    if w_in is not None:
      in_specs.append(pl.BlockSpec((_NUM_SUBLANES, eff_block_m), _w_index_map))
      inputs.append(w_in)
      scratch_shapes.append(pltpu.VMEM((eff_block_m, _NUM_LANES), jnp.float32))

    out_padded = pl.pallas_call(
        _fwd_kernel_3d,
        out_shape=jax.ShapeDtypeStruct(x_in.shape, x_in.dtype, manual_axis_type=out_mat),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_steps,),
            in_specs=in_specs,
            out_specs=pl.BlockSpec(x_block_shape, _x_index_map_3d),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=(pltpu.ARBITRARY,),
            vmem_limit_bytes=vmem_limit,
        ),
        name="fused_ragged_post_expert_norm_fwd",
    )(count_1d, *inputs)
    return out_padded[:orig_cap] if pad_m > 0 else out_padded

  # 2D `[cap, dim]` path with register-tiled inner loop (`0` VMEM spills).
  # Step by the active TPU's sublane tiling (e.g. 16 or 32 rows for 16-bit dtypes) and split into 8-row slices in
  # registers with scaled column chunks so dynamic loads/stores stay aligned without raising VREG pressure.
  num_slices = step_rows // _NUM_SUBLANES
  max_chunk_tiles = max(1, _NUM_SUBLANES // num_slices)
  col_chunk_tiles = math.gcd(num_col_tiles, max_chunk_tiles)
  col_chunk = col_chunk_tiles * _NUM_LANES
  num_col_chunks = num_col_tiles // col_chunk_tiles

  s_in = jnp.broadcast_to(s_f32.reshape(1, dim), (_NUM_SUBLANES, dim))
  x_block_shape = (eff_block_m, dim)
  s_block_shape = (_NUM_SUBLANES, dim)

  def _fwd_kernel_2d(count_ref, *refs):
    if has_weights:
      x_ref, s_ref, w_ref, o_ref, w_scratch_ref = refs
      w_scratch_ref[...] = _unpack_weights_to_rows(w_ref[...], eff_block_m)
    else:
      x_ref, s_ref, o_ref = refs
      w_scratch_ref = None

    pid = pl.program_id(0)
    n_valid = count_ref[0]
    inv_dim_f32 = jnp.asarray(inv_dim, jnp.float32)
    sub_iota = lax.broadcasted_iota(jnp.int32, (_NUM_SUBLANES, _NUM_LANES), 0)

    @pl.loop(0, eff_block_m // step_rows)
    def _sub_step(sub_idx):
      r0 = pl.multiple_of(sub_idx * step_rows, step_rows)
      valids = tuple((pid * eff_block_m + r0 + h * _NUM_SUBLANES + sub_iota) < n_valid for h in range(num_slices))
      valids_c = tuple(_tile_2d_cols(v, col_chunk_tiles) for v in valids)

      sq_accs = [jnp.zeros((_NUM_SUBLANES, col_chunk), jnp.float32) for _ in range(num_slices)]
      for c in range(num_col_chunks):
        c0 = c * col_chunk
        x_slices = _split_2d_slices(x_ref[pl.ds(r0, step_rows), c0 : c0 + col_chunk], num_slices)
        s_c = s_ref[:, c0 : c0 + col_chunk]
        for h in range(num_slices):
          x_h = jnp.where(valids_c[h], x_slices[h], jnp.zeros((), x_ref.dtype))
          sf_h = _round_to_dtype_f32(x_h.astype(jnp.float32) * s_c, x_ref.dtype)
          sq_accs[h] = sq_accs[h] + lax.square(sf_h)

      rstds_c = []
      for h in range(num_slices):
        sq_128 = _sum_2d_col_tiles(sq_accs[h], col_chunk_tiles)
        row_sq = jnp.broadcast_to(jnp.sum(sq_128, axis=-1, keepdims=True), (_NUM_SUBLANES, _NUM_LANES))
        rstds_c.append(_tile_2d_cols(lax.rsqrt(row_sq * inv_dim_f32 + epsilon), col_chunk_tiles))

      ws_c = (
          tuple(
              _tile_2d_cols(
                  jnp.where(valids[h], w_scratch_ref[pl.ds(r0 + h * _NUM_SUBLANES, _NUM_SUBLANES), :], 0.0),
                  col_chunk_tiles,
              )
              for h in range(num_slices)
          )
          if w_scratch_ref is not None
          else None
      )

      for c in range(num_col_chunks):
        c0 = c * col_chunk
        x_slices = _split_2d_slices(x_ref[pl.ds(r0, step_rows), c0 : c0 + col_chunk], num_slices)
        s_c = s_ref[:, c0 : c0 + col_chunk]
        out_slices = []
        for h in range(num_slices):
          x_h = jnp.where(valids_c[h], x_slices[h], jnp.zeros((), x_ref.dtype))
          sf_h = _round_to_dtype_f32(x_h.astype(jnp.float32) * s_c, x_ref.dtype)
          norm_h = (sf_h * rstds_c[h]).astype(x_ref.dtype)
          out_h = (norm_h.astype(jnp.float32) * ws_c[h]).astype(x_ref.dtype) if ws_c is not None else norm_h
          out_slices.append(jnp.where(valids_c[h], out_h, jnp.zeros((), x_ref.dtype)))
        o_ref[pl.ds(r0, step_rows), c0 : c0 + col_chunk] = (
            out_slices[0] if num_slices == 1 else jnp.concatenate(out_slices, axis=0)
        )

  in_specs = [
      pl.BlockSpec(x_block_shape, _x_index_map_2d),
      pl.BlockSpec(s_block_shape, _s_index_map_2d),
  ]
  inputs = [x_in, s_in]
  scratch_shapes = []
  if w_in is not None:
    in_specs.append(pl.BlockSpec((_NUM_SUBLANES, eff_block_m), _w_index_map))
    inputs.append(w_in)
    scratch_shapes.append(pltpu.VMEM((eff_block_m, _NUM_LANES), jnp.float32))

  out_padded = pl.pallas_call(
      _fwd_kernel_2d,
      out_shape=jax.ShapeDtypeStruct(x_in.shape, x_in.dtype, manual_axis_type=out_mat),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(num_steps,),
          in_specs=in_specs,
          out_specs=pl.BlockSpec(x_block_shape, _x_index_map_2d),
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=vmem_limit,
      ),
      name="fused_ragged_post_expert_norm_fwd",
  )(count_1d, *inputs)
  return out_padded[:orig_cap] if pad_m > 0 else out_padded


def _pallas_bwd(
    expert_out: jax.Array,
    scale: jax.Array,
    count: jax.Array,
    sorted_weights: jax.Array | None,
    g: jax.Array,
    *,
    epsilon: float,
    block_m: int,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
  """1-pass HBM spill-free Pallas VMEM backward over valid rows `[0, count)`."""
  orig_cap = expert_out.shape[0]
  is_3d = expert_out.ndim == 3
  dim = expert_out.shape[1] * (expert_out.shape[2] if is_3d else 1)
  num_col_tiles = dim // _NUM_LANES
  has_weights = sorted_weights is not None
  step_rows = _NUM_SUBLANES if is_3d else _sublane_step_rows(expert_out.dtype, g.dtype)
  eff_block_m, vmem_limit = _select_block_m_and_vmem_limit(
      block_m,
      dim=dim,
      x_itemsize=jnp.dtype(expert_out.dtype).itemsize,
      is_3d=is_3d,
      has_weights=has_weights,
      is_bwd=True,
      block_m_align=step_rows,
  )
  aligned_cap = max(eff_block_m, pl.cdiv(max(orig_cap, 1), eff_block_m) * eff_block_m)
  pad_m = aligned_cap - orig_cap

  x_in = jnp.pad(expert_out, ((0, pad_m),) + ((0, 0),) * (expert_out.ndim - 1)) if pad_m > 0 else expert_out
  g_in = jnp.pad(g, ((0, pad_m),) + ((0, 0),) * (g.ndim - 1)) if pad_m > 0 else g

  s_f32 = _centered_scale_fp32(scale)
  w_in = None
  if sorted_weights is not None:
    w_f32 = sorted_weights.astype(jnp.float32)
    if pad_m > 0:
      w_f32 = jnp.pad(w_f32, (0, pad_m))
    w_in = jnp.broadcast_to(w_f32[None, :], (_NUM_SUBLANES, aligned_cap))

  count_1d = jnp.reshape(jnp.clip(jnp.asarray(count, jnp.int32), 0, orig_cap), (1,))
  # Always run >= 1 step so empty shards (`count == 0`) deterministically zero-initialize `d_scale`.
  safe_steps = jnp.maximum(pl.cdiv(count_1d[0], eff_block_m), 1)
  inv_dim = 1.0 / float(dim)

  g_mat = getattr(jax.typeof(g), "manual_axis_type", None)
  if g_mat is not None and (g_mat.unreduced or g_mat.reduced):
    raise NotImplementedError(
        "fused_ragged_post_expert_norm backward does not support cotangent with "
        f"unreduced={sorted(g_mat.unreduced)} or reduced={sorted(g_mat.reduced)} manual axes."
    )
  out_mat = _union_manual_axis_type(expert_out, scale, count, g, sorted_weights)

  if is_3d:
    col_chunks = _col_chunk_ranges_3d(num_col_tiles)
    s_in = s_f32.reshape(1, num_col_tiles, _NUM_LANES)
    x_block_shape = (eff_block_m, num_col_tiles, _NUM_LANES)
    s_block_shape = (1, num_col_tiles, _NUM_LANES)

    def _bwd_kernel_3d(count_ref, *refs):
      if has_weights:
        x_ref, g_ref, s_ref, w_ref, dx_ref, ds_out_ref, dw_ref, ds_acc_ref, w_scratch_ref, dw_scratch_ref = refs
        w_scratch_ref[...] = _unpack_weights_to_rows(w_ref[...], eff_block_m)
      else:
        x_ref, g_ref, s_ref, dx_ref, ds_out_ref, ds_acc_ref = refs
        dw_ref = w_scratch_ref = dw_scratch_ref = None

      pid = pl.program_id(0)
      n_valid = count_ref[0]
      inv_dim_f32 = jnp.asarray(inv_dim, jnp.float32)
      sub_iota = lax.broadcasted_iota(jnp.int32, (_NUM_SUBLANES, _NUM_LANES), 0)

      @pl.when(pid == 0)
      def _init_acc():
        for c0, chunk_t in col_chunks:
          col_sl = slice(None) if len(col_chunks) == 1 else pl.ds(c0, chunk_t)
          ds_acc_ref[:, col_sl, :] = jnp.zeros((1, chunk_t, _NUM_LANES), jnp.float32)

      @pl.loop(0, eff_block_m // _NUM_SUBLANES)
      def _sub_step(sub_idx):
        r0 = pl.multiple_of(sub_idx * _NUM_SUBLANES, _NUM_SUBLANES)
        valid_8 = (pid * eff_block_m + r0 + sub_iota) < n_valid
        valid_3d = jnp.expand_dims(valid_8, axis=1)

        if w_scratch_ref is not None:
          w_8 = jnp.where(valid_8, w_scratch_ref[pl.ds(r0, _NUM_SUBLANES), :], 0.0)
          w_3d = jnp.expand_dims(w_8, axis=1)
        else:
          w_3d = None

        # Sweep 1: Accumulate `sq = sum(sf^2)` and `d_rstd = sum(d_norm * sf)` in `(<=8)`-tile registers (`0` spills)!
        sq_128 = jnp.zeros((_NUM_SUBLANES, _NUM_LANES), jnp.float32)
        drstd_128 = jnp.zeros((_NUM_SUBLANES, _NUM_LANES), jnp.float32)
        for c0, chunk_t in col_chunks:
          col_sl = slice(None) if len(col_chunks) == 1 else pl.ds(c0, chunk_t)
          x_c = jnp.where(valid_3d, x_ref[pl.ds(r0, _NUM_SUBLANES), col_sl, :], jnp.zeros((), x_ref.dtype))
          g_c = jnp.where(valid_3d, g_ref[pl.ds(r0, _NUM_SUBLANES), col_sl, :], jnp.zeros((), g_ref.dtype))
          s_c = s_ref[:, col_sl, :]
          sf_c = _round_to_dtype_f32(x_c.astype(jnp.float32) * s_c, x_ref.dtype)
          g_c_f32 = g_c.astype(jnp.float32)
          d_norm_c = _round_to_dtype_f32(g_c_f32 * w_3d, x_ref.dtype) if w_3d is not None else g_c_f32
          sq_128 = sq_128 + jnp.sum(lax.square(sf_c), axis=1)
          drstd_128 = drstd_128 + jnp.sum(d_norm_c * sf_c, axis=1)

        sq_sum = jnp.broadcast_to(jnp.sum(sq_128, axis=-1, keepdims=True), (_NUM_SUBLANES, _NUM_LANES))
        d_rstd_8 = jnp.broadcast_to(jnp.sum(drstd_128, axis=-1, keepdims=True), (_NUM_SUBLANES, _NUM_LANES))
        var_eps_8 = sq_sum * inv_dim_f32 + epsilon
        rstd_8 = lax.rsqrt(var_eps_8)
        rstd_3d = jnp.expand_dims(rstd_8, axis=1)
        d_var_eps_8 = d_rstd_8 * (-0.5 * lax.div(rstd_8, var_eps_8))
        c_mean_3d = jnp.expand_dims(d_var_eps_8 * (2.0 * inv_dim_f32), axis=1)

        # Sweep 2: Compute `dx`, `dw`, and accumulate `(1, <=8, 128)` `ds_acc_ref` using pure VPU `vadd`!
        dw_128 = jnp.zeros((_NUM_SUBLANES, _NUM_LANES), jnp.float32) if dw_scratch_ref is not None else None
        for c0, chunk_t in col_chunks:
          col_sl = slice(None) if len(col_chunks) == 1 else pl.ds(c0, chunk_t)
          x_c = jnp.where(valid_3d, x_ref[pl.ds(r0, _NUM_SUBLANES), col_sl, :], jnp.zeros((), x_ref.dtype))
          g_c = jnp.where(valid_3d, g_ref[pl.ds(r0, _NUM_SUBLANES), col_sl, :], jnp.zeros((), g_ref.dtype))
          s_c = s_ref[:, col_sl, :]
          x_c_f32 = x_c.astype(jnp.float32)
          sf_c = _round_to_dtype_f32(x_c_f32 * s_c, x_ref.dtype)
          g_c_f32 = g_c.astype(jnp.float32)
          if dw_128 is not None:
            norm_f32_c = _round_to_dtype_f32(sf_c * rstd_3d, x_ref.dtype)
            dw_128 = dw_128 + jnp.sum(g_c_f32 * norm_f32_c, axis=1)
          d_norm_c = _round_to_dtype_f32(g_c_f32 * w_3d, x_ref.dtype) if w_3d is not None else g_c_f32
          du_c = jnp.where(valid_3d, _round_to_dtype_f32(d_norm_c * rstd_3d + c_mean_3d * sf_c, x_ref.dtype), 0.0)
          dx_c = jnp.where(valid_3d, (du_c * s_c).astype(x_ref.dtype), jnp.zeros((), x_ref.dtype))
          ds_step_c = jnp.sum(du_c * x_c_f32, axis=0, keepdims=True)
          dx_ref[pl.ds(r0, _NUM_SUBLANES), col_sl, :] = dx_c
          ds_acc_ref[:, col_sl, :] = ds_acc_ref[:, col_sl, :] + ds_step_c

        if dw_scratch_ref is not None and dw_128 is not None:
          dw_sum = jnp.broadcast_to(jnp.sum(dw_128, axis=-1, keepdims=True), (_NUM_SUBLANES, _NUM_LANES))
          dw_scratch_ref[pl.ds(r0, _NUM_SUBLANES), :] = jnp.where(valid_8, dw_sum, 0.0)

      if dw_ref is not None and dw_scratch_ref is not None:
        dw_ref[...] = _pack_rows_to_weights(dw_scratch_ref[...], eff_block_m)

      for c0, chunk_t in col_chunks:
        col_sl = slice(None) if len(col_chunks) == 1 else pl.ds(c0, chunk_t)
        ds_out_ref[:, col_sl, :] = ds_acc_ref[:, col_sl, :]

    in_specs = [
        pl.BlockSpec(x_block_shape, _x_index_map_3d),
        pl.BlockSpec(x_block_shape, _x_index_map_3d),
        pl.BlockSpec(s_block_shape, _s_index_map_3d),
    ]
    inputs = [x_in, g_in, s_in]
    scratch_shapes = [pltpu.VMEM(s_block_shape, jnp.float32)]
    if w_in is not None:
      in_specs.append(pl.BlockSpec((_NUM_SUBLANES, eff_block_m), _w_index_map))
      inputs.append(w_in)
      scratch_shapes.append(pltpu.VMEM((eff_block_m, _NUM_LANES), jnp.float32))
      scratch_shapes.append(pltpu.VMEM((eff_block_m, _NUM_LANES), jnp.float32))

    out_shapes = [
        jax.ShapeDtypeStruct(x_in.shape, x_in.dtype, manual_axis_type=out_mat),
        jax.ShapeDtypeStruct(s_block_shape, jnp.float32, manual_axis_type=out_mat),
    ]
    out_specs = [
        pl.BlockSpec(x_block_shape, _x_index_map_3d),
        pl.BlockSpec(s_block_shape, _s_index_map_3d),
    ]
    if sorted_weights is not None:
      out_shapes.append(jax.ShapeDtypeStruct((_NUM_SUBLANES, aligned_cap), jnp.float32, manual_axis_type=out_mat))
      out_specs.append(pl.BlockSpec((_NUM_SUBLANES, eff_block_m), _w_index_map))

    outs = pl.pallas_call(
        _bwd_kernel_3d,
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(safe_steps,),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=(pltpu.ARBITRARY,),
            vmem_limit_bytes=vmem_limit,
        ),
        name="fused_ragged_post_expert_norm_bwd",
    )(count_1d, *inputs)

    if sorted_weights is not None:
      dx_padded, ds_3d, dw_sublanes = outs
      valid_orig = jnp.arange(orig_cap, dtype=jnp.int32) < count_1d[0]
      dw = jnp.where(valid_orig, dw_sublanes[0, :orig_cap], 0.0).astype(sorted_weights.dtype)
    else:
      dx_padded, ds_3d = outs
      dw = None

    dx = dx_padded[:orig_cap] if pad_m > 0 else dx_padded
    dscale = ds_3d.reshape(scale.shape)
    return dx, dscale, dw

  # 2D `[cap, dim]` backward path with 2-sweep register-tiled loop (`0` VMEM spills).
  # Step by the active TPU's sublane tiling so dynamic loads/stores stay aligned across tiling widths.
  num_slices = step_rows // _NUM_SUBLANES
  max_chunk_tiles = max(1, _NUM_SUBLANES // num_slices)
  col_chunk_tiles = math.gcd(num_col_tiles, max_chunk_tiles)
  col_chunk = col_chunk_tiles * _NUM_LANES
  num_col_chunks = num_col_tiles // col_chunk_tiles

  s_in = jnp.broadcast_to(s_f32.reshape(1, dim), (_NUM_SUBLANES, dim))
  x_block_shape = (eff_block_m, dim)
  s_block_shape = (_NUM_SUBLANES, dim)

  def _bwd_kernel_2d(count_ref, *refs):
    if has_weights:
      x_ref, g_ref, s_ref, w_ref, dx_ref, ds_out_ref, dw_ref, ds_acc_ref, w_scratch_ref, dw_scratch_ref = refs
      w_scratch_ref[...] = _unpack_weights_to_rows(w_ref[...], eff_block_m)
    else:
      x_ref, g_ref, s_ref, dx_ref, ds_out_ref, ds_acc_ref = refs
      dw_ref = w_scratch_ref = dw_scratch_ref = None

    pid = pl.program_id(0)
    n_valid = count_ref[0]
    inv_dim_f32 = jnp.asarray(inv_dim, jnp.float32)
    sub_iota = lax.broadcasted_iota(jnp.int32, (_NUM_SUBLANES, _NUM_LANES), 0)

    @pl.when(pid == 0)
    def _init_acc():
      for c in range(num_col_chunks):
        c0 = c * col_chunk
        ds_acc_ref[:, c0 : c0 + col_chunk] = jnp.zeros((_NUM_SUBLANES, col_chunk), jnp.float32)

    def _row_stats(sq_acc_h, drstd_acc_h):
      sq_s = jnp.broadcast_to(
          jnp.sum(_sum_2d_col_tiles(sq_acc_h, col_chunk_tiles), axis=-1, keepdims=True),
          (_NUM_SUBLANES, _NUM_LANES),
      )
      dr_s = jnp.broadcast_to(
          jnp.sum(_sum_2d_col_tiles(drstd_acc_h, col_chunk_tiles), axis=-1, keepdims=True),
          (_NUM_SUBLANES, _NUM_LANES),
      )
      ve = sq_s * inv_dim_f32 + epsilon
      rs = lax.rsqrt(ve)
      cm = dr_s * (-0.5 * lax.div(rs, ve)) * (2.0 * inv_dim_f32)
      return _tile_2d_cols(rs, col_chunk_tiles), _tile_2d_cols(cm, col_chunk_tiles)

    @pl.loop(0, eff_block_m // step_rows)
    def _sub_step(sub_idx):
      r0 = pl.multiple_of(sub_idx * step_rows, step_rows)
      valids = tuple((pid * eff_block_m + r0 + h * _NUM_SUBLANES + sub_iota) < n_valid for h in range(num_slices))
      valids_c = tuple(_tile_2d_cols(v, col_chunk_tiles) for v in valids)

      ws_c = (
          tuple(
              _tile_2d_cols(
                  jnp.where(valids[h], w_scratch_ref[pl.ds(r0 + h * _NUM_SUBLANES, _NUM_SUBLANES), :], 0.0),
                  col_chunk_tiles,
              )
              for h in range(num_slices)
          )
          if w_scratch_ref is not None
          else None
      )

      sq_accs = [jnp.zeros((_NUM_SUBLANES, col_chunk), jnp.float32) for _ in range(num_slices)]
      drstd_accs = [jnp.zeros((_NUM_SUBLANES, col_chunk), jnp.float32) for _ in range(num_slices)]
      for c in range(num_col_chunks):
        c0 = c * col_chunk
        x_slices = _split_2d_slices(x_ref[pl.ds(r0, step_rows), c0 : c0 + col_chunk], num_slices)
        g_slices = _split_2d_slices(g_ref[pl.ds(r0, step_rows), c0 : c0 + col_chunk], num_slices)
        s_c = s_ref[:, c0 : c0 + col_chunk]
        for h in range(num_slices):
          x_h = jnp.where(valids_c[h], x_slices[h], jnp.zeros((), x_ref.dtype))
          g_h = jnp.where(valids_c[h], g_slices[h], jnp.zeros((), g_ref.dtype)).astype(jnp.float32)
          sf_h = _round_to_dtype_f32(x_h.astype(jnp.float32) * s_c, x_ref.dtype)
          dn_h = _round_to_dtype_f32(g_h * ws_c[h], x_ref.dtype) if ws_c is not None else g_h
          sq_accs[h] = sq_accs[h] + lax.square(sf_h)
          drstd_accs[h] = drstd_accs[h] + dn_h * sf_h

      stats = [_row_stats(sq_accs[h], drstd_accs[h]) for h in range(num_slices)]
      rstds_c = [st[0] for st in stats]
      c_means_c = [st[1] for st in stats]

      dw_accs = (
          [jnp.zeros((_NUM_SUBLANES, col_chunk), jnp.float32) for _ in range(num_slices)]
          if dw_scratch_ref is not None
          else None
      )
      for c in range(num_col_chunks):
        c0 = c * col_chunk
        x_slices = _split_2d_slices(x_ref[pl.ds(r0, step_rows), c0 : c0 + col_chunk], num_slices)
        g_slices = _split_2d_slices(g_ref[pl.ds(r0, step_rows), c0 : c0 + col_chunk], num_slices)
        s_c = s_ref[:, c0 : c0 + col_chunk]
        dx_slices = []
        ds_delta = ds_acc_ref[:, c0 : c0 + col_chunk]
        for h in range(num_slices):
          x_h_f32 = jnp.where(valids_c[h], x_slices[h], jnp.zeros((), x_ref.dtype)).astype(jnp.float32)
          g_h = jnp.where(valids_c[h], g_slices[h], jnp.zeros((), g_ref.dtype)).astype(jnp.float32)
          sf_h = _round_to_dtype_f32(x_h_f32 * s_c, x_ref.dtype)
          if dw_accs is not None:
            dw_accs[h] = dw_accs[h] + g_h * _round_to_dtype_f32(sf_h * rstds_c[h], x_ref.dtype)
          dn_h = _round_to_dtype_f32(g_h * ws_c[h], x_ref.dtype) if ws_c is not None else g_h
          du_h = jnp.where(valids_c[h], _round_to_dtype_f32(dn_h * rstds_c[h] + c_means_c[h] * sf_h, x_ref.dtype), 0.0)
          dx_slices.append(jnp.where(valids_c[h], (du_h * s_c).astype(x_ref.dtype), jnp.zeros((), x_ref.dtype)))
          ds_delta = ds_delta + du_h * x_h_f32
        dx_ref[pl.ds(r0, step_rows), c0 : c0 + col_chunk] = (
            dx_slices[0] if num_slices == 1 else jnp.concatenate(dx_slices, axis=0)
        )
        ds_acc_ref[:, c0 : c0 + col_chunk] = ds_delta

      if dw_scratch_ref is not None and dw_accs is not None:
        for h in range(num_slices):
          dw_sum = jnp.broadcast_to(
              jnp.sum(_sum_2d_col_tiles(dw_accs[h], col_chunk_tiles), axis=-1, keepdims=True),
              (_NUM_SUBLANES, _NUM_LANES),
          )
          dw_scratch_ref[pl.ds(r0 + h * _NUM_SUBLANES, _NUM_SUBLANES), :] = jnp.where(valids[h], dw_sum, 0.0)

    if dw_ref is not None and dw_scratch_ref is not None:
      dw_ref[...] = _pack_rows_to_weights(dw_scratch_ref[...], eff_block_m)

    for c in range(num_col_chunks):
      c0 = c * col_chunk
      ds_out_ref[:, c0 : c0 + col_chunk] = ds_acc_ref[:, c0 : c0 + col_chunk]

  in_specs = [
      pl.BlockSpec(x_block_shape, _x_index_map_2d),
      pl.BlockSpec(x_block_shape, _x_index_map_2d),
      pl.BlockSpec(s_block_shape, _s_index_map_2d),
  ]
  inputs = [x_in, g_in, s_in]
  scratch_shapes = [pltpu.VMEM(s_block_shape, jnp.float32)]
  if w_in is not None:
    in_specs.append(pl.BlockSpec((_NUM_SUBLANES, eff_block_m), _w_index_map))
    inputs.append(w_in)
    scratch_shapes.append(pltpu.VMEM((eff_block_m, _NUM_LANES), jnp.float32))
    scratch_shapes.append(pltpu.VMEM((eff_block_m, _NUM_LANES), jnp.float32))

  out_shapes = [
      jax.ShapeDtypeStruct(x_in.shape, x_in.dtype, manual_axis_type=out_mat),
      jax.ShapeDtypeStruct(s_block_shape, jnp.float32, manual_axis_type=out_mat),
  ]
  out_specs = [
      pl.BlockSpec(x_block_shape, _x_index_map_2d),
      pl.BlockSpec(s_block_shape, _s_index_map_2d),
  ]
  if sorted_weights is not None:
    out_shapes.append(jax.ShapeDtypeStruct((_NUM_SUBLANES, aligned_cap), jnp.float32, manual_axis_type=out_mat))
    out_specs.append(pl.BlockSpec((_NUM_SUBLANES, eff_block_m), _w_index_map))

  outs = pl.pallas_call(
      _bwd_kernel_2d,
      out_shape=out_shapes,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(safe_steps,),
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=(pltpu.ARBITRARY,),
          vmem_limit_bytes=vmem_limit,
      ),
      name="fused_ragged_post_expert_norm_bwd",
  )(count_1d, *inputs)

  if sorted_weights is not None:
    dx_padded, ds_sublanes, dw_sublanes = outs
    valid_orig = jnp.arange(orig_cap, dtype=jnp.int32) < count_1d[0]
    dw = jnp.where(valid_orig, dw_sublanes[0, :orig_cap], 0.0).astype(sorted_weights.dtype)
  else:
    dx_padded, ds_sublanes = outs
    dw = None

  dx = dx_padded[:orig_cap] if pad_m > 0 else dx_padded
  dscale = jnp.sum(ds_sublanes, axis=0).reshape(scale.shape)
  return dx, dscale, dw


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5))
def _pallas_norm_with_vjp(
    expert_out: jax.Array,
    scale: jax.Array,
    count: jax.Array,
    sorted_weights: jax.Array | None,
    epsilon: float,
    block_m: int,
) -> jax.Array:
  return _pallas_fwd(expert_out, scale, count, sorted_weights, epsilon=epsilon, block_m=block_m)


def _pallas_norm_vjp_fwd(
    expert_out: jax.Array,
    scale: jax.Array,
    count: jax.Array,
    sorted_weights: jax.Array | None,
    epsilon: float,
    block_m: int,
):
  """Forward VJP rule for `_pallas_norm_with_vjp`."""
  out = _pallas_fwd(expert_out, scale, count, sorted_weights, epsilon=epsilon, block_m=block_m)
  return out, (expert_out, scale, count, sorted_weights)


def _pallas_norm_vjp_bwd(epsilon: float, block_m: int, res, g: jax.Array):
  """Backward VJP rule for `_pallas_norm_with_vjp`."""
  expert_out, scale, count, sorted_weights = res
  dx, dscale, dw = _pallas_bwd(
      expert_out,
      scale,
      count,
      sorted_weights,
      g,
      epsilon=epsilon,
      block_m=block_m,
  )
  dx = _match_cotangent_vma(dx, expert_out)
  dscale = _match_cotangent_vma(dscale, scale).astype(scale.dtype)
  if dw is not None and sorted_weights is not None:
    dw = _match_cotangent_vma(dw, sorted_weights)
  return dx, dscale, None, dw


_pallas_norm_with_vjp.defvjp(_pallas_norm_vjp_fwd, _pallas_norm_vjp_bwd)


def fused_ragged_post_expert_norm(
    expert_out: jax.Array,
    scale: jax.Array,
    count: jax.Array | int,
    *,
    sorted_weights: jax.Array | None = None,
    epsilon: float = 1e-8,
    block_m: int = 256,
    is_tpu: bool = True,
) -> jax.Array:
  """1-pass FWD + 1-pass BWD Pallas VMEM `MuseSparkInputScaledRMSNorm` over `[0, count)`.

  Args:
    expert_out: Ragged expert buffer of shape `[cap, D]` or `[cap, D // 128, 128]`.
    scale: Centered RMSNorm scale parameter of shape `[D]` (computes `(1.0 + scale).f32`).
    count: Scalar `int32` valid row count in `[0, cap]`. Rows `[count, cap)` are not
      visited by the Pallas dynamic grid (and partial tail blocks are masked in VMEM
      so uninitialized `NaN`/`Inf` values in `[count, cap)` never corrupt `rstd` or `d_scale`).
    sorted_weights: Optional `[cap]` `float32` per-row routing weights; when provided,
      multiplies `norm_out` by `sorted_weights` inside the same VMEM pass.
    epsilon: RMSNorm variance epsilon (`1e-8` in Muse Spark).
    block_m: Target rows per VMEM tile (aligned to `128`, default `256`; ~8 MiB fwd /
      ~12.5 MiB bwd double-buffered at `D=4096` bf16, automatically clamped down in
      multiples of `128` to fit TPU VMEM capacity).
    is_tpu: Explicit target-platform flag (`self.mesh.devices.flat[0].platform == "tpu"`).
      Uses pure-JAX reference when `False` without querying `jax.default_backend()` so
      CPU-hosted 256c AOT TPU compilation lowers the real Pallas TPU kernel.

  Returns:
    Normalized (and optionally routing-weight-scaled) buffer of `expert_out.shape`.
    On TPU (`is_tpu=True`), rows `[count, cap)` of the returned buffer (and of
    `dx` in backward) are left uninitialized, whereas `is_tpu=False` zeros them
    (`dw` is zeroed on `[count, cap)` in both paths). Consumers that read beyond
    `[0, count)` (e.g. whole-tensor reductions or quantization) must mask rows
    `>= count`.
  """
  if expert_out.ndim not in (2, 3):
    raise ValueError(f"expert_out must be 2D [cap, D] or 3D [cap, D//128, 128], got {expert_out.shape}.")
  count_arr = jnp.asarray(count, dtype=jnp.int32)
  _union_manual_axis_type(expert_out, scale, count_arr, sorted_weights)
  if not is_tpu:
    return _jax_reference_fwd(expert_out, scale, count_arr, sorted_weights, epsilon)
  return _pallas_norm_with_vjp(expert_out, scale, count_arr, sorted_weights, epsilon, block_m)
