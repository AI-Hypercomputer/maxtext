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

"""Ragged gather kernel implementation from tpu-inference."""
# Source from https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/sparse_core/ragged_gather.py

import functools
import numbers
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import numpy as np


def main_kernel(
    # Inputs.
    start_ref: jax.Ref,
    end_ref: jax.Ref,
    in_hbm_ref: jax.Ref,
    indices_hbm_ref: jax.Ref,
    weights_hbm_ref: jax.Ref,
    # Outputs.
    out_hbm_ref: jax.Ref,
    # Scratch.
    start_vmem_ref: jax.Ref,
    end_vmem_ref: jax.Ref,
    out_vmem_ref: jax.Ref,
    indices_vmem_ref: jax.Ref,
    weights_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    has_weights: bool,
):
  """Core ragged gather operation with per-row weighting."""
  tpu_info = pltpu.get_tpu_info()
  sc_info = tpu_info.sparse_core
  assert sc_info is not None
  num_simd_lanes = sc_info.num_lanes
  num_lanes = tpu_info.num_lanes
  hidden_size = in_hbm_ref.shape[-1]
  col_size = out_vmem_ref.shape[-1]
  num_cores = jax.lax.axis_size((core_axis_name, subcore_axis_name))
  block_size = num_simd_lanes * num_cores

  recv_sem = sem_ref.at[0]
  send_sem = sem_ref.at[1]

  # Read start and end tensor values.
  dma_list = []
  dma = pltpu.make_async_copy(start_ref.at[:1], start_vmem_ref.at[:1], recv_sem)
  dma_list.append(dma)
  dma = pltpu.make_async_copy(end_ref.at[:1], end_vmem_ref.at[:1], recv_sem)
  dma_list.append(dma)

  jax.tree.map(lambda x: x.start(), dma_list)
  jax.tree.map(lambda x: x.wait(), dma_list)

  # Calculate number of tiles to visit using start and end arrays.
  start = start_vmem_ref[...][0]
  end = end_vmem_ref[...][0]

  block_start = start // block_size
  block_end = pl.cdiv(end, block_size)
  num_blocks = block_end - block_start
  num_blocks = jnp.where(end == start, 0, num_blocks)
  aligned_start = block_start * block_size

  num_cols = pl.cdiv(hidden_size, col_size)

  @functools.partial(
      pltpu.emit_pipeline,
      grid=(num_blocks, num_cores, num_cols),
      core_axis_name=(core_axis_name, subcore_axis_name),
      dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL, pltpu.ARBITRARY),
      _explicit_indices=True,
  )
  def inner_kernel(step: pltpu.PipelineStep):
    block_id, core_id, col_id = step.index

    row_tile_start = aligned_start + block_id * block_size + core_id * num_simd_lanes
    col_tile_start = col_id * col_size

    @pl.when(col_id == 0)
    def _():
      pltpu.sync_copy(
          indices_hbm_ref.at[pl.ds(row_tile_start, num_simd_lanes)],
          indices_vmem_ref,
      )
      if has_weights:
        pltpu.sync_copy(
            weights_hbm_ref.at[pl.ds(row_tile_start, num_simd_lanes)],
            weights_vmem_ref,
        )

    # HBM to VMEM transfer.
    indices = indices_vmem_ref[...]
    if has_weights:
      weights = weights_vmem_ref[...]

    dtype = out_hbm_ref.dtype
    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits

    # To fetch only one sublane at a time, we need to use (packing, 128) layout.
    # But, the inputs are in (8, 128) layout and thus we need to perform
    # relayout. For 32-bits, this can be done with a simple reinterpretation,
    # but for other bitwidths, this is not possible. Therefore, we bitcast data
    # into 32-bits first to fetch packing number of rows per dma and later
    # perform bitwise unpacking / packing to obtain desired results.
    in_32b_hbm_ref = in_hbm_ref.bitcast(jnp.uint32)  # pyrefly: ignore[missing-attribute]
    out_32b_hbm_ref = out_hbm_ref.bitcast(jnp.uint32)  # pyrefly: ignore[missing-attribute]

    for col_vmem_start in range(0, col_size, num_lanes):
      col_hbm_start = col_tile_start + col_vmem_start
      for row_vmem in range(num_simd_lanes):
        row_hbm = indices[row_vmem] // packing
        pltpu.make_async_copy(
            in_32b_hbm_ref.at[row_hbm, pl.ds(col_hbm_start, num_lanes)],
            out_vmem_ref.at[row_vmem, pl.ds(col_vmem_start, num_lanes)],
            recv_sem,
        ).start()

    # VMEM to HBM transfer.
    # Use dynamic loop to minimize register spills.
    @pl.loop(0, col_size, step=num_lanes)
    @jax.named_scope("dma_write_loop")
    def dma_write_loop(col_vmem_start):
      col_hbm_start = col_tile_start + col_vmem_start

      # Wait for data to be received.
      # NOTE: Because a single semaphore was used for all dma calls, we need
      # to make sure the order of the wait is the same as order of start.
      # Otherwise, a dma finish can trigger wrong dma wait to exit.
      for _ in range(num_simd_lanes):
        pltpu.make_async_copy(
            in_32b_hbm_ref.at[0, :num_lanes],
            out_vmem_ref.at[0, :num_lanes],
            recv_sem,
        ).wait()

      # If multiple elements are packed in single 32-bits, extract the desired
      # elements and reorder them.
      # NOMUTANTS(LCR): Shift-hoisted specialization equivalent to `elif packing > 1` below; keeps bf16 HLO unchanged.
      if packing == 4:
        # 8-bit payloads (e.g. float8_e4m3fn bitcast as uint8): precompute shifts/mask outside the col loop
        # while leaving the default bf16 (packing == 2) Mosaic body untouched for HLO neutrality.
        # NOMUTANTS(AOR): Executed inside the TPU SparseCore Mosaic kernel; verified bit-for-bit on TPU7x.
        rshifts = [(indices[r] % packing) * dtype_bits for r in range(num_simd_lanes)]
        mask_u32 = jnp.uint32((1 << dtype_bits) - 1)
        for col_compute_offset in range(0, num_lanes, num_simd_lanes):
          col_slice = pl.ds(col_vmem_start + col_compute_offset, num_simd_lanes)

          out = None
          # NOMUTANTS(SBR): Executed inside the TPU SparseCore Mosaic kernel; verified bit-for-bit on TPU7x.
          for row_src in range(num_simd_lanes):
            row_dst_pack = row_src % packing
            data = out_vmem_ref[row_src, col_slice]
            data = jnp.bitwise_and(jnp.bitwise_right_shift(data, rshifts[row_src]), mask_u32)

            if row_dst_pack == 0:
              out = data
            else:
              assert out is not None
              out = jnp.bitwise_or(out, jnp.bitwise_left_shift(data, row_dst_pack * dtype_bits))

            if row_dst_pack == packing - 1:
              row_dst = row_src // packing
              out_vmem_ref[row_dst, col_slice] = out
      elif packing > 1:
        for col_compute_offset in range(0, num_lanes, num_simd_lanes):
          col_slice = pl.ds(col_vmem_start + col_compute_offset, num_simd_lanes)

          out = None
          for row_src in range(num_simd_lanes):
            row_src_pack = indices[row_src] % packing
            row_dst_pack = row_src % packing

            rightshift_bits = row_src_pack * dtype_bits
            leftshift_bits = row_dst_pack * dtype_bits

            # Load data from vmem.
            data = out_vmem_ref[row_src, col_slice]

            # Right shift to make first n bits stores target data.
            data = jnp.bitwise_right_shift(data, rightshift_bits)
            # Mask out unwanted bits.
            data = jnp.bitwise_and(data, 2**dtype_bits - 1)
            # Left shift data into the target bit location.
            data = jnp.bitwise_left_shift(data, leftshift_bits)

            if row_dst_pack == 0:
              out = data
            else:
              assert out is not None
              out = jnp.bitwise_or(out, data)

            if row_dst_pack == packing - 1:
              # Store packed data into correct position.
              row_dst = row_src // packing
              out_vmem_ref[row_dst, col_slice] = out

      # Apply per-row weights after unpacking if needed.
      # For packing == 1 (float32), we can apply directly.
      # For packing > 1 (bf16), the data is already packed; we apply below.
      if has_weights:
        if packing == 1:
          # float32 path: data is already in float32 layout, one row per sublane.
          for col_compute_offset in range(0, num_lanes, num_simd_lanes):
            col_slice = pl.ds(col_vmem_start + col_compute_offset, num_simd_lanes)
            for row_vmem in range(num_simd_lanes):
              data = out_vmem_ref[row_vmem, col_slice]
              data_f32 = jax.lax.bitcast_convert_type(data, jnp.float32)
              data_f32 = data_f32 * weights[row_vmem]
              out_vmem_ref[row_vmem, col_slice] = jax.lax.bitcast_convert_type(data_f32, jnp.uint32)
        else:
          # bf16 path: data is packed, packing=2. Each packed row contains 2
          # bf16 values from consecutive source rows. We need to unpack each
          # bf16 to float32, multiply by its weight, then repack.
          for col_compute_offset in range(0, num_lanes, num_simd_lanes):
            col_slice = pl.ds(col_vmem_start + col_compute_offset, num_simd_lanes)
            for row_dst in range(num_simd_lanes // packing):
              packed_data = out_vmem_ref[row_dst, col_slice]
              result = jnp.zeros_like(packed_data)
              for sub in range(packing):
                row_src = row_dst * packing + sub
                # Extract the sub-element.
                shift_right = sub * dtype_bits
                shift_left = sub * dtype_bits
                elem = jnp.bitwise_right_shift(packed_data, shift_right)
                elem = jnp.bitwise_and(elem, 2**dtype_bits - 1)
                # Convert bf16 bits to float32 for weighting.
                # bf16 is stored in the lower 16 bits; shift to upper 16 for
                # bitcast to float32.
                elem_f32 = jnp.bitwise_left_shift(elem, 16)
                elem_f32 = jax.lax.bitcast_convert_type(elem_f32, jnp.float32)
                elem_f32 = elem_f32 * weights[row_src]
                # Convert back: bitcast float32 -> uint32, shift right 16 to
                # get bf16 bits, then shift left to target position.
                elem_u32 = jax.lax.bitcast_convert_type(elem_f32, jnp.uint32)
                elem_bf16 = jnp.bitwise_right_shift(elem_u32, 16)
                elem_bf16 = jnp.bitwise_and(elem_bf16, 2**dtype_bits - 1)
                elem_bf16 = jnp.bitwise_left_shift(elem_bf16, shift_left)
                result = jnp.bitwise_or(result, elem_bf16)
              out_vmem_ref[row_dst, col_slice] = result

      # Start dma write.
      for row_vmem in range(num_simd_lanes // packing):
        row_hbm = row_tile_start // packing + row_vmem
        pltpu.make_async_copy(
            out_vmem_ref.at[row_vmem, pl.ds(col_vmem_start, num_lanes)],
            out_32b_hbm_ref.at[row_hbm, pl.ds(col_hbm_start, num_lanes)],
            send_sem,
        ).start()

    # Wait for dma write to finish.
    for _ in range(0, col_size, num_lanes):
      for _ in range(num_simd_lanes // packing):
        pltpu.make_async_copy(
            out_vmem_ref.at[0, :num_lanes],
            out_32b_hbm_ref.at[0, :num_lanes],
            send_sem,
        ).wait()

  inner_kernel()  # pylint: disable=no-value-for-parameter


def get_cost_estimate(
    out_size: int,
    hidden_size: int,
    dtype_bytes: int,
    has_weights: bool,
    flops_override: int = -1,
    bytes_accessed_override: int = -1,
) -> pl.CostEstimate:
  """Returns a cost estimate for the ragged gather kernel.

  The ragged gather is primarily a data-movement kernel: it gathers rows from
  an input table according to an index array.  When ``has_weights`` is True an
  additional element-wise multiply is performed.

  Args:
    out_size: Number of output rows (after padding).
    hidden_size: Number of columns in the input / output.
    dtype_bytes: Size of one element in bytes (e.g. 2 for bf16, 4 for f32).
    has_weights: Whether per-row weighting is applied.
    flops_override: If > 0, use this value as the flop count instead of
      auto-computing.  -1 (default) means auto-compute.
    bytes_accessed_override: If > 0, use this value as bytes_accessed instead
      of auto-computing.  -1 (default) means auto-compute.
    use_single_sparsecore: Static bool flag. When True, launch the kernel
      on 1 SparseCore instead of all SparseCores.

  Returns:
    A ``pl.CostEstimate`` suitable for XLA scheduling.
  """
  # Flops: one multiply per element when weighting is enabled.
  if flops_override > 0:
    flops = flops_override
  else:
    flops = out_size * hidden_size if has_weights else 0

  if bytes_accessed_override > 0:
    bytes_accessed = bytes_accessed_override
  else:
    # Bytes accessed:
    #   read  – gathered input rows + indices (int32) + optional weights (f32)
    #   write – output rows
    bytes_in = out_size * hidden_size * dtype_bytes  # input rows read
    bytes_in += out_size * 4  # indices (int32)
    if has_weights:
      bytes_in += out_size * 4  # weights (float32)
    bytes_out = out_size * hidden_size * dtype_bytes  # output rows written
    bytes_accessed = bytes_in + bytes_out

  return pl.CostEstimate(
      flops=flops,
      bytes_accessed=bytes_accessed,
      transcendentals=0,
  )


def _fallback_implementation(
    x: jax.Array,
    indices: jax.Array,
    weights: jax.Array | None = None,
    has_weights: bool = False,
) -> jax.Array:
  """Fallback to (non-ragged) JAX implementation for ragged gather."""
  out = x[indices]
  if has_weights:
    out = out * weights[:, None]  # pyrefly: ignore[unsupported-operation]
  return out


def calculate_col_size(hidden_size: int) -> int:
  """Calculate col size for ragged gather kernel."""
  tpu_info = pltpu.get_tpu_info()
  sc_info = tpu_info.sparse_core
  assert sc_info is not None
  num_lanes = tpu_info.num_lanes
  num_simd_lanes = sc_info.num_lanes

  match tpu_info.chip_version:
    case 6:
      target_bytes = (256 * 1024) * 0.9
    case 7:
      target_bytes = (512 * 1024) * 0.9
    case _:
      target_bytes = (128 * 1024) * 0.9

  base_bytes = num_simd_lanes * hidden_size * (32 // 8)
  num_cols = 1

  while pl.cdiv(base_bytes, num_cols * num_lanes) * num_lanes > target_bytes:
    num_cols += 1
  return pl.cdiv(hidden_size, (num_cols * num_lanes)) * num_lanes


@functools.partial(
    jax.jit,
    static_argnames=(
        "has_weights",
        "enforce_fallback",
        "flops_override",
        "bytes_accessed_override",
        "use_single_sparsecore",
    ),
)
def ragged_gather(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
    weights: jax.Array | None = None,
    has_weights: bool = False,
    enforce_fallback: bool = False,
    flops_override: int = -1,
    bytes_accessed_override: int = -1,
    use_single_sparsecore: bool = False,
) -> jax.Array:
  """Perform gather on indices within dynamic array start and end.

  Args:
    x: 2D input array of shape ``(input_size, hidden_size)``.
    indices: 1D array of gather indices.
    start: Scalar or 1D array indicating the start of the valid range.
    end: Scalar or 1D array indicating the end of the valid range.
    weights: Optional 1D array of per-row weights. When provided, each
      gathered row is multiplied by its corresponding weight inside the
      kernel, avoiding an extra HBM read-write pass.
    has_weights: Static bool flag indicating whether ``weights`` should be
      applied. Must be ``True`` when ``weights`` is not ``None``.
    enforce_fallback: Static bool flag. When ``True``, unconditionally use the
      JAX reference implementation instead of the SparseCore kernel.
      When ``False`` (default), use the SparseCore kernel and raise any error.
    flops_override: If > 0, use this value as the flop count instead of
      auto-computing.  -1 (default) means auto-compute.
    bytes_accessed_override: If > 0, use this value as bytes_accessed instead
      of auto-computing.  -1 (default) means auto-compute.
    use_single_sparsecore: Static bool flag. When True, launch the kernel
      on 1 SparseCore instead of all SparseCores.

  Returns:
    Gathered output of shape ``(indices_size, hidden_size)``.
  """

  assert x.ndim == 2, "Ragged gather only supports 2d inputs."
  assert indices.ndim == 1, "Ragged gather only supports 1d indices."

  # TODO(b/522341181): this is a workaround to avoid unexpected type mismatch
  if jnp.ndim(start) == 0:
    start = jnp.repeat(start, 2)
  elif start.shape == (1,):
    start = jnp.pad(start, (0, 1))

  if jnp.ndim(end) == 0:
    end = jnp.repeat(end, 2)
  elif end.shape == (1,):
    end = jnp.pad(end, (0, 1))

  dtype = x.dtype
  dtype_bits = jax.dtypes.itemsize_bits(dtype)
  if dtype_bits == 8 and has_weights:
    raise NotImplementedError("8-bit ragged_gather with weights is not supported.")

  # Guard against eager initialization on non-TPU hardware (e.g. during CPU tests).
  # pltpu.get_tpu_info() expects TPU hardware and will crash if executed on CPU.
  if enforce_fallback or not pltpu.is_tpu_device():
    return _fallback_implementation(x, indices, weights, has_weights)

  sc_info = pltpu.get_tpu_info().sparse_core
  if sc_info is None:
    # Sparse core is not available. Use JAX reference.
    return _fallback_implementation(x, indices, weights, has_weights)

  hidden_size = x.shape[-1]
  out_size = indices.size

  num_simd_lanes = sc_info.num_lanes
  num_sc_cores = 1 if use_single_sparsecore else sc_info.num_cores
  num_cores = num_sc_cores * sc_info.num_subcores
  block_size = num_simd_lanes * num_cores
  col_size = calculate_col_size(hidden_size)

  # Pad to align to the block size.
  out_pad_size = pl.cdiv(out_size, block_size) * block_size - out_size
  indices = jnp.pad(indices, ((0, out_pad_size)))

  if has_weights:
    weights = jnp.pad(weights, ((0, out_pad_size)), constant_values=1.0)  # pyrefly: ignore[bad-argument-type]
  else:
    # Provide a dummy weights array; the kernel won't use it.
    weights = jnp.ones((out_size + out_pad_size,), dtype=jnp.float32)

  aligned_hidden_size = pl.cdiv(hidden_size, col_size) * col_size

  # SparseCore TC-tiled bitcast to uint32 supports 8-bit payloads cleanly via uint8 reinterpretation.
  use_u8_bitcast = dtype_bits == 8 and not has_weights and dtype != jnp.uint8
  kernel_dtype = jnp.uint8 if use_u8_bitcast else dtype
  x_in = jax.lax.bitcast_convert_type(x, jnp.uint8) if use_u8_bitcast else x
  if dtype_bits == 8:
    # Ensure input leading dim is a multiple of 32 (4-way packing * 8 sublanes) for 32-bit memref bitcast.
    in_pad = (-x_in.shape[0]) % 32
    if in_pad:
      x_in = jnp.pad(x_in, ((0, in_pad), (0, 0)))

  vector_mesh = plsc.VectorSubcoreMesh(
      num_cores=num_sc_cores,
      num_subcores=sc_info.num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  out = pl.kernel(
      functools.partial(
          main_kernel,
          core_axis_name=vector_mesh.core_axis_name,
          subcore_axis_name=vector_mesh.subcore_axis_name,
          has_weights=has_weights,
      ),
      out_type=jax.ShapeDtypeStruct((out_size + out_pad_size, aligned_hidden_size), kernel_dtype),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=True,
      ),
      cost_estimate=get_cost_estimate(
          out_size=out_size + out_pad_size,
          hidden_size=aligned_hidden_size,
          dtype_bytes=dtype_bits // 8,
          has_weights=has_weights,
          flops_override=flops_override,
          bytes_accessed_override=bytes_accessed_override,
      ),
      scratch_types=[
          pltpu.VMEM((num_simd_lanes,), jnp.int32),
          pltpu.VMEM((num_simd_lanes,), jnp.int32),
          pltpu.VMEM((num_simd_lanes, col_size), jnp.uint32),
          pltpu.VMEM((num_simd_lanes,), jnp.int32),
          pltpu.VMEM((num_simd_lanes,), jnp.float32),
          pltpu.SemaphoreType.DMA((2,)),
      ],
      mesh=vector_mesh,
      name="sc_ragged_gather",
  )(start, end, x_in, indices, weights)[:out_size, :hidden_size]
  if use_u8_bitcast:
    out = jax.lax.bitcast_convert_type(out, dtype)
  return out


_MAX_I32 = (1 << 31) - 1
_SC_GATHER_1D_TILE_ELEMS = 1024
_SC_GATHER_1D_VMEM_FRACTION = 0.85


def _as_scalar_i32(x: jax.Array | int | np.integer, upper: int) -> jax.Array:
  """Coerces a scalar or size-1 integer to a stopped scalar int32 clamped to ``[0, upper]`` without wraparound."""
  if not isinstance(x, jax.Array) and isinstance(x, numbers.Integral):
    return jax.lax.stop_gradient(jnp.int32(max(0, min(int(x), upper))))
  arr = jax.lax.stop_gradient(jnp.asarray(x))
  if arr.size != 1:
    raise ValueError(f"Expected a scalar or size-1 integer array, got shape {arr.shape}.")
  arr = jnp.reshape(arr, ())
  if arr.dtype.itemsize < 4:
    # Cast narrow integers to int32 before clipping so `upper` never wraps mod 2**8 or 2**16.
    arr = arr.astype(jnp.int32)
  return jnp.clip(arr, 0, upper).astype(jnp.int32)


def _merge_manual_axis_type(*xs: jax.Array | None):
  """Returns a ManualAxisType covering the union of varying manual axes across ``xs``."""
  mats = []
  for x in xs:
    if x is not None:
      mat = getattr(jax.typeof(x), "manual_axis_type", None)
      if mat is not None:
        mats.append(mat)
  if not mats:
    return None
  unreduced = frozenset().union(*(getattr(m, "unreduced", frozenset()) for m in mats))
  reduced = frozenset().union(*(getattr(m, "reduced", frozenset()) for m in mats))
  if unreduced or reduced:
    raise NotImplementedError(
        f"ragged_gather_1d does not support unreduced={sorted(unreduced)} or reduced={sorted(reduced)} manual axes."
    )
  varying = frozenset().union(*(getattr(m, "varying", frozenset()) for m in mats))
  return jax.sharding.ManualAxisType(varying=varying)


def _normalize_indices_i32(indices: jax.Array, num_tokens: int) -> jax.Array:
  """Converts integer ``indices`` to stopped ``int32`` without narrow-dtype wraparound."""
  if indices.dtype == jnp.int32:
    return jax.lax.stop_gradient(indices)
  if indices.dtype.itemsize < 4:
    # Narrow integer types (int8/uint8/int16/uint16) fit losslessly in int32;
    # cast before clipping so `num_tokens - 1` never wraps modulo 2**8 or 2**16.
    return jax.lax.stop_gradient(indices.astype(jnp.int32))
  # Wide or unsigned 32+ bit types (uint32/int64/uint64) can exceed int32 max;
  # clip in the source dtype (where `num_tokens - 1` fits without wrapping)
  # before casting to int32.
  return jax.lax.stop_gradient(jnp.clip(indices, 0, num_tokens - 1).astype(jnp.int32))


def _gather_1d_fallback(
    table: jax.Array,
    indices: jax.Array,
    cap: int,
    valid_start: jax.Array | None,
    valid_end: jax.Array | None,
    src_offset: jax.Array | None,
    fill_value: float,
) -> jax.Array:
  """Pure-JAX reference implementation of ``ragged_gather_1d``."""
  table_sg = jax.lax.stop_gradient(table)
  fill = jax.lax.stop_gradient(jnp.asarray(fill_value, dtype=table_sg.dtype))
  if cap == 0:
    return jax.lax.stop_gradient(jnp.empty((0,), dtype=table_sg.dtype))
  if table_sg.shape[0] == 0:
    return jax.lax.stop_gradient(jnp.broadcast_to(fill, (cap,)))
  num_tokens = table_sg.shape[0]
  indices_i32 = _normalize_indices_i32(indices, num_tokens)
  if src_offset is not None:
    src_off = _as_scalar_i32(src_offset, indices_i32.shape[0])
    window_indices = jax.lax.dynamic_slice_in_dim(
        jnp.pad(indices_i32, (0, cap)),
        src_off,
        cap,
        axis=0,
    )
  else:
    window_indices = indices_i32
  if valid_start is None and valid_end is None:
    safe_ids = jnp.clip(window_indices, 0, num_tokens - 1)
    return jax.lax.stop_gradient(table_sg[safe_ids])
  iota = jnp.arange(cap, dtype=jnp.int32)
  v_start = jnp.int32(0) if valid_start is None else _as_scalar_i32(valid_start, cap)
  v_end = jnp.int32(cap) if valid_end is None else _as_scalar_i32(valid_end, cap)
  valid = (iota >= v_start) & (iota < v_end)
  safe_ids = jnp.where(valid, jnp.clip(window_indices, 0, num_tokens - 1), 0)
  return jax.lax.stop_gradient(jnp.where(valid, table_sg[safe_ids], fill))


def ragged_gather_1d(
    table: jax.Array,
    indices: jax.Array,
    cap: int,
    *,
    valid_start: jax.Array | None = None,
    valid_end: jax.Array | None = None,
    src_offset: jax.Array | None = None,
    fill_value: float = 0.0,
    use_single_sparsecore: bool = False,
    enforce_fallback: bool = False,
) -> jax.Array:
  """Gathers a 1D slice/table on SparseCore via VMEM-staged ``plsc.load_gather``.

  For output position ``i`` in ``[0, cap)``:
  - When ``valid_start <= i < valid_end`` (defaults ``0`` and ``cap``), returns
    ``table[clip(windowed_indices[i], 0, num_tokens - 1)]``.
  - Otherwise, returns ``fill_value`` cast to ``table.dtype``.

  When ``src_offset`` is provided, ``windowed_indices`` matches
  ``jax.lax.dynamic_slice_in_dim(jnp.pad(indices, (0, cap)), offset, cap, axis=0)``
  with ``offset`` clamped to ``[0, indices.shape[0]]``. When ``src_offset`` is
  ``None``, ``indices`` must have shape ``(cap,)``.

  For ``bfloat16`` inputs, the table is packed 2 values per ``int32`` word in
  SparseCore VMEM (little-endian low=even, high=odd) to halve VMEM footprint,
  unpacked to IEEE-754 ``float32`` bit patterns in ``int32`` output, and cast
  back via ``.astype(jnp.bfloat16)``. Note the TPU ``float32 -> bfloat16``
  subnormal flush-to-zero (FTZ) caveat: every normal ``bfloat16`` value
  (``|x| >= 2**-126 ~= 1.175e-38``), ``+/-0.0``, ``+/-inf``, and ``+qNaN`` is
  bit-exact, while subnormal ``bfloat16`` inputs flush to ``+/-0.0`` (quantization
  scale generators clamp zero/subnormal scales away from this regime).
  For ``float32`` inputs, raw 32-bit patterns are preserved bit-exactly.

  All outputs are wrapped in ``jax.lax.stop_gradient`` so differentiation/remat
  never attempts to differentiate through the SparseCore kernel. Falls back to
  a pure-JAX implementation on non-TPU hosts, chips without SparseCore,
  unsupported dtypes, empty inputs, tables exceeding the SparseCore VMEM
  budget, or padded/windowed lengths exceeding signed ``int32`` range. Raises
  ``ValueError`` if ``cap`` or ``indices.shape[0]`` exceeds signed ``int32``,
  and ``NotImplementedError`` for ``unreduced`` or ``reduced`` manual axes.

  Args:
    table: 1D input table of shape ``(num_tokens,)`` (``bfloat16`` or ``float32``
      for the SparseCore kernel; other dtypes use the fallback).
    indices: 1D integer index array of shape ``(total_slots,)`` (or ``(cap,)``
      when ``src_offset`` is ``None``).
    cap: Static non-negative output length.
    valid_start: Optional scalar start of the valid output range (inclusive).
    valid_end: Optional scalar end of the valid output range (exclusive).
    src_offset: Optional scalar starting offset into zero-padded ``indices``.
    fill_value: Fill value for output positions outside ``[valid_start, valid_end)``.
    use_single_sparsecore: If True, launch on 1 SparseCore instead of all cores.
    enforce_fallback: If True, unconditionally use the pure-JAX fallback.

  Returns:
    Non-differentiable 1D array of shape ``(cap,)`` and dtype ``table.dtype``.
  """
  if cap < 0:
    raise ValueError(f"cap must be non-negative, got {cap}.")
  if table.ndim != 1:
    raise ValueError(f"ragged_gather_1d expects a 1D table, got shape {table.shape}.")
  if indices.ndim != 1:
    raise ValueError(f"ragged_gather_1d expects 1D indices, got shape {indices.shape}.")
  if src_offset is None and indices.shape != (cap,):
    raise ValueError(f"Expected indices.shape == ({cap},) when src_offset is None, got {indices.shape}.")
  if cap > _MAX_I32 or indices.shape[0] > _MAX_I32:
    raise ValueError(f"cap ({cap}) and indices.shape[0] ({indices.shape[0]}) must fit in int32 (<= {_MAX_I32}).")

  num_tokens = table.shape[0]
  if (
      enforce_fallback
      or table.dtype not in (jnp.bfloat16, jnp.float32)
      or num_tokens == 0
      or indices.shape[0] == 0
      or cap == 0
      or not pltpu.is_tpu_device()
  ):
    return _gather_1d_fallback(table, indices, cap, valid_start, valid_end, src_offset, fill_value)

  is_bf16 = table.dtype == jnp.bfloat16
  packing = 2 if is_bf16 else 1
  # Tables of at most one packed 32-bit word (`num_tokens <= 2` for bf16, `<= 1`
  # for f32) collapse `plsc.load_gather`'s index expression to a static splat of
  # 0 (triggering a SparseCore backend bug on some builds); the pure-JAX path is
  # also simpler and avoids kernel launch overhead for tiny tables.
  if num_tokens <= packing:
    return _gather_1d_fallback(table, indices, cap, valid_start, valid_end, src_offset, fill_value)

  sc_info = pltpu.get_tpu_info().sparse_core
  if sc_info is None:
    return _gather_1d_fallback(table, indices, cap, valid_start, valid_end, src_offset, fill_value)

  num_lanes = sc_info.num_lanes
  num_subcores = sc_info.num_subcores
  # Keep DMA slices aligned to both the SC SIMD width and the DMA granule size.
  dma_align = pl.cdiv(sc_info.dma_granule_size_bytes, 4 * num_lanes) * num_lanes
  table_align = packing * dma_align
  table_pad_len = pl.cdiv(num_tokens, table_align) * table_align
  table_packed_len = table_pad_len // packing

  tile_elems = _SC_GATHER_1D_TILE_ELEMS if cap >= _SC_GATHER_1D_TILE_ELEMS else pl.cdiv(cap, dma_align) * dma_align
  has_src_offset = src_offset is not None
  ids_vmem_len = (tile_elems + dma_align) if has_src_offset else tile_elems

  table_vmem_bytes = table_packed_len * 4
  scratch_overhead_bytes = (dma_align + ids_vmem_len + 2 * tile_elems) * 4
  if table_vmem_bytes + scratch_overhead_bytes > int(sc_info.vmem_capacity_bytes * _SC_GATHER_1D_VMEM_FRACTION):
    return _gather_1d_fallback(table, indices, cap, valid_start, valid_end, src_offset, fill_value)

  orig_total_slots = indices.shape[0]
  cap_pad = pl.cdiv(cap, tile_elems) * tile_elems
  if has_src_offset:
    ids_pad_len = max(ids_vmem_len, pl.cdiv(orig_total_slots, dma_align) * dma_align)
  else:
    ids_pad_len = cap_pad
  if cap_pad > _MAX_I32 or ids_pad_len > _MAX_I32 or (has_src_offset and orig_total_slots + cap_pad > _MAX_I32):
    return _gather_1d_fallback(table, indices, cap, valid_start, valid_end, src_offset, fill_value)

  # Stop gradients on inputs before entering pl.kernel so autodiff / remat sees
  # no tangent tracers through the non-differentiable SparseCore custom call.
  table_sg = jax.lax.stop_gradient(table)
  table_pad = jnp.pad(table_sg, (0, table_pad_len - num_tokens)) if table_pad_len > num_tokens else table_sg
  if is_bf16:
    table_i32 = jax.lax.bitcast_convert_type(table_pad.reshape((table_packed_len, 2)), jnp.int32)
  else:
    table_i32 = jax.lax.bitcast_convert_type(table_pad, jnp.int32)

  num_tiles = cap_pad // tile_elems
  ids_base = _normalize_indices_i32(indices, num_tokens)
  ids_i32 = jnp.pad(ids_base, (0, ids_pad_len - orig_total_slots)) if ids_pad_len > orig_total_slots else ids_base

  v_start_clamped = jnp.int32(0) if valid_start is None else _as_scalar_i32(valid_start, cap)
  v_end_clamped = jnp.int32(cap) if valid_end is None else _as_scalar_i32(valid_end, cap)
  src_off_clamped = _as_scalar_i32(src_offset, orig_total_slots) if src_offset is not None else jnp.int32(0)
  if is_bf16:
    fill_bf16 = jax.lax.stop_gradient(jnp.asarray(fill_value, dtype=jnp.bfloat16))
    fill_u16 = jax.lax.bitcast_convert_type(fill_bf16, jnp.uint16)
    fill_bits = jax.lax.bitcast_convert_type(
        jax.lax.shift_left(fill_u16.astype(jnp.uint32), jnp.uint32(16)),
        jnp.int32,
    )
  else:
    fill_f32 = jax.lax.stop_gradient(jnp.asarray(fill_value, dtype=jnp.float32))
    fill_bits = jax.lax.bitcast_convert_type(fill_f32, jnp.int32)

  meta = (
      jnp.zeros((dma_align,), dtype=jnp.int32)
      .at[0]
      .set(v_start_clamped)
      .at[1]
      .set(v_end_clamped)
      .at[2]
      .set(src_off_clamped)
      .at[3]
      .set(fill_bits)
  )

  num_sc_cores = 1 if use_single_sparsecore else sc_info.num_cores
  total_subcores = num_sc_cores * num_subcores
  max_dma_start_val = ids_pad_len - ids_vmem_len

  mesh = plsc.VectorSubcoreMesh(
      num_cores=num_sc_cores,
      num_subcores=num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )

  def _kernel(
      meta_hbm_ref,
      table_hbm_ref,
      ids_hbm_ref,
      out_hbm_ref,
      meta_vmem_ref,
      table_vmem_ref,
      ids_vmem_ref,
      out_vmem_ref,
      fill_vmem_ref,
      sem_ref,
  ):
    subcore_id = jax.lax.axis_index("subcore") if num_subcores > 1 else jnp.int32(0)
    core_id = jax.lax.axis_index("core") if num_sc_cores > 1 else jnp.int32(0)
    gid = core_id * num_subcores + subcore_id

    dma_meta = pltpu.make_async_copy(meta_hbm_ref, meta_vmem_ref, sem_ref.at[0])
    dma_table = pltpu.make_async_copy(table_hbm_ref, table_vmem_ref, sem_ref.at[1])
    dma_meta.start()
    dma_table.start()
    dma_meta.wait()

    meta_vec = meta_vmem_ref[...]
    v_start = meta_vec[0]
    v_end = meta_vec[1]
    src_off = meta_vec[2]
    fill_b = meta_vec[3]

    # Populate fill_vmem_ref while the larger table DMA completes in the background.
    fill_v = jnp.broadcast_to(fill_b, (num_lanes,))

    @pl.loop(0, tile_elems, step=num_lanes)
    def _init_fill(off):
      fill_vmem_ref[pl.ds(off, num_lanes)] = fill_v

    dma_table.wait()

    iota = jax.lax.iota(jnp.int32, num_lanes)
    zero_v = jnp.zeros((num_lanes,), dtype=jnp.int32)
    one_v = jnp.ones((num_lanes,), dtype=jnp.int32)
    shift16_v = jnp.full((num_lanes,), 16, dtype=jnp.int32)
    mask_hi16_v = jnp.full((num_lanes,), -65536, dtype=jnp.int32)  # 0xFFFF0000
    max_tok_v = jnp.full((num_lanes,), num_tokens - 1, dtype=jnp.int32)
    v_start_v = jnp.broadcast_to(v_start, (num_lanes,))
    v_end_v = jnp.broadcast_to(v_end, (num_lanes,))
    orig_total_slots_v = jnp.full((num_lanes,), orig_total_slots, dtype=jnp.int32)
    max_ids_vmem_idx_v = jnp.full((num_lanes,), ids_vmem_len - 1, dtype=jnp.int32)
    max_dma_start = jnp.int32(max_dma_start_val)
    empty_range = v_start >= v_end

    def _decode_table_bits(safe_ids: jax.Array) -> jax.Array:
      if is_bf16:
        word = plsc.load_gather(table_vmem_ref, [jax.lax.shift_right_arithmetic(safe_ids, one_v)])
        is_even = (safe_ids & one_v) == zero_v
        return jnp.where(
            is_even,
            jax.lax.shift_left(word, shift16_v),
            word & mask_hi16_v,
        )
      return plsc.load_gather(table_vmem_ref, [safe_ids])

    @pl.loop(0, pl.cdiv(num_tiles, total_subcores))
    def _tile_loop(step):
      tile_idx = step * total_subcores + gid

      @pl.when(tile_idx < num_tiles)
      def _process_tile():
        tile_start = tile_idx * tile_elems
        tile_end = tile_start + tile_elems
        is_empty = empty_range | (tile_end <= v_start) | (tile_start >= v_end)

        @pl.when(is_empty)
        def _write_fill():
          pltpu.sync_copy(fill_vmem_ref, out_hbm_ref.at[pl.ds(tile_start, tile_elems)])

        @pl.when(~is_empty)
        def _gather_tile():
          if has_src_offset:
            src_pos = src_off + tile_start
            raw_aligned = (src_pos // dma_align) * dma_align
            dma_start = jnp.minimum(raw_aligned, max_dma_start)
            pltpu.sync_copy(ids_hbm_ref.at[pl.ds(dma_start, ids_vmem_len)], ids_vmem_ref)
            skew = src_pos - dma_start
            full_valid = (tile_start >= v_start) & (tile_end <= v_end) & (src_pos + tile_elems <= orig_total_slots)
          else:
            pltpu.sync_copy(ids_hbm_ref.at[pl.ds(tile_start, tile_elems)], ids_vmem_ref)
            src_pos = tile_start
            skew = jnp.int32(0)
            full_valid = (tile_start >= v_start) & (tile_end <= v_end)

          @pl.when(full_valid)
          def _fast_tile():
            @pl.loop(0, tile_elems, step=num_lanes)
            def _fast_chunk(off):
              if has_src_offset:
                tid = plsc.load_gather(ids_vmem_ref, [(skew + off) + iota])
              else:
                tid = ids_vmem_ref[pl.ds(off, num_lanes)]
              safe_ids = jnp.minimum(jnp.maximum(tid, zero_v), max_tok_v)
              out_vmem_ref[pl.ds(off, num_lanes)] = _decode_table_bits(safe_ids)

          @pl.when(~full_valid)
          def _masked_tile():
            @pl.loop(0, tile_elems, step=num_lanes)
            def _masked_chunk(off):
              pos = (tile_start + off) + iota
              valid = (pos >= v_start_v) & (pos < v_end_v)
              if has_src_offset:
                g = (src_pos + off) + iota
                in_bounds = g < orig_total_slots_v
                v_idx = jnp.minimum(jnp.maximum((skew + off) + iota, zero_v), max_ids_vmem_idx_v)
                tid = jnp.where(
                    in_bounds,
                    plsc.load_gather(ids_vmem_ref, [v_idx]),
                    zero_v,
                )
              else:
                tid = ids_vmem_ref[pl.ds(off, num_lanes)]
              safe_ids = jnp.where(
                  valid,
                  jnp.minimum(jnp.maximum(tid, zero_v), max_tok_v),
                  zero_v,
              )
              bits = _decode_table_bits(safe_ids)
              out_vmem_ref[pl.ds(off, num_lanes)] = jnp.where(valid, bits, fill_v)

          pltpu.sync_copy(out_vmem_ref, out_hbm_ref.at[pl.ds(tile_start, tile_elems)])

  out_mat = _merge_manual_axis_type(table, indices, valid_start, valid_end, src_offset)
  out_type_kwargs = {"manual_axis_type": out_mat} if out_mat is not None else {}
  bytes_accessed = total_subcores * table_packed_len * 4 + cap_pad * 8
  out_i32 = pl.kernel(
      _kernel,
      out_type=jax.ShapeDtypeStruct((cap_pad,), jnp.int32, **out_type_kwargs),
      scratch_types=[
          pltpu.VMEM((dma_align,), jnp.int32),
          pltpu.VMEM((table_packed_len,), jnp.int32),
          pltpu.VMEM((ids_vmem_len,), jnp.int32),
          pltpu.VMEM((tile_elems,), jnp.int32),
          pltpu.VMEM((tile_elems,), jnp.int32),
          pltpu.SemaphoreType.DMA((2,)),
      ],
      mesh=mesh,
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=False,
          disable_bounds_checks=True,
      ),
      cost_estimate=pl.CostEstimate(
          flops=0,
          bytes_accessed=bytes_accessed,
          transcendentals=0,
      ),
      name="sc_ragged_gather_1d",
  )(meta, table_i32, ids_i32)

  out_f32 = jax.lax.bitcast_convert_type(out_i32[:cap], jnp.float32)
  out = out_f32.astype(jnp.bfloat16) if is_bf16 else out_f32
  return jax.lax.stop_gradient(out)
