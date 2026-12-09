# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Forked from:
# https://github.com/openxla/tokamax/blob/a1105e7513c4cc8604bad5627d099dcf09430ca1/tokamax/_src/ops/ragged_dot/pallas_mosaic_tpu_v2_gmm_kernel.py
#
# DEPRECATED: do not add new features to this fork. Add them to upstream Tokamax
# (tokamax/_src/ops/gmm_v2/) instead. MaxText is moving to the upstream gmm_v2/tgmm_v2
# kernels and this file will be deleted (b/560195193).
"""GMM kernel implemented using Pallas."""

from abc import ABC, abstractmethod
import dataclasses
import functools
from typing import Any, Callable, Tuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from maxtext.kernels.megablox import relayout

# Util.


def swigluoai(gate: jax.Array, up: jax.Array, *, alpha: float = 1.702, limit: float = 7.0) -> jax.Array:
  """Activation used in some models such as GPT-OSS."""

  gate = jnp.clip(gate, max=limit)
  up = jnp.clip(up, min=-limit, max=limit)
  glu = gate * jax.nn.sigmoid(alpha * gate)
  return (up + 1.0) * glu


def apply_act_fn(acc: jax.Array, fuse_act: str | None):
  """Applies a fused activation function to the accumulator.

  This function is used when an activation function is fused with the matrix
  multiplication. The input accumulator `acc` is expected to contain
  concatenated results for both the 'gate' and 'up' projections.

  Args:
    acc: The accumulator array, with the last dimension being 2 * tile_n.
    fuse_act: The name of the activation function to apply. Supported values are
      "silu", "gelu", and "swigluoai". If None, no activation is applied.

  Returns:
    The result of applying the activation function.

  Raises:
    NotImplementedError: If an unsupported `fuse_act` is provided.
  """

  if fuse_act is None:
    return acc

  acc_gate, acc_up = jnp.split(acc, 2, -1)
  match fuse_act:
    case "silu":
      return jax.nn.silu(acc_gate) * acc_up
    case "gelu":
      return jax.nn.gelu(acc_gate) * acc_up
    case "swigluoai":
      return swigluoai(acc_gate, acc_up)
    case _:
      raise NotImplementedError(f"Unsupported activation function: {fuse_act}")


def align_to(x, a):
  return pl.cdiv(x, a) * a


# Define data classes.


class RhsRef(ABC):
  """Abstract class that defines interfaces for rhs values."""

  @abstractmethod
  def get_weight(self, transpose_rhs: bool = False) -> jax.Array:
    ...

  @abstractmethod
  def get_scale(self) -> jax.Array:
    ...

  @abstractmethod
  def get_bias(self) -> jax.Array:
    ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightsRef(RhsRef):
  """Dataclass for a single weights."""

  weight: Any
  scale: Any | None
  bias: Any | None

  def get_weight(self, transpose_rhs: bool = False) -> jax.Array:
    del transpose_rhs
    return self.weight[...]

  def get_scale(self) -> jax.Array:
    assert self.scale is not None
    return self.scale[...]

  def get_bias(self) -> jax.Array:
    assert self.bias is not None
    return self.bias[...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FusedWeightsRef(RhsRef):
  """Dataclass for gate and up weights used in fused activation."""

  gate: WeightsRef
  up: WeightsRef

  def get_weight(self, transpose_rhs: bool = False) -> jax.Array:
    w_gate = self.gate.get_weight()
    w_up = self.up.get_weight()
    concat_axis = -2 if transpose_rhs else -1
    return jnp.concatenate([w_gate, w_up], axis=concat_axis)

  def get_scale(self) -> jax.Array:
    s_gate = self.gate.get_scale()
    s_up = self.up.get_scale()
    return jnp.concatenate([s_gate, s_up], axis=-1)

  def get_bias(self) -> jax.Array:
    b_gate = self.gate.get_bias()
    b_up = self.up.get_bias()
    return jnp.concatenate([b_gate, b_up], axis=-1)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class LhsRef:
  """Dataclass for the lhs value and its optional quantization scale.

  Unlike `rhs`, the lhs is passed to the kernel *unquantized*. When
  `scale` is provided, the kernel uses it to quantize the lhs (i.e.
  `qvalue = clip(lhs / scale)` and the result is multiplied back by `scale`).
  The scale's shape encodes the granularity (per-tensor `[1, 1]`; extensible to
  per-channel `[M, 1]` and sub-channel `[M, num_blocks]`).
  """

  value: Any
  scale: Any | None

  def get_value(self) -> jax.Array:
    return self.value[...]

  def get_scale(self) -> jax.Array:
    assert self.scale is not None
    return self.scale[...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
  gm_id_to_group_id: jax.Array
  gm_id_to_m_offset: jax.Array


@dataclasses.dataclass(frozen=True)
class TileSizes:
  tile_m: int
  tile_k: int
  tile_n: int


@dataclasses.dataclass(frozen=True)
class Dimensions:
  size_m: int
  size_k: int
  size_n: int
  size_group: int
  size_lhs_group: int
  size_lhs_sublane: int


@dataclasses.dataclass(frozen=True)
class InputConfigs:
  """Configuration parameters for input tensors."""

  quant_dtype: jnp.dtype | None
  quant_block_size: int | None
  dtype: jnp.dtype
  has_bias: bool = False
  # Whether a scale array accompanies this input. The *direction* is inferred
  # from the dtype relationship: when the input already arrives quantized
  # (dtype == quant_dtype) the scale dequantizes it (rhs); when it arrives
  # unquantized (dtype != quant_dtype) the scale quantizes it online (lhs).
  has_scale: bool = False
  # The operand is stored as [size_m, size // 128, 128] (one contiguous slab per
  # row) instead of [size_m, size]. The kernel DMAs 4D blocks and relayouts them
  # to 2D tiles inside VMEM (see relayout.py).
  is_3d: bool = False

  @property
  def should_use_external_scale(self) -> bool:
    # A scale is present but the input is not yet quantized
    # (dtype != quant_dtype). The kernel uses it to quantize the input online
    # and multiply the result by the scale after. This differs from an already
    # quantized input (dtype == quant_dtype), whose scale only dequantizes after
    # the matmul.
    return self.has_scale and self.quant_dtype is not None and self.dtype != self.quant_dtype

  @property
  def should_bitcast(self) -> bool:
    bits = jax.dtypes.itemsize_bits(self.dtype)
    return bits < 8

  @property
  def should_dequantize_before_matmul(self) -> bool:
    if not self.has_scale:
      return False
    assert self.quant_block_size is not None
    mxu_size = pltpu.get_tpu_info().mxu_column_size
    return self.quant_block_size < mxu_size

  @property
  def should_dequantize_after_matmul(self) -> bool:
    return self.has_scale and not self.should_dequantize_before_matmul


# Pipeline depth of each rhs ref on the paired-tiles path: as fast as triple buffering with less VMEM.
_PAIRED_RHS_BUFFERS = 2


@dataclasses.dataclass(frozen=True)
class GmmConfigs:
  """Full configuration details for GMM execution."""

  tiles: TileSizes
  dims: Dimensions
  lhs_cfgs: InputConfigs
  rhs_cfgs: InputConfigs
  out_dtype: jnp.dtype
  acc_dtype: jnp.dtype
  has_partial_sum: bool
  zero_init: bool
  fuse_act: str | None
  transpose_rhs: bool
  # Output is stored as [size_m, out_size_n // 128, 128] (one contiguous slab
  # per row); tiles are relayouted from [tile_m, tile_n] inside VMEM.
  out_is_3d: bool = False
  # Set by make_gmm_configs when gmm_v2's tail_chunks is on and the config
  # supports it: a tile with few valid rows runs as consecutive tail_chunk_m-row
  # tiles (inner_kernel).
  tail_chunks: bool = False
  # gmm_v2 only (see supports_paired_tiles): tiles of up to tile_m rows start at any offset and each grid step
  # covers two of them, each matmul'd against its group's rhs as on the unpaired path (bit-identical output).
  paired_tiles: bool = False
  # Paired-tiles path only: each metadata entry is a tile plus, when it fits paired_small_m positions, its group's
  # tail (see fill_metadata), so the tail reuses the tile's rhs block.
  paired_members: bool = False

  @property
  def tail_chunk_m(self) -> int:
    # On TPU7x, with tile_n of at least two MXU columns, Mosaic rounds a matmul
    # of this many rows as a tile_m-row matmul rounds those rows.
    return 256 if self.transpose_rhs else 128

  @property
  def max_tail_chunks(self) -> int:
    # Most chunks a tile runs as; tiles with more valid rows take the tile_m matmul.
    return self.tiles.tile_m // (2 * self.tail_chunk_m)

  @property
  def lhs_is_3d(self) -> bool:
    return self.lhs_cfgs.is_3d

  @property
  def lhs_tile_d0(self) -> int:
    assert self.lhs_is_3d
    return self.tiles.tile_k // pltpu.get_tpu_info().num_lanes

  @property
  def out_tile_d0(self) -> int:
    assert self.out_is_3d
    return self.tiles.tile_n // pltpu.get_tpu_info().num_lanes

  @property
  def lhs_window(self) -> bool:
    """3D lhs whose K tile is not a legal D0 block: DMA full-D0 slabs, relayout the K window in VMEM."""
    return self.lhs_is_3d and relayout.needs_window(self.lhs_tile_d0, self.dims.size_k // pltpu.get_tpu_info().num_lanes)

  @property
  def out_window(self) -> bool:
    """3D out whose N tile is not a legal D0 block: a full-D0 out slab stays resident across N.

    The grid is then (gm, n, k) instead of (n, gm, k), so every N tile of a gm
    tile is stored into the same VMEM slab before it is written back once.
    """
    return self.out_is_3d and relayout.needs_window(self.out_tile_d0, self.out_size_n // pltpu.get_tpu_info().num_lanes)

  @property
  def gm_axis(self) -> int:
    return 0 if self.out_window else 1

  @property
  def n_axis(self) -> int:
    return 1 if self.out_window else 0

  @property
  def lhs_chunk_d0(self) -> int | None:
    """D0 rows per in-VMEM relayout chunk for a large 3D lhs K tile (None: relayout the whole tile).

    Relayouting e.g. a [512, 7168] fp8 tile at once materializes it in VMEM; chunks
    of 1024 keep the relayout buffer small (the matmul accumulates across chunks).
    """
    if not self.lhs_is_3d or self.lhs_cfgs.quant_dtype is not None:
      return None
    if self.num_quant_blocks_per_tile_k != 1 or self.rhs_cfgs.should_dequantize_before_matmul:
      return None
    # 8-bit only: there the chunked accumulation matches one K-wide matmul (bit-exact
    # on some TPU generations, within ~1 bf16 ulp on others); bf16 matmuls round
    # noticeably differently across chunk boundaries.
    if jnp.dtype(self.lhs_cfgs.dtype).itemsize != 1 or jnp.dtype(self.rhs_cfgs.dtype).itemsize != 1:
      return None
    d0 = self.lhs_tile_d0
    if d0 <= 16 or d0 % 8:
      return None
    return 8

  @property
  def supports_paired_tiles(self) -> bool:
    """Whether gmm_v2 can run this config on the paired-tiles path."""
    return (
        not self.lhs_is_3d
        and not self.out_is_3d
        and self.lhs_cfgs.quant_dtype is None
        and not self.lhs_cfgs.has_scale
        and not self.rhs_cfgs.has_scale
        and not self.rhs_cfgs.has_bias
        and not self.rhs_cfgs.should_bitcast
        and not self.has_partial_sum
        and self.fuse_act is None
        and pl.cdiv(self.dims.size_k, self.tiles.tile_k) == 1
        and self.tiles.tile_m % self.dims.size_lhs_sublane == 0
        and self.dims.size_m >= 2 * self.tiles.tile_m + 2 * self.dims.size_lhs_sublane
    )

  @property
  def paired_small_m(self) -> int:
    """Rows of the small product of a short tile (see paired_inner_kernel)."""
    return 256 if self.transpose_rhs else 128

  @property
  def paired_use_small(self) -> bool:
    return self.tiles.tile_m >= 4 * self.paired_small_m

  @property
  def supports_paired_members(self) -> bool:
    return (
        self.supports_paired_tiles
        and self.paired_use_small
        and self.dims.size_m >= 2 * (self.tiles.tile_m + self.paired_small_m) + 2 * self.dims.size_lhs_sublane
    )

  @property
  def paired_block_rows(self) -> int:
    """Sublane rows of the paired path's lhs/out block (its BoundedSlice)."""
    sub = self.dims.size_lhs_sublane
    member_m = self.tiles.tile_m
    if self.paired_members:
      member_m += self.paired_small_m
    # Each member may spill into one more sublane row (see store_full_tile).
    return 2 * member_m // sub + 2

  def paired_tiles_vmem_bytes(self) -> int:
    """VMEM estimate of the paired-tiles path: two rhs refs, lhs/out blocks, f32 results, zero-init buffer."""
    tm, tk, tn = self.tiles.tile_m, self.tiles.tile_k, self.tiles.tile_n
    block_m = self.paired_block_rows * self.dims.size_lhs_sublane
    mxu_size = pltpu.get_tpu_info().mxu_column_size
    rhs_vmem = 2 * _PAIRED_RHS_BUFFERS * tk * tn * jnp.dtype(self.rhs_cfgs.dtype).itemsize
    lhs_vmem = 2 * block_m * tk * jnp.dtype(self.lhs_cfgs.dtype).itemsize
    out_vmem = 2 * block_m * tn * jnp.dtype(self.out_dtype).itemsize
    acc_vmem = 2 * tm * min(tn, mxu_size) * 4
    zero_vmem = 2 * 1024 * 1024 if self.zero_init else 0
    return rhs_vmem + lhs_vmem + out_vmem + acc_vmem + zero_vmem

  @property
  def num_quant_blocks_per_tile_k(self) -> int:
    return pl.cdiv(self.tiles.tile_k, self.rhs_cfgs.quant_block_size)  # pyrefly: ignore[no-matching-overload]

  @property
  def out_size_n(self) -> int:
    if self.fuse_act is None:
      return self.dims.size_n
    else:
      return self.dims.size_n // 2


TileFn = Callable[[Dimensions, InputConfigs, InputConfigs, int | None, str | None, bool], TileSizes]


class IndexMaps:
  """Index maps for GMM kernel."""

  def __init__(self, metadata_ref: MetadataRef, cfgs: GmmConfigs, num_gm: jax.Array):
    self.metadata_ref = metadata_ref
    self.cfgs = cfgs
    self.num_gm = num_gm

  def lhs_index_map(self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array):
    """Block index of the lhs tile (rows of the group tile, K block; 3D lhs blocks K along D0)."""
    m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_size = row_end - row_start

    if self.cfgs.lhs_is_3d:
      # Block is [rows, sublane, tile_d0, 128]: K is blocked along D0. A window
      # block covers the full D0 (the K window is relayouted from VMEM).
      return (pl.ds(row_start, row_size), 0, 0 if self.cfgs.lhs_window else k_id, 0)
    return (pl.ds(row_start, row_size), 0, k_id)

  def lhs_scale_index_map(self, _: jax.Array, gm_id: jax.Array, k_id: jax.Array):
    # Per-tensor scale: a single [1, 1] value shared across every tile, so the
    # block always reads index 0. Extension point: when the scale is per-channel
    # or sub-channel, tile the row axis like `lhs_index_map` (using gm_id) and
    # index the K-block axis from `k_id`.
    del gm_id, k_id
    return (0, 0)

  def rhs_weight_index_map(self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array):
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    if self.cfgs.transpose_rhs:
      return (group_id, n_id, k_id)
    return (group_id, k_id, n_id)

  def rhs_bias_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    return (group_id, 0, n_id)

  def rhs_scale_index_map(self, n_id: jax.Array, gm_id: jax.Array, k_id: jax.Array):
    group_id = self.metadata_ref.gm_id_to_group_id[gm_id]
    # Simply multiplying k_id by num_quant_blocks_per_tile_k will not work
    # since a single quant block could be shared along multiple k tile.
    k_row = k_id * self.cfgs.tiles.tile_k
    b_row = k_row // self.cfgs.rhs_cfgs.quant_block_size  # pyrefly: ignore[unsupported-operation]
    b_tile_id = b_row // self.cfgs.num_quant_blocks_per_tile_k
    return (group_id, b_tile_id, 0, n_id)

  def out_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
    """Calculates index map for the output tensor."""
    is_last_gm = gm_id == (self.num_gm - 1)
    m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    capped_row_end = m_end // self.cfgs.dims.size_lhs_sublane
    last_row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_end = jnp.where(is_last_gm, last_row_end, capped_row_end)
    row_size = row_end - row_start

    if self.cfgs.out_is_3d:
      return (pl.ds(row_start, row_size), 0, 0 if self.cfgs.out_window else n_id, 0)
    return (pl.ds(row_start, row_size), 0, n_id)

  def ps_index_map(self, n_id: jax.Array, gm_id: jax.Array, _: jax.Array):
    """Block index of the partial_sum tile; a 3D partial_sum (with a 3D out) is blocked like the out."""
    m_start = self.metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[gm_id + 1]

    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_size = row_end - row_start

    if self.cfgs.out_is_3d:
      return (pl.ds(row_start, row_size), 0, 0 if self.cfgs.out_window else n_id, 0)
    return (pl.ds(row_start, row_size), 0, n_id)

  # Paired-tiles path: grid step pair_id covers metadata entries 2 * pair_id and 2 * pair_id + 1.

  def lhs_pair_index_map(self, _: jax.Array, pair_id: jax.Array, k_id: jax.Array):
    m_start = self.metadata_ref.gm_id_to_m_offset[2 * pair_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[2 * pair_id + 2]
    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    return (pl.ds(row_start, row_end - row_start), 0, k_id)

  def rhs_pair_index_map(self, n_id: jax.Array, pair_id: jax.Array, k_id: jax.Array, *, member: int):
    group_id = self.metadata_ref.gm_id_to_group_id[2 * pair_id + member]
    if self.cfgs.transpose_rhs:
      return (group_id, n_id, k_id)
    return (group_id, k_id, n_id)

  def out_pair_index_map(self, n_id: jax.Array, pair_id: jax.Array, _: jax.Array):
    is_last = pair_id == (pl.cdiv(self.num_gm, 2) - 1)
    m_start = self.metadata_ref.gm_id_to_m_offset[2 * pair_id]
    m_end = self.metadata_ref.gm_id_to_m_offset[2 * pair_id + 2]
    row_start = m_start // self.cfgs.dims.size_lhs_sublane
    capped_row_end = m_end // self.cfgs.dims.size_lhs_sublane
    last_row_end = pl.cdiv(m_end, self.cfgs.dims.size_lhs_sublane)
    row_end = jnp.where(is_last, last_row_end, capped_row_end)
    return (pl.ds(row_start, row_end - row_start), 0, n_id)


def generate_block_specs(
    metadata_ref: MetadataRef, cfgs: GmmConfigs, num_gm: jax.Array
) -> Tuple[Tuple[LhsRef, WeightsRef, pl.BlockSpec | None], pl.BlockSpec]:
  """Generates block specs for the given lhs, rhs, and out refs."""

  index_map = IndexMaps(metadata_ref, cfgs, num_gm)
  bounded_slice_gm = pl.BoundedSlice(cfgs.tiles.tile_m // cfgs.dims.size_lhs_sublane)

  num_lanes = pltpu.get_tpu_info().num_lanes

  # Index maps take (n_id, gm_id, k_id); with out_window the grid is (gm, n, k).
  def _ordered(fn):
    if not cfgs.out_window:
      return fn
    return lambda gm_id, n_id, k_id: fn(n_id, gm_id, k_id)

  if cfgs.lhs_is_3d:
    lhs_d0 = cfgs.dims.size_k // num_lanes if cfgs.lhs_window else cfgs.lhs_tile_d0
    lhs_value_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, lhs_d0, num_lanes),
        _ordered(index_map.lhs_index_map),
    )
  else:
    # tail_chunks: triple-buffer the 2D lhs and out blocks too, so the shorter
    # steps' DMAs overlap the full tiles' matmuls.
    lhs_value_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_k),
        _ordered(index_map.lhs_index_map),
        pipeline_mode=pl.Buffered(3) if cfgs.tail_chunks else None,
    )
  lhs_scale_spec = None
  if cfgs.lhs_cfgs.has_scale:
    lhs_scale_spec = pl.BlockSpec(
        (1, 1),
        _ordered(index_map.lhs_scale_index_map),
    )
  lhs_block_spec = LhsRef(value=lhs_value_spec, scale=lhs_scale_spec)

  tile_k_rhs = cfgs.tiles.tile_k
  if cfgs.rhs_cfgs.should_bitcast:
    packing = pl.cdiv(32, jax.dtypes.itemsize_bits(cfgs.rhs_cfgs.dtype))
    tile_k_rhs //= packing

  rhs_tile_shape = (None, cfgs.tiles.tile_n, tile_k_rhs) if cfgs.transpose_rhs else (None, tile_k_rhs, cfgs.tiles.tile_n)
  rhs_weight_spec = pl.BlockSpec(
      rhs_tile_shape,
      _ordered(index_map.rhs_weight_index_map),
      # A full-K 3D lhs tile (e.g. a 512 x 7168 fp8 wi forward tile) needs VMEM for
      # the relayout; double-buffer the (large) rhs tile there.
      pipeline_mode=pl.Buffered(buffer_count=2 if cfgs.lhs_chunk_d0 is not None else 3),
  )
  rhs_scale_block_spec = rhs_bias_block_spec = ps_block_spec = None
  if cfgs.rhs_cfgs.has_bias:
    rhs_bias_block_spec = pl.BlockSpec(
        (None, 1, cfgs.tiles.tile_n),
        _ordered(index_map.rhs_bias_index_map),
    )
  if cfgs.rhs_cfgs.has_scale:
    rhs_scale_block_spec = pl.BlockSpec(
        (None, cfgs.num_quant_blocks_per_tile_k, 1, cfgs.tiles.tile_n),
        _ordered(index_map.rhs_scale_index_map),
    )

  if cfgs.has_partial_sum and cfgs.out_is_3d:
    ps_d0 = cfgs.out_size_n // num_lanes if cfgs.out_window else cfgs.out_tile_d0
    ps_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, ps_d0, num_lanes),
        _ordered(index_map.ps_index_map),
    )
  elif cfgs.has_partial_sum:
    ps_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
        _ordered(index_map.ps_index_map),
    )

  rhs_block_spec = WeightsRef(
      weight=rhs_weight_spec,
      scale=rhs_scale_block_spec,
      bias=rhs_bias_block_spec,
  )

  if cfgs.out_is_3d:
    out_d0 = cfgs.out_size_n // num_lanes if cfgs.out_window else cfgs.out_tile_d0
    out_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, out_d0, num_lanes),
        _ordered(index_map.out_index_map),
    )
  else:
    out_block_spec = pl.BlockSpec(
        (bounded_slice_gm, cfgs.dims.size_lhs_sublane, cfgs.tiles.tile_n),
        _ordered(index_map.out_index_map),
        pipeline_mode=pl.Buffered(3) if cfgs.tail_chunks else None,
    )

  return (lhs_block_spec, rhs_block_spec, ps_block_spec), out_block_spec


# Define kernels.


def inner_kernel(
    step: pltpu.PipelineStep,
    # In
    tiled_lhs_ref: LhsRef,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_k]
    tiled_rhs_ref: RhsRef,  # [tile_k, tile_n] or [tile_n, tile_k]
    # Partial Sum
    tiled_ps_ref: jax.Array | None,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    # Out
    tiled_out_ref: jax.Array,
    # [tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    # Scratch
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
    num_k: int,
):
  """Inner kernel invoked by emit_pipeline to perform matmul.

  tiled_lhs_ref and tiled_out_ref points to rows [m_start:m_end] of lhs and out.
  Additionally, m_start and m_end does not have to align with tile boundaries
  [m_offset:m_offset+tile_m]. Therefore, rows [m_offset:m_start] and
  [m_end:m_offset+tile_m] of tiled_lhs_ref and tiled_out_ref will contain
  invalid data and needs to be masked out.

  Args:
    step: PipelineStep containing current iteration indices.
    tiled_lhs_ref: Contains value lhs[m_start:m_end, k_start:k_end]
    tiled_rhs_ref: Contains the rhs tile for g_id. The tile is [tile_k, tile_n]
      normally and [tile_n, tile_k] when transpose_rhs is enabled.
    tiled_ps_ref: Optional reference to the tiled partial sum buffer.
    tiled_out_ref: Contains value out[m_start:m_end, n_start:n_end]
    partial_out_ref: Contains last size_lhs_sublane rows of the previous output.
      Will be initialized to zero if this is first tile for grid[n_id, :, :].
    acc_ref: Reference to the accumulator.
    metadata_ref: Reference to the metadata.
    cfgs: GmmConfigs.
    num_k: Total number of K tiles along grid axis 2.
  """

  # The refs, cfgs and row range default to the whole tile; tail_chunks
  # passes one chunk of the tile's rows as if it were a tile (see below).
  def _matmul(
      is_first_k_step: bool,
      is_last_k_step: bool,
      tiled_lhs_ref: LhsRef = tiled_lhs_ref,
      tiled_out_ref: Any = tiled_out_ref,
      cfgs: GmmConfigs = cfgs,
      m_range: tuple[jax.Array, jax.Array] | None = None,
  ):
    tpu_info = pltpu.get_tpu_info()
    mxu_size = tpu_info.mxu_column_size

    # Step 1: Input pre-processing.
    lhs_chunk_d0 = cfgs.lhs_chunk_d0
    if cfgs.lhs_window:
      # Block is [tile_m // sublane, sublane, D0, 128]; relayout the K window
      # k_id of the full-D0 slab into [tile_m, tile_k].
      tiled_lhs = relayout.load_3d_window_as_2d(
          tiled_lhs_ref.value,
          cfgs.tiles.tile_m,
          cfgs.lhs_tile_d0,
          step.index[2],
      )
    elif lhs_chunk_d0 is not None:
      tiled_lhs: Any = None  # Relayouted chunk by chunk in the matmul loop below.
    elif cfgs.lhs_is_3d:
      # Block is [tile_m // sublane, sublane, tile_d0, 128]; relayout into
      # [tile_m, tile_k] with tokens on sublanes.
      tiled_lhs = relayout.load_3d_as_2d(tiled_lhs_ref.value, cfgs.tiles.tile_m, cfgs.lhs_tile_d0)
    else:
      tiled_lhs = tiled_lhs_ref.get_value().reshape(-1, cfgs.tiles.tile_k)[...]
    tiled_rhs = tiled_rhs_ref.get_weight(transpose_rhs=cfgs.transpose_rhs)
    # When rhs is packed (quantized dtype packed into uint32), unpack it
    # back to the original dtype using pltpu.bitcast which operates on K
    # axis. This expands the K dimension back to tile_k.
    if cfgs.rhs_cfgs.should_bitcast:
      tiled_rhs = pltpu.bitcast(tiled_rhs, cfgs.rhs_cfgs.dtype)
    rhs_tile_n = tiled_rhs.shape[0 if cfgs.transpose_rhs else 1]

    # This should only be taken in the case where we don't requantize
    # the scales and thus we need to dequantize inside VMEM to avoid small
    # contracting dimensions
    if cfgs.rhs_cfgs.should_dequantize_before_matmul:
      rhs_qbs = cfgs.rhs_cfgs.quant_block_size
      tiled_rhs_scale = tiled_rhs_ref.get_scale().astype(acc_ref.dtype)
      num_blocks = cfgs.num_quant_blocks_per_tile_k
      if cfgs.transpose_rhs:
        tiled_rhs_dequant = tiled_rhs.astype(acc_ref.dtype).reshape(rhs_tile_n, num_blocks, rhs_qbs)
        tiled_rhs_dequant = tiled_rhs_dequant * jnp.moveaxis(tiled_rhs_scale, -1, 0)
        tiled_rhs = tiled_rhs_dequant.reshape(rhs_tile_n, cfgs.tiles.tile_k)
      else:
        tiled_rhs_dequant = tiled_rhs.astype(acc_ref.dtype).reshape(num_blocks, rhs_qbs, rhs_tile_n)
        tiled_rhs_dequant = tiled_rhs_dequant * tiled_rhs_scale
        tiled_rhs = tiled_rhs_dequant.reshape(cfgs.tiles.tile_k, rhs_tile_n)

    valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
    if is_last_k_step and valid_k != 0:
      k_axis = 1 if cfgs.transpose_rhs else 0
      mask_rhs = lax.broadcasted_iota(jnp.int32, tiled_rhs.shape, k_axis) < valid_k
      tiled_rhs = jnp.where(mask_rhs, tiled_rhs, 0)
      # The lhs block past size_k is stale VMEM too: zeroing only rhs still lets a NaN / Inf there poison the
      # accumulator (NaN * 0 = NaN) and the in-kernel lhs quantization's block absmax. Only the 2D lhs path gets
      # here: 3D lhs requires size_k % tile_k == 0 (make_gmm_configs).
      if not cfgs.lhs_is_3d:
        mask_lhs = lax.broadcasted_iota(jnp.int32, tiled_lhs.shape, 1) < valid_k
        tiled_lhs = jnp.where(mask_lhs, tiled_lhs, 0)
    # K blocks of a partial last tile that start past size_k add only zeros, but their rhs scale rows lie past the
    # scale array, in VMEM the pipeline never fills (0 * NaN = NaN), so the matmul loops stop at tile_k_end.
    tile_k_end = valid_k if is_last_k_step and valid_k != 0 else cfgs.tiles.tile_k

    def rhs_block(start_k: int, end_k: int, start_n: int, end_n: int):
      if cfgs.transpose_rhs:
        return tiled_rhs[start_n:end_n, start_k:end_k]
      return tiled_rhs[start_k:end_k, start_n:end_n]

    # Step 2: Matmul.
    acc_list = []
    if lhs_chunk_d0 is not None:
      # Unquantized, single quant block: relayout the 3D lhs K tile in chunks and
      # accumulate each [tile_m, mxu] output column block across the chunks.
      num_lanes = pltpu.get_tpu_info().num_lanes
      n_starts = list(range(0, rhs_tile_n, mxu_size))
      acc_ns: list[Any] = [None] * len(n_starts)
      for c0 in range(0, cfgs.lhs_tile_d0, lhs_chunk_d0):
        lhs_c = relayout.load_3d_as_2d(tiled_lhs_ref.value, cfgs.tiles.tile_m, lhs_chunk_d0, c0)
        start_k, end_k = c0 * num_lanes, (c0 + lhs_chunk_d0) * num_lanes
        for i, start_n in enumerate(n_starts):
          end_n = min(rhs_tile_n, start_n + mxu_size)
          rhs_b = rhs_block(start_k, end_k, start_n, end_n)
          if cfgs.transpose_rhs:
            part = lax.dot_general(lhs_c, rhs_b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
          else:
            part = jnp.matmul(lhs_c, rhs_b, preferred_element_type=jnp.float32)
          acc_ns[i] = part if acc_ns[i] is None else acc_ns[i] + part
      for i, start_n in enumerate(n_starts):
        end_n = min(rhs_tile_n, start_n + mxu_size)
        block_acc = acc_ns[i].astype(acc_ref.dtype)
        if cfgs.rhs_cfgs.should_dequantize_after_matmul:
          tiled_rhs_scale = tiled_rhs_ref.get_scale()
          block_acc *= tiled_rhs_scale[0, :, start_n:end_n].astype(acc_ref.dtype)
        acc_n = jnp.zeros((cfgs.tiles.tile_m, end_n - start_n), dtype=acc_ref.dtype)
        acc_n += block_acc
        acc_list.append(acc_n)
    elif cfgs.lhs_cfgs.quant_dtype is None:
      # Unquantized matmul path.
      rhs_qbs = cfgs.rhs_cfgs.quant_block_size

      for start_n in range(0, rhs_tile_n, mxu_size):
        end_n = min(rhs_tile_n, start_n + mxu_size)
        col_size = end_n - start_n

        acc_n = jnp.zeros((cfgs.tiles.tile_m, col_size), dtype=acc_ref.dtype)
        for b_id in range(pl.cdiv(tile_k_end, rhs_qbs)):  # pyrefly: ignore[no-matching-overload]
          start_k = b_id * rhs_qbs  # pyrefly: ignore[unsupported-operation]
          end_k = start_k + rhs_qbs  # pyrefly: ignore[unsupported-operation]

          block_lhs = tiled_lhs[:, start_k:end_k]
          block_rhs = rhs_block(start_k, end_k, start_n, end_n)
          if cfgs.transpose_rhs:
            block_acc = lax.dot_general(
                block_lhs,
                block_rhs,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(acc_ref.dtype)
          else:
            block_acc = jnp.matmul(
                block_lhs,
                block_rhs,
                preferred_element_type=jnp.float32,
            ).astype(acc_ref.dtype)

          if cfgs.rhs_cfgs.should_dequantize_after_matmul:
            tiled_rhs_scale = tiled_rhs_ref.get_scale()
            block_acc *= tiled_rhs_scale[b_id, :, start_n:end_n].astype(acc_ref.dtype)

          acc_n += block_acc
        acc_list.append(acc_n)
    else:
      # Quantized matmul path.
      lhs_q_dtype = cfgs.lhs_cfgs.quant_dtype
      q_block_size = cfgs.lhs_cfgs.quant_block_size

      if jnp.issubdtype(lhs_q_dtype, jnp.floating):
        dtype_max = float(jnp.finfo(lhs_q_dtype).max)
        preferred_element_type = jnp.float32
      else:
        dtype_max = float(jnp.iinfo(lhs_q_dtype).max)
        preferred_element_type = jnp.int32

      # When the caller supplies a quantization scale, use it directly instead
      # of computing a dynamic per-block absmax.
      lhs_scale = lhs_scale_inv = None
      should_use_external_scale = cfgs.lhs_cfgs.should_use_external_scale
      if should_use_external_scale:
        lhs_scale = tiled_lhs_ref.get_scale().astype(acc_ref.dtype)
        lhs_scale_inv = 1.0 / lhs_scale

      # Without n outer loop, result of quantized matmul becomes available only
      # at the last iteration of the loop. This means [tile_m, tile_n] value
      # needs to be stored until the last iteration. By adding n outer loop,
      # result of [tile_m, mxu_size] becomes available at the end of every k
      # inner loop which can be used to pipeline subsequent VPU or VST ops with
      # MXU ops for the next [tile_m, mxu_size].
      for start_n in range(0, rhs_tile_n, mxu_size):
        end_n = min(rhs_tile_n, start_n + mxu_size)
        col_size = end_n - start_n

        acc_n = jnp.zeros((cfgs.tiles.tile_m, col_size), dtype=acc_ref.dtype)
        for start_k in range(0, tile_k_end, q_block_size):  # pyrefly: ignore[bad-argument-type]
          end_k = min(cfgs.tiles.tile_k, start_k + q_block_size)  # pyrefly: ignore[unsupported-operation]

          block_lhs = tiled_lhs[:, start_k:end_k]
          block_rhs = rhs_block(start_k, end_k, start_n, end_n)

          # Perform lhs quantization. Note that for every block_lhs,
          # same computation will be performed tiles_n//mxu_size times.
          # But we can let compiler perform CSE and avoid recomputation.
          if should_use_external_scale:
            assert lhs_scale is not None
            assert lhs_scale_inv is not None
            block_lhs_q = jnp.clip(block_lhs * lhs_scale_inv, -dtype_max, dtype_max).astype(lhs_q_dtype)
            block_scale = lhs_scale  # [1, 1]
          else:
            block_abs_max = jnp.max(jnp.abs(block_lhs), axis=1, keepdims=True)
            block_scale = block_abs_max / dtype_max

            # If block_scale=0, it will cause division by zero and return either
            # NaN or Inf. Since this can cause numeric issue when downcasting to
            # quantized value, we convert them into 0.
            block_scale_inv = jnp.where(block_scale == 0, 0, 1 / block_scale)
            # Convert lhs into quantized dtype.
            block_lhs_q = (block_lhs * block_scale_inv).astype(lhs_q_dtype)

          # Unlike unquantized path, compiler may not perform implicit type
          # conversion due to numeric concerns. As this can cause unsupported
          # matmul error, explicit type conversion is performed.
          if not tpu_info.is_matmul_supported(lhs_q_dtype, block_rhs.dtype):
            block_rhs = block_rhs.astype(lhs_q_dtype)

          if cfgs.transpose_rhs:
            block_acc = lax.dot_general(
                block_lhs_q,
                block_rhs,
                (((1,), (1,)), ((), ())),
                preferred_element_type=preferred_element_type,
            ).astype(acc_ref.dtype)
          else:
            block_acc = jnp.matmul(
                block_lhs_q,
                block_rhs,
                preferred_element_type=preferred_element_type,
            ).astype(acc_ref.dtype)

          block_acc *= block_scale.astype(acc_ref.dtype)

          # Apply rhs subchannel scale per quant block.
          if cfgs.rhs_cfgs.should_dequantize_after_matmul:
            b_id = start_k // cfgs.rhs_cfgs.quant_block_size  # pyrefly: ignore[unsupported-operation]
            rhs_scale_slice = tiled_rhs_ref.get_scale()
            block_acc *= rhs_scale_slice[b_id, :, start_n:end_n].astype(acc_ref.dtype)

          acc_n += block_acc
        acc_list.append(acc_n)
    acc = jnp.concatenate(acc_list, axis=1)

    # Step 3: Output post-processing.
    if not is_first_k_step:
      acc += acc_ref[...]

    if is_last_k_step:
      if cfgs.lhs_cfgs.has_scale and cfgs.lhs_cfgs.quant_dtype is None:
        acc *= tiled_lhs_ref.get_scale().astype(acc.dtype)
      if cfgs.rhs_cfgs.has_bias:
        tiled_rhs_bias = tiled_rhs_ref.get_bias()
        acc += tiled_rhs_bias.astype(acc.dtype)
      if cfgs.has_partial_sum:
        if cfgs.out_window:
          ps_tile = relayout.load_3d_window_as_2d(
              tiled_ps_ref,
              cfgs.tiles.tile_m,
              cfgs.out_tile_d0,
              step.index[cfgs.n_axis],
          )
        elif cfgs.out_is_3d:
          ps_tile = relayout.load_3d_as_2d(tiled_ps_ref, cfgs.tiles.tile_m, cfgs.out_tile_d0)
        else:
          ps_tile = tiled_ps_ref[...].reshape(acc.shape)  # pyrefly: ignore[unsupported-operation]
        acc += ps_tile.astype(acc.dtype)

      acc = apply_act_fn(acc, cfgs.fuse_act)

      gm_id = step.index[cfgs.gm_axis]

      # Mask out rows that does not belong to the current group.
      if m_range is None:
        m_start = metadata_ref.gm_id_to_m_offset[gm_id]
        m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
      else:
        m_start, m_end = m_range
      m_offset = m_start - m_start % cfgs.dims.size_lhs_sublane

      m_start_local = m_start - m_offset
      m_end_local = m_end - m_offset

      iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0)
      mask = jnp.logical_and(m_start_local <= iota, iota < m_end_local)
      acc_masked = jnp.where(mask, acc, 0)

      # Write the final output to the output ref.
      if cfgs.out_window:
        # Full-D0 out slab resident across the N tiles of this gm tile. The
        # cross-gm partial-row carry is kept per N tile, in the 2D domain.
        sub = cfgs.dims.size_lhs_sublane
        n_id = step.index[cfgs.n_axis]
        out2d = acc_masked.astype(tiled_out_ref.dtype)
        prev = partial_out_ref[n_id]
        prev = jnp.where(gm_id == 0, jnp.zeros_like(prev), prev)
        out2d = jnp.concatenate([out2d[:sub] + prev, out2d[sub:]], axis=0)
        # Carry the (possibly shared) last sublane row to the next gm tile.
        acc_ref[...] = out2d.astype(acc_ref.dtype)
        last_row = m_end_local // sub
        last = acc_ref[pl.ds(pl.multiple_of(last_row * sub, sub), sub), :].astype(out2d.dtype)
        partial_out_ref[n_id] = jnp.where(m_end_local % sub == 0, jnp.zeros_like(last), last)
        relayout.store_2d_as_3d_window(tiled_out_ref, out2d, out2d.shape[0], cfgs.out_tile_d0, n_id)
        return
      if cfgs.out_is_3d:
        # Block is [tile_m // sublane, sublane, tile_d0, 128]; scatter the
        # [tile_m, tile_n] rows back into per-token [tile_d0, 128] slabs.
        relayout.store_2d_as_3d(
            tiled_out_ref, acc_masked.astype(tiled_out_ref.dtype), acc_masked.shape[0], cfgs.out_tile_d0
        )
      else:
        tiled_out_ref[...] = acc_masked.reshape(tiled_out_ref.shape).astype(tiled_out_ref.dtype)

      # If this is the first tile for grid[n_id, :, :], we initialize the
      # partial out to zeros. Otherwise, partial out from last tile of
      # grid[n_id-1, :, :] can be used and cause numeric issues.
      partial_out_zeros = jnp.zeros_like(partial_out_ref)

      # Accumulate the partial output from the previous step.
      tiled_out_ref[0] += jnp.where(gm_id == 0, partial_out_zeros, partial_out_ref[...])

      # Consider following case where size_lhs_sublane = 4, number denotes group
      # id and | denotes boundaries between sublanes:
      # | 0 0 1 2 | 2 2 2 2 | 3 3 4 4 |
      #
      # Assuming group id of current step is 1, current step will not completely
      # fill size_lhs_sublane rows and will be revisited at the next step. By
      # storing the partial rows into the partial_out_ref, the next step can
      # read them and accumulate to them.  Additionally, for group id of 2,
      # since it completely fills the size_lhs_sublane rows, we need to zero out
      # partial_out_ref to avoid numeric error for group 3.
      last_row = m_end_local // cfgs.dims.size_lhs_sublane
      partial_out_ref[...] = jnp.where(
          m_end_local % cfgs.dims.size_lhs_sublane == 0,
          partial_out_zeros,
          tiled_out_ref[last_row],
      )
    else:
      acc_ref[...] = acc

  # Define matmul wrapper functions.
  @jax.named_scope("matmul_first_last")
  def matmul_first_last():
    _matmul(is_first_k_step=True, is_last_k_step=True)

  @jax.named_scope("matmul_first")
  def matmul_first():
    _matmul(is_first_k_step=True, is_last_k_step=False)

  @jax.named_scope("matmul")
  def matmul():
    _matmul(is_first_k_step=False, is_last_k_step=False)

  @jax.named_scope("matmul_last")
  def matmul_last():
    _matmul(is_first_k_step=False, is_last_k_step=True)

  if cfgs.tail_chunks:
    # Single K step. A tile whose valid rows (counted from its first sublane
    # row) fit in at most max_tail_chunks chunks of tail_chunk_m rows runs
    # _matmul once per chunk, on views of the chunk's lhs and out rows, as if the
    # chunk were a tile; out rows past the last chunk are not written back (the
    # block is bounded to the tile's rows). Bit-identical: on TPU7x, Mosaic
    # rounds a tail_chunk_m-row matmul as the tile_m matmul rounds those rows,
    # and the fori_loop compiles the chunk's matmul once, on its own. With tile_n
    # of one MXU column and an odd number of 256-wide K slices, Mosaic splits the
    # K sum between the two MXUs differently for the chunk than for the tile, so
    # make_gmm_configs requires tile_n of at least two columns.
    sub = cfgs.dims.size_lhs_sublane
    chunk_m = cfgs.tail_chunk_m
    gm_id = step.index[cfgs.gm_axis]
    m_start = metadata_ref.gm_id_to_m_offset[gm_id]
    m_end = metadata_ref.gm_id_to_m_offset[gm_id + 1]
    m_offset = m_start - m_start % sub
    chunk_cfgs = dataclasses.replace(cfgs, tiles=dataclasses.replace(cfgs.tiles, tile_m=chunk_m))

    @jax.named_scope("matmul_tail_chunk")
    def matmul_chunk(i, carry):
      rows = pl.ds(pl.multiple_of(i * (chunk_m // sub), chunk_m // sub), chunk_m // sub)
      _matmul(
          is_first_k_step=True,
          is_last_k_step=True,
          tiled_lhs_ref=dataclasses.replace(tiled_lhs_ref, value=tiled_lhs_ref.value.at[rows]),
          tiled_out_ref=tiled_out_ref.at[rows],
          cfgs=chunk_cfgs,
          m_range=(jnp.maximum(m_start, m_offset + i * chunk_m), jnp.minimum(m_end, m_offset + (i + 1) * chunk_m)),
      )
      return carry

    num_chunks = pl.cdiv(m_end - m_offset, chunk_m)
    lax.cond(
        num_chunks <= cfgs.max_tail_chunks,
        lambda: lax.fori_loop(0, num_chunks, matmul_chunk, None),
        matmul_first_last,
    )
    return

  # Select and execute matmul function based on the current step.
  k_id = step.index[2]

  is_first_k_step = k_id == 0
  is_last_k_step = k_id == (num_k - 1)

  lax.cond(
      is_first_k_step,
      lambda: lax.cond(
          is_last_k_step,
          matmul_first_last,
          matmul_first,
      ),
      lambda: lax.cond(
          is_last_k_step,
          matmul_last,
          matmul,
      ),
  )


def _unquantized_single_k_matmul(lhs: jax.Array, rhs: jax.Array, cfgs: GmmConfigs) -> list[tuple[int, int, jax.Array]]:
  """[rows, tile_k] x rhs tile of the only K step, as inner_kernel's unquantized path computes it.

  Without an rhs scale the quant block is size_k, so inner_kernel's quant-block loop runs one block; this is that
  block. Returns (start_n, end_n, acc) per mxu column block.
  """
  mxu_size = pltpu.get_tpu_info().mxu_column_size
  valid_k = cfgs.dims.size_k % cfgs.tiles.tile_k
  if valid_k != 0:
    k_axis = 1 if cfgs.transpose_rhs else 0
    rhs = jnp.where(lax.broadcasted_iota(jnp.int32, rhs.shape, k_axis) < valid_k, rhs, 0)
    lhs = jnp.where(lax.broadcasted_iota(jnp.int32, lhs.shape, 1) < valid_k, lhs, 0)
  tile_k_end = valid_k if valid_k != 0 else cfgs.tiles.tile_k
  rhs_tile_n = rhs.shape[0 if cfgs.transpose_rhs else 1]
  block_lhs = lhs[:, :tile_k_end]

  acc_blocks = []
  for start_n in range(0, rhs_tile_n, mxu_size):
    end_n = min(rhs_tile_n, start_n + mxu_size)
    if cfgs.transpose_rhs:
      block_acc = lax.dot_general(
          block_lhs,
          rhs[start_n:end_n, :tile_k_end],
          (((1,), (1,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
    else:
      block_acc = jnp.matmul(
          block_lhs,
          rhs[:tile_k_end, start_n:end_n],
          preferred_element_type=jnp.float32,
      )
    acc_n = jnp.zeros((lhs.shape[0], end_n - start_n), dtype=cfgs.acc_dtype)
    acc_n += block_acc.astype(cfgs.acc_dtype)
    acc_blocks.append((start_n, end_n, acc_n))
  return acc_blocks


def paired_inner_kernel(
    step: pltpu.PipelineStep,
    tiled_lhs_ref: jax.Array,  # [2 * tile_m // size_lhs_sublane, size_lhs_sublane, tile_k]
    rhs_a_ref: jax.Array,  # rhs tile of gm tile 2p's group
    rhs_b_ref: jax.Array,  # rhs tile of gm tile 2p + 1's group
    tiled_out_ref: jax.Array,  # [2 * tile_m // size_lhs_sublane, size_lhs_sublane, tile_n]
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
):
  """emit_pipeline body of the paired-tiles path (see GmmConfigs.paired_tiles).

  Tile A (rows [a_start, a_end)) and tile B (rows [a_end, b_end)) are each one static [tile_m, tile_k] product,
  masked to the tile's rows; the sublane row they may share is summed. Each matmul sits in its own lax.cond region,
  as inner_kernel's does: two matmuls in one region are scheduled together and Mosaic then reduces K in a different
  order. The cond also skips an empty tile (the padding tile of an odd count). With cfgs.paired_members, each
  entry's tail runs after its tile in its own cond region, as a small product against the same rhs ref.
  """
  sub = cfgs.dims.size_lhs_sublane
  tile_m = cfgs.tiles.tile_m
  tile_rows = tile_m // sub
  tile_k = cfgs.tiles.tile_k

  pair_id = step.index[1]
  m_offset = metadata_ref.gm_id_to_m_offset
  a_start = m_offset[2 * pair_id]
  a_end = m_offset[2 * pair_id + 1]
  b_end = m_offset[2 * pair_id + 2]
  base = a_start - a_start % sub
  a_lo = a_start - base
  a_hi = a_end - base
  b_hi = b_end - base
  b_row = a_hi // sub
  b_off = b_row * sub
  zeros = jnp.zeros_like(partial_out_ref)
  # A tile whose rows fit its first small_m positions runs a [small_m, tile_k] product instead. Mosaic (v7x) rounds
  # its rows as the tile_m dot rounds its first rows for M = 256 with a transposed rhs and M <= 128 without (not for
  # M = 128 transposed; for other M >= 256 only rows [0, M // 2)), so the output is unchanged.
  small_m = cfgs.paired_small_m
  use_small = cfgs.paired_use_small

  def store_small_tile(row, row_off, lo, hi, rhs_ref):
    lhs = tiled_lhs_ref[pl.ds(row, small_m // sub)].reshape(small_m, tile_k)
    for start_n, end_n, acc in _unquantized_single_k_matmul(lhs, rhs_ref[...], cfgs):
      iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0) + row_off
      out = jnp.where(jnp.logical_and(lo <= iota, iota < hi), acc, 0)
      tiled_out_ref[pl.ds(row, small_m // sub), :, start_n:end_n] = out.reshape(
          small_m // sub, sub, end_n - start_n
      ).astype(tiled_out_ref.dtype)

  def store_tile(row, row_off, lo, hi, rhs_ref):
    if use_small:
      lax.cond(
          hi - row_off <= small_m,
          lambda: store_small_tile(row, row_off, lo, hi, rhs_ref),
          lambda: store_full_tile(row, row_off, lo, hi, rhs_ref),
      )
    else:
      store_full_tile(row, row_off, lo, hi, rhs_ref)

  def store_full_tile(row, row_off, lo, hi, rhs_ref):
    # A tile starting off the sublane grid can spill rows [row_off + tile_m, hi) into sublane row row + tile_rows.
    # They are copied into the unused head positions [0, spill) of the tile's first lhs sublane row and their
    # results stored to the spill row. Without a spill this writes zeros to a row that is overwritten, not written
    # back, or carries zero.
    spill = hi - row_off - tile_m
    head = tiled_lhs_ref[row]
    pos = lax.broadcasted_iota(jnp.int32, head.shape, 0)
    tiled_lhs_ref[row] = jnp.where(pos < spill, tiled_lhs_ref[row + tile_rows], head)
    lhs = tiled_lhs_ref[pl.ds(row, tile_rows)].reshape(tile_m, tile_k)
    for start_n, end_n, acc in _unquantized_single_k_matmul(lhs, rhs_ref[...], cfgs):
      iota = lax.broadcasted_iota(jnp.int32, acc.shape, 0) + row_off
      out = jnp.where(jnp.logical_and(lo <= iota, iota < hi), acc, 0)
      tiled_out_ref[pl.ds(row, tile_rows), :, start_n:end_n] = out.reshape(tile_rows, sub, end_n - start_n).astype(
          tiled_out_ref.dtype
      )
      spill_out = acc[:sub]
      spill_pos = lax.broadcasted_iota(jnp.int32, spill_out.shape, 0)
      tiled_out_ref[row + tile_rows, :, start_n:end_n] = jnp.where(spill_pos < spill, spill_out, 0).astype(
          tiled_out_ref.dtype
      )

  def tile_a():
    store_tile(0, 0, a_lo, a_hi, rhs_a_ref)

  def tile_b():
    # A's rows in B's first sublane row (none when a_end is sublane aligned or A is empty).
    a_tail = tiled_out_ref[b_row]
    a_tail = jnp.where(jnp.logical_or(a_hi % sub == 0, a_hi == a_lo), zeros, a_tail)
    store_tile(b_row, b_off, a_hi, b_hi, rhs_b_ref)
    tiled_out_ref[b_row] += a_tail

  def store_after(lo, prev_empty, store):
    # Keep the previous tile's rows in this tile's first sublane row and sum them back after the store.
    row = lo // sub
    prev = tiled_out_ref[row]
    prev = jnp.where(jnp.logical_or(lo % sub == 0, prev_empty), zeros, prev)
    store(row, row * sub)
    tiled_out_ref[row] += prev

  if cfgs.paired_members:
    # An entry's first tile_m rows are its tile, the rest (if any) its group's tail.
    a_mid = jnp.minimum(a_lo + tile_m, a_hi)
    b_mid = jnp.minimum(a_hi + tile_m, b_hi)

    def tail(lo, hi, rhs_ref):
      store_after(lo, False, lambda row, row_off: store_small_tile(row, row_off, lo, hi, rhs_ref))

    lax.cond(a_mid > a_lo, lambda: store_tile(0, 0, a_lo, a_mid, rhs_a_ref), lambda: None)
    lax.cond(a_hi > a_mid, lambda: tail(a_mid, a_hi, rhs_a_ref), lambda: None)
    lax.cond(
        b_mid > a_hi,
        lambda: store_after(a_hi, a_hi == a_lo, lambda row, row_off: store_tile(row, row_off, a_hi, b_mid, rhs_b_ref)),
        lambda: None,
    )
    lax.cond(b_hi > b_mid, lambda: tail(b_mid, b_hi, rhs_b_ref), lambda: None)
  else:
    lax.cond(a_hi > a_lo, tile_a, lambda: None)
    lax.cond(b_hi > a_hi, tile_b, lambda: None)

  # Cross-step carry of the shared sublane row, as in inner_kernel.
  tiled_out_ref[0] += jnp.where(pair_id == 0, zeros, partial_out_ref[...])
  last_row = b_hi // sub
  partial_out_ref[...] = jnp.where(b_hi % sub == 0, zeros, tiled_out_ref[last_row])


def fill_metadata(
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
) -> jax.Array:
  """Fills the metadata for the given lhs group sizes and group offset.

  Iterates over the lhs group sizes and if the group id is valid, determines
  the number of gm tiles that are needed to process the current group. Then,
  it fills starting and ending offset (gm_id_to_m_offset), and the group id
  (gm_id_to_group_id) for each gm tile.

  Args:
    lhs_group_sizes_ref: The group sizes of lhs.
    group_offset_ref: Offset of the first group to process.
    metadata_ref: Metadata that is used to determine the group id and m offsets
      for each gmm tile.
    cfgs: GmmConfigs.

  Returns:
      The number of gm tiles to process lhs with given group offset.
  """
  num_gm, _ = _fill_metadata(lhs_group_sizes_ref, group_offset_ref, metadata_ref, cfgs=cfgs, short_tile_rows=0)
  return num_gm


def _fill_metadata(
    lhs_group_sizes_ref: jax.Array,
    group_offset_ref: jax.Array,
    metadata_ref: MetadataRef,
    *,
    cfgs: GmmConfigs,
    short_tile_rows: int,
) -> tuple[jax.Array, jax.Array]:
  """fill_metadata that also counts the gm tiles of at most short_tile_rows rows (0: does not count).

  A tile's rows are counted from its first sublane row, as inner_kernel counts
  them for tail chunks.
  """
  group_offset = group_offset_ref[0]
  max_num_group = group_offset + cfgs.dims.size_group
  metadata_ref.gm_id_to_m_offset[0] = 0

  # Paired-tiles path: a tile holds up to tile_m rows from any offset (see paired_inner_kernel).
  rows_from_offset = cfgs.paired_tiles
  # With paired_members, a group's tail joins the tile before it when it fits paired_small_m positions.
  join_tails = cfgs.paired_members

  @jax.named_scope("inner_tm_loop")
  def inner_tm_loop(tm_id, curr_m_offset, *, end_m_offset, group_id, last_tm_id):
    local_offset = 0 if rows_from_offset else curr_m_offset % cfgs.dims.size_lhs_sublane
    tm_size = jnp.minimum(cfgs.tiles.tile_m - local_offset, end_m_offset - curr_m_offset)
    if join_tails:
      tm_size = jnp.where(tm_id == last_tm_id, end_m_offset - curr_m_offset, tm_size)

    metadata_ref.gm_id_to_group_id[tm_id] = group_id

    next_m_offset = curr_m_offset + tm_size
    metadata_ref.gm_id_to_m_offset[tm_id] = curr_m_offset
    metadata_ref.gm_id_to_m_offset[tm_id + 1] = next_m_offset

    return next_m_offset

  @jax.named_scope("outer_group_loop")
  def outer_group_loop(lhs_group_id, carry):
    num_gm, start_m_offset = carry[:2]

    group_id = lhs_group_id - group_offset
    group_size = lhs_group_sizes_ref[lhs_group_id]
    end_m_offset = start_m_offset + group_size

    # Assume following arguments:
    # - size_lhs_sublane & tile_m = 4
    # - group_size = 3
    # - start_m_offset = 7
    #
    # If we visualize it, it will look like this where:
    # - |: denotes boundaries between sublanes
    # - 0: denotes values for other groups
    # - 1: denotes values for the current group
    # | 0 0 0 0 | 0 0 0 1 | 1 1 0 0 |
    #
    # In this example, we see that we require processing 2 m tiles.
    # But, performing a naive cdiv(group_size, tile_m) will return 1.
    # Instead, adding local_offset will give us the correct value.
    local_offset = 0 if rows_from_offset else start_m_offset % cfgs.dims.size_lhs_sublane
    aligned_group_size = group_size + local_offset
    curr_num_gm = pl.cdiv(aligned_group_size, cfgs.tiles.tile_m)
    if join_tails:
      sub = cfgs.dims.size_lhs_sublane
      tail_start = start_m_offset + (curr_num_gm - 1) * cfgs.tiles.tile_m
      tail_positions = end_m_offset - tail_start + tail_start % sub
      joins = jnp.logical_and(curr_num_gm >= 2, tail_positions <= cfgs.paired_small_m)
      curr_num_gm = curr_num_gm - joins.astype(curr_num_gm.dtype)

    # We need to handle cases where we should not process the group.
    # 1. Even if group_size is 0, if local_offset is not 0, cdiv will return 1.
    # 2. If group comes before the group_offset, we should not process it.
    should_process = jnp.logical_and(group_size > 0, group_id >= 0)
    curr_num_gm = jnp.where(should_process, curr_num_gm, 0)
    next_num_gm = num_gm + curr_num_gm

    tm_loop_fn = functools.partial(
        inner_tm_loop,
        end_m_offset=end_m_offset,
        group_id=group_id,
        last_tm_id=next_num_gm - 1,
    )
    lax.fori_loop(num_gm, next_num_gm, tm_loop_fn, start_m_offset)

    if not short_tile_rows:
      return next_num_gm, end_m_offset
    # Only a group's last tile can hold fewer than tile_m rows.
    last_tile_rows = aligned_group_size - (curr_num_gm - 1) * cfgs.tiles.tile_m
    is_short = jnp.logical_and(should_process, last_tile_rows <= short_tile_rows)
    return next_num_gm, end_m_offset, carry[2] + is_short.astype(jnp.int32)

  if not short_tile_rows:
    num_gm, _ = lax.fori_loop(0, max_num_group, outer_group_loop, (0, 0))
    return num_gm, jnp.int32(0)
  num_gm, _, num_short = lax.fori_loop(0, max_num_group, outer_group_loop, (0, 0, 0))
  return num_gm, num_short


def zero_out_start(
    out_ref: jax.Array,  # [size_m, size_n]
    zero_ref: jax.Array,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array,  # [1]
    metadata_ref: MetadataRef,
    num_gm: jax.Array,
    *,
    dims: Dimensions,
):
  """Zero out output rows that are not used in the computation."""

  num_lanes = pltpu.get_tpu_info().num_lanes
  assert num_lanes == zero_ref.shape[-1]
  zero_ref[...] = jnp.zeros_like(zero_ref)

  out_is_3d = out_ref.ndim == 3
  if out_is_3d:
    # [size_m, D0, 128] -> [size_m // sublane, sublane, D0, 128]. Each DMA
    # zeroes whole [D0, 128] slabs.
    zero_dma = zero_ref.reshape(-1, dims.size_lhs_sublane, *zero_ref.shape[1:])
    out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, *out_ref.shape[1:])
  else:
    zero_dma = zero_ref.reshape(-1, dims.size_lhs_sublane, num_lanes)
    out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, out_ref.shape[-1])
  row_size = zero_dma.shape[0]

  compute_start = metadata_ref.gm_id_to_m_offset[0]
  compute_end = metadata_ref.gm_id_to_m_offset[num_gm]

  left_zero_start = 0
  left_zero_end = compute_start // dims.size_lhs_sublane
  left_zero_size = left_zero_end - left_zero_start
  left_num_loops = pl.cdiv(left_zero_size, row_size)

  right_zero_start = pl.cdiv(compute_end, dims.size_lhs_sublane)
  right_zero_end = out_dma.shape[0]
  right_zero_size = right_zero_end - right_zero_start
  right_num_loops = pl.cdiv(right_zero_size, row_size)

  def fill_zero(i, zero_size, *, start, end):
    dma_start = start + i * row_size
    dma_end = jnp.minimum(dma_start + row_size, end)
    dma_size = dma_end - dma_start

    if out_is_3d:
      pltpu.make_async_copy(
          src_ref=zero_dma.at[pl.ds(0, dma_size)],
          dst_ref=out_dma.at[pl.ds(dma_start, dma_size)],
          sem=semaphore_ref.at[0],
      ).start(priority=1)
    else:
      # Static loop. Will be unrolled during compile time.
      for n_start in range(0, out_dma.shape[-1], num_lanes):
        n_end = n_start + num_lanes
        pltpu.make_async_copy(
            src_ref=zero_dma.at[pl.ds(0, dma_size)],
            dst_ref=out_dma.at[pl.ds(dma_start, dma_size), :, n_start:n_end],
            sem=semaphore_ref.at[0],
        ).start(priority=1)

    return zero_size + dma_size

  @jax.named_scope("left_fill_zero")
  def left_fill_zero(i, zero_size):
    return fill_zero(i, zero_size, start=left_zero_start, end=left_zero_end)

  @jax.named_scope("right_fill_zero")
  def right_fill_zero(i, zero_size):
    return fill_zero(i, zero_size, start=right_zero_start, end=right_zero_end)

  zero_size = lax.fori_loop(0, left_num_loops, left_fill_zero, 0)
  zero_size = lax.fori_loop(0, right_num_loops, right_fill_zero, zero_size)
  return zero_size


def zero_out_end(
    out_ref: jax.Array,  # [size_m, size_n]
    semaphore_ref: jax.Array,  # [1]
    zero_size: jax.Array,
    *,
    dims: Dimensions,
):
  out_dma = out_ref.reshape(-1, dims.size_lhs_sublane, *out_ref.shape[1:])
  pltpu.make_async_copy(
      src_ref=out_dma.at[pl.ds(0, zero_size)],
      dst_ref=out_dma.at[pl.ds(0, zero_size)],
      sem=semaphore_ref.at[0],
  ).wait()


def _run_paired_pipeline(
    lhs_ref: LhsRef,
    rhs_ref: WeightsRef,
    out_ref: jax.Array,
    partial_out_ref: jax.Array,
    metadata_ref: MetadataRef,
    num_gm: jax.Array,
    *,
    cfgs: GmmConfigs,
):
  """Runs the paired-tiles grid: (num_n, cdiv(num_gm, 2), 1)."""
  sub = cfgs.dims.size_lhs_sublane
  # An odd last gm tile pairs with an empty one (its group, no rows).
  last_gm = jnp.maximum(num_gm - 1, 0)
  metadata_ref.gm_id_to_group_id[num_gm] = metadata_ref.gm_id_to_group_id[last_gm]
  metadata_ref.gm_id_to_m_offset[num_gm + 1] = metadata_ref.gm_id_to_m_offset[num_gm]

  index_map = IndexMaps(metadata_ref, cfgs, num_gm)
  bounded_slice = pl.BoundedSlice(cfgs.paired_block_rows)
  lhs_spec = pl.BlockSpec((bounded_slice, sub, cfgs.tiles.tile_k), index_map.lhs_pair_index_map)
  if cfgs.transpose_rhs:
    rhs_tile_shape = (None, cfgs.tiles.tile_n, cfgs.tiles.tile_k)
  else:
    rhs_tile_shape = (None, cfgs.tiles.tile_k, cfgs.tiles.tile_n)
  rhs_a_spec, rhs_b_spec = (
      pl.BlockSpec(
          rhs_tile_shape,
          functools.partial(index_map.rhs_pair_index_map, member=member),
          pipeline_mode=pl.Buffered(buffer_count=_PAIRED_RHS_BUFFERS),
      )
      for member in (0, 1)
  )
  out_spec = pl.BlockSpec((bounded_slice, sub, cfgs.tiles.tile_n), index_map.out_pair_index_map)

  num_n = pl.cdiv(cfgs.out_size_n, cfgs.tiles.tile_n)
  pipeline_fn = pltpu.emit_pipeline(
      functools.partial(paired_inner_kernel, cfgs=cfgs),
      grid=(num_n, pl.cdiv(num_gm, 2), 1),
      in_specs=(lhs_spec, rhs_a_spec, rhs_b_spec),
      out_specs=out_spec,
      _explicit_indices=True,
  )
  lhs_in = lhs_ref.value.reshape(-1, sub, lhs_ref.value.shape[-1])
  out_in = out_ref.reshape(-1, sub, out_ref.shape[-1])
  pipeline_fn(lhs_in, rhs_ref.weight, rhs_ref.weight, out_in, scratches=[partial_out_ref, metadata_ref])


def kernel_main(
    # Scalar prefetch
    lhs_group_sizes_ref: jax.Array,  # int32[size_lhs_group]
    group_offset_ref: jax.Array,  # int32[1]
    # In
    lhs_ref: LhsRef,  # value: [size_m, size_k]
    rhs_ref: WeightsRef,  # [size_group, size_k, size_n]
    partial_sum_ref: jax.Array,  # [size_m, size_n]
    # Out
    out_ref: jax.Array,  # [size_m, size_n]
    # Scratch memory
    partial_out_ref: jax.Array,  # [size_lhs_sublane, tile_n]
    acc_ref: jax.Array,  # [tile_m, tile_n]
    metadata_ref: MetadataRef,
    zero_ref: jax.Array | None,  # [tile_zero_m, num_lanes]
    semaphore_ref: jax.Array | None,  # [1]
    *,
    cfgs: GmmConfigs,
):
  """Entry point for GMM kernel.

  Computes metadata to determine which rows of lhs needs processing and how
  they will be tiled. And then, invoke inner kernel using metadata.

  Uses the following notation:
  - g: rhs group dimension
  - m: Batch dimension
  - gm: Batch tiling dimension. Aligned to size_lhs_sublane and has tile size
    of tile_m. Skips over empty groups and accounts for revisited tiles.
  - k: in dimension
  - n: out dimension

  Args:
    lhs_group_sizes_ref: Reference to the group sizes of lhs.
    group_offset_ref: Reference to the group offset.
    lhs_ref: Reference to the lhs.
    rhs_ref: Reference to the rhs.
    out_ref: Reference to the out.
    partial_out_ref: Reference to the partial output.
    acc_ref: Reference to the accumulator.
    metadata_ref: Reference to the metadata.
    zero_ref: Scratch memory for storing zero values used in initialization.
    semaphore_ref: Semaphore for zero initialization DMAs.
    cfgs: GmmConfigs.
  """

  num_k = pl.cdiv(cfgs.dims.size_k, cfgs.tiles.tile_k)
  num_n = pl.cdiv(cfgs.out_size_n, cfgs.tiles.tile_n)

  # Pack along K (2nd minor dim) so that pltpu.bitcast can unpack inside the
  # kernel.
  # [G, K, N] -> [G, K//packing, N] uint32
  if cfgs.rhs_cfgs.should_bitcast:
    rhs_weight = rhs_ref.weight.bitcast(jnp.uint32)
    rhs_ref = dataclasses.replace(rhs_ref, weight=rhs_weight)

  # Fill metadata buffer and return number of group & m iterations.
  # With tail chunks, also count the tiles that would run as chunks.
  num_gm, num_short = _fill_metadata(
      lhs_group_sizes_ref,
      group_offset_ref,
      metadata_ref,
      cfgs=cfgs,
      short_tile_rows=cfgs.max_tail_chunks * cfgs.tail_chunk_m if cfgs.tail_chunks else 0,
  )

  if cfgs.zero_init:
    zero_size = zero_out_start(
        out_ref,
        zero_ref,  # pyrefly: ignore[bad-argument-type]
        semaphore_ref,  # pyrefly: ignore[bad-argument-type]
        metadata_ref,
        num_gm,
        dims=cfgs.dims,
    )

  if cfgs.fuse_act is not None:
    if cfgs.transpose_rhs:
      rhs_up_weight = rhs_ref.weight.at[:, cfgs.out_size_n :, :]
    else:
      rhs_up_weight = rhs_ref.weight.at[..., cfgs.out_size_n :]
    rhs_up_scale = None if rhs_ref.scale is None else rhs_ref.scale.at[..., cfgs.out_size_n :]
    rhs_up_bias = None if rhs_ref.bias is None else rhs_ref.bias.at[..., cfgs.out_size_n :]
    rhs_up_ref = WeightsRef(weight=rhs_up_weight, scale=rhs_up_scale, bias=rhs_up_bias)
    rhs_ref = FusedWeightsRef(gate=rhs_ref, up=rhs_up_ref)  # pyrefly: ignore[bad-assignment]

  def make_pipeline(cfgs: GmmConfigs):
    (lhs_spec, rhs_spec, ps_spec), out_spec = generate_block_specs(metadata_ref, cfgs, num_gm)
    if cfgs.fuse_act is not None:
      rhs_spec = FusedWeightsRef(gate=rhs_spec, up=rhs_spec)
    # Execute the inner kernel.
    return pltpu.emit_pipeline(
        functools.partial(inner_kernel, cfgs=cfgs, num_k=num_k),
        grid=(num_gm, num_n, num_k) if cfgs.out_window else (num_n, num_gm, num_k),
        in_specs=(lhs_spec, rhs_spec, ps_spec),
        out_specs=out_spec,
        _explicit_indices=True,
    )

  # Bounded slice requires second last dim to be aligned to the sublane size.
  # rhs_ref uses static tiling thus reshape is not needed. The lhs quant scale
  # (when present) is small and statically tiled, so it is passed through as-is.
  if cfgs.lhs_is_3d:
    # [size_m, D0, 128] -> [size_m // sublane, sublane, D0, 128].
    lhs_value_in = lhs_ref.value.reshape(-1, cfgs.dims.size_lhs_sublane, *lhs_ref.value.shape[-2:])
  else:
    lhs_value_in = lhs_ref.value.reshape(-1, cfgs.dims.size_lhs_sublane, lhs_ref.value.shape[-1])
  lhs_in = LhsRef(value=lhs_value_in, scale=lhs_ref.scale)
  ps_in = None
  if cfgs.has_partial_sum:
    # Works for both [size_m, size_n] and the 3D [size_m, D0, 128] partial_sum.
    ps_in = partial_sum_ref.reshape(-1, cfgs.dims.size_lhs_sublane, *partial_sum_ref.shape[1:])
  # Works for both [size_m, size_n] and the 3D [size_m, D0, 128] output.
  out_in = out_ref.reshape(-1, cfgs.dims.size_lhs_sublane, *out_ref.shape[1:])
  scratches = [partial_out_ref, acc_ref, metadata_ref]
  # make_gmm_configs sets at most one of paired_tiles and tail_chunks (paired_tiles first, see there).
  if cfgs.paired_tiles:
    _run_paired_pipeline(lhs_ref, rhs_ref, out_ref, partial_out_ref, metadata_ref, num_gm, cfgs=cfgs)
  elif cfgs.tail_chunks:
    # The deeper pipeline costs a little on every step, so the chunks pay off
    # only when enough tiles run them; otherwise run the kernel without them.
    lax.cond(
        _TAIL_CHUNKS_MIN_TILE_FRACTION * num_short >= num_gm,
        lambda: make_pipeline(cfgs)(lhs_in, rhs_ref, ps_in, out_in, scratches=scratches),
        lambda: make_pipeline(dataclasses.replace(cfgs, tail_chunks=False))(
            lhs_in, rhs_ref, ps_in, out_in, scratches=scratches
        ),
    )
  else:
    make_pipeline(cfgs)(lhs_in, rhs_ref, ps_in, out_in, scratches=scratches)

  if cfgs.zero_init:
    zero_out_end(out_ref, semaphore_ref, zero_size, dims=cfgs.dims)  # pyrefly: ignore[bad-argument-type, unbound-name]


def calculate_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
    has_partial_sum: bool = False,
) -> TileSizes:
  """Calculate optimal tile sizes for GMM kernel."""

  lhs_dtype = lhs_cfgs.quant_dtype or lhs_cfgs.dtype
  rhs_dtype = rhs_cfgs.dtype

  lhs_bits = jax.dtypes.itemsize_bits(lhs_dtype)
  rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)

  # When using bf16 for lhs and rhs, 128 is the largest tile_m value that is
  # safe to use for most scenarios. But if lower bitwidth is used, we need
  # to tweak tile_m to account for using faster hardware unit.
  # TODO: Account for different TPU hardware specs.
  bf16_bf16_tile_m = 128
  lhs_mod = min(pl.cdiv(16, lhs_bits), 2)
  rhs_mod = min(pl.cdiv(16, rhs_bits), 2)
  tile_m = bf16_bf16_tile_m * lhs_mod // rhs_mod
  tile_m = min(tile_m, dims.size_m)

  # To avoid stalling MXU, we add some buffer room where tile_n cannot go
  # smaller than 2x of mxu_column_size.
  tile_n_limit = pltpu.get_tpu_info().mxu_column_size * 2
  tile_n_limit = min(tile_n_limit, dims.size_n)

  size_n_per_rhs = dims.size_n
  fuse_act_factor = 1
  if fuse_act is not None:
    # When computing activation function, rhs is concatenated along dim n.
    fuse_act_factor = 2
    size_n_per_rhs //= fuse_act_factor
    tile_n_limit //= fuse_act_factor

  def _is_tile_k_quant_block_compatible(tk: int) -> bool:
    if (
        # pyrefly: ignore[unsupported-operation]
        tk % rhs_cfgs.quant_block_size != 0
        and rhs_cfgs.quant_block_size % tk != 0  # pyrefly: ignore[unsupported-operation]
    ):
      return False
    return True

  # Initialize tile_k and tile_n to their maximum valid values.
  num_k_tiles = num_n_tiles = 1
  num_lanes = pltpu.get_tpu_info().num_lanes
  tile_k = align_to(dims.size_k, num_lanes)
  tile_n = align_to(size_n_per_rhs, num_lanes)

  def _gmm_vmem_estimate(tn: int, tk: int) -> int:
    # 1. LHS tile (double-buffered)
    lhs_tile_bytes = lhs_bits // 8
    lhs_vmem = 2 * tile_m * tk * lhs_tile_bytes

    # 2. RHS tile (triple-buffered, includes scale and bias if present)
    # If fuse_act is enabled, we have both gate and up weights,
    # so RHS memory is doubled.
    rhs_weight_vmem = tk * tn * rhs_bits // 8
    rhs_scale_vmem = 0
    if rhs_cfgs.has_scale and rhs_cfgs.quant_block_size is not None:
      num_quant_blocks_per_tile_k = pl.cdiv(tk, rhs_cfgs.quant_block_size)
      rhs_scale_vmem = num_quant_blocks_per_tile_k * tn * 4
    rhs_bias_vmem = 0
    if rhs_cfgs.has_bias:
      rhs_bias_vmem = tn * 4
    rhs_vmem = fuse_act_factor * (3 * rhs_weight_vmem + 2 * rhs_scale_vmem + 2 * rhs_bias_vmem)

    # 3. Accumulator
    acc_cols = fuse_act_factor * tn
    acc_dtype_bytes = 2 if lhs_cfgs.quant_dtype is not None else 4
    acc_vmem = tile_m * acc_cols * acc_dtype_bytes

    # 4. Output tile (double-buffered) and partial sum buffer
    out_dtype_bytes = jax.dtypes.itemsize_bits(lhs_cfgs.dtype) // 8
    out_vmem = 2 * tile_m * tn * out_dtype_bytes
    ps_vmem = 2 * tile_m * tn * out_dtype_bytes if has_partial_sum else 0
    partial_out_vmem = dims.size_lhs_sublane * tn * out_dtype_bytes

    return lhs_vmem + rhs_vmem + acc_vmem + out_vmem + ps_vmem + partial_out_vmem

  # Multiple k tiles will introduce accumulation overhead. Thus, we first try
  # to fit the tensors into vmem by only adjusting tile_n.

  # Decrease tile_n until total memory fits in vmem limit.
  while _gmm_vmem_estimate(tile_n, tile_k) > vmem_limit_bytes and tile_n > tile_n_limit:
    num_n_tiles += 1
    tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

  # If decreasing tile_n is no longer possible, we decrease tile_k instead.
  if tile_n < tile_n_limit:
    num_n_tiles -= 1
    tile_n = align_to(size_n_per_rhs, num_n_tiles * num_lanes) // num_n_tiles

    # Decrease tile_k until total memory fits in vmem limit and tile_k is valid.
    while _gmm_vmem_estimate(tile_n, tile_k) > vmem_limit_bytes or not _is_tile_k_quant_block_compatible(tile_k):
      num_k_tiles += 1
      tile_k = align_to(dims.size_k, num_k_tiles * num_lanes) // num_k_tiles

  if tile_n == 0 or tile_k == 0:
    final_estimate = _gmm_vmem_estimate(tile_n, tile_k)
    raise ValueError(
        f"Could not find valid tile sizes for {dims=} and" f" {final_estimate=} (limit: {vmem_limit_bytes})."
    )

  return TileSizes(tile_m=tile_m, tile_k=tile_k, tile_n=tile_n)


def validate_inputs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    partial_sum: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    fuse_act: str | None = None,
    maybe_quantize_lhs: bool = True,
    lhs_scale: jax.Array | None = None,
    transpose_rhs: bool = False,
) -> Dimensions:
  """Validates the inputs for the GMM kernel."""

  size_m = lhs.shape[0]
  if transpose_rhs:
    size_group, size_n, size_k = rhs.shape
  else:
    size_group, size_k, size_n = rhs.shape
  size_lhs_group = group_sizes.shape[0]

  assert size_group <= size_lhs_group
  if lhs.ndim == 3:
    num_lanes = pltpu.get_tpu_info().num_lanes
    assert lhs.shape == (size_m, size_k // num_lanes, num_lanes), (lhs.shape, size_k)
  else:
    assert lhs.shape == (size_m, size_k)
  expected_rhs_shape = (size_group, size_n, size_k) if transpose_rhs else (size_group, size_k, size_n)
  assert rhs.shape == expected_rhs_shape
  if transpose_rhs and jax.dtypes.itemsize_bits(rhs.dtype) < 8:
    raise ValueError("transpose_rhs is not supported for sub-byte rhs dtypes.")
  if rhs_bias is not None:
    assert rhs_bias.shape == (size_group, 1, size_n)
  if partial_sum is not None:
    if partial_sum.ndim == 3:
      # 3D partial_sum [m, size_n // 128, 128] (requires a 3D out; checked in make_gmm_configs).
      num_lanes = pltpu.get_tpu_info().num_lanes
      assert partial_sum.shape[1:] == (size_n // num_lanes, num_lanes), (partial_sum.shape, size_n)
    else:
      assert partial_sum.shape[-1] == size_n
    # lhs's m dimension can sometimes be padded to wi_tile_fwd_batch_seq
    assert partial_sum.shape[0] <= size_m
  if rhs_scale is not None:
    num_quant_blocks = rhs_scale.shape[1]
    assert rhs_scale.shape == (size_group, num_quant_blocks, 1, size_n), (
        f"rhs_scale shape {rhs_scale.shape}. Expecting ({size_group}," f" {num_quant_blocks}, 1, {size_n})"
    )
    assert size_k % num_quant_blocks == 0

  if lhs_scale is not None:
    # Only per-tensor scales are supported for now. The current implementation generalizes to per-channel [M, 1] and
    # sub-channel [M, num_k_blocks]; extend the validation and the block spec /
    # index map together when adding those.
    assert lhs_scale.shape == (1, 1), "Only per-tensor lhs_scale of shape (1, 1) is supported, got " f"{lhs_scale.shape}."

  assert group_offset.shape == (1,)

  size_lhs_sublane = pltpu.get_tpu_info().get_sublane_tiling(lhs.dtype)
  size_lhs_sublane = min(size_lhs_sublane, size_m)
  if fuse_act is not None:
    num_lanes = pltpu.get_tpu_info().num_lanes
    if size_n % (2 * num_lanes) != 0:
      raise ValueError(
          f"{size_n=} should be divisible by 2 * num_lanes when fuse_act is "
          "enabled since we need to split n dimension for gate and up."
      )

  return Dimensions(
      size_m=size_m,
      size_k=size_k,
      size_n=size_n,
      size_group=size_group,
      size_lhs_group=size_lhs_group,
      size_lhs_sublane=size_lhs_sublane,
  )


def get_cost_estimate(cfgs: GmmConfigs):
  """Returns the cost estimate for the GMM kernel."""

  dims = cfgs.dims
  lhs_dtype = cfgs.lhs_cfgs.quant_dtype or cfgs.lhs_cfgs.dtype
  rhs_dtype = cfgs.rhs_cfgs.dtype

  # We use bits for rhs since it could sub-byte dtype like int4.
  rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)
  fp32_bytes = jnp.dtype(jnp.float32).itemsize

  # TODO: Add compute flops for quant, dequant, and bias.
  flops = 2 * dims.size_m * dims.size_k * dims.size_n

  lhs_bytes = dims.size_m * dims.size_k * lhs_dtype.itemsize

  rhs_size = dims.size_group * dims.size_k * dims.size_n
  rhs_bytes = rhs_size * rhs_bits // 8
  if cfgs.rhs_cfgs.has_scale:
    num_quant_blocks = pl.cdiv(dims.size_k, cfgs.rhs_cfgs.quant_block_size)  # pyrefly: ignore[no-matching-overload]
    rhs_bytes += dims.size_group * num_quant_blocks * dims.size_n * fp32_bytes
  if cfgs.rhs_cfgs.has_bias:
    rhs_bytes += dims.size_group * dims.size_n * fp32_bytes

  out_bytes = dims.size_m * cfgs.out_size_n * cfgs.out_dtype.itemsize

  total_bytes = lhs_bytes + rhs_bytes + out_bytes

  return pl.CostEstimate(
      flops=flops,
      bytes_accessed=total_bytes,
      transcendentals=0,
  )


def get_scope_name(cfgs: GmmConfigs) -> str:
  dims = cfgs.dims
  tiles = cfgs.tiles
  scope_name = (
      f"gmm_v2-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}-act_{cfgs.fuse_act}"
      f"-n_{dims.size_n}-tm_{tiles.tile_m}-tk_{tiles.tile_k}-tn_{tiles.tile_n}"
  )
  if cfgs.transpose_rhs:
    scope_name += "-transpose_rhs"
  return scope_name


# tail_chunks runs only when at least 1 / this many of a call's tiles run as chunks.
_TAIL_CHUNKS_MIN_TILE_FRACTION = 16
# The VMEM buffer that gmm_v2's zero_initialize copies zeros from.
_ZERO_REF_BYTES = 2 * 1024 * 1024
# tail_chunks triple-buffers the out block. JAX 0.11.x rejects more than two output buffers ("Buffer count >2 not
# supported for output buffered refs"); the releases that accept them have BufferedRef.out_buffer_count.
_DEEP_OUT_BUFFERS = hasattr(getattr(pltpu, "BufferedRef", None), "out_buffer_count")


def _tail_chunks_vmem_bytes(cfgs: GmmConfigs) -> int:
  """VMEM of the tail_chunks pipeline: triple-buffered lhs, rhs and out, f32 acc, partial out, zero-init buffer, and
  512 KiB of headroom for Mosaic's internal scratch (72 KiB by default on TPU7x)."""
  tm, tk, tn = cfgs.tiles.tile_m, cfgs.tiles.tile_k, cfgs.tiles.tile_n
  lhs_bytes = jnp.dtype(cfgs.lhs_cfgs.dtype).itemsize
  rhs_bytes = jnp.dtype(cfgs.rhs_cfgs.dtype).itemsize
  out_bytes = jnp.dtype(cfgs.out_dtype).itemsize
  return (
      3 * (tm * tk * lhs_bytes + tk * tn * rhs_bytes + tm * tn * out_bytes)
      + tm * tn * jnp.dtype(cfgs.acc_dtype).itemsize
      + cfgs.dims.size_lhs_sublane * tn * out_bytes
      + (_ZERO_REF_BYTES if cfgs.zero_init else 0)
      + 512 * 1024
  )


def make_gmm_configs(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    partial_sum: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    *,
    tile_info: TileSizes | TileFn,
    vmem_limit_bytes: int | None,
    out_dtype: jnp.dtype | None,
    acc_dtype: jnp.dtype | None,
    maybe_quantize_lhs: bool,
    zero_initialize: bool,
    fuse_act: str | None = None,
    lhs_scale: jax.Array | None = None,
    transpose_rhs: bool = False,
    out_is_3d: bool = False,
    tail_chunks: bool = False,
    paired_tiles: bool = False,
):
  """Fills the GMM config for the GMM kernel."""

  dims = validate_inputs(
      lhs,
      rhs,
      rhs_scale,
      rhs_bias,
      partial_sum,
      group_sizes,
      group_offset,
      fuse_act=fuse_act,
      maybe_quantize_lhs=maybe_quantize_lhs,
      lhs_scale=lhs_scale,
      transpose_rhs=transpose_rhs,
  )

  if rhs_scale is not None:
    has_scale = True
    rhs_quant_dtype = rhs.dtype
    num_blocks = rhs_scale.shape[1]
    block_size = dims.size_k // num_blocks
  else:
    has_scale = False
    rhs_quant_dtype = None
    block_size = dims.size_k

  rhs_cfgs = InputConfigs(
      quant_dtype=rhs_quant_dtype,
      quant_block_size=block_size,
      dtype=rhs.dtype,
      has_bias=rhs_bias is not None,
      has_scale=has_scale,
  )

  lhs_q_dtype = None
  if maybe_quantize_lhs and rhs_cfgs.should_dequantize_after_matmul:
    # Choose lhs quantization dtype based on TPU hardware support.
    is_rhs_float = jnp.issubdtype(rhs_quant_dtype, jnp.floating)  # pyrefly: ignore[bad-argument-type]
    tpu_info = pltpu.get_tpu_info()
    # Check if there is hardware compute support for rhs dtype group.
    if tpu_info.fp8_ops_per_second > 0:
      # Special handling for 4-bit integer rhs as it can be converted to fp8
      # without a numeric issues. Note that this is not the case for 4-bit
      # floating rhs as conversion to int8 will cause numeric issues.
      is_rhs_4bits = jax.dtypes.itemsize_bits(rhs_quant_dtype) == 4  # pyrefly: ignore[bad-argument-type]
      if is_rhs_float or is_rhs_4bits:
        lhs_q_dtype = jnp.float8_e4m3fn.dtype
    if tpu_info.int8_ops_per_second > 0:
      if not is_rhs_float:
        lhs_q_dtype = jnp.int8.dtype

  if lhs_scale is not None and maybe_quantize_lhs:
    assert lhs_q_dtype is not None, (
        "lhs_scale requires lhs quantization to engage, but no lhs quant "
        "dtype was selected. Ensure rhs is quantized and the hardware supports "
        "fp8/int8 matmul."
    )
  has_lhs_scale = lhs_scale is not None

  lhs_cfgs = InputConfigs(
      quant_dtype=lhs_q_dtype,
      # Input quantization involves reading all elements in a block to compute
      # scale value. Since this operation is very memory intensive, we use a
      # block size that is small enough to minimize memory overhead but large
      # enough to minimize compute overhead of quantization.
      quant_block_size=512,
      dtype=lhs.dtype,
      has_scale=has_lhs_scale,
      is_3d=lhs.ndim == 3,
  )

  if out_dtype is None:
    out_dtype = lhs.dtype

  if acc_dtype is None:
    if lhs_cfgs.quant_dtype is None:
      acc_dtype = jnp.float32.dtype
    else:
      # Input quantization requires elementwise ops which can put pressure on
      # VPUs. Using faster bf16 hardware during accumulation can help offset the
      # pressure.
      acc_dtype = jnp.bfloat16.dtype

  if isinstance(tile_info, TileSizes):
    tiles = tile_info
  else:
    tiles = tile_info(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act, partial_sum is not None)

  num_lanes = pltpu.get_tpu_info().num_lanes
  if lhs_cfgs.is_3d:
    if tiles.tile_k % num_lanes or dims.size_k % tiles.tile_k:
      raise ValueError(f"3D lhs requires tile_k % 128 == 0 and size_k % tile_k == 0; got {tiles=}, {dims=}.")
    lhs_tile_d0, lhs_full_d0 = tiles.tile_k // num_lanes, dims.size_k // num_lanes
    if relayout.needs_window(lhs_tile_d0, lhs_full_d0):
      relayout.check_window(lhs_tile_d0, lhs_full_d0, lhs.dtype, store=False)
    else:
      relayout.check_tile_d0(lhs_tile_d0, full_d0=lhs_full_d0, dtype=lhs.dtype)
    if tiles.tile_m % dims.size_lhs_sublane:
      raise ValueError(f"3D lhs requires tile_m % sublane == 0; got {tiles=}, {dims=}.")
  if out_is_3d:
    out_size_n = dims.size_n // 2 if fuse_act is not None else dims.size_n
    if tiles.tile_n % num_lanes or out_size_n % tiles.tile_n:
      raise ValueError(f"3D out requires tile_n % 128 == 0 and out_size_n % tile_n == 0; got {tiles=}, {dims=}.")
    out_tile_d0, out_full_d0 = tiles.tile_n // num_lanes, out_size_n // num_lanes
    if relayout.needs_window(out_tile_d0, out_full_d0):
      relayout.check_window(out_tile_d0, out_full_d0, out_dtype, store=True)
      if fuse_act is not None:
        raise NotImplementedError("A 3D out window does not support fuse_act.")
    else:
      relayout.check_tile_d0(out_tile_d0, full_d0=out_full_d0, dtype=out_dtype)
    if partial_sum is not None:
      if partial_sum.ndim != 3 or partial_sum.shape[0] != dims.size_m:
        raise ValueError(
            f"A 3D output requires a 3D partial_sum of shape [size_m, out_size_n // 128, 128]; got {partial_sum.shape}."
        )
      if fuse_act is not None:
        raise NotImplementedError("A 3D partial_sum does not support fuse_act.")
      ps_d0 = out_full_d0 if relayout.needs_window(out_tile_d0, out_full_d0) else out_tile_d0
      relayout.check_tile_d0(ps_d0, full_d0=out_full_d0, dtype=partial_sum.dtype)
      if relayout.needs_window(out_tile_d0, out_full_d0):
        relayout.check_window(out_tile_d0, out_full_d0, partial_sum.dtype, store=False)
    if tiles.tile_m % 2:
      raise ValueError(f"3D out requires an even tile_m; got {tiles=}.")
  elif partial_sum is not None and partial_sum.ndim == 3:
    raise ValueError("A 3D partial_sum requires out_is_3d=True.")

  cfgs = GmmConfigs(
      dims=dims,
      tiles=tiles,
      lhs_cfgs=lhs_cfgs,
      rhs_cfgs=rhs_cfgs,
      out_dtype=jnp.dtype(out_dtype),
      acc_dtype=jnp.dtype(acc_dtype),
      has_partial_sum=partial_sum is not None,
      zero_init=zero_initialize,
      fuse_act=fuse_act,
      transpose_rhs=transpose_rhs,
      out_is_3d=out_is_3d,
  )
  # Paired tiles before tail chunks: both change how a group's partly filled last tile runs, so a call that
  # qualifies for the paired path takes it with tail_chunks off; any other call gets tail_chunks as if
  # paired_tiles were off. With paired_tiles off this block is skipped and the config is unchanged.
  # The paired path pays off only where a short tile can run the small matmul (tile_m >= 4 * paired_small_m).
  if paired_tiles and cfgs.supports_paired_tiles and cfgs.paired_use_small and vmem_limit_bytes is not None:
    paired = dataclasses.replace(cfgs, paired_tiles=True)
    members = dataclasses.replace(paired, paired_members=True)
    for candidate, supported in ((members, cfgs.supports_paired_members), (paired, True)):
      if supported and candidate.paired_tiles_vmem_bytes() <= vmem_limit_bytes:
        return candidate
  # Tail chunks, if asked for, only where they were checked bit-identical:
  # TPU7x, bf16 2D unquantized inputs and output without bias, an f32
  # accumulator, a single K step, tile_m 256/512/1024, and tile_n of at least
  # two whole MXU columns (see inner_kernel); and only if the deeper pipeline
  # fits VMEM and JAX supports it. kernel_main runs them only when enough tiles
  # are short.
  mxu_column_size = pltpu.get_tpu_info().mxu_column_size
  if (
      tail_chunks
      and _DEEP_OUT_BUFFERS
      and pltpu.get_tpu_info().chip_version == pltpu.ChipVersion.TPU_7X
      and lhs_cfgs.dtype == rhs_cfgs.dtype == cfgs.out_dtype == jnp.bfloat16
      and cfgs.acc_dtype == jnp.float32
      and not (lhs_cfgs.is_3d or out_is_3d or lhs_cfgs.quant_dtype is not None or has_lhs_scale)
      and not (rhs_cfgs.has_scale or rhs_cfgs.has_bias or partial_sum is not None or fuse_act is not None)
      and pl.cdiv(dims.size_k, tiles.tile_k) == 1
      and tiles.tile_m in (256, 512, 1024)
      and tiles.tile_n % mxu_column_size == 0
      and tiles.tile_n >= 2 * mxu_column_size
      and tiles.tile_m >= 2 * cfgs.tail_chunk_m
      and _tail_chunks_vmem_bytes(cfgs) <= (vmem_limit_bytes or 0)
  ):
    cfgs = dataclasses.replace(cfgs, tail_chunks=True)
  return cfgs


def get_metadata(cfgs: GmmConfigs) -> dict[str, str | int | float]:
  cfgs_dict = dataclasses.asdict(cfgs)
  ret = {}
  for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
    key = jax.tree_util.keystr(path, simple=True, separator=".")
    if not isinstance(val, str | int | float):
      val = str(val)
    ret[key] = val
  return ret


@jax.jit(
    static_argnames=[
        "tile_info",
        "vmem_limit_bytes",
        "precision",
        "preferred_element_type",
        "acc_dtype",
        "maybe_quantize_lhs",
        "zero_initialize",
        "fuse_act",
        "transpose_rhs",
        "out_is_3d",
        "tail_chunks",
        "paired_tiles",
    ]
)
def gmm_v2(
    lhs: jax.Array,  # [size_m, size_k]
    rhs: jax.Array,  # [size_group, size_k, size_n], or [size_group, size_n, size_k] if transposed
    group_sizes: jax.Array,  # int32[size_lhs_group]
    rhs_scale: jax.Array | None = None,  # [size_group, num_blocks, 1, out_size]
    rhs_bias: jax.Array | None = None,  # [size_group, 1, out_size]
    partial_sum: jax.Array | None = None,  # [size_m, size_n]
    group_offset: jax.Array | None = None,  # int32[1]
    lhs_scale: jax.Array | None = None,  # [1, 1] (per-tensor)
    *,
    tile_info: TileSizes | TileFn = calculate_tiling,  # pyrefly: ignore[bad-function-definition]
    vmem_limit_bytes: int | None = None,
    precision: jax.lax.Precision = jax.lax.Precision.DEFAULT,
    preferred_element_type: jnp.dtype | None = None,
    acc_dtype: jnp.dtype | None = None,
    maybe_quantize_lhs: bool = True,
    zero_initialize: bool = True,
    fuse_act: str | None = None,
    transpose_rhs: bool = False,
    out_is_3d: bool = False,
    tail_chunks: bool = False,
    paired_tiles: bool = False,
) -> jax.Array:
  """GMM kernel implemented with emit_pipeline.

  Dynamically calculate offset lhs/out tiles to reduce redundant computations.
  Additionally, it adjusts dma size based on number of valid rows and utilize
  triple buffering on weights to better utilize memory.

  Args:
    lhs: lhs with shape [size_m, size_k].
    rhs: rhs with shape [size_group, size_k, size_n], or
      [size_group, size_n, size_k] when transpose_rhs=True.
    group_sizes: The group sizes of lhs rows of shape [size_lhs_group,].
    rhs_scale: The rhs scale of shape [size_group, num_blocks, 1, out_size].
    rhs_bias: The rhs bias of shape [size_group, 1, out_size].
    partial_sum: Optional. Per-token partial sums of shape [size_m, size_n].
    group_offset: Optional. The group offset of shape [1,].
    lhs_scale: Optional per-tensor `[1, 1]` lhs scale. With maybe_quantize_lhs
      and a quantized rhs, it is used to quantize the (unquantized) lhs inside
      the kernel and the result is multiplied back by `scale`; when None, a
      quantized lhs uses the default dynamic per-block absmax calibration.
      Otherwise the accumulator is multiplied by `scale` after the matmul,
      before rhs_bias and partial_sum are added.
    tile_info: The tile sizes or tile function to use.
    vmem_limit_bytes: Optional vmem limit in bytes.
    precision: Unused. Exists for compatibility reasons.
    preferred_element_type: Optional jnp.dtype for the output matrix.
    acc_dtype: Optional jnp.dtype for the accumulator.
    maybe_quantize_lhs: Quantize lhs if set to True and rhs is quantized.
    zero_initialize: Whether to initialize unvisited output elements to zero.
    fuse_act: Activation function to fuse with GMM, None if no fusion.
    transpose_rhs: Interpret rhs as [size_group, size_n, size_k] and contract
      its last dimension without materializing a full rhs transpose.
    out_is_3d: If True, the output is written directly in the 3D layout
      [size_m, out_size_n // 128, 128], relayouted from [tile_m, tile_n] inside
      VMEM. A 3D lhs ([size_m, size_k // 128, 128]) is detected from lhs.ndim.
      Both require tile_k / tile_n to be a multiple of 128 that divides the
      dim. Tiles whose D0 (tile // 128) is not a multiple of 8 use full-D0
      blocks and relayout the tile window in VMEM.
    tail_chunks: On TPU7x, compute a tile whose valid rows fit in half of it
      in 128-row chunks (256-row with transpose_rhs) instead of one tile_m-row
      matmul, when at least 1/16 of the tiles are that short. Bit-identical;
      only for the configs make_gmm_configs allows, others ignore it.
    paired_tiles: If True, a 2D unquantized single-K call that fits vmem_limit_bytes covers two group members per
      grid step (see GmmConfigs.paired_tiles). Where it applies, it replaces tail_chunks.

  Returns:
    Output of shape [size_m, size_n] (or [size_m, size_n // 128, 128]).
  """

  del precision

  if group_offset is None:
    group_offset = jnp.array([0], dtype=jnp.int32)
  else:
    if jnp.isscalar(group_offset):
      group_offset = group_offset[None]

  if vmem_limit_bytes is None:
    vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)

  cfgs = make_gmm_configs(
      lhs,
      rhs,
      rhs_scale,
      rhs_bias,
      partial_sum,
      group_sizes,
      group_offset,
      tile_info=tile_info,
      vmem_limit_bytes=vmem_limit_bytes,
      out_dtype=preferred_element_type,
      acc_dtype=acc_dtype,
      maybe_quantize_lhs=maybe_quantize_lhs,
      zero_initialize=zero_initialize,
      fuse_act=fuse_act,
      lhs_scale=lhs_scale,
      transpose_rhs=transpose_rhs,
      out_is_3d=out_is_3d,
      tail_chunks=tail_chunks,
      paired_tiles=paired_tiles,
  )
  dims = cfgs.dims
  tiles = cfgs.tiles

  # Prepare block specs.
  lhs_scale_spec = None
  if cfgs.lhs_cfgs.has_scale:
    assert lhs_scale is not None
    lhs_scale = lhs_scale.astype(jnp.float32)
    lhs_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  else:
    lhs_scale = None

  rhs_scale_spec = rhs_bias_spec = None
  if rhs_scale is not None:
    rhs_scale = rhs_scale.astype(jnp.float32)
    rhs_scale_spec = pl.BlockSpec(memory_space=pltpu.HBM)
  if rhs_bias is not None:
    rhs_bias = rhs_bias.astype(jnp.float32)
    rhs_bias_spec = pl.BlockSpec(memory_space=pltpu.HBM)

  # Initialize scratch shapes.
  max_num_gm = dims.size_group + pl.cdiv(dims.size_m, tiles.tile_m) - 1
  acc_cols = 2 * tiles.tile_n if cfgs.fuse_act is not None else tiles.tile_n
  acc_shape = (tiles.tile_m, acc_cols)
  if cfgs.paired_tiles:
    # One padding gm tile for an odd count; acc_ref is unused (single K step).
    max_num_gm += 1
    acc_shape = (dims.size_lhs_sublane, pltpu.get_tpu_info().num_lanes)
  num_lanes = pltpu.get_tpu_info().num_lanes
  if cfgs.out_window:
    partial_out_shape = (pl.cdiv(cfgs.out_size_n, tiles.tile_n), dims.size_lhs_sublane, tiles.tile_n)
  elif cfgs.out_is_3d:
    partial_out_shape = (dims.size_lhs_sublane, cfgs.out_tile_d0, num_lanes)
  else:
    partial_out_shape = (dims.size_lhs_sublane, tiles.tile_n)
  scratch_shapes = [
      # partial_out_ref
      pltpu.VMEM(partial_out_shape, cfgs.out_dtype),
      # acc_ref
      pltpu.VMEM(acc_shape, cfgs.acc_dtype),
      # metadata_ref
      MetadataRef(
          gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
          gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
      ),
  ]

  if cfgs.zero_init:
    # TODO: Create better heuristics for determining this value.
    target_zero_ref_bytes = _ZERO_REF_BYTES

    # Zero initialization is done by tiling size_m dim where each tile invokes
    # zero initializing DMA for up-to tile_zero_m rows. This means larger
    # tile_zero_m will result in fewer number of tiles and lead to smaller
    # overhead. However, in order to invoke DMA call up-to tile_zero_m rows, we
    # need to store equivalent sized memory in VMEM buffer for the duration of
    # DMA. Storing [tile_zero_m, size_n] in buffer will trigger OOM if
    # tile_zero_m is too large. Instead, if we set column size as num_lanes
    # (which is smallest allowed column size for DMA) and reuse the buffer by
    # size_n//num_lanes times in a single tile, we can significantly increase
    # tile_zero_m without triggering OOM.
    out_bytes = jnp.dtype(cfgs.out_dtype).itemsize
    if cfgs.out_is_3d:
      # A row is a whole [D0, 128] slab; the zero buffer holds full slabs,
      # tile_zero_m a multiple of the sublane block. VMEM pads D0 up to the
      # sublane tiling, so budget with the padded size.
      out_d0 = align_to(cfgs.out_size_n, num_lanes) // num_lanes
      sublane = dims.size_lhs_sublane
      sublane_tiling = pltpu.get_tpu_info().get_sublane_tiling(cfgs.out_dtype)
      row_bytes = align_to(out_d0, sublane_tiling) * num_lanes * out_bytes
      tile_zero_m = target_zero_ref_bytes // row_bytes // sublane * sublane
      tile_zero_m = max(sublane, min(tile_zero_m, dims.size_m))
      zero_shape = (tile_zero_m, out_d0, num_lanes)
    else:
      tile_zero_m = target_zero_ref_bytes // num_lanes // out_bytes
      tile_zero_m = min(tile_zero_m, dims.size_m)
      zero_shape = (tile_zero_m, num_lanes)

    scratch_shapes += [
        pltpu.VMEM(zero_shape, cfgs.out_dtype),
        pltpu.SemaphoreType.DMA((1,)),
    ]
  else:
    scratch_shapes += [None, None]

  aligned_n = align_to(cfgs.out_size_n, num_lanes)
  if cfgs.out_is_3d:
    out_init = jax.ShapeDtypeStruct((dims.size_m, aligned_n // num_lanes, num_lanes), cfgs.out_dtype)
  else:
    out_init = jax.ShapeDtypeStruct((dims.size_m, aligned_n), cfgs.out_dtype)
  lhs_in = LhsRef(value=lhs, scale=lhs_scale)
  rhs_weights = WeightsRef(weight=rhs, scale=rhs_scale, bias=rhs_bias)
  partial_sum_spec = None
  if partial_sum is not None:
    partial_sum_spec = pl.BlockSpec(memory_space=pltpu.HBM)

  input_output_aliases = {}
  if partial_sum is not None:
    flat_args_preceding = (group_sizes, group_offset, lhs_in, rhs_weights)
    leaves = jax.tree_util.tree_leaves(flat_args_preceding)
    partial_sum_idx = sum(1 for x in leaves if x is not None)
    input_output_aliases = {partial_sum_idx: 0}

  out = pl.pallas_call(
      functools.partial(kernel_main, cfgs=cfgs),
      out_shape=out_init,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          in_specs=[
              LhsRef(
                  value=pl.BlockSpec(memory_space=pltpu.HBM),
                  scale=lhs_scale_spec,
              ),
              WeightsRef(
                  weight=pl.BlockSpec(memory_space=pltpu.HBM),
                  scale=rhs_scale_spec,
                  bias=rhs_bias_spec,
              ),
              partial_sum_spec,
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
          scratch_shapes=scratch_shapes,  # pyrefly: ignore[bad-argument-type]
      ),
      compiler_params=pltpu.CompilerParams(
          vmem_limit_bytes=vmem_limit_bytes,
          disable_bounds_checks=True,
      ),
      name=get_scope_name(cfgs),
      cost_estimate=get_cost_estimate(cfgs),
      metadata=get_metadata(cfgs),  # pyrefly: ignore[bad-argument-type]
      input_output_aliases=input_output_aliases,
  )(group_sizes, group_offset, lhs_in, rhs_weights, partial_sum)
  if cfgs.out_is_3d:
    return out
  return out[:, : cfgs.out_size_n]
