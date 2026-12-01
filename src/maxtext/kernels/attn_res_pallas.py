# Copyright 2026 Google LLC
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

"""Fused Pallas TPU kernel for Attention Residuals (AttnRes) RMSNorm + softmax pooling.

Avoids materializing the concatenated `[..., K, D]` tensor and its fp32 copy in HBM:
reads `blocks` and `prefix_sum` directly in bf16/f32, computes fp32 RMSNorm, dot-product
scores, masked softmax, and weighted sum inside VMEM, and saves only `[T, 128]` fp32
`probs` and `inv_rms` for backward (~320 KiB vs ~1.64 GiB at T=4096, K=10, D=7168).
"""

import math
import os
from typing import Optional

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

_MAX_VMEM_BLOCKS_BYTES = 8 * 1024 * 1024


def _spec_axes(spec: jax.sharding.PartitionSpec) -> set[str]:
  axes: set[str] = set()
  for p in spec:
    if isinstance(p, tuple):
      axes.update(p)
    elif p is not None:
      axes.add(p)
  return axes


def _choose_bt(t_local: int, m: int, d: int, itemsize: int) -> Optional[int]:
  for bt in (32, 16, 8):
    if t_local % bt == 0 and m * bt * d * itemsize <= _MAX_VMEM_BLOCKS_BYTES:
      return bt
  return None


def _can_use_pallas(
    blocks: jnp.ndarray,
    prefix: jnp.ndarray,
    *,
    interpret: bool = False,
) -> Optional[tuple[Optional[jax.sharding.Mesh], Optional[jax.sharding.PartitionSpec], int]]:
  """Returns `(mesh, lead_spec, bt)` if the fused Pallas TPU kernel applies, else None."""
  if not interpret:
    if os.environ.get("MAXTEXT_PALLAS_ATTN_RES", "1") == "0":
      return None
    try:
      if not pltpu.is_tpu_device():
        return None
    except ValueError:
      return None

  if blocks.ndim < 3 or prefix.ndim != blocks.ndim - 1:
    return None
  m, d = blocks.shape[-2], blocks.shape[-1]
  if m <= 0 or m + 1 > 128 or d % 128 != 0:
    return None
  if blocks.dtype not in (jnp.bfloat16, jnp.float32) or prefix.dtype not in (jnp.bfloat16, jnp.float32):
    return None

  b_sharding = getattr(jax.typeof(blocks), "sharding", None)
  p_sharding = getattr(jax.typeof(prefix), "sharding", None)
  mesh = None
  lead_spec = None
  local_lead_shape = blocks.shape[:-2]

  if isinstance(b_sharding, jax.sharding.NamedSharding) and b_sharding.mesh.size > 1:
    if jax.sharding.AxisType.Explicit not in b_sharding.mesh.axis_types:
      return None
    if not isinstance(p_sharding, jax.sharding.NamedSharding):
      return None
    b_parts = b_sharding.spec.partitions
    p_parts = p_sharding.spec.partitions
    if len(b_parts) < blocks.ndim:
      b_parts = b_parts + (None,) * (blocks.ndim - len(b_parts))
    if len(p_parts) < prefix.ndim:
      p_parts = p_parts + (None,) * (prefix.ndim - len(p_parts))
    # D and M must be unsharded; leading token axes must match between blocks and prefix.
    if b_parts[-1] is not None or b_parts[-2] is not None or p_parts[-1] is not None:
      return None
    if b_parts[:-2] != p_parts[:-1]:
      return None
    mesh = b_sharding.mesh
    lead_spec = jax.sharding.PartitionSpec(*b_parts[:-2])
    local_lead_shape = tuple(
        dim // math.prod(mesh.shape[a] for a in ((ax,) if isinstance(ax, str) else ax)) if ax is not None else dim
        for dim, ax in zip(blocks.shape[:-2], b_parts[:-2])
    )

  t_local = math.prod(local_lead_shape)
  out_dtype = jnp.result_type(blocks.dtype, prefix.dtype)
  bt = _choose_bt(t_local, m, d, jnp.dtype(out_dtype).itemsize)
  if bt is None:
    return None
  return mesh, lead_spec, bt


def _attn_res_fwd_local(
    blocks_mtd: jnp.ndarray,
    prefix_td: jnp.ndarray,
    sw: jnp.ndarray,
    valid_smem: jnp.ndarray,
    *,
    eps: float,
    bt: int,
    interpret: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Local-shard fused AttnRes forward kernel on `[M, T, D]` blocks and `[T, D]` prefix."""
  m, t, d = blocks_mtd.shape
  k = m + 1
  n_tiles = t // bt
  inv_d = 1.0 / float(d)
  mat = getattr(jax.typeof(prefix_td), "manual_axis_type", None)

  def _fwd_kernel(valid_ref, blocks_ref, prefix_ref, sw_ref, out_ref, probs_ref, inv_rms_ref):
    sw_v = sw_ref[0, :]  # [D] f32
    scores = []
    inv_rms = []
    for s in range(m):
      vs = blocks_ref[s, :, :].astype(jnp.float32)  # [bt, D]
      r = lax.rsqrt(jnp.sum(vs * vs, axis=-1) * inv_d + eps)
      scores.append(jnp.sum(vs * sw_v[None, :], axis=-1) * r)
      inv_rms.append(r)
    vp = prefix_ref[...].astype(jnp.float32)
    rp = lax.rsqrt(jnp.sum(vp * vp, axis=-1) * inv_d + eps)
    scores.append(jnp.sum(vp * sw_v[None, :], axis=-1) * rp)
    inv_rms.append(rp)

    # Masked softmax across the K slots; slot M (prefix_sum) is always valid.
    m_max = scores[m]
    for s in range(m):
      m_max = jnp.where(valid_ref[s] != 0, jnp.maximum(m_max, scores[s]), m_max)

    exps = []
    denom = jnp.zeros((bt,), dtype=jnp.float32)
    for s in range(m):
      e = jnp.where(valid_ref[s] != 0, jnp.exp(scores[s] - m_max), 0.0)
      exps.append(e)
      denom = denom + e
    ep = jnp.exp(scores[m] - m_max)
    exps.append(ep)
    denom = denom + ep
    inv_denom = 1.0 / denom
    probs = [e * inv_denom for e in exps]

    acc = probs[m][:, None] * vp
    for s in range(m):
      acc = acc + probs[s][:, None] * blocks_ref[s, :, :].astype(jnp.float32)
    out_ref[...] = acc.astype(out_ref.dtype)

    iota_k = lax.broadcasted_iota(jnp.int32, (bt, 128), 1)
    p_mat = jnp.zeros((bt, 128), dtype=jnp.float32)
    r_mat = jnp.zeros((bt, 128), dtype=jnp.float32)
    for s in range(k):
      mask = iota_k == s
      p_mat = jnp.where(mask, probs[s][:, None], p_mat)
      r_mat = jnp.where(mask, inv_rms[s][:, None], r_mat)
    probs_ref[...] = p_mat
    inv_rms_ref[...] = r_mat

  return pl.pallas_call(
      _fwd_kernel,
      out_shape=(
          jax.ShapeDtypeStruct((t, d), prefix_td.dtype, manual_axis_type=mat),
          jax.ShapeDtypeStruct((t, 128), jnp.float32, manual_axis_type=mat),
          jax.ShapeDtypeStruct((t, 128), jnp.float32, manual_axis_type=mat),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(n_tiles,),
          in_specs=[
              pl.BlockSpec((m, bt, d), lambda i, _: (0, i, 0)),
              pl.BlockSpec((bt, d), lambda i, _: (i, 0)),
              pl.BlockSpec((1, d), lambda i, _: (0, 0)),
          ],
          out_specs=(
              pl.BlockSpec((bt, d), lambda i, _: (i, 0)),
              pl.BlockSpec((bt, 128), lambda i, _: (i, 0)),
              pl.BlockSpec((bt, 128), lambda i, _: (i, 0)),
          ),
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
      interpret=pltpu.InterpretParams() if interpret else False,
      name="attn_res_fwd_pallas",
  )(valid_smem, blocks_mtd, prefix_td, sw[None, :])


def _attn_res_bwd_local(
    blocks_mtd: jnp.ndarray,
    prefix_td: jnp.ndarray,
    sw: jnp.ndarray,
    probs_mat: jnp.ndarray,
    inv_rms_mat: jnp.ndarray,
    g_td: jnp.ndarray,
    *,
    bt: int,
    interpret: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Local-shard fused AttnRes backward kernel."""
  m, t, d = blocks_mtd.shape
  k = m + 1
  n_tiles = t // bt
  inv_d = 1.0 / float(d)
  mat = getattr(jax.typeof(g_td), "manual_axis_type", None)

  def _bwd_kernel(
      blocks_ref,
      prefix_ref,
      sw_ref,
      probs_ref,
      inv_rms_ref,
      g_ref,
      dblocks_ref,
      dprefix_ref,
      dw_out_ref,
      dw_acc_ref,
  ):
    tid = pl.program_id(0)

    @pl.when(tid == 0)
    def _init():
      dw_acc_ref[...] = jnp.zeros((1, d), dtype=jnp.float32)

    sw_v = sw_ref[0, :]  # [D] f32
    g_v = g_ref[...].astype(jnp.float32)  # [bt, D]
    p_mat = probs_ref[...]
    r_mat = inv_rms_ref[...]
    iota_k = lax.broadcasted_iota(jnp.int32, (bt, 128), 1)
    probs = [jnp.sum(jnp.where(iota_k == s, p_mat, 0.0), axis=-1) for s in range(k)]
    inv_rms = [jnp.sum(jnp.where(iota_k == s, r_mat, 0.0), axis=-1) for s in range(k)]

    dp = []
    q = []
    dot_p_dp = jnp.zeros((bt,), dtype=jnp.float32)
    for s in range(m):
      vs = blocks_ref[s, :, :].astype(jnp.float32)
      dp_s = jnp.sum(g_v * vs, axis=-1)
      q_s = jnp.sum(vs * sw_v[None, :], axis=-1)
      dp.append(dp_s)
      q.append(q_s)
      dot_p_dp = dot_p_dp + probs[s] * dp_s
    vp = prefix_ref[...].astype(jnp.float32)
    dp_p = jnp.sum(g_v * vp, axis=-1)
    q_p = jnp.sum(vp * sw_v[None, :], axis=-1)
    dp.append(dp_p)
    q.append(q_p)
    dot_p_dp = dot_p_dp + probs[m] * dp_p

    dw_tile = jnp.zeros((d,), dtype=jnp.float32)
    for s in range(m):
      vs = blocks_ref[s, :, :].astype(jnp.float32)
      a_s = probs[s] * (dp[s] - dot_p_dp) * inv_rms[s]
      b_s = (a_s * inv_rms[s] * inv_rms[s] * q[s]) * inv_d
      dv_s = probs[s][:, None] * g_v + a_s[:, None] * sw_v[None, :] - b_s[:, None] * vs
      dblocks_ref[s, :, :] = dv_s.astype(dblocks_ref.dtype)
      dw_tile = dw_tile + jnp.sum(a_s[:, None] * vs, axis=0)

    a_p = probs[m] * (dp[m] - dot_p_dp) * inv_rms[m]
    b_p = (a_p * inv_rms[m] * inv_rms[m] * q[m]) * inv_d
    dv_p = probs[m][:, None] * g_v + a_p[:, None] * sw_v[None, :] - b_p[:, None] * vp
    dprefix_ref[...] = dv_p.astype(dprefix_ref.dtype)
    dw_tile = dw_tile + jnp.sum(a_p[:, None] * vp, axis=0)

    dw_acc_ref[0, :] = dw_acc_ref[0, :] + dw_tile

    @pl.when(tid == n_tiles - 1)
    def _finish():
      dw_out_ref[...] = dw_acc_ref[...]

  dblocks, dprefix, dw_2d = pl.pallas_call(
      _bwd_kernel,
      out_shape=(
          jax.ShapeDtypeStruct((m, t, d), blocks_mtd.dtype, manual_axis_type=mat),
          jax.ShapeDtypeStruct((t, d), prefix_td.dtype, manual_axis_type=mat),
          jax.ShapeDtypeStruct((1, d), jnp.float32, manual_axis_type=mat),
      ),
      grid=(n_tiles,),
      in_specs=[
          pl.BlockSpec((m, bt, d), lambda i: (0, i, 0)),
          pl.BlockSpec((bt, d), lambda i: (i, 0)),
          pl.BlockSpec((1, d), lambda i: (0, 0)),
          pl.BlockSpec((bt, 128), lambda i: (i, 0)),
          pl.BlockSpec((bt, 128), lambda i: (i, 0)),
          pl.BlockSpec((bt, d), lambda i: (i, 0)),
      ],
      out_specs=(
          pl.BlockSpec((m, bt, d), lambda i: (0, i, 0)),
          pl.BlockSpec((bt, d), lambda i: (i, 0)),
          pl.BlockSpec((1, d), lambda i: (0, 0)),
      ),
      scratch_shapes=[pltpu.VMEM((1, d), jnp.float32)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
      interpret=pltpu.InterpretParams() if interpret else False,
      name="attn_res_bwd_pallas",
  )(blocks_mtd, prefix_td, sw[None, :], probs_mat, inv_rms_mat, g_td)
  return dblocks, dprefix, dw_2d[0]


def maybe_attn_res_pallas(
    prefix_sum: jnp.ndarray,
    block_buffer: jnp.ndarray,
    proj_weight: jnp.ndarray,
    norm_weight: jnp.ndarray,
    *,
    epsilon: float = 1e-5,
    num_committed: Optional[jnp.ndarray] = None,
    interpret: bool = False,
) -> Optional[jnp.ndarray]:
  """Runs fused Pallas TPU AttnRes if supported for the inputs/sharding, else returns None."""
  cfg = _can_use_pallas(block_buffer, prefix_sum, interpret=interpret)
  if cfg is None:
    return None
  mesh, lead_spec, bt = cfg
  out_dtype = jnp.result_type(block_buffer.dtype, prefix_sum.dtype)
  m, d = block_buffer.shape[-2], block_buffer.shape[-1]

  b_spec = None if lead_spec is None else jax.sharding.PartitionSpec(*lead_spec, None, None)
  p_spec = None if lead_spec is None else jax.sharding.PartitionSpec(*lead_spec, None)
  aux_spec = None if lead_spec is None else jax.sharding.PartitionSpec(*lead_spec, None)
  rep1_spec = jax.sharding.PartitionSpec(None)
  red_axes = () if lead_spec is None else tuple(sorted(_spec_axes(lead_spec)))
  red_set = frozenset(red_axes)
  use_unreduced = bool(mesh is not None and red_axes)

  if mesh is not None:

    def _to_reduced(arr, ndim):
      cur_spec = jax.typeof(arr).sharding.spec
      base_parts = (None,) * ndim
      if tuple(cur_spec.partitions) != base_parts or not cur_spec.reduced <= red_set:
        arr = jax.sharding.reshard(arr, jax.sharding.PartitionSpec(*base_parts))
        cur_spec = jax.typeof(arr).sharding.spec
      if not use_unreduced:
        return arr
      missing = tuple(a for a in red_axes if a not in cur_spec.reduced)
      if not missing:
        return arr
      in_sp = jax.sharding.PartitionSpec(*base_parts, reduced=cur_spec.reduced)
      out_sp = jax.sharding.PartitionSpec(*base_parts, reduced=red_set)
      ax_arg = missing if len(missing) > 1 else missing[0]
      return jax.shard_map(
          lambda x: lax.pcast(x, ax_arg, to="reduced"),
          mesh=mesh,
          in_specs=in_sp,
          out_specs=out_sp,
      )(arr)

    proj_weight = _to_reduced(proj_weight, 2)
    norm_weight = _to_reduced(norm_weight, 1)

  sw = norm_weight.astype(jnp.float32) * proj_weight.astype(jnp.float32)[:, 0]  # [D] f32
  if num_committed is None:
    valid_smem = jnp.ones((m,), dtype=jnp.int32)
  else:
    valid_smem = (jnp.arange(m, dtype=jnp.int32) < jnp.asarray(num_committed, jnp.int32)).astype(jnp.int32)

  blocks_in = block_buffer.astype(out_dtype)
  prefix_in = prefix_sum.astype(out_dtype)
  sw_in_spec = jax.sharding.PartitionSpec(None, reduced=red_set) if use_unreduced else rep1_spec
  dsw_out_spec = jax.sharding.PartitionSpec(None, unreduced=red_set) if use_unreduced else rep1_spec

  def _run_fwd(b_arr, p_arr, sw_arr, v_arr):
    def _local(bl, pl_, swl, vl):
      lead = pl_.shape[:-1]
      t_loc = math.prod(lead)
      b_mtd = jnp.moveaxis(bl, -2, 0).reshape(m, t_loc, d)
      y_td, pm, rm = _attn_res_fwd_local(b_mtd, pl_.reshape(t_loc, d), swl, vl, eps=epsilon, bt=bt, interpret=interpret)
      return y_td.reshape(*lead, d), pm.reshape(*lead, 128), rm.reshape(*lead, 128)

    if mesh is not None:
      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(b_spec, p_spec, sw_in_spec, rep1_spec),
          out_specs=(p_spec, aux_spec, aux_spec),
          check_vma=use_unreduced,
      )(b_arr, p_arr, sw_arr, v_arr)
    return _local(b_arr, p_arr, sw_arr, v_arr)

  def _run_bwd(b_arr, p_arr, sw_arr, pm_arr, rm_arr, g_arr):
    def _local(bl, pl_, swl, pml, rml, gl):
      lead = pl_.shape[:-1]
      t_loc = math.prod(lead)
      b_mtd = jnp.moveaxis(bl, -2, 0).reshape(m, t_loc, d)
      db_mtd, dp_td, dsw = _attn_res_bwd_local(
          b_mtd,
          pl_.reshape(t_loc, d),
          swl,
          pml.reshape(t_loc, 128),
          rml.reshape(t_loc, 128),
          gl.reshape(t_loc, d),
          bt=bt,
          interpret=interpret,
      )
      if use_unreduced:
        ax_arg = red_axes if len(red_axes) > 1 else red_axes[0]
        dsw = lax.pcast(dsw, ax_arg, to="unreduced")
      elif red_axes:
        dsw = jax.lax.psum(dsw, red_axes)
      db = jnp.moveaxis(db_mtd.reshape(m, *lead, d), 0, -2)
      return db, dp_td.reshape(*lead, d), dsw

    if mesh is not None:
      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(b_spec, p_spec, sw_in_spec, aux_spec, aux_spec, p_spec),
          out_specs=(b_spec, p_spec, dsw_out_spec),
          check_vma=use_unreduced,
      )(b_arr, p_arr, sw_arr, pm_arr, rm_arr, g_arr)
    return _local(b_arr, p_arr, sw_arr, pm_arr, rm_arr, g_arr)

  @jax.custom_vjp
  def _fused_op(b_arr, p_arr, sw_arr, v_arr):
    y, _, _ = _run_fwd(b_arr, p_arr, sw_arr, v_arr)
    return y

  def _fused_fwd(b_arr, p_arr, sw_arr, v_arr):
    y, pm, rm = _run_fwd(b_arr, p_arr, sw_arr, v_arr)
    return y, (b_arr, p_arr, sw_arr, pm, rm)

  def _fused_bwd(res, g):
    b_arr, p_arr, sw_arr, pm, rm = res
    db, dp, dsw = _run_bwd(b_arr, p_arr, sw_arr, pm, rm, g)
    return db, dp, dsw, None

  _fused_op.defvjp(_fused_fwd, _fused_bwd)
  return _fused_op(blocks_in, prefix_in, sw, valid_smem)
