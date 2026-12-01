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

"""Fused Pallas TPU kernels for Kimi Delta Attention (KDA) boundary ops.

Provides two bf16-I/O, fp32-compute Pallas TPU kernels with custom VJPs:
  1. `maybe_short_conv1d_pallas`: causal depthwise 1D convolution + optional SiLU
     and optional padding mask, keeping all fp32 intermediates in VMEM (0 HBM temp).
  2. `maybe_gated_rmsnorm_pallas`: head-wise `RMSNorm(o) * sigmoid(g)` in a single
     bf16 HBM pass with fp32 VMEM compute (0 HBM temp).
"""

import math
import os
from typing import Optional

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


def _spec_axes(spec: jax.sharding.PartitionSpec) -> set[str]:
  axes: set[str] = set()
  for p in spec:
    if isinstance(p, tuple):
      axes.update(p)
    elif p is not None:
      axes.add(p)
  return axes


def _axis_size(mesh: jax.sharding.Mesh, ax) -> int:
  if ax is None:
    return 1
  if isinstance(ax, str):
    return mesh.shape[ax]
  return math.prod(mesh.shape[a] for a in ax)


def _pad_parts(spec: jax.sharding.PartitionSpec, ndim: int) -> tuple:
  parts = spec.partitions
  return parts + (None,) * (ndim - len(parts)) if len(parts) < ndim else parts


def _tpu_enabled(env_var: str, interpret: bool) -> bool:
  if interpret:
    return True
  if os.environ.get(env_var, "1") == "0":
    return False
  try:
    return pltpu.is_tpu_device()
  except ValueError:
    return False


# ==============================================================================
# 1. Fused Depthwise Causal Short Convolution (+ SiLU + Optional Valid Mask)
# ==============================================================================
def _short_conv1d_fwd_local(
    x: jnp.ndarray,
    w: jnp.ndarray,
    valid_mask: Optional[jnp.ndarray],
    *,
    k: int,
    bt: int,
    bc: int,
    activation: str,
    interpret: bool = False,
) -> jnp.ndarray:
  """Local-shard causal depthwise conv1d forward: x [B, T, C], w [K, C]."""
  b, t, c = x.shape
  nt, nc = t // bt, c // bc
  has_mask = valid_mask is not None
  mat = getattr(jax.typeof(x), "manual_axis_type", None)
  if has_mask:
    m_4d = jnp.broadcast_to(valid_mask.astype(jnp.float32).reshape(b, nt, 1, bt), (b, nt, 8, bt))

  def _fwd_kernel(*args):
    if has_mask:
      x_ref, w_ref, m_ref, out_ref, prev_ref = args
    else:
      x_ref, w_ref, out_ref, prev_ref = args
    t_id = pl.program_id(2)

    @pl.when(t_id == 0)
    def _zero_prev():
      prev_ref[...] = jnp.zeros((bt, bc), dtype=jnp.float32)

    xt = x_ref[0, :, :].astype(jnp.float32)
    if has_mask:
      xt = xt * m_ref[0, 0, 0, :][:, None]
    prev_x = prev_ref[...]
    w_v = w_ref[...]  # [k, bc] f32
    iota_t = lax.broadcasted_iota(jnp.int32, (bt, bc), 0)

    acc = xt * w_v[k - 1 : k, :]
    for d in range(1, k):
      x_d = jnp.where(iota_t < d, pltpu.roll(prev_x, d, axis=0), pltpu.roll(xt, d, axis=0))
      acc = acc + x_d * w_v[k - 1 - d : k - d, :]

    if activation == "silu":
      acc = acc * jax.nn.sigmoid(acc)
    out_ref[0, :, :] = acc.astype(out_ref.dtype)
    prev_ref[...] = xt

  in_specs = [
      pl.BlockSpec((1, bt, bc), lambda bi, ci, ti: (bi, ti, ci)),
      pl.BlockSpec((k, bc), lambda bi, ci, ti: (0, ci)),
  ]
  inputs = [x, w]
  if has_mask:
    in_specs.append(pl.BlockSpec((1, 1, 8, bt), lambda bi, ci, ti: (bi, ti, 0, 0)))
    inputs.append(m_4d)

  return pl.pallas_call(
      _fwd_kernel,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype, manual_axis_type=mat),
      grid=(b, nc, nt),
      in_specs=in_specs,
      out_specs=pl.BlockSpec((1, bt, bc), lambda bi, ci, ti: (bi, ti, ci)),
      scratch_shapes=[pltpu.VMEM((bt, bc), jnp.float32)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
      interpret=pltpu.InterpretParams() if interpret else False,
      name="short_conv1d_fwd_pallas",
  )(*inputs)


def _short_conv1d_bwd_local(
    x: jnp.ndarray,
    w: jnp.ndarray,
    valid_mask: Optional[jnp.ndarray],
    g: jnp.ndarray,
    *,
    k: int,
    bt: int,
    bc: int,
    activation: str,
    interpret: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Local-shard causal depthwise conv1d backward: returns (dx [B, T, C], dw [K, C])."""
  b, t, c = x.shape
  nt, nc = t // bt, c // bc
  has_mask = valid_mask is not None
  mat = getattr(jax.typeof(g), "manual_axis_type", None)
  if has_mask:
    m_4d = jnp.broadcast_to(valid_mask.astype(jnp.float32).reshape(b, nt, 1, bt), (b, nt, 8, bt))

  def _bwd_kernel(*args):
    if has_mask:
      x_ref, xp_ref, w_ref, g_ref, m_ref, mp_ref, dx_ref, dw_out_ref, next_du_ref, dw_acc_ref = args
    else:
      x_ref, xp_ref, w_ref, g_ref, dx_ref, dw_out_ref, next_du_ref, dw_acc_ref = args
    step = pl.program_id(2)
    rev_t = nt - 1 - step

    @pl.when(step == 0)
    def _init():
      next_du_ref[...] = jnp.zeros((bt, bc), dtype=jnp.float32)
      dw_acc_ref[...] = jnp.zeros((k, bc), dtype=jnp.float32)

    xt = x_ref[0, :, :].astype(jnp.float32)
    xp = xp_ref[0, :, :].astype(jnp.float32)
    if has_mask:
      m_v = m_ref[0, 0, 0, :]
      xt = xt * m_v[:, None]
      xp = xp * mp_ref[0, 0, 0, :][:, None]
    xp = jnp.where(rev_t == 0, 0.0, xp)

    w_v = w_ref[...]
    g_v = g_ref[0, :, :].astype(jnp.float32)
    iota_t = lax.broadcasted_iota(jnp.int32, (bt, bc), 0)

    x_shifts = [xt]
    u = xt * w_v[k - 1 : k, :]
    for d in range(1, k):
      x_d = jnp.where(iota_t < d, pltpu.roll(xp, d, axis=0), pltpu.roll(xt, d, axis=0))
      x_shifts.append(x_d)
      u = u + x_d * w_v[k - 1 - d : k - d, :]

    if activation == "silu":
      sig = jax.nn.sigmoid(u)
      du = g_v * (sig * (1.0 + u * (1.0 - sig)))
    else:
      du = g_v

    dw_rows = [jnp.sum(du * x_shifts[k - 1 - j], axis=0) for j in range(k)]
    dw_acc_ref[...] = dw_acc_ref[...] + jnp.stack(dw_rows, axis=0)

    next_du = next_du_ref[...]
    dx = du * w_v[k - 1 : k, :]
    for d in range(1, k):
      du_plus_d = jnp.where(iota_t >= bt - d, pltpu.roll(next_du, bt - d, axis=0), pltpu.roll(du, bt - d, axis=0))
      dx = dx + du_plus_d * w_v[k - 1 - d : k - d, :]
    if has_mask:
      dx = dx * m_v[:, None]
    dx_ref[0, :, :] = dx.astype(dx_ref.dtype)
    next_du_ref[...] = du

    @pl.when(step == nt - 1)
    def _finish():
      dw_out_ref[0, :, :] = dw_acc_ref[...]

  in_specs = [
      pl.BlockSpec((1, bt, bc), lambda bi, ci, s: (bi, nt - 1 - s, ci)),
      pl.BlockSpec((1, bt, bc), lambda bi, ci, s: (bi, jnp.maximum(nt - 2 - s, 0), ci)),
      pl.BlockSpec((k, bc), lambda bi, ci, s: (0, ci)),
      pl.BlockSpec((1, bt, bc), lambda bi, ci, s: (bi, nt - 1 - s, ci)),
  ]
  inputs = [x, x, w, g]
  if has_mask:
    in_specs.append(pl.BlockSpec((1, 1, 8, bt), lambda bi, ci, s: (bi, nt - 1 - s, 0, 0)))
    in_specs.append(pl.BlockSpec((1, 1, 8, bt), lambda bi, ci, s: (bi, jnp.maximum(nt - 2 - s, 0), 0, 0)))
    inputs.extend([m_4d, m_4d])

  dx, dw_b = pl.pallas_call(
      _bwd_kernel,
      out_shape=(
          jax.ShapeDtypeStruct(x.shape, x.dtype, manual_axis_type=mat),
          jax.ShapeDtypeStruct((b, k, c), jnp.float32, manual_axis_type=mat),
      ),
      grid=(b, nc, nt),
      in_specs=in_specs,
      out_specs=(
          pl.BlockSpec((1, bt, bc), lambda bi, ci, s: (bi, nt - 1 - s, ci)),
          pl.BlockSpec((1, k, bc), lambda bi, ci, s: (bi, 0, ci)),
      ),
      scratch_shapes=[
          pltpu.VMEM((bt, bc), jnp.float32),
          pltpu.VMEM((k, bc), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
      interpret=pltpu.InterpretParams() if interpret else False,
      name="short_conv1d_bwd_pallas",
  )(*inputs)
  return dx, jnp.sum(dw_b, axis=0)


def maybe_short_conv1d_pallas(
    x: jnp.ndarray,
    kernel: jnp.ndarray,
    *,
    activation: str = "silu",
    out_dtype: jnp.dtype = jnp.bfloat16,
    valid_mask: Optional[jnp.ndarray] = None,
    interpret: bool = False,
) -> Optional[jnp.ndarray]:
  """Runs fused Pallas TPU causal depthwise conv1d if supported, else returns None.

  Args:
    x: `[B, T, C]` activation tensor (bf16 or f32).
    kernel: `[K, 1, C]` convolution kernel (cast to f32 inside).
    activation: `'silu'` or `'none'`.
    out_dtype: Output dtype (must match `x.dtype` for zero-cast fused path).
    valid_mask: Optional `[B, T]` boolean mask (False on padding).
    interpret: Force CPU Pallas interpret mode (for unit tests).
  """
  if not _tpu_enabled("MAXTEXT_PALLAS_KDA_CONV", interpret):
    return None
  if x.ndim != 3 or kernel.ndim != 3 or kernel.shape[1] != 1:
    return None
  if activation not in ("silu", "none"):
    return None
  if x.dtype not in (jnp.bfloat16, jnp.float32) or jnp.dtype(out_dtype) != jnp.dtype(x.dtype):
    return None
  k = kernel.shape[0]
  if k <= 0 or k > 8:
    return None

  x_sharding = getattr(jax.typeof(x), "sharding", None)
  w_sharding = getattr(jax.typeof(kernel), "sharding", None)
  mesh = None
  x_spec = None
  w_spec = None
  m_spec = None
  b_loc, t_loc, c_loc = x.shape

  if isinstance(x_sharding, jax.sharding.NamedSharding) and x_sharding.mesh.size > 1:
    if jax.sharding.AxisType.Explicit not in x_sharding.mesh.axis_types:
      return None
    if not isinstance(w_sharding, jax.sharding.NamedSharding):
      return None
    x_parts = _pad_parts(x_sharding.spec, 3)
    w_parts = _pad_parts(w_sharding.spec, 3)
    # Sequence axis (dim 1) must be unsharded; channel sharding must match kernel dim 2.
    if x_parts[1] is not None or w_parts[0] is not None or w_parts[1] is not None:
      return None
    if x_parts[2] != w_parts[2]:
      return None
    mesh = x_sharding.mesh
    x_spec = jax.sharding.PartitionSpec(*x_parts)
    w_spec = jax.sharding.PartitionSpec(None, x_parts[2])
    m_spec = jax.sharding.PartitionSpec(x_parts[0], None)
    if valid_mask is not None:
      m_sh = getattr(jax.typeof(valid_mask), "sharding", None)
      if not isinstance(m_sh, jax.sharding.NamedSharding):
        return None
      if _pad_parts(m_sh.spec, 2) != (x_parts[0], None):
        return None
    b_loc = x.shape[0] // _axis_size(mesh, x_parts[0])
    c_loc = x.shape[2] // _axis_size(mesh, x_parts[2])

  # Choose TPU-aligned tile sizes (bt >= k and multiple of 128 if mask else 8; bc multiple of 128).
  bt_candidates = (256, 128, 64) if valid_mask is None else (256, 128)
  bt = next((cand for cand in bt_candidates if cand >= k and t_loc % cand == 0), None)
  bc = next((cand for cand in (2048, 1024, 512, 256, 128) if c_loc % cand == 0), None)
  if bt is None or bc is None or b_loc <= 0:
    return None

  w_2d = kernel[:, 0, :].astype(jnp.float32)
  red_axes = () if x_spec is None else tuple(sorted(_spec_axes(x_spec) - _spec_axes(w_spec)))
  red_set = frozenset(red_axes)
  use_unreduced = bool(mesh is not None and red_axes)
  if use_unreduced:
    cur_w_spec = jax.typeof(w_2d).sharding.spec
    if not cur_w_spec.reduced <= red_set:
      w_2d = jax.sharding.reshard(w_2d, w_spec)
      cur_w_spec = jax.typeof(w_2d).sharding.spec
    missing = tuple(a for a in red_axes if a not in cur_w_spec.reduced)
    w_in_spec = jax.sharding.PartitionSpec(*w_spec.partitions, reduced=red_set)
    dw_out_spec = jax.sharding.PartitionSpec(*w_spec.partitions, unreduced=red_set)
    if missing:
      ax_arg = missing if len(missing) > 1 else missing[0]
      w_2d = jax.shard_map(
          lambda wl: lax.pcast(wl, ax_arg, to="reduced"),
          mesh=mesh,
          in_specs=jax.sharding.PartitionSpec(*w_spec.partitions, reduced=cur_w_spec.reduced),
          out_specs=w_in_spec,
      )(w_2d)
  else:
    w_in_spec = w_spec
    dw_out_spec = w_spec

  def _run_fwd(xa, wa, ma):
    def _local(xl, wl, ml):
      return _short_conv1d_fwd_local(xl, wl, ml, k=k, bt=bt, bc=bc, activation=activation, interpret=interpret)

    if mesh is not None:
      if ma is None:
        return jax.shard_map(
            lambda xl, wl: _local(xl, wl, None),
            mesh=mesh,
            in_specs=(x_spec, w_in_spec),
            out_specs=x_spec,
            check_vma=use_unreduced,
        )(xa, wa)
      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(x_spec, w_in_spec, m_spec),
          out_specs=x_spec,
          check_vma=use_unreduced,
      )(xa, wa, ma)
    return _local(xa, wa, ma)

  def _run_bwd(xa, wa, ma, ga):
    def _local(xl, wl, ml, gl):
      dx, dw = _short_conv1d_bwd_local(xl, wl, ml, gl, k=k, bt=bt, bc=bc, activation=activation, interpret=interpret)
      if use_unreduced:
        ax_arg = red_axes if len(red_axes) > 1 else red_axes[0]
        dw = lax.pcast(dw, ax_arg, to="unreduced")
      elif red_axes:
        dw = jax.lax.psum(dw, red_axes)
      return dx, dw

    if mesh is not None:
      if ma is None:
        return jax.shard_map(
            lambda xl, wl, gl: _local(xl, wl, None, gl),
            mesh=mesh,
            in_specs=(x_spec, w_in_spec, x_spec),
            out_specs=(x_spec, dw_out_spec),
            check_vma=use_unreduced,
        )(xa, wa, ga)
      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(x_spec, w_in_spec, m_spec, x_spec),
          out_specs=(x_spec, dw_out_spec),
          check_vma=use_unreduced,
      )(xa, wa, ma, ga)
    return _local(xa, wa, ma, ga)

  if valid_mask is None:

    @jax.custom_vjp
    def _op(xa, wa):
      return _run_fwd(xa, wa, None)

    def _op_fwd(xa, wa):
      return _run_fwd(xa, wa, None), (xa, wa)

    def _op_bwd(res, g):
      xa, wa = res
      return _run_bwd(xa, wa, None, g)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op(x, w_2d)

  @jax.custom_vjp
  def _op_m(xa, wa, ma):
    return _run_fwd(xa, wa, ma)

  def _op_m_fwd(xa, wa, ma):
    return _run_fwd(xa, wa, ma), (xa, wa, ma)

  def _op_m_bwd(res, g):
    xa, wa, ma = res
    dx, dw = _run_bwd(xa, wa, ma, g)
    return dx, dw, None

  _op_m.defvjp(_op_m_fwd, _op_m_bwd)
  return _op_m(x, w_2d, valid_mask)


# ==============================================================================
# 2. Fused Head-Wise Gated RMSNorm: (RMSNorm(o, scale) * sigmoid(g)).astype(dtype)
# ==============================================================================
def _gated_rmsnorm_fwd_local(
    o: jnp.ndarray,
    g: jnp.ndarray,
    scale: jnp.ndarray,
    *,
    eps: float,
    bn: int,
    interpret: bool = False,
) -> jnp.ndarray:
  """Local-shard fused gated RMSNorm forward: o, g [N, D], scale [D] f32."""
  n, d = o.shape
  inv_d = 1.0 / float(d)
  mat = getattr(jax.typeof(o), "manual_axis_type", None)

  def _fwd_kernel(o_ref, g_ref, s_ref, out_ref):
    o32 = o_ref[...].astype(jnp.float32)
    g32 = g_ref[...].astype(jnp.float32)
    sv = s_ref[0, :]
    inv_rms = lax.rsqrt(jnp.sum(o32 * o32, axis=-1, keepdims=True) * inv_d + eps)
    out_ref[...] = ((o32 * inv_rms * sv[None, :]) * jax.nn.sigmoid(g32)).astype(out_ref.dtype)

  return pl.pallas_call(
      _fwd_kernel,
      out_shape=jax.ShapeDtypeStruct(o.shape, o.dtype, manual_axis_type=mat),
      grid=(n // bn,),
      in_specs=[
          pl.BlockSpec((bn, d), lambda i: (i, 0)),
          pl.BlockSpec((bn, d), lambda i: (i, 0)),
          pl.BlockSpec((1, d), lambda i: (0, 0)),
      ],
      out_specs=pl.BlockSpec((bn, d), lambda i: (i, 0)),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
      interpret=pltpu.InterpretParams() if interpret else False,
      name="gated_rmsnorm_fwd_pallas",
  )(o, g, scale[None, :])


def _gated_rmsnorm_bwd_local(
    o: jnp.ndarray,
    g: jnp.ndarray,
    scale: jnp.ndarray,
    dy: jnp.ndarray,
    *,
    eps: float,
    bn: int,
    interpret: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Local-shard fused gated RMSNorm backward: returns (do, dg, dscale)."""
  n, d = o.shape
  n_tiles = n // bn
  inv_d = 1.0 / float(d)
  mat = getattr(jax.typeof(dy), "manual_axis_type", None)

  def _bwd_kernel(o_ref, g_ref, s_ref, dy_ref, do_ref, dg_ref, ds_out_ref, ds_acc_ref):
    tid = pl.program_id(0)

    @pl.when(tid == 0)
    def _init():
      ds_acc_ref[...] = jnp.zeros((1, d), dtype=jnp.float32)

    o32 = o_ref[...].astype(jnp.float32)
    g32 = g_ref[...].astype(jnp.float32)
    dy32 = dy_ref[...].astype(jnp.float32)
    sv = s_ref[0, :]
    inv_rms = lax.rsqrt(jnp.sum(o32 * o32, axis=-1, keepdims=True) * inv_d + eps)
    o_norm = o32 * inv_rms
    sig = jax.nn.sigmoid(g32)
    dy_sig = dy32 * sig
    ds_acc_ref[0, :] = ds_acc_ref[0, :] + jnp.sum(dy_sig * o_norm, axis=0)
    dg_ref[...] = (dy_sig * o_norm * sv[None, :] * (1.0 - sig)).astype(dg_ref.dtype)
    u = dy_sig * sv[None, :]
    do_ref[...] = (inv_rms * (u - o_norm * (jnp.sum(u * o_norm, axis=-1, keepdims=True) * inv_d))).astype(do_ref.dtype)

    @pl.when(tid == n_tiles - 1)
    def _finish():
      ds_out_ref[...] = ds_acc_ref[...]

  do, dg, ds_2d = pl.pallas_call(
      _bwd_kernel,
      out_shape=(
          jax.ShapeDtypeStruct(o.shape, o.dtype, manual_axis_type=mat),
          jax.ShapeDtypeStruct(g.shape, g.dtype, manual_axis_type=mat),
          jax.ShapeDtypeStruct((1, d), jnp.float32, manual_axis_type=mat),
      ),
      grid=(n_tiles,),
      in_specs=[
          pl.BlockSpec((bn, d), lambda i: (i, 0)),
          pl.BlockSpec((bn, d), lambda i: (i, 0)),
          pl.BlockSpec((1, d), lambda i: (0, 0)),
          pl.BlockSpec((bn, d), lambda i: (i, 0)),
      ],
      out_specs=(
          pl.BlockSpec((bn, d), lambda i: (i, 0)),
          pl.BlockSpec((bn, d), lambda i: (i, 0)),
          pl.BlockSpec((1, d), lambda i: (0, 0)),
      ),
      scratch_shapes=[pltpu.VMEM((1, d), jnp.float32)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
      interpret=pltpu.InterpretParams() if interpret else False,
      name="gated_rmsnorm_bwd_pallas",
  )(o, g, scale[None, :], dy)
  return do, dg, ds_2d[0]


def maybe_gated_rmsnorm_pallas(
    o: jnp.ndarray,
    g: jnp.ndarray,
    scale: jnp.ndarray,
    *,
    epsilon: float = 1e-5,
    out_dtype: jnp.dtype = jnp.bfloat16,
    interpret: bool = False,
) -> Optional[jnp.ndarray]:
  """Runs fused Pallas TPU `(RMSNorm(o, scale) * sigmoid(g)).astype(out_dtype)` if supported."""
  if not _tpu_enabled("MAXTEXT_PALLAS_KDA_GATED_NORM", interpret):
    return None
  if o.shape != g.shape or o.ndim < 2 or scale.shape != (o.shape[-1],):
    return None
  d = o.shape[-1]
  if d % 128 != 0:
    return None
  if o.dtype not in (jnp.bfloat16, jnp.float32) or g.dtype != o.dtype or jnp.dtype(out_dtype) != jnp.dtype(o.dtype):
    return None

  o_sharding = getattr(jax.typeof(o), "sharding", None)
  g_sharding = getattr(jax.typeof(g), "sharding", None)
  mesh = None
  act_spec = None
  local_lead = o.shape[:-1]

  if isinstance(o_sharding, jax.sharding.NamedSharding) and o_sharding.mesh.size > 1:
    if jax.sharding.AxisType.Explicit not in o_sharding.mesh.axis_types:
      return None
    if not isinstance(g_sharding, jax.sharding.NamedSharding):
      return None
    o_parts = _pad_parts(o_sharding.spec, o.ndim)
    g_parts = _pad_parts(g_sharding.spec, g.ndim)
    if o_parts[-1] is not None or o_parts != g_parts:
      return None
    mesh = o_sharding.mesh
    act_spec = jax.sharding.PartitionSpec(*o_parts)
    local_lead = tuple(dim // _axis_size(mesh, ax) for dim, ax in zip(o.shape[:-1], o_parts[:-1]))

  n_local = math.prod(local_lead)
  bn = next((cand for cand in (1024, 512, 256, 128, 64, 32, 16, 8) if n_local % cand == 0), None)
  if bn is None:
    return None

  s_spec = jax.sharding.PartitionSpec(None)
  red_axes = () if act_spec is None else tuple(sorted(_spec_axes(act_spec)))
  red_set = frozenset(red_axes)
  use_unreduced = bool(mesh is not None and red_axes)
  if mesh is not None:
    cur_s_spec = jax.typeof(scale).sharding.spec
    if tuple(cur_s_spec.partitions) != (None,) or not cur_s_spec.reduced <= red_set:
      scale = jax.sharding.reshard(scale, s_spec)
      cur_s_spec = jax.typeof(scale).sharding.spec
    if use_unreduced:
      missing = tuple(a for a in red_axes if a not in cur_s_spec.reduced)
      s_in_spec = jax.sharding.PartitionSpec(None, reduced=red_set)
      ds_out_spec = jax.sharding.PartitionSpec(None, unreduced=red_set)
      if missing:
        ax_arg = missing if len(missing) > 1 else missing[0]
        scale = jax.shard_map(
            lambda sl: lax.pcast(sl, ax_arg, to="reduced"),
            mesh=mesh,
            in_specs=jax.sharding.PartitionSpec(None, reduced=cur_s_spec.reduced),
            out_specs=s_in_spec,
        )(scale)
    else:
      s_in_spec = s_spec
      ds_out_spec = s_spec
  else:
    s_in_spec = s_spec
    ds_out_spec = s_spec
  scale_f32 = scale.astype(jnp.float32)

  def _run_fwd(oa, ga, sa):
    def _local(ol, gl, sl):
      lead = ol.shape[:-1]
      n_loc = math.prod(lead)
      y = _gated_rmsnorm_fwd_local(
          ol.reshape(n_loc, d), gl.reshape(n_loc, d), sl, eps=epsilon, bn=bn, interpret=interpret
      )
      return y.reshape(*lead, d)

    if mesh is not None:
      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(act_spec, act_spec, s_in_spec),
          out_specs=act_spec,
          check_vma=use_unreduced,
      )(oa, ga, sa)
    return _local(oa, ga, sa)

  def _run_bwd(oa, ga, sa, dya):
    def _local(ol, gl, sl, dyl):
      lead = ol.shape[:-1]
      n_loc = math.prod(lead)
      do, dg, ds = _gated_rmsnorm_bwd_local(
          ol.reshape(n_loc, d),
          gl.reshape(n_loc, d),
          sl,
          dyl.reshape(n_loc, d),
          eps=epsilon,
          bn=bn,
          interpret=interpret,
      )
      if use_unreduced:
        ax_arg = red_axes if len(red_axes) > 1 else red_axes[0]
        ds = lax.pcast(ds, ax_arg, to="unreduced")
      elif red_axes:
        ds = jax.lax.psum(ds, red_axes)
      return do.reshape(*lead, d), dg.reshape(*lead, d), ds

    if mesh is not None:
      return jax.shard_map(
          _local,
          mesh=mesh,
          in_specs=(act_spec, act_spec, s_in_spec, act_spec),
          out_specs=(act_spec, act_spec, ds_out_spec),
          check_vma=use_unreduced,
      )(oa, ga, sa, dya)
    return _local(oa, ga, sa, dya)

  @jax.custom_vjp
  def _op(oa, ga, sa):
    return _run_fwd(oa, ga, sa)

  def _op_fwd(oa, ga, sa):
    return _run_fwd(oa, ga, sa), (oa, ga, sa)

  def _op_bwd(res, dy):
    oa, ga, sa = res
    return _run_bwd(oa, ga, sa, dy)

  _op.defvjp(_op_fwd, _op_bwd)
  return _op(o, g, scale_f32)
