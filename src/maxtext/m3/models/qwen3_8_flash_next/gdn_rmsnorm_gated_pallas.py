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

"""Pallas/Mosaic TPU7x kernel for GDN Gated RMSNorm (`Qwen3_8RMSNormGated`).

For Qwen3.8-Flash-Next GDN (`Hv=48, D=128`), `D=128` matches the native TPU
128-lane VPU vector width exactly. Tiling `[tile_n, D]` (`tile_n=2048`, `512 KB`
per bf16 buffer -> `~5 MiB` VMEM double-buffered) gives:
  1. Single-pass forward: loads `x` and `gate` once, writes `out` once, zero
     FP32 HBM intermediates.
  2. Single-pass backward: recomputes `rstd` in 3 VPU ops from VMEM-resident `x`
     (saving `rstd` HBM write+read), writes `dx` and `dgate` once, and accumulates
     `dscale` in VMEM across the token grid (zero `[B, S, Hv, D]` reduction spill).
"""

import functools
import math
from typing import Any

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

LANES = 128
SUBLANES = 8
_F32 = jnp.float32


def _resolve_interpret(interpret: bool | None) -> bool:
  if interpret is not None:
    return bool(interpret)
  from maxtext.m3.core import kernels as m3_kernels  # pylint: disable=g-import-not-at-top

  mesh = jax.sharding.get_abstract_mesh()
  return not m3_kernels.is_tpu_mesh(mesh) if not mesh.empty else jax.default_backend() != "tpu"


def _pick_tile_n(n_rows: int, d: int, interpret: bool) -> int:
  """Picks a sublane-aligned tile height `tile_n` dividing `n_rows` (up to 2048)."""
  max_tile = 256 if interpret else (2048 if d <= 256 else 1024)
  cand = min(max_tile, n_rows)
  # Prefer largest power-of-2 * 8 divisor <= max_tile.
  t = SUBLANES
  best = 0
  while t <= cand:
    if n_rows % t == 0:
      best = t
    t *= 2
  if best > 0:
    return best
  # Fall back to any multiple of 8 dividing n_rows.
  for step in range(cand - (cand % SUBLANES), 0, -SUBLANES):
    if n_rows % step == 0:
      return step
  return SUBLANES


def _fwd_kernel(x_ref, g_ref, scale_ref, out_ref, *, eps: float, activation: str, orig_dtype: Any):
  """Forward Pallas kernel computing gated RMSNorm and saving compact rstd."""
  x_f32 = x_ref[...].astype(_F32)
  rstd = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
  x_norm = (x_f32 * rstd).astype(orig_dtype)
  hidden = scale_ref[...].astype(_F32) * x_norm.astype(_F32)
  g_f32 = g_ref[...].astype(_F32)
  if activation == "sigmoid":
    gate_act = jax.nn.sigmoid(g_f32)
  else:
    gate_act = g_f32 * jax.nn.sigmoid(g_f32)
  out_ref[...] = (hidden * gate_act).astype(orig_dtype)


def _bwd_kernel(
    x_ref,
    g_ref,
    dout_ref,
    scale_ref,
    dx_ref,
    dg_ref,
    dscale_ref,
    *,
    eps: float,
    activation: str,
    orig_dtype: Any,
    gate_dtype: Any,
    n_valid_rows: int,
    tile_n: int,
):
  """Backward Pallas kernel computing dx, dgate, and tile-accumulated dscale."""
  tile_idx = pl.program_id(0)

  @pl.when(tile_idx == 0)
  def _init_dscale():
    dscale_ref[...] = jnp.zeros_like(dscale_ref)

  x_f32 = x_ref[...].astype(_F32)
  dout_f32 = dout_ref[...].astype(_F32)
  scale_f32 = scale_ref[...].astype(_F32)
  g_f32 = g_ref[...].astype(_F32)

  rstd = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
  xh = x_f32 * rstd
  x_norm_cast = xh.astype(orig_dtype).astype(_F32)

  sg = jax.nn.sigmoid(g_f32)
  if activation == "sigmoid":
    gate_act = sg
    dgate_act = sg * (1.0 - sg)
  else:
    gate_act = g_f32 * sg
    dgate_act = sg * (1.0 + g_f32 * (1.0 - sg))

  d_hidden = dout_f32 * gate_act
  dg_ref[...] = (dout_f32 * scale_f32 * x_norm_cast * dgate_act).astype(gate_dtype)

  dxh = (d_hidden * scale_f32).astype(orig_dtype).astype(_F32)
  dx = (rstd * (dxh - xh * jnp.mean(dxh * xh, axis=-1, keepdims=True))).astype(orig_dtype)
  dx_ref[...] = dx

  contrib = d_hidden * x_norm_cast
  if n_valid_rows > 0:
    row_idx = tile_idx * tile_n + jax.lax.broadcasted_iota(jnp.int32, x_f32.shape, 0)
    contrib = jnp.where(row_idx < n_valid_rows, contrib, 0.0)
  dscale_ref[...] = dscale_ref[...] + jnp.sum(contrib, axis=0, keepdims=True)


def _run_fwd_local(x_2d: jax.Array, g_2d: jax.Array, scale_1d: jax.Array, eps: float, activation: str, interp: bool):
  """Launches the local forward Pallas kernel on 2D (N, D) flattened inputs."""
  n_orig, d = x_2d.shape
  tile_n = _pick_tile_n(n_orig, d, interp)
  pad_n = (tile_n - n_orig % tile_n) % tile_n
  if pad_n:
    x_in = jnp.pad(x_2d, ((0, pad_n), (0, 0)))
    g_in = jnp.pad(g_2d, ((0, pad_n), (0, 0)))
  else:
    x_in, g_in = x_2d, g_2d
  n_pad = x_in.shape[0]
  n_tiles = n_pad // tile_n
  scale_2d = scale_1d.reshape(1, d)
  scale_spec = (
      pl.BlockSpec((1, d), lambda i: (0, 0))
      if interp
      else pl.BlockSpec((1, d), lambda i: (0, 0), pipeline_mode=pl.Buffered(1))
  )
  out_pad = pl.pallas_call(
      functools.partial(_fwd_kernel, eps=eps, activation=activation, orig_dtype=x_2d.dtype),
      grid=(n_tiles,),
      in_specs=[
          pl.BlockSpec((tile_n, d), lambda i: (i, 0)),
          pl.BlockSpec((tile_n, d), lambda i: (i, 0)),
          scale_spec,
      ],
      out_specs=pl.BlockSpec((tile_n, d), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((n_pad, d), x_2d.dtype),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
      interpret=interp,
      name="gdn_rmsnorm_gated_fwd",
  )(x_in, g_in, scale_2d)
  return out_pad[:n_orig] if pad_n else out_pad


def _run_bwd_local(
    x_2d: jax.Array,
    g_2d: jax.Array,
    dout_2d: jax.Array,
    scale_1d: jax.Array,
    eps: float,
    activation: str,
    interp: bool,
):
  """Launches the local backward Pallas kernel on 2D (N, D) flattened inputs."""
  n_orig, d = x_2d.shape
  tile_n = _pick_tile_n(n_orig, d, interp)
  pad_n = (tile_n - n_orig % tile_n) % tile_n
  if pad_n:
    x_in = jnp.pad(x_2d, ((0, pad_n), (0, 0)))
    g_in = jnp.pad(g_2d, ((0, pad_n), (0, 0)))
    dout_in = jnp.pad(dout_2d, ((0, pad_n), (0, 0)))
  else:
    x_in, g_in, dout_in = x_2d, g_2d, dout_2d
  n_pad = x_in.shape[0]
  n_tiles = n_pad // tile_n
  scale_2d = scale_1d.reshape(1, d)
  scale_spec = (
      pl.BlockSpec((1, d), lambda i: (0, 0))
      if interp
      else pl.BlockSpec((1, d), lambda i: (0, 0), pipeline_mode=pl.Buffered(1))
  )
  dx_pad, dg_pad, dscale_2d = pl.pallas_call(
      functools.partial(
          _bwd_kernel,
          eps=eps,
          activation=activation,
          orig_dtype=x_2d.dtype,
          gate_dtype=g_2d.dtype,
          n_valid_rows=n_orig if pad_n else 0,
          tile_n=tile_n,
      ),
      grid=(n_tiles,),
      in_specs=[
          pl.BlockSpec((tile_n, d), lambda i: (i, 0)),
          pl.BlockSpec((tile_n, d), lambda i: (i, 0)),
          pl.BlockSpec((tile_n, d), lambda i: (i, 0)),
          scale_spec,
      ],
      out_specs=[
          pl.BlockSpec((tile_n, d), lambda i: (i, 0)),
          pl.BlockSpec((tile_n, d), lambda i: (i, 0)),
          scale_spec,
      ],
      out_shape=[
          jax.ShapeDtypeStruct((n_pad, d), x_2d.dtype),
          jax.ShapeDtypeStruct((n_pad, d), g_2d.dtype),
          jax.ShapeDtypeStruct((1, d), _F32),
      ],
      # Sequential dscale accumulation across the grid uses "arbitrary" semantics
      # (runs on a single TensorCore on megacore chips).
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=32 * 1024 * 1024),
      interpret=interp,
      name="gdn_rmsnorm_gated_bwd",
  )(x_in, g_in, dout_in, scale_2d)
  if pad_n:
    dx_pad = dx_pad[:n_orig]
    dg_pad = dg_pad[:n_orig]
  return dx_pad, dg_pad, dscale_2d.reshape(d).astype(scale_1d.dtype)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _rmsnorm_gated_pallas_core(
    x_2d: jax.Array,
    g_2d: jax.Array,
    scale_1d: jax.Array,
    eps: float,
    activation: str,
    interp: bool,
) -> jax.Array:
  """Custom-VJP wrapper for unsharded Pallas gated RMSNorm."""
  return _run_fwd_local(x_2d, g_2d, scale_1d, eps, activation, interp)


def _rmsnorm_gated_pallas_fwd(x_2d, g_2d, scale_1d, eps, activation, interp):
  out = _run_fwd_local(x_2d, g_2d, scale_1d, eps, activation, interp)
  return out, (x_2d, g_2d, scale_1d)


def _rmsnorm_gated_pallas_bwd(eps, activation, interp, res, dout_2d):
  x_2d, g_2d, scale_1d = res
  return _run_bwd_local(x_2d, g_2d, dout_2d, scale_1d, eps, activation, interp)


_rmsnorm_gated_pallas_core.defvjp(_rmsnorm_gated_pallas_fwd, _rmsnorm_gated_pallas_bwd)


def rms_norm_gated_pallas(
    x: jax.Array,
    gate: jax.Array,
    scale: jax.Array,
    *,
    eps: float = 1e-6,
    activation: str = "silu",
    sharding: Any = None,
    interpret: bool | None = None,
) -> jax.Array:
  """Fused Pallas TPU7x Gated RMSNorm with automatic multi-device `shard_map` support."""
  interp = _resolve_interpret(interpret)
  d = x.shape[-1]
  if not interp and d % LANES != 0:
    raise ValueError(f"rms_norm_gated_pallas requires head_dim % {LANES} == 0 on TPU, got {d}.")

  from maxtext.m3.models.qwen3_8_flash_next import block_sparse_attention as bsa  # pylint: disable=g-import-not-at-top

  ctx = bsa.resolve_auto_mesh_context(sharding, probe=x)
  orig_shape = x.shape
  if not ctx.active or x.ndim < 3:
    out_2d = _rmsnorm_gated_pallas_core(x.reshape(-1, d), gate.reshape(-1, d), scale, float(eps), activation, interp)
    return out_2d.reshape(orig_shape)

  b = x.shape[0]
  b_spec = ctx.batch_spec(b)
  len_axes = bsa.get_length_mesh_axes(ctx.sharding) if x.ndim >= 3 else ()
  n_len_shards = math.prod(ctx.mesh.shape[ax] for ax in len_axes) if len_axes else 1
  s_spec = len_axes if (len_axes and x.shape[1] % n_len_shards == 0) else None
  head_axes = bsa.get_heads_mesh_axes(ctx.sharding) if x.ndim == 4 else ()
  n_head_shards = math.prod(ctx.mesh.shape[ax] for ax in head_axes) if head_axes else 1
  h_spec = head_axes if (x.ndim == 4 and head_axes and x.shape[2] % n_head_shards == 0) else None
  if b_spec is None and s_spec is None and h_spec is None:
    out_2d = _rmsnorm_gated_pallas_core(x.reshape(-1, d), gate.reshape(-1, d), scale, float(eps), activation, interp)
    return out_2d.reshape(orig_shape)

  P = jax.sharding.PartitionSpec
  if x.ndim == 4:
    x_spec = P(b_spec, s_spec, h_spec, None)
  else:
    x_spec = P(b_spec, s_spec, *([None] * (x.ndim - 2)))
  sum_axes = tuple(ax for ax in ((b_spec or ()) + (s_spec or ()) + (h_spec or ())) if ax is not None)

  @jax.custom_vjp
  def _sharded_op(x_in, g_in, sc_in):
    return jax.shard_map(
        lambda xl, gl, scl: _run_fwd_local(
            xl.reshape(-1, d), gl.reshape(-1, d), scl, float(eps), activation, interp
        ).reshape(xl.shape),
        mesh=ctx.shmap_mesh,
        in_specs=(x_spec, x_spec, P(None)),
        out_specs=x_spec,
        check_vma=False,
    )(x_in, g_in, sc_in)

  def _sharded_fwd(x_in, g_in, sc_in):
    return _sharded_op(x_in, g_in, sc_in), (x_in, g_in, sc_in)

  def _sharded_bwd(res, dout_in):
    x_in, g_in, sc_in = res

    def _bwd_local_sh(xl, gl, dol, scl):
      dxl, dgl, dscl = _run_bwd_local(
          xl.reshape(-1, d), gl.reshape(-1, d), dol.reshape(-1, d), scl, float(eps), activation, interp
      )
      if sum_axes:
        dscl = jax.lax.psum(dscl.astype(_F32), axis_name=sum_axes).astype(scl.dtype)
      return dxl.reshape(xl.shape), dgl.reshape(gl.shape), dscl

    return jax.shard_map(
        _bwd_local_sh,
        mesh=ctx.shmap_mesh,
        in_specs=(x_spec, x_spec, x_spec, P(None)),
        out_specs=(x_spec, x_spec, P(None)),
        check_vma=False,
    )(x_in, g_in, dout_in, sc_in)

  _sharded_op.defvjp(_sharded_fwd, _sharded_bwd)
  return _sharded_op(x, gate, scale)
