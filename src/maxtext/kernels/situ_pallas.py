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

"""Fused Pallas TPU kernel for weighted SiTU GLU activation in Kimi-K3 MoE.

Fuses `situ_and_mul(gate, up) * w_rows[:, None]` forward and backward into a single
HBM pass per direction, avoiding intermediate HBM materialization and fusing the
`d_w_rows = sum(dy * act, axis=-1)` reduction with `d_gate` and `d_up`.
"""

import os
from typing import Optional

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


def _tpu_enabled(interpret: bool) -> bool:
  if interpret:
    return True
  if os.environ.get("MAXTEXT_PALLAS_SITU", "1") == "0":
    return False
  try:
    return pltpu.is_tpu_device()
  except ValueError:
    return False


def _situ_weighted_fwd_local(
    gate: jnp.ndarray,
    up: jnp.ndarray,
    w_rows: jnp.ndarray,
    *,
    gate_beta: float,
    linear_beta: float,
    br: int,
    bf: int,
    interpret: bool,
) -> jnp.ndarray:
  """Local-shard fused `(situ_and_mul(gate, up) * w_rows[:, None]).astype(gate.dtype)`."""
  r, f = gate.shape
  mat = getattr(jax.typeof(gate), "manual_axis_type", None)
  inv_gb = 1.0 / gate_beta
  inv_lb = 1.0 / linear_beta
  n_reps = bf // 128
  w_2d = jnp.broadcast_to(w_rows.astype(jnp.float32)[:, None], (r, 128))

  def _fwd_kernel(g_ref, u_ref, w_ref, out_ref):
    g32 = g_ref[...].astype(jnp.float32)
    u32 = u_ref[...].astype(jnp.float32)
    w_lane = w_ref[...]
    w32 = w_lane if n_reps == 1 else jnp.concatenate([w_lane] * n_reps, axis=1)
    tg = jnp.tanh(g32 * inv_gb)
    sg = jax.nn.sigmoid(g32)
    tu = jnp.tanh(u32 * inv_lb)
    act = (gate_beta * tg * sg) * (linear_beta * tu)
    out_ref[...] = (act * w32).astype(out_ref.dtype)

  return pl.pallas_call(
      _fwd_kernel,
      out_shape=jax.ShapeDtypeStruct(gate.shape, gate.dtype, manual_axis_type=mat),
      grid=(r // br, f // bf),
      in_specs=[
          pl.BlockSpec((br, bf), lambda i, j: (i, j)),
          pl.BlockSpec((br, bf), lambda i, j: (i, j)),
          pl.BlockSpec((br, 128), lambda i, j: (i, 0)),
      ],
      out_specs=pl.BlockSpec((br, bf), lambda i, j: (i, j)),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
      interpret=pltpu.InterpretParams() if interpret else False,
      name="situ_weighted_fwd_pallas",
  )(gate, up, w_2d)


def _situ_weighted_bwd_local(
    gate: jnp.ndarray,
    up: jnp.ndarray,
    w_rows: jnp.ndarray,
    dy: jnp.ndarray,
    *,
    gate_beta: float,
    linear_beta: float,
    br: int,
    bf: int,
    interpret: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Local-shard fused backward returning `(d_gate, d_up, d_w_rows)` in one HBM pass."""
  r, f = gate.shape
  mat = getattr(jax.typeof(gate), "manual_axis_type", None)
  inv_gb = 1.0 / gate_beta
  inv_lb = 1.0 / linear_beta
  n_f = f // bf
  n_reps = bf // 128
  w_2d = jnp.broadcast_to(w_rows.astype(jnp.float32)[:, None], (r, 128))

  def _bwd_kernel(g_ref, u_ref, w_ref, dy_ref, dg_ref, du_ref, dw_ref, dw_acc_ref):
    j = pl.program_id(1)

    @pl.when(j == 0)
    def _zero():
      dw_acc_ref[...] = jnp.zeros((br, 128), jnp.float32)

    g32 = g_ref[...].astype(jnp.float32)
    u32 = u_ref[...].astype(jnp.float32)
    w_lane = w_ref[...]
    w32 = w_lane if n_reps == 1 else jnp.concatenate([w_lane] * n_reps, axis=1)
    dy32 = dy_ref[...].astype(jnp.float32)

    tg = jnp.tanh(g32 * inv_gb)
    sg = jax.nn.sigmoid(g32)
    tu = jnp.tanh(u32 * inv_lb)
    a = gate_beta * tg * sg
    b = linear_beta * tu
    act = a * b

    dw_partial = jnp.sum(dy32 * act, axis=-1, keepdims=True)  # [br, 1]
    dw_acc_ref[...] = dw_acc_ref[...] + jnp.broadcast_to(dw_partial, (br, 128))

    d_act = dy32 * w32
    da_dg = sg * ((1.0 - tg * tg) + gate_beta * tg * (1.0 - sg))
    db_du = 1.0 - tu * tu
    dg_ref[...] = (d_act * b * da_dg).astype(dg_ref.dtype)
    du_ref[...] = (d_act * a * db_du).astype(du_ref.dtype)

    @pl.when(j == n_f - 1)
    def _store():
      dw_ref[...] = dw_acc_ref[...]

  dg, du, dw_2d = pl.pallas_call(
      _bwd_kernel,
      out_shape=(
          jax.ShapeDtypeStruct(gate.shape, gate.dtype, manual_axis_type=mat),
          jax.ShapeDtypeStruct(up.shape, up.dtype, manual_axis_type=mat),
          jax.ShapeDtypeStruct((r, 128), jnp.float32, manual_axis_type=mat),
      ),
      grid=(r // br, n_f),
      in_specs=[
          pl.BlockSpec((br, bf), lambda i, j: (i, j)),
          pl.BlockSpec((br, bf), lambda i, j: (i, j)),
          pl.BlockSpec((br, 128), lambda i, j: (i, 0)),
          pl.BlockSpec((br, bf), lambda i, j: (i, j)),
      ],
      out_specs=(
          pl.BlockSpec((br, bf), lambda i, j: (i, j)),
          pl.BlockSpec((br, bf), lambda i, j: (i, j)),
          pl.BlockSpec((br, 128), lambda i, j: (i, 0)),
      ),
      scratch_shapes=[pltpu.VMEM((br, 128), jnp.float32)],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
      interpret=pltpu.InterpretParams() if interpret else False,
      name="situ_weighted_bwd_pallas",
  )(gate, up, w_2d, dy)
  return dg, du, dw_2d[:, 0].astype(w_rows.dtype)


def maybe_situ_weighted_pallas(
    gate: jnp.ndarray,
    up: jnp.ndarray,
    w_rows: jnp.ndarray,
    *,
    gate_beta: float = 4.0,
    linear_beta: float = 25.0,
    out_dtype: Optional[jnp.dtype] = None,
    interpret: bool = False,
) -> Optional[jnp.ndarray]:
  """Runs fused Pallas TPU `situ_and_mul(gate, up) * w_rows[:, None]` inside MoE shard_map."""
  if not _tpu_enabled(interpret):
    return None
  if gate.ndim != 2 or up.shape != gate.shape or w_rows.shape != (gate.shape[0],):
    return None
  if gate.dtype not in (jnp.bfloat16, jnp.float32) or up.dtype != gate.dtype:
    return None
  if out_dtype is not None and jnp.dtype(out_dtype) != jnp.dtype(gate.dtype):
    return None
  r, f = gate.shape
  bf = next((cand for cand in (1024, 512, 256, 128) if f % cand == 0), None)
  br = next((cand for cand in (256, 128, 64, 32, 16, 8) if r % cand == 0), None)
  if bf is None or br is None:
    return None

  @jax.custom_vjp
  def _op(g_arr, u_arr, w_arr):
    return _situ_weighted_fwd_local(
        g_arr, u_arr, w_arr, gate_beta=gate_beta, linear_beta=linear_beta, br=br, bf=bf, interpret=interpret
    )

  def _op_fwd(g_arr, u_arr, w_arr):
    y = _situ_weighted_fwd_local(
        g_arr, u_arr, w_arr, gate_beta=gate_beta, linear_beta=linear_beta, br=br, bf=bf, interpret=interpret
    )
    return y, (g_arr, u_arr, w_arr)

  def _op_bwd(res, dy):
    g_arr, u_arr, w_arr = res
    return _situ_weighted_bwd_local(
        g_arr, u_arr, w_arr, dy, gate_beta=gate_beta, linear_beta=linear_beta, br=br, bf=bf, interpret=interpret
    )

  _op.defvjp(_op_fwd, _op_bwd)
  return _op(gate, up, w_rows)
