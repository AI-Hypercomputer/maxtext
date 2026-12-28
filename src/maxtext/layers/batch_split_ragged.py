# Copyright 2023-2026 Google LLC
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

"""Ragged all-to-all dispatch and combine primitives for generalized batch-split.

Wire layout by target platform:
  - TPU meshes (`_use_tpu_wire`): Token payloads keep width `D` without co-packed weights on
    dispatch/combine forward, `combine_bwd`, and plain/`fixed` `dispatch_bwd` so
    `moe._quantized_ragged_all_to_all` / `moe._ra2a_maybe_quantized` can tile `[rows, D]` as
    `[rows, D // 128, 128]` when `D % 1024 == 0`, while row-wise FP8 `dispatch_bwd` keeps the
    co-packed weight wire and separate-weight legs use a 1D `float32` `ragged_all_to_all`.
    Receive buffers use three strategies by leg:
      (1) uninitialized (`_empty_like`), no mask: unquantized `dispatch` when tail rows need not be
      zero, plus deferred-dequant `dispatch` and `combine_bwd`;
      (2) uninitialized + post-collective `"prefix"` or `"segments"` zero mask: eager-quantized
      `dispatch`, `fixed` `dispatch_bwd`, row-wise `combine` forward, eager-quantized `combine_bwd`,
      1D weight collectives, and rank-3 unquantized `dispatch_bwd` and `combine` forward;
      (3) zero-initialized (`"caller"` mode, avoiding unfused post-collective `select` masks):
      unquantized `dispatch` that must return zero tail rows, `fixed`-scale `combine` forward
      (eager and pre-quantized), unquantized `combine_bwd` and `combine` VJP backward, row-wise FP8
      `dispatch_bwd`, and untiled (`D % 1024 != 0`) unquantized token legs.
    Precomputed reverse routing avoids extra offset `all_to_all` collectives in custom-VJP
    backward passes.
  - Non-TPU meshes (GPU): Co-packs per-row `float32` routing weights into the token row when
    unquantized or eagerly quantized and keeps existing receive-buffer initialization unchanged.

Known performance and scheduling gaps (deferred to follow-up PRs):
  - Backward dispatch_remat -> combine_bwd serialization: In ragged mode, `combine_bwd`
    currently consumes `route_ag` recomputed by `dispatch_remat` (including the full token
    `ragged_all_to_all`), serializing those two collectives in B4, B1, and the backward
    prologue. Carrying the small routing metadata (`sort_indices`,
    `all_shards_group_sizes`, `global_group_sizes`, `w_recv`) as a residual will remove
    that dependency.
  - TPU scheduling: Ragged A2A collectives and the per-dispatch `group_sizes` all-gather are
    intentionally left unpinned (`batch_split_ep_sparse_core_id` is ignored in ragged mode)
    and are not yet ordered by `fsdp_prefetch_overlap_transform`; dual-SparseCore sort/unsort
    kernels can also serialize behind concurrent collectives. On TPU 3D torus meshes,
    `use_ring_of_experts=True` remains the faster path and TPU ragged A2A scheduling is not
    targeted by default in the next GPU-focused phase.
  - Wide-EP GPU optimizations (Phase 2): This foundational implementation prioritizes
    correctness and parity on existing `ragged_dot`/qwix paths. Follow-up work targets:
    (1) sync-free device-side `use_te_grouped_gemm`,
    (2) Transformer Engine FP8/MXFP8 grouped-GEMM parity (`quantizer_set`, 1x quantized FSDP
    weight gather, cuDNN fused GroupedGLU, and MXFP8 (data, e8m0 scale) wire format via the
    unused `x_scale` slot), and (3) truly dropless multi-round capacity
    (`moe_dropless_fallback`).
"""

import dataclasses
import functools
import math

from flax import struct
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from maxtext.kernels import sort_activations
import qwix.pallas as qpl


@struct.dataclass
class RaggedA2AMeta:
  """Per-device ragged all-to-all routing metadata carried from dispatch to experts/combine."""

  sort_indices: jax.Array  # [T, N*K] int32 stable argsort of flat (token, k) expert ids; invalid -> id E
  all_shards_group_sizes: jax.Array  # [T, EP, EP] int32 [i, j] = valid slots EP shard i sends to EP shard j
  global_group_sizes: jax.Array  # [T, EP, E] int32 per-source-shard per-expert valid slot counts


@dataclasses.dataclass(frozen=True)
class RaggedSpecs:
  """Sharding specs and static buffer geometry for ragged batch-split primitives."""

  input_pspec: P
  gate_pspec: P
  dens_pspec: P | None
  mask_pspec: P | None
  output_pspec: P
  tok_axes: tuple[str, ...]
  x_recv_pspec: P
  w_recv_pspec: P
  y_recv_pspec: P
  meta_pspecs: RaggedA2AMeta
  buffer_size: int
  num_ep: int
  ep_axis: str | tuple[str, ...]


def _dim_axes(entry) -> tuple[str, ...]:
  """Extracts physical mesh axis names from one PartitionSpec dimension entry."""
  if entry is None or entry == P.UNCONSTRAINED:
    return ()
  if isinstance(entry, str):
    return (entry,)
  return tuple(ax for ax in entry if ax is not None and ax != P.UNCONSTRAINED)


def _lead_pspec(tok_axes: tuple[str, ...]) -> str | tuple[str, ...] | None:
  """Formats `tok_axes` as a single PartitionSpec axis entry for the leading [T] dim."""
  if not tok_axes:
    return None
  return tok_axes[0] if len(tok_axes) == 1 else tok_axes


def _ragged_layout_and_specs(
    m,
    moe_inputs: jax.Array,
    *,
    has_dens: bool,
    has_mask: bool,
) -> tuple[RaggedSpecs, int, int, float]:
  """Computes `RaggedSpecs` along with per-device `(b_local, s_local, ragged_buffer_factor)`."""
  ps = m._batch_split_pspecs(moe_inputs, has_pre_bias=False)  # pylint: disable=protected-access
  input_pspec = ps["input_partition_pspec"]
  gate_pspec = ps["gate_logits_pspec"]
  output_pspec = ps["output_pspec"]
  dens_pspec = P(gate_pspec[0], None) if has_dens else None
  mask_pspec = P(gate_pspec[0], gate_pspec[1]) if has_mask else None

  mesh = m.mesh
  tok_axes = tuple(dict.fromkeys(ax for dim in input_pspec[:2] for ax in _dim_axes(dim) if mesh.shape.get(ax, 1) > 1))
  num_ep = m.get_expert_parallelism_size()
  raw_ep_axis = m._expert_parallelism_name  # pylint: disable=protected-access
  active_ep_axes = tuple(ax for ax in _dim_axes(raw_ep_axis) if mesh.shape.get(ax, 1) > 1)
  if not all(ax in tok_axes for ax in active_ep_axes):
    raise NotImplementedError(f"Ragged batch-split requires EP axes {active_ep_axes} in token-shard axes {tok_axes}.")
  if num_ep > 1 and m.num_experts % num_ep != 0:
    raise ValueError(f"num_experts ({m.num_experts}) must be divisible by num_ep ({num_ep}).")

  if len(active_ep_axes) == 1:
    ep_axis: str | tuple[str, ...] = active_ep_axes[0]
  elif active_ep_axes:
    ep_axis = active_ep_axes
  else:
    ep_axis = raw_ep_axis

  batch_axes = _dim_axes(input_pspec[0])
  seq_axes = _dim_axes(input_pspec[1]) if len(input_pspec) > 1 else ()
  batch_shards = math.prod(mesh.shape.get(ax, 1) for ax in batch_axes)
  seq_shards = math.prod(mesh.shape.get(ax, 1) for ax in seq_axes)
  if moe_inputs.shape[0] % batch_shards != 0:
    raise ValueError(f"moe_inputs batch dim {moe_inputs.shape[0]} is not divisible by {batch_shards} ({input_pspec[0]}).")
  if moe_inputs.shape[1] % seq_shards != 0:
    raise ValueError(
        f"moe_inputs sequence dim {moe_inputs.shape[1]} is not divisible by {seq_shards} ({input_pspec[1]})."
    )
  b_local = moe_inputs.shape[0] // batch_shards
  s_local = moe_inputs.shape[1] // seq_shards
  local_tokens = b_local * s_local

  k = m.num_experts_per_tok
  rbf = -1.0 if getattr(m, "force_dropless", False) else m.get_ragged_buffer_factor()
  buffer_size = (
      m.get_ragged_buffer_size(local_tokens * k, num_ep, m.num_experts, k, rbf) if num_ep > 1 else local_tokens * k
  )
  if buffer_size <= 0:
    raise ValueError(f"Ragged buffer_size must be positive, got {buffer_size}.")

  lead = _lead_pspec(tok_axes)
  emb_out_spec = output_pspec[2] if len(output_pspec) > 2 else None
  specs = RaggedSpecs(
      input_pspec=input_pspec,
      gate_pspec=gate_pspec,
      dens_pspec=dens_pspec,
      mask_pspec=mask_pspec,
      output_pspec=output_pspec,
      tok_axes=tok_axes,
      x_recv_pspec=P(lead, None, None),
      w_recv_pspec=P(lead, None),
      y_recv_pspec=P(lead, None, emb_out_spec),
      meta_pspecs=RaggedA2AMeta(
          sort_indices=P(lead, None),
          all_shards_group_sizes=P(lead, None, None),
          global_group_sizes=P(lead, None, None),
      ),
      buffer_size=buffer_size,
      num_ep=num_ep,
      ep_axis=ep_axis,
  )
  return specs, b_local, s_local, rbf


def ragged_specs(m, moe_inputs: jax.Array, *, has_dens: bool, has_mask: bool) -> RaggedSpecs:
  """Returns PartitionSpecs and static buffer sizing for ragged batch-split primitives."""
  specs, _, _, _ = _ragged_layout_and_specs(m, moe_inputs, has_dens=has_dens, has_mask=has_mask)
  return specs


def extract_route_residual(route_ag: tuple) -> tuple[jax.Array, RaggedA2AMeta]:
  """Extracts the compact `(w_recv, meta)` residual from a `dispatch` `route_ag` 5-tuple."""
  w_recv, _, _, _, meta = route_ag
  return w_recv, meta


def rebuild_route_ag(route_in: tuple, route_res: tuple[jax.Array, RaggedA2AMeta]) -> tuple:
  """Reconstructs `route_ag` as `(w_recv, dens_in, sel_in, mask_in, meta)` from `route_in` and `route_res`."""
  _, sel_in, dens_in, mask_in = route_in
  w_recv, meta = route_res
  return (w_recv, dens_in, sel_in, mask_in, meta)


def _has_expert_quantization(m) -> bool:
  """Matches `RoutedMoE.sparse_matmul` quantization detection for dispatch buffer zero-init."""
  if bool(getattr(m.config, "quantization", "")):
    return True
  quant = getattr(m, "quant", None)
  if quant is not None:
    from maxtext.layers import quantizations  # pylint: disable=import-outside-toplevel

    if not isinstance(quant, quantizations.ServeFp8WeightQuantization):
      quant_dg = getattr(quant, "quant_dg", None)
      if quant_dg is not None:
        if quant_dg.fwd.dg_quantizer.lhs.numerics.get_dtype() is not None:
          return True
      elif getattr(quant, "quantize_dtype", None) is not None:
        return True
  return qpl.get_current_rule("gmm") is not None or qpl.get_current_rule("ragged_dot") is not None


def _use_tpu_wire(m) -> bool:
  """Whether ragged all-to-all legs use the TPU wire (separate weights collective, uninitialized receive buffers)."""
  from maxtext.layers import fsdp_prefetch_common  # pylint: disable=import-outside-toplevel

  return fsdp_prefetch_common.is_tpu_mesh(m.mesh)


def _tpu_combine_unwritten(
    m,
    ash: jax.Array,
    shard_id: jax.Array,
    num_ep: int,
    *,
    rbf: float,
    buffer_size: int,
    dispatch_offsets: jax.Array | None = None,
) -> tuple[str, jax.Array | None]:
  """Returns `(unwritten_mode, local_out_offsets)` for a combine-direction receive buffer on the TPU wire."""
  if rbf <= 0.0:
    return "prefix", None
  if dispatch_offsets is None:
    dispatch_offsets = m.get_all_to_all_params(
        ash,
        shard_id,
        num_ep,
        ragged_buffer_factor=rbf,
        buffer_size=buffer_size,
        is_dispatch=True,
    )[0]
  return "segments", dispatch_offsets


def _tpu_token_unwritten(
    x: jax.Array,
    *,
    quantized: bool,
    mode: str,
    offsets: jax.Array | None = None,
) -> tuple[str, jax.Array | None]:
  """Returns `('caller', None)` on untiled unquantized token legs that would otherwise mask."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  if not quantized and mode in ("prefix", "segments") and not moe._can_tile_ra2a_3d(x, quantized=False):  # pylint: disable=protected-access
    return "caller", None
  return mode, offsets


def _tpu_ra2a(  # pylint: disable=too-many-positional-arguments
    x: jax.Array,
    out_rows: int,
    params: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    rev_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    axis_name: str | tuple[str, ...],
    *,
    fwd_method: str = "",
    bwd_method: str = "",
    fwd_unwritten: str,
    bwd_unwritten: str,
    fwd_offsets: jax.Array | None = None,
    bwd_offsets: jax.Array | None = None,
) -> jax.Array:
  """Differentiable ragged all-to-all leg for differentiable dispatch and combine paths on the TPU wire."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  out = (
      jnp.zeros_like(x, shape=(out_rows, *x.shape[1:]))
      if fwd_unwritten == "caller"
      else moe._empty_like(x, shape=(out_rows, *x.shape[1:]))  # pylint: disable=protected-access
  )
  # Keep batch_split_ragged on pure-JAX for consistent TPU vs CPU-AOT behavior until Pallas unification is benchmarked.
  return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
      x,
      out,
      *params,
      axis_name=axis_name,
      fwd_method=fwd_method,
      bwd_method=bwd_method,
      rev_routing=rev_params,
      fwd_unwritten=fwd_unwritten,
      bwd_unwritten=bwd_unwritten,
      fwd_local_out_offsets=fwd_offsets,
      bwd_local_out_offsets=bwd_offsets,
      use_pallas=False,
  )


def _tpu_ra2a_linear(  # pylint: disable=too-many-positional-arguments
    x: jax.Array,
    out_rows: int,
    params: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    axis_name: str | tuple[str, ...],
    spec,
    *,
    unwritten: str,
    offsets: jax.Array | None = None,
) -> jax.Array:
  """Non-differentiated ragged all-to-all leg for explicit backward paths on the TPU wire."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  out = (
      jnp.zeros_like(x, shape=(out_rows, *x.shape[1:]))
      if unwritten == "caller"
      else moe._empty_like(x, shape=(out_rows, *x.shape[1:]))  # pylint: disable=protected-access
  )
  # Keep batch_split_ragged on pure-JAX for consistent TPU vs CPU-AOT behavior until Pallas unification is benchmarked.
  return moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
      x,
      out,
      *params,
      axis_name,
      spec,
      unwritten_mode=unwritten,
      local_out_offsets=offsets,
      use_pallas=False,
  )


def _ragged_wire_a2a(
    x: jax.Array,
    output: jax.Array,
    params: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    axis_name: str | tuple[str, ...],
    *,
    fwd_method: str = "",
    bwd_method: str = "",
    is_bwd: bool = False,
) -> jax.Array:
  """Executes one ragged all-to-all wire leg (VJP-safe custom_vjp in fwd, direct quant in explicit bwd).

  Kept as the single wire-layout entry point so 3D tiling reshapes can wrap `x` and `output` here.
  """
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  input_offsets, send_sizes, output_offsets, recv_sizes = params
  # Keep batch_split_ragged on pure-JAX for consistent TPU vs CPU-AOT behavior until Pallas unification is benchmarked.
  if is_bwd:
    spec = moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
    return moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
        x, output, input_offsets, send_sizes, output_offsets, recv_sizes, axis_name, spec, use_pallas=False
    )
  return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
      x,
      output,
      input_offsets,
      send_sizes,
      output_offsets,
      recv_sizes,
      axis_name=axis_name,
      fwd_method=fwd_method,
      bwd_method=bwd_method,
      use_pallas=False,
  )


def _fixed_a2a_spec(method: str, default_qtype: jnp.dtype, num_ep: int):
  """Returns parsed `A2aQuantSpec` when `num_ep > 1` and `method` uses `fixed` scaling, else None."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  if not method or num_ep <= 1:
    return None
  spec = moe._parse_a2a_quant_method(method, default_qtype)  # pylint: disable=protected-access
  return spec if (spec is not None and spec.scaling == "fixed") else None


def _fixed_a2a_scale(spec) -> jax.Array:
  """Returns the static scalar scale matching `moe._a2a_quantize_rows` for a `fixed` spec."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  _, scale = moe._a2a_quantize_rows(jnp.zeros((1, 1), jnp.float32), spec)  # pylint: disable=protected-access
  return scale


def _mask_tail_rows(x: jax.Array, kept: jax.Array) -> jax.Array:
  """Zeroes rows `>= kept` of a 1D or 2D array (NaN-safe for uninitialized `lax.empty` tails)."""
  valid = jnp.arange(x.shape[0], dtype=kept.dtype) < kept
  if x.ndim == 2:
    valid = valid[:, None]
  return jnp.where(valid, x, jnp.zeros((), x.dtype))


def _reverse_ra2a_params(
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    axis_name: str | tuple[str, ...],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Builds reversed `ragged_all_to_all` params for sending cotangents back to source shards."""
  output_offsets_ = jax.lax.all_to_all(output_offsets, axis_name, 0, 0, tiled=True)
  input_offsets_ = jax.lax.all_to_all(input_offsets, axis_name, 0, 0, tiled=True)
  return output_offsets_, recv_sizes, input_offsets_, send_sizes


def _ra2a_dispatch_quantized_impl(  # pylint: disable=too-many-positional-arguments
    x: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    axis_name: str | tuple[str, ...],
    spec,
    out_rows: int,
) -> jax.Array:
  """Runs one quantized `is_dispatch=True` R2A into `lax.empty` and masks `[sum(recv_sizes):]` to 0."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  qvalue, scale = moe._a2a_quantize_rows(x, spec)  # pylint: disable=protected-access
  q_buf = jax.lax.empty((out_rows, x.shape[1]), dtype=spec.qtype)
  q_recv = jax.lax.ragged_all_to_all(
      qvalue,
      q_buf,
      input_offsets=input_offsets,
      send_sizes=send_sizes,
      output_offsets=output_offsets,
      recv_sizes=recv_sizes,
      axis_name=axis_name,
  )
  if spec.scaling == "fixed":
    x_deq = moe._a2a_dequantize_rows(q_recv, scale, x.dtype)  # pylint: disable=protected-access
  else:
    recv_scale = jax.lax.ragged_all_to_all(
        scale.reshape(-1),
        jnp.zeros_like(x, dtype=jnp.float32, shape=(out_rows,)),
        input_offsets=input_offsets,
        send_sizes=send_sizes,
        output_offsets=output_offsets,
        recv_sizes=recv_sizes,
        axis_name=axis_name,
    )
    x_deq = moe._a2a_dequantize_rows(q_recv, recv_scale[:, None], x.dtype)  # pylint: disable=protected-access
  return _mask_tail_rows(x_deq, jnp.sum(recv_sizes))


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9))
def _ra2a_dispatch_quantized_vjp(  # pylint: disable=too-many-positional-arguments
    x: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    axis_name: str | tuple[str, ...],
    fwd_method: str,
    bwd_method: str,
    out_rows: int,
    operand_rows: int,
) -> jax.Array:
  """custom_vjp wrapper for `_ra2a_dispatch_quantized_impl` with zero-init reversed backward."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  del bwd_method, operand_rows
  spec = moe._parse_a2a_quant_method(fwd_method, jnp.float8_e4m3fn)  # pylint: disable=protected-access
  return _ra2a_dispatch_quantized_impl(
      x, input_offsets, send_sizes, output_offsets, recv_sizes, axis_name, spec, out_rows
  )


def _ra2a_dispatch_quantized_vjp_fwd(  # pylint: disable=too-many-positional-arguments
    x, input_offsets, send_sizes, output_offsets, recv_sizes, axis_name, fwd_method, bwd_method, out_rows, operand_rows
):
  y = _ra2a_dispatch_quantized_vjp(
      x, input_offsets, send_sizes, output_offsets, recv_sizes, axis_name, fwd_method, bwd_method, out_rows, operand_rows
  )
  return y, (input_offsets, send_sizes, output_offsets, recv_sizes)


def _ra2a_dispatch_quantized_vjp_bwd(  # pylint: disable=too-many-positional-arguments
    axis_name, fwd_method, bwd_method, out_rows, operand_rows, res, g
):
  """Sends cotangents back along reversed routes into a zero-initialized buffer."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  del fwd_method, out_rows
  rev = _reverse_ra2a_params(*res, axis_name)
  bwd_spec = moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
  # Keep batch_split_ragged on pure-JAX for consistent TPU vs CPU-AOT behavior until Pallas unification is benchmarked.
  dx = moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
      g, jnp.zeros_like(g, shape=(operand_rows, *g.shape[1:])), *rev, axis_name, bwd_spec, use_pallas=False
  )
  return dx, None, None, None, None


_ra2a_dispatch_quantized_vjp.defvjp(_ra2a_dispatch_quantized_vjp_fwd, _ra2a_dispatch_quantized_vjp_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10))
def _ra2a_prequant_vjp(  # pylint: disable=too-many-positional-arguments
    q_x: jax.Array,
    output: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    axis_name: str | tuple[str, ...],
    fwd_method: str,
    bwd_method: str,
    operand_rows: int,
    out_dtype: jnp.dtype,
) -> jax.Array:
  """Sends pre-quantized `fixed`-scale rows via R2A and dequantizes to `out_dtype`."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  del bwd_method, operand_rows
  fwd_spec = moe._parse_a2a_quant_method(fwd_method, jnp.float8_e4m3fn)  # pylint: disable=protected-access
  q_recv = jax.lax.ragged_all_to_all(
      q_x,
      output,
      input_offsets=input_offsets,
      send_sizes=send_sizes,
      output_offsets=output_offsets,
      recv_sizes=recv_sizes,
      axis_name=axis_name,
  )
  return moe._a2a_dequantize_rows(q_recv, _fixed_a2a_scale(fwd_spec), out_dtype)  # pylint: disable=protected-access


def _ra2a_prequant_vjp_fwd(  # pylint: disable=too-many-positional-arguments
    q_x,
    output,
    input_offsets,
    send_sizes,
    output_offsets,
    recv_sizes,
    axis_name,
    fwd_method,
    bwd_method,
    operand_rows,
    out_dtype,
):
  """Custom VJP forward pass: saves only the integer routing arrays."""
  y = _ra2a_prequant_vjp(
      q_x,
      output,
      input_offsets,
      send_sizes,
      output_offsets,
      recv_sizes,
      axis_name,
      fwd_method,
      bwd_method,
      operand_rows,
      out_dtype,
  )
  return y, (input_offsets, send_sizes, output_offsets, recv_sizes)


def _ra2a_prequant_vjp_bwd(  # pylint: disable=too-many-positional-arguments
    axis_name, fwd_method, bwd_method, operand_rows, out_dtype, res, g
):
  """Sends cotangents back along reversed dispatch routes into an uninitialized quantized buffer."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  del fwd_method, out_dtype
  rev = _reverse_ra2a_params(*res, axis_name)
  bwd_spec = moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
  if bwd_spec is not None:
    dx = _ra2a_dispatch_quantized_impl(g, *rev, axis_name, bwd_spec, operand_rows)
  else:
    dx = moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
        g, jnp.zeros_like(g, shape=(operand_rows, *g.shape[1:])), *rev, axis_name, None, use_pallas=False
    )
  return dx, None, None, None, None, None


_ra2a_prequant_vjp.defvjp(_ra2a_prequant_vjp_fwd, _ra2a_prequant_vjp_bwd)


def quantize_combine_input(m, y_recv: jax.Array, moe_inputs_ref: jax.Array) -> jax.Array:
  """Pre-quantizes `y_recv` for `combine(..., prequantized=True)` when `fixed` + `num_ep > 1`."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  fwd_method = getattr(m.config, "moe_quantize_combine_fwd_method", "")
  spec = _fixed_a2a_spec(fwd_method, jnp.float8_e4m3fn, m.get_expert_parallelism_size())
  if spec is None:
    return y_recv
  specs = ragged_specs(m, moe_inputs_ref, has_dens=False, has_mask=False)
  y_recv = m._maybe_shard_with_pspec(y_recv, specs.y_recv_pspec)  # pylint: disable=protected-access
  check_vma = bool(getattr(m.config, "check_vma", False))

  @functools.partial(
      jax.shard_map,
      mesh=m.mesh,
      in_specs=specs.y_recv_pspec,
      out_specs=specs.y_recv_pspec,
      check_vma=check_vma,
  )
  def _quant_body(y_local):
    return moe._a2a_quantize_rows(y_local[0], spec)[0][None]  # pylint: disable=protected-access

  return _quant_body(y_recv)


_PACK_CARRIER = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.float32}


def _pack_row_aux_f32(x_wire: jax.Array, aux_f32: jax.Array, align_bytes: int = 16) -> jax.Array:
  """Bit-packs one f32 scalar per row into `align_bytes`-aligned trailing columns of 2D `x_wire`."""
  itemsize = x_wire.dtype.itemsize
  carrier = _PACK_CARRIER[itemsize]
  if align_bytes <= 0 or align_bytes % itemsize != 0:
    raise ValueError(f"align_bytes ({align_bytes}) must be a positive multiple of itemsize ({itemsize}).")
  aux_f32 = aux_f32 if aux_f32.dtype == jnp.float32 else aux_f32.astype(jnp.float32)
  x_c = x_wire if x_wire.dtype == carrier else jax.lax.bitcast_convert_type(x_wire, carrier)
  aux_c = aux_f32[:, None] if carrier == jnp.float32 else jax.lax.bitcast_convert_type(aux_f32, carrier)
  used = x_c.shape[1] + aux_c.shape[1]
  pad = (-used) % (align_bytes // itemsize)
  parts = [x_c, aux_c]
  if pad:
    # zeros_like preserves varying manual axes (VMA) under shard_map(check_vma=True).
    parts.append(jnp.zeros_like(x_c, shape=(x_c.shape[0], pad)))
  return jnp.concatenate(parts, axis=1)


def _unpack_row_aux_f32(packed: jax.Array, emb: int, x_dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
  """Inverse of `_pack_row_aux_f32`: recovers `(x_wire, aux_f32)` and drops alignment padding."""
  x_dtype = jnp.dtype(x_dtype)
  itemsize = x_dtype.itemsize
  if itemsize not in _PACK_CARRIER:
    raise ValueError(f"Unsupported unpack element size {itemsize} for dtype {x_dtype}.")
  aux_elems = 4 // itemsize
  x_c = packed[:, :emb]
  x_wire = x_c if x_c.dtype == x_dtype else jax.lax.bitcast_convert_type(x_c, x_dtype)
  aux_c = packed[:, emb : emb + aux_elems]
  aux_f32 = aux_c[:, 0] if aux_elems == 1 else jax.lax.bitcast_convert_type(aux_c, jnp.float32)
  return x_wire, aux_f32


def _ra2a_with_aux_impl(  # pylint: disable=too-many-positional-arguments
    x: jax.Array,
    aux_f32: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    axis_name: str | tuple[str, ...],
    spec,
    out_rows: int,
    zero_init: bool,
    is_dispatch: bool = False,
    defer_dequant: bool = False,
) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]:
  """Runs one ragged A2A carrying `[rows, emb]` `x` and 1D f32 `aux_f32` packed in tail columns.

  When `spec` is set, packing runs strictly after quantization and unpacking strictly before
  dequantization so `aux_f32` stays bit-exact without affecting FP8 calibration; `rowwise` keeps
  its separate scale `ragged_all_to_all`. Falls back to a separate `aux_f32` `ragged_all_to_all`
  when `x_wire.dtype.itemsize > 4`.

  When `is_dispatch=True` and `spec is not None` (or `spec is None` and `zero_init=False`),
  received rows pack contiguously into `[0, sum(recv_sizes))` (even with `rbf > 0`), so the receive
  buffer is allocated via `jax.lax.empty`, `aux_recv[kept:]` is masked to `0.0`, and (when
  `spec is not None` and `not defer_dequant`) `x_out[kept:]` is masked to `0.0` alongside
  dequantization. When `defer_dequant=True` (`fixed` + `is_dispatch=True`), returns
  `((x_wire_recv, scale), aux_recv)` with `x_wire_recv[kept:]` left uninitialized for the caller to
  mask alongside dequantization.
  """
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  if x.ndim != 2:
    raise ValueError(f"Expected 2D [rows, features] operand, got {x.shape}.")
  if aux_f32.shape != (x.shape[0],):
    raise ValueError(f"Expected 1D aux of shape ({x.shape[0]},), got {aux_f32.shape}.")
  aux_f32 = aux_f32 if aux_f32.dtype == jnp.float32 else aux_f32.astype(jnp.float32)
  emb = x.shape[1]
  if spec is None:
    x_wire, scale = x, None
  else:
    x_wire, scale = moe._a2a_quantize_rows(x, spec)  # pylint: disable=protected-access
  use_zero_init = zero_init if spec is None else (not is_dispatch)
  kept = None if use_zero_init else jnp.sum(recv_sizes)
  ra2a = functools.partial(
      jax.lax.ragged_all_to_all,
      input_offsets=input_offsets,
      send_sizes=send_sizes,
      output_offsets=output_offsets,
      recv_sizes=recv_sizes,
      axis_name=axis_name,
  )
  if x_wire.dtype.itemsize in _PACK_CARRIER:
    packed_in = _pack_row_aux_f32(x_wire, aux_f32)
    packed_buf = (
        jnp.zeros_like(packed_in, shape=(out_rows, packed_in.shape[1]))
        if use_zero_init
        else jax.lax.empty((out_rows, packed_in.shape[1]), dtype=packed_in.dtype)
    )
    packed_recv = ra2a(packed_in, packed_buf)
    x_wire_recv, aux_recv = _unpack_row_aux_f32(packed_recv, emb, x_wire.dtype)
    if kept is not None:
      aux_recv = _mask_tail_rows(aux_recv, kept)
  else:
    x_buf = (
        jnp.zeros_like(x_wire, shape=(out_rows, emb))
        if use_zero_init
        else jax.lax.empty((out_rows, emb), dtype=x_wire.dtype)
    )
    x_wire_recv = ra2a(x_wire, x_buf)
    aux_recv = ra2a(aux_f32, jnp.zeros_like(x_wire, dtype=jnp.float32, shape=(out_rows,)))

  if spec is None:
    return x_wire_recv, aux_recv
  if defer_dequant and spec.scaling == "fixed":
    return (x_wire_recv, scale), aux_recv
  if spec.scaling == "fixed":
    x_out = moe._a2a_dequantize_rows(x_wire_recv, scale, x.dtype)  # pylint: disable=protected-access
  else:
    recv_scale = ra2a(scale.reshape(-1), jnp.zeros_like(x_wire, dtype=jnp.float32, shape=(out_rows,)))
    x_out = moe._a2a_dequantize_rows(x_wire_recv, recv_scale[:, None], x.dtype)  # pylint: disable=protected-access
  if kept is not None:
    x_out = _mask_tail_rows(x_out, kept)
  return x_out, aux_recv


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12))
def _ragged_wire_a2a_with_aux_vjp(  # pylint: disable=too-many-positional-arguments
    x: jax.Array,
    aux_f32: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    axis_name: str | tuple[str, ...],
    fwd_method: str,
    bwd_method: str,
    out_rows: int,
    operand_rows: int,
    zero_init: bool,
    is_dispatch: bool,
) -> tuple[jax.Array, jax.Array]:
  """custom_vjp core of `_ragged_wire_a2a_with_aux` (integer bitcasts are non-differentiable)."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  del bwd_method, operand_rows
  spec = moe._parse_a2a_quant_method(fwd_method, jnp.float8_e4m3fn)  # pylint: disable=protected-access
  return _ra2a_with_aux_impl(
      x,
      aux_f32,
      input_offsets,
      send_sizes,
      output_offsets,
      recv_sizes,
      axis_name,
      spec,
      out_rows,
      zero_init,
      is_dispatch=is_dispatch,
  )


def _ragged_wire_a2a_with_aux_vjp_fwd(  # pylint: disable=too-many-positional-arguments
    x,
    aux_f32,
    input_offsets,
    send_sizes,
    output_offsets,
    recv_sizes,
    axis_name,
    fwd_method,
    bwd_method,
    out_rows,
    operand_rows,
    zero_init,
    is_dispatch,
):
  """Custom VJP forward pass: saves only the integer routing arrays."""
  out = _ragged_wire_a2a_with_aux_vjp(
      x,
      aux_f32,
      input_offsets,
      send_sizes,
      output_offsets,
      recv_sizes,
      axis_name,
      fwd_method,
      bwd_method,
      out_rows,
      operand_rows,
      zero_init,
      is_dispatch,
  )
  return out, (input_offsets, send_sizes, output_offsets, recv_sizes)


def _ragged_wire_a2a_with_aux_vjp_bwd(  # pylint: disable=too-many-positional-arguments
    axis_name,
    fwd_method,
    bwd_method,
    out_rows,
    operand_rows,
    zero_init,
    is_dispatch,
    res,
    g,
):
  """Sends `(g_x, g_aux)` back along reversed routes into zero-initialized buffers."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  del fwd_method, out_rows, zero_init, is_dispatch
  g_x, g_aux = g
  rev = _reverse_ra2a_params(*res, axis_name)
  spec = moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
  dx, d_aux = _ra2a_with_aux_impl(
      g_x,
      g_aux,
      *rev,
      axis_name,
      spec,
      operand_rows,
      True,
      is_dispatch=False,
  )
  return dx, d_aux, None, None, None, None


_ragged_wire_a2a_with_aux_vjp.defvjp(_ragged_wire_a2a_with_aux_vjp_fwd, _ragged_wire_a2a_with_aux_vjp_bwd)


def _ragged_wire_a2a_with_aux(
    x: jax.Array,
    aux: jax.Array,
    out_rows: int,
    params: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    axis_name: str | tuple[str, ...],
    *,
    fwd_method: str = "",
    bwd_method: str = "",
    is_bwd: bool = False,
    zero_init: bool = True,
    is_dispatch: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Executes one ragged A2A leg co-packing per-row f32 `aux` into the token wire."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  input_offsets, send_sizes, output_offsets, recv_sizes = params
  aux_f32 = aux if aux.dtype == jnp.float32 else aux.astype(jnp.float32)
  if is_bwd:
    spec = moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
    return _ra2a_with_aux_impl(
        x,
        aux_f32,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        axis_name,
        spec,
        out_rows,
        zero_init,
        is_dispatch=is_dispatch,
    )
  # Validate both methods at trace time, before the backward is ever traced.
  moe._parse_a2a_quant_method(fwd_method, jnp.float8_e4m3fn)  # pylint: disable=protected-access
  moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
  return _ragged_wire_a2a_with_aux_vjp(
      x,
      aux_f32,
      input_offsets,
      send_sizes,
      output_offsets,
      recv_sizes,
      axis_name,
      fwd_method,
      bwd_method,
      out_rows,
      x.shape[0],
      zero_init,
      is_dispatch,
  )


def dispatch(
    m,
    moe_inputs: jax.Array,
    route_in: tuple,
    *,
    precomputed_meta: RaggedA2AMeta | None = None,
    precomputed_w_recv: jax.Array | None = None,
    defer_dequant: bool = False,
) -> tuple[jax.Array, jax.Array | None, tuple]:
  """Sorts local tokens/weights by routed expert and dispatches them via EP ragged all-to-all.

  When `precomputed_meta` and `precomputed_w_recv` are both supplied (e.g. from
  `extract_route_residual` during backward rematerialization), skips sorting, `bincount`, and the
  `group_sizes` `all_gather`, and sends tokens on a plain wire without packing routing weights.

  When `defer_dequant=True`, `num_ep > 1`, and `moe_quantize_dispatch_fwd_method` uses `fixed`
  scaling, returns `(q_arr, scale, route_ag)` where `q_arr` has shape `(T, buffer_size, emb)` in
  `spec.qtype` (with rows `[kept:]` left uninitialized for `batch_split_experts` to mask alongside
  dequantization) and `scale` has shape `(T, 1, 1)` in `float32` with
  `P(specs.x_recv_pspec[0], None, None)`. Returns `(x_recv, None, route_ag)` otherwise.
  """
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  has_precomputed = precomputed_meta is not None
  if has_precomputed != (precomputed_w_recv is not None):
    raise ValueError("precomputed_meta and precomputed_w_recv must both be provided or both be None.")

  w_in, sel_in, dens_in, mask_in = route_in
  specs, b_local, s_local, rbf = _ragged_layout_and_specs(
      m, moe_inputs, has_dens=dens_in is not None, has_mask=mask_in is not None
  )

  batch_logical_axis = "activation_batch" if moe_inputs.shape[0] > 1 else "activation_batch_no_exp"
  moe_inputs = m._maybe_shard_with_pspec(  # pylint: disable=protected-access
      moe_inputs,
      specs.input_pspec,
      logical_axes=(batch_logical_axis, "activation_norm_length_routed", None),
  )
  w_arg = None if has_precomputed else m._maybe_shard_with_pspec(w_in, specs.gate_pspec)  # pylint: disable=protected-access
  w_spec = None if has_precomputed else specs.gate_pspec
  sel_in = m._maybe_shard_with_pspec(sel_in, specs.gate_pspec)  # pylint: disable=protected-access
  if dens_in is not None:
    dens_in = m._maybe_shard_with_pspec(dens_in, specs.dens_pspec)  # pylint: disable=protected-access
  if mask_in is not None:
    mask_in = m._maybe_shard_with_pspec(mask_in, specs.mask_pspec)  # pylint: disable=protected-access
  if has_precomputed:
    precomputed_meta = jax.tree.map(m._maybe_shard_with_pspec, precomputed_meta, specs.meta_pspecs)  # pylint: disable=protected-access
    precomputed_w_recv = m._maybe_shard_with_pspec(precomputed_w_recv, specs.w_recv_pspec)  # pylint: disable=protected-access
    pre_in_specs = (specs.meta_pspecs, specs.w_recv_pspec)
  else:
    pre_in_specs = (None, None)

  k = m.num_experts_per_tok
  num_experts = m.num_experts
  num_ep = specs.num_ep
  ep_axis = specs.ep_axis
  buffer_size = specs.buffer_size
  local_tokens = b_local * s_local
  use_ragged_sort = bool(getattr(m.config, "use_ragged_sort", False))
  # Matches standalone `ra2a_and_route` in `moe.py`: pre-A2A dispatch always sorts with
  # `jnp.argsort`, while downstream `RoutedMoE.batch_split_experts` calls
  # `RoutedMoE.local_permute(..., use_ragged_sort=...)`. When `use_ragged_sort=True`,
  # `local_permute` runs `a2a_ragged_sort`, which only gathers `[0, valid_end)` and
  # explicitly zeros `[valid_end:]` before expert GMM quantization, avoiding a full
  # dropless buffer memset.
  zero_init_dispatch = rbf > 0.0 or (not use_ragged_sort and _has_expert_quantization(m))
  fwd_method = getattr(m.config, "moe_quantize_dispatch_fwd_method", "")
  bwd_method = getattr(m.config, "moe_quantize_dispatch_bwd_method", "")
  fwd_spec = moe._parse_a2a_quant_method(fwd_method, jnp.float8_e4m3fn)  # pylint: disable=protected-access
  moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
  use_deferred = defer_dequant and num_ep > 1 and fwd_spec is not None and fwd_spec.scaling == "fixed"
  tpu_wire = _use_tpu_wire(m)
  x_scale_pspec = P(specs.x_recv_pspec[0], None, None) if use_deferred else None
  check_vma = bool(getattr(m.config, "check_vma", False))

  @functools.partial(
      jax.shard_map,
      mesh=m.mesh,
      in_specs=(specs.input_pspec, (w_spec, specs.gate_pspec, specs.dens_pspec, specs.mask_pspec), pre_in_specs),
      out_specs=(
          specs.x_recv_pspec,
          x_scale_pspec,
          (specs.w_recv_pspec, specs.dens_pspec, specs.gate_pspec, specs.mask_pspec, specs.meta_pspecs),
      ),
      check_vma=check_vma,
  )
  def _dispatch_body(x_local, r_local, pre_local):
    w_local, sel_local, dens_local, mask_local = r_local
    emb = x_local.shape[-1]

    def _local_x_ep1(x_sorted, kept):
      if zero_init_dispatch:
        return jnp.where((jnp.arange(buffer_size) < kept)[:, None], x_sorted, jnp.zeros((), x_sorted.dtype))
      return x_sorted

    if has_precomputed:
      meta_local, w_recv_local = pre_local
      sort_idx = meta_local.sort_indices[0]
      ash = meta_local.all_shards_group_sizes[0]
      x_sorted = sort_activations.gather_topk_rows(x_local.reshape(local_tokens, emb), sort_idx, k)
      if num_ep > 1:
        shard_id = jax.lax.axis_index(ep_axis)
        params = m.get_all_to_all_params(
            ash,
            shard_id,
            num_ep,
            ragged_buffer_factor=rbf,
            buffer_size=buffer_size,
            is_dispatch=True,
        )
        if use_deferred:
          qvalue, scale = moe._a2a_quantize_rows(x_sorted, fwd_spec)  # pylint: disable=protected-access
          q_buf = jax.lax.empty((buffer_size, emb), dtype=fwd_spec.qtype)
          x_recv = jax.lax.ragged_all_to_all(qvalue, q_buf, *params, axis_name=ep_axis)
          x_scale = jnp.asarray(scale, dtype=jnp.float32).reshape(1, 1, 1)
        elif tpu_wire:
          rev_params = m.get_all_to_all_params(
              ash,
              shard_id,
              num_ep,
              ragged_buffer_factor=rbf,
              buffer_size=buffer_size,
              is_dispatch=False,
          )
          fwd_unwritten = "prefix" if fwd_spec is not None else ("caller" if zero_init_dispatch else "none")
          bwd_unwritten, bwd_offsets = _tpu_combine_unwritten(
              m, ash, shard_id, num_ep, rbf=rbf, buffer_size=buffer_size, dispatch_offsets=params[0]
          )
          bwd_unwritten, bwd_offsets = _tpu_token_unwritten(
              x_sorted, quantized=bool(bwd_method), mode=bwd_unwritten, offsets=bwd_offsets
          )
          x_recv = _tpu_ra2a(
              x_sorted,
              buffer_size,
              params,
              rev_params,
              ep_axis,
              fwd_method=fwd_method,
              bwd_method=bwd_method,
              fwd_unwritten=fwd_unwritten,
              bwd_unwritten=bwd_unwritten,
              bwd_offsets=bwd_offsets,
          )
          x_scale = None
        elif fwd_spec is not None:
          x_recv = _ra2a_dispatch_quantized_vjp(
              x_sorted, *params, ep_axis, fwd_method, bwd_method, buffer_size, x_sorted.shape[0]
          )
          x_scale = None
        else:
          x_buf = (
              jnp.zeros_like(x_sorted, shape=(buffer_size, emb))
              if zero_init_dispatch
              else jax.lax.empty((buffer_size, emb), dtype=x_sorted.dtype)
          )
          x_recv = _ragged_wire_a2a(
              x_sorted,
              x_buf,
              params,
              ep_axis,
              fwd_method=fwd_method,
              bwd_method=bwd_method,
          )
          x_scale = None
      else:
        x_recv = _local_x_ep1(x_sorted, ash[0, 0])
        x_scale = None
      return x_recv[None], x_scale, (w_recv_local, dens_local, sel_local, mask_local, meta_local)

    flat_sel = jnp.ravel(sel_local).astype(jnp.int32)
    valid = moe.valid_expert_mask(flat_sel, num_experts)
    if mask_local is not None:
      valid = valid & jnp.repeat(jnp.ravel(mask_local.astype(jnp.bool_)), k)

    # Send invalid (-1 / masked) slots past the last real expert so they pack at the tail
    # and are excluded from `gs` (and therefore never sent over the wire).
    key = jnp.where(valid, flat_sel, jnp.int32(num_experts))
    sort_idx = jnp.argsort(key, stable=True).astype(jnp.int32)
    gs = jnp.bincount(key, length=num_experts + 1)[:num_experts].astype(jnp.int32)
    x_sorted = sort_activations.gather_topk_rows(x_local.reshape(local_tokens, emb), sort_idx, k)
    w_flat = jnp.where(valid, jnp.ravel(w_local).astype(jnp.float32), jnp.float32(0.0))
    w_sorted = w_flat[sort_idx]

    if num_ep > 1:
      shard_id = jax.lax.axis_index(ep_axis)
      ggs = jax.lax.all_gather(gs, axis_name=ep_axis)  # [EP, E]
      ash = ggs.reshape(num_ep, num_ep, num_experts // num_ep).sum(-1).astype(jnp.int32)  # [EP, EP]
      params = m.get_all_to_all_params(
          ash,
          shard_id,
          num_ep,
          ragged_buffer_factor=rbf,
          buffer_size=buffer_size,
          is_dispatch=True,
      )
      if tpu_wire:
        rev_params = m.get_all_to_all_params(
            ash,
            shard_id,
            num_ep,
            ragged_buffer_factor=rbf,
            buffer_size=buffer_size,
            is_dispatch=False,
        )
        bwd_unwritten, bwd_offsets = _tpu_combine_unwritten(
            m, ash, shard_id, num_ep, rbf=rbf, buffer_size=buffer_size, dispatch_offsets=params[0]
        )
        if use_deferred:
          qvalue, scale = moe._a2a_quantize_rows(x_sorted, fwd_spec)  # pylint: disable=protected-access
          q_buf = moe._empty_like(qvalue, shape=(buffer_size, emb), dtype=fwd_spec.qtype)  # pylint: disable=protected-access
          x_recv = jax.lax.ragged_all_to_all(qvalue, q_buf, *params, axis_name=ep_axis)
          x_scale = jnp.asarray(scale, dtype=jnp.float32).reshape(1, 1, 1)
        else:
          fwd_unwritten = "prefix" if fwd_spec is not None else ("caller" if zero_init_dispatch else "none")
          tok_bwd_unwritten, tok_bwd_offsets = _tpu_token_unwritten(
              x_sorted, quantized=bool(bwd_method), mode=bwd_unwritten, offsets=bwd_offsets
          )
          x_recv = _tpu_ra2a(
              x_sorted,
              buffer_size,
              params,
              rev_params,
              ep_axis,
              fwd_method=fwd_method,
              bwd_method=bwd_method,
              fwd_unwritten=fwd_unwritten,
              bwd_unwritten=tok_bwd_unwritten,
              bwd_offsets=tok_bwd_offsets,
          )
          x_scale = None
        w_recv = _tpu_ra2a(
            w_sorted,
            buffer_size,
            params,
            rev_params,
            ep_axis,
            fwd_method="",
            bwd_method="",
            fwd_unwritten="prefix",
            bwd_unwritten=bwd_unwritten,
            bwd_offsets=bwd_offsets,
        )
      elif use_deferred:
        (x_recv, scale), w_recv = _ra2a_with_aux_impl(
            x_sorted,
            w_sorted,
            *params,
            ep_axis,
            fwd_spec,
            buffer_size,
            zero_init=False,
            is_dispatch=True,
            defer_dequant=True,
        )
        x_scale = jnp.asarray(scale, dtype=jnp.float32).reshape(1, 1, 1)
      else:
        x_recv, w_recv = _ragged_wire_a2a_with_aux(
            x_sorted,
            w_sorted,
            buffer_size,
            params,
            ep_axis,
            fwd_method=fwd_method,
            bwd_method=bwd_method,
            zero_init=zero_init_dispatch,
            is_dispatch=True,
        )
        x_scale = None
    else:
      ggs = gs[None, :]
      ash = jnp.sum(gs)[None, None].astype(jnp.int32)
      kept = ash[0, 0]
      x_recv = _local_x_ep1(x_sorted, kept)
      x_scale = None
      w_recv = jnp.where(jnp.arange(buffer_size) < kept, w_sorted, jnp.float32(0.0))

    meta = RaggedA2AMeta(
        sort_indices=sort_idx[None],
        all_shards_group_sizes=ash[None],
        global_group_sizes=ggs[None],
    )
    route_ag = (w_recv[None], dens_local, sel_local, mask_local, meta)
    return x_recv[None], x_scale, route_ag

  with jax.named_scope("batch_split_ep_dispatch"):
    x_recv, x_scale, route_ag = _dispatch_body(
        moe_inputs, (w_arg, sel_in, dens_in, mask_in), (precomputed_meta, precomputed_w_recv)
    )
  return x_recv, x_scale, route_ag


def dispatch_bwd(  # pylint: disable=too-many-positional-arguments
    m,
    moe_inputs: jax.Array,
    route_in: tuple,
    g_x_recv: jax.Array,
    g_route_ag_diff: tuple,
    route_ag: tuple,
) -> tuple[jax.Array, tuple]:
  """Explicit linear backward of `dispatch` using closed-form reversed all-to-all params."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  w_in, _, dens_in, mask_in = route_in
  has_dens = dens_in is not None
  has_mask = mask_in is not None
  specs, b_local, s_local, rbf = _ragged_layout_and_specs(m, moe_inputs, has_dens=has_dens, has_mask=has_mask)

  if has_dens:
    g_w_recv, g_dens = g_route_ag_diff
    g_dens = m._maybe_shard_with_pspec(g_dens, specs.dens_pspec)  # pylint: disable=protected-access
  else:
    (g_w_recv,) = g_route_ag_diff
    g_dens = None

  _, _, _, _, meta = route_ag
  g_x_recv = m._maybe_shard_with_pspec(g_x_recv, specs.x_recv_pspec)  # pylint: disable=protected-access
  g_w_recv = m._maybe_shard_with_pspec(g_w_recv, specs.w_recv_pspec)  # pylint: disable=protected-access
  meta = jax.tree.map(m._maybe_shard_with_pspec, meta, specs.meta_pspecs)  # pylint: disable=protected-access

  k = m.num_experts_per_tok
  num_ep = specs.num_ep
  ep_axis = specs.ep_axis
  buffer_size = specs.buffer_size
  emb = moe_inputs.shape[-1]
  x_dtype = moe_inputs.dtype
  w_dtype = w_in.dtype
  bwd_method = getattr(m.config, "moe_quantize_dispatch_bwd_method", "")
  bwd_spec = (
      moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2) if bwd_method else None  # pylint: disable=protected-access
  )
  tpu_wire = _use_tpu_wire(m)
  check_vma = bool(getattr(m.config, "check_vma", False))

  @functools.partial(
      jax.shard_map,
      mesh=m.mesh,
      in_specs=(specs.x_recv_pspec, specs.w_recv_pspec, specs.meta_pspecs),
      out_specs=(specs.input_pspec, specs.gate_pspec),
      check_vma=check_vma,
  )
  def _dispatch_bwd_body(g_x_local, g_w_local, meta_local):
    g_x_buf_in = g_x_local[0]
    g_w_buf_in = g_w_local[0].astype(jnp.float32)
    sort_idx = meta_local.sort_indices[0]
    ash = meta_local.all_shards_group_sizes[0]
    n_slots = sort_idx.shape[0]

    if num_ep > 1:
      shard_id = jax.lax.axis_index(ep_axis)
      params = m.get_all_to_all_params(
          ash,
          shard_id,
          num_ep,
          ragged_buffer_factor=rbf,
          buffer_size=buffer_size,
          is_dispatch=False,
      )
      if tpu_wire and (bwd_spec is None or bwd_spec.scaling == "fixed"):
        comb_unwritten, comb_offsets = _tpu_combine_unwritten(m, ash, shard_id, num_ep, rbf=rbf, buffer_size=buffer_size)
        tok_unwritten, tok_offsets = _tpu_token_unwritten(
            g_x_buf_in, quantized=bwd_spec is not None, mode=comb_unwritten, offsets=comb_offsets
        )
        g_xs = _tpu_ra2a_linear(
            g_x_buf_in,
            n_slots,
            params,
            ep_axis,
            bwd_spec,
            unwritten=tok_unwritten,
            offsets=tok_offsets,
        )
        g_ws = _tpu_ra2a_linear(
            g_w_buf_in,
            n_slots,
            params,
            ep_axis,
            None,
            unwritten=comb_unwritten,
            offsets=comb_offsets,
        )
      else:
        g_xs, g_ws = _ragged_wire_a2a_with_aux(
            g_x_buf_in,
            g_w_buf_in,
            n_slots,
            params,
            ep_axis,
            bwd_method=bwd_method,
            is_bwd=True,
            zero_init=True,
        )
    else:
      kept = ash[0, 0]
      g_xs = jnp.where(
          (jnp.arange(buffer_size) < kept)[:, None],
          g_x_buf_in,
          jnp.zeros((), g_x_buf_in.dtype),
      )
      g_ws = jnp.where(jnp.arange(buffer_size) < kept, g_w_buf_in, jnp.float32(0.0))

    g_x = sort_activations.unsort_and_sum(g_xs, sort_idx, k).reshape(b_local, s_local, emb).astype(x_dtype)
    # `sort_idx` is produced by `jnp.argsort` over all `n_slots` entries, so it is a bijection on `0..n_slots-1`.
    g_w = (
        jnp.zeros_like(g_ws)
        .at[sort_idx]
        .set(g_ws, indices_are_sorted=False, unique_indices=True, mode="promise_in_bounds")
        .reshape(b_local, s_local, k)
        .astype(w_dtype)
    )
    return g_x, g_w

  with jax.named_scope("batch_split_ep_dispatch_bwd"):
    g_x, g_w = _dispatch_bwd_body(g_x_recv, g_w_recv, meta)
  g_route_in_diff = (g_w, g_dens) if has_dens else (g_w,)
  return g_x, g_route_in_diff


def combine(
    m,
    y_recv: jax.Array,
    moe_inputs_ref: jax.Array,
    route_ag: tuple,
    *,
    prequantized: bool = False,
) -> jax.Array:
  """Returns expert outputs to source shards via ragged all-to-all and sums each token's top-k rows.

  In ragged batch-split mode, the forward combine wire carries the weighted expert output `w * h`
  (unlike the non-batch-split path, which carries unweighted `h`), so static `fixed,<bound>` scales
  apply to `w * h`. When `prequantized=True`, `num_ep > 1`, and `moe_quantize_combine_fwd_method`
  uses `fixed` scaling, `y_recv` must already be quantized to `spec.qtype` (e.g. via
  `quantize_combine_input` or `batch_split_experts(..., prequantize_combine=True)`); quantization is
  skipped and received rows are dequantized to `jnp.dtype(m.dtype)`.
  """
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  _, dens, _, mask, meta = route_ag
  specs, b_local, s_local, rbf = _ragged_layout_and_specs(
      m, moe_inputs_ref, has_dens=dens is not None, has_mask=mask is not None
  )

  y_recv = m._maybe_shard_with_pspec(y_recv, specs.y_recv_pspec)  # pylint: disable=protected-access
  meta = jax.tree.map(m._maybe_shard_with_pspec, meta, specs.meta_pspecs)  # pylint: disable=protected-access

  k = m.num_experts_per_tok
  num_ep = specs.num_ep
  ep_axis = specs.ep_axis
  buffer_size = specs.buffer_size
  out_dtype = jnp.dtype(m.dtype)
  fwd_method = getattr(m.config, "moe_quantize_combine_fwd_method", "")
  bwd_method = getattr(m.config, "moe_quantize_combine_bwd_method", "")
  fwd_spec = _fixed_a2a_spec(fwd_method, jnp.float8_e4m3fn, num_ep) if prequantized else None
  use_prequant = fwd_spec is not None
  if use_prequant:
    moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
    if jnp.dtype(y_recv.dtype) != jnp.dtype(fwd_spec.qtype):
      raise ValueError(f"combine(prequantized=True) expects y_recv dtype {fwd_spec.qtype}, got {y_recv.dtype}.")
  tpu_wire = _use_tpu_wire(m)
  check_vma = bool(getattr(m.config, "check_vma", False))

  @functools.partial(
      jax.shard_map,
      mesh=m.mesh,
      in_specs=(specs.y_recv_pspec, specs.meta_pspecs),
      out_specs=specs.output_pspec,
      check_vma=check_vma,
  )
  def _combine_body(y_recv_local, meta_local):
    y_buf = y_recv_local[0]
    sort_idx = meta_local.sort_indices[0]
    ash = meta_local.all_shards_group_sizes[0]
    n_slots = sort_idx.shape[0]
    emb_out = y_buf.shape[-1]

    if num_ep > 1:
      shard_id = jax.lax.axis_index(ep_axis)
      params = m.get_all_to_all_params(
          ash,
          shard_id,
          num_ep,
          ragged_buffer_factor=rbf,
          buffer_size=buffer_size,
          is_dispatch=False,
      )
      if tpu_wire and not use_prequant:
        rev_params = m.get_all_to_all_params(
            ash,
            shard_id,
            num_ep,
            ragged_buffer_factor=rbf,
            buffer_size=buffer_size,
            is_dispatch=True,
        )
        comb_unwritten, comb_offsets = _tpu_combine_unwritten(
            m, ash, shard_id, num_ep, rbf=rbf, buffer_size=buffer_size, dispatch_offsets=rev_params[0]
        )
        if _fixed_a2a_spec(fwd_method, jnp.float8_e4m3fn, num_ep) is not None:
          tok_fwd_unwritten, tok_fwd_offsets = "caller", None
        else:
          tok_fwd_unwritten, tok_fwd_offsets = _tpu_token_unwritten(
              y_buf, quantized=bool(fwd_method), mode=comb_unwritten, offsets=comb_offsets
          )
        tok_bwd_unwritten = "prefix" if bwd_method else "caller"
        y_back = _tpu_ra2a(
            y_buf,
            n_slots,
            params,
            rev_params,
            ep_axis,
            fwd_method=fwd_method,
            bwd_method=bwd_method,
            fwd_unwritten=tok_fwd_unwritten,
            bwd_unwritten=tok_bwd_unwritten,
            fwd_offsets=tok_fwd_offsets,
        )
      else:
        out_buf = jnp.zeros_like(y_buf, shape=(n_slots, emb_out))
        if use_prequant:
          y_back = _ra2a_prequant_vjp(y_buf, out_buf, *params, ep_axis, fwd_method, bwd_method, y_buf.shape[0], out_dtype)
        else:
          y_back = _ragged_wire_a2a(
              y_buf,
              out_buf,
              params,
              ep_axis,
              fwd_method=fwd_method,
              bwd_method=bwd_method,
          )
    else:
      kept = ash[0, 0]
      y_back = jnp.where((jnp.arange(buffer_size) < kept)[:, None], y_buf, jnp.zeros((), y_buf.dtype))

    return sort_activations.unsort_and_sum(y_back, sort_idx, k).reshape(b_local, s_local, emb_out)

  with jax.named_scope("batch_split_ep_combine"):
    return _combine_body(y_recv, meta)


def combine_bwd(
    m,
    g_out: jax.Array,
    moe_inputs_ref: jax.Array,
    route_ag: tuple,
    *,
    defer_dequant: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Explicit linear backward of `combine` using closed-form forward dispatch routing params.

  In ragged batch-split mode, the combine backward wire carries the unweighted output cotangent `g_out`
  (unlike the non-batch-split path, which carries `w * g_out`), so static `fixed,<bound>` scales
  apply to `g_out`.

  When `defer_dequant=True`, `num_ep > 1`, and `moe_quantize_combine_bwd_method` uses `fixed`
  scaling, returns `(q_arr, scale)` matching `RoutedMoE.batch_split_combine_bwd` (`q_arr` of shape
  `(T, buffer_size, emb_out)` in `spec.qtype` with `specs.y_recv_pspec` and rows `[kept:]` left
  uninitialized for `batch_split_experts` to mask in backward; `scale` of shape `(T, 1, 1)` in
  `float32` with `P(specs.y_recv_pspec[0], None, None)`). Returns a plain array otherwise (with
  rows `[kept:]` zeroed).
  """
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  _, dens, _, mask, meta = route_ag
  specs, _, _, rbf = _ragged_layout_and_specs(m, moe_inputs_ref, has_dens=dens is not None, has_mask=mask is not None)

  g_out = m._maybe_shard_with_pspec(g_out, specs.output_pspec)  # pylint: disable=protected-access
  meta = jax.tree.map(m._maybe_shard_with_pspec, meta, specs.meta_pspecs)  # pylint: disable=protected-access

  k = m.num_experts_per_tok
  num_ep = specs.num_ep
  ep_axis = specs.ep_axis
  buffer_size = specs.buffer_size
  bwd_method = getattr(m.config, "moe_quantize_combine_bwd_method", "")
  check_vma = bool(getattr(m.config, "check_vma", False))
  bwd_spec = (
      moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2) if bwd_method else None  # pylint: disable=protected-access
  )
  use_deferred = defer_dequant and num_ep > 1 and bwd_spec is not None and bwd_spec.scaling == "fixed"
  tpu_wire = _use_tpu_wire(m)
  out_specs = (specs.y_recv_pspec, P(specs.y_recv_pspec[0], None, None)) if use_deferred else specs.y_recv_pspec

  @functools.partial(
      jax.shard_map,
      mesh=m.mesh,
      in_specs=(specs.output_pspec, specs.meta_pspecs),
      out_specs=out_specs,
      check_vma=check_vma,
  )
  def _combine_bwd_body(g_local, meta_local):
    emb_out = g_local.shape[-1]
    sort_idx = meta_local.sort_indices[0]
    ash = meta_local.all_shards_group_sizes[0]
    g_s = sort_activations.gather_topk_rows(g_local.reshape(-1, emb_out), sort_idx, k)

    if num_ep > 1:
      shard_id = jax.lax.axis_index(ep_axis)
      params = m.get_all_to_all_params(
          ash,
          shard_id,
          num_ep,
          ragged_buffer_factor=rbf,
          buffer_size=buffer_size,
          is_dispatch=True,
      )
      if use_deferred:
        qvalue, scale = moe._a2a_quantize_rows(g_s, bwd_spec)  # pylint: disable=protected-access
        q_buf = jax.lax.empty((buffer_size, emb_out), dtype=bwd_spec.qtype)
        q_recv = jax.lax.ragged_all_to_all(qvalue, q_buf, *params, axis_name=ep_axis)
        return q_recv[None], jnp.asarray(scale, dtype=jnp.float32).reshape(1, 1, 1)
      if tpu_wire:
        g_y_recv = _tpu_ra2a_linear(
            g_s,
            buffer_size,
            params,
            ep_axis,
            bwd_spec,
            unwritten="prefix" if bwd_spec is not None else "caller",
        )
      elif bwd_spec is not None:
        g_y_recv = _ra2a_dispatch_quantized_impl(g_s, *params, ep_axis, bwd_spec, buffer_size)
      else:
        g_buf = jnp.zeros_like(g_s, shape=(buffer_size, emb_out))
        g_y_recv = _ragged_wire_a2a(
            g_s,
            g_buf,
            params,
            ep_axis,
            bwd_method="",
            is_bwd=True,
        )
    else:
      kept = ash[0, 0]
      g_y_recv = jnp.where((jnp.arange(buffer_size) < kept)[:, None], g_s, jnp.zeros((), g_s.dtype))

    return g_y_recv[None]

  with jax.named_scope("batch_split_ep_combine_bwd"):
    return _combine_bwd_body(g_out, meta)
