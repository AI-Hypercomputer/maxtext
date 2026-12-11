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
    (1) sync-free device-side `use_te_grouped_gemm`, (2) eliminating or fusing the separate
    rank-1 f32 routing-weight `ragged_all_to_all` wire, (3) replacing `unsort_and_sum`'s
    extra `argsort` with fused GPU permute/unpermute or direct O(N*K) inverse scatter,
    (4) Transformer Engine FP8/MXFP8 grouped-GEMM parity (`quantizer_set`, 1x quantized FSDP
    weight gather, cuDNN fused GroupedGLU, and MXFP8 (data, e8m0 scale) wire format via the
    unused `x_scale` slot), and (5) truly dropless multi-round capacity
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
  if is_bwd:
    spec = moe._parse_a2a_quant_method(bwd_method, jnp.float8_e5m2)  # pylint: disable=protected-access
    return moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
        x, output, input_offsets, send_sizes, output_offsets, recv_sizes, axis_name, spec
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
  )


def dispatch(m, moe_inputs: jax.Array, route_in: tuple) -> tuple[jax.Array, None, tuple]:
  """Sorts local tokens/weights by routed expert and dispatches them via EP ragged all-to-all."""
  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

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
  w_in = m._maybe_shard_with_pspec(w_in, specs.gate_pspec)  # pylint: disable=protected-access
  sel_in = m._maybe_shard_with_pspec(sel_in, specs.gate_pspec)  # pylint: disable=protected-access
  if dens_in is not None:
    dens_in = m._maybe_shard_with_pspec(dens_in, specs.dens_pspec)  # pylint: disable=protected-access
  if mask_in is not None:
    mask_in = m._maybe_shard_with_pspec(mask_in, specs.mask_pspec)  # pylint: disable=protected-access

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
  check_vma = bool(getattr(m.config, "check_vma", False))

  @functools.partial(
      jax.shard_map,
      mesh=m.mesh,
      in_specs=(specs.input_pspec, (specs.gate_pspec, specs.gate_pspec, specs.dens_pspec, specs.mask_pspec)),
      out_specs=(
          specs.x_recv_pspec,
          (specs.w_recv_pspec, specs.dens_pspec, specs.gate_pspec, specs.mask_pspec, specs.meta_pspecs),
      ),
      check_vma=check_vma,
  )
  def _dispatch_body(x_local, r_local):
    w_local, sel_local, dens_local, mask_local = r_local
    emb = x_local.shape[-1]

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
      # Known wide-EP GPU follow-up: routing weights currently ride in a separate
      # rank-1 f32 ragged_all_to_all so combine stays weight-free; fusing or
      # eliminating this extra collective is deferred to Phase 2.
      w_buf = jnp.zeros_like(w_sorted, shape=(buffer_size,))
      w_recv = jax.lax.ragged_all_to_all(w_sorted, w_buf, *params, axis_name=ep_axis)
    else:
      ggs = gs[None, :]
      ash = jnp.sum(gs)[None, None].astype(jnp.int32)
      kept = ash[0, 0]
      if zero_init_dispatch:
        x_recv = jnp.where(
            (jnp.arange(buffer_size) < kept)[:, None],
            x_sorted,
            jnp.zeros((), x_sorted.dtype),
        )
      else:
        x_recv = x_sorted
      w_recv = jnp.where(jnp.arange(buffer_size) < kept, w_sorted, jnp.float32(0.0))

    meta = RaggedA2AMeta(
        sort_indices=sort_idx[None],
        all_shards_group_sizes=ash[None],
        global_group_sizes=ggs[None],
    )
    route_ag = (w_recv[None], dens_local, sel_local, mask_local, meta)
    return x_recv[None], route_ag

  with jax.named_scope("batch_split_ep_dispatch"):
    x_recv, route_ag = _dispatch_body(moe_inputs, (w_in, sel_in, dens_in, mask_in))
  return x_recv, None, route_ag


def dispatch_bwd(  # pylint: disable=too-many-positional-arguments
    m,
    moe_inputs: jax.Array,
    route_in: tuple,
    g_x_recv: jax.Array,
    g_route_ag_diff: tuple,
    route_ag: tuple,
) -> tuple[jax.Array, tuple]:
  """Explicit linear backward of `dispatch` using closed-form reversed all-to-all params."""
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
      g_xs_buf = jnp.zeros_like(g_x_buf_in, shape=(n_slots, emb))
      g_ws_buf = jnp.zeros_like(g_w_buf_in, shape=(n_slots,), dtype=jnp.float32)
      shard_id = jax.lax.axis_index(ep_axis)
      params = m.get_all_to_all_params(
          ash,
          shard_id,
          num_ep,
          ragged_buffer_factor=rbf,
          buffer_size=buffer_size,
          is_dispatch=False,
      )
      g_xs = _ragged_wire_a2a(
          g_x_buf_in,
          g_xs_buf,
          params,
          ep_axis,
          bwd_method=bwd_method,
          is_bwd=True,
      )
      g_ws = jax.lax.ragged_all_to_all(g_w_buf_in, g_ws_buf, *params, axis_name=ep_axis)
    else:
      kept = ash[0, 0]
      g_xs = jnp.where(
          (jnp.arange(buffer_size) < kept)[:, None],
          g_x_buf_in,
          jnp.zeros((), g_x_buf_in.dtype),
      )
      g_ws = jnp.where(jnp.arange(buffer_size) < kept, g_w_buf_in, jnp.float32(0.0))

    g_x = sort_activations.unsort_and_sum(g_xs, sort_idx, k).reshape(b_local, s_local, emb).astype(x_dtype)
    g_w = jnp.zeros_like(g_ws).at[sort_idx].set(g_ws).reshape(b_local, s_local, k).astype(w_dtype)
    return g_x, g_w

  with jax.named_scope("batch_split_ep_dispatch_bwd"):
    g_x, g_w = _dispatch_bwd_body(g_x_recv, g_w_recv, meta)
  g_route_in_diff = (g_w, g_dens) if has_dens else (g_w,)
  return g_x, g_route_in_diff


def combine(m, y_recv: jax.Array, moe_inputs_ref: jax.Array, route_ag: tuple) -> jax.Array:
  """Returns expert outputs to source shards via ragged all-to-all and sums each token's top-k rows.

  In ragged batch-split mode, the forward combine wire carries the weighted expert output `w * h`
  (unlike the non-batch-split path, which carries unweighted `h`), so static `fixed,<bound>` scales
  apply to `w * h`.
  """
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
  fwd_method = getattr(m.config, "moe_quantize_combine_fwd_method", "")
  bwd_method = getattr(m.config, "moe_quantize_combine_bwd_method", "")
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
      out_buf = jnp.zeros_like(y_buf, shape=(n_slots, emb_out))
      shard_id = jax.lax.axis_index(ep_axis)
      params = m.get_all_to_all_params(
          ash,
          shard_id,
          num_ep,
          ragged_buffer_factor=rbf,
          buffer_size=buffer_size,
          is_dispatch=False,
      )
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

    # Known GPU follow-up: unsort_and_sum runs an extra argsort; Phase 2 targets
    # fused GPU unpermute or direct O(N*K) inverse scatter.
    return sort_activations.unsort_and_sum(y_back, sort_idx, k).reshape(b_local, s_local, emb_out)

  with jax.named_scope("batch_split_ep_combine"):
    return _combine_body(y_recv, meta)


def combine_bwd(m, g_out: jax.Array, moe_inputs_ref: jax.Array, route_ag: tuple) -> jax.Array:
  """Explicit linear backward of `combine` using closed-form forward dispatch routing params.

  In ragged batch-split mode, the combine backward wire carries the unweighted output cotangent `g_out`
  (unlike the non-batch-split path, which carries `w * g_out`), so static `fixed,<bound>` scales
  apply to `g_out`.
  """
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

  @functools.partial(
      jax.shard_map,
      mesh=m.mesh,
      in_specs=(specs.output_pspec, specs.meta_pspecs),
      out_specs=specs.y_recv_pspec,
      check_vma=check_vma,
  )
  def _combine_bwd_body(g_local, meta_local):
    emb_out = g_local.shape[-1]
    sort_idx = meta_local.sort_indices[0]
    ash = meta_local.all_shards_group_sizes[0]
    g_s = sort_activations.gather_topk_rows(g_local.reshape(-1, emb_out), sort_idx, k)

    if num_ep > 1:
      g_buf = jnp.zeros_like(g_s, shape=(buffer_size, emb_out))
      shard_id = jax.lax.axis_index(ep_axis)
      params = m.get_all_to_all_params(
          ash,
          shard_id,
          num_ep,
          ragged_buffer_factor=rbf,
          buffer_size=buffer_size,
          is_dispatch=True,
      )
      g_y_recv = _ragged_wire_a2a(
          g_s,
          g_buf,
          params,
          ep_axis,
          bwd_method=bwd_method,
          is_bwd=True,
      )
    else:
      kept = ash[0, 0]
      g_y_recv = jnp.where((jnp.arange(buffer_size) < kept)[:, None], g_s, jnp.zeros((), g_s.dtype))

    return g_y_recv[None]

  with jax.named_scope("batch_split_ep_combine_bwd"):
    return _combine_bwd_body(g_out, meta)
