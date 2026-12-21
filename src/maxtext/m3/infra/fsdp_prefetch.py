# Copyright 2026 Google LLC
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

"""Double-buffered FSDP weight-prefetch scan pipeline and runner for m3 layers.

Streams `minimal_offloaded` / offloaded `custom` residuals and `decoder_layer_input='offload'` via `pinned_host`
stacks (`y(k-1)` overlaps `bwd(k)`; offloaded activation stacks are synchronous and ~3.34x slower on TPU7x than
unprefetched `minimal_offloaded`, so prefer `remat_policy='full'` + `decoder_layer_input='device'` for throughput).
"""

import collections
from collections.abc import Callable
import dataclasses
import functools
import math
from typing import Any

from flax import nnx
import jax
from jax import checkpoint_policies as cp
from jax.experimental.layout import Layout, with_layout_constraint
import jax.numpy as jnp
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec as P

from maxtext.layers import fsdp_prefetch_common as common
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.infra import scan as m3_scan
from maxtext.utils import max_logging
from maxtext.utils import sharding

__all__ = ["FsdpPrefetchRunner", "apply_fsdp_prefetch", "maybe_apply_fsdp_prefetch", "run_prefetch_pipeline"]

_TRAIN_MODE = "train"


def _has_multi_trip_loop(length: int) -> bool:
  """Returns True when the `unroll=2` middle scan executes >= 2 iterations (`length >= 6`)."""
  return length > 2 and (length - 2) // 2 >= 2


def _mesh_is_explicit(mesh: Any) -> bool:
  """Returns whether `mesh` uses Explicit axes, raising on mixed Explicit/Auto axes."""
  axis_types = tuple(getattr(mesh, "axis_types", ()))
  explicit = sum(1 for t in axis_types if t == AxisType.Explicit)
  if 0 < explicit < len(axis_types):
    raise ValueError(f"Mesh mixes explicit and non-explicit axis types ({axis_types}), which m3 does not support.")
  return explicit > 0


def _sharding_axes_of_pytree(pytree: Any) -> frozenset[str]:
  """Returns mesh axis names present in any array leaf PartitionSpec of `pytree`."""
  axes: set[str] = set()
  for leaf in jax.tree_util.tree_leaves(pytree):
    if isinstance(leaf, jax.Array):
      spec = getattr(getattr(jax.typeof(leaf), "sharding", None) or getattr(leaf, "sharding", None), "spec", None)
      if isinstance(spec, P):
        for entry in spec.partitions:
          axes.update((entry,) if isinstance(entry, str) else (entry if isinstance(entry, tuple) else ()))
  return frozenset(axes)


def _uses_sparse_core_gather(
    stacked: Any, layer_sharding: Any, mesh: Any, sparse_core_id: int | None, dcn_axes: Any
) -> bool:
  """Whether a per-layer parameter's FSDP gather runs inside a SparseCore `compute_on` region."""
  if sparse_core_id is None or sparse_core_id < 0 or getattr(stacked, "ndim", 0) - 1 < 2:
    return False
  if layer_sharding is None or layer_sharding.spec is None:
    return True
  shape = getattr(stacked, "shape", ())
  for i, entry in enumerate(layer_sharding.spec):
    entry_axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
    sharded = tuple(a for a in entry_axes if mesh.shape.get(a, 1) > 1)
    if ax := sharding.fsdp_axes_for_dim(sharded):
      if i + 1 < len(shape) and shape[i + 1] // math.prod(mesh.shape[a] for a in sharded) < 2:
        return False
      if dcn_axes and (frozenset(ax) & dcn_axes):
        return False
  return True


def _merge_offload_residual_layout(
    raw_layout: common.ResidualLayout,
    dev_layout: common.ResidualLayout,
    raw_origins: tuple[Any, ...] | None = None,
    dev_origins: tuple[Any, ...] | None = None,
) -> common.ResidualLayout:
  """Attaches `raw_layout.saved_offload_mask` in `dev_layout` order, failing closed on schema or order drift."""
  n_dev, n_raw = len(dev_layout.saved_avals), len(raw_layout.saved_avals)
  if n_dev != n_raw or n_dev != len(raw_layout.saved_offload_mask):
    raise ValueError(f"Device-only remat rewrite changed saved residual leaf count ({n_dev} vs {n_raw}).")
  if raw_origins is None and dev_origins is None:
    pairs = zip(raw_layout.saved_avals, raw_layout.saved_offload_mask, dev_layout.saved_avals, strict=True)
  else:
    if raw_origins is None or dev_origins is None or len(raw_origins) != n_raw or len(dev_origins) != n_dev:
      raise ValueError("Residual producer origins must match saved residual leaf counts.")
    if (
        any(k is None for k in raw_origins)
        or len(set(raw_origins)) != n_raw
        or len(set(dev_origins)) != n_dev
        or set(raw_origins) != set(dev_origins)
    ):
      raise ValueError("Device-only remat rewrite changed saved residual producer correspondence.")
    raw_entries = dict(
        zip(raw_origins, zip(raw_layout.saved_avals, raw_layout.saved_offload_mask, strict=True), strict=True)
    )
    pairs = ((*raw_entries[dk], da) for dk, da in zip(dev_origins, dev_layout.saved_avals, strict=True))
  aligned_mask = []
  for i, (ra, is_off, da) in enumerate(pairs):
    if (ra.shape, ra.dtype) != (da.shape, da.dtype):
      raise ValueError(
          f"Device-only remat rewrite changed saved residual leaf {i} ({ra.shape}/{ra.dtype} vs {da.shape}/{da.dtype})."
      )
    aligned_mask.append(is_off)
  return dev_layout._replace(saved_offload_mask=tuple(aligned_mask))


_PrefetchCtx = collections.namedtuple(
    "_PrefetchCtx",
    "mesh explicit extra_batch_axes leaf_scan_axes layer_specs params_treedef rest_treedef "
    "has_rest kw_treedef kw_is_array static_kw_leaves diff_kw_mask remat_policy "
    "defer_grad_reduce_scatter offload_layer_inputs sparse_core_id layout_cache",
)


def _prefetch_setup(graphdef, params_leaves, rest_leaves, dyn_kw_leaves, ctx: _PrefetchCtx):
  """Builds per-layer gather, reduce-scatter, forward, and backward callables."""
  moved = [
      jnp.moveaxis(p, ax, 0) if ax != 0 and getattr(p, "ndim", 0) > ax else p
      for p, ax in zip(params_leaves, ctx.leaf_scan_axes, strict=True)
  ]
  params = jax.tree_util.tree_unflatten(ctx.params_treedef, moved)
  rest = jax.tree_util.tree_unflatten(ctx.rest_treedef, rest_leaves)
  layer_shardings = [NamedSharding(ctx.mesh, s) if s is not None else None for s in ctx.layer_specs]
  batch_axes, dcn_axes, consts = ctx.extra_batch_axes, common.dcn_mesh_axes(ctx.mesh), tuple(dyn_kw_leaves)
  pin_layout_flags = [
      s is not None
      and common.needs_minor_dim_layout_pin(p, s, ctx.mesh)
      and not _uses_sparse_core_gather(p, s, ctx.mesh, ctx.sparse_core_id, dcn_axes)
      for p, s in zip(moved, layer_shardings, strict=True)
  ]
  diff_consts, nondiff_consts = common.split_diff_consts(consts, ctx.diff_kw_mask)

  def gather_fn(layer_params):
    leaves, treedef = jax.tree_util.tree_flatten(layer_params)
    out = []
    for x, src_sharding, pin in zip(leaves, layer_shardings, pin_layout_flags, strict=True):
      if src_sharding is not None:
        if not ctx.explicit:
          x = jax.lax.with_sharding_constraint(x, src_sharding)
        gathered_spec = sharding.remove_fsdp_from_partition_spec(src_sharding.spec)
        reduced = ctx.explicit and ctx.mesh.shape.get("tensor_sequence", 1) == 1
        ag_kw = {
            "reduced": reduced,
            "sparse_core_id": ctx.sparse_core_id,
            "dcn_axes": dcn_axes,
            "candidate_batch_axes": batch_axes,
        }
        gathered = common.explicit_fsdp_all_gather(x, ctx.mesh, src_sharding.spec, gathered_spec, **ag_kw)
        if gathered is not None:
          x = gathered
        elif ctx.explicit:
          x = jax.sharding.reshard(x, NamedSharding(ctx.mesh, gathered_spec))
        else:
          x = jax.lax.with_sharding_constraint(x, NamedSharding(ctx.mesh, gathered_spec))
        if pin:
          x = with_layout_constraint(x, Layout(tuple(range(x.ndim))))
      out.append(x)
    return jax.tree_util.tree_unflatten(treedef, out)

  def layer_pure(carry_in, layer_weights, layer_rest, layer_consts):
    it_dyn, it_sta = iter(layer_consts), iter(ctx.static_kw_leaves)
    call_kw = jax.tree_util.tree_unflatten(
        ctx.kw_treedef, [next(it_dyn) if is_arr else next(it_sta) for is_arr in ctx.kw_is_array]
    )
    layer = nnx.merge(graphdef, layer_weights, layer_rest) if ctx.has_rest else nnx.merge(graphdef, layer_weights)
    if isinstance(layer, m3_scan.ScannedLayers):
      carry_out = super(m3_scan.ScannedLayers, layer).__call__(carry_in, **call_kw)
    else:
      carry_out = layer(carry_in, **call_kw)
    _, _, new_rest = nnx.split(layer, nnx.Param, ...)
    if jax.tree_util.tree_structure(new_rest) != ctx.rest_treedef:
      raise ValueError(
          "ScannedLayers with prefetch_fsdp_weights=True cannot create new non-Param state "
          "variables inside __call__ (for example via self.sow); initialize state in __init__."
      )
    return carry_out, new_rest

  def rs_one(g, src_sharding):
    if src_sharding is None:
      return g
    gathered_spec = sharding.remove_fsdp_from_partition_spec(src_sharding.spec)
    out = common.explicit_fsdp_reduce_scatter(
        g,
        ctx.mesh,
        src_sharding.spec,
        gathered_spec,
        sparse_core_id=ctx.sparse_core_id,
        dcn_axes=dcn_axes,
        candidate_batch_axes=batch_axes,
    )
    if out is not None:
      return out
    return jax.sharding.reshard(g, src_sharding) if ctx.explicit else jax.lax.with_sharding_constraint(g, src_sharding)

  tag_cache: dict[str, list[bool]] = {}

  def tag_flags(leaves):
    if "flags" not in tag_cache:
      flags = []
      for g, s in zip(leaves, layer_shardings, strict=True):
        scatter = None if s is None else common.fsdp_scatter_dim(g.ndim, ctx.mesh, s.spec)
        eligible = (
            scatter is not None
            and s is not None
            and common.is_unreduced_over(g, common.expected_unreduced_axes(ctx.mesh, s.spec, scatter[1], batch_axes))
        )
        flags.append(bool(ctx.defer_grad_reduce_scatter and eligible))
      tag_cache["flags"] = flags
    return tag_cache["flags"]

  def rs_fn(layer_grads, which="all"):
    leaves, treedef = jax.tree_util.tree_flatten(layer_grads)
    out = [
        rs_one(g, s) if which == "all" or (which == "tagged") == tag else g
        for g, s, tag in zip(leaves, layer_shardings, tag_flags(leaves), strict=True)
    ]
    return jax.tree_util.tree_unflatten(treedef, out)

  raw_remat_layer = jax.checkpoint(layer_pure, policy=ctx.remat_policy, prevent_cse=False)
  dev_remat_layer = jax.checkpoint(layer_pure, policy=m3_core_remat.scan_safe_policy(ctx.remat_policy), prevent_cse=False)

  def layout_fn(carry_in, w, layer_rest):
    w_sh = tuple((jax.typeof(p).shape, jax.typeof(p).dtype) for p in jax.tree_util.tree_leaves(w))
    c_sh = tuple((jax.typeof(c).shape, jax.typeof(c).dtype) for c in consts)
    key = (id(graphdef), ctx.params_treedef, ctx.rest_treedef, ctx.kw_treedef, ctx.diff_kw_mask, w_sh, c_sh)

    def _build():
      raw_layout = common.vjp_residual_layout(
          raw_remat_layer, carry_in, w, layer_rest, consts, diff_kw_mask=ctx.diff_kw_mask, has_aux=True
      )
      if any(raw_layout.saved_offload_mask):
        dev_layout = common.vjp_residual_layout(
            dev_remat_layer, carry_in, w, layer_rest, consts, diff_kw_mask=ctx.diff_kw_mask, has_aux=True
        )
        return _merge_offload_residual_layout(raw_layout, dev_layout, raw_layout.saved_origins, dev_layout.saved_origins)
      return raw_layout

    return ctx.layout_cache(key, _build)

  def fwd_layer(carry_in, w, layer_rest, layout):
    if not layout.saved_avals:
      carry_out, new_rest = layer_pure(carry_in, w, layer_rest, consts)
      return carry_out, new_rest, ()
    active_remat = dev_remat_layer if any(layout.saved_offload_mask) else raw_remat_layer
    carry_out, vjp_fn, new_rest = jax.vjp(
        lambda c_, w_, dc_: active_remat(
            c_, w_, layer_rest, common.merge_diff_consts(dc_, nondiff_consts, ctx.diff_kw_mask)
        ),
        carry_in,
        w,
        diff_consts,
        has_aux=True,
    )
    return carry_out, new_rest, common.split_residuals(vjp_fn, layout)

  def bwd_layer(carry_in, w, layer_rest, g_y, saved, layout):
    return common.rebuild_vjp(layout, saved, carry_in, w, layer_rest, consts)(g_y)

  return params, rest, gather_fn, rs_fn, tag_flags, layout_fn, fwd_layer, bwd_layer


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 5, 6))
def _custom_vjp_prefetch_pipeline(graphdef, carry_in, params_leaves, rest_leaves, dyn_kw_leaves, length, ctx):
  """Runs `length >= 2` layers with double-buffered forward & backward weight prefetch."""
  return _custom_vjp_prefetch_pipeline_fwd(graphdef, carry_in, params_leaves, rest_leaves, dyn_kw_leaves, length, ctx)[0]


def _custom_vjp_prefetch_pipeline_fwd(graphdef, carry_in, params_leaves, rest_leaves, dyn_kw_leaves, length, ctx):
  """Forward double-buffered prefetch pass across layers `0 .. length - 1`."""
  params, rest, gather_fn, _, _, layout_fn, fwd_layer, _ = _prefetch_setup(
      graphdef, params_leaves, rest_leaves, dyn_kw_leaves, ctx
  )
  w_0 = gather_fn(common.slice_at(params, 0))
  layout = layout_fn(carry_in, w_0, common.slice_at(rest, 0))
  w_curr = gather_fn(common.slice_at(params, 1))
  y, new_rest_0, saved_0 = fwd_layer(carry_in, w_0, common.slice_at(rest, 0), layout)
  ordered = _has_multi_trip_loop(length)
  offload_mask = layout.saved_offload_mask
  offload_saved = ordered and any(offload_mask)
  ys_mid, saved_mid, saved_host_bufs, rest_mid = None, None, None, None
  if length > 2:
    offload_mid = ctx.offload_layer_inputs and ordered

    def body(carry, xs):
      y_k, w_k, ys_buf, s_bufs = carry
      rest_k, next_idx = xs
      params_next = common.slice_at(params, next_idx)
      if ordered:
        y_k, params_next = jax.lax.optimization_barrier((y_k, params_next))
      w_next = gather_fn(params_next)
      y_out, new_rest_k, saved_k = fwd_layer(y_k, w_k, rest_k, layout)
      rest_out = new_rest_k if ctx.has_rest else None
      if offload_saved:
        new_s_bufs, dev_saved_k = [], []
        for s_leaf, buf, is_off in zip(saved_k, s_bufs, offload_mask, strict=True):
          if is_off:
            new_s_bufs.append(common.host_stack_write(buf, s_leaf, next_idx - 2))
            dev_saved_k.append(None)
          else:
            new_s_bufs.append(None)
            dev_saved_k.append(s_leaf)
        s_bufs, saved_out = tuple(new_s_bufs), tuple(dev_saved_k)
      else:
        saved_out = saved_k
      if offload_mid:
        ys_buf = common.host_stack_write(ys_buf, y_k, next_idx - 2)
        return (y_out, w_next, ys_buf, s_bufs), (None, saved_out, rest_out)
      return (y_out, w_next, ys_buf, s_bufs), (y_k, saved_out, rest_out)

    ys_buf = common.host_stack_buffer(y, length - 2) if offload_mid else None
    s_bufs_init = (
        tuple(common.host_stack_buffer(s, length - 2) if f else None for s, f in zip(saved_0, offload_mask, strict=True))
        if offload_saved
        else None
    )
    (y, w_curr, ys_buf, saved_host_bufs), (ys_mid, saved_mid, rest_mid) = jax.lax.scan(
        body,
        (y, w_curr, ys_buf, s_bufs_init),
        (common.slice_range(rest, 1, length - 1), jnp.arange(2, length, dtype=jnp.int32)),
        unroll=2,
    )
    if offload_mid:
      ys_mid = ys_buf
  y_last_in = y
  final_y, new_rest_last, saved_last = fwd_layer(y_last_in, w_curr, common.slice_at(rest, length - 1), layout)
  if offload_saved:
    saved_0, saved_last = (
        tuple(common.with_memory_kind(s, "pinned_host") if f else s for s, f in zip(sv, offload_mask, strict=True))
        for sv in (saved_0, saved_last)
    )
    saved_mid = (saved_mid, saved_host_bufs)
  if ctx.has_rest:
    if length > 2:
      new_rest_full = jax.tree.map(
          lambda r0, rm, rl: jnp.concatenate([r0[None], rm, rl[None]], axis=0), new_rest_0, rest_mid, new_rest_last
      )
    else:
      new_rest_full = jax.tree.map(lambda r0, rl: jnp.stack([r0, rl], axis=0), new_rest_0, new_rest_last)
  else:
    new_rest_full = rest
  res = (carry_in, ys_mid, y_last_in, (saved_0, saved_mid, saved_last), params_leaves, rest_leaves, dyn_kw_leaves)
  return (final_y, new_rest_full), res


def _custom_vjp_prefetch_pipeline_bwd(graphdef, length, ctx, res, g_out):
  """Backward double-buffered prefetch + reduce-scatter pass."""
  carry_in, ys_mid, y_last_in, saved, params_leaves, rest_leaves, dyn_kw_leaves = res
  saved_0, saved_mid, saved_last = saved
  g, _ = g_out
  params, rest, gather_fn, rs_fn, tag_flags, layout_fn, _, layer_vjp_fn = _prefetch_setup(
      graphdef, params_leaves, rest_leaves, dyn_kw_leaves, ctx
  )
  last = length - 1
  ordered = _has_multi_trip_loop(length)
  offload_mid = ctx.offload_layer_inputs and ordered
  params_last, params_prev_init = common.slice_at(params, last), common.slice_at(params, last - 1)
  if offload_mid:
    y_prev_idx_init = jnp.asarray(last - 2, jnp.int32)
    g, params_last, params_prev_init, y_prev_idx_init = jax.lax.optimization_barrier(
        (g, params_last, params_prev_init, y_prev_idx_init)
    )
  else:
    y_prev_idx_init = None
    g, params_last, params_prev_init = jax.lax.optimization_barrier((g, params_last, params_prev_init))
  w_last = gather_fn(params_last)
  layout = layout_fn(y_last_in, w_last, common.slice_at(rest, last))
  offload_mask = layout.saved_offload_mask
  offload_saved = ordered and any(offload_mask)
  if offload_saved:
    saved_mid, saved_host_bufs = saved_mid
    saved_last = tuple(
        common.with_memory_kind(s, "device") if is_off else s for s, is_off in zip(saved_last, offload_mask, strict=True)
    )
  else:
    saved_host_bufs = None
  w_prev = gather_fn(params_prev_init)
  # Prefetch layer (L-2)'s offloaded input concurrently with bwd(L-1) so PCIe H2D completes before bwd(L-2).
  y_prev_init = common.host_stack_read(ys_mid, y_prev_idx_init) if offload_mid else None
  g, dw, d_kw = layer_vjp_fn(y_last_in, w_last, common.slice_at(rest, last), g, saved_last, layout)

  def write(d_acc, dw_tree, idx, which):
    acc_leaves, treedef = jax.tree_util.tree_flatten(d_acc)
    d_leaves = jax.tree_util.tree_leaves(dw_tree)
    flags = tag_flags(d_leaves) if which != "all" else [None] * len(d_leaves)
    out = [
        jax.lax.dynamic_update_index_in_dim(a, d.astype(a.dtype), idx, axis=0)
        if which == "all" or (which == "tagged") == f
        else a
        for a, d, f in zip(acc_leaves, d_leaves, flags, strict=True)
    ]
    return jax.tree_util.tree_unflatten(treedef, out)

  def deferred(dw_tree):
    leaves, treedef = jax.tree_util.tree_flatten(dw_tree)
    return jax.tree_util.tree_unflatten(
        treedef, [x if f else jnp.zeros((0,), x.dtype) for x, f in zip(leaves, tag_flags(leaves), strict=True)]
    )

  d_params = write(jax.tree.map(jnp.zeros_like, params), rs_fn(dw, "untagged"), last, "untagged")
  pending = deferred(dw)
  if length > 2:

    def body(carry, xs):
      g_k, w_k, y_carry, d_acc, pending_rs, d_kw_acc = carry
      y_k, saved_k, rest_k, k_idx = xs
      if offload_mid:
        y_k = y_carry
      if offload_saved and saved_host_bufs is not None:
        saved_k = tuple(
            common.host_stack_read(buf, k_idx - 1) if is_off else s_leaf
            for s_leaf, buf, is_off in zip(saved_k, saved_host_bufs, offload_mask, strict=True)
        )
      params_prev = common.slice_at(params, k_idx - 1)
      if ordered:
        g_k, y_k, saved_k, params_prev, k_idx = jax.lax.optimization_barrier((g_k, y_k, saved_k, params_prev, k_idx))
      # Overlap H2D prefetch of layer (k-1)'s offloaded input with bwd(k); on k=1 `maximum(k-2, 0)` is discarded.
      y_km1 = common.host_stack_read(ys_mid, jnp.maximum(k_idx - 2, 0)) if offload_mid else None
      d_acc = write(d_acc, rs_fn(pending_rs, "tagged"), k_idx + 1, "tagged")
      w_km1 = gather_fn(params_prev)
      g_km1, dw_k, d_kw_k = layer_vjp_fn(y_k, w_k, rest_k, g_k, saved_k, layout)
      dw_k = rs_fn(dw_k, "untagged")
      d_kw_acc = tuple(acc + dk for acc, dk in zip(d_kw_acc, d_kw_k, strict=True))
      if ordered:
        g_km1, dw_k, d_kw_acc = jax.lax.optimization_barrier((g_km1, dw_k, d_kw_acc))
      return (g_km1, w_km1, y_km1, write(d_acc, dw_k, k_idx, "untagged"), deferred(dw_k), d_kw_acc), None

    ys_xs = jnp.zeros((length - 2, 0), jnp.int8) if offload_mid else ys_mid
    ks = jnp.arange(1, length - 1, dtype=jnp.int32)
    (g, w_prev, _, d_params, pending, d_kw), _ = jax.lax.scan(
        body,
        (g, w_prev, y_prev_init, d_params, pending, d_kw),
        (ys_xs, saved_mid, common.slice_range(rest, 1, length - 1), ks),
        reverse=True,
        unroll=2,
    )
  d_params = write(d_params, rs_fn(pending, "tagged"), 1, "tagged")
  if offload_saved:
    saved_0 = tuple(
        common.with_memory_kind(s, "device") if is_off else s for s, is_off in zip(saved_0, offload_mask, strict=True)
    )
  g, dw0, d_kw0 = layer_vjp_fn(carry_in, w_prev, common.slice_at(rest, 0), g, saved_0, layout)
  d_kw = tuple(acc + dk for acc, dk in zip(d_kw, d_kw0, strict=True))
  d_params = write(d_params, rs_fn(dw0), 0, "all")
  params_bar = tuple(
      jnp.moveaxis(dp, 0, ax) if ax != 0 and getattr(dp, "ndim", 0) > ax else dp
      for dp, ax in zip(jax.tree_util.tree_leaves(d_params), ctx.leaf_scan_axes, strict=True)
  )
  zeros_nondiff = tuple(
      jnp.zeros(x.shape, jax.dtypes.float0)
      for x, is_diff in zip(dyn_kw_leaves, ctx.diff_kw_mask, strict=True)
      if not is_diff
  )
  return g, params_bar, None, common.merge_diff_consts(d_kw, zeros_nondiff, ctx.diff_kw_mask)


_custom_vjp_prefetch_pipeline.defvjp(_custom_vjp_prefetch_pipeline_fwd, _custom_vjp_prefetch_pipeline_bwd)


def run_prefetch_pipeline(
    graphdef: Any,
    params_leaves: tuple[Any, ...],
    params_treedef: Any,
    carry: Any,
    length: int,
    *,
    mesh: Any,
    layer_specs: tuple[P | None, ...],
    leaf_scan_axes: tuple[int, ...],
    remat_policy: Callable[..., Any] = cp.nothing_saveable,
    rest_leaves: tuple[Any, ...] = (),
    rest_treedef: Any = None,
    dyn_kw_leaves: tuple[Any, ...] = (),
    kw_treedef: Any = None,
    kw_is_array: tuple[bool, ...] = (),
    static_kw_leaves: tuple[Any, ...] = (),
    defer_grad_reduce_scatter: bool = False,
    offload_layer_inputs: bool = False,
    sparse_core_id: int | None = None,
    enable_overlap_transform: bool = True,
    return_rest: bool = False,
) -> Any:
  """Executes `length >= 2` stacked layers with double-buffered FSDP weight prefetch."""
  if length < 2:
    raise ValueError(f"run_prefetch_pipeline requires length >= 2, got {length}")
  if len(layer_specs) != len(params_leaves):
    raise ValueError(f"Expected layer_specs length ({len(layer_specs)}) to match params_leaves ({len(params_leaves)}).")
  if len(params_leaves) != len(leaf_scan_axes) or any(
      ax < 0 or getattr(p, "ndim", 0) <= ax or p.shape[ax] != length
      for p, ax in zip(params_leaves, leaf_scan_axes, strict=True)
  ):
    raise ValueError(f"Expected stacked leaves to match length={length} along leaf_scan_axes.")
  if defer_grad_reduce_scatter and mesh.shape.get("tensor_sequence", 1) > 1:
    raise ValueError(
        "prefetch_fsdp_defer_grad_reduce_scatter=True is not supported when mesh axis 'tensor_sequence' > 1."
    )
  if enable_overlap_transform:
    common.register_overlap_transform(mesh)
  explicit = _mesh_is_explicit(mesh)
  active_axes = _sharding_axes_of_pytree((carry, dyn_kw_leaves))
  batch_axes = tuple(a for a in common.DEFAULT_BATCH_AXES if a in active_axes and mesh.shape.get(a, 1) > 1)
  diff_kw_mask = tuple(jax.dtypes.issubdtype(jax.typeof(x).dtype, jnp.inexact) for x in dyn_kw_leaves)
  layout_box: dict[Any, common.ResidualLayout] = {}
  # Layer inputs live in `(carry_in, ys_mid, y_last_in)` (on device or streamed via host stack); keep
  # `decoder_layer_input` on device inside per-layer checkpointing so raw/dev layouts match without double offloads.
  eff_remat_policy = common.keep_layer_inputs_on_device(remat_policy)

  def cache_fn(k, build):
    return layout_box[k] if k in layout_box else layout_box.setdefault(k, build())

  rest_td = jax.tree_util.tree_structure(nnx.State({})) if rest_treedef is None else rest_treedef
  kw_td = jax.tree_util.tree_structure({}) if kw_treedef is None else kw_treedef
  base_ctx = (mesh, explicit, batch_axes, leaf_scan_axes, layer_specs, params_treedef, rest_td, bool(rest_leaves))
  ctx = _PrefetchCtx(
      *base_ctx,
      kw_td,
      kw_is_array,
      static_kw_leaves,
      diff_kw_mask,
      eff_remat_policy,
      defer_grad_reduce_scatter,
      offload_layer_inputs,
      sparse_core_id,
      cache_fn,
  )
  with jax.named_scope("fsdp_prefetch"):
    out = _custom_vjp_prefetch_pipeline(graphdef, carry, params_leaves, rest_leaves, dyn_kw_leaves, length, ctx)
  return out if return_rest else out[0]


def _resolve_mesh(explicit_mesh: Any, params: Any) -> Any:
  """Resolves the active mesh from explicit argument, parameter shardings, or ambient abstract mesh."""
  if explicit_mesh is not None and not getattr(explicit_mesh, "empty", False):
    return explicit_mesh
  for leaf in jax.tree_util.tree_leaves(params):
    s = getattr(jax.typeof(leaf), "sharding", None) or getattr(leaf, "sharding", None)
    m = getattr(s, "mesh", None)
    if m is not None and not getattr(m, "empty", False):
      return m
  ambient = jax.sharding.get_abstract_mesh()
  return None if ambient.empty else ambient


def _extract_layer_specs(params: Any, param_scan_axis: int, mesh: Any, explicit: bool) -> tuple[P | None, ...]:
  """Extracts each parameter leaf's per-layer mesh PartitionSpec (with scan axis removed)."""
  specs: list[P | None] = []

  def _visit(var):
    raw = var.get_value()
    ax = min(param_scan_axis, raw.ndim - 1) if raw.ndim >= 1 else 0
    raw_spec, from_sharding = None, False
    if explicit:
      s = getattr(jax.typeof(raw), "sharding", None) or getattr(raw, "sharding", None)
      if isinstance(s, NamedSharding) and s.spec is not None:
        raw_spec, from_sharding = s.spec, True
    if raw_spec is None:
      meta_spec = var.get_metadata().get("out_sharding")
      if isinstance(meta_spec, P):
        raw_spec = meta_spec
    spec: P | None = None
    if raw_spec is not None:
      entries = list(raw_spec) + [None] * max(0, raw.ndim - len(raw_spec))
      if raw.ndim >= 1:
        del entries[ax]
      spec = (
          P(*entries)
          if from_sharding
          else m3_sharding.project_spec_to_mesh(P(*entries), mesh, drop_explicit_unit_axes=explicit)
      )
    if spec is not None and not any(
        sharding.fsdp_axes_for_dim(
            tuple(a for a in ((e,) if isinstance(e, str) else (e or ())) if mesh.shape.get(a, 1) > 1)
        )
        for e in spec.partitions
    ):
      spec = None
    specs.append(spec)
    return var

  jax.tree.map(_visit, params, is_leaf=lambda x: isinstance(x, nnx.Variable))
  return tuple(specs)


@dataclasses.dataclass(frozen=True)
class FsdpPrefetchRunner:
  """Static, path-transparent prefetch runner attached to `ScannedLayers.fsdp_prefetch` (non-Param `rest` is non-diff)."""

  defer_grad_reduce_scatter: bool = False
  offload_layer_inputs: bool = False
  sparse_core_id: int | None = None
  enable_overlap_transform: bool = True
  mesh: Any = None

  def __call__(self, scanned: m3_scan.ScannedLayers, carry: Any, **kwargs: Any) -> Any:
    remat_policy = m3_core_remat.policy_callable(getattr(scanned, "remat", None))
    if remat_policy is None:
      raise ValueError(
          "remat_policy='none' is not supported with prefetch_fsdp_weights=True; requires per-layer gradient checkpointing."
      )
    if scanned.num_layers <= 1:
      return scanned._run_regular_scan(carry, **kwargs)  # pylint: disable=protected-access
    graphdef, params, rest = nnx.split(scanned, nnx.Param, ...)
    mesh = _resolve_mesh(self.mesh, params)
    if mesh is None or not common.mesh_uses_fsdp(mesh):
      return scanned._run_regular_scan(carry, **kwargs)  # pylint: disable=protected-access
    explicit = _mesh_is_explicit(mesh)
    sc_id = (
        self.sparse_core_id
        if self.sparse_core_id is not None
        else (common.default_sparse_core_id(mesh) if _has_multi_trip_loop(scanned.num_layers) else None)
    )
    axis = scanned._param_scan_axis  # pylint: disable=protected-access
    layer_specs = _extract_layer_specs(params, axis, mesh, explicit)
    if not any(s is not None for s in layer_specs):
      return scanned._run_regular_scan(carry, **kwargs)  # pylint: disable=protected-access
    stacked_rest = rest
    rest_leaves, rest_treedef = jax.tree_util.tree_flatten(m3_scan.strip_layer_axis(rest, 0))
    params_leaves, params_treedef = jax.tree_util.tree_flatten(m3_scan.strip_layer_axis(params, axis))
    leaf_scan_axes = tuple(
        min(axis, getattr(p, "ndim", 1) - 1) if getattr(p, "ndim", 0) >= 1 else 0 for p in params_leaves
    )
    mro = type(scanned).__mro__
    layer_cls = mro[mro.index(m3_scan.ScannedLayers) + 1]
    kw_all, kw_td = jax.tree_util.tree_flatten(m3_scan.filter_layer_kwargs(layer_cls, kwargs))
    kw_is_array = tuple(isinstance(x, jax.Array) for x in kw_all)
    final_carry, new_rest = run_prefetch_pipeline(
        graphdef,
        tuple(params_leaves),
        params_treedef,
        carry,
        scanned.num_layers,
        mesh=mesh,
        layer_specs=layer_specs,
        leaf_scan_axes=leaf_scan_axes,
        remat_policy=remat_policy,
        rest_leaves=tuple(rest_leaves),
        rest_treedef=rest_treedef,
        dyn_kw_leaves=tuple(x for x, a in zip(kw_all, kw_is_array, strict=True) if a),
        kw_treedef=kw_td,
        kw_is_array=kw_is_array,
        static_kw_leaves=tuple(x for x, a in zip(kw_all, kw_is_array, strict=True) if not a),
        defer_grad_reduce_scatter=self.defer_grad_reduce_scatter,
        offload_layer_inputs=self.offload_layer_inputs,
        sparse_core_id=sc_id,
        enable_overlap_transform=self.enable_overlap_transform,
        return_rest=True,
    )
    if rest_leaves:
      restored_rest = jax.tree.map(
          lambda original, updated: original.replace(updated[...]),
          stacked_rest,
          new_rest,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )
      nnx.update(scanned, restored_rest)
    return final_carry


def apply_fsdp_prefetch(
    model: nnx.Module,
    *,
    defer_grad_reduce_scatter: bool = False,
    offload_layer_inputs: bool = False,
    sparse_core_id: int | None = None,
    enable_overlap_transform: bool = True,
    mesh: Any = None,
) -> nnx.Module:
  """Attaches `FsdpPrefetchRunner` to every `ScannedLayers` (or `nnx.Sequential`) in `model`."""
  runner = FsdpPrefetchRunner(
      defer_grad_reduce_scatter=defer_grad_reduce_scatter,
      offload_layer_inputs=offload_layer_inputs,
      sparse_core_id=sparse_core_id,
      enable_overlap_transform=enable_overlap_transform,
      mesh=mesh,
  )
  matched = 0
  for _, node in nnx.iter_graph(model):
    if isinstance(node, (m3_scan.ScannedLayers, nnx.Sequential)):
      if getattr(node, "_is_pipelined", False):
        raise ValueError("prefetch_fsdp_weights=True is not supported with pipeline parallelism (stage > 1).")
      setattr(node, "fsdp_prefetch", runner)
      matched += 1
  if matched == 0:
    max_logging.warning(f"apply_fsdp_prefetch found 0 ScannedLayers/Sequential containers on {type(model).__name__}.")
  return model


def maybe_apply_fsdp_prefetch(
    model: nnx.Module,
    config: Any,
    *,
    mesh: Any = None,
    model_mode: str = _TRAIN_MODE,
) -> nnx.Module:
  """Applies FSDP weight prefetching when `config.prefetch_fsdp_weights` is enabled for training."""
  if model_mode != _TRAIN_MODE:
    return model
  try:
    enabled = bool(config.prefetch_fsdp_weights)
  except AttributeError:
    return model
  if not enabled:
    return model
  if not config.scan_layers:
    max_logging.warning("prefetch_fsdp_weights=True has no effect with scan_layers=False; requires scan_layers=True.")
    return model
  if config.parameter_memory_host_offload:
    return model
  try:
    using_pp = bool(config.using_pipeline_parallelism)
  except AttributeError:
    using_pp = False
  if using_pp or getattr(config, "ici_pipeline_parallelism", 1) > 1 or getattr(config, "dcn_pipeline_parallelism", 1) > 1:
    raise ValueError("prefetch_fsdp_weights=True is not supported with pipeline parallelism (stage > 1).")
  if config.prefetch_fsdp_fp8_weights:
    raise ValueError("prefetch_fsdp_fp8_weights=True is not supported in m3 FSDP weight prefetch yet.")
  defer_grad = bool(config.prefetch_fsdp_defer_grad_reduce_scatter)
  dli = str(getattr(config.decoder_layer_input, "value", config.decoder_layer_input)).strip().lower()
  if dli not in ("device", "offload", "remat"):
    raise ValueError(f"Unknown decoder_layer_input {config.decoder_layer_input!r}; expected device, offload, or remat.")
  resolved_mesh = mesh if isinstance(mesh, (Mesh, AbstractMesh)) else None
  if defer_grad and resolved_mesh is not None and resolved_mesh.shape.get("tensor_sequence", 1) > 1:
    raise ValueError(
        "prefetch_fsdp_defer_grad_reduce_scatter=True is not supported when mesh axis 'tensor_sequence' > 1."
    )
  return apply_fsdp_prefetch(
      model,
      defer_grad_reduce_scatter=defer_grad,
      offload_layer_inputs=dli == "offload",
      mesh=resolved_mesh,
  )
