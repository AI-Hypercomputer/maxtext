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

"""Double-buffered FSDP weight-prefetch scan pipeline for m3 layers."""

import collections
from collections.abc import Callable
import functools
from typing import Any

from flax import nnx
import jax
from jax import checkpoint_policies as cp
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

from maxtext.layers import fsdp_prefetch_common as common
from maxtext.utils import sharding

__all__ = ["run_prefetch_pipeline"]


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


_PrefetchCtx = collections.namedtuple(
    "_PrefetchCtx",
    "mesh explicit extra_batch_axes leaf_scan_axes layer_specs params_treedef remat_policy layout_cache",
)


def _prefetch_setup(graphdef, params_leaves, ctx: _PrefetchCtx):
  """Builds per-layer gather, reduce-scatter, forward, and backward callables."""
  moved = [
      jnp.moveaxis(p, ax, 0) if ax != 0 and getattr(p, "ndim", 0) > ax else p
      for p, ax in zip(params_leaves, ctx.leaf_scan_axes, strict=True)
  ]
  params = jax.tree_util.tree_unflatten(ctx.params_treedef, moved)
  layer_shardings = [NamedSharding(ctx.mesh, s) if s is not None else None for s in ctx.layer_specs]
  batch_axes, dcn_axes = ctx.extra_batch_axes, common.dcn_mesh_axes(ctx.mesh)

  def gather_fn(layer_params):
    leaves, treedef = jax.tree_util.tree_flatten(layer_params)
    out = []
    for x, src_sharding in zip(leaves, layer_shardings, strict=True):
      if src_sharding is not None:
        if not ctx.explicit:
          x = jax.lax.with_sharding_constraint(x, src_sharding)
        gathered_spec = sharding.remove_fsdp_from_partition_spec(src_sharding.spec)
        reduced = ctx.explicit and ctx.mesh.shape.get("tensor_sequence", 1) == 1
        ag_kw = {"reduced": reduced, "dcn_axes": dcn_axes, "candidate_batch_axes": batch_axes}
        gathered = common.explicit_fsdp_all_gather(x, ctx.mesh, src_sharding.spec, gathered_spec, **ag_kw)
        if gathered is not None:
          x = gathered
        elif ctx.explicit:
          x = jax.sharding.reshard(x, NamedSharding(ctx.mesh, gathered_spec))
        else:
          x = jax.lax.with_sharding_constraint(x, NamedSharding(ctx.mesh, gathered_spec))
      out.append(x)
    return jax.tree_util.tree_unflatten(treedef, out)

  def layer_pure(carry_in, layer_weights, _unused_rest, _unused_consts):
    return nnx.merge(graphdef, layer_weights)(carry_in)

  def rs_one(g, src_sharding):
    if src_sharding is None:
      return g
    gathered_spec = sharding.remove_fsdp_from_partition_spec(src_sharding.spec)
    out = common.explicit_fsdp_reduce_scatter(
        g, ctx.mesh, src_sharding.spec, gathered_spec, dcn_axes=dcn_axes, candidate_batch_axes=batch_axes
    )
    if out is not None:
      return out
    return jax.sharding.reshard(g, src_sharding) if ctx.explicit else jax.lax.with_sharding_constraint(g, src_sharding)

  def rs_fn(layer_grads):
    leaves, treedef = jax.tree_util.tree_flatten(layer_grads)
    return jax.tree_util.tree_unflatten(treedef, [rs_one(g, s) for g, s in zip(leaves, layer_shardings, strict=True)])

  remat_layer = jax.checkpoint(layer_pure, policy=ctx.remat_policy, prevent_cse=False)

  def layout_fn(carry_in, w):
    w_shapes = tuple((jax.typeof(p).shape, jax.typeof(p).dtype) for p in jax.tree_util.tree_leaves(w))
    key = (id(graphdef), ctx.params_treedef, w_shapes)
    return ctx.layout_cache(key, lambda: common.vjp_residual_layout(remat_layer, carry_in, w, (), ()))

  def fwd_layer(carry_in, w, layout):
    if not layout.saved_avals:
      return layer_pure(carry_in, w, (), ()), ()
    carry_out, vjp_fn = jax.vjp(lambda c_, w_: remat_layer(c_, w_, (), ()), carry_in, w)
    return carry_out, common.split_residuals(vjp_fn, layout)

  def bwd_layer(carry_in, w, g_y, saved, layout):
    return common.rebuild_vjp(layout, saved, carry_in, w, (), ())(g_y)

  return params, gather_fn, rs_fn, layout_fn, fwd_layer, bwd_layer


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 3, 4))
def _custom_vjp_prefetch_pipeline(graphdef, carry_in, params_leaves, length, ctx):
  """Runs `length >= 2` layers with double-buffered forward & backward weight prefetch."""
  return _custom_vjp_prefetch_pipeline_fwd(graphdef, carry_in, params_leaves, length, ctx)[0]


def _custom_vjp_prefetch_pipeline_fwd(graphdef, carry_in, params_leaves, length, ctx):
  """Forward double-buffered prefetch pass across layers `0 .. length - 1`."""
  params, gather_fn, _, layout_fn, fwd_layer, _ = _prefetch_setup(graphdef, params_leaves, ctx)
  w_0 = gather_fn(common.slice_at(params, 0))
  layout = layout_fn(carry_in, w_0)
  w_curr = gather_fn(common.slice_at(params, 1))
  y, saved_0 = fwd_layer(carry_in, w_0, layout)
  ordered, ys_mid, saved_mid = length >= 6, None, None
  if length > 2:

    def body(carry, next_idx):
      y_k, w_k = carry
      params_next = common.slice_at(params, next_idx)
      if ordered:
        y_k, params_next = jax.lax.optimization_barrier((y_k, params_next))
      w_next = gather_fn(params_next)
      y_out, saved_k = fwd_layer(y_k, w_k, layout)
      return (y_out, w_next), (y_k, saved_k)

    (y, w_curr), (ys_mid, saved_mid) = jax.lax.scan(body, (y, w_curr), jnp.arange(2, length, dtype=jnp.int32), unroll=2)
  y_last_in = y
  final_y, saved_last = fwd_layer(y_last_in, w_curr, layout)
  return final_y, (carry_in, ys_mid, y_last_in, (saved_0, saved_mid, saved_last), params_leaves)


def _custom_vjp_prefetch_pipeline_bwd(graphdef, length, ctx, res, g_out):
  """Backward double-buffered prefetch + reduce-scatter pass."""
  carry_in, ys_mid, y_last_in, saved, params_leaves = res
  saved_0, saved_mid, saved_last = saved
  params, gather_fn, rs_fn, layout_fn, _, layer_vjp_fn = _prefetch_setup(graphdef, params_leaves, ctx)
  last = length - 1
  params_last, params_prev_init = common.slice_at(params, last), common.slice_at(params, last - 1)
  g, params_last, params_prev_init = jax.lax.optimization_barrier((g_out, params_last, params_prev_init))
  w_last = gather_fn(params_last)
  layout = layout_fn(y_last_in, w_last)
  w_prev = gather_fn(params_prev_init)
  g, dw = layer_vjp_fn(y_last_in, w_last, g, saved_last, layout)
  ordered = length >= 6

  def write(d_acc, dw_tree, idx):
    return jax.tree.map(lambda a, d: jax.lax.dynamic_update_index_in_dim(a, d.astype(a.dtype), idx, 0), d_acc, dw_tree)

  d_params = write(jax.tree.map(jnp.zeros_like, params), rs_fn(dw), last)
  if length > 2:

    def body(carry, xs):
      g_k, w_k, d_acc = carry
      y_k, saved_k, k_idx = xs
      params_prev = common.slice_at(params, k_idx - 1)
      if ordered:
        g_k, y_k, saved_k, params_prev = jax.lax.optimization_barrier((g_k, y_k, saved_k, params_prev))
      w_km1 = gather_fn(params_prev)
      g_km1, dw_k = layer_vjp_fn(y_k, w_k, g_k, saved_k, layout)
      dw_k = rs_fn(dw_k)
      if ordered:
        g_km1, dw_k = jax.lax.optimization_barrier((g_km1, dw_k))
      return (g_km1, w_km1, write(d_acc, dw_k, k_idx)), None

    ks = jnp.arange(1, length - 1, dtype=jnp.int32)
    (g, w_prev, d_params), _ = jax.lax.scan(body, (g, w_prev, d_params), (ys_mid, saved_mid, ks), reverse=True, unroll=2)
  g, dw0 = layer_vjp_fn(carry_in, w_prev, g, saved_0, layout)
  d_params = write(d_params, rs_fn(dw0), 0)
  params_bar = tuple(
      jnp.moveaxis(dp, 0, ax) if ax != 0 and getattr(dp, "ndim", 0) > ax else dp
      for dp, ax in zip(jax.tree_util.tree_leaves(d_params), ctx.leaf_scan_axes, strict=True)
  )
  return g, params_bar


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
  common.register_overlap_transform(mesh)
  explicit = _mesh_is_explicit(mesh)
  active_axes = _sharding_axes_of_pytree(carry)
  batch_axes = tuple(a for a in common.DEFAULT_BATCH_AXES if a in active_axes and mesh.shape.get(a, 1) > 1)
  layout_box: dict[Any, common.ResidualLayout] = {}

  def cache_fn(k, build):
    return layout_box[k] if k in layout_box else layout_box.setdefault(k, build())

  ctx = _PrefetchCtx(mesh, explicit, batch_axes, leaf_scan_axes, layer_specs, params_treedef, remat_policy, cache_fn)
  with jax.named_scope("fsdp_prefetch"):
    return _custom_vjp_prefetch_pipeline(graphdef, carry, params_leaves, length, ctx)
