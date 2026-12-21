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

"""Double-buffered FSDP weight-prefetch scan pipeline and runner for m3 layers."""

import collections
from collections.abc import Callable
import dataclasses
import functools
from typing import Any

from flax import nnx
import jax
from jax import checkpoint_policies as cp
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

from maxtext.layers import fsdp_prefetch_common as common
from maxtext.m3.core import remat as m3_core_remat
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.infra import scan as m3_scan
from maxtext.utils import max_logging
from maxtext.utils import sharding

__all__ = ["FsdpPrefetchRunner", "apply_fsdp_prefetch", "run_prefetch_pipeline"]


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
    "mesh explicit extra_batch_axes leaf_scan_axes layer_specs params_treedef "
    "kw_treedef kw_is_array static_kw_leaves remat_policy layout_cache",
)


def _prefetch_setup(graphdef, params_leaves, dyn_kw_leaves, ctx: _PrefetchCtx):
  """Builds per-layer gather, reduce-scatter, forward, and backward callables."""
  moved = [
      jnp.moveaxis(p, ax, 0) if ax != 0 and getattr(p, "ndim", 0) > ax else p
      for p, ax in zip(params_leaves, ctx.leaf_scan_axes, strict=True)
  ]
  params = jax.tree_util.tree_unflatten(ctx.params_treedef, moved)
  layer_shardings = [NamedSharding(ctx.mesh, s) if s is not None else None for s in ctx.layer_specs]
  batch_axes, dcn_axes, consts = ctx.extra_batch_axes, common.dcn_mesh_axes(ctx.mesh), tuple(dyn_kw_leaves)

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

  def layer_pure(carry_in, layer_weights, _unused_rest, layer_consts):
    it_dyn, it_sta = iter(layer_consts), iter(ctx.static_kw_leaves)
    call_kw = jax.tree_util.tree_unflatten(
        ctx.kw_treedef, [next(it_dyn) if is_arr else next(it_sta) for is_arr in ctx.kw_is_array]
    )
    layer = nnx.merge(graphdef, layer_weights)
    if isinstance(layer, m3_scan.ScannedLayers):
      return super(m3_scan.ScannedLayers, layer).__call__(carry_in, **call_kw)
    return layer(carry_in, **call_kw)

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
    w_sh = tuple((jax.typeof(p).shape, jax.typeof(p).dtype) for p in jax.tree_util.tree_leaves(w))
    c_sh = tuple((jax.typeof(c).shape, jax.typeof(c).dtype) for c in consts)
    key = (id(graphdef), ctx.params_treedef, ctx.kw_treedef, w_sh, c_sh)
    return ctx.layout_cache(key, lambda: common.vjp_residual_layout(remat_layer, carry_in, w, (), consts))

  def fwd_layer(carry_in, w, layout):
    if not layout.saved_avals:
      return layer_pure(carry_in, w, (), consts), ()
    carry_out, vjp_fn = jax.vjp(lambda c_, w_: remat_layer(c_, w_, (), consts), carry_in, w)
    return carry_out, common.split_residuals(vjp_fn, layout)

  def bwd_layer(carry_in, w, g_y, saved, layout):
    return common.rebuild_vjp(layout, saved, carry_in, w, (), consts)(g_y)

  return params, gather_fn, rs_fn, layout_fn, fwd_layer, bwd_layer


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 4, 5))
def _custom_vjp_prefetch_pipeline(graphdef, carry_in, params_leaves, dyn_kw_leaves, length, ctx):
  """Runs `length >= 2` layers with double-buffered forward & backward weight prefetch."""
  return _custom_vjp_prefetch_pipeline_fwd(graphdef, carry_in, params_leaves, dyn_kw_leaves, length, ctx)[0]


def _custom_vjp_prefetch_pipeline_fwd(graphdef, carry_in, params_leaves, dyn_kw_leaves, length, ctx):
  """Forward double-buffered prefetch pass across layers `0 .. length - 1`."""
  params, gather_fn, _, layout_fn, fwd_layer, _ = _prefetch_setup(graphdef, params_leaves, dyn_kw_leaves, ctx)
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
  return final_y, (carry_in, ys_mid, y_last_in, (saved_0, saved_mid, saved_last), params_leaves, dyn_kw_leaves)


def _custom_vjp_prefetch_pipeline_bwd(graphdef, length, ctx, res, g_out):
  """Backward double-buffered prefetch + reduce-scatter pass."""
  carry_in, ys_mid, y_last_in, saved, params_leaves, dyn_kw_leaves = res
  saved_0, saved_mid, saved_last = saved
  params, gather_fn, rs_fn, layout_fn, _, layer_vjp_fn = _prefetch_setup(graphdef, params_leaves, dyn_kw_leaves, ctx)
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
  return g, params_bar, tuple(jnp.zeros_like(x) for x in dyn_kw_leaves)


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
    dyn_kw_leaves: tuple[Any, ...] = (),
    kw_treedef: Any = None,
    kw_is_array: tuple[bool, ...] = (),
    static_kw_leaves: tuple[Any, ...] = (),
    enable_overlap_transform: bool = True,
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
  if any(jax.dtypes.issubdtype(jax.typeof(x).dtype, jnp.inexact) for x in dyn_kw_leaves):
    raise NotImplementedError("Differentiable floating-point kwargs are added in the next PR.")
  if enable_overlap_transform:
    common.register_overlap_transform(mesh)
  explicit = _mesh_is_explicit(mesh)
  active_axes = _sharding_axes_of_pytree((carry, dyn_kw_leaves))
  batch_axes = tuple(a for a in common.DEFAULT_BATCH_AXES if a in active_axes and mesh.shape.get(a, 1) > 1)
  layout_box: dict[Any, common.ResidualLayout] = {}

  def cache_fn(k, build):
    return layout_box[k] if k in layout_box else layout_box.setdefault(k, build())

  kw_td = jax.tree_util.tree_structure({}) if kw_treedef is None else kw_treedef
  base_ctx = (mesh, explicit, batch_axes, leaf_scan_axes, layer_specs, params_treedef)
  ctx = _PrefetchCtx(*base_ctx, kw_td, kw_is_array, static_kw_leaves, remat_policy, cache_fn)
  with jax.named_scope("fsdp_prefetch"):
    return _custom_vjp_prefetch_pipeline(graphdef, carry, params_leaves, dyn_kw_leaves, length, ctx)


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
  """Static, path-transparent prefetch runner attached to `ScannedLayers.fsdp_prefetch`."""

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
    if jax.tree.leaves(rest):
      raise NotImplementedError("Stateful layer variables in FsdpPrefetchRunner are added in the next PR.")
    mesh = _resolve_mesh(self.mesh, params)
    if mesh is None or not common.mesh_uses_fsdp(mesh):
      return scanned._run_regular_scan(carry, **kwargs)  # pylint: disable=protected-access
    explicit = _mesh_is_explicit(mesh)
    axis = scanned._param_scan_axis  # pylint: disable=protected-access
    layer_specs = _extract_layer_specs(params, axis, mesh, explicit)
    if not any(s is not None for s in layer_specs):
      return scanned._run_regular_scan(carry, **kwargs)  # pylint: disable=protected-access
    params_leaves, params_treedef = jax.tree_util.tree_flatten(m3_scan.strip_layer_axis(params, axis))
    leaf_scan_axes = tuple(
        min(axis, getattr(p, "ndim", 1) - 1) if getattr(p, "ndim", 0) >= 1 else 0 for p in params_leaves
    )
    mro = type(scanned).__mro__
    layer_cls = mro[mro.index(m3_scan.ScannedLayers) + 1]
    kw_all, kw_td = jax.tree_util.tree_flatten(m3_scan.filter_layer_kwargs(layer_cls, kwargs))
    kw_is_array = tuple(isinstance(x, jax.Array) for x in kw_all)
    dyn_kw = tuple(x for x, a in zip(kw_all, kw_is_array, strict=True) if a)
    sta_kw = tuple(x for x, a in zip(kw_all, kw_is_array, strict=True) if not a)
    return run_prefetch_pipeline(
        graphdef,
        tuple(params_leaves),
        params_treedef,
        carry,
        scanned.num_layers,
        mesh=mesh,
        layer_specs=layer_specs,
        leaf_scan_axes=leaf_scan_axes,
        remat_policy=remat_policy,
        dyn_kw_leaves=dyn_kw,
        kw_treedef=kw_td,
        kw_is_array=kw_is_array,
        static_kw_leaves=sta_kw,
        enable_overlap_transform=self.enable_overlap_transform,
    )


def apply_fsdp_prefetch(model: nnx.Module, *, enable_overlap_transform: bool = True, mesh: Any = None) -> nnx.Module:
  """Attaches `FsdpPrefetchRunner` to every `ScannedLayers` (or `nnx.Sequential`) in `model`."""
  runner = FsdpPrefetchRunner(enable_overlap_transform=enable_overlap_transform, mesh=mesh)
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
