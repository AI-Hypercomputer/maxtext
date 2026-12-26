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

"""Generalized Batch-Split scheduling for scanned homogeneous MoE decoder layers.

Splits the per-device batch along axis 0 into two microbatches (`mb0`, `mb1`) and
interleaves TensorCore compute (`attn_and_route`, `experts`, `shared_expert`) with
SparseCore-pinned Expert-Parallel collectives (`SC0`: `dispatch` AG, `combine` RS)
and SparseCore-pinned FSDP weight prefetch / deferred gradient reduce-scatter (`SC1`)
via an explicit `@jax.custom_vjp` scan (`unroll=2`).

Wrap-around schedule (Option B):
  - Forward (layer L, holding only W[L] + prefetched W[L+1]):
      F1(L): mb0.attn_and_route(L) [TC] || mb1.combine(L-1) [SC0 RS, weight-free]
      F2(L): mb0.dispatch(L) [SC0 AG]   || mb1.attn_and_route(L) [TC]
      F3(L): mb0.experts(L) [TC]        || mb1.dispatch(L) [SC0 AG]
      F4(L): mb0.combine(L) [SC0 RS] + mb0.shared(L) [TC]
             || mb1.experts(L) [TC] + mb1.shared(L) [TC]
  - Backward (layer L, holding W[L] + prefetched W[L-1] + deferred RS(dW[L+1])):
      B4(L): mb1.experts_bwd(L) + mb1.shared_bwd(L) + mb0.shared_bwd(L) [TC]
             || mb0.combine_bwd(L) [SC0 AG] + mb0.dispatch_remat(L) [SC0 AG]
      B3(L): mb0.experts_bwd(L) [TC]    || mb1.dispatch_bwd(L) [SC0 RS]
      B2(L): mb1.attn_route_bwd(L) [TC] || mb0.dispatch_bwd(L) [SC0 RS]
      B1(L): mb0.attn_route_bwd(L) [TC]
             || mb1.combine_bwd(L-1) [SC0 AG] + mb1.dispatch_remat(L-1) [SC0 AG]

This module is strictly isolated behind `config.enable_batch_split=True` and leaves
all existing scan, `fsdp_prefetch`, `use_batch_split_schedule`, and `use_lineage`
codepaths untouched when disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import importlib
import inspect
import math
from collections.abc import Sequence
from typing import Any, Callable

from flax import nnx
import jax
from jax.experimental.layout import Layout, with_layout_constraint
import jax.extend.core
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from maxtext.common.common_types import MODEL_MODE_TRAIN, ShardMode
from maxtext.layers import batch_split_auto
from maxtext.layers import batch_split_ragged
from maxtext.layers import fsdp_prefetch
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.fsdp_prefetch_overlap_transform import BATCH_SPLIT_HLO_MARKER
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import sharding


def common_unsupported_reasons(cfg) -> list[str]:
  """Config conditions required by the batch-split engine; returns the unmet ones (empty if all hold)."""
  return batch_split_auto.unsupported_config_reasons(cfg)


def unsupported_reasons(layers, config=None) -> list[str]:
  """Returns why `layers` cannot run batch-split (empty if it can)."""
  name = type(layers).__name__
  cfg = config if config is not None else getattr(layers, "config", None)
  # Delayed-scaling fp8 (amax-history `_overwrite_with_gradient` variables) returns new state as gradients, which the
  # engine's parameter-only custom VJP would drop.
  if jax.tree_util.tree_leaves(nnx.state(layers, quantizations._OVERWRITE_WITH_GRADIENT)):  # pylint: disable=protected-access
    return [f"{name} has delayed-scaling quantization state (use Qwix quantization)"]
  reasons = [f"{name} requires {r}" for r in common_unsupported_reasons(cfg)] if cfg is not None else []
  if batch_split_auto.has_moe_token_chunks(layers):
    reasons.append(f"{name} has per-module num_moe_token_chunks > 1")
  if batch_split_auto.has_hash_routing(layers):
    reasons.append(f"{name} uses hash routing (is_hash_routing=True)")
  if not batch_split_auto.has_routed_moe(layers):
    reasons.append(f"{name} has no RoutedMoE call (dense layer)")
  return reasons


def sows_bias_updates(layer) -> bool:
  """Whether the layer's regular path sowed `moe_bias_updates` during automatic boundary tracing."""
  return batch_split_auto.sows_bias_updates(type(layer).__name__)


def supports_batch_split(layers, config=None) -> bool:
  """Returns True if `layers` contains a `RoutedMoE` and supports the current config."""
  return not unsupported_reasons(layers, config)


_FALLBACK_WARNED: set[str] = set()


def warn_fallback(stack_name: str, reason: str) -> None:
  """Logs (once per stack and reason) that `enable_batch_split=True` is not used for a decoder layer stack."""
  msg = f"enable_batch_split=True: not batch-splitting {stack_name}; using the regular/prefetch scan because {reason}."
  if msg in _FALLBACK_WARNED:
    return
  _FALLBACK_WARNED.add(msg)
  max_logging.warning(msg)


def _axes_for_dim(dim_spec) -> tuple[str, ...]:
  if dim_spec is None:
    return ()
  if isinstance(dim_spec, str):
    return (dim_spec,)
  return tuple(a for a in dim_spec if a is not None)


def _batch_shard_factor(pspec: P, mesh) -> int:
  if not pspec:
    return 1
  return math.prod(mesh.shape.get(a, 1) for a in _axes_for_dim(pspec[0]))


def _infer_activation_pspec(arr: jax.Array, mesh, config, *, batch_only: bool = False) -> P:
  """Returns the PartitionSpec to use for per-device microbatch splitting of `arr`."""
  if config.shard_mode == ShardMode.EXPLICIT:
    s = getattr(jax.typeof(arr), "sharding", None)
    if isinstance(s, NamedSharding):
      return s.spec
  if batch_only:
    logical = ("activation_batch",) + (None,) * max(0, arr.ndim - 1)
  elif arr.ndim == 4:
    logical = ("activation_batch", "activation_length", None, "activation_embed")
  elif arr.ndim == 3:
    logical = ("activation_batch", "activation_length", "activation_embed")
  elif arr.ndim == 2:
    logical = ("activation_batch", "activation_length")
  else:
    logical = ("activation_batch",) + (None,) * max(0, arr.ndim - 1)
  pspec = sharding.logical_to_mesh_axes(logical, mesh)
  raw_parts = tuple(pspec) + (None,) * max(0, arr.ndim - len(pspec))
  # Drop any mesh axis assignment that does not divide its corresponding global dimension
  # (e.g. rank-3 M-RoPE positions or auxiliary carry leaves in auto sharding mode).
  parts = []
  for dim_size, dim_spec in zip(arr.shape, raw_parts):
    if dim_spec is not None:
      factor = math.prod(mesh.shape.get(a, 1) for a in _axes_for_dim(dim_spec))
      parts.append(dim_spec if (factor > 0 and dim_size % factor == 0) else None)
    else:
      parts.append(None)
  return P(*parts)


def local_batch_split_reason(x_in: jax.Array, mesh, config) -> str | None:
  """Returns why `x_in` cannot be split into two equal per-device microbatches along axis 0, or None if it can."""
  if not isinstance(x_in, jax.Array) or x_in.ndim < 2:
    return f"the layer input is not a batched array (got {type(x_in).__name__})"
  pspec = _infer_activation_pspec(x_in, mesh, config)
  factor = _batch_shard_factor(pspec, mesh)
  if factor <= 0 or x_in.shape[0] % factor != 0:
    return f"the global batch {x_in.shape[0]} is not divisible by its {factor} batch shards"
  local_bs = x_in.shape[0] // factor
  if local_bs < 2 or local_bs % 2 != 0:
    return f"the per-device batch {local_bs} is not even and >= 2 (only the batch axis is split)"
  return None


def can_split_batch(x_in: jax.Array, mesh, config) -> bool:
  """Returns True if `x_in` has an even per-device batch size >= 2 along axis 0."""
  return local_batch_split_reason(x_in, mesh, config) is None


def _maybe_reshard_explicit_3d_input(x: jax.Array, mesh, config) -> jax.Array:
  """Reshards a 3D activation leaf to `activation_norm_length` under `ShardMode.EXPLICIT` when divisible."""
  if config.shard_mode != ShardMode.EXPLICIT or not isinstance(x, jax.Array) or x.ndim != 3:
    return x
  rules = sharding.get_logical_axis_rules() or getattr(config, "logical_axis_rules", ())
  norm_pspec = sharding.logical_to_mesh_axes(
      ("activation_batch", "activation_norm_length", "activation_embed"), mesh, rules=rules
  )
  if (
      norm_pspec is not None
      and len(norm_pspec) == 3
      and all(
          d % math.prod(mesh.shape.get(a, 1) for a in _axes_for_dim(spec)) == 0 for d, spec in zip(x.shape, norm_pspec)
      )
  ):
    return sharding.maybe_shard_with_pspec(x, norm_pspec, mesh, config.shard_mode)
  return x


def _split_array_microbatches(arr: jax.Array, pspec: P, mesh, check_vma: bool) -> tuple[jax.Array, jax.Array]:
  """Splits `arr` in half along axis 0 per device, preserving sharding and sample correspondence."""

  @functools.partial(
      jax.shard_map,
      mesh=mesh,
      in_specs=pspec,
      out_specs=(pspec, pspec),
      check_vma=check_vma,
  )
  def _split(x):
    if x.shape[0] < 2 or x.shape[0] % 2 != 0:
      raise ValueError(f"per-device batch {x.shape[0]} along axis 0 must be even and >= 2 to split into two microbatches")
    half = x.shape[0] // 2
    return x[:half], x[half:]

  return _split(arr)


def _merge_array_microbatches(mb0: jax.Array, mb1: jax.Array, pspec: P, mesh, check_vma: bool) -> jax.Array:
  """Merges `(mb0, mb1)` back along axis 0 per device, restoring exact global sample order."""

  @functools.partial(
      jax.shard_map,
      mesh=mesh,
      in_specs=(pspec, pspec),
      out_specs=pspec,
      check_vma=check_vma,
  )
  def _merge(a, b):
    return jnp.concatenate([a, b], axis=0)

  return _merge(mb0, mb1)


def _is_diff_leaf(x) -> bool:
  return isinstance(x, jax.Array) or (hasattr(jax.core, "Tracer") and isinstance(x, jax.core.Tracer))


def _is_inexact_array(x) -> bool:
  return (_is_diff_leaf(x) or isinstance(x, jax.ShapeDtypeStruct)) and jnp.issubdtype(x.dtype, jnp.inexact)


def _check_microbatch_leaves_nondifferentiable(leaves) -> None:
  """Raises if a per-microbatch layer arg is floating point.

  The batch-split backward returns zero cotangents for the per-microbatch layer args (segment ids, positions,
  token ids, masks). A floating-point per-token input would silently get a zero gradient, so it is rejected.
  """
  for leaf in leaves:
    if _is_diff_leaf(leaf) and leaf.size > 0 and jnp.issubdtype(leaf.dtype, jnp.inexact):
      raise NotImplementedError(
          "enable_batch_split=True does not differentiate floating-point per-microbatch layer arguments (got"
          f" shape={leaf.shape}, dtype={leaf.dtype}); they would receive a zero gradient."
      )


def _split_inexact(tree):
  """Splits a pytree into (inexact_leaves, non_inexact_leaves, mask, treedef)."""
  leaves, treedef = jax.tree_util.tree_flatten(tree)
  mask = tuple(_is_inexact_array(x) for x in leaves)
  diff = tuple(x for x, m in zip(leaves, mask) if m)
  nondiff = tuple(x for x, m in zip(leaves, mask) if not m)
  return diff, nondiff, mask, treedef


def _merge_inexact(diff, nondiff, mask, treedef):
  di, ni = iter(diff), iter(nondiff)
  leaves = [next(di) if m else next(ni) for m in mask]
  return jax.tree_util.tree_unflatten(treedef, leaves)


def _aval_to_sds(aval) -> jax.ShapeDtypeStruct:
  """Converts a JAX `ShapedArray` abstract value to a `ShapeDtypeStruct` preserving sharding and memory space."""
  sharding_attr = getattr(aval, "sharding", None)
  mem_space = getattr(aval, "memory_space", None)
  if sharding_attr is not None:
    if mem_space == jax.memory.Space.Host and isinstance(sharding_attr, NamedSharding):
      # `NamedSharding` exposes the host placement as a memory kind (no `memory_space` attribute).
      if sharding_attr.memory_kind != "pinned_host":
        sharding_attr = sharding_attr.with_memory_kind("pinned_host")
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=sharding_attr)
  if mem_space == jax.memory.Space.Host:
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=jax.memory.Space.Host)
  return jax.ShapeDtypeStruct(aval.shape, aval.dtype)


def _zeros_like_with_sharding(x):
  return jnp.zeros_like(x)


def _zeros_from_sds(tree):
  return jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype, out_sharding=getattr(s, "sharding", None)), tree)


def _zero_wgrad_partials(sds_tree, shard_mode: ShardMode):
  """Zero arrays for single-reduction expert wgrad partial sinks, pinned to each spec's sharding."""

  def _zero(s):
    sh = getattr(s, "sharding", None)
    if not isinstance(sh, NamedSharding):
      return jnp.zeros(s.shape, s.dtype)
    if shard_mode == ShardMode.EXPLICIT:
      return jnp.zeros(s.shape, s.dtype, out_sharding=sh)
    return jax.lax.with_sharding_constraint(jnp.zeros(s.shape, s.dtype), sh)

  return jax.tree.map(_zero, tuple(sds_tree))


def _used_var_indices(closed_jaxpr, invar_slice: slice) -> tuple[int, ...]:
  """Returns indices within `invar_slice` of jaxpr invars referenced by any equation (incl. nested) or output."""
  target_vars = closed_jaxpr.jaxpr.invars[invar_slice]
  # Key by object id because jaxpr eqns may contain unhashable `Literal` invars.
  var_to_idx = {id(v): i for i, v in enumerate(target_vars)}
  used = set()
  stack = [closed_jaxpr.jaxpr]
  while stack:
    jaxpr = stack.pop()
    for eqn in jaxpr.eqns:
      for v in eqn.invars:
        idx = var_to_idx.get(id(v))
        if idx is not None:
          used.add(idx)
      stack.extend(jax.extend.core.jaxprs_in_params(eqn.params))
    for v in jaxpr.outvars:
      idx = var_to_idx.get(id(v))
      if idx is not None:
        used.add(idx)
  return tuple(sorted(used))


_TE_MOE_PRESERVE_CHECKPOINT_NAMES = frozenset({"te_moe_dispatch_remat_location"})


def _uses_route_res(ctx) -> bool:
  """Returns True when the batch-split context carries and residualizes per-microbatch routing state."""
  return ctx.ragged_a2a or ctx.te_moe


def _extract_route_residual(route_ag, *, te_moe: bool):
  if te_moe:
    return importlib.import_module(".batch_split_te_moe", package=__package__).extract_route_residual(route_ag)
  return batch_split_ragged.extract_route_residual(route_ag)


def _rebuild_route_ag(route_in, route_res, *, te_moe: bool):
  if te_moe:
    return importlib.import_module(".batch_split_te_moe", package=__package__).rebuild_route_ag(route_in, route_res)
  return batch_split_ragged.rebuild_route_ag(route_in, route_res)


def _should_skip_dispatch_remat(
    *,
    ragged_a2a: bool,
    has_x_scale: bool,
    x_val_ag_sample: Any,
    experts_subfn: _RematSubfn,
    experts_acc_subfn: _RematSubfn | None,
    x_scale_ag_sample: Any = None,
    te_moe: bool = False,
) -> bool:
  """Returns True when `dispatch_remat` can be skipped because expert backward never reads dispatch outputs."""
  if not (ragged_a2a or te_moe) or len(jax.tree_util.tree_leaves(x_val_ag_sample)) != 1:
    return False
  if has_x_scale and (x_scale_ag_sample is None or len(jax.tree_util.tree_leaves(x_scale_ag_sample)) != 1):
    return False
  invar_end = 2 if has_x_scale else 1
  subfns = (experts_subfn,) if experts_acc_subfn is None else (experts_subfn, experts_acc_subfn)
  return all(sf.has_saved and not _used_var_indices(sf.bwd_jaxpr, slice(0, invar_end)) for sf in subfns)


_PASSTHROUGH_PRIMITIVES = frozenset(
    {
        "name",
        "copy",
        "copy_p",
        "convert_element_type",
        "sharding_constraint",
        "reshard",
        "mesh_cast",
        "stop_gradient",
    }
)


def _is_literal(v) -> bool:
  return hasattr(v, "val")


def _same_passthrough_aval(sv, ov) -> bool:
  return (
      sv.aval.shape == ov.aval.shape
      and sv.aval.dtype == ov.aval.dtype
      and getattr(sv.aval, "sharding", None) == getattr(ov.aval, "sharding", None)
      and getattr(sv.aval, "memory_space", None) == getattr(ov.aval, "memory_space", None)
  )


def _propagate_passthrough_origins(jaxpr, *, preserve_named_inputs: frozenset[str] = frozenset()) -> dict[int, int]:
  """Maps `id(var) -> invar_index` for jaxpr vars equal to an input via passthrough primitives."""
  origin = {id(v): i for i, v in enumerate(jaxpr.invars)}
  for eqn in jaxpr.eqns:
    pname = eqn.primitive.name
    if pname == "optimization_barrier" and len(eqn.invars) == len(eqn.outvars):
      for sv, ov in zip(eqn.invars, eqn.outvars):
        if not _is_literal(sv) and id(sv) in origin and _same_passthrough_aval(sv, ov):
          origin[id(ov)] = origin[id(sv)]
      continue
    if len(eqn.invars) != 1 or len(eqn.outvars) != 1:
      continue
    sv, ov = eqn.invars[0], eqn.outvars[0]
    if _is_literal(sv) or id(sv) not in origin:
      continue
    if not _same_passthrough_aval(sv, ov):
      continue
    is_pass = pname in _PASSTHROUGH_PRIMITIVES
    if is_pass and pname == "name" and eqn.params.get("name") in preserve_named_inputs:
      is_pass = False
    if not is_pass and pname == "reduce_precision" and jnp.issubdtype(sv.aval.dtype, jnp.floating):
      finfo = jnp.finfo(sv.aval.dtype)
      is_pass = eqn.params.get("exponent_bits") == finfo.nexp and eqn.params.get("mantissa_bits") == finfo.nmant
    if is_pass:
      origin[id(ov)] = origin[id(sv)]
  return origin


@dataclass(frozen=True)
class _RematSubfn:
  """Captured forward (optional saved-residual) and backward ClosedJaxprs for one sub-function."""

  has_saved: bool
  fwd_jaxpr: Any
  fwd_out_treedef: Any
  bwd_jaxpr: Any
  bwd_out_treedef: Any
  saved_sds: tuple


def _without_qwix_interception(fn: Callable) -> Callable:
  """Disables Qwix op interception while `fn` runs, matching `Transformer.__call__` exit before backward."""
  try:
    from qwix._src import interception as qwix_interception  # pylint: disable=import-outside-toplevel
  except ImportError:
    return fn
  return qwix_interception.disable_interceptions(fn)


def _trace_remat_subfn(
    fn_diff_and_aux: Callable,
    diff_samples: tuple,
    other_samples: tuple,
    cot_samples: Any,
    *,
    remat_policy: Any = None,
    prevent_cse: bool = True,
    fwd_keep_diff_count: int | None = None,
    preserve_named_inputs: frozenset[str] = frozenset(),
) -> _RematSubfn:
  """Traces forward + backward ClosedJaxprs under `remat_policy`, stripping input-passthrough residuals."""
  bwd_treedef_box: list[Any] = []

  def _plain_bwd(d_args, o_args, cot):
    # Wrap primal in `jax.checkpoint` so Qwix intercepts only primal ops (not JAX internal JVP rules
    # like `solve_triangular`), then run `vjp_fn` with Qwix interception disabled just like `jax.grad`
    # outside `Transformer.__call__` (already-captured `@custom_vjp` `dot_general_qt` keeps its FP8 bwd).
    primal_ckpt = jax.checkpoint(lambda *da: fn_diff_and_aux(da, o_args)[0], prevent_cse=False)
    _, vjp_fn = jax.vjp(primal_ckpt, *d_args)
    grads = _without_qwix_interception(vjp_fn)(cot)
    g_leaves, g_treedef = jax.tree_util.tree_flatten(grads)
    if not bwd_treedef_box:
      bwd_treedef_box.append(g_treedef)
    return g_leaves

  if remat_policy is None:
    bwd_jaxpr = jax.make_jaxpr(_plain_bwd)(diff_samples, other_samples, cot_samples)
    return _RematSubfn(
        has_saved=False,
        fwd_jaxpr=None,
        fwd_out_treedef=None,
        bwd_jaxpr=bwd_jaxpr,
        bwd_out_treedef=bwd_treedef_box[0],
        saved_sds=(),
    )

  ckpt_fn = jax.checkpoint(
      fn_diff_and_aux,
      policy=remat_policy,
      prevent_cse=prevent_cse,
  )
  flat_samples, all_treedef = jax.tree_util.tree_flatten((diff_samples, other_samples))
  res_treedef_box: list[Any] = []
  n_out_box: list[int] = []

  def _probe_fwd(*flat_in):
    d_args, o_args = jax.tree_util.tree_unflatten(all_treedef, flat_in)
    d_outs, vjp_fn, aux_outs = jax.vjp(lambda *da: ckpt_fn(da, o_args), *d_args, has_aux=True)
    res_leaves, res_treedef = jax.tree_util.tree_flatten(vjp_fn)
    out_leaves, _ = jax.tree_util.tree_flatten((d_outs, aux_outs))
    if not res_treedef_box:
      res_treedef_box.append(res_treedef)
      n_out_box.append(len(out_leaves))
    return (*out_leaves, *res_leaves)

  probe_closed = jax.make_jaxpr(_probe_fwd)(*flat_samples)
  origin = _propagate_passthrough_origins(probe_closed.jaxpr, preserve_named_inputs=preserve_named_inputs)
  res_outvars = probe_closed.jaxpr.outvars[n_out_box[0] :]
  res_sources = []
  saved_res_indices = []
  saved_sds = []
  for r_idx, v in enumerate(res_outvars):
    if _is_literal(v):
      res_sources.append(("lit", v.val))
    elif id(v) in origin:
      res_sources.append(("arg", origin[id(v)]))
    else:
      res_sources.append(None)
      saved_res_indices.append(r_idx)
      saved_sds.append(_aval_to_sds(v.aval))

  if not saved_res_indices:
    bwd_jaxpr = jax.make_jaxpr(_plain_bwd)(diff_samples, other_samples, cot_samples)
    return _RematSubfn(
        has_saved=False,
        fwd_jaxpr=None,
        fwd_out_treedef=None,
        bwd_jaxpr=bwd_jaxpr,
        bwd_out_treedef=bwd_treedef_box[0],
        saved_sds=(),
    )

  fwd_treedef_box: list[Any] = []
  saved_res_indices_t = tuple(saved_res_indices)

  def _remat_fwd(*flat_in):
    d_args, o_args = jax.tree_util.tree_unflatten(all_treedef, flat_in)
    d_outs, vjp_fn, aux_outs = jax.vjp(lambda *da: ckpt_fn(da, o_args), *d_args, has_aux=True)
    res_leaves = jax.tree_util.tree_leaves(vjp_fn)
    saved = tuple(res_leaves[idx] for idx in saved_res_indices_t)
    kept_d_outs = d_outs[:fwd_keep_diff_count] if fwd_keep_diff_count is not None else d_outs
    ret_leaves, ret_treedef = jax.tree_util.tree_flatten((kept_d_outs, aux_outs, saved))
    if not fwd_treedef_box:
      fwd_treedef_box.append(ret_treedef)
    return ret_leaves

  fwd_jaxpr = jax.make_jaxpr(_remat_fwd)(*flat_samples)
  res_treedef = res_treedef_box[0]
  res_sources_t = tuple(res_sources)

  def _remat_bwd(flat_in, saved, cot):
    saved_iter = iter(saved)
    res_leaves = [next(saved_iter) if s is None else (s[1] if s[0] == "lit" else flat_in[s[1]]) for s in res_sources_t]
    vjp_fn = jax.tree_util.tree_unflatten(res_treedef, res_leaves)
    grads = _without_qwix_interception(vjp_fn)(cot)
    g_leaves, g_treedef = jax.tree_util.tree_flatten(grads)
    if not bwd_treedef_box:
      bwd_treedef_box.append(g_treedef)
    return g_leaves

  bwd_jaxpr = jax.make_jaxpr(_remat_bwd)(tuple(flat_samples), tuple(saved_sds), cot_samples)
  return _RematSubfn(
      has_saved=True,
      fwd_jaxpr=fwd_jaxpr,
      fwd_out_treedef=fwd_treedef_box[0],
      bwd_jaxpr=bwd_jaxpr,
      bwd_out_treedef=bwd_treedef_box[0],
      saved_sds=tuple(saved_sds),
  )


def _eval_remat_fwd(subfn: _RematSubfn, diff_args: tuple, other_args: tuple):
  flat_out = _eval_jaxpr_flat(subfn.fwd_jaxpr, diff_args, other_args)
  return jax.tree_util.tree_unflatten(subfn.fwd_out_treedef, flat_out)


def _eval_remat_bwd(subfn: _RematSubfn, diff_args: tuple, other_args: tuple, saved: tuple, cot: Any):
  if subfn.has_saved:
    flat_in = jax.tree_util.tree_leaves((diff_args, other_args))
    flat_out = _eval_jaxpr_flat(subfn.bwd_jaxpr, flat_in, saved, cot)
  else:
    flat_out = _eval_jaxpr_flat(subfn.bwd_jaxpr, diff_args, other_args, cot)
  return jax.tree_util.tree_unflatten(subfn.bwd_out_treedef, flat_out)


def _tree_host_buffer(tree, n: int):
  """Allocates a per-leaf pinned host buffer of leading length `n`."""
  return jax.tree.map(lambda x: fsdp_prefetch._host_stack_buffer(x, n), tree)  # pylint: disable=protected-access


def _tree_host_write(buf_tree, val_tree, idx):
  return jax.tree.map(
      lambda b, v: fsdp_prefetch._host_stack_write(b, v, idx), buf_tree, val_tree  # pylint: disable=protected-access
  )


def _tree_host_read(buf_tree, idx):
  return jax.tree.map(lambda b: fsdp_prefetch._host_stack_read(b, idx), buf_tree)  # pylint: disable=protected-access


@dataclass(frozen=True)
class _BatchSplitCtx:
  """Static (non-differentiable) metadata carried into `_custom_vjp_batch_split_pipeline`."""

  mesh: Any
  shard_mode: ShardMode
  debug_sharding: bool
  scan_axis: int
  static_args_leaves: tuple
  static_kwargs_leaves: tuple
  params_treedef: Any
  state_treedef: Any
  args_treedef: Any
  kwargs_treedef: Any
  use_fsdp_prefetch: bool
  defer_grad_reduce_scatter: bool
  offload_layer_inputs: bool
  sparse_core_id: int | None
  bwd_cache: Callable
  dcn_axes: frozenset[str] = frozenset()
  remat_policy: Any = None
  prevent_cse: bool = True
  replicated_red_axes: tuple[tuple[str, ...], ...] = ()
  lb_weights_fn: Callable | None = None
  auto: Any = None  # batch_split_auto.AutoUnit derived from the layer's __call__
  ragged_a2a: bool = False
  te_moe: bool = False
  # Per-leaf `(dim, axes)` overrides for gathering FSDP-co-sharded `expert` weights when `fsdp == 1`.
  ep_gather_specs: tuple[tuple[int, tuple[str, ...]] | None, ...] = ()
  ep_layer_shardings: tuple[Any, ...] = ()
  gather_dtypes: tuple[Any, ...] = ()
  # `te_fp8_prefetch_dense`: attention/shared TE denses share one FP8 kernel prefetch and weight-gradient reduction.
  te_fp8_prefetch_dense: bool = False
  # `batch_split_recompute_moe_input`: the backward recomputes each layer's MoE inputs (see `_recompute_moe_input`).
  recompute_moe_input: bool = False


@dataclass(frozen=True)
class _CapturedBwdBundle:
  """Backward sub-function jaxprs captured during forward tracing (preserving Qwix interceptors)."""

  attn_w_indices: tuple[int, ...]
  exp_w_indices: tuple[int, ...]
  exp_accum_sub_indices: tuple[int, ...]
  shared_w_indices: tuple[int, ...]
  route_in_mask: tuple[bool, ...]
  route_in_treedef: Any
  route_ag_mask: tuple[bool, ...]
  route_ag_treedef: Any
  has_seq_lb: bool
  has_exp_lb: bool
  has_x_scale: bool
  has_deferred_combine_bwd: bool
  attn_route_subfn: _RematSubfn
  experts_subfn: _RematSubfn
  experts_acc_subfn: _RematSubfn | None
  shared_subfn: _RematSubfn
  dispatch_fwd: Any  # ClosedJaxpr
  dispatch_bwd: Any  # ClosedJaxpr
  combine_bwd: Any  # ClosedJaxpr
  route_res_treedef: Any = None
  route_ag_sds: Any = None
  skip_dispatch_remat: bool = False
  x_val_ag_sds: Any = None
  x_scale_ag_sds: Any = None
  # Single-reduction TE expert wgrad: mb1's sink-variant experts sub-function and the `(wi, wo)` partial specs.
  experts_sink_subfn: _RematSubfn | None = None
  wgrad_part_sds: Any = None
  # Single-reduction prefetched FP8 denses (`te_fp8_dense`): mb0's accumulate and mb1's sink variants of the
  # attention/route and shared sub-functions, and the specs of their kernel-prefetch weight-gradient carriers.
  attn_dense_acc_subfn: _RematSubfn | None = None
  attn_dense_sink_subfn: _RematSubfn | None = None
  attn_dense_carriers: tuple[Any, ...] = ()
  shared_dense_acc_subfn: _RematSubfn | None = None
  shared_dense_sink_subfn: _RematSubfn | None = None
  shared_dense_carriers: tuple[Any, ...] = ()
  attn_dense_prefetch: Any = None  # ClosedJaxpr: (attn weights, (s_l, da, dk)) -> flat FP8 (data, scale_inv)
  shared_dense_prefetch: Any = None  # ClosedJaxpr: (shared weights, (s_l,)) -> flat FP8 (data, scale_inv)


@dataclass(frozen=True)
class _DenseCarrier:
  """One `te_fp8_dense` kernel prefetch: its weight-gradient carrier and FP8 kernel `(data, scale_inv)` specs."""

  carrier: Any  # ShapeDtypeStruct
  data: Any  # ShapeDtypeStruct
  scale_inv: Any  # ShapeDtypeStruct


def _zero_dense_carriers(carriers) -> tuple:
  """Zero weight-gradient sinks for mb1's dense sink variant (one per kernel prefetch, in call order)."""
  return tuple(jnp.zeros(c.carrier.shape, c.carrier.dtype) for c in carriers)


def _sds_of(x):
  return jax.ShapeDtypeStruct(tuple(x.shape), x.dtype)


def _discover_dense_carriers(fn_diff_and_aux: Callable, diff_samples, other_samples) -> tuple[_DenseCarrier, ...]:
  """The `te_fp8_dense` kernel prefetches `fn_diff_and_aux` makes, in call order."""
  found: list[_DenseCarrier] = []

  def _record(bind, invals):
    outs = bind(invals)
    found.append(_DenseCarrier(carrier=_sds_of(outs[2]), data=_sds_of(outs[0]), scale_inv=_sds_of(outs[1])))
    return outs

  def _probe(d_args, o_args):
    with batch_split_auto.prefetch_eqn_hook(_record):
      return fn_diff_and_aux(d_args, o_args)

  jax.eval_shape(_probe, diff_samples, other_samples)
  return tuple(found)


def _trace_dense_single_reduce_variants(
    fn_diff_and_aux: Callable,
    diff_samples: tuple,
    other_samples: tuple,
    cot_samples: Any,
    *,
    remat_policy: Any,
    prevent_cse: bool,
):
  """Traces the shared-prefetch variants of a sub-function `(activation, weights) -> ...` with `te_fp8_dense` denses.

  Both microbatches run the same denses on the same kernels, so the engine prefetches (quantizes and all-gathers)
  each FP8 kernel once per layer, one layer ahead, and passes the flat `(data, scale_inv, ...)` to both variants as a
  trailing non-differentiable input:

  * mb1's sink variant also takes zero weight-gradient sinks as the prefetch carriers, so its backward returns the
    unreduced per-device dense weight gradients instead of reducing them.
  * mb0's accumulate variant keeps each prefetch's own carrier (and backward) and also outputs the carriers; its
    backward takes mb1's partials as their cotangents, so each prefetch backward reduce-scatters the mb0 + mb1 sum
    once and places it on the kernel's gradient.

  Returns:
    `(acc_subfn, sink_subfn, carriers, prefetch_jaxpr)`, or `(None, None, (), None)` without kernel prefetches.
    `prefetch_jaxpr(weights, other_args) -> (data_0, scale_inv_0, ...)` evaluates only the kernel prefetches.
  """
  carriers = _discover_dense_carriers(fn_diff_and_aux, diff_samples, other_samples)
  if not carriers:
    return None, None, (), None
  carrier_sds = tuple(c.carrier for c in carriers)
  pk_sds = tuple(s for c in carriers for s in (c.data, c.scale_inv))
  act_sample, w_sample = diff_samples

  def _prefetch_fn(w_, o_args):
    got = []

    def _hook(bind, invals):
      outs = bind([jax.lax.stop_gradient(v) for v in invals])
      got.extend(outs[:2])
      return outs

    # Only the kernel prefetches depend on the weights alone; XLA drops the rest (run on a zero activation).
    with batch_split_auto.prefetch_eqn_hook(_hook):
      fn_diff_and_aux((jnp.zeros(act_sample.shape, act_sample.dtype), w_), o_args)
    return tuple(got)

  prefetch_jaxpr = jax.make_jaxpr(_prefetch_fn)(w_sample, other_samples)

  def _acc(d_args, o_args):
    *o_core, pk_flat = o_args
    made = []

    def _hook(bind, invals):
      i = len(made)
      outs = bind(invals)
      made.append(outs[2])
      return [pk_flat[2 * i], pk_flat[2 * i + 1], outs[2]]

    with batch_split_auto.prefetch_eqn_hook(_hook):
      d_outs, aux = fn_diff_and_aux(d_args, tuple(o_core))
    return (d_outs, tuple(made)), aux

  def _sink(d_args, o_args):
    *core, sinks_ = d_args
    *o_core, pk_flat = o_args
    used = []

    def _hook(bind, invals):
      del bind, invals
      i = len(used)
      used.append(i)
      return [pk_flat[2 * i], pk_flat[2 * i + 1], sinks_[i]]

    with batch_split_auto.prefetch_eqn_hook(_hook):
      return fn_diff_and_aux(tuple(core), tuple(o_core))

  acc_subfn = _trace_remat_subfn(
      _acc,
      diff_samples,
      (*other_samples, pk_sds),
      (cot_samples, carrier_sds),
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
      fwd_keep_diff_count=1,
  )
  sink_subfn = _trace_remat_subfn(
      _sink,
      (*diff_samples, carrier_sds),
      (*other_samples, pk_sds),
      cot_samples,
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
  )
  return acc_subfn, sink_subfn, carriers, prefetch_jaxpr


def _should_offload_layer_inputs(config) -> bool:
  """Returns True when `decoder_layer_input='offload'` applies under `remat_policy='custom'`."""
  return (
      getattr(config, "decoder_layer_input", "device") == "offload"
      and getattr(config, "remat_policy", "custom") == "custom"
  )


def _effective_param_scan_axis(ctx: _BatchSplitCtx) -> int:
  """Returns the in-place parameter scan axis on non-TPU meshes, or 0 when moved layer-major."""
  if ctx.scan_axis != 0 and not fsdp_prefetch.is_tpu_mesh(ctx.mesh):
    return ctx.scan_axis
  return 0


def _param_scan_axis(x, scan_axis: int) -> int:
  """Returns the scan dimension of stacked parameter leaf `x` (axis 0 when `ndim <= scan_axis`)."""
  return scan_axis if scan_axis != 0 and getattr(x, "ndim", 0) > scan_axis else 0


def _slice_param_at(tree, idx, scan_axis: int):
  """Slices layer `idx` from a stacked parameter pytree along `scan_axis` (axis 0 when `ndim <= scan_axis`)."""
  if scan_axis == 0:
    return fsdp_prefetch._slice_at(tree, idx)  # pylint: disable=protected-access

  def _slice_leaf(x):
    ax = _param_scan_axis(x, scan_axis)
    if ax == 0:
      return x[idx]
    if isinstance(idx, int):
      return jax.lax.index_in_dim(x, idx, axis=ax, keepdims=False)
    return jax.lax.dynamic_index_in_dim(x, idx, axis=ax, keepdims=False)

  return jax.tree.map(_slice_leaf, tree)


def _cast_replicated_reduced(w, mesh, red_axes: tuple[str, ...]):
  """Casts a replicated 2D+ weight to `reduced=frozenset(red_axes)` (zero runtime cost)."""
  if not red_axes:
    return w
  spec = P(*(None,) * w.ndim)
  w_sharding = getattr(jax.typeof(w), "sharding", None)
  if isinstance(w_sharding, NamedSharding) and tuple(w_sharding.spec) != tuple(spec):
    w = jax.sharding.reshard(w, NamedSharding(mesh, spec))
  ax_arg = red_axes if len(red_axes) > 1 else red_axes[0]
  return jax.shard_map(
      lambda z: jax.lax.pcast(z, ax_arg, to="reduced"),
      mesh=mesh,
      in_specs=spec,
      out_specs=P(*(None,) * w.ndim, reduced=frozenset(red_axes)),
  )(w)


_dcn_mesh_axes = fsdp_prefetch._dcn_mesh_axes  # pylint: disable=protected-access


def _batch_split_replicated_all_reduce(
    g, mesh, red_axes: tuple[str, ...], sparse_core_id=None, dcn_axes: frozenset[str] | None = None
):
  """Reduces an `unreduced` gradient of a replicated 2D+ weight on SparseCore (ICI) then DCN."""
  if not red_axes or not fsdp_prefetch._is_unreduced_over(g, red_axes):  # pylint: disable=protected-access
    return None
  spec = P(*(None,) * g.ndim)
  g_spec = jax.typeof(g).sharding.spec
  dcn_axes = fsdp_prefetch._dcn_mesh_axes(mesh) if dcn_axes is None else dcn_axes  # pylint: disable=protected-access
  ici_axes = tuple(a for a in red_axes if a not in dcn_axes)
  cross_axes = tuple(a for a in red_axes if a in dcn_axes)

  def psum_fn(x):
    if ici_axes:
      ici_arg = ici_axes if len(ici_axes) > 1 else ici_axes[0]
      x = fsdp_prefetch._on_sparse_core(  # pylint: disable=protected-access
          functools.partial(jax.lax.psum, axis_name=ici_arg),
          sparse_core_id,
          x,
      )(x)
    if cross_axes:
      x = jax.lax.psum(x, cross_axes if len(cross_axes) > 1 else cross_axes[0])
    return x

  return jax.shard_map(
      psum_fn,
      mesh=mesh,
      in_specs=P(*(None,) * g.ndim, unreduced=frozenset(red_axes), unreduced_kind=g_spec.unreduced_kind),
      out_specs=spec,
  )(g)


def _per_layer_sharding_at_axis(stacked, mesh, scan_axis: int):
  """Sharding of one layer slice of `stacked` with scan dimension at `scan_axis` (or axis 0 if `ndim <= scan_axis`)."""
  s = (
      getattr(stacked, "sharding", None)
      if isinstance(stacked, jax.ShapeDtypeStruct)
      else (getattr(jax.typeof(stacked), "sharding", None) or getattr(stacked, "sharding", None))
  )
  if not isinstance(s, NamedSharding) or s.spec is None:
    return None
  ndim = getattr(stacked, "ndim", 0)
  if ndim <= 0:
    return NamedSharding(mesh, P(*s.spec))
  ax = scan_axis if ndim > scan_axis else 0
  spec_t = tuple(s.spec)
  if ax < len(spec_t):
    spec_t = spec_t[:ax] + spec_t[ax + 1 :]
  return NamedSharding(mesh, P(*spec_t))


def _candidate_reduction_axis_sets(x_pspec: P, mesh) -> list[tuple[str, ...]]:
  """Returns ordered non-empty mesh-axis tuples `((batch+seq axes), (batch axes))` for `reduced` probing."""
  batch_axes = tuple(a for a in _axes_for_dim(x_pspec[0] if x_pspec else None) if mesh.shape.get(a, 1) > 1)
  seq_axes = tuple(
      a
      for a in (_axes_for_dim(x_pspec[1]) if len(x_pspec) > 1 else ())
      if mesh.shape.get(a, 1) > 1 and a not in batch_axes
  )
  out: list[tuple[str, ...]] = []
  for ax in (batch_axes + seq_axes, batch_axes):
    if ax and ax not in out:
      out.append(ax)
  return out


def _ep_in_and_gathered_specs(spec, ndim: int, mesh, dim: int, ax: tuple[str, ...]) -> tuple[P, P, P]:
  """Returns `(padded_spec, in_spec, gathered_spec)` for gathering `ax` on `dim` when `fsdp == 1`."""
  padded = P(*(tuple(spec) + (None,) * (ndim - len(tuple(spec)))))
  size1_co = frozenset(a for a in _axes_for_dim(padded[dim]) if a in sharding.FSDP_CO_AXES and mesh.shape.get(a, 1) == 1)
  in_spec = sharding.remove_mesh_axes_from_partition_spec(padded, size1_co, dims=(dim,)) if size1_co else padded
  gathered_spec = sharding.remove_mesh_axes_from_partition_spec(in_spec, ax, dims=(dim,))
  return padded, in_spec, gathered_spec


def _weight_scatter_dim(ndim: int, mesh, src_spec, ep_spec: tuple[int, tuple[str, ...]] | None = None):
  """Returns `(dim, gather_axes)` using `ep_spec` when provided, else `fsdp_prefetch._fsdp_scatter_dim`."""
  if ep_spec is None:
    return fsdp_prefetch._fsdp_scatter_dim(ndim, mesh, src_spec)  # pylint: disable=protected-access
  dim, ax = ep_spec
  if dim < 0 or dim >= ndim or not ax:
    return None
  padded = tuple(src_spec) + (None,) * (ndim - len(tuple(src_spec)))
  active = tuple(a for a in _axes_for_dim(padded[dim]) if mesh.shape.get(a, 1) > 1)
  if len(active) < len(ax) or active[len(active) - len(ax) :] != ax:
    return None
  return dim, ax


def _strip_gather_sharding(src_sharding: NamedSharding, ndim: int, ep_spec: tuple[int, tuple[str, ...]] | None = None):
  """Strips gathered axes from `src_sharding`, delegating to `remove_fsdp_from_sharding` when `ep_spec` is None."""
  if ep_spec is None:
    return sharding.remove_fsdp_from_sharding(src_sharding)
  dim, ax = ep_spec
  _, _, gathered_spec = _ep_in_and_gathered_specs(src_sharding.spec, ndim, src_sharding.mesh, dim, ax)
  return NamedSharding(src_sharding.mesh, gathered_spec)


def _gather_weight_leaf(
    w,
    mesh,
    shard_mode: ShardMode,
    debug_sharding: bool = False,
    *,
    src_sharding=None,
    sparse_core_id: int | None = None,
    dcn_axes: frozenset[str] = frozenset(),
    ep_spec: tuple[int, tuple[str, ...]] | None = None,
    gather_dtype=None,
):
  """All-gathers one per-layer weight leaf, handling FSDP-co-sharded `expert` dims when `ep_spec` is set."""
  if ep_spec is None:
    return fsdp_prefetch._apply_sharding_hint(  # pylint: disable=protected-access
        w, mesh, shard_mode, debug_sharding, src_sharding=src_sharding, sparse_core_id=sparse_core_id, dcn_axes=dcn_axes
    )
  w_sharding = src_sharding or getattr(jax.typeof(w), "sharding", None) or getattr(w, "sharding", None)
  if not isinstance(w_sharding, NamedSharding) or w_sharding.spec is None:
    return w
  src_sh = NamedSharding(mesh, w_sharding.spec)
  scatter = _weight_scatter_dim(w.ndim, mesh, src_sh.spec, ep_spec=ep_spec)
  if scatter is None:
    return w
  dim, ax = scatter
  padded, in_spec, gathered_spec = _ep_in_and_gathered_specs(src_sh.spec, w.ndim, mesh, dim, ax)
  if shard_mode != ShardMode.EXPLICIT:
    w = jax.lax.with_sharding_constraint(w, src_sh)
  if gather_dtype is not None and jnp.dtype(w.dtype) != jnp.dtype(gather_dtype):
    w = w.astype(gather_dtype)
  sc_id = None if bool(frozenset(ax) & dcn_axes) else sparse_core_id
  ax_arg = ax if len(ax) > 1 else ax[0]
  if shard_mode == ShardMode.EXPLICIT:
    if tuple(in_spec) != tuple(padded):
      w = jax.sharding.reshard(w, NamedSharding(mesh, in_spec))
    extra = fsdp_prefetch._extra_batch_axes(mesh, in_spec, ax)  # pylint: disable=protected-access
    gathered = tuple(gathered_spec) + (None,) * (w.ndim - len(tuple(gathered_spec)))

    def gather_reduced(x):
      x = fsdp_prefetch._sparse_core_all_gather(x, ax_arg, dim, sc_id, to="reduced")  # pylint: disable=protected-access
      if extra:
        x = jax.lax.pcast(x, extra if len(extra) > 1 else extra[0], to="reduced")
      return x

    return jax.shard_map(
        gather_reduced,
        mesh=mesh,
        in_specs=in_spec,
        out_specs=P(*gathered, reduced=frozenset(ax) | frozenset(extra)),
    )(w)

  return jax.shard_map(
      lambda x: fsdp_prefetch._sparse_core_all_gather(x, ax_arg, dim, sc_id),  # pylint: disable=protected-access
      mesh=mesh,
      in_specs=in_spec,
      out_specs=gathered_spec,
      check_vma=False,
  )(w)


def _ep_gather_spec_for_variable(
    var: Any, mesh, scan_axis: int, shard_mode: ShardMode, rules
) -> tuple[tuple[int, tuple[str, ...]] | None, NamedSharding | None]:
  """Returns `((dim, axes), layer_sharding)` for a non-routed leaf co-sharded onto `expert` when `fsdp == 1`.

  Only matches leaves whose unfiltered logical-axis rule places an `FSDP_MESH_AXES` axis ahead of
  `'expert'` (per `sharding.fsdp_axes_for_dim`, e.g. `embed`, `embed_attn`, `q_lora`, `kv_lora`)
  and whose physical per-layer `PartitionSpec` lands on `'expert'` as its minor-most active axis.
  Routed MoE `exp`-sharded weights and `ep-as-dp` rules never match and stay untouched.
  """
  if not isinstance(var, nnx.Variable):
    return None, None
  if getattr(getattr(var, "type", None), "__name__", "") == "_overwrite_with_gradient":
    return None, None
  val = var.get_value()
  ndim = getattr(val, "ndim", 0)
  if ndim < 2 or not hasattr(val, "shape") or not jnp.issubdtype(val.dtype, jnp.floating):
    return None, None
  meta = var.get_metadata()
  names = next((meta[k] for k in ("out_sharding", "sharding", "sharding_names") if meta.get(k) is not None), None)
  scan_name = meta.get(nnx.PARTITION_NAME)
  expected_scan_pos = scan_axis if ndim > scan_axis else 0
  if names is None or len(names) != ndim or scan_name is None or names[expected_scan_pos] != scan_name:
    return None, None
  layer_names = tuple(names[:expected_scan_pos]) + tuple(names[expected_scan_pos + 1 :])
  layer_shape = val.shape[:expected_scan_pos] + val.shape[expected_scan_pos + 1 :]
  groups = [tuple(n) if isinstance(n, sharding.CompoundLogicalAxis) else (n,) for n in layer_names]
  flat_names = tuple(n for g in groups for n in g)
  flat_spec = sharding.logical_to_spec(flat_names, rules=rules)
  if flat_spec is None:
    return None, None
  flat_list = list(flat_spec)
  candidate_dims: dict[int, frozenset[str]] = {}
  for d, g in enumerate(groups):
    resolved, flat_list = flat_list[: len(g)], flat_list[len(g) :]
    # Check each logical name independently so a compound dim like `("embed_moe", "exp")` cannot pull in `exp`.
    rule_co = frozenset(a for item in resolved for a in sharding.fsdp_axes_for_dim(item))
    if "expert" in rule_co:
      candidate_dims[d] = rule_co
  if not candidate_dims:
    return None, None
  if shard_mode == ShardMode.EXPLICIT:
    layer_sh = _per_layer_sharding_at_axis(val, mesh, scan_axis)
    if layer_sh is None or layer_sh.spec is None or layer_sh.spec.reduced or layer_sh.spec.unreduced:
      return None, None
  else:
    meta_spec = sharding.logical_to_mesh_axes(layer_names, mesh, rules=rules)
    if meta_spec is None:
      return None, None
    layer_sh = NamedSharding(mesh, meta_spec)
  padded = tuple(layer_sh.spec) + (None,) * max(0, len(layer_names) - len(layer_sh.spec))
  for j, entry in enumerate(padded):
    act_j = tuple(a for a in _axes_for_dim(entry) if mesh.shape.get(a, 1) > 1)
    if act_j and layer_shape[j] % math.prod(mesh.shape[a] for a in act_j) != 0:
      return None, None
  matches = []
  for d, rule_co in candidate_dims.items():
    active = tuple(a for a in _axes_for_dim(padded[d]) if mesh.shape.get(a, 1) > 1)
    gather_axes = tuple(a for a in active if a in rule_co)
    if "expert" in gather_axes and active[len(active) - len(gather_axes) :] == gather_axes:
      matches.append((d, gather_axes))
  if len(matches) != 1:
    return None, None
  return matches[0], layer_sh


def _resolve_ep_weight_dedup(params, mesh, scan_axis: int, config):
  """Finds non-routed `expert`-sharded param leaves eligible for once-per-layer gather when `fsdp == 1`."""
  if fsdp_prefetch.mesh_uses_fsdp(mesh) or mesh.shape.get("expert", 1) <= 1:
    return (), ()
  rules = sharding.get_logical_axis_rules() or getattr(config, "logical_axis_rules", ())
  if not rules:
    return (), ()
  specs: list[tuple[int, tuple[str, ...]] | None] = []
  shardings: list[NamedSharding | None] = []
  for var in jax.tree_util.tree_leaves(params, is_leaf=lambda x: isinstance(x, nnx.Variable)):
    n_sub = len(jax.tree_util.tree_leaves(var))
    if n_sub == 1:
      sp, sh = _ep_gather_spec_for_variable(var, mesh, scan_axis, config.shard_mode, rules)
      specs.append(sp)
      shardings.append(sh)
    elif n_sub > 1:
      specs.extend([None] * n_sub)
      shardings.extend([None] * n_sub)
  if not any(sp is not None for sp in specs):
    return (), ()
  return tuple(specs), (() if config.shard_mode == ShardMode.EXPLICIT else tuple(shardings))


def _infer_ep_gather_dtypes(plan, params, ep_gather_specs, params_leaves, config) -> tuple[Any, ...]:
  """Narrows EP-deduped weights to `config.dtype` before gather when every consumer already casts to it.

  Prevents master-weight `float32` parameters (with `dtype='bfloat16'`) from moving 2x bytes in the
  explicit all-gather and reduce-scatter while leaving intentionally higher-precision weights (e.g.
  `float32` projections) untouched.
  """
  compute_dtype = jnp.dtype(config.dtype)
  if plan is None or not ep_gather_specs or not jnp.issubdtype(compute_dtype, jnp.floating):
    return ()
  moe_path = tuple(str(x) for x in plan.record.path)
  path_leaves, _ = jax.tree_util.tree_flatten_with_path(params)
  regions = [(plan.region_a, 1)]
  if plan.s_mode == "engine" and plan.region_s is not None:
    regions.append((plan.region_s, 1))

  def _only_cast_to_compute(w_idx: int) -> bool:
    seen_use = 0
    for reg, offset in regions:
      w_pos = offset + w_idx
      if w_pos >= len(reg.in_vars):
        return False
      w_var = reg.in_vars[w_pos]
      if any(id(o) == id(w_var) for o in reg.out_vars):
        return False
      for _, jaxpr, r_in, _ in reg._runs:  # pylint: disable=protected-access
        for rv, iv in zip(r_in, jaxpr.invars):
          if id(rv) != id(w_var):
            continue
          if any(id(o) == id(iv) for o in jaxpr.outvars):
            return False
          for eqn in jaxpr.eqns:
            if not any(id(a) == id(iv) for a in eqn.invars):
              continue
            if eqn.primitive is jax.lax.convert_element_type_p and jnp.dtype(eqn.params["new_dtype"]) == compute_dtype:
              seen_use += 1
            else:
              return False
    return seen_use > 0

  out: list[Any] = []
  for idx, (ep_spec, p, (leaf_path, _)) in enumerate(zip(ep_gather_specs, params_leaves, path_leaves)):
    if ep_spec is None:
      out.append(None)
      continue
    p_dtype = jnp.dtype(p.dtype)
    str_path = tuple(fsdp_prefetch._path_key_str(k) for k in leaf_path)  # pylint: disable=protected-access
    if (
        jnp.issubdtype(p_dtype, jnp.floating)
        and p_dtype.itemsize > compute_dtype.itemsize
        and not (moe_path and str_path[: len(moe_path)] == moe_path)
        and _only_cast_to_compute(idx)
    ):
      out.append(compute_dtype)
    else:
      out.append(None)
  return tuple(out) if any(dt is not None for dt in out) else ()


def _probe_replicated_reduction_axes(
    *,
    per_layer_params_leaves,
    params_treedef,
    layer_shardings,
    s0_tree,
    x0_sample,
    mb0_args_leaves,
    mb0_kwargs_leaves,
    static_args_leaves,
    static_kwargs_leaves,
    args_treedef,
    kwargs_treedef,
    graphdef,
    mesh,
    shard_mode: ShardMode,
    debug_sharding: bool,
    sparse_core_id: int | None,
    x_pspec: P,
    dcn_axes: frozenset[str] = frozenset(),
    metadata_axis_names: tuple[str, ...] = ("layers",),
    auto: Any = None,
    ep_gather_specs: Sequence[tuple[int, tuple[str, ...]] | None] = (),
    gather_dtypes: Sequence[Any] = (),
    te_moe: bool = False,
) -> tuple[tuple[str, ...], ...]:
  """Probes replicated 2D+ parameter leaves to find safe `reduced=...` axes under `ShardMode.EXPLICIT`."""
  n_leaves = len(per_layer_params_leaves)
  result: list[tuple[str, ...]] = [()] * n_leaves
  if shard_mode != ShardMode.EXPLICIT:
    return tuple(result)
  cand_axis_sets = _candidate_reduction_axis_sets(x_pspec, mesh)
  if not cand_axis_sets:
    return tuple(result)
  remaining: list[int] = []
  for idx, (p, s) in enumerate(zip(per_layer_params_leaves, layer_shardings)):
    if (
        getattr(p, "ndim", 0) >= 2
        and s is not None
        and all(e is None for e in s.spec)
        and not s.spec.reduced
        and not s.spec.unreduced
        and fsdp_prefetch._fsdp_scatter_dim(p.ndim, mesh, s.spec) is None  # pylint: disable=protected-access
    ):
      remaining.append(idx)
  if not remaining:
    return tuple(result)

  def _eval_with_overrides(overrides: dict[int, tuple[str, ...]]):
    def _vjp_probe(p_l, s0_t, x_s, d_a, d_k):
      gathered_l = []
      for idx, (x, s) in enumerate(zip(p_l, layer_shardings)):
        red_ax = overrides.get(idx, ())
        if red_ax:
          x = _cast_replicated_reduced(x, mesh, red_ax)
        else:
          ep_sp = ep_gather_specs[idx] if idx < len(ep_gather_specs) else None
          g_dt = gather_dtypes[idx] if idx < len(gather_dtypes) else None
          x = _gather_weight_leaf(
              x,
              mesh,
              shard_mode,
              debug_sharding,
              src_sharding=s,
              sparse_core_id=sparse_core_id,
              dcn_axes=dcn_axes,
              ep_spec=ep_sp,
              gather_dtype=g_dt,
          )
        gathered_l.append(x)
      kwargs_d = dict(
          jax.tree_util.tree_unflatten(
              kwargs_treedef, [st if st is not None else d for d, st in zip(d_k, static_kwargs_leaves)]
          )
      )

      def _merge_probe(wt, st):
        wc, sc = wt, st
        for ax_name in metadata_axis_names:
          wc, sc = maxtext_utils_nnx.nnx_remove_scan_axis((wc, sc), ax_name)
        return nnx.merge(graphdef, wc, sc)

      def _call_probe(lyr, x_in_p, da_p, dk_p):
        a_p = jax.tree_util.tree_unflatten(
            args_treedef, [st if st is not None else d for d, st in zip(da_p, static_args_leaves)]
        )
        k_p = dict(
            jax.tree_util.tree_unflatten(
                kwargs_treedef, [st if st is not None else d for d, st in zip(dk_p, static_kwargs_leaves)]
            )
        )
        return lyr(x_in_p, *a_p, **k_p)

      def _fwd_all(wl):
        wt = jax.tree_util.tree_unflatten(params_treedef, wl)
        lyr = _merge_probe(wt, s0_t)
        hs, m_in, r_in, s_lb = auto.attn_route(_merge_probe, _call_probe, x_s, wt, s0_t, d_a, d_k)
        moe_m = auto.moe(lyr)
        if te_moe:
          m_in_sg = jax.lax.stop_gradient(m_in)
          r_in_sg = jax.lax.stop_gradient(r_in)
          xv, xs, r_ag = moe_m.batch_split_dispatch(m_in_sg, r_in_sg)
          yp, e_lb, _ = moe_m.batch_split_experts(
              m_in_sg,
              xv,
              xs,
              r_ag,
              input_ids=kwargs_d.get("decoder_input_tokens"),
              fsdp_weights_prefetched=True,
          )
        else:
          xv, xs, r_ag = moe_m.batch_split_dispatch(m_in, r_in)
          yp, e_lb, _ = moe_m.batch_split_experts(m_in, xv, xs, r_ag, input_ids=kwargs_d.get("decoder_input_tokens"))
        sh = auto.shared(m_in, wt, s0_t)
        hs_d, _, _, _ = _split_inexact(hs)
        r_d, _, _, _ = _split_inexact(r_in)
        outs = [*hs_d, m_in, *r_d, yp, sh]
        if s_lb is not None:
          outs.append(s_lb)
        if e_lb is not None:
          outs.append(e_lb)
        return tuple(outs)

      outs, vjp_fn = jax.vjp(jax.checkpoint(_fwd_all, prevent_cse=False), gathered_l)
      cots = tuple(jnp.zeros(o.shape, o.dtype, out_sharding=getattr(jax.typeof(o), "sharding", None)) for o in outs)
      return _without_qwix_interception(vjp_fn)(cots)[0]

    return jax.eval_shape(
        _vjp_probe, per_layer_params_leaves, s0_tree, x0_sample, tuple(mb0_args_leaves), tuple(mb0_kwargs_leaves)
    )

  for cand_axes in cand_axis_sets:
    if not remaining:
      break
    base = {i: result[i] for i in range(n_leaves) if result[i]}
    try:
      dw_sds = _eval_with_overrides({**base, **{idx: cand_axes for idx in remaining}})
      for idx in remaining:
        if fsdp_prefetch._is_unreduced_over(dw_sds[idx], cand_axes):  # pylint: disable=protected-access
          result[idx] = cand_axes
    except Exception as e:  # pylint: disable=broad-except
      if not batch_split_auto.is_trace_probe_error(e):
        raise
      if len(remaining) > 1:
        for idx in remaining:
          try:
            dw_sds = _eval_with_overrides({**base, idx: cand_axes})
            if fsdp_prefetch._is_unreduced_over(dw_sds[idx], cand_axes):  # pylint: disable=protected-access
              result[idx] = cand_axes
              base[idx] = cand_axes
          except Exception as inner_e:  # pylint: disable=broad-except
            if not batch_split_auto.is_trace_probe_error(inner_e):
              raise
    remaining = [idx for idx in remaining if not result[idx]]
  return tuple(result)


def _batch_split_fsdp_reduce_scatter(
    g,
    mesh,
    src_spec,
    gathered_spec,
    pad_minor=False,
    sparse_core_id=None,
    dcn_axes: frozenset[str] | None = None,
    ep_spec: tuple[int, tuple[str, ...]] | None = None,
):
  """FSDP reduce-scatter that moves any non-major scatter dim to axis 0 before SparseCore psum_scatter.

  Workaround for TPU7x SparseCore `psum_scatter` when `scatter_dimension != 0` on 3D+ tensors
  (e.g. `self_attention.out.kernel` of shape `(heads, head_dim, emb)` sharded on `dim=2`):
  moving `dim` to axis 0 across the `compute_on` boundary guarantees a major-most `scatter_dimension=0`
  SparseCore reduce-scatter for all ranks, not only 2D.
  """
  scatter = _weight_scatter_dim(g.ndim, mesh, src_spec, ep_spec=ep_spec)
  if scatter is None or not fsdp_prefetch._is_unreduced_over(  # pylint: disable=protected-access
      g, fsdp_prefetch._expected_unreduced_axes(mesh, src_spec, scatter[1])  # pylint: disable=protected-access
  ):
    return None
  dim, ax = scatter
  eff_dcn_axes = fsdp_prefetch._dcn_mesh_axes(mesh) if dcn_axes is None else dcn_axes  # pylint: disable=protected-access
  eff_sc_id = None if any(a in eff_dcn_axes for a in ax) else sparse_core_id
  extra = fsdp_prefetch._extra_batch_axes(mesh, src_spec, ax)  # pylint: disable=protected-access
  spec = tuple(src_spec) + (None,) * (g.ndim - len(tuple(src_spec)))
  gathered = tuple(gathered_spec) + (None,) * (g.ndim - len(tuple(gathered_spec)))
  g_spec = jax.typeof(g).sharding.spec
  is_tpu = fsdp_prefetch.is_tpu_mesh(mesh)
  minor_dim = 1 - dim if pad_minor and g.ndim == 2 else None
  orig_minor = g.shape[minor_dim] if minor_dim is not None and gathered[minor_dim] is None else None
  padded_minor = (
      fsdp_prefetch._sc_rs_padded_minor_size(orig_minor) if is_tpu and orig_minor is not None else None  # pylint: disable=protected-access
  )
  if is_tpu and (padded_minor is None or padded_minor == orig_minor):
    g = fsdp_prefetch._pin_scatter_dim_major(g, dim)  # pylint: disable=protected-access

  def psum_scatter(x):
    if padded_minor is not None and padded_minor > orig_minor:
      pad_width = [(0, 0)] * x.ndim
      pad_width[minor_dim] = (0, padded_minor - orig_minor)
      x = fsdp_prefetch._pad_unreduced(x, pad_width, tuple(ax) + tuple(extra))  # pylint: disable=protected-access
      if is_tpu:
        x = fsdp_prefetch._pin_scatter_dim_major(x, dim)  # pylint: disable=protected-access
    ax_name = ax if len(ax) > 1 else ax[0]
    use_sc = eff_sc_id is not None and eff_sc_id >= 0 and x.ndim >= 2
    reshape_2d_minor = None
    if use_sc and x.ndim == 2 and (x.shape[dim] // math.prod(mesh.shape[a] for a in ax)) % 8 != 0:
      # Match fsdp_prefetch._explicit_fsdp_reduce_scatter: reshape unaligned 2D scattered sublanes to
      # [D0, 8, M // 8] before pinned SparseCore reduce-scatter to prevent coordinate scrambling.
      other_dim = 1 - dim
      if x.shape[other_dim] > 0 and x.shape[other_dim] % 8 == 0:
        reshape_2d_minor = x.shape[other_dim]
      else:
        use_sc = False
    if use_sc:
      if dim != 0:
        x = jnp.moveaxis(x, dim, 0)
      if reshape_2d_minor is not None:
        x = x.reshape((x.shape[0], 8, reshape_2d_minor // 8))
      orig_last = x.shape[-1]
      pad_last = 128 - orig_last if orig_last < 128 else 0
      if pad_last:
        pad_width = [(0, 0)] * (x.ndim - 1) + [(0, pad_last)]
        x = fsdp_prefetch._pad_unreduced(x, pad_width, tuple(ax) + tuple(extra))  # pylint: disable=protected-access
      row_major = Layout(tuple(range(x.ndim)))

      def _rs(t):
        t = with_layout_constraint(t, row_major)
        out = jax.lax.psum_scatter(t, axis_name=ax_name, scatter_dimension=0, tiled=True)
        return with_layout_constraint(out, row_major)

      x = fsdp_prefetch._on_sparse_core(_rs, eff_sc_id, x)(x)  # pylint: disable=protected-access
      if pad_last:
        x = jax.lax.slice_in_dim(x, 0, orig_last, axis=-1)
      if reshape_2d_minor is not None:
        x = x.reshape((x.shape[0], reshape_2d_minor))
      if dim != 0:
        x = jnp.moveaxis(x, 0, dim)
    else:
      x = fsdp_prefetch._on_sparse_core(  # pylint: disable=protected-access
          functools.partial(jax.lax.psum_scatter, axis_name=ax_name, scatter_dimension=dim, tiled=True),
          None,
          x,
      )(x)
    if extra:
      x = jax.lax.psum(x, extra if len(extra) > 1 else extra[0])
    if padded_minor is not None and padded_minor > orig_minor:
      x = jax.lax.slice_in_dim(x, 0, orig_minor, axis=minor_dim)
    return x

  out_spec = (
      _ep_in_and_gathered_specs(spec, g.ndim, mesh, dim, ax)[1]
      if ep_spec is not None
      else jax.sharding.PartitionSpec(*spec)
  )
  out = jax.shard_map(
      psum_scatter,
      mesh=mesh,
      in_specs=jax.sharding.PartitionSpec(
          *gathered, unreduced=frozenset(ax) | frozenset(extra), unreduced_kind=g_spec.unreduced_kind
      ),
      out_specs=out_spec,
  )(g)
  if ep_spec is not None and tuple(out_spec) != spec:
    out = jax.sharding.reshard(out, NamedSharding(mesh, P(*spec)))
  return out


def _batch_split_setup(
    graphdef,
    params_leaves,
    state_leaves,
    mb0_args_leaves,
    mb0_kwargs_leaves,
    mb1_args_leaves,
    mb1_kwargs_leaves,
    ctx: _BatchSplitCtx,
):
  """Rebuilds params/state and returns per-layer helpers + FSDP gather/RS closures."""
  is_tpu = fsdp_prefetch.is_tpu_mesh(ctx.mesh)
  eff_scan_axis = ctx.scan_axis if ctx.scan_axis != 0 and not is_tpu else 0
  if ctx.scan_axis != 0 and eff_scan_axis == 0:
    params_leaves = [
        jnp.moveaxis(p, ctx.scan_axis, 0) if getattr(p, "ndim", 0) > ctx.scan_axis else p for p in params_leaves
    ]
  params = jax.tree_util.tree_unflatten(ctx.params_treedef, params_leaves)
  state = jax.tree_util.tree_unflatten(ctx.state_treedef, state_leaves)

  if ctx.use_fsdp_prefetch:
    n_p = len(params_leaves)
    has_ep_dedup = len(ctx.ep_gather_specs) == n_p
    ep_specs = ctx.ep_gather_specs if has_ep_dedup else (None,) * n_p
    orig_dtypes = tuple(getattr(p, "dtype", None) for p in params_leaves)
    if has_ep_dedup and ctx.shard_mode != ShardMode.EXPLICIT and len(ctx.ep_layer_shardings) == n_p:
      # Keep non-deduped leaves as `None` in auto mode so we never emit `P(None, ...)` replication constraints.
      layer_shardings = [sh if sp is not None else None for sp, sh in zip(ep_specs, ctx.ep_layer_shardings)]
    elif eff_scan_axis != 0:
      layer_shardings = [_per_layer_sharding_at_axis(p, ctx.mesh, eff_scan_axis) for p in params_leaves]
    else:
      layer_shardings = [fsdp_prefetch._per_layer_sharding(p, ctx.mesh) for p in params_leaves]  # pylint: disable=protected-access
    if has_ep_dedup:
      pin_layout_flags = [
          is_tpu and sp is not None and getattr(p, "ndim", 0) >= 4 and sp[0] == p.ndim - 2
          for p, sp in zip(params_leaves, ep_specs)
      ]
    else:
      pin_layout_flags = [
          is_tpu and fsdp_prefetch._needs_minor_dim_layout_pin(p, s, ctx.mesh)  # pylint: disable=protected-access
          for p, s in zip(params_leaves, layer_shardings)
      ]
    rep_red_axes = ctx.replicated_red_axes if len(ctx.replicated_red_axes) == n_p else ((),) * n_p
    weight_prefetch = _make_weight_prefetch_ops(
        ctx.params_treedef,
        n_p,
        use_fsdp_prefetch=True,
        layer_shardings=layer_shardings,
        pin_layout_flags=pin_layout_flags,
        rep_red_axes=rep_red_axes,
        mesh=ctx.mesh,
        shard_mode=ctx.shard_mode,
        debug_sharding=ctx.debug_sharding,
        sparse_core_id=ctx.sparse_core_id,
        dcn_axes=ctx.dcn_axes,
        ep_gather_specs=ctx.ep_gather_specs,
        gather_dtypes=ctx.gather_dtypes,
    )
    gather_fn = weight_prefetch.gather_all
    gather_fn.wp = weight_prefetch

    def _restore_dtype(arr, orig_dt):
      if orig_dt is not None and jnp.issubdtype(arr.dtype, jnp.inexact) and jnp.dtype(arr.dtype) != jnp.dtype(orig_dt):
        return arr.astype(orig_dt)
      return arr

    def rs_one(g, s, tag, red_ax, ep_spec, orig_dt):
      if s is None:
        return g
      if red_ax:
        out = _batch_split_replicated_all_reduce(
            g, ctx.mesh, red_ax, sparse_core_id=ctx.sparse_core_id, dcn_axes=ctx.dcn_axes
        )
        if out is not None:
          return out
      if tag or (ep_spec is not None and ctx.shard_mode == ShardMode.EXPLICIT):
        out = _batch_split_fsdp_reduce_scatter(
            g,
            ctx.mesh,
            s.spec,
            _strip_gather_sharding(s, g.ndim, ep_spec=ep_spec).spec,
            sparse_core_id=ctx.sparse_core_id,
            dcn_axes=ctx.dcn_axes,
            ep_spec=ep_spec,
        )
        if out is not None:
          return _restore_dtype(out, orig_dt) if ep_spec is not None else out
      scatter = _weight_scatter_dim(g.ndim, ctx.mesh, s.spec, ep_spec=ep_spec)
      if (
          is_tpu
          and scatter is not None
          and fsdp_prefetch._is_unreduced_over(  # pylint: disable=protected-access
              g, fsdp_prefetch._expected_unreduced_axes(ctx.mesh, s.spec, scatter[1])  # pylint: disable=protected-access
          )
      ):
        g = fsdp_prefetch._pin_scatter_dim_major(g, scatter[0])  # pylint: disable=protected-access
      out = sharding.maybe_shard_with_name(g, s, ctx.shard_mode, debug_sharding=ctx.debug_sharding)
      return _restore_dtype(out, orig_dt) if ep_spec is not None else out

    tag_cache = {}

    def tag_flags(leaves):
      if "flags" not in tag_cache:
        flags = []
        for g, s, red_ax, ep_spec in zip(leaves, layer_shardings, rep_red_axes, ep_specs):
          if red_ax:
            eligible = fsdp_prefetch._is_unreduced_over(g, red_ax)  # pylint: disable=protected-access
          else:
            scatter = None if s is None else _weight_scatter_dim(g.ndim, ctx.mesh, s.spec, ep_spec=ep_spec)
            eligible = scatter is not None and fsdp_prefetch._is_unreduced_over(  # pylint: disable=protected-access
                g, fsdp_prefetch._expected_unreduced_axes(ctx.mesh, s.spec, scatter[1])  # pylint: disable=protected-access
            )
          flags.append(bool(ctx.defer_grad_reduce_scatter and eligible))
        tag_cache["flags"] = flags
      return tag_cache["flags"]

    def rs_fn(layer_grads, which="all"):
      leaves, treedef = jax.tree_util.tree_flatten(layer_grads)
      flags = tag_flags(leaves)
      out = [
          rs_one(g, s, tag, red_ax, ep_spec, orig_dt) if which == "all" or (which == "tagged") == tag else g
          for g, s, tag, red_ax, ep_spec, orig_dt in zip(
              leaves, layer_shardings, flags, rep_red_axes, ep_specs, orig_dtypes
          )
      ]
      return jax.tree_util.tree_unflatten(treedef, out)

    rs_fn.tag_flags = tag_flags
  else:
    weight_prefetch = _make_weight_prefetch_ops(
        ctx.params_treedef,
        len(params_leaves),
        use_fsdp_prefetch=False,
        layer_shardings=(None,) * len(params_leaves),
        pin_layout_flags=(False,) * len(params_leaves),
        rep_red_axes=((),) * len(params_leaves),
        mesh=ctx.mesh,
        shard_mode=ctx.shard_mode,
        debug_sharding=ctx.debug_sharding,
        sparse_core_id=ctx.sparse_core_id,
        dcn_axes=ctx.dcn_axes,
    )
    gather_fn = weight_prefetch.gather_all
    gather_fn.wp = weight_prefetch

    def rs_fn(layer_grads, which="all"):
      del which
      return layer_grads

    rs_fn.tag_flags = lambda leaves: [False] * len(leaves)

  def _reconstruct_call_args(d_args, d_kwargs):
    args_leaves = [s if s is not None else d for d, s in zip(d_args, ctx.static_args_leaves)]
    args_tuple = jax.tree_util.tree_unflatten(ctx.args_treedef, args_leaves)
    kwargs_leaves = [s if s is not None else d for d, s in zip(d_kwargs, ctx.static_kwargs_leaves)]
    kwargs_dict = dict(jax.tree_util.tree_unflatten(ctx.kwargs_treedef, kwargs_leaves))
    return args_tuple, kwargs_dict

  mb0_consts = (tuple(mb0_args_leaves), tuple(mb0_kwargs_leaves))
  mb1_consts = (tuple(mb1_args_leaves), tuple(mb1_kwargs_leaves))

  def _merge_layer(layer_weights, layer_state):
    w_clean, s_clean = maxtext_utils_nnx.nnx_remove_scan_axis((layer_weights, layer_state), "layers")
    return nnx.merge(graphdef, w_clean, s_clean)

  def _merge_weightless_layer(layer_state, template_w):
    # Weight-free ops (dispatch, combine, combine_bwd, finalize_bias_updates) never read parameters;
    # pass template_w (or zeros/placeholders) solely so nnx.merge builds the layer shell.
    return _merge_layer(template_w, layer_state)

  auto = ctx.auto

  def _call_layer(layer, x, d_args, d_kwargs):
    args_tuple, kwargs_dict = _reconstruct_call_args(d_args, d_kwargs)
    return layer(x, *args_tuple, **kwargs_dict)

  def attn_route_pure(x, layer_weights, layer_state, d_args, d_kwargs):
    return auto.attn_route(_merge_layer, _call_layer, x, layer_weights, layer_state, d_args, d_kwargs)

  def dispatch_pure(moe_in, route_in, layer_state, template_w, route_res=None):
    layer = _merge_weightless_layer(layer_state, template_w)
    moe_m = auto.moe(layer)
    if ctx.te_moe:
      if route_res is not None:
        return moe_m.batch_split_dispatch(moe_in, route_in, precomputed_meta=route_res)
      return moe_m.batch_split_dispatch(moe_in, route_in)
    if route_res is not None:
      return moe_m.batch_split_dispatch(
          moe_in, route_in, precomputed_meta=route_res[1], precomputed_w_recv=route_res[0], defer_dequant=True
      )
    if ctx.ragged_a2a:
      return moe_m.batch_split_dispatch(moe_in, route_in, defer_dequant=True)
    return moe_m.batch_split_dispatch(moe_in, route_in)

  def dispatch_bwd_pure(moe_in, route_in, g_x_val_ag, g_route_ag_diff, route_ag, layer_state, template_w):
    layer = _merge_weightless_layer(layer_state, template_w)
    moe_m = auto.moe(layer)
    if route_ag is not None:
      return moe_m.batch_split_dispatch_bwd(moe_in, route_in, g_x_val_ag, g_route_ag_diff, route_ag=route_ag)
    return moe_m.batch_split_dispatch_bwd(moe_in, route_in, g_x_val_ag, g_route_ag_diff)

  def experts_pure(
      moe_in_ref,
      x_val_ag,
      x_scale_ag,
      route_ag,
      layer_weights,
      layer_state,
      d_args,
      d_kwargs,
      return_wgrad_hooks=False,
      wgrad_partial_sinks=None,
  ):
    _, kwargs_dict = _reconstruct_call_args(d_args, d_kwargs)
    layer = _merge_layer(layer_weights, layer_state)
    dec_tok = kwargs_dict.get("decoder_input_tokens")
    if ctx.te_moe:
      sink_kwargs = {} if wgrad_partial_sinks is None else {"wgrad_partial_sinks": wgrad_partial_sinks}
      return auto.moe(layer).batch_split_experts(
          moe_in_ref,
          x_val_ag,
          x_scale_ag,
          route_ag,
          input_ids=dec_tok,
          return_wgrad_hooks=return_wgrad_hooks,
          fsdp_weights_prefetched=ctx.use_fsdp_prefetch,
          **sink_kwargs,
      )
    return auto.moe(layer).batch_split_experts(
        moe_in_ref, x_val_ag, x_scale_ag, route_ag, input_ids=dec_tok, return_wgrad_hooks=return_wgrad_hooks
    )

  def wgrad_partial_sds_pure(layer_weights, layer_state):
    """`(wi, wo)` unreduced expert weight-grad partial specs (TE MoE with cross-rank wgrad reduction), or None."""
    if not ctx.te_moe:
      return None
    moe_m = auto.moe(_merge_layer(layer_weights, layer_state))
    sds_fn = getattr(moe_m, "batch_split_wgrad_partial_sds", None)
    return None if sds_fn is None else sds_fn(fsdp_weights_prefetched=ctx.use_fsdp_prefetch)

  def shared_pure(moe_in, layer_weights, layer_state):
    return auto.shared(moe_in, layer_weights, layer_state)

  def combine_pure(y_partial, moe_in_ref, route_ag, layer_state, template_w):
    layer = _merge_weightless_layer(layer_state, template_w)
    moe_m = auto.moe(layer)
    if route_ag is not None:
      if ctx.te_moe:
        out_sh = auto.moe_out_sharding()
        if out_sh is not None:
          return moe_m.batch_split_combine(y_partial, moe_in_ref, route_ag=route_ag, out_sharding=out_sh)
        return moe_m.batch_split_combine(y_partial, moe_in_ref, route_ag=route_ag)
      return moe_m.batch_split_combine(y_partial, moe_in_ref, route_ag=route_ag, prequantized=True)
    return moe_m.batch_split_combine(y_partial, moe_in_ref)

  def quantize_combine_pure(y_partial, moe_in_ref, layer_state, template_w):
    if not ctx.ragged_a2a:
      return y_partial
    layer = _merge_weightless_layer(layer_state, template_w)
    return batch_split_ragged.quantize_combine_input(auto.moe(layer), y_partial, moe_in_ref)

  def combine_bwd_pure(g_out, moe_in_ref, route_ag, layer_state, template_w):
    layer = _merge_weightless_layer(layer_state, template_w)
    moe_m = auto.moe(layer)
    if route_ag is not None:
      if ctx.te_moe:
        return moe_m.batch_split_combine_bwd(g_out, moe_in_ref, route_ag=route_ag)
      return moe_m.batch_split_combine_bwd(g_out, moe_in_ref, route_ag=route_ag, defer_dequant=True)
    return moe_m.batch_split_combine_bwd(g_out, moe_in_ref, defer_dequant=True)

  def finalize_bias_pure(summed_counts, layer_state, template_w):
    if summed_counts is None:
      return None
    layer = _merge_weightless_layer(layer_state, template_w)
    return auto.moe(layer).batch_split_finalize_bias_updates(summed_counts)

  return (
      params,
      state,
      gather_fn,
      rs_fn,
      mb0_consts,
      mb1_consts,
      attn_route_pure,
      dispatch_pure,
      dispatch_bwd_pure,
      experts_pure,
      shared_pure,
      combine_pure,
      combine_bwd_pure,
      finalize_bias_pure,
      quantize_combine_pure,
      wgrad_partial_sds_pure,
  )


def _like_sharding(g, ref):
  """Reshards cotangent `g` to the explicit sharding of primal `ref` when they differ (no-op otherwise).

  The weight-free dispatch backward returns the `moe_in` cotangent in its own (batch, length) layout; under explicit
  tensor parallelism the primal `moe_in` also carries `embed` on `tensor`, and the attention/route backward needs
  the cotangent in the primal's sharding.
  """
  ref_s = (
      getattr(ref, "sharding", None)
      if isinstance(ref, jax.ShapeDtypeStruct)
      else getattr(jax.typeof(ref), "sharding", None)
  )
  g_s = getattr(jax.typeof(g), "sharding", None)
  if not isinstance(ref_s, NamedSharding) or not isinstance(g_s, NamedSharding) or ref_s.spec == g_s.spec:
    return g
  if any(t != jax.sharding.AxisType.Explicit for t in getattr(ref_s.mesh, "axis_types", ())):
    return g
  return jax.sharding.reshard(g, ref_s.spec)


def _to_sds(x) -> jax.ShapeDtypeStruct:
  if isinstance(x, jax.ShapeDtypeStruct):
    return x
  sharding_attr = getattr(jax.typeof(x), "sharding", getattr(x, "sharding", None))
  if sharding_attr is not None:
    return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding_attr)
  return jax.ShapeDtypeStruct(x.shape, x.dtype)


def _norm_pspec_dims(spec, ndim: int) -> tuple:
  dims = tuple(getattr(spec, "partitions", spec))
  return dims + (None,) * (ndim - len(dims))


def _hook_matches_cotangent(hook, target_sds) -> bool:
  """Returns True if `hook` can legally receive `target_sds` as a VJP cotangent."""
  if hook.shape != target_sds.shape or hook.dtype != target_sds.dtype:
    return False
  h_sh = getattr(jax.typeof(hook), "sharding", None) or getattr(hook, "sharding", None)
  t_sh = getattr(target_sds, "sharding", None)
  if h_sh is None or t_sh is None:
    return True
  h_spec = getattr(h_sh, "spec", None)
  t_spec = getattr(t_sh, "spec", None)
  if h_spec is None or t_spec is None:
    return True
  ndim = len(hook.shape)
  return (
      _norm_pspec_dims(h_spec, ndim) == _norm_pspec_dims(t_spec, ndim)
      and getattr(h_spec, "reduced", frozenset()) == getattr(t_spec, "unreduced", frozenset())
      and getattr(h_spec, "unreduced", frozenset()) == getattr(t_spec, "reduced", frozenset())
  )


def _partial_carrier_matches(carrier, partial_sds) -> bool:
  """Returns True if a TE expert wgrad carrier can receive a `partial_sds` cotangent.

  Shape and dtype must match; the sharding spec is only compared on Explicit meshes, since Auto-mode avals carry
  no sharding spec (the carrier and the partial are pinned to the same spec by the experts implementation).
  """
  if carrier.shape != partial_sds.shape or carrier.dtype != partial_sds.dtype:
    return False
  c_sh = getattr(jax.typeof(carrier), "sharding", None)
  if any(t == jax.sharding.AxisType.Explicit for t in getattr(getattr(c_sh, "mesh", None), "axis_types", ())):
    return _hook_matches_cotangent(carrier, partial_sds)
  return True


@dataclass(frozen=True)
class _WeightPrefetchOps:
  """Splits per-layer params into FSDP-prefetched carried leaves vs locally sliced leaves."""

  carry_mask: tuple[bool, ...]
  carried_indices: tuple[int, ...]
  local_indices: tuple[int, ...]
  extract_carried: Callable
  extract_local: Callable
  gather_carried: Callable
  merge_layer: Callable
  gather_all: Callable


def _make_weight_prefetch_ops(
    params_treedef,
    n_leaves: int,
    *,
    use_fsdp_prefetch: bool,
    layer_shardings: Sequence[Any],
    pin_layout_flags: Sequence[bool],
    rep_red_axes: Sequence[tuple[str, ...]],
    mesh,
    shard_mode: ShardMode,
    debug_sharding: bool,
    sparse_core_id: int | None,
    dcn_axes: frozenset[str],
    ep_gather_specs: Sequence[tuple[int, tuple[str, ...]] | None] = (),
    gather_dtypes: Sequence[Any] = (),
) -> _WeightPrefetchOps:
  """Builds carry/local weight prefetch helpers for one scanned decoder stack.

  Only leaves that actually undergo an FSDP all-gather prefetch are carried across scan
  iterations. Replicated/non-FSDP leaves (and all leaves when `use_fsdp_prefetch=False`)
  are sliced at the current layer index inside each iteration, avoiding redundant loop-carry
  copies and carry-buffer aliasing hazards.
  """
  has_ep_dedup = len(ep_gather_specs) == n_leaves
  if use_fsdp_prefetch and has_ep_dedup:
    carry_mask = tuple((not red_ax) and (sp is not None) for sp, red_ax in zip(ep_gather_specs, rep_red_axes))
  elif use_fsdp_prefetch:
    carry_mask = tuple(
        (not red_ax)
        and (
            fsdp_prefetch._has_fsdp_axes(s.spec, mesh)  # pylint: disable=protected-access
            if s is not None
            else shard_mode != ShardMode.EXPLICIT
        )
        for s, red_ax in zip(layer_shardings, rep_red_axes)
    )
  else:
    carry_mask = (False,) * n_leaves

  carried_indices = tuple(i for i, c in enumerate(carry_mask) if c)
  local_indices = tuple(i for i, c in enumerate(carry_mask) if not c)

  def _transform_one(idx: int, x):
    if not use_fsdp_prefetch:
      return x
    red_ax = rep_red_axes[idx]
    if red_ax:
      x = _cast_replicated_reduced(x, mesh, red_ax)
    elif has_ep_dedup:
      ep_sp = ep_gather_specs[idx]
      if ep_sp is not None:
        g_dt = gather_dtypes[idx] if idx < len(gather_dtypes) else None
        x = _gather_weight_leaf(
            x,
            mesh,
            shard_mode,
            debug_sharding,
            src_sharding=layer_shardings[idx],
            sparse_core_id=sparse_core_id,
            dcn_axes=dcn_axes,
            ep_spec=ep_sp,
            gather_dtype=g_dt,
        )
    else:
      x = fsdp_prefetch._apply_sharding_hint(  # pylint: disable=protected-access
          x, mesh, shard_mode, debug_sharding, sparse_core_id=sparse_core_id, dcn_axes=dcn_axes
      )
    if pin_layout_flags[idx]:
      x = with_layout_constraint(x, Layout(tuple(range(x.ndim))))
    return x

  def extract_carried(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return tuple(leaves[i] for i in carried_indices)

  def extract_local(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return tuple(leaves[i] for i in local_indices)

  def gather_carried(carried_vals):
    return tuple(_transform_one(idx, x) for idx, x in zip(carried_indices, carried_vals))

  def merge_layer(carried_vals, local_raw_vals):
    out: list[Any] = [None] * n_leaves
    for idx, val in zip(carried_indices, carried_vals):
      out[idx] = val
    for idx, raw in zip(local_indices, local_raw_vals):
      out[idx] = _transform_one(idx, raw)
    return jax.tree_util.tree_unflatten(params_treedef, out)

  def gather_all(layer_params):
    return merge_layer(gather_carried(extract_carried(layer_params)), extract_local(layer_params))

  return _WeightPrefetchOps(
      carry_mask=carry_mask,
      carried_indices=carried_indices,
      local_indices=local_indices,
      extract_carried=extract_carried,
      extract_local=extract_local,
      gather_carried=gather_carried,
      merge_layer=merge_layer,
      gather_all=gather_all,
  )


def _build_captured_bwd_bundle(
    *,
    x_sample,
    w_sample,
    s_sample,
    d_args_sample,
    d_kwargs_sample,
    attn_route_pure,
    dispatch_pure,
    dispatch_bwd_pure,
    experts_pure,
    shared_pure,
    combine_bwd_pure,
    remat_policy: Any = None,
    prevent_cse: bool = True,
    ragged_a2a: bool = False,
    te_moe: bool = False,
    wgrad_partial_sds_pure: Callable | None = None,
    te_wgrad_single_reduce: bool = False,
    te_dense_single_reduce: bool = False,
    attn_remat_policy: Any = None,
) -> _CapturedBwdBundle:
  """Traces all backward (and remat-saved forward) sub-functions once during forward."""
  use_route_res = ragged_a2a or te_moe
  exp_preserve_names = _TE_MOE_PRESERVE_CHECKPOINT_NAMES if te_moe else frozenset()

  def _probe_fwd(x_, w_, s_, da_, dk_):
    hs, m_in, r_in, s_lb = attn_route_pure(x_, w_, s_, da_, dk_)
    xv, xs, r_ag = dispatch_pure(m_in, r_in, s_, w_)
    y_p, e_lb, _ = experts_pure(m_in, xv, xs, r_ag, w_, s_, da_, dk_)
    return hs, m_in, r_in, s_lb, xv, xs, r_ag, y_p, e_lb

  (
      h_skip_sample,
      moe_in_sample,
      route_in_sample,
      seq_lb_sample,
      x_val_ag_sample,
      x_scale_ag_sample,
      route_ag_sample,
      _y_part_sample,
      exp_lb_sample,
  ) = jax.eval_shape(_probe_fwd, x_sample, w_sample, s_sample, d_args_sample, d_kwargs_sample)

  w_leaves_all, w_treedef = jax.tree_util.tree_flatten(w_sample)
  s_leaves_all, s_treedef = jax.tree_util.tree_flatten(s_sample)
  n_w = len(w_leaves_all)

  route_in_diff, route_in_nondiff, route_in_mask, route_in_treedef = _split_inexact(route_in_sample)
  route_ag_diff, route_ag_nondiff, route_ag_mask, route_ag_treedef = _split_inexact(route_ag_sample)
  has_seq_lb = seq_lb_sample is not None
  has_exp_lb = exp_lb_sample is not None
  has_x_scale = x_scale_ag_sample is not None

  # 1. Discover which weight leaves each sub-function reads so each VJP differentiates only its own weights.
  def _attn_probe(x, w_l, s_l, da, dk):
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_l)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    return attn_route_pure(x, w_t, s_t, da, dk)

  attn_probe_jaxpr = jax.make_jaxpr(_attn_probe)(x_sample, w_leaves_all, s_leaves_all, d_args_sample, d_kwargs_sample)
  attn_w_indices = _used_var_indices(attn_probe_jaxpr, slice(1, 1 + n_w))

  def _exp_probe(m_ref, xv, xs, r_diff, r_nd, w_l, s_l, da, dk):
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_l)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    r_ag = _merge_inexact(r_diff, r_nd, route_ag_mask, route_ag_treedef)
    y_p, e_lb, _ = experts_pure(m_ref, xv, xs, r_ag, w_t, s_t, da, dk)
    return (y_p, e_lb) if has_exp_lb else (y_p,)

  exp_probe_prefix = 1 + 1 + (1 if has_x_scale else 0) + len(route_ag_diff) + len(route_ag_nondiff)
  exp_probe_jaxpr = jax.make_jaxpr(_exp_probe)(
      moe_in_sample,
      x_val_ag_sample,
      x_scale_ag_sample,
      route_ag_diff,
      route_ag_nondiff,
      w_leaves_all,
      s_leaves_all,
      d_args_sample,
      d_kwargs_sample,
  )
  exp_w_indices = _used_var_indices(exp_probe_jaxpr, slice(exp_probe_prefix, exp_probe_prefix + n_w))

  def _shared_probe(m_in, w_l, s_l):
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_l)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    return shared_pure(m_in, w_t, s_t)

  shared_probe_jaxpr = jax.make_jaxpr(_shared_probe)(moe_in_sample, w_leaves_all, s_leaves_all)
  shared_w_indices = _used_var_indices(shared_probe_jaxpr, slice(1, 1 + n_w))

  def _substitute_weights(w_sub, indices):
    merged = list(w_leaves_all)
    for idx, val in zip(indices, w_sub):
      merged[idx] = val
    return jax.tree_util.tree_unflatten(w_treedef, merged)

  # 2. Trace combine_bwd_jaxpr: (g_out, moe_in_ref[, route_ag_leaves], s_leaves) -> g_y_partial or (qval, scale)
  route_ag_leaves_sample = tuple(jax.tree_util.tree_leaves(route_ag_sample)) if use_route_res else ()

  def _combine_bwd_fn(g_out, m_ref, r_ag_leaves, s_l):
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)
    r_ag = jax.tree_util.tree_unflatten(route_ag_treedef, r_ag_leaves) if use_route_res else None
    return combine_bwd_pure(g_out, m_ref, r_ag, s_t, w_t)

  g_x_sds = _to_sds(x_sample)
  if use_route_res:
    combine_bwd_jaxpr = jax.make_jaxpr(_combine_bwd_fn)(g_x_sds, moe_in_sample, route_ag_leaves_sample, s_leaves_all)
  else:
    combine_bwd_jaxpr = jax.make_jaxpr(lambda g_out, m_ref, s_l: _combine_bwd_fn(g_out, m_ref, (), s_l))(
        g_x_sds, moe_in_sample, s_leaves_all
    )
  has_deferred_combine_bwd = len(combine_bwd_jaxpr.out_avals) == 2
  if has_deferred_combine_bwd:
    qval_sds = _aval_to_sds(combine_bwd_jaxpr.out_avals[0])
    g_y_part_sds = jax.ShapeDtypeStruct(
        qval_sds.shape, _y_part_sample.dtype, sharding=getattr(qval_sds, "sharding", None)
    )
  else:
    g_y_part_sds = _aval_to_sds(combine_bwd_jaxpr.out_avals[0])

  # 3. Trace experts_subfn (mb1 in F4->B4, and mb0 fallback) under `remat_policy`.
  w_exp_sample = tuple(w_leaves_all[i] for i in exp_w_indices)
  g_exp_lb_sds = _to_sds(exp_lb_sample) if has_exp_lb else None

  def _exp_diff_and_aux(d_args, o_args):
    if has_x_scale:
      xv_, xs_, rd_, ws_ = d_args
    else:
      xv_, rd_, ws_ = d_args
      xs_ = None
    m_ref_, r_nd_, s_l_, da_, dk_ = o_args
    w_t = _substitute_weights(ws_, exp_w_indices)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
    r_ag = _merge_inexact(rd_, r_nd_, route_ag_mask, route_ag_treedef)
    y_p, e_lb, cnt = experts_pure(m_ref_, xv_, xs_, r_ag, w_t, s_t, da_, dk_)
    d_outs = (y_p, e_lb) if has_exp_lb else (y_p,)
    return d_outs, cnt

  exp_diff_samples = (
      (x_val_ag_sample, x_scale_ag_sample, route_ag_diff, w_exp_sample)
      if has_x_scale
      else (x_val_ag_sample, route_ag_diff, w_exp_sample)
  )
  exp_other_samples = (moe_in_sample, route_ag_nondiff, s_leaves_all, d_args_sample, d_kwargs_sample)
  exp_cot_samples = (g_y_part_sds, g_exp_lb_sds) if has_exp_lb else (g_y_part_sds,)
  experts_subfn = _trace_remat_subfn(
      _exp_diff_and_aux,
      exp_diff_samples,
      exp_other_samples,
      exp_cot_samples,
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
      preserve_named_inputs=exp_preserve_names,
  )

  # Extract exact cotangent avals for dispatch_bwd directly from experts_subfn.bwd_jaxpr outputs!
  exp_bwd_out_sds = jax.tree_util.tree_unflatten(
      experts_subfn.bwd_out_treedef, [_aval_to_sds(a) for a in experts_subfn.bwd_jaxpr.out_avals]
  )
  if has_x_scale:
    g_x_val_ag_sds, _, g_route_ag_diff_sds, exp_bwd_dw_sds = exp_bwd_out_sds
  else:
    g_x_val_ag_sds, g_route_ag_diff_sds, exp_bwd_dw_sds = exp_bwd_out_sds

  # 3b. Optional in-place expert wgrad accumulation (`tgmm_v2` `partial_sum` via `return_wgrad_hooks`).
  # TE MoE layouts that reduce expert weight grads across ranks (FSDP and/or data > 1) instead accumulate one
  # reduction per layer: mb1's experts backward emits its unreduced `(wi, wo)` partials (via zero "sink" inputs)
  # and mb0's experts backward adds them through its hooks before the single `psum` / `psum_scatter`.
  wgrad_part_sds = None
  if te_moe and te_wgrad_single_reduce and wgrad_partial_sds_pure is not None:
    part_sds = wgrad_partial_sds_pure(w_sample, s_sample)
    wgrad_part_sds = tuple(part_sds) if part_sds else None
  probe_box: dict[str, tuple[int, ...]] = {"sub_indices": ()}

  def _probe_acc_hooks(m_ref, xv, xs, r_diff, r_nd, w_sub, s_l, da, dk):
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    w_t = _substitute_weights(w_sub, exp_w_indices)
    r_ag = _merge_inexact(r_diff, r_nd, route_ag_mask, route_ag_treedef)
    _, _, _, hooks = experts_pure(m_ref, xv, xs, r_ag, w_t, s_t, da, dk, return_wgrad_hooks=True)
    if not hooks or (wgrad_part_sds is not None and len(hooks) != len(wgrad_part_sds)):
      return ()
    id_to_sub_idx = {id(t): idx for idx, t in enumerate(w_sub)}
    sub_indices = []
    seen = set()
    for hook_pos, (param_tracer, hook) in enumerate(hooks):
      sub_idx = id_to_sub_idx.get(id(param_tracer))
      if sub_idx is None or sub_idx in seen:
        return ()
      if wgrad_part_sds is None:
        matches = _hook_matches_cotangent(hook, exp_bwd_dw_sds[sub_idx])
      else:
        matches = _partial_carrier_matches(hook, wgrad_part_sds[hook_pos])
      if not matches:
        return ()
      seen.add(sub_idx)
      sub_indices.append(sub_idx)
    probe_box["sub_indices"] = tuple(sub_indices)
    return ()

  if not te_moe or wgrad_part_sds is not None:
    jax.eval_shape(
        _probe_acc_hooks,
        moe_in_sample,
        x_val_ag_sample,
        x_scale_ag_sample,
        route_ag_diff,
        route_ag_nondiff,
        w_exp_sample,
        s_leaves_all,
        d_args_sample,
        d_kwargs_sample,
    )
  exp_accum_sub_indices = probe_box["sub_indices"]
  if not exp_accum_sub_indices:
    wgrad_part_sds = None
  experts_acc_subfn = None
  experts_sink_subfn = None
  if exp_accum_sub_indices:
    if wgrad_part_sds is not None:
      dw_accum_sds = wgrad_part_sds
    else:
      dw_accum_sds = tuple(exp_bwd_dw_sds[j] for j in exp_accum_sub_indices)

    def _exp_acc_diff_and_aux(d_args, o_args):
      if has_x_scale:
        xv_, xs_, rd_, ws_ = d_args
      else:
        xv_, rd_, ws_ = d_args
        xs_ = None
      m_ref_, r_nd_, s_l_, da_, dk_ = o_args
      w_t = _substitute_weights(ws_, exp_w_indices)
      s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
      r_ag = _merge_inexact(rd_, r_nd_, route_ag_mask, route_ag_treedef)
      y_p, e_lb, cnt, hooks = experts_pure(m_ref_, xv_, xs_, r_ag, w_t, s_t, da_, dk_, return_wgrad_hooks=True)
      hook_vals = tuple(h for _, h in hooks)
      d_outs = (y_p, e_lb, hook_vals) if has_exp_lb else (y_p, hook_vals)
      return d_outs, cnt

    exp_acc_cot_samples = (g_y_part_sds, g_exp_lb_sds, dw_accum_sds) if has_exp_lb else (g_y_part_sds, dw_accum_sds)
    experts_acc_subfn = _trace_remat_subfn(
        _exp_acc_diff_and_aux,
        exp_diff_samples,
        exp_other_samples,
        exp_acc_cot_samples,
        remat_policy=remat_policy,
        prevent_cse=prevent_cse,
        fwd_keep_diff_count=2 if has_exp_lb else 1,
        preserve_named_inputs=exp_preserve_names,
    )

    if wgrad_part_sds is not None:

      def _exp_sink_diff_and_aux(d_args, o_args):
        *core_args, sinks_ = d_args
        if has_x_scale:
          xv_, xs_, rd_, ws_ = core_args
        else:
          xv_, rd_, ws_ = core_args
          xs_ = None
        m_ref_, r_nd_, s_l_, da_, dk_ = o_args
        w_t = _substitute_weights(ws_, exp_w_indices)
        s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
        r_ag = _merge_inexact(rd_, r_nd_, route_ag_mask, route_ag_treedef)
        y_p, e_lb, cnt = experts_pure(m_ref_, xv_, xs_, r_ag, w_t, s_t, da_, dk_, wgrad_partial_sinks=tuple(sinks_))
        d_outs = (y_p, e_lb) if has_exp_lb else (y_p,)
        return d_outs, cnt

      experts_sink_subfn = _trace_remat_subfn(
          _exp_sink_diff_and_aux,
          (*exp_diff_samples, wgrad_part_sds),
          exp_other_samples,
          exp_cot_samples,
          remat_policy=remat_policy,
          prevent_cse=prevent_cse,
          preserve_named_inputs=exp_preserve_names,
      )

  # 4. Trace dispatch_fwd_jaxpr & explicit SC0 dispatch_bwd_jaxpr:
  if use_route_res:
    route_res_sample = _extract_route_residual(route_ag_sample, te_moe=te_moe)
    route_res_leaves_sample, route_res_treedef = jax.tree_util.tree_flatten(route_res_sample)
    route_ag_sds = jax.tree.map(_to_sds, route_ag_sample)

    def _dispatch_fwd_ragged_fn(m_in, r_diff, r_nd, r_res_leaves, s_l):
      s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
      w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)
      r_in = _merge_inexact(r_diff, r_nd, route_in_mask, route_in_treedef)
      r_res = jax.tree_util.tree_unflatten(route_res_treedef, r_res_leaves)
      xv, xs, r_ag = dispatch_pure(m_in, r_in, s_t, w_t, route_res=r_res)
      r_ag_d, r_ag_nd, _, _ = _split_inexact(r_ag)
      return (xv, xs, r_ag_d), r_ag_nd

    dispatch_fwd_jaxpr = jax.make_jaxpr(_dispatch_fwd_ragged_fn)(
        moe_in_sample, route_in_diff, route_in_nondiff, route_res_leaves_sample, s_leaves_all
    )
  else:
    route_res_treedef = None
    route_ag_sds = None

    def _dispatch_fwd_fn(m_in, r_diff, r_nd, s_l):
      s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
      w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)
      r_in = _merge_inexact(r_diff, r_nd, route_in_mask, route_in_treedef)
      xv, xs, r_ag = dispatch_pure(m_in, r_in, s_t, w_t)
      r_ag_d, r_ag_nd, _, _ = _split_inexact(r_ag)
      return (xv, xs, r_ag_d), r_ag_nd

    dispatch_fwd_jaxpr = jax.make_jaxpr(_dispatch_fwd_fn)(moe_in_sample, route_in_diff, route_in_nondiff, s_leaves_all)
  skip_dispatch_remat = _should_skip_dispatch_remat(
      ragged_a2a=ragged_a2a,
      has_x_scale=has_x_scale,
      x_val_ag_sample=x_val_ag_sample,
      x_scale_ag_sample=x_scale_ag_sample,
      experts_subfn=experts_subfn,
      experts_acc_subfn=experts_acc_subfn,
      te_moe=te_moe,
  )
  if skip_dispatch_remat and experts_sink_subfn is not None:
    invar_end = 2 if has_x_scale else 1
    skip_dispatch_remat = experts_sink_subfn.has_saved and not _used_var_indices(
        experts_sink_subfn.bwd_jaxpr, slice(0, invar_end)
    )
  x_val_ag_sds = _to_sds(x_val_ag_sample) if skip_dispatch_remat else None
  x_scale_ag_sds = _to_sds(x_scale_ag_sample) if (skip_dispatch_remat and has_x_scale) else None

  def _dispatch_bwd_fn(m_in, r_diff, r_nd, g_xv, g_rag_d, r_ag_leaves, s_l):
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)
    r_in = _merge_inexact(r_diff, r_nd, route_in_mask, route_in_treedef)
    r_ag = jax.tree_util.tree_unflatten(route_ag_treedef, r_ag_leaves) if use_route_res else None
    return dispatch_bwd_pure(m_in, r_in, g_xv, g_rag_d, r_ag, s_t, w_t)

  if use_route_res:
    dispatch_bwd_jaxpr = jax.make_jaxpr(_dispatch_bwd_fn)(
        moe_in_sample,
        route_in_diff,
        route_in_nondiff,
        g_x_val_ag_sds,
        g_route_ag_diff_sds,
        route_ag_leaves_sample,
        s_leaves_all,
    )
  else:
    dispatch_bwd_jaxpr = jax.make_jaxpr(
        lambda m_in, r_diff, r_nd, g_xv, g_rag_d, s_l: _dispatch_bwd_fn(m_in, r_diff, r_nd, g_xv, g_rag_d, (), s_l)
    )(moe_in_sample, route_in_diff, route_in_nondiff, g_x_val_ag_sds, g_route_ag_diff_sds, s_leaves_all)
  # The attention/route backward takes the `moe_in` cotangent in `moe_in`'s own sharding (see `_like_sharding`).
  g_moe_in_sds = _to_sds(moe_in_sample)
  g_route_in_diff_sds = tuple(_aval_to_sds(a) for a in dispatch_bwd_jaxpr.out_avals[1:])

  # 5. Trace shared_subfn under `remat_policy`.
  w_shared_sample = tuple(w_leaves_all[i] for i in shared_w_indices)

  def _shared_diff_and_aux(d_args, o_args):
    m_, ws_ = d_args
    (s_l_,) = o_args
    w_t = _substitute_weights(ws_, shared_w_indices)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
    return shared_pure(m_, w_t, s_t), ()

  shared_subfn = _trace_remat_subfn(
      _shared_diff_and_aux,
      (moe_in_sample, w_shared_sample),
      (s_leaves_all,),
      g_x_sds,
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
  )

  # 6. Trace attn_route_subfn under `remat_policy`.
  w_attn_sample = tuple(w_leaves_all[i] for i in attn_w_indices)
  g_h_skip_sds = _to_sds(h_skip_sample)
  g_seq_lb_sds = _to_sds(seq_lb_sample) if has_seq_lb else None

  def _attn_diff_and_aux(d_args, o_args):
    x_, ws_ = d_args
    s_l_, da_, dk_ = o_args
    w_t = _substitute_weights(ws_, attn_w_indices)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
    h_skip, m_in, r_in, s_lb = attn_route_pure(x_, w_t, s_t, da_, dk_)
    r_d, r_nd, _, _ = _split_inexact(r_in)
    d_outs = (h_skip, m_in, r_d, s_lb) if has_seq_lb else (h_skip, m_in, r_d)
    return d_outs, r_nd

  attn_cot_samples = (
      (g_h_skip_sds, g_moe_in_sds, g_route_in_diff_sds, g_seq_lb_sds)
      if has_seq_lb
      else (g_h_skip_sds, g_moe_in_sds, g_route_in_diff_sds)
  )
  attn_policy = attn_remat_policy if attn_remat_policy is not None else remat_policy
  attn_route_subfn = _trace_remat_subfn(
      _attn_diff_and_aux,
      (x_sample, w_attn_sample),
      (s_leaves_all, d_args_sample, d_kwargs_sample),
      attn_cot_samples,
      remat_policy=attn_policy,
      prevent_cse=prevent_cse,
  )

  # 7. Single-reduction prefetched FP8 denses: mb0 accumulate / mb1 sink variants of attention/route and shared.
  attn_dense = shared_dense = (None, None, (), None)
  if te_dense_single_reduce:
    shared_dense = _trace_dense_single_reduce_variants(
        _shared_diff_and_aux,
        (moe_in_sample, w_shared_sample),
        (s_leaves_all,),
        g_x_sds,
        remat_policy=remat_policy,
        prevent_cse=prevent_cse,
    )
    attn_dense = _trace_dense_single_reduce_variants(
        _attn_diff_and_aux,
        (x_sample, w_attn_sample),
        (s_leaves_all, d_args_sample, d_kwargs_sample),
        attn_cot_samples,
        remat_policy=attn_policy,
        prevent_cse=prevent_cse,
    )
    n_attn, n_shared = len(attn_dense[2]), len(shared_dense[2])
    max_logging.info(
        f"enable_batch_split: te_fp8_prefetch_dense shares {n_attn} attention and {n_shared} shared-expert FP8 kernel"
        " prefetch(es) per layer between the two microbatches."
    )
    if n_attn + n_shared == 0:
      max_logging.warning(
          "enable_batch_split: te_fp8_prefetch_dense found no FP8 kernel prefetch in the attention/shared layer"
          " regions; each microbatch keeps its own kernel all-gather and weight-gradient reduce-scatter."
      )

  if remat_policy is not None:
    exp0_subfn = experts_acc_subfn if experts_acc_subfn is not None else experts_subfn
    exp1_subfn = experts_sink_subfn if experts_sink_subfn is not None else experts_subfn
    all_saved_sds = (
        *attn_route_subfn.saved_sds,
        *attn_route_subfn.saved_sds,
        *exp0_subfn.saved_sds,
        *exp1_subfn.saved_sds,
        *shared_subfn.saved_sds,
        *shared_subfn.saved_sds,
    )
    saved_bytes = sum(s.size * s.dtype.itemsize for s in all_saved_sds)
    max_logging.info(
        f"enable_batch_split: remat_policy saves {len(all_saved_sds)} residual leaf(s) per layer across mb0+mb1"
        f" (attn={len(attn_route_subfn.saved_sds)}x2, exp={len(exp0_subfn.saved_sds)}+{len(exp1_subfn.saved_sds)},"
        f" shared={len(shared_subfn.saved_sds)}x2; {saved_bytes / 2**20:.1f} MiB global shape/layer)."
    )

  return _CapturedBwdBundle(
      attn_w_indices=attn_w_indices,
      exp_w_indices=exp_w_indices,
      exp_accum_sub_indices=exp_accum_sub_indices,
      shared_w_indices=shared_w_indices,
      route_in_mask=route_in_mask,
      route_in_treedef=route_in_treedef,
      route_ag_mask=route_ag_mask,
      route_ag_treedef=route_ag_treedef,
      has_seq_lb=has_seq_lb,
      has_exp_lb=has_exp_lb,
      has_x_scale=has_x_scale,
      has_deferred_combine_bwd=has_deferred_combine_bwd,
      attn_route_subfn=attn_route_subfn,
      experts_subfn=experts_subfn,
      experts_acc_subfn=experts_acc_subfn,
      shared_subfn=shared_subfn,
      dispatch_fwd=dispatch_fwd_jaxpr,
      dispatch_bwd=dispatch_bwd_jaxpr,
      combine_bwd=combine_bwd_jaxpr,
      route_res_treedef=route_res_treedef,
      route_ag_sds=route_ag_sds,
      skip_dispatch_remat=skip_dispatch_remat,
      x_val_ag_sds=x_val_ag_sds,
      x_scale_ag_sds=x_scale_ag_sds,
      experts_sink_subfn=experts_sink_subfn,
      wgrad_part_sds=wgrad_part_sds,
      attn_dense_acc_subfn=attn_dense[0],
      attn_dense_sink_subfn=attn_dense[1],
      attn_dense_carriers=attn_dense[2],
      shared_dense_acc_subfn=shared_dense[0],
      shared_dense_sink_subfn=shared_dense[1],
      shared_dense_carriers=shared_dense[2],
      attn_dense_prefetch=attn_dense[3],
      shared_dense_prefetch=shared_dense[3],
  )


def _eval_jaxpr_flat(closed_jaxpr, *args):
  flat_args = jax.tree_util.tree_leaves(args)
  return jax.core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.literals, *flat_args)


def _dense_prefetch(bundle: _CapturedBwdBundle, w_leaves, s_k, da, dk):
  """One layer's prefetched FP8 dense kernels `(attn_flat, shared_flat)`, or None without shared-prefetch denses.

  Each `*_flat` is `(data_0, scale_inv_0, data_1, ...)` in the sub-function's kernel-prefetch call order, shared by
  both microbatches' dense variants (one FP8 quantize + all-gather per kernel per layer).
  """
  if bundle.attn_dense_prefetch is None and bundle.shared_dense_prefetch is None:
    return None
  s_l = jax.tree_util.tree_leaves(s_k)
  attn = ()
  if bundle.attn_dense_prefetch is not None:
    w_sub = tuple(w_leaves[i] for i in bundle.attn_w_indices)
    attn = tuple(_eval_jaxpr_flat(bundle.attn_dense_prefetch, w_sub, (s_l, da, dk)))
  shared = ()
  if bundle.shared_dense_prefetch is not None:
    w_sub = tuple(w_leaves[i] for i in bundle.shared_w_indices)
    shared = tuple(_eval_jaxpr_flat(bundle.shared_dense_prefetch, w_sub, (s_l,)))
  return attn, shared


def _combine_layer_lb(seq_lb_0, seq_lb_1, exp_lb_0, exp_lb_1, lb_weights=None):
  """Combines the two microbatch load-balance losses into the full-batch loss.

  `lb_weights` is None (equal halves: the loss is a mean over equally many sequences per microbatch) or the
  `(w0, w1)` from `make_lb_microbatch_weights_fn` when a `token_mask` excludes padding: the masked loss of each
  microbatch is a mean over its own valid sequences, so the full-batch mean weights them by their valid counts.
  """
  w0, w1 = (0.5, 0.5) if lb_weights is None else (lb_weights[0], lb_weights[1])
  if seq_lb_0 is not None:
    return w0 * seq_lb_0 + w1 * seq_lb_1
  if exp_lb_0 is not None:
    return w0 * exp_lb_0 + w1 * exp_lb_1
  return None


def _split_experts_aux(aux):
  """Returns `(expert_counts, has_overflow)` from the third `batch_split_experts` output (counts or aux tuple)."""
  if isinstance(aux, moe.BatchSplitExpertsAux):
    return aux.counts, aux.has_overflow
  return aux, None


def combine_microbatch_aux(aux_0, aux_1):
  """Sums the microbatch expert counts and ORs their overflow flags: `(summed_counts, has_overflow)`."""
  cnt_0, ov_0 = _split_experts_aux(aux_0)
  cnt_1, ov_1 = _split_experts_aux(aux_1)
  summed = None if cnt_0 is None else (cnt_0 + cnt_1)
  overflow = None if ov_0 is None else jnp.logical_or(ov_0, ov_1)
  return summed, overflow


def combine_te_moe_capacity_aux(aux_0, aux_1) -> tuple[jax.Array, jax.Array, jax.Array] | None:
  """Combines microbatch TE MoE receive-capacity aux into scalar `(max_total_recv, min_cap, has_overflow)`.

  Reduces per-rank receive counts to a replicated scalar max so stacking across layers stays unsharded
  and `train.py`'s `collect_intermediates_by_suffix(..., "te_moe_total_recv_tokens")` (`ravel=True`)
  succeeds under `ShardMode.EXPLICIT`.
  """
  t0 = getattr(aux_0, "te_total_recv_tokens", None)
  c0 = getattr(aux_0, "te_recv_capacity", None)
  if t0 is None or c0 is None:
    return None
  t1 = getattr(aux_1, "te_total_recv_tokens", None)
  c1 = getattr(aux_1, "te_recv_capacity", None)
  total_recv = jnp.max(t0 if t1 is None else jnp.maximum(t0, t1))
  recv_cap = jnp.min(c0 if c1 is None else jnp.minimum(c0, c1))
  return total_recv, recv_cap, total_recv > recv_cap


def te_moe_capacity_local(aux_0, aux_1) -> tuple[jax.Array, jax.Array] | None:
  """Per-rank `(max receive count over both microbatches, min capacity)`, without a cross-rank reduction.

  The pipeline stacks these per layer and reduces them once after the layer loop with
  `reduce_stacked_te_moe_capacity`. A cross-rank max inside each layer becomes a per-layer all-reduce, which XLA's
  all-reduce combiner merges across the two unrolled scan copies into one op that can only issue in the second
  copy, right before (and on the same stream as) that copy's mb0 combine, delaying the combine launch.
  """
  t0 = getattr(aux_0, "te_total_recv_tokens", None)
  c0 = getattr(aux_0, "te_recv_capacity", None)
  if t0 is None or c0 is None:
    return None
  t1 = getattr(aux_1, "te_total_recv_tokens", None)
  c1 = getattr(aux_1, "te_recv_capacity", None)
  total_recv = t0 if t1 is None else jnp.maximum(t0, t1)
  recv_cap = c0 if c1 is None else jnp.minimum(c0, c1)
  return total_recv, recv_cap


def reduce_stacked_te_moe_capacity(
    stacked_local, *, leading_dims: int = 1
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
  """Reduces stacked `te_moe_capacity_local` values over rank axes to `(max_total_recv, min_cap, overflow)`.

  Preserves `leading_dims` layer-stack axes (`1` for `[L, ...]` homogeneous scans, `2` for `[length, n_i, ...]`
  inhomogeneous scans) and matches stacking `combine_te_moe_capacity_aux` per layer value for value.
  """
  if stacked_local is None:
    return None
  total_recv, recv_cap = stacked_local
  if total_recv.ndim > leading_dims:
    total_recv = jnp.max(total_recv, axis=tuple(range(leading_dims, total_recv.ndim)))
  if recv_cap.ndim > leading_dims:
    recv_cap = jnp.min(recv_cap, axis=tuple(range(leading_dims, recv_cap.ndim)))
  return total_recv, recv_cap, total_recv > recv_cap


def _microbatch_lb_cotangents(g_lb, lb_weights=None):
  """Splits the layer lb-loss cotangent into the (mb0, mb1) cotangents of `_combine_layer_lb`."""
  if g_lb is None:
    return None, None
  if lb_weights is None:
    g_half = 0.5 * g_lb
    return g_half, g_half
  return lb_weights[0] * g_lb, lb_weights[1] * g_lb


def make_lb_microbatch_weights_fn(layer_cls, config, x_in, args, kwargs, args_leaves, kwargs_leaves):
  """Returns `fn(mb0_args, mb0_kwargs, mb1_args, mb1_kwargs) -> (w0, w1)` for `_combine_layer_lb`, or None.

  With `moe_exclude_padding_from_routing` (or elastic `logical_global_batch_size_to_train_on`) the MoE layers get a
  `token_mask` (see `moe.routing_token_mask`) and the load-balance loss is a mean over the sequences with any valid
  token. Each microbatch's loss is then a mean over its own valid sequences; weighting them by their valid-sequence
  counts reproduces the full-batch mean exactly even when padding rows land unevenly in the two microbatches.

  Args:
    layer_cls: The decoder layer class (its `__call__` signature names `decoder_segment_ids` and `model_mode`).
    config: The MaxText config.
    x_in: The layer input passed to the stack.
    args: Positional layer args (after `x_in`).
    kwargs: Keyword layer args.
    args_leaves: The flattened `args` leaves, index-aligned with the microbatch args leaves.
    kwargs_leaves: The flattened keyword leaves, index-aligned with the microbatch kwargs leaves.

  Returns:
    None when no token mask applies (equal 0.5 weights), else the weight function.
  """
  try:
    bound = inspect.signature(layer_cls.__call__).bind_partial(None, x_in, *args, **kwargs)
  except TypeError:
    return None
  seg = bound.arguments.get("decoder_segment_ids")
  model_mode = bound.arguments.get("model_mode", MODEL_MODE_TRAIN)
  if not _is_diff_leaf(seg) or moe.routing_token_mask(config, seg, model_mode) is None:
    return None
  loc = None
  for kind, leaves in (("args", args_leaves), ("kwargs", kwargs_leaves)):
    for i, leaf in enumerate(leaves):
      if leaf is seg:
        loc = (kind, i)
        break
    if loc is not None:
      break
  if loc is None:
    return None

  def _valid_sequences(mb_args, mb_kwargs):
    seg_mb = (mb_args if loc[0] == "args" else mb_kwargs)[loc[1]]
    mask = moe.routing_token_mask(config, seg_mb, model_mode)
    return jnp.sum(jnp.any(mask, axis=1), dtype=jnp.float32)

  def _weights(mb0_args, mb0_kwargs, mb1_args, mb1_kwargs):
    c0 = _valid_sequences(mb0_args, mb0_kwargs)
    c1 = _valid_sequences(mb1_args, mb1_kwargs)
    total = c0 + c1
    # No valid sequence anywhere: both losses are 0, so any weights give the unsplit result.
    w0 = jnp.where(total > 0, c0 / jnp.maximum(total, 1.0), 0.5)
    return jax.lax.stop_gradient(w0), jax.lax.stop_gradient(1.0 - w0)

  return _weights


def _phase_barrier(tree):
  """Enforces inter-phase ordering (`program_order` barrier) across an arbitrary PyTree."""
  leaves, treedef = jax.tree_util.tree_flatten(tree)
  if not leaves:
    return tree
  return jax.tree_util.tree_unflatten(treedef, jax.lax.optimization_barrier(leaves))


def _gpu_te_schedule_opts(ctx) -> bool:
  """Whether the GPU TransformerEngine MoE backward schedule refinements apply.

  TPU meshes and non-TE stacks (ring-of-experts, ragged all-to-all) keep the original schedule unchanged.
  """
  return bool(ctx.te_moe) and not fsdp_prefetch.is_tpu_mesh(ctx.mesh)


# Attention residuals kept by the backward's early attention linearization under `batch_split_recompute_moe_input`:
# Q/K/V, the fused attention output and log-sum-exp (`context`), the output projection and the low-rank latents.
# Norms, rotary embeddings and the residual add are recomputed from these in the attention backward.
_RECOMPUTE_MOE_INPUT_ATTN_SAVE_NAMES = (
    "query_proj",
    "key_proj",
    "value_proj",
    "out_proj",
    "context",
    "mla_q",
    "mla_kv",
    "query_wa_proj",
    "kv_wa_proj",
)


def _recompute_moe_input(ctx) -> bool:
  """Whether the backward recomputes each layer's MoE inputs from an early attention linearization.

  The forward then keeps neither the two microbatches' MoE inputs nor the attention residuals. The backward runs
  each layer's attention/route forward (under `_RECOMPUTE_MOE_INPUT_ATTN_SAVE_NAMES`) one layer early, in the
  phases that need its MoE inputs (mb0 in B3, mb1 in B2 of the layer above), and keeps that linearization's
  residuals until the layer's own attention backward. GPU TransformerEngine MoE only.
  """
  return bool(ctx.recompute_moe_input) and _gpu_te_schedule_opts(ctx)


def _strip_recomputed_residuals(res, saved):
  """`(res, saved)` with zero-size MoE inputs and empty attention residuals (the backward recomputes them)."""
  res = list(res)
  res[2] = jnp.zeros((0,), res[2].dtype)
  res[4] = jnp.zeros((0,), res[4].dtype)
  return tuple(res), ((), (), *saved[2:])


def _with_recomputed(res, saved, lin):
  """`(res, saved)` with layer `lin = ((moe_in_0, attn_res_0), (moe_in_1, attn_res_1))` filled back in."""
  res = list(res)
  res[2], res[4] = lin[0][0], lin[1][0]
  return tuple(res), (lin[0][1], lin[1][1], *saved[2:])


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 9, 10))
def _custom_vjp_batch_split_pipeline(
    graphdef,
    x0_in,
    x1_in,
    params_leaves,
    state_leaves,
    mb0_args_leaves,
    mb0_kwargs_leaves,
    mb1_args_leaves,
    mb1_kwargs_leaves,
    length,
    ctx,
):
  """Runs `length` scanned MoE layers with Option B batch-split + FSDP prefetch."""
  out, _ = _custom_vjp_batch_split_pipeline_fwd(
      graphdef,
      x0_in,
      x1_in,
      params_leaves,
      state_leaves,
      mb0_args_leaves,
      mb0_kwargs_leaves,
      mb1_args_leaves,
      mb1_kwargs_leaves,
      length,
      ctx,
  )
  return out


def _custom_vjp_batch_split_pipeline_fwd(
    graphdef,
    x0_in,
    x1_in,
    params_leaves,
    state_leaves,
    mb0_args_leaves,
    mb0_kwargs_leaves,
    mb1_args_leaves,
    mb1_kwargs_leaves,
    length,
    ctx: _BatchSplitCtx,
):
  """Forward pass: Option B 4-phase schedule with mb1 combine wrapped across layer boundaries."""
  (
      params,
      state,
      gather_fn,
      _,
      mb0_consts,
      mb1_consts,
      attn_route_pure,
      dispatch_pure,
      dispatch_bwd_pure,
      experts_pure,
      shared_pure,
      combine_pure,
      combine_bwd_pure,
      finalize_bias_pure,
      quantize_combine_pure,
      wgrad_partial_sds_pure,
  ) = _batch_split_setup(
      graphdef,
      params_leaves,
      state_leaves,
      mb0_args_leaves,
      mb0_kwargs_leaves,
      mb1_args_leaves,
      mb1_kwargs_leaves,
      ctx,
  )
  mb0_da, mb0_dk = mb0_consts
  mb1_da, mb1_dk = mb1_consts
  eff_scan_axis = _effective_param_scan_axis(ctx)
  lb_weights = None if ctx.lb_weights_fn is None else ctx.lb_weights_fn(mb0_da, mb0_dk, mb1_da, mb1_dk)
  w_template = _slice_param_at(params, 0, eff_scan_axis)

  w_0 = gather_fn(_slice_param_at(params, 0, eff_scan_axis))
  s_0 = fsdp_prefetch._slice_at(state, 0)  # pylint: disable=protected-access

  # Capture backward (and remat-saved forward) sub-function jaxprs once while Qwix/qpl interceptors are active.
  bundle: _CapturedBwdBundle = ctx.bwd_cache(
      lambda: _build_captured_bwd_bundle(
          x_sample=x0_in,
          w_sample=w_0,
          s_sample=s_0,
          d_args_sample=mb0_da,
          d_kwargs_sample=mb0_dk,
          attn_route_pure=attn_route_pure,
          dispatch_pure=dispatch_pure,
          dispatch_bwd_pure=dispatch_bwd_pure,
          experts_pure=experts_pure,
          shared_pure=shared_pure,
          combine_bwd_pure=combine_bwd_pure,
          remat_policy=ctx.remat_policy,
          prevent_cse=ctx.prevent_cse,
          ragged_a2a=ctx.ragged_a2a,
          te_moe=ctx.te_moe,
          wgrad_partial_sds_pure=wgrad_partial_sds_pure,
          te_wgrad_single_reduce=_gpu_te_schedule_opts(ctx) and not ctx.use_fsdp_prefetch,
          te_dense_single_reduce=_gpu_te_schedule_opts(ctx) and ctx.te_fp8_prefetch_dense and not ctx.use_fsdp_prefetch,
          attn_remat_policy=(
              jax.checkpoint_policies.save_only_these_names(*_RECOMPUTE_MOE_INPUT_ATTN_SAVE_NAMES)
              if _recompute_moe_input(ctx)
              else None
          ),
      ),
  )
  use_route_res = _uses_route_res(ctx)
  exp_mb0_subfn = bundle.experts_acc_subfn if bundle.experts_acc_subfn is not None else bundle.experts_subfn
  exp_mb1_subfn = bundle.experts_sink_subfn if bundle.experts_sink_subfn is not None else bundle.experts_subfn
  # Shared-prefetch FP8 denses: each layer's kernels are prefetched one layer ahead and carried.
  dense_prefetch = bundle.attn_dense_prefetch is not None or bundle.shared_dense_prefetch is not None
  recompute_moe_in = _recompute_moe_input(ctx)

  def _fwd_attn_route(x_k, w_k, w_leaves, s_k, da, dk, mb: int = 0, pk=None):
    subfn, extra, unwrap, o_extra = bundle.attn_route_subfn, (), False, ()
    if bundle.attn_dense_sink_subfn is not None:
      # Both microbatches use the layer's prefetched FP8 kernels: mb1 runs the dense sink variant (zero
      # weight-gradient sinks), mb0 the accumulate variant.
      pk = pk if pk is not None else _dense_prefetch(bundle, w_leaves, s_k, mb0_da, mb0_dk)
      o_extra = (pk[0],)
      if mb == 1:
        subfn, extra = bundle.attn_dense_sink_subfn, (_zero_dense_carriers(bundle.attn_dense_carriers),)
      else:
        subfn, unwrap = bundle.attn_dense_acc_subfn, True
    if subfn.has_saved:
      w_sub = tuple(w_leaves[i] for i in bundle.attn_w_indices)
      s_l = jax.tree_util.tree_leaves(s_k)
      d_outs, r_nd, saved = _eval_remat_fwd(subfn, (x_k, w_sub, *extra), (s_l, da, dk, *o_extra))
      if unwrap:
        d_outs = d_outs[0]
      h_skip, m_in, r_d = d_outs[:3]
      s_lb = d_outs[3] if bundle.has_seq_lb else None
      r_in = _merge_inexact(r_d, r_nd, bundle.route_in_mask, bundle.route_in_treedef)
      return h_skip, m_in, r_in, s_lb, saved
    h_skip, m_in, r_in, s_lb = attn_route_pure(x_k, w_k, s_k, da, dk)
    return h_skip, m_in, r_in, s_lb, ()

  def _fwd_experts(subfn: _RematSubfn, m_in, xv, xs, r_ag, w_k, w_leaves, s_k, da, dk):
    # mb1's single-reduction TE expert wgrad variant takes zero `(wi, wo)` partial sinks as extra inputs.
    sinks = None
    if bundle.experts_sink_subfn is not None and subfn is bundle.experts_sink_subfn:
      sinks = _zero_wgrad_partials(bundle.wgrad_part_sds, ctx.shard_mode)
    if subfn.has_saved:
      w_sub = tuple(w_leaves[i] for i in bundle.exp_w_indices)
      s_l = jax.tree_util.tree_leaves(s_k)
      r_d, r_nd, _, _ = _split_inexact(r_ag)
      d_args = (xv, xs, r_d, w_sub) if bundle.has_x_scale else (xv, r_d, w_sub)
      if sinks is not None:
        d_args = (*d_args, sinks)
      o_args = (m_in, r_nd, s_l, da, dk)
      d_outs, cnt, saved = _eval_remat_fwd(subfn, d_args, o_args)
      # Pre-quantize before `_phase_barrier` so fixed-scale combine fuses into unpermute while VJP stays unquantized.
      y_part = quantize_combine_pure(d_outs[0], m_in, s_k, w_template)
      e_lb = d_outs[1] if bundle.has_exp_lb else None
      return y_part, e_lb, cnt, saved
    sink_kwargs = {} if sinks is None else {"wgrad_partial_sinks": sinks}
    y_part, e_lb, cnt = experts_pure(m_in, xv, xs, r_ag, w_k, s_k, da, dk, **sink_kwargs)
    return quantize_combine_pure(y_part, m_in, s_k, w_template), e_lb, cnt, ()

  def _fwd_shared(m_in, w_k, w_leaves, s_k, mb: int = 0, pk=None):
    subfn, extra, unwrap, o_extra = bundle.shared_subfn, (), False, ()
    if bundle.shared_dense_sink_subfn is not None:
      pk = pk if pk is not None else _dense_prefetch(bundle, w_leaves, s_k, mb0_da, mb0_dk)
      o_extra = (pk[1],)
      if mb == 1:
        subfn, extra = bundle.shared_dense_sink_subfn, (_zero_dense_carriers(bundle.shared_dense_carriers),)
      else:
        subfn, unwrap = bundle.shared_dense_acc_subfn, True
    if subfn.has_saved:
      w_sub = tuple(w_leaves[i] for i in bundle.shared_w_indices)
      s_l = jax.tree_util.tree_leaves(s_k)
      sh_out, _, saved = _eval_remat_fwd(subfn, (m_in, w_sub, *extra), (s_l, *o_extra))
      return (sh_out[0] if unwrap else sh_out), saved
    return shared_pure(m_in, w_k, s_k), ()

  def _run_layer_0(w_0_in, s_0_in):
    with jax.named_scope(BATCH_SPLIT_HLO_MARKER), jax.named_scope("batch_split_fwd_layer0"):
      w_leaves = jax.tree_util.tree_leaves(w_0_in)
      pk = _dense_prefetch(bundle, w_leaves, s_0_in, mb0_da, mb0_dk)
      # F1(0): mb0 attn+route (no prior mb1 combine).
      h_skip_0, moe_in_0, route_in_0, seq_lb_0, attn_sv_0 = _fwd_attn_route(
          x0_in, w_0_in, w_leaves, s_0_in, mb0_da, mb0_dk, pk=pk
      )
      h_skip_0, moe_in_0_f2, route_in_0_f2, x1_f2 = _phase_barrier((h_skip_0, moe_in_0, route_in_0, x1_in))
      # F2(0): mb0 dispatch [SC0 AG] || mb1 attn+route [TC].
      x_val_0, x_scale_0, route_ag_0 = dispatch_pure(moe_in_0_f2, route_in_0_f2, s_0_in, w_template)
      h_skip_1, moe_in_1, route_in_1, seq_lb_1, attn_sv_1 = _fwd_attn_route(
          x1_f2, w_0_in, w_leaves, s_0_in, mb1_da, mb1_dk, mb=1, pk=pk
      )
      x_val_0, x_scale_0, route_ag_0, h_skip_1, moe_in_1_f3, route_in_1_f3 = _phase_barrier(
          (x_val_0, x_scale_0, route_ag_0, h_skip_1, moe_in_1, route_in_1)
      )
      # F3(0): mb1 dispatch [SC0 AG] || mb0 experts [TC].
      x_val_1, x_scale_1, route_ag_1 = dispatch_pure(moe_in_1_f3, route_in_1_f3, s_0_in, w_template)
      y_part_0, exp_lb_0, cnt_0, exp_sv_0 = _fwd_experts(
          exp_mb0_subfn, moe_in_0_f2, x_val_0, x_scale_0, route_ag_0, w_0_in, w_leaves, s_0_in, mb0_da, mb0_dk
      )
      y_part_0, moe_in_0_f4, x_val_1, x_scale_1, route_ag_1, moe_in_1_f4, route_ag_0_f4 = _phase_barrier(
          (y_part_0, moe_in_0_f2, x_val_1, x_scale_1, route_ag_1, moe_in_1_f3, route_ag_0 if use_route_res else None)
      )
      # F4(0): mb0 combine [SC0 RS] + mb0 shared [TC] || mb1 experts [TC] + mb1 shared [TC].
      routed_0 = combine_pure(y_part_0, moe_in_0_f4, route_ag_0_f4, s_0_in, w_template)
      shared_0, sh_sv_0 = _fwd_shared(moe_in_0_f4, w_0_in, w_leaves, s_0_in, pk=pk)
      y_part_1, exp_lb_1, cnt_1, exp_sv_1 = _fwd_experts(
          exp_mb1_subfn, moe_in_1_f4, x_val_1, x_scale_1, route_ag_1, w_0_in, w_leaves, s_0_in, mb1_da, mb1_dk
      )
      shared_1, sh_sv_1 = _fwd_shared(moe_in_1_f4, w_0_in, w_leaves, s_0_in, mb=1, pk=pk)
      # F5(0): await mb0 combine only after mb1 experts + shared finish so combine_done never stalls TC early.
      routed_0, shared_0, y_part_1, shared_1, route_ag_1_out = _phase_barrier(
          (routed_0, shared_0, y_part_1, shared_1, route_ag_1 if use_route_res else None)
      )
      x0_next = routed_0 + (h_skip_0 + shared_0)
      skip_shared_1 = h_skip_1 + shared_1
      lb_0 = _combine_layer_lb(seq_lb_0, seq_lb_1, exp_lb_0, exp_lb_1, lb_weights)
      summed_cnt_0, ov_0 = combine_microbatch_aux(cnt_0, cnt_1)
      te_cap_0 = te_moe_capacity_local(cnt_0, cnt_1) if ctx.te_moe else None
      bias_0 = finalize_bias_pure(summed_cnt_0, s_0_in, w_template)
      if use_route_res:
        rag_res_0 = _extract_route_residual(route_ag_0_f4, te_moe=ctx.te_moe)
        rag_res_1 = _extract_route_residual(route_ag_1_out, te_moe=ctx.te_moe)
        res_0_out = (x0_in, x1_in, moe_in_0, route_in_0, moe_in_1, route_in_1, rag_res_0, rag_res_1)
      else:
        res_0_out = (x0_in, x1_in, moe_in_0, route_in_0, moe_in_1, route_in_1)
      saved_0_out = (attn_sv_0, attn_sv_1, exp_sv_0, exp_sv_1, sh_sv_0, sh_sv_1)
      if recompute_moe_in:
        res_0_out, saved_0_out = _strip_recomputed_residuals(res_0_out, saved_0_out)
      return x0_next, y_part_1, skip_shared_1, route_ag_1_out, res_0_out, saved_0_out, lb_0, (bias_0, ov_0, te_cap_0)

  def _run_layer_k(x0_k, y_part_1_prev, skip_shared_1_prev, route_ag_1_prev, w_k, s_k, pk=None):
    with jax.named_scope(BATCH_SPLIT_HLO_MARKER), jax.named_scope("batch_split_fwd_layer"):
      w_leaves = jax.tree_util.tree_leaves(w_k)
      # F1(k): mb1 combine(k-1) [SC0 RS, weight-free] || mb0 attn+route(k) [TC].
      routed_1_prev = combine_pure(y_part_1_prev, x0_k, route_ag_1_prev, s_k, w_template)
      h_skip_0, moe_in_0, route_in_0, seq_lb_0, attn_sv_0 = _fwd_attn_route(
          x0_k, w_k, w_leaves, s_k, mb0_da, mb0_dk, pk=pk
      )
      routed_1_prev, h_skip_0, moe_in_0_f2, route_in_0_f2 = _phase_barrier(
          (routed_1_prev, h_skip_0, moe_in_0, route_in_0)
      )
      x1_k = routed_1_prev + skip_shared_1_prev
      # F2(k): mb0 dispatch(k) [SC0 AG] || mb1 attn+route(k) [TC].
      x_val_0, x_scale_0, route_ag_0 = dispatch_pure(moe_in_0_f2, route_in_0_f2, s_k, w_template)
      h_skip_1, moe_in_1, route_in_1, seq_lb_1, attn_sv_1 = _fwd_attn_route(
          x1_k, w_k, w_leaves, s_k, mb1_da, mb1_dk, mb=1, pk=pk
      )
      x_val_0, x_scale_0, route_ag_0, h_skip_1, moe_in_1_f3, route_in_1_f3 = _phase_barrier(
          (x_val_0, x_scale_0, route_ag_0, h_skip_1, moe_in_1, route_in_1)
      )
      # F3(k): mb1 dispatch(k) [SC0 AG] || mb0 experts(k) [TC].
      x_val_1, x_scale_1, route_ag_1 = dispatch_pure(moe_in_1_f3, route_in_1_f3, s_k, w_template)
      y_part_0, exp_lb_0, cnt_0, exp_sv_0 = _fwd_experts(
          exp_mb0_subfn, moe_in_0_f2, x_val_0, x_scale_0, route_ag_0, w_k, w_leaves, s_k, mb0_da, mb0_dk
      )
      y_part_0, moe_in_0_f4, x_val_1, x_scale_1, route_ag_1, moe_in_1_f4, route_ag_0_f4 = _phase_barrier(
          (y_part_0, moe_in_0_f2, x_val_1, x_scale_1, route_ag_1, moe_in_1_f3, route_ag_0 if use_route_res else None)
      )
      # F4(k): mb0 combine(k) [SC0 RS] + mb0 shared(k) [TC] || mb1 experts(k) [TC] + mb1 shared(k) [TC].
      routed_0 = combine_pure(y_part_0, moe_in_0_f4, route_ag_0_f4, s_k, w_template)
      shared_0, sh_sv_0 = _fwd_shared(moe_in_0_f4, w_k, w_leaves, s_k, pk=pk)
      y_part_1, exp_lb_1, cnt_1, exp_sv_1 = _fwd_experts(
          exp_mb1_subfn, moe_in_1_f4, x_val_1, x_scale_1, route_ag_1, w_k, w_leaves, s_k, mb1_da, mb1_dk
      )
      shared_1, sh_sv_1 = _fwd_shared(moe_in_1_f4, w_k, w_leaves, s_k, mb=1, pk=pk)
      # F5(k): await mb0 combine only after mb1 experts + shared finish so combine_done never stalls TC early.
      routed_0, shared_0, y_part_1, shared_1, route_ag_1_out = _phase_barrier(
          (routed_0, shared_0, y_part_1, shared_1, route_ag_1 if use_route_res else None)
      )
      x0_next = routed_0 + (h_skip_0 + shared_0)
      skip_shared_1 = h_skip_1 + shared_1
      lb_k = _combine_layer_lb(seq_lb_0, seq_lb_1, exp_lb_0, exp_lb_1, lb_weights)
      summed_cnt_k, ov_k = combine_microbatch_aux(cnt_0, cnt_1)
      te_cap_k = te_moe_capacity_local(cnt_0, cnt_1) if ctx.te_moe else None
      bias_k = finalize_bias_pure(summed_cnt_k, s_k, w_template)
      if use_route_res:
        rag_res_0 = _extract_route_residual(route_ag_0_f4, te_moe=ctx.te_moe)
        rag_res_1 = _extract_route_residual(route_ag_1_out, te_moe=ctx.te_moe)
        res_k = (x0_k, x1_k, moe_in_0, route_in_0, moe_in_1, route_in_1, rag_res_0, rag_res_1)
      else:
        res_k = (x0_k, x1_k, moe_in_0, route_in_0, moe_in_1, route_in_1)
      saved_k = (attn_sv_0, attn_sv_1, exp_sv_0, exp_sv_1, sh_sv_0, sh_sv_1)
      if recompute_moe_in:
        res_k, saved_k = _strip_recomputed_residuals(res_k, saved_k)
      return x0_next, y_part_1, skip_shared_1, route_ag_1_out, res_k, saved_k, lb_k, (bias_k, ov_k, te_cap_k)

  wp: _WeightPrefetchOps = gather_fn.wp
  params_carried = wp.extract_carried(params)
  params_local = wp.extract_local(params)
  w_curr = wp.gather_carried(_slice_param_at(params_carried, 1, eff_scan_axis)) if length > 1 else ()
  x0_curr, y_part_1_curr, skip_shared_1_curr, route_ag_1_curr, res_0, saved_0, lb_0, bias_0 = _run_layer_0(w_0, s_0)

  def _prefetch_layer(w_carried_part, idx):
    """Layer `idx`'s prefetched FP8 dense kernels (None without shared-prefetch denses)."""
    if not dense_prefetch:
      return None
    w_full = wp.merge_layer(w_carried_part, _slice_param_at(params_local, idx, eff_scan_axis))
    s_idx = fsdp_prefetch._slice_at(state, idx)  # pylint: disable=protected-access
    return _dense_prefetch(bundle, jax.tree_util.tree_leaves(w_full), s_idx, mb0_da, mb0_dk)

  pk_curr = _prefetch_layer(w_curr, 1) if length > 1 else None

  res_mid = None
  saved_mid = None
  lb_mid = None
  bias_mid = None
  if length > 2:
    ordered = (length - 2) // 2 >= 2
    offload_mid = ctx.offload_layer_inputs and ordered

    def body(carry, xs):
      x0_k, yp1_prev, ss1_prev, rag1_prev, w_k_carried, res_buf, pk_k = carry
      s_k, next_idx = xs
      p_carried_next = _slice_param_at(params_carried, next_idx, eff_scan_axis)
      p_local_cur = _slice_param_at(params_local, next_idx - 1, eff_scan_axis)
      if ordered:
        x0_k, yp1_prev, ss1_prev, rag1_prev, p_carried_next, p_local_cur = jax.lax.optimization_barrier(
            (x0_k, yp1_prev, ss1_prev, rag1_prev, p_carried_next, p_local_cur)
        )
      w_next = wp.gather_carried(p_carried_next)  # SC1 AG(k+1) || layer k.
      pk_next = _prefetch_layer(w_next, next_idx)  # FP8 dense kernels of layer k+1 || layer k.
      w_k = wp.merge_layer(w_k_carried, p_local_cur)
      x0_n, yp1_k, ss1_k, rag1_k, res_k, saved_k, lb_k, bias_k = _run_layer_k(
          x0_k, yp1_prev, ss1_prev, rag1_prev, w_k, s_k, pk=pk_k
      )
      if offload_mid:
        res_buf = _tree_host_write(res_buf, res_k, next_idx - 2)
        return (x0_n, yp1_k, ss1_k, rag1_k, w_next, res_buf, pk_next), (None, saved_k, lb_k, bias_k)
      return (x0_n, yp1_k, ss1_k, rag1_k, w_next, res_buf, pk_next), (res_k, saved_k, lb_k, bias_k)

    res_buf = _tree_host_buffer(res_0, length - 2) if offload_mid else None
    (x0_curr, y_part_1_curr, skip_shared_1_curr, route_ag_1_curr, w_curr, res_buf, pk_curr), (
        res_mid,
        saved_mid,
        lb_mid,
        bias_mid,
    ) = jax.lax.scan(
        body,
        (x0_curr, y_part_1_curr, skip_shared_1_curr, route_ag_1_curr, w_curr, res_buf, pk_curr),
        (
            fsdp_prefetch._slice_range(state, 1, length - 1),  # pylint: disable=protected-access
            jnp.arange(2, length, dtype=jnp.int32),
        ),
        unroll=2,
    )
    if offload_mid:
      res_mid = res_buf

  if length > 1:
    s_last = fsdp_prefetch._slice_at(state, length - 1)  # pylint: disable=protected-access
    w_last = wp.merge_layer(w_curr, _slice_param_at(params_local, length - 1, eff_scan_axis))
    x0_final, y_part_1_last, skip_shared_1_last, route_ag_1_last, res_last, saved_last, lb_last, bias_last = _run_layer_k(
        x0_curr, y_part_1_curr, skip_shared_1_curr, route_ag_1_curr, w_last, s_last, pk=pk_curr
    )
    # Epilogue: complete mb1 combine for the final layer (weight-free).
    x1_final = combine_pure(y_part_1_last, x0_final, route_ag_1_last, s_last, w_template) + skip_shared_1_last
  else:
    x0_final = x0_curr
    x1_final = combine_pure(y_part_1_curr, x0_final, route_ag_1_curr, s_0, w_template) + skip_shared_1_curr
    res_last = res_0
    saved_last = saved_0
    lb_last = lb_0
    bias_last = bias_0

  def _stack_layers(v0, vmid, vlast):
    if v0 is None:
      return None
    if length == 1:
      return jnp.expand_dims(v0, 0)
    if length == 2:
      return jnp.stack([v0, vlast], axis=0)
    return jnp.concatenate([jnp.expand_dims(v0, 0), vmid, jnp.expand_dims(vlast, 0)], axis=0)

  # The per-layer "bias" slot carries `(routed-bias update, overflow flags, optional TE capacity aux)`.
  stacked_lb = _stack_layers(lb_0, lb_mid, lb_last)
  stacked_bias = _stack_layers(bias_0[0], None if bias_mid is None else bias_mid[0], bias_last[0])
  stacked_overflow = _stack_layers(bias_0[1], None if bias_mid is None else bias_mid[1], bias_last[1])
  if bias_0[2] is not None:
    # One cross-rank reduction for all layers, outside the layer loop (see `te_moe_capacity_local`).
    stacked_te_cap = reduce_stacked_te_moe_capacity(
        tuple(
            _stack_layers(bias_0[2][j], None if bias_mid is None else bias_mid[2][j], bias_last[2][j]) for j in range(2)
        )
    )
  else:
    stacked_te_cap = None

  residuals = (
      res_0,
      res_mid,
      res_last,
      saved_0,
      saved_mid,
      saved_last,
      params_leaves,
      state_leaves,
      mb0_args_leaves,
      mb0_kwargs_leaves,
      mb1_args_leaves,
      mb1_kwargs_leaves,
  )
  return (x0_final, x1_final, stacked_lb, stacked_bias, stacked_overflow, stacked_te_cap), residuals


def _custom_vjp_batch_split_pipeline_bwd(graphdef, length, ctx: _BatchSplitCtx, res, g_out):
  """Backward pass: Option B 4-phase backward with mb1 combine_bwd + dispatch_remat wrapped."""
  (
      res_0,
      res_mid,
      res_last,
      saved_0,
      saved_mid,
      saved_last,
      params_leaves,
      state_leaves,
      mb0_args_leaves,
      mb0_kwargs_leaves,
      mb1_args_leaves,
      mb1_kwargs_leaves,
  ) = res
  g_x0_final, g_x1_final, g_stacked_lb = g_out[:3]

  (
      params,
      state,
      gather_fn,
      rs_fn,
      mb0_consts,
      mb1_consts,
      attn_route_pure,
      *_,
  ) = _batch_split_setup(
      graphdef,
      params_leaves,
      state_leaves,
      mb0_args_leaves,
      mb0_kwargs_leaves,
      mb1_args_leaves,
      mb1_kwargs_leaves,
      ctx,
  )
  mb0_da, mb0_dk = mb0_consts
  mb1_da, mb1_dk = mb1_consts
  eff_scan_axis = _effective_param_scan_axis(ctx)
  lb_weights = None if ctx.lb_weights_fn is None else ctx.lb_weights_fn(mb0_da, mb0_dk, mb1_da, mb1_dk)
  bundle: _CapturedBwdBundle = ctx.bwd_cache(None)
  recompute_moe_in = _recompute_moe_input(ctx)
  n_w_total = len(params_leaves)
  w_treedef = ctx.params_treedef
  use_route_res = _uses_route_res(ctx)
  te_schedule_opts = _gpu_te_schedule_opts(ctx)
  # Keep per-microbatch weight grads out of the phase barriers so XLA's reduce-scatter/all-reduce reassociation
  # can sum mb0 + mb1 before a single per-layer reduction when each grad is reduced inside its own sub-function VJP
  # (no prefetch, or AUTO-mode prefetch where GSPMD reduces every microbatch's weight-grad dot). With explicit
  # `unreduced` prefetch grads the barriers carry no reduction either way.
  drop_dw_barrier = te_schedule_opts
  # Issue each dispatch remat one layer ahead (mb0 in B3, mb1 in B2) so it never queues behind the same
  # microbatch's combine_bwd or weight-grad reduction on the shared collective stream.
  hoist_dispatch_remat = te_schedule_opts and not bundle.skip_dispatch_remat

  def _rag_from_res(r_in, route_res):
    if not use_route_res:
      return None
    r_ag = _rebuild_route_ag(r_in, route_res, te_moe=ctx.te_moe)
    return jax.tree.map(_like_sharding, r_ag, bundle.route_ag_sds)

  def _route_ag_from_disp(disp):
    if not use_route_res:
      return None
    _, _, rag_diff, rag_nd = disp
    return _merge_inexact(rag_diff, rag_nd, bundle.route_ag_mask, bundle.route_ag_treedef)

  def _run_combine_bwd(g_x, m_ref, route_ag, s_k):
    s_l = jax.tree_util.tree_leaves(s_k)
    if use_route_res:
      out = _eval_jaxpr_flat(bundle.combine_bwd, g_x, m_ref, jax.tree_util.tree_leaves(route_ag), s_l)
    else:
      out = _eval_jaxpr_flat(bundle.combine_bwd, g_x, m_ref, s_l)
    if bundle.has_deferred_combine_bwd:
      return (out[0], out[1])
    return out[0]

  def _run_dispatch_fwd(m_in, r_in, s_k, route_res=None):
    if use_route_res and bundle.skip_dispatch_remat:
      r_ag = _rag_from_res(r_in, route_res)
      rag_diff, rag_nd, _, _ = _split_inexact(r_ag)
      return (None, None, rag_diff, rag_nd)
    r_diff, r_nd, _, _ = _split_inexact(r_in)
    s_l = jax.tree_util.tree_leaves(s_k)
    if use_route_res:
      flat_out = _eval_jaxpr_flat(bundle.dispatch_fwd, m_in, r_diff, r_nd, jax.tree_util.tree_leaves(route_res), s_l)
    else:
      flat_out = _eval_jaxpr_flat(bundle.dispatch_fwd, m_in, r_diff, r_nd, s_l)
    pos = 0
    xv = flat_out[pos]
    pos += 1
    xs = flat_out[pos] if bundle.has_x_scale else None
    if bundle.has_x_scale:
      pos += 1
    n_rd = sum(bundle.route_ag_mask)
    n_rnd = len(bundle.route_ag_mask) - n_rd
    rag_diff = tuple(flat_out[pos : pos + n_rd])
    pos += n_rd
    rag_nd = tuple(flat_out[pos : pos + n_rnd])
    return (xv, xs, rag_diff, rag_nd)

  def _run_dispatch_bwd(m_in, r_in, g_xv, g_xs, g_rag_diff, route_ag, s_k):
    del g_xs  # Explicit dispatch_bwd unscales via static/absmax calibration from m_in.
    r_diff, r_nd, _, _ = _split_inexact(r_in)
    s_l = jax.tree_util.tree_leaves(s_k)
    if use_route_res:
      flat_out = _eval_jaxpr_flat(
          bundle.dispatch_bwd, m_in, r_diff, r_nd, g_xv, g_rag_diff, jax.tree_util.tree_leaves(route_ag), s_l
      )
    else:
      flat_out = _eval_jaxpr_flat(bundle.dispatch_bwd, m_in, r_diff, r_nd, g_xv, g_rag_diff, s_l)
    return flat_out[0], tuple(flat_out[1:])

  def _run_experts_bwd(
      m_ref, disp, w_leaves, s_k, da, dk, exp_saved, g_yp, g_elb, dw_partial_from_mb1=None, *, emit_partials=False
  ):
    """Runs one microbatch's experts backward, returning `(g_dispatch, dw_sub, wgrad_partials_or_None)`.

    `emit_partials=True` (mb1) runs the single-reduction sink variant when available, returning its unreduced
    `(wi, wo)` partials instead of reducing them; mb0 then receives them as `dw_partial_from_mb1`.
    """
    if isinstance(g_yp, tuple):
      g_yp = (g_yp[0].astype(jnp.float32) * g_yp[1]).astype(m_ref.dtype)
    xv, xs, rag_diff, rag_nd = disp
    if xv is None:
      # Synthesize here (outside `_phase_barrier` / scan carry) so unused dispatch inputs are dropped without materializing.
      xv = _zeros_from_sds(bundle.x_val_ag_sds)
    if bundle.has_x_scale and xs is None:
      xs = _zeros_from_sds(bundle.x_scale_ag_sds)
    w_sub = tuple(w_leaves[i] for i in bundle.exp_w_indices)
    s_l = jax.tree_util.tree_leaves(s_k)
    d_args = (xv, xs, rag_diff, w_sub) if bundle.has_x_scale else (xv, rag_diff, w_sub)
    o_args = (m_ref, rag_nd, s_l, da, dk)
    partials = None
    if emit_partials and bundle.experts_sink_subfn is not None:
      cot = (g_yp, g_elb) if bundle.has_exp_lb else (g_yp,)
      grads = _eval_remat_bwd(
          bundle.experts_sink_subfn,
          (*d_args, _zero_wgrad_partials(bundle.wgrad_part_sds, ctx.shard_mode)),
          o_args,
          exp_saved,
          cot,
      )
      *grads, partials = grads
    elif dw_partial_from_mb1 is not None and bundle.experts_acc_subfn is not None:
      if bundle.wgrad_part_sds is not None:
        dw_part = tuple(dw_partial_from_mb1)
      else:
        dw_part = tuple(dw_partial_from_mb1[j] for j in bundle.exp_accum_sub_indices)
      cot = (g_yp, g_elb, dw_part) if bundle.has_exp_lb else (g_yp, dw_part)
      grads = _eval_remat_bwd(bundle.experts_acc_subfn, d_args, o_args, exp_saved, cot)
    else:
      cot = (g_yp, g_elb) if bundle.has_exp_lb else (g_yp,)
      grads = _eval_remat_bwd(bundle.experts_subfn, d_args, o_args, exp_saved, cot)
    if bundle.has_x_scale:
      g_xv, g_xs, g_rag_diff, dw_sub = grads
    else:
      g_xv, g_rag_diff, dw_sub = grads
      g_xs = None
    return (g_xv, g_xs, g_rag_diff), dw_sub, partials

  def _run_shared_bwd(m_in, w_leaves, s_k, sh_saved, g_sh, *, mb: int = 0, dense_partials=None, pk=None):
    """Shared-expert backward, returning `(g_moe_in, dw_sub, dense_partials_or_None)`.

    With single-reduction prefetched FP8 denses, mb1 (sink variant) returns its unreduced dense weight-gradient
    partials, which mb0 (accumulate variant) takes as `dense_partials` and reduces together with its own.
    """
    w_sub = tuple(w_leaves[i] for i in bundle.shared_w_indices)
    s_l = jax.tree_util.tree_leaves(s_k)
    if bundle.shared_dense_sink_subfn is not None:
      pk = pk if pk is not None else _dense_prefetch(bundle, w_leaves, s_k, mb0_da, mb0_dk)
      if mb == 1:
        sinks = _zero_dense_carriers(bundle.shared_dense_carriers)
        g_m, dw_sub, parts = _eval_remat_bwd(
            bundle.shared_dense_sink_subfn, (m_in, w_sub, sinks), (s_l, pk[1]), sh_saved, g_sh
        )
        return g_m, dw_sub, parts
      g_m, dw_sub = _eval_remat_bwd(
          bundle.shared_dense_acc_subfn, (m_in, w_sub), (s_l, pk[1]), sh_saved, (g_sh, tuple(dense_partials))
      )
      return g_m, dw_sub, None
    g_m, dw_sub = _eval_remat_bwd(bundle.shared_subfn, (m_in, w_sub), (s_l,), sh_saved, g_sh)
    return g_m, dw_sub, None

  def _run_attn_route_bwd(
      x_in_k,
      w_leaves,
      s_k,
      da,
      dk,
      attn_saved,
      g_h_skip,
      g_m_in,
      g_r_diff,
      g_slb,
      *,
      mb: int = 0,
      dense_partials=None,
      pk=None,
  ):
    """Attention/route backward, returning `(g_x, dw_sub, dense_partials_or_None)` (see `_run_shared_bwd`)."""
    w_sub = tuple(w_leaves[i] for i in bundle.attn_w_indices)
    s_l = jax.tree_util.tree_leaves(s_k)
    cot = (g_h_skip, g_m_in, g_r_diff, g_slb) if bundle.has_seq_lb else (g_h_skip, g_m_in, g_r_diff)
    if bundle.attn_dense_sink_subfn is not None:
      pk = pk if pk is not None else _dense_prefetch(bundle, w_leaves, s_k, mb0_da, mb0_dk)
      if mb == 1:
        sinks = _zero_dense_carriers(bundle.attn_dense_carriers)
        g_x, dw_sub, parts = _eval_remat_bwd(
            bundle.attn_dense_sink_subfn, (x_in_k, w_sub, sinks), (s_l, da, dk, pk[0]), attn_saved, cot
        )
        return g_x, dw_sub, parts
      g_x, dw_sub = _eval_remat_bwd(
          bundle.attn_dense_acc_subfn,
          (x_in_k, w_sub),
          (s_l, da, dk, pk[0]),
          attn_saved,
          (cot, tuple(dense_partials)),
      )
      return g_x, dw_sub, None
    g_x, dw_sub = _eval_remat_bwd(bundle.attn_route_subfn, (x_in_k, w_sub), (s_l, da, dk), attn_saved, cot)
    return g_x, dw_sub, None

  def _assemble_dw(w_leaves, dw_exp_0, dw_exp_1, dw_sh_0, dw_sh_1, dw_attn_0, dw_attn_1):
    """Sums mb0 + mb1 gradients locally per sub-function and places them into the layer dW tree."""
    accum: list[Any] = [None] * n_w_total
    exp_acc_set = frozenset(bundle.exp_accum_sub_indices)

    def _add_into(indices, g0_tuple, g1_tuple, acc_skip=frozenset()):
      for sub_i, (idx, g0, g1) in enumerate(zip(indices, g0_tuple, g1_tuple)):
        g_sum = g0 if sub_i in acc_skip else (g0 + g1)
        accum[idx] = g_sum if accum[idx] is None else (accum[idx] + g_sum)

    _add_into(bundle.exp_w_indices, dw_exp_0, dw_exp_1, exp_acc_set)
    _add_into(bundle.shared_w_indices, dw_sh_0, dw_sh_1)
    _add_into(bundle.attn_w_indices, dw_attn_0, dw_attn_1)
    # Any parameter leaf untouched by all sub-functions gets an explicit zero matching w_leaves[i].
    for i in range(n_w_total):
      if accum[i] is None:
        accum[i] = jnp.zeros_like(w_leaves[i])
    return jax.tree_util.tree_unflatten(w_treedef, accum)

  def _attn_lin(x_mb, w_tree, s_j, mb: int, pk=None):
    """Early attention/route linearization of one microbatch: `(moe_in, attention residuals)`."""
    da, dk = (mb0_da, mb0_dk) if mb == 0 else (mb1_da, mb1_dk)
    w_leaves = jax.tree_util.tree_leaves(w_tree)
    subfn, extra, unwrap, o_extra = bundle.attn_route_subfn, (), False, ()
    if bundle.attn_dense_sink_subfn is not None:
      pk = pk if pk is not None else _dense_prefetch(bundle, w_leaves, s_j, mb0_da, mb0_dk)
      o_extra = (pk[0],)
      if mb == 1:
        subfn, extra = bundle.attn_dense_sink_subfn, (_zero_dense_carriers(bundle.attn_dense_carriers),)
      else:
        subfn, unwrap = bundle.attn_dense_acc_subfn, True
    if not subfn.has_saved:
      _, m_in, _, _ = attn_route_pure(x_mb, w_tree, s_j, da, dk)
      return m_in, ()
    w_sub = tuple(w_leaves[i] for i in bundle.attn_w_indices)
    s_l = jax.tree_util.tree_leaves(s_j)
    d_outs, _, saved = _eval_remat_fwd(subfn, (x_mb, w_sub, *extra), (s_l, da, dk, *o_extra))
    if unwrap:
      d_outs = d_outs[0]
    return d_outs[1], saved

  def _lin_fn(x01, w_tree, s_j, pk=None):
    """`mb -> (moe_in, attention residuals)` of one layer for `_bwd_layer(lin_prev=...)`, or None (option off)."""
    if not recompute_moe_in:
      return None
    return lambda mb: _attn_lin(x01[mb], w_tree, s_j, mb, pk)

  def _bwd_layer(
      g_x0_out,
      g_x1_out,
      g_yp1_curr,
      disp_1_curr,
      g_lb_k,
      w_k,
      s_k,
      res_k,
      saved_k,
      prev_mb1_res,
      disp_0_curr=None,
      prev_mb0_res=None,
      pk=None,
      lin_prev=None,
  ):
    """Runs Option B phases B4 -> B3 -> B2 -> B1 for one layer.

    With `hoist_dispatch_remat`, `disp_0_curr` is this layer's mb0 dispatch remat (issued during the previous
    iteration) and the dispatch remats of layer k-1 (`prev_mb0_res` / `prev_mb1_res`) are issued in B3 / B2.
    With `lin_prev` (`_recompute_moe_input`), layer k-1's MoE inputs come from its early attention linearization,
    run for mb0 in B3 and mb1 in B2; the 7th output is `((moe_in_0, attn_res_0), (moe_in_1, attn_res_1))` of
    layer k-1 (None without `lin_prev`).
    """
    with jax.named_scope(BATCH_SPLIT_HLO_MARKER), jax.named_scope("batch_split_bwd_layer"):
      x0_k, x1_k, moe_in_0, route_in_0, moe_in_1, route_in_1, *rag_rest = res_k
      rag_res_0 = rag_rest[0] if use_route_res else None
      attn_sv_0, attn_sv_1, exp_sv_0, exp_sv_1, sh_sv_0, sh_sv_1 = saved_k
      w_leaves = jax.tree_util.tree_leaves(w_k)
      g_lb_mb0, g_lb_mb1 = _microbatch_lb_cotangents(g_lb_k, lb_weights)
      g_exp_lb_0 = g_lb_mb0 if bundle.has_exp_lb else None
      g_exp_lb_1 = g_lb_mb1 if bundle.has_exp_lb else None
      g_seq_lb_0 = g_lb_mb0 if bundle.has_seq_lb else None
      g_seq_lb_1 = g_lb_mb1 if bundle.has_seq_lb else None

      # `None` entries flatten to no leaves, so the barrier operands are unchanged when the option is off.
      def _dw_in_barrier(dw):
        return None if drop_dw_barrier else dw

      # B4(k): SC0 AG (mb0 combine_bwd + dispatch_remat) || TC (mb1 experts_bwd + mb1/mb0 shared_bwd).
      rag_0 = _rag_from_res(route_in_0, rag_res_0)
      g_yp0 = _run_combine_bwd(g_x0_out, moe_in_0, rag_0, s_k)
      if hoist_dispatch_remat:
        disp_0 = disp_0_curr
      else:
        disp_0 = _run_dispatch_fwd(moe_in_0, route_in_0, s_k, rag_res_0)
      g_disp_1, dw_exp_1, wgrad_parts_1 = _run_experts_bwd(
          moe_in_1,
          disp_1_curr,
          w_leaves,
          s_k,
          mb1_da,
          mb1_dk,
          exp_sv_1,
          g_yp1_curr,
          g_exp_lb_1,
          emit_partials=True,
      )
      g_moe_1_sh, dw_sh_1, sh_parts_1 = _run_shared_bwd(moe_in_1, w_leaves, s_k, sh_sv_1, g_x1_out, mb=1, pk=pk)
      g_moe_0_sh, dw_sh_0, _ = _run_shared_bwd(
          moe_in_0, w_leaves, s_k, sh_sv_0, g_x0_out, mb=0, dense_partials=sh_parts_1, pk=pk
      )
      g_yp0, disp_0, g_disp_1, dw_exp_1_b, g_moe_1_sh, g_moe_0_sh = _phase_barrier(
          (g_yp0, disp_0, g_disp_1, _dw_in_barrier(dw_exp_1), g_moe_1_sh, g_moe_0_sh)
      )
      if not drop_dw_barrier:
        dw_exp_1 = dw_exp_1_b

      # B3(k): SC0 RS (mb1 dispatch_bwd) || TC (mb0 experts_bwd accumulating onto dw_exp_1 in place).
      g_moe_1_rt, g_route_1_diff = _run_dispatch_bwd(
          moe_in_1, route_in_1, *g_disp_1, _route_ag_from_disp(disp_1_curr), s_k
      )
      g_disp_0, dw_exp_0, _ = _run_experts_bwd(
          moe_in_0,
          disp_0,
          w_leaves,
          s_k,
          mb0_da,
          mb0_dk,
          exp_sv_0,
          g_yp0,
          g_exp_lb_0,
          dw_partial_from_mb1=dw_exp_1 if wgrad_parts_1 is None else wgrad_parts_1,
      )
      disp_0_next = None
      lin_0 = lin_1 = None
      if lin_prev is not None:
        lin_0 = lin_prev(0)  # Layer k-1's mb0 MoE input, for its dispatch remat below.
        if prev_mb0_res is not None:
          prev_mb0_res = (lin_0[0], *prev_mb0_res[1:])
      if hoist_dispatch_remat and prev_mb0_res is not None:
        prev_moe_in_0, prev_route_in_0, *prev_rag0_rest = prev_mb0_res
        prev_rag_res_0 = prev_rag0_rest[0] if use_route_res else None
        disp_0_next = _run_dispatch_fwd(prev_moe_in_0, prev_route_in_0, s_k, prev_rag_res_0)
      g_moe_1_rt, g_route_1_diff, g_disp_0, dw_exp_0_b, disp_0_next = _phase_barrier(
          (g_moe_1_rt, g_route_1_diff, g_disp_0, _dw_in_barrier(dw_exp_0), disp_0_next)
      )
      if not drop_dw_barrier:
        dw_exp_0 = dw_exp_0_b

      # B2(k): SC0 RS (mb0 dispatch_bwd) || TC (mb1 attn_route_bwd).
      g_moe_0_rt, g_route_0_diff = _run_dispatch_bwd(moe_in_0, route_in_0, *g_disp_0, _route_ag_from_disp(disp_0), s_k)
      g_moe_1 = _like_sharding(g_moe_1_rt, moe_in_1) + g_moe_1_sh
      g_x1_in, dw_attn_1, attn_parts_1 = _run_attn_route_bwd(
          x1_k, w_leaves, s_k, mb1_da, mb1_dk, attn_sv_1, g_x1_out, g_moe_1, g_route_1_diff, g_seq_lb_1, mb=1, pk=pk
      )
      disp_1_hoisted = None
      if lin_prev is not None:
        lin_1 = lin_prev(1)  # Layer k-1's mb1 MoE input, for its dispatch remat below and combine_bwd in B1.
        if prev_mb1_res is not None:
          prev_mb1_res = (lin_1[0], *prev_mb1_res[1:])
      if hoist_dispatch_remat and prev_mb1_res is not None:
        hoist_moe_in_1, hoist_route_in_1, *hoist_rag_rest = prev_mb1_res
        hoist_rag_res_1 = hoist_rag_rest[0] if use_route_res else None
        disp_1_hoisted = _run_dispatch_fwd(hoist_moe_in_1, hoist_route_in_1, s_k, hoist_rag_res_1)
      g_moe_0_rt, g_route_0_diff, g_x1_in, dw_attn_1_b, disp_1_hoisted = _phase_barrier(
          (g_moe_0_rt, g_route_0_diff, g_x1_in, _dw_in_barrier(dw_attn_1), disp_1_hoisted)
      )
      if not drop_dw_barrier:
        dw_attn_1 = dw_attn_1_b

      # B1(k): SC0 AG (mb1 combine_bwd(k-1) + dispatch_remat(k-1)) || TC (mb0 attn_route_bwd).
      if prev_mb1_res is not None:
        prev_moe_in_1, prev_route_in_1, *prev_rag_rest = prev_mb1_res
        prev_rag_res_1 = prev_rag_rest[0] if use_route_res else None
        prev_rag_1 = _rag_from_res(prev_route_in_1, prev_rag_res_1)
        g_yp1_next = _run_combine_bwd(g_x1_in, prev_moe_in_1, prev_rag_1, s_k)
        if hoist_dispatch_remat:
          disp_1_next = None
        else:
          disp_1_next = _run_dispatch_fwd(prev_moe_in_1, prev_route_in_1, s_k, prev_rag_res_1)
      else:
        g_yp1_next, disp_1_next = None, None

      g_moe_0 = _like_sharding(g_moe_0_rt, moe_in_0) + g_moe_0_sh
      g_x0_in, dw_attn_0, _ = _run_attn_route_bwd(
          x0_k,
          w_leaves,
          s_k,
          mb0_da,
          mb0_dk,
          attn_sv_0,
          g_x0_out,
          g_moe_0,
          g_route_0_diff,
          g_seq_lb_0,
          mb=0,
          dense_partials=attn_parts_1,
          pk=pk,
      )
      g_yp1_next, disp_1_next, g_x0_in, dw_attn_0_b = _phase_barrier(
          (g_yp1_next, disp_1_next, g_x0_in, _dw_in_barrier(dw_attn_0))
      )
      if not drop_dw_barrier:
        dw_attn_0 = dw_attn_0_b
      if hoist_dispatch_remat:
        disp_1_next = disp_1_hoisted

      dw_k = _assemble_dw(w_leaves, dw_exp_0, dw_exp_1, dw_sh_0, dw_sh_1, dw_attn_0, dw_attn_1)
      lin_out = None if lin_prev is None else (lin_0, lin_1)
      return g_x0_in, g_x1_in, g_yp1_next, disp_1_next, dw_k, disp_0_next, lin_out

  def write(d_acc, dw_tree, idx, which):
    acc_leaves, treedef = jax.tree_util.tree_flatten(d_acc)
    d_leaves = jax.tree_util.tree_leaves(dw_tree)
    flags = rs_fn.tag_flags(d_leaves) if which != "all" else [None] * len(d_leaves)
    out = [
        jax.lax.dynamic_update_index_in_dim(a, d, idx, axis=_param_scan_axis(a, eff_scan_axis))
        if which == "all" or (which == "tagged") == f
        else a
        for a, d, f in zip(acc_leaves, d_leaves, flags)
    ]
    return jax.tree_util.tree_unflatten(treedef, out)

  def deferred(dw_tree):
    leaves, treedef = jax.tree_util.tree_flatten(dw_tree)
    flags = rs_fn.tag_flags(leaves)
    return jax.tree_util.tree_unflatten(treedef, [x if f else jnp.zeros((0,), x.dtype) for x, f in zip(leaves, flags)])

  last = length - 1
  ordered = length > 2 and ((length - 2) // 2 >= 2)
  offload_mid = length > 2 and ctx.offload_layer_inputs and ordered

  wp: _WeightPrefetchOps = gather_fn.wp
  params_carried = wp.extract_carried(params)
  params_local = wp.extract_local(params)
  p_carried_last = _slice_param_at(params_carried, last, eff_scan_axis)
  p_local_last = _slice_param_at(params_local, last, eff_scan_axis)
  p_carried_prev_init = _slice_param_at(params_carried, last - 1, eff_scan_axis) if length > 1 else ()
  g_x0_final, g_x1_final, p_carried_last, p_local_last, p_carried_prev_init = jax.lax.optimization_barrier(
      (g_x0_final, g_x1_final, p_carried_last, p_local_last, p_carried_prev_init)
  )

  w_last = wp.merge_layer(wp.gather_carried(p_carried_last), p_local_last)
  w_prev = wp.gather_carried(p_carried_prev_init) if length > 1 else ()  # SC1 AG(last - 1) || bwd(last).
  s_last = fsdp_prefetch._slice_at(state, last)  # pylint: disable=protected-access
  # Shared-prefetch FP8 denses: each layer's kernels are prefetched one layer ahead (layer k-1 during bwd(k)).
  dense_prefetch = bundle.attn_dense_prefetch is not None or bundle.shared_dense_prefetch is not None

  def _prefetch_layer(w_carried_part, idx):
    if not dense_prefetch:
      return None
    w_full = wp.merge_layer(w_carried_part, _slice_param_at(params_local, idx, eff_scan_axis))
    s_idx = fsdp_prefetch._slice_at(state, idx)  # pylint: disable=protected-access
    return _dense_prefetch(bundle, jax.tree_util.tree_leaves(w_full), s_idx, mb0_da, mb0_dk)

  pk_last = _dense_prefetch(bundle, jax.tree_util.tree_leaves(w_last), s_last, mb0_da, mb0_dk)
  pk_0 = None
  # Layer last-1's weights / state / prefetched kernels, for its early attention linearization in bwd(last).
  w_lm1 = s_lm1 = pk_lm1 = None
  if recompute_moe_in and length > 1:
    w_lm1 = wp.merge_layer(w_prev, _slice_param_at(params_local, last - 1, eff_scan_axis))
    s_lm1 = fsdp_prefetch._slice_at(state, last - 1)  # pylint: disable=protected-access
    # With early linearization the kernels are first needed one layer earlier, so they are prefetched two ahead.
    pk_lm1 = _prefetch_layer(w_prev, last - 1)
  lin_0 = None
  if recompute_moe_in:
    lin_last = tuple(_attn_lin(res_last[j], w_last, s_last, j, pk_last) for j in (0, 1))
    res_last, saved_last = _with_recomputed(res_last, saved_last, lin_last)

  # Prologue: mb1 combine_bwd + dispatch_remat for the final layer.
  last_rag_res_1 = res_last[7] if use_route_res else None
  g_yp1_init = _run_combine_bwd(g_x1_final, res_last[4], _rag_from_res(res_last[5], last_rag_res_1), s_last)
  disp_1_init = _run_dispatch_fwd(res_last[4], res_last[5], s_last, last_rag_res_1)
  disp_0_init = None
  if hoist_dispatch_remat:
    disp_0_init = _run_dispatch_fwd(res_last[2], res_last[3], s_last, res_last[6] if use_route_res else None)

  def _mb_parts(res, which: int):
    """`(moe_in, route_in[, route_res])` of microbatch `which` from a layer residual tuple."""
    idx = (2, 3, 6) if which == 0 else (4, 5, 7)
    return tuple(res[i] for i in (idx if use_route_res else idx[:2]))

  def _mid_mb_parts(idx, which: int):
    """`_mb_parts` of middle layer slot `idx` of `res_mid` (device stack or pinned-host buffer)."""
    src = _mb_parts(res_mid, which)
    if offload_mid:
      return _tree_host_read(src, idx)
    return tuple(fsdp_prefetch._slice_at(r, idx) for r in src)  # pylint: disable=protected-access

  def _static_x01(idx: int):
    """Layer `idx`'s microbatch inputs `(x0, x1)` (static index)."""
    if idx == 0:
      return (res_0[0], res_0[1])
    src = (res_mid[0], res_mid[1])
    if offload_mid:
      return _tree_host_read(src, idx - 1)
    return tuple(fsdp_prefetch._slice_at(r, idx - 1) for r in src)  # pylint: disable=protected-access

  prev_mb0_for_last = None
  if length == 1:
    prev_mb1_for_last = None
  elif length == 2:
    prev_mb1_for_last = (res_0[4], res_0[5], res_0[7]) if use_route_res else (res_0[4], res_0[5])
  elif offload_mid:
    if use_route_res:
      prev_mb1_for_last = _tree_host_read((res_mid[4], res_mid[5], res_mid[7]), length - 3)
    else:
      res_lm2 = _tree_host_read(res_mid, length - 3)
      prev_mb1_for_last = (res_lm2[4], res_lm2[5])
  else:
    prev_mb1_for_last = (
        fsdp_prefetch._slice_at(res_mid[4], length - 3),  # pylint: disable=protected-access
        fsdp_prefetch._slice_at(res_mid[5], length - 3),  # pylint: disable=protected-access
        *((fsdp_prefetch._slice_at(res_mid[7], length - 3),) if use_route_res else ()),  # pylint: disable=protected-access
    )
  if hoist_dispatch_remat and length == 2:
    prev_mb0_for_last = _mb_parts(res_0, 0)
  elif hoist_dispatch_remat and length > 2:
    prev_mb0_for_last = _mid_mb_parts(length - 3, 0)

  g_lb_last = None if g_stacked_lb is None else g_stacked_lb[last]
  lin_prev_last = _lin_fn(_static_x01(last - 1), w_lm1, s_lm1, pk_lm1) if (recompute_moe_in and length > 1) else None
  g_x0, g_x1, g_yp1, disp_1, dw_last, disp_0, lin_lm1 = _bwd_layer(
      g_x0_final,
      g_x1_final,
      g_yp1_init,
      disp_1_init,
      g_lb_last,
      w_last,
      s_last,
      res_last,
      saved_last,
      prev_mb1_for_last,
      disp_0_curr=disp_0_init,
      prev_mb0_res=prev_mb0_for_last,
      pk=pk_last,
      lin_prev=lin_prev_last,
  )
  if length == 2:
    lin_0 = lin_lm1
    pk_0 = pk_lm1 if pk_lm1 is not None else _prefetch_layer(w_prev, 0)

  d_params = jax.tree.map(jnp.zeros_like, params)
  if length == 1:
    d_params = write(d_params, rs_fn(dw_last), last, "all")
  else:
    dw_last = rs_fn(dw_last, "untagged")
    d_params = write(d_params, dw_last, last, "untagged")
    pending = deferred(dw_last)

    if length > 2 and te_schedule_opts:
      # Same per-layer step as the scan body below, with layer k=1 peeled out of the loop: its previous-layer
      # residuals come from layer 0 directly, so the loop needs no per-iteration select between `res_0` and
      # `res_mid`. Middle-layer residuals are read by layer index instead of as scan inputs.
      def _bwd_iter(carry, res_k, saved_k, s_k, g_lb_k, k_idx, prev_mb0, prev_mb1):
        """One backward layer step; returns `(carry, lin_out)` (`lin_out`: layer k-1's early linearization)."""
        g0_k, g1_k, gyp1_k, d1_k, d0_k, w_k_carried, d_acc, pend, pk_k, pk_km1 = carry
        p_carried_prev = _slice_param_at(params_carried, k_idx - 1, eff_scan_axis)
        p_local_cur = _slice_param_at(params_local, k_idx, eff_scan_axis)
        if ordered:
          g0_k, g1_k, gyp1_k, d1_k, d0_k, res_k, saved_k, p_carried_prev, p_local_cur = jax.lax.optimization_barrier(
              (g0_k, g1_k, gyp1_k, d1_k, d0_k, res_k, saved_k, p_carried_prev, p_local_cur)
          )
        d_acc = write(d_acc, rs_fn(pend, "tagged"), k_idx + 1, "tagged")  # SC1 RS(k+1) || bwd(k).
        w_km1 = wp.gather_carried(p_carried_prev)  # SC1 AG(k-1) || bwd(k).
        lin_prev = None
        if recompute_moe_in:
          # FP8 dense kernels of layer k-2 || bwd(k); layer k-1's (prefetched last step) feed its linearization here.
          pk_new = _prefetch_layer((), jnp.maximum(k_idx - 2, 0)) if not isinstance(k_idx, int) or k_idx >= 2 else None
          x01_km1 = _mid_x01(k_idx - 2) if not isinstance(k_idx, int) or k_idx >= 2 else (res_0[0], res_0[1])
          w_km1_full = wp.merge_layer(w_km1, _slice_param_at(params_local, k_idx - 1, eff_scan_axis))
          s_km1 = fsdp_prefetch._slice_at(state, k_idx - 1)  # pylint: disable=protected-access
          lin_prev = _lin_fn(x01_km1, w_km1_full, s_km1, pk_km1)
          next_pk = (pk_km1, pk_new)
        else:
          next_pk = (_prefetch_layer(w_km1, k_idx - 1), None)  # FP8 dense kernels of layer k-1 || bwd(k).
        w_k = wp.merge_layer(w_k_carried, p_local_cur)
        g0_km1, g1_km1, gyp1_km1, d1_km1, dw_k, d0_km1, lin_out = _bwd_layer(
            g0_k,
            g1_k,
            gyp1_k,
            d1_k,
            g_lb_k,
            w_k,
            s_k,
            res_k,
            saved_k,
            prev_mb1,
            disp_0_curr=d0_k,
            prev_mb0_res=prev_mb0 if hoist_dispatch_remat else None,
            pk=pk_k,
            lin_prev=lin_prev,
        )
        dw_k = rs_fn(dw_k, "untagged")
        # Only the deferred (tagged) dW leaves cross the ordered barrier. The untagged leaves are written into
        # `d_acc` right here, so leaving them out lets XLA fuse their mb0 + mb1 sum into the in-place write.
        dw_deferred = deferred(dw_k)
        if ordered:
          g0_km1, g1_km1, gyp1_km1, d1_km1, d0_km1, dw_deferred = jax.lax.optimization_barrier(
              (g0_km1, g1_km1, gyp1_km1, d1_km1, d0_km1, dw_deferred)
          )
        d_acc = write(d_acc, dw_k, k_idx, "untagged")
        return (g0_km1, g1_km1, gyp1_km1, d1_km1, d0_km1, w_km1, d_acc, dw_deferred, *next_pk), lin_out

      def _mid_x01(idx):
        """The two microbatch layer inputs `(x0, x1)` of middle layer slot `idx`."""
        src = (res_mid[0], res_mid[1])
        if offload_mid:
          return _tree_host_read(src, idx)
        return tuple(fsdp_prefetch._slice_at(r, idx) for r in src)  # pylint: disable=protected-access

      def _assemble_res(x01, mb0, mb1):
        """Rebuilds a layer residual tuple from its layer inputs and per-microbatch MoE residuals."""
        if use_route_res:
          return (x01[0], x01[1], mb0[0], mb0[1], mb1[0], mb1[1], mb0[2], mb1[2])
        return (x01[0], x01[1], mb0[0], mb0[1], mb1[0], mb1[1])

      # Each iteration reads layer k-1's MoE residuals for its look-ahead work and carries them into the next
      # iteration as that layer's own residuals, so every middle-layer residual is read from the stack once.
      cur_mb0 = prev_mb0_for_last if prev_mb0_for_last is not None else _mid_mb_parts(length - 3, 0)
      cur_mb1 = prev_mb1_for_last
      cur_sv = None
      if recompute_moe_in:
        # Layer last-1's recomputed MoE inputs and attention residuals (from bwd(last)) replace the stack reads.
        cur_mb0, cur_mb1 = (lin_lm1[0][0], *cur_mb0[1:]), (lin_lm1[1][0], *cur_mb1[1:])
        cur_sv = (lin_lm1[0][1], lin_lm1[1][1])
        pks_init = (pk_lm1, _prefetch_layer((), last - 2))
      else:
        pks_init = (_prefetch_layer(w_prev, last - 1), None)
      carry = (g_x0, g_x1, g_yp1, disp_1, disp_0, w_prev, d_params, pending, *pks_init)

      def _with_cur_sv(saved_k, sv):
        return saved_k if sv is None else (sv[0], sv[1], *saved_k[2:])

      def _next_parts(prev_mb0, prev_mb1, sv, lin_out):
        """Layer k-1's residual parts for the next step: its recomputed MoE inputs replace the stack reads."""
        if lin_out is None:
          return prev_mb0, prev_mb1, sv
        return (lin_out[0][0], *prev_mb0[1:]), (lin_out[1][0], *prev_mb1[1:]), (lin_out[0][1], lin_out[1][1])

      if length > 3:

        def body_peeled(carry_in, xs):
          inner, cur_mb0, cur_mb1, cur_sv = carry_in
          s_k, g_lb_k, k_idx = xs
          res_k = _assemble_res(_mid_x01(k_idx - 1), cur_mb0, cur_mb1)
          saved_k = _with_cur_sv(fsdp_prefetch._slice_at(saved_mid, k_idx - 1), cur_sv)  # pylint: disable=protected-access
          prev_mb0 = _mid_mb_parts(k_idx - 2, 0)
          prev_mb1 = _mid_mb_parts(k_idx - 2, 1)
          inner, lin_out = _bwd_iter(inner, res_k, saved_k, s_k, g_lb_k, k_idx, prev_mb0, prev_mb1)
          return (inner, *_next_parts(prev_mb0, prev_mb1, cur_sv, lin_out)), None

        (carry, cur_mb0, cur_mb1, cur_sv), _ = jax.lax.scan(
            body_peeled,
            (carry, cur_mb0, cur_mb1, cur_sv),
            (
                fsdp_prefetch._slice_range(state, 2, length - 1),  # pylint: disable=protected-access
                None if g_stacked_lb is None else g_stacked_lb[2 : length - 1],
                jnp.arange(2, length - 1, dtype=jnp.int32),
            ),
            reverse=True,
            unroll=2,
        )
      carry, lin_0 = _bwd_iter(
          carry,
          _assemble_res(_mid_x01(0), cur_mb0, cur_mb1),
          _with_cur_sv(fsdp_prefetch._slice_at(saved_mid, 0), cur_sv),  # pylint: disable=protected-access
          fsdp_prefetch._slice_at(state, 1),  # pylint: disable=protected-access
          None if g_stacked_lb is None else g_stacked_lb[1],
          1,
          _mb_parts(res_0, 0),
          _mb_parts(res_0, 1),
      )
      g_x0, g_x1, g_yp1, disp_1, disp_0, w_prev, d_params, pending, pk_0, _ = carry
    elif length > 2:
      res_0_mb1 = (res_0[4], res_0[5], res_0[7]) if use_route_res else (res_0[4], res_0[5])

      def body(carry, xs):
        g0_k, g1_k, gyp1_k, d1_k, w_k_carried, d_acc, pend = carry
        res_k, saved_k, s_k, g_lb_k, k_idx = xs
        if offload_mid:
          res_k = _tree_host_read(res_mid, k_idx - 1)
          prev_src = (res_mid[4], res_mid[5], res_mid[7]) if use_route_res else (res_mid[4], res_mid[5])
          prev_mb1_mid = _tree_host_read(prev_src, jnp.maximum(k_idx - 2, 0))
        else:
          prev_idx = jnp.maximum(k_idx - 2, 0)
          prev_mb1_mid = (
              fsdp_prefetch._slice_at(res_mid[4], prev_idx),  # pylint: disable=protected-access
              fsdp_prefetch._slice_at(res_mid[5], prev_idx),  # pylint: disable=protected-access
              *((fsdp_prefetch._slice_at(res_mid[7], prev_idx),) if use_route_res else ()),  # pylint: disable=protected-access
          )
        prev_mb1 = jax.tree.map(lambda r0, rm: jnp.where(k_idx == 1, r0, rm), res_0_mb1, prev_mb1_mid)
        p_carried_prev = _slice_param_at(params_carried, k_idx - 1, eff_scan_axis)
        p_local_cur = _slice_param_at(params_local, k_idx, eff_scan_axis)
        if ordered:
          g0_k, g1_k, gyp1_k, d1_k, res_k, saved_k, p_carried_prev, p_local_cur = jax.lax.optimization_barrier(
              (g0_k, g1_k, gyp1_k, d1_k, res_k, saved_k, p_carried_prev, p_local_cur)
          )
        d_acc = write(d_acc, rs_fn(pend, "tagged"), k_idx + 1, "tagged")  # SC1 RS(k+1) || bwd(k).
        w_km1 = wp.gather_carried(p_carried_prev)  # SC1 AG(k-1) || bwd(k).
        w_k = wp.merge_layer(w_k_carried, p_local_cur)
        g0_km1, g1_km1, gyp1_km1, d1_km1, dw_k, _, _ = _bwd_layer(
            g0_k, g1_k, gyp1_k, d1_k, g_lb_k, w_k, s_k, res_k, saved_k, prev_mb1
        )
        dw_k = rs_fn(dw_k, "untagged")
        if ordered:
          g0_km1, g1_km1, gyp1_km1, d1_km1, dw_k = jax.lax.optimization_barrier((g0_km1, g1_km1, gyp1_km1, d1_km1, dw_k))
        d_acc = write(d_acc, dw_k, k_idx, "untagged")
        return (g0_km1, g1_km1, gyp1_km1, d1_km1, w_km1, d_acc, deferred(dw_k)), None

      res_xs = jnp.zeros((length - 2, 0), jnp.int8) if offload_mid else res_mid
      g_lb_mid = None if g_stacked_lb is None else g_stacked_lb[1 : length - 1]
      (g_x0, g_x1, g_yp1, disp_1, w_prev, d_params, pending), _ = jax.lax.scan(
          body,
          (g_x0, g_x1, g_yp1, disp_1, w_prev, d_params, pending),
          (
              res_xs,
              saved_mid,
              fsdp_prefetch._slice_range(state, 1, length - 1),  # pylint: disable=protected-access
              g_lb_mid,
              jnp.arange(1, length - 1, dtype=jnp.int32),
          ),
          reverse=True,
          unroll=2,
      )

    d_params = write(d_params, rs_fn(pending, "tagged"), 1, "tagged")  # SC1 RS(1) || bwd(0).
    s_0 = fsdp_prefetch._slice_at(state, 0)  # pylint: disable=protected-access
    w_0 = wp.merge_layer(w_prev, _slice_param_at(params_local, 0, eff_scan_axis))
    g_lb_0 = None if g_stacked_lb is None else g_stacked_lb[0]
    res_0_b, saved_0_b = (res_0, saved_0) if lin_0 is None else _with_recomputed(res_0, saved_0, lin_0)
    g_x0, g_x1, _, _, dw_0, _, _ = _bwd_layer(
        g_x0, g_x1, g_yp1, disp_1, g_lb_0, w_0, s_0, res_0_b, saved_0_b, None, disp_0_curr=disp_0, pk=pk_0
    )
    d_params = write(d_params, rs_fn(dw_0), 0, "all")

  params_bar_leaves = jax.tree_util.tree_leaves(d_params)
  if ctx.scan_axis != 0 and eff_scan_axis == 0:
    params_bar_leaves = [
        jnp.moveaxis(p, 0, ctx.scan_axis) if getattr(p, "ndim", 0) > ctx.scan_axis else p for p in params_bar_leaves
    ]
  params_bar_leaves = tuple(params_bar_leaves)

  mb0_args_bar = tuple(jnp.zeros_like(x) for x in mb0_args_leaves)
  mb0_kwargs_bar = tuple(jnp.zeros_like(x) for x in mb0_kwargs_leaves)
  mb1_args_bar = tuple(jnp.zeros_like(x) for x in mb1_args_leaves)
  mb1_kwargs_bar = tuple(jnp.zeros_like(x) for x in mb1_kwargs_leaves)
  return (g_x0, g_x1, params_bar_leaves, None, mb0_args_bar, mb0_kwargs_bar, mb1_args_bar, mb1_kwargs_bar)


_custom_vjp_batch_split_pipeline.defvjp(_custom_vjp_batch_split_pipeline_fwd, _custom_vjp_batch_split_pipeline_bwd)


# Decoder-layer call arguments whose leading axis is the batch: split into the two microbatches like `x_in`.
# Any other array argument is passed whole to both microbatches; one whose leading dim equals the global batch is
# rejected rather than guessed (it may be a table that merely has a matching size, or an unknown per-token input).
BATCH_MAJOR_LAYER_ARGS = frozenset(
    {"decoder_segment_ids", "decoder_positions", "decoder_input_tokens", "bidirectional_mask"}
)


def _layer_arg_leaf_names(layer_cls, args, kwargs) -> tuple[list[str | None], list[str | None]]:
  """Returns the parameter name of every leaf of `tuple(args)` and `tuple(kwargs.items())`, in flatten order."""
  params = list(inspect.signature(layer_cls.__call__).parameters.values())
  # params[0] is `self` and params[1] the layer input; positional args bind from params[2] on.
  positional = [p for p in params[2:] if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
  args_names: list[str | None] = []
  for i, a in enumerate(args):
    name = positional[i].name if i < len(positional) else None
    args_names.extend([name] * len(jax.tree_util.tree_leaves(a)))
  kwargs_names: list[str | None] = []
  for k, v in kwargs.items():
    kwargs_names.append(None)  # The key string itself is a leaf of `tuple(kwargs.items())`.
    kwargs_names.extend([k] * len(jax.tree_util.tree_leaves(v)))
  return args_names, kwargs_names


def layer_args_unsupported_reason(layer_cls, x_in, args, kwargs) -> str | None:
  """Returns why the decoder-layer call arguments can't be split into microbatches, or None if they can.

  The decoder checks this before engaging, so an unsupported argument falls back to the regular scan with a
  warning instead of failing: an array whose leading dim is the global batch but that is not a known batch-major
  argument (`BATCH_MAJOR_LAYER_ARGS`), or a floating-point array argument (its gradient would be dropped).
  """
  sig = inspect.signature(layer_cls.__call__)
  kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters or "kwargs" in sig.parameters}
  x_ref = x_in if isinstance(x_in, jax.Array) else jax.tree_util.tree_leaves(x_in)[0]
  global_batch = x_ref.shape[0]
  args_leaves = jax.tree_util.tree_leaves(tuple(args))
  kwargs_leaves = jax.tree_util.tree_leaves(tuple(kwargs.items()))
  args_names, kwargs_names = _layer_arg_leaf_names(layer_cls, args, kwargs)
  if len(args_names) != len(args_leaves) or len(kwargs_names) != len(kwargs_leaves):
    return "the decoder layer call arguments could not be matched to its signature"
  for leaf, name in zip(args_leaves + kwargs_leaves, args_names + kwargs_names):
    if not _is_diff_leaf(leaf):
      continue
    if leaf.ndim >= 1 and leaf.shape[0] == global_batch and name not in BATCH_MAJOR_LAYER_ARGS:
      return (
          f"layer argument {name!r} (shape={leaf.shape}) has the global batch as its leading dim but is not a"
          f" known batch-major argument ({', '.join(sorted(BATCH_MAJOR_LAYER_ARGS))})"
      )
    if leaf.size > 0 and jnp.issubdtype(leaf.dtype, jnp.inexact):
      return f"layer argument {name!r} is floating point (dtype={leaf.dtype}), whose gradient would be dropped"
  return None


def split_microbatch_layer_args(layer_cls, x_in, args, kwargs, mesh, config, check_vma):
  """Splits the per-layer call arguments into microbatch leaves (shared by both batch-split engines).

  Returns:
    `(args_leaves, args_treedef, kwargs_leaves, kwargs_treedef, (mb0, mb1, static) args leaves,
    (mb0, mb1, static) kwargs leaves)`. Array leaves of `BATCH_MAJOR_LAYER_ARGS` are split on axis 0; other array
    leaves are passed whole to both microbatches; non-array leaves are static (dummy arrays in the mb lists).

  Raises:
    NotImplementedError: For an array argument that is not known to be batch-major but has the global batch as its
      leading dim, or a floating-point per-microbatch argument (its gradient would be dropped).
  """
  global_batch = x_in.shape[0]
  args_leaves, args_treedef = jax.tree_util.tree_flatten(tuple(args))
  kwargs_leaves, kwargs_treedef = jax.tree_util.tree_flatten(tuple(kwargs.items()))
  args_names, kwargs_names = _layer_arg_leaf_names(layer_cls, args, kwargs)
  if len(args_names) != len(args_leaves) or len(kwargs_names) != len(kwargs_leaves):
    raise ValueError("enable_batch_split: could not match the decoder layer call arguments to its signature.")
  dummy_arr = jnp.zeros((0,), dtype=jnp.float32)

  def _split(leaves, names):
    mb0, mb1, static = [], [], []
    for leaf, name in zip(leaves, names):
      if not _is_diff_leaf(leaf):
        mb0.append(dummy_arr)
        mb1.append(dummy_arr)
        static.append(leaf)
        continue
      batch_major = leaf.ndim >= 1 and leaf.shape[0] == global_batch
      if batch_major and name not in BATCH_MAJOR_LAYER_ARGS:
        raise NotImplementedError(
            f"enable_batch_split: decoder layer argument {name!r} (shape={leaf.shape}) has the global batch"
            f" ({global_batch}) as its leading dim but is not a known batch-major argument"
            f" ({sorted(BATCH_MAJOR_LAYER_ARGS)}); refusing to guess how to split it."
        )
      if batch_major:
        pspec = _infer_activation_pspec(leaf, mesh, config, batch_only=True)
        l0, l1 = _split_array_microbatches(leaf, pspec, mesh, check_vma)
      else:
        l0, l1 = leaf, leaf
      mb0.append(l0)
      mb1.append(l1)
      static.append(None)
    return mb0, mb1, static

  args_split = _split(args_leaves, args_names)
  kwargs_split = _split(kwargs_leaves, kwargs_names)
  _check_microbatch_leaves_nondifferentiable(args_split[0] + kwargs_split[0])
  return args_leaves, args_treedef, kwargs_leaves, kwargs_treedef, args_split, kwargs_split


def _split_args_or_fallback(layers, x_in, args, kwargs, mesh, config, check_vma):
  """`split_microbatch_layer_args`, logging a fallback instead of raising on unsupported call args."""
  try:
    return split_microbatch_layer_args(layers.__class__, x_in, args, kwargs, mesh, config, check_vma)
  except (NotImplementedError, ValueError) as e:
    warn_fallback(f"{type(layers).__name__}", str(e))
    return (None,) * 4 + ((None, None, None), (None, None, None))


def _make_scan_safe_remat_policy(remat_policy):
  """Converts `Offloadable` remat decisions to `Saveable` for the nested trip-count-one scan engine."""
  if remat_policy is None:
    return None

  def policy(prim, *args, **params):
    decision = remat_policy(prim, *args, **params)
    if isinstance(decision, jax.ad_checkpoint.Offloadable):
      return jax.ad_checkpoint.Saveable
    return decision

  return policy


def _auto_eager_plan(graphdef, params_leaves, state_leaves, x0_in, mb0_args_leaves, mb0_kwargs_leaves, ctx):
  """Builds the auto plan with the exact sample avals the forward will use (raises AutoFallback)."""

  def _probe(p_leaves, s_leaves, x0, da, dk):
    setup = _batch_split_setup(graphdef, p_leaves, s_leaves, da, dk, da, dk, ctx)
    params_t, state_t, gather_fn = setup[0], setup[1], setup[2]
    attn_route_pure, dispatch_pure = setup[6], setup[7]
    w0 = gather_fn(_slice_param_at(params_t, 0, _effective_param_scan_axis(ctx)))
    s0 = fsdp_prefetch._slice_at(state_t, 0)  # pylint: disable=protected-access
    hs, m_in, r_in, s_lb = attn_route_pure(x0, w0, s0, da, dk)
    if _uses_route_res(ctx):
      dispatch_pure(m_in, r_in, s0, w0)
    return hs, m_in, r_in, s_lb

  try:
    jax.eval_shape(
        _probe, tuple(params_leaves), tuple(state_leaves), x0_in, tuple(mb0_args_leaves), tuple(mb0_kwargs_leaves)
    )
  except NotImplementedError as e:
    if ctx.te_moe:
      raise batch_split_auto.AutoFallback("unsupported_te_moe", str(e)) from e
    if ctx.ragged_a2a:
      raise batch_split_auto.AutoFallback("unsupported_ragged", str(e)) from e
    raise


def apply_layers_with_batch_split(
    layers,
    x_in,
    *args,
    length: int,
    mesh,
    config,
    remat_policy: Any = None,
    prevent_cse: bool = True,
    **kwargs,
):
  """Runs a homogeneous scanned NNX MoE layer stack with Option B generalized batch-split.

  Args:
    layers: The scanned (layer-stacked) NNX MoE module implementing the batch-split adapter.
    x_in: The input activation of the first layer, shape `(batch, seq, emb)`.
    *args: Positional arguments forwarded to each layer call.
    length: Number of layers in the stack.
    mesh: The device mesh.
    config: The MaxText config.
    remat_policy: Optional JAX checkpoint policy (None for full remat).
    prevent_cse: Forwarded to `jax.checkpoint` when `remat_policy` is non-None.
    **kwargs: Keyword arguments forwarded to each layer call.

  Returns:
    `(final_y, layers, None)` with `moe_lb_loss` and `moe_bias_updates` sown onto `layers`
    when enabled.
  """
  if length == 0:
    return x_in, layers, None
  if not isinstance(x_in, jax.Array):
    # Pytree carries (e.g. a dict of streams) run on the nested engine, which threads arbitrary carries.
    from maxtext.layers import batch_split_inhomogeneous  # pylint: disable=import-outside-toplevel

    return batch_split_inhomogeneous.apply_layers_with_batch_split(
        layers,
        ([nnx.split(layers, nnx.Param, ...)], ("single",)),
        x_in,
        *args,
        length=length,
        mesh=mesh,
        config=config,
        metadata_axis_name="layers",
        remat_policy=_make_scan_safe_remat_policy(remat_policy),
        prevent_cse=prevent_cse,
        **kwargs,
    )

  uses_qwix = hasattr(layers, "qwix_path") or (
      bool(getattr(config, "quantization", "")) and bool(getattr(config, "use_qwix_quantization", False))
  )
  wants_prefetch = bool(getattr(config, "prefetch_fsdp_weights", False))
  use_fsdp_prefetch = wants_prefetch and fsdp_prefetch.mesh_uses_fsdp(mesh)
  graphdef, params, state = nnx.split(layers, nnx.Param, ...)
  scan_axis = config.param_scan_axis
  params, state = fsdp_prefetch._layer_major(params, state, scan_axis, length, move_scan_axis=False)  # pylint: disable=protected-access
  ep_gather_specs, ep_layer_shardings = (
      _resolve_ep_weight_dedup(params, mesh, scan_axis, config) if wants_prefetch and not use_fsdp_prefetch else ((), ())
  )
  if ep_gather_specs:
    use_fsdp_prefetch = True
  if use_fsdp_prefetch and config.shard_mode == ShardMode.EXPLICIT and uses_qwix:
    if not fsdp_prefetch.qwix_supports_explicit_sharding():
      raise ValueError(
          "enable_batch_split=True with prefetch_fsdp_weights=True, shard_mode='explicit', and Qwix quantization"
          " requires a qwix version that includes google/qwix#455 (explicit sharding support)."
      )

  fsdp_prefetch._register_overlap_transform(mesh)  # pylint: disable=protected-access

  sig = inspect.signature(layers.__class__.__call__)
  valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters or "kwargs" in sig.parameters}

  check_vma = bool(config.check_vma) if config.shard_mode == ShardMode.EXPLICIT else False
  x_in = _maybe_reshard_explicit_3d_input(x_in, mesh, config)
  split_reason = local_batch_split_reason(x_in, mesh, config)
  if split_reason is not None:
    warn_fallback(f"{type(layers).__name__} ({length} layers)", split_reason)
    return None
  x_pspec = _infer_activation_pspec(x_in, mesh, config)
  x0_in, x1_in = _split_array_microbatches(x_in, x_pspec, mesh, check_vma)

  (
      args_leaves,
      args_treedef,
      kwargs_leaves,
      kwargs_treedef,
      (mb0_args_leaves, mb1_args_leaves, static_args_leaves),
      (mb0_kwargs_leaves, mb1_kwargs_leaves, static_kwargs_leaves),
  ) = _split_args_or_fallback(layers, x_in, args, valid_kwargs, mesh, config, check_vma)
  if args_leaves is None:
    return None
  lb_weights_fn = None
  if config.load_balance_loss_weight > 0.0:
    lb_weights_fn = make_lb_microbatch_weights_fn(
        layers.__class__, config, x_in, args, valid_kwargs, args_leaves, kwargs_leaves
    )

  params_leaves, params_treedef = jax.tree_util.tree_flatten(params)
  state_leaves, state_treedef = jax.tree_util.tree_flatten(state)

  bwd_box = {}

  def bwd_cache(build=None):
    if build is not None:
      bwd_box["bundle"] = build()
    if "bundle" not in bwd_box:
      raise RuntimeError("batch_split backward bundle was not populated during forward trace.")
    return bwd_box["bundle"]

  offload_layer_inputs = _should_offload_layer_inputs(config)
  engine_remat_policy = (
      fsdp_prefetch._keep_layer_inputs_on_device(remat_policy) if offload_layer_inputs else remat_policy  # pylint: disable=protected-access
  )
  sparse_core_id = fsdp_prefetch._default_sparse_core_id(mesh)  # pylint: disable=protected-access
  dcn_axes = fsdp_prefetch._dcn_mesh_axes(mesh, config)  # pylint: disable=protected-access
  auto_unit = batch_split_auto.AutoUnit(type(layers).__name__, config, "homogeneous")
  ragged_a2a = batch_split_auto.uses_ragged_a2a(config)
  te_moe = batch_split_auto.uses_te_moe(config)
  plan_ctx = _BatchSplitCtx(
      mesh=mesh,
      shard_mode=config.shard_mode,
      debug_sharding=config.debug_sharding,
      scan_axis=scan_axis,
      static_args_leaves=tuple(static_args_leaves),
      static_kwargs_leaves=tuple(static_kwargs_leaves),
      params_treedef=params_treedef,
      state_treedef=state_treedef,
      args_treedef=args_treedef,
      kwargs_treedef=kwargs_treedef,
      use_fsdp_prefetch=use_fsdp_prefetch,
      defer_grad_reduce_scatter=bool(getattr(config, "prefetch_fsdp_defer_grad_reduce_scatter", False))
      and use_fsdp_prefetch,
      offload_layer_inputs=offload_layer_inputs,
      sparse_core_id=sparse_core_id,
      bwd_cache=bwd_cache,
      dcn_axes=dcn_axes,
      remat_policy=engine_remat_policy,
      prevent_cse=prevent_cse,
      replicated_red_axes=(),
      lb_weights_fn=lb_weights_fn,
      auto=auto_unit,
      ragged_a2a=ragged_a2a,
      te_moe=te_moe,
      ep_gather_specs=ep_gather_specs,
      ep_layer_shardings=ep_layer_shardings,
      te_fp8_prefetch_dense=bool(getattr(config, "te_fp8_prefetch_dense", False)),
      recompute_moe_input=bool(getattr(config, "batch_split_recompute_moe_input", False)),
  )
  try:
    _auto_eager_plan(graphdef, params_leaves, state_leaves, x0_in, mb0_args_leaves, mb0_kwargs_leaves, plan_ctx)
  except batch_split_auto.AutoFallback as e:
    if e.code == "non_additive_post":
      from maxtext.layers import batch_split_inhomogeneous  # pylint: disable=import-outside-toplevel

      max_logging.info(
          f"enable_batch_split: {type(layers).__name__}: post-MoE region is not a residual add;"
          " running the stack on the nested engine as a single group."
      )
      return batch_split_inhomogeneous.apply_layers_with_batch_split(
          layers,
          ([nnx.split(layers, nnx.Param, ...)], ("single",)),
          x_in,
          *args,
          length=length,
          mesh=mesh,
          config=config,
          metadata_axis_name="layers",
          remat_policy=_make_scan_safe_remat_policy(remat_policy),
          prevent_cse=prevent_cse,
          **kwargs,
      )
    warn_fallback(f"{type(layers).__name__} ({length} layers)", str(e))
    return None
  max_logging.info(f"enable_batch_split: {type(layers).__name__} plan {auto_unit.main.summary}")
  gather_dtypes = (
      _infer_ep_gather_dtypes(auto_unit.main, params, ep_gather_specs, params_leaves, config) if ep_gather_specs else ()
  )
  replicated_red_axes: tuple[tuple[str, ...], ...] = ()
  if use_fsdp_prefetch and config.shard_mode == ShardMode.EXPLICIT:
    layer_shardings_probe = [_per_layer_sharding_at_axis(p, mesh, scan_axis) for p in params_leaves]
    p0_sds_leaves = [
        jax.ShapeDtypeStruct(
            (
                p.shape[: (scan_axis if p.ndim > scan_axis else 0)]
                + p.shape[(scan_axis if p.ndim > scan_axis else 0) + 1 :]
                if getattr(p, "ndim", 0) > 0
                else p.shape
            ),
            p.dtype,
            sharding=s,
        )
        for p, s in zip(params_leaves, layer_shardings_probe)
    ]
    s0_sds_tree = jax.eval_shape(lambda st: fsdp_prefetch._slice_at(st, 0), state)  # pylint: disable=protected-access
    replicated_red_axes = _probe_replicated_reduction_axes(
        per_layer_params_leaves=p0_sds_leaves,
        params_treedef=params_treedef,
        layer_shardings=layer_shardings_probe,
        s0_tree=s0_sds_tree,
        x0_sample=x0_in,
        mb0_args_leaves=mb0_args_leaves,
        mb0_kwargs_leaves=mb0_kwargs_leaves,
        static_args_leaves=tuple(static_args_leaves),
        static_kwargs_leaves=tuple(static_kwargs_leaves),
        args_treedef=args_treedef,
        kwargs_treedef=kwargs_treedef,
        graphdef=graphdef,
        mesh=mesh,
        shard_mode=config.shard_mode,
        debug_sharding=config.debug_sharding,
        sparse_core_id=sparse_core_id,
        x_pspec=x_pspec,
        dcn_axes=dcn_axes,
        auto=auto_unit,
        ep_gather_specs=ep_gather_specs,
        gather_dtypes=gather_dtypes,
        te_moe=te_moe,
    )

  ctx = _BatchSplitCtx(
      mesh=mesh,
      shard_mode=config.shard_mode,
      debug_sharding=config.debug_sharding,
      scan_axis=scan_axis,
      static_args_leaves=tuple(static_args_leaves),
      static_kwargs_leaves=tuple(static_kwargs_leaves),
      params_treedef=params_treedef,
      state_treedef=state_treedef,
      args_treedef=args_treedef,
      kwargs_treedef=kwargs_treedef,
      use_fsdp_prefetch=use_fsdp_prefetch,
      defer_grad_reduce_scatter=bool(getattr(config, "prefetch_fsdp_defer_grad_reduce_scatter", False))
      and use_fsdp_prefetch,
      offload_layer_inputs=offload_layer_inputs,
      sparse_core_id=sparse_core_id,
      bwd_cache=bwd_cache,
      dcn_axes=dcn_axes,
      remat_policy=engine_remat_policy,
      prevent_cse=prevent_cse,
      replicated_red_axes=replicated_red_axes,
      lb_weights_fn=lb_weights_fn,
      auto=auto_unit,
      ragged_a2a=ragged_a2a,
      te_moe=te_moe,
      ep_gather_specs=ep_gather_specs,
      ep_layer_shardings=ep_layer_shardings,
      gather_dtypes=gather_dtypes,
      te_fp8_prefetch_dense=bool(getattr(config, "te_fp8_prefetch_dense", False)),
      recompute_moe_input=bool(getattr(config, "batch_split_recompute_moe_input", False)),
  )

  x0_final, x1_final, stacked_lb, stacked_bias, stacked_overflow, stacked_te_cap = _custom_vjp_batch_split_pipeline(
      graphdef,
      x0_in,
      x1_in,
      tuple(params_leaves),
      tuple(state_leaves),
      tuple(mb0_args_leaves),
      tuple(mb0_kwargs_leaves),
      tuple(mb1_args_leaves),
      tuple(mb1_kwargs_leaves),
      length,
      ctx,
  )

  out_pspec = _infer_activation_pspec(x0_final, mesh, config)
  final_y = _merge_array_microbatches(x0_final, x1_final, out_pspec, mesh, check_vma)

  auto_sows_lb = auto_unit is None or auto_unit.main is None or auto_unit.main.sows_lb
  auto_sows_bias = (
      auto_unit.main.sows_bias if (auto_unit is not None and auto_unit.main is not None) else sows_bias_updates(layers)
  )
  if config.load_balance_loss_weight > 0.0 and stacked_lb is not None and auto_sows_lb:
    if hasattr(layers, "moe_lb_loss"):
      delattr(layers, "moe_lb_loss")
    layers.sow(nnx.Intermediate, "moe_lb_loss", stacked_lb)
  if config.routed_bias and config.routed_bias_update_rate > 0.0 and stacked_bias is not None and auto_sows_bias:
    if hasattr(layers, "moe_bias_updates"):
      delattr(layers, "moe_bias_updates")
    layers.sow(nnx.Intermediate, "moe_bias_updates", stacked_bias)
  if stacked_overflow is not None:
    # Same per-device flags as the regular path's `moe_has_overflow` (moe_dropless_fallback='step' replays on them).
    if hasattr(layers, "moe_has_overflow"):
      delattr(layers, "moe_has_overflow")
    layers.sow(nnx.Intermediate, "moe_has_overflow", stacked_overflow)
  auto_sows_te_cap = auto_unit is None or auto_unit.main is None or auto_unit.main.sows_te_moe_capacity
  if stacked_te_cap is not None and auto_sows_te_cap:
    for cap_name, cap_val in zip(
        ("te_moe_total_recv_tokens", "te_moe_recv_capacity_per_rank", "te_moe_capacity_overflow"),
        stacked_te_cap,
    ):
      if hasattr(layers, cap_name):
        delattr(layers, cap_name)
      layers.sow(nnx.Intermediate, cap_name, cap_val)

  return final_y, layers, None
