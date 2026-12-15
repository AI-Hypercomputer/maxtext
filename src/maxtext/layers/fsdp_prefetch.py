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

"""FSDP weight prefetching for a scanned (layer-stacked) decoder layer stack.

Enabled with `prefetch_fsdp_weights=True` (requires `scan_layers=True`). Instead of letting XLA
all-gather each layer's FSDP-sharded weights right before the layer runs, the layer loop is written
by hand so that the all-gather (AG) of layer k+1's weights overlaps the compute of layer k in the
forward pass, and the AG of layer k-1's weights overlaps the recompute + vjp of layer k in the
backward pass, followed by a reduce-scatter (RS) of layer k's weight gradients.

The all-gathers and reduce-scatters are explicit collectives (`all_gather` / `psum_scatter` inside
`shard_map`).

See `_custom_vjp_prefetch_pipeline` for the design.
"""

import collections
import functools
import inspect
import math

from flax import nnx
import jax
from jax import ad_checkpoint
from jax.experimental.layout import Layout, with_layout_constraint
import jax.numpy as jnp
from jax.sharding import NamedSharding
from maxtext.common import common_types
from maxtext.common.common_types import ShardMode
from maxtext.layers import quantizations
from maxtext.utils import max_logging, maxtext_utils_nnx, sharding


def _on_sparse_core(fn, core_id, x=None):
  """Runs `fn` in a SparseCore `compute_on` region pinned to SparseCore `core_id` (`fn` itself if None).

  Collectives on one SparseCore run in order, so pinning the FSDP prefetch collectives to their own
  SparseCore keeps them from queueing behind (or delaying) the layer's other SparseCore work, such as
  MoE token gathers/scatters and expert-parallel collectives, which XLA then places on the other core.
  """
  if core_id is None or core_id < 0:
    return fn
  if x is not None and (x.ndim < 2 or x.shape[-1] < 128):
    # Vectors and narrow weights (e.g. norm scales) need reshapes the SparseCore compiler does not
    # support inside the region; leave those collectives to XLA.
    return fn
  from jax.experimental.compute_on import compute_on  # pylint: disable=import-outside-toplevel

  return compute_on(
      fn,
      compute_type="tpu_sparsecore",
      out_memory_spaces=jax.memory.Space.Device,
      compiler_options={"sparse_core_config": {"core_ids": [core_id]}},
  )


def _dcn_mesh_axes(mesh, config=None) -> frozenset[str]:
  """Mesh axis names of `mesh` (of size > 1) that span multiple slices (DCN).

  The prefetch pipeline assumes multi-slice training keeps the FSDP axes within a slice and runs
  data parallelism (e.g. `dcn_data_parallelism`) across slices: the DCN axes found here are then
  batch axes, whose gradient all-reduce gets its own pipeline stage (see
  `_custom_vjp_prefetch_pipeline_bwd`). FSDP axes that span slices still give correct gradients, but
  their collectives are left to XLA (not pinned to a SparseCore) and are not tuned.
  """
  dcn = set()
  axis_names = getattr(mesh, "axis_names", None)
  devices = None if isinstance(mesh, jax.sharding.AbstractMesh) else getattr(mesh, "devices", None)
  if (
      axis_names is not None
      and devices is not None
      and getattr(devices, "size", 0) > 0
      and devices.ndim == len(axis_names)
  ):
    for i, name in enumerate(axis_names):
      if devices.shape[i] <= 1:
        continue
      rows = iter(devices.swapaxes(0, i).reshape(devices.shape[i], -1))
      ref = [getattr(d, "slice_index", 0) for d in next(rows)]
      if any([getattr(d, "slice_index", 0) for d in row] != ref for row in rows):
        dcn.add(name)
  if config is not None and axis_names is not None:
    cfg_axes = getattr(config, "mesh_axes", None)
    cfg_dcn = getattr(config, "dcn_parallelism", None)
    if cfg_axes is not None and cfg_dcn is not None:
      for name, deg in zip(cfg_axes, cfg_dcn):
        if deg and deg > 1 and mesh.shape.get(name, 1) > 1:
          dcn.add(name)
    for name, attr in (
        ("data", "dcn_data_parallelism"),
        ("fsdp", "dcn_fsdp_parallelism"),
        ("fsdp_transpose", "dcn_fsdp_transpose_parallelism"),
        ("expert", "dcn_expert_parallelism"),
        ("context", "dcn_context_parallelism"),
        ("context_usp_ulysses", "dcn_context_usp_ulysses_parallelism"),
    ):
      if (getattr(config, attr, 1) or 1) > 1 and mesh.shape.get(name, 1) > 1:
        dcn.add(name)
  return frozenset(dcn)


def _apply_sharding_hint(
    w, mesh, shard_mode, debug_sharding=False, src_sharding=None, sparse_core_id=None, dcn_axes=frozenset()
):
  """All-gathers `w` over the FSDP mesh axes by resharding it to its FSDP-stripped sharding.

  Leaves without a NamedSharding are returned unchanged. `src_sharding` overrides the sharding read
  from `w`'s type: in auto mode the traced type does not carry the FSDP axes, so the caller passes the
  parameter's sharding derived from its logical-axis metadata instead.
  """
  w_sharding = src_sharding or getattr(jax.typeof(w), "sharding", None) or getattr(w, "sharding", None)
  if not isinstance(w_sharding, NamedSharding) or w_sharding.spec is None:
    return w
  src_sharding = NamedSharding(mesh, w_sharding.spec)
  if shard_mode != ShardMode.EXPLICIT:
    # In auto mode, pin the source to its FSDP-sharded layout so the gather is not hoisted onto the
    # stored parameter (which would materialize the whole gathered stack).
    w = jax.lax.with_sharding_constraint(w, src_sharding)
  gathered_sharding = sharding.remove_fsdp_from_sharding(src_sharding)
  out = _explicit_fsdp_all_gather(
      w,
      mesh,
      src_sharding.spec,
      gathered_sharding.spec,
      reduced=shard_mode == ShardMode.EXPLICIT,
      sparse_core_id=sparse_core_id,
      dcn_axes=dcn_axes,
  )
  if out is not None:
    return out
  return sharding.maybe_shard_with_name(w, gathered_sharding, shard_mode=shard_mode, debug_sharding=debug_sharding)


# Mesh axes, besides the FSDP axes, that activations are batch- or sequence-sharded over
# (`activation_batch` and `activation_length` in `base.yml`): the gradient of every layer weight is
# summed over them.
_BATCH_AXES = ("data", "expert", "context", "context_usp_ulysses")


def _extra_batch_axes(mesh, spec, ax):
  """`_BATCH_AXES` (of size > 1) that `spec` neither shards over nor lists in the FSDP axes `ax`."""
  used = {a for entry in spec for a in ((entry,) if isinstance(entry, str) else (entry or ()))}
  return tuple(a for a in _BATCH_AXES if mesh.shape.get(a, 1) > 1 and a not in used and a not in ax)


def _expected_unreduced_axes(mesh, src_spec, fsdp_axes):
  return frozenset(fsdp_axes) | frozenset(_extra_batch_axes(mesh, src_spec, fsdp_axes))


def _sparse_core_all_gather(x, ax_name, dim, sparse_core_id, *, to=None):
  """All-gathers `x` over `ax_name` along `dim`, pinning to `sparse_core_id` when set.

  When pinned to a SparseCore, moves `dim` to axis 0, pins the `compute_on` boundary to row-major
  layout so the lowered gather always updates along the physical major-most dimension, and
  zero-pads a narrow minor dimension (< 128) up to 128 so every 2D+ weight stays on the dedicated
  SparseCore instead of falling back to an unpinned collective that synchronizes across SparseCores.
  """
  ag_kwargs = {"axis": dim, "tiled": True}
  if to is not None:
    ag_kwargs["to"] = to
  if sparse_core_id is None or sparse_core_id < 0 or x.ndim < 2:
    return jax.lax.all_gather(x, ax_name, **ag_kwargs)
  if dim != 0:
    x = jnp.moveaxis(x, dim, 0)
    ag_kwargs["axis"] = 0
  orig_last = x.shape[-1]
  pad_last = 128 - orig_last if orig_last < 128 else 0
  if pad_last:
    x = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad_last)])
  row_major = Layout(tuple(range(x.ndim)))

  def _ag(t):
    t = with_layout_constraint(t, row_major)
    out = jax.lax.all_gather(t, ax_name, **ag_kwargs)
    return with_layout_constraint(out, row_major)

  x = _on_sparse_core(_ag, sparse_core_id, x)(x)
  if pad_last:
    x = jax.lax.slice_in_dim(x, 0, orig_last, axis=-1)
  if dim != 0:
    x = jnp.moveaxis(x, 0, dim)
  return x


def _explicit_fsdp_all_gather(w, mesh, src_spec, gathered_spec, reduced=False, sparse_core_id=None, dcn_axes=frozenset()):
  """All-gathers `w` over its FSDP mesh axes with an explicit all_gather.

  With `reduced` (explicit sharding mode, one gathered dimension), the result is typed `reduced` over
  the FSDP axes. The gradient of a reduced value is `unreduced` (per-device partial sums), so the
  backward pass emits no all-reduce for it and `_explicit_fsdp_reduce_scatter` performs the only
  reduction.

  With `sparse_core_id`, intra-slice FSDP gathers run on that SparseCore (see `_on_sparse_core`);
  dimensions whose FSDP axes intersect `dcn_axes` stay unpinned so XLA can lower the cross-slice
  transfer (FSDP is expected to stay within a slice; see `_dcn_mesh_axes`).

  Returns None (the caller falls back to resharding) if the FSDP axes of a dimension are not its
  minor-most mesh axes, since a tiled gather would then not produce the target layout.
  """
  spec = tuple(src_spec) + (None,) * (w.ndim - len(tuple(src_spec)))
  dims = []
  for i, entry in enumerate(spec):
    axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
    axes = tuple(a for a in axes if mesh.shape[a] > 1)
    fsdp = sharding.fsdp_axes_for_dim(axes)
    if not fsdp:
      continue
    if axes[len(axes) - len(fsdp) :] != fsdp:
      return None
    dims.append((i, fsdp))
  if not dims:
    return None

  if reduced and len(dims) == 1:
    dim, ax = dims[0]
    sc_id = None if bool(frozenset(ax) & dcn_axes) else sparse_core_id
    gathered = tuple(gathered_spec) + (None,) * (w.ndim - len(tuple(gathered_spec)))
    # Size-1 FSDP (co-)axes (e.g. `fsdp_transpose`, `context`), which `ax` skips but `gathered_spec`
    # strips, are first resharded away (a no-op on the data); otherwise the output would be typed as
    # varying over axes the out_specs replicate.
    in_spec = []
    for entry in spec:
      entry_axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
      stripped = set(sharding.fsdp_axes_for_dim(entry_axes))
      kept = tuple(a for a in entry_axes if a not in stripped or mesh.shape[a] > 1)
      in_spec.append(kept if len(kept) > 1 else (kept[0] if kept else None))
    in_spec = jax.sharding.PartitionSpec(*in_spec)
    if tuple(in_spec) != spec:
      w = jax.sharding.reshard(w, NamedSharding(mesh, in_spec))

    # Activations are batch-sharded over `_BATCH_AXES` (e.g. `expert` under expert parallelism). A
    # weight replicated over such an axis (e.g. the MoE router, whose `embed_router` dimension is
    # sharded over `fsdp` only) contracts over it in its gradient as well, so it is also typed `reduced`
    # over it: the weight already holds the same value on those devices, and its gradient then comes
    # back `unreduced` over every axis it must be summed over.
    extra = _extra_batch_axes(mesh, in_spec, ax)

    def gather_reduced(x):
      x = _sparse_core_all_gather(x, ax if len(ax) > 1 else ax[0], dim, sc_id, to="reduced")
      if extra:
        x = jax.lax.pcast(x, extra if len(extra) > 1 else extra[0], to="reduced")
      return x

    return jax.shard_map(
        gather_reduced,
        mesh=mesh,
        in_specs=in_spec,
        out_specs=jax.sharding.PartitionSpec(*gathered, reduced=frozenset(ax) | frozenset(extra)),
    )(w)

  def gather_all(x):
    for i, ax in dims:
      sc_id = None if bool(frozenset(ax) & dcn_axes) else sparse_core_id
      x = _sparse_core_all_gather(x, ax if len(ax) > 1 else ax[0], i, sc_id)
    return x

  return jax.shard_map(
      gather_all, mesh=mesh, in_specs=jax.sharding.PartitionSpec(*spec), out_specs=gathered_spec, check_vma=False
  )(w)


def _fsdp_scatter_dim(ndim, mesh, src_spec):
  """Returns (dim, fsdp_axes) of the single dimension a gradient is reduce-scattered over, else None.

  None if no dimension or more than one is FSDP-sharded (chained FSDP collectives must be independent),
  or if the FSDP axes of the dimension are not its minor-most mesh axes.
  """
  spec = tuple(src_spec) + (None,) * (ndim - len(tuple(src_spec)))
  dims = []
  for i, entry in enumerate(spec):
    axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
    axes = tuple(a for a in axes if mesh.shape[a] > 1)
    fsdp = sharding.fsdp_axes_for_dim(axes)
    if not fsdp:
      continue
    if axes[len(axes) - len(fsdp) :] != fsdp:
      return None
    dims.append((i, fsdp))
  if len(dims) != 1:
    return None
  dim, fsdp_axes = dims[0]
  return dim, fsdp_axes


def _is_unreduced_over(g, axes):
  g_spec = getattr(getattr(jax.typeof(g), "sharding", None), "spec", None)
  return g_spec is not None and frozenset(g_spec.unreduced) == frozenset(axes)


def _pin_scatter_dim_major(g, dim):
  """Lays `g` out with dimension `dim` major-most before it is reduce-scattered over `dim`.

  XLA does not offload a reduce-scatter over a physically minor dimension to the SparseCore as one and
  instead rewrites it into an all-reduce plus slice. That happens for kernels sharded on their last
  dimension (e.g. a [F, D/fsdp] output projection) and for gradients of transposed matmuls (laid out
  {0, 1}) unless their layout is pinned.
  """
  return with_layout_constraint(g, Layout((dim,) + tuple(i for i in range(g.ndim) if i != dim)))


def _is_valid_sc_rs_minor_tiles(k):
  """Whether `k` minor 128-element tiles can be partitioned by XLA's 3D SparseCore reduce-scatter."""
  if k <= 0 or k % 3 != 0:
    return False
  rem = k // 3
  while rem % 2 == 0:
    rem //= 2
  return rem in (1, 3, 5)


def _sc_rs_padded_minor_size(n):
  """Rounds minor dimension `n` up (if needed) so 3D SparseCore reduce-scatter does not decompose to all-reduce."""
  if n < 384 or n % 128 != 0:
    return n
  k = n // 128
  if _is_valid_sc_rs_minor_tiles(k):
    return n
  k = ((k + 2) // 3) * 3
  while not _is_valid_sc_rs_minor_tiles(k):
    k += 3
  return k * 128


def _pad_unreduced(x, pad_width, axes):
  """Zero-pads `x`, which is unreduced over the mesh `axes`, so that the result stays unreduced.

  `jax.lax.pad` requires the padding value to be unreduced over the same mesh axes as the operand,
  so the zero padding value is cast to unreduced over `axes` first (padding with zeros does not
  change the sum over `axes`).
  """
  zero = jax.lax.pcast(jax.lax.pcast(jnp.zeros((), x.dtype), axes, to="varying"), axes, to="unreduced")
  return jax.lax.pad(x, zero, [(lo, hi, 0) for lo, hi in pad_width])


def _explicit_fsdp_reduce_scatter(
    g,
    mesh,
    src_spec,
    gathered_spec,
    pad_minor=False,
    sparse_core_id=None,
    dcn_axes=frozenset(),
    defer_dcn_all_reduce=False,
):
  """Reduce-scatters a gathered-weight gradient `g` over its FSDP mesh axes.

  The inverse of the `reduced` `_explicit_fsdp_all_gather`: `g` is `unreduced` over the FSDP axes
  (each device holds a partial sum) with the gathered sharding `gathered_spec`, and the result is the
  summed gradient with the parameter's FSDP sharding `src_spec`. With `pad_minor`, the minor dimension
  of a 2D gradient is padded (if needed) so the SparseCore reduce-scatter is not decomposed into an
  all-reduce. With `sparse_core_id`, intra-slice FSDP reduce-scatters run on that SparseCore (see
  `_on_sparse_core`). With `defer_dcn_all_reduce`, any extra batch axes in `dcn_axes` (e.g. `data`
  over DCN) remain `unreduced` on the `1 / FSDP`-sized output so `_explicit_fsdp_dcn_all_reduce` can
  pipeline the cross-slice all-reduce one backward layer later.

  Returns None (the caller falls back to resharding) if `g` is not unreduced over exactly the FSDP
  axes of a single dimension: reduce-scattering an already-reduced gradient would sum it again.
  """
  scatter = _fsdp_scatter_dim(g.ndim, mesh, src_spec)
  if scatter is None or not _is_unreduced_over(g, _expected_unreduced_axes(mesh, src_spec, scatter[1])):
    return None
  dim, ax = scatter
  extra = _extra_batch_axes(mesh, src_spec, ax)
  dcn_extra = tuple(a for a in extra if a in dcn_axes) if defer_dcn_all_reduce else ()
  ici_extra = tuple(a for a in extra if a not in dcn_extra)
  sc_id = None if (sparse_core_id is None or sparse_core_id < 0 or bool(frozenset(ax) & dcn_axes)) else sparse_core_id
  spec = tuple(src_spec) + (None,) * (g.ndim - len(tuple(src_spec)))
  gathered = tuple(gathered_spec) + (None,) * (g.ndim - len(tuple(gathered_spec)))
  is_tpu = is_tpu_mesh(mesh)
  g_spec = jax.typeof(g).sharding.spec
  minor_dim = 1 - dim if is_tpu and pad_minor and g.ndim == 2 else None
  orig_minor = g.shape[minor_dim] if minor_dim is not None and gathered[minor_dim] is None else None
  padded_minor = _sc_rs_padded_minor_size(orig_minor) if orig_minor is not None else None
  if is_tpu and (padded_minor is None or padded_minor == orig_minor):
    g = _pin_scatter_dim_major(g, dim)

  def psum_scatter(x):
    if padded_minor is not None and padded_minor > orig_minor:
      pad_width = [(0, 0)] * x.ndim
      pad_width[minor_dim] = (0, padded_minor - orig_minor)
      x = _pad_unreduced(x, pad_width, tuple(ax) + tuple(extra))
      x = _pin_scatter_dim_major(x, dim)
    ax_name = ax if len(ax) > 1 else ax[0]
    use_sc = sc_id is not None and x.ndim >= 2
    reshape_2d_minor = None
    if use_sc and x.ndim == 2 and (x.shape[dim] // math.prod(mesh.shape[a] for a in ax)) % 8 != 0:
      # SparseCore `compute_on` reduce-scatter can corrupt 2D tensors whose per-core scattered
      # sublane dimension is not a multiple of 8 (e.g. `[6144, 2048]` over 512 cores -> `[12, 2048]`).
      # Reshape `[D0, M]` to 3D `[D0, 8, M // 8]` so the sublane dimension is 8-aligned while keeping
      # SparseCore overlap; fall back to unpinned `psum_scatter` when `M` is not divisible by 8.
      other_dim = 1 - dim
      if x.shape[other_dim] > 0 and x.shape[other_dim] % 8 == 0:
        reshape_2d_minor = x.shape[other_dim]
      else:
        use_sc = False
    if use_sc:
      # `compute_on` outlines its body into an HLO `call` whose boundary defaults to row-major
      # layout, ignoring `_pin_scatter_dim_major` outside the call and turning a non-dim-0
      # scatter into a minor-dimension SparseCore reduce-scatter (which XLA can rewrite into an
      # all-reduce + dynamic-slice on 2D weights like `bf16[2048, 7168]`, or miscompile on 3D+
      # weights like `bf16[128, 128, 7168]` sharded on `dim=2`). Moving `dim` to axis 0 across
      # the `compute_on` boundary makes the call
      # parameter row-major with the scatter dimension major-most, and zero-padding a narrow minor
      # dimension (< 128) keeps every 2D+ gradient on the dedicated SparseCore.
      if dim != 0:
        x = jnp.moveaxis(x, dim, 0)
      if reshape_2d_minor is not None:
        x = x.reshape((x.shape[0], 8, reshape_2d_minor // 8))
      orig_last = x.shape[-1]
      pad_last = 128 - orig_last if orig_last < 128 else 0
      if pad_last:
        pad_width = [(0, 0)] * (x.ndim - 1) + [(0, pad_last)]
        x = _pad_unreduced(x, pad_width, tuple(ax) + tuple(extra))
      row_major = Layout(tuple(range(x.ndim)))

      def _rs(t):
        t = with_layout_constraint(t, row_major)
        out = jax.lax.psum_scatter(t, axis_name=ax_name, scatter_dimension=0, tiled=True)
        return with_layout_constraint(out, row_major)

      x = _on_sparse_core(_rs, sc_id, x)(x)
      if pad_last:
        x = jax.lax.slice_in_dim(x, 0, orig_last, axis=-1)
      if reshape_2d_minor is not None:
        x = x.reshape((x.shape[0], reshape_2d_minor))
      if dim != 0:
        x = jnp.moveaxis(x, 0, dim)
    else:
      x = jax.lax.psum_scatter(x, ax_name, scatter_dimension=dim, tiled=True)
    if ici_extra:
      x = jax.lax.psum(x, ici_extra if len(ici_extra) > 1 else ici_extra[0])
    if padded_minor is not None and padded_minor > orig_minor:
      x = jax.lax.slice_in_dim(x, 0, orig_minor, axis=minor_dim)
    return x

  out_spec = (
      jax.sharding.PartitionSpec(*spec, unreduced=frozenset(dcn_extra), unreduced_kind=g_spec.unreduced_kind)
      if dcn_extra
      else jax.sharding.PartitionSpec(*spec)
  )
  return jax.shard_map(
      psum_scatter,
      mesh=mesh,
      in_specs=jax.sharding.PartitionSpec(
          *gathered, unreduced=frozenset(ax) | frozenset(extra), unreduced_kind=g_spec.unreduced_kind
      ),
      out_specs=out_spec,
  )(g)


def _explicit_fsdp_dcn_all_reduce(g, mesh, src_spec):
  """All-reduces an ICI-reduce-scattered weight gradient `g` over any remaining unreduced DCN batch axes."""
  g_sharding = getattr(jax.typeof(g), "sharding", None)
  if not isinstance(g_sharding, NamedSharding) or not g_sharding.spec.unreduced:
    return g
  g_spec = g_sharding.spec
  axes = tuple(a for a in mesh.axis_names if a in g_spec.unreduced)
  if not axes:
    return g
  spec = tuple(src_spec) + (None,) * (g.ndim - len(tuple(src_spec)))
  ax_name = axes if len(axes) > 1 else axes[0]
  return jax.shard_map(
      lambda x: jax.lax.psum(x, ax_name),
      mesh=mesh,
      in_specs=jax.sharding.PartitionSpec(*spec, unreduced=g_spec.unreduced, unreduced_kind=g_spec.unreduced_kind),
      out_specs=jax.sharding.PartitionSpec(*spec),
  )(g)


def explicit_fsdp_weight(w, mesh):
  """All-gathers an unscanned FSDP-sharded weight in forward and reduce-scatters its gradient in backward."""
  w_sharding = getattr(jax.typeof(w), "sharding", None) or getattr(w, "sharding", None)
  if not isinstance(w_sharding, NamedSharding) or w_sharding.spec is None:
    return w
  src_sharding = NamedSharding(mesh, w_sharding.spec)
  scatter = _fsdp_scatter_dim(w.ndim, mesh, src_sharding.spec)
  if scatter is None:
    return w
  gathered_sharding = sharding.remove_fsdp_from_sharding(src_sharding)
  src_spec = src_sharding.spec
  gathered_spec = gathered_sharding.spec

  @jax.custom_vjp
  def _op(x):
    out = _explicit_fsdp_all_gather(x, mesh, src_spec, gathered_spec, reduced=True)
    return x if out is None else out

  def _fwd(x):
    return _op(x), None

  def _bwd(_, g):
    out = _explicit_fsdp_reduce_scatter(g, mesh, src_spec, gathered_spec, pad_minor=is_tpu_mesh(mesh))
    if out is not None:
      return (out,)
    return (sharding.maybe_shard_with_name(g, src_sharding, ShardMode.EXPLICIT),)

  _op.defvjp(_fwd, _bwd)
  return _op(w)


def explicit_fsdp_embed_lookup(embedding, inputs, out_sharding, mesh):
  """Looks up `embedding[inputs]` and explicitly reduce-scatters `d_embedding` in the backward pass."""
  emb_sharding = getattr(jax.typeof(embedding), "sharding", None) or getattr(embedding, "sharding", None)
  in_sharding = getattr(jax.typeof(inputs), "sharding", None) or getattr(inputs, "sharding", None)
  if (
      embedding.ndim != 2
      or inputs.ndim < 1
      or not isinstance(emb_sharding, NamedSharding)
      or emb_sharding.spec is None
      or not isinstance(in_sharding, NamedSharding)
      or in_sharding.spec is None
      or not isinstance(out_sharding, NamedSharding)
      or out_sharding.spec is None
  ):
    return embedding.at[inputs].get(out_sharding=out_sharding)

  scatter = _fsdp_scatter_dim(embedding.ndim, mesh, emb_sharding.spec)
  if scatter is None:
    return embedding.at[inputs].get(out_sharding=out_sharding)
  dim, ax = scatter
  emb_spec = tuple(emb_sharding.spec) + (None,) * (embedding.ndim - len(tuple(emb_sharding.spec)))
  other_entry = emb_spec[1 - dim]
  other_axes = (
      () if other_entry is None else (tuple(other_entry) if isinstance(other_entry, (tuple, list)) else (other_entry,))
  )
  if any(mesh.shape[a] > 1 for a in other_axes):
    return embedding.at[inputs].get(out_sharding=out_sharding)

  in_spec = tuple(in_sharding.spec) + (None,) * (inputs.ndim - len(tuple(in_sharding.spec)))
  out_spec = tuple(out_sharding.spec) + (None,) * (inputs.ndim + 1 - len(tuple(out_sharding.spec)))
  if out_spec[-1] is not None:
    return embedding.at[inputs].get(out_sharding=out_sharding)

  batch_axes = []
  for entry in out_spec[:-1]:
    axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
    for a in axes:
      if mesh.shape[a] > 1 and a not in batch_axes:
        batch_axes.append(a)
  batch_axes = tuple(batch_axes)
  if not set(ax).issubset(set(batch_axes)):
    return embedding.at[inputs].get(out_sharding=out_sharding)
  extra = tuple(a for a in batch_axes if a not in ax)

  is_tpu = is_tpu_mesh(mesh)
  embed_shape = embedding.shape
  embed_dtype = embedding.dtype
  minor_dim = 1 - dim
  orig_minor = embed_shape[minor_dim]
  padded_minor = _sc_rs_padded_minor_size(orig_minor) if is_tpu else orig_minor
  padded_embed_shape = (padded_minor, embed_shape[1]) if minor_dim == 0 else (embed_shape[0], padded_minor)
  emb_pspec = jax.sharding.PartitionSpec(*emb_spec)
  ids_pspec = jax.sharding.PartitionSpec(*out_spec[:-1])
  out_pspec = jax.sharding.PartitionSpec(*out_spec)

  @jax.custom_vjp
  def _lookup(emb, ids):
    return emb.at[ids].get(out_sharding=out_sharding)

  def _fwd(emb, ids):
    return _lookup(emb, ids), ids

  def _bwd(ids, dout):
    def _scatter_add_and_rs(local_ids, local_dout):
      d_emb = jnp.zeros(padded_embed_shape, dtype=embed_dtype).at[local_ids].add(local_dout.astype(embed_dtype))
      if is_tpu:
        d_emb = _pin_scatter_dim_major(d_emb, dim)
      d_emb = jax.lax.psum_scatter(d_emb, ax if len(ax) > 1 else ax[0], scatter_dimension=dim, tiled=True)
      if extra:
        d_emb = jax.lax.psum(d_emb, extra if len(extra) > 1 else extra[0])
      if padded_minor > orig_minor:
        d_emb = jax.lax.slice_in_dim(d_emb, 0, orig_minor, axis=minor_dim)
      return d_emb

    if in_spec != out_spec[:-1]:
      ids = jax.sharding.reshard(ids, NamedSharding(mesh, ids_pspec))
    d_emb = jax.shard_map(
        _scatter_add_and_rs,
        mesh=mesh,
        in_specs=(ids_pspec, out_pspec),
        out_specs=emb_pspec,
        check_vma=False,
    )(ids, dout)
    return d_emb, None

  _lookup.defvjp(_fwd, _bwd)
  return _lookup(embedding, inputs)


def _per_layer_sharding(stacked, mesh, axis: int = 0):
  """Sharding of one layer slice of a scanned parameter along `axis` (or axis 0 if `ndim <= axis`), or None."""
  s = getattr(jax.typeof(stacked), "sharding", None) or getattr(stacked, "sharding", None)
  if not isinstance(s, NamedSharding) or s.spec is None:
    return None
  spec = tuple(s.spec)
  if axis == 0:
    return NamedSharding(mesh, jax.sharding.PartitionSpec(*spec[1:]))
  ndim = getattr(stacked, "ndim", len(spec))
  if ndim <= 0:
    return NamedSharding(mesh, jax.sharding.PartitionSpec(*spec))
  ax = axis + ndim if axis < 0 else (axis if axis < ndim else 0)
  padded = spec + (None,) * max(0, ndim - len(spec))
  return NamedSharding(mesh, jax.sharding.PartitionSpec(*(padded[:ax] + padded[ax + 1 :])))


def _has_fsdp_axes(spec, mesh):
  """Whether some dimension of `spec` is sharded over an FSDP mesh axis of size > 1."""
  for entry in tuple(spec or ()):
    axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
    if sharding.fsdp_axes_for_dim(tuple(a for a in axes if mesh.shape.get(a, 1) > 1)):
      return True
  return False


def _metadata_layer_spec(variable, mesh, rules):
  """Per-layer mesh PartitionSpec of a scanned parameter from its NNX logical-axis metadata, or None.

  In auto shard mode the traced parameters' types do not carry their mesh axes, so the FSDP axes are
  recovered from the logical axis names the parameter was created with (with the scan axis removed),
  mapped through the logical axis rules exactly as when the parameter shardings were created.
  """
  if not isinstance(variable, nnx.Variable):
    return None
  meta = variable.get_metadata()
  names = next((meta[k] for k in ("out_sharding", "sharding", "sharding_names") if meta.get(k) is not None), None)
  ndim = getattr(variable.get_value(), "ndim", 0)
  if names is None or ndim < 1 or len(names) != ndim:
    return None
  names = list(names)
  scan_name = meta.get(nnx.PARTITION_NAME)
  if scan_name is None or scan_name not in names:
    return None
  names.remove(scan_name)
  spec = sharding.logical_to_mesh_axes(tuple(names), mesh, rules=rules)
  return jax.sharding.PartitionSpec(*(tuple(spec) + (None,) * (ndim - 1 - len(tuple(spec)))))


def _needs_minor_dim_layout_pin(stacked, layer_sharding, mesh):
  """Whether a per-layer weight is 3D+ and FSDP-sharded on its minor-most dimension on TPU."""
  if not is_tpu_mesh(mesh):
    return False
  ndim = getattr(stacked, "ndim", 0) - 1
  if ndim < 3 or layer_sharding is None or layer_sharding.spec is None or len(layer_sharding.spec) < ndim:
    return False
  entry = layer_sharding.spec[ndim - 1]
  axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
  axes = tuple(a for a in axes if mesh.shape.get(a, 1) > 1)
  return bool(sharding.fsdp_axes_for_dim(axes))


def _uses_sparse_core_gather(stacked, layer_sharding, ctx):
  """Whether a per-layer parameter's FSDP gather runs inside a SparseCore `compute_on` region."""
  if ctx.sparse_core_id is None or ctx.sparse_core_id < 0 or getattr(stacked, "ndim", 0) - 1 < 2:
    return False
  if not ctx.dcn_axes or layer_sharding is None or layer_sharding.spec is None:
    return True
  for entry in layer_sharding.spec:
    entry_axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
    ax = sharding.fsdp_axes_for_dim(tuple(a for a in entry_axes if ctx.mesh.shape.get(a, 1) > 1))
    if ax and (frozenset(ax) & ctx.dcn_axes):
      return False
  return True


_PrefetchCtx = collections.namedtuple(
    "_PrefetchCtx",
    [
        "mesh",
        "shard_mode",
        "debug_sharding",
        "scan_axis",
        "static_args_leaves",
        "static_kwargs_leaves",
        "params_treedef",
        "state_treedef",
        "args_treedef",
        "kwargs_treedef",
        "remat_policy",
        "prevent_cse",
        "defer_grad_reduce_scatter",
        "offload_layer_inputs",
        "sparse_core_id",
        "layout_cache",
        "dcn_axes",
        "two_stage_dcn",
        "metadata_axis_name",
        "fp8_weight_qag_scale",
        "unquantized_modules",
    ],
    defaults=(frozenset(), True, "layers", 0.0, ()),
)

_FP8_QAG_EXCLUDED_EXACT = frozenset({"gate", "router", "shared_expert_gate"})
_FP8_QAG_EXCLUDED_SUBSTRINGS = (
    "norm",
    "bias",
    "scale",
    "sink",
    "attn_hc",
    "ffn_hc",
    "hc_head",
    "mhc_",
    "hc_attn",
    "hc_ffn",
    "res_proj",
    "conv1d",
    "weights_proj",
)


def _path_key_str(key):
  """Extracts the string name (preserving case) from a JAX PyTree path key."""
  for attr in ("key", "name", "idx"):
    if hasattr(key, attr):
      return str(getattr(key, attr))
  return str(key)


def _fp8_qag_eligible(names, p, s, mesh, unquantized_modules=()):
  """Whether a stacked FSDP weight leaf is eligible for static FP8 quantized all-gather."""
  if s is None or not _has_fsdp_axes(s.spec, mesh):
    return False
  dtype = getattr(p, "dtype", jnp.int32)
  if getattr(p, "ndim", 0) < 3 or not jnp.issubdtype(dtype, jnp.floating) or jnp.dtype(dtype).itemsize <= 1:
    return False
  lower_names = tuple(k.lower() for k in names)
  if any(k in _FP8_QAG_EXCLUDED_EXACT or any(sub in k for sub in _FP8_QAG_EXCLUDED_SUBSTRINGS) for k in lower_names):
    return False
  if unquantized_modules:
    cfg = collections.namedtuple("_UnqCfg", ["unquantized_modules"])(unquantized_modules)
    dotted = ".".join(names)
    if common_types.is_module_unquantized(cfg, dotted) or any(common_types.is_module_unquantized(cfg, k) for k in names):
      return False
  return True


# Primitives that pass their (single) operand through unchanged. A remat residual produced only by a
# chain of these from a layer input (e.g. `checkpoint_name(inputs, "decoder_layer_input")`) is that
# input, so it is resupplied in the backward pass instead of being saved a second time.
_PASSTHROUGH_PRIMITIVES = frozenset(
    {"name", "copy", "copy_p", "convert_element_type", "sharding_constraint", "reshard", "mesh_cast"}
)


class _ResidualLayout(collections.namedtuple("_ResidualLayout", ["treedef", "src", "saved_avals"])):
  """Where each residual leaf of `jax.vjp(remat(layer), y, w)` comes from.

  `src[i]` is `("y",)`, `("w", j)`, `("s", j)` or `("c", j)` when residual leaf `i` is the layer
  input, the j-th gathered weight leaf, the j-th layer-state leaf or the j-th layer-argument leaf
  (all of which the backward pass has at hand), and None when it is an activation saved by the
  remat policy. Only the None leaves are carried from the forward to the backward pass.
  """


def _is_literal(v):
  """Whether a jaxpr atom is a Literal (constant) rather than a Var.

  Only Literals carry a `val`. The Literal type itself is only public under `jax.extend.core`, which
  is not a dependency available to every MaxText build.
  """
  return hasattr(v, "val")


def _is_passthrough(eqn):
  """Whether a jaxpr equation returns its single operand unchanged (see `_PASSTHROUGH_PRIMITIVES`).

  `reduce_precision` to the operand's own precision is an identity that remat inserts around
  saved values, so it counts as a passthrough too.
  """
  if len(eqn.invars) != 1 or len(eqn.outvars) != 1:
    return False
  name = eqn.primitive.name
  if name in _PASSTHROUGH_PRIMITIVES:
    return True
  if name == "reduce_precision":
    dtype = eqn.invars[0].aval.dtype
    if not jnp.issubdtype(dtype, jnp.floating):
      return False
    finfo = jnp.finfo(dtype)
    return eqn.params.get("exponent_bits") == finfo.nexp and eqn.params.get("mantissa_bits") == finfo.nmant
  return False


def _vjp_residual_layout(f, y, w, layer_state, consts):
  """Traces `jax.vjp(f, y, w)` abstractly and classifies its residual leaves (see `_ResidualLayout`)."""
  w_leaves = jax.tree_util.tree_leaves(w)
  s_leaves = jax.tree_util.tree_leaves(layer_state)
  c_leaves = jax.tree_util.tree_leaves(consts)
  treedef_box = []

  def residual_leaves(y, w_leaves, s_leaves, c_leaves):
    w_ = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(w), w_leaves)
    s_ = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(layer_state), s_leaves)
    c_ = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(consts), c_leaves)
    _, vjp_fn = jax.vjp(lambda y_, w2: f(y_, w2, s_, c_), y, w_)
    leaves, treedef = jax.tree_util.tree_flatten(vjp_fn)
    treedef_box.append(treedef)
    return leaves

  closed = jax.make_jaxpr(residual_leaves)(y, w_leaves, s_leaves, c_leaves)
  jaxpr = closed.jaxpr
  origin = {}
  for i, v in enumerate(jaxpr.invars):
    if i == 0:
      origin[v] = ("y",)
    elif i <= len(w_leaves):
      origin[v] = ("w", i - 1)
    elif i <= len(w_leaves) + len(s_leaves):
      origin[v] = ("s", i - 1 - len(w_leaves))
    else:
      origin[v] = ("c", i - 1 - len(w_leaves) - len(s_leaves))
  for eqn in jaxpr.eqns:
    if _is_passthrough(eqn):
      src_var, out_var = eqn.invars[0], eqn.outvars[0]
      if (
          not _is_literal(src_var)
          and src_var in origin
          and src_var.aval.shape == out_var.aval.shape
          and src_var.aval.dtype == out_var.aval.dtype
      ):
        origin[out_var] = origin[src_var]

  src, saved_avals = [], []
  for v in jaxpr.outvars:
    s = None if _is_literal(v) else origin.get(v)
    src.append(s)
    if s is None:
      saved_avals.append(v.aval)
  return _ResidualLayout(treedef_box[0], tuple(src), tuple(saved_avals))


def _split_residuals(vjp_fn, layout):
  """The residual leaves of `vjp_fn` that the remat policy saves (layout src None)."""
  leaves = jax.tree_util.tree_leaves(vjp_fn)
  assert len(leaves) == len(layout.src), (len(leaves), len(layout.src))
  return tuple(leaf for leaf, s in zip(leaves, layout.src) if s is None)


def _rebuild_vjp(layout, saved, y, w, layer_state, consts):
  """Reassembles the vjp function from the saved residuals and the inputs available in the backward."""
  groups = {
      "y": [y],
      "w": jax.tree_util.tree_leaves(w),
      "s": jax.tree_util.tree_leaves(layer_state),
      "c": jax.tree_util.tree_leaves(consts),
  }
  saved_iter = iter(saved)
  leaves = [next(saved_iter) if s is None else groups[s[0]][s[1] if len(s) > 1 else 0] for s in layout.src]
  return jax.tree_util.tree_unflatten(layout.treedef, leaves)


def _log_saved_residuals(layout, w):
  """Logs the per-layer bytes saved by the remat policy and flags residuals shaped like a weight."""
  saved_bytes = sum(a.size * a.dtype.itemsize for a in layout.saved_avals)
  max_logging.info(
      f"prefetch_fsdp_weights: remat policy saves {len(layout.saved_avals)} residual(s) per layer"
      f" ({saved_bytes / 2**20:.1f} MiB per layer, per device-global shape)."
  )
  w_shapes = {tuple(x.shape) for x in jax.tree_util.tree_leaves(w)}
  weight_like = [tuple(a.shape) for a in layout.saved_avals if tuple(a.shape) in w_shapes]
  if weight_like:
    max_logging.info(
        f"prefetch_fsdp_weights: WARNING: the remat policy saves residuals shaped like gathered weights {weight_like};"
        " these are kept for every layer between the forward and backward pass."
    )


def _prefetch_setup(
    graphdef,
    params_leaves,
    state_leaves,
    diff_args_leaves,
    diff_kwargs_leaves,
    ctx,
    *,
    propagate_intermediates: bool = False,
):
  """Rebuilds params/state and returns (params, state, gather_fn, rs_fn, layout_fn, fwd_layer, layer_vjp_fn).

  `layout_fn(y, w, layer_state)` returns the `_ResidualLayout` of one layer (None for full remat).
  With `propagate_intermediates=False` (used by `fsdp_prefetch_inhomogeneous`), `fwd_layer` returns
  `(y_out, saved)` and `layer_vjp_fn` differentiates `y_out` alone. With
  `propagate_intermediates=True`, `fwd_layer` returns `((y_out, intermediates), saved)` and
  `layer_vjp_fn` differentiates `(y_out, intermediates)` together from `(g_y, g_inter)`.
  """
  if ctx.scan_axis != 0:
    params_leaves = [
        jnp.moveaxis(p, ctx.scan_axis, 0) if getattr(p, "ndim", 0) > ctx.scan_axis else p for p in params_leaves
    ]
  params = jax.tree_util.tree_unflatten(ctx.params_treedef, params_leaves)
  state = jax.tree_util.tree_unflatten(ctx.state_treedef, state_leaves)
  layer_shardings = [_per_layer_sharding(p, ctx.mesh) for p in params_leaves]
  consts = (tuple(diff_args_leaves), tuple(diff_kwargs_leaves))

  pin_layout_flags = [
      _needs_minor_dim_layout_pin(p, s, ctx.mesh) and not _uses_sparse_core_gather(p, s, ctx)
      for p, s in zip(params_leaves, layer_shardings)
  ]

  fp8_qag_indices = set()
  if ctx.fp8_weight_qag_scale > 0.0:
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(params)
    for idx, ((path, p), s) in enumerate(zip(path_leaves, layer_shardings)):
      names = tuple(_path_key_str(k) for k in path)
      if _fp8_qag_eligible(names, p, s, ctx.mesh, ctx.unquantized_modules):
        fp8_qag_indices.add(idx)

  def _to_fp8_qag(arr):
    fmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
    inv_scale = jnp.asarray(1.0 / ctx.fp8_weight_qag_scale, jnp.float32)
    return jnp.clip(arr.astype(jnp.float32) * inv_scale, -fmax, fmax).astype(jnp.float8_e4m3fn)

  def gather_fn(layer_params):
    """All-gathers one layer's FSDP-sharded params (bf16[E, D/fsdp, F] -> bf16[E, D, F])."""
    leaves, treedef = jax.tree_util.tree_flatten(layer_params)
    out = []
    for idx, (x, pin) in enumerate(zip(leaves, pin_layout_flags)):
      if idx in fp8_qag_indices:
        x = _to_fp8_qag(x)
      x = _apply_sharding_hint(
          x, ctx.mesh, ctx.shard_mode, ctx.debug_sharding, sparse_core_id=ctx.sparse_core_id, dcn_axes=ctx.dcn_axes
      )
      if pin:
        # 3D+ weights gathered on their minor-most dimension (e.g. [E, F, D/fsdp] where D/fsdp is not a
        # multiple of 128) exit all-gather in layout {1, 0, 2}. Pinning only those weights to default
        # major-to-minor layout keeps their relayout on the gather output (offloaded to SparseCore)
        # without forcing unnecessary SparseCore data-format copies on weights gathered on major dims.
        # Skipped when SC-pinned because `_sparse_core_all_gather` already moves the gather dim to axis 0
        # with an explicit row-major layout inside the `compute_on` region.
        x = with_layout_constraint(x, Layout(tuple(range(x.ndim))))
      out.append(x)
    return jax.tree_util.tree_unflatten(treedef, out)

  def layer_pure(y, layer_weights, layer_state, layer_consts):
    """One layer call with every array input explicit (the layer arguments come from `layer_consts`)."""
    d_args, d_kwargs = layer_consts
    args_leaves = [s if s is not None else d for d, s in zip(d_args, ctx.static_args_leaves)]
    args_tuple = jax.tree_util.tree_unflatten(ctx.args_treedef, args_leaves)
    kwargs_leaves = [s if s is not None else d for d, s in zip(d_kwargs, ctx.static_kwargs_leaves)]
    kwargs = dict(jax.tree_util.tree_unflatten(ctx.kwargs_treedef, kwargs_leaves))
    # Per-layer slices still carry the scan axis in their sharding metadata; drop it so the
    # merged layer sees the same metadata as in the regular scan path.
    layer_weights, layer_state = maxtext_utils_nnx.nnx_remove_scan_axis(
        (layer_weights, layer_state), ctx.metadata_axis_name
    )
    layer = nnx.merge(graphdef, layer_weights, layer_state)
    out = layer(y, *args_tuple, **kwargs)
    y_out = out[0] if isinstance(out, tuple) else out
    if not propagate_intermediates:
      return y_out
    # Split out only `nnx.Intermediate` (and its subclasses, never `nnx.Param`) so sown values
    # (e.g. `moe_lb_loss`, `moe_bias_updates`, overflow metrics) propagate across the pipeline.
    _, intermediates, _ = nnx.split(layer, nnx.Intermediate, ...)
    intermediates = jax.tree.map(
        lambda v: v if isinstance(v, (jax.Array, jax.core.Tracer)) else jnp.asarray(v),
        intermediates,
    )
    return y_out, intermediates

  def layer_fn(y, layer_weights, layer_state):
    return layer_pure(y, layer_weights, layer_state, consts)

  def rs_one(g, s, tag, defer_dcn_all_reduce=False):
    """Reduce-scatters one gathered-weight gradient leaf back to its FSDP parameter sharding `s`."""
    if s is None:
      return g
    if tag:
      out = _explicit_fsdp_reduce_scatter(
          g,
          ctx.mesh,
          s.spec,
          sharding.remove_fsdp_from_sharding(s).spec,
          sparse_core_id=ctx.sparse_core_id,
          dcn_axes=ctx.dcn_axes,
          defer_dcn_all_reduce=defer_dcn_all_reduce,
      )
      if out is not None:
        return out
    scatter = _fsdp_scatter_dim(g.ndim, ctx.mesh, s.spec)
    if (
        is_tpu_mesh(ctx.mesh)
        and scatter is not None
        and _is_unreduced_over(g, _expected_unreduced_axes(ctx.mesh, s.spec, scatter[1]))
    ):
      g = _pin_scatter_dim_major(g, scatter[0])
    return sharding.maybe_shard_with_name(g, s, ctx.shard_mode, debug_sharding=ctx.debug_sharding)

  tag_cache = {}

  def tag_flags(leaves):
    """Per-leaf choice of the deferred reduce-scatter; the same for every layer."""
    if "flags" not in tag_cache:
      flags = []
      for g, s in zip(leaves, layer_shardings):
        scatter = None if s is None else _fsdp_scatter_dim(g.ndim, ctx.mesh, s.spec)
        eligible = scatter is not None and _is_unreduced_over(g, _expected_unreduced_axes(ctx.mesh, s.spec, scatter[1]))
        flags.append(bool(ctx.defer_grad_reduce_scatter and eligible))
      tag_cache["flags"] = flags
    return tag_cache["flags"]

  def has_dcn_stage(leaves):
    """Whether any tagged leaf has a DCN batch axis to reduce in a separate 2nd backward stage."""
    if not ctx.two_stage_dcn or not ctx.dcn_axes:
      return False
    for g, s, tag in zip(leaves, layer_shardings, tag_flags(leaves)):
      if not tag or s is None:
        continue
      scatter = _fsdp_scatter_dim(g.ndim, ctx.mesh, s.spec)
      if scatter is not None and (frozenset(_extra_batch_axes(ctx.mesh, s.spec, scatter[1])) & ctx.dcn_axes):
        return True
    return False

  def rs_ici_fn(layer_grads):
    """Stage 1 of 2-stage DCN reduction: ICI reduce-scatter of tagged leaves, keeping DCN axes unreduced."""
    leaves, treedef = jax.tree_util.tree_flatten(layer_grads)
    flags = tag_flags(leaves)
    out = [
        rs_one(g, s, tag, defer_dcn_all_reduce=True) if tag else g for g, s, tag in zip(leaves, layer_shardings, flags)
    ]
    return jax.tree_util.tree_unflatten(treedef, out)

  def rs_dcn_fn(layer_grads):
    """Stage 2 of 2-stage DCN reduction: DCN all-reduce of already ICI-reduce-scattered tagged leaves."""
    leaves, treedef = jax.tree_util.tree_flatten(layer_grads)
    flags = tag_flags(leaves)
    out = [
        _explicit_fsdp_dcn_all_reduce(g, ctx.mesh, s.spec) if tag and s is not None else g
        for g, s, tag in zip(leaves, layer_shardings, flags)
    ]
    return jax.tree_util.tree_unflatten(treedef, out)

  def rs_fn(layer_grads, which="all"):
    """Reduce-scatters one layer's gathered-weight gradients back to the FSDP parameter sharding.

    `which` restricts it to the "tagged" or "untagged" reduce-scatters (the others are returned as is).
    """
    leaves, treedef = jax.tree_util.tree_flatten(layer_grads)
    flags = tag_flags(leaves)
    out = [
        rs_one(g, s, tag) if which == "all" or (which == "tagged") == tag else g
        for g, s, tag in zip(leaves, layer_shardings, flags)
    ]
    return jax.tree_util.tree_unflatten(treedef, out)

  rs_fn.tag_flags = tag_flags
  rs_fn.has_dcn_stage = has_dcn_stage
  rs_fn.ici = rs_ici_fn
  rs_fn.dcn = rs_dcn_fn

  # Full remat (no policy): save only each layer's input and recompute the whole layer in the backward pass.
  # Tracing `_vjp_residual_layout` once in the forward pass and caching it on `ctx.layout_cache` for the
  # backward pass avoids re-tracing `remat_layer` in `_bwd` and preserves thread-local function
  # interceptors active only during `Transformer.__call__` (such as Qwix quantization) in `layout.treedef`.
  remat_layer = jax.checkpoint(layer_pure, policy=ctx.remat_policy, prevent_cse=ctx.prevent_cse)

  def _unpack_fp8_weights(w):
    """Dequantizes FP8-QAG weights back to their original dtypes inside the layer body."""
    if not fp8_qag_indices:
      return w
    w_scale = jnp.asarray(ctx.fp8_weight_qag_scale, jnp.float32)
    leaves, treedef = jax.tree_util.tree_flatten(w)
    out = []
    for idx, x in enumerate(leaves):
      if idx in fp8_qag_indices and x.dtype == jnp.float8_e4m3fn:
        out.append((x.astype(jnp.float32) * w_scale).astype(params_leaves[idx].dtype))
      else:
        out.append(x)
    return jax.tree_util.tree_unflatten(treedef, out)

  def layout_fn(y, w, layer_state):
    w = _unpack_fp8_weights(w)
    key = (
        id(graphdef),
        ctx.params_treedef,
        ctx.state_treedef,
        tuple((jax.typeof(p).shape, jax.typeof(p).dtype) for p in jax.tree_util.tree_leaves(w)),
    )

    def build():
      layout = _vjp_residual_layout(remat_layer, y, w, layer_state, consts)
      if ctx.remat_policy is not None:
        _log_saved_residuals(layout, w)
      return layout

    return ctx.layout_cache(key, build)

  def fwd_layer(y, w, layer_state, layout):
    w = _unpack_fp8_weights(w)
    if ctx.remat_policy is None and not layout.saved_avals:
      return layer_fn(y, w, layer_state), ()
    out, vjp_fn = jax.vjp(lambda y_, w_: remat_layer(y_, w_, layer_state, consts), y, w)
    return out, _split_residuals(vjp_fn, layout)

  def layer_vjp_fn(y_in, w, layer_state, g_out_layer, saved, layout):
    w = _unpack_fp8_weights(w)
    vjp_fn = _rebuild_vjp(layout, saved, y_in, w, layer_state, consts)
    return vjp_fn(g_out_layer)  # (dy_in, dW gathered)

  return params, state, gather_fn, rs_fn, layout_fn, fwd_layer, layer_vjp_fn


def _slice_at(tree, idx):
  """Layer `idx` of a layer-stacked pytree."""
  return jax.tree.map(lambda x: x[idx], tree)


def _slice_range(tree, start, end):
  """Layers `start .. end-1` of a layer-stacked pytree."""
  return jax.tree.map(lambda x: x[start:end], tree)


def _expand0(tree):
  return jax.tree.map(lambda x: jnp.expand_dims(x, 0), tree)


def _stack_layer_outputs(first, mid, last, length):
  """Stacks per-layer outputs `(first, mid, last)` along leading axis 0."""
  if not jax.tree_util.tree_leaves(first):
    return first
  if length == 1:
    return _expand0(first)
  if length == 2:
    return jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), first, last)
  return jax.tree.map(
      lambda a, m, b: jnp.concatenate([jnp.expand_dims(a, 0), m, jnp.expand_dims(b, 0)], axis=0),
      first,
      mid,
      last,
  )


def _split_inter_cotangents(g_inter):
  """Splits stacked intermediate cotangents into differentiable (inexact) leaves and a per-layer reconstructor.

  Non-differentiable sown outputs (e.g. bool/int overflow or routing flags) arrive with
  `jax.dtypes.float0` cotangents, which cannot be scanned or passed through `optimization_barrier`.
  Keeping only inexact leaves on the scan path and rebuilding per-layer `float0` arrays in `rebuild`
  handles both differentiable losses (e.g. `moe_lb_loss`) and non-differentiable metrics seamlessly.
  """
  leaves, treedef = jax.tree_util.tree_flatten(g_inter)
  diff_indices = []
  diff_leaves = []
  static_templates = {}
  for i, leaf in enumerate(leaves):
    if leaf.dtype != jax.dtypes.float0 and jnp.issubdtype(leaf.dtype, jnp.inexact):
      diff_indices.append(i)
      diff_leaves.append(leaf)
    else:
      static_templates[i] = leaf[0:1].reshape(leaf.shape[1:])
  n_leaves = len(leaves)

  def rebuild(diff_layer_leaves):
    out = [None] * n_leaves
    for idx, val in static_templates.items():
      out[idx] = val
    for idx, val in zip(diff_indices, diff_layer_leaves):
      out[idx] = val
    return jax.tree_util.tree_unflatten(treedef, out)

  return tuple(diff_leaves), rebuild


_MEMORY_SPACES = {
    "pinned_host": jax.memory.Space.Host,
    "device": jax.memory.Space.Device,
}


def _with_memory_kind(x, kind):
  """`jax.device_put`s `x` to memory `kind` ("pinned_host" or "device"), keeping its sharding."""
  if kind not in _MEMORY_SPACES:
    raise ValueError(f"Unsupported memory kind {kind!r}; expected one of {sorted(_MEMORY_SPACES)}.")
  s = jax.typeof(x).sharding
  if not isinstance(s, NamedSharding):
    return x
  if s.mesh.are_all_axes_explicit:
    return jax.device_put(x, s.with_memory_kind(kind))
  # Outside fully explicit meshes, `s.spec` leaves auto axes as `None`, so passing `NamedSharding`
  # to `device_put` emits a closed `sdy.sharding_constraint` that forces replication on GPU/TPU.
  # Passing `jax.memory.Space` changes memory placement only and preserves sharding propagation.
  return jax.device_put(x, _MEMORY_SPACES[kind])


def _host_stack_buffer(y, n):
  """An uninitialized `[n, *y.shape]` buffer in host memory, filled one slot at a time before reading.

  Writing each offloaded input into it with a `dynamic_update_slice` (rather than stacking the inputs
  as scan outputs, which `unroll=2` builds by concatenating pairs of inputs) is the pattern XLA's host
  offloader lowers to an async device-to-host copy into a slice of the buffer, instead of host compute.

  Each buffer broadcasts a fresh scalar `jax.lax.empty((), y.dtype)` rather than a zero constant so
  XLA's CSE does not merge identical-shape host buffers (and their `pinned_host` annotations) onto a
  single `AllocateBuffer`, which otherwise forces synchronous host-to-host copies to resolve write
  aliasing across stacks. Using a scalar `empty` instead of a full-shape `empty` keeps SPMD
  partitioning on `broadcast_in_dim`, since GPU SPMD does not partition sharded `AllocateBuffer`
  directly.
  """
  s = jax.typeof(y).sharding
  out_sharding = (
      NamedSharding(s.mesh, jax.sharding.PartitionSpec(None, *s.spec))
      if isinstance(s, NamedSharding) and not s.mesh.empty and not s.mesh.are_all_axes_auto
      else None
  )
  buf = jax.lax.broadcast_in_dim(jax.lax.empty((), y.dtype), (n,) + y.shape, (), out_sharding=out_sharding)
  return _with_memory_kind(buf, "pinned_host")


def _host_stack_write(buf, y, idx):
  """Writes `y` into slot `idx` of host buffer `buf`, expanding axis 0 on device before the host copy."""
  return jax.lax.dynamic_update_slice(buf, _with_memory_kind(y[None], "pinned_host"), (idx,) + (0,) * y.ndim)


def _host_stack_read(buf, idx):
  """Reads slot `idx` from host buffer `buf` to device, squeezing axis 0 on device after the host copy."""
  s = jax.lax.dynamic_slice(buf, (idx,) + (0,) * (buf.ndim - 1), (1,) + buf.shape[1:])
  return jnp.squeeze(_with_memory_kind(s, "device"), axis=0)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 6, 7))
def _custom_vjp_prefetch_pipeline(
    graphdef, x_in, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, length, ctx
):
  """Runs `length` scanned layers with FSDP weight prefetching in both the forward and backward pass.

  Forward (layer k):   AG(k+1) || compute(k). Each layer's input activation is saved, plus the
                       activations its remat policy saves (none for full remat).
  Backward (layer k):  AG(k-1) || [recompute(k) + vjp(k)], then reduce-scatter dW(k).

  Gathered weights are never saved between forward and backward: with a non-full remat policy the
  forward pass saves the policy's residuals of `jax.vjp(jax.checkpoint(layer, policy))` minus the
  layer inputs, and the backward pass rebuilds the vjp from them and the re-gathered weights.

  Both passes unroll their scan loop by 2 (`unroll=2`), so each unrolled while-loop body runs two
  consecutive layers and alternates between two gathered-weight buffers. The forward holds at most
  two layers of gathered weights (current + prefetched), and the backward at most three (W(k),
  W(k-1) and dW(k) until its reduce-scatter).
  """
  out, _ = _custom_vjp_prefetch_pipeline_fwd(
      graphdef, x_in, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, length, ctx
  )
  return out


def _custom_vjp_prefetch_pipeline_fwd(
    graphdef, x_in, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, length, ctx
):
  """Forward pass: AG(k+1) is issued while layer k computes; the gathered weights ride in the carry."""
  params, state, gather_fn, _, layout_fn, fwd_layer, _ = _prefetch_setup(
      graphdef, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, ctx, propagate_intermediates=True
  )
  w_0 = gather_fn(_slice_at(params, 0))
  layout = layout_fn(x_in, w_0, _slice_at(state, 0))
  w_curr = gather_fn(_slice_at(params, 1)) if length > 1 else None  # AG(1) || fwd(0).
  (y, inter_0), saved_0 = fwd_layer(x_in, w_0, _slice_at(state, 0), layout)
  ys_mid = None  # Inputs of layers 1 .. length-2 (residuals for the backward pass).
  inter_mid = None  # Sown `nnx.Intermediate` outputs of layers 1 .. length-2.
  saved_mid = None  # Remat-policy residuals of layers 1 .. length-2.
  if length > 2:
    # Only order within the unrolled loop when the unroll=2 while-loop has >= 2 trips; XLA unrolls
    # single-trip while-loops into the parent computation, where FSDP gathers must not depend on
    # earlier FSDP gathers without a while-loop barrier in between.
    ordered = (length - 2) // 2 >= 2
    # With `decoder_layer_input: offload`, the inputs of layers 1 .. length-2 go to a host buffer, one
    # dynamic_update_slice per layer. Only in a multi-trip loop: a single-trip loop is unrolled into
    # the parent computation, where host copies break XLA's FIFO ordering of FSDP collectives.
    offload_mid = ctx.offload_layer_inputs and ordered

    def body(carry, xs):
      y_k, w_k, ys_buf = carry
      state_k, next_idx = xs
      params_next = _slice_at(params, next_idx)
      if ordered:
        # In the 2nd unrolled step of each iteration, waits for the 1st step's layer_fn(y_k, w_k)
        # so W(k) is dead before AG(k+2) starts and AG(k+2) can reuse W(k)'s buffer.
        y_k, params_next = jax.lax.optimization_barrier((y_k, params_next))
      w_next = gather_fn(params_next)  # AG(k+1) || layer k.
      (y_out, inter_k), saved_k = fwd_layer(y_k, w_k, state_k, layout)
      if offload_mid:
        ys_buf = _host_stack_write(ys_buf, y_k, next_idx - 2)
        return (y_out, w_next, ys_buf), (None, inter_k, saved_k)
      return (y_out, w_next, ys_buf), (y_k, inter_k, saved_k)

    ys_buf = _host_stack_buffer(y, length - 2) if offload_mid else None
    # Iterates k = 1 .. length-2; element j of xs has state[j+1] and next_idx = j + 2.
    (y, w_curr, ys_buf), (ys_mid, inter_mid, saved_mid) = jax.lax.scan(
        body,
        (y, w_curr, ys_buf),
        (_slice_range(state, 1, length - 1), jnp.arange(2, length, dtype=jnp.int32)),
        unroll=2,
    )
    if offload_mid:
      ys_mid = ys_buf
  y_last_in = y if length > 1 else x_in
  if length > 1:
    (final_y, inter_last), saved_last = fwd_layer(y_last_in, w_curr, _slice_at(state, length - 1), layout)
  else:
    final_y, inter_last, saved_last = y, inter_0, saved_0
  stacked_intermediates = _stack_layer_outputs(inter_0, inter_mid, inter_last, length)
  # Only the scanned middle layers' inputs are offloaded (see `offload_mid`): the first and last
  # layers' inputs are used outside the loops, and the backward pass starts with the last one.
  residuals = (
      x_in,
      ys_mid,
      y_last_in,
      (saved_0, saved_mid, saved_last),
      params_leaves,
      state_leaves,
      diff_args_leaves,
      diff_kwargs_leaves,
  )
  return (final_y, stacked_intermediates), residuals


def _custom_vjp_prefetch_pipeline_bwd(graphdef, length, ctx, res, g_out):
  """Backward pass: AG(k-1) is issued while layer k is rematerialized and differentiated."""
  x_in, ys_mid, y_last_in, saved, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves = res
  saved_0, saved_mid, saved_last = saved
  g, g_inter = g_out
  g_inter_diff, rebuild_g_inter = _split_inter_cotangents(g_inter)
  params, state, gather_fn, rs_fn, layout_fn, _, layer_vjp_fn = _prefetch_setup(
      graphdef, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, ctx, propagate_intermediates=True
  )

  last = length - 1
  ordered = length > 2 and (length - 2) // 2 >= 2
  offload_mid = ctx.offload_layer_inputs and ordered  # As in the forward pass.
  g_inter_last_diff = _slice_at(g_inter_diff, last)
  g_inter_0 = rebuild_g_inter(_slice_at(g_inter_diff, 0)) if length > 1 else None
  # Tie peeled backward slices to `g` and `g_inter_last_diff` so XLA cannot CSE backward
  # all-gathers with peeled forward slices or hoist backward weight slices before the forward
  # pass, without placing an optimization_barrier on the full layer parameter stack.
  params_last = _slice_at(params, last)
  params_prev_init = _slice_at(params, last - 1) if length > 1 else None
  y_prev_idx_init = None
  if offload_mid:
    y_prev_idx_init = jnp.asarray(last - 2, jnp.int32)
    g, g_inter_last_diff, params_last, params_prev_init, y_prev_idx_init = jax.lax.optimization_barrier(
        (
            g,
            g_inter_last_diff,
            params_last,
            params_prev_init,
            y_prev_idx_init,
        )
    )
  elif length > 1:
    g, g_inter_last_diff, params_last, params_prev_init = jax.lax.optimization_barrier(
        (g, g_inter_last_diff, params_last, params_prev_init)
    )
  else:
    g, g_inter_last_diff, params_last = jax.lax.optimization_barrier((g, g_inter_last_diff, params_last))
  w_last = gather_fn(params_last)
  layout = layout_fn(y_last_in, w_last, _slice_at(state, last))
  w_prev = gather_fn(params_prev_init) if length > 1 else None  # AG(L-2) || bwd(L-1).
  # Prefetch layer (L-2)'s offloaded input concurrently with bwd(L-1) so the PCIe H2D copy
  # finishes before layer (L-2) begins instead of blocking on dynamic-slice-done.
  y_prev_init = _host_stack_read(ys_mid, y_prev_idx_init) if offload_mid else None
  g, dw = layer_vjp_fn(
      y_last_in, w_last, _slice_at(state, last), (g, rebuild_g_inter(g_inter_last_diff)), saved_last, layout
  )

  def write(d_acc, dw_tree, idx, which):
    """Writes the `which` ("tagged"/"untagged"/"all") leaves of one layer's reduced dW into row `idx`."""
    acc_leaves, treedef = jax.tree_util.tree_flatten(d_acc)
    d_leaves = jax.tree_util.tree_leaves(dw_tree)
    flags = rs_fn.tag_flags(d_leaves) if which != "all" else [None] * len(d_leaves)
    out = [
        jax.lax.dynamic_update_index_in_dim(a, d, idx, axis=0) if which == "all" or (which == "tagged") == f else a
        for a, d, f in zip(acc_leaves, d_leaves, flags)
    ]
    return jax.tree_util.tree_unflatten(treedef, out)

  def deferred(dw_tree):
    """The unreduced tagged leaves of dW, carried to the next step (placeholders for the others)."""
    leaves, treedef = jax.tree_util.tree_flatten(dw_tree)
    flags = rs_fn.tag_flags(leaves)
    return jax.tree_util.tree_unflatten(treedef, [x if f else jnp.zeros((0,), x.dtype) for x, f in zip(leaves, flags)])

  # Deferred reduce-scatters of layer k's dW are issued at the start of the next backward step
  # (layer k-1), so they overlap its whole backward. Issued at the end of their own step, those of the
  # last step of each loop iteration would have to complete before the iteration ends, exposing them.
  # The others complete within their own step.
  d_params = jax.tree.map(jnp.zeros_like, params)
  if length == 1:
    d_params = write(d_params, rs_fn(dw), last, "all")
  elif rs_fn.has_dcn_stage(jax.tree_util.tree_leaves(dw)):
    # Assumes FSDP stays within a slice and data parallelism runs across slices (see `_dcn_mesh_axes`).
    # 2-stage backward reduction when an extra batch axis spans DCN (e.g. `data`): step k issues
    # Stage 2 (`AR_DCN` of layer k+2's already `1/FSDP`-reduced gradient) and Stage 1 (`RS_ICI` of
    # layer k+1's gradient) concurrently with `AG(k-1)` and `bwd(k)`, decoupling DCN all-reduces
    # from the preceding step's ICI reduce-scatters.
    d_params = write(d_params, rs_fn(dw, "untagged"), last, "untagged")
    pend_ici = deferred(dw)
    if length == 2:
      pend_dcn_1 = rs_fn.ici(pend_ici)  # RS_ICI(1) || bwd(0).
      g, dw0 = layer_vjp_fn(x_in, w_prev, _slice_at(state, 0), (g, g_inter_0), saved_0, layout)
      d_params = write(d_params, rs_fn.dcn(pend_dcn_1), 1, "tagged")  # AR_DCN(1) || RS_ICI(0).
      d_params = write(d_params, rs_fn(dw0), 0, "all")
    else:
      # The reverse scan covers the same layers (k = length-2 .. 1) as the 1-stage pipeline, so no
      # extra backward layer is peeled out of the loop (where its collectives would not overlap).
      # `pend_dcn` starts as typed zeros: the first step all-reduces them and writes them to row
      # `min(k + 2, last)` = `last`, which the next step overwrites with the real `AR_DCN(last)`.
      pend_dcn = jax.tree.map(
          lambda s: jnp.zeros(s.shape, s.dtype, out_sharding=s.sharding), jax.eval_shape(rs_fn.ici, pend_ici)
      )

      def body_dcn(carry, xs):
        g_k, w_k, y_carry, d_acc, pend_ici_k, pend_dcn_k = carry
        y_k, saved_k, g_inter_k, state_k, k_idx = xs
        if offload_mid:
          y_k = y_carry
        params_prev = _slice_at(params, k_idx - 1)
        if ordered:
          g_k, g_inter_k, y_k, saved_k, params_prev, k_idx = jax.lax.optimization_barrier(
              (g_k, g_inter_k, y_k, saved_k, params_prev, k_idx)
          )
        # On the final scan step (k=1), `maximum(k_idx - 2, 0)` performs a harmless dummy read of
        # slot 0 (overlapped with bwd(1)) whose result is discarded since peeled layer 0 uses `x_in`.
        y_km1 = _host_stack_read(ys_mid, jnp.maximum(k_idx - 2, 0)) if offload_mid else None  # H2D(k-1) || bwd(k).
        dcn_row = jnp.minimum(k_idx + 2, last)
        d_acc = write(d_acc, rs_fn.dcn(pend_dcn_k), dcn_row, "tagged")  # AR_DCN(k+2) || bwd(k).
        next_pend_dcn = rs_fn.ici(pend_ici_k)  # RS_ICI(k+1) || bwd(k).
        w_km1 = gather_fn(params_prev)  # AG(k-1) || bwd(k).
        g_km1, dw_k = layer_vjp_fn(y_k, w_k, state_k, (g_k, rebuild_g_inter(g_inter_k)), saved_k, layout)
        dw_k = rs_fn(dw_k, "untagged")
        if ordered:
          g_km1, dw_k = jax.lax.optimization_barrier((g_km1, dw_k))
        d_acc = write(d_acc, dw_k, k_idx, "untagged")
        return (g_km1, w_km1, y_km1, d_acc, deferred(dw_k), next_pend_dcn), None

      # Iterates k = length-2 .. 1; element j of xs is layer k = j + 1.
      ys_xs = jnp.zeros((length - 2, 0), jnp.int8) if offload_mid else ys_mid
      g_inter_mid = _slice_range(g_inter_diff, 1, length - 1)
      (g, w_prev, _, d_params, pend_ici, pend_dcn), _ = jax.lax.scan(
          body_dcn,
          (g, w_prev, y_prev_init, d_params, pend_ici, pend_dcn),
          (
              ys_xs,
              saved_mid,
              g_inter_mid,
              _slice_range(state, 1, length - 1),
              jnp.arange(1, length - 1, dtype=jnp.int32),
          ),
          reverse=True,
          unroll=2,
      )
      d_params = write(d_params, rs_fn.dcn(pend_dcn), 2, "tagged")  # AR_DCN(2) || bwd(0).
      pend_dcn_1 = rs_fn.ici(pend_ici)  # RS_ICI(1) || bwd(0).
      g, dw0 = layer_vjp_fn(x_in, w_prev, _slice_at(state, 0), (g, g_inter_0), saved_0, layout)
      d_params = write(d_params, rs_fn.dcn(pend_dcn_1), 1, "tagged")  # AR_DCN(1) || RS_ICI(0).
      d_params = write(d_params, rs_fn(dw0), 0, "all")
  else:
    d_params = write(d_params, rs_fn(dw, "untagged"), last, "untagged")
    pending = deferred(dw)
    if length > 2:

      def body(carry, xs):
        g_k, w_k, y_carry, d_acc, pending = carry
        y_k, saved_k, g_inter_k, state_k, k_idx = xs
        if offload_mid:
          y_k = y_carry
        params_prev = _slice_at(params, k_idx - 1)
        if ordered:
          # In the 2nd unrolled step of each iteration, waits for the 1st step's g_k (which is
          # barrier-tied to dw_k) so W(k) and dW(k) are dead before AG(k-2) and recompute(k-1) start.
          g_k, g_inter_k, y_k, saved_k, params_prev, k_idx = jax.lax.optimization_barrier(
              (g_k, g_inter_k, y_k, saved_k, params_prev, k_idx)
          )
        # Prefetch layer (k-1)'s offloaded input concurrently with bwd(k) (H2D(k-1) || bwd(k)).
        # On the final scan step (k=1), `maximum(k_idx - 2, 0)` performs a harmless dummy read of
        # slot 0 (overlapped with bwd(1)) whose result is discarded since peeled layer 0 uses `x_in`.
        y_km1 = _host_stack_read(ys_mid, jnp.maximum(k_idx - 2, 0)) if offload_mid else None
        d_acc = write(d_acc, rs_fn(pending, "tagged"), k_idx + 1, "tagged")  # RS(k+1) || bwd(k).
        w_km1 = gather_fn(params_prev)  # AG(k-1) || bwd(k).
        g_km1, dw_k = layer_vjp_fn(y_k, w_k, state_k, (g_k, rebuild_g_inter(g_inter_k)), saved_k, layout)
        dw_k = rs_fn(dw_k, "untagged")
        if ordered:
          g_km1, dw_k = jax.lax.optimization_barrier((g_km1, dw_k))
        d_acc = write(d_acc, dw_k, k_idx, "untagged")
        return (g_km1, w_km1, y_km1, d_acc, deferred(dw_k)), None

      # Iterates k = length-2 .. 1; element j of xs is layer k = j + 1.
      ys_xs = jnp.zeros((length - 2, 0), jnp.int8) if offload_mid else ys_mid  # Unused placeholder when offloaded.
      g_inter_mid = _slice_range(g_inter_diff, 1, length - 1)
      (g, w_prev, _, d_params, pending), _ = jax.lax.scan(
          body,
          (g, w_prev, y_prev_init, d_params, pending),
          (
              ys_xs,
              saved_mid,
              g_inter_mid,
              _slice_range(state, 1, length - 1),
              jnp.arange(1, length - 1, dtype=jnp.int32),
          ),
          reverse=True,
          unroll=2,
      )
    d_params = write(d_params, rs_fn(pending, "tagged"), 1, "tagged")  # RS(1) || bwd(0).
    g, dw0 = layer_vjp_fn(x_in, w_prev, _slice_at(state, 0), (g, g_inter_0), saved_0, layout)
    d_params = write(d_params, rs_fn(dw0), 0, "all")

  params_bar_leaves = jax.tree_util.tree_leaves(d_params)
  if ctx.scan_axis != 0:
    params_bar_leaves = [
        jnp.moveaxis(p, 0, ctx.scan_axis) if getattr(p, "ndim", 0) > ctx.scan_axis else p for p in params_bar_leaves
    ]
  params_bar_leaves = tuple(params_bar_leaves)

  # diff_*_leaves hold only arrays (non-array leaves were replaced by a dummy array), and the layer
  # arguments are treated as non-differentiable, so their cotangents are zeros.
  diff_args_bar_leaves = tuple(jnp.zeros_like(x) for x in diff_args_leaves)
  diff_kwargs_bar_leaves = tuple(jnp.zeros_like(x) for x in diff_kwargs_leaves)
  return g, params_bar_leaves, None, diff_args_bar_leaves, diff_kwargs_bar_leaves


_custom_vjp_prefetch_pipeline.defvjp(_custom_vjp_prefetch_pipeline_fwd, _custom_vjp_prefetch_pipeline_bwd)


_SAVE_SUBLAYER_INPUTS = jax.checkpoint_policies.save_only_these_names("decoder_layer_input")


def _also_save_sublayer_inputs(remat_policy):
  """Returns `remat_policy` (None for full remat), extended to also save every `decoder_layer_input` it recomputes."""
  if remat_policy is None:
    return _SAVE_SUBLAYER_INPUTS

  def policy(prim, *args, **params):
    decision = remat_policy(prim, *args, **params)
    if decision is False or decision is ad_checkpoint.Recompute:
      return _SAVE_SUBLAYER_INPUTS(prim, *args, **params)
    return decision

  return policy


def _keep_layer_inputs_on_device(remat_policy):
  """Returns `remat_policy` with `decoder_layer_input` saved instead of offloaded.

  The pipeline saves each layer's input itself (and with `decoder_layer_input: offload`, moves that
  copy to host memory with `jax.device_put`). Saved, the per-layer remat's `decoder_layer_input`
  residual is a passthrough of the layer input and is dropped (see `_PASSTHROUGH_PRIMITIVES`);
  offloaded, it would be a second, host-memory copy of the same activation.
  """
  if remat_policy is None:
    return None

  def policy(prim, *args, **params):
    decision = remat_policy(prim, *args, **params)
    if params.get("name") == "decoder_layer_input" and isinstance(decision, ad_checkpoint.Offloadable):
      return ad_checkpoint.Saveable
    return decision

  return policy


def mesh_uses_fsdp(mesh) -> bool:
  """Whether any FSDP mesh axis of `mesh` spans more than one device.

  Without FSDP sharding there is nothing to prefetch, so callers use the regular layer scan.
  """
  return any(mesh.shape.get(axis, 1) > 1 for axis in sharding.FSDP_MESH_AXES)


def _layer_major(params, state, scan_axis, length, move_scan_axis=True):
  """Gives `params`/`state` a leading layer axis, moving the scan axis of `params` to the front.

  With `move_scan_axis=False` the scan axis stays in place; `_prefetch_setup` then moves it inside
  the custom vjp (`ctx.scan_axis`), so the transposed stack is not materialized around the pipeline.
  """
  if move_scan_axis and scan_axis != 0:
    params = jax.tree.map(lambda x: jnp.moveaxis(x, scan_axis, 0) if x.ndim > scan_axis else x, params)
  params = maxtext_utils_nnx.nnx_ensure_scan_leading_axis(params, length)
  state = maxtext_utils_nnx.nnx_ensure_scan_leading_axis(state, length)
  return params, state


def _first_mesh_device(mesh):
  if isinstance(mesh, jax.sharding.AbstractMesh):
    return getattr(mesh, "abstract_device", None)
  devices = getattr(mesh, "devices", None)
  return devices.flat[0] if devices is not None and getattr(devices, "size", 0) > 0 else None


def is_tpu_mesh(mesh) -> bool:
  """Returns whether `mesh` targets TPU devices (including TPU AoT abstract meshes)."""
  dev = _first_mesh_device(mesh)
  return dev is not None and getattr(dev, "platform", None) == "tpu"


def _default_sparse_core_id(mesh) -> int | None:
  """SparseCore ID to pin FSDP prefetch collectives to on `mesh`, or None to leave unpinned.

  TPU7x chips have two SparseCores (SC0 and SC1), each with an in-order FIFO queue. Under
  single-SparseCore gather/scatter and collective offloading, XLA places the bulk of a layer's
  non-FSDP SparseCore work (MoE token gathers/scatters and expert-parallel collectives) on SC0.
  Pinning the FSDP prefetch all-gathers and reduce-scatters to SC1 gives them a dedicated queue
  so the post-scheduler overlap transform can hoist all-gather starts to the top of each layer and
  sink reduce-scatter dones to the bottom without contending with SC0. Chips with a single
  SparseCore (e.g. TPU v6e) cannot pin to SC1 and return None.
  """
  if not is_tpu_mesh(mesh):
    return None
  dev = _first_mesh_device(mesh)
  device_kind = getattr(dev, "device_kind", "").lower()
  if any(tag in device_kind for tag in ("7x", "tpu7", "v7")):
    return 1
  return None


def qwix_supports_explicit_sharding() -> bool:
  """Returns whether the installed `qwix` package includes explicit sharding support (google/qwix#455)."""
  try:
    from qwix._src.core import dot_general_qt  # pylint: disable=import-outside-toplevel
  except ImportError:
    return False
  return hasattr(dot_general_qt.DotGeneralQtConfig, "out_sharding")


def _register_overlap_transform(mesh):
  """Registers the max-async-overlap post-scheduler XLA transform when running on TPU.

  The transform moves every async collective start as early and every done as late as the data
  dependencies and the SparseCore FIFO queues allow. Registering again replaces an earlier
  registration, so tracing the model more than once is safe. Skipped when `mesh` is not on TPU
  (e.g. CPU unit tests, where the TPU PJRT client is not initialized).
  """
  if not is_tpu_mesh(mesh):
    return
  from maxtext.layers import fsdp_prefetch_overlap_transform  # pylint: disable=import-outside-toplevel

  fsdp_prefetch_overlap_transform.register_transform(platforms="tpu")


def _prepare_prefetch_call(
    layers, args, kwargs, *, length, mesh, config, remat_policy, prevent_cse, metadata_axis_name="layers"
):
  """Splits a scanned layer stack and its call arguments for `jax.custom_vjp`.

  Returns (graphdef, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, ctx), with
  the scan axis of params still at `ctx.scan_axis` (`_prefetch_setup` moves it to the front).
  """
  uses_qwix = hasattr(layers, "qwix_path") or (
      bool(getattr(config, "quantization", "")) and bool(getattr(config, "use_qwix_quantization", False))
  )
  if config.shard_mode == ShardMode.EXPLICIT and uses_qwix and not qwix_supports_explicit_sharding():
    raise ValueError(
        "prefetch_fsdp_weights=True with shard_mode='explicit' and Qwix quantization requires a qwix version that"
        " includes google/qwix#455 (explicit sharding support)."
    )
  _register_overlap_transform(mesh)
  graphdef, params, state = nnx.split(layers, nnx.Param, ...)
  scan_axis = config.param_scan_axis
  params, state = _layer_major(params, state, scan_axis, length, move_scan_axis=False)

  sig = inspect.signature(layers.__class__.__call__)
  valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters or "kwargs" in sig.parameters}

  # jax.custom_vjp requires positional arguments (1-5) to consist strictly of differentiable JAX arrays.
  # We split positional (args) and keyword (kwargs) arguments into two parallel structures:
  # 1. diff_*_leaves: Contains ONLY JAX arrays/tracers (substituting non-arrays with dummy_arr).
  # 2. static_*_leaves: Contains non-array metadata (booleans, strings, shapes), passed via static context (ctx).
  def _is_diff_leaf(x):
    return isinstance(x, jax.Array) or (hasattr(jax.core, "Tracer") and isinstance(x, jax.core.Tracer))

  args_leaves, args_treedef = jax.tree_util.tree_flatten(tuple(args))
  kwargs_leaves, kwargs_treedef = jax.tree_util.tree_flatten(tuple(valid_kwargs.items()))

  dummy_arr = jnp.zeros((0,), dtype=jnp.float32)

  diff_args_leaves = tuple(x if _is_diff_leaf(x) else dummy_arr for x in args_leaves)
  static_args_leaves = tuple(None if _is_diff_leaf(x) else x for x in args_leaves)

  diff_kwargs_leaves = tuple(x if _is_diff_leaf(x) else dummy_arr for x in kwargs_leaves)
  static_kwargs_leaves = tuple(None if _is_diff_leaf(x) else x for x in kwargs_leaves)

  params_leaves, params_treedef = jax.tree_util.tree_flatten(params)
  state_leaves, state_treedef = jax.tree_util.tree_flatten(state)

  offload_layer_inputs = (
      getattr(config, "decoder_layer_input", "device") == "offload"
      and getattr(config, "remat_policy", "custom") == "custom"
  )
  if offload_layer_inputs:
    remat_policy = _keep_layer_inputs_on_device(remat_policy)

  layout_box = {}

  def layout_cache(key, build):
    if key not in layout_box:
      layout_box[key] = build()
    return layout_box[key]

  fp8_weight_qag_scale = 0.0
  unq_raw = getattr(config, "unquantized_modules", None) or ()
  unquantized_modules = (unq_raw,) if isinstance(unq_raw, str) else tuple(unq_raw)
  if bool(getattr(config, "prefetch_fsdp_fp8_weights", False)):
    w_calib = str(getattr(config, "weight_quantization_calibration_method", ""))
    if (
        config.shard_mode == ShardMode.EXPLICIT
        and getattr(config, "quantization", "") == "fp8_full"
        and bool(getattr(config, "use_qwix_quantization", False))
        and quantizations.is_static_calibration(w_calib)
    ):
      fp8_weight_qag_scale = float(quantizations.get_static_scale(jnp.float8_e4m3fn, w_calib))
    else:
      max_logging.warning(
          "prefetch_fsdp_fp8_weights=True ignored: requires shard_mode='explicit', quantization='fp8_full',"
          " use_qwix_quantization=True, and static ('fixed,...') weight_quantization_calibration_method."
      )

  ctx = _PrefetchCtx(
      mesh=mesh,
      shard_mode=config.shard_mode,
      debug_sharding=config.debug_sharding,
      scan_axis=scan_axis,
      static_args_leaves=static_args_leaves,
      static_kwargs_leaves=static_kwargs_leaves,
      params_treedef=params_treedef,
      state_treedef=state_treedef,
      args_treedef=args_treedef,
      kwargs_treedef=kwargs_treedef,
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
      defer_grad_reduce_scatter=bool(getattr(config, "prefetch_fsdp_defer_grad_reduce_scatter", False)),
      offload_layer_inputs=offload_layer_inputs,
      sparse_core_id=_default_sparse_core_id(mesh),
      layout_cache=layout_cache,
      dcn_axes=_dcn_mesh_axes(mesh, config),
      two_stage_dcn=bool(getattr(config, "prefetch_fsdp_two_stage_dcn", True)),
      metadata_axis_name=metadata_axis_name,
      fp8_weight_qag_scale=fp8_weight_qag_scale,
      unquantized_modules=unquantized_modules,
  )
  return graphdef, tuple(params_leaves), tuple(state_leaves), diff_args_leaves, diff_kwargs_leaves, ctx


def apply_layers_with_fsdp_prefetch(
    layers,
    x_in,
    *args,
    length: int,
    mesh,
    config,
    remat_policy=None,
    prevent_cse: bool = False,
    skip_block_remat: bool = False,
    metadata_axis_name: str = "layers",
    **kwargs,
):
  """Runs a scanned NNX layer stack with FSDP weight prefetching in the forward and backward pass.

  Args:
    layers: The scanned (layer-stacked) NNX module.
    x_in: The input activation of the first layer.
    *args: Positional arguments passed to every layer call.
    length: Number of layers in the stack.
    mesh: The device mesh.
    config: The MaxText config.
    remat_policy: The `jax.checkpoint` policy of each layer (None for full remat). The forward pass
      saves the activations this policy saves (in addition to each layer's input) and the backward
      pass recomputes the rest; gathered weights are never saved.
    prevent_cse: `prevent_cse` of the per-layer `jax.checkpoint` (only used with a remat policy).
    skip_block_remat: Whether each scanned module is a block that rematerializes its own sub-layers
      (as for `NNXDecoder._apply_layers_sequentially`). The pipeline keeps its per-module remat, since
      without it the forward pass would save the weights the block's inner scans read, but the policy
      then also saves each sub-layer's `decoder_layer_input`: the backward pass rebuilds every
      sub-layer from its input once, instead of first recomputing the whole block.
    metadata_axis_name: Logical scan axis name restored onto propagated `nnx.Intermediate` variables.
    **kwargs: Keyword arguments passed to every layer call (those not accepted by the layer are dropped).

  Returns:
    (final activation, layers, None). Sown `nnx.Intermediate` state (e.g. `moe_lb_loss`,
    `moe_bias_updates`) is stacked along the scan axis and attached back onto `layers`; other
    non-parameter layer state remains read-only in this path. Callers invoking this function
    multiple times on the same `layers` inside one `jax.grad` should call
    `nnx.pop(layers, nnx.Intermediate)` between calls, because existing `nnx.Intermediate` state on
    `layers` enters as non-differentiated `state_leaves` and is overwritten by `nnx.update`.

  See `_custom_vjp_prefetch_pipeline`. Inhomogeneous blocks (e.g. Qwen3.5) can instead prefetch one
  sub-layer at a time with `fsdp_prefetch_inhomogeneous`.
  """
  if length == 0:
    return x_in, layers, None
  if skip_block_remat:
    remat_policy = _also_save_sublayer_inputs(remat_policy)
  graphdef, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, ctx = _prepare_prefetch_call(
      layers,
      args,
      kwargs,
      length=length,
      mesh=mesh,
      config=config,
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
      metadata_axis_name=metadata_axis_name,
  )
  final_y, stacked_intermediates = _custom_vjp_prefetch_pipeline(
      graphdef, x_in, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, length, ctx
  )
  if stacked_intermediates:
    stacked_intermediates = maxtext_utils_nnx.nnx_add_and_sync_scan_axis(stacked_intermediates, metadata_axis_name)
    nnx.update(layers, stacked_intermediates)
  return final_y, layers, None
