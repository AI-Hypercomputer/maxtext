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

"""Shared FSDP weight-prefetch collective, SparseCore, mesh, and offload helpers."""

import collections
import math

import jax
from jax import ad_checkpoint
from jax.experimental.layout import Layout, with_layout_constraint
import jax.numpy as jnp
from jax.sharding import NamedSharding

from maxtext.utils import sharding

# Mesh axes, besides the FSDP axes, that activations are batch- or sequence-sharded over
# (`activation_batch` and `activation_length` in `base.yml`): weight gradients are summed over them.
DEFAULT_BATCH_AXES = ("data", "expert", "context", "context_usp_ulysses")


def first_mesh_device(mesh):
  """Returns a representative device (or AbstractDevice) for `mesh`, or None."""
  if isinstance(mesh, jax.sharding.AbstractMesh):
    return getattr(mesh, "abstract_device", None)
  devices = getattr(mesh, "devices", None)
  return devices.flat[0] if devices is not None and getattr(devices, "size", 0) > 0 else None


def mesh_uses_fsdp(mesh) -> bool:
  """Whether any FSDP mesh axis of `mesh` spans more than one device."""
  return any(mesh.shape.get(axis, 1) > 1 for axis in sharding.FSDP_MESH_AXES)


def default_sparse_core_id(mesh) -> int | None:
  """SparseCore ID to pin FSDP prefetch collectives to on `mesh`, or None to leave unpinned."""
  dev = first_mesh_device(mesh)
  if dev is None:
    return None
  device_kind = getattr(dev, "device_kind", "").lower()
  if any(tag in device_kind for tag in ("7x", "tpu7", "v7")):
    return 1
  return None


def register_overlap_transform(mesh):
  """Registers the max-async-overlap post-scheduler XLA transform when running on TPU."""
  dev = first_mesh_device(mesh)
  if dev is None or getattr(dev, "platform", None) != "tpu":
    return
  from maxtext.layers import fsdp_prefetch_overlap_transform  # pylint: disable=import-outside-toplevel

  fsdp_prefetch_overlap_transform.register_transform(platforms="tpu")


def on_sparse_core(fn, core_id, x=None):
  """Runs `fn` in a SparseCore `compute_on` region pinned to SparseCore `core_id` (`fn` itself if None)."""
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


def extra_batch_axes(mesh, spec, ax, candidate_axes=DEFAULT_BATCH_AXES):
  """`candidate_axes` (of size > 1) that `spec` neither shards over nor lists in FSDP axes `ax`."""
  used = {a for entry in spec for a in ((entry,) if isinstance(entry, str) else (entry or ()))}
  return tuple(a for a in candidate_axes if mesh.shape.get(a, 1) > 1 and a not in used and a not in ax)


def expected_unreduced_axes(mesh, src_spec, fsdp_axes, candidate_axes=DEFAULT_BATCH_AXES):
  return frozenset(fsdp_axes) | frozenset(extra_batch_axes(mesh, src_spec, fsdp_axes, candidate_axes=candidate_axes))


def fsdp_dims(ndim, mesh, src_spec):
  """Returns `(dim_idx, fsdp_axes)` pairs for `src_spec`, or None if any FSDP axes are non-minor-most."""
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
  return dims


def sparse_core_all_gather(x, ax_name, dim, sparse_core_id, *, to=None, on_sparse_core_fn=None):
  """All-gathers `x` over `ax_name` along `dim`, pinning to `sparse_core_id` when set."""
  sc_fn = on_sparse_core if on_sparse_core_fn is None else on_sparse_core_fn
  ag_kwargs = {"axis": dim, "tiled": True}
  if to is not None:
    ag_kwargs["to"] = to
  if sparse_core_id is None or sparse_core_id < 0 or x.ndim < 2 or x.shape[dim] < 2:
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

  x = sc_fn(_ag, sparse_core_id, x)(x)
  if pad_last:
    x = jax.lax.slice_in_dim(x, 0, orig_last, axis=-1)
  if dim != 0:
    x = jnp.moveaxis(x, 0, dim)
  return x


def explicit_fsdp_all_gather(
    w,
    mesh,
    src_spec,
    gathered_spec,
    reduced=False,
    sparse_core_id=None,
    dcn_axes=frozenset(),
    candidate_batch_axes=DEFAULT_BATCH_AXES,
    on_sparse_core_fn=None,
):
  """All-gathers `w` over its FSDP mesh axes with an explicit `all_gather`.

  Returns None when no dimension uses FSDP or when a dimension's FSDP axes are not minor-most.
  """
  spec = tuple(src_spec) + (None,) * (w.ndim - len(tuple(src_spec)))
  dims = fsdp_dims(w.ndim, mesh, src_spec)
  if not dims:
    return None

  if reduced and len(dims) == 1:
    dim, ax = dims[0]
    sc_id = None if bool(frozenset(ax) & dcn_axes) else sparse_core_id
    gathered = tuple(gathered_spec) + (None,) * (w.ndim - len(tuple(gathered_spec)))
    # Size-1 FSDP (co-)axes (e.g. `fsdp_transpose`, `context`), which `ax` skips but `gathered_spec`
    # strips, are first resharded away so the output does not vary over replicated axes.
    in_spec = []
    for entry in spec:
      entry_axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
      stripped = set(sharding.fsdp_axes_for_dim(entry_axes))
      kept = tuple(a for a in entry_axes if a not in stripped or mesh.shape[a] > 1)
      in_spec.append(kept if len(kept) > 1 else (kept[0] if kept else None))
    in_spec = jax.sharding.PartitionSpec(*in_spec)
    if tuple(in_spec) != spec:
      w = jax.sharding.reshard(w, NamedSharding(mesh, in_spec))

    extra = extra_batch_axes(mesh, in_spec, ax, candidate_axes=candidate_batch_axes)

    def gather_reduced(x):
      x = sparse_core_all_gather(
          x, ax if len(ax) > 1 else ax[0], dim, sc_id, to="reduced", on_sparse_core_fn=on_sparse_core_fn
      )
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
      x = sparse_core_all_gather(x, ax if len(ax) > 1 else ax[0], i, sc_id, on_sparse_core_fn=on_sparse_core_fn)
    return x

  return jax.shard_map(
      gather_all, mesh=mesh, in_specs=jax.sharding.PartitionSpec(*spec), out_specs=gathered_spec, check_vma=False
  )(w)


def fsdp_scatter_dim(ndim, mesh, src_spec):
  """Returns `(dim, fsdp_axes)` of the single dimension a gradient is reduce-scattered over, else None."""
  dims = fsdp_dims(ndim, mesh, src_spec)
  if not dims or len(dims) != 1:
    return None
  return dims[0]


def is_unreduced_over(g, axes):
  g_spec = getattr(getattr(jax.typeof(g), "sharding", None), "spec", None)
  return g_spec is not None and frozenset(g_spec.unreduced) == frozenset(axes)


def pin_scatter_dim_major(g, dim):
  """Lays `g` out with dimension `dim` major-most before it is reduce-scattered over `dim`."""
  return with_layout_constraint(g, Layout((dim,) + tuple(i for i in range(g.ndim) if i != dim)))


def is_valid_sc_rs_minor_tiles(k):
  """Whether `k` minor 128-element tiles can be partitioned by XLA's 3D SparseCore reduce-scatter."""
  if k <= 0 or k % 3 != 0:
    return False
  rem = k // 3
  while rem % 2 == 0:
    rem //= 2
  return rem in (1, 3, 5)


def sc_rs_padded_minor_size(n):
  """Rounds minor dimension `n` up (if needed) so 3D SparseCore reduce-scatter does not decompose to all-reduce."""
  if n < 384 or n % 128 != 0:
    return n
  k = n // 128
  if is_valid_sc_rs_minor_tiles(k):
    return n
  k = ((k + 2) // 3) * 3
  while not is_valid_sc_rs_minor_tiles(k):
    k += 3
  return k * 128


def pad_unreduced(x, pad_width, axes):
  """Zero-pads `x` (unreduced over `axes`) so the result stays unreduced over `axes`."""
  zero = jax.lax.pcast(jax.lax.pcast(jnp.zeros((), x.dtype), axes, to="varying"), axes, to="unreduced")
  return jax.lax.pad(x, zero, [(lo, hi, 0) for lo, hi in pad_width])


def explicit_fsdp_reduce_scatter(
    g,
    mesh,
    src_spec,
    gathered_spec,
    pad_minor=False,
    sparse_core_id=None,
    dcn_axes=frozenset(),
    defer_dcn_all_reduce=False,
    *,
    candidate_batch_axes=DEFAULT_BATCH_AXES,
    on_sparse_core_fn=None,
):
  """Reduce-scatters a gathered-weight gradient `g` over its FSDP mesh axes.

  Returns None when `g` is not unreduced over the single FSDP dimension and expected batch axes.
  """
  sc_fn = on_sparse_core if on_sparse_core_fn is None else on_sparse_core_fn
  scatter = fsdp_scatter_dim(g.ndim, mesh, src_spec)
  expected_ur = (
      None
      if scatter is None
      else expected_unreduced_axes(mesh, src_spec, scatter[1], candidate_axes=candidate_batch_axes)
  )
  if scatter is None or not is_unreduced_over(g, expected_ur):
    return None
  dim, ax = scatter
  extra = extra_batch_axes(mesh, src_spec, ax, candidate_axes=candidate_batch_axes)
  dcn_extra = tuple(a for a in extra if a in dcn_axes) if defer_dcn_all_reduce else ()
  ici_extra = tuple(a for a in extra if a not in dcn_extra)
  sc_id = None if (sparse_core_id is None or sparse_core_id < 0 or bool(frozenset(ax) & dcn_axes)) else sparse_core_id
  spec = tuple(src_spec) + (None,) * (g.ndim - len(tuple(src_spec)))
  gathered = tuple(gathered_spec) + (None,) * (g.ndim - len(tuple(gathered_spec)))
  g_spec = jax.typeof(g).sharding.spec
  minor_dim = 1 - dim if pad_minor and g.ndim == 2 else None
  orig_minor = g.shape[minor_dim] if minor_dim is not None and gathered[minor_dim] is None else None
  padded_minor = sc_rs_padded_minor_size(orig_minor) if orig_minor is not None else None
  if padded_minor is None or padded_minor == orig_minor:
    g = pin_scatter_dim_major(g, dim)

  def psum_scatter(x):
    if padded_minor is not None and padded_minor > orig_minor:
      pad_width = [(0, 0)] * x.ndim
      pad_width[minor_dim] = (0, padded_minor - orig_minor)
      x = pad_unreduced(x, pad_width, tuple(ax) + tuple(extra))
      x = pin_scatter_dim_major(x, dim)
    ax_name = ax if len(ax) > 1 else ax[0]
    use_sc = sc_id is not None and x.ndim >= 2
    reshape_2d_minor = None
    if use_sc and x.ndim == 2 and (x.shape[dim] // math.prod(mesh.shape[a] for a in ax)) % 8 != 0:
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
        x = pad_unreduced(x, pad_width, tuple(ax) + tuple(extra))
      row_major = Layout(tuple(range(x.ndim)))

      def _rs(t):
        t = with_layout_constraint(t, row_major)
        out = jax.lax.psum_scatter(t, axis_name=ax_name, scatter_dimension=0, tiled=True)
        return with_layout_constraint(out, row_major)

      x = sc_fn(_rs, sc_id, x)(x)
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


def explicit_fsdp_dcn_all_reduce(g, mesh, src_spec):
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


def dcn_mesh_axes(mesh, config=None) -> frozenset[str]:
  """Mesh axis names of `mesh` (of size > 1) that span multiple slices (DCN)."""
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
    for name, deg in zip(getattr(config, "mesh_axes", None) or (), getattr(config, "dcn_parallelism", None) or ()):
      if deg and deg > 1 and mesh.shape.get(name, 1) > 1:
        dcn.add(name)
    for name, deg in (
        ("data", getattr(config, "dcn_data_parallelism", 1)),
        ("fsdp", getattr(config, "dcn_fsdp_parallelism", 1)),
        ("fsdp_transpose", getattr(config, "dcn_fsdp_transpose_parallelism", 1)),
        ("expert", getattr(config, "dcn_expert_parallelism", 1)),
        ("context", getattr(config, "dcn_context_parallelism", 1)),
        ("context_usp_ulysses", getattr(config, "dcn_context_usp_ulysses_parallelism", 1)),
    ):
      if (deg or 1) > 1 and mesh.shape.get(name, 1) > 1:
        dcn.add(name)
  return frozenset(dcn)


def needs_minor_dim_layout_pin(stacked, layer_sharding, mesh):
  """Whether a per-layer weight is 3D+ and FSDP-sharded on its minor-most dimension."""
  ndim = getattr(stacked, "ndim", 0) - 1
  if ndim < 3 or layer_sharding is None or layer_sharding.spec is None or len(layer_sharding.spec) < ndim:
    return False
  entry = layer_sharding.spec[ndim - 1]
  axes = () if entry is None else (tuple(entry) if isinstance(entry, (tuple, list)) else (entry,))
  return bool(sharding.fsdp_axes_for_dim(tuple(a for a in axes if mesh.shape.get(a, 1) > 1)))


# Primitives that pass their single operand through unchanged so VJP residuals avoid saving inputs twice.
PASSTHROUGH_PRIMITIVES = frozenset(
    {"name", "copy", "copy_p", "convert_element_type", "sharding_constraint", "reshard", "mesh_cast"}
)


class ResidualLayout(
    collections.namedtuple("_ResidualLayout", ["treedef", "src", "saved_avals", "saved_offload_mask"], defaults=((),))
):
  """Describes how each leaf of a layer's `jax.vjp` residual pytree is reconstructed in backward."""


def is_literal(v) -> bool:
  """Whether a jaxpr atom is a Literal rather than a Var."""
  return hasattr(v, "val")


def is_passthrough(eqn) -> bool:
  """Whether a jaxpr equation returns its single operand unchanged."""
  if len(eqn.invars) != 1 or len(eqn.outvars) != 1:
    return False
  name = eqn.primitive.name
  if name in PASSTHROUGH_PRIMITIVES:
    return True
  if name != "reduce_precision" or not jnp.issubdtype(eqn.invars[0].aval.dtype, jnp.floating):
    return False
  finfo = jnp.finfo(eqn.invars[0].aval.dtype)
  return eqn.params.get("exponent_bits") == finfo.nexp and eqn.params.get("mantissa_bits") == finfo.nmant


def split_diff_consts(consts, diff_mask):
  """Splits flat `consts` into `(differentiable, non_differentiable)` tuples according to `diff_mask`."""
  return tuple(c for c, d in zip(consts, diff_mask) if d), tuple(c for c, d in zip(consts, diff_mask) if not d)


def merge_diff_consts(diff_c, nondiff_c, diff_mask):
  """Reassembles flat `consts` from `(diff_c, nondiff_c)` using `diff_mask`."""
  it_d, it_n = iter(diff_c), iter(nondiff_c)
  return tuple(next(it_d) if d else next(it_n) for d in diff_mask)


def vjp_residual_layout(f, carry, w, layer_state, consts, *, diff_kw_mask=None, has_aux: bool = False) -> ResidualLayout:
  """Traces `jax.vjp(f, ...)` abstractly and classifies each residual leaf by origin."""
  y_leaves, y_td = jax.tree_util.tree_flatten(carry)
  w_leaves, w_td = jax.tree_util.tree_flatten(w)
  s_leaves, s_td = jax.tree_util.tree_flatten(layer_state)
  c_leaves, c_td = jax.tree_util.tree_flatten(consts)
  treedef_box = []

  def residual_leaves(yl, wl, sl, cl):
    y_, w_, s_, c_ = (
        jax.tree_util.tree_unflatten(y_td, yl),
        jax.tree_util.tree_unflatten(w_td, wl),
        jax.tree_util.tree_unflatten(s_td, sl),
        jax.tree_util.tree_unflatten(c_td, cl),
    )
    if diff_kw_mask is None:
      _, vjp_fn, *_ = jax.vjp(lambda y2, w2: f(y2, w2, s_, c_), y_, w_, has_aux=has_aux)
    else:
      dc_, nc_ = split_diff_consts(c_, diff_kw_mask)
      _, vjp_fn, *_ = jax.vjp(
          lambda y2, w2, d2: f(y2, w2, s_, merge_diff_consts(d2, nc_, diff_kw_mask)), y_, w_, dc_, has_aux=has_aux
      )
    leaves, treedef = jax.tree_util.tree_flatten(vjp_fn)
    treedef_box.append(treedef)
    return leaves

  jaxpr = jax.make_jaxpr(residual_leaves)(y_leaves, w_leaves, s_leaves, c_leaves).jaxpr
  tags = [("y", i) for i in range(len(y_leaves))] + [("w", i) for i in range(len(w_leaves))]
  tags += [("s", i) for i in range(len(s_leaves))] + [("c", i) for i in range(len(c_leaves))]
  origin = dict(zip(jaxpr.invars, tags))
  for eqn in jaxpr.eqns:
    if is_passthrough(eqn):
      sv, ov = eqn.invars[0], eqn.outvars[0]
      if not is_literal(sv) and sv in origin and sv.aval.shape == ov.aval.shape and sv.aval.dtype == ov.aval.dtype:
        origin[ov] = origin[sv]

  host_space = getattr(getattr(getattr(jax, "memory", None), "Space", None), "Host", None)
  src, saved_avals, saved_offload_mask = [], [], []
  for v in jaxpr.outvars:
    s = None if is_literal(v) else origin.get(v)
    src.append(s)
    if s is None:
      saved_avals.append(v.aval)
      is_host = (host_space is not None and getattr(v.aval, "memory_space", None) == host_space) or getattr(
          getattr(v.aval, "sharding", None), "memory_kind", None
      ) == "pinned_host"
      saved_offload_mask.append(bool(is_host))
  return ResidualLayout(treedef_box[0], tuple(src), tuple(saved_avals), tuple(saved_offload_mask))


def split_residuals(vjp_fn, layout: ResidualLayout):
  """Returns the residual leaves of `vjp_fn` saved by the remat policy (`layout.src[i] is None`)."""
  leaves = jax.tree_util.tree_leaves(vjp_fn)
  assert len(leaves) == len(layout.src), (len(leaves), len(layout.src))
  return tuple(leaf for leaf, s in zip(leaves, layout.src) if s is None)


def rebuild_vjp(layout: ResidualLayout, saved, carry, w, layer_state, consts):
  """Reassembles the `vjp_fn` callable from saved residuals and backward inputs."""
  groups = {
      "y": jax.tree_util.tree_leaves(carry),
      "w": jax.tree_util.tree_leaves(w),
      "s": jax.tree_util.tree_leaves(layer_state),
      "c": jax.tree_util.tree_leaves(consts),
  }
  saved_iter = iter(saved)
  return jax.tree_util.tree_unflatten(
      layout.treedef, [next(saved_iter) if s is None else groups[s[0]][s[1] if len(s) > 1 else 0] for s in layout.src]
  )


def slice_at(tree, idx):
  """Returns layer `idx` of a layer-stacked pytree."""
  return jax.tree.map(lambda x: x[idx], tree)


def slice_range(tree, start: int, end: int):
  """Returns layers `start .. end-1` of a layer-stacked pytree."""
  return jax.tree.map(lambda x: x[start:end], tree)


def with_memory_kind(x, kind: str):
  """`jax.device_put`s `x` to memory `kind` (`"pinned_host"` or `"device"`), keeping its sharding."""
  s = jax.typeof(x).sharding
  return jax.device_put(x, s.with_memory_kind(kind)) if isinstance(s, NamedSharding) else x


@jax.tree_util.register_pytree_node_class
class _HostStackBuf:
  """Pinned-host stack buffer keeping original dtype/shape across 16-bit pair packing."""

  __slots__ = ("data", "orig")

  def __init__(self, data, orig):
    self.data, self.orig = data, orig

  def tree_flatten(self):
    return (self.data,), self.orig

  @classmethod
  def tree_unflatten(cls, aux, children):
    return cls(children[0], aux)


def _pack_host_elem(y):
  """Packs even-minor 16-bit arrays to uint32 (f32 fallback) for S(5) host stacks."""
  if y.dtype not in (jnp.bfloat16, jnp.float16):
    return y, False
  if y.ndim >= 1 and y.shape[-1] % 2 == 0:
    s, local_last = jax.typeof(y).sharding, y.shape[-1]
    if isinstance(s, NamedSharding) and len(s.spec) >= y.ndim and s.spec[y.ndim - 1] is not None:
      ax = s.spec[y.ndim - 1]
      axes = (ax,) if isinstance(ax, str) else (ax if isinstance(ax, tuple) else None)
      local_last = -1 if axes is None else y.shape[-1] // math.prod(s.mesh.shape[a] for a in axes)
    if local_last >= 0 and local_last % 2 == 0:
      return jax.lax.bitcast_convert_type(y.reshape((*y.shape[:-1], y.shape[-1] // 2, 2)), jnp.uint32), True
  return y.astype(jnp.float32), True


def host_stack_buffer(carry, n: int):
  """Zero `[n, *shape]` buffer(s) in host memory matching `carry`'s pytree structure."""

  # Pack even-minor 16-bit pairs into uint32 (f32 fallback otherwise) to avoid TPU S(5) DUS tiling mismatch.
  def _alloc(y):
    p, wrapped = _pack_host_elem(y)
    buf = with_memory_kind(jnp.zeros_like(jnp.broadcast_to(p[None], (n,) + p.shape)), "pinned_host")
    return _HostStackBuf(buf, (y.dtype, y.shape)) if wrapped else buf

  return jax.tree.map(_alloc, carry)


def host_stack_write(buf, carry, idx):
  """Writes `carry` into slot `idx` of host buffer `buf`, expanding axis 0 before the host copy."""

  def _write(b, y):
    p, _ = _pack_host_elem(y)
    is_buf = isinstance(b, _HostStackBuf)
    upd = jax.lax.dynamic_update_slice(
        b.data if is_buf else b, with_memory_kind(p[None], "pinned_host"), (idx,) + (0,) * p.ndim
    )
    return _HostStackBuf(upd, b.orig) if is_buf else upd

  return jax.tree.map(_write, buf, carry, is_leaf=lambda x: isinstance(x, _HostStackBuf))


def host_stack_read(buf, idx):
  """Reads slot `idx` from host buffer `buf` to device, squeezing axis 0 after the host copy."""

  def _read(b):
    is_buf = isinstance(b, _HostStackBuf)
    arr = b.data if is_buf else b
    sl = jnp.squeeze(
        with_memory_kind(jax.lax.dynamic_slice(arr, (idx,) + (0,) * (arr.ndim - 1), (1,) + arr.shape[1:]), "device"),
        axis=0,
    )
    if not is_buf:
      return sl
    orig_dt, orig_sh = b.orig
    return jax.lax.bitcast_convert_type(sl, orig_dt).reshape(orig_sh) if sl.dtype == jnp.uint32 else sl.astype(orig_dt)

  return jax.tree.map(_read, buf, is_leaf=lambda x: isinstance(x, _HostStackBuf))


def keep_layer_inputs_on_device(remat_policy):
  """Returns `remat_policy` with `decoder_layer_input` saved on device instead of offloaded."""
  if remat_policy is None:
    return None

  def policy(prim, *args, **params):
    decision = remat_policy(prim, *args, **params)
    if params.get("name") == "decoder_layer_input" and isinstance(decision, ad_checkpoint.Offloadable):
      return ad_checkpoint.Saveable
    return decision

  return policy
