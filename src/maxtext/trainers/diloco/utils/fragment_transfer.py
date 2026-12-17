# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fragment extraction, application and outer optimization for threaded streaming DiLoCo.

In threaded DiLoCo each learner extracts one parameter fragment per sync step, sends it to wherever the outer
optimizer runs, and applies the synced fragment a few steps later. This module holds the jitted pieces: fragment
extraction and application on a learner's mesh, and the outer optimizer step on transfer fragments.

A *transfer fragment* is a dict `key -> 1-D jax.Array`, keyed like `FragmentedTreeManipulator.get_flat_fragment`.
Each leaf is flattened shard-locally: every device flattens its own shard and the 1-D result is sharded over the
same mesh axes, so extraction and application never move data between chips and host transfers only see 1-D
arrays. The 1-D element order is therefore mesh-block-major (shard after shard), not the row-major order of the
fragment slice: a transfer fragment is a permutation of `get_flat_fragment(...)[key].reshape(-1)`, and only
`FragmentTransfer.apply` with the same layout restores it. Leaves whose fragment shape is not divisible by their
sharding fall back to a global (row-major) reshape.

A learner whose mesh shrank or grew (an elastic resize) keeps the 1-D order of its full-size mesh on the wire, so that
its fragments still merge with those of its full-size peers: its `FragmentTransfer` converts between its own layout and
that `TransferLayout` inside its jitted extraction and application. The conversion is a reshape and transpose of each
entry that only moves elements, so the values are bit-for-bit those of a full-size learner.
"""

import dataclasses
import functools
import math
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec, Sharding
import numpy as np

from maxtext.trainers.diloco.utils.fragmenter import (
    BUCKET_KEY_SUFFIX,
    REMAINDER_KEY_SUFFIX,
    FragmentedTreeManipulator,
    base_keystr,
)

TransferFragment = dict[str, jax.Array]
# `(key, outer sharding, trace sharding)` per entry of an outer state fragment, sorted by key; hashable, so it can key
# the cache of jitted outer steps.
OuterStepShardings = tuple[tuple[str, Sharding, Sharding], ...]


@dataclasses.dataclass(frozen=True)
class LeafLayout:
  """Static description of one entry of a transfer fragment."""

  key: str
  shape: tuple[int, ...]  # Shape of the fragment slice, not of the full parameter.
  spec: PartitionSpec | None  # Sharding used for the shard-local flatten; None means a global reshape.


@dataclasses.dataclass(frozen=True)
class TransferLayout:
  """The 1-D order of a transfer's fragments: their entries, and the sizes of the mesh axes they are flattened over.

  Attributes:
    leaves: The entries of fragment 0, then those of every layer fragment.
    axis_sizes: `(axis name, size)` of every mesh axis.
  """

  leaves: tuple[tuple[LeafLayout, ...], tuple[LeafLayout, ...]]
  axis_sizes: tuple[tuple[str, int], ...]


def _entry_axes(entry: Any) -> tuple[str, ...] | None:
  """Mesh axes for one PartitionSpec entry, or None for non-axis sentinels such as UNCONSTRAINED."""
  if entry is None:
    return ()
  if isinstance(entry, str):
    return (entry,)
  if isinstance(entry, tuple):
    return entry
  return None


def _spec_axes(spec: PartitionSpec) -> list[str]:
  axes = []
  for entry in spec:
    entry_axes = _entry_axes(entry)
    if entry_axes is not None:
      axes.extend(entry_axes)
  return axes


def _has_unconstrained(spec: PartitionSpec) -> bool:
  return any(_entry_axes(entry) is None for entry in spec)


def _is_concrete_sharding(sharding: Any) -> bool:
  if not isinstance(sharding, Sharding):
    return False
  if isinstance(sharding, NamedSharding):
    return isinstance(sharding.mesh, Mesh) and not sharding.mesh.empty and not _has_unconstrained(sharding.spec)
  return True


def _shard_local_spec(shape: tuple[int, ...], spec: PartitionSpec, mesh: Mesh) -> PartitionSpec | None:
  """Returns a concrete PartitionSpec if `shape` splits evenly under its concrete axes on `mesh`, else None."""
  concrete_spec = PartitionSpec(*(None if _entry_axes(entry) is None else entry for entry in spec))
  if not _spec_axes(concrete_spec):
    return None
  for dim, entry in zip(shape, tuple(concrete_spec) + (None,) * (len(shape) - len(concrete_spec))):
    axes = _entry_axes(entry)
    if axes is None or dim % math.prod(mesh.shape[a] for a in axes) != 0:
      return None
  return concrete_spec


def _flat_spec(spec: PartitionSpec | None) -> PartitionSpec:
  """PartitionSpec of the 1-D transfer array of a leaf flattened under `spec` (replicated for a global reshape)."""
  return PartitionSpec() if spec is None else PartitionSpec(tuple(_spec_axes(spec)))


def _flatten(x: jax.Array, mesh: Mesh, spec: PartitionSpec | None) -> jax.Array:
  if spec is None:
    return jnp.reshape(x, (-1,))
  flat_spec = _flat_spec(spec)
  return jax.shard_map(lambda a: jnp.reshape(a, (-1,)), mesh=mesh, in_specs=spec, out_specs=flat_spec, check_vma=False)(x)


def _transfer_order(leaf: LeafLayout, axis_sizes: Mapping[str, int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
  """`(shape, order)` such that `transpose(reshape(x, shape), order).reshape(-1)` is entry `x` in its 1-D order.

  Shard-local flattening lays the devices' blocks out in mesh order (the spec's axes, major first), each block flattened
  row-major: every dimension splits into the sizes of its axes and its block size, and every axis split moves ahead of
  the blocks. Size-1 splits are dropped and splits that stay adjacent are merged, so that layouts with the same 1-D
  order have the same `(shape, order)`.
  """
  splits, blocks, local = [], [], []
  entries = () if leaf.spec is None else tuple(leaf.spec)
  for size, entry in zip(leaf.shape, entries + (None,) * (len(leaf.shape) - len(entries))):
    axes = [axis_sizes[axis] for axis in _entry_axes(entry)]
    for axis_size in axes:
      blocks.append(len(splits))
      splits.append(axis_size)
    local.append(len(splits))
    splits.append(size // math.prod(axes))
  kept = [i for i, size in enumerate(splits) if size > 1]
  runs = []  # Runs of adjacent kept splits, in 1-D order.
  for position in [kept.index(i) for i in blocks + local if splits[i] > 1]:
    if runs and runs[-1][-1] + 1 == position:
      runs[-1].append(position)
    else:
      runs.append([position])
  starts = sorted(run[0] for run in runs)
  sizes = {run[0]: math.prod(splits[kept[p]] for p in run) for run in runs}
  return tuple(sizes[start] for start in starts), tuple(starts.index(run[0]) for run in runs)


def _to_order(x: jax.Array, order: tuple[tuple[int, ...], tuple[int, ...]]) -> jax.Array:
  """Entry `x` (in its fragment slice shape) as a 1-D array in `order` (see `_transfer_order`); moves data globally."""
  shape, perm = order
  return jnp.reshape(jnp.transpose(jnp.reshape(x, shape), perm), (-1,))


def _from_order(y: jax.Array, order: tuple[tuple[int, ...], tuple[int, ...]], leaf_shape) -> jax.Array:
  """Inverse of `_to_order`: a 1-D array in `order` back in the fragment slice shape `leaf_shape`."""
  shape, perm = order
  transposed = jnp.reshape(y, tuple(shape[i] for i in perm))
  return jnp.reshape(jnp.transpose(transposed, tuple(np.argsort(perm))), leaf_shape)


def _unflatten(y: jax.Array, mesh: Mesh, leaf: LeafLayout) -> jax.Array:
  """Reshapes a 1-D transfer array back into `leaf.shape` under `leaf.spec` on `mesh`."""
  if leaf.spec is None:
    return jnp.reshape(y, leaf.shape)
  local_shape = list(leaf.shape)
  for i, entry in enumerate(leaf.spec):
    axes = _entry_axes(entry)
    if axes is None:
      raise ValueError(f"Unsupported PartitionSpec entry {entry!r} in shard-local layout for {leaf.key}.")
    for axis in axes:
      local_shape[i] //= mesh.shape[axis]
  flat_spec = _flat_spec(leaf.spec)
  return jax.shard_map(
      lambda a: jnp.reshape(a, local_shape), mesh=mesh, in_specs=flat_spec, out_specs=leaf.spec, check_vma=False
  )(y)


class FragmentTransfer:
  """Jitted fragment extraction and application for one learner's parameter tree.

  All layer fragments share one extraction and one application executable (the fragment index is a traced
  argument); fragment 0 has its own pair. Application pins its output shardings to the live parameters and donates
  them, so the train step sees unchanged shardings and the scanned layer stacks are updated in place.

  The parameter shardings are read once, here: the transfer layouts and the output shardings of `apply` are pinned
  to the shardings of `params` at construction. Build it from parameters that already have the shardings the train
  step uses (for example after a Zero-1 reshard); otherwise every `apply` returns parameters in the old layout.

  Its fragments have the 1-D order of `wire_layout`: by default its own layout, or the `wire` layout it is given, e.g.
  of the full-size mesh of a learner whose mesh was resized. Entries whose order differs are reordered inside the
  jitted functions, which then move data between chips; the others never do.

  Args:
    manipulator: Fragmenter built from a tree with the same structure as `params`.
    params: The learner's parameter tree (concrete or abstract, with NamedShardings on one mesh).
    alpha: Weight of the learner's current value when applying a synced fragment
      (`communication_overlapping_alpha`); 0 replaces the fragment.
    wire: The 1-D order of the fragments it extracts and applies (None: its own layout), e.g. another transfer's
      `wire_layout`. Its entries must have this transfer's keys and shapes.

  Raises:
    ValueError: If `manipulator` was built from a tree with another structure, a leaf of `params` does not have a
      NamedSharding, the NamedShardings use different meshes, or `wire` has other entries.
  """

  def __init__(
      self, manipulator: FragmentedTreeManipulator, params: Any, alpha: float = 0.0, wire: TransferLayout | None = None
  ):
    self.manipulator = manipulator
    keyed = jax.tree_util.tree_flatten_with_path(params)[0]
    # Key strings of the leaves of `params`, in flattening order; extract and apply map leaves to keys with these.
    self._leaf_keystrs = [jax.tree_util.keystr(path) for path, _ in keyed]
    if manipulator.leaf_keystrs and list(manipulator.leaf_keystrs) != self._leaf_keystrs:
      raise ValueError("FragmentTransfer needs `manipulator` built from a tree with the same structure as `params`.")
    shardings = {key: getattr(leaf, "sharding", None) for key, (_, leaf) in zip(self._leaf_keystrs, keyed, strict=True)}
    for key, sharding in shardings.items():
      if not isinstance(sharding, NamedSharding):
        raise ValueError(f"FragmentTransfer needs a NamedSharding on every parameter; {key} has {sharding!r}.")
    meshes = {sharding.mesh for sharding in shardings.values()}
    if len(meshes) != 1:
      raise ValueError(f"FragmentTransfer needs all parameters on one mesh; found {len(meshes)} meshes.")
    self.mesh = meshes.pop()
    self.num_fragments = manipulator.num_fragments

    abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), params)
    # Every layer fragment has the same layout, so fragment 1 stands in for all of them.
    self.layouts = {f: self._build_layout(manipulator.get_flat_fragment(abstract, f), shardings) for f in (0, 1)}
    own = TransferLayout((self.layouts[0], self.layouts[1]), tuple(self.mesh.shape.items()))
    self.wire_layout = own if wire is None else wire
    if [[(leaf.key, leaf.shape) for leaf in leaves] for leaves in self.wire_layout.leaves] != [
        [(leaf.key, leaf.shape) for leaf in leaves] for leaves in own.leaves
    ]:
      raise ValueError("The wire layout's fragment entries differ from those of this transfer's parameters.")
    # Per layout (keyed like `layouts`), the wire order of each entry whose order differs from its shard-local one.
    self._wire_orders = {
        f: {
            leaf.key: wire_order
            for leaf, wire_leaf in zip(self.layouts[f], self.wire_layout.leaves[f])
            if (wire_order := _transfer_order(wire_leaf, dict(self.wire_layout.axis_sizes)))
            != _transfer_order(leaf, self.mesh.shape)
        }
        for f in (0, 1)
    }
    # Sharding of each 1-D transfer array (replicated for a global reshape), keyed like `layouts`: the wire layout's
    # PartitionSpec on this mesh, so that fragments keep the specs of the wire layout's mesh across meshes.
    self._flat_shardings = {
        f: {leaf.key: NamedSharding(self.mesh, _flat_spec(leaf.spec)) for leaf in self.wire_layout.leaves[f]}
        for f in (0, 1)
    }
    self._first_layer, self._layer_start_step, self._layer_stride, self._num_layers = self._layer_progression()
    # With interleaved layers (stride > 1), fragment `f`'s layers are one column of the scan axis viewed as
    # (num_layers, stride) whenever every fragment starts inside the first row.
    num_layer_fragments = len(manipulator.fragment_to_layer_indices)
    self._layer_grid = (
        self._layer_stride > 1
        and self._first_layer + (num_layer_fragments - 1) * self._layer_start_step < self._layer_stride
    )

    self._alpha = alpha
    # `jax.jit` rejects `PartitionSpec.UNCONSTRAINED` in `out_shardings`; defer those leaves to concrete `params`
    # passed to `apply` so live shardings and buffer donation are preserved.
    self._pinned_param_shardings = tuple(
        None if _has_unconstrained(shardings[key].spec) else shardings[key] for key in self._leaf_keystrs
    )
    self._has_unconstrained_params = any(sharding is None for sharding in self._pinned_param_shardings)
    self._apply_cache: dict[tuple[bool, Any, tuple[Any, ...]], Any] = {}
    self._extract_non_scanned = self._jit_extract(layer_fragment=False)
    self._extract_layer = self._jit_extract(layer_fragment=True)
    # Conversions to and from the fragmenter's flat fragment, for layer_fragment False and True.
    self._to_flat = {lf: self._jit_to_flat(layer_fragment=lf) for lf in (False, True)}
    self._from_flat = {
        lf: jax.jit(
            functools.partial(self._from_flat_fragment, layer_fragment=lf), out_shardings=self._transfer_shardings(lf)
        )
        for lf in (False, True)
    }
    if not self._has_unconstrained_params:
      params_shardings = jax.tree.map(lambda x: x.sharding, params)
      self._apply_non_scanned = self._jit_apply(layer_fragment=False, out_shardings=params_shardings)
      self._apply_layer = self._jit_apply(layer_fragment=True, out_shardings=params_shardings)
    else:
      self._apply_non_scanned = None
      self._apply_layer = None

  def _build_layout(self, abstract_fragment: dict[str, jax.ShapeDtypeStruct], shardings) -> tuple[LeafLayout, ...]:
    layout = []
    for key in sorted(abstract_fragment):
      shape = tuple(abstract_fragment[key].shape)
      spec = shardings[base_keystr(key)].spec
      layout.append(LeafLayout(key, shape, _shard_local_spec(shape, spec, self.mesh)))
    return tuple(layout)

  def _transfer_shardings(self, layer_fragment: bool) -> dict[str, NamedSharding]:
    """Sharding of each 1-D transfer array (replicated for a global reshape)."""
    return self._flat_shardings[1 if layer_fragment else 0]

  def _jit_extract(self, *, layer_fragment: bool):
    """Jits `_extract`, pinning each 1-D output to its transfer sharding."""
    out_shardings = self._transfer_shardings(layer_fragment)
    return jax.jit(functools.partial(self._extract, layer_fragment=layer_fragment), out_shardings=out_shardings)

  def _jit_to_flat(self, *, layer_fragment: bool):
    """Jits `_to_flat_fragment`, pinning each entry to its leaf's PartitionSpec (replicated for a global reshape)."""
    out_shardings = {
        leaf.key: NamedSharding(self.mesh, PartitionSpec() if leaf.spec is None else leaf.spec)
        for leaf in self._layout(layer_fragment)
    }
    return jax.jit(functools.partial(self._to_flat_fragment, layer_fragment=layer_fragment), out_shardings=out_shardings)

  def _jit_apply(self, *, layer_fragment: bool, out_shardings: Any):
    """Jits `_apply`, pinning outputs to `out_shardings` and donating `params`."""
    # `keep_unused`: with alpha == 0, fragment 0 never reads the leaves it fully replaces, and jit would prune them
    # from the executable, so they would not be donated and a second copy would stay alive during the apply.
    return jax.jit(
        functools.partial(self._apply, layer_fragment=layer_fragment, alpha=self._alpha),
        out_shardings=out_shardings,
        donate_argnums=0,
        keep_unused=True,
    )

  def _get_apply_fn(self, params: Any, *, layer_fragment: bool):
    """Resolves concrete output shardings from live `params` for leaves constructed with `UNCONSTRAINED`."""
    leaves, treedef = jax.tree.flatten(params)
    if len(leaves) != len(self._leaf_keystrs):
      raise ValueError(
          f"`params` has {len(leaves)} leaves; this FragmentTransfer was built for {len(self._leaf_keystrs)}."
      )
    resolved = []
    for pinned, leaf in zip(self._pinned_param_shardings, leaves, strict=True):
      if pinned is not None:
        resolved.append(pinned)
      else:
        sharding = getattr(leaf, "sharding", None)
        if _is_concrete_sharding(sharding):
          resolved.append(sharding)
        else:
          resolved.append(None)
    key = (layer_fragment, treedef, tuple(resolved))
    fn = self._apply_cache.get(key)
    if fn is None:
      fn = self._jit_apply(layer_fragment=layer_fragment, out_shardings=jax.tree.unflatten(treedef, resolved))
      self._apply_cache[key] = fn
    return fn

  def _layer_progression(self) -> tuple[int, int, int, int]:
    """Describes fragment `f`'s layers as `first + (f - 1) * start_step + stride * arange(num_layers)`.

    Covers both sequential and interleaved layer assignment, which lets all layer fragments share one executable.
    """
    indices = self.manipulator.fragment_to_layer_indices
    if not indices:
      return 0, 0, 1, 0
    first = indices[1]
    num_layers = len(first)
    stride = first[1] - first[0] if num_layers > 1 else 1
    start_step = indices[2][0] - first[0] if len(indices) > 1 else 0
    for f, layers in indices.items():
      expected = tuple(first[0] + (f - 1) * start_step + stride * j for j in range(num_layers))
      if tuple(layers) != expected:
        raise ValueError(f"Layer fragment {f} indices {layers} are not an arithmetic progression {expected}.")
    return first[0], start_step, stride, num_layers

  def _as_layer_grid(self, leaf: jax.Array, axis: int) -> jax.Array | None:
    """Views `leaf`'s scan axis as (num_layers, stride), so an interleaved fragment is one slice; None if it can't."""
    if not self._layer_grid or leaf.shape[axis] != self._num_layers * self._layer_stride:
      return None
    return jnp.reshape(leaf, leaf.shape[:axis] + (self._num_layers, self._layer_stride) + leaf.shape[axis + 1 :])

  def _layer_slice(self, leaf: jax.Array, axis: int, fragment_idx: jax.Array) -> jax.Array:
    start = self._first_layer + (fragment_idx - 1) * self._layer_start_step
    if self._layer_stride == 1:
      return jax.lax.dynamic_slice_in_dim(leaf, start, self._num_layers, axis=axis)
    grid = self._as_layer_grid(leaf, axis)
    if grid is not None:
      return jnp.squeeze(jax.lax.dynamic_slice_in_dim(grid, start, 1, axis=axis + 1), axis + 1)
    return jnp.take(leaf, start + self._layer_stride * jnp.arange(self._num_layers), axis=axis)

  def _set_layer_slice(self, leaf: jax.Array, axis: int, fragment_idx: jax.Array, value: jax.Array) -> jax.Array:
    """Writes `value` into the layers of fragment `fragment_idx` along `axis` (inverse of `_layer_slice`)."""
    start = self._first_layer + (fragment_idx - 1) * self._layer_start_step
    if self._layer_stride == 1:
      return jax.lax.dynamic_update_slice_in_dim(leaf, value, start, axis=axis)
    grid = self._as_layer_grid(leaf, axis)
    if grid is not None:
      grid = jax.lax.dynamic_update_slice_in_dim(grid, jnp.expand_dims(value, axis + 1), start, axis=axis + 1)
      return jnp.reshape(grid, leaf.shape)
    index = [slice(None)] * leaf.ndim
    index[axis] = start + self._layer_stride * jnp.arange(self._num_layers)
    return leaf.at[tuple(index)].set(value)

  def _bucket_range(self, key: str, fragment_idx: jax.Array) -> tuple[Any, int, int]:
    """Returns `(start, size, axis)` of the slice of a bucketized leaf carried by `key`'s fragment."""
    spec = self.manipulator.bucketized_leaves[base_keystr(key)]
    if key.endswith(BUCKET_KEY_SUFFIX):
      return (fragment_idx - 1) * spec.chunk_size, spec.chunk_size, spec.axis
    return self.manipulator.num_layer_fragments * spec.chunk_size, spec.remainder, spec.axis

  def _get(self, leaf: jax.Array, key: str, fragment_idx: jax.Array) -> jax.Array:
    if key.endswith((BUCKET_KEY_SUFFIX, REMAINDER_KEY_SUFFIX)):
      start, size, axis = self._bucket_range(key, fragment_idx)
      return jax.lax.dynamic_slice_in_dim(leaf, start, size, axis=axis)
    if self.manipulator.keypath_to_is_scanned[key]:
      return self._layer_slice(leaf, self.manipulator.param_scan_axis, fragment_idx)
    return leaf

  def _set(self, leaf: jax.Array, key: str, fragment_idx: jax.Array, value: jax.Array) -> jax.Array:
    if key.endswith((BUCKET_KEY_SUFFIX, REMAINDER_KEY_SUFFIX)):
      start, _, axis = self._bucket_range(key, fragment_idx)
      return jax.lax.dynamic_update_slice_in_dim(leaf, value, start, axis=axis)
    if self.manipulator.keypath_to_is_scanned[key]:
      return self._set_layer_slice(leaf, self.manipulator.param_scan_axis, fragment_idx, value)
    return value

  def _layout(self, layer_fragment: bool) -> tuple[LeafLayout, ...]:
    return self.layouts[1 if layer_fragment else 0]

  def _to_wire(self, x: jax.Array, leaf: LeafLayout, layer_fragment: bool) -> jax.Array:
    """Entry `x`, in its fragment slice shape, as a 1-D array in the wire order."""
    order = self._wire_orders[1 if layer_fragment else 0].get(leaf.key)
    return _flatten(x, self.mesh, leaf.spec) if order is None else _to_order(x, order)

  def _from_wire(self, y: jax.Array, leaf: LeafLayout, layer_fragment: bool) -> jax.Array:
    """A 1-D array in the wire order as its entry, in its fragment slice shape."""
    order = self._wire_orders[1 if layer_fragment else 0].get(leaf.key)
    return _unflatten(y, self.mesh, leaf) if order is None else _from_order(y, order, leaf.shape)

  def _extract(self, params: Any, fragment_idx: jax.Array, *, layer_fragment: bool) -> TransferFragment:
    leaves = dict(zip(self._leaf_keystrs, jax.tree.leaves(params), strict=True))
    return {
        leaf.key: self._to_wire(self._get(leaves[base_keystr(leaf.key)], leaf.key, fragment_idx), leaf, layer_fragment)
        for leaf in self._layout(layer_fragment)
    }

  def _apply(
      self, params: Any, fragment_idx: jax.Array, fragment: TransferFragment, *, layer_fragment: bool, alpha: float
  ) -> Any:
    """Traced body of `apply`; `alpha` and `layer_fragment` are bound statically."""
    leaves, treedef = jax.tree.flatten(params)
    if len(leaves) != len(self._leaf_keystrs):
      raise ValueError(
          f"`params` has {len(leaves)} leaves; this FragmentTransfer was built for {len(self._leaf_keystrs)}."
      )
    index = {k: i for i, k in enumerate(self._leaf_keystrs)}
    for leaf in self._layout(layer_fragment):
      i = index[base_keystr(leaf.key)]
      # Interpolate in float32, like `nesterov_outer_step`, so bf16 parameters are rounded once.
      value = self._from_wire(fragment[leaf.key], leaf, layer_fragment).astype(jnp.float32)
      if alpha:
        value = alpha * self._get(leaves[i], leaf.key, fragment_idx).astype(jnp.float32) + (1.0 - alpha) * value
      leaves[i] = self._set(leaves[i], leaf.key, fragment_idx, value.astype(leaves[i].dtype))
    return jax.tree.unflatten(treedef, leaves)

  def _to_flat_fragment(self, fragment: TransferFragment, *, layer_fragment: bool) -> dict[str, jax.Array]:
    return {leaf.key: self._from_wire(fragment[leaf.key], leaf, layer_fragment) for leaf in self._layout(layer_fragment)}

  def _from_flat_fragment(self, flat_fragment: dict[str, jax.Array], *, layer_fragment: bool) -> TransferFragment:
    return {
        leaf.key: self._to_wire(flat_fragment[leaf.key], leaf, layer_fragment) for leaf in self._layout(layer_fragment)
    }

  def to_flat_fragment(self, fragment_idx: int, fragment: TransferFragment) -> dict[str, jax.Array]:
    """A transfer fragment as the fragmenter's flat fragment (`get_flat_fragment`): every entry in its slice shape.

    Unlike the 1-D transfer order, a flat fragment does not depend on the mesh shape, so a transfer with the same
    fragmenter on a mesh of another shape reads it back (`from_flat_fragment`), e.g. after a restart on another
    topology.

    Raises:
      ValueError: If `fragment_idx` is out of range or `fragment` does not have this transfer's layout.
    """
    self._check_fragment_idx(fragment_idx)
    self._check_fragment_layout(fragment_idx, fragment)
    return self._to_flat[fragment_idx > 0](fragment)

  def from_flat_fragment(self, fragment_idx: int, flat_fragment: Mapping[str, jax.Array]) -> TransferFragment:
    """The transfer fragment, in this transfer's layout, of a flat fragment on this transfer's mesh.

    Raises:
      ValueError: If `fragment_idx` is out of range or an entry of `flat_fragment` is missing, extra or misshapen.
    """
    self._check_fragment_idx(fragment_idx)
    expected = {leaf.key: leaf.shape for leaf in self._layout(fragment_idx > 0)}
    got = {key: tuple(value.shape) for key, value in flat_fragment.items()}
    if got != expected:
      raise ValueError(f"Flat fragment {fragment_idx} has entries {got}; this transfer's layout needs {expected}.")
    return self._from_flat[fragment_idx > 0](dict(flat_fragment))

  def same_layout_as(self, other: "FragmentTransfer") -> bool:
    """Whether `other`'s fragments have the same 1-D order on the wire, so their transfer fragments can be averaged.

    The order depends on the leaf layouts and on the sizes of the mesh axes, not on which devices the mesh holds.
    """
    return self.wire_layout == other.wire_layout

  def _check_fragment_idx(self, fragment_idx: int) -> None:
    # Out-of-range indices would not fail inside the jitted functions: slices clamp, gathers fill and scatters drop.
    if not 0 <= fragment_idx < self.num_fragments:
      raise ValueError(f"fragment_idx ({fragment_idx}) must be in [0, {self.num_fragments}).")

  def extract(self, params: Any, fragment_idx: int) -> TransferFragment:
    """Returns fragment `fragment_idx` of `params` as a transfer fragment on the learner mesh."""
    self._check_fragment_idx(fragment_idx)
    fn = self._extract_layer if fragment_idx > 0 else self._extract_non_scanned
    # A host scalar: a jnp scalar would live on the default device and be copied to this learner's mesh every call.
    return fn(params, np.int32(fragment_idx))

  def _check_fragment_layout(self, fragment_idx: int, fragment: TransferFragment) -> None:
    """Rejects a fragment whose keys, 1-D sizes or shardings differ from this learner's transfer layout.

    Fragments moved between meshes must be put on this learner's mesh (e.g. with `move_fragment`) before `apply`.
    This cannot detect a fragment flattened under a different mesh shape and then moved onto this mesh with the same
    PartitionSpecs: its 1-D order differs but its sharding matches. Learners whose fragments are combined must
    therefore have the same layouts (see `same_layout_as`).
    """
    expected = self._transfer_shardings(fragment_idx > 0)
    unexpected = sorted(set(fragment) - set(expected))
    if unexpected:
      raise ValueError(
          f"Fragment {fragment_idx} has entries {unexpected} that are not in this learner's transfer layout."
      )
    for leaf in self._layout(fragment_idx > 0):
      value = fragment.get(leaf.key)
      size = math.prod(leaf.shape)
      sharding = getattr(value, "sharding", None)
      if (
          value is None
          or value.shape != (size,)
          or sharding is None
          or not sharding.is_equivalent_to(expected[leaf.key], 1)
      ):
        got = "no entry" if value is None else f"shape {value.shape} with sharding {sharding}"
        raise ValueError(
            f"Fragment entry {leaf.key} does not match this learner's transfer layout: expected shape ({size},) with"
            f" sharding {expected[leaf.key]}, got {got}."
        )

  def apply(self, params: Any, fragment_idx: int, fragment: TransferFragment) -> Any:
    """Writes a synced transfer fragment into `params` (donated) and returns the updated tree.

    Raises:
      ValueError: If `fragment_idx` is out of range, or `fragment` does not have this learner's transfer layout
        (keys, 1-D sizes and shardings on this learner's mesh).
    """
    self._check_fragment_idx(fragment_idx)
    self._check_fragment_layout(fragment_idx, fragment)
    layer_fragment = fragment_idx > 0
    if not self._has_unconstrained_params:
      fn = self._apply_layer if layer_fragment else self._apply_non_scanned
    else:
      fn = self._get_apply_fn(params, layer_fragment=layer_fragment)
    return fn(params, np.int32(fragment_idx), fragment)


def move_fragment(fragment: TransferFragment, mesh: Mesh) -> TransferFragment:
  """Copies a transfer fragment onto `mesh`, keeping each array's PartitionSpec (one batched `device_put`)."""
  return jax.device_put(fragment, {k: NamedSharding(mesh, v.sharding.spec) for k, v in fragment.items()})


def nesterov_outer_step(
    outer: TransferFragment,
    trace: TransferFragment,
    learner_fragments: Sequence[TransferFragment],
    *,
    learning_rate: float,
    momentum: float,
) -> tuple[TransferFragment, TransferFragment]:
  """One `optax.sgd(learning_rate, momentum, nesterov=True)` step on the DiLoCo pseudo-gradient.

  The pseudo-gradient is `mean(outer - learner_fragments)`, the order SPMD DiLoCo uses, so an element that no learner
  changed gets an exactly zero pseudo-gradient. Arithmetic is done in float32; the new outer value and the momentum
  trace are kept in the dtypes of `outer` and `trace`.

  Args:
    outer: Outer parameters of the fragment.
    trace: Momentum trace of the fragment. It is donated: use the returned trace afterwards.
    learner_fragments: Each learner's current value of the fragment. All inputs must be on the same devices.
    learning_rate: Outer learning rate.
    momentum: Outer Nesterov momentum.

  Returns:
    `(new_outer, new_trace)`, with the shardings of `outer` and `trace`. `outer` is not donated, so callers may keep
    using the arrays they passed in (e.g. a synced fragment that was already handed on).

  Raises:
    ValueError: If `learner_fragments` is empty.
  """
  if not learner_fragments:
    raise ValueError("nesterov_outer_step needs at least one learner fragment.")
  return _jit_outer_step(outer_step_shardings(outer, trace), learning_rate, momentum)(outer, trace, learner_fragments)


def outer_step_shardings(outer: TransferFragment, trace: TransferFragment) -> OuterStepShardings:
  """The output layout `jit_outer_step` pins for the outer state `(outer, trace)`."""
  return tuple((key, outer[key].sharding, trace[key].sharding) for key in sorted(outer))


def jit_outer_step(step: Callable[..., tuple[TransferFragment, TransferFragment]], shardings: OuterStepShardings):
  """Jits an outer step `step(outer, trace, *learner_inputs) -> (new_outer, new_trace)`.

  The outputs are pinned to `shardings`, so the outer state keeps its layout whatever the layout of the learner
  inputs. Only `trace` is donated: callers may still hold `outer` (e.g. a synced fragment already handed to a learner).
  """
  out_shardings = ({key: o for key, o, _ in shardings}, {key: t for key, _, t in shardings})
  return jax.jit(step, out_shardings=out_shardings, donate_argnums=1)


@functools.lru_cache(maxsize=None)
def _jit_outer_step(shardings: OuterStepShardings, learning_rate: float, momentum: float):
  return jit_outer_step(functools.partial(_outer_step, learning_rate=learning_rate, momentum=momentum), shardings)


def nesterov_update(
    outer: TransferFragment,
    trace: TransferFragment,
    pseudo_grad: TransferFragment,
    *,
    learning_rate: float,
    momentum: float,
) -> tuple[TransferFragment, TransferFragment]:
  """Traced `optax.sgd(learning_rate, momentum, nesterov=True)` update of `outer` by a float32 `pseudo_grad`.

  Shared by every outer step on transfer fragments. Arithmetic is done in float32; the new outer value and momentum
  trace are returned in the dtypes of `outer` and `trace`, so low-precision state is rounded once per step.
  """
  new_outer, new_trace = {}, {}
  for key, outer_value in outer.items():
    trace_value = momentum * trace[key].astype(jnp.float32) + pseudo_grad[key]
    update = learning_rate * (pseudo_grad[key] + momentum * trace_value)
    new_outer[key] = (outer_value.astype(jnp.float32) - update).astype(outer_value.dtype)
    new_trace[key] = trace_value.astype(trace[key].dtype)
  return new_outer, new_trace


def _outer_step(
    outer: TransferFragment,
    trace: TransferFragment,
    learner_fragments: Sequence[TransferFragment],
    *,
    learning_rate: float,
    momentum: float,
) -> tuple[TransferFragment, TransferFragment]:
  """Traced body of `nesterov_outer_step`."""
  pseudo_grad = {}
  for key, outer_value in outer.items():
    outer_f32 = outer_value.astype(jnp.float32)
    pseudo_grad[key] = sum(outer_f32 - f[key].astype(jnp.float32) for f in learner_fragments) / len(learner_fragments)
  return nesterov_update(outer, trace, pseudo_grad, learning_rate=learning_rate, momentum=momentum)
