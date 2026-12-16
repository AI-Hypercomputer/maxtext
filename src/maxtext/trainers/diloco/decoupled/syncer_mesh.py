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

"""Outer syncer placement, multi-cell stacking and explicit resharding for Decoupled DiLoCo (arXiv:2604.21428).

A `SyncerPlacement` says where the outer syncer runs: on one syncer mesh shared by every learner (single-slice), or on
one syncer *cell* per learner, stacked into one mesh with a leading "diloco" axis. With a stacked placement, the K
learners' values of a fragment are stacked along that axis (`stack_fragments_on_syncer_mesh`),
`outer_step.stacked_weighted_nesterov_outer_step` merges them with an all-reduce across the cells, and the new outer
state, replicated over "diloco", is split back into per-cell views without copies (`unstack_fragment_from_syncer_mesh`).
Cell `i`'s view of the outer state is also the placeholder for learner `i` when it misses a quorum: it is already on
cell `i`, so filling the slot (with weight 0) moves no data across cells.

Syncer devices (`SyncerDeviceType`) are the CPUs colocated with learner 0 (the syncer of the threaded trainer before
Decoupled DiLoCo), or dedicated TPU or CPU slices, disjoint from every learner, so that a learner
failure cannot take the outer state down. Cloud Pathways has no API to discover slice placement, so dedicated slices
are named by index and found by the slice index of their devices (`tpu_devices_by_slice`, `cpu_devices_by_slice`).

Compact syncer slices hold fewer devices than a learner. `compact_submesh` gives the learner devices that exchange
fragments with such a slice (collapsing the learner's replicas before the cross-slice transfer), and
`reshard_tree_explicit` scatters a result from them back over the whole learner mesh with explicit shardings.
"""

import collections
import dataclasses
import functools
import math
from typing import Literal, Mapping, Sequence

import jax
from jax.experimental import colocated_python
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jaxtyping import PyTree
import numpy as np
from pathwaysutils.experimental import concatenate_by_mesh_axis
from pathwaysutils.experimental import reshard as pw_reshard
from pathwaysutils.experimental import split_by_mesh_axis

from maxtext.trainers.diloco.utils.fragment_transfer import TransferFragment

STACK_AXIS = "diloco"
# Where the outer syncer runs: the CPUs colocated with learner 0, or dedicated TPU or CPU slices.
SyncerDeviceType = Literal["colocated_cpu", "tpu", "cpu"]


@dataclasses.dataclass(frozen=True)
class SyncerPlacement:
  """Meshes of the outer syncer: one shared syncer mesh, or K cells stacked along "diloco".

  Attributes:
    per_learner_syncer_meshes: The syncer meshes, with the learner mesh axis names: one shared by every learner, or
      cell `i` of learner `i`.
    expanded_syncer_meshes: For a stacked placement, cell `i`'s mesh with a leading size-1 "diloco" axis; else empty.
    stacked_syncer_mesh: For a stacked placement, the cells stacked along a leading "diloco" axis; else None.
  """

  per_learner_syncer_meshes: tuple[Mesh, ...]
  expanded_syncer_meshes: tuple[Mesh, ...]
  stacked_syncer_mesh: Mesh | None

  @classmethod
  def from_cells(cls, cells: Sequence[Mesh]) -> "SyncerPlacement":
    """A single-slice placement on `cells[0]` if there is one cell, else a stacked placement of all cells.

    Raises:
      ValueError: If there is no cell, the cells' axis names or shapes differ, an axis is named "diloco", or two cells
        share a device.
    """
    if not cells:
      raise ValueError("A syncer placement needs at least one syncer mesh.")
    names, shape = cells[0].axis_names, cells[0].devices.shape
    if STACK_AXIS in names:
      raise ValueError(f"Syncer meshes must not have a {STACK_AXIS!r} axis, got axes {names}.")
    for i, cell in enumerate(cells):
      if cell.axis_names != names or cell.devices.shape != shape:
        raise ValueError(
            f"Syncer mesh {i} has axes {dict(cell.shape)}; every syncer mesh needs the axes of mesh 0,"
            f" {dict(cells[0].shape)}."
        )
    _check_disjoint([("syncer mesh", i, cell) for i, cell in enumerate(cells)])
    if len(cells) == 1:
      return cls(tuple(cells), (), None)
    # Default (auto) axis types throughout: `split_by_mesh_axis` builds its submeshes with them, so the per-cell views
    # it returns land on exactly `expanded_syncer_meshes[i]`.
    stacked_names = (STACK_AXIS, *names)
    expanded = tuple(Mesh(cell.devices[np.newaxis], stacked_names) for cell in cells)
    stacked = Mesh(np.stack([cell.devices for cell in cells]), stacked_names)
    return cls(tuple(cells), expanded, stacked)

  @property
  def is_stacked(self) -> bool:
    return self.stacked_syncer_mesh is not None

  def target_mesh_for_learner(self, learner_idx: int) -> Mesh:
    """The syncer mesh that receives learner `learner_idx`'s fragments (e.g. with `fragment_transfer.move_fragment`)."""
    return self.per_learner_syncer_meshes[learner_idx if self.is_stacked else 0]


def tpu_devices_by_slice() -> dict[int, list[jax.Device]]:
  """The TPU devices of the default backend, keyed by the devices' `slice_index`.

  Not `jax.devices("tpu")`: Cloud Pathways registers its only backend as "proxy", whose devices report platform "tpu".

  Raises:
    ValueError: If the default backend has no TPU device, or a TPU device has no slice index.
  """
  devices = jax.devices()
  tpus = [device for device in devices if device.platform == "tpu"]
  if not tpus:
    raise ValueError(
        f"The default backend has no TPU devices (platforms {sorted({d.platform for d in devices})}); pass"
        " slice_devices to build_syncer_placement explicitly."
    )
  slices = collections.defaultdict(list)
  for device in tpus:
    if not hasattr(device, "slice_index"):
      raise ValueError(
          f"{device} has no slice_index, so syncer slices cannot be found from the devices; pass slice_devices to"
          " build_syncer_placement explicitly."
      )
    slices[device.slice_index].append(device)
  return dict(slices)


def cpu_devices_by_slice() -> dict[int, list[jax.Device]]:
  """The default backend's CPU devices that have a slice index, keyed by it: candidates for dedicated CPU slices.

  Unverified on Cloud Pathways: CPU-only slices (`pathways_experimental_cpu_only_mxla`) are not in `jax.devices()`, so
  they are looked for among all the devices of the default backend, where `colocated_python.colocated_cpu_devices`
  finds the CPU devices colocated with accelerators.

  Raises:
    ValueError: If no CPU device of the default backend has a slice index.
  """
  slices = collections.defaultdict(list)
  for device in jax.devices()[0].client._get_all_devices():  # pylint: disable=protected-access
    if device.device_kind == "cpu" and hasattr(device, "slice_index"):
      slices[device.slice_index].append(device)
  if not slices:
    raise ValueError(
        "The default backend has no CPU devices with a slice index, so no CPU-only syncer slice can be found (those"
        " need pathways_experimental_cpu_only_mxla, unverified on Cloud Pathways); pass slice_devices to"
        " build_syncer_placement explicitly."
    )
  return dict(slices)


def build_syncer_placement(
    learner_meshes: Sequence[Mesh],
    device_type: SyncerDeviceType,
    slice_indices: Sequence[int] = (),
    mesh_shape: Sequence[int] = (),
    *,
    slice_devices: Mapping[int, Sequence[jax.Device]] | None = None,
) -> SyncerPlacement:
  """Builds the syncer placement on `device_type` devices, from explicit slice indices for dedicated slices.

  Args:
    learner_meshes: The K learner meshes (e.g. from `diloco_sharding.split_mesh_along_axis`), with identical axes.
    device_type: "colocated_cpu" for a single-slice syncer on the CPU devices colocated with learner 0 (they share
      hosts with the learners, so no disjointness is required); "tpu" or "cpu" for dedicated slices.
    slice_indices: For dedicated slices: one index (single-slice syncer) or K (cell `i` on `slice_indices[i]`).
    mesh_shape: For dedicated slices, each slice's mesh shape over the learner mesh axes; empty for the learner mesh
      shape. Syncer meshes keep the learner axis names, so the PartitionSpecs of the learners' transfer fragments
      stay valid on them.
    slice_devices: For dedicated slices, the devices of each slice by index, in mesh order. It defaults to
      `tpu_devices_by_slice()` for "tpu" and `cpu_devices_by_slice()` for "cpu".

  Raises:
    ValueError: If the learner meshes differ in axes or have a "diloco" axis, the arguments do not fit
      `device_type`, `slice_indices` has duplicates or neither 1 nor K entries, a slice is unknown, `mesh_shape`
      does not fit the learner axes or a slice's device count, or syncer devices overlap each other or a learner.
  """
  if not learner_meshes:
    raise ValueError("build_syncer_placement needs at least one learner mesh.")
  names, shape = learner_meshes[0].axis_names, learner_meshes[0].devices.shape
  if STACK_AXIS in names:
    raise ValueError(f"Learner meshes must not have a {STACK_AXIS!r} axis (split it off first), got axes {names}.")
  for i, mesh in enumerate(learner_meshes):
    if mesh.axis_names != names or mesh.devices.shape != shape:
      raise ValueError(f"Learner mesh {i} has axes {dict(mesh.shape)}; learner 0 has {dict(learner_meshes[0].shape)}.")

  if device_type == "colocated_cpu":
    if slice_indices or mesh_shape or slice_devices is not None:
      raise ValueError("slice_indices, mesh_shape and slice_devices apply to dedicated syncer slices, not colocated_cpu.")
    return SyncerPlacement.from_cells([colocated_python.colocated_cpu_devices(learner_meshes[0])])

  num_learners = len(learner_meshes)
  if len(slice_indices) not in (1, num_learners):
    raise ValueError(
        f"Dedicated syncer slices must be 1 (shared) or {num_learners} (one per learner); got {list(slice_indices)}."
    )
  if len(set(slice_indices)) != len(slice_indices):
    raise ValueError(f"Syncer slice indices have duplicates: {list(slice_indices)}.")
  mesh_shape = tuple(mesh_shape) or shape
  if len(mesh_shape) != len(names):
    raise ValueError(f"Syncer mesh shape {list(mesh_shape)} needs one size per learner mesh axis {names}.")
  if slice_devices is None:
    slice_devices = tpu_devices_by_slice() if device_type == "tpu" else cpu_devices_by_slice()
  cells = []
  for index in slice_indices:
    if index not in slice_devices:
      raise ValueError(f"Syncer slice {index} is not among the slices {sorted(slice_devices)}.")
    devices = slice_devices[index]
    if math.prod(mesh_shape) != len(devices):
      raise ValueError(
          f"Syncer mesh shape {list(mesh_shape)} has {math.prod(mesh_shape)} devices; slice {index} has {len(devices)}."
      )
    cells.append(Mesh(np.asarray(devices, dtype=object).reshape(mesh_shape), names))
  _check_disjoint(
      [("syncer slice", index, cell) for index, cell in zip(slice_indices, cells)]
      + [("learner", i, mesh) for i, mesh in enumerate(learner_meshes)]
  )
  return SyncerPlacement.from_cells(cells)


def _check_disjoint(meshes: Sequence[tuple[str, int, Mesh]]) -> None:
  """Raises a ValueError naming the first two of `(kind, index, mesh)` that share a device."""
  owner = {}
  for kind, index, mesh in meshes:
    for device in mesh.devices.flat:
      if device in owner:
        raise ValueError(f"{owner[device]} and {kind} {index} share device {device}; they must be disjoint.")
      owner[device] = f"{kind} {index}"


@functools.lru_cache(maxsize=None)
def _jit_expand(out_shardings: tuple[tuple[str, NamedSharding], ...]):
  """Jitted `leaf -> leaf[None]` per key, onto the expanded cell mesh; cached so repeated syncs reuse its executables.

  It compiles once per input layout: a fragment moved onto the cell and a view from `unstack_fragment_from_syncer_mesh`
  sit on different (equivalent) meshes. The expanded mesh holds the cell's devices in the same order, so the new size-1
  axis is shard-local. The outputs are fresh buffers: `concatenate_by_mesh_axis` donates its inputs, and must only ever
  get these copies.
  """
  return jax.jit(
      lambda fragment: {key: value[None] for key, value in fragment.items()}, out_shardings=dict(out_shardings)
  )


def stack_fragments_on_syncer_mesh(
    per_cell_fragments: Sequence[TransferFragment], placement: SyncerPlacement
) -> TransferFragment:
  """Stacks one fragment per syncer cell along a new leading "diloco" axis of `placement.stacked_syncer_mesh`.

  Fragment `i` must be on cell `i`'s devices: a learner fragment moved to `placement.target_mesh_for_learner(i)`, or
  cell `i`'s view of a stacked outer state from `unstack_fragment_from_syncer_mesh` (a missing learner's placeholder).
  The inputs are copied on their own devices and not donated, so they all stay valid, the outer state that the
  placeholders alias included.

  Returns:
    A fragment whose leaves have shape `(K, *leaf shape)`, PartitionSpec `("diloco", *leaf spec)` and the leaves'
    memory kind on `placement.stacked_syncer_mesh`, as `outer_step.stacked_weighted_nesterov_outer_step` takes it.

  Raises:
    ValueError: If the placement is not stacked, there is not one fragment per cell, or a fragment's keys, shapes,
      dtypes, PartitionSpecs or memory kinds differ from fragment 0's, its specs mention "diloco", or it is not on
      its cell's devices.
  """
  if not placement.is_stacked:
    raise ValueError("Stacking needs a stacked syncer placement (one syncer cell per learner).")
  cells = placement.per_learner_syncer_meshes
  if len(per_cell_fragments) != len(cells):
    raise ValueError(f"Got {len(per_cell_fragments)} fragments to stack; the placement has {len(cells)} cells.")
  reference = per_cell_fragments[0]
  expanded = []
  for i, (fragment, cell) in enumerate(zip(per_cell_fragments, cells)):
    if set(fragment) != set(reference):
      raise ValueError(f"Fragment {i} has keys {sorted(fragment)}; fragment 0 has {sorted(reference)}.")
    for key, value in fragment.items():
      _check_cell_leaf(f"Fragment {i}[{key!r}]", value, reference[key], cell)
    out_shardings = tuple(
        (
            key,
            NamedSharding(
                placement.expanded_syncer_meshes[i],
                PartitionSpec(STACK_AXIS, *value.sharding.spec),
                memory_kind=value.sharding.memory_kind,
            ),
        )
        for key, value in sorted(fragment.items())
    )
    expanded.append(_jit_expand(out_shardings)(fragment))
  # Donates (deletes) every array in `expanded`: they are local temporaries and must not be touched afterwards (on the
  # CPU backend even `is_deleted()` on a donated input crashes the process).
  return concatenate_by_mesh_axis.concatenate_by_mesh_axis(expanded, STACK_AXIS)


def _check_cell_leaf(name: str, value: jax.Array, reference: jax.Array, cell: Mesh) -> None:
  """Rejects a leaf that cannot be stacked with fragment 0's `reference` leaf on syncer `cell`."""
  if not isinstance(value.sharding, NamedSharding):
    raise ValueError(f"{name} has sharding {value.sharding}; stacking needs a NamedSharding.")
  layout = (value.shape, value.dtype, value.sharding.spec, value.sharding.memory_kind)
  reference_layout = (reference.shape, reference.dtype, reference.sharding.spec, reference.sharding.memory_kind)
  if layout != reference_layout:
    raise ValueError(
        f"{name} is {value.dtype}{list(value.shape)} with spec {value.sharding.spec} in {value.sharding.memory_kind}"
        f" memory; fragment 0 has {reference.dtype}{list(reference.shape)} with spec {reference.sharding.spec} in"
        f" {reference.sharding.memory_kind} memory."
    )
  if STACK_AXIS in jax.tree.leaves(tuple(value.sharding.spec)):
    raise ValueError(f"{name} is already sharded over {STACK_AXIS!r} (spec {value.sharding.spec}).")
  if value.sharding.mesh.devices.flatten().tolist() != cell.devices.flatten().tolist():
    raise ValueError(f"{name} is on devices {value.sharding.mesh.devices.flatten().tolist()}, not on its syncer cell.")


def unstack_fragment_from_syncer_mesh(stacked: TransferFragment, placement: SyncerPlacement) -> list[TransferFragment]:
  """Splits a fragment on `placement.stacked_syncer_mesh` into one view per cell, without copying.

  Leaves sharded over "diloco" (stacked learner values) give cell `i` its `(1, ...)` slot. Leaves replicated over it
  (the outer state) give cell `i` its full local replica: send it to learner `i`, or use it as learner `i`'s
  placeholder in `stack_fragments_on_syncer_mesh`. View `i` is on `placement.expanded_syncer_meshes[i]`.

  `stacked` is not donated: the views alias its buffers, in both directions. Donating any view deletes `stacked` and
  every other view, and donating `stacked` deletes every view. Never donate a view or `stacked` while views are held:
  e.g. drop every view of the momentum trace before `stacked_weighted_nesterov_outer_step`, which donates the trace.

  Raises:
    ValueError: If the placement is not stacked or a leaf is not on the stacked syncer mesh.
  """
  if not placement.is_stacked:
    raise ValueError("Unstacking needs a stacked syncer placement (one syncer cell per learner).")
  for key, value in stacked.items():
    if not isinstance(value.sharding, NamedSharding) or value.sharding.mesh != placement.stacked_syncer_mesh:
      raise ValueError(f"stacked[{key!r}] has sharding {value.sharding}, not on the stacked syncer mesh.")
  return list(split_by_mesh_axis.split_by_mesh_axis(stacked, STACK_AXIS, donate=False))


def compact_submesh(mesh: Mesh, collapsed_axes: Sequence[str]) -> Mesh:
  """The devices of `mesh` at index 0 of each of `collapsed_axes`, which stay in the submesh with size 1.

  Keeping the collapsed axes keeps every PartitionSpec of `mesh` valid on the submesh, so explicit target shardings
  for `reshard_tree_explicit` are the original specs on the other mesh. A leaf replicated over a collapsed axis already
  has its values on these devices.

  Raises:
    ValueError: If an axis is not in `mesh`.
  """
  unknown = set(collapsed_axes) - set(mesh.axis_names)
  if unknown:
    raise ValueError(f"Axes {sorted(unknown)} are not in mesh axes {mesh.axis_names}.")
  index = tuple(slice(0, 1) if name in collapsed_axes else slice(None) for name in mesh.axis_names)
  return Mesh(mesh.devices[index], mesh.axis_names, axis_types=mesh.axis_types)


def reshard_tree_explicit(tree: PyTree, target_shardings: PyTree, *, use_pathways: bool) -> PyTree:
  """Copies the leaves of `tree` whose sharding is not their target to it; the others are returned as they are.

  Targets are explicit `NamedSharding`s: when a fragment comes back from a compact submesh, the original sharding
  re-splits the axes that were collapsed to size 1; a sharding inferred from devices would leave them replicated.
  Sources are not donated (they are typically a learner's live parameters).

  Args:
    tree: A pytree of `jax.Array`s.
    target_shardings: A pytree of `NamedSharding`s with the structure of `tree`.
    use_pathways: Reshard with Cloud Pathways (`pathwaysutils.experimental.reshard`, with cached resharding plans)
      rather than `jax.device_put`. Pathways' reshard needs the Pathways proxy backend; elsewhere it fails.

  Returns:
    `tree` itself if every leaf already has its target sharding, else a pytree with the target shardings.

  Raises:
    ValueError: If the structures differ, a leaf is not a `jax.Array`, or a target is not a `NamedSharding`.
  """
  leaves, treedef = jax.tree.flatten(tree)
  targets, target_treedef = jax.tree.flatten(target_shardings)
  if target_treedef != treedef:
    raise ValueError(f"target_shardings has structure {target_treedef}; the tree has {treedef}.")
  for leaf, target in zip(leaves, targets):
    if not isinstance(leaf, jax.Array):
      raise ValueError(f"reshard_tree_explicit needs jax.Array leaves, got {type(leaf).__name__}.")
    if not isinstance(target, NamedSharding):
      raise ValueError(f"reshard_tree_explicit needs explicit NamedSharding targets, got {target}.")
  moved = [i for i, (leaf, target) in enumerate(zip(leaves, targets)) if leaf.sharding != target]
  if not moved:
    return tree
  sources, destinations = [leaves[i] for i in moved], [targets[i] for i in moved]
  if use_pathways:
    # The compact transfers repeat the same few layouts every sync, so caching the plans skips rebuilding them.
    results = pw_reshard.reshard(sources, destinations, donate=False, cache_resharding_plans=True)
  else:
    results = jax.device_put(sources, destinations)
  for i, result in zip(moved, results):
    leaves[i] = result
  return jax.tree.unflatten(treedef, leaves)
