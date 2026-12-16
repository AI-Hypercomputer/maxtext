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

"""Unit tests for the Decoupled DiLoCo syncer placement, multi-cell stacking and explicit resharding."""

import dataclasses
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, SingleDeviceSharding
import numpy as np

from maxtext.configs.types import OuterMergeMethod
from maxtext.trainers.diloco.decoupled import outer_step
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.decoupled.syncer_mesh import SyncerPlacement
from maxtext.trainers.diloco.utils import fragment_transfer

# GitHub CI runs the unit tests on 4 CPU devices: enough for 2 one-device learners and 2 one-device syncer cells.
_NUM_DEVICES = 4
# Leaf "a" has 12 entries, so its shard (f32[12] or f32[6] over fsdp=2) has a shape no other array in the step has.
_SHAPES = {"a": (12,), "b": (4,)}
_LR, _MOMENTUM = 0.7, 0.9
_ALL_GATHER = re.compile(r"\ball-gather(?:-start)?\(")
_ALL_REDUCE = re.compile(r"\ball-reduce(?:-start)?\(")  # A combined (tuple-shaped) all-reduce counts once.
# The result shape (a tuple for combined collectives) of each all-reduce in compiled HLO.
_ALL_REDUCE_RESULT = re.compile(r"=\s*(\([^)]*\)|\S+)\s+all-reduce(?:-start)?\(")


def _skip_unless_devices(test):
  if jax.device_count() < _NUM_DEVICES:
    test.skipTest(f"Needs {_NUM_DEVICES} devices (XLA_FLAGS=--xla_force_host_platform_device_count={_NUM_DEVICES}).")


def _mesh(devices):
  return Mesh(np.asarray(devices, dtype=object), ("fsdp",))


def _layout(name):
  """`(learner meshes, placement)` of a 2-learner stacked layout on the 4 CPU devices.

  "dedicated": learners on CPU 0 and 1, syncer cells on dedicated slices CPU 3 and CPU 2 (listed out of order, so cell
  i must follow slice_indices[i]). "sharded_cells": two-device cells (fsdp=2) on the learners' own devices.
  """
  d = jax.devices()
  if name == "dedicated":
    learners = [_mesh(d[0:1]), _mesh(d[1:2])]
    slices = {i: [device] for i, device in enumerate(d[:_NUM_DEVICES])}
    return learners, syncer_mesh.build_syncer_placement(learners, "tpu", [3, 2], slice_devices=slices)
  learners = [_mesh(d[0:2]), _mesh(d[2:4])]
  return learners, SyncerPlacement.from_cells(learners)


def _put(host, mesh):
  return {
      key: jax.device_put(np.asarray(value, np.float32), NamedSharding(mesh, P("fsdp"))) for key, value in host.items()
  }


def _host(fragment):
  return {key: np.asarray(value) for key, value in fragment.items()}


def _random(rng, scale=1.0):
  return {key: (scale * rng.normal(size=shape)).astype(np.float32) for key, shape in _SHAPES.items()}


def _devices_of(mesh):
  return mesh.devices.flatten().tolist()


def _guard_concatenate(test, caller_trees):
  """Patches `concatenate_by_mesh_axis`, which donates its inputs, to first check that none is a caller array.

  An input must neither be nor share a buffer with a leaf of `caller_trees`. The check runs before delegating, so a
  violation fails the test instead of donating (and later crashing on) a caller array.
  """
  caller = jax.tree.leaves(caller_trees)
  caller_ids = {id(leaf) for leaf in caller}
  caller_buffers = {shard.data.unsafe_buffer_pointer() for leaf in caller for shard in leaf.addressable_shards}
  concatenate = syncer_mesh.concatenate_by_mesh_axis.concatenate_by_mesh_axis

  def guarded(array_trees, mesh_axis):
    for leaf in jax.tree.leaves(array_trees):
      test.assertNotIn(id(leaf), caller_ids, "a caller array would be donated")
      for shard in leaf.addressable_shards:
        test.assertNotIn(shard.data.unsafe_buffer_pointer(), caller_buffers, "a caller buffer would be donated")
    return concatenate(array_trees, mesh_axis)

  return mock.patch.object(syncer_mesh.concatenate_by_mesh_axis, "concatenate_by_mesh_axis", side_effect=guarded)


def _guard_split(test):
  """Patches `split_by_mesh_axis` to fail (rather than donate and later crash) unless it keeps its input."""
  split = syncer_mesh.split_by_mesh_axis.split_by_mesh_axis

  def guarded(arrays, mesh_axis, *, donate):
    test.assertFalse(donate, "unstacking would donate the stacked array")
    return split(arrays, mesh_axis, donate=donate)

  return mock.patch.object(syncer_mesh.split_by_mesh_axis, "split_by_mesh_axis", side_effect=guarded)


@dataclasses.dataclass(frozen=True)
class _FakeDevice:
  id: int
  platform: str


@dataclasses.dataclass(frozen=True)
class _FakeSliceDevice(_FakeDevice):
  slice_index: int


def _all_reduced_shapes(hlo):
  return [shape for result in _ALL_REDUCE_RESULT.findall(hlo) for shape in re.findall(r"\w+\[[\d,]*\]", result)]


def _reference_step(outer, trace, learners, weights):
  """One weighted arithmetic-mean Nesterov step in float64 NumPy over the learners with positive weight."""
  active = [i for i, w in enumerate(weights) if w > 0]
  total = sum(weights[i] for i in active)
  new_outer, new_trace = {}, {}
  for key, value in outer.items():
    pseudo_grad = sum(weights[i] * (np.float64(value) - learners[i][key]) for i in active) / total
    new_trace[key] = _MOMENTUM * np.float64(trace[key]) + pseudo_grad
    new_outer[key] = np.float64(value) - _LR * (pseudo_grad + _MOMENTUM * new_trace[key])
  return new_outer, new_trace


class SyncerPlacementTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_devices(self)
    self.d = jax.devices()[:_NUM_DEVICES]
    self.learners = [_mesh(self.d[0:1]), _mesh(self.d[1:2])]
    # Slice 22 aliases slice 2's device, as an inconsistent slice mapping would.
    self.slices = {0: self.d[0:1], 1: self.d[1:2], 2: self.d[2:3], 22: self.d[2:3], 3: self.d[3:4], 23: self.d[2:4]}

  def test_single_dedicated_slice_is_shared_by_all_learners(self):
    placement = syncer_mesh.build_syncer_placement(self.learners, "tpu", [23], [2], slice_devices=self.slices)
    self.assertFalse(placement.is_stacked)
    self.assertIsNone(placement.stacked_syncer_mesh)
    self.assertEqual(placement.expanded_syncer_meshes, ())
    (syncer,) = placement.per_learner_syncer_meshes
    self.assertEqual(_devices_of(syncer), self.d[2:4])
    self.assertEqual(dict(syncer.shape), {"fsdp": 2})
    self.assertEqual(placement.target_mesh_for_learner(0), syncer)
    self.assertEqual(placement.target_mesh_for_learner(1), syncer)

  def test_one_dedicated_slice_per_learner_is_stacked_in_slice_order(self):
    placement = syncer_mesh.build_syncer_placement(self.learners, "cpu", [3, 2], slice_devices=self.slices)
    self.assertTrue(placement.is_stacked)
    self.assertEqual([_devices_of(m) for m in placement.per_learner_syncer_meshes], [self.d[3:4], self.d[2:3]])
    self.assertEqual(_devices_of(placement.target_mesh_for_learner(1)), self.d[2:3])
    stacked = placement.stacked_syncer_mesh
    self.assertEqual(stacked.axis_names, ("diloco", "fsdp"))
    self.assertEqual(stacked.devices.tolist(), [[self.d[3]], [self.d[2]]])
    for i, expanded in enumerate(placement.expanded_syncer_meshes):
      self.assertEqual(dict(expanded.shape), {"diloco": 1, "fsdp": 1})
      self.assertEqual(expanded.devices.tolist(), [stacked.devices[i].tolist()])
    learner_devices = {d for m in self.learners for d in m.devices.flat}
    self.assertTrue(learner_devices.isdisjoint(stacked.devices.flat))

  def test_default_mesh_shape_is_the_learner_mesh_shape(self):
    learners = [_mesh(self.d[0:2])]
    placement = syncer_mesh.build_syncer_placement(learners, "tpu", [23], slice_devices=self.slices)
    self.assertEqual(dict(placement.per_learner_syncer_meshes[0].shape), {"fsdp": 2})
    with self.assertRaisesRegex(ValueError, r"has 2 devices; slice 3 has 1"):
      syncer_mesh.build_syncer_placement(learners, "tpu", [3], slice_devices=self.slices)

  def test_colocated_cpu_is_a_single_slice_on_learner_0_without_disjointness(self):
    learners = [_mesh(self.d[0:2]), _mesh(self.d[2:4])]
    placement = syncer_mesh.build_syncer_placement(learners, "colocated_cpu")
    self.assertFalse(placement.is_stacked)
    # On the CPU backend a CPU device is its own colocated CPU device, so the syncer shares learner 0's devices.
    self.assertEqual(_devices_of(placement.target_mesh_for_learner(1)), self.d[0:2])

  @parameterized.named_parameters(
      ("overlaps_learner", "tpu", [1], (), r"syncer slice 1 and learner 1 share device"),
      ("overlaps_learner_in_cells", "tpu", [2, 1], (), r"syncer slice 1 and learner 1 share device"),
      ("neither_one_nor_k", "tpu", [2, 3, 23], (), r"must be 1 \(shared\) or 2 \(one per learner\)"),
      ("duplicate_slices", "tpu", [2, 2], (), r"duplicates: \[2, 2\]"),
      ("unknown_slice", "cpu", [7], (), r"Syncer slice 7 is not among the slices"),
      ("shape_product", "tpu", [23], (3,), r"\[3\] has 3 devices; slice 23 has 2"),
      ("shape_rank", "tpu", [23], (1, 2), r"needs one size per learner mesh axis \('fsdp',\)"),
      ("overlapping_cells", "tpu", [2, 22], (), r"syncer slice 2 and syncer slice 22 share device"),
      ("no_slices", "tpu", [], (), r"must be 1 \(shared\) or 2"),
      ("colocated_with_slices", "colocated_cpu", [2], (), r"apply to dedicated syncer slices"),
  )
  def test_rejects_invalid_placement(self, device_type, slice_indices, mesh_shape, error):
    slices = None if device_type == "colocated_cpu" else self.slices
    with self.assertRaisesRegex(ValueError, error):
      syncer_mesh.build_syncer_placement(self.learners, device_type, slice_indices, mesh_shape, slice_devices=slices)

  def test_rejects_inconsistent_learner_meshes(self):
    with self.assertRaisesRegex(ValueError, r"Learner mesh 1 has axes \{'data': 1\}"):
      syncer_mesh.build_syncer_placement([self.learners[0], Mesh(np.array(self.d[1:2]), ("data",))], "colocated_cpu")
    with self.assertRaisesRegex(ValueError, r"must not have a 'diloco' axis"):
      syncer_mesh.build_syncer_placement([Mesh(np.array(self.d[0:1]), ("diloco",))], "colocated_cpu")
    with self.assertRaisesRegex(ValueError, r"every syncer mesh needs the axes of mesh 0"):
      SyncerPlacement.from_cells([_mesh(self.d[0:2]), _mesh(self.d[2:3])])

  def test_tpu_slices_come_from_the_default_backend(self):
    # On Cloud Pathways the default (and only) backend is named "proxy", so `jax.devices("tpu")` would fail; its
    # devices report platform "tpu". Non-TPU devices of the default backend are not syncer slices.
    devices = [_FakeSliceDevice(0, "tpu", 1), _FakeDevice(1, "cpu"), _FakeSliceDevice(2, "tpu", 0)]
    devices.append(_FakeSliceDevice(3, "tpu", 1))
    with mock.patch.object(jax, "devices", return_value=devices) as jax_devices:
      slices = syncer_mesh.tpu_devices_by_slice()
    jax_devices.assert_called_once_with()
    self.assertEqual(slices, {1: [devices[0], devices[3]], 0: [devices[2]]})

  def test_tpu_slice_discovery_fails_without_tpus_or_slice_indices(self):
    with self.assertRaisesRegex(ValueError, r"default backend has no TPU devices \(platforms \['cpu'\]\)"):
      syncer_mesh.build_syncer_placement(self.learners, "tpu", [2])
    with mock.patch.object(jax, "devices", return_value=[_FakeDevice(0, "tpu")]):
      with self.assertRaisesRegex(ValueError, r"has no slice_index.*pass slice_devices to build_syncer_placement"):
        syncer_mesh.tpu_devices_by_slice()

  def test_cpu_slices_are_the_default_backends_cpu_devices_with_a_slice_index(self):
    # All of the default backend's devices, as `colocated_python` finds CPU devices: by device kind, which on Cloud
    # Pathways is "cpu" for CPU devices whose platform names the accelerator.
    devices = [
        types.SimpleNamespace(device_kind="TPU v5p", slice_index=0),
        types.SimpleNamespace(device_kind="cpu"),
        types.SimpleNamespace(device_kind="cpu", slice_index=5),
        types.SimpleNamespace(device_kind="cpu", slice_index=5),
    ]
    tpu = types.SimpleNamespace(client=types.SimpleNamespace(_get_all_devices=lambda: devices))
    with mock.patch.object(jax, "devices", return_value=[tpu]):
      self.assertEqual(syncer_mesh.cpu_devices_by_slice(), {5: devices[2:]})
    # The CPU backend's devices have no slice index.
    with self.assertRaisesRegex(ValueError, r"no CPU devices with a slice index.*pass slice_devices"):
      syncer_mesh.build_syncer_placement(self.learners, "cpu", [2])


class StackTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _skip_unless_devices(self)
    self.rng = np.random.default_rng(0)
    self.enter_context(_guard_split(self))

  @parameterized.parameters("dedicated", "sharded_cells")
  def test_quorum_round_trip_matches_numpy(self, layout):
    """Learners -> cells -> stack (missing slot from the local outer view) -> stacked step -> unstack -> learners."""
    learners, placement = _layout(layout)
    fsdp = placement.per_learner_syncer_meshes[0].shape["fsdp"]
    host_outer, host_trace = _random(self.rng), {key: np.zeros(shape, np.float32) for key, shape in _SHAPES.items()}
    # Seeded from learner 1: the outer state is replicated over "diloco", one full replica per cell.
    outer = fragment_transfer.move_fragment(_put(host_outer, learners[1]), placement.stacked_syncer_mesh)
    trace = fragment_transfer.move_fragment(_put(host_trace, learners[1]), placement.stacked_syncer_mesh)
    plan = outer_step.MergePlan(OuterMergeMethod.ARITHMETIC_MEAN)
    for weights in ((0.7, 0.0), (1.0, 3.0)):
      host_learners = [{key: v + 0.1 * self.rng.normal(size=v.shape) for key, v in host_outer.items()} for _ in learners]
      views = syncer_mesh.unstack_fragment_from_syncer_mesh(outer, placement)
      per_cell = [
          fragment_transfer.move_fragment(_put(host_learners[i], learners[i]), placement.target_mesh_for_learner(i))
          if w > 0
          else views[i]
          for i, w in enumerate(weights)
      ]
      # Nothing the caller holds may be donated, not even the outer state that the placeholder views alias.
      with _guard_concatenate(self, [outer, views, per_cell]) as concatenate:
        stacked = syncer_mesh.stack_fragments_on_syncer_mesh(per_cell, placement)
      self.assertEqual(concatenate.call_count, 1)
      for key, value in stacked.items():
        self.assertEqual(value.sharding, NamedSharding(placement.stacked_syncer_mesh, P("diloco", "fsdp")))
        for i, w in enumerate(weights):
          np.testing.assert_array_equal(
              np.asarray(value)[i], np.float32(host_learners[i][key] if w > 0 else host_outer[key])
          )
      if weights == (1.0, 3.0):
        hlo = (
            outer_step._jit_step(  # pylint: disable=protected-access
                outer_step._stacked_step,  # pylint: disable=protected-access
                fragment_transfer.outer_step_shardings(outer, trace),
                _LR,
                _MOMENTUM,
                plan,
            )
            .lower(outer, trace, stacked, np.ones(2, np.float32))
            .compile()
            .as_text()
        )
        # The cells reduce their own learner slot and all-reduce the merged local shard of leaf "a" across "diloco",
        # in the single all-reduce of the arithmetic mean (which also carries the weight total, so no pred[] one);
        # no cell gathers the stacked learner tensors.
        reduced = _all_reduced_shapes(hlo)
        self.assertIn(f"f32[{12 // fsdp}]", reduced)
        self.assertNotIn("pred[]", reduced)
        self.assertLen(_ALL_REDUCE.findall(hlo), 1)
        self.assertNotRegex(hlo, _ALL_GATHER)
      outer, trace = outer_step.stacked_weighted_nesterov_outer_step(
          outer, trace, stacked, weights, learning_rate=_LR, momentum=_MOMENTUM, plan=plan
      )
      host_outer, host_trace = _reference_step(host_outer, host_trace, host_learners, weights)
      host_outer = {key: np.float32(v) for key, v in host_outer.items()}
      for i, view in enumerate(syncer_mesh.unstack_fragment_from_syncer_mesh(outer, placement)):
        on_learner = fragment_transfer.move_fragment(view, learners[i])
        for key, value in on_learner.items():
          self.assertEqual(_devices_of(value.sharding.mesh), _devices_of(learners[i]))
          np.testing.assert_allclose(np.asarray(value), host_outer[key], rtol=1e-5, atol=1e-6)
      for key, value in trace.items():
        np.testing.assert_allclose(np.asarray(value), host_trace[key], rtol=1e-5, atol=1e-6)

  @parameterized.parameters("dedicated", "sharded_cells")
  def test_unstack_returns_zero_copy_views_and_keeps_the_stacked_array(self, layout):
    learners, placement = _layout(layout)
    host_cells = [_random(self.rng) for _ in learners]
    per_cell = [_put(host, placement.target_mesh_for_learner(i)) for i, host in enumerate(host_cells)]
    stacked = syncer_mesh.stack_fragments_on_syncer_mesh(per_cell, placement)
    outer = fragment_transfer.move_fragment(per_cell[0], placement.stacked_syncer_mesh)
    for tree, slot_shape in ((stacked, lambda s: (1, *s)), (outer, lambda s: s)):
      views = syncer_mesh.unstack_fragment_from_syncer_mesh(tree, placement)
      buffers = {(key, s.device): s.data.unsafe_buffer_pointer() for key, v in tree.items() for s in v.addressable_shards}
      for i, view in enumerate(views):
        for key, value in view.items():
          self.assertEqual(value.shape, slot_shape(_SHAPES[key]))
          self.assertEqual(value.sharding.mesh, placement.expanded_syncer_meshes[i])
          expected = host_cells[i][key] if tree is stacked else host_cells[0][key]
          np.testing.assert_array_equal(np.asarray(value).reshape(-1), expected)
          for shard in value.addressable_shards:  # Aliases the stacked array's buffer on the same device.
            self.assertEqual(shard.data.unsafe_buffer_pointer(), buffers[(key, shard.device)])
      self.assertFalse(any(v.is_deleted() for v in tree.values()))
    np.testing.assert_array_equal(np.asarray(stacked["a"]), np.stack([host["a"] for host in host_cells]))

  @parameterized.parameters("device", "pinned_host")
  def test_stacking_keeps_the_memory_kind(self, memory_kind):
    learners, placement = _layout("sharded_cells")
    if memory_kind not in {m.kind for m in jax.devices()[0].addressable_memories()}:
      self.skipTest(f"No {memory_kind} memory on {jax.devices()[0].platform}.")
    host_cells = [_random(self.rng) for _ in learners]
    per_cell = [
        {key: jax.device_put(v, NamedSharding(cell, P("fsdp"), memory_kind=memory_kind)) for key, v in host.items()}
        for host, cell in zip(host_cells, placement.per_learner_syncer_meshes)
    ]
    stacked = syncer_mesh.stack_fragments_on_syncer_mesh(per_cell, placement)
    for key, value in stacked.items():
      self.assertEqual(value.sharding.memory_kind, memory_kind)
      np.testing.assert_array_equal(np.asarray(value), np.stack([host[key] for host in host_cells]))
    for view in syncer_mesh.unstack_fragment_from_syncer_mesh(stacked, placement):
      self.assertEqual({v.sharding.memory_kind for v in view.values()}, {memory_kind})
    other = "pinned_host" if memory_kind == "device" else "device"
    moved = {key: jax.device_put(v, v.sharding.with_memory_kind(other)) for key, v in per_cell[1].items()}
    with self.assertRaisesRegex(
        ValueError, rf"Fragment 1\['a'\] .* in {other} memory; fragment 0 has .* in {memory_kind}"
    ):
      syncer_mesh.stack_fragments_on_syncer_mesh([per_cell[0], moved], placement)

  def test_repeated_stacking_does_not_retrace_or_recompile(self):
    learners, placement = _layout("sharded_cells")
    outer = fragment_transfer.move_fragment(_put(_random(self.rng), learners[0]), placement.stacked_syncer_mesh)

    def inputs():
      learner_0 = fragment_transfer.move_fragment(
          _put(_random(self.rng), learners[0]), placement.per_learner_syncer_meshes[0]
      )
      return [learner_0, syncer_mesh.unstack_fragment_from_syncer_mesh(outer, placement)[1]]

    syncer_mesh.stack_fragments_on_syncer_mesh(inputs(), placement)  # Compiles for both kinds of input.
    per_cell = inputs()
    with jax.log_compiles(), self.assertNoLogs("jax", level="WARNING"):
      stacked = syncer_mesh.stack_fragments_on_syncer_mesh(per_cell, placement)
    np.testing.assert_array_equal(np.asarray(stacked["b"])[0], np.asarray(per_cell[0]["b"]))

  def test_rejects_invalid_stack_inputs(self):
    learners, placement = _layout("sharded_cells")
    per_cell = [_put(_random(self.rng), placement.target_mesh_for_learner(i)) for i in range(2)]
    with self.assertRaisesRegex(ValueError, r"needs a stacked syncer placement"):
      syncer_mesh.stack_fragments_on_syncer_mesh(per_cell[:1], SyncerPlacement.from_cells(learners[:1]))
    with self.assertRaisesRegex(ValueError, r"Got 1 fragments to stack; the placement has 2 cells"):
      syncer_mesh.stack_fragments_on_syncer_mesh(per_cell[:1], placement)
    with self.assertRaisesRegex(ValueError, r"Fragment 0\['a'\] is on devices .*, not on its syncer cell"):
      syncer_mesh.stack_fragments_on_syncer_mesh(per_cell[::-1], placement)
    with self.assertRaisesRegex(ValueError, r"Fragment 1 has keys \['a'\]"):
      syncer_mesh.stack_fragments_on_syncer_mesh([per_cell[0], {"a": per_cell[1]["a"]}], placement)
    with self.assertRaisesRegex(ValueError, r"Fragment 1\['b'\] is float32\[12\]"):
      syncer_mesh.stack_fragments_on_syncer_mesh([per_cell[0], {**per_cell[1], "b": per_cell[1]["a"]}], placement)
    stacked_views = syncer_mesh.unstack_fragment_from_syncer_mesh(
        syncer_mesh.stack_fragments_on_syncer_mesh(per_cell, placement), placement
    )
    with self.assertRaisesRegex(ValueError, r"already sharded over 'diloco'"):
      syncer_mesh.stack_fragments_on_syncer_mesh(stacked_views, placement)
    with self.assertRaisesRegex(ValueError, r"not on the stacked syncer mesh"):
      syncer_mesh.unstack_fragment_from_syncer_mesh(per_cell[0], placement)


class ReshardTest(parameterized.TestCase):
  """Learner mesh (data=2, fsdp=2) to a compact submesh with "data" collapsed, and back."""

  def setUp(self):
    super().setUp()
    _skip_unless_devices(self)
    self.mesh = Mesh(np.array(jax.devices()[:_NUM_DEVICES]).reshape(2, 2), ("data", "fsdp"))
    self.compact = syncer_mesh.compact_submesh(self.mesh, ["data"])
    rng = np.random.default_rng(0)
    # A replicated-over-data transfer leaf, a 1-D leaf flattened over both axes, and a 2-D leaf sharded over both.
    self.specs = {"rep": P("fsdp"), "flat": P(("data", "fsdp")), "both": P("data", "fsdp")}
    self.host = {"rep": rng.normal(size=8), "flat": rng.normal(size=8), "both": rng.normal(size=(4, 8))}
    self.tree = {
        key: jax.device_put(np.float32(value), NamedSharding(self.mesh, self.specs[key]))
        for key, value in self.host.items()
    }

  def _targets(self, mesh):
    return {key: NamedSharding(mesh, spec) for key, spec in self.specs.items()}

  def test_compact_submesh_keeps_collapsed_axes_with_size_one(self):
    self.assertEqual(dict(self.compact.shape), {"data": 1, "fsdp": 2})
    self.assertEqual(_devices_of(self.compact), self.mesh.devices[0].tolist())
    with self.assertRaisesRegex(ValueError, r"Axes \['tensor'\] are not in mesh axes"):
      syncer_mesh.compact_submesh(self.mesh, ["tensor"])

  @parameterized.parameters(False, True)
  def test_matching_shardings_are_returned_as_is(self, use_pathways):
    # On CPU the Pathways reshard fails, so returning at all shows that it was not called.
    result = syncer_mesh.reshard_tree_explicit(self.tree, self._targets(self.mesh), use_pathways=use_pathways)
    self.assertIs(result, self.tree)

  def test_round_trip_through_compact_submesh_restores_values_and_shardings(self):
    compact = syncer_mesh.reshard_tree_explicit(self.tree, self._targets(self.compact), use_pathways=False)
    for key, value in compact.items():
      self.assertEqual(value.sharding, NamedSharding(self.compact, self.specs[key]))
      self.assertEqual(value.sharding.device_set, set(self.compact.devices.flat))
      np.testing.assert_array_equal(np.asarray(value), np.float32(self.host[key]))
    back = syncer_mesh.reshard_tree_explicit(compact, self._targets(self.mesh), use_pathways=False)
    for key, value in back.items():
      self.assertEqual(value.sharding, self.tree[key].sharding)
      self.assertFalse(value.sharding.is_fully_replicated)
      # Each device holds its own shard again, not a replica of the collapsed "data" axis.
      self.assertEqual(
          [shard.data.shape for shard in value.addressable_shards],
          [shard.data.shape for shard in self.tree[key].addressable_shards],
      )
      np.testing.assert_array_equal(np.asarray(value), np.float32(self.host[key]))
    self.assertFalse(any(v.is_deleted() for v in self.tree.values()))  # Sources are not donated.

  def test_pathways_path_reshards_only_moved_leaves_with_cached_plans(self):
    targets = {**self._targets(self.compact), "rep": self.tree["rep"].sharding}
    with mock.patch.object(
        syncer_mesh.pw_reshard, "reshard", side_effect=lambda x, s, **kwargs: jax.device_put(x, s)
    ) as pw_reshard:
      result = syncer_mesh.reshard_tree_explicit(self.tree, targets, use_pathways=True)
    pw_reshard.assert_called_once()
    (sources, destinations), kwargs = pw_reshard.call_args
    self.assertEqual(kwargs, {"donate": False, "cache_resharding_plans": True})
    self.assertEqual(destinations, [targets["both"], targets["flat"]])
    self.assertEqual(len(sources), 2)
    self.assertIs(result["rep"], self.tree["rep"])
    for key in ("both", "flat"):
      self.assertEqual(result[key].sharding, targets[key])
      np.testing.assert_array_equal(np.asarray(result[key]), np.float32(self.host[key]))

  def test_rejects_implicit_or_mismatched_targets(self):
    single = SingleDeviceSharding(jax.devices()[0])
    with self.assertRaisesRegex(ValueError, r"explicit NamedSharding targets"):
      syncer_mesh.reshard_tree_explicit(self.tree, {**self._targets(self.mesh), "rep": single}, use_pathways=False)
    with self.assertRaisesRegex(ValueError, r"target_shardings has structure"):
      syncer_mesh.reshard_tree_explicit(self.tree, self._targets(self.mesh)["rep"], use_pathways=False)
    with self.assertRaisesRegex(ValueError, r"needs jax.Array leaves, got ndarray"):
      syncer_mesh.reshard_tree_explicit({"rep": self.host["rep"]}, {"rep": single}, use_pathways=False)


if __name__ == "__main__":
  absltest.main()
