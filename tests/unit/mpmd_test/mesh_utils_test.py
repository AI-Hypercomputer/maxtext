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

"""Tests for the MPMD pipeline's stage meshes, on CPU devices and fake TPU coordinates."""

# pylint: disable=protected-access

import dataclasses
import re
import unittest

import jax
from jax.sharding import AbstractMesh
from jax.sharding import AxisType
from jax.sharding import Mesh
import numpy as np
import pytest

from maxtext.experimental.mpmd.partir import mesh_utils as mu

# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_partir_mesh_utils_test")


def cpu_devices(count):
  """The first `count` CPU devices, or a skip when there are fewer."""
  devices = jax.devices("cpu")
  if len(devices) < count:
    raise unittest.SkipTest(f"needs {count} CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count={count})")
  return devices[:count]


@dataclasses.dataclass(frozen=True)
class FakeTpu:
  id: int
  coords: tuple[int, int, int]
  core_on_chip: int = 0
  slice_index: int = 0


def grid(x, y, z, slice_index=0):
  """Fake chips of an x*y*z box, host by host (2x2 tiles), like jax.devices() lists them."""
  devs = []
  for hz in range(z):
    for hy in range(0, y, 2):
      for hx in range(0, x, 2):
        for dy in range(min(2, y)):
          for dx in range(min(2, x)):
            devs.append(FakeTpu(100_000 * (slice_index + 1) + len(devs), (hx + dx, hy + dy, hz), slice_index=slice_index))
  return devs


class StageMeshTest(unittest.TestCase):

  def test_cpu_devices_split_contiguously(self):
    devices = cpu_devices(4)
    topo = mu.create_stage_meshes(devices, num_stages=2)
    self.assertEqual(topo.devices_per_stage, 2)
    self.assertEqual(topo.fsdp_size, 2)
    self.assertEqual(list(topo.meshes), ["m0", "m1"])
    self.assertEqual(topo.meshes["m0"].axis_names, ("fsdp",))
    self.assertEqual([d.id for d in topo.meshes["m0"].devices.flat], [d.id for d in devices[:2]])
    flat = [d for m in topo.meshes.values() for d in m.devices.flat]
    self.assertEqual(sorted(d.id for d in flat), sorted(d.id for d in devices))

  def test_expert_axis(self):
    devices = cpu_devices(4)
    topo = mu.create_stage_meshes(devices, num_stages=1, expert_size=2)
    self.assertEqual(topo.meshes["m0"].axis_names, ("fsdp", "expert"))
    self.assertEqual(dict(topo.meshes["m0"].shape), {"fsdp": 2, "expert": 2})
    self.assertEqual(topo.data_parallel_size, 4)
    with self.assertRaisesRegex(ValueError, "divisible by num_stages"):
      mu.create_stage_meshes(devices, num_stages=3)
    with self.assertRaisesRegex(ValueError, "exceeds"):
      mu.create_stage_meshes(devices, num_stages=2, fsdp_size=2, expert_size=2)

  def test_4x4x4_stages_are_whole_host_subcubes(self):
    """64 chips into 4 stages: each a 2x2x4 sub-cube (an XLA-supported 3D subslice)."""
    stages = mu._partition_grid_into_stages(np.asarray(grid(4, 4, 4), dtype=object), 4)
    self.assertEqual(len(stages), 4)
    for stage in stages:
      xs, ys, zs = zip(*(d.coords for d in stage))
      box = (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1)
      self.assertEqual(box, (2, 2, 4))
      self.assertEqual(min(xs) % 2, 0)
      self.assertEqual(min(ys) % 2, 0)

  def test_2x2x2_v5p16_two_stages_per_host(self):
    """The v5p-16 run on 2026-10-15 (pathways demo): stages 0-1 on host z=0, 2-3 on z=1."""
    stages = mu._partition_grid_into_stages(np.asarray(grid(2, 2, 2), dtype=object), 4)
    for index, stage in enumerate(stages):
      self.assertEqual({d.coords[2] for d in stage}, {index // 2})

  def test_consecutive_stages_are_neighbours(self):
    """The stage blocks follow a snake: each stage's box touches the next one's (a 4x4 v6e-16 in four
    2x2 hosts, a 4x4x4 cube in eight 2x2x2 blocks, 2x2x2 in four 1x2x1 halves)."""

    def box(stage):
      xs, ys, zs = zip(*(d.coords for d in stage))
      return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))

    def touching(a, b):  # boxes share a face: adjacent (gap 1) along one axis, overlapping along the others
      gaps = [max(lo2 - hi1, lo1 - hi2) for (lo1, hi1), (lo2, hi2) in zip(a, b)]
      return gaps.count(1) == 1 and all(g <= 0 for g in gaps if g != 1)

    for shape, num_stages in (((4, 4, 1), 4), ((4, 4, 4), 8), ((2, 2, 2), 4), ((4, 4, 4), 4)):
      stages = mu._partition_grid_into_stages(np.asarray(grid(*shape), dtype=object), num_stages)
      boxes = [box(stage) for stage in stages]
      for s in range(num_stages - 1):
        self.assertTrue(touching(boxes[s], boxes[s + 1]), (shape, num_stages, s, boxes[s], boxes[s + 1]))
    self.assertEqual(
        mu._snake_order_blocks(2, 2, 2),
        [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1)],
    )

  def test_stages_never_straddle_slices(self):
    """Every slice's chips share coordinates: two v5p-16 slices into 4 stages put stages 0-1 on
    slice 0 and 2-3 on slice 1, each a whole host as on one slice, instead of mixing both
    slices into every stage."""
    devices = grid(2, 2, 2, slice_index=0) + grid(2, 2, 2, slice_index=1)
    topo = mu.create_stage_meshes(devices, num_stages=4)
    for index, mesh in enumerate(topo.meshes.values()):
      self.assertEqual({d.slice_index for d in mesh.devices.flat}, {index // 2})
      self.assertEqual({d.coords[2] for d in mesh.devices.flat}, {index % 2})
    # More slices than stages: each stage holds whole slices.
    devices = [d for i in range(4) for d in grid(2, 2, 2, slice_index=i)]
    topo = mu.create_stage_meshes(devices, num_stages=2)
    self.assertEqual([sorted({d.slice_index for d in m.devices.flat}) for m in topo.meshes.values()], [[0, 1], [2, 3]])
    with self.assertRaisesRegex(ValueError, "straddles"):
      mu.create_stage_meshes([d for i in range(3) for d in grid(2, 2, 2, slice_index=i)], num_stages=4)

  def test_supported_subslices(self):
    self.assertTrue(mu._is_supported_3d_subslice(2, 2, 4))
    self.assertTrue(mu._is_supported_3d_subslice(4, 4, 8))
    self.assertFalse(mu._is_supported_3d_subslice(1, 4, 4))


class BatchSplitMeshTest(unittest.TestCase):

  def test_data_fsdp_expert_with_size_one_axes_kept(self):
    """MaxText's batch-split schedule names data, fsdp and expert in its shard_maps, so a stage mesh keeps all three
    (data of size 1); the devices are split into stages as without the flag."""
    devices = cpu_devices(4)
    for num_stages, fsdp, expert, want_fsdp in ((1, 2, 2, 2), (1, -1, 2, 2), (2, 2, 1, 2), (2, 1, 2, 1), (2, -1, 2, 1)):
      with self.subTest(num_stages=num_stages, fsdp=fsdp, expert=expert):
        topo = mu.create_stage_meshes(devices, num_stages, fsdp_size=fsdp, expert_size=expert, batch_split=True)
        per_stage = len(devices) // num_stages
        self.assertEqual(topo.axis_names, ("data", "fsdp", "expert"))
        self.assertEqual(
            (topo.devices_per_stage, topo.fsdp_size, topo.expert_size, topo.tensor_size, topo.data_parallel_size),
            (per_stage, want_fsdp, expert, 1, per_stage),
        )
        self.assertEqual(list(topo.meshes), [f"m{index}" for index in range(num_stages)])
        for index, mesh in enumerate(topo.meshes.values()):
          self.assertEqual(dict(mesh.shape), {"data": 1, "fsdp": want_fsdp, "expert": expert})
          stage_devices = devices[per_stage * index : per_stage * (index + 1)]
          self.assertEqual([d.id for d in mesh.devices.flat], [d.id for d in stage_devices])
          self.assertEqual(mu.data_parallel_size(mesh), per_stage)
          self.assertTrue(mu.is_batch_split_mesh(mesh))
          self.assertTrue(mu.is_batch_split_mesh(mesh.abstract_mesh))

  def test_tpu_stages_keep_their_sub_boxes(self):
    """On TPU chips a batch-split stage holds the devices of the stage without the flag, in the same (row-major
    sub-box) order, only reshaped: two stages of a 2x2x2 box get one 2x2 host each."""
    chips = grid(2, 2, 2)
    split = mu.create_stage_meshes(chips, num_stages=2, expert_size=2, batch_split=True)
    plain = mu.create_stage_meshes(chips, num_stages=2, expert_size=2)
    for index, (name, mesh) in enumerate(split.meshes.items()):
      self.assertEqual(mesh.devices.shape, (1, 2, 2))
      self.assertEqual(list(mesh.devices.flat), list(plain.meshes[name].devices.flat))
      self.assertEqual({d.coords[2] for d in mesh.devices.flat}, {index})

  def test_without_it_the_meshes_are_unchanged(self):
    """Without --batch_split a stage mesh drops its size-1 axes (keeping fsdp if none is left) and has no data axis."""
    devices = cpu_devices(4)
    for num_stages, fsdp, expert, shape in (
        (1, 2, 2, {"fsdp": 2, "expert": 2}),
        (1, 4, 1, {"fsdp": 4}),
        (1, 1, 4, {"expert": 4}),
        (1, 2, 1, {"fsdp": 2, "tensor": 2}),
        (1, 1, 1, {"tensor": 4}),
        (2, 1, 2, {"expert": 2}),
    ):
      with self.subTest(num_stages=num_stages, fsdp=fsdp, expert=expert):
        topo = mu.create_stage_meshes(devices, num_stages, fsdp_size=fsdp, expert_size=expert)
        self.assertEqual(topo, mu.create_stage_meshes(devices, num_stages, fsdp, expert, batch_split=False))
        self.assertEqual(len(topo.meshes), num_stages)
        for mesh in topo.meshes.values():
          self.assertEqual(dict(mesh.shape), shape)
          self.assertFalse(mu.is_batch_split_mesh(mesh))
          self.assertFalse(mu.is_batch_split_mesh(mesh.abstract_mesh))
    one_device = mu.create_stage_meshes(devices, num_stages=4).meshes["m0"]
    self.assertEqual(dict(one_device.shape), {"fsdp": 1})
    self.assertFalse(mu.is_batch_split_mesh(one_device))

  def test_refuses_tensor_parallelism_and_single_device_stages(self):
    """The schedule has no tensor axis, so fsdp x expert must be the whole stage, and it does not run on 1 device."""
    devices = cpu_devices(4)
    for num_stages, fsdp, expert in ((1, 1, 1), (1, 2, 1), (1, 1, 2), (2, 1, 1)):
      with self.subTest(num_stages=num_stages, fsdp=fsdp, expert=expert):
        with self.assertRaisesRegex(
            ValueError,
            rf"--batch_split has no tensor parallelism: fsdp_size x expert_size \({fsdp} x {expert}\) must use all"
            rf" {len(devices) // num_stages} devices of a stage",
        ):
          mu.create_stage_meshes(devices, num_stages, fsdp_size=fsdp, expert_size=expert, batch_split=True)
    for num_devices, num_stages in ((2, 2), (4, 4)):
      with self.subTest(num_devices=num_devices, num_stages=num_stages):
        with self.assertRaisesRegex(ValueError, "--batch_split needs at least 2 devices a stage"):
          mu.create_stage_meshes(devices[:num_devices], num_stages=num_stages, batch_split=True)

  def test_refuses_a_stage_of_several_slices(self):
    """A stage of several slices would join them over its fsdp or expert axis, over which MaxText's batch-split layer
    gathers in every microbatch: with more slices than stages create_stage_meshes refuses, where without --batch_split
    each stage would hold whole slices. With as many stages as slices, or more, each stage is on one slice."""
    four_slices = [d for i in range(4) for d in grid(2, 2, 2, slice_index=i)]
    for num_stages, expert in ((1, 1), (2, 1), (2, 2)):
      with self.subTest(num_stages=num_stages, expert=expert):
        message = f"--batch_split with 4 slices and {num_stages} stages would give a stage several slices"
        with self.assertRaisesRegex(ValueError, re.escape(message)):
          mu.create_stage_meshes(four_slices, num_stages, expert_size=expert, batch_split=True)
        plain = mu.create_stage_meshes(four_slices, num_stages, expert_size=expert)
        self.assertEqual(
            [len({d.slice_index for d in m.devices.flat}) for m in plain.meshes.values()], [4 // num_stages] * num_stages
        )
    for num_stages in (4, 8):
      with self.subTest(num_stages=num_stages):
        topo = mu.create_stage_meshes(four_slices, num_stages, expert_size=2, batch_split=True)
        self.assertEqual(topo.axis_names, ("data", "fsdp", "expert"))
        self.assertEqual(
            [sorted({d.slice_index for d in m.devices.flat}) for m in topo.meshes.values()],
            [[stage * 4 // num_stages] for stage in range(num_stages)],
        )


class ExplicitMeshTest(unittest.TestCase):
  """--shard_mode=explicit: create_stage_meshes(explicit=True) makes every axis of every stage mesh Explicit."""

  def test_every_axis_is_explicit_and_nothing_else_changes(self):
    """The same stages, axes, sizes and devices as without it; only the axis types differ (Auto by default)."""
    devices = cpu_devices(4)
    for num_stages, fsdp, expert in ((1, 2, 2), (1, 4, 1), (1, 1, 4), (1, 2, 1), (1, 1, 1), (2, -1, 2), (4, -1, 1)):
      with self.subTest(num_stages=num_stages, fsdp=fsdp, expert=expert):
        auto = mu.create_stage_meshes(devices, num_stages, fsdp_size=fsdp, expert_size=expert)
        explicit = mu.create_stage_meshes(devices, num_stages, fsdp_size=fsdp, expert_size=expert, explicit=True)
        self.assertEqual(auto, mu.create_stage_meshes(devices, num_stages, fsdp, expert, explicit=False))
        self.assertEqual(dataclasses.replace(explicit, meshes={}), dataclasses.replace(auto, meshes={}))
        self.assertEqual(list(explicit.meshes), list(auto.meshes))
        for name, mesh in explicit.meshes.items():
          plain = auto.meshes[name]
          self.assertEqual((mesh.axis_names, dict(mesh.shape)), (plain.axis_names, dict(plain.shape)))
          self.assertEqual([d.id for d in mesh.devices.flat], [d.id for d in plain.devices.flat])
          self.assertEqual(mesh.axis_types, (AxisType.Explicit,) * len(mesh.axis_names))
          self.assertEqual(plain.axis_types, (AxisType.Auto,) * len(plain.axis_names))
          for stage_mesh, want in ((mesh, True), (plain, False)):
            self.assertIs(mu.is_explicit_mesh(stage_mesh), want)
            self.assertIs(mu.is_explicit_mesh(stage_mesh.abstract_mesh), want)

  def test_tpu_stages_keep_their_sub_boxes(self):
    """On TPU chips an explicit stage holds the devices it holds under auto, in the same order."""
    chips = grid(2, 2, 2)
    for batch_split in (False, True):
      with self.subTest(batch_split=batch_split):
        explicit = mu.create_stage_meshes(chips, 2, expert_size=2, batch_split=batch_split, explicit=True)
        auto = mu.create_stage_meshes(chips, 2, expert_size=2, batch_split=batch_split)
        for name, mesh in explicit.meshes.items():
          self.assertEqual(list(mesh.devices.flat), list(auto.meshes[name].devices.flat))
          self.assertTrue(mu.is_explicit_mesh(mesh))

  def test_batch_split_meshes_are_explicit_too(self):
    """A batch-split stage mesh (data x fsdp x expert, its size-1 axes kept) gets every axis Explicit, data included."""
    devices = cpu_devices(4)
    for num_stages, fsdp, expert in ((1, 2, 2), (2, -1, 1), (2, 1, 2)):
      with self.subTest(num_stages=num_stages, fsdp=fsdp, expert=expert):
        kwargs = {"fsdp_size": fsdp, "expert_size": expert, "batch_split": True}
        explicit = mu.create_stage_meshes(devices, num_stages, **kwargs, explicit=True)
        auto = mu.create_stage_meshes(devices, num_stages, **kwargs)
        for name, mesh in explicit.meshes.items():
          self.assertEqual(mesh.axis_names, ("data", "fsdp", "expert"))
          self.assertEqual(dict(mesh.shape), dict(auto.meshes[name].shape))
          self.assertEqual(mesh.axis_types, (AxisType.Explicit,) * 3)
          self.assertTrue(mu.is_explicit_mesh(mesh))
          self.assertTrue(mu.is_batch_split_mesh(mesh))
          self.assertFalse(mu.is_explicit_mesh(auto.meshes[name]))

  def test_is_explicit_mesh(self):
    """Only a mesh whose every axis is Explicit, concrete or abstract: not one with an Auto or Manual axis, a mesh
    without axes (an array's outside any mesh), or something that is not a mesh."""
    devices = np.asarray(cpu_devices(4)).reshape(2, 2)
    explicit, auto, manual = AxisType.Explicit, AxisType.Auto, AxisType.Manual
    for axis_types, want in (
        ((explicit, explicit), True),
        ((explicit, auto), False),
        ((auto, explicit), False),
        ((explicit, manual), False),
        ((auto, auto), False),
        ((manual, manual), False),
    ):
      with self.subTest(axis_types=axis_types):
        mesh = Mesh(devices, ("fsdp", "expert"), axis_types=axis_types)
        self.assertIs(mu.is_explicit_mesh(mesh), want)
        self.assertIs(mu.is_explicit_mesh(mesh.abstract_mesh), want)
    self.assertIs(mu.is_explicit_mesh(AbstractMesh((), ())), False)
    self.assertIs(mu.is_explicit_mesh(jax.typeof(np.zeros(2)).sharding.mesh), False)
    self.assertIs(mu.is_explicit_mesh(None), False)


class AssignmentTest(unittest.TestCase):

  def test_uniform_and_asymmetric(self):
    a = mu.create_name_to_mesh_assignment(num_layers=8, num_stages=4)
    self.assertEqual([a[mu.layer_name(i)] for i in range(8)], ["m0", "m0", "m1", "m1", "m2", "m2", "m3", "m3"])
    self.assertEqual((a["embed"], a["unembed"]), ("m0", "m3"))
    self.assertEqual((a["pre_m2"], a["post_m2"]), ("m2", "m2"))
    b = mu.create_name_to_mesh_assignment(num_layers=8, num_stages=2, stage_layer_counts=(3, 5))
    self.assertEqual([b[mu.layer_name(i)] for i in range(8)], ["m0"] * 3 + ["m1"] * 5)

  def test_circular(self):
    a = mu.create_name_to_mesh_assignment(num_layers=8, num_stages=2, num_repeats=2)
    self.assertEqual([a[mu.layer_name(i)] for i in range(8)], ["m0", "m0", "m1", "m1", "m0", "m0", "m1", "m1"])
    s = mu.create_name_to_stage_assignment(num_layers=8, num_stages=2, num_repeats=2)
    self.assertEqual([s[mu.layer_name(i)] for i in range(8)], [0, 0, 1, 1, 2, 2, 3, 3])
    # pre/post computations get their own stage ids, so Shardy does not merge them into a call.
    self.assertEqual(len({s["pre_m0"], s["post_m0"], s["embed"]}), 3)


if __name__ == "__main__":
  unittest.main()
