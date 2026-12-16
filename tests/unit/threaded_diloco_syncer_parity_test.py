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

"""Threaded DiLoCo trains alike on a dedicated syncer and on the colocated one (which `OracleTest` checks).

Each test trains the same learners (same layout, same data) under streaming DiLoCo with the colocated syncer and with a
dedicated one, and compares their final parameters: bit for bit, except on a stacked syncer whose K is not a power of
two, whose cross-cell sum rounds differently from the colocated plain mean (see `outer_step`). Runs whose devices CI's
4 CPU devices cannot hold (learners next to a compact syncer cell, smaller than a learner) run in a child process with
more CPU devices (`cpu_mesh_child`). TPU slice discovery is replaced by a mapping of the CPU devices to fake slices; on
CPU, num_slices counts them all.
"""

import contextlib
import dataclasses
import functools
import os
import shutil
import tempfile
import threading
from unittest import mock

from absl.testing import parameterized
import jax
import numpy as np

from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import outer_step
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.pre_train.train import main as train_main
from tests.unit.threaded_diloco_test import _host_leaves, _train_argv
from tests.utils import cpu_mesh_child

_OUT = "MAXTEXT_SYNCER_PARITY_OUT"  # Where a run writes its learners' final parameters.
_COMMON = (
    "steps=6",
    "num_diloco_fragments=3",
    "diloco_sync_period=3",
    "num_communication_overlapping_steps=1",
    "threaded_diloco_transport_timeout_seconds=60",
)
_DATA_2 = ("ici_data_parallelism=2", "ici_fsdp_parallelism=1")  # Learners of 2 devices, replicated over "data".
_FSDP_2 = ("ici_data_parallelism=1", "ici_fsdp_parallelism=2")
# The learner mesh axes (base.yml's mesh_axes without 'diloco'), for diloco_syncer_mesh_shape.
_LEARNER_AXES = ("data", "stage", "fsdp") + ("fsdp_transpose", "context", "context_usp_ulysses")
_LEARNER_AXES += ("context_autoregressive", "tensor", "tensor_sequence", "expert", "autoregressive")


def _mesh_shape(**sizes):
  return "[" + ",".join(str(sizes.get(axis, 1)) for axis in _LEARNER_AXES) + "]"


@dataclasses.dataclass(frozen=True)
class _Run:
  """A training run: its CPU devices, overrides, and for a dedicated syncer its fake slices (device indices)."""

  num_devices: int
  args: tuple[str, ...]
  slices: dict[int, tuple[int, ...]] | None = None
  collapsed_axes: tuple[str, ...] = ()  # The learner axes a compact syncer cell collapses.


def _stacked(num_learners, learner_devices, *args, collapsed=()):
  """One syncer cell of one device per learner, after the learners' devices (fake slice 0)."""
  slices = {0: tuple(range(learner_devices)), **{1 + i: (learner_devices + i,) for i in range(num_learners)}}
  syncer = (
      "diloco_syncer_device_type=tpu",
      f"diloco_syncer_slice_indices=[{','.join(str(1 + i) for i in range(num_learners))}]",
      f"diloco_syncer_mesh_shape={_mesh_shape()}",
      f"num_slices={1 + num_learners}",
  )
  return _Run(learner_devices + num_learners, (*args, *syncer), slices, collapsed)


def _single(learner_devices, syncer_devices, syncer_sizes, *args, collapsed=()):
  """One syncer slice of `syncer_devices` devices shared by both learners."""
  slices = {0: tuple(range(learner_devices)), 1: tuple(range(learner_devices, learner_devices + syncer_devices))}
  syncer = (
      "diloco_syncer_device_type=tpu",
      "diloco_syncer_slice_indices=[1]",
      f"diloco_syncer_mesh_shape={_mesh_shape(**syncer_sizes)}",
      "threaded_diloco_replicate_outer_step=false",
      "num_slices=2",
  )
  return _Run(learner_devices + syncer_devices, (*args, *syncer), slices, collapsed)


_RUNS = {
    # Learners of one device each.
    "colocated_k2": _Run(2, ()),
    "stacked_k2_push": _stacked(2, 2),
    "stacked_k2_pull": _stacked(2, 2, "diloco_endpoint_mode=pull"),
    "single_k2_push": _single(2, 2, {"fsdp": 2}),
    "single_k2_pull": _single(2, 2, {"fsdp": 2}, "diloco_endpoint_mode=pull"),
    "colocated_k3": _Run(3, ("ici_diloco_parallelism=3",)),
    "stacked_k3": _stacked(3, 3, "ici_diloco_parallelism=3"),
    # Learners of two devices each, next to compact syncer cells of one device (a single slice of two holds fsdp).
    "colocated_data": _Run(4, _DATA_2),
    "colocated_fsdp": _Run(4, _FSDP_2),
    "stacked_data": _stacked(2, 4, *_DATA_2, collapsed=("data",)),
    "stacked_fsdp": _stacked(2, 4, *_FSDP_2, "diloco_endpoint_mode=pull", collapsed=("fsdp",)),
    "single_data": _single(4, 2, {"fsdp": 2}, *_DATA_2, "diloco_endpoint_mode=pull", collapsed=("data",)),
    "single_fsdp": _single(4, 1, {}, *_FSDP_2, collapsed=("fsdp",)),
}


def _train(name):
  """Phase `name`: trains, checks how a dedicated syncer moved fragments, and saves the final parameters to `_OUT`."""
  run = _RUNS[name]
  devices = jax.devices()
  final, links, applied, stacked_steps, to_syncer, scatters = {}, [], [], [], [], []
  real_train, real_init = threaded_diloco._TrainLoop._train, threaded_diloco.OuterSyncer.__init__  # pylint: disable=protected-access
  real_apply, real_stacked = fragment_transfer.FragmentTransfer.apply, outer_step.stacked_weighted_nesterov_outer_step
  real_move, real_reshard = fragment_transfer.move_fragment, syncer_mesh.reshard_tree_explicit
  syncer_devices = set() if run.slices is None else {devices[i] for s in list(run.slices.values())[1:] for i in s}

  def train(loop, prefetch_future):
    real_train(loop, prefetch_future)
    final[loop.learner.learner_idx] = _host_leaves(loop._params())  # pylint: disable=protected-access

  def init(syncer, config, policy, syncer_links, *args):
    real_init(syncer, config, policy, syncer_links, *args)
    links.extend(syncer_links)

  def apply(transfer, params, fragment_idx, fragment):
    # Delivered with the learner's own transfer shardings, and applied without changing the params' shardings.
    expected = {key: value.sharding for key, value in transfer.extract(params, fragment_idx).items()}
    before = [leaf.sharding for leaf in jax.tree.leaves(params)]
    result = real_apply(transfer, params, fragment_idx, fragment)
    shardings = {key: value.sharding for key, value in fragment.items()}
    applied.append((shardings == expected, [leaf.sharding for leaf in jax.tree.leaves(result)] == before))
    return result

  def stacked_step(*args, **kwargs):
    stacked_steps.append(kwargs["plan"])
    return real_stacked(*args, **kwargs)

  def move(fragment, mesh):
    if set(mesh.devices.flat) <= syncer_devices:  # A copy to the syncer: from which devices?
      to_syncer.append(frozenset().union(*(value.devices() for value in fragment.values())))
    return real_move(fragment, mesh)

  def reshard(tree, targets, *, use_pathways):
    scatters.append((threading.current_thread().name, use_pathways))
    return real_reshard(tree, targets, use_pathways=use_pathways)

  with contextlib.ExitStack() as stack:
    for target, attribute, replacement in (
        (threaded_diloco._TrainLoop, "_train", train),  # pylint: disable=protected-access
        (threaded_diloco.OuterSyncer, "__init__", init),
        (fragment_transfer.FragmentTransfer, "apply", apply),
        (outer_step, "stacked_weighted_nesterov_outer_step", stacked_step),
        (fragment_transfer, "move_fragment", move),
        (syncer_mesh, "reshard_tree_explicit", reshard),
    ):
      stack.enter_context(mock.patch.object(target, attribute, replacement))
    if run.slices is not None:
      slices = {index: [devices[i] for i in members] for index, members in run.slices.items()}
      stack.enter_context(mock.patch.object(syncer_mesh, "tpu_devices_by_slice", return_value=slices))
    output_dir = tempfile.mkdtemp()
    stack.callback(shutil.rmtree, output_dir, ignore_errors=True)
    train_main(_train_argv(output_dir, *_COMMON, *run.args))

  assert sorted(final) == list(range(len(links))), sorted(final)
  if run.slices is not None:
    assert applied and set(applied) == {(True, True)}, applied
    assert bool(stacked_steps) == (len(run.slices) > 2), stacked_steps  # One cell per learner runs the stacked step.
    assert {link.collapsed_axes for link in links} == {run.collapsed_axes}, [link.collapsed_axes for link in links]
    # Only a compact cell's staging devices (a learner's CPU devices at index 0 of the collapsed axes) send to it.
    staging = {frozenset(syncer_mesh.compact_submesh(link.cpu_mesh, run.collapsed_axes).devices.flat) for link in links}
    assert to_syncer and set(to_syncer) <= staging, (to_syncer, staging)
    # Only the scatter back to the learners reshards, on their own threads (the syncer's never blocks on it), and with
    # `device_put` as enable_single_controller=false asks.
    assert bool(scatters) == bool(run.collapsed_axes), scatters
    assert all(thread.startswith("diloco_learner") and not pathways for thread, pathways in scatters), scatters
  np.savez(os.environ[_OUT], **{f"{i}{key}": value for i, leaves in final.items() for key, value in leaves})


_PHASES = {name: functools.partial(_train, name) for name in _RUNS}


class _ParityTestCase(parameterized.TestCase):
  """Runs phases of `_RUNS`, each on its own number of CPU devices, and compares their final parameters."""

  def setUp(self):
    super().setUp()
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  @staticmethod
  def _final_params(name, output_dir):
    path = os.path.join(output_dir, f"{name}.npz")
    with mock.patch.dict(os.environ, {_OUT: path}):
      cpu_mesh_child.run_phase(__file__, name, _PHASES, num_devices=_RUNS[name].num_devices)
    with np.load(path) as arrays:
      return dict(arrays)

  def _assert_bitwise_equal(self, got, want):
    self.assertEqual(sorted(got), sorted(want))
    for key, value in want.items():
      self.assertEqual(got[key].tobytes(), value.tobytes(), key)


class OneDeviceLearnersParityTest(_ParityTestCase):
  """Learners of one device: a dedicated syncer of K = 2 on CI's 4 devices, against the colocated syncer on 2."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.reference_dir = tempfile.mkdtemp()
    cls.reference = cls._final_params("colocated_k2", cls.reference_dir)

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.reference_dir, ignore_errors=True)
    super().tearDownClass()

  @parameterized.named_parameters(
      ("stacked_push", "stacked_k2_push"),
      ("stacked_pull", "stacked_k2_pull"),
      ("single_push", "single_k2_push"),
      ("single_pull", "single_k2_pull"),
  )
  def test_matches_the_colocated_syncer_bitwise(self, name):
    self._assert_bitwise_equal(self._final_params(name, self.output_dir), self.reference)


class StackedSyncerRoundingTest(_ParityTestCase):

  def test_stacked_k3_matches_the_colocated_syncer_up_to_rounding(self):
    # K = 3 is not a power of two: the stacked weighted mean (a cross-cell sum, then a division) and the colocated plain
    # mean (`fragment_transfer.nesterov_outer_step`) may round differently in the last bit, and training carries it on.
    want = self._final_params("colocated_k3", self.output_dir)
    got = self._final_params("stacked_k3", self.output_dir)
    self.assertEqual(sorted(got), sorted(want))
    for key, value in want.items():
      np.testing.assert_allclose(got[key], value, rtol=1e-5, atol=1e-6, err_msg=key)


class CompactSyncerParityTest(_ParityTestCase):
  """Learners of two devices next to compact syncer cells, in a child process with 5 or 6 CPU devices."""

  @parameterized.named_parameters(
      ("stacked_data_collapsed", "stacked_data", "colocated_data"),
      ("stacked_fsdp_collapsed", "stacked_fsdp", "colocated_fsdp"),
      ("single_data_collapsed", "single_data", "colocated_data"),
      ("single_fsdp_collapsed", "single_fsdp", "colocated_fsdp"),
  )
  def test_matches_the_colocated_syncer_bitwise(self, name, reference):
    want = self._final_params(reference, self.output_dir)
    self._assert_bitwise_equal(self._final_params(name, self.output_dir), want)


if __name__ == "__main__":
  cpu_mesh_child.main(_PHASES)
