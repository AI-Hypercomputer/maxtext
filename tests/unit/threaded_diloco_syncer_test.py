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

"""Unit tests for threaded DiLoCo with a dedicated outer syncer (`diloco_syncer_device_type` 'tpu' or 'cpu').

On CI's 4 CPU devices, two learners train on one device each (CPU:0 and CPU:1) next to either one syncer cell per
learner (CPU:2 and CPU:3, stacked) or a single syncer slice of both (CPU:2 and CPU:3). TPU slice discovery is replaced
by a mapping of the CPU devices to fake slices.
"""

import collections
import functools
import re
import shutil
import tempfile
import threading
import time
from unittest import mock

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.configs.types import OuterMergeMethod
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import outer_step
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.decoupled.deferred_message import MaterializedMessage
from maxtext.trainers.diloco.decoupled.mailbox import InterThreadChannel, MailboxAborted
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.pre_train.train import main as train_main
from maxtext.utils import maxtext_utils
from tests.unit.threaded_diloco_minimum_ready_test import _FakeClock, _handshake, _MINIMUM_READY, _QuorumRun, _watchdog
from tests.unit.threaded_diloco_test import _assert_matches_streaming_reference, _config, _in_thread, _Learners
from tests.unit.threaded_diloco_test import _RecordingMailbox, _run_with_replaced_update, _train_argv

_ALL_REDUCE = re.compile(r"\ball-reduce(?:-start)?\(")  # A combined (tuple-shaped) all-reduce counts once.
_ALL_GATHER = re.compile(r"\ball-gather(?:-start)?\(")
# Dedicated syncer placements on 4 CPU devices: the devices (by index) of each fake slice, the syncer slices, the
# syncer mesh sizes (1 on the axes not named) and num_slices, which counts every slice of the "job".
_PLACEMENTS = {
    "stacked": ({0: (0,), 1: (1,), 2: (2,), 3: (3,)}, [2, 3], {}, 3),
    "single": ({0: (0,), 1: (1,), 2: (2, 3)}, [2], {"fsdp": 2}, 2),
}


def _skip_unless_four_devices(test):
  if jax.device_count() < 4:
    test.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")


@functools.cache
def _learner_axes():
  return tuple(axis for axis in _config().mesh_axes if axis != "diloco")


def _syncer_overrides(name):
  """The config overrides of placement `name`."""
  _, indices, sizes, num_slices = _PLACEMENTS[name]
  return {
      "diloco_syncer_device_type": "tpu",
      "diloco_syncer_slice_indices": indices,
      "diloco_syncer_mesh_shape": [sizes.get(axis, 1) for axis in _learner_axes()],
      "threaded_diloco_replicate_outer_step": len(indices) > 1,
      "num_slices": num_slices,
  }


def _syncer_argv(name):
  return [
      f"{key}={str(value).lower() if isinstance(value, bool) else str(value).replace(' ', '')}"
      for key, value in _syncer_overrides(name).items()
  ]


def _slices(name):
  devices = jax.devices()
  return {index: [devices[i] for i in members] for index, members in _PLACEMENTS[name][0].items()}


def _fake_tpu_slices(test, name):
  """Makes TPU slice discovery find the fake slices of placement `name`."""
  test.enter_context(mock.patch.object(syncer_mesh, "tpu_devices_by_slice", return_value=_slices(name)))


def _devices(tree):
  return set().union(*(leaf.devices() for leaf in jax.tree.leaves(tree)))


class PlacementTest(parameterized.TestCase):
  """Where the learners and a dedicated syncer run."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    self.d = jax.devices()

  def _build(self, name, **overrides):
    _fake_tpu_slices(self, name)
    return threaded_diloco.build_placement(_config(**{**_syncer_overrides(name), **overrides}))

  @parameterized.parameters("stacked", "single")
  def test_learners_train_on_every_device_but_the_syncers(self, name):
    links, placement = self._build(name)
    d = self.d
    self.assertEqual([link.mesh.devices.flatten().tolist() for link in links], [[d[0]], [d[1]]])
    cells = [cell.devices.flatten().tolist() for cell in placement.per_learner_syncer_meshes]
    self.assertEqual(cells, [[d[2]], [d[3]]] if name == "stacked" else [[d[2], d[3]]])
    self.assertEqual(placement.is_stacked, name == "stacked")
    self.assertEqual([link.collapsed_axes for link in links], [(), ()])  # No cell is smaller than a learner.

  def test_a_syncer_sharing_a_learners_devices_is_rejected(self):
    # Were the syncer slices left in the learners' mesh, the placement would refuse them.
    real = maxtext_utils.get_mesh_from_config
    self.enter_context(
        mock.patch.object(threaded_diloco.maxtext_utils, "get_mesh_from_config", lambda config, devices: real(config))
    )
    with self.assertRaisesRegex(ValueError, r"syncer slice 2 and learner 1 share device .*; they must be disjoint"):
      self._build("single")

  def test_a_syncer_on_a_learners_colocated_cpus_is_rejected(self):
    real, d = threaded_diloco.colocated_python.colocated_cpu_devices, self.d

    def colocated(mesh):  # As if CPU:3, a syncer device, were on learner 1's hosts.
      return (
          Mesh(np.array([d[3]]).reshape(mesh.devices.shape), mesh.axis_names) if d[1] in mesh.devices.flat else real(mesh)
      )

    self.enter_context(mock.patch.object(threaded_diloco.colocated_python, "colocated_cpu_devices", colocated))
    with self.assertRaisesRegex(ValueError, r"syncer devices \[.*3\)\] are colocated CPU devices of learners"):
      self._build("single")

  def test_an_unknown_syncer_slice_is_rejected(self):
    slices = {i: [device] for i, device in enumerate(self.d[:2])}
    self.enter_context(mock.patch.object(syncer_mesh, "tpu_devices_by_slice", return_value=slices))
    with self.assertRaisesRegex(ValueError, r"Syncer slices \[2\] are not among the tpu slices \[0, 1\]"):
      threaded_diloco.build_placement(_config(**_syncer_overrides("single")))

  def test_cpu_syncer_slices_are_cpu_devices_with_a_slice_index(self):
    # The CPU backend's devices have none: CPU-only syncer slices are unverified on Cloud Pathways.
    config = _config(diloco_syncer_device_type="cpu", diloco_syncer_slice_indices=[2, 3])
    with self.assertRaisesRegex(ValueError, "no CPU devices with a slice index"):
      threaded_diloco.build_placement(config)


class SyncerLinkTest(parameterized.TestCase):
  """Moving fragments to a compact syncer cell and its results back."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    d = jax.devices()
    self.learner = Mesh(np.array(d[:2]).reshape(2, 1), ("data", "fsdp"))
    self.cell = Mesh(np.array(d[2:3]).reshape(1, 1), ("data", "fsdp"))

  def test_compact_round_trip_restores_values_and_shardings(self):
    link = threaded_diloco.SyncerLink(self.learner, self.learner, self.cell, use_pathways=False)
    self.assertEqual(link.collapsed_axes, ("data",))
    specs = {"sharded": P("data"), "replicated": P(), "both": P(("fsdp", "data"))}
    host = {key: np.arange(8, dtype=np.float32) + i for i, key in enumerate(specs)}
    fragment = {key: jax.device_put(host[key], NamedSharding(self.learner, spec)) for key, spec in specs.items()}
    reshards, real = [], syncer_mesh.reshard_tree_explicit

    def reshard(tree, targets, *, use_pathways):
      reshards.append((_devices(tree), {t.mesh.devices.size for t in targets.values()}, use_pathways))
      return real(tree, targets, use_pathways=use_pathways)

    self.enter_context(mock.patch.object(syncer_mesh, "reshard_tree_explicit", reshard))
    on_syncer = link.to_syncer(fragment, self.cell)
    back = link.to_learner(on_syncer)
    d = jax.devices()
    # Collapsed on the learner's devices at data index 0, and scattered back from them over the whole learner mesh.
    self.assertEqual(reshards, [({d[0], d[1]}, {1}, False), ({d[0]}, {2}, False)])
    for key, spec in specs.items():
      self.assertEqual(on_syncer[key].sharding, NamedSharding(self.cell, spec))
      self.assertEqual(back[key].sharding, fragment[key].sharding)  # Not replicated over the collapsed axis.
      np.testing.assert_array_equal(np.asarray(back[key]), host[key])
    self.assertEqual(back["sharded"].addressable_shards[0].data.shape, (4,))

  def test_a_full_size_cell_gets_fragments_directly(self):
    cell = Mesh(np.array(jax.devices()[2:4]).reshape(2, 1), ("data", "fsdp"))
    link = threaded_diloco.SyncerLink(self.learner, self.learner, cell, use_pathways=True)  # Never reshards.
    fragment = {"w": jax.device_put(np.ones(8, np.float32), NamedSharding(self.learner, P("data")))}
    self.assertEqual(link.collapsed_axes, ())
    on_syncer = link.to_syncer(fragment, cell)
    self.assertEqual(on_syncer["w"].sharding, NamedSharding(cell, P("data")))
    self.assertEqual(link.to_learner(on_syncer)["w"].sharding, fragment["w"].sharding)


class DedicatedSyncerTest(parameterized.TestCase):
  """Drives a dedicated syncer with hand-made learner envelopes and checks it against NumPy references."""

  def setUp(self):
    """Learners on CPU:0 and CPU:1; records every copy of a learner's fragment to the syncer (`moved`)."""
    super().setUp()
    _skip_unless_four_devices(self)
    self.d = jax.devices()
    self.meshes = [Mesh(np.array([self.d[i]]), ("fsdp",)) for i in range(2)]
    self.moved = []  # (learner, syncer devices) of every fragment copied to the syncer.
    real_to_syncer = threaded_diloco.SyncerLink.to_syncer

    def to_syncer(link, fragment, mesh):
      self.moved.append((self.meshes.index(link.mesh), frozenset(mesh.devices.flat)))
      return real_to_syncer(link, fragment, mesh)

    self.enter_context(mock.patch.object(threaded_diloco.SyncerLink, "to_syncer", to_syncer))

  def _fragment(self, learner, value):
    return {"w": jax.device_put(jnp.full((8,), value, jnp.float32), NamedSharding(self.meshes[learner], P("fsdp")))}

  def _syncer(self, name, **overrides):
    """A syncer of placement `name` for learners on CPU:0 and CPU:1 (on CPU, also their colocated CPU meshes)."""
    _, indices, sizes, _ = _PLACEMENTS[name]
    placement = syncer_mesh.build_syncer_placement(
        self.meshes, "tpu", indices, [sizes.get("fsdp", 1)], slice_devices=_slices(name)
    )
    links = [
        threaded_diloco.SyncerLink(mesh, mesh, placement.target_mesh_for_learner(i), use_pathways=False)
        for i, mesh in enumerate(self.meshes)
    ]
    # The timeout is per the fake clock the test advances.
    config = _config(**{**_syncer_overrides(name), **overrides, "threaded_diloco_transport_timeout_seconds": 1e6})
    clock = _FakeClock()
    channel = InterThreadChannel(2, clock_fn=clock)
    channel.to_learner = tuple(_RecordingMailbox(mailbox) for mailbox in channel.to_learner)
    syncer = threaded_diloco.OuterSyncer(config, links, placement, channel, threaded_diloco.TransferLayoutCheck())
    _watchdog(self, channel)
    return config, clock, channel, syncer

  def _cells(self, name):
    """Per learner, the syncer devices it is merged and served on."""
    return [{self.d[2]}, {self.d[3]}] if name == "stacked" else [{self.d[2], self.d[3]}] * 2

  def _spy_outer_steps(self, syncer):
    """Records, per outer step, which slots held the outer state, and the stacked steps' inputs and executables."""
    slots, stacked_inputs, jitted = [], [], set()
    real_stack, real_stacked = syncer_mesh.stack_fragments_on_syncer_mesh, outer_step.stacked_weighted_nesterov_outer_step
    real_weighted, real_jit = outer_step.weighted_nesterov_outer_step, outer_step._jit_step  # pylint: disable=protected-access

    def stack(per_cell, placement):
      # A slot aliases the outer state on its own cell: it is the cell's replica, not a copy.
      outer = {s.data.unsafe_buffer_pointer() for f in syncer._outer.values() for s in f["w"].addressable_shards}  # pylint: disable=protected-access
      shards = [fragment["w"].addressable_shards for fragment in per_cell]
      self.assertEqual([{s.device for s in cell} for cell in shards], self._cells("stacked"))
      slots.append(tuple(cell[0].data.unsafe_buffer_pointer() in outer for cell in shards))
      return real_stack(per_cell, placement)

    def stacked_step(outer, trace, stacked, weights, **kwargs):
      abstract = jax.tree.map(
          lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), (outer, trace, stacked)
      )
      stacked_inputs.append((abstract, np.array(weights), kwargs))
      return real_stacked(outer, trace, stacked, weights, **kwargs)

    def weighted_step(outer, trace, learner_fragments, weights, **kwargs):
      slots.append(tuple(fragment is outer for fragment in learner_fragments))
      return real_weighted(outer, trace, learner_fragments, weights, **kwargs)

    def jit_step(*args):
      fn = real_jit(*args)
      jitted.add(fn)
      return fn

    real_jit.cache_clear()  # Executables compiled by other tests would hide extra compilations here.
    self.enter_context(mock.patch.object(syncer_mesh, "stack_fragments_on_syncer_mesh", stack))
    self.enter_context(mock.patch.object(outer_step, "stacked_weighted_nesterov_outer_step", stacked_step))
    self.enter_context(mock.patch.object(outer_step, "weighted_nesterov_outer_step", weighted_step))
    self.enter_context(mock.patch.object(outer_step, "_jit_step", jit_step))
    return slots, stacked_inputs, jitted

  def _send(self, channel, ts, learner, n, value, tokens=1.0):
    """Learner `learner`'s fragment for outer step `n`; returns its fragment."""
    ts[learner] = policy_lib.after_learner_step(ts[learner], learner, tokens)
    fragment = self._fragment(learner, value)
    message = MaterializedMessage(policy_lib.fragment_for_syncer_step(n, 2), fragment)
    channel.to_syncer[learner].put(policy_lib.learner_envelope(learner, ts[learner], message))
    return fragment

  def _wait_for_result(self, channel, clock, n):
    """Advances the fake clock (ending grace windows) until every learner has outer step `n`'s result."""
    deadline = time.monotonic() + 60
    while any(m.peek_latest() is None or m.peek_latest().order_key < n for m in channel.to_learner):
      self.assertLess(time.monotonic(), deadline)
      clock.now += 1.0
      channel.wake_waiters()
      time.sleep(0.01)

  def _reference(self, config, seed, schedule, values, weights):
    """Per outer step, the NumPy result of the weighted outer step from `seed` (per fragment)."""
    lr, momentum = np.float32(config.diloco_outer_lr), np.float32(config.diloco_outer_momentum)
    outer = {f: np.full(8, v, np.float32) for f, v in enumerate(seed)}
    trace = {f: np.zeros(8, np.float32) for f in range(2)}
    results = []
    for n, quorum in enumerate(schedule):
      f = policy_lib.fragment_for_syncer_step(n, 2)
      pseudo_grad = sum(weights[n][i] * (outer[f] - np.float32(values[n][i])) for i in quorum) / sum(weights[n])
      trace[f] = momentum * trace[f] + pseudo_grad
      outer[f] = outer[f] - lr * (pseudo_grad + momentum * trace[f])
      results.append(outer[f].copy())
    return results

  def _assert_results(self, name, channel, expected):
    """Every learner got every result, in order, as expected and from its own cell (or the only slice)."""
    for learner, mailbox in enumerate(channel.to_learner):
      self.assertEqual([e.order_key for e in mailbox.puts], list(range(len(expected))))
      for envelope, want in zip(mailbox.puts, expected):
        self.assertEqual(envelope.payload["w"].devices(), self._cells(name)[learner])
        np.testing.assert_allclose(envelope.payload["w"], want, rtol=1e-6, err_msg=f"{envelope.order_key} {learner}")

  @parameterized.parameters("stacked", "single")
  def test_quorum_outer_steps_match_the_reference_without_copies_for_missing_learners(self, name):
    schedule = [(0, 1), (1,), (0,), (0, 1), (1,), (0,)]
    tokens = (100.0, 50.0)
    config, clock, channel, syncer = self._syncer(
        name,
        **_MINIMUM_READY,
        num_diloco_fragments=2,
        diloco_sync_period=2,
        diloco_min_ready_learners=1,
        diloco_weighting_mode="fragment_effective_tokens",
        steps=4,  # Its budget of 2 * 4 merged learner steps completes with the last outer step.
    )
    slots, stacked_inputs, jitted = self._spy_outer_steps(syncer)
    for i in range(2):
      _handshake(channel, i, [self._fragment(i, 1.0) for _ in range(2)])
    runner = _in_thread(syncer.run, channel)
    ts = [policy_lib.initial_learner_timestamp(2, i, 2) for i in range(2)]
    rng = np.random.default_rng(0)
    values, weights, steps_done = [], [], collections.Counter()
    for n, quorum in enumerate(schedule):
      values.append({i: float(rng.uniform(0.0, 2.0)) for i in quorum})
      for i in quorum:
        self._send(channel, ts, i, n, values[n][i], tokens[i])
      # Token weights: the fake learners never apply an update, so their fragment counters are never reset.
      steps_done.update(quorum)
      weights.append([tokens[i] * steps_done[i] if i in quorum else 0.0 for i in range(2)])
      self._wait_for_result(channel, clock, n)
    runner.join(60)
    self.assertFalse(runner.is_alive())
    self.assertIsNone(channel.abort_cause)

    self._assert_results(name, channel, self._reference(config, (1.0, 1.0), schedule, values, weights))
    # Seeded from learner 0 onto the syncer, then only the participants' fragments were copied, each to its own cell.
    expected = [(0, frozenset(self.d[2:4]))] * 2 + [(i, frozenset(self._cells(name)[i])) for q in schedule for i in q]
    self.assertCountEqual(self.moved, expected)
    # A missing learner's slot held the outer state already on its cell (stacked: the cell's replica).
    self.assertCountEqual(slots, [tuple(i not in q for i in range(2)) for q in schedule])
    self.assertLen(jitted, 1)  # One executable whatever the quorum.
    self.assertEqual([fn._cache_size() for fn in jitted], [1])  # pylint: disable=protected-access
    for _, fragment in syncer._outer.items():  # pylint: disable=protected-access
      self.assertEqual(_devices(fragment), set(self.d[2:4]))
    self.assertLen(stacked_inputs, len(schedule) if name == "stacked" else 0)
    if name == "stacked":  # Exactly one cross-cell all-reduce per outer step, and no all-gather.
      (outer, trace, stacked), step_weights, kwargs = stacked_inputs[0]
      hlo = next(iter(jitted)).lower(outer, trace, stacked, step_weights).compile().as_text()
      self.assertLen(_ALL_REDUCE.findall(hlo), 1)
      self.assertNotRegex(hlo, _ALL_GATHER)
      self.assertEqual(kwargs["plan"], outer_step.MergePlan(OuterMergeMethod.ARITHMETIC_MEAN))

  @parameterized.parameters("stacked", "single")
  def test_learner_1_seeds_the_syncer_and_runs_alone(self, name):
    config, clock, channel, syncer = self._syncer(
        name, **_MINIMUM_READY, num_diloco_fragments=2, diloco_sync_period=2, diloco_min_ready_learners=1, steps=2
    )
    slots, _, _ = self._spy_outer_steps(syncer)
    seed = (2.0, 3.0)
    handshake = _handshake(channel, 1, [self._fragment(1, v) for v in seed])  # Learner 0 never comes.
    runner = _in_thread(syncer.run, channel)
    ts, values = [None, policy_lib.initial_learner_timestamp(2, 1, 2)], (0.5, 0.25, 1.5, 0.75)
    for n, value in enumerate(values):
      self._send(channel, ts, 1, n, value)
      self._wait_for_result(channel, clock, n)  # The fake clock also ends the startup window.
    runner.join(60)
    self.assertFalse(runner.is_alive())
    self.assertIsNone(channel.abort_cause)
    self.assertEqual(syncer.layout_check._seed, (1, handshake.transfer))  # pylint: disable=protected-access
    schedule = [(1,)] * len(values)
    reference = self._reference(config, seed, schedule, [{1: v} for v in values], [[0.0, 1.0]] * len(values))
    self._assert_results(name, channel, reference)  # Learner 0 is offline, but its mailbox gets every result.
    # Seeded from learner 1's fragments onto the syncer; nothing ever came from learner 0.
    self.assertCountEqual(
        self.moved, [(1, frozenset(self.d[2:4]))] * 2 + [(1, frozenset(self._cells(name)[1]))] * len(values)
    )
    self.assertEqual(slots, [(True, False)] * len(values))

  @parameterized.parameters("stacked", "single")
  def test_streaming_outer_steps_match_the_plain_mean(self, name):
    config, _, _, syncer = self._syncer(name, steps=4, num_diloco_fragments=2, diloco_sync_period=2)
    channel = syncer.channel
    learners = _Learners(channel, config)
    for i in range(2):
      learners.handshake(i, [self._fragment(i, 1.0) for _ in range(2)])
    values = [(0.5, 0.7), (0.2, 0.6), (0.9, 0.1), (0.3, 0.4)]
    for n, step_values in enumerate(values):
      for i, value in enumerate(step_values):
        learners.send(i, n, self._fragment(i, value))
    steps = collections.Counter()
    real_stacked, real_plain = outer_step.stacked_weighted_nesterov_outer_step, fragment_transfer.nesterov_outer_step

    def count(fn, kind):
      def wrapped(*args, **kwargs):
        steps[kind] += 1
        return fn(*args, **kwargs)

      return wrapped

    self.enter_context(
        mock.patch.object(outer_step, "stacked_weighted_nesterov_outer_step", count(real_stacked, "stacked"))
    )
    self.enter_context(mock.patch.object(fragment_transfer, "nesterov_outer_step", count(real_plain, "plain")))
    syncer.run()
    # Uniform weights; on a stacked syncer, the plain mean up to float rounding (the order of the cross-cell sum).
    schedule = [(0, 1)] * len(values)
    reference = self._reference(config, (1.0, 1.0), schedule, [dict(enumerate(v)) for v in values], [[1.0, 1.0]] * 4)
    self._assert_results(name, channel, reference)
    self.assertEqual(steps, {name if name == "stacked" else "plain": len(values)})

  def test_a_failed_learner_leaves_the_syncer_state_on_its_devices_and_intact(self):
    """Learner 1 fails and its slice's buffers are lost: the syncer stops, with its state whole and its own."""
    config, clock, channel, syncer = self._syncer(
        "stacked", **_MINIMUM_READY, num_diloco_fragments=2, diloco_sync_period=2, diloco_min_ready_learners=2
    )
    handshake_fragments = {i: [self._fragment(i, 1.0) for _ in range(2)] for i in range(2)}
    for i in range(2):
      _handshake(channel, i, handshake_fragments[i])
    errors = []

    def run():
      try:
        syncer.run()
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    runner = threading.Thread(target=run, daemon=True)
    runner.start()
    ts = [policy_lib.initial_learner_timestamp(2, i, 2) for i in range(2)]
    values = [(0.5, 0.7), (0.2, 0.6)]
    sent = collections.defaultdict(list)
    for n, step_values in enumerate(values):
      for i, value in enumerate(step_values):
        sent[i].append(self._send(channel, ts, i, n, value))
      self._wait_for_result(channel, clock, n)
    jax.block_until_ready(syncer._outer)  # pylint: disable=protected-access
    error = RuntimeError("learner 1 failed")
    threaded_diloco._abort(channel, error)  # pylint: disable=protected-access
    for fragment in sent[1] + handshake_fragments[1]:
      for value in fragment.values():
        value.delete()
    runner.join(30)
    self.assertFalse(runner.is_alive())
    self.assertEqual([type(e) for e in errors], [MailboxAborted])
    self.assertIs(channel.abort_cause, error)
    learner_devices = set(self.d[:2])
    expected = self._reference(config, (1.0, 1.0), [(0, 1)] * 2, [dict(enumerate(v)) for v in values], [[1.0, 1.0]] * 2)
    for f in range(2):
      for state in (syncer._outer, syncer._trace):  # pylint: disable=protected-access
        self.assertTrue(_devices(state[(f, 0)]).isdisjoint(learner_devices))
        self.assertFalse(state[(f, 0)]["w"].is_deleted())
      # Fragment f was last merged by outer step f (fragment_for_syncer_step(0, 2) == 1, (1, 2) == 0).
      n = next(n for n in range(2) if policy_lib.fragment_for_syncer_step(n, 2) == f)
      np.testing.assert_allclose(np.asarray(syncer._outer[(f, 0)]["w"]), expected[n], rtol=1e-6)  # pylint: disable=protected-access


class DefaultDeviceTest(parameterized.TestCase):
  """A dedicated syncer is the process-wide default device; each learner thread keeps its own."""

  @parameterized.parameters("stacked", None)
  def test_default_devices(self, name):
    _skip_unless_four_devices(self)
    if name:
      _fake_tpu_slices(self, name)
    config = _config(**(_syncer_overrides(name) if name else {}))
    eager = {}

    def learner_run(learner):
      eager[learner.learner_idx] = jnp.zeros(()).devices()

    def syncer_run(syncer):
      del syncer
      eager["syncer"] = jnp.zeros(()).devices()

    previous = jax.config.jax_default_device
    with mock.patch.object(threaded_diloco.Learner, "_run", learner_run):
      with mock.patch.object(threaded_diloco.OuterSyncer, "run", syncer_run):
        threaded_diloco.run_threaded_diloco(config, None, None, None)
    d = jax.devices()
    if name:  # Learners on CPU:0 and CPU:1, the syncer's first device is CPU:2.
      self.assertEqual(eager, {0: {d[0]}, 1: {d[1]}, "syncer": {d[2]}})
    else:  # Learners on CPU:0-1 and CPU:2-3; the default device is untouched.
      self.assertEqual(eager, {0: {d[0]}, 1: {d[2]}, "syncer": {d[0]}})
    self.assertEqual(jax.config.jax_default_device, previous)


class DedicatedSyncerEndToEndTest(parameterized.TestCase):
  """Runs train.py with a dedicated syncer and checks the trajectory against host references."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  @parameterized.named_parameters(
      ("stacked_push", "stacked", "push"),
      ("stacked_pull", "stacked", "pull"),
      ("single_push", "single", "push"),
      ("single_pull", "single", "pull"),
  )
  def test_streaming_matches_the_host_reference(self, name, endpoint_mode):
    _fake_tpu_slices(self, name)
    applied, real_apply = [], fragment_transfer.FragmentTransfer.apply
    stacked_steps, real_stacked = [], outer_step.stacked_weighted_nesterov_outer_step

    def stacked_step(*args, **kwargs):
      stacked_steps.append(kwargs["plan"])
      return real_stacked(*args, **kwargs)

    def apply(transfer, params, fragment_idx, fragment):
      # Delivered with the learner's own transfer shardings, and applied without changing the params' shardings.
      expected = {key: value.sharding for key, value in transfer.extract(params, fragment_idx).items()}
      before = [leaf.sharding for leaf in jax.tree.leaves(params)]
      result = real_apply(transfer, params, fragment_idx, fragment)
      shardings = {key: value.sharding for key, value in fragment.items()}
      applied.append((shardings == expected, [leaf.sharding for leaf in jax.tree.leaves(result)] == before))
      return result

    self.enter_context(mock.patch.object(fragment_transfer.FragmentTransfer, "apply", apply))
    self.enter_context(mock.patch.object(outer_step, "stacked_weighted_nesterov_outer_step", stacked_step))
    steps, num_fragments, steps_between_syncs, tau = 8, 3, 2, 1
    run = _run_with_replaced_update(
        self.output_dir,
        (
            f"steps={steps}",
            f"num_diloco_fragments={num_fragments}",
            f"diloco_sync_period={num_fragments * steps_between_syncs}",
            f"num_communication_overlapping_steps={tau}",
            f"diloco_endpoint_mode={endpoint_mode}",
            *_syncer_argv(name),
        ),
    )
    _assert_matches_streaming_reference(
        self, run, steps=steps, num_fragments=num_fragments, steps_between_syncs=steps_between_syncs, tau=tau, alpha=0.0
    )
    self.assertTrue(applied)
    self.assertEqual(set(applied), {(True, True)})
    self.assertLen(stacked_steps, steps // steps_between_syncs if name == "stacked" else 0)

  @parameterized.parameters("stacked", "single")
  def test_quorum_run_matches_the_host_reference(self, name):
    _fake_tpu_slices(self, name)
    run = _QuorumRun(self, gated_learner=1).run("steps=8", "diloco_grace_window_max_seconds=0.01", *_syncer_argv(name))
    self.assertTrue([d for d in run.decisions if len(d.participating_envelopes) < 2])  # Some missed a learner.
    loop = run.loops[run.seeds[0]]
    lr, momentum = np.float32(loop.config.diloco_outer_lr), np.float32(loop.config.diloco_outer_momentum)
    outer = dict(enumerate(run.initial[run.seeds[0]]))
    trace = {f: {key: np.zeros_like(value) for key, value in outer[f].items()} for f in outer}
    pulled = dict(run.pulled)
    self.assertLen(run.outer_results, len(run.decisions))
    for decision, results in sorted(run.outer_results, key=lambda r: r[0].syncer_step):
      f, weights, fragments = decision.fragment_id, decision.weights, pulled[decision][0]
      updated = {}
      for key, value in outer[f].items():
        pseudo_grad = sum(weights[i] * (value - x[key]) for i, x in fragments.items()) / weights.sum()
        trace[f][key] = momentum * trace[f][key] + pseudo_grad
        updated[key] = value - lr * (pseudo_grad + momentum * trace[f][key])
      outer[f] = updated
      self.assertLen(results, 1)  # One copy of the outer state: the slice's, or the stacked cells'.
      for key, value in updated.items():
        np.testing.assert_allclose(results[0][key], value, rtol=1e-5, atol=1e-6, err_msg=f"{decision.syncer_step} {key}")

  def test_learner_failure_ends_the_run_with_its_error_and_leaves_the_syncer_intact(self):
    _fake_tpu_slices(self, "stacked")
    error, syncers = RuntimeError("learner 1 failed"), []
    real_init, real_send = threaded_diloco.OuterSyncer.__init__, threaded_diloco._TrainLoop._send  # pylint: disable=protected-access

    def init(syncer, *args):
      real_init(syncer, *args)
      syncers.append(syncer)

    def send(loop):
      if loop.learner.learner_idx == 1 and loop.num_sent == 3:
        raise error
      real_send(loop)

    self.enter_context(mock.patch.object(threaded_diloco.OuterSyncer, "__init__", init))
    self.enter_context(mock.patch.object(threaded_diloco._TrainLoop, "_send", send))  # pylint: disable=protected-access
    argv = _train_argv(
        self.output_dir,
        "steps=12",
        "num_diloco_fragments=3",
        "diloco_sync_period=3",
        "num_communication_overlapping_steps=1",
        "threaded_diloco_transport_timeout_seconds=60",
        *_syncer_argv("stacked"),
    )
    with self.assertRaises(RuntimeError) as ctx:
      train_main(argv)
    self.assertIs(ctx.exception, error)
    self.assertLen(syncers, 1)
    syncer = syncers[0]
    d = jax.devices()
    for state in (syncer._outer, syncer._trace):  # pylint: disable=protected-access
      for fragment in state.values():
        self.assertEqual(_devices(fragment), set(d[2:4]))
        for value in fragment.values():
          self.assertTrue(np.isfinite(np.asarray(value)).all())
