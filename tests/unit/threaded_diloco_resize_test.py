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

"""Unit tests for the elastic resize of a threaded DiLoCo learner: its wire layout, downsize and upsize."""

import collections
import concurrent.futures
import contextlib
import fractions
import shutil
import tempfile
import threading
import types
from unittest import mock

from absl.testing import parameterized
from grain.experimental import ElasticIterator
import grain.python as grain
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
from pathwaysutils.elastic import elastic as pw_elastic

from maxtext.input_pipeline import multihost_dataloading
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import coordinated_checkpointing
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.decoupled.deferred_message import HostSnapshotStore
from maxtext.trainers.diloco.decoupled import elastic_learner
from maxtext.trainers.diloco.decoupled.elastic_learner import LearnerElasticManager
from maxtext.trainers.diloco.decoupled.mailbox import InterThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.peer_recovery import PeerRecoveryCoordinator
from maxtext.trainers.diloco.decoupled.timestamps import UNINITIALIZED_STEP
from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator
from maxtext.trainers.pre_train import train
from tests.unit.threaded_diloco_test import _config, _train_argv

_FRAGMENTS = 3
_CONFIG = types.SimpleNamespace(
    num_decoder_layers=4,
    num_diloco_fragments=_FRAGMENTS,
    use_sequential_layers=False,
    param_scan_axis=0,
    diloco_bucketize_non_scanned=True,
)
# Entry -> (shape, spec). A learner's two slices lie along "data", over which some entries are sharded too; a downsize
# keeps one of them.
_LEAVES = {
    # Inner dimensions over two axes: a block-major order that no transposition of two runs gives.
    ("decoder", "layers", "kernel"): ((4, 8, 4), P(None, "fsdp", "data")),
    ("decoder", "layers", "bias"): ((4, 8), P(None, ("data", "fsdp"))),
    # Its fragments' 2 layers do not split 4 ways: a global (row-major) reshape on the full mesh only.
    ("decoder", "layers", "scale"): ((4, 8), P(("data", "fsdp"), None)),
    ("token_embedder", "embedding"): ((11, 8), P(None, ("data", "fsdp"))),  # Bucketized over the layer fragments.
    ("logits", "kernel"): ((8, 4), P(("data", "fsdp"), None)),  # The leading dimension: the same order on every mesh.
}


def _skip_unless_four_devices(test):
  if jax.device_count() < 4:
    test.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")


def _params(mesh, offset=0.0):
  """The test tree on `mesh`, every element distinct."""
  params = {}
  for path, (shape, spec) in _LEAVES.items():
    value = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) + offset
    node = params
    for name in path[:-1]:
      node = node.setdefault(name, {})
    node[path[-1]] = jax.device_put(value, NamedSharding(mesh, spec))
  return params


def _host(fragment):
  return {key: np.array(value) for key, value in fragment.items()}


def _host_leaves(tree):
  return [np.array(leaf) for leaf in jax.tree.leaves(tree)]


class WireLayoutTest(parameterized.TestCase):
  """A learner on half of its slices keeps the full-size 1-D order of its fragments on the wire."""

  def setUp(self):
    """Transfers of the test tree on a learner's full mesh (two slices of two devices) and on its second slice."""
    super().setUp()
    _skip_unless_four_devices(self)
    devices = np.array(jax.devices()[:4])
    self.full_mesh = Mesh(devices.reshape(2, 2), ("data", "fsdp"))
    self.small_mesh = Mesh(devices[2:].reshape(1, 2), ("data", "fsdp"))
    full_params = _params(self.full_mesh)
    self.manipulator = FragmentedTreeManipulator.create(full_params, _CONFIG)
    self.full = fragment_transfer.FragmentTransfer(self.manipulator, full_params)
    self.small = fragment_transfer.FragmentTransfer(self.manipulator, _params(self.small_mesh))
    self.resized = self._resized()

  def _resized(self, alpha=0.0):
    return fragment_transfer.FragmentTransfer(
        self.manipulator, _params(self.small_mesh), alpha=alpha, wire=self.full.wire_layout
    )

  def test_a_downsized_learners_fragments_have_the_full_size_order_bit_for_bit(self):
    own_order_differs = False
    for f in range(_FRAGMENTS):
      expected = self.full.extract(_params(self.full_mesh), f)
      got = self.resized.extract(_params(self.small_mesh), f)
      self.assertEqual(sorted(got), sorted(expected))
      for key, value in got.items():
        self.assertEqual(value.sharding.mesh, self.small_mesh)
        self.assertEqual(value.sharding.spec, expected[key].sharding.spec, key)  # The wire layout's specs.
        self.assertEqual(np.array(value).tobytes(), np.array(expected[key]).tobytes(), f"fragment {f} {key}")
      own = _host(self.small.extract(_params(self.small_mesh), f))
      own_order_differs |= any(not np.array_equal(own[k], np.array(v)) for k, v in expected.items())
    self.assertTrue(own_order_differs, "Without the wire layout the orders should differ, or the test is vacuous.")

  @parameterized.parameters(0.0, 0.25)
  def test_applying_a_full_size_update_on_a_downsized_learner_matches_a_full_size_learner(self, alpha):
    full = fragment_transfer.FragmentTransfer(self.manipulator, _params(self.full_mesh), alpha=alpha)
    resized = self._resized(alpha)
    for f in range(_FRAGMENTS):
      update = self.full.extract(_params(self.full_mesh, offset=1000.0), f)
      expected = _host_leaves(full.apply(_params(self.full_mesh), f, update))
      got = resized.apply(_params(self.small_mesh), f, fragment_transfer.move_fragment(update, self.small_mesh))
      self.assertEqual({leaf.sharding.mesh for leaf in jax.tree.leaves(got)}, {self.small_mesh})
      for x, y in zip(_host_leaves(got), expected):
        self.assertEqual(x.tobytes(), y.tobytes(), f"fragment {f}")

  def test_flat_fragments_convert_from_and_to_the_wire_order(self):
    for f in range(_FRAGMENTS):
      update = self.full.extract(_params(self.full_mesh, offset=1000.0), f)
      expected = _host(self.full.to_flat_fragment(f, update))
      flat = self.resized.to_flat_fragment(f, fragment_transfer.move_fragment(update, self.small_mesh))
      self.assertEqual({k: v.tobytes() for k, v in _host(flat).items()}, {k: v.tobytes() for k, v in expected.items()})
      back = _host(self.resized.from_flat_fragment(f, flat))
      self.assertEqual({k: v.tobytes() for k, v in back.items()}, {k: v.tobytes() for k, v in _host(update).items()})

  def test_host_snapshots_are_pulled_in_the_wire_order(self):
    params = _params(self.small_mesh)
    store = HostSnapshotStore(self.resized, params, self.small_mesh, max_snapshots=1)
    message = store.stage(0, params)
    for f in range(_FRAGMENTS):
      got = _host(message.materialize(f, self.full_mesh))
      expected = _host(self.full.extract(_params(self.full_mesh), f))
      self.assertEqual({k: v.tobytes() for k, v in got.items()}, {k: v.tobytes() for k, v in expected.items()})

  def test_only_entries_whose_order_differs_are_reordered(self):
    # pylint: disable=protected-access
    self.assertEqual(self.full._wire_orders, {0: {}, 1: {}})
    reordered = {key for orders in self.resized._wire_orders.values() for key in orders}
    self.assertIn("['decoder']['layers']['kernel']", reordered)
    self.assertNotIn("['logits']['kernel']", reordered)  # Sharded along its leading dimension.
    self.assertNotIn("['decoder']['layers']['scale']", reordered)  # Row-major in either layout.

  def test_layout_check_compares_wire_layouts(self):
    check, channel = threaded_diloco.TransferLayoutCheck(), InterThreadChannel(2)
    check.set_seed(0, self.full)
    check.wait_for_seed(1, self.resized, channel, timeout=5)
    self.assertTrue(self.resized.same_layout_as(self.full))
    with self.assertRaisesRegex(ValueError, r"Learner 1's fragment transfer layout \(mesh \{'data': 1, 'fsdp': 2\}\)"):
      check.wait_for_seed(1, self.small, channel, timeout=5)

  def test_a_wire_layout_with_other_entries_is_rejected(self):
    params = {"decoder": {"layers": {"kernel": _params(self.small_mesh)["decoder"]["layers"]["kernel"]}}}
    manipulator = FragmentedTreeManipulator.create(params, _CONFIG)
    with self.assertRaisesRegex(ValueError, "wire layout's fragment entries differ"):
      fragment_transfer.FragmentTransfer(manipulator, params, wire=self.full.wire_layout)


class MoveToResizedMeshTest(parameterized.TestCase):
  """A learner's state moves onto its resized mesh from its kept slices only, or not at all."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    devices = np.array(jax.devices()[:4])
    self.full, self.kept = Mesh(devices.reshape(2, 2), ("data", "fsdp")), Mesh(
        devices[2:].reshape(1, 2), ("data", "fsdp")
    )

  def _tree(self, spec):
    return {"w": jax.device_put(jnp.arange(16.0).reshape(4, 4), NamedSharding(self.full, spec))}

  def test_a_downsize_reuses_the_kept_shards_of_replicated_leaves(self):
    tree = self._tree(P(None, "fsdp"))  # Replicated over "data", the shrunk axis.
    moved = elastic_learner.move_to_resized_mesh(tree, self.kept, use_pathways=False)
    self.assertEqual(moved["w"].sharding, NamedSharding(self.kept, P(None, "fsdp")))
    np.testing.assert_array_equal(np.array(moved["w"]), np.array(tree["w"]))
    kept_buffers = {s.device: s.data.unsafe_buffer_pointer() for s in tree["w"].addressable_shards}
    self.assertTrue(all(kept_buffers[s.device] == s.data.unsafe_buffer_pointer() for s in moved["w"].addressable_shards))

  def test_a_downsize_cannot_move_leaves_sharded_over_the_lost_slices_or_lost_with_them(self):
    self.assertIsNone(elastic_learner.move_to_resized_mesh(self._tree(P("data", None)), self.kept, use_pathways=False))
    tree = self._tree(P())
    tree["w"].delete()  # E.g. donated to the train step that failed.
    self.assertIsNone(elastic_learner.move_to_resized_mesh(tree, self.kept, use_pathways=False))
    with mock.patch.object(elastic_learner.jax, "block_until_ready", side_effect=_slice_down()):
      self.assertIsNone(elastic_learner.move_to_resized_mesh(self._tree(P()), self.kept, use_pathways=False))
    with mock.patch.object(elastic_learner.jax, "block_until_ready", side_effect=jax.errors.JaxRuntimeError("bad")):
      with self.assertRaisesRegex(jax.errors.JaxRuntimeError, "bad"):
        elastic_learner.move_to_resized_mesh(self._tree(P()), self.kept, use_pathways=False)

  def test_an_upsize_reshards(self):
    small = {"w": jax.device_put(jnp.arange(16.0).reshape(4, 4), NamedSharding(self.kept, P("data", "fsdp")))}
    moved = elastic_learner.move_to_resized_mesh(small, self.full, use_pathways=False)
    self.assertEqual(moved["w"].sharding, NamedSharding(self.full, P("data", "fsdp")))
    np.testing.assert_array_equal(np.array(moved["w"]), np.array(small["w"]))


# Learners, each on two one-device fake slices, and the transport and slice-wait timeouts: a broken resize fails the
# test instead of hanging it.
_NUM_LEARNERS = 2
_TIMEOUT_SECONDS = 60
_TOKENS_PER_DEVICE_STEP = 64  # per_device_batch_size=1 times max_target_length=64.
_PEER_RECOVERY_NEEDED = threaded_diloco._PeerRecoveryNeeded  # pylint: disable=protected-access


def _slice_down():
  return jax.errors.JaxRuntimeError("DATA_LOSS: a slice of learner 1 went down (injected)")


def _host_state(tree):
  """Host copies of the leaves of `tree`; PRNG keys as their key data."""
  leaves = jax.tree.leaves(tree)
  keys = [jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x for x in leaves]
  return [np.array(jax.device_get(x)) for x in keys]


def _argv(output_dir, slice_axis, *extra):
  """train.py argv: 2 learners of 2 one-device slices along `slice_axis`, under `minimum_ready` with M = K.

  Every outer step merges both learners with token weights, until they processed the iso-tokens budget; the syncer
  runs on learner 0's devices.
  """
  other = "fsdp" if slice_axis == "data" else "data"
  return _train_argv(
      output_dir,
      f"ici_{slice_axis}_parallelism=2",
      f"ici_{other}_parallelism=1",
      "diloco_policy=minimum_ready",
      "diloco_endpoint_mode=pull",
      f"diloco_min_ready_learners={_NUM_LEARNERS}",
      "num_diloco_fragments=3",
      "diloco_sync_period=3",  # One step between sends.
      "num_communication_overlapping_steps=1",
      "diloco_grace_window_max_seconds=0.01",
      "diloco_weighting_mode=fragment_effective_tokens",
      "diloco_completion_mode=iso_tokens",
      f"diloco_target_tokens={_NUM_LEARNERS * 12 * 2 * _TOKENS_PER_DEVICE_STEP}",  # 12 full-size steps each.
      "steps=12",
      f"threaded_diloco_transport_timeout_seconds={_TIMEOUT_SECONDS}",
      "threaded_diloco_replicate_outer_step=false",
      "elastic_enabled=true",
      "enable_single_controller=true",  # Elastic training needs Pathways.
      f"elastic_timeout_seconds={_TIMEOUT_SECONDS}",
      f"diloco_learner_slice_axis={slice_axis}",
      "diloco_learner_slice_poll_seconds=0.000001",  # A health check at every step boundary.
      "diloco_learner_allowed_slice_counts=[1]",
      *extra,
  )


class _ResizeRun:
  """Runs train.py, takes slices of learner 1 down right after its send `fail_send`, and records what the run did.

  Every device is a fake slice; learner 1 loses its second one, all of them (`lost="all"`) or none (`lost="none"`: a
  slice-down error with every slice healthy). With `fail_in_step`, the slice-down is raised instead by the train step
  after the send, once it consumed (was donated) its input, as when a slice dies during a step on hardware; with
  `offline_at_failure`, the syncer takes learner 1 offline as it fails, as when it hits the lost host first.

  A lost slice comes back once the syncer has merged `merges_before_return` of learner 1's sends from fewer slices (or,
  with `return_on_quarantine`, once learner 1 went offline). Learner 1 then waits at its step boundaries for its pending
  health check, so that it grows within two boundaries: no sleep times it. Events order the rest too (except with
  `fail_in_step`, where learner 1 may need the outer step of that send to start the failing step): the syncer pulls
  learner 1's send `fail_send` only once learner 1 has resized or recovered, and learner 1 sends again only once that
  send is in a decision (unless it went offline), so that it is not superseded.

  Attributes:
    loops: Learner -> its train loops.
    meshes: Learner -> (active slices, mesh shape, token fraction, batch) of each of its train loops.
    transports: Learner -> per train loop, whether the syncer reads it over its current link, and whether its staged
      sends are on that link's host devices.
    sends: Learner -> (envelope, train loop, mesh shape, host parameters of learner 1) per send.
    decisions: The syncer's decisions, in order.
    outer_steps: (decision, outer, trace, fragments, weights, new outer) per outer step, on the host.
    quarantines, recoveries, rejoins: Learners, per call.
    saves: (learner, step, mesh shape, host state) per learner checkpoint saved.
    calls, batches: Learner -> train step calls and batches loaded.
    logged: Learner -> train steps logged.
  """

  def __init__(
      self,
      test,
      *,
      slice_axis="data",
      lost="one",
      fail_in_step=False,
      offline_at_failure=False,
      fail_send=3,
      merges_before_return=2,
  ):
    self._test = test
    self.slice_axis = slice_axis
    self._lost = lost
    self._fail_in_step = fail_in_step
    self._offline_at_failure = offline_at_failure
    self.fail_send = fail_send
    self.merges_before_return = merges_before_return
    self.return_on_quarantine = False
    self._cv = threading.Condition()
    self._down = set()  # Fake slices (device indices) that are down.
    self._aborted = False  # The run stopped: no gate waits any longer.
    self._devices = {}  # Learner -> its full mesh's device indices.
    self.loops, self.meshes, self.sends, self.logged, self.transports = (collections.defaultdict(list) for _ in range(5))
    self.decisions, self.outer_steps, self.quarantines, self.recoveries, self.rejoins, self.saves = ([] for _ in range(6))
    self.calls, self.batches = collections.Counter(), collections.Counter()
    self._sending = threading.local()  # The train loop that sends on this thread, and its host parameters.

  def _fail(self, learner):
    """Takes learner 1's slices down and raises the slice-down; `learner` (if given) may first be taken offline."""
    with self._cv:
      self._down.update({"one": self._devices[1][1:], "all": self._devices[1], "none": []}[self._lost])
    if self._offline_at_failure:
      learner.syncer.take_offline(1)
    raise _slice_down()

  def downsized_sends(self):
    """Learner 1's sends from fewer slices, by `id` of their envelope."""
    return {id(envelope): send for envelope, *send in self.sends[1] if send[1][self.slice_axis] == 1}

  def _downsized_merges(self):
    small = self.downsized_sends()
    return sum(id(d.participating_envelopes.get(1)) in small for d in self.decisions)

  def _patches(self):
    """Yields (target, name, replacement) of every patch of the run."""
    # pylint: disable=protected-access
    real_jit, real_run = threaded_diloco.train_utils.jit_train_and_eval_step, threaded_diloco._TrainLoop.run
    real_send, real_receive = threaded_diloco._TrainLoop._send, threaded_diloco._TrainLoop._receive
    real_write, real_select = threaded_diloco._TrainLoop._write_metrics, MinimumReadySyncerPolicy.select_next_quorum
    real_tuple_step, real_quarantine = threaded_diloco.OuterSyncer._tuple_step, threaded_diloco.Learner.quarantine
    real_rejoin, real_recover = threaded_diloco.Learner._rejoin, PeerRecoveryCoordinator.recover
    real_save, real_envelope = coordinated_checkpointing.LearnerCheckpointer.save, policy_lib.learner_envelope
    real_pull, real_abort = threaded_diloco.OuterSyncer._pull, InterThreadChannel.abort
    d = jax.devices()

    def jit_train_and_eval_step(config, graphdef, mesh, *args, **kwargs):
      p_train, p_eval = real_jit(config, graphdef, mesh, *args, **kwargs)
      idx = config.data_replica_index
      self._devices.setdefault(idx, [d.index(x) for x in mesh.devices.flat])

      def train_step(state, batch):
        self.calls[idx] += 1
        out = p_train(state, batch)
        if self._fail_in_step and idx == 1 and self.calls[1] == self.fail_send + 1:
          jax.block_until_ready(out)  # Its input state was donated to the step.
          self._fail(None)
        return out

      return train_step, p_eval

    def run_loop(loop):
      learner = loop.learner
      idx = learner.learner_idx
      with self._cv:
        self.loops[idx].append(loop)
        self._cv.notify_all()
      elastic = learner.elastic
      shape = dict(learner.mesh.shape)
      self.meshes[idx].append(
          (
              len(elastic.active_slices),
              shape[self.slice_axis],
              elastic.token_fraction,
              learner.config.global_batch_size_to_train_on,
          )
      )
      transport = (learner.syncer.links[idx] is learner.link, loop.snapshots._host_mesh == learner.link.cpu_mesh)
      self.transports[idx].append(transport)
      if transport != (True, True):  # Stops the run at once: reading sends where they are not would fail later.
        raise AssertionError(f"Learner {idx}'s link or staged sends are not on its mesh: {transport}.")
      real_load = loop.data_loader.load_next_batch
      if not getattr(real_load, "counted", False):  # A loader a resize did not replace is counted once.

        def load_next_batch(*args, **kwargs):
          self.batches[idx] += 1
          return real_load(*args, **kwargs)

        load_next_batch.counted = True
        loop.data_loader.load_next_batch = load_next_batch
      return real_run(loop)

    def send(loop, step_metrics):
      idx = loop.learner.learner_idx
      self._sending.loop = loop
      self._sending.params = _host_state(loop._params()) if idx == 1 else None
      if idx == 1 and len(self.sends[1]) == self.fail_send and not self._fail_in_step:  # Its first since the failure.
        with self._cv:
          failed = self.sends[1][self.fail_send - 1][0]
          self._cv.wait_for(
              lambda: self._aborted
              or self.quarantines
              or any(d.participating_envelopes.get(1) is failed for d in self.decisions),
              _TIMEOUT_SECONDS,
          )
      real_send(loop, step_metrics)
      if idx == 1 and len(self.sends[1]) == self.fail_send and not self._fail_in_step:  # Its snapshot is unpulled.
        self._fail(loop.learner)

    def learner_envelope(learner_id, timestamp, payload=None):
      envelope = real_envelope(learner_id, timestamp, payload)
      loop = self._sending.loop
      self.sends[learner_id].append((envelope, loop, dict(loop.learner.mesh.shape), self._sending.params))
      return envelope

    def receive(loop, prefetch_future):
      result = real_receive(loop, prefetch_future)
      learner = loop.learner
      with self._cv:
        back = not self._down
      if learner.learner_idx == 1 and back and learner.may_upsize() and loop._probe is not None:
        concurrent.futures.wait([loop._probe], timeout=_TIMEOUT_SECONDS)  # Its next boundary sees the result.
      return result

    def write_metrics(loop, metrics, step, is_training, run_step=None):
      if is_training:
        self.logged[loop.learner.learner_idx].append(step)
      return real_write(loop, metrics, step, is_training, run_step)

    def select(policy, syncer_ts, timeout=None):
      decision = real_select(policy, syncer_ts, timeout=timeout)
      if decision is not None:
        with self._cv:
          self.decisions.append(decision)
          if not self.return_on_quarantine and self._downsized_merges() >= self.merges_before_return:
            self._down.clear()
          self._cv.notify_all()
      return decision

    def pull(syncer, decision, offline_counts):
      envelope = decision.participating_envelopes.get(1)
      with self._cv:
        held = (
            not self._fail_in_step
            and len(self.sends[1]) >= self.fail_send
            and envelope is self.sends[1][self.fail_send - 1][0]
        )
        if held:  # Staged before the failure, it is read from where the learner moved it, if it did.
          self._cv.wait_for(lambda: self._aborted or len(self.loops[1]) > 1, timeout=_TIMEOUT_SECONDS)
      return real_pull(syncer, decision, offline_counts)

    def tuple_step(syncer, decision, outer, trace, fragments):
      before = [_host(outer), _host(trace), {i: _host(f) for i, f in fragments.items()}]
      new_outer, new_trace = real_tuple_step(syncer, decision, outer, trace, fragments)
      self.outer_steps.append((decision, *before, np.array(decision.weights), _host(new_outer)))
      return new_outer, new_trace

    def quarantine(learner, cause):
      real_quarantine(learner, cause)
      with self._cv:
        self.quarantines.append((learner.learner_idx, cause))
        if self.return_on_quarantine:
          self._down.clear()
        self._cv.notify_all()

    def rejoin(learner):
      real_rejoin(learner)
      self.rejoins.append(learner.learner_idx)

    def recover(coordinator, policy, *args, **kwargs):
      result = real_recover(coordinator, policy, *args, **kwargs)
      self.recoveries.append((policy.learner_id, result.snapshot.donor_id))
      return result

    def save(checkpointer, step, state, data_iterator, meta):
      learner = int(str(checkpointer.directory).rsplit("_", 1)[1])
      mesh = jax.tree.leaves(state)[0].sharding.mesh
      self.saves.append((learner, step, dict(mesh.shape), _host_state(state) if learner == 1 else None))
      return real_save(checkpointer, step, state, data_iterator, meta)

    def abort(channel, cause):
      first = real_abort(channel, cause)
      with self._cv:
        self._aborted = True
        self._cv.notify_all()
      return first

    def get_active_slice_indices(slice_to_devices, checker=None):
      del checker
      with self._cv:
        return frozenset(s for s in slice_to_devices if s not in self._down)

    def reshard(sources, destinations, donate, cache_resharding_plans):
      del donate, cache_resharding_plans
      return jax.device_put(sources, destinations)

    yield from (
        (threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step),
        (threaded_diloco._TrainLoop, "run", run_loop),
        (threaded_diloco._TrainLoop, "_send", send),
        (policy_lib, "learner_envelope", learner_envelope),
        (threaded_diloco._TrainLoop, "_receive", receive),
        (threaded_diloco._TrainLoop, "_write_metrics", write_metrics),
        (MinimumReadySyncerPolicy, "select_next_quorum", select),
        (threaded_diloco.OuterSyncer, "_pull", pull),
        (threaded_diloco.OuterSyncer, "_tuple_step", tuple_step),
        (threaded_diloco.Learner, "quarantine", quarantine),
        (threaded_diloco.Learner, "_rejoin", rejoin),
        (PeerRecoveryCoordinator, "recover", recover),
        (coordinated_checkpointing.LearnerCheckpointer, "save", save),
        (InterThreadChannel, "abort", abort),
        (pw_elastic, "get_slice_to_devices", lambda devices: {d.index(x): [x] for x in devices}),
        (pw_elastic, "get_active_slice_indices", get_active_slice_indices),
        (syncer_mesh.pw_reshard, "reshard", reshard),
        # On CPU every mesh's "colocated CPUs" would be CPU:0's: each learner stages on its own devices instead.
        (threaded_diloco.colocated_python, "colocated_cpu_devices", lambda mesh: mesh),
    )

  def run(self, *extra):
    """Trains with the test argv plus `extra`; returns self."""
    with contextlib.ExitStack() as stack:
      for target, name, replacement in self._patches():
        stack.enter_context(mock.patch.object(target, name, replacement))
      train.main(_argv(self._test.output_dir, self.slice_axis, *extra))
    return self


class ResizeEndToEndTest(parameterized.TestCase):
  """Runs train.py with two learners of two slices each, and takes one of learner 1's slices down."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  def _assert_outer_steps_match_a_host_reference(self, run):
    """Each outer step is the weighted Nesterov step, on the host, of the fragments it merged."""
    config = _config()
    lr, momentum = np.float32(config.diloco_outer_lr), np.float32(config.diloco_outer_momentum)
    self.assertNotEmpty(run.outer_steps)
    for decision, outer, trace, fragments, weights, new_outer in run.outer_steps:
      total = weights[weights > 0].sum()
      for key, value in outer.items():
        pseudo = sum(np.float32(weights[i]) * (value - f[key]) for i, f in fragments.items() if weights[i] > 0) / total
        new_trace = momentum * trace[key] + pseudo
        expected = value - lr * (pseudo + momentum * new_trace)
        np.testing.assert_allclose(new_outer[key], expected, rtol=2e-5, atol=1e-6, err_msg=f"{decision.syncer_step}")

  def _assert_merged_fragments_are_the_sent_params_in_full_size_order(self, run):
    """Learner 1's merged fragments are its parameters at their sends, in the 1-D order of a full-size learner.

    Returns:
      The `id`s of its merged envelopes.
    """
    full_loop = run.loops[0][-1]  # Learner 0 trained on its full mesh throughout.
    # pylint: disable=protected-access
    shardings = jax.tree.map(lambda x: x.sharding, full_loop._params())
    sent = {id(envelope): params for envelope, _, _, params in run.sends[1]}
    merged = set()
    for decision, _, _, fragments, _, _ in run.outer_steps:
      if 1 not in fragments:
        continue
      params = jax.tree.unflatten(jax.tree.structure(shardings), sent[id(decision.participating_envelopes[1])])
      with jax.set_mesh(full_loop.transfer.mesh):
        expected = _host(full_loop.transfer.extract(jax.device_put(params, shardings), decision.fragment_id))
      self.assertEqual({k: v.tobytes() for k, v in fragments[1].items()}, {k: v.tobytes() for k, v in expected.items()})
      merged.add(id(decision.participating_envelopes[1]))
    self.assertGreaterEqual(len(merged & set(run.downsized_sends())), run.merges_before_return)
    return merged

  def _assert_tokens_follow_the_mesh(self, run, *, recovered):
    """Learner 1's steps count their tokens at its share of its slices: in its envelopes, weights and budget.

    It sends after every step, so its token total grows by one step's tokens per send (from where its train loop
    started). A merged envelope's fragment tokens and weight count the steps since it last overwrote the fragment.
    """
    full = 2 * _TOKENS_PER_DEVICE_STEP
    per_step, index, previous_loop, total = [], {}, None, 0.0
    for envelope, loop, shape, _ in run.sends[1]:
      base = total if loop is previous_loop else loop.start_ts.total_tokens[1]
      total, previous_loop = envelope.timestamp.total_tokens[1], loop
      per_step.append(total - base)
      index[id(envelope)] = len(per_step) - 1
      self.assertEqual(per_step[-1], full * shape[run.slice_axis] // 2, f"send {len(per_step) - 1}")
    self.assertIn(full // 2, per_step)
    merged = [d for d in run.decisions if 1 in d.participating_envelopes]
    for decision in merged:
      envelope, f = decision.participating_envelopes[1], decision.fragment_id
      j, ts = index[id(envelope)], envelope.timestamp
      self.assertEqual(ts.fragment_tokens[f], sum(per_step[j - ts.fragment_steps[f] + 1 : j + 1]))
      self.assertEqual(decision.weights[1], ts.fragment_tokens[f])
    last = run.decisions[-1].syncer_ts
    self.assertEqual(last.total_tokens[1], merged[-1].participating_envelopes[1].timestamp.total_tokens[1])
    if not recovered:  # The budget counted every step it trained, each at its size.
      self.assertEqual(last.total_tokens[1], sum(per_step[: index[id(merged[-1].participating_envelopes[1])] + 1]))
    self.assertGreaterEqual(sum(last.total_tokens), _NUM_LEARNERS * 12 * full)

  def test_a_learner_that_loses_a_slice_trains_on_in_place_and_grows_back(self):
    run = _ResizeRun(self).run()

    # Learner 1 shrank to its healthy slice and grew back, in place: no quarantine, no peer recovery.
    self.assertEqual((run.quarantines, run.recoveries, run.rejoins), ([], [], []))
    self.assertEqual(run.meshes[1], [(2, 2, 1.0, 2), (1, 1, 0.5, 1), (2, 2, 1.0, 2)])
    self.assertEqual(run.meshes[0], [(2, 2, 1.0, 2)])
    # Its resized loops go on from its state and timestamp at the boundary: steps count on without a gap, and every
    # step trained once, on its own batch.
    first, small, grown = run.loops[1]
    last_sent = {id(loop): envelope.order_key for envelope, loop, _, _ in run.sends[1]}
    self.assertEqual((small.start_step, small.start_ts, small.start_last_sent), (3, first.ts, last_sent[id(first)]))
    self.assertEqual(
        (grown.start_step, grown.start_ts, grown.start_seen, grown.start_last_sent),
        (small.steps_run, small.ts, small.seen, last_sent[id(small)]),
    )
    self.assertEqual(run.logged[1], list(range(len(run.logged[1]))))
    self.assertEqual(run.batches, run.calls)
    # Back on all of its slices, it trains with its first compiled steps and transfer again.
    self.assertEqual((grown.p_train_step, grown.transfer), (first.p_train_step, first.transfer))
    self.assertIsNot(small.transfer, first.transfer)
    self.assertIs(small.snapshots, first.snapshots)  # Its staged sends moved with it, and the syncer follows it.
    self.assertEqual(run.transports[1], [(True, True)] * 3)
    self.assertTrue(all(1 in d.participating_envelopes for d in run.decisions))  # M = K: it never went offline.
    self._assert_tokens_follow_the_mesh(run, recovered=False)
    self._assert_outer_steps_match_a_host_reference(run)
    merged = self._assert_merged_fragments_are_the_sent_params_in_full_size_order(run)
    self.assertIn(id(run.sends[1][run.fail_send - 1][0]), merged)  # Staged before the downsize, pulled after it.

  def test_a_state_sharded_over_the_lost_slice_recovers_from_a_peer_onto_fewer_slices(self):
    """Its parameters split over the slice axis lose a shard with the slice: it copies a peer's state, at half size."""
    run = _ResizeRun(self, slice_axis="fsdp").run()
    self.assertEqual([(i, type(e)) for i, e in run.quarantines], [(1, jax.errors.JaxRuntimeError)])
    self.assertEqual((run.recoveries, run.rejoins), ([(1, 0)], [1]))
    self.assertEqual(run.meshes[1], [(2, 2, 1.0, 2), (1, 1, 0.5, 1), (2, 2, 1.0, 2)])
    # Its fragments, flattened on one fsdp shard, are reordered into the two-shard order of its peer.
    self.assertNotEmpty(run.loops[1][1].transfer._wire_orders[1])  # pylint: disable=protected-access
    self._assert_tokens_follow_the_mesh(run, recovered=True)
    self._assert_outer_steps_match_a_host_reference(run)
    merged = self._assert_merged_fragments_are_the_sent_params_in_full_size_order(run)
    self.assertNotIn(id(run.sends[1][run.fail_send - 1][0]), merged)  # Dropped as it went offline.

  def test_a_loss_below_every_allowed_count_still_recovers_from_a_peer(self):
    run = _ResizeRun(self, lost="all")
    run.return_on_quarantine = True
    run.run()
    self.assertEqual([(i, type(e)) for i, e in run.quarantines], [(1, jax.errors.JaxRuntimeError)])
    self.assertEqual((run.recoveries, run.rejoins), ([(1, 0)], [1]))
    self.assertEqual(run.meshes[1], [(2, 2, 1.0, 2), (2, 2, 1.0, 2)])  # Its slices were back: it kept its mesh.

  @parameterized.named_parameters(
      # A slice lost during a step: the step consumed its input, so the learner's state is lost.
      ("step_consumed_its_input", {"fail_in_step": True}, None, jax.errors.JaxRuntimeError, "small"),
      ("syncer_took_it_offline", {"offline_at_failure": True}, None, jax.errors.JaxRuntimeError, "small"),
      ("no_slice_is_down", {"lost": "none"}, None, jax.errors.JaxRuntimeError, "full"),
      ("staged_send_cannot_move", {}, "relocate", jax.errors.JaxRuntimeError, "small"),
      ("rebuild_fails", {}, "rebuild", jax.errors.JaxRuntimeError, "small"),
      ("grow_cannot_reshard", {}, "grow", _PEER_RECOVERY_NEEDED, "grown"),
  )
  def test_a_resize_that_cannot_go_on_in_place_recovers_from_a_peer(self, run_kwargs, broken, cause, path):
    """Learner 1 goes offline, copies learner 0's state onto its healthy slices, and the run completes."""
    first_call = []  # What the broken call got or raised, once it was made.
    if broken == "relocate":
      real_relocate = HostSnapshotStore.relocate

      def cannot_move(tree, mesh):
        del tree, mesh

      def relocate(store, params, mesh, move):
        if not first_call:  # A staged send that cannot move (e.g. only a lost host held it).
          first_call.append(mesh)
          move = cannot_move
        return real_relocate(store, params, mesh, move)

      self.enter_context(mock.patch.object(HostSnapshotStore, "relocate", relocate))
    elif broken == "rebuild":
      real_resize, error = threaded_diloco.resize_train_data, _slice_down()

      def resize_train_data(*args):
        first_call.append(error)
        if len(first_call) == 1:
          raise error
        return real_resize(*args)

      self.enter_context(mock.patch.object(threaded_diloco, "resize_train_data", resize_train_data))
    elif broken == "grow":
      real_move = threaded_diloco.move_to_resized_mesh

      def move_to_resized_mesh(tree, mesh, *, use_pathways):
        grows = jax.tree.leaves(tree)[0].sharding.mesh.size < mesh.size
        if grows and not first_call:
          first_call.append(mesh)
          return None  # A slice that holds a shard of its state went down again.
        return real_move(tree, mesh, use_pathways=use_pathways)

      self.enter_context(mock.patch.object(threaded_diloco, "move_to_resized_mesh", move_to_resized_mesh))
    run = _ResizeRun(self, **run_kwargs).run()

    self.assertEqual([(i, type(e)) for i, e in run.quarantines], [(1, cause)])
    if broken == "rebuild":
      self.assertIs(run.quarantines[0][1], first_call[0])
    self.assertEqual((run.recoveries, run.rejoins), ([(1, 0)], [1]))
    full, small = (2, 2, 1.0, 2), (1, 1, 0.5, 1)
    # Per train loop, whether it starts a new incarnation (its start, or a recovery) rather than going on in place.
    expected = {
        "small": ([full, small, full], [True, True, False]),  # Recovered onto one slice, grown back in place.
        "full": ([full, full], [True, True]),  # Recovered on its unchanged mesh.
        "grown": ([full, small, full], [True, False, True]),  # Shrunk in place, recovered onto both slices.
    }[path]
    self.assertEqual((run.meshes[1], [loop.start_last_sent == UNINITIALIZED_STEP for loop in run.loops[1]]), expected)
    self._assert_outer_steps_match_a_host_reference(run)

  def test_a_downsized_learners_checkpoint_restores_onto_its_full_mesh(self):
    run = _ResizeRun(self).run("enable_checkpointing=true", "checkpoint_period=1")
    self.assertEqual(run.quarantines, [])
    small = [(step, state) for learner, step, shape, state in run.saves if learner == 1 and shape["data"] == 1]
    self.assertNotEmpty(small)
    step, saved = small[0]
    grown = run.loops[1][-1]
    abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), grown.state)
    checkpointer = coordinated_checkpointing.LearnerCheckpointer(
        f"{self.output_dir}/threaded_diloco_unit/checkpoints", 1, grown.learner.config
    )
    try:
      restored, meta = checkpointer.restore(step, abstract, None)
    finally:
      checkpointer.close()
    self.assertEqual({leaf.sharding.mesh for leaf in jax.tree.leaves(restored)}, {grown.learner.mesh})
    self.assertEqual(len(_host_state(restored)), len(saved))
    for x, y in zip(_host_state(restored), saved):
      self.assertEqual(x.tobytes(), y.tobytes())
    self.assertLessEqual(meta.timestamp.vector_ts.syncer_step, step)


class _ElasticSource:
  """Stands in for a learner's Grain data: an `ElasticIterator` over example ids, read by MaxText's host iterator."""

  def __init__(self, learner_idx):
    self.learner_idx = learner_idx
    self.iterators = []

  def create_train_data(self, config, mesh, recorder, checkpoint_manager):
    """Stands in for `train_utils.create_train_data`: a new iterator, at the start of the data, of `config`'s batch."""
    del recorder, checkpoint_manager
    dataset = grain.MapDataset.range(10_000).map(lambda i: {"inputs": np.full((2,), i, np.int32)})
    elastic = ElasticIterator(
        dataset,
        global_batch_size=_NUM_LEARNERS * config.global_batch_size_to_load,  # Every learner's (data replica's) batch.
        shard_options=grain.ShardOptions(self.learner_idx, _NUM_LEARNERS),
    )
    iterator = multihost_dataloading.MultiHostDataLoadIterator(elastic, mesh)
    self.iterators.append(iterator)
    return iterator, None, None, None


class ResizeDataTest(parameterized.TestCase):
  """A resized learner's data shrinks and grows with its batch, from its position, repeating nothing."""

  def test_an_elastic_iterator_reads_on_at_the_new_batch(self):
    _skip_unless_four_devices(self)
    source = _ElasticSource(learner_idx=1)
    self.enter_context(mock.patch.object(threaded_diloco.train_utils, "create_train_data", source.create_train_data))
    devices = np.array(jax.devices()[2:4])
    full, small = Mesh(devices, ("data",)), Mesh(devices[:1], ("data",))

    def config(batch):
      return types.SimpleNamespace(dataset_type="grain", global_batch_size_to_load=batch)

    iterator, _, _, _ = source.create_train_data(config(2), full, None, None)
    read, old_eval_iterators = [], []
    for mesh, batch, steps in ((full, 2, 2), (small, 1, 3), (full, 2, 2)):
      if read:
        old_eval_iterators.append(mock.Mock(name="eval_iterator"))
        iterator, _, _ = threaded_diloco.resize_train_data(config(batch), mesh, iterator, old_eval_iterators[-1])
      for _ in range(steps):
        rows = next(iterator)["inputs"]
        self.assertEqual((rows.shape[0], rows.sharding.mesh), (batch, mesh))
        read.extend(np.asarray(rows)[:, 0].tolist())
    # The learner's own data shard (every K-th example), in order, each example once, as without resizes.
    self.assertEqual(read, list(range(1, 1 + _NUM_LEARNERS * 11, _NUM_LEARNERS)))
    for old in old_eval_iterators:
      old.close.assert_called_once_with()


_GRAIN_ELASTIC = {
    "dataset_type": "grain",
    "grain_train_files": "/unused/*.array_record",
    "grain_file_type": "arrayrecord",
    "grain_use_elastic_iterator": True,
    "packing": False,
}
# Grain's ElasticIterator over an IterDataset (packing or a mixture) needs these to pass the other validators.
_GRAIN_ITER_DATASET = {**_GRAIN_ELASTIC, "grain_worker_count": 0, "elastic_backup_kind": "checkpoint"}


class UpsizeCheckTest(parameterized.TestCase):
  """A downsized learner's check, at a step boundary, for slices back."""

  def _loop(self, probe_error):
    """A train loop whose finished health check raised `probe_error`, of a learner that may grow."""
    loop = threaded_diloco._TrainLoop.__new__(threaded_diloco._TrainLoop)  # pylint: disable=protected-access
    loop.learner = types.SimpleNamespace(
        may_upsize=lambda returned=None: returned is None or bool(returned),
        channel=InterThreadChannel(1),
        elastic=types.SimpleNamespace(probe_inactive_slices=frozenset),  # None back.
    )
    loop.config = types.SimpleNamespace(diloco_learner_slice_poll_seconds=0.001)
    loop.probe_pool = concurrent.futures.ThreadPoolExecutor(1)
    self.addCleanup(loop.probe_pool.shutdown)
    loop._probe, loop._next_probe = concurrent.futures.Future(), 0.0  # pylint: disable=protected-access
    loop._probe.set_exception(probe_error)  # pylint: disable=protected-access
    return loop

  def test_a_check_that_hits_a_slice_still_down_finds_none_back(self):
    loop = self._loop(_slice_down())
    self.assertFalse(loop._upsize_due())  # pylint: disable=protected-access
    self.assertEqual(loop._probe.result(timeout=10), frozenset())  # pylint: disable=protected-access  # It checks again.

  def test_another_failure_of_the_check_is_raised(self):
    with self.assertRaisesRegex(ValueError, "health check failed"):
      self._loop(ValueError("health check failed"))._upsize_due()  # pylint: disable=protected-access


class ResizeConfigTest(parameterized.TestCase):
  """Which slice counts a learner may train on."""

  _PER_LEARNER = {
      "elastic_enabled": True,
      "enable_single_controller": True,
      "diloco_policy": "minimum_ready",
      "diloco_endpoint_mode": "pull",
  }

  @parameterized.named_parameters(
      ("tfds", {"dataset_type": "tfds"}, "needs synthetic data or grain's ElasticIterator"),
      (
          "grain_without_elastic_iterator",
          {"dataset_type": "grain", "grain_train_files": "/unused/*.array_record"},
          "needs synthetic data or grain's ElasticIterator",
      ),
      (
          "grain_partial_loading",
          {**_GRAIN_ELASTIC, "expansion_factor_real_data": 0.5},
          "needs synthetic data or grain's ElasticIterator",
      ),
      # The packer's bins follow the per-host batch, which a resize changes: its state would not carry over.
      ("grain_packing", {**_GRAIN_ITER_DATASET, "packing": True}, "set packing=False"),
      (
          "grain_mixture",
          {**_GRAIN_ITER_DATASET, "grain_train_files": "/unused/a*.array_record;/unused/b*.array_record"},
          "use no dataset mixture",
      ),
      ("repeated", {"diloco_learner_allowed_slice_counts": [1, 1]}, "repeated counts"),
  )
  def test_invalid_counts_are_rejected(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      _config(**{**self._PER_LEARNER, "diloco_learner_allowed_slice_counts": [1], **overrides})

  @parameterized.named_parameters(("synthetic", {}), ("grain_elastic_iterator", _GRAIN_ELASTIC))
  def test_data_whose_position_carries_over_is_accepted(self, overrides):
    config = _config(**self._PER_LEARNER, diloco_learner_allowed_slice_counts=[1], **overrides)
    self.assertEqual(config.diloco_learner_allowed_slice_counts, [1])

  def test_counts_need_per_learner_elasticity(self):
    with self.assertRaisesRegex(ValueError, "needs per-learner elasticity"):
      _config(diloco_learner_allowed_slice_counts=[1])

  def test_a_replay_never_resizes_its_learners(self):
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as tape:  # Never parsed: the config is rejected first.
      replay = {"diloco_policy": "replay", "diloco_endpoint_mode": "pull", "diloco_replay_tape_path": tape.name}
      with self.assertRaisesRegex(ValueError, "diloco_policy='replay' replays its tape's learners on all of their"):
        _config(**replay, diloco_learner_allowed_slice_counts=[1])

  def test_a_learner_on_half_of_its_slices_has_half_of_its_batch_and_devices(self):
    config = _config(**self._PER_LEARNER, ici_diloco_parallelism=2, diloco_learner_allowed_slice_counts=[1])
    full = threaded_diloco.make_learner_config(config, 1)
    half = threaded_diloco.make_learner_config(config, 1, fractions.Fraction(1, 2))
    for field in ("global_batch_size_to_train_on", "global_batch_size_to_load", "num_target_devices"):
      self.assertEqual(2 * getattr(half, field), getattr(full, field), field)

  def test_counts_must_divide_the_learners_batch(self):
    _skip_unless_four_devices(self)
    self.enter_context(
        mock.patch.object(pw_elastic, "get_slice_to_devices", lambda devices: {i: [x] for i, x in enumerate(devices)})
    )
    mesh = Mesh(np.array(jax.devices()[:2]).reshape(2, 1), ("data", "fsdp"))
    overrides = {**self._PER_LEARNER, "ici_data_parallelism": 2, "diloco_learner_allowed_slice_counts": [1]}
    manager = threaded_diloco.learner_elastic_manager(_config(**overrides), 0, mesh)
    self.assertEqual(manager.allowed_slice_counts, {1, 2})  # Its full count is always allowed.
    with self.assertRaisesRegex(ValueError, "on 1/2 of its slices trains on 1/2 of global_batch_size_to_train_on"):
      threaded_diloco.learner_elastic_manager(_config(**overrides, per_device_batch_size=0.5), 0, mesh)

  def test_counts_must_split_the_slice_axis_evenly(self):
    _skip_unless_four_devices(self)
    d = jax.devices()
    self.enter_context(mock.patch.object(pw_elastic, "get_slice_to_devices", lambda devices: {0: [d[0]], 1: d[1:3]}))
    mesh = Mesh(np.array(d[:3]).reshape(3, 1), ("data", "fsdp"))  # Slice 0 holds one index of "data", slice 1 two.
    config = _config(**self._PER_LEARNER, diloco_learner_allowed_slice_counts=[1])
    with self.assertRaisesRegex(ValueError, r"split its 'data' axis of size 3 unevenly: it cannot train on 1 of them"):
      threaded_diloco.learner_elastic_manager(config, 0, mesh)

  def test_counts_must_divide_every_dimension_sharded_over_the_slice_axis(self):
    _skip_unless_four_devices(self)
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(4, 1), ("fsdp", "data"))
    elastic = LearnerElasticManager(
        0,
        mesh,
        {i: [x] for i, x in enumerate(mesh.devices.flat)},
        "fsdp",
        allowed_slice_counts=[3, 4],
        max_recoveries=0,
        poll_interval_seconds=1.0,
    )
    learner = types.SimpleNamespace(
        elastic=elastic, mesh=mesh, learner_idx=0, config=types.SimpleNamespace(diloco_learner_slice_axis="fsdp")
    )
    state = {"w": jax.device_put(jnp.zeros((12, 8)), NamedSharding(mesh, P(None, "fsdp")))}
    with self.assertRaisesRegex(ValueError, r"cannot train on 3 of its slices: \['w'\] has shape \(12, 8\)"):
      threaded_diloco.Learner._check_slice_counts(learner, state)  # pylint: disable=protected-access
    state = {"w": jax.device_put(jnp.zeros((12, 8)), NamedSharding(mesh, P("fsdp", None)))}  # 12 splits 3 ways.
    threaded_diloco.Learner._check_slice_counts(learner, state)  # pylint: disable=protected-access
