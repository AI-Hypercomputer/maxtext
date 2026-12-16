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

"""Unit tests for Decoupled DiLoCo pull-based fragment messages.

CPU devices stand in for both a learner's accelerators and its colocated host CPUs: disjoint device subsets model the
TPU case, and identical subsets model a CPU-only backend, where `colocated_cpu_devices` returns the learner's own
devices.
"""

import gc
import threading
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.trainers.diloco.decoupled.deferred_message import (
    EndpointMode,
    HostSnapshotStore,
    MaterializedMessage,
    SnapshotReleasedError,
)
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP, VectorTimestamp
from maxtext.trainers.diloco.utils.fragment_transfer import FragmentTransfer, move_fragment
from maxtext.trainers.diloco.utils.fragmenter import FragmentedTreeManipulator

_NUM_DEVICES = 4
_NUM_LAYERS = 4
_NUM_FRAGMENTS = 3  # Fragment 0 (non-scanned leaves and bucket remainders) and two layer fragments.
_CONFIG = SimpleNamespace(
    num_decoder_layers=_NUM_LAYERS,
    num_diloco_fragments=_NUM_FRAGMENTS,
    use_sequential_layers=False,
    param_scan_axis=0,
    diloco_bucketize_non_scanned=True,
)
_TS = CompositeTimestamp(VectorTimestamp.initial_for_learner(num_learners=1, learner_id=0))
_BACKEND_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"
_LONG_TIMEOUT_S = 60.0  # A wait that must end through a notification, never by expiry.
# (learner devices, host staging devices, syncer target devices) as indices into jax.devices().
_DISJOINT = ((0, 1), (2, 3), (2, 3))  # TPU-like: host CPUs are other devices; the syncer runs on them.
_PLACEMENTS = (
    ("disjoint", _DISJOINT),
    ("overlapping", ((0, 1), (0, 1), (0, 1))),  # CPU-only backend: staging on the learner's own devices.
    ("same_devices_other_order", ((0, 1), (1, 0), (1, 0))),
    ("dedicated_syncer", ((0, 1), (2, 3), (3,))),
)

# A train step that donates (and on CPU updates in place) every parameter buffer, like MaxText's `p_train_step`.
_train_step = jax.jit(lambda params: jax.tree.map(lambda x: x + 1.0, params), donate_argnums=0)


def _mesh(device_ids):
  devices = jax.devices()
  return Mesh(np.array([devices[i] for i in device_ids]), ("fsdp",))


def _params(mesh, mlp_shape=(4, 8)):
  """Scanned stacks (sharded and replicated), a sharded vector and a bucketized table.

  Integer-valued float32, so `_train_step` increments are exact and `extract(params + s) == extract(params) + s`.
  """
  keys = iter(jax.random.split(jax.random.PRNGKey(0), 4))

  def leaf(shape, spec):
    return jax.device_put(jnp.round(100.0 * jax.random.normal(next(keys), shape)), NamedSharding(mesh, spec))

  return {
      "decoder": {
          "layers": {"mlp": leaf((_NUM_LAYERS, *mlp_shape), P(None, None, "fsdp")), "norm": leaf((_NUM_LAYERS, 4), P())},
          "final_norm": leaf((8,), P("fsdp")),
      },
      # 11 rows over 2 layer fragments: a 5-row bucket per layer fragment and a 1-row remainder in fragment 0.
      "token_embedder": {"embedding": leaf((11, 8), P(None, "fsdp"))},
  }


def _learner(learner_ids, host_ids, max_snapshots=4, mlp_shape=(4, 8)):
  """Learner params, its FragmentTransfer, and a HostSnapshotStore staging on `host_ids`."""
  params = _params(_mesh(learner_ids), mlp_shape)
  transfer = FragmentTransfer(FragmentedTreeManipulator.create(params, _CONFIG), params)
  store = HostSnapshotStore(transfer, params, _mesh(host_ids), max_snapshots)
  return params, transfer, store


def _to_numpy(fragment):
  # np.array copies: an np.asarray view of a CPU buffer would keep it referenced and make JAX skip its donation.
  return {key: np.array(value) for key, value in fragment.items()}


def _reference_fragments(transfer, params):
  """Every fragment of `params` as extracted on the learner, on the host as NumPy (survives donation of `params`)."""
  return {f: _to_numpy(transfer.extract(params, f)) for f in range(_NUM_FRAGMENTS)}


def _shard_bytes(arrays):
  return sum(shard.data.nbytes for x in arrays for shard in x.addressable_shards)


def _bytes_on(device_ids):
  """Bytes of the distinct live buffers on the given devices."""
  gc.collect()  # Drop unreachable cycles (e.g. tracebacks of caught exceptions) that still reference arrays.
  devices = {jax.devices()[i] for i in device_ids}
  # Keyed by buffer: the single-device arrays `addressable_shards` caches alias their parent's buffers.
  buffers = {
      (shard.device, shard.data.unsafe_buffer_pointer()): shard.data.nbytes
      for x in jax.live_arrays()
      if not x.is_deleted()
      for shard in x.addressable_shards
      if shard.device in devices
  }
  return sum(buffers.values())


def _tree_bytes(tree):
  return sum(leaf.nbytes for leaf in jax.tree.leaves(tree))


def _envelope(order_key, payload, timestamp=_TS):
  return Envelope(sender_id=0, order_key=order_key, timestamp=timestamp, payload=payload)


def _run_threads(channel, *targets):
  """Runs `targets` concurrently; the first failure aborts `channel` (waking blocked peers) and is re-raised."""
  errors = []

  def run(target):
    try:
      target()
    except BaseException as e:  # pylint: disable=broad-exception-caught
      errors.append(e)
      channel.abort(e)

  threads = [threading.Thread(target=run, args=(target,)) for target in targets]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join(_LONG_TIMEOUT_S)
  if any(thread.is_alive() for thread in threads):
    raise AssertionError("A test thread did not finish.")
  if errors:
    raise errors[0]


class DeferredMessageTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.device_count() < _NUM_DEVICES:
      self.skipTest(f"Needs {_NUM_DEVICES} devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  def _assert_fragment(self, fragment, expected, target_mesh, offset=0.0):
    """`fragment` holds exactly `expected` (+ `offset`), entirely on `target_mesh`."""
    self.assertEqual(sorted(fragment), sorted(expected))
    for key, value in fragment.items():
      self.assertEqual(value.sharding.mesh, target_mesh, key)
      np.testing.assert_array_equal(np.asarray(value), expected[key] + offset, err_msg=key)

  @parameterized.named_parameters(*_PLACEMENTS)
  def test_snapshot_survives_donation_and_pulls_match_learner_extraction(self, placement):
    learner_ids, host_ids, target_ids = placement
    params, transfer, store = _learner(learner_ids, host_ids)
    target_mesh = _mesh(target_ids)
    expected = _reference_fragments(transfer, params)
    staged_values = jax.tree.map(np.array, params)  # Copies; see `_to_numpy`.

    message = store.stage(1, params)
    next_params = _train_step(params)  # Donates `params` right after staging, as the next learner step does.
    self.assertTrue(all(leaf.is_deleted() for leaf in jax.tree.leaves(params)))  # The donation really happened.

    manipulator = transfer.manipulator
    for f in range(_NUM_FRAGMENTS):
      fragment = message.materialize(f, target_mesh)
      # Same keys, values and 1-D order as the learner's own extraction, so the learner can apply the synced result.
      self._assert_fragment(fragment, expected[f], target_mesh)
      # Fresh copies: untouched leaves of the reference would otherwise alias `next_params`, which `apply` donates.
      reference = manipulator.apply_flat_fragment(
          jax.tree.map(jnp.array, jax.tree.map(np.array, next_params)),
          f,
          manipulator.get_flat_fragment(jax.tree.map(jnp.array, staged_values), f),
      )
      next_params = transfer.apply(next_params, f, move_fragment(fragment, transfer.mesh))
      jax.tree.map(np.testing.assert_array_equal, next_params, reference)

  @parameterized.named_parameters(("learner_mesh", 0), ("host_mesh", 1), ("target_mesh", 2))
  def test_materialize_under_the_callers_mesh_context(self, context_index):
    """Learner threads run under `jax.set_mesh(learner_mesh)`, and the syncer may run under its own mesh."""
    placement = ((0, 1), (2, 3), (3,))
    params, transfer, store = _learner(placement[0], placement[1])
    target_mesh = _mesh(placement[2])
    expected = _reference_fragments(transfer, params)
    with jax.set_mesh(transfer.mesh):  # The learner stages under its own mesh (`Learner.on_mesh()`).
      deferred = store.stage(1, params)
      pushed = MaterializedMessage(2, move_fragment(transfer.extract(params, 2), _mesh(placement[1])))

    with jax.set_mesh(_mesh(placement[context_index])):
      for f in range(_NUM_FRAGMENTS):
        self._assert_fragment(deferred.materialize(f, target_mesh), expected[f], target_mesh)
      self._assert_fragment(pushed.materialize(2, target_mesh), expected[2], target_mesh)

  def test_messages_carry_their_step_metrics_on_device_past_a_release(self):
    learner_ids, host_ids, _ = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids)
    loss = jnp.float32(2.5)
    staged = store.stage(1, params, {"learning/loss": loss})
    pushed = MaterializedMessage(2, move_fragment(transfer.extract(params, 2), _mesh(host_ids)), {"learning/loss": loss})
    for message in (staged, pushed):
      message.release()  # The syncer's telemetry reads them after the mailbox released the message.
      self.assertIs(message.metrics["learning/loss"], loss)
    self.assertIsNone(store.stage(2, params).metrics)
    self.assertIsNone(MaterializedMessage(2, {}).metrics)  # E.g. an update replayed from a checkpoint.

  def test_async_copy_is_ordered_before_donation_of_large_params(self):
    learner_ids, host_ids, target_ids = _DISJOINT
    # 16 MiB of scanned weights, so the asynchronous host copy is still running when the donation is dispatched.
    params, transfer, store = _learner(learner_ids, host_ids, mlp_shape=(512, 2048))
    expected = _reference_fragments(transfer, params)
    _train_step(jax.tree.map(jnp.copy, params))  # Compile first, so the donation below is dispatched immediately.

    message = store.stage(1, params)
    params = _train_step(params)
    params = _train_step(params)

    for f in range(_NUM_FRAGMENTS):
      self._assert_fragment(message.materialize(f, _mesh(target_ids)), expected[f], _mesh(target_ids))

  @parameterized.parameters(0, 1, 2)
  def test_materialize_moves_only_the_requested_fragment(self, fragment_id):
    # Learner, host and syncer devices are all disjoint, so every byte that lands on the syncer was transferred.
    learner_ids, host_ids, target_ids = (0,), (1,), (2,)
    params, transfer, store = _learner(learner_ids, host_ids)
    target_mesh = _mesh(target_ids)
    expected = _reference_fragments(transfer, params)
    message = store.stage(1, params)
    target_before = _bytes_on(target_ids)
    transferred = []  # Bytes passed to each explicit `jax.device_put`.
    device_put = jax.device_put

    def spy(x, *args, **kwargs):
      transferred.append(_tree_bytes(x))
      return device_put(x, *args, **kwargs)

    # Explicit copies all go through the spy, and the guard rejects implicit device-to-device copies (e.g. a jit
    # argument fetched from another mesh). The plain guard would also reject the fragment index's host-to-device copy.
    with mock.patch.object(jax, "device_put", spy), jax.transfer_guard_device_to_device("disallow"):
      fragment = message.materialize(fragment_id, target_mesh)

    fragment_bytes = sum(value.nbytes for value in expected[fragment_id].values())
    self.assertEqual(transferred, [fragment_bytes])  # One copy of the fragment; the full tree never moves.
    self._assert_fragment(fragment, expected[fragment_id], target_mesh)
    self.assertEqual(_bytes_on(target_ids) - target_before, fragment_bytes)

  def test_watermark_eviction_and_reset_free_unpulled_snapshots(self):
    learner_ids, host_ids, target_ids = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids)
    expected = _reference_fragments(transfer, params)
    snapshot_bytes = _shard_bytes(jax.tree.leaves(params))  # Same mesh shape and specs on the host devices.
    channel = InterThreadChannel(num_learners=1)
    mailbox = channel.to_syncer[0]
    host_before = _bytes_on(host_ids)

    messages = {}
    for step in (2, 4, 6):
      messages[step] = store.stage(step, params)
      mailbox.put(_envelope(step, messages[step]))
    self.assertEqual(store.size, 3)
    self.assertEqual(_bytes_on(host_ids) - host_before, 3 * snapshot_bytes)

    self.assertEqual(mailbox.advance_watermark(6), 2)  # Evicts (and releases) steps 2 and 4, never pulled.
    self.assertEqual(store.size, 1)
    self.assertEqual(_bytes_on(host_ids) - host_before, snapshot_bytes)  # Their host memory is really freed.
    for step in (2, 4):
      with self.assertRaises(SnapshotReleasedError):
        messages[step].materialize(1, _mesh(target_ids))
    self._assert_fragment(messages[6].materialize(1, _mesh(target_ids)), expected[1], _mesh(target_ids))

    channel.reset_participant(0)  # E.g. the learner rejoins: everything it posted is dropped.
    self.assertEqual(store.size, 0)
    self.assertEqual(_bytes_on(host_ids), host_before)

  def test_superseded_and_rejected_envelopes_release_their_snapshots(self):
    learner_ids, host_ids, target_ids = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids)
    expected = _reference_fragments(transfer, params)
    mailbox = InterThreadChannel(num_learners=1).to_syncer[0]

    first, second = store.stage(2, params), store.stage(2, params)
    mailbox.put(_envelope(2, first))
    mailbox.put(_envelope(2, second))  # Same key: the mailbox replaces `first` and releases it.
    self.assertEqual(store.size, 1)
    with self.assertRaises(SnapshotReleasedError):
      first.materialize(0, _mesh(target_ids))
    self._assert_fragment(second.materialize(0, _mesh(target_ids)), expected[0], _mesh(target_ids))

    mailbox.advance_watermark(4)
    self.assertFalse(mailbox.put(_envelope(3, store.stage(3, params))))  # Below the watermark: rejected, released.
    self.assertEqual(store.size, 0)

  def test_store_raises_instead_of_dropping_a_live_snapshot(self):
    learner_ids, host_ids, target_ids = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids, max_snapshots=2)
    expected = _reference_fragments(transfer, params)
    first, second = store.stage(1, params), store.stage(2, params)

    with self.assertRaisesRegex(RuntimeError, r"Cannot stage local step 3: max_snapshots=2 .*local steps \[1, 2\]"):
      store.stage(3, params)
    self.assertEqual(store.size, 2)
    self._assert_fragment(first.materialize(2, _mesh(target_ids)), expected[2], _mesh(target_ids))

    first.release()
    first.release()  # Idempotent: the mailbox and a reset may both release the same message.
    third = store.stage(3, params)
    self.assertEqual(store.size, 2)
    self._assert_fragment(third.materialize(0, _mesh(target_ids)), expected[0], _mesh(target_ids))
    del second

  def test_full_store_and_failed_copy_do_not_hold_extra_slots(self):
    learner_ids, host_ids, target_ids = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids, max_snapshots=1)
    expected = _reference_fragments(transfer, params)
    copies = []
    device_put = jax.device_put

    def counting_device_put(x, *args, **kwargs):
      copies.append(_tree_bytes(x))
      return device_put(x, *args, **kwargs)

    def failing_device_put(x, *args, **kwargs):
      raise RuntimeError("copy failed")

    with mock.patch.object(jax, "device_put", failing_device_put):
      with self.assertRaisesRegex(RuntimeError, "copy failed"):
        store.stage(1, params)
    self.assertEqual(store.size, 0)
    staged = store.stage(2, params)  # The failed copy's reserved slot was given back.
    with mock.patch.object(jax, "device_put", counting_device_put):
      with self.assertRaisesRegex(RuntimeError, "max_snapshots=1"):
        store.stage(3, params)
    self.assertEqual(copies, [])  # A full store raises before dispatching another full copy.
    self._assert_fragment(staged.materialize(1, _mesh(target_ids)), expected[1], _mesh(target_ids))

  @parameterized.parameters(1, 2)
  def test_concurrent_learner_and_syncer_stay_within_snapshot_bound(self, tau):
    """A learner thread (donating steps, staging, throttled) races a syncer thread (evicting and pulling).

    The throttle and eviction here are a test harness modelled on the M3 policies, which own them in the trainer: the
    learner stages completed step `s` only if `s - max(seen, 0) <= tau * H`, and the syncer evicts older unpulled
    envelopes before a pull and the pulled one after it, before acknowledging. Live snapshots then never exceed tau.
    """
    steps_between_syncs, num_syncs = 2, 8
    learner_ids, host_ids, target_ids = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids, max_snapshots=tau)
    target_mesh = _mesh(target_ids)
    expected = _reference_fragments(transfer, params)
    final_step = num_syncs * steps_between_syncs
    channel = InterThreadChannel(num_learners=1)
    pulled_steps = []

    def learner():
      learner_params = params
      for step in range(steps_between_syncs, final_step + 1, steps_between_syncs):
        while True:
          ack = channel.to_learner[0].peek_latest()
          seen = INITIAL_STEP if ack is None else ack.timestamp.vector_ts.learner_step(0)
          # max(seen, 0): from INITIAL_STEP, `step - seen` for the first update (H + 1) would exceed tau * H when
          # tau == 1, and no acknowledgement can come before that first update.
          if step - max(seen, 0) <= tau * steps_between_syncs:
            break
          if not channel.to_learner[0].wait_for_key(-1 if ack is None else ack.order_key, _LONG_TIMEOUT_S):
            raise TimeoutError("No acknowledgement from the syncer.")
        for _ in range(steps_between_syncs):
          learner_params = _train_step(learner_params)
        channel.to_syncer[0].put(_envelope(step, store.stage(step, learner_params)))

    def syncer():
      consumed, syncer_step = 0, 0
      while consumed < final_step:
        if not channel.to_syncer[0].wait_for_key(consumed, _LONG_TIMEOUT_S):
          raise TimeoutError("No update from the learner.")
        envelope = channel.to_syncer[0].peek_latest()
        channel.to_syncer[0].advance_watermark(envelope.order_key)  # Frees every older, unpulled snapshot.
        f = syncer_step % _NUM_FRAGMENTS
        self._assert_fragment(envelope.payload.materialize(f, target_mesh), expected[f], target_mesh, envelope.order_key)
        consumed = envelope.order_key
        channel.to_syncer[0].advance_watermark(consumed + 1)  # Frees the pulled snapshot.
        pulled_steps.append(consumed)
        ack_ts = CompositeTimestamp(VectorTimestamp((consumed, syncer_step)))
        channel.to_learner[0].put(Envelope(sender_id=1, order_key=syncer_step, timestamp=ack_ts))
        syncer_step += 1

    _run_threads(channel, learner, syncer)  # The store raises in the learner thread if the bound is exceeded.
    self.assertEqual(pulled_steps[-1], final_step)
    self.assertEqual(store.size, 0)

  def test_concurrent_materialize_release_and_stage(self):
    learner_ids, host_ids, target_ids = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids)
    expected = _reference_fragments(transfer, params)
    channel = InterThreadChannel(num_learners=1)
    for _ in range(5):  # Rounds with different interleavings; every assertion holds for any interleaving.
      self._race_pulls_against_releases(params, store, channel, expected, _mesh(target_ids))

  def _race_pulls_against_releases(self, params, store, channel, expected, target_mesh):
    """Starts a syncer pulling, a reset and a direct release dropping, and the learner staging, all at once."""
    staged = [store.stage(step, params) for step in (1, 2, 3)]
    for message in staged:
      channel.to_syncer[0].put(_envelope(message.local_step, message))
    barrier = threading.Barrier(4)
    outcomes, restaged = [], []

    def syncer():
      barrier.wait()
      for message in staged:
        for f in range(_NUM_FRAGMENTS):
          try:
            outcomes.append((f, message.materialize(f, target_mesh)))
          except SnapshotReleasedError as e:
            outcomes.append((f, e))

    def resetter():  # E.g. a restarting learner's reset, which releases every queued message from its thread.
      barrier.wait()
      channel.reset_participant(0)

    def releaser():  # Races the reset: releases must be idempotent.
      barrier.wait()
      for message in reversed(staged):
        message.release()

    def stager():  # The learner stages its next step meanwhile.
      barrier.wait()
      restaged.append(store.stage(4, params))

    _run_threads(channel, syncer, resetter, releaser, stager)
    self.assertEqual(store.size, 1)
    self.assertLen(outcomes, len(staged) * _NUM_FRAGMENTS)
    for f, outcome in outcomes:  # Each pull either completed with the right values or saw the release.
      if not isinstance(outcome, SnapshotReleasedError):
        self._assert_fragment(outcome, expected[f], target_mesh)
    for message in staged:
      with self.assertRaises(SnapshotReleasedError):
        message.materialize(0, target_mesh)
    self._assert_fragment(restaged[0].materialize(1, target_mesh), expected[1], target_mesh)
    restaged[0].release()
    self.assertEqual(store.size, 0)

  def test_pulled_fragment_is_self_contained_and_replays_as_materialized_message(self):
    learner_ids, host_ids, _ = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids)
    host_mesh = _mesh(host_ids)  # Syncer colocated with the staging devices: the move to it is a no-op.
    expected = _reference_fragments(transfer, params)
    message = store.stage(4, params)

    # Donating a pulled fragment (as `concatenate_by_mesh_axis` does) must not touch the snapshot.
    donated = message.materialize(0, host_mesh)
    jax.jit(lambda fragment: jax.tree.map(lambda x: x * 0.0, fragment), donate_argnums=0)(donated)
    self.assertTrue(all(value.is_deleted() for value in donated.values()))
    logged = message.materialize(0, host_mesh)  # E.g. kept in a checkpoint's in-flight log.
    message.release()
    self._assert_fragment(logged, expected[0], host_mesh)  # Still valid after its snapshot is evicted.

    # On restore, the logged fragment is re-injected as a MaterializedMessage and pulled like any other update.
    channel = InterThreadChannel(num_learners=1)
    channel.inject_replay_messages(0, [_envelope(4, MaterializedMessage(0, logged))])
    replayed = channel.to_syncer[0].peek_latest().payload
    self._assert_fragment(replayed.materialize(0, _mesh((3,))), expected[0], _mesh((3,)))
    with self.assertRaisesRegex(ValueError, "carries fragment 0, not fragment 1"):
      replayed.materialize(1, host_mesh)
    channel.to_syncer[0].advance_watermark(5)
    with self.assertRaises(SnapshotReleasedError):
      replayed.materialize(0, host_mesh)

  def test_push_message_carries_the_eagerly_extracted_fragment(self):
    learner_ids, host_ids, target_ids = _DISJOINT
    params, transfer, _ = _learner(learner_ids, host_ids)
    expected = _reference_fragments(transfer, params)
    # PUSH: the learner extracts the scheduled fragment and moves it to its host devices before the next step.
    message = MaterializedMessage(1, move_fragment(transfer.extract(params, 1), _mesh(host_ids)))
    _train_step(params)
    self._assert_fragment(message.materialize(1, _mesh(target_ids)), expected[1], _mesh(target_ids))

    # On the fragment's own mesh too, the caller owns the result: donating it leaves the message intact.
    pulled = message.materialize(1, _mesh(host_ids))
    jax.jit(lambda fragment: jax.tree.map(lambda x: x * 0.0, fragment), donate_argnums=0)(pulled)
    self.assertTrue(all(value.is_deleted() for value in pulled.values()))
    self._assert_fragment(message.materialize(1, _mesh(host_ids)), expected[1], _mesh(host_ids))

  def test_non_owning_pull_aliases_only_on_the_fragments_own_mesh(self):
    learner_ids, host_ids, _ = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids)
    expected = _reference_fragments(transfer, params)
    fragment = move_fragment(transfer.extract(params, 1), _mesh(host_ids))
    message = MaterializedMessage(1, fragment)
    aliased = message.materialize(1, _mesh(host_ids), owned=False)
    self.assertTrue(all(aliased[key] is fragment[key] for key in fragment))  # No copy.
    moved = message.materialize(1, _mesh(learner_ids), owned=False)  # Other devices: copied.
    self._assert_fragment(moved, expected[1], _mesh(learner_ids))
    self.assertFalse(any(moved[key] is fragment[key] for key in fragment))
    with self.assertRaisesRegex(ValueError, "carries fragment 1, not fragment 2"):
      message.materialize(2, _mesh(host_ids), owned=False)
    message.release()
    with self.assertRaises(SnapshotReleasedError):
      message.materialize(1, _mesh(host_ids), owned=False)
    # A pulled snapshot fragment is always new buffers, so the flag changes nothing for a PULL message.
    deferred = store.stage(0, params)
    self._assert_fragment(deferred.materialize(1, _mesh(learner_ids), owned=False), expected[1], _mesh(learner_ids))

  def test_repeated_stage_and_materialize_do_not_recompile(self):
    learner_ids, host_ids, target_ids = _DISJOINT
    params, _, store = _learner(learner_ids, host_ids)
    target_mesh = _mesh(target_ids)
    compiles = []

    def on_event(event, duration_secs, **kwargs):
      del duration_secs
      if event == _BACKEND_COMPILE_EVENT:
        compiles.append(kwargs.get("fun_name"))

    def cycle(step, params):
      params = _train_step(params)
      message = store.stage(step, params)
      fragments = [message.materialize(f, target_mesh) for f in range(_NUM_FRAGMENTS)]
      message.release()
      jax.block_until_ready(fragments)
      return params

    params = cycle(1, params)  # Compiles the train step and the two host extraction executables.
    jax.monitoring.register_event_duration_secs_listener(on_event)
    self.addCleanup(jax.monitoring.unregister_event_duration_listener, on_event)
    for step in range(2, 5):
      params = cycle(step, params)
    self.assertEqual(compiles, [])

  def test_invalid_arguments_raise(self):
    learner_ids, host_ids, _ = _DISJOINT
    params, transfer, store = _learner(learner_ids, host_ids)
    with self.assertRaisesRegex(ValueError, "max_snapshots must be >= 1"):
      HostSnapshotStore(transfer, params, _mesh(host_ids), 0)
    with self.assertRaisesRegex(ValueError, "host_mesh must have the learner mesh's axis names and shape"):
      HostSnapshotStore(transfer, params, _mesh((3,)), 1)

    class _Accelerator:  # Stand-in for a TPU device: snapshots must never be staged in HBM.
      device_kind = "TPU v5p"

    accelerator_mesh = Mesh(np.array([jax.devices()[2], _Accelerator()], dtype=object), ("fsdp",))
    with self.assertRaisesRegex(ValueError, r"host_mesh must hold only CPU devices.*TPU v5p"):
      HostSnapshotStore(transfer, params, accelerator_mesh, 1)
    unsharded = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), params)
    with self.assertRaisesRegex(ValueError, "Every parameter needs a NamedSharding"):
      HostSnapshotStore(transfer, unsharded, _mesh(host_ids), 1)
    with self.assertRaisesRegex(ValueError, "tree structure"):
      store.stage(1, params["decoder"])
    with self.assertRaisesRegex(ValueError, "fragment_idx"):
      store.stage(1, params).materialize(_NUM_FRAGMENTS, _mesh(host_ids))
    self.assertIs(EndpointMode("pull"), EndpointMode.PULL)  # Parsed from a config string.


if __name__ == "__main__":
  absltest.main()
