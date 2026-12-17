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

"""Unit tests for Decoupled DiLoCo live peer recovery: donor selection, the step-boundary handshake and the copy."""

import concurrent.futures
import itertools
import threading
import time
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np
import optax

from maxtext.common.train_state_nnx import TrainStateNNX
from maxtext.trainers.diloco.decoupled import peer_recovery
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.elastic_learner import RecoveryTimeoutError
from maxtext.trainers.diloco.decoupled.elastic_learner import is_recoverable_slice_down_error, shardings_on_mesh
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, MailboxAborted
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.peer_recovery import PeerRecoveryCoordinator
from maxtext.trainers.diloco.decoupled.syncer_mesh import reshard_tree_explicit
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, WeightingMode
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, VectorTimestamp

_NUM_DEVICES = 4
_P = 2  # Fragments: each mailbox keeps the newest 2 syncer updates.
_MERGED_STEP, _MERGED_TOKENS = 3, 30.0  # What the syncer merged from every learner, unless a test says otherwise.
_MAX_ROUNDS = 2000  # Of `_serve_until_one_serves`, 5 ms apart.


def _skip_unless_devices():
  if jax.device_count() < _NUM_DEVICES:
    raise unittest.SkipTest(f"Needs {_NUM_DEVICES} devices (--xla_force_host_platform_device_count={_NUM_DEVICES}).")


def _policy(learner_id, channel):
  """A learner policy that sends after every step; the recovering learner judges donors with it."""
  cfg = MinimumReadyConfig(
      num_learners=channel.num_learners,
      min_ready_learners=1,
      num_fragments=_P,
      steps_between_syncs=1,
      overlap_steps=1,
      weighting_mode=WeightingMode.UNIFORM,
      budget=ContinuationBudget(CompletionMode.SYNCER_STEPS, 1000),
      min_grace_window_seconds=0.0,
      max_grace_window_seconds=0.0,
      grace_slack_fraction=0.5,
      ema_alpha=0.5,
  )
  return MinimumReadyLearnerPolicy(learner_id, cfg, channel)


def _syncer_ts(num_learners, syncer_step, merged=None):
  """The syncer's timestamp after outer step `syncer_step`; `merged` maps a learner to its merged (step, tokens)."""
  merged = merged or {}
  entries = [merged.get(i, (_MERGED_STEP, _MERGED_TOKENS)) for i in range(num_learners)]
  return CompositeTimestamp(
      VectorTimestamp(tuple(step for step, _ in entries) + (syncer_step,)),
      fragment_id=policy_lib.fragment_for_syncer_step(syncer_step, _P),
      total_tokens=tuple(tokens for _, tokens in entries),
  )


def _deliver(channel, syncer_steps):
  """Delivers outer steps to every learner's mailbox as the syncer does: it evicts below `n - P + 1` first."""
  for n in syncer_steps:
    for mailbox in channel.to_learner:
      if n - _P + 1 > 0:
        mailbox.advance_watermark(n - _P + 1)
      assert mailbox.put(Envelope(channel.num_learners, n, _syncer_ts(channel.num_learners, n)))


def _learner_ts(num_learners, learner_id, syncer_step):
  """A learner's timestamp at step 9 (90 tokens), having applied outer steps up to `syncer_step`."""
  vector, totals = [_MERGED_STEP] * num_learners + [syncer_step], [_MERGED_TOKENS] * num_learners
  vector[learner_id], totals[learner_id] = 9, 90.0
  return CompositeTimestamp(
      VectorTimestamp(tuple(vector)),
      fragment_tokens=(40.0,) * _P,
      fragment_steps=(4,) * _P,
      total_tokens=tuple(totals),
  )


def _serve_until_one_serves(coordinator, donors):
  """Publishes every donor's step boundary, as their train loops would, until one serves a request; returns it.

  `donors` maps a donor to `(timestamp, train_state, host_mesh)`.
  """
  for _ in range(_MAX_ROUNDS):
    for donor_id, (timestamp, state, host_mesh) in donors.items():
      if coordinator.serve(donor_id, timestamp, 7, state, host_mesh):
        return donor_id
    time.sleep(0.005)
  raise AssertionError("No donor was asked to serve.")


def _spy_on_copy(recorded, side_effect=None):
  """Patches the recovering learner's copy to record `(thread name, staged state)`, then copy or `side_effect`."""

  def copy(tree, target_shardings, *, use_pathways):
    recorded.append((threading.current_thread().name, tree))
    if side_effect is not None:
      raise side_effect
    return reshard_tree_explicit(tree, target_shardings, use_pathways=use_pathways)

  return mock.patch.object(peer_recovery, "reshard_tree_explicit", copy)


class _SteppingClock:
  """Advances by `step` on every read."""

  def __init__(self, step):
    self._now, self._step, self._lock = 0.0, step, threading.Lock()

  def __call__(self):
    with self._lock:
      self._now += self._step
      return self._now


def _all_deleted(tree):
  return all(leaf.is_deleted() for leaf in jax.tree.leaves(tree))


class PeerRecoveryCopyTest(parameterized.TestCase):
  """A recovering learner copies the live `TrainStateNNX` of a donor that keeps training on its own mesh."""

  @classmethod
  def setUpClass(cls):
    """Builds the donor's `TrainStateNNX` (a linear layer and its Adam state) on 2 devices, and its train step."""
    super().setUpClass()
    _skip_unless_devices()
    d = jax.devices()
    # On CPU the donor's colocated host CPUs are its own devices; staging still makes separate buffers.
    cls.donor_mesh = Mesh(np.asarray(d[:2]).reshape(1, 2), ("data", "fsdp"))
    model = nnx.Linear(4, 8, rngs=nnx.Rngs(0))
    graphdef, state = nnx.split(TrainStateNNX(model, nnx.Optimizer(model, optax.adam(0.1), wrt=nnx.Param)))
    # Kernels, biases and their Adam moments split over "fsdp"; the step counters are replicated.
    cls.shardings = jax.tree.map(
        lambda x: NamedSharding(cls.donor_mesh, P(*([None] * (x.ndim - 1)), "fsdp") if x.ndim else P()), state
    )
    cls.initial_state = jax.tree.map(np.asarray, state)
    cls.x = jax.device_put(jnp.arange(8.0).reshape(2, 4), NamedSharding(cls.donor_mesh, P()))

    def train_step(state, x):
      train_state = nnx.merge(graphdef, state)
      grads = nnx.grad(lambda m: jnp.mean(m(x) ** 2))(train_state.model)
      train_state.apply_gradients(grads)
      return nnx.state(train_state)

    # Donates the state, as MaxText's train step does.
    cls.train_step = staticmethod(jax.jit(train_step, donate_argnums=0, out_shardings=cls.shardings))

  @parameterized.named_parameters(
      ("same_size_mesh", (1, 2)),
      ("downsized_mesh", (1, 1)),  # The recovering learner came back with one of its two slices.
  )
  def test_copies_state_at_a_step_boundary_onto_the_learners_mesh(self, target_shape):
    d = jax.devices()
    target_mesh = Mesh(np.asarray(d[2 : 2 + int(np.prod(target_shape))]).reshape(target_shape), ("data", "fsdp"))
    target = shardings_on_mesh(self.shardings, target_mesh)
    channel = InterThreadChannel(2)
    policy = _policy(1, channel)
    coordinator = PeerRecoveryCoordinator(2, use_pathways=False)
    _deliver(channel, range(3))
    channel.reset_participant(1)  # Learner 1 lost its state; the reset dropped outer steps 1 and 2 from its mailbox.
    syncer_ts = _syncer_ts(2, 2, merged={1: (5, 50.0)})
    donor_ts = _learner_ts(2, 0, syncer_step=2)
    state = jax.device_put(self.initial_state, self.shardings)
    copies = []
    self.enter_context(_spy_on_copy(copies))
    pool = self.enter_context(concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="recovering"))
    self.addCleanup(channel.abort, None)  # Runs first: stops a recovery still waiting if the test fails.

    future = pool.submit(
        coordinator.recover, policy, target, lambda: syncer_ts, timeout=60.0, raise_if_aborted=channel.raise_if_aborted
    )
    for step in range(_MAX_ROUNDS):  # The donor keeps training until it is asked to serve.
      if coordinator.serve(0, donor_ts, step, state, self.donor_mesh):
        break
      state = self.train_step(state, self.x)
      time.sleep(0.005)
    expected = jax.tree.map(np.asarray, state)
    state = self.train_step(state, self.x)  # Donates the buffers the host copy was dispatched from.
    result = future.result(timeout=60)

    self.assertEqual((result.snapshot.donor_id, result.snapshot.step), (0, step))
    for got, want, sharding in zip(*map(jax.tree.leaves, (result.snapshot.train_state, expected, target))):
      np.testing.assert_array_equal(np.asarray(got), want)
      self.assertEqual(got.sharding, sharding)
    # The donor moved on, and the copy holds real optimizer state.
    self.assertFalse(
        np.array_equal(np.asarray(state["model"]["kernel"].get_value()), expected["model"]["kernel"].get_value())
    )
    self.assertEqual(int(expected["optimizer"]["step"].get_value()), step)
    self.assertIsNone(result.snapshot.data_cursor)
    # The recovering learner pulled the donor's host copy on its own thread, then released it.
    self.assertLen(copies, 1)
    thread_name, staged = copies[0]
    self.assertTrue(thread_name.startswith("recovering"), thread_name)
    self.assertTrue(all(leaf.sharding.mesh == self.donor_mesh for leaf in jax.tree.leaves(staged)))
    self.assertTrue(_all_deleted(staged))

    # The donor's clock and totals; its own entry and total from what the syncer merged; fragment counters reset.
    self.assertEqual(
        result.timestamp,
        CompositeTimestamp(
            VectorTimestamp((9, 5, 2)), fragment_tokens=(0.0,) * _P, fragment_steps=(0,) * _P, total_tokens=(90.0, 50.0)
        ),
    )
    self.assertEqual(result.syncer_seen_learner_step, 5)
    # Its next step's key exceeds the syncer's entry for it, so its next envelope is fresh.
    next_ts = policy_lib.after_learner_step(result.timestamp, 1, 10.0)
    self.assertGreater(next_ts.vector_ts.learner_step(1), syncer_ts.vector_ts.learner_step(1))
    # Updates newer than the donor's state come from the mailbox, through the policy.
    _deliver(channel, [3])
    recv = policy.recv_syncer_updates(result.timestamp, result.syncer_seen_learner_step)
    self.assertFalse(recv.needs_peer_recovery)
    self.assertEqual([e.order_key for e in recv.updates_to_apply], [3])


class PeerRecoveryHandshakeTest(parameterized.TestCase):
  """Donor selection and the request/serve handshake, with three learners; learner 2 recovers."""

  def setUp(self):
    """Learner 2's mailbox lost outer steps 3 and 4 to its reset; donors 0 and 1 hold one-device states."""
    super().setUp()
    _skip_unless_devices()
    d = jax.devices()
    self.channel = InterThreadChannel(3)
    self.policy = _policy(2, self.channel)
    _deliver(self.channel, range(5))
    self.channel.reset_participant(2)  # Drops outer steps 3 and 4 (kept by the watermark) from learner 2's mailbox.
    _deliver(self.channel, [5])  # Delivered after the reset: still in the mailbox.
    self.syncer_ts = _syncer_ts(3, 5)
    # Donor j trains on device j, whose CPU is also its host (as on a CPU backend); learner 2 recovers onto d2, d3.
    self.host_meshes = [Mesh(np.asarray(d[j : j + 1]), ("fsdp",)) for j in range(2)]
    self.states = [
        {"w": jax.device_put(jnp.full((4,), float(j)), NamedSharding(self.host_meshes[j], P("fsdp")))} for j in range(2)
    ]
    self.target = {"w": NamedSharding(Mesh(np.asarray(d[2:4]), ("fsdp",)), P("fsdp"))}
    self.pool = self.enter_context(concurrent.futures.ThreadPoolExecutor(1))
    self.addCleanup(self.channel.abort, None)  # Runs first: stops a recovery still waiting if the test fails.

  def _recover(self, coordinator, target=None, on_wait=lambda: None, **kwargs):
    """Runs learner 2's recovery on another thread; `on_wait` runs whenever it waits (for a donor or a copy)."""

    def raise_if_aborted():
      on_wait()
      self.channel.raise_if_aborted()

    kwargs = {"timeout": 60.0, **kwargs}
    return self.pool.submit(
        coordinator.recover,
        self.policy,
        self.target if target is None else target,
        lambda: self.syncer_ts,
        raise_if_aborted=raise_if_aborted,
        **kwargs,
    )

  def _donors(self, syncer_steps):
    return {j: (_learner_ts(3, j, s), self.states[j], self.host_meshes[j]) for j, s in syncer_steps.items()}

  def _publish(self, coordinator, donors):
    for donor_id, (timestamp, state, host_mesh) in donors.items():
      self.assertEqual(coordinator.serve(donor_id, timestamp, 7, state, host_mesh), 0)

  @parameterized.named_parameters(
      ("newest_wins", {0: 4, 1: 5}, 1),
      ("newest_wins_whatever_its_id", {0: 5, 1: 4}, 0),
      ("tie_goes_to_the_lowest_id", {0: 5, 1: 5}, 0),
  )
  def test_picks_the_most_up_to_date_donor(self, syncer_steps, expected):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    donors = self._donors(syncer_steps)
    self._publish(coordinator, donors)  # Before the recovery starts.
    future = self._recover(coordinator)
    self.assertEqual(_serve_until_one_serves(coordinator, donors), expected)
    result = future.result(timeout=60)
    self.assertEqual(result.snapshot.donor_id, expected)
    self.assertEqual(result.snapshot.donor_ts.vector_ts.syncer_step, syncer_steps[expected])
    np.testing.assert_array_equal(np.asarray(result.snapshot.train_state["w"]), np.full((4,), float(expected)))
    self.assertEqual(result.snapshot.train_state["w"].sharding, self.target["w"])

  def test_copies_a_typed_prng_key(self):
    """A MaxText train state holds a typed PRNG key (e.g. its dropout key), which has no `is_ready` of its own."""
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    key = jax.device_put(jax.random.key(7), NamedSharding(self.host_meshes[0], P()))
    target = {**self.target, "rng": NamedSharding(self.target["w"].mesh, P())}
    future = self._recover(coordinator, target=target)
    _serve_until_one_serves(coordinator, {0: (_learner_ts(3, 0, 5), {**self.states[0], "rng": key}, self.host_meshes[0])})
    copied = future.result(timeout=60).snapshot.train_state["rng"]
    self.assertEqual(copied.sharding, target["rng"])
    np.testing.assert_array_equal(jax.random.key_data(copied), jax.random.key_data(jax.random.key(7)))

  def test_waits_for_a_stale_donor_to_apply_the_dropped_updates(self):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    waiting = threading.Event()
    stale = self._donors({0: 3})  # Missed outer step 4, which the reset dropped.
    self._publish(coordinator, stale)
    future = self._recover(coordinator, on_wait=waiting.set)
    self.assertTrue(waiting.wait(timeout=60))
    for _ in range(3):  # Still stale: never asked.
      self._publish(coordinator, stale)
    self.assertEqual(_serve_until_one_serves(coordinator, self._donors({0: 4})), 0)
    self.assertEqual(future.result(timeout=60).snapshot.donor_ts.vector_ts.syncer_step, 4)

  def test_times_out_when_no_donor_can_bring_it_up_to_date(self):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False, clock_fn=itertools.count().__next__)
    self._publish(coordinator, self._donors({0: 3}))
    with self.assertRaisesRegex(RecoveryTimeoutError, r"No peer could bring learner 2 up to date within 3.0 s.*\{0: 3\}"):
      coordinator.recover(self.policy, self.target, lambda: self.syncer_ts, timeout=3.0, raise_if_aborted=lambda: None)

  def test_a_recovering_learner_is_no_longer_a_donor(self):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False, clock_fn=itertools.count().__next__)
    coordinator.serve(2, _learner_ts(3, 2, 5), 7, self.states[0], self.host_meshes[0])  # Healthy until it failed.
    with self.assertRaises(RecoveryTimeoutError):
      coordinator.recover(self.policy, self.target, lambda: self.syncer_ts, timeout=1.0, raise_if_aborted=lambda: None)
    # Learner 1 (its mailbox intact) must not pick learner 2, whose state is gone.
    with self.assertRaisesRegex(RecoveryTimeoutError, r"No peer could bring learner 1 up to date.*: \{\}"):
      coordinator.recover(
          _policy(1, self.channel), self.target, lambda: self.syncer_ts, timeout=3.0, raise_if_aborted=lambda: None
      )

  @parameterized.named_parameters(("timeout", False), ("abort", True))
  def test_takes_back_a_request_the_donor_never_served(self, abort):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False, clock_fn=itertools.count().__next__)
    donors = self._donors({0: 5})  # Suitable, but never reaches another step boundary.
    self._publish(coordinator, donors)

    def raise_if_aborted():
      if abort:
        raise MailboxAborted("the run stopped")

    expected = (MailboxAborted, "the run stopped") if abort else (RecoveryTimeoutError, "Donor 0 did not serve learner 2")
    with self.assertRaisesRegex(*expected):
      coordinator.recover(
          self.policy, self.target, lambda: self.syncer_ts, timeout=3.0, raise_if_aborted=raise_if_aborted
      )
    self._publish(coordinator, donors)  # Nothing left to copy for.

  def test_releases_a_copy_staged_after_the_learner_gave_up(self):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    donors = self._donors({0: 5})
    self._publish(coordinator, donors)
    asked, gave_up, staged = threading.Event(), threading.Event(), []

    def slow_stage(train_state, host_mesh):  # The donor stages only once the learner has given up.
      self.assertTrue(gave_up.wait(timeout=60))
      staged.append(_stage_on_host(train_state, host_mesh))
      return staged[-1]

    _stage_on_host = peer_recovery._stage_on_host  # pylint: disable=protected-access
    self.enter_context(mock.patch.object(peer_recovery, "_stage_on_host", slow_stage))
    future = self._recover(coordinator, on_wait=asked.set, timeout=0.5)
    self.assertTrue(asked.wait(timeout=60))
    with concurrent.futures.ThreadPoolExecutor(1) as donor:
      served = donor.submit(coordinator.serve, 0, donors[0][0], 7, donors[0][1], donors[0][2])
      with self.assertRaisesRegex(RecoveryTimeoutError, "Donor 0 did not serve learner 2"):
        future.result(timeout=60)
      gave_up.set()
      self.assertEqual(served.result(timeout=60), 1)
    self.assertTrue(_all_deleted(staged[0]))

  def test_a_withdrawn_donor_hands_the_request_to_another(self):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    donors = self._donors({0: 5, 1: 4})
    self._publish(coordinator, donors)
    asked = threading.Event()  # Set once the request waits for donor 0, the newest.
    future = self._recover(coordinator, on_wait=asked.set)
    self.assertTrue(asked.wait(timeout=60))
    coordinator.withdraw(0)  # E.g. donor 0's slice went down.
    self.assertEqual(_serve_until_one_serves(coordinator, {1: donors[1]}), 1)
    self.assertEqual(future.result(timeout=60).snapshot.donor_id, 1)

  def test_a_failure_staging_on_the_donor_is_raised_in_the_donor(self):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    donors = self._donors({0: 5, 1: 4})
    self._publish(coordinator, donors)
    asked = threading.Event()
    future = self._recover(coordinator, on_wait=asked.set, timeout=10.0)
    self.assertTrue(asked.wait(timeout=60))
    bad_host = Mesh(np.asarray(jax.devices()[:1]), ("other",))  # The state's "fsdp" spec does not fit it.
    with self.assertRaisesRegex(ValueError, "fsdp"):
      coordinator.serve(0, donors[0][0], 7, donors[0][1], bad_host)
    coordinator.withdraw(0)  # As the failed donor's own recovery does.
    self.assertEqual(_serve_until_one_serves(coordinator, {1: donors[1]}), 1)
    self.assertEqual(future.result(timeout=60).snapshot.donor_id, 1)

  def test_a_failing_copy_onto_the_learner_is_raised_in_the_learner_not_the_donor(self):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    copies = []
    self.enter_context(_spy_on_copy(copies, side_effect=jax.errors.JaxRuntimeError("DATA_LOSS: learner 2's slice")))
    future = self._recover(coordinator)
    self.assertEqual(_serve_until_one_serves(coordinator, self._donors({0: 5})), 0)  # The donor did not raise.
    with self.assertRaisesRegex(jax.errors.JaxRuntimeError, "DATA_LOSS") as raised:
      future.result(timeout=60)
    self.assertTrue(is_recoverable_slice_down_error(raised.exception))  # The learner's own slice-down.
    self.assertTrue(_all_deleted(copies[0][1]))

  @parameterized.named_parameters(
      ("structure_mismatch", lambda test: {"v": test.target["w"]}, "target_shardings has structure"),
      ("own_shardings", lambda test: {"w": test.states[0]["w"].sharding}, "share devices"),
      (
          "partial_overlap",
          lambda test: {"w": NamedSharding(Mesh(np.asarray([jax.devices()[0], jax.devices()[2]]), ("fsdp",)), P("fsdp"))},
          "share devices",
      ),
  )
  def test_an_invalid_target_is_raised_in_the_learner_not_the_donor(self, target_fn, regex):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    copies = []
    self.enter_context(_spy_on_copy(copies))
    future = self._recover(coordinator, target=target_fn(self))
    self.assertEqual(_serve_until_one_serves(coordinator, self._donors({0: 5})), 0)  # Did not raise.
    with self.assertRaisesRegex(ValueError, regex):
      future.result(timeout=60)
    staged = copies[0][1] if copies else None
    self.assertTrue(staged is None or _all_deleted(staged))

  def test_times_out_while_the_copy_does_not_complete(self):
    now = [0.0]
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False, clock_fn=lambda: now[0])
    never_ready = mock.Mock(dtype=jnp.float32, **{"is_ready.return_value": False})
    staged = []

    def copy(tree, target_shardings, *, use_pathways):
      del target_shardings, use_pathways
      staged.append(tree)
      now[0] = 100.0  # The copy outlasts the timeout.
      return {"w": never_ready}

    self.enter_context(mock.patch.object(peer_recovery, "reshard_tree_explicit", copy))
    future = self._recover(coordinator, timeout=10.0)
    self.assertEqual(_serve_until_one_serves(coordinator, self._donors({0: 5})), 0)
    with self.assertRaisesRegex(RecoveryTimeoutError, "The copy from donor 0 to learner 2 took over 10.0 s"):
      future.result(timeout=60)
    self.assertTrue(_all_deleted(staged[0]))

  @parameterized.named_parameters(("copied", True), ("kept", False))
  def test_data_cursor_is_copied_only_on_request(self, copy_data_cursor):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    cursor_fn = mock.Mock(return_value={"global_next_index": 42})
    future = self._recover(coordinator, copy_data_cursor=copy_data_cursor)
    for _ in range(_MAX_ROUNDS):
      if coordinator.serve(0, _learner_ts(3, 0, 5), 7, self.states[0], self.host_meshes[0], data_cursor_fn=cursor_fn):
        break
      time.sleep(0.005)
    cursor = future.result(timeout=60).snapshot.data_cursor
    self.assertEqual(cursor, {"global_next_index": 42} if copy_data_cursor else None)
    self.assertEqual(cursor_fn.called, copy_data_cursor)

  def test_a_donor_without_a_data_cursor_cannot_serve_one(self):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    future = self._recover(coordinator, copy_data_cursor=True)
    self.assertEqual(_serve_until_one_serves(coordinator, self._donors({0: 5})), 0)
    with self.assertRaisesRegex(ValueError, "Learner 0 has no data cursor"):
      future.result(timeout=60)

  def test_rejects_invalid_arguments(self):
    with self.assertRaisesRegex(ValueError, "at least 2 learners"):
      PeerRecoveryCoordinator(1, use_pathways=False)
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    with self.assertRaisesRegex(ValueError, "out of range"):
      coordinator.serve(3, _learner_ts(3, 0, 5), 7, self.states[0], self.host_meshes[0])
    with self.assertRaisesRegex(ValueError, "finite number >= 0"):
      coordinator.recover(self.policy, self.target, lambda: self.syncer_ts, timeout=-1.0, raise_if_aborted=lambda: None)


class ScheduledHandOverTest(parameterized.TestCase):
  """A recovery scheduled in advance: the donor stages its state as it passes the scheduled step boundary."""

  def setUp(self):
    """Donor 0 holds a one-device state; learner 2 recovers onto two other devices."""
    super().setUp()
    _skip_unless_devices()
    d = jax.devices()
    self.channel = InterThreadChannel(3)
    self.host_mesh = Mesh(np.asarray(d[:1]), ("fsdp",))  # Donor 0's device, also its host on a CPU backend.
    self.state = {"w": jax.device_put(jnp.arange(4.0), NamedSharding(self.host_mesh, P("fsdp")))}
    self.target = {"w": NamedSharding(Mesh(np.asarray(d[2:4]), ("fsdp",)), P("fsdp"))}
    self.donor_ts = _learner_ts(3, 0, syncer_step=4)
    self.pool = self.enter_context(concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="recovering"))
    self.addCleanup(self.channel.abort, None)  # Runs first: stops a recovery still waiting if the test fails.

  def _take(self, coordinator, key, **kwargs):
    kwargs = {"copy_timeout": 60.0, **kwargs}
    return self.pool.submit(
        coordinator.take_hand_over, key, 2, self.target, raise_if_aborted=self.channel.raise_if_aborted, **kwargs
    )

  @parameterized.named_parameters(("handed_over_first", True), ("taken_first", False))
  def test_learner_copies_the_state_handed_over_for_its_recovery(self, hand_over_first):
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False)
    copies = []
    self.enter_context(_spy_on_copy(copies))
    expected = np.asarray(self.state["w"])
    if not hand_over_first:
      future = self._take(coordinator, "recovery")
      time.sleep(0.05)
      self.assertFalse(future.done())  # It waits for the donor.
    coordinator.hand_over("recovery", 0, self.donor_ts, 7, self.state, self.host_mesh)
    # The donor moves on at once: its next step donates the buffers the host copy was dispatched from.
    jax.jit(lambda state: jax.tree.map(lambda x: x + 1.0, state), donate_argnums=0)(self.state)
    if hand_over_first:
      future = self._take(coordinator, "recovery")
    snapshot = future.result(timeout=60)
    self.assertEqual((snapshot.donor_id, snapshot.donor_ts, snapshot.step), (0, self.donor_ts, 7))
    np.testing.assert_array_equal(np.asarray(snapshot.train_state["w"]), expected)
    self.assertEqual(snapshot.train_state["w"].sharding, self.target["w"])
    self.assertLen(copies, 1)  # Copied on the recovering learner's thread, then released.
    self.assertTrue(copies[0][0].startswith("recovering"), copies[0][0])
    self.assertTrue(_all_deleted(copies[0][1]))

  def test_waits_for_its_hand_over_past_the_copy_timeout(self):
    # The donor trains up to the scheduled state first, which may take much longer than a copy.
    clock = _SteppingClock(step=1.0)  # Every look at the time is a second later.
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False, clock_fn=clock)
    coordinator.hand_over("another recovery", 0, self.donor_ts, 7, self.state, self.host_mesh)
    future = self._take(coordinator, "recovery", copy_timeout=5.0)
    time.sleep(1.0)  # 10 polls of its wait at least: a wait timed by the clock would have given up after 5.
    self.assertFalse(future.done())  # Still waiting; another recovery's state does not end its wait either.
    coordinator.hand_over("recovery", 1, self.donor_ts, 9, self.state, self.host_mesh)
    snapshot = future.result(timeout=60)
    self.assertEqual((snapshot.donor_id, snapshot.step), (1, 9))
    with self.assertRaisesRegex(ValueError, "already handed over for another recovery"):
      coordinator.hand_over("another recovery", 0, self.donor_ts, 7, self.state, self.host_mesh)

  def test_copy_timeout_bounds_the_copy(self):
    now = [0.0]
    coordinator = PeerRecoveryCoordinator(3, use_pathways=False, clock_fn=lambda: now[0])
    never_ready = mock.Mock(dtype=jnp.float32, **{"is_ready.return_value": False})
    staged = []

    def copy(tree, target_shardings, *, use_pathways):
      del target_shardings, use_pathways
      staged.append(tree)
      now[0] = 100.0  # The copy outlasts the timeout.
      return {"w": never_ready}

    self.enter_context(mock.patch.object(peer_recovery, "reshard_tree_explicit", copy))
    future = self._take(coordinator, "recovery", copy_timeout=10.0)
    now[0] = 50.0  # Waiting for the hand-over does not count.
    coordinator.hand_over("recovery", 0, self.donor_ts, 7, self.state, self.host_mesh)
    with self.assertRaisesRegex(RecoveryTimeoutError, "The copy from donor 0 to learner 2 took over 10.0 s"):
      future.result(timeout=60)
    self.assertTrue(_all_deleted(staged[0]))

  def test_rejects_an_invalid_copy_timeout(self):
    with self.assertRaisesRegex(ValueError, "finite number >= 0"):
      self._take(PeerRecoveryCoordinator(3, use_pathways=False), "recovery", copy_timeout=-1.0).result(timeout=60)

  def test_abort_ends_the_wait(self):
    future = self._take(PeerRecoveryCoordinator(3, use_pathways=False), "recovery")
    self.channel.abort(RuntimeError("elsewhere"))
    with self.assertRaisesRegex(MailboxAborted, "elsewhere"):
      future.result(timeout=60)


if __name__ == "__main__":
  absltest.main()
