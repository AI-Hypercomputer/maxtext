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

"""Unit tests for threaded DiLoCo under the quorum policy (`diloco_policy="minimum_ready"`)."""

import collections
import contextlib
import math
import shutil
import types
import tempfile
import threading
import time
from unittest import mock

from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.configs.types import OuterMergeMethod
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import outer_step
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.deferred_message import HostSnapshotStore, MaterializedMessage
from maxtext.trainers.diloco.decoupled.deferred_message import SnapshotReleasedError
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP
from maxtext.trainers.pre_train.train import main as train_main
from maxtext.utils import train_utils
from tests.unit.threaded_diloco_test import _colocated_syncer, _config, _in_thread, _RecordingMailbox, _train_argv

_MINIMUM_READY = {
    "diloco_policy": "minimum_ready",
    "diloco_endpoint_mode": "pull",
    "threaded_diloco_transport_timeout_seconds": 60,
}
_AM = outer_step.MergePlan(OuterMergeMethod.ARITHMETIC_MEAN)
_DELAYED_LEARNER_OFFSET = 0.05  # Added to a delayed learner's initial parameters, so that a seed from it would show.


def _handshake(channel, learner, fragments):
  """Posts learner `learner`'s startup handshake, whose "parameters" are its initial `fragments`; returns it."""
  ts = policy_lib.initial_learner_timestamp(channel.num_learners, learner, len(fragments))
  transfer = types.SimpleNamespace(mesh=fragments[0]["w"].sharding.mesh, extract=lambda params, f: params[f])
  handshake = threaded_diloco.Handshake(transfer, (_AM,) * len(fragments), fragments)
  channel.to_syncer[learner].put(Envelope(learner, INITIAL_STEP, ts, handshake))
  return handshake


class _FakeClock:
  """A clock the test advances, so that grace windows end exactly when the test says."""

  def __init__(self, start=0.0):
    self.now = start

  def __call__(self):
    return self.now


class _CountingMessage(MaterializedMessage):
  """A pushed fragment that counts how often the syncer materializes it."""

  def __init__(self, fragment_id, fragment):
    super().__init__(fragment_id, fragment)
    self.num_materialized = 0

  def materialize(self, fragment_id, target_mesh, owned=True):
    self.num_materialized += 1
    return super().materialize(fragment_id, target_mesh, owned)


class _RecordingOutputs:
  """Stands in for `RunOutputs` in `OuterTelemetry`: records (telemetry, learner-merged tokens) per write."""

  def __init__(self):
    self.written = []

  def write_outer_step(self, telemetry, learner_merged_tokens=None):
    self.written.append((telemetry, learner_merged_tokens))


class _RecordingSummaryWriter:
  """A TensorBoard writer that records its scalars: (name, value, step) in the order written."""

  def __init__(self):
    self.scalars = []
    self.closed = False

  def add_scalar(self, name, value, step):
    self.scalars.append((name, value, step))

  def close(self):
    self.closed = True

  def names(self):
    return {name for name, _, _ in self.scalars}

  def series(self, name):
    return [(step, value) for n, value, step in self.scalars if n == name]


def _watchdog(test, channel, seconds=60):
  """Aborts `channel` if the test is still running after `seconds`, so a broken run fails instead of hanging."""
  timer = threading.Timer(seconds, channel.abort, args=(TimeoutError("The test did not finish."),))
  timer.start()
  test.addCleanup(timer.cancel)


class QuorumSyncerTest(parameterized.TestCase):
  """Drives the syncer with hand-made learner envelopes under a known quorum schedule."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 3:
      self.skipTest("Needs 3 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  def _fragment(self, mesh, value):
    return {"w": jax.device_put(jnp.full((8,), value, jnp.float32), NamedSharding(mesh, P()))}

  @parameterized.parameters(True, False)
  def test_weighted_outer_steps_match_the_reference_and_compile_once(self, replicate):
    """K = 3, P = 2: quorums of 3, 2 and 1 learners, merged with token weights, against a NumPy reference."""
    meshes = [Mesh(np.array(jax.devices()[i : i + 1]), ("fsdp",)) for i in range(3)]
    # Outer step -> learners that send for it; each send follows one more step of the sender.
    schedule = [(0, 1, 2), (0, 2), (1,), (0, 1, 2), (2,), (0, 1)]
    tokens_per_step = (100.0, 50.0, 25.0)  # E.g. learners with different shares of their slices.
    sends = collections.Counter(learner for quorum in schedule for learner in quorum)
    config = _config(
        **{**_MINIMUM_READY, "threaded_diloco_transport_timeout_seconds": 1e6},  # Per the fake clock the test advances.
        ici_diloco_parallelism=3,
        num_diloco_fragments=2,
        diloco_sync_period=2,
        diloco_min_ready_learners=1,
        diloco_weighting_mode="fragment_effective_tokens",
        steps=sum(sends.values()) // 3,  # The budget (K * steps merged learner steps) completes with the last step.
        threaded_diloco_replicate_outer_step=replicate,
    )
    clock = _FakeClock()
    channel = InterThreadChannel(3, clock_fn=clock)
    channel.to_learner = tuple(_RecordingMailbox(mailbox) for mailbox in channel.to_learner)
    syncer = _colocated_syncer(config, meshes, channel, threaded_diloco.TransferLayoutCheck())
    _watchdog(self, channel)

    calls, jitted = [], set()
    real_step, real_jit = outer_step.weighted_nesterov_outer_step, outer_step._jit_step  # pylint: disable=protected-access

    def weighted_step(outer, trace, learner_fragments, weights, **kwargs):
      calls.append((np.array(weights), [fragment is outer for fragment in learner_fragments]))
      return real_step(outer, trace, learner_fragments, weights, **kwargs)

    def jit_step(*args):
      fn = real_jit(*args)
      jitted.add(fn)
      return fn

    real_jit.cache_clear()  # Executables compiled by other tests would hide extra compilations here.
    self.enter_context(mock.patch.object(outer_step, "weighted_nesterov_outer_step", weighted_step))
    self.enter_context(mock.patch.object(outer_step, "_jit_step", jit_step))

    ts = [policy_lib.initial_learner_timestamp(3, i, 2) for i in range(3)]
    for i in range(3):
      _handshake(channel, i, [self._fragment(meshes[i], 1.0) for _ in range(2)])
    runner = _in_thread(syncer.run, channel)
    rng = np.random.default_rng(0)
    values, messages = [], []
    for n, quorum in enumerate(schedule):
      f = policy_lib.fragment_for_syncer_step(n, 2)
      values.append({i: float(rng.uniform(0.0, 2.0)) for i in quorum})
      for i in quorum:
        ts[i] = policy_lib.after_learner_step(ts[i], i, tokens_per_step[i])
        messages.append(_CountingMessage(f, self._fragment(meshes[i], values[n][i])))
        channel.to_syncer[i].put(policy_lib.learner_envelope(i, ts[i], messages[-1]))
      # Every sender of this outer step has sent, so ending the grace window merges exactly this quorum. The syncer may
      # not have seen the last send yet (its grace window then starts later): advance until the result arrives.
      deadline = time.monotonic() + 60
      while any(m.peek_latest() is None or m.peek_latest().order_key < n for m in channel.to_learner):
        self.assertLess(time.monotonic(), deadline)
        clock.now += 1.0
        channel.wake_waiters()
        time.sleep(0.01)
    runner.join(60)
    self.assertFalse(runner.is_alive())
    self.assertIsNone(channel.abort_cause)

    # Reference: weights are the tokens each participant processed (the fake learners never apply an update, so
    # their fragment counters are never reset); missing learners have weight 0.
    lr, momentum = np.float32(config.diloco_outer_lr), np.float32(config.diloco_outer_momentum)
    outer = {f: np.ones(8, np.float32) for f in range(2)}
    trace = {f: np.zeros(8, np.float32) for f in range(2)}
    steps_done = collections.Counter()
    targets = 3 if replicate else 1
    self.assertLen(calls, len(schedule) * targets)
    for n, quorum in enumerate(schedule):
      f = policy_lib.fragment_for_syncer_step(n, 2)
      steps_done.update(quorum)
      weights = np.array([tokens_per_step[i] * steps_done[i] if i in quorum else 0.0 for i in range(3)], np.float32)
      for got_weights, placeholders in calls[n * targets : (n + 1) * targets]:
        np.testing.assert_array_equal(got_weights, weights)
        self.assertEqual(placeholders, [i not in quorum for i in range(3)])  # Missing slots hold the outer fragment.
      pseudo_grad = sum(weights[i] * (outer[f] - np.float32(v)) for i, v in values[n].items()) / weights.sum()
      trace[f] = momentum * trace[f] + pseudo_grad
      outer[f] = outer[f] - lr * (pseudo_grad + momentum * trace[f])
      for learner, mailbox in enumerate(channel.to_learner):  # Every learner gets every result, in order.
        envelope = mailbox.puts[n]
        self.assertEqual((envelope.order_key, envelope.timestamp.fragment_id), (n, f))
        np.testing.assert_allclose(envelope.payload["w"], outer[f], rtol=1e-6, err_msg=f"step {n} learner {learner}")
    # Each participant's fragment is materialized (in pull mode: extracted) once per outer step, whatever the targets.
    self.assertEqual([m.num_materialized for m in messages], [1] * len(messages))
    # One executable per target for every quorum size (3, 2 and 1): the weights are traced, the arity stays K.
    self.assertLen(jitted, targets)
    self.assertEqual([fn._cache_size() for fn in jitted], [1] * targets)  # pylint: disable=protected-access

  def test_telemetry_of_a_forced_quorum_schedule_is_token_weighted_and_written_once_per_outer_step(self):
    """K = 3, P = 2: quorums of 3, 2 and 1 learners whose sends carry known losses, against analytic telemetry."""
    meshes = [Mesh(np.array(jax.devices()[i : i + 1]), ("fsdp",)) for i in range(3)]
    schedule = [(0, 1, 2), (0, 2), (1,), (0, 1, 2), (2,), (0, 1)]
    tokens_per_step = (100.0, 50.0, 25.0)
    sends = collections.Counter(learner for quorum in schedule for learner in quorum)
    output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, output_dir, ignore_errors=True)
    config = _config(
        **{**_MINIMUM_READY, "threaded_diloco_transport_timeout_seconds": 1e6},  # Per the fake clock the test advances.
        ici_diloco_parallelism=3,
        num_diloco_fragments=2,
        diloco_sync_period=2,
        diloco_min_ready_learners=1,
        diloco_weighting_mode="fragment_effective_tokens",
        steps=sum(sends.values()) // 3,  # The budget (K * steps merged learner steps) completes with the last step.
        threaded_diloco_replicate_outer_step=False,
        base_output_directory=output_dir,
        log_period=4,
    )
    clock = _FakeClock(start=1000.0)  # Not 0: wall clock times count from the seed.
    channel = InterThreadChannel(3, clock_fn=clock)
    channel.to_learner = tuple(_RecordingMailbox(mailbox) for mailbox in channel.to_learner)
    writer = _RecordingSummaryWriter()
    self.enter_context(mock.patch.object(threaded_diloco.max_utils, "initialize_summary_writer", lambda *a: writer))
    run_outputs = threaded_diloco.RunOutputs(config, 3)
    telemetry = threaded_diloco.OuterTelemetry(run_outputs, 2, channel, replay=False)
    syncer = _colocated_syncer(config, meshes, channel, threaded_diloco.TransferLayoutCheck(), telemetry)
    _watchdog(self, channel)
    decisions, real_select = [], MinimumReadySyncerPolicy.select_next_quorum

    def select(policy, syncer_ts, timeout=None):
      decisions.append(real_select(policy, syncer_ts, timeout=timeout))
      return decisions[-1]

    self.enter_context(mock.patch.object(MinimumReadySyncerPolicy, "select_next_quorum", select))
    ts = [policy_lib.initial_learner_timestamp(3, i, 2) for i in range(3)]
    for i in range(3):
      _handshake(channel, i, [self._fragment(meshes[i], 1.0) for _ in range(2)])
    runner = _in_thread(syncer.run, channel)
    rng = np.random.default_rng(1)
    losses = []
    for n, quorum in enumerate(schedule):
      f = policy_lib.fragment_for_syncer_step(n, 2)
      losses.append({i: np.float32(rng.uniform(1.0, 5.0)) for i in quorum})
      for i in quorum:
        ts[i] = policy_lib.after_learner_step(ts[i], i, tokens_per_step[i])
        metrics = {"learning/loss": jnp.asarray(losses[n][i])}  # On device, as a train step returns it.
        message = MaterializedMessage(f, self._fragment(meshes[i], 0.5), metrics)
        channel.to_syncer[i].put(policy_lib.learner_envelope(i, ts[i], message))
      deadline = time.monotonic() + 60
      while any(m.peek_latest() is None or m.peek_latest().order_key < n for m in channel.to_learner):
        self.assertLess(time.monotonic(), deadline)
        clock.now += 1.0
        channel.wake_waiters()
        time.sleep(0.01)
    runner.join(60)
    self.assertFalse(runner.is_alive())
    telemetry.close()
    run_outputs.close()
    self.assertIsNone(channel.abort_cause)
    self.assertTrue(writer.closed)

    steps_done = collections.Counter()
    expected = collections.defaultdict(list)  # Series -> (outer step, value) per outer step.
    for n, quorum in enumerate(schedule):
      steps_done.update(quorum)
      weights = {i: np.float32(tokens_per_step[i] * steps_done[i]) for i in quorum}  # Never reset: no update applied.
      self.assertEqual(decisions[n].weights.tolist(), [float(weights.get(i, 0.0)) for i in range(3)])
      weighted = math.fsum(float(weights[i]) * float(losses[n][i]) for i in quorum) / math.fsum(
          map(float, weights.values())
      )
      staleness = 2 * (n // 2)  # The learners never applied an outer step: one sync cycle stale per cycle past.
      for name, value in (
          ("outer/weighted_loss", weighted),
          ("outer/quorum_ratio", len(quorum) / 3),
          ("outer/fragment_id", policy_lib.fragment_for_syncer_step(n, 2)),
          ("outer/merged_tokens", math.fsum(map(float, weights.values()))),
          ("outer/cumulative_syncer_tokens", math.fsum(tokens_per_step[i] * steps_done[i] for i in range(3))),
          ("outer/grace_wait_seconds", decisions[n].grace_wait_seconds),
          ("outer/max_fragment_staleness_steps", staleness),
          ("outer/mean_fragment_staleness_steps", float(staleness)),
      ):
        expected[name].append((n, value))
    for name, values in expected.items():
      self.assertEqual(writer.series(name), values, name)
    wall_clock = [value for _, value in writer.series("outer/wall_clock_seconds")]
    self.assertLen(wall_clock, len(schedule))
    self.assertEqual(wall_clock, sorted(wall_clock))  # Decision times on the channel's clock, from the seed.
    self.assertGreaterEqual(wall_clock[0], 0.0)  # Seeded at 1000, before the test advanced the clock.
    self.assertLessEqual(wall_clock[-1], clock.now - 1000.0)
    self.assertEqual(sorted(writer.names()), sorted([*expected, "outer/wall_clock_seconds"]))

  def test_telemetry_has_a_weighted_loss_only_when_every_participant_reports_one(self):
    """Decisions whose envelopes all, some or none carry a loss (e.g. updates replayed from a checkpoint carry none)."""
    mesh = Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    outputs, channel = _RecordingOutputs(), InterThreadChannel(2)
    telemetry = threaded_diloco.OuterTelemetry(outputs, 2, channel, replay=False)

    def decision(step, losses):
      envelopes = {}
      for i, loss in losses.items():
        ts = policy_lib.after_learner_step(policy_lib.startup_learner_timestamp(2, i, 2), i, 10.0 * (i + 1))
        metrics = None if loss is None else {"learning/loss": jnp.float32(loss)}
        message = MaterializedMessage(policy_lib.fragment_for_syncer_step(step, 2), self._fragment(mesh, 0.0), metrics)
        envelopes[i] = policy_lib.learner_envelope(i, ts, message)
      weights = np.array([1.0, 3.0], np.float32)
      weights.flags.writeable = False
      syncer_ts = policy_lib.initial_syncer_timestamp(2)
      return policy_lib.QuorumDecision(
          step, policy_lib.fragment_for_syncer_step(step, 2), envelopes, weights, 30.0, syncer_ts, 0.0, (0, 0)
      )

    decisions = [decision(0, {0: 2.0, 1: 6.0}), decision(1, {0: 2.0, 1: None}), decision(2, {0: None, 1: None})]
    futures = [telemetry.record(float(n)) for n in range(4)]
    futures[3].cancel()  # E.g. the run stopped before that outer step ran: it writes nothing.
    for future, merged in reversed(list(zip(futures, decisions))):  # Outer steps may run out of order.
      future.set_result(merged)
    telemetry.close()
    self.assertIsNone(channel.abort_cause)
    self.assertEqual([t.syncer_step for t, _ in outputs.written], [0, 1, 2])
    self.assertEqual([t.weighted_loss for t, _ in outputs.written], [(1.0 * 2.0 + 3.0 * 6.0) / 4.0, None, None])
    self.assertEqual([t.wall_clock_seconds for t, _ in outputs.written], [0.0, 1.0, 2.0])

  def test_outer_steps_never_run_a_sync_cycle_ahead_of_their_delivery(self):
    """With outer step 0 stuck, outer steps 1 and 2 may still be decided, but not 3: it evicts below 1."""
    meshes = [Mesh(np.array(jax.devices()[i : i + 1]), ("fsdp",)) for i in range(2)]
    num_fragments = 3
    config = _config(
        **_MINIMUM_READY,
        num_diloco_fragments=num_fragments,
        diloco_sync_period=num_fragments,
        diloco_min_ready_learners=1,
        diloco_grace_window_max_seconds=0.01,  # Learner 1 never sends; do not wait long for it.
        steps=3,  # Learner 0 alone completes the budget of 2 * 3 merged steps with its step 5.
        threaded_diloco_replicate_outer_step=False,
    )
    channel = InterThreadChannel(2)
    channel.to_learner = tuple(_RecordingMailbox(mailbox) for mailbox in channel.to_learner)
    syncer = _colocated_syncer(config, meshes, channel, threaded_diloco.TransferLayoutCheck())
    _watchdog(self, channel)
    release, lead, calls, calls_lock = threading.Event(), [], [], threading.Lock()
    real_step = outer_step.weighted_nesterov_outer_step
    real_select = MinimumReadySyncerPolicy.select_next_quorum

    def weighted_step(*args, **kwargs):
      with calls_lock:
        calls.append(len(calls))
        first = len(calls) == 1
      if first:  # Outer step 0 runs until the test releases it.
        release.wait(30)
      return real_step(*args, **kwargs)

    def select(policy, syncer_ts, timeout=None):
      decision = real_select(policy, syncer_ts, timeout=timeout)
      with syncer._lock:  # pylint: disable=protected-access
        lead.append(decision.syncer_step - min(syncer._next_delivery))  # pylint: disable=protected-access
      return decision

    self.enter_context(mock.patch.object(outer_step, "weighted_nesterov_outer_step", weighted_step))
    self.enter_context(mock.patch.object(MinimumReadySyncerPolicy, "select_next_quorum", select))
    ts = policy_lib.initial_learner_timestamp(2, 0, num_fragments)
    _handshake(channel, 0, [self._fragment(meshes[0], 1.0) for _ in range(num_fragments)])  # Seeds alone.
    runner = _in_thread(syncer.run, channel)

    def send(step):
      nonlocal ts
      ts = policy_lib.after_learner_step(ts, 0, 1.0)
      f = policy_lib.fragment_for_syncer_step(step, num_fragments)
      message = MaterializedMessage(f, self._fragment(meshes[0], 0.5))
      channel.to_syncer[0].put(policy_lib.learner_envelope(0, ts, message))

    def merged(step):  # The syncer releases a merged envelope right after pulling it.
      return channel.to_syncer[0].watermark > step

    for step in range(3):
      send(step)
      deadline = time.monotonic() + 30
      while not merged(step):
        self.assertLess(time.monotonic(), deadline)
        time.sleep(0.01)
    send(3)
    time.sleep(0.5)
    self.assertFalse(merged(3))  # Outer step 3 waits for the delivery of outer step 0.
    self.assertEqual([mailbox.puts for mailbox in channel.to_learner], [[], []])
    release.set()
    for step in range(3, 6):
      if step > 3:
        send(step)
      self.assertTrue(channel.to_learner[0].wait_for_key(step - 1, timeout=30))
    runner.join(30)
    self.assertFalse(runner.is_alive())
    self.assertIsNone(channel.abort_cause)
    self.assertEqual(max(lead), num_fragments - 1)
    for mailbox in channel.to_learner:
      self.assertEqual([e.order_key for e in mailbox.puts], list(range(6)))

  def test_learner_1_seeds_and_runs_alone_when_learner_0_is_absent(self):
    """Learner 0 never sends: learner 1 seeds once the grace bound passes, on another target, and runs every step."""
    meshes = [Mesh(np.array(jax.devices()[i : i + 1]), ("fsdp",)) for i in range(2)]
    config = _config(
        **{**_MINIMUM_READY, "threaded_diloco_transport_timeout_seconds": 1e6},  # Per the fake clock the test advances.
        num_diloco_fragments=2,
        diloco_sync_period=2,
        diloco_min_ready_learners=1,
        steps=2,  # Learner 1's 4 merged steps complete the budget of 2 * 2.
        threaded_diloco_replicate_outer_step=False,  # The outer step runs on learner 0's devices, not learner 1's.
    )
    clock = _FakeClock()
    channel = InterThreadChannel(2, clock_fn=clock)
    channel.to_learner = tuple(_RecordingMailbox(mailbox) for mailbox in channel.to_learner)
    layout_check = threaded_diloco.TransferLayoutCheck()
    syncer = _colocated_syncer(config, meshes, channel, layout_check)
    _watchdog(self, channel)
    seed = (2.0, 3.0)  # Learner 1's initial fragments.
    handshake = _handshake(channel, 1, [self._fragment(meshes[1], v) for v in seed])
    runner = _in_thread(syncer.run, channel)
    ts, values = policy_lib.initial_learner_timestamp(2, 1, 2), (0.5, 0.25, 1.5, 0.75)
    for n, value in enumerate(values):
      ts = policy_lib.after_learner_step(ts, 1, 1.0)
      message = MaterializedMessage(policy_lib.fragment_for_syncer_step(n, 2), self._fragment(meshes[1], value))
      channel.to_syncer[1].put(policy_lib.learner_envelope(1, ts, message))
      deadline = time.monotonic() + 60  # The fake clock ends the startup window and each grace window.
      while (latest := channel.to_learner[1].peek_latest()) is None or latest.order_key < n:
        self.assertLess(time.monotonic(), deadline)
        clock.now += 1.0
        channel.wake_waiters()
        time.sleep(0.01)
    runner.join(60)
    self.assertFalse(runner.is_alive())
    self.assertIsNone(channel.abort_cause)
    self.assertEqual(layout_check._seed, (1, handshake.transfer))  # pylint: disable=protected-access
    with self.assertRaises(SnapshotReleasedError):  # Released once seeded.
      handshake.materialize(0, meshes[1])
    lr, momentum = np.float32(config.diloco_outer_lr), np.float32(config.diloco_outer_momentum)
    outer = {f: np.full(8, v, np.float32) for f, v in enumerate(seed)}
    trace = {f: np.zeros(8, np.float32) for f in range(2)}
    for n, value in enumerate(values):  # Learner 1 alone, with weight 1.
      f = policy_lib.fragment_for_syncer_step(n, 2)
      pseudo_grad = outer[f] - np.float32(value)
      trace[f] = momentum * trace[f] + pseudo_grad
      outer[f] = outer[f] - lr * (pseudo_grad + momentum * trace[f])
      for learner, mailbox in enumerate(channel.to_learner):
        envelope = mailbox.puts[n]
        self.assertEqual(envelope.payload["w"].sharding.mesh, meshes[0])
        np.testing.assert_allclose(envelope.payload["w"], outer[f], rtol=1e-6, err_msg=f"step {n} learner {learner}")


def _host(fragment):
  return {key: np.asarray(jax.device_get(value)) for key, value in fragment.items()}


def _same(a, b):
  return a.keys() == b.keys() and all(a[key].tobytes() == b[key].tobytes() for key in a)


class _QuorumRun:
  """Runs train.py under `minimum_ready` with `diloco_min_ready_learners=1` and records what the run did.

  `gated_learner` (if any) starts each step after its first only once the syncer has decided P + 1 more outer steps
  (or completed its budget), so it misses more than a sync cycle of updates and catches up every time, whatever the
  machine's speed. `delayed_learner` (if any) starts from parameters offset by `_DELAYED_LEARNER_OFFSET` and sends its
  startup handshake only once the syncer has decided `delay` outer steps (or completed its budget); the other learners
  then hold at their next step until its first receive returns, so the budget cannot complete before it starts.

  Attributes:
    decisions: Every quorum decision, in order.
    steps: Learner -> train steps it ran.
    params: (learner, learner step) -> its fragments (host copies, in transfer layout) right after that train step.
    applied: Learner -> (outer step, envelope) of every update it applied, in order.
    catch_ups: (learner, outer steps applied, whether its params then equal the newest update of every fragment) per
      receive that skipped updates.
    pulled: (decision, per target {learner: host copy of the fragment the syncer pulled}) per outer step.
    outer_steps: (fragment, plan, weights, whether each slot held the outer fragment) per weighted outer step and
      target, in no particular order (outer steps of different fragments overlap).
    num_extractions: Fragments extracted from staged snapshots.
    loops: Learner -> its train loop.
    seeds: The learners the syncer seeded the outer state from.
    initial: Learner -> its fragments right before its first train step.
    outer_results: (decision, per target the host copy of its result) per outer step, in no particular order.
    handshakes: Every learner's handshake.
    handshake_reads: The handshake of every fragment the syncer read from one.
    staged_steps: The local step of every snapshot staged.
    losses: (learner, learner step) -> the loss its train step returned, on device.
    telemetry: Every outer step's telemetry the run's outputs wrote, in order.
  """

  def __init__(self, test, gated_learner=None, delayed_learner=None, delay=0):
    self._test = test
    self._gated_learner = gated_learner
    self._delayed_learner = delayed_learner
    self._delay = delay
    self._cv = threading.Condition()
    self._budget_done = False
    self._delayed_started = False  # The delayed learner is done waiting for its `delay` outer steps.
    self._delayed_received = False  # Its first receive returned.
    self._outer_step_fragment = threading.local()
    self.decisions, self.steps, self.params = [], collections.Counter(), {}
    self.applied, self.catch_ups, self.pulled, self.outer_steps = collections.defaultdict(list), [], [], []
    self.num_extractions, self.loops = 0, {}
    self.seeds, self.initial, self.outer_results = [], {}, []
    self.handshakes, self.handshake_reads, self.staged_steps = [], [], []
    self.losses, self.telemetry = {}, []

  def _wait_for_decisions(self, num_more):
    with self._cv:
      target = len(self.decisions) + num_more
      self._cv.wait_for(lambda: len(self.decisions) >= target or self._budget_done, timeout=60)

  def _wait_for_the_delayed_learner(self):
    """Holds while the delayed learner, done waiting, has not returned from its first receive yet."""
    with self._cv:
      self._cv.wait_for(lambda: not self._delayed_started or self._delayed_received or self._budget_done, timeout=60)

  def run(self, *extra):
    """Trains with the test argv plus `extra`; returns self."""
    real_jit, real_run = train_utils.jit_train_and_eval_step, threaded_diloco._TrainLoop.run  # pylint: disable=protected-access
    real_select, real_materialize = MinimumReadySyncerPolicy.select_next_quorum, HostSnapshotStore.materialize
    real_apply, real_receive = threaded_diloco._TrainLoop._apply, threaded_diloco._TrainLoop._receive  # pylint: disable=protected-access
    real_outer_step, real_weighted = threaded_diloco.OuterSyncer._outer_step, outer_step.weighted_nesterov_outer_step  # pylint: disable=protected-access
    real_set_seed = threaded_diloco.TransferLayoutCheck.set_seed
    real_init, real_read = threaded_diloco.Handshake.__init__, threaded_diloco.Handshake.materialize
    real_stage = HostSnapshotStore.stage
    real_write_outer_step = threaded_diloco.RunOutputs.write_outer_step

    def jit_train_and_eval_step(config, graphdef, mesh, state, *args, **kwargs):
      p_train, p_eval = real_jit(config, graphdef, mesh, state, *args, **kwargs)
      idx = config.data_replica_index
      if idx == self._delayed_learner:  # Before the learner builds its transfer and handshake.
        params = nnx.state(state.model, nnx.Param)
        shardings = jax.tree.map(lambda x: x.sharding, params)
        offset = jax.jit(lambda p: jax.tree.map(lambda x: x + _DELAYED_LEARNER_OFFSET, p), out_shardings=shardings)
        nnx.update(state.model, offset(params))
        self._wait_for_decisions(self._delay)
        with self._cv:
          self._delayed_started = True

      def train(state, batch):
        loop = self.loops[idx]
        num_fragments = loop.learner.policy_config.num_fragments
        step = self.steps[idx]
        if not step:
          params = nnx.state(state.model, nnx.Param)
          self.initial[idx] = [_host(loop.transfer.extract(params, f)) for f in range(num_fragments)]
        if idx == self._gated_learner and step:  # Not before its first send, which comes right after compiling.
          self._wait_for_decisions(num_fragments + 1)
        if self._delayed_learner is not None and idx != self._delayed_learner:
          self._wait_for_the_delayed_learner()
        self.steps[idx] += 1
        state, metrics = p_train(state, batch)
        self.losses[(idx, step)] = metrics["scalar"]["learning/loss"]
        params = nnx.state(state.model, nnx.Param)
        self.params[(idx, step)] = [_host(loop.transfer.extract(params, f)) for f in range(num_fragments)]
        return state, metrics

      return train, p_eval

    def run_loop(loop):
      self.loops[loop.learner.learner_idx] = loop
      return real_run(loop)

    def select(policy, syncer_ts, timeout=None):
      decision = real_select(policy, syncer_ts, timeout=timeout)
      with self._cv:
        self.decisions.append(decision)
        self._budget_done = policy.is_complete(decision.syncer_ts)
        self._cv.notify_all()
      return decision

    def materialize(store, message, fragment_id, target_mesh):
      self.num_extractions += 1  # Only the syncer thread pulls.
      return real_materialize(store, message, fragment_id, target_mesh)

    def apply(loop, envelope, prefetch_future):
      self.applied[loop.learner.learner_idx].append((envelope.order_key, envelope))
      return real_apply(loop, envelope, prefetch_future)

    def receive(loop, prefetch_future):
      idx, applied = loop.learner.learner_idx, self.applied[loop.learner.learner_idx]
      before = len(applied)
      result = real_receive(loop, prefetch_future)
      previous = applied[before - 1][0] if before else INITIAL_STEP
      if len(applied) > before and applied[before][0] != previous + 1:  # Skipped evicted updates: a catch-up.
        newest = {envelope.timestamp.fragment_id: envelope.payload for _, envelope in applied}
        params = loop._params()  # pylint: disable=protected-access
        num_fragments = loop.learner.policy_config.num_fragments
        matches = len(newest) == num_fragments and all(
            _same(_host(loop.transfer.extract(params, f)), _host(newest[f])) for f in range(num_fragments)
        )
        self.catch_ups.append((idx, [key for key, _ in applied[before:]], matches))
      if idx == self._delayed_learner:
        with self._cv:
          self._delayed_received = True
          self._cv.notify_all()
      return result

    def run_outer_step(syncer, decision, pulled):
      self._outer_step_fragment.value = decision.fragment_id
      self.pulled.append((decision, [{i: _host(fragment) for i, fragment in p.items()} for p in pulled]))
      real_outer_step(syncer, decision, pulled)
      # Still under the fragment's lock: no later outer step of the fragment has run.
      results = [_host(syncer._outer[(decision.fragment_id, t)]) for t in range(len(syncer.target_meshes))]  # pylint: disable=protected-access
      self.outer_results.append((decision, results))

    def set_seed(check, learner_idx, transfer):
      self.seeds.append(learner_idx)
      return real_set_seed(check, learner_idx, transfer)

    def init_handshake(handshake, *args):
      real_init(handshake, *args)
      self.handshakes.append(handshake)

    def read_handshake(handshake, fragment_id, target_mesh):
      self.handshake_reads.append(handshake)
      return real_read(handshake, fragment_id, target_mesh)

    def stage(store, local_step, params, metrics):
      self.staged_steps.append(local_step)
      return real_stage(store, local_step, params, metrics)

    def write_outer_step(outputs, telemetry, learner_merged_tokens=None):
      self.telemetry.append(telemetry)  # Only the telemetry thread writes.
      return real_write_outer_step(outputs, telemetry, learner_merged_tokens)

    def weighted_step(outer, trace, learner_fragments, weights, **kwargs):
      placeholders = [fragment is outer for fragment in learner_fragments]
      self.outer_steps.append((self._outer_step_fragment.value, kwargs["plan"], np.array(weights), placeholders))
      return real_weighted(outer, trace, learner_fragments, weights, **kwargs)

    with contextlib.ExitStack() as stack:
      for target, name, replacement in (
          (threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step),
          (threaded_diloco._TrainLoop, "run", run_loop),  # pylint: disable=protected-access
          (threaded_diloco._TrainLoop, "_apply", apply),  # pylint: disable=protected-access
          (threaded_diloco._TrainLoop, "_receive", receive),  # pylint: disable=protected-access
          (threaded_diloco.OuterSyncer, "_outer_step", run_outer_step),
          (MinimumReadySyncerPolicy, "select_next_quorum", select),
          (HostSnapshotStore, "materialize", materialize),
          (outer_step, "weighted_nesterov_outer_step", weighted_step),
          (threaded_diloco.TransferLayoutCheck, "set_seed", set_seed),
          (threaded_diloco.Handshake, "__init__", init_handshake),
          (threaded_diloco.Handshake, "materialize", read_handshake),
          (HostSnapshotStore, "stage", stage),
          (threaded_diloco.RunOutputs, "write_outer_step", write_outer_step),
      ):
        stack.enter_context(mock.patch.object(target, name, replacement))
      train_main(
          _train_argv(
              self._test.output_dir,
              "diloco_policy=minimum_ready",
              "diloco_endpoint_mode=pull",
              "diloco_min_ready_learners=1",
              "num_diloco_fragments=3",
              "diloco_sync_period=3",  # One step between sends.
              "num_communication_overlapping_steps=1",
              "threaded_diloco_transport_timeout_seconds=60",
              *extra,
          )
      )
    return self


class QuorumEndToEndTest(parameterized.TestCase):
  """Runs train.py with two learners under the quorum policy on the CPU devices.

  On CPU, `colocated_cpu_devices` returns a learner's own devices, so each learner's "CPU" mesh is its training mesh:
  snapshots are staged and outer steps run on the learners' devices, and these tests never see CPU devices separate
  from the learners'. The learners' meshes still differ, so pulls and deliveries do cross meshes.
  """

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:  # Two learners of >= 2 devices each (CI runs on 4 CPU devices).
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  def test_quorum_without_a_slow_learner_and_its_catch_up(self):
    steps = 24
    run = _QuorumRun(self, gated_learner=1).run(f"steps={steps}", "diloco_grace_window_max_seconds=0.01")
    decisions = run.decisions
    quorums = [sorted(d.participating_envelopes) for d in decisions]
    self.assertIn([0], quorums)  # Outer steps ran without the slow learner (M = 1 < K = 2) ...
    self.assertTrue(any(1 in q for q in quorums))  # ... which still took part in some.
    for d in decisions:  # Uniform weights for the quorum, 0 for the others.
      np.testing.assert_array_equal(d.weights, [float(i in d.participating_envelopes) for i in range(2)])
    self.assertLen(run.outer_steps, 2 * len(decisions))  # One per target (the outer step is replicated).
    for _, _, weights, placeholders in run.outer_steps:  # A missing learner's slot holds the outer fragment.
      self.assertEqual(placeholders, [w == 0 for w in weights])
    self.assertIn([False, True], [placeholders for _, _, _, placeholders in run.outer_steps])
    # The slow learner missed more than a sync cycle and caught up from the newest P = 3 updates.
    slow = [INITIAL_STEP] + [key for key, _ in run.applied[1]]
    self.assertEqual(slow, sorted(set(slow)))
    self.assertTrue([(a, b) for a, b in zip(slow, slow[1:]) if b > a + 1], f"Learner 1 applied every update: {slow}")
    # Training ended on the syncer's budget (K * steps merged learner steps), not on a learner's step count: the
    # fast learner ran far more than `steps` steps to make up for the slow one.
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, 2 * steps)
    self.assertTrue(budget.is_complete(decisions[-1].syncer_ts))
    self.assertFalse(budget.is_complete(decisions[-2].syncer_ts))
    self.assertGreater(run.steps[0], steps)
    self.assertLess(run.steps[1], run.steps[0])

  def test_outer_telemetry_is_written_once_per_outer_step_with_the_token_weighted_loss(self):
    run = _QuorumRun(self, gated_learner=1).run(
        "steps=12", "diloco_grace_window_max_seconds=0.01", "diloco_weighting_mode=fragment_tokens_squared_per_step"
    )
    self.assertEqual([t.syncer_step for t in run.telemetry], [d.syncer_step for d in run.decisions])
    self.assertIn(0.5, [t.realized_quorum_ratio for t in run.telemetry])  # Some quorums ran without the slow learner.
    self.assertGreater(len({float(w) for d in run.decisions for w in d.weights if w}), 1)  # Weights that differ.
    for decision, telemetry in zip(run.decisions, run.telemetry):
      merged = {i: e.order_key for i, e in decision.participating_envelopes.items()}
      # Each participant's loss at the step it sent, weighted by its merge weight.
      losses = {i: float(run.losses[(i, step)]) for i, step in merged.items()}
      weights = {i: float(decision.weights[i]) for i in merged}
      weighted = math.fsum(weights[i] * losses[i] for i in merged) / math.fsum(weights.values())
      self.assertEqual(telemetry.weighted_loss, weighted, decision.syncer_step)
      self.assertEqual(telemetry.realized_quorum_ratio, len(merged) / 2)
      self.assertEqual(telemetry.merged_tokens, decision.merged_tokens)
      self.assertEqual(telemetry.cumulative_syncer_tokens, decision.syncer_ts.cumulative_syncer_tokens)
      self.assertEqual(telemetry.fragment_id, decision.fragment_id)

  def test_pulled_fragments_merge_plans_and_catch_ups_match_the_learners_params(self):
    """Against what the learners computed: RDA merge plans from the handshake, pulls and catch-ups bit for bit."""
    run = _QuorumRun(self, gated_learner=1).run(
        "steps=12",
        "diloco_grace_window_max_seconds=0.01",
        "diloco_outer_merge_method=radial_direction_average",
        "diloco_bucketize_non_scanned=true",
    )
    # Every outer step merged each participant's parameters right after the step it sent for, on every target: the
    # snapshot was staged after the train step, before the learner applied the updates it then received.
    for decision, per_target in run.pulled:
      f = decision.fragment_id
      for fragments in per_target:
        self.assertEqual(sorted(fragments), sorted(decision.participating_envelopes))
        for i, envelope in decision.participating_envelopes.items():
          self.assertTrue(
              _same(fragments[i], run.params[(i, envelope.order_key)][f]),
              f"Outer step {decision.syncer_step} pulled learner {i}'s fragment {f} unlike its step {envelope.order_key}",
          )
    # Each fragment is extracted once per participant, then copied to the other target.
    self.assertEqual(run.num_extractions, sum(len(d.participating_envelopes) for d in run.decisions))
    # Merge plans: as `resolve_merge_plan` resolves them for the learners' parameters (RDA on the scanned layers, the
    # arithmetic mean on fragment 0 and the bucketized embedding slices).
    loop = run.loops[0]
    expected = {
        f: outer_step.resolve_merge_plan(loop.config, loop.transfer.manipulator, fragment)
        for f, fragment in enumerate(run.params[(0, 0)])
    }
    self.assertEqual(expected[0], _AM)
    self.assertEqual({expected[f].method for f in (1, 2)}, {OuterMergeMethod.RADIAL_DIRECTION_AVERAGE})
    self.assertTrue(all(expected[f].arithmetic_keys for f in (1, 2)))
    self.assertLen(run.outer_steps, 2 * len(run.decisions))
    for f, plan, _, _ in run.outer_steps:
      self.assertEqual(plan, expected[f], f"fragment {f}")
    # After each catch-up the slow learner holds the newest update of every fragment, bit for bit.
    self.assertTrue(run.catch_ups)
    for learner, keys, matches in run.catch_ups:
      self.assertTrue(matches, f"Learner {learner} after catching up with outer steps {keys}")

  def test_learner_1_seeds_while_learner_0_is_late_and_learner_0_catches_up(self):
    """Learner 0 hands shake only after P + 1 outer steps: learner 1 seeds, and learner 0 starts from the newest P."""
    num_fragments = 3
    run = _QuorumRun(self, delayed_learner=0, delay=num_fragments + 1)
    run.run("steps=12", "diloco_grace_window_max_seconds=0.01")
    self.assertEqual(run.seeds, [1])
    # Learner 0's mailbox evicted outer step 0 before it started; it caught up instead of needing peer recovery.
    first_receive = next(c for c in run.catch_ups if c[0] == 0)
    self.assertEqual(first_receive[1][0], run.applied[0][0][0])
    self.assertGreater(first_receive[1][0], 0)
    self.assertLen(first_receive[1], num_fragments)
    self.assertTrue(all(matches for _, _, matches in run.catch_ups))
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, 2 * 12)
    self.assertTrue(budget.is_complete(run.decisions[-1].syncer_ts))
    # Every outer step against a host reference seeded from learner 1's initial parameters (learner 0 started apart).
    lr, momentum = np.float32(run.loops[1].config.diloco_outer_lr), np.float32(run.loops[1].config.diloco_outer_momentum)
    outer = dict(enumerate(run.initial[1]))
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
      for result in results:
        for key, value in updated.items():
          np.testing.assert_allclose(result[key], value, rtol=1e-5, atol=1e-6, err_msg=f"{decision.syncer_step} {key}")

  def test_learner_arriving_after_the_budget_ends_at_once_without_a_copy_or_a_leak(self):
    """Only the seed learner's parameters are read for the handshakes; a handshake keeps none, however late."""
    num_fragments = 3
    run = _QuorumRun(self, delayed_learner=0, delay=math.inf).run("steps=4", "diloco_grace_window_max_seconds=0.01")
    self.assertEqual((run.seeds, run.steps[0]), ([1], 0))  # Learner 0 handed shake after the budget and ran no step.
    self.assertEqual(sorted(run.loops), [0, 1])
    learner_of = {id(loop.transfer): i for i, loop in run.loops.items()}
    self.assertEqual(sorted(learner_of[id(h.transfer)] for h in run.handshakes), [0, 1])
    self.assertEqual([learner_of[id(h.transfer)] for h in run.handshake_reads], [1] * num_fragments)
    self.assertTrue(run.staged_steps)
    self.assertTrue(all(step >= 0 for step in run.staged_steps))  # No snapshot is staged for a handshake.
    for handshake in run.handshakes:
      with self.assertRaises(SnapshotReleasedError):
        handshake.materialize(0, run.loops[1].learner.link.cpu_mesh)

  def test_iso_tokens_budget_ends_the_run(self):
    tokens_per_step = 2 * 64  # A learner's share of the global batch (1 sequence per device) * max_target_length.
    target = 10.5 * tokens_per_step
    run = _QuorumRun(self).run(
        "steps=1",  # Ignored by the iso_tokens budget.
        "diloco_completion_mode=iso_tokens",
        f"diloco_target_tokens={target}",
        "diloco_weighting_mode=fragment_effective_tokens",
    )
    decisions = run.decisions
    final, before = decisions[-1].syncer_ts, decisions[-2].syncer_ts
    self.assertGreaterEqual(final.cumulative_syncer_tokens, target)
    self.assertLess(before.cumulative_syncer_tokens, target)
    # Every learner's merged total is its merged steps times its per-step tokens.
    merged_steps = [policy_lib.completed_steps(final.vector_ts.learner_step(i)) for i in range(2)]
    self.assertEqual(final.total_tokens, tuple(float(tokens_per_step * s) for s in merged_steps))
    self.assertGreaterEqual(sum(run.steps.values()), sum(merged_steps))
    # Token weights: the tokens each participant processed on the fragment since it last overwrote it, as counted by
    # its steps (the syncer test checks that the outer step merges with exactly these weights).
    for decision in decisions:
      for i in range(2):
        envelope = decision.participating_envelopes.get(i)
        expected = 0.0 if envelope is None else tokens_per_step * envelope.timestamp.fragment_steps[decision.fragment_id]
        self.assertEqual(decision.weights[i], expected)
