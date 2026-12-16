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

"""Unit tests for the per-learner recovery of threaded DiLoCo: quarantine, peer recovery and single-writer failover.

On CI's 4 CPU devices, three learners train on one device each (CPU:0-2) next to a dedicated syncer slice (CPU:3).
Every device is a fake slice of its own: pathwaysutils' slice discovery, health checks and Cloud Pathways reshard are
replaced, and slice-downs are injected into the learners' train steps.
"""

import collections
import contextlib
import dataclasses
import functools
import shutil
import tempfile
import threading
import time
import types
from unittest import mock

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
from pathwaysutils.elastic import elastic as pw_elastic

from maxtext.common import metric_logger
from maxtext.common import profiler
from maxtext.configs import pyconfig
from maxtext.configs.types import OuterMergeMethod
from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import outer_step
from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.decoupled.deferred_message import MaterializedMessage, SnapshotReleasedError
from maxtext.trainers.diloco.decoupled.elastic_learner import LearnerElasticManager
from maxtext.trainers.diloco.decoupled.mailbox import InterThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.peer_recovery import PeerRecoveryCoordinator
from maxtext.trainers.diloco.decoupled.timestamps import VectorTimestamp
from maxtext.trainers.pre_train import train
from maxtext.utils import elastic_utils
from maxtext.utils import train_utils
from tests.unit.threaded_diloco_test import _colocated_syncer, _config, _train_argv

_NUM_LEARNERS = 3
_SYNCER_SLICE = 3
_TIMEOUT_SECONDS = 60  # Transport and slice-wait timeouts: a broken recovery fails the test instead of hanging it.


def _slice_down(learner):
  return jax.errors.JaxRuntimeError(f"DATA_LOSS: slice {learner} went down (injected)")


def _host_leaves(tree):
  """Host copies of the leaves of `tree`; PRNG keys (e.g. a train state's dropout key) as their key data."""
  leaves = jax.tree.leaves(tree)
  keys = [jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x for x in leaves]
  return [np.asarray(jax.device_get(x)) for x in keys]


def _same_leaves(a, b):
  return len(a) == len(b) and all(x.dtype == y.dtype and x.tobytes() == y.tobytes() for x, y in zip(a, b))


@functools.cache
def _num_learner_axes():
  return sum(axis != "diloco" for axis in _config().mesh_axes)


def _argv(output_dir, *extra):
  """train.py argv: 3 one-device learners under `minimum_ready` (M_min = 2) next to a dedicated syncer on CPU:3."""
  base = [arg for arg in _train_argv(output_dir) if not (arg or "").startswith("ici_diloco_parallelism=")]
  return (
      *base,
      f"ici_diloco_parallelism={_NUM_LEARNERS}",
      "diloco_policy=minimum_ready",
      "diloco_endpoint_mode=pull",
      "diloco_min_ready_learners=2",
      "num_diloco_fragments=3",
      "diloco_sync_period=3",  # One step between sends.
      "num_communication_overlapping_steps=1",
      "diloco_grace_window_max_seconds=0.01",
      f"threaded_diloco_transport_timeout_seconds={_TIMEOUT_SECONDS}",
      "diloco_syncer_device_type=tpu",
      f"diloco_syncer_slice_indices=[{_SYNCER_SLICE}]",
      f"diloco_syncer_mesh_shape=[{','.join(['1'] * _num_learner_axes())}]",
      "threaded_diloco_replicate_outer_step=false",
      "num_slices=2",  # The learners' slice and the syncer's, as num_slices counts the job's slices.
      *extra,
  )


_ELASTIC = (
    "elastic_enabled=true",
    "enable_single_controller=true",  # Elastic training needs Pathways.
    f"elastic_timeout_seconds={_TIMEOUT_SECONDS}",
    "diloco_learner_slice_poll_seconds=0.01",
)


class _Run:
  """Runs train.py with injected learner failures and records what the run did.

  Every learner starts its first train step once all have set up. `failures` maps a learner to {index of its train
  step call: error}; a slice-down error also takes the learner's fake slice down, until the syncer has decided
  `outage` outer steps with the learner offline. While a learner recovers (its slices are back, or it needs no
  slices), and until its first send once it rejoined, the other learners hold at their step boundaries, applying
  updates and serving recoveries as when blocked, so that the run cannot complete its budget without it (unless not
  `hold`). `stall` = (learner, call) holds that learner's call until the syncer has decided P + 1 more outer steps,
  then clears its mailbox (right before its next receive), as a reset would.

  Attributes:
    decisions: (decision, learners offline from when the syncer started deciding it until it decided) per outer step.
    quarantines: (learner, error, outer steps decided by then) per quarantine.
    rejoins: (learner, outer steps decided by then) per rejoin.
    recoveries: (learner, PeerRecoveryResult, host leaves of the copied train state) per recovery.
    served: (donor, timestamp, step, host leaves of its train state) per boundary at which a donor served a request.
    sends: Learner -> its own clock entry at each send.
    loops: Learner -> its train loops.
    logged: Learner -> train steps it logged.
    calls, batches: Learner -> train step calls (including failed ones) and batches loaded.
    events: (event, learner) per withdrawal, offline mark, mailbox reset, recovery and online mark, in order.
    slice_waits: Learner -> how many times it waited for its slices.
  """

  def __init__(self, test, failures=None, outage=3, stall=None, hold=True):
    self._test = test
    self._failures = failures or {}
    self._outage = outage
    self._stall = stall
    self._hold = hold
    self._cv = threading.Condition()
    self._down = {}  # Fake slice -> outer steps decided when its learner went offline (None: not offline yet).
    self._recovering = set()  # Learners recovering (or rejoined, until their first send): the others hold.
    self._awaiting_send = set()
    self._budget_done = False
    self._clear_before_receive = None
    self._started = threading.Barrier(_NUM_LEARNERS)
    self.decisions, self.quarantines, self.rejoins, self.recoveries, self.served = [], [], [], [], []
    self.sends, self.loops, self.logged = (collections.defaultdict(list) for _ in range(3))
    self.calls, self.batches, self.slice_waits = collections.Counter(), collections.Counter(), collections.Counter()
    self.events = []  # (event, learner): "withdraw", "offline", "reset", "recovered" and "online", in order.

  def _wait_for_decisions(self, num_more):
    with self._cv:
      target = len(self.decisions) + num_more
      self._cv.wait_for(lambda: len(self.decisions) >= target or self._budget_done, timeout=_TIMEOUT_SECONDS)

  def _patches(self):
    """Yields (target, name, replacement) of every patch of the run."""
    real_jit, real_run = train_utils.jit_train_and_eval_step, threaded_diloco._TrainLoop.run  # pylint: disable=protected-access
    real_receive, real_send = threaded_diloco._TrainLoop._receive, threaded_diloco._TrainLoop._send  # pylint: disable=protected-access
    real_write = threaded_diloco._TrainLoop._write_metrics  # pylint: disable=protected-access
    real_select, real_quarantine = MinimumReadySyncerPolicy.select_next_quorum, threaded_diloco.Learner.quarantine
    real_rejoin = threaded_diloco.Learner._rejoin  # pylint: disable=protected-access
    real_serve, real_recover = PeerRecoveryCoordinator.serve, PeerRecoveryCoordinator.recover
    real_wait = LearnerElasticManager.wait_for_slices
    real_withdraw, real_reset = PeerRecoveryCoordinator.withdraw, InterThreadChannel.reset_participant
    real_offline, real_online = (
        policy_lib.SyncerPolicyBase.mark_learner_offline,
        policy_lib.SyncerPolicyBase.mark_learner_online,
    )
    d = jax.devices()

    def logged(event, real):
      def call(obj, learner_id, *args, **kwargs):
        self.events.append((event, learner_id))
        return real(obj, learner_id, *args, **kwargs)

      return call

    def jit_train_and_eval_step(config, *args, **kwargs):
      p_train, p_eval = real_jit(config, *args, **kwargs)
      idx = config.data_replica_index

      def train_step(state, batch):
        call = self.calls[idx]
        self.calls[idx] += 1
        if not call:  # Learners set up one after another, in no fixed order: none may run ahead of a late one.
          self._started.wait(timeout=_TIMEOUT_SECONDS)
        if self._stall == (idx, call):
          self._wait_for_decisions(self.loops[idx][-1].learner.policy_config.num_fragments + 1)
          self._clear_before_receive = idx
        error = self._failures.get(idx, {}).get(call)
        if error is not None:
          if isinstance(error, jax.errors.JaxRuntimeError):
            with self._cv:
              self._down[idx] = None
          raise error
        return p_train(state, batch)

      return train_step, p_eval

    def run_loop(loop):
      idx = loop.learner.learner_idx
      self.loops[idx].append(loop)
      if len(self.loops[idx]) == 1:  # Its data loader lives on through recoveries.
        real_load = loop.data_loader.load_next_batch

        def load_next_batch(*args, **kwargs):
          self.batches[idx] += 1
          return real_load(*args, **kwargs)

        loop.data_loader.load_next_batch = load_next_batch
      return real_run(loop)

    def receive(loop, prefetch_future):
      idx = loop.learner.learner_idx
      if self._clear_before_receive == idx:
        self._clear_before_receive = None
        loop.learner.channel.to_learner[idx].clear()
      result = real_receive(loop, prefetch_future)
      while self._hold and result.may_start_next_step and loop.learner.channel.abort_cause is None:
        with self._cv:
          if not self._recovering - {idx}:
            break
          self._cv.wait(0.05)
        result = real_receive(loop, prefetch_future)  # Applies new updates and serves, as when blocked.
      return result

    def send(loop):
      idx = loop.learner.learner_idx
      self.sends[idx].append(loop.ts.vector_ts.learner_step(idx))
      real_send(loop)
      with self._cv:
        if idx in self._awaiting_send:  # Its first send since it rejoined: the others may go on.
          self._awaiting_send.discard(idx)
          self._recovering.discard(idx)
          self._cv.notify_all()

    def write_metrics(loop, metrics, step, is_training):
      if is_training:
        self.logged[loop.learner.learner_idx].append(step)
      return real_write(loop, metrics, step, is_training)

    def select(policy, syncer_ts, timeout=None):
      offline_before = policy.offline_learners
      decision = real_select(policy, syncer_ts, timeout=timeout)
      offline = offline_before & policy.offline_learners  # Offline while the syncer decided it.
      with self._cv:
        self.decisions.append((decision, offline))
        self._budget_done = policy.is_complete(decision.syncer_ts)
        for idx, since in list(self._down.items()):
          if since is not None and sum(idx in off for _, off in self.decisions[since:]) >= self._outage:
            del self._down[idx]  # Its slice is back.
            self._recovering.add(idx)
        self._cv.notify_all()
      return decision

    def quarantine(learner, cause):
      with self._cv:
        self.quarantines.append((learner.learner_idx, cause, len(self.decisions)))
        if learner.learner_idx in self._down and self._outage:
          self._down[learner.learner_idx] = len(self.decisions)
        else:  # It needs no slices, or they are back at once.
          self._down.pop(learner.learner_idx, None)
          self._recovering.add(learner.learner_idx)
      real_quarantine(learner, cause)

    def rejoin(learner):
      real_rejoin(learner)
      with self._cv:
        self.rejoins.append((learner.learner_idx, len(self.decisions)))
        self._awaiting_send.add(learner.learner_idx)

    def serve(coordinator, learner_id, timestamp, step, train_state, host_mesh, data_cursor_fn=None):
      served = real_serve(coordinator, learner_id, timestamp, step, train_state, host_mesh, data_cursor_fn)
      if served:
        self.served.append((learner_id, timestamp, step, _host_leaves(train_state)))
      return served

    def recover(coordinator, policy, *args, **kwargs):
      result = real_recover(coordinator, policy, *args, **kwargs)
      self.events.append(("recovered", policy.learner_id))
      self.recoveries.append((policy.learner_id, result, _host_leaves(result.snapshot.train_state)))
      return result

    def wait_for_slices(manager, **kwargs):
      self.slice_waits[manager._learner_id] += 1  # pylint: disable=protected-access
      return real_wait(manager, **kwargs)

    def get_active_slice_indices(slice_to_devices, checker=None):
      del checker
      with self._cv:
        return frozenset(s for s in slice_to_devices if s not in self._down)

    def reshard(sources, destinations, donate, cache_resharding_plans):
      del donate, cache_resharding_plans
      return jax.device_put(sources, destinations)

    yield from (
        (threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step),
        (threaded_diloco._TrainLoop, "run", run_loop),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_receive", receive),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_send", send),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_write_metrics", write_metrics),  # pylint: disable=protected-access
        (MinimumReadySyncerPolicy, "select_next_quorum", select),
        (threaded_diloco.Learner, "quarantine", quarantine),
        (threaded_diloco.Learner, "_rejoin", rejoin),
        (PeerRecoveryCoordinator, "serve", serve),
        (PeerRecoveryCoordinator, "recover", recover),
        (PeerRecoveryCoordinator, "withdraw", logged("withdraw", real_withdraw)),
        (InterThreadChannel, "reset_participant", logged("reset", real_reset)),
        (policy_lib.SyncerPolicyBase, "mark_learner_offline", logged("offline", real_offline)),
        (policy_lib.SyncerPolicyBase, "mark_learner_online", logged("online", real_online)),
        (LearnerElasticManager, "wait_for_slices", wait_for_slices),
        (syncer_mesh, "tpu_devices_by_slice", lambda: {i: [device] for i, device in enumerate(d)}),
        (pw_elastic, "get_slice_to_devices", lambda devices: {d.index(x): [x] for x in devices}),
        (pw_elastic, "get_active_slice_indices", get_active_slice_indices),
        (syncer_mesh.pw_reshard, "reshard", reshard),
        # On CPU every one-device mesh's "colocated CPUs" would be CPU:0, learner 0's device: give each learner its own.
        (threaded_diloco.colocated_python, "colocated_cpu_devices", lambda mesh: mesh),
    )

  def run(self, *extra):
    """Trains with the test argv plus `extra`; returns self."""
    with contextlib.ExitStack() as stack:
      for target, name, replacement in self._patches():
        stack.enter_context(mock.patch.object(target, name, replacement))
      train.main(_argv(self._test.output_dir, *extra))
    return self

  def offline_decisions(self, learner):
    """The outer steps the syncer decided while `learner` was offline."""
    return [decision for decision, offline in self.decisions if learner in offline]


class _FailoverRun(_Run):
  """A `_Run` that also records who writes the run's single-writer outputs, by phase of learner 0's outage.

  Phases: "before" learner 0 went offline, "outage" until it rejoined, "after". A learner switches roles strictly
  within the outage: `quarantines` grows before learner 0 is marked unhealthy, `rejoins` after it is marked healthy.

  Attributes:
    goodput: Learner -> (phase, whether it got the goodput recorder) per access, e.g. once per train step.
    metrics_writes: (learner, phase) per metrics-file write.
    profilers: (learner, profiler mode) per profiler built.
  """

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.goodput, self.metrics_writes, self.profilers = collections.defaultdict(list), [], []

  def phase(self):
    with self._cv:
      if not any(i == 0 for i, _, _ in self.quarantines):
        return "before"
      return "after" if any(i == 0 for i, _ in self.rejoins) else "outage"

  def _patches(self):
    yield from super()._patches()
    real_recorder = threaded_diloco.Learner.recorder  # A property.
    real_write_locally, real_profiler_init = metric_logger.MetricLogger.write_metrics_locally, profiler.Profiler.__init__

    def recorder(learner):
      got = real_recorder.__get__(learner)
      self.goodput[learner.learner_idx].append((self.phase(), got is not None))
      return got

    def write_metrics_locally(logger, metrics, step):
      self.metrics_writes.append((int(logger.config.run_name.rsplit("_", 1)[1]), self.phase()))
      return real_write_locally(logger, metrics, step)

    def profiler_init(prof, config, *args, **kwargs):
      self.profilers.append((int(config.run_name.rsplit("_", 1)[1]), config.profiler))
      return real_profiler_init(prof, config, *args, **kwargs)

    yield from (
        (threaded_diloco.Learner, "recorder", property(recorder)),
        (train, "create_goodput_recorder", lambda config: mock.Mock(name="recorder")),
        (metric_logger.MetricLogger, "write_metrics_locally", write_metrics_locally),
        (profiler.Profiler, "__init__", profiler_init),
        (jax.profiler, "start_trace", mock.Mock()),  # Learner 0 profiles from step 1 on.
        (jax.profiler, "stop_trace", mock.Mock()),
    )


def _skip_unless_four_devices(test):
  if jax.device_count() < 4:
    test.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")


class RecoveryEndToEndTest(parameterized.TestCase):
  """Runs train.py with three learners and a dedicated syncer, and injects learner failures."""

  def setUp(self):
    super().setUp()
    _skip_unless_four_devices(self)
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  def _assert_monotonic_syncer_clock(self, run):
    for (a, _), (b, _) in zip(run.decisions, run.decisions[1:]):
      self.assertEqual(b.syncer_step, a.syncer_step + 1)
      for i in range(_NUM_LEARNERS):
        self.assertGreaterEqual(b.syncer_ts.vector_ts.learner_step(i), a.syncer_ts.vector_ts.learner_step(i))
        self.assertGreaterEqual(b.syncer_ts.total_tokens[i], a.syncer_ts.total_tokens[i])

  def test_slice_down_quarantines_the_learner_and_it_rejoins_from_a_peer(self):
    fail_call, outage = 2, 3
    run = _Run(self, failures={1: {fail_call: _slice_down(1)}}, outage=outage).run("steps=12", *_ELASTIC)

    # Learner 1 alone went offline, once, and came back; the others and the syncer kept going with M = 2.
    self.assertEqual([(i, type(e)) for i, e, _ in run.quarantines], [(1, jax.errors.JaxRuntimeError)])
    # In the order the peers and the syncer rely on (withdrawals repeat: on the fault, on leaving the loop, by recover).
    learner_1 = [event for event, learner in run.events if learner == 1]
    first = {event: learner_1.index(event) for event in ("withdraw", "offline", "reset", "recovered", "online")}
    self.assertEqual(sorted(first, key=first.get), ["withdraw", "offline", "reset", "recovered", "online"])
    self.assertEqual([learner_1.count(event) for event in ("offline", "reset", "online")], [1, 1, 1])
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertEqual(run.slice_waits, {1: 1})
    during = run.offline_decisions(1)
    self.assertGreaterEqual(len(during), outage)
    for decision in during:
      self.assertEqual(sorted(decision.participating_envelopes), [0, 2])
      np.testing.assert_array_equal(decision.weights, [1.0, 0.0, 1.0])
    rejoined_at = run.rejoins[0][1]
    self.assertTrue(any(1 in d.participating_envelopes for d, _ in run.decisions[:rejoined_at]))  # Before it failed.
    self.assertTrue(any(1 in d.participating_envelopes for d, _ in run.decisions[rejoined_at:]))  # After it rejoined.
    budget = policy_lib.ContinuationBudget(policy_lib.CompletionMode.LEARNER_STEPS, _NUM_LEARNERS * 12)
    self.assertTrue(budget.is_complete(run.decisions[-1][0].syncer_ts))

    # It copied a healthy peer's whole train state (parameters, optimizer state and step) at that peer's boundary.
    self.assertLen(run.recoveries, 1)
    learner, result, recovered = run.recoveries[0]
    donor = result.snapshot.donor_id
    self.assertEqual(learner, 1)
    self.assertIn(donor, (0, 2))
    [handoff] = [s for s in run.served if s[0] == donor and s[2] == result.snapshot.step]
    self.assertEqual(handoff[1], result.snapshot.donor_ts)
    self.assertTrue(_same_leaves(recovered, handoff[3]), "The recovered state differs from the donor's.")
    # The donor had applied every update learner 1's mailbox reset dropped: at least those decided before it failed.
    quarantined_at = run.quarantines[0][2]
    self.assertGreaterEqual(result.snapshot.donor_ts.vector_ts.syncer_step, quarantined_at - 1)
    self.assertEqual(result.timestamp.vector_ts.syncer_step, result.snapshot.donor_ts.vector_ts.syncer_step)

    # Monotonic clocks: the syncer's never moves back, and learner 1's sends after rejoining are fresh to it.
    self._assert_monotonic_syncer_clock(run)
    merged_before = max(d.syncer_ts.vector_ts.learner_step(1) for d, _ in run.decisions[:rejoined_at])
    self.assertEqual(result.timestamp.vector_ts.learner_step(1), merged_before)
    self.assertEqual(result.syncer_seen_learner_step, merged_before)
    sends_after = run.sends[1][fail_call:]
    self.assertTrue(sends_after)
    self.assertGreater(sends_after[0], merged_before)
    self.assertEqual(sends_after, sorted(set(sends_after)))

    # Its train steps continue from the donor's count, and it kept its own data iterator: one batch per step call.
    self.assertEqual(run.logged[1][:fail_call], list(range(fail_call)))
    after = run.logged[1][fail_call:]
    self.assertEqual(after, list(range(result.snapshot.step, result.snapshot.step + len(after))))
    self.assertLen(run.loops[1], 2)
    self.assertIs(run.loops[1][0].data_loader, run.loops[1][1].data_loader)
    self.assertEqual(run.loops[1][0].snapshots.size, 0)  # Its unmerged sends were dropped with their snapshots.
    self.assertEqual(run.batches, run.calls)

  @parameterized.named_parameters(("train_step", False), ("prefetch_thread", True))
  def test_slice_down_in_a_helper_thread_is_handed_to_the_learner(self, in_prefetch):
    """A slice-down raised by the prefetch thread is recovered from like one in the train step."""
    # Its slices are back at once (outage 0): the others hold from its quarantine on, so the run cannot end first.
    if not in_prefetch:
      run = _Run(self, failures={1: {2: _slice_down(1)}}, outage=0).run("steps=12", *_ELASTIC)
    else:
      real_to_learner, moves = threaded_diloco.SyncerLink.to_learner, collections.Counter()

      def to_learner(link, fragment):
        if link.mesh.devices.flat[0] == jax.devices()[1]:
          moves[1] += 1
          if moves[1] == 1:  # Its first syncer update.
            raise _slice_down(1)
        return real_to_learner(link, fragment)

      self.enter_context(mock.patch.object(threaded_diloco.SyncerLink, "to_learner", to_learner))
      run = _Run(self, outage=0).run("steps=12", *_ELASTIC)
    self.assertEqual([i for i, _, _ in run.quarantines], [1])
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertLen(run.recoveries, 1)

  def test_learners_blocked_at_their_overlap_bound_serve_the_recovery(self):
    """With M_min = K the syncer waits for learner 1, so the others block at their overlap bound; they still serve."""
    run = _Run(self, failures={1: {2: _slice_down(1)}}, outage=0, hold=False)
    run.run("steps=8", *_ELASTIC, "diloco_min_ready_learners=3", "threaded_diloco_transport_timeout_seconds=20")
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertEqual(run.offline_decisions(1), [])  # No quorum without it.
    self.assertLen(run.recoveries, 1)
    self.assertTrue(all(len(d.participating_envelopes) == _NUM_LEARNERS for d, _ in run.decisions))

  def test_fatal_error_in_a_learner_aborts_the_run_with_it(self):
    error = ValueError("learner 1 failed")
    start = time.monotonic()
    with self.assertRaises(ValueError) as ctx:
      _Run(self, failures={1: {2: error}}).run("steps=12", *_ELASTIC)
    self.assertIs(ctx.exception, error)
    self.assertLess(time.monotonic() - start, _TIMEOUT_SECONDS)

  def test_recoveries_beyond_elastic_max_retries_stop_the_run(self):
    first, second = _slice_down(1), _slice_down(1)
    run = _Run(self, failures={1: {2: first, 4: second}}, outage=2)
    with self.assertRaises(jax.errors.JaxRuntimeError) as ctx:
      run.run("steps=12", *_ELASTIC, "elastic_max_retries=1")
    self.assertIs(ctx.exception, second)
    self.assertEqual([(i, e) for i, e, _ in run.quarantines], [(1, first)])
    self.assertEqual([i for i, _ in run.rejoins], [1])

  def test_learner_that_needs_peer_recovery_recovers_without_waiting_for_slices(self):
    """Learner 1's mailbox is cleared while it stalls: it recovers from a peer instead of raising, elasticity off."""
    run = _Run(self, stall=(1, 2)).run("steps=12")
    self.assertEqual([(i, type(e)) for i, e, _ in run.quarantines], [(1, threaded_diloco._PeerRecoveryNeeded)])  # pylint: disable=protected-access
    self.assertEqual([i for i, _ in run.rejoins], [1])
    self.assertEqual(run.slice_waits, {})
    self.assertIsNone(run.loops[1][0].learner.elastic)
    self.assertLen(run.recoveries, 1)
    learner, result, recovered = run.recoveries[0]
    self.assertEqual(learner, 1)
    [handoff] = [s for s in run.served if s[0] == result.snapshot.donor_id and s[2] == result.snapshot.step]
    self.assertTrue(_same_leaves(recovered, handoff[3]))
    self.assertTrue(any(1 in d.participating_envelopes for d, _ in run.decisions[run.rejoins[0][1] :]))
    self._assert_monotonic_syncer_clock(run)

  def test_learner_0_failure_hands_its_outputs_to_learner_1_and_spares_the_dedicated_syncer(self):
    metrics_file = f"{self.output_dir}/metrics.txt"
    run = _FailoverRun(self, failures={0: {3: _slice_down(0)}}, outage=3)
    run.run("steps=12", *_ELASTIC, f"metrics_file={metrics_file}", "profiler=xplane", "skip_first_n_steps_for_profiler=1")
    self.assertEqual([i for i, _, _ in run.quarantines], [0])
    self.assertEqual([i for i, _ in run.rejoins], [0])  # The run completed: the syncer outlived learner 0's slice.
    # Goodput: learner 0 records it except while it is down, when learner 1 does; learner 2 never.
    self.assertEqual({phase for phase, recorded in run.goodput[0] if recorded}, {"before", "after"})
    self.assertEqual({phase for phase, recorded in run.goodput[1] if recorded}, {"outage"})
    self.assertFalse(any(recorded for _, recorded in run.goodput[2]))
    # The metrics file and the profiler follow the same role.
    writers = collections.defaultdict(set)
    for learner, phase in run.metrics_writes:
      writers[learner].add(phase)
    self.assertEqual(sorted(writers), [0, 1])
    self.assertIn("after", writers[0])
    self.assertTrue(writers[0] - {"after"})  # Its steps before it went down (written up to a step late).
    self.assertNotIn("before", writers[1])
    self.assertEqual([learner for learner, mode in run.profilers if mode == "xplane"], [0, 1])

  def test_streaming_learner_slice_down_still_stops_the_run(self):
    """Under the lockstep policy a learner cannot rejoin: a slice-down aborts the run, elasticity or not."""
    config = pyconfig.initialize(
        [
            *_train_argv(self.output_dir),
            "num_diloco_fragments=3",
            "diloco_sync_period=3",
            "num_communication_overlapping_steps=1",
            "steps=6",
            f"threaded_diloco_transport_timeout_seconds={_TIMEOUT_SECONDS}",
        ],
        elastic_enabled=True,
        enable_single_controller=True,
        elastic_backup_kind="checkpoint",
    )
    self.assertFalse(elastic_utils.per_learner_elastic(config))
    error, real_jit = _slice_down(1), train_utils.jit_train_and_eval_step
    offline = []

    def jit_train_and_eval_step(learner_config, *args, **kwargs):
      p_train, p_eval = real_jit(learner_config, *args, **kwargs)
      if learner_config.data_replica_index != 1:
        return p_train, p_eval
      return mock.Mock(side_effect=error), p_eval

    self.enter_context(mock.patch.object(threaded_diloco.train_utils, "jit_train_and_eval_step", jit_train_and_eval_step))
    self.enter_context(mock.patch.object(policy_lib.SyncerPolicyBase, "mark_learner_offline", offline.append))
    serve = self.enter_context(mock.patch.object(PeerRecoveryCoordinator, "serve"))
    with self.assertRaises(jax.errors.JaxRuntimeError) as ctx:
      threaded_diloco.run_threaded_diloco(config, None, train.train_step, train.eval_step)
    self.assertIs(ctx.exception, error)
    self.assertEqual(offline, [])
    serve.assert_not_called()  # No learner offers its state: none could rejoin.


class SyncerWithOfflineLearnersTest(parameterized.TestCase):
  """A decision that merges a learner which then went offline and released its envelope."""

  def setUp(self):
    """A colocated syncer of three one-device learners under `minimum_ready`."""
    super().setUp()
    _skip_unless_four_devices(self)
    self.meshes = [Mesh(np.array(jax.devices()[i : i + 1]), ("fsdp",)) for i in range(_NUM_LEARNERS)]
    config = _config(
        ici_diloco_parallelism=_NUM_LEARNERS,
        diloco_policy="minimum_ready",
        diloco_endpoint_mode="pull",
        diloco_min_ready_learners=1,
        threaded_diloco_replicate_outer_step=False,
    )
    self.channel = InterThreadChannel(_NUM_LEARNERS)
    self.syncer = _colocated_syncer(config, self.meshes, self.channel, threaded_diloco.TransferLayoutCheck())

  def _decision(self, participants, values):
    """Outer step 0 (fragment 1) merging `participants` with weight 1, each with a fragment of its value."""
    envelopes, ts = {}, policy_lib.initial_syncer_timestamp(_NUM_LEARNERS)
    for i in participants:
      learner_ts = policy_lib.after_learner_step(policy_lib.initial_learner_timestamp(_NUM_LEARNERS, i, 3), i, 10.0)
      fragment = {"w": jax.device_put(jnp.full((4,), values[i], jnp.float32), NamedSharding(self.meshes[i], P()))}
      envelopes[i] = policy_lib.learner_envelope(i, learner_ts, MaterializedMessage(1, fragment))
    weights = np.array([float(i in participants) for i in range(_NUM_LEARNERS)], np.float32)
    syncer_ts = dataclasses.replace(ts, vector_ts=VectorTimestamp(ts.vector_ts.vector[:-1] + (0,)), fragment_id=1)
    return policy_lib.QuorumDecision(
        0, 1, envelopes, weights, 10.0 * len(participants), syncer_ts, 0.0, membership_epochs=(0,) * _NUM_LEARNERS
    )

  def test_merges_without_an_offline_learner_whose_envelope_was_released(self):
    decision = self._decision([0, 1], {0: 1.0, 1: 3.0})
    decision.participating_envelopes[1].payload.release()
    with self.assertRaises(SnapshotReleasedError):  # Online: a released envelope is a bug.
      self.syncer._pull(decision)  # pylint: disable=protected-access
    self.syncer.policy.mark_learner_offline(1)
    merged, pulled = self.syncer._pull(decision)  # pylint: disable=protected-access
    self.assertEqual(sorted(merged.participating_envelopes), [0])
    np.testing.assert_array_equal(merged.weights, [1.0, 0.0, 0.0])
    self.assertEqual(merged.merged_tokens, 10.0)
    self.assertEqual([sorted(p) for p in pulled], [[0]])
    self.assertEqual((merged.syncer_ts, merged.fragment_id), (decision.syncer_ts, decision.fragment_id))

  def test_outer_fragment_stays_when_every_participant_went_offline(self):
    decision = self._decision([1], {1: 3.0})
    decision.participating_envelopes[1].payload.release()
    self.syncer.policy.mark_learner_offline(1)
    outer = {"w": jax.device_put(jnp.ones((4,), jnp.float32), NamedSharding(self.meshes[0], P()))}
    self.syncer._outer[(1, 0)], self.syncer._trace[(1, 0)] = outer, {"w": jnp.zeros((4,))}  # pylint: disable=protected-access
    self.syncer._merge_plans = (outer_step.MergePlan(OuterMergeMethod.ARITHMETIC_MEAN),) * 3  # pylint: disable=protected-access
    merged, pulled = self.syncer._pull(decision)  # pylint: disable=protected-access
    self.syncer._outer_step(merged, pulled)  # pylint: disable=protected-access
    for mailbox in self.channel.to_learner:  # Every learner still gets outer step 0: the unchanged outer fragment.
      [envelope] = mailbox.peek_all_since(-1)
      np.testing.assert_array_equal(np.asarray(envelope.payload["w"]), np.ones(4))


class PrimaryLearnerTest(parameterized.TestCase):

  def test_lowest_healthy_learner_is_primary(self):
    primary = threaded_diloco.PrimaryLearner(3)
    self.assertEqual([primary.is_primary(i) for i in range(3)], [True, False, False])
    primary.set_healthy(0, False)
    self.assertEqual([primary.is_primary(i) for i in range(3)], [False, True, False])
    primary.set_healthy(1, False)
    self.assertEqual([primary.is_primary(i) for i in range(3)], [False, False, True])
    primary.set_healthy(0, True)
    self.assertEqual([primary.is_primary(i) for i in range(3)], [True, False, False])
    for i in range(3):
      primary.set_healthy(i, False)
    self.assertEqual([primary.is_primary(i) for i in range(3)], [False, False, False])


class TrainFuncTest(parameterized.TestCase):
  """`train.get_train_func` leaves per-learner elasticity to the threaded DiLoCo learners."""

  @parameterized.named_parameters(
      ("per_learner", True, "minimum_ready", False),
      ("lockstep_threaded", True, "streaming", True),
      ("spmd", False, "streaming", True),
  )
  def test_elastic_retry_only_for_process_wide_elasticity(self, threaded, policy, wraps):
    config = types.SimpleNamespace(elastic_enabled=True, enable_threaded_diloco=threaded, diloco_policy=policy)
    retry = self.enter_context(mock.patch.object(train.elastic_utils, "elastic_retry", return_value=lambda fn: fn))
    run = self.enter_context(mock.patch.object(train, "run"))
    self.enter_context(mock.patch.object(train.snapshotting, "create_snapshotter", return_value=None))
    self.enter_context(mock.patch.object(train, "initialize", return_value=(config, mock.sentinel.recorder)))
    train.get_train_func(config, mock.sentinel.recorder, ["train.py"])()
    self.assertEqual(retry.called, wraps)
    run.assert_called_once()
    self.assertIs(run.call_args.args[0], config)


def _called_with_a_config(live_devices):
  """Whether a spy of `elastic_utils.live_devices` was asked for a config's live devices (not for every device)."""
  return any(arg is not None for c in live_devices.call_args_list for arg in (*c.args, *c.kwargs.values()))


class ConfigTest(parameterized.TestCase):
  """Per-learner elasticity in the config: nothing process-wide reacts to slice health."""

  _PER_LEARNER = {
      "elastic_enabled": True,
      "enable_single_controller": True,
      "diloco_policy": "minimum_ready",
      "diloco_endpoint_mode": "pull",
  }

  def test_per_learner_elasticity_skips_the_process_wide_manager_and_live_devices(self):
    init = self.enter_context(mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"))
    live = self.enter_context(mock.patch.object(elastic_utils, "live_devices", wraps=elastic_utils.live_devices))
    config = _config(**self._PER_LEARNER)  # elastic_backup_kind keeps its default ("snapshot"): it does not apply.
    self.assertTrue(elastic_utils.per_learner_elastic(config))
    init.assert_not_called()
    self.assertFalse(_called_with_a_config(live))
    self.assertEqual(config.num_target_devices, jax.device_count())
    self.assertFalse(threaded_diloco.make_learner_config(config, 1).elastic_enabled)
    self.assertEqual((config.diloco_learner_slice_axis, config.diloco_learner_slice_poll_seconds), ("data", 10.0))

  def test_process_wide_elasticity_is_unchanged(self):
    init = self.enter_context(mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"))
    self.enter_context(mock.patch.object(elastic_utils, "live_devices", return_value=jax.devices()))
    with self.assertRaisesRegex(ValueError, "not supported with DiLoCo"):
      _config(elastic_enabled=True, enable_single_controller=True)  # Streaming: the snapshot backup is rejected.
    config = _config(elastic_enabled=True, enable_single_controller=True, elastic_backup_kind="checkpoint")
    self.assertFalse(elastic_utils.per_learner_elastic(config))
    init.assert_called()
    self.assertTrue(threaded_diloco.make_learner_config(config, 1).elastic_enabled)

  @parameterized.named_parameters(
      ("diloco_axis", {"diloco_learner_slice_axis": "diloco"}, "must be a learner mesh axis"),
      ("unknown_axis", {"diloco_learner_slice_axis": "slices"}, "must be a learner mesh axis"),
      ("infinite_poll", {"diloco_learner_slice_poll_seconds": float("inf")}, "must be finite"),
  )
  def test_invalid_per_learner_keys(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      _config(**self._PER_LEARNER, **overrides)

  def test_learner_meshes_leave_the_dedicated_syncer_out(self):
    """An elastic mesh would take every live device, the dedicated syncer's included."""
    _skip_unless_four_devices(self)
    d = jax.devices()
    self.enter_context(
        mock.patch.object(syncer_mesh, "tpu_devices_by_slice", return_value={i: [x] for i, x in enumerate(d)})
    )
    live = self.enter_context(mock.patch.object(elastic_utils, "live_devices", wraps=elastic_utils.live_devices))
    config = _config(
        **self._PER_LEARNER,
        ici_diloco_parallelism=_NUM_LEARNERS,
        diloco_syncer_device_type="tpu",
        diloco_syncer_slice_indices=[_SYNCER_SLICE],
        diloco_syncer_mesh_shape=[1] * _num_learner_axes(),
        threaded_diloco_replicate_outer_step=False,
        num_slices=2,
    )
    links, placement = threaded_diloco.build_placement(config)
    self.assertEqual([link.mesh.devices.flatten().tolist() for link in links], [[d[0]], [d[1]], [d[2]]])
    self.assertEqual(placement.per_learner_syncer_meshes[0].devices.flatten().tolist(), [d[_SYNCER_SLICE]])
    self.assertFalse(_called_with_a_config(live))
    # Each learner follows its own slices only: here one, on its device.
    self.enter_context(
        mock.patch.object(pw_elastic, "get_slice_to_devices", lambda devices: {d.index(x): [x] for x in devices})
    )
    managers = [threaded_diloco.learner_elastic_manager(config, i, link.mesh) for i, link in enumerate(links)]
    self.assertEqual(
        [(m.total_slices, m.active_slices, m.mesh) for m in managers], [(1, {i}, links[i].mesh) for i in range(3)]
    )
    self.assertIsNone(threaded_diloco.learner_elastic_manager(_config(), 0, links[0].mesh))
