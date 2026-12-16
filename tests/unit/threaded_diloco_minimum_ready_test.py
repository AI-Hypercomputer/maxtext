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
import shutil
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
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP
from maxtext.trainers.pre_train.train import main as train_main
from maxtext.utils import train_utils
from tests.unit.threaded_diloco_test import _config, _in_thread, _RecordingMailbox, _train_argv

_MINIMUM_READY = {"diloco_policy": "minimum_ready", "threaded_diloco_transport_timeout_seconds": 60}
_AM = outer_step.MergePlan(OuterMergeMethod.ARITHMETIC_MEAN)


class _FakeClock:
  """A clock the test advances, so that grace windows end exactly when the test says."""

  def __init__(self):
    self.now = 0.0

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
    syncer = threaded_diloco.OuterSyncer(config, meshes, channel)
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
    initial = tuple(self._fragment(meshes[0], 1.0) for _ in range(2))
    channel.to_syncer[0].put(Envelope(0, INITIAL_STEP, ts[0], threaded_diloco.Handshake(initial, (_AM, _AM))))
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
    syncer = threaded_diloco.OuterSyncer(config, meshes, channel)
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
    initial = tuple(self._fragment(meshes[0], 1.0) for _ in range(num_fragments))
    channel.to_syncer[0].put(Envelope(0, INITIAL_STEP, ts, threaded_diloco.Handshake(initial, (_AM,) * num_fragments)))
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


def _host(fragment):
  return {key: np.asarray(jax.device_get(value)) for key, value in fragment.items()}


def _same(a, b):
  return a.keys() == b.keys() and all(a[key].tobytes() == b[key].tobytes() for key in a)


class _QuorumRun:
  """Runs train.py under `minimum_ready` with `diloco_min_ready_learners=1` and records what the run did.

  `gated_learner` (if any) starts each step after its first only once the syncer has decided P + 1 more outer steps
  (or completed its budget), so it misses more than a sync cycle of updates and catches up every time, whatever the
  machine's speed.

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
  """

  def __init__(self, test, gated_learner=None):
    self._test = test
    self._gated_learner = gated_learner
    self._cv = threading.Condition()
    self._budget_done = False
    self._outer_step_fragment = threading.local()
    self.decisions, self.steps, self.params = [], collections.Counter(), {}
    self.applied, self.catch_ups, self.pulled, self.outer_steps = collections.defaultdict(list), [], [], []
    self.num_extractions, self.loops = 0, {}

  def _hold_back(self, num_fragments):
    with self._cv:
      target = len(self.decisions) + num_fragments + 1
      self._cv.wait_for(lambda: len(self.decisions) >= target or self._budget_done, timeout=60)

  def run(self, *extra):
    """Trains with the test argv plus `extra`; returns self."""
    real_jit, real_run = train_utils.jit_train_and_eval_step, threaded_diloco._TrainLoop.run  # pylint: disable=protected-access
    real_select, real_materialize = MinimumReadySyncerPolicy.select_next_quorum, HostSnapshotStore.materialize
    real_apply, real_receive = threaded_diloco._TrainLoop._apply, threaded_diloco._TrainLoop._receive  # pylint: disable=protected-access
    real_outer_step, real_weighted = threaded_diloco.OuterSyncer._outer_step, outer_step.weighted_nesterov_outer_step  # pylint: disable=protected-access

    def jit_train_and_eval_step(config, *args, **kwargs):
      p_train, p_eval = real_jit(config, *args, **kwargs)
      idx = config.data_replica_index

      def train(state, batch):
        loop = self.loops[idx]
        num_fragments = loop.learner.policy_config.num_fragments
        step = self.steps[idx]
        if idx == self._gated_learner and step:  # Not before its first send, which comes right after compiling.
          self._hold_back(num_fragments)
        self.steps[idx] += 1
        state, metrics = p_train(state, batch)
        params = nnx.state(state.model, nnx.Param)
        self.params[(idx, step)] = [_host(loop.transfer.extract(params, f)) for f in range(num_fragments)]
        return state, metrics

      return train, p_eval

    def run_loop(loop, prof):
      self.loops[loop.learner.learner_idx] = loop
      return real_run(loop, prof)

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
      return result

    def run_outer_step(syncer, decision, pulled):
      self._outer_step_fragment.value = decision.fragment_id
      self.pulled.append((decision, [{i: _host(fragment) for i, fragment in p.items()} for p in pulled]))
      return real_outer_step(syncer, decision, pulled)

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
      ):
        stack.enter_context(mock.patch.object(target, name, replacement))
      train_main(
          _train_argv(
              self._test.output_dir,
              "diloco_policy=minimum_ready",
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
