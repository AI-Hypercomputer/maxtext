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

"""Unit tests for threaded DiLoCo replaying a virtual-time simulator tape (`diloco_policy="replay"`).

On CI's 4 CPU devices, three learners train on one device each (CPU:0-2) next to a dedicated syncer slice (CPU:3), as
in `threaded_diloco_recovery_test`.
"""

import collections
import contextlib
import functools
import os
import shutil
import tempfile
import threading
from unittest import mock

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import simulator
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig
from maxtext.trainers.diloco.decoupled.peer_recovery import PeerRecoveryCoordinator
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, WeightingMode
from maxtext.trainers.diloco.decoupled.replay_policy import ReplayConfig, ReplaySyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP
from maxtext.trainers.pre_train.train import main as train_main
from tests.unit.threaded_diloco_test import _config, _train_argv

_K = 3
_P = 3
_SYNCER_SLICE = 3
_TIMEOUT_SECONDS = 60  # Transport timeout: a replay that cannot follow its tape fails the test instead of hanging it.


def _simulate(learner_token_fractions=()):
  """A tape of 14 virtual seconds of 1 s steps: K = 3, P = 3, a send every step, tau = 1, minimum quorum 1.

  Learner 2 steps at half speed, and learner 1 loses its only pod at 3.5 s and rejoins from a peer's state once it
  returns 3 s later, so quorums hold 1, 2 or 3 learners. One pod per learner: every step trains on the full batch.
  """
  policy_cfg = MinimumReadyConfig(
      num_learners=_K,
      min_ready_learners=1,
      num_fragments=_P,
      steps_between_syncs=1,
      overlap_steps=1,
      weighting_mode=WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP,
      budget=ContinuationBudget(CompletionMode.SYNCER_STEPS, 10**9),
      min_grace_window_seconds=0.1,
      max_grace_window_seconds=0.4,
      grace_slack_fraction=0.5,
      ema_alpha=0.5,
  )
  sim_cfg = simulator.SimulatorConfig(
      total_chips=_K * 8192,
      interruptions_per_pod_per_day=0.0,
      elastic_reconfig_seconds=1.0,
      peer_recovery_seconds=0.5,
      outer_step_seconds=0.25,
      tokens_per_inner_step=_K * 128.0,
      duration_seconds=14.0,
      learner_slowdowns=(1.0, 1.0, 2.0),
      learner_token_fractions=learner_token_fractions,
      outages=(simulator.PodOutage(first_pod=1, num_pods=1, start_seconds=3.5, duration_seconds=3.0),),
  )
  return simulator.simulate(sim_cfg, policy_cfg)


def _save(result, directory):
  path = os.path.join(directory, "tape.jsonl")
  simulator.save_tape_jsonl(result.tape_header, result.tape, path)
  return path


@functools.cache
def _num_learner_axes():
  return sum(axis != "diloco" for axis in _config().mesh_axes)


def _argv(output_dir, tape_path, *extra):
  """train.py argv: 3 one-device learners replaying `tape_path` next to a dedicated syncer on CPU:3."""
  base = [arg for arg in _train_argv(output_dir) if not (arg or "").startswith("ici_diloco_parallelism=")]
  return (
      *base,
      f"ici_diloco_parallelism={_K}",
      "diloco_policy=replay",
      "diloco_endpoint_mode=pull",
      f"diloco_replay_tape_path={tape_path}",
      f"num_diloco_fragments={_P}",
      f"diloco_sync_period={_P}",  # One step between sends.
      "num_communication_overlapping_steps=1",
      "steps=10",  # Only the learning rate horizon: the replay ends after the tape's last outer step.
      f"threaded_diloco_transport_timeout_seconds={_TIMEOUT_SECONDS}",
      "diloco_syncer_device_type=tpu",
      f"diloco_syncer_slice_indices=[{_SYNCER_SLICE}]",
      f"diloco_syncer_mesh_shape=[{','.join(['1'] * _num_learner_axes())}]",
      "threaded_diloco_replicate_outer_step=false",
      "num_slices=2",  # The learners' slice and the syncer's, as num_slices counts the job's slices.
      *extra,
  )


def _host_leaves(tree):
  leaves = jax.tree.leaves(tree)
  keys = [jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x for x in leaves]
  return [np.asarray(jax.device_get(x)) for x in keys]


def _state(timestamp, learner):
  """(learner step, newest applied outer step) of a learner's timestamp, as the tape records them."""
  return timestamp.vector_ts.learner_step(learner), max(timestamp.vector_ts.syncer_step, INITIAL_STEP)


def _tape_events(tape):
  """Per learner, what the tape recorded it doing.

  Returns:
    applies: learner -> (life, learner step, newest outer step applied) per receive that applied.
    failures: learner -> learner step after which it lost its state, per loss.
    rejoins: learner -> (donor, donor's (learner step, applied outer step)) per rejoin.
  """
  applies, failures, rejoins = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
  lives = collections.Counter()
  for record in tape:
    for event in record["learner_events"]:
      learner = event["learner"]
      if event["kind"] == "apply":
        applies[learner].append((lives[learner], event["learner_step"], event["syncer_step"]))
      elif event["kind"] == "offline":
        failures[learner].append(event["learner_step"])
      elif event["kind"] == "online":
        lives[learner] += 1
        donor_state = (event["donor_learner_step"], max(event["donor_syncer_step"], INITIAL_STEP))
        rejoins[learner].append((event["donor"], donor_state))
  return applies, failures, rejoins


class _ReplayRun:
  """Runs train.py under `replay` and records what the run did.

  `lagging_failures` maps a learner to an outer step: once it reaches its recorded loss of state, it waits until that
  outer step is in its mailbox before it goes offline, so it fails behind the syncer, which must keep the updates it
  applies after it rejoins (as a straggler would).

  Attributes:
    decisions: Every outer step the replay syncer decided, in order.
    applies: Learner -> (life, learner step, newest outer step applied) per receive that applied updates.
    failures: Learner -> its learner step at each loss of state.
    handed_over: (recovery, donor, donor's (learner step, applied outer step), its step count, host leaves of its train
      state) per hand-over.
    taken: (recovery, step count, host leaves of the copied train state) per rejoin.
    telemetry: (telemetry, learner-merged tokens) per outer step the run's outputs wrote.
    loads, parses: Calls of `simulator.load_tape_jsonl` and `ReplayConfig.from_tape`.
  """

  def __init__(self, test, lagging_failures=None):
    self._test = test
    self._lagging_failures = lagging_failures or {}
    self._lock = threading.Lock()
    self._lives = collections.Counter()
    self.decisions, self.handed_over, self.taken, self.telemetry = [], [], [], []
    self.applies, self.failures = collections.defaultdict(list), collections.defaultdict(list)
    self.loads, self.parses = 0, 0

  def _patches(self):
    """(object, attribute, replacement) per spy and per stand-in for the CPU devices."""
    real_load, real_from_tape = simulator.load_tape_jsonl, ReplayConfig.from_tape
    real_select = ReplaySyncerPolicy.select_next_quorum
    train_loop = threaded_diloco._TrainLoop  # pylint: disable=protected-access
    real_apply_all, real_receive = train_loop._apply_all, train_loop._receive  # pylint: disable=protected-access
    real_rejoin = threaded_diloco.Learner._rejoin  # pylint: disable=protected-access
    real_hand_over, real_take = PeerRecoveryCoordinator.hand_over, PeerRecoveryCoordinator.take_hand_over
    real_write = threaded_diloco.RunOutputs.write_outer_step
    devices = jax.devices()

    def load(path):
      with self._lock:
        self.loads += 1
      return real_load(path)

    def from_tape(*args):
      with self._lock:
        self.parses += 1
      return real_from_tape(*args)

    def select(policy, syncer_ts, timeout=None):
      decision = real_select(policy, syncer_ts, timeout=timeout)
      self.decisions.append(decision)  # Only the syncer's decision thread decides.
      return decision

    def apply_all(loop, result, prefetch_future):
      idx = loop.learner.learner_idx
      if result.updates_to_apply:
        start = result.start_state.timestamp.vector_ts.learner_step(idx)
        self.applies[idx].append((self._lives[idx], start, result.updates_to_apply[-1].order_key))
      return real_apply_all(loop, result, prefetch_future)

    def receive(loop, prefetch_future):
      try:
        return real_receive(loop, prefetch_future)
      except threaded_diloco._PeerRecoveryNeeded:  # pylint: disable=protected-access
        idx = loop.learner.learner_idx
        self.failures[idx].append(loop.ts.vector_ts.learner_step(idx))
        if idx in self._lagging_failures:
          mailbox = loop.learner.channel.to_learner[idx]
          self._test.assertTrue(mailbox.wait_for_key(self._lagging_failures.pop(idx) - 1, timeout=_TIMEOUT_SECONDS))
        raise

    def rejoin(learner):
      with self._lock:
        self._lives[learner.learner_idx] += 1
      real_rejoin(learner)

    def hand_over(coordinator, key, learner_id, timestamp, step, train_state, host_mesh):
      record = (key, learner_id, _state(timestamp, learner_id), step, _host_leaves(train_state))
      with self._lock:
        self.handed_over.append(record)
      real_hand_over(coordinator, key, learner_id, timestamp, step, train_state, host_mesh)

    def take(coordinator, key, learner_id, target_shardings, **kwargs):
      snapshot = real_take(coordinator, key, learner_id, target_shardings, **kwargs)
      record = (key, snapshot.step, _host_leaves(snapshot.train_state))
      with self._lock:
        self.taken.append(record)
      return snapshot

    def write(outputs, telemetry, learner_merged_tokens=None):
      self.telemetry.append((telemetry, learner_merged_tokens))  # Only the telemetry thread writes.
      real_write(outputs, telemetry, learner_merged_tokens)

    return (
        (simulator, "load_tape_jsonl", load),
        (ReplayConfig, "from_tape", from_tape),
        (ReplaySyncerPolicy, "select_next_quorum", select),
        (threaded_diloco._TrainLoop, "_apply_all", apply_all),  # pylint: disable=protected-access
        (threaded_diloco._TrainLoop, "_receive", receive),  # pylint: disable=protected-access
        (threaded_diloco.Learner, "_rejoin", rejoin),
        (PeerRecoveryCoordinator, "hand_over", hand_over),
        (PeerRecoveryCoordinator, "take_hand_over", take),
        (threaded_diloco.RunOutputs, "write_outer_step", write),
        (syncer_mesh, "tpu_devices_by_slice", lambda: {i: [device] for i, device in enumerate(devices)}),
        # On CPU every one-device mesh's "colocated CPUs" would be CPU:0, learner 0's device: give each learner its own.
        (threaded_diloco.colocated_python, "colocated_cpu_devices", lambda mesh: mesh),
    )

  def run(self, tape_path, *extra):
    with contextlib.ExitStack() as stack:
      for target, name, replacement in self._patches():
        stack.enter_context(mock.patch.object(target, name, replacement))
      train_main(_argv(self._test.output_dir, tape_path, *extra))
    return self


class ReplayEndToEndTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.result = _simulate()
    cls.tape_dir = tempfile.mkdtemp()
    cls.tape_path = _save(cls.result, cls.tape_dir)

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tape_dir, ignore_errors=True)
    super().tearDownClass()

  def setUp(self):
    super().setUp()
    if jax.device_count() < _K + 1:
      self.skipTest(f"Needs {_K + 1} devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    self.output_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.output_dir, ignore_errors=True)

  def test_tape_has_partial_quorums_a_straggler_and_a_dropout_with_a_rejoin(self):
    tape = self.result.tape
    self.assertEqual({len(r["participants"]) for r in tape}, {1, 2, 3})
    self.assertLess(self.result.learner_steps[2], self.result.learner_steps[0])  # The straggler.
    _, failures, rejoins = _tape_events(tape)
    self.assertEqual((dict(failures), {i: len(r) for i, r in rejoins.items()}), ({1: [failures[1][0]]}, {1: 1}))
    self.assertGreater(len(set(tuple(r["weights"]) for r in tape)), 3)  # Merge weights that change.

  def test_threaded_trainer_replays_the_tape_exactly(self):
    tape = self.result.tape
    applies, failures, rejoins = _tape_events(tape)
    # Learner 1 goes offline only once the update after its donor state is in its mailbox, which it needs once rejoined.
    donor_applied = rejoins[1][0][1][1]
    run = _ReplayRun(self, lagging_failures={1: donor_applied + 1}).run(self.tape_path)
    # Parsed once, before any thread started, and shared by the syncer and every learner.
    self.assertEqual((run.loads, run.parses), (1, 1))
    # Every outer step merged the recorded learners' recorded steps, on the recorded fragment, with the recorded weights.
    self.assertLen(run.decisions, len(tape))
    for decision, record in zip(run.decisions, tape):
      self.assertEqual(sorted(decision.participating_envelopes), record["participants"])
      merged = {i: e.order_key for i, e in decision.participating_envelopes.items()}
      self.assertEqual(merged, {i: record["syncer_ts"]["vector_ts"]["vector"][i] for i in record["participants"]})
      self.assertEqual(decision.fragment_id, record["syncer_ts"]["fragment_id"])
      self.assertEqual(decision.weights.tolist(), record["weights"])
      self.assertEqual(decision.syncer_ts.to_dict(), record["syncer_ts"])
      self.assertEqual(decision.merged_tokens, record["merged_tokens"])
      self.assertEqual(decision.grace_wait_seconds, record["grace_wait_seconds"])
    # Learner 1 lost its state after the recorded step, and rejoined from the recorded donor state: its donor handed
    # over exactly that state, which it copied bit for bit, with the donor's step count.
    self.assertEqual(dict(run.failures), dict(failures))
    self.assertLen(run.handed_over, 1)
    self.assertLen(run.taken, 1)
    (key, donor, donor_state, donor_steps, donor_leaves), (taken_key, taken_steps, taken_leaves) = (
        run.handed_over[0],
        run.taken[0],
    )
    self.assertEqual((key.learner, donor, donor_state), (1, *rejoins[1][0]))
    self.assertEqual((taken_key, taken_steps), (key, donor_steps))
    self.assertTrue(all(a.tobytes() == b.tobytes() for a, b in zip(donor_leaves, taken_leaves)))
    # Every learner applied the recorded outer steps after the recorded steps, life by life, as far as it got before
    # the last outer step ended the replay.
    for i in range(_K):
      self.assertEqual(run.applies[i], applies[i][: len(run.applies[i])], i)
      self.assertGreaterEqual(len(run.applies[i]), len(applies[i]) - 1, i)
    # The telemetry of every outer step, with the tokens the real learners merged next to the tape's.
    self.assertEqual([t.syncer_step for t, _ in run.telemetry], list(range(len(tape))))
    for (telemetry, learner_tokens), decision in zip(run.telemetry, run.decisions):
      self.assertEqual(telemetry.merged_tokens, decision.merged_tokens)
      self.assertIsNotNone(telemetry.weighted_loss)
      tokens_per_step = 1 * 64  # One sequence per learner device, max_target_length=64.
      steps = sum(e.timestamp.fragment_steps[decision.fragment_id] for e in decision.participating_envelopes.values())
      self.assertEqual(learner_tokens, float(tokens_per_step * steps))


class SelectPolicyTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.tape_dir = tempfile.mkdtemp()

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tape_dir, ignore_errors=True)
    super().tearDownClass()

  def _config(self, tape_path, **overrides):
    """A replay of `tape_path` by K = 3 learners with P = 3, one step between sends and tau = 1."""
    replay = {
        "ici_diloco_parallelism": _K,
        "num_diloco_fragments": _P,
        "diloco_sync_period": _P,
        "num_communication_overlapping_steps": 1,
        "diloco_policy": "replay",
        "diloco_endpoint_mode": "pull",
        "diloco_replay_tape_path": tape_path,
    }
    return _config(**{**replay, **overrides})

  def test_replay_policy_shares_the_parsed_tape(self):
    result = _simulate()
    policy = threaded_diloco.select_policy(self._config(_save(result, self.tape_dir)))
    self.assertTrue(policy.replay and not policy.lockstep)
    self.assertLen(policy.cfg.decisions, len(result.tape))
    channel = threaded_diloco.InterThreadChannel(_K)
    sides = [policy.syncer(channel), *(policy.learner(i, channel) for i in range(_K))]
    self.assertTrue(all(side._cfg is policy.cfg for side in sides))  # pylint: disable=protected-access

  def test_rejects_a_tape_of_another_run(self):
    config = self._config(_save(_simulate(), self.tape_dir), num_communication_overlapping_steps=2)
    with self.assertRaisesRegex(ValueError, r"settings differ from the tape's.*'overlap_steps': \(1, 2\)"):
      threaded_diloco.select_policy(config)

  def test_rejects_a_tape_that_trains_on_part_of_a_batch(self):
    config = self._config(_save(_simulate(learner_token_fractions=(1.0, 0.5, 1.0)), self.tape_dir))
    with self.assertRaisesRegex(ValueError, r"learner 1 on token fractions \[0.5\] of its batch"):
      threaded_diloco.select_policy(config)
