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

"""Unit tests for the deterministic replay of simulator tapes through the Decoupled DiLoCo policy interfaces."""

import concurrent.futures
import copy
import dataclasses
import os
import tempfile
import threading
import time

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled import simulator
from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, SingleThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, WeightingMode
from maxtext.trainers.diloco.decoupled.replay_policy import ReplayConfig, ReplayLearnerPolicy, ReplaySyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP, VectorTimestamp
from tests.utils import diloco_policy_test_utils as harness

_K = 3
_P = 4
_TAU = 2
_POD = 8192
_HOUR = 3600.0
_TIMEOUT = 30.0  # Deadlock guard of the threaded replays.


def _quorum_policy(steps_between_syncs=1, overlap_steps=_TAU):
  """Minimum quorum 1, tokens^2 / steps weights; grace windows of 1 s to one 60 s step."""
  return MinimumReadyConfig(
      num_learners=_K,
      min_ready_learners=1,
      num_fragments=_P,
      steps_between_syncs=steps_between_syncs,
      overlap_steps=overlap_steps,
      weighting_mode=WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP,
      budget=ContinuationBudget(CompletionMode.SYNCER_STEPS, 10**9),
      min_grace_window_seconds=1.0,
      max_grace_window_seconds=60.0,
      grace_slack_fraction=0.4,
      ema_alpha=0.3,
  )


def _failure_result(**policy_overrides):
  """8 hours of one-minute steps with ~100 pod interruptions per pod-day: learners drop out and recover from peers."""
  cfg = simulator.SimulatorConfig(
      total_chips=6 * _POD,
      interruptions_per_pod_per_day=100.0,
      inner_step_seconds=60.0,
      outer_step_seconds=20.0,
      duration_seconds=8 * _HOUR,
      seed=7,
      learner_slowdowns=(1.0, 1.3, 1.0),
  )
  return simulator.simulate(cfg, _quorum_policy(**policy_overrides))


def _exact_token_result(dropout=False):
  """Stragglers on smaller batches (fractions 1, 1/2, 1/4), with full steps' tokens exact in binary floating point.

  A learner step processes `TOKENS_PER_STEP * token_fraction` tokens, as `harness.Learner` stamps them. With `dropout`,
  the slowest learner (2, 8 s per step) loses both its pods at 40.5 s and rejoins from a peer once they return 20 s
  later, and learner 0 loses one of its two pods from 70.25 s to 100.25 s, which halves its batch.
  """
  cfg = simulator.SimulatorConfig(
      total_chips=6 * _POD,
      interruptions_per_pod_per_day=0.0,
      elastic_reconfig_seconds=5.0,
      peer_recovery_seconds=3.0,
      outer_step_seconds=0.5,
      tokens_per_inner_step=_K * harness.TOKENS_PER_STEP,
      duration_seconds=150.0,
      learner_slowdowns=(1.0, 2.0, 8.0),
      learner_token_fractions=(1.0, 0.5, 0.25),
      outages=(simulator.PodOutage(4, 2, 40.5, 20.0), simulator.PodOutage(0, 1, 70.25, 30.0)) if dropout else (),
  )
  return simulator.simulate(cfg, _quorum_policy())


def _replay_config(header, tape, steps_between_syncs=1, overlap_steps=_TAU):
  return ReplayConfig.from_tape(header, tape, _K, _P, steps_between_syncs, overlap_steps)


def _tape_applies(tape):
  """Per learner, (life, learner step, newest outer step applied) of every recorded receive that applied."""
  applies, lives = [[] for _ in range(_K)], [0] * _K
  for record in tape:
    for event in record["learner_events"]:
      if event["kind"] == "apply":
        applies[event["learner"]].append((lives[event["learner"]], event["learner_step"], event["syncer_step"]))
      elif event["kind"] == "online":
        lives[event["learner"]] += 1
  return applies


class _SingleThreadReplay:
  """Drives a replay over a `SingleThreadChannel` as a trainer would, in a random interleaving of the learners.

  Follows the replay protocol: learner 0 posts a startup handshake, each step runs on the policy's token fraction, a
  donor hands over its timestamp whenever `donations_due` lists a recovery, and a learner that loses its state drops
  its sends, goes offline, and rejoins once its donor state is handed over. `lagging` (a learner, "syncer", or
  "rejoins") acts only when nobody else can, so the others run as far ahead of it as the tape lets them. Checks after
  every turn that no learner -> syncer mailbox holds more than `max_live_learner_messages` envelopes. Without
  `capture_donor_states`, donors never hand their states over.
  """

  def __init__(self, cfg, seed, lagging=None, capture_donor_states=True, checkpoint_period=None):
    self.cfg = cfg
    self.channel = SingleThreadChannel(_K)
    self.syncer = harness.Syncer(ReplaySyncerPolicy(cfg, self.channel), self.channel)
    self.learners = [
        harness.Learner(ReplayLearnerPolicy(i, cfg, self.channel), self.channel, _P, checkpoint_period=checkpoint_period)
        for i in range(_K)
    ]
    self._checkpoint_period = checkpoint_period
    self.channel.to_syncer[0].put(Envelope(0, INITIAL_STEP, self.learners[0].ts))  # As the trainer's learner 0 does.
    self.failed = [False] * _K
    self.applies = [[] for _ in range(_K)]
    self.handover = {}  # ScheduledRecovery -> the donor's timestamp captured for it.
    self.donations = 0
    self.max_buffered_updates = 0
    self.max_rejoin_lead = 0  # Most outer steps the syncer had decided past a rejoining learner's donor state.
    self._lives = [0] * _K
    self._rng = np.random.default_rng(seed)
    self._lagging = lagging
    self._stuck = False  # Nobody but the laggard could make progress in the last round.
    self._capture = capture_donor_states

  def _donate(self, i):
    learner = self.learners[i]
    due = learner.policy.donations_due(learner.ts) if self._capture else ()
    for recovery in due:
      self.handover[recovery] = learner.ts
      learner.policy.donation_complete(recovery)
    self.donations += len(due)
    return bool(due)

  def turn(self, i):
    """One learner iteration; returns whether it did anything."""
    learner = self.learners[i]
    if self.failed[i]:
      recovery = learner.policy.scheduled_recovery
      if recovery not in self.handover or (self._lagging == "rejoins" and not self._stuck):  # None: it never rejoins.
        return False
      self.max_rejoin_lead = max(self.max_rejoin_lead, len(self.syncer.decisions) - 1 - recovery.donor_state[1])
      learner.ts, learner.seen = learner.policy.rejoin(self.handover.pop(recovery))
      if self._checkpoint_period is not None:  # A new incarnation starts a new schedule.
        learner.schedule = policy_lib.LearnerCheckpointSchedule(self._checkpoint_period)
      self._lives[i], self.failed[i] = self._lives[i] + 1, False
      self.syncer.policy.mark_learner_online(i)
      self._donate(i)
      return True
    if learner.done:
      return False
    result = learner.policy.recv_syncer_updates(learner.ts, learner.seen)
    if result.needs_peer_recovery:
      self.channel.to_syncer[i].reset()
      self.syncer.policy.mark_learner_offline(i)
      self.failed[i] = True
      return True
    if result.updates_to_apply:
      self.applies[i].append((self._lives[i], learner.step, result.updates_to_apply[-1].order_key))
    learner.absorb(result)
    progress = self._donate(i) or bool(result.updates_to_apply)
    if result.may_start_next_step:
      learner.token_fraction = learner.policy.token_fraction(learner.step + 1)
      learner.run_step()
      self._donate(i)
      progress = True
    self.max_buffered_updates = max(self.max_buffered_updates, len(self.channel.to_learner[i].peek_all_since(-10)))
    live = harness.live_learner_messages(self.channel)
    if live > self.cfg.max_live_learner_messages:
      raise AssertionError(f"{live} live learner messages, above {self.cfg.max_live_learner_messages}.")
    return progress

  def _poll(self):
    num_decisions = len(self.syncer.decisions)
    self.syncer.poll(now=0.0)  # The time is irrelevant to a replay.
    return len(self.syncer.decisions) > num_decisions

  def run(self):
    """Replays the whole tape; raises AssertionError if nothing can make progress."""
    idle_rounds, rounds, max_rounds = 0, 0, 50 * len(self.cfg.decisions)  # Each learner steps about once per decision.
    min_turns = 0 if self._lagging is None else 1  # With a laggard, a round without progress means everyone is stuck.
    while not self.syncer.policy.is_complete(self.syncer.ts):
      progress = False
      for i in map(int, self._rng.permutation(_K)):  # Random turns each: the learners' relative speeds keep changing.
        for _ in range(0 if i == self._lagging else self._rng.integers(min_turns, 4)):
          progress |= self.turn(i)
      if self._rng.random() < 0.5 if self._lagging is None else self._lagging != "syncer":
        progress |= self._poll()
      if not progress and self._lagging == "rejoins":
        self._stuck = True
        for i in range(_K):
          progress |= self.turn(i)
        self._stuck = False
      elif not progress and self._lagging is not None:
        progress = self._poll() if self._lagging == "syncer" else self.turn(self._lagging)
      idle_rounds = 0 if progress else idle_rounds + 1
      rounds += 1
      if idle_rounds > 100 or rounds > max_rounds:
        raise AssertionError(f"The replay stalled or ran away after {len(self.syncer.decisions)} outer steps.")
    return self


def _merged_envelopes(decisions):
  """Per outer step, each participant's merged step and timestamp: everything its learner's history determines."""
  return [{i: (e.order_key, e.timestamp) for i, e in d.participating_envelopes.items()} for d in decisions]


def _run_threaded_replay(cfg, seed, max_pauses):
  """Replays over an `InterThreadChannel` per the replay protocol: a thread per learner, pausing up to `max_pauses[i]`
  seconds per step, and a syncer thread; donors hand their states over through a shared table."""
  channel = InterThreadChannel(_K)
  syncer = ReplaySyncerPolicy(cfg, channel)
  decisions = []
  handover, handed_over = {}, threading.Condition()

  def run_syncer():
    ts = policy_lib.initial_syncer_timestamp(_K)
    while not syncer.is_complete(ts):
      decision = syncer.select_next_quorum(ts, timeout=_TIMEOUT)
      if decision is None:
        raise TimeoutError(f"No outer step after {ts}.")
      syncer.release_consumed(decision)
      for j in range(_K):
        channel.to_learner[j].put(decision.envelope_for(j))
      ts = decision.syncer_ts
      decisions.append(decision)

  def donate(learner):
    for recovery in learner.policy.donations_due(learner.ts):
      with handed_over:
        handover[recovery] = learner.ts
        handed_over.notify_all()
      learner.policy.donation_complete(recovery)

  def rejoin(learner):
    recovery = learner.policy.scheduled_recovery
    deadline = time.monotonic() + _TIMEOUT
    with handed_over:
      while recovery not in handover:
        channel.raise_if_aborted()
        if time.monotonic() > deadline:
          raise TimeoutError(f"Learner {learner.id} got no state from learner {recovery.donor}.")
        handed_over.wait(0.01)
      donor_ts = handover.pop(recovery)
    learner.ts, learner.seen = learner.policy.rejoin(donor_ts)
    syncer.mark_learner_online(learner.id)
    donate(learner)

  def run_learner(i):
    rng = np.random.default_rng((seed, i))
    learner = harness.Learner(ReplayLearnerPolicy(i, cfg, channel), channel, _P)
    result = learner.policy.recv_syncer_updates(learner.ts, learner.seen)
    while True:
      if result.needs_peer_recovery:
        channel.to_syncer[i].reset()
        syncer.mark_learner_offline(i)
        if learner.policy.scheduled_recovery is None:  # It never rejoins: its waits block until training completes.
          result = learner.policy.wait_for_overlap_bound(learner.ts, learner.seen, timeout=_TIMEOUT)
          continue
        rejoin(learner)
        result = learner.policy.recv_syncer_updates(learner.ts, learner.seen)
        continue
      learner.absorb(result)
      donate(learner)
      if result.training_complete:
        return
      if result.may_start_next_step:
        time.sleep(rng.uniform(0.0, max_pauses[i]))
        learner.token_fraction = learner.policy.token_fraction(learner.step + 1)
        learner.run_step()
        donate(learner)
        result = learner.policy.recv_syncer_updates(learner.ts, learner.seen)
      else:
        result = learner.policy.wait_for_overlap_bound(learner.ts, learner.seen, timeout=_TIMEOUT)
        if not (result.updates_to_apply or result.may_start_next_step or result.training_complete):
          if not result.needs_peer_recovery:
            raise TimeoutError(f"Learner {i} got no update at step {learner.step}.")

  def guarded(fn, *args):
    try:
      fn(*args)
    except BaseException as e:
      channel.abort(e)
      raise

  with concurrent.futures.ThreadPoolExecutor(_K + 1) as pool:
    futures = [pool.submit(guarded, run_learner, i) for i in range(_K)] + [pool.submit(guarded, run_syncer)]
    for future in futures:
      future.result()
  return decisions


class ZeroJaxPurityTest(absltest.TestCase):

  def test_module_imports_without_jax(self):
    harness.assert_imports_without_jax(self, ["replay_policy"])

  def test_source_has_no_jax_import_or_sleep(self):
    harness.assert_source_has_no_jax_import_or_sleep(self, "replay_policy")


class DeterminismTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.result = _failure_result()
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "tape.jsonl")
      simulator.save_tape_jsonl(cls.result.tape_header, cls.result.tape, path)
      cls.header, cls.tape = simulator.load_tape_jsonl(path)
    cls.cfg = _replay_config(cls.header, cls.tape)

  def test_tape_exercises_failures_partial_quorums_and_catch_up(self):
    self.assertGreaterEqual(self.result.peer_recoveries, 10)
    self.assertIsNone(self.result.all_learners_lost_at)
    self.assertLess(self.result.mean_quorum_ratio, 0.9)
    self.assertGreater(self.result.max_updates_applied_at_once, 1)
    donors = {e["donor"] for r in self.tape for e in r["learner_events"] if e["kind"] == "online"}
    self.assertLen(donors, _K)
    self.assertEqual((self.header, self.tape), (self.result.tape_header, list(self.result.tape)))

  def test_replay_decides_what_the_tape_recorded(self):
    replay = _SingleThreadReplay(self.cfg, seed=0).run()
    decisions = replay.syncer.decisions
    self.assertLen(decisions, len(self.tape))
    for decision, record in zip(decisions, self.tape):
      self.assertEqual(decision.syncer_ts.to_dict(), record["syncer_ts"])
      self.assertEqual(decision.fragment_id, record["syncer_ts"]["fragment_id"])
      self.assertEqual(sorted(decision.participating_envelopes), record["participants"])
      self.assertEqual([float(w) for w in decision.weights], record["weights"])
      self.assertEqual(
          (decision.merged_tokens, decision.grace_wait_seconds), (record["merged_tokens"], record["grace_wait_seconds"])
      )
      merged_steps = {i: e.order_key for i, e in decision.participating_envelopes.items()}
      self.assertEqual(merged_steps, {i: record["syncer_ts"]["vector_ts"]["vector"][i] for i in record["participants"]})
    # Every learner applied the recorded outer steps after the recorded steps, life by life, as far as it got before
    # the last outer step ended the replay.
    for i, (replayed, recorded) in enumerate(zip(replay.applies, _tape_applies(self.tape))):
      self.assertEqual(replayed, recorded[: len(replayed)], i)
      self.assertGreaterEqual(len(replayed), len(recorded) - 1, i)
    self.assertEqual(replay.donations, self.result.peer_recoveries)  # Every recovery's donor handed its state over.
    # The syncer keeps a learner's updates until it is done with them, but not many more than one sync cycle.
    self.assertLessEqual(replay.max_buffered_updates, 3 * _P)

  def test_two_replays_in_different_interleavings_are_identical(self):
    first = _SingleThreadReplay(self.cfg, seed=1).run()
    second = _SingleThreadReplay(self.cfg, seed=2).run()
    self.assertEqual(_merged_envelopes(first.syncer.decisions), _merged_envelopes(second.syncer.decisions))
    self.assertEqual([d.syncer_ts for d in first.syncer.decisions], [d.syncer_ts for d in second.syncer.decisions])

  def test_replay_does_not_depend_on_who_lags_behind(self):
    # A lagging learner reaches its recorded losses of state long after the syncer could merge other learners' later
    # steps, and a lagging donor its donor states long after the recipient could rejoin; a lagging syncer merges long
    # after learners could have dropped envelopes it still has to merge.
    reference = _merged_envelopes(_SingleThreadReplay(self.cfg, seed=6).run().syncer.decisions)
    for lagging in (*range(_K), "syncer"):
      replay = _SingleThreadReplay(self.cfg, seed=7, lagging=lagging).run()
      self.assertEqual(_merged_envelopes(replay.syncer.decisions), reference, lagging)

  def test_threaded_replay_with_failures_and_a_lagging_learner_reproduces_the_tape(self):
    decisions = _run_threaded_replay(self.cfg, seed=8, max_pauses=(0.0001, 0.0001, 0.003))
    self.assertEqual([d.syncer_ts.to_dict() for d in decisions], [r["syncer_ts"] for r in self.tape])
    self.assertEqual(
        _merged_envelopes(decisions), _merged_envelopes(_SingleThreadReplay(self.cfg, 9).run().syncer.decisions)
    )


def _token_weights(decision):
  """tokens^2 / steps from the participants' replayed envelopes, as `SyncerPolicyBase._decide` weighs them."""
  weights = np.zeros(_K, dtype=np.float32)
  for i, envelope in decision.participating_envelopes.items():
    tokens, steps = (
        envelope.timestamp.fragment_tokens[decision.fragment_id],
        envelope.timestamp.fragment_steps[decision.fragment_id],
    )
    weights[i] = tokens * tokens / steps if tokens > 0 else 0.0
  return weights


class TokenCountersTest(parameterized.TestCase):
  """Replayed learners that scale their tokens by `token_fraction` carry the simulated token counters on their
  envelopes: the recorded weights, and the token totals of the recorded syncer timestamps."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.results = {dropout: _exact_token_result(dropout) for dropout in (False, True)}

  def _cfg(self, dropout):
    return _replay_config(self.results[dropout].tape_header, self.results[dropout].tape)

  def assert_matches_tape(self, decisions, tape):
    self.assertLen(decisions, len(tape))
    for decision, record in zip(decisions, tape):
      self.assertEqual(sorted(decision.participating_envelopes), record["participants"])
      self.assertEqual(decision.syncer_ts.to_dict(), record["syncer_ts"])
      # A step the simulator resumes at an arbitrary time accrues its tokens with rounding error.
      np.testing.assert_allclose(_token_weights(decision), record["weights"], rtol=1e-6)
      totals = [e.timestamp.total_tokens[i] for i, e in sorted(decision.participating_envelopes.items())]
      np.testing.assert_allclose(totals, [record["syncer_ts"]["total_tokens"][i] for i in record["participants"]])

  def test_tapes_have_partial_quorums_a_dropout_and_a_downsize(self):
    for dropout, result in self.results.items():
      self.assertEqual({len(r["participants"]) for r in result.tape}, {1, 2, 3})
      kinds = [e["kind"] for r in result.tape for e in r["learner_events"] if e["kind"] in ("offline", "online")]
      self.assertEqual(kinds, ["offline", "online"] if dropout else [])
    cfg = self._cfg(dropout=True)
    learner_0 = ReplayLearnerPolicy(0, cfg, SingleThreadChannel(_K))
    self.assertEqual([learner_0.token_fraction(k) for k in (68, 70, 93, 95)], [1.0, 0.5, 0.5, 1.0])
    self.assertEqual(ReplayLearnerPolicy(2, cfg, SingleThreadChannel(_K)).token_fraction(0), 0.25)

  @parameterized.parameters(False, True)
  def test_single_threaded_replay_reproduces_the_token_counters(self, dropout):
    replay = _SingleThreadReplay(self._cfg(dropout), seed=3).run()
    self.assert_matches_tape(replay.syncer.decisions, self.results[dropout].tape)

  def test_threaded_replay_with_random_learner_speeds_reproduces_the_tape(self):
    decisions = _run_threaded_replay(self._cfg(dropout=False), seed=4, max_pauses=(0.0005, 0.001, 0.002))
    self.assert_matches_tape(decisions, self.results[False].tape)

  def test_slow_learner_keeps_its_updates_while_it_waits_to_rejoin(self):
    # The slow learner rejoins as late as it can, so the syncer decides more than a sync cycle past its donor's state
    # meanwhile: the usual eviction (keep the last P outer steps) would drop updates it applies after rejoining.
    replay = _SingleThreadReplay(self._cfg(dropout=True), seed=5, lagging="rejoins").run()
    self.assertGreater(replay.max_rejoin_lead, _P)
    self.assert_matches_tape(replay.syncer.decisions, self.results[True].tape)


class SnapshotBoundTest(absltest.TestCase):

  def test_mailboxes_stay_within_the_bound_the_tape_needs(self):
    # Sends every 2 steps with tau = 4: the recorded policy holds up to 2 + tau // H = 4 envelopes per learner.
    result = _failure_result(steps_between_syncs=2, overlap_steps=4)
    cfg = _replay_config(result.tape_header, result.tape, steps_between_syncs=2, overlap_steps=4)
    self.assertLessEqual(cfg.max_live_learner_messages, 2 + 4 // 2)
    for lagging in (None, "syncer", 0):  # The replay checks the bound after every turn.
      _SingleThreadReplay(cfg, seed=10, lagging=lagging).run()


class ThrottleTest(absltest.TestCase):

  def test_learner_waits_at_its_first_recorded_apply_until_the_outer_step_arrives(self):
    result = _exact_token_result()
    cfg = _replay_config(result.tape_header, result.tape)
    channel = SingleThreadChannel(_K)
    learner = harness.Learner(ReplayLearnerPolicy(0, cfg, channel), channel, _P)
    for _ in range(50):  # No syncer runs, so the learner must stop where the tape first has it apply.
      learner.iterate()
    life = cfg.lives[0][0]
    self.assertEqual(learner.step, life.apply_steps[0])
    self.assertFalse(learner.policy.recv_syncer_updates(learner.ts, learner.seen).may_start_next_step)
    # The other learners run until they block too, and the outer steps they enable are delivered. Those up to learner
    # 0's first apply only merge sends it made before it.
    syncer = harness.Syncer(ReplaySyncerPolicy(cfg, channel), channel)
    others = [harness.Learner(ReplayLearnerPolicy(i, cfg, channel), channel, _P) for i in (1, 2)]
    for _ in range(100):
      for other in others:
        other.iterate()
      syncer.poll(now=0.0)
    learner.iterate()
    self.assertEqual(learner.applied[-1][:2], (life.apply_steps[0], life.apply_syncer_steps[0]))


def _small_tape():
  result = _exact_token_result(dropout=True)
  return result.tape_header, [copy.deepcopy(r) for r in result.tape]


def _drop_record(tape, index):
  del tape[index]


def _set_fragment(tape, index):
  tape[index]["syncer_ts"]["fragment_id"] = (tape[index]["syncer_ts"]["fragment_id"] + 1) % _P


def _weight_outside_quorum(tape, index):
  record = next(r for r in tape[index:] if len(r["participants"]) < _K)
  record["weights"][next(i for i in range(_K) if i not in record["participants"])] = 1.0


def _add_event(event):
  def mutate(tape, index):
    tape[index]["learner_events"].append(event(tape, index))

  return mutate


def _edit_online_event(**changes):
  def mutate(tape, index):
    del index
    event = next(e for r in tape for e in r["learner_events"] if e["kind"] == "online")
    event.update({key: event[key] + delta for key, delta in changes.items()})

  return mutate


class InvalidTapeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("skipped_outer_step", _drop_record, "Tape record 3 is outer step 4"),
      ("wrong_fragment", _set_fragment, "expected outer step 3 of fragment 0"),
      ("weight_outside_quorum", _weight_outside_quorum, "0 outside"),
      ("unknown_event", _add_event(lambda t, n: {"kind": "pause", "learner": 0}), "Unknown learner event kind 'pause'"),
      (
          "apply_of_an_undecided_outer_step",
          _add_event(lambda t, n: {"kind": "apply", "learner": 0, "learner_step": 10**6, "syncer_step": n}),
          "undecided",
      ),
      (
          "token_fraction_above_one",
          _add_event(lambda t, n: {"kind": "tokens", "learner": 0, "learner_step": 10**6, "token_fraction": 1.5}),
          r"token fraction outside \(0, 1\]",
      ),
      (
          "rejoin_while_holding_state",
          _add_event(
              lambda t, n: {
                  "kind": "online",
                  "learner": 0,
                  "donor": 1,
                  "donor_rejoins": 0,
                  "donor_learner_step": 0,
                  "donor_syncer_step": 0,
                  "merged_syncer_step": 0,
              }
          ),
          "the learner holds state",
      ),
      (
          "merges_a_learner_that_lost_its_state",
          _add_event(lambda t, n: {"kind": "offline", "learner": t[n]["participants"][0], "learner_step": 10**6}),
          "which has lost its state",
      ),
      ("donor_in_another_life", _edit_online_event(donor_rejoins=1), "names another life of the donor"),
      ("donor_state_with_another_outer_step", _edit_online_event(donor_syncer_step=-1), "history does not reach"),
      ("donor_state_before_its_last_step", _edit_online_event(donor_learner_step=-10), "history does not reach"),
  )
  def test_rejects_a_tape_off_the_policy_contracts(self, mutate, regex):
    header, tape = _small_tape()
    mutate(tape, 3)
    with self.assertRaisesRegex(ValueError, regex):
      _replay_config(header, tape)

  @parameterized.named_parameters(
      ("other_version", {"version": 2}, "Unsupported tape version 2"),
      ("policy_steps", {"inner_steps_per_policy_step": 10}, "simulate it with inner_steps_per_policy_step=1"),
      ("other_learner_count", {"num_learners": _K + 1}, r"'num_learners': \(4, 3\)"),
      ("other_fragment_count", {"num_fragments": _P + 1}, r"'num_fragments': \(5, 4\)"),
      ("other_send_spacing", {"steps_between_syncs": 2}, r"'steps_between_syncs': \(2, 1\)"),
      ("other_overlap", {"overlap_steps": 4}, r"'overlap_steps': \(4, 2\)"),
      ("fraction_per_learner_missing", {"token_fractions": [1.0]}, "a token fraction in"),
  )
  def test_rejects_a_header_of_another_version_or_run(self, changes, regex):
    header, tape = _small_tape()
    with self.assertRaisesRegex(ValueError, regex):
      _replay_config({**header, **changes}, tape)

  def test_rejects_a_tape_without_header(self):
    _, tape = _small_tape()
    with self.assertRaisesRegex(ValueError, "Unsupported tape version: no header line"):
      _replay_config(tape[0], tape[1:])

  def test_rejects_a_donor_that_goes_back_to_an_earlier_step_after_its_state_is_copied(self):
    # With a send every 2 steps a donor can be copied after a step the tape recorded nothing about yet; its next event
    # must still come after that step.
    result = _failure_result(steps_between_syncs=2, overlap_steps=4)
    tape = copy.deepcopy(list(result.tape))

    def recorded_steps(n, k, donor):  # The donor's steps the tape shows before event k of record n.
      merged = [r["syncer_ts"]["vector_ts"]["vector"][donor] for r in tape[:n] if donor in r["participants"]]
      events = [e for r in tape[:n] for e in r["learner_events"]] + tape[n]["learner_events"][:k]
      return merged + [e["learner_step"] for e in events if e["learner"] == donor]

    n, k, online = next(
        (n, k, e)
        for n, r in enumerate(tape)
        for k, e in enumerate(r["learner_events"])
        if e["kind"] == "online" and max(recorded_steps(n, k, e["donor"])) < e["donor_learner_step"]
    )
    back = {"kind": "tokens", "learner": online["donor"], "learner_step": online["donor_learner_step"] - 1}
    tape[n]["learner_events"].insert(k + 1, {**back, "token_fraction": 1.0})
    with self.assertRaisesRegex(ValueError, "was at a later step"):
      _replay_config(result.tape_header, tape, steps_between_syncs=2, overlap_steps=4)

  def test_rejects_an_empty_tape(self):
    header, _ = _small_tape()
    with self.assertRaisesRegex(ValueError, "no outer step"):
      _replay_config(header, [])


class DivergenceTest(absltest.TestCase):
  """A run that cannot follow the tape fails at once instead of deciding something else or hanging."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    result = _failure_result()
    cls.cfg = _replay_config(result.tape_header, result.tape)

  def _envelope(self, learner_id, learner_step):
    """Learner `learner_id`'s envelope of `learner_step`, sent without having applied any outer step."""
    ts = policy_lib.initial_learner_timestamp(_K, learner_id, _P)
    for _ in range(learner_step + 1):
      ts = policy_lib.after_learner_step(ts, learner_id, harness.TOKENS_PER_STEP)
    return policy_lib.learner_envelope(learner_id, ts)

  def test_syncer_rejects_a_learner_that_skipped_the_recorded_send(self):
    channel = SingleThreadChannel(_K)
    syncer = ReplaySyncerPolicy(self.cfg, channel)
    learner_id, learner_step = next(iter(self.cfg.decisions[0].learner_steps.items()))
    channel.to_syncer[learner_id].put(self._envelope(learner_id, learner_step + 1))
    with self.assertRaisesRegex(ValueError, f"merges step {learner_step} of learner {learner_id}, sent with"):
      syncer.try_form_quorum(policy_lib.initial_syncer_timestamp(_K), now=0.0)

  def test_syncer_rejects_an_envelope_sent_from_another_outer_step(self):
    step, learner_id = next(
        (n, min(d.learner_steps))
        for n, d in enumerate(self.cfg.decisions)
        if d.learner_applied[min(d.learner_steps)] >= 0
    )
    channel = SingleThreadChannel(_K)
    syncer = ReplaySyncerPolicy(self.cfg, channel)
    channel.to_syncer[learner_id].put(self._envelope(learner_id, self.cfg.decisions[step].learner_steps[learner_id]))
    with self.assertRaisesRegex(ValueError, r"its next envelope is of \(step, applied\) \(\d+, -1\)"):
      syncer.try_form_quorum(self.cfg.decisions[step - 1].syncer_ts, now=0.0)

  def test_syncer_rejects_a_learner_that_lost_its_state_more_often_than_the_tape(self):
    channel = SingleThreadChannel(_K)
    syncer = ReplaySyncerPolicy(self.cfg, channel)
    syncer.mark_learner_offline(min(self.cfg.decisions[0].learner_steps))
    with self.assertRaisesRegex(ValueError, "lost its state more often than the tape has before outer step 0"):
      syncer.try_form_quorum(policy_lib.initial_syncer_timestamp(_K), now=0.0)

  def test_learner_rejects_running_past_a_recorded_apply(self):
    channel = SingleThreadChannel(_K)
    policy = ReplayLearnerPolicy(0, self.cfg, channel)
    ts = self._envelope(0, self.cfg.lives[0][0].apply_steps[0] + 1).timestamp  # One step past it.
    with self.assertRaisesRegex(ValueError, r"without outer step \d+, which the tape applies after its step"):
      policy.recv_syncer_updates(ts, INITIAL_STEP)

  def test_learner_rejects_a_catch_up_batch_after_another_step(self):
    # The learner applied the recorded outer step `before` and runs up to its next recorded receive, but its mailbox
    # lost the updates right after `before`, so the base class falls back to applying the newest P, up to a recorded
    # outer step: one the tape applies after a later step.
    life = self.cfg.lives[0][0]
    applies = list(zip(life.apply_steps, life.apply_syncer_steps))
    j, (_, target) = next(
        (j, applies[m])
        for j in range(1, len(applies))
        for m in range(j, len(applies))
        if applies[m][1] >= applies[j - 1][1] + _P + 1
    )
    step, before = applies[j][0] - 1, applies[j - 1][1]
    channel = SingleThreadChannel(_K)
    for key in range(before + 1, target + 1):
      channel.to_learner[0].put(Envelope(_K, key, self.cfg.decisions[key].syncer_ts))
    channel.to_learner[0].advance_watermark(target - _P + 1)
    ts = self._envelope(0, step).timestamp
    ts = dataclasses.replace(ts, vector_ts=VectorTimestamp((*ts.vector_ts.vector[:-1], before)))
    with self.assertRaisesRegex(ValueError, f"applied outer steps up to {target} after its step {step}, which"):
      ReplayLearnerPolicy(0, self.cfg, channel).recv_syncer_updates(ts, INITIAL_STEP)

  def test_learner_rejects_a_cleared_mailbox(self):
    channel = SingleThreadChannel(_K)
    policy = ReplayLearnerPolicy(0, self.cfg, channel)
    channel.to_learner[0].put(Envelope(_K, 0, self.cfg.decisions[0].syncer_ts))
    channel.to_learner[0].put(Envelope(_K, 1, self.cfg.decisions[1].syncer_ts))
    channel.reset_participant(0)  # A real failure's reset drops updates the replayed learner still needs.
    channel.to_learner[0].put(Envelope(_K, 2, self.cfg.decisions[2].syncer_ts))
    with self.assertRaisesRegex(ValueError, "must keep to_learner mailboxes"):
      policy.recv_syncer_updates(policy_lib.initial_learner_timestamp(_K, 0, _P), INITIAL_STEP)

  def test_rejoin_rejects_another_donor_state(self):
    replay = _SingleThreadReplay(self.cfg, seed=5)
    while not any(replay.failed):  # Run until the first recorded loss of state.
      for i in range(_K):
        replay.turn(i)
      replay.syncer.poll(now=0.0)
    policy = replay.learners[replay.failed.index(True)].policy
    donor_ts = policy_lib.initial_learner_timestamp(_K, policy.scheduled_recovery.donor, _P)
    with self.assertRaisesRegex(ValueError, "must rejoin from"):
      policy.rejoin(donor_ts)


class CheckpointContractTest(absltest.TestCase):
  """The replay policies keep the coordinated-checkpoint contracts the other policies keep, but cannot restore."""

  def test_receive_results_carry_the_state_after_every_applied_update(self):
    result = _exact_token_result(dropout=True)
    replay = _SingleThreadReplay(_replay_config(result.tape_header, result.tape), seed=13, checkpoint_period=2).run()
    for learner in replay.learners:
      self.assertTrue(learner.checkpoints, learner.id)
      for step, checkpoint in learner.checkpoints.items():
        # Saved as of its snapshot step, or before the receive that would have crossed it.
        self.assertLessEqual(checkpoint.save.state.timestamp.vector_ts.syncer_step, step)
    # The result of a learner that waits for the end of the replay has no update and keeps the learner's state.
    learner = replay.learners[0]
    done = learner.policy.recv_syncer_updates(learner.ts, learner.seen)
    self.assertTrue(done.training_complete)
    self.assertEqual((done.updates_to_apply, done.states_after_updates), ((), ()))
    self.assertEqual(done.start_state, policy_lib.LearnerState(learner.ts, learner.seen))

  def test_quorum_decisions_carry_the_membership_epochs(self):
    result = _exact_token_result(dropout=True)
    replay = _SingleThreadReplay(_replay_config(result.tape_header, result.tape), seed=14).run()
    merged_epochs = set()
    for decision, recorded in zip(replay.syncer.decisions, replay.cfg.decisions):
      for i in decision.participating_envelopes:  # Each merged envelope was sent in the epoch its life had.
        self.assertEqual(decision.membership_epochs[i], recorded.failures_before[i])
        merged_epochs.add((i, decision.membership_epochs[i]))
    self.assertIn((2, 1), merged_epochs)  # Learner 2 rejoined and was merged again, in its second epoch.

  def test_syncer_rejects_a_restore(self):
    result = _exact_token_result()
    syncer = ReplaySyncerPolicy(_replay_config(result.tape_header, result.tape), SingleThreadChannel(_K))
    with self.assertRaisesRegex(ValueError, "cannot continue from a checkpoint"):
      syncer.restore(policy_lib.initial_syncer_timestamp(_K), {})


class FailureProtocolTest(absltest.TestCase):

  def test_donor_waits_at_the_donor_state_until_it_is_captured(self):
    result = _exact_token_result(dropout=True)
    cfg = _replay_config(result.tape_header, result.tape)
    recovery = cfg.lives[2][1].recovery
    replay = _SingleThreadReplay(cfg, seed=11, capture_donor_states=False)
    donor = replay.learners[recovery.donor]
    with self.assertRaisesRegex(AssertionError, "stalled"):
      replay.run()
    self.assertEqual((donor.step, max(donor.ts.vector_ts.syncer_step, INITIAL_STEP)), recovery.donor_state)
    self.assertEqual(donor.policy.donations_due(donor.ts), (recovery,))
    result = donor.policy.recv_syncer_updates(donor.ts, donor.seen)
    self.assertFalse(result.may_start_next_step or result.updates_to_apply)
    with self.assertRaisesRegex(ValueError, "no pending donation"):
      replay.learners[2].policy.donation_complete(recovery)

  def test_learner_that_never_rejoins_waits_for_the_end_of_training(self):
    # The tape ends before learner 2's recovery, so after its loss of state it has nothing left to do.
    result = _exact_token_result(dropout=True)
    online = next(n for n, r in enumerate(result.tape) if any(e["kind"] == "online" for e in r["learner_events"]))
    cfg = _replay_config(result.tape_header, result.tape[:online])
    replay = _SingleThreadReplay(cfg, seed=12)
    policy = replay.learners[2].policy
    while not replay.failed[2]:
      for i in range(_K):
        replay.turn(i)
      replay.syncer.poll(now=0.0)
    self.assertIsNone(policy.scheduled_recovery)
    waiting = policy.recv_syncer_updates(replay.learners[2].ts, replay.learners[2].seen)
    # Nothing to apply, no step, no recovery to run, not complete: a wait blocks instead of returning at once.
    self.assertEqual(
        (waiting.updates_to_apply, waiting.may_start_next_step, waiting.needs_peer_recovery, waiting.training_complete),
        ((), False, False, False),
    )
    replay.run()
    done = policy.recv_syncer_updates(replay.learners[2].ts, replay.learners[2].seen)
    self.assertEqual((done.needs_peer_recovery, done.training_complete), (False, True))


if __name__ == "__main__":
  absltest.main()
