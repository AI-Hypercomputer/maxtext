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

"""Test harness for the zero-JAX Decoupled DiLoCo policies: fake clocks, purity checks and trainer stand-ins.

`Learner` and `Syncer` do what a trainer does around the policies (timestamps, sends, applying updates, delivering
decisions, and optionally the coordinated snapshots), so tests can drive the production policies over a
`SingleThreadChannel` as the simulator will.
"""

import ast
import dataclasses
import os
import pathlib
import subprocess
import sys
import threading

import numpy as np

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.mailbox import Envelope
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP

DECOUPLED_DIR = pathlib.Path(policy_lib.__file__).parent
_SRC_ROOT = DECOUPLED_DIR.parents[3]  # decoupled -> diloco -> trainers -> maxtext -> src
TOKENS_PER_STEP = 1000.0
ANY_KEY = -10  # `peek_all_since(ANY_KEY)` returns every buffered envelope, a startup handshake included.


class VirtualClock:

  def __init__(self, now=0.0):
    self.now = now

  def __call__(self):
    return self.now


class SteppingClock:
  """Advances by `step` on every read, so timeouts measured with it expire without a thread advancing time."""

  def __init__(self, step):
    self._now = 0.0
    self._step = step
    self._lock = threading.Lock()

  def __call__(self):
    with self._lock:
      self._now += self._step
      return self._now


def assert_imports_without_jax(test, module_names):
  """Imports `maxtext.trainers.diloco.decoupled.<name>` modules in a fresh interpreter and checks JAX stays out."""
  imports = [f"import maxtext.trainers.diloco.decoupled.{name}" for name in module_names]
  check = ["leaked = sorted(m for m in sys.modules if m.split('.')[0] in ('jax', 'jaxlib'))", "assert not leaked, leaked"]
  result = subprocess.run(
      [sys.executable, "-c", "\n".join(["import sys", *imports, *check])],
      env={**os.environ, "PYTHONPATH": str(_SRC_ROOT)},
      capture_output=True,
      text=True,
      check=False,
      timeout=60,
  )
  test.assertEqual(result.returncode, 0, result.stderr)


def assert_source_has_no_jax_import_or_sleep(test, name):
  """Checks the AST of `decoupled/<name>.py` for JAX imports, dynamic imports and `sleep`."""
  tree = ast.parse((DECOUPLED_DIR / f"{name}.py").read_text(encoding="utf-8"))
  imported_roots = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      imported_roots.update(alias.name.split(".")[0] for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
      if node.module is not None:  # None for `from . import x`.
        imported_roots.add(node.module.split(".")[0])
      test.assertNotIn("sleep", [alias.name for alias in node.names])
    elif isinstance(node, ast.Attribute):
      test.assertNotEqual(node.attr, "sleep", f"{name}.py:{node.lineno} accesses .sleep")
    elif isinstance(node, ast.Name):
      test.assertNotEqual(node.id, "__import__", f"{name}.py:{node.lineno} uses __import__")
  test.assertIn("dataclasses", imported_roots)  # The walk really saw the module's imports.
  test.assertFalse(imported_roots & {"jax", "jaxlib", "importlib"}, imported_roots)


@dataclasses.dataclass(frozen=True)
class LearnerCheckpoint:
  """A learner's coordinated checkpoint: the save, its fragments, and how many updates and sends preceded it."""

  save: policy_lib.CheckpointSave
  fragments: tuple
  num_applied: int
  num_sent: int


class Learner:
  """What a trainer's learner does around its policy: timestamps, sends, and applying fragments.

  Each fragment holds the payload of the last update that overwrote it (alpha = 0), so tests can compare a learner's
  parameters with a reference that applied every update. With a `checkpoint_period`, it saves its coordinated
  checkpoints (`checkpoints`, by snapshot step) as `policy.LearnerCheckpointSchedule` says.
  """

  def __init__(self, policy, channel, num_fragments, token_fraction=1.0, handshake=False, checkpoint_period=None):
    self.policy = policy
    self.channel = channel
    self.id = policy.learner_id
    self.ts = policy_lib.initial_learner_timestamp(channel.num_learners, self.id, num_fragments)
    self.seen = INITIAL_STEP
    self.token_fraction = token_fraction
    self.fragments = [None] * num_fragments  # Payload of the last update applied to each fragment (None: initial).
    self.sent = []  # Learner steps after which an envelope was sent.
    self.applied = []  # (learner step, syncer step, fragment id) per applied update.
    self.recoveries = 0
    self.done = False
    self.done_at_syncer_step = None
    self.schedule = None if checkpoint_period is None else policy_lib.LearnerCheckpointSchedule(checkpoint_period)
    self.checkpoints = {}  # Snapshot step -> LearnerCheckpoint.
    if handshake:
      channel.to_syncer[self.id].put(Envelope(self.id, INITIAL_STEP, self.ts))

  @classmethod
  def restored(cls, policy, channel, checkpoint, syncer_ts, outer_fragments, checkpoint_period, token_fraction=1.0):
    """A learner of a run restored from the snapshot at `syncer_ts`, from its `checkpoint` for that snapshot.

    `outer_fragments` are the outer parameters at the snapshot, which a checkpoint saved before a catch-up needs.
    """
    learner = cls(policy, channel, len(checkpoint.fragments), token_fraction, checkpoint_period=checkpoint_period)
    state, overwrite = policy_lib.restored_learner_state(checkpoint.save.state, learner.id, syncer_ts)
    learner.ts, learner.seen = state.timestamp, state.syncer_seen_learner_step
    learner.fragments = list(outer_fragments if overwrite else checkpoint.fragments)
    learner.schedule = policy_lib.LearnerCheckpointSchedule(checkpoint_period, checkpoint.save.last_sent_order_key)
    return learner

  @property
  def step(self):
    return self.ts.vector_ts.learner_step(self.id)

  def _apply(self, updates):
    for envelope in updates:
      self.applied.append((self.step, envelope.order_key, envelope.timestamp.fragment_id))
      self.fragments[envelope.timestamp.fragment_id] = envelope.payload

  def absorb(self, result):
    """Applies a receive result's updates, saving the checkpoints its schedule asks for in between."""
    applied = 0
    for save in () if self.schedule is None else self.schedule.saves(result):
      self._apply(result.updates_to_apply[applied : save.num_applied])
      applied = save.num_applied
      self.checkpoints[save.syncer_step] = LearnerCheckpoint(
          save, tuple(self.fragments), len(self.applied), len(self.sent)
      )
    self._apply(result.updates_to_apply[applied:])
    self.ts, self.seen = result.updated_ts, result.syncer_seen_learner_step
    if result.training_complete and not self.done:
      self.done, self.done_at_syncer_step = True, self.ts.vector_ts.syncer_step

  def run_step(self):
    self.ts = policy_lib.after_learner_step(self.ts, self.id, TOKENS_PER_STEP * self.token_fraction)
    if self.policy.should_send_after_step(self.step):
      envelope = policy_lib.learner_envelope(self.id, self.ts)
      self.channel.to_syncer[self.id].put(envelope)
      self.sent.append(self.step)
      if self.schedule is not None:
        self.schedule.record_send(envelope)

  def iterate(self):
    """One event-loop turn: receive and apply, then run a step if allowed. Returns the receive result."""
    result = self.policy.recv_syncer_updates(self.ts, self.seen)
    if result.needs_peer_recovery:
      self.recoveries += 1
      return result
    self.absorb(result)
    if result.may_start_next_step:
      self.run_step()
    return result


class Syncer:
  """What a trainer's syncer does around its policy: keep the syncer clock, release, deliver, poll again.

  Each outer step's payload is a fresh random array (a stand-in for the merged fragment), or `payload_fn(decision)`,
  logged with its fragment. With a snapshot `manager`, every decision is reported to it, and `snapshots` collects the
  snapshots it completes.
  """

  def __init__(self, policy, channel, release_first=True, seed=0, manager=None, payload_fn=None):
    self.policy = policy
    self.channel = channel
    self.release_first = release_first
    self.ts = policy_lib.initial_syncer_timestamp(channel.num_learners)
    self.decisions = []
    self.log = []  # (syncer step, fragment id, payload) per delivered outer step.
    self.payloads = {}  # Syncer step -> payload.
    self.manager = manager
    self.snapshots = []
    self._payload_fn = payload_fn
    self._rng = np.random.default_rng(seed)

  def poll(self, now):
    """Fires every outer step that is ready at `now` (polling again right after each delivery, as a trainer would).

    Returns the last `QuorumWait`, or None once the budget is complete.
    """
    while not self.policy.is_complete(self.ts):
      result = self.decide(now, release=self.release_first)  # Released after the pull, before the delivery.
      if not isinstance(result, policy_lib.QuorumDecision):
        return result
      self.deliver(result)
      if not self.release_first:
        self.policy.release_consumed(result)
    return None

  def decide(self, now, release=True):
    """One `try_form_quorum` at `now`. A decision is logged, reported to the manager and (if `release`) released, and
    returned for the caller to `deliver`; otherwise the `QuorumWait` is returned."""
    result = self.policy.try_form_quorum(self.ts, now)
    if not isinstance(result, policy_lib.QuorumDecision):
      return result
    payload = self._rng.standard_normal(3) if self._payload_fn is None else self._payload_fn(result)
    self.log.append((result.syncer_step, result.fragment_id, payload))
    self.payloads[result.syncer_step] = payload
    if self.manager is not None:
      arrivals = result.participating_envelopes
      copies = {i: None for i in self.manager.copies_needed(arrivals)}
      self.snapshots += self.manager.record_quorum(result.syncer_step, result.fragment_id, arrivals, copies)
      if self.manager.is_checkpointable_step(result.syncer_step):
        self.snapshots += self.manager.start_snapshot(result.syncer_ts, None, None)
    if release:
      self.policy.release_consumed(result)
    self.ts = result.syncer_ts
    self.decisions.append(result)
    return result

  def deliver(self, decision):
    """Puts the result of `decision` in every learner's mailbox."""
    for learner_id in range(self.channel.num_learners):
      self.channel.to_learner[learner_id].put(decision.envelope_for(learner_id, self.payloads[decision.syncer_step]))

  def reference_fragments(self, num_fragments, up_to_syncer_step):
    """Fragments of a learner that applied every delivered update up to `up_to_syncer_step`, in order."""
    fragments = [None] * num_fragments
    for syncer_step, fragment_id, payload in self.log:
      if syncer_step <= up_to_syncer_step:
        fragments[fragment_id] = payload
    return fragments


def fragments_equal(a, b):
  return all(
      (x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y)) for x, y in zip(a, b)
  )


def live_learner_messages(channel):
  """Most envelopes buffered in any learner -> syncer mailbox right now."""
  return max(len(mailbox.peek_all_since(ANY_KEY)) for mailbox in channel.to_syncer)


def send_steps(channel, learner_id, num_steps, num_fragments, token_fraction=1.0, ts=None):
  """Sends `num_steps` consecutive learner steps from learner `learner_id`; returns its last timestamp."""
  ts = ts or policy_lib.initial_learner_timestamp(channel.num_learners, learner_id, num_fragments)
  for _ in range(num_steps):
    ts = policy_lib.after_learner_step(ts, learner_id, TOKENS_PER_STEP * token_fraction)
    channel.to_syncer[learner_id].put(policy_lib.learner_envelope(learner_id, ts))
  return ts


def threaded_schedule(steps, steps_between_syncs, period, tau):
  """The schedule of `threaded_diloco._TrainLoop._train`, in 0-based learner steps (completed count - 1).

  Returns (learner steps after which every learner sends, fragment per sync, (apply step, syncer step, fragment)).
  """
  sync_counts = [c for c in range(1, steps + 1) if c % steps_between_syncs == 0]
  sends = [c - 1 for c in sync_counts]
  fragments = [(c % period) // steps_between_syncs for c in sync_counts]
  applies = [
      (c - 1, (c - tau) // steps_between_syncs - 1, ((c - tau) % period) // steps_between_syncs)
      for c in range(1, steps + 1)
      if c - tau > 0 and (c - tau) % steps_between_syncs == 0
  ]
  return sends, fragments, applies
