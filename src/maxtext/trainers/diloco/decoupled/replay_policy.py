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

"""Deterministic replay of a `simulator` tape through the policy interfaces of the threaded trainer.

A tape (a `simulator.TapeHeader`, then one `simulator.TapeRecord` per outer step) records which learner steps each outer
step merged, with which weights, and what every learner did in between: after which of its steps it applied which outer
steps, how much of its batch each step trained on, when it lost its state and whose state it rejoined from.
`ReplaySyncerPolicy` fires each recorded outer step once its participants have sent the recorded steps, whatever the
time, and decides what the tape decided (participants, weights, fragment, `syncer_ts`). `ReplayLearnerPolicy` makes each
learner apply the recorded outer steps after the recorded steps, in the recorded batches, and holds it until they are
delivered, so no learner runs ahead of the tape. A few real learners replaying a tape of a large simulated cluster
therefore train on exactly its sequence of merges, without timing noise.

A replaying run must have the tape's K, P, steps between syncs and tau (`ReplayConfig.from_tape` checks them against the
header). The weights and syncer timestamps are the tape's, not computed from the learners' envelopes, so token counts
in a replay are in simulated units: `cumulative_syncer_tokens` counts the simulated cluster's tokens, and a trainer
should log the tokens its learners really merged alongside. To train on the recorded batches, a learner scales step
`k`'s batch (or at least its token count) by `ReplayLearnerPolicy.token_fraction(k)`. The replay ends after the last
recorded outer step.

A tape with failures needs the trainer to emulate them (M4 peer recovery):

1. Donor: after each receive, step and rejoin, `ReplayLearnerPolicy.donations_due` lists the recoveries whose donor
   state the learner is in. The policy holds the learner there (no step, no further update) until the trainer has
   captured that state (e.g. a copy of its parameters and optimizer state, with its timestamp) and called
   `donation_complete`.
2. Recipient: `recv_syncer_updates` reports `needs_peer_recovery` after the step at which the learner lost its state,
   once the syncer has pulled every envelope of it that the tape merges before. The trainer drops the learner's
   unmerged envelopes (`channel.to_syncer[i].reset()`), then calls `ReplaySyncerPolicy.mark_learner_offline(i)`. Unlike
   a real failure (`reset_participant`) it keeps `channel.to_learner[i]`: the learner applies those updates after it
   rejoins, and the replay syncer evicts a learner's updates only once it is done with them.
3. `scheduled_recovery` is the same `ScheduledRecovery` the donor completed. The trainer copies the captured state,
   adopts what `rejoin` returns for the donor's timestamp, then calls `ReplaySyncerPolicy.mark_learner_online(i)`. A
   learner the tape never rejoins has no scheduled recovery; it then gets nothing to do until training completes, like
   a blocked learner.

A replay always runs its tape from the start: `ReplaySyncerPolicy.restore` refuses a coordinated checkpoint, whose
syncer timestamp does not record where each learner is in its recorded lives and donations.

Stdlib and NumPy only (no JAX).
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import math

import numpy as np

from maxtext.trainers.diloco.decoupled.mailbox import Envelope, MailboxChannel
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, LearnerPolicyBase
from maxtext.trainers.diloco.decoupled.policy import LearnerRecvResult, LearnerState, QuorumDecision, QuorumWait
from maxtext.trainers.diloco.decoupled.policy import SyncerPolicyBase, ToLearnerT, ToSyncerT, completed_steps
from maxtext.trainers.diloco.decoupled.policy import fragment_for_syncer_step, initial_syncer_timestamp, rejoin_from_peer
from maxtext.trainers.diloco.decoupled.simulator import LearnerEvent, TapeHeader, TapeRecord, check_tape_version
from maxtext.trainers.diloco.decoupled.snapshot import ReplayItem
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP


def _state(timestamp: CompositeTimestamp, learner_id: int) -> tuple[int, int]:
  """(learner step, newest applied outer step, -1 for none) of a learner's timestamp."""
  return timestamp.vector_ts.learner_step(learner_id), max(timestamp.vector_ts.syncer_step, INITIAL_STEP)


@dataclasses.dataclass(frozen=True)
class ScheduledRecovery:
  """Life `life` of learner `learner` begins with a copy of learner `donor`'s state (`simulator.OnlineEvent`): after
  the donor's step `donor_learner_step`, with its outer steps up to `donor_syncer_step` applied, in its life
  `donor_rejoins`."""

  learner: int
  life: int
  donor: int
  donor_rejoins: int
  donor_learner_step: int
  donor_syncer_step: int
  merged_syncer_step: int  # Newest outer step decided when it rejoined (-1: none).

  @property
  def donor_state(self) -> tuple[int, int]:
    """The donor's (learner step, newest applied outer step, -1 for none), as `_state` reads it."""
    return self.donor_learner_step, max(self.donor_syncer_step, INITIAL_STEP)


@dataclasses.dataclass(frozen=True)
class LearnerLife:
  """A learner from the start of training or a rejoin until it loses its state or the tape ends.

  Attributes:
    recovery: How the life began; None at the start of training.
    first_step: Its clock entry when the life began (the rejoin step, or -1).
    start_applied: Newest outer step applied when the life began (-1: none).
    start_fraction: Token fraction of its steps until the first change.
    apply_steps: Per receive that applied outer steps, the learner step after which it did, in order.
    apply_syncer_steps: The newest outer step each of those receives applied (strictly increasing).
    fraction_steps: Learner steps from which its token fraction changes, in order.
    fractions: The token fraction from each of those steps on.
    donations: Recoveries of other learners from states of this life, in order.
    last_step: The last learner step it runs.
    fails: Whether it ends by losing its state after `last_step`.
    failure_gate: The last outer step before the failure that merged one of its envelopes (-1: none), which must be
      decided before its envelopes are dropped.
  """

  recovery: ScheduledRecovery | None
  first_step: int
  start_applied: int
  start_fraction: float
  apply_steps: tuple[int, ...]
  apply_syncer_steps: tuple[int, ...]
  fraction_steps: tuple[int, ...]
  fractions: tuple[float, ...]
  donations: tuple[ScheduledRecovery, ...]
  last_step: int
  fails: bool
  failure_gate: int

  @property
  def last_applied(self) -> int:
    return self.apply_syncer_steps[-1] if self.apply_syncer_steps else self.start_applied


@dataclasses.dataclass(frozen=True, eq=False)
class ReplayDecision:
  """A recorded outer step.

  Attributes:
    learner_steps: Per participant, the learner step of its merged envelope.
    learner_applied: Per participant, the newest outer step it had applied when it sent that envelope.
    weights: Read-only float32 merge weights, shape (K,).
    merged_tokens: As `QuorumDecision.merged_tokens`.
    syncer_ts: As `QuorumDecision.syncer_ts`.
    grace_wait_seconds: As `QuorumDecision.grace_wait_seconds`.
    failures_before: Per learner, its losses of state recorded before this outer step.
  """

  learner_steps: Mapping[int, int]
  learner_applied: Mapping[int, int]
  weights: np.ndarray
  merged_tokens: float
  syncer_ts: CompositeTimestamp
  grace_wait_seconds: float
  failures_before: tuple[int, ...]


@dataclasses.dataclass(frozen=True, eq=False)
class ReplayConfig:
  """A validated tape and the settings of the run that replays it; build it with `from_tape`.

  Attributes:
    num_learners: K.
    num_fragments: P.
    steps_between_syncs: Steps between a learner's sends; every merged learner step is a send step.
    overlap_steps: tau.
    max_live_learner_messages: Most learner -> syncer envelopes the replay leaves buffered in one mailbox at once
      (learner 0's startup handshake included): the size of a learner's M2 `HostSnapshotStore`.
    decisions: Per outer step.
    lives: Per learner, its lives in order.
  """

  num_learners: int
  num_fragments: int
  steps_between_syncs: int
  overlap_steps: int
  max_live_learner_messages: int
  decisions: tuple[ReplayDecision, ...]
  lives: tuple[tuple[LearnerLife, ...], ...]

  @classmethod
  def from_tape(
      cls,
      header: TapeHeader,
      tape: Iterable[TapeRecord],
      num_learners: int,
      num_fragments: int,
      steps_between_syncs: int,
      overlap_steps: int,
  ) -> ReplayConfig:
    """Validates a tape (e.g. from `simulator.load_tape_jsonl`) for a run with these settings.

    Raises:
      ValueError: if the tape is of another version, was simulated with other settings or with more than one inner
        step per policy step, is empty, or is not a history the policy contracts allow.
    """
    check_tape_version(header)
    if header["inner_steps_per_policy_step"] != 1:
      raise ValueError(
          f"The tape counts policy steps of {header['inner_steps_per_policy_step']} inner steps, which a trainer"
          " cannot replay; simulate it with inner_steps_per_policy_step=1."
      )
    run = {
        "num_learners": num_learners,
        "num_fragments": num_fragments,
        "steps_between_syncs": steps_between_syncs,
        "overlap_steps": overlap_steps,
    }
    mismatched = {key: (header[key], value) for key, value in run.items() if header[key] != value}
    if mismatched:
      raise ValueError(f"The run's settings differ from the tape's, as {{key: (tape, run)}}: {mismatched}.")
    fractions = header["token_fractions"]
    if len(fractions) != num_learners or not all(0 < f <= 1 for f in fractions):
      raise ValueError(f"The tape's header needs a token fraction in (0, 1] per learner: {fractions}.")
    parser = _TapeParser(num_learners, num_fragments, steps_between_syncs, fractions)
    for record in tape:
      parser.add(record)
    decisions, lives = parser.finish()
    max_live = _max_live_learner_messages(decisions, lives, steps_between_syncs)
    return cls(num_learners, num_fragments, steps_between_syncs, overlap_steps, max_live, decisions, lives)

  @property
  def budget(self) -> ContinuationBudget:
    """Training ends after the last recorded outer step."""
    return ContinuationBudget(CompletionMode.SYNCER_STEPS, len(self.decisions))


def _max_live_learner_messages(
    decisions: Sequence[ReplayDecision], lives: Sequence[Sequence[LearnerLife]], steps_between_syncs: int
) -> int:
  """Most envelopes one learner -> syncer mailbox holds at once during the replay.

  While a learner runs the steps after a receive that applied outer step A, every outer step up to A is decided, so its
  mailbox holds at most the sends from the step that A merged from it (kept until released) on; learner 0's startup
  handshake too until its first envelope is merged. A rejoined learner's mailbox starts empty.
  """
  most = 1
  for learner_id, learner_lives in enumerate(lives):
    for life in learner_lives:
      # The applied outer step after each step that changes it (the last receive after a step counts).
      applied_after = {life.first_step: life.start_applied, **dict(zip(life.apply_steps, life.apply_syncer_steps))}
      steps = sorted(applied_after)
      for step, until in zip(steps, steps[1:] + [life.last_step]):
        last_send = (until + 1) // steps_between_syncs * steps_between_syncs - 1
        applied = applied_after[step]
        seen = decisions[applied].syncer_ts.vector_ts.learner_step(learner_id) if applied >= 0 else INITIAL_STEP
        first = max(seen, 0 if life.recovery is None else life.first_step + 1)
        if last_send < first:
          continue
        live = (last_send + 1) // steps_between_syncs - first // steps_between_syncs
        handshake = learner_id == 0 and life.recovery is None and seen < 0
        most = max(most, live + handshake)
  return most


@dataclasses.dataclass
class _LifeBuilder:
  """A life being parsed; `build` freezes it."""

  recovery: ScheduledRecovery | None
  first_step: int
  start_applied: int
  start_fraction: float
  applied: int = dataclasses.field(init=False)  # Newest outer step applied.
  last_step: int = dataclasses.field(init=False)  # Newest learner step the tape shows it at.
  apply_steps: list[int] = dataclasses.field(default_factory=list)
  apply_syncer_steps: list[int] = dataclasses.field(default_factory=list)
  fraction_steps: list[int] = dataclasses.field(default_factory=list)
  fractions: list[float] = dataclasses.field(default_factory=list)
  donations: list[ScheduledRecovery] = dataclasses.field(default_factory=list)
  last_merged: int = INITIAL_STEP  # Newest outer step that merged one of its envelopes.

  def __post_init__(self):
    self.applied, self.last_step = self.start_applied, self.first_step

  def build(self, fails: bool) -> LearnerLife:
    return LearnerLife(
        recovery=self.recovery,
        first_step=self.first_step,
        start_applied=self.start_applied,
        start_fraction=self.start_fraction,
        apply_steps=tuple(self.apply_steps),
        apply_syncer_steps=tuple(self.apply_syncer_steps),
        fraction_steps=tuple(self.fraction_steps),
        fractions=tuple(self.fractions),
        donations=tuple(self.donations),
        last_step=self.last_step,
        fails=fails,
        failure_gate=self.last_merged,
    )


class _TapeParser:
  """Checks tape records in order against the policy contracts and collects each learner's lives."""

  def __init__(self, num_learners: int, num_fragments: int, steps_between_syncs: int, fractions: Sequence[float]):
    self._num_learners = num_learners
    self._num_fragments = num_fragments
    self._steps_between_syncs = steps_between_syncs
    self._fractions = [float(f) for f in fractions]  # Each learner's current token fraction, carried across lives.
    self._decisions: list[ReplayDecision] = []
    self._lives: list[list[LearnerLife]] = [[] for _ in range(num_learners)]
    self._current: list[_LifeBuilder | None] = [
        _LifeBuilder(None, INITIAL_STEP, INITIAL_STEP, f) for f in self._fractions
    ]  # None while a learner has lost its state.
    self._failures = [0] * num_learners
    self._prev_ts = initial_syncer_timestamp(num_learners)

  def add(self, record: TapeRecord) -> None:
    """Checks the next outer step's record, its learner events first (they happened before it)."""
    step, num_learners = len(self._decisions), self._num_learners
    ts = CompositeTimestamp.from_dict(record["syncer_ts"])
    if ts.vector_ts.num_learners != num_learners or len(ts.total_tokens) != num_learners:
      raise ValueError(f"Tape record {step} is not for {num_learners} learners: {ts}.")
    fragment = fragment_for_syncer_step(step, self._num_fragments)
    if (ts.vector_ts.syncer_step, ts.fragment_id) != (step, fragment):
      raise ValueError(
          f"Tape record {step} is outer step {ts.vector_ts.syncer_step} of fragment {ts.fragment_id}; expected outer"
          f" step {step} of fragment {fragment} (num_fragments={self._num_fragments})."
      )
    for event in record["learner_events"]:
      self._apply_event(event, step)
    participants = record["participants"]
    weights = np.array(record["weights"], dtype=np.float32)
    in_range = participants and 0 <= participants[0] <= participants[-1] < num_learners
    if not in_range or participants != sorted(set(participants)):
      raise ValueError(f"Outer step {step} needs sorted, distinct participants in [0, {num_learners}): {participants}.")
    outside = np.ones(num_learners, dtype=bool)
    outside[participants] = False
    valid = np.isfinite(weights) & (weights >= 0) & ~(outside & (weights != 0))
    if weights.shape != (num_learners,) or not np.all(valid):
      raise ValueError(f"Outer step {step} needs finite weights >= 0, 0 outside {participants}: {record['weights']}.")
    learner_steps, learner_applied = {}, {}
    for learner_id in range(num_learners):
      key, prev = ts.vector_ts.learner_step(learner_id), self._prev_ts.vector_ts.learner_step(learner_id)
      if outside[learner_id]:
        if key != prev:
          raise ValueError(f"Outer step {step} moves the clock entry of learner {learner_id}, which it does not merge.")
        continue
      life = self._current[learner_id]
      if life is None:
        raise ValueError(f"Outer step {step} merges learner {learner_id}, which has lost its state.")
      if key <= prev or (key + 1) % self._steps_between_syncs:
        raise ValueError(
            f"Outer step {step} merges step {key} of learner {learner_id}, which is not a send step after its last"
            f" merged step {prev} (steps_between_syncs={self._steps_between_syncs})."
        )
      life.last_merged, life.last_step = step, max(life.last_step, key)
      learner_steps[learner_id] = key
      index = bisect.bisect_left(life.apply_steps, key)  # The receives before it ran step `key`.
      learner_applied[learner_id] = life.apply_syncer_steps[index - 1] if index else life.start_applied
    weights.flags.writeable = False
    self._decisions.append(
        ReplayDecision(
            learner_steps=learner_steps,
            learner_applied=learner_applied,
            weights=weights,
            merged_tokens=float(record["merged_tokens"]),
            syncer_ts=ts,
            grace_wait_seconds=float(record["grace_wait_seconds"]),
            failures_before=tuple(self._failures),
        )
    )
    self._prev_ts = ts

  def _apply_event(self, event: LearnerEvent, step: int) -> None:
    """Advances the learner of `event`, which happened after outer step `step - 1` was decided."""
    learner_id, kind = event["learner"], event["kind"]
    if not 0 <= learner_id < self._num_learners:
      raise ValueError(f"Learner event {event} names a learner outside [0, {self._num_learners}).")
    life = self._current[learner_id]
    if kind == "online":
      self._rejoin(event, step)
      return
    if kind not in ("apply", "offline", "tokens"):
      raise ValueError(f"Unknown learner event kind {kind!r} before outer step {step}.")
    if life is None or event["learner_step"] < life.last_step:
      raise ValueError(f"{event} before outer step {step}: the learner has lost its state, or was at a later step.")
    life.last_step = event["learner_step"]
    if kind == "offline":
      self._lives[learner_id].append(life.build(fails=True))
      self._current[learner_id] = None
      self._failures[learner_id] += 1
    elif kind == "tokens":
      if not 0 < event["token_fraction"] <= 1:
        raise ValueError(f"{event} before outer step {step} has a token fraction outside (0, 1].")
      self._fractions[learner_id] = event["token_fraction"]
      life.fraction_steps.append(life.last_step)
      life.fractions.append(event["token_fraction"])
    elif not life.applied < event["syncer_step"] < step:
      raise ValueError(f"{event} before outer step {step} applies an outer step not after {life.applied} or undecided.")
    else:
      life.applied = event["syncer_step"]
      life.apply_steps.append(life.last_step)
      life.apply_syncer_steps.append(life.applied)

  def _rejoin(self, event: LearnerEvent, step: int) -> None:
    """Starts the learner's next life from a donor state, which must be one the donor's recorded history reaches."""
    learner_id, donor = event["learner"], event["donor"]
    if self._current[learner_id] is not None or not 0 <= donor < self._num_learners or self._current[donor] is None:
      raise ValueError(f"{event} before outer step {step}: the learner holds state, or the donor does not.")
    recovery = ScheduledRecovery(
        learner=learner_id,
        life=len(self._lives[learner_id]),
        donor=donor,
        donor_rejoins=event["donor_rejoins"],
        donor_learner_step=event["donor_learner_step"],
        donor_syncer_step=event["donor_syncer_step"],
        merged_syncer_step=event["merged_syncer_step"],
    )
    donor_life = self._current[donor]
    if recovery.donor_rejoins != len(self._lives[donor]) or not INITIAL_STEP <= recovery.merged_syncer_step < step:
      raise ValueError(f"{event} before outer step {step} names another life of the donor or an undecided step.")
    if recovery.donor_state[1] != donor_life.applied or recovery.donor_learner_step < donor_life.last_step:
      raise ValueError(
          f"{event} before outer step {step} names a donor state its history does not reach: it had applied outer"
          f" step {donor_life.applied} and was at step {donor_life.last_step}."
      )
    donor_life.last_step = recovery.donor_learner_step
    donor_life.donations.append(recovery)
    merged = recovery.merged_syncer_step
    merged_step = self._decisions[merged].syncer_ts.vector_ts.learner_step(learner_id) if merged >= 0 else INITIAL_STEP
    self._current[learner_id] = _LifeBuilder(
        recovery, max(INITIAL_STEP, merged_step), recovery.donor_state[1], self._fractions[learner_id]
    )

  def finish(self) -> tuple[tuple[ReplayDecision, ...], tuple[tuple[LearnerLife, ...], ...]]:
    if not self._decisions:
      raise ValueError("The tape has no outer step.")
    for lives, life in zip(self._lives, self._current):
      if life is not None:
        lives.append(life.build(fails=False))
    return tuple(self._decisions), tuple(tuple(lives) for lives in self._lives)


def _first_needed(lives: Sequence[LearnerLife], life: int) -> float:
  """The oldest outer step a learner applies in its life `life`: the one after its donor's (inf if no such life)."""
  return lives[life].recovery.donor_state[1] + 1 if life < len(lives) else math.inf


class ReplaySyncerPolicy(SyncerPolicyBase[ToSyncerT, ToLearnerT]):
  """Fires the tape's outer steps in order, each once its participants have sent the recorded steps.

  Updates for learner `i` are evicted only below both the usual bound (the last P outer steps stay) and the oldest one
  it may still apply: after the newest outer step any of its envelopes had applied, or its donor's after a rejoin; once
  an envelope shows it applied the last outer step of its life, or once it lost its state, the first one of its next
  life. A slow learner can then apply exactly the recorded outer steps however far the syncer runs ahead of it.
  """

  def __init__(self, cfg: ReplayConfig, channel: MailboxChannel[ToSyncerT, ToLearnerT]):
    super().__init__(cfg.num_learners, cfg.num_fragments, cfg.budget, channel)
    self._cfg = cfg
    self._failures = [0] * cfg.num_learners  # Guarded by `_lock`, like the offline set.
    self._rejoins = [0] * cfg.num_learners
    self._seen_applied = [INITIAL_STEP] * cfg.num_learners  # Syncer thread only.

  def mark_learner_offline(self, learner_id: int) -> None:
    """Records that learner `learner_id` lost its state; call it after resetting its `to_syncer` mailbox."""
    super().mark_learner_offline(learner_id)
    with self._lock:
      self._failures[learner_id] += 1
    self._channel.notify_syncer()  # The count changed after the base class's notification.

  def mark_learner_online(self, learner_id: int) -> None:
    super().mark_learner_online(learner_id)
    with self._lock:
      self._rejoins[learner_id] += 1
    self._channel.notify_syncer()

  def restore(self, syncer_ts: CompositeTimestamp, replays: Mapping[int, Sequence[ReplayItem[ToSyncerT]]]) -> None:
    """Not supported: a replay always starts from the beginning of its tape.

    Its position is more than a syncer timestamp: which lives, receives and donations of every learner are behind it,
    which a coordinated snapshot does not record.

    Raises:
      ValueError: always.
    """
    raise ValueError("A replay cannot continue from a checkpoint; it replays its tape from the start.")

  def _poll(self, syncer_ts: CompositeTimestamp, now: float) -> QuorumDecision[ToSyncerT] | QuorumWait:
    step = completed_steps(syncer_ts.vector_ts.syncer_step)
    decisions = self._cfg.decisions
    if syncer_ts != (decisions[step - 1].syncer_ts if step else initial_syncer_timestamp(self._num_learners)):
      raise ValueError(f"A replay continues from the tape's syncer timestamps; got {syncer_ts} for outer step {step}.")
    decision = decisions[step]
    with self._lock:
      failures, rejoins = tuple(self._failures), tuple(self._rejoins)
    chosen = {}
    for learner_id, learner_step in decision.learner_steps.items():
      if failures[learner_id] != decision.failures_before[learner_id]:
        if failures[learner_id] > decision.failures_before[learner_id]:
          raise ValueError(f"Learner {learner_id} lost its state more often than the tape has before outer step {step}.")
        return QuorumWait(deadline=None)  # Envelopes of its earlier life, with the same keys, may still be buffered.
      pending = self._channel.to_syncer[learner_id].peek_all_since(learner_step - 1)
      if not pending:
        return QuorumWait(deadline=None)
      state = _state(pending[0].timestamp, learner_id)
      if pending[0].order_key != learner_step or state != (learner_step, decision.learner_applied[learner_id]):
        raise ValueError(
            f"Outer step {step} of the tape merges step {learner_step} of learner {learner_id}, sent with outer step"
            f" {decision.learner_applied[learner_id]} applied; its next envelope is of (step, applied) {state}."
        )
      chosen[learner_id] = pending[0]
    # Unguarded (unlike `SyncerPolicyBase._decide`): a learner resets before it goes offline, and keys follow the tape.
    for learner_id, envelope in chosen.items():
      self._channel.to_syncer[learner_id].advance_watermark(envelope.order_key)  # Evicts its superseded envelopes.
    for learner_id in range(self._num_learners):
      keep_from = min(step - self._num_fragments + 1, self._oldest_needed(learner_id, failures, rejoins))
      if keep_from > 0:
        self._channel.to_learner[learner_id].advance_watermark(keep_from)
    return QuorumDecision(
        syncer_step=step,
        fragment_id=decision.syncer_ts.fragment_id,
        participating_envelopes=chosen,
        weights=decision.weights,
        merged_tokens=decision.merged_tokens,
        syncer_ts=decision.syncer_ts,
        grace_wait_seconds=decision.grace_wait_seconds,
        # Read after every mailbox peek above, as the other syncer policies do.
        membership_epochs=self.membership_epochs,
    )

  def _oldest_needed(self, learner_id: int, failures: Sequence[int], rejoins: Sequence[int]) -> float:
    """The oldest outer step learner `learner_id` may still apply (inf if it never will)."""
    lives, life = self._cfg.lives[learner_id], rejoins[learner_id]
    if failures[learner_id] > life:  # Waiting to rejoin.
      return _first_needed(lives, life + 1)
    # Every envelope's applied outer step is at most its sender's current one (a donor's after a rejoin is newer).
    latest = self._channel.to_syncer[learner_id].peek_latest()
    if latest is not None and latest.order_key >= 0:
      self._seen_applied[learner_id] = max(self._seen_applied[learner_id], latest.timestamp.vector_ts.syncer_step)
    if self._seen_applied[learner_id] >= lives[life].last_applied:  # Done with this life's updates.
      return _first_needed(lives, life + 1)
    return max(self._seen_applied[learner_id], lives[life].start_applied) + 1


class ReplayLearnerPolicy(LearnerPolicyBase[ToSyncerT, ToLearnerT]):
  """Sends every `steps_between_syncs` steps, applies the recorded outer steps after the recorded steps, holds at the
  states other learners recover from, and loses its state where the tape does (see the module docstring)."""

  def __init__(self, learner_id: int, cfg: ReplayConfig, channel: MailboxChannel[ToSyncerT, ToLearnerT]):
    super().__init__(learner_id, cfg.num_learners, cfg.num_fragments, cfg.budget, channel)
    self._cfg = cfg
    self._lives = cfg.lives[learner_id]
    self._life = 0
    self._failed = False
    self._donated: set[ScheduledRecovery] = set()

  def token_fraction(self, learner_step: int) -> float:
    """Share of a full batch its step `learner_step` (of the current life) trained on in the simulation."""
    life = self._lives[self._life]
    index = bisect.bisect_right(life.fraction_steps, learner_step)
    return life.fractions[index - 1] if index else life.start_fraction

  def donations_due(self, current_ts: CompositeTimestamp) -> tuple[ScheduledRecovery, ...]:
    """The recoveries whose donor state `current_ts` is in, which the trainer has not completed yet."""
    state = _state(current_ts, self.learner_id)
    return tuple(r for r in self._lives[self._life].donations if r.donor_state == state and r not in self._donated)

  def donation_complete(self, recovery: ScheduledRecovery) -> None:
    """Records that the trainer captured the learner's state for `recovery`, so the learner may move on.

    Raises:
      ValueError: if this life does not donate to `recovery`, or already did.
    """
    if recovery not in self._lives[self._life].donations or recovery in self._donated:
      raise ValueError(f"Learner {self.learner_id} has no pending donation {recovery} in its current life.")
    self._donated.add(recovery)

  def _holds(self, learner_step: int, applied: int) -> bool:
    return any(
        r.donor_state == (learner_step, applied) and r not in self._donated for r in self._lives[self._life].donations
    )

  @property
  def scheduled_recovery(self) -> ScheduledRecovery | None:
    """After a reported loss of state, the donor state to rejoin from; None while holding state or if it never rejoins."""
    if not self._failed or self._life + 1 == len(self._lives):
      return None
    return self._lives[self._life + 1].recovery

  def rejoin(self, donor_ts: CompositeTimestamp) -> tuple[CompositeTimestamp, int]:
    """The timestamp and `syncer_seen_learner_step` to adopt once the scheduled donor state is copied.

    Raises:
      ValueError: if no recovery is scheduled, or `donor_ts` is not the donor's timestamp at the scheduled state.
    """
    recovery = self.scheduled_recovery
    if recovery is None:
      raise ValueError(f"Learner {self.learner_id} has no recovery scheduled now.")
    if _state(donor_ts, recovery.donor) != recovery.donor_state:
      raise ValueError(
          f"Learner {self.learner_id} must rejoin from {recovery}, got a donor at (step, applied)"
          f" {_state(donor_ts, recovery.donor)}."
      )
    merged = recovery.merged_syncer_step
    merged_ts = self._cfg.decisions[merged].syncer_ts if merged >= 0 else initial_syncer_timestamp(self._cfg.num_learners)
    self._life, self._failed = self._life + 1, False
    return rejoin_from_peer(donor_ts, self.learner_id, merged_ts)

  def should_send_after_step(self, learner_step: int) -> bool:
    return (learner_step + 1) % self._cfg.steps_between_syncs == 0

  def _next_apply(self, learner_step: int, applied: int) -> tuple[int, int] | None:
    """(learner step, outer step) of the first recorded receive of this life after outer step `applied`, if any."""
    life = self._lives[self._life]
    index = bisect.bisect_right(life.apply_syncer_steps, applied)
    if index == len(life.apply_syncer_steps):
      return None
    if life.apply_steps[index] < learner_step:
      raise ValueError(
          f"Learner {self.learner_id} is at step {learner_step} without outer step {life.apply_syncer_steps[index]},"
          f" which the tape applies after its step {life.apply_steps[index]}."
      )
    return life.apply_steps[index], life.apply_syncer_steps[index]

  def _num_due(self, pending: Sequence[Envelope[ToLearnerT]], learner_step: int) -> int:
    applied = pending[0].order_key - 1
    due = self._next_apply(learner_step, applied)
    # The whole recorded batch at once, so that every state the learner passes through is one the simulation had.
    if due is None or due[0] != learner_step or pending[-1].order_key < due[1] or self._holds(learner_step, applied):
      return 0
    return due[1] - applied

  def _may_start(self, updated_ts: CompositeTimestamp, syncer_seen_learner_step: int) -> bool:
    learner_step, applied = _state(updated_ts, self.learner_id)
    due = self._next_apply(learner_step, applied)
    return (
        (due is None or due[0] > learner_step)
        and learner_step < self._lives[self._life].last_step
        and not self._holds(learner_step, applied)
    )

  def _training_complete(self, learner_step: int, latest_syncer_ts: CompositeTimestamp) -> bool:
    return self._budget.is_complete(latest_syncer_ts)

  def recv_syncer_updates(
      self, current_ts: CompositeTimestamp, syncer_seen_learner_step: int
  ) -> LearnerRecvResult[ToLearnerT]:
    """As `LearnerPolicyBase.recv_syncer_updates`; `needs_peer_recovery` marks the recorded losses of state.

    After a loss of state, it keeps reporting `needs_peer_recovery` until the learner rejoins; a learner that never
    rejoins gets nothing to do (a wait blocks) until `training_complete`.

    Raises:
      ValueError: if the learner diverged from the tape (e.g. its mailbox lost updates it has not applied, or it moved
        past a state another learner recovers from).
    """
    if self._failed or self._next_apply(*_state(current_ts, self.learner_id)) is None:
      # Nothing (more) to apply in this life, and the syncer may evict what follows: only see whether training is over.
      latest = self._channel.to_learner[self.learner_id].peek_latest()
      complete = latest is not None and self._budget.is_complete(latest.timestamp)
      result = LearnerRecvResult(
          updated_ts=current_ts,
          syncer_seen_learner_step=syncer_seen_learner_step,
          updates_to_apply=(),
          start_state=LearnerState(current_ts, syncer_seen_learner_step),
          states_after_updates=(),
          latest_syncer_key=max(current_ts.vector_ts.syncer_step, INITIAL_STEP) if latest is None else latest.order_key,
          may_start_next_step=not (complete or self._failed) and self._may_start(current_ts, syncer_seen_learner_step),
          needs_peer_recovery=self._failed and not complete and self.scheduled_recovery is not None,
          training_complete=complete,
      )
      if self._failed:
        return result
    else:
      result = super().recv_syncer_updates(current_ts, syncer_seen_learner_step)
    life = self._lives[self._life]
    learner_step, applied = _state(result.updated_ts, self.learner_id)
    index = bisect.bisect_left(life.apply_syncer_steps, applied)
    recorded = index < len(life.apply_syncer_steps) and (life.apply_steps[index], life.apply_syncer_steps[index]) == (
        learner_step,
        applied,
    )
    if result.needs_peer_recovery or (result.updates_to_apply and not recorded):
      raise ValueError(
          f"Learner {self.learner_id} applied outer steps up to {applied} after its step {learner_step}, which the tape"
          " does not (did its mailbox lose updates? a replay must keep to_learner mailboxes, see the module docstring)."
      )
    for recovery in life.donations:
      past = recovery.donor_state[0] < learner_step or recovery.donor_state[1] < applied
      if past and recovery not in self._donated:
        raise ValueError(f"Learner {self.learner_id} moved past the state of {recovery} before it was captured.")
    if (
        life.fails
        and learner_step == life.last_step
        and not (result.updates_to_apply or result.training_complete or self._holds(learner_step, applied))
        and self._next_apply(learner_step, applied) is None
        and result.latest_syncer_key >= life.failure_gate
    ):
      self._failed = True
      return dataclasses.replace(result, needs_peer_recovery=True)
    return result
