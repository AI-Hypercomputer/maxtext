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

"""Shared types, message contracts and base classes of the Decoupled DiLoCo coordination policies.

Stdlib and NumPy only (no JAX) and no `time.sleep`, so the virtual-time simulator can drive the production policies
over a `SingleThreadChannel` with metadata-only envelopes (`payload=None`).

A syncer policy decides when the outer syncer runs its next outer step, on which fragment, and with which learners
and weights (`QuorumDecision`). A learner policy decides after which steps a learner sends, which syncer updates it
applies, and whether it may run its next step (`LearnerRecvResult`). Both expose non-blocking entry points for an event
loop (`try_form_quorum`, `recv_syncer_updates`) and blocking ones for the threaded trainer (`select_next_quorum`,
`wait_for_overlap_bound`), which need an `InterThreadChannel` and measure time with its clock.

Message contract (each `order_key` repeats an entry of the message's vector clock):

* Learner -> syncer, at startup: one handshake with `order_key == INITIAL_STEP` and the learner's
  `initial_learner_timestamp`, carrying its initial parameters. `select_init_learner` seeds the outer state from the
  lowest-id learner whose handshake arrived; a handshake is never merged. The learner starts stepping once the syncer
  has seeded, from `startup_learner_timestamp`.
* Learner -> syncer, built by `learner_envelope`: after learner step `L` (the learner's own 0-based clock entry), if
  `should_send_after_step(L)`, one envelope with `order_key == L` whose timestamp is the learner's timestamp after
  that step (`after_learner_step`): per-fragment token counters and the learner's running token total as of step `L`,
  before it applies the updates it receives after that step. Keys below 0 are never merged.
* Syncer -> learner, built by `QuorumDecision.envelope_for`: after outer step `n`, one envelope per learner (all K,
  offline learners included) with `order_key == n` and `timestamp == decision.syncer_ts`. Entry `i` of that clock
  (and of its `total_tokens`) is learner `i`'s at its last merged envelope, which is how learner `i` learns how far
  the syncer has merged its work (`syncer_seen_learner_step`). A `Releasable` payload belongs to exactly one envelope.
* A learner's own clock entry only grows. A learner that recovers from a peer rejoins with `rejoin_timestamp`, so its
  new keys exceed every key the syncer merged from it before.

Outer steps count from 0 (a syncer clock entry of `INITIAL_STEP` means none yet), and outer step `n` syncs fragment
`(n + 1) % P`: the fragment order of the lockstep streaming schedule (`fragmenter.get_streaming_schedule`), whose first
sync is fragment 1. Any P consecutive outer steps therefore sync every fragment exactly once.

Coordinated checkpoints (`snapshot`):
* A learner applies each receive result's updates in the slices `LearnerCheckpointSchedule.saves` gives, saving each
  snapshot step S with its state as of S. A restored learner starts from `restored_learner_state`.
* `SyncerPolicyBase.restore` continues the syncer from a snapshot at S, merging each logged in-flight update in the
  quorum that consumed it. A snapshot whose syncer timestamp already completes the budget (`is_complete`) ends the
  restored run at once: no outer step follows it, so restored learners would wait for one until the transport timeout.
* `QuorumDecision.membership_epochs` lets the syncer report a peer recovery that it was not told of to the snapshot
  manager before it records the recovered learner's messages, and leave out the messages of incarnations that failed.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import functools
import math
import threading
from typing import Generic, Protocol, TypeVar

import numpy as np

from maxtext.trainers.diloco.decoupled.mailbox import Envelope, InterThreadChannel, MailboxChannel, WatermarkedMailbox
from maxtext.trainers.diloco.decoupled.snapshot import ReplayItem, learner_checkpoint_steps_crossed
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP, UNINITIALIZED_STEP
from maxtext.trainers.diloco.decoupled.timestamps import VectorTimestamp

ToSyncerT = TypeVar("ToSyncerT")  # Payload type of learner -> syncer envelopes.
ToLearnerT = TypeVar("ToLearnerT")  # Payload type of syncer -> learner envelopes.
PayloadT = TypeVar("PayloadT")
ResultT = TypeVar("ResultT")


class WeightingMode(enum.Enum):
  """Merge weight of a participating learner's fragment.

  With `c_tok` and `c_steps` the tokens and inner steps the learner processed since it last overwrote the fragment
  (`CompositeTimestamp.fragment_tokens` / `fragment_steps`):

  * `UNIFORM`: 1 (the unweighted mean of lockstep streaming DiLoCo).
  * `FRAGMENT_EFFECTIVE_TOKENS`: `c_tok`.
  * `FRAGMENT_TOKENS_SQUARED_PER_STEP`: `c_tok * c_tok / c_steps`, the "quantity times quality" weight of
    arXiv:2604.21428 §3.2. It is `c_tok` times the tokens per step, so it also favors learners whose batches were not
    shrunk (e.g. by elastic slice loss).

  A participating learner with `c_tok == 0` did no work on the fragment since it last received it, so its token
  weight is 0 and the outer step ignores its slot like a missing learner's; its envelope still counts as merged.
  """

  UNIFORM = "uniform"
  FRAGMENT_EFFECTIVE_TOKENS = "fragment_effective_tokens"
  FRAGMENT_TOKENS_SQUARED_PER_STEP = "fragment_tokens_squared_per_step"


class CompletionMode(enum.Enum):
  """What `ContinuationBudget` counts on the syncer's timestamp."""

  SYNCER_STEPS = "syncer_steps"  # Outer steps run (lockstep streaming DiLoCo).
  LEARNER_STEPS = "learner_steps"  # Learner steps merged, summed over learners (data-parallel equivalent steps * K).
  ISO_TOKENS = "iso_tokens"  # Tokens processed, summed over learners up to their last merged steps.


class PolicyConfig(Protocol):
  """Config fields the policy factories read (satisfied by `pyconfig.HyperParameters`)."""

  @property
  def steps(self) -> int:
    ...

  @property
  def num_diloco_replicas(self) -> int:
    ...

  @property
  def num_diloco_fragments(self) -> int:
    ...

  @property
  def num_communication_overlapping_steps(self) -> int:
    ...

  @property
  def diloco_min_ready_learners(self) -> int:
    ...

  @property
  def diloco_grace_window_min_seconds(self) -> float:
    ...

  @property
  def diloco_grace_window_max_seconds(self) -> float:
    ...

  @property
  def diloco_grace_slack_fraction(self) -> float:
    ...

  @property
  def diloco_policy_ema_alpha(self) -> float:
    ...

  @property
  def diloco_weighting_mode(self) -> str:
    ...

  @property
  def diloco_completion_mode(self) -> str:
    ...

  @property
  def diloco_target_tokens(self) -> float:
    ...


def completed_steps(clock_entry: int) -> int:
  """Steps done by a participant whose clock entry is `clock_entry` (`INITIAL_STEP` or lower: none)."""
  return max(clock_entry, INITIAL_STEP) + 1


def fragment_for_syncer_step(syncer_step: int, num_fragments: int) -> int:
  """Fragment synced by outer step `syncer_step`: the lockstep streaming order (see the module docstring)."""
  if syncer_step < 0:
    raise ValueError(f"syncer_step must be >= 0, got {syncer_step}.")
  return (syncer_step + 1) % num_fragments


@dataclasses.dataclass(frozen=True)
class ContinuationBudget:
  """When training ends, judged on a syncer timestamp.

  Learners stop only once a syncer timestamp they received completes the budget, never on their own step count: a
  fast learner that stopped early would stall checkpoint acks and the token accounting.

  Attributes:
    mode: What is counted.
    target: The count that completes training (>= 0; > 0 for `ISO_TOKENS`).
  """

  mode: CompletionMode
  target: float

  def __post_init__(self):
    if not (math.isfinite(self.target) and self.target >= 0):
      raise ValueError(f"target must be finite and >= 0, got {self.target}.")
    if self.mode is CompletionMode.ISO_TOKENS and self.target == 0:
      raise ValueError("ISO_TOKENS needs a target > 0.")

  def is_complete(self, syncer_ts: CompositeTimestamp) -> bool:
    if self.mode is CompletionMode.SYNCER_STEPS:
      # The syncer entry is the 0-based index of the last outer step, so after n outer steps it reads n - 1.
      count = completed_steps(syncer_ts.vector_ts.syncer_step)
    elif self.mode is CompletionMode.LEARNER_STEPS:
      count = sum(completed_steps(entry) for entry in syncer_ts.vector_ts.vector[:-1])
    else:
      count = syncer_ts.cumulative_syncer_tokens
    return count >= self.target


def initial_learner_timestamp(num_learners: int, learner_id: int, num_fragments: int) -> CompositeTimestamp:
  """A learner's timestamp before its first step: zero token counters for every fragment and learner."""
  return CompositeTimestamp(
      VectorTimestamp.initial_for_learner(num_learners, learner_id),
      fragment_tokens=(0.0,) * num_fragments,
      fragment_steps=(0,) * num_fragments,
      total_tokens=(0.0,) * num_learners,
  )


def initial_syncer_timestamp(num_learners: int) -> CompositeTimestamp:
  """The syncer's timestamp before its first outer step."""
  return CompositeTimestamp(VectorTimestamp.initial_for_syncer(num_learners), total_tokens=(0.0,) * num_learners)


def startup_learner_timestamp(num_learners: int, learner_id: int, num_fragments: int) -> CompositeTimestamp:
  """A learner's timestamp once the syncer has seeded the outer state at startup, before the learner's first step.

  Its syncer entry is `INITIAL_STEP` (the syncer's state before any outer step) rather than `UNINITIALIZED_STEP` (never
  heard from). A learner that starts after outer steps whose updates its mailbox already evicted then catches up from
  the newest P like a slow learner (`LearnerPolicyBase`): its inner optimizer state is a fresh one, as every learner of
  the run started with. A learner that never heard from the syncer, e.g. one restarted after losing its state,
  recovers from a peer instead.
  """
  timestamp = initial_learner_timestamp(num_learners, learner_id, num_fragments)
  return _merge_syncer_timestamp(timestamp, initial_syncer_timestamp(num_learners), learner_id)


def after_learner_step(timestamp: CompositeTimestamp, learner_id: int, tokens: float) -> CompositeTimestamp:
  """Learner `learner_id`'s timestamp after one more inner step that processed `tokens` tokens.

  Advances its own clock entry, every fragment's counters and its running token total. `tokens` is e.g. the step's
  global batch tokens times the learner's active fraction of slices.
  """
  totals = list(timestamp.total_tokens)
  totals[learner_id] += tokens
  return dataclasses.replace(
      timestamp,
      vector_ts=timestamp.vector_ts.increment(learner_id),
      fragment_tokens=tuple(t + tokens for t in timestamp.fragment_tokens),
      fragment_steps=tuple(s + 1 for s in timestamp.fragment_steps),
      total_tokens=tuple(totals),
  )


def rejoin_timestamp(timestamp: CompositeTimestamp, learner_id: int, syncer_ts: CompositeTimestamp) -> CompositeTimestamp:
  """Learner `learner_id`'s timestamp for rejoining after a recovery, given a syncer timestamp it has seen.

  Its own clock entry and token total continue from at least what the syncer last merged from it, so its next
  envelopes are fresh to the syncer and its totals never move backwards.
  """
  vector = list(timestamp.vector_ts.vector)
  vector[learner_id] = max(vector[learner_id], syncer_ts.vector_ts.learner_step(learner_id))
  totals = list(timestamp.total_tokens)
  totals[learner_id] = max(totals[learner_id], syncer_ts.total_tokens[learner_id])
  return dataclasses.replace(timestamp, vector_ts=VectorTimestamp(tuple(vector)), total_tokens=tuple(totals))


def rejoin_from_peer(
    donor_ts: CompositeTimestamp, learner_id: int, syncer_ts: CompositeTimestamp
) -> tuple[CompositeTimestamp, int]:
  """Timestamp and `syncer_seen_learner_step` of learner `learner_id` once it has copied a peer's state.

  It holds the donor's parameters, so it takes the donor's clock and token totals (its syncer entry says which outer
  steps they contain). Its unmerged work is lost, so its own entry and total restart from what the syncer merged from
  it (`rejoin_timestamp`), and its fragment counters from 0: the donor's work on them is the donor's to send.

  Args:
    donor_ts: The donor's timestamp when its state was copied.
    learner_id: The rejoining learner.
    syncer_ts: The latest syncer timestamp the rejoining learner has seen.

  Returns:
    The timestamp, and the step its overlap bound counts from: the last one the syncer merged from it. With
    `INITIAL_STEP` instead it would wait for the next outer step to say so, which never comes if the quorum waits for it.
  """
  vector, totals = list(donor_ts.vector_ts.vector), list(donor_ts.total_tokens)
  vector[learner_id], totals[learner_id] = INITIAL_STEP, 0.0
  num_fragments = len(donor_ts.fragment_tokens)
  fresh = CompositeTimestamp(
      VectorTimestamp(tuple(vector)),
      fragment_tokens=(0.0,) * num_fragments,
      fragment_steps=(0,) * num_fragments,
      total_tokens=tuple(totals),
  )
  return rejoin_timestamp(fresh, learner_id, syncer_ts), max(INITIAL_STEP, syncer_ts.vector_ts.learner_step(learner_id))


def learner_envelope(
    learner_id: int, timestamp: CompositeTimestamp, payload: PayloadT | None = None
) -> Envelope[PayloadT]:
  """Learner `learner_id`'s envelope for the step its clock entry records, in the form the syncer policies read.

  Args:
    learner_id: The sender.
    timestamp: The learner's timestamp after the step (`after_learner_step`); its own entry becomes the order key. To
      report e.g. the step's loss, set its `metrics` on every learner's envelopes or on none: the token-weighted outer
      loss (`weighted_metrics.outer_step_telemetry`) rejects a quorum where only some participants report a metric.
    payload: E.g. a deferred handle to the learner's parameters at this step; None in simulation.
  """
  learner_step = timestamp.vector_ts.learner_step(learner_id)
  if learner_step < 0:
    raise ValueError(f"Learner {learner_id} has not completed a step yet (clock entry {learner_step}).")
  return Envelope(sender_id=learner_id, order_key=learner_step, timestamp=timestamp, payload=payload)


@dataclasses.dataclass(frozen=True, eq=False)
class QuorumDecision(Generic[ToSyncerT]):
  """One outer step chosen by a syncer policy.

  The arity of the outer step stays K whatever the quorum: a learner missing from `participating_envelopes` has
  weight 0 and its slot can be filled with the current outer fragment (see `outer_step`).

  Attributes:
    syncer_step: Index of this outer step.
    fragment_id: Fragment to merge; pull it from each participating envelope's payload.
    participating_envelopes: learner_id -> the merged envelope.
    weights: Read-only float32 merge weights of shape (K,), unnormalized (the outer step normalizes them), 0 for
      learners outside the quorum.
    merged_tokens: Telemetry: tokens the participants processed on `fragment_id` since they last received it.
    syncer_ts: The syncer's timestamp after this step; stamp every syncer -> learner envelope of the step with it.
    grace_wait_seconds: How long the syncer waited between reaching the minimum quorum and this decision.
    membership_epochs: Every learner's `SyncerPolicyBase.membership_epochs` entry, read after the quorum's mailboxes
      were inspected: each merged envelope was sent in its learner's epoch or an earlier one. A syncer that reports
      each failure (going offline) and rejoin (with its epoch) to the snapshot manager as it happens handles each
      participant before `record_quorum`: it leaves out the envelope of a participant still reported failed, or whose
      epoch is older than the one it was last reported under, as a failed incarnation's (sent before the failure,
      it acks nothing and needs no replay); and it reports a participant whose epoch is newer as failed, then
      rejoined, remembering the epoch. So a peer recovery it was not told of is still reported, and a recovering
      learner is never tracked again before it rejoins.
  """

  syncer_step: int
  fragment_id: int
  participating_envelopes: Mapping[int, Envelope[ToSyncerT]]
  weights: np.ndarray
  merged_tokens: float
  syncer_ts: CompositeTimestamp
  grace_wait_seconds: float
  membership_epochs: tuple[int, ...]

  def envelope_for(self, learner_id: int, payload: PayloadT | None = None) -> Envelope[PayloadT]:
    """The envelope carrying this step's outer fragment to learner `learner_id`."""
    num_learners = self.syncer_ts.vector_ts.num_learners
    _check_learner_id(learner_id, num_learners)
    return Envelope(sender_id=num_learners, order_key=self.syncer_step, timestamp=self.syncer_ts, payload=payload)


@dataclasses.dataclass(frozen=True)
class QuorumWait:
  """No outer step yet: poll again after the next channel notification, or once the clock reaches `deadline`."""

  deadline: float | None


@dataclasses.dataclass(frozen=True, eq=False)
class InitDecision(Generic[ToSyncerT]):
  """The learner whose initial parameters seed the outer state, chosen by `select_init_learner`.

  Attributes:
    seed_learner: The lowest id in `handshakes`.
    handshakes: learner_id -> its startup handshake, for every online learner whose handshake had arrived.
  """

  seed_learner: int
  handshakes: Mapping[int, Envelope[ToSyncerT]]


@dataclasses.dataclass(frozen=True)
class LearnerState:
  """A learner's coordination state besides its parameters: what its coordinated checkpoint stores and restores."""

  timestamp: CompositeTimestamp
  syncer_seen_learner_step: int


@dataclasses.dataclass(frozen=True)
class LearnerRecvResult(Generic[ToLearnerT]):
  """What a learner does with its pending syncer updates.

  Attributes:
    updated_ts: The learner's timestamp once `updates_to_apply` are applied: clock merged with the syncer's, and the
      counters of every overwritten fragment reset.
    syncer_seen_learner_step: The latest of this learner's steps the syncer has merged, as far as the applied
      updates tell; monotonic, tracked apart from the vector clock so that stale messages cannot move it back.
    updates_to_apply: Overwrite (alpha = 0) each update's fragment, in this order (ascending syncer steps).
    start_state: The learner's state before any of `updates_to_apply` (the arguments of the receive).
    states_after_updates: Entry j: the learner's state once `updates_to_apply[: j + 1]` are applied, i.e. as of syncer
      step `updates_to_apply[j].order_key`; None after the first P - 1 updates of a catch-up (updates that follow
      evicted ones), which leave the learner as of no syncer step. The last entry matches `updated_ts`.
    latest_syncer_key: Highest syncer step seen in the mailbox; a blocked learner waits for a key above it.
    may_start_next_step: Whether the learner may run its next inner step once the updates are applied.
    needs_peer_recovery: The learner cannot catch up from its mailbox (it has neither stepped nor heard from the
      syncer, or its mailbox was cleared); it must recover its state from a peer instead of applying anything.
    training_complete: The syncer finished the budget; stop after applying the updates.
  """

  updated_ts: CompositeTimestamp
  syncer_seen_learner_step: int
  updates_to_apply: tuple[Envelope[ToLearnerT], ...]
  start_state: LearnerState
  states_after_updates: tuple[LearnerState | None, ...]
  latest_syncer_key: int
  may_start_next_step: bool
  needs_peer_recovery: bool = False
  training_complete: bool = False


@dataclasses.dataclass(frozen=True)
class CheckpointSave:
  """One coordinated checkpoint a learner saves while applying a receive result (`LearnerCheckpointSchedule.saves`).

  Attributes:
    syncer_step: The snapshot step S the checkpoint is for.
    num_applied: Save once this many leading `updates_to_apply` are applied, before applying the next one.
    state: The timestamp and `syncer_seen_learner_step` to store.
    last_sent_order_key: Order key of the last envelope sent before the save (`UNINITIALIZED_STEP` if none).
  """

  syncer_step: int
  num_applied: int
  state: LearnerState
  last_sent_order_key: int


class LearnerCheckpointSchedule:
  """A learner's side of the coordinated snapshots: which snapshot steps it saves, at which update, with what metadata.

  Report every envelope the learner sends (`record_send`), and apply each receive result's updates in the slices
  `saves` delimits, saving each checkpoint before the next slice. That is the learner checkpoint contract of
  `snapshot`: every step S the learner crosses is saved after the updates through S and before any later update or
  send, with the state as of S. A learner that catches up after evicted updates (`LearnerPolicyBase`) never holds the
  state as of a step the catch-up skips; it saves such a step before applying the catch-up, with the state it had then,
  which `restored_learner_state` brings to S on restore.

  After a peer recovery, start a new schedule: the recovered learner is a new incarnation, whose keys may restart. The
  steps a recovery jumps over are never saved, as `saves` counts only the steps a receive's updates cross.

  Args:
    checkpoint_syncer_period: The snapshot period (`snapshot.is_checkpointable_step`).
    last_sent_order_key: `UNINITIALIZED_STEP` for a new learner; the checkpoint's value for a restored one.
  """

  def __init__(self, checkpoint_syncer_period: int, last_sent_order_key: int = UNINITIALIZED_STEP):
    if checkpoint_syncer_period < 1:
      raise ValueError(f"checkpoint_syncer_period must be >= 1, got {checkpoint_syncer_period}.")
    self._period = checkpoint_syncer_period
    self._last_sent = last_sent_order_key

  @property
  def last_sent_order_key(self) -> int:
    return self._last_sent

  def record_send(self, envelope: Envelope) -> None:
    """Records an envelope the learner sent, once it is in the syncer's mailbox."""
    if envelope.order_key <= self._last_sent:
      raise ValueError(f"Order key {envelope.order_key} does not follow the last one sent, {self._last_sent}.")
    self._last_sent = envelope.order_key

  def saves(self, result: LearnerRecvResult) -> tuple[CheckpointSave, ...]:
    """The checkpoints to save while applying `result.updates_to_apply`, in application order.

    A learner that stops (`training_complete`) before applying the syncer steps up to `latest_syncer_key` (a lockstep
    learner never applies the last tau updates; a straggler stops instead of catching up) also saves the steps it
    never applies, with the state it stops in, as a catch-up it skips.
    """
    updates = result.updates_to_apply
    if result.training_complete:
      end = result.latest_syncer_key
    elif updates:
      end = updates[-1].order_key
    else:
      return ()
    position = {envelope.order_key: j for j, envelope in enumerate(updates)}
    last_applied = updates[-1].order_key if updates else result.start_state.timestamp.vector_ts.syncer_step
    final_state = result.states_after_updates[-1] if updates else result.start_state
    saves = []
    for step in learner_checkpoint_steps_crossed(result.start_state.timestamp.vector_ts.syncer_step, end, self._period):
      if step in position and result.states_after_updates[position[step]] is not None:
        saves.append(
            CheckpointSave(step, position[step] + 1, result.states_after_updates[position[step]], self._last_sent)
        )
      elif step > last_applied:  # Never applied: saved as the learner stops.
        saves.append(CheckpointSave(step, len(updates), final_state, self._last_sent))
      else:  # Skipped by a catch-up: saved as the learner was before it.
        saves.append(CheckpointSave(step, 0, result.start_state, self._last_sent))
    return tuple(saves)


def restored_learner_state(
    saved: LearnerState, learner_id: int, syncer_ts: CompositeTimestamp
) -> tuple[LearnerState, bool]:
  """Where a learner restored from its checkpoint at the snapshot step S of `syncer_ts` starts.

  A checkpoint holds the learner as of S, as is the restored syncer, so the learner starts from it unchanged: its fresh
  mailbox gets syncer step S + 1 next, and evictions there are caught up from, never recovered from. A checkpoint saved
  before a catch-up (`LearnerCheckpointSchedule`) is behind S: the learner then first overwrites every fragment with
  the restored outer parameters at S, which is exactly the catch-up it skipped (with alpha = 0 the outer fragment is
  each fragment's latest update), and its timestamp is merged with `syncer_ts` as applying those updates would have.

  Args:
    saved: The checkpoint's timestamp and `syncer_seen_learner_step`.
    learner_id: The learner.
    syncer_ts: The snapshot's syncer timestamp.

  Returns:
    The state to start from, and whether every fragment must first be overwritten with the outer parameters at S.

  Raises:
    ValueError: if the checkpoint is past S.
  """
  saved_step, s_ckpt = saved.timestamp.vector_ts.syncer_step, syncer_ts.vector_ts.syncer_step
  if saved_step > s_ckpt:
    raise ValueError(f"Learner {learner_id}'s checkpoint has applied syncer step {saved_step}, past step {s_ckpt}.")
  if saved_step == s_ckpt:
    return saved, False
  num_fragments = len(saved.timestamp.fragment_tokens)
  timestamp = dataclasses.replace(
      _merge_syncer_timestamp(saved.timestamp, syncer_ts, learner_id),
      fragment_tokens=(0.0,) * num_fragments,
      fragment_steps=(0,) * num_fragments,
  )
  seen = max(saved.syncer_seen_learner_step, syncer_ts.vector_ts.learner_step(learner_id))
  return LearnerState(timestamp, seen), True


def _require_blocking_channel(channel: MailboxChannel, method: str, alternative: str) -> InterThreadChannel:
  # A single-thread channel's waits return at once, so a blocking loop over one would spin forever.
  if not isinstance(channel, InterThreadChannel):
    raise ValueError(f"{method} blocks and needs an InterThreadChannel; drive other channels with {alternative}.")
  return channel


def _check_learner_id(learner_id: int, num_learners: int) -> None:
  if not 0 <= learner_id < num_learners:
    raise ValueError(f"learner_id={learner_id} is out of range for num_learners={num_learners}.")


class SyncerPolicyBase(abc.ABC, Generic[ToSyncerT, ToLearnerT]):
  """Bookkeeping shared by the syncer policies; subclasses decide when a quorum fires (`_poll`).

  The syncer's own timestamp is the policy's input and output: a learner envelope is fresh when its order key is >= 0
  and exceeds the learner's entry in the syncer clock, and `QuorumDecision.syncer_ts` is the next clock. A restored
  syncer clock therefore restores which envelopes were merged and the token totals.

  Mailbox watermarks:
    * `to_syncer[i]`: `release_handshakes` evicts the startup handshakes once the outer state is seeded; a decision
      evicts learner `i`'s envelopes older than the merged one (superseded, never pulled, including a handshake that
      arrived after the seed), and `release_consumed` evicts the merged one once its fragment has been pulled. Both move
      the watermark under the membership lock, and only while learner `i` is online in the membership epoch the
      decision was made in: a participant reset (`reset_participant`) follows `mark_learner_offline`, which takes that
      lock, so no decision ever raises the watermark of a mailbox reset since its poll above a recovered learner's
      restarted keys.
    * `to_learner[j]`: a decision for step `n` evicts updates older than `n - P + 1`, so once step `n` is delivered
      the last P updates (one sync cycle, every fragment once) stay.
  """

  def __init__(
      self,
      num_learners: int,
      num_fragments: int,
      budget: ContinuationBudget,
      channel: MailboxChannel[ToSyncerT, ToLearnerT],
  ):
    if channel.num_learners != num_learners:
      raise ValueError(f"The channel has {channel.num_learners} learners, the policy {num_learners}.")
    if num_fragments < 1:
      raise ValueError(f"num_fragments must be >= 1, got {num_fragments}.")
    self._num_learners = num_learners
    self._num_fragments = num_fragments
    self._budget = budget
    self._channel = channel
    # Guards `_offline` and `_epochs` against learner threads, and the `to_syncer` watermark moves of decisions.
    self._lock = threading.Lock()
    self._offline: set[int] = set()
    self._epochs = [0] * num_learners
    self._init_window_started: float | None = None  # When the startup quorum was first reached.
    # Set by `restore`: syncer step -> learner_id -> replayed key that quorum merges; learner_id -> (its last replayed
    # step, key); and the membership epochs at restore, so that a learner that went offline since loses its replay.
    self._restored = False
    self._replay: dict[int, dict[int, int]] = {}
    self._replay_last: dict[int, tuple[int, int]] = {}
    self._replay_epochs: tuple[int, ...] = ()

  def is_complete(self, syncer_ts: CompositeTimestamp) -> bool:
    return self._budget.is_complete(syncer_ts)

  @property
  def offline_learners(self) -> frozenset[int]:
    return self._membership()[0]

  @property
  def membership_epochs(self) -> tuple[int, ...]:
    """Per learner, how many times it went offline (`mark_learner_offline`): a new epoch is a new incarnation."""
    return self._membership()[1]

  def _membership(self) -> tuple[frozenset[int], tuple[int, ...]]:
    """The offline learners and the membership epochs, read together."""
    with self._lock:
      return frozenset(self._offline), tuple(self._epochs)

  def mark_learner_offline(self, learner_id: int) -> None:
    """Excludes learner `learner_id` from quorums and wakes the syncer, whose quorum may now be complete."""
    _check_learner_id(learner_id, self._num_learners)
    with self._lock:
      if learner_id not in self._offline:
        self._epochs[learner_id] += 1
      self._offline.add(learner_id)
    self._channel.notify_syncer()

  def mark_learner_online(self, learner_id: int) -> None:
    """Re-admits learner `learner_id` (rejoining with `rejoin_timestamp`) and wakes the syncer."""
    _check_learner_id(learner_id, self._num_learners)
    with self._lock:
      self._offline.discard(learner_id)
    self._channel.notify_syncer()

  def restore(self, syncer_ts: CompositeTimestamp, replays: Mapping[int, Sequence[ReplayItem[ToSyncerT]]]) -> None:
    """Continues a run from its coordinated snapshot at the syncer step S of `syncer_ts`, replaying in-flight updates.

    Call once, on a fresh policy and channel, before the first quorum; then pass `syncer_ts`, the snapshot's exact
    timestamp (its merged steps and token totals drive the budgets), to `try_form_quorum`. Timing state such as the
    grace window's moving averages starts empty, as in a new run: replayed envelopes are not arrivals.

    Replay: quorum `consumed_at_syncer_step` merges exactly the item's envelope for its learner, and the quorums before
    a learner's last item merge it only through its items; restored learners start from `restored_learner_state`.
    Every envelope is injected into its learner's fresh mailbox now, below which no watermark is yet (at most
    `INITIAL_STEP + 1`, after `release_handshakes`); the mailbox owns its payload from then on. The restored learner's
    own sends have keys above every replayed one (it resends from its checkpoint) and wait behind them. A decision moves
    a learner's watermark only to the key it merges for it and `release_consumed` one past that, so each replayed
    envelope is evicted, releasing its payload once, right after its own quorum and never before. A learner marked
    offline after `restore` loses its remaining items: its mailbox is reset when it rejoins.

    Args:
      syncer_ts: The snapshot's syncer timestamp (`RestoredOuterState.syncer_ts`).
      replays: learner_id -> its `replay_schedule`, for the learners restored from their own checkpoints.

    Raises:
      ValueError: if the policy was restored already, or a schedule does not fit `syncer_ts`, this policy or the
        channel: items not after S or not in increasing quorum and key order, a key the syncer already merged or below
        its mailbox's watermark, or a quorum that syncs another fragment. Nothing is injected then.
    """
    if self._restored:
      raise ValueError("The policy was already restored.")
    s_ckpt = syncer_ts.vector_ts.syncer_step
    plan: dict[int, dict[int, int]] = {}
    plan_last: dict[int, tuple[int, int]] = {}
    for learner_id, items in replays.items():
      _check_learner_id(learner_id, self._num_learners)
      last_step, last_key = s_ckpt, syncer_ts.vector_ts.learner_step(learner_id)
      watermark = self._channel.to_syncer[learner_id].watermark
      for item in items:
        step, key = item.consumed_at_syncer_step, item.envelope.order_key
        if item.envelope.sender_id != learner_id or step <= last_step or key <= last_key:
          raise ValueError(
              f"Learner {learner_id}'s replay of key {key} at quorum {step} does not follow quorum {last_step} and key"
              f" {last_key} (the snapshot is at step {s_ckpt})."
          )
        if key < watermark:
          raise ValueError(
              f"Learner {learner_id}'s replayed key {key} is below its mailbox watermark {watermark}: restore on a"
              " fresh channel."
          )
        if item.fragment_id != fragment_for_syncer_step(step, self._num_fragments):
          raise ValueError(
              f"Quorum {step} syncs fragment {fragment_for_syncer_step(step, self._num_fragments)}, not "
              f"learner {learner_id}'s replayed fragment {item.fragment_id}."
          )
        plan.setdefault(step, {})[learner_id] = key
        last_step, last_key = step, key
      if items:
        plan_last[learner_id] = (last_step, last_key)
    for learner_id, items in replays.items():
      self._channel.inject_replay_messages(learner_id, [item.envelope for item in items])
    self._restored = True
    self._replay, self._replay_last, self._replay_epochs = plan, plan_last, self.membership_epochs

  def _replay_participants(
      self, syncer_step: int, offline: frozenset[int], epochs: tuple[int, ...]
  ) -> tuple[dict[int, Envelope[ToSyncerT]], dict[int, int]]:
    """What `restore`'s replay imposes on quorum `syncer_step`.

    Returns:
      learner_id -> the replayed envelope the quorum must merge; and learner_id -> its last replayed key, for every
      learner whose replay is not over. Such a learner joins the quorum only through its replayed envelope, and its
      mailbox envelopes up to that key are replayed ones, not arrivals.

    Raises:
      ValueError: if a replayed envelope left the mailbox of a learner that has been online since `restore`.
    """
    forced, replaying = {}, {}
    for learner_id, (last_step, last_key) in self._replay_last.items():
      if last_step < syncer_step or self._lost_replay(learner_id, offline, epochs):
        continue
      if syncer_step in self._replay and learner_id in self._replay[syncer_step]:
        key = self._replay[syncer_step][learner_id]
        pending = self._channel.to_syncer[learner_id].peek_all_since(key - 1)
        if not pending or pending[0].order_key != key:
          if self._lost_replay(learner_id, *self._membership()):
            continue  # It went offline after `offline` and `epochs` were read, and its mailbox was reset.
          raise ValueError(f"Learner {learner_id}'s replayed key {key} left its mailbox before quorum {syncer_step}.")
        forced[learner_id] = pending[0]
      replaying[learner_id] = last_key
    return forced, replaying

  def _lost_replay(self, learner_id: int, offline: frozenset[int], epochs: tuple[int, ...]) -> bool:
    """Whether learner `learner_id` went offline since `restore`, losing what was left of its replay."""
    return learner_id in offline or epochs[learner_id] != self._replay_epochs[learner_id]

  def try_form_quorum(self, syncer_ts: CompositeTimestamp, now: float) -> QuorumDecision[ToSyncerT] | QuorumWait:
    """Non-blocking: decides the next outer step after `syncer_ts`, or says when to poll again.

    Args:
      syncer_ts: The syncer's timestamp after its last outer step (`decision.syncer_ts`), or
        `initial_syncer_timestamp`.
      now: Current time. An event loop polls again at the time it delivers a decision, so that the policy can measure
        how long an outer step keeps the syncer away.

    Raises:
      ValueError: if the budget is already complete, or a learner envelope breaks the message contract.
    """
    if syncer_ts.vector_ts.num_learners != self._num_learners or len(syncer_ts.total_tokens) != self._num_learners:
      raise ValueError(f"syncer_ts must have a clock and token totals for {self._num_learners} learners: {syncer_ts}.")
    if self.is_complete(syncer_ts):
      raise ValueError("The continuation budget is complete; there is no next outer step.")
    return self._poll(syncer_ts, now)

  @abc.abstractmethod
  def _poll(self, syncer_ts: CompositeTimestamp, now: float) -> QuorumDecision[ToSyncerT] | QuorumWait:
    """Subclass rule for `try_form_quorum`; builds decisions with `_decide`."""

  def select_next_quorum(
      self, syncer_ts: CompositeTimestamp, timeout: float | None = None
  ) -> QuorumDecision[ToSyncerT] | None:
    """Blocking `try_form_quorum`: waits on the channel for notifications and grace deadlines, timed by its clock.

    Args:
      syncer_ts: As `try_form_quorum`.
      timeout: Longest wait in seconds, per the channel's clock; None waits for a decision however long it takes.

    Returns:
      The decision, or None if `timeout` passed without one.

    Raises:
      ValueError: if the channel is not an `InterThreadChannel` (use `try_form_quorum`), `timeout` is negative or not
        finite, or as `try_form_quorum`.
      MailboxAborted: if the channel is aborted while waiting.
    """
    poll = functools.partial(self.try_form_quorum, syncer_ts)
    return self._block(poll, "select_next_quorum", "try_form_quorum", timeout)

  def startup_handshakes(self) -> dict[int, Envelope[ToSyncerT]]:
    """learner_id -> its startup handshake (key `INITIAL_STEP`), for every learner whose handshake is buffered."""
    handshakes = {}
    for learner_id, mailbox in enumerate(self._channel.to_syncer):
      buffered = mailbox.peek_all_since(UNINITIALIZED_STEP)
      if buffered and buffered[0].order_key == INITIAL_STEP:
        handshakes[learner_id] = buffered[0]
    return handshakes

  def try_select_init_learner(self, now: float) -> InitDecision[ToSyncerT] | QuorumWait:
    """Non-blocking: the learner whose initial parameters seed the outer state, or when to poll again.

    A learner is ready once its startup handshake has arrived. Once `_minimum_quorum` online learners are ready, the
    policy waits up to `_init_window_seconds` longer for lower online ids, then picks the lowest ready id: learner 0
    unless it is offline or that late. It does not wait when the lowest online learner is ready: no later handshake
    could change the seed.
    """
    offline = self.offline_learners
    online = [i for i in range(self._num_learners) if i not in offline]
    ready = {i: envelope for i, envelope in self.startup_handshakes().items() if i not in offline}
    if not ready or len(ready) < self._minimum_quorum(len(online)):
      self._init_window_started = None
      return QuorumWait(deadline=None)
    if min(ready) != online[0]:
      if self._init_window_started is None:
        self._init_window_started = now
      deadline = self._init_window_started + self._init_window_seconds
      if now < deadline:
        return QuorumWait(deadline=deadline)
    return InitDecision(seed_learner=min(ready), handshakes=ready)

  def select_init_learner(self, timeout: float | None = None) -> InitDecision[ToSyncerT] | None:
    """Blocking `try_select_init_learner`, waiting as `select_next_quorum` does.

    Returns:
      The decision, or None if `timeout` passed without one.

    Raises:
      ValueError: if the channel is not an `InterThreadChannel` (use `try_select_init_learner`), or `timeout` is
        negative or not finite.
      MailboxAborted: if the channel is aborted while waiting.
    """
    return self._block(self.try_select_init_learner, "select_init_learner", "try_select_init_learner", timeout)

  def release_handshakes(self, decision: InitDecision[ToSyncerT]) -> None:
    """Evicts (and releases) the startup handshakes of `decision` once the outer state is seeded.

    A handshake that arrives later stays until its learner's first merged envelope evicts it.
    """
    for learner_id in decision.handshakes:
      self._channel.to_syncer[learner_id].advance_watermark(INITIAL_STEP + 1)

  def _minimum_quorum(self, num_online: int) -> int:
    """Ready learners an outer step, and so the seed, needs; by default all of them, as a lockstep schedule does."""
    del num_online
    return self._num_learners

  @property
  def _init_window_seconds(self) -> float:
    """How long a startup quorum short of the online learners waits for the others."""
    return 0.0

  def _block(
      self, poll: Callable[[float], ResultT | QuorumWait], method: str, alternative: str, timeout: float | None
  ) -> ResultT | None:
    """Calls `poll(now)` until it returns other than a `QuorumWait`, waiting on the channel in between; None on timeout."""
    channel = _require_blocking_channel(self._channel, method, alternative)
    if timeout is not None and not (math.isfinite(timeout) and timeout >= 0.0):
      raise ValueError(f"timeout must be None (wait forever) or a finite number >= 0, got {timeout!r}.")
    give_up_at = None if timeout is None else channel.clock_fn() + timeout
    while True:
      # Read before inspecting the mailboxes, so a notification landing during the inspection still ends the wait.
      observed = channel.syncer_activity
      now = channel.clock_fn()
      result = poll(now)
      if not isinstance(result, QuorumWait):
        return result
      if give_up_at is not None and now >= give_up_at:
        return None
      wake_at = min((t for t in (result.deadline, give_up_at) if t is not None), default=None)
      channel.wait_for_syncer_wakeup(observed, timeout=None if wake_at is None else max(0.0, wake_at - now))

  def release_consumed(self, decision: QuorumDecision[ToSyncerT]) -> None:
    """Evicts (and releases) the merged envelopes once their fragments have been pulled.

    Without this call they are evicted by the next decision that merges a newer envelope of the same learner. A learner
    that went offline since the decision keeps its watermark (see the class docstring).
    """
    with self._lock:
      for learner_id, envelope in decision.participating_envelopes.items():
        mailbox = self._channel.to_syncer[learner_id]
        # The decision's own advance must still be in place: a reset after the poll's peek but before the decision read
        # its epochs leaves the new epoch in the decision, in which the recovered learner may be online again.
        if self._in_epoch(learner_id, decision.membership_epochs[learner_id]) and mailbox.watermark >= envelope.order_key:
          mailbox.advance_watermark(envelope.order_key + 1)

  def _in_epoch(self, learner_id: int, epoch: int) -> bool:
    """Whether learner `learner_id` is online in membership epoch `epoch`; call it holding `_lock`."""
    return learner_id not in self._offline and self._epochs[learner_id] == epoch

  def _decide(
      self,
      syncer_ts: CompositeTimestamp,
      chosen: Mapping[int, Envelope[ToSyncerT]],
      weighting_mode: WeightingMode,
      grace_wait_seconds: float,
      membership_epochs: tuple[int, ...],
      peeked_epochs: tuple[int, ...],
  ) -> QuorumDecision[ToSyncerT]:
    """Builds the decision merging `chosen` (learner_id -> envelope) and advances the mailbox watermarks.

    `membership_epochs` are read after the poll peeked the mailboxes, `peeked_epochs` before: a learner whose epoch
    changed in between keeps its watermark (see the class docstring).
    """
    syncer_step = completed_steps(syncer_ts.vector_ts.syncer_step)
    fragment_id = fragment_for_syncer_step(syncer_step, self._num_fragments)
    weights = np.zeros((self._num_learners,), dtype=np.float32)
    vector, totals = list(syncer_ts.vector_ts.vector), list(syncer_ts.total_tokens)
    merged_tokens = 0.0
    for learner_id, envelope in sorted(chosen.items()):
      ts = envelope.timestamp
      learner_step = ts.vector_ts.learner_step(learner_id)
      if envelope.sender_id != learner_id or envelope.order_key != learner_step:
        raise ValueError(
            f"Envelope in learner {learner_id}'s mailbox has sender {envelope.sender_id} and order key"
            f" {envelope.order_key}, but its clock entry for learner {learner_id} is {learner_step}."
        )
      if len(ts.fragment_tokens) != self._num_fragments or len(ts.total_tokens) != self._num_learners:
        raise ValueError(
            f"Learner {learner_id}'s envelope needs counters for {self._num_fragments} fragments and totals for"
            f" {self._num_learners} learners (use after_learner_step and learner_envelope): {ts}."
        )
      if ts.total_tokens[learner_id] < totals[learner_id]:
        raise ValueError(f"Learner {learner_id}'s token total moved backwards (use rejoin_timestamp): {ts}.")
      tokens, steps = ts.fragment_tokens[fragment_id], ts.fragment_steps[fragment_id]
      if weighting_mode is WeightingMode.UNIFORM:
        weights[learner_id] = 1.0
      elif weighting_mode is WeightingMode.FRAGMENT_EFFECTIVE_TOKENS:
        weights[learner_id] = tokens
      elif weighting_mode is WeightingMode.FRAGMENT_TOKENS_SQUARED_PER_STEP:
        # `CompositeTimestamp` guarantees steps > 0 whenever tokens > 0.
        weights[learner_id] = tokens * tokens / steps if tokens > 0 else 0.0
      else:
        raise ValueError(f"Unsupported weighting mode: {weighting_mode}.")
      merged_tokens += tokens
      vector[learner_id] = learner_step
      totals[learner_id] = ts.total_tokens[learner_id]
    vector[self._num_learners] = syncer_step
    weights.flags.writeable = False  # The decision is shared with the outer step, telemetry and snapshots.

    with self._lock:
      for learner_id, envelope in chosen.items():
        if self._in_epoch(learner_id, peeked_epochs[learner_id]):
          self._channel.to_syncer[learner_id].advance_watermark(envelope.order_key)
    evict_below = syncer_step - self._num_fragments + 1
    if evict_below > 0:
      for mailbox in self._channel.to_learner:
        mailbox.advance_watermark(evict_below)

    return QuorumDecision(
        syncer_step=syncer_step,
        fragment_id=fragment_id,
        participating_envelopes=dict(chosen),
        weights=weights,
        merged_tokens=merged_tokens,
        syncer_ts=CompositeTimestamp(VectorTimestamp(tuple(vector)), fragment_id=fragment_id, total_tokens=tuple(totals)),
        grace_wait_seconds=grace_wait_seconds,
        membership_epochs=membership_epochs,
    )


def _was_cleared_while_empty(mailbox: WatermarkedMailbox) -> bool:
  """Whether an empty mailbox dropped a key at or above its watermark, i.e. was `clear`ed rather than only evicted.

  An eviction racing the check (the watermark moved) reports False; the caller then waits and checks again.
  """
  watermark = mailbox.watermark
  return mailbox.has_evicted_since(watermark - 1) and mailbox.watermark == watermark


def _merge_syncer_timestamp(own: CompositeTimestamp, syncer: CompositeTimestamp, learner_id: int) -> CompositeTimestamp:
  """Elementwise max with a syncer clock and totals, except the learner's own entries, which only it advances."""
  vector = list(own.vector_ts.elementwise_max(syncer.vector_ts).vector)
  vector[learner_id] = own.vector_ts.vector[learner_id]
  totals = [max(a, b) for a, b in zip(own.total_tokens, syncer.total_tokens)]
  totals[learner_id] = own.total_tokens[learner_id]
  return dataclasses.replace(own, vector_ts=VectorTimestamp(tuple(vector)), total_tokens=tuple(totals))


class LearnerPolicyBase(abc.ABC, Generic[ToSyncerT, ToLearnerT]):
  """Receive logic shared by the learner policies; subclasses decide sends, due updates, the step gate and when to stop.

  A learner iteration: `recv_syncer_updates` (or the blocking `wait_for_overlap_bound`), apply `updates_to_apply` and
  adopt `updated_ts`; stop if `training_complete`, recover if `needs_peer_recovery`; otherwise run one inner step if
  `may_start_next_step`, advance the timestamp with `after_learner_step`, and send if `should_send_after_step`.

  Catching up: with alpha = 0 every update overwrites its fragment, and any P consecutive updates cover every fragment
  once, so applying only the newest P is exactly equivalent to applying everything missed. A learner whose missed
  updates were evicted therefore catches up from the P its mailbox keeps, without peer recovery; so does a learner
  that starts late (`startup_learner_timestamp`).
  """

  def __init__(
      self,
      learner_id: int,
      num_learners: int,
      num_fragments: int,
      budget: ContinuationBudget,
      channel: MailboxChannel[ToSyncerT, ToLearnerT],
  ):
    if channel.num_learners != num_learners:
      raise ValueError(f"The channel has {channel.num_learners} learners, the policy {num_learners}.")
    _check_learner_id(learner_id, num_learners)
    self._learner_id = learner_id
    self._num_fragments = num_fragments
    self._budget = budget
    self._channel = channel

  @property
  def learner_id(self) -> int:
    return self._learner_id

  @abc.abstractmethod
  def should_send_after_step(self, learner_step: int) -> bool:
    """Whether the learner sends an envelope after completing step `learner_step` (0-based)."""

  @abc.abstractmethod
  def _num_due(self, pending: Sequence[Envelope[ToLearnerT]], learner_step: int) -> int:
    """How many leading `pending` updates (consecutive, ascending) the learner applies after step `learner_step`."""

  @abc.abstractmethod
  def _may_start(self, updated_ts: CompositeTimestamp, syncer_seen_learner_step: int) -> bool:
    """Whether the step after `updated_ts`'s own entry may run, once the due updates are applied."""

  @abc.abstractmethod
  def _training_complete(self, learner_step: int, latest_syncer_ts: CompositeTimestamp) -> bool:
    """Whether the learner stops after step `learner_step`, given the latest syncer timestamp it has received."""

  def recv_syncer_updates(
      self, current_ts: CompositeTimestamp, syncer_seen_learner_step: int
  ) -> LearnerRecvResult[ToLearnerT]:
    """Non-blocking: the syncer updates to apply now, in ascending order, and what the learner does next.

    Args:
      current_ts: The learner's timestamp; its syncer entry is the last syncer step it applied.
      syncer_seen_learner_step: From the previous result (`INITIAL_STEP` at the start).

    Raises:
      ValueError: if a syncer envelope breaks the message contract (a skipped step or a mismatched order key).
    """
    self._check_learner_timestamp(current_ts)
    mailbox = self._channel.to_learner[self._learner_id]
    learner_step = current_ts.vector_ts.learner_step(self._learner_id)
    last = max(current_ts.vector_ts.syncer_step, INITIAL_STEP)
    # Peek before checking for evictions: an eviction landing in between cannot leave a gap in what is applied. The
    # peek includes the last applied update (if still kept), whose timestamp tells whether training is complete.
    known = mailbox.peek_all_since(last - 1)
    self._check_syncer_envelopes(known)
    pending = known[1:] if known and known[0].order_key == last else known
    latest_key = known[-1].order_key if known else last
    latest_syncer_ts = known[-1].timestamp if known else initial_syncer_timestamp(self._channel.num_learners)
    start = LearnerState(current_ts, syncer_seen_learner_step)
    unchanged = LearnerRecvResult(
        current_ts, syncer_seen_learner_step, (), start, (), latest_key, may_start_next_step=False
    )
    num_partial = 0  # Leading updates of `due` after which the learner is as of no syncer step.

    if not pending or pending[0].order_key != last + 1:
      if pending and not mailbox.has_evicted_since(last):
        raise ValueError(f"Learner {self._learner_id} expected syncer step {last + 1}, got {pending[0].order_key}.")
      if pending:  # Updates this learner never applied were dropped.
        if self._budget.is_complete(latest_syncer_ts):
          return dataclasses.replace(unchanged, training_complete=True)  # Nothing left to recover for.
        # The syncer delivers every step and evicts only below the watermark, so missed keys at or above it were
        # dropped by a `clear`: the learner was reset and its state is suspect. A learner that has neither stepped nor
        # heard from the syncer (`startup_learner_timestamp`) is new: its optimizer state must come from a peer.
        is_new = learner_step < 0 and current_ts.vector_ts.syncer_step < INITIAL_STEP
        if is_new or mailbox.watermark < pending[0].order_key:
          return dataclasses.replace(unchanged, needs_peer_recovery=True)
        if len(pending) < self._num_fragments:
          return unchanged  # The step that completes the newest P is decided but not delivered yet.
        due = tuple(pending)  # The newest P (or more) updates: every fragment, overwritten to its latest value.
        num_partial = self._num_fragments - 1
      elif mailbox.has_evicted_since(last) and _was_cleared_while_empty(mailbox):
        return dataclasses.replace(unchanged, needs_peer_recovery=True)
      else:
        due = ()
    else:
      due = tuple(pending[: self._num_due(pending, learner_step)])

    updated_ts, seen = current_ts, syncer_seen_learner_step
    tokens, steps = list(current_ts.fragment_tokens), list(current_ts.fragment_steps)
    states = []
    for envelope in due:
      updated_ts = _merge_syncer_timestamp(updated_ts, envelope.timestamp, self._learner_id)
      seen = max(seen, envelope.timestamp.vector_ts.learner_step(self._learner_id))
      tokens[envelope.timestamp.fragment_id], steps[envelope.timestamp.fragment_id] = 0.0, 0
      updated_ts = dataclasses.replace(updated_ts, fragment_tokens=tuple(tokens), fragment_steps=tuple(steps))
      states.append(LearnerState(updated_ts, seen) if len(states) >= num_partial else None)
    complete = self._training_complete(learner_step, latest_syncer_ts)
    return LearnerRecvResult(
        updated_ts=updated_ts,
        syncer_seen_learner_step=seen,
        updates_to_apply=due,
        start_state=start,
        states_after_updates=tuple(states),
        latest_syncer_key=latest_key,
        may_start_next_step=not complete and self._may_start(updated_ts, seen),
        training_complete=complete,
    )

  def _check_learner_timestamp(self, timestamp: CompositeTimestamp) -> None:
    num_learners = self._channel.num_learners
    if len(timestamp.fragment_tokens) != self._num_fragments or len(timestamp.total_tokens) != num_learners:
      raise ValueError(
          f"Learner {self._learner_id}'s timestamp needs counters for {self._num_fragments} fragments and totals for"
          f" {num_learners} learners (start from initial_learner_timestamp): {timestamp}."
      )

  def _check_syncer_envelopes(self, pending: Sequence[Envelope[ToLearnerT]]) -> None:
    """Raises unless `pending` has consecutive order keys, each stamped by `QuorumDecision.envelope_for`."""
    for offset, envelope in enumerate(pending):
      ts = envelope.timestamp
      if (
          envelope.order_key != pending[0].order_key + offset
          or ts.vector_ts.syncer_step != envelope.order_key
          or ts.fragment_id is None
          or not 0 <= ts.fragment_id < self._num_fragments
          or len(ts.total_tokens) != self._channel.num_learners
      ):
        raise ValueError(
            f"Learner {self._learner_id}'s mailbox holds a syncer envelope off the contract: order key"
            f" {envelope.order_key}, {ts}."
        )

  def wait_for_overlap_bound(
      self, current_ts: CompositeTimestamp, syncer_seen_learner_step: int, timeout: float | None = None
  ) -> LearnerRecvResult[ToLearnerT]:
    """Blocking `recv_syncer_updates`: returns once there is something to do or `timeout` seconds pass idle.

    Something to do: updates to apply, the next step may start, peer recovery, or training complete. A timeout (per
    the channel's clock) lets the caller do other work, e.g. serve a peer recovery request, before waiting again.

    Raises:
      ValueError: if the channel is not an `InterThreadChannel` (use `recv_syncer_updates`), or as
        `recv_syncer_updates`.
      MailboxAborted: if the channel is aborted while waiting.
    """
    channel = _require_blocking_channel(self._channel, "wait_for_overlap_bound", "recv_syncer_updates")
    mailbox = channel.to_learner[self._learner_id]
    while True:
      result = self.recv_syncer_updates(current_ts, syncer_seen_learner_step)
      if (
          result.updates_to_apply
          or result.may_start_next_step
          or result.needs_peer_recovery
          or result.training_complete
          or not mailbox.wait_for_key(result.latest_syncer_key, timeout=timeout)
      ):
        return result
