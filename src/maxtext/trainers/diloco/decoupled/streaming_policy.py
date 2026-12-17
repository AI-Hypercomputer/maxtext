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

"""Lockstep streaming DiLoCo as a Decoupled DiLoCo policy (every learner in every outer step, uniform weights).

The schedule of `threaded_diloco` and SPMD streaming DiLoCo: every learner sends after each `steps_between_syncs`-th
step of its `num_inner_steps` steps (completed-step count `s = (n + 1) * steps_between_syncs` for outer step `n`);
outer step `n` waits for every learner's envelope of exactly that step, merges fragment `(n + 1) % P` with equal
weights, and each learner applies the result after step `s + tau` (in completed steps), blocking until it arrives,
and never earlier. Results whose apply step falls after the last step are not applied. Learners then wait for the
syncer's last outer step before stopping, so termination still follows the syncer's budget.

Stdlib only (no JAX).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses

from maxtext.trainers.diloco.decoupled.mailbox import Envelope, MailboxChannel
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, LearnerPolicyBase
from maxtext.trainers.diloco.decoupled.policy import PolicyConfig, QuorumDecision, QuorumWait, SyncerPolicyBase
from maxtext.trainers.diloco.decoupled.policy import ToLearnerT
from maxtext.trainers.diloco.decoupled.policy import ToSyncerT, WeightingMode, completed_steps
from maxtext.trainers.diloco.decoupled.snapshot import ReplayItem
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, INITIAL_STEP


@dataclasses.dataclass(frozen=True)
class StreamingConfig:
  """Settings of the lockstep policy.

  Attributes:
    num_learners: K.
    num_fragments: P.
    steps_between_syncs: Inner steps between syncs.
    overlap_steps: tau (`num_communication_overlapping_steps`), in [0, P * steps_between_syncs).
    num_inner_steps: Steps every learner runs (`steps`).
  """

  num_learners: int
  num_fragments: int
  steps_between_syncs: int
  overlap_steps: int
  num_inner_steps: int

  def __post_init__(self):
    if min(self.num_learners, self.num_fragments, self.steps_between_syncs, self.num_inner_steps) < 1:
      raise ValueError(f"num_learners, num_fragments, steps_between_syncs and num_inner_steps must be >= 1: {self}.")
    period = self.num_fragments * self.steps_between_syncs
    # A fragment re-synced before the previous result of the same fragment is applied would break the schedule.
    if not 0 <= self.overlap_steps < period:
      raise ValueError(f"overlap_steps ({self.overlap_steps}) must be in [0, {period}) (the streaming period).")

  @classmethod
  def from_config(cls, config: PolicyConfig, steps_between_syncs: int) -> StreamingConfig:
    """Builds the settings of a `diloco_policy="streaming"` run.

    Args:
      config: The run config.
      steps_between_syncs: From `fragmenter.get_streaming_schedule(config)`.
    """
    return cls(
        num_learners=config.num_diloco_replicas,
        num_fragments=config.num_diloco_fragments,
        steps_between_syncs=steps_between_syncs,
        overlap_steps=config.num_communication_overlapping_steps,
        num_inner_steps=config.steps,
    )

  @property
  def budget(self) -> ContinuationBudget:
    return ContinuationBudget(CompletionMode.SYNCER_STEPS, self.num_inner_steps // self.steps_between_syncs)

  @property
  def max_live_learner_messages(self) -> int:
    """Most learner -> syncer envelopes one learner has buffered at once: the M2 `HostSnapshotStore(max_snapshots=)`.

    Holds whether the syncer releases a merged envelope before or after delivering the outer step, with a startup
    handshake envelope (key `INITIAL_STEP`) held until the first merge.
    """
    return 2 + self.overlap_steps // self.steps_between_syncs

  def send_learner_step(self, syncer_step: int) -> int:
    """0-based learner step after which every learner sends its envelope for outer step `syncer_step`."""
    return (syncer_step + 1) * self.steps_between_syncs - 1

  def apply_learner_step(self, syncer_step: int) -> int:
    """0-based learner step after which every learner applies the result of outer step `syncer_step`."""
    return self.send_learner_step(syncer_step) + self.overlap_steps


class StreamingSyncerPolicy(SyncerPolicyBase[ToSyncerT, ToLearnerT]):
  """Fires outer step `n` once every learner sent its envelope of step `send_learner_step(n)`; an offline learner
  stalls it (lockstep)."""

  def __init__(self, cfg: StreamingConfig, channel: MailboxChannel[ToSyncerT, ToLearnerT]):
    super().__init__(cfg.num_learners, cfg.num_fragments, cfg.budget, channel)
    self._cfg = cfg

  def restore(self, syncer_ts: CompositeTimestamp, replays: Mapping[int, Sequence[ReplayItem[ToSyncerT]]]) -> None:
    """`SyncerPolicyBase.restore`, for a lockstep run: every outer step merges every learner's scheduled envelope.

    So a learner's replay covers the outer steps right after S at their scheduled keys, and `_poll`, which takes each
    learner's oldest unmerged envelope, merges every item in its quorum.

    Raises:
      ValueError: as `SyncerPolicyBase.restore`, or if an item is off the lockstep schedule.
    """
    first = completed_steps(syncer_ts.vector_ts.syncer_step)
    for learner_id, items in replays.items():
      for offset, item in enumerate(items):
        step = first + offset
        if (item.consumed_at_syncer_step, item.envelope.order_key) != (step, self._cfg.send_learner_step(step)):
          raise ValueError(
              f"Learner {learner_id}'s replay of key {item.envelope.order_key} at outer step"
              f" {item.consumed_at_syncer_step} is off the lockstep schedule, which merges key"
              f" {self._cfg.send_learner_step(step)} at outer step {step}."
          )
    super().restore(syncer_ts, replays)

  def _poll(self, syncer_ts: CompositeTimestamp, now: float) -> QuorumDecision[ToSyncerT] | QuorumWait:
    """Merges every learner's envelope of the scheduled step, once all of them have arrived."""
    expected_key = self._cfg.send_learner_step(syncer_ts.vector_ts.syncer_step + 1)
    offline, epochs = self._membership()  # Before peeking (`SyncerPolicyBase._decide`).
    chosen = {}
    for learner_id in range(self._cfg.num_learners):
      # A learner may already have sent for later outer steps: take the envelope right after the last merged one.
      # Keys below 0 (a startup handshake) are never merged.
      merged = max(syncer_ts.vector_ts.learner_step(learner_id), INITIAL_STEP)
      pending = self._channel.to_syncer[learner_id].peek_all_since(merged)
      if pending and pending[0].order_key != expected_key:
        raise ValueError(
            f"Learner {learner_id} sent after step {pending[0].order_key}; outer step"
            f" {syncer_ts.vector_ts.syncer_step + 1} expects step {expected_key}."
        )
      if learner_id in offline or not pending:
        return QuorumWait(deadline=None)
      chosen[learner_id] = pending[0]
    # Read after the mailboxes, as `MinimumReadySyncerPolicy` does.
    return self._decide(syncer_ts, chosen, WeightingMode.UNIFORM, 0.0, self.membership_epochs, epochs)


class StreamingLearnerPolicy(LearnerPolicyBase[ToSyncerT, ToLearnerT]):
  """Sends at the sync steps, applies each result exactly `overlap_steps` steps after its sync, and blocks for it."""

  def __init__(self, learner_id: int, cfg: StreamingConfig, channel: MailboxChannel[ToSyncerT, ToLearnerT]):
    super().__init__(learner_id, cfg.num_learners, cfg.num_fragments, cfg.budget, channel)
    self._cfg = cfg

  def should_send_after_step(self, learner_step: int) -> bool:
    return (learner_step + 1) % self._cfg.steps_between_syncs == 0

  def _num_due(self, pending: Sequence[Envelope[ToLearnerT]], learner_step: int) -> int:
    return sum(1 for envelope in pending if self._cfg.apply_learner_step(envelope.order_key) <= learner_step)

  def _may_start(self, updated_ts: CompositeTimestamp, syncer_seen_learner_step: int) -> bool:
    learner_step = updated_ts.vector_ts.learner_step(self.learner_id)
    if learner_step + 1 >= self._cfg.num_inner_steps:
      return False
    # Every result due after `learner_step` must be applied before the next step: the last such outer step is the
    # largest n with apply_learner_step(n) <= learner_step.
    last_due = (learner_step + 1 - self._cfg.overlap_steps) // self._cfg.steps_between_syncs - 1
    return max(updated_ts.vector_ts.syncer_step, INITIAL_STEP) >= last_due  # A new learner's entry is -2.

  def _training_complete(self, learner_step: int, latest_syncer_ts: CompositeTimestamp) -> bool:
    return learner_step + 1 >= self._cfg.num_inner_steps and self._budget.is_complete(latest_syncer_ts)
