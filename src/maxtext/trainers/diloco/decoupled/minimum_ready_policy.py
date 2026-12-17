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

"""Quorum policy of Decoupled DiLoCo (arXiv:2604.21428 §3.2): minimum quorum, adaptive grace window, token weights.

The syncer runs an outer step once `min_ready_learners` online learners have an envelope it has not merged yet, after
a grace window that lets late learners join, and at once when every online learner is ready. It merges each ready
learner's latest envelope. Learners never wait for each other: they apply every pending update after each step and
only pause when they run `max_lead_steps` steps past the last of their steps the syncer has merged, which bounds
staleness and the learner's staged snapshots.

Learners must overwrite each received fragment (alpha = 0, `communication_overlapping_alpha`): a learner that missed
more than a sync cycle of updates catches up from the newest P alone (`LearnerPolicyBase`), which is exact only when
an update replaces its fragment instead of mixing into it.

Stdlib and NumPy only (no JAX).
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math

import numpy as np

from maxtext.trainers.diloco.decoupled.mailbox import Envelope, MailboxChannel
from maxtext.trainers.diloco.decoupled.policy import CompletionMode, ContinuationBudget, LearnerPolicyBase, PolicyConfig
from maxtext.trainers.diloco.decoupled.policy import QuorumDecision, QuorumWait, completed_steps
from maxtext.trainers.diloco.decoupled.policy import SyncerPolicyBase, ToLearnerT, ToSyncerT, WeightingMode
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp


@dataclasses.dataclass(frozen=True)
class MinimumReadyConfig:
  """Settings of the quorum policy.

  Attributes:
    num_learners: K.
    min_ready_learners: Minimum quorum in [0, K]; 0 waits for every online learner (resolved on every poll, so an
      offline learner never stalls the syncer).
    num_fragments: P.
    steps_between_syncs: Inner steps between a learner's sends.
    overlap_steps: tau: inner steps a learner keeps training while its last send is merged and returned.
    weighting_mode: Merge weights of the participants.
    budget: When training ends.
    min_grace_window_seconds: Lower bound of the grace window, and its value before any step time is measured.
    max_grace_window_seconds: Upper bound of the grace window.
    grace_slack_fraction: gamma in (0, 1): the share of the overlap slack the grace window may use (Eq. 3).
    ema_alpha: Weight in (0, 1] of the newest sample in the moving averages of step time and outer step time.
  """

  num_learners: int
  min_ready_learners: int
  num_fragments: int
  steps_between_syncs: int
  overlap_steps: int
  weighting_mode: WeightingMode
  budget: ContinuationBudget
  min_grace_window_seconds: float
  max_grace_window_seconds: float
  grace_slack_fraction: float
  ema_alpha: float

  def __post_init__(self):
    if self.num_learners < 1 or not 0 <= self.min_ready_learners <= self.num_learners:
      raise ValueError(f"Need 0 <= min_ready_learners ({self.min_ready_learners}) <= num_learners ({self.num_learners}).")
    if self.num_fragments < 1 or self.steps_between_syncs < 1 or self.overlap_steps < 0:
      raise ValueError(f"Need num_fragments >= 1, steps_between_syncs >= 1 and overlap_steps >= 0: {self}.")
    bounds = (self.min_grace_window_seconds, self.max_grace_window_seconds)
    if not all(math.isfinite(v) and v >= 0 for v in bounds) or bounds[0] > bounds[1]:
      raise ValueError(f"Need finite 0 <= min_grace_window_seconds <= max_grace_window_seconds, got {bounds}.")
    if not 0 < self.grace_slack_fraction < 1:
      raise ValueError(f"grace_slack_fraction must be in (0, 1), got {self.grace_slack_fraction}.")
    if not 0 < self.ema_alpha <= 1:
      raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}.")

  @classmethod
  def from_config(cls, config: PolicyConfig, steps_between_syncs: int) -> MinimumReadyConfig:
    """Builds the settings of a `diloco_policy="minimum_ready"` run.

    `diloco_completion_mode="steps"` ends once `num_diloco_replicas * steps` learner steps are merged, i.e. after
    `steps` global batches as data-parallel training would; `"iso_tokens"` once the merged steps processed
    `diloco_target_tokens` tokens.

    Args:
      config: The run config.
      steps_between_syncs: From `fragmenter.get_streaming_schedule(config)`.
    """
    num_learners = config.num_diloco_replicas
    if config.diloco_completion_mode == "iso_tokens":
      budget = ContinuationBudget(CompletionMode.ISO_TOKENS, config.diloco_target_tokens)
    else:
      budget = ContinuationBudget(CompletionMode.LEARNER_STEPS, num_learners * config.steps)
    return cls(
        num_learners=num_learners,
        min_ready_learners=config.diloco_min_ready_learners,
        num_fragments=config.num_diloco_fragments,
        steps_between_syncs=steps_between_syncs,
        overlap_steps=config.num_communication_overlapping_steps,
        weighting_mode=WeightingMode(config.diloco_weighting_mode),
        budget=budget,
        min_grace_window_seconds=config.diloco_grace_window_min_seconds,
        max_grace_window_seconds=config.diloco_grace_window_max_seconds,
        grace_slack_fraction=config.diloco_grace_slack_fraction,
        ema_alpha=config.diloco_policy_ema_alpha,
    )

  @property
  def max_lead_steps(self) -> int:
    """Steps a learner may run past the last of its steps the syncer merged: as far as a lockstep learner runs."""
    return self.steps_between_syncs + self.overlap_steps

  @property
  def max_live_learner_messages(self) -> int:
    """Most learner -> syncer envelopes one learner has buffered at once: the M2 `HostSnapshotStore(max_snapshots=)`.

    Holds whether the syncer releases a merged envelope before or after delivering the outer step, with a startup
    handshake envelope (key `INITIAL_STEP`) held until the first merge.
    """
    return 2 + self.overlap_steps // self.steps_between_syncs


def _ema(average: float | None, sample: float, alpha: float) -> float:
  return sample if average is None else (1.0 - alpha) * average + alpha * sample


class MinimumReadySyncerPolicy(SyncerPolicyBase[ToSyncerT, ToLearnerT]):
  """Fires an outer step on the minimum quorum of fresh learner envelopes plus an adaptive grace window.

  The grace window follows Eq. 3 of the paper: `clip(gamma * (tau * step_time - sync_time), min, max)`. It starts when
  the minimum quorum is first reached for a step and is cut short once every online learner is ready. Spending a
  share of the slack the overlap leaves, rather than a share of the observed time between outer steps, keeps the
  window from collapsing: an interval-based window shrinks as outer steps get frequent, which makes them more
  frequent still, until every quorum is the minimum (the K = 1, no-grace failure of the paper's Table 5 / Fig. 6).

  * `step_time`: per learner, a moving average of the time between two of its arrivals divided by the number of
    inner steps between them (the order key delta), measured when the syncer first sees an envelope; aggregated with
    the median over online learners, which tracks the typical learner without being dragged by one straggler or by
    a rejoining learner's gap, as a mean or a maximum would, nor shrunk to the fastest learner, as a minimum would.
  * `sync_time`: a moving average of the time from a decision to the next poll, i.e. how long pulling, the outer step
    and delivery keep the syncer away (the caller polls again right after delivering, as `select_next_quorum` does).
  """

  def __init__(self, cfg: MinimumReadyConfig, channel: MailboxChannel[ToSyncerT, ToLearnerT]):
    super().__init__(cfg.num_learners, cfg.num_fragments, cfg.budget, channel)
    self._cfg = cfg
    self._grace_started: tuple[int, float] | None = None  # (pending syncer step, time its minimum quorum was reached)
    self._last_arrival: dict[int, tuple[int, float]] = {}  # learner_id -> (latest key seen, when first seen)
    self._step_time: dict[int, float] = {}  # learner_id -> moving average of seconds per inner step
    self._sync_time: float | None = None
    self._decided_at: float | None = None

  @property
  def grace_window_seconds(self) -> float:
    if not self._step_time:
      return self._cfg.min_grace_window_seconds
    step_time = float(np.median(list(self._step_time.values())))
    sync_time = 0.0 if self._sync_time is None else self._sync_time
    slack = self._cfg.overlap_steps * step_time - sync_time
    return float(
        np.clip(
            self._cfg.grace_slack_fraction * slack, self._cfg.min_grace_window_seconds, self._cfg.max_grace_window_seconds
        )
    )

  def _minimum_quorum(self, num_online: int) -> int:
    """`min_ready_learners`, resolved against the online learners; the seed needs no more than an outer step."""
    return num_online if self._cfg.min_ready_learners == 0 else self._cfg.min_ready_learners

  @property
  def _init_window_seconds(self) -> float:
    # No step time is measured at startup, so the startup quorum waits the grace window's upper bound for the others.
    return self._cfg.max_grace_window_seconds

  def _observe_arrival(self, learner_id: int, key: int, now: float) -> None:
    last = self._last_arrival.get(learner_id)
    if last is not None and key <= last[0]:
      return
    if last is not None:
      sample = max(0.0, now - last[1]) / (key - last[0])
      self._step_time[learner_id] = _ema(self._step_time.get(learner_id), sample, self._cfg.ema_alpha)
    self._last_arrival[learner_id] = (key, now)

  def _poll(self, syncer_ts: CompositeTimestamp, now: float) -> QuorumDecision[ToSyncerT] | QuorumWait:
    """Merges each ready learner's latest envelope once the quorum and grace window allow it."""
    if self._decided_at is not None:
      self._sync_time = _ema(self._sync_time, max(0.0, now - self._decided_at), self._cfg.ema_alpha)
      self._decided_at = None
    offline, epochs = self._membership()
    for learner_id in offline:  # An offline learner's arrival history would span its downtime.
      self._last_arrival.pop(learner_id, None)
      self._step_time.pop(learner_id, None)
    online = [i for i in range(self._cfg.num_learners) if i not in offline]
    # After a restore, a learner whose replay is not over joins only with the replayed envelope this quorum must merge.
    forced, replaying = self._replay_participants(completed_steps(syncer_ts.vector_ts.syncer_step), offline, epochs)
    ready = {}
    for learner_id in online:
      latest = self._channel.to_syncer[learner_id].peek_latest()
      if latest is None or latest.order_key < 0:  # Nothing yet, or only a startup handshake.
        continue
      if learner_id not in replaying or latest.order_key > replaying[learner_id]:  # Replayed ones are no arrivals.
        self._observe_arrival(learner_id, latest.order_key, now)
      if learner_id in forced:
        ready[learner_id] = forced[learner_id]
      elif learner_id not in replaying and latest.order_key > syncer_ts.vector_ts.learner_step(learner_id):
        ready[learner_id] = latest
    min_ready = self._minimum_quorum(len(online))
    if not ready or len(ready) < min_ready:
      self._grace_started = None
      return QuorumWait(deadline=None)

    pending_step = syncer_ts.vector_ts.syncer_step
    if self._grace_started is None or self._grace_started[0] != pending_step:
      self._grace_started = (pending_step, now)
    grace_start = self._grace_started[1]
    # With fewer online learners than an explicit minimum quorum, the minimum quorum is still required.
    if len(ready) < max(min_ready, len(online)):
      deadline = grace_start + self.grace_window_seconds
      if now < deadline:
        return QuorumWait(deadline=deadline)
    self._grace_started = None
    self._decided_at = now
    grace_wait_seconds = max(0.0, now - grace_start)
    # Read after the mailboxes: each merged envelope was sent in its learner's epoch read here or an earlier one.
    membership_epochs = self.membership_epochs
    return self._decide(syncer_ts, ready, self._cfg.weighting_mode, grace_wait_seconds, membership_epochs, epochs)


class MinimumReadyLearnerPolicy(LearnerPolicyBase[ToSyncerT, ToLearnerT]):
  """Sends every `steps_between_syncs` steps, applies every pending update, and stops only on the syncer's budget."""

  def __init__(self, learner_id: int, cfg: MinimumReadyConfig, channel: MailboxChannel[ToSyncerT, ToLearnerT]):
    super().__init__(learner_id, cfg.num_learners, cfg.num_fragments, cfg.budget, channel)
    self._cfg = cfg

  def should_send_after_step(self, learner_step: int) -> bool:
    return (learner_step + 1) % self._cfg.steps_between_syncs == 0

  def _num_due(self, pending: Sequence[Envelope[ToLearnerT]], learner_step: int) -> int:
    return len(pending)  # Apply everything received.

  def _may_start(self, updated_ts: CompositeTimestamp, syncer_seen_learner_step: int) -> bool:
    next_step = updated_ts.vector_ts.learner_step(self.learner_id) + 1
    return next_step - syncer_seen_learner_step <= self._cfg.max_lead_steps

  def _training_complete(self, learner_step: int, latest_syncer_ts: CompositeTimestamp) -> bool:
    # Every pending update is applied, so the latest syncer timestamp is the one the learner ends up at.
    return self._budget.is_complete(latest_syncer_ts)
