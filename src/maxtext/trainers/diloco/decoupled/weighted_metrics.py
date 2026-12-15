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

"""Sync telemetry of one Decoupled DiLoCo outer step, computed from its `QuorumDecision` alone.

Stdlib only (no JAX), so the threaded trainer and the virtual-time simulator log the same numbers from the same code.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math

from maxtext.trainers.diloco.decoupled.policy import QuorumDecision, fragment_for_syncer_step
from maxtext.trainers.diloco.decoupled.timestamps import INITIAL_STEP

LOSS_METRIC = "learning/loss"


@dataclasses.dataclass(frozen=True)
class OuterStepTelemetry:
  """What one outer step merged.

  Attributes:
    syncer_step: The outer step.
    fragment_id: The fragment it merged.
    wall_clock_seconds: When it was decided, on the caller's clock.
    cumulative_syncer_tokens: Tokens every learner processed up to its last merged step, after this outer step.
    merged_tokens: Tokens the participants processed on the fragment since they last received it.
    realized_quorum_ratio: M / K, M counting every merged envelope (zero-weight ones included).
    grace_wait_seconds: How long the syncer waited for late learners after reaching the minimum quorum.
    weighted_loss: Mean of the participants' loss metric weighted by their merge weights; None if no envelope carries
      the metric or every merge weight is 0.
    fragment_staleness_steps: Per participant, how many syncer steps separate the newest earlier update of the fragment
      from the update its copy came from when it sent the merged envelope: 0 if it trained from the newest update, P
      per update of the fragment it had not applied (the initial parameters count as the update before the first).
    outer_delta_rms: RMS of the outer delta, passed through from the outer step (which runs on device); None if not
      measured.
  """

  syncer_step: int
  fragment_id: int
  wall_clock_seconds: float
  cumulative_syncer_tokens: float
  merged_tokens: float
  realized_quorum_ratio: float
  grace_wait_seconds: float
  weighted_loss: float | None
  fragment_staleness_steps: Mapping[int, int]
  outer_delta_rms: float | None

  @property
  def max_fragment_staleness_steps(self) -> int:
    return max(self.fragment_staleness_steps.values())

  @property
  def mean_fragment_staleness_steps(self) -> float:
    return math.fsum(self.fragment_staleness_steps.values()) / len(self.fragment_staleness_steps)


def _fragment_staleness(applied_syncer_step: int, syncer_step: int, num_fragments: int) -> int:
  """`fragment_staleness_steps` of a participant that had applied the outer steps up to `applied_syncer_step`.

  It had not applied the `lag` steps after that one and before `syncer_step`. The fragment of `syncer_step` is synced
  every P steps (`fragment_for_syncer_step`), last by step `syncer_step - P`, so `lag // P` of the missed steps
  updated it.
  """
  lag = syncer_step - 1 - max(applied_syncer_step, INITIAL_STEP)
  return num_fragments * (lag // num_fragments)


def outer_step_telemetry(
    decision: QuorumDecision,
    wall_clock_seconds: float,
    num_fragments: int,
    metric_name: str = LOSS_METRIC,
    outer_delta_rms: float | None = None,
) -> OuterStepTelemetry:
  """Telemetry of `decision`, decided at `wall_clock_seconds`, in a run with `num_fragments` fragments.

  Raises:
    ValueError: if some participants' envelopes carry `metric_name` and others do not (a weighted mean over only some
      of them would be biased towards those learners), or `decision.fragment_id` is not the fragment of its step under
      `num_fragments` (staleness would be computed for another schedule).
  """
  if fragment_for_syncer_step(decision.syncer_step, num_fragments) != decision.fragment_id:
    raise ValueError(
        f"Outer step {decision.syncer_step} merged fragment {decision.fragment_id}, which is not its fragment with"
        f" num_fragments={num_fragments}."
    )
  participants = sorted(decision.participating_envelopes.items())
  losses = {
      learner_id: float(envelope.timestamp.metrics[metric_name])
      for learner_id, envelope in participants
      if envelope.timestamp.metrics is not None and metric_name in envelope.timestamp.metrics
  }
  if losses and len(losses) != len(participants):
    raise ValueError(
        f"Only learners {sorted(losses)} of the participants {[i for i, _ in participants]} report {metric_name!r}."
    )
  weight_sum = math.fsum(float(decision.weights[i]) for i in losses)
  weighted_loss = (
      math.fsum(float(decision.weights[i]) * loss for i, loss in losses.items()) / weight_sum if weight_sum > 0 else None
  )

  staleness = {
      learner_id: _fragment_staleness(envelope.timestamp.vector_ts.syncer_step, decision.syncer_step, num_fragments)
      for learner_id, envelope in participants
  }
  return OuterStepTelemetry(
      syncer_step=decision.syncer_step,
      fragment_id=decision.fragment_id,
      wall_clock_seconds=wall_clock_seconds,
      cumulative_syncer_tokens=decision.syncer_ts.cumulative_syncer_tokens,
      merged_tokens=decision.merged_tokens,
      realized_quorum_ratio=len(participants) / len(decision.weights),
      grace_wait_seconds=decision.grace_wait_seconds,
      weighted_loss=weighted_loss,
      fragment_staleness_steps=staleness,
      outer_delta_rms=outer_delta_rms,
  )
