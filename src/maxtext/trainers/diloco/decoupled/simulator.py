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

"""Discrete-event, virtual-time goodput simulator of Decoupled DiLoCo under slice failures (arXiv:2604.21428 §3.3).

The production policies (`MinimumReady*Policy`, or the lockstep `Streaming*Policy`) run unmodified over a
`SingleThreadChannel` with metadata-only envelopes (`payload=None`). The simulator owns the event queue, the virtual
clock, the learners' compute, the failure and repair process and peer recovery, and does what a trainer does around the
policies: it stamps and sends learner envelopes, releases merged envelopes once pulled, delivers
`decision.envelope_for(j)` to every learner and advances the syncer timestamp, applies updates, marks learners offline
and online (rejoining with `rejoin_from_peer`), and re-runs throttled learners after each delivery.

Failure model (§3.3, with TPU pods as the paper's slices):
* Pod interruptions are a Poisson process of rate `num_pods * interruptions_per_pod_per_day / 86400` per second
  (MTBF_cluster = MTBI / N, Eq. 4) over the pods; a hit pod leaves until it returns after an exponentiated-Weibull
  delay. A pod is out until its return has been processed: an interruption or outage reaching it at its return time
  merges with the outage it ends (an interruption then has no effect, an outage extends it).
* Every change of a learner's pods, a loss or a return, stalls that learner for `elastic_reconfig_seconds` (downsize,
  upsize). A change during a stall restarts the reconfiguration, so overlapping stalls merge.
* A learner with fewer pods steps at the same speed on a proportionally smaller batch (§3.3). A learner's token
  fraction (`SimulatorConfig.learner_token_fractions`) shrinks its batch for the whole run, as if it trained on fewer
  chips at the same step time; its token weights and its share of a token budget shrink with it.
* A learner that loses every pod loses its state and goes offline; once a pod returns it restarts (one
  reconfiguration) and copies a peer's state (`peer_recovery_seconds`). As in §E.3 the peer must have applied every
  outer step the learner's mailbox lost when it went offline (the transfer waits for one to); then the buffered
  updates bring the learner up to date. With no peer holding state left, nobody can recover (a real run restores a
  checkpoint): `SimulationResult.all_learners_lost_at` reports when that happened.

Goodput counts the tokens the syncer merged plus the work that learners still holding their state did up to the end
(what a warm-down would merge), over the tokens the fault-free cluster processes in the same time. Work a learner loses
with its state before it is merged never counts.

The tape (`SimulationResult.tape`) holds, per outer step, the decision and what the learners did since the previous one
(`LearnerEvent`s); with its header (`SimulationResult.tape_header`, the run's settings) that is everything
`replay_policy` needs to replay the run's quorums against real learners.

Time model: the policy config counts inner steps, as a trainer's does; the simulator runs the policies on policy steps
of `inner_steps_per_policy_step` inner steps (N), which must divide the send spacing and overlap (and the lockstep
step count). Sends, overlap bounds and grace windows then fall on the same inner steps for every N, and tokens accrue
continuously while a learner runs, with failures, reconfigurations and recoveries timed to the second; N only coarsens
when learners apply updates (at policy step ends) and how much unmerged work a lost learner leaves behind. N = 1 is the
exact inner-step model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import heapq
import json
import math
from typing import Literal, TypedDict

import numpy as np

from maxtext.trainers.diloco.decoupled import policy as policy_lib
from maxtext.trainers.diloco.decoupled.mailbox import SingleThreadChannel
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadyConfig, MinimumReadyLearnerPolicy
from maxtext.trainers.diloco.decoupled.minimum_ready_policy import MinimumReadySyncerPolicy
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingConfig, StreamingLearnerPolicy
from maxtext.trainers.diloco.decoupled.streaming_policy import StreamingSyncerPolicy
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, CompositeTimestampDict, INITIAL_STEP
from maxtext.trainers.diloco.decoupled.weighted_metrics import OuterStepTelemetry, outer_step_telemetry

_SECONDS_PER_DAY = 86400.0
TAPE_VERSION = 1  # Of `TapeHeader` and the records after it.
_ANY_KEY = -10  # Below every order key: `peek_all_since(_ANY_KEY)` lists a whole mailbox.


@dataclasses.dataclass(frozen=True)
class PodOutage:
  """Pods `first_pod .. first_pod + num_pods - 1` are out from `start_seconds` for `duration_seconds`.

  Learner i owns pods `i * pods_per_learner .. (i + 1) * pods_per_learner - 1`, so an outage of all of them is a
  dropout of the learner (e.g. a site outage) and an outage of some an elastic downsize.
  """

  first_pod: int
  num_pods: int
  start_seconds: float
  duration_seconds: float


@dataclasses.dataclass(frozen=True)
class SimulatorConfig:
  """Cluster, failure and time model of a simulation; the learners and their policy come from the policy config.

  Attributes:
    total_chips: Chips of the whole cluster, split evenly into pods and the pods evenly across the K learners.
    interruptions_per_pod_per_day: Mean pod interruptions per pod-day (0: fault-free).
    chips_per_pod: Chips per pod, the unit an interruption takes out (8192: a TPU7x pod).
    elastic_reconfig_seconds: Stall of a learner per elastic downsize or upsize.
    repair_scale_seconds, repair_weibull_shape, repair_weibull_exponent: Scale, shape c and exponent a of the
      exponentiated-Weibull delay until an interrupted pod returns, `F(t) = (1 - exp(-(t / scale)^c))^a` (§3.3 names
      the family, not its parameters). The defaults, a Weibull with mean 268 s and 9% of returns within 138 s, keep a
      learner from running long without a pod and a return from merging into its downsize, so the single-learner
      goodput is `exp(-rate * (downsize + upsize))`, the elastic column of the TPU7x headroom table.
    peer_recovery_seconds: Time to copy a peer's state to a restarted learner.
    inner_step_seconds: Time of one inner step of a learner at nominal speed.
    inner_steps_per_policy_step: Inner steps per policy step (N, see the module docstring); must divide the policy
      config's step counts. 1 simulates every step.
    outer_step_seconds: Time from a quorum decision until its update is delivered (pull, outer step, delivery).
    tokens_per_inner_step: Tokens of one inner step of the whole fault-free cluster (split evenly across learners).
    duration_seconds: Simulated time, unless the policy's budget completes first.
    seed: Seed of the failure process; the same seed gives the same pod interruptions and returns for every K.
    learner_slowdowns: Empty, or per learner a factor >= 1 on its step time (a straggler).
    learner_token_fractions: Empty, or per learner a factor in (0, 1] on its tokens per step for the whole run.
    outages: Scheduled pod outages, on top of the interruptions.
  """

  total_chips: int
  interruptions_per_pod_per_day: float
  chips_per_pod: int = 8192
  elastic_reconfig_seconds: float = 138.0
  repair_scale_seconds: float = 300.0
  repair_weibull_shape: float = 3.0
  repair_weibull_exponent: float = 1.0
  peer_recovery_seconds: float = 15.0
  inner_step_seconds: float = 1.0
  inner_steps_per_policy_step: int = 1
  outer_step_seconds: float = 0.0
  tokens_per_inner_step: float = 4_000_000.0
  duration_seconds: float = _SECONDS_PER_DAY
  seed: int = 0
  learner_slowdowns: tuple[float, ...] = ()
  learner_token_fractions: tuple[float, ...] = ()
  outages: tuple[PodOutage, ...] = ()

  def __post_init__(self):
    if self.total_chips < 1 or self.chips_per_pod < 1 or self.total_chips % self.chips_per_pod:
      raise ValueError(f"total_chips ({self.total_chips}) must be a positive multiple of chips_per_pod.")
    positive = (self.repair_scale_seconds, self.repair_weibull_shape, self.repair_weibull_exponent)
    positive += (self.inner_step_seconds, self.tokens_per_inner_step, self.duration_seconds)
    non_negative = (self.interruptions_per_pod_per_day, self.elastic_reconfig_seconds, self.peer_recovery_seconds)
    non_negative += (self.outer_step_seconds,)
    if not all(math.isfinite(v) and v > 0 for v in positive) or not all(
        math.isfinite(v) and v >= 0 for v in non_negative
    ):
      raise ValueError(f"Durations, rates and token counts must be finite and non-negative (scales positive): {self}.")
    if self.inner_steps_per_policy_step < 1 or not all(math.isfinite(s) and s >= 1 for s in self.learner_slowdowns):
      raise ValueError("inner_steps_per_policy_step and every learner slowdown must be finite and >= 1.")
    if not all(0 < f <= 1 for f in self.learner_token_fractions):  # False for NaN.
      raise ValueError(f"Every learner token fraction must be in (0, 1]: {self.learner_token_fractions}.")
    for outage in self.outages:
      if outage.num_pods < 1 or outage.first_pod < 0 or outage.first_pod + outage.num_pods > self.num_pods:
        raise ValueError(f"{outage} must lie within the cluster's {self.num_pods} pods.")
      if outage.start_seconds < 0 or outage.duration_seconds <= 0:
        raise ValueError(f"{outage} needs start_seconds >= 0 and duration_seconds > 0.")

  @property
  def num_pods(self) -> int:
    return self.total_chips // self.chips_per_pod


class TapeHeader(TypedDict):
  """First line of a tape file: the settings of the simulated run, which a replaying run must share.

  `steps_between_syncs` and `overlap_steps` count inner steps, as the policy config does; `token_fractions` holds every
  learner's static token fraction (`SimulatorConfig.learner_token_fractions`, 1 when not set).
  """

  version: int
  num_learners: int
  num_fragments: int
  steps_between_syncs: int
  overlap_steps: int
  inner_steps_per_policy_step: int
  token_fractions: list[float]
  seed: int


class ApplyEvent(TypedDict):
  """Learner `learner`, after its step `learner_step`, applied the outer steps up to `syncer_step` (in one receive)."""

  kind: Literal["apply"]
  learner: int
  learner_step: int
  syncer_step: int


class OfflineEvent(TypedDict):
  """Learner `learner` lost its state after its step `learner_step`; the step under way, if any, is lost too."""

  kind: Literal["offline"]
  learner: int
  learner_step: int


class OnlineEvent(TypedDict):
  """Learner `learner` copied learner `donor`'s state and rejoined (`policy.rejoin_from_peer`).

  The donor's state: after its step `donor_learner_step`, with the outer steps up to `donor_syncer_step` applied, in its
  life `donor_rejoins` (how many times it had rejoined itself; a rejoined learner's step numbers restart from its last
  merged step). `merged_syncer_step` is the newest outer step decided at the time (-1: none), whose `syncer_ts` the
  rejoined timestamp is built from.
  """

  kind: Literal["online"]
  learner: int
  donor: int
  donor_rejoins: int
  donor_learner_step: int
  donor_syncer_step: int
  merged_syncer_step: int


class TokensEvent(TypedDict):
  """Learner `learner`'s step `learner_step` processed `token_fraction` of a full-batch step's tokens, and so do its later
  steps until the next such event (pods lost or returned; recorded when the fraction changes, starting from the
  header's static one, and carried across a rejoin)."""

  kind: Literal["tokens"]
  learner: int
  learner_step: int
  token_fraction: float


LearnerEvent = ApplyEvent | OfflineEvent | OnlineEvent | TokensEvent


class TapeRecord(TypedDict):
  """JSON form of one outer step: the decision a replay repeats, and what learners did since the previous outer step.

  The outer step's index and fragment are `syncer_ts`'s syncer entry and `fragment_id`; each participant's merged
  envelope is the one of the learner step its clock entry holds. Learner steps count the simulator's policy steps (inner
  steps when `inner_steps_per_policy_step` is 1). Events after the last outer step are not recorded.
  """

  wall_clock_seconds: float
  syncer_ts: CompositeTimestampDict  # Clock entry i: the step of learner i's merged envelope.
  participants: list[int]
  weights: list[float]
  merged_tokens: float
  grace_wait_seconds: float
  learner_events: list[LearnerEvent]  # In the order they happened.


@dataclasses.dataclass(frozen=True)
class SimulationResult:
  """Outcome of a simulation.

  Attributes:
    end_seconds: When the simulation ended (the duration, or when the policy's budget completed).
    token_goodput: Tokens merged by the syncer or held by learners that kept their state (see the module docstring),
      over the fault-free cluster's tokens in `end_seconds`.
    telemetry: Per outer step, from `weighted_metrics.outer_step_telemetry`.
    tape: Per outer step, the decision in JSON form.
    tape_header: The settings of the run, which a replay must share.
    learner_steps: Policy steps each learner completed.
    learner_blocked_seconds: Per learner, time spent waiting on the syncer (the overlap bound).
    max_updates_applied_at_once: Most syncer updates a learner applied in one receive (> 1: it caught up).
    max_live_learner_messages: Most envelopes any learner -> syncer mailbox held at once.
    num_interruptions: Interruptions that took out a pod.
    recovery_seconds: Per peer recovery, the time from losing its state until the learner rejoined.
    all_learners_lost_at: When every learner had lost its state, so none could recover any more; None if never.
  """

  end_seconds: float
  token_goodput: float
  telemetry: tuple[OuterStepTelemetry, ...]
  tape: tuple[TapeRecord, ...]
  tape_header: TapeHeader
  learner_steps: tuple[int, ...]
  learner_blocked_seconds: tuple[float, ...]
  max_updates_applied_at_once: int
  max_live_learner_messages: int
  num_interruptions: int
  recovery_seconds: tuple[float, ...]
  all_learners_lost_at: float | None

  def _telemetry_mean(self, field: str) -> float:
    if not self.telemetry:
      raise ValueError(f"No outer step ran, so there is no mean {field}.")
    return float(np.mean([getattr(t, field) for t in self.telemetry]))

  @property
  def mean_quorum_ratio(self) -> float:
    """Mean realized M / K over the outer steps; raises ValueError if none ran."""
    return self._telemetry_mean("realized_quorum_ratio")

  @property
  def mean_grace_wait_seconds(self) -> float:
    """Mean grace wait over the outer steps; raises ValueError if none ran."""
    return self._telemetry_mean("grace_wait_seconds")

  @property
  def peer_recoveries(self) -> int:
    return len(self.recovery_seconds)


def check_tape_version(header: Mapping[str, object]) -> None:
  """Raises ValueError unless `header` is a `TapeHeader` of `TAPE_VERSION`."""
  if "version" not in header:
    raise ValueError(f"Unsupported tape version: no header line (version {TAPE_VERSION} tapes start with one).")
  if header["version"] != TAPE_VERSION:
    raise ValueError(f"Unsupported tape version {header['version']!r}; this code reads version {TAPE_VERSION}.")


def save_tape_jsonl(header: TapeHeader, tape: Sequence[TapeRecord], path: str) -> None:
  """Writes `header`, then one record per line."""
  with open(path, "w", encoding="utf-8") as f:
    for line in (header, *tape):
      f.write(json.dumps(line) + "\n")


def load_tape_jsonl(path: str) -> tuple[TapeHeader, list[TapeRecord]]:
  """Reads a tape written by `save_tape_jsonl`.

  Raises:
    ValueError: if the file is empty or does not start with a header of `TAPE_VERSION`.
  """
  with open(path, encoding="utf-8") as f:
    lines = [json.loads(line) for line in f]
  if not lines:
    raise ValueError(f"The tape file {path} is empty.")
  check_tape_version(lines[0])
  return lines[0], lines[1:]


@dataclasses.dataclass
class _Learner:
  """A learner's trainer-side state; time fields are in virtual seconds."""

  policy: policy_lib.LearnerPolicyBase
  ts: CompositeTimestamp
  seen: int  # `syncer_seen_learner_step` of the last receive.
  pods: int  # Pods currently in.
  step_seconds: float  # Running time of one policy step.
  token_fraction: float  # Share of its full batch it trains on whatever its pods.
  recorded_fraction: float  # Token fraction of its steps as of the last `TokensEvent` (or the static one).
  stalled_until: float = 0.0
  lost_state_at: float | None = None  # Set while offline (no state) until the learner rejoins.
  lost_through: int = INITIAL_STEP  # The newest outer step its mailbox held when it lost its state.
  restarting: bool = False  # A restart or peer recovery is under way.
  blocked_since: float | None = None
  in_step: bool = False  # A policy step is under way (running, or paused by a stall).
  remaining: float = 0.0  # Running time left in the current policy step.
  running_since: float | None = None
  step_tokens: float = 0.0  # Tokens accrued in the current policy step.
  steps: int = 0
  blocked_seconds: float = 0.0
  step_epoch: int = 0  # Invalidates a scheduled step end once the learner pauses.
  life_epoch: int = 0  # Invalidates a scheduled restart or recovery once the learner loses its pods again.
  rejoins: int = 0  # Peer recoveries it rejoined from, i.e. which of its lives it is in.


def _in_policy_steps(
    policy_cfg: MinimumReadyConfig | StreamingConfig, inner_steps: int
) -> MinimumReadyConfig | StreamingConfig:
  """`policy_cfg`, whose step counts are inner steps, with step counts in policy steps of `inner_steps` inner steps."""
  counts = {"steps_between_syncs": policy_cfg.steps_between_syncs, "overlap_steps": policy_cfg.overlap_steps}
  if isinstance(policy_cfg, StreamingConfig):
    counts["num_inner_steps"] = policy_cfg.num_inner_steps
  if any(count % inner_steps for count in counts.values()):
    raise ValueError(
        f"inner_steps_per_policy_step ({inner_steps}) must divide the policy's step counts {counts}, or policy steps"
        " would send and bound the overlap at other times than inner steps."
    )
  scaled: dict[str, int | policy_lib.ContinuationBudget] = {k: count // inner_steps for k, count in counts.items()}
  if isinstance(policy_cfg, MinimumReadyConfig) and policy_cfg.budget.mode is policy_lib.CompletionMode.LEARNER_STEPS:
    scaled["budget"] = dataclasses.replace(policy_cfg.budget, target=policy_cfg.budget.target / inner_steps)
  return dataclasses.replace(policy_cfg, **scaled)


class _Simulation:
  """One run; `simulate` is the entry point."""

  def __init__(self, cfg: SimulatorConfig, policy_cfg: MinimumReadyConfig | StreamingConfig):
    num_learners = policy_cfg.num_learners
    if cfg.num_pods % num_learners:
      raise ValueError(f"{cfg.num_pods} pods cannot be split evenly across {num_learners} learners.")
    slowdowns = cfg.learner_slowdowns or (1.0,) * num_learners
    token_fractions = cfg.learner_token_fractions or (1.0,) * num_learners
    for name, values in (("learner_slowdowns", slowdowns), ("learner_token_fractions", token_fractions)):
      if len(values) != num_learners:
        raise ValueError(f"{name} must have one entry per learner ({num_learners}): {values}.")
    self._tape_header = TapeHeader(
        version=TAPE_VERSION,
        num_learners=num_learners,
        num_fragments=policy_cfg.num_fragments,
        steps_between_syncs=policy_cfg.steps_between_syncs,
        overlap_steps=policy_cfg.overlap_steps,
        inner_steps_per_policy_step=cfg.inner_steps_per_policy_step,
        token_fractions=[float(f) for f in token_fractions],
        seed=cfg.seed,
    )
    policy_cfg = _in_policy_steps(policy_cfg, cfg.inner_steps_per_policy_step)
    self._cfg = cfg
    self._num_learners = num_learners
    self._num_fragments = policy_cfg.num_fragments
    self._pods_per_learner = cfg.num_pods // num_learners
    self._channel = SingleThreadChannel(num_learners)
    if isinstance(policy_cfg, MinimumReadyConfig):
      self._syncer = MinimumReadySyncerPolicy(policy_cfg, self._channel)
      policies = [MinimumReadyLearnerPolicy(i, policy_cfg, self._channel) for i in range(num_learners)]
    else:
      self._syncer = StreamingSyncerPolicy(policy_cfg, self._channel)
      policies = [StreamingLearnerPolicy(i, policy_cfg, self._channel) for i in range(num_learners)]
    step_seconds = cfg.inner_steps_per_policy_step * cfg.inner_step_seconds
    self._learners = [
        _Learner(
            policy=p,
            # As the trainer's: every learner of the run starts acknowledged by the syncer.
            ts=policy_lib.startup_learner_timestamp(num_learners, p.learner_id, self._num_fragments),
            seen=INITIAL_STEP,
            pods=self._pods_per_learner,
            step_seconds=step_seconds * slowdowns[p.learner_id],
            token_fraction=token_fractions[p.learner_id],
            recorded_fraction=token_fractions[p.learner_id],
        )
        for p in policies
    ]
    self._syncer_ts = policy_lib.initial_syncer_timestamp(num_learners)  # After the last delivered outer step.
    self._merged_ts = self._syncer_ts  # After the last decided one, which may still be in flight.
    self._in_flight: policy_lib.QuorumDecision | None = None
    self._grace_deadline: float | None = None
    self._pod_out_until = [-math.inf] * cfg.num_pods
    self._rng = np.random.default_rng(cfg.seed)
    self._events: list[tuple[float, int, Callable[[float], None]]] = []
    self._seq = 0
    self._end: float | None = None
    self._telemetry: list[OuterStepTelemetry] = []
    self._tape: list[TapeRecord] = []
    self._learner_events: list[LearnerEvent] = []  # Since the last outer step.
    self._recovery_seconds: list[float] = []
    self._awaiting_donor: set[int] = set()  # Restarted learners waiting for a peer that can bring them up to date.
    self._all_lost_at: float | None = None
    self._num_interruptions = 0
    self._max_applied = 0
    self._max_live = 0

  def _push(self, time: float, handler: Callable[..., None], *args: int | PodOutage) -> None:
    """Schedules `handler(*args, time)`."""
    # The sequence number keeps simultaneous events in scheduling order, which makes runs deterministic, and means
    # handlers are never compared.
    heapq.heappush(self._events, (time, self._seq, functools.partial(handler, *args)))
    self._seq += 1

  def run(self) -> SimulationResult:
    """Processes events in time order until the duration elapses or the syncer completes its budget."""
    cfg = self._cfg
    if cfg.interruptions_per_pod_per_day > 0:
      self._push(self._next_interruption(0.0), self._on_interruption)
    for outage in cfg.outages:
      self._push(outage.start_seconds, self._on_outage, outage)
    for learner_id in range(self._num_learners):
      self._learner_turn(learner_id, 0.0)
    while self._events and self._end is None:
      now, _, handler = heapq.heappop(self._events)
      if now > cfg.duration_seconds:
        break
      handler(now)
    end = cfg.duration_seconds if self._end is None else self._end
    useful_tokens = 0.0
    for learner_id, s in enumerate(self._learners):
      if s.lost_state_at is None:  # Its processed work, the current step's included, would be merged by a warm-down.
        self._pause(s, end)
        useful_tokens += s.ts.total_tokens[learner_id] + s.step_tokens
      else:
        useful_tokens += self._merged_ts.total_tokens[learner_id]
    ideal_tokens = cfg.tokens_per_inner_step * end / cfg.inner_step_seconds
    return SimulationResult(
        end_seconds=end,
        token_goodput=useful_tokens / ideal_tokens,
        telemetry=tuple(self._telemetry),
        tape=tuple(self._tape),
        tape_header=self._tape_header,
        learner_steps=tuple(s.steps for s in self._learners),
        learner_blocked_seconds=tuple(
            s.blocked_seconds + (0.0 if s.blocked_since is None else end - s.blocked_since) for s in self._learners
        ),
        max_updates_applied_at_once=self._max_applied,
        max_live_learner_messages=self._max_live,
        num_interruptions=self._num_interruptions,
        recovery_seconds=tuple(self._recovery_seconds),
        all_learners_lost_at=self._all_lost_at,
    )

  # Failures and pods.

  def _next_interruption(self, now: float) -> float:
    rate = self._cfg.num_pods * self._cfg.interruptions_per_pod_per_day / _SECONDS_PER_DAY
    return now + self._rng.exponential(1.0 / rate)

  def _on_interruption(self, now: float) -> None:
    """Takes a uniformly drawn pod out (if it is in) and schedules the next interruption."""
    self._push(self._next_interruption(now), self._on_interruption)
    pod = int(self._rng.integers(self._cfg.num_pods))
    # Drawn even when the pod is already out, so the random stream (hence the failures) is the same for every K.
    u = self._rng.random()
    cfg = self._cfg
    delay = cfg.repair_scale_seconds * (-math.log1p(-(u ** (1.0 / cfg.repair_weibull_exponent)))) ** (
        1.0 / cfg.repair_weibull_shape
    )
    if self._pod_out_until[pod] < now:
      self._num_interruptions += 1
      self._take_pod_out(pod, now + delay, now)

  def _on_outage(self, outage: PodOutage, now: float) -> None:
    for pod in range(outage.first_pod, outage.first_pod + outage.num_pods):
      self._take_pod_out(pod, now + outage.duration_seconds, now)

  def _take_pod_out(self, pod: int, until: float, now: float) -> None:
    was_in = self._pod_out_until[pod] < now  # A return due now but not processed yet merges into this outage.
    self._pod_out_until[pod] = max(self._pod_out_until[pod], until)
    self._push(self._pod_out_until[pod], self._on_pod_return, pod)
    if was_in:
      self._change_pods(pod // self._pods_per_learner, -1, now)

  def _on_pod_return(self, pod: int, now: float) -> None:
    if self._pod_out_until[pod] != now:  # Superseded by a later return time, or already returned.
      return
    self._pod_out_until[pod] = -math.inf
    self._change_pods(pod // self._pods_per_learner, 1, now)

  def _change_pods(self, learner_id: int, delta: int, now: float) -> None:
    """Applies a pod loss (-1) or return (+1): an elastic reconfiguration, losing the learner's state, or a restart."""
    s = self._learners[learner_id]
    self._pause(s, now)
    s.pods += delta
    if s.lost_state_at is not None:
      if s.pods == 0:  # The pods a restart was using are gone again.
        s.restarting = False
        s.life_epoch += 1
        self._awaiting_donor.discard(learner_id)
      elif not s.restarting:
        s.restarting = True
        self._push(now + self._cfg.elastic_reconfig_seconds, self._on_restarted, learner_id, s.life_epoch)
    elif s.pods == 0:
      self._lose_state(learner_id, now)
    else:
      s.stalled_until = max(s.stalled_until, now + self._cfg.elastic_reconfig_seconds)
      self._push(s.stalled_until, self._on_stall_end, learner_id)

  def _on_stall_end(self, learner_id: int, now: float) -> None:
    self._resume(self._learners[learner_id], learner_id, now)

  # Learner compute.

  def _full_step_tokens(self) -> float:
    """Tokens of one policy step of a learner on its share of the global batch."""
    return self._cfg.tokens_per_inner_step / self._num_learners * self._cfg.inner_steps_per_policy_step

  def _rate(self, s: _Learner) -> float:
    """Tokens per running second: a full-batch step's, shrunk by the learner's token fraction and missing pods."""
    return self._full_step_tokens() * s.token_fraction * s.pods / self._pods_per_learner / s.step_seconds

  def _resume(self, s: _Learner, learner_id: int, now: float) -> None:
    if s.in_step and s.running_since is None and s.lost_state_at is None and now >= s.stalled_until:
      s.running_since = now
      self._push(now + s.remaining, self._on_step_end, learner_id, s.step_epoch)

  def _pause(self, s: _Learner, now: float) -> None:
    if s.running_since is not None:
      elapsed = now - s.running_since
      s.step_tokens += elapsed * self._rate(s)
      s.remaining = max(0.0, s.remaining - elapsed)  # A pause right at the step's end leaves 0 to run, not less.
      s.running_since = None
      s.step_epoch += 1

  def _on_step_end(self, learner_id: int, epoch: int, now: float) -> None:
    """Completes a policy step (unless the learner paused since it was scheduled): stamp, send, poll, receive."""
    s = self._learners[learner_id]
    if epoch != s.step_epoch:
      return
    self._pause(s, now)
    s.in_step, s.steps = False, s.steps + 1
    s.ts = policy_lib.after_learner_step(s.ts, learner_id, s.step_tokens)
    fraction = s.step_tokens / self._full_step_tokens()
    # A step resumed at an arbitrary time accrues its tokens with rounding error, which is not a change of batch.
    if not math.isclose(fraction, s.recorded_fraction, rel_tol=1e-9):
      s.recorded_fraction = fraction
      self._learner_events.append(
          TokensEvent(
              kind="tokens",
              learner=learner_id,
              learner_step=s.ts.vector_ts.learner_step(learner_id),
              token_fraction=fraction,
          )
      )
    s.step_tokens = 0.0
    if s.policy.should_send_after_step(s.ts.vector_ts.learner_step(learner_id)):
      mailbox = self._channel.to_syncer[learner_id]
      mailbox.put(policy_lib.learner_envelope(learner_id, s.ts))
      self._max_live = max(self._max_live, len(mailbox.peek_all_since(_ANY_KEY)))
      self._poll_syncer(now)
    self._learner_turn(learner_id, now)

  def _learner_turn(self, learner_id: int, now: float) -> bool:
    """Receives and applies syncer updates, then starts the next step or waits; False if it needs a peer recovery."""
    s = self._learners[learner_id]
    result = s.policy.recv_syncer_updates(s.ts, s.seen)
    if result.needs_peer_recovery:
      self._lose_state(learner_id, now)
      s.restarting = True
      self._push(now, self._on_restarted, learner_id, s.life_epoch)  # Its pods are fine: recover without a restart.
      return False
    self._max_applied = max(self._max_applied, len(result.updates_to_apply))
    if result.updates_to_apply:
      self._learner_events.append(
          ApplyEvent(
              kind="apply",
              learner=learner_id,
              learner_step=s.ts.vector_ts.learner_step(learner_id),
              syncer_step=result.updates_to_apply[-1].order_key,
          )
      )
    s.ts, s.seen = result.updated_ts, result.syncer_seen_learner_step
    if result.may_start_next_step:
      if s.blocked_since is not None:
        s.blocked_seconds += now - s.blocked_since
        s.blocked_since = None
      s.in_step, s.remaining = True, s.step_seconds
      self._resume(s, learner_id, now)
    elif not result.training_complete and s.blocked_since is None:
      s.blocked_since = now
    if result.updates_to_apply:  # It may now be recent enough to serve a waiting recovery.
      self._serve_waiting_recoveries(now)
    return True

  # Losing and recovering a learner's state.

  def _lose_state(self, learner_id: int, now: float) -> None:
    """Takes the learner offline as a trainer does when it fails: excluded from quorums, its mailboxes reset."""
    s = self._learners[learner_id]
    self._pause(s, now)
    if s.blocked_since is not None:
      s.blocked_seconds += now - s.blocked_since
      s.blocked_since = None
    self._learner_events.append(
        OfflineEvent(kind="offline", learner=learner_id, learner_step=s.ts.vector_ts.learner_step(learner_id))
    )
    # Every delivered outer step went to its mailbox, which the reset clears: a donor must have applied the newest.
    s.lost_state_at, s.lost_through = now, self._syncer_ts.vector_ts.syncer_step
    s.in_step, s.step_tokens = False, 0.0  # The step under way is lost too.
    if self._all_lost_at is None and all(learner.lost_state_at is not None for learner in self._learners):
      self._all_lost_at = now
    self._syncer.mark_learner_offline(learner_id)
    self._channel.reset_participant(learner_id)  # Its staged envelopes and buffered updates died with it.
    self._poll_syncer(now)  # The learners still online may already form a quorum.

  def _donor(self, learner_id: int) -> int | None:
    """The most up-to-date peer holding state that has applied every outer step the learner's mailbox lost, if any."""
    lost_through = self._learners[learner_id].lost_through
    donors = [
        j
        for j, d in enumerate(self._learners)
        if j != learner_id and d.lost_state_at is None and max(d.ts.vector_ts.syncer_step, INITIAL_STEP) >= lost_through
    ]
    return max(donors, key=lambda j: self._learners[j].ts.vector_ts.syncer_step) if donors else None

  def _on_restarted(self, learner_id: int, epoch: int, now: float) -> None:
    if epoch == self._learners[learner_id].life_epoch:
      self._start_recovery(learner_id, now)

  def _start_recovery(self, learner_id: int, now: float) -> None:
    """Starts copying a peer's state, or waits for a peer recent enough (re-checked whenever a learner applies)."""
    if self._donor(learner_id) is None:
      self._awaiting_donor.add(learner_id)
    else:
      self._push(
          now + self._cfg.peer_recovery_seconds, self._on_recovered, learner_id, self._learners[learner_id].life_epoch
      )

  def _serve_waiting_recoveries(self, now: float) -> None:
    for learner_id in sorted(self._awaiting_donor):
      if self._donor(learner_id) is not None:
        self._awaiting_donor.discard(learner_id)
        self._start_recovery(learner_id, now)

  def _on_recovered(self, learner_id: int, epoch: int, now: float) -> None:
    """Ends a peer recovery: the learner adopts a peer's state at this time, rejoins and resumes."""
    s = self._learners[learner_id]
    if epoch != s.life_epoch:
      return
    donor = self._donor(learner_id)
    if donor is None:  # Every suitable peer lost its state during the transfer.
      self._awaiting_donor.add(learner_id)
      return
    # The syncer's newest timestamp, so that the rejoined clock and total cover an outer step still in flight too.
    donor_ts = self._learners[donor].ts
    s.ts, s.seen = policy_lib.rejoin_from_peer(donor_ts, learner_id, self._merged_ts)
    self._learner_events.append(
        OnlineEvent(
            kind="online",
            learner=learner_id,
            donor=donor,
            donor_rejoins=self._learners[donor].rejoins,
            donor_learner_step=donor_ts.vector_ts.learner_step(donor),
            donor_syncer_step=donor_ts.vector_ts.syncer_step,
            merged_syncer_step=self._merged_ts.vector_ts.syncer_step,
        )
    )
    s.rejoins += 1
    lost_at = s.lost_state_at
    s.lost_state_at, s.restarting, s.stalled_until = None, False, now
    self._syncer.mark_learner_online(learner_id)
    if self._learner_turn(learner_id, now):
      self._recovery_seconds.append(now - lost_at)
      self._serve_waiting_recoveries(now)
    else:
      s.lost_state_at = lost_at  # The attempt failed: the outage goes on.
    self._poll_syncer(now)

  # Syncer.

  def _poll_syncer(self, now: float) -> None:
    """Asks the syncer policy for an outer step; starts it, or schedules a poll at the grace deadline."""
    if self._in_flight is not None:  # The syncer is busy with an outer step; it polls again on delivery.
      return
    result = self._syncer.try_form_quorum(self._syncer_ts, now)
    if isinstance(result, policy_lib.QuorumWait):
      if result.deadline is not None and result.deadline != self._grace_deadline:
        self._grace_deadline = result.deadline
        self._push(result.deadline, self._poll_syncer)
      return
    # With payload=None the fragments are pulled at once, so the merged envelopes can be released right away.
    self._syncer.release_consumed(result)
    self._merged_ts = result.syncer_ts
    self._telemetry.append(outer_step_telemetry(result, now, self._num_fragments))
    self._tape.append(
        TapeRecord(
            wall_clock_seconds=now,
            syncer_ts=result.syncer_ts.to_dict(),
            participants=sorted(result.participating_envelopes),
            weights=[float(w) for w in result.weights],
            merged_tokens=result.merged_tokens,
            grace_wait_seconds=result.grace_wait_seconds,
            learner_events=self._learner_events,
        )
    )
    self._learner_events = []
    self._in_flight = result
    self._push(now + self._cfg.outer_step_seconds, self._on_deliver)

  def _on_deliver(self, now: float) -> None:
    """Delivers the outer step to every learner, advances the syncer clock, re-runs throttled learners and polls."""
    decision, self._in_flight = self._in_flight, None
    for learner_id in range(self._num_learners):  # Offline learners too: a rejoining learner catches up from these.
      self._channel.to_learner[learner_id].put(decision.envelope_for(learner_id))
    self._syncer_ts = decision.syncer_ts
    if self._syncer.is_complete(self._syncer_ts):
      self._end = now
      return
    for learner_id, s in enumerate(self._learners):
      if s.blocked_since is not None:
        self._learner_turn(learner_id, now)
    self._poll_syncer(now)


def simulate(cfg: SimulatorConfig, policy_cfg: MinimumReadyConfig | StreamingConfig) -> SimulationResult:
  """Simulates `policy_cfg.num_learners` learners on `cfg.total_chips` chips under `cfg`'s failures."""
  return _Simulation(cfg, policy_cfg).run()
