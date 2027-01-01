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

"""Streaming fragment scheduling and learner policy for Decoupled DiLoCo.

Provides host-side configuration, underflow-safe fragment sync predicates,
non-overlapping extraction/application window scheduling, and a concrete
`StreamingLearnerPolicy` integrating with `CompositeTimestamp` and
`TokenCounters`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from maxtext.trainers.diloco.utils.policy import LearnerPolicy
from maxtext.trainers.diloco.utils.timestamps import CompositeTimestamp
from maxtext.trainers.diloco.utils.weighted_metrics import TokenCounters


def _as_host_int(value: Any, *, field_name: str) -> int:
  """Converts a Python/NumPy integer scalar to `int`, rejecting bools and JAX values."""
  cls_module = getattr(type(value), "__module__", "")
  if cls_module == "jax" or cls_module.startswith("jax.") or cls_module.startswith("jaxlib"):
    raise TypeError(f"{field_name} must be a Python or NumPy integer (no JAX arrays), got {type(value).__name__}.")
  if isinstance(value, bool):
    raise TypeError(f"{field_name} must be an integer, got bool ({value!r}).")
  if isinstance(value, (int, np.integer)):
    return int(value)
  raise TypeError(f"{field_name} must be a Python or NumPy integer, got {type(value).__name__}.")


@dataclass(frozen=True)
class StreamingConfig:
  """Configuration for overlapped streaming fragment synchronization.

  Enforces the non-overlapping window invariant:
    `1 <= num_overlap_steps <= sync_cycle_length`
  so that any fragment extracted at `extract_step` is applied at
  `extract_step + num_overlap_steps` strictly after extraction and no later
  than the next extraction of the same fragment
  (`extract_step + sync_cycle_length`).
  """

  sync_cycle_length: int
  num_overlap_steps: int
  num_fragments: int = 1

  def __post_init__(self) -> None:
    cycle = _as_host_int(self.sync_cycle_length, field_name="sync_cycle_length")
    overlap = _as_host_int(self.num_overlap_steps, field_name="num_overlap_steps")
    frags = _as_host_int(self.num_fragments, field_name="num_fragments")
    if frags < 1:
      raise ValueError(f"num_fragments must be >= 1, got {frags}.")
    if cycle < 1:
      raise ValueError(f"sync_cycle_length must be >= 1, got {cycle}.")
    if overlap < 1 or overlap > cycle:
      raise ValueError(
          f"num_overlap_steps ({overlap}) must satisfy 1 <= num_overlap_steps <= sync_cycle_length ({cycle})."
      )
    object.__setattr__(self, "sync_cycle_length", cycle)
    object.__setattr__(self, "num_overlap_steps", overlap)
    object.__setattr__(self, "num_fragments", frags)


def apply_step(cfg: StreamingConfig, extract_step: int) -> int:
  """Returns the learner step at which a fragment extracted at `extract_step` is applied.

  Satisfies `extract_step < apply_step(cfg, extract_step) <= extract_step + cfg.sync_cycle_length`.

  Args:
    cfg: Validated `StreamingConfig`.
    extract_step: Non-negative learner step at which the fragment was extracted.

  Returns:
    `extract_step + cfg.num_overlap_steps`.
  """
  if not isinstance(cfg, StreamingConfig):
    raise TypeError(f"cfg must be a StreamingConfig, got {type(cfg).__name__}.")
  step = _as_host_int(extract_step, field_name="extract_step")
  if step < 0:
    raise ValueError(f"extract_step must be >= 0, got {step}.")
  return step + cfg.num_overlap_steps


def should_sync_fragment(step: int | np.integer, delay: int | np.integer, sync_period: int | np.integer) -> bool:
  """Underflow-safe predicate for whether a fragment should sync at `step`.

  Evaluates `step > delay and (step - delay) % sync_period == 0` using exact
  non-wrapping comparison before subtraction, avoiding unsigned integer
  underflow when `step <= delay` (e.g. `step=1, delay=2, sync_period=3 -> False`
  even when inputs are `np.uint32`).

  Args:
    step: Current non-negative training step.
    delay: Non-negative initial delay before the fragment's first sync cycle.
    sync_period: Strictly positive period between consecutive syncs of the fragment.

  Returns:
    True iff `step > delay` and `(step - delay)` is a positive multiple of `sync_period`.

  Raises:
    TypeError: If any argument is a bool, JAX array, or non-integer.
    ValueError: If `step < 0`, `delay < 0`, or `sync_period <= 0`.
  """
  step_i = _as_host_int(step, field_name="step")
  delay_i = _as_host_int(delay, field_name="delay")
  period_i = _as_host_int(sync_period, field_name="sync_period")
  if step_i < 0:
    raise ValueError(f"step must be >= 0, got {step_i}.")
  if delay_i < 0:
    raise ValueError(f"delay must be >= 0, got {delay_i}.")
  if period_i <= 0:
    raise ValueError(f"sync_period must be > 0, got {period_i}.")
  return step_i > delay_i and (step_i - delay_i) % period_i == 0


class StreamingLearnerPolicy(LearnerPolicy):
  """Learner policy scheduling non-overlapping streaming fragment sync windows.

  Tracks per-fragment in-flight windows `(extract_step, apply_step)` over a
  `StreamingConfig`, prevents concurrent outer steps on the same fragment, and
  optionally integrates with `TokenCounters` and `CompositeTimestamp`.
  """

  def __init__(
      self,
      config: StreamingConfig,
      learner_id: int = 0,
      token_counters: TokenCounters | None = None,
      fragment_delays: Sequence[int] | None = None,
  ) -> None:
    if not isinstance(config, StreamingConfig):
      raise TypeError(f"config must be a StreamingConfig, got {type(config).__name__}.")
    lid = _as_host_int(learner_id, field_name="learner_id")
    if lid < 0:
      raise ValueError(f"learner_id must be >= 0, got {lid}.")
    if token_counters is not None:
      if not isinstance(token_counters, TokenCounters):
        raise TypeError(f"token_counters must be a TokenCounters or None, got {type(token_counters).__name__}.")
      if lid >= token_counters.num_learners:
        raise ValueError(f"learner_id ({lid}) out of range [0, {token_counters.num_learners}).")
      if token_counters.num_fragments != config.num_fragments:
        raise ValueError(
            f"token_counters.num_fragments ({token_counters.num_fragments}) must match "
            f"config.num_fragments ({config.num_fragments})."
        )

    if fragment_delays is None:
      delays = tuple((f * config.sync_cycle_length) // config.num_fragments for f in range(config.num_fragments))
    else:
      delays = tuple(_as_host_int(d, field_name="fragment_delays") for d in fragment_delays)
      if len(delays) != config.num_fragments:
        raise ValueError(
            f"fragment_delays length ({len(delays)}) must match config.num_fragments ({config.num_fragments})."
        )
      for f, d in enumerate(delays):
        if d < 0:
          raise ValueError(f"fragment_delays[{f}] must be >= 0, got {d}.")

    self._config = config
    self._learner_id = lid
    self._token_counters = token_counters
    self._fragment_delays = delays
    # Maps fragment_idx -> (extract_step, scheduled_apply_step) for active outer steps.
    self._in_flight: dict[int, tuple[int, int]] = {}

  @property
  def config(self) -> StreamingConfig:
    return self._config

  @property
  def learner_id(self) -> int:
    return self._learner_id

  @property
  def token_counters(self) -> TokenCounters | None:
    return self._token_counters

  @property
  def fragment_delays(self) -> tuple[int, ...]:
    return self._fragment_delays

  def _validate_fragment_idx(self, fragment_idx: int) -> int:
    fidx = _as_host_int(fragment_idx, field_name="fragment_idx")
    if not 0 <= fidx < self._config.num_fragments:
      raise ValueError(f"fragment_idx ({fidx}) out of range [0, {self._config.num_fragments}).")
    return fidx

  def fragment_delay(self, fragment_idx: int) -> int:
    """Returns the initial sync delay configured for `fragment_idx`."""
    return self._fragment_delays[self._validate_fragment_idx(fragment_idx)]

  def is_fragment_in_flight(self, fragment_idx: int) -> bool:
    """Returns True if `fragment_idx` currently has an unapplied outer step in flight."""
    return self._validate_fragment_idx(fragment_idx) in self._in_flight

  def scheduled_apply_step(self, fragment_idx: int) -> int | None:
    """Returns the scheduled apply step for an in-flight fragment, or None."""
    window = self._in_flight.get(self._validate_fragment_idx(fragment_idx))
    return None if window is None else window[1]

  def record_step_tokens(
      self,
      tokens: int | float,
      steps: int = 1,
      fragment_idx: int | None = None,
  ) -> None:
    """Records inner-step token/step counts into the attached `TokenCounters`, if any."""
    if self._token_counters is not None:
      self._token_counters.record_step(self._learner_id, tokens, steps=steps, fragment_idx=fragment_idx)

  def should_sync(self, step: int, fragment_idx: int | None = None) -> bool:
    """Returns True if `fragment_idx` (or any fragment if None) should extract at `step`.

    Returns False for any fragment that already has an outer step in flight,
    preventing concurrent outer steps on the same fragment.
    """
    step_i = _as_host_int(step, field_name="step")
    if fragment_idx is None:
      return any(self.should_sync(step_i, f) for f in range(self._config.num_fragments))
    fidx = self._validate_fragment_idx(fragment_idx)
    if fidx in self._in_flight:
      return False
    return should_sync_fragment(step_i, self._fragment_delays[fidx], self._config.sync_cycle_length)

  def fragments_to_extract(self, step: int) -> list[int]:
    """Returns sorted fragment indices scheduled to extract at `step`."""
    step_i = _as_host_int(step, field_name="step")
    return [f for f in range(self._config.num_fragments) if self.should_sync(step_i, f)]

  def should_apply(self, step: int, fragment_idx: int) -> bool:
    """Returns True if `fragment_idx` is in flight and ready to apply at `step`."""
    step_i = _as_host_int(step, field_name="step")
    fidx = self._validate_fragment_idx(fragment_idx)
    window = self._in_flight.get(fidx)
    if window is None:
      return False
    return step_i >= window[1]

  def fragments_to_apply(self, step: int) -> list[int]:
    """Returns sorted in-flight fragment indices ready to apply at `step`."""
    step_i = _as_host_int(step, field_name="step")
    return sorted(f for f, (_, target_apply) in self._in_flight.items() if step_i >= target_apply)

  def on_sync_start(
      self,
      step: int,
      timestamp: CompositeTimestamp,
      fragment_idx: int | None = None,
  ) -> CompositeTimestamp:
    """Marks `fragment_idx` as in-flight from `step` until `apply_step(config, step)`.

    Raises:
      RuntimeError: If `fragment_idx` already has an outer step in flight.
    """
    step_i = _as_host_int(step, field_name="step")
    fidx = 0 if fragment_idx is None else self._validate_fragment_idx(fragment_idx)
    if fidx in self._in_flight:
      prev_extract, prev_apply = self._in_flight[fidx]
      raise RuntimeError(
          f"Fragment {fidx} already has an in-flight outer step "
          f"(extracted at {prev_extract}, scheduled apply at {prev_apply}); "
          f"cannot start another outer step at step {step_i}."
      )
    target_apply = apply_step(self._config, step_i)

    tokens_for_ts: int | None = None
    if self._token_counters is not None:
      frag_tokens, _ = self._token_counters.get_fragment_counts(self._learner_id, fidx)
      tokens_for_ts = int(round(frag_tokens))
    updated_ts = timestamp.with_learner_step(self._learner_id, step_i, tokens=tokens_for_ts)
    self._in_flight[fidx] = (step_i, target_apply)
    return updated_ts

  def on_sync_complete(
      self,
      step: int,
      synced_timestamp: CompositeTimestamp,
      fragment_idx: int | None = None,
  ) -> CompositeTimestamp:
    """Completes the in-flight outer step for `fragment_idx` and resets its counters.

    Raises:
      RuntimeError: If `fragment_idx` has no in-flight outer step.
      ValueError: If `step <= extract_step` (violating strict extraction-to-apply ordering).
    """
    step_i = _as_host_int(step, field_name="step")
    fidx = 0 if fragment_idx is None else self._validate_fragment_idx(fragment_idx)
    if fidx not in self._in_flight:
      raise RuntimeError(f"Fragment {fidx} has no in-flight outer step to complete at step {step_i}.")
    extract_step_i, _ = self._in_flight[fidx]
    if step_i <= extract_step_i:
      raise ValueError(f"Fragment {fidx} cannot complete at step {step_i} <= extract_step {extract_step_i}.")
    updated_ts = synced_timestamp.with_learner_step(self._learner_id, step_i)
    del self._in_flight[fidx]
    if self._token_counters is not None:
      self._token_counters.reset_fragment(self._learner_id, fidx)
    return updated_ts
