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

"""Causal vector clocks carried on every Decoupled DiLoCo message.

Stdlib only (no JAX), so policies, snapshots and the virtual-time simulator can use these types without a device
runtime.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools
import numbers
import types
from typing import TypedDict

UNINITIALIZED_STEP: int = -2  # The participant has not been heard from.
INITIAL_STEP: int = -1  # The participant exists but has not completed a step.


class VectorTimestampDict(TypedDict):
  """JSON form of `VectorTimestamp`."""

  vector: list[int]


class CompositeTimestampDict(TypedDict):
  """JSON form of `CompositeTimestamp`; every key is always written, so every key is required on load."""

  vector_ts: VectorTimestampDict
  fragment_id: int | None
  effective_tokens: float
  local_steps_since_sync: int
  cumulative_syncer_tokens: float
  token_fraction: float
  metrics: dict[str, float] | None


def _check_num_learners(num_learners: int) -> None:
  if num_learners < 1:
    raise ValueError(f"num_learners must be >= 1, got {num_learners}.")


@dataclasses.dataclass(frozen=True)
class VectorTimestamp:
  """Causal vector clock of length K + 1.

  Indices `0 .. K-1` hold each learner's local step count; index `K` (`vector[-1]`) holds the outer syncer's step
  count.
  """

  vector: tuple[int, ...]

  def __post_init__(self):
    # Normalize to a tuple of Python ints (e.g. from lists or NumPy integers) so clocks hash, compare and serialize
    # uniformly; non-integral entries are rejected rather than truncated.
    if not all(isinstance(v, numbers.Integral) for v in self.vector):
      raise TypeError(f"Vector clock entries must be integers, got {self.vector!r}.")
    object.__setattr__(self, "vector", tuple(int(v) for v in self.vector))
    if len(self.vector) < 2:
      raise ValueError(f"A vector clock needs K >= 1 learner entries plus the syncer entry, got {self.vector!r}.")

  @classmethod
  def initial_for_learner(cls, num_learners: int, learner_id: int) -> VectorTimestamp:
    """Returns `(-2, ..., -1 at learner_id, ..., -2)`."""
    _check_num_learners(num_learners)
    if not 0 <= learner_id < num_learners:
      raise ValueError(f"learner_id={learner_id} is out of range for num_learners={num_learners}.")
    vector = [UNINITIALIZED_STEP] * (num_learners + 1)
    vector[learner_id] = INITIAL_STEP
    return cls(tuple(vector))

  @classmethod
  def initial_for_syncer(cls, num_learners: int) -> VectorTimestamp:
    """Returns `(-2, ..., -2, -1)`."""
    _check_num_learners(num_learners)
    vector = [UNINITIALIZED_STEP] * (num_learners + 1)
    vector[num_learners] = INITIAL_STEP
    return cls(tuple(vector))

  @property
  def num_learners(self) -> int:
    return len(self.vector) - 1

  @property
  def syncer_step(self) -> int:
    return self.vector[-1]

  def learner_step(self, learner_id: int) -> int:
    # Explicit range check: a negative index would silently read the syncer entry.
    if not 0 <= learner_id < self.num_learners:
      raise ValueError(f"learner_id={learner_id} is out of range for num_learners={self.num_learners}.")
    return self.vector[learner_id]

  def increment(self, participant_id: int, delta: int = 1) -> VectorTimestamp:
    """Advances `participant_id` (`0..K-1` for a learner, `K` for the syncer) by `delta`.

    An `UNINITIALIZED_STEP` entry counts as `INITIAL_STEP`, so a participant's first completed step is always 0.
    """
    if not 0 <= participant_id <= self.num_learners:
      raise ValueError(f"participant_id={participant_id} is out of range [0, {self.num_learners}].")
    if delta < 1:
      raise ValueError(f"delta must be >= 1 to keep the clock strictly monotonic, got {delta}.")
    vector = list(self.vector)
    vector[participant_id] = max(vector[participant_id], INITIAL_STEP) + delta
    return VectorTimestamp(tuple(vector))

  def elementwise_max(self, other: VectorTimestamp) -> VectorTimestamp:
    self._check_same_length(other)
    return VectorTimestamp(tuple(max(a, b) for a, b in zip(self.vector, other.vector)))

  def happens_before(self, other: VectorTimestamp) -> bool:
    """Strict causal order: every entry `<=` and at least one `<`. False for equal or concurrent clocks."""
    self._check_same_length(other)
    pairs = tuple(zip(self.vector, other.vector))
    return all(a <= b for a, b in pairs) and any(a < b for a, b in pairs)

  def _check_same_length(self, other: VectorTimestamp) -> None:
    if len(self.vector) != len(other.vector):
      raise ValueError(f"Vector clock length mismatch: {len(self.vector)} vs {len(other.vector)}.")

  def to_dict(self) -> VectorTimestampDict:
    return {"vector": list(self.vector)}

  @classmethod
  def from_dict(cls, data: VectorTimestampDict) -> VectorTimestamp:
    return cls(tuple(data["vector"]))


@dataclasses.dataclass(frozen=True)
class CompositeTimestamp:
  """Causal clock plus the scalar token/step/metric metadata carried on every message."""

  vector_ts: VectorTimestamp
  fragment_id: int | None = None
  effective_tokens: float = 0.0  # Tokens processed on `fragment_id` since it was last synced.
  local_steps_since_sync: int = 0  # Local inner steps since `fragment_id` was last synced.
  cumulative_syncer_tokens: float = 0.0  # Global tokens integrated by the outer syncer.
  token_fraction: float = 1.0  # Within-learner elastic fraction (active_slices / total_slices).
  # Stored as a read-only snapshot; excluded from the hash (but not from equality) so instances stay hashable.
  metrics: Mapping[str, float] | None = dataclasses.field(default=None, hash=False)

  def __post_init__(self):
    if self.metrics is not None:
      # Copy so later edits to the caller's dict cannot change a timestamp already shared with other threads.
      object.__setattr__(self, "metrics", types.MappingProxyType(dict(self.metrics)))

  def __reduce__(self):
    # A mappingproxy can be neither pickled nor deep-copied, so copies are rebuilt from the field values with a plain
    # `metrics` dict (re-wrapped by `__post_init__`).
    kwargs = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}
    kwargs["metrics"] = None if self.metrics is None else dict(self.metrics)
    return functools.partial(CompositeTimestamp, **kwargs), ()

  def to_dict(self) -> CompositeTimestampDict:
    # Explicit int()/float() conversions keep the result JSON-serializable when fields hold NumPy scalars.
    return {
        "vector_ts": self.vector_ts.to_dict(),
        "fragment_id": None if self.fragment_id is None else int(self.fragment_id),
        "effective_tokens": float(self.effective_tokens),
        "local_steps_since_sync": int(self.local_steps_since_sync),
        "cumulative_syncer_tokens": float(self.cumulative_syncer_tokens),
        "token_fraction": float(self.token_fraction),
        "metrics": None if self.metrics is None else {k: float(v) for k, v in self.metrics.items()},
    }

  @classmethod
  def from_dict(cls, data: CompositeTimestampDict) -> CompositeTimestamp:
    fragment_id = data["fragment_id"]
    metrics = data["metrics"]
    return cls(
        vector_ts=VectorTimestamp.from_dict(data["vector_ts"]),
        fragment_id=None if fragment_id is None else int(fragment_id),
        effective_tokens=float(data["effective_tokens"]),
        local_steps_since_sync=int(data["local_steps_since_sync"]),
        cumulative_syncer_tokens=float(data["cumulative_syncer_tokens"]),
        token_fraction=float(data["token_fraction"]),
        metrics=None if metrics is None else {k: float(v) for k, v in metrics.items()},
    )
