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

"""Pure host-side vector and composite timestamps for decoupled DiLoCo.

All types in this module store strictly Python/NumPy scalar metadata (no JAX
arrays) so timestamps can be inspected, logged, compared, and checkpointed on
the host without triggering device synchronization or cross-mesh transfers.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# Sentinel step values strictly ordered below every valid training step (>= 0):
#   UNINITIALIZED_STEP (-2) < INITIAL_STEP (-1) < step (for all step >= 0).
UNINITIALIZED_STEP: int = -2
INITIAL_STEP: int = -1


def _as_host_int(value: Any, *, field_name: str) -> int:
  """Converts a Python/NumPy integer scalar to `int`, rejecting JAX arrays and bools."""
  if isinstance(value, bool):
    raise TypeError(f"{field_name} must be an integer, got bool ({value!r}).")
  if isinstance(value, (int, np.integer)):
    return int(value)
  raise TypeError(f"{field_name} must be a Python or NumPy integer (no JAX arrays), got {type(value).__name__}.")


def _as_host_int_tuple(values: Sequence[int] | np.ndarray, *, field_name: str) -> tuple[int, ...]:
  """Converts a 1D sequence or NumPy array of integers to a tuple of Python ints."""
  if isinstance(values, np.ndarray):
    if values.ndim != 1:
      raise ValueError(f"{field_name} must be 1-dimensional, got shape {values.shape}.")
    if not np.issubdtype(values.dtype, np.integer):
      raise TypeError(f"{field_name} NumPy array must have an integer dtype, got {values.dtype}.")
    return tuple(int(v) for v in values.tolist())
  if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
    raise TypeError(f"{field_name} must be a 1D sequence or NumPy integer array, got {type(values).__name__}.")
  return tuple(_as_host_int(v, field_name=field_name) for v in values)


@dataclass(frozen=True)
class VectorTimestamp:
  """Vector clock of length `M + 1` for `M` learners and 1 synchronizer.

  Indices `0 .. M - 1` track per-learner steps and index `-1` tracks the
  synchronizer step watermark.
  """

  values: tuple[int, ...]

  def __post_init__(self) -> None:
    normalized = _as_host_int_tuple(self.values, field_name="values")
    if len(normalized) < 2:
      raise ValueError(
          f"VectorTimestamp requires at least 1 learner plus 1 syncer entry (len >= 2), got {len(normalized)}."
      )
    object.__setattr__(self, "values", normalized)

  @classmethod
  def initial(cls, num_learners: int) -> "VectorTimestamp":
    """Creates a timestamp with all learner and syncer entries set to `INITIAL_STEP`."""
    n = _as_host_int(num_learners, field_name="num_learners")
    if n < 1:
      raise ValueError(f"num_learners must be >= 1, got {n}.")
    return cls((INITIAL_STEP,) * (n + 1))

  @classmethod
  def uninitialized(cls, num_learners: int) -> "VectorTimestamp":
    """Creates a timestamp with all entries set to `UNINITIALIZED_STEP`."""
    n = _as_host_int(num_learners, field_name="num_learners")
    if n < 1:
      raise ValueError(f"num_learners must be >= 1, got {n}.")
    return cls((UNINITIALIZED_STEP,) * (n + 1))

  @classmethod
  def from_parts(cls, learner_steps: Sequence[int] | np.ndarray, syncer_step: int) -> "VectorTimestamp":
    """Builds a `VectorTimestamp` from `M` learner steps and a scalar syncer step."""
    steps = _as_host_int_tuple(learner_steps, field_name="learner_steps")
    if len(steps) < 1:
      raise ValueError("learner_steps must be non-empty.")
    syncer = _as_host_int(syncer_step, field_name="syncer_step")
    return cls(steps + (syncer,))

  @property
  def num_learners(self) -> int:
    return len(self.values) - 1

  @property
  def learner_steps(self) -> tuple[int, ...]:
    return self.values[:-1]

  @property
  def syncer_step(self) -> int:
    return self.values[-1]

  def __len__(self) -> int:
    return len(self.values)

  def __getitem__(self, index: int) -> int:
    return self.values[index]

  def with_learner_step(self, learner_id: int, step: int) -> "VectorTimestamp":
    """Returns a copy with `learner_id`'s step updated to `step`."""
    idx = _as_host_int(learner_id, field_name="learner_id")
    if not 0 <= idx < self.num_learners:
      raise ValueError(f"learner_id ({idx}) out of range [0, {self.num_learners}).")
    new_step = _as_host_int(step, field_name="step")
    updated = list(self.values)
    updated[idx] = new_step
    return VectorTimestamp(tuple(updated))

  def with_syncer_step(self, step: int) -> "VectorTimestamp":
    """Returns a copy with the syncer step set to `step`."""
    new_step = _as_host_int(step, field_name="step")
    return VectorTimestamp(self.values[:-1] + (new_step,))

  def advance_syncer_step(self, delta: int = 1) -> "VectorTimestamp":
    """Strictly advances the syncer watermark by `delta` (`delta >= 1`)."""
    inc = _as_host_int(delta, field_name="delta")
    if inc < 1:
      raise ValueError(f"delta must be >= 1 to strictly advance the syncer watermark, got {inc}.")
    return self.with_syncer_step(self.syncer_step + inc)

  def to_tuple(self) -> tuple[int, ...]:
    return self.values

  def to_numpy(self) -> np.ndarray:
    return np.asarray(self.values, dtype=np.int64)

  def to_dict(self) -> dict[str, Any]:
    return {"values": list(self.values)}

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> "VectorTimestamp":
    if "values" not in data:
      raise KeyError("Serialized VectorTimestamp is missing required key 'values'.")
    return cls(data["values"])


@dataclass(frozen=True)
class CompositeTimestamp:
  """Pairs a length-`M + 1` `VectorTimestamp` with `M` per-learner token counters."""

  vector_timestamp: VectorTimestamp
  token_counters: tuple[int, ...]

  def __post_init__(self) -> None:
    if not isinstance(self.vector_timestamp, VectorTimestamp):
      raise TypeError(f"vector_timestamp must be a VectorTimestamp, got {type(self.vector_timestamp).__name__}.")
    counters = _as_host_int_tuple(self.token_counters, field_name="token_counters")
    if len(counters) != self.vector_timestamp.num_learners:
      raise ValueError(
          f"token_counters length ({len(counters)}) must equal vector_timestamp.num_learners "
          f"({self.vector_timestamp.num_learners})."
      )
    for learner_id, count in enumerate(counters):
      if count < 0:
        raise ValueError(f"token_counters[{learner_id}] must be non-negative, got {count}.")
    object.__setattr__(self, "token_counters", counters)

  @classmethod
  def initial(cls, num_learners: int) -> "CompositeTimestamp":
    """Creates a composite timestamp initialized at `INITIAL_STEP` with zero tokens."""
    vt = VectorTimestamp.initial(num_learners)
    return cls(vector_timestamp=vt, token_counters=(0,) * vt.num_learners)

  @classmethod
  def uninitialized(cls, num_learners: int) -> "CompositeTimestamp":
    """Creates a composite timestamp initialized at `UNINITIALIZED_STEP` with zero tokens."""
    vt = VectorTimestamp.uninitialized(num_learners)
    return cls(vector_timestamp=vt, token_counters=(0,) * vt.num_learners)

  @property
  def num_learners(self) -> int:
    return self.vector_timestamp.num_learners

  @property
  def learner_steps(self) -> tuple[int, ...]:
    return self.vector_timestamp.learner_steps

  @property
  def syncer_step(self) -> int:
    return self.vector_timestamp.syncer_step

  @property
  def total_tokens(self) -> int:
    return sum(self.token_counters)

  def has_acked(self, target_syncer_step: int) -> bool:
    """Returns True iff this timestamp has acknowledged `target_syncer_step`."""
    target = _as_host_int(target_syncer_step, field_name="target_syncer_step")
    return self.vector_timestamp.syncer_step >= target

  def with_learner_step(self, learner_id: int, step: int, tokens: int | None = None) -> "CompositeTimestamp":
    """Returns a copy with `learner_id`'s step (and optionally token counter) updated."""
    new_vt = self.vector_timestamp.with_learner_step(learner_id, step)
    if tokens is None:
      return CompositeTimestamp(vector_timestamp=new_vt, token_counters=self.token_counters)
    new_tokens = _as_host_int(tokens, field_name="tokens")
    if new_tokens < 0:
      raise ValueError(f"tokens must be non-negative, got {new_tokens}.")
    counters = list(self.token_counters)
    counters[learner_id] = new_tokens
    return CompositeTimestamp(vector_timestamp=new_vt, token_counters=tuple(counters))

  def with_syncer_step(self, step: int) -> "CompositeTimestamp":
    """Returns a copy with the syncer watermark set to `step`."""
    return CompositeTimestamp(
        vector_timestamp=self.vector_timestamp.with_syncer_step(step),
        token_counters=self.token_counters,
    )

  def advance_syncer_step(self, delta: int = 1) -> "CompositeTimestamp":
    """Returns a copy with the syncer watermark strictly advanced by `delta`."""
    return CompositeTimestamp(
        vector_timestamp=self.vector_timestamp.advance_syncer_step(delta=delta),
        token_counters=self.token_counters,
    )

  def to_dict(self) -> dict[str, Any]:
    return {
        "vector_timestamp": self.vector_timestamp.to_dict(),
        "token_counters": list(self.token_counters),
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> "CompositeTimestamp":
    if "vector_timestamp" not in data or "token_counters" not in data:
      raise KeyError("Serialized CompositeTimestamp requires 'vector_timestamp' and 'token_counters'.")
    return cls(
        vector_timestamp=VectorTimestamp.from_dict(data["vector_timestamp"]),
        token_counters=data["token_counters"],
    )
