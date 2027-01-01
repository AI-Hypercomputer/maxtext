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

"""Abstract learner/synchronizer policies and host-only syncer state for decoupled DiLoCo."""

import abc
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from maxtext.trainers.diloco.utils.timestamps import CompositeTimestamp


def _reject_jax_arrays(obj: Any, *, path: str = "metadata") -> None:
  """Recursively ensures host metadata contains no JAX arrays or tracers."""
  cls_module = getattr(type(obj), "__module__", "")
  if cls_module == "jax" or cls_module.startswith("jax.") or cls_module.startswith("jaxlib"):
    raise TypeError(f"{path} must contain only pure Python/NumPy metadata, got {type(obj).__name__} from {cls_module}.")
  if isinstance(obj, Mapping):
    for key, value in obj.items():
      _reject_jax_arrays(key, path=f"{path}[key={key!r}]")
      _reject_jax_arrays(value, path=f"{path}[{key!r}]")
  elif isinstance(obj, (list, tuple, set, frozenset)):
    for idx, item in enumerate(obj):
      _reject_jax_arrays(item, path=f"{path}[{idx}]")


def _validate_learner_id(learner_id: int, num_learners: int) -> int:
  if isinstance(learner_id, bool) or not isinstance(learner_id, int):
    raise TypeError(f"learner_id must be an int, got {type(learner_id).__name__}.")
  if not 0 <= learner_id < num_learners:
    raise ValueError(f"learner_id ({learner_id}) out of range [0, {num_learners}).")
  return learner_id


@dataclass
class SyncerPolicyState:
  """Pure host-side state tracked by a decoupled DiLoCo synchronizer policy.

  All fields are strictly Python/NumPy metadata (zero JAX arrays) so policy
  decisions and checkpoint serialization never touch accelerator buffers.
  """

  timestamp: CompositeTimestamp
  learner_timestamps: dict[int, CompositeTimestamp]
  active_learner_ids: set[int]
  metadata: dict[str, Any] = field(default_factory=dict)

  def __post_init__(self) -> None:
    if not isinstance(self.timestamp, CompositeTimestamp):
      raise TypeError(f"timestamp must be a CompositeTimestamp, got {type(self.timestamp).__name__}.")
    num_learners = self.timestamp.num_learners

    validated_learner_ts: dict[int, CompositeTimestamp] = {}
    for learner_id, ts in self.learner_timestamps.items():
      lid = _validate_learner_id(learner_id, num_learners)
      if not isinstance(ts, CompositeTimestamp):
        raise TypeError(f"learner_timestamps[{lid}] must be a CompositeTimestamp, got {type(ts).__name__}.")
      if ts.num_learners != num_learners:
        raise ValueError(
            f"learner_timestamps[{lid}].num_learners ({ts.num_learners}) must match "
            f"syncer timestamp.num_learners ({num_learners})."
        )
      validated_learner_ts[lid] = ts
    self.learner_timestamps = validated_learner_ts

    self.active_learner_ids = {_validate_learner_id(lid, num_learners) for lid in self.active_learner_ids}
    if not isinstance(self.metadata, dict):
      raise TypeError(f"metadata must be a dict, got {type(self.metadata).__name__}.")
    _reject_jax_arrays(self.metadata, path="metadata")

  @classmethod
  def initial(
      cls,
      num_learners: int,
      active_learner_ids: Iterable[int] | None = None,
      metadata: dict[str, Any] | None = None,
  ) -> "SyncerPolicyState":
    """Creates initial syncer state with all learners uninitialized and active."""
    syncer_ts = CompositeTimestamp.initial(num_learners)
    learner_ts = {i: CompositeTimestamp.uninitialized(num_learners) for i in range(syncer_ts.num_learners)}
    active = set(range(syncer_ts.num_learners)) if active_learner_ids is None else set(active_learner_ids)
    return cls(
        timestamp=syncer_ts,
        learner_timestamps=learner_ts,
        active_learner_ids=active,
        metadata={} if metadata is None else dict(metadata),
    )

  @property
  def num_learners(self) -> int:
    return self.timestamp.num_learners

  def to_dict(self) -> dict[str, Any]:
    """Serializes policy state to a JSON-compatible dictionary."""
    _reject_jax_arrays(self.metadata, path="metadata")
    return {
        "timestamp": self.timestamp.to_dict(),
        "learner_timestamps": {str(lid): ts.to_dict() for lid, ts in sorted(self.learner_timestamps.items())},
        "active_learner_ids": sorted(self.active_learner_ids),
        "metadata": dict(self.metadata),
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> "SyncerPolicyState":
    """Reconstructs `SyncerPolicyState` from a dictionary produced by `to_dict`."""
    required = ("timestamp", "learner_timestamps", "active_learner_ids")
    missing = [key for key in required if key not in data]
    if missing:
      raise KeyError(f"Serialized SyncerPolicyState is missing required keys: {missing}.")
    return cls(
        timestamp=CompositeTimestamp.from_dict(data["timestamp"]),
        learner_timestamps={
            int(lid): CompositeTimestamp.from_dict(ts_data) for lid, ts_data in data["learner_timestamps"].items()
        },
        active_learner_ids=set(data["active_learner_ids"]),
        metadata=dict(data.get("metadata", {})),
    )


class LearnerPolicy(abc.ABC):
  """Abstract lifecycle policy governing when and how a learner synchronizes."""

  @abc.abstractmethod
  def should_sync(self, step: int, fragment_idx: int | None = None) -> bool:
    """Returns True if the learner should trigger a sync at `step` (for `fragment_idx`)."""

  @abc.abstractmethod
  def on_sync_start(
      self,
      step: int,
      timestamp: CompositeTimestamp,
      fragment_idx: int | None = None,
  ) -> CompositeTimestamp:
    """Lifecycle hook invoked when a learner begins a synchronization round."""

  @abc.abstractmethod
  def on_sync_complete(
      self,
      step: int,
      synced_timestamp: CompositeTimestamp,
      fragment_idx: int | None = None,
  ) -> CompositeTimestamp:
    """Lifecycle hook invoked after a learner applies a synchronized update."""


class SynchronizerPolicy(abc.ABC):
  """Abstract lifecycle policy governing synchronizer quorum, merging, and acks."""

  def get_unacked_learner_ids(
      self,
      state: SyncerPolicyState,
      target_syncer_step: int | None = None,
  ) -> list[int]:
    """Returns sorted active learner IDs that have not yet acked `target_syncer_step`.

    A learner has acknowledged `target` iff its last recorded timestamp satisfies
    `learner_ts.has_acked(target)` (i.e. `learner_ts.syncer_step >= target`).
    """
    target = state.timestamp.syncer_step if target_syncer_step is None else target_syncer_step
    unacked = []
    for lid in sorted(state.active_learner_ids):
      learner_ts = state.learner_timestamps.get(lid)
      if learner_ts is None or not learner_ts.has_acked(target):
        unacked.append(lid)
    return unacked

  def record_broadcast(
      self,
      state: SyncerPolicyState,
      learner_ids: Iterable[int],
      syncer_step: int | None = None,
  ) -> SyncerPolicyState:
    """Records that `syncer_step` has been broadcast to `learner_ids`."""
    target = state.timestamp.syncer_step if syncer_step is None else syncer_step
    for lid in learner_ids:
      valid_lid = _validate_learner_id(lid, state.num_learners)
      existing = state.learner_timestamps.get(valid_lid)
      if existing is None:
        existing = CompositeTimestamp.uninitialized(state.num_learners)
      if target > existing.syncer_step:
        state.learner_timestamps[valid_lid] = existing.with_syncer_step(target)
    return state

  def record_learner_ack(
      self,
      state: SyncerPolicyState,
      learner_id: int,
      timestamp: CompositeTimestamp,
  ) -> SyncerPolicyState:
    """Records the latest composite timestamp acknowledged by `learner_id`."""
    valid_lid = _validate_learner_id(learner_id, state.num_learners)
    if not isinstance(timestamp, CompositeTimestamp):
      raise TypeError(f"timestamp must be a CompositeTimestamp, got {type(timestamp).__name__}.")
    if timestamp.num_learners != state.num_learners:
      raise ValueError(
          f"timestamp.num_learners ({timestamp.num_learners}) must match state.num_learners ({state.num_learners})."
      )
    existing = state.learner_timestamps.get(valid_lid)
    if existing is None or timestamp.syncer_step >= existing.syncer_step:
      state.learner_timestamps[valid_lid] = timestamp
    return state

  @abc.abstractmethod
  def select_ready_learners(
      self,
      state: SyncerPolicyState,
      ready_learner_ids: Collection[int],
  ) -> list[int]:
    """Selects the participating learners for an outer step, or returns `[]` if not ready."""

  @abc.abstractmethod
  def compute_merge_weights(
      self,
      state: SyncerPolicyState,
      selected_learner_ids: Sequence[int],
  ) -> dict[int, float]:
    """Computes non-negative merge weights keyed by learner ID for `selected_learner_ids`."""
