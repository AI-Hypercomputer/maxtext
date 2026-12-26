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

"""Quorum-based minimum-ready synchronizer policy for decoupled DiLoCo.

All state and calculations in this module use strictly Python/NumPy host
metadata (zero JAX imports or accelerator arrays) so quorum decisions and
fault-isolation tracking never trigger device synchronization.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from maxtext.trainers.diloco.utils.policy import (
    SyncerPolicyState,
    SynchronizerPolicy,
)

_READY_LEARNERS_KEY = "ready_learner_ids"


def _as_host_int(value: Any, *, field_name: str) -> int:
  """Converts a Python/NumPy integer scalar to `int`, rejecting bools and JAX arrays."""
  if isinstance(value, bool):
    raise TypeError(f"{field_name} must be an integer, got bool ({value!r}).")
  if isinstance(value, (int, np.integer)):
    return int(value)
  raise TypeError(f"{field_name} must be a Python or NumPy integer (no JAX arrays), got {type(value).__name__}.")


def _as_positive_host_float(value: Any, *, field_name: str) -> float:
  """Converts a Python/NumPy real scalar to a strictly positive finite `float`."""
  if isinstance(value, bool):
    raise TypeError(f"{field_name} must be a real number, got bool ({value!r}).")
  if isinstance(value, (int, float, np.integer, np.floating)):
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
      raise ValueError(f"{field_name} must be finite and strictly positive, got {result}.")
    return result
  raise TypeError(f"{field_name} must be a Python or NumPy real number (no JAX arrays), got {type(value).__name__}.")


def _validate_learner_id(learner_id: Any, num_learners: int) -> int:
  """Validates that `learner_id` is a host integer in `[0, num_learners)`."""
  lid = _as_host_int(learner_id, field_name="learner_id")
  if not 0 <= lid < num_learners:
    raise ValueError(f"learner_id ({lid}) out of range [0, {num_learners}).")
  return lid


def _validate_learner_id_set(learner_ids: Collection[int], num_learners: int, *, field_name: str) -> set[int]:
  """Validates a collection of learner IDs and returns them as a set of Python ints."""
  if isinstance(learner_ids, (str, bytes)):
    raise TypeError(f"{field_name} must be a collection of learner IDs, got {type(learner_ids).__name__}.")
  return {_validate_learner_id(lid, num_learners) for lid in learner_ids}


@dataclass(frozen=True)
class QuorumConfig:
  """Quorum configuration enforcing `1 <= min_ready <= num_learners`."""

  num_learners: int
  min_ready: int

  def __post_init__(self) -> None:
    num_learners = _as_host_int(self.num_learners, field_name="num_learners")
    min_ready = _as_host_int(self.min_ready, field_name="min_ready")
    if num_learners < 1:
      raise ValueError(f"num_learners must be >= 1, got {num_learners}.")
    if min_ready < 1 or min_ready > num_learners:
      raise ValueError(f"min_ready ({min_ready}) must satisfy 1 <= min_ready <= num_learners ({num_learners}).")
    object.__setattr__(self, "num_learners", num_learners)
    object.__setattr__(self, "min_ready", min_ready)

  @property
  def max_tolerated_failures(self) -> int:
    """Maximum number of learners that may fail while quorum remains reachable."""
    return self.num_learners - self.min_ready


class MinimumReadyPolicy(SynchronizerPolicy):
  """Synchronizer policy that triggers an outer step once a quorum of alive learners is ready.

  Guarantees:
    - Quorum implies non-empty participation (`min_ready >= 1`).
    - Fault-isolation liveness: as long as at least `min_ready` learners remain alive
      and become ready, quorum is reached even when up to `num_learners - min_ready`
      learners have failed.
    - Strictly positive merge weights: every participating learner receives a strictly
      positive finite weight, so total merge weight is always strictly positive.
  """

  def __init__(
      self,
      config: QuorumConfig,
      learner_weights: Mapping[int, float] | None = None,
  ) -> None:
    if not isinstance(config, QuorumConfig):
      raise TypeError(f"config must be a QuorumConfig, got {type(config).__name__}.")
    self._config = config
    self._learner_weights: dict[int, float] | None = None
    if learner_weights is not None:
      validated_weights: dict[int, float] = {}
      for raw_lid, raw_weight in learner_weights.items():
        lid = _validate_learner_id(raw_lid, config.num_learners)
        validated_weights[lid] = _as_positive_host_float(raw_weight, field_name=f"learner_weights[{lid}]")
      missing = [lid for lid in range(config.num_learners) if lid not in validated_weights]
      if missing:
        raise ValueError(f"learner_weights must specify positive weights for all learners; missing {missing}.")
      self._learner_weights = validated_weights

  @property
  def config(self) -> QuorumConfig:
    return self._config

  def _validate_state(self, state: SyncerPolicyState) -> None:
    if not isinstance(state, SyncerPolicyState):
      raise TypeError(f"state must be a SyncerPolicyState, got {type(state).__name__}.")
    if state.num_learners != self._config.num_learners:
      raise ValueError(
          f"state.num_learners ({state.num_learners}) must match config.num_learners ({self._config.num_learners})."
      )

  def alive_learner_ids(self, state: SyncerPolicyState) -> list[int]:
    """Returns sorted alive (active) learner IDs from `state`."""
    self._validate_state(state)
    return sorted(state.active_learner_ids)

  def get_ready_learner_ids(self, state: SyncerPolicyState) -> list[int]:
    """Returns sorted ready learner IDs tracked in `state.metadata`."""
    self._validate_state(state)
    raw = state.metadata.get(_READY_LEARNERS_KEY, ())
    return sorted(_validate_learner_id_set(raw, self._config.num_learners, field_name=_READY_LEARNERS_KEY))

  def mark_learner_failed(self, state: SyncerPolicyState, learner_id: int) -> SyncerPolicyState:
    """Marks `learner_id` as unavailable/failed by removing it from active and ready sets."""
    self._validate_state(state)
    lid = _validate_learner_id(learner_id, self._config.num_learners)
    state.active_learner_ids.discard(lid)
    if _READY_LEARNERS_KEY in state.metadata:
      ready = set(self.get_ready_learner_ids(state))
      ready.discard(lid)
      state.metadata[_READY_LEARNERS_KEY] = sorted(ready)
    return state

  def mark_learner_alive(self, state: SyncerPolicyState, learner_id: int) -> SyncerPolicyState:
    """Marks `learner_id` as alive/active in `state`."""
    self._validate_state(state)
    lid = _validate_learner_id(learner_id, self._config.num_learners)
    state.active_learner_ids.add(lid)
    return state

  def mark_learner_ready(self, state: SyncerPolicyState, learner_id: int) -> SyncerPolicyState:
    """Records `learner_id` as ready in host-only `state.metadata` if alive."""
    self._validate_state(state)
    lid = _validate_learner_id(learner_id, self._config.num_learners)
    if lid not in state.active_learner_ids:
      return state
    ready = set(self.get_ready_learner_ids(state))
    ready.add(lid)
    state.metadata[_READY_LEARNERS_KEY] = sorted(ready)
    return state

  def clear_ready_learners(self, state: SyncerPolicyState) -> SyncerPolicyState:
    """Clears the tracked ready learner set in `state.metadata` after a sync round."""
    self._validate_state(state)
    state.metadata[_READY_LEARNERS_KEY] = []
    return state

  def can_reach_quorum(self, alive_learner_ids: Collection[int]) -> bool:
    """Returns True iff enough learners remain alive to reach quorum (`len(alive) >= min_ready`)."""
    alive = _validate_learner_id_set(alive_learner_ids, self._config.num_learners, field_name="alive_learner_ids")
    return len(alive) >= self._config.min_ready

  def quorum_reached(
      self,
      alive_learner_ids: Collection[int],
      ready_learner_ids: Collection[int],
  ) -> bool:
    """Returns True iff at least `min_ready` alive learners are ready."""
    alive = _validate_learner_id_set(alive_learner_ids, self._config.num_learners, field_name="alive_learner_ids")
    ready = _validate_learner_id_set(ready_learner_ids, self._config.num_learners, field_name="ready_learner_ids")
    return len(alive & ready) >= self._config.min_ready

  def select_ready_learners(
      self,
      state: SyncerPolicyState,
      ready_learner_ids: Collection[int] | None = None,
  ) -> list[int]:
    """Returns sorted ready alive learner IDs when quorum is reached, else `[]`."""
    self._validate_state(state)
    effective_ready = self.get_ready_learner_ids(state) if ready_learner_ids is None else ready_learner_ids
    alive = _validate_learner_id_set(state.active_learner_ids, self._config.num_learners, field_name="active_learner_ids")
    ready = _validate_learner_id_set(effective_ready, self._config.num_learners, field_name="ready_learner_ids")
    participating = sorted(alive & ready)
    if len(participating) < self._config.min_ready:
      return []
    return participating

  def compute_merge_weights(
      self,
      state: SyncerPolicyState,
      selected_learner_ids: Sequence[int],
  ) -> dict[int, float]:
    """Computes strictly positive merge weights for `selected_learner_ids`.

    When `selected_learner_ids` is non-empty, every weight is strictly positive and
    finite, guaranteeing a strictly positive total weight for weighted parameter
    merging.
    """
    self._validate_state(state)
    if not selected_learner_ids:
      return {}
    validated_ids: list[int] = []
    seen: set[int] = set()
    for raw_lid in selected_learner_ids:
      lid = _validate_learner_id(raw_lid, self._config.num_learners)
      if lid in seen:
        raise ValueError(f"Duplicate learner_id ({lid}) in selected_learner_ids.")
      seen.add(lid)
      validated_ids.append(lid)

    if self._learner_weights is not None:
      return {lid: self._learner_weights[lid] for lid in validated_ids}
    uniform_weight = 1.0 / float(len(validated_ids))
    return {lid: uniform_weight for lid in validated_ids}
