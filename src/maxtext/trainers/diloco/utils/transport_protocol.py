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

"""Structural transport protocol for fault-isolated Decoupled DiLoCo.

Defines pure-Python, runtime-checkable protocols (`LearnerMailbox` and
`DecoupledTransport`) capturing the message-passing and quorum fault-isolation
contract shared by `OuterSyncer`, `Learner`, `ThreadedTransport`, and future
multi-host or multi-slice distributed transport implementations.
"""

from collections.abc import Collection, Sequence
from typing import Any, Protocol, runtime_checkable

# Every message is keyed by `(step, fragment_idx)`.
MessageKey = tuple[int, int]


@runtime_checkable
class LearnerMailbox(Protocol):
  """Per-learner directional channel between a learner and the outer syncer."""

  def put(self, key: MessageKey, payload: Any, *, fault_tolerant: bool = False) -> None:
    """Enqueues `(key, payload)` onto this channel."""

  def try_get(self, key: MessageKey, *, evict_older: bool = False) -> tuple[bool, Any]:
    """Non-blocking lookup for `key`, optionally evicting older keys for the same fragment."""

  def get_next(self, *, fault_tolerant: bool = False) -> tuple[MessageKey, Any]:
    """Blocks until the next `(key, payload)` arrives on this channel."""

  def get(self, key: MessageKey, *, fault_tolerant: bool = False) -> Any:
    """Blocks until the payload for `key` arrives, buffering other keys."""


@runtime_checkable
class DecoupledTransport(Protocol):
  """Fault-isolated transport contract for Decoupled DiLoCo learners and syncer.

  Implementations support both legacy all-learner streaming (`to_syncer` /
  `to_learner` mailboxes) and quorum-based decoupled syncing (`receive_quorum`,
  `broadcast_to_learners`, and per-learner availability tracking so failed
  learners are isolated without aborting healthy learners).
  """

  @property
  def num_learners(self) -> int:
    """Total number of configured DiLoCo learners."""

  @property
  def is_aborted(self) -> bool:
    """Whether the entire transport has been aborted."""

  @property
  def to_syncer(self) -> Sequence[LearnerMailbox]:
    """Per-learner channels consumed by the outer syncer."""

  @property
  def to_learner(self) -> Sequence[LearnerMailbox]:
    """Per-learner channels consumed by each learner."""

  def receive_quorum(
      self,
      key: MessageKey,
      min_ready: int,
      *,
      learner_ids: Collection[int] | None = None,
      timeout_seconds: float | None = None,
  ) -> dict[int, Any]:
    """Collects `key` from at least `min_ready` available learners.

    Returns a dictionary mapping sorted participating learner IDs to payloads.
    """

  def broadcast_to_learners(
      self,
      key: MessageKey,
      payload: Any,
      learner_ids: Collection[int] | None = None,
      *,
      skip_unavailable: bool = True,
  ) -> list[int]:
    """Broadcasts `(key, payload)` to target learners, returning sorted delivered IDs."""

  def mark_learner_unavailable(self, learner_id: int, error: BaseException | None = None) -> None:
    """Isolates a single learner as unavailable without aborting healthy learners."""

  def mark_learner_available(self, learner_id: int) -> None:
    """Restores a previously unavailable learner to the available set."""

  def is_learner_available(self, learner_id: int) -> bool:
    """Returns True iff `learner_id` is currently available."""

  def available_learner_ids(self) -> list[int]:
    """Returns sorted IDs of all currently available learners."""

  def unavailable_learner_ids(self) -> list[int]:
    """Returns sorted IDs of all currently unavailable learners."""

  def mark_learner_ready(self) -> None:
    """Signals that a learner finished startup and is ready for steady-state deadlines."""

  def abort(self, cause: BaseException | None = None) -> None:
    """Aborts the entire transport so all waiting participants unblock with an error."""

  def raise_if_aborted(self, context: str) -> None:
    """Raises `TransportAborted` if the transport has been aborted."""
