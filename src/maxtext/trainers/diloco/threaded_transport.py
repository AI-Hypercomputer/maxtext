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

"""In-process message passing between threaded DiLoCo learners and the syncer."""

from collections.abc import Collection
import math
import queue
import threading
import time
import traceback
from typing import Any

from maxtext.trainers.diloco.utils.transport_protocol import MessageKey
from maxtext.utils import max_logging

# Longest a waiting thread goes without checking for an abort or unavailability.
_POLL_SECONDS = 1.0


class TransportAborted(RuntimeError):
  """Raised in every waiting thread once any participant has aborted the transport.

  Its `__cause__` is the exception the first aborting participant passed to `ThreadedTransport.abort`, if any.
  """


class UnavailableError(RuntimeError):
  """Raised when an operation targets an unavailable learner or quorum cannot be met.

  Unlike `TransportAborted`, per-learner `UnavailableError` is scoped to the failed
  learner and does not abort healthy learners.
  """

  def __init__(self, message: str, *, learner_id: int | None = None):
    super().__init__(message)
    self.learner_id = learner_id


class Mailbox:
  """Single-consumer queue that delivers messages by key and buffers ones that arrive early."""

  def __init__(
      self,
      transport: "ThreadedTransport",
      timeout_seconds: float,
      *,
      learner_id: int | None = None,
  ):
    self._queue: queue.Queue[tuple[MessageKey, Any]] = queue.Queue()
    self._early: dict[MessageKey, Any] = {}
    self._transport = transport
    self._timeout_seconds = timeout_seconds
    self._learner_id = learner_id

  def put(self, key: MessageKey, payload: Any, *, fault_tolerant: bool = False) -> None:
    if fault_tolerant and self._learner_id is not None:
      self._transport.raise_if_learner_unavailable(self._learner_id, "while sending a message")
    self._queue.put((key, payload))
    self._transport.record_activity()

  def _drain_available(self) -> None:
    """Moves all currently queued messages into `_early` without blocking."""
    while True:
      try:
        k, payload = self._queue.get_nowait()
      except queue.Empty:
        return
      self._early[k] = payload

  def try_get(self, key: MessageKey, *, evict_older: bool = False) -> tuple[bool, Any]:
    """Non-blocking lookup for `key`, optionally evicting stale keys with smaller step."""
    self._drain_available()
    if evict_older:
      for stale_key in [k for k in self._early if k[1] == key[1] and k[0] < key[0]]:
        self._early.pop(stale_key, None)
    if key in self._early:
      return True, self._early.pop(key)
    return False, None

  def get_next(self, *, fault_tolerant: bool = False) -> tuple[MessageKey, Any]:
    """Returns the oldest `(key, payload)`.

    Before the transport's startup readiness barrier completes (if enabled), waits do not time out (they still
    observe aborts). Once active, the timeout bounds silence across all mailboxes of the transport and resets
    whenever any mailbox receives a message.

    Args:
      fault_tolerant: If True, raises `UnavailableError` for this mailbox's learner if that
        learner has been marked unavailable, without aborting healthy learners.

    Raises:
      TransportAborted: The transport was aborted before a message arrived.
      UnavailableError: `fault_tolerant=True` and this mailbox's learner is unavailable.
      TimeoutError: No mailbox received any message within `timeout_seconds` after startup completed.
    """
    while True:
      self._transport.raise_if_aborted("while waiting for a message")
      if fault_tolerant and self._learner_id is not None:
        self._transport.raise_if_learner_unavailable(self._learner_id, "while waiting for a message")
      if self._transport.deadlines_active:
        remaining = self._transport.last_activity + self._timeout_seconds - time.monotonic()
        wait = max(0.0, min(_POLL_SECONDS, remaining))
      else:
        wait = _POLL_SECONDS
      try:
        return self._queue.get(timeout=wait)
      except queue.Empty:
        if fault_tolerant and self._learner_id is not None:
          self._transport.raise_if_learner_unavailable(self._learner_id, "while waiting for a message")
        if self._transport.deadlines_active and time.monotonic() - self._transport.last_activity >= self._timeout_seconds:
          raise TimeoutError(f"No transport progress within {self._timeout_seconds} s.") from None

  def get(self, key: MessageKey, *, fault_tolerant: bool = False) -> Any:
    """Returns the payload for `key`, buffering messages with other keys until they are asked for."""
    while key not in self._early:
      k, payload = self.get_next(fault_tolerant=fault_tolerant)
      self._early[k] = payload
    return self._early.pop(key)


class ThreadedTransport:
  """One mailbox per direction per learner, with optional per-learner fault isolation.

  `to_syncer[i]` is consumed by the syncer, `to_learner[i]` by learner `i`.
  """

  def __init__(self, num_learners: int, timeout_seconds: float, *, wait_for_ready: bool = False):
    self._num_learners = num_learners
    self._timeout_seconds = timeout_seconds
    self._abort_event = threading.Event()
    self._abort_lock = threading.Lock()
    self._cause: BaseException | None = None
    self._deadlines_active = threading.Event()
    self._last_activity = time.monotonic()
    self._activity_cond = threading.Condition()
    self._event_gen = 0
    self._availability_lock = threading.Lock()
    self._unavailable_learners: dict[int, BaseException | None] = {}
    self._ready_barrier: threading.Barrier | None = None
    if wait_for_ready:
      self._ready_barrier = threading.Barrier(num_learners, action=self._on_all_learners_ready)
    else:
      self._deadlines_active.set()
    self.to_syncer = [Mailbox(self, timeout_seconds, learner_id=i) for i in range(num_learners)]
    self.to_learner = [Mailbox(self, timeout_seconds, learner_id=i) for i in range(num_learners)]

  def _notify_state_change(self) -> None:
    with self._activity_cond:
      self._event_gen += 1
      self._activity_cond.notify_all()

  def _validate_learner_id(self, learner_id: int) -> int:
    if isinstance(learner_id, bool) or not isinstance(learner_id, int):
      raise TypeError(f"learner_id must be an int, got {type(learner_id).__name__}.")
    if not 0 <= learner_id < self._num_learners:
      raise ValueError(f"learner_id ({learner_id}) out of range [0, {self._num_learners}).")
    return learner_id

  @property
  def num_learners(self) -> int:
    return self._num_learners

  def _on_all_learners_ready(self) -> None:
    self._last_activity = time.monotonic()
    self._deadlines_active.set()
    self._notify_state_change()

  @property
  def deadlines_active(self) -> bool:
    return self._deadlines_active.is_set()

  @property
  def last_activity(self) -> float:
    return self._last_activity

  def record_activity(self) -> None:
    """Records message progress, resetting steady-state transport deadlines."""
    self._last_activity = time.monotonic()
    self._notify_state_change()

  def mark_learner_ready(self) -> None:
    """Waits until every learner finishes startup and its first compiled step, then activates deadlines."""
    if self._ready_barrier is None:
      return
    self.raise_if_aborted("before the startup readiness barrier")
    try:
      self._ready_barrier.wait()
    except threading.BrokenBarrierError:
      self.raise_if_aborted("at the startup readiness barrier")
      raise

  def mark_learner_unavailable(self, learner_id: int, error: BaseException | None = None) -> None:
    """Marks a single learner unavailable without aborting healthy learners.

    Args:
      learner_id: Learner index in `[0, num_learners)`.
      error: Optional root cause for this learner's failure. Only the first error is kept
        if the learner is marked unavailable more than once.
    """
    lid = self._validate_learner_id(learner_id)
    with self._availability_lock:
      if lid in self._unavailable_learners:
        return
      self._unavailable_learners[lid] = error
    self._notify_state_change()
    if error is not None:
      max_logging.log(f"Threaded DiLoCo: isolating learner {lid} as unavailable due to {type(error).__name__}: {error}")

  def mark_learner_available(self, learner_id: int) -> None:
    """Marks a previously unavailable learner as available again."""
    lid = self._validate_learner_id(learner_id)
    with self._availability_lock:
      self._unavailable_learners.pop(lid, None)
    self._notify_state_change()

  def is_learner_available(self, learner_id: int) -> bool:
    """Returns True iff `learner_id` has not been marked unavailable."""
    lid = self._validate_learner_id(learner_id)
    with self._availability_lock:
      return lid not in self._unavailable_learners

  def learner_error(self, learner_id: int) -> BaseException | None:
    """Returns the error recorded when `learner_id` became unavailable, or None."""
    lid = self._validate_learner_id(learner_id)
    with self._availability_lock:
      return self._unavailable_learners.get(lid)

  def available_learner_ids(self) -> list[int]:
    """Returns sorted IDs of all currently available learners."""
    with self._availability_lock:
      return [lid for lid in range(self._num_learners) if lid not in self._unavailable_learners]

  def unavailable_learner_ids(self) -> list[int]:
    """Returns sorted IDs of all currently unavailable learners."""
    with self._availability_lock:
      return sorted(self._unavailable_learners)

  def raise_if_learner_unavailable(self, learner_id: int, context: str = "") -> None:
    """Raises `UnavailableError` scoped to `learner_id` if that learner is unavailable."""
    lid = self._validate_learner_id(learner_id)
    with self._availability_lock:
      if lid not in self._unavailable_learners:
        return
      error = self._unavailable_learners[lid]
    ctx_part = f" {context}" if context else ""
    suffix = f": {type(error).__name__}: {error}" if error is not None else "."
    raise UnavailableError(
        f"Learner {lid} is unavailable{ctx_part}{suffix}",
        learner_id=lid,
    ) from error

  def receive_quorum(
      self,
      key: MessageKey,
      min_ready: int,
      *,
      learner_ids: Collection[int] | None = None,
      timeout_seconds: float | None = None,
  ) -> dict[int, Any]:
    """Receives `key` from at least `min_ready` available learners without failing on isolated learners.

    Args:
      key: Message key `(step, fragment_idx)` to collect from `to_syncer`.
      min_ready: Minimum number of learners required to complete the quorum (`1 <= min_ready <= num_learners`).
      learner_ids: Optional subset of candidate learner IDs. Defaults to all learners.
      timeout_seconds: Optional explicit timeout override in seconds.

    Returns:
      Dictionary mapping sorted participating learner IDs to their received payloads.

    Raises:
      ValueError: If `min_ready` is out of `[1, num_learners]`.
      TransportAborted: If the whole transport was aborted.
      UnavailableError: If fewer than `min_ready` candidate learners remain available.
      TimeoutError: If the deadline expires before `min_ready` payloads arrive.
    """
    if isinstance(min_ready, bool) or not isinstance(min_ready, int) or not 1 <= min_ready <= self._num_learners:
      raise ValueError(f"min_ready ({min_ready}) must satisfy 1 <= min_ready <= num_learners ({self._num_learners}).")
    candidates = (
        set(range(self._num_learners)) if learner_ids is None else {self._validate_learner_id(lid) for lid in learner_ids}
    )
    collected: dict[int, Any] = {}
    remaining = set(candidates)
    if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds < 0.0):
      raise ValueError(f"timeout_seconds must be finite and non-negative, got {timeout_seconds}.")
    effective_timeout = self._timeout_seconds if timeout_seconds is None else timeout_seconds
    start_time = time.monotonic()

    while True:
      self.raise_if_aborted("while waiting for a quorum")
      with self._activity_cond:
        gen = self._event_gen

      for lid in list(remaining):
        if not self.is_learner_available(lid):
          remaining.remove(lid)
          continue
        found, payload = self.to_syncer[lid].try_get(key, evict_older=True)
        if found:
          collected[lid] = payload
          remaining.remove(lid)

      if len(collected) >= min_ready:
        return {lid: collected[lid] for lid in sorted(collected)}

      if len(collected) + len(remaining) < min_ready:
        raise UnavailableError(
            f"Cannot reach quorum of {min_ready} for key {key}: "
            f"only {len(collected) + len(remaining)} candidate learners remain available "
            f"(unavailable: {self.unavailable_learner_ids()})."
        )

      if timeout_seconds is not None:
        elapsed = time.monotonic() - start_time
        if elapsed >= effective_timeout:
          raise TimeoutError(
              f"Quorum of {min_ready} for key {key} not reached within {effective_timeout} s "
              f"(received {len(collected)})."
          )
        wait = min(_POLL_SECONDS, max(0.0, effective_timeout - elapsed))
      elif self.deadlines_active:
        remaining_time = self._last_activity + effective_timeout - time.monotonic()
        if remaining_time <= 0.0:
          raise TimeoutError(f"No transport progress within {effective_timeout} s.")
        wait = min(_POLL_SECONDS, remaining_time)
      else:
        wait = _POLL_SECONDS

      with self._activity_cond:
        if self._event_gen == gen:
          self._activity_cond.wait(timeout=wait)

  def broadcast_to_learners(
      self,
      key: MessageKey,
      payload: Any,
      learner_ids: Collection[int] | None = None,
      *,
      skip_unavailable: bool = True,
  ) -> list[int]:
    """Broadcasts `(key, payload)` to `to_learner` mailboxes with optional fault isolation.

    Args:
      key: Message key `(step, fragment_idx)`.
      payload: Payload to enqueue for each delivered learner.
      learner_ids: Optional target learner IDs. Defaults to all learners.
      skip_unavailable: If True, silently skips unavailable learners. If False, raises
        `UnavailableError` if any target learner is unavailable.

    Returns:
      Sorted list of learner IDs that received the broadcast.
    """
    targets = (
        list(range(self._num_learners))
        if learner_ids is None
        else sorted({self._validate_learner_id(lid) for lid in learner_ids})
    )
    if not skip_unavailable:
      for lid in targets:
        self.raise_if_learner_unavailable(lid, "while broadcasting")
    delivered: list[int] = []
    for lid in targets:
      if skip_unavailable and not self.is_learner_available(lid):
        continue
      self.to_learner[lid].put(key, payload, fault_tolerant=not skip_unavailable)
      delivered.append(lid)
    return delivered

  def abort(self, cause: BaseException | None = None) -> None:
    """Makes every current and future wait raise `TransportAborted`.

    Args:
      cause: The failure that made the caller abort. Only the first abort's cause is kept and logged; it is the root
        cause, and every later failure is a consequence of the abort.
    """
    with self._abort_lock:
      if self._abort_event.is_set():
        return
      self._cause = cause
      self._abort_event.set()
    if self._ready_barrier is not None:
      self._ready_barrier.abort()
    self._notify_state_change()
    if cause is not None:
      details = "".join(traceback.format_exception(cause)).rstrip()
      max_logging.log(f"Threaded DiLoCo: stopping every thread because of {type(cause).__name__}: {cause}\n{details}")

  @property
  def aborted(self) -> bool:
    return self._abort_event.is_set()

  @property
  def is_aborted(self) -> bool:
    return self._abort_event.is_set()

  @property
  def cause(self) -> BaseException | None:
    """The cause passed to the first `abort` call, or None."""
    return self._cause

  def raise_if_aborted(self, context: str) -> None:
    """Raises `TransportAborted`, chained to the root cause, if the transport has been aborted."""
    if not self._abort_event.is_set():
      return
    cause = self._cause
    suffix = f": {type(cause).__name__}: {cause}" if cause is not None else "."
    raise TransportAborted(f"Transport aborted by another threaded DiLoCo participant {context}{suffix}") from cause
