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

"""Watermarked mailboxes and channels between Decoupled DiLoCo learners and the outer syncer.

Stdlib only (no JAX). Time is read only through an injected `clock_fn` (never `time.sleep`), and every path accepts
`payload=None` so the virtual-time simulator can drive metadata-only messages through the production code.

A channel holds K learner->syncer (`to_syncer`) and K syncer->learner (`to_learner`) mailboxes. A mailbox keeps
envelopes sorted by `order_key` for non-consuming peeks, plus a watermark below which envelopes are evicted. Payloads
that leave a mailbox other than through a peek (watermark eviction, rejection below the watermark, replacement by a
same-key envelope, `clear`) are released exactly once if they implement `Releasable`.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterable, Sequence
import dataclasses
import threading
import time
from typing import Generic, Protocol, TypeVar, runtime_checkable

from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, UNINITIALIZED_STEP

T = TypeVar("T")
ToSyncerT = TypeVar("ToSyncerT")  # Payload type of learner -> syncer envelopes.
ToLearnerT = TypeVar("ToLearnerT")  # Payload type of syncer -> learner envelopes.

ClockFn = Callable[[], float]


class MailboxAborted(RuntimeError):
  """Raised by waits after the channel is aborted; `__cause__` is the first recorded root cause."""


@runtime_checkable
class Releasable(Protocol):
  """Payload owning a resource (e.g. a staged host snapshot) that must be freed when its envelope is dropped."""

  def release(self) -> None:
    ...


@dataclasses.dataclass(frozen=True)
class Envelope(Generic[T]):
  """One message. Frozen because non-consuming peeks hand the same instance to several threads."""

  sender_id: int
  order_key: int  # syncer_step for syncer -> learner, learner_step for learner -> syncer.
  timestamp: CompositeTimestamp
  payload: T | None = None  # None for metadata-only messages (virtual-time simulation).


def _release_payloads(envelopes: Iterable[Envelope[T]]) -> None:
  for envelope in envelopes:
    if isinstance(envelope.payload, Releasable):
      envelope.payload.release()


class TimestampedStore(Generic[T]):
  """Envelopes sorted by `order_key`, with non-consuming peeks and watermark-based eviction.

  The watermark is the inclusive lower bound of retained keys: envelopes with `order_key < watermark` were evicted or
  rejected, which lets readers detect missed messages via `has_evicted_since`. Not thread-safe.

  The `*_detached` variants do the same bookkeeping but return the dropped envelopes instead of releasing them, so a
  thread-safe wrapper can release payloads after dropping its lock.
  """

  def __init__(self) -> None:
    self._keys: list[int] = []
    self._envelopes: list[Envelope[T]] = []
    self._watermark = UNINITIALIZED_STEP

  def put(self, envelope: Envelope[T]) -> bool:
    """Inserts in key order, replacing a same-key envelope. Returns False (and releases) if below the watermark."""
    accepted, dropped = self.put_detached(envelope)
    _release_payloads(dropped)
    return accepted

  def put_detached(self, envelope: Envelope[T]) -> tuple[bool, list[Envelope[T]]]:
    """Like `put`, but returns the rejected or superseded envelopes for the caller to release."""
    if envelope.order_key < self._watermark:
      return False, [envelope]
    idx = bisect.bisect_left(self._keys, envelope.order_key)
    if idx < len(self._keys) and self._keys[idx] == envelope.order_key:
      superseded = self._envelopes[idx]
      self._envelopes[idx] = envelope
      # Re-putting the same payload (e.g. a replayed envelope) must not release the payload that stays buffered.
      return True, [] if superseded.payload is envelope.payload else [superseded]
    self._keys.insert(idx, envelope.order_key)
    self._envelopes.insert(idx, envelope)
    return True, []

  def peek_latest(self) -> Envelope[T] | None:
    """Non-consuming peek at the highest-key envelope."""
    return self._envelopes[-1] if self._envelopes else None

  def peek_all_since(self, exclusive_after_key: int) -> list[Envelope[T]]:
    """Non-consuming copy of all envelopes with `order_key > exclusive_after_key`, ascending."""
    return self._envelopes[bisect.bisect_right(self._keys, exclusive_after_key) :]

  def advance_watermark(self, new_watermark: int) -> int:
    """Evicts (and releases) envelopes with `order_key < new_watermark`; returns how many. Never moves backwards."""
    evicted = self.advance_watermark_detached(new_watermark)
    _release_payloads(evicted)
    return len(evicted)

  def advance_watermark_detached(self, new_watermark: int) -> list[Envelope[T]]:
    if new_watermark <= self._watermark:
      return []
    self._watermark = new_watermark
    cut = bisect.bisect_left(self._keys, new_watermark)
    evicted = self._envelopes[:cut]
    del self._keys[:cut]
    del self._envelopes[:cut]
    return evicted

  def has_evicted_since(self, last_seen_key: int) -> bool:
    """True if a key in `(last_seen_key, watermark)` may have been evicted, i.e. `watermark > last_seen_key + 1`."""
    return self._watermark > last_seen_key + 1

  def clear(self) -> None:
    """Drops (and releases) every envelope and resets the watermark, e.g. when a learner rejoins."""
    _release_payloads(self.clear_detached())

  def clear_detached(self) -> list[Envelope[T]]:
    dropped = self._envelopes
    self._keys = []
    self._envelopes = []
    self._watermark = UNINITIALIZED_STEP
    return dropped


def _latest_key_exceeds(store: TimestampedStore[T], exclusive_after_key: int) -> bool:
  latest = store.peek_latest()
  return latest is not None and latest.order_key > exclusive_after_key


class WatermarkedMailbox(Protocol[T]):
  """Transport-agnostic mailbox surface that policies program against."""

  def put(self, envelope: Envelope[T]) -> bool:
    ...

  def peek_latest(self) -> Envelope[T] | None:
    ...

  def peek_all_since(self, exclusive_after_key: int) -> list[Envelope[T]]:
    ...

  def advance_watermark(self, new_watermark: int) -> int:
    ...

  def has_evicted_since(self, last_seen_key: int) -> bool:
    ...

  def wait_for_key(self, exclusive_after_key: int, timeout: float | None = None) -> bool:
    ...

  def clear(self) -> None:
    ...


def _wait_until(
    cond: threading.Condition,
    predicate: Callable[[], bool],
    raise_if_aborted: Callable[[], None],
    clock_fn: ClockFn,
    timeout: float | None,
) -> bool:
  """Blocks on `cond` until `predicate()` holds (True) or `timeout` seconds pass according to `clock_fn` (False).

  `predicate` and the abort check run with `cond` held, and notifiers take `cond` before notifying, so no wakeup is
  lost. Only `clock_fn` decides expiry (a fake clock can expire a timeout without real waiting); the real-time bound
  passed to `cond.wait` just schedules the next re-check.
  """
  deadline = None if timeout is None else clock_fn() + timeout
  with cond:
    while True:
      raise_if_aborted()
      if predicate():
        return True
      if deadline is None:
        cond.wait()
      else:
        remaining = deadline - clock_fn()
        if remaining <= 0.0:
          return False
        cond.wait(remaining)


class SingleThreadMailbox(Generic[T]):
  """Non-blocking `WatermarkedMailbox` for single-threaded virtual-time simulation.

  `wait_for_key` only reports whether a matching envelope is already buffered: in a single thread nothing can arrive
  while waiting, so the simulator's event loop advances time and delivers messages instead.
  """

  def __init__(self, raise_if_aborted: Callable[[], None], on_put: Callable[[], None] | None = None):
    self._raise_if_aborted = raise_if_aborted
    self._on_put = on_put
    self._store: TimestampedStore[T] = TimestampedStore()

  def put(self, envelope: Envelope[T]) -> bool:
    accepted = self._store.put(envelope)
    if self._on_put is not None:
      self._on_put()
    return accepted

  def peek_latest(self) -> Envelope[T] | None:
    return self._store.peek_latest()

  def peek_all_since(self, exclusive_after_key: int) -> list[Envelope[T]]:
    return self._store.peek_all_since(exclusive_after_key)

  def advance_watermark(self, new_watermark: int) -> int:
    return self._store.advance_watermark(new_watermark)

  def has_evicted_since(self, last_seen_key: int) -> bool:
    return self._store.has_evicted_since(last_seen_key)

  def wait_for_key(self, exclusive_after_key: int, timeout: float | None = None) -> bool:
    del timeout  # Never blocks; see the class docstring.
    self._raise_if_aborted()
    return _latest_key_exceeds(self._store, exclusive_after_key)

  def clear(self) -> None:
    self._store.clear()


class InterThreadMailbox(Generic[T]):
  """Thread-safe `WatermarkedMailbox`: a `TimestampedStore` guarded by a condition variable.

  Payload `release()` calls and the `on_put` hook run after the mailbox lock is dropped, so they may take other locks
  (e.g. a host snapshot store, or the channel's `syncer_wakeup`) without risking lock-order inversion.
  """

  def __init__(
      self,
      raise_if_aborted: Callable[[], None],
      on_put: Callable[[], None] | None = None,
      clock_fn: ClockFn = time.monotonic,
  ):
    self._raise_if_aborted = raise_if_aborted
    self._on_put = on_put
    self._clock_fn = clock_fn
    self._cond = threading.Condition(threading.Lock())
    self._store: TimestampedStore[T] = TimestampedStore()

  def put(self, envelope: Envelope[T]) -> bool:
    with self._cond:
      accepted, dropped = self._store.put_detached(envelope)
      self._cond.notify_all()
    _release_payloads(dropped)
    if self._on_put is not None:
      self._on_put()
    return accepted

  def peek_latest(self) -> Envelope[T] | None:
    with self._cond:
      return self._store.peek_latest()

  def peek_all_since(self, exclusive_after_key: int) -> list[Envelope[T]]:
    with self._cond:
      return self._store.peek_all_since(exclusive_after_key)

  def advance_watermark(self, new_watermark: int) -> int:
    with self._cond:
      evicted = self._store.advance_watermark_detached(new_watermark)
    _release_payloads(evicted)
    return len(evicted)

  def has_evicted_since(self, last_seen_key: int) -> bool:
    with self._cond:
      return self._store.has_evicted_since(last_seen_key)

  def wait_for_key(self, exclusive_after_key: int, timeout: float | None = None) -> bool:
    """Blocks until an envelope with `order_key > exclusive_after_key` is buffered (True) or `timeout` expires (False).

    Raises:
      MailboxAborted: if the channel is aborted before or while waiting.
    """
    return _wait_until(
        self._cond,
        lambda: _latest_key_exceeds(self._store, exclusive_after_key),
        self._raise_if_aborted,
        self._clock_fn,
        timeout,
    )

  def clear(self) -> None:
    with self._cond:
      dropped = self._store.clear_detached()
    _release_payloads(dropped)

  def notify_all(self) -> None:
    """Wakes every thread blocked in `wait_for_key` so it re-checks its key and the abort state."""
    with self._cond:
      self._cond.notify_all()


class _AbortState:
  """First-cause-wins abort record shared by a channel and its mailboxes. Its lock is a leaf lock."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._aborted = False
    self._cause: BaseException | None = None

  def record(self, cause: BaseException | None) -> None:
    with self._lock:
      if not self._aborted:
        self._aborted = True
        self._cause = cause

  def raise_if_aborted(self) -> None:
    with self._lock:
      aborted, cause = self._aborted, self._cause
    if aborted:
      raise MailboxAborted(f"Decoupled DiLoCo channel was aborted (cause: {cause!r}).") from cause


def _check_num_learners(num_learners: int) -> None:
  if num_learners < 1:
    raise ValueError(f"num_learners must be >= 1, got {num_learners}.")


def _check_learner_id(learner_id: int, num_learners: int) -> None:
  # Explicit range check: a negative index would silently address another learner's mailbox.
  if not 0 <= learner_id < num_learners:
    raise ValueError(f"learner_id={learner_id} is out of range for num_learners={num_learners}.")


def _inject_replay_messages(mailbox: WatermarkedMailbox[T], learner_id: int, envelopes: Sequence[Envelope[T]]) -> None:
  for envelope in envelopes:  # Validate everything before inserting anything.
    if envelope.sender_id != learner_id:
      raise ValueError(f"Cannot replay an envelope from sender {envelope.sender_id} as learner {learner_id}.")
  for envelope in envelopes:
    # A dropped replay message would leave the restored run waiting for an update that never comes.
    if not mailbox.put(envelope):
      raise ValueError(
          f"Replayed envelope order_key={envelope.order_key} of learner {learner_id} is below the mailbox watermark."
      )


class SingleThreadChannel(Generic[ToSyncerT, ToLearnerT]):
  """Non-blocking counterpart of `InterThreadChannel` for single-threaded virtual-time simulation.

  Same surface minus the `syncer_wakeup` condition. Its waits never block (see `SingleThreadMailbox`), so an event
  loop must drive policies through their non-blocking entry points.
  """

  def __init__(self, num_learners: int):
    _check_num_learners(num_learners)
    self._abort = _AbortState()
    self._syncer_activity = 0
    self.to_syncer: tuple[SingleThreadMailbox[ToSyncerT], ...] = tuple(
        SingleThreadMailbox(self.raise_if_aborted, on_put=self._record_syncer_activity) for _ in range(num_learners)
    )
    self.to_learner: tuple[SingleThreadMailbox[ToLearnerT], ...] = tuple(
        SingleThreadMailbox(self.raise_if_aborted) for _ in range(num_learners)
    )

  @property
  def num_learners(self) -> int:
    return len(self.to_syncer)

  @property
  def syncer_activity(self) -> int:
    """Count of `to_syncer` puts and participant resets so far."""
    return self._syncer_activity

  def wait_for_syncer_wakeup(self, observed_activity: int, timeout: float | None = None) -> bool:
    """Returns whether `syncer_activity > observed_activity`, without blocking."""
    del timeout  # Never blocks; see the class docstring.
    self.raise_if_aborted()
    return self._syncer_activity > observed_activity

  def reset_participant(self, learner_id: int) -> None:
    """Clears learner `learner_id`'s two mailboxes (releasing payloads, resetting watermarks); others are untouched."""
    _check_learner_id(learner_id, self.num_learners)
    self.to_syncer[learner_id].clear()
    self.to_learner[learner_id].clear()
    self._record_syncer_activity()

  def abort(self, cause: BaseException | None) -> None:
    """Records `cause` if this is the first abort; later waits and `raise_if_aborted` raise `MailboxAborted`."""
    self._abort.record(cause)

  def raise_if_aborted(self) -> None:
    self._abort.raise_if_aborted()

  def inject_replay_messages(self, learner_id: int, envelopes: Sequence[Envelope[ToSyncerT]]) -> None:
    """Re-delivers logged learner -> syncer envelopes into `to_syncer[learner_id]` on restore."""
    _check_learner_id(learner_id, self.num_learners)
    _inject_replay_messages(self.to_syncer[learner_id], learner_id, envelopes)

  def _record_syncer_activity(self) -> None:
    self._syncer_activity += 1


class InterThreadChannel(Generic[ToSyncerT, ToLearnerT]):
  """K learner <-> syncer mailbox pairs shared by the threads of one controller process.

  `syncer_activity` counts every `to_syncer` put and every `reset_participant` (the events that can change a quorum
  decision) and is guarded by `syncer_wakeup`. The syncer reads it *before* inspecting the mailboxes and passes it to
  `wait_for_syncer_wakeup`, so a put landing between the inspection and the wait is never missed.

  Locking: mailboxes call `on_put` after dropping their own lock, and no channel method holds `syncer_wakeup` while
  taking a mailbox lock; the abort lock is a leaf taken briefly inside waits. The locks therefore cannot form a cycle.
  """

  def __init__(self, num_learners: int, clock_fn: ClockFn = time.monotonic):
    _check_num_learners(num_learners)
    self._clock_fn = clock_fn
    self._abort = _AbortState()
    # Reentrant (the Condition default) so `syncer_activity` can be read while holding `syncer_wakeup`.
    self._syncer_wakeup = threading.Condition()
    self._syncer_activity = 0
    self.to_syncer: tuple[InterThreadMailbox[ToSyncerT], ...] = tuple(
        InterThreadMailbox(self.raise_if_aborted, on_put=self._record_syncer_activity, clock_fn=clock_fn)
        for _ in range(num_learners)
    )
    self.to_learner: tuple[InterThreadMailbox[ToLearnerT], ...] = tuple(
        InterThreadMailbox(self.raise_if_aborted, clock_fn=clock_fn) for _ in range(num_learners)
    )

  @property
  def num_learners(self) -> int:
    return len(self.to_syncer)

  @property
  def syncer_wakeup(self) -> threading.Condition:
    """Condition notified whenever `syncer_activity` increments or the channel is aborted."""
    return self._syncer_wakeup

  @property
  def syncer_activity(self) -> int:
    """Count of `to_syncer` puts and participant resets so far."""
    with self._syncer_wakeup:
      return self._syncer_activity

  def wait_for_syncer_wakeup(self, observed_activity: int, timeout: float | None = None) -> bool:
    """Blocks until `syncer_activity > observed_activity` (True) or `timeout` expires per `clock_fn` (False).

    Raises:
      MailboxAborted: if the channel is aborted before or while waiting.
    """
    return _wait_until(
        self._syncer_wakeup,
        lambda: self._syncer_activity > observed_activity,
        self.raise_if_aborted,
        self._clock_fn,
        timeout,
    )

  def reset_participant(self, learner_id: int) -> None:
    """Clears learner `learner_id`'s two mailboxes (releasing payloads, resetting watermarks); others are untouched."""
    _check_learner_id(learner_id, self.num_learners)
    self.to_syncer[learner_id].clear()
    self.to_learner[learner_id].clear()
    self._record_syncer_activity()

  def abort(self, cause: BaseException | None) -> None:
    """Records `cause` if this is the first abort and wakes every blocked waiter so it raises `MailboxAborted`."""
    self._abort.record(cause)
    for mailbox in self.to_syncer + self.to_learner:
      mailbox.notify_all()
    with self._syncer_wakeup:
      self._syncer_wakeup.notify_all()

  def raise_if_aborted(self) -> None:
    self._abort.raise_if_aborted()

  def inject_replay_messages(self, learner_id: int, envelopes: Sequence[Envelope[ToSyncerT]]) -> None:
    """Re-delivers logged learner -> syncer envelopes into `to_syncer[learner_id]` on restore, waking the syncer."""
    _check_learner_id(learner_id, self.num_learners)
    _inject_replay_messages(self.to_syncer[learner_id], learner_id, envelopes)

  def _record_syncer_activity(self) -> None:
    with self._syncer_wakeup:
      self._syncer_activity += 1
      self._syncer_wakeup.notify_all()
