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
same-key envelope, `clear`/`reset`) are released exactly once if they implement `Releasable`. A `Releasable` payload
must therefore belong to exactly one envelope in one mailbox: never broadcast the same releasable object to several
mailboxes (non-releasable payloads, e.g. plain arrays or `None`, may be shared freely).

Timeouts are measured with `clock_fn`. Between clock reads a waiter blocks for at most its remaining timeout in real
seconds, so whoever advances a fake or virtual clock from another thread must call the channel's `wake_waiters()`
for blocked waiters to re-read it.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterable, Sequence
import dataclasses
import math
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
  """Releases every `Releasable` payload, even if some `release()` calls raise; then re-raises the first error."""
  errors: list[Exception] = []
  for envelope in envelopes:
    if isinstance(envelope.payload, Releasable):
      try:
        envelope.payload.release()
      except Exception as e:  # pylint: disable=broad-exception-caught
        errors.append(e)  # Re-raised below, after every other payload got its chance to release.
  if errors:
    for error in errors[1:]:
      errors[0].add_note(f"Releasing another payload also failed: {error!r}")
    raise errors[0]


class TimestampedStore(Generic[T]):
  """Envelopes sorted by `order_key`, with non-consuming peeks and watermark-based eviction.

  The watermark is the inclusive lower bound of accepted keys: envelopes with `order_key < watermark` are evicted or
  rejected on arrival. The store also remembers the highest key it ever dropped (evicted, rejected or cleared), which
  lets readers detect missed messages via `has_evicted_since`. Not thread-safe.

  The `*_detached` variants do the same bookkeeping but return the dropped envelopes instead of releasing them, so a
  thread-safe wrapper can release payloads after dropping its lock.
  """

  def __init__(self) -> None:
    self._keys: list[int] = []
    self._envelopes: list[Envelope[T]] = []
    self._watermark = UNINITIALIZED_STEP
    self._max_dropped_key: int | None = None  # None until something is dropped.

  @property
  def watermark(self) -> int:
    return self._watermark

  def _record_dropped(self, key: int) -> None:
    if self._max_dropped_key is None or key > self._max_dropped_key:
      self._max_dropped_key = key

  def put(self, envelope: Envelope[T]) -> bool:
    """Inserts in key order, replacing a same-key envelope. Returns False (and releases) if below the watermark."""
    accepted, dropped = self.put_detached(envelope)
    _release_payloads(dropped)
    return accepted

  def put_detached(self, envelope: Envelope[T]) -> tuple[bool, list[Envelope[T]]]:
    """Like `put`, but returns the rejected or superseded envelopes for the caller to release."""
    if envelope.order_key < self._watermark:
      self._record_dropped(envelope.order_key)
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
    """Like `advance_watermark`, but returns the evicted envelopes for the caller to release."""
    if new_watermark <= self._watermark:
      return []
    self._watermark = new_watermark
    cut = bisect.bisect_left(self._keys, new_watermark)
    evicted = self._envelopes[:cut]
    del self._keys[:cut]
    del self._envelopes[:cut]
    if evicted:
      self._record_dropped(evicted[-1].order_key)
    return evicted

  def has_evicted_since(self, last_seen_key: int) -> bool:
    """True if an envelope with `order_key > last_seen_key` was dropped (evicted, rejected or cleared) since `reset`."""
    return self._max_dropped_key is not None and self._max_dropped_key > last_seen_key

  def clear(self) -> None:
    """Drops (and releases) every envelope, keeping the watermark and the dropped-key history."""
    _release_payloads(self.clear_detached())

  def clear_detached(self) -> list[Envelope[T]]:
    dropped = self._envelopes
    if dropped:
      self._record_dropped(dropped[-1].order_key)
    self._keys = []
    self._envelopes = []
    return dropped

  def reset(self) -> None:
    """Drops (and releases) every envelope and forgets the watermark and history, e.g. for a rejoining sender."""
    _release_payloads(self.reset_detached())

  def reset_detached(self) -> list[Envelope[T]]:
    dropped = self._envelopes
    self._keys = []
    self._envelopes = []
    self._watermark = UNINITIALIZED_STEP
    self._max_dropped_key = None
    return dropped


def _latest_key_exceeds(store: TimestampedStore[T], exclusive_after_key: int) -> bool:
  latest = store.peek_latest()
  return latest is not None and latest.order_key > exclusive_after_key


class WatermarkedMailbox(Protocol[T]):
  """Transport-agnostic mailbox surface that policies program against."""

  @property
  def watermark(self) -> int:
    ...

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

  def reset(self) -> None:
    ...


def _check_timeout(timeout: float | None) -> None:
  if timeout is not None and not (math.isfinite(timeout) and timeout >= 0.0):
    raise ValueError(f"timeout must be None (wait forever) or a finite number >= 0, got {timeout!r}.")


def _wait_until(
    cond: threading.Condition,
    predicate: Callable[[], bool],
    raise_if_aborted: Callable[[], None],
    clock_fn: ClockFn,
    timeout: float | None,
) -> bool:
  """Blocks on `cond` until `predicate()` holds (True) or `timeout` seconds pass according to `clock_fn` (False).

  `predicate` and the abort check run with `cond` held, and notifiers take `cond` before notifying, so no wakeup is
  lost. Expiry is decided only by `clock_fn`; between clock reads the waiter sleeps on `cond` for at most the
  remaining timeout in real seconds, so a clock advanced by another thread needs a notify (`wake_waiters`).
  """
  _check_timeout(timeout)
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

  @property
  def watermark(self) -> int:
    return self._store.watermark

  def put(self, envelope: Envelope[T]) -> bool:
    accepted, dropped = self._store.put_detached(envelope)
    if self._on_put is not None:
      self._on_put()  # Before releasing, so a raising release() cannot hide the put from the syncer.
    _release_payloads(dropped)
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
    _check_timeout(timeout)  # Validated for parity with `InterThreadMailbox`; never blocks (see class docstring).
    self._raise_if_aborted()
    return _latest_key_exceeds(self._store, exclusive_after_key)

  def clear(self) -> None:
    self._store.clear()

  def reset(self) -> None:
    self._store.reset()


class InterThreadMailbox(Generic[T]):
  """Thread-safe `WatermarkedMailbox`: a `TimestampedStore` guarded by a condition variable.

  Payload `release()` calls and the `on_put` hook run after the mailbox lock is dropped, so they may take other locks
  (e.g. a host snapshot store, or the channel's syncer wakeup) without risking lock-order inversion.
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

  @property
  def watermark(self) -> int:
    with self._cond:
      return self._store.watermark

  def put(self, envelope: Envelope[T]) -> bool:
    with self._cond:
      accepted, dropped = self._store.put_detached(envelope)
      self._cond.notify_all()
    if self._on_put is not None:
      self._on_put()  # Before releasing, so a raising release() cannot hide the put from the syncer.
    _release_payloads(dropped)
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
      ValueError: if `timeout` is negative or not finite.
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

  def reset(self) -> None:
    with self._cond:
      dropped = self._store.reset_detached()
    _release_payloads(dropped)

  def notify_all(self) -> None:
    """Wakes every thread blocked in `wait_for_key` so it re-checks its key, the clock and the abort state."""
    with self._cond:
      self._cond.notify_all()


class _AbortState:
  """First-cause-wins abort record shared by a channel and its mailboxes. Its lock is a leaf lock."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._aborted = False
    self._cause: BaseException | None = None

  def record(self, cause: BaseException | None) -> bool:
    """Records `cause` if nothing was recorded yet; returns whether it was."""
    with self._lock:
      if self._aborted:
        return False
      self._aborted = True
      self._cause = cause
      return True

  @property
  def cause(self) -> BaseException | None:
    with self._lock:
      return self._cause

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


def _reset_participant(
    to_syncer: WatermarkedMailbox[ToSyncerT],
    to_learner: WatermarkedMailbox[ToLearnerT],
    notify_syncer: Callable[[], None],
) -> None:
  """Resets `to_syncer`, clears `to_learner` and notifies the syncer, completing all three even if a release() raises.

  A recovered learner's keys restart above what the syncer merged from it, possibly below keys it sent before, so
  `to_syncer` forgets its watermark; a syncer policy never raises it again for a decision made before the reset, as long
  as the learner was taken offline first (`policy.SyncerPolicyBase`). Syncer steps are global, so `to_learner` keeps its
  watermark and dropped-key history: a recovered learner whose donor is older than an update cleared here sees it via
  `has_evicted_since`.
  """
  try:
    to_syncer.reset()
  finally:
    try:
      to_learner.clear()
    finally:
      notify_syncer()


def _inject_replay_messages(mailbox: WatermarkedMailbox[T], learner_id: int, envelopes: Sequence[Envelope[T]]) -> None:
  """Validates the whole batch (senders and watermark) before inserting anything, then puts every envelope."""
  watermark = mailbox.watermark
  for envelope in envelopes:
    if envelope.sender_id != learner_id:
      raise ValueError(f"Cannot replay an envelope from sender {envelope.sender_id} as learner {learner_id}.")
    # A dropped replay message would leave the restored run waiting for an update that never comes.
    if envelope.order_key < watermark:
      raise ValueError(
          f"Replayed envelope order_key={envelope.order_key} of learner {learner_id} is below the mailbox "
          f"watermark {watermark}."
      )
  for envelope in envelopes:
    if not mailbox.put(envelope):
      raise RuntimeError(f"The watermark of learner {learner_id}'s mailbox advanced while replaying messages.")


class MailboxChannel(Protocol[ToSyncerT, ToLearnerT]):
  """The surface shared by `SingleThreadChannel` and `InterThreadChannel`, which policies and trainers program against."""

  @property
  def num_learners(self) -> int:
    ...

  @property
  def to_syncer(self) -> Sequence[WatermarkedMailbox[ToSyncerT]]:
    ...

  @property
  def to_learner(self) -> Sequence[WatermarkedMailbox[ToLearnerT]]:
    ...

  @property
  def syncer_activity(self) -> int:
    ...

  def notify_syncer(self) -> None:
    ...

  def wait_for_syncer_wakeup(self, observed_activity: int, timeout: float | None = None) -> bool:
    ...

  def wake_waiters(self) -> None:
    ...

  def reset_participant(self, learner_id: int) -> None:
    ...

  def abort(self, cause: BaseException | None) -> bool:
    ...

  def raise_if_aborted(self) -> None:
    ...

  def inject_replay_messages(self, learner_id: int, envelopes: Sequence[Envelope[ToSyncerT]]) -> None:
    ...


class SingleThreadChannel(Generic[ToSyncerT, ToLearnerT]):
  """Non-blocking counterpart of `InterThreadChannel` for single-threaded virtual-time simulation.

  Same surface, but its waits never block (see `SingleThreadMailbox`), so an event loop must drive policies through
  their non-blocking entry points.
  """

  def __init__(self, num_learners: int):
    _check_num_learners(num_learners)
    self._abort = _AbortState()
    self._syncer_activity = 0
    self.to_syncer: tuple[SingleThreadMailbox[ToSyncerT], ...] = tuple(
        SingleThreadMailbox(self.raise_if_aborted, on_put=self.notify_syncer) for _ in range(num_learners)
    )
    self.to_learner: tuple[SingleThreadMailbox[ToLearnerT], ...] = tuple(
        SingleThreadMailbox(self.raise_if_aborted) for _ in range(num_learners)
    )

  @property
  def num_learners(self) -> int:
    return len(self.to_syncer)

  @property
  def syncer_activity(self) -> int:
    """Count of `notify_syncer` calls: every `to_syncer` put and `reset_participant`, plus policy notifications."""
    return self._syncer_activity

  def notify_syncer(self) -> None:
    """Records an event that may change the syncer's quorum decision (e.g. a policy marking a learner offline)."""
    self._syncer_activity += 1

  def wait_for_syncer_wakeup(self, observed_activity: int, timeout: float | None = None) -> bool:
    """Returns whether `syncer_activity > observed_activity`, without blocking."""
    _check_timeout(timeout)  # Validated for parity with `InterThreadChannel`; never blocks.
    self.raise_if_aborted()
    return self._syncer_activity > observed_activity

  def wake_waiters(self) -> None:
    """No-op: single-thread waits never block, so there is nobody to wake."""

  def reset_participant(self, learner_id: int) -> None:
    """Drops learner `learner_id`'s buffered envelopes in both directions (releasing payloads); others are untouched.

    `to_syncer[learner_id]` is `reset` (watermark forgotten); `to_learner[learner_id]` is `clear`ed (watermark and
    dropped-key history kept).
    """
    _check_learner_id(learner_id, self.num_learners)
    _reset_participant(self.to_syncer[learner_id], self.to_learner[learner_id], self.notify_syncer)

  def abort(self, cause: BaseException | None) -> bool:
    """Records `cause` if this is the first abort; later waits and `raise_if_aborted` raise `MailboxAborted`.

    Returns:
      Whether this call aborted the channel, i.e. was the first.
    """
    return self._abort.record(cause)

  def raise_if_aborted(self) -> None:
    self._abort.raise_if_aborted()

  def inject_replay_messages(self, learner_id: int, envelopes: Sequence[Envelope[ToSyncerT]]) -> None:
    """Re-delivers logged learner -> syncer envelopes into `to_syncer[learner_id]` on restore.

    Raises:
      ValueError: if an envelope has another sender or is below the watermark; nothing is inserted or released then.
    """
    _check_learner_id(learner_id, self.num_learners)
    _inject_replay_messages(self.to_syncer[learner_id], learner_id, envelopes)


class InterThreadChannel(Generic[ToSyncerT, ToLearnerT]):
  """K learner <-> syncer mailbox pairs shared by the threads of one controller process.

  `syncer_activity` counts `notify_syncer` calls (every `to_syncer` put, every `reset_participant`, and policy events
  such as a learner going offline). The syncer reads it *before* inspecting the mailboxes and passes it to
  `wait_for_syncer_wakeup`, so an event landing between the inspection and the wait is never missed.

  Locking: mailboxes call `on_put` after dropping their own lock, and no channel method holds the syncer-wakeup lock
  while taking a mailbox lock; the abort lock is a leaf taken briefly inside waits. The locks cannot form a cycle.
  """

  def __init__(self, num_learners: int, clock_fn: ClockFn = time.monotonic):
    _check_num_learners(num_learners)
    self._clock_fn = clock_fn
    self._abort = _AbortState()
    self._syncer_wakeup = threading.Condition(threading.Lock())  # Guards `_syncer_activity`.
    self._syncer_activity = 0
    self.to_syncer: tuple[InterThreadMailbox[ToSyncerT], ...] = tuple(
        InterThreadMailbox(self.raise_if_aborted, on_put=self.notify_syncer, clock_fn=clock_fn)
        for _ in range(num_learners)
    )
    self.to_learner: tuple[InterThreadMailbox[ToLearnerT], ...] = tuple(
        InterThreadMailbox(self.raise_if_aborted, clock_fn=clock_fn) for _ in range(num_learners)
    )

  @property
  def num_learners(self) -> int:
    return len(self.to_syncer)

  @property
  def clock_fn(self) -> ClockFn:
    """The clock that measures every wait timeout of this channel and its mailboxes."""
    return self._clock_fn

  @property
  def syncer_activity(self) -> int:
    """Count of `notify_syncer` calls: every `to_syncer` put and `reset_participant`, plus policy notifications."""
    with self._syncer_wakeup:
      return self._syncer_activity

  def notify_syncer(self) -> None:
    """Records an event that may change the syncer's quorum decision and wakes `wait_for_syncer_wakeup`.

    Policies call this for events outside the mailboxes (e.g. marking a learner offline or online).
    """
    with self._syncer_wakeup:
      self._syncer_activity += 1
      self._syncer_wakeup.notify_all()

  def wait_for_syncer_wakeup(self, observed_activity: int, timeout: float | None = None) -> bool:
    """Blocks until `syncer_activity > observed_activity` (True) or `timeout` expires per `clock_fn` (False).

    Raises:
      MailboxAborted: if the channel is aborted before or while waiting.
      ValueError: if `timeout` is negative or not finite.
    """
    return _wait_until(
        self._syncer_wakeup,
        lambda: self._syncer_activity > observed_activity,
        self.raise_if_aborted,
        self._clock_fn,
        timeout,
    )

  def wake_waiters(self) -> None:
    """Wakes every blocked waiter to re-read `clock_fn` and re-check its condition, without changing any state.

    Call after advancing a fake or virtual `clock_fn` from another thread; otherwise a timed waiter notices the new
    time only when its remaining timeout has elapsed in real seconds.
    """
    for mailbox in self.to_syncer + self.to_learner:
      mailbox.notify_all()
    with self._syncer_wakeup:
      self._syncer_wakeup.notify_all()

  def reset_participant(self, learner_id: int) -> None:
    """Drops learner `learner_id`'s buffered envelopes in both directions (releasing payloads); others are untouched.

    `to_syncer[learner_id]` is `reset` (watermark forgotten); `to_learner[learner_id]` is `clear`ed (watermark and
    dropped-key history kept).
    """
    _check_learner_id(learner_id, self.num_learners)
    _reset_participant(self.to_syncer[learner_id], self.to_learner[learner_id], self.notify_syncer)

  def abort(self, cause: BaseException | None) -> bool:
    """Records `cause` if this is the first abort and wakes every blocked waiter so it raises `MailboxAborted`.

    Returns:
      Whether this call aborted the channel, i.e. was the first.
    """
    first = self._abort.record(cause)
    self.wake_waiters()
    return first

  @property
  def abort_cause(self) -> BaseException | None:
    """The cause recorded by the first `abort`: the root cause of every `MailboxAborted`. None if not aborted."""
    return self._abort.cause

  def raise_if_aborted(self) -> None:
    self._abort.raise_if_aborted()

  def inject_replay_messages(self, learner_id: int, envelopes: Sequence[Envelope[ToSyncerT]]) -> None:
    """Re-delivers logged learner -> syncer envelopes into `to_syncer[learner_id]` on restore, waking the syncer.

    Raises:
      ValueError: if an envelope has another sender or is below the watermark; nothing is inserted or released then.
    """
    _check_learner_id(learner_id, self.num_learners)
    _inject_replay_messages(self.to_syncer[learner_id], learner_id, envelopes)
