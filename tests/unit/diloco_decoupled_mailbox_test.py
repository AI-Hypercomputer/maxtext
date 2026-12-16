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

"""Unit tests for the Decoupled DiLoCo watermarked mailboxes and channels."""

import ast
import math
import os
import pathlib
import subprocess
import sys
import threading
import time

from absl.testing import absltest
from absl.testing import parameterized

from maxtext.trainers.diloco.decoupled import mailbox as mailbox_lib
from maxtext.trainers.diloco.decoupled.mailbox import (
    Envelope,
    InterThreadChannel,
    MailboxAborted,
    SingleThreadChannel,
    TimestampedStore,
)
from maxtext.trainers.diloco.decoupled.timestamps import CompositeTimestamp, UNINITIALIZED_STEP, VectorTimestamp

_DECOUPLED_DIR = pathlib.Path(mailbox_lib.__file__).parent
_SRC_ROOT = _DECOUPLED_DIR.parents[3]  # decoupled -> diloco -> trainers -> maxtext -> src

_ALL_KEYS = UNINITIALIZED_STEP - 1  # `peek_all_since(_ALL_KEYS)` returns every buffered envelope.
_JOIN_TIMEOUT_S = 5.0  # Only reached when a test is about to fail.
_LONG_TIMEOUT_S = 60.0  # A wait that must end through a notification, never by expiry.

_TS = CompositeTimestamp(VectorTimestamp.initial_for_syncer(num_learners=2))


def _envelope(order_key, payload=None, sender_id=0, timestamp=_TS):
  return Envelope(sender_id=sender_id, order_key=order_key, timestamp=timestamp, payload=payload)


def _keys(mailbox):
  return [envelope.order_key for envelope in mailbox.peek_all_since(_ALL_KEYS)]


class _Payload:
  """Releasable payload that counts its releases and optionally fails them."""

  def __init__(self, name="payload", raise_on_release=False):
    self.name = name
    self.raise_on_release = raise_on_release
    self.release_count = 0

  def release(self):
    self.release_count += 1
    if self.raise_on_release:
      raise RuntimeError(f"release failed: {self.name}")


class _Worker(threading.Thread):
  """Daemon thread that keeps `fn`'s return value or exception for the main thread to assert on."""

  def __init__(self, fn):
    super().__init__(daemon=True)
    self._fn = fn
    self.result = None
    self.error = None

  def run(self):
    try:
      self.result = self._fn()
    except Exception as e:  # pylint: disable=broad-exception-caught
      self.error = e  # Asserted on by the main thread.

  def join_or_fail(self, test_case):
    self.join(_JOIN_TIMEOUT_S)
    test_case.assertFalse(self.is_alive(), "worker thread is still blocked")


class _ManualClock:
  """Fake clock that only moves when `advance` is called, and counts its reads.

  A timed waiter reads the clock once for its deadline and again, with its condition lock held, right before each
  `wait()`. Once `wait_for_reads(n)` returns, a notify can therefore only reach a thread already blocked in `wait()`,
  which exercises the wakeup paths deterministically, without sleeps.
  """

  def __init__(self):
    self._cond = threading.Condition()
    self._now = 0.0
    self._reads = 0

  def __call__(self):
    with self._cond:
      self._reads += 1
      self._cond.notify_all()
      return self._now

  def advance(self, seconds):
    with self._cond:
      self._now += seconds

  def wait_for_reads(self, count):
    with self._cond:
      return self._cond.wait_for(lambda: self._reads >= count, timeout=_JOIN_TIMEOUT_S)


class _SteppingClock:
  """Fake clock that advances by `step` seconds on every read."""

  def __init__(self, step):
    self._now = 0.0
    self._step = step

  def __call__(self):
    now = self._now
    self._now += self._step
    return now


class ZeroJaxPurityTest(parameterized.TestCase):

  def test_modules_import_without_jax(self):
    code = "\n".join(
        (
            "import sys",
            "import maxtext.trainers.diloco.decoupled.timestamps",
            "import maxtext.trainers.diloco.decoupled.mailbox",
            "leaked = sorted(m for m in sys.modules if m.split('.')[0] in ('jax', 'jaxlib'))",
            "assert not leaked, leaked",
        )
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(_SRC_ROOT)},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    self.assertEqual(result.returncode, 0, result.stderr)

  @parameterized.parameters("timestamps.py", "mailbox.py")
  def test_source_has_no_jax_import_or_sleep(self, filename):
    tree = ast.parse((_DECOUPLED_DIR / filename).read_text(encoding="utf-8"))
    imported_roots = set()
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        imported_roots.update(alias.name.split(".")[0] for alias in node.names)
      elif isinstance(node, ast.ImportFrom):
        imported_roots.add(node.module.split(".")[0])
        self.assertNotIn("sleep", [alias.name for alias in node.names])
      elif isinstance(node, ast.Attribute):
        self.assertNotEqual(node.attr, "sleep", f"{filename}:{node.lineno} accesses .sleep")
      elif isinstance(node, ast.Name):
        self.assertNotEqual(node.id, "__import__", f"{filename}:{node.lineno} uses __import__")
    self.assertIn("dataclasses", imported_roots)  # The walk really saw the module's imports.
    self.assertFalse(imported_roots & {"jax", "jaxlib", "importlib"}, imported_roots)


@parameterized.named_parameters(
    ("timestamped_store", TimestampedStore),
    ("single_thread_mailbox", lambda: SingleThreadChannel(num_learners=1).to_learner[0]),
    ("inter_thread_mailbox", lambda: InterThreadChannel(num_learners=1).to_learner[0]),
)
class StoreSemanticsTest(parameterized.TestCase):
  """Non-blocking semantics shared by `TimestampedStore` and both mailbox backends."""

  def test_out_of_order_puts_are_peeked_in_key_order(self, make_store):
    store = make_store()
    for key in (5, 1, 3, 0):
      self.assertTrue(store.put(_envelope(key)))
    self.assertEqual(_keys(store), [0, 1, 3, 5])
    self.assertEqual(store.peek_latest().order_key, 5)
    self.assertEqual([e.order_key for e in store.peek_all_since(1)], [3, 5])
    self.assertEqual([e.order_key for e in store.peek_all_since(2)], [3, 5])
    self.assertEqual(store.peek_all_since(5), [])

  def test_peeks_do_not_consume_or_release(self, make_store):
    store = make_store()
    self.assertIsNone(store.peek_latest())
    payloads = [_Payload(), _Payload()]
    store.put(_envelope(0, payloads[0]))
    store.put(_envelope(1, payloads[1]))
    for _ in range(2):
      self.assertIs(store.peek_latest().payload, payloads[1])
      self.assertEqual([e.payload for e in store.peek_all_since(_ALL_KEYS)], payloads)
    self.assertEqual([p.release_count for p in payloads], [0, 0])

  def test_duplicate_key_replaces_and_releases_superseded_payload(self, make_store):
    store = make_store()
    old, new = _Payload(), _Payload()
    store.put(_envelope(1, old))
    replacement = _envelope(1, new, sender_id=1)
    self.assertTrue(store.put(replacement))
    self.assertEqual((old.release_count, new.release_count), (1, 0))
    self.assertIs(store.peek_latest(), replacement)
    self.assertEqual(_keys(store), [1])

    # Re-putting the buffered payload (e.g. a replayed envelope) keeps it alive.
    self.assertTrue(store.put(replacement))
    self.assertEqual(new.release_count, 0)
    store.advance_watermark(2)
    self.assertEqual((old.release_count, new.release_count), (1, 1))

  def test_watermark_eviction_releases_each_payload_once(self, make_store):
    store = make_store()
    payloads = [_Payload() for _ in range(6)]
    for key, payload in enumerate(payloads):
      store.put(_envelope(key, payload))
    store.put(_envelope(6, {"w": 1.0}))  # Non-releasable payloads are simply dropped.

    self.assertEqual(store.advance_watermark(3), 3)
    self.assertEqual(store.watermark, 3)
    self.assertEqual([p.release_count for p in payloads], [1, 1, 1, 0, 0, 0])
    self.assertEqual(_keys(store), [3, 4, 5, 6])

    self.assertEqual(store.advance_watermark(3), 0)  # Same watermark: no-op.
    self.assertEqual(store.advance_watermark(1), 0)  # The watermark never moves backwards.
    self.assertEqual(store.watermark, 3)
    self.assertEqual(_keys(store), [3, 4, 5, 6])

    self.assertEqual(store.advance_watermark(10), 4)
    self.assertEqual([p.release_count for p in payloads], [1] * 6)
    self.assertIsNone(store.peek_latest())
    store.clear()
    self.assertEqual([p.release_count for p in payloads], [1] * 6)

  def test_put_below_watermark_is_rejected_and_released(self, make_store):
    store = make_store()
    store.advance_watermark(4)
    late = _Payload()
    self.assertFalse(store.put(_envelope(3, late)))
    self.assertEqual(late.release_count, 1)
    self.assertEqual(_keys(store), [])
    on_time = _Payload()
    self.assertTrue(store.put(_envelope(4, on_time)))
    self.assertEqual(on_time.release_count, 0)
    self.assertEqual(_keys(store), [4])

  def test_raising_release_still_releases_every_payload(self, make_store):
    for name, drop_all in (
        ("advance_watermark", lambda store: store.advance_watermark(10)),
        ("clear", lambda store: store.clear()),
        ("reset", lambda store: store.reset()),
    ):
      with self.subTest(name):
        store = make_store()
        payloads = [
            _Payload("ok0"),
            _Payload("bad1", raise_on_release=True),
            _Payload("ok2"),
            _Payload("bad3", raise_on_release=True),
        ]
        for key, payload in enumerate(payloads):
          store.put(_envelope(key, payload))
        with self.assertRaisesRegex(RuntimeError, "release failed: bad1") as ctx:
          drop_all(store)
        self.assertIn("release failed: bad3", "\n".join(ctx.exception.__notes__))
        self.assertEqual([p.release_count for p in payloads], [1, 1, 1, 1])
        self.assertEqual(_keys(store), [])

  def test_has_evicted_since_distinguishes_contiguous_from_gap(self, make_store):
    store = make_store()
    self.assertFalse(store.has_evicted_since(-1))
    for key in range(8):
      store.put(_envelope(key))
    store.advance_watermark(6)
    # A reader that last saw key 5 still finds key 6 buffered; one that last saw 4 missed the evicted key 5.
    self.assertFalse(store.has_evicted_since(5))
    self.assertFalse(store.has_evicted_since(7))
    self.assertTrue(store.has_evicted_since(4))
    self.assertTrue(store.has_evicted_since(-1))

  def test_has_evicted_since_ignores_keys_that_were_never_sent(self, make_store):
    store = make_store()
    store.advance_watermark(0)
    self.assertFalse(store.has_evicted_since(UNINITIALIZED_STEP))  # Nothing was ever put.
    # The sender skipped keys 1..4, so evicting key 0 loses nothing for a reader that already saw it.
    store.put(_envelope(0))
    store.put(_envelope(5))
    store.advance_watermark(5)
    self.assertFalse(store.has_evicted_since(0))
    self.assertTrue(store.has_evicted_since(-1))

  def test_has_evicted_since_counts_rejected_puts(self, make_store):
    store = make_store()
    store.advance_watermark(5)
    self.assertFalse(store.put(_envelope(3)))
    self.assertTrue(store.has_evicted_since(2))
    self.assertFalse(store.has_evicted_since(3))

  def test_clear_releases_everything_but_keeps_watermark_and_history(self, make_store):
    store = make_store()
    payloads = [_Payload() for _ in range(4)]
    for key, payload in enumerate(payloads):
      store.put(_envelope(key, payload))
    store.advance_watermark(2)

    store.clear()
    self.assertEqual([p.release_count for p in payloads], [1] * 4)
    self.assertIsNone(store.peek_latest())
    self.assertEqual(store.watermark, 2)
    self.assertTrue(store.has_evicted_since(2))  # Key 3 was cleared before a reader at key 2 saw it.
    self.assertFalse(store.has_evicted_since(3))
    self.assertFalse(store.put(_envelope(1)))
    self.assertTrue(store.put(_envelope(4)))

  def test_reset_releases_everything_and_forgets_watermark_and_history(self, make_store):
    store = make_store()
    payloads = [_Payload() for _ in range(4)]
    for key, payload in enumerate(payloads):
      store.put(_envelope(key, payload))
    store.advance_watermark(2)

    store.reset()
    self.assertEqual([p.release_count for p in payloads], [1] * 4)
    self.assertIsNone(store.peek_latest())
    self.assertEqual(store.watermark, UNINITIALIZED_STEP)
    self.assertFalse(store.has_evicted_since(-1))
    self.assertTrue(store.put(_envelope(0)))

  def test_metadata_only_envelopes(self, make_store):
    store = make_store()
    for key in (2, 0, 1, 3):
      self.assertTrue(store.put(_envelope(key)))
    self.assertTrue(store.put(_envelope(1)))  # Duplicate key with payload=None.
    self.assertIsNone(store.peek_latest().payload)
    self.assertEqual(store.advance_watermark(2), 2)
    self.assertFalse(store.put(_envelope(0)))
    self.assertEqual(_keys(store), [2, 3])
    store.clear()
    self.assertEqual(_keys(store), [])
    store.put(_envelope(5))
    store.reset()
    self.assertEqual(_keys(store), [])


@parameterized.named_parameters(("single_thread", SingleThreadChannel), ("inter_thread", InterThreadChannel))
class ChannelSurfaceTest(parameterized.TestCase):
  """Behavior shared by both channels, so the simulator can swap one for the other."""

  def test_exposes_the_mailbox_channel_surface(self, make_channel):
    channel = make_channel(2)
    members = [name for name in vars(mailbox_lib.MailboxChannel) if not name.startswith("_")]
    self.assertIn("notify_syncer", members)  # The walk really saw the protocol's members.
    for name in members:
      self.assertTrue(hasattr(channel, name), name)

  def test_wait_for_key_reports_buffered_keys(self, make_channel):
    channel = make_channel(2)
    mailbox = channel.to_learner[1]
    self.assertFalse(mailbox.wait_for_key(-1, timeout=0.0))
    mailbox.put(_envelope(4))
    self.assertTrue(mailbox.wait_for_key(3, timeout=0.0))
    self.assertFalse(mailbox.wait_for_key(4, timeout=0.0))
    self.assertFalse(channel.to_learner[0].wait_for_key(-1, timeout=0.0))

  def test_invalid_timeouts_raise(self, make_channel):
    channel = make_channel(1)
    for timeout in (math.inf, -1.0, math.nan):
      with self.subTest(timeout=timeout):
        with self.assertRaisesRegex(ValueError, "timeout must be None"):
          channel.to_learner[0].wait_for_key(0, timeout=timeout)
        with self.assertRaisesRegex(ValueError, "timeout must be None"):
          channel.wait_for_syncer_wakeup(channel.syncer_activity, timeout=timeout)

  def test_syncer_activity_counts_learner_puts_resets_and_notifications(self, make_channel):
    channel = make_channel(2)
    start = channel.syncer_activity
    channel.to_learner[0].put(_envelope(0))
    channel.wake_waiters()
    self.assertEqual(channel.syncer_activity, start)
    self.assertFalse(channel.wait_for_syncer_wakeup(start, timeout=0.0))

    channel.to_syncer[1].put(_envelope(0, sender_id=1))
    self.assertEqual(channel.syncer_activity, start + 1)
    self.assertTrue(channel.wait_for_syncer_wakeup(start, timeout=0.0))
    self.assertFalse(channel.wait_for_syncer_wakeup(start + 1, timeout=0.0))

    channel.reset_participant(0)
    self.assertEqual(channel.syncer_activity, start + 2)
    channel.notify_syncer()  # E.g. a policy marks a learner offline.
    self.assertEqual(channel.syncer_activity, start + 3)
    self.assertTrue(channel.wait_for_syncer_wakeup(start + 2, timeout=0.0))

  def test_put_wakes_syncer_even_if_releasing_the_replaced_payload_raises(self, make_channel):
    channel = make_channel(2)
    bad = _Payload("bad", raise_on_release=True)
    channel.to_syncer[0].put(_envelope(5, bad))
    start = channel.syncer_activity
    replacement = _Payload("replacement")
    with self.assertRaisesRegex(RuntimeError, "release failed: bad"):
      channel.to_syncer[0].put(_envelope(5, replacement))
    self.assertIs(channel.to_syncer[0].peek_latest().payload, replacement)
    self.assertEqual(channel.syncer_activity, start + 1)
    self.assertTrue(channel.wait_for_syncer_wakeup(start, timeout=0.0))

  def test_reset_participant_completes_even_if_a_release_raises(self, make_channel):
    for raising_side in ("to_syncer", "to_learner"):
      with self.subTest(raising_side):
        channel = make_channel(2)
        payloads = {side: _Payload(side, raise_on_release=side == raising_side) for side in ("to_syncer", "to_learner")}
        channel.to_syncer[1].put(_envelope(0, payloads["to_syncer"], sender_id=1))
        channel.to_learner[1].put(_envelope(0, payloads["to_learner"]))
        start = channel.syncer_activity
        with self.assertRaisesRegex(RuntimeError, f"release failed: {raising_side}"):
          channel.reset_participant(1)
        self.assertEqual(_keys(channel.to_syncer[1]), [])
        self.assertEqual(_keys(channel.to_learner[1]), [])
        self.assertEqual({side: p.release_count for side, p in payloads.items()}, {"to_syncer": 1, "to_learner": 1})
        self.assertEqual(channel.syncer_activity, start + 1)

  def test_reset_participant_clears_only_that_learner(self, make_channel):
    channel = make_channel(3)
    payloads = {}
    for learner_id in range(3):
      for direction, mailboxes in (("to_syncer", channel.to_syncer), ("to_learner", channel.to_learner)):
        for key in range(3):
          payload = payloads[(direction, learner_id, key)] = _Payload()
          mailboxes[learner_id].put(_envelope(key, payload, sender_id=learner_id))

    channel.reset_participant(1)

    self.assertEqual(_keys(channel.to_syncer[1]), [])
    self.assertEqual(_keys(channel.to_learner[1]), [])
    for learner_id in (0, 2):
      self.assertEqual(_keys(channel.to_syncer[learner_id]), [0, 1, 2])
      self.assertEqual(_keys(channel.to_learner[learner_id]), [0, 1, 2])
      self.assertFalse(channel.to_learner[learner_id].has_evicted_since(-1))
    for (direction, learner_id, key), payload in payloads.items():
      self.assertEqual(payload.release_count, 1 if learner_id == 1 else 0, (direction, learner_id, key))

  def test_reset_participant_forgets_learner_keys_but_keeps_syncer_history(self, make_channel):
    channel = make_channel(2)
    for key in range(5):
      channel.to_syncer[1].put(_envelope(key, sender_id=1))
      channel.to_learner[1].put(_envelope(key, sender_id=2))
    channel.to_syncer[1].advance_watermark(3)
    channel.to_learner[1].advance_watermark(2)

    channel.reset_participant(1)

    # Learner -> syncer: the watermark is forgotten (harmless, since a recovered learner's keys stay monotonic).
    self.assertEqual(channel.to_syncer[1].watermark, UNINITIALIZED_STEP)
    self.assertFalse(channel.to_syncer[1].has_evicted_since(-1))
    self.assertTrue(channel.to_syncer[1].put(_envelope(0, sender_id=1)))
    # Syncer -> learner: syncer steps are global, so a donor older than a cleared update is detected.
    self.assertEqual(channel.to_learner[1].watermark, 2)
    self.assertTrue(channel.to_learner[1].has_evicted_since(3))
    self.assertFalse(channel.to_learner[1].has_evicted_since(4))
    self.assertFalse(channel.to_learner[1].put(_envelope(1, sender_id=2)))
    self.assertTrue(channel.to_learner[1].put(_envelope(5, sender_id=2)))

  def test_abort_keeps_only_first_cause_and_fails_waits(self, make_channel):
    channel = make_channel(2)
    channel.raise_if_aborted()  # No-op before any abort.
    first = ValueError("learner 1 crashed")
    self.assertTrue(channel.abort(first))
    self.assertFalse(channel.abort(RuntimeError("later failure")))  # Tells the caller its cause was not kept.
    for call in (
        channel.raise_if_aborted,
        lambda: channel.to_learner[0].wait_for_key(0, timeout=0.0),
        lambda: channel.to_syncer[1].wait_for_key(0, timeout=0.0),
        lambda: channel.wait_for_syncer_wakeup(channel.syncer_activity, timeout=0.0),
    ):
      with self.assertRaisesRegex(MailboxAborted, "learner 1 crashed") as ctx:
        call()
      self.assertIs(ctx.exception.__cause__, first)

  def test_abort_without_cause_is_still_first(self, make_channel):
    channel = make_channel(1)
    self.assertTrue(channel.abort(None))
    self.assertFalse(channel.abort(ValueError("later failure")))
    with self.assertRaisesRegex(MailboxAborted, r"cause: None") as ctx:
      channel.raise_if_aborted()
    self.assertIsNone(ctx.exception.__cause__)

  def test_inject_replay_messages(self, make_channel):
    channel = make_channel(2)
    start = channel.syncer_activity
    payloads = [_Payload() for _ in range(3)]
    channel.inject_replay_messages(1, [_envelope(k, p, sender_id=1) for k, p in zip((7, 3, 5), payloads)])

    replayed = channel.to_syncer[1].peek_all_since(_ALL_KEYS)
    self.assertEqual([e.order_key for e in replayed], [3, 5, 7])
    self.assertEqual([e.payload for e in replayed], [payloads[1], payloads[2], payloads[0]])
    self.assertTrue(channel.wait_for_syncer_wakeup(start, timeout=0.0))
    self.assertEqual(_keys(channel.to_syncer[0]), [])
    self.assertEqual(_keys(channel.to_learner[1]), [])
    self.assertEqual([p.release_count for p in payloads], [0, 0, 0])

  def test_inject_replay_messages_validates_the_whole_batch_first(self, make_channel):
    channel = make_channel(2)
    with self.assertRaisesRegex(ValueError, "sender 0 as learner 1"):
      channel.inject_replay_messages(1, [_envelope(1, sender_id=1), _envelope(2, sender_id=0)])
    self.assertEqual(_keys(channel.to_syncer[1]), [], "nothing may be injected when validation fails")

    channel.to_syncer[1].advance_watermark(5)
    payloads = [_Payload() for _ in range(3)]
    with self.assertRaisesRegex(ValueError, "order_key=2 of learner 1 is below the mailbox watermark 5"):
      channel.inject_replay_messages(1, [_envelope(k, p, sender_id=1) for k, p in zip((6, 2, 9), payloads)])
    self.assertEqual(_keys(channel.to_syncer[1]), [])
    self.assertEqual([p.release_count for p in payloads], [0, 0, 0], "the caller keeps ownership on failure")

  def test_invalid_learner_ids_raise(self, make_channel):
    channel = make_channel(2)
    for learner_id in (-1, 2):
      with self.subTest(learner_id=learner_id):
        with self.assertRaisesRegex(ValueError, f"learner_id={learner_id} is out of range"):
          channel.reset_participant(learner_id)
        with self.assertRaisesRegex(ValueError, f"learner_id={learner_id} is out of range"):
          channel.inject_replay_messages(learner_id, [])
    with self.assertRaisesRegex(ValueError, "num_learners must be >= 1"):
      make_channel(0)

  def test_metadata_only_sync_round(self, make_channel):
    """One quorum round with `payload=None` everywhere, as the virtual-time simulator drives it."""
    num_learners = 2
    channel = make_channel(num_learners)
    learner_ts = [VectorTimestamp.initial_for_learner(num_learners, i).increment(i) for i in range(num_learners)]
    for i, ts in enumerate(learner_ts):
      channel.to_syncer[i].put(_envelope(ts.learner_step(i), sender_id=i, timestamp=CompositeTimestamp(ts)))

    syncer_ts = VectorTimestamp.initial_for_syncer(num_learners)
    for i in range(num_learners):
      arrived = channel.to_syncer[i].peek_latest()
      syncer_ts = syncer_ts.elementwise_max(arrived.timestamp.vector_ts)
      self.assertEqual(channel.to_syncer[i].advance_watermark(arrived.order_key + 1), 1)
    syncer_ts = syncer_ts.increment(num_learners)
    for i in range(num_learners):
      update_ts = CompositeTimestamp(syncer_ts, fragment_id=0)
      channel.to_learner[i].put(_envelope(syncer_ts.syncer_step, sender_id=num_learners, timestamp=update_ts))

    self.assertEqual(syncer_ts.vector, (0, 0, 0))
    for i in range(num_learners):
      (update,) = channel.to_learner[i].peek_all_since(-1)
      self.assertIsNone(update.payload)
      self.assertTrue(learner_ts[i].happens_before(update.timestamp.vector_ts))


class SingleThreadChannelTest(absltest.TestCase):

  def test_waits_never_block(self):
    channel = SingleThreadChannel(num_learners=2)
    self.assertFalse(channel.to_learner[0].wait_for_key(-1, timeout=None))
    self.assertFalse(channel.wait_for_syncer_wakeup(channel.syncer_activity, timeout=None))
    channel.to_learner[0].put(_envelope(0))
    self.assertTrue(channel.to_learner[0].wait_for_key(-1, timeout=None))


class InterThreadChannelConcurrencyTest(parameterized.TestCase):

  def test_producer_consumer_delivers_in_order_and_releases_once(self):
    num_messages = 200
    channel = InterThreadChannel(num_learners=1)
    self.addCleanup(channel.abort, None)  # Unblocks the workers if an assertion fails.
    mailbox = channel.to_learner[0]
    payloads = [_Payload() for _ in range(num_messages)]

    def produce():
      for key, payload in enumerate(payloads):
        mailbox.put(_envelope(key, payload))

    def consume():
      received, last = [], -1
      while last < num_messages - 1:
        if not mailbox.wait_for_key(last, timeout=_JOIN_TIMEOUT_S):
          raise AssertionError(f"Timed out waiting for a key after {last}.")
        batch = [e.order_key for e in mailbox.peek_all_since(last)]
        # Keys arrive in order and only consumed keys are evicted, so every batch continues the sequence.
        if batch != list(range(last + 1, last + 1 + len(batch))):
          raise AssertionError(f"Non-contiguous batch {batch} after key {last}.")
        received.extend(batch)
        last = batch[-1]
        mailbox.advance_watermark(last + 1)
      return received

    consumer, producer = _Worker(consume), _Worker(produce)
    consumer.start()
    producer.start()
    producer.join_or_fail(self)
    consumer.join_or_fail(self)
    self.assertIsNone(producer.error)
    self.assertIsNone(consumer.error)
    self.assertEqual(consumer.result, list(range(num_messages)))
    self.assertEqual([p.release_count for p in payloads], [1] * num_messages)
    self.assertEqual(_keys(mailbox), [])

  @parameterized.named_parameters(
      ("wait_for_key", lambda channel: channel.to_learner[0].wait_for_key(0, timeout=5.0)),
      ("wait_for_syncer_wakeup", lambda channel: channel.wait_for_syncer_wakeup(channel.syncer_activity, timeout=5.0)),
  )
  def test_timeout_expires_on_self_advancing_clock_without_real_waiting(self, wait):
    channel = InterThreadChannel(num_learners=1, clock_fn=_SteppingClock(step=10.0))
    start = time.monotonic()
    self.assertFalse(wait(channel))
    # On the real clock this wait would last 5 s.
    self.assertLess(time.monotonic() - start, 1.0)

  @parameterized.named_parameters(
      ("wait_for_key", lambda channel: channel.to_learner[0].wait_for_key(0, timeout=30.0)),
      ("wait_for_syncer_wakeup", lambda channel: channel.wait_for_syncer_wakeup(channel.syncer_activity, timeout=30.0)),
  )
  def test_virtual_timeout_expires_when_driver_advances_clock_and_wakes_waiters(self, wait):
    clock = _ManualClock()
    channel = InterThreadChannel(num_learners=1, clock_fn=clock)
    self.addCleanup(channel.abort, None)
    waiter = _Worker(lambda: wait(channel))
    waiter.start()
    self.assertTrue(clock.wait_for_reads(2))  # Blocked with 30 virtual (= real) seconds remaining.

    channel.wake_waiters()  # Without a clock change the waiter re-checks and blocks again.
    self.assertTrue(clock.wait_for_reads(3))
    self.assertTrue(waiter.is_alive())

    start = time.monotonic()
    clock.advance(100.0)
    channel.wake_waiters()
    waiter.join_or_fail(self)
    self.assertLess(time.monotonic() - start, _JOIN_TIMEOUT_S)
    self.assertIsNone(waiter.error)
    self.assertIs(waiter.result, False)

  def test_blocked_wait_for_key_is_woken_by_put(self):
    clock = _ManualClock()
    channel = InterThreadChannel(num_learners=2, clock_fn=clock)
    self.addCleanup(channel.abort, None)
    mailbox = channel.to_learner[1]
    mailbox.put(_envelope(3))
    waiter = _Worker(lambda: mailbox.wait_for_key(3, timeout=_LONG_TIMEOUT_S))
    waiter.start()
    self.assertTrue(clock.wait_for_reads(2))
    mailbox.put(_envelope(4))
    waiter.join_or_fail(self)
    self.assertIsNone(waiter.error)
    self.assertTrue(waiter.result)

  @parameterized.named_parameters(
      ("learner_put", lambda channel: channel.to_syncer[2].put(_envelope(0, sender_id=2))),
      ("policy_notification", lambda channel: channel.notify_syncer()),
      ("participant_reset", lambda channel: channel.reset_participant(1)),
  )
  def test_blocked_syncer_is_woken_by_activity(self, make_activity):
    clock = _ManualClock()
    channel = InterThreadChannel(num_learners=3, clock_fn=clock)
    self.addCleanup(channel.abort, None)
    observed = channel.syncer_activity
    waiter = _Worker(lambda: channel.wait_for_syncer_wakeup(observed, timeout=_LONG_TIMEOUT_S))
    waiter.start()
    self.assertTrue(clock.wait_for_reads(2))
    make_activity(channel)
    waiter.join_or_fail(self)
    self.assertIsNone(waiter.error)
    self.assertTrue(waiter.result)

  def test_clock_fn_is_the_clock_that_measures_timeouts(self):
    clock = _SteppingClock(step=10.0)
    channel = InterThreadChannel(num_learners=1, clock_fn=clock)
    self.assertIs(channel.clock_fn, clock)

  def test_put_between_observing_activity_and_waiting_is_not_lost(self):
    channel = InterThreadChannel(num_learners=2)
    self.addCleanup(channel.abort, None)
    observed = channel.syncer_activity  # The syncer inspects its mailboxes after reading this ...
    channel.to_syncer[0].put(_envelope(5))  # ... a learner puts before the syncer starts waiting ...
    waiter = _Worker(lambda: channel.wait_for_syncer_wakeup(observed, timeout=None))
    waiter.start()
    waiter.join_or_fail(self)  # ... and the untimed wait still returns instead of hanging.
    self.assertIsNone(waiter.error)
    self.assertTrue(waiter.result)

  @parameterized.named_parameters(
      ("learner_mailbox", lambda channel: channel.to_learner[0].wait_for_key(0, timeout=_LONG_TIMEOUT_S)),
      ("syncer_mailbox", lambda channel: channel.to_syncer[1].wait_for_key(0, timeout=_LONG_TIMEOUT_S)),
      (
          "syncer_wakeup",
          lambda channel: channel.wait_for_syncer_wakeup(channel.syncer_activity, timeout=_LONG_TIMEOUT_S),
      ),
  )
  def test_abort_wakes_blocked_waiter_with_first_cause(self, wait):
    clock = _ManualClock()
    channel = InterThreadChannel(num_learners=2, clock_fn=clock)
    waiter = _Worker(lambda: wait(channel))
    waiter.start()
    self.assertTrue(clock.wait_for_reads(2))
    first = ValueError("learner 1 crashed")
    channel.abort(first)
    channel.abort(RuntimeError("later failure"))
    waiter.join_or_fail(self)
    self.assertIsInstance(waiter.error, MailboxAborted)
    self.assertIs(waiter.error.__cause__, first)

  def test_abort_cause_is_the_first_recorded_cause(self):
    channel = InterThreadChannel(num_learners=1)
    self.assertIsNone(channel.abort_cause)
    first = ValueError("learner 0 crashed")
    channel.abort(first)
    channel.abort(RuntimeError("later failure"))
    self.assertIs(channel.abort_cause, first)
    with self.assertRaises(AttributeError):  # Read-only.
      channel.abort_cause = None  # pytype: disable=not-writable

  def test_payload_release_runs_outside_mailbox_lock(self):
    channel = InterThreadChannel(num_learners=1)
    mailbox = channel.to_syncer[0]
    seen_during_release = []

    class _PeekOnRelease:

      def release(self):
        seen_during_release.append(_keys(mailbox))  # Takes the mailbox lock.

    mailbox.put(_envelope(0, _PeekOnRelease()))
    mailbox.put(_envelope(1))
    evictor = _Worker(lambda: mailbox.advance_watermark(1))
    evictor.start()
    evictor.join_or_fail(self)  # Would deadlock if release() ran under the mailbox lock.
    self.assertIsNone(evictor.error)
    self.assertEqual(evictor.result, 1)
    self.assertEqual(seen_during_release, [[1]])


if __name__ == "__main__":
  absltest.main()
