# Copyright 2026 Google LLC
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

"""transfer.py's host relay (`--transport relay`): RelayChannel / RelayContext.

Three layers, cheapest first:
  * in ONE process on 4 CPU devices (or 8): RelayContexts on loopback that a
    fake key-value store introduces, each playing one process (the routes
    `relay_routes` would give each are patched in), between two stages of
    half the devices (testing.stage_axes) -- round trips, receives claimed
    before and after their data, chunks spread over every stream, two
    senders feeding one receiver (each shard on its device as it completes),
    sent shards let go once written, the timing samples, a producer held
    back at both ends, what a channel refuses, how a receive fails (a
    timeout naming the channel, the sequence number and the missing peer; a
    sender's error; a peer that closed, or whose streams did not all open;
    avals that differ between the two sides; the context closing under it;
    no room), a listener outliving a failed accept, a failed receive's late
    shards checked and drained, and ds_ep_pipeline's act / cotangents storage
    resolving a receive when it is popped; and, with no devices at all, a
    context's settings, its number, its listener's readers, and a peer given
    up on while it connects;
  * two JAX processes (jax.distributed over localhost, `relay_check`):
    RelayChannels both ways, leaves of five dtypes and shardings, 120 sends
    each way, every value checked, then a 64 MiB boundary 16 times for a
    throughput number;
  * `ds_ep_pipeline --distributed --transport relay` against the same
    pipeline in one process (multihost_test's `_compare`): the first loss bit
    for bit where the other transports' is, the rest to multihost_test's
    tolerances -- 2 to 4 processes, stages within a process and across two,
    circular and V placements, interleaved 1F1B's F&B pairs, with and without overlap.

The first two run on every PR (seconds, no model); the pipelines, several JAX
processes each, are marked scheduled_only (MaxText's scheduled CI runs them).

    export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4
    python3 -m pytest -q tests/unit/mpmd_test/relay_test.py
    python3 -m pytest -q -m 'not scheduled_only' tests/unit/mpmd_test/relay_test.py   # the first two
    # MiB/s between 2 processes:
    python3 -m tests.unit.mpmd_test.relay_test bench --mib 256 --sends 16 --streams 8
"""

# The tests read and drive the relay's internals: its contexts' peers, receives and pools, its wire format.
# pylint: disable=protected-access

from __future__ import annotations

import argparse
import collections
import errno
import gc
import glob
import os
import re
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
import warnings
import weakref
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import NamedSharding, PartitionSpec as P
import pytest

from tests.unit.mpmd_test import multihost_test as mh
from maxtext.experimental.mpmd.jax import testing
from maxtext.experimental.mpmd.jax import transfer
# the channel tests' stages and fake hosts: AXES / ACT / AVAL, mesh(), FakeDevice, fake_mesh()
from tests.unit.mpmd_test.transfer_channels_test import ACT, AVAL, AXES, FakeDevice, fake_mesh, mesh
from maxtext.experimental.mpmd.jax.transfer import RelayError, RelayTimeoutError, ShardingMismatchError


# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_relay_test")

# The two-process check's leaves: (shape, dtype, spec over its stage's one axis 'x').
LEAVES = (
    ((8, 6, 4), "bfloat16", P("x")),
    ((), "float32", P()),
    ((5, 3), "int32", P()),
    ((4, 2), "bool", P("x")),
    ((6, 10), "float16", P(None, "x")),
)


class FakeKV:
  """The two calls RelayContext makes of jax.distributed's client."""

  def __init__(self):
    self.d, self.cv = {}, threading.Condition()

  def key_value_set(self, k, v, allow_overwrite=False):
    with self.cv:
      assert allow_overwrite or k not in self.d, k
      self.d[k] = v
      self.cv.notify_all()

  def blocking_key_value_get(self, k, timeout_ms):
    with self.cv:
      if not self.cv.wait_for(lambda: k in self.d, timeout_ms / 1000):
        raise TimeoutError(k)
      return self.d[k]


def close_all(*ctxs):
  """Close the contexts at once, as every process does at the end of a run
  (each waits for the others' streams into it to end)."""
  ts = [threading.Thread(target=c.close) for c in ctxs]
  for t in ts:
    t.start()
  for t in ts:
    t.join()


def relay_threads():
  return sorted(t.name for t in threading.enumerate() if t.name.startswith("relay-"))


def wait_for_threads(test, *prefixes, timeout=5):
  """Wait for the relay threads named `prefixes`... to end: fail the test
  if some are still running after `timeout` seconds."""
  deadline = time.monotonic() + timeout

  def left():
    return [n for n in relay_threads() if n.startswith(prefixes)]

  while left() and time.monotonic() < deadline:
    time.sleep(0.02)
  test.assertEqual(left(), [])


def wait_until(test, done, timeout=30, what="the condition"):
  """Poll `done()` until it holds: fail the test if it does not within `timeout` seconds."""
  deadline = time.monotonic() + timeout
  while not done():
    test.assertLess(time.monotonic(), deadline, f"{what}: not within {timeout} s")
    time.sleep(0.005)


def value(shape, dtype, *seed):
  rng = np.random.default_rng(seed)
  if dtype == "bool":
    return rng.random(shape) < 0.5
  if dtype == "int32":
    return rng.integers(-1000, 1000, shape, dtype=np.int32)
  return np.asarray(rng.standard_normal(shape), np.float32).astype(jnp.dtype(dtype))


def shards(k):
  """How a relay message counts `k` shards."""
  return f"{k} shard{'s' if k > 1 else ''}"


class Contexts(unittest.TestCase):
  """RelayContexts on loopback that a fake key-value store introduces, each
  playing one process, all closed when a test ends; a test of them alone
  needs no JAX devices."""

  def setUp(self):
    self.kv = FakeKV()
    self.ctxs = []

  def tearDown(self):
    with warnings.catch_warnings():  # what a failure test left behind: it checks its own
      warnings.simplefilter("ignore", RuntimeWarning)
      close_all(*self.ctxs)
    self.assertEqual(relay_threads(), [])  # close() leaves no thread behind

  def context(self, pid, **kw):
    kw = {"streams": 2, "timeout_s": 60, "key": f"test/{self.id()}", **kw}
    c = transfer.RelayContext(kv=self.kv, pid=pid, ip="127.0.0.1", **kw)
    self.ctxs.append(c)
    return c

  def hung_peer(self, pid, streams=2):
    """A listener published as process `pid`'s that accepts `streams`
    connections and never reads them, its receive buffers 64 KiB -> (the
    listening socket, the list the accepted (connection, address) pairs go
    into).  Both are closed when the test ends."""
    hung = socket.socket()
    hung.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
    hung.bind(("127.0.0.1", 0))
    hung.listen(8)
    hung.settimeout(30)
    held = []
    threading.Thread(target=lambda: [held.append(hung.accept()) for _ in range(streams)], daemon=True).start()
    self.kv.key_value_set(f"test/{self.id()}/addr/{pid}", f"127.0.0.1:{hung.getsockname()[1]} {bytes(16).hex()}")

    def close():
      for conn, _ in held:
        conn.close()
      try:
        hung.shutdown(socket.SHUT_RDWR)  # wakes a thread still in accept()
      except OSError:
        pass
      hung.close()

    self.addCleanup(close)
    return hung, held

  def raw_stream(self, ctx, pid=0, streams=1):
    """A connection into `ctx`, opened as process `pid`'s stream is (its
    HELLO, with the token `ctx` published), for a test to write messages by
    hand.  Closed when the test ends."""
    addr, token = self.kv.d[f"{ctx.key}/addr/{ctx.pid}"].split()
    host, port = addr.rsplit(":", 1)
    s = socket.create_connection((host, int(port)))
    self.addCleanup(s.close)
    s.sendall(
        transfer._RELAY_HDR.pack(transfer._RELAY_MAGIC, transfer._HELLO, pid, 0, 0, 0, 0, 16, streams, ctx._key_sig)
        + bytes.fromhex(token)
    )
    return s


@testing.needs_devices(4, "two stages of half the devices: 1x2 meshes on 4, 2x2 on 8")
class Loopback(Contexts):
  """Two stages of this process's devices, fsdp x expert meshes as the
  pipeline's on the devices there are (testing.stage_axes): a on devices 0
  to n-1 and b on n to 2n-1 -- 1x2 meshes on 4 devices, 2x2 on 8 -- and
  RelayContexts standing in for process 0 (holding a) and process 1 (holding
  b).  `n` is a stage's shard count, by which the tests count shards, bytes
  and messages."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    axes = testing.stage_axes()
    cls.shape = (axes["fsdp"], axes["ep"])
    cls.n = n = axes["fsdp"] * axes["ep"]
    cls.devs = jax.devices()[: 2 * n]
    cls.a, cls.b = mesh(cls.devs[:n], cls.shape), mesh(cls.devs[n:], cls.shape)
    cls.src, cls.dst = NamedSharding(cls.a, ACT), NamedSharding(cls.b, ACT)

  def pair(self, avals=AVAL, src=None, dst=None, idx=3, kw0=None, kw1=None, avals1=None, c1=None):
    """(process 0's channel, process 1's channel) of one boundary a -> b
    (process 1's context `c1` if given)."""
    c0, c1 = self.context(0, **(kw0 or {})), c1 or self.context(1, **(kw1 or {}))
    src, dst = src or self.src, dst or self.dst
    every = list(range(self.n))
    with mock.patch.object(transfer, "relay_routes", lambda *_: ({1: every}, {})):
      s = transfer.RelayChannel(avals, src, dst, c0, idx, name="s0->s1")
    with mock.patch.object(transfer, "relay_routes", lambda *_: ({}, {0: every})):
      r = transfer.RelayChannel(avals if avals1 is None else avals1, src, dst, c1, idx, name="s0->s1")
    return s, r

  def two_senders(self, idx=4):
    """(process 0's, process 2's, process 1's channel) of one boundary a -> b
    whose source positions are half on process 0 and half on process 2, the
    whole destination on process 1 (a pairing XferChannel refuses)."""
    lo, hi = list(range(self.n // 2)), list(range(self.n // 2, self.n))
    c = self.boundary(idx, (0, ({1: lo}, {})), (2, ({1: hi}, {})), (1, ({}, {0: lo, 2: hi})))
    return c[0], c[1], c[2]

  def two_receivers(self, idx=6):
    """(process 0's, process 1's, process 2's channel) of one boundary a -> b
    whose whole source is on process 0, the destination positions half on
    process 1 and half on process 2."""
    lo, hi = list(range(self.n // 2)), list(range(self.n // 2, self.n))
    c = self.boundary(idx, (0, ({1: lo, 2: hi}, {})), (1, ({}, {0: lo})), (2, ({}, {0: hi})))
    return c[0], c[1], c[2]

  def boundary(self, idx, *procs):
    """Each (process, its relay_routes) of one boundary a -> b -> its channel
    there, on a context of its own."""
    chans = []
    for pid, routes in procs:
      c = self.context(pid)
      with mock.patch.object(transfer, "relay_routes", lambda *_, routes=routes: routes):
        chans.append(transfer.RelayChannel(AVAL, self.src, self.dst, c, idx, name="s0->s1"))
    return chans

  def shard_msgs(self, r, seq, want, ranges=None):
    """The DATA messages of send `seq` of receiving channel `r`'s boundary as
    process 0's stream carries them, for AVAL value `want`: each shard (rows
    of `want`: ACT shards the leading axis over the stage) in one chunk, or
    shard k as the byte ranges `ranges[k]`."""
    total, sig, _ = r._recv_spec[(0, 0)]
    rows = AVAL.shape[0] // self.n
    msgs = []
    for pos in range(self.n):
      b = want[pos * rows : (pos + 1) * rows].tobytes()
      for lo, hi in (ranges or {}).get(pos, ((0, total),)):
        msgs.append(
            transfer._RELAY_HDR.pack(transfer._RELAY_MAGIC, transfer._DATA, r.idx, seq, 0, pos, lo, hi - lo, total, sig)
            + b[lo:hi]
        )
    return b"".join(msgs)


class RoundTripTest(Loopback):

  def test_round_trip(self):
    """Every leaf of a pytree -- a bf16 activation, an f32 scalar, an int32
    matrix, replicated or sharded -- arrives exact on its destination
    sharding, send after send, whether the receive is claimed before its
    data comes or after; the source arrays are left as they were, and both
    sides end with the same number of sends and nothing left over."""
    avals = {
        "y": jax.ShapeDtypeStruct((8, 16, 8), jnp.bfloat16),
        "sq": jax.ShapeDtypeStruct((), jnp.float32),
        "ids": jax.ShapeDtypeStruct((4, 3), jnp.int32),
    }
    src = {"y": self.src, "sq": NamedSharding(self.a, P()), "ids": NamedSharding(self.a, P(AXES, None))}
    dst = {"y": self.dst, "sq": NamedSharding(self.b, P()), "ids": NamedSharding(self.b, P(AXES, None))}
    s, r = self.pair(avals, src, dst)
    self.assertEqual((s.owns_src, s.owns_dst, r.owns_src, r.owns_dst), (True, False, False, True))
    none = {k: None for k in avals}
    for i in range(30):
      host = {"y": value((8, 16, 8), "bfloat16", i), "sq": np.float32(i - 0.25), "ids": value((4, 3), "int32", i)}
      x = jax.device_put(host, src)
      if i % 2:  # claimed first: the future completes later
        out = r.send(none)
        self.assertEqual(s.send(x), none)
      else:
        self.assertEqual(s.send(x), none)
        out = r.send(none)
      self.assertTrue(all(isinstance(f, transfer.RelayFuture) for f in out.values()), out)
      for k, want in host.items():
        y = transfer.resolve(out[k])
        self.assertEqual(y.sharding, dst[k], k)
        np.testing.assert_array_equal(np.asarray(y), want, k)
        np.testing.assert_array_equal(np.asarray(x[k]), want, k)
    self.assertEqual((s.seq, r.seq), (30, 30))
    self.assertTrue(s.ctx._peers[1].flush(10))
    st = r.ctx.stats()
    self.assertEqual((st["unclaimed"], st["waiting"]), ([], []))
    self.assertEqual(st["received"], s.ctx.stats()["sent"])
    self.assertEqual(transfer.resolve(5), 5)  # anything else passes through

  def test_an_equivalent_source_sharding(self):
    """A source array on a sharding equivalent to the declared one -- the
    same devices holding the same slices, spelled P(AXES) for the declared
    P(AXES, None, None), which jax 0.11.1 does not count equal -- is the
    declared array: its shards are taken by device.  (It used to be refused,
    as another sharding.)"""
    s, r = self.pair()
    want = value(AVAL.shape, "float32", 15)
    s.send_flat([jax.device_put(want, NamedSharding(self.a, P(AXES)))])
    np.testing.assert_array_equal(np.asarray(transfer.resolve(r.send_flat([None])[0])), want)

  def test_claimed_after_it_completed(self):
    """The order of a consumer that is behind: a receive's data all come in
    first, so it completes unclaimed (stats say so), and its claim finds it
    done -- retires it at once, the future done before it is asked, the
    consumer's wait nothing -- send after send, the numbers retired in order
    and nothing left over.  (The round-trip tests claim before or while the
    data come: this path had no loopback test.)"""
    s, r = self.pair()
    for i in range(4):
      want = value(AVAL.shape, "float32", 16, i)
      s.send_flat([jax.device_put(want, self.src)])
      wait_until(
          self, lambda i=i: (r.idx, i) in r.ctx._recvs and r.ctx._recvs[(r.idx, i)].event.is_set(), what=f"seq {i}"
      )
      self.assertEqual(r.ctx.stats()["unclaimed"], [f"s0->s1 (relay channel #3) seq {i}"])
      f = r.send_flat([None])[0]
      self.assertTrue(f.done())
      self.assertEqual(((r.idx, i) in r.ctx._recvs, r.ctx._floor[r.idx]), (False, i + 1))  # retired at its claim
      np.testing.assert_array_equal(np.asarray(f.result(timeout=0)), want)
    t = r.ctx.timing()["channels"]["s0->s1"]
    self.assertEqual([t[m]["n"] for m in ("recv_wire", "recv_dispatch", "recv_wait")], [4, 4, 4])
    self.assertLess(t["recv_wait"]["max_ms"], 100)
    st = r.ctx.stats()
    self.assertEqual((st["unclaimed"], st["waiting"], r.ctx._retired[r.idx]), ([], [], set()))

  def test_chunks_over_every_stream(self):
    """With 1 KiB chunks over 4 streams a 1 MiB boundary is 1024 chunks
    arriving in no particular order across the streams, each written
    straight into its shard at its offset."""
    aval = jax.ShapeDtypeStruct((64, 64, 64), jnp.float32)
    s, r = self.pair(aval, kw0={"streams": 4, "chunk_mb": 1 / 1024})
    for i in range(3):
      want = value((64, 64, 64), "float32", 7, i)
      s.send_flat([jax.device_put(want, self.src)])
      np.testing.assert_array_equal(np.asarray(transfer.resolve(r.send_flat([None])[0])), want)
    self.assertEqual(len(s.ctx._peers[1].socks), 4)

  def test_receives_in_any_order(self):
    """A receive takes its own sequence number's data whatever completes
    first: five claimed ahead of their sends, then three sent ahead of their
    claims, resolved newest first."""
    s, r = self.pair()
    want = [value(AVAL.shape, "float32", 3, i) for i in range(8)]
    futs = [r.send_flat([None])[0] for _ in range(5)]
    for w in want[:5]:
      s.send_flat([jax.device_put(w, self.src)])
    for w in want[5:]:
      s.send_flat([jax.device_put(w, self.src)])
    futs += [r.send_flat([None])[0] for _ in range(3)]
    for f, w in reversed(list(zip(futs, want))):
      np.testing.assert_array_equal(np.asarray(f.result()), w)

  def test_two_senders_one_receiver(self):
    """Two source processes, one destination (`two_senders`): a receive is
    complete with both peers' shards, and until then says whose are missing
    -- while each shard that is in is on its device already."""
    s0, s2, r = self.two_senders()
    half = self.n // 2
    want = value(AVAL.shape, "float32", 5)
    x = jax.device_put(want, self.src)
    f = r.send_flat([None])[0]
    s0.send_flat([x])
    # process 0's shards in -- and each on its device already, before the receive is complete
    deadline = time.monotonic() + 30
    while len(f._r.placed) < half and time.monotonic() < deadline:
      time.sleep(0.01)
    self.assertEqual(
        sorted(d.id for y in f._r.placed.values() for d in y.devices()), [d.id for d in self.devs[self.n : self.n + half]]
    )
    with self.assertRaisesRegex(
        RelayTimeoutError,
        rf"{half} of {self.n} shards in after 0\.2 s, waiting on process 2 \({shards(self.n - half)}\)$",
    ):
      f.result(timeout=0.2)  # process 2 has sent nothing yet: any timeout runs out
    s2.send_flat([x])
    np.testing.assert_array_equal(np.asarray(f.result()), want)

  def test_sent_shards_are_let_go(self):
    """Nothing of a written shard stays with the relay's threads: once its
    chunks are written and the sender drops the array, its shards go (a
    writer used to hold the last shard it wrote until its next chunk came:
    on TPU an HBM buffer and its host copy per writer, between bursts)."""
    s, r = self.pair(kw0={"streams": 4})
    refs = []
    for i in range(4):
      want = value(AVAL.shape, "float32", 9, i)
      x = jax.device_put(want, self.src)
      refs += [weakref.ref(sh.data) for sh in x.addressable_shards]
      s.send_flat([x])
      del x
      np.testing.assert_array_equal(np.asarray(transfer.resolve(r.send_flat([None])[0])), want)
    self.assertTrue(s.ctx._peers[1].flush(10))
    self.assertEqual(s.ctx.stats()["in_flight"], 0)  # every shard's room in the send window freed
    deadline = time.monotonic() + 10
    while any(w() is not None for w in refs) and time.monotonic() < deadline:
      gc.collect()  # on CPU a shard and the host view it caches are a cycle
      time.sleep(0.01)
    self.assertEqual([w() for w in refs if w() is not None], [])

  def test_receive_buffers_are_reused_once_free(self):
    """A shard's host buffer goes back to a later receive of that shard once
    nothing holds it, and never while anything does.  Once a shard is
    placed, what holds its buffer is jax: on TPU until the host-to-device
    copy is done; on CPU, if jax put a view of the buffer on the device, for
    as long as the placed array lives, and if it copied the buffer, until
    the next garbage collection (jax drops what its threads let go of in a
    gc callback).  jax 0.11.1 to 0.12.0.1 view a buffer only if its address
    is a multiple of 64 bytes, wherever the allocator happened to put it.
    So the test holds each buffer itself once it is placed from, as such an
    array would (that a viewing array holds its buffer is checked first):
    six receives each get buffers of their own, the pool filling to
    _RELAY_POOL a position, every value exact; let go, three more take
    pooled buffers only.  (Every shard used to get a new buffer, faulted in
    and zeroed.)"""
    s, r = self.pair()
    nbytes = r._nbytes[0]
    for off in (0, 16):  # bytes past a 64-byte boundary: jax views the first and copies the second
      owner = np.zeros(nbytes + 128, np.uint8)
      lo = -owner.ctypes.data % 64 + off
      refs = sys.getrefcount(owner)
      y = r._place((0, r._recv_pos[0]), owner[lo : lo + nbytes])
      y.block_until_ready()
      owner[lo : lo + nbytes] = 1  # the array shows this only if it views the buffer
      if np.asarray(y).any():
        self.assertGreater(sys.getrefcount(owner), refs, off)
      del y
      gc.collect()
      self.assertEqual(sys.getrefcount(owner), refs, off)
    used, real = [], transfer.RelayChannel._place
    # `used` holds every buffer placed from until cleared
    with mock.patch.object(transfer.RelayChannel, "_place", lambda ch, key, buf: used.append(buf) or real(ch, key, buf)):
      held = []
      for i in range(6):
        want = value(AVAL.shape, "float32", 17, i)
        s.send_flat([jax.device_put(want, self.src)])
        held.append((transfer.resolve(r.send_flat([None])[0]), want))
      np.testing.assert_array_equal(np.stack([np.asarray(got) for got, _ in held]), np.stack([w for _, w in held]))
      self.assertEqual(len({b.ctypes.data for b in used}), 6 * self.n)  # 6 receives x n shards, a buffer each
      pooled = {b.ctypes.data for p in r.ctx._pool.values() for b in p}
      self.assertEqual((len(r.ctx._pool), len(pooled)), (self.n, self.n * transfer._RELAY_POOL))  # n positions, full
      del held
      used.clear()
      gc.collect()  # on CPU a shard and the host view it caches are a cycle, and jax lets go of copied buffers
      for i in range(3):
        want = value(AVAL.shape, "float32", 18, i)
        s.send_flat([jax.device_put(want, self.src)])
        np.testing.assert_array_equal(np.asarray(transfer.resolve(r.send_flat([None])[0])), want)
    self.assertEqual(len({b.ctypes.data for b in used}), 3 * self.n)  # 3 receives x n shards, held again
    self.assertLessEqual({b.ctypes.data for b in used}, pooled)  # none new
    self.assertEqual({b.ctypes.data for p in r.ctx._pool.values() for b in p}, pooled)

  def test_timing(self):
    """Where the relay's time went: a sample per shard sent (on the host,
    written), per receive (wire, dispatch) and per receive resolved (its
    consumer's wait), per channel and in all, each counted before a flush
    or the consumer can see it done; reset forgets them."""
    s, r = self.pair()
    for i in range(5):
      s.send_flat([jax.device_put(value(AVAL.shape, "float32", 4, i), self.src)])
      transfer.resolve(r.send_flat([None])[0])
    self.assertTrue(s.ctx._peers[1].flush(10))
    ts, tr = s.ctx.timing(), r.ctx.timing()
    sent = 5 * self.n
    self.assertEqual({m: x["n"] for m, x in ts["all"].items()}, {"send_host": sent, "send_wire": sent})
    self.assertEqual({m: x["n"] for m, x in tr["all"].items()}, {"recv_wire": 5, "recv_dispatch": 5, "recv_wait": 5})
    self.assertEqual((list(ts["channels"]), list(tr["channels"])), (["s0->s1"], ["s0->s1"]))
    self.assertLessEqual(set(ts["all"]) | set(tr["all"]), set(transfer.RELAY_MEASURES))
    for x in [*ts["all"].values(), *tr["all"].values()]:
      self.assertTrue(0 <= x["p50_ms"] <= x["p99_ms"] <= x["max_ms"] <= x["total_s"] * 1e3 + 1e-6, x)
    self.assertRegex(
        transfer.relay_timing_line(ts),
        rf"^sent {sent} shards \(on the host p50 [\d.]+ / p99 [\d.]+ ms, " r"written p50 [\d.]+ / p99 [\d.]+ ms\)$",
    )
    self.assertRegex(
        transfer.relay_timing_line(tr),
        r"^received 5 \(wire p50 [\d.]+ / p99 [\d.]+ ms, dispatched to "
        r"the devices p50 [\d.]+ / p99 [\d.]+ ms\); consumers waited p50 [\d.]+ / p99 [\d.]+ ms, "
        r"[\d.]+ s in all \(s0->s1 [\d.]+ s\)$",
    )
    self.assertEqual(r.ctx.timing(reset=True), tr)
    self.assertEqual(r.ctx.timing(), {"all": {}, "channels": {}})
    self.assertEqual(transfer.relay_timing_line(r.ctx.timing()), "no transfers")
    self.assertRegex(
        r.ctx.describe(),
        r"^relay test/\S+ p1 at 127\.0\.0\.1:\d+: 2 streams per peer, 4 MiB chunks, "
        r"socket buffers left to the kernel's autotuning, sends on their way: 4096 MiB, unclaimed receives: 4096 MiB, "
        r"timeout 60 s; this host: thp: .*, tcp_rmem: ",
    )

  def test_trace_annotations(self):
    """A profile shows the relay's three data-moving steps by name, on the
    host plane: a `relay_send` per chunk written, a `relay_recv` per chunk
    read, a `relay_place` per shard put on its device -- what a trace reader
    measures the boundary off, ahead of the Python tracer's frames, which
    this capture also has.  The names are fixed: such readers match them."""
    # where used: what reads the capture is the profiling tools' (the PR before this one)
    from maxtext.experimental.mpmd.jax import xprof_align  # pylint: disable=import-outside-toplevel

    self.assertEqual(transfer.RELAY_TRACE, {"send": "relay_send", "recv": "relay_recv", "place": "relay_place"})
    s, r = self.pair(kw0={"chunk_mb": 1 / 4096}, kw1={"chunk_mb": 1 / 4096})  # 256 B chunks: 8 a send of AVAL
    x = jax.device_put(value(AVAL.shape, "float32", 5), self.src)
    with tempfile.TemporaryDirectory() as d:
      with jax.profiler.trace(d):
        for _ in range(3):
          s.send_flat([x])
          y = transfer.resolve(r.send_flat([None])[0])
        jax.block_until_ready(y)
        self.assertTrue(s.ctx._peers[1].flush(10))
      (path,) = glob.glob(os.path.join(d, "**", "*.xplane.pb"), recursive=True)
      (host,) = [pl for pl in xprof_align._load(path).planes if pl.name == "/host:CPU"]
      events = collections.Counter(
          host.event_metadata[e.metadata_id].name.split("#")[0] for ln in host.lines for e in ln.events
      )
    chunks = 3 * AVAL.size * 4 // 256
    self.assertEqual(
        {k: events[v] for k, v in transfer.RELAY_TRACE.items()}, {"send": chunks, "recv": chunks, "place": 3 * self.n}
    )
    np.testing.assert_array_equal(np.asarray(y), np.asarray(x))

  def test_bystander(self):
    """A process holding neither stage takes no part: None back at once, no
    stream opened, no number taken."""
    c = self.context(5)
    with mock.patch.object(transfer, "relay_routes", lambda *_: ({}, {})):
      ch = transfer.RelayChannel(AVAL, self.src, self.dst, c, 0)
    self.assertFalse(ch.owns_src or ch.owns_dst)
    self.assertEqual((ch.send_flat([None]), ch.seq, c._peers), ([None], 0, {}))

  def test_backpressure(self):
    """A producer running ahead is held back at the receiver: capped at one
    4 MiB receive nobody has claimed (MPMD_RELAY_RECV_MB), it takes one in and
    stops reading at the first chunk of the next, which waits on the wire
    until a claim makes room; every value then arrives exact.  (Receives used
    to be taken in and placed on their devices without bound.)  How soon the
    sender's writers then stall depends on the socket buffers between the
    two, which the kernel sizes as it likes, so the send window is checked by
    itself (test_send_window)."""
    aval = jax.ShapeDtypeStruct((64, 128, 128), jnp.float32)
    mib = aval.size * 4 / 2**20
    s, r = self.pair(aval, kw0={"send_mb": mib, "sockbuf_mb": 1 / 16}, kw1={"recv_mb": mib, "sockbuf_mb": 1 / 16})
    want = [value(aval.shape, "float32", 19, i) for i in range(3)]
    s.send_flat([jax.device_put(want[0], self.src)])
    wait_until(self, lambda: (r.idx, 0) in r.ctx._recvs and r.ctx._recvs[(r.idx, 0)].event.is_set(), what="seq 0")
    s.send_flat([jax.device_put(want[1], self.src)])
    time.sleep(0.5)  # time for seq 1's first chunk to reach the receiver, which must not take it in
    self.assertEqual(r.ctx.stats()["unclaimed"], ["s0->s1 (relay channel #3) seq 0"])
    self.assertNotIn((r.idx, 1), r.ctx._recvs)
    futs = [r.send_flat([None])[0]]  # the claim of seq 0 makes room for seq 1
    s.send_flat([jax.device_put(want[2], self.src)])  # waits, if it must, for seq 1 to be written
    futs += [r.send_flat([None])[0] for _ in range(2)]
    for f, w in zip(futs, want):
      np.testing.assert_array_equal(np.asarray(f.result(timeout=30)), w)
    self.assertTrue(s.ctx._peers[1].flush(10))
    self.assertEqual(s.ctx.stats()["in_flight"], 0)

  def test_send_window(self):
    """A send that finds the window full (MPMD_RELAY_SEND_MB, here 1 MiB)
    waits until the writers free room, then takes its own; with nothing in
    flight, a send larger than the window goes alone."""
    s, _ = self.pair(kw0={"send_mb": 1})
    ctx, cap = s.ctx, s.ctx.send_cap
    self.assertIsNone(ctx._admit(cap))  # the whole window
    got = []
    t = threading.Thread(target=lambda: got.append(ctx._admit(cap // 2)))
    t.start()
    t.join(0.3)
    self.assertTrue(t.is_alive())  # no room until the writers free some
    self.assertEqual(ctx.stats()["in_flight"], cap)
    ctx._free(cap)  # what the writers do as they finish a send's shards
    t.join(10)
    self.assertFalse(t.is_alive())
    self.assertEqual((got, ctx.stats()["in_flight"]), ([None], cap // 2))
    ctx._free(cap // 2)
    self.assertIsNone(ctx._admit(3 * cap))  # nothing in flight: one larger than the window goes alone
    ctx._free(3 * cap)
    self.assertEqual(ctx.stats()["in_flight"], 0)


class FailureTest(Loopback):

  def test_timeout_names_channel_seq_and_peer(self):
    """A receive whose data never comes: after MPMD_RELAY_TIMEOUT (here the
    call's own timeout) RelayTimeoutError says which channel, which number,
    and whose shards are missing."""
    _, r = self.pair()
    f = r.send_flat([None])[0]
    self.assertFalse(f.done())
    with self.assertRaisesRegex(
        RelayTimeoutError,
        rf"s0->s1 \(relay channel #3\) seq 0: 0 of {self.n} shards in "
        rf"after 0\.2 s, waiting on process 0 \({shards(self.n)}\)",
    ):
      f.result(timeout=0.2)
    self.assertIsInstance(RelayTimeoutError("x"), TimeoutError)

  def test_sender_error_fails_the_receive(self):
    """A shard whose copy to host fails (its program did) reaches the peer as
    an error: that receive raises it at once, instead of timing out, and the
    sender's next send raises too."""
    s, r = self.pair()

    class Broken:
      """A device shard whose producing program failed."""

      def copy_to_host_async(self):
        pass

      def __array__(self, *a, **k):
        raise RuntimeError("the producing program failed")

    # what send_flat hands the context, but with shards that cannot reach the host
    leaf = types.SimpleNamespace(
        addressable_shards=[types.SimpleNamespace(device=d, data=Broken()) for d in self.a.devices.flat]
    )
    seq, s.seq = s.seq, s.seq + 1
    s.ctx._send(s, seq, [leaf])
    f = r.send_flat([None])[0]
    with self.assertRaisesRegex(
        RelayError, "seq 0: process 0 could not send it: RuntimeError: the producing " "program failed"
    ):
      f.result(timeout=30)
    with self.assertRaisesRegex(RelayError, "could not send to process 1"):
      s.send_flat([jax.device_put(np.zeros(AVAL.shape, np.float32), self.src)])
    # that send took its number all the same, and told the peer: its receive fails at once too
    self.assertEqual(s.seq, 2)
    with self.assertRaisesRegex(
        RelayError, r"seq 1: process 0 could not send it: an earlier send failed \(.*the " "producing program failed"
    ):
      r.send_flat([None])[0].result(timeout=10)
    self.assertEqual(s.ctx.stats()["in_flight"], 0)  # the shards let go freed their room

  def test_a_broken_stream_fails_every_destination(self):
    """One sender, two destination processes, and its streams to process 2
    break: its next send raises -- and still takes its number and tells every
    destination it cannot come, so the healthy process 1's receive of it
    fails at once, with the reason, instead of waiting out MPMD_RELAY_TIMEOUT
    (process 2 sees its streams end).  The numbers stay in step: the send
    after it fails the same way.  (In one process a destination holding half
    of a stage cannot assemble its array, so no data moves here.)"""
    s, r1, r2 = self.two_receivers()
    x = jax.device_put(value(AVAL.shape, "float32", 12), self.src)
    p2 = s.ctx._peer(2)  # its streams open, with nothing sent
    deadline = time.monotonic() + 30
    while len(p2.writers) < 2 and time.monotonic() < deadline:
      time.sleep(0.01)
    p2._fail(ConnectionResetError(errno.ECONNRESET, "the stream broke (by the test)"))
    for seq in (0, 1):
      f1, f2 = r1.send_flat([None])[0], r2.send_flat([None])[0]
      t0 = time.monotonic()
      with self.assertRaisesRegex(RelayError, "relay to process 2: ConnectionResetError"):
        s.send_flat([x])
      with self.assertRaisesRegex(
          RelayError,
          rf"seq {seq}: process 0 could not send it: an earlier send failed "
          r"\(relay to process 2: ConnectionResetError",
      ):
        f1.result(timeout=10)
      with self.assertRaisesRegex(
          RelayError, rf"seq {seq}: process(\(es\))? \[?0\]? closed (its|their) relay " "streams"
      ):
        f2.result(timeout=10)
      self.assertLess(time.monotonic() - t0, 10)
    self.assertEqual((s.seq, r1.seq, r2.seq), (2, 2, 2))

  def test_avals_differ_between_the_sides(self):
    """Two processes that built the channel with different avals: the
    receiver's checks catch the first chunk (size and dtype/shape CRC) and
    fail the receive, and every one after it."""
    s, r = self.pair(avals1=jax.ShapeDtypeStruct(AVAL.shape, jnp.bfloat16))
    s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])
    f = r.send_flat([None])[0]
    with self.assertRaisesRegex(RelayError, "built the channel with different avals"):
      f.result(timeout=30)
    with self.assertRaisesRegex(RelayError, "different avals"):
      r.send_flat([None])[0].result(timeout=1)

  def test_peer_that_closed(self):
    """Once every stream of a peer has ended, a receive still missing its
    shards fails at once -- the one waiting, and one claimed after."""
    s, r = self.pair()
    s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])
    transfer.resolve(r.send_flat([None])[0])  # the streams exist
    f = r.send_flat([None])[0]
    s.ctx.close()
    t0 = time.monotonic()
    with self.assertRaisesRegex(
        RelayError, rf"seq 1: process 0 closed its relay streams with {self.n} shard\(s\) " "of it unsent"
    ):
      f.result(timeout=30)
    self.assertLess(time.monotonic() - t0, 20)
    with self.assertRaisesRegex(RelayError, r"seq 2: process\(es\) \[0\] closed their relay streams"):
      r.send_flat([None])[0].result(timeout=1)
    with self.assertRaisesRegex(RelayError, "is closed"):
      s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])

  def test_peer_that_stopped_reading(self):
    """A peer that accepts the streams but never drains them (hung): a
    writer gives up after MPMD_RELAY_TIMEOUT without progress (SO_SNDTIMEO;
    here 0.5 s, and 64 KiB socket buffers so that a 4 MiB send cannot hide in
    them), and the next send says why.  (A send the kernel takes a part of
    starts the timeout again: at 1 s this took 3.  It bounds the connect's
    retries, the read of the peer's address from the KV store and the HELLO
    as well, which a loaded CI runner can be slow at: 0.5 s, not less.)"""
    self.hung_peer(1)
    c = self.context(0, timeout_s=0.5, sockbuf_mb=1 / 16)
    aval = jax.ShapeDtypeStruct((64, 128, 128), jnp.float32)
    with mock.patch.object(transfer, "relay_routes", lambda *_: ({1: list(range(self.n))}, {})):
      s = transfer.RelayChannel(aval, self.src, self.dst, c, 3, name="s0->s1")
    x = jax.device_put(np.zeros(aval.shape, np.float32), self.src)
    s.send_flat([x])
    deadline = time.monotonic() + 30
    while c._send_err is None and time.monotonic() < deadline:
      time.sleep(0.05)
    with self.assertRaisesRegex(
        RelayError, r"relay to process 1: no progress in 0\.5 s \(MPMD_RELAY_TIMEOUT\): " "the peer stopped reading"
    ):
      s.send_flat([x])

  def test_no_room_fails_the_send(self):
    """A send that finds no room in the send window within MPMD_RELAY_TIMEOUT
    (here 0.3 s; the window one send, held by a send whose producing program
    never finishes) fails as any failed send: it raises, its number taken and
    its destination told, so that the receive fails at once; and its copies
    to host never start.  The send window bounds the device and host memory
    sends hold on their way out."""
    s, r = self.pair(kw0={"send_mb": AVAL.size * 4 / 2**20, "timeout_s": 0.3})
    go = threading.Event()
    self.addCleanup(go.set)

    class Pending:
      """A device shard whose producing program has not finished: its copy to host waits for it."""

      def copy_to_host_async(self):
        pass

      def __array__(self, *a, **k):
        go.wait(30)
        raise RuntimeError("the producing program failed (by the test)")

    leaf = types.SimpleNamespace(
        addressable_shards=[types.SimpleNamespace(device=d, data=Pending()) for d in self.a.devices.flat]
    )
    seq, s.seq = s.seq, s.seq + 1
    s.ctx._send(s, seq, [leaf])  # the window full: its stager waits for the first of its shards
    x = jax.device_put(np.zeros(AVAL.shape, np.float32), self.src)
    copies = []
    with mock.patch.object(transfer._jax_array.ArrayImpl, "copy_to_host_async", copies.append):
      with self.assertRaisesRegex(
          RelayError,
          rf"no room in 0\.3 s for a send of {s._send_bytes} bytes, {s._send_bytes} bytes of earlier sends unwritten "
          r"\(MPMD_RELAY_SEND_MB=",
      ):
        s.send_flat([x])
    self.assertEqual((s.seq, copies), (2, []))
    go.set()
    with self.assertRaisesRegex(RelayError, "seq 0: process 0 could not send it: RuntimeError: the producing program"):
      r.send_flat([None])[0].result(timeout=10)
    with self.assertRaisesRegex(RelayError, r"seq 1: process 0 could not send it: an earlier send failed \(.*no room"):
      r.send_flat([None])[0].result(timeout=10)

  def test_unclaimed_room_times_out(self):
    """A receive that finds no room among the unclaimed (here one receive's
    worth, MPMD_RELAY_RECV_MB) within MPMD_RELAY_TIMEOUT (0.5 s) -- no claim
    came, as where the processes walk different orders -- fails every
    receive outstanding, saying so; the one that was in stays good."""
    s, r = self.pair(kw1={"recv_mb": AVAL.size * 4 / 2**20, "timeout_s": 0.5})
    want = value(AVAL.shape, "float32", 20)
    s.send_flat([jax.device_put(want, self.src)])
    wait_until(self, lambda: (r.idx, 0) in r.ctx._recvs and r.ctx._recvs[(r.idx, 0)].event.is_set(), what="seq 0")
    s.send_flat([jax.device_put(want, self.src)])
    wait_until(self, lambda: r.ctx._fatal is not None, what="the reader's verdict")
    np.testing.assert_array_equal(np.asarray(r.send_flat([None])[0].result(timeout=0)), want)
    with self.assertRaisesRegex(
        RelayError,
        rf"seq 1 leaf 0 position \d+ from process 0: no room in 0\.5 s for a receive no send_flat has claimed: the "
        rf"unclaimed hold {AVAL.size * 4} bytes \(MPMD_RELAY_RECV_MB=[\d.e-]+\), and none was claimed meanwhile",
    ):
      r.send_flat([None])[0].result(timeout=1)

  def test_stray_connection_is_refused(self):
    """A connection that does not open with this context's HELLO is
    dropped with a warning; the relay carries on."""
    s, r = self.pair()
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      host, port = r.ctx.address.rsplit(":", 1)
      with socket.create_connection((host, int(port))) as c:
        c.sendall(b"GET / HTTP/1.0\r\n\r\n" + bytes(64))
      deadline = time.monotonic() + 10
      while not any("refused a connection" in str(x.message) for x in w) and time.monotonic() < deadline:
        time.sleep(0.01)
    self.assertTrue(any("refused a connection" in str(x.message) for x in w), [str(x.message) for x in w])
    want = value(AVAL.shape, "float32", 1)
    s.send_flat([jax.device_put(want, self.src)])
    np.testing.assert_array_equal(np.asarray(transfer.resolve(r.send_flat([None])[0])), want)

  def test_a_stream_needs_the_token(self):
    """A connection that opens like a stream of this context -- its magic, a
    HELLO, its key's CRC, which anyone can compute -- but without the random
    token the context published with its address is refused, and so is one
    that sends nothing (here for 0.5 s); the relay carries on.  The listener
    is on the published address only."""
    s, r = self.pair()
    host, port = r.ctx.address.rsplit(":", 1)
    self.assertEqual(self.kv.d[f"{r.ctx.key}/addr/1"], f"{r.ctx.address} {r.ctx._token.hex()}")
    self.assertEqual(r.ctx._lsock.getsockname(), (host, int(port)))
    want = ("a HELLO as process 0 without this context's token", "no HELLO: TimeoutError")
    with warnings.catch_warnings(record=True) as w, mock.patch.object(transfer, "_RELAY_HELLO_S", 0.5):
      warnings.simplefilter("always")
      forged = socket.create_connection((host, int(port)))
      forged.sendall(
          transfer._RELAY_HDR.pack(transfer._RELAY_MAGIC, transfer._HELLO, 0, 0, 0, 0, 0, 16, 1, r.ctx._key_sig)
          + bytes(16)
      )
      mute = socket.create_connection((host, int(port)))
      deadline = time.monotonic() + 10

      def seen():
        return [x for x in want if any(x in str(m.message) for m in w)]

      while seen() != list(want) and time.monotonic() < deadline:
        time.sleep(0.01)
    self.assertEqual(seen(), list(want), [str(m.message) for m in w])
    for c in (forged, mute):  # dropped by the relay
      c.settimeout(10)
      self.assertEqual(c.recv(1), b"")
      c.close()
    want = value(AVAL.shape, "float32", 13)
    s.send_flat([jax.device_put(want, self.src)])
    np.testing.assert_array_equal(np.asarray(transfer.resolve(r.send_flat([None])[0])), want)

  def test_listener_survives_accept_errors(self):
    """A failed accept() (EMFILE here, once) is no reason to stop listening:
    a peer connecting after it is still read.  (The listener used to end at
    the first error, its peers' streams then never read.)"""

    class Flaky(socket.socket):
      fails = [1]

      def accept(self):
        if self.fails[0]:
          self.fails[0] -= 1
          raise OSError(errno.EMFILE, "Too many open files")
        return super().accept()

    real = transfer._relay_socket

    def listener(sockbuf):
      s = real(sockbuf)
      return Flaky(s.family, s.type, s.proto, fileno=s.detach())

    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      with mock.patch.object(transfer, "_relay_socket", listener):
        c1 = self.context(1)
      deadline = time.monotonic() + 10
      while not any("accept failed" in str(x.message) for x in w) and time.monotonic() < deadline:
        time.sleep(0.01)
    self.assertTrue(
        any(
            re.search(r"accept failed \(OSError: \[Errno 24\] Too many open files\); retrying", str(x.message)) for x in w
        ),
        [str(x.message) for x in w],
    )
    s, r = self.pair(c1=c1)
    want = value(AVAL.shape, "float32", 2)
    s.send_flat([jax.device_put(want, self.src)])
    np.testing.assert_array_equal(np.asarray(r.send_flat([None])[0].result(timeout=20)), want)

  def hand_written(self, pos0, seed=14):
    """Receive seq 0 of a boundary like `pair`'s (on contexts of their own)
    from a stream written by hand as process 0's: every shard in one chunk,
    but shard 0 as the byte ranges `pos0` -> (its future, the array sent)."""
    key = f"test/{self.id()}/{pos0}"
    _, r = self.pair(kw0={"key": key}, kw1={"key": key})
    f = r.send_flat([None])[0]
    want = value(AVAL.shape, "float32", seed)
    s = self.raw_stream(r.ctx)
    s.sendall(self.shard_msgs(r, 0, want, {0: pos0}))
    try:
      s.shutdown(socket.SHUT_WR)  # the stream ends after them, as a sender's does
    except OSError as e:
      # a receiver that refuses a chunk may close the stream before this: ENOTCONN (seen once in 5 runs)
      if e.errno != errno.ENOTCONN:
        raise
    return f, want

  def test_a_shard_is_every_byte_once(self):
    """A shard is complete when each of its bytes came, once, in whatever
    order: a chunk repeated, or two that overlap, fail the receive -- also
    where the bytes add up to the shard's size, as here (the shard used to
    be placed then, with the bytes that never came left as they were).  The
    relay's own sender never does either: streams written by hand."""
    total = AVAL.size * 4 // self.n
    h = total // 2
    f, want = self.hand_written(((h, total), (0, h)))
    np.testing.assert_array_equal(np.asarray(f.result(timeout=10)), want)
    for pos0, what in ((((0, h), (0, h)), "repeated"), (((0, h), (h // 2, h + h // 2)), "overlapping")):
      with self.subTest(what):
        f, _ = self.hand_written(pos0)
        with self.assertRaisesRegex(
            RelayError,
            rf"leaf 0 position 0 from process 0: bytes \[{pos0[1][0]}, "
            rf"{pos0[1][1]}\) of a {total}-byte shard overlap bytes already in: duplicate or "
            "overlong data",
        ):
          f.result(timeout=10)

  def test_a_failed_receives_late_chunks_are_checked_then_drained(self):
    """The late chunks of a receive that failed and was retired are read off
    the stream and dropped, through a scratch buffer of the reader's own
    (here 64 B) -- but only once their header passed the checks every chunk
    does, since their length is the wire's: one claiming 2**40 bytes of a
    shard of a few hundred fails the stream, rather than have a buffer of
    that size made for it.  (A dead receive's chunk was given a buffer of
    its length first, unchecked.)"""
    _, r = self.pair()
    total, sig, _ = r._recv_spec[(0, 0)]
    s = self.raw_stream(r.ctx)
    s.sendall(b"".join(transfer._relay_text(transfer._ERROR, r.idx, 0, 0, 0, "it cannot come (by the test)")))
    with self.assertRaisesRegex(RelayError, r"seq 0: process 0 could not send it: it cannot come \(by the test\)"):
      r.send_flat([None])[0].result(timeout=10)  # failed, claimed: retired, and its number dead
    with r.ctx._lock:  # the reader that failed it retires it under the lock, after its futures can see it fail
      self.assertNotIn((r.idx, 0), r.ctx._recvs)
    want = value(AVAL.shape, "float32", 21)
    drained, real = [], transfer._drain

    def drain(sock, n, scratch):
      drained.append((n, len(scratch)))
      return real(sock, n, scratch)

    def hdr(seq, ln):  # a DATA chunk's header: bytes [0, ln) of shard 0 of send `seq`
      return transfer._RELAY_HDR.pack(transfer._RELAY_MAGIC, transfer._DATA, r.idx, seq, 0, 0, 0, ln, total, sig)

    with mock.patch.object(transfer, "_RELAY_DRAIN", 64), mock.patch.object(transfer, "_drain", drain):
      s.sendall(hdr(0, total) + bytes(total) + self.shard_msgs(r, 1, want))  # a late chunk of seq 0, then seq 1
      np.testing.assert_array_equal(np.asarray(r.send_flat([None])[0].result(timeout=10)), want)
    self.assertEqual(drained, [(total, 64)])
    self.assertEqual(r.ctx.stats()["received"], (self.n + 1) * total)  # the drained bytes are counted in
    f = r.send_flat([None])[0]
    s.sendall(hdr(0, 1 << 40))  # its header alone: a buffer made for it would be a TiB
    with self.assertRaisesRegex(
        RelayError, rf"seq 0 leaf 0 position 0 from process 0: bytes \[0, {1 << 40}\) of a {total}-byte shard run past"
    ):
      f.result(timeout=10)

  def test_close_fails_waiting_receives(self):
    """A receive claimed but not complete when its context closes fails at
    once -- nothing can complete it once the streams are gone -- and the
    warning names it.  (It used to wait out MPMD_RELAY_TIMEOUT.)"""
    _, r = self.pair()
    f = r.send_flat([None])[0]
    with testing.assert_warns_regex(
        self,
        RuntimeWarning,
        r"1 claimed receive\(s\) not complete \(failed now\), e\.g\. " r"s0->s1 \(relay channel #3\) seq 0",
    ):
      r.ctx.close()
    t0 = time.monotonic()
    with self.assertRaisesRegex(
        RelayError, r"seq 0: relay context \S+ \(process 1\) is closed and the receive " "was not complete"
    ):
      f.result(timeout=30)
    self.assertLess(time.monotonic() - t0, 5)

  def test_streams_that_do_not_all_open(self):
    """A sender whose third stream of four cannot connect says so on the two
    that did (ABORT) before they end: the peer fails the receive at once,
    with the reason, instead of waiting for streams that never come (it
    counts a sender gone once all the streams its HELLO announced have
    ended); a receive claimed later fails at once too, and the sender's next
    send raises."""
    s, r = self.pair(kw0={"streams": 4})
    real, calls = transfer._relay_connect, []

    def connect(*a):
      calls.append(a)
      if len(calls) == 3:
        raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused (by the test)")
      return real(*a)

    f = r.send_flat([None])[0]
    x = jax.device_put(np.ones(AVAL.shape, np.float32), self.src)
    with mock.patch.object(transfer, "_relay_connect", connect):
      s.send_flat([x])
      t0 = time.monotonic()
      with self.assertRaisesRegex(
          RelayError,
          r"seq 0: process 0 gave up on its relay streams to this process "
          rf"with {self.n} shard\(s\) of it unsent: relay to process 1: connecting failed: "
          "ConnectionRefusedError",
      ):
        f.result(timeout=30)
      self.assertLess(time.monotonic() - t0, 20)
    self.assertEqual(len(calls), 3)
    with self.assertRaisesRegex(
        RelayError,
        r"seq 1: process\(es\) \[0\] closed their relay streams with shards "
        "of it unsent; process 0: relay to process 1: connecting failed",
    ):
      r.send_flat([None])[0].result(timeout=1)
    with self.assertRaisesRegex(RelayError, "relay to process 1: connecting failed"):
      s.send_flat([x])

  def test_a_failing_stager_strands_no_writer(self):
    """A stager that fails other than on a shard's own failure (a bug: here
    in what it does with a shard on the host) fails its peer -- the streams
    shut, so that the peer's receive fails at once, and this process's next
    send raises -- and drains on, so that its writers still get the end of
    their queue and close() leaves no thread behind.  (The stager's thread
    used to die with it, its writers left waiting for chunks forever.)"""
    s, r = self.pair()
    with mock.patch.object(transfer, "_host_view", side_effect=RuntimeError("a bug in the stager (by the test)")):
      s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])
      wait_until(self, lambda: s.ctx._send_err is not None, what="the stager's failure")
    with self.assertRaisesRegex(RelayError, r"relay to process 1: RuntimeError: a bug in the stager \(by the test\)"):
      s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])
    with self.assertRaisesRegex(RelayError, r"seq 0: process(\(es\))? \[?0\]? closed (its|their) relay streams"):
      r.send_flat([None])[0].result(timeout=10)
    with testing.assert_warns_regex(self, RuntimeWarning, r"a send failed: relay to process 1: RuntimeError: a bug"):
      s.ctx.close()
    wait_for_threads(self, "relay-stage-p1", "relay-write-p1-")

  def test_late_shards_of_a_failed_receive(self):
    """A receive failed for one sender's sake -- process 0 closed with its
    shards of it unsent -- while its other sender's shards still come: those
    are drained.  (They used to be taken for a receive completed twice,
    which failed everything after it with a misleading cause.)"""
    s0, s2, r = self.two_senders()
    want = value(AVAL.shape, "float32", 6)
    x = jax.device_put(want, self.src)
    f = r.send_flat([None])[0]  # one whole round first: every stream is open
    s0.send_flat([x])
    s2.send_flat([x])
    np.testing.assert_array_equal(np.asarray(f.result(timeout=30)), want)
    f = r.send_flat([None])[0]
    s0.ctx.close()
    with self.assertRaisesRegex(
        RelayError, rf"seq 1: process 0 closed its relay streams with {self.n // 2} shard\(s\) of it " "unsent"
    ):
      f.result(timeout=30)
    s2.send_flat([x])  # process 2's half of seq 1, late
    self.assertTrue(s2.ctx._peers[1].flush(10))
    deadline = time.monotonic() + 10
    while r.ctx.stats()["received"] < 1.5 * want.nbytes and time.monotonic() < deadline:
      time.sleep(0.01)
    self.assertEqual(r.ctx.stats()["received"], 1.5 * want.nbytes)
    self.assertIsNone(r.ctx._fatal)
    with self.assertRaisesRegex(RelayError, r"seq 2: process\(es\) \[0\] closed their relay streams"):
      r.send_flat([None])[0].result(timeout=1)

  def test_close_while_a_stream_is_accepted(self):
    """close() while the listener is starting the reader of a stream it just
    accepted: the reader is started before close() can find it.  (It used to
    be registered first and started after the lock was let go, so close()
    could try to join a thread not yet started -- it raised, and left the
    listener running.)  One stream: one reader held back 0.5 s, the window
    close() runs in."""
    s, r = self.pair(kw0={"streams": 1}, kw1={"streams": 1})
    real_start, starting = threading.Thread.start, threading.Event()

    def slow_start(t):
      if t.name == "relay-read":
        starting.set()
        time.sleep(0.5)
      return real_start(t)

    with mock.patch.object(threading.Thread, "start", slow_start), warnings.catch_warnings():
      warnings.simplefilter("ignore", RuntimeWarning)  # data nobody claimed, or none at all
      s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])
      self.assertTrue(starting.wait(10))
      sender = threading.Thread(target=s.ctx.close)  # its streams end: r's close is quick
      sender.start()
      r.ctx.close()
      sender.join()
    self.assertEqual(relay_threads(), [])

  def test_close_while_a_writer_starts(self):
    """close() while a peer's stager is starting the writers of the streams
    it just opened: close() warns and never raises.  (A writer used to be
    listed before it was started, so close() could try to join a thread not
    yet started -- it raised, and left the listener running.)  One stream:
    one writer held back 0.5 s, the window close() runs in."""
    s, _ = self.pair(kw0={"streams": 1}, kw1={"streams": 1})
    real_start, starting = threading.Thread.start, threading.Event()

    def slow_start(t):
      if t.name.startswith("relay-write-"):
        starting.set()
        time.sleep(0.5)
      return real_start(t)

    with mock.patch.object(threading.Thread, "start", slow_start):
      s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])
      self.assertTrue(starting.wait(10))
      with testing.assert_warns_regex(self, RuntimeWarning, r"sends to process\(es\) \[1\] not all written"):
        s.ctx.close(timeout_s=0.1)
    wait_for_threads(self, "relay-stage-p1", "relay-write-p1-")
    self.assertFalse(s.ctx._listener.is_alive())

  def test_close_shuts_the_streams_of_a_peer_that_stopped_reading(self):
    """A peer that accepted the streams but stopped reading: close() gives up
    on it at its deadline (here 0.25 s) and shuts its streams, so that the
    stager and the writers end at once and the peer sees the streams end --
    not after MPMD_RELAY_TIMEOUT (SO_SNDTIMEO), here 60 s, with their buffers
    held."""
    _, held = self.hung_peer(1)
    c = self.context(0, sockbuf_mb=1 / 16)
    aval = jax.ShapeDtypeStruct((64, 128, 128), jnp.float32)
    with mock.patch.object(transfer, "relay_routes", lambda *_: ({1: list(range(self.n))}, {})):
      s = transfer.RelayChannel(aval, self.src, self.dst, c, 3, name="s0->s1")
    s.send_flat([jax.device_put(np.zeros(aval.shape, np.float32), self.src)])
    deadline = time.monotonic() + 30
    while len(held) < 2 and time.monotonic() < deadline:
      time.sleep(0.05)
    t0 = time.monotonic()
    with testing.assert_warns_regex(self, RuntimeWarning, r"sends to process\(es\) \[1\] not all written"):
      c.close(timeout_s=0.25)
    self.assertLess(time.monotonic() - t0, 10)
    wait_for_threads(self, "relay-stage-p1", "relay-write-p1-")
    for conn, _ in held:  # the peer sees both streams end
      conn.settimeout(10)
      try:
        while conn.recv(1 << 20):
          pass
      except ConnectionResetError:
        pass

  def test_close(self):
    """close() is idempotent, warns about data nobody claimed, stops every
    thread and the listener; afterwards a send is an error, and so is a
    receive -- but one whose data was in."""
    s, r = self.pair()
    s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])
    deadline = time.monotonic() + 10
    while not r.ctx.stats()["unclaimed"] and time.monotonic() < deadline:
      time.sleep(0.01)
    s.ctx.close()
    with testing.assert_warns_regex(
        self,
        RuntimeWarning,
        r"1 receive\(s\) arrived that no send_flat claimed, e\.g\. " r"s0->s1 \(relay channel #3\) seq 0",
    ):
      r.ctx.close()
    r.ctx.close()
    self.assertEqual(relay_threads(), [])
    host, port = r.ctx.address.rsplit(":", 1)
    with self.assertRaises(OSError):
      socket.create_connection((host, int(port)), timeout=5).close()
    with self.assertRaisesRegex(RelayError, "is closed"):
      s.send_flat([jax.device_put(np.ones(AVAL.shape, np.float32), self.src)])
    np.testing.assert_array_equal(np.asarray(r.send_flat([None])[0].result(timeout=1)), 1)  # it was in
    with self.assertRaisesRegex(RelayError, r"seq 1: relay context .* is closed"):
      r.send_flat([None])[0].result(timeout=1)

  def test_a_claim_wakes_the_reader_of_that_receive(self):
    """The unclaimed full (here one receive's worth, MPMD_RELAY_RECV_MB) with
    a later number -- with several streams or sending processes, seq 1 can
    come in before seq 0 -- the first chunk of seq 0 waits for room; claiming
    seq 0 lets it in at once, not after MPMD_RELAY_TIMEOUT (here 30 s)."""
    one = AVAL.size * np.dtype(AVAL.dtype).itemsize / 2**20
    _, r = self.pair(kw1={"recv_mb": one, "timeout_s": 30})
    ctx = r.ctx
    with ctx._lock:  # seq 1 in first, nobody has claimed it
      ctx._recvs[(r.idx, 1)] = transfer._RelayRecv(r, 1)
    (leaf, pos), (total, sig, peer) = next(iter(r._recv_spec.items()))
    got = []
    t = threading.Thread(target=lambda: got.append(ctx._into(peer, r.idx, 0, leaf, pos, 0, 0, total, sig)))
    t.start()
    t.join(0.3)
    self.assertTrue(t.is_alive())  # seq 0's first chunk waits for room
    ctx._claim(r, 0)  # what send_flat does for seq 0
    t.join(5)
    self.assertFalse(t.is_alive())
    self.assertEqual(len(got), 1)

  def test_a_send_that_fails_while_queued_gives_its_room_back(self):
    """A send that fails while its shards are queued -- a shard's copy to
    host does not start -- gives back the room of the shards no writer will
    free, and fails as any failed send: its receive raises at once, and so
    does the next send.  (Its room used to stay taken.)"""
    s, r = self.pair()

    class NoCopy:
      """A device shard whose copy to host does not start."""

      def copy_to_host_async(self):
        raise RuntimeError("no copy to host")

    leaf = types.SimpleNamespace(
        addressable_shards=[types.SimpleNamespace(device=d, data=NoCopy()) for d in self.a.devices.flat]
    )
    seq, s.seq = s.seq, s.seq + 1
    with self.assertRaisesRegex(RuntimeError, "no copy to host"):
      s.ctx._send(s, seq, [leaf])
    self.assertEqual(s.ctx.stats()["in_flight"], 0)
    with self.assertRaisesRegex(RelayError, r"seq 0: .*queuing it failed: RuntimeError: no copy to host"):
      r.send_flat([None])[0].result(timeout=10)
    with self.assertRaisesRegex(RelayError, "queuing it failed"):
      s.send_flat([jax.device_put(np.zeros(AVAL.shape, np.float32), self.src)])

  def test_a_send_deleted_leaf_gives_its_room_back(self):
    """If reading `addressable_shards` fails (e.g. a donated/deleted array)
    after `_admit` reserved send-window room, `_send` still frees `in_flight`
    and notifies the receiver."""
    s, r = self.pair()

    class DeletedLeaf:
      """A leaf stand-in whose `addressable_shards` raises as a deleted array's does."""

      @property
      def addressable_shards(self):
        raise RuntimeError("array has been deleted")

    seq, s.seq = s.seq, s.seq + 1
    with self.assertRaisesRegex(RuntimeError, "array has been deleted"):
      s.ctx._send(s, seq, [DeletedLeaf()])
    self.assertEqual(s.ctx.stats()["in_flight"], 0)
    with self.assertRaisesRegex(RelayError, r"seq 0: .*queuing it failed: RuntimeError: array has been deleted"):
      r.send_flat([None])[0].result(timeout=10)

  def test_a_closing_context_starts_nothing(self):
    """From the moment close() begins, a send takes no room (`_admit`), and a
    chunk of a receive nobody has claimed starts no receive (`_into`): both
    say that the context is closed."""
    s, r = self.pair()
    with s.ctx._lock:
      s.ctx._closed = True  # close() has begun: it is flushing the peers
    self.assertRegex(str(s.ctx._admit(s._send_bytes)), "is closed")
    self.assertEqual(s.ctx.stats()["in_flight"], 0)
    with s.ctx._lock:
      s.ctx._closed = False  # so that the test's own close() runs
    with r.ctx._lock:
      r.ctx._closing = True
    (leaf, pos), (total, sig, peer) = next(iter(r._recv_spec.items()))
    with self.assertRaisesRegex(RelayError, "is closed"):
      r.ctx._into(peer, r.idx, 0, leaf, pos, 0, 0, total, sig)
    self.assertNotIn((r.idx, 0), r.ctx._recvs)


class BuildTest(Loopback):

  def test_build_rejections(self):
    """Identical stage meshes and specs, so that shard k is the same slice
    on both sides; at least one leaf; no extended or float0 dtypes; a
    process on one side only; one channel per id."""
    c = self.context(0)
    renamed = mesh(self.devs[self.n :], self.shape, axes=("data", "expert"))
    for dst, why in (
        (NamedSharding(mesh(self.devs[self.n :], (self.n, 1)), ACT), "shape"),
        (NamedSharding(renamed, P(("data", "expert"), None, None)), "axis names"),
    ):
      with self.subTest(why), self.assertRaisesRegex(ShardingMismatchError, "the stage meshes differ"):
        transfer.RelayChannel(AVAL, self.src, dst, c, 0)
    with self.assertRaisesRegex(ShardingMismatchError, "the same spec on both"):
      transfer.RelayChannel(AVAL, self.src, NamedSharding(self.b, P("fsdp", None, None)), c, 0)
    key = jax.ShapeDtypeStruct((4,), jax.random.key(0).dtype)
    with self.assertRaisesRegex(ShardingMismatchError, "extended dtype"):
      transfer.RelayChannel(key, NamedSharding(self.a, P()), NamedSharding(self.b, P()), c, 0)
    # float0 (an integer value's tangent) has no bytes and is never on a device: it used to pass, and crash the
    # receiving reader viewing a shard's buffer as it
    tangent = jax.ShapeDtypeStruct((4,), jax.dtypes.float0)
    with self.assertRaisesRegex(ShardingMismatchError, r"s0->s1\[leaf 0\]: dtype .* has no bytes"):
      transfer.RelayChannel(tangent, NamedSharding(self.a, P()), NamedSharding(self.b, P()), c, 0, name="s0->s1")
    with self.assertRaisesRegex(ValueError, r"s0->s1: no leaves \(an empty pytree\)"):  # it used to IndexError
      transfer.RelayChannel({}, self.src, self.dst, c, 0, name="s0->s1")
    real = transfer._global_index_values

    def skew(sh, shape):
      return real(sh, shape)[::-1] if sh.mesh == self.b else real(sh, shape)

    with (
        mock.patch.object(transfer, "_global_index_values", skew),
        self.assertRaisesRegex(ShardingMismatchError, r"s0->s1\[leaf 0\]: per-device shard indices differ"),
    ):
      transfer.RelayChannel(AVAL, self.src, self.dst, c, 0, name="s0->s1")
    # in one process every device is process 0's: both sides
    with self.assertRaisesRegex(ValueError, "s0->s1: process 0 holds devices of both stages"):
      transfer.RelayChannel(AVAL, self.src, self.dst, c, 0, name="s0->s1")
    overlapping = mesh(self.devs[self.n // 2 : self.n // 2 + self.n], self.shape)
    with self.assertRaisesRegex(ValueError, "the two stages share devices"):
      transfer.RelayChannel(AVAL, self.src, NamedSharding(overlapping, ACT), c, 0)
    with mock.patch.object(transfer, "relay_routes", lambda *_: ({1: list(range(self.n))}, {})):
      transfer.RelayChannel(AVAL, self.src, self.dst, c, 9, name="first")
      with self.assertRaisesRegex(ValueError, "relay channel id 9 is taken by first"):
        transfer.RelayChannel(AVAL, self.src, self.dst, c, 9)
      with self.assertRaisesRegex(ValueError, "not a uint32"):
        transfer.RelayChannel(AVAL, self.src, self.dst, c, 2**32)

  def test_send_rejections(self):
    """The source side must hand over the declared array -- not None, not
    another dtype or sharding -- and takes no number when it does not."""
    s, _ = self.pair()
    x = np.zeros(AVAL.shape, np.float32)
    for bad, why in (
        (None, "None"),
        (jax.device_put(x.astype(jnp.bfloat16), self.src), "dtype"),
        (jax.device_put(x, NamedSharding(self.a, P(None, AXES, None))), "sharding"),
    ):
      with self.subTest(why), self.assertRaisesRegex(ShardingMismatchError, "must pass the declared float32"):
        s.send_flat([bad])
    self.assertEqual((s.seq, s.ctx._peers), (0, {}))


class ContextTest(Contexts):
  """A RelayContext with no channel and no JAX devices: its settings, its
  number, its timing, its listener's readers, and its peers' streams."""

  def test_settings(self):
    """A setting means the same given as an argument or in the environment,
    0 included: an argument wins, an unset or blank variable leaves the
    default, and a value the relay cannot run with -- no streams, chunks of
    no bytes, no time to wait, a cap below 0 or not a number -- is refused
    before anything is bound.  (0 used to mean "unset" as an argument but be
    taken as given from the environment: MPMD_RELAY_CHUNK_MB=0 sent 1-byte
    chunks, and MPMD_RELAY_TIMEOUT=0 timed every wait out at once.)"""
    env = {
        "MPMD_RELAY_STREAMS": "3",
        "MPMD_RELAY_CHUNK_MB": "2",
        "MPMD_RELAY_TIMEOUT": " ",
        "MPMD_RELAY_SOCKBUF_MB": "",
        "MPMD_RELAY_SEND_MB": "256",
        "MPMD_RELAY_RECV_MB": "",
    }
    with mock.patch.dict(os.environ, env):
      c = self.context(0, streams=None, timeout_s=None)
      self.assertEqual(
          (c.streams, c.chunk, c.timeout_s, c.sockbuf, c.send_cap, c.recv_cap),
          (3, 2 << 20, 1800, 0, 256 << 20, 4096 << 20),
      )
      c = self.context(1, streams=1, chunk_mb=0.5, timeout_s=7, sockbuf_mb=0, send_mb=0, recv_mb=0.5)
      self.assertEqual(
          (c.streams, c.chunk, c.timeout_s, c.sockbuf, c.send_cap, c.recv_cap), (1, 1 << 19, 7, 0, 0, 1 << 19)
      )
      self.assertIn("sends on their way: no cap, unclaimed receives: 0.5 MiB, timeout 7 s", c.describe())
    refused = (
        ({"streams": 0}, {}, r"0 streams per peer \(MPMD_RELAY_STREAMS\): want at least 1"),
        ({"streams": None}, {"MPMD_RELAY_STREAMS": "0"}, "0 streams per peer"),
        ({"chunk_mb": 0}, {}, r"0 MiB chunks \(MPMD_RELAY_CHUNK_MB\): want at least a byte"),
        ({}, {"MPMD_RELAY_CHUNK_MB": "0"}, "0 MiB chunks"),
        ({"timeout_s": 0}, {}, r"a 0 s timeout \(MPMD_RELAY_TIMEOUT\): want more than 0"),
        ({"timeout_s": None}, {"MPMD_RELAY_TIMEOUT": "0"}, "a 0 s timeout"),
        ({"timeout_s": float("inf")}, {}, "a inf s timeout"),
        ({"sockbuf_mb": -1}, {}, r"-1 MiB socket buffers \(MPMD_RELAY_SOCKBUF_MB\): want 0"),
        ({"send_mb": -1}, {}, r"-1 MiB of sends on their way \(MPMD_RELAY_SEND_MB\): want 0 \(no cap\) or more"),
        ({}, {"MPMD_RELAY_RECV_MB": "nan"}, r"nan MiB of unclaimed receives \(MPMD_RELAY_RECV_MB\): want 0"),
    )
    for kw, env, msg in refused:
      with (
          self.subTest(kw=kw, env=env),
          mock.patch.dict(os.environ, env),
          self.assertRaisesRegex(ValueError, "^RelayContext: " + msg),
      ):
        self.context(2, **kw)
    self.assertEqual(relay_threads(), [n for c in self.ctxs for n in ["relay-listen"]])

  def test_a_failed_publish_takes_no_number(self):
    """A context whose address the key-value store refused once: its
    listener is shut, and its number is not used up -- the next context
    takes it, and so meets the other processes' n-th context, where theirs
    succeeded the first time.  (The number used to be taken first: the
    process stayed a context ahead of its peers, each side waiting under a
    key the other never used, and the listener ran on with nobody to close
    it.)"""

    class Flaky(FakeKV):
      fails = 1

      def key_value_set(self, k, v, allow_overwrite=False):
        if self.fails:
          self.fails -= 1
          raise RuntimeError("the coordination service is busy (by the test)")
        return super().key_value_set(k, v, allow_overwrite)

    kv = Flaky()
    with mock.patch.object(transfer, "_relay_contexts", 7):
      with self.assertRaisesRegex(RuntimeError, "busy"):
        transfer.RelayContext(kv=kv, pid=0, ip="127.0.0.1")
      self.assertEqual(relay_threads(), [])
      for n in (7, 8):
        self.ctxs.append(transfer.RelayContext(kv=kv, pid=0, ip="127.0.0.1"))
        self.assertEqual(self.ctxs[-1].key, f"mpmd/relay/{n}")
      self.ctxs.append(transfer.RelayContext(kv=kv, pid=0, key="mine", ip="127.0.0.1"))  # its own key: no number
      self.assertEqual(transfer._relay_contexts, 9)
    self.assertEqual(sorted(kv.d), ["mine/addr/0", "mpmd/relay/7/addr/0", "mpmd/relay/8/addr/0"])

  def test_context_needs_a_key_value_store(self):
    """Without jax.distributed (and no `kv`) there is nowhere to publish the
    address."""
    with self.assertRaisesRegex(RuntimeError, "jax.distributed is not initialized"):
      transfer.RelayContext(ip="127.0.0.1")

  def test_timing_counts_every_sample(self):
    """Counts, totals and maxima cover every sample since the last reset;
    only the percentiles come from the newest _RELAY_SAMPLES kept per
    channel (here 4), and `kept` says how many those are.  (The counts and
    totals used to be the kept samples', worded as totals: past 16384 shards
    a channel's "sent N shards" and "s in all" stopped growing.)"""
    c = self.context(0)
    with mock.patch.object(transfer, "_RELAY_SAMPLES", 4):
      for i in range(10):
        c._note("send_host", "a", 0.001 * (i + 1))
        c._note("send_wire", "a", 0.002)
      c._note("send_host", "b", 0.5)
    t = c.timing()
    a, every = t["channels"]["a"]["send_host"], t["all"]["send_host"]
    self.assertEqual((a["n"], a["kept"], every["n"], every["kept"]), (10, 4, 11, 5))
    np.testing.assert_allclose(
        [a["total_s"], a["max_ms"], a["p50_ms"], every["total_s"], every["max_ms"]], [0.055, 10, 8.5, 0.555, 500]
    )  # p50 of the kept 7-10 ms
    self.assertRegex(transfer.relay_timing_line(t), r"^sent 11 shards ")

  def test_ended_readers_are_let_go(self):
    """The readers of connections refused (here 20, each sending something
    other than a HELLO) are let go as they end, not kept, connections and
    all, until close(): the listener's next accept finds only the live
    stream's.  (A port scan used to grow the list for the context's life.)"""
    c = self.context(1)
    host, port = c.address.rsplit(":", 1)
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      for _ in range(20):
        with socket.create_connection((host, int(port))) as s:
          s.sendall(b"GET / HTTP/1.0\r\n\r\n" + bytes(64))
      wait_until(self, lambda: sum("refused a connection" in str(x.message) for x in w) == 20, what="20 refusals")
    wait_until(self, lambda: "relay-read" not in relay_threads(), what="the refused connections' readers' end")
    stream = self.raw_stream(c)  # a stream of process 0: one more accept
    wait_until(self, lambda: 0 in c._streams_from, what="the stream's HELLO")
    with c._lock:
      self.assertEqual([t.is_alive() for _, t in c._readers], [True])
    stream.close()  # its reader sees it end

  def test_no_peer_once_closed(self):
    """A send racing close() makes no peer after close() has taken its list:
    nothing would stop that peer's threads.  It raises instead."""
    c = self.context(0)
    c.close()
    with self.assertRaisesRegex(RelayError, r"relay context \S+ \(process 0\) is closed"):
      c._peer(1)
    self.assertEqual(c._peers, {})

  def test_put_after_peer_stop_raises(self):
    """A send that obtained `_peer(q)` before `close()` cannot enqueue onto a
    stopped peer whose stager already exited."""
    c0, _ = self.context(0), self.context(1)
    p = c0._peer(1)
    p.stop()
    p.join(time.monotonic() + 5)
    with self.assertRaisesRegex(RelayError, "is closed"):
      p.put(transfer._RelayUnsent(0, 0, "late"))
    self.assertEqual(p.pending, 0)

  def test_accept_setup_error_keeps_listener_alive(self):
    """An OSError during accepted-socket setup (e.g. peer reset before
    setsockopt) warns, closes the socket, and keeps the listener accepting."""
    real_socket = transfer.socket.socket
    fail_once = [True]
    wrapped = []

    class BadSetsockoptConn:
      """Accepted socket wrapper whose first `setsockopt` raises `OSError`."""

      def __init__(self, inner):
        self._inner = inner
        self.closed = False

      def settimeout(self, t):
        return self._inner.settimeout(t)

      def setsockopt(self, *a):
        if fail_once[0]:
          fail_once[0] = False
          raise OSError("connection reset (by the test)")
        return self._inner.setsockopt(*a)

      def close(self):
        self.closed = True
        return self._inner.close()

      def __getattr__(self, name):
        return getattr(self._inner, name)

    class WrappedListener:
      """Listener socket wrapper returning `BadSetsockoptConn` on the first accept."""

      def __init__(self, *a, **kw):
        self._inner = real_socket(*a, **kw)

      def accept(self):
        conn, addr = self._inner.accept()
        if fail_once[0]:
          w = BadSetsockoptConn(conn)
          wrapped.append(w)
          return w, addr
        return conn, addr

      def __getattr__(self, name):
        return getattr(self._inner, name)

    with mock.patch.object(transfer.socket, "socket", WrappedListener):
      c = self.context(1)
    host, port = c.address.rsplit(":", 1)
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      with socket.create_connection((host, int(port))):
        pass
      wait_until(
          self,
          lambda: any("accept setup failed" in str(x.message) for x in w) and wrapped and wrapped[0].closed,
          what="accept setup failure warning and socket close",
      )
    self.assertTrue(c._listener.is_alive())
    stream = self.raw_stream(c)
    wait_until(self, lambda: 0 in c._streams_from, what="listener still accepting after setup error")
    stream.close()

  def test_a_peer_given_up_while_it_connects(self):
    """close() giving up on a peer (`abort`) while its stager is still
    opening streams: the stager opens no more and closes the one it had just
    opened, which the streams' shutdown before it did not see, and fails no
    send of this process.  (It used to list that stream unlocked and go on
    to open every other and start their writers, for a peer given up on.)"""
    c0, _ = self.context(0, streams=3), self.context(1)
    real, calls = transfer._relay_connect, []

    def connect(*a):
      calls.append(a)
      s = real(*a)
      if len(calls) == 2:  # as close() at its deadline would: the second stream is open, not yet listed
        wait_until(self, lambda: 1 in c0._peers, what="the peer")
        c0._peers[1].abort(RelayError("given up on (by the test)"))
      return s

    with mock.patch.object(transfer, "_relay_connect", connect):
      p = c0._peer(1)
      p.put(transfer._RelayUnsent(0, 0, "nothing (by the test)"))
      with p.cv:  # the stager drains it once done connecting
        self.assertTrue(p.cv.wait_for(lambda: not p.pending, 30))
    self.assertEqual(len(calls), 2)
    self.assertEqual((len(p.socks), p.writers, c0._send_err), (1, [], None))


class PipelineStorageTest(Loopback):
  """What ds_ep_pipeline does with a relay receive: files it where the
  consuming op pops it, and only that pop waits for the bytes."""

  def test_pop_resolves(self):
    """The step loop's act / cotangents storage under multi-controller JAX
    (_RelayBox) hands the consumer the array a RelayFuture stands for
    (anything else as it was filed), and the receive's error if it failed.
    One controller's storage (_Box) is a plain dict: no relay there."""
    # where used: the pipeline driver, a module of the package this one's transfer layer comes before
    from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp  # pylint: disable=import-outside-toplevel

    self.assertIs(dsp._Box.pop, dict.pop)
    s, r = self.pair()
    box = dsp._RelayBox()
    want = value(AVAL.shape, "float32", 11)
    box[(1, 0)] = r.send_flat([None])[0]  # filed before its data is sent
    box[(1, 1)] = "not a future"
    s.send_flat([jax.device_put(want, self.src)])
    np.testing.assert_array_equal(np.asarray(box.pop((1, 0))), want)
    self.assertEqual(box.pop((1, 1)), "not a future")
    box = dsp._RelayBox()
    box["late"] = r.send_flat([None])[0]
    s.ctx.close()  # its data never comes
    with self.assertRaisesRegex(RelayError, "closed its relay streams"):
      box.pop("late")

  def test_needs_distributed(self):
    """Like 'xfer', the relay moves data between processes: one process
    refuses it when the pipeline is built."""
    from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp  # pylint: disable=import-outside-toplevel

    args = mh.TINY + "--stages 2 --vv 1 --fsdp 1 --ep 1 --gbs 8 --mb 4 --layers 2 --transport relay".split()
    with self.assertRaisesRegex(ValueError, "transport 'relay' .* needs one process per host"):
      dsp.build(dsp.make_parser().parse_args(args))


class RoutesTest(unittest.TestCase):
  """RelayChannel's routes: shard k from the host of source position k to
  the host of destination position k, any pairing of hosts."""

  def test_routes(self):
    cases = (
        # host-aligned: positions 0-1 on host 0 go to host 2, 2-3 on host 1 to host 3; host 4 idle
        (
            ([0, 0, 1, 1], [2, 2, 3, 3]),
            {0: ({2: [0, 1]}, {}), 1: ({3: [2, 3]}, {}), 2: ({}, {0: [0, 1]}), 3: ({}, {1: [2, 3]}), 4: ({}, {})},
        ),
        # one destination host fed by two source hosts, and the other way round (XferChannel refuses both)
        (([0, 0, 1, 1], [2, 2, 2, 2]), {0: ({2: [0, 1]}, {}), 2: ({}, {0: [0, 1], 1: [2, 3]})}),
        (([0, 0, 0, 0], [1, 1, 2, 2]), {0: ({1: [0, 1], 2: [2, 3]}, {}), 2: ({}, {0: [2, 3]})}),
        # interleaved positions
        (([0, 1, 0, 1], [2, 2, 3, 3]), {1: ({2: [1], 3: [3]}, {}), 3: ({}, {0: [2], 1: [3]})}),
    )
    for (ha, hb), want in cases:
      a, b = fake_mesh(ha), fake_mesh(hb, first_id=4)
      for pid, w in want.items():
        self.assertEqual(transfer.relay_routes(a, b, pid), w, (ha, hb, pid))
    with self.assertRaisesRegex(ValueError, "process 1 holds devices of both stages"):
      transfer.relay_routes(fake_mesh([0, 0, 1, 1]), fake_mesh([1, 1, 2, 2], 4), 1)
    a = fake_mesh([0, 0, 1, 1])
    with self.assertRaisesRegex(ValueError, "the two stages share devices"):
      transfer.relay_routes(a, mesh(list(a.devices.flat)[2:] + [FakeDevice(8, 2), FakeDevice(9, 2)]), 2)


# --------------------------------------------------------- two processes
def relay_check(bench_mib=64, bench_sends=16):
  """One process of `test_two_processes` (two processes of two CPU devices,
  jax.distributed over localhost): RelayChannels both ways between process
  0's stage and process 1's, carrying LEAVES (sharded over the stage,
  replicated, a scalar; bf16, f32, int32, bool, f16), 120 sends each way
  interleaved, each process sending on one channel while it receives on the
  other, up to 4 receives outstanding; every value checked on its
  destination sharding.  Then a `bench_mib` boundary `bench_sends` times
  0 -> 1, which process 1 times from a common barrier to its last array:
  a throughput smoke number (CPU device copies included)."""
  # where used: what only a child process of several needs (jax.distributed, the pipeline driver's start-up)
  from jax._src import distributed  # pylint: disable=import-outside-toplevel
  from maxtext.experimental.mpmd.jax import ds_ep_pipeline  # pylint: disable=import-outside-toplevel

  ds_ep_pipeline.init_distributed()
  pid, client = jax.process_index(), distributed.global_state.client
  own = [[d for d in jax.devices() if d.process_index == q] for q in range(2)]
  assert [len(x) for x in own] == [2, 2], own
  stages = [Mesh(np.array(own[q]), ("x",)) for q in range(2)]
  ctx = transfer.RelayContext()
  avals = [jax.ShapeDtypeStruct(shape, jnp.dtype(dt)) for shape, dt, _ in LEAVES]
  chans = []
  for a, b in ((0, 1), (1, 0)):
    src = [NamedSharding(stages[a], spec) for _, _, spec in LEAVES]
    dst = [NamedSharding(stages[b], spec) for _, _, spec in LEAVES]
    chans.append((a, b, transfer.RelayChannel(avals, src, dst, ctx, a, name=f"s{a}->s{b}"), src, dst))
  pending, n_checked = collections.deque(), 0

  def check(what, futs, vals, dst):
    for i, (f, v, d) in enumerate(zip(futs, vals, dst)):
      y = transfer.resolve(f)
      assert y.sharding == d, (what, i, y.sharding)
      np.testing.assert_array_equal(np.asarray(y).astype(np.float32), v.astype(np.float32), err_msg=f"{what} leaf {i}")

  rounds = 120
  for r in range(rounds):
    for a, _, ch, src, dst in chans:
      vals = [value(shape, dt, a, r, i) for i, (shape, dt, _) in enumerate(LEAVES)]
      if pid == a:
        assert ch.send_flat([jax.device_put(v, s) for v, s in zip(vals, src)]) == [None] * len(LEAVES)
      else:
        pending.append((f"{ch.name} round {r}", ch.send_flat([None] * len(LEAVES)), vals, dst))
    while len(pending) > 4:
      check(*pending.popleft())
      n_checked += 1
  while pending:
    check(*pending.popleft())
    n_checked += 1
  assert n_checked == rounds, n_checked
  print(f"relay: {rounds} sends each way, {n_checked} receives of {len(LEAVES)} leaves exact", flush=True)

  rows = bench_mib * 2**20 // (4 * 4096)
  big = jax.ShapeDtypeStruct((rows, 4096), jnp.float32)
  bch = transfer.RelayChannel(
      big, NamedSharding(stages[0], P("x")), NamedSharding(stages[1], P("x")), ctx, 9, name="bench s0->s1"
  )
  want = np.arange(rows * 4096, dtype=np.float32).reshape(rows, 4096)
  x = jax.device_put(want, NamedSharding(stages[0], P("x"))) if pid == 0 else None
  if pid == 1:  # the first one, not timed
    transfer.resolve(bch.send_flat([None])[0])
  else:
    bch.send_flat([x])
  client.wait_at_barrier("relay_bench_start", 300_000)
  t0 = time.perf_counter()
  if pid == 0:
    for _ in range(bench_sends):
      bch.send_flat([x])
  else:
    ys = [bch.send_flat([None])[0] for _ in range(bench_sends)]
    ys = jax.block_until_ready([transfer.resolve(y) for y in ys])
    dt = time.perf_counter() - t0
    np.testing.assert_array_equal(np.asarray(ys[-1]), want)
    print(
        f"relay throughput s0->s1: {bench_sends * rows * 4096 * 4 / 2**20 / dt:.0f} MiB/s "
        f"({bench_sends} x {bench_mib} MiB in {dt:.3f} s; {ctx.streams} streams, "
        f"{ctx.chunk / 2**20:g} MiB chunks)",
        flush=True,
    )
  client.wait_at_barrier("relay_check_done", 300_000)
  ctx.close()
  st = ctx.stats()
  assert not st["unclaimed"] and not st["waiting"], st
  print(f'relay ok: sent {st["sent"]} B, received {st["received"]} B', flush=True)


class TwoProcessTest(unittest.TestCase):

  def setUp(self):
    testing.require_multihost()  # starts two JAX processes

  def test_two_processes(self):
    """`relay_check` on two processes of two devices: no model, seconds."""
    outs = mh.run_multi(
        None,
        procs=2,
        devs=2,
        timeout=300,
        cmd=[sys.executable, "-c", "from tests.unit.mpmd_test import relay_test as m; m.relay_check()"],
    )
    mh.MultiHostTest._check_ok(self, outs)
    for i, (_, o) in enumerate(outs):
      self.assertIn("relay ok", o, f"process {i}:\n{o[-3000:]}")
      self.assertIn("120 receives of 5 leaves exact", o, f"process {i}:\n{o[-3000:]}")
    rate = re.search(r"relay throughput s0->s1: (\d+) MiB/s.*", outs[1][1])
    self.assertTrue(rate, outs[1][1][-3000:])
    print(f"\n  {rate[0]}", file=sys.stderr)


class PipelineTest(unittest.TestCase):
  """`ds_ep_pipeline --distributed --transport relay` against the same
  pipeline in one process (multihost_test's checks)."""

  _check_ok = mh.MultiHostTest._check_ok
  _records = mh.MultiHostTest._records
  _compare = mh.MultiHostTest._compare
  _check_one_session = mh.MultiHostTest._check_one_session

  def setUp(self):
    super().setUp()
    # every test here starts several JAX processes: skipped up front, not after its one-process reference run
    testing.require_multihost()

  @pytest.mark.scheduled_only
  def test_relay_transport(self):
    """PP=2 x FSDP=2 on 2 processes of 2 devices: every boundary copy (and
    gradient-norm hop) is two shards over the relay, both ways (circular
    V=2: s0 -> s1 -> s0 -> s1).  Within a stage the FSDP collectives are
    collective-permutes in one process, so the first step is the
    single-process one bit for bit (`_compare`).  Each stage's leader logs
    the relay's settings, and each process where its time went."""
    args = (
        mh.TINY
        + ("--stages 2 --vv 2 --fsdp 2 --ep 1 --gbs 8 --mb 4 --layers 4 --schedule search " "--transport relay").split()
    )
    outs, _ = self._compare(args, procs=2, devs=2)
    for i, (_, o) in enumerate(outs):
      self.assertRegex(
          o,
          rf"\[s{i} p{i}\] relay mpmd/relay/0 p{i} at 127\.0\.0\.1:\d+: 8 streams per peer, "
          r"4 MiB chunks, .*; this host: thp: ",
      )
      self.assertRegex(
          o,
          rf"\[s{i} p{i}\] relay timing, warmup steps: sent \d+ shards \(on the host p50 .*; "
          r"received \d+ \(wire p50 .*; consumers waited p50 .* s in all \(.*sumsq s",
      )

  @pytest.mark.scheduled_only
  def test_relay_stage_spans_two_processes(self):
    """PP=2 x FSDP=2 on 4 processes of one device: each stage spans two
    hosts, as in production (a stage per multi-host slice), so every
    boundary is two host pairs and each destination process assembles only
    its own shard.  The FSDP collectives cross processes too, over gloo,
    which does not even repeat itself: not `exact`."""
    args = mh.TINY + "--stages 2 --vv 2 --fsdp 2 --ep 1 --gbs 8 --mb 4 --layers 4 --transport relay".split()
    self._compare(args, procs=4, devs=1, collectives="gloo", exact=False)

  @pytest.mark.scheduled_only
  def test_relay_four_stages(self):
    """PP=4, one device per process, under --layout physical_origin_last
    (stage s on process s + 1 mod 4): 8 activation channels and 12
    gradient-norm hops, every hop issued before any update waits on one."""
    args = (
        mh.TINY
        + (
            "--stages 4 --vv 2 --fsdp 1 --ep 1 --gbs 8 --mb 4 --layers 8 --schedule search "
            "--layout physical_origin_last --transport relay"
        ).split()
    )
    self._compare(args, procs=4, devs=1)

  @pytest.mark.scheduled_only
  def test_relay_interleaved_pairs(self):
    """Interleaved 1F1B's F&B pairs over the relay: a remote pair issues its F's
    copy, then its B's (`_do_remote`), each a receive of its own."""
    args = (
        mh.TINY
        + (
            "--stages 2 --vv 2 --fsdp 1 --ep 1 --gbs 8 --mb 4 --layers 4 "
            "--schedule interleaved --pair-stages all --transport relay"
        ).split()
    )
    self._compare(args, procs=2, devs=1)

  @pytest.mark.scheduled_only
  def test_relay_no_overlap(self):
    """--no-overlap: a step's weights gathered up front, its gradients
    reduced after the loop and its update apart from them -- the other path
    through `step` to the gradient-norm hops."""
    args = (
        mh.TINY
        + (
            "--stages 2 --vv 2 --fsdp 1 --ep 1 --gbs 8 --mb 4 --layers 4 --schedule search "
            "--no-overlap --transport relay"
        ).split()
    )
    self._compare(args, procs=2, devs=1)

  @pytest.mark.scheduled_only
  def test_relay_v_stash_idle_process(self):
    """V placement with stash modes, PP=2, and a third process holding no
    stage: it opens no stream, and the run is the single-process one on the
    stages' 2 devices."""
    args = (
        mh.TINY
        + (
            "--stages 2 --vv 2 --fsdp 1 --ep 1 --gbs 8 --mb 4 --layers 4 --placement v "
            "--schedule stash --stash lite --stash-budget-gib 0.01 --transport relay"
        ).split()
    )
    outs, _ = self._compare(args, procs=3, devs=1, ref_devs=2)
    self.assertIn("[idle p2] this process holds no stage", outs[2][1])


def main():
  ap = argparse.ArgumentParser(description="the relay between two local processes: MiB/s")
  ap.add_argument("what", choices=["bench"])
  ap.add_argument("--mib", type=int, default=64, help="boundary size")
  ap.add_argument("--sends", type=int, default=16)
  ap.add_argument("--streams", type=int, default=0, help="MPMD_RELAY_STREAMS (0: its default)")
  ap.add_argument("--chunk-mb", type=float, default=0, help="MPMD_RELAY_CHUNK_MB (0: its default)")
  a = ap.parse_args()
  env = {k: str(v) for k, v in (("MPMD_RELAY_STREAMS", a.streams), ("MPMD_RELAY_CHUNK_MB", a.chunk_mb)) if v}
  code = f"from tests.unit.mpmd_test import relay_test as m; m.relay_check({a.mib}, {a.sends})"
  with mock.patch.dict(os.environ, env):
    outs = mh.run_multi(None, procs=2, devs=2, timeout=900, cmd=[sys.executable, "-c", code], require_env=False)
  for i, (rc, o) in enumerate(outs):
    print(f"===== process {i}: exit {rc}")
    print("\n".join(ln for ln in o.splitlines() if ln.startswith("relay")) if rc == 0 else o[-3000:])


if __name__ == "__main__":
  if len(sys.argv) > 1 and sys.argv[1] == "bench":
    main()
  else:
    unittest.main()
