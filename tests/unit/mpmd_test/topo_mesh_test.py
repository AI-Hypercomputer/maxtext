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

"""Unit tests for MPMD torus stage meshes, DCN multi-NIC discovery, pacing, and FP8 PP wire helpers."""

# pylint: disable=protected-access

import collections
import dataclasses
import itertools
import os
import types
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import topo_mesh
from maxtext.experimental.mpmd.jax import transfer


@dataclasses.dataclass(frozen=True)
class FakeDev:
  """Minimal fake TPU/CPU device carrying 3D torus coordinates and slice index."""

  id: int
  coords: tuple[int, int, int]
  core_on_chip: int
  slice_index: int
  process_index: int = 0
  platform: str = "tpu"


def fake_slices(shape, n_slices):
  """Builds `n_slices` synthetic 2-core-per-chip 3D torus device lists."""
  devs, i = [], 0
  for s in range(n_slices):
    for z, y, x, c in itertools.product(range(shape[2]), range(shape[1]), range(shape[0]), range(2)):
      devs.append(FakeDev(i, (x, y, z), c, s))
      i += 1
  return devs


def by_slice(devices):
  """Groups synthetic devices by `slice_index` sorted by device id."""
  g = collections.defaultdict(list)
  for d in devices:
    g[d.slice_index].append(d)
  return [sorted(g[k], key=lambda d: d.id) for k in sorted(g)]


class TopoMeshTest(absltest.TestCase):
  """Tests explicit torus mesh construction and MPMD DCN/ICI transport helpers."""

  def setUp(self):
    super().setUp()
    p = mock.patch.object(dsp, "slice_groups", by_slice)
    p.start()
    self.addCleanup(p.stop)

  def test_e1_core_minor(self):
    devs = fake_slices((4, 4, 4), 2)
    ms = topo_mesh.explicit_stage_meshes(2, 4, 32, devs, "fsdp=z;expert=x,y,core")
    self.assertLen(ms, 2)
    for s, m in enumerate(ms):
      self.assertEqual(dict(m.shape), {"fsdp": 4, "expert": 32})
      ring = m.devices[1]
      self.assertTrue(all(d.slice_index == s and d.coords[2] == 1 for d in ring))
      # core-minor: consecutive ring positions alternate cores of one chip, then y, then x
      self.assertEqual(
          [(d.coords[:2], d.core_on_chip) for d in ring[:4]],
          [((0, 0), 0), ((0, 0), 1), ((0, 1), 0), ((0, 1), 1)],
      )
      self.assertEqual(ring[8].coords[:2], (1, 0))
      self.assertEqual([d.coords[2] for d in m.devices[:, 0]], [0, 1, 2, 3])

  def test_e3_e4_proxies(self):
    ms = topo_mesh.explicit_stage_meshes(2, 4, 64, fake_slices((4, 4, 8), 2), "fsdp=y;expert=x,z,core")
    self.assertEqual(dict(ms[0].shape), {"fsdp": 4, "expert": 64})
    self.assertEqual({d.coords[1] for d in ms[0].devices[2]}, {2})
    ms = topo_mesh.explicit_stage_meshes(2, 4, 128, fake_slices((4, 8, 8), 2), "fsdp=x;expert=y,z,core")
    self.assertEqual(dict(ms[1].shape), {"fsdp": 4, "expert": 128})
    self.assertEqual({d.coords[0] for d in ms[1].devices[3]}, {3})

  def test_two_stages_a_slice(self):
    ms = topo_mesh.explicit_stage_meshes(4, 2, 32, fake_slices((4, 4, 4), 2), "stage=z;fsdp=z;expert=x,y,core")
    self.assertLen(ms, 4)
    self.assertEqual({d.coords[2] for d in ms[1].devices.flat}, {2, 3})
    self.assertEqual({d.slice_index for d in ms[2].devices.flat}, {1})

  def test_stage_meshes_slices_honors_env(self):
    devs = fake_slices((4, 4, 4), 2)
    with mock.patch.dict(os.environ, {"MPMD_MESH_AXES": "fsdp=z;expert=x,y,core"}):
      ms = dsp.stage_meshes(2, 4, 32, devices=devs, layout="slices")
    self.assertLen(ms, 2)
    self.assertEqual([d.coords[2] for d in ms[0].devices[:, 0]], [0, 1, 2, 3])
    self.assertIn("stage 0: mesh", topo_mesh.describe(ms))

  def test_errors(self):
    devs = fake_slices((4, 4, 4), 2)
    with self.assertRaisesRegex(ValueError, "fsdp 4 x expert 32"):
      topo_mesh.explicit_stage_meshes(2, 8, 16, devs, "fsdp=z;expert=x,y,core")
    with self.assertRaisesRegex(ValueError, "neither"):
      topo_mesh.explicit_stage_meshes(2, 4, 16, devs, "fsdp=z;expert=x,y")
    with self.assertRaisesRegex(ValueError, "both"):
      topo_mesh.parse_spec("fsdp=z;expert=z,core")
    self.assertIsNone(topo_mesh.explicit_stage_meshes(2, 4, 32, devs, ""))

  def test_resolve_relay_ips_auto_prefers_psp_dual_nics(self):
    fake_have = {
        "eth0": ["fd00::10"],
        "mgmt0": ["fd00::99"],
        "dcn2": ["fd00::20"],
        "dcn3": ["fd00::30"],
    }

    def fake_exists(path):
      return path in ("/sys/class/net/dcn2/device/psp", "/sys/class/net/dcn3/device/psp")

    with (
        mock.patch.dict(os.environ, {"MPMD_RELAY_IFACES": ""}),
        mock.patch.object(transfer, "iface_addrs", return_value=fake_have),
        mock.patch.object(os.path, "exists", side_effect=fake_exists),
    ):
      self.assertEqual(transfer.resolve_relay_ips("auto"), ["fd00::20", "fd00::30"])

    # Fallback when no /device/psp sysfs nodes exist: prefers known dual-NIC pairs over generic eth*.
    with (
        mock.patch.dict(os.environ, {"MPMD_RELAY_IFACES": ""}),
        mock.patch.object(transfer, "iface_addrs", return_value=fake_have),
        mock.patch.object(os.path, "exists", return_value=False),
    ):
      self.assertEqual(transfer.resolve_relay_ips("auto"), ["fd00::20", "fd00::30"])

  def test_relay_channel_xfer_late_pace_flushes_receiver_only(self):
    flushes = [0]

    def count_flush():
      flushes[0] += 1

    ctx = types.SimpleNamespace(
        check=lambda: None,
        xfer_pace="late",
        _flush_late=count_flush,
        _pace_pending=[],
    )
    sender = object.__new__(transfer.RelayChannel)
    sender._xfer_ch = types.SimpleNamespace(send_flat=lambda leaves: [None])
    sender.ctx = ctx
    sender.seq = 0
    sender.owns_src = True
    sender.owns_dst = False

    receiver = object.__new__(transfer.RelayChannel)
    arr = jnp.zeros((2,), dtype=jnp.float32)
    receiver._xfer_ch = types.SimpleNamespace(send_flat=lambda leaves: [arr])
    receiver.ctx = ctx
    receiver.seq = 0
    receiver.owns_src = False
    receiver.owns_dst = True

    # Receiver must flush and return XferFuture; sender must not trigger _flush_late.
    self.assertEqual(sender.send_flat([arr]), [None])
    self.assertEqual(flushes[0], 0)
    got = receiver.send_flat([None])
    self.assertEqual(flushes[0], 1)
    self.assertLen(got, 1)
    self.assertIs(transfer.resolve(got[0]), arr)
    self.assertEqual(ctx._pace_pending, [arr])

  def test_relay_context_xfer_explicit_keys_do_not_collide(self):
    fake_xfer = types.SimpleNamespace(
        _channels={},
        n_transport=4,
        transfer_size=2 << 20,
        ips=["127.0.0.1"],
        srv=types.SimpleNamespace(address=lambda: "127.0.0.1:9999"),
    )
    fake_xfer.register = types.MethodType(transfer.XferContext.register, fake_xfer)
    devs = jax.devices()
    m0 = jax.sharding.Mesh(np.array(devs[:1]).reshape(1, 1), ("fsdp", "expert"))
    m1 = jax.sharding.Mesh(np.array(devs[1:2] if len(devs) > 1 else devs[:1]).reshape(1, 1), ("fsdp", "expert"))
    spec = jax.sharding.PartitionSpec(("fsdp", "expert"), None)
    sh0 = jax.sharding.NamedSharding(m0, spec)
    sh1 = jax.sharding.NamedSharding(m1, spec)
    aval = jax.ShapeDtypeStruct((2, 8), jnp.float32)

    with (
        mock.patch.object(transfer, "xfer_context", return_value=fake_xfer),
        mock.patch.object(transfer, "xfer_peers", return_value=([0], [], 1, None)),
    ):
      ctx_a = transfer.RelayContext(kv=mock.Mock(), pid=0, key="explicit_a", backend="xfer")
      ch_a = transfer.RelayChannel(aval, sh0, sh1, ctx_a, idx=0, name="ch_a")
      ctx_a.close()
      ctx_b = transfer.RelayContext(kv=mock.Mock(), pid=0, key="explicit_b", backend="xfer")
      ch_b = transfer.RelayChannel(aval, sh0, sh1, ctx_b, idx=0, name="ch_b")
      self.assertNotEqual(ctx_a._xfer_base, ctx_b._xfer_base)
      self.assertIn(ch_a._xfer_ch.idx, fake_xfer._channels)
      self.assertIn(ch_b._xfer_ch.idx, fake_xfer._channels)
      self.assertNotEqual(ch_a._xfer_ch.idx, ch_b._xfer_ch.idx)
      with self.assertRaisesRegex(ValueError, r"not in \[0, 2\*\*16\)"):
        transfer.RelayChannel(aval, sh0, sh1, ctx_b, idx=1 << 16, name="ch_overflow")
      ctx_b.close()

  def test_native_max_inflight_pacing(self):
    transfer.flush_native_inflight()

    class _FakeArr:
      """Stub device array tracking readiness and deletion state."""

      def __init__(self, idx, *, deleted=False, donate_err=False):
        self.idx = idx
        self._ready = False
        self._deleted = deleted
        self._donate_err = donate_err

      def is_deleted(self):
        return self._deleted

      def is_ready(self):
        return self._ready

      def block_until_ready(self):
        if self._donate_err:
          raise RuntimeError("Array has been deleted or donated.")
        self._ready = True
        return self

    def _mk_ch(owns_dst):
      ch = object.__new__(transfer.CrossProcessChannel)
      ch.name = "fake"
      ch.n_leaves = len(owns_dst)
      ch.validate = False
      ch.owns_src = [False] * len(owns_dst)
      ch.owns_dst = list(owns_dst)
      ch._dev_lists = [None] * len(owns_dst)
      ch.dst = [None] * len(owns_dst)
      ch._copy_semantics = [transfer.REUSE_INPUT] * len(owns_dst)
      ch._placeholders = [object()] * len(owns_dst)
      return ch

    def _check_cap(cap):
      transfer._NATIVE_RECV_INFLIGHT.clear()
      created = []
      max_unready = 0

      def _fake_copy(srcs, unused_dls, unused_dsts, unused_sems):
        nonlocal max_unready
        del unused_dls, unused_dsts, unused_sems
        out = [_FakeArr(len(created) + i) for i in range(len(srcs))]
        created.extend(out)
        unready = sum(1 for a in transfer._NATIVE_RECV_INFLIGHT if not a.is_ready() and not a.is_deleted())
        max_unready = max(max_unready, unready)
        return out

      ch_f = _mk_ch([True])
      ch_b = _mk_ch([True])
      ch_bystander = _mk_ch([False])
      with (
          mock.patch.dict(os.environ, {"MPMD_NATIVE_MAX_INFLIGHT": str(cap)}),
          mock.patch.object(transfer, "_BATCHED_COPY", _fake_copy),
      ):
        for step in range(10):
          (ch_f if step % 2 == 0 else ch_b).send_flat([None])
          self.assertLessEqual(len(transfer._NATIVE_RECV_INFLIGHT), cap)
        self.assertLessEqual(max_unready, cap - 1)
        before = list(transfer._NATIVE_RECV_INFLIGHT)
        ch_bystander.send_flat([None])
        self.assertEqual(list(transfer._NATIVE_RECV_INFLIGHT), before)
        ch_big = _mk_ch([True] * (cap + 2))
        ch_big.send_flat([None] * (cap + 2))
        self.assertLen(transfer._NATIVE_RECV_INFLIGHT, cap + 2)
        transfer._NATIVE_RECV_INFLIGHT.append(_FakeArr(998, deleted=True))
        transfer._NATIVE_RECV_INFLIGHT.append(_FakeArr(999, donate_err=True))
        transfer.flush_native_inflight()
        self.assertEmpty(transfer._NATIVE_RECV_INFLIGHT)

    for cap in (2, 4):
      _check_cap(cap)

    with (
        mock.patch.dict(os.environ, {"MPMD_NATIVE_MAX_INFLIGHT": ""}),
        mock.patch.object(transfer, "_BATCHED_COPY", lambda srcs, *_: [_FakeArr(0)] * len(srcs)),
    ):
      _mk_ch([True]).send_flat([None])
      self.assertEmpty(transfer._NATIVE_RECV_INFLIGHT)

  def test_stage_dvfs_p_state(self):
    tpu_mesh = types.SimpleNamespace(devices=np.array([FakeDev(0, (0, 0, 0), 0, 0, platform="tpu")]))
    cpu_mesh = types.SimpleNamespace(devices=np.array([FakeDev(0, (0, 0, 0), 0, 0, platform="cpu")]))
    base = {"xla_flag": "1"}
    with mock.patch.dict(os.environ, {"MPMD_STAGE_P_STATES": ""}):
      self.assertIsNone(ds_ep.stage_dvfs_p_state(0))
      self.assertEqual(ds_ep.with_stage_p_state(base, 0, tpu_mesh), base)
    with mock.patch.dict(os.environ, {"MPMD_STAGE_P_STATES": "0:4,7:6"}):
      self.assertEqual(ds_ep.with_stage_p_state(base, 0, tpu_mesh)["xla_tpu_dvfs_p_state"], "4")
      self.assertNotIn("xla_tpu_dvfs_p_state", ds_ep.with_stage_p_state(base, 1, tpu_mesh))
      self.assertEqual(ds_ep.with_stage_p_state(base, 7, tpu_mesh)["xla_tpu_dvfs_p_state"], "6")
      self.assertEqual(ds_ep.with_stage_p_state(base, 0, cpu_mesh), base)
    with mock.patch.dict(os.environ, {"MPMD_STAGE_P_STATES": "4,7,7,7,7,7,7,6"}):
      sigs = [
          tuple(sorted((k, str(v)) for k, v in ds_ep.with_stage_p_state(base, s, tpu_mesh).items())) for s in range(8)
      ]
      self.assertNotEqual(sigs[0], sigs[1])
      self.assertNotEqual(sigs[7], sigs[1])
      self.assertLen(set(sigs[1:7]), 1)

  def test_pp_dtype_and_mapped_future(self):
    with mock.patch.dict(os.environ, {"MPMD_PP_DTYPE": ""}):
      self.assertEqual(dsp.pp_dtype_mode(), "bf16")
    with mock.patch.dict(os.environ, {"MPMD_PP_DTYPE": "fp8_fwd"}):
      self.assertEqual(dsp.pp_dtype_mode(), "fp8_fwd")
    with mock.patch.dict(os.environ, {"MPMD_PP_DTYPE": "fp8"}):
      self.assertEqual(dsp.pp_dtype_mode(), "fp8")
    for unsupported in ("fp8_fused", "fp8_fwd_fused", "invalid"):
      with mock.patch.dict(os.environ, {"MPMD_PP_DTYPE": unsupported}):
        with self.assertRaises(ValueError):
          dsp.pp_dtype_mode()

    calls = [0]
    inner = transfer.MappedFuture([2, 3], lambda a, b: a + b)

    def _combine(x, y):
      calls[0] += 1
      return x * y

    outer = transfer.MappedFuture([inner, 10], _combine)
    self.assertEqual(transfer.resolve(outer), 50)
    self.assertEqual(transfer.resolve(outer), 50)
    self.assertEqual(calls[0], 1)

    # End-to-end Pipeline._send forward (is_bwd=False) and backward (is_bwd=True) roundtrips with rows=3 (> 2).
    devs = jax.devices()
    m0 = jax.sharding.Mesh(np.array(devs[:1]).reshape(1, 1), ("fsdp", "expert"))
    m1 = jax.sharding.Mesh(np.array(devs[1:2] if len(devs) > 1 else devs[:1]).reshape(1, 1), ("fsdp", "expert"))
    spec = jax.sharding.PartitionSpec(("fsdp", "expert"), None, None)
    sh0 = jax.sharding.NamedSharding(m0, spec)
    sh1 = jax.sharding.NamedSharding(m1, spec)
    rng = np.random.default_rng(0)
    act_x = jax.device_put(jnp.asarray(rng.standard_normal((3, 16, 64)), dtype=jnp.bfloat16), sh0)
    cot_x = jax.device_put(jnp.asarray(rng.standard_normal((3, 16, 64)), dtype=jnp.bfloat16), sh1)
    act_aval = jax.ShapeDtypeStruct((3, 16, 64), jnp.bfloat16)
    fp8_aval = (
        jax.ShapeDtypeStruct((3, 16, 64), jnp.uint8),
        jax.ShapeDtypeStruct((3, 16, 1), jnp.float32),
    )

    def _cos(a, b):
      af, bf = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
      return float(np.sum(af * bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))

    # 1) MPMD_PP_DTYPE='fp8': both forward (e4m3fn) and backward (e5m2) use 2-leaf channels.
    p_fp8 = types.SimpleNamespace(
        _pp_dtype="fp8",
        _act_spec=spec,
        _act_dtype=jnp.bfloat16,
        _pp_q_cache={},
        _pp_dq_cache={},
        meshes=[m0, m1],
        multi=False,
        local=frozenset({0, 1}),
        channels={
            (0, 1): transfer.Channel(fp8_aval, sh0, sh1, name="s0->s1"),
            (1, 0): transfer.Channel(fp8_aval, sh1, sh0, name="s1->s0"),
        },
    )
    p_fp8.channels_bwd = p_fp8.channels
    y_fwd = dsp.Pipeline._send(p_fp8, 0, 1, act_x, is_bwd=False)
    y_bwd = dsp.Pipeline._send(p_fp8, 1, 0, cot_x, is_bwd=True)
    self.assertEqual(y_fwd.shape, (3, 16, 64))
    self.assertEqual(y_fwd.dtype, jnp.bfloat16)
    self.assertEqual(y_fwd.sharding, sh1)
    self.assertGreater(_cos(act_x, y_fwd), 0.99)
    self.assertEqual(y_bwd.shape, (3, 16, 64))
    self.assertEqual(y_bwd.dtype, jnp.bfloat16)
    self.assertEqual(y_bwd.sharding, sh0)
    self.assertGreater(_cos(cot_x, y_bwd), 0.98)

    # Multi-controller lazy MappedFuture path under MPMD_PP_DTYPE='fp8'.
    p_fp8.multi = True
    fut_fwd = dsp.Pipeline._send(p_fp8, 0, 1, act_x, is_bwd=False)
    self.assertIsInstance(fut_fwd, transfer.MappedFuture)
    np.testing.assert_array_equal(np.asarray(transfer.resolve(fut_fwd)), np.asarray(y_fwd))

    # 2) MPMD_PP_DTYPE='fp8_fwd': forward quantizes over 2-leaf channel; backward sends native bf16 over channels_bwd.
    p_fwd_only = types.SimpleNamespace(
        _pp_dtype="fp8_fwd",
        _act_spec=spec,
        _act_dtype=jnp.bfloat16,
        _pp_q_cache={},
        _pp_dq_cache={},
        meshes=[m0, m1],
        multi=False,
        local=frozenset({0, 1}),
        channels={(0, 1): transfer.Channel(fp8_aval, sh0, sh1, name="s0->s1")},
        channels_bwd={(1, 0): transfer.Channel(act_aval, sh1, sh0, name="s1->s0:bwd")},
    )
    y_fwd2 = dsp.Pipeline._send(p_fwd_only, 0, 1, act_x, is_bwd=False)
    y_bwd2 = dsp.Pipeline._send(p_fwd_only, 1, 0, cot_x, is_bwd=True)
    self.assertEqual(y_fwd2.shape, (3, 16, 64))
    self.assertGreater(_cos(act_x, y_fwd2), 0.99)
    np.testing.assert_array_equal(np.asarray(y_bwd2), np.asarray(cot_x))

  def test_zipf_tokens_deterministic(self):
    fake_p = types.SimpleNamespace(
        gbs=4, seq=31, scfg=types.SimpleNamespace(model=types.SimpleNamespace(vocab_size=248320))
    )
    got = dsp.Pipeline.zipf_tokens(fake_p, seed=0, step=0)
    self.assertEqual(got.shape, (4, 32))
    self.assertEqual(got.dtype, np.int32)
    self.assertGreaterEqual(int(got.min()), 0)
    self.assertLess(int(got.max()), 248320)
    np.testing.assert_array_equal(got, dsp.Pipeline.zipf_tokens(fake_p, seed=0, step=0))
    got_s1 = dsp.Pipeline.zipf_tokens(fake_p, seed=0, step=1)
    self.assertFalse(np.array_equal(got, got_s1))


if __name__ == "__main__":
  absltest.main()
