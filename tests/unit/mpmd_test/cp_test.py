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

"""CPU check of ds_ep's context parallelism (StageConfig.cp): a sequence cut into cp chunks, a row each, R rows a device.

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
        python3 -m pytest tests/unit/mpmd_test/cp_test.py -q

The rows (ds_ep_pipeline.cp_rows) must put chunk e % cp of R sequences on the device at 'expert' position e, the same
sequences row for row across a CP group, and invert (cp_unrows); the CP group's collectives (cp_group: shift, rotate,
hop, exchange and its inverse, exchange_heads, gather_kv) must move numpy's blocks, forward and VJP, either
implementation.  MLA over the chunks (each device's queries against the kv latents its 'expert' ring neighbours hold)
must be MLA over the whole sequence, output and gradients, and so must the Qwen3.5 family's Gated DeltaNet over the
chunks (qwen35.gdn_cp: its conv's halo and its state chain from the ranks before) and its gated attention
(qwen35.attention_cp: Ulysses' head exchange, or the earlier chunks' keys and values); and a pipeline of cp=2 / cp=4
microbatches must train like one of whole sequences on the same tokens (cp=1 at fewer, longer microbatches), in fp32.
"""

import collections
import concurrent.futures
import dataclasses
import functools
import gc
import itertools
import types
import unittest
import warnings
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from packaging.version import Version
import pytest

from maxtext.experimental.mpmd.jax.deepseek import attention
from maxtext.experimental.mpmd.jax.deepseek import rope
from maxtext.experimental.mpmd.jax.deepseek.config import DeepSeekConfig
from maxtext.experimental.mpmd.jax.qwen35 import attention as q_attention
from maxtext.experimental.mpmd.jax.qwen35 import attention_cp as q_attention_cp
from maxtext.experimental.mpmd.jax.qwen35 import gdn as q_gdn
from maxtext.experimental.mpmd.jax.qwen35 import gdn_cp as q_gdn_cp
from maxtext.experimental.mpmd.jax.qwen35.config import GDN_CHUNK_INVERSES, GDN_CONV_IMPLS, GDN_CP_FOLDS, Qwen35Config
from maxtext.experimental.mpmd.jax import cp_group
from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import testing
from maxtext.experimental.mpmd.jax import xprof_utils as xprof

try:
  import tokamax

  HAVE_TOKAMAX = True
except Exception:  # pragma: no cover
  HAVE_TOKAMAX = False

SEQ, D, H = 256, 128, 2


def setUpModule():
  testing.require_cpu()


def attn_cfg(kernel, seq=SEQ):
  # splash blocks are multiples of 128 (its kv lanes): a cp=4 chunk of 128 needs seq 512
  return DeepSeekConfig(
      vocab_size=128,
      emb_dim=D,
      num_decoder_layers=1,
      first_num_dense_layers=0,
      num_query_heads=H,
      num_kv_heads=H,
      q_lora_rank=64,
      kv_lora_rank=64,
      mlp_dim=64,
      moe_mlp_dim=64,
      num_experts=4,
      num_experts_per_tok=2,
      shared_experts=1,
      routed_bias=False,
      attention_kernel=kernel,
      sa_block_q=128,
      sa_block_kv=128,
      sa_block_kv_compute=128,
      max_target_length=seq,
      dtype=jnp.float32,
  )


def mla_params(cfg, seed=0):
  shapes = ds_ep.layer_shapes(cfg)["self_attention"]
  keys = iter(jax.random.split(jax.random.key(seed), 16))
  out = {}
  for name, leaf in shapes.items():
    k, shape = next(iter(leaf.items()))
    if k == "scale":
      out[name] = {k: 1.0 + 0.1 * jax.random.normal(next(keys), shape, jnp.float32)}
    else:
      out[name] = {k: jax.random.normal(next(keys), shape, jnp.float32) * (shape[0] ** -0.5)}
  return out


def _rel(a, b):
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def _out_and_grads(f, w, x, seg, probe):
  """f(w, x, seg), and the gradients in w and x of its sum against `probe`, from one forward pass."""

  def loss(w, x):
    y = f(w, x, seg)
    return jnp.sum(y * probe), y

  (_, y), (gw, gx) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(w, x)
  return y, gw, gx


@functools.partial(jax.jit, static_argnames="cfg")
def _whole_out_and_grads(w, x, seg, probe, freqs, cfg):
  """_out_and_grads of attention.mla over the whole sequences x [B, SEQ, D], jitted: one program a config and shape,
  which the cp layouts with as many sequences share (run eagerly, its ops compiled one at a time, it took most of a
  CPAttention check)."""
  b, t = x.shape[:2]

  def whole(w, x, seg):
    pos = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32), (b, t))
    return attention.mla(w, x, pos, seg, freqs, cfg)

  return _out_and_grads(whole, w, x, seg, probe)


# (cp, fsdp, ep): one CP group a ring (cp == ep) and several (ep / cp = 2, 4), one 'fsdp' row and two
ROW_SHAPES = ((2, 1, 2), (2, 2, 2), (2, 1, 4), (2, 2, 4), (2, 1, 8), (4, 1, 4), (4, 2, 4), (4, 1, 8))


def _sequences(mbs, seq, *trailing):
  """[mbs, seq, *trailing] int32: sequence i's token t is i x 10000 + t, repeated along the trailing axes."""
  a = (np.arange(mbs)[:, None] * 10000 + np.arange(seq)[None]).astype(np.int32)
  return np.ascontiguousarray(np.broadcast_to(a.reshape(mbs, seq, *(1,) * len(trailing)), (mbs, seq, *trailing)))


class CPRows(unittest.TestCase):
  """ds_ep_pipeline.cp_rows / cp_unrows: a microbatch's sequences as context parallelism's rows on a stage of
  fsdp x ep devices, R = cp x mbs / (fsdp x ep) a device -- row j of device d = f x ep + e is chunk e % cp of sequence
  (f x (ep / cp) + e // cp) x R + j, so row j of every rank of a CP group is one sequence's -- and back."""

  def test_layout_and_round_trip(self):
    """Every row of every layout of ROW_SHAPES at R in (1, 2, 4) against the rule, the round trip back, and at R = 1
    a plain reshape; jax arrays as numpy ones; cp 1 the sequences themselves; layouts with no whole R refused."""
    L = 6
    for (cp, fsdp, ep), R in itertools.product(ROW_SHAPES, (1, 2, 4)):
      with self.subTest(cp=cp, fsdp=fsdp, ep=ep, R=R):
        n_dev = fsdp * ep
        mbs = R * n_dev // cp
        a = _sequences(mbs, cp * L, 3)
        rows = dsp.cp_rows(a, cp, n_dev)
        self.assertEqual(rows.shape, (cp * mbs, L, 3))
        for f, e, j in itertools.product(range(fsdp), range(ep), range(R)):
          d, g, r = f * ep + e, f * (ep // cp) + e // cp, e % cp
          np.testing.assert_array_equal(rows[d * R + j], a[g * R + j, r * L : (r + 1) * L])
        np.testing.assert_array_equal(dsp.cp_unrows(rows, cp, n_dev), a)
        np.testing.assert_array_equal(np.asarray(dsp.cp_rows(jnp.asarray(a), cp, n_dev)), rows)
        if R == 1:
          np.testing.assert_array_equal(rows, a.reshape(cp * mbs, L, 3))
    a = _sequences(4, 8)
    self.assertIs(dsp.cp_rows(a, 1, 4), a)
    self.assertIs(dsp.cp_unrows(a, 1, 4), a)
    for bad in (lambda: dsp.cp_rows(_sequences(1, 8), 2, 4), lambda: dsp.cp_rows(_sequences(2, 7), 2, 4)):
      with self.assertRaisesRegex(ValueError, "cp_rows: .* want seq a multiple of cp"):
        bad()
    with self.assertRaisesRegex(ValueError, "cp_unrows: 6 rows at cp=2 over 4 devices"):
      dsp.cp_unrows(np.zeros((6, 4)), 2, 4)

  @testing.needs_devices(8, "ROW_SHAPES' layouts, expert axes of up to 8")
  def test_device_ownership(self):
    """As the stage programs see it: inside a shard_map over ('fsdp', 'expert'), the device lax.axis_index places
    at (f, e) holds, for rows laid out by cp_rows and put P(FE, None), chunk ds_ep.cp_chunk = e % cp of its CP
    group's sequences, R of them in order -- at R in (1, 2, 4) on every layout of ROW_SHAPES."""
    L = 4
    for (cp, fsdp, ep), R in itertools.product(ROW_SHAPES, (1, 2, 4)):
      with self.subTest(cp=cp, fsdp=fsdp, ep=ep, R=R):
        n_dev = fsdp * ep
        mesh = Mesh(np.array(jax.devices()[:n_dev]).reshape(fsdp, ep), ds_ep.FE)
        a = _sequences(R * n_dev // cp, cp * L)
        rows = jax.device_put(dsp.cp_rows(a, cp, n_dev), NamedSharding(mesh, P(ds_ep.FE, None)))
        scfg = types.SimpleNamespace(cp=cp, ep=ep)

        def body(x):
          where = jnp.stack([lax.axis_index("fsdp"), lax.axis_index("expert"), jnp.asarray(ds_ep.cp_chunk(scfg))])
          return x, where[None]

        held, where = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=P(ds_ep.FE, None),
                out_specs=(P(ds_ep.FE, None), P(ds_ep.FE)),
                check_vma=False,
            )
        )(rows)
        held, where = np.asarray(held).reshape(n_dev, R, L), np.asarray(where)
        for blk in range(n_dev):
          f, e, r = (int(v) for v in where[blk])
          self.assertEqual(r, e % cp)
          g = f * (ep // cp) + e // cp
          for j in range(R):
            np.testing.assert_array_equal(held[blk, j], a[g * R + j, r * L : (r + 1) * L])


# (cp, fsdp, ep) of the CP group tests: ROW_SHAPES' layouts, each ring cut into groups of cp
GROUP_SHAPES = ROW_SHAPES


def _device_blocks(x, n_dev):
  b = x.shape[0] // n_dev
  return [x[d * b : (d + 1) * b] for d in range(n_dev)]


def _ref_move(x, cp, ep, n_dev, src):
  """numpy: device d = f x ep + g x cp + r gets the block of its group's rank src(r) (None: zeros)."""
  blocks = _device_blocks(x, n_dev)
  out = []
  for d in range(n_dev):
    r = d % ep % cp
    q = src(r)
    out.append(np.zeros_like(blocks[d]) if q is None else blocks[d - r + q])
  return np.concatenate(out, axis=0)


def _ref_shift(x, cp, ep, n_dev, j):
  return _ref_move(x, cp, ep, n_dev, lambda r: r - j if 0 <= r - j < cp else None)


def _ref_rotate(x, cp, ep, n_dev, j):
  return _ref_move(x, cp, ep, n_dev, lambda r: (r - j) % cp)


def _ref_exchange(x, cp, ep, n_dev, s, c):
  """numpy: rank r of a group gets block r of axis s of every rank's block, in rank order along axis c (axes of a
  device's block, the leading row axis 0)."""
  blocks = _device_blocks(x, n_dev)
  out = []
  for d in range(n_dev):
    r = d % ep % cp
    first = d - r
    pieces = [np.split(blocks[first + q], cp, axis=s)[r] for q in range(cp)]
    out.append(np.concatenate(pieces, axis=c))
  return np.concatenate(out, axis=0)


def _ref_exchange_heads(x, cp, ep, n_dev, heads):
  """numpy: a device block's head axis (2) holds tensors of `heads` heads side by side; rank r gets heads
  [r h / cp, (r + 1) h / cp) of each tensor of every rank's block, the ranks' rows in rank order along axis 1, the
  tensors side by side again."""
  blocks = _device_blocks(x, n_dev)
  out = []
  for d in range(n_dev):
    r = d % ep % cp
    first, per, o = d - r, [], 0
    for h in heads:
      n = h // cp
      per.append(np.concatenate([blocks[first + q][:, :, o + r * n : o + (r + 1) * n] for q in range(cp)], axis=1))
      o += h
    out.append(np.concatenate(per, axis=2))
  return np.concatenate(out, axis=0)


def _ref_exchange_heads_t(ct, cp, ep, n_dev, heads):
  """numpy: `_ref_exchange_heads`' transpose (its inverse): rank r's heads block p of each tensor is chunk r (axis
  1) of rank p's cotangent, that tensor's columns."""
  blocks = _device_blocks(ct, n_dev)
  out = []
  for d in range(n_dev):
    r = d % ep % cp
    first, per, o = d - r, [], 0
    for h in heads:
      n = h // cp
      per.append(np.concatenate([np.split(blocks[first + p], cp, axis=1)[r][:, :, o : o + n] for p in range(cp)], axis=2))
      o += n
    out.append(np.concatenate(per, axis=2))
  return np.concatenate(out, axis=0)


def _ref_gather_kv(x, cp, ep, n_dev):
  """numpy: rank r's slots along axis 1 -- slot i < cp - 1 rank r - (cp - 1 - i)'s block (zeros where there is no
  such rank), the last its own -- and their segment ids (1 a slot that holds a block, else 0)."""
  blocks = _device_blocks(x, n_dev)
  out, seg = [], []
  for d in range(n_dev):
    r = d % ep % cp
    slots, ids = [], []
    for i in range(cp - 1):
      j = cp - 1 - i
      slots.append(blocks[d - j] if r >= j else np.zeros_like(blocks[d]))
      ids.append(np.full(blocks[d].shape[:2], int(r >= j), np.int32))
    out.append(np.concatenate(slots + [blocks[d]], axis=1))
    seg.append(np.concatenate(ids + [np.ones(blocks[d].shape[:2], np.int32)], axis=1))
  return np.concatenate(out, axis=0), np.concatenate(seg, axis=0)


def _ref_gather_kv_t(ct, cp, ep, n_dev):
  """numpy: `_ref_gather_kv`'s transpose: a rank's own slot's cotangent plus, for each later rank r + j of its
  group, that rank's slot cp - 1 - j's."""
  blocks = _device_blocks(ct, n_dev)
  out = []
  for d in range(n_dev):
    r = d % ep % cp
    acc = np.split(blocks[d], cp, axis=1)[cp - 1].copy()
    for j in range(1, cp - r):
      acc = acc + np.split(blocks[d + j], cp, axis=1)[cp - 1 - j]
    out.append(acc)
  return np.concatenate(out, axis=0)


@testing.needs_devices(8, "GROUP_SHAPES' layouts, expert axes of up to 8")
class CPGroup(unittest.TestCase):
  """cp_group's collectives inside a shard_map over ('fsdp', 'expert'), as the stage programs call them: shift,
  rotate, exchange and unexchange against numpy, forward and VJP (each one's transpose, by numpy: the shift and the
  rotation by -j, the inverse exchange), under 'ppermute' and 'xla', and the two against each other bit for bit --
  on one CP group a ring (cp == ep: 'xla' without replica groups) and several (axis_index_groups), on one 'fsdp' row
  and two, Auto and Explicit meshes.  Against numpy on integer-valued fp32 data, where every sum is exact, so numpy's
  order of a transpose's sums is any order; 'ppermute' against 'xla' on real-valued data too, where two
  implementations adding a transpose's terms in other orders would differ in the last bits."""

  B, L, H, D = 2, 8, 4, 3

  def _run(self, fn, cp, fsdp, ep, impl, axis_type=AxisType.Auto, seed=0, heads=None, real=False):
    """fn(block, scfg) over every device's block of a random [fsdp x ep x B, L, H, D] (`heads` in place of H where
    given) -> (x, y, ct, dx) as numpy: the input, the output, a random cotangent and its VJP; integer-valued fp32, or
    with `real` normal samples."""
    n_dev = fsdp * ep
    mesh = Mesh(np.array(jax.devices()[:n_dev]).reshape(fsdp, ep), ds_ep.FE, axis_types=(axis_type,) * 2)
    scfg = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives=impl)
    rng = np.random.default_rng(seed)
    draw = (lambda shape: rng.standard_normal(shape)) if real else (lambda shape: rng.integers(-8, 9, size=shape))
    x = draw((n_dev * self.B, self.L, heads or self.H, self.D)).astype(np.float32)
    f = jax.jit(
        jax.shard_map(lambda a: fn(a, scfg), mesh=mesh, in_specs=P(ds_ep.FE), out_specs=P(ds_ep.FE), check_vma=False)
    )
    with jax.set_mesh(mesh):  # (an Explicit mesh builds the zero cotangent of a shift by |j| >= cp in its context)
      xs = jax.device_put(x, NamedSharding(mesh, P(ds_ep.FE)))
      y, vjp = jax.vjp(f, xs)
      ct = draw(y.shape).astype(np.float32)
      (dx,) = vjp(jax.device_put(ct, NamedSharding(mesh, P(ds_ep.FE))))
    return x, np.asarray(y), ct, np.asarray(dx)

  def _both(self, fn, ref, ref_t, cp, fsdp, ep, axis_type=AxisType.Auto, heads=None):
    """fn under 'ppermute' and 'xla' against numpy (ref forward, ref_t its transpose) on integer-valued data, and bit
    for bit against each other on that and on real-valued data, forward and VJP."""
    for real in (False, True):
      got = {}
      for impl in ("ppermute", "xla"):
        x, y, ct, dx = self._run(fn, cp, fsdp, ep, impl, axis_type, heads=heads, real=real)
        if not real:
          np.testing.assert_array_equal(y, ref(x), err_msg=f"{impl} forward")
          np.testing.assert_array_equal(dx, ref_t(ct), err_msg=f"{impl} VJP")
        got[impl] = (y, dx)
      for what, a, b in zip(("forward", "VJP"), got["ppermute"], got["xla"]):
        self.assertEqual(a.dtype, b.dtype)
        np.testing.assert_array_equal(a, b, err_msg=f"ppermute vs xla, {what}, {'real' if real else 'integer'} data")

  def test_shift(self):
    """Rank q to q + j, no wrap, zeros where a rank has no rank j before it -- j = 1 .. cp - 1 and -1; |j| >= cp
    zeros everywhere."""
    for (cp, fsdp, ep), at in itertools.product(GROUP_SHAPES, (AxisType.Auto, AxisType.Explicit)):
      n_dev = fsdp * ep
      for j in [*range(1, cp), -1, cp]:
        with self.subTest(cp=cp, fsdp=fsdp, ep=ep, j=j, axis_type=at.name):
          self._both(
              lambda a, s, j=j: cp_group.shift(a, s, j, name="cp_shift_test"),
              lambda v, j=j: _ref_shift(v, cp, ep, n_dev, j),
              lambda v, j=j: _ref_shift(v, cp, ep, n_dev, -j),
              cp,
              fsdp,
              ep,
              at,
          )

  def test_rotate(self):
    """Rank q to (q + j) % cp -- j = 1 .. cp - 1, -1 and cp (x itself)."""
    for cp, fsdp, ep in GROUP_SHAPES:
      n_dev = fsdp * ep
      for j in [*range(1, cp), -1, cp]:
        with self.subTest(cp=cp, fsdp=fsdp, ep=ep, j=j):
          self._both(
              lambda a, s, j=j: cp_group.rotate(a, s, j, name="cp_rotate_test"),
              lambda v, j=j: _ref_rotate(v, cp, ep, n_dev, j),
              lambda v, j=j: _ref_rotate(v, cp, ep, n_dev, -j),
              cp,
              fsdp,
              ep,
          )

  def test_hop(self):
    """Rank k - 1 to rank k of each group and nothing else, k = 1 .. cp - 1: every other rank zeros, forward and VJP
    (the cotangent from rank k back to rank k - 1) -- one collective-permute of one pair a group under either
    cp_collectives, in its scope and tag; k outside 1 .. cp - 1 refused."""
    for cp, fsdp, ep in GROUP_SHAPES:
      n_dev = fsdp * ep
      for k in range(1, cp):
        with self.subTest(cp=cp, fsdp=fsdp, ep=ep, k=k):
          self._both(
              lambda a, s, k=k: cp_group.hop(a, s, k, name="cp_hop_test"),
              lambda v, k=k: _ref_move(v, cp, ep, n_dev, lambda r: k - 1 if r == k else None),
              lambda v, k=k: _ref_move(v, cp, ep, n_dev, lambda r: k if r == k - 1 else None),
              cp,
              fsdp,
              ep,
          )
          mesh = Mesh(np.array(jax.devices()[:n_dev]).reshape(fsdp, ep), ds_ep.FE)
          for impl in cp_group.CP_COLLECTIVES:
            scfg = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives=impl)
            body = jax.make_jaxpr(
                jax.shard_map(
                    lambda a, s=scfg, k=k: cp_group.hop(a, s, k, name="cp_probe", tag="mb0"),
                    mesh=mesh,
                    in_specs=P(ds_ep.FE),
                    out_specs=P(ds_ep.FE),
                    check_vma=False,
                )
            )(jnp.zeros((n_dev * self.B, self.L, self.H, self.D)))
            eqns = [e for e in _all_eqns(body.jaxpr) if e.primitive.name in ("ppermute", "all_to_all", "all_gather")]
            self.assertEqual([e.primitive.name for e in eqns], ["ppermute"], impl)
            want = [(g * cp + k - 1, g * cp + k) for g in range(ep // cp)]
            self.assertEqual([tuple(p) for p in eqns[0].params["perm"]], want)
            self.assertIn("cp_probe/mb0", str(eqns[0].source_info.name_stack))
    scfg = types.SimpleNamespace(cp=4, ep=4, cp_collectives="auto")
    for k in (0, 4, -1):
      with self.subTest(k=k), self.assertRaisesRegex(ValueError, f"hop {k}: want 1 <= k < cp=4"):
        cp_group.hop(jnp.zeros(4), scfg, k, name="n")

  def test_exchange_and_its_inverse(self):
    """exchange heads -> sequence (split 2, concat 1) and back, sequence -> heads, negative axes; its VJP is the
    inverse exchange; unexchange(exchange(x)) is x."""
    for (cp, fsdp, ep), at in itertools.product(GROUP_SHAPES, (AxisType.Auto, AxisType.Explicit)):
      n_dev = fsdp * ep
      for s, c in ((2, 1), (1, 2), (-2, -3)):
        with self.subTest(cp=cp, fsdp=fsdp, ep=ep, split=s, concat=c, axis_type=at.name):
          # a block's axes: rows 0, then L, H, D; the numpy reference cuts a device's block
          sa, ca = s % 4, c % 4
          self._both(
              lambda a, g, s=s, c=c: cp_group.exchange(a, g, s, c, name="cp_exchange_test"),
              lambda v, sa=sa, ca=ca: _ref_exchange(v, cp, ep, n_dev, sa, ca),
              lambda v, sa=sa, ca=ca: _ref_exchange(v, cp, ep, n_dev, ca, sa),
              cp,
              fsdp,
              ep,
              at,
          )
          for impl in ("ppermute", "xla"):
            x, y, _, _ = self._run(
                lambda a, g, s=s, c=c: cp_group.unexchange(
                    cp_group.exchange(a, g, s, c, name="cp_exchange_test"), g, s, c, name="cp_unexchange_test"
                ),
                cp,
                fsdp,
                ep,
                impl,
                at,
            )
            np.testing.assert_array_equal(y, x, err_msg=f"{impl}: unexchange(exchange(x))")

  def _collectives(self, fn, cp, fsdp, ep, impl, heads=None):
    """The collectives fn(block, scfg) traces inside a shard_map over (fsdp, ep), in order."""
    mesh = Mesh(np.array(jax.devices()[: fsdp * ep]).reshape(fsdp, ep), ds_ep.FE)
    scfg = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives=impl)
    body = jax.make_jaxpr(
        jax.shard_map(lambda a: fn(a, scfg), mesh=mesh, in_specs=P(ds_ep.FE), out_specs=P(ds_ep.FE), check_vma=False)
    )(jnp.zeros((fsdp * ep * self.B, self.L, heads or self.H, self.D)))
    return [e for e in _all_eqns(body.jaxpr) if e.primitive.name in ("ppermute", "all_to_all", "all_gather")]

  def test_exchange_heads(self):
    """Query, key and value heads (8, 4 and 4 here) through ONE exchange, packed rank by rank: rank r holds heads
    [r h / cp, (r + 1) h / cp) of each tensor over its group's whole sequences, the chunks in rank order -- so a
    query head's kv heads (GQA, h // 2 here) are on its rank -- against numpy, forward and VJP (the inverse), both
    implementations bit for bit; one exchange's collectives under its scope and tag (cp - 1 collective-permutes, or
    one all_to_all); and the inverse of the output is unexchange's (split the sequence, concatenate the heads)."""
    heads = (8, 4, 4)
    cut = list(np.cumsum(heads)[:-1])

    def fn(a, s, tag=None):
      q, k, v = jnp.split(a, cut, axis=2)
      return jnp.concatenate(cp_group.exchange_heads([q, k, v], s, name="cp_heads_test", tag=tag), axis=2)

    for (cp, fsdp, ep), at in itertools.product(GROUP_SHAPES, (AxisType.Auto, AxisType.Explicit)):
      n_dev = fsdp * ep
      with self.subTest(cp=cp, fsdp=fsdp, ep=ep, axis_type=at.name):
        self._both(
            fn,
            lambda v: _ref_exchange_heads(v, cp, ep, n_dev, heads),
            lambda v: _ref_exchange_heads_t(v, cp, ep, n_dev, heads),
            cp,
            fsdp,
            ep,
            at,
            heads=sum(heads),
        )
        for impl in ("ppermute", "xla"):
          x, y, _, _ = self._run(
              lambda a, s: cp_group.unexchange(
                  cp_group.exchange_heads([a], s, name="cp_heads_test")[0], s, 2, 1, name="cp_heads_out_test"
              ),
              cp,
              fsdp,
              ep,
              impl,
              at,
          )
          np.testing.assert_array_equal(y, x, err_msg=f"{impl}: unexchange(exchange_heads([x])[0], 2, 1)")
    for cp, fsdp, ep in ((2, 1, 4), (4, 1, 4), (2, 2, 4)):
      for impl in cp_group.CP_COLLECTIVES:
        with self.subTest(cp=cp, fsdp=fsdp, ep=ep, impl=impl, what="collectives"):
          eqns = self._collectives(lambda a, s: fn(a, s, tag="mb0"), cp, fsdp, ep, impl, heads=sum(heads))
          names = collections.Counter(e.primitive.name for e in eqns)
          self.assertEqual(names, {"ppermute": cp - 1} if cp_group.resolve(impl) == "ppermute" else {"all_to_all": 1})
          for e in eqns:
            self.assertIn("cp_heads_test/mb0", str(e.source_info.name_stack))

  def test_gather_kv(self):
    """The blocks of the ranks before this one in cp_kv_context's slot layout -- slot i < cp - 1 rank
    r - (cp - 1 - i)'s, zeros where there is none, this rank's own last -- with their segment ids (1 on a slot that
    holds a block) and the queries' offset (cp - 1) L, against numpy; the VJP every earlier slot's cotangent back on
    its rank, added to its own slot's; both implementations bit for bit (cp - 1 shifts, each slot one source's: under
    'xla' an all_gather a slot); cp - 1 collectives under its scope and tag, the farthest rank's first."""
    for (cp, fsdp, ep), at in itertools.product(GROUP_SHAPES, (AxisType.Auto, AxisType.Explicit)):
      n_dev = fsdp * ep
      with self.subTest(cp=cp, fsdp=fsdp, ep=ep, axis_type=at.name):
        self._both(
            lambda a, s: cp_group.gather_kv(a, s, name="cp_gather_test")[0],
            lambda v: _ref_gather_kv(v, cp, ep, n_dev)[0],
            lambda v: _ref_gather_kv_t(v, cp, ep, n_dev),
            cp,
            fsdp,
            ep,
            at,
        )
        mesh = Mesh(np.array(jax.devices()[:n_dev]).reshape(fsdp, ep), ds_ep.FE)
        scfg = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives="auto")
        offsets = []

        def ids(a):
          _, seg, off = cp_group.gather_kv(a, scfg, name="cp_gather_test")
          offsets.append(off)
          return seg

        x = np.zeros((n_dev * self.B, self.L, self.H, self.D), np.float32)
        got = jax.jit(jax.shard_map(ids, mesh=mesh, in_specs=P(ds_ep.FE), out_specs=P(ds_ep.FE), check_vma=False))(x)
        np.testing.assert_array_equal(np.asarray(got), _ref_gather_kv(x, cp, ep, n_dev)[1])
        self.assertEqual(offsets, [(cp - 1) * self.L])
    for cp, fsdp, ep in ((2, 1, 4), (4, 1, 4), (4, 2, 4)):
      for impl in cp_group.CP_COLLECTIVES:
        with self.subTest(cp=cp, fsdp=fsdp, ep=ep, impl=impl, what="collectives"):
          eqns = self._collectives(
              lambda a, s: cp_group.gather_kv(a, s, name="cp_gather_test", tag="mb1")[0], cp, fsdp, ep, impl
          )
          if cp_group.resolve(impl) == "ppermute":
            self.assertEqual(
                [[tuple(p) for p in e.params["perm"]] for e in eqns],
                [cp_group.shift_pairs(cp, ep, j) for j in range(cp - 1, 0, -1)],
            )
          else:
            self.assertEqual([e.primitive.name for e in eqns], ["all_gather"] * (cp - 1))
          for e in eqns:
            self.assertIn("cp_gather_test/mb1", str(e.source_info.name_stack))

  def test_the_collectives_each_implementation_traces(self):
    """'auto' is 'ppermute'; 'ppermute' traces collective-permutes only (an exchange cp - 1 of them), 'xla' one
    all_to_all (an exchange) or all_gather (shift, rotate), with a replica group a CP group where cp < ep and none at
    cp == ep; each collective under its scope, its tag beneath."""
    self.assertEqual([cp_group.resolve(c) for c in cp_group.CP_COLLECTIVES], ["ppermute", "ppermute", "xla"])
    with self.assertRaisesRegex(ValueError, "cp_collectives must be one of"):
      cp_group.resolve("nccl")
    for cp, fsdp, ep in ((2, 1, 4), (4, 1, 4), (2, 2, 4)):
      mesh = Mesh(np.array(jax.devices()[: fsdp * ep]).reshape(fsdp, ep), ds_ep.FE)
      for impl in cp_group.CP_COLLECTIVES:
        scfg = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives=impl)
        for fn, want in (
            (lambda a: cp_group.exchange(a, scfg, 2, 1, name="cp_probe", tag="mb1"), "exchange"),
            (lambda a: cp_group.shift(a, scfg, 1, name="cp_probe", tag="mb1"), "move"),
            (lambda a: cp_group.rotate(a, scfg, 1, name="cp_probe", tag="mb1"), "move"),
        ):
          with self.subTest(cp=cp, fsdp=fsdp, ep=ep, impl=impl, fn=want):
            body = jax.make_jaxpr(
                jax.shard_map(fn, mesh=mesh, in_specs=P(ds_ep.FE), out_specs=P(ds_ep.FE), check_vma=False)
            )(jnp.zeros((fsdp * ep * self.B, self.L, self.H, self.D)))
            eqns = [e for e in _all_eqns(body.jaxpr) if e.primitive.name in ("ppermute", "all_to_all", "all_gather")]
            names = collections.Counter(e.primitive.name for e in eqns)
            if cp_group.resolve(impl) == "ppermute":
              self.assertEqual(names, {"ppermute": cp - 1 if want == "exchange" else 1})
            else:
              self.assertEqual(names, {"all_to_all" if want == "exchange" else "all_gather": 1})
              got = eqns[0].params["axis_index_groups"]
              got = None if got is None else [list(g) for g in got]
              self.assertEqual(got, None if cp == ep else [list(range(g * cp, g * cp + cp)) for g in range(ep // cp)])
            for e in eqns:
              self.assertIn("cp_probe/mb1", str(e.source_info.name_stack))

  def test_cp_1_and_refusals(self):
    """At cp 1 nothing is traced: x itself (a shift by j != 0, zeros); a scope name is required; an 'expert' axis of
    another size than scfg.ep, and an exchange axis that does not cut into cp blocks, are refused."""
    one = types.SimpleNamespace(cp=1, ep=4, cp_collectives="xla")
    x = jnp.arange(8.0).reshape(2, 4)
    for got in (
        cp_group.shift(x, one, 0, name="n"),
        cp_group.rotate(x, one, 1, name="n"),
        cp_group.exchange(x, one, 0, 1, name="n"),
        cp_group.unexchange(x, one, 0, 1, name="n"),
    ):
      self.assertIs(got, x)
    np.testing.assert_array_equal(cp_group.shift(x, one, 1, name="n"), np.zeros((2, 4)))
    self.assertEqual(cp_group.rank(one), 0)
    q, k = jnp.zeros((2, 4, 8, 3)), jnp.zeros((2, 4, 2, 3))
    got = cp_group.exchange_heads([q, k], one, name="n")
    self.assertTrue(got[0] is q and got[1] is k)
    slots, seg, off = cp_group.gather_kv(k, one, name="n")
    self.assertTrue(slots is k and seg is None and off == 0)
    four = types.SimpleNamespace(cp=4, ep=4, cp_collectives="auto")
    for tensors in ([q, k], [q, jnp.zeros((2, 4, 4, 2))], [q, jnp.zeros((2, 4, 4, 3), jnp.bfloat16)]):
      with self.subTest(exchange_heads=[(t.shape, str(t.dtype)) for t in tensors]):
        with self.assertRaisesRegex(ValueError, "exchange_heads: want \\[b, L, H_i, D\\] tensors of one b, L, D"):
          cp_group.exchange_heads(tensors, four, name="n")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(1, 4), ds_ep.FE)
    sm = lambda fn: jax.shard_map(fn, mesh=mesh, in_specs=P(ds_ep.FE), out_specs=P(ds_ep.FE), check_vma=False)
    x = jnp.zeros((8, 4, 6))
    for scfg, fn, msg in (
        (
            types.SimpleNamespace(cp=2, ep=4, cp_collectives="auto"),
            lambda a, s: cp_group.shift(a, s, 1, name=""),
            "name must be a non-empty str",
        ),
        (
            types.SimpleNamespace(cp=2, ep=8, cp_collectives="auto"),
            lambda a, s: cp_group.rotate(a, s, 1, name="n"),
            "the 'expert' axis in scope has 4 devices, the stage config ep=8",
        ),
        (
            types.SimpleNamespace(cp=4, ep=4, cp_collectives="xla"),
            lambda a, s: cp_group.exchange(a, s, 2, 1, name="n"),
            "does not cut into cp=4 blocks",
        ),
        (
            types.SimpleNamespace(cp=2, ep=4, cp_collectives="xla"),
            lambda a, s: cp_group.exchange(a, s, 1, -2, name="n"),
            "split_axis and concat_axis are one axis",
        ),
    ):
      with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
        jax.make_jaxpr(sm(lambda a, s=scfg, fn=fn: fn(a, s)))(x)


def _all_eqns(jaxpr):
  """Every equation of `jaxpr`, its sub-jaxprs' (a shard_map's body, a jit's) included: ds_ep_test._count_eqns'
  walk."""
  for e in jaxpr.eqns:
    yield e
    for v in e.params.values():
      for sub in v if isinstance(v, (tuple, list)) else (v,):
        if hasattr(getattr(sub, "jaxpr", sub), "eqns"):
          yield from _all_eqns(getattr(sub, "jaxpr", sub))


@testing.needs_devices(4)
class CPAttention(unittest.TestCase):
  """attention.mla with ds_ep.cp_kv_context on cp devices of an 'expert' axis (each holding one chunk of every
  sequence of its ring) against attention.mla over the whole sequences: output, input and every weight gradient."""

  def _check(self, cp, ep, kernel, SEQ=SEQ, segments="ones", R=1):
    """`segments`: the sequences' segment ids -- 'ones' (one document each, as layer_fwd's synthetic data), None
    (no ids: the chunk mask is the keys' ids alone) or 'packed' (documents of 96 tokens, numbered on from 1 and
    starting at another offset in each sequence, so some cross a chunk boundary).  `R`: rows a device, each its
    rank's chunk of another sequence (ds_ep_pipeline.cp_rows)."""
    cfg = attn_cfg(kernel, SEQ)
    scfg = ds_ep.StageConfig(
        model=cfg,
        fsdp=1,
        ep=ep,
        wi_tiling=(128,) * 9,
        wo_tiling=(128,) * 9,
        gmm_impl="ragged_dot",
        use_ragged_sort=False,
        fsdp_collectives="xla",
        cp=cp,
    )
    B = R * ep // cp  # sequences: R rows a device
    w = mla_params(cfg)
    x = jax.random.normal(jax.random.key(1), (B, SEQ, D), jnp.float32)
    probe = jax.random.normal(jax.random.key(2), (B, SEQ, D), jnp.float32)
    freqs = rope.freqs_cis_for(cfg, SEQ)
    seg = {  # built in numpy: as jnp ops, each compiled on its own at every new shape
        "ones": np.ones((B, SEQ), np.int32),
        None: None,
        "packed": 1 + (np.arange(SEQ, dtype=np.int32)[None] + 40 * np.arange(B, dtype=np.int32)[:, None]) // 96,
    }[segments]
    seg = None if seg is None else jnp.asarray(seg)

    mesh = Mesh(np.array(jax.devices()[:ep]).reshape(1, ep), ds_ep.FE)
    s = SEQ // cp

    def local(w, x, seg):  # x: this device's rows, [R, s, D]; seg their ids, [R, s]
      pos = jnp.broadcast_to(ds_ep.cp_chunk(scfg) * s + jnp.arange(s, dtype=jnp.int32), (x.shape[0], s))
      return attention.mla(w, x, pos, seg, freqs, cfg, kv_context=ds_ep.cp_kv_context(scfg))

    wspec = jax.tree.map(lambda _: P(), w)
    sspec = None if seg is None else P(ds_ep.FE)
    sharded = jax.shard_map(
        local, mesh=mesh, in_specs=(wspec, P(ds_ep.FE), sspec), out_specs=P(ds_ep.FE), check_vma=False
    )

    def chunked(w, x, seg):  # [B, SEQ, D] -> rows [B * cp, s, D], R a device (cp_rows), and back
      put = lambda a: jax.device_put(dsp.cp_rows(a, cp, ep), NamedSharding(mesh, P(ds_ep.FE)))
      return dsp.cp_unrows(sharded(w, put(x), None if seg is None else put(seg)), cp, ep)

    # the chunks' program compiles in a thread while the whole sequences' traces, compiles and runs in this one (XLA
    # compiles release the GIL; tracing stays in this thread)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
      chunks = pool.submit(jax.jit(functools.partial(_out_and_grads, chunked)).lower(w, x, seg, probe).compile)
      want, gw_want, gx_want = _whole_out_and_grads(w, x, seg, probe, freqs, cfg)
      got, gw_got, gx_got = chunks.result()(w, x, seg, probe)
    errs = {"out": _rel(got, want), "dx": _rel(gx_got, gx_want)}
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(gw_got)[0], jax.tree.leaves(gw_want)):
      errs["d" + jax.tree_util.keystr(path)] = _rel(a, b)
    worst = max(errs, key=errs.get)
    print(f"cp={cp} ep={ep} R={R} {kernel} segments={segments}: worst rel err {errs[worst]:.2e} ({worst})")
    for k, e in errs.items():
      self.assertLess(e, 2e-5, f"cp={cp} R={R} {kernel} segments={segments} {k}: {e:.3g}")
    return errs

  @testing.needs_devices(8, "cp 2 and 4 over expert axes of up to 8")
  def test_reference_kernel(self):
    for cp, ep in ((2, 2), (2, 4), (4, 4), (4, 8)):
      with self.subTest(cp=cp, ep=ep):
        self._check(cp, ep, "reference")

  @testing.needs_devices(8, "cp 2 and 4 over expert axes of up to 8")
  def test_two_rows_a_device(self):
    """R = 2 rows a device, each its rank's chunk of another sequence (ds_ep_pipeline.cp_rows): cp_kv_context's
    collectives move a device's whole block of rows, so row j meets row j of the group's other ranks -- the same
    sequence -- with one CP group a ring (cp == ep) and two (ep / cp = 2), packed documents too."""
    for (cp, ep), segments in itertools.product(((2, 2), (2, 4), (4, 4), (4, 8)), ("ones", "packed")):
      with self.subTest(cp=cp, ep=ep, segments=segments):
        self._check(cp, ep, "reference", segments=segments, R=2)

  def test_without_segment_ids(self):
    """mla's segment_ids may be None: the later chunks are still masked (the keys' ids alone), on every kernel."""
    for kernel, seq in (("reference", SEQ), ("splash", 512)):
      for cp, ep in ((2, 2), (4, 4)):
        with self.subTest(kernel=kernel, cp=cp, ep=ep):
          self._check(cp, ep, kernel, SEQ=seq, segments=None)

  def test_packed_segment_ids(self):
    """Packed sequences: each slot's keys carry their chunk's own document ids, the later chunks' taken out.  One
    sequence at cp 4 on the reference kernel, two at cp 2 on splash: test_packed_segment_ids_every_layout runs both
    kernels at every (cp, ep) on scheduled runs."""
    for kernel, seq, cp, ep in (("reference", SEQ, 4, 4), ("splash", 512, 2, 4)):
      with self.subTest(kernel=kernel, cp=cp, ep=ep):
        self._check(cp, ep, kernel, SEQ=seq, segments="packed")

  @pytest.mark.scheduled_only
  def test_packed_segment_ids_every_layout(self):
    """test_packed_segment_ids on both kernels at cp 2 x ep 2, cp 2 x ep 4 and cp 4 x ep 4 (~15 s on CI's CPU
    runners); test_packed_segment_ids is its PR-time cover."""
    for kernel, seq in (("reference", SEQ), ("splash", 512)):
      for cp, ep in ((2, 2), (2, 4), (4, 4)):
        with self.subTest(kernel=kernel, cp=cp, ep=ep):
          self._check(cp, ep, kernel, SEQ=seq, segments="packed")

  def test_splash_kernel(self):
    """The jax splash kernel (--attn splash, the runs'), interpret mode off TPU."""
    for cp, ep in ((2, 2), (4, 4)):
      with self.subTest(cp=cp, ep=ep):
        self._check(cp, ep, "splash", SEQ=512)

  @unittest.skipUnless(HAVE_TOKAMAX, "needs tokamax")
  def test_tokamax_splash_kernel(self):
    # tokamax 0.0.16 began pruning splash tiles by segment ids (_refine_mask_info_with_segments), and in interpret
    # mode on jax < 0.11.2 the backward pass then goes wrong on both sides of this check, the whole sequences and the
    # context-parallel chunks: with the pruning patched out, jax 0.11.1 passes.  On a TPU v6e the compiled kernel's
    # gradients were right on jax 0.11.1 (whole sequences of 512 with segment ids, tokamax 0.0.17).
    if (
        jax.default_backend() != "tpu"
        and jax.__version_info__[:3] < (0, 11, 2)
        and Version(tokamax.__version__) >= Version("0.0.16")
    ):
      self.skipTest(
          "on jax < 0.11.2, tokamax >= 0.0.16's splash in interpret mode can give wrong gradients with "
          "segment ids, context parallel or not: dx off by 0.40 here on jax 0.11.0 and 0.11.1 with tokamax "
          "0.0.16 to 0.0.18.dev, where tokamax 0.0.12 to 0.0.15 and jax 0.11.2 pass"
      )
    for cp, ep in ((2, 2), (4, 4)):
      with self.subTest(cp=cp, ep=ep):
        self._check(cp, ep, "tokamax_splash", SEQ=512)

  def test_offset_and_kv_segments_reference(self):
    """attention_op's offset / kv_segment_ids on the reference kernel against an explicit mask."""
    cfg = attn_cfg("reference")
    b, t, s, n, d = 1, 64, 128, 2, 32
    ks = jax.random.split(jax.random.key(3), 3)
    q, k, v = (jax.random.normal(kk, (b, l, n, d)) for kk, l in zip(ks, (t, s, s)))
    qseg = jnp.ones((b, t), jnp.int32)
    kseg = jnp.concatenate([jnp.zeros((b, 32), jnp.int32), jnp.ones((b, s - 32), jnp.int32)], axis=1)
    out = attention.attention_op(q, k, v, qseg, cfg, kseg, s - t)
    keep = (jnp.arange(s)[None, :] <= jnp.arange(t)[:, None] + (s - t)) & (kseg[0] == 1)[None, :]
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k)
    p = jax.nn.softmax(jnp.where(keep[None, None], logits, -1e30), axis=-1)
    self.assertLess(_rel(out, jnp.einsum("bhqk,bkhd->bqhd", p, v)), 1e-5)


def gdn_cfg(conv="conv", **kw):
  """A Qwen3.5-family config for the Gated DeltaNet under context parallelism, fp32: 2 key heads x 2 value heads each
  (the rule repeats the key heads), Dk = Dv = 16, chunks of 8 tokens, conv impl `conv`."""
  base = dict(
      vocab_size=64,
      emb_dim=32,
      num_decoder_layers=4,
      num_query_heads=4,
      num_kv_heads=2,
      head_dim=32,
      mrope_section=(2, 1, 1),
      gdn_num_key_heads=2,
      gdn_num_value_heads=4,
      gdn_key_head_dim=16,
      gdn_value_head_dim=16,
      gdn_chunk_size=8,
      moe_mlp_dim=16,
      num_experts=4,
      num_experts_per_tok=2,
      max_target_length=256,
      dtype=jnp.float32,
      gdn_conv_impl=conv,
  )
  return Qwen35Config(**{**base, **kw})


def gdn_params(cfg, seed=0):
  """One Gated DeltaNet layer's weights: the projections ~ N(0, 1 / fan_in), the gated norm's scale 1 + N(0, 0.1),
  dt_bias 0.5 N(0, 1), and A_log mild on half the value heads -- A ~ U(1e-3, 0.05): a state that lasts across rows,
  so that what the chain hands on shows in the outputs -- and in the init's range on the rest, A ~ U(0.5, 8)."""
  hv, e = cfg.gdn_num_value_heads, cfg.emb_dim
  ks = iter(jax.random.split(jax.random.key(seed), 8))
  normal = lambda shape, fan_in: jax.random.normal(next(ks), shape, jnp.float32) * fan_in**-0.5
  mild = jax.random.uniform(next(ks), (hv // 2,), jnp.float32, 1e-3, 0.05)
  strong = jax.random.uniform(next(ks), (hv - hv // 2,), jnp.float32, 0.5, 8.0)
  k = cfg.gdn_conv_kernel_dim
  return {
      "in_proj_qkvz": {"kernel": normal((e, cfg.gdn_qkvz_dim), e)},
      "in_proj_ba": {"kernel": normal((e, 2 * hv), e)},
      "conv1d": {"kernel": normal((k, 1, cfg.gdn_conv_dim), k)},
      "A_log": jnp.log(jnp.concatenate([mild, strong])),
      "dt_bias": 0.5 * jax.random.normal(next(ks), (hv,), jnp.float32),
      "norm": {"rms_norm": {"scale": 1.0 + 0.1 * jax.random.normal(next(ks), (cfg.gdn_value_head_dim,))}},
      "out_proj": {"kernel": normal((cfg.gdn_value_dim, e), cfg.gdn_value_dim)},
  }


# (cp, ep) of the layer checks over Mesh(1, ep): one CP group a ring (cp == ep) and two (ep / cp = 2)
GDN_LAYOUTS = ((2, 2), (2, 4), (4, 4), (4, 8))


@testing.needs_devices(8, "GDN_LAYOUTS' expert axes of up to 8, and a stage of fsdp 2 x ep 4")
class CPGatedDeltaNet(unittest.TestCase):
  """qwen35.gdn_cp's Gated DeltaNet on context-parallel rows -- R = 2 rows a device, each its rank's chunk of another
  sequence (ds_ep_pipeline.cp_rows), three delta-rule chunks a row -- inside a shard_map over Mesh(1, ep) as the stage
  programs run it, against qwen35.gdn's on the whole sequences: output, input gradient and every weight gradient, fp32,
  both conv impls; its fold and chain against MaxText's kernels/attention/gdn_cp.py and against the whole sequences'
  states; its refusals and its collectives' scopes.  Half the value heads decay mildly (gdn_params), so that the state
  a row hands on reaches the next row's outputs: with the chain cut they are other outputs."""

  def _layout(self, cp, ep, R=2, chunks=3, conv="conv", **cfg_kw):
    cfg = gdn_cfg(conv, **cfg_kw)
    L = chunks * cfg.gdn_chunk_size
    B = R * ep // cp  # sequences: R rows a device of fsdp 1 x ep
    x = jax.random.normal(jax.random.key(1), (B, cp * L, cfg.emb_dim), jnp.float32)
    mesh = Mesh(np.array(jax.devices()[:ep]).reshape(1, ep), ds_ep.FE)
    return cfg, x, mesh

  def _per_device(self, f, w, cp, ep, mesh):
    """(w, x [B, seq, ...]) -> f(w, rows) on every device's rows of cp_rows(x), its outputs' device blocks in device
    order (row d x R + j: device d's j-th)."""
    wspec = jax.tree.map(lambda _: P(), w)
    sm = jax.shard_map(f, mesh=mesh, in_specs=(wspec, P(ds_ep.FE)), out_specs=P(ds_ep.FE), check_vma=False)
    return lambda w, x: sm(w, jax.device_put(dsp.cp_rows(x, cp, ep), NamedSharding(mesh, P(ds_ep.FE))))

  def _on_rows(self, f, w, cp, ep, mesh):
    """(w, x [B, seq, E]) -> f(w, rows) on every device's rows of cp_rows(x), back as whole sequences (cp_unrows)."""
    per_device = self._per_device(f, w, cp, ep, mesh)
    return lambda w, x: dsp.cp_unrows(per_device(w, x), cp, ep)

  def _check(self, cp, ep, conv="conv", cp_collectives="auto", chunks=3, **cfg_kw):
    """-> (errs: {output / leaf: max-rel against the whole sequences}, the output's max-rel with h_in = 0, the CP
    layer's (output, dx, weight gradients)); `chunks` delta-rule chunks a row; `cfg_kw`: gdn_cfg's fields over its
    defaults."""
    cfg, x, mesh = self._layout(cp, ep, chunks=chunks, conv=conv, **cfg_kw)
    w = gdn_params(cfg)
    group = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives=cp_collectives)
    probe = jax.random.normal(jax.random.key(2), x.shape, jnp.float32)
    whole = lambda w, x: q_gdn.gated_delta_net(w, x, None, cfg)
    chunked = self._on_rows(lambda w, rows: q_gdn_cp.gated_delta_net(w, rows, cfg, group), w, cp, ep, mesh)
    want, got = jax.jit(whole)(w, x), jax.jit(chunked)(w, x)
    loss = lambda f: lambda w, x: jnp.sum(f(w, x) * probe)
    gw_want, gx_want = jax.jit(jax.grad(loss(whole), argnums=(0, 1)))(w, x)
    gw_got, gx_got = jax.jit(jax.grad(loss(chunked), argnums=(0, 1)))(w, x)
    errs = {"out": _rel(got, want), "dx": _rel(gx_got, gx_want)}
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(gw_got)[0], jax.tree.leaves(gw_want), strict=True):
      errs["d" + jax.tree_util.keystr(path)] = _rel(a, b)

    def stateless(w, rows):  # the chain cut: every row starts from zero
      (_, b), carry = q_gdn_cp.gdn_pre(w, rows, cfg, group)
      return q_gdn_cp.gdn_post(w, carry, jnp.zeros_like(b), cfg)

    cut = _rel(jax.jit(self._on_rows(stateless, w, cp, ep, mesh))(w, x), want)
    worst = max(errs, key=errs.get)
    print(
        f"GDN cp={cp} ep={ep} {conv} {cp_collectives} {chunks} chunks {cfg_kw or ''}: worst rel err "
        f"{errs[worst]:.2e} ({worst}); h_in = 0: {cut:.2e}"
    )
    return errs, cut, (got, gx_got, gw_got)

  def test_layer_against_whole_sequences(self):
    """Every layout of GDN_LAYOUTS, both conv impls, at three delta-rule chunks a row -- and at eight, where the
    default fold's tree (gdn_cp.fold 'tree') associates the chunks' maps otherwise than the scan in each of its three
    levels (at three it is the scan's association) -- and both fold forms (GDN_CP_FOLDS) at eight on one layout a
    CP group: output, dx and every weight gradient within 2e-5 of the whole sequences' (fp32 rounding of other chunk
    edges and folded products: measured worst 5.1e-6, d dt_bias at cp 2 ep 4 at three chunks, and 6.8e-7 at eight,
    2026-12-09), and with the chain cut (h_in = 0) 1e-2 or more off (measured 0.51 to 1.41)."""
    layouts = itertools.product(GDN_LAYOUTS, GDN_CONV_IMPLS, (3, 8))
    cases = [(cp, ep, conv, chunks, "tree") for (cp, ep), conv, chunks in layouts]
    cases += [(cp, ep, "conv", 8, "scan") for cp, ep in ((2, 4), (4, 4))]
    for cp, ep, conv, chunks, form in cases:
      with self.subTest(cp=cp, ep=ep, conv=conv, chunks=chunks, fold=form):
        errs, cut, _ = self._check(cp, ep, conv, chunks=chunks, gdn_cp_fold=form)
        for k, e in errs.items():
          self.assertLess(e, 2e-5, f"cp={cp} ep={ep} {conv} {chunks} chunks {form} {k}: {e:.3g}")
        self.assertGreater(cut, 1e-2)

  def test_chunk_inverse_solve(self):
    """gdn_chunk_inverse 'solve' reaches the context-parallel layer's factors (gdn_cp.gdn_pre): at delta-rule chunks
    of 32, where the two inverses give the whole sequence's layer other values (asserted), the CP layer under each
    inverse is within 2e-5 of the whole sequences' under the same one -- output, dx and every weight gradient -- and
    its values under 'solve' are not its values under 'block_doubling'.  A CP group a ring and two."""
    for cp, ep in ((4, 4), (2, 4)):
      with self.subTest(cp=cp, ep=ep):
        runs = {}
        for inverse in GDN_CHUNK_INVERSES:
          errs, cut, runs[inverse] = self._check(cp, ep, gdn_chunk_size=32, gdn_chunk_inverse=inverse)
          for k, e in errs.items():
            self.assertLess(e, 2e-5, f"cp={cp} ep={ep} {inverse} {k}: {e:.3g}")
          self.assertGreater(cut, 1e-2)
        same = lambda a, b: all(bool(jnp.array_equal(x, y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))
        self.assertFalse(same(runs["block_doubling"], runs["solve"]), "the CP layer ran one inverse for both")
    cfg = gdn_cfg(gdn_chunk_size=32)
    x = jax.random.normal(jax.random.key(1), (2, 192, cfg.emb_dim), jnp.float32)
    whole = {
        inverse: jax.jit(lambda w, x, c=cfg.replace(gdn_chunk_inverse=inverse): q_gdn.gated_delta_net(w, x, None, c))(
            gdn_params(cfg), x
        )
        for inverse in GDN_CHUNK_INVERSES
    }
    self.assertFalse(bool(jnp.array_equal(*whole.values())), "the inverses give the whole sequence one output")

  def test_xla_halo_is_the_ppermute_halo(self):
    """--cp-collectives xla moves the conv's halo with an all-gather inside the CP group (the chain's hops stay
    collective-permutes): the layer and its gradients bit for bit the 'ppermute' run's, groups and a whole ring."""
    for cp, ep in ((2, 4), (4, 4)):
      with self.subTest(cp=cp, ep=ep):
        a, b = (self._check(cp, ep, cp_collectives=c)[2] for c in ("ppermute", "xla"))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
          self.assertTrue(bool(jnp.array_equal(x, y)))

  def test_chain_is_the_state_at_each_cut(self):
    """chain's h_in on rank r is the state the whole sequence's first r rows leave (gdn_replay's, return_state), every
    layout of GDN_LAYOUTS: zero on rank 0, and on each later rank within 1e-6 (fp32 rounding of the folded products:
    measured worst 2.7e-7, 2026-12-08) of a state 0.1 or more."""
    for cp, ep in GDN_LAYOUTS:
      with self.subTest(cp=cp, ep=ep):
        cfg, x, mesh = self._layout(cp, ep)
        w = gdn_params(cfg)
        group = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives="auto")

        def h_in(w, rows):
          (a, b), _ = q_gdn_cp.gdn_pre(w, rows, cfg, group)
          return q_gdn_cp.chain(a, b, group)

        @jax.jit
        def state_after(w, prefix):  # the whole sequence's state after `prefix`
          q, k, v, g, beta, _ = q_gdn.gdn_inputs(w, prefix, None, cfg)
          xs, meta = q_gdn.gdn_factors(q, k, v, g, beta, cfg.gdn_chunk_size, True, cfg.dtype)
          return q_gdn.gdn_replay(xs, meta, return_state=True)[1]

        got = np.asarray(jax.jit(self._per_device(h_in, w, cp, ep, mesh))(w, x))  # [ep x R, H, Dk, Dv]
        L, R = x.shape[1] // cp, 2
        for d, j in itertools.product(range(ep), range(R)):  # device d: rank d % cp of group d // cp
          r, seq = d % cp, (d // cp) * R + j
          if r == 0:
            self.assertEqual(float(np.abs(got[d * R + j]).max()), 0.0)
          else:
            want = state_after(w, x[seq : seq + 1, : r * L])[0]
            self.assertGreater(float(jnp.abs(want).max()), 0.1)
            self.assertLess(_rel(got[d * R + j], want), 1e-6, f"device {d} row {j}")

  def test_fold_is_the_scan_from_any_state(self):
    """fold's (A, B) applied to any state S0, A S0 + B, is the state the rule's scan leaves from S0 (gdn_replay) -- and
    B alone the scan's from zero -- within 1e-6 (fp32 rounding of the folded products: measured 1.9e-7, 2026-12-08),
    at three chunks a row and at one, either form (GDN_CP_FOLDS); A applied on the right of the state is another map
    (0.6 off and more)."""
    cfg = gdn_cfg()
    w = gdn_params(cfg)
    for n, form in itertools.product((3, 1), GDN_CP_FOLDS):
      with self.subTest(chunks=n, form=form):
        x = jax.random.normal(jax.random.key(3), (2, n * cfg.gdn_chunk_size, cfg.emb_dim), jnp.float32)
        q, k, v, g, beta, _ = q_gdn.gdn_inputs(w, x, None, cfg)
        xs, meta = q_gdn.gdn_factors(q, k, v, g, beta, cfg.gdn_chunk_size, True, cfg.dtype)
        s0 = jax.random.normal(jax.random.key(4), (2, cfg.gdn_num_value_heads, 16, 16), jnp.float32)
        a, b = jax.jit(lambda xs: q_gdn_cp.fold(xs, meta, form))(xs)
        self.assertEqual((a.shape, b.shape), ((2, 4, 16, 16), (2, 4, 16, 16)))
        scan = jax.jit(lambda xs, s: q_gdn.gdn_replay(xs, meta, s, return_state=True)[1])
        want = scan(xs, s0)
        self.assertLess(_rel(jnp.matmul(a, s0, precision=lax.Precision.HIGHEST) + b, want), 1e-6)
        self.assertLess(_rel(b, scan(xs, jnp.zeros_like(s0))), 1e-6)
        self.assertGreater(_rel(jnp.matmul(s0, a, precision=lax.Precision.HIGHEST) + b, want), 1e-2)

  def test_fold_keeps_only_its_inputs_for_the_backward(self):
    """One jax.checkpoint around the whole fold, either form (the scan's body checkpoint inside it): what jax.vjp
    keeps for the backward is the fold's four inputs and nothing else -- not the N running (A, B) carries a body
    checkpoint alone keeps (MaxText's compose_local: [N, B, H, Dk, Dk] and [N, B, H, Dk, Dv] here), nor the tree's
    chunk maps and levels -- eager and under jit."""
    cfg = gdn_cfg()
    w = gdn_params(cfg)
    x = jax.random.normal(jax.random.key(3), (2, 4 * cfg.gdn_chunk_size, cfg.emb_dim), jnp.float32)
    q, k, v, g, beta, _ = q_gdn.gdn_inputs(w, x, None, cfg)
    xs, meta = q_gdn.gdn_factors(q, k, v, g, beta, cfg.gdn_chunk_size, True, cfg.dtype)
    args = (xs[0], xs[1], xs[3], xs[4])  # w, u, k_c, g_cum: what the fold reads
    for form in GDN_CP_FOLDS:
      fold = lambda w_, u_, k_, g_, form=form: q_gdn_cp.fold((w_, u_, None, k_, g_), meta, form)
      for f in (fold, jax.jit(fold)):
        with self.subTest(form=form, jit=f is not fold):
          _, vjp = jax.vjp(f, *args)
          kept = sorted(tuple(leaf.shape) for leaf in jax.tree.leaves(vjp))
          self.assertEqual(kept, sorted(tuple(a.shape) for a in args))

  def test_tree_fold_is_the_scan_fold(self):
    """fold's 'tree' form (adjacent pairs composed level by level) against its 'scan' form (one chunk a step), fp32:
    at 1 chunk bit for bit (no composition: the same chunk map, the scan's (I, 0) start taken exactly); at 2 to 8 --
    odd counts, whose last map passes up a level as it is, among them -- (A, B) and their gradients within 1e-6 of the
    scan's (the same maps, their products associated otherwise: measured worst 3.8e-7, 2026-12-09), and at 4 chunks
    and more not bit for bit (the tree's association, not the scan's, ran); the chunks in reverse order give another
    map (1e-2 off and more), so the order the tree keeps is checked."""
    cfg = gdn_cfg()
    w = gdn_params(cfg)
    worst = 0.0
    for n in (1, 2, 3, 4, 5, 7, 8):
      with self.subTest(chunks=n):
        x = jax.random.normal(jax.random.key(6), (2, n * cfg.gdn_chunk_size, cfg.emb_dim), jnp.float32)
        q, k, v, g, beta, _ = q_gdn.gdn_inputs(w, x, None, cfg)
        xs, meta = q_gdn.gdn_factors(q, k, v, g, beta, cfg.gdn_chunk_size, True, cfg.dtype)
        args = (xs[0], xs[1], xs[3], xs[4])  # w, u, k_c, g_cum: what the fold reads
        probe = jax.random.normal(jax.random.key(7), (2, 2) + (cfg.gdn_num_value_heads, 16, 16), jnp.float32)

        def run(form, args=args, meta=meta, probe=probe):
          f = lambda w_, u_, k_, g_: q_gdn_cp.fold((w_, u_, None, k_, g_), meta, form)  # noqa: E731
          loss = lambda *a: jnp.sum(jnp.stack(f(*a)) * probe)  # noqa: E731
          return jax.jit(f)(*args), jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(*args)

        tree, scan = run("tree"), run("scan")
        if n == 1:
          for a, b in zip(jax.tree.leaves(tree), jax.tree.leaves(scan), strict=True):
            self.assertTrue(bool(jnp.array_equal(a, b)))
          continue
        names = ("A", "B", "dw", "du", "dk", "dg")
        errs = {name: _rel(a, b) for name, a, b in zip(names, jax.tree.leaves(tree), jax.tree.leaves(scan), strict=True)}
        worst = max(worst, *errs.values())
        for name, e in errs.items():
          self.assertLess(e, 1e-6, f"{n} chunks, {name}: {e:.3g}")
        if n >= 4:
          same = all(bool(jnp.array_equal(a, b)) for a, b in zip(tree[0], scan[0]))
          self.assertFalse(same, f"{n} chunks: the tree form ran the scan's association")
        backwards = jax.jit(lambda *a: q_gdn_cp.fold((a[0], a[1], None, a[2], a[3]), meta, "tree"))(
            *(t[::-1] for t in args)
        )
        self.assertGreater(_rel(backwards[0], scan[0][0]), 1e-2)
    print(f"fold tree vs scan, 2-8 chunks: worst max rel {worst:.2e}")

  def test_fold_form_reaches_the_layer(self):
    """Qwen35Config.gdn_cp_fold reaches the layer's fold (gdn_cp.gdn_pre, inside a stage-like shard_map): under
    'scan' the layer traces two lax.scans, the fold's and the replay's (gdn_replay), under 'tree' the replay's alone
    (the tree's levels are no loop); the segment up to the chain, gdn_pre, one and none."""
    for form, want in (("scan", (1, 2)), ("tree", (0, 1))):
      with self.subTest(form=form):
        cfg = gdn_cfg(gdn_cp_fold=form)
        w = gdn_params(cfg)
        group = types.SimpleNamespace(cp=2, ep=2, cp_collectives="auto")
        mesh = Mesh(np.array(jax.devices()[:2]).reshape(1, 2), ds_ep.FE)
        rows = jnp.zeros((4, 3 * cfg.gdn_chunk_size, cfg.emb_dim), jnp.float32)
        wspec = jax.tree.map(lambda _: P(), w)
        got = []
        for f in (
            lambda w, x: q_gdn_cp.gdn_pre(w, x, cfg, group)[0],
            lambda w, x: q_gdn_cp.gated_delta_net(w, x, cfg, group),
        ):
          sm = jax.shard_map(f, mesh=mesh, in_specs=(wspec, P(ds_ep.FE)), out_specs=P(ds_ep.FE), check_vma=False)
          got.append(sum(e.primitive.name == "scan" for e in _all_eqns(jax.make_jaxpr(sm)(w, rows).jaxpr)))
        self.assertEqual(tuple(got), want)

  def test_fold_and_chain_against_maxtext(self):
    """fold's 'scan' form is MaxText's gdn_cp.compose_local and compose its compose, bit for bit (fp32 factors and bf16
    ones, the rule's own over three chunks), and its 'tree' form, the default, is compose_local within 1e-6 over
    eight chunks: the same maps, their products in another association (measured 4.5e-7 on A in fp32, 3.0e-7 in
    bf16, 2026-12-09); and where a CP group is the whole 'expert' axis (cp == ep, the axis MaxText composes over),
    chain's h_in is incoming_state's within 1e-6: the same maps, their products in another association (MaxText
    composes the A's, the chain applies each to a state) -- measured bitwise at cp 2, 6.8e-8 at cp 4."""
    from maxtext.kernels.attention import gdn_cp as mt  # pylint: disable=import-outside-toplevel

    for dt in (jnp.float32, jnp.bfloat16):
      with self.subTest(dtype=jnp.dtype(dt).name):
        cfg = gdn_cfg(dtype=dt)
        w = gdn_params(cfg)
        x = jax.random.normal(jax.random.key(5), (2, 3 * cfg.gdn_chunk_size, cfg.emb_dim), jnp.float32).astype(dt)
        q, k, v, g, beta, _ = q_gdn.gdn_inputs(w, x, None, cfg)
        xs, meta = q_gdn.gdn_factors(q, k, v, g, beta, cfg.gdn_chunk_size, True, dt)
        self.assertEqual(meta.rep, 2)
        got = jax.jit(lambda xs: q_gdn_cp.fold(xs, meta, "scan"))(xs)
        want = jax.jit(lambda w_, u_, k_, g_: mt.compose_local(w_, u_, jnp.repeat(k_, 2, axis=2), g_))(
            xs[0], xs[1], xs[3], xs[4]
        )
        for name, a, b in zip("AB", got, want, strict=True):
          self.assertTrue(bool(jnp.array_equal(a, b)), f"{name}: max rel {_rel(a, b):.2e}")
        # the tree at eight chunks, where each of its three levels associates the maps otherwise than the scan (at
        # three its association is the scan's)
        x8 = jax.random.normal(jax.random.key(8), (2, 8 * cfg.gdn_chunk_size, cfg.emb_dim), jnp.float32).astype(dt)
        q8, k8, v8, g8, beta8, _ = q_gdn.gdn_inputs(w, x8, None, cfg)
        xs8, meta8 = q_gdn.gdn_factors(q8, k8, v8, g8, beta8, cfg.gdn_chunk_size, True, dt)
        tree = jax.jit(lambda xs: q_gdn_cp.fold(xs, meta8, "tree"))(xs8)
        want8 = jax.jit(lambda w_, u_, k_, g_: mt.compose_local(w_, u_, jnp.repeat(k_, 2, axis=2), g_))(
            xs8[0], xs8[1], xs8[3], xs8[4]
        )
        for name, a, b in zip("AB", tree, want8, strict=True):
          print(f"fold tree vs compose_local, 8 chunks, {jnp.dtype(dt).name} {name}: max rel {_rel(a, b):.2e}")
          self.assertLess(_rel(a, b), 1e-6, name)
        right = jax.jit(lambda xs: q_gdn_cp.fold(xs, meta, "scan"))(tuple(t[::-1] for t in xs))
        for a, b in zip(jax.jit(q_gdn_cp.compose)(got, right), jax.jit(mt.compose)(got, right), strict=True):
          self.assertTrue(bool(jnp.array_equal(a, b)))
    for cp in (2, 4):
      with self.subTest(cp=cp, ep=cp):
        cfg, x, mesh = self._layout(cp, cp)
        w = gdn_params(cfg)
        group = types.SimpleNamespace(cp=cp, ep=cp, cp_collectives="auto")

        def both(w, rows):
          (a, b), _ = q_gdn_cp.gdn_pre(w, rows, cfg, group)
          return q_gdn_cp.chain(a, b, group), mt.incoming_state(a, b, jnp.zeros_like(b), "expert")[0]

        ours, theirs = jax.jit(self._per_device(both, w, cp, cp, mesh))(w, x)
        self.assertGreater(float(jnp.abs(theirs).max()), 0.1)
        self.assertLess(_rel(ours, theirs), 1e-6)

  def test_qwen_mixer_part_runs_it(self):
    """The pipeline's Qwen3.5-family layer up to its experts, ds_ep.qwen_mixer_part, runs this layer on a Gated
    DeltaNet layer at cp > 1, over its stage config's CP groups: (h, hn) and the gradients on the rows of a stage of
    fsdp 2 x ep 4 -- two CP groups an 'fsdp' row at cp 2, one at cp 4, R = 2 -- within 2e-5 of the cp = 1 layer's on
    the whole sequences (measured worst 1.4e-6, 2026-12-08)."""
    fsdp, ep = 2, 4
    mesh = Mesh(np.array(jax.devices()[: fsdp * ep]).reshape(fsdp, ep), ds_ep.FE)
    cfg = gdn_cfg(num_query_heads=8, num_kv_heads=4)  # kv heads a multiple of cp 4, which the stage config wants
    e = cfg.emb_dim
    ks = jax.random.split(jax.random.key(6), 2)
    w = {
        "input_layernorm": {"scale": 0.1 * jax.random.normal(ks[0], (e,), jnp.float32)},
        "post_attention_layernorm": {"scale": 0.1 * jax.random.normal(ks[1], (e,), jnp.float32)},
        "gdn": gdn_params(cfg),
    }
    stage = lambda cp: ds_ep.StageConfig(
        model=cfg,
        fsdp=fsdp,
        ep=ep,
        cp=cp,
        wi_tiling=(128,) * 9,
        wo_tiling=(128,) * 9,
        gmm_impl="ragged_dot",
        use_ragged_sort=False,
        fsdp_collectives="xla",
    )
    wspec = jax.tree.map(lambda _: P(), w)
    for cp in (2, 4):
      with self.subTest(cp=cp):
        n_dev, L = fsdp * ep, 3 * cfg.gdn_chunk_size
        x = jax.random.normal(jax.random.key(7), (2 * n_dev // cp, cp * L, e), jnp.float32)
        probes = jax.random.normal(jax.random.key(8), (2,) + x.shape, jnp.float32)
        scfg = stage(cp)
        sm = jax.shard_map(
            lambda w, rows: ds_ep.qwen_mixer_part(w, rows, scfg),
            mesh=mesh,
            in_specs=(wspec, P(ds_ep.FE)),
            out_specs=P(ds_ep.FE),
            check_vma=False,
        )

        def chunked(w, x, cp=cp, sm=sm):
          h, hn = sm(w, jax.device_put(dsp.cp_rows(x, cp, n_dev), NamedSharding(mesh, P(ds_ep.FE))))
          return dsp.cp_unrows(h, cp, n_dev), dsp.cp_unrows(hn, cp, n_dev)

        whole = lambda w, x: ds_ep.qwen_mixer_part(w, x, stage(1))
        loss = lambda f: lambda w, x: sum(jnp.sum(o * p) for o, p in zip(f(w, x), probes))
        got = jax.jit(chunked)(w, x) + jax.jit(jax.grad(loss(chunked), argnums=(0, 1)))(w, x)
        want = jax.jit(whole)(w, x) + jax.jit(jax.grad(loss(whole), argnums=(0, 1)))(w, x)
        flat_got, flat_want = jax.tree_util.tree_flatten_with_path(got)[0], jax.tree.leaves(want)
        for (path, a), b in zip(flat_got, flat_want, strict=True):
          self.assertLess(_rel(a, b), 2e-5, jax.tree_util.keystr(path))

  def test_refusals(self):
    """By message, as the layer traces inside a stage's shard_map (where it would run): the Triton scan and packed
    documents (segment ids) -- `unsupported`, which the stage config reads too -- and rows shorter than the conv's
    halo; fold of packed factors.  The same settings trace there where they are taken (gdn_conv_impl
    'shift', rows of 3 tokens)."""
    group = types.SimpleNamespace(cp=2, ep=2, cp_collectives="auto")
    mesh = Mesh(np.array(jax.devices()[:2]).reshape(1, 2), ds_ep.FE)
    w = gdn_params(gdn_cfg())
    wspec = jax.tree.map(lambda _: P(), w)

    def trace(cfg, rows, seg=None):  # rows, seg: [2 devices x 2 rows, L, ...]
      f = lambda w, x, s: q_gdn_cp.gdn_pre(w, x, cfg, group, segment_ids=s)[0]
      sm = jax.shard_map(f, mesh=mesh, in_specs=(wspec, P(ds_ep.FE), P(ds_ep.FE)), out_specs=P(ds_ep.FE), check_vma=False)
      return jax.make_jaxpr(sm)(w, jnp.zeros(rows + (32,), jnp.float32), seg)

    for cfg, seg, msg in (
        (gdn_cfg(gdn_scan_impl="triton"), None, "gdn_scan_impl='triton': its Triton kernels start the recurrent state"),
        (gdn_cfg(), jnp.ones((4, 16), jnp.int32), "packed documents \\(segment ids\\)"),
    ):
      with (
          self.subTest(msg=msg),
          self.assertRaisesRegex(ValueError, f"^context parallelism \\(cp=2\\) and the Gated DeltaNet: {msg}"),
      ):
        trace(cfg, (4, 16), seg)
    self.assertIsNone(q_gdn_cp.unsupported(gdn_cfg(gdn_conv_impl="shift")))
    with self.assertRaisesRegex(ValueError, "rows of 2 tokens: a row's conv reads the K - 1 = 3 tokens before"):
      trace(gdn_cfg(), (4, 2))
    trace(gdn_cfg(gdn_conv_impl="shift"), (4, 16))
    trace(gdn_cfg(), (4, 3))
    cfg = gdn_cfg()
    x = jnp.zeros((2, 16, 32), jnp.float32)
    args = q_gdn.gdn_inputs(gdn_params(cfg), x, None, cfg)[:5]
    xs, meta = q_gdn.gdn_factors(*args, 8, True, jnp.float32, segment_ids=jnp.ones((2, 16), jnp.int32))
    with self.assertRaisesRegex(ValueError, "fold: packed documents"):
      q_gdn_cp.fold(xs, meta)

  def test_collectives_and_scopes(self):
    """What one layer exchanges, forward: the halo -- one collective-permute of the K - 1 tokens a row, rank q to
    q + 1 in every group (an all-gather inside the group under 'xla') -- under cp_gdn_halo, and cp - 1 hops of one
    state a row, one pair a group each, under cp_gdn_state; each with its tag beneath; nothing else."""
    cp, ep = 4, 8
    cfg, x, mesh = self._layout(cp, ep)
    w = gdn_params(cfg)
    rows = dsp.cp_rows(x, cp, ep)
    for impl in ("ppermute", "xla"):
      with self.subTest(cp_collectives=impl):
        group = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives=impl)
        sm = jax.shard_map(
            lambda w, r: q_gdn_cp.gated_delta_net(w, r, cfg, group, tag="mb1"),
            mesh=mesh,
            in_specs=(jax.tree.map(lambda _: P(), w), P(ds_ep.FE)),
            out_specs=P(ds_ep.FE),
            check_vma=False,
        )
        eqns = [
            e
            for e in _all_eqns(jax.make_jaxpr(sm)(w, rows).jaxpr)
            if e.primitive.name in ("ppermute", "all_to_all", "all_gather", "psum", "psum_scatter")
        ]
        names = [(e.primitive.name, str(e.source_info.name_stack)) for e in eqns]
        halo = ("ppermute" if impl == "ppermute" else "all_gather", "cp_gdn_halo/mb1")
        self.assertEqual(names, [halo] + [("ppermute", "cp_gdn_state/mb1")] * (cp - 1), names)
        self.assertEqual(eqns[0].invars[0].aval.shape, (2, cfg.gdn_conv_kernel_dim - 1, cfg.gdn_conv_dim))
        if impl == "ppermute":
          self.assertEqual([tuple(p) for p in eqns[0].params["perm"]], cp_group.shift_pairs(cp, ep, 1))
        for k, e in enumerate(eqns[1:], 1):
          self.assertEqual([tuple(p) for p in e.params["perm"]], cp_group.hop_pairs(cp, ep, k))
          self.assertEqual(e.invars[0].aval.shape, (2, cfg.gdn_num_value_heads, 16, 16))


def attn_cfg_qwen(kernel="reference", **kw):
  """A Qwen3.5-family config for the gated attention under context parallelism, fp32: 8 query heads and 4 kv heads of
  32 (GQA 2:1, each a multiple of cp 4), Qwen3.8's partial RoPE on 8 of the 32 features, splash blocks of 128."""
  return gdn_cfg(
      **{
          "emb_dim": 64,
          "num_query_heads": 8,
          "num_kv_heads": 4,
          "use_mrope": False,
          "attention_kernel": kernel,
          "sa_block_q": 128,
          "sa_block_kv": 128,
          "sa_block_kv_compute": 128,
          "max_target_length": 1024,
          **kw,
      }
  )


def attn_params(cfg, seed=0):
  """One gated attention layer's weights: the projections ~ N(0, 1 / fan_in), the zero-centred norms' scales 0.1 N(0,
  1) (off the init's 0, which applies 1)."""
  shapes = ds_ep.qwen_layer_shapes(cfg)["attn"]
  ks = iter(jax.random.split(jax.random.key(seed), len(shapes)))
  out = {}
  for name, leaf in shapes.items():
    k, shape = next(iter(leaf.items()))
    scale = 0.1 if k == "scale" else shape[0] ** -0.5
    out[name] = {k: scale * jax.random.normal(next(ks), shape, jnp.float32)}
  return out


@testing.needs_devices(8, "GDN_LAYOUTS' expert axes of up to 8, and a stage of fsdp 2 x ep 4")
class CPGatedAttention(unittest.TestCase):
  """qwen35.attention_cp's gated attention on context-parallel rows -- R = 2 rows a device, each its rank's chunk of
  another sequence (ds_ep_pipeline.cp_rows), its tokens at their positions in the sequence (chunk r's, r L + 0 .. L -
  1) -- inside a shard_map over Mesh(1, ep) as the stage programs run it, against qwen35.attention's on the whole
  sequences: output, input gradient and every weight gradient, fp32, under ulysses and kv_gather, on the reference
  kernel and the splash ones; 'xla' against 'ppermute'; its collectives, their scopes and the kernel's operands; its
  refusals."""

  def _check(self, cp, ep, scheme, kernel="reference", L=32, cp_collectives="auto", offset=True):
    """-> ({output / leaf: max-rel against the whole sequences}, (output, dx, weight gradients)).  `offset` False puts
    every row's tokens at positions 0 .. L - 1, as if each chunk began its sequence."""
    cfg = attn_cfg_qwen(kernel)
    R, seq = 2, cp * L
    B = R * ep // cp  # sequences: R rows a device of fsdp 1 x ep
    w = attn_params(cfg)
    x = jax.random.normal(jax.random.key(1), (B, seq, cfg.emb_dim), jnp.float32)
    probe = jax.random.normal(jax.random.key(2), x.shape, jnp.float32)
    group = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives=cp_collectives)
    mesh = Mesh(np.array(jax.devices()[:ep]).reshape(1, ep), ds_ep.FE)
    wspec = jax.tree.map(lambda _: P(), w)

    def whole(w, x):
      pos = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (B, seq))
      return q_attention.gated_attention(w, x, pos, jnp.ones((B, seq), jnp.int32), cfg)

    if kernel != "reference":  # a Pallas kernel runs on device-local arrays (interpret mode here): in a shard_map
      one = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ds_ep.FE)
      whole = jax.shard_map(whole, mesh=one, in_specs=(wspec, P()), out_specs=P(), check_vma=False)

    def local(w, rows):  # this device's rows [R, L, E]
      first = cp_group.rank(group) * L if offset else 0
      pos = jnp.broadcast_to(first + jnp.arange(L, dtype=jnp.int32), rows.shape[:2])
      return q_attention_cp.gated_attention(w, rows, pos, cfg, group, scheme=scheme)

    sm = jax.shard_map(local, mesh=mesh, in_specs=(wspec, P(ds_ep.FE)), out_specs=P(ds_ep.FE), check_vma=False)

    def chunked(w, x):
      return dsp.cp_unrows(sm(w, jax.device_put(dsp.cp_rows(x, cp, ep), NamedSharding(mesh, P(ds_ep.FE)))), cp, ep)

    want, got = jax.jit(whole)(w, x), jax.jit(chunked)(w, x)
    loss = lambda f: lambda w, x: jnp.sum(f(w, x) * probe)
    gw_want, gx_want = jax.jit(jax.grad(loss(whole), argnums=(0, 1)))(w, x)
    gw_got, gx_got = jax.jit(jax.grad(loss(chunked), argnums=(0, 1)))(w, x)
    errs = {"out": _rel(got, want), "dx": _rel(gx_got, gx_want)}
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(gw_got)[0], jax.tree.leaves(gw_want), strict=True):
      errs["d" + jax.tree_util.keystr(path)] = _rel(a, b)
    worst = max(errs, key=errs.get)
    print(
        f"attention cp={cp} ep={ep} {scheme} {kernel} {cp_collectives}{'' if offset else ' no offset'}: worst "
        f"rel err {errs[worst]:.2e} ({worst})"
    )
    return errs, (got, gx_got, gw_got)

  def test_layer_against_whole_sequences(self):
    """Every layout of GDN_LAYOUTS (one CP group a ring, and two), both schemes, the reference kernel: output, dx and
    every weight gradient within 2e-5 of the whole sequences' (fp32 roundings, the weight gradients summed over the
    tokens in another order: measured worst 9.4e-7, d value kernel, kv_gather at cp 4 ep 4, 2026-12-08); with every
    row at positions 0 .. L - 1 instead of its chunk's, 1e-2 or more off (measured 0.40).  Qwen3.8's partial RoPE (in
    fp32 the text mRoPE is the same rotation, bit for bit, here)."""
    for (cp, ep), scheme in itertools.product(GDN_LAYOUTS, q_attention_cp.SCHEMES):
      with self.subTest(cp=cp, ep=ep, scheme=scheme):
        errs, _ = self._check(cp, ep, scheme)
        for k, e in errs.items():
          self.assertLess(e, 2e-5, f"cp={cp} ep={ep} {scheme} {k}: {e:.3g}")
    for scheme in q_attention_cp.SCHEMES:
      with self.subTest(scheme=scheme, offset=False):
        self.assertGreater(self._check(4, 4, scheme, offset=False)[0]["out"], 1e-2)

  def test_splash_kernels(self):
    """tokamax's splash (the pipeline's default) and jax's, interpret mode off TPU, rows of 128 -- a whole block,
    which the splash backward with key segment ids (kv_gather's) takes -- on one CP group a ring and on two (tokamax),
    both schemes: within 2e-5 of the whole sequences' on the same kernel."""
    cases = [("splash", 2, 2), ("splash", 4, 4)] + [("tokamax_splash", cp, ep) for cp, ep in ((2, 2), (2, 4), (4, 4))]
    for (kernel, cp, ep), scheme in itertools.product(cases, q_attention_cp.SCHEMES):
      with self.subTest(kernel=kernel, cp=cp, ep=ep, scheme=scheme):
        if kernel == "tokamax_splash" and not HAVE_TOKAMAX:
          self.skipTest("needs tokamax")
        errs, _ = self._check(cp, ep, scheme, kernel=kernel, L=128)
        for k, e in errs.items():
          self.assertLess(e, 2e-5, f"{kernel} cp={cp} ep={ep} {scheme} {k}: {e:.3g}")

  def test_xla_is_the_ppermute(self):
    """--cp-collectives xla (ulysses: one all_to_all a way; kv_gather: an all_gather a shift) bit for bit the
    'ppermute' run, output and every gradient, groups and a whole ring: both move data alone, their transposes too."""
    for (cp, ep), scheme in itertools.product(((2, 4), (4, 4)), q_attention_cp.SCHEMES):
      with self.subTest(cp=cp, ep=ep, scheme=scheme):
        a, b = (self._check(cp, ep, scheme, cp_collectives=c)[1] for c in ("ppermute", "xla"))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
          self.assertTrue(bool(jnp.array_equal(x, y)))

  def test_collectives_scopes_and_the_kernels_operands(self):
    """What one layer exchanges, forward, at cp 4 / ep 8: ulysses the query, key and value as ONE payload, [R, L, H +
    2 Hkv, D] packed rank block by rank block, under cp_ulysses_qkv and the output [R, cp L, H / cp, D] back under
    cp_ulysses_out (cp - 1 collective-permutes of a rank's block each, or one all_to_all); kv_gather cp - 1 shifts of
    [k | v] under cp_kv_gather; each with its tag beneath; nothing else.  The kernel runs on what the scheme says:
    ulysses a rank's H / cp query and Hkv / cp kv heads over the whole sequences, all-one segment ids of length seq, a
    config of the rank's head counts; kv_gather the rows' H query heads against cp L keys and values at offset
    (cp - 1) L."""
    cp, ep, L, R = 4, 8, 32, 2
    cfg = attn_cfg_qwen()
    H, Hkv, D = cfg.num_query_heads, cfg.num_kv_heads, cfg.head_dim
    w = attn_params(cfg)
    rows = jnp.zeros((ep * R, L, cfg.emb_dim), jnp.float32)
    mesh = Mesh(np.array(jax.devices()[:ep]).reshape(1, ep), ds_ep.FE)
    seen = []
    real = q_attention_cp._ops.attention

    def spy(q, k, v, seg, config, kv_segment_ids=None, offset=0):
      seen.append(
          (q.shape, k.shape, v.shape, None if seg is None else seg.shape, config.num_query_heads, config.num_kv_heads)
          + (None if kv_segment_ids is None else kv_segment_ids.shape, offset)
      )
      return real(q, k, v, seg, config, kv_segment_ids, offset)

    for impl, scheme in itertools.product(("ppermute", "xla"), q_attention_cp.SCHEMES):
      with self.subTest(cp_collectives=impl, scheme=scheme):
        group = types.SimpleNamespace(cp=cp, ep=ep, cp_collectives=impl)
        sm = jax.shard_map(
            lambda w, r: q_attention_cp.gated_attention(
                w, r, jnp.zeros(r.shape[:2], jnp.int32), cfg, group, scheme=scheme, tag="mb1"
            ),
            mesh=mesh,
            in_specs=(jax.tree.map(lambda _: P(), w), P(ds_ep.FE)),
            out_specs=P(ds_ep.FE),
            check_vma=False,
        )
        seen.clear()
        with mock.patch.object(q_attention_cp._ops, "attention", spy):
          jaxpr = jax.make_jaxpr(sm)(w, rows)
        eqns = [e for e in _all_eqns(jaxpr.jaxpr) if e.primitive.name in ("ppermute", "all_to_all", "all_gather")]
        got = [(e.primitive.name, str(e.source_info.name_stack), e.invars[0].aval.shape) for e in eqns]
        if scheme == "ulysses":
          qkv, out = (R, L, H + 2 * Hkv, D), (R, cp * L, H // cp, D)
          if impl == "ppermute":  # each rotation sends a block, 1 / cp of the payload
            want = [("ppermute", "cp_ulysses_qkv/mb1", (R, L, (H + 2 * Hkv) // cp, D))] * (cp - 1)
            want += [("ppermute", "cp_ulysses_out/mb1", (R, L, H // cp, D))] * (cp - 1)
          else:
            want = [("all_to_all", "cp_ulysses_qkv/mb1", qkv), ("all_to_all", "cp_ulysses_out/mb1", out)]
          kernel = ((R, cp * L, H // cp, D), (R, cp * L, Hkv // cp, D), (R, cp * L, Hkv // cp, D), (R, cp * L))
          self.assertEqual(seen, [kernel + (H // cp, Hkv // cp, None, 0)])
        else:
          name = "ppermute" if impl == "ppermute" else "all_gather"
          want = [(name, "cp_kv_gather/mb1", (R, L, 2 * Hkv, D))] * (cp - 1)
          kernel = ((R, L, H, D), (R, cp * L, Hkv, D), (R, cp * L, Hkv, D), None, H, Hkv, (R, cp * L), (cp - 1) * L)
          self.assertEqual(seen, [kernel])
          if impl == "ppermute":
            self.assertEqual(
                [[tuple(p) for p in e.params["perm"]] for e in eqns],
                [cp_group.shift_pairs(cp, ep, j) for j in range(cp - 1, 0, -1)],
            )
        self.assertEqual(got, want)

  def test_profiler_tools_know_the_scopes(self):
    """Every scope the context-parallel layers name their CP group's collectives under -- the Gated DeltaNet's halo
    and state chain, the gated attention's Ulysses exchanges and kv gather -- is one of xprof_utils.SCOPES
    (`xprof_utils scopes` reports its wait)."""
    scopes = (
        q_gdn_cp.HALO_SCOPE,
        q_gdn_cp.STATE_SCOPE,
        q_attention_cp.QKV_SCOPE,
        q_attention_cp.OUT_SCOPE,
        q_attention_cp.KV_SCOPE,
    )
    self.assertEqual(len(set(scopes)), 5)
    for sc in scopes:
      with self.subTest(scope=sc):
        self.assertIn(sc, xprof.SCOPES)

  def test_refusals(self):
    """By message, as the layer traces inside a stage's shard_map (where it would run): num_kv_heads not a multiple of
    cp, either scheme; the cuDNN kernel; a scheme of neither name.  The same settings trace where they are taken
    (num_kv_heads 4 at cp 4, num_kv_heads 2 at cp 2)."""
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(1, 4), ds_ep.FE)

    def trace(cfg, cp, scheme="ulysses"):
      group = types.SimpleNamespace(cp=cp, ep=4, cp_collectives="auto")
      w = attn_params(cfg)
      f = lambda w, x: q_attention_cp.gated_attention(w, x, jnp.zeros(x.shape[:2], jnp.int32), cfg, group, scheme=scheme)
      sm = jax.shard_map(
          f, mesh=mesh, in_specs=(jax.tree.map(lambda _: P(), w), P(ds_ep.FE)), out_specs=P(ds_ep.FE), check_vma=False
      )
      return jax.make_jaxpr(sm)(w, jnp.zeros((8, 32, cfg.emb_dim), jnp.float32))

    two_kv = attn_cfg_qwen(num_query_heads=4, num_kv_heads=2)
    for cfg, scheme, msg in (
        (two_kv, "ulysses", "num_kv_heads=2 is not a multiple of cp=4: Ulysses' exchange hands each rank"),
        (two_kv, "kv_gather", "num_kv_heads=2 is not a multiple of cp=4"),
        (attn_cfg_qwen("cudnn"), "ulysses", "attention_kernel 'cudnn': cuDNN's fused attention takes no query offset"),
    ):
      with (
          self.subTest(msg=msg, scheme=scheme),
          self.assertRaisesRegex(ValueError, f"^context parallelism \\(cp=4\\) and the gated attention: {msg}"),
      ):
        trace(cfg, 4, scheme)
    with self.assertRaisesRegex(ValueError, "scheme must be one of \\('ulysses', 'kv_gather'\\), got 'ring'"):
      trace(attn_cfg_qwen(), 4, "ring")
    self.assertIsNone(q_attention_cp.unsupported(two_kv, 2))
    trace(attn_cfg_qwen(), 4)
    trace(two_kv, 2, "kv_gather")

  def test_qwen_mixer_part_runs_it(self):
    """The pipeline's Qwen3.5-family layer up to its experts, ds_ep.qwen_mixer_part, runs this layer on a gated
    attention layer at cp > 1, at its rows' tokens' positions in their sequences (cp_chunk x S + 0 .. S - 1), under
    its stage config's scheme (cp_attn) and CP groups: (h, hn) and the gradients on the rows of a stage of fsdp 2 x
    ep 4 -- two CP groups an 'fsdp' row at cp 2, one at cp 4, R = 2 -- within 2e-5 of the cp = 1 layer's on the whole
    sequences, both schemes."""
    fsdp, ep, L = 2, 4, 32
    mesh = Mesh(np.array(jax.devices()[: fsdp * ep]).reshape(fsdp, ep), ds_ep.FE)
    cfg = attn_cfg_qwen()
    e = cfg.emb_dim
    ks = jax.random.split(jax.random.key(6), 2)
    w = {
        "input_layernorm": {"scale": 0.1 * jax.random.normal(ks[0], (e,), jnp.float32)},
        "post_attention_layernorm": {"scale": 0.1 * jax.random.normal(ks[1], (e,), jnp.float32)},
        "attn": attn_params(cfg),
    }
    stage = lambda cp, scheme=None: ds_ep.StageConfig(
        model=cfg,
        fsdp=fsdp,
        ep=ep,
        cp=cp,
        cp_attn=scheme,
        wi_tiling=(128,) * 9,
        wo_tiling=(128,) * 9,
        gmm_impl="ragged_dot",
        use_ragged_sort=False,
        fsdp_collectives="xla",
    )
    wspec = jax.tree.map(lambda _: P(), w)
    n_dev = fsdp * ep
    whole = lambda w, x: ds_ep.qwen_mixer_part(w, x, stage(1))
    for cp, scheme in itertools.product((2, 4), q_attention_cp.SCHEMES):
      with self.subTest(cp=cp, scheme=scheme):
        x = jax.random.normal(jax.random.key(7), (2 * n_dev // cp, cp * L, e), jnp.float32)
        probes = jax.random.normal(jax.random.key(8), (2,) + x.shape, jnp.float32)
        scfg = stage(cp, scheme)
        sm = jax.shard_map(
            lambda w, rows, scfg=scfg: ds_ep.qwen_mixer_part(w, rows, scfg),
            mesh=mesh,
            in_specs=(wspec, P(ds_ep.FE)),
            out_specs=P(ds_ep.FE),
            check_vma=False,
        )

        def chunked(w, x, cp=cp, sm=sm):
          h, hn = sm(w, jax.device_put(dsp.cp_rows(x, cp, n_dev), NamedSharding(mesh, P(ds_ep.FE))))
          return dsp.cp_unrows(h, cp, n_dev), dsp.cp_unrows(hn, cp, n_dev)

        loss = lambda f: lambda w, x: sum(jnp.sum(o * p) for o, p in zip(f(w, x), probes))
        got = jax.jit(chunked)(w, x) + jax.jit(jax.grad(loss(chunked), argnums=(0, 1)))(w, x)
        want = jax.jit(whole)(w, x) + jax.jit(jax.grad(loss(whole), argnums=(0, 1)))(w, x)
        flat_got, flat_want = jax.tree_util.tree_flatten_with_path(got)[0], jax.tree.leaves(want)
        worst = max((_rel(a, b), jax.tree_util.keystr(path)) for (path, a), b in zip(flat_got, flat_want, strict=True))
        print(f"qwen_mixer_part attention cp={cp} {scheme}: worst rel err {worst[0]:.2e} ({worst[1]})")
        self.assertLess(worst[0], 2e-5, worst[1])


def _pipeline_grads(p, params, wc0, toks, tgts, overlap):
  """(loss, grads per chunk in chunk order) of one pass of `p` on host tokens."""
  batch = p.put_batch(toks, tgts)
  if overlap:
    grads, _, lacc = p.loss_and_grads_overlap(params, wc0, batch)
  else:
    gaccs, lacc = p.loss_and_grads(params, batch)
    grads = [p.stages[s].reduce(gaccs[s])[0] for s in range(p.S)]
  return float(jnp.sum(lacc)), [grads[ch.stage][p.slot[ch.index]] for ch in p.chunks]


@testing.needs_devices(
    8, "context-parallel rows, one a stage device: written for two stages of fsdp 2 x ep 2 (cp 4: ep 4)"
)
class CPPipeline(unittest.TestCase):
  """A pipeline of cp-chunked microbatches against one of whole sequences on the same tokens and weights (top-k
  routing: random routing draws over the EP group's tokens, which context parallelism lays out differently): the
  loss and every gradient leaf, fp32, ragged_dot experts and the argsort dispatch (no MaxText kernel)."""

  def _check(self, cp, fsdp, ep, gbs, kernel, overlap, rows_a_device=1, **kw):
    from tests.unit.mpmd_test.ds_ep_test import tiny_xla

    seq = 256
    scfg = tiny_xla(
        layers=4, fsdp=fsdp, ep=ep, random_routing=False, fsdp_collectives="xla" if max(fsdp, ep) > 2 else "ppermute"
    )
    scfg = dataclasses.replace(scfg, model=scfg.model.replace(attention_kernel=kernel))
    per_stage = fsdp * ep
    # init_by_chunk: chunk c's weights whatever the placement, so the reference may take the default schedule
    # (a named schedule may want more microbatches than the whole-sequence pipeline, at 1/cp of them, has)
    mk = lambda c, m, **k: dsp.Pipeline(
        scfg,
        n_stages=2,
        chunks_per_stage=2,
        n_micro=m,
        global_batch=gbs,
        seq=seq,
        overlap=overlap,
        cp=c,
        init_by_chunk=True,
        **k,
    )
    p = mk(cp, gbs * cp // (per_stage * rows_a_device), **kw)  # rows_a_device rows a stage device
    q = mk(1, gbs // per_stage)  # whole sequences: fewer microbatches
    self.assertEqual((p.rows, p.row_len, q.rows, q.row_len), (per_stage * rows_a_device, seq // cp, per_stage, seq))
    params, _, wc0 = p.init(jax.random.key(1))
    params_q, _, wc0_q = q.init(jax.random.key(1))
    for a, b in zip(jax.tree.leaves(p.chunk_trees(params)), jax.tree.leaves(q.chunk_trees(params_q))):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    rng = np.random.default_rng(0)
    toks = rng.integers(0, scfg.model.vocab_size, size=(gbs, seq), dtype=np.int32)
    tgts = np.roll(toks, -1, axis=1)
    loss, g = _pipeline_grads(p, params, wc0, toks, tgts, overlap)
    loss_q, g_q = _pipeline_grads(q, params_q, wc0_q, toks, tgts, overlap)
    worst, at = 0.0, ""
    for c, (a, b) in enumerate(zip(g, g_q)):
      for (path, x), y in zip(jax.tree_util.tree_flatten_with_path(a)[0], jax.tree.leaves(b), strict=True):
        e = _rel(x, y)
        if e > worst:
          worst, at = e, f"chunk {c} {jax.tree_util.keystr(path)}"
    print(
        f"cp={cp} (M={p.M}) vs whole sequences (M={q.M}), {kernel}, overlap={overlap}: loss {loss:.7f} vs "
        f"{loss_q:.7f}, worst grad rel err {worst:.2e} at {at}"
    )
    self.assertLess(abs(loss - loss_q) / abs(loss_q), 1e-5)
    self.assertLess(worst, 1e-4, at)
    return p

  @pytest.mark.scheduled_only
  def test_cp2(self):
    kernel = "tokamax_splash" if HAVE_TOKAMAX else "reference"
    for overlap in (False, True):
      with self.subTest(overlap=overlap):
        p = self._check(2, fsdp=2, ep=2, gbs=8, kernel=kernel, overlap=overlap)
        self.assertEqual(p.M, 4)

  @pytest.mark.scheduled_only
  def test_cp4(self):
    for overlap in (False, True):
      with self.subTest(overlap=overlap):
        p = self._check(4, fsdp=1, ep=4, gbs=4, kernel="reference", overlap=overlap)
        self.assertEqual(p.M, 4)

  @pytest.mark.scheduled_only
  def test_cp2_two_rows_a_device(self):
    """Two rows a stage device (R = 2): each device its rank's chunk of two sequences (ds_ep_pipeline.cp_rows), on
    one CP group a ring (fsdp 2 x ep 2: a group an 'fsdp' row) and on two (fsdp 1 x ep 4)."""
    kernel = "tokamax_splash" if HAVE_TOKAMAX else "reference"
    for fsdp, ep in ((2, 2), (1, 4)):
      with self.subTest(fsdp=fsdp, ep=ep):
        p = self._check(2, fsdp=fsdp, ep=ep, gbs=8, kernel=kernel, overlap=True, rows_a_device=2)
        self.assertEqual((p.M, p.rows // (fsdp * ep)), (2, 2))
        gc.collect()

  @pytest.mark.scheduled_only
  def test_cp4_two_rows_a_device(self):
    """Two rows a stage device at cp 4 (fsdp 1 x ep 4, a CP group the ring)."""
    p = self._check(4, fsdp=1, ep=4, gbs=8, kernel="reference", overlap=True, rows_a_device=2)
    self.assertEqual((p.M, p.rows // 4), (4, 2))

  @pytest.mark.scheduled_only
  def test_cp2_pairs_and_stash(self):
    """cp through interleaved 1F1B's F&B pairs, and through the V placement with the stash schedule's programs."""
    kernel = "tokamax_splash" if HAVE_TOKAMAX else "reference"
    self._check(2, fsdp=2, ep=2, gbs=8, kernel=kernel, overlap=True, schedule="interleaved", pair_stages="all")
    self._check(
        2,
        fsdp=2,
        ep=2,
        gbs=8,
        kernel=kernel,
        overlap=True,
        placement="v",
        schedule="stash",
        stash="lite",
        stash_budget_gib=1.0,
    )

  @pytest.mark.scheduled_only
  def test_cp2_v_placement_dualpipev_and_stash(self):
    """cp through the V placement with DualPipeV -- its F&B pairs, A3&B0 among them -- and with DualPipeV's 'lite'
    stash sets on its fixed order (some inside pairs)."""
    kernel = "tokamax_splash" if HAVE_TOKAMAX else "reference"
    p = self._check(2, fsdp=2, ep=2, gbs=8, kernel=kernel, overlap=True, placement="v", schedule="dualpipev")
    self.assertEqual((p.M, len(p.fuse)), (4, 5))
    p = self._check(
        2,
        fsdp=2,
        ep=2,
        gbs=8,
        kernel=kernel,
        overlap=True,
        placement="v",
        schedule="dualpipev",
        stash="lite",
        stash_budget_gib=1.0,
    )
    self.assertTrue(p.fuse and p.modes)

  @pytest.mark.scheduled_only
  def test_cp2_pipeline_matches_monolithic_cp2(self):
    """compare_with_reference -- one monolithic shard_map running the same cp=2 layers -- holds at cp=2: the
    pipeline's order, boundary copies and overlap plan with context-parallel rows.  A consistency check, not one
    of CP: a bug in cp_kv_context, cp_chunk or the positions is on both sides and cancels.  CPAttention and
    test_cp2 / test_cp4, against whole sequences, check CP itself."""
    from tests.unit.mpmd_test.ds_ep_test import compare_with_reference, tiny_xla

    p = dsp.Pipeline(
        tiny_xla(layers=4), n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256, overlap=True, cp=2
    )
    compare_with_reference(self, p, True, loss_tol=1e-5, grad_tol=1e-4, sq_tol=1e-4)

  @pytest.mark.scheduled_only
  def test_cp2_explicit_vs_auto(self):
    """shard_mode explicit against auto at cp=2 under V placement (M=4
    microbatches of one row a device), lax FSDP collectives,
    the gather embedding and top-k routing: every gradient leaf, the stage
    sumsqs and the loss, and the step after them, bit for bit -- the embedding
    table's too: either mode's backward scatter-adds the tokens' rows into the
    accumulator itself (ds_ep.embed_grad), a row hit by several tokens one
    token at a time.  (Autodiff's zero table with the rows scattered in, added
    to the accumulator, had XLA fold the add into the scatter under explicit
    alone, whose accumulator has no leading partial axis: a few of the table's
    elements a float32 ulp apart.)"""
    from tests.unit.mpmd_test.ds_ep_test import assert_same_run, explicit, mode_run, tiny_xla

    sc = tiny_xla(layers=4, random_routing=False, fsdp_collectives="xla", iota_embed=False, remat_fused_last=True)
    runs = [
        mode_run(
            dsp.Pipeline(
                scfg,
                n_stages=2,
                chunks_per_stage=2,
                n_micro=4,
                global_batch=8,
                seq=256,
                cp=2,
                placement="v",
                init_by_chunk=True,
            ),
            2,
            4,
            steps=1,
        )
        for scfg in (sc, explicit(sc))
    ]
    assert_same_run(self, runs[1], runs[0], "cp2 V")
    print(
        f'cp=2 V: explicit vs auto, all {len(runs[0]["grads"])} gradient leaves bitwise; loss ' f'{runs[0]["loss"]:.7f}'
    )

  def test_build_keeps_a_cp_override(self):
    """build puts --cp in its StageConfig, so a cp passed to build as a StageConfig override stays (Pipeline's
    own cp keyword overrides scfg.cp only when given); and that keyword re-validates the config without
    repeating the padded-tiling warning the config gave (review F29, F36)."""
    from tests.unit.mpmd_test.ds_ep_test import TINY_ARGS, tiny_xla

    ap = dsp.make_parser()
    a = ap.parse_args(TINY_ARGS + ["--gbs", "2"])  # a sequence a microbatch: cp=2 is a row a device
    self.assertEqual(a.cp, 1)
    self.assertEqual(dsp.build(a, cp=2).cp, 2)
    self.assertEqual(dsp.build(ap.parse_args(TINY_ARGS + ["--gbs", "2", "--cp", "2"])).scfg.cp, 2)
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      padded = dataclasses.replace(tiny_xla(layers=4), gmm_impl="megablox", wi_tiling=(512, 1024, 512) * 3)
      self.assertEqual(sum(ds_ep.TILING_WARNING in str(x.message) for x in w), 1)  # tk 1024 > emb 256
      p = dsp.Pipeline(padded, n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256, cp=2, schedule="1f1b")
    self.assertEqual(p.scfg.cp, 2)
    self.assertEqual(sum(ds_ep.TILING_WARNING in str(x.message) for x in w), 1)

  def test_rows_and_checks(self):
    """A microbatch's rows: R = cp x mbs / (fsdp x ep) a stage device, one (a plain reshape) or more (device d's
    row j chunk d % cp of sequence (d // cp) x R + j); refused where R is no whole number, where seq does not cut
    into cp chunks, and where cp does not divide ep."""
    from tests.unit.mpmd_test.ds_ep_test import tiny_xla

    scfg = tiny_xla(layers=4)  # fsdp 2 x ep 2
    mk = lambda **kw: dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=2, **{"global_batch": 8, "seq": 256, **kw})
    p = mk(n_micro=4, cp=2)
    self.assertEqual((p.cp, p.scfg.cp, p.mbs, p.rows, p.row_len), (2, 2, 2, 4, 128))
    a = np.arange(2 * 256).reshape(2, 256)
    np.testing.assert_array_equal(p.cp_rows(a), a.reshape(4, 128))
    self.assertIn("cp=2: 4 rows of 128", p.summary())
    p = mk(n_micro=2, cp=2)  # 4 sequences a microbatch: 8 rows, 2 a device
    self.assertEqual((p.mbs, p.rows, p.row_len), (4, 8, 128))
    a = np.arange(4 * 256).reshape(4, 256)
    rows = p.cp_rows(a)
    for d, j in itertools.product(range(4), range(2)):  # device d = 2 f + e: group d // 2, rank d % 2
      np.testing.assert_array_equal(rows[2 * d + j], a[2 * (d // 2) + j, (d % 2) * 128 : (d % 2 + 1) * 128])
    self.assertIn("cp=2: 8 rows of 128", p.summary())
    with self.assertRaisesRegex(ValueError, "a microbatch of 1 sequences is 2 rows; .* a microbatch of a multiple of 2"):
      mk(n_micro=8, cp=2)
    with self.assertRaisesRegex(ValueError, "cp=2 does not split seq=255 into whole chunks"):
      mk(n_micro=4, cp=2, seq=255)
    with self.assertRaisesRegex(ValueError, "dividing ep=2"):
      mk(n_micro=8, cp=4)


class CPConfig(unittest.TestCase):

  def test_checks(self):
    cfg = attn_cfg("reference")
    base = dict(
        model=cfg,
        fsdp=1,
        ep=4,
        wi_tiling=(128,) * 9,
        wo_tiling=(128,) * 9,
        gmm_impl="ragged_dot",
        fsdp_collectives="xla",
        use_ragged_sort=False,
    )
    for cp in (1, 2, 4):
      self.assertEqual(ds_ep.StageConfig(**base, cp=cp).cp, cp)
    for cp in (3, 8, 0):
      with self.subTest(cp=cp), self.assertRaisesRegex(ValueError, "cp"):
        ds_ep.StageConfig(**base, cp=cp)
    with self.assertRaisesRegex(ValueError, "dividing ep=2"):
      ds_ep.StageConfig(**dict(base, ep=2), cp=4)

  @testing.needs_devices(4)
  def test_cp_collectives(self):
    """StageConfig.cp_collectives: 'auto' by default, which runs 'ppermute' (cp_group.resolve); 'ppermute' and 'xla'
    taken, anything else refused; DeepSeek-V3 at cp > 1 refuses 'xla' -- its MLA gathers kv latents with
    collective-permutes of its own -- and takes it at cp 1, where it is moot.  --cp-collectives reaches the stage
    config through build, and a run's recorded config names the implementation it resolved to (resolved_config)."""
    from tests.unit.mpmd_test.ds_ep_test import TINY_ARGS

    base = dict(
        model=attn_cfg("reference"),
        fsdp=1,
        ep=4,
        wi_tiling=(128,) * 9,
        wo_tiling=(128,) * 9,
        gmm_impl="ragged_dot",
        fsdp_collectives="xla",
        use_ragged_sort=False,
    )
    self.assertEqual(ds_ep.StageConfig(**base).cp_collectives, "auto")
    for cp, c in ((2, "auto"), (4, "ppermute"), (1, "xla")):
      self.assertEqual(ds_ep.StageConfig(**base, cp=cp, cp_collectives=c).cp_collectives, c)
    with self.assertRaisesRegex(ValueError, "cp_collectives must be one of \\('auto', 'ppermute', 'xla'\\)"):
      ds_ep.StageConfig(**base, cp_collectives="nccl")
    with self.assertRaisesRegex(ValueError, "cp_collectives 'xla' \\(cp=2\\): DeepSeek-V3's MLA gathers"):
      ds_ep.StageConfig(**base, cp=2, cp_collectives="xla")
    ap = dsp.make_parser()
    args = TINY_ARGS + ["--gbs", "2", "--cp", "2"]  # a sequence a microbatch: a row a device
    self.assertEqual(ap.parse_args(args).cp_collectives, "auto")
    for flag, want in ((), "auto"), (("--cp-collectives", "ppermute"), "ppermute"):
      a = ap.parse_args(args + list(flag))
      p = dsp.build(a)
      self.assertEqual(p.scfg.cp_collectives, want)
      dsp.resolved_config(a, p)
      self.assertEqual(a.cp_collectives, "ppermute")
    with self.assertRaisesRegex(ValueError, "cp_collectives 'xla' \\(cp=2\\)"):
      dsp.build(ap.parse_args(args + ["--cp-collectives", "xla"]))

  @testing.needs_devices(4)
  def test_cp_attn(self):
    """StageConfig.cp_attn: None by default, which a Qwen3.5-family config at cp > 1 resolves to 'ulysses' (and leaves
    None at cp 1, where it is moot); 'kv_gather' taken; any other value refused; DeepSeek-V3 refuses any, at cp 1 and
    2 -- its MLA gathers its own kv latents.  --cp-attn reaches the stage config through build, and a run's recorded
    config names the scheme that ran (resolved_config), None on DeepSeek-V3."""
    from tests.unit.mpmd_test.ds_ep_qwen_test import Q_TINY_ARGS
    from tests.unit.mpmd_test.ds_ep_test import TINY_ARGS

    qwen = dict(
        model=attn_cfg_qwen(),
        fsdp=1,
        ep=4,
        wi_tiling=(128,) * 9,
        wo_tiling=(128,) * 9,
        gmm_impl="ragged_dot",
        fsdp_collectives="xla",
        use_ragged_sort=False,
    )
    self.assertIsNone(ds_ep.StageConfig(**qwen).cp_attn)
    for cp, given, want in ((2, None, "ulysses"), (4, None, "ulysses"), (2, "kv_gather", "kv_gather"), (1, None, None)):
      self.assertEqual(ds_ep.StageConfig(**qwen, cp=cp, cp_attn=given).cp_attn, want)
    with self.assertRaisesRegex(ValueError, "cp_attn must be one of \\('ulysses', 'kv_gather'\\) \\(or None\\)"):
      ds_ep.StageConfig(**qwen, cp=2, cp_attn="ring")
    deepseek = dict(qwen, model=attn_cfg("reference"))
    self.assertIsNone(ds_ep.StageConfig(**deepseek, cp=2).cp_attn)
    for cp in (1, 2):
      with self.subTest(cp=cp), self.assertRaisesRegex(ValueError, "cp_attn 'ulysses': how a Qwen3.5-family model's"):
        ds_ep.StageConfig(**deepseek, cp=cp, cp_attn="ulysses")
    ap = dsp.make_parser()
    args = list(Q_TINY_ARGS) + ["--cp", "2"]  # fsdp 1 x ep 2
    for flag, want in (([], "ulysses"), (["--cp-attn", "kv_gather"], "kv_gather")):
      with self.subTest(flag=flag), mock.patch.object(dsp, "Pipeline", side_effect=lambda scfg, **kw: scfg):
        a = ap.parse_args(args + flag)
        self.assertEqual(dsp.build(a).cp_attn, want)
        dsp.resolved_config(a, types.SimpleNamespace(placement=None, schedule=None, fsdp_scope=None, scfg=dsp.build(a)))
        self.assertEqual(a.cp_attn, want)
    a = ap.parse_args(TINY_ARGS + ["--gbs", "2", "--cp", "2"])
    self.assertIsNone(a.cp_attn)
    p = dsp.build(a)
    dsp.resolved_config(a, p)
    self.assertIsNone(a.cp_attn)
    with self.assertRaisesRegex(ValueError, "cp_attn 'kv_gather': how a Qwen3.5-family model's"):
      dsp.build(ap.parse_args(TINY_ARGS + ["--gbs", "2", "--cp", "2", "--cp-attn", "kv_gather"]))


if __name__ == "__main__":
  unittest.main()
