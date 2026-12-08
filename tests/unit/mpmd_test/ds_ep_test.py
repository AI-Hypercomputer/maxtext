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

"""CPU check of the FSDP x EP x PP MPMD pipeline against a monolithic reference.

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
        python3 -m pytest tests/unit/mpmd_test/ds_ep_test.py -q

(XLA_FLAGS="--xla_force_host_platform_device_count=8 --xla_cpu_experimental_ynn_fusion_type=" runs the
classes that need 8 devices too, and the checks XLA:CPU's YNNPACK fusions break: testing.needs_ynn_off.)

The reference is `jax.grad` of ONE shard_map on ONE stage's mesh that runs
every layer for every microbatch, taking the fp32 storage weights and doing
the bf16 cast + all-gather inside -- so its reduce-scatter comes from AD's
transpose of `all_gather`, not from `ds_ep._scatter_leaf`, and its gradient
accumulation across microbatches is AD's, not the pipeline's donated buffers.
Kernels (megablox, ragged sort, tokamax splash) run in interpret / fallback
mode, but they are the same kernels on both sides.

Besides the classes on MaxText's kernels: the configuration / schedule /
plan checks, the pure-JAX `ragged_dot` experts, tokamax splash against the
reference attention, and `PipelineXlaKernels` -- the whole pipeline against
the reference with `gmm_impl='ragged_dot'` and the argsort dispatch (XLA's
ops, no MaxText kernel).  Of one chunk's programs against each other: the
stash and composed programs (StashAndCompose) and the zero-bubble
schedules' split backward, I and W, against the backward it is cut from
(SplitBackward), bit for bit.  The tests of ten seconds or more, and
`PipelineVsReference` and `StashAndCompose` (the pipeline on MaxText's
kernels), are marked scheduled_only (of `PipelineXlaKernels` the fp32 check
against the reference and the layer-split and cost checks run on every PR);
`TraceNames`, which takes seconds on MaxText's megablox kernels, is not
marked scheduled_only and runs on every PR.  Those of several minutes each
skip unless MAXTEXT_MPMD_SLOW_TESTS=1, run by hand (testing.slow).  Each
class asks for the devices it needs: two pipeline stages take 4 CPU devices,
as in MaxText's CPU CI (testing.stage_axes: FSDP 1 x EP 2 a stage, FSDP 2 x
EP 2 on 8); the few classes that need 8 say why.
"""
import contextlib
import dataclasses
import functools
import sys
import types
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
import pytest

from maxtext.experimental.mpmd.jax.deepseek import attention
from maxtext.experimental.mpmd.jax.deepseek.config import DeepSeekConfig
from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import testing

TILE = (128,) * 9
ROOT = testing.import_root()  # the children's working directory

try:  # tiny()'s attention kernel, as in the benchmark
  import tokamax  # noqa: F401

  HAVE_TOKAMAX = True
except Exception:  # pragma: no cover
  HAVE_TOKAMAX = False


def setUpModule():
  testing.require_cpu()


def tiny(layers=4, **kw):
  cfg = DeepSeekConfig(
      vocab_size=512,
      emb_dim=256,
      num_decoder_layers=layers,
      first_num_dense_layers=0,
      num_query_heads=2,
      num_kv_heads=2,
      q_lora_rank=128,
      kv_lora_rank=128,
      mlp_dim=256,
      moe_mlp_dim=256,
      num_experts=8,
      num_experts_per_tok=2,
      shared_experts=1,
      routed_bias=False,
      attention_kernel="tokamax_splash",
      sa_block_q=128,
      sa_block_kv=128,
      sa_block_kv_compute=128,
      max_target_length=256,
  )
  base = dict(model=cfg, wi_tiling=TILE, wo_tiling=TILE, rs_dtype=jnp.float32)
  base.update(kw)
  return ds_ep.StageConfig(**base)


def tiny_xla(layers=4, **kw):
  """tiny() on XLA's ops instead of MaxText's kernels: `ragged_dot` experts and
  the argsort dispatch instead of megablox and the SparseCore ragged sort.  fp32
  compute, so the pipeline and the reference agree to rounding.  Attention is
  tokamax splash, as in the benchmark, where tokamax is installed (else the
  reference attention)."""
  scfg = tiny(layers, **{**XLA_KERNELS, **kw})
  return dataclasses.replace(
      scfg,
      model=scfg.model.replace(dtype=jnp.float32, attention_kernel="tokamax_splash" if HAVE_TOKAMAX else "reference"),
  )


# The kernels of tiny_xla: XLA's ragged dot and the argsort dispatch.
XLA_KERNELS = dict(gmm_impl="ragged_dot", use_ragged_sort=False)


@contextlib.contextmanager
def _sys_modules(entries):
  """Set sys.modules entries for the duration and restore exactly those
  after (patch.dict would also drop every module first imported inside).
  ds_ep caches its megablox import, so drop that cache on both edges."""
  saved = {k: sys.modules[k] for k in entries if k in sys.modules}
  ds_ep._megablox.cache_clear()
  sys.modules.update(entries)
  try:
    yield
  finally:
    for k in entries:
      if k in saved:
        sys.modules[k] = saved[k]
      else:
        sys.modules.pop(k, None)
    ds_ep._megablox.cache_clear()


def _maxtext_stand_ins(modules):
  """`modules` ({name: module}, stand-ins down to a MaxText module) for
  _sys_modules, less what is not MaxText's own (testing.is_maxtext): in MaxText,
  maxtext itself, which holds the package."""
  return {k: v for k, v in modules.items() if testing.is_maxtext(k)}


def _rel(a, b):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


@testing.needs_devices(4)
class TraceNames(unittest.TestCase):
  """What makes the trace readable: named kernels and named FSDP scopes."""

  def test_named_gmm_is_megablox_bit_for_bit(self):
    from maxtext.kernels.megablox import ops as mblx

    E, M, K, N = 4, 512, 256, 128
    ks = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(ks[0], (M, K), jnp.bfloat16)
    w = (jax.random.normal(ks[1], (E, K, N)) * 0.05).astype(jnp.bfloat16)
    gs = jnp.array([100, 0, 250, 162], jnp.int32)
    ct = jax.random.normal(ks[2], (M, N), jnp.bfloat16)

    def ref(x, w):
      return mblx.gmm(
          x, w, gs, preferred_element_type=jnp.bfloat16, tiling=TILE, group_offset=jnp.int32(0), interpret=True
      )

    def mine(x, w):
      return ds_ep.named_gmm("gmm_wi_0", TILE, True, x, w, gs, jnp.int32(0))

    ya, va = jax.vjp(ref, x, w)
    yb, vb = jax.vjp(mine, x, w)
    np.testing.assert_array_equal(np.asarray(ya), np.asarray(yb))
    for a, b in zip(va(ct), vb(ct)):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  def test_kernel_and_fsdp_scopes_reach_the_lowered_program(self):
    """The names are in the op locations -- the HLO op_name / xplane tf_op.

    As in the pipeline, the gather runs outside AD and the reduce-scatter on
    the finished gradient.  Under AD a transform wraps the next scope, so the
    forward kernel reads `jvp(megablox)/gmm_wo` and the backward ones
    `transpose(jvp(megablox))/gmm_wo_dx`: `megablox` takes the wrapper and the
    kernel's own scope, which names its HLO instruction, stays clean.
    """
    mesh = jax.make_mesh((2, 1), ("fsdp", "expert"), devices=jax.devices()[:2])
    E, M, K, N = 2, 256, 128, 128
    gs = jnp.full((E,), M // E, jnp.int32)

    def body(x, wg):
      return jnp.sum(ds_ep.named_gmm("gmm_wo", TILE, True, x, wg, gs, jnp.int32(0)).astype(jnp.float32))

    def step(x, w):
      wg = ds_ep._gather_leaf(w, P(None, "fsdp"), P(None, None), jnp.bfloat16, "ppermute")
      loss, (dx, dwg) = jax.value_and_grad(body, argnums=(0, 1))(x, wg)
      g = ds_ep._scatter_leaf(dwg[None], P(None, "fsdp"), P(None, None), jnp.float32, "ppermute")
      return loss, dx, g

    f = jax.jit(
        jax.shard_map(
            step, mesh=mesh, in_specs=(P(), P(None, "fsdp")), out_specs=(P(), P(), P(None, "fsdp")), check_vma=False
        )
    )
    x = jax.device_put(jnp.ones((M, K), jnp.bfloat16), NamedSharding(mesh, P()))
    w = jax.device_put(jnp.ones((E, K, N), jnp.float32), NamedSharding(mesh, P(None, "fsdp")))
    txt = f.lower(x, w).as_text(debug_info=True)
    for name in (
        '"fsdp_all_gather/ppermute',
        '"fsdp_reduce_scatter/ppermute',
        '"jvp(megablox)/gmm_wo/',
        '"transpose(jvp(megablox))/gmm_wo_dx/',
        '"transpose(jvp(megablox))/gmm_wo_dw/',
    ):
      self.assertIn(name, txt)
    self.assertNotIn("(gmm_wo", txt)


class Kernels(unittest.TestCase):
  """The pure-JAX expert matmuls, and how the megablox ones are reached."""

  def test_ragged_dot_gmm_matches_dense(self):
    """named_gmm(impl='ragged_dot') against a per-row dense product: rows of
    this shard's groups [off, off + E_local) use their group's weight, and
    every other row (other shards' groups, the padding past sum(gs)) is zero
    -- forward, dx and dW, with the offset traced as in the pipeline."""
    E, El, M, K, N = 8, 4, 64, 16, 8
    gs = np.array([5, 0, 9, 7, 3, 11, 0, 6], np.int32)  # 41 rows, 23 of padding
    gid = np.concatenate([np.repeat(np.arange(E), gs), np.full(M - gs.sum(), -1)])
    ks = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(ks[0], (M, K), jnp.float32)
    w = jax.random.normal(ks[1], (El, K, N), jnp.float32)
    ct = jax.random.normal(ks[2], (M, N), jnp.float32)

    @jax.jit
    def mine(x, w, off, ct):
      y, vjp = jax.vjp(
          lambda x, w: ds_ep.named_gmm("gmm_wi_0", TILE, True, x, w, jnp.asarray(gs), off, impl="ragged_dot"), x, w
      )
      return y, vjp(ct)

    for off in (0, 2, 4):
      local = (gid >= off) & (gid < off + El)

      def ref(x, w, off=off, local=local):
        y = jnp.einsum("mk,mkn->mn", x, w[np.clip(gid - off, 0, El - 1)], precision=lax.Precision.HIGHEST)
        return jnp.where(local[:, None], y, 0)

      ya, ga = mine(x, w, jnp.int32(off), ct)
      yb, vb = jax.vjp(ref, x, w)
      with self.subTest(off=off):
        self.assertFalse(np.any(np.asarray(ya)[~local]))
        self.assertLess(_rel(ya, yb), 1e-5)
        for a, b in zip(ga, vb(ct)):
          self.assertLess(_rel(a, b), 1e-5)
    with self.assertRaises(ValueError):
      ds_ep.named_gmm("gmm_wi_0", TILE, True, x, w, jnp.asarray(gs), jnp.int32(0), impl="tokamax")

  def test_gmm_acc(self):
    """named_gmm(acc=True) hands its rhs on, and a second grouped matmul of
    the same weight run on it adds its dW into this call's inside the dW
    kernel (megablox: tgmm's existing_out, interpreted here; ragged_dot: in
    fp32 before the rounding): the pair's gradients are two plain calls'
    (fp32: to rounding), with no add_any over the weight where those have
    one."""
    G, K, N, M = 4, 128, 256, 512
    ks = jax.random.split(jax.random.key(1), 5)
    w = jax.random.normal(ks[0], (G, K, N), jnp.float32) * 0.1
    x0, x1 = (jax.random.normal(k, (M, K), jnp.float32) for k in ks[1:3])
    c0, c1 = (jax.random.normal(k, (M, N), jnp.float32) for k in ks[3:5])
    gs0, gs1 = jnp.array([100, 200, 0, 212], jnp.int32), jnp.array([50, 0, 300, 162], jnp.int32)
    for impl in ("ragged_dot", "megablox"):

      def loss(w, x0, x1, acc, impl=impl):
        def gmm(name, lhs, rhs, gs, acc=False):
          return ds_ep.named_gmm(name, TILE, True, lhs, rhs, gs, jnp.int32(0), impl=impl, acc=acc)

        y0, wp = gmm("a", x0, w, gs0, acc=True) if acc else (gmm("a", x0, w, gs0), w)
        y1 = gmm("b", x1, wp, gs1)
        return jnp.sum(y0 * c0) + jnp.sum(y1 * c1)

      with self.subTest(impl=impl):
        acc, plain = (jax.grad(loss, argnums=(0, 1, 2))(w, x0, x1, a) for a in (True, False))
        for a, b in zip(acc, plain):
          self.assertLess(_rel(a, b), 1e-6)
        adds = [
            _eqn_out_shapes(jax.make_jaxpr(jax.grad(lambda w, a=a: loss(w, x0, x1, a)))(w), "add_any")
            for a in (True, False)
        ]
        self.assertEqual([s.count(w.shape) for s in adds], [0, 1])

  def test_gmm_stacked(self):
    """named_gmm(stacked=(w, l)) reads block l of the stacked weight `w` in
    place of its slice `rhs` -- megablox, interpreted: the output, dlhs (on
    every row of this shard's groups) and dW bit for bit the slice's, with and
    without acc, for the truncated ring buffer (`gs` this shard's groups only)
    and for global group sizes at a shard offset.  ragged_dot reads the slice
    either way.  Megablox at a middle layer with acc and at the last without:
    test_gmm_stacked_every_layer runs every (layer, acc) on scheduled runs."""
    self._gmm_stacked(megablox_layers=((1, True), (2, False)))

  @pytest.mark.scheduled_only
  def test_gmm_stacked_every_layer(self):
    """test_gmm_stacked at every (layer, acc) for megablox too (~18 s on CI's
    CPU runners); test_gmm_stacked is its PR-time cover."""
    self._gmm_stacked(megablox_layers=((0, False), (1, True), (2, False), (2, True)))

  def _gmm_stacked(self, megablox_layers):
    L, G, K, N, M = 3, 4, 128, 256, 512
    ks = jax.random.split(jax.random.key(2), 3)
    ws = jax.random.normal(ks[0], (L, G, K, N), jnp.float32) * 0.1
    x = jax.random.normal(ks[1], (M, K), jnp.float32)
    c = jax.random.normal(ks[2], (M, N), jnp.float32)
    cases = (
        ("truncated", jnp.array([100, 200, 0, 150], jnp.int32), 0),
        ("global, offset 4", jnp.array([30, 20, 10, 0, 100, 0, 120, 90, 50, 40, 0, 0], jnp.int32), 4),
    )

    @functools.partial(jax.jit, static_argnames=("impl", "layer", "acc"))
    def side(ws, wl, x, c, gs, off, hi, impl, layer, acc):
      """The loss and its gradients in (wl, x): named_gmm told to read block `layer` of the stacked weight `ws` (megablox
      does, `wl`, that block's slice, then carrying only the weight gradient) or, with layer None, the slice `wl`."""
      st = None if layer is None else (ws, layer)

      def gmm(nm, lhs, rhs, acc=False):
        return ds_ep.named_gmm(nm, TILE, True, lhs, rhs, gs, off, impl=impl, acc=acc, stacked=st)

      def loss(wl, x):
        if acc:
          y, wp = gmm("a", x, wl, acc=True)
          y = y + gmm("b", x * 0.5, wp)
        else:
          y = gmm("a", x, wl)
        return jnp.sum(jnp.where(jnp.arange(M)[:, None] < hi, y, 0) * c), y

      return jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(wl, x)

    # Eager, each value_and_grad compiled its ops and interpreted kernels one at a time, and compiling was most of the
    # test.  Jitted instead, the arrays traced (the group sizes and offset as the pipeline's are): a program for each
    # (impl, case, layer, acc) read from the stacked weight, and one for each (impl, case, acc) read from the slice,
    # which serves every layer.  Each is lowered here, one at a time, and compiled in a pool while the next lowers (XLA
    # compiles release the GIL; tracing stays in this thread), as dsp.Pipeline.precompile does.
    from concurrent import futures

    every = ((0, False), (1, True), (2, False), (2, True))
    runs = []
    progs = {}
    with futures.ThreadPoolExecutor(4) as pool:
      for impl in ("ragged_dot", "megablox"):
        for name, gs, off in cases:
          ends = np.cumsum(np.asarray(gs))
          lo, hi = int(ends[off] - gs[off]), int(ends[off + G - 1])
          for layer, acc in every if impl == "ragged_dot" else megablox_layers:
            args = (ws, ws[layer], x, c, gs, jnp.int32(off), jnp.int32(hi))
            for read in (layer, None):
              if (impl, name, read, acc) not in progs:
                progs[impl, name, read, acc] = pool.submit(side.lower(*args, impl=impl, layer=read, acc=acc).compile)
            runs.append((impl, name, layer, acc, lo, hi, args))
    for impl, name, layer, acc, lo, hi, args in runs:
      with self.subTest(impl=impl, case=name, layer=layer, acc=acc):
        (_, ya), (gwa, gxa) = progs[impl, name, layer, acc].result()(*args)
        (_, yb), (gwb, gxb) = progs[impl, name, None, acc].result()(*args)
        np.testing.assert_array_equal(np.asarray(ya)[lo:hi], np.asarray(yb)[lo:hi])
        np.testing.assert_array_equal(np.asarray(gxa)[lo:hi], np.asarray(gxb)[lo:hi])
        np.testing.assert_array_equal(np.asarray(gwa), np.asarray(gwb))
    with self.assertRaisesRegex(ValueError, "is not the"):
      ds_ep.named_gmm("a", TILE, True, x, ws[0][:, :64], cases[0][1], jnp.int32(0), impl="ragged_dot", stacked=(ws, 0))

  def test_gmm_keep(self):
    """named_gmm(keep=Recompute(fn, args)), lean residuals': the VJP keeps `args` in the lhs's place and recomputes
    the lhs for the dW kernel -- for ragged_dot and megablox, plain, acc (a second product on the handed-on weight)
    and stacked reads, at a shard's group offset: the output and every gradient bit for bit the plain call's, and no
    lhs-shaped residual left (without keep there is one)."""
    L, G, K, D, N, M, T = 3, 4, 2, 128, 256, 512, 200
    r = np.random.default_rng(4)
    ws = jnp.asarray(0.1 * r.standard_normal((L, G, D, N)), jnp.float32)
    xt = jnp.asarray(r.standard_normal((T, D)), jnp.float32)
    order = jnp.asarray(r.integers(0, T * K, M), jnp.int32)  # each row's (token, choice): fewer tokens than rows
    ct = jnp.asarray(r.standard_normal((M, N)), jnp.float32)
    gs, off = jnp.array([30, 20, 10, 0, 100, 0, 120, 90, 50, 40, 0, 0], jnp.int32), jnp.int32(4)
    rows = functools.partial(ds_ep._argsort_rows, order=order, K=K, pad=0)
    impls = [("ragged_dot", contextlib.nullcontext)]
    impls.append(("megablox", contextlib.nullcontext))

    def loss(xt, w, impl, keep, acc=False, stacked=False):
      def gmm(nm, scale, rhs, acc=False):
        f = lambda xt: rows(xt) * scale
        return ds_ep.named_gmm(
            nm,
            TILE,
            True,
            f(xt),
            rhs,
            gs,
            off,
            impl=impl,
            acc=acc,
            stacked=(ws, 1) if stacked else None,
            keep=ds_ep.Recompute(f, (xt,)) if keep else None,
        )

      if acc:
        y, wp = gmm("a", 1.0, w, acc=True)
        return y + gmm("b", 0.5, wp)
      return gmm("a", 1.0, w)

    for impl, ctx in impls:
      for kw in ({}, dict(acc=True), dict(stacked=True)):
        with self.subTest(impl=impl, **kw), ctx():
          runs = {}
          for keep in (False, True):
            f = functools.partial(loss, impl=impl, keep=keep, **kw)
            y, vjp = jax.vjp(f, xt, ws[1])
            res = jax.eval_shape(lambda *a, f=f: jax.tree_util.tree_leaves(jax.vjp(f, *a)[1]), xt, ws[1])
            runs[keep] = ([y, *vjp(ct)], [tuple(a.shape) for a in res])
          for a, b in zip(runs[True][0], runs[False][0], strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
          self.assertIn((M, D), runs[False][1])
          self.assertNotIn((M, D), runs[True][1])
          self.assertIn((T, D), runs[True][1])

  def test_megablox_signature_check(self):
    """named_gmm calls MaxText's private megablox bodies by keyword and checks
    their signatures first, so a MaxText that renames one fails naming the
    function and keyword rather than deep in a kernel call."""

    def gmm(lhs, rhs, group_sizes, preferred_element_type, tiling, group_offset, transpose_rhs=False, interpret=False):
      pass

    def tgmm(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type,
        tiling,
        group_offset,
        num_actual_groups,
        existing_out=None,
        interpret=False,
    ):
      pass

    def gmm_renamed(
        lhs, rhs, group_sizes, preferred_element_type, tiling, group_start, transpose_rhs=False, interpret=False
    ):
      pass

    def fake(**fns):
      backend = types.ModuleType("maxtext.kernels.megablox.backend")
      backend.__file__ = "<fake>"
      for k, f in fns.items():
        setattr(backend, k, types.SimpleNamespace(__wrapped__=f) if f else (lambda: None))
      pkg = types.ModuleType("maxtext.kernels.megablox")
      pkg.backend = backend
      return _sys_modules(
          _maxtext_stand_ins(
              {
                  "maxtext": types.ModuleType("maxtext"),
                  "maxtext.kernels": types.ModuleType("maxtext.kernels"),
                  "maxtext.kernels.megablox": pkg,
                  "maxtext.kernels.megablox.backend": backend,
              }
          )
      )

    with fake(gmm=gmm, tgmm=tgmm):
      self.assertEqual(ds_ep._megablox(), (gmm, tgmm))
    with fake(gmm=gmm_renamed, tgmm=tgmm), self.assertRaisesRegex(RuntimeError, r"gmm.*\['group_offset'\]"):
      ds_ep._megablox()
    with fake(gmm=gmm, tgmm=None), self.assertRaisesRegex(RuntimeError, "tgmm.*__wrapped__"):
      ds_ep._megablox()


@unittest.skipUnless(HAVE_TOKAMAX, "needs tokamax")
class TokamaxSplashAttention(unittest.TestCase):
  """deepseek.attention's 'tokamax_splash' kernel (the pipeline's and the
  MaxText baseline's; interpret mode off TPU) against reference_attention:
  the output and all three input gradients, with MLA's unequal qk / v head
  dims, over several blocks, with and without segment ids."""

  def test_matches_reference_attention(self):
    """Compile-bound: interpreted, each case's kernel is a program of a couple of hundred XLA kernels.  So the eight
    cases, and the reference once for both sa_use_base2_exp (it reads no config), are one jitted program: one
    compile, about 4.5 s on a CPU, where the eager VJPs (every op its own compile) took 7."""
    b, t, n, dqk, dv = 2, 256, 2, 192, 128

    @jax.jit
    def make_inputs():
      ks = jax.random.split(jax.random.key(0), 4)
      segs = jnp.concatenate([jnp.zeros((b, 100), jnp.int32), jnp.ones((b, t - 100), jnp.int32)], axis=1)
      q = jax.random.normal(ks[0], (b, t, n, dqk)) * 0.3
      k = jax.random.normal(ks[1], (b, t, n, dqk)) * 0.3
      v = jax.random.normal(ks[2], (b, t, n, dv))
      ct = jax.random.normal(ks[3], (b, t, n, dv))
      return segs, {dt: tuple(x.astype(dt) for x in (q, k, v, ct)) for dt in ("float32", "bfloat16")}

    def vjp(f, q, k, v, ct):
      y, pullback = jax.vjp(f, q, k, v)
      return y, pullback(ct)

    @jax.jit
    def cases(inputs, segs):
      kernel, expected = {}, {}
      for dt, x in inputs.items():
        for seg in (None, segs):
          expected[dt, seg is not None] = vjp(lambda q, k, v, seg=seg: attention.reference_attention(q, k, v, seg), *x)
          for base2 in (False, True):
            cfg = DeepSeekConfig(
                attention_kernel="tokamax_splash",
                sa_block_q=128,
                sa_block_kv=128,
                sa_block_kv_compute=128,
                sa_use_base2_exp=base2,
            )
            kernel[base2, dt, seg is not None] = vjp(
                lambda q, k, v, seg=seg, cfg=cfg: attention.attention_op(q, k, v, seg, cfg), *x
            )
      return kernel, expected

    segs, inputs = make_inputs()  # bit for bit the eager inputs
    kernel, expected = cases(inputs, segs)
    for base2 in (False, True):
      with self.subTest(sa_use_base2_exp=base2):
        for dt, tol in (("float32", 1e-5), ("bfloat16", 2e-2)):
          for seg in (False, True):
            (ya, va), (yb, vb) = kernel[base2, dt, seg], expected[dt, seg]
            with self.subTest(dtype=dt, segment_ids=seg):
              self.assertEqual(ya.dtype, yb.dtype)
              self.assertLess(_rel(ya, yb), tol)
              for name, a, c in zip("qkv", va, vb):
                self.assertLess(_rel(a, c), tol, f"d{name}")

  def test_base2_exp_reaches_the_kernel(self):
    """DeepSeekConfig.sa_use_base2_exp is tokamax's SplashConfig.use_base2_exp, on by default as MaxText's (the
    kernels scale a bf16 query by log2(e) rounded to bf16, see config.py); off, the exact softmax."""
    tsk = attention.tokamax_splash_module("splash_attention_kernel")
    seen, real = [], tsk.SplashConfig

    def spy(**kw):
      seen.append(kw["use_base2_exp"])
      return real(**kw)

    q, v = jnp.zeros((1, 128, 1, 192), jnp.float32), jnp.zeros((1, 128, 1, 128), jnp.float32)
    blocks = dict(attention_kernel="tokamax_splash", sa_block_q=128, sa_block_kv=128, sa_block_kv_compute=128)
    with mock.patch.object(tsk, "SplashConfig", spy):
      for cfg in (DeepSeekConfig(**blocks, sa_use_base2_exp=False), DeepSeekConfig(**blocks)):
        attention.tokamax_splash_attention(q, q, v, None, cfg)
    self.assertEqual(seen, [False, True])


def _eqn_out_shapes(jaxpr, prim):
  """The output shape of every `prim` equation in `jaxpr`, its sub-jaxprs'
  included, in order."""
  out = []
  for eqn in getattr(jaxpr, "jaxpr", jaxpr).eqns:
    if eqn.primitive.name == prim:
      out.extend(tuple(v.aval.shape) for v in eqn.outvars)
    for v in eqn.params.values():
      for sub in v if isinstance(v, (tuple, list)) else (v,):
        if hasattr(getattr(sub, "jaxpr", sub), "eqns"):
          out.extend(_eqn_out_shapes(sub, prim))
  return out


if __name__ == "__main__":
  unittest.main()
