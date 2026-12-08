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
against the reference, on the smallest pipeline, and the layer-split and
cost checks run on every PR; a PR-time check cut down from a scheduled one
names it);
`TraceNames`, which takes seconds on MaxText's megablox kernels, is not
marked scheduled_only and runs on every PR.  Those of several minutes each
skip unless MAXTEXT_MPMD_SLOW_TESTS=1, run by hand (testing.slow).  Each
class asks for the devices it needs: two pipeline stages take 4 CPU devices,
as in MaxText's CPU CI (testing.stage_axes: FSDP 1 x EP 2 a stage, FSDP 2 x
EP 2 on 8); the few classes that need 8 say why.
"""

import argparse
import collections
import contextlib
import dataclasses
import functools
import hashlib
import io
import json
import os
import re
import stat
import sys
import tempfile
import types
import unittest
import warnings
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
from maxtext.experimental.mpmd.jax import ds_ep_parity
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import schedule as sched
from maxtext.experimental.mpmd.jax import testing
from maxtext.experimental.mpmd.jax import transfer
from tests.unit.mpmd_test.schedule_test import assert_legal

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


# The batch split on ds_ep.split_layers (StageConfig.batch_split_impl 'native', where Lineage's TPU kernels do
# not run): what the tests of that path pin.
NATIVE_SPLIT = dict(batch_split=True, batch_split_impl="native")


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


# The monolith reference lives in ds_ep_parity (a library module must not import a test module).
reference = ds_ep_parity.monolith_loss_and_grads


def _rel(a, b):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def init_params(p, key, gather=True):
  """`p.init(key)`'s params, and its wc0 if `gather` (else None), without the AdamW state it also builds: a check of
  the gradients alone compiles no zeros programs for it (nor gather_first's, where it reads no wc0)."""
  with mock.patch.object(p, "init_state", lambda params: (params, None, None)):
    params, _, _ = p.init(key)
  return params, [None if w is None else st.gather_first(w) for st, w in zip(p.stages, params)] if gather else None


def compare_with_reference(t, p, overlap, loss_tol=2e-3, grad_tol=3e-2, sq_tol=5e-2, reference_of=None, trees=None):
  """One loss-and-gradients pass of `p` against `reference` (of
  `reference_of`, default `p`): the loss, every gradient leaf and the
  gradient sum of squares, each to a relative tolerance.  On p.init's
  weights (key 1), or on `trees`, chunk-order host weights (host_init) that
  params_from_chunks places without compiling init's programs."""
  if trees is None:
    params, wc0 = init_params(p, jax.random.key(1), gather=overlap)
  else:
    params = p.params_from_chunks(trees)
    wc0 = [None if w is None else st.gather_first(w) for st, w in zip(p.stages, params)] if overlap else None
  batch = p.synthetic_batch(3)
  if overlap:
    grads, sqs, lacc = p.loss_and_grads_overlap(params, wc0, batch)
    red = [(grads[s], sqs[s]) for s in range(p.S)]
  else:
    gaccs, lacc = p.loss_and_grads(params, batch)
    red = [p.stages[s].reduce(gaccs[s]) for s in range(p.S)]
  loss = float(jnp.sum(lacc))
  ref_loss, ref_grads = reference(reference_of or p, params, batch)
  ref_grads = jax.tree.map(np.asarray, ref_grads)  # on the host, once: each leaf is read twice below
  t.assertAlmostEqual(loss, float(ref_loss), delta=loss_tol * abs(float(ref_loss)))
  worst, worst_at = 0.0, ""
  for ch in p.chunks:
    g = red[ch.stage][0][p.slot[ch.index]]
    r = ref_grads[ch.index]
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(g)[0], jax.tree.leaves(r), strict=True):
      t.assertEqual(a.shape, b.shape, path)
      e = _rel(a, b)
      if e > worst:
        worst_at = f"chunk {ch.index} {jax.tree_util.keystr(path)}"
      worst = max(worst, e)
      t.assertLess(e, grad_tol, f"chunk {ch.index} {jax.tree_util.keystr(path)}: rel err {e:.3g}")
  # sumsq matches the reference gradient norm (summed on the host in float64: eager, each leaf's square and sum were
  # programs of their own to compile)
  ref_sq = sum(float(np.sum(np.square(x.astype(np.float64)))) for x in jax.tree.leaves(ref_grads))
  got_sq = sum(float(r[1]) for r in red)
  t.assertLess(abs(got_sq - ref_sq) / ref_sq, sq_tol)
  print(f"loss {loss:.6f} ref {float(ref_loss):.6f} worst grad rel err {worst:.3g} at {worst_at}")


# ------------------------------------------------ the driver's legacy loops
# The two microbatch loops `Pipeline` ran before its one step loop (`_run`,
# which dispatches every op through `progs[c].program(desc)`), kept verbatim
# as the reference test_unified_loop_bitwise_vs_legacy holds that loop to.
# They call the FIXED programs (fwd / bwd / bwda / fb / fba and the hand-built
# fwd_prefetch, fwd_self_prefetch, bwd_reduce, bwda_reduce_self) on the
# pipeline's own plan, and run circular placements only (no same-stage hop).
def legacy_loss_and_grads(p, params, batch, wc=None):
  toks, tgts = batch
  S, C = p.S, p.C
  if wc is None:
    wc = [p.stages[s].gather(params[s]) for s in range(S)]
  act, res, cotangents = {}, {}, {}
  gacc = [None] * C
  lacc = None
  place, slot, progs, chans, seeds = p.place, p.slot, p.progs, p.channels, p.seeds
  for c, kind, m in p.order:
    s = place[c]
    w = wc[s][slot[c]]
    pr = progs[c]
    if kind == "F":
      x = toks[m] if c == 0 else act.pop((c, m))
      if c == C - 1:
        if gacc[c] is None:
          out = pr.fb(w, x, tgts[m], seeds[s][m])
        else:
          out = pr.fba(w, x, tgts[m], gacc[c], lacc, seeds[s][m])
        if c == 0:
          gacc[c], lacc = out
        else:
          dx, gacc[c], lacc = out
          cotangents[(c - 1, m)] = chans[(s, place[c - 1])].send_flat([dx])[0]
      else:
        y, r = pr.fwd(w, x, seeds[s][m])
        res[(c, m)] = (x, r)
        act[(c + 1, m)] = chans[(s, place[c + 1])].send_flat([y])[0]
    else:
      if c == C - 1:
        continue
      x, r = res.pop((c, m))
      dy = cotangents.pop((c, m))
      if gacc[c] is None:
        out = pr.bwd(w, x, r, dy, seeds[s][m])
      else:
        out = pr.bwda(w, x, r, dy, gacc[c], seeds[s][m])
      if c == 0:
        (gacc[c],) = out
      else:
        dx, gacc[c] = out
        cotangents[(c - 1, m)] = chans[(s, place[c - 1])].send_flat([dx])[0]
  gaccs = [[gacc[ch.index] for ch in p.stage_chunks[s]] for s in range(S)]
  return gaccs, lacc


def legacy_loss_and_grads_overlap(p, params, wc0, batch):
  # the plan's fixed programs, built as the driver used to build them
  first_b = {}
  for j, (c, k, m) in enumerate(p.order):
    if k == "B":
      first_b.setdefault(c, j)
  pf = {
      j: (b, g, p.progs[p.order[j][0]].fwd_prefetch(p.chunks[b], g if p.pf_n[j] > 1 else None))
      for j, (b, g) in p.pf.items()
  }
  rs_at = {
      j: (
          o,
          g,
          p.progs[p.order[j][0]].bwd_reduce(
              p.chunks[o], accumulate=j != first_b[p.order[j][0]], leaves=g if p.rs_groups[o] > 1 else None
          ),
      )
      for j, (o, g) in p.rs_at.items()
  }
  rs_self = {j: p.progs[p.order[j][0]].bwda_reduce_self(n) for j, n in p.rs_self.items()}
  self_pf = p.progs[0].fwd_self_prefetch(p.routed_leaves) if p.self_pf_at is not None else None
  toks, tgts = batch
  S, C = p.S, p.C
  wc = [[None] * len(p.stage_chunks[s]) for s in range(S)]
  for s in range(S):
    for i, w in zip(p.gather_slots[s], wc0[s]):
      wc[s][i] = w
  self_pf_at = p.self_pf_at
  wparts = {}  # chunk -> [compute leaves], filled by prefetch groups
  pending = {b: p.pf_n[j] for j, (b, _) in p.pf.items()}  # the step scope's: a chunk's one gather a step
  gparts = {}  # chunk -> [grad leaves], filled by reduce groups
  gpending = dict(p.rs_groups)
  grads = [[None] * len(p.stage_chunks[s]) for s in range(S)]
  sq = [[] for s in range(S)]
  act, res, cotangents = {}, {}, {}
  gacc = [None] * C
  gacc_leaves = {}
  lacc = None
  place, slot, progs, chans, seeds = p.place, p.slot, p.progs, p.channels, p.seeds
  tdef = p.treedef
  stage_tot = [None] * S
  for j, (c, kind, m) in enumerate(p.order):
    s = place[c]
    w = wc[s][slot[c]]
    pr = progs[c]
    if kind == "F":
      x = toks[m] if c == 0 else act.pop((c, m))
      if c == C - 1:
        if gacc[c] is None:
          out = pr.fb(w, x, tgts[m], seeds[s][m])
        else:
          out = pr.fba(w, x, tgts[m], gacc[c], lacc, seeds[s][m])
        if c == 0:
          gacc[c], lacc = out
        else:
          dx, gacc[c], lacc = out
          cotangents[(c - 1, m)] = chans[(s, place[c - 1])].send_flat([dx])[0]
      else:
        if j == self_pf_at:
          st = jax.tree.leaves(params[s][slot[c]])
          y, r, got = self_pf(w, x, seeds[s][m], [st[i] for i in p.routed_leaves])
          full = [None] * p.n_leaves[c]
          for i, v in zip(p.first_leaves[s], w):
            full[i] = v
          for i, v in zip(p.routed_leaves, got):
            full[i] = v
          wc[s][slot[c]] = jax.tree.unflatten(tdef[c], full)
        elif j in pf:
          b, g, prog = pf[j]
          st = jax.tree.leaves(params[s][slot[b]])
          y, r, got = prog(w, x, seeds[s][m], [st[i] for i in g])
          parts = wparts.setdefault(b, [None] * p.n_leaves[b])
          for i, v in zip(g, got):
            parts[i] = v
          pending[b] -= 1
          if not pending[b]:
            wc[s][slot[b]] = jax.tree.unflatten(tdef[b], wparts.pop(b))
        else:
          y, r = pr.fwd(w, x, seeds[s][m])
        res[(c, m)] = (x, r)
        act[(c + 1, m)] = chans[(s, place[c + 1])].send_flat([y])[0]
    else:
      if c == C - 1:
        continue
      x, r = res.pop((c, m))
      dy = cotangents.pop((c, m))
      if j in rs_self:
        *out, grads[s][slot[c]], stage_tot[s] = rs_self[j](w, x, r, dy, gacc[c], seeds[s][m], sq[s])
        gacc[c] = None
        if c != 0:
          cotangents[(c - 1, m)] = chans[(s, place[c - 1])].send_flat([out[0]])[0]
        continue
      if j in rs_at:
        o, g, prog = rs_at[j]
        if o not in gacc_leaves:
          gacc_leaves[o] = jax.tree.leaves(gacc[o])
          gacc[o] = None
        gl = gacc_leaves[o]
        go = [gl[i] for i in g]
        for i in g:
          gl[i] = None
        if gacc[c] is None:
          out = prog(w, x, r, dy, seeds[s][m], go)
        else:
          out = prog(w, x, r, dy, gacc[c], seeds[s][m], go)
        *out, got, part_sq = out
        sq[s].append(part_sq)
        parts = gparts.setdefault(o, [None] * p.n_leaves[o])
        for i, v in zip(g, got):
          parts[i] = v
        gpending[o] -= 1
        if not gpending[o]:
          grads[s][slot[o]] = jax.tree.unflatten(tdef[o], gparts.pop(o))
          del gacc_leaves[o]
      elif gacc[c] is None:
        out = pr.bwd(w, x, r, dy, seeds[s][m])
      else:
        out = pr.bwda(w, x, r, dy, gacc[c], seeds[s][m])
      if c == 0:
        (gacc[c],) = out
      else:
        dx, gacc[c] = out
        cotangents[(c - 1, m)] = chans[(s, place[c - 1])].send_flat([dx])[0]
  stage_sq = []
  for s in range(S):
    fs = p.final_slots[s]
    if not fs:
      stage_sq.append(stage_tot[s])
      continue
    g, tot = p.stages[s].reduce_final(fs, p.n_partial_sq[s])([gacc[p.stage_chunks[s][i].index] for i in fs], sq[s])
    for i, gi in zip(fs, g):
      grads[s][i] = gi
    stage_sq.append(tot)
  return grads, stage_sq, lacc


def legacy_program(p, op):
  """The fixed program the legacy loops call for `op` (a remat op of p's plan)."""
  pr = p.progs[op.c]
  if op.c == p.C - 1:
    return pr.fba if op.acc else pr.fb
  if op.kind == "F":
    if op.self_pf:
      return pr.fwd_self_prefetch(p.routed_leaves)
    if op.pf:
      b, g = op.pf
      return pr.fwd_prefetch(p.chunks[b], g if p.pf_n[op.j] > 1 else None)
    return pr.fwd
  if op.rs_self is not None:
    return pr.bwda_reduce_self(op.rs_self)
  if op.rs:
    o, g = op.rs
    return pr.bwd_reduce(p.chunks[o], accumulate=op.acc, leaves=g if p.rs_groups[o] > 1 else None)
  return pr.bwda if op.acc else pr.bwd


def legacy_rs_plan(p):
  """The first planner's reduce-scatter plan on p's order (the driver's `_plan_overlap`
  before the one step loop, verbatim but for the programs it built) ->
  (rs_at {order index: (chunk, leaf ids)}, rs_self order indices,
  final_slots, n_partial_sq): what circular plans must still be."""
  C, order, place = p.C, p.order, p.place
  shp = lambda c: ds_ep.chunk_shapes(p.scfg, p.chunks[c])
  is_bwd = lambda c, k: (k == "B" and c != C - 1) or (k == "F" and c == C - 1)
  last, first_b = {}, {}
  for i, (c, k, m) in enumerate(order):
    if is_bwd(c, k):
      last[c] = i
      first_b.setdefault(c, i)
  rs_at, taken, rs_groups = {}, set(), {}
  final = [[] for _ in range(p.S)]
  for c in sorted(last, key=lambda c: last[c]):
    s = place[c]
    hosts = [
        j
        for j in range(last[c] + 1, len(order))
        if order[j][1] == "B" and order[j][0] != C - 1 and place[order[j][0]] == s and j not in taken
    ][: p.rs_split]
    if not hosts:
      final[s].append(p.slot[c])
      continue
    groups = ds_ep.leaf_groups(shp(c), len(hosts))
    rs_groups[c] = len(groups)
    for j, g in zip(hosts, groups):
      taken.add(j)
      rs_at[j] = (c, g)
  final_slots = [tuple(sorted(f)) for f in final]
  n_partial_sq = [sum(rs_groups.get(ch.index, 0) for ch in p.stage_chunks[s]) for s in range(p.S)]
  rs_self = []
  for s in range(p.S):
    f = final_slots[s]
    if p.rs_self_enabled and len(f) == 1:
      c = p.stage_chunks[s][f[0]].index
      j = last[c]
      if c != C - 1 and order[j][1] == "B" and j != first_b[c] and j not in rs_at:
        rs_self.append(j)
        final_slots[s] = ()
  return rs_at, sorted(rs_self), final_slots, n_partial_sq


def assert_bitwise(t, got, want, what):
  """Every leaf of two trees array_equal (and as many leaves)."""
  gl, wl = jax.tree.leaves(got), jax.tree.leaves(want)
  t.assertEqual(len(gl), len(wl), what)
  for i, (a, b) in enumerate(zip(gl, wl)):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"{what} leaf {i}")


def pipe(scfg, **kw):
  """A two-stage pipeline of `scfg` at seq 256 (nothing is compiled)."""
  k = dict(n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256)
  k.update(kw)
  return dsp.Pipeline(scfg, **k)


def stage_rows(gbs):
  """`gbs`, a global batch written for two stages of fsdp 2 x ep 2 (8 devices), for the two stages of the devices
  there are (testing.stage_axes): the same rows a device either way -- on 4 devices, half of it.  The bf16 checks on
  MaxText's kernels hold at fsdp 1 x ep 2 with as many rows a device as at fsdp 2 x ep 2 (worst gradient leaf 2.3e-2
  to 2.9e-2 against their 3e-2, jax 0.12.0.1 on CPU, the YNNPACK fusions on); at twice as many rows the YNNPACK
  fusions' bf16 grouped-matmul gradients come out wrong (testing.YNN_BUG_JAXLIBS_BEFORE), the router's off by 100%."""
  axes = testing.stage_axes()
  return gbs * axes["fsdp"] * axes["ep"] // 4


def lite_gib(scfg, **kw):
  """GiB per device of one 'lite' stash set of chunk 0 (every one-layer
  chunk's is the same) in the pipeline `pipe(scfg, **kw)` builds."""
  return pipe(scfg, **kw).progs[0].build_stash("lite").bytes / 2**30


def run_pipe(p, key, seed, overlap=True):
  """One microbatch loop of `p` from init(key) on synthetic_batch(seed): with
  the fusion plan (grads, stage sumsqs, loss partials), else (gaccs, loss
  partials)."""
  params, wc0 = init_params(p, jax.random.key(key), gather=overlap)
  batch = p.synthetic_batch(seed)
  return p.loss_and_grads_overlap(params, wc0, batch) if overlap else p.loss_and_grads(params, batch)


def stage_seqs(p):
  """Each stage's own op sequence: what its devices run, in order (the fused
  last chunk's no-op backward left out: it sits after a pair holding its F)."""
  return [[a for a in p.order if p.place[a[0]] == s and a[:2] != (p.C - 1, "B")] for s in range(p.S)]


def n_pairs(streams):
  return sum(isinstance(it[0], tuple) for st in streams for it in st)


# tiny()'s model on the command line on XLA's ops (multihost_test.TINY's
# kernels: ragged_dot experts, the argsort dispatch, the reference attention):
# two one-layer chunks on two stages of fsdp 1 x ep 2.
TINY_ARGS = (
    "--emb 256 --heads 2 --q-lora 128 --kv-lora 128 --moe-mlp 256 --experts 8 --topk 2 --vocab 512 "
    "--seq 256 --sa-block 128 --sa-block-kv-compute 128 --gmm-impl ragged_dot --ragged-sort off "
    "--attn reference --routing topk --stages 2 --vv 1 --layers 2 --fsdp 1 --ep 2 --gbs 4 --mb 2"
).split()


def host_weights(p, seed=0):
  """Random weights for every chunk of `p`, in chunk order: host arrays of
  the storage shapes and weight dtype, which `params_from_chunks` places
  without compiling anything (`init`'s programs take seconds on CPU)."""
  rng = np.random.default_rng(seed)
  dt = jnp.dtype(p.scfg.model.weight_dtype)
  return [
      jax.tree.map(lambda a: (0.05 * rng.standard_normal(a.shape)).astype(dt), p._avals(ch.stage, "storage", ch))
      for ch in p.chunks
  ]


def explicit(scfg):
  """`scfg` with typed stage programs (StageConfig.shard_mode='explicit')."""
  return dataclasses.replace(scfg, shard_mode="explicit")


def mode_run(p, key, seed, steps=2, lr=1e-3, trees=None):
  """What the shard mode must not change, from init(key) -- or from `trees`,
  chunk-order weights (host copies of another pipeline's), which
  params_from_chunks places without compiling init's programs -- on
  synthetic_batch(seed): one microbatch loop's reduced gradients (folded into
  the plan's programs with overlap, else by the stages' reduce programs) by
  tree path, the stage sumsqs and the loss (and its partials); then the
  params, losses and gradient norms of `steps` training steps from the same
  start.  Host values only: an unreduced accumulator never reaches the host
  (jax refuses)."""
  params, opts, wc0 = p.init(jax.random.key(key)) if trees is None else p.init_state(p.params_from_chunks(trees))
  batch = p.synthetic_batch(seed)
  if p.overlap:
    grads, sqs, lacc = p.loss_and_grads_overlap(params, wc0, batch)
  else:
    gaccs, lacc = p.loss_and_grads(params, batch)
    red = [p.stages[s].reduce(gaccs[s]) for s in range(p.S)]
    grads, sqs = [r[0] for r in red], [r[1] for r in red]
  flat = jax.tree_util.tree_flatten_with_path(grads)[0]
  out = dict(
      grads=[(jax.tree_util.keystr(k), np.asarray(v)) for k, v in flat],
      sumsq=[float(x) for x in sqs],
      loss=float(jnp.sum(lacc)),
      loss_partials=np.asarray(lacc),
      losses=[],
      gnorms=[],
  )
  lrs = p.lr_arrays(lr)
  for _ in range(steps):
    params, opts, wc0, lacc, gn = p.step(params, opts, wc0, batch, lrs)
    out["losses"].append(float(jnp.sum(lacc)))
    out["gnorms"].append(float(gn))
  out["params"] = [np.asarray(x) for x in jax.tree.leaves(params)]
  return out


def assert_same_run(t, got, want, what, near=(), regrouped=False):
  """Two `mode_run`s bit for bit: every gradient leaf, the stage sumsqs, the
  loss, and every step's loss, gradient norm and resulting params.  A gradient
  leaf whose path holds one of `near` may differ by up to 4 float32 ulps of its
  largest magnitude; where one does, what is computed from it -- the sumsqs,
  and through the clip every update -- is held to a relative 1e-6.  So are
  they under `regrouped`, even where every gradient leaf agrees: two plans of
  other reduce-scatter groups, where a stage's sumsq sums other partial sums.
  -> the paths of the leaves that differed."""
  off = []
  for (path, a), (path_b, b) in zip(got["grads"], want["grads"], strict=True):
    t.assertEqual(path, path_b, what)
    if np.array_equal(a, b):
      continue
    a, b = a.astype(np.float64), b.astype(np.float64)
    err = float(np.max(np.abs(a - b)))
    t.assertTrue(any(n in path for n in near), f"{what}: gradient {path} differs by {err:.3g}")
    t.assertLessEqual(err, 2.0**-22 * float(np.max(np.abs(b))), f"{what}: gradient {path}")
    off.append(path)
  t.assertEqual(got["loss"], want["loss"], what)
  if not off and not regrouped:
    t.assertEqual((got["sumsq"], got["losses"], got["gnorms"]), (want["sumsq"], want["losses"], want["gnorms"]), what)
    for i, (a, b) in enumerate(zip(got["params"], want["params"], strict=True)):
      np.testing.assert_array_equal(a, b, err_msg=f"{what}: params leaf {i}")
    return off
  for k in ("sumsq", "losses", "gnorms"):
    np.testing.assert_allclose(got[k], want[k], rtol=1e-6, err_msg=f"{what}: {k}")
  for i, (a, b) in enumerate(zip(got["params"], want["params"], strict=True)):
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9, err_msg=f"{what}: params leaf {i}")
  return off


def spec_of(x):
  """The PartitionSpec of an array's or a ShapeDtypeStruct's type (reduced /
  unreduced axes included)."""
  return (x.sharding if isinstance(x, jax.ShapeDtypeStruct) else jax.typeof(x).sharding).spec


# PipelineVsReference._port's bounds are for bf16 matmuls accumulated in fp32 (its comment), which XLA:CPU's YNNPACK
# dots are not from jaxlib 0.11.2 on: there the port checks run with those fusions off.
PORT_NEEDS_YNN_OFF = testing.needs_ynn_off(
    "the port check's bounds are for bf16 matmuls accumulated in fp32, which a YNNPACK dot is not (cosine 0.99954-"
    "0.99959 against its 0.9999 with them on: PipelineVsReference._port)"
)
# Two of PipelineVsReference's plans make the monolith's backward NaN under jaxlib 0.12.0.1's YNNPACK fusions: every
# chunk-0 gradient of `reference` (60 leaves in test_overlap_default_plan_paths), where the pipeline's are finite and
# the losses agree.  Compiling the reference alone without them (testing.ynn_off) would hold the pipeline's bf16
# YNNPACK dots to fp32-accumulated ones, which the port checks show part by more than these bounds.  jaxlib 0.12.1
# fails both with the fusions on as well (test_pp4_fsdp2_microbatch_grad_reduce by a chunk-0 gradient 45% off rather
# than NaN; 2 of 2 runs each), and test_overlap_default_plan_paths with them off too (a chunk-0 gradient NaN, 4 of 4
# runs; 2 of 2 passed on 0.12.0.1): a bug of that jaxlib's own, which this gate leaves alone (2026-11-26).
REFERENCE_NEEDS_YNN_OFF = testing.needs_ynn_off(
    "on jaxlib 0.12.0.1 and 0.12.1 these checks fail with them on: on 0.12.0.1 the monolith reference's chunk-0 "
    "gradients come out NaN, the pipeline's finite (test_overlap_default_plan_paths 2 of 2 runs, "
    "test_pp4_fsdp2_microbatch_grad_reduce 3 of 3); on 0.12.1 a chunk-0 gradient is NaN "
    "(test_overlap_default_plan_paths, 2 of 2) or 45% off (test_pp4_fsdp2_microbatch_grad_reduce, 2 of 2); on "
    "0.12.0.1 with them off, and on jaxlib 0.11.1 either way, they pass",
    jaxlib_before=testing.YNN_BUG_JAXLIBS_BEFORE,
)


@pytest.mark.scheduled_only
@testing.needs_devices(4)
class PipelineVsReference(unittest.TestCase):

  def _check(self, scfg, vv, mb, gbs, schedule, overlap=False, plan_check=None, **kw):
    p = dsp.Pipeline(
        scfg,
        n_stages=2,
        chunks_per_stage=vv,
        n_micro=mb,
        global_batch=gbs,
        seq=256,
        schedule=schedule,
        overlap=overlap,
        **kw,
    )
    if plan_check:
      plan_check(p)
    compare_with_reference(self, p, overlap)

  def test_one_layer_chunks_circular(self):
    self._check(tiny(layers=4, **testing.stage_axes()), vv=2, mb=2, gbs=stage_rows(8), schedule="search")

  def test_two_layer_chunks_1f1b(self):
    self._check(tiny(layers=4, **testing.stage_axes()), vv=1, mb=2, gbs=stage_rows(8), schedule="1f1b")

  def test_overlap_one_layer_chunks(self):
    self._check(tiny(layers=4, **testing.stage_axes()), vv=2, mb=2, gbs=stage_rows(8), schedule="search", overlap=True)

  def test_overlap_two_layer_chunks_1f1b(self):
    self._check(tiny(layers=4, **testing.stage_axes()), vv=1, mb=2, gbs=stage_rows(8), schedule="1f1b", overlap=True)

  def test_overlap_v_default(self):
    """V placement's default -- breadth, repeat -- against the reference."""

    def plan_check(p):
      self.assertEqual((p.placement, p.schedule_name, p.fsdp_scope), ("v", "breadth", "repeat"))

    self._check(
        tiny(layers=4, **testing.stage_axes()),
        vv=2,
        mb=2,
        gbs=stage_rows(8),
        schedule=None,
        overlap=True,
        placement="v",
        plan_check=plan_check,
    )

  @testing.slow
  def test_overlap_breadth(self):
    """The circular default -- no schedule, no scope -- against the
    reference: MaxText's chunk-by-chunk order with weights per visit, each
    visit's gather riding in the previous visit's forwards, backwards or
    fused last chunk."""

    def plan_check(p):
      self.assertEqual((p.schedule_name, p.fsdp_scope), ("breadth", "repeat"))
      self.assertEqual([c for c, k, m in p.order if k == "F" and p.place[c] == 0], [0] * 4 + [2] * 4)
      self.assertEqual({"A" if p.order[j][0] == p.C - 1 else p.order[j][1] for j in p.pf}, {"F", "B", "A"})

    self._check(
        tiny(layers=4, **testing.stage_axes()),
        vv=2,
        mb=4,
        gbs=stage_rows(16),
        schedule=None,
        overlap=True,
        plan_check=plan_check,
    )

  @REFERENCE_NEEDS_YNN_OFF
  def test_overlap_default_plan_paths(self):
    """The fusion paths the full-size default runs: a chunk's gather split over
    several forwards of another chunk, first-chunk self-prefetch, and a
    self reduce-scatter on a chunk that returns dx and sums partial sumsqs."""

    def plan_check(p):
      self.assertGreater(max(p.pf_n.values()), 1)
      self.assertIsNotNone(p.self_pf_at)
      self.assertTrue(any(p.order[j][0] != 0 for j in p.rs_self))
      self.assertTrue(any(p.n_partial_sq))

    self._check(
        tiny(layers=4, **testing.stage_axes()),
        vv=2,
        mb=6,
        gbs=stage_rows(24),
        schedule="search",
        overlap=True,
        plan_check=plan_check,
    )

  @testing.slow
  def test_overlap_ppermute_ep_collectives(self):
    """EP all-gather / reduce-scatter as collective-permutes (TPU default on a
    sub-mesh without SparseCore offload) against the lax-collective reference."""
    self._check(
        tiny(layers=4, ep_collectives="ppermute", **testing.stage_axes()),
        vv=2,
        mb=4,
        gbs=stage_rows(16),
        schedule="search",
        overlap=True,
    )

  @PORT_NEEDS_YNN_OFF
  def test_matches_independent_port(self):
    """Loss and every gradient against `maxtext.experimental.mpmd.jax.deepseek`, the MaxText-parity
    port, which shares none of the pipeline's hot path (ragged_dot experts, no
    ring of experts / ragged sort / megablox / tokamax, no shard_map, one
    device).  Every token takes all experts: top-k with k < E is discontinuous
    and flips on last-bit differences -- see ds_ep_parity's docstring."""
    self._port()

  @PORT_NEEDS_YNN_OFF
  def test_matches_independent_port_stash(self):
    """The same against the port with the stash schedule: some (chunk,
    microbatch)s run the 'lite' stash programs, some of them hosting the
    folded FSDP collectives."""

    def plan_check(p):
      self.assertTrue(p.modes)
      self.assertTrue(any(op.stash and (op.pf or op.rs or op.self_pf or op.rs_self is not None) for op in p.ops()))

    self._port(plan_check, schedule="stash", stash="lite", stash_budget_gib=1.0)

  @PORT_NEEDS_YNN_OFF
  def test_matches_independent_port_batch_split(self):
    """The same against the port with batch split (each device's two rows of
    a microbatch as halves in Lineage's phases): every token takes all
    experts, so the halves change no routing."""
    self._port(scfg_kw=NATIVE_SPLIT, global_batch=stage_rows(16))

  @PORT_NEEDS_YNN_OFF
  def test_matches_independent_port_dense(self):
    """The same with DeepSeek-V3's layer structure: dense layers (an MLP of
    width mlp_dim, the port's own dense branch) before the MoE layers, all in
    chunk 0, unsplit and under batch split."""
    for kw in ({}, dict(scfg_kw=NATIVE_SPLIT, global_batch=stage_rows(16))):
      with self.subTest(**{k: str(v) for k, v in kw.items()}):
        self._port(model_kw=dict(num_decoder_layers=6, first_num_dense_layers=2, mlp_dim=384), **kw)

  def _port(self, plan_check=None, scfg_kw=None, model_kw=None, **kw):
    from maxtext.experimental.mpmd.jax import ds_ep_parity as par

    scfg = tiny(layers=4, random_routing=False, **testing.stage_axes(), **(scfg_kw or {}))
    scfg = dataclasses.replace(scfg, model=dataclasses.replace(scfg.model, num_experts_per_tok=8, **(model_kw or {})))
    kw = dict(dict(n_stages=2, chunks_per_stage=2, n_micro=2, global_batch=stage_rows(8), seq=256), **kw)
    p = dsp.Pipeline(scfg, **kw)
    if plan_check:
      plan_check(p)
    params, _, wc0 = p.init(jax.random.key(0))
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, scfg.model.vocab_size, size=(p.gbs, p.seq), dtype=np.int32)
    targets = np.roll(tokens, -1, axis=1)
    loss, grads = par.mpmd_loss_and_grads(p, params, wc0, p.put_batch(tokens, targets))
    ref_loss, ref = par.port_loss_and_grads(p, [[par.to_host(t) for t in ps] for ps in params], tokens, targets)
    self.assertLess(abs(loss - ref_loss) / ref_loss, 1e-4)
    rows, cos, ratio = par.errors(p, grads, ref)
    # Bounds for bf16 matmuls accumulated in fp32, as jax 0.11.1's CPU backend computes every one.  With
    # its YNNPACK dot fusions on (the default) 0.11.2's no longer upcasts them, and a weight gradient's,
    # whose lhs contracts its leading axis (YNNPACK does not take it), runs as a bf16 Eigen contraction,
    # ~2e-2 off at K = 2048 (1.7e-3 in fp32): logits_dense's gradient, the pipeline's and the port's
    # alike, lands ~12% from the fp32 one, and over 8 seeds of this check and 6 of a DualPipeV one the
    # cosine falls to 0.99954 and other leaves to 0.048, varying with the thread count; logits_dense to
    # 0.087.  With those fusions off (--xla_cpu_experimental_ynn_fusion_type= in XLA_FLAGS) every bf16 matmul
    # accumulates in fp32 again and this check is back at 0.11.1's level, the same on
    # 1, 2 and 224 cores: cosine >= 0.99996 and worst leaf <= 0.0204 over seeds 0-7 of this check and 0-5 of
    # a DualPipeV one.  So on jaxlib >= 0.11.2 the port checks skip where the fusions are on
    # (PORT_NEEDS_YNN_OFF; only here: qwen35_maxtext_parity_test's fp32 checks need the fusions on).
    self.assertGreater(cos, 0.9999)
    self.assertLess(abs(ratio - 1), 1e-2)
    self.assertLess(rows[0][0], 3e-2, rows[:3])
    print(f"port: loss {loss:.6f} ref {ref_loss:.6f} cosine {cos:.7f} worst leaf {rows[0][0]:.3g} at {rows[0][1]}")

  @REFERENCE_NEEDS_YNN_OFF
  @testing.needs_devices(8, "PP=4 x FSDP=2")
  def test_pp4_fsdp2_microbatch_grad_reduce(self):
    """PP=4 x FSDP=2 x EP=1 with the weight gradient reduce-scattered after
    EVERY microbatch (MaxText's pipeline_fsdp_ag_per_repeat cadence), through
    the argsort dispatch MaxText uses at EP=1 (no ragged sort)."""
    scfg = tiny(layers=4, fsdp=2, ep=1, grad_reduce="microbatch", use_ragged_sort=False)
    p = dsp.Pipeline(
        scfg, n_stages=4, chunks_per_stage=1, n_micro=4, global_batch=16, seq=256, schedule="search", layout="snake"
    )
    self.assertEqual([m.devices.shape for m in p.meshes], [(2, 1)] * 4)
    self.assertEqual(p.rs_at, {})
    params, _, wc0 = p.init(jax.random.key(1))
    batch = p.synthetic_batch(3)
    grads, sqs, lacc = p.loss_and_grads_overlap(params, wc0, batch)
    loss = float(jnp.sum(lacc))
    ref_loss, ref_grads = reference(p, params, batch)
    self.assertAlmostEqual(loss, float(ref_loss), delta=2e-3 * abs(float(ref_loss)))
    worst = 0.0
    for ch in p.chunks:
      g = grads[ch.stage][p.slot[ch.index]]
      for (path, a), b in zip(
          jax.tree_util.tree_flatten_with_path(g)[0], jax.tree.leaves(ref_grads[ch.index]), strict=True
      ):
        self.assertEqual(a.shape, b.shape, path)
        e = _rel(a, b)
        worst = max(worst, e)
        self.assertLess(e, 3e-2, f"chunk {ch.index} {jax.tree_util.keystr(path)}: rel err {e:.3g}")
    params, opts, wc0 = p.init(jax.random.key(1))
    lrs = p.lr_arrays(1e-3)
    ls = []
    for _ in range(3):
      params, opts, wc0, lacc, gn = p.step(params, opts, wc0, batch, lrs)
      ls.append(float(jnp.sum(lacc)))
      self.assertTrue(np.isfinite(ls[-1]) and np.isfinite(float(gn)))
    self.assertLess(ls[-1], ls[0])
    print(f"pp4 fsdp2 microbatch-RS: loss {loss:.6f} ref {float(ref_loss):.6f} worst grad rel err {worst:.3g}")

  def test_bf16_master_weights(self):
    """weight_dtype=bf16 (the benchmark's): params and AdamW nu stay bf16
    across steps -- the update runs in fp32 and stores back -- and the loss
    goes down."""
    base = tiny(layers=4, **testing.stage_axes())
    scfg = dataclasses.replace(base, model=base.model.replace(weight_dtype=jnp.bfloat16))
    p = dsp.Pipeline(
        scfg, n_stages=2, chunks_per_stage=2, n_micro=2, global_batch=stage_rows(8), seq=256, schedule="search"
    )
    params, opts, wc0 = p.init(jax.random.key(1))
    batch = p.synthetic_batch(3)
    lrs = p.lr_arrays(1e-3)
    ls = []
    for _ in range(3):
      params, opts, wc0, lacc, gn = p.step(params, opts, wc0, batch, lrs)
      ls.append(float(jnp.sum(lacc)))
      self.assertTrue(np.isfinite(ls[-1]) and np.isfinite(float(gn)))
    bf16 = {jnp.dtype(jnp.bfloat16)}
    self.assertEqual({x.dtype for x in jax.tree.leaves(params)}, bf16)
    self.assertEqual({x.dtype for x in jax.tree.leaves([o["nu"] for o in opts])}, bf16)
    self.assertLess(ls[-1], ls[0])

  @testing.slow
  def test_overlap_timed_interleaved(self):
    self._check(tiny(layers=4, **testing.stage_axes()), vv=2, mb=4, gbs=stage_rows(16), schedule="timed", overlap=True)

  @testing.slow
  def test_step_runs_and_overlap_is_exact(self):
    """Fusing the FSDP collectives into other programs changes no gradient bit.

    (The clipping norm is summed in a different order -- per chunk, then per
    stage -- so post-update parameters agree to rounding, not bitwise.)
    """
    scfg = tiny(layers=4, **testing.stage_axes())
    grads, losses = [], []
    for overlap in (False, True):
      p = dsp.Pipeline(
          scfg, n_stages=2, chunks_per_stage=2, n_micro=2, global_batch=stage_rows(8), seq=256, overlap=overlap
      )
      params, opts, wc0 = p.init(jax.random.key(0))
      batch = p.synthetic_batch()
      if overlap:
        g, _, _ = p.loss_and_grads_overlap(params, wc0, batch)
      else:
        ga, _ = p.loss_and_grads(params, batch)
        g = [p.stages[s].reduce(ga[s])[0] for s in range(p.S)]
      grads.append([np.asarray(x) for x in jax.tree.leaves(g)])
      lrs = p.lr_arrays(1e-3)
      ls = []
      for _ in range(3):
        params, opts, wc0, lacc, gn = p.step(params, opts, wc0, batch, lrs)
        ls.append(float(jnp.sum(lacc)))
        self.assertTrue(np.isfinite(ls[-1]) and np.isfinite(float(gn)))
      self.assertLess(ls[-1], ls[0])
      losses.append(ls)
    for a, b in zip(*grads):
      np.testing.assert_array_equal(a, b)
    self.assertEqual(losses[0][0], losses[1][0])
    np.testing.assert_allclose(losses[0], losses[1], rtol=1e-4)

  @testing.slow
  def test_unified_loop_bitwise_vs_legacy(self):
    """The one step loop (every op through `progs[c].program(desc)`, the
    composed programs) against the two loops it replaced (the fixed programs),
    on the same plan, weights and batch: the loss, every gradient and the
    stage sumsqs bit for bit -- circular search and timed orders, overlap off
    and on."""
    scfg = tiny(layers=4, fsdp=1, ep=2)
    for schedule in ("search", "timed"):
      for overlap in (False, True):
        p = dsp.Pipeline(
            scfg, n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256, schedule=schedule, overlap=overlap
        )
        params, _, wc0 = p.init(jax.random.key(2))
        batch = p.synthetic_batch(4)
        what = f"{schedule} overlap={overlap}"
        if overlap:
          got, want = (p.loss_and_grads_overlap(params, wc0, batch), legacy_loss_and_grads_overlap(p, params, wc0, batch))
        else:
          got, want = p.loss_and_grads(params, batch), legacy_loss_and_grads(p, params, batch)
        assert_bitwise(self, got, want, what)
        print(f"{what}: {len(jax.tree.leaves(got))} leaves bitwise, loss {float(jnp.sum(got[-1])):.6f}")

  def test_fixed_programs_lower_as_before(self):
    """Every program the first planner's plans dispatch -- each distinct descriptor of a
    circular search and timed order with the fusion plan (forwards with a
    gather or their own routed experts, backwards with a reduce-scatter or
    their own (search at M=6 has rs_self), the fused last chunk) -- lowers to its fixed program's
    StableHLO text, byte for byte, under the same name: nothing to recompile
    or reschedule differently on the TPU.  (B + R is bwd_reduce itself; the
    composed parts would trace the reduce-scatter after the accumulate.)"""
    scfg = tiny(layers=4, fsdp=1, ep=2)
    kinds = collections.Counter()
    for schedule, M in (("search", 6), ("timed", 4)):
      p = pipe(scfg, schedule=schedule, n_micro=M, global_batch=2 * M)
      seen = set()
      for op in p.ops():
        if op.desc is None or (op.c, op.desc) in seen:
          continue
        seen.add((op.c, op.desc))
        av = p._desc_avals(op.c, op.desc)
        got, want = p.program(op), legacy_program(p, op)
        self.assertEqual(got.__name__, want.__name__, op)
        self.assertTrue(got.lower(*av).as_text() == want.lower(*av).as_text(), (schedule, op))
        kinds[
            "".join(k for k, _ in op.desc)
            + ("s" if op.self_pf else "")
            + ("+" if op.rs_self is not None else "")
            + ("a" if op.acc else "")
        ] += 1
    self.assertTrue({"Fs", "FG", "F", "A", "Aa", "B", "Ba", "BR", "BRa", "B+a"} <= set(kinds), kinds)
    print(f"{sum(kinds.values())} programs lower as the fixed ones: {dict(kinds)}")

  @testing.slow
  def test_v_matches_reference(self):
    """V placement (stage s holds chunks s and 3-s): the head shares stage 0
    with the embedding, the turn 1 -> 2 is a same-stage hop, and stage 0's
    last backward folds its own reduce-scatter (rs_self) -- against the
    monolith, overlap off and on."""

    def plan_check(p):
      self.assertEqual(p.place, [0, 1, 1, 0])
      if p.overlap:
        self.assertIn(p.last_writer[0], p.rs_self)
        self.assertEqual(p.final_slots[0], ())

    for overlap in (False, True):
      self._check(
          tiny(layers=4, **testing.stage_axes()),
          vv=2,
          mb=4,
          gbs=stage_rows(16),
          schedule="search",
          overlap=overlap,
          plan_check=plan_check,
          placement="v",
      )

  @testing.slow
  def test_v_equals_circular_bitwise(self):
    """With init_by_chunk the two placements start from the same weights, and
    run each chunk's same programs with FIFO accumulation: the loss and every
    gradient (in chunk order) are bit for bit the same."""
    scfg = tiny(layers=4, fsdp=1, ep=2)
    out = []
    for placement in ("circular", "v"):
      p = dsp.Pipeline(
          scfg,
          n_stages=2,
          chunks_per_stage=2,
          n_micro=4,
          global_batch=8,
          seq=256,
          placement=placement,
          init_by_chunk=True,
      )
      params, _, wc0 = p.init(jax.random.key(5))
      grads, _, lacc = p.loss_and_grads_overlap(params, wc0, p.synthetic_batch(6))
      out.append((p.chunk_trees(params), p.chunk_trees(grads), float(jnp.sum(lacc))))
    assert_bitwise(self, out[1][0], out[0][0], "weights by chunk")
    assert_bitwise(self, out[1][1], out[0][1], "gradients by chunk")
    self.assertEqual(out[1][2], out[0][2])
    print(f"v == circular: loss {out[0][2]:.6f}, {len(jax.tree.leaves(out[0][1]))} leaves bitwise")

  def test_stash_schedule_matches_reference(self):
    """`schedule='stash'`: a budget of three 'lite' sets per stage, so some
    (chunk, microbatch)s stash and some do not -- against the monolith."""
    scfg = tiny(layers=4, fsdp=1, ep=2)

    def plan_check(p):
      self.assertTrue(p.modes)
      self.assertLess(len(p.modes), 3 * p.M)
      self.assertTrue(all(g <= 3 * gib + 1e-9 for g in p.peak_stash_gib()))

    gib = lite_gib(scfg)
    self._check(
        scfg,
        vv=2,
        mb=4,
        gbs=8,
        schedule="stash",
        overlap=True,
        plan_check=plan_check,
        stash="lite",
        stash_budget_gib=3 * gib,
    )

  @testing.slow
  def test_stash_vs_remat_same_order_bitwise(self):
    """The stash schedule's order run with its modes and with every (chunk,
    microbatch) in remat: one-layer chunks, so the stash programs are today's
    bit for bit (ds_ep.ChunkPrograms.build_stash), host variants included --
    the loss and every gradient, circular and V, overlap on and off.  Under V
    the stash hosts include stage 0's last backward with its own reduce-
    scatter and a forward of chunk 0 prefetching the head."""
    scfg = tiny(layers=4, fsdp=1, ep=2)
    gib = lite_gib(scfg)
    for placement, overlap in (("circular", True), ("circular", False), ("v", True), ("v", False)):
      ps = dsp.Pipeline(
          scfg,
          n_stages=2,
          chunks_per_stage=2,
          n_micro=4,
          global_batch=8,
          seq=256,
          schedule="stash",
          stash="lite",
          stash_budget_gib=2 * gib,
          overlap=overlap,
          placement=placement,
      )
      pr = dsp.Pipeline(
          scfg,
          n_stages=2,
          chunks_per_stage=2,
          n_micro=4,
          global_batch=8,
          seq=256,
          schedule=ps.order,
          overlap=overlap,
          placement=placement,
      )
      self.assertTrue(ps.modes)
      self.assertEqual(pr.modes, {})
      if overlap:  # a stash-mode op hosts a folded collective
        self.assertTrue(any(op.stash and (op.pf or op.rs or op.self_pf or op.rs_self is not None) for op in ps.ops()))
      if overlap and placement == "v":
        self.assertTrue(any(op.stash and op.rs_self is not None and op.c == 0 for op in ps.ops()))
        self.assertTrue(any(op.stash and op.pf and op.pf[0] == 3 for op in ps.ops()))
      out = []
      for p in (ps, pr):
        params, _, wc0 = p.init(jax.random.key(7))
        batch = p.synthetic_batch(8)
        if overlap:
          out.append(p.loss_and_grads_overlap(params, wc0, batch))
        else:
          out.append(p.loss_and_grads(params, batch))
      assert_bitwise(self, out[0], out[1], f"stash vs remat, {placement} overlap={overlap}")
      print(f"stash vs remat {placement} overlap={overlap}: {len(ps.modes)} stash (chunk, microbatch)s, " "bitwise")

  # ------------------------------------------------- F&B pairs
  @testing.slow
  def test_paired_vs_unpaired_bitwise(self):
    """An F&B pair is its two programs composed into one: interleaved 1F1B paired on stage 1 and on both stages
    against the same per-stage sequences unpaired, at M = 4 and 6 -- the loss and every gradient bit for bit,
    overlap on (and off at M = 4).  A pair hosts no collective, so the reduce-scatter plan can move; the stage
    sumsqs are bitwise where it does not, and within rounding where it does.  The plan is keyed by op, not by order
    index: `merge` interleaves the stages of a paired and an unpaired order differently."""
    scfg = tiny(layers=4, fsdp=1, ep=2)
    k = dict(n_stages=2, chunks_per_stage=2, seq=256)

    def plan(p):
      by_op = lambda d: {p.order[j]: v for j, v in d.items()}
      self_pf = None if p.self_pf_at is None else p.order[p.self_pf_at]
      return by_op(p.pf), by_op(p.rs_at), by_op(p.rs_self), p.final_slots, self_pf

    def same(p, ref, ov_list, want, what):
      for ov in ov_list:
        got, w = run_pipe(p, 3, 4, ov), want[ov]
        tag = f"{what} overlap={ov}"
        if not ov:
          assert_bitwise(self, got, w, tag)
          continue
        assert_bitwise(self, (got[0], got[2]), (w[0], w[2]), tag)
        if plan(p) == plan(ref):
          assert_bitwise(self, got[1], w[1], tag + " sumsq")
        else:
          np.testing.assert_allclose(np.asarray(got[1]), np.asarray(w[1]), rtol=1e-6, err_msg=tag)
      print(f'{what}: {len(p.fuse)} pairs, bitwise (plan {"same" if plan(p) == plan(ref) else "moved"})')

    for M in (4, 6):
      k.update(n_micro=M, global_batch=2 * M)
      ovs = (True, False) if M == 4 else (True,)
      ref = dsp.Pipeline(scfg, schedule="interleaved", **k)
      self.assertEqual(ref.fuse, frozenset())
      want = {ov: run_pipe(ref, 3, 4, ov) for ov in ovs}
      for ps in ((1,), (0, 1)):
        p = dsp.Pipeline(scfg, schedule="interleaved", pair_stages=ps, **k)
        self.assertEqual(stage_seqs(p), stage_seqs(ref))
        self.assertEqual(len(p.fuse), n_pairs(dsp.sched.megatron_interleaved(2, 2, M, pair_stages=ps)))
        self.assertEqual({p.place[p.order[j][0]] for j in p.fuse}, set(ps))
        same(p, ref, ovs if ps == (0, 1) else (True,), want, f"interleaved M={M} pairs on {ps}")

  @testing.slow
  def test_interleaved_pairs_match_reference(self):
    """Interleaved 1F1B paired on both stages against the monolith, overlap off and on."""

    def plan_check(p):
      self.assertEqual(p.place, [0, 1, 0, 1])
      self.assertEqual(len(p.fuse), n_pairs(dsp.sched.megatron_interleaved(2, 2, 4, pair_stages=None)))
      self.assertEqual({p.place[p.order[j][0]] for j in p.fuse}, {0, 1})

    for overlap in (False, True):
      self._check(
          tiny(layers=4, **testing.stage_axes()),
          vv=2,
          mb=4,
          gbs=stage_rows(16),
          schedule="interleaved",
          pair_stages="all",
          overlap=overlap,
          plan_check=plan_check,
      )

  @testing.slow
  def test_interleaved_pairs_equal_search_bitwise(self):
    """init_by_chunk: interleaved 1F1B with pairs on both stages runs each chunk's programs (composed, for the
    pairs) with FIFO accumulation, as circular placement's search order does -- the loss and every gradient (in
    chunk order) bit for bit."""
    scfg = tiny(layers=4, fsdp=1, ep=2)
    out = []
    for kw in (dict(schedule="search"), dict(schedule="interleaved", pair_stages="all")):
      p = dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256, init_by_chunk=True, **kw)
      grads, _, lacc = run_pipe(p, 5, 6)
      out.append((p.chunk_trees(grads), float(jnp.sum(lacc)), len(p.fuse)))
    self.assertEqual(out[0][2], 0)
    self.assertGreater(out[1][2], 0)
    assert_bitwise(self, out[1][0], out[0][0], "gradients by chunk")
    self.assertEqual(out[1][1], out[0][1])
    print(f"interleaved pairs == search: loss {out[0][1]:.6f}, {len(jax.tree.leaves(out[0][0]))} leaves bitwise")

  @testing.slow
  def test_interleaved_pairs_stash_bitwise_vs_remat(self):
    """Interleaved pairs + stash: `stash_modes` hands out 'lite' sets on the fixed order under a two-set budget, some
    inside F&B pairs (a stash forward, a stash backward, or both composed); against the same order and pairs all in
    remat -- one-layer chunks, so bit for bit -- overlap on and off."""
    scfg = tiny(layers=4, fsdp=1, ep=2)
    gib = lite_gib(scfg)
    k = dict(n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256)
    ps = dsp.Pipeline(scfg, schedule="interleaved", pair_stages="all", stash="lite", stash_budget_gib=2 * gib, **k)
    pr = dsp.Pipeline(scfg, schedule=ps.order, fuse=ps.fuse, rs_reserve=ps.rs_reserve, **k)
    self.assertTrue(0 < len(ps.modes) < 3 * ps.M)
    self.assertEqual((pr.modes, pr.fuse), ({}, ps.fuse))
    self.assertTrue(all(g <= 2 * gib + 1e-9 for g in ps.peak_stash_gib()))
    ops = ps.ops()
    mixed = [(ops[j].stash, ops[j + 1].stash) for j in ps.fuse]
    self.assertTrue(any(a or b for a, b in mixed), mixed)
    for overlap in (True, False):
      assert_bitwise(
          self, run_pipe(ps, 7, 8, overlap), run_pipe(pr, 7, 8, overlap), f"interleaved stash vs remat overlap={overlap}"
      )
    print(f"interleaved stash vs remat: {len(ps.modes)} stash (chunk, microbatch)s, pairs (F, B) stash {mixed}, bitwise")

  @testing.slow
  def test_three_step_training(self):
    """Three AdamW steps, precompiled: interleaved 1F1B with pairs on both stages and 'lite' stash sets against
    circular search from the same weights (init_by_chunk) -- the losses finite and falling, the first bit for bit,
    all within 1e-4 (the clip's global norm sums the stage sumsqs in a plan-dependent order, so the updates agree
    to rounding)."""
    scfg = tiny(layers=4, fsdp=1, ep=2)
    gib = lite_gib(scfg)
    k = dict(n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256, init_by_chunk=True)
    losses = []
    for kw in (dict(), dict(schedule="interleaved", pair_stages="all", stash="lite", stash_budget_gib=2 * gib)):
      p = dsp.Pipeline(scfg, **k, **kw)
      if p.fuse:
        p.precompile(threads=16)
        self.assertEqual(len(p._exe), len(set(p.dispatched())))
        self.assertTrue(any((op.c, op.pair) in p._exe for op in p.ops() if op.pair))
      params, opts, wc0 = p.init(jax.random.key(9))
      batch, lrs = p.synthetic_batch(10), p.lr_arrays(1e-3)
      ls = []
      for _ in range(3):
        params, opts, wc0, lacc, gn = p.step(params, opts, wc0, batch, lrs)
        ls.append(float(jnp.sum(lacc)))
        self.assertTrue(np.isfinite(ls[-1]) and np.isfinite(float(gn)))
      self.assertLess(ls[-1], ls[0])
      losses.append(ls)
    self.assertEqual(losses[1][0], losses[0][0])
    np.testing.assert_allclose(losses[1], losses[0], rtol=1e-4)
    print(f"three steps: circular {losses[0]}, interleaved + pairs + stash {losses[1]}")

  @PORT_NEEDS_YNN_OFF
  def test_matches_independent_port_interleaved_pairs(self):
    """The port check with interleaved 1F1B: pairs on both stages and 'lite' stash sets, some of them inside
    pairs."""

    def plan_check(p):
      self.assertTrue(p.fuse and 0 < len(p.modes) < 3 * p.M)
      self.assertTrue(any(p.modes.get(p.order[i][::2]) for j in p.fuse for i in (j, j + 1)))

    scfg = tiny(layers=4, random_routing=False, **testing.stage_axes())
    scfg = dataclasses.replace(scfg, model=dataclasses.replace(scfg.model, num_experts_per_tok=8))
    gib = pipe(scfg, n_micro=4, global_batch=stage_rows(16)).progs[0].build_stash("lite").bytes / 2**30
    self._port(
        plan_check,
        schedule="interleaved",
        pair_stages="all",
        n_micro=4,
        global_batch=stage_rows(16),
        stash="lite",
        stash_budget_gib=2 * gib,
    )

  # ------------------------------------------------ shard_mode='explicit'
  def test_explicit_v_cap2_bitwise_vs_auto(self):
    """The stage programs of the DeepSeek-V3 runs across two v5p-128 slices,
    with MaxText's kernels (megablox, the
    ragged sort and tokamax splash, in interpret mode): V placement at M=2,
    cap2 dispatch buffers, lax FSDP collectives, the gather embedding, top-k
    routing and the remat'd last chunk.  shard_mode explicit gives auto's
    gradients, sumsqs and loss, and its params, loss and gradient norm after
    a step, bit for bit (`mode_run`)."""
    sc = tiny(
        layers=4,
        random_routing=False,
        fsdp_collectives="xla",
        iota_embed=False,
        remat_fused_last=True,
        ragged_buffer_factor=2.0,
        **testing.stage_axes(),
    )
    runs = []
    for scfg in (sc, explicit(sc)):
      p = pipe(scfg, placement="v", n_micro=2, global_batch=stage_rows(8), init_by_chunk=True)
      self.assertTrue(p.rs_self and p.pf)
      runs.append(mode_run(p, 2, 4, steps=1))
    assert_same_run(self, runs[1], runs[0], "V cap2")
    print(
        f'explicit == auto, V cap2 with MaxText\'s kernels: {len(runs[0]["grads"])} gradient leaves, loss '
        f'{runs[0]["loss"]:.6f}, gnorm {runs[0]["gnorms"][0]:.6f}'
    )

  def test_explicit_programs_lower_as_the_fixed_ones(self):
    """Under shard_mode explicit too, every program of a circular search and
    timed plan with the fusion plan lowers to its fixed program's StableHLO
    text (test_fixed_programs_lower_as_before's check): the composed parts and
    the hand-built prefetch / reduce programs take and return the same types."""
    scfg = explicit(tiny(layers=4, fsdp=1, ep=2))
    n = 0
    for schedule, M in (("search", 6), ("timed", 4)):
      p = pipe(scfg, schedule=schedule, n_micro=M, global_batch=2 * M)
      for c, desc in dict.fromkeys(p.dispatched()):
        op = next(o for o in p.ops() if (o.c, o.pair or o.desc) == (c, desc))
        av = p._desc_avals(c, desc)
        got, want = p.program(op), legacy_program(p, op)
        self.assertEqual(got.__name__, want.__name__, op)
        self.assertTrue(got.lower(*av).as_text() == want.lower(*av).as_text(), (schedule, op))
        n += 1
    print(f"explicit: {n} programs lower as the fixed ones")


@testing.needs_devices(4)
class ScheduleChoice(unittest.TestCase):
  """What the driver makes of `schedule` and `costs`.  Nothing is compiled, but for the runs of
  test_interleave_group_trains_the_same and test_interleave_group_matches_the_reference."""

  def test_custom_order_as_lists(self):
    # An order read from JSON has lists for ops.  `validate` accepts it, so the
    # driver must run it: the same order and fusion plan as the tuples give.
    sched = dsp.sched
    order = sched.search(4, 2, sched.placement(2, 2))[0]
    ps = [
        dsp.Pipeline(
            tiny(layers=4, **testing.stage_axes()),
            n_stages=2,
            chunks_per_stage=2,
            n_micro=2,
            global_batch=8,
            seq=256,
            schedule=o,
        )
        for o in (order, [list(a) for a in order])
    ]
    self.assertEqual(ps[1].order, order)
    plan = lambda p: (
        p.self_pf_at,
        {j: v[:2] for j, v in p.pf.items()},
        p.pf_n,
        {j: v[:2] for j, v in p.rs_at.items()},
        sorted(p.rs_self),
        p.final_slots,
    )
    self.assertEqual(plan(ps[1]), plan(ps[0]))

  def test_default_schedule_is_breadth(self):
    """No schedule -- none given to Pipeline, no --schedule -- runs
    DEFAULT_SCHEDULE, breadth, on either placement, with repeat, breadth's
    default scope.  search, the default before, picks 1F1B at one chunk a
    stage and M=4 and another order on V, so each case tells the two apart."""
    sched = dsp.sched
    scfg = tiny_xla(fsdp=1, ep=2)
    k = dict(n_stages=2, n_micro=4, global_batch=8, seq=256)
    for p in (dsp.Pipeline(scfg, chunks_per_stage=1, **k), dsp.Pipeline(scfg, chunks_per_stage=2, placement="v", **k)):
      with self.subTest(placement=p.placement, chunks=p.C):
        self.assertEqual(
            (p.schedule_name, p.order, p.fsdp_scope), ("breadth", sched.breadth_first(p.C, 4, p.place), "repeat")
        )
        self.assertNotEqual(p.order, sched.search(p.C, 4, p.place)[0])
    ap = dsp.make_parser()
    for more in ([], ["--vv", "2", "--layers", "4", "--placement", "v"]):
      a = ap.parse_args(TINY_ARGS + ["--mb", "4", "--gbs", "8"] + more)
      self.assertIsNone(a.schedule)
      self.assertEqual(dsp.build(a).schedule_name, "breadth", more)

  def check_plan(self, p):
    """Every host of the fusion plan is legal and every chunk is gathered and
    reduced exactly once (the rules `_plan_overlap` promises)."""
    C, order, place = p.C, p.order, p.place
    tag = f"{p.placement} {p.schedule_name} M={p.M}"
    paired = set(p.fuse) | {j + 1 for j in p.fuse}
    self.assertEqual(p.self_pf_at, order.index((0, "F", 0)), tag)
    self.assertNotIn(p.self_pf_at, paired)
    covered = collections.defaultdict(list)  # chunk -> leaf ids gathered in forwards
    for j, (b, g) in p.pf.items():
      c, k, m = order[j]
      self.assertTrue(k == "F" and c != C - 1 and place[c] == place[b], (tag, j))
      self.assertLess(j, order.index((b, "F", 0)), (tag, j))
      self.assertNotEqual(j, p.self_pf_at, tag)
      covered[b] += list(g)
    for s in range(p.S):
      for i, ch in enumerate(p.stage_chunks[s]):
        if i in p.gather_slots[s]:
          self.assertNotIn(ch.index, covered, tag)
        else:
          self.assertEqual(sorted(covered[ch.index]), list(range(p.n_leaves[ch.index])), tag)
          self.assertLessEqual(max(p.pf_n[j] for j, (b, _) in p.pf.items() if b == ch.index), p.pf_split)
    reduced = collections.defaultdict(list)
    for j, (o, g) in p.rs_at.items():
      c, k, m = order[j]
      self.assertTrue(k == "B" and c != C - 1 and place[c] == place[o], (tag, j))
      self.assertGreater(j, p.last_writer[o], (tag, j))
      reduced[o] += list(g)
    self.assertFalse(set(p.rs_at) & set(p.rs_self), tag)
    for j, n in p.rs_self.items():
      c, k, m = order[j]
      s = place[c]
      stage_last = max(p.last_writer[ch.index] for ch in p.stage_chunks[s])
      self.assertTrue(k == "B" and j == p.last_writer[c] == stage_last, (tag, j))
      self.assertNotEqual(j, p.first_writer[c], tag)
      self.assertEqual(n, p.n_partial_sq[s], tag)
      self.assertTrue(all(h < j for h, (o, _) in p.rs_at.items() if place[o] == s), tag)
    for ch in p.chunks:
      c, s = ch.index, ch.stage
      ways = [c in reduced, p.slot[c] in p.final_slots[s], p.last_writer[c] in p.rs_self]
      self.assertEqual(sum(ways), 1, (tag, c, ways))
      if c in reduced:
        self.assertEqual(sorted(reduced[c]), list(range(p.n_leaves[c])), tag)
        self.assertLessEqual(p.rs_groups[c], p.rs_split)
    # the op records agree with the plan
    for op in p.ops():
      self.assertEqual(op.pair is not None, op.j in p.fuse, tag)
      if op.desc is None:
        self.assertEqual((op.c, op.kind), (C - 1, "B"))
        continue
      self.assertEqual(op.stash, p.modes.get((op.c, op.m)), tag)
      writes = op.kind == "B" or op.c == C - 1
      self.assertEqual(op.acc, writes and op.j != p.first_writer[op.c], tag)
    # an F&B pair hosts no collective, and its program is its two ops' parts
    ops = p.ops()
    for j in p.fuse:
      f, b = ops[j], ops[j + 1]
      for op in (f, b):
        self.assertTrue(op.pf is None and op.rs is None and not op.self_pf and op.rs_self is None, (tag, op))
      self.assertEqual(f.pair[0], f.desc[0], tag)
      self.assertEqual(f.pair[1][0], "B", tag)
      self.assertEqual({k: v for k, v in f.pair[1][1] if k != "peer"}, dict(b.desc[0][1]), tag)
      self.assertIs(dict(f.pair[1][1]).get("peer"), p.progs[b.c] if b.c != f.c else None, tag)
    self.assertEqual(len(p.dispatched()), sum(op.desc is not None for op in ops) - len(p.fuse), tag)

  @pytest.mark.scheduled_only
  def test_plan_hosts_valid(self):
    """The fusion plan over placements, schedules (stash included: its hosts
    may be in stash mode) and microbatch counts.  Under V the last backward of
    stage 0 is chunk 0's own rs_self (the head finishes first and used to
    take it), and prefetching the head needs only one forward of chunk 0."""
    sch = dsp.sched
    scfg = tiny(layers=4, fsdp=1, ep=2)
    gib = lite_gib(scfg)
    stash_hosts = 0
    for placement in ("circular", "v"):
      for schedule in ("search", "timed", "stash"):
        for M in (2, 4, 8):
          kw = dict(stash="lite", stash_budget_gib=3 * gib) if schedule == "stash" else {}
          p = pipe(scfg, n_micro=M, global_batch=2 * M, schedule=schedule, placement=placement, **kw)
          self.check_plan(p)
          stash_hosts += sum(
              bool(op.stash and (op.pf or op.rs or op.self_pf or op.rs_self is not None)) for op in p.ops()
          )
          if placement == "v":
            self.assertIn(p.last_writer[0], p.rs_self, p.schedule_name)
    self.assertGreater(stash_hosts, 0)
    # rs_self off: every stage's leftovers get a standalone program (check_plan's
    # rules are the step scope's; RepeatScope checks the default's, repeat)
    p = pipe(scfg, n_micro=4, rs_self=False, fsdp_scope="step")
    self.check_plan(p)
    self.assertEqual(p.rs_self, {})
    # 1 to pf_split prefetch hosts: V at M=2 in search's order has one forward of chunk 0
    # before the head's (breadth, the default, runs both first)
    p = pipe(scfg, n_micro=2, global_batch=4, placement="v", schedule="search")
    self.assertEqual([(b, p.pf_n[j]) for j, (b, _) in p.pf.items()], [(3, 1)])
    # every distinct program descriptor traces with the avals precompile gives it
    p = pipe(scfg, n_micro=4, schedule="stash", stash="lite", stash_budget_gib=3 * gib, placement="v")
    keys = list(dict.fromkeys((op.c, op.desc) for op in p.ops() if op.desc is not None))
    for c, desc in keys:
      jax.eval_shape(p.progs[c].program(desc), *p._desc_avals(c, desc))
    self.assertGreater(len(keys), 8)
    self.assertEqual(
        sch.peak_bytes(p.order, p.place, p.modes, {"lite": p.stash_bytes["lite"]}),
        [round(g * 2**30) for g in p.peak_stash_gib()],
    )

  @testing.needs_devices(8, "four stages of fsdp 1 x ep 2")
  def test_sync_stage_reduces_at_its_end(self):
    """A stage whose collectives run synchronously (`sync_collective_stages`:
    its strip holds chip (0,0,0)) other than chunk 0's reduce-scatters every
    chunk in one program after its last backward instead of in its backwards,
    and only that stage's plan changes.  rs_self='first' folds a
    reduce-scatter into its own backward on chunk 0's stage only: the others
    reduce after their last backward.  (Run:
    PipelineXlaKernels.test_sync_stage_run.)"""
    scfg = tiny(layers=8, fsdp=1, ep=2, fsdp_collectives="xla")
    for schedule in ("search", "timed"):
      kw = dict(n_stages=4, n_micro=8, global_batch=16, schedule=schedule)
      plain = pipe(scfg, **kw)
      self.assertEqual(plain.sync_stages, frozenset())  # CPU: no SparseCore to be denied
      with mock.patch.object(dsp, "sync_collective_stages", lambda meshes: frozenset({3})):
        p = pipe(scfg, **kw)
        first = pipe(scfg, rs_self="first", **kw)
        # collective-permute FSDP collectives are async DMAs on any sub-mesh: never synchronous
        self.assertEqual(pipe(dataclasses.replace(scfg, fsdp_collectives="ppermute"), **kw).sync_stages, frozenset())
      for q in (p, first):
        self.check_plan(q)
        self.assertEqual(q.final_slots[3], (0, 1), schedule)
        self.assertEqual(q.n_partial_sq[3], 0, schedule)
        self.assertFalse([j for j, (c, _) in q.rs_at.items() if q.place[c] == 3], schedule)
      # the synchronous stage's plan changes, no other's
      self.assertEqual(
          {j: v for j, v in p.rs_at.items() if p.place[v[0]] != 3},
          {j: v for j, v in plain.rs_at.items() if plain.place[v[0]] != 3},
          schedule,
      )
      # rs_self='first': chunk 0's stage folds its own reduce-scatter as before; on the others the
      # backward that emits the stage's last cotangent carries no reduce-scatter at all
      self.assertTrue(all(first.place[first.order[j][0]] == first.place[0] for j in first.rs_self), schedule)
      self.assertEqual(
          {j: n for j, n in p.rs_self.items() if p.place[p.order[j][0]] == p.place[0]}, first.rs_self, schedule
      )
      if schedule == "search":  # (timed's circular plan folds none at M=8: rs_self is {} under 'all' too)
        self.assertIn(first.last_writer[0], first.rs_self)
        self.assertTrue(set(p.rs_self) - set(first.rs_self), p.rs_self)  # 'all' folds on other stages
      self.assertEqual(
          {j: v for j, v in first.rs_at.items() if first.place[v[0]] == first.place[0]},
          {j: v for j, v in p.rs_at.items() if p.place[v[0]] == p.place[0]},
          schedule,
      )
      for s in (1, 2):
        stop = max(first.last_writer[ch.index] for ch in first.stage_chunks[s])
        self.assertNotIn(stop, first.rs_at, schedule)
        self.assertNotIn(stop, first.rs_self, schedule)
        self.assertTrue(first.final_slots[s], schedule)  # its last chunk reduces after it
    # V placement (rs_reserve on): 'first' keeps the other stages' last backwards free too, and
    # chunk 0's stage its own rs_self
    for schedule in ("search", "timed"):
      v = pipe(scfg, n_stages=4, n_micro=4, global_batch=16, schedule=schedule, placement="v", rs_self="first")
      self.check_plan(v)
      self.assertIn(v.last_writer[0], v.rs_self, schedule)
      for s in range(v.S):
        stop = max(v.last_writer[ch.index] for ch in v.stage_chunks[s])
        if s != v.place[0]:
          self.assertNotIn(stop, v.rs_at, schedule)
          self.assertNotIn(stop, v.rs_self, schedule)
    with self.assertRaisesRegex(ValueError, "rs_self"):
      pipe(scfg, rs_self="some")

  @testing.needs_devices(8, "four stages of fsdp 1 x ep 2")
  def test_channels_link_the_placements_stages(self):
    """An activation channel for every two stages the placement links (chunk
    c's and chunk c+1's, both ways) and none for the others -- under
    --transport ppermute each would be a program to compile, under xfer a
    uuid range -- at 4 stages: circular with one chunk per stage and V link
    neighbours only, circular with two also stage 3 to stage 0.  One process
    hops the gradient norm with device_put: no scalar channels."""
    scfg = tiny(layers=8, fsdp=1, ep=2)
    both = lambda *links: {x for a, b in links for x in ((a, b), (b, a))}
    chain = both((0, 1), (1, 2), (2, 3))
    for kw, want in (
        (dict(chunks_per_stage=1), chain),
        (dict(), chain | both((3, 0))),
        (dict(transport="ppermute"), chain | both((3, 0))),
        (dict(placement="v"), chain),
    ):
      p = pipe(scfg, n_stages=4, n_micro=4, global_batch=8, schedule="gpipe", **kw)
      self.assertEqual(set(p.channels), want, kw)
      self.assertEqual(p.sq_channels, {}, kw)
      kind = transfer.PermuteChannel if kw.get("transport") == "ppermute" else transfer.Channel
      self.assertTrue(all(type(ch) is kind for ch in p.channels.values()), kw)

  @pytest.mark.scheduled_only
  @testing.needs_devices(8, "plans of four stages of fsdp 1 x ep 2, and of two of fsdp 2 x ep 2")
  def test_circular_plans_are_the_first_planners(self):
    """Circular placement keeps the first planner's fusion plans: keeping a stage's last
    backward free for rs_self (`rs_reserve`) is V's rule only -- under
    circular it would move reduce-scatter hosts at config A (timed) and B
    (search and timed), and the stage sumsq's summation order with them.
    Pinned at config A / B dims with the v6e-tile costs (that planner's plans:
    {order index: (chunk, leaves)}, rs_self, final_slots), and held to the
    planner itself (legacy_rs_plan) over a sweep of tiny pipelines."""
    import argparse

    a = argparse.Namespace(
        vocab=32768,
        emb=7168,
        layers=4,
        heads=128,
        q_lora=1536,
        kv_lora=512,
        moe_mlp=2048,
        experts=16,
        topk=8,
        attn="tokamax_splash",
        sa_block=2048,
        sa_block_kv_compute=512,
        cost_estimate=5_000_000_000_000,
        seq=4096,
        weight_dtype="bfloat16",
    )
    cfg = dsp.model_config(a)
    wi, wo = ds_ep.TILES["v6e"](cfg)
    scfg = ds_ep.StageConfig(model=cfg, fsdp=1, ep=2, wi_tiling=wi, wo_tiling=wo)
    costs = dict(F0=24.75, F=22.44, B0=55.84, B=53.10, A=71.46, xfer=1.0)  # V6E_TILES_COSTS
    search_rs = lambda b: {b: (3, 2), b + 2: (3, 2), b + 4: (3, 10), b + 6: (3, 4)}
    want = {  # (schedule, M): (rs_at, rs_self, final_slots)
        ("search", 8): ({**search_rs(42), 55: (2, 1), 57: (2, 1), 58: (2, 1), 59: (2, 13)}, [56, 63], [(), ()]),
        ("timed", 8): ({59: (3, 3), 61: (2, 2), 62: (3, 15), 63: (2, 14)}, [], [(0,), (0,)]),
        ("search", 4): ({**search_rs(22), 27: (2, 1), 29: (2, 1), 30: (2, 1), 31: (2, 13)}, [], [(0,), (0,)]),
        ("timed", 4): ({27: (3, 3), 29: (2, 2), 30: (3, 15), 31: (2, 14)}, [], [(0,), (0,)]),
    }
    got = lambda p: ({j: (c, len(g)) for j, (c, g) in p.rs_at.items()}, sorted(p.rs_self), p.final_slots)
    for (schedule, M), plan in want.items():
      p = dsp.Pipeline(
          scfg,
          n_stages=2,
          chunks_per_stage=2,
          n_micro=M,
          global_batch=2 * M,
          seq=4096,
          schedule=schedule,
          layout="fsdp_on_chip",
          costs=costs,
      )
      self.assertEqual(got(p), plan, (schedule, M))
      self.check_plan(p)
      if schedule == "timed":
        # the rule itself, asked for: each stage's last backward folds its own
        # reduce-scatter, and the finishing chunk's rides in one host
        q = dsp.Pipeline(
            scfg,
            n_stages=2,
            chunks_per_stage=2,
            n_micro=M,
            global_batch=2 * M,
            seq=4096,
            schedule=schedule,
            layout="fsdp_on_chip",
            costs=costs,
            rs_reserve=True,
        )
        self.assertEqual(q.order, p.order)
        self.assertEqual(sorted(q.rs_self), sorted(plan[0])[-2:])
        self.assertEqual(q.final_slots, [(), ()])
        self.check_plan(q)
    # the first planner over tiny circular pipelines (98 of these plans moved
    # when the rule applied to circular too)
    n = 0
    for S, V, L, fsdp in ((2, 2, 4, 1), (2, 1, 4, 1), (4, 1, 4, 1), (2, 2, 4, 2), (4, 2, 8, 1)):
      scfg = tiny(layers=L, fsdp=fsdp, ep=2)
      for M in (1, 2, 3, 4, 6, 8):  # M = 1 at V > 1: the update gathers chunk S (pf_fallback)
        for schedule in ("breadth", "search", "timed", "1f1b", "gpipe"):
          for rs_self in (True, False):
            p = dsp.Pipeline(
                scfg,
                n_stages=S,
                chunks_per_stage=V,
                n_micro=M,
                global_batch=2 * fsdp * M,
                seq=256,
                schedule=schedule,
                rs_self=rs_self,
            )
            tag = (S, V, fsdp, M, schedule, rs_self)
            self.assertEqual((p.rs_at, sorted(p.rs_self), p.final_slots, p.n_partial_sq), legacy_rs_plan(p), tag)
            n += 1
    print(f"{n} circular plans are the first planner's")

  @pytest.mark.scheduled_only
  def test_stash_budget_respected(self):
    """The stash schedule's live stash never exceeds the budget on any stage
    (`peak_bytes` walking the order), nor a chunk its cap; no budget, no
    stash; a V placement's stage 0 stashes only chunk 0 (chunk 3 is the head)."""
    sch = dsp.sched
    scfg = tiny(layers=4, fsdp=1, ep=2)
    gib = lite_gib(scfg, n_micro=8, global_batch=16)
    for placement in ("circular", "v"):
      for sets in (0, 1, 2.5, 4, 16):
        p = pipe(
            scfg,
            n_micro=8,
            global_batch=16,
            schedule="stash",
            stash="lite",
            stash_budget_gib=sets * gib,
            placement=placement,
        )
        budget = int(sets * gib * 2**30)
        peak = sch.peak_bytes(p.order, p.place, p.modes, {"lite": p.stash_bytes["lite"]})
        self.assertTrue(all(b <= budget for b in peak), (placement, sets, peak, budget))
        if sets < 1 or sets >= 4:
          self.assertEqual(bool(p.modes), sets >= 1, (placement, sets))
        self.assertTrue(all(c != 3 for c, _ in p.modes))
        sch.validate(p.order, p.place, p.M, modes=p.modes)
        # the step's peak grows by more than the live sets: each stash
        # backward's extra temporaries (sched.STASH_BWD_TEMP) come on top
        live, grow = p.peak_stash_gib(), p.peak_stash_gib(temps=True)
        extra = sch.STASH_BWD_TEMP["lite"] * gib
        for g, t in zip(live, grow):
          self.assertTrue(g <= t <= g + extra + 1e-9 and (t > g) == (g > 0), (placement, sets, live, grow))
    p = pipe(
        scfg, n_micro=8, global_batch=16, schedule="stash", stash="lite", stash_budget_gib=16 * gib, stash_caps=[1, 0, 2]
    )
    live, peak = collections.Counter(), collections.Counter()
    for c, k, m in p.order:
      if (c, m) in p.modes:
        live[c] += 1 if k == "F" else -1
        peak[c] = max(peak[c], live[c])
    self.assertEqual(dict(peak), {0: 1, 2: 2})
    with self.assertRaisesRegex(ValueError, "needs schedule stash"):
      pipe(scfg, stash="lite")

  def test_parity_budget_from_the_command_line(self):
    """ds_ep_parity.build: a preset's stash budget in sets (small-v6e-stash's
    three) gives way to --stash-budget-gib, and giving both is an error."""
    from maxtext.experimental.mpmd.jax import ds_ep_parity as par

    par.PRESETS["tiny-stash"] = dict(
        par.PRESETS["tiny"], schedule="stash", stash="lite", stash_sets=3, **testing.stage_axes()
    )
    try:
      p = par.build("tiny-stash", random_routing=True)
      b = p.stash_bytes["lite"][0] / 2**30
      self.assertAlmostEqual(p.stash_budget_gib, 3 * b)
      p = par.build("tiny-stash", random_routing=True, stash_budget_gib=0.5 * b)
      self.assertEqual((p.stash_budget_gib, p.modes), (0.5 * b, {}))
      p = par.build("tiny-stash", random_routing=True, stash_sets=1)
      self.assertAlmostEqual(p.stash_budget_gib, b)
      with self.assertRaisesRegex(ValueError, "stash budget once"):
        par.build("tiny-stash", random_routing=True, stash_budget_gib=1.0, stash_sets=2)
    finally:
      del par.PRESETS["tiny-stash"]

  def test_parity_budget_in_sets_with_pairs(self):
    """ds_ep_parity.build: a stash budget in sets under --schedule interleaved with F&B pairs (--pair-stages,
    --pair-gain) sizes a set on the same pipeline without stash under search, which runs no pairs -- and the pair
    flags with it, which build refuses outside interleaved -- and builds the paired run on that budget."""
    from maxtext.experimental.mpmd.jax import ds_ep_parity as par

    kw = dict(schedule="interleaved", stash="lite", **testing.stage_axes())
    for pairs in (dict(pair_stages="all"), dict(pair_stages="all", pair_gain=1.5)):
      with self.subTest(**pairs):
        p = par.build("tiny4", random_routing=True, stash_sets=1, **kw, **pairs)
        self.assertEqual((p.schedule, p.pair_stages), ("interleaved", None))  # None: pairs on every stage
        self.assertTrue(p.fuse)
        self.assertEqual(p.pair_gain, pairs.get("pair_gain", p.pair_gain))
        self.assertAlmostEqual(p.stash_budget_gib, p.stash_bytes["lite"][0] / 2**30)

  def test_parity_ladder_skips_infeasible_interleaved_rungs(self):
    """ds_ep_parity drops an interleaved rung its preset cannot run -- one
    chunk per stage, V placement, M not a multiple of S -- and a rung that
    names pair stages for another schedule before anything runs, instead of
    aborting the ladder when the rung builds."""
    from maxtext.experimental.mpmd.jax import ds_ep_parity as par

    spec = "circular:search:none,circular:interleaved:none,v:interleaved:none,circular:interleaved:lite"
    kept = lambda vv, mb, stages: [
        (r["placement"], r["schedule"], r["stash"]) for r in par.parse_rungs(spec, vv, mb, stages)
    ]
    self.assertEqual(kept(1, 2, 4), [("circular", "search", "none")])  # small-pp4
    self.assertEqual(kept(2, 6, 4), [("circular", "search", "none")])
    self.assertEqual(
        kept(2, 8, 4),
        [("circular", "search", "none"), ("circular", "interleaved", "none"), ("circular", "interleaved", "lite")],
    )  # small-pp4-v2
    paired = "circular:interleaved:none:1,circular:search:none:1,v:timed:none:all"
    self.assertEqual([r["schedule"] for r in par.parse_rungs(paired, 2, 8, 4)], ["interleaved"])
    self.assertEqual(par.parse_rungs(paired, 2, 8, 4)[0]["pair_stages"], "1")

  def test_default_costs_follow_the_device_and_the_tiles(self):
    """TPU7x costs off a v6e; on one the table measured with the tiles the
    pipeline runs (ds_ep.TILES, at the benchmark's emb 7168 / moe_mlp 2048):
    V6E_TILES_COSTS for 'v6e' and for 'clamped' (unmeasured; unpadded like
    'v6e', see default_costs), V6E_COSTS for any other (padded tiles' too)."""
    sched = dsp.sched
    cfg = DeepSeekConfig(emb_dim=7168, moe_mlp_dim=2048)
    per = {
        name: ds_ep.StageConfig(model=cfg, wi_tiling=t[0], wo_tiling=t[1])
        for name, t in ((n, ds_ep.TILES[n](cfg)) for n in ds_ep.TILES)
    }
    other = ds_ep.StageConfig(model=cfg, wi_tiling=TILE, wo_tiling=TILE)
    padded = (512, cfg.emb_dim, 512) * 3
    with warnings.catch_warnings():
      warnings.simplefilter("ignore")  # padded tiles: StageConfig warns
      pad = ds_ep.StageConfig(model=cfg, wi_tiling=padded, wo_tiling=padded)
    self.assertIs(dsp.default_costs("cpu", per["v6e"]), sched.TPU7X_COSTS)
    self.assertIs(dsp.default_costs("TPU7x", per["clamped"]), sched.TPU7X_COSTS)
    self.assertIs(dsp.default_costs("TPU v6 lite", other), sched.V6E_COSTS)
    self.assertIs(dsp.default_costs("TPU v6 lite", pad), sched.V6E_COSTS)
    self.assertIs(dsp.default_costs("TPU v6 lite", per["v6e"]), sched.V6E_TILES_COSTS)
    self.assertIs(dsp.default_costs("TPU v6 lite", per["clamped"]), sched.V6E_TILES_COSTS)
    self.assertIs(dsp.default_costs("TPU v6 lite", ds_ep.StageConfig(model=cfg)), sched.V6E_TILES_COSTS)
    # batch split's split_dw 'acc' caps the presets' wi dW tm at 256: still the presets' table
    split = ds_ep.StageConfig(model=cfg, **NATIVE_SPLIT)
    self.assertEqual(split.wi_tiling[6], 256)
    self.assertIs(dsp.default_costs("TPU v6 lite", split), sched.V6E_TILES_COSTS)
    # on Lineage's layers no tiling is capped (nor used): the presets' table
    lin = ds_ep.StageConfig(model=cfg, batch_split=True, shard_mode="explicit", random_routing=False)
    self.assertEqual(lin.wi_tiling, per["clamped"].wi_tiling)
    self.assertIs(dsp.default_costs("TPU v6 lite", lin), sched.V6E_TILES_COSTS)

  @pytest.mark.scheduled_only
  def test_pair_plans_valid(self):
    """Interleaved 1F1B's pairs with stash sets on its fixed order at M = 4 and 8, paired on every stage and on
    stage 1 (`check_plan`: no pair hosts a collective, a pair's program is its two ops' parts): the stash modes are
    `stash_modes`' under the budget, and every distinct program a step dispatches, pairs included, traces with the
    avals precompile gives it.  A custom order with the same pairs (`fuse`, from JSON too) plans the same; and what
    the constructor refuses: pair stages out of range, or given to any schedule but interleaved."""
    sch = dsp.sched
    scfg = tiny(layers=4, fsdp=1, ep=2)
    gib = lite_gib(scfg)
    for M in (4, 8):
      for ps in ("all", (1,)):
        p = pipe(
            scfg,
            n_micro=M,
            global_batch=2 * M,
            schedule="interleaved",
            pair_stages=ps,
            stash="lite",
            stash_budget_gib=2 * gib,
        )
        self.check_plan(p)
        self.assertTrue(p.fuse and p.modes)
        self.assertTrue(all(g <= 2 * gib + 1e-9 for g in p.peak_stash_gib()))
        self.assertEqual(
            p.modes, sch.stash_modes(p.order, p.place, {"lite": p.stash_bytes["lite"]}, int(2 * gib * 2**30))
        )
        if M == 4 and ps == "all":
          keys = list(dict.fromkeys(p.dispatched()))
          self.assertTrue([d for _, d in keys if any(k == "B" for k, _ in d[1:])])  # the pair programs
          for c, desc in keys:
            jax.eval_shape(p.progs[c].program(desc), *p._desc_avals(c, desc))
    # None, the flag left out, is interleaved's default: no pairs
    self.assertEqual(
        [dsp.parse_pair_stages(x) for x in (None, "all", "none", "", "1", "0,1")], [None, "all", (), (), (1,), (0, 1)]
    )
    with self.assertRaisesRegex(ValueError, r"pair_stages \(2,\): stages are 0\.\.1"):
      pipe(scfg, schedule="interleaved", pair_stages=(2,))
    for schedule in ("search", "stash", None):
      with self.subTest(schedule=schedule), self.assertRaisesRegex(ValueError, "only schedule 'interleaved' pairs"):
        pipe(scfg, schedule=schedule, pair_stages="all")
    with self.assertRaisesRegex(ValueError, "custom order"):
      pipe(scfg, fuse={3})
    with self.assertRaisesRegex(ValueError, "needs schedule stash or interleaved"):
      pipe(scfg, schedule="timed", stash="lite")
    p = pipe(scfg, schedule="interleaved", pair_stages="all")
    j = min(p.fuse)
    with self.assertRaises(sch.ScheduleError):  # the pair's B is not the next op
      pipe(scfg, schedule=p.order, fuse={j - 1})
    q = pipe(scfg, schedule=[list(a) for a in p.order], fuse=p.fuse, rs_reserve=p.rs_reserve)  # as from JSON
    plan = lambda p: (
        p.order,
        p.fuse,
        p.pf,
        p.rs_at,
        p.rs_self,
        p.final_slots,
        [(op.j, op.desc, op.pair is not None) for op in p.ops()],
    )
    self.assertEqual(plan(q), plan(p))

  def test_interleaved_plans_valid(self):
    """Megatron's interleaved 1F1B as Pipeline builds it at M = 2, 4, 8 (M = S:
    every forward in the first rank's warmup), remat and with a budget of two
    stash sets: a legal plan (`check_plan`) in which every stage's last
    gradient write reduces its own gradient, so no stage ends on a standalone
    reduce-scatter under the per-step reduce (`rs_reserve`); the budget's stash
    modes on the fixed order, binding; and what the constructor refuses."""
    sch = dsp.sched
    scfg = tiny(layers=4, fsdp=1, ep=2)
    gib = lite_gib(scfg)
    for M in (2, 4, 8):
      for stash in (False, True):
        kw = dict(stash="lite", stash_budget_gib=2 * gib) if stash else {}
        p = pipe(scfg, n_micro=M, global_batch=2 * M, schedule="interleaved", **kw)
        tag = f"M={M} stash={stash}"
        self.check_plan(p)
        self.assertFalse(p.fuse, tag)
        self.assertTrue(p.rs_reserve, tag)
        self.assertEqual(p.final_slots, [(), ()], tag)
        for s in range(p.S):  # chunk s writes its stage's last gradient
          self.assertIn(p.last_writer[s], p.rs_self, tag)
        self.assertEqual(bool(p.modes), stash, tag)
        self.assertTrue(all(g <= 2 * gib + 1e-9 for g in p.peak_stash_gib()), tag)
        if stash:
          self.assertEqual(
              p.modes, sch.stash_modes(p.order, p.place, {"lite": p.stash_bytes["lite"]}, int(2 * gib * 2**30)), tag
          )
          self.assertLess(len(p.modes), (p.C - 1) * M, tag)  # the budget binds
    q = pipe(
        scfg,
        n_micro=8,
        global_batch=16,
        schedule="interleaved",
        stash="lite",
        stash_budget_gib=2 * gib,
        stash_caps=[1, 0],
    )
    self.assertEqual(
        q.modes,
        sch.stash_modes(q.order, q.place, {"lite": q.stash_bytes["lite"]}, int(2 * gib * 2**30), [1, 0], policy="lite"),
    )
    self.assertEqual({c for c, _ in q.modes}, {2})  # a chunk left off the caps is uncapped here
    with self.assertRaisesRegex(ValueError, "placement 'circular'"):
      pipe(scfg, schedule="interleaved", placement="v")
    with self.assertRaisesRegex(ValueError, "multiple of n_stages"):
      pipe(scfg, n_micro=3, global_batch=6, schedule="interleaved")
    with self.assertRaisesRegex(ValueError, "chunks_per_stage >= 2"):
      pipe(scfg, chunks_per_stage=1, schedule="interleaved")
    # Megatron's microbatch groups (interleave_group): groups of 4 at S = 2 are a legal plan, rank 0 opens on chunk
    # 0's first four microbatches, and the name says so; only the interleaved schedule takes a group, and M must be
    # a multiple of it
    g = pipe(scfg, n_micro=8, global_batch=16, schedule="interleaved", interleave_group=4)
    self.check_plan(g)
    self.assertIn("groups of 4", g.schedule_name)
    self.assertEqual([a for a in g.order if g.place[a[0]] == 0][:4], [(0, "F", i) for i in range(4)])
    self.assertNotEqual(g.order, pipe(scfg, n_micro=8, global_batch=16, schedule="interleaved").order)
    with self.assertRaisesRegex(ValueError, "interleave_group"):
      pipe(scfg, n_micro=8, global_batch=16, schedule="breadth", interleave_group=4)
    with self.assertRaisesRegex(ValueError, "multiple of"):
      pipe(scfg, n_micro=6, global_batch=12, schedule="interleaved", interleave_group=4)

  @pytest.mark.scheduled_only
  def test_interleaved_pair_plans_valid(self):
    """Interleaved 1F1B with its steady state's F&B pairs (pair_stages 'all' or one stage) as Pipeline builds it at
    M = 4 and 8, with recompute and with saved residuals: a legal plan (`check_plan`: no pair hosts a collective, a
    pair's program is its two ops' parts) holding the streams' pairs (sched.megatron_interleaved), each stage's op
    sequence and the fusion plan, op by op, the unpaired order's -- every gather, reduce-scatter and rs_self is on
    an unpaired op either way -- and a name that says so; pair_stages None (the default) and () are the unpaired
    order itself.  Every distinct program a paired step dispatches traces with the avals precompile gives it.  From
    the command line --pair-stages pairs it, its absence does not (under --platform gpu's defaults neither); any
    other schedule refuses --pair-stages and --pair-gain."""
    sch = dsp.sched
    by_op = lambda p, d: {p.order[j]: v for j, v in d.items()}
    plan = lambda p: (
        by_op(p, p.pf),
        by_op(p, p.rs_at),
        by_op(p, p.rs_self),
        p.final_slots,
        p.order[p.self_pf_at],
        p.gather_slots,
    )
    pairs = lambda p: sorted((p.order[j], p.order[j + 1]) for j in p.fuse)
    for save in (False, True):
      scfg = tiny(layers=4, fsdp=1, ep=2, **(dict(save_residuals=True, layer_tree="per_layer") if save else {}))
      for M in (4, 8):
        ref = pipe(scfg, n_micro=M, global_batch=2 * M, schedule="interleaved")
        self.assertEqual((ref.fuse, ref.pair_stages), (frozenset(), ()))
        self.assertNotIn("pairs", ref.schedule_name)
        none = pipe(scfg, n_micro=M, global_batch=2 * M, schedule="interleaved", pair_stages=())
        self.assertEqual((none.order, none.fuse, none.schedule_name), (ref.order, ref.fuse, ref.schedule_name))
        for ps in ("all", (1,), (0,)):
          tag = f"save={save} M={M} pair_stages={ps}"
          p = pipe(scfg, n_micro=M, global_batch=2 * M, schedule="interleaved", pair_stages=ps)
          self.check_plan(p)
          streams = sch.megatron_interleaved(2, 2, M, pair_stages=None if ps == "all" else ps)
          self.assertEqual(pairs(p), sorted(it for st in streams for it in st if isinstance(it[0], tuple)), tag)
          self.assertEqual(len(p.fuse), n_pairs(streams), tag)
          self.assertTrue(p.fuse, tag)
          self.assertEqual(stage_seqs(p), stage_seqs(ref), tag)
          self.assertEqual(plan(p), plan(ref), tag)
          on = "every stage" if ps == "all" else f"stages {list(ps)}"
          self.assertIn(f"pairs {len(p.fuse)} ({on}, gain 0 ms)", p.schedule_name, tag)
          progs, _ = p.dispatches()
          self.assertEqual(progs, ref.dispatches()[0] - len(p.fuse), tag)
          if save and M == 4 and ps == "all":
            for c, desc in dict.fromkeys(p.dispatched()):
              jax.eval_shape(p.progs[c].program(desc), *p._desc_avals(c, desc))
    ap = dsp.make_parser()
    base = TINY_ARGS + ["--vv", "2", "--layers", "4", "--mb", "4", "--gbs", "8", "--schedule", "interleaved"]
    for extra, want in (
        ([], 0),
        (["--platform", "gpu"], 0),
        (["--pair-stages", "none"], 0),
        (["--pair-stages", "all"], 6),
        (["--pair-stages", "1"], 2),
        (["--pair-stages", "all", "--pair-gain", "2"], 6),
    ):
      with self.subTest(extra=extra):
        a = ap.parse_args(base + extra)
        self.assertEqual(len(dsp.build(a).fuse), want)
    for extra in (["--pair-stages", "all"], ["--pair-gain", "2"]):
      for schedule in ([], ["--schedule", "search"]):
        with (
            self.subTest(extra=extra, schedule=schedule),
            self.assertRaisesRegex(ValueError, r"^--pair-stages / --pair-gain: .*no other schedule runs"),
        ):
          dsp.build(ap.parse_args(base[:-2] + schedule + extra))

  @pytest.mark.scheduled_only
  def test_interleave_group_trains_the_same(self):
    """An interleaved order with microbatch groups of 4 against groups of S = 2 (`mode_run`): every gradient leaf
    and the loss bit for bit -- a group moves when each chunk runs, never the order of a chunk's microbatches (FIFO,
    which `sched.validate` holds every order to), so every gradient adds in the same order -- and two training steps
    to rounding: the reduce-scatters regroup too, and a stage's sumsq, the sum of its groups' partial sums, moves in
    the last bit for some inits -- this one among them on jax 0.11.1 with XLA:CPU's YNNPACK fusions off (XLA_FLAGS).
    Against the monolith: test_interleave_group_matches_the_reference."""
    k = dict(n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256, schedule="interleaved")
    p = dsp.Pipeline(tiny_xla(layers=4, fsdp=1, ep=2), interleave_group=4, **k)
    q = dsp.Pipeline(tiny_xla(layers=4, fsdp=1, ep=2), **k)
    self.assertNotEqual(p.order, q.order)
    self.assertNotEqual(sorted(p.rs_at.values()), sorted(q.rs_at.values()))  # the reduce-scatters regroup
    assert_same_run(self, mode_run(p, 1, 3), mode_run(q, 1, 3), "groups of 4 vs groups of S", regrouped=True)

  @pytest.mark.scheduled_only
  def test_interleave_group_matches_the_reference(self):
    """Megatron's interleaved order in microbatch groups of 4, two of them at M = 8, against the monolith: the loss
    and every gradient leaf to fp32 rounding.  test_interleave_group_trains_the_same holds groups of S to groups of 4
    bit for bit, which cannot show a fault the two orders share (say in the reduce-scatter each stage folds into
    chunk s's last backward, as both do); this can.  One row a device a microbatch: two took a quarter longer (CPU,
    single-core, on 4 devices: 183 s against 147 s), the eight microbatches' compute in the pipeline and the
    monolith alike."""
    p = dsp.Pipeline(
        tiny_xla(layers=4, **testing.stage_axes()),
        n_stages=2,
        chunks_per_stage=2,
        n_micro=8,
        global_batch=stage_rows(32),
        seq=256,
        schedule="interleaved",
        interleave_group=4,
    )
    compare_with_reference(self, p, True, loss_tol=1e-5, grad_tol=1e-4, sq_tol=1e-4)

  def test_pair_schedules_at_config_a(self):
    """Config A's dims and v6e-tile costs (pair gain 1.9 ms, the table's):
    interleaved 1F1B runs 18 pair programs paired on every stage (12 on stage
    0, 6 on stage 1), 6 when only stage 1 pairs, and its simulated loop is
    `merge`'s (at 1.9 ms a pair does not pay: unpaired is faster); rs_reserve
    (its default: no earlier plan to keep) folds each stage's last
    reduce-scatter into its last backward instead of ending the step with a
    standalone one; with 'lite' stash at 4.5 GiB its live sets stay within
    the budget.  Nothing is compiled."""
    import argparse

    sch = dsp.sched
    a = argparse.Namespace(
        vocab=32768,
        emb=7168,
        layers=4,
        heads=128,
        q_lora=1536,
        kv_lora=512,
        moe_mlp=2048,
        experts=16,
        topk=8,
        attn="tokamax_splash",
        sa_block=2048,
        sa_block_kv_compute=512,
        cost_estimate=5_000_000_000_000,
        seq=4096,
        weight_dtype="bfloat16",
    )
    cfg = dsp.model_config(a)
    wi, wo = ds_ep.TILES["v6e"](cfg)
    scfg = ds_ep.StageConfig(model=cfg, fsdp=1, ep=2, wi_tiling=wi, wo_tiling=wo)
    tiles, circ = sch.V6E_TILES_COSTS, sch.placement(2, 2)
    k = dict(
        n_stages=2, chunks_per_stage=2, n_micro=8, global_batch=16, seq=4096, layout="fsdp_on_chip", costs=dict(tiles)
    )
    sim = lambda p: sch.timed_simulate(
        p.order, p.place, tiles, 1.0, fuse_last=True, modes=p.modes, fuse=p.fuse, pair_gain=p.pair_gain
    )[0]
    mk = {}
    for ps, want in (("all", (12, 6)), ((1,), (0, 6)), ((), (0, 0))):
      p = dsp.Pipeline(scfg, schedule="interleaved", pair_stages=ps, **k)
      self.check_plan(p)
      self.assertEqual(p.pair_gain, 1.9)
      per = collections.Counter(p.place[p.order[j][0]] for j in p.fuse)
      self.assertEqual((per[0], per[1]), want)
      mk[ps] = sim(p)
      streams = sch.megatron_interleaved(2, 2, 8, pair_stages=None if ps == "all" else ps)
      self.assertAlmostEqual(mk[ps], sch.merge(streams, circ, tiles, 1.0, 1.9, n_micro=8)[2], places=6)
      self.assertIn(f"sim={mk[ps]:.1f}", p.schedule_name)
    self.assertLess(mk[()], mk[(1,)])  # at 1.9 ms a pair does not pay
    p = dsp.Pipeline(scfg, schedule="interleaved", pair_stages="all", **k)
    self.assertTrue(p.rs_reserve)
    self.assertEqual((len(p.rs_self), p.final_slots), (2, [(), ()]))
    q = dsp.Pipeline(scfg, schedule="interleaved", pair_stages="all", rs_reserve=False, **k)
    self.check_plan(q)
    self.assertEqual((q.order, q.fuse), (p.order, p.fuse))
    self.assertEqual((len(q.rs_self), q.final_slots), (0, [(0,), (0,)]))  # two standalone RS
    self.assertEqual(p.dispatches()[0], q.dispatches()[0] - 2)
    p = dsp.Pipeline(scfg, schedule="interleaved", pair_stages=(1,), stash="lite", stash_budget_gib=4.5, **k)
    self.check_plan(p)
    self.assertTrue(p.modes)
    self.assertTrue(all(g <= 4.5 for g in p.peak_stash_gib()))
    self.assertLess(sim(p), mk[(1,)])
    print(f"config A: interleaved {mk}, + lite 4.5 GiB {sim(p):.1f}")

  def test_dry_run_config_and_summary(self):
    """`main --dry-run` at config A's dims: run.json's config records the
    placement `--placement` defaulted to (circular), the schedule and scope
    the pipeline resolved (`resolved_config`),
    and the summary says what a pair program holds -- no FSDP collective,
    unless --grad-reduce microbatch has every backward, a pair's too,
    reduce-scatter its own gradient.  Nothing is compiled."""
    base = [
        "--fsdp",
        "1",
        "--ep",
        "2",
        "--experts",
        "16",
        "--gbs",
        "16",
        "--mb",
        "8",
        "--layout",
        "fsdp_on_chip",
        "--tiles",
        "v6e",
        "--costs",
        "v6e_tiles",
        "--dry-run",
    ]
    for schedule in ("search", "interleaved"):
      out = dsp.main(base + ["--schedule", schedule])
      self.assertEqual(out["config"]["placement"], "circular", schedule)
      self.assertIn("placement circular;", out["summary"])
    self.assertEqual(dsp.main(base + ["--placement", "v"])["config"]["placement"], "v")
    for more, want in (
        ([], ("circular", "breadth", "repeat")),
        (["--schedule", "search"], ("circular", "search", "step")),
    ):
      rec = dsp.main(base + more)["config"]
      self.assertEqual((rec["placement"], rec["schedule"], rec["fsdp_scope"]), want, more)
    paired = ["--schedule", "interleaved", "--pair-stages", "all"]
    step = dsp.main(base + paired)["summary"]
    mb = dsp.main(base + paired + ["--grad-reduce", "microbatch"])["summary"]
    n = n_pairs(dsp.sched.megatron_interleaved(2, 2, 8, pair_stages=None))
    self.assertIn(f"F&B pairs: {n} programs", step)
    self.assertIn("no pair hosts an FSDP collective", step)
    self.assertIn(f"F&B pairs: {n} programs", mb)
    self.assertNotIn("no pair hosts an FSDP collective", mb)
    self.assertIn("every backward, a pair's too, reduce-scatters its own microbatch gradient", mb)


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


# --------------------------------------------------- devices and meshes
@dataclasses.dataclass(frozen=True)
class FakeTpu:
  """A TPU device as stage_meshes and sync_collective_stages see it (and
  mesh_utils' topology-aware mesh: coords, core_on_chip, device_kind)."""

  id: int
  coords: tuple
  process_index: int
  core_on_chip: int = 0
  platform: str = "tpu"
  device_kind: str = "TPU v6 lite"


def fake_v6e(x=16, y=16):
  """A v6e slice of x by y chips, one device per chip and a host per 2x2
  chips, hosts row-major and device ids host by host as on the slice:
  v6e-256 by default."""
  devs = []
  for hy in range(y // 2):
    for hx in range(x // 2):
      for cy in range(2):
        for cx in range(2):
          devs.append(FakeTpu(id=len(devs), coords=(2 * hx + cx, 2 * hy + cy, 0), process_index=hy * (x // 2) + hx))
  return devs


@testing.needs_devices(4)
class Validation(unittest.TestCase):
  """Options are checked where they are given: nothing compiles here."""

  @testing.needs_devices(4)
  def test_save_residuals_refusal_says_what_to_set(self):
    """--save-residuals on with what its saved-residual forward does not run -- stacked expert reads (the default
    --expert-weights stacked on a stacked layer tree), the routed-bias update, the sequence-wise aux loss -- is
    refused naming each with the setting to change (the message once read as if --expert-weights sliced were the
    trouble); --expert-weights sliced or --layer-tree per_layer builds."""
    ap = dsp.make_parser()
    base = TINY_ARGS + ["--save-residuals", "on"]
    stacked = (
        r"stacked expert reads -- the routed experts' weights read in place from the chunk's stacked layer leaves, "
        r"expert_weights 'stacked' \(the default\) on layer_tree 'stacked': set expert_weights 'sliced' "
        r"\(--expert-weights sliced\) or layer_tree 'per_layer' \(--layer-tree per_layer\)"
    )
    with self.assertRaisesRegex(
        ValueError, r"^chunk 0: save_residuals \(--save-residuals on\) does not support " + stacked + "$"
    ):
      dsp.build(ap.parse_args(base))
    bias = r"the routed-bias update's expert counts \(routed_bias_update_rate > 0\): set it to 0 \(--bias-update-rate 0\)"
    aux = r"the sequence-wise aux loss \(load_balance_loss_weight > 0\): set it to 0 \(--lb-loss-weight 0\)"
    for extra, want in (
        (["--routed-bias", "on", "--bias-update-rate", "0.001"], f"{stacked}; nor {bias}$"),
        (["--lb-loss-weight", "0.01"], f"{stacked}; nor {aux}$"),
        (["--layer-tree", "per_layer", "--lb-loss-weight", "0.01"], f"does not support {aux}$"),
    ):
      with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, want):
        dsp.build(ap.parse_args(base + extra))
    for fix in (["--expert-weights", "sliced"], ["--layer-tree", "per_layer"]):
      with self.subTest(fix=fix):
        self.assertTrue(dsp.build(ap.parse_args(base + fix)).scfg.save_residuals)

  def test_unknown_names_are_rejected(self):
    for kw in (
        dict(fsdp_collectives="all_gather"),
        dict(fsdp_collectives="sparsecore"),
        dict(ep_collectives="sparsecore"),
        dict(gmm_impl="tokamax"),
    ):
      with self.subTest(**kw), self.assertRaises(ValueError):
        tiny(**kw)

  def test_ppermute_needs_size_two_axes(self):
    with self.assertRaises(ValueError):
      tiny(layers=4, fsdp=4, ep=1)
    with self.assertRaises(ValueError):
      tiny(layers=4, fsdp=1, ep=4, fsdp_collectives="xla", ep_collectives="ppermute")

  @testing.needs_devices(4)
  def test_pipeline_level_choices(self):
    """'auto' (EP) is Pipeline's to resolve per stage: a stage program
    refuses it rather than silently running the lax collectives.  Off TPU
    nothing is offloaded, so it resolves to the collective-permutes."""
    scfg = tiny(ep_collectives="auto", **testing.stage_axes())
    with self.assertRaises(ValueError):
      ds_ep.ChunkPrograms(scfg, None, None, 4, 256, 1.0)
    with self.assertRaises(ValueError):
      ds_ep.StagePrograms(scfg, [], None)
    p = dsp.Pipeline(
        tiny_xla(ep_collectives="auto", **testing.stage_axes()),
        n_stages=2,
        chunks_per_stage=1,
        n_micro=2,
        global_batch=8,
        seq=256,
        overlap=False,
    )
    self.assertEqual({(c.fsdp_collectives, c.ep_collectives) for c in p.stage_scfg}, {("ppermute", "ppermute")})
    # one EP flavour per stage, whatever scfg.ep_collectives says (--ep-collectives ppermute,xla)
    kw = dict(n_stages=2, chunks_per_stage=1, n_micro=2, global_batch=8, seq=256, overlap=False)
    for ep_coll in ("auto", "xla"):
      p = dsp.Pipeline(
          tiny_xla(ep_collectives=ep_coll, **testing.stage_axes()), stage_ep_collectives=["ppermute", "xla"], **kw
      )
      self.assertEqual([c.ep_collectives for c in p.stage_scfg], ["ppermute", "xla"])
    for bad in (["ppermute"], ["ppermute", "auto"], ["xla"] * 3):
      with self.subTest(stage_ep_collectives=bad), self.assertRaises(ValueError):
        dsp.Pipeline(tiny_xla(**testing.stage_axes()), stage_ep_collectives=bad, **kw)
    with self.assertRaisesRegex(ValueError, "ep == 2"):
      dsp.Pipeline(tiny_xla(fsdp=2, ep=1, fsdp_collectives="xla"), stage_ep_collectives=["ppermute"] * 2, **kw)
    for arg in ("auto", "xla", "ppermute", "ppermute,xla", "xla,xla,ppermute,xla"):
      self.assertEqual(dsp.ep_collectives_arg(arg), arg)
    for arg in ("sparsecore", "auto,xla", "ppermute,", ""):
      with self.subTest(arg=arg), self.assertRaises(argparse.ArgumentTypeError):
        dsp.ep_collectives_arg(arg)

  def test_shard_mode(self):
    """shard_mode is auto or explicit, explicit only with grad_reduce='step'
    (its unreduced accumulator holds a step's per-device partials);
    --shard-mode reaches the StageConfig through `build`, explicit gives the
    stage meshes Explicit axes (auto leaves them as they are), and the plan
    fingerprint and the summary tell the modes apart -- the plan itself is
    the same."""
    with self.assertRaisesRegex(ValueError, "shard_mode must be one of"):
      tiny_xla(shard_mode="manual")
    with self.assertRaisesRegex(ValueError, "needs grad_reduce='step'"):
      tiny_xla(shard_mode="explicit", grad_reduce="microbatch")
    # a one-device stage: jax lowers its shard_maps inline, which refuses unreduced outputs
    with self.assertRaisesRegex(ValueError, "more than one device"):
      tiny_xla(shard_mode="explicit", fsdp=1, ep=1)
    for fsdp, ep in ((1, 2), (2, 1)):
      self.assertEqual(tiny_xla(shard_mode="explicit", fsdp=fsdp, ep=ep).shard_mode, "explicit")
    ap = dsp.make_parser()
    with self.assertRaisesRegex(ValueError, "more than one device"):  # TINY_ARGS' fsdp 1, and ep 1
      dsp.build(ap.parse_args(TINY_ARGS + ["--ep", "1", "--shard-mode", "explicit"]))
    self.assertEqual(ap.parse_args(TINY_ARGS).shard_mode, "auto")
    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
      ap.parse_args(TINY_ARGS + ["--shard-mode", "manual"])
    p, q = (dsp.build(ap.parse_args(TINY_ARGS + ["--shard-mode", m])) for m in ("auto", "explicit"))
    self.assertEqual((p.scfg.shard_mode, q.scfg.shard_mode), ("auto", "explicit"))
    Ex, Au = jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto
    self.assertEqual(({m.axis_types for m in p.meshes}, {m.axis_types for m in q.meshes}), ({(Au, Au)}, {(Ex, Ex)}))
    self.assertEqual([m.devices.tolist() for m in p.meshes], [m.devices.tolist() for m in q.meshes])
    plan = lambda r: (r.order, r.pf, r.rs_at, r.rs_self, r.final_slots)
    self.assertEqual(plan(p), plan(q))
    self.assertNotEqual(dsp.plan_fingerprint(p), dsp.plan_fingerprint(q))
    self.assertNotIn("shard_mode", p.summary())
    self.assertIn("shard_mode=explicit", q.summary())

  def test_adam_math_optax_is_the_ports_chain(self):
    """adam_math='optax': the stage update is maxtext.experimental.mpmd.jax.deepseek.train's
    clip_by_global_norm / adamw_update / apply_updates -- the chain held
    bit-exact against MaxText -- bit for bit on bf16 weights, moments and
    gradients, clipped or not, over three steps."""
    from maxtext.experimental.mpmd.jax.deepseek import train as ds_train

    scfg = tiny_xla(layers=4, fsdp=1, ep=2, adam_math="optax")
    scfg = dataclasses.replace(scfg, model=scfg.model.replace(weight_dtype=jnp.bfloat16))
    p = pipe(scfg, n_micro=2, global_batch=4)
    st, s = p.stages[0], 0
    params, opts, _ = p.init(jax.random.key(1))
    tc = ds_train.TrainConfig(
        steps=10, learning_rate=1e-3, warmup_steps_fraction=0.0, learning_rate_final_fraction=1.0, mu_dtype=jnp.bfloat16
    )
    sched = ds_train.learning_rate_schedule(tc)
    ref_p = jax.tree.map(np.asarray, params[s])
    ref_o = ds_train.adamw_init(ref_p, tc)

    @jax.jit  # one program, as MaxText's train step (XLA fuses the bf16 chain the same way)
    def chain(g, o, w):
      updates, o = ds_train.adamw_update(ds_train.clip_by_global_norm(g, 1.0), o, w, tc, sched)
      return ds_train.apply_updates(w, updates), o

    got_p, got_o = params[s], opts[s]
    for t, mag in enumerate((3.0, 0.01, 3.0)):  # global norm above, below, above the clip
      keys = iter(jax.random.split(jax.random.key(10 + t), 64))
      g = jax.tree.map(lambda x: (mag * jax.random.normal(next(keys), x.shape)).astype(x.dtype), ref_p)
      norm = ds_train.global_norm(g)  # bf16, as MaxText's
      self.assertEqual(norm.dtype, jnp.bfloat16)
      ref_p, ref_o = chain(g, ref_o, ref_p)
      sq = [jnp.float32(norm) ** 2] + [jnp.float32(0)] * (p.S - 1)  # sqrt gives back that norm exactly
      gs = jax.tree.map(lambda x, sh: jax.device_put(x, sh), g, st.s_sh)
      got_p, got_o, gn = st.update(got_p, got_o, gs, sq, jnp.float32(sched(t)))
      self.assertEqual(float(gn), float(norm))
      assert_bitwise(self, got_p, ref_p, f"params step {t}")
      assert_bitwise(self, got_o["mu"], ref_o["mu"], f"mu step {t}")
      assert_bitwise(self, got_o["nu"], ref_o["nu"], f"nu step {t}")
    with self.assertRaisesRegex(ValueError, "adam_math"):
      tiny_xla(layers=4, adam_math="sgd")

  def test_grad_dtype_casts_the_reduced_gradient(self):
    """grad_dtype (--grad-dtype, MaxText grad_dtype): the reduced gradient enters AdamW in it, and without one
    (None) under adam_math 'optax' in its weight's dtype.  fp32 weights and a bf16 reduce-scatter -- MaxText's
    weight_dtype=float32 grad_dtype=float32, which reduce-scatters in bf16 and casts after -- is
    maxtext.experimental.mpmd.jax.deepseek.train's chain on the bf16 gradient cast to fp32, bit for bit, clipped or
    not, over three
    steps, under grad_dtype float32 or None: the update of an fp32 reduce-scatter handed that gradient, not
    grad_dtype bfloat16's (the optax chain in the bf16 gradient's dtype).  Under adam_math 'fp32' grad_dtype
    bfloat16 rounds an fp32 reduce-scatter's gradient to bf16 first.  Every program here compiles without XLA's
    excess precision (testing.NO_EXCESS_PRECISION): with it, jax 0.12.0.1's XLA:CPU kept the bf16 product b1 * mu
    of the bf16 moments unrounded in the stage update, whose bf16 gradient's cast sits in the same fusion, and not in
    the chain -- the router kernels' weights an fp32 ulp of the update apart in 5% of their elements."""
    from maxtext.experimental.mpmd.jax.deepseek import train as ds_train

    base = tiny_xla(layers=4, fsdp=1, ep=2, adam_math="optax", rs_dtype=jnp.bfloat16)
    self.assertEqual(jnp.dtype(base.model.weight_dtype), jnp.float32)
    stage = lambda **kw: pipe(dataclasses.replace(base, **kw), n_micro=2, global_batch=4)
    p = stage(grad_dtype=jnp.float32)
    sts = {
        "cast": p.stages[0],
        "none": stage().stages[0],
        "rs32": stage(rs_dtype=jnp.float32).stages[0],
        "bf16": stage(grad_dtype=jnp.bfloat16).stages[0],
    }
    self.assertEqual((sts["cast"].scfg.grad_dtype, sts["none"].scfg.grad_dtype), (jnp.float32, None))
    params, opts, _ = p.init(jax.random.key(1))
    host = lambda t: jax.tree.map(np.asarray, t)
    put = lambda t, sh: jax.tree.map(jax.device_put, t, sh)  # a fresh copy: the updates donate theirs
    tc = ds_train.TrainConfig(
        steps=10, learning_rate=1e-3, warmup_steps_fraction=0.0, learning_rate_final_fraction=1.0, mu_dtype=jnp.bfloat16
    )
    sched = ds_train.learning_rate_schedule(tc)
    ref_p = host(params[0])
    ref_o = ds_train.adamw_init(ref_p, tc)
    state = {k: (host(params[0]), host(opts[0])) for k in sts}

    @functools.partial(jax.jit, compiler_options=testing.NO_EXCESS_PRECISION)
    def chain(g, o, w):
      updates, o = ds_train.adamw_update(ds_train.clip_by_global_norm(g, 1.0), o, w, tc, sched)
      return ds_train.apply_updates(w, updates), o

    exact = {}

    def update(st, *args):  # st.update compiled as `chain` is, once a stage
      if id(st) not in exact:
        exact[id(st)] = st.update.lower(*args).compile(compiler_options=testing.NO_EXCESS_PRECISION)
      return exact[id(st)](*args)

    for t, mag in enumerate((3.0, 1e-4, 3.0)):  # global norm above (6e3), below (0.2), above the clip
      keys = iter(jax.random.split(jax.random.key(20 + t), 64))
      g16 = jax.tree.map(lambda x: (mag * jax.random.normal(next(keys), x.shape)).astype(jnp.bfloat16), ref_p)
      g32 = jax.tree.map(lambda x: x.astype(jnp.float32), g16)
      norm = ds_train.global_norm(g32)  # fp32, as MaxText's under grad_dtype=float32
      self.assertEqual(bool(norm < 1.0), t == 1)
      ref_p, ref_o = chain(g32, ref_o, ref_p)
      sq = [norm**2] + [jnp.float32(0)] * (p.S - 1)
      for k, st in sts.items():
        w, o = state[k]
        w, o, gn = update(
            st, put(w, st.s_sh), put(o, st.opt_sh), put(g32 if k == "rs32" else g16, st.s_sh), sq, jnp.float32(sched(t))
        )
        self.assertEqual(float(gn), float(norm), k)
        state[k] = (host(w), host(o))
      for k in ("cast", "none", "rs32"):
        assert_bitwise(self, state[k][0], ref_p, f"{k} params step {t}")
        assert_bitwise(self, state[k][1]["mu"], ref_o["mu"], f"{k} mu step {t}")
        assert_bitwise(self, state[k][1]["nu"], ref_o["nu"], f"{k} nu step {t}")
    self.assertFalse(all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(state["bf16"][0]), jax.tree.leaves(ref_p))))
    # adam_math 'fp32': grad_dtype bfloat16 is the update of the gradient rounded to bf16
    fp = {
        k: stage(adam_math="fp32", rs_dtype=jnp.float32, **kw).stages[0]
        for k, kw in (("round", dict(grad_dtype=jnp.bfloat16)), ("none", {}))
    }
    keys = iter(jax.random.split(jax.random.key(30), 64))
    g = jax.tree.map(lambda x: 0.01 * jax.random.normal(next(keys), x.shape, jnp.float32), ref_p)
    rounded = jax.tree.map(lambda x: x.astype(jnp.bfloat16).astype(jnp.float32), g)
    sq = [ds_train.global_norm(g) ** 2] + [jnp.float32(0)] * (p.S - 1)
    run = lambda st, grads: host(
        update(
            st, put(host(params[0]), st.s_sh), put(host(opts[0]), st.opt_sh), put(grads, st.s_sh), sq, jnp.float32(1e-3)
        )[:2]
    )
    got = run(fp["round"], g)
    assert_bitwise(self, got, run(fp["round"], rounded), "fp32 adam_math, grad_dtype bfloat16: only bf16(g) counts")
    # ... and is what the stage without grad_dtype does with bf16(g): to 2 fp32 ulps of each leaf's largest weight,
    # not bit for bit -- the two programs differ by the cast's fusion, and on jax 0.12.0.1's XLA:CPU (AVX-512 with
    # its default 256-bit vectors, excess precision or not) the router kernels' updated weights came out up to a
    # quarter of the bound apart in 10% of their elements: none with --xla_cpu_max_isa=AVX2, or on jax 0.11.1.  g
    # itself, unrounded, moves the weight matrices 4-32x this bound (3.9-31.6x measured) but the 1-D leaves at most
    # half of it: there the bitwise check above, only bf16(g) counts, is what catches a rounding left out.
    want = run(fp["none"], rounded)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
      np.testing.assert_allclose(a, b, rtol=0, atol=2 * np.finfo(np.float32).eps * float(np.max(np.abs(b))))
    self.assertFalse(
        all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(run(fp["none"], g)), jax.tree.leaves(want)))
    )
    with self.assertRaisesRegex(ValueError, "grad_dtype must be"):
      tiny_xla(layers=4, grad_dtype=jnp.int32)

  def test_adam_math_optax_casts_gradients_to_the_weights_dtype(self):
    """adam_math='optax' with fp32 weights: a bf16 gradient (--rs-dtype bfloat16) enters the chain cast to fp32, as
    MaxText's does -- its bf16 reduce-scatter's result takes the fp32 parameter's dtype before optax."""
    from maxtext.experimental.mpmd.jax.deepseek import train as ds_train

    scfg = tiny_xla(layers=4, fsdp=1, ep=2, adam_math="optax", grad_clip=0.0)
    p = pipe(scfg, n_micro=2, global_batch=4)
    st, s = p.stages[0], 0
    params, opts, _ = p.init(jax.random.key(1))
    self.assertEqual({x.dtype for x in jax.tree.leaves(params[s])}, {np.dtype(jnp.float32)})
    tc = ds_train.TrainConfig(
        steps=10, learning_rate=1e-3, warmup_steps_fraction=0.0, learning_rate_final_fraction=1.0, mu_dtype=jnp.bfloat16
    )
    sched = ds_train.learning_rate_schedule(tc)
    ref_p = jax.tree.map(np.asarray, params[s])
    keys = iter(jax.random.split(jax.random.key(10), 64))
    g = jax.tree.map(lambda x: (3.0 * jax.random.normal(next(keys), x.shape)).astype(jnp.bfloat16), ref_p)
    updates, _ = jax.jit(lambda g, o, w: ds_train.adamw_update(g, o, w, tc, sched))(
        jax.tree.map(lambda x: x.astype(jnp.float32), g), ds_train.adamw_init(ref_p, tc), ref_p
    )
    want = ds_train.apply_updates(ref_p, updates)
    sq = [jnp.float32(1.0)] + [jnp.float32(0)] * (p.S - 1)
    gs = jax.tree.map(lambda x, sh: jax.device_put(x, sh), g, st.s_sh)
    got, _, _ = st.update(params[s], opts[s], gs, sq, jnp.float32(sched(0)))
    # Not bit for bit in fp32: the two programs fuse the chain differently (last-bit differences, 3.7e-9 at most
    # here); without the cast the chain would run in bf16 and miss by about the bf16 rounding of the updates, 1e-6.
    for i, (x, y) in enumerate(zip(jax.tree.leaves(got), jax.tree.leaves(want))):
      np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=1e-8, err_msg=f"params leaf {i}")

  def test_grad_clip(self):
    """grad_clip: MaxText's gradient_clipping_threshold.  0 does not clip -- a norm-3 gradient updates as the
    unclipped chain does -- and a threshold of 2 clips it as clip_by_global_norm(2) does."""
    from maxtext.experimental.mpmd.jax.deepseek import train as ds_train

    for clip in (0.0, 2.0):
      scfg = tiny_xla(layers=4, fsdp=1, ep=2, adam_math="optax", grad_clip=clip)
      scfg = dataclasses.replace(scfg, model=scfg.model.replace(weight_dtype=jnp.bfloat16))
      p = pipe(scfg, n_micro=2, global_batch=4)
      st, s = p.stages[0], 0
      params, opts, _ = p.init(jax.random.key(1))
      tc = ds_train.TrainConfig(
          steps=10, learning_rate=1e-3, warmup_steps_fraction=0.0, learning_rate_final_fraction=1.0, mu_dtype=jnp.bfloat16
      )
      sched = ds_train.learning_rate_schedule(tc)
      ref_p = jax.tree.map(np.asarray, params[s])
      keys = iter(jax.random.split(jax.random.key(10), 64))
      g = jax.tree.map(lambda x: (3.0 * jax.random.normal(next(keys), x.shape)).astype(x.dtype), ref_p)
      norm = ds_train.global_norm(g)
      clipped = ds_train.clip_by_global_norm(g, clip) if clip else g
      updates, _ = jax.jit(lambda g, o, w: ds_train.adamw_update(g, o, w, tc, sched))(
          clipped, ds_train.adamw_init(ref_p, tc), ref_p
      )
      want = ds_train.apply_updates(ref_p, updates)
      sq = [jnp.float32(norm) ** 2] + [jnp.float32(0)] * (p.S - 1)
      gs = jax.tree.map(lambda x, sh: jax.device_put(x, sh), g, st.s_sh)
      got, _, _ = st.update(params[s], opts[s], gs, sq, jnp.float32(sched(0)))
      assert_bitwise(self, got, want, f"params, clip {clip}")
    with self.assertRaisesRegex(ValueError, "grad_clip"):
      tiny_xla(layers=4, grad_clip=-1.0)

  def test_init_from_chunk_files_and_token_batches(self):
    """--init-from: chunk files as `write_chunk_files` writes them (and
    maxtext_parity: '.'-joined keys, bfloat16 as uint16 bits) load back to the
    same weights bit for bit, in another placement too.  --data: a [gbs,
    seq + 1] token array becomes inputs [:, :-1] on the first stage and
    targets [:, 1:] on the last."""
    scfg = tiny_xla(layers=4, fsdp=1, ep=2)
    scfg = dataclasses.replace(scfg, model=scfg.model.replace(weight_dtype=jnp.bfloat16))
    p = pipe(scfg, n_micro=2, global_batch=4)
    params, _, _ = p.init(jax.random.key(3))
    want = p.chunk_trees(params)
    self.assertEqual({v.dtype for v in jax.tree.leaves(want)}, {jnp.dtype(jnp.bfloat16)})
    with tempfile.TemporaryDirectory() as d:
      dsp.write_chunk_files(d, want)
      with np.load(f"{d}/chunk3.npz") as z:  # the format the files promise maxtext_parity
        self.assertEqual(
            sorted(z.files),
            sorted(".".join(k.key for k in path) for path, _ in jax.tree_util.tree_flatten_with_path(want[3])[0]),
        )
        self.assertEqual({z[k].dtype for k in z.files}, {np.dtype(np.uint16)})
      for q in (p, pipe(scfg, n_micro=2, global_batch=4, placement="v")):
        got = q.chunk_trees(q.params_from_chunks(q.chunk_trees_from(d)))
        assert_bitwise(self, got, want, q.placement)
        self.assertEqual(jax.tree.structure(got), jax.tree.structure(want))
    toks = np.arange(p.gbs * (p.seq + 1), dtype=np.int32).reshape(p.gbs, p.seq + 1) % 512
    x, y = p.token_batch(toks)
    for m in range(p.M):
      np.testing.assert_array_equal(np.asarray(x[m]), toks[m * p.mbs : (m + 1) * p.mbs, :-1])
      np.testing.assert_array_equal(np.asarray(y[m]), toks[m * p.mbs : (m + 1) * p.mbs, 1:])
    with self.assertRaisesRegex(ValueError, "seq \\+ 1"):
      p.token_batch(toks[:, :-1])
    # the MaxText batch: [gbs, seq + 1] int32 in [0, vocab), drawn under the PRNG MaxText uses
    t = p.maxtext_tokens()
    self.assertEqual((t.shape, t.dtype), ((p.gbs, p.seq + 1), np.int32))
    self.assertTrue(0 <= t.min() and t.max() < p.scfg.model.vocab_size)
    np.testing.assert_array_equal(t, p.maxtext_tokens(dsp.MAXTEXT_BATCH_PRNG))
    self.assertFalse(np.array_equal(p.maxtext_tokens("threefry2x32"), p.maxtext_tokens("unsafe_rbg")))

  def test_chunk_files_per_process(self):
    """Under multi-controller JAX a process places only its own stages
    (`placed`), and reads only their chunk files: with only stage 1's files
    on disk, a process of stage 1 loads them -- bit for bit, bfloat16 too --
    and None for the rest, which also come back None from `chunk_trees`;
    one holding every stage needs every file.  A tree key with a '.' cannot
    be written (it would not read back)."""
    scfg = tiny_xla(layers=4, fsdp=1, ep=2)
    scfg = dataclasses.replace(scfg, model=scfg.model.replace(weight_dtype=jnp.bfloat16))
    p = pipe(scfg, n_micro=2, global_batch=4)
    want = host_weights(p)
    mine = [ch.stage == 1 for ch in p.chunks]
    self.assertEqual(mine, [False, True, False, True])
    d = self.enterContext(tempfile.TemporaryDirectory())
    dsp.write_chunk_files(d, want)
    for ch in p.chunks:
      if not mine[ch.index]:
        os.remove(f"{d}/chunk{ch.index}.npz")
    # a process of a multi-controller run holding stage 1 (in one controller `placed` is not looked at)
    with mock.patch.object(p, "multi", True), mock.patch.object(p, "placed", frozenset({1})):
      got = p.chunk_trees_from(d)
      self.assertEqual([t is not None for t in got], mine)
      assert_bitwise(self, [t for t in got if t is not None], [t for t, m in zip(want, mine) if m], "stage 1")
      placed = p.chunk_trees(p.params_from_chunks(got))
    self.assertEqual([t is not None for t in placed], mine)
    assert_bitwise(self, [t for t in placed if t is not None], [t for t, m in zip(want, mine) if m], "placed")
    with self.assertRaises(FileNotFoundError):
      p.chunk_trees_from(d)
    for bad in ({"layers.moe": np.zeros(2)}, {"layers": {3: np.zeros(2)}}):
      with self.subTest(tree=bad), self.assertRaisesRegex(ValueError, "want a str without"):
        dsp.write_chunk_files(d, [bad])

  def test_weights_and_tokens_are_checked(self):
    """What --init-from and --data hand the pipeline is checked before it is
    placed: every chunk's weights must be the model's leaves at the model's
    shapes (device_put would take any divisible shape), naming the chunk and
    the leaf; tokens must be integers in [0, vocab) of shape [gbs, seq + 1]."""
    p = pipe(tiny_xla(layers=4, fsdp=1, ep=2), n_micro=2, global_batch=4)
    trees = host_weights(p)
    wo, extra = "['layers']['moe']['wo']", "['extra']"
    for change, want in (
        (lambda t: t["layers"]["moe"].pop("wo"), f"missing {[wo]}"),
        (lambda t: t.update(extra=np.zeros(3)), f"unexpected {[extra]}"),
        (
            lambda t: t["layers"]["moe"].update(wo=t["layers"]["moe"]["wo"][:, :4]),
            f"{wo} (1, 4, 256, 256) (model (1, 8, 256, 256))",
        ),
    ):
      bad = jax.tree.map(lambda x: x, trees)  # new containers, the same leaves
      change(bad[1])
      with self.subTest(want):
        with self.assertRaises(ValueError) as cm:
          p.params_from_chunks(bad)
        self.assertTrue(str(cm.exception).startswith("chunk 1: "), cm.exception)
        self.assertIn(want, str(cm.exception))
    toks = np.arange(p.gbs * (p.seq + 1)).reshape(p.gbs, p.seq + 1) % p.scfg.model.vocab_size
    for bad, msg in (
        (toks.astype(np.float32), "integer tokens"),
        (toks - 1, r"outside \[0, 512\): min -1"),
        (toks + 1, r"outside \[0, 512\).* max 512"),
        (toks[:, 1:], r"\[gbs, seq \+ 1\]"),
    ):
      with self.subTest(msg), self.assertRaisesRegex(ValueError, msg):
        p.token_batch(bad)
    x, y = p.token_batch(toks.astype(np.int64))  # any integer dtype: int32 on the devices
    self.assertEqual({a.dtype for a in x + y}, {jnp.dtype(jnp.int32)})

  def test_unsupported_options_are_refused(self):
    """What the pipeline does not run -- --schedule greedy (with a --cap), the F&B-pair schedules dualpipev and
    1f1b_pairs, --fsdp-collectives sparsecore, --sync-rs, --tiles published, a --batch-split-impl other than
    lineage and native -- is refused: by argparse, and by build_schedule, Pipeline and StageConfig.  --pair-stages
    / --pair-gain are interleaved's only (test_interleaved_pair_plans_valid), --batch-split-impl native is
    DeepSeek-V3's off TPU only (gpu_port_test's test_batch_split_impl)."""
    ap = dsp.make_parser()
    for bad in (
        ["--schedule", "greedy"],
        ["--cap", "2,1"],
        ["--fsdp-collectives", "sparsecore"],
        ["--schedule", "dualpipev"],
        ["--schedule", "1f1b_pairs"],
        ["--sync-rs", "fold"],
        ["--tiles", "published"],
        ["--batch-split-impl", "other"],
    ):
      err = io.StringIO()
      with self.subTest(bad=bad), self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
        ap.parse_args(TINY_ARGS + bad)
      self.assertRegex(err.getvalue(), "invalid choice|unrecognized arguments")
    for name in ("greedy", "dualpipev", "1f1b_pairs"):
      with self.assertRaisesRegex(ValueError, f"unknown schedule '{name}'"):
        dsp.build_schedule(name, 4, 4, sched.placement(2, 2))
    with self.assertRaisesRegex(ValueError, "unknown schedule 'dualpipev'"):
      pipe(tiny(layers=4, fsdp=1, ep=2), schedule="dualpipev", placement="v")
    with self.assertRaises(TypeError):  # 'end', the plan that stayed, is the only one
      pipe(tiny(layers=4, fsdp=1, ep=2), sync_rs="end")
    self.assertEqual(sorted(ds_ep.TILES), ["clamped", "v6e"])
    with self.assertRaisesRegex(ValueError, "fsdp_collectives must be 'ppermute' or 'xla'"):
      tiny(fsdp_collectives="sparsecore")
    with self.assertRaisesRegex(ValueError, r"batch_split_impl must be one of \('lineage', 'native'\), got 'other'"):
      tiny_xla(batch_split=True, batch_split_impl="other")

  def test_native_transport_warning_kinds(self):
    """The --transport native warning's device kinds: the v6e and v5p
    spellings libtpu and Pathways report, not v5e or TPU7x."""
    for kind, want in (
        ("TPU v6 lite", True),
        ("TPU v6e", True),
        ("TPU v5", True),
        ("TPU v5p", True),
        ("TPU v5 lite", False),
        ("TPU7x", False),
        ("cpu", False),
    ):
      with self.subTest(kind=kind):
        self.assertEqual(dsp.native_transport_aborts(kind), want)

  def test_cli_checks_its_flags_first(self):
    """main refuses what it cannot run before compiling anything: a negative
    --max-ahead, an unknown --data, and --bench or --profile with no step to
    time or trace (--bench would divide by the count after the compile and
    warm-up) before it builds; float32 with the ragged sort where no
    SparseCore runs it (`float32_ragged_sort_problem`), and an --init-from
    chunk file or --data npy: file that is not there (`missing_input`),
    before the precompile.  --init-from weights that are not the model's stop
    it with a message, not a traceback."""
    d = self.enterContext(tempfile.TemporaryDirectory())
    for bad, msg in (
        (["--max-ahead", "-1"], "--max-ahead must be >= 0"),
        (["--data", "bogus"], "--data must be"),
        (["--bench", "--steps", "0"], r"--steps must be >= 1 with --bench .*, not 0"),
        (["--bench", "--steps", "-2"], r"--steps must be >= 1 with --bench .*, not -2"),
        (["--profile", f"{d}/xprof", "--profile-steps", "0"], r"--profile-steps must be >= 1 with --profile .*, not 0"),
    ):
      with self.subTest(bad=bad), self.assertRaisesRegex(SystemExit, msg):
        dsp.main(TINY_ARGS + bad)
    for bad, msg in (
        (
            ["--dtype", "float32", "--ragged-sort", "on"],
            r"^--dtype float32 with the ragged sort .* add --ragged-sort off",
        ),
        (["--init-from", f"{d}/"], f"^--init-from {d}/: no such file {d}/chunk0.npz$"),
        (["--data", f"npy:{d}/tokens.npy"], f"^--data npy:{d}/tokens.npy: no such file$"),
    ):
      with self.subTest(bad=bad), contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, msg):
        dsp.main(TINY_ARGS + bad)
    trees = host_weights(dsp.build(dsp.make_parser().parse_args(TINY_ARGS)))
    trees[0]["token_embedder"]["embedding"] = trees[0]["token_embedder"]["embedding"][:256]
    dsp.write_chunk_files(d, trees)
    with (
        contextlib.redirect_stdout(io.StringIO()),
        self.assertRaisesRegex(SystemExit, f"--init-from {d}: chunk 0: weight shapes .*'embedding'"),
    ):
      dsp.main(TINY_ARGS + ["--no-precompile", "--init-from", d])

  def test_float32_ragged_sort_needs_sparsecore(self):
    """float32 with the ragged sort runs where MaxText's ragged_gather_reduce
    takes its SparseCore kernel.  Its JAX fallback -- off TPU, or on a TPU
    without SparseCores (v5e) -- returns bfloat16, so the first backward would
    fail to lower: a message naming --ragged-sort off instead.  bfloat16, or
    the argsort dispatch, runs anywhere."""
    from jax.experimental.pallas import tpu as pltpu

    parse = lambda *extra: dsp.make_parser().parse_args(TINY_ARGS + list(extra))
    problem = lambda a: dsp.float32_ragged_sort_problem(a, dsp.build(a).scfg)
    fp32 = parse("--dtype", "float32", "--ragged-sort", "auto")  # auto: on at TINY_ARGS' --ep 2
    self.assertRegex(problem(fp32), r"^--dtype float32 with the ragged sort \(--ragged-sort auto at --ep 2\) .* not cpu")
    self.assertIsNone(problem(parse("--ragged-sort", "on")))
    self.assertIsNone(problem(parse("--dtype", "float32")))  # TINY_ARGS' --ragged-sort off
    scfg = dsp.build(fp32).scfg
    for sparse_core, refused in ((types.SimpleNamespace(num_cores=2), False), (None, True)):
      with (
          self.subTest(sparse_core=sparse_core),
          mock.patch.object(pltpu, "is_tpu_device", lambda: True),
          mock.patch.object(pltpu, "get_tpu_info", lambda sc=sparse_core: types.SimpleNamespace(sparse_core=sc)),
      ):
        self.assertEqual(dsp.float32_ragged_sort_problem(fp32, scfg) is not None, refused)

  def test_storage_dtype_flags_are_floating(self):
    """--rs-dtype, --acc-dtype and --weight-dtype take any name jnp.dtype reads of a floating dtype, kept as given
    (the run record's config), and refuse at argparse an integer one, which trains nothing (every gradient,
    accumulator or weight truncated to 0), and a name that is no dtype."""
    ap = dsp.make_parser()
    for flag, field in (("--rs-dtype", "rs_dtype"), ("--acc-dtype", "acc_dtype"), ("--weight-dtype", "weight_dtype")):
      for name, want in (("bfloat16", jnp.bfloat16), ("float32", jnp.float32), ("f4", jnp.float32)):
        with self.subTest(flag=flag, name=name):
          a = ap.parse_args([*TINY_ARGS, flag, name])
          self.assertEqual(getattr(a, field), name)
          got = dsp.model_config(a).weight_dtype if field == "weight_dtype" else getattr(dsp.build(a).scfg, field)
          self.assertEqual(got, want)
      for bad, msg in (("int32", "want a floating dtype"), ("bool", "want a floating dtype"), ("bf16", "is not a dtype")):
        err = io.StringIO()
        with self.subTest(flag=flag, bad=bad), self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
          ap.parse_args([*TINY_ARGS, flag, bad])
        self.assertIn(f"argument {flag}: ", err.getvalue())
        self.assertIn(msg, err.getvalue())

  def test_costs_names_its_tables(self):
    """--costs is a table's name, a JSON object or @ a file holding one; anything else -- a table name misspelt,
    say -- stops with the flag and the tables named, not a JSON decoder's error."""
    self.assertIsNone(dsp.load_costs(""))
    self.assertEqual(dsp.load_costs("v6e"), dict(dsp.COST_TABLES["v6e"]))
    self.assertEqual(dsp.load_costs(' {"F0": 1.5, "_source": "notes"}'), {"F0": 1.5})
    d = self.enterContext(tempfile.TemporaryDirectory())
    with open(f"{d}/costs.json", "w") as f:
      f.write('{"B0": 2.5}')
    self.assertEqual(dsp.load_costs(f"@{d}/costs.json"), {"B0": 2.5})
    for bad in ("v6e_tile", "tpu7x,v6e"):
      with (
          self.subTest(bad=bad),
          self.assertRaisesRegex(
              ValueError, f"^--costs '{bad}': not a JSON object, @file or one of the tables tpu7x, v6e, v6e_tiles$"
          ),
      ):
        dsp.load_costs(bad)

  def test_precompile_names_the_failing_program(self):
    """A program that fails to lower or compile stops `precompile` at the
    first one, and the error says which program of which stage."""
    p = pipe(tiny_xla(layers=4, fsdp=1, ep=2), n_micro=2, global_batch=4)
    c, desc = p.dispatched()[0]
    with mock.patch.object(p, "_desc_avals", lambda c, desc: ()), self.assertRaises(Exception) as cm:
      p.precompile(threads=1)  # no arguments: every lowering fails at once
    self.assertEqual(
        [n for n in cm.exception.__notes__ if n.startswith("precompile:")],
        [f"precompile: lowering {p.progs[c].program(desc).__name__} (stage {p.place[c]}) failed"],
    )
    self.assertEqual(p.compiled, [])

  @testing.needs_devices(8, "two stages of fsdp 2 x expert 2: the layouts differ in where each axis's pairs go")
  def test_layouts(self):
    # eight devices, whatever the host has: the physical layouts cut the whole device set they get, and
    # 'slices' runs a stage on each of two fake slices of it (slices_layout_test.py has the rest)
    devs = jax.devices()[:8]
    with mock.patch.dict(os.environ, {"MPMD_FAKE_SLICES": "2"}):
      meshes = {layout: dsp.stage_meshes(2, 2, 2, devices=devs, layout=layout) for layout in dsp.LAYOUTS}
    for layout, ms in meshes.items():
      with self.subTest(layout=layout):
        self.assertEqual([dict(m.shape) for m in ms], [{"fsdp": 2, "expert": 2}] * 2)
        ids = [d.id for m in ms for d in m.devices.flat]
        self.assertEqual(sorted(ids), list(range(8)))
    # fsdp_on_chip is ep_on_chip transposed: the pair on one chip is the other axis
    for a, b in zip(meshes["fsdp_on_chip"], meshes["ep_on_chip"]):
      np.testing.assert_array_equal(a.devices, b.devices.T)
    # physical_origin_last: physical's strips rotated until the one holding chip (0,0,0) -- on CPU
    # devices, which have no coordinates, device 0 -- runs the last stage
    phys, rot = meshes["physical"], meshes["physical_origin_last"]
    self.assertIn(0, [d.id for d in phys[0].devices.flat])
    for a, b in zip(rot, phys[1:] + phys[:1]):
      np.testing.assert_array_equal(a.devices, b.devices)
    four = dsp.stage_meshes(4, 2, 1, devices=devs, layout="physical_origin_last")
    self.assertEqual(
        [[d.id for d in m.devices.flat] for m in four][-1],
        [d.id for d in dsp.stage_meshes(4, 2, 1, devices=devs, layout="physical")[0].devices.flat],
    )
    self.assertEqual(dsp.sync_collective_stages(rot), frozenset())  # CPU devices
    for bad in ("fsdp-on-chip", "EP_ON_CHIP", ""):
      with self.subTest(layout=bad), self.assertRaises(ValueError):
        dsp.stage_meshes(2, 2, 2, devices=devs, layout=bad)

  def test_physical_layouts_on_a_v6e_256(self):
    """The TPU side of --layout physical / physical_origin_last and
    `sync_collective_stages`, on fake v6e-256 devices (16x16 chips, a host
    per 2x2): at 4 x 64 'physical' cuts four solid 16x4 strips of 16 whole
    hosts, chip (0,0,0)'s first, and libtpu keeps that stage's collectives
    synchronous; 'physical_origin_last' runs the same strips in the same
    cyclic order with that one last.  A device set without chip (0,0,0) stays
    in 'physical' order with no synchronous stage, and a stage of one device
    has no collective to keep synchronous."""
    devs = fake_v6e()

    def strip(m):  # (x range, y range) of a stage's chips if they are a solid box, its hosts
      xs, ys = sorted({d.coords[0] for d in m.devices.flat}), sorted({d.coords[1] for d in m.devices.flat})
      self.assertEqual(
          (len(xs) * len(ys), xs[-1] - xs[0] + 1, ys[-1] - ys[0] + 1),
          (m.devices.size, len(xs), len(ys)),
          "not a solid box",
      )
      return (xs[0], xs[-1]), (ys[0], ys[-1]), len({d.process_index for d in m.devices.flat})

    phys = dsp.stage_meshes(4, 64, 1, devices=devs, layout="physical")
    rot = dsp.stage_meshes(4, 64, 1, devices=devs, layout="physical_origin_last")
    strips = [((0, 15), (4 * s, 4 * s + 3), 16) for s in range(4)]
    self.assertEqual([strip(m) for m in phys], strips)
    self.assertEqual([any(map(dsp.on_origin_chip, m.devices.flat)) for m in phys], [True, False, False, False])
    for a, b in zip(rot, phys[1:] + phys[:1]):  # the same meshes, device order and all
      self.assertEqual(a.device_ids.tolist(), b.device_ids.tolist())
    self.assertEqual(dsp.sync_collective_stages(phys), frozenset({0}))
    self.assertEqual(dsp.sync_collective_stages(rot), frozenset({3}))
    self.assertEqual((dsp.shared_stage_hosts(phys), dsp.shared_stage_hosts(rot)), ([], []))
    # the y >= 8 half holds no chip (0,0,0): not rotated (by its lowest device id, say), nothing synchronous
    upper = [d for d in devs if d.coords[1] >= 8]
    half = {
        layout: dsp.stage_meshes(2, 64, 1, devices=upper, layout=layout)
        for layout in ("physical", "physical_origin_last")
    }
    self.assertEqual([strip(m) for m in half["physical"]], [((0, 15), (8, 11), 16), ((0, 15), (12, 15), 16)])
    self.assertEqual(
        [m.device_ids.tolist() for m in half["physical_origin_last"]], [m.device_ids.tolist() for m in half["physical"]]
    )
    self.assertEqual(dsp.sync_collective_stages(half["physical_origin_last"]), frozenset())
    # host 0's four chips: as two 2-device stages the first holds chip (0,0,0) and is synchronous (both
    # on host 0: shared); as four 1-device stages none is
    self.assertEqual(dsp.sync_collective_stages(dsp.stage_meshes(2, 2, 1, devices=devs[:4])), frozenset({0}))
    self.assertEqual(dsp.shared_stage_hosts(dsp.stage_meshes(2, 2, 1, devices=devs[:4])), [(0, 1, [0])])
    self.assertEqual(dsp.sync_collective_stages(dsp.stage_meshes(4, 1, 1, devices=devs[:4])), frozenset())

  def test_write_json_permissions_and_exclusive_tmp(self):
    """write_json uses an exclusive randomized temp file, preserves mode, and does not follow predictable symlinks."""
    with tempfile.TemporaryDirectory() as d:
      target = os.path.join(d, "run.json")
      decoy = os.path.join(d, "decoy.txt")
      with open(target, "w", encoding="utf-8") as f:
        f.write("{}")
      os.chmod(target, 0o600)
      with open(decoy, "w", encoding="utf-8") as f:
        f.write("keep")
      os.chmod(decoy, 0o644)
      os.symlink(decoy, os.path.join(d, f".run.json.{os.getpid()}.tmp"))
      self.assertIsNone(dsp.write_json(target, {"step": 1}))
      with open(target, encoding="utf-8") as f:
        self.assertEqual(json.load(f), {"step": 1})
      self.assertEqual(stat.S_IMODE(os.stat(target).st_mode), 0o600)
      with open(decoy, encoding="utf-8") as f:
        self.assertEqual(f.read(), "keep")
      self.assertEqual(stat.S_IMODE(os.stat(decoy).st_mode), 0o644)

  def test_lineage_unused_without_model_on_gpu(self):
    """lineage_unused works on a GPU host even when a Namespace omits `model` (e.g. ds_ep_parity)."""
    ns = argparse.Namespace(batch_split=True, batch_split_impl="native", lineage_capacity_factor=3)
    with mock.patch.object(dsp, "resolve_platform", return_value="gpu"):
      self.assertEqual(
          dsp.lineage_unused(ns, given={"lineage_capacity_factor"}),
          [
              "--lineage-capacity-factor 3: not used by GPU's native batch split, ds_ep.split_layers "
              "(Lineage's MoE chunk size: only --batch-split on Lineage's layers reads it)"
          ],
      )
      qwen = next(iter(dsp.QWEN_MODELS))
      ns_qwen = argparse.Namespace(model=qwen, batch_split=True, batch_split_impl="native", lineage_capacity_factor=3)
      self.assertEqual(
          dsp.lineage_unused(ns_qwen, given={"lineage_capacity_factor"}),
          [
              f"--lineage-capacity-factor 3: not used by --model {qwen}'s batch split, ds_ep.split_layers "
              "(Lineage's MoE chunk size: only --batch-split on Lineage's layers reads it)"
          ],
      )


@testing.needs_devices(4)
class Tilings(unittest.TestCase):
  """megablox tilings: tk never exceeds the k it tiles unless asked to."""

  cfg = DeepSeekConfig(emb_dim=7168, moe_mlp_dim=2048)
  padded = (512, 7168, 512) * 3  # tk = D in every kernel, for wi and wo: the one tuple the TPU7x runs used

  def test_presets(self):
    D, F = self.cfg.emb_dim, self.cfg.moe_mlp_dim
    wi, wo = ds_ep.TILES["clamped"](self.cfg)
    self.assertEqual([wi[i] for i in (1, 4, 7)], [D, F, D])  # fwd, dlhs (_dx), drhs (_dw) tk
    self.assertEqual([wo[i] for i in (1, 4, 7)], [F, D, F])
    self.assertEqual(ds_ep.tiling_problems(self.cfg, wi, wo), [])
    self.assertEqual(ds_ep.tiling_problems(self.cfg, *ds_ep.TILES["v6e"](self.cfg)), [])
    bad = ds_ep.tiling_problems(self.cfg, self.padded, self.padded)
    self.assertEqual(sorted(b.split(":")[0] for b in bad), ["gmm_wi_{0,1}_dx", "gmm_wo", "gmm_wo_dw"])
    small = DeepSeekConfig(emb_dim=256, moe_mlp_dim=128)
    self.assertEqual(ds_ep.tiling_problems(small, *ds_ep.TILES["clamped"](small)), [])

  def test_stage_config(self):
    with warnings.catch_warnings():
      warnings.simplefilter("error")
      scfg = ds_ep.StageConfig(model=self.cfg)
      self.assertEqual((scfg.wi_tiling, scfg.wo_tiling), ds_ep.TILES["clamped"](self.cfg))
      # ragged_dot runs no tiles, so padded ones are no problem there
      ds_ep.StageConfig(
          model=self.cfg, wi_tiling=self.padded, wo_tiling=self.padded, gmm_impl="ragged_dot", strict_tiling=True
      )
    with testing.assert_warns_regex(self, UserWarning, "gmm_wo_dw"):
      ds_ep.StageConfig(model=self.cfg, wi_tiling=self.padded, wo_tiling=self.padded)
    with self.assertRaisesRegex(ValueError, "gmm_wo"):
      ds_ep.StageConfig(model=self.cfg, wi_tiling=self.padded, wo_tiling=self.padded, strict_tiling=True)
    for bad in ((512,) * 8, (512, 0, 512) * 3, (512.0,) * 9):
      with self.subTest(tiling=bad), self.assertRaises(ValueError):
        ds_ep.StageConfig(model=self.cfg, wi_tiling=bad)

  @testing.needs_devices(4)
  def test_padded_tiling_warns_once(self):
    """Once for the StageConfig, not again when Pipeline re-runs its
    __post_init__ to resolve each stage's collectives."""
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      scfg = dataclasses.replace(
          tiny_xla(ep_collectives="auto", **testing.stage_axes()), gmm_impl="megablox", wi_tiling=(128, 512, 128) * 3
      )
      dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=1, n_micro=2, global_batch=8, seq=256, overlap=False)
    self.assertEqual(
        [str(w.message).split(" --")[0] for w in caught if ds_ep.TILING_WARNING in str(w.message)], [ds_ep.TILING_WARNING]
    )

  def test_cli_precedence(self):
    """--tiles, then --wi-tiling / --wo-tiling; a hand-built namespace
    without them gets the default."""
    ns, T = argparse.Namespace, ds_ep.TILES
    t, u = tuple(range(1, 10)), tuple(range(11, 20))
    self.assertEqual(dsp.resolve_tilings(ns(), self.cfg), T["clamped"](self.cfg))
    self.assertEqual(dsp.resolve_tilings(ns(tiles="v6e", wo_tiling=list(u)), self.cfg), (T["v6e"](self.cfg)[0], u))
    self.assertEqual(dsp.resolve_tilings(ns(tiles="v6e", wi_tiling=t, wo_tiling=u), self.cfg), (t, u))
    self.assertEqual(dsp.resolve_tilings(ns(tiles="v6e", wi_tiling=u), self.cfg), (u, T["v6e"](self.cfg)[1]))


@testing.needs_devices(4)
class Schedules(unittest.TestCase):
  """Every order the pipeline runs -- named or custom -- is normalized and
  checked before anything is built."""

  C, M = 4, 3
  place = sched.placement(2, 2)

  def test_named_schedules_are_legal(self):
    for name in dsp.ORDER_SCHEDULES:
      with self.subTest(schedule=name):
        if name in dsp.ZB_SCHEDULES:  # one chunk a stage: refused at two, legal at one, the middle chunks split
          with self.assertRaisesRegex(ValueError, "run one chunk a stage"):
            dsp.build_schedule(name, self.C, self.M, self.place)
          order, _ = dsp.build_schedule(name, self.C, self.M, list(range(self.C)))
          dsp.validate_schedule(order, self.C, self.M, list(range(self.C)))
          self.assertEqual(sorted({c for c, k, _ in order if k in ("I", "W")}), [1, 2])
          continue
        order, _ = dsp.build_schedule(name, self.C, self.M, self.place)
        assert_legal(self, order, self.C, self.M)
        self.assertTrue(all(type(a) is tuple for a in order))
    for name in set(dsp.SCHEDULES) - set(dsp.ORDER_SCHEDULES):  # Pipeline's own
      with self.subTest(schedule=name), self.assertRaisesRegex(ValueError, "built by Pipeline"):
        dsp.build_schedule(name, self.C, self.M, self.place)
    with self.assertRaises(ValueError):
      dsp.build_schedule("zb_v", self.C, self.M, self.place)

  def test_pipeline_schedules_are_legal(self):
    """Every named schedule as Pipeline builds it -- stash and interleaved's
    pairs included, remat and with stash, on both placements -- passes
    validate_schedule too (with the placement and the pairs), the check a
    custom order gets; nothing is compiled."""
    scfg = tiny_xla(fsdp=1, ep=2)
    kw = dict(n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256)
    for name in dsp.SCHEDULES:
      for placement in ("circular", "v"):
        if (name, placement) == ("interleaved", "v"):
          continue
        if name in dsp.ZB_SCHEDULES:  # one chunk a stage: four of a device, the two middle chunks split (traced only)
          if placement == "circular":
            with self.subTest(schedule=name):
              p = dsp.Pipeline(
                  tiny_xla(fsdp=1, ep=1),
                  schedule=name,
                  n_stages=4,
                  chunks_per_stage=1,
                  n_micro=4,
                  global_batch=8,
                  seq=256,
              )
              dsp.validate_schedule(p.order, p.C, p.M, p.place, fuse=p.fuse)
              self.assertEqual(p.split_chunks, [1, 2])
          with (
              self.subTest(schedule=name, placement=placement),
              self.assertRaisesRegex(ValueError, "run one chunk a stage"),
          ):
            dsp.Pipeline(scfg, schedule=name, placement=placement, **kw)
          continue
        extra = [{}] + ([dict(stash="lite", stash_budget_gib=1.0)] if name in ("stash", "interleaved") else [])
        if name == "interleaved":
          extra += [dict(e, pair_stages="all") for e in extra]
        for more in extra:
          with self.subTest(schedule=name, placement=placement, **more):
            p = dsp.Pipeline(scfg, schedule=name, placement=placement, **kw, **more)
            dsp.validate_schedule(p.order, p.C, p.M, p.place, fuse=p.fuse)
            self.assertTrue(all(type(a) is tuple for a in p.order))
            if "stash" in more:
              self.assertTrue(p.modes)
            if "pair_stages" in more:
              self.assertTrue(p.fuse)

  def test_normalize(self):
    order = sched.gpipe(self.C, self.M, self.place)
    self.assertEqual(dsp.normalize_schedule([list(a) for a in order]), order)
    self.assertEqual(dsp.normalize_schedule([(np.int64(0), "F", np.int32(1))]), [(0, "F", 1)])
    for bad in ([(0, "F")], [(0, "X", 0)], [(True, "F", 0)], [(0.0, "F", 0)], [0]):
      with self.subTest(schedule=bad), self.assertRaises(ValueError):
        dsp.normalize_schedule(bad)

  def test_illegal_orders_are_rejected(self):
    C, M = self.C, self.M
    good = sched.one_f_one_b(C, M, self.place)
    dsp.validate_schedule(good, C, M)
    f2 = good.index((2, "F", 0))
    b1 = good.index((1, "B", 0))
    cases = {
        "incomplete": (good[:-1], "lacks 1"),
        "duplicate": (good + [good[0]], "twice"),
        "out of range": (good + [(C, "F", 0)], "out of range"),
        "forward before upstream": ([(1, "F", 0)] + [a for a in good if a != (1, "F", 0)], "before F\\(0,0\\)"),
        "backward before forward": ([(0, "B", 0)] + [a for a in good if a != (0, "B", 0)], "before F\\(0,0\\)"),
        "backward before downstream": (
            good[: f2 + 1] + [good[b1]] + [a for a in good[f2 + 1 :] if a != good[b1]],
            "before B\\(2,0\\)",
        ),
    }
    for name, (order, msg) in cases.items():
      with self.subTest(name), self.assertRaisesRegex(ValueError, msg):
        dsp.validate_schedule(order, C, M)

  @testing.needs_devices(4)
  def test_custom_schedule_in_pipeline(self):
    """A custom order as a list of lists (e.g. from JSON) builds the same plan
    as the tuple order; an illegal one is refused before anything is built."""
    kw = dict(n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=16, seq=256, overlap=True)
    scfg = tiny_xla(**testing.stage_axes())
    base = dsp.Pipeline(scfg, schedule="search", **kw)
    lists = [list(a) for a in base.order]
    p = dsp.Pipeline(scfg, schedule=lists, **kw)
    self.assertEqual(p.schedule_name, "custom")
    self.assertEqual(p.order, base.order)
    self.assertEqual(p.pf_plan, base.pf_plan)
    self.assertEqual({j: v[:2] for j, v in p.rs_at.items()}, {j: v[:2] for j, v in base.rs_at.items()})
    self.assertEqual(p.plan_summary(), base.plan_summary())
    for bad in (lists[:-1], lists[::-1]):
      with self.assertRaises(ValueError):
        dsp.Pipeline(scfg, schedule=bad, **kw)

  @testing.needs_devices(4)
  def test_one_microbatch_plan(self):
    """--mb 1: the first stage's only forward before its second chunk is 0F0,
    which self-prefetches chunk 0's experts, so chunk 2 is gathered by the
    update program instead of raising; without self-prefetch 0F0 carries it.
    The step scope's plan (RepeatScope.test_one_microbatch has repeat's)."""
    kw = dict(n_stages=2, chunks_per_stage=2, n_micro=1, global_batch=4, seq=256, overlap=True, fsdp_scope="step")
    p = dsp.Pipeline(tiny_xla(**testing.stage_axes()), **kw)
    self.assertEqual(p.pf_fallback, [2])
    self.assertNotIn(2, p.pf_plan)
    self.assertIn(p.slot[2], p.gather_slots[p.place[2]])
    self.assertIn("no earlier forward", p.plan_summary())
    q = dsp.Pipeline(tiny_xla(**testing.stage_axes()), self_prefetch=False, **kw)
    self.assertEqual(q.pf_fallback, [])
    self.assertEqual([j for j, _ in q.pf_plan[2]], [q.order.index((0, "F", 0))])
    # V placement: stage 0 holds chunk 0 and the head (3), and 0F0 is again
    # its only forward before 3F0 -- under the stash schedule too
    for more in ({}, dict(schedule="stash", stash="lite", stash_budget_gib=1.0)):
      v = dsp.Pipeline(tiny_xla(**testing.stage_axes()), placement="v", **kw, **more)
      self.assertEqual(v.pf_fallback, [3], more)
      self.assertEqual(v.gather_slots[0], (0, 1), more)
      self.assertEqual(v.pf, {}, more)
      self.assertEqual(bool(v.modes), bool(more), more)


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
    either way (every (layer, acc) of both layouts here).  Megablox, a program
    of interpreted kernels per read (a second or more to compile on a CPU), at
    one read a layout: the truncated buffer's at a middle layer with acc, the
    global sizes' at the last without; test_gmm_stacked_every_layer runs every
    (layer, acc) of both on scheduled runs."""
    self._gmm_stacked(megablox_layers=(((1, True),), ((2, False),)))

  @pytest.mark.scheduled_only
  def test_gmm_stacked_every_layer(self):
    """test_gmm_stacked at every (layer, acc) of both group-size layouts for
    megablox too (~24 s single-core on a CPU, its 12 megablox programs);
    test_gmm_stacked, a read a layout, is its PR-time cover."""
    every = ((0, False), (1, True), (2, False), (2, True))
    self._gmm_stacked(megablox_layers=(every, every))

  def _gmm_stacked(self, megablox_layers):
    """`megablox_layers`: the (layer, acc) reads megablox makes, a tuple of them for each group-size layout of
    `cases` in turn (ragged_dot makes every read)."""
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
    # which serves every layer (jit's cache: the slice is one shape whatever its layer).  The compiles are most of the
    # test, so a megablox read costs what it compiles: compiled in a thread pool they took as long on CI's CPU runners,
    # whose cores the other tests' processes keep busy.
    every = ((0, False), (1, True), (2, False), (2, True))
    for impl in ("ragged_dot", "megablox"):
      for (name, gs, off), megablox_reads in zip(cases, megablox_layers, strict=True):
        ends = np.cumsum(np.asarray(gs))
        lo, hi = int(ends[off] - gs[off]), int(ends[off + G - 1])
        for layer, acc in every if impl == "ragged_dot" else megablox_reads:
          args = (ws, ws[layer], x, c, gs, jnp.int32(off), jnp.int32(hi))
          with self.subTest(impl=impl, case=name, layer=layer, acc=acc):
            (_, ya), (gwa, gxa) = side(*args, impl=impl, layer=layer, acc=acc)
            (_, yb), (gwb, gxb) = side(*args, impl=impl, layer=None, acc=acc)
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


def fresh_kernel_caches():
  """Empty what a new process starts without: jax's caches (jits traced, a
  jitted kernel's trace among them) and the splash kernels' mask-table
  lru_caches (jax's, tokamax's)."""
  from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask_info as jmi

  jax.clear_caches()
  jmi._process_mask.cache_clear()
  if HAVE_TOKAMAX:
    attention.tokamax_splash_module("splash_attention_mask_info")._process_mask.cache_clear()


@testing.needs_devices(4)
class PrecompileIsDeterministic(unittest.TestCase):
  """`precompile` with its thread pool lowers a pipeline to the same HLO run
  after run: it lowers one program at a time and only compiles in threads.

  Lowered in its compile threads, as they once were, the programs of a
  pipeline with tokamax splash attention came out as one of several HLOs:
  tokamax keeps its mask tables in a functools.lru_cache, two threads that
  miss it together each build a copy of their own, and a program traced
  meanwhile can hold two equal copies of a table where one traced alone holds
  one -- a constant more (CPU, 16 processes of a 4-layer pipeline with MTP:
  25 of its 31 programs in two to six versions).  Across the processes of a
  stage that is a different program at one launch, which halts the TPU
  runtime.  Each run here starts from what a new process has (cleared
  caches) and stubs the compiles: the lowered text is the point.  jax's
  splash kernel, a jit, was never affected: jax traces it once per process."""

  # two one-layer chunks, the last with the MTP layer: its fused programs run two attention layers.  One microbatch:
  # a second adds only the accumulating copies of the backward and the fused program, a third of each run's lowering
  # (CPU, single-core: three runs 7-8 s, 11-12 s with them)
  ARGS = TINY_ARGS + ["--mtp", "1", "--weight-dtype", "float32", "--mb", "1"]

  def _lowered(self, attn, runs=3, threads=16):
    """[Counter of (module name, sha256 of the lowered text)] of `runs`
    precompiles of ARGS, each from fresh caches, as the compile stub saw the
    texts; each checked against `program_prints`."""
    out = []
    for _ in range(runs):
      fresh_kernel_caches()
      p = dsp.build(dsp.make_parser().parse_args(self.ARGS + ["--attn", attn]))
      seen = []

      def compile_(lowered, *a, **k):  # no XLA compile: an executable without a fingerprint
        txt = lowered.as_text()
        seen.append((re.match(r"module @(\S+)", txt).group(1), hashlib.sha256(txt.encode()).hexdigest()[:16]))
        return types.SimpleNamespace(runtime_executable=lambda: None)

      with mock.patch.object(jax.stages.Lowered, "compile", compile_), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n, _ = p.precompile(threads=threads)
      self.assertEqual(len(seen), n)
      self.assertEqual(sorted(sha for _, sha in seen), sorted(lw["sha"] for _, _, lw, _ in p.program_prints))
      self.assertTrue(all(x is None for _, _, _, x in p.program_prints))
      out.append(collections.Counter(seen))
    return out

  def _check(self, attn):
    runs = self._lowered(attn)
    differ = sorted({nm for r in runs[1:] for nm, _ in (r - runs[0]) + (runs[0] - r)})
    self.assertEqual(differ, [], f"{attn}: programs lowered differently from run to run")
    self.assertTrue(any("fb_c1" in nm for nm, _ in runs[0]), sorted(runs[0]))

  @unittest.skipUnless(HAVE_TOKAMAX, "needs tokamax")
  def test_tokamax_splash(self):
    self._check("tokamax_splash")

  def test_jax_splash(self):
    self._check("splash")

  def _cli_run(self, extra=()):
    """(main's log, its run record) of a run of TINY_ARGS (and `extra`) from fresh caches, with two warmup steps,
    --grad-digest 1 and --json; the record checked against the file it wrote."""
    fresh_kernel_caches()
    path = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "run.json")
    with contextlib.redirect_stdout(io.StringIO()) as log, warnings.catch_warnings():
      warnings.simplefilter("ignore")
      rec = dsp.main(TINY_ARGS + ["--warmup", "2", "--grad-digest", "1", "--json", path, *extra])
    with open(path) as f:
      self.assertEqual(json.load(f)["programs"], [list(x) for x in rec["programs"]])
    return log.getvalue(), rec

  def _check_cli_log(self, log, rec):
    """What a run's log and record say of its programs and gradient digests -> the digest lines."""
    n = int(re.search(r"precompiled (\d+) programs", log).group(1))
    self.assertEqual(len(rec["programs"]), n)
    # CPU executables print nothing (executable_print: their fingerprints are not stable)
    self.assertTrue(all(len(sha) == 16 and x is None for _, _, sha, x in rec["programs"]), rec["programs"])
    prints = re.findall(r"^stage (\d): (\d+) programs, digest ([0-9a-f]{16})", log, re.M)
    self.assertEqual([s for s, _, _ in prints], ["0", "1"])
    self.assertEqual(sum(int(k) for _, k, _ in prints), n)
    for name, stage, sha, x in rec["programs"]:
      self.assertRegex(log, rf"\n  {name} {sha} \d+B \d+c -\n")
    digests = re.findall(r"^grad digest step (\d) c(\d): (.*)$", log, re.M)
    self.assertEqual([(k, c) for k, c, _ in digests], [("0", "0"), ("0", "1")])
    self.assertIn("token_embedder.embedding=", digests[0][2])
    self.assertIn("logits_dense.kernel=", digests[1][2])
    return digests

  def test_cli_prints_programs_and_grad_digests(self):
    """main logs each stage's programs as precompile printed them (the
    lowered text's sha256, size and constants, the executable's sha256) and
    records them in the run record; --grad-digest N logs, in the first N
    warmup steps, a sha256 of each gradient leaf of every local chunk.  One
    run, of one microbatch of 128-token rows (its precompile compiles 9
    programs, not 11): ~19 s single-core on a CPU, where two runs of TINY_ARGS
    take ~63 s.  test_cli_runs_print_alike runs those on scheduled runs."""
    self._check_cli_log(*self._cli_run(["--mb", "1", "--seq", "128"]))

  @pytest.mark.scheduled_only
  def test_cli_runs_print_alike(self):
    """test_cli_prints_programs_and_grad_digests twice at TINY_ARGS' size
    (two microbatches of 256-token rows; ~63 s single-core on a CPU): two
    runs from scratch print the same programs and the same digests, and
    train alike; test_cli_prints_programs_and_grad_digests is its PR-time
    cover."""
    (log, rec), (log2, rec2) = self._cli_run(), self._cli_run()
    digests = self._check_cli_log(log, rec)
    self.assertEqual(rec["programs"], rec2["programs"])
    self.assertEqual(digests, re.findall(r"^grad digest step (\d) c(\d): (.*)$", log2, re.M))
    self.assertEqual(rec["warmup_losses"], rec2["warmup_losses"])


@pytest.mark.scheduled_only
@testing.needs_devices(4)
class ExplicitSharding(unittest.TestCase):
  """shard_mode='explicit' (ds_ep.StageConfig): Explicit stage-mesh axes, the
  gathered weight copies typed reduced and the gradient accumulators unreduced
  over the axes their gradients are partial sums over -- the programs'
  arguments and outputs typed, their bodies, collectives and folding 'auto''s.
  No MaxText kernel here (`ragged_dot` experts, the argsort dispatch); with
  MaxText's kernels see PipelineVsReference.test_explicit_v_cap2_bitwise_vs_auto,
  with context parallelism cp_test.CPPipeline.test_cp2_explicit_vs_auto."""

  def test_types(self):
    """The stage meshes are Explicit.  Every gathered copy -- gather_first's,
    the update's gather of the next step, a forward's prefetch ('G') and its
    self-prefetch, --no-overlap's stage gather -- is the compute layout typed
    reduced over its leaf's partial axes (both mesh axes; the routed experts
    'fsdp' alone), and every program takes its weights so; every accumulator
    is the compute layout typed unreduced over them, without the leading axis,
    in the same bytes a device as 'auto''s.  And jax's own sum of an
    accumulator -- a jit-level reshard to the storage layout, which adds the
    devices' partials over the unreduced axes -- is the stage's reduce program's
    gradient: an unreduced claim over an axis the partials were already summed
    over would multiply the gradient by that axis's size (an n x bug this check was written for)."""
    ps = {
        ov: pipe(explicit(tiny_xla(**testing.stage_axes())), n_micro=2, global_batch=8, overlap=ov)
        for ov in (True, False)
    }
    auto = pipe(tiny_xla(**testing.stage_axes()), n_micro=2, global_batch=8, overlap=False)
    for p in ps.values():
      self.assertEqual({t for m in p.meshes for t in m.axis_types}, {jax.sharding.AxisType.Explicit})
    self.assertEqual({t for m in auto.meshes for t in m.axis_types}, {jax.sharding.AxisType.Auto})
    self.assertTrue(all(a is b for a, b in zip(dsp.typed_meshes(auto.meshes, "auto"), auto.meshes)))
    lv = lambda t: jax.tree.leaves(t, is_leaf=ds_ep._is_spec)
    cspec = lambda ch: lv(ds_ep.chunk_compute_specs(ch))

    def typed(tree, ch, kind, idx=None, what=""):
      """Every leaf of `tree` (arrays or avals; chunk ch's leaves `idx`) is its compute spec typed `kind`."""
      cs, xs = cspec(ch), jax.tree.leaves(tree)
      idx = range(len(cs)) if idx is None else idx
      self.assertEqual(len(xs), len(idx), what)
      for x, i in zip(xs, idx):
        self.assertEqual(spec_of(x), ds_ep.typed_spec(cs[i], kind), f"{what} chunk {ch.index} leaf {i}")
        self.assertEqual(tuple(x.shape), jax.tree.leaves(ds_ep.chunk_shapes(p.scfg, ch), is_leaf=ds_ep._is_shape)[i])
      return len(xs)

    # every per-microbatch program: its weights in, its gathered leaves and accumulator out
    p = ps[True]
    seen = collections.Counter()
    for c, desc in dict.fromkeys(p.dispatched()):
      av = p._desc_avals(c, desc)
      out = jax.eval_shape(p.progs[c].program(desc), *av)
      kinds = [k for k, _ in desc]
      ch = p.chunks[c]
      if "self_leaves" in dict(desc[0][1]):
        idx = dict(desc[0][1])["self_leaves"]
        rest = [i for i in range(len(cspec(ch))) if i not in idx]
        seen["w"] += typed(av[0], ch, "reduced", rest, f"{desc} weights")
        seen["self-prefetch"] += typed(out[-1], ch, "reduced", idx, f"{desc} self-prefetch")
      elif kinds[0] in "FBA":
        seen["w"] += typed(av[0], ch, "reduced", what=f"{desc} weights")
      if kinds[-1] in "GR":
        kw = dict(desc[-1][1])
        if kinds[-1] == "G":
          seen["prefetch"] += typed(out[-1], kw["other"], "reduced", kw.get("leaves"), f"{desc} prefetch")
        else:  # the leaves of another chunk's accumulator it reduces
          seen["reduced gacc"] += typed(av[-1], kw["other"], "unreduced", kw.get("leaves"), f"{desc} reduce")
      if kinds[0] in "BA" and len(kinds) == 1 + (kinds[-1] == "R") and "rs_self" not in dict(desc[0][1]):
        g = out[-1 - (kinds[-1] == "R") * 2 - (kinds[0] == "A")]  # dx?, gacc[, loss][, grads, sumsq]
        seen["gacc"] += typed(g, ch, "unreduced", what=f"{desc} accumulator")
    self.assertTrue(all(seen[k] for k in ("w", "self-prefetch", "prefetch", "reduced gacc", "gacc")), seen)
    # the stage programs' gathers, and the arrays themselves
    inits = {}
    for ov, p in ps.items():
      inits[ov], wc0 = init_params(p, jax.random.key(1))
      for s, st in enumerate(p.stages):
        chs = p.stage_chunks[s]
        params_av = [p._avals(s, "storage", c) for c in chs]
        for i, w in zip(p.gather_slots[s], wc0[s]):
          fl = st.first_leaves if i == 0 else None
          typed(w, chs[i], "reduced", fl, f"wc0 s{s}")
        if p.overlap:
          grads_av = [p._avals(s, "grads", c) for c in chs]
          opt = {"mu": params_av, "nu": params_av, "count": p._avals(s, "scalar_i")}
          nxt = jax.eval_shape(
              st.update_gather, params_av, opt, grads_av, [p._avals(s, "scalar_f")] * p.S, p._avals(s, "scalar_f")
          )[-1]
          for i, w in zip(p.gather_slots[s], nxt):
            typed(w, chs[i], "reduced", st.first_leaves if i == 0 else None, f"update_gather s{s}")
        else:
          for c, w in zip(chs, jax.eval_shape(st.gather, params_av)):
            typed(w, c, "reduced", what=f"gather s{s}")
    # the accumulators, against 'auto''s bytes and the stage reduce
    p = ps[False]
    params = inits[False]  # init(key 1)'s, above: a second init would compile its programs again for the same weights
    batch = p.synthetic_batch(2)
    gaccs, _ = p.loss_and_grads(params, batch)
    ga_auto, _ = auto.loss_and_grads(auto.params_from_chunks(p.chunk_trees(params)), batch)
    per_device = lambda t: sorted(sh.data.nbytes for x in jax.tree.leaves(t) for sh in x.addressable_shards)
    for s in range(p.S):
      for c, g in zip(p.stage_chunks[s], gaccs[s]):
        typed(g, c, "unreduced", what=f"gacc s{s}")
      self.assertEqual(per_device(gaccs[s]), per_device(ga_auto[s]))
      storage = jax.tree.map(
          lambda sp: NamedSharding(p.meshes[s], sp),
          [ds_ep.chunk_storage_specs(c) for c in p.stage_chunks[s]],
          is_leaf=ds_ep._is_spec,
      )
      summed = jax.jit(lambda g: jax.tree.map(jax.sharding.reshard, g, storage))(gaccs[s])
      grads, _ = p.stages[s].reduce(gaccs[s])
      for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(summed)[0], jax.tree.leaves(grads)):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        np.testing.assert_allclose(
            a,
            b,
            rtol=1e-5,
            atol=1e-6 * np.abs(b).max(),
            err_msg=f"s{s} {jax.tree_util.keystr(path)}: jax's sum of the unreduced "
            f"accumulator is {np.sum(a * b) / np.sum(b * b):.4g} x the reduce's",
        )
    print(
        f"explicit types: {dict(seen)} leaves checked; accumulators as many bytes as auto's, their jax sum "
        "the stage reduce's"
    )

  @testing.slow
  def test_bitwise_vs_auto_circular(self):
    """Circular placement, overlap on (the fusion plan's gathers, reduce-
    scatters and rs_self) and off (the stage gather and reduce): explicit and
    auto give the same gradients, sumsqs and loss, and the same params, losses
    and gradient norms over two steps, bit for bit."""
    for overlap in (True, False):
      runs = [
          mode_run(pipe(sc, n_micro=2, global_batch=8, overlap=overlap), 2, 4)
          for sc in (tiny_xla(**testing.stage_axes()), explicit(tiny_xla(**testing.stage_axes())))
      ]
      assert_same_run(self, runs[1], runs[0], f"circular overlap={overlap}")
      print(
          f'explicit == auto, circular overlap={overlap}: {len(runs[0]["grads"])} gradient leaves, loss '
          f'{runs[0]["loss"]:.6f}, two steps\' params bitwise'
      )

  @testing.slow
  def test_bitwise_vs_auto_pairs_stash(self):
    """V placement under the stash schedule -- 'lite' stash programs, the head's gather and the rs_self of stage 0
    -- and interleaved 1F1B's F&B pair programs with 'lite' stash programs (some inside pairs), with lax FSDP
    collectives: explicit and auto bit for bit (`mode_run`, one step)."""
    sc = tiny_xla(fsdp_collectives="xla", **testing.stage_axes())
    for what, kw in (
        ("v + stash", dict(placement="v", schedule="stash")),
        ("interleaved pairs + stash", dict(schedule="interleaved", pair_stages="all")),
    ):
      runs = []
      for scfg in (sc, explicit(sc)):
        p = pipe(scfg, stash="lite", stash_budget_gib=1.0, n_micro=4, global_batch=16, **kw)
        self.assertTrue(p.modes and (p.fuse or kw["schedule"] == "stash"), what)
        runs.append(mode_run(p, 3, 5, steps=1))
      assert_same_run(self, runs[1], runs[0], what)


@testing.needs_devices(8, "fsdp 2 x expert 2 stages: a reduce-scatter one axis at a time against both at once takes both")
class ReduceAxes(unittest.TestCase):
  """StageConfig.rs_axes under lax FSDP collectives: a gradient leaf stored
  over both mesh axes reduce-scatters in one psum_scatter over both ('joint',
  the default) or one axis at a time ('each': on a v5p-128 stage the joint
  one compiles to a full-size all-reduce, slices_layout_test.
  CompileOnlyTopology.test_reduce_scatters_one_axis_at_a_time)."""

  def test_programs(self):
    """Read off the stage reduce program's jaxpr (nothing compiles): 'each'
    gives every leaf stored over both axes a psum_scatter over 'fsdp' and one
    over 'expert' where 'joint' gives it one over both; the leaves stored over
    one axis reduce alike either way."""

    def scatters(rs_axes):
      p = pipe(tiny_xla(fsdp_collectives="xla", rs_axes=rs_axes), n_micro=2, global_batch=8, overlap=False)
      out = collections.Counter()

      def walk(jaxpr):
        for eqn in jaxpr.eqns:
          if eqn.primitive.name == "reduce_scatter":
            ax = eqn.params["axis_name"]
            out[tuple(ax) if isinstance(ax, (tuple, list)) else (ax,)] += 1
          for v in eqn.params.values():
            for sub in v if isinstance(v, (tuple, list)) else (v,):
              if hasattr(getattr(sub, "jaxpr", sub), "eqns"):
                walk(getattr(sub, "jaxpr", sub))

      walk(jax.make_jaxpr(p.stages[0].reduce)([p._avals(0, "gacc", c) for c in p.stage_chunks[0]]).jaxpr)
      return out, p

    each, p = scatters("each")
    joint, _ = scatters("joint")
    both = sum(
        any(isinstance(d, tuple) and len(d) == 2 for d in sp)
        for c in p.stage_chunks[0]
        for sp in jax.tree.leaves(ds_ep.chunk_storage_specs(c), is_leaf=ds_ep._is_spec)
    )
    self.assertGreater(both, 0)
    self.assertEqual((joint[ds_ep.FE], each[ds_ep.FE]), (both, 0))
    self.assertEqual((each[("fsdp",)], each[("expert",)]), (joint[("fsdp",)] + both, joint[("expert",)] + both))
    print(f"psum_scatters by axes: each {dict(each)}, joint {dict(joint)} ({both} leaves stored over both axes)")

  @pytest.mark.scheduled_only
  def test_each_vs_joint(self):
    """'each' against the monolithic reference (a shard put in the wrong
    place would be far off), its reduces folded into the plan's programs and
    in the stages' reduce programs; and against 'joint': with fp32
    reduce-scatters to float32 rounding, with bf16 ones (the study's rs_dtype)
    within 4 bf16 ulps of each leaf's largest value -- 'each' rounds the sum
    of one axis to bf16 before adding the other's (measured: 2 ulps at most,
    here and on a v6e-4)."""
    p = pipe(tiny_xla(fsdp_collectives="xla", rs_axes="each"), n_micro=2, global_batch=8)
    self.assertEqual({c.rs_axes for c in p.stage_scfg}, {"each"})
    for overlap in (True, False):
      compare_with_reference(self, p, overlap, loss_tol=1e-5, grad_tol=1e-4, sq_tol=1e-4)
    for rs, tol in ((jnp.float32, 2.0**-21), (jnp.bfloat16, 2.0**-6)):
      got = {}
      for axes in ("each", "joint"):
        q = pipe(tiny_xla(fsdp_collectives="xla", rs_dtype=rs, rs_axes=axes), n_micro=2, global_batch=8)
        params, _, wc0 = q.init(jax.random.key(1))
        grads, _, _ = q.loss_and_grads_overlap(params, wc0, q.synthetic_batch(3))
        got[axes] = [np.asarray(x, np.float64) for x in jax.tree.leaves(grads)]
      worst = 0.0
      for a, b in zip(got["each"], got["joint"], strict=True):
        scale = float(np.abs(b).max())
        worst = max(worst, float(np.abs(a - b).max()) / scale)
        self.assertLessEqual(float(np.abs(a - b).max()), tol * scale, jnp.dtype(rs).name)
      print(f"rs_dtype {jnp.dtype(rs).name}: max |each - joint| / max |joint| {worst:.3g}")

  def test_vocab_leaves_stay_joint(self):
    """'each' reduces a leaf with an unsharded dim of 16384 or more that is
    no multiple of 512 (a vocab: libtpu 0.0.46 runs its per-axis pair on the
    TensorCore, ds_ep._RS_ALIGN) in one psum_scatter over both axes, in the
    embedding's orientation and the head's, from either shard mode's
    accumulator block; an aligned one, and a smaller one, one axis at a
    time; the sums are numpy's either way."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:8]).reshape(2, 4), ds_ep.FE)
    rng = np.random.default_rng(0)

    def scatters(jaxpr, out):
      for eqn in jaxpr.eqns:
        if eqn.primitive.name == "reduce_scatter":
          ax = eqn.params["axis_name"]
          out.append(tuple(ax) if isinstance(ax, (tuple, list)) else (ax,))
        for v in eqn.params.values():
          for sub in v if isinstance(v, (tuple, list)) else (v,):
            if hasattr(getattr(sub, "jaxpr", sub), "eqns"):
              scatters(getattr(sub, "jaxpr", sub), out)
      return out

    for rows, joint in ((16400, True), (16896, False), (1000, False)):
      for shape, spec in (((rows, 64), P(None, ds_ep.FE)), ((64, rows), P(ds_ep.FE, None))):
        host = rng.standard_normal((8,) + shape).astype(np.float32)
        g = jax.device_put(host, NamedSharding(mesh, P(ds_ep.FE, None, None)))
        for per_axis, lead in ((True, True), (True, False), (False, True)):

          def body(x, lead=lead, per_axis=per_axis, spec=spec):
            return ds_ep._scatter_leaf(
                x if lead else x[0], spec, P(None, None), jnp.float32, "xla", lead=lead, per_axis=per_axis
            )

          f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=P(ds_ep.FE, None, None), out_specs=spec, check_vma=False))
          want = [ds_ep.FE] if joint or not per_axis else [("fsdp",), ("expert",)]
          with self.subTest(shape=shape, per_axis=per_axis, lead=lead):
            self.assertEqual(scatters(jax.make_jaxpr(f)(g).jaxpr, []), want)
            np.testing.assert_allclose(np.asarray(f(g)), host.sum(0), rtol=1e-5, atol=1e-5)

  def test_flag(self):
    """--rs-axes reaches the StageConfig through `build`, 'joint' by default,
    and the summary names 'each'."""
    ap = dsp.make_parser()
    self.assertEqual(ap.parse_args(TINY_ARGS).rs_axes, "joint")
    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
      ap.parse_args(TINY_ARGS + ["--rs-axes", "both"])
    p, q = (dsp.build(ap.parse_args(TINY_ARGS + ["--rs-axes", r])) for r in ("joint", "each"))
    self.assertEqual((p.scfg.rs_axes, q.scfg.rs_axes), ("joint", "each"))
    self.assertNotIn("rs_axes", p.summary())
    self.assertIn("rs_axes=each", q.summary())


def _collective_axes(jaxpr, prim, out=None):
  """The mesh axes of every `prim` (all_gather, ...) in `jaxpr` and its
  sub-jaxprs, in order, each as a tuple."""
  out = [] if out is None else out
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == prim:
      ax = eqn.params["axis_name"]
      out.append(tuple(ax) if isinstance(ax, (tuple, list)) else (ax,))
    for v in eqn.params.values():
      for sub in v if isinstance(v, (tuple, list)) else (v,):
        if hasattr(getattr(sub, "jaxpr", sub), "eqns"):
          _collective_axes(getattr(sub, "jaxpr", sub), prim, out)
  return out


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


# A first, a middle (two layers) and a last chunk of tiny's model: every weight
# layout the pipeline gathers (the embedding, the head and the layer leaves).
_ALL_LAYOUTS = (
    ds_ep.ChunkSpec(index=0, layers=(0,), first=True, last=False, stage=0),
    ds_ep.ChunkSpec(index=1, layers=(1, 2), first=False, last=False, stage=0),
    ds_ep.ChunkSpec(index=2, layers=(3,), first=False, last=True, stage=0),
)


@testing.needs_devices(8, "fsdp 2 x expert 2 stages: a gather one axis at a time against both at once takes both")
class GatherAxes(unittest.TestCase):
  """StageConfig.gather_axes under lax FSDP collectives: a weight stored over
  both mesh axes gathers in one all_gather over both ('joint', the default)
  or one axis at a time, the minor first ('each': on a stage of a
  multi-slice v5p program the joint one compiles to a zero buffer and a
  full-size all-reduce, each to native SparseCore all-gathers)."""

  @pytest.mark.scheduled_only
  def test_each_is_joint_bit_for_bit(self):
    """Every leaf layout the pipeline gathers, from random fp32 shards on a
    2 x 4, a 4 x 2 and a 1 x 8 ('fsdp' of one device) stage mesh: 'each'
    gives the joint gather's bf16 leaf bit for bit -- the whole leaf, cast,
    as the compute layout holds it -- with one all_gather a mesh axis of more
    than one device, 'expert' (the minor) first, where 'joint' gathers over
    both at once; a leaf stored over one axis gathers alike either way."""
    scfg = tiny_xla(layers=4, fsdp_collectives="xla")
    rng = np.random.default_rng(0)
    n = 0
    for grid in ((2, 4), (4, 2), (1, 8)):
      mesh = jax.sharding.Mesh(np.array(jax.devices()[:8]).reshape(grid), ds_ep.FE)
      for ch in _ALL_LAYOUTS:
        lv = lambda t, leaf: jax.tree.leaves(t, is_leaf=leaf)
        for name, shape, ss, cs in zip(
            ds_ep.leaf_names(ch),
            lv(ds_ep.chunk_shapes(scfg, ch), ds_ep._is_shape),
            lv(ds_ep.chunk_storage_specs(ch), ds_ep._is_spec),
            lv(ds_ep.chunk_compute_specs(ch), ds_ep._is_spec),
        ):
          x = rng.standard_normal(shape).astype(np.float32)
          xd = jax.device_put(x, NamedSharding(mesh, ss))
          got = {}
          for per_axis in (False, True):
            f = jax.jit(
                jax.shard_map(
                    lambda a, ss=ss, cs=cs, per_axis=per_axis: ds_ep._gather_leaf(
                        a, ss, cs, jnp.bfloat16, "xla", per_axis
                    ),
                    mesh=mesh,
                    in_specs=ss,
                    out_specs=cs,
                    check_vma=False,
                )
            )
            got[per_axis] = (np.asarray(f(xd)), _collective_axes(jax.make_jaxpr(f)(xd).jaxpr, "all_gather"))
          what = f"{grid} chunk {ch.index} {name}"
          np.testing.assert_array_equal(got[True][0], got[False][0], err_msg=what)
          np.testing.assert_array_equal(got[False][0], np.asarray(jnp.asarray(x, jnp.bfloat16)), err_msg=what)
          joint, each = got[False][1], got[True][1]
          if ds_ep.FE in [tuple(ds_ep._axes_of(s)) for s in ss]:
            self.assertEqual(joint, [ds_ep.FE], what)
            self.assertEqual(each, [(a,) for a in reversed(ds_ep.FE) if dict(zip(ds_ep.FE, grid))[a] > 1], what)
            n += 1
          else:
            self.assertEqual(each, joint, what)
    self.assertEqual(n, 3 * (7 + 6 + 7))  # chunk 0: 6 layer leaves + the embedding; chunk 2: + the head

  @pytest.mark.scheduled_only
  def test_pipeline_bitwise(self):
    """A pipeline gathering one axis at a time trains as the joint one does,
    bit for bit -- its gradients, sums of squares, losses and the params of
    two steps -- with the fusion plan (the prefetch parts, the self-prefetch,
    gather_first and update_gather) and without it (the stages' gather
    programs); and its programs gather over one axis at a time: the stage's
    gather_first / gather, and each forward that gathers (ChunkPrograms' own
    flag), whose joint gathers under 'joint' are one a leaf stored over both
    axes -- six of chunk 2's sixteen in its prefetch part (wq_a, wkv_a, out,
    the shared experts), none in the self-prefetch (routed experts, stored
    over one axis a dim) -- and none under 'each'."""
    for overlap in (True, False):
      runs = {}
      for axes in ("joint", "each"):
        p = pipe(
            tiny_xla(fsdp_collectives="xla", gather_axes=axes),
            n_micro=2,
            global_batch=8,
            fsdp_scope="step",
            overlap=overlap,
        )
        self.assertEqual({c.gather_axes for c in p.stage_scfg}, {axes})
        st = p.stages[0]
        params = [p._avals(0, "storage", c) for c in p.stage_chunks[0]]
        prog = st.gather_first if overlap else st.gather
        ag = _collective_axes(jax.make_jaxpr(prog)(params).jaxpr, "all_gather")
        self.assertEqual(ds_ep.FE in ag, axes == "joint", (overlap, axes, ag))
        both = {}
        for op in p.ops():
          if op.pf or op.self_pf:
            b, idx = op.pf or (op.c, p.routed_leaves)
            ss = jax.tree.leaves(ds_ep.chunk_storage_specs(p.chunks[b]), is_leaf=ds_ep._is_spec)
            both[p.op_name(op.j)] = n = sum(ds_ep.FE in [tuple(ds_ep._axes_of(s)) for s in ss[i]] for i in idx)
            ag = _collective_axes(_program_jaxpr(p, op), "all_gather")
            self.assertEqual(ag.count(ds_ep.FE), n if axes == "joint" else 0, (axes, p.op_name(op.j), ag))
        self.assertEqual(both, {"0F0": 0, "0F1": 6} if overlap else {}, axes)
        runs[axes] = mode_run(p, 1, 3)
      assert_same_run(self, runs["each"], runs["joint"], f"overlap {overlap}: each vs joint")

  def test_flag(self):
    """--gather-axes reaches the StageConfig through `build`, 'joint' by
    default; the summary names 'each'; anything else is refused."""
    ap = dsp.make_parser()
    self.assertEqual(ap.parse_args(TINY_ARGS).gather_axes, "joint")
    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
      ap.parse_args(TINY_ARGS + ["--gather-axes", "both"])
    with self.assertRaisesRegex(ValueError, "gather_axes"):
      tiny(gather_axes="both")
    p, q = (dsp.build(ap.parse_args(TINY_ARGS + ["--gather-axes", g])) for g in ("joint", "each"))
    self.assertEqual((p.scfg.gather_axes, q.scfg.gather_axes), ("joint", "each"))
    self.assertNotIn("gather_axes", p.summary())
    self.assertIn("gather_axes=each", q.summary())


def _program_jaxpr(p, op):
  """The jaxpr of `op`'s program in pipeline `p`, traced as the top-level jit
  it is (`.trace`): a pinned program carries compiler options on TPU, and jax
  refuses to stage such a jit inside jax.make_jaxpr or another jit."""
  return p.progs[op.c].program(op.desc).trace(*p._desc_avals(op.c, op.desc)).jaxpr


@testing.needs_devices(4)
class DenseLayers(unittest.TestCase):
  """--dense-layers (DeepSeekConfig.first_num_dense_layers): DeepSeek-V3's
  first decoder layers have a dense MLP of width --mlp in place of the
  experts.  They run first in chunk 0 (ds_ep.ChunkSpec.dense), stacked as
  their own leaves ('dense_layers') -- or one subtree each under layer_tree
  'per_layer' (ChunkSpec.dense_kinds) -- unsplit even under batch split."""

  def _scfg(self, **kw):
    scfg = tiny_xla(layers=6, **testing.stage_axes(), **kw)
    return dataclasses.replace(scfg, model=scfg.model.replace(first_num_dense_layers=2, mlp_dim=384))

  @pytest.mark.scheduled_only
  def test_matches_reference(self):
    """fp32 on XLA's ops: a step with two dense layers is the monolithic
    reference's to rounding, unsplit and batch split (top-k routing).  Two
    rows a device a microbatch, the fewest the split takes."""
    for split in (False, True):
      with self.subTest(batch_split=split):
        p = dsp.Pipeline(
            self._scfg(random_routing=False, batch_split=split, batch_split_impl="native"),
            n_stages=2,
            chunks_per_stage=2,
            n_micro=2,
            global_batch=stage_rows(16),
            seq=256,
            overlap=True,
        )
        compare_with_reference(self, p, True, loss_tol=1e-5, grad_tol=1e-4, sq_tol=1e-4)

  @pytest.mark.scheduled_only
  def test_dense_only_chunk_zero(self):
    """A layer split's 0 for chunk 0 leaves it the embedding and the dense layers alone -- a lighter first stage,
    whose chunk-0 backward would otherwise pair with a later chunk's forward into the slowest program pair of the
    interleaved order (DeepSeek-V3 on 16 GB200 stages) -- and under batch split it runs the plain path (no MoE layer
    to split) beside the split chunks: the monolith's numbers."""
    p = dsp.Pipeline(
        self._scfg(random_routing=False, **NATIVE_SPLIT),
        n_stages=2,
        chunks_per_stage=2,
        n_micro=2,
        global_batch=stage_rows(16),  # two rows a device a microbatch, the fewest the split takes
        seq=256,
        overlap=True,
        layer_split=(0, 2, 1, 1),
    )
    self.assertEqual([(c.layers, c.dense) for c in p.chunks], [((), 2), ((0, 1), 0), ((2,), 0), ((3,), 0)])
    self.assertEqual([pr.split for pr in p.progs], [False, True, True, True])
    compare_with_reference(self, p, True, loss_tol=1e-5, grad_tol=1e-4, sq_tol=1e-4)

  @testing.slow
  def test_per_layer(self):
    """layer_tree 'per_layer' (the GPU default), each dense layer a subtree as each MoE layer is: the monolithic
    reference's numbers, unsplit, and batch split with a chunk 0 of dense layers alone; and against
    maxtext.experimental.mpmd.jax.deepseek,
    the independent port (every token taking all experts: ds_ep_parity's docstring), whose stacked tree ds_ep_parity
    maps the per-layer one to and from: the same loss and gradients but for fp32 reassociation, to
    test_route_weights_matches_independent_port's bounds (loss 1.5e-7, worst leaf 1.9e-6 measured)."""
    from maxtext.experimental.mpmd.jax import ds_ep_parity as par

    for split, layer_split in ((False, None), (True, (0, 2, 1, 1))):
      with self.subTest(batch_split=split):
        p = dsp.Pipeline(
            self._scfg(random_routing=False, batch_split=split, batch_split_impl="native", layer_tree="per_layer"),
            n_stages=2,
            chunks_per_stage=2,
            n_micro=2,
            global_batch=16,
            seq=256,
            overlap=True,
            layer_split=layer_split,
        )
        self.assertEqual([c.dense_kinds for c in p.chunks], [("mla", "mla"), (), (), ()])
        compare_with_reference(self, p, True, loss_tol=1e-5, grad_tol=1e-4, sq_tol=1e-4)
    scfg = self._scfg(random_routing=False, layer_tree="per_layer")
    p = dsp.Pipeline(
        dataclasses.replace(scfg, model=scfg.model.replace(num_experts_per_tok=8)),
        n_stages=2,
        chunks_per_stage=2,
        n_micro=2,
        global_batch=8,
        seq=256,
    )
    params, _, wc0 = p.init(jax.random.key(0))
    tokens = np.random.default_rng(0).integers(0, scfg.model.vocab_size, size=(p.gbs, p.seq), dtype=np.int32)
    targets = np.roll(tokens, -1, axis=1)
    loss, grads = par.mpmd_loss_and_grads(p, params, wc0, p.put_batch(tokens, targets))
    ref_loss, ref = par.port_loss_and_grads(p, [[par.to_host(t) for t in ps] for ps in params], tokens, targets)
    rows, cos, ratio = par.errors(p, grads, ref)
    self.assertLess(abs(loss - ref_loss) / ref_loss, 1e-6)
    self.assertLess(rows[0][0], 2e-5, rows[:3])
    self.assertGreater(cos, 1 - 1e-9)

  def test_chunks_and_leaves(self):
    """Chunk 0 holds the dense layers (MoE layer ids stay the routing keys'),
    their leaves are named 'dense.*' and gathered like the shared expert's;
    a stash mode (up front, in Pipeline) and a chunk without an MoE layer are
    refused -- but under a layer split that counts every layer, where the
    dense layers may span the first chunks (exact_dsv3_test), a later chunk's
    dense layers build."""
    p = pipe(self._scfg(), n_micro=2, global_batch=16)
    self.assertEqual([(c.layers, c.dense) for c in p.chunks], [((0,), 2), ((1,), 0), ((2,), 0), ((3,), 0)])
    names = ds_ep.leaf_names(p.chunks[0])
    self.assertIn("dense.mlp.wi_0", names)
    self.assertNotIn("dense.mlp.wi_0", ds_ep.leaf_names(p.chunks[1]))
    self.assertEqual(len(names), len(set(names)))
    shapes = ds_ep.chunk_shapes(p.scfg, p.chunks[0])["dense_layers"]
    self.assertEqual(shapes["mlp"]["wi_0"]["kernel"], (2, 256, 384))
    self.assertEqual(
        ds_ep.chunk_storage_specs(p.chunks[0])["dense_layers"]["mlp"]["wo"]["kernel"], P(None, None, ds_ep.FE)
    )
    self.assertEqual(p.progs[0].n_res, 2 + 1)  # the embedding's and each dense layer's output
    with self.assertRaisesRegex(ValueError, "holds dense layers"):
      p.progs[0].build_stash("lite")
    later = ds_ep.ChunkPrograms(
        p.scfg, dataclasses.replace(p.chunks[1], dense=1), p.meshes[1], p.mbs, p.seq, float(p.gbs * p.seq)
    )
    self.assertEqual((later.nd, later.n_res), (1, 1))  # the MoE layer's input: its dense layer's output
    for kw in (
        dict(schedule="stash", stash="lite"),
        dict(schedule="interleaved", stash="lite", n_micro=4),
    ):
      with self.subTest(**kw), self.assertRaisesRegex(ValueError, "no stash policy with dense layers"):
        pipe(self._scfg(), **{"n_micro": 2, "global_batch": 16, **kw})
    scfg = self._scfg()
    for layers, dense in ((2, 2), (6, -1)):  # every layer dense (0 MoE layers a chunk); a negative count
      bad = dataclasses.replace(scfg, model=scfg.model.replace(num_decoder_layers=layers, first_num_dense_layers=dense))
      with self.subTest(layers=layers, dense=dense), self.assertRaisesRegex(ValueError, ">= 1 MoE layer each"):
        pipe(bad, n_micro=2, global_batch=16)

  def test_flag(self):
    """--dense-layers / --mlp reach the model through `build`; the summary
    names them, and MaxText's FLOP accounting counts their MLP."""
    ap = dsp.make_parser()
    p = dsp.build(
        ap.parse_args(TINY_ARGS + ["--layers", "4", "--dense-layers", "2", "--mlp", "384", "--vv", "1", "--gbs", "8"])
    )
    self.assertEqual((p.scfg.model.first_num_dense_layers, p.scfg.model.mlp_dim), (2, 384))
    self.assertEqual([c.dense for c in p.chunks], [2, 0])
    self.assertIn("2 MoE layers after 2 dense (mlp 384, in chunk 0)", p.summary())
    w_dense, _ = dsp.maxtext_training_flops(p.scfg.model, 1, 256)
    w_moe, _ = dsp.maxtext_training_flops(p.scfg.model.replace(first_num_dense_layers=0), 1, 256)
    self.assertNotEqual(w_dense, w_moe)


@testing.needs_devices(4)
class ExpertWeights(unittest.TestCase):
  """--expert-weights (StageConfig.expert_weights): the routed experts'
  grouped matmuls read a layer's weights in place in the chunk's stacked
  leaves ('stacked', the default) or from a per-layer slice ('sliced')."""

  def _calls(self, scfg, **kw):
    """Every named_gmm call of the forward, backward and fused last-chunk
    programs as they trace: (program, name, (stacked weight's shape, layer)
    or None)."""
    calls, real = [], ds_ep.named_gmm

    def spy(name, *a, stacked=None, **k):
      calls.append((prog, name, None if stacked is None else (tuple(stacked[0].shape), stacked[1])))
      return real(name, *a, stacked=stacked, **k)

    p = pipe(scfg, n_micro=2, global_batch=16, fsdp_scope="step", **kw)
    out = {}
    with mock.patch.object(ds_ep, "named_gmm", spy):
      for prog, c, kind in (("F", 1, "F"), ("B", 1, "B"), ("A", 3, "F")):
        op = next(o for o in p.ops() if (o.c, o.kind) == (c, kind))
        _program_jaxpr(p, op)
    for prog, name, st in calls:
      out.setdefault(prog, []).append((name, st))
    return p, out

  @testing.needs_devices(4)
  def test_programs_read_stacked(self):
    """Under 'stacked' every expert grouped matmul of every program, split or
    not, gets its layer's block of the chunk's stacked leaf -- each layer's
    three weights at their layer index -- and under 'sliced' none does."""
    for split in (False, True):
      scfg = tiny_xla(layers=8, batch_split=split, batch_split_impl="native", **testing.stage_axes())
      p, out = self._calls(scfg)
      cfg, n = scfg.model, len(p.chunks[1].layers)
      el = cfg.num_experts // scfg.ep
      want = {
          "gmm_wi_0": (n, el, cfg.emb_dim, cfg.moe_mlp_dim),
          "gmm_wi_1": (n, el, cfg.emb_dim, cfg.moe_mlp_dim),
          "gmm_wo": (n, el, cfg.moe_mlp_dim, cfg.emb_dim),
      }
      for prog, calls in out.items():
        with self.subTest(split=split, program=prog):
          self.assertTrue(calls)
          self.assertEqual(
              sorted({(name, st[1]) for name, st in calls}), sorted((name, l) for name in want for l in range(n))
          )
          for name, st in calls:
            self.assertEqual(st[0], want[name])
      _, out = self._calls(dataclasses.replace(scfg, expert_weights="sliced"))
      self.assertTrue(all(st is None for calls in out.values() for _, st in calls), split)

  def test_flag(self):
    """--expert-weights reaches the stage config through `build`; the summary
    names 'sliced'."""
    ap = dsp.make_parser()
    p = dsp.build(ap.parse_args(TINY_ARGS))
    self.assertEqual(p.scfg.expert_weights, "stacked")
    self.assertNotIn("expert_weights", p.summary())
    p = dsp.build(ap.parse_args(TINY_ARGS + ["--expert-weights", "sliced"]))
    self.assertEqual(p.scfg.expert_weights, "sliced")
    self.assertIn("expert_weights=sliced", p.summary())
    with self.assertRaisesRegex(ValueError, "expert_weights must be one of"):
      tiny_xla(expert_weights="views")

  @pytest.mark.scheduled_only
  @testing.needs_devices(8, "two stages of fsdp 2 x ep 2")
  @testing.needs_ynn_off(
      "on jaxlib 0.12.0.1 with them on both unsplit runs' gradients come out wrong, up to 1e4x the values with them "
      "off (the losses agree), and the two part in 57 of 67 leaves: 3 of 3 runs (on 0.12.1 the two part too, 2 of "
      "2); with them off, and on jaxlib 0.11.1 either way, the two agree bit for bit",
      jaxlib_before=testing.YNN_BUG_JAXLIBS_BEFORE,
  )
  def test_stacked_matches_sliced_bitwise(self):
    """MaxText's kernels in bf16, unsplit and split: a step reading the
    stacked leaves is the sliced step's, loss and every gradient, bit for
    bit."""
    for split in (False, True):
      out = []
      for ew in EXPERT_WEIGHT_MODES:
        p = dsp.Pipeline(
            tiny(layers=4, batch_split=split, batch_split_impl="native", expert_weights=ew),
            n_stages=2,
            chunks_per_stage=2,
            n_micro=2,
            global_batch=16,
            seq=256,
            init_by_chunk=True,
        )
        grads, _, lacc = run_pipe(p, 5, 6)
        out.append((p.chunk_trees(grads), float(jnp.sum(lacc))))
      with self.subTest(split=split):
        assert_bitwise(self, out[0][0], out[1][0], "gradients by chunk")
        self.assertEqual(out[0][1], out[1][1])


EXPERT_WEIGHT_MODES = ("stacked", "sliced")


if __name__ == "__main__":
  unittest.main()
