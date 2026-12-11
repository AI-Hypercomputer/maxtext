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

"""CPU check of ds_ep's context parallelism (StageConfig.cp): a sequence cut into cp chunks, one row a device.

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
        python3 -m pytest tests/unit/mpmd_test/cp_test.py -q

MLA over the chunks (each device's queries against the kv latents its 'expert' ring neighbours hold) must be MLA over
the whole sequence, output and gradients; and a pipeline of cp=2 / cp=4 microbatches must train like one of whole
sequences on the same tokens (cp=1 at fewer, longer microbatches), in fp32.
"""

import dataclasses
import functools
import unittest
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from packaging.version import Version
import pytest

from maxtext.experimental.mpmd.jax.deepseek import attention
from maxtext.experimental.mpmd.jax.deepseek import rope
from maxtext.experimental.mpmd.jax.deepseek.config import DeepSeekConfig
from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import testing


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
  """The attention's weights, drawn on the host from numpy's generator (as jax.random draws, each leaf shape compiled
  a program): the norm scales 1 + 0.1 N(0, 1), every kernel N(0, 1) / sqrt(its first dim)."""
  rng = np.random.default_rng(seed)
  out = {}
  for name, leaf in ds_ep.layer_shapes(cfg)["self_attention"].items():
    k, shape = next(iter(leaf.items()))
    draw = rng.standard_normal(shape)
    out[name] = {k: (1.0 + 0.1 * draw if k == "scale" else draw * shape[0] ** -0.5).astype(np.float32)}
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


@functools.cache
def _chunked_out_and_grads(cp, ep, kernel, seq, has_segments):
  """_out_and_grads of attention.mla with ds_ep.cp_kv_context over the sequences x [ep // cp, seq, D], each cut into
  cp chunks on cp devices of an 'expert' axis of ep, one row a device, jitted: one program a layout, kernel and kind
  of segment ids (none or some), which the checks of it share -- the weights, inputs and ids are its arguments."""
  cfg = attn_cfg(kernel, seq)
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
  b, s = ep // cp, seq // cp  # sequences: one row a device
  freqs = rope.freqs_cis_for(cfg, seq)
  mesh = Mesh(np.array(jax.devices()[:ep]).reshape(1, ep), ds_ep.FE)

  def local(w, x, seg):  # x: this device's row, [1, s, D]; seg its ids, [1, s]
    pos = ds_ep.cp_chunk(scfg) * s + jnp.arange(s, dtype=jnp.int32)[None]
    return attention.mla(w, x, pos, seg, freqs, cfg, kv_context=ds_ep.cp_kv_context(scfg))

  sspec = P(ds_ep.FE) if has_segments else None
  sharded = jax.shard_map(local, mesh=mesh, in_specs=(P(), P(ds_ep.FE), sspec), out_specs=P(ds_ep.FE), check_vma=False)

  def chunked(w, x, seg):  # [b, seq, D] -> rows [b * cp, s, D] (chunk-major per sequence)
    put = lambda a: jax.device_put(a.reshape(b * cp, s, *a.shape[2:]), NamedSharding(mesh, P(ds_ep.FE)))
    return sharded(w, put(x), None if seg is None else put(seg)).reshape(b, seq, D)

  return jax.jit(functools.partial(_out_and_grads, chunked))


@testing.needs_devices(4)
class CPAttention(unittest.TestCase):
  """attention.mla with ds_ep.cp_kv_context on cp devices of an 'expert' axis (each holding one chunk of every
  sequence of its ring) against attention.mla over the whole sequences: output, input and every weight gradient."""

  def _check(self, cp, ep, kernel, SEQ=SEQ, segments="ones"):
    """`segments`: the sequences' segment ids -- 'ones' (one document each, as layer_fwd's synthetic data), None
    (no ids: the chunk mask is the keys' ids alone) or 'packed' (documents of 96 tokens, numbered on from 1 and
    starting at another offset in each sequence, so some cross a chunk boundary)."""
    cfg = attn_cfg(kernel, SEQ)
    B = ep // cp  # sequences: one row a device
    w = mla_params(cfg)
    x, probe = (np.random.default_rng(seed).standard_normal((B, SEQ, D)).astype(np.float32) for seed in (1, 2))
    freqs = rope.freqs_cis_for(cfg, SEQ)
    seg = {  # built in numpy: as jnp ops, each compiled on its own at every new shape
        "ones": np.ones((B, SEQ), np.int32),
        None: None,
        "packed": 1 + (np.arange(SEQ, dtype=np.int32)[None] + 40 * np.arange(B, dtype=np.int32)[:, None]) // 96,
    }[segments]
    seg = None if seg is None else jnp.asarray(seg)
    want, gw_want, gx_want = _whole_out_and_grads(w, x, seg, probe, freqs, cfg)
    got, gw_got, gx_got = _chunked_out_and_grads(cp, ep, kernel, SEQ, seg is not None)(w, x, seg, probe)
    errs = {"out": _rel(got, want), "dx": _rel(gx_got, gx_want)}
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(gw_got)[0], jax.tree.leaves(gw_want)):
      errs["d" + jax.tree_util.keystr(path)] = _rel(a, b)
    worst = max(errs, key=errs.get)
    print(f"cp={cp} ep={ep} {kernel} segments={segments}: worst rel err {errs[worst]:.2e} ({worst})")
    for k, e in errs.items():
      self.assertLess(e, 2e-5, f"cp={cp} {kernel} segments={segments} {k}: {e:.3g}")
    return errs

  @testing.needs_devices(8, "cp 2 and 4 over expert axes of up to 8")
  def test_reference_kernel(self):
    for cp, ep in ((2, 2), (2, 4), (4, 4), (4, 8)):
      with self.subTest(cp=cp, ep=ep):
        self._check(cp, ep, "reference")

  def test_without_segment_ids(self):
    """mla's segment_ids may be None: the later chunks are still masked (the keys' ids alone), on every kernel.  The
    reference kernel at cp 4 and splash at cp 2: the every-PR check of test_without_segment_ids_every_layout
    (scheduled_only: both kernels at both)."""
    for kernel, seq, cp, ep in (("reference", SEQ, 4, 4), ("splash", 512, 2, 2)):
      with self.subTest(kernel=kernel, cp=cp, ep=ep):
        self._check(cp, ep, kernel, SEQ=seq, segments=None)

  # PR-time cover: test_without_segment_ids (each kernel at one cp)
  @pytest.mark.scheduled_only
  def test_without_segment_ids_every_layout(self):
    """test_without_segment_ids on both kernels at cp 2 x ep 2 and cp 4 x ep 4."""
    for kernel, seq in (("reference", SEQ), ("splash", 512)):
      for cp, ep in ((2, 2), (4, 4)):
        with self.subTest(kernel=kernel, cp=cp, ep=ep):
          self._check(cp, ep, kernel, SEQ=seq, segments=None)

  def test_packed_segment_ids(self):
    """Packed sequences: each slot's keys carry their chunk's own document ids, the later chunks' taken out.  Two
    sequences at cp 2 over an expert axis of 4 on the reference kernel -- cp < ep, so cp_kv_context's ppermute runs
    over two rings of two -- and splash's packed check in test_splash_kernel, at cp 4, through the programs of its own
    first check.  test_packed_segment_ids_every_layout runs both kernels at every (cp, ep) on scheduled runs."""
    self._check(2, 4, "reference", segments="packed")

  # PR-time cover: test_packed_segment_ids (the reference kernel at cp 2 x ep 4) and test_splash_kernel (splash at cp 4)
  @pytest.mark.scheduled_only
  def test_packed_segment_ids_every_layout(self):
    """test_packed_segment_ids on both kernels at cp 2 x ep 2, cp 2 x ep 4 and cp 4 x ep 4 (~15 s on CI's CPU
    runners); test_packed_segment_ids and test_splash_kernel are its PR-time cover."""
    for kernel, seq in (("reference", SEQ), ("splash", 512)):
      for cp, ep in ((2, 2), (2, 4), (4, 4)):
        with self.subTest(kernel=kernel, cp=cp, ep=ep):
          self._check(cp, ep, kernel, SEQ=seq, segments="packed")

  def test_splash_kernel(self):
    """The jax splash kernel (--attn splash, the runs'), interpret mode off TPU, at cp 4: one document a sequence (the
    runs'), then packed ones (test_packed_segment_ids' check on splash) through the same two programs.  The every-PR
    check of test_splash_kernel_every_layout (scheduled_only: cp 2 too) and, packed, of
    test_packed_segment_ids_every_layout."""
    for segments in ("ones", "packed"):
      with self.subTest(segments=segments):
        self._check(4, 4, "splash", SEQ=512, segments=segments)

  # PR-time cover: test_splash_kernel (cp 4)
  @pytest.mark.scheduled_only
  def test_splash_kernel_every_layout(self):
    """test_splash_kernel at cp 2 x ep 2 and cp 4 x ep 4."""
    for cp, ep in ((2, 2), (4, 4)):
      with self.subTest(cp=cp, ep=ep):
        self._check(cp, ep, "splash", SEQ=512)

  def skip_unless_tokamax_splash_works(self):
    """Skips without tokamax, and where its splash is known wrong in interpret mode."""
    if not HAVE_TOKAMAX:
      self.skipTest("needs tokamax")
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

  def test_tokamax_splash_kernel(self):
    """tokamax's splash kernel at cp 4: the every-PR check of test_tokamax_splash_kernel_every_layout (scheduled_only:
    cp 2 too)."""
    self.skip_unless_tokamax_splash_works()
    self._check(4, 4, "tokamax_splash", SEQ=512)

  # PR-time cover: test_tokamax_splash_kernel (cp 4)
  @pytest.mark.scheduled_only
  def test_tokamax_splash_kernel_every_layout(self):
    """test_tokamax_splash_kernel at cp 2 x ep 2 and cp 4 x ep 4."""
    self.skip_unless_tokamax_splash_works()
    for cp, ep in ((2, 2), (4, 4)):
      with self.subTest(cp=cp, ep=ep):
        self._check(cp, ep, "tokamax_splash", SEQ=512)

  def test_offset_and_kv_segments_reference(self):
    """attention_op's offset / kv_segment_ids on the reference kernel against an explicit mask: the inputs drawn on
    the host and both sides one jitted program (eager, each of their ops compiled on its own)."""
    cfg = attn_cfg("reference")
    b, t, s, n, d = 1, 64, 128, 2, 32
    rng = np.random.default_rng(3)
    q, k, v = (rng.standard_normal((b, l, n, d)).astype(np.float32) for l in (t, s, s))
    qseg = np.ones((b, t), np.int32)
    kseg = np.concatenate([np.zeros((b, 32), np.int32), np.ones((b, s - 32), np.int32)], axis=1)

    @jax.jit
    def both(q, k, v, qseg, kseg):
      out = attention.attention_op(q, k, v, qseg, cfg, kseg, s - t)
      keep = (jnp.arange(s)[None, :] <= jnp.arange(t)[:, None] + (s - t)) & (kseg[0] == 1)[None, :]
      logits = jnp.einsum("bqhd,bkhd->bhqk", q, k)
      p = jax.nn.softmax(jnp.where(keep[None, None], logits, -1e30), axis=-1)
      return out, jnp.einsum("bhqk,bkhd->bqhd", p, v)

    self.assertLess(_rel(*both(q, k, v, qseg, kseg)), 1e-5)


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

  def _check(self, cp, fsdp, ep, gbs, kernel, overlap, **kw):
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
    p = mk(cp, gbs * cp // per_stage, **kw)  # one row a stage device
    q = mk(1, gbs // per_stage)  # whole sequences: fewer microbatches
    self.assertEqual((p.rows, p.row_len, q.rows, q.row_len), (per_stage, seq // cp, per_stage, seq))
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
    from tests.unit.mpmd_test.ds_ep_test import tiny_xla

    scfg = tiny_xla(layers=4)
    p = dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=8, seq=256, cp=2)
    self.assertEqual((p.cp, p.scfg.cp, p.mbs, p.rows, p.row_len), (2, 2, 2, 4, 128))
    a = np.arange(2 * 256).reshape(2, 256)
    np.testing.assert_array_equal(p.cp_rows(a), a.reshape(4, 128))
    self.assertIn("cp=2: 4 rows of 128", p.summary())
    with self.assertRaisesRegex(ValueError, "exactly one a stage device"):
      dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=2, n_micro=2, global_batch=8, seq=256, cp=2)
    with self.assertRaisesRegex(ValueError, "dividing ep=2"):
      dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=2, n_micro=8, global_batch=8, seq=256, cp=4)


# The classes that run on every PR alone share one CI worker (xdist_group): a worker that enters another test module
# clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.  The classes
# with scheduled tests are left to spread over the workers, so that a scheduled run does not serialize them.
@pytest.mark.xdist_group(name="cp_test.every_pr")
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


if __name__ == "__main__":
  unittest.main()
