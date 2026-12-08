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

"""CPU checks of the MPMD pipeline's Qwen3.5-family layers (Qwen3.8-2.4T-A95B, Qwen3.5-397B-A17B).

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
        python3 -m pytest tests/unit/mpmd_test/ds_ep_qwen_test.py -q

`ds_ep` builds the Qwen3.5 family's layers when `StageConfig.model` is a
`maxtext.experimental.mpmd.jax.qwen35.config.Qwen35Config`
(MaxText's `decoder_block: qwen3_5`: three Gated DeltaNet layers then one gated full-attention layer, every layer
MoE with a sigmoid-gated shared expert).  What `ds_ep_test` holds for DeepSeek-V3, this file holds for them:

  * the chunk trees, specs and layer kinds, the refusals, the `--model` flags and MaxText's FLOPs -- nothing
    compiled;
  * one chunk's programs against `maxtext.experimental.mpmd.jax.qwen35.model.decoder_layer`, and the MoE half against
    `maxtext.experimental.mpmd.jax.qwen35.moe.sparse_moe_block` (the port, MaxText's numerics), forward and backward;
  * the whole pipeline against `ds_ep_test.reference` (the monolith) and against
    `maxtext.experimental.mpmd.jax.qwen35.train`'s loss
    (the port), in fp32 on XLA's ops -- `ragged_dot` experts, the argsort dispatch -- at rounding-level bounds;
    the repeat scope bit for bit against the step scope;
  * batch split (QwenBatchSplit): the GDN or attention mixer in the phase where DeepSeek's attention runs, against
    the unsplit monolith (top-k) and the halved one (random routing), under breadth and interleaved 1F1B's F&B
    pairs;
  * a chunk's backward cut into the zero-bubble schedules' I and W against the backward it is cut from, bit for bit
    (QwenSplitBackward, ds_ep_test.check_split), and zbh1 / zbh2 against 1F1B, bit for bit (QwenZeroBubble,
    ds_ep_test.check_zero_bubble);
  * StagePrograms.init's Qwen rules (and the port's copy of them, `qwen35.init`), the gathered compute copies' dtypes
    (fp32 where MaxText reads a stored value in fp32), and the CLI;
  * the benchmark's kernels in bf16 -- megablox, the ragged sort, tokamax splash -- against the monolith and the
    port, batch split too, at bounds calibrated from the port's own bf16 floor (QwenMaxTextKernels), and the ragged
    sort's dx against MaxText's direct gather, bit for bit, what the refusals let through at ep 1
    (QwenDispatchVsMaxText).

The port shares its Gated DeltaNet, gated attention and norms with ds_ep's layer, as
`maxtext.experimental.mpmd.jax.deepseek` shares
MLA with DeepSeek's, so a bug in those would cancel here: `qwen35_model_test` (against a float64 recurrence) and
`qwen35_maxtext_parity_test` (against MaxText's qwen3_5) hold them.  Against the port every token takes all
experts (top-k = E), for the reason ds_ep_parity's docstring gives: top-k with k < E flips on last-bit
differences.  The MoE half alone (QwenMoeVsPort) is where top-k < E is checked, at router logits with no ties.
"""
import dataclasses
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
import pytest

from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import stage_ad
from maxtext.experimental.mpmd.jax import testing
# Functions and constants only: a TestCase imported here would be collected, and run, a second time.
from tests.unit.mpmd_test.ds_ep_test import (
    HAVE_TOKAMAX,
    TILE,
    XLA_KERNELS,
    _count_eqns,
    _program_jaxpr,
    assert_bitwise,
    assert_same_run,
    check_repeat_plan,
    check_split,
    check_split_last,
    check_zero_bubble,
    host_weights,
    mode_run,
    pipe,
    reference,
    tiny,
    zb_ep,
    zb_pipe,
)
from maxtext.experimental.mpmd.jax.qwen35.config import Qwen35Config, qwen35_35b


def setUpModule():
  testing.require_cpu()


# ds_ep_test.tiny()'s widths for the Qwen3.5 family: vocab 512, emb 256, MoE width 256, 8 experts, top-2, seq 256;
# gated attention of 4 query / 2 kv heads of 64 (GQA 2:1; rotary dim 16, so mRoPE (3, 3, 2)); a Gated DeltaNet of
# 2 key / 16 value heads of 32 -- 8 value heads a key head, as Qwen3.8-2.4T has (Qwen3.5-397B: 4) -- in chunks of
# 64 tokens.
Q_TINY = dict(
    vocab_size=512,
    emb_dim=256,
    num_query_heads=4,
    num_kv_heads=2,
    head_dim=64,
    mrope_section=(3, 3, 2),
    gdn_num_key_heads=2,
    gdn_num_value_heads=16,
    gdn_key_head_dim=32,
    gdn_value_head_dim=32,
    gdn_chunk_size=64,
    moe_mlp_dim=256,
    num_experts=8,
    num_experts_per_tok=2,
    shared_experts=1,
    max_target_length=256,
    attention_kernel="tokamax_splash",
    sa_block_q=128,
    sa_block_kv=128,
    sa_block_kv_compute=128,
)


def qtiny(layers=4, **kw):
  """ds_ep_test.tiny() for the Qwen3.5 family (Q_TINY): bf16 compute, megablox experts and the ragged sort,
  tokamax splash attention, the reduce-scatters in fp32."""
  base = dict(
      model=Qwen35Config(num_decoder_layers=layers, **Q_TINY), wi_tiling=TILE, wo_tiling=TILE, rs_dtype=jnp.float32
  )
  base.update(kw)
  return ds_ep.StageConfig(**base)


def qtiny_xla(layers=4, **kw):
  """qtiny() on XLA's ops instead of MaxText's kernels (ds_ep_test.tiny_xla): `ragged_dot` experts and the argsort
  dispatch, fp32 compute, tokamax splash where tokamax is installed (else the reference attention)."""
  scfg = qtiny(layers, **{**XLA_KERNELS, **kw})
  return dataclasses.replace(
      scfg,
      model=scfg.model.replace(dtype=jnp.float32, attention_kernel="tokamax_splash" if HAVE_TOKAMAX else "reference"),
  )


# ------------------------------------------------------------ the split backward (I and W)
@testing.needs_devices(4)
class QwenSplitBackward(unittest.TestCase):
  """ds_ep_test.SplitBackward for a Qwen3.5-family chunk (ds_ep_test.check_split): a Gated DeltaNet layer, then the
  gated attention one, on one FSDP 2 x EP 2 stage mesh -- I then W against bwd, bwda and the B part with rs_self,
  bit for bit under XLA's default options and with excess precision off, and W the weight gradients' flops.  And the
  fused last chunk cut into AI and W (ds_ep_test.SplitLast: check_split_last).  test_cut, which compiles nothing,
  runs on every PR; the checks that compile and run every program are scheduled_only."""

  @staticmethod
  def chunk(scfg, layers=(2, 3)):
    return ds_ep.ChunkSpec(1, layers, False, False, 0, kinds=ds_ep.layer_kinds(scfg.model, layers))

  def test_cut(self):
    """What this class's checks compile and run, traced and cut, compiling nothing: the backward of a Gated DeltaNet
    layer and the gated attention one cut into I and W (ds_ep.ChunkPrograms.build_split) -- one trace, one I for both
    W's (the accumulating one adding the accumulator: Split.w_adds), values crossing from I to W -- and the fused last
    chunk into AI and W (build_split_last).  The every-PR check of the cuts the scheduled_only tests hold to the fused
    programs bit for bit."""
    scfg = qtiny(layers=4, fsdp=2, ep=2)
    mesh = dsp.typed_meshes(dsp.stage_meshes(1, fsdp=2, ep=2), scfg.shard_mode)[0]

    def programs(ch):
      return ds_ep.ChunkPrograms(scfg, ch, mesh, mbs=4, seq=256, denom=float(8 * 256))

    pr = programs(self.chunk(scfg))
    self.assertEqual(pr.ch.kinds, ("gdn", "attn"))
    with mock.patch.object(stage_ad, "trace_body", wraps=stage_ad.trace_body) as traced:
      sps = {acc: pr.build_split(acc) for acc in (False, True)}
    self.assertEqual((traced.call_count, sps[True].w_adds, sps[False].i_acc, sps[True].i_acc), (1, True, False, False))
    self.assertIs(sps[True].i_jaxpr, sps[False].i_jaxpr)
    self.assertTrue(sps[False].crossing_local)
    last = programs(ds_ep.ChunkSpec(2, (2, 3), False, True, 0, kinds=ds_ep.layer_kinds(scfg.model, (2, 3))))
    self.assertTrue(last.build_split_last(False).crossing_local)

  # PR-time cover: test_cut (this chunk's backward, and the last chunk's, traced and cut)
  @pytest.mark.scheduled_only
  def test_gdn_attention(self):
    """The benchmark's kernels: megablox, the ragged sort, tokamax splash; bf16."""
    scfg = qtiny(layers=4, fsdp=2, ep=2)
    pr, _, _ = check_split(self, scfg, self.chunk(scfg))
    self.assertEqual(pr.ch.kinds, ("gdn", "attn"))

  # PR-time cover: test_cut (this chunk's backward, and the last chunk's, traced and cut)
  @pytest.mark.scheduled_only
  def test_xla_kernels(self):
    """XLA's ops in fp32 (qtiny_xla): ragged_dot experts after the argsort dispatch."""
    scfg = qtiny_xla(layers=4, fsdp=2, ep=2)
    check_split(self, scfg, self.chunk(scfg))

  # PR-time cover: test_cut (this chunk's backward, and the last chunk's, traced and cut)
  @pytest.mark.scheduled_only
  def test_top_k_routing(self):
    """Top-k routing: a softmax over each token's k logits in fp32, renormalised in bf16 (norm_topk_prob)."""
    scfg = qtiny(layers=4, fsdp=2, ep=2, random_routing=False)
    check_split(self, scfg, self.chunk(scfg))

  # PR-time cover: test_cut (this chunk's backward, and the last chunk's, traced and cut)
  @pytest.mark.scheduled_only
  def test_batch_split(self):
    """Batch split (the family's own, split_layers): each mixer in the phase DeepSeek's attention runs in."""
    scfg = qtiny(layers=4, fsdp=2, ep=2, batch_split=True)
    check_split(self, scfg, self.chunk(scfg), mbs=8)

  # PR-time cover: test_cut (this chunk's backward, and the last chunk's, traced and cut)
  @pytest.mark.scheduled_only
  def test_last_chunk(self):
    """The fused last chunk (a Gated DeltaNet layer, then the gated attention one, and the zero-centred final norm's
    head) cut into AI and W for --zb-split-last (ds_ep_test.check_split_last), in bf16 on the benchmark's kernels and
    in fp32 on XLA's ops."""
    for scfg in (qtiny(layers=4, fsdp=2, ep=2), qtiny_xla(layers=4, fsdp=2, ep=2)):
      with self.subTest(gmm_impl=scfg.gmm_impl):
        ch = ds_ep.ChunkSpec(2, (2, 3), False, True, 0, kinds=ds_ep.layer_kinds(scfg.model, (2, 3)))
        check_split_last(self, scfg, ch)


@testing.needs_devices(4)
class QwenZeroBubble(unittest.TestCase):
  """zbh1 and zbh2 on Qwen3.5-family chunks against 1F1B, bit for bit (ds_ep_test.check_zero_bubble: the loss
  partials, every reduced gradient, the stage sumsqs, two AdamW steps): four stages of two layers -- the middle
  chunks, both split, a Gated DeltaNet layer then the gated attention one, and two Gated DeltaNet layers -- of EP 2
  where there are 8 devices (else EP 1), on the benchmark's kernels in bf16 (megablox, the ragged sort, tokamax
  splash), with batch split (the family's own, split_layers), and with the last chunk split too (zb_split_last).
  test_plan, which compiles nothing, runs on every PR; the runs are scheduled_only, with XLA:CPU's YNNPACK fusions
  off (`ynn_off`)."""

  ynn_off = testing.needs_ynn_off(
      "XLA:CPU's YNNPACK fusions compile a Qwen3.5-family chunk's split backward otherwise than its fused one, a "
      "gradient one rounding apart (QwenSplitBackward compiles its programs with them off)"
  )

  def test_plan(self):
    """What zbh1 and zbh2 build on the family's chunks, compiling nothing, on one device a stage: four stages of two
    layers, the middle chunks -- a Gated DeltaNet layer then the gated attention one, and two Gated DeltaNet layers --
    split, their I's and W's in the order, at most the cap of pending W buffers a stage; with zb_split_last the last
    chunk split too.  The every-PR check of the schedules this class runs bit for bit against 1F1B."""
    scfg = qtiny(layers=8, fsdp=1, ep=1)
    for name in dsp.ZB_SCHEDULES:
      for last in (False, True):
        with self.subTest(schedule=name, zb_split_last=last):
          p = zb_pipe(scfg, name, zb_split_last=last)
          self.assertEqual([ch.kinds for ch in p.chunks[1:3]], [("gdn", "attn"), ("gdn", "gdn")])
          self.assertEqual((p.split_chunks, p.split_last), (list(range(1, p.S - (not last))), last))
          self.assertLessEqual({"I", "W"}, {k for _, k, _ in p.order})
          if p.zb_wbuf_cap is not None:
            self.assertLessEqual(max(dsp.sched.peak_wbufs(p.order, p.place)), p.zb_wbuf_cap)

  # PR-time cover: test_plan (these schedules on the family's chunks, nothing compiled)
  @ynn_off
  @pytest.mark.scheduled_only
  def test_gdn_attention(self):
    p = check_zero_bubble(self, qtiny(layers=8, fsdp=1, ep=zb_ep(4)))[0]
    self.assertEqual([ch.kinds for ch in p.chunks[1:3]], [("gdn", "attn"), ("gdn", "gdn")])

  # PR-time cover: test_plan (these schedules on the family's chunks, nothing compiled)
  @ynn_off
  @pytest.mark.scheduled_only
  def test_batch_split(self):
    check_zero_bubble(self, qtiny(layers=8, fsdp=1, ep=zb_ep(4), batch_split=True))

  # PR-time cover: test_plan (these schedules on the family's chunks, nothing compiled)
  @ynn_off
  @pytest.mark.scheduled_only
  def test_split_last(self):
    """The last chunk split too (zb_split_last): at four stages, every chunk but the first split."""
    variants = [(name, {"zb_split_last": True}) for name in dsp.ZB_SCHEDULES]
    check_zero_bubble(self, qtiny(layers=8, fsdp=1, ep=zb_ep(4)), variants=variants)


class QwenDispatchVsMaxText(unittest.TestCase):
  """What `_check_qwen`'s moe_use_direct_token_gather refusal rests on, on MaxText's own kernels in bf16: the
  ragged sort's backward sums dx over a token's k copies as MaxText's direct gather does, and the argsort dispatch
  here (repeat + sort, MaxText's without the flag) does not -- so the flag is refused with use_ragged_sort off only,
  and at ep 1 the ragged sort is MaxText's moe_use_direct_token_gather=true."""

  def test_ragged_sort_is_the_direct_gather(self):
    """ring_ragged_sort at ep 1 in a one-device shard_map, as moe_experts calls it, against MaxText's direct gather
    (sort_activations.route, which its argsort dispatch runs under moe_use_direct_token_gather): the same rows, and
    dx bit for bit -- both sum a token's k copies in fp32 and round once.  moe_experts' argsort dispatch (at ep 1:
    the ids not rolled) gives the same rows, but its dx, summed in bf16, differs (42,942 of 131,072 elements, by up
    to 0.0625, on jax 0.11.1).  Top-4 of 8: at top-2 the two agree, as two bf16 terms add exactly in fp32 and
    either sum rounds that once."""
    from maxtext.kernels import sort_activations
    from maxtext.kernels.ragged import ragged_sort
    from maxtext.experimental.mpmd.jax.deepseek import moe as ds_moe

    T, D, E, K = 512, 256, 8, 4
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((T, D)), jnp.bfloat16)
    idx = jnp.asarray(np.stack([rng.permutation(E)[:K] for _ in range(T)]), jnp.int32)
    g = jnp.asarray(rng.standard_normal((T * K, D)), jnp.bfloat16)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ds_ep.FE)
    ragged = jax.shard_map(
        lambda x, i: ragged_sort.ring_ragged_sort(x, i, E, K, ds_ep.EP_AXIS, 1)[0],
        mesh=mesh,
        in_specs=(P(), P()),
        out_specs=P(),
        check_vma=False,
    )
    dispatch = {
        "ragged sort": lambda x: ragged(x, idx),
        "direct gather": lambda x: sort_activations.route(x, idx, False),
        "argsort": lambda x: ds_moe._sort_activations(jnp.repeat(x, K, axis=0), jnp.argsort(idx.reshape(-1))),
    }
    y, dx = {}, {}
    for name, f in dispatch.items():
      out, vjp = jax.vjp(jax.jit(f), x)
      d = vjp(g)[0]
      self.assertEqual((out.dtype, d.dtype), (jnp.bfloat16, jnp.bfloat16), name)
      y[name], dx[name] = np.asarray(out, np.float32), np.asarray(d, np.float32)
    for name in ("ragged sort", "argsort"):
      np.testing.assert_array_equal(y[name], y["direct gather"], err_msg=f"{name}: the rows")
    np.testing.assert_array_equal(dx["ragged sort"], dx["direct gather"], err_msg="ragged sort: dx")
    differ = int(np.sum(dx["argsort"] != dx["direct gather"]))
    print(
        f"the argsort dispatch's dx against the direct gather's: {differ} of {dx['argsort'].size} elements differ, "
        f"by up to {np.abs(dx['argsort'] - dx['direct gather']).max():.3g}"
    )
    self.assertGreater(differ, dx["argsort"].size // 10)
