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
    the unsplit monolith (top-k) and the halved one (random routing), under breadth, interleaved 1F1B's F&B pairs
    and DualPipeV's;
  * DualPipeV and interleaved 1F1B's F&B pairs under context parallelism (QwenContextParallelPairs): cp 2 and 4,
    either --cp-attn scheme, unsplit and batch split, against the whole sequences at cp 1 -- and, under random
    routing, against breadth at the same cp;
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

import argparse
import collections
import contextlib
import dataclasses
import functools
import gc
import io
import json
import math
import os
import pathlib
import re
import tempfile
import types
import unittest
import warnings
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

try:
  import yaml
except ImportError:  # the MaxText yml check skips without it
  yaml = None
from jax.sharding import NamedSharding, PartitionSpec as P
import pytest

from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import maxtext_parity as mp
from maxtext.experimental.mpmd.jax import stage_ad
from maxtext.experimental.mpmd.jax import testing
# Functions and constants only: a TestCase imported here would be collected, and run, a second time.
from tests.unit.mpmd_test.ds_ep_test import (
    HAVE_TOKAMAX,
    TILE,
    TINY_FSDP_MODELS,
    XLA_KERNELS,
    _count_eqns,
    _count_eqns_outside_checkpoints,
    _program_jaxpr,
    assert_bitwise,
    assert_same_run,
    check_fsdp_cut,
    check_repeat_plan,
    check_rs_end,
    check_split,
    check_split_last,
    check_combine_tied,
    check_tied,
    combine_tie_report,
    check_untied,
    check_zero_bubble,
    cut_skip,
    has_table,
    held_outputs,
    host_weights,
    io_aliases,
    lineage_scfg,
    lineage_stand_in,
    lowered_ties,
    mode_run,
    pipe,
    program_outputs,
    reference,
    run_pipe,
    staging_aliases,
    table_report,
    time_pipe,
    tiny,
    tiny_xla,
    zb_ep,
    zb_pipe,
)
from maxtext.experimental.mpmd.jax.qwen35 import _ops as q_ops
from maxtext.experimental.mpmd.jax.qwen35 import gdn as q_gdn
from maxtext.experimental.mpmd.jax.qwen35 import layers as q_layers
from maxtext.experimental.mpmd.jax.qwen35 import model as qm
from maxtext.experimental.mpmd.jax.qwen35 import moe as q_moe
from maxtext.experimental.mpmd.jax.qwen35 import train as qt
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

# MaxText's configs/models/qwen3.8-2.4t-a95b.yml (decoder_block qwen3_5) as Qwen35Config fields, the yml's
# numbers: what `--model qwen3.8-2.4t-a95b` must give, and what the parameter and FLOP counts below are of.  The
# yml sets no use_mrope: base.yml's false, the partial RoPE.
QWEN38 = dict(
    vocab_size=248320,
    emb_dim=8192,
    num_decoder_layers=92,
    num_query_heads=64,
    num_kv_heads=4,
    head_dim=256,
    gdn_num_key_heads=16,
    gdn_num_value_heads=128,
    gdn_key_head_dim=128,
    gdn_value_head_dim=128,
    gdn_conv_kernel_dim=4,
    gdn_chunk_size=64,
    moe_mlp_dim=2048,
    num_experts=512,
    num_experts_per_tok=10,
    shared_experts=1,
    norm_topk_prob=True,
    inhomogeneous_layer_cycle_interval=4,
    partial_rotary_factor=0.25,
    rope_max_timescale=10_000_000,
    normalization_layer_epsilon=1e-6,
    use_mrope=False,
)

# Q_TINY's dims on the command line, on XLA's ops: --model qwen3.8-2.4t-a95b with every dim given (it brings its
# partial RoPE, where Q_TINY takes Qwen35Config's default text mRoPE), two stages of fsdp 1 x ep 2, the 4 layers cut
# inside their block (1 + 3: the head's chunk holds two GDN layers and the attention one).
Q_TINY_ARGS = (
    "--model qwen3.8-2.4t-a95b --layers 4 --emb 256 --heads 4 --kv-heads 2 --head-dim 64 "
    "--gdn-key-heads 2 --gdn-value-heads 16 --gdn-key-head-dim 32 --gdn-value-head-dim 32 --moe-mlp 256 "
    "--experts 8 --topk 2 --vocab 512 --seq 256 --sa-block 128 --sa-block-kv-compute 128 "
    "--gmm-impl ragged_dot --ragged-sort off --stages 2 --vv 1 --layer-split 1,3 --fsdp 1 --ep 2 "
    "--gbs 4 --mb 2"
).split()

# fp32 on XLA's ops, the pipeline against the monolith and the port: ds_ep_test.PipelineXlaKernels's bounds
# (loss 1e-5, every gradient leaf 1e-4 L2-rel, the gradient's sum of squares 1e-4) -- but for the Gated DeltaNet's
# decay parameters, A_log and dt_bias: one value a value head, each gradient a sum over every token with heavy
# cancellation, they agree to only ~1e-4 in fp32 (the (1, 3, 3, 1) split against the monolith over six seeds:
# median 3e-5, worst 1.2e-4; every other leaf to 4e-6), and are held to 5e-4.
DECAY_LEAVES = ("['A_log']", "['dt_bias']")
FP32_LEAF, FP32_DECAY = 1e-4, 5e-4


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


# Q_TINY for context parallelism: 8 query and 4 kv heads (each a multiple of cp 4, which Ulysses' head exchange
# wants), Gated DeltaNet chunks of 32 and Qwen3.8's partial RoPE, at seq 512: rows of 128 at cp 4 (4 GDN chunks, a
# whole splash block, which kv_gather's backward with key segment ids takes), 256 at cp 2 (8 chunks).
Q_CP = dict(num_query_heads=8, num_kv_heads=4, gdn_chunk_size=32, max_target_length=512, use_mrope=False)
CP_SEQ = 512


def qcp_xla(layers=8, **kw):
  """qtiny_xla() at the context-parallel shape Q_CP (fp32, ragged_dot experts, the argsort dispatch, tokamax splash
  where tokamax is installed)."""
  scfg = qtiny_xla(layers, **kw)
  return dataclasses.replace(scfg, model=scfg.model.replace(**Q_CP))


def all_experts(scfg):
  """`scfg` routing every token to every expert (top-k = E, no random routing): the port checks' routing."""
  return dataclasses.replace(
      scfg, random_routing=False, model=scfg.model.replace(num_experts_per_tok=scfg.model.num_experts)
  )


def is_attention(cfg, layer):
  """Global layer `layer` is gated full attention: the last of each cycle of layers, written out here rather
  than taken from Qwen35Config or ds_ep."""
  return layer % cfg.inhomogeneous_layer_cycle_interval == cfg.inhomogeneous_layer_cycle_interval - 1


def leaf_name(path):
  return str(getattr(path[-1], "key", path[-1]))


def perturb_norms(tree, seed, scale=0.1):
  """Every norm scale of `tree` (`ds_ep` arrays or host ones) moved off its init by scale x N(0, 1): a zero-centred
  norm at init applies 1, which is also what the plain norm in its place would apply at a scale of 1, and a
  dropped `+ 1` would apply 0 -- off init each of those differs.  Leaf i draws from key i of split(key(seed)), taken
  apart on the host (iterating the device array of keys compiles an unstack of them all, a second on one CPU core)."""
  flat, tdef = jax.tree_util.tree_flatten_with_path(tree)
  keys = jax.random.split(jax.random.key(seed), len(flat))
  impl, bits = jax.random.key_impl(keys), np.asarray(jax.random.key_data(keys))
  return jax.tree.unflatten(
      tdef,
      [
          (
              x + scale * jax.random.normal(jax.random.wrap_key_data(bits[i], impl=impl), x.shape, x.dtype)
              if leaf_name(path) == "scale"
              else x
          )
          for i, (path, x) in enumerate(flat)
      ],
  )


def max_rel(a, b):
  """max |a - b| / max |b|."""
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-30))


def l2_rel(a, b):
  """|a - b| / |b|, in the L2 norm."""
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def port_layer(lw):
  """One layer's weights as `ds_ep.layer_weights` gives them -> as
  `maxtext.experimental.mpmd.jax.qwen35.model.decoder_layer` takes
  them (the same leaves under the port's names: the mixer under 'attention')."""
  return {
      "input_layernorm": lw["input_layernorm"],
      "post_attention_layernorm": lw["post_attention_layernorm"],
      "mlp": lw["mlp"],
      "attention": {"attention": lw["attn"]} if "attn" in lw else lw["gdn"],
  }


def port_tree(p, trees):
  """Chunk trees (chunk order; weights or gradients) -> the `maxtext.experimental.mpmd.jax.qwen35` parameter tree:
  global layer l is
  position l % cycle of block l // cycle, `decoder/layers/layer_{i}` stacked over the blocks (`qm.param_avals`)."""
  cfg = p.scfg.model
  cyc = cfg.inhomogeneous_layer_cycle_interval
  per = {
      lid: port_layer(ds_ep.layer_weights(t["layers"], l, ch.kinds))
      for ch, t in zip(p.chunks, trees)
      for l, lid in enumerate(ch.layers)
  }
  layers = {
      f"layer_{i}": jax.tree.map(lambda *a: np.stack(a), *[per[b * cyc + i] for b in range(cfg.num_blocks)])
      for i in range(cyc)
  }
  return {
      "token_embedder": trees[0]["token_embedder"],
      "decoder": {"layers": layers, "decoder_norm": trees[-1]["decoder_norm"], "logits_dense": trees[-1]["logits_dense"]},
  }


def port_cfg(cfg):
  """The port's config for a pipeline's model: the fp32 reference attention (independent of tokamax splash),
  MaxText's sparse_matmul experts (`moe_impl='ragged'`, `ragged_dot` with fp32 accumulation), and the pipeline's
  Gated DeltaNet: `gdn_packing=False`, MaxText's packing=false, under which the all-one segment ids of `port_batch`
  only zero padding, as the pipeline's GDN takes no segment ids (`ds_ep.qwen_mixer_part`;
  test_port_runs_the_pipelines_gdn).  Under gdn_packing they would run the packed GDN, the same math in other
  roundings (in bf16 its conv keeps the fp32 kernel): an offset from the pipeline in every comparison, as
  maxtext_parity_test runs MaxText with packing=false for the same reason."""
  return cfg.replace(attention_kernel="reference", moe_impl="ragged", gmm_fp32_accum=True, gdn_packing=False)


def port_batch(tokens, targets):
  """The batch `maxtext.experimental.mpmd.jax.qwen35.train.compute_loss` takes for `tokens` / `targets` `[B, L]`:
  positions 0..L-1, every segment id one (a document a row)."""
  B, L = tokens.shape
  return {
      "inputs": tokens,
      "targets": targets,
      "inputs_position": np.broadcast_to(np.arange(L, dtype=np.int32), (B, L)).copy(),
      "inputs_segmentation": np.ones((B, L), np.int32),
      "targets_segmentation": np.ones((B, L), np.int32),
  }


@functools.lru_cache(maxsize=None)
def port_program(cfg):
  """`port_loss_and_grads`' jitted program for `cfg`, compiled once a config and batch shape (port_floor's
  microbatches share one)."""
  return jax.jit(jax.value_and_grad(lambda pr, b: qt.compute_loss(pr, b, cfg)[0]))


def port_loss_and_grads(cfg, params, tokens, targets):
  """`maxtext.experimental.mpmd.jax.qwen35.train.compute_loss` (MaxText's masked-mean cross entropy) and its
  gradients, on one device
  -> (loss, gradient tree)."""
  dev = jax.devices()[0]
  loss, g = port_program(cfg)(jax.device_put(params, dev), jax.device_put(port_batch(tokens, targets), dev))
  return float(loss), jax.tree.map(np.asarray, g)


def tree_errors(got, want):
  """Two trees of one structure -> ([(L2-rel error, path)] worst first, whole-tree cosine, norm ratio)."""
  rows, dot, na, nb = [], 0.0, 0.0, 0.0
  for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(got)[0], jax.tree.leaves(want), strict=True):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape, (jax.tree_util.keystr(path), a.shape, b.shape)
    rows.append((l2_rel(a, b), jax.tree_util.keystr(path)))
    dot, na, nb = dot + float(np.vdot(a, b)), na + float(np.vdot(a, a)), nb + float(np.vdot(b, b))
  return sorted(rows, reverse=True), dot / math.sqrt(na * nb), math.sqrt(na / nb)


def stage_chunk(scfg, layers, mbs=4, seq=128):
  """`layers` as one middle chunk on a one-stage mesh of scfg's fsdp x ep -> (ChunkSpec, StagePrograms,
  ChunkPrograms)."""
  mesh = dsp.stage_meshes(1, scfg.fsdp, scfg.ep)[0]
  layers = tuple(layers)
  ch = ds_ep.ChunkSpec(
      index=1, layers=layers, first=False, last=False, stage=0, kinds=ds_ep.layer_kinds(scfg.model, layers)
  )
  return ch, ds_ep.StagePrograms(scfg, [ch], mesh), ds_ep.ChunkPrograms(scfg, ch, mesh, mbs, seq, mbs * seq)


def host_stage_init(sp, seed=0, scale=0.02):
  """StagePrograms.init's master weights for `sp`'s chunks -- by its rules (ds_ep.qwen_init_rule: the zero-centred
  norm scales 0, the gated norm and dt_bias 1, A_log the log of U(A_LOG_RANGE), every other leaf N(0, scale^2)) --
  drawn on the host from numpy's generator and placed in the storage layout: no init program to compile, where
  init's takes about 2 s on a CPU core."""
  rng = np.random.default_rng(seed)
  out = []
  for ch, sh in zip(sp.chunks, sp.s_sh):
    flat, tdef = jax.tree_util.tree_flatten_with_path(ds_ep.chunk_shapes(sp.scfg, ch), is_leaf=ds_ep._is_shape)
    vals = []
    for (path, shape), wdt in zip(flat, ds_ep.leaf_dtypes(sp.scfg, ch, "storage")):
      rule = ds_ep.qwen_init_rule(path)
      if rule in ("zeros", "ones"):
        vals.append((np.zeros if rule == "zeros" else np.ones)(shape, wdt))
      elif rule == "a_log":
        vals.append(np.log(rng.uniform(*ds_ep.A_LOG_RANGE, size=shape)).astype(wdt))
      else:
        vals.append((scale * rng.standard_normal(shape)).astype(wdt))
    out.append(jax.device_put(jax.tree.unflatten(tdef, vals), sh))
  return out


def act(mesh, x):
  """An activation [b, S, D] laid out as the chunk programs take it: rows over ('fsdp', 'expert')."""
  return jax.device_put(x, NamedSharding(mesh, P(ds_ep.FE, None, None)))


def summed_gacc(gacc):
  """A chunk program's per-device partial gradients (a leading axis over the axes still to reduce) -> the
  gradient: their sum."""
  return jax.tree.map(lambda a: np.asarray(a, np.float64).sum(0), gacc)


def leaf_bound(path):
  """FP32_DECAY for a decay parameter's leaf (A_log, dt_bias), FP32_LEAF for any other."""
  return FP32_DECAY if path.endswith(DECAY_LEAVES) else FP32_LEAF


def init_params(p, key):
  """`p.init(key)`'s params, bit for bit: each stage's StagePrograms.init on the key Pipeline.init gives it
  (fold_in(key, stage), or key under init_by_chunk; a Qwen pipeline has no MTP table) -- without the optimizer state
  and first gathers init builds too, a program a stage each that these checks never read."""
  return [st.init(key if p.init_by_chunk else jax.random.fold_in(key, s)) for s, st in enumerate(p.stages)]


def against_monolith(t, p, overlap, reference_of=None, memo=None):
  """`ds_ep_test.compare_with_reference` at the fp32 bounds, the decay leaves at theirs (`leaf_bound`): one
  loss-and-gradients pass of `p` from init(key 1) on synthetic_batch(3) -- with the fusion plan, or the plain
  loop and the stages' reduce programs -- against `reference` (of `reference_of`, default `p`): the loss to
  1e-5, every gradient leaf (L2-rel), the stage sumsqs' total to 1e-4 of the gradient's.  `memo`, a dict one
  test passes to its checks of one model, chunks and batch under several plans: the weights and the monolith's
  numbers, which depend on no plan, from the first check (the monolith compiled and run once)."""
  memo = {} if memo is None else memo
  key = (p.scfg, tuple(p.chunks), tuple(p.place), p.gbs, p.seq, p.M, getattr(reference_of, "scfg", None))
  t.assertEqual(memo.setdefault("key", key), key, "a memo of another model, chunks or batch")
  if "params" not in memo:
    memo["params"] = init_params(p, jax.random.key(1))
  params = memo["params"]
  batch = p.synthetic_batch(3)
  if overlap:
    wc0 = [st.gather_first(w) for st, w in zip(p.stages, params)]  # init's first gathers
    grads, sqs, lacc = p.loss_and_grads_overlap(params, wc0, batch)
  else:
    gaccs, lacc = p.loss_and_grads(params, batch)
    grads, sqs = zip(*(p.stages[s].reduce(gaccs[s]) for s in range(p.S)))
  loss = float(jnp.sum(lacc))
  if "ref" not in memo:
    ref_loss, ref = reference(reference_of or p, params, batch)
    memo["ref"] = (ref_loss, [jax.tree.map(np.asarray, r) for r in ref])
  ref_loss, ref = memo["ref"]
  rows, _, _ = tree_errors([jax.tree.map(np.asarray, c) for c in p.chunk_trees(list(grads))], ref)
  ref_sq = sum(float(np.sum(np.square(x.astype(np.float64)))) for x in jax.tree.leaves(ref))
  sq_err = abs(sum(float(x) for x in sqs) - ref_sq) / ref_sq
  decay = [r for r in rows if r[1].endswith(DECAY_LEAVES)]
  rest = [r for r in rows if not r[1].endswith(DECAY_LEAVES)]
  print(
      f"loss {loss:.6f} ref {float(ref_loss):.6f}; worst gradient leaf {rest[0][0]:.3g} at chunk {rest[0][1]}, "
      f"of the decay leaves {decay[0][0]:.3g} at chunk {decay[0][1]}; sumsq rel {sq_err:.2g}"
  )
  t.assertLess(abs(loss - float(ref_loss)), 1e-5 * abs(float(ref_loss)))
  for e, path in rows:
    t.assertLess(e, leaf_bound(path), f"chunk {path}: rel err {e:.3g}")
  t.assertLess(sq_err, 1e-4)


# ------------------------------------------------------------ trees, specs, kinds
@testing.needs_devices(4)
class QwenTree(unittest.TestCase):
  """A Qwen chunk's 'layers' tree: one subtree a layer, keyed by its place in the chunk (`qwen_layer_key`), with the
  leaves every layer has and its own mixer's, each with a leading layer axis of one.  Nothing compiles here."""

  def test_shapes_and_specs_for_every_kind_mix(self):
    """Every run of 1 to 5 layers of a 12-layer model -- all Gated DeltaNet, GDN and attention, attention alone or
    first, across a block boundary -- as a first, middle, last and only chunk: its shapes, storage specs and
    compute specs are one tree with a spec of each leaf's rank; each layer's subtree, in the chunk's order, holds
    the common leaves (two norms, router, routed experts, shared expert and its gate) and its own mixer ('gdn' /
    'attn'), every leaf with a layer axis of one; and every dim a storage spec shards divides by its mesh axes
    (at Qwen3.8's dims, over one tpu7x-4x4x4 slice too)."""
    scfg = qtiny(layers=12)
    cfg = scfg.model
    common = {"input_layernorm", "post_attention_layernorm", "mlp"}
    mixes = set()
    for start in range(12):
      for n in range(1, 6):
        layers = tuple(range(start, min(start + n, 12)))
        kinds = ds_ep.layer_kinds(cfg, layers)
        mixes.add(tuple(sorted(set(kinds))) + (kinds[0],))
        for first, last in ((True, False), (False, False), (False, True), (True, True)):
          with self.subTest(layers=layers, first=first, last=last):
            ch = ds_ep.ChunkSpec(index=0, layers=layers, first=first, last=last, stage=0, kinds=kinds)
            self.check_chunk(scfg, ch, {"fsdp": 2, "expert": 2})
            lay = ds_ep.chunk_shapes(scfg, ch)["layers"]
            self.assertEqual(sorted(lay), [ds_ep.qwen_layer_key(l) for l in range(len(layers))])
            for l, kind in enumerate(kinds):
              sub = lay[ds_ep.qwen_layer_key(l)]
              self.assertEqual(set(sub), common | {kind})
              self.assertEqual({s[0] for s in jax.tree.leaves(sub, is_leaf=ds_ep._is_shape)}, {1})
    # all GDN, GDN then attention, attention alone or first
    self.assertEqual(mixes, {("gdn", "gdn"), ("attn", "gdn", "gdn"), ("attn", "attn"), ("attn", "gdn", "attn")})
    big = ds_ep.StageConfig(model=Qwen35Config(**QWEN38), fsdp=16, ep=8, fsdp_collectives="xla")
    for layers in ((0, 1, 2, 3), (3,)):
      ch = ds_ep.ChunkSpec(
          index=0, layers=layers, first=True, last=True, stage=0, kinds=ds_ep.layer_kinds(big.model, layers)
      )
      self.check_chunk(big, ch, {"fsdp": 16, "expert": 8})

  def check_chunk(self, scfg, ch, sizes):
    shapes = ds_ep.chunk_shapes(scfg, ch)
    st, cs = ds_ep.chunk_storage_specs(ch), ds_ep.chunk_compute_specs(ch)
    tdef = jax.tree.structure(shapes, is_leaf=ds_ep._is_shape)
    self.assertEqual(jax.tree.structure(st, is_leaf=ds_ep._is_spec), tdef)
    self.assertEqual(jax.tree.structure(cs, is_leaf=ds_ep._is_spec), tdef)
    for (path, shape), s, c in zip(
        jax.tree_util.tree_flatten_with_path(shapes, is_leaf=ds_ep._is_shape)[0],
        jax.tree.leaves(st, is_leaf=ds_ep._is_spec),
        jax.tree.leaves(cs, is_leaf=ds_ep._is_spec),
    ):
      where = jax.tree_util.keystr(path)
      self.assertEqual((len(s), len(c)), (len(shape), len(shape)), where)
      for d, ax in zip(shape, s):
        axes = () if ax is None else (ax,) if isinstance(ax, str) else ax
        self.assertEqual(d % math.prod(sizes[a] for a in axes), 0, (where, shape, s))

  def test_kinds_follow_the_global_layer_id(self):
    """A chunk's kinds are its GLOBAL layer ids' -- attention on the last layer of every cycle of the model,
    wherever the chunk starts -- for even splits and splits that cut inside a block, on circular and V
    placements, and for a 2-layer cycle too; the chunks cover the layers in order; DeepSeek's have no kinds."""
    cases = [
        (8, 2, "circular", None, 4),
        (8, 2, "circular", (3, 1, 3, 1), 4),
        (8, 2, "circular", (1, 3, 3, 1), 4),
        (8, 2, "v", (1, 2, 2, 3), 4),
        (8, 1, "circular", (5, 3), 4),
        (12, 2, "v", (5, 1, 3, 3), 4),
        (4, 1, "circular", (1, 3), 4),
        (8, 2, "circular", (3, 1, 1, 3), 2),
    ]
    for layers, vv, placement, split, cyc in cases:
      with self.subTest(layers=layers, placement=placement, split=split, cycle=cyc):
        scfg = qtiny(layers=layers, fsdp=1, ep=2)
        scfg = dataclasses.replace(scfg, model=scfg.model.replace(inhomogeneous_layer_cycle_interval=cyc))
        p = pipe(scfg, chunks_per_stage=vv, placement=placement, layer_split=split)
        self.assertEqual([l for ch in p.chunks for l in ch.layers], list(range(layers)))
        for ch in p.chunks:
          want = tuple("attn" if is_attention(scfg.model, l) else "gdn" for l in ch.layers)
          self.assertEqual(ch.kinds, want, ch)
          self.assertEqual(ch.kinds, ds_ep.layer_kinds(scfg.model, ch.layers))
          self.assertEqual(ch.kinds, tuple("attn" if scfg.model.is_attention_layer(l) else "gdn" for l in ch.layers))
    self.assertEqual({ch.kinds for ch in pipe(tiny(layers=4, fsdp=1, ep=2)).chunks}, {()})

  def test_layer_weights_round_trip(self):
    """`ds_ep.layer_weights` takes layer l out of a chunk's 'layers' tree -- its subtree, without the layer axis of
    one: the common leaves and its own mixer's -- and `stack_layers` puts the layers back, bit for bit, for every
    kind mix; DeepSeek's (no kinds) is every leaf of its stacks at l."""
    scfg = qtiny(layers=8)
    rng = np.random.default_rng(0)
    for layers in ((0,), (3,), (0, 1, 2), (2, 3, 4), (3, 4), (1, 2, 3, 4, 5), (3, 4, 5, 6, 7)):
      kinds = ds_ep.layer_kinds(scfg.model, layers)
      ch = ds_ep.ChunkSpec(index=0, layers=layers, first=False, last=False, stage=0, kinds=kinds)
      wl = jax.tree.map(
          lambda s: rng.standard_normal(s).astype(np.float32),
          ds_ep.chunk_shapes(scfg, ch)["layers"],
          is_leaf=ds_ep._is_shape,
      )
      per = [ds_ep.layer_weights(wl, l, kinds) for l in range(len(layers))]
      with self.subTest(layers=layers):
        for l, (lw, kind) in enumerate(zip(per, kinds)):
          self.assertEqual(set(lw), {"input_layernorm", "post_attention_layernorm", "mlp", kind})
          assert_bitwise(self, lw, jax.tree.map(lambda a: a[0], wl[ds_ep.qwen_layer_key(l)]), f"layer {l} {kind}")
        back = ds_ep.stack_layers(per, kinds)
        self.assertEqual(jax.tree.structure(back), jax.tree.structure(wl))
        assert_bitwise(self, back, wl, f"{layers} round trip")
    ds = tiny(layers=2)
    ch = ds_ep.ChunkSpec(index=0, layers=(0, 1), first=False, last=False, stage=0)
    wl = jax.tree.map(
        lambda s: rng.standard_normal(s).astype(np.float32), ds_ep.chunk_shapes(ds, ch)["layers"], is_leaf=ds_ep._is_shape
    )
    per = [ds_ep.layer_weights(wl, l) for l in range(2)]
    for l in range(2):
      assert_bitwise(self, per[l], jax.tree.map(lambda a: a[l], wl), f"DeepSeek layer {l}")
    assert_bitwise(self, ds_ep.stack_layers(per), wl, "DeepSeek round trip")

  def test_routed_leaves_and_names(self):
    """The routed experts are stored as DeepSeek's: expert axis over 'expert', embed axis over 'fsdp' -- wi_0 /
    wi_1 P(None, 'expert', 'fsdp', None), wo P(None, 'expert', None, 'fsdp') -- so `Pipeline.routed_leaves`, the
    leaves chunk 0's first forward gathers itself (self-prefetch), is exactly chunk 0's three; what is used
    elementwise (the norm scales, the conv kernel, A_log, dt_bias) is replicated, nothing to gather
    (`has_gather`); and `leaf_names` reads the port's names, each behind its layer's key in the chunk."""
    p = pipe(qtiny(layers=4, fsdp=1, ep=2), chunks_per_stage=1, layer_split=(1, 3))
    ch0, ch1 = p.chunks
    names = ds_ep.leaf_names(ch0)
    st = jax.tree.leaves(ds_ep.chunk_storage_specs(ch0), is_leaf=ds_ep._is_spec)
    routed = {n: i for i, n in enumerate(names) if n.startswith("00.mlp.routed_experts.w")}
    self.assertEqual(
        sorted(routed), ["00.mlp.routed_experts.wi_0", "00.mlp.routed_experts.wi_1", "00.mlp.routed_experts.wo"]
    )
    self.assertEqual(p.routed_leaves, tuple(sorted(routed.values())))
    for n, i in routed.items():
      self.assertEqual(st[i], P(None, "expert", None, "fsdp") if n.endswith("wo") else P(None, "expert", "fsdp", None))
    # one chunk holding both mixers, the embedding and the head
    both = ds_ep.ChunkSpec(index=0, layers=(2, 3), first=True, last=True, stage=0, kinds=("gdn", "attn"))
    gdn = [
        "gdn.A_log",
        "gdn.conv1d",
        "gdn.dt_bias",
        "gdn.in_proj_ba",
        "gdn.in_proj_qkvz",
        "gdn.norm.rms_norm",
        "gdn.out_proj",
    ]
    attn = ["attn.key", "attn.key_norm", "attn.out", "attn.query", "attn.query_norm", "attn.value"]
    rest = [
        "input_layernorm",
        "mlp.routed_experts.gate",
        "mlp.routed_experts.wi_0",
        "mlp.routed_experts.wi_1",
        "mlp.routed_experts.wo",
        "mlp.shared_expert.wi_0",
        "mlp.shared_expert.wi_1",
        "mlp.shared_expert.wo",
        "mlp.shared_expert_gate",
        "post_attention_layernorm",
    ]
    self.assertEqual(
        ds_ep.leaf_names(both),
        ["decoder_norm"]
        + [f"00.{n}" for n in gdn + rest]
        + [f"01.{n}" for n in attn + rest]
        + ["logits_dense", "token_embedder.embedding"],
    )
    elementwise = {
        "decoder_norm",
        "attn.key_norm",
        "attn.query_norm",
        "gdn.A_log",
        "gdn.conv1d",
        "gdn.dt_bias",
        "gdn.norm.rms_norm",
        "input_layernorm",
        "post_attention_layernorm",
    }
    for i, n in enumerate(ds_ep.leaf_names(both)):
      unkeyed = n.split(".", 1)[1] if n[:2].isdigit() else n  # without a layer leaf's key
      self.assertEqual(ds_ep.has_gather(both, i), unkeyed not in elementwise, n)
    self.assertEqual(ds_ep.leaf_names(ch1)[:3], ["decoder_norm", "00.gdn.A_log", "00.gdn.conv1d"])
    self.assertIn("02.attn.query", ds_ep.leaf_names(ch1))

  @testing.needs_devices(4)
  def test_qwen38_parameter_counts(self):
    """Qwen3.8-2.4T-A95B at its full dims, from the chunk shapes alone (nothing allocated): 2,419,804,697,984
    parameters over the chunks of the 92 layers however they are cut -- 26,262,741,376 a Gated DeltaNet layer,
    26,243,785,216 a gated-attention layer, 2,034,237,440 the embedding and as many the head -- MaxText's
    qwen3.8-2.4t-a95b.yml counted (2.42T, as its name says)."""
    scfg = ds_ep.StageConfig(
        model=Qwen35Config(**QWEN38), gmm_impl="ragged_dot", use_ragged_sort=False, **testing.stage_axes()
    )
    count = lambda tree: sum(math.prod(s) for s in jax.tree.leaves(tree, is_leaf=ds_ep._is_shape))
    one = lambda layer: ds_ep.ChunkSpec(
        index=1, layers=(layer,), first=False, last=False, stage=0, kinds=ds_ep.layer_kinds(scfg.model, (layer,))
    )
    gdn, attn = count(ds_ep.chunk_shapes(scfg, one(0))), count(ds_ep.chunk_shapes(scfg, one(3)))
    self.assertEqual((gdn, attn), (26_262_741_376, 26_243_785_216))
    ends = ds_ep.chunk_shapes(scfg, ds_ep.ChunkSpec(index=0, layers=(0,), first=True, last=True, stage=0, kinds=("gdn",)))
    self.assertEqual((count(ends["token_embedder"]), count(ends["logits_dense"])), (2_034_237_440,) * 2)
    for vv, split in ((2, None), (1, (47, 45)), (2, (1, 30, 30, 31))):
      with self.subTest(vv=vv, split=split):
        p = dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=vv, n_micro=4, global_batch=16, seq=4096, layer_split=split)
        self.assertEqual(ds_ep.num_params(scfg, p.chunks), 2_419_804_697_984)
        self.assertEqual(sum(ch.kinds.count("attn") for ch in p.chunks), 23)
        for ch in p.chunks:
          self.assertEqual(
              ds_ep.num_params(scfg, [ch]),
              ch.kinds.count("gdn") * gdn
              + ch.kinds.count("attn") * attn
              + ch.first * 2_034_237_440
              + ch.last * (2_034_237_440 + 8192),
          )
    self.assertEqual(69 * gdn + 23 * attn + 2 * 2_034_237_440 + 8192, 2_419_804_697_984)

  def test_chunk_files_round_trip(self):
    """--init-from's chunk files (`write_chunk_files` / `chunk_trees_from`) of Qwen chunks -- the port's leaf names,
    bfloat16 too -- load back bit for bit, into another placement too, and a DeepSeek chunk's do not load."""
    scfg = qtiny(layers=4, fsdp=1, ep=2)
    scfg = dataclasses.replace(scfg, model=scfg.model.replace(weight_dtype=jnp.bfloat16))
    p = pipe(scfg, n_micro=2, global_batch=4)
    want = host_weights(p)
    with tempfile.TemporaryDirectory() as d:
      dsp.write_chunk_files(d, want)
      for q in (p, pipe(scfg, n_micro=2, global_batch=4, placement="v")):
        got = q.chunk_trees(q.params_from_chunks(q.chunk_trees_from(d)))
        assert_bitwise(self, got, want, q.placement)
        self.assertEqual(jax.tree.structure(got), jax.tree.structure(want))
      ds = pipe(tiny(layers=4, fsdp=1, ep=2), n_micro=2, global_batch=4)
      with self.assertRaisesRegex(ValueError, "not this model's"):
        ds.params_from_chunks(ds.chunk_trees_from(d))


# ------------------------------------------------------------------ refusals
@testing.needs_devices(4)
class QwenRefusals(unittest.TestCase):
  """What the Qwen3.5-family stage programs do not implement is refused where it is asked for, with a message
  that says why.  Nothing compiles here."""

  def test_stage_config(self):
    """What the stage programs do not build is refused, and so is a setting of a port flag whose choice they fix
    another way: the argsort dispatch (use_ragged_sort off) is MaxText's float32_weight_sum=true
    moe_use_direct_token_gather=false, and the ragged sort at ep 1 (where MaxText's dispatch is the argsort one
    too) its float32_weight_sum=true moe_use_direct_token_gather=true -- its backward sums a token's k copies in
    fp32, as the direct gather does (QwenDispatchVsMaxText) -- while MaxText's ring + ragged-sort path, like this
    one, reads neither; both gmm_impl settings accumulate the grouped matmuls in fp32, only megablox computes dW as
    gmm_exact_drhs reproduces it, and the head casts the logits to fp32.  fp32 router logits and the manual GDN
    core (an identity under the stage's manual context) build."""
    base = qtiny()
    m = base.model
    ring, argsort = dict(use_ragged_sort=True, ep=2), dict(use_ragged_sort=False)
    ep1 = dict(use_ragged_sort=True, fsdp=4, ep=1, fsdp_collectives="xla")
    ep1_argsort = dict(ep1, use_ragged_sort=False)
    cases = [
        (dict(model=m.replace(shared_experts=0)), "shared_experts=0: .*sigmoid-gated shared expert"),
        (dict(model=m.replace(moe_impl="dense")), "moe_impl='dense': .*no dense MoE"),
        (
            dict(model=m.replace(float32_weight_sum=False), **argsort),
            "float32_weight_sum=False: MaxText's argsort dispatch .* compute dtype; the stage programs sum them "
            "in fp32",
        ),
        (dict(model=m.replace(float32_weight_sum=False), **ep1), "float32_weight_sum=False"),
        (
            dict(model=m.replace(moe_use_direct_token_gather=True), **argsort),
            "moe_use_direct_token_gather: MaxText's argsort dispatch \\(the counterpart with use_ragged_sort off\\) "
            "then sums dx over a token's k copies in fp32",
        ),
        (dict(model=m.replace(moe_use_direct_token_gather=True), **ep1_argsort), "moe_use_direct_token_gather"),
        (
            dict(model=m.replace(gmm_fp32_accum=False), gmm_impl="megablox"),
            "gmm_fp32_accum=False .*accumulate the grouped matmuls in fp32",
        ),
        (dict(model=m.replace(gmm_fp32_accum=False), gmm_impl="ragged_dot"), "gmm_fp32_accum=False"),
        (
            dict(model=m.replace(gmm_exact_drhs=True), gmm_impl="ragged_dot"),
            "gmm_exact_drhs .*gmm_impl='ragged_dot' computes dW with an fp32 ragged_dot_general",
        ),
        (dict(model=m.replace(cast_logits_to_fp32=False)), "cast_logits_to_fp32=False: the head casts"),
        (dict(model=m.replace(emb_dim=258)), "emb_dim=258 must divide by fsdp\\*ep=4"),
        (
            dict(model=m.replace(emb_dim=324), fsdp=2, ep=4, fsdp_collectives="xla"),
            "emb_dim=324 must divide by fsdp\\*ep=8",
        ),
        (dict(model=m.replace(num_experts=6), ep=4, fsdp=1, fsdp_collectives="xla"), "num_experts=6 by ep=4"),
    ]
    for kw, msg in cases:
      with self.subTest(**{k: str(v)[:40] for k, v in kw.items()}), self.assertRaisesRegex(ValueError, msg):
        dataclasses.replace(base, **kw)
    # what they do take: the flags the ring + ragged-sort path ignores (as MaxText's does), the direct gather the
    # ragged sort computes at ep 1, megablox's own dW, fp32 router logits, the manual GDN core; context parallelism,
    # batch-split or not (the layers refuse it: test_context_parallel_reaches_the_layers)
    for kw in (
        dict(cp=2),
        dict(cp=2, batch_split=True),
        dict(cp=2, cp_collectives="xla"),
        dict(cp=2, cp_attn="kv_gather"),
        dict(model=m.replace(float32_weight_sum=False), **ring),
        dict(model=m.replace(moe_use_direct_token_gather=True), **ring),
        dict(model=m.replace(moe_use_direct_token_gather=True), **ep1),
        dict(model=m.replace(gmm_exact_drhs=True), gmm_impl="megablox"),
        dict(model=m.replace(float32_gate_logits=True)),
        dict(model=m.replace(gdn_core="manual")),
    ):
      with self.subTest(**{k: str(v)[:40] for k, v in kw.items()}):
        dataclasses.replace(base, **kw)
    # and one tpu7x-4x4x4 slice a stage at Qwen3.8's dims
    for fsdp, ep in ((16, 8), (4, 32), (1, 128)):
      ds_ep.StageConfig(model=Qwen35Config(**QWEN38), fsdp=fsdp, ep=ep, fsdp_collectives="xla")

  @testing.needs_devices(8, "two stages of qtiny's fsdp 2 x ep 2")
  def test_context_parallel_reaches_the_layers(self):
    """--cp on a Qwen3.5-family model, batch-split or not, passes the stage config (cp_collectives 'xla' and cp_attn
    'kv_gather' too) and the pipeline's rows -- refused by message where R = cp x mbs / (fsdp x ep) rows a device is
    no whole number, odd under batch split, a row no whole number of Gated DeltaNet chunks ((seq / cp) %
    gdn_chunk_size) or shorter than the conv's halo (gdn_conv_kernel_dim - 1 tokens) -- and every layer runs it,
    unsplit and batch-split: the Gated DeltaNet (qwen35.gdn_cp) and the gated attention (qwen35.attention_cp), so a
    pipeline of both builds, and an attention layer's mixer traces as a stage program traces it; from the command line
    as from Python.  The stage config refuses the Gated DeltaNet settings the context-parallel layer leaves out, and
    the gated attention settings its own does (num_kv_heads a multiple of cp, no cuDNN kernel).  Nothing compiles
    here."""
    base = qtiny(layers=4)  # fsdp 2 x ep 2, gdn_chunk_size 64
    split = dataclasses.replace(base, batch_split=True)
    short = dataclasses.replace(base, model=base.model.replace(gdn_chunk_size=2))  # rows of 2 tokens pass that check
    for scfg, kw, msg in (  # the rows, before the layers
        (base, dict(n_micro=8), "a microbatch of 1 sequences is 2 rows; context parallelism lays them out"),
        (base, dict(seq=192), "rows of seq / cp = 96 tokens, want a multiple of gdn_chunk_size=64"),
        (split, dict(n_micro=4), "is 1 a device, want an even number \\(cp=2: a row a chunk of seq / cp tokens"),
        (short, dict(seq=4), "rows of seq / cp = 2 tokens, want gdn_conv_kernel_dim - 1 = 3 or more: a row's conv"),
    ):
      with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
        pipe(scfg, cp=2, **kw)
    # chunks 0-2 one Gated DeltaNet layer each, chunk 3 the attention layer: unsplit they all build
    for kw in (dict(), dict(cp_attn="kv_gather"), dict(cp_collectives="xla")):
      with self.subTest(**kw):
        p = pipe(dataclasses.replace(base, **kw), cp=2, n_micro=4)
        self.assertEqual(([ch.kinds for ch in p.chunks][-1], p.cp), (("attn",), 2))
        self.assertEqual(p.scfg.cp_attn, kw.get("cp_attn", "ulysses"))
    for kw in (dict(), dict(cp_attn="kv_gather")):  # and batch-split: a row a half
      with self.subTest(batch_split=True, **kw):
        p = pipe(dataclasses.replace(split, **kw), cp=2, n_micro=2)
        want = (2, 2, True, kw.get("cp_attn", "ulysses"))
        self.assertEqual((p.cp, p.rows // 4, p.scfg.batch_split, p.scfg.cp_attn), want)
    ch, _, progs = stage_chunk(dataclasses.replace(base, cp=2), (2, 3), mbs=8, seq=128)  # a GDN and the attention layer
    self.assertEqual((ch.kinds, progs.n), (("gdn", "attn"), 2))

    # an attention layer's mixer, traced as a stage program traces it: the scheme's collectives, scoped
    def eqns(jaxpr):  # every equation, its sub-jaxprs' too
      for e in jaxpr.eqns:
        yield e
        for v in e.params.values():
          for sub in v if isinstance(v, (tuple, list)) else (v,):
            if hasattr(getattr(sub, "jaxpr", sub), "eqns"):
              yield from eqns(getattr(sub, "jaxpr", sub))

    shapes = ds_ep.qwen_layer_shapes(base.model)
    layer = {k: shapes["common"][k] for k in ("input_layernorm", "post_attention_layernorm")} | {"attn": shapes["attn"]}
    layer = jax.tree.map(lambda s: jax.ShapeDtypeStruct(s, jnp.float32), layer, is_leaf=lambda t: isinstance(t, tuple))
    for scheme, scopes in (("ulysses", {"cp_ulysses_qkv", "cp_ulysses_out"}), ("kv_gather", {"cp_kv_gather"})):
      with self.subTest(scheme=scheme):
        cp2 = dataclasses.replace(base, model=base.model.replace(attention_kernel="reference"), cp=2, cp_attn=scheme)
        mixer = jax.shard_map(
            lambda w, x, cp2=cp2: ds_ep.qwen_mixer_part(w, x, cp2),
            mesh=dsp.stage_meshes(1, cp2.fsdp, cp2.ep)[0],
            in_specs=(P(), P(ds_ep.FE)),
            out_specs=P(ds_ep.FE),
            check_vma=False,
        )
        jaxpr = jax.make_jaxpr(mixer)(layer, jax.ShapeDtypeStruct((8, 128, cp2.model.emb_dim), jnp.float32))
        names = {str(e.source_info.name_stack) for e in eqns(jaxpr.jaxpr) if e.primitive.name == "ppermute"}
        self.assertEqual(names, scopes)
    m = base.model
    for model, msg in (
        (m.replace(gdn_scan_impl="triton"), "gdn_scan_impl='triton': its Triton kernels start the recurrent state"),
    ):
      with self.subTest(msg=msg):
        with self.assertRaisesRegex(ValueError, f"^context parallelism \\(cp=2\\) and the Gated DeltaNet: {msg}"):
          dataclasses.replace(base, model=model, cp=2)
        dataclasses.replace(base, model=model)  # cp 1 takes them
    dataclasses.replace(base, model=m.replace(gdn_conv_impl="shift"), cp=2)
    # and the gated attention settings its context-parallel layer leaves out (qwen35.attention_cp), either scheme
    ring4 = dict(fsdp=1, ep=4, fsdp_collectives="xla")
    for kw, cp, msg in (
        (ring4, 4, "num_kv_heads=2 is not a multiple of cp=4: Ulysses' exchange hands each rank of a CP group"),
        (dict(ring4, cp_attn="kv_gather"), 4, "num_kv_heads=2 is not a multiple of cp=4"),
        (dict(model=m.replace(attention_kernel="cudnn")), 2, "attention_kernel 'cudnn': cuDNN's fused attention takes"),
    ):
      with self.subTest(msg=msg, **{k: str(v)[:20] for k, v in kw.items()}):
        with self.assertRaisesRegex(ValueError, f"^context parallelism \\(cp={cp}\\) and the gated attention: {msg}"):
          dataclasses.replace(base, cp=cp, **kw)
        dataclasses.replace(base, **{k: v for k, v in kw.items() if k != "cp_attn"})  # cp 1 takes them
    ap = dsp.make_parser()
    args = list(Q_TINY_ARGS) + ["--cp", "2"]  # fsdp 1 x ep 2, a microbatch of 2 sequences: 4 rows, 2 a device
    for extra in ([], ["--cp-collectives", "xla"], ["--cp-attn", "kv_gather"]):
      with self.subTest(extra=extra):  # chunk 0 layer 0, chunk 1 layers 1-3 (--layer-split 1,3): the attention layer 3
        p = dsp.build(ap.parse_args(args + extra))
        want = (2, "xla" if "xla" in extra else "auto", "kv_gather" if "kv_gather" in extra else "ulysses")
        self.assertEqual((p.cp, p.scfg.cp_collectives, p.scfg.cp_attn), want)
        self.assertEqual([ch.kinds for ch in p.chunks], [("gdn",), ("gdn", "gdn", "attn")])
    p = dsp.build(ap.parse_args(args + ["--batch-split"]))
    self.assertEqual((p.cp, p.scfg.batch_split), (2, True))
    self.assertEqual([ch.kinds for ch in p.chunks], [("gdn",), ("gdn", "gdn", "attn")])
    with self.assertRaisesRegex(ValueError, "^context parallelism \\(cp=2\\) and the Gated DeltaNet: gdn_scan_impl"):
      dsp.build(ap.parse_args(args + ["--gdn-scan", "triton"]))

  def test_context_parallel_schedules(self):
    """At cp > 1 a Qwen3.5-family pipeline runs its plain forward and backward programs under any order of them --
    breadth, 1f1b, the interleaved order, DualPipeV's -- and their F&B pairs (DualPipeV's, the interleaved order's, a
    custom order's fuse: each pair the two programs' parts composed, which QwenContextParallelPairs holds against the
    whole sequences), and refuses, by message and before anything is built, the schedules that build other programs:
    a split backward (zbh1, zbh2, a custom order's I and W ops), the stash scheduler's remat search, saved residuals
    -- batch-split or not; the interleaved order's empty list of paired stages pairs none, as no list.  (DeepSeek-V3's
    MLA runs F&B pairs and the stash schedule under cp: cp_test.CPPipeline.)"""
    unsplit = qtiny(layers=4, fsdp=1, ep=2)  # cp 2: 4 rows a microbatch, 2 a device (a row a half)
    head = (
        "^cp=2 on a Qwen3.5-family model: its context-parallel layers run in the plain forward and backward programs "
        "and their F&B pairs, under any order of them, not in "
    )
    custom = [(0, "F", 0), (1, "F", 0), (1, "B", 0), (0, "B", 0)]
    cases = (
        (dict(schedule="zbh1", chunks_per_stage=1), "a split backward \\(I / W ops: zbh1, zbh2 or a custom order's\\)$"),
        (dict(schedule="zbh2", chunks_per_stage=1), "a split backward"),
        (dict(schedule=custom[:2] + [(1, "I", 0), (1, "W", 0), (0, "B", 0)], chunks_per_stage=1), "a split backward"),
        (dict(schedule="stash"), "schedule 'stash' \\(its search of remat orders\\)$"),
        (dict(save_residuals=True), "save_residuals \\(the forward keeps its VJP's residuals\\)$"),
    )
    dual = dict(schedule="dualpipev", placement="v")
    for scfg in (unsplit, dataclasses.replace(unsplit, batch_split=True)):
      for kw, msg in cases:
        kw = dict(kw)
        save = kw.pop("save_residuals", False)
        sub = {k: str(v)[:30] for k, v in kw.items()}
        with self.subTest(batch_split=scfg.batch_split, save_residuals=save, **sub):
          with self.assertRaisesRegex(ValueError, head + msg):
            pipe(dataclasses.replace(scfg, save_residuals=save), cp=2, **kw)
      for kw, n_pairs in (
          (dict(schedule="breadth"), 0),
          (dict(schedule="1f1b"), 0),
          (dict(schedule="interleaved"), 0),
          (dict(schedule="interleaved", pair_stages="all"), 6),
          (dual, 5),
          (dict(dual, pair_stages=(1,)), 3),
          (dict(dual, pair_stages=()), 0),
      ):
        with self.subTest(batch_split=scfg.batch_split, **{k: str(v) for k, v in kw.items()}):
          p = pipe(scfg, cp=2, **kw)
          self.assertEqual((p.cp, p.scfg.batch_split, len(p.fuse)), (2, scfg.batch_split, n_pairs))
      d = pipe(scfg, cp=2, **dual)
      with self.subTest(batch_split=scfg.batch_split, custom="dualpipev's order and pairs"):
        q = pipe(scfg, cp=2, schedule=d.order, fuse=d.fuse, placement="v")
        self.assertEqual((q.cp, q.order, q.fuse), (2, d.order, d.fuse))
      for no_pairs in ((), []):  # the interleaved order with an empty list of paired stages: no pairs, as with none
        with self.subTest(batch_split=scfg.batch_split, pair_stages=no_pairs):
          p = pipe(scfg, cp=2, schedule="interleaved", pair_stages=no_pairs)
          self.assertEqual((p.cp, p.fuse), (2, frozenset()))

  def test_context_parallel_refusals(self):
    """Every refusal context parallelism meets, by message, in one place: from the command line wherever a flag asks
    for it -- `build` (which main calls before anything runs) -- and from Python where no flag does (packed documents
    into the context-parallel Gated DeltaNet, the cuDNN kernel).  The Qwen3.5 family's: num_kv_heads not a multiple of
    cp (either --cp-attn), rows of seq / cp tokens no whole number of Gated DeltaNet chunks, the Triton scan, packed
    documents, the cuDNN kernel, an odd number of rows a device under --batch-split, and the schedules nothing holds
    against its context-parallel layers -- a split backward, the stash scheduler, saved residuals (F&B pairs run:
    --schedule dualpipev and interleaved's --pair-stages build).
    DeepSeek-V3's: --cp-attn, --cp-collectives xla, --batch-split (native or Lineage's
    layers), MTP and the sequence-wise aux loss.  And what context parallelism takes: --gdn-conv shift, and either
    fold form, --gdn-cp-fold tree (the default) or scan.  Nothing compiles here."""
    from tests.unit.mpmd_test.ds_ep_test import TINY_ARGS  # pylint: disable=import-outside-toplevel

    ap = dsp.make_parser()
    qwen = list(Q_TINY_ARGS) + ["--cp", "2"]  # fsdp 1 x ep 2, R = 2 rows a device
    ring4 = qwen + ["--ep", "4"]  # fsdp 1 x ep 4 (a flag given twice: the last wins)
    ds = list(TINY_ARGS) + ["--cp", "2"]
    gdn = "^context parallelism \\(cp=2\\) and the Gated DeltaNet: "
    attn = "^context parallelism \\(cp=4\\) and the gated attention: num_kv_heads=2 is not a multiple of cp=4"
    sched = (
        "^cp=2 on a Qwen3.5-family model: its context-parallel layers run in the plain forward and backward programs "
        "and their F&B pairs, under any order of them, not in "
    )
    for args, error, msg in (
        (ring4 + ["--cp", "4"], ValueError, attn),
        (ring4 + ["--cp", "4", "--cp-attn", "kv_gather"], ValueError, attn),
        (
            ring4 + ["--cp", "4", "--heads", "8", "--kv-heads", "4", "--seq", "384"],
            ValueError,
            "rows of seq / cp = 96 tokens, want a multiple of gdn_chunk_size=64",
        ),
        (qwen + ["--gdn-scan", "triton"], ValueError, gdn + "gdn_scan_impl='triton'"),
        (qwen + ["--batch-split", "--gbs", "2", "--mb", "2"], ValueError, "is 1 a device, want an even number"),
        (qwen + ["--schedule", "zbh1"], ValueError, sched + "a split backward"),
        (qwen + ["--schedule", "zbh2"], ValueError, sched + "a split backward"),
        (qwen + ["--schedule", "stash"], ValueError, sched + "schedule 'stash'"),
        (qwen + ["--save-residuals", "on"], ValueError, sched + "save_residuals"),
        (ds + ["--cp-attn", "ulysses"], ValueError, "^cp_attn 'ulysses': how a Qwen3.5-family model's gated attention"),
        (ds + ["--cp-collectives", "xla"], ValueError, "^cp_collectives 'xla' \\(cp=2\\): DeepSeek-V3's MLA gathers"),
        (
            ds + ["--batch-split", "--batch-split-impl", "native", "--gbs", "8"],
            ValueError,
            "^batch_split on DeepSeek-V3 runs without context parallelism \\(cp=2\\): use cp 1",
        ),
        (
            ds + ["--batch-split", "--batch-split-impl", "lineage", "--gbs", "8"],
            ValueError,
            "cp 2: Lineage's layers run without context parallelism",
        ),
        (ds + ["--mtp", "1"], ValueError, "^MTP shifts tokens along the sequence: not under context parallelism"),
        (
            ds + ["--lb-loss-weight", "0.01"],
            ValueError,
            "the pipeline runs Megatron-LM's sequence-wise aux loss .*, without context parallelism",
        ),
    ):
      with self.subTest(args=" ".join(args[-8:])):
        with self.assertRaisesRegex(error, msg):
          dsp.build(ap.parse_args(args))
    # from Python: the settings no flag gives
    base = qtiny(layers=4)
    m = base.model
    with self.assertRaisesRegex(ValueError, "^context parallelism \\(cp=2\\) and the gated attention: attention_kernel"):
      dataclasses.replace(base, model=m.replace(attention_kernel="cudnn"), cp=2)
    from maxtext.experimental.mpmd.jax.qwen35 import gdn_cp as q_gdn_cp  # pylint: disable=import-outside-toplevel

    group = types.SimpleNamespace(cp=2, ep=2, cp_collectives="auto")  # the pipeline passes no segment ids: by hand
    w = jax.tree.map(
        lambda s: jax.ShapeDtypeStruct(s, jnp.float32),
        ds_ep.qwen_layer_shapes(m)["gdn"],
        is_leaf=lambda t: isinstance(t, tuple),
    )
    pre = jax.shard_map(
        lambda w, x, seg: q_gdn_cp.gdn_pre(w, x, m, group, segment_ids=seg)[0],
        mesh=dsp.stage_meshes(1, 1, 2)[0],
        in_specs=(P(), P(ds_ep.FE), P(ds_ep.FE)),
        out_specs=P(ds_ep.FE),
        check_vma=False,
    )
    rows = jax.ShapeDtypeStruct((4, 128, m.emb_dim), jnp.float32), jax.ShapeDtypeStruct((4, 128), jnp.int32)
    with self.assertRaisesRegex(ValueError, gdn + "packed documents \\(segment ids\\)"):
      jax.make_jaxpr(pre)(w, *rows)
    v2 = ["--vv", "2", "--layer-split", "1,1,1,1", "--mb", "4", "--gbs", "8"]  # M = 4, two rows a device at cp 2
    for more, n_pairs in ((["--schedule", "interleaved", "--pair-stages", "all"], 6), (["--schedule", "dualpipev"], 5)):
      with self.subTest(pairs=" ".join(more)):  # F&B pairs at cp 2
        p = dsp.build(ap.parse_args(qwen + v2 + more))
        self.assertEqual((p.cp, len(p.fuse)), (2, n_pairs))
    p = dsp.build(ap.parse_args(qwen + ["--gdn-conv", "shift"]))  # what it takes
    self.assertEqual((p.cp, p.scfg.model.gdn_conv_impl, p.scfg.model.gdn_cp_fold), (2, "shift", "tree"))
    p = dsp.build(ap.parse_args(qwen + ["--gdn-cp-fold", "scan"]))
    self.assertEqual((p.cp, p.scfg.model.gdn_cp_fold), (2, "scan"))
    with self.assertRaisesRegex(ValueError, "^gdn_cp_fold must be one of \\('tree', 'scan'\\), got 'pairs'$"):
      m.replace(gdn_cp_fold="pairs")

  def test_pipeline(self):
    """No stash modes (STASH_POLICIES name MLA's residuals) -- no stash policy, under any schedule -- and no 'auto'
    prefetch pins (`pin_windows` prices MLA's FLOPs), before anything is built; the stash schedule without a policy
    (--stash none), a search of remat-only orders, builds, as on DeepSeek; pins by SPEC take the Qwen leaf names,
    and refuse DeepSeek's."""
    scfg = qtiny(layers=4, fsdp=1, ep=2)
    for kw in (
        dict(stash="lite"),
        dict(schedule="stash", stash="lite"),
        dict(schedule="interleaved", stash="attn"),
        dict(schedule="dualpipev", placement="v", stash="attn"),
    ):
      with self.subTest(**kw), self.assertRaisesRegex(ValueError, "stash modes are not implemented for the Qwen3.5"):
        pipe(scfg, **kw)
    p = pipe(scfg, schedule="stash")
    self.assertEqual((p.modes, p.stash_bytes), ({}, {}))
    self.assertTrue(p.schedule_name.startswith("stash none"), p.schedule_name)
    with self.assertRaisesRegex(ValueError, "prefetch_pin 'auto' .* for the Qwen3.5 family pin by SPEC"):
      pipe(scfg, prefetch_pin="auto")
    ch = pipe(scfg).chunks[0]
    with self.assertRaisesRegex(ValueError, "a Qwen3.5-family stage has no window model"):
      ds_ep.pin_windows(scfg, ch, 4096)
    p = pipe(scfg, prefetch_pin="hn=00.mlp.routed_experts.wi_0,00.mlp.routed_experts.wo")
    self.assertTrue(p.pins)
    with self.assertRaisesRegex(ValueError, "moe.wi_0"):
      pipe(scfg, prefetch_pin="hn=moe.wi_0")
    # the same options on DeepSeek build
    pipe(tiny(layers=4, fsdp=1, ep=2), prefetch_pin="auto")

  def test_cli(self):
    """The model flags only the DeepSeek-V3 layers implement (MLA's --q-lora, --kv-lora; dense layers, the routed
    bias, its update rate and groups, the aux loss, MTP) are refused under a Qwen --model, the Qwen-only ones
    (--kv-heads, --head-dim, --gdn-*) under deepseek3 -- by `build`, so by `main` before anything runs.
    --float32-gate-logits, which MaxText's qwen3_5 takes too, reaches the Qwen model's config."""
    ap = dsp.make_parser()
    q38 = ["--model", "qwen3.8-2.4t-a95b"]
    ds_only = "only the DeepSeek-V3 layers implement these, but --model is"
    for args, msg in (
        (q38 + ["--q-lora", "64"], f"\\['--q-lora'\\]: {ds_only} qwen3.8-2.4t-a95b"),
        (["--model", "qwen3.5-397b-a17b", "--kv-lora", "64"], f"\\['--kv-lora'\\]: {ds_only} qwen3.5-397b-a17b"),
        (q38 + ["--dense-layers", "1", "--mlp", "512"], f"\\['--dense-layers', '--mlp'\\]: {ds_only}"),
        (
            q38 + ["--routing", "topk", "--routed-bias", "on", "--bias-update-rate", "0.001"],
            f"\\['--routed-bias', '--bias-update-rate'\\]: {ds_only}",
        ),
        (
            q38 + ["--routing", "topk", "--routing-groups", "8", "--topk-groups", "4"],
            f"\\['--routing-groups', '--topk-groups'\\]: {ds_only}",
        ),
        (
            q38 + ["--float32-gate-logits", "on", "--lb-loss-weight", "0.01", "--mtp", "1"],
            f"\\['--lb-loss-weight', '--mtp'\\]: {ds_only}",
        ),
        (["--kv-heads", "2"], "\\['--kv-heads'\\]: Qwen3.5-family flags, but --model is deepseek3"),
        (
            ["--model", "deepseek3", "--head-dim", "64", "--gdn-value-head-dim", "32"],
            "\\['--head-dim', '--gdn-value-head-dim'\\]: Qwen3.5-family flags",
        ),
    ):
      with self.subTest(args=args):
        with self.assertRaisesRegex(ValueError, msg):
          dsp.model_config(ap.parse_args(args))
        with self.assertRaisesRegex(ValueError, msg):
          dsp.main(args + ["--dry-run"])
    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
      ap.parse_args(["--model", "qwen3_5"])
    for flag, f32 in (("on", True), ("off", False)):
      self.assertIs(dsp.model_config(ap.parse_args(q38 + ["--float32-gate-logits", flag])).float32_gate_logits, f32)
      self.assertIs(
          dsp.build(ap.parse_args(Q_TINY_ARGS + ["--float32-gate-logits", flag])).scfg.model.float32_gate_logits, f32
      )

  @testing.needs_devices(8, "two stages of qtiny's fsdp 2 x ep 2")
  def test_stream_mode(self):
    """batch_split_mode 'stream' (--batch-split-mode stream): what its programs do not run is refused by the
    StageConfig, all at once; a chunk's fixed programs are the unsplit ones under it (no halves, so no even number of
    rows); the pipeline refuses, by message, what a stream cannot run with -- an odd number of microbatches, an
    order whose runs are not of an even length (sched.stream_runs: 1F1B's, interleaved 1F1B's, DualPipeV's unpaired),
    F&B pairs (DualPipeV's or interleaved 1F1B's), a split backward, offloaded residuals,
    prefetch pins, an FSDP tie, and as before stash modes and the combine tie -- and then the mode itself, which its
    step loop does not drive yet; and the CLI refuses 'auto'.  Nothing compiles."""
    base = qtiny()
    split = dict(batch_split=True, batch_split_mode="stream")
    tokamax_acc_own = dict(
        gmm_impl="tokamax", use_ragged_sort=False, inplace_dw=True, inplace_dw_any_dtype=True, acc_dtype=jnp.float32
    )
    for kw, msg in (
        (dict(batch_split_mode="auto"), "batch_split_mode must be one of \\('intra', 'stream'\\), got 'auto'"),
        (dict(batch_split_mode="stream"), "cannot run with: batch_split off"),
        (dict(split, batch_split_impl="lineage"), "cannot run with: batch_split_impl 'lineage'"),
        (dict(split, grad_reduce="microbatch"), "cannot run with: grad_reduce 'microbatch'"),
        (dict(split, save_residuals=True), "cannot run with: save_residuals"),
        (dict(split, shard_mode="explicit", fsdp_collectives="xla"), "cannot run with: shard_mode 'explicit'"),
        (dict(split, **tokamax_acc_own), "an accumulator of its own dtype inside tokamax's dW kernel"),
        (
            dict(split, grad_reduce="microbatch", save_residuals=True),
            "grad_reduce 'microbatch' [^;]*; save_residuals",
        ),
    ):
      with self.subTest(**{k: str(v)[:40] for k, v in kw.items()}), self.assertRaisesRegex(ValueError, msg):
        dataclasses.replace(base, **kw)
    with self.assertRaisesRegex(ValueError, "cannot run with: DeepSeek-V3's layers"):
      dataclasses.replace(tiny(), batch_split=True, batch_split_impl="native", batch_split_mode="stream")
    # what it takes: the step cadence, auto sharding, tokamax's in-place dW into an accumulator of the compute dtype
    for kw in (split, dict(split, cp=2), dict(split, cp=2, cp_attn="kv_gather"), dict(split, split_dw="sum")):
      with self.subTest(**{k: str(v)[:40] for k, v in kw.items()}):
        self.assertTrue(dataclasses.replace(base, **kw).stream_split)
    self.assertFalse(base.stream_split)
    self.assertEqual(base.batch_split_mode, "intra")
    scfg = dataclasses.replace(base, **split)
    # the fixed programs are the plain ones: unsplit residuals, and one row a device builds
    ch, _, pr = stage_chunk(dataclasses.replace(scfg, fsdp=2, ep=2), (2, 3), mbs=4)
    self.assertEqual((pr.split, pr.n_res), (False, 1))
    _, _, pr = stage_chunk(dataclasses.replace(qtiny(batch_split=True), fsdp=2, ep=2), (2, 3), mbs=8)
    self.assertEqual((pr.split, pr.n_res), (True, 0))
    with self.assertRaisesRegex(ValueError, "batch_split runs each device's rows as two halves"):
      stage_chunk(dataclasses.replace(qtiny(batch_split=True), fsdp=2, ep=2), (2, 3), mbs=4)
    # the pipeline's refusals, before anything is traced, then the mode's
    p_kw = dict(n_micro=4, global_batch=16)
    for kw, msg in (
        (dict(n_micro=3, global_batch=12), "cannot run with: an odd number of microbatches \\(3"),
        (dict(prefetch_pin="hn=00.mlp.routed_experts.wi_0"), "cannot run with: prefetch pins"),
        (dict(fsdp_tie="gap", fsdp_scope="repeat"), "cannot run with: fsdp_tie 'gap'"),
        (dict(offload_residuals=True), "cannot run with: offload_residuals"),
        (dict(schedule="interleaved", pair_stages="all"), "cannot run with: F&B pairs"),
        (dict(schedule="dualpipev", placement="v"), "cannot run with: F&B pairs"),
        (dict(schedule="1f1b"), "stage 1 runs chunk 1's forwards of microbatch 2 .* as a run of 1: a stream pairs"),
        (dict(schedule="interleaved"), "as a run of 1: a stream pairs"),
        (
            dict(schedule="dualpipev", placement="v", pair_stages=()),
            "stage 0 runs chunk 0's forwards of microbatches 0-2 .* as a run of 3: a stream pairs",
        ),
        (dict(stash="lite"), "stash modes are not implemented for the Qwen3.5 family"),
        (dict(fsdp_combine_tie="all", fsdp_scope="repeat"), "fsdp_combine_tie 'all' cannot tie with: batch split"),
        (dict(offload_residuals=True, n_micro=3, global_batch=12), "odd number of microbatches .*; offload_residuals"),
    ):
      with self.subTest(**{k: str(v)[:40] for k, v in kw.items()}), self.assertRaisesRegex(ValueError, msg):
        pipe(scfg, **{**p_kw, **kw})
    zb = dataclasses.replace(scfg, fsdp=1, ep=2)
    with self.assertRaisesRegex(ValueError, "cannot run with: a split backward \\(I and W ops\\)"):
      dsp.Pipeline(
          zb,
          n_stages=3,
          chunks_per_stage=1,
          n_micro=6,
          global_batch=12,
          seq=256,
          schedule="zbh1",
          fsdp_scope="step",
          layer_split=(1, 2, 1),
      )
    for kw in (p_kw, dict(n_micro=2, global_batch=8, placement="v"), dict(p_kw, layer_split=(0, 2, 1, 1))):
      with self.subTest(**{k: str(v)[:40] for k, v in kw.items()}):
        with self.assertRaisesRegex(NotImplementedError, "does not drive the stream programs yet"):
          pipe(scfg, **kw)
    # --batch-split-mode: intra by default; auto refused by build, stream by the pipeline
    ap = dsp.make_parser()
    args = Q_TINY_ARGS + ["--gbs", "8", "--batch-split"]
    self.assertEqual(ap.parse_args(args).batch_split_mode, "intra")
    self.assertEqual(dsp.build(ap.parse_args(args)).scfg.batch_split_mode, "intra")
    with self.assertRaisesRegex(ValueError, "--batch-split-mode auto: .* give --batch-split-mode intra"):
      dsp.build(ap.parse_args(args + ["--batch-split-mode", "auto"]))
    with mock.patch.object(ds_ep, "ChunkPrograms", side_effect=AssertionError("built")):
      with self.assertRaisesRegex(ValueError, "--batch-split-mode auto"):
        dsp.build(ap.parse_args(args + ["--batch-split-mode", "auto"]))
    with self.assertRaisesRegex(NotImplementedError, "does not drive the stream programs yet"):
      dsp.build(ap.parse_args(args + ["--batch-split-mode", "stream"]))
    with self.assertRaisesRegex(ValueError, "batch_split_mode 'stream' cannot run with: batch_split off"):
      dsp.build(ap.parse_args(Q_TINY_ARGS + ["--batch-split-mode", "stream"]))
    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
      ap.parse_args(args + ["--batch-split-mode", "halves"])

  def test_lineage_batch_split(self):
    """--batch-split-impl lineage (batch_split_impl 'lineage') runs Lineage's layers, which are DeepSeek-V3's: a
    Qwen3.5-family model is refused alone, as a ValueError naming the model (not an AttributeError on a DeepSeekConfig
    field), by the StageConfig, by ds_ep_lineage.check, and by `build` before anything is probed or built; and by
    `main` so too, whatever MaxText is installed and whatever the backend -- no Lineage asked for first, no device
    refused, no flag named as one Lineage's layers ignore or apply in part."""
    from maxtext.experimental.mpmd.jax import ds_ep_lineage

    base = qtiny()
    for kw in (
        dict(batch_split=True, batch_split_impl="lineage"),
        dict(batch_split=True, batch_split_impl="lineage", shard_mode="explicit", random_routing=False),
    ):
      with self.subTest(**kw):
        with self.assertRaisesRegex(ValueError, "Lineage builds DeepSeek-V3's layers only") as e:
          dataclasses.replace(base, **kw)
        self.assertNotIn("shard_mode", str(e.exception))  # the stage's settings are moot
        self.assertIn(
            "(batch_split_impl 'native' -- the Qwen3.5 family's default, None -- runs its split_layers)", str(e.exception)
        )
    self.assertFalse(dataclasses.replace(base, batch_split=False, batch_split_impl="lineage").lineage_split)
    with self.assertRaisesRegex(ValueError, "a Qwen3.5-family model -- Lineage builds DeepSeek-V3's layers only"):
      ds_ep_lineage.check(base.model)
    # the flags as asked (Lineage's defaults), every Lineage-only check silent: build gives the one reason
    args = Q_TINY_ARGS + ["--gbs", "8", "--batch-split", "--batch-split-impl", "lineage", "--float32-gate-logits", "on"]
    a = dsp.make_parser().parse_args(args)
    self.assertEqual(
        (a.batch_split_impl, a.routing, a.shard_mode, dsp.uses_lineage(a)), ("lineage", "topk", "explicit", True)
    )

    def missing():
      raise ImportError("ds_ep_lineage could not import MaxText's Lineage stack: No module named 'typeguard'")

    cpu = [types.SimpleNamespace(platform="cpu", device_kind="cpu")]
    with mock.patch.object(ds_ep_lineage, "import_lineage", missing):
      self.assertIsNone(dsp.lineage_missing(a))
    self.assertIsNone(dsp.lineage_off_tpu(a, cpu))
    self.assertEqual((dsp.lineage_ignored(a), dsp.lineage_partial(a)), ([], []))  # (--gmm-impl, --ragged-sort given)
    want = (
        r"^--batch-split runs Lineage's layers \(--batch-split-impl lineage\), which cannot run this: --model "
        r"qwen3.8-2.4t-a95b: Lineage builds DeepSeek-V3's layers only, [^;]* \(leave --batch-split-impl out: a "
        r"Qwen3.5-family model's default, native, runs ds_ep.split_layers\)$"
    )
    with (
        mock.patch.object(ds_ep_lineage, "import_lineage", missing),
        mock.patch.object(dsp, "offload_answers", side_effect=AssertionError("probed")),
        mock.patch.object(ds_ep, "ChunkPrograms", side_effect=AssertionError("built")),
    ):
      with self.assertRaisesRegex(ValueError, want):
        dsp.build(a)
      for extra in ([], ["--dry-run"]):
        with self.subTest(main=extra):
          with self.assertRaisesRegex(ValueError, want), contextlib.redirect_stdout(io.StringIO()) as log:
            dsp.main(args + extra)
          self.assertNotIn("warning", log.getvalue())


# ---------------------------------------------------------------------- flags
@pytest.mark.xdist_group(name="ds_ep_qwen_test.short")  # one CI worker, with QwenRefusals (see the note above it)
@testing.needs_devices(4)
class QwenFlags(unittest.TestCase):
  """`--model`: a Qwen3.5-family model by its MaxText name makes its dims the shape flags' defaults."""

  CLI = dict(
      layers="num_decoder_layers",
      emb="emb_dim",
      heads="num_query_heads",
      kv_heads="num_kv_heads",
      head_dim="head_dim",
      moe_mlp="moe_mlp_dim",
      experts="num_experts",
      topk="num_experts_per_tok",
      vocab="vocab_size",
      gdn_key_heads="gdn_num_key_heads",
      gdn_value_heads="gdn_num_value_heads",
      gdn_key_head_dim="gdn_key_head_dim",
      gdn_value_head_dim="gdn_value_head_dim",
  )

  def test_model_defaults_are_the_yml(self):
    """`--model qwen3.8-2.4t-a95b` alone is the yml's model: 92 layers, emb 8192, 64 / 4 heads of 256, a GDN of
    16 / 128 heads of 128, 512 experts of 2048, top-10, vocab 248320; the MLA flags None.  `model_config` builds
    the Qwen35Config of those dims, with MaxText's qwen3_5 rest (the 4-layer cycle, partial rotary 0.25, rope
    10M, a 4-tap conv, 64-token GDN chunks, one shared expert, renormalised top-k) and the yml's rotary embedding:
    the partial RoPE (MaxText's use_mrope is base.yml's false there), where the Qwen3.5 models take the text
    mRoPE their ymls set; --qwen-rope overrides it."""
    a = dsp.make_parser().parse_args(["--model", "qwen3.8-2.4t-a95b"])
    self.assertEqual({k: getattr(a, k) for k in self.CLI}, {k: QWEN38[f] for k, f in self.CLI.items()})
    self.assertEqual((a.q_lora, a.kv_lora), (None, None))
    cfg = dsp.model_config(a)
    self.assertIsInstance(cfg, Qwen35Config)
    self.assertTrue(ds_ep.is_qwen(cfg))
    for f, v in QWEN38.items():
      self.assertEqual(getattr(cfg, f), v, f)
    self.assertEqual(cfg.mrope_section, (11, 11, 10))  # qwen3.5's, at head_dim 256 (unread here)
    self.assertEqual((a.qwen_rope, cfg.use_mrope), ("partial", False))
    for name, rope in (("qwen3.5-397b-a17b", True), ("qwen3.5-35b-a3b", True)):
      self.assertIs(dsp.model_config(dsp.make_parser().parse_args(["--model", name])).use_mrope, rope, name)
    over = dsp.make_parser().parse_args(["--model", "qwen3.8-2.4t-a95b", "--qwen-rope", "mrope"])
    self.assertIs(dsp.model_config(over).use_mrope, True)
    self.assertEqual(
        (cfg.max_target_length, cfg.weight_dtype, cfg.attention_kernel), (4096, jnp.bfloat16, "tokamax_splash")
    )
    # every model in the table builds, with an mRoPE split summing to rotary_dim // 2
    for name in dsp.QWEN_MODELS:
      c = dsp.model_config(dsp.make_parser().parse_args(["--model", name]))
      self.assertEqual(sum(c.mrope_section), c.rotary_dim // 2, name)
      self.assertEqual(c.num_decoder_layers % c.inhomogeneous_layer_cycle_interval, 0, name)
    c = dsp.model_config(dsp.make_parser().parse_args(["--model", "qwen3.5-397b-a17b"]))
    q397 = Qwen35Config()  # the class defaults are 397B-A17B's
    self.assertEqual({f: getattr(c, f) for f in self.CLI.values()}, {f: getattr(q397, f) for f in self.CLI.values()})
    c = dsp.model_config(dsp.make_parser().parse_args(["--model", "qwen3.5-35b-a3b"]))
    q35 = qwen35_35b()  # the port's preset of MaxText's yml
    self.assertEqual({f: getattr(c, f) for f in self.CLI.values()}, {f: getattr(q35, f) for f in self.CLI.values()})

  def test_models_are_maxtexts_ymls(self):
    """Every QWEN_MODELS entry is MaxText's configs/models/<name>.yml, field for field: a qwen3_5 decoder of the
    4-layer cycle with one shared expert, and every dim the flags take.  The ymls are MaxText's configs/models/
    (maxtext_parity.maxtext_models_dir)."""
    models = mp.maxtext_models_dir()
    if yaml is None:
      self.skipTest("no yaml")
    self.assertTrue(os.path.isfile(os.path.join(models, "deepseek3-671b.yml")), models)
    root = pathlib.Path(models)
    keys = dict(
        layers="base_num_decoder_layers",
        emb="base_emb_dim",
        heads="base_num_query_heads",
        kv_heads="base_num_kv_heads",
        head_dim="head_dim",
        moe_mlp="base_moe_mlp_dim",
        experts="num_experts",
        topk="num_experts_per_tok",
        vocab="vocab_size",
        gdn_key_heads="gdn_num_key_heads",
        gdn_value_heads="gdn_num_value_heads",
        gdn_key_head_dim="gdn_key_head_dim",
        gdn_value_head_dim="gdn_value_head_dim",
    )
    for name, dims in dsp.QWEN_MODELS.items():
      f = root / f"{name}.yml"
      y = yaml.safe_load(f.read_text())
      with self.subTest(name):
        self.assertEqual({k: dims[k] for k in keys}, {k: y[yk] for k, yk in keys.items()})
        self.assertEqual(
            (y["decoder_block"], y["inhomogeneous_layer_cycle_interval"], y["shared_experts"]), ("qwen3_5", 4, 1)
        )
        # no use_mrope in the yml: base.yml's false, the partial RoPE
        self.assertEqual(dims["qwen_rope"], "mrope" if y.get("use_mrope", False) else "partial")

  def test_given_flags_win(self):
    """A shape flag given wins over the model's default (fewer layers and experts at the per-layer dims), and the
    tiny dims all given build Q_TINY's dims, with qwen3.8's partial RoPE."""
    a = dsp.make_parser().parse_args(
        ["--model", "qwen3.8-2.4t-a95b", "--layers", "8", "--experts", "64", "--weight-dtype", "float32"]
    )
    self.assertEqual((a.layers, a.experts, a.emb, a.gdn_value_heads, a.topk), (8, 64, 8192, 128, 10))
    cfg = dsp.model_config(a)
    self.assertEqual((cfg.num_decoder_layers, cfg.num_experts, cfg.emb_dim, cfg.weight_dtype), (8, 64, 8192, jnp.float32))
    cfg = dsp.model_config(dsp.make_parser().parse_args(Q_TINY_ARGS))
    for f, v in Q_TINY.items():
      if f not in ("max_target_length", "attention_kernel"):
        self.assertEqual(getattr(cfg, f), v, f)
    self.assertIs(cfg.use_mrope, False)  # --model qwen3.8's partial RoPE, not Q_TINY's default mRoPE

  def test_no_defaults_leak_between_parses(self):
    """One parser parses a Qwen --model, another Qwen one, then deepseek3: each parse gets its own model's
    defaults -- the third exactly what a fresh parser gives with nothing set."""
    fresh = vars(dsp.make_parser().parse_args([]))
    ap = dsp.make_parser()
    self.assertEqual(ap.parse_args(["--model", "qwen3.8-2.4t-a95b"]).emb, 8192)
    a = ap.parse_args(["--model", "qwen3.5-35b-a3b"])
    self.assertEqual((a.layers, a.emb, a.experts, a.topk, a.gdn_value_heads), (40, 2048, 256, 8, 32))
    self.assertEqual(vars(ap.parse_args([])), fresh)
    self.assertEqual(vars(ap.parse_args(["--model", "deepseek3"])), fresh)
    self.assertEqual(ap.parse_args(["--model", "qwen3.8-2.4t-a95b"]).emb, 8192)

  def test_parser_reads_its_arguments_once(self):
    """The model is peeked at, then parsed for real, from one list: a one-shot iterator of arguments keeps every
    flag (as a plain parser's does); a model in a given namespace picks the defaults; and a parser's own
    set_defaults, before or after a Qwen parse, still holds for the parses after it."""
    a = dsp.make_parser().parse_args(iter(["--model", "qwen3.8-2.4t-a95b", "--layers", "8", "--mb", "4"]))
    self.assertEqual((a.model, a.layers, a.mb, a.emb), ("qwen3.8-2.4t-a95b", 8, 4, 8192))
    a = dsp.make_parser().parse_args(iter(["--layers", "6"]))
    self.assertEqual((a.model, a.layers, a.emb), ("deepseek3", 6, 7168))
    a = dsp.make_parser().parse_args([], namespace=argparse.Namespace(model="qwen3.8-2.4t-a95b"))
    self.assertEqual((a.layers, a.emb, a.q_lora), (92, 8192, None))
    ap = dsp.make_parser()
    ap.parse_args(["--model", "qwen3.8-2.4t-a95b"])
    ap.set_defaults(mb=4, emb=1024)
    self.assertEqual((ap.parse_args([]).mb, ap.parse_args([]).emb), (4, 1024))
    a = ap.parse_args(["--model", "qwen3.8-2.4t-a95b"])
    self.assertEqual((a.mb, a.emb), (4, 8192))  # the model's dim wins over set_defaults' emb
    self.assertEqual(ap.parse_args([]).emb, 1024)

  def test_a_namespace_model_yields_to_the_arguments(self):
    """The model whose defaults a parse takes is argparse's own pick: the arguments' --model, then a given
    namespace's, then the default.  With another model in the namespace -- Qwen3.8 there and DeepSeek-V3 in the
    arguments, the reverse, or Qwen3.5-35B there and Qwen3.8 in the arguments -- each parse is its arguments' alone
    and builds their model, where the namespace's model used to pick the dims (and then refuse flags nobody gave,
    or build Qwen3.8 at Qwen3.5-35B's dims)."""
    ds3 = ("deepseek3", 4, 7168, 1536, 512, None, None)
    q38 = ("qwen3.8-2.4t-a95b", 92, 8192, None, None, 4, "partial")
    for theirs, dims in (("qwen3.8-2.4t-a95b", ds3), ("deepseek3", q38), ("qwen3.5-35b-a3b", q38)):
      args = ["--model", dims[0]]
      with self.subTest(args=args, namespace=theirs):
        a = dsp.make_parser().parse_args(args, namespace=argparse.Namespace(model=theirs))
        self.assertEqual((a.model, a.layers, a.emb, a.q_lora, a.kv_lora, a.kv_heads, a.qwen_rope), dims)
        self.assertEqual(vars(a), vars(dsp.make_parser().parse_args(args)))
        cfg = dsp.model_config(a)
        self.assertEqual((ds_ep.is_qwen(cfg), cfg.num_decoder_layers, cfg.emb_dim), (dims is q38, *dims[1:3]))
    # with no --model among the arguments, the namespace's picks them
    a = dsp.make_parser().parse_args(["--layers", "8"], namespace=argparse.Namespace(model="qwen3.5-35b-a3b"))
    self.assertEqual((a.model, a.layers, a.emb, a.kv_heads, a.qwen_rope), ("qwen3.5-35b-a3b", 8, 2048, 2, "mrope"))

  def test_mrope_sections_split_evenly(self):
    """--qwen-rope mrope at any head dim: the three mRoPE sections are rotary_dim // 2 (rotary_dim = head_dim x
    Qwen35Config.partial_rotary_factor) split as evenly as it goes, none negative -- (11, 11, 10) at head_dim 256,
    as qwen3.5's yml -- where the ceil split went (1, 1, -1) at head dims 8 and 10 and (6, 6, 4) at 128."""
    for head_dim in (8, 10, 16, 32, 64, 128, 256):
      with self.subTest(head_dim=head_dim):
        cfg = dsp.model_config(
            dsp.make_parser().parse_args(
                ["--model", "qwen3.8-2.4t-a95b", "--qwen-rope", "mrope", "--head-dim", str(head_dim)]
            )
        )
        sec = cfg.mrope_section
        self.assertEqual(cfg.rotary_dim, int(head_dim * Qwen35Config.partial_rotary_factor))
        self.assertEqual(sum(sec), cfg.rotary_dim // 2)
        self.assertGreaterEqual(min(sec), 0)
        self.assertLessEqual(max(sec) - min(sec), 1)
        self.assertEqual(list(sec), sorted(sec, reverse=True))
        if head_dim == 256:
          self.assertEqual(sec, (11, 11, 10))

  def test_deepseek_unchanged(self):
    """Under deepseek3 (the default) every flag keeps the default it declares -- those --batch-split decides as
    split_defaults fills them in (--batch-split-impl lineage, --routing random, --shard-mode auto) --, the new ones
    are --model and the Qwen-only shape flags (None), and `model_config` is the DeepSeekConfig the flags always
    made."""
    ap = dsp.make_parser()
    declared = vars(
        dsp.split_defaults(
            argparse.Namespace(**{act.dest: act.default for act in dsp.make_parser()._actions if act.dest != "help"})
        )
    )
    self.assertEqual(
        {k: declared[k] for k in ("batch_split_impl", "routing", "shard_mode")},
        {"batch_split_impl": "lineage", "routing": "random", "shard_mode": "auto"},
    )
    a = ap.parse_args([])
    self.assertEqual(vars(a), declared)
    new = {
        "model": "deepseek3",
        "kv_heads": None,
        "head_dim": None,
        "gdn_key_heads": None,
        "gdn_value_heads": None,
        "gdn_key_head_dim": None,
        "gdn_value_head_dim": None,
    }
    self.assertEqual({k: vars(a)[k] for k in new}, new)
    self.assertEqual(
        (a.layers, a.emb, a.heads, a.q_lora, a.kv_lora, a.moe_mlp, a.experts, a.topk, a.vocab),
        (4, 7168, 128, 1536, 512, 2048, 128, 8, 32768),
    )
    cfg = dsp.model_config(a)
    self.assertFalse(ds_ep.is_qwen(cfg))
    self.assertEqual(
        (
            cfg.emb_dim,
            cfg.num_query_heads,
            cfg.num_kv_heads,
            cfg.q_lora_rank,
            cfg.kv_lora_rank,
            cfg.first_num_dense_layers,
            cfg.vocab_size,
        ),
        (7168, 128, 128, 1536, 512, 0, 32768),
    )

  def test_batch_split_is_split_layers(self):
    """--batch-split under a Qwen3.5-family --model runs ds_ep.split_layers (--batch-split-impl native), the
    family's only batch split -- Lineage builds DeepSeek-V3's layers only -- whatever MaxText is installed: the
    parser resolves the impl by the model (split_defaults), and with it --routing and --shard-mode as unsplit
    (random, auto); none of the Lineage-only checks speaks (no Lineage asked for, no backend refused, nothing named
    as ignored, applied in part or unused but what the flags gave), nothing refused on TPU either (native is
    refused there for DeepSeek-V3 only: native_split_refusal), and the summary names split_layers.  A StageConfig
    resolves batch_split_impl None alike, and first, so that its default wi tiling caps a Qwen batch split's dW tm
    at 256 under split_dw 'acc' (split_acc_wi_tiling); deepseek3 keeps lineage."""
    ap = dsp.make_parser()
    cpu = [types.SimpleNamespace(platform="cpu", device_kind="cpu")]
    for extra in (["--batch-split"], ["--batch-split", "--batch-split-impl", "native"], []):
      with self.subTest(extra=extra):
        a = ap.parse_args(Q_TINY_ARGS + ["--gbs", "8", "--float32-gate-logits", "on"] + extra)
        self.assertEqual((a.batch_split_impl, a.routing, a.shard_mode), ("native", "random", "auto"))
        self.assertFalse(dsp.uses_lineage(a))
        self.assertEqual((dsp.lineage_missing(a), dsp.lineage_off_tpu(a, cpu)), (None, None))
        self.assertEqual((dsp.lineage_ignored(a), dsp.lineage_partial(a), dsp.lineage_unused(a)), ([], [], []))
        self.assertIsNone(dsp.native_split_refusal(ap.parse_args(Q_TINY_ARGS + ["--platform", "tpu"] + extra)))
    # Lineage's own flags given where its layers do not run are named, but never an impl the flags did not give
    cf = ["--lineage-capacity-factor", "5"]
    for extra, want in (
        (
            ["--batch-split"] + cf,
            ["--lineage-capacity-factor 5: not used by --model " "qwen3.8-2.4t-a95b's batch split, ds_ep.split_layers"],
        ),
        (cf, ["--lineage-capacity-factor 5: not used without --batch-split"]),
        (["--batch-split-impl", "lineage"], ["--batch-split-impl lineage: not used without --batch-split"]),
        (["--batch-split-impl", "native"], []),
    ):  # (the model's default: not told apart)
      with self.subTest(extra=extra):
        a = ap.parse_args(Q_TINY_ARGS + ["--gbs", "8"] + extra)
        self.assertEqual([line.split(" (")[0] for line in dsp.lineage_unused(a)], want)
    self.assertEqual(ap.parse_args(["--batch-split"]).batch_split_impl, "lineage")
    # a namespace made by hand, without the flags split_defaults fills in: build resolves them by the model too
    hand = argparse.Namespace(
        **{
            k: v
            for k, v in vars(ap.parse_args(Q_TINY_ARGS + ["--gbs", "8", "--batch-split"])).items()
            if k not in ("batch_split_impl", "routing", "shard_mode")
        }
    )
    self.assertEqual(dsp.batch_split_impl(hand), "native")
    p = dsp.build(hand)
    self.assertFalse(hasattr(hand, "batch_split_impl"))
    self.assertEqual(
        (p.scfg.batch_split, p.scfg.batch_split_impl, p.scfg.lineage_split, p.scfg.random_routing, p.scfg.shard_mode),
        (True, "native", False, True, "auto"),
    )
    self.assertIn("batch_split=native (ds_ep.split_layers; each device's 2 rows", p.summary())
    self.assertNotIn("deprecated", p.summary())
    self.assertEqual(dsp.provenance(p.scfg)["batch_split_impl"], "native")
    with contextlib.redirect_stdout(io.StringIO()) as log:
      out = dsp.main(Q_TINY_ARGS + ["--gbs", "8", "--batch-split", "--dry-run"])
    self.assertNotIn("warning", log.getvalue())
    self.assertEqual(out["config"]["batch_split_impl"], "native")
    self.assertEqual((qtiny(batch_split=True).batch_split_impl, qtiny().batch_split_impl), ("native", "native"))
    self.assertFalse(qtiny(batch_split=True).lineage_split)
    # the default wi tiling (none given; qtiny's is TILE) reads the resolved impl: dW tm 256 under split_dw 'acc'
    cfg = qtiny().model
    self.assertEqual(
        [
            ds_ep.StageConfig(model=cfg, fsdp=1, ep=2, **kw).wi_tiling[6]
            for kw in ({}, dict(batch_split=True), dict(batch_split=True, split_dw="sum"))
        ],
        [512, 256, 512],
    )
    self.assertEqual(
        (tiny().batch_split_impl, tiny(batch_split=True, shard_mode="explicit", random_routing=False).batch_split_impl),
        ("lineage", "lineage"),
    )


# ---------------------------------------------------------------------- FLOPs
class MaxTextConfig(types.SimpleNamespace):
  """The fields MaxText's calculate_tflops_training_per_device reads of a qwen3_5 MoE model, from a Qwen35Config at
  per_device_batch_size 1: ce608b918's, which b33d0f687 and 1f1e0935a read too, all but use_m3_model (MaxText reads
  it first since bacbda5ac, 2026-10-26)."""

  def __init__(self, cfg, seq):
    from maxtext.common.common_types import DecoderBlockType

    super().__init__(
        decoder_block=DecoderBlockType.QWEN3_5,
        model_name="qwen3_5",
        per_device_batch_size=1,
        max_target_length=seq,
        emb_dim=cfg.emb_dim,
        num_decoder_layers=cfg.num_decoder_layers,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        vocab_size=cfg.vocab_size,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        shared_experts=cfg.shared_experts,
        moe_mlp_dim=cfg.moe_mlp_dim,
        mlp_dim=cfg.moe_mlp_dim,
        mlp_activations=list(cfg.mlp_activations),
        inhomogeneous_layer_cycle_interval=cfg.inhomogeneous_layer_cycle_interval,
        gdn_num_key_heads=cfg.gdn_num_key_heads,
        gdn_num_value_heads=cfg.gdn_num_value_heads,
        gdn_key_head_dim=cfg.gdn_key_head_dim,
        gdn_value_head_dim=cfg.gdn_value_head_dim,
        gdn_conv_kernel_dim=cfg.gdn_conv_kernel_dim,
        attention_type="global",
        share_kv_projections=False,
        mtp_num_layers=0,
        engram_layers=None,
        use_multimodal=False,
        gradient_accumulation_steps=1,
        use_dpo=False,
        use_m3_model=False,
    )  # base.yml's default


def flop_cases():
  """(name, config, seq): Qwen3.8 and Qwen3.5-397B at full dims, at two sequence lengths, and Q_TINY."""
  return [
      ("qwen3.8", Qwen35Config(**QWEN38), 4096),
      ("qwen3.8 seq 8192", Qwen35Config(**QWEN38), 8192),
      ("qwen3.5-397b", Qwen35Config(), 4096),
      ("tiny", Qwen35Config(num_decoder_layers=8, **Q_TINY), 256),
  ]


@testing.needs_devices(4)
class QwenFlops(unittest.TestCase):
  """MaxText's own FLOP accounting for decoder_block qwen3_5 (`dsp.qwen_training_flops`), the numerator of every
  TFLOP/s the pipeline prints."""

  def test_qwen38_is_maxtexts(self):
    """Qwen3.8-2.4T at seq 4096: 2268.036 TFLOP a sequence, 2215.878 of learnable weights + 52.158 of attention
    (causal attention and the delta rule) -- what MaxText's calculate_tflops_training_per_device reports at
    per_device_batch_size 1."""
    w, a = dsp.qwen_training_flops(Qwen35Config(**QWEN38), 4096, 4096)
    self.assertAlmostEqual(w / 1e12, 2215.878, delta=1e-3)
    self.assertAlmostEqual(a / 1e12, 52.158, delta=1e-3)
    self.assertLess(abs((w + a) / 1e12 / 2268.036 - 1), 1e-3)
    self.assertEqual(dsp.maxtext_training_flops(Qwen35Config(**QWEN38), 4096, 4096), (w, a))

  @testing.needs_devices(4)
  def test_maxtext_tflops_per_device(self):
    """A Qwen pipeline's per-device TFLOP a step: MaxText's for its gbs x seq tokens over S x fsdp x ep devices."""
    axes = testing.stage_axes()
    p = pipe(qtiny(layers=8, **axes), n_micro=2, global_batch=8)
    w, a = dsp.qwen_training_flops(p.scfg.model, 8 * 256, 256)
    devices = 2 * axes["fsdp"] * axes["ep"]
    self.assertAlmostEqual(dsp.maxtext_tflops_per_device(p), (w + a) / devices / 1e12, places=15)
    self.assertGreater(a, 0)

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4: cp 4 on an expert axis of 4")
  def test_context_parallelism_counts_the_whole_sequences(self):
    """Under --cp a device's rows are seq / cp tokens, but a step trains gbs whole sequences, each token's attention
    over every token before it in its sequence: the per-device TFLOP a step at cp 2 and 4 is cp 1's, MaxText's for
    gbs x seq tokens of seq-long sequences over S x fsdp x ep devices -- not the count for sequences of seq / cp,
    whose causal attention term is 1 / cp of it, which the rows' length would give.  (The fold, the state chain and
    kv_gather's masked kernel work are no model FLOPs, uncounted, as remat's recompute is.)"""
    scfg = qcp_xla(layers=8, fsdp=1, ep=4, fsdp_collectives="xla")
    p = {cp: pipe(scfg, cp=cp, n_micro=2, seq=CP_SEQ) for cp in (1, 2, 4)}
    self.assertEqual([p[cp].row_len for cp in (1, 2, 4)], [CP_SEQ, CP_SEQ // 2, CP_SEQ // 4])
    w, a = dsp.qwen_training_flops(p[1].scfg.model, 8 * CP_SEQ, CP_SEQ)
    for cp in (1, 2, 4):
      with self.subTest(cp=cp):
        self.assertEqual(dsp.maxtext_tflops_per_device(p[cp]), (w + a) / 8 / 1e12)
    for cp in (2, 4):
      w_row, a_row = dsp.qwen_training_flops(p[1].scfg.model, 8 * CP_SEQ, CP_SEQ // cp)
      self.assertEqual(w_row, w)
      self.assertLess(a_row, a)  # the causal attention term grows with the sequence the tokens attend over

  def test_against_maxtexts_function(self):
    """Bit-identical (to 1e-12) to MaxText's calculate_tflops_training_per_device itself, given the qwen3_5 fields
    it reads (MaxTextConfig)."""
    from maxtext.utils import maxtext_utils  # pylint: disable=import-outside-toplevel

    for name, cfg, seq in flop_cases():
      with self.subTest(name):
        total, weights, attention = maxtext_utils.calculate_tflops_training_per_device(MaxTextConfig(cfg, seq), log=False)
        w, a = dsp.qwen_training_flops(cfg, seq, seq)
        self.assertAlmostEqual(w / 1e12 / weights, 1.0, places=12)
        self.assertAlmostEqual(a / 1e12 / attention, 1.0, places=12)
        self.assertAlmostEqual((w + a) / 1e12 / total, 1.0, places=12)


# ---------------------------------------------------------------------- init
@testing.needs_devices(4)
class QwenInit(unittest.TestCase):
  """StagePrograms.init: MaxText's init rules where they shape the math (`ds_ep.qwen_init_rule`)."""

  def test_qwen_rules(self):
    """A chunk of 12 layers with the embedding and the head: the zero-centred norm scales (input,
    post-attention, final, query, key) start at 0 -- applied as 1 + scale --, the GDN's gated output norm and
    dt_bias at 1, A_log at log A with A ~ U(1e-9, 16), every kernel, routed expert and the embedding ~N(0,
    0.02^2), each leaf from its own key."""
    scfg = qtiny(layers=12)
    layers = tuple(range(12))
    ch = ds_ep.ChunkSpec(
        index=0, layers=layers, first=True, last=True, stage=0, kinds=ds_ep.layer_kinds(scfg.model, layers)
    )
    params = ds_ep.StagePrograms(scfg, [ch], dsp.stage_meshes(1, 2, 2)[0]).init(jax.random.key(0))[0]
    names = ds_ep.leaf_names(ch)
    self.assertEqual({x.dtype for x in jax.tree.leaves(params)}, {jnp.dtype(jnp.float32)})
    # A layer's leaves are its own: each name's leaves over the chunk's layers, concatenated on the layer axis
    groups = collections.defaultdict(list)
    for n, x in zip(names, jax.tree.leaves(params)):
      groups[n.split(".", 1)[1] if n[:2].isdigit() else n].append(np.asarray(x, np.float64))
    zeros = {"input_layernorm", "post_attention_layernorm", "decoder_norm", "attn.query_norm", "attn.key_norm"}
    ones = {"gdn.norm.rms_norm", "gdn.dt_bias"}
    normal = []
    for n, xs in groups.items():
      x = np.concatenate(xs)
      with self.subTest(n):
        if n in zeros:
          np.testing.assert_array_equal(x, 0)
        elif n in ones:
          np.testing.assert_array_equal(x, 1)
        elif n == "gdn.A_log":
          # 9 GDN layers x 16 heads: inside (log 1e-9, log 16], and A = exp(A_log) spread over (0, 16] about 8
          self.assertEqual(x.shape, (9, 16))
          self.assertGreaterEqual(x.min(), math.log(1e-9) - 1e-6)
          self.assertLessEqual(x.max(), math.log(16.0) + 1e-6)
          a = np.exp(x)
          self.assertLess(abs(a.mean() - 8.0), 4 * 16 / math.sqrt(12 * a.size))
          self.assertTrue(a.min() < 2 and a.max() > 14, (a.min(), a.max()))
        else:
          self.assertGreater(x.size, 1000)
          self.assertLess(abs(x.std() / 0.02 - 1), 0.05)
          self.assertLess(abs(x.mean()), 5 * 0.02 / math.sqrt(x.size))
          normal.extend(v.ravel()[:64] for v in xs)
    self.assertEqual(len(normal), sum(len(xs) for n, xs in groups.items() if n not in zeros | ones | {"gdn.A_log"}))
    self.assertEqual(len({v.tobytes() for v in normal}), len(normal))  # no two leaves share a draw

  def test_rules_are_the_ports(self):
    """`ds_ep.qwen_init_rule` is the port's init rule, `maxtext.experimental.mpmd.jax.qwen35.init.leaf_rule` -- its
    zeros / ones
    / a_log / normal choice on every leaf of a 12-layer chunk with the embedding and the head, each kind there --
    and ds_ep's A_LOG_RANGE its range: the two copies a new rule has to reach (its 'normal' draws by fan_in, ds_ep's
    as N(0, 0.02^2), on purpose)."""
    from maxtext.experimental.mpmd.jax.qwen35 import init as qs

    scfg = qtiny(layers=12)
    layers = tuple(range(12))
    ch = ds_ep.ChunkSpec(
        index=0, layers=layers, first=True, last=True, stage=0, kinds=ds_ep.layer_kinds(scfg.model, layers)
    )
    seen = collections.Counter()
    for path, shape in jax.tree_util.tree_flatten_with_path(ds_ep.chunk_shapes(scfg, ch), is_leaf=ds_ep._is_shape)[0]:
      keys = tuple(str(getattr(k, "key", k)) for k in path)
      want = qs.leaf_rule(keys, shape[1:] if keys[0] in ds_ep.STACKS else shape)[0]
      self.assertEqual(ds_ep.qwen_init_rule(path), want, "/".join(keys))
      seen[want] += 1
    self.assertEqual(set(seen), set(qs.LEAF_KINDS))
    self.assertEqual(ds_ep.A_LOG_RANGE, qs.A_LOG_RANGE)

  def test_deepseek_unchanged(self):
    """DeepSeek's init is what it always was: every 'scale' leaf exactly 1, every other leaf 0.02 x N(0, 1) from
    its own key of split(fold_in(key, chunk), leaves) -- the same draw, to the last bits the jitted program's
    fused erfinv rounds differently from the one here (measured: 1.2e-7)."""
    scfg = tiny(layers=2, fsdp=1, ep=2)
    ch = ds_ep.ChunkSpec(index=3, layers=(6, 7), first=False, last=True, stage=0)
    key = jax.random.key(5)
    got = ds_ep.StagePrograms(scfg, [ch], dsp.stage_meshes(1, 1, 2)[0]).init(key)[0]
    flat, _ = jax.tree_util.tree_flatten_with_path(ds_ep.chunk_shapes(scfg, ch), is_leaf=ds_ep._is_shape)
    ks = jax.random.split(jax.random.fold_in(key, ch.index), len(flat))
    self.assertEqual(sum(leaf_name(path) == "scale" for path, _ in flat), 5)  # 4 norms a layer + the final one
    for k, (path, s), x in zip(ks, flat, jax.tree.leaves(got), strict=True):
      where = jax.tree_util.keystr(path)
      self.assertEqual((x.shape, x.dtype), (s, jnp.dtype(jnp.float32)), where)
      if leaf_name(path) == "scale":
        np.testing.assert_array_equal(np.asarray(x), 1, err_msg=where)
      else:
        np.testing.assert_allclose(
            np.asarray(x), np.asarray(0.02 * jax.random.normal(k, s, jnp.float32)), rtol=1e-6, atol=1e-9, err_msg=where
        )


# ------------------------------------------------------------ compute dtypes
@testing.needs_devices(4)
class QwenComputeDtypes(unittest.TestCase):
  """A Qwen chunk's compute copies (`ds_ep.leaf_dtypes`) with fp32 weights and bf16 compute -- MaxText's own
  defaults for qwen3.8, and the TPU parity runs' setup: bf16 copies, but an fp32 one, bit for bit the master,
  of each leaf MaxText reads at the stored value in fp32 -- the norm scales under norm_numerics 'fp32' (its
  RMSNorm casts the stored scale, in the zero-centred norms and in the GDN gated norm's alike), the routers'
  kernels under float32_gate_logits (GateLogit casts the stored kernel).  The monolith gathers alike.  The (1, 3)
  cut: 14 norm scales (3 in chunk 0's GDN layer; 11 in chunk 1's two GDN layers, its attention layer and the
  final norm) and 4 routers."""

  @classmethod
  def setUpClass(cls):
    # init(key 0) of the pipeline, once for every test and subtest here: its masters are fp32 under any norm numerics
    # and float32_gate_logits (`ds_ep.leaf_dtypes`' storage dtypes), so each one's init gives these same values.
    cls.masters = init_params(cls.build(), jax.random.key(0))

  @staticmethod
  def build(**model):
    scfg = qtiny(layers=4, **testing.stage_axes())
    scfg = dataclasses.replace(scfg, model=scfg.model.replace(**model))
    return dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=1, n_micro=2, global_batch=8, seq=256, layer_split=(1, 3))

  def pipeline(self, **model):
    p = self.build(**model)
    self.assertEqual((p.scfg.model.weight_dtype, p.scfg.model.dtype), (jnp.float32, jnp.bfloat16))
    return p

  def test_fp32_compute_copies(self):
    """Each stage's gather of the masters (norm scales off their init: 0 and 1 are exact in bf16), leaf by leaf:
    the leaves MaxText reads in fp32 come out fp32 and equal to their masters, every other leaf the master rounded
    to bf16 -- under 'bf16' norm numerics (MaxText before 9a343b3d8) the scales too, as that MaxText rounds them."""
    f32, bf16 = jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)
    params = perturb_norms(self.masters, seed=7)  # every subtest's masters: its pipeline's init, the same values
    for numerics, gate in (("fp32", False), ("bf16", False), ("fp32", True), ("bf16", True)):
      with self.subTest(norm_numerics=numerics, float32_gate_logits=gate):
        p = self.pipeline(norm_numerics=numerics, float32_gate_logits=gate)
        n = collections.Counter()
        for ch in p.chunks:
          master = params[ch.stage][p.slot[ch.index]]
          copy = p.stages[ch.stage].gather(params[ch.stage])[p.slot[ch.index]]
          for (path, m), c in zip(jax.tree_util.tree_flatten_with_path(master)[0], jax.tree.leaves(copy), strict=True):
            where = f"chunk {ch.index} {jax.tree_util.keystr(path)}"
            kind = (
                "scale"
                if leaf_name(path) == "scale"
                else "router"
                if where.endswith("['routed_experts']['gate']['kernel']")
                else "other"
            )
            n[kind] += 1
            want = f32 if (kind, numerics) == ("scale", "fp32") or (kind, gate) == ("router", True) else bf16
            self.assertEqual((jnp.dtype(m.dtype), jnp.dtype(c.dtype)), (f32, want), where)
            np.testing.assert_array_equal(np.asarray(c), np.asarray(m).astype(want), err_msg=where)
            if kind == "scale" and want == bf16:
              self.assertFalse(np.array_equal(np.asarray(c, np.float32), np.asarray(m)), where)  # off init
        self.assertEqual((n["scale"], n["router"]), (14, 4))

  def test_reference_gathers_as_the_pipeline(self):
    """`ds_ep_test.reference`, the monolith the pipeline is held to, gathers every leaf in its `leaf_dtypes`
    compute dtype -- the norm scales and the routers' kernels in fp32 here -- so in bf16 it computes what the
    pipeline does.  Traced up to its embedding only."""
    p = self.pipeline(float32_gate_logits=True)
    params = self.masters  # p.init(key 0)'s (setUpClass)
    seen, gather = [], ds_ep._gather_leaf

    class Gathered(Exception):
      pass

    def record(x, s, c, d, *a, **k):
      seen.append(jnp.dtype(d))
      return gather(x, s, c, d, *a, **k)

    def stop(*a, **k):
      raise Gathered

    with mock.patch.object(ds_ep, "_gather_leaf", record), mock.patch.object(ds_ep, "embed", stop):
      with self.assertRaises(Gathered):
        reference(p, params, p.synthetic_batch(3))
    want = [d for ch in p.chunks for d in ds_ep.leaf_dtypes(p.scfg, ch, "compute")]
    self.assertEqual(seen, want)
    self.assertEqual(sum(d == jnp.float32 for d in want), 14 + 4)


# ------------------------------------------------------------ one chunk against the port
@testing.needs_devices(4)
class QwenLayerVsPort(unittest.TestCase):
  """One chunk's fixed programs -- `ChunkPrograms.fwd` / `bwd`, its layers in a 2 x 2 shard_map with the ring of
  experts over 'expert' -- against `maxtext.experimental.mpmd.jax.qwen35.model.decoder_layer` run on the whole batch,
  unsharded: the
  output, the input gradient and every weight gradient, each to 1e-4 in max-rel (to its largest magnitude) and in
  L2-rel.  fp32 on XLA's ops, every token on every expert, the norm scales off their init.  On every PR each mixer
  alone, at 4 experts on host-drawn weights (test_attention_layer, test_gdn_layer: compiles, not the experts' math,
  set their time); scheduled_only, the chunks of two and three layers at the family's 8 experts."""

  def check(self, layers, experts=None, host=False):
    """`experts`: the model's experts (top-k = E all the same), else qtiny's 8; `host`: host_stage_init's weights,
    else init's (a program to compile)."""
    scfg = qtiny_xla(layers=8)
    if experts is not None:
      scfg = dataclasses.replace(scfg, model=scfg.model.replace(num_experts=experts))
    scfg = all_experts(scfg)
    cfg = scfg.model
    ch, sp, cp = stage_chunk(scfg, layers)
    self.assertEqual(ch.kinds, tuple("attn" if is_attention(cfg, l) else "gdn" for l in layers))
    params = perturb_norms(host_stage_init(sp) if host else sp.init(jax.random.key(0)), seed=1)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 128, cfg.emb_dim)).astype(np.float32)
    dy = rng.standard_normal(x.shape).astype(np.float32)
    wc = sp.gather(params)[0]
    y, res = cp.fwd(wc, act(sp.mesh, x), jnp.int32(0))
    dx, gacc = cp.bwd(wc, act(sp.mesh, x), res, act(sp.mesh, dy), jnp.int32(0))
    pcfg = port_cfg(cfg)

    def port(wl, h):
      pos = jnp.broadcast_to(jnp.arange(h.shape[1], dtype=jnp.int32), h.shape[:2])
      for l, lid in enumerate(layers):
        h = qm.decoder_layer(
            port_layer(ds_ep.layer_weights(wl, l, ch.kinds)), h, pos, None, None, pcfg, is_attention(cfg, lid)
        )
      return h

    def port_vjp(wl, h, g):  # the output and its VJP at dy in one program (two, as jax.vjp of a jit, take longer)
      out, f = jax.vjp(port, wl, h)
      return (out, *f(g))

    want, dw_want, dx_want = jax.jit(port_vjp)(jax.tree.map(np.asarray, params[0]["layers"]), x, dy)
    self.assertEqual(set(gacc), {"layers"})
    errs = {"out": (max_rel(y, want), l2_rel(y, want)), "dx": (max_rel(dx, dx_want), l2_rel(dx, dx_want))}
    for (path, a), b in zip(
        jax.tree_util.tree_flatten_with_path(summed_gacc(gacc)["layers"])[0], jax.tree.leaves(dw_want), strict=True
    ):
      errs["dW" + jax.tree_util.keystr(path)] = (max_rel(a, b), l2_rel(a, b))
    worst = max(errs, key=lambda k: max(errs[k]))
    print(
        f'{ch.kinds}: out {errs["out"][0]:.2g}, dx {errs["dx"][0]:.2g}, worst {worst} {max(errs[worst]):.2g} '
        f"(max-rel, L2-rel)"
    )
    for k, (m, l2) in errs.items():
      self.assertLess(m, 1e-4, k)
      self.assertLess(l2, 1e-4, k)

  def test_attention_layer(self):
    """Layer 7, the second block's gated attention layer, alone: the every-PR check of the attention mixer against
    the port (with test_gdn_layer the cover of test_attention_first_chunk and test_gdn_attn_gdn_chunk)."""
    self.check((7,), experts=4, host=True)

  def test_gdn_layer(self):
    """Layer 8, a Gated DeltaNet layer, alone (two of its chunks of 64 tokens, so the state crosses between them):
    the every-PR check of the GDN mixer against the port (with test_attention_layer the cover of the chunk
    checks below)."""
    self.check((8,), experts=4, host=True)

  # PR-time cover: test_attention_layer and test_gdn_layer (each mixer alone)
  @pytest.mark.scheduled_only
  def test_gdn_attn_gdn_chunk(self):
    """Layers 2-4: a Gated DeltaNet layer, the block's attention layer, the next block's first GDN layer (22 s on
    CPU CI, three layers' programs and the port's)."""
    self.check((2, 3, 4))

  # PR-time cover: test_attention_layer and test_gdn_layer (each mixer alone)
  @pytest.mark.scheduled_only
  def test_attention_first_chunk(self):
    """Layers 7-8: a chunk that starts with the attention layer (the second block's), then a GDN layer -- both
    mixers across a block boundary in one chunk (20-22 s on CPU CI).  QwenAgainstPort.test_matches_qwen35_port
    extends it to the whole pipeline."""
    self.check((7, 8))


# ------------------------------------------------------------ the MoE half against the port
# Its MoE block's backward trips jaxlib 0.12.0.x's XLA:CPU heap corruption (testing.CPU_HEAP_BUG_JAXLIBS): the file's
# fast tests, 16 processes at once on 8 CPU devices, crashed in 14 of 16 runs with this class (in it each time), in 0
# of 56 without it (8 and 4 devices, 2026-11-25).  The workers earlier rounds lost in QwenPipelineXlaKernels and
# QwenRepeatScope had run this class first.
@testing.trips_cpu_heap_bug
@testing.needs_devices(4)
class QwenMoeVsPort(unittest.TestCase):
  """The MoE half of ds_ep's Qwen layer -- the ring of experts with Qwen's router, plus the sigmoid-gated shared
  expert -- against `maxtext.experimental.mpmd.jax.qwen35.moe.sparse_moe_block` at top-k < E (2 of 8): a one-layer
  Gated DeltaNet chunk
  whose out_proj kernel is zero, so its mixer adds exactly nothing and the layer is x + moe(post_attention_
  layernorm(x)), forward and backward, on a 2 x 2 mesh (ep 2), fp32 on XLA's ops.  The router logits are spread
  wide (std ~3) so that no token's k-th and (k+1)-th logits are near a tie (checked): both sides pick the same
  experts.  x is small, so the residual add rounds at the MoE output's scale, not x's.  fp32 router logits are
  checked in bf16, where the flag changes something."""

  def run_moe(self, **model):
    """-> (scfg, layer weights on the host, x, dy, y, dx, dW) of ds_ep's layer."""
    scfg = qtiny_xla(layers=4, random_routing=False)
    scfg = dataclasses.replace(scfg, random_routing=model.pop("random_routing", False), model=scfg.model.replace(**model))
    ch, sp, cp = stage_chunk(scfg, (0,))

    def edit(path, w):
      keys = [str(getattr(k, "key", k)) for k in path]
      if keys[-2:] == ["out_proj", "kernel"]:
        return jnp.zeros_like(w)
      return 10 * w if keys[-3:] == ["routed_experts", "gate", "kernel"] else w

    params = jax.tree_util.tree_map_with_path(edit, perturb_norms(sp.init(jax.random.key(0)), seed=1))
    rng = np.random.default_rng(3)
    x = (0.01 * rng.standard_normal((4, 128, scfg.model.emb_dim))).astype(scfg.model.dtype)
    dy = rng.standard_normal(x.shape).astype(scfg.model.dtype)
    wc = sp.gather(params)[0]
    y, res = cp.fwd(wc, act(sp.mesh, x), jnp.int32(5))
    dx, gacc = cp.bwd(wc, act(sp.mesh, x), res, act(sp.mesh, dy), jnp.int32(5))
    lw = ds_ep.layer_weights(jax.tree.map(np.asarray, params[0]["layers"]), 0, ch.kinds)
    dw = ds_ep.layer_weights(summed_gacc(gacc)["layers"], 0, ch.kinds)
    return scfg, lw, x, dy, np.asarray(y), np.asarray(dx), dw

  def assert_matches(self, scfg, lw, x, dy, y, dx, dw, moe, what, tol=1e-5):
    """ds_ep's layer (y, dx, dW) against x + moe(lw['mlp'], rms_norm(lw['post_attention_layernorm'], x)) and its
    VJP; the mixer's weights (but out_proj, whose gradient is its input's) and its input norm get none."""
    cfg = port_cfg(scfg.model)

    def port(mlp, post, x):
      return x + moe(mlp, q_layers.rms_norm(post, x, cfg))

    want, vjp = jax.vjp(jax.jit(port), lw["mlp"], lw["post_attention_layernorm"], x)
    d_mlp, d_post, d_x = vjp(dy)
    errs = {"moe": max_rel(y - x, np.asarray(want) - x), "dx": max_rel(dx, d_x)}
    self.assertLess(errs["moe"], tol, f"{what}: moe(x)")
    self.assertLess(errs["dx"], 10 * tol, f"{what}: dx")
    for (path, a), b in zip(
        jax.tree_util.tree_flatten_with_path({"mlp": dw["mlp"], "post": dw["post_attention_layernorm"]})[0],
        jax.tree.leaves({"mlp": d_mlp, "post": d_post}),
        strict=True,
    ):
      errs["dW" + jax.tree_util.keystr(path)] = max_rel(a, b)
      self.assertLess(errs["dW" + jax.tree_util.keystr(path)], 10 * tol, f"{what}: dW{jax.tree_util.keystr(path)}")
    zero = {**{k: v for k, v in dw["gdn"].items() if k != "out_proj"}, "input": dw["input_layernorm"]}
    for path, a in jax.tree_util.tree_flatten_with_path(zero)[0]:
      np.testing.assert_array_equal(a, 0, err_msg=f"{what}: dW{jax.tree_util.keystr(path)}")
    self.assertGreater(np.abs(dw["gdn"]["out_proj"]["kernel"]).max(), 0)
    worst = max((k for k in errs if k.startswith("dW")), key=errs.get)
    print(f'{what}: moe {errs["moe"]:.2g}, dx {errs["dx"]:.2g}, worst {worst} {errs[worst]:.2g} (max-rel)')

  def logit_gaps(self, scfg, lw, x):
    """The smallest gap between a token's k-th and (k+1)-th router logits (float64 on the host)."""
    cfg = scfg.model.replace(dtype=jnp.float32)
    hn = np.asarray(q_layers.rms_norm(lw["post_attention_layernorm"], x, cfg), np.float64).reshape(-1, cfg.emb_dim)
    logits = np.sort(hn @ np.asarray(lw["mlp"]["routed_experts"]["gate"]["kernel"], np.float64), axis=-1)
    k = cfg.num_experts_per_tok
    return float(np.min(logits[:, -k] - logits[:, -k - 1])), float(logits.std())

  def test_topk_matches_port(self):
    """Top-2 of 8 on the raw logits, softmax over the two in fp32, renormalised (norm_topk_prob, the yml's):
    the output to 1e-5 of the MoE's largest magnitude, the input and every MoE weight gradient (router
    included) to 1e-4."""
    scfg, lw, x, dy, y, dx, dw = self.run_moe()
    gap, std = self.logit_gaps(scfg, lw, x)
    self.assertGreater(gap, 1e-4, "a near-tie at the top-k boundary: choose another seed")
    print(f"top-2 of 8: smallest k / k+1 logit gap {gap:.2g} (logit std {std:.2g})")
    cfg = port_cfg(scfg.model)
    self.assert_matches(scfg, lw, x, dy, y, dx, dw, lambda m, h: q_moe.sparse_moe_block(m, h, cfg), "top-2")

  def test_norm_topk_prob_off(self):
    """norm_topk_prob=False matches the port too.  It is the setting that tells where the softmax goes: MaxText's
    (and the port's) softmax over the k selected logits already sums to one, so renormalising is the identity
    up to rounding and both sides give what they give with it on, to fp32 rounding -- where HF's form, a softmax
    over all E then top-k, would leave the selected weights summing to less than one: the port's output moves
    by more than 1e-2 under it, a thousand times the bound."""
    scfg, lw, x, dy, y, dx, dw = self.run_moe(norm_topk_prob=False)
    self.assertGreater(self.logit_gaps(scfg, lw, x)[0], 1e-4)
    pcfg = port_cfg(scfg.model)
    self.assert_matches(scfg, lw, x, dy, y, dx, dw, lambda m, h: q_moe.sparse_moe_block(m, h, pcfg), "norm_topk_prob off")
    *_, y_on, _, _ = self.run_moe(norm_topk_prob=True)
    self.assertLess(max_rel(y - x, y_on - x), 1e-6)
    hn = q_layers.rms_norm(lw["post_attention_layernorm"], x, pcfg)
    on, off = (
        jax.jit(lambda m, h, c=c: q_moe.sparse_moe_block(m, h, c))(lw["mlp"], hn)
        for c in (pcfg.replace(norm_topk_prob=True), pcfg)
    )
    self.assertLess(max_rel(off, on), 1e-6)
    # ... and the flag is read: the renormalisation re-rounds part of the fp32 top-k weights by an ulp or two, so
    # the outputs with it on and off differ in their last bits (25,327 of 131,072 measured); always or never
    # renormalising makes them bitwise equal.
    self.assertGreater(int(np.sum(np.asarray(y) != np.asarray(y_on))), 0, "norm_topk_prob has no effect")

    def hf_route(params, h, config):  # softmax over every expert, then top-k, not renormalised
      logits = h @ params["kernel"].astype(h.dtype)
      w, idx = jax.lax.top_k(jax.nn.softmax(logits.astype(jnp.float32), axis=-1), config.num_experts_per_tok)
      return w.astype(config.dtype), idx

    with mock.patch.object(q_moe, "route", hf_route):
      hf = jax.jit(lambda m, h: q_moe.sparse_moe_block(m, h, pcfg))(lw["mlp"], hn)
    self.assertGreater(max_rel(hf, off), 1e-2)

  def test_float32_gate_logits_in_bf16(self):
    """float32_gate_logits with fp32 weights and bf16 compute (MaxText's qwen3_5 takes it: GateLogit's fp32 logits
    from the stored kernel, top-k and the softmax over the k on them -- the port's `route`, which is MaxText
    ce608b918's qwen3_5 and qwen3.8 bit for bit in bf16, measured at the parity test's shape): ds_ep's layer
    against the port with the flag on is within the flag-off floor (the two EP shards' bf16 reduce of the output),
    and the router kernel's gradient agrees to 1e-4 -- both sides take it through an fp32 matmul, where the
    flag-off copies agree to bf16's ~3e-3; against the port with the flag off the output is a routing flip off."""
    f64 = lambda a: np.asarray(a, np.float64)
    runs = {f32: self.run_moe(dtype=jnp.bfloat16, float32_gate_logits=f32) for f32 in (True, False)}
    scfg, lw, x, dy = runs[True][:4]
    gate = lambda t: t["routed_experts"]["gate"]["kernel"]
    np.testing.assert_array_equal(gate(lw["mlp"]), gate(runs[False][1]["mlp"]))  # one model, two flags
    port = {}
    for f32 in (True, False):
      cfg = port_cfg(scfg.model).replace(float32_gate_logits=f32)

      def layer(mlp, post, h, cfg=cfg):
        return h + q_moe.sparse_moe_block(mlp, q_layers.rms_norm(post, h, cfg), cfg)

      want, vjp = jax.vjp(jax.jit(layer), lw["mlp"], lw["post_attention_layernorm"], x)
      port[f32] = (f64(want), f64(gate(vjp(dy)[0])))
    moe = lambda y, f32: max_rel(f64(y) - f64(x), port[f32][0] - f64(x))
    on, off, cross = moe(runs[True][4], True), moe(runs[False][4], False), moe(runs[True][4], False)
    g_on, g_off = (l2_rel(gate(runs[f32][6]["mlp"]), port[f32][1]) for f32 in (True, False))
    print(
        f"float32_gate_logits, bf16: moe(x) {on:.3g} (flag off: {off:.3g}; on against the port off: {cross:.3g}), "
        f"router gradient {g_on:.3g} (flag off: {g_off:.3g})"
    )
    self.assertLess(on, 2 * off + 1e-3)
    self.assertGreater(cross, 10 * on)
    self.assertLess(g_on, 1e-4)
    self.assertGreater(g_off, 10 * g_on)

  def test_random_routing_takes_the_raw_logits(self):
    """--routing random under a Qwen model: each token's k experts drawn uniformly with replacement from the
    layer's key (`_layer_key`, over its EP group's tokens) and weighted by their RAW router logits, as MaxText's
    random_routing returns before any softmax -- against the port's experts (qwen35 `_ops.routed_experts`) given
    those ids and weights, plus its gated shared expert."""
    scfg, lw, x, dy, y, dx, dw = self.run_moe(random_routing=True)
    cfg = port_cfg(scfg.model)
    K, E, S = cfg.num_experts_per_tok, cfg.num_experts, x.shape[1]
    rows = scfg.ep * x.shape[0] // (scfg.fsdp * scfg.ep)  # an EP group's rows: it gathers them over 'expert'
    idx = jax.random.randint(ds_ep._layer_key(0, 5), (rows * S * K,), 0, E, dtype=jnp.int32).reshape(rows, S, K)

    def moe(mlp, h):
      out = []
      for g in range(scfg.fsdp):  # every group draws the same ids
        hg = h[g * rows : (g + 1) * rows]
        logits = jnp.einsum("bsd,de->bse", hg, mlp["routed_experts"]["gate"]["kernel"])
        routed = q_ops.routed_experts(mlp["routed_experts"], hg, jnp.take_along_axis(logits, idx, -1), idx, cfg)
        gate = q_ops.dense(mlp["shared_expert_gate"], hg, cfg)
        out.append(routed + jax.nn.sigmoid(gate) * q_ops.mlp(mlp["shared_expert"], hg, cfg))
      return jnp.concatenate(out)

    self.assert_matches(scfg, lw, x, dy, y, dx, dw, moe, "random routing")


# ------------------------------------------------------------ the pipeline against the monolith
@testing.needs_devices(4)
class QwenPipelineXlaKernels(unittest.TestCase):
  """The whole pipeline of Qwen3.5-family chunks against `ds_ep_test.reference`, the monolith (one shard_map
  running every layer for every microbatch on one stage mesh, AD's accumulation, lax collectives), on XLA's ops:
  `ragged_dot` experts, the argsort dispatch.  The monolith's layers are
  ds_ep's own, so this holds the pipeline's machinery for chunks of either mixer -- a subtree a layer, the
  plans, the folded gathers and reduce-scatters, the boundary copies, the donated accumulation -- and the layer
  math is QwenLayerVsPort's and QwenAgainstPort's.  fp32 (`against_monolith`): loss 1e-5, every gradient leaf and
  the sum of squares 1e-4, the decay leaves 5e-4."""

  @staticmethod
  def pipeline(overlap, mb, layers=4, vv=2, **kw):
    return dsp.Pipeline(
        qtiny_xla(layers=layers, **testing.stage_axes()),
        n_stages=2,
        chunks_per_stage=vv,
        n_micro=mb,
        global_batch=4 * mb,
        seq=256,
        overlap=overlap,
        **kw,
    )

  def check(self, overlap, mb, layers=4, vv=2, memo=None, **kw):
    p = self.pipeline(overlap, mb, layers, vv, **kw)
    against_monolith(self, p, overlap, memo=memo)
    return p

  # test_matches_reference's and test_overlap_matches_reference's weights and monolith (`against_monolith`'s memo):
  # one model, chunks and batch under two plans, on one CI worker (xdist_group), the monolith compiled and run once.
  CIRCULAR = {}

  # PR-time cover: test_one_microbatch_plan (this class's plans, nothing compiled), QwenLayerVsPort.test_attention_layer
  # and test_gdn_layer (the family's layers) and ds_ep_test.PipelineXlaKernels.test_matches_reference (a pipeline on
  # XLA's kernels)
  @pytest.mark.xdist_group(name="QwenPipelineXlaKernels.CIRCULAR")
  @pytest.mark.scheduled_only
  def test_matches_reference(self):
    """Without the fusion plan: four one-layer chunks, three Gated DeltaNet and the attention one."""
    p = self.check(overlap=False, mb=2, memo=self.CIRCULAR)
    self.assertEqual([ch.kinds for ch in p.chunks], [("gdn",), ("gdn",), ("gdn",), ("attn",)])

  # PR-time cover: test_one_microbatch_plan (this class's plans, nothing compiled), QwenLayerVsPort.test_attention_layer
  # and test_gdn_layer (the family's layers) and ds_ep_test.PipelineXlaKernels.test_matches_reference (a pipeline on
  # XLA's kernels)
  @pytest.mark.xdist_group(name="QwenPipelineXlaKernels.CIRCULAR")
  @pytest.mark.scheduled_only
  def test_overlap_matches_reference(self):
    """With the fusion plan (the default breadth order, weights per visit): gathers folded into forwards and
    backwards, reduce-scatters into backwards."""
    p = self.check(overlap=True, mb=2, memo=self.CIRCULAR)
    self.assertTrue(p.pf and p.rs_at)
    self.assertEqual((p.schedule_name, p.fsdp_scope), ("breadth", "repeat"))

  # PR-time cover: ds_ep_test.Schedules.test_one_microbatch_plan and ScheduleChoice.test_interleaved_plans_valid (V
  # placement's plans) and QwenLayerVsPort.test_attention_layer and test_gdn_layer (the family's layers)
  @pytest.mark.scheduled_only
  def test_v_placement(self):
    """V placement's default, breadth with weights per visit: stage 0 holds the first chunk and the head's."""
    p = self.check(overlap=True, mb=2, placement="v")
    self.assertEqual((p.placement, p.schedule_name, p.fsdp_scope, p.place), ("v", "breadth", "repeat", [0, 1, 1, 0]))

  @pytest.mark.scheduled_only
  def test_dualpipev(self):
    """DualPipeV, its pairs on every stage (A3&B0: the fused last chunk's program, the attention layer and the head,
    beside chunk 0's Gated DeltaNet backward; F1&B2 and F2&B1), weights a step, random routing: against the monolith,
    with the fusion plan and without (one model, batch and monolith: `against_monolith`'s memo)."""
    memo = {}
    for overlap in (True, False):
      with self.subTest(overlap=overlap):
        p = self.check(overlap=overlap, mb=4, memo=memo, schedule="dualpipev", placement="v")
        self.assertEqual((p.place, p.fsdp_scope, len(p.fuse)), ([0, 1, 1, 0], "step", 5))

  @pytest.mark.scheduled_only
  def test_one_microbatch(self):
    """--mb 1: the update gathers chunk 2 too (no op of an earlier visit to gather it in), which its visit then
    releases -- against the monolith.  scheduled_only (35 s on CPU CI, the pipeline's programs and the monolith's):
    test_one_microbatch_plan, the same plan with nothing compiled, is its PR-time cover."""
    p = self.check(overlap=True, mb=1)
    self.assertEqual((p.fsdp_scope, p.pf_fallback, p.gather_slots), ("repeat", [2], [(0, 1), (0,)]))

  def test_one_microbatch_plan(self):
    """test_one_microbatch's plan, nothing compiled: at --mb 1 the update gathers chunk 2 too (no op of an earlier
    visit to gather it in), and the plan holds (`check_repeat_plan`: each op finds its chunk's weights whole, which
    go after their visit).  The every-PR check of the plan test_one_microbatch (scheduled_only) runs against the
    monolith."""
    p = self.pipeline(overlap=True, mb=1)
    self.assertEqual((p.fsdp_scope, p.pf_fallback, p.gather_slots), ("repeat", [2], [(0, 1), (0,)]))
    check_repeat_plan(self, p)

  @testing.slow
  def test_empty_end_chunks(self):
    """A layer split's 0 at an end: chunk 0 the embedding alone, the last chunk the head alone -- a stage of its own
    for a head that would otherwise make its stage the pipeline's slowest (Qwen3.8's 248320-word head on a GB200) --
    without and with the fusion plan, and under batch split, where an empty chunk runs the plain path (no layer to
    split: ChunkPrograms.split off): the monolith's numbers, and the loss bit for bit the all-layers split's on the
    same weights (`same_loss_as_all_layers`).  A 0 inside the split is refused."""
    for overlap in (False, True):
      with self.subTest(overlap=overlap):
        p = self.check(overlap=overlap, mb=2, vv=3, layer_split=(0, 1, 1, 1, 1, 0))
        self.assertEqual([ch.layers for ch in p.chunks], [(), (0,), (1,), (2,), (3,), ()])
        trees = p.chunk_trees(p.init(jax.random.key(1))[0])
        self.assertEqual((sorted(trees[0]), sorted(trees[-1])), (["token_embedder"], ["decoder_norm", "logits_dense"]))
        self.same_loss_as_all_layers(p)
    with self.subTest("batch split"):
      p = dsp.Pipeline(
          qtiny_xla(layers=4, batch_split=True, **testing.stage_axes()),
          n_stages=2,
          chunks_per_stage=3,
          n_micro=2,
          global_batch=16,
          seq=256,
          layer_split=(0, 1, 1, 1, 1, 0),
      )
      self.assertTrue(p.progs[0].empty and p.progs[-1].empty and not p.progs[1].empty)
      self.assertEqual([pr.split for pr in p.progs], [False, True, True, True, True, False])
      against_monolith(self, p, True)
      self.same_loss_as_all_layers(p)
    for bad in ((1, 1, 0, 1, 1, 0), (0, 2, 0, 1, 1, 0), (0, 1, 1, 1, 2, -1)):
      with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "the last may hold none"):
        dsp.Pipeline(
            qtiny_xla(layers=4, **testing.stage_axes()),
            n_stages=2,
            chunks_per_stage=3,
            n_micro=2,
            global_batch=8,
            seq=256,
            layer_split=bad,
        )

  def same_loss_as_all_layers(self, p):
    """p's loss as `against_monolith` takes it -- init(key 1), synthetic_batch(3), p's loop (the fusion plan's if
    p.overlap) -- bit for bit that of the same weights split a layer a chunk, (1, 1, 1, 1) at V = 2 (`rechunk`: the
    embedding moves into layer 0's chunk, the head into layer 3's).  The loss alone: the gradients agree to rounding
    only.  Over six inits on jax 0.11.1 and 0.12, YNNPACK's fusions on and off, every loss was bit for bit but two
    batch-split ones on 0.12 with them off (1 and 2 ulps; not this init's)."""
    q = dsp.Pipeline(
        p.scfg,
        n_stages=p.S,
        chunks_per_stage=2,
        n_micro=p.M,
        global_batch=p.gbs,
        seq=p.seq,
        overlap=p.overlap,
        layer_split=(1, 1, 1, 1),
    )
    params = p.init(jax.random.key(1))[0]
    losses = []
    for r, w in ((p, params), (q, q.params_from_chunks(rechunk(p, host_trees(p.chunk_trees(params)), q)))):
      batch = r.synthetic_batch(3)
      lacc = (
          r.loss_and_grads_overlap(w, [st.gather_first(x) for st, x in zip(r.stages, w)], batch)[2]
          if r.overlap
          else r.loss_and_grads(w, batch)[1]
      )
      losses.append(float(jnp.sum(lacc)))
    self.assertEqual(losses[0], losses[1], "the all-layers split (1, 1, 1, 1) on the same weights")

  @testing.slow
  def test_cut_inside_a_block(self):
    """Two chunks cut inside the 4-layer block, with and without the fusion plan: (1, 3) -- the head's chunk holds
    two GDN layers and the attention one, its 'layers' tree three one-layer subtrees, '00' and '01' with 'gdn' and
    '02' with 'attn' -- and (3, 1)."""
    for split, kinds in (((1, 3), [("gdn",), ("gdn", "gdn", "attn")]), ((3, 1), [("gdn",) * 3, ("attn",)])):
      for overlap in (False, True):
        with self.subTest(split=split, overlap=overlap):
          p = self.check(overlap=overlap, mb=2, vv=1, layer_split=split)
          self.assertEqual([ch.kinds for ch in p.chunks], kinds)

  @testing.slow
  def test_collective_and_typing_modes(self):
    """Qwen chunks through the pipeline's other program variants: typed stage programs (shard_mode explicit),
    per-microbatch reduce-scatters, collective-permute EP collectives, gathers and reduce-scatters one mesh axis
    at a time, folded gathers pinned by a SPEC of Qwen leaf names, the recomputing fused last chunk, and ep 1 (the
    argsort dispatch with no ring) at as many devices a stage: fsdp 4 x ep 1 (fsdp 2 x ep 1 on 4 devices)."""
    axes = testing.stage_axes()
    cases = [
        ("explicit", dict(shard_mode="explicit"), {}),
        ("microbatch", dict(grad_reduce="microbatch"), {}),
        ("ppermute", dict(ep_collectives="ppermute"), {}),
        ("each", dict(gather_axes="each", rs_axes="each", fsdp_collectives="xla"), {}),
        (
            "pins",
            dict(fsdp_collectives="xla"),
            dict(prefetch_pin="hn=00.mlp.routed_experts.wi_0,00.mlp.routed_experts.wo;xs=00.gdn.out_proj"),
        ),
        ("remat_last", dict(remat_fused_last=True), {}),
        ("ep1", dict(fsdp=axes["fsdp"] * axes["ep"], ep=1, fsdp_collectives="xla"), {}),
    ]
    for what, scfg_kw, kw in cases:
      with self.subTest(what):
        p = dsp.Pipeline(
            qtiny_xla(layers=4, **{**axes, **scfg_kw}),
            n_stages=2,
            chunks_per_stage=2,
            n_micro=2,
            global_batch=8,
            seq=256,
            **kw,
        )
        if what == "pins":
          self.assertTrue(p.pins)
        against_monolith(self, p, True)

  @testing.slow
  def test_layer_splits_of_two_blocks(self):
    """8 layers in four chunks cut inside the blocks -- (3, 1, 3, 1): a GDN run and an attention layer per stage;
    (1, 3, 3, 1): chunks spanning a block boundary -- circular and V, with and without the fusion plan."""
    for split, placement in (((3, 1, 3, 1), "circular"), ((1, 3, 3, 1), "circular"), ((1, 3, 3, 1), "v")):
      for overlap in (False, True):
        with self.subTest(split=split, placement=placement, overlap=overlap):
          p = self.check(overlap=overlap, mb=2, layers=8, layer_split=split, placement=placement)
          self.assertEqual([len(ch.layers) for ch in p.chunks], list(split))


# ------------------------------------------------------------------ batch split
@testing.needs_devices(4)
class QwenBatchSplit(unittest.TestCase):
  """--batch-split on Qwen3.5-family chunks (StageConfig.batch_split): each device's rows of a microbatch run as
  two halves through a chunk's layers in Lineage's phases (ds_ep.split_layers), with the layer's mixer -- Gated
  DeltaNet or gated attention, `qwen_mixer_part` -- where DeepSeek's attention runs, so one half's EP all-gather or
  reduce-scatter has the other half's mixer or experts beside it; a backward is the VJP of the whole split chunk.
  fp32 on XLA's ops, at `against_monolith`'s bounds.  Top-k routing routes a token alike in either half, so
  there the split step is the unsplit step's to rounding; random routing draws each half's experts with a key of
  its own, which `reference` follows."""

  def check(self, overlap=True, unsplit_reference=False, layers=4, vv=2, mb=2, memo=None, **kw):
    pkw = {k: kw.pop(k) for k in ("schedule", "placement", "layer_split", "pair_stages") if k in kw}
    axes = {**testing.stage_axes(), **{k: kw.pop(k) for k in ("fsdp", "ep") if k in kw}}
    if max(axes.values()) > 2:  # the collective-permute FSDP collectives take fsdp, ep in (1, 2)
      kw.setdefault("fsdp_collectives", "xla")
    scfg = qtiny_xla(layers=layers, batch_split=True, **axes, **kw)
    # 8 rows a microbatch: over fsdp 2 x ep 2 (or 1 x 4) 2 rows a device, a row a half; over fsdp 1 x ep 2 4, two a half
    p = dsp.Pipeline(
        scfg, n_stages=2, chunks_per_stage=vv, n_micro=mb, global_batch=8 * mb, seq=256, overlap=overlap, **pkw
    )
    ref = None
    if unsplit_reference:
      ref = types.SimpleNamespace(
          **{k: getattr(p, k) for k in ("meshes", "chunks", "slot", "gbs", "seq", "M")},
          scfg=dataclasses.replace(scfg, batch_split=False),
      )
    against_monolith(self, p, overlap, reference_of=ref, memo=memo)
    return p

  @pytest.mark.scheduled_only
  def test_matches_unsplit_reference(self):
    """Top-k routing, one-layer chunks (three Gated DeltaNet, then the attention one), the default plan (breadth,
    weights per visit): the split step is the unsplit monolith's to rounding.  scheduled_only (97 s on CPU CI, the
    split pipeline's programs and the monolith's): test_phases, the split programs of either mixer traced, is its
    PR-time cover."""
    p = self.check(random_routing=False, unsplit_reference=True)
    self.assertEqual([ch.kinds for ch in p.chunks], [("gdn",), ("gdn",), ("gdn",), ("attn",)])
    self.assertEqual((p.schedule_name, p.fsdp_scope), ("breadth", "repeat"))

  @pytest.mark.scheduled_only
  def test_random_routing(self):
    """Random routing, each half's experts drawn with a key of its own: two chunks cut inside the block (1 + 3:
    the head's chunk holds two GDN layers and the attention one, so mb0's mixer of layer l + 1 runs beside mb1's
    combine of layer l for either mixer), with and without the fusion plan: one model, batch and monolith
    (`against_monolith`'s memo).  PR-time cover: test_phases."""
    memo = {}
    for overlap in (True, False):
      with self.subTest(overlap=overlap):
        p = self.check(overlap=overlap, vv=1, layer_split=(1, 3), memo=memo)
        self.assertEqual([ch.kinds for ch in p.chunks], [("gdn",), ("gdn", "gdn", "attn")])

  @testing.slow
  def test_interleaved_pairs(self):
    """Interleaved 1F1B with its steady state's F&B pairs (each one program of two batch-split chunks' parts) and
    the split step: the same numbers as the monolith's."""
    p = self.check(mb=4, schedule="interleaved", pair_stages="all")
    self.assertTrue(p.fuse)
    self.assertTrue(p.schedule_name.startswith("interleaved"))

  @pytest.mark.scheduled_only
  def test_dualpipev(self):
    """DeepSeek's DualPipeV on V placement (its F&B pairs, each one program of two batch-split chunks' parts -- A3&B0
    the fused last chunk's beside chunk 0's backward) and the split step, random routing: the same numbers as the
    monolith's."""
    p = self.check(mb=4, schedule="dualpipev", placement="v")
    self.assertIn((3, 0), {(p.order[j][0], p.order[j + 1][0]) for j in p.fuse})
    self.assertTrue(p.schedule_name.startswith("dualpipev"))

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4")
  @pytest.mark.scheduled_only
  def test_dualpipev_unsplit_reference(self):
    """DualPipeV under top-k routing on fsdp 1 x ep 4 stages, one-layer chunks (three Gated DeltaNet, then the
    attention one, the head's), its pairs on every stage: the split step is the unsplit monolith's to rounding."""
    p = self.check(mb=4, schedule="dualpipev", placement="v", random_routing=False, unsplit_reference=True, fsdp=1, ep=4)
    self.assertEqual([ch.kinds for ch in p.chunks], [("gdn",), ("gdn",), ("gdn",), ("attn",)])
    self.assertEqual(len(p.fuse), 5)

  def test_phases(self):
    """A split forward closes four phases a layer with an optimization barrier each, for either mixer, and names
    each half's EP collectives; a backward reads x and, in chunk 0, the embedding only.  Nothing compiled: the
    every-PR check of the split programs that the scheduled_only tests run against the monolith --
    test_matches_unsplit_reference (top-k routing, the unsplit one) and test_random_routing."""
    p = pipe(qtiny_xla(layers=8, batch_split=True, **testing.stage_axes()), n_micro=2, global_batch=16, fsdp_scope="step")
    self.assertEqual([ch.kinds for ch in p.chunks[:2]], [("gdn", "gdn"), ("gdn", "attn")])
    self.assertEqual([pr.n_res for pr in p.progs], [1, 0, 0, 0])
    op = next(o for o in p.ops() if (o.c, o.kind) == (1, "F"))
    self.assertEqual(_count_eqns(_program_jaxpr(p, op), "optimization_barrier"), 4 * 2)
    text = p.progs[1].program(op.desc).trace(*p._desc_avals(1, op.desc)).lower().as_text(debug_info=True)
    for scope in ("ep_all_gather/mb0", "ep_all_gather/mb1", "ep_reduce_scatter/mb0", "ep_reduce_scatter/mb1"):
      self.assertIn(scope, text)


def four_phase_split_layers(ws, xa, xb, keys, scfg, stacked=None):
  """ds_ep.split_layers' phases without context parallelism as a loop of four phases a layer, the form it had before
  its segment zipper (BatchSplitZipper holds the zipper's programs to this one's at cp 1).  A frozen copy, test-only:
  a deliberate change of split_layers' cp 1 phases moves it along."""
  bar = jax.lax.optimization_barrier
  half = lambda i: contextlib.nullcontext() if i == 0 else ds_ep._untied()  # noqa: E731
  acc = scfg.split_dw == "acc"

  def attn(i, w, x):
    with half(i):
      h, hn = ds_ep.attention_part(w, x, scfg)
      return h, hn, ds_ep.moe_scores(ds_ep.routed_tree(w, scfg), hn, scfg)

  def dispatch(i, hn, scores):
    return ds_ep.moe_dispatch(hn, scores, scfg, f"mb{i}")

  def experts(i, l, xg, sg, key, hn, passed=None):
    w = ws[l]
    st = None if stacked is None else (stacked, l)
    with half(i):
      wr = ds_ep.routed_tree(w, scfg)
      d0 = ds_ep._dw0_for(l)
      own = d0 is not None and any(jnp.dtype(d0[k].dtype) != jnp.dtype(wr[k].dtype) for k in d0)
      wm = {**wr, **passed} if passed and not own else wr
      if acc and i == 0:
        routed, out = ds_ep.moe_experts(wm, xg, sg, key, scfg, pass_weights=True, stacked=st, dw0=d0 if own else None)
      else:
        start = passed if own and acc and passed else (d0 if i == 1 else None)
        routed, out = ds_ep.moe_experts(wm, xg, sg, key, scfg, stacked=st, dw0=start), {}
      return (routed, ds_ep.shared_part(w, hn, scfg)), out

  def combine(i, y):
    return ds_ep.moe_combine(y, scfg, f"mb{i}")

  n = len(ws)
  if not n:
    return xa, xb
  ha, hna, sa = attn(0, ws[0], xa)
  for l in range(n):
    w, (ka, kb) = ws[l], keys[l]
    (ga, gsa), (hb, hnb, sb) = bar((dispatch(0, hna, sa), attn(1, w, xb)))
    ea_sha, passed = experts(0, l, ga, gsa, ka, hna)
    (ea, sha), (gb, gsb) = bar((ea_sha, dispatch(1, hnb, sb)))
    ca, (eb, shb) = bar((combine(0, ea), experts(1, l, gb, gsb, kb, hnb, passed)[0]))
    xa = (ca + sha) + ha
    if l + 1 < n:
      (ha, hna, sa), cb = bar((attn(0, ws[l + 1], xa), combine(1, eb)))
    else:
      cb = bar(combine(1, eb))
    xb = (cb + shb) + hb
  return xa, xb


@testing.needs_devices(4)
class BatchSplitZipper(unittest.TestCase):
  """ds_ep.split_layers runs the batch split's phases as a zipper of segments (mb1 one segment behind mb0, one
  barrier a slot); without context parallelism a layer's segments are the four phases, and the zipper traces them op
  for op as the four-phase loop did (`four_phase_split_layers`): every dispatched program's jaxpr the same, under
  either mixer and the DeepSeek-V3 layers, with prefetch pins, split_dw 'sum', a rematerialized fused last chunk and
  the FSDP flags --fsdp-pieces time, --fsdp-tie gap, --embed-bwd storage, --head-gather wait and --rs-end all.
  Nothing compiles."""

  CASES = {
      "two-layer chunks, both mixers": lambda: pipe(
          qtiny_xla(layers=8, batch_split=True), n_micro=2, global_batch=16, fsdp_scope="step"
      ),
      "split_dw sum, fused last chunk rematerialized": lambda: pipe(
          qtiny_xla(layers=8, batch_split=True, remat_fused_last=True, split_dw="sum"),
          n_micro=2,
          global_batch=16,
      ),
      "prefetch pins": lambda: pipe(
          qtiny_xla(layers=8, batch_split=True, fsdp_collectives="xla"),
          n_micro=2,
          global_batch=16,
          prefetch_pin="hn=00.mlp.routed_experts.wi_0,00.mlp.routed_experts.wo",
      ),
      "FSDP flags": lambda: time_pipe(
          qtiny_xla(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", iota_embed=False, batch_split=True),
          fsdp_tie="gap",
          embed_bwd="storage",
          head_gather="wait",
          rs_end="all",
          n_micro=4,
          global_batch=32,
          schedule="breadth",
          fsdp_scope="repeat",
      ),
      "DeepSeek-V3 layers, prefetch pins": lambda: pipe(
          tiny_xla(fsdp_collectives="xla", batch_split=True, batch_split_impl="native"),
          n_micro=2,
          global_batch=16,
          fsdp_scope="step",
          prefetch_pin="hn=moe.wi_0;xs=moe.wo",
      ),
  }

  @staticmethod
  def jaxprs(p):
    out = {}
    for key in dict.fromkeys(p.dispatched()):
      f = p.progs[key[0]].program(key[1])
      out[f"{f.__name__} (chunk {key[0]})"] = str(f.trace(*p._desc_avals(*key)).jaxpr)
    return out

  @testing.slow
  def test_cp1_programs_are_the_four_phase_order(self):
    for case, build in self.CASES.items():
      with self.subTest(case):
        with mock.patch.object(ds_ep, "split_layers", four_phase_split_layers):
          want = self.jaxprs(build())
        got = self.jaxprs(build())
        self.assertEqual(set(got), set(want))
        self.assertGreater(sum("optimization_barrier" in t for t in got.values()), 0)
        for name in want:
          self.assertEqual(got[name], want[name], name)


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


# ------------------------------------------------------------ the pipeline against the port
@testing.needs_devices(4)
class QwenAgainstPort(unittest.TestCase):
  """The whole pipeline against `maxtext.experimental.mpmd.jax.qwen35` -- the MaxText-parity port, which shares none
  of the pipeline's
  hot path: MaxText's sparse_matmul experts (`ragged_dot`) instead of the ring of experts, the reference
  attention instead of tokamax splash, a gather embedding, one device, no shard_map, no pipeline -- for the loss
  and every gradient.  fp32 on XLA's ops, every token on every expert, the norm scales off their init.  The port's
  blocks unrolled (`scan_layers=False`): XLA:CPU runs the backward of its scan over them, the GDN layers' own scans
  inside, six times slower (97 s against 17 s for test_matches_qwen35_port's 8 rows on one core) -- the same model,
  its loss bit for bit the scanned port's and every gradient leaf within 1e-5 of it in fp32 (qwen35_model_test holds
  the two to each other)."""

  @pytest.mark.scheduled_only
  def test_matches_qwen35_port(self):
    """Two chunks cut inside the block (1, 3), two microbatches: loss to 1e-5, every gradient leaf to 1e-4
    (L2-rel; A_log and dt_bias, `leaf_bound`, to 5e-4), whole-model cosine 0.999999.  scheduled_only (over a
    minute on one CPU core, the pipeline's programs and the port's): QwenLayerVsPort.test_attention_layer and
    test_gdn_layer, a chunk's programs against the port's layers, and test_port_runs_the_pipelines_gdn are its PR-time
    cover."""
    self.check(layers=4, chunks_per_stage=1, layer_split=(1, 3))

  @pytest.mark.scheduled_only
  def test_two_blocks(self):
    """Two blocks in four chunks cut inside them, (3, 1, 3, 1) -- the port's two stacked blocks (run unrolled, as
    the class says), its second block's layers at global ids 4-7 -- to the same bounds.  PR-time cover: as
    test_matches_qwen35_port's."""
    self.check(layers=8, chunks_per_stage=2, layer_split=(3, 1, 3, 1))

  def test_port_runs_the_pipelines_gdn(self):
    """The port runs the Gated DeltaNet the pipeline runs: `port_loss_and_grads` passes all-one segment ids
    (`port_batch`) and `port_cfg` keeps them out of the GDN, whose pipeline counterpart takes none
    (`ds_ep.qwen_mixer_part`) -- the plain conv and delta rule, not the packed ones (`segmented_causal_conv`,
    `_segment_masks`), a program of other roundings.  Traced only: with QwenLayerVsPort.test_attention_layer and
    test_gdn_layer, the every-PR cover of test_matches_qwen35_port (scheduled_only), the whole pipeline against the
    port."""
    cfg = port_cfg(qtiny_xla().model)
    tokens = np.zeros((2, cfg.max_target_length), np.int32)
    traced = collections.Counter()

    def spy(name):
      real = getattr(q_gdn, name)

      def counted(*a, **k):
        traced[name] += 1
        return real(*a, **k)

      return mock.patch.object(q_gdn, name, counted)

    with spy("causal_depthwise_conv"), spy("segmented_causal_conv"), spy("_segment_masks"):
      jax.eval_shape(lambda pr, b: qt.compute_loss(pr, b, cfg)[0], qm.param_avals(cfg), port_batch(tokens, tokens))
    self.assertGreater(traced["causal_depthwise_conv"], 0, traced)
    self.assertEqual((traced["segmented_causal_conv"], traced["_segment_masks"]), (0, 0), traced)

  def check(self, layers, **kw):
    scfg = all_experts(qtiny_xla(layers=layers, **testing.stage_axes()))
    p = dsp.Pipeline(scfg, n_stages=2, n_micro=2, global_batch=8, seq=256, **kw)
    params = perturb_norms(init_params(p, jax.random.key(0)), seed=7)
    wc0 = [st.gather_first(w) for st, w in zip(p.stages, params)]
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, scfg.model.vocab_size, size=(p.gbs, p.seq), dtype=np.int32)
    targets = np.roll(tokens, -1, axis=1)
    grads, _, lacc = p.loss_and_grads_overlap(params, wc0, p.put_batch(tokens, targets))
    loss = float(jnp.sum(lacc))
    host = lambda trees: [jax.tree.map(np.asarray, t) for t in trees]
    cfg = port_cfg(scfg.model).replace(scan_layers=False)  # the blocks unrolled (the class docstring)
    ref_loss, ref = port_loss_and_grads(cfg, port_tree(p, host(p.chunk_trees(params))), tokens, targets)
    got = port_tree(p, host(p.chunk_trees(grads)))
    self.assertEqual(jax.tree.structure(got), jax.tree.structure(qm.param_avals(cfg)))
    rows, cos, ratio = tree_errors(got, ref)
    rest = [r for r in rows if not r[1].endswith(DECAY_LEAVES)]
    print(
        f"port: loss {loss:.7f} ref {ref_loss:.7f} cosine {cos:.10f} norm ratio {ratio:.7f} worst leaf "
        f"{rows[0][0]:.3g} at {rows[0][1]}, of the rest {rest[0][0]:.3g} at {rest[0][1]}"
    )
    self.assertLess(abs(loss - ref_loss) / abs(ref_loss), 1e-5)
    for e, path in rows:
      self.assertLess(e, leaf_bound(path), path)
    self.assertGreater(cos, 0.999999)


# ------------------------------------------------------------ context parallelism, unsplit
def check_against_whole_sequences(
    t, cp, fsdp, ep, cp_attn, gbs=8, batch_split=False, layer_split=(2, 2, 2, 2), stage=None, **plan
):
  """The pipeline of Qwen3.5-family chunks under --cp (`cp_attn`; with `batch_split` each device's rows as two
  halves, a row each; `stage` StageConfig fields of its own, e.g. its shard mode) at R = 2 rows a device, `plan` its
  schedule's keywords, against the UNSPLIT pipeline at cp 1 on the whole sequences (the StageConfig defaults): the same
  tokens and weights (init_by_chunk), top-k routing (random routing draws over the EP group's tokens, which context
  parallelism lays out otherwise), fp32 without MaxText.  V = 2 chunks a stage of the layers cut `layer_split` ((2, 2,
  2, 2): two stages of [GDN, GDN] and [GDN, attention] chunks; (2, 2): one stage).  The loss within 1e-5 and every
  gradient leaf within 1e-4, max |a - b| / max |b| (cp_test's metric; L2-rel printed beside it) -> the CP pipeline."""
  per_stage = fsdp * ep
  scfg = qcp_xla(
      layers=sum(layer_split),
      fsdp=fsdp,
      ep=ep,
      random_routing=False,
      fsdp_collectives="xla" if max(fsdp, ep) > 2 else "ppermute",
      cp_attn=cp_attn,
  )
  mk = lambda s, c, m, **kw: dsp.Pipeline(
      s,
      n_stages=len(layer_split) // 2,
      chunks_per_stage=2,
      n_micro=m,
      global_batch=gbs,
      seq=CP_SEQ,
      layer_split=layer_split,
      cp=c,
      init_by_chunk=True,
      **kw,
  )
  # R = 2 rows a device; whole sequences, unsplit
  p = mk(dataclasses.replace(scfg, batch_split=batch_split, **(stage or {})), cp, gbs * cp // (per_stage * 2), **plan)
  q = mk(scfg, 1, gbs // per_stage)
  got = (p.rows // per_stage, p.row_len, p.scfg.cp_attn, p.scfg.batch_split)
  t.assertEqual(got, (2, CP_SEQ // cp, cp_attn, batch_split))
  t.assertEqual([ch.kinds for ch in p.chunks], [("gdn", "gdn"), ("gdn", "attn")] * (len(layer_split) // 2))
  params, _, wc0 = p.init(jax.random.key(1))
  params_q, _, wc0_q = q.init(jax.random.key(1))
  for a, b in zip(jax.tree.leaves(p.chunk_trees(params)), jax.tree.leaves(q.chunk_trees(params_q)), strict=True):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
  rng = np.random.default_rng(0)
  toks = rng.integers(0, scfg.model.vocab_size, size=(gbs, CP_SEQ), dtype=np.int32)
  tgts = np.roll(toks, -1, axis=1)
  runs = []
  for r, w, wc in ((p, params, wc0), (q, params_q, wc0_q)):
    grads, _, lacc = r.loss_and_grads_overlap(w, wc, r.put_batch(toks, tgts))
    runs.append((float(jnp.sum(lacc)), [jax.tree.map(np.asarray, tree) for tree in r.chunk_trees(list(grads))]))
  (loss, g), (loss_q, g_q) = runs
  errs = []
  for c, (a, b) in enumerate(zip(g, g_q, strict=True)):
    for (path, x), y in zip(jax.tree_util.tree_flatten_with_path(a)[0], jax.tree.leaves(b), strict=True):
      errs.append((max_rel(x, y), l2_rel(x, y), f"chunk {c} {jax.tree_util.keystr(path)}"))
  worst = max(errs)
  print(
      f"cp={cp} fsdp={fsdp} ep={ep} {cp_attn}{' batch split' if batch_split else ''}{f' {stage}' if stage else ''} "
      f"(M={p.M}, {p.schedule_name}, {p.fsdp_scope}) vs whole sequences (M={q.M}): loss {loss:.7f} vs {loss_q:.7f}, "
      f"worst grad max-rel {worst[0]:.2e} (L2-rel {worst[1]:.2e}) at {worst[2]}; worst L2-rel "
      f"{max(e[1] for e in errs):.2e}"
  )
  t.assertLess(abs(loss - loss_q) / abs(loss_q), 1e-5)
  for e, _, at in errs:
    t.assertLess(e, 1e-4, at)
  gc.collect()
  return p


@testing.needs_devices(8, "two stages of fsdp 1 x ep 4 (cp 4 on an expert axis of 4) or fsdp 2 x ep 2")
class QwenContextParallel(unittest.TestCase):
  """The unsplit pipeline of Qwen3.5-family chunks under --cp -- each sequence cut into cp rows on a CP group of
  'expert' devices, R = 2 rows a device: the Gated DeltaNet's halo and state chain (qwen35.gdn_cp), the gated
  attention's Ulysses head exchange or kv gather (qwen35.attention_cp), the positions of the rows' tokens -- against
  the same pipeline at cp 1 on the whole sequences: the same tokens and weights (init_by_chunk), top-k routing (random
  routing draws over the EP group's tokens, which context parallelism lays out otherwise), fp32 without MaxText.  Two
  stages, V = 2, 8 layers cut (2, 2, 2, 2): chunks of [GDN, GDN] and [GDN, attention], so a chunk holds both mixers and
  every cut but the stages' is inside a 4-layer block.  The loss within 1e-5 and every gradient leaf within 1e-4,
  max |a - b| / max |b| (cp_test's metric; L2-rel printed beside it); and once against the qwen35 port."""

  def check(self, cp, fsdp, ep, cp_attn, gbs=8):
    check_against_whole_sequences(self, cp, fsdp, ep, cp_attn, gbs)

  @pytest.mark.scheduled_only
  def test_cp2_ulysses_a_cp_group_an_fsdp_row(self):
    """cp 2 on fsdp 2 x ep 2: a CP group an 'fsdp' row, its ring the whole 'expert' axis."""
    self.check(2, fsdp=2, ep=2, cp_attn="ulysses")

  @pytest.mark.scheduled_only
  def test_cp2_ulysses_two_cp_groups_a_ring(self):
    """cp 2 on fsdp 1 x ep 4: two CP groups on one 'expert' ring."""
    self.check(2, fsdp=1, ep=4, cp_attn="ulysses")

  @pytest.mark.scheduled_only
  def test_cp4_ulysses(self):
    """cp 4 on fsdp 1 x ep 4, a CP group the ring: two query heads and the kv head they read a rank (H / cp = 2,
    Hkv / cp = 1)."""
    self.check(4, fsdp=1, ep=4, cp_attn="ulysses")

  @pytest.mark.scheduled_only
  def test_cp2_kv_gather(self):
    """kv_gather at cp 2 on fsdp 1 x ep 4: two CP groups on one 'expert' ring."""
    self.check(2, fsdp=1, ep=4, cp_attn="kv_gather")

  @pytest.mark.scheduled_only
  def test_cp4_kv_gather(self):
    """kv_gather at cp 4 on fsdp 1 x ep 4: three earlier chunks' keys and values at most, rank 0's none."""
    self.check(4, fsdp=1, ep=4, cp_attn="kv_gather")

  @pytest.mark.scheduled_only
  def test_cp2_against_the_qwen35_port(self):
    """The cp 2 pipeline (fsdp 1 x ep 4, two CP groups a ring, ulysses) against the qwen35 port on the whole
    sequences, as QwenAgainstPort holds the cp 1 pipeline: every token on every expert, the norm scales off their
    init, two chunks cut inside the block (1, 3) -- the head's chunk holds two GDN layers and the attention one --
    the loss to 1e-5, every gradient leaf to 1e-4 L2-rel (A_log and dt_bias, `leaf_bound`, to 5e-4), whole-model
    cosine 0.999999."""
    scfg = all_experts(qcp_xla(layers=4, fsdp=1, ep=4, fsdp_collectives="xla"))
    p = dsp.Pipeline(
        scfg, n_stages=2, chunks_per_stage=1, n_micro=2, global_batch=8, seq=CP_SEQ, layer_split=(1, 3), cp=2
    )
    self.assertEqual((p.cp, p.rows // 4, p.scfg.cp_attn), (2, 2, "ulysses"))
    params, _, _ = p.init(jax.random.key(0))
    params = perturb_norms(params, seed=7)
    wc0 = [st.gather_first(w) for st, w in zip(p.stages, params)]
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, scfg.model.vocab_size, size=(p.gbs, p.seq), dtype=np.int32)
    targets = np.roll(tokens, -1, axis=1)
    grads, _, lacc = p.loss_and_grads_overlap(params, wc0, p.put_batch(tokens, targets))
    loss = float(jnp.sum(lacc))
    host = lambda trees: [jax.tree.map(np.asarray, t) for t in trees]
    cfg = port_cfg(scfg.model)
    ref_loss, ref = port_loss_and_grads(cfg, port_tree(p, host(p.chunk_trees(params))), tokens, targets)
    rows, cos, ratio = tree_errors(port_tree(p, host(p.chunk_trees(grads))), ref)
    rest = [r for r in rows if not r[1].endswith(DECAY_LEAVES)]
    print(
        f"cp=2 port: loss {loss:.7f} ref {ref_loss:.7f} cosine {cos:.10f} norm ratio {ratio:.7f} worst leaf "
        f"{rows[0][0]:.3g} at {rows[0][1]}, of the rest {rest[0][0]:.3g} at {rest[0][1]}"
    )
    self.assertLess(abs(loss - ref_loss) / abs(ref_loss), 1e-5)
    for e, path in rows:
      self.assertLess(e, leaf_bound(path), path)
    self.assertGreater(cos, 0.999999)


# ------------------------------------------------------------ context parallelism under batch split
# A batch-split forward's slots, followed through its jaxpr by data flow from the halves' inputs
_HALF_MARKS = {"batch_split_half_mb0": "mb0", "batch_split_half_mb1": "mb1"}
_COLLECTIVES = {"all_gather", "reduce_scatter", "psum_scatter", "ppermute", "all_to_all", "psum", "all_reduce"}
_COMPUTE = {"dot_general", "ragged_dot_general", "pallas_call", "conv_general_dilated"}
_CALL_BODIES = {
    "pjit": "jaxpr",
    "closed_call": "call_jaxpr",
    "core_call": "call_jaxpr",
    "custom_jvp_call": "call_jaxpr",
    "custom_vjp_call": "call_jaxpr",
    "checkpoint": "jaxpr",
    "remat": "jaxpr",
}
_SCOPE_TAG = re.compile(r"\b((?:ep|cp)_[a-z_]+)\)*(?:/(mb[01])\b)?")


def marking_halves(split_layers):
  """`split_layers` with its halves' inputs named batch_split_half_mb0 / _mb1 (checkpoint_name: an identity, no op
  of its own), the marks `split_slots` follows."""

  def marked(ws, xa, xb, keys, scfg, stacked=None):
    xa = jax.ad_checkpoint.checkpoint_name(xa, "batch_split_half_mb0")
    xb = jax.ad_checkpoint.checkpoint_name(xb, "batch_split_half_mb1")
    return split_layers(ws, xa, xb, keys, scfg, stacked)

  return marked


def _halves(jaxpr, ins, visit, stack="", top=None, env=None):
  """Which batch-split halves each value of `jaxpr` derives from (frozensets of 'mb0' / 'mb1'), given its inputs'
  `ins`: from the halves' marks (`marking_halves`), position by position through optimization barriers, into a
  call's body so that each output gets what it reads (mb0's handed-on expert weights come out of a custom VJP beside
  its product); any other body (a scan's) gets its inputs' union.  visit(eqn, its name stack, its inputs' halves,
  the index of its top-level equation) for every equation, nested ones too; `env`, a dict if given, is left holding
  the halves of each of `jaxpr`'s own values -> the outputs' halves."""
  env = {} if env is None else env
  env.update(zip(jaxpr.invars, ins))
  get = lambda v: frozenset() if type(v).__name__ == "Literal" else env.get(v, frozenset())  # noqa: E731
  for i, eqn in enumerate(jaxpr.eqns):
    got = [get(v) for v in eqn.invars]
    union = frozenset().union(*got)
    at = i if top is None else top
    name_stack = "/".join(x for x in (stack, str(eqn.source_info.name_stack)) if x)
    visit(eqn, name_stack, union, at)
    prim = eqn.primitive.name
    body = eqn.params.get(_CALL_BODIES.get(prim, ""))
    body = getattr(body, "jaxpr", body)
    if prim == "name" and eqn.params.get("name") in _HALF_MARKS:
      outs = [frozenset({_HALF_MARKS[eqn.params["name"]]})]
    elif prim == "optimization_barrier":
      outs = got
    elif body is not None and len(body.invars) == len(eqn.invars) and len(body.outvars) == len(eqn.outvars):
      outs = _halves(body, got, visit, name_stack, at)
    else:
      for v in eqn.params.values():
        for sub in v if isinstance(v, (tuple, list)) else (v,):
          sub = getattr(sub, "jaxpr", sub)
          if hasattr(sub, "eqns"):
            _halves(sub, [union] * len(sub.invars), visit, name_stack, at)
      outs = [union] * len(eqn.outvars)
    env.update(zip(eqn.outvars, outs))
  return [get(v) for v in jaxpr.outvars]


def split_slots(closed):
  """A batch-split forward's jaxpr (its halves marked: `marking_halves`), the stage program's shard_map body cut at
  its optimization barriers -> [region]: region 0 up to the first barrier (the chunk's first slot and the one the
  first barrier closes), region r the slot the (r + 1)th closes, and one after the last.  Each region {'collectives':
  [(scope, tag, halves)] of every collective that derives from a half or names an ep_* / cp_* scope (scope and tag
  None where it names none), 'compute': [halves] of every matmul, grouped matmul, kernel and conv that derives from a
  half -- but the state chain's affine applies: the top-level equations between its hops, which read what one
  cp_gdn_state collective received and feed what another sends}."""
  body = next(e for e in closed.jaxpr.eqns if e.primitive.name == "shard_map").params["jaxpr"]
  eqns = body.eqns
  bars = [i for i, e in enumerate(eqns) if e.primitive.name == "optimization_barrier"]
  region = lambda i: sum(b < i for b in bars)  # noqa: E731
  var = lambda v: type(v).__name__ != "Literal"  # noqa: E731
  made_by = {v: i for i, e in enumerate(eqns) for v in e.outvars}
  read_by = collections.defaultdict(list)
  for i, e in enumerate(eqns):
    for v in filter(var, e.invars):
      read_by[v].append(i)
  hops = [
      i
      for i, e in enumerate(eqns)
      if e.primitive.name in _COLLECTIVES and "cp_gdn_state" in str(e.source_info.name_stack)
  ]

  def reach(starts, step):  # top-level equations of the starts' regions, step by step, barriers left out
    seen, todo = set(), [(j, region(i)) for i in starts for j in step(i)]
    while todo:
      j, r = todo.pop()
      if j in seen or region(j) != r or eqns[j].primitive.name == "optimization_barrier":
        continue
      seen.add(j)
      todo.extend((k, r) for k in step(j))
    return seen

  before = reach(hops, lambda i: [made_by[v] for v in filter(var, eqns[i].invars) if v in made_by])
  after = reach(hops, lambda i: [k for v in eqns[i].outvars for k in read_by[v]])
  chain = before & after
  regions = [{"collectives": [], "compute": []} for _ in range(len(bars) + 1)]

  def visit(eqn, name_stack, halves, top):
    prim = eqn.primitive.name
    if prim in _COLLECTIVES:
      m = _SCOPE_TAG.search(name_stack)
      if halves or m:
        regions[region(top)]["collectives"].append((m and m.group(1), m and m.group(2), halves))
    elif prim in _COMPUTE and halves and top not in chain:
      regions[region(top)]["compute"].append(halves)

  _halves(body, [frozenset()] * len(body.invars), visit)
  return regions


SEGMENTS_A_LAYER = {"gdn": 6, "ulysses": 8, "kv_gather": 6}  # a layer's segments (barriers) under the batch split


@testing.needs_devices(8, "two stages of fsdp 1 x ep 4 (cp 4) or fsdp 2 x ep 2, one of fsdp 1 x ep 8")
class QwenContextParallelBatchSplit(unittest.TestCase):
  """--batch-split with --cp on Qwen3.5-family chunks: each device's R = 2 rows of a microbatch run as two halves,
  a row each, through split_layers' zipper -- a Gated DeltaNet layer's 6 segments (mix_pre | cp_state | mix_post |
  dispatch | experts | combine), a gated attention layer's 8 under ulysses (mix_pre | cp_qkv | attn | cp_out |
  mix_post | ...) or 6 under kv_gather, mb1 one segment behind mb0 -- every CP exchange inside its half.  Under breadth
  and weights a visit (fsdp_scope 'repeat'), against the UNSPLIT pipeline at cp 1 on the whole sequences
  (`check_against_whole_sequences`): the loss within 1e-5, every gradient leaf within 1e-4, A_log and dt_bias too
  (the bound that catches a Gated DeltaNet's CP errors the loss hides); the repeat plan walked op by op
  (check_repeat_plan) -- also with the fused last chunk rematerialized, under --cp-collectives xla, under XLA's FSDP
  and EP collectives and on V placement.  And the forward's segments (test_phases), what each of its slot barriers
  holds (test_slot_barriers_hold_both_halves), and the fused last chunk's barriers, rematerialized or not
  (test_fused_last_chunk)."""

  def check(self, cp, cp_attn, fsdp=1, ep=4, **kw):
    p = check_against_whole_sequences(
        self, cp, fsdp, ep, cp_attn, batch_split=True, schedule="breadth", fsdp_scope="repeat", **kw
    )
    self.assertEqual((p.schedule_name, p.fsdp_scope), ("breadth", "repeat"))
    check_repeat_plan(self, p)
    return p

  @pytest.mark.scheduled_only
  def test_cp2_ulysses(self):
    """cp 2 on fsdp 1 x ep 4: two CP groups a ring."""
    self.check(2, "ulysses")

  @pytest.mark.scheduled_only
  def test_cp2_kv_gather(self):
    self.check(2, "kv_gather")

  @pytest.mark.scheduled_only
  def test_cp4_ulysses(self):
    """cp 4 on fsdp 1 x ep 4, a CP group the ring: three hops of the state chain a half."""
    self.check(4, "ulysses")

  @pytest.mark.scheduled_only
  def test_cp4_kv_gather(self):
    self.check(4, "kv_gather")

  @pytest.mark.scheduled_only
  def test_cp2_ulysses_a_cp_group_an_fsdp_row(self):
    """cp 2 on fsdp 2 x ep 2: a CP group an 'fsdp' row."""
    self.check(2, "ulysses", fsdp=2, ep=2)

  @pytest.mark.scheduled_only
  def test_cp2_explicit_shard_mode(self):
    """shard_mode explicit (typed stage programs) at cp 2 on fsdp 1 x ep 4, against the whole sequences' unsplit
    pipeline at cp 1 in shard_mode auto (and explicit runs as auto bit for bit: QwenContextParallelFsdp)."""
    self.check(2, "ulysses", stage=dict(shard_mode="explicit"))

  @pytest.mark.scheduled_only
  def test_cp2_split_dw_sum(self):
    """split_dw 'sum' -- the halves' routed-expert weight gradients summed after their kernels, where 'acc' (every other
    case here) hands mb0's weights on to mb1's dW kernels -- at cp 2 on fsdp 1 x ep 4, against the whole sequences."""
    self.check(2, "kv_gather", stage=dict(split_dw="sum"))

  @pytest.mark.scheduled_only
  def test_cp2_ulysses_remat_fused_last(self):
    """remat_fused_last (--remat-last): the fused last chunk recomputes its layers in its backward, the whole split_run
    under one jax.checkpoint, so the zipper's segments, the halves' kept values and the 'acc' hand-off trace inside
    it (test_fused_last_chunk) -- at cp 2 on fsdp 1 x ep 4, against the whole sequences."""
    p = self.check(2, "ulysses", stage=dict(remat_fused_last=True))
    self.assertTrue(p.scfg.remat_fused_last)

  @pytest.mark.scheduled_only
  def test_cp4_kv_gather_remat_fused_last(self):
    """remat_fused_last at cp 4 under kv_gather, a CP group the ring."""
    p = self.check(4, "kv_gather", stage=dict(remat_fused_last=True))
    self.assertTrue(p.scfg.remat_fused_last)

  @pytest.mark.scheduled_only
  def test_cp4_ulysses_xla_cp_collectives(self):
    """--cp-collectives xla at cp 4, a CP group the ring: the head exchanges as all_to_all and the halo's shift as an
    all-gather, where every other case here runs them as permutes (the state chain's hops are permutes under
    either), against the whole sequences."""
    p = self.check(4, "ulysses", stage=dict(cp_collectives="xla"))
    self.assertEqual(p.scfg.cp_collectives, "xla")

  @pytest.mark.scheduled_only
  def test_cp2_ulysses_a_cp_group_an_fsdp_row_xla_fsdp_and_ep_collectives(self):
    """cp 2 on fsdp 2 x ep 2 under XLA's FSDP and EP collectives (--fsdp-collectives xla --ep-collectives xla), where
    test_cp2_ulysses_a_cp_group_an_fsdp_row runs them as permutes."""
    p = self.check(2, "ulysses", fsdp=2, ep=2, stage=dict(fsdp_collectives="xla", ep_collectives="xla"))
    self.assertEqual((p.scfg.fsdp_collectives, p.scfg.ep_collectives), ("xla", "xla"))

  @pytest.mark.scheduled_only
  def test_cp2_ulysses_v_placement(self):
    """V placement (chunks 0 and 3 on stage 0, 1 and 2 on stage 1: the fused last chunk on the first stage) at cp 2 on
    fsdp 1 x ep 4, against the whole sequences."""
    p = self.check(2, "ulysses", placement="v")
    self.assertEqual(list(p.place), [0, 1, 1, 0])

  def test_split_dw(self):
    """split_dw acts under --cp as without it (ds_ep_test.BatchSplit.test_split_dw): under 'acc' a batch-split backward
    at cp 2 sums no routed-expert weight gradient [E / EP, D, F] itself (mb0's grouped matmuls hand their weights on
    to mb1's), under 'sum' each of a layer's three; every other leaf's halves are summed either way, and the forward is
    the same program.  Nothing compiles."""
    from tests.unit.mpmd_test.ds_ep_test import _eqn_out_shapes  # pylint: disable=import-outside-toplevel

    counts = {}
    for split_dw in ds_ep.SPLIT_DW:
      scfg = qcp_xla(layers=8, fsdp=1, ep=4, random_routing=False, fsdp_collectives="xla", batch_split=True)
      scfg = dataclasses.replace(scfg, split_dw=split_dw, model=scfg.model.replace(moe_mlp_dim=128))  # F != D
      p = dsp.Pipeline(
          scfg, n_stages=2, chunks_per_stage=2, n_micro=2, global_batch=8, seq=CP_SEQ, layer_split=(2, 2, 2, 2), cp=2
      )
      cfg = scfg.model
      expert = {
          (cfg.num_experts // scfg.ep, cfg.emb_dim, cfg.moe_mlp_dim),
          (cfg.num_experts // scfg.ep, cfg.moe_mlp_dim, cfg.emb_dim),
      }
      for kind, c, op_kind in (("F", 1, "F"), ("B", 1, "B"), ("A", 3, "F")):  # A: the fused last chunk
        op = next(o for o in p.ops() if (o.c, o.kind) == (c, op_kind))
        shapes = _eqn_out_shapes(_program_jaxpr(p, op), "add_any")
        counts[split_dw, kind] = (sum(s in expert for s in shapes), sum(s not in expert for s in shapes))
    self.assertEqual((p.cp, p.rows // 4), (2, 2))
    n = len(p.chunks[1].layers)
    self.assertEqual([counts["acc", k][0] for k in "FBA"], [0, 0, 0])
    self.assertEqual([counts["sum", k][0] for k in "FBA"], [0, 3 * n, 3 * n])
    for k in "FBA":
      self.assertEqual(counts["acc", k][1], counts["sum", k][1], k)
    self.assertGreater(counts["acc", "B"][1], 0)

  @pytest.mark.scheduled_only
  def test_cp4_one_stage_of_two_cp_groups_a_ring(self):
    """cp 4 on one stage of fsdp 1 x ep 8 (V = 2 chunks of [GDN, GDN] and [GDN, attention]): two CP groups a ring at
    cp 4, so a state hop or an exchange that left its group would mix two sequences."""
    self.check(4, "ulysses", ep=8, layer_split=(2, 2))

  def test_phases(self):
    """A split forward under --cp closes 6 slots a Gated DeltaNet layer and 8 a gated attention layer under ulysses
    (6 under kv_gather) with an optimization barrier each, and its backward twice as many; every CP and EP collective
    carries the scope of its exchange and the tag of the half it moves (cp_gdn_state/mb0, cp_ulysses_qkv/mb1, ...).
    Slot by slot, followed by data flow from the halves' inputs (`split_slots`): every EP collective and CP exchange
    of a slot -- ep_*, cp_gdn_state, cp_ulysses_*, cp_kv_gather -- is one half's, and every matmul, grouped matmul,
    kernel and conv of it the other's, mb0's collectives in the even regions and mb1's in the odd ones (mb1 one
    segment behind); the conv's halo (cp_gdn_halo) runs in its own half's compute, and the chain's affine applies
    beside its hops.  A backward reads x and, in chunk 0, the embedding only.  (The regions are cut at the barriers'
    places in the trace; what each barrier holds is test_slot_barriers_hold_both_halves'.)  Nothing compiles."""
    for cp, cp_attn in ((2, "ulysses"), (4, "ulysses"), (2, "kv_gather")):
      with self.subTest(cp=cp, cp_attn=cp_attn):
        scfg = qcp_xla(
            layers=8, fsdp=1, ep=4, random_routing=False, fsdp_collectives="xla", cp_attn=cp_attn, batch_split=True
        )
        with mock.patch.object(ds_ep, "split_layers", marking_halves(ds_ep.split_layers)):
          p = dsp.Pipeline(
              scfg,
              n_stages=2,
              chunks_per_stage=2,
              n_micro=cp,
              global_batch=8,
              seq=CP_SEQ,
              layer_split=(2, 2, 2, 2),
              cp=cp,
              schedule="breadth",
              fsdp_scope="repeat",
          )
          self.assertEqual((p.rows // 4, [pr.n_res for pr in p.progs]), (2, [1, 0, 0, 0]))
          for c in (1, 2):  # the middle chunks: [GDN, attention] on stage 1, [GDN, GDN] on stage 0
            kinds = p.chunks[c].kinds
            T = sum(SEGMENTS_A_LAYER[cp_attn if k == "attn" else k] for k in kinds)
            fwd = _program_jaxpr(p, next(o for o in p.ops() if (o.c, o.kind) == (c, "F")))
            bwd = _program_jaxpr(p, next(o for o in p.ops() if (o.c, o.kind) == (c, "B")))
            self.assertEqual(_count_eqns(fwd, "optimization_barrier"), T, kinds)
            self.assertEqual(_count_eqns(bwd, "optimization_barrier"), 2 * T, kinds)
            regions = split_slots(fwd)
            self.assertEqual(len(regions), T + 1, kinds)
            self.check_slots(regions, kinds, cp_attn)
          if (cp, cp_attn) == (2, "ulysses"):  # the names the profiler reads, in the lowered text
            op = next(o for o in p.ops() if (o.c, o.kind) == (1, "F"))
            text = p.progs[1].program(op.desc).trace(*p._desc_avals(1, op.desc)).lower().as_text(debug_info=True)
            for scope in ("cp_gdn_halo", "cp_gdn_state", "cp_ulysses_qkv", "cp_ulysses_out", "ep_all_gather"):
              for tag in ("mb0", "mb1"):
                self.assertIn(f"{scope}/{tag}", text)

  def test_slot_barriers_hold_both_halves(self):
    """What each slot's optimization barrier in a split forward under --cp holds, operand by operand, followed by data
    flow from the halves' inputs (`_halves`), on test_phases' pipelines -- whose regions are cut at the barriers'
    places in the trace, which a barrier that one half's outputs bypassed would keep: every slot of two segments (mb0's
    segment k beside mb1's segment k - 1) closes over both halves' outputs, none of its operands from both halves, and
    the chunk's last slot (mb1's last combine alone) over mb1's alone; mb0's segment k hands as many values through its
    barrier as mb1's segment k through the next one; and nothing after a barrier reads its operands: the halves go on
    with what it returns.  Nothing compiles."""
    mb0, mb1 = frozenset({"mb0"}), frozenset({"mb1"})
    var = lambda v: type(v).__name__ != "Literal"  # noqa: E731
    for cp, cp_attn in ((2, "ulysses"), (4, "ulysses"), (2, "kv_gather")):
      with self.subTest(cp=cp, cp_attn=cp_attn):
        scfg = qcp_xla(
            layers=8, fsdp=1, ep=4, random_routing=False, fsdp_collectives="xla", cp_attn=cp_attn, batch_split=True
        )
        with mock.patch.object(ds_ep, "split_layers", marking_halves(ds_ep.split_layers)):
          p = dsp.Pipeline(
              scfg,
              n_stages=2,
              chunks_per_stage=2,
              n_micro=cp,
              global_batch=8,
              seq=CP_SEQ,
              layer_split=(2, 2, 2, 2),
              cp=cp,
              schedule="breadth",
              fsdp_scope="repeat",
          )
          for c in (1, 2):  # the middle chunks: [GDN, attention] on stage 1, [GDN, GDN] on stage 0
            at = (cp, cp_attn, p.chunks[c].kinds)
            T = sum(SEGMENTS_A_LAYER[cp_attn if k == "attn" else k] for k in p.chunks[c].kinds)
            fwd = _program_jaxpr(p, next(o for o in p.ops() if (o.c, o.kind) == (c, "F")))
            body = next(e for e in fwd.jaxpr.eqns if e.primitive.name == "shard_map").params["jaxpr"]
            halves = {}
            _halves(body, [frozenset()] * len(body.invars), lambda *a: None, env=halves)
            bars = [i for i, e in enumerate(body.eqns) if e.primitive.name == "optimization_barrier"]
            ops = [[v for v in body.eqns[i].invars if var(v)] for i in bars]
            held = [[halves[v] for v in vs] for vs in ops]
            self.assertEqual(len(held), T, at)
            self.assertEqual([{h for h in hs if h} for hs in held], [{mb0, mb1}] * (T - 1) + [{mb1}], at)
            n0, n1 = ([hs.count(h) for hs in held] for h in (mb0, mb1))
            self.assertEqual(n0[: T - 1], n1[1:], (at, "mb0's segment k's values at barrier k, mb1's at barrier k + 1"))
            last = {v: i for i, e in enumerate(body.eqns) for v in e.invars if var(v)}  # each value's last reader
            last.update((v, len(body.eqns)) for v in body.outvars if var(v))
            read = [[v for v in vs if last[v] > i] for i, vs in zip(bars, ops)]
            self.assertEqual(read, [[]] * T, (at, "a barrier's operands read after it"))

  def test_fused_last_chunk(self):
    """The fused last chunk -- its layers' forward, the head and the layers' backward in one program -- of [GDN,
    attention] under --batch-split holds 2T optimization barriers, its split forward's T slot barriers and their T
    transposes, none inside a checkpoint.  Under remat_fused_last (--remat-last, which the TPU7x runs and the 8-slice
    ahead-of-time plan take: the whole split_run under one jax.checkpoint, so the zipper's segments, the halves' kept
    values and the 'acc' hand-off trace inside it) it holds 3T - 2: the forward's T outside the checkpoint (the values
    the head reads), and inside it the T transposes and the recomputed forward but for its last two slots -- mb0's
    last combine beside mb1's last experts, then mb1's last combine alone -- whose barriers' outputs nothing in the
    backward reads (a combine and the residual add are linear, and the experts' backward reads their inputs, not their
    outputs), so partial evaluation drops those two barriers.  Measured on the cp 1 twin (4 segments a layer, T = 8:
    16 and 22, as before the zipper, whose cp 1 programs BatchSplitZipper holds to the four-phase loop's), and the
    same under --cp with its segments (6 a Gated DeltaNet layer, 8 a gated attention layer under ulysses, 6 under
    kv_gather).  Nothing compiles."""
    for cp, cp_attn in ((1, None), (2, "ulysses"), (4, "ulysses"), (2, "kv_gather")):
      for remat in (False, True):
        with self.subTest(cp=cp, cp_attn=cp_attn, remat_fused_last=remat):
          scfg = qcp_xla(
              layers=8,
              fsdp=1,
              ep=4,
              random_routing=False,
              fsdp_collectives="xla",
              cp_attn=cp_attn,
              batch_split=True,
              remat_fused_last=remat,
          )
          m = max(cp, 2)  # R = 2 rows a device: 8 rows a microbatch, 8 // cp sequences of cp rows each
          p = dsp.Pipeline(
              scfg,
              n_stages=2,
              chunks_per_stage=2,
              n_micro=m,
              global_batch=8 * m // cp,
              seq=CP_SEQ,
              layer_split=(2, 2, 2, 2),
              cp=cp,
              schedule="breadth",
              fsdp_scope="repeat",
          )
          c = p.C - 1
          kinds = p.chunks[c].kinds
          op = next(o for o in p.ops() if (o.c, o.kind) == (c, "F"))
          self.assertEqual((p.rows // 4, kinds, op.desc[0][0]), (2, ("gdn", "attn"), "A"))
          T = sum(4 if cp == 1 else SEGMENTS_A_LAYER[cp_attn if k == "attn" else k] for k in kinds)
          jaxpr = _program_jaxpr(p, op)
          got = (
              _count_eqns(jaxpr, "optimization_barrier"),
              _count_eqns_outside_checkpoints(jaxpr, "optimization_barrier"),
          )
          self.assertEqual(got, (3 * T - 2, T) if remat else (2 * T, 2 * T), T)

  def check_slots(self, regions, kinds, cp_attn):
    want = {"ep_all_gather", "ep_reduce_scatter"}
    if "gdn" in kinds:
      want |= {"cp_gdn_halo", "cp_gdn_state"}
    if "attn" in kinds:
      want |= {"cp_ulysses_qkv", "cp_ulysses_out"} if cp_attn == "ulysses" else {"cp_kv_gather"}
    named = set()
    T = len(regions) - 1
    for r, reg in enumerate(regions):
      for scope, tag, halves in reg["collectives"]:
        at = (kinds, r, scope, tag)
        self.assertIsNotNone(scope, (at, "a collective of a half outside the ep_* / cp_* scopes"))
        self.assertIn(tag, ("mb0", "mb1"), (at, "a collective without its half's tag"))
        self.assertEqual(halves, {tag}, (at, "a collective tagged with a half it does not move"))
        named.add((scope, tag))
      paired = {tag for scope, tag, _ in reg["collectives"] if scope != "cp_gdn_halo"}
      compute = set().union(*reg["compute"]) if reg["compute"] else set()
      halo = {tag for scope, tag, _ in reg["collectives"] if scope == "cp_gdn_halo"}
      self.assertLessEqual(halo, compute, (kinds, r, "a halo outside its half's compute"))
      if r == T:  # after the last barrier: mb1's last residual add
        self.assertEqual((paired, compute), (set(), set()), (kinds, r))
        continue
      self.assertEqual(paired, {"mb0" if r % 2 == 0 else "mb1"}, (kinds, r, "whose collectives"))
      if r == T - 1:  # the chunk's last slot: mb1's combine alone
        self.assertEqual(compute, set(), (kinds, r))
      elif r == 0:  # the chunk's first slot (mb0's mix_pre) and the next (mb0's collective, mb1's mix_pre)
        self.assertEqual(compute, {"mb0", "mb1"}, (kinds, r))
      else:
        self.assertEqual(compute, {"mb1" if r % 2 == 0 else "mb0"}, (kinds, r, "whose compute"))
        self.assertTrue(all(len(h) == 1 for h in reg["compute"]), (kinds, r, "compute of both halves"))
    self.assertEqual(named, {(s, t) for s in want for t in ("mb0", "mb1")}, kinds)


# ------------------------------------------------------------ F&B pairs under context parallelism
DUALPIPEV = dict(schedule="dualpipev", placement="v")
INTERLEAVED_PAIRS = dict(schedule="interleaved", pair_stages="all")


def schedule_invariance(t, cp, cp_attn, plan, fsdp=1, ep=4, gbs=16, batch_split=False, layer_split=(2, 2, 2, 2)):
  """Random routing under --cp, which the whole sequences at cp 1 cannot follow (it draws over the EP group's tokens,
  which context parallelism lays out otherwise): the pipeline under `plan` against the same pipeline under breadth
  (weights a step) on the same placement, rows, weights (init_by_chunk) and batch -- the same programs, but for the
  pairs' composition, the routing keys a microbatch's alone -- the loss and every gradient leaf bit for bit
  (fp32 on XLA's ops, the shapes `check_against_whole_sequences` runs) -> the pipeline under `plan`."""
  scfg = qcp_xla(
      layers=sum(layer_split),
      fsdp=fsdp,
      ep=ep,
      random_routing=True,
      fsdp_collectives="xla" if max(fsdp, ep) > 2 else "ppermute",
      cp_attn=cp_attn,
      batch_split=batch_split,
  )
  placement = plan.get("placement", "circular")
  mk = lambda **kw: dsp.Pipeline(
      scfg,
      n_stages=len(layer_split) // 2,
      chunks_per_stage=2,
      n_micro=gbs * cp // (fsdp * ep * 2),
      global_batch=gbs,
      seq=CP_SEQ,
      layer_split=layer_split,
      cp=cp,
      init_by_chunk=True,
      **kw,
  )
  rng = np.random.default_rng(0)
  toks = rng.integers(0, scfg.model.vocab_size, size=(gbs, CP_SEQ), dtype=np.int32)
  tgts = np.roll(toks, -1, axis=1)
  runs = []
  for p in (mk(schedule="breadth", placement=placement, fsdp_scope="step"), mk(**plan)):
    params, _, wc0 = p.init(jax.random.key(1))
    grads, _, lacc = p.loss_and_grads_overlap(params, wc0, p.put_batch(toks, tgts))
    runs.append((float(jnp.sum(lacc)), [jax.tree.map(np.asarray, tree) for tree in p.chunk_trees(list(grads))], p))
  (loss_b, g_b, _), (loss, g, p) = runs
  print(
      f"cp={cp} {cp_attn}{' batch split' if batch_split else ''} random routing (M={p.M}, {p.schedule_name}): loss "
      f"{loss!r} vs breadth's {loss_b!r}"
  )
  t.assertTrue(p.fuse)
  t.assertEqual(loss, loss_b)
  assert_same_trees(t, g, g_b, f"cp={cp} {cp_attn} {p.schedule_name} against breadth")
  gc.collect()
  return p


def cp_monolith_check(t, cp, cp_attn, plan, fsdp=1, ep=4, gbs=16, batch_split=False):
  """The pipeline under --cp (`check_against_whole_sequences`' shapes) and `plan`, random routing, against
  `reference`, the monolith running the same context-parallel layers in one shard_map on one stage mesh, at
  `against_monolith`'s bounds -> the pipeline.  A check of the pipeline's machinery at cp > 1 -- its pairs, order,
  boundary copies and plan -- under random routing, which the whole sequences at cp 1 cannot follow: a fault in the
  CP layers themselves is on both sides (the whole-sequence checks hold those)."""
  scfg = qcp_xla(
      layers=8,
      fsdp=fsdp,
      ep=ep,
      random_routing=True,
      fsdp_collectives="xla" if max(fsdp, ep) > 2 else "ppermute",
      cp_attn=cp_attn,
      batch_split=batch_split,
  )
  p = dsp.Pipeline(
      scfg,
      n_stages=2,
      chunks_per_stage=2,
      n_micro=gbs * cp // (fsdp * ep * 2),
      global_batch=gbs,
      seq=CP_SEQ,
      layer_split=(2, 2, 2, 2),
      cp=cp,
      **plan,
  )
  t.assertEqual((p.cp, p.rows // (fsdp * ep), p.scfg.batch_split), (cp, 2, batch_split))
  against_monolith(t, p, True)
  gc.collect()
  return p


@testing.needs_devices(8, "two stages of fsdp 1 x ep 4 (cp 4 on an expert axis of 4) or fsdp 2 x ep 2")
class QwenContextParallelPairs(unittest.TestCase):
  """F&B pairs of Qwen3.5-family chunks under --cp -- DualPipeV on V placement (its steady state paired on every
  stage: A3&B0, the fused last chunk's program beside chunk 0's backward, on stage 0; F1&B2 and F2&B1 on stage 1) and
  interleaved 1F1B's steady-state pairs -- each pair one program of the two chunks' context-parallel parts
  (ds_ep.compose): the Gated DeltaNet's halo and state chain, the gated attention's Ulysses head exchange or kv
  gather, and under --batch-split each part's zipper of both halves' segments.  Two stages, V = 2, 8 layers cut
  (2, 2, 2, 2) (chunks of [GDN, GDN] and [GDN, attention]), R = 2 rows a device, top-k routing, fp32 on XLA's ops,
  against the UNSPLIT pipeline at cp 1 on the whole sequences (`check_against_whole_sequences`: the loss within 1e-5,
  every gradient leaf within 1e-4 max-rel, A_log and dt_bias too) -- gbs 16 sequences, so M = 4 at cp 2 and 8 at cp
  4 (DualPipeV wants M >= 2S); and under random routing against breadth at the same cp, bit for bit
  (`schedule_invariance`), and against the monolith running the same CP layers (`cp_monolith_check`).  On fsdp 1 x
  ep 4 (two CP groups a ring at cp 2, the ring at cp 4) and 2 x 2 (a CP group an 'fsdp' row)."""

  def check(self, cp, cp_attn, plan=DUALPIPEV, fsdp=1, ep=4, batch_split=False, pairs=None):
    p = check_against_whole_sequences(self, cp, fsdp, ep, cp_attn, gbs=16, batch_split=batch_split, **plan)
    self.assertEqual(p.M, 16 * cp // (fsdp * ep * 2))
    if pairs is not None:
      self.assertEqual(len(p.fuse), pairs)
    if plan.get("schedule") == "dualpipev":
      self.assertEqual((p.place, p.fsdp_scope), ([0, 1, 1, 0], "step"))
      self.assertIn((3, 0), {(p.order[j][0], p.order[j + 1][0]) for j in p.fuse})
    return p

  @pytest.mark.scheduled_only
  def test_cp2_ulysses(self):
    """cp 2 on fsdp 1 x ep 4 (two CP groups a ring), M = 4: DualPipeV's 5 pairs."""
    self.check(2, "ulysses", pairs=5)

  @testing.slow
  def test_cp2_kv_gather(self):
    self.check(2, "kv_gather", pairs=5)

  @testing.slow
  def test_cp4_ulysses(self):
    """cp 4 on fsdp 1 x ep 4, a CP group the ring, M = 8: DualPipeV's 17 pairs."""
    self.check(4, "ulysses", pairs=17)

  @pytest.mark.scheduled_only
  def test_cp4_kv_gather(self):
    self.check(4, "kv_gather", pairs=17)

  @testing.slow
  def test_cp2_ulysses_a_cp_group_an_fsdp_row(self):
    """cp 2 on fsdp 2 x ep 2: a CP group an 'fsdp' row."""
    self.check(2, "ulysses", fsdp=2, ep=2, pairs=5)

  @testing.slow
  def test_cp2_ulysses_pairs_on_stage_1(self):
    """--pair-stages 1: stage 1's pairs only (F1&B2, F2&B1); stage 0 runs A3 and B0 apart."""
    p = check_against_whole_sequences(self, 2, 1, 4, "ulysses", gbs=16, **DUALPIPEV, pair_stages=(1,))
    self.assertEqual((len(p.fuse), {p.place[p.order[j][0]] for j in p.fuse}), (3, {1}))

  @testing.slow
  def test_cp2_ulysses_batch_split(self):
    self.check(2, "ulysses", batch_split=True, pairs=5)

  @pytest.mark.scheduled_only
  def test_cp2_kv_gather_batch_split(self):
    """Batch split at cp 2 under kv_gather: each pair's parts the two chunks' zippers, every CP exchange inside its
    half."""
    self.check(2, "kv_gather", batch_split=True, pairs=5)

  @pytest.mark.scheduled_only
  def test_cp4_ulysses_batch_split(self):
    self.check(4, "ulysses", batch_split=True, pairs=17)

  @testing.slow
  def test_cp4_kv_gather_batch_split(self):
    self.check(4, "kv_gather", batch_split=True, pairs=17)

  @pytest.mark.scheduled_only
  def test_cp2_ulysses_a_cp_group_an_fsdp_row_batch_split(self):
    """Batch split at cp 2 on fsdp 2 x ep 2 (a CP group an 'fsdp' row)."""
    self.check(2, "ulysses", fsdp=2, ep=2, batch_split=True, pairs=5)

  @pytest.mark.scheduled_only
  def test_interleaved_pairs_cp2_ulysses(self):
    """Interleaved 1F1B's steady-state pairs at cp 2 (fsdp 1 x ep 4, M = 4)."""
    p = self.check(2, "ulysses", plan=INTERLEAVED_PAIRS)
    self.assertTrue(p.fuse)

  @testing.slow
  def test_interleaved_pairs_cp4_kv_gather(self):
    p = self.check(4, "kv_gather", plan=INTERLEAVED_PAIRS)
    self.assertTrue(p.fuse)

  @pytest.mark.scheduled_only
  def test_interleaved_pairs_cp4_ulysses_batch_split(self):
    p = self.check(4, "ulysses", plan=INTERLEAVED_PAIRS, batch_split=True)
    self.assertTrue(p.fuse)

  @testing.slow
  def test_interleaved_pairs_cp2_kv_gather_batch_split_a_cp_group_an_fsdp_row(self):
    p = self.check(2, "kv_gather", plan=INTERLEAVED_PAIRS, fsdp=2, ep=2, batch_split=True)
    self.assertTrue(p.fuse)

  @pytest.mark.scheduled_only
  def test_random_routing_cp2_ulysses(self):
    """Random routing at cp 2 (ulysses): DualPipeV's pairs against breadth, bit for bit."""
    schedule_invariance(self, 2, "ulysses", DUALPIPEV)

  @testing.slow
  def test_random_routing_cp4_kv_gather(self):
    schedule_invariance(self, 4, "kv_gather", DUALPIPEV)

  @pytest.mark.scheduled_only
  def test_random_routing_cp2_kv_gather_batch_split(self):
    schedule_invariance(self, 2, "kv_gather", DUALPIPEV, batch_split=True)

  @testing.slow
  def test_random_routing_cp4_ulysses_batch_split(self):
    schedule_invariance(self, 4, "ulysses", DUALPIPEV, batch_split=True)

  @testing.slow
  def test_random_routing_interleaved_pairs_cp2_ulysses_batch_split(self):
    schedule_invariance(self, 2, "ulysses", INTERLEAVED_PAIRS, batch_split=True)

  @pytest.mark.scheduled_only
  def test_random_routing_cp2_ulysses_against_the_monolith(self):
    """Random routing at cp 2 (ulysses), DualPipeV's pairs on every stage, against the monolith."""
    p = cp_monolith_check(self, 2, "ulysses", DUALPIPEV)
    self.assertEqual(len(p.fuse), 5)

  @testing.slow
  def test_random_routing_cp4_kv_gather_batch_split_against_the_monolith(self):
    """Random routing at cp 4 (kv_gather) under batch split, DualPipeV's 17 pairs, against the monolith (whose
    one program of every layer and microbatch takes XLA:CPU several minutes to compile)."""
    p = cp_monolith_check(self, 4, "kv_gather", DUALPIPEV, batch_split=True)
    self.assertEqual(len(p.fuse), 17)


# ------------------------------------------------------------ the stream batch split (batch_split_mode 'stream')
def xin_size(ep, experts, emb):
  """A stream key's bytes a device in units of one microbatch's chunk input (xin): an activation 1, the router's
  scores [.., E] E / emb, the shared expert's gate logits [.., 1] 1 / emb, the gathered tokens, the experts'
  pre-combine output and their backward twins EP (sg EP E / emb), the tokens 0 -- the forward's and the backward's
  keys at cp 1 (stream_fwd_list, stream_bwd_list)."""
  e = experts / emb
  per = dict(
      x=1,
      h=1,
      hn=1,
      c=1,
      shared_mlp=1,
      shared_gate=1 / emb,
      scores=e,
      xg=ep,
      sg=ep * e,
      routed=ep,
      tok=0,
      dx=1,
      bhn=1,
      bscores=e,
      bxg=ep,
      bsg=ep * e,
      dyg=ep,
      dxg=ep,
      dsg=ep * e,
      dhn_sh=1,
      dhn=1,
      dscores=e,
  )
  return lambda key: per[key[0]]


REAL_XIN = xin_size(16, 512, 8192)  # Qwen3.8 at 8 slices: EP 16, 512 experts, emb 8192
TINY_XIN = xin_size(4, 8, 256)  # Q_TINY on fsdp 1 x ep 4


def slot_names(lst, plan, k):
  """Slot k of `plan` as [(microbatch, segment name, layer)], its segments in order."""
  return [(m, lst.segs[i].name, lst.segs[i].layer) for m, i in plan.slots[k].segs]


class StreamPlan(unittest.TestCase):
  """The stream's pure planning (ds_ep.stream_fwd_list / stream_bwd_list, stream_plan, stream_layout): microbatch m's
  segment j at slot off(m) + j, off(2q) = q n, off(2q + 1) = q n + 1; the cuts after slot 0 and after each exit --
  init, big, small, epilogue, M + 1 programs a run of M; and what crosses each cut, from the declared reads and writes
  alone, against the live sets of split_layers' programs at the same barriers where its halves are whole microbatches
  (xin: one microbatch's chunk input on a device).  Nothing traced."""

  def lists(self):
    """n -> a forward list of n segments: 4 (one layer at cp 1), 6 (a Gated DeltaNet layer at cp 2), 8 (two layers at
    cp 1; a gated attention layer under ulysses), 14 ((GDN, attention) at cp 4 under ulysses: split_layers' 14
    barriers)."""
    return {
        4: ds_ep.stream_fwd_list(("gdn",)),
        6: ds_ep.stream_fwd_list(("gdn",), cp=2),
        8: ds_ep.stream_fwd_list(("gdn", "attn")),
        "8u": ds_ep.stream_fwd_list(("attn",), cp=2, cp_attn="ulysses"),
        "6kv": ds_ep.stream_fwd_list(("attn",), cp=4, cp_attn="kv_gather"),
        14: ds_ep.stream_fwd_list(("gdn", "attn"), cp=4, cp_attn="ulysses"),
    }

  def test_run_slots_traces_the_earlier_microbatch_first(self):
    """run_slots traces each slot's segments in the plan's order -- the earlier microbatch's first, so its collective
    is issued before the later one's compute -- for every role of a run (segments stubbed: nothing is computed)."""
    for name, lst in self.lists().items():
      stub = dataclasses.replace(
          lst, segs=tuple(dataclasses.replace(g, fn=lambda env, *a, g=g: (0.0,) * len(g.writes)) for g in lst.segs)
      )
      plan = ds_ep.stream_plan(stub, 4)
      with self.subTest(n=name):
        log = []
        states = {m: collections.defaultdict(float) for m in range(4)}
        for prog in plan.programs:
          ds_ep.run_slots(
              states, plan.slots[prog.first : prog.last + 1], stub, {m: None for m in range(4)}, barrier=False, log=log
          )
        for sl in plan.slots:
          got = [(who, seg) for s2, who, seg in log if s2 is sl]
          want = [(who, stub.segs[i].name) for who, i in sl.segs]
          self.assertEqual(got, want)
          self.assertEqual([w for w, _ in got], sorted(w for w, _ in got))

  def test_stream_keeps_the_unsplit_wi_tiles(self):
    """Stream has no split_dw 'acc' hand-off, so a stream chunk's fixed (unsplit) programs keep the unsplit wi tiles --
    in a StageConfig and on the CLI's path (resolve_tilings) -- while intra still caps wi's dW tile."""
    fresh = lambda **kw: dataclasses.replace(qtiny(), gmm_impl="megablox", wi_tiling=None, wo_tiling=None, **kw)
    base = fresh()
    unsplit, intra = base.wi_tiling, fresh(batch_split=True).wi_tiling
    stream = fresh(batch_split=True, batch_split_mode="stream").wi_tiling
    self.assertEqual(stream, unsplit)
    self.assertNotEqual(intra, unsplit)
    ap = dsp.make_parser()
    args = list(Q_TINY_ARGS) + ["--gbs", "8", "--gmm-impl", "megablox"]
    tiles = {
        k: dsp.resolve_tilings(ap.parse_args(args + extra), base.model)[0]
        for k, extra in (
            ("unsplit", []),
            ("intra", ["--batch-split"]),
            ("stream", ["--batch-split", "--batch-split-mode", "stream"]),
        )
    }
    self.assertEqual(tiles["stream"], tiles["unsplit"])
    self.assertNotEqual(tiles["intra"], tiles["unsplit"])

  def test_slot_tables(self):
    """For n = 4, 6, 8, 14 and runs of 2 to 8: every slot holds microbatch m's segment k - off(m) for each m it
    covers, the earlier microbatch first; slot 0 and each exit's slot end a program; M + 1 programs, in the order
    init, (big, small) a pair, the last pair's big and the epilogue."""
    for name, lst in self.lists().items():
      n = lst.n
      self.assertEqual(n, int(str(name).rstrip("ukv")), name)
      for M in (2, 4, 6, 8):
        with self.subTest(n=name, M=M):
          plan = ds_ep.stream_plan(lst, M)
          off = [(m // 2) * n + m % 2 for m in range(M)]
          self.assertEqual(plan.off, tuple(off))
          self.assertEqual(len(plan.slots), off[-1] + n)
          comp = lst.compute
          for k, sl in enumerate(plan.slots):
            want = [(m, comp[k - off[m]]) for m in range(M) if 0 <= k - off[m] < n]
            self.assertEqual(list(sl.segs), want, k)
            self.assertIn(len(want), (1, 2))
          roles = [p.role for p in plan.programs]
          self.assertEqual(len(roles), M + 1)
          self.assertEqual(roles, ["init"] + ["big", "small"] * (M // 2 - 1) + ["big", "epi"])
          cuts = [(p.first, p.last) for p in plan.programs]
          want = [(0, 0)]
          for q in range(M // 2):
            want += [(q * n + 1, q * n + n - 1), ((q + 1) * n, (q + 1) * n)]
          self.assertEqual(cuts, want)
          self.assertEqual(
              [(p.enters, p.exits) for p in plan.programs],
              [(0, None)] + [(m + 1, m) for m in range(M - 1)] + [(None, M - 1)],
          )

  def test_the_programs_written_out(self):
    """The programs written out: a one-layer chunk at cp 1 -- init [A0], big [D(a) | A(b)] [E(a) | D(b)] [C(a) |
    E(b)] then a's add, small [C(b) | A(c)] then b's add, epilogue [C] then its add; at cp 2 a Gated DeltaNet layer's
    big [cp_state(a) | mix_pre(b)] [mix_post(a) | cp_state(b)] [D(a) | mix_post(b)] [E(a) | D(b)] [C(a) | E(b)],
    small [C(b) | mix_pre(c)]; two layers pair-major, slot 4 of a pair [A_1(a) | C_0(b)] (the local wrap, inside big);
    the backward's B_init [DrCT] after its rr, B_big [ErET(a) | DrCT(b)] [DT(a) | ErET(b)] [ArAT(a) | DT(b)], B_small
    [ArAT(b) | DrCT(c)], B_epi [ArAT], and its two-layer wrap slot [DrCT_0(a) | ArAT_1(b)]."""

    def show(lst, plan, role):
      win = next(plan.window(p) for p in plan.programs if p.role == role)
      fmt = lambda ents: [f"{lst.segs[i].name}{lst.segs[i].layer}({w})" for w, i in ents]  # noqa: E731
      return [(fmt(s.head), fmt(s.segs), fmt(s.tail)) for s in win]

    lst = ds_ep.stream_fwd_list(("gdn",))
    plan = ds_ep.stream_plan(lst, 4)
    self.assertEqual(show(lst, plan, "init"), [([], ["A0(in)"], [])])
    self.assertEqual(
        show(lst, plan, "big"),
        [([], ["D0(out)", "A0(in)"], []), ([], ["E0(out)", "D0(in)"], []), ([], ["C0(out)", "E0(in)"], ["add0(out)"])],
    )
    self.assertEqual(show(lst, plan, "small"), [([], ["C0(out)", "A0(in)"], ["add0(out)"])])
    self.assertEqual(show(lst, plan, "epi"), [([], ["C0(out)"], ["add0(out)"])])
    lst = ds_ep.stream_fwd_list(("gdn",), cp=2)
    plan = ds_ep.stream_plan(lst, 4)
    self.assertEqual(
        [s[1] for s in show(lst, plan, "big")],
        [
            ["cp_state0(out)", "mix_pre0(in)"],
            ["mix_post0(out)", "cp_state0(in)"],
            ["D0(out)", "mix_post0(in)"],
            ["E0(out)", "D0(in)"],
            ["C0(out)", "E0(in)"],
        ],
    )
    self.assertEqual([s[1] for s in show(lst, plan, "small")], [["C0(out)", "mix_pre0(in)"]])
    lst = ds_ep.stream_fwd_list(("gdn", "attn"))
    plan = ds_ep.stream_plan(lst, 4)
    big = show(lst, plan, "big")
    self.assertEqual(len(big), 7)
    self.assertEqual(big[3], (["add0(out)"], ["A1(out)", "C0(in)"], []))  # global slot 4: the local wrap
    self.assertEqual(big[4], (["add0(in)"], ["D1(out)", "A1(in)"], []))
    self.assertEqual(big[6], ([], ["C1(out)", "E1(in)"], ["add1(out)"]))  # the stage exit
    self.assertEqual(slot_names(lst, plan, 4), [(0, "A", 1), (1, "C", 0)])
    lst = ds_ep.stream_bwd_list(("gdn",))
    plan = ds_ep.stream_plan(lst, 4)
    self.assertEqual(show(lst, plan, "init"), [(["rr0(in)"], ["DrCT0(in)"], [])])
    self.assertEqual(
        show(lst, plan, "big"),
        [
            (["rr0(in)"], ["ErET0(out)", "DrCT0(in)"], []),
            ([], ["DT0(out)", "ErET0(in)"], []),
            ([], ["ArAT0(out)", "DT0(in)"], []),
        ],
    )
    self.assertEqual(show(lst, plan, "small"), [(["rr0(in)"], ["ArAT0(out)", "DrCT0(in)"], [])])
    self.assertEqual(show(lst, plan, "epi"), [([], ["ArAT0(out)"], [])])
    lst = ds_ep.stream_bwd_list(("gdn", "attn"))
    plan = ds_ep.stream_plan(lst, 4)
    self.assertEqual(slot_names(lst, plan, 4), [(0, "DrCT", 0), (1, "ArAT", 1)])
    self.assertEqual(plan.slots[4].head, ((0, 5),))  # rr_0 of microbatch 0 (list position 5) before its DrCT_0
    first = ds_ep.stream_bwd_list(("gdn",), first=True)
    plan = ds_ep.stream_plan(first, 2)
    self.assertEqual(show(first, plan, "epi"), [([], ["ArAT0(out)"], ["embed_gradNone(out)"])])

  def test_role_layouts(self):
    """What each role takes and gives: the partner state across its cuts, the entering microbatch's input, the
    leaving one's output, the refs it reads back and files -- a one-layer chunk at cp 1 forward and backward (into
    the backward's big: the partner state, dy of the entering microbatch, the leaving one's x and h and the entering
    one's h), chunk 0's embedding output filed as a residual, and at cp 2 the chunk input read back by the leaving
    microbatch's mix_post in big."""
    lay = ds_ep.stream_layout(*(lambda l: (l, ds_ep.stream_plan(l, 4)))(ds_ep.stream_fwd_list(("gdn",))))
    self.assertEqual(sorted(lay), sorted(ds_ep.STREAM_ROLES))
    hs = (("hn", 0), ("scores", 0))
    rs = (("routed", 0), ("shared_gate", 0), ("shared_mlp", 0))
    self.assertEqual(
        {r: (v.cross_in, v.cross_out, v.x_in, v.y_out, v.refs_in, v.refs_out, v.tags) for r, v in lay.items()},
        {
            "init": ((), hs, (("x", 0),), (), (), (("in", ("h", 0)),), (("in", "mb0"),)),
            "big": (
                hs,
                rs,
                (("x", 0),),
                (("x", 1),),
                (("out", ("h", 0)),),
                (("in", ("h", 0)),),
                (("out", "mb0"), ("in", "mb1")),
            ),
            "small": (
                rs,
                hs,
                (("x", 0),),
                (("x", 1),),
                (("out", ("h", 0)),),
                (("in", ("h", 0)),),
                (("out", "mb1"), ("in", "mb0")),
            ),
            "epi": (rs, (), (), (("x", 1),), (("out", ("h", 0)),), (), (("out", "mb1"),)),
        },
    )
    lst = ds_ep.stream_bwd_list(("gdn",))
    lay = ds_ep.stream_layout(lst, ds_ep.stream_plan(lst, 4))
    p = (("dx", 1), ("bhn", 0), ("bxg", 0), ("bsg", 0), ("dyg", 0))  # after DrCT: dy and the experts' VJP's inputs
    q = (("dx", 1), ("dhn", 0), ("dscores", 0))  # after DT: dy, dhn, dscores
    self.assertEqual(
        {r: (v.cross_in, v.cross_out, v.x_in, v.y_out, v.refs_in) for r, v in lay.items()},
        {
            "init": ((), p, (("dx", 1),), (), (("in", ("h", 0)),)),
            "big": (p, q, (("dx", 1),), (("dx", 0),), (("out", ("h", 0)), ("out", ("x", 0)), ("in", ("h", 0)))),
            "small": (q, p, (("dx", 1),), (("dx", 0),), (("out", ("h", 0)), ("out", ("x", 0)), ("in", ("h", 0)))),
            "epi": (q, (), (), (("dx", 0),), (("out", ("h", 0)), ("out", ("x", 0)))),
        },
    )
    self.assertTrue(all(not v.refs_out for v in lay.values()))  # the backward files nothing
    lst = ds_ep.stream_fwd_list(("gdn", "attn"), first=True)
    lay = ds_ep.stream_layout(lst, ds_ep.stream_plan(lst, 2))
    self.assertEqual(lay["init"].x_in, (("tok",),))
    self.assertEqual(lay["init"].refs_out, (("in", ("x", 0)), ("in", ("h", 0))))
    self.assertEqual(
        lay["big"].refs_out,
        (("out", ("x", 1)), ("out", ("h", 1)), ("in", ("x", 0)), ("in", ("h", 0)), ("in", ("x", 1)), ("in", ("h", 1))),
    )
    # the epilogue: its last segment, C_1, and the add, which reads h_1 back
    self.assertEqual((lay["epi"].refs_out, lay["epi"].refs_in), ((), (("out", ("h", 1)),)))
    self.assertEqual(lay["big"].refs_in, (("out", ("h", 0)),))
    lst = ds_ep.stream_fwd_list(("gdn",), cp=2)
    lay = ds_ep.stream_layout(lst, ds_ep.stream_plan(lst, 4))
    self.assertEqual(lay["init"].cross_out, (("mix_pre", 0), ("rule", 0)))
    self.assertEqual(lay["big"].refs_in, (("out", ("x", 0)),))  # mix_post of the leaving microbatch reads x_0 back
    lst = ds_ep.stream_fwd_list(("attn",), cp=2, cp_attn="kv_gather")
    lay = ds_ep.stream_layout(lst, ds_ep.stream_plan(lst, 4))
    self.assertEqual(lay["init"].cross_out, (("mix_pre", 0), ("gate", 0)))
    self.assertEqual(lay["big"].cross_out, (("routed", 0), ("shared_gate", 0), ("shared_mlp", 0)))

  def test_crossings_in_xin(self):
    """Each cut's crossing in xin, with the refs still to be read (h by reference) and without: big -> small 18 at
    Qwen3.8's dims (the routed experts' pre-combine output EP = 16, the shared expert's 1, h 1) and EP + 2 = 6 at the
    tiny dims -- each with g = 1 / emb more, the shared expert's gate logits, whose product the residual add takes
    (stream_fwd_list); init / small -> big 1.06 + h; the backward's big -> small 2.06 (dy, dhn, dscores), its init /
    small -> big 35.06 (the gathered tokens 16, their scores 1, dy gathered 16, hn, dy); and the live sets of
    split_layers' programs with whole microbatches for halves, barrier by barrier: a two-layer chunk's at Qwen3.8's
    dims (19.0 / 2.06, 18.0 / 19.0, 3.0 / 18.0, the local wrap 2.06 / 3.0 = 5.06, ..., the stage exit 3.0 / 18.0), a
    one-layer chunk's at the tiny dims (6.125 / 2.031, 6.0 / 6.125, 3.0 / 6.0), each + g where the shared expert's
    output is live."""

    def cut(lst, plan, role, size, refs):
      p = next(p for p in plan.programs if p.role == role)
      return sum(size(k) for _, k in ds_ep.stream_live_at(lst, plan, (p.last, 2), refs=refs))

    for size, ep, e, g in ((REAL_XIN, 16, 512 / 8192, 1 / 8192), (TINY_XIN, 4, 8 / 256, 1 / 256)):
      with self.subTest(ep=ep):
        lst = ds_ep.stream_fwd_list(("gdn",))
        plan = ds_ep.stream_plan(lst, 4)
        lay = ds_ep.stream_layout(lst, plan)
        self.assertEqual(cut(lst, plan, "big", size, True), ep + 2 + g)
        self.assertEqual(cut(lst, plan, "big", size, False), ep + 1 + g)
        self.assertEqual(sum(map(size, lay["big"].cross_out)), ep + 1 + g)
        self.assertEqual(cut(lst, plan, "init", size, True), 2 + e)
        self.assertEqual(cut(lst, plan, "small", size, False), 1 + e)
        self.assertEqual(sum(map(size, lay["init"].cross_out)), 1 + e)
        bl = ds_ep.stream_bwd_list(("gdn",))
        bp = ds_ep.stream_plan(bl, 4)
        self.assertEqual(cut(bl, bp, "big", size, False), 2 + e)
        self.assertEqual(cut(bl, bp, "small", size, False), 2 * ep + ep * e + 2)
        self.assertEqual(sum(map(size, ds_ep.stream_layout(bl, bp)["big"].cross_out)), 2 + e)
    # a two-layer chunk at Qwen3.8's dims, (gdn, attn) at cp 1: each barrier's live set of mb0 / mb1 -- but the last,
    # where split_layers' program still holds mb0's y, which a stream program has handed on
    g = 1 / 8192
    lst = ds_ep.stream_fwd_list(("gdn", "attn"))
    plan = ds_ep.stream_plan(lst, 2)
    two = [(19, 2.0625), (18 + g, 19), (3 + g, 18 + g), (2.0625, 3 + g), (19, 2.0625), (18 + g, 19), (3 + g, 18 + g)]
    for k, want in enumerate(two, start=1):
      live = ds_ep.stream_live_at(lst, plan, (k, 1))
      got = tuple(sum(REAL_XIN(key) for m, key in live if m == h) for h in (0, 1))
      self.assertEqual(got, want, f"barrier {k}")
    self.assertEqual(sum(REAL_XIN(key) for _, key in ds_ep.stream_live_at(lst, plan, (4, 1))), 5.0625 + g)
    # a one-layer chunk's barriers at the tiny dims (fsdp 1 x ep 4)
    g = 1 / 256
    lst = ds_ep.stream_fwd_list(("gdn",))
    plan = ds_ep.stream_plan(lst, 2)
    for k, want in enumerate([(6.125, 2.03125), (6 + g, 6.125), (3 + g, 6 + g)], start=1):
      live = ds_ep.stream_live_at(lst, plan, (k, 1))
      self.assertEqual(tuple(sum(TINY_XIN(key) for m, key in live if m == h) for h in (0, 1)), want, f"barrier {k}")

  def test_backward_writes_each_leaf_in_order(self):
    """The backward's weight-gradient segments (ErET, ArAT): one a slot at most, and each kind's of microbatch m runs
    a slot before m + 1's -- every leaf accumulates in microbatch order inside a program too (schedule.validate's fifo
    rule)."""
    for kinds in (("gdn",), ("gdn", "attn"), ("attn", "gdn", "gdn")):
      lst = ds_ep.stream_bwd_list(kinds)
      plan = ds_ep.stream_plan(lst, 6)
      at = collections.defaultdict(list)
      for k, sl in enumerate(plan.slots):
        dw = [(m, i) for m, i in sl.segs if lst.segs[i].dw]
        self.assertLessEqual(len(dw), 1, (kinds, k))
        for m, i in dw:
          at[(lst.segs[i].name, lst.segs[i].layer)].append((k, m))
      for seg, runs in at.items():
        self.assertEqual([m for _, m in runs], list(range(6)), (kinds, seg))
        self.assertEqual([k for k, _ in runs], sorted(k for k, _ in runs), (kinds, seg))

  def test_the_run_of_one(self):
    """stream_solo: a run of one microbatch -- its segments one a slot in list order, its glue where stream_plan puts
    it, one program it enters and leaves (StreamProgram.who 'one': nothing crosses, its entry comes in and its exit
    leaves); the backward's reads back every ref it does not write (the layers' inputs, the h stash, chunk 0's
    tokens) and files none; and each recompute ties its refs to the barrier of the slot before its own -- rr its h,
    ArAT its h and x -- but where nothing is before it (the program's first slot).  The forward's lists tie
    nothing."""
    lst = ds_ep.stream_bwd_list(("gdn", "attn"), first=True)
    plan = ds_ep.stream_solo(lst)
    self.assertEqual((plan.n, plan.n_micro, plan.off), (8, 1, (0,)))
    (prog,) = plan.programs
    self.assertEqual(
        (prog.role, prog.first, prog.last, prog.enters, prog.exits, prog.who),
        (ds_ep.STREAM_SOLO, 0, 7, 0, 0, {0: "one"}),
    )
    win = plan.window(prog)
    fmt = lambda ents: [f"{lst.segs[i].name}{lst.segs[i].layer}" for _, i in ents]  # noqa: E731
    self.assertEqual(
        [(fmt(s.head), fmt(s.segs), fmt(s.tail)) for s in win],
        [
            (["rr1"], ["DrCT1"], []),
            ([], ["ErET1"], []),
            ([], ["DT1"], []),
            ([], ["ArAT1"], []),
            (["rr0"], ["DrCT0"], []),
            ([], ["ErET0"], []),
            ([], ["DT0"], []),
            ([], ["ArAT0"], ["embed_gradNone"]),
        ],
    )
    self.assertTrue(all(w == "one" for s in win for w, _ in s.head + s.segs + s.tail))
    r = ds_ep.stream_layout(lst, plan)[ds_ep.STREAM_SOLO]
    self.assertEqual(
        (r.cross_in, r.cross_out, r.x_in, r.y_out, r.refs_out, r.tags),
        ((), (), (("dx", 2),), (), (), (("one", "mb0"),)),
    )
    self.assertEqual(r.refs_in, tuple(("one", k) for k in (("h", 0), ("h", 1), ("tok",), ("x", 0), ("x", 1))))
    ties = {k: sorted(key for _, i in win[k + 1].head + win[k + 1].segs for key in lst.segs[i].ties) for k in range(7)}
    self.assertEqual(
        {k: v for k, v in ties.items() if v}, {2: [("h", 1), ("x", 1)], 3: [("h", 0)], 6: [("h", 0), ("x", 0)]}
    )
    lst = ds_ep.stream_bwd_list(("attn",))
    r = ds_ep.stream_layout(lst, ds_ep.stream_solo(lst))[ds_ep.STREAM_SOLO]
    self.assertEqual((r.x_in, r.y_out, r.refs_in), ((("dx", 1),), (("dx", 0),), (("one", ("h", 0)), ("one", ("x", 0)))))
    for lst in self.lists().values():
      self.assertTrue(all(not s.ties for s in lst.segs))

  def test_cp_mixers_are_qwen_cp_mixers(self):
    """STREAM_CP_MIXERS lists qwen_cp_mixer's segments, engine and name, for each mixer (its list is built without
    tracing anything)."""
    for kind, cp_attn in ds_ep.STREAM_CP_MIXERS:
      scfg = dataclasses.replace(
          qcp_xla(layers=4, fsdp=1, ep=4, fsdp_collectives="xla"), cp=2, cp_attn=cp_attn or "ulysses"
      )
      w = {"attn": None} if kind == "attn" else {"gdn": None}
      got = [(e, n) for e, n, _ in ds_ep.qwen_cp_mixer(w, scfg)]
      self.assertEqual(got, [(e, n) for e, n, _, _ in ds_ep.STREAM_CP_MIXERS[(kind, cp_attn)]], (kind, cp_attn))

  def test_refusals(self):
    lst = ds_ep.stream_fwd_list(("gdn",))
    for M in (0, 1, 3, 5):
      with self.subTest(M=M), self.assertRaisesRegex(ValueError, f"an even number of microbatches, 2 or more .*not {M}"):
        ds_ep.stream_plan(lst, M)
    with self.assertRaisesRegex(ValueError, "alternates compute \\(T\\) and collectives \\(S\\)"):
      ds_ep.stream_plan(dataclasses.replace(lst, segs=lst.segs[:1] + lst.segs[2:]), 2)
    with self.assertRaisesRegex(ValueError, "lists of 2 segments or more, not 1"):
      ds_ep.stream_plan(dataclasses.replace(lst, segs=lst.segs[:1]), 2)
    bad = dataclasses.replace(
        lst, segs=tuple(dataclasses.replace(s, reads=(("hm", 0),)) if s.name == "D" else s for s in lst.segs)
    )
    with self.assertRaisesRegex(ValueError, "segment D \\(layer 0\\) reads \\('hm', 0\\), which nothing before it"):
      ds_ep.stream_layout(bad, ds_ep.stream_plan(bad, 2))
    with self.assertRaisesRegex(ValueError, "kind 'mla'"):
      ds_ep.stream_fwd_list(("mla",))
    with self.assertRaisesRegex(ValueError, "cp_attn must be one of"):
      ds_ep.stream_fwd_list(("attn",), cp=2)


def stream_chunk(cp=1, cp_attn=None, fsdp=1, ep=4, layers=(2, 3), first=False, M=4, rows=1, dtype=None, **kw):
  """`layers` of an 8-layer Q_TINY model (Q_CP's at cp > 1, sequences of CP_SEQ) as chunk 0 (`first`) or a middle
  chunk on one stage of fsdp x ep, `rows` rows a device a microbatch, fp32 (or `dtype`, the compute dtype) without
  MaxText -> (its unsplit ChunkPrograms, its stream one -- batch_split_mode 'stream' -- the compute weights, `M`
  microbatches' inputs (chunk 0's tokens) and seeds)."""
  sk = dict(fsdp=fsdp, ep=ep, fsdp_collectives="ppermute" if (fsdp, ep) == (2, 2) else "xla", **kw)
  if cp > 1:
    base = dataclasses.replace(qcp_xla(layers=8, **sk), cp=cp, cp_attn=cp_attn, cp_collectives="ppermute")
    seq = CP_SEQ
  else:
    base = qtiny_xla(layers=8, **sk)
    seq = 256
  if dtype is not None:
    base = dataclasses.replace(base, model=base.model.replace(dtype=dtype))
  stream = dataclasses.replace(base, batch_split=True, batch_split_mode="stream")
  mesh = dsp.stage_meshes(1, fsdp, ep)[0]
  mbs, row_len = rows * fsdp * ep, seq // cp
  layers = tuple(layers)
  ch = ds_ep.ChunkSpec(
      index=0 if first else 1,
      layers=layers,
      first=first,
      last=False,
      stage=0,
      kinds=ds_ep.layer_kinds(base.model, layers),
  )
  sp = ds_ep.StagePrograms(base, [ch], mesh)
  pu = ds_ep.ChunkPrograms(base, ch, mesh, mbs, row_len, mbs * row_len)
  ps = ds_ep.ChunkPrograms(stream, ch, mesh, mbs, row_len, mbs * row_len)
  wc = sp.gather(perturb_norms(sp.init(jax.random.key(0)), seed=1))[0]
  rng = np.random.default_rng(2)
  if first:
    sh = NamedSharding(mesh, P(ds_ep.FE, None))
    xs = [jax.device_put(rng.integers(0, base.model.vocab_size, (mbs, row_len)).astype(np.int32), sh) for _ in range(M)]
  else:
    xs = [
        act(mesh, rng.standard_normal((mbs, row_len, base.model.emb_dim)).astype(jnp.dtype(base.model.dtype)))
        for _ in range(M)
    ]
  seeds = [jax.device_put(jnp.int32(7 + 3 * m), NamedSharding(mesh, P())) for m in range(M)]
  return pu, ps, wc, xs, seeds


def run_stream(pr, wc, xs, seeds):
  """A run of len(xs) microbatches through `pr`'s stream programs one after another, as the step would issue them:
  each role's program (part('S', phase='F', role=)) on the partner state the one before handed on (donated), the
  entering microbatch's input, the refs it reads back -- a microbatch's own, filed by an earlier program, or its
  input x_0, which the step keeps -- and the seeds -> (ys {m: y}, refs {m: {key: value}}, the programs' names)."""
  fam = pr.build_stream()
  first = pr.ch.first
  plan = ds_ep.stream_plan(fam.lst, len(xs))
  refs = {m: ({} if first else {("x", 0): x}) for m, x in enumerate(xs)}
  ys, names, cross = {}, [], None
  for p in plan.programs:
    r = fam.roles[p.role]
    who = {"out": p.exits, "in": p.enters}
    prog = pr.program((ds_ep.pdesc("S", phase="F", role=p.role),))
    names.append(prog.__name__)
    args = [wc] + ([cross] if r.cross_in else []) + ([xs[p.enters]] if r.x_in else [])
    args += [tuple(refs[who[w]][k] for w, k in r.refs_in), tuple(seeds[who[w]] for w in r.who)]
    outs = list(prog(*args))
    if r.y_out:
      ys[p.exits] = outs.pop(0)
    if r.cross_out:
      cross = outs.pop(0)
    for (w, k), v in zip(r.refs_out, outs.pop(0), strict=True):
      refs[who[w]][k] = v
  return ys, refs, names


def unsplit_with_h(pr):
  """The unsplit forward of `pr`'s chunk (an unsplit ChunkPrograms) with each layer's h out too: fwd_body's and
  layer_fwd_counts' code -- (w, x, seed) -> (y, the layers' inputs, their h) -- whose y and inputs equal fwd's bit for
  bit (checked where it is used), so its h are the unsplit forward's."""
  scfg, ch = pr.scfg, pr.ch

  def body(w, x, seed):
    h = ds_ep.embed(w, x, scfg) if ch.first else x
    xs, hs = [], []
    for l, lid in enumerate(ch.layers):
      wl = ds_ep.layer_weights(w["layers"], l, ch.kinds)
      xs.append(h)
      a, hn = ds_ep.attention_part(wl, h, scfg)
      routed, _ = ds_ep._ring_moe(ds_ep.routed_tree(wl, scfg), hn, ds_ep._layer_key(lid, seed), scfg)
      h = (routed + ds_ep.shared_part(wl, hn, scfg)) + a
      hs.append(a)
    return h, tuple(xs), tuple(hs)

  a = pr.act_spec
  n = len(ch.layers)
  return jax.jit(
      jax.shard_map(
          body, mesh=pr.mesh, in_specs=(pr.wspec, pr._x_spec, P()), out_specs=(a, (a,) * n, (a,) * n), check_vma=False
      )
  )


def assert_same_bits(t, got, want, what):
  """Two arrays of one shape and dtype, bit for bit (their bytes; -0.0 and 0.0, or two NaNs, differ)."""
  got, want = np.asarray(got), np.asarray(want)
  t.assertEqual((got.shape, got.dtype), (want.shape, want.dtype), what)
  t.assertTrue(got.tobytes() == want.tobytes(), f"{what}: max |diff| {np.max(np.abs(got - want)):.3g}")


@testing.needs_devices(4)
class QwenStreamForward(unittest.TestCase):
  """A stream of whole microbatches through one chunk's forward (batch_split_mode 'stream'; ChunkPrograms.build_stream):
  a run of M microbatches as its M + 1 programs -- init, big and small a pair, the epilogue -- each handing the partner
  state on to the next, on CPU in fp32 without MaxText, held bit for bit (a) to the same zipper of segments traced as
  one program (stream_whole: every slot's barrier, no cut) and (b) to the unsplit chunk's fwd at the same flags --
  every microbatch's output, its residuals (fwd's res) and its stash (each layer's h, against the unsplit forward's,
  `unsplit_with_h`) -- under random routing, each microbatch with its own seed, its keys the unsplit ones; on
  one- and two-layer chunks of either mixer, chunk 0 and a middle chunk, cp 1 and cp 2 / 4 under ulysses and
  kv_gather, on fsdp 1 x ep 4 and fsdp 2 x ep 2.  And each program's structure: one barrier a slot, each microbatch's
  collectives under its parity's scope, the partner state donated, nothing else, its crossing in xin.  On every PR the
  structure and the refusals (test_structure, test_refusals: nothing compiles); every run, 23 s on one CPU core at the
  least (test_one_layer_chunks), is scheduled_only."""

  def check(self, M=4, **kw):
    pu, ps, wc, xs, seeds = stream_chunk(M=M, **kw)
    fam = ps.build_stream()
    ys, refs, names = run_stream(ps, wc, xs, seeds)
    c = ps.ch.index
    self.assertEqual(names, [f"sf{p.role}_c{c}" for p in ds_ep.stream_plan(fam.lst, M).programs])
    self.assertEqual(len(names), M + 1)
    wys, wrefs = ps.stream_whole(M)(wc, tuple(xs), tuple(seeds))
    ref = unsplit_with_h(pu)
    res_keys = [k for k in fam.ref_keys if k[0] == "x"]
    for m in range(M):
      at = (kw, m)
      assert_same_bits(self, ys[m], wys[m], f"{at} y against one program")
      for i, k in enumerate(fam.ref_keys):
        assert_same_bits(self, refs[m][k], wrefs[m][i], f"{at} {k} against one program")
      y_u, res_u = pu.fwd(wc, xs[m], seeds[m])
      y_r, xs_r, hs_r = ref(wc, xs[m], seeds[m])
      assert_same_bits(self, y_r, y_u, f"{at} the reference's y against fwd")
      assert_same_bits(self, ys[m], y_u, f"{at} y against fwd")
      self.assertEqual(len(res_keys), len(res_u))
      for k, v in zip(res_keys, res_u):
        assert_same_bits(self, refs[m][k], v, f"{at} {k} against fwd's res")
        assert_same_bits(self, xs_r[k[1]], v, f"{at} the reference's {k} against fwd's res")
      for l, h in enumerate(hs_r):
        assert_same_bits(self, refs[m][("h", l)], h, f"{at} h_{l} against the unsplit forward's")
    return ps, fam

  # PR-time cover: test_structure (the role programs of a Gated DeltaNet chunk at cp 1 and 2, traced) and test_refusals
  @pytest.mark.scheduled_only
  def test_one_layer_chunks(self):
    """A Gated DeltaNet chunk at M = 4 (init, big, small, big, epilogue) and the attention one at M = 2 (init, big,
    epilogue), cp 1 on fsdp 1 x ep 4; the crossings in xin from the traced avals: into big hn and the scores, 1 + E /
    emb = 1.03; out of big the routed experts' pre-combine output, the shared expert's MLP and gate logits, EP + 1 + 1 /
    emb = 5.004 (with h, by reference, EP + 2)."""
    ps, fam = self.check(layers=(2,))
    xin = ps._act_local()[1].itemsize * math.prod(ps._act_local()[0])
    self.assertEqual(
        {r: b / xin for r, b in fam.cross_bytes.items()},
        {"init": 1 + 8 / 256, "big": 4 + 1 + 1 / 256, "small": 1 + 8 / 256, "epi": 0},
    )
    self.assertEqual((fam.ref_keys, fam.ref_bytes), ((("h", 0),), xin))
    self.check(M=2, layers=(3,))

  @pytest.mark.scheduled_only
  def test_two_layer_chunks(self):
    """[GDN, attention] and [attention, GDN] middle chunks at M = 4 and 6, chunk 0 (its embedding as glue, its output
    filed with the residuals) at M = 2, and top-k routing, cp 1 on fsdp 1 x ep 4."""
    self.check(layers=(2, 3))
    self.check(M=6, layers=(3, 4))
    ps, fam = self.check(M=2, layers=(0, 1), first=True)
    self.assertEqual(fam.ref_keys, (("x", 0), ("x", 1), ("h", 0), ("h", 1)))
    self.check(M=2, layers=(2, 3), random_routing=False)

  @pytest.mark.scheduled_only
  def test_cp2(self):
    """cp 2 on fsdp 1 x ep 4 (two CP groups a ring): [GDN, attention] under ulysses and kv_gather, chunk 0 under
    ulysses; the kept rule, gate and offset cross the cuts with the CP segments' outputs."""
    ps, fam = self.check(cp=2, cp_attn="ulysses", layers=(2, 3))
    self.assertEqual(fam.roles["init"].cross_out, (("mix_pre", 0), ("rule", 0)))
    # the delta rule's RuleMeta crosses as a static layout constant of the wire, not an argument
    self.assertTrue(any(lf[0] == "s" and isinstance(lf[1], q_gdn.RuleMeta) for lf in fam.wires["init"].leaves))
    self.check(cp=2, cp_attn="kv_gather", layers=(3, 4))
    self.check(M=2, cp=2, cp_attn="ulysses", layers=(0, 1), first=True)

  @pytest.mark.scheduled_only
  def test_cp4(self):
    """cp 4 on fsdp 1 x ep 4, a CP group the ring: [GDN, attention] under ulysses (14 segments: split_layers' 14
    barriers), [attention, GDN] under kv_gather (the attention's gate crossing into big beside its mix_pre's q, k,
    v)."""
    ps, fam = self.check(cp=4, cp_attn="ulysses", layers=(2, 3))
    self.assertEqual(fam.lst.n, 14)
    ps, fam = self.check(cp=4, cp_attn="kv_gather", layers=(3, 4))
    self.assertEqual(fam.roles["init"].cross_out, (("mix_pre", 0), ("gate", 0)))

  @pytest.mark.scheduled_only
  def test_fsdp2_ep2(self):
    """fsdp 2 x ep 2 (the EP collectives as permutes of one peer): [GDN, attention] at cp 1, M = 4; at cp 2 under
    ulysses (a CP group an 'expert' pair) at M = 2, and a gated attention chunk under kv_gather at M = 6."""
    self.check(fsdp=2, ep=2, layers=(2, 3))
    self.check(M=2, fsdp=2, ep=2, cp=2, cp_attn="ulysses", layers=(2, 3))
    self.check(M=6, fsdp=2, ep=2, cp=2, cp_attn="kv_gather", layers=(3,))

  def test_structure(self):
    """The role programs as traced: one optimization barrier a slot (init 1, big n - 1, small 1, epilogue 1); each
    microbatch's EP collectives under its parity's scope (big: mb0's all-gather and reduce-scatter beside mb1's
    all-gather; small: mb1's reduce-scatter), and its CP exchanges at cp 2; the partner state donated, the input, the
    refs and the seeds not; the arguments `stream_avals` gives.  Nothing compiles."""
    for cp, cp_attn in ((1, None), (2, "ulysses")):
      with self.subTest(cp=cp):
        _, ps, *_ = stream_chunk(cp=cp, cp_attn=cp_attn, layers=(2,), M=2)
        fam = ps.build_stream()
        n = fam.lst.n
        text = {}
        for role, slots in (("init", 1), ("big", n - 1), ("small", 1), ("epi", 1)):
          desc = (ds_ep.pdesc("S", phase="F", role=role),)
          part = ps.part("S", phase="F", role=role)
          self.assertEqual(part.donate, (1,) if role != "init" else (), role)
          self.assertEqual(fam.args(role)[part.donate[0]] if part.donate else None, "cross" if role != "init" else None)
          traced = ps.program(desc).trace(*ps.stream_avals(role))
          self.assertEqual(_count_eqns(traced.jaxpr, "optimization_barrier"), slots, role)
          text[role] = traced.lower().as_text(debug_info=True)
        self.assertEqual(
            {
                s
                for s in ("ep_all_gather/mb0", "ep_all_gather/mb1", "ep_reduce_scatter/mb0", "ep_reduce_scatter/mb1")
                if s in text["big"]
            },
            {"ep_all_gather/mb0", "ep_all_gather/mb1", "ep_reduce_scatter/mb0"},
        )
        self.assertIn("ep_reduce_scatter/mb1", text["small"])
        self.assertNotIn("ep_all_gather", text["small"])
        if cp > 1:
          for tag in ("mb0", "mb1"):
            self.assertIn(f"cp_gdn_state/{tag}", text["big"])
          self.assertIn("cp_gdn_halo/mb0", text["init"])

  def test_refusals(self):
    """build_stream on a chunk it does not build -- a config of another mode, the fused last chunk -- or of a phase
    it does not know, and part('S') with an option it does not take, or a role the backward does not build.  Nothing
    compiles."""
    pu, ps, *_ = stream_chunk(layers=(2,), M=2)
    with self.assertRaisesRegex(ValueError, "stream programs are batch_split_mode 'stream''s \\(got 'intra'\\)"):
      pu.build_stream()
    scfg = ps.scfg
    last = ds_ep.ChunkSpec(
        index=3, layers=(6, 7), first=False, last=True, stage=0, kinds=ds_ep.layer_kinds(scfg.model, (6, 7))
    )
    lp = ds_ep.ChunkPrograms(scfg, last, ps.mesh, 4, 256, 1024)
    for phase in ("F", "B"):
      with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "chunk 3 is the last: .* stream is not built"):
        lp.build_stream(phase)
    with self.assertRaisesRegex(ValueError, "stream phase must be 'F' \\(the forward\\) or 'B' .*, got 'A'"):
      ps.build_stream("A")
    with self.assertRaisesRegex(ValueError, "takes phase and role, and the backward's acc and table, not \\['stash'\\]"):
      ps.part("S", phase="F", role="big", stash="lite")
    with self.assertRaisesRegex(ValueError, "a forward stream part .* takes phase and role only, not \\['acc'\\]"):
      ps.part("S", phase="F", role="big", acc=True)
    with self.assertRaisesRegex(ValueError, "the stream backward's programs built are a run of one's \\('solo'\\)"):
      ps.part("S", phase="B", role="big")
    with self.assertRaisesRegex(ValueError, "stream phase must be 'F' \\(the forward\\) or 'B' .*, got 'A'"):
      ps.part("S", phase="A", role="big")
    with self.assertRaisesRegex(ValueError, "stream role must be one of"):
      ps.part("S", phase="F", role="middle")
    with self.assertRaisesRegex(ValueError, "phase and role name a stream part's program \\('S'\\), not a 'F'"):
      ps.part("F", phase="F")


def solo_refs(fam, first, x, refs):
  """A microbatch's refs as the backward's run of one reads them back (its solo role's refs_in, in order): its
  forward's `refs` ({key: value}: the layers' inputs x_l and the h stash) and its chunk input `x`, which the step
  keeps -- x_0, or chunk 0's tokens."""
  got = {**refs, (("tok",) if first else ("x", 0)): x}
  return tuple(got[k] for _, k in fam.roles[ds_ep.STREAM_SOLO].refs_in)


def unsplit_stash(pu, wc, xs, seeds):
  """Each microbatch's refs as the unsplit forward of `pu`'s chunk gives them -> [{key: value}]: its layers' inputs and
  each layer's h (`unsplit_with_h`, whose layer inputs are fwd's residuals bit for bit: QwenStreamForward)."""
  ref = unsplit_with_h(pu)
  out = []
  for x, seed in zip(xs, seeds):
    _, xs_r, hs_r = ref(wc, x, seed)
    out.append({**{("x", l): v for l, v in enumerate(xs_r)}, **{("h", l): v for l, v in enumerate(hs_r)}})
  return out


def run_solos(pr, wc, dys, refs, seeds):
  """Each microbatch's backward through `pr`'s chunk as a run of one (part('S', phase='B', role='solo')), one after
  another as the step would issue them -- the first the chunk's first gradient write, each later one accumulating
  into the accumulator the one before gave (donated) -- on its cotangent of `dys` and its refs (solo_refs) -> (dxs,
  gacc, the programs' names)."""
  gacc, dxs, names = None, [], []
  for m, dy in enumerate(dys):
    prog = pr.program((ds_ep.pdesc("S", phase="B", role=ds_ep.STREAM_SOLO, acc=gacc is not None),))
    names.append(prog.__name__)
    out = prog(wc, act(pr.mesh, dy), refs[m], *(() if gacc is None else (gacc,)), (seeds[m],))
    dxs += [] if pr.ch.first else [out[0]]
    gacc = out[-1]
  return dxs, gacc, names


def unsplit_bwds(pr, wc, xs, dys, seeds):
  """The same microbatches through `pr`'s unsplit backward, one after another: fwd for the residuals, then bwd, then
  bwda -> (dxs, gacc)."""
  gacc, dxs = None, []
  for m, dy in enumerate(dys):
    _, res = pr.fwd(wc, xs[m], seeds[m])
    if gacc is None:
      out = pr.bwd(wc, xs[m], res, act(pr.mesh, dy), seeds[m])
    else:
      out = pr.bwda(wc, xs[m], res, act(pr.mesh, dy), gacc, seeds[m])
    dxs += [] if pr.ch.first else [out[0]]
    gacc = out[-1]
  return dxs, gacc


def assert_same_trees(t, got, want, what):
  """Two trees of arrays, leaf for leaf bit for bit (`assert_same_bits`)."""
  for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(got)[0], jax.tree.leaves(want), strict=True):
    assert_same_bits(t, a, b, f"{what} {jax.tree_util.keystr(path)}")


def gradient_errors(dxs, gacc, wdxs, wgacc):
  """A backward's (dxs, gacc) against another's -> (each dx's L2-rel error, [(L2-rel error, path)] of the gradient's
  leaves worst first, the gradient's sum of squares' relative error)."""
  got, want = summed_gacc(gacc), summed_gacc(wgacc)
  rows, _, _ = tree_errors(got, want)
  sq = lambda t: sum(float(np.sum(np.square(x))) for x in jax.tree.leaves(t))  # noqa: E731
  return [l2_rel(a, b) for a, b in zip(dxs, wdxs, strict=True)], rows, abs(sq(got) - sq(want)) / sq(want)


def report_errors(t, what, dx_err, rows, sq_err, bounds=None):
  """Print a backward's worst errors against the unsplit one's -- dx, a decay leaf, any other leaf, the sum of
  squares -- and hold them to `bounds` (dx, leaf, decay leaf, sum of squares; default the fp32 ones,
  against_monolith's) -> the worst (dx, leaf, decay leaf)."""
  b_dx, b_leaf, b_decay, b_sq = bounds or (FP32_LEAF, FP32_LEAF, FP32_DECAY, 1e-4)
  decay = [r for r in rows if r[1].endswith(DECAY_LEAVES)]
  rest = [r for r in rows if not r[1].endswith(DECAY_LEAVES)]
  worst = (max(dx_err, default=0.0), rest[0][0], decay[0][0] if decay else 0.0)
  print(
      f"{what}: worst dx {worst[0]:.3g}; worst leaf {rest[0][0]:.3g} at {rest[0][1]}"
      + (f", of the decay leaves {decay[0][0]:.3g} at {decay[0][1]}" if decay else "")
      + f"; sumsq rel {sq_err:.2g}"
  )
  for e in dx_err:
    t.assertLess(e, b_dx, f"{what}: dx rel err {e:.3g}")
  for e, path in rows:
    t.assertLess(e, b_decay if path.endswith(DECAY_LEAVES) else b_leaf, f"{what} {path}: rel err {e:.3g}")
  t.assertLess(sq_err, b_sq, what)
  return worst


@testing.needs_devices(4)
class QwenStreamBackward(unittest.TestCase):
  """A microbatch's backward through one chunk as a stream runs it (batch_split_mode 'stream';
  ChunkPrograms.build_stream('B')), each layer's just in time from the forward's stash -- the norm and router again
  from h, the dispatch again beside the combine's transpose, the experts' VJP, the dispatch's transpose, the norm and
  router's VJP and the mixer's from x -- as a run of one (part('S', phase='B', role='solo')), on CPU in fp32 without
  MaxText.  A run of M microbatches goes forward through the stream's programs (QwenStreamForward), and backward one
  after another through the run of one, reading back the refs the forward filed, the first a first gradient write
  and the rest accumulating -- held (a) to the same backwards in ONE program (stream_solos) fed the unsplit forward's
  stash, bit for bit: the stash filed and read back, every leaf accumulated in microbatch order across programs as
  inside one; and (b) to the unsplit chunk's bwd / bwda at the same flags on the same cotangents -- every dx, every
  gradient leaf to against_monolith's bounds (1e-4 L2-rel, the decay leaves 5e-4) and the gradient's sum of squares
  to 1e-4: the decomposed VJP sums in other orders, so not bit for bit -- under random routing, the unsplit keys.  On
  one- and two-layer chunks of either mixer, chunk 0 and a middle chunk, cp 1 and cp 2 / 4 under ulysses and
  kv_gather, fsdp 1 x ep 4 and fsdp 2 x ep 2, top-k routing too; bf16; megablox's in-place dW; chunk 0 to the last
  chunk in a row, where the loss is.  And each program's structure, and its temporaries against the unsplit bwd's.
  The worst errors measured (2026-12-10) of a chunk alone: dx 6.7e-8, a leaf 7.2e-7, a decay leaf 5.3e-5; of chunks in
  a row, dx handed on: dx 3.5e-7, a leaf 8.6e-7.  On every PR the structure and the refusals (test_structure,
  test_refusals: nothing compiles); every run, 50 s on one CPU core at the least (test_one_layer_chunks), is
  scheduled_only."""

  def check(self, M=2, bounds=None, **kw):
    """-> (the stream ChunkPrograms, its backward's StreamFamily, the worst (dx, leaf, decay leaf) errors against the
    unsplit backward)."""
    pu, ps, wc, xs, seeds = stream_chunk(M=M, **kw)
    fam = ps.build_stream("B")
    first, c = ps.ch.first, ps.ch.index
    ys, frefs, _ = run_stream(ps, wc, xs, seeds)
    rng = np.random.default_rng(3)
    dys = [rng.standard_normal(np.shape(ys[m])).astype(jnp.dtype(ps.scfg.model.dtype)) for m in range(M)]
    refs = [solo_refs(fam, first, xs[m], frefs[m]) for m in range(M)]
    dxs, gacc, names = run_solos(ps, wc, dys, refs, seeds)
    self.assertEqual(names, [f"sbsolo_c{c}"] + [f"sbasolo_c{c}"] * (M - 1))
    stash = [solo_refs(fam, first, xs[m], s) for m, s in enumerate(unsplit_stash(pu, wc, xs, seeds))]
    wdxs, wgacc = ps.stream_solos(M)(wc, tuple(act(ps.mesh, d) for d in dys), tuple(stash), tuple(seeds))
    for m in range(len(dxs)):
      assert_same_bits(self, dxs[m], wdxs[m], f"{kw} dx_{m} against one program")
    assert_same_trees(self, gacc, wgacc, f"{kw} gacc against one program")
    udxs, ugacc = unsplit_bwds(ps, wc, xs, dys, seeds)
    worst = report_errors(self, str(kw), *gradient_errors(dxs, gacc, udxs, ugacc), bounds=bounds)
    return ps, fam, worst

  # PR-time cover: test_structure (the run of one of a [GDN, attention] chunk at cp 1 and 2, traced) and test_refusals
  @pytest.mark.scheduled_only
  def test_one_layer_chunks(self):
    """A Gated DeltaNet chunk and a gated attention one, cp 1 on fsdp 1 x ep 4, M = 2: dx_1 enters, dx_0 leaves, and
    the backward reads back h_0 and x_0 (the chunk input)."""
    ps, fam, _ = self.check(layers=(2,))
    self.assertEqual(fam.ref_keys, (("h", 0), ("x", 0)))
    self.assertEqual(fam.ref_bytes, 2 * ps._act_local()[1].itemsize * math.prod(ps._act_local()[0]))
    self.check(layers=(3,))

  @pytest.mark.scheduled_only
  def test_two_layer_chunks(self):
    """[GDN, attention] and [attention, GDN] middle chunks at M = 4 and 2, chunk 0 (its embedding's gradient the exit's
    glue, its tokens a ref) at M = 2 -- the one-hot embedding's, and the gather's (iota_embed off: its rows written
    first as a table, then added into the accumulator, TableRows) -- and top-k routing, cp 1 on fsdp 1 x ep 4."""
    self.check(M=4, layers=(2, 3))
    self.check(layers=(3, 4))
    _, fam, _ = self.check(layers=(0, 1), first=True)
    self.assertEqual(fam.ref_keys, (("h", 0), ("h", 1), ("tok",), ("x", 0), ("x", 1)))
    self.check(layers=(0, 1), first=True, iota_embed=False)
    self.check(layers=(2, 3), random_routing=False)

  @pytest.mark.scheduled_only
  def test_cp2(self):
    """cp 2 on fsdp 1 x ep 4: [GDN, attention] under ulysses, [attention, GDN] under kv_gather, chunk 0 under
    ulysses -- the mixer's CP exchanges and their transposes inside ArAT."""
    self.check(layers=(2, 3), cp=2, cp_attn="ulysses")
    self.check(layers=(3, 4), cp=2, cp_attn="kv_gather")
    self.check(layers=(0, 1), cp=2, cp_attn="ulysses", first=True)

  @pytest.mark.scheduled_only
  def test_cp4(self):
    """cp 4 on fsdp 1 x ep 4, a CP group the ring: [GDN, attention] under ulysses, [attention, GDN] under kv_gather."""
    self.check(layers=(2, 3), cp=4, cp_attn="ulysses")
    self.check(layers=(3, 4), cp=4, cp_attn="kv_gather")

  @pytest.mark.scheduled_only
  def test_fsdp2_ep2(self):
    """fsdp 2 x ep 2: [GDN, attention] at cp 1, and with the EP collectives as permutes of one peer (ep_collectives
    'ppermute': the dispatch's and the combine's _ag2 / _rs2, JAX transposing them); at cp 2 [GDN, attention] under
    ulysses and a gated attention chunk under kv_gather."""
    self.check(layers=(2, 3), fsdp=2, ep=2)
    self.check(layers=(2, 3), fsdp=2, ep=2, ep_collectives="ppermute")
    self.check(layers=(2, 3), fsdp=2, ep=2, cp=2, cp_attn="ulysses")
    self.check(layers=(3,), fsdp=2, ep=2, cp=2, cp_attn="kv_gather")

  @pytest.mark.scheduled_only
  def test_bf16(self):
    """bf16 compute (fp32 accumulators), a [GDN, attention] middle chunk and chunk 0, cp 1: the forward is the
    unsplit one bit for bit, so the stash is, but XLA:CPU's excess precision rounds the unsplit bwd's recompute of
    each layer apart from that forward, so against it every dx to 5e-3 L2-rel and every leaf to 3e-2, the sum of
    squares to 1e-2 (measured 1.1e-3 and 1.8e-2; with --xla_allow_excess_precision=false 6e-6 and 2.1e-4)."""
    bounds = (5e-3, 3e-2, 3e-2, 1e-2)
    self.check(layers=(2, 3), dtype=jnp.bfloat16, bounds=bounds)
    self.check(layers=(0, 1), first=True, dtype=jnp.bfloat16, bounds=bounds)

  @pytest.mark.scheduled_only
  def test_inplace_dw(self):
    """megablox's in-place dW (megablox_inplace_dw 'on': ChunkPrograms.inplace_dw): the accumulating run of one's
    routed experts' dW kernels start from its accumulator's blocks of their own layer (all 6 of a [GDN, attention]
    chunk's take a start; none of the first write's, which has no accumulator).  Top-k routing, fp32, from a random
    accumulator: its routed experts' leaves are the first write's dW added to that accumulator in fp32, bit for bit
    (one rounding either way), every other leaf to 1e-6 of its largest magnitude (measured 1.1e-8, A_log), and dx and
    every leaf are the unsplit bwda's (in place too) to the fp32 bounds."""
    kw = dict(gmm_impl="megablox", megablox_inplace_dw="on", random_routing=False, layers=(2, 3), M=1)
    pu, ps, wc, xs, seeds = stream_chunk(**kw)
    self.assertTrue(ps.inplace_dw and ps._stream_acc.inplace)
    fam = ps.build_stream("B")
    (refs,) = [solo_refs(fam, False, xs[0], s) for s in unsplit_stash(pu, wc, xs, seeds)]
    y, res = ps.fwd(wc, xs[0], seeds[0])
    dy = np.random.default_rng(3).standard_normal(np.shape(y)).astype(np.float32)
    g_av = ps.stream_avals(ds_ep.STREAM_SOLO, "B", acc=True)[3]
    rng = np.random.default_rng(4)
    g0 = jax.tree.map(lambda a: 1e-2 * rng.standard_normal(a.shape).astype(np.float32), g_av)
    on = lambda: jax.tree.map(lambda a, s: jax.device_put(a, s.sharding), g0, g_av)  # noqa: E731
    sb = ps.program((ds_ep.pdesc("S", phase="B", role=ds_ep.STREAM_SOLO),))
    sba = ps.program((ds_ep.pdesc("S", phase="B", role=ds_ep.STREAM_SOLO, acc=True),))
    starts, named_gmm = [], ds_ep.named_gmm

    def started(*a, dw0=None, **k):  # each routed grouped matmul as traced: does its dW kernel take a start?
      starts.append(dw0 is not None)
      return named_gmm(*a, dw0=dw0, **k)

    with mock.patch.object(ds_ep, "named_gmm", started):
      _, first = sb(wc, act(ps.mesh, dy), refs, (seeds[0],))
      self.assertEqual(starts, [False] * 6)
      starts.clear()
      dx, got = sba(wc, act(ps.mesh, dy), refs, on(), (seeds[0],))
      self.assertEqual(starts, [True] * 6)
    routed = 0
    flat = jax.tree_util.tree_flatten_with_path(got)[0]
    for (path, a), d, g in zip(flat, jax.tree.leaves(first), jax.tree.leaves(g0), strict=True):
      want, name = (g + np.asarray(d)).astype(np.float32), jax.tree_util.keystr(path)
      if ROUTED_EXPERT_LEAF.search(name):
        routed += 1
        assert_same_bits(self, a, want, name)
      else:
        self.assertLessEqual(float(np.max(np.abs(np.asarray(a) - want))), 1e-6 * float(np.max(np.abs(want))), name)
    self.assertEqual(routed, 6)
    udx, ugacc = ps.bwda(wc, xs[0], res, act(ps.mesh, dy), on(), seeds[0])
    report_errors(self, "in place", *gradient_errors([dx], got, [udx], ugacc))

  @pytest.mark.scheduled_only
  def test_chunks_in_a_row(self):
    """Chunk 0, a middle chunk and the fused last chunk on one fsdp 1 x ep 4 mesh, M = 2: the first two forward through
    their stream programs and backward through their runs of one, the last through its unsplit fb / fba (the loss, and
    each microbatch's dy for the chunk before), dx handed from chunk to chunk -- against the same chunks through their
    unsplit programs: the loss and the last chunk's gradient bit for bit (the stream's forward is the unsplit one's),
    every other leaf to the fp32 bounds (measured: the loss's difference 0, chunk 1's dx 3.5e-7, the worst leaf 8.6e-7,
    a decay leaf 4.4e-5)."""
    base = qtiny_xla(layers=8, fsdp=1, ep=4, fsdp_collectives="xla")
    stream = dataclasses.replace(base, batch_split=True, batch_split_mode="stream")
    mesh, M, mbs, seq = dsp.stage_meshes(1, 1, 4)[0], 2, 4, 256
    chunks = [
        ds_ep.ChunkSpec(index=c, layers=ls, first=c == 0, last=c == 2, stage=0, kinds=ds_ep.layer_kinds(base.model, ls))
        for c, ls in enumerate(((0, 1), (2, 3), (4, 5)))
    ]
    sp = ds_ep.StagePrograms(base, chunks, mesh)
    wcs = sp.gather(perturb_norms(sp.init(jax.random.key(0)), seed=1))
    prs = [ds_ep.ChunkPrograms(stream, ch, mesh, mbs, seq, mbs * seq) for ch in chunks]
    rng = np.random.default_rng(2)
    tok_sh = NamedSharding(mesh, P(ds_ep.FE, None))
    toks = lambda: [  # noqa: E731
        jax.device_put(rng.integers(0, base.model.vocab_size, (mbs, seq)).astype(np.int32), tok_sh) for _ in range(M)
    ]
    xs, tgts = toks(), toks()
    seeds = [jax.device_put(jnp.int32(7 + 3 * m), NamedSharding(mesh, P())) for m in range(M)]

    def last_chunk(ys):
      gacc, lacc, dys = None, None, []
      for m in range(M):
        if gacc is None:
          dy, gacc, lacc = prs[2].fb(wcs[2], ys[m], tgts[m], seeds[m])
        else:
          dy, gacc, lacc = prs[2].fba(wcs[2], ys[m], tgts[m], gacc, lacc, seeds[m])
        dys.append(dy)
      return dys, gacc, float(jnp.sum(lacc))

    # the stream programs, and the unsplit ones
    ys0, refs0, _ = run_stream(prs[0], wcs[0], xs, seeds)
    ys1, refs1, _ = run_stream(prs[1], wcs[1], [ys0[m] for m in range(M)], seeds)
    dys, g2, loss = last_chunk([ys1[m] for m in range(M)])
    fam = [pr.build_stream("B") for pr in prs[:2]]
    dx1, g1, _ = run_solos(prs[1], wcs[1], dys, [solo_refs(fam[1], False, ys0[m], refs1[m]) for m in range(M)], seeds)
    _, g0, _ = run_solos(prs[0], wcs[0], dx1, [solo_refs(fam[0], True, xs[m], refs0[m]) for m in range(M)], seeds)
    uys0 = [prs[0].fwd(wcs[0], x, s)[0] for x, s in zip(xs, seeds)]
    uys1 = [prs[1].fwd(wcs[1], y, s)[0] for y, s in zip(uys0, seeds)]
    udys, ug2, uloss = last_chunk(uys1)
    udx1, ug1 = unsplit_bwds(prs[1], wcs[1], uys0, udys, seeds)
    _, ug0 = unsplit_bwds(prs[0], wcs[0], xs, udx1, seeds)
    print(f"chunks in a row: loss {loss!r} unsplit {uloss!r}")
    self.assertEqual(loss, uloss)
    assert_same_trees(self, g2, ug2, "the last chunk's gradient")
    report_errors(self, "chunk 1", *gradient_errors(dx1, g1, udx1, ug1))
    report_errors(self, "chunk 0", *gradient_errors([], g0, [], ug0))

  @pytest.mark.scheduled_only
  def test_table_storage(self):
    """Chunk 0's run of one with its embedding table in w in its storage layout (table 'storage', as a 'B' part takes
    it: ds_ep_pipeline --embed-bwd storage), the gather's embedding (iota_embed off): the gradient is the one with the
    compute table's, bit for bit -- the table is never read, its gradient's rows taking the compute table's (shape,
    dtype) statically."""
    pu, ps, wc, xs, seeds = stream_chunk(layers=(0, 1), first=True, M=1, iota_embed=False)
    fam = ps.build_stream("B")
    (refs,) = [solo_refs(fam, True, xs[0], s) for s in unsplit_stash(pu, wc, xs, seeds)]
    dy = np.random.default_rng(3).standard_normal(ps.act_aval.shape).astype(np.float32)
    spec = ps.wspec_of("storage")[0]["token_embedder"]["embedding"]
    table = jax.device_put(np.asarray(wc["token_embedder"]["embedding"]), NamedSharding(ps.mesh, spec))
    w_st = dict(wc, token_embedder={"embedding": table})
    outs = []
    for w, table_kw in ((wc, {}), (w_st, dict(table="storage"))):
      prog = ps.program((ds_ep.pdesc("S", phase="B", role=ds_ep.STREAM_SOLO, **table_kw),))
      outs.append(prog(w, act(ps.mesh, dy), refs, (seeds[0],)))
    assert_same_trees(self, outs[1], outs[0], "table 'storage'")
    with self.assertRaisesRegex(ValueError, "table 'storage' .*: chunk 1 holds no embedding table"):
      stream_chunk(layers=(2,), M=1)[1].part("S", phase="B", role=ds_ep.STREAM_SOLO, table="storage")

  def test_structure(self):
    """The run of one as traced, a [GDN, attention] chunk at cp 1 and cp 2: one optimization barrier a slot, 4 a layer
    at every cp; a layer's EP collectives -- the dispatch's two all-gathers again, the combine's transpose (an
    all-gather), the dispatch's transpose (two reduce-scatters) -- and no combine: the unsplit bwd's VJP traces one
    more reduce-scatter a layer, the combine's, which nothing reads; under the microbatch's scope (mb0, its run's
    first), the CP exchanges of the mixer's recompute and their transposes too; the mixer's forward traced once a
    layer, in ArAT's VJP; the refs each recompute reads passed through the barrier of the slot before its own (rr's
    h, ArAT's h and x; Seg.ties); dy and the accumulator donated, the refs not.  Nothing compiles."""
    for cp, cp_attn in ((1, None), (2, "ulysses")):
      with self.subTest(cp=cp):
        _, ps, *_ = stream_chunk(cp=cp, cp_attn=cp_attn, layers=(2, 3), M=1)
        fam = ps.build_stream("B")
        r, L = fam.roles[ds_ep.STREAM_SOLO], 2
        mixers = (
            ((q_gdn, "gated_delta_net"), (ds_ep.q_attention, "gated_attention"))
            if cp == 1
            else ((ds_ep.q_gdn_cp, "gdn_pre"), (ds_ep.q_attention, "attention_pre"))
        )
        calls = collections.Counter()

        def counted(mod, name):
          f = getattr(mod, name)
          return mock.patch.object(mod, name, lambda *a, **k: calls.update([name]) or f(*a, **k))

        avals = ps.stream_avals(ds_ep.STREAM_SOLO, "B")
        with counted(*mixers[0]), counted(*mixers[1]):
          traced = ps.program((ds_ep.pdesc("S", phase="B", role=ds_ep.STREAM_SOLO),)).trace(*avals)
        self.assertEqual(dict(calls), {mixers[0][1]: 1, mixers[1][1]: 1})
        jaxpr = traced.jaxpr
        self.assertEqual(_count_eqns(jaxpr, "optimization_barrier"), 4 * L)
        self.assertEqual(_count_eqns(jaxpr, "all_gather"), 3 * L)
        self.assertEqual(_count_eqns(jaxpr, "reduce_scatter"), 2 * L)
        self.assertEqual(_count_eqns(ps.bwd.trace(*ps._part_avals("B")).jaxpr, "reduce_scatter"), 3 * L)
        text = traced.lower().as_text(debug_info=True)
        scopes = ["ep_all_gather/mb0/", "transpose(ep_reduce_scatter)/mb0/", "transpose(ep_all_gather)/mb0/"]
        if cp > 1:
          scopes += [
              f"{t}/mb0/" for c in ("cp_gdn_state", "cp_ulysses_qkv") for t in (f"jvp({c})", f"transpose(jvp({c}))")
          ]
        for s in scopes:
          self.assertIn(s, text, s)
        (sm,) = [e for e in jaxpr.eqns if e.primitive.name == "shard_map"]
        body, n_w = sm.params["jaxpr"], len(jax.tree.leaves(avals[0]))
        var = {k: body.invars[sm.invars.index(jaxpr.invars[n_w + 1 + j])] for j, (_, k) in enumerate(r.refs_in)}
        tied = set()
        for slot, eqn in enumerate(e for e in body.eqns if e.primitive.name == "optimization_barrier"):
          for k, v in var.items():
            if v in eqn.invars:
              tied.add((k, slot))
              var[k] = eqn.outvars[eqn.invars.index(v)]
        self.assertEqual(tied, {(("h", 1), 2), (("x", 1), 2), (("h", 0), 3), (("h", 0), 6), (("x", 0), 6)})
        self.assertEqual(ps.part("S", phase="B", role=ds_ep.STREAM_SOLO).donate, (1,))
        self.assertEqual(ps.part("S", phase="B", role=ds_ep.STREAM_SOLO, acc=True).donate, (1, 3))
        self.assertEqual(fam.args(ds_ep.STREAM_SOLO, acc=True), ("w", "x", "refs", "gacc", "seeds"))
        self.assertEqual(fam.outs(ds_ep.STREAM_SOLO), ("y", "gacc"))

  @pytest.mark.scheduled_only
  def test_temporaries(self):
    """XLA:CPU's memory_analysis of the run of one against the unsplit bwd of the same chunk, and of the accumulating
    one against bwda: fewer temporary bytes.  The unsplit backward recomputes each layer under one VJP, the experts'
    and the mixer's residuals live at once; the run of one recomputes each piece just before its transpose, the
    barriers between, so it holds one of them at a time.  Measured, MiB (2026-12-10; the same ratios at 4 and 8 rows a
    device): a GDN chunk 51.4 / 56.6, a gated attention chunk 47.3 / 50.0, [GDN, attention] 56.6 / 73.5, chunk 0's
    [GDN, GDN] 60.9 / 97.9, [GDN, attention] at cp 2 61.1 / 67.5; without the ties (Seg.ties) XLA hoists the
    recomputes to the program's start, and the run of one's GDN chunk takes 63.8, [GDN, attention] 74.8.  Of the
    default XLA:CPU pipeline's programs: without its YNNPACK fusions XLA:CPU fits the unsplit backward in fewer bytes
    -- 51.5, 38.6, 59.0, 87.4 and 62.2 MiB, the run of one's then 1.00 and 1.21 times it in the one-layer chunks, 0.96,
    0.69 and 0.98 in the others -- so the test skips there."""
    if testing.jaxlib_version() >= (0, 11, 2) and testing.ynn_on() is None:
      self.skipTest(
          f"XLA:CPU's YNNPACK fusions are off ({testing.YNN_FLAG}=): it compares the default pipeline's programs"
      )
    for kw in (
        dict(layers=(2,)),
        dict(layers=(3,)),
        dict(layers=(2, 3)),
        dict(layers=(0, 1), first=True),
        dict(layers=(2, 3), cp=2, cp_attn="ulysses"),
    ):
      with self.subTest(**{k: str(v) for k, v in kw.items()}):
        _, ps, *_ = stream_chunk(M=1, **kw)
        for acc in (False, True):
          desc = (ds_ep.pdesc("S", phase="B", role=ds_ep.STREAM_SOLO, acc=acc),)
          solo = ps.program(desc).lower(*ps.stream_avals(ds_ep.STREAM_SOLO, "B", acc=acc)).compile()
          b = (ps.bwda if acc else ps.bwd).lower(*ps._part_avals("B", acc=acc)).compile()
          ts, t = solo.memory_analysis().temp_size_in_bytes, b.memory_analysis().temp_size_in_bytes
          print(f"{kw} acc {acc}: temporaries {ts / 2**20:.2f} MiB, the unsplit's {t / 2**20:.2f} MiB")
          self.assertLess(ts, t, (kw, acc))

  def test_refusals(self):
    """What the backward's run of one refuses, by message: a dW segment run without an accumulator, a segment writing
    an accumulator leaf twice for one microbatch, a backward that leaves a gradient leaf unwritten (chunk 0's list
    without its embedding's gradient).  Nothing compiles."""
    _, ps, *_ = stream_chunk(layers=(2,), M=1, first=True)
    lst = ps.build_stream("B").lst
    plan = ds_ep.stream_solo(lst)
    window = plan.window(plan.programs[0])

    def stubbed(upd):
      segs = tuple(
          dataclasses.replace(s, fn=lambda env, *a, s=s: (0.0,) * len(s.writes) + ((dict(upd),) if s.dw else ()))
          for s in lst.segs
      )
      return dataclasses.replace(lst, segs=segs)

    def run(lst, **kw):
      return ds_ep.run_slots({"one": collections.defaultdict(float)}, window, lst, {"one": None}, barrier=False, **kw)

    with self.assertRaisesRegex(ValueError, "segment ErET \\(layer 0\\) writes weight gradients: give an acc"):
      run(stubbed({}))
    with self.assertRaisesRegex(ValueError, "segment ArAT \\(layer 0\\) writes \\[\\('p',\\)\\] of the accumulator a"):
      run(stubbed({("p",): 0.0}), acc={})
    _, ps, *_ = stream_chunk(layers=(2,), M=1, first=True)
    real = ds_ep.stream_bwd_list

    def no_embedding_grad(*a, **k):
      lst = real(*a, **k)
      return dataclasses.replace(lst, segs=lst.segs[:-1])

    with mock.patch.object(ds_ep, "stream_bwd_list", no_embedding_grad):
      with self.assertRaisesRegex(ValueError, "wrote no gradient for \\[\\('token_embedder', 'embedding'\\)\\]"):
        ps.program((ds_ep.pdesc("S", phase="B", role=ds_ep.STREAM_SOLO),)).trace(*ps.stream_avals(ds_ep.STREAM_SOLO, "B"))


# ------------------------------------------------------------ phase-ordered F&B programs (--fb-order phases)
def pair_names(lst_f, lst_b, slots):
  """A paired program's slots (ds_ep.stream_pair) written out: [(head, segments, tail)], each entry
  '<segment><layer>(<f | b>)'."""
  lists = {"f": lst_f, "b": lst_b}

  def fmt(ents):
    out = []
    for w, i in ents:
      sg = lists[w].segs[i]
      out.append(f"{sg.name}{'' if sg.layer is None else sg.layer}({w})")
    return out

  return [(fmt(sl.head), fmt(sl.segs), fmt(sl.tail)) for sl in slots]


class StreamPairPlan(unittest.TestCase):
  """The slots of a paired program (fb_order 'phases'; ds_ep.stream_pair): a microbatch's forward through one chunk
  (its stream list) beside another's backward through a chunk of the same stage, at offset 0, layer by layer, so each
  slot holds one microbatch's collective beside the other's compute -- per layer pair at cp 1 the router's recompute
  (rr), then A || DrCT, D || ErET, E || DT, C || ArAT, the residual add after; at cp > 1 the mixer's extra segments
  alone, first; a chunk's extra layers alone, after.  Nothing traced."""

  def test_slot_tables(self):
    """The tables written out: a [GDN, attention] forward beside a [GDN, GDN] backward at cp 1 (8 slots, two layer
    pairs, the first add at the head of the second pair beside its rr, the backward's glue first); chunk 0's forward
    (its embedding in the first head, after the backward's rr) with a layer more than the backward (its second layer
    alone); and a backward with a layer more than the forward (its last-run layer alone, after the forward's exit)."""
    lf, lb = ds_ep.stream_fwd_list(("gdn", "attn")), ds_ep.stream_bwd_list(("gdn", "gdn"))
    self.assertEqual(
        pair_names(lf, lb, ds_ep.stream_pair(lf, lb)),
        [
            (["rr1(b)"], ["A0(f)", "DrCT1(b)"], []),
            ([], ["D0(f)", "ErET1(b)"], []),
            ([], ["E0(f)", "DT1(b)"], []),
            ([], ["C0(f)", "ArAT1(b)"], []),
            (["rr0(b)", "add0(f)"], ["A1(f)", "DrCT0(b)"], []),
            ([], ["D1(f)", "ErET0(b)"], []),
            ([], ["E1(f)", "DT0(b)"], []),
            ([], ["C1(f)", "ArAT0(b)"], ["add1(f)"]),
        ],
    )
    lf, lb = ds_ep.stream_fwd_list(("gdn", "attn"), first=True), ds_ep.stream_bwd_list(("gdn",))
    self.assertEqual(
        pair_names(lf, lb, ds_ep.stream_pair(lf, lb)),
        [
            (["rr0(b)", "embed(f)"], ["A0(f)", "DrCT0(b)"], []),
            ([], ["D0(f)", "ErET0(b)"], []),
            ([], ["E0(f)", "DT0(b)"], []),
            ([], ["C0(f)", "ArAT0(b)"], []),
            (["add0(f)"], ["A1(f)"], []),
            ([], ["D1(f)"], []),
            ([], ["E1(f)"], []),
            ([], ["C1(f)"], ["add1(f)"]),
        ],
    )
    lf, lb = ds_ep.stream_fwd_list(("attn",)), ds_ep.stream_bwd_list(("gdn", "attn"), first=True)
    self.assertEqual(
        pair_names(lf, lb, ds_ep.stream_pair(lf, lb)),
        [
            (["rr1(b)"], ["A0(f)", "DrCT1(b)"], []),
            ([], ["D0(f)", "ErET1(b)"], []),
            ([], ["E0(f)", "DT1(b)"], []),
            ([], ["C0(f)", "ArAT1(b)"], ["add0(f)"]),
            (["rr0(b)"], ["DrCT0(b)"], []),
            ([], ["ErET0(b)"], []),
            ([], ["DT0(b)"], []),
            ([], ["ArAT0(b)"], ["embed_grad(b)"]),
        ],
    )

  def test_context_parallel_alignment(self):
    """At cp > 1 a layer's forward runs more segments than its backward's 4 (STREAM_CP_MIXERS): the mixer's first
    ones alone, a slot each -- a Gated DeltaNet's mix_pre and state chain, a ulysses attention's mix_pre, head
    exchange, kernel and exchange back, a kv_gather attention's mix_pre and kv gather -- then its mix_post (A's place)
    beside DrCT and the experts' D, E, C beside ErET, DT, ArAT, as at cp 1: the CP exchanges are what runs with
    nothing beside them, never an EP collective, never two computes or two collectives in one slot."""
    lb = ds_ep.stream_bwd_list(("gdn",))
    paired = [
        (["rr0(b)"], ["mix_post0(f)", "DrCT0(b)"], []),
        ([], ["D0(f)", "ErET0(b)"], []),
        ([], ["E0(f)", "DT0(b)"], []),
        ([], ["C0(f)", "ArAT0(b)"], ["add0(f)"]),
    ]
    for kind, cp, cp_attn, alone in (
        ("gdn", 2, None, ["mix_pre0(f)", "cp_state0(f)"]),
        ("gdn", 4, None, ["mix_pre0(f)", "cp_state0(f)"]),
        ("attn", 2, "ulysses", ["mix_pre0(f)", "cp_qkv0(f)", "attn0(f)", "cp_out0(f)"]),
        ("attn", 4, "kv_gather", ["mix_pre0(f)", "cp_kv0(f)"]),
    ):
      with self.subTest(kind=kind, cp=cp, cp_attn=cp_attn):
        lf = ds_ep.stream_fwd_list((kind,), cp=cp, cp_attn=cp_attn)
        self.assertEqual(pair_names(lf, lb, ds_ep.stream_pair(lf, lb)), [([], [n], []) for n in alone] + paired)

  def test_every_slot_a_compute_beside_a_collective(self):
    """Every forward of 1 to 3 layers of either kind beside every backward of 1 to 3 layers, chunk 0 or not, at cp 1,
    2 and 4 under either scheme: each list's segments run in its order, each once, in slots of one or two segments,
    two of them always one compute (T) and one collective (S), the forward's first; each layer pair's paired slots
    are the backward layer's four, each beside the forward layer's last four (its mixer's last compute and D, E, C);
    every glue runs at the head of its list's next segment's slot, or after its last (the backward's first); and the
    forward's EP collectives (D, C) never run alone where the layer is paired."""
    kinds = [("gdn",), ("attn",), ("gdn", "attn"), ("attn", "gdn"), ("gdn", "gdn", "attn")]
    for cp, cp_attn in ((1, None), (2, "ulysses"), (2, "kv_gather"), (4, "ulysses"), (4, "kv_gather")):
      for fk in kinds:
        for bk in kinds:
          for f_first, b_first in ((False, False), (True, False), (False, True)):
            lf = ds_ep.stream_fwd_list(fk, cp=cp, cp_attn=cp_attn, first=f_first)
            lb = ds_ep.stream_bwd_list(bk, first=b_first)
            slots = ds_ep.stream_pair(lf, lb)
            lists = {"f": lf, "b": lb}
            at = (cp, cp_attn, fk, bk, f_first, b_first)
            for who, lst in lists.items():
              comp = [i for sl in slots for w, i in sl.segs if w == who]
              self.assertEqual(comp, list(lst.compute), at)
              glue = sorted(i for sl in slots for w, i in sl.head + sl.tail if w == who)
              self.assertEqual(glue, [i for i, s in enumerate(lst.segs) if s.engine == "G"], at)
              for k, sl in enumerate(slots):
                for w, i in sl.head:
                  if w == who:
                    self.assertEqual(next(c for c in lst.compute if c > i), next(j for x, j in sl.segs if x == who), at)
                for w, i in sl.tail:
                  if w == who:
                    self.assertEqual(lst.compute[-1], next(j for x, j in sl.segs if x == who), at)
            for k, sl in enumerate(slots):
              self.assertIn(len(sl.segs), (1, 2), at)
              if len(sl.segs) == 2:
                self.assertEqual([w for w, _ in sl.segs], ["f", "b"], at)
                self.assertEqual({lists[w].segs[i].engine for w, i in sl.segs}, {"T", "S"}, at)
              self.assertEqual([w for w, _ in sl.head], sorted((w for w, _ in sl.head), key="bf".index), at)
            for lf_l, lb_l in zip(ds_ep._layer_runs(lf), ds_ep._layer_runs(lb)):
              beside = {i: j for sl in slots if len(sl.segs) == 2 for (_, i), (_, j) in [sl.segs]}
              self.assertEqual([beside.get(i) for i in lf_l[-4:]], lb_l, at)
              for i in lf_l[:-4]:
                self.assertNotIn(i, beside, at)
                self.assertNotIn(lf.segs[i].name, ("D", "C", "E"), at)

  def test_refusals(self):
    """stream_pair refuses lists of other phases, and a slot of two segments of one engine (a backward whose first
    segment is a compute)."""
    lf, lb = ds_ep.stream_fwd_list(("gdn",)), ds_ep.stream_bwd_list(("gdn",))
    with self.assertRaisesRegex(ValueError, "a forward's list beside a backward's, not F beside F"):
      ds_ep.stream_pair(lf, lf)
    with self.assertRaisesRegex(ValueError, "not B beside B"):
      ds_ep.stream_pair(lb, lb)
    bad = dataclasses.replace(
        lb, segs=tuple(dataclasses.replace(s, engine="T") if s.name == "DrCT" else s for s in lb.segs)
    )
    with self.assertRaisesRegex(AssertionError, "slot 0 of a paired program holds \\['A0\\(f\\)', 'DrCT0\\(b\\)'\\]"):
      ds_ep.stream_pair(lf, bad)


def pair_chunks(
    f_layers=(2, 3), b_layers=(4, 5), cp=1, cp_attn=None, fsdp=1, ep=4, f_first=False, b_first=False, weights=True, **kw
):
  """A forward's chunk (`f_layers` of an 8-layer Q_TINY model -- Q_CP's, at sequences of CP_SEQ, at cp > 1 -- chunk 0
  where `f_first`) and a backward's (`b_layers`, chunk 0 where `b_first`; the forward's own where b_layers is None)
  on one stage of fsdp x ep under fb_order 'phases', a row a device, fp32 without MaxText -> (the forward's
  ChunkPrograms, the backward's, their compute weights, inp(first) -> a microbatch's input -- chunk 0's tokens --
  seed(m) -> microbatch m's seed).  `weights=False`: no weights (None), so no init or gather program to compile
  (7 s on one CPU core), for the checks that only build and trace programs."""
  sk = dict(fsdp=fsdp, ep=ep, fsdp_collectives="ppermute" if (fsdp, ep) == (2, 2) else "xla", **kw)
  if cp > 1:
    base = dataclasses.replace(qcp_xla(layers=8, **sk), cp=cp, cp_attn=cp_attn, cp_collectives="ppermute")
    seq = CP_SEQ
  else:
    base = qtiny_xla(layers=8, **sk)
    seq = 256
  scfg = dataclasses.replace(base, fb_order="phases")
  mesh = dsp.stage_meshes(1, fsdp, ep)[0]
  mbs, row_len = fsdp * ep, seq // cp

  def spec(index, layers, first):
    layers = tuple(layers)
    return ds_ep.ChunkSpec(
        index=index, layers=layers, first=first, last=False, stage=0, kinds=ds_ep.layer_kinds(base.model, layers)
    )

  chs = [spec(0 if f_first else 1, f_layers, f_first)]
  if b_layers is not None:
    chs.append(spec(0 if b_first else 2, b_layers, b_first))
  sp = ds_ep.StagePrograms(base, chs, mesh) if weights else None
  prs = [ds_ep.ChunkPrograms(scfg, ch, mesh, mbs, row_len, mbs * row_len) for ch in chs]
  wcs = sp.gather(perturb_norms(sp.init(jax.random.key(0)), seed=1)) if weights else [None] * len(chs)
  rng = np.random.default_rng(2)

  def inp(first):
    if first:
      toks = rng.integers(0, base.model.vocab_size, (mbs, row_len)).astype(np.int32)
      return jax.device_put(toks, NamedSharding(mesh, P(ds_ep.FE, None)))
    return act(mesh, rng.standard_normal((mbs, row_len, base.model.emb_dim)).astype(np.float32))

  seed = lambda m: jax.device_put(jnp.int32(7 + 3 * m), NamedSharding(mesh, P()))  # noqa: E731
  pb, wb = (prs[1], wcs[1]) if b_layers is not None else (prs[0], wcs[0])
  return prs[0], pb, wcs[0], wb, inp, seed


def f1_refs(pr, x, refs):
  """F1's filed refs of a microbatch (its outputs, in its refs_out order) with its chunk input `x`, as B1 reads them
  back (ChunkPrograms.stream_refs: the order the pipeline files them in)."""
  entry, f_keys, b_keys = pr.stream_refs()
  got = dict(zip(f_keys, refs, strict=True))
  got[entry] = x
  return tuple(got[k] for k in b_keys)


@testing.needs_devices(4)
class QwenStreamPair(unittest.TestCase):
  """The paired program of fb_order 'phases' (part('S', phase='FB'); ds_ep.stream_pair): one microbatch's forward
  through a chunk (F1, part('S', phase='F', role='solo')) beside another's backward through a chunk of the same stage
  (B1, part('S', phase='B', role='solo')) in ONE program, slot by slot, on CPU in fp32 without MaxText -- held bit for
  bit to F1 then B1 run as two programs: the forward's output and every ref it files (the layers' inputs, the h
  stash), the backward's dx and every gradient leaf, its chunk's first write and an accumulating one (from a random
  accumulator); and F1 itself to the chunk's unsplit forward bit for bit (its output, its residuals, each layer's h:
  `unsplit_with_h`), the backward's refs read back as F1 filed them.  Random routing (each microbatch its seed, the
  unsplit keys) and top-k; one- and two-layer chunks of either mixer, uneven ones, chunk 0 on either side, the
  forward's and the backward's chunk one; cp 1, and cp 2 / 4 under ulysses and kv_gather (the mixer's extra segments
  alone); fsdp 1 x ep 4 and fsdp 2 x ep 2.  And the program's structure, traced: a barrier a slot, the 8-phase order,
  each side's scopes, the backward's refs tied, the mixer recomputed once a microbatch, the donations.  On every PR the
  structure and the refusals (test_structure, test_refusals: nothing compiles); every run, 19 s on one CPU core at the
  least (test_one_layer_chunks), is scheduled_only."""

  def check(self, acc=True, **kw):
    pf, pb, wf, wb, inp, seed = pair_chunks(**kw)
    at = str(kw)
    # the backward's microbatch through F1 first: the refs its B1 reads back
    xb = inp(pb.ch.first)
    f1b = pb.program((ds_ep.pdesc("S", phase="F", role=ds_ep.STREAM_SOLO),))
    yb, rb = f1b(wb, xb, (), (seed(0),))
    refs_b = f1_refs(pb, xb, rb)
    # F1 against the unsplit forward: y, the residuals and each layer's h, bit for bit
    y_u, res_u = pb.fwd(wb, xb, seed(0))
    _, xs_r, hs_r = unsplit_with_h(pb)(wb, xb, seed(0))
    assert_same_bits(self, yb, y_u, f"{at} F1's y against fwd")
    entry, f_keys, _ = pb.stream_refs()
    got = dict(zip(f_keys, rb, strict=True))
    for l in range(len(pb.ch.layers)):
      if ("x", l) in got:
        assert_same_bits(self, got[("x", l)], xs_r[l], f"{at} F1's x_{l} against the unsplit forward's")
      assert_same_bits(self, got[("h", l)], hs_r[l], f"{at} F1's h_{l} against the unsplit forward's")
    self.assertEqual(len(res_u), len([k for k in f_keys if k[0] == "x"]))
    dyh = np.random.default_rng(3).standard_normal(np.shape(yb)).astype(np.float32)
    xf = inp(pf.ch.first)
    f1 = pf.program((ds_ep.pdesc("S", phase="F", role=ds_ep.STREAM_SOLO),))
    yf, rf = f1(wf, xf, (), (seed(1),))
    for a in (False, True) if acc else (False,):
      b1 = pb.program((ds_ep.pdesc("S", phase="B", role=ds_ep.STREAM_SOLO, acc=a),))
      bwd = None if pb is pf else pb
      fb = pf.program((ds_ep.pdesc("S", phase="FB", role=ds_ep.STREAM_PAIR, acc=a, bwd=bwd),))
      g = ()
      if a:  # a random accumulator, a copy for each program (both donate it)
        g_av = pb.stream_avals(ds_ep.STREAM_SOLO, "B", acc=True)[3]
        rng = np.random.default_rng(4)
        g0 = jax.tree.map(lambda v: 1e-2 * rng.standard_normal(v.shape).astype(np.float32), g_av)
        g = lambda: (jax.tree.map(lambda v, s: jax.device_put(v, s.sharding), g0, g_av),)  # noqa: E731
      bo = b1(wb, act(pb.mesh, dyh), refs_b, *(g() if a else ()), (seed(0),))
      po = fb(wf, xf, (), (seed(1),), wb, act(pb.mesh, dyh), refs_b, *(g() if a else ()), (seed(0),))
      self.assertEqual(fb.__name__, f"sfb{'a' if a else ''}_c{pf.ch.index}_c{pb.ch.index}")
      nb = len(bo)
      self.assertEqual(len(po), nb + 2)
      assert_same_trees(self, po[:nb], bo, f"{at} acc {a}: the pair's backward against B1's")
      assert_same_bits(self, po[nb], yf, f"{at} acc {a}: the pair's y against F1's")
      assert_same_trees(self, po[nb + 1], rf, f"{at} acc {a}: the pair's refs against F1's")
    return pf, pb

  # PR-time cover: test_structure (the paired program at cp 1 and 2, traced) and test_refusals
  @pytest.mark.scheduled_only
  def test_one_layer_chunks(self):
    """A Gated DeltaNet chunk's forward beside a gated attention chunk's backward, cp 1 on fsdp 1 x ep 4, as the
    chunk's first gradient write and as an accumulating one."""
    self.check(f_layers=(2,), b_layers=(3,))

  @pytest.mark.scheduled_only
  def test_two_layer_chunks(self):
    """[GDN, attention] beside [GDN, GDN]; chunk 0's forward (its embedding as glue) beside a three-layer backward;
    a one-layer forward beside chunk 0's backward (its embedding's gradient the exit's glue, its tokens a ref); the
    forward and the backward of one chunk; top-k routing.  cp 1 on fsdp 1 x ep 4."""
    self.check(f_layers=(2, 3), b_layers=(4, 5))
    self.check(f_layers=(0, 1), b_layers=(2, 3, 4), f_first=True, acc=False)
    self.check(f_layers=(3,), b_layers=(0, 1), b_first=True, acc=False)
    self.check(f_layers=(2, 3), b_layers=None, acc=False)
    self.check(f_layers=(2, 3), b_layers=(4, 5), random_routing=False, acc=False)

  @pytest.mark.scheduled_only
  def test_cp2(self):
    """cp 2 on fsdp 1 x ep 4: [GDN, attention] beside [GDN, GDN] under ulysses (each mixer's extra segments alone),
    and an attention chunk beside chunk 0's backward under kv_gather."""
    self.check(f_layers=(2, 3), b_layers=(4, 5), cp=2, cp_attn="ulysses")
    self.check(f_layers=(3,), b_layers=(0, 1), b_first=True, cp=2, cp_attn="kv_gather", acc=False)

  @pytest.mark.scheduled_only
  def test_cp4(self):
    """cp 4 on fsdp 1 x ep 4 (a CP group the ring): [attention, GDN] beside a GDN chunk under kv_gather (the
    forward's second layer alone), [GDN, attention] beside itself under ulysses."""
    self.check(f_layers=(3, 4), b_layers=(2,), cp=4, cp_attn="kv_gather", acc=False)
    self.check(f_layers=(2, 3), b_layers=None, cp=4, cp_attn="ulysses", acc=False)

  @pytest.mark.scheduled_only
  def test_fsdp2_ep2(self):
    """fsdp 2 x ep 2: [GDN, attention] beside [GDN, GDN] at cp 1, and at cp 2 under ulysses (a CP group an 'expert'
    pair)."""
    self.check(f_layers=(2, 3), b_layers=(4, 5), fsdp=2, ep=2, acc=False)
    self.check(f_layers=(2, 3), b_layers=(4, 5), fsdp=2, ep=2, cp=2, cp_attn="ulysses", acc=False)

  @pytest.mark.scheduled_only
  def test_inplace_dw(self):
    """megablox's in-place dW (megablox_inplace_dw 'on'): the accumulating pair's backward starts each routed
    experts' dW kernel from its accumulator's block of that layer, as B1's does (the forward's grouped matmuls take
    none) -- bit for bit B1's, from a random accumulator, top-k routing."""
    kw = dict(f_layers=(2,), b_layers=(3,), gmm_impl="megablox", megablox_inplace_dw="on", random_routing=False)
    self.check(**kw)
    pf, pb, *_ = pair_chunks(**kw)  # programs of their own, traced afresh below
    self.assertTrue(pb.inplace_dw and pb._stream_acc.inplace)
    starts, named_gmm = [], ds_ep.named_gmm

    def started(*a, dw0=None, **k):  # each routed grouped matmul as traced: does its dW kernel take a start?
      starts.append(dw0 is not None)
      return named_gmm(*a, dw0=dw0, **k)

    desc = (ds_ep.pdesc("S", phase="FB", role=ds_ep.STREAM_PAIR, acc=True, bwd=pb),)
    with mock.patch.object(ds_ep, "named_gmm", started):
      pf.program(desc).trace(*pf.pair_avals(acc=True, bwd=pb))
    self.assertEqual(collections.Counter(starts), {True: 3, False: 3})

  def test_structure(self):
    """The paired program as traced, a [GDN, attention] forward beside a [GDN, GDN] backward at cp 1 and a Gated
    DeltaNet forward beside it at cp 2 (ulysses): one optimization barrier a slot (stream_pair's: 8, and 6 + 4 with
    the backward's second layer alone); run_slots traces each slot's forward segment before its backward one, in the
    8-phase order (rr, A || DrCT, D || ErET, E || DT, C || ArAT, the add); the forward's EP collectives under mb0, the
    backward's (the dispatch again, the combine's transpose, the dispatch's transpose) under mb1, and no combine
    recomputed; at cp 2 the forward's state chain under mb0, the backward's recompute of it and its transpose under
    mb1; the backward's refs passed through the barrier of the slot before each recompute that reads them (rr's h,
    ArAT's h and x), as B1's; each microbatch's mixer traced once a layer (the forward's, and the backward's in its
    ArAT's VJP); dy and the accumulator donated, nothing of the forward's.  Nothing compiles."""
    for cp, cp_attn, f_layers in ((1, None, (2, 3)), (2, "ulysses", (2,))):
      with self.subTest(cp=cp):
        pf, pb, *_ = pair_chunks(f_layers=f_layers, b_layers=(4, 5), cp=cp, cp_attn=cp_attn, weights=False)
        fam_f, fam_b = pf.build_stream("F"), pb.build_stream("B")
        slots = ds_ep.stream_pair(fam_f.lst, fam_b.lst)
        self.assertEqual(len(slots), 8 if cp == 1 else 10)
        desc = (ds_ep.pdesc("S", phase="FB", role=ds_ep.STREAM_PAIR, acc=True, bwd=pb),)
        avals = pf.pair_avals(acc=True, bwd=pb)
        mixers = (
            ((q_gdn, "gated_delta_net"), (ds_ep.q_attention, "gated_attention"))
            if cp == 1
            else ((ds_ep.q_gdn_cp, "gdn_pre"), (ds_ep.q_attention, "attention_pre"))
        )
        calls, logs, run_slots = collections.Counter(), [], ds_ep.run_slots

        def counted(mod, name):
          f = getattr(mod, name)
          return mock.patch.object(mod, name, lambda *a, **k: calls.update([name]) or f(*a, **k))

        def logged(states, sl, lst, envs, **k):
          log = []
          out = run_slots(states, sl, lst, envs, log=log, **k)
          logs.append([(sl.index(s), w, n) for s, w, n in log])
          return out

        with counted(*mixers[0]), counted(*mixers[1]), mock.patch.object(ds_ep, "run_slots", logged):
          traced = pf.program(desc).trace(*avals)
        n_attn = sum(k == "attn" for k in pf.ch.kinds + pb.ch.kinds)
        n_gdn = len(pf.ch.kinds + pb.ch.kinds) - n_attn
        self.assertEqual(dict(calls), {k: v for k, v in ((mixers[0][1], n_gdn), (mixers[1][1], n_attn)) if v})
        (log,) = logs
        lists = {"f": fam_f.lst, "b": fam_b.lst}
        self.assertEqual(log, [(k, w, lists[w].segs[i].name) for k, sl in enumerate(slots) for w, i in sl.segs])
        names = pair_names(fam_f.lst, fam_b.lst, slots)
        paired = [n for n in names if len(n[1]) == 2]
        for q in range(0, len(paired), 4):  # each layer pair's phases, rr first
          got = [[s.split("(")[0].rstrip("0123456789") for s in n[1]] for n in paired[q : q + 4]]
          self.assertEqual(
              got,
              [["A", "DrCT"], ["D", "ErET"], ["E", "DT"], ["C", "ArAT"]]
              if cp == 1
              else [["mix_post", "DrCT"], ["D", "ErET"], ["E", "DT"], ["C", "ArAT"]],
          )
          self.assertEqual([h.split("(")[0].rstrip("0123456789") for h in paired[q][0] if h.endswith("(b)")], ["rr"])
        jaxpr = traced.jaxpr
        self.assertEqual(_count_eqns(jaxpr, "optimization_barrier"), len(slots))
        text = traced.lower().as_text(debug_info=True)
        scopes = [
            "ep_all_gather/mb0/",
            "ep_reduce_scatter/mb0/",
            "ep_all_gather/mb1/",
            "transpose(ep_reduce_scatter)/mb1/",
            "transpose(ep_all_gather)/mb1/",
        ]
        if cp > 1:
          scopes += ["cp_gdn_state/mb0/", "jvp(cp_gdn_state)/mb1/", "transpose(jvp(cp_gdn_state))/mb1/"]
        for s in scopes:
          self.assertIn(s, text, s)
        self.assertNotIn("ep_reduce_scatter/mb1/", text.replace("transpose(ep_reduce_scatter)/mb1/", ""))
        # the backward's refs through the barriers: rr's h at the barrier before its slot, ArAT's h and x likewise
        (sm,) = [e for e in jaxpr.eqns if e.primitive.name == "shard_map"]
        body = sm.params["jaxpr"]
        rb = fam_b.roles[ds_ep.STREAM_SOLO]
        start = len(jax.tree.leaves(avals[0])) + 2 + len(jax.tree.leaves(avals[4])) + 1  # w_f, x, seed_f, w_b, dy
        var = {k: body.invars[sm.invars.index(jaxpr.invars[start + j])] for j, (_, k) in enumerate(rb.refs_in)}
        tied = set()
        for k, eqn in enumerate(e for e in body.eqns if e.primitive.name == "optimization_barrier"):
          for key, v in var.items():
            if v in eqn.invars:
              tied.add((key, k))
              var[key] = eqn.outvars[eqn.invars.index(v)]
        b_at = {
            (lists["b"].segs[i].name, lists["b"].segs[i].layer): k
            for k, sl in enumerate(slots)
            for w, i in sl.segs
            if w == "b"
        }
        want = set()
        for l in (0, 1):
          if b_at[("DrCT", l)]:
            want.add((("h", l), b_at[("DrCT", l)] - 1))
          want |= {(("h", l), b_at[("ArAT", l)] - 1), (("x", l), b_at[("ArAT", l)] - 1)}
        self.assertEqual(tied, want)
        part = pf.part("S", phase="FB", role=ds_ep.STREAM_PAIR, acc=True, bwd=pb)
        self.assertEqual(part.donate, (5, 7))  # the backward's dy and accumulator, after F1's 4 arguments
        self.assertEqual(pf.part("S", phase="FB", role=ds_ep.STREAM_PAIR, bwd=pb).donate, (5,))
    pf, pb, *_ = pair_chunks(f_layers=(3,), b_layers=(0, 1), b_first=True, weights=False)
    self.assertEqual(pf.part("S", phase="FB", role=ds_ep.STREAM_PAIR, acc=True, bwd=pb).donate, (7,))  # no dx

  def test_refusals(self):
    """part('S') of fb_order 'phases' refuses what a program does not take: a paired program a table, rs_self or
    self_leaves (no collective folds into a pair), a role but STREAM_PAIR, chunks on two meshes; B1 self_leaves, a
    non-accumulating rs_self; F1 an accumulator; bwd on another kind or phase; a forward role program of a run of
    microbatches, which fb_order 'phases' alone does not build; build_stream without either mode.  Nothing compiles."""
    pf, pb, *_ = pair_chunks(f_layers=(2,), b_layers=(3,), weights=False)
    with self.assertRaisesRegex(
        ValueError, "a paired program \\('S', phase 'FB'\\) takes acc and bwd, not \\['rs_self'\\]"
    ):
      pf.part("S", phase="FB", role=ds_ep.STREAM_PAIR, acc=True, rs_self=1, bwd=pb)
    with self.assertRaisesRegex(ValueError, "takes acc and bwd, not \\['self_leaves'\\]"):
      pf.part("S", phase="FB", role=ds_ep.STREAM_PAIR, self_leaves=(0,), bwd=pb)
    with self.assertRaisesRegex(ValueError, "is role 'pair', not 'solo'"):
      pf.part("S", phase="FB", role=ds_ep.STREAM_SOLO, bwd=pb)
    with self.assertRaisesRegex(ValueError, "self_leaves gathers a forward's own leaves \\(F1\\), not a backward's"):
      pb.part("S", phase="B", role=ds_ep.STREAM_SOLO, self_leaves=(0,))
    with self.assertRaisesRegex(ValueError, "rs_self folds into an accumulating backward"):
      pb.part("S", phase="B", role=ds_ep.STREAM_SOLO, rs_self=1)
    with self.assertRaisesRegex(ValueError, "takes phase and role only, not \\['acc'\\]"):
      pf.part("S", phase="F", role=ds_ep.STREAM_SOLO, acc=True)
    with self.assertRaisesRegex(
        ValueError, "bwd names a paired program's backward \\('S', phase 'FB'\\), not a phase 'B'"
    ):
      pf.part("S", phase="B", role=ds_ep.STREAM_SOLO, bwd=pb)
    with self.assertRaisesRegex(ValueError, "bwd names a paired program's backward \\('S', phase 'FB'\\), not a 'F'"):
      pf.part("F", bwd=pb)
    with self.assertRaisesRegex(ValueError, "the forward's big program zips a run of microbatches"):
      pf.part("S", phase="F", role="big")
    with self.assertRaisesRegex(ValueError, "self_leaves folds a chunk's own gather into its run of one"):
      pf.part("S", phase="F", role="big", self_leaves=(0,))
    other = pair_chunks(f_layers=(2,), b_layers=None, fsdp=2, ep=2, weights=False)[0]
    with self.assertRaisesRegex(ValueError, "a paired program's chunks 1 and 1 are on different meshes"):
      pf.part("S", phase="FB", role=ds_ep.STREAM_PAIR, bwd=other)
    base = ds_ep.ChunkPrograms(dataclasses.replace(pf.scfg, fb_order="xla"), pf.ch, pf.mesh, 4, 256, 1024)
    with self.assertRaisesRegex(
        ValueError,
        "stream programs are batch_split_mode 'stream''s \\(got 'intra'\\) or fb_order 'phases''s \\(got 'xla'\\)",
    ):
      base.build_stream("F")


def pipeline_grads(p, params, batch, overlap=True):
  """One loss-and-gradients pass of pipeline `p` on `params` and `batch` -- with the fusion plan, or the plain loop and
  the stages' reduce programs -> (loss, the gradient as chunk trees of host arrays, the stage sumsqs' total)."""
  if overlap:
    wc0 = [st.gather_first(w) for st, w in zip(p.stages, params)]  # init's first gathers
    grads, sqs, lacc = p.loss_and_grads_overlap(params, wc0, batch)
  else:
    gaccs, lacc = p.loss_and_grads(params, batch)
    grads, sqs = zip(*(p.stages[s].reduce(gaccs[s]) for s in range(p.S)))
  trees = [jax.tree.map(np.asarray, c) for c in p.chunk_trees(list(grads))]
  return float(jnp.sum(lacc)), trees, sum(float(x) for x in sqs)


def hold_run(t, what, got, want, metric=l2_rel, bounds=(FP32_LEAF, FP32_DECAY)):
  """A pass's (loss, gradient chunk trees, sumsq) `got` against `want`'s: the loss to 1e-5 relative, every leaf's
  `metric` error (L2-rel; or max-rel, max |a - b| / max |b|, the context-parallel checks') to `bounds` (every leaf,
  A_log and dt_bias: against_monolith's 1e-4 and 5e-4 by default), the sumsq to 1e-4 (where neither is None) -> (the
  loss's relative difference, the worst leaf, the worst decay leaf), printed."""
  (loss, g, sq), (ref_loss, ref, ref_sq) = got, want
  rows = []
  for c, (a, b) in enumerate(zip(g, ref, strict=True)):
    for (path, x), y in zip(jax.tree_util.tree_flatten_with_path(a)[0], jax.tree.leaves(b), strict=True):
      rows.append((metric(x, y), f"chunk {c} {jax.tree_util.keystr(path)}"))
  decay = max((r for r in rows if r[1].endswith(DECAY_LEAVES)), default=(0.0, None))
  rest = max(r for r in rows if not r[1].endswith(DECAY_LEAVES))
  d_loss = abs(loss - ref_loss) / abs(ref_loss)
  print(
      f"{what}: loss {loss!r} against {ref_loss!r} (rel {d_loss:.2g}); worst leaf {rest[0]:.3g} at {rest[1]}, of the "
      f"decay leaves {decay[0]:.3g} at {decay[1]}"
      + ("" if sq is None or ref_sq is None else f"; sumsq rel {abs(sq - ref_sq) / ref_sq:.2g}")
  )
  t.assertLess(d_loss, 1e-5, what)
  for e, at in rows:
    t.assertLess(e, bounds[1] if at.endswith(DECAY_LEAVES) else bounds[0], f"{what} {at}: {e:.3g}")
  if sq is not None and ref_sq is not None:
    t.assertLess(abs(sq - ref_sq) / ref_sq, 1e-4, what)
  return d_loss, rest[0], decay[0]


def fb_orders_check(t, scfg, overlap=True, memo=None, **pkw):
  """The pipeline of `scfg` (Pipeline's keywords `pkw`: its stages, schedule and batch) with fb_order 'xla' and with
  'phases', on the same weights (init(key 1)) and batch (synthetic_batch(3)): each against the monolith (`reference`)
  and phases against xla, at against_monolith's bounds (`hold_run`).  `memo`: as against_monolith's (the weights and
  the monolith's numbers of one model, chunks and batch, across the plans of one test) -> the phases pipeline."""
  memo = {} if memo is None else memo
  runs = {}
  for order in ("xla", "phases"):
    p = dsp.Pipeline(dataclasses.replace(scfg, fb_order=order), overlap=overlap, **pkw)
    key = (dataclasses.replace(p.scfg, fb_order="xla"), tuple(p.chunks), tuple(p.place), p.gbs, p.seq, p.M)
    t.assertEqual(memo.setdefault("key", key), key, "a memo of another model, chunks or batch")
    if "params" not in memo:
      memo["params"] = init_params(p, jax.random.key(1))
    batch = p.synthetic_batch(3)
    runs[order] = (p, pipeline_grads(p, memo["params"], batch, overlap))
  if "ref" not in memo:
    ref_loss, ref = reference(p, memo["params"], batch)
    ref = [jax.tree.map(np.asarray, r) for r in ref]
    memo["ref"] = (
        float(ref_loss),
        ref,
        sum(float(np.sum(np.square(x.astype(np.float64)))) for x in jax.tree.leaves(ref)),
    )
  p = runs["phases"][0]
  t.assertTrue(p.fuse)
  name = f"{p.schedule_name} overlap {overlap}"
  hold_run(t, f"{name}: xla against the monolith", runs["xla"][1], memo["ref"])
  hold_run(t, f"{name}: phases against the monolith", runs["phases"][1], memo["ref"])
  hold_run(t, f"{name}: phases against xla", runs["phases"][1], runs["xla"][1])
  gc.collect()
  return p


def cp_fb_orders(t, cp, cp_attn, plan, fsdp=1, ep=4, gbs=16, random_routing=False, layer_split=(2, 2, 2, 2)):
  """The pipeline under --cp (`check_against_whole_sequences`' shapes: R = 2 rows a device, the weights by chunk) and
  `plan` with fb_order 'xla' and with 'phases', on the same tokens and weights: under top-k routing each against the
  UNSPLIT pipeline at cp 1 on the whole sequences (the loss to 1e-5, every leaf to 1e-4 max-rel, A_log and dt_bias too:
  QwenContextParallelPairs' metric), under random routing -- which the whole sequences cannot follow -- each against
  the monolith running the same context-parallel layers (against_monolith's bounds); and phases against xla at
  against_monolith's bounds (`hold_run`) -> the phases pipeline."""
  per_stage = fsdp * ep
  scfg = qcp_xla(
      layers=sum(layer_split),
      fsdp=fsdp,
      ep=ep,
      random_routing=random_routing,
      fsdp_collectives="xla" if max(fsdp, ep) > 2 else "ppermute",
      cp_attn=cp_attn,
  )
  mk = lambda s, c, m: dsp.Pipeline(  # noqa: E731
      s,
      n_stages=len(layer_split) // 2,
      chunks_per_stage=2,
      n_micro=m,
      global_batch=gbs,
      seq=CP_SEQ,
      layer_split=layer_split,
      cp=c,
      init_by_chunk=True,
      **plan,
  )
  rng = np.random.default_rng(0)
  toks = rng.integers(0, scfg.model.vocab_size, size=(gbs, CP_SEQ), dtype=np.int32)
  tgts = np.roll(toks, -1, axis=1)
  runs = {}
  for order in ("xla", "phases"):
    p = mk(dataclasses.replace(scfg, fb_order=order), cp, gbs * cp // (per_stage * 2))
    params, _, wc0 = p.init(jax.random.key(1))
    grads, sqs, lacc = p.loss_and_grads_overlap(params, wc0, p.put_batch(toks, tgts))
    trees = [jax.tree.map(np.asarray, c) for c in p.chunk_trees(list(grads))]
    runs[order] = (float(jnp.sum(lacc)), trees, sum(float(x) for x in sqs))
  t.assertEqual((p.cp, p.rows // per_stage, p.scfg.fb_order), (cp, 2, "phases"))
  t.assertTrue(p.fuse)
  name = f"cp={cp} {cp_attn} fsdp {fsdp} x ep {ep} {'random' if random_routing else 'top-k'} (M={p.M}, {p.schedule_name})"
  if random_routing:
    ref_loss, ref = reference(p, params, p.put_batch(toks, tgts))
    ref = [jax.tree.map(np.asarray, r) for r in ref]
    want = (float(ref_loss), ref, sum(float(np.sum(np.square(x.astype(np.float64)))) for x in jax.tree.leaves(ref)))
    hold_run(t, f"{name}: xla against the monolith", runs["xla"], want)
    hold_run(t, f"{name}: phases against the monolith", runs["phases"], want)
  else:
    q = mk(scfg, 1, gbs // per_stage)
    params_q, _, wc0_q = q.init(jax.random.key(1))
    grads, _, lacc = q.loss_and_grads_overlap(params_q, wc0_q, q.put_batch(toks, tgts))
    want = (float(jnp.sum(lacc)), [jax.tree.map(np.asarray, c) for c in q.chunk_trees(list(grads))], None)
    for order in ("xla", "phases"):
      got = runs[order][:2] + (None,)
      hold_run(t, f"{name}: {order} against the whole sequences (max-rel)", got, want, max_rel, (1e-4, 1e-4))
  hold_run(t, f"{name}: phases against xla", runs["phases"], runs["xla"])
  gc.collect()
  return p


@testing.needs_devices(4)
class QwenFbPhasesPipeline(unittest.TestCase):
  """The pipeline under --fb-order phases (StageConfig.fb_order): every forward of a chunk but the last F1, every
  backward B1 -- the step filing a microbatch's stream refs between them (Pipeline.stream_refs) -- and each F&B pair
  one paired program (QwenStreamPair; the fused last chunk's its A beside B1), held against the same pipeline under
  --fb-order xla and against the monolith at against_monolith's bounds (fp32 on XLA's ops: the loss 1e-5, every
  gradient leaf 1e-4 L2-rel, A_log and dt_bias 5e-4, the sumsqs 1e-4) -- B1's decomposed VJP sums in other orders,
  so not bit for bit -- DualPipeV on V placement (its 5 pairs at M = 4), random and top-k routing, fsdp 1 x ep 4 and
  2 x 2, with the fusion plan (gathers in F1, the self-prefetch, reduce-scatters and rs_self in B1) and without; at
  cp 2 and 4 under either scheme against the whole sequences at cp 1 (top-k) or the monolith (random routing);
  interleaved 1F1B's pairs; pairs on one stage, precompiled, under max_inflight and offloaded residuals.  Two stages
  of fsdp 1 x ep 4 take 8 devices; the plan, a stage_axes() run and the precompiled one run on 4 (CI's).  The worst
  values measured are each test's docstring's."""

  @staticmethod
  def scfg(fsdp=1, ep=4, **kw):
    return qtiny_xla(layers=4, fsdp=fsdp, ep=ep, fsdp_collectives="xla" if max(fsdp, ep) > 2 else "ppermute", **kw)

  @staticmethod
  def pkw(mb=4, fsdp=1, ep=4, **kw):
    return dict(n_stages=2, chunks_per_stage=2, n_micro=mb, global_batch=fsdp * ep * mb, seq=256, **{**DUALPIPEV, **kw})

  def test_plan(self):
    """DualPipeV's plan under --fb-order phases, nothing compiled: every forward of chunks 0-2 a F1 descriptor (0F0's
    with its routed experts' gather folded in, the forwards that host a gather with its part after), every backward
    a B1 one (accumulating but each chunk's first, the chunk's last with its own reduce-scatter, hosts with theirs),
    each pair of an F of chunks 0-2 the paired program of its F's chunk and its B's (`bwd`), and the fused last
    chunk's pairs its A part beside B1; each chunk's stream refs, B1's order of the chunk input and what F1 files;
    the HBM walk's residual set the B family's refs (`ds_ep_aot.residual_set_bytes`: a one-layer chunk's h beside
    what xla keeps), which the walk holds from each forward to its backward (its peak `live_residuals`'); the summary
    names the order; the abstract arguments precompile lowers each program with (`_desc_avals`) trace it."""
    from maxtext.experimental.mpmd.jax import ds_ep_aot  # pylint: disable=import-outside-toplevel

    ax = testing.stage_axes()
    p = dsp.Pipeline(dataclasses.replace(self.scfg(**ax), fb_order="phases"), overlap=True, **self.pkw(**ax))
    self.assertEqual((p.place, p.fsdp_scope, len(p.fuse)), ([0, 1, 1, 0], "step", 5))
    kinds = collections.Counter()
    for op in p.ops():
      if op.desc is None or op.j - 1 in p.fuse:
        continue
      d = dict(op.desc[0][1])
      if op.j in p.fuse:
        b = p.ops()[op.j + 1]
        if op.c == p.C - 1:
          self.assertEqual(op.pair[0][0], "A")
          self.assertEqual(op.pair[1], ds_ep.pdesc("S", phase="B", role="solo", acc=b.acc, peer=p.progs[b.c]))
          kinds["A&B1"] += 1
        else:
          bwd = p.progs[b.c] if b.c != op.c else None
          self.assertEqual(op.pair, (ds_ep.pdesc("S", phase="FB", role="pair", acc=b.acc, bwd=bwd),))
          kinds["FB"] += 1
      elif op.c != p.C - 1:
        self.assertEqual((op.desc[0][0], d["phase"], d["role"]), ("S", op.kind, "solo"))
        self.assertEqual(d.get("self_leaves"), p.routed_leaves if op.self_pf else None)
        self.assertEqual(d.get("rs_self"), op.rs_self)
        self.assertEqual(len(op.desc), 1 + bool(op.pf) + bool(op.rs))
        kinds[op.kind + "1"] += 1
    # chunks 0-2 run 12 forwards and 12 backwards: 3 forwards and 5 backwards in pairs (3 paired programs, and the
    # fused last chunk's 2 pairs with chunk 0's backward), the rest alone
    self.assertEqual(kinds, {"FB": 3, "A&B1": 2, "F1": 9, "B1": 7})
    self.assertTrue(any(op.self_pf for op in p.ops()) and p.rs_self and p.rs_at and p.pf)
    for c in range(p.C - 1):
      entry, f_keys, b_keys = p.stream_refs[c]
      self.assertEqual(entry, ("tok",) if c == 0 else ("x", 0))
      self.assertEqual(b_keys, p.progs[c].build_stream("B").ref_keys)
      self.assertEqual(sorted(f_keys), sorted(p.progs[c].build_stream("F").ref_keys))
    q = dsp.Pipeline(self.scfg(**ax), overlap=True, **self.pkw(**ax))  # the same plan under xla
    for s in range(p.S):
      act = ds_ep_aot._shard_bytes(p._avals(s, "act"))  # pylint: disable=protected-access
      for c, size in ds_ep_aot.residual_set_bytes(p, s).items():
        if c != p.C - 1:  # a one-layer chunk's set: its h beside what xla keeps
          self.assertEqual(size, p.progs[c].build_stream("B").ref_bytes, c)
          self.assertEqual(size, ds_ep_aot.residual_set_bytes(q, s)[c] + act, c)
      walk = ds_ep_aot.hbm_walk(p, s, trace=True)
      self.assertEqual(max(parts["residuals"] for _, parts in walk["trace"]), ds_ep_aot.live_residuals(p)[s][1])
    self.assertIn("fb_order=phases", p.summary())
    for c, desc in dict.fromkeys(p.dispatched()):
      if any(k == "S" for k, _ in desc):
        p.progs[c].program(desc).trace(*p._desc_avals(c, desc))

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4")
  @pytest.mark.scheduled_only
  def test_dualpipev(self):
    """DualPipeV, random routing, fsdp 1 x ep 4: with the fusion plan and without (one model, batch and monolith).
    Measured (2026-12-12), either way: the loss the monolith's exactly; phases against the monolith worst leaf 1.7e-6,
    decay leaf 1.2e-4 (xla's 1.7e-6, 1.7e-4); phases against xla 8.2e-7, 7.7e-5."""
    memo = {}
    for overlap in (True, False):
      with self.subTest(overlap=overlap):
        fb_orders_check(self, self.scfg(), overlap=overlap, memo=memo, **self.pkw())

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4")
  @pytest.mark.scheduled_only
  def test_dualpipev_top_k(self):
    """DualPipeV under top-k routing, fsdp 1 x ep 4, with the fusion plan.  Measured (2026-12-12): the loss exact;
    phases against the monolith 2.2e-6, decay 1.3e-4 (xla's 2.3e-6, 1.3e-4); against xla 8.3e-7, 6.1e-5."""
    fb_orders_check(self, self.scfg(random_routing=False), **self.pkw())

  @pytest.mark.scheduled_only
  def test_dualpipev_stage_axes(self):
    """DualPipeV on stage_axes()'s stages -- fsdp 2 x ep 2 on 8 devices (the FSDP and EP collectives as permutes of
    one peer), fsdp 1 x ep 2 on 4 -- random routing, with the fusion plan.  Measured at fsdp 2 x ep 2 (2026-12-12):
    the loss exact; phases against the monolith 1.6e-6, decay 7.2e-5 (xla's 1.6e-6, 7.7e-5); against xla 7.9e-7,
    4.7e-5."""
    ax = testing.stage_axes()
    fb_orders_check(self, self.scfg(**ax), **self.pkw(**ax))

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4")
  @pytest.mark.scheduled_only
  def test_interleaved_pairs(self):
    """Interleaved 1F1B with its steady state's pairs (V = 2, circular placement), random routing, fsdp 1 x ep 4.
    Measured (2026-12-12): the loss 7.6e-8 from the monolith's under either order, phases' xla's exactly; phases
    against the monolith 1.9e-6, decay 9.7e-5 (xla's 1.9e-6, 5.6e-5); against xla 7.8e-7, 8.3e-5."""
    p = fb_orders_check(self, self.scfg(), **self.pkw(schedule="interleaved", placement="circular", pair_stages="all"))
    self.assertTrue(p.schedule_name.startswith("interleaved"))

  @pytest.mark.scheduled_only
  def test_pairs_on_stage_1_precompiled(self):
    """--pair-stages 1 (stage 0 runs A3 and B0 apart: B1 alone beside nothing), precompiled (every program lowered at
    the abstract arguments `_desc_avals` gives, then run), under max_inflight 2 and with the residuals and h stash
    offloaded to host memory between F1 and B1: the loss and every gradient leaf the same pipeline's bit for bit
    without any of the three."""
    ax = testing.stage_axes()
    scfg = dataclasses.replace(self.scfg(**ax), fb_order="phases")
    params, batch, runs = None, None, []
    for extra in ({}, dict(max_inflight=2, offload_residuals=True)):
      p = dsp.Pipeline(scfg, overlap=True, **self.pkw(pair_stages=(1,), **ax), **extra)
      self.assertEqual({p.place[p.order[j][0]] for j in p.fuse}, {1})
      if extra:
        n, _ = p.precompile(threads=8)
        self.assertGreater(n, 0)
      params = params or init_params(p, jax.random.key(1))
      batch = batch or p.synthetic_batch(3)
      runs.append(pipeline_grads(p, params, batch))
    self.assertEqual(runs[1][0], runs[0][0])
    assert_same_trees(self, runs[1][1], runs[0][1], "precompiled, max_inflight 2, offloaded")

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4")
  @pytest.mark.scheduled_only
  def test_cp2_ulysses(self):
    """cp 2 (ulysses) on fsdp 1 x ep 4 (two CP groups a ring), M = 4, top-k: against the whole sequences.  Measured
    (2026-12-12): the loss exact; phases 1.6e-6 max-rel, decay 1.1e-5 (xla's 1.6e-6, 1.4e-5); against xla 1.2e-6,
    1.1e-5 (L2-rel)."""
    cp_fb_orders(self, 2, "ulysses", DUALPIPEV)

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4")
  @pytest.mark.scheduled_only
  def test_cp2_kv_gather_random_routing(self):
    """cp 2 (kv_gather), random routing: against the monolith of the same context-parallel layers.  Measured
    (2026-12-12): the loss exact; phases 4.0e-6, decay 4.0e-5 (xla's 3.7e-6, 3.9e-5); against xla 1.1e-6, 3.1e-5."""
    cp_fb_orders(self, 2, "kv_gather", DUALPIPEV, random_routing=True)

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4: cp 4 on an expert axis of 4")
  @testing.slow
  def test_cp4_kv_gather(self):
    """cp 4 (kv_gather) on fsdp 1 x ep 4 (a CP group the ring), M = 8 (DualPipeV's 17 pairs), top-k.  Measured
    (2026-12-12): the loss exact; phases 3.0e-6 max-rel, decay 2.1e-5 against the whole sequences (xla's the same);
    against xla 1.0e-6, 3.3e-5."""
    cp_fb_orders(self, 4, "kv_gather", DUALPIPEV)

  @testing.needs_devices(8, "two stages of fsdp 1 x ep 4: cp 4 on an expert axis of 4")
  @testing.slow
  def test_cp4_ulysses_random_routing(self):
    """cp 4 (ulysses), random routing: against the monolith.  Measured (2026-12-12): the loss exact; phases 3.1e-6,
    decay 1.4e-4 (xla's 3.1e-6, 1.7e-4); against xla 9.9e-7, 4.9e-5."""
    cp_fb_orders(self, 4, "ulysses", DUALPIPEV, random_routing=True)

  @testing.needs_devices(8, "two stages of fsdp 2 x ep 2")
  @testing.slow
  def test_cp2_ulysses_fsdp2_ep2(self):
    """cp 2 (ulysses) on fsdp 2 x ep 2 (a CP group an 'expert' pair), top-k.  Measured (2026-12-12): the loss exact;
    phases 1.9e-6 max-rel, decay 2.2e-5 (xla's 1.9e-6, 1.9e-5); against xla 1.0e-6, 1.9e-5."""
    cp_fb_orders(self, 2, "ulysses", DUALPIPEV, fsdp=2, ep=2)


@testing.needs_devices(4)
class QwenFbPhasesRefusals(unittest.TestCase):
  """What --fb-order phases cannot run with, refused by message before anything is built: in the stage config
  (DeepSeek-V3's layers, every batch split -- Lineage's, the intra one, the stream mode -- grad_reduce 'microbatch',
  saved residuals, explicit sharding, tokamax's own-dtype accumulator), in the pipeline (an order without pairs, a
  split backward, fsdp_scope 'repeat', prefetch pins, a chunk 0 without layers), and on the command line.  Nothing
  compiles."""

  def test_stage_config(self):
    ph = dict(fb_order="phases")
    q = qtiny_xla(layers=4, fsdp=1, ep=2)
    with self.assertRaisesRegex(ValueError, "fb_order must be one of \\('xla', 'phases'\\), got 'auto'"):
      dataclasses.replace(q, fb_order="auto")
    cases = [
        (tiny(), "DeepSeek-V3's layers"),
        (dataclasses.replace(q, batch_split=True), "the intra batch split \\(batch_split_mode 'intra' halves"),
        (dataclasses.replace(q, grad_reduce="microbatch"), "grad_reduce 'microbatch'"),
        (dataclasses.replace(q, save_residuals=True), "save_residuals \\(the backward recomputes"),
        (dataclasses.replace(q, shard_mode="explicit"), "shard_mode 'explicit'"),
    ]
    for scfg, why in cases:
      with self.subTest(why=why), self.assertRaisesRegex(ValueError, "fb_order 'phases' cannot run with: .*" + why):
        dataclasses.replace(scfg, **ph)
    with self.assertRaisesRegex(ValueError, "fb_order 'phases' cannot run with: .*Lineage's batch split"):
      dataclasses.replace(lineage_scfg(), **ph)
    with self.assertRaisesRegex(ValueError, "batch_split_mode 'stream' \\(its stream programs are not driven"):
      dataclasses.replace(q, batch_split=True, batch_split_mode="stream", **ph)
    tk = dict(gmm_impl="tokamax", use_ragged_sort=False, inplace_dw=True, inplace_dw_any_dtype=True)
    with self.assertRaisesRegex(ValueError, "an accumulator of its own dtype inside tokamax's dW kernel"):
      dataclasses.replace(qtiny(layers=4, fsdp=1, ep=2, acc_dtype=jnp.float32, **tk), **ph)
    self.assertEqual(dataclasses.replace(q, **ph).fb_order, "phases")

  def test_pipeline(self):
    scfg = dataclasses.replace(qtiny_xla(layers=4, **testing.stage_axes()), fb_order="phases")
    kw = dict(n_stages=2, chunks_per_stage=2, n_micro=4, global_batch=16, seq=256)
    for plan, why in (
        (dict(schedule="breadth"), "an order without F&B pairs"),
        (dict(schedule="1f1b", fsdp_scope="step"), "an order without F&B pairs"),
        (dict(schedule="interleaved"), "an order without F&B pairs"),
        (dict(schedule="dualpipev", placement="v", pair_stages=()), "an order without F&B pairs"),
        (dict(schedule="dualpipev", placement="v", prefetch_pin="hn=c1"), "prefetch pins"),
        (dict(schedule="interleaved", pair_stages="all", fsdp_scope="repeat"), "fsdp_scope 'repeat'"),
        (dict(schedule="dualpipev", placement="v", layer_split=(0, 2, 1, 1)), "chunk\\(s\\) \\[0\\] without MoE layers"),
    ):
      with self.subTest(**{k: str(v) for k, v in plan.items()}):
        with self.assertRaisesRegex(ValueError, "fb_order 'phases' cannot run with: .*" + why):
          dsp.Pipeline(scfg, **{**kw, **plan})
    zb = dict(kw, chunks_per_stage=1, schedule="zbh1", zb_split_last=True)  # (two stages: the last chunk splits)
    with self.assertRaisesRegex(ValueError, "fb_order 'phases' cannot run with: .*a split backward"):
      dsp.Pipeline(scfg, **zb)

  def test_cli(self):
    """--fb-order on the command line: the StageConfig's field (default xla); phases with a DeepSeek-V3 model refused
    by build, an unknown order by the parser."""
    ap = dsp.make_parser()
    args = list(Q_TINY_ARGS) + "--schedule dualpipev --vv 2 --layer-split 1,1,1,1 --gbs 8 --mb 4".split()
    self.assertEqual(ap.parse_args(args).fb_order, "xla")
    p = dsp.build(ap.parse_args(args + ["--fb-order", "phases"]))
    self.assertEqual((p.scfg.fb_order, p.schedule, len(p.fuse) > 0), ("phases", "dualpipev", True))
    self.assertIn("sfb", "".join(p.program(op).__name__ for op in p.ops() if op.pair is not None))
    with self.assertRaisesRegex(ValueError, "fb_order 'phases' cannot run with: DeepSeek-V3's layers"):
      dsp.build(ap.parse_args("--layers 4 --stages 2 --vv 2 --schedule dualpipev --mb 4 --fb-order phases".split()))
    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
      ap.parse_args(args + ["--fb-order", "auto"])


# ------------------------------------------------------------ the time-balanced FSDP plan (--fsdp-pieces time)
# The local Qwen3.8 FSDP shapes at the model's widths and 4 layers (V=2: four one-layer chunks on two stages, or two two-layer
# chunks on one), as their runs give them, but for the kernels (pure JAX here: a plan's pieces do not depend on them)
FSDP_ARM_COMMON = (
    "--model qwen3.8-2.4t-a95b --seq 4096 --embed gather --routing random --ragged-sort off --gmm-impl ragged_dot "
    "--weight-dtype bfloat16 --acc-dtype bfloat16 --rs-dtype bfloat16 --remat-last --layers 4 --vv 2 "
    "--schedule breadth --fsdp-scope repeat --transport native --fsdp-pieces time --fsdp-cost-model tpu7x"
).split()
# Keyed by shape: fsdp<F>-ep<E> a stage's mesh, -split under batch split (M=4, the same tokens a step as unsplit M=8);
# fsdp2-ep4 is one stage of all 8 devices, the others two stages of 4.
FSDP_ARMS = {
    # fsdp 2 x ep 2 (an 'fsdp' pair across two chips), M=8, the last backward kept for rs_self
    "fsdp2-ep2": "--stages 2 --fsdp 2 --ep 2 --experts 64 --fsdp-collectives xla --ep-collectives xla --mb 8 --gbs 32 "
    "--layout slices --rs-reserve on",
    "fsdp2-ep2-split": "--stages 2 --fsdp 2 --ep 2 --experts 64 --fsdp-collectives xla --ep-collectives xla "
    "--batch-split --mb 4 --gbs 32 --layout slices",
    # one 8-device stage, fsdp 2 x ep 4 (the 'fsdp' pair on one chip), two-layer chunks, M=4
    "fsdp2-ep4": "--stages 1 --fsdp 2 --ep 4 --experts 128 --mb 4 --gbs 32",
    "fsdp1-ep4": "--stages 2 --fsdp 1 --ep 4 --experts 128 --mb 8 --gbs 32 --layout slices --rs-reserve on",
    "fsdp1-ep4-split": "--stages 2 --fsdp 1 --ep 4 --experts 128 --batch-split --mb 4 --gbs 32 --layout slices",
}


def fsdp_arm(arm, client="mcjax", *more, model="tpu7x"):
  """A shape's plan under the time-balanced pieces and TPU7x's cost model (`model`: 'tpu7x', or its refit
  'tpu7x-raw'), `more` flags over it, on CPU (nothing compiled): `client` 'mcjax' as one McJAX process plans it (two
  fake slices for --layout slices), 'pathways' as one Pathways client."""
  args = FSDP_ARM_COMMON + FSDP_ARMS[arm].split() + list(more)
  args[args.index("--fsdp-cost-model") + 1] = model
  a = dsp.make_parser().parse_args(args)
  with mock.patch.dict(os.environ, {"MPMD_FAKE_SLICES": "2" if "slices" in FSDP_ARMS[arm] else ""}):
    return dsp.build(a, proxy=(client == "pathways"))


def check_time_plan(t, p, tag):
  """Every collective of a time-balanced plan (`p.fsdp_cuts`): its pieces (ds_ep_test.check_fsdp_cut, against the
  leaves as ds_ep.fsdp_leaf_costs prices them on its stage, and the model's fixed cost: the hosts in execution order,
  a leaf's slices in host order, one fixed cost a host's run of them), each host's cap the margin times its window,
  every piece within its host's cap unless its leaf is cut as finely as its slicing allows (or cannot be cut) -- a
  host's load is not bounded: a collective that does not fit its hosts overloads them -- and its hosts on its
  chunk's stage -- a gather's among the ops of one visit of another chunk (pf_split of them at most), a
  reduce-scatter's gradient writers after its chunk's last write (rs_split at most) -- named by the plan's pf /
  rs_at; then the repeat plan walked op by op with the slices (ds_ep_test.check_repeat_plan)."""
  visits = {j: js for vs in p.visits for _, js in vs for j in js}
  for cut in p.fsdp_cuts:
    ch = p.chunks[cut.chunk]
    skip = cut_skip(p, cut)
    chips = lambda axes, s=ch.stage: p.chips_spanned(s, axes)
    leaves = ds_ep.fsdp_leaf_costs(p.stage_scfg[ch.stage], ch, cut.kind, p.fsdp_cost, chips, skip)
    check_fsdp_cut(t, cut, leaves, (tag, cut.kind, cut.chunk), p.fsdp_cost.fixed_ms)
    sl = {i: s for i, _, s in leaves}
    for j, pcs, pms, cap in zip(cut.hosts, cut.pieces, cut.piece_ms, cut.cap):
      w = p.fsdp_window(j, cut.kind)
      t.assertEqual(cap, None if w is None else p.fsdp_margin * w, (tag, j))
      for x, pc in zip(pcs, pms):
        if cap is not None and pc > cap + 1e-9:  # only a leaf that cannot be cut finer
          t.assertTrue(sl[x.leaf] is None or x.count == ds_ep.fsdp_piece_counts(*sl[x.leaf][1:])[-1], (tag, j, x))
      t.assertEqual(p.place[p.order[j][0]], ch.stage, (tag, j))
    if cut.kind == "G":
      t.assertLessEqual(len(cut.hosts), p.pf_split, tag)
      vis = visits[cut.hosts[0]]
      t.assertTrue(set(cut.hosts) <= set(vis) and p.order[vis[0]][0] != cut.chunk, (tag, cut.chunk, "one visit"))
      t.assertEqual(
          {p.pf[j] for j in cut.hosts}, {(cut.chunk, tuple(sorted({x.leaf for x in pcs}))) for pcs in cut.pieces}
      )
    else:
      t.assertLessEqual(len(cut.hosts), p.rs_split, tag)
      t.assertTrue(all(j > p.last_writer[cut.chunk] and p.order[j][1] in ("B", "W") for j in cut.hosts), tag)
      t.assertEqual(
          {j: p.rs_at[j] for j in cut.hosts},
          {j: (cut.chunk, tuple(sorted({x.leaf for x in pcs}))) for j, pcs in zip(cut.hosts, cut.pieces)},
      )
  t.assertEqual(set(p.pf_pieces), set(p.pf), tag)
  t.assertEqual(set(p.rs_pieces), set(p.rs_at), tag)
  check_repeat_plan(t, p)


@testing.needs_devices(8, "plans of two stages of fsdp 2 x ep 2 or fsdp 1 x ep 4, and of one of fsdp 2 x ep 4")
class QwenFsdpPiecesPlan(unittest.TestCase):
  """--fsdp-pieces time: the time-balanced FSDP plan (Pipeline._cut, ds_ep.fsdp_pieces), nothing compiled -- at
  Qwen3.8's widths on the local FSDP shapes under TPU7x's cost model, and on a tiny Qwen whose head and table are cut at
  M=4 as at M=8."""

  def test_tpu7x_plans_of_the_arms(self):
    """Every shape of FSDP_ARMS as McJAX and as a Pathways client plan it: every collective's pieces and hosts
    (`check_time_plan`); the chips TPU7x's groups span (an 'fsdp' pair across two chips under --layout slices, on one
    chip under fsdp_on_chip); and the measured costs: fsdp2-ep2's routed-expert gather (537 MB received a device over
    the pair across chips at 41 GB/s) and its head's (3051 MB over the stage, 2 chips, at 120), fsdp2-ep4's table
    over its whole 8-device stage (4 chips, 175) and its routed experts over an on-chip pair (85)."""
    for arm in FSDP_ARMS:
      for client in ("mcjax", "pathways"):
        with self.subTest(arm=arm, client=client):
          p = fsdp_arm(arm, client)
          self.assertEqual((p.fsdp_cost.name, p.pf_split, p.rs_split), ("tpu7x", p.M, p.M))
          check_time_plan(self, p, (arm, client))
          self.assertIn("fsdp pieces 'time' (tpu7x model", p.plan_summary())
    p = fsdp_arm("fsdp2-ep2")
    self.assertEqual([p.chips_spanned(1, ax) for ax in (("fsdp",), ("expert",), ("fsdp", "expert"))], [2, 1, 2])
    cost = dict(
        (i, c)
        for i, c, _ in ds_ep.fsdp_leaf_costs(
            p.stage_scfg[1], p.chunks[3], "G", p.fsdp_cost, functools.partial(p.chips_spanned, 1)
        )
    )
    names = p.leaf_names[3]
    self.assertAlmostEqual(
        cost[names.index("00.mlp.routed_experts.wi_0")], 0.5 * 32 * 8192 * 2048 * 2 / 41e6 + 0.15, places=6
    )
    self.assertAlmostEqual(cost[names.index("logits_dense")], 0.75 * 8192 * 248320 * 2 / 120e6 + 0.15, places=6)
    # fsdp2-ep2 under McJAX: chunk 3's gather over its 8 forward hosts carries the head in 5 pieces of 5.24 ms, the
    # routed stacks in 4 each; its reduce-scatter over 1B0-1B6, 1B7 kept for chunk 1's rs_self (--rs-reserve on)
    by = {(cut.kind, cut.chunk): cut for cut in p.fsdp_cuts}
    g3, r3 = by[("G", 3)], by[("R", 3)]
    self.assertEqual([p.op_name(j) for j in g3.hosts], [f"1F{m}" for m in range(8)])
    k = {x.leaf: x.count for pcs in g3.pieces for x in pcs}
    self.assertEqual((k[names.index("logits_dense")], k[names.index("00.mlp.routed_experts.wi_0")]), (5, 4))
    self.assertEqual([p.op_name(j) for j in r3.hosts], [f"1B{m}" for m in range(7)])
    self.assertEqual({p.op_name(j) for j in p.rs_self}, {"1B7", "0B7"})
    q = fsdp_arm("fsdp2-ep4", "pathways")
    self.assertEqual([q.chips_spanned(0, ax) for ax in (("fsdp",), ("expert",), ("fsdp", "expert"))], [1, 4, 4])
    cost = dict(
        (i, c)
        for i, c, _ in ds_ep.fsdp_leaf_costs(
            q.stage_scfg[0], q.chunks[0], "G", q.fsdp_cost, functools.partial(q.chips_spanned, 0)
        )
    )
    names = q.leaf_names[0]
    self.assertAlmostEqual(
        cost[names.index("token_embedder.embedding")], 7 / 8 * 248320 * 8192 * 2 / 175e6 + 0.15, places=6
    )
    self.assertAlmostEqual(
        cost[names.index("00.mlp.routed_experts.wi_0")], 0.5 * 32 * 8192 * 2048 * 2 / 85e6 + 0.15, places=6
    )
    # two-layer chunks: a window a layer (the fused last chunk's forward hosts chunk 0's gather: 2 x 4.5 under Pathways)
    self.assertEqual({q.fsdp_window(j) for j in q.pf if q.order[j][0] == 1}, {9.0})
    # fsdp1-ep4's chunk 2 gather fits its forward hosts whole (7.2 ms over 7 of 5.36): nothing is cut
    unsplit = {(cut.kind, cut.chunk): cut for cut in fsdp_arm("fsdp1-ep4").fsdp_cuts}
    self.assertTrue(all(x.whole for pcs in unsplit[("G", 2)].pieces for x in pcs))
    # fsdp1-ep4-split at fsdp 1: the routed stacks have nothing to reduce-scatter or gather (cost 0).  Chunk 2's
    # reduce-scatter puts its three one a host, 0B0-0B2, as the leaf plan does, not all three into one (their
    # accumulators and gradients live at once there); chunk 1's gather puts its copies into its last host, 3F3 (made
    # latest)
    split = fsdp_arm("fsdp1-ep4-split")
    by = {(cut.kind, cut.chunk): cut for cut in split.fsdp_cuts}
    for (kind, c), want in ((("R", 2), ["0B0", "0B1", "0B2"]), (("G", 1), ["3F3"] * 3)):
      names, cut = split.leaf_names[c], by[(kind, c)]
      routed = {names.index(f"00.mlp.routed_experts.{w}") for w in ("wi_0", "wi_1", "wo")}
      at = {x.leaf: split.op_name(j) for j, pcs in zip(cut.hosts, cut.pieces) for x in pcs if x.leaf in routed}
      self.assertEqual(sorted(at.values()), want, (kind, c))

  def test_tpu7x_raw_plans_of_the_arms(self):
    """The refit (--fsdp-cost-model tpu7x-raw) on every shape, as McJAX and as a Pathways client plan them, with the
    FSDP flags' tie, table and head (--fsdp-tie gap --embed-bwd storage --head-gather wait) and without: every
    collective's pieces and hosts (`check_time_plan`, each host's cap its window for its collective and its tie).
    fsdp2-ep2 under McJAX with the tie: chunk 1's re-gather in the fused last chunk's programs 3F0-3F7 takes their tie
    window (14 ms), so its three routed stacks go whole (11.8 ms each, under the cap), one each into the first three
    hosts 3F0-3F2; untied, or under Pathways (no tie window measured), they are cut.  fsdp2-ep2's chunk 3 gather,
    which its 8 forwards cannot hold (42 ms against 4.7 a host), keeps its first cut, the routed stacks in 4."""
    tie = ("--fsdp-tie", "gap", "--embed-bwd", "storage", "--head-gather", "wait")
    for arm in FSDP_ARMS:
      for client in ("mcjax", "pathways"):
        for more in ((), tie):
          with self.subTest(arm=arm, client=client, tie=bool(more)):
            tag = (arm, client, bool(more))
            p = fsdp_arm(arm, client, *more, model="tpu7x-raw")
            self.assertEqual(p.fsdp_cost.name, "tpu7x-raw")
            check_time_plan(self, p, tag)
            self.assertIn("fsdp pieces 'time' (tpu7x-raw model", p.plan_summary())
            # the record marks tied exactly the gather hosts the plan ties (and nothing untied); a tie window is a
            # program's (McJAX: 14 ms, whatever the fused last chunk's layers -- fsdp2-ep4's two), the untied window a
            # layer's (Pathways, where no tie window is measured)
            rec = p.fsdp_record()
            tied = {(c["kind"], h["j"]) for c in rec["cuts"] for h in c["hosts"] if h["tied"]}
            self.assertEqual(tied, {("G", j) for j in p.fsdp_ties}, tag)
            self.assertEqual(bool(p.fsdp_ties), bool(more), tag)
            if more:
              last = p.chunks[p.C - 1]
              want = 14.0 if client == "mcjax" else 4.45 * (last.n_moe + last.dense)
              self.assertEqual({p.fsdp_window(j) for j in p.fsdp_ties}, {want}, tag)
    for client, more, whole in (("mcjax", tie, True), ("mcjax", (), False), ("pathways", tie, False)):
      with self.subTest(client=client, tie=bool(more)):
        p = fsdp_arm("fsdp2-ep2", client, *more, model="tpu7x-raw")
        by = {(cut.kind, cut.chunk): cut for cut in p.fsdp_cuts}
        g1, g3 = by[("G", 1)], by[("G", 3)]
        names = p.leaf_names[1]
        routed = {names.index(f"00.mlp.routed_experts.{w}") for w in ("wi_0", "wi_1", "wo")}
        at = {x.leaf: (p.op_name(j), x.whole) for j, pcs in zip(g1.hosts, g1.pieces) for x in pcs if x.leaf in routed}
        if whole:
          self.assertEqual(sorted(at.values()), [("3F0", True), ("3F1", True), ("3F2", True)])
          self.assertEqual({p.fsdp_window(j) for j in g1.hosts}, {14.0})
          self.assertIn(", tied A 14 ms a program): host ms", p.plan_summary())
          rec = p.fsdp_record()
          self.assertEqual(rec["tie_windows"], {"A": 14.0})
          self.assertTrue(all(h["tied"] for c in rec["cuts"] if c["chunk"] == 1 and c["kind"] == "G" for h in c["hosts"]))
        else:
          self.assertFalse(any(w for _, w in at.values()), at)
          self.assertEqual({p.fsdp_window(j) for j in g1.hosts}, {4.45})
          self.assertNotIn("tied A", p.plan_summary())
        self.assertGreater(sum(g3.ms), 8 * 4.7)
        routed3 = {p.leaf_names[3].index(f"00.mlp.routed_experts.{w}") for w in ("wi_0", "wi_1", "wo")}
        self.assertEqual({x.count for pcs in g3.pieces for x in pcs if x.leaf in routed3}, {4}, client)
    # on CPU the refit's chips are TPU7x's too (two devices a chip): fsdp2-ep2's 'fsdp' pair across two chips,
    # fsdp2-ep4's on one
    p, q = fsdp_arm("fsdp2-ep2", model="tpu7x-raw"), fsdp_arm("fsdp2-ep4", "pathways", model="tpu7x-raw")
    self.assertEqual([p.chips_spanned(1, ax) for ax in (("fsdp",), ("expert",), ("fsdp", "expert"))], [2, 1, 2])
    self.assertEqual([q.chips_spanned(0, ax) for ax in (("fsdp",), ("expert",), ("fsdp", "expert"))], [1, 4, 4])

  def test_tpu7x_raw_combine_ties_of_the_arms(self):
    """--fsdp-combine-tie all under tpu7x-raw on FSDP_ARMS' unsplit shapes -- two stages of fsdp 2 x ep 2 at M=8 with
    --rs-reserve on, one stage of fsdp 2 x ep 4 with two-layer chunks, two stages of fsdp 1 x ep 4 at M=8 --, either
    client: the plan is the one without it (the same cuts, hosts and reduce-scatters), and the tied ops are the
    backwards of chunks other than the fused last one that host a gather or a reduce-scatter, none folding its own
    (--rs-reserve on), on every stage that has one."""
    for arm in ("fsdp2-ep2", "fsdp2-ep4", "fsdp1-ep4"):
      for client in ("pathways", "mcjax"):
        with self.subTest(arm=arm, client=client):
          p = fsdp_arm(arm, client, "--fsdp-combine-tie", "all", model="tpu7x-raw")
          q = fsdp_arm(arm, client, model="tpu7x-raw")
          self.assertEqual((p.fsdp_cuts, p.pf, p.rs_at, p.rs_self), (q.fsdp_cuts, q.pf, q.rs_at, q.rs_self))
          hosts = lambda j, c, k: k == "B" and c != p.C - 1 and (j in p.pf or j in p.rs_at)
          want = tuple(j for j, (c, k, _) in enumerate(p.order) if hosts(j, c, k))
          self.assertEqual(p.combine_ties, want)
          self.assertTrue(want)
          self.assertFalse(set(p.combine_ties) & set(p.rs_self))
          self.assertEqual(q.combine_ties, ())
          p = q = None
          gc.collect()

  def test_a_tie_window_is_a_programs(self):
    """The refit's tie window is one a program, not one a layer (ds_ep.FsdpCostModel.tie_window,
    Pipeline.fsdp_window): the tie holds a fused last chunk's gathers until every one of its layers is done, so a
    two-layer chunk's tied hosts get the 14 ms one-layer chunks measured under McJAX.  fsdp2-ep4's shape planned as
    McJAX (two two-layer chunks on one stage) with the tie and the table gathered (no --embed-bwd storage): the table
    (16.7 ms at the refit's rates) is cut in two and every tied host stays within 0.85 x 14 ms -- a window a layer
    (28 ms) let it ride whole in 1F0.  fsdp2-ep2's at --layers 8, M=4: chunk 1's re-gather (two layers' routed
    stacks, 83 ms), which its four tied hosts cannot hold, keeps its first cut, and the plan counts every host over
    its 14 ms window (a window a layer counted none)."""
    tie = ("--fsdp-tie", "gap", "--head-gather", "wait")
    p = fsdp_arm("fsdp2-ep4", "mcjax", *tie, model="tpu7x-raw")
    self.assertEqual([p.op_name(j) for j in p.fsdp_ties], ["1F0", "1F1", "1F2", "1F3"])
    self.assertEqual(p.chunks[1].n_moe + p.chunks[1].dense, 2)
    self.assertEqual({p.fsdp_window(j) for j in p.fsdp_ties}, {14.0})
    check_time_plan(self, p, "fsdp2-ep4 as McJAX, tied, table gathered")
    (g0,) = [c for c in p.fsdp_cuts if (c.kind, c.chunk) == ("G", 0)]
    self.assertTrue(all(x <= 0.85 * 14.0 + 1e-9 for x in g0.ms), g0.ms)
    table = p.leaf_names[0].index("token_embedder.embedding")
    at = sorted((p.op_name(j), x.count) for j, pcs in zip(g0.hosts, g0.pieces) for x in pcs if x.leaf == table)
    self.assertEqual(at, [("1F0", 2), ("1F1", 2)])
    q = fsdp_arm(
        "fsdp2-ep2", "mcjax", "--fsdp-tie", "gap", "--layers", "8", "--mb", "4", "--gbs", "16", model="tpu7x-raw"
    )
    self.assertEqual([q.op_name(j) for j in q.fsdp_ties], ["3F0", "3F1", "3F2", "3F3"])
    self.assertEqual({q.fsdp_window(j) for j in q.fsdp_ties}, {14.0})
    check_time_plan(self, q, "fsdp2-ep2 at 8 layers, M=4, tied")
    (g1,) = [c for c in q.fsdp_cuts if (c.kind, c.chunk) == ("G", 1)]
    rec = {h["op"]: h for c in q.fsdp_record()["cuts"] if (c["kind"], c["chunk"]) == ("G", 1) for h in c["hosts"]}
    self.assertEqual(sorted(rec), ["3F0", "3F1", "3F2", "3F3"])
    self.assertTrue(all(h["tied"] and h["window"] == 14.0 and h["load"] > 14.0 for h in rec.values()), rec)
    over = sum(h["load_minus_window"] for h in rec.values())
    self.assertAlmostEqual(over, sum(x - 14.0 for x in g1.ms), places=9)
    self.assertIn(f"load - window {over:.2f}", q.plan_summary())

  def tiny(self, M, **kw):
    """A tiny Qwen at fsdp 2 x ep 2 whose vocabulary (8192) makes the head and the table the biggest leaves, under
    the bytes model (no window: equal bytes a host): their gathers and reduce-scatters are cut at M=4 as at M=8."""
    scfg = qtiny(layers=4, fsdp=2, ep=2, **kw)
    scfg = dataclasses.replace(scfg, model=scfg.model.replace(vocab_size=8192))
    gbs = (8 if scfg.batch_split else 4) * M  # a row a device, two under batch split
    return pipe(scfg, n_micro=M, global_batch=gbs, schedule="breadth", fsdp_scope="repeat", fsdp_pieces="time")

  def test_head_and_table_cut_at_m4_and_m8(self):
    for M in (4, 8):
      for split in (False, True):
        with self.subTest(M=M, batch_split=split):
          p = self.tiny(M, batch_split=split)
          self.assertEqual((p.fsdp_cost.name, p.pf_split), ("bytes", M))
          check_time_plan(self, p, (M, split))
          cut = {
              (c.kind, c.chunk, p.leaf_names[c.chunk][x.leaf])
              for c in p.fsdp_cuts
              for pcs in c.pieces
              for x in pcs
              if not x.whole
          }
          for want in (("G", 3, "logits_dense"), ("G", 0, "token_embedder.embedding"), ("R", 3, "logits_dense")):
            self.assertIn(want, cut)

  def test_leaf_pieces_are_the_plan_as_it_was(self):
    """fsdp_pieces 'leaf' (the default): pf_split / rs_split 4, no time-balanced record, no descriptor naming
    pieces -- the plan an explicit pf_split / rs_split 4 gives, as before the time-balanced plan existed."""
    scfg = qtiny(layers=4, fsdp=2, ep=2)
    p = pipe(scfg, n_micro=8, global_batch=32, schedule="breadth", fsdp_scope="repeat")
    q = pipe(
        scfg,
        n_micro=8,
        global_batch=32,
        schedule="breadth",
        fsdp_scope="repeat",
        fsdp_pieces="leaf",
        pf_split=4,
        rs_split=4,
    )
    self.assertEqual(
        (p.pf_split, p.rs_split, p.fsdp_cost, p.fsdp_cuts, p.pf_pieces, p.rs_pieces), (4, 4, None, [], {}, {})
    )
    self.assertEqual((p.pf, p.rs_at, p.rs_self, p.final_slots), (q.pf, q.rs_at, q.rs_self, q.final_slots))
    self.assertFalse(any("pieces" in dict(kw) for op in p.ops() for _, kw in op.desc or ()))
    self.assertEqual(dsp.plan_fingerprint(p), dsp.plan_fingerprint(q))

  def test_a_cut_host_runs_a_part_of_slices(self):
    """A host whose pieces cut a leaf runs a gather / reduce-scatter part of slices: its descriptor names them, and
    its program is named after its first piece (`_ag<c>p<n>` / `_rs<c>p<n>`, n = ds_ep.PIECE_TAG x (leaf + 1) +
    index: no leaf id); a host of whole leaves keeps today's part, by leaf ids (nothing is compiled here).
    ds_ep_progbench's stash host programs, a stash-mode F or B with the host's own parts, refuse a host of slices
    (`no_slices`): a stash-mode program has no part of slices."""
    with warnings.catch_warnings():
      warnings.simplefilter("ignore")  # its import raises PJRT's queue: a warning off TPU
      from maxtext.experimental.mpmd.jax import ds_ep_progbench  # pylint: disable=import-outside-toplevel
    p = self.tiny(4)
    ops = p.ops()
    cut = [op for op in ops if p.fsdp_sliced(op.j, "G") or p.fsdp_sliced(op.j, "R")]
    whole = [op for op in ops if (op.pf or op.rs) and op not in cut]
    self.assertTrue(cut and whole)
    for op in whole:
      self.assertFalse(any("pieces" in dict(kw) for _, kw in op.desc))
      for kind in ("G", "R"):
        self.assertIsNone(ds_ep_progbench.no_slices(p, op.j, kind))
    for op in cut:
      kind = "G" if p.fsdp_sliced(op.j, "G") else "R"
      with self.assertRaisesRegex(SystemExit, f"{p.op_name(op.j)} carries a part of slices"):
        ds_ep_progbench.no_slices(p, op.j, kind)
    for op in cut:
      kind = "G" if p.fsdp_sliced(op.j, "G") else "R"
      pcs = op.pf_pieces if kind == "G" else op.rs_pieces
      self.assertTrue(any(dict(kw).get("pieces") == pcs for _, kw in op.desc))
      first = min(pcs, key=lambda x: (x.leaf, x.index))
      tag = f"_{'ag' if kind == 'G' else 'rs'}{(op.pf if kind == 'G' else op.rs)[0]}p"
      self.assertIn(f"{tag}{ds_ep.PIECE_TAG * (first.leaf + 1) + first.index}", p.program(op).__name__, p.op_name(op.j))

  @testing.slow
  def test_a_plan_of_whole_leaves_runs_as_the_leaf_plan(self):
    """A time-balanced plan that cuts no leaf runs today's programs, regrouped: at M=2 its hosts (a visit's 2 last
    ops) carry other leaf groups than leaf_groups' -- gathers are copies, so the gradients agree bit for bit, and the
    stage sumsqs, losses and params to 1e-6 (assert_same_run(regrouped): other reduce-scatter groups sum the stage's
    sumsq in another grouping) -- with fsdp 2 x ep 2's routed experts gathered."""
    scfg = qtiny_xla(layers=4, fsdp=2, ep=2)
    k = dict(n_micro=2, global_batch=8, schedule="breadth", fsdp_scope="repeat")
    p, q = pipe(scfg, fsdp_pieces="time", **k), pipe(scfg, **k)
    self.assertFalse(any(not x.whole for c in p.fsdp_cuts for pcs in c.pieces for x in pcs))
    self.assertNotEqual(p.pf, q.pf)  # other groups
    check_time_plan(self, p, "M=2")
    assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), "time vs leaf pieces", regrouped=True)

  def test_refusals(self):
    q = qtiny(layers=4, fsdp=2, ep=2)
    k = dict(n_micro=4, global_batch=16, schedule="breadth", fsdp_pieces="time")
    for why, kw in (
        ("no fusion plan", dict(overlap=False, fsdp_scope="step")),
        ("grad_reduce 'microbatch'", dict(scfg=dataclasses.replace(q, grad_reduce="microbatch"))),
        ("prefetch_pin", dict(prefetch_pin="y=00.mlp.routed_experts.wi_0")),
    ):
      with (
          self.subTest(why=why),
          self.assertRaisesRegex(ValueError, f"fsdp_pieces 'time' cannot plan with: .*{re.escape(why)}"),
      ):
        pipe(kw.pop("scfg", q), **k, **kw)
    with self.assertRaisesRegex(ValueError, "fsdp_pieces must be 'leaf' or 'time'"):
      pipe(q, **dict(k, fsdp_pieces="bytes"))
    with self.assertRaisesRegex(ValueError, "fsdp_margin"):
      pipe(q, **k, fsdp_margin=1.5)


@testing.needs_devices(8, "two stages of fsdp 2 x ep 2, one of fsdp 2 x ep 4")
class QwenFsdpSlices(unittest.TestCase):
  """--fsdp-pieces time's programs on Qwen chunks at fsdp 2 x ep 2 (the routed experts gathered), cut by the
  time-balanced plan under ds_ep_test.TINY_FSDP_COST: in_proj_qkvz in 9 slices, the routed stacks in 2 and 4,
  out_proj, the head and the table in 2 -- each host of a cut leaf a part of slices (ds_ep.ChunkPrograms._slices_part),
  the leaf assembled in a staging buffer from its first slices' host to its last one's (Pipeline.piece_runs)."""

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  @staticmethod
  def plan(M=4, **kw):
    """(the time-balanced pipeline, its Pipeline kwargs, its StageConfig): qtiny_xla at fsdp 2 x ep 2 (`kw`
    its fields), M microbatches of a row a device (two under batch split), breadth with weights per visit."""
    scfg = qtiny_xla(layers=4, fsdp=2, ep=2, **kw)
    k = dict(n_micro=M, global_batch=(8 if scfg.batch_split else 4) * M, schedule="breadth", fsdp_scope="repeat")
    return time_pipe(scfg, **k), k, scfg

  @staticmethod
  def desc_parts(p, c, desc):
    """The parts op descriptor `desc` composes (ChunkPrograms.program's)."""
    out = []
    for kind, kw in desc:
      kw = dict(kw)
      out.append(kw.pop("peer", p.progs[c]).part(kind, **kw))
    return out

  def test_programs_of_slices(self):
    """Nothing compiled.  The plan holds (check_time_plan), and cuts what TINY_FSDP_COST says: every class of the
    TPU plans' slices (dims 0 to 3; the routed stacks' accumulators partial over 'fsdp' alone).  Each cut host's
    descriptor names its pieces and its part of slices runs them (Pipeline.piece_runs); every program a step
    dispatches is a loop program to xprof_utils (`_PROG`), each with a name of its own on its stage -- so a host's
    exposure is its own row there; and ds_ep_aot.hbm_walk counts a cut leaf's staging buffer once,
    whole from its first slices on (with the plan's leaves whole, every visit starts on the leaf plan's weights,
    and the update on its gradients)."""
    from maxtext.experimental.mpmd.jax import ds_ep_aot
    from maxtext.experimental.mpmd.jax import xprof_utils as xprof

    p, k, scfg = self.plan()
    check_time_plan(self, p, "M=4")
    cut = {(c.kind, p.leaf_names[c.chunk][x.leaf], x.dim, x.count) for c in p.fsdp_cuts for pcs in c.pieces for x in pcs}
    for want in (
        ("G", "00.gdn.in_proj_qkvz", 2, 9),
        ("G", "00.mlp.routed_experts.wi_0", 3, 2),
        ("G", "00.mlp.routed_experts.wo", 2, 4),
        ("G", "00.gdn.out_proj", 1, 2),
        ("G", "logits_dense", 1, 2),
        ("G", "token_embedder.embedding", 0, 2),
        ("R", "00.mlp.routed_experts.wi_1", 3, 2),
        ("R", "logits_dense", 1, 2),
    ):
      self.assertIn(want, cut)
    hosts = 0
    for op in p.ops():
      for kind in ("G", "R"):
        runs, pcs = p.piece_runs(op.j, kind), p.fsdp_sliced(op.j, kind)
        self.assertEqual(runs is None, pcs is None, (p.op_name(op.j), kind))
        if runs is None:
          continue
        hosts += 1
        self.assertTrue(any(dict(kw).get("pieces") == pcs for kd, kw in op.desc if kd == kind), p.op_name(op.j))
        parts = [x for x in self.desc_parts(p, op.c, op.desc) if x.name.startswith("_ag" if kind == "G" else "_rs")]
        self.assertEqual([x.runs for x in parts], [runs], (p.op_name(op.j), kind))
    self.assertGreaterEqual(hosts, 20)
    names = collections.defaultdict(dict)  # stage -> {program name: descriptor}
    for c, desc in p.dispatched():
      name = p.progs[c].program(desc).__name__
      self.assertIsNotNone(xprof._PROG.match(f"jit_{name}"), name)
      self.assertEqual(names[p.place[c]].setdefault(name, desc), desc, f"two programs named {name}")
    for s in range(p.S):
      q = pipe(scfg, **k)
      got, want = (dict(ds_ep_aot.hbm_walk(r, s, trace=True)["trace"]) for r in (p, q))
      firsts = [p.op_name(js[0]) for _, js in p.visits[s][1:]]
      self.assertEqual([got[f]["weights"] for f in firsts], [want[f]["weights"] for f in firsts], s)
      at = f"update_s{s}"
      self.assertEqual((got[at]["grads"], got[at]["gacc"]), (want[at]["grads"], want[at]["gacc"]), s)

  def test_programs_trace(self):
    """Each cut host's program traced and lowered (nothing compiled), under XLA's collectives: a run of a cut leaf is
    gathered (reduce-scattered) as its slice -- an all_gather whose output, a reduce_scatter whose result is the run's
    extent along its dimension (a serialized gather at run time, the whole leaf moved in its first host, is not the
    plan) -- its slicing and its staging write under the collective's named scope (fsdp_all_gather /
    fsdp_reduce_scatter, as xprof's scopes read them); and every staging buffer a host continues is donated into its
    own output (written in place: no second copy of the leaf in HBM)."""
    p, _, _ = self.plan(fsdp_collectives="xla")
    shapes = {
        c: jax.tree.leaves(ds_ep.chunk_shapes(p.scfg, ch), is_leaf=ds_ep._is_shape) for c, ch in enumerate(p.chunks)
    }
    specs = {
        c: (
            jax.tree.leaves(ds_ep.chunk_storage_specs(ch), is_leaf=ds_ep._is_spec),
            jax.tree.leaves(ds_ep.chunk_compute_specs(ch), is_leaf=ds_ep._is_spec),
        )
        for c, ch in enumerate(p.chunks)
    }
    sizes = {"fsdp": 2, "expert": 2}

    def local(shape, spec, dim, n):
      spec = tuple(spec) + (None,) * (len(shape) - len(spec))
      out = [x // math.prod(sizes[a] for a in ds_ep._axes_of(d)) for x, d in zip(shape, spec)]
      out[dim] = n
      return tuple(out)

    def eqns(jaxpr, out=None):  # every equation, its sub-jaxprs' too: (primitive, name stack, output shapes)
      out = [] if out is None else out
      for e in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        out.append((e.primitive.name, str(e.source_info.name_stack), [tuple(v.aval.shape) for v in e.outvars]))
        for v in e.params.values():
          for sub in v if isinstance(v, (tuple, list)) else (v,):
            if hasattr(getattr(sub, "jaxpr", sub), "eqns"):
              eqns(sub, out)
      return out

    checked = 0
    for op in p.ops():
      kinds = [kd for kd in ("G", "R") if p.piece_runs(op.j, kd)]
      if not kinds:
        continue
      traced = p.progs[op.c].program(op.desc).trace(*p._desc_avals(op.c, op.desc))
      es = eqns(traced.jaxpr)
      for kd in kinds:
        runs = p.piece_runs(op.j, kd)
        b = (op.pf if kd == "G" else op.rs)[0]
        scope, prim = ("fsdp_all_gather", "all_gather") if kd == "G" else ("fsdp_reduce_scatter", "reduce_scatter")
        mine = collections.Counter(tuple(sh[0]) for pr, ns, sh in es if pr == prim and scope in ns)
        for i, r in runs.runs.items():
          if r is None:
            continue
          dim, a, z = r
          want = local(shapes[b][i], specs[b][1 if kd == "G" else 0][i], dim, z - a)
          self.assertGreater(mine[want], 0, (p.op_name(op.j), kd, p.leaf_names[b][i], want, sorted(mine)))
        cuts = sum(r is not None for r in runs.runs.values())
        scoped = lambda name: sum(pr == name and scope in ns for pr, ns, _ in es)
        self.assertGreaterEqual(scoped("dynamic_update_slice"), cuts, (p.op_name(op.j), kd))
        self.assertGreaterEqual(scoped("slice"), cuts, (p.op_name(op.j), kd))
        checked += 1
      want = staging_aliases(self.desc_parts(p, op.c, op.desc))
      got = io_aliases(traced.lower())
      self.assertEqual({a: got.get(a) for a in want}, want, (p.op_name(op.j), "staging written in place"))
    self.assertGreaterEqual(checked, 20)

  @testing.slow
  def test_runs_as_the_leaf_plan(self):
    """One microbatch loop and two steps of the cut plan as the leaf plan's -- gathers are copies, a reduce-scatter's
    slices its elements: every gradient bit for bit; the sumsqs, losses and params to 1e-6 (assert_same_run(regrouped):
    other hosts sum the stage's sumsq in another grouping) -- and the monolith's (`against_monolith`, the fp32
    bounds), at M=4 under each shard mode, under batch split, and at M=8 (8 hosts a visit) under XLA's collectives."""
    for what, kw, M in (
        ("auto", {}, 4),
        ("explicit", dict(shard_mode="explicit"), 4),
        ("batch split", dict(batch_split=True), 4),
        ("xla, M=8", dict(fsdp_collectives="xla"), 8),
    ):
      with self.subTest(what):
        p, k, scfg = self.plan(M, **kw)
        check_time_plan(self, p, what)
        self.assertGreaterEqual(sum(1 for op in p.ops() for kd in "GR" if p.piece_runs(op.j, kd)), 20, what)
        q = pipe(scfg, **k)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: time vs leaf pieces", regrouped=True)
        against_monolith(self, p, True)
        p = q = None
        gc.collect()

  @testing.slow
  def test_one_stage_of_fsdp_2_ep_4(self):
    """fsdp2-ep4's shape: one stage of all 8 devices, fsdp 2 x ep 4 (the routed experts gathered over the 'fsdp' pair, the
    rest over the whole stage), two two-layer chunks (V=2), M=4 without rs_reserve (so chunk 0's final
    reduce-scatter is a standalone reduce program), XLA's collectives, cut by TINY_FSDP_COST: one loop and two
    steps as the leaf plan's (assert_same_run(regrouped)) and the monolith's (against_monolith), under shard_mode auto
    and explicit -- the TPU7x runs' plan, which the two-stage tests do not run."""
    for what, kw in (("auto", {}), ("explicit", dict(shard_mode="explicit"))):
      with self.subTest(what):
        scfg = qtiny_xla(layers=4, fsdp=2, ep=4, fsdp_collectives="xla", **kw)
        k = dict(n_stages=1, chunks_per_stage=2, n_micro=4, global_batch=32, schedule="breadth", fsdp_scope="repeat")
        p, q = time_pipe(scfg, **k), pipe(scfg, **k)
        check_time_plan(self, p, what)
        self.assertEqual([len(ch.layers) for ch in p.chunks], [2, 2])
        self.assertTrue(p.final_slots[0], "a standalone reduce")
        self.assertGreaterEqual(sum(1 for op in p.ops() for kd in "GR" if p.piece_runs(op.j, kd)), 6, what)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: time vs leaf pieces", regrouped=True)
        against_monolith(self, p, True)
        p = q = None
        gc.collect()

  @testing.slow
  def test_runs_tied(self):
    """The refit's tie window (--fsdp-cost-model tpu7x-raw's: ds_ep_test.TINY_FSDP_COST_RAW) at the tiny widths, with
    --fsdp-tie gap: the tied fused last chunk's hosts packed to their tie window -- a plan TINY_FSDP_COST does not make
    -- run one loop and two steps as the leaf plan's (assert_same_run(regrouped)) and the monolith's, unsplit and under
    batch split, under XLA's collectives."""
    for what, kw in (("unsplit", {}), ("batch split", dict(batch_split=True))):
      with self.subTest(what):
        scfg = qtiny_xla(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", **kw)
        k = dict(
            n_micro=4,
            global_batch=(8 if scfg.batch_split else 4) * 4,
            schedule="breadth",
            fsdp_scope="repeat",
            fsdp_tie="gap",
        )
        p, q, r = time_pipe(scfg, fsdp_cost_model="tiny-raw", **k), pipe(scfg, **k), time_pipe(scfg, **k)
        check_time_plan(self, p, what)
        self.assertNotEqual(p.pf_pieces, r.pf_pieces, what)
        self.assertEqual({p.fsdp_window(j) for j in p.fsdp_ties}, {1.0}, what)
        self.assertGreaterEqual(sum(1 for op in p.ops() for kd in "GR" if p.piece_runs(op.j, kd)), 10, what)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: refit vs leaf pieces", regrouped=True)
        against_monolith(self, p, True)
        p = q = r = None
        gc.collect()

  @testing.slow
  def test_m8_rs_reserve(self):
    """M=8 with rs_reserve, the fsdp2-ep2 and fsdp1-ep4 shapes' setting (each stage's last backward kept for rs_self, a
    visit's other 7 backwards the reduce-scatter's hosts), cut by TINY_FSDP_COST: one loop and two steps as the leaf
    plan's with the same flags (assert_same_run(regrouped)) and the monolith's, under XLA's collectives, and under the
    permutes with batch split."""
    for what, kw in (("xla", dict(fsdp_collectives="xla")), ("ppermute, batch split", dict(batch_split=True))):
      with self.subTest(what):
        scfg = qtiny_xla(layers=4, fsdp=2, ep=2, **kw)
        M = 8
        k = dict(
            n_micro=M,
            global_batch=(8 if scfg.batch_split else 4) * M,
            schedule="breadth",
            fsdp_scope="repeat",
            rs_reserve=True,
        )
        p, q = time_pipe(scfg, **k), pipe(scfg, **k)
        check_time_plan(self, p, what)
        self.assertEqual(sorted(p.op_name(j) for j in p.rs_self), ["0B7", "1B7"], what)
        self.assertTrue(any(p.piece_runs(op.j, "R") for op in p.ops()), what)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: time vs leaf pieces", regrouped=True)
        against_monolith(self, p, True)
        p = q = None
        gc.collect()


# ------------------------------------------------------------ the FSDP tie
@testing.needs_devices(8, "two stages of fsdp 2 x ep 2")
class QwenFsdpTies(unittest.TestCase):
  """--fsdp-tie gap on Qwen chunks (ds_ep_test.FsdpTies' checks): tiny Qwen at fsdp 2 x ep 2 (the routed experts
  gathered) under XLA's collectives, V=2, M=4, breadth with weights per visit -- the fused last chunk's programs
  3F0-3F3, its gated attention layer, host chunk 1's gather (a Gated DeltaNet layer's) for its backward visit, each
  tied to its layer's output -- unsplit and under batch split (the native split, whose phases keep barriers of their
  own)."""

  KW = dict(n_micro=4, schedule="breadth", fsdp_scope="repeat")

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  def pipes(self, scfg, time=False):
    """(tied, untied) pipelines of `scfg` (a row a device, two under batch split), built without MaxText; `time`: cut by
    the time-balanced plan under ds_ep_test.TINY_FSDP_COST."""
    k = dict(global_batch=(32 if scfg.batch_split else 16), **self.KW)
    mk = time_pipe if time else pipe
    return mk(scfg, fsdp_tie="gap", **k), mk(scfg, **k)

  def test_structure(self):
    """Traced and lowered only.  Every tied program holds its tie (check_tied: the anchor after the attention layer
    and ahead of the head; every hosted collective out of the barrier) and its untied twin none (check_untied), unsplit
    and under batch split, each also with the layers rematerialized (remat_fused_last, the TPU7x runs' --remat-last:
    the tie outside the remat); lowered, a tied program has two optimization barriers more than its twin, both in the
    fsdp_tie scope."""
    for split, remat in ((False, False), (True, False), (False, True), (True, True)):
      scfg = qtiny_xla(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", batch_split=split, remat_fused_last=remat)
      p, q = self.pipes(scfg)
      what = (split, remat)
      self.assertEqual([p.op_name(j) for j in p.fsdp_ties], ["3F0", "3F1", "3F2", "3F3"], what)
      for j in p.fsdp_ties:
        check_tied(self, p, p.ops()[j], (what, p.op_name(j)))
        check_untied(self, q, q.ops()[j], (what, q.op_name(j)))
      j = p.fsdp_ties[-1]
      (n_p, tie_p), (n_q, tie_q) = lowered_ties(p, p.ops()[j]), lowered_ties(q, q.ops()[j])
      self.assertEqual((n_p - n_q, tie_p, tie_q), (2, 2, 0), what)

  @testing.slow
  def test_runs_bitwise(self):
    """One microbatch loop and two steps tied as untied, bit for bit (assert_same_run), the plan the untied one's
    (check_repeat_plan; check_time_plan for the cut plan): unsplit, under batch split, under shard_mode explicit, with
    the layers rematerialized and batch split (remat_fused_last: the TPU7x runs'), and cut by the time-balanced plan
    (the tied programs host parts of slices, their storage leaves tied); and the tied unsplit run against the monolith
    at the fp32 bounds (against_monolith)."""
    base = dict(layers=4, fsdp=2, ep=2, fsdp_collectives="xla")
    for what, kw, time in (
        ("unsplit", {}, False),
        ("batch split", dict(batch_split=True), False),
        ("explicit", dict(shard_mode="explicit"), False),
        ("remat, batch split", dict(remat_fused_last=True, batch_split=True), False),
        ("time pieces", {}, True),
    ):
      with self.subTest(what):
        p, q = self.pipes(qtiny_xla(**base, **kw), time)
        self.assertEqual(len(p.fsdp_ties), 4, what)
        if time:
          check_time_plan(self, p, what)
          self.assertTrue([j for j in p.fsdp_ties if p.piece_runs(j, "G")], "a tied program of slices")
          for j in p.fsdp_ties:
            check_tied(self, p, p.ops()[j], (what, p.op_name(j)))
        else:
          check_repeat_plan(self, p)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: tied vs untied")
        if what == "unsplit":
          against_monolith(self, p, True)
        p = q = None
        gc.collect()

  @testing.slow
  def test_bf16_programs_bitwise_without_excess_precision(self):
    """In bf16 (Q_TINY's dims, the pure-JAX kernels) every tied program equals its untied twin bit for bit, unsplit and
    under batch split, once both compile without excess precision (testing.NO_EXCESS_PRECISION)."""
    for split in (False, True):
      scfg = qtiny(
          layers=4, fsdp=2, ep=2, fsdp_collectives="xla", gmm_impl="ragged_dot", use_ragged_sort=False, batch_split=split
      )
      if not HAVE_TOKAMAX:
        scfg = dataclasses.replace(scfg, model=scfg.model.replace(attention_kernel="reference"))
      p, q = self.pipes(scfg)
      for j in p.fsdp_ties:
        got, want = (program_outputs(r, r.ops()[j], 11, testing.NO_EXCESS_PRECISION) for r in (p, q))
        for k, (a, b) in enumerate(zip(got, want, strict=True)):
          np.testing.assert_array_equal(a, b, err_msg=f"split {split}: {p.op_name(j)} output {k}")

  # How far the tie may move a bf16 program's values with XLA's excess precision on (its default), in bf16 ulps at an
  # output's largest element: the worst measured at tiny's widths is 4 (a first writer's fresh weight gradients, YNNPACK
  # fusions on; 2 with them off) and dx 2; the loss partials (fp32) move by 4.6e-5 relative at most.
  DRIFT_ULPS, DRIFT_LOSS = 8, 1e-3

  @testing.slow
  def test_bf16_drift_with_excess_precision(self):
    """In bf16 with XLA's excess precision on, as the TPU7x runs compile (Q_TINY's dims, the pure-JAX kernels, unsplit:
    under batch split the programs are bit for bit), every tied program against its untied twin: the hosted gather's
    outputs bit for bit (copies, the tie's barrier passes their storage leaves on unchanged), the loss partials within
    DRIFT_LOSS relative, and every other output -- dx, the fused chunk's gradients -- within DRIFT_ULPS bf16 ulps of its
    largest element: the barrier rounds y to bf16 where the untied program kept it in f32, a rounding's worth, and
    nothing beyond that may move them."""
    scfg = qtiny(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", gmm_impl="ragged_dot", use_ragged_sort=False)
    if not HAVE_TOKAMAX:
      scfg = dataclasses.replace(scfg, model=scfg.model.replace(attention_kernel="reference"))
    p, q = self.pipes(scfg)
    moved = 0
    for j in p.fsdp_ties:
      op = p.ops()[j]
      got, want = (program_outputs(r, r.ops()[j], 11) for r in (p, q))
      self.assertEqual(len(got), len(want))
      n_g = len(op.pf[1])  # the gather part's outputs, last
      for k, (a, b) in enumerate(zip(got, want)):
        tag = f"{p.op_name(j)} output {k} {a.shape} {a.dtype}"
        if k >= len(got) - n_g:
          np.testing.assert_array_equal(a, b, err_msg=tag + ": a gathered leaf")
          continue
        a64, b64 = (x.astype(np.float32).astype(np.float64) for x in (a, b))
        d = float(np.max(np.abs(a64 - b64))) if a.size else 0.0
        moved += d > 0
        if a.shape == (q.M,):  # the loss partials
          self.assertLessEqual(d, self.DRIFT_LOSS * float(np.max(np.abs(b64))), tag)
          continue
        top = float(np.max(np.abs(b64)))
        ulp = 2.0 ** (np.floor(np.log2(top)) - 7) if top else 0.0  # bf16's at the largest element
        self.assertLessEqual(d, self.DRIFT_ULPS * ulp, f"{tag}: {d / ulp if ulp else d:.2f} bf16 ulps")
    self.assertGreater(moved, 0, "nothing moved: the drift this test bounds is gone (bit for bit now: hold it so)")


@testing.needs_devices(8, "two stages of fsdp 2 x ep 2")
class QwenCombineTies(unittest.TestCase):
  """--fsdp-combine-tie (ds_ep "FSDP ties"): the collectives a backward's program hosts under --fsdp-scope repeat wait
  for the cotangent of its first MoE layer's sorted tokens through one optimization barrier, so that on TPU they wait
  out that layer's combine and run in the backward's tail; no forward is tied.  Tiny Qwen at fsdp 2 x ep 2 (the
  routed experts gathered) under XLA's collectives, V=2, M=4, breadth with weights per visit, unsplit: chunk 0's
  gather in 2B0-2B3 and the reduce-scatters of chunks 2 and 3 in 0B0-0B3 and 1B0-1B3 tied; chunk 2's gather in
  0F1-0F3, chunk 3's in 1F0-1F3 and chunk 1's in 3F0-3F3 (the fused last chunk) not."""

  KW = dict(n_micro=4, schedule="breadth", fsdp_scope="repeat", global_batch=16)

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  @staticmethod
  def scfg(**kw):
    return qtiny_xla(**{**dict(layers=4, fsdp=2, ep=2, fsdp_collectives="xla"), **kw})

  def pipes(self, time=False, **kw):
    """(tied, untied) pipelines (fsdp_combine_tie 'all' / 'off'), built without MaxText; `time`: cut by the
    time-balanced plan under ds_ep_test.TINY_FSDP_COST."""
    mk = time_pipe if time else pipe
    return mk(self.scfg(), fsdp_combine_tie="all", **self.KW, **kw), mk(self.scfg(), **self.KW, **kw)

  def test_plan(self):
    """Every backward that hosts a gather or a reduce-scatter but the one folding its own (rs_self), of a chunk other
    than the fused last one, is tied, and no forward -- the untied pipeline ties none -- and the plan's summary names
    them; the fusion plan is the untied one's."""
    p, q = self.pipes()
    tied = [p.op_name(j) for j in p.combine_ties]
    hosts = lambda j, k: k == "B" and (j in p.pf or j in p.rs_at) and j not in p.rs_self
    want = [p.op_name(j) for j, (c, k, _) in enumerate(p.order) if c != p.C - 1 and hosts(j, k)]
    self.assertEqual(tied, want)
    self.assertTrue({"2B0", "0B0", "1B0"} <= set(tied), tied)
    self.assertFalse({"0F0", "0F1", "1F0", "3F0"} & set(tied), tied)
    self.assertEqual(q.combine_ties, ())
    self.assertEqual((p.pf, p.rs_at, p.rs_self), (q.pf, q.rs_at, q.rs_self))
    self.assertIn(
        "fsdp combine tie (all): collectives held for the first MoE layer's combine in " + " ".join(tied), p.summary()
    )
    self.assertNotIn("combine tie", q.summary())
    # with rs_reserve a stage's last backward folds its own reduce-scatter (rs_self): never tied, though it hosts
    # nothing else
    r = pipe(self.scfg(), fsdp_combine_tie="all", rs_reserve=True, **self.KW)
    self.assertTrue(r.rs_self, "no backward folds its own reduce-scatter")
    self.assertFalse(set(r.rs_self) & set(r.combine_ties), [r.op_name(j) for j in r.rs_self])
    self.assertTrue(r.combine_ties)

  def test_structure(self):
    """Traced only.  Every tied program holds its tie -- one barrier under the fsdp_tie scope takes every argument of
    its hosted parts, and every hosted collective comes out of it (check_combine_tied) -- and its untied twin none;
    under the leaf plan and the time-balanced plan (parts of slices)."""
    for time in (False, True):
      p, q = self.pipes(time)
      for j in p.combine_ties:
        tag = (time, p.op_name(j))
        check_combine_tied(self, p, p.ops()[j], tag)
        r = combine_tie_report(q, q.ops()[j])
        self.assertEqual((r["barriers"], [prim for prim, tied, _ in r["fsdp"] if tied]), ([], []), tag)
      p = q = None
      gc.collect()

  @testing.slow
  def test_runs_bitwise(self):
    """One microbatch loop and two steps tied as untied, bit for bit (assert_same_run, fp32): under the leaf plan and
    the time-balanced plan."""
    for time in (False, True):
      with self.subTest(time=time):
        p, q = self.pipes(time)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"time {time}: tied vs untied")
        p = q = None
        gc.collect()

  def test_refusals(self):
    """What holds no anchor is refused by name, before anything is built: batch split, saved residuals, fsdp_scope
    'step' (a stash order the Qwen family refuses already)."""
    for kw, sk, msg in (
        (dict(global_batch=32), dict(batch_split=True), "batch split"),
        ({}, dict(save_residuals=True), "save_residuals"),
        (dict(fsdp_scope="step"), {}, "fsdp_scope 'step'"),
    ):
      with self.subTest(msg):
        k = {**self.KW, **kw}
        with self.assertRaisesRegex(ValueError, "fsdp_combine_tie 'all' cannot tie with: .*" + re.escape(msg)):
          pipe(self.scfg(**sk), fsdp_combine_tie="all", **k)
    with self.assertRaisesRegex(ValueError, "fsdp_combine_tie must be 'off' or 'all'"):
      pipe(self.scfg(), fsdp_combine_tie="split", **self.KW)

  def test_part_refusals(self):
    """Nothing traced.  A part refuses a combine tie by name where it has no anchor (ds_ep.ChunkPrograms.part): a part
    of any kind but 'B'; a backward (`_check_ctie`) in stash mode, folding its own reduce-scatter (rs_self), of a
    batch-split chunk, of a chunk with no MoE layer -- a layer split's empty first chunk, whose hosting backwards the
    pipeline ties and refuses as it builds their programs --, counting the routed bias's expert counts (DeepSeek's
    routed-bias update: refused as the pipeline builds a tied program too), keeping an accumulator of its own dtype
    (tokamax_gmm's dw32, where tokamax is installed) or on Lineage's layers (a stand-in region).  compose refuses a
    combine-tied part alone, beside another tied part (a combine tie or an FSDP tie) and beside a part of another
    kind, and composes it with a gather or a reduce-scatter beside it, as the pipeline does."""
    anchor = "a combine tie anchors on a backward's first MoE layer ('B'), not on a '{}' part"
    cannot = "chunk {}: a combine tie cannot anchor with: {}"
    q = pipe(self.scfg(), **self.KW)
    c0, c1, c2 = q.chunks[:3]
    for kind, prog, kw in (
        ("F", q.progs[1], {}),
        ("A", q.progs[3], dict(acc=True)),
        ("G", q.progs[3], dict(other=c1)),
        ("R", q.progs[0], dict(other=c2)),
    ):
      with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, re.escape(anchor.format(kind))):
        prog.part(kind, ctie=True, **kw)
    bs = pipe(self.scfg(batch_split=True), **{**self.KW, "global_batch": 32})
    for what, prog, kw, why in (
        ("stash", q.progs[1], dict(stash="attn", acc=True), "a stash part"),
        ("rs_self", q.progs[1], dict(acc=True, rs_self=1), "rs_self (its own reduce-scatter)"),
        ("batch split", bs.progs[1], dict(acc=True), "batch split"),
    ):
      with self.subTest(what), self.assertRaisesRegex(ValueError, re.escape(cannot.format(1, why)) + "$"):
        prog.part("B", ctie=True, **kw)
    # a layer split's empty first chunk: 0B0-0B3 host chunk 2's reduce-scatter, so the pipeline ties them
    e = pipe(self.scfg(), layer_split=(0, 2, 1, 1), fsdp_combine_tie="all", **self.KW)
    self.assertEqual((e.chunks[0].n_moe, e.chunks[0].dense), (0, 0))
    j0 = e.order.index((0, "B", 0))
    self.assertIn(j0, e.combine_ties)
    with self.assertRaisesRegex(ValueError, re.escape(cannot.format(0, "no MoE layer")) + "$"):
      e.program(e.ops()[j0])
    # DeepSeek's routed-bias update: every chunk with MoE layers counts
    ds = tiny_xla(layers=4, fsdp=2, ep=2, fsdp_collectives="xla")
    ds = dataclasses.replace(
        ds, random_routing=False, model=ds.model.replace(routed_bias=True, routed_bias_update_rate=0.01)
    )
    rb = pipe(ds, fsdp_combine_tie="all", **self.KW)
    j = rb.combine_ties[0]
    with self.assertRaisesRegex(ValueError, re.escape(cannot.format(rb.order[j][0], "the routed bias's counts")) + "$"):
      rb.program(rb.ops()[j])
    if HAVE_TOKAMAX:  # tokamax_gmm's in-place dW into an fp32 accumulator of bf16 weights (its dw32)
      dw32 = dict(gmm_impl="tokamax", inplace_dw=True, inplace_dw_any_dtype=True, acc_dtype=jnp.float32)
      t = pipe(qtiny(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", use_ragged_sort=False, **dw32), **self.KW)
      why = "an accumulator of its own dtype (tokamax_gmm's dw32)"
      with self.assertRaisesRegex(ValueError, re.escape(cannot.format(1, why)) + "$"):
        t.progs[1].part("B", acc=True, ctie=True)
    with lineage_stand_in():
      lp = pipe(lineage_scfg(fsdp_collectives="xla"), n_micro=2, global_batch=16, fsdp_scope="step")
      with self.assertRaisesRegex(ValueError, re.escape(cannot.format(0, "Lineage's layers; batch split")) + "$"):
        lp.progs[0].part("B", acc=True, ctie=True)
    # compose: chunk 0's backward hosts chunk 2's reduce-scatter (0B0), chunk 2's chunk 0's gather (2B0)
    b0, b1, b2 = (q.progs[c].part("B", acc=True, ctie=True) for c in range(3))
    g, r = q.progs[2].part("G", other=c0), q.progs[0].part("R", other=c2)
    a, ga = q.progs[3].part("A", acc=True, tie=True), q.progs[3].part("G", other=c1)
    f, untied = q.progs[2].part("F"), q.progs[2].part("B", acc=True)
    for what, s, parts in (
        ("alone", 0, [b0]),
        ("two tied", 0, [b0, b2, g]),
        ("an FSDP tie", 1, [b1, a, ga]),
        ("a forward", 0, [b0, g, f]),
        ("an untied backward", 0, [b0, r, untied]),
    ):
      with self.subTest(what), self.assertRaisesRegex(ValueError, "bwd_x: a combine tie holds one backward's part"):
        ds_ep.compose(q.meshes[s], parts, "bwd_x")
    self.assertTrue(ds_ep.compose(q.meshes[0], [b2, g], "bwd_c2_ag0"))
    self.assertTrue(ds_ep.compose(q.meshes[0], [b0, r], "bwd_c0_rs2"))

  @testing.slow
  def test_bf16_programs_bitwise_without_excess_precision(self):
    """In bf16 (Q_TINY's dims, the pure-JAX kernels) every combine-tied program equals its untied twin bit for bit once
    both compile without excess precision (testing.NO_EXCESS_PRECISION) -- what pathways_test.CombineTiesOnTpu holds
    on a TPU's compiler."""
    scfg = qtiny(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", gmm_impl="ragged_dot", use_ragged_sort=False)
    if not HAVE_TOKAMAX:
      scfg = dataclasses.replace(scfg, model=scfg.model.replace(attention_kernel="reference"))
    p, q = pipe(scfg, fsdp_combine_tie="all", **self.KW), pipe(scfg, **self.KW)
    self.assertEqual(len(p.combine_ties), 12)
    for j in p.combine_ties:
      got, want = (program_outputs(r, r.ops()[j], 11, testing.NO_EXCESS_PRECISION) for r in (p, q))
      for k, (a, b) in enumerate(zip(got, want, strict=True)):
        np.testing.assert_array_equal(a, b, err_msg=f"{p.op_name(j)} output {k}")

  @testing.slow
  def test_runs_as_the_other_fsdp_flags_alone(self):
    """--fsdp-combine-tie all and --self-prefetch off over --fsdp-pieces time (cut by ds_ep_test.TINY_FSDP_COST),
    --fsdp-tie gap, --embed-bwd storage, --head-gather wait and --rs-end all, against those five alone: one loop and
    two steps bit for bit (assert_same_run, fp32).  Every flag acts -- the tied backwards include chunk 0's, which
    read the table in place, chunk 3's head is held and stage 1 reduces at its end -- and the plan holds
    (check_time_plan).  pathways_test.CombineTiesOnTpu runs the same pair on a TPU."""
    scfg = self.scfg(iota_embed=False)
    fs = dict(fsdp_tie="gap", embed_bwd="storage", head_gather="wait", rs_end="all", **self.KW)
    p, q = time_pipe(scfg, fsdp_combine_tie="all", self_prefetch=False, **fs), time_pipe(scfg, **fs)
    check_time_plan(self, p, "combine tie and self-prefetch off over the other flags")
    self.assertFalse(p.self_prefetch)
    self.assertTrue(set(p.combine_ties) & set(p.table_reads), [p.op_name(j) for j in p.table_reads])
    self.assertEqual((list(p.held), sorted(s for s, x in p.rs_end_plan.items() if x.moved)), ([3], [1]))
    got, want = mode_run(p, 1, 2), mode_run(q, 1, 2)
    assert_same_run(self, got, want, "combine tie and self-prefetch off vs the other flags alone")


@testing.needs_devices(8, "two stages of fsdp 2 x ep 2, one of fsdp 2 x ep 4")
class QwenSelfPrefetchFlag(unittest.TestCase):
  """--self-prefetch off: the update gathers the first chunk whole, and its first forward, 0F0, hosts the next visit's
  gather like the stage's other forwards (--fsdp-scope repeat) -- one host more for it.  Tiny Qwen at fsdp 2 x ep 2,
  V=2, M=4, breadth with weights per visit, cut by the time-balanced plan; and one stage of fsdp 2 x ep 4 at Qwen3.8's
  widths (two-layer chunks, M=4)."""

  KW = dict(n_micro=4, schedule="breadth", fsdp_scope="repeat", global_batch=16)

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  def pipes(self):
    """(off, on) pipelines, cut by the time plan under ds_ep_test.TINY_FSDP_COST, built without MaxText."""
    scfg = qtiny_xla(layers=4, fsdp=2, ep=2, fsdp_collectives="xla")
    return time_pipe(scfg, self_prefetch=False, **self.KW), time_pipe(scfg, **self.KW)

  def test_plan(self):
    """Off: no self-prefetch, the update gathers chunk 0 whole, and 0F0 is the first host of chunk 2's gather; on, 0F0
    gathers chunk 0's routed experts and hosts nothing else.  The flag reaches the Pipeline; check_time_plan holds."""
    p, q = self.pipes()
    j0 = p.order.index((0, "F", 0))
    self.assertEqual((p.self_prefetch, p.routed_leaves, p.self_pf_at), (False, None, None))
    self.assertEqual(p.first_leaves, [None, None])
    self.assertEqual(p.pf[j0][0], 2)
    self.assertEqual(min(j for j, (c, _) in p.pf.items() if c == 2), j0)
    self.assertEqual(len([j for j, (c, _) in p.pf.items() if c == 2]), 4)
    self.assertEqual((q.self_prefetch, q.self_pf_at), (True, j0))
    self.assertNotIn(j0, q.pf)
    self.assertEqual(len([j for j, (c, _) in q.pf.items() if c == 2]), 3)
    check_time_plan(self, p, "self-prefetch off")
    a = dsp.make_parser().parse_args(["--self-prefetch", "off"])
    self.assertEqual(a.self_prefetch, "off")
    self.assertEqual(dsp.make_parser().parse_args([]).self_prefetch, "on")

  def test_one_stage_two_layer_chunks(self):
    """One stage of fsdp 2 x ep 4 at Qwen3.8's widths, two-layer chunks, M=4 (FSDP_ARMS' 'fsdp2-ep4'), under tpu7x-raw
    as a Pathways client: off, chunk 1's gather has 4 hosts, 0F0 among them; on, 3."""
    for flag, n in (("off", 4), ("on", 3)):
      with self.subTest(flag=flag):
        p = fsdp_arm("fsdp2-ep4", "pathways", "--self-prefetch", flag, model="tpu7x-raw")
        (cut,) = [c for c in p.fsdp_cuts if (c.kind, c.chunk) == ("G", 1)]
        self.assertEqual(len(cut.hosts), n)
        self.assertEqual(p.order.index((0, "F", 0)) in cut.hosts, flag == "off")
        check_time_plan(self, p, ("one stage, two-layer chunks", flag))
        p = None
        gc.collect()

  @testing.slow
  def test_runs_as_with_it(self):
    """One microbatch loop and two steps off as on, bit for bit: the gathers move hosts, and a gather is a copy."""
    p, q = self.pipes()
    assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), "self-prefetch off vs on")


@testing.needs_devices(8, "two stages of fsdp 2 x ep 2")
class QwenEmbedBwdStorage(unittest.TestCase):
  """--embed-bwd storage on Qwen chunks (ds_ep_test.EmbedBwdStorage's checks): tiny Qwen at fsdp 2 x ep 2 (the routed
  experts gathered) under XLA's collectives, V=2, M=4, breadth with weights per visit, the gather embedding -- chunk
  0's backward visit 0B0-0B3, a Gated DeltaNet layer's, takes the table as it is stored, and its gather in 2B0-2B3
  leaves the table out -- unsplit and under batch split (the native split, whose backward recomputes the whole split
  chunk from the embedding's output)."""

  KW = dict(n_micro=4, schedule="breadth", fsdp_scope="repeat")

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  @staticmethod
  def scfg(**kw):
    return qtiny_xla(**{**dict(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", iota_embed=False), **kw})

  def pipes(self, scfg, time=False):
    """(storage, gather) pipelines of `scfg` (a row a device, two under batch split), built without MaxText; `time`: cut
    by the time-balanced plan under ds_ep_test.TINY_FSDP_COST."""
    k = dict(global_batch=(32 if scfg.batch_split else 16), **self.KW)
    mk = time_pipe if time else pipe
    return mk(scfg, embed_bwd="storage", **k), mk(scfg, **k)

  def test_plan_and_structure(self):
    """Lowered only, unsplit and under batch split: chunk 0's backward visit 0B0-0B3 reads the table in place, and only
    their 'B' parts say so; its gather in 2B0-2B3 takes the gather plan's leaves but the table (check_repeat_plan, the
    gather plan's peaks); each of the visit's programs takes the table as stored, prunes it and lowers to the gather
    plan's text (table_report)."""
    for split in (False, True):
      p, q = self.pipes(self.scfg(batch_split=split))
      t = p.leaf_names[0].index("token_embedder.embedding")
      self.assertEqual([p.op_name(j) for j in sorted(p.table_reads)], ["0B0", "0B1", "0B2", "0B3"], split)
      self.assertEqual([p.op_name(j) for j in sorted(p.table_gather)], ["2B0", "2B1", "2B2", "2B3"], split)
      got = lambda r: set().union(*(set(g) for b, g in r.pf.values() if b == 0))
      self.assertEqual(got(p), got(q) - {t}, split)
      self.assertEqual(sorted(op.j for op in p.ops() if has_table(op)), sorted(p.table_reads), split)
      self.assertEqual(check_repeat_plan(self, p), check_repeat_plan(self, q), split)
      for j in sorted(p.table_reads):
        table_report(self, p, q, j, (split, p.op_name(j)))

  @testing.slow
  def test_runs_bitwise(self):
    """One microbatch loop and two steps reading the table in place as gathering it, bit for bit (assert_same_run), the
    plan holding (check_repeat_plan; check_time_plan for the cut plan): unsplit, under batch split, under shard_mode
    explicit, and cut by the time-balanced plan; and the unsplit run against the monolith at the fp32 bounds
    (against_monolith)."""
    for what, kw, time in (
        ("unsplit", {}, False),
        ("batch split", dict(batch_split=True), False),
        ("explicit", dict(shard_mode="explicit"), False),
        ("time pieces", {}, True),
    ):
      with self.subTest(what):
        p, q = self.pipes(self.scfg(**kw), time)
        self.assertEqual(len(p.table_reads), 4, what)
        if time:
          check_time_plan(self, p, what)
        else:
          check_repeat_plan(self, p)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: storage vs gather")
        if what == "unsplit":
          against_monolith(self, p, True)
        p = q = None
        gc.collect()


@testing.needs_devices(8, "two stages of fsdp 2 x ep 2")
class QwenHeadGather(unittest.TestCase):
  """--head-gather update on Qwen chunks (ds_ep_test.HeadGatherUpdate's checks): tiny Qwen at fsdp 2 x ep 2 under XLA's
  collectives, V=2, M=4, breadth with weights per visit -- stage 1's update gathers the fused last chunk's head, held
  until chunk 3's visit, whose gather in 1F0-1F3 leaves it out -- unsplit and under batch split; and the FSDP flags
  together (--fsdp-pieces time, --fsdp-tie gap, --embed-bwd storage, --head-gather update)."""

  KW = dict(n_micro=4, schedule="breadth", fsdp_scope="repeat")

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  @staticmethod
  def scfg(**kw):
    return qtiny_xla(**{**dict(layers=4, fsdp=2, ep=2, fsdp_collectives="xla"), **kw})

  def pipes(self, scfg, time=False, **on):
    """(on, off) pipelines of `scfg` (a row a device, two under batch split), built without MaxText, `on` the flags of
    the first (default --head-gather update); `time`: both cut by the time-balanced plan under
    ds_ep_test.TINY_FSDP_COST."""
    k = dict(global_batch=(32 if scfg.batch_split else 16), **self.KW)
    mk = time_pipe if time else pipe
    return mk(scfg, **(on or dict(head_gather="update")), **k), mk(scfg, **k)

  def test_plan(self):
    """Traced only, unsplit and under batch split: stage 1's update holds chunk 3's head, which chunk 3's gather in
    1F0-1F3 leaves out (check_repeat_plan, the visit plan's peaks), every other descriptor the visit plan's; its
    update_gather and gather_first return the head's compute copy after chunk 1 (held_outputs).  Under --head-gather
    wait the same plan, the head returned by gather_held instead (held_outputs: the update returns chunk 1 alone)."""
    for split in (False, True):
      for hg in ("update", "wait"):
        p, q = self.pipes(self.scfg(batch_split=split), head_gather=hg)
        tag = (split, hg)
        h = p.leaf_names[3].index("logits_dense")
        hosts = [p.op_name(j) for j in sorted(p.held_gather)]
        self.assertEqual((p.held, hosts), ({3: (h,)}, ["1F0", "1F1", "1F2", "1F3"]), tag)
        got = lambda r: set().union(*(set(g) for b, g in r.pf.values() if b == 3))
        self.assertEqual(got(p), got(q) - {h}, tag)
        rest = lambda r: [op.desc for op in r.ops() if op.j not in p.held_gather]
        self.assertEqual(rest(p), rest(q), tag)
        self.assertEqual(check_repeat_plan(self, p), check_repeat_plan(self, q), tag)
        self.assertEqual(p.stages[1].held_apart, hg == "wait", tag)
        self.assertEqual(len(held_outputs(self, p, 1, tag)), 1)

  @testing.slow
  def test_runs_bitwise(self):
    """One microbatch loop and two steps holding the head as gathering it in its visit, bit for bit (assert_same_run),
    the plan holding (check_repeat_plan; check_time_plan for the cut plans): unsplit, under batch split, under
    shard_mode explicit, and cut by the time-balanced plan; the unsplit run against the monolith at the fp32 bounds
    (against_monolith).  And the FSDP flags together -- the cut plan with the tie, the table read in place and the head
    held, unsplit and under batch split -- as the cut plan alone, bit for bit (fp32: the tie's barrier moves no
    rounding)."""
    fl = dict(fsdp_tie="gap", embed_bwd="storage", head_gather="update")
    for what, kw, time, on in (
        ("unsplit", {}, False, {}),
        ("batch split", dict(batch_split=True), False, {}),
        ("explicit", dict(shard_mode="explicit"), False, {}),
        ("time pieces", {}, True, {}),
        ("FSDP flags", dict(iota_embed=False), True, fl),
        ("FSDP flags, batch split", dict(iota_embed=False, batch_split=True), True, fl),
    ):
      with self.subTest(what):
        p, q = self.pipes(self.scfg(**kw), time, **on)
        self.assertEqual(list(p.held), [3], what)
        if on:
          self.assertEqual((len(p.fsdp_ties), len(p.table_reads)), (4, 4), what)
        if time:
          check_time_plan(self, p, what)
        else:
          check_repeat_plan(self, p)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: on vs off")
        if what == "unsplit":
          against_monolith(self, p, True)
        p = q = None
        gc.collect()


# The flags-off fsdp2-ep2 McJAX run's program costs (xprof_utils costs of its trace, TPU7x-8, 2026-12-05): the drains
# QwenRsEnd's TPU7x runs weigh (--costs), in place of the default table's, which is not Qwen3.8's.
QWEN38_FSDP2_EP2_COSTS = dict(F0=29.54, F1=29.1, F2=29.34, B0=90.34, B1=86.23, B2=86.15, A=131.81, F=29.22, B=86.19)
# ... and its flags-off Pathways run's (xprof_utils costs of its trace, 2026-12-05), with the drain it measured on stage 1
# between 1B7 and the update (drain1; the simulation on these costs gives 123.2 ms)
QWEN38_FSDP2_EP2_PW_COSTS = dict(
    F0=32.56, F1=32.38, F2=32.22, B0=93.11, B1=88.98, B2=89.14, A=140.67, F=32.3, B=89.06, drain0=0.02, drain1=149.54
)


@testing.needs_devices(8, "two stages of fsdp 2 x ep 2, and two fake slices of fsdp 1 x ep 4")
class QwenRsEnd(unittest.TestCase):
  """--rs-end all on Qwen chunks (ds_ep_test.RsEnd's checks, check_rs_end): tiny Qwen at fsdp 2 x ep 2 under XLA's
  collectives, V=2, M=4, breadth with weights per visit -- stage 1 reduces chunks 1 and 3 in one program after its last
  backward -- unsplit and under batch split; and the TPU7x runs' decisions at Qwen3.8's widths."""

  KW = dict(n_micro=4, schedule="breadth", fsdp_scope="repeat")

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  @staticmethod
  def scfg(**kw):
    return qtiny_xla(**{**dict(layers=4, fsdp=2, ep=2, fsdp_collectives="xla"), **kw})

  def pipes(self, scfg, time=False, both=None, **on):
    """(all, sync) pipelines of `scfg` (a row a device, two under batch split), built without MaxText: `both` the flags
    of the two, `on` the first's besides rs_end 'all'; under the TPU7x cost model, or `time`: cut by the time-balanced
    plan under ds_ep_test.TINY_FSDP_COST, its model."""
    k = dict(global_batch=(32 if scfg.batch_split else 16), **self.KW, **(both or {}))
    mk = time_pipe if time else functools.partial(pipe, fsdp_cost_model="tpu7x")
    return mk(scfg, rs_end="all", **on, **k), mk(scfg, **k)

  def test_plan(self):
    """Nothing compiled, unsplit and under batch split: stage 1 fits and reduces c[1, 3] after 1B3, stage 0 keeps its
    plan, the gathers are the sync plan's (check_rs_end, check_repeat_plan's peaks)."""
    for split in (False, True):
      p, q = self.pipes(self.scfg(batch_split=split))
      self.assertEqual(check_rs_end(self, p, q, split), {1}, split)
      self.assertEqual(p.final_slots[1], (0, 1), split)

  def test_qwen38_two_stage_plans(self):
    """The two-stage TPU7x runs' plans at Qwen3.8's widths (TPU7x's cost model, nothing compiled), each against its sync
    plan (check_rs_end).  fsdp2-ep2's stage 1 holds c[1, 3], about 128 ms of reduce-scatters.  On the program costs of
    its flags-off McJAX run (QWEN38_FSDP2_EP2_COSTS) it moves under McJAX, where chunk 0's stage is synchronous (its
    strip holds chip (0,0,0): sync_collective_stages patched -- on CPU none is) and its reduce-scatter folded into 0B7
    is TensorCore time after the backward's (a drain near the 189 ms the run measured between 1B7 and the update), and
    keeps its plan as one Pathways client, whose offloaded stage 0 may hide that reduce-scatter behind 0B7 (the model's
    least: the cost table's B0, the copy).  fsdp1-ep4-split's stage 1 (c[1, 3] at fsdp 1 x ep 4: about 47 ms) moves on
    the default costs under both clients."""

    def arm(name, client, *more, sync0=False):
      a = dsp.make_parser().parse_args(FSDP_ARM_COMMON + FSDP_ARMS[name].split() + list(more))
      env = {"MPMD_FAKE_SLICES": "2" if "slices" in FSDP_ARMS[name] else ""}
      rule = (lambda meshes: frozenset({0})) if sync0 else dsp.sync_collective_stages
      with mock.patch.dict(os.environ, env), mock.patch.object(dsp, "sync_collective_stages", rule):
        return dsp.build(a, proxy=(client == "pathways"))

    costs = ["--costs", json.dumps(QWEN38_FSDP2_EP2_COSTS)]
    pw = {k: v for k, v in QWEN38_FSDP2_EP2_PW_COSTS.items() if not k.startswith("drain")}
    raw = ["--fsdp-cost-model", "tpu7x-raw"]  # (the last --fsdp-cost-model given wins)
    for name, client, more, sync0, want in (
        ("fsdp2-ep2", "mcjax", costs, True, {1}),
        ("fsdp2-ep2", "pathways", costs, False, set()),
        ("fsdp1-ep4-split", "mcjax", [], True, {1}),
        ("fsdp1-ep4-split", "pathways", [], False, {1}),
        # the refit's reduce (raw time, about 109 ms): moves under McJAX; under Pathways on the simulated drain of the
        # run's own costs (123.2 ms) it keeps its plan, on the drain the run measured (149.5) it moves -- which the
        # 'tpu7x' estimate (128.1 ms) misses by 1 ms
        ("fsdp2-ep2", "mcjax", costs + raw, True, {1}),
        ("fsdp2-ep2", "pathways", ["--costs", json.dumps(pw)] + raw, False, set()),
        ("fsdp2-ep2", "pathways", ["--costs", json.dumps(QWEN38_FSDP2_EP2_PW_COSTS)] + raw, False, {1}),
        ("fsdp2-ep2", "pathways", ["--costs", json.dumps(QWEN38_FSDP2_EP2_PW_COSTS)], False, set()),
    ):
      with self.subTest(arm=name, client=client):
        p, q = (arm(name, client, *more, *x, sync0=sync0) for x in (["--rs-end", "all"], []))
        self.assertEqual(p.sync_stages, frozenset({0} if sync0 else ()))
        self.assertEqual(check_rs_end(self, p, q, (name, client)), want)
        self.assertEqual(p.rs_end_plan[1].chunks, (1, 3))
        if name == "fsdp2-ep2":
          lo, hi = (108, 110) if "tpu7x-raw" in more else (127, 130)
          self.assertTrue(lo < p.rs_end_plan[1].ms < hi, p.rs_end_plan[1])
          self.assertIn("drains on the --costs program costs", p.rs_end_summary())
          if "drain1" in json.loads(more[more.index("--costs") + 1]):
            self.assertEqual(p.rs_end_plan[1].drain, 149.54)
            self.assertIn("ms drain (measured; simulated 123.2)", p.rs_end_summary())
            self.assertIn("program costs, measured ones of the --costs JSON): s1", p.rs_end_summary())

  @testing.slow
  def test_runs_bitwise(self):
    """One microbatch loop and two steps reducing stage 1 at its end as the sync plan does in its backwards: every
    gradient bit for bit, the sumsqs and what follows within 1e-6 (assert_same_run regrouped), the plan holding
    (check_rs_end): unsplit, under batch split, under shard_mode explicit, cut by the time-balanced plan, and the FSDP
    flags together (--fsdp-pieces time, --fsdp-tie gap, --embed-bwd storage, --head-gather update) with it against them
    without it, unsplit and under batch split; the unsplit run against the monolith at the fp32 bounds
    (against_monolith)."""
    fl = dict(fsdp_tie="gap", embed_bwd="storage", head_gather="update")
    for what, kw, time, both in (
        ("unsplit", {}, False, None),
        ("batch split", dict(batch_split=True), False, None),
        ("explicit", dict(shard_mode="explicit"), False, None),
        ("time pieces", {}, True, None),
        ("FSDP flags", dict(iota_embed=False), True, fl),
        ("FSDP flags, batch split", dict(iota_embed=False, batch_split=True), True, fl),
    ):
      with self.subTest(what):
        p, q = self.pipes(self.scfg(**kw), time, both)
        self.assertEqual(check_rs_end(self, p, q, what), {1}, what)
        if both:
          self.assertEqual((len(p.fsdp_ties), len(p.table_reads), list(p.held)), (4, 4, [3]), what)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: all vs sync", regrouped=True)
        if what == "unsplit":
          against_monolith(self, p, True)
        p = q = None
        gc.collect()


@testing.needs_devices(8, "two stages of fsdp 2 x ep 2, one of fsdp 2 x ep 4")
class QwenFsdpFlags(unittest.TestCase):
  """The FSDP flag set at once against every flag off: --fsdp-pieces time (cut by ds_ep_test.TINY_FSDP_COST), --fsdp-tie
  gap, --embed-bwd storage, --head-gather wait and --rs-end all, on tiny Qwen under XLA's collectives, V=2, M=4,
  breadth with weights per visit.  Each flag's own class holds it against the plan without it; this one runs them
  together against the default plan, on the shapes of the TPU7x FSDP runs: two stages of fsdp 2 x ep 2 (every flag
  acts: chunk 3's head gathered at stage 1's step start, stage 1 reducing at its end), unsplit -- and against the
  monolith -- and under batch split; and one stage of fsdp 2 x ep 4, where the head and the end reduce stay put
  and the tie's 1F0-1F3 host chunk 0's re-gather, from which --embed-bwd storage takes the table.  A step is the default
  plan's but for the regrouped sumsqs (assert_same_run regrouped; fp32: the tie's barrier moves no rounding).  Each
  shape also plans with ds_ep_test.TINY_FSDP_COST_RAW, whose tie window (--fsdp-cost-model tpu7x-raw's, one a program)
  packs the tied programs' gathers otherwise, with the other flags at once."""

  FLAGS = dict(fsdp_tie="gap", embed_bwd="storage", head_gather="wait", rs_end="all")
  KW = dict(n_micro=4, schedule="breadth", fsdp_scope="repeat")

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  def run_pair(self, scfg, what, monolith, model="tiny", **kw):
    """(FLAGS, off) pipelines of `scfg` (KW, `kw` over it), FLAGS cut by the tiny model `model` (TINY_FSDP_MODELS:
    under 'tiny-raw' every tied host's window its tie window, once a program): the cut plan checked (check_time_plan),
    every tied program's tie (check_tied), one loop and two steps as the default plan's (regrouped), the FLAGS one
    against the monolith if `monolith` -> (the FLAGS pipeline's (ties, table reads, held, stages reducing at their end)
    by op name,
    its plan summary)."""
    k = {**self.KW, **kw}
    p, q = time_pipe(scfg, **self.FLAGS, fsdp_cost_model=model, **k), pipe(scfg, **k)
    check_time_plan(self, p, what)
    tw, last = TINY_FSDP_MODELS[model].tie_windows, p.chunks[p.C - 1]
    want = tw["A"] if tw else TINY_FSDP_MODELS[model].windows["A"] * (last.n_moe + last.dense)
    self.assertEqual({p.fsdp_window(j) for j in p.fsdp_ties}, {want}, what)
    for j in p.fsdp_ties:
      check_tied(self, p, p.ops()[j], (what, p.op_name(j)))
    got = (
        [p.op_name(j) for j in p.fsdp_ties],
        sorted(map(p.op_name, p.table_reads)),
        dict(p.held),
        sorted(s for s, r in p.rs_end_plan.items() if r.moved),
    )
    summary = p.summary()
    assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"{what}: the FSDP flags vs none", regrouped=True)
    if monolith:
      against_monolith(self, p, True)
    return got, summary

  @testing.slow
  def test_two_stages_of_fsdp_2_ep_2(self):
    """Two stages of fsdp 2 x ep 2, unsplit (and against the monolith) and under batch split: ties in 3F0-3F3, the
    table read in place by 0B0-0B3, chunk 3's head held (gathered at stage 1's step start), stage 1 reducing c[1, 3] at
    its end."""
    for what, kw, model in (
        ("unsplit", {}, "tiny"),
        ("batch split", dict(batch_split=True), "tiny"),
        ("unsplit, the refit's tie window", {}, "tiny-raw"),
    ):
      with self.subTest(what):
        scfg = qtiny_xla(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", iota_embed=False, **kw)
        got, _ = self.run_pair(scfg, what, what == "unsplit", model, global_batch=32 if kw else 16)
        self.assertEqual(got[0], ["3F0", "3F1", "3F2", "3F3"], what)
        self.assertEqual(got[1], ["0B0", "0B1", "0B2", "0B3"], what)
        self.assertEqual((list(got[2]), got[3]), ([3], [1]), what)

  @testing.slow
  def test_one_stage_of_fsdp_2_ep_4(self):
    """One stage of all 8 devices (fsdp 2 x ep 4), two two-layer chunks, under shard_mode auto (and
    against the monolith) and explicit: ties in 1F0-1F3, the hosts of chunk 0's re-gather for 0B0-0B3, which read the
    table in place; no head held and no stage weighed for the end reduce (one stage), as the summary says."""
    for what, kw, model in (
        ("auto", {}, "tiny"),
        ("explicit", dict(shard_mode="explicit"), "tiny"),
        ("auto, the refit's tie window", {}, "tiny-raw"),
    ):
      with self.subTest(what):
        scfg = qtiny_xla(layers=4, fsdp=2, ep=4, fsdp_collectives="xla", iota_embed=False, **kw)
        k = dict(n_stages=1, chunks_per_stage=2, global_batch=32)
        got, summary = self.run_pair(scfg, what, what == "auto", model, **k)
        self.assertEqual(got, (["1F0", "1F1", "1F2", "1F3"], ["0B0", "0B1", "0B2", "0B3"], {}, []), what)
        why = "head gather (wait): none (the fused last chunk is on chunk 0's stage s0, which has no wait before its"
        self.assertIn(why, summary)
        self.assertRegex(summary, r"rs end \(all; [^)]*\): none \(no stage but chunk 0's, s0")


# ------------------------------------------------------------ the FSDP flags and the plain orders under --cp
@testing.needs_devices(8, "two stages of fsdp 2 x ep 2 (cp 2: a CP group an 'fsdp' row)")
class QwenContextParallelFsdp(unittest.TestCase):
  """The FSDP overlap's flags, the shard modes and the plain orders under --cp 2 on Qwen3.5-family chunks, each taken
  there because it runs the context-parallel layers as the plan without it does, bit for bit: tiny Qwen at the
  context-parallel test shape (qcp_xla: 8 query / 4 kv heads, Gated DeltaNet chunks of 32) at seq 256, so a row
  of 128 tokens holds 4 delta-rule chunks, at fsdp 2 x ep 2 (a CP group an 'fsdp' row; the routed experts gathered)
  under XLA's collectives, V=2, M=4, breadth with weights per visit, R = 2 rows a device (a row a half under
  --batch-split), unsplit and batch-split.  The flag set at once -- --fsdp-pieces time (cut by
  ds_ep_test.TINY_FSDP_COST), --fsdp-tie gap, --embed-bwd storage, --head-gather wait and --rs-end all -- without the
  clip, and under --max-inflight-programs 1; --head-gather update, --self-prefetch off, the prefetch pins by SPEC,
  --fsdp-combine-tie all (unsplit: a batch-split backward holds no anchor for it, refused by name); shard_mode explicit
  against auto; --fsdp-scope repeat against step, and the plain orders (gpipe, 1f1b, interleaved) against breadth's
  under the step scope.  Each plan is checked as without context parallelism.  Without the flags, layers of this shape
  -- at seq 512, in two-layer chunks -- are held against the whole sequences by QwenContextParallel and
  QwenContextParallelBatchSplit."""

  FLAGS = dict(fsdp_tie="gap", embed_bwd="storage", head_gather="wait", rs_end="all")
  KW = dict(n_micro=4, global_batch=16, schedule="breadth", fsdp_scope="repeat")
  PINS = "hn=00.mlp.routed_experts.wi_0,00.mlp.routed_experts.wo"

  def tearDown(self):
    gc.collect()  # (ds_ep_test.RepeatScope.tearDown's reason)

  @staticmethod
  def scfg(batch_split, **kw):
    base = dict(layers=4, fsdp=2, ep=2, fsdp_collectives="xla", iota_embed=False, cp=2, batch_split=batch_split)
    return qcp_xla(**{**base, **kw})

  def test_plans(self):
    """Traced only, unsplit and under batch split at cp 2 (R = 2 rows a device, each of 4 delta-rule chunks; 4 kv
    heads): the flag set's plan is the plan without context parallelism -- its pieces and hosts (check_time_plan), ties
    in 3F0-3F3 each holding its tie (check_tied), the table read in place by 0B0-0B3, chunk 3's head held by stage 1's
    update and returned by gather_held (held_outputs), stage 1 reducing c[1, 3] at its end (check_rs_end, against the
    set without --rs-end); the pins by SPEC pin the forwards that host the gathers, each with one barrier more than
    unpinned (qwen_cp_mixer's mix_post ties mb0's post-attention norm); unsplit, the combine tie's backwards each hold
    their tie (check_combine_tied), and under batch split it is refused by name."""
    for split in (False, True):
      with self.subTest(batch_split=split):
        tag = ("batch split" if split else "unsplit", "cp 2")
        p = time_pipe(self.scfg(split), **self.FLAGS, **self.KW)
        q = time_pipe(self.scfg(split), **{**self.FLAGS, "rs_end": "sync"}, **self.KW)
        self.assertEqual((p.cp, p.rows // 4, p.scfg.batch_split), (2, 2, split))
        cfg = p.scfg.model
        self.assertEqual((p.row_len // cfg.gdn_chunk_size, cfg.num_kv_heads, cfg.num_query_heads), (4, 4, 8), tag)
        check_time_plan(self, p, tag)
        self.assertEqual([p.op_name(j) for j in p.fsdp_ties], ["3F0", "3F1", "3F2", "3F3"], tag)
        for j in p.fsdp_ties:
          check_tied(self, p, p.ops()[j], (tag, p.op_name(j)))
        self.assertEqual(sorted(map(p.op_name, p.table_reads)), ["0B0", "0B1", "0B2", "0B3"], tag)
        self.assertEqual(list(p.held), [3], tag)
        self.assertEqual(len(held_outputs(self, p, 1, tag)), 1)
        self.assertEqual(check_rs_end(self, p, q, tag), {1}, tag)
        pinned, plain = pipe(self.scfg(split), prefetch_pin=self.PINS, **self.KW), pipe(self.scfg(split), **self.KW)
        self.assertTrue(pinned.pins, tag)
        self.assertLessEqual(set(pinned.pins), set(pinned.gathering_forwards()), tag)
        for j in pinned.pins:  # the pin's one barrier, at mb0's post-attention norm (mb1's segments run untied)
          tied, real = [], ds_ep._tie

          def spy(point, v, real=real, tied=tied):  # the points traced while the pins are registered
            if ds_ep._PINS.regs is not None:
              tied.append(point)
            return real(point, v)

          with mock.patch.object(ds_ep, "_tie", spy):
            got = _count_eqns(_program_jaxpr(pinned, pinned.ops()[j]), "optimization_barrier")
          want = _count_eqns(_program_jaxpr(plain, plain.ops()[j]), "optimization_barrier")
          self.assertEqual(got, want + 1, (tag, pinned.op_name(j)))
          n = len(pinned.chunks[pinned.order[j][0]].layers)
          self.assertEqual(tied.count("hn"), n, (tag, pinned.op_name(j), "hn tied once a layer: mb0's, mb1 untied"))
        p = q = pinned = plain = None
    p = pipe(self.scfg(False), fsdp_combine_tie="all", **self.KW)
    self.assertTrue(p.combine_ties)
    for j in p.combine_ties:
      check_combine_tied(self, p, p.ops()[j], ("unsplit, cp 2", p.op_name(j)))
    with self.assertRaisesRegex(ValueError, "fsdp_combine_tie 'all' cannot tie with: .*batch split"):
      pipe(self.scfg(True), fsdp_combine_tie="all", **self.KW)

  @testing.slow
  def test_flag_set_runs_bitwise(self):
    """One microbatch loop and two steps under the flag set (cut by the time-balanced plan) as under none, without the
    clip (grad_clip 0), unsplit and under batch split: every gradient leaf, the loss and every step's loss and params
    bit for bit, the stage sumsqs and the gradient norms within a relative 1e-6 (assert_same_run regrouped, unclipped);
    and the flag set under --max-inflight-programs 1 as unbounded, bit for bit.  Why without the clip: --rs-end all
    sums a stage's sumsq in other groups, so the global gradient norm can round one float32 ulp apart from the plain
    plan's, and an active clip (the norm above grad_clip) scales every gradient by grad_clip / norm, which carries that
    ulp into every parameter.  At this shape, with XLA:CPU's YNNPACK fusions off, the batch-split pair's first norms
    came out 1.06e-7 relative apart (1.12, against the default clip of 1) with every gradient leaf bit for bit, and two
    steps left 57 params leaves past assert_same_run's relative 1e-6; without the clip every params leaf agreed bit for
    bit (2026-12-08).  So the pair runs without it, and holds the params bit for bit, more than the clipped bound of a
    relative 1e-6 could.  The class's other pairs keep the clip: their sumsqs sum in the same groups, so their norms and
    clipped updates agree bit for bit."""
    for split in (False, True):
      with self.subTest(batch_split=split):
        what = f"cp 2, {'batch split' if split else 'unsplit'}, grad_clip 0"
        scfg = self.scfg(split, grad_clip=0.0)
        self.assertEqual(scfg.grad_clip, 0.0)
        flags = mode_run(time_pipe(scfg, **self.FLAGS, **self.KW), 1, 2)
        plain = mode_run(pipe(scfg, **self.KW), 1, 2)
        self.assertEqual(assert_same_run(self, flags, plain, what, regrouped=True, unclipped=True), [], what)
        bounded = time_pipe(scfg, max_inflight=1, **self.FLAGS, **self.KW)
        self.assertEqual(bounded.max_inflight, 1)
        assert_same_run(self, mode_run(bounded, 1, 2), flags, f"{what}: --max-inflight-programs 1 vs unbounded")

  @testing.slow
  def test_each_flag_runs_bitwise(self):
    """One microbatch loop and two steps bit for bit (assert_same_run), each against the same plan without the flag:
    under batch split --head-gather update, --self-prefetch off (both cut by the time-balanced plan) and the prefetch
    pins by SPEC; unsplit --fsdp-combine-tie all."""
    for what, split, mk, on in (
        ("head gather update", True, pipe, dict(head_gather="update")),
        ("self-prefetch off", True, time_pipe, dict(self_prefetch=False)),
        ("prefetch pins", True, pipe, dict(prefetch_pin=self.PINS)),
        ("combine tie", False, pipe, dict(fsdp_combine_tie="all")),
    ):
      with self.subTest(what):
        p, q = mk(self.scfg(split), **on, **self.KW), mk(self.scfg(split), **self.KW)
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"cp 2: {what} vs without")
        p = q = None

  @testing.slow
  def test_explicit_runs_as_auto(self):
    """shard_mode explicit (typed stage programs) runs one microbatch loop and two steps as auto, bit for bit, at cp 2,
    unsplit and under batch split: the cp = 1 bar (ds_ep_test.CPPipeline.test_cp2_explicit_vs_auto's for DeepSeek-V3's
    MLA, QwenFsdpTies' and QwenRsEnd's explicit cases for the Qwen3.5 family)."""
    for split in (False, True):
      with self.subTest(batch_split=split):
        p = pipe(self.scfg(split, shard_mode="explicit"), **self.KW)
        q = pipe(self.scfg(split), **self.KW)
        self.assertEqual((p.scfg.shard_mode, q.scfg.shard_mode), ("explicit", "auto"))
        assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), f"cp 2, batch split {split}: explicit vs auto")

  @testing.slow
  def test_repeat_scope_and_plain_orders_run_bitwise(self):
    """At cp 2 on two stages of fsdp 1 x ep 2 (a CP group the ring; V=2, M=2, R = 2; the class's layers), unsplit and
    under batch split: --fsdp-scope repeat runs one microbatch loop and two steps as step (check_repeat_plan); and under
    the step scope the plain orders -- gpipe, 1f1b, the interleaved order -- run as breadth: the same programs, every
    chunk's gradient writes in microbatch order, bit for bit."""
    for split in (False, True):
      scfg = qcp_xla(layers=4, fsdp=1, ep=2, cp=2, batch_split=split)
      k = dict(n_micro=2, global_batch=4)
      step = mode_run(pipe(scfg, schedule="breadth", fsdp_scope="step", **k), 1, 2)
      with self.subTest(batch_split=split, fsdp_scope="repeat"):
        p = pipe(scfg, schedule="breadth", fsdp_scope="repeat", **k)
        self.assertEqual((p.rows // 2, max(check_repeat_plan(self, p))), (2, 2))
        assert_same_run(self, mode_run(p, 1, 2), step, f"cp 2, batch split {split}: repeat vs step")
      for schedule in ("gpipe", "1f1b", "interleaved"):
        with self.subTest(batch_split=split, schedule=schedule):
          p = pipe(scfg, schedule=schedule, fsdp_scope="step", **k)
          self.assertTrue(p.schedule_name.startswith(schedule), p.schedule_name)
          assert_same_run(self, mode_run(p, 1, 2), step, f"cp 2, batch split {split}: {schedule} vs breadth")
      p = None


# ------------------------------------------------------------ megablox's dW accumulated in place
def megablox_cp(cp=2, layers=4, **kw):
  """qtiny()'s megablox experts (interpret mode off TPU) at the context-parallel shape Q_CP, fp32 compute and
  accumulators, top-k routing, the argsort dispatch (MaxText's ring_ragged_sort moves bf16 rows), fsdp 1 x ep 2."""
  scfg = qtiny(layers=layers, fsdp=1, ep=2, cp=cp, random_routing=False, use_ragged_sort=False, **kw)
  return dataclasses.replace(scfg, model=scfg.model.replace(**Q_CP, dtype=jnp.float32))


@pytest.mark.scheduled_only
@testing.needs_devices(8, "two stages of fsdp 2 x ep 2, where 'auto' takes it")
class QwenMegabloxInplaceDw(unittest.TestCase):
  """--megablox-inplace-dw (StageConfig.megablox_inplace_dw): megablox's dW kernels add the routed experts' weight
  gradients into the step's accumulator in place (tgmm existing_out from the accumulator's block, `_DW0`) instead of
  writing each to a buffer and adding it after.  'auto' takes it at cp > 1 on a Qwen3.5-family model only, so cp 1
  programs are as they were.  On Qwen3.5-family chunks at the context-parallel shape (megablox_cp: Q_CP, fp32, top-k,
  cp 2), against the same pipeline with it off, one microbatch loop's loss, stage sumsqs and every reduced gradient
  leaf: unsplit bit for bit (one dW a layer, acc + dW either way, one fp32 rounding); under batch split -- where the
  halves' dWs associate as (acc + dW_mb1) + dW_mb0, not acc + (dW_mb1 + dW_mb0) -- the routed experts' leaves to 8
  fp32 ulps of their largest magnitude (as gpu_port_test.TokamaxPipeline's in-place leaves), every other leaf, the loss
  and the sumsqs bit for bit.  In one-layer chunks (4 layers on 2 stages x V 2) and in two-layer ones (8 layers:
  [GDN, GDN] and [GDN, attention], the 8 x tpu7x-4x4x4 plans' chunk size), where each MoE layer must take its own
  layer's accumulator blocks."""

  def run_pair(self, layers=4, **kw):
    """-> {mode: (inplace_dw a program, loss, stage sumsqs, [(path, gradient leaf)])} for megablox_inplace_dw off
    and on (megablox_cp(layers=layers, **kw)), M = 2."""
    out = {}
    for mode in ("off", "on"):
      scfg = megablox_cp(layers=layers, megablox_inplace_dw=mode, **kw)
      p = pipe(scfg, n_micro=2, global_batch=2 * scfg.cp, seq=CP_SEQ)
      self.assertEqual([len(ch.layers) for ch in p.chunks], [layers // 4] * 4)
      grads, sqs, lacc = run_pipe(p, 1, 3)
      flat = jax.tree_util.tree_flatten_with_path(p.chunk_trees(grads))[0]
      out[mode] = (
          [pr.inplace_dw for pr in p.progs],
          float(jnp.sum(lacc)),
          [float(x) for x in sqs],
          [(jax.tree_util.keystr(k), np.asarray(v, np.float32)) for k, v in flat],
      )
      p = None
    self.assertEqual(out["off"][0], [False] * 4)
    self.assertEqual(out["on"][0], [True] * 4)
    self.assertEqual(out["on"][1:3], out["off"][1:3], "loss and stage sumsqs")
    return out

  def test_where_it_applies(self):
    """'auto' is on for a Qwen3.5-family model at cp > 1 under megablox on a mesh with fsdp > 1, off at fsdp 1 (where
    it raised the run-ahead HBM high-water on TPU7x), off at cp 1, off on DeepSeek-V3's MLA at cp 2 and on the other
    kernels; 'on' and 'off' as given; and only where the programs take it: the accumulator in the compute dtype (not
    the CLI's default fp32 one beside bf16 compute), auto sharding, the step cadence.  Where it is on, wi's dW tile tm
    is capped at 256 (split_acc_wi_tiling) unsplit as under batch split's 'acc' -- from Python and through the CLI's
    resolve_tilings; a value outside MEGABLOX_INPLACE_DW is refused.  And through the CLI's build (nothing compiles):
    the programs' inplace_dw, the run record's "dW in place" and wi's dW tm say the same, 'off' and 'auto' reaching
    every program."""
    bf16 = dict(acc_dtype=jnp.bfloat16)  # Q_TINY computes in bf16
    for kw, want in (
        (dict(cp=2, **bf16), True),
        (dict(cp=2, fsdp=1, **bf16), False),  # auto leaves fsdp 1 alone
        (dict(cp=2, fsdp=1, megablox_inplace_dw="on", **bf16), True),
        (dict(cp=1, **bf16), False),
        (dict(cp=2, gmm_impl="ragged_dot", **bf16), False),
        (dict(cp=1, megablox_inplace_dw="on", **bf16), True),
        (dict(cp=2, megablox_inplace_dw="off", **bf16), False),
        (dict(cp=2), False),  # an fp32 accumulator beside bf16 compute
        (dict(cp=2, megablox_inplace_dw="on"), False),
        (dict(cp=2, shard_mode="explicit", **bf16), False),
        (dict(cp=2, grad_reduce="microbatch", **bf16), False),
    ):
      with self.subTest(**kw):
        cfg = qtiny(layers=4, **{"fsdp": 2, "ep": 2, **kw})
        self.assertEqual(cfg.megablox_inplace, want and cfg.gmm_impl == "megablox")
    self.assertFalse(tiny(cp=2, fsdp=2).megablox_inplace)
    tiles = ((dict(cp=2, fsdp=2, **bf16), 256), (dict(cp=2, fsdp=1, **bf16), 512), (dict(cp=1, fsdp=2, **bf16), 512))
    for kw, tm in tiles:
      with self.subTest(tile=kw):
        self.assertEqual(ds_ep.StageConfig(model=Qwen35Config(**Q_TINY), ep=2, **kw).wi_tiling[6], tm)
    with self.assertRaisesRegex(ValueError, "^megablox_inplace_dw must be one of \\('auto', 'on', 'off'\\), got 'yes'$"):
      qtiny(cp=2, megablox_inplace_dw="yes")
    ap = dsp.make_parser()
    bf = ["--cp", "2", "--acc-dtype", "bfloat16"]
    f2 = ["--fsdp", "2"]
    for args, want in (
        ([], 512),
        (bf + f2, 256),
        (bf, 512),  # fsdp 1
        (bf + ["--megablox-inplace-dw", "on"], 256),
        (["--cp", "2"] + f2, 512),  # the CLI's default fp32 accumulator
        (bf + f2 + ["--megablox-inplace-dw", "off"], 512),
        (bf + f2 + ["--shard-mode", "explicit"], 512),
    ):
      with self.subTest(args=args):
        a = ap.parse_args(list(Q_TINY_ARGS) + ["--gmm-impl", "megablox"] + args)
        self.assertEqual(dsp.resolve_tilings(a, dsp.qwen_model_config(a))[0][6], want)
    pv = dsp.provenance(megablox_cp(megablox_inplace_dw="on"))  # the run record and its provenance line name it
    self.assertTrue(pv["megablox_inplace_dw"])
    self.assertNotIn("megablox_inplace_dw", dsp.provenance(megablox_cp()))  # auto at fsdp 1
    self.assertNotIn("megablox_inplace_dw", dsp.provenance(megablox_cp(cp=1)))
    self.assertNotIn("megablox_inplace_dw", dsp.provenance(qtiny(cp=2, fsdp=2)))  # bf16 compute, the fp32 accumulator

    def built(args):
      a = ap.parse_args(list(Q_TINY_ARGS) + ["--gmm-impl", "megablox"] + args)
      with mock.patch.dict(os.environ, {"MPMD_FAKE_SLICES": "2"}):
        p = dsp.build(a)
      line = dsp.provenance_line(dsp.provenance(p.scfg))
      return [bool(pr.inplace_dw) for pr in p.progs], "dW in place" in line, p.scfg.wi_tiling[6]

    split = ["--batch-split", "--gbs", "8"]  # two rows a device at fsdp 2 x ep 2
    for args, want in (
        (bf + f2, ([True, True], True, 256)),
        (bf + f2 + ["--megablox-inplace-dw", "auto"], ([True, True], True, 256)),
        (bf + f2 + ["--megablox-inplace-dw", "off"], ([False, False], False, 512)),
        (bf + f2 + split, ([True, True], True, 256)),
        (bf + f2 + split + ["--megablox-inplace-dw", "off"], ([False, False], False, 256)),
        (bf, ([False, False], False, 512)),  # fsdp 1
        (bf + ["--megablox-inplace-dw", "on"], ([True, True], True, 256)),
        (["--cp", "2"] + f2, ([False, False], False, 512)),
        (["--cp", "2"] + f2 + split, ([False, False], False, 256)),
        (bf + f2 + ["--shard-mode", "explicit"], ([False, False], False, 512)),
        (["--acc-dtype", "bfloat16", "--gbs", "8"] + f2, ([False, False], False, 512)),  # cp 1
    ):
      with self.subTest(build=args):
        self.assertEqual(built(args), want)

  def check_unsplit(self, layers):
    out = self.run_pair(layers=layers)
    for (path, a), (_, b) in zip(out["on"][3], out["off"][3], strict=True):
      np.testing.assert_array_equal(a, b, err_msg=path)

  def check_batch_split(self, layers):
    out = self.run_pair(layers=layers, batch_split=True)
    routed = 0
    for (path, a), (_, b) in zip(out["on"][3], out["off"][3], strict=True):
      if ROUTED_EXPERT_LEAF.search(path):
        routed += 1
        self.assertLessEqual(float(np.max(np.abs(a - b))), 2.0**-20 * float(np.max(np.abs(b))), path)
      else:
        np.testing.assert_array_equal(a, b, err_msg=path)
    self.assertEqual(routed, 3 * layers)

  def test_unsplit_runs_bitwise(self):
    """cp 2, unsplit, one-layer chunks: every gradient leaf, the loss and the stage sumsqs bit for bit."""
    self.check_unsplit(4)

  def test_batch_split_within_ulps(self):
    """cp 2 under batch split (split_dw 'acc'), one-layer chunks: the routed experts' leaves within 8 fp32 ulps of
    their largest magnitude (measured 1.1e-7 of it at most, 2026-12-09; the reassociated sums are not bit for bit: 12
    of 12 differ), every other leaf bit for bit."""
    self.check_batch_split(4)

  def test_two_layer_chunks_run_bitwise(self):
    """cp 2, unsplit, two-layer chunks: every gradient leaf (24 routed-expert leaves among them), the loss and the
    stage sumsqs bit for bit -- each MoE layer's dW kernels start from its own layer's accumulator blocks."""
    self.check_unsplit(8)

  def test_two_layer_chunks_batch_split_within_ulps(self):
    """cp 2 under batch split, two-layer chunks: the 24 routed experts' leaves within 8 fp32 ulps of their largest
    magnitude (measured 1.16e-7 of it at most, 2026-12-09), every other leaf bit for bit."""
    self.check_batch_split(8)


ROUTED_EXPERT_LEAF = re.compile(r"\['routed_experts'\]\['(wi_0|wi_1|wo)'\]$")


# ------------------------------------------------------------ the repeat scope, bit for bit
@testing.needs_devices(4)
class QwenRepeatScope(unittest.TestCase):
  """--fsdp-scope repeat on Qwen chunks: a chunk's gathered weights live one visit at a time."""

  @pytest.mark.scheduled_only
  def test_bitwise_vs_step(self):
    """The step scope's numbers bit for bit (`ds_ep_test.RepeatScope.bitwise`): one microbatch loop's reduced
    gradients, the stage sumsqs and the loss, then two training steps' losses, gradient norms and params -- at
    V=2, M=2, where the turnaround visit's backwards and the fused last chunk host the re-gathers.
    scheduled_only (73 s on CPU CI, two pipelines' programs, run three times each): test_plan, the repeat plan
    with nothing compiled, is its PR-time cover."""
    scfg = qtiny_xla(layers=4, fsdp=1, ep=2)
    p = pipe(scfg, n_micro=2, global_batch=4, schedule="breadth", fsdp_scope="repeat")
    q = pipe(scfg, n_micro=2, global_batch=4, schedule="breadth", fsdp_scope="step")
    self.assertEqual(max(check_repeat_plan(self, p)), 2)
    self.assertEqual({p.order[j][1] + ("A" if p.order[j][0] == p.C - 1 else "") for j in p.pf}, {"F", "B", "FA"})
    assert_same_run(self, mode_run(p, 1, 2), mode_run(q, 1, 2), "Qwen V=2 M=2")

  def test_plan(self):
    """test_bitwise_vs_step's repeat plan, nothing compiled: at V=2, M=2 the plan holds (`check_repeat_plan`),
    two chunks' weights at most on a stage, the turnaround visit's backwards and the fused last chunk hosting the
    re-gathers.  The every-PR check of the plan test_bitwise_vs_step (scheduled_only) runs bit for bit against the
    step scope."""
    p = pipe(qtiny_xla(layers=4, fsdp=1, ep=2), n_micro=2, global_batch=4, schedule="breadth", fsdp_scope="repeat")
    self.assertEqual(max(check_repeat_plan(self, p)), 2)
    self.assertEqual({p.order[j][1] + ("A" if p.order[j][0] == p.C - 1 else "") for j in p.pf}, {"F", "B", "FA"})


# ------------------------------------------------------------------------ CLI
@testing.needs_devices(4)
class QwenCli(unittest.TestCase):
  """`--model qwen3.8-2.4t-a95b` on the command line: the plan alone (--dry-run), and a whole run that cannot
  import MaxText."""

  @testing.needs_devices(4)
  def test_dry_run(self):
    """`main --dry-run` names the family and its layer kinds in the summary and records --model in the config --
    at Q_TINY_ARGS, at Qwen3.8's full dims (92 layers, 23 of them attention; nothing but the plan is built), and
    DeepSeek's line as it was."""
    with contextlib.redirect_stdout(io.StringIO()) as log:
      out = dsp.main(Q_TINY_ARGS + ["--dry-run"])
    line = "MPMD Qwen3.5 family: 4 MoE layers (3 Gated DeltaNet, 1 gated attention), 2 chunks (V=1, layers [1, 3])"
    self.assertIn(line, out["summary"])
    self.assertIn(line, log.getvalue())
    self.assertEqual(
        (out["config"]["model"], out["config"]["kv_heads"], out["config"]["q_lora"]), ("qwen3.8-2.4t-a95b", 2, None)
    )
    fsdp = testing.stage_axes()["fsdp"]  # two stages of the devices there are
    stages = ["--fsdp", str(fsdp), "--ep", "2"]
    with contextlib.redirect_stdout(io.StringIO()):
      full = dsp.main(["--model", "qwen3.8-2.4t-a95b", "--gmm-impl", "ragged_dot", "--dry-run", *stages])
      ds = dsp.main(["--gmm-impl", "ragged_dot", "--dry-run", *stages])
    self.assertIn(
        "MPMD Qwen3.5 family: 92 MoE layers (69 Gated DeltaNet, 23 gated attention), 4 chunks (V=2), 2 "
        f"stages x (fsdp={fsdp}, ep=2), M=8 x mbs=4 x seq=4096",
        full["summary"],
    )
    self.assertIn("MPMD DeepSeek sparse: 4 MoE layers, 4 chunks (V=2), 2 stages", ds["summary"])
    self.assertEqual(ds["config"]["model"], "deepseek3")


# ------------------------------------------------------------ MaxText's kernels, bf16
def port_floor(cfg, params, tokens, targets, n_micro, whole=None):
  """The port against itself: its gradients over the whole batch (`whole`, if computed already) against the mean
  of its per-microbatch ones -- the same numbers summed in another order, which is all a correct pipeline may
  change (ds_ep_parity.port_floor) -> [(L2-rel error, path)], worst first."""
  if whole is None:
    _, whole = port_loss_and_grads(cfg, params, tokens, targets)
  mbs = len(tokens) // n_micro
  parts = [
      port_loss_and_grads(cfg, params, tokens[m * mbs : (m + 1) * mbs], targets[m * mbs : (m + 1) * mbs])[1]
      for m in range(n_micro)
  ]
  return tree_errors(jax.tree.map(lambda *g: sum(np.asarray(x, np.float64) for x in g) / n_micro, *parts), whole)[0]


def rechunk(p, trees, q):
  """Chunk trees of pipeline `p` -> the same model's chunk trees for pipeline `q` (another layer split or
  placement): each layer's weights (`ds_ep.layer_weights`) restacked for q's chunks (`ds_ep.stack_layers`)."""
  per = {
      lid: ds_ep.layer_weights(t["layers"], l, ch.kinds)
      for ch, t in zip(p.chunks, trees)
      for l, lid in enumerate(ch.layers)
  }
  out = []
  for ch in q.chunks:
    t = {"layers": jax.tree.map(np.asarray, ds_ep.stack_layers([per[l] for l in ch.layers], ch.kinds))}
    if ch.first:
      t["token_embedder"] = trees[0]["token_embedder"]
    if ch.last:
      t["decoder_norm"], t["logits_dense"] = trees[-1]["decoder_norm"], trees[-1]["logits_dense"]
    out.append(t)
  return out


def host_trees(trees):
  return [jax.tree.map(np.asarray, t) for t in trees]


@pytest.mark.scheduled_only
@testing.needs_devices(4)
class QwenMaxTextKernels(unittest.TestCase):
  """The benchmark's kernels in bf16 -- MaxText's megablox experts and SparseCore ragged sort (interpret mode),
  tokamax splash -- against the port and against the monolith, on one model: the same weights (norm scales off
  init), batch and routing (every token on every expert).

  bf16 rounds the Gated DeltaNet's decay gradients far more than anything of DeepSeek's: A_log's and dt_bias's
  each sum a gated term over every token, with heavy cancellation, so two correct bf16 implementations differ
  there by up to 0.34 L2-rel (seeds 0-7 of these weights and batch, jax 0.11.1 and 0.11.2), eleven times
  DeepSeek's 3e-2 bound, and the other leaves by up to 3.4e-2 (norm scales, the shared expert's gate).  So the
  bounds are calibrated here, from floors: the worst leaf any of three changes that keep the math -- the port's
  batch in two microbatches, the port's attention as tokamax splash, the monolith's two microbatches as one --
  moves, taken apart for the two decay leaves (A_log, dt_bias) and for every other one; a decay leaf is held to
  max(3e-2, 3 x the decay floor), any other leaf to max(3e-2, 3 x the worst other leaf's floor), so a leaf of
  the experts, the router or attention is not let off by the decay leaves' rounding.
  The loss, sum-of-squares and whole-model cosine bounds the floor does not loosen (the cosine came to 0.99974
  or more against the port, 0.99983 or more against the monolith)."""

  @classmethod
  def setUpClass(cls):
    scfg = all_experts(qtiny(layers=4, **testing.stage_axes()))
    cls.p = dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=1, n_micro=2, global_batch=8, seq=256, layer_split=(1, 3))
    cls.params = perturb_norms(init_params(cls.p, jax.random.key(0)), seed=7)
    rng = np.random.default_rng(0)
    cls.tokens = rng.integers(0, scfg.model.vocab_size, size=(cls.p.gbs, cls.p.seq), dtype=np.int32)
    cls.targets = np.roll(cls.tokens, -1, axis=1)
    cls.trees = host_trees(cls.p.chunk_trees(cls.params))
    cfg, port_params, toks = port_cfg(scfg.model), port_tree(cls.p, cls.trees), (cls.tokens, cls.targets)
    cls.port_params = port_params
    cls.port_loss, cls.port = port_loss_and_grads(cfg, port_params, *toks)
    floors = {
        "the port in two microbatches": port_floor(cfg, port_params, *toks, 2, whole=cls.port),
        "the port with tokamax splash": tree_errors(
            port_loss_and_grads(cfg.replace(attention_kernel="tokamax_splash"), port_params, *toks)[1], cls.port
        )[0],
    }
    # the monolith of the default circular pipeline, at two microbatches (test_matches_reference's) and at one
    cls.q = dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=2, n_micro=2, global_batch=8, seq=256)
    cls.q_params = cls.q.params_from_chunks(rechunk(cls.p, cls.trees, cls.q))
    cls.mono_loss, mono = reference(cls.q, cls.q_params, cls.q.put_batch(*toks))
    cls.mono = host_trees(mono)
    one = dsp.Pipeline(scfg, n_stages=2, chunks_per_stage=2, n_micro=1, global_batch=8, seq=256)
    _, mono1 = reference(one, one.params_from_chunks(rechunk(cls.p, cls.trees, one)), one.put_batch(*toks))
    floors["the monolith in one microbatch"] = tree_errors(host_trees(mono1), cls.mono)[0]
    worst = lambda decay: max(e for rows in floors.values() for e, path in rows if path.endswith(DECAY_LEAVES) == decay)
    cls.tol_decay, cls.tol_other = max(3e-2, 3 * worst(True)), max(3e-2, 3 * worst(False))
    print(
        "bf16 floors: "
        + "; ".join(f"{what}: {rows[0][0]:.3g} at {rows[0][1]}" for what, rows in floors.items())
        + f" -> leaf bounds {cls.tol_decay:.3g} (A_log, dt_bias), {cls.tol_other:.3g} (every other leaf)"
    )

  def assert_leaves(self, rows):
    """Every leaf within its bound: the decay leaves' or the others' (setUpClass)."""
    for e, path in rows:
      self.assertLess(e, self.tol_decay if path.endswith(DECAY_LEAVES) else self.tol_other, path)

  def test_matches_port(self):
    """The pipeline (1 + 3 layers, two microbatches) against the port in bf16 (reference attention, `ragged_dot`
    experts): loss 1e-4, every leaf within its floor bound (`assert_leaves`), cosine 0.999, norm ratio 1 +- 1e-2."""
    p = self.p
    wc0 = [st.gather_first(w) for st, w in zip(p.stages, self.params)]
    grads, _, lacc = p.loss_and_grads_overlap(self.params, wc0, p.put_batch(self.tokens, self.targets))
    loss = float(jnp.sum(lacc))
    rows, cos, ratio = tree_errors(port_tree(p, host_trees(p.chunk_trees(grads))), self.port)
    print(
        f"bf16 port: loss {loss:.6f} ref {self.port_loss:.6f} cosine {cos:.7f} norm ratio {ratio:.5f} worst leaf "
        f"{rows[0][0]:.3g} at {rows[0][1]}"
    )
    self.assertLess(abs(loss - self.port_loss) / abs(self.port_loss), 1e-4)
    self.assert_leaves(rows)
    self.assertGreater(cos, 0.999)
    self.assertLess(abs(ratio - 1), 1e-2)

  def test_matches_reference(self):
    """The default circular pipeline -- four one-layer chunks; breadth, weights per visit, gathers and
    reduce-scatters folded in; two microbatches -- against the monolith on the same kernels: loss 2e-4, every
    leaf within its floor bound (`assert_leaves`), the stage sumsqs' total 3e-3 of the gradient's, cosine 0.999."""
    q = self.q
    self.assertTrue(q.pf and q.rs_at)
    self.assertEqual((q.schedule_name, q.fsdp_scope), ("breadth", "repeat"))
    wc0 = [st.gather_first(w) for st, w in zip(q.stages, self.q_params)]
    grads, sqs, lacc = q.loss_and_grads_overlap(self.q_params, wc0, q.put_batch(self.tokens, self.targets))
    rows, cos, ratio = tree_errors(host_trees(q.chunk_trees(grads)), self.mono)
    loss, ref_loss = float(jnp.sum(lacc)), float(self.mono_loss)
    ref_sq = sum(float(np.sum(np.square(np.asarray(x, np.float64)))) for x in jax.tree.leaves(self.mono))
    sq_err = abs(sum(float(s) for s in sqs) - ref_sq) / ref_sq
    print(
        f"bf16 monolith: loss {loss:.6f} ref {ref_loss:.6f} cosine {cos:.7f} sumsq rel {sq_err:.2g} worst leaf "
        f"{rows[0][0]:.3g} at chunk {rows[0][1]}"
    )
    self.assertLess(abs(loss - ref_loss) / abs(ref_loss), 2e-4)
    self.assert_leaves(rows)
    self.assertLess(sq_err, 3e-3)
    self.assertGreater(cos, 0.999)

  @testing.slow
  def test_batch_split_matches_reference(self):
    """--batch-split on the benchmark's kernels (megablox, the SparseCore ragged sort, tokamax splash; bf16) and
    test_matches_reference's plan, on the same weights and the batch twice over (two rows a device, a row a half):
    against the monolith running each layer on each half in turn (`reference` under batch split), at
    test_matches_reference's bounds -- the leaves within their floor bounds (`assert_leaves`)."""
    q = self.q
    split = dsp.Pipeline(
        dataclasses.replace(q.scfg, batch_split=True), n_stages=2, chunks_per_stage=2, n_micro=2, global_batch=16, seq=256
    )
    self.assertEqual((split.schedule_name, split.fsdp_scope), ("breadth", "repeat"))
    params = split.params_from_chunks(rechunk(self.p, self.trees, split))
    toks = (np.concatenate([self.tokens] * 2), np.concatenate([self.targets] * 2))
    batch = split.put_batch(*toks)
    wc0 = [st.gather_first(w) for st, w in zip(split.stages, params)]
    grads, sqs, lacc = split.loss_and_grads_overlap(params, wc0, batch)
    ref_loss, ref = reference(split, params, batch)
    ref = host_trees(ref)
    rows, cos, _ = tree_errors(host_trees(split.chunk_trees(grads)), ref)
    loss, ref_loss = float(jnp.sum(lacc)), float(ref_loss)
    ref_sq = sum(float(np.sum(np.square(np.asarray(x, np.float64)))) for x in jax.tree.leaves(ref))
    sq_err = abs(sum(float(x) for x in sqs) - ref_sq) / ref_sq
    print(
        f"bf16 batch split: loss {loss:.6f} ref {ref_loss:.6f} cosine {cos:.7f} sumsq rel {sq_err:.2g} worst leaf "
        f"{rows[0][0]:.3g} at chunk {rows[0][1]}"
    )
    self.assertLess(abs(loss - ref_loss) / abs(ref_loss), 2e-4)
    self.assert_leaves(rows)
    self.assertLess(sq_err, 3e-3)
    self.assertGreater(cos, 0.999)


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
