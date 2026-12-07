# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3 (dense `qwen3`, MoE `qwen3_moe`) decode through MaxEngine vs the HF reference (DynamicCache).

Tiny HF Qwen3 / Qwen3-MoE models with every parameter randomised are written with `save_pretrained` and moved into
MaxText with the checkpoint converter's loading path (`to_maxtext`: `PARAM_MAPPING` / `HOOK_FNS`,
`_get_hf_loading_function`, `_get_maxtext_weight`, `LazyHFLoader`); every MaxText parameter must receive a value.
MaxEngine runs in float32; HF decodes the engine's greedy tokens teacher-forced. Float32 noise is ~1e-6 relative.

Coverage (pass on the base commit):
  * test_batch_insert_and_ar_wrap_matches_hf: request A in slot 0, B inserted into slot 1 at an advanced engine-global
    AR index, C replacing A in slot 0 after the AR index wrapped (dense and MoE).

Catching tests (fail on the base commit, pass with the fix):
  * test_two_chunk_prefill_then_decode_matches_hf: chunked prefill. The KVCache took its placeholder
    `key_seq_len = 1` as the chunk length (AssertionError on every chunk), and the Qwen3 decoder layers did not pass
    `previous_chunk` / `slot` to their attention (each chunk was written at cache slot 0 and attended only to itself).
  * Qwen3SplashChunkedPrefillTest: TPU Splash ignores `previous_chunk` (causal mask offset 0); `autoselected` must
    fall back to dot-product attention and `flash` must refuse (Splash in Pallas interpret mode; dispatch with a
    TPU-platform mesh stub).
  * test_prefill_concat_results_feed_insert_partial: `prefill_concat`'s per-prompt results had no "token_logp",
    which `insert_partial` reads (KeyError on the packed-prefill path of the offline engine).
  * test_packed_prefill_scanned_matches_hf: `insert_partial` sliced the segment ids / K/V as unscanned 2-D / 4-D
    arrays (ValueError with scan_layers=True, the Qwen3 default) and cleared the AR segment ids of layer 0 only.
  * test_packed_prefill_non_last_prompt_matches_hf: a non-last packed prompt with start + padded length > capacity
    got a clamped slice (the previous prompt's K/V and segment run; its own token marked invalid).
  * test_insert_resets_ar_lengths_of_its_slot_scanned: `insert` reset `cached_ar_lengths[slot]` on the stacked
    [layers, batch] array, i.e. layer `slot` of every request instead of the inserted request (read by ragged decode).
  * test_bulk_insert_of_multisampling_prefix_matches_single_insert: `prefill_multisampling`'s prefix had no
    "token_logp", which `bulk_insert` reads (KeyError for every multisampling prefix, both scan settings).

Needs torch + transformers (like the other HF-comparison tests, add it to the pytest.ini `--ignore` list for default
CI). Run: python -m pytest tests/unit/qwen3_decode_test.py
"""

import functools
import inspect
import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx import variablelib
from jax.sharding import Mesh
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from maxtext.checkpoint_conversion import to_maxtext
from maxtext.checkpoint_conversion.utils.utils import param_key_parts_from_path, validate_and_filter_param_map_keys
from maxtext.common.common_types import AttentionType, MODEL_MODE_AUTOREGRESSIVE, MODEL_MODE_PREFILL
from maxtext.configs import pyconfig
from maxtext.inference import kvcache
from maxtext.inference.maxengine import maxengine
from maxtext.layers import attention_op
from maxtext.utils.globals import MAXTEXT_REPO_ROOT

torch.set_grad_enabled(False)

# HF takes the KV cache as `cache` in newer transformers and as `past_key_values` before. An unknown name is
# swallowed by **kwargs, and the reference would then decode every step without its context.
_HF_CACHE_KWARG = "cache" if "cache" in inspect.signature(Qwen3ForCausalLM.forward).parameters else "past_key_values"

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, MLP, LAYERS, VOCAB = 96, 4, 2, 32, 160, 2, 128
EXPERTS, TOPK, MOE_MLP = 8, 2, 48
TOL = 1e-4  # max |MaxText - HF| / max |HF| per logits vector, float32 (measured noise <= 1.5e-6)

MODELS = {  # kind -> (MaxText model name, rope theta of that yml, family, tied)
    "dense": ("qwen3-0.6b", 1e6, "dense", True),
    "moe": ("qwen3-30b-a3b", 1e7, "moe", False),
}


def _ensure_result_tokens_pytree():
  """Without jetstream MaxText uses a plain-class ResultTokens stub that jit cannot return; register it."""
  rt = maxengine.engine_api.ResultTokens
  try:
    jax.tree_util.register_pytree_node(
        rt,
        lambda r: ((r.data, r.log_prob), (r.tokens_idx, r.valid_idx, r.length_idx, r.samples_per_slot)),
        lambda aux, ch: rt(
            data=ch[0], log_prob=ch[1], tokens_idx=aux[0], valid_idx=aux[1], length_idx=aux[2], samples_per_slot=aux[3]
        ),
    )
  except ValueError:  # already a registered pytree (real jetstream) or registered by an earlier test
    pass


def _hf_model(kind, seed=0):
  """Tiny HF model of `kind` (see `MODELS`) in float32 with every parameter randomised."""
  _, theta, family, tied = MODELS[kind]
  common = {
      "hidden_size": HIDDEN,
      "num_hidden_layers": LAYERS,
      "num_attention_heads": HEADS,
      "num_key_value_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "vocab_size": VOCAB,
      "rms_norm_eps": 1e-6,
      "intermediate_size": MLP,
      "rope_parameters": {"rope_type": "default", "rope_theta": theta},
      "tie_word_embeddings": tied,
  }
  if family == "dense":
    cfg = Qwen3Config(**common)
  else:
    cfg = Qwen3MoeConfig(
        moe_intermediate_size=MOE_MLP, num_experts=EXPERTS, num_experts_per_tok=TOPK, norm_topk_prob=True, **common
    )
  cfg._attn_implementation = "eager"  # pylint: disable=protected-access
  torch.manual_seed(seed)
  model = (Qwen3MoeForCausalLM if family == "moe" else Qwen3ForCausalLM)(cfg).eval().float()
  done = set()
  for name, p in model.named_parameters():
    if id(p) in done:
      continue
    done.add(id(p))
    if "norm" in name:
      v = 1.0 + 0.3 * torch.randn_like(p)
    elif "embed_tokens" in name:
      v = torch.randn_like(p)
    elif "mlp.gate.weight" in name:
      v = 0.3 * torch.randn_like(p)
    else:
      v = torch.randn_like(p) * p.shape[-1] ** -0.5
    p.copy_(v.to(torch.bfloat16).float())
  return model


def _mt_config(kind, **overrides):
  """MaxText config of the shipped model for `kind`, shrunk to the tiny HF shapes, float32."""
  name, _, family, _ = MODELS[kind]
  args = {
      "model_name": name,
      "run_name": "qwen3_decode_test",
      "override_model_config": True,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "float32_logits": True,
      "float32_qk_product": True,
      "skip_jax_distributed_system": True,
      "enable_checkpointing": False,
      "enable_dropout": False,
      "base_emb_dim": HIDDEN,
      "base_num_query_heads": HEADS,
      "base_num_kv_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "base_num_decoder_layers": LAYERS,
      "vocab_size": VOCAB,
      "base_mlp_dim": MLP,
      "decode_sampling_strategy": "greedy",
      "per_device_batch_size": 2,
      "max_prefill_predict_length": 8,
      "max_target_length": 16,
      "scan_layers": True,
  }
  if family == "moe":
    args.update(
        num_experts=EXPERTS, num_experts_per_tok=TOPK, base_moe_mlp_dim=MOE_MLP, base_mlp_dim=MOE_MLP, norm_topk_prob=True
    )
  args.update(overrides)
  return pyconfig.initialize([None, os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")], **args)


def _convert(cfg, hf):
  """HF model -> {MaxText key: array} through `to_maxtext`'s eager loading path (bfloat16 save dtype)."""
  with tempfile.TemporaryDirectory() as d:
    hf.save_pretrained(d)
    getter = to_maxtext.LazyHFLoader(d, None, save_dtype="bfloat16").get_tensor
    hf_cfg = hf.config.to_dict()
    param_map = to_maxtext.PARAM_MAPPING[cfg.model_name](hf_cfg, cfg, cfg.scan_layers)
    hooks = to_maxtext.HOOK_FNS[cfg.model_name](hf_cfg, cfg, cfg.scan_layers, saving_to_hf=False)
    abstract, _ = to_maxtext.get_maxtext_model_info(cfg)
    final = [None] * len(abstract)
    for key in validate_and_filter_param_map_keys(param_map.keys(), abstract.keys()):
      idx, shape = to_maxtext._get_maxtext_indices_and_shapes(key, abstract)  # pylint: disable=protected-access
      load_fn = to_maxtext._get_hf_loading_function(param_map[key], getter, hooks.get(key), shape, cfg, key)  # pylint: disable=protected-access
      to_maxtext._get_maxtext_weight(load_fn, idx, shape, key, final, "bfloat16", False)  # pylint: disable=protected-access
  names = list(abstract.keys())
  missing = [n for n, v in zip(names, final) if v is None]
  assert not missing, f"MaxText parameters without an HF source: {missing}"
  return dict(zip(names, final))


def _engine(kind, hf, **overrides):
  """MaxEngine whose every nnx.Param comes from the converted HF weights."""
  _ensure_result_tokens_pytree()
  cfg = _mt_config(kind, **overrides)
  weights = _convert(cfg, hf)
  engine = maxengine.MaxEngine(cfg, jax.devices())
  _, abstract, _ = nnx.split(engine.model, nnx.Param, ...)
  pure = nnx.to_pure_dict(abstract)
  placed = set()
  for path, var in nnx.to_flat_state(abstract):
    key = "-".join(
        [variablelib.variable_name_from_type(type(var), allow_register=True)] + list(param_key_parts_from_path(path))
    )
    node = pure
    for p in path[:-1]:
      node = node[p]
    node[path[-1]] = jnp.asarray(np.asarray(weights[key], np.float32))
    placed.add(key)
  assert placed == set(weights), sorted(set(weights) ^ placed)
  nnx.replace_by_pure_dict(abstract, pure)
  return engine, engine.load_params(params=abstract)


def _hf_cache(hf, tokens):
  cache = DynamicCache(config=hf.config)
  ids = torch.tensor([list(map(int, tokens))])
  logits = hf(
      input_ids=ids, position_ids=torch.arange(len(tokens))[None], use_cache=True, **{_HF_CACHE_KWARG: cache}
  ).logits
  return logits[0].numpy(), cache


def _hf_decode(hf, prompt, fed):
  """HF DynamicCache: prompt, then `fed` one token at a time -> (last prompt logits, [step logits])."""
  logits, cache = _hf_cache(hf, prompt)
  steps = []
  for j, t in enumerate(fed):
    out = hf(
        input_ids=torch.tensor([[int(t)]]),
        position_ids=torch.tensor([[len(prompt) + j]]),
        use_cache=True,
        **{_HF_CACHE_KWARG: cache},
    )
    steps.append(out.logits[0, -1].numpy())
  return logits[-1], steps


def _rel(got, ref):
  return float(np.abs(np.asarray(got) - np.asarray(ref)).max() / np.abs(np.asarray(ref)).max())


def _leaf(decode_state, name):
  found = []
  jax.tree_util.tree_map_with_path(
      lambda p, x: found.append(np.array(x)) if getattr(p[-1], "key", None) == name else None, decode_state["cache"]
  )
  return found[0]


class _Req:

  def __init__(self, prompt, slot):
    self.prompt, self.slot, self.tokens, self.logits = prompt, slot, [], []


class Qwen3EngineDecodeTest(unittest.TestCase):

  def _prefill_insert(self, engine, params, ds, req, max_prefill):
    padded = jnp.asarray(req.prompt + [0] * (max_prefill - len(req.prompt)), jnp.int32)
    prefix, first = engine.prefill(params=params, padded_tokens=padded, true_length=len(req.prompt))
    req.pre = np.asarray(prefix["logits"])[0, 0]
    req.tokens = [int(np.asarray(first.data)[0, 0])]
    return engine.insert(prefix, ds, slot=req.slot)

  def _generate(self, engine, params, ds, reqs, steps):
    for _ in range(steps):
      ds, res = engine.generate(params, ds)
      for r in reqs:
        r.logits.append(np.asarray(ds["logits"])[r.slot, 0])
        r.tokens.append(int(np.asarray(res.data)[r.slot, 0]))
    return ds

  def _assert_matches_hf(self, hf, req, label):
    pre, steps = _hf_decode(hf, req.prompt, req.tokens[: len(req.logits)])
    self.assertLess(_rel(req.pre, pre), TOL, f"{label}: prefill")
    for j, (got, ref) in enumerate(zip(req.logits, steps)):
      self.assertLess(_rel(got, ref), TOL, f"{label}: decode step {j}")

  def test_batch_insert_and_ar_wrap_matches_hf(self):
    """A (slot 0) decodes 3 steps; B is inserted into slot 1 at engine AR index 3; both decode 5 steps (A reaches the
    AR capacity 8); C replaces A in slot 0 at AR index 0 (wrapped) while B's writes wrap; B and C decode 3 steps."""
    for kind in MODELS:
      with self.subTest(kind=kind):
        hf = _hf_model(kind)
        engine, params = _engine(kind, hf)
        rng = np.random.default_rng(0)
        a, b, c = (_Req([int(x) for x in rng.integers(0, VOCAB, n)], s) for n, s in ((5, 0), (4, 1), (6, 0)))
        ds = self._prefill_insert(engine, params, engine.init_decode_state(), a, 8)
        ds = self._generate(engine, params, ds, [a], 3)
        ds = self._prefill_insert(engine, params, ds, b, 8)
        ds = self._generate(engine, params, ds, [a, b], 5)
        ds = self._prefill_insert(engine, params, ds, c, 8)
        self._generate(engine, params, ds, [b, c], 3)
        for name, r in (("A", a), ("B", b), ("C", c)):
          self._assert_matches_hf(hf, r, f"{kind} request {name}")


class Qwen3ChunkedPrefillTest(unittest.TestCase):

  def test_two_chunk_prefill_then_decode_matches_hf(self):
    """13-token prompt as chunks of 8 + 5 (padded to 8) through `MaxEngine.prefill(existing_prefix=...)`, then insert
    and 3 decode steps. Base: `AssertionError: self.key_seq_len=1, segment_id_seq_len=8 should match.`; with only the
    KVCache part fixed, chunk 2 overwrites chunk 1 and attends only to itself (final logits rel ~0.6)."""
    for kind in MODELS:
      with self.subTest(kind=kind):
        hf = _hf_model(kind)
        engine, params = _engine(
            kind,
            hf,
            per_device_batch_size=1,
            max_prefill_predict_length=16,
            max_target_length=32,
            use_chunked_prefill=True,
            prefill_chunk_size=8,
        )
        prompt = [int(x) for x in np.random.default_rng(3).integers(0, VOCAB, 13)]
        full, _ = _hf_cache(hf, prompt)
        p1, _ = engine.prefill(params=params, padded_tokens=jnp.asarray(prompt[:8], jnp.int32), true_length=8)
        self.assertLess(_rel(np.asarray(p1["logits"])[0, 0], full[7]), TOL, f"{kind}: chunk 1")
        existing = maxengine.ExistingPrefix(cache=p1["cache"], common_prefix_tokens=jnp.asarray(prompt[:8], jnp.int32))
        p2, first = engine.prefill(
            params=params,
            existing_prefix=existing,
            padded_tokens=jnp.asarray(prompt[8:] + [0] * 3, jnp.int32),
            true_length=5,
        )
        self.assertLess(_rel(np.asarray(p2["logits"])[0, 0], full[-1]), TOL, f"{kind}: chunk 2")
        ds = engine.insert(p2, engine.init_decode_state(), slot=0)
        tokens, logits = [int(np.asarray(first.data)[0, 0])], []
        for _ in range(3):
          ds, res = engine.generate(params, ds)
          logits.append(np.asarray(ds["logits"])[0, 0])
          tokens.append(int(np.asarray(res.data)[0, 0]))
        _, steps = _hf_decode(hf, prompt, tokens[:3])
        for j, (got, ref) in enumerate(zip(logits, steps)):
          self.assertLess(_rel(got, ref), TOL, f"{kind}: decode step {j} after chunked prefill")


class Qwen3SplashChunkedPrefillTest(unittest.TestCase):
  """TPU Splash builds its causal mask with offset 0, so it ignores `previous_chunk` in chunked prefill (the default
  `prefill_chunk_size` 256 is >= the 128-token Splash threshold of `autoselected`)."""

  SEQ_Q = 128
  PREV = 128

  def _op(self, attention_kernel):
    """Single-head `AttentionOp` with `attention_kernel` (Splash block sizes 128)."""
    blocks = {
        k: 128
        for k in (
            "sa_block_q",
            "sa_block_kv",
            "sa_block_kv_compute",
            "sa_block_q_dkv",
            "sa_block_kv_dkv",
            "sa_block_kv_dkv_compute",
            "sa_block_q_dq",
            "sa_block_kv_dq",
        )
    }
    cfg = _mt_config(
        "dense",
        per_device_batch_size=1,
        max_prefill_predict_length=self.SEQ_Q + self.PREV,
        max_target_length=2 * (self.SEQ_Q + self.PREV),
        attention=attention_kernel,
        **blocks,
    )
    mesh = Mesh(np.array(jax.devices()[:1]).reshape([1] * len(cfg.mesh_axes)), cfg.mesh_axes)
    return attention_op.AttentionOp(
        config=cfg,
        num_query_heads=1,
        num_kv_heads=1,
        max_target_length=self.SEQ_Q + self.PREV,
        mesh=mesh,
        attention_kernel=attention_kernel,
        attention_type=AttentionType.GLOBAL,
    )

  def _qkv_and_previous_chunk(self):
    rng = np.random.default_rng(0)
    q = jnp.asarray(rng.standard_normal((1, self.SEQ_Q, 1, 128)), jnp.float32)
    k, v = (jnp.asarray(rng.standard_normal((1, self.PREV + self.SEQ_Q, 1, 128)), jnp.float32) for _ in range(2))
    previous_chunk = jnp.zeros((1, self.PREV), jnp.int32)  # only its length (shape[1]) is used: next_pos
    return q, k, v, previous_chunk

  def test_tpu_flash_attention_rejects_previous_chunk(self):
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel  # pylint: disable=import-outside-toplevel

    op = self._op("flash")
    q, k, v, previous_chunk = self._qkv_and_previous_chunk()
    interpret = functools.partial(splash_attention_kernel.make_splash_mha, interpret=True)
    with mock.patch.object(attention_op.splash_attention_kernel, "make_splash_mha", interpret):
      with self.assertRaisesRegex(ValueError, "previous_chunk"):
        op.tpu_flash_attention(q, k, v, None, model_mode=MODEL_MODE_PREFILL, previous_chunk=previous_chunk)

  def test_autoselected_chunked_prefill_on_tpu_uses_dot_product(self):
    op = self._op("autoselected")
    q, k, v, previous_chunk = self._qkv_and_previous_chunk()
    tpu_mesh = types.SimpleNamespace(devices=np.array([types.SimpleNamespace(platform="tpu")]))
    sentinel = (jnp.zeros(()), None, None)
    with (
        mock.patch.object(op, "mesh", tpu_mesh),
        mock.patch.object(op, "_context_parallel_size", return_value=1),
        mock.patch.object(op, "apply_attention_dot", return_value=sentinel) as dot,
        mock.patch.object(op, "tpu_flash_attention", return_value=(jnp.zeros(()), None)) as splash,
    ):
      op.apply_attention(q, k, v, None, None, None, model_mode=MODEL_MODE_PREFILL, previous_chunk=previous_chunk)
    self.assertEqual(splash.call_count, 0, "autoselected sent a chunked-prefill call to Splash")
    self.assertEqual(dot.call_count, 1)


class Qwen3PackedPrefillTest(unittest.TestCase):
  """`prefill_concat` + `insert_partial` exactly as `prefill_packing.BatchedPrefillProcessor._process_bucket` calls
  them: prompt ids 2i+1, restarting positions, offsets = cumulative lengths, `seq_len` = the bucket's padded length,
  capacity = max_prefill_predict_length. 4 slots, 4 decode steps per slot vs HF on each prompt alone."""

  CAPACITY, PADDING, SLOTS = 16, 8, 4

  def _run(self, kind, hf, lengths, scan_layers, supply_token_logp=False, reuse_slots=False, steps=4):
    """Packed prefill of prompts with `lengths`, `insert_partial` into slots, `steps` decode steps vs HF."""
    engine, params = _engine(
        kind,
        hf,
        per_device_batch_size=self.SLOTS,
        scan_layers=scan_layers,
        max_prefill_predict_length=self.CAPACITY,
        max_target_length=self.CAPACITY + 8,
    )
    rng = np.random.default_rng(4)
    prompts = [[int(x) for x in rng.integers(0, VOCAB, n)] for n in lengths]
    offsets = np.cumsum([0] + lengths)[:-1].tolist()
    unalloc = self.CAPACITY - sum(lengths)

    def pad(a):
      return jnp.asarray(list(a) + [0] * (self.SLOTS - len(a)), jnp.int32)

    ds = engine.init_decode_state()
    if reuse_slots:  # the slots first serve ordinary requests: their AR state must not leak into the packed prompts
      for slot in range(len(lengths)):
        old = [int(x) for x in rng.integers(0, VOCAB, 7)]
        prefix, _ = engine.prefill(
            params=params, padded_tokens=jnp.asarray(old + [0] * (self.CAPACITY - 7)), true_length=7
        )
        ds = engine.insert(prefix, ds, slot=slot)
      for _ in range(5):
        ds, _ = engine.generate(params, ds)
    cache, prefix, first = engine.prefill_concat(
        params=params,
        padded_tokens=jnp.asarray(sum(prompts, []) + [0] * unalloc, jnp.int32),
        decoder_positions=jnp.asarray(np.concatenate([np.arange(n) for n in lengths] + [np.arange(unalloc)])),
        decoder_segment_ids=jnp.asarray(
            np.concatenate([np.full(n, 2 * i + 1) for i, n in enumerate(lengths)] + [np.zeros(unalloc)]), jnp.int32
        ),
        start_pos=pad(offsets),
        true_lengths=pad(lengths),
        num_prompts=len(lengths),
    )
    if supply_token_logp and "token_logp" not in prefix:  # isolate the slicing logic from the missing key
      prefix = dict(prefix, token_logp=jnp.zeros((len(lengths), 1, 1), jnp.float32))
    ds = engine.insert_partial(
        prefix,
        ds,
        cache,
        pad(range(len(lengths))),
        start_indices=pad(offsets),
        num_prompts=len(lengths),
        seq_len=self.PADDING,
    )
    tokens = [[int(np.asarray(first[i].data)[0, 0])] for i in range(len(lengths))]
    logits = [[] for _ in lengths]
    for _ in range(steps):
      ds, res = engine.generate(params, ds)
      for i in range(len(lengths)):
        logits[i].append(np.asarray(ds["logits"])[i, 0])
        tokens[i].append(int(np.asarray(res.data)[i, 0]))
    for i, prompt in enumerate(prompts):
      pre, ref_steps = _hf_decode(hf, prompt, tokens[i][:steps])
      self.assertLess(_rel(np.asarray(prefix["logits"])[i, 0, 0], pre), TOL, f"{kind}: prompt {i} prefill")
      for j, (got, ref) in enumerate(zip(logits[i], ref_steps)):
        self.assertLess(_rel(got, ref), TOL, f"{kind}: prompt {i} (offset {offsets[i]}) decode step {j}")

  def test_prefill_concat_results_feed_insert_partial(self):
    """Base: `KeyError: 'token_logp'` in insert_partial (prefill_concat's per-prompt results lack it)."""
    hf = _hf_model("dense")
    self._run("dense", hf, [5, 3, 6], scan_layers=False, steps=1)

  def test_packed_prefill_scanned_matches_hf(self):
    """scan_layers=True (Qwen3 default), slots reused after ordinary requests. Base: `ValueError: Length of slice
    indices must match number of operand dimensions (2 vs (2, 1, 16))`; with only that slicing fixed, layers >= 1
    keep the previous request's AR segment ids (decode rel 0.24-0.61 measured)."""
    for kind in MODELS:
      with self.subTest(kind=kind):
        self._run(kind, _hf_model(kind), [5, 3, 6], scan_layers=True, supply_token_logp=True, reuse_slots=True)

  def test_packed_prefill_non_last_prompt_matches_hf(self):
    """Lengths 6, 6, 2, 2 in a 16-token row with padded length 8: prompt 2 (offset 12, not last) used to get the
    clamped slice [8, 16) -- prompt 1's tail as its prefix, its own token masked (decode rel ~0.6 measured)."""
    for kind in MODELS:
      with self.subTest(kind=kind):
        self._run(kind, _hf_model(kind), [6, 6, 2, 2], scan_layers=False, supply_token_logp=True)

  def test_insert_resets_ar_lengths_of_its_slot_scanned(self):
    """After 3 decode steps every request has 3 AR tokens; inserting a new request into slot 1 must reset slot 1's
    length in every layer and leave the other slots alone (base: layer 1 reset for all slots)."""
    hf = _hf_model("dense")
    engine, params = _engine("dense", hf, per_device_batch_size=4, scan_layers=True, max_target_length=16)
    rng = np.random.default_rng(9)
    ds = engine.init_decode_state()
    for slot in range(4):
      prefix, _ = engine.prefill(
          params=params, padded_tokens=jnp.asarray(rng.integers(0, VOCAB, 8), jnp.int32), true_length=6
      )
      ds = engine.insert(prefix, ds, slot=slot)
    for _ in range(3):
      ds, _ = engine.generate(params, ds)
    prefix, _ = engine.prefill(
        params=params, padded_tokens=jnp.asarray(rng.integers(0, VOCAB, 8), jnp.int32), true_length=6
    )
    ds = engine.insert(prefix, ds, slot=1)
    lengths = _leaf(ds, "cached_ar_lengths")  # [layers, batch]
    self.assertEqual(lengths.shape, (LAYERS, 4))
    np.testing.assert_array_equal(lengths[:, 1], 0, err_msg=f"cached_ar_lengths[layer][slot] = {lengths.tolist()}")
    np.testing.assert_array_equal(lengths[:, [0, 2, 3]], 3, err_msg=f"cached_ar_lengths = {lengths.tolist()}")


class Qwen3MultisamplingBulkInsertTest(unittest.TestCase):
  """`prefill_multisampling` + `bulk_insert` (one prompt, several first-token samples, one slot per sample)."""

  def test_bulk_insert_of_multisampling_prefix_matches_single_insert(self):
    """Base: `KeyError: 'token_logp'` in bulk_insert (`_prefill_multisampling_jit`'s prefix has no "token_logp" and
    its log probs are None unless return_log_prob). Fixed: every slot holds its sample's token / next_pos and the same
    cache as `prefill` + `insert` of the prompt into that slot; one generate step then equals the single-sample insert
    path and HF."""
    hf = _hf_model("dense")
    rng = np.random.default_rng(11)
    prompt = [int(x) for x in rng.integers(0, VOCAB, 5)]
    padded = jnp.asarray(prompt + [0] * (8 - len(prompt)), jnp.int32)
    slots = [0, 1]
    for scan_layers in (False, True):
      with self.subTest(scan_layers=scan_layers):
        engine, params = _engine("dense", hf, scan_layers=scan_layers, per_device_batch_size=len(slots))
        prefix, _ = engine.prefill_multisampling(
            params=params, padded_tokens=padded, true_length=len(prompt), num_samples=len(slots)
        )
        sample_tokens = np.asarray(prefix["tokens"])  # bulk_insert donates the prefix
        ds = engine.bulk_insert(prefix, engine.init_decode_state(), slots=slots)

        # Reference: single-sample prefill inserted into each slot (insert donates its prefix: one prefill per slot).
        ref = engine.init_decode_state()
        for slot in slots:
          single, _ = engine.prefill(params=params, padded_tokens=padded, true_length=len(prompt))
          ref = engine.insert(single, ref, slot=slot)

        for i, slot in enumerate(slots):
          self.assertEqual(int(np.asarray(ds["tokens"])[slot, 0]), int(sample_tokens[i, 0]))
          self.assertEqual(int(np.asarray(ds["next_pos"])[slot, 0]), len(prompt))
        for name in ("tokens", "next_pos", "generated_tokens", "token_logp"):
          np.testing.assert_array_equal(np.asarray(ds[name]), np.asarray(ref[name]), err_msg=name)
        np.testing.assert_allclose(np.asarray(ds["logits"]), np.asarray(ref["logits"]), rtol=0, atol=1e-6)
        got_leaves = jax.tree_util.tree_leaves_with_path(ds["cache"])
        ref_leaves = jax.tree_util.tree_leaves_with_path(ref["cache"])
        self.assertEqual([p for p, _ in got_leaves], [p for p, _ in ref_leaves])
        for (path, got), (_, want) in zip(got_leaves, ref_leaves):
          np.testing.assert_allclose(
              np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=0, atol=1e-6, err_msg=str(path)
          )

        ds, res = engine.generate(params, ds)
        ref, ref_res = engine.generate(params, ref)
        _, hf_steps = _hf_decode(hf, prompt, [int(sample_tokens[0, 0])])
        for slot in slots:
          step = np.asarray(ds["logits"])[slot, 0]
          self.assertLess(_rel(step, np.asarray(ref["logits"])[slot, 0]), 1e-6, f"slot {slot} vs single insert")
          self.assertLess(_rel(step, hf_steps[0]), TOL, f"slot {slot} vs HF")
          self.assertEqual(int(np.asarray(res.data)[slot, 0]), int(np.asarray(ref_res.data)[slot, 0]))


class KVCacheRaggedArWriteTest(unittest.TestCase):
  """`KVCache.update_ar_key_value` with `use_ragged_attention=True` (the ragged decode path; cache write only)."""

  def test_ragged_ar_write_updates_every_batch_row(self):
    """Each batch row must be written at its own length. The loop ran over axis 0 of the token in ar_cache_axis_order
    (default (1, 2, 0, 3): the length-1 sequence axis), so only row 0 was written and rows >= 1 kept stale K/V."""
    batch, heads, head_dim, prefill_len, target_len = 3, 2, 8, 4, 12
    cache = kvcache.KVCache(
        max_prefill_length=prefill_len,
        max_target_length=target_len,
        batch=batch,
        key_seq_len=1,
        value_seq_len=1,
        key_heads=heads,
        value_heads=heads,
        key_head_size=head_dim,
        value_head_size=head_dim,
        dtype=jnp.float32,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
    )
    order = cache.ar_cache_axis_order
    self.assertEqual(tuple(order), (1, 2, 0, 3))  # the base.yml default
    rng = np.random.default_rng(5)
    key = rng.standard_normal((batch, 1, heads, head_dim)).astype(np.float32)  # logical [batch, seq, heads, d_kv]
    value = rng.standard_normal((batch, 1, heads, head_dim)).astype(np.float32)
    lengths = np.array([1, 5, 3], np.int32)  # distinct per-row AR lengths
    cache.update_ar_key_value(
        jnp.asarray(key),
        jnp.asarray(value),
        cache.ar_key_vars,
        cache.ar_value_vars,
        one_hot_indices=jnp.array([0], jnp.int32),
        lengths=jnp.asarray(lengths),
        use_ragged_attention=True,
    )
    for name, token in (("cached_ar_key", key), ("cached_ar_value", value)):
      want = np.zeros((batch, target_len - prefill_len, heads, head_dim), np.float32)
      for b in range(batch):
        want[b, lengths[b]] = token[b, 0]
      got = np.asarray(getattr(cache, name).get_value(), np.float32)
      np.testing.assert_array_equal(got, np.transpose(want, order), err_msg=name)


if __name__ == "__main__":
  unittest.main()
