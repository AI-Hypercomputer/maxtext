# Copyright 2023–2026 Google LLC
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

# pylint: disable=protected-access
"""Mini-verification suite for DeepSeek-V4.1-Flash LLM backbone on CPU.

Covers:
1. Out-of-the-box config initialization for deepseek4.1-flash and deepseek4.1-flash-mini.
2. Activation quantization (ds41_activation_quant) FP8/FP4 forward values, STE gradients, and MoE path guard.
3. Non-multiple sequence length boundary handling (S % compress_ratio != 0) against the PyTorch reference.
4. Right-padded sequence isolation (decoder_segment_ids == 0 pad tokens do not affect valid token logits).
5. Packed multi-document isolation (decoder_segment_ids == 1, 2 match standalone document runs across all layer types).
6. Individual loss terms (lm_loss, moe_lb_loss), MoEBiasVar updates, scan_layers={False,True} train_step equivalence,
   and multi-step monotonic loss decrease via real train.py functions.
"""

import contextlib
import math
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common import train_state_nnx
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.configs import types
from maxtext.layers import attention_deepseek41
from maxtext.layers import deepseek41_quant
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.models import deepseek4
from maxtext.models import deepseek41
from maxtext.trainers.pre_train import train
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
import ml_dtypes
import numpy as np
import optax
import pytest
from typing import Any
import dataclasses
import functools
import json
import os
from safetensors.numpy import save_file as save_numpy_safetensors
from maxtext.layers import engram_deepseek41

TOKENIZER = os.environ.get("DEEPSEEK_V41_TOKENIZER", "deepseek-ai/DeepSeek-V4.1-Flash")
OFFLINE_TOKENIZER = "src/maxtext/assets/tokenizers/qwen3-tokenizer"
MINI_VOCAB_SIZE = 4096

SEQ = 40
COMPRESS_RATIOS = [0, 0, 2, 2, 1, 1, 1, 1]
KV_SOURCES = [2, 4]
INDEX_SOURCES = [2, 4, 6]
CANDIDATE_SOURCE = 4
ENGRAM_LAYERS = [1, 2]

REF_ARGS = {
    "dtype": "fp32",
    "max_batch_size": 2,
    "max_seq_len": 64,
    "vocab_size": 129280,
    "dim": 64,
    "moe_inter_dim": 32,
    "n_layers": len(COMPRESS_RATIOS),
    "n_mtp_layers": 0,
    "n_heads": 4,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "n_activated_experts": 2,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 16,
    "head_dim": 32,
    "rope_head_dim": 8,
    "norm_eps": 1e-20,
    "o_groups": 2,
    "o_lora_rank": 8,
    "window_size": 8,
    "compress_ratios": tuple(COMPRESS_RATIOS),
    "kv_source_layers": tuple(KV_SOURCES),
    "index_source_layers": tuple(INDEX_SOURCES),
    "compress_rope_theta": 160000.0,
    "original_seq_len": 65536,
    "rope_theta": 10000.0,
    "rope_factor": 16,
    "beta_fast": 32,
    "beta_slow": 1,
    "index_n_heads": 16,
    "index_head_dim": 16,
    "index_topk": 3,
    "candidate_source_layer": CANDIDATE_SOURCE,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 4,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "engram_layer_ids": tuple(ENGRAM_LAYERS),
    "engram_max_ngram_size": 3,
    "engram_vocab_size": 50,
    "engram_n_heads": 2,
    "engram_head_dim": 8,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 99092,
    "dspark_block_size": 0,
}
REF_ARGS["engram_num_embeddings"] = tuple(
    sum(sum(per_ngram) for per_ngram in layer)
    for layer in engram_deepseek41.engram_primes(
        ENGRAM_LAYERS, REF_ARGS["engram_max_ngram_size"], REF_ARGS["engram_n_heads"], REF_ARGS["engram_vocab_size"]
    )
)

# Trimmed deepseek4.1-flash-mini layout: the fewest layers that keep every layer type and still scan two structurally
# identical groups at both compress ratios. Layers: 0 sliding window; 1 sliding window + engram; [2, 3] and [4, 5]
# ratio-2 KV/index source + follower (one scanned segment, 2 repeats); [6, 7] ratio-1 KV/index/candidate source with
# engram + candidate follower; [8, 9] and [10, 11] ratio-1 index-only source reusing KV and candidates + follower (one
# scanned segment, 2 repeats).
MINI_COMPRESS_RATIOS = [0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]
MINI_LAYOUT = {
    "n_layers": len(MINI_COMPRESS_RATIOS),
    "compress_ratios": tuple(MINI_COMPRESS_RATIOS),
    "ds41_kv_source_layers": (2, 4, 6),
    "ds41_index_source_layers": (2, 4, 6, 8, 10),
    "ds41_candidate_source_layer": 6,
    "engram_layer_ids": (1, 6),
}
# Hyper-connection Sinkhorn iterations for tests that compare two runs of the same model: the loop is unrolled, so
# fewer iterations keep the traced graphs small without changing which code paths are exercised.
FAST_HC_SINKHORN_ITERS = 2


def _mini_layout_overrides() -> dict[str, Any]:
  """Config overrides selecting the trimmed MINI_LAYOUT."""
  return {
      "base_num_decoder_layers": MINI_LAYOUT["n_layers"],
      "compress_ratios": list(MINI_LAYOUT["compress_ratios"]),
      "ds41_kv_source_layers": list(MINI_LAYOUT["ds41_kv_source_layers"]),
      "ds41_index_source_layers": list(MINI_LAYOUT["ds41_index_source_layers"]),
      "ds41_candidate_source_layer": MINI_LAYOUT["ds41_candidate_source_layer"],
      "ds41_engram_layers": list(MINI_LAYOUT["engram_layer_ids"]),
  }


def _t2j(t: Any) -> jnp.ndarray:
  return jnp.asarray(t.detach().float().numpy())


def _j2np(x: Any) -> np.ndarray:
  return np.asarray(jax.device_get(x), dtype=np.float32)


def _maxtext_config(**overrides: Any) -> Any:
  """Builds a test Config instance with default mini-verification overrides."""
  args = {
      "run_name": "deepseek41_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "model_name": "deepseek4.1-flash-mini",
      "override_model_config": True,
      "per_device_batch_size": 1.0,
      "max_target_length": SEQ,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "base_emb_dim": REF_ARGS["dim"],
      "base_num_query_heads": REF_ARGS["n_heads"],
      "head_dim": REF_ARGS["head_dim"],
      "qk_rope_head_dim": REF_ARGS["rope_head_dim"],
      "q_lora_rank": REF_ARGS["q_lora_rank"],
      "o_groups": REF_ARGS["o_groups"],
      "o_lora_rank": REF_ARGS["o_lora_rank"],
      "base_mlp_dim": REF_ARGS["moe_inter_dim"],
      "base_moe_mlp_dim": REF_ARGS["moe_inter_dim"],
      "num_experts": REF_ARGS["n_routed_experts"],
      "num_experts_per_tok": REF_ARGS["n_activated_experts"],
      "sparse_matmul": False,
      "capacity_factor": -1,
      "sliding_window_size": REF_ARGS["window_size"],
      "base_num_decoder_layers": len(COMPRESS_RATIOS),
      "compress_ratios": COMPRESS_RATIOS,
      "ds41_kv_source_layers": KV_SOURCES,
      "ds41_index_source_layers": INDEX_SOURCES,
      "indexer_n_heads": REF_ARGS["index_n_heads"],
      "indexer_head_dim": REF_ARGS["index_head_dim"],
      "indexer_topk": REF_ARGS["index_topk"],
      "ds41_candidate_source_layer": CANDIDATE_SOURCE,
      "ds41_candidate_topk_blocks": REF_ARGS["candidate_topk_blocks"],
      "ds41_candidate_block_size": REF_ARGS["candidate_block_size"],
      "ds41_engram_layers": ENGRAM_LAYERS,
      "ds41_engram_vocab_size": REF_ARGS["engram_vocab_size"],
      "ds41_engram_max_ngram_size": REF_ARGS["engram_max_ngram_size"],
      "ds41_engram_n_heads": REF_ARGS["engram_n_heads"],
      "ds41_engram_head_dim": REF_ARGS["engram_head_dim"],
      "tokenizer_path": TOKENIZER,
  }
  args.update(overrides)
  return pyconfig.initialize([sys.argv[0], "src/maxtext/configs/base.yml"], **args)


def _eager_create_nnx_sharded_model(abstract_model, init_fn, mesh=None, named_sharding=None, *, python_scan=False):
  """Eager stand-in for `maxtext_utils_nnx.create_nnx_sharded_model` (same state and shardings, no init compile)."""
  graphdef, abstract_state = nnx.split(abstract_model)
  if named_sharding is None:
    named_sharding = maxtext_utils_nnx.nnx_extract_named_sharding(abstract_state)
  if mesh is None:
    mesh = abstract_model.mesh
  with jax.set_mesh(mesh), jax.disable_jit() if python_scan else contextlib.nullcontext():
    state = nnx.state(init_fn())
  return nnx.merge(graphdef, jax.device_put(state, named_sharding))


def _from_pretrained(cfg: Any, mesh: Any) -> Any:
  """Runs `model_creation_utils.from_pretrained` with eager model initialization.

  Compiling the random initialization of a whole model is far slower than running it eagerly on CPU, and every value
  it produces is either written out as test weights or overwritten by the checkpoint load, which is unchanged. For
  scanned models jit is disabled during initialization so each segment's stacking scan runs as a Python loop of
  eager ops instead of compiling one initialization program per segment.
  """
  eager_create = functools.partial(_eager_create_nnx_sharded_model, python_scan=cfg.scan_layers)
  with mock.patch.object(maxtext_utils_nnx, "create_nnx_sharded_model", eager_create):
    return model_creation_utils.from_pretrained(cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN)


def _single_device_mesh(cfg: Any) -> jax.sharding.Mesh:
  """Builds the config's mesh over a single CPU device.

  Sharding is not under test here, and partitioning for several devices makes every compile of the mini model markedly
  slower.
  """
  return jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg, devices=jax.devices()[:1]), cfg.mesh_axes)


def write_numpy_mini_checkpoint(ckpt_dir: str, seed: int = 1) -> tuple[Any, list[np.ndarray]]:
  """Writes a pure-NumPy MINI_LAYOUT safetensors checkpoint without PyTorch."""
  cfg = _maxtext_config(
      vocab_size=MINI_VOCAB_SIZE,
      **_mini_layout_overrides(),
      ds41_engram_compressed_vocab_size=0,
      tokenizer_path=OFFLINE_TOKENIZER,
      scan_layers=False,
  )
  model = _from_pretrained(cfg, _single_device_mesh(cfg))
  rng = np.random.default_rng(seed)

  engram_unpadded = {
      lid: sum(sum(per_ngram) for per_ngram in layer)
      for lid, layer in zip(
          MINI_LAYOUT["engram_layer_ids"],
          engram_deepseek41.engram_primes(
              MINI_LAYOUT["engram_layer_ids"],
              REF_ARGS["engram_max_ngram_size"],
              REF_ARGS["engram_n_heads"],
              REF_ARGS["engram_vocab_size"],
          ),
      )
  }

  init_gate_biases: list[np.ndarray] = []
  hf_tensors: dict[str, np.ndarray] = {
      "embed.weight": np.asarray(model.token_embedder.embedding[...], np.float32)[:MINI_VOCAB_SIZE],
      "norm.weight": np.asarray(model.decoder.decoder_norm.scale[...], np.float32),
      "head.weight": np.asarray(model.decoder.logits_dense.kernel[...], np.float32).T[:MINI_VOCAB_SIZE],
  }

  specs = deepseek41.build_layer_specs(cfg)
  for i, spec in enumerate(specs):
    layer = getattr(model.decoder, f"layers_{i}")
    hf_tensors[f"layers.{i}.attn_norm.weight"] = np.asarray(layer.pre_self_attention_layer_norm.scale[...], np.float32)
    hf_tensors[f"layers.{i}.ffn_norm.weight"] = np.asarray(layer.post_self_attention_layer_norm.scale[...], np.float32)
    for name in ("hc_attn", "hc_ffn"):
      fn_val = np.asarray(getattr(layer, f"{name}_fn")[...], np.float32)
      hf_tensors[f"layers.{i}.{name}_fn"] = fn_val.reshape(fn_val.shape[0], -1).T.copy()
      hf_tensors[f"layers.{i}.{name}_base"] = np.asarray(getattr(layer, f"{name}_base")[...], np.float32)
      hf_tensors[f"layers.{i}.{name}_scale"] = np.asarray(getattr(layer, f"{name}_scale")[...], np.float32)

    attn = layer.self_attention
    for mt_attr, hf_sub in (
        ("wq_a", "wq_a.weight"),
        ("wq_b", "wq_b.weight"),
        ("wkv", "wkv.weight"),
        ("o_b_proj", "wo_b.weight"),
    ):
      k_val = np.asarray(getattr(attn, mt_attr).kernel[...], np.float32)
      hf_tensors[f"layers.{i}.attn.{hf_sub}"] = k_val.reshape(k_val.shape[0], -1).T.copy()
    oa_val = np.asarray(attn.o_a_proj.kernel[...], np.float32)
    hf_tensors[f"layers.{i}.attn.wo_a.weight"] = oa_val.transpose(0, 2, 1).reshape(-1, oa_val.shape[1]).copy()
    hf_tensors[f"layers.{i}.attn.q_norm.weight"] = np.asarray(attn.q_norm.scale[...], np.float32)
    hf_tensors[f"layers.{i}.attn.kv_norm.weight"] = np.asarray(attn.kv_norm.scale[...], np.float32)
    hf_tensors[f"layers.{i}.attn.attn_sink"] = rng.normal(0.0, 0.2, size=attn.sinks[...].shape).astype(np.float32)

    if spec.is_kv_source:
      cw = np.asarray(attn.compressor.wkv.kernel[...], np.float32)
      hf_tensors[f"layers.{i}.attn.compressor.wkv.weight"] = cw.reshape(cw.shape[0], -1).T.copy()
      if spec.compress_ratio > 1:
        cg = np.asarray(attn.compressor.wgate.kernel[...], np.float32)
        hf_tensors[f"layers.{i}.attn.compressor.wgate.weight"] = cg.reshape(cg.shape[0], -1).T.copy()
      hf_tensors[f"layers.{i}.attn.compressor.norm.weight"] = np.asarray(attn.compressor.norm.scale[...], np.float32)

    if spec.is_index_source:
      iwq = np.asarray(attn.indexer.wq_b.kernel[...], np.float32)
      hf_tensors[f"layers.{i}.attn.indexer.wq_b.weight"] = iwq.reshape(iwq.shape[0], -1).T.copy()
      iwp = np.asarray(attn.indexer.weights_proj.kernel[...], np.float32)
      hf_tensors[f"layers.{i}.attn.indexer.weights_proj.weight"] = iwp.reshape(iwp.shape[0], -1).T.copy()
      if spec.is_kv_source:
        iwk = np.asarray(attn.indexer.wk.kernel[...], np.float32)
        hf_tensors[f"layers.{i}.attn.indexer.wk.weight"] = iwk.reshape(iwk.shape[0], -1).T.copy()
        hf_tensors[f"layers.{i}.attn.indexer.k_norm.weight"] = np.asarray(attn.indexer.k_norm.scale[...], np.float32)

    moe_block = layer.mlp.MoeBlock_0
    gk = np.asarray(moe_block.gate.kernel[...], np.float32)
    hf_tensors[f"layers.{i}.ffn.gate.weight"] = gk.reshape(gk.shape[0], -1).T.copy()
    gb = rng.normal(0.0, 0.05, size=moe_block.gate.bias[...].shape).astype(np.float32)
    hf_tensors[f"layers.{i}.ffn.gate.bias"] = gb
    init_gate_biases.append(gb.copy())
    wi0 = np.asarray(moe_block.wi_0[...], np.float32)
    wi1 = np.asarray(moe_block.wi_1[...], np.float32)
    wo = np.asarray(moe_block.wo[...], np.float32)
    for e in range(cfg.num_experts):
      hf_tensors[f"layers.{i}.ffn.experts.{e}.w1.weight"] = wi0[e].T.copy()
      hf_tensors[f"layers.{i}.ffn.experts.{e}.w3.weight"] = wi1[e].T.copy()
      hf_tensors[f"layers.{i}.ffn.experts.{e}.w2.weight"] = wo[e].T.copy()
    for mt_attr, hf_sub in (("wi_0", "w1"), ("wi_1", "w3"), ("wo", "w2")):
      sk = np.asarray(getattr(layer.mlp.shared_experts, mt_attr).kernel[...], np.float32)
      hf_tensors[f"layers.{i}.ffn.shared_experts.{hf_sub}.weight"] = sk.reshape(sk.shape[0], -1).T.copy()

    if spec.has_engram:
      rows = engram_unpadded[i]
      hf_tensors[f"layers.{i}.engram.embed.weight"] = rng.normal(
          0.0, 0.2, size=(rows, REF_ARGS["engram_head_dim"])
      ).astype(np.float32)
      ew = np.asarray(layer.engram.wkv.kernel[...], np.float32)
      hf_tensors[f"layers.{i}.engram.wkv.weight"] = ew.reshape(ew.shape[0], -1).T.copy()
      hf_tensors[f"layers.{i}.engram.q_weight"] = np.asarray(layer.engram.q_weight[...], np.float32)
      hf_tensors[f"layers.{i}.engram.k_weight"] = np.asarray(layer.engram.k_weight[...], np.float32)

  save_numpy_safetensors(hf_tensors, os.path.join(ckpt_dir, "model-00001-of-00001.safetensors"))
  with open(os.path.join(ckpt_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump({"quantization_config": None}, f)
  return cfg, init_gate_biases


torch: Any = None
F_torch: Any = None
base_test: Any = None
try:
  import torch  # pylint: disable=g-import-not-at-top
  import torch.nn.functional as F_torch  # pylint: disable=g-import-not-at-top
  from tests.unit import deepseek_v41_vs_reference_test as base_test  # pylint: disable=g-import-not-at-top

  HAS_TORCH = True
except (ImportError, ModuleNotFoundError):
  HAS_TORCH = False


def _build_ref_args(args_dict: dict[str, Any]) -> Any:
  """Builds `base_test._RefArgs` keeping only fields declared on `_RefArgs`."""
  valid = {f.name for f in dataclasses.fields(base_test._RefArgs)}  # pylint: disable=protected-access
  return base_test._RefArgs(**{k: v for k, v in args_dict.items() if k in valid})  # pylint: disable=protected-access


def _pow2_ceil_torch(v: Any) -> Any:
  """Computes 2 ** ceil(log2(v)) for positive normal float32 values."""
  mantissa, exp = torch.frexp(v)
  return torch.ldexp(torch.ones_like(v), torch.where(mantissa > 0.5, exp, exp - 1))


def _round_e2m1_torch(x: Any) -> Any:
  """Rounds to nearest-even on the symmetric FP4 E2M1 grid [-6, 6]."""
  mag = x.abs()
  q = torch.zeros_like(mag)
  for midpoint, level, tie_up in (
      (0.25, 0.5, False),
      (0.75, 1.0, True),
      (1.25, 1.5, False),
      (1.75, 2.0, True),
      (2.5, 3.0, False),
      (3.5, 4.0, True),
      (5.0, 6.0, False),
  ):
    q = torch.where((mag >= midpoint) if tie_up else (mag > midpoint), level, q)
  return torch.where(x < 0, -q, q)


def _fp8_act_qdq_torch(x: Any, block_size: int = 32) -> Any:
  """Plain-PyTorch block-wise FP8 E4M3 activation quantize-dequantize with UE8M0 power-of-two scale."""
  grouped = x.float().unflatten(-1, (-1, block_size))
  raw_scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 448.0
  scale = _pow2_ceil_torch(raw_scale)
  deq = (grouped / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
  return deq.flatten(-2).to(x.dtype)


def _fp4_act_qdq_torch(x: Any, block_size: int = 32, *, e4m3_scale: bool = False) -> Any:
  """Plain-PyTorch block-wise FP4 E2M1 activation quantize-dequantize."""
  grouped = x.float().unflatten(-1, (-1, block_size))
  amax = grouped.abs().amax(dim=-1, keepdim=True)
  if e4m3_scale:
    scale = (amax.clamp_min(6.0 * 2.0**-9) / 6.0).clamp_max(448.0).to(torch.float8_e4m3fn).float()
  else:
    scale = _pow2_ceil_torch(amax.clamp_min(6.0 * 2.0**-126) / 6.0)
  deq = _round_e2m1_torch((grouped / scale).clamp(-6.0, 6.0)) * scale
  return deq.flatten(-2).to(x.dtype)


def _run_ref_engram_quantized(engram: Any, x: Any, hash_ids: Any) -> Any:
  """Runs `_RefEngram` with FP8 activation QDQ on the `wkv` input."""
  b, s = hash_ids.shape[:2]
  embed_flat = _fp8_act_qdq_torch(engram.embed(hash_ids).reshape(b, s, -1))
  kv = engram.wkv(embed_flat)
  key = kv[..., : engram.hc_mult * engram.dim].float().reshape(b, s, engram.hc_mult, engram.dim)
  value = kv[..., engram.hc_mult * engram.dim :].float()
  weight = engram.q_weight.float() * engram.k_weight.float()
  h = x.float()
  rstd = torch.rsqrt(h.pow(2).mean(-1) + engram.eps) * torch.rsqrt(key.pow(2).mean(-1) + engram.eps)
  dot = (h * weight * key).sum(-1) * rstd * (engram.dim**-0.5)
  gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
  return (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(x.dtype)


def _run_ref_attn_quantized(attn: Any, x: Any, freqs: Any, shared: dict[str, Any], *, skip_o_qdq: bool = False) -> Any:
  """Runs `_RefAttention` with DS4.1 FP8/FP4 activation QDQ round trips."""
  b, s, _ = x.shape
  xq = _fp8_act_qdq_torch(x)
  qr = attn.q_norm(attn.wq_a(xq))
  q = attn.wq_b(_fp8_act_qdq_torch(qr)).reshape(b, s, attn.n_heads, attn.head_dim)
  base_test._ref_apply_rotary_emb(q[..., -attn.rope_head_dim :], freqs)  # pylint: disable=protected-access
  kv = attn.kv_norm(attn.wkv(xq))
  base_test._ref_apply_rotary_emb(kv[..., -attn.rope_head_dim :], freqs)  # pylint: disable=protected-access
  kv = _fp8_act_qdq_torch(kv)

  pos = torch.arange(s, device=x.device)
  delta = pos[:, None] - pos[None, :]
  mask = ((delta >= 0) & (delta < attn.window_size)).unsqueeze(0).expand(b, -1, -1)
  keys = kv
  if attn.compress_ratio > 0:
    if attn.compressor is not None:
      latent = attn.compressor(x)
      c = latent.size(1)
      block_freqs = freqs[: c * attn.compress_ratio : attn.compress_ratio]
      if attn.indexer is not None:
        idx_k = attn.indexer.index_keys(latent, block_freqs)
        shared["index_k"] = _fp4_act_qdq_torch(idx_k, block_size=32, e4m3_scale=False)
      rot_latent = latent.clone()
      base_test._ref_apply_rotary_emb(  # pylint: disable=protected-access
          rot_latent[..., -attn.rope_head_dim :], block_freqs
      )
      shared["compress_kv"] = _fp4_act_qdq_torch(rot_latent, block_size=16, e4m3_scale=True)
    if attn.indexer is not None:
      idx = attn.indexer
      index_k = shared["index_k"]
      c = index_k.size(1)
      iq = idx.wq_b(_fp8_act_qdq_torch(qr)).reshape(b, s, idx.n_heads, idx.index_head_dim)
      base_test._ref_apply_rotary_emb(iq[..., -idx.rope_head_dim :], freqs)  # pylint: disable=protected-access
      iq = _fp4_act_qdq_torch(iq, block_size=32, e4m3_scale=False)
      iw = idx.weights_proj(x).float() * (idx.index_head_dim**-0.5 * idx.n_heads**-0.5)
      scores = torch.einsum("bshd,btd->bsht", iq.float(), index_k.float())
      scores = (F_torch.relu(scores) * iw.unsqueeze(-1)).sum(dim=2)
      lens = ((torch.arange(s, device=x.device) + 1) // idx.compress_ratio).view(1, s, 1)
      scores = scores.masked_fill(torch.arange(c, device=x.device) >= lens, -torch.inf)
      if idx.is_candidate_source:
        shared["candidates"] = base_test._ref_select_candidate_blocks(  # pylint: disable=protected-access
            scores, lens, idx.candidate_topk_blocks, idx.candidate_block_size
        )
      elif idx.uses_candidates:
        scores = scores.masked_fill(~shared["candidates"], -torch.inf)
      top_idx = scores.topk(min(idx.index_topk, c), dim=-1).indices
      topk_mask = torch.zeros((b, s, c), dtype=torch.bool, device=x.device)
      shared["topk_mask"] = topk_mask.scatter_(-1, top_idx, top_idx < lens)
    keys = torch.cat([kv, shared["compress_kv"].to(kv.dtype)], dim=1)
    mask = torch.cat([mask, shared["topk_mask"]], dim=-1)

  logits = torch.einsum("bshd,btd->bhst", q.float(), keys.float()) * attn.softmax_scale
  logits = logits.masked_fill(~mask.unsqueeze(1), -torch.inf)
  sink = attn.attn_sink.float().view(1, attn.n_heads, 1, 1).expand(b, -1, s, 1)
  probs = torch.cat([logits, sink], dim=-1).softmax(dim=-1)[..., :-1]
  out = torch.einsum("bhst,btd->bshd", probs, keys.float()).to(x.dtype)
  base_test._ref_apply_rotary_emb(  # pylint: disable=protected-access
      out[..., -attn.rope_head_dim :], freqs, inverse=True
  )
  grouped = out.reshape(b, s, attn.n_groups, -1)
  if not skip_o_qdq:
    grouped = _fp8_act_qdq_torch(grouped)
  wo_a = attn.wo_a.weight.reshape(attn.n_groups, attn.o_lora_rank, -1)
  o_mid = torch.einsum("bsgd,grd->bsgr", grouped, wo_a.to(out.dtype)).flatten(2)
  return attn.wo_b(_fp8_act_qdq_torch(o_mid))


def _run_ref_expert_quantized(expert: Any, x: Any, weights: Any = None, *, skip_w2_qdq: bool = False) -> Any:
  """Runs `_RefExpert` with FP8 activation QDQ on up/gate and down projection inputs."""
  xq = _fp8_act_qdq_torch(x)
  gate, up = expert.w1(xq).float(), expert.w3(xq).float()
  if expert.swiglu_limit > 0:
    up = up.clamp(-expert.swiglu_limit, expert.swiglu_limit)
    gate = gate.clamp(max=expert.swiglu_limit)
  h = F_torch.silu(gate) * up
  if weights is not None:
    h = weights * h
  h_in = h.to(x.dtype)
  if not skip_w2_qdq:
    h_in = _fp8_act_qdq_torch(h_in)
  return expert.w2(h_in)


def _run_ref_moe_quantized(ffn: Any, x: Any, *, skip_shared_w2_qdq: bool = False) -> Any:
  """Runs `_RefMoE` with FP8 activation QDQ on routed and shared expert GEMMs."""
  shape = x.size()
  xf = x.view(-1, ffn.dim)
  weights, indices = ffn.gate(xf)
  y = torch.zeros_like(xf, dtype=torch.float32)
  for i, expert in enumerate(ffn.experts):
    idx, top = torch.where(indices == i)
    if idx.numel():
      y[idx] += _run_ref_expert_quantized(expert, xf[idx], weights[idx, top, None])
  y += _run_ref_expert_quantized(ffn.shared_experts, xf, skip_w2_qdq=skip_shared_w2_qdq)
  return y.to(x.dtype).view(shape)


def _run_ref_block_quantized(
    layer: Any,
    h: Any,
    pre_mix: Any,
    freqs: Any,
    shared: dict[str, Any],
    *,
    skip_o_qdq: bool = False,
    skip_shared_w2_qdq: bool = False,
) -> tuple[Any, Any]:
  """Runs one `_RefBlock` with DS4.1 FP8/FP4 activation QDQ round trips."""
  attn_pre, attn_post, attn_comb = layer._hc_mixes(h, "hc_attn")  # pylint: disable=protected-access
  attn_in = layer.attn_norm((pre_mix.unsqueeze(-1) * h.float()).sum(2).to(h.dtype))
  x = _run_ref_attn_quantized(layer.attn, attn_in, freqs, shared, skip_o_qdq=skip_o_qdq)
  h = (attn_post.unsqueeze(-1) * x.float().unsqueeze(2) + torch.einsum("bsjk,bsjd->bskd", attn_comb, h.float())).to(
      h.dtype
  )
  ffn_pre, ffn_post, ffn_comb = layer._hc_mixes(h, "hc_ffn")  # pylint: disable=protected-access
  ffn_in = layer.ffn_norm((attn_pre.unsqueeze(-1) * h.float()).sum(2).to(h.dtype))
  x = _run_ref_moe_quantized(layer.ffn, ffn_in, skip_shared_w2_qdq=skip_shared_w2_qdq)
  h = (ffn_post.unsqueeze(-1) * x.float().unsqueeze(2) + torch.einsum("bsjk,bsjd->bskd", ffn_comb, h.float())).to(h.dtype)
  return h, ffn_pre


_ORIG_MATMUL_PRECISION = None


def setUpModule():
  global _ORIG_MATMUL_PRECISION
  _ORIG_MATMUL_PRECISION = jax.config.jax_default_matmul_precision
  jax.config.update("jax_default_matmul_precision", "highest")


def tearDownModule():
  jax.config.update("jax_default_matmul_precision", _ORIG_MATMUL_PRECISION)


@pytest.mark.cpu_only
class DeepSeek41ConfigAndQuantTest(unittest.TestCase):
  """Tests default YAML initialization and ds41_activation_quant STE/guards."""

  def test_default_yaml_initialization_without_overrides(self):
    for model_name in ("deepseek4.1-flash", "deepseek4.1-flash-mini"):
      cfg = pyconfig.initialize(
          [
              sys.argv[0],
              "src/maxtext/configs/base.yml",
              f"model_name={model_name}",
              "run_name=cfg_init_test",
              "enable_checkpointing=false",
              "skip_jax_distributed_system=true",
          ]
      )
      self.assertEqual(cfg.decoder_block.value, "deepseek41")
      if model_name == "deepseek4.1-flash":
        self.assertTrue(cfg.sparse_matmul)
        self.assertFalse(cfg.ds41_activation_quant)
        self.assertEqual(cfg.capacity_factor, -1.0)
      else:
        self.assertFalse(cfg.sparse_matmul)
        self.assertFalse(cfg.ds41_activation_quant)
        self.assertEqual(cfg.capacity_factor, -1.0)
      self.assertTrue(cfg.float32_gate_logits)

    # Confirm pyconfig.initialize loads deepseek4.1-flash both with and without sparse_matmul on CLI without ValueError
    for sparse_flag in ("sparse_matmul=true", "sparse_matmul=false"):
      cfg_cli = pyconfig.initialize(
          [
              sys.argv[0],
              "src/maxtext/configs/base.yml",
              "model_name=deepseek4.1-flash",
              sparse_flag,
              "run_name=cfg_cli_sparse_test",
              "enable_checkpointing=false",
              "skip_jax_distributed_system=true",
          ]
      )
      self.assertEqual(cfg_cli.decoder_block.value, "deepseek41")

  def test_router_float32_gate_logits_computation(self):
    """Verifies RoutedMoE gate computes router scores in float32 and preserves float64."""
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devices[:1]), ("fsdp",))
    batch_size = 2
    seq_len = 16
    cfg = _maxtext_config(
        dtype="bfloat16",
        weight_dtype="bfloat16",
        float32_gate_logits=True,
        matmul_precision="default",
        sparse_matmul=False,
        capacity_factor=-1,
    )
    k_init = initializers.nd_dense_init(1.0, "fan_in", "truncated_normal")
    with jax.set_mesh(mesh):
      moe_layer = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=k_init,
          kernel_axes=("embed_router", None),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          rngs=nnx.Rngs(params=0),
      )
      self.assertEqual(moe_layer.gate.dtype, jnp.float32)
      self.assertEqual(moe_layer.gate.matmul_precision, "highest")

      key_x = jax.random.PRNGKey(42)
      x_bf16 = jax.random.normal(key_x, (batch_size, seq_len, cfg.emb_dim), dtype=jnp.bfloat16)
      gate_logits, pre_bias_logits = moe_layer.gate(x_bf16)
      self.assertEqual(gate_logits.dtype, jnp.float32)
      self.assertIsNotNone(pre_bias_logits)
      assert pre_bias_logits is not None
      self.assertEqual(pre_bias_logits.dtype, jnp.float32)

      kernel_val = moe_layer.gate.kernel[...]
      ref_raw_fp32 = jnp.einsum(
          "bsd,de->bse",
          x_bf16.astype(jnp.float32),
          kernel_val.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )
      ref_scores_fp32 = jnp.sqrt(jax.nn.softplus(ref_raw_fp32))
      np.testing.assert_allclose(pre_bias_logits, ref_scores_fp32, rtol=1e-5, atol=1e-5)

      # Negative control: float32_gate_logits=False computes gate logits in bfloat16 and diverges.
      cfg_nof32 = _maxtext_config(
          dtype="bfloat16",
          weight_dtype="bfloat16",
          float32_gate_logits=False,
          matmul_precision="default",
          sparse_matmul=False,
          capacity_factor=-1,
      )
      moe_nof32 = moe.RoutedMoE(
          config=cfg_nof32,
          num_experts=cfg_nof32.num_experts,
          num_experts_per_tok=cfg_nof32.num_experts_per_tok,
          mesh=mesh,
          kernel_init=k_init,
          kernel_axes=("embed_router", None),
          intermediate_dim=cfg_nof32.moe_mlp_dim,
          dtype=cfg_nof32.dtype,
          weight_dtype=cfg_nof32.weight_dtype,
          rngs=nnx.Rngs(params=0),
      )
      moe_nof32.gate.kernel[...] = kernel_val
      _, pre_bias_bf16 = moe_nof32.gate(x_bf16)
      assert pre_bias_bf16 is not None
      diff_neg = float(jnp.max(jnp.abs(pre_bias_bf16.astype(jnp.float32) - ref_scores_fp32)))
      self.assertGreater(diff_neg, 1e-4)

      # fp64 parity and upcast safety: float64 must remain float64 when float32_gate_logits is True.
      jax.config.update("jax_enable_x64", True)
      try:
        moe_f64 = moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=k_init,
            kernel_axes=("embed_router", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=jnp.float64,
            weight_dtype=jnp.float64,
            rngs=nnx.Rngs(params=0),
        )
        self.assertEqual(moe_f64.gate.dtype, jnp.float64)
        x_f64 = x_bf16.astype(jnp.float64)
        _, pre_bias_f64 = moe_f64.gate(x_f64)
        assert pre_bias_f64 is not None
        self.assertEqual(pre_bias_f64.dtype, jnp.float64)
        ref_raw_f64 = jnp.einsum(
            "bsd,de->bse",
            x_f64,
            moe_f64.gate.kernel[...],
            precision=jax.lax.Precision.HIGHEST,
        )
        ref_scores_f64 = jnp.sqrt(jax.nn.softplus(ref_raw_f64))
        frob_rel = float(jnp.linalg.norm(pre_bias_f64 - ref_scores_f64) / jnp.linalg.norm(ref_scores_f64))
        self.assertLessEqual(frob_rel, 1e-12)
        # Full RoutedMoE.__call__ must also preserve float64 routing_inputs when calling self.gate.
        seen_gate_inputs = []
        orig_gate = moe_f64.gate

        def recording_gate(gate_x, *args, **kwargs):
          seen_gate_inputs.append(gate_x)
          return orig_gate(gate_x, *args, **kwargs)

        x_f64_precise = x_bf16.astype(jnp.float64) + 1e-8
        moe_f64.gate = recording_gate
        try:
          with jax.set_mesh(mesh):
            moe_f64(x_f64_precise)
        finally:
          moe_f64.gate = orig_gate
        self.assertEqual(len(seen_gate_inputs), 1)
        self.assertEqual(seen_gate_inputs[0].dtype, jnp.float64)
        np.testing.assert_array_equal(np.asarray(seen_gate_inputs[0]), np.asarray(x_f64_precise))
      finally:
        jax.config.update("jax_enable_x64", False)

  def test_activation_quant_ste_and_guard(self):
    x = jnp.linspace(-2.0, 2.0, 64, dtype=jnp.float32).reshape(2, 32)
    q8 = deepseek41_quant.fp8_qdq(x, block_size=32)
    q4 = deepseek41_quant.fp4_qdq(x, block_size=32, e4m3_scale=False)
    q4_e4m3 = deepseek41_quant.fp4_qdq(x, block_size=16, e4m3_scale=True)
    self.assertEqual(q8.shape, x.shape)
    self.assertEqual(q4.shape, x.shape)
    self.assertEqual(q4_e4m3.shape, x.shape)

    # Parity with reference activation quantization and negative control.
    x_np = np.asarray(x, dtype=np.float32)
    g32 = x_np.reshape(2, 1, 32)
    s8_ref = np.exp2(np.ceil(np.log2(np.maximum(np.max(np.abs(g32), axis=-1, keepdims=True), 1e-4) / 448.0))).astype(
        np.float32
    )
    q8_ref = (np.clip(g32 / s8_ref, -448.0, 448.0).astype(ml_dtypes.float8_e4m3fn).astype(np.float32) * s8_ref).reshape(
        2, 32
    )
    np.testing.assert_allclose(np.asarray(q8), q8_ref, rtol=0.0, atol=1e-6)

    s4_ref = np.exp2(
        np.ceil(np.log2(np.maximum(np.max(np.abs(g32), axis=-1, keepdims=True), 6.0 * 2.0**-126) / 6.0))
    ).astype(np.float32)
    q4_ref = (np.clip(g32 / s4_ref, -6.0, 6.0).astype(ml_dtypes.float4_e2m1fn).astype(np.float32) * s4_ref).reshape(2, 32)
    np.testing.assert_allclose(np.asarray(q4), q4_ref, rtol=0.0, atol=1e-6)

    g16 = x_np.reshape(2, 2, 16)
    s4_e4m3_ref = (
        (np.maximum(np.max(np.abs(g16), axis=-1, keepdims=True), 6.0 * 2.0**-9) / 6.0)
        .astype(ml_dtypes.float8_e4m3fn)
        .astype(np.float32)
    )
    q4_e4m3_ref = (
        np.clip(g16 / s4_e4m3_ref, -6.0, 6.0).astype(ml_dtypes.float4_e2m1fn).astype(np.float32) * s4_e4m3_ref
    ).reshape(2, 32)
    np.testing.assert_allclose(np.asarray(q4_e4m3), q4_e4m3_ref, rtol=0.0, atol=1e-6)
    self.assertFalse(np.allclose(q8, x))
    self.assertFalse(np.allclose(q4, x))
    self.assertFalse(np.allclose(q4_e4m3, x))

    # Large amax (> 2688.0 = FP4_MAX * FP8_MAX) must saturate e4m3 scale to 448.0 rather than overflowing to NaN.
    x_overflow = jnp.concatenate(
        [jnp.array([[3000.0]], dtype=jnp.float32), jnp.ones((1, 15), dtype=jnp.float32)],
        axis=1,
    )
    q_overflow = deepseek41_quant.fp4_qdq(x_overflow, block_size=16, e4m3_scale=True)
    self.assertTrue(bool(jnp.all(jnp.isfinite(q_overflow))))
    np.testing.assert_allclose(float(q_overflow[0, 0]), 2688.0, rtol=0.0, atol=1e-4)
    if HAS_TORCH:
      t_overflow = torch.tensor(np.asarray(x_overflow), dtype=torch.float32)
      t_overflow_q = _fp4_act_qdq_torch(t_overflow, block_size=16, e4m3_scale=True)
      np.testing.assert_allclose(np.asarray(q_overflow), t_overflow_q.numpy(), rtol=0.0, atol=1e-4)

    # Straight-through estimator passes exact unit gradients.
    g8 = jax.grad(lambda t: jnp.sum(deepseek41_quant.fp8_qdq(t, block_size=32)))(x)
    g4 = jax.grad(lambda t: jnp.sum(deepseek41_quant.fp4_qdq(t, block_size=32)))(x)
    np.testing.assert_allclose(np.asarray(g8), np.ones_like(x), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(g4), np.ones_like(x), rtol=1e-6, atol=1e-6)

    # Forward and backward execution of DeepSeek41DecoderLayer under quant vs no-quant.
    cfg_quant = _maxtext_config(
        dtype="float32",
        weight_dtype="float32",
        ds41_activation_quant=True,
        sparse_matmul=False,
        capacity_factor=-1,
        q_lora_rank=64,
        o_lora_rank=64,
        indexer_head_dim=32,
        ds41_engram_head_dim=16,
        tokenizer_path=OFFLINE_TOKENIZER,
        ds41_engram_compressed_vocab_size=0,
        ds41_hc_sinkhorn_iters=FAST_HC_SINKHORN_ITERS,
    )
    cfg_noquant = _maxtext_config(
        dtype="float32",
        weight_dtype="float32",
        ds41_activation_quant=False,
        sparse_matmul=False,
        capacity_factor=-1,
        q_lora_rank=64,
        o_lora_rank=64,
        indexer_head_dim=32,
        ds41_engram_head_dim=16,
        tokenizer_path=OFFLINE_TOKENIZER,
        ds41_engram_compressed_vocab_size=0,
        ds41_hc_sinkhorn_iters=FAST_HC_SINKHORN_ITERS,
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    specs = deepseek41.build_layer_specs(cfg_quant)
    self.assertGreater(specs[2].compress_ratio, 0)
    self.assertTrue(specs[2].has_engram)

    x_in = jax.random.normal(jax.random.PRNGKey(42), (2, 16, cfg_quant.emb_dim), dtype=jnp.float32)
    carry_q = deepseek41.initial_carry(x_in, cfg_quant.mhc_expansion_rate)
    carry_nq = deepseek41.initial_carry(x_in, cfg_noquant.mhc_expansion_rate)
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32), (2, 16))
    tokens = jnp.ones((2, 16), dtype=jnp.int32)
    seg_ids = jnp.ones((2, 16), dtype=jnp.int32)

    for spec in (specs[0], specs[2]):
      with jax.set_mesh(mesh):
        layer_q = deepseek41.DeepSeek41DecoderLayer(
            config=cfg_quant, mesh=mesh, model_mode="train", spec=spec, rngs=nnx.Rngs(params=0)
        )
        layer_nq = deepseek41.DeepSeek41DecoderLayer(
            config=cfg_noquant, mesh=mesh, model_mode="train", spec=spec, rngs=nnx.Rngs(params=0)
        )

      gdef_q, params_q, other_q = nnx.split(layer_q, nnx.Param, ...)
      gdef_nq, _, other_nq = nnx.split(layer_nq, nnx.Param, ...)
      params_synced = jax.tree.map(lambda t: t, params_q)

      def f_q(p, o, gdef=gdef_q):
        m = nnx.merge(gdef, p, o, copy=True)
        out = m(carry_q, pos, tokens, decoder_segment_ids=seg_ids)
        return jnp.sum(out["h"])

      def f_nq(p, o, gdef=gdef_nq):
        m = nnx.merge(gdef, p, o, copy=True)
        out = m(carry_nq, pos, tokens, decoder_segment_ids=seg_ids)
        return jnp.sum(out["h"])

      # One jitted value-and-grad per variant yields both the forward loss and the gradients.
      loss_q, grad_q = jax.jit(jax.value_and_grad(f_q))(params_q, other_q)
      loss_nq, grad_nq = jax.jit(jax.value_and_grad(f_nq))(params_synced, other_nq)
      self.assertTrue(jnp.isfinite(loss_q))
      self.assertTrue(jnp.isfinite(loss_nq))
      self.assertGreater(float(jnp.abs(loss_q - loss_nq)), 1e-4)

      max_grad_diff = max(
          float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree.leaves(grad_q), jax.tree.leaves(grad_nq))
      )
      self.assertGreater(max_grad_diff, 1e-4)

    with self.assertRaisesRegex(ValueError, "ds41_activation_quant"):
      _maxtext_config(ds41_activation_quant=True, sparse_matmul=True)
    with self.assertRaisesRegex(ValueError, "ds41_activation_quant"):
      _maxtext_config(ds41_activation_quant=True, sparse_matmul=False, capacity_factor=1.0)
    with self.assertRaisesRegex(ValueError, "ds41_activation_quant"):
      types.RLConfig(model_name="deepseek4.1-flash-mini", ds41_activation_quant=True, sparse_matmul=True)
    with self.assertRaisesRegex(ValueError, "ds41_activation_quant"):
      types.RLConfig(
          model_name="deepseek4.1-flash-mini",
          ds41_activation_quant=True,
          sparse_matmul=False,
          capacity_factor=1.0,
      )


@pytest.mark.cpu_only
@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class DeepSeek41OddSeqLenReferenceTest(unittest.TestCase):
  """Tests non-multiple sequence length boundary handling against the PyTorch reference."""

  @classmethod
  def setUpClass(cls):
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    torch.manual_seed(7)
    cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    cls.ref = base_test._RefTransformer(_build_ref_args(REF_ARGS), cls.tokenizer)  # pylint: disable=protected-access
    base_test._init_reference(cls.ref, seed=7)  # pylint: disable=protected-access

  def test_non_multiple_sequence_length_matches_reference(self):
    # S = 35 is odd, so ratio-2 compressor has a trailing 1-token partial group that must be dropped.
    seq_odd = 35
    config = _maxtext_config(max_target_length=seq_odd)
    ids = torch.randint(0, REF_ARGS["vocab_size"], (2, seq_odd))
    with torch.inference_mode():
      b, s = ids.shape
      hashes = self.ref.engram_hash(ids)
      h = self.ref.embed(ids).unsqueeze(2).repeat(1, 1, REF_ARGS["hc_mult"], 1)
      pre_mix = torch.zeros((b, s, REF_ARGS["hc_mult"]), dtype=torch.float32)
      pre_mix[..., 0] = 1.0
      shared: dict[str, Any] = {}
      for i, layer in enumerate(self.ref.layers):
        if layer.engram is not None:
          h = layer.engram(h, hashes[:, :, layer.engram.layer_hash_index, :])
        h, pre_mix = layer(h, pre_mix, self.ref.freqs_for(i, s), shared)
      ref_collapsed = (pre_mix.unsqueeze(-1) * h.float()).sum(2).to(h.dtype).numpy()

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    with mesh:
      specs = deepseek41.build_layer_specs(config)
      layers = []
      for i, spec in enumerate(specs):
        layer = deepseek41.DeepSeek41DecoderLayer(config, mesh, "train", spec, rngs=nnx.Rngs(i))
        base_test.copy_layer(layer, self.ref.layers[i])
        layers.append(layer)
      tokens = jnp.asarray(ids.numpy(), jnp.int32)
      positions = jnp.broadcast_to(jnp.arange(seq_odd, dtype=jnp.int32), (2, seq_odd))
      seg_ids = jnp.ones((2, seq_odd), dtype=jnp.int32)
      carry = deepseek41.initial_carry(_t2j(self.ref.embed(ids)), REF_ARGS["hc_mult"])
      for layer in layers:
        carry = layer(carry, positions, tokens, decoder_segment_ids=seg_ids)
      mt_collapsed = _j2np(deepseek41.DeepSeek41DecoderLayer.hc_pre(carry["h"], carry["pre_mix"]))
    np.testing.assert_allclose(mt_collapsed, ref_collapsed, rtol=2e-3, atol=2e-3)

  def test_activation_quant_placement_matches_reference(self):
    # Widths widened to multiples of the 32-element FP8/FP4 block size so every MLA, indexer,
    # engram, shared-MLP, and dense routed-MoE qdq site executes on the mini-twin.
    seq_odd = 35
    quant_ref_args = {
        **REF_ARGS,
        "q_lora_rank": 32,
        "o_lora_rank": 16,
        "index_head_dim": 32,
    }
    torch.manual_seed(11)
    ref_q = base_test._RefTransformer(_build_ref_args(quant_ref_args), self.tokenizer)  # pylint: disable=protected-access
    base_test._init_reference(ref_q, seed=11)  # pylint: disable=protected-access
    ids = torch.randint(0, quant_ref_args["vocab_size"], (2, seq_odd))

    def run_ref(*, skip_o_qdq: bool = False, skip_shared_w2_layer0: bool = False):
      with torch.inference_mode():
        b, s = ids.shape
        hashes = ref_q.engram_hash(ids)
        h = ref_q.embed(ids).unsqueeze(2).repeat(1, 1, quant_ref_args["hc_mult"], 1)
        pre_mix = torch.zeros((b, s, quant_ref_args["hc_mult"]), dtype=torch.float32)
        pre_mix[..., 0] = 1.0
        shared: dict[str, Any] = {}
        per_layer = []
        for i, layer in enumerate(ref_q.layers):
          if layer.engram is not None:
            h = _run_ref_engram_quantized(layer.engram, h, hashes[:, :, layer.engram.layer_hash_index, :])
          h, pre_mix = _run_ref_block_quantized(
              layer,
              h,
              pre_mix,
              ref_q.freqs_for(i, s),
              shared,
              skip_o_qdq=skip_o_qdq,
              skip_shared_w2_qdq=(skip_shared_w2_layer0 and i == 0),
          )
          per_layer.append((h.clone().numpy(), pre_mix.clone().numpy()))
        collapsed = (pre_mix.unsqueeze(-1) * h.float()).sum(2).to(h.dtype).numpy()
      return per_layer, collapsed

    ref_per_layer, ref_collapsed = run_ref()

    config = _maxtext_config(
        max_target_length=seq_odd,
        ds41_activation_quant=True,
        q_lora_rank=32,
        o_lora_rank=16,
        indexer_head_dim=32,
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    with jax.set_mesh(mesh):
      specs = deepseek41.build_layer_specs(config)
      tokens = jnp.asarray(ids.numpy(), jnp.int32)
      positions = jnp.broadcast_to(jnp.arange(seq_odd, dtype=jnp.int32), (2, seq_odd))
      seg_ids = jnp.ones((2, seq_odd), dtype=jnp.int32)
      carry = deepseek41.initial_carry(_t2j(ref_q.embed(ids)), quant_ref_args["hc_mult"])
      for i, spec in enumerate(specs):
        layer = deepseek41.DeepSeek41DecoderLayer(config, mesh, "train", spec, rngs=nnx.Rngs(i))
        base_test.copy_layer(layer, ref_q.layers[i])
        carry = layer(carry, positions, tokens, decoder_segment_ids=seg_ids)
        ref_h, ref_pre = ref_per_layer[i]
        np.testing.assert_allclose(
            _j2np(carry["h"]), ref_h, rtol=2e-3, atol=2e-3, err_msg=f"hidden mismatch at layer {i}"
        )
        np.testing.assert_allclose(
            _j2np(carry["pre_mix"]), ref_pre, rtol=2e-3, atol=2e-3, err_msg=f"pre_mix mismatch at layer {i}"
        )
      mt_collapsed = _j2np(deepseek41.DeepSeek41DecoderLayer.hc_pre(carry["h"], carry["pre_mix"]))
    np.testing.assert_allclose(mt_collapsed, ref_collapsed, rtol=2e-3, atol=2e-3)

    # Negative control 1: drop the in-place FP8 qdq on attention `o` before `wo_a`.
    _, bad_o_collapsed = run_ref(skip_o_qdq=True)
    with self.assertRaises(AssertionError):
      np.testing.assert_allclose(mt_collapsed, bad_o_collapsed, rtol=2e-3, atol=2e-3)

    # Negative control 2: drop one quantized-GEMM input site (`layers[0].ffn.shared_experts.w2`).
    _, bad_w2_collapsed = run_ref(skip_shared_w2_layer0=True)
    with self.assertRaises(AssertionError):
      np.testing.assert_allclose(mt_collapsed, bad_w2_collapsed, rtol=2e-3, atol=2e-3)


@nnx.jit
def _run_layer_stack(layers, carry, positions, tokens, segment_ids):
  """Runs unscanned decoder layers in sequence (compiled once per input shape) and collapses the residual streams."""
  for layer in layers:
    carry = layer(carry, positions, tokens, decoder_segment_ids=segment_ids)
  return deepseek41.DeepSeek41DecoderLayer.hc_pre(carry["h"], carry["pre_mix"])


@pytest.mark.cpu_only
class DeepSeek41ChallengingInputsTest(unittest.TestCase):
  """Torch-free tests for odd sequence lengths, right-padding isolation, and packed document isolation."""

  @classmethod
  def setUpClass(cls):
    rng = np.random.default_rng(7)
    cls.embed_table = rng.standard_normal((MINI_VOCAB_SIZE, REF_ARGS["dim"])).astype(np.float32)

  def _cfg(self, max_target_length: int, **overrides):
    overrides.setdefault("ds41_hc_sinkhorn_iters", FAST_HC_SINKHORN_ITERS)
    return _maxtext_config(
        vocab_size=MINI_VOCAB_SIZE,
        max_target_length=max_target_length,
        tokenizer_path=OFFLINE_TOKENIZER,
        ds41_engram_compressed_vocab_size=0,
        **overrides,
    )

  def _build_unscanned_layers(self, config, mesh):
    """Builds unscanned DeepSeek-V4.1 decoder layers with non-zero Engram embeddings."""
    specs = deepseek41.build_layer_specs(config)
    layers = []
    for i, spec in enumerate(specs):
      layer = deepseek41.DeepSeek41DecoderLayer(config, mesh, "train", spec, rngs=nnx.Rngs(100 + i))
      if spec.has_engram:
        engram_rng = np.random.default_rng(200 + i)
        layer.engram.embed[...] = jnp.asarray(
            engram_rng.normal(0.0, 0.2, size=layer.engram.embed[...].shape).astype(np.float32)
        )
      layers.append(layer)
    return layers

  def _embed(self, ids_np: np.ndarray) -> jnp.ndarray:
    return jnp.asarray(self.embed_table[ids_np])

  def test_non_multiple_sequence_length_scanned_vs_unscanned(self):
    ckpt_dir = tempfile.mkdtemp(prefix="dsv41_odd_seq_")
    self.addCleanup(shutil.rmtree, ckpt_dir, True)
    write_numpy_mini_checkpoint(ckpt_dir, seed=5)

    seq_odd = 35
    rng = np.random.default_rng(17)
    tokens = jnp.asarray(rng.integers(0, MINI_VOCAB_SIZE, size=(2, seq_odd), dtype=np.int32))
    positions = jnp.broadcast_to(jnp.arange(seq_odd, dtype=jnp.int32), tokens.shape)
    seg_ids = jnp.ones_like(tokens)
    outs = []
    for scan_layers in (False, True):
      cfg = self._cfg(
          seq_odd,
          **_mini_layout_overrides(),
          scan_layers=scan_layers,
          load_parameters_path=ckpt_dir,
          source_checkpoint_layout="safetensors_dynamic",
      )
      model = _from_pretrained(cfg, _single_device_mesh(cfg))
      graphdef, state = nnx.split(model)

      @jax.jit
      def forward(state_in, graphdef=graphdef):
        return nnx.merge(graphdef, state_in, copy=True)(
            decoder_input_tokens=tokens,
            decoder_positions=positions,
            decoder_segment_ids=seg_ids,
            enable_dropout=False,
        )

      outs.append(_j2np(forward(state)))
    np.testing.assert_allclose(outs[1], outs[0], rtol=1e-5, atol=1e-5)

  def test_right_padding_isolation(self):
    valid_len = 24
    padded_len = 40
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    # Layer construction does not depend on max_target_length, so the unpadded run uses the same (identically seeded)
    # layers as the padded runs.
    cfg_padded = self._cfg(padded_len)

    rng = np.random.default_rng(21)
    ids_valid = rng.integers(0, MINI_VOCAB_SIZE, size=(1, valid_len), dtype=np.int32)
    pad_tokens_a = rng.integers(0, MINI_VOCAB_SIZE, size=(1, padded_len - valid_len), dtype=np.int32)
    pad_tokens_b = rng.integers(0, MINI_VOCAB_SIZE, size=(1, padded_len - valid_len), dtype=np.int32)
    ids_pad_a = np.concatenate([ids_valid, pad_tokens_a], axis=1)
    ids_pad_b = np.concatenate([ids_valid, pad_tokens_b], axis=1)

    with mesh:
      layers_padded = self._build_unscanned_layers(cfg_padded, mesh)
      layers_valid = layers_padded

      # 1. Unpadded forward
      tok_v = jnp.asarray(ids_valid, jnp.int32)
      pos_v = jnp.arange(valid_len, dtype=jnp.int32)[None, :]
      seg_v = jnp.ones((1, valid_len), dtype=jnp.int32)
      carry_v = deepseek41.initial_carry(self._embed(ids_valid), REF_ARGS["hc_mult"])
      out_v = _j2np(_run_layer_stack(layers_valid, carry_v, pos_v, tok_v, seg_v))

      # 2. Padded forward with two different random pad tails
      pos_p = jnp.concatenate(
          [jnp.arange(valid_len, dtype=jnp.int32), jnp.zeros(padded_len - valid_len, dtype=jnp.int32)]
      )[None, :]
      seg_p = jnp.concatenate([jnp.ones(valid_len, dtype=jnp.int32), jnp.zeros(padded_len - valid_len, dtype=jnp.int32)])[
          None, :
      ]
      outs_p = []
      for ids_p in (ids_pad_a, ids_pad_b):
        tok_p = jnp.asarray(ids_p, jnp.int32)
        carry_p = deepseek41.initial_carry(self._embed(ids_p), REF_ARGS["hc_mult"])
        outs_p.append(_j2np(_run_layer_stack(layers_padded, carry_p, pos_p, tok_p, seg_p)))

    np.testing.assert_allclose(outs_p[0][:, :valid_len], out_v, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(outs_p[0][:, :valid_len], outs_p[1][:, :valid_len], rtol=1e-6, atol=1e-6)

  def test_packed_multi_document_isolation(self):
    """Verifies multi-document segment isolation via explicit decoder_segment_ids (with packing=False).

    Note on sequence packing: config packing=True is rejected until packers pad documents to a multiple of
    lcm(2, candidate_block_size) (8 on full model / 4 on mini) so Doc 2 avoids compression phase shifts.
    """
    # Doc 1: length 16 (aligned to compress_ratio=2 and candidate_block_size*ratio = 4*2 = 8).
    # Doc 2: length 24. Packed length = 40.
    len1, len2 = 16, 24
    packed_len = len1 + len2
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    # Layer construction does not depend on max_target_length, so the standalone documents run through the same
    # (identically seeded) layers as the packed sequence.
    cfg_packed = self._cfg(packed_len)

    rng = np.random.default_rng(29)
    ids1 = rng.integers(0, MINI_VOCAB_SIZE, size=(1, len1), dtype=np.int32)
    ids1_alt = rng.integers(0, MINI_VOCAB_SIZE, size=(1, len1), dtype=np.int32)
    ids2 = rng.integers(0, MINI_VOCAB_SIZE, size=(1, len2), dtype=np.int32)
    ids_packed = np.concatenate([ids1, ids2], axis=1)
    ids_packed_alt = np.concatenate([ids1_alt, ids2], axis=1)

    with mesh:
      layers_packed = self._build_unscanned_layers(cfg_packed, mesh)
      layers1 = layers2 = layers_packed

      def run_standalone(layers, ids_np, length):
        tok = jnp.asarray(ids_np, jnp.int32)
        pos = jnp.arange(length, dtype=jnp.int32)[None, :]
        seg = jnp.ones((1, length), dtype=jnp.int32)
        carry = deepseek41.initial_carry(self._embed(ids_np), REF_ARGS["hc_mult"])
        return _j2np(_run_layer_stack(layers, carry, pos, tok, seg))

      out1 = run_standalone(layers1, ids1, len1)
      out2 = run_standalone(layers2, ids2, len2)

      pos_packed = jnp.concatenate([jnp.arange(len1, dtype=jnp.int32), jnp.arange(len2, dtype=jnp.int32)])[None, :]
      seg_packed = jnp.concatenate([jnp.ones(len1, dtype=jnp.int32), jnp.full(len2, 2, dtype=jnp.int32)])[None, :]

      def run_packed(ids_p):
        tok = jnp.asarray(ids_p, jnp.int32)
        carry = deepseek41.initial_carry(self._embed(ids_p), REF_ARGS["hc_mult"])
        return _j2np(_run_layer_stack(layers_packed, carry, pos_packed, tok, seg_packed))

      out_packed = run_packed(ids_packed)
      out_packed_alt = run_packed(ids_packed_alt)

    np.testing.assert_allclose(out_packed[:, :len1], out1, rtol=1e-4, atol=5e-5)
    np.testing.assert_allclose(out_packed[:, len1:], out2, rtol=1e-4, atol=5e-5)
    # Changing Doc 1 tokens does not perturb Doc 2 outputs at all.
    np.testing.assert_allclose(out_packed[:, len1:], out_packed_alt[:, len1:], rtol=1e-6, atol=1e-6)

  def test_indexer_handles_seq_len_below_compress_ratio_with_segment_ids(self):
    cfg = self._cfg(
        1,
        base_num_decoder_layers=1,
        compress_ratios=[2],
        ds41_kv_source_layers=[0],
        ds41_index_source_layers=[0],
        ds41_candidate_source_layer=0,
        ds41_engram_layers=[],
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    with jax.set_mesh(mesh):
      layer = deepseek41.DeepSeek41DecoderLayer(
          config=cfg,
          mesh=mesh,
          model_mode=MODEL_MODE_TRAIN,
          spec=deepseek41.build_layer_specs(cfg)[0],
          rngs=nnx.Rngs(params=0),
      )
      x_emb = self._embed(np.array([[3]], dtype=np.int32))
      carry = deepseek41.initial_carry(x_emb, REF_ARGS["hc_mult"])
      pos = jnp.zeros((1, 1), dtype=jnp.int32)
      tok = jnp.array([[3]], dtype=jnp.int32)
      seg = jnp.ones((1, 1), dtype=jnp.int32)
      out_none = layer(carry, pos, tok, decoder_segment_ids=None)
      out_seg = layer(carry, pos, tok, decoder_segment_ids=seg)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_seg["h"]))))
    np.testing.assert_allclose(_j2np(out_seg["h"]), _j2np(out_none["h"]), rtol=1e-5, atol=1e-5)


@pytest.mark.cpu_only
class DeepSeek41TrainingAndMiniVerificationTest(unittest.TestCase):
  """Tests real train.py loss_fn, moe_lb_loss, MoEBiasVar updates, scan_layers parity, and multi-step training."""

  @classmethod
  def setUpClass(cls):
    cls.ckpt_dir = tempfile.mkdtemp(prefix="dsv41_train_verify_")
    _, cls.init_gate_biases = write_numpy_mini_checkpoint(cls.ckpt_dir, seed=11)

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.ckpt_dir, ignore_errors=True)
    super().tearDownClass()

  def _make_config(self, scan_layers: bool, **overrides):
    """Constructs a MaxTextConfig for DeepSeek-V4.1 mini training."""
    overrides.setdefault("remat_policy", "none")
    cfg = _maxtext_config(
        vocab_size=MINI_VOCAB_SIZE,
        **_mini_layout_overrides(),
        ds41_engram_compressed_vocab_size=0,
        ds41_hc_sinkhorn_iters=FAST_HC_SINKHORN_ITERS,
        tokenizer_path=OFFLINE_TOKENIZER,
        scan_layers=scan_layers,
        load_parameters_path=self.ckpt_dir,
        source_checkpoint_layout="safetensors_dynamic",
        load_balance_loss_weight=0.0001,
        routed_bias=True,
        routed_bias_update_rate=0.001,
        learning_rate=1e-3,
        gradient_clipping_threshold=1.0,
        **overrides,
    )
    object.__setattr__(cfg, "model_name", "deepseek4.1-flash-mini")
    return cfg

  def _build_train_state(self, config):
    """Builds TrainStateNNX and shardings on the target mesh."""
    mesh = _single_device_mesh(config)
    model = _from_pretrained(config, mesh)
    # On one device, `optax.flatten` runs the same AdamW math on a single concatenated vector instead of once per
    # parameter leaf, which keeps the compiled train_step much smaller.
    tx = optax.flatten(optax.adamw(learning_rate=config.learning_rate))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    state = train_state_nnx.TrainStateNNX(model, optimizer)
    graphdef, pure_state = nnx.split(state)
    # Commit eagerly created leaves (e.g. optimizer moments) to the mesh so the jitted train_step sees the same input
    # shardings on every step.
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    pure_state = jax.tree.map(
        lambda x: x if isinstance(x.sharding, jax.sharding.NamedSharding) else jax.device_put(x, replicated), pure_state
    )
    state_shardings = jax.tree.map(lambda x: None, pure_state)
    params_shardings = jax.tree.map(lambda x: None, nnx.state(model, nnx.Param))
    return graphdef, pure_state, state_shardings, params_shardings, mesh

  def _jit_train_step(self, graphdef, config, state_shardings, params_shardings, state, mesh):
    """Jits the real train.py train_step; outputs keep the input state's shardings so later steps reuse one compile."""
    out_shardings = (
        jax.tree.map(lambda x: x.sharding, state),
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
    )
    return jax.jit(
        functools.partial(train.train_step, graphdef, config, state_shardings, params_shardings),
        out_shardings=out_shardings,
    )

  def test_scan_vs_unscanned_train_step_and_aux_losses(self):
    rng = np.random.default_rng(42)
    tokens = jnp.asarray(rng.integers(0, MINI_VOCAB_SIZE, size=(2, SEQ), dtype=np.int32))
    targets = jnp.roll(tokens, -1, axis=1)
    positions = jnp.broadcast_to(jnp.arange(SEQ, dtype=jnp.int32), tokens.shape)
    seg_ids = jnp.ones_like(tokens)
    batch = {
        "inputs": tokens,
        "inputs_position": positions,
        "inputs_segmentation": seg_ids,
        "targets": targets,
        "targets_position": positions,
        "targets_segmentation": seg_ids,
    }

    cfg_unscanned = self._make_config(scan_layers=False)
    # The scanned side keeps the base.yml default remat_policy="full" so train_step covers scan + remat + segment carry
    # end to end; remat recomputation is value-identical, so parity with the remat-free unscanned run must still hold.
    cfg_scanned = self._make_config(scan_layers=True, remat_policy="full")
    self.assertTrue(moe.uses_megatron_seq_aux_loss(cfg_unscanned))
    self.assertTrue(moe.uses_megatron_seq_aux_loss(cfg_scanned))

    g_un, s_un, ss_un, ps_un, mesh_un = self._build_train_state(cfg_unscanned)
    g_sc, s_sc, ss_sc, ps_sc, mesh_sc = self._build_train_state(cfg_scanned)

    with mesh_un:
      s_un_next, metrics_un = self._jit_train_step(g_un, cfg_unscanned, ss_un, ps_un, s_un, mesh_un)(s_un, batch)
    step_sc = self._jit_train_step(g_sc, cfg_scanned, ss_sc, ps_sc, s_sc, mesh_sc)
    with mesh_sc:
      s_sc_next, metrics_sc = step_sc(s_sc, batch)

    loss_un = float(metrics_un["scalar"]["learning/loss"])
    loss_sc = float(metrics_sc["scalar"]["learning/loss"])
    lb_un = float(metrics_un["scalar"]["learning/moe_lb_loss"])
    lb_sc = float(metrics_sc["scalar"]["learning/moe_lb_loss"])
    gnorm_un = float(metrics_un["scalar"]["learning/grad_norm"])
    gnorm_sc = float(metrics_sc["scalar"]["learning/grad_norm"])

    # 1. Individual loss terms must be finite and non-zero.
    self.assertTrue(np.isfinite(loss_un) and loss_un > 0.0)
    self.assertTrue(np.isfinite(lb_un) and lb_un > 0.0, f"Expected non-zero moe_lb_loss, got {lb_un}")
    self.assertTrue(np.isfinite(gnorm_un) and gnorm_un > 0.0)

    # 2. Scanned and unscanned loss, moe_lb_loss, and grad_norm must match closely.
    np.testing.assert_allclose(loss_sc, loss_un, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(lb_sc, lb_un, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gnorm_sc, gnorm_un, rtol=1e-4, atol=1e-4)

    # 3. Verify MoEBiasVar was actually updated and matches layer-by-layer between unscanned and scanned.
    m_un = nnx.merge(g_un, s_un_next).model
    m_sc = nnx.merge(g_sc, s_sc_next).model
    unscanned_biases = [
        np.asarray(getattr(m_un.decoder, f"layers_{i}").mlp.MoeBlock_0.gate.bias.value)
        for i in range(cfg_unscanned.num_decoder_layers)
    ]
    scanned_biases = []
    for k, seg in enumerate(deepseek41.build_segments(cfg_scanned)):
      block = getattr(m_sc.decoder, f"segments_{k}")
      for r in range(seg.repeats):
        for j in range(seg.block_size):
          b_val = np.asarray(getattr(block, f"layers_{j}").mlp.MoeBlock_0.gate.bias.value)
          scanned_biases.append(b_val[r])

    self.assertEqual(len(unscanned_biases), len(scanned_biases))
    for i, (b_u, b_s) in enumerate(zip(unscanned_biases, scanned_biases)):
      np.testing.assert_allclose(b_s, b_u, rtol=1e-6, atol=1e-6, err_msg=f"MoEBiasVar mismatch at layer {i}")
      orig_b = self.init_gate_biases[i]
      self.assertGreater(np.max(np.abs(b_u - orig_b)), 0.0, f"MoEBiasVar did not update at layer {i}")

    # 4. Run 2 more steps on the scanned model and verify monotonic loss reduction on the fixed batch.
    with mesh_sc:
      s_sc_2, m2 = step_sc(s_sc_next, batch)
      _, m3 = step_sc(s_sc_2, batch)
    loss_2 = float(m2["scalar"]["learning/loss"])
    loss_3 = float(m3["scalar"]["learning/loss"])
    self.assertLess(loss_2, loss_sc)
    self.assertLess(loss_3, loss_2)

  def test_deepseek41_rotary_inv_freq_fp64_to_fp32_bit_exact(self):
    """Verifies DeepSeek41RotaryEmbedding.inv_freq matches host float64->float32 rounding bit-for-bit."""

    def _ref_inv_freq_f64_to_f32(
        *,
        dim: int,
        rope_theta: float,
        rope_factor: float,
        original_seq_len: int,
        beta_fast: int,
        beta_slow: int,
    ) -> np.ndarray:
      base = float(rope_theta)
      freqs = 1.0 / (np.float64(base) ** (np.arange(0, dim, 2, dtype=np.float64) / np.float64(dim)))
      if original_seq_len > 0:

        def corrected_dim(rotations: int) -> float:
          return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / max(high - low, 1e-3), 0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / np.float64(rope_factor) * (1.0 - smooth) + freqs * smooth
      return freqs.astype(np.float32)

    configs = [
        ("mla_swa", 64, 160000.0, 40.0, 4096, 32, 1),
        ("indexer", 64, 160000.0, 16.0, 4096, 32, 1),
        ("non_yarn", 64, 160000.0, 40.0, 0, 32, 1),
        ("ds41_yarn", 64, 160000.0, 16.0, 65536, 32, 1),
    ]
    for label, dim, theta, factor, orig_seq, b_fast, b_slow in configs:
      with self.subTest(config=label):
        rot = attention_deepseek41.DeepSeek41RotaryEmbedding(
            head_dim=dim,
            partial_rotary_factor=1.0,
            rope_theta=theta,
            rope_type="yarn" if orig_seq > 0 else "default",
            rope_factor=factor,
            original_max_position_embeddings=orig_seq if orig_seq > 0 else 65536,
            beta_fast=b_fast,
            beta_slow=b_slow,
            rngs=nnx.Rngs(0),
        )
        actual = np.asarray(rot.inv_freq, dtype=np.float32)
        expected = _ref_inv_freq_f64_to_f32(
            dim=dim,
            rope_theta=theta,
            rope_factor=factor,
            original_seq_len=orig_seq,
            beta_fast=b_fast,
            beta_slow=b_slow,
        )
        self.assertEqual(actual.shape, (dim // 2,))
        actual_u32 = actual.view(np.uint32)
        expected_u32 = expected.view(np.uint32)
        self.assertTrue(
            np.array_equal(actual_u32, expected_u32),
            msg=f"{label}: uint32 mismatch actual={actual_u32.tolist()} vs expected={expected_u32.tolist()}",
        )

    # Verify bit-exact equality against float64-computed reference cast once to float32.
    ref_inv_freq = np.asarray([1.0 / (float(160000.0) ** (i / 64.0)) for i in range(0, 64, 2)], dtype=np.float64).astype(
        np.float32
    )
    rot_base = attention_deepseek41.DeepSeek41RotaryEmbedding(
        head_dim=64,
        partial_rotary_factor=1.0,
        rope_theta=160000.0,
        rope_type="default",
        rope_factor=40.0,
        beta_fast=32,
        beta_slow=1,
        rngs=nnx.Rngs(0),
    )
    actual_base = np.asarray(rot_base.inv_freq, dtype=np.float32)
    self.assertTrue(np.array_equal(actual_base.view(np.uint32), ref_inv_freq.view(np.uint32)))

    # Negative control: perturbed uint32 fails bit-exact comparison.
    perturbed_u32 = ref_inv_freq.view(np.uint32).copy()
    perturbed_u32[3] ^= 1
    self.assertFalse(np.array_equal(actual_base.view(np.uint32), perturbed_u32))

  def test_deepseek41_block_remat_stablehlo_metadata_and_gradient_parity(self):
    """Verifies deepseek4._run_deepseek4_layer_remat preserves StableHLO loop metadata and matches unscanned gradients."""
    cfg_sc = _maxtext_config(
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        sparse_matmul=False,
        capacity_factor=-1,
        q_lora_rank=64,
        o_lora_rank=64,
        scan_layers=True,
        remat_policy="custom",
        tokenizer_path=OFFLINE_TOKENIZER,
        ds41_engram_compressed_vocab_size=0,
    )
    cfg_un = _maxtext_config(
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        sparse_matmul=False,
        capacity_factor=-1,
        q_lora_rank=64,
        o_lora_rank=64,
        scan_layers=False,
        remat_policy="none",
        tokenizer_path=OFFLINE_TOKENIZER,
        ds41_engram_compressed_vocab_size=0,
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    specs = deepseek41.build_layer_specs(cfg_sc)
    blk_specs = tuple(specs[i] for i in range(2))
    with jax.set_mesh(mesh):
      remat_policy_fn = jax.checkpoint_policies.save_only_these_names("query_proj")
      blk_sc = deepseek41.DeepSeek41Block(
          config=cfg_sc,
          mesh=mesh,
          model_mode="train",
          specs=blk_specs,
          remat_policy_fn=remat_policy_fn,
          prevent_cse_in_remat=True,
          rngs=nnx.Rngs(params=0),
      )
      blk_un = deepseek41.DeepSeek41Block(
          config=cfg_un,
          mesh=mesh,
          model_mode="train",
          specs=blk_specs,
          remat_policy_fn=None,
          prevent_cse_in_remat=False,
          rngs=nnx.Rngs(params=0),
      )

    embed_shape = blk_sc.layers_1.engram.embed[...].shape
    engram_init = jax.random.normal(jax.random.PRNGKey(123), embed_shape, dtype=jnp.float32) * 0.1
    blk_sc.layers_1.engram.embed[...] = engram_init
    blk_un.layers_1.engram.embed[...] = engram_init

    gdef_sc, params_sc, other_sc = nnx.split(blk_sc, nnx.Param, ...)
    gdef_un, _, other_un = nnx.split(blk_un, nnx.Param, ...)
    params_un = jax.tree.map(lambda x: x, params_sc)

    rng = np.random.default_rng(42)
    tokens_np = rng.integers(1, 100, size=(2, 16), dtype=np.int32)
    tokens = jnp.asarray(tokens_np)
    positions = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (2, 16))
    x_np = rng.standard_normal((2, 16, cfg_sc.emb_dim)).astype(np.float32)
    x = jnp.asarray(x_np)
    c_sc = deepseek41.initial_carry(x, cfg_sc.mhc_expansion_rate)
    c_un = deepseek41.initial_carry(x, cfg_un.mhc_expansion_rate)

    def f_sc(p, o):
      m = nnx.merge(gdef_sc, p, o, copy=True)
      out, _ = m(c_sc, positions, tokens)
      loss = jnp.sum(out["h"])
      _, _, cur_other = nnx.split(m, nnx.Param, ...)
      return loss, cur_other

    def f_un(p, o):
      m = nnx.merge(gdef_un, p, o, copy=True)
      out, _ = m(c_un, positions, tokens)
      loss = jnp.sum(out["h"])
      _, _, cur_other = nnx.split(m, nnx.Param, ...)
      return loss, cur_other

    (loss_s, out_s), grad_s = jax.value_and_grad(f_sc, has_aux=True)(params_sc, other_sc)
    (loss_u, out_u), grad_u = jax.value_and_grad(f_un, has_aux=True)(params_un, other_un)

    self.assertAlmostEqual(float(loss_s), float(loss_u), delta=1e-4)

    # Check non-zero leaf gradient norms and fp32 parity.
    grad_s_leaves = dict(nnx.to_flat_state(grad_s))
    grad_u_leaves = dict(nnx.to_flat_state(grad_u))
    self.assertEqual(set(grad_s_leaves.keys()), set(grad_u_leaves.keys()))

    for path, gs in grad_s_leaves.items():
      name = "/".join(str(k) for k in path)
      gu = grad_u_leaves[path]
      norm_s = float(jnp.linalg.norm(gs))
      self.assertGreater(norm_s, 1e-7, msg=f"Gradient norm too small for {name}: {norm_s}")
      diff = jnp.abs(gs - gu)
      frob_diff = float(jnp.linalg.norm(diff))
      frob_ref = float(jnp.linalg.norm(gu))
      frob_tol = 1e-5 * max(1.0, frob_ref)
      self.assertLessEqual(frob_diff, frob_tol, msg=f"Frobenius diff {frob_diff} > tol {frob_tol} for {name}")
      atol_leaf = 1e-5 * max(1.0, float(jnp.max(jnp.abs(gu))))
      np.testing.assert_allclose(gs, gu, rtol=1e-5, atol=atol_leaf)

    # Verify sown moe_lb_loss and moe_bias_updates match between blk_sc and blk_un.
    out_s_flat = dict(nnx.to_flat_state(out_s))
    out_u_flat = dict(nnx.to_flat_state(out_u))
    for k in ["layers_0/moe_lb_loss", "layers_0/moe_bias_updates", "layers_1/moe_lb_loss", "layers_1/moe_bias_updates"]:
      found = False
      for p, v_s in out_s_flat.items():
        name = "/".join(str(x) for x in p)
        if k in name:
          found = True
          v_u = out_u_flat[p]
          np.testing.assert_allclose(v_s, v_u, rtol=1e-5, atol=1e-5)
      self.assertTrue(found, f"Intermediate {k} not found in state!")

    # StableHLO metadata assertion.
    lowered_sc = jax.jit(f_sc).lower(params_sc, other_sc).as_text()
    lowered_un = jax.jit(f_un).lower(params_un, other_un).as_text()
    self.assertIn("skip-simplify-while-loops_trip-count-one", lowered_sc)
    self.assertNotIn("skip-simplify-while-loops_trip-count-one", lowered_un)

    # Negative control: perturbing one parameter leaf must break parity.
    params_bad = jax.tree.map(lambda x: x, params_sc)
    val = getattr(params_bad, "layers_1").engram.q_weight[...]
    getattr(params_bad, "layers_1").engram.q_weight[...] = val + 0.1
    (loss_bad, _), _ = jax.value_and_grad(f_sc, has_aux=True)(params_bad, other_sc)
    bad_diff = float(jnp.abs(loss_s - loss_bad))
    self.assertGreater(bad_diff, 1e-4)

  def test_deepseek41_block_remat_honors_remat_policy_override(self):
    """Verifies DS4.1 shared remat honors `remat_policy_override`, logs offload conversion once, and keeps LoRAParam."""
    cfg = self._make_config(scan_layers=True, remat_policy="none")
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = _from_pretrained(cfg, mesh)
    tokens = jnp.ones((int(cfg.global_batch_size_to_train_on), 16), dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], tokens.shape)
    seg_ids = jnp.ones_like(tokens)

    def collect_remat_policies(jaxpr):
      policies = []
      inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
      for eqn in inner.eqns:
        if eqn.primitive.name == "remat2":
          policies.append(eqn.params.get("policy"))
        for val in eqn.params.values():
          if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
            policies.extend(collect_remat_policies(val))
      return policies

    def trace_policies():
      graphdef, state = nnx.split(model)

      def forward(state_in):
        merged = nnx.merge(graphdef, state_in, copy=True)
        logits = merged(
            tokens,
            positions,
            decoder_segment_ids=seg_ids,
            enable_dropout=False,
            model_mode=MODEL_MODE_TRAIN,
        )
        return logits, nnx.state(merged)

      with jax.set_mesh(mesh):
        closed = jax.make_jaxpr(forward)(state)
      return collect_remat_policies(closed)

    # Base config has remat_policy="none": zero checkpoint boundaries.
    self.assertEqual(trace_policies(), [])

    # Override to "full": every layer inside the scanned DS4.1 blocks gets full remat (policy is None).
    model.decoder.remat_policy_override = "full"
    full_policies = trace_policies()
    self.assertGreater(len(full_policies), 0)
    self.assertTrue(all(p is None for p in full_policies))

    # Override to "minimal_offloaded": scan-safe policy callable is propagated and logs offload conversion once.
    model.decoder.remat_policy_override = "minimal_offloaded"
    with mock.patch.object(max_logging, "log") as mock_log:
      offload_policies = trace_policies()
    self.assertEqual(len(offload_policies), len(full_policies))
    self.assertTrue(all(p is not None for p in offload_policies))
    offload_msgs = [
        c.args[0] for c in mock_log.call_args_list if c.args and "keeping offloaded residuals on device" in str(c.args[0])
    ]
    self.assertEqual(len(offload_msgs), 1)

    # Clearing `remat_policy_override = None` clears child-block overrides back to zero checkpoints.
    model.decoder.remat_policy_override = None
    self.assertEqual(trace_policies(), [])

    # Lazy LoRAParam created inside the shared length-1 scan with `carry_in_xs=True` must be preserved.
    class _LazyLoRALayer(nnx.Module):
      """Minimal layer creating a lazy LoRAParam and adding a carry key inside `__call__`."""

      def __init__(self, rngs: nnx.Rngs):
        self.w = nnx.Param(jax.random.normal(rngs.params(), (4, 4), dtype=jnp.float32))

      def __call__(self, carry: dict, scale: float = 1.0) -> dict:
        if not hasattr(self, "lora_a"):
          self.lora_a = nnx.LoRAParam(jnp.ones((4, 2), dtype=jnp.float32))
        h = (carry["h"] @ self.w[...]) * scale + jnp.sum(self.lora_a[...]) * 0.0
        return {"h": h, "added_state": h}

    probe = _LazyLoRALayer(nnx.Rngs(params=0))
    out_carry = deepseek4._run_deepseek4_layer_remat(
        probe,
        {"h": jnp.ones((2, 4), dtype=jnp.float32)},
        carry_in_xs=True,
        scale=2.0,
        config=cfg,
        policy=None,
        prevent_cse=True,
    )
    self.assertIn("added_state", out_carry)
    self.assertTrue(hasattr(probe, "lora_a"))
    self.assertIsInstance(probe.lora_a, nnx.LoRAParam)

  def test_run_deepseek4_layer_remat_carry_in_xs_disable_quant_stats_update(self):
    """Verifies disable_quant_stats_update skips scan and returns dict carry directly for carry_in_xs=True."""
    cfg = self._make_config(scan_layers=True, remat_policy="full")

    class _CarryInitLayer(nnx.Module):
      """Minimal layer returning a 3-key dict carry and creating lazy state on first call."""

      def __init__(self, rngs: nnx.Rngs):
        self.w = nnx.Param(jax.random.normal(rngs.params(), (4, 4), dtype=jnp.float32))

      def __call__(self, carry: dict, scale: float = 1.0) -> dict:
        if not hasattr(self, "lazy_stat"):
          self.lazy_stat = nnx.Variable(jnp.ones((1,), dtype=jnp.float32))
        h = (carry["h"] @ self.w[...]) * scale
        return {"h": h, "extra": carry["extra"] + 1.0, "stat_sum": jnp.sum(self.lazy_stat[...])}

    carry = {"h": jnp.ones((2, 4), dtype=jnp.float32), "extra": jnp.zeros((2, 4), dtype=jnp.float32)}
    layer = _CarryInitLayer(nnx.Rngs(params=0))
    expected_h = (carry["h"] @ layer.w[...]) * 2.0

    # Qwix initialization pass (`disable_quant_stats_update=True`): calls original layer directly without scan.
    layer.disable_quant_stats_update = True
    orig_call = _CarryInitLayer.__call__
    with (
        mock.patch.object(jax.lax, "scan", wraps=jax.lax.scan) as scan_spy,
        mock.patch.object(_CarryInitLayer, "__call__", autospec=True, side_effect=orig_call) as call_spy,
    ):
      out_direct = deepseek4._run_deepseek4_layer_remat(
          layer, carry, carry_in_xs=True, scale=2.0, config=cfg, policy=None, prevent_cse=True
      )
    self.assertEqual(scan_spy.call_count, 0)
    self.assertEqual(call_spy.call_count, 1)
    self.assertIs(call_spy.call_args.args[0], layer)
    self.assertIsInstance(out_direct, dict)
    self.assertEqual(set(out_direct.keys()), {"h", "extra", "stat_sum"})
    np.testing.assert_allclose(out_direct["h"], expected_h, rtol=1e-6)
    np.testing.assert_allclose(out_direct["extra"], jnp.ones((2, 4), dtype=jnp.float32), rtol=1e-6)
    self.assertTrue(hasattr(layer, "lazy_stat"))

    # Negative check: once `disable_quant_stats_update=False`, `carry_in_xs=True` takes the remat scan path.
    layer.disable_quant_stats_update = False
    with (
        mock.patch.object(jax.lax, "scan", wraps=jax.lax.scan) as scan_spy,
        mock.patch.object(_CarryInitLayer, "__call__", autospec=True, side_effect=orig_call) as call_spy,
    ):
      out_scan = deepseek4._run_deepseek4_layer_remat(
          layer, carry, carry_in_xs=True, scale=2.0, config=cfg, policy=None, prevent_cse=True
      )
    self.assertEqual(scan_spy.call_count, 1)
    self.assertGreater(call_spy.call_count, 0)
    self.assertFalse(any(c.args[0] is layer for c in call_spy.call_args_list))
    self.assertIsInstance(out_scan, dict)
    np.testing.assert_allclose(out_scan["h"], expected_h, rtol=1e-6)

  def test_moe_token_mask_isolates_padding_in_lb_loss_and_bias_updates(self):
    cfg = self._make_config(
        scan_layers=False,
        per_device_batch_size=2.0 / max(1, jax.device_count()),
        logical_global_batch_size_to_train_on=1,
    )
    object.__setattr__(cfg, "load_balance_loss_weight", 0.01)
    object.__setattr__(cfg, "routed_bias_update_rate", 0.01)
    gdef, base_state, ss, ps, mesh = self._build_train_state(cfg)
    step = self._jit_train_step(gdef, cfg, ss, ps, base_state, mesh)
    rng = np.random.default_rng(7)
    real_row = rng.integers(0, MINI_VOCAB_SIZE, size=(1, SEQ), dtype=np.int32)
    pos = jnp.broadcast_to(jnp.arange(SEQ, dtype=jnp.int32), (2, SEQ))
    seg = jnp.concatenate([jnp.ones((1, SEQ), dtype=jnp.int32), jnp.zeros((1, SEQ), dtype=jnp.int32)], axis=0)

    metrics_pair = []
    biases_pair = []
    for pad_val in (5, 99):
      tokens = jnp.asarray(np.concatenate([real_row, np.full((1, SEQ), pad_val, dtype=np.int32)], axis=0))
      targets = jnp.roll(tokens, -1, axis=1)
      batch = {
          "inputs": tokens,
          "inputs_position": pos,
          "inputs_segmentation": seg,
          "targets": targets,
          "targets_position": pos,
          "targets_segmentation": seg,
      }
      state_copy = jax.tree.map(lambda x: x, base_state)
      with mesh:
        next_state, metrics = step(state_copy, batch)
      metrics_pair.append(float(metrics["scalar"]["learning/moe_lb_loss"]))
      model_next = nnx.merge(gdef, next_state).model
      biases_pair.append(
          [
              np.asarray(getattr(model_next.decoder, f"layers_{i}").mlp.MoeBlock_0.gate.bias.value)
              for i in range(cfg.num_decoder_layers)
          ]
      )

    self.assertGreater(metrics_pair[0], 0.0)
    np.testing.assert_allclose(metrics_pair[0], metrics_pair[1], rtol=0.0, atol=0.0)
    for b0, b1 in zip(biases_pair[0], biases_pair[1]):
      np.testing.assert_allclose(b0, b1, rtol=0.0, atol=0.0)


if __name__ == "__main__":
  unittest.main()
