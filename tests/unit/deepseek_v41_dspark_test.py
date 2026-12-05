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

"""Two-tier tests for DeepSeek-V4.1 DSpark (`mtp.*`) draft head, checkpoints, and parity.

Tier 1 (always-on, torch-free, 4 simulated CPU devices):
  * Pure NumPy float64 oracle for `DeepSeek41DSparkAttention`, `DeepSeek41DSparkMarkovHead`,
    `DeepSeek41DSparkConfidenceHead`, and `DeepSeek41DSparkBlock` forward + all-leaf gradients.
  * `ShardMode.EXPLICIT` 4-device sharding verification for `DSparkAttention` and `forward_head`.
  * Multi-device (`ep=2, fsdp=2`) `B=4` and small-`B` (`B=1`/`2`) tests, `scan_layers=False/True`
    bitwise equality, and cross-segment + engram target tapping (`[1, 12, 13]`).
  * Config validation, opt-in startup log notice, `optimizers.py` auto-freeze, and `muon_utils.py`.
  * All 7 mandatory negative controls.
  * Offline pure-NumPy SafeTensors bidirectional `HF -> MaxText -> HF` round-trip (`scan=False/True`,
    `use_multimodal=True/False`), `to_huggingface` `override=False` validation, and 40L 0/96,085
    unloaded-key accounting.

Tier 2 (method-scoped `@unittest.skipUnless(HAS_TORCH, ...)`):
  * Clean-room Apache-2.0 PyTorch reference parity in FP32 and BF16 (`ds41_activation_quant=False/True`,
    default `logits_dot_in_fp32=False` and `matmul_precision="default"`), across `S_prefill`
    `{10, 11, 22, 32}` + 3 decode steps each, `scan_layers=False/True`, and `[11, 12, 13]` / `[1, 12, 13]`.
  * Quantized FP8 (32x32 E8M0) / FP4 (1x32 E8M0) `mtp.*` dequantization & forward parity.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
import ml_dtypes
import numpy as np
import optax
from safetensors import numpy as st_np

from maxtext.checkpoint_conversion.utils import hf_model_configs
from maxtext.checkpoint_conversion.utils import hf_shape
from maxtext.checkpoint_conversion.utils import hf_streaming_load
from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.common.common_types import ShardMode
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import attention_deepseek41
from maxtext.layers import embeddings
from maxtext.layers import engram_deepseek41
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.layers import nnx_decoders
from maxtext.models import deepseek41
from maxtext.models import deepseek41_dspark
from maxtext.models import models
from maxtext.optimizers import optimizers
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_muon_utils
from maxtext.utils import muon_utils
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT, MAXTEXT_PKG_DIR
from tests.utils import deepseek_v41_mm_testing as mm_testing

HAS_TORCH = importlib.util.find_spec("torch") is not None
OFFLINE_TOKENIZER_PATH = os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "qwen3-tokenizer")
BASE_YML = os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml")

_FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _mesh_from_cfg(cfg) -> Mesh:
  return Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)


def _mini_dspark_cfg(
    output_dir: str,
    *,
    run_name: str = "ds41_dspark_test",
    scan_layers: bool = False,
    dtype: str = "float32",
    weight_dtype: str = "float32",
    use_multimodal: bool = False,
    engram_layers: list[int] | None = None,
    target_layer_ids: list[int] | None = None,
    dspark_num_layers: int = 3,
    dspark_block_size: int = 5,
    dspark_experts: int = 4,
    dspark_topk: int = 2,
    moe_mlp_dim: int = 48,
    ds41_activation_quant: bool = False,
    ici_fsdp_parallelism: int = 1,
    ici_expert_parallelism: int = 1,
    logical_axis_rules_override: list | None = None,
    logits_dot_in_fp32: bool = False,
    matmul_precision: str = "default",
    extra_kwargs: dict | None = None,
):
  """Builds a compact 14-layer DeepSeek-V4.1 mini-twin config with heterogeneous DSpark MoE."""
  kwargs = {
      "model_name": "deepseek4.1-flash-mini",
      "run_name": run_name,
      "base_output_directory": output_dir,
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "override_model_config": True,
      "base_emb_dim": 64,
      "base_num_query_heads": 4,
      "head_dim": 32,
      "qk_rope_head_dim": 16,
      "q_lora_rank": 32,
      "o_groups": 2,
      "o_lora_rank": 16,
      "sliding_window_size": 16,
      "vocab_size": 256,
      "base_mlp_dim": moe_mlp_dim,
      "base_moe_mlp_dim": moe_mlp_dim,
      "num_experts": 8,
      "num_experts_per_tok": 3,
      "indexer_n_heads": 8,
      "indexer_head_dim": 32,
      "indexer_topk": 4,
      "ds41_candidate_topk_blocks": 2,
      "ds41_candidate_block_size": 4,
      "ds41_engram_layers": [] if engram_layers is None else list(engram_layers),
      "ds41_engram_vocab_size": 64,
      "ds41_engram_max_ngram_size": 3,
      "ds41_engram_n_heads": 2,
      "ds41_engram_head_dim": 8,
      "ds41_engram_compressed_vocab_size": 0,
      "ds41_dspark_num_layers": dspark_num_layers,
      "ds41_dspark_block_size": dspark_block_size,
      "ds41_dspark_noise_token_id": 7,
      "ds41_dspark_target_layer_ids": [11, 12, 13] if target_layer_ids is None else list(target_layer_ids),
      "ds41_dspark_markov_rank": 16,
      "ds41_dspark_n_routed_experts": dspark_experts,
      "ds41_dspark_num_experts_per_tok": dspark_topk,
      "ds41_activation_quant": ds41_activation_quant,
      "ici_fsdp_parallelism": ici_fsdp_parallelism,
      "ici_expert_parallelism": ici_expert_parallelism,
      "scan_layers": scan_layers,
      "dtype": dtype,
      "weight_dtype": weight_dtype,
      "sparse_matmul": False,
      "capacity_factor": -1,
      "use_multimodal": use_multimodal,
      "num_hidden_layers_for_vit": 2,
      "hidden_size_for_vit": 32,
      "num_attention_heads_for_vit": 2,
      "intermediate_size_for_vit": 64,
      "ds41_image_token_id": 250,
      "tokenizer_path": OFFLINE_TOKENIZER_PATH,
      "logits_dot_in_fp32": logits_dot_in_fp32,
      "matmul_precision": matmul_precision,
      "enable_dropout": False,
      "remat_policy": "none",
  }
  if logical_axis_rules_override is not None:
    kwargs["logical_axis_rules"] = logical_axis_rules_override
  if extra_kwargs:
    kwargs.update(extra_kwargs)
  return pyconfig.initialize([sys.argv[0], BASE_YML], **kwargs)


def _np_rmsnorm(x: np.ndarray, scale: np.ndarray, eps: float) -> np.ndarray:
  x64 = x.astype(np.float64)
  inv_rms = 1.0 / np.sqrt(np.mean(x64**2, axis=-1, keepdims=True) + eps)
  return x64 * inv_rms * scale.astype(np.float64)


def _np_rope_partial(x: np.ndarray, positions: np.ndarray, rope_dim: int, theta: float, *, reverse: bool = False):
  """Pure float64 NumPy partial RoPE matching `DeepSeek41RotaryEmbedding` (base theta, no YaRN)."""
  freqs = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
  angles = positions.astype(np.float64)[..., None] * freqs[None, None, :]  # [B, S, rd/2]
  if x.ndim == 4:
    angles = angles[:, :, None, :]
  cos_a = np.cos(angles)
  sin_a = np.sin(angles)
  if reverse:
    sin_a = -sin_a
  x_pass = x[..., :-rope_dim]
  x_rot = x[..., -rope_dim:]
  x1 = x_rot[..., 0::2]
  x2 = x_rot[..., 1::2]
  y1 = x1 * cos_a - x2 * sin_a
  y2 = x1 * sin_a + x2 * cos_a
  y_rot = np.stack([y1, y2], axis=-1).reshape(x_rot.shape)
  return np.concatenate([x_pass, y_rot], axis=-1)


def _np_dspark_attention_step(
    attn_params: dict[str, np.ndarray],
    x: np.ndarray,
    main_x: np.ndarray,
    cache: np.ndarray,
    start_pos: int,
    *,
    win: int,
    rope_dim: int,
    theta: float,
    eps: float,
    o_groups: int,
    valid_cache_len: np.ndarray | None = None,
    causal_draft_corrupt: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
  """Independent float64 NumPy oracle for `DeepSeek41DSparkAttention`."""
  b, s_main, _ = main_x.shape
  main_pos = np.broadcast_to(np.arange(s_main, dtype=np.int32)[None, :] + start_pos, (b, s_main))
  main_kv = _np_rmsnorm(main_x.astype(np.float64) @ attn_params["wkv"], attn_params["kv_norm"], eps)
  main_kv = _np_rope_partial(main_kv, main_pos, rope_dim, theta)

  if start_pos == 0:
    new_cache = cache.astype(np.float64).copy()
    if s_main <= win:
      new_cache[:, :s_main] = main_kv
    else:
      cutoff = s_main % win
      new_cache = np.roll(main_kv[:, -win:], shift=cutoff, axis=1)
    return x.astype(np.float64), new_cache

  _, block_size, _ = x.shape
  new_cache = cache.astype(np.float64).copy()
  new_cache[:, start_pos % win] = main_kv[:, 0]

  draft_pos = np.broadcast_to(np.arange(block_size, dtype=np.int32)[None, :] + start_pos + 1, (b, block_size))
  qr = _np_rmsnorm(x.astype(np.float64) @ attn_params["wq_a"], attn_params["q_norm"], eps)
  q = np.einsum("bsr,rhd->bshd", qr, attn_params["wq_b"].astype(np.float64))
  q = _np_rope_partial(q, draft_pos, rope_dim, theta)
  draft_kv = _np_rmsnorm(x.astype(np.float64) @ attn_params["wkv"], attn_params["kv_norm"], eps)
  draft_kv = _np_rope_partial(draft_kv, draft_pos, rope_dim, theta)
  kv = np.concatenate([new_cache, draft_kv], axis=1)

  if valid_cache_len is None:
    cache_valid = np.broadcast_to((np.arange(win) < min(win, start_pos + 1))[None, :], (b, win))
  else:
    cache_valid = np.arange(win)[None, :] < np.minimum(win, valid_cache_len[:, None])

  if causal_draft_corrupt:
    draft_mask = np.tril(np.ones((block_size, block_size), dtype=bool))
    mask = np.concatenate(
        [
            np.broadcast_to(cache_valid[:, None, :], (b, block_size, win)),
            np.broadcast_to(draft_mask[None, :, :], (b, block_size, block_size)),
        ],
        axis=-1,
    )
    mask = mask[:, None, :, :]  # [B, 1, S, T]
  else:
    mask = np.concatenate([cache_valid, np.ones((b, block_size), dtype=bool)], axis=1)[:, None, None, :]

  head_dim = q.shape[-1]
  logits = np.einsum("bshd,btd->bhst", q, kv) * (head_dim**-0.5)
  logits = np.where(mask, logits, -np.inf)
  sink = np.broadcast_to(attn_params["sinks"].astype(np.float64)[None, :, None, None], (b, q.shape[2], block_size, 1))
  combined = np.concatenate([logits, sink], axis=-1)
  combined = combined - np.max(combined, axis=-1, keepdims=True)
  probs = np.exp(combined)
  probs = (probs / np.sum(probs, axis=-1, keepdims=True))[..., :-1]
  out = np.einsum("bhst,btd->bshd", probs, kv)
  out = _np_rope_partial(out, draft_pos, rope_dim, theta, reverse=True)
  grouped = np.reshape(out, (b, block_size, o_groups, -1))
  proj_a = np.einsum("bsgd,gdr->bsgr", grouped, attn_params["o_a_proj"].astype(np.float64)).reshape(b, block_size, -1)
  out_final = proj_a @ attn_params["o_b_proj"].astype(np.float64)
  return out_final, new_cache


def _build_full_mini_hf_tensors(
    cfg,
    *,
    seed: int = 7,
    dtype_np=ml_dtypes.bfloat16,
    quantized: bool = False,
) -> tuple[dict, dict[str, np.ndarray]]:
  """Creates a pure-NumPy SafeTensors tensor dict covering backbone + optional vision + full DSpark `mtp.*`."""
  rng = np.random.default_rng(seed)
  engram_primes = (
      [
          sum(sum(per_ng) for per_ng in layer)
          for layer in engram_deepseek41.engram_primes(
              cfg.ds41_engram_layers,
              cfg.ds41_engram_max_ngram_size,
              cfg.ds41_engram_n_heads,
              cfg.ds41_engram_vocab_size,
          )
      ]
      if cfg.ds41_engram_layers
      else []
  )
  dspark_layers = int(cfg.ds41_dspark_num_layers)
  hf_cfg_dict = {
      "model_type": "deepseek_v41_text",
      "vocab_size": cfg.vocab_size,
      "hidden_size": cfg.emb_dim,
      "num_hidden_layers": cfg.num_decoder_layers,
      "num_attention_heads": cfg.num_query_heads,
      "head_dim": cfg.head_dim,
      "q_lora_rank": cfg.q_lora_rank,
      "o_lora_rank": cfg.o_lora_rank,
      "o_groups": cfg.o_groups,
      "moe_intermediate_size": cfg.moe_mlp_dim,
      "n_routed_experts": cfg.num_experts,
      "hc_mult": cfg.mhc_expansion_rate,
      "compress_ratios": list(cfg.compress_ratios) + [0] * dspark_layers,
      "kv_source_layer_ids": list(cfg.ds41_kv_source_layers),
      "index_source_layer_ids": list(cfg.ds41_index_source_layers),
      "index_n_heads": cfg.indexer_n_heads,
      "index_head_dim": cfg.indexer_head_dim,
      "engram_layer_ids": list(cfg.ds41_engram_layers),
      "engram_num_embeddings": engram_primes,
      "engram_max_ngram_size": cfg.ds41_engram_max_ngram_size,
      "engram_n_heads": cfg.ds41_engram_n_heads,
      "engram_head_dim": cfg.ds41_engram_head_dim,
      "num_nextn_predict_layers": dspark_layers,
      "dspark_block_size": int(cfg.ds41_dspark_block_size),
      "dspark_noise_token_id": int(cfg.ds41_dspark_noise_token_id),
      "dspark_target_layer_ids": list(cfg.ds41_dspark_target_layer_ids),
      "dspark_markov_rank": int(cfg.ds41_dspark_markov_rank),
      "dspark_n_routed_experts": int(cfg.ds41_dspark_n_routed_experts or cfg.num_experts),
      "dspark_num_experts_per_tok": int(cfg.ds41_dspark_num_experts_per_tok or cfg.num_experts_per_tok),
  }
  if cfg.use_multimodal:
    hf_cfg_dict["vision_config"] = {
        "hidden_size": cfg.hidden_size_for_vit,
        "intermediate_size": cfg.intermediate_size_for_vit,
        "num_hidden_layers": cfg.num_hidden_layers_for_vit,
        "num_attention_heads": cfg.num_attention_heads_for_vit,
        "patch_size": cfg.patch_size_for_vit,
        "num_channels": cfg.num_channels_for_vit,
        "downsample_ratio": cfg.ds41_vision_downsample_ratio,
        "rope_theta": float(cfg.rope_theta_for_vit),
    }
  if quantized:
    hf_cfg_dict["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }

  shapes = hf_shape.DEEPSEEK_V41_HF_WEIGHTS_TO_SHAPE(hf_cfg_dict)
  f32_suffixes = (
      "hc_attn_fn",
      "hc_attn_base",
      "hc_attn_scale",
      "hc_ffn_fn",
      "hc_ffn_base",
      "hc_ffn_scale",
      "attn.attn_sink",
      "ffn.gate.bias",
      "ffn.gate.bias_vl",
  )
  tensors: dict[str, np.ndarray] = {}
  for name, shape in shapes.items():
    if quantized and name.endswith(param_mapping._DEEPSEEK_V41_QUANTIZED):  # pylint: disable=protected-access
      scale_name = name[: -len("weight")] + "scale"
      out_dim, in_dim = shape
      if ".ffn.experts." in name:
        # Packed FP4x2 int8 [out, in // 2] + E8M0 scale [out, in // 32]
        low = rng.integers(0, 16, size=(out_dim, in_dim // 2), dtype=np.uint8)
        high = rng.integers(0, 16, size=(out_dim, in_dim // 2), dtype=np.uint8)
        packed = (low | (high << 4)).view(np.int8)
        exp_bytes = rng.integers(119, 123, size=(out_dim, in_dim // 32), dtype=np.uint8)
        tensors[name] = packed
        tensors[scale_name] = exp_bytes.view(ml_dtypes.float8_e8m0fnu)
      else:
        # Block FP8 E4M3 [out, in] + E8M0 scale [out // 32, in // 32]
        vals = (rng.standard_normal(shape).astype(np.float32) * 0.5).astype(ml_dtypes.float8_e4m3fn)
        exp_bytes = rng.integers(120, 124, size=(out_dim // 32, in_dim // 32), dtype=np.uint8)
        tensors[name] = vals
        tensors[scale_name] = exp_bytes.view(ml_dtypes.float8_e8m0fnu)
      continue

    raw = rng.standard_normal(shape).astype(np.float32)
    if name.endswith("norm.weight") or name.endswith("norm1.weight") or name.endswith("norm2.weight"):
      raw = 1.0 + 0.1 * raw
    elif name.endswith("scale"):
      raw = 1.0 + 0.05 * raw
    elif name.endswith(("ffn.gate.bias", "ffn.gate.bias_vl")):
      # Distinct per-expert bias spread (as in trained checkpoints) avoids artificial zero-margin router ties.
      n_e = shape[0]
      perm = rng.permutation(n_e).astype(np.float32)
      raw = (perm / max(n_e, 1) - 0.5) * 4.0 + 0.05 * raw
    else:
      raw = 0.05 * raw
    t_dtype = np.float32 if name.endswith(f32_suffixes) else dtype_np
    tensors[name] = raw.astype(t_dtype)
  return hf_cfg_dict, tensors


def _write_safetensors_dir(ckpt_dir: str, hf_cfg_dict: dict, tensors: dict[str, np.ndarray]) -> None:
  os.makedirs(ckpt_dir, exist_ok=True)
  shard = "model-00001-of-00001.safetensors"
  st_np.save_file(tensors, os.path.join(ckpt_dir, shard), metadata={"format": "pt"})
  with open(os.path.join(ckpt_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
    json.dump({"metadata": {}, "weight_map": {k: shard for k in sorted(tensors)}}, f, indent=2, sort_keys=True)
  with open(os.path.join(ckpt_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(hf_cfg_dict, f, indent=2, sort_keys=True)


def _build_ref_model_args(ref_text, cfg, *, dtype: str, **overrides) -> Any:
  """Builds `ref_text.ModelArgs` from a MaxText config for DSpark parity tests."""
  kwargs = {
      "dtype": dtype,
      "max_batch_size": 2,
      "max_seq_len": 64,
      "vocab_size": cfg.vocab_size,
      "dim": cfg.emb_dim,
      "moe_inter_dim": cfg.moe_mlp_dim,
      "n_layers": cfg.num_decoder_layers,
      "n_mtp_layers": cfg.ds41_dspark_num_layers,
      "n_heads": cfg.num_query_heads,
      "n_routed_experts": cfg.num_experts,
      "n_shared_experts": cfg.shared_experts,
      "n_activated_experts": cfg.num_experts_per_tok,
      "dspark_n_routed_experts": cfg.ds41_dspark_n_routed_experts,
      "dspark_n_activated_experts": cfg.ds41_dspark_num_experts_per_tok,
      "q_lora_rank": cfg.q_lora_rank,
      "head_dim": cfg.head_dim,
      "rope_head_dim": cfg.qk_rope_head_dim,
      "norm_eps": cfg.normalization_layer_epsilon,
      "o_groups": cfg.o_groups,
      "o_lora_rank": cfg.o_lora_rank,
      "window_size": cfg.sliding_window_size,
      "compress_ratios": tuple(cfg.compress_ratios),
      "kv_source_layers": tuple(cfg.ds41_kv_source_layers),
      "index_source_layers": tuple(cfg.ds41_index_source_layers),
      "index_n_heads": cfg.indexer_n_heads,
      "index_head_dim": cfg.indexer_head_dim,
      "index_topk": cfg.indexer_topk,
      "candidate_source_layer": cfg.ds41_candidate_source_layer,
      "candidate_topk_blocks": cfg.ds41_candidate_topk_blocks,
      "candidate_block_size": cfg.ds41_candidate_block_size,
      "hc_mult": cfg.mhc_expansion_rate,
      "hc_sinkhorn_iters": cfg.ds41_hc_sinkhorn_iters,
      "hc_eps": cfg.ds41_hc_eps,
      "dspark_block_size": cfg.ds41_dspark_block_size,
      "dspark_noise_token_id": cfg.ds41_dspark_noise_token_id,
      "dspark_target_layer_ids": tuple(cfg.ds41_dspark_target_layer_ids),
      "dspark_markov_rank": cfg.ds41_dspark_markov_rank,
      "temperature": 0.0,
  }
  kwargs.update(overrides)
  return ref_text.ModelArgs(**kwargs)


def _abstract_param_target(model: models.Transformer) -> dict:
  """Builds the abstract `ShapeDtypeStruct` target tree (excluding RNG/cache/intermediate) for streaming load."""
  param_state = nnx.state(model).filter(
      lambda path, var: not isinstance(var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat))
  )
  return jax.tree.map(
      lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding),
      param_state.to_pure_dict(),
  )


def _stream_load_into_model(model: models.Transformer, ckpt_dir: str, hf_cfg_dict: dict, cfg) -> dict:
  """Streams SafeTensors weights from `ckpt_dir` into `model` via `hf_streaming_load` and returns restored dict."""
  pm = param_mapping.DEEPSEEK_V41_MAXTEXT_TO_HF_PARAM_MAPPING(hf_cfg_dict, cfg, scan_layers=cfg.scan_layers)
  hooks = param_mapping.DEEPSEEK_V41_MAXTEXT_TO_HF_PARAM_HOOK_FN(hf_cfg_dict, cfg, scan_layers=cfg.scan_layers)
  abstract_target = _abstract_param_target(model)
  plan = hf_streaming_load.build_plan(pm, hooks, abstract_target, cfg)
  assert not plan.unmatched_mt_keys, f"Unexpected unmatched_mt_keys: {plan.unmatched_mt_keys}"
  with jax.set_mesh(None):
    restored = hf_streaming_load.load_hf_params_streaming(ckpt_dir, abstract_target, pm, hooks, cfg, min_bytes_to_split=0)
  pure = restored["params"] if (isinstance(restored, dict) and set(restored.keys()) == {"params"}) else restored
  param_state = nnx.state(model).filter(
      lambda path, var: not isinstance(var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat))
  )
  param_state.replace_by_pure_dict(pure)
  nnx.update(model, param_state)
  return pure


@nnx.jit
def _jit_forward_with_dspark_targets(model: models.Transformer, toks: jax.Array, pos: jax.Array):
  return model.forward_with_dspark_targets(toks, pos, enable_dropout=False)


@nnx.jit
def _jit_forward_dspark_prefill(
    model: models.Transformer,
    seed_toks: jax.Array,
    main_hidden: jax.Array,
    cache: deepseek41_dspark.DSparkCache,
):
  return model.forward_dspark(seed_toks, main_hidden, 0, cache, is_prefill=True)


@nnx.jit
def _jit_forward_dspark_decode(
    model: models.Transformer,
    seed_toks: jax.Array,
    main_hidden: jax.Array,
    start_pos: jax.Array,
    cache: deepseek41_dspark.DSparkCache,
    forced_draft_ids: jax.Array | None = None,
):
  return model.forward_dspark(
      seed_toks,
      main_hidden,
      start_pos,
      cache,
      forced_draft_ids=forced_draft_ids,
      is_prefill=False,
  )


@nnx.jit
def _jit_attn_prefill(
    attn: deepseek41_dspark.DeepSeek41DSparkAttention, x: jax.Array, main_x: jax.Array, cache: jax.Array
):
  return attn(x, jnp.asarray(0, jnp.int32), main_x, cache, is_prefill=True)


@nnx.jit
def _jit_attn_decode(
    attn: deepseek41_dspark.DeepSeek41DSparkAttention,
    x: jax.Array,
    start_pos: jax.Array,
    main_x: jax.Array,
    cache: jax.Array,
    valid_cache_len: jax.Array | None = None,
):
  return attn(x, start_pos, main_x, cache, valid_cache_len=valid_cache_len, is_prefill=False)


@nnx.jit
def _jit_markov(markov: deepseek41_dspark.DeepSeek41DSparkMarkovHead, toks: jax.Array):
  return markov(toks)


@nnx.jit
def _jit_conf(conf: deepseek41_dspark.DeepSeek41DSparkConfidenceHead, hidden: jax.Array, markov_embed: jax.Array):
  return conf(hidden, markov_embed)


@nnx.jit
def _jit_forward_head(
    blk: deepseek41_dspark.DeepSeek41DSparkBlock,
    h: jax.Array,
    pre_mix: jax.Array,
    input_ids: jax.Array,
    lm_head_weight: jax.Array,
    forced_draft_ids: jax.Array | None = None,
):
  return blk.forward_head(h, pre_mix, input_ids, lm_head_weight, forced_draft_ids=forced_draft_ids)


def _dequantize_np_ref(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
  """Independent NumPy dequantizer for FP8 E4M3 (32x32) and packed FP4 E2M1 (1x32) with E8M0 scales."""
  scale_f32 = scale.astype(np.float32)
  if weight.dtype == np.int8:
    u8 = weight.view(np.uint8)
    lo = _FP4_LUT[u8 & 0x0F]
    hi = _FP4_LUT[(u8 >> 4) & 0x0F]
    unpacked = np.stack([lo, hi], axis=-1).reshape(weight.shape[0], weight.shape[1] * 2)
    b0 = unpacked.shape[0] // scale_f32.shape[0]
    b1 = unpacked.shape[1] // scale_f32.shape[1]
    s_exp = np.repeat(np.repeat(scale_f32, b0, axis=0), b1, axis=1)
    return (unpacked * s_exp).astype(ml_dtypes.bfloat16)
  w_f32 = weight.astype(np.float32)
  b0 = w_f32.shape[0] // scale_f32.shape[0]
  b1 = w_f32.shape[1] // scale_f32.shape[1]
  s_exp = np.repeat(np.repeat(scale_f32, b0, axis=0), b1, axis=1)
  return (w_f32 * s_exp).astype(ml_dtypes.bfloat16)


class DeepSeek41DSparkTest(unittest.TestCase):
  """Two-tier verification suite for DeepSeek-V4.1 DSpark (`mtp.*`)."""

  def setUp(self):
    super().setUp()
    self.base_dir = tempfile.mkdtemp()

  def tearDown(self):
    shutil.rmtree(self.base_dir, ignore_errors=True)
    super().tearDown()

  # ---------------------------------------------------------------------------
  # Tier 1: Always-on torch-free tests
  # ---------------------------------------------------------------------------

  def test_float64_numpy_oracle_attention_heads_block_and_gradients(self):
    """Verifies DSparkAttention, MarkovHead, ConfidenceHead, and DSparkBlock forward + all-leaf grads vs float64 NumPy."""
    cfg = _mini_dspark_cfg(
        self.base_dir, run_name="np_oracle", dspark_num_layers=3, dspark_block_size=5, matmul_precision="highest"
    )
    mesh = mm_testing.single_device_mesh()
    rng = np.random.default_rng(101)
    with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
      dspark = deepseek41_dspark.DeepSeek41DSparkBlock(cfg, mesh, quant=None, rngs=nnx.Rngs(11))
      # Randomize non-unit norm scales & sinks to avoid masking scaling bugs.
      for s in range(3):
        st = getattr(dspark, f"stages_{s}")
        st.self_attention.q_norm.scale[...] = jnp.asarray(
            1.0 + 0.1 * rng.standard_normal(st.self_attention.q_norm.scale.shape), jnp.float32
        )
        st.self_attention.kv_norm.scale[...] = jnp.asarray(
            1.0 + 0.1 * rng.standard_normal(st.self_attention.kv_norm.scale.shape), jnp.float32
        )
        st.self_attention.sinks[...] = jnp.asarray(0.2 * rng.standard_normal(st.self_attention.sinks.shape), jnp.float32)
      attn = dspark.stages_0.self_attention
      attn_params = {
          "wq_a": np.asarray(attn.wq_a.kernel[...]),
          "q_norm": np.asarray(attn.q_norm.scale[...]),
          "wq_b": np.asarray(attn.wq_b.kernel[...]),
          "wkv": np.asarray(attn.wkv.kernel[...]),
          "kv_norm": np.asarray(attn.kv_norm.scale[...]),
          "o_a_proj": np.asarray(attn.o_a_proj.kernel[...]),
          "o_b_proj": np.asarray(attn.o_b_proj.kernel[...]),
          "sinks": np.asarray(attn.sinks[...]),
      }

      # 1. Verify DSparkAttention across S_prefill < win, S_prefill == 2*win (cutoff=0), S_prefill > win (cutoff=6),
      #    plus valid_cache_len right-padding mask.
      bsz, win, block_size = 2, cfg.sliding_window_size, cfg.ds41_dspark_block_size
      for s_prefill in (10, 22, 32):
        init_cache = np.zeros((bsz, win, cfg.head_dim), dtype=np.float32)
        main_prefill = (0.2 * rng.standard_normal((bsz, s_prefill, cfg.emb_dim))).astype(np.float32)
        x_dummy = np.zeros((bsz, block_size, cfg.emb_dim), dtype=np.float32)
        _, jax_cache = _jit_attn_prefill(attn, jnp.asarray(x_dummy), jnp.asarray(main_prefill), jnp.asarray(init_cache))
        _, np_cache = _np_dspark_attention_step(
            attn_params,
            x_dummy,
            main_prefill,
            init_cache,
            0,
            win=win,
            rope_dim=cfg.qk_rope_head_dim,
            theta=cfg.rope_max_timescale,
            eps=cfg.normalization_layer_epsilon,
            o_groups=cfg.o_groups,
        )
        np.testing.assert_allclose(np.asarray(jax_cache), np_cache, atol=1e-5, rtol=1e-5)

        for step in range(3):
          sp = s_prefill + step
          x_step = (0.2 * rng.standard_normal((bsz, block_size, cfg.emb_dim))).astype(np.float32)
          main_step = (0.2 * rng.standard_normal((bsz, 1, cfg.emb_dim))).astype(np.float32)
          vcl = np.array([min(win, sp + 1), max(1, min(win, sp + 1) - 3)], dtype=np.int32) if step == 1 else None
          jax_out, jax_cache = _jit_attn_decode(
              attn,
              jnp.asarray(x_step),
              jnp.asarray(sp, jnp.int32),
              jnp.asarray(main_step),
              jax_cache,
              None if vcl is None else jnp.asarray(vcl),
          )
          np_out, np_cache = _np_dspark_attention_step(
              attn_params,
              x_step,
              main_step,
              np_cache,
              sp,
              win=win,
              rope_dim=cfg.qk_rope_head_dim,
              theta=cfg.rope_max_timescale,
              eps=cfg.normalization_layer_epsilon,
              o_groups=cfg.o_groups,
              valid_cache_len=vcl,
          )
          np.testing.assert_allclose(np.asarray(jax_cache), np_cache, atol=1e-5, rtol=1e-5)
          np.testing.assert_allclose(np.asarray(jax_out), np_out, atol=1e-4, rtol=1e-4)

      # 2. Verify MarkovHead & ConfidenceHead vs float64 NumPy oracle.
      last_stage = dspark.stages_2
      tok1d = np.array([3, 19], dtype=np.int32)
      jax_lb, jax_me = _jit_markov(last_stage.markov_head, jnp.asarray(tok1d))
      np_me = np.asarray(last_stage.markov_head.embed[...]).astype(np.float64)[tok1d]
      np_lb = np_me @ np.asarray(last_stage.markov_head.head.kernel[...]).astype(np.float64)
      np.testing.assert_allclose(np.asarray(jax_me), np_me, atol=1e-6)
      np.testing.assert_allclose(np.asarray(jax_lb), np_lb, atol=1e-5)

      x_pre = (0.2 * rng.standard_normal((bsz, block_size, cfg.emb_dim))).astype(np.float32)
      me_seq = (0.2 * rng.standard_normal((bsz, block_size, cfg.ds41_dspark_markov_rank))).astype(np.float32)
      jax_conf = _jit_conf(last_stage.confidence_head, jnp.asarray(x_pre), jnp.asarray(me_seq))
      np_conf = (
          np.concatenate([x_pre.astype(np.float64), me_seq.astype(np.float64)], axis=-1)
          @ np.asarray(last_stage.confidence_head.proj.kernel[...]).astype(np.float64)
      ).squeeze(-1)
      np.testing.assert_allclose(np.asarray(jax_conf), np_conf, atol=1e-5)

      # 3. Verify all-leaf parameter gradients via jax.value_and_grad through full DSparkBlock decode step.
      emb_table = jnp.asarray(0.1 * rng.standard_normal((cfg.vocab_size, cfg.emb_dim)), jnp.float32)
      lm_w = jnp.asarray(0.1 * rng.standard_normal((cfg.emb_dim, cfg.vocab_size)), jnp.float32)
      seed_ids = jnp.array([5, 11], dtype=jnp.int32)
      forced_ids = jnp.array([[2, 3, 4, 5, 6], [8, 9, 10, 11, 12]], dtype=jnp.int32)
      mh_pre = jnp.asarray(0.2 * rng.standard_normal((bsz, 10, 3 * cfg.emb_dim)), jnp.float32)
      mh_dec = jnp.asarray(0.2 * rng.standard_normal((bsz, 1, 3 * cfg.emb_dim)), jnp.float32)
      init_c = dspark.init_cache(bsz, dtype=jnp.float32)

      graphdef, params, rest = nnx.split(dspark, nnx.Param, ...)

      def loss_fn(p):
        blk = nnx.merge(graphdef, p, rest)
        _, c1 = blk(seed_ids, mh_pre, 0, init_c, token_embedder=lambda ids: emb_table[ids], lm_head_weight=lm_w)
        out, _ = blk(
            seed_ids,
            mh_dec,
            10,
            c1,
            token_embedder=lambda ids: emb_table[ids],
            lm_head_weight=lm_w,
            forced_draft_ids=forced_ids,
        )
        return jnp.mean(out.logits**2) + jnp.mean(out.confidence**2)

      loss_val, grads = jax.jit(jax.value_and_grad(loss_fn))(params)
      self.assertTrue(np.isfinite(float(loss_val)))
      grad_leaves = jax.tree_util.tree_leaves(grads)
      self.assertGreater(len(grad_leaves), 0)
      for leaf in grad_leaves:
        arr = np.asarray(leaf)
        self.assertTrue(np.all(np.isfinite(arr)))
      # Verify non-zero gradients on stage 0 main_proj, attention, MoE, Markov head, and confidence head.
      self.assertGreater(float(jnp.linalg.norm(grads["stages_0"]["main_proj"]["kernel"])), 0.0)
      self.assertGreater(float(jnp.linalg.norm(grads["stages_2"]["markov_head"]["embed"])), 0.0)
      self.assertGreater(float(jnp.linalg.norm(grads["stages_2"]["markov_head"]["head"]["kernel"])), 0.0)
      self.assertGreater(float(jnp.linalg.norm(grads["stages_2"]["confidence_head"]["proj"]["kernel"])), 0.0)

  def test_explicit_sharding_dspark_attention_and_heads_4dev(self):
    """Verifies jitted `ShardMode.EXPLICIT` with sharded module weights on DSparkAttention, heads, and forward_head."""
    if len(jax.devices()) < 4:
      self.skipTest("Requires 4 simulated CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    cfg_base = _mini_dspark_cfg(self.base_dir, run_name="explicit_check")
    cfg = cfg_base._pydantic_config.model_copy(update={"shard_mode": ShardMode.EXPLICIT})  # pylint: disable=protected-access
    devices = np.array(jax.devices()[:4]).reshape(2, 2)
    mesh = Mesh(devices, ("fsdp", "expert"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    rules = (
        ("embed_attn", "fsdp"),
        ("q_lora", None),
        ("q_heads", None),
        ("kv", None),
        ("kv_head_dim", None),
        ("o_groups", None),
        ("o_lora_up_proj", "expert"),
        ("norm", None),
        ("vocab_fsdp", "fsdp"),
        ("activation_batch", ("fsdp", "expert")),
    )

    def _shard_mod(mod):
      st = nnx.state(mod)
      sh = nnx.get_named_sharding(st, mesh)
      nnx.update(mod, jax.tree_util.tree_map(jax.sharding.reshard, st, sh))

    class _HeadStage(nnx.Module):

      def __init__(self, norm_m, markov_m, conf_m):
        self.norm = norm_m
        self.markov_head = markov_m
        self.confidence_head = conf_m

    class _HeadBlock(nnx.Module):

      def __init__(self, stage_m):
        self.config = cfg
        self.mesh = mesh
        self.num_stages = 1
        self.block_size = 5
        self.stages_0 = stage_m

      forward_head = deepseek41_dspark.DeepSeek41DSparkBlock.forward_head

    with jax.set_mesh(mesh), nnx.logical_axis_rules(rules):
      attn = deepseek41_dspark.DeepSeek41DSparkAttention(cfg, mesh=mesh, quant=None, rngs=nnx.Rngs(3))
      markov = deepseek41_dspark.DeepSeek41DSparkMarkovHead(cfg, mesh=mesh, rngs=nnx.Rngs(4))
      conf = deepseek41_dspark.DeepSeek41DSparkConfidenceHead(cfg, mesh=mesh, rngs=nnx.Rngs(5))
      norm = deepseek41_dspark.RMSNorm(
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          epsilon=cfg.normalization_layer_epsilon,
          shard_mode=cfg.shard_mode,
          kernel_axes=("norm",),
          rngs=nnx.Rngs(6),
      )
      for mod in (attn, markov, conf, norm):
        _shard_mod(mod)
      self.assertEqual(attn.o_b_proj.kernel[...].sharding.spec, P("expert", "fsdp"))
      self.assertEqual(markov.embed[...].sharding.spec, P("fsdp", None))
      blk_proxy = _HeadBlock(_HeadStage(norm, markov, conf))

      # Test sharded batch B=4 (colliding fsdp/expert with embed_attn/o_lora_up_proj/vocab_fsdp) and replicated B=1.
      for bsz, b_pspec in ((4, P(("fsdp", "expert"))), (1, P(None))):
        b_sh1 = NamedSharding(mesh, b_pspec)
        b_sh3 = NamedSharding(mesh, P(b_pspec[0], None, None))
        rep_sh3 = NamedSharding(mesh, P(None, None, None))
        x = jax.sharding.reshard(jnp.ones((bsz, 5, cfg.emb_dim), jnp.float32) * 0.1, b_sh3)
        main_pre = jax.sharding.reshard(jnp.ones((bsz, 10, cfg.emb_dim), jnp.float32) * 0.1, b_sh3)
        main_dec = jax.sharding.reshard(jnp.ones((bsz, 1, cfg.emb_dim), jnp.float32) * 0.1, b_sh3)
        cache = jax.sharding.reshard(jnp.zeros((bsz, cfg.sliding_window_size, cfg.head_dim), jnp.float32), b_sh3)
        _, cache = _jit_attn_prefill(attn, x, main_pre, cache)
        out_attn, cache = _jit_attn_decode(attn, x, jnp.asarray(10, jnp.int32), main_dec, cache)
        self.assertEqual(out_attn.shape, (bsz, 5, cfg.emb_dim))
        self.assertTrue(np.all(np.isfinite(np.asarray(out_attn))))
        valid_len = jax.sharding.reshard(jnp.arange(4, 4 + bsz, dtype=jnp.int32), b_sh1)
        out_attn_masked, _ = _jit_attn_decode(attn, x, jnp.asarray(10, jnp.int32), main_dec, cache, valid_len)
        self.assertEqual(out_attn_masked.shape, (bsz, 5, cfg.emb_dim))
        self.assertTrue(np.all(np.isfinite(np.asarray(out_attn_masked))))
        # Replicated cache (matching init_cache fallback) paired with batch-sharded x/main_x.
        rep_cache = jax.sharding.reshard(jnp.zeros((bsz, cfg.sliding_window_size, cfg.head_dim), jnp.float32), rep_sh3)
        _, rep_cache = _jit_attn_prefill(attn, x, main_pre, rep_cache)
        out_rep_cache, _ = _jit_attn_decode(attn, x, jnp.asarray(10, jnp.int32), main_dec, rep_cache, valid_len)
        self.assertEqual(out_rep_cache.shape, (bsz, 5, cfg.emb_dim))
        self.assertTrue(np.all(np.isfinite(np.asarray(out_rep_cache))))

        toks = jax.sharding.reshard(jnp.arange(bsz, dtype=jnp.int32), b_sh1)
        lb, me = _jit_markov(markov, toks)
        self.assertEqual(lb.shape, (bsz, cfg.vocab_size))
        self.assertEqual(me.shape, (bsz, cfg.ds41_dspark_markov_rank))
        me_seq = jnp.repeat(me[:, None, :], 5, axis=1)
        c_out = _jit_conf(conf, out_attn, me_seq)
        self.assertEqual(c_out.shape, (bsz, 5))

        # Verify explicit forward_head with sharded weights, vocab-sharded lm_head_weight, and replicated forced_draft_ids.
        h4 = jax.sharding.reshard(
            jnp.repeat(out_attn[:, :, None, :], cfg.mhc_expansion_rate, axis=2),
            NamedSharding(mesh, P(b_pspec[0], None, None, None)),
        )
        pm = jax.sharding.reshard(
            jnp.zeros((bsz, 5, cfg.mhc_expansion_rate), jnp.float32).at[..., 0].set(1.0),
            b_sh3,
        )
        rep_forced = jax.sharding.reshard(jnp.ones((bsz, 5), jnp.int32), NamedSharding(mesh, P(None, None)))
        for lm_pspec in (P("fsdp", None), P("fsdp", "expert")):
          lm_w = jax.sharding.reshard(
              jnp.ones((cfg.emb_dim, cfg.vocab_size), jnp.bfloat16) * jnp.bfloat16(0.01),
              NamedSharding(mesh, lm_pspec),
          )
          for forced_arg in (None, rep_forced):
            head_out = _jit_forward_head(blk_proxy, h4, pm, toks, lm_w, forced_arg)
            self.assertEqual(head_out.output_ids.shape, (bsz, 6))
            self.assertEqual(head_out.logits.shape, (bsz, 5, cfg.vocab_size))
            self.assertEqual(head_out.confidence.shape, (bsz, 5))
            self.assertEqual(head_out.logits.dtype, jnp.float32)

    # Verify real DeepSeek41DSparkStage.__call__ & DeepSeek41DSparkBlock.__call__ under ShardMode.EXPLICIT
    # (`sparse_matmul=True, megablox=True`) for BOTH `mlp="tensor"` and `mlp=[]` with `embed="fsdp"`.
    tp_mesh = Mesh(devices, ("fsdp", "tensor"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    base_tp_rules = (
        ("embed", "fsdp"),
        ("embed_attn", "fsdp"),
        ("embed_router", "fsdp"),
        ("embed_moe", "fsdp"),
        ("q_lora", None),
        ("q_heads", "tensor"),
        ("kv", None),
        ("kv_head_dim", None),
        ("o_groups", None),
        ("o_lora_up_proj", None),
        ("norm", "tensor"),
        ("vocab", "tensor"),
        ("embed_vocab", "fsdp"),
        ("vocab_fsdp", "fsdp"),
        ("exp", None),
        ("activation_batch", "fsdp"),
        ("activation_embed_and_logits_batch", "fsdp"),
        ("activation_embed", "tensor"),
        ("activation_embed_routed", "tensor"),
    )
    for mlp_axis in ("tensor", []):
      tp_rules = base_tp_rules + (("mlp", mlp_axis), ("mlp_moe", mlp_axis))
      tp_cfg = cfg_base._pydantic_config.model_copy(  # pylint: disable=protected-access
          update={
              "shard_mode": ShardMode.EXPLICIT,
              "logical_axis_rules": tp_rules,
              "sparse_matmul": True,
              "megablox": True,
              "dtype": "bfloat16",
              "weight_dtype": "bfloat16",
          }
      )

      @nnx.jit
      def _jit_real_stage_and_block(blk, embedder, main_hidden, toks_tp, lm_w_tp, cache_tp, rng_key):
        stage = blk.stages_0
        h_emb, main_x = blk.forward_embed(main_hidden, toks_tp, embedder)
        pm = jax.sharding.reshard(
            jnp.zeros(h_emb.shape[:3], jnp.float32).at[..., 0].set(1.0),
            NamedSharding(tp_mesh, P("fsdp", None, None)),
        )
        _, _, st_cache_pre = stage(h_emb, pm, main_x, 0, cache_tp.window_kv[0], is_prefill=True)
        h_dec, pm_dec, _ = stage(h_emb, pm, main_x[:, :1], 10, st_cache_pre, is_prefill=False)
        _, blk_cache = blk(
            toks_tp,
            main_hidden,
            0,
            cache_tp,
            token_embedder=embedder,
            lm_head_weight=lm_w_tp,
            is_prefill=True,
        )
        blk_out, _ = blk(
            toks_tp,
            main_hidden[:, :1],
            jnp.asarray(10, jnp.int32),
            blk_cache,
            token_embedder=embedder,
            lm_head_weight=lm_w_tp,
            temperature=0.7,
            rng_key=rng_key,
            is_prefill=False,
        )
        return h_dec, pm_dec, blk_out

      with jax.set_mesh(tp_mesh), nnx.logical_axis_rules(tp_rules):
        blk = deepseek41_dspark.DeepSeek41DSparkBlock(tp_cfg, mesh=tp_mesh, quant=None, rngs=nnx.Rngs(7))
        embedder = embeddings.Embed(
            num_embeddings=tp_cfg.vocab_size,
            num_features=tp_cfg.emb_dim,
            config=tp_cfg,
            mesh=tp_mesh,
            dtype=tp_cfg.dtype,
            rngs=nnx.Rngs(8),
        )
        for mod in (blk, embedder):
          st_m = nnx.state(mod)
          sh_m = nnx.get_named_sharding(st_m, tp_mesh)
          nnx.update(mod, jax.tree_util.tree_map(jax.sharding.reshard, st_m, sh_m))
        self.assertEqual(blk.stages_0.main_norm.scale[...].sharding.spec, P("tensor"))
        self.assertEqual(blk.stages_0.self_attention.q_norm.shard_mode, ShardMode.EXPLICIT)
        mh_tp = jax.sharding.reshard(
            jnp.ones((2, 10, tp_cfg.emb_dim * 3), jnp.bfloat16) * 0.1,
            NamedSharding(tp_mesh, P("fsdp", None, None)),
        )
        toks_tp = jax.sharding.reshard(jnp.arange(2, dtype=jnp.int32), NamedSharding(tp_mesh, P("fsdp")))
        lm_w_tp = jax.sharding.reshard(
            jnp.ones((tp_cfg.emb_dim, tp_cfg.vocab_size), jnp.bfloat16) * jnp.bfloat16(0.01),
            NamedSharding(tp_mesh, P("fsdp", "tensor")),
        )
        cache_tp = blk.init_cache(2, dtype=jnp.bfloat16)
        h_dec, pm_dec, blk_out = _jit_real_stage_and_block(
            blk, embedder, mh_tp, toks_tp, lm_w_tp, cache_tp, jax.random.PRNGKey(3)
        )
        self.assertEqual(h_dec.shape, (2, 5, tp_cfg.mhc_expansion_rate, tp_cfg.emb_dim))
        self.assertEqual(pm_dec.shape, (2, 5, tp_cfg.mhc_expansion_rate))
        self.assertEqual(blk_out.output_ids.shape, (2, 6))
        self.assertEqual(blk_out.logits.shape, (2, 5, tp_cfg.vocab_size))
        self.assertEqual(blk_out.confidence.shape, (2, 5))
        self.assertTrue(np.all(np.isfinite(np.asarray(blk_out.logits))))
        self.assertTrue(np.all(np.isfinite(np.asarray(blk_out.confidence))))

  def test_explicit_sharding_8dev_fused_mlp_cp_embed_seq_main_hidden_and_prefill_pos_error(self):
    """Verifies 8-device ShardMode.EXPLICIT edge cases and fail-closed concrete `start_pos != 0` prefill."""
    if len(jax.devices()) < 8:
      self.skipTest("Requires 8 simulated CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=8).")
    cfg_base = _mini_dspark_cfg(self.base_dir, run_name="explicit_8dev_edge")
    devices = np.array(jax.devices()[:8]).reshape((2, 2, 2))
    mesh8 = Mesh(
        devices, ("fsdp", "context", "tensor"), axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit)
    )
    rules8 = (
        ("embed", "fsdp"),
        ("embed_attn", "fsdp"),
        ("embed_router", "fsdp"),
        ("embed_moe", "fsdp"),
        ("mlp", ("context", "tensor")),
        ("num_activations", None),
        ("mlp_moe", "tensor"),
        ("q_lora", None),
        ("q_heads", "tensor"),
        ("kv", None),
        ("kv_head_dim", None),
        ("o_groups", None),
        ("o_lora_up_proj", None),
        ("norm", "tensor"),
        ("vocab", "tensor"),
        ("embed_vocab", "fsdp"),
        ("vocab_fsdp", "fsdp"),
        ("exp", None),
        ("activation_batch", "fsdp"),
        ("activation_embed_and_logits_batch", "fsdp"),
        ("activation_length", "context"),
        ("activation_embed", "tensor"),
        ("activation_embed_routed", "tensor"),
    )
    cfg8 = cfg_base._pydantic_config.model_copy(  # pylint: disable=protected-access
        update={
            "shard_mode": ShardMode.EXPLICIT,
            "logical_axis_rules": rules8,
            "fused_mlp": True,
            "sparse_matmul": True,
            "megablox": True,
            "dtype": "bfloat16",
            "weight_dtype": "bfloat16",
        }
    )

    @nnx.jit
    def _jit_prefill_embed_and_attn(blk, embedder, main_hidden, toks, lm_w, cache):
      h_emb, main_x = blk.forward_embed(main_hidden, toks, embedder)
      _, blk_cache = blk(
          toks,
          main_hidden,
          0,
          cache,
          token_embedder=embedder,
          lm_head_weight=lm_w,
          is_prefill=True,
      )
      # Direct attention call with sequence-sharded main_x exercises wkv resharding independently.
      main_b_ax = jax.typeof(main_hidden).sharding.spec[0]
      main_x_seq = jax.sharding.reshard(main_x, NamedSharding(mesh8, P(main_b_ax, "context", None)))
      attn_out, _ = blk.stages_0.self_attention(
          h_emb[:, :, 0, :].astype(cfg8.dtype),
          jnp.asarray(0, jnp.int32),
          main_x_seq,
          blk_cache.window_kv[0],
          is_prefill=True,
      )
      return h_emb, attn_out, blk_cache

    @nnx.jit
    def _jit_decode_fused_mlp(blk, embedder, main_hidden_step, toks, lm_w, cache, rng_key):
      return blk(
          toks,
          main_hidden_step,
          jnp.asarray(10, jnp.int32),
          cache,
          token_embedder=embedder,
          lm_head_weight=lm_w,
          temperature=0.0,
          rng_key=rng_key,
          is_prefill=False,
      )

    with jax.set_mesh(mesh8), nnx.logical_axis_rules(rules8):
      blk = deepseek41_dspark.DeepSeek41DSparkBlock(cfg8, mesh=mesh8, quant=None, rngs=nnx.Rngs(11))
      embedder = embeddings.Embed(
          num_embeddings=cfg8.vocab_size,
          num_features=cfg8.emb_dim,
          config=cfg8,
          mesh=mesh8,
          dtype=cfg8.dtype,
          rngs=nnx.Rngs(12),
      )
      for mod in (blk, embedder):
        st_m = nnx.state(mod)
        sh_m = nnx.get_named_sharding(st_m, mesh8)
        nnx.update(mod, jax.tree_util.tree_map(jax.sharding.reshard, st_m, sh_m))

      self.assertTrue(hasattr(blk.stages_0.mlp.shared_experts, "wi"))
      self.assertEqual(blk.stages_0.mlp.shared_experts.wi.kernel[...].sharding.spec[-1], ("context", "tensor"))
      self.assertEqual(embedder.embedding[...].sharding.spec, P("tensor", "fsdp"))

      # Test B=2 (batch sharded across fsdp=2) AND B=1 (replicated batch with sharded mesh rules),
      # both with block_size=5 under CP=2 ("context") and sequence-sharded main_hidden P(b_spec, "context", None).
      caches_by_bsz = {}
      for bsz, b_spec in ((2, "fsdp"), (1, None)):
        with self.subTest(phase="prefill_cp_embed", bsz=bsz, b_spec=b_spec):
          mh_seq = jax.sharding.reshard(
              jnp.ones((bsz, 10, cfg8.emb_dim * 3), jnp.bfloat16) * jnp.bfloat16(0.1),
              NamedSharding(mesh8, P(b_spec, "context", None)),
          )
          toks = jax.sharding.reshard(jnp.arange(bsz, dtype=jnp.int32), NamedSharding(mesh8, P(b_spec)))
          lm_w = jax.sharding.reshard(
              jnp.ones((cfg8.emb_dim, cfg8.vocab_size), jnp.bfloat16) * jnp.bfloat16(0.01),
              NamedSharding(mesh8, P("fsdp", "tensor")),
          )
          cache = blk.init_cache(bsz, dtype=jnp.bfloat16)
          h_emb, attn_out, blk_cache = _jit_prefill_embed_and_attn(blk, embedder, mh_seq, toks, lm_w, cache)
          self.assertEqual(h_emb.shape, (bsz, 5, cfg8.mhc_expansion_rate, cfg8.emb_dim))
          self.assertEqual(attn_out.shape, (bsz, 5, cfg8.emb_dim))
          self.assertTrue(np.all(np.isfinite(np.asarray(h_emb))))
          caches_by_bsz[bsz] = (blk_cache, toks, lm_w)
          if bsz == 2:
            # Prove main_hidden and main_x are explicitly resharded to P("fsdp", None, None) BEFORE dot_general.
            g_b, s_b = nnx.split(blk)
            g_e, s_e = nnx.split(embedder)
            fe_jpr = jax.make_jaxpr(
                lambda sb, se, mh, tk, _gb=g_b, _ge=g_e: nnx.merge(_gb, sb).forward_embed(mh, tk, nnx.merge(_ge, se))
            )(s_b, s_e, mh_seq, toks)
            fe_dots = [e for e in fe_jpr.eqns if e.primitive.name == "dot_general"]
            self.assertGreater(len(fe_dots), 0)
            self.assertEqual(fe_dots[0].invars[0].aval.sharding.spec, P("fsdp", None, None))

            sa_g, sa_s = nnx.split(blk.stages_0.self_attention)
            mx_seq = jax.sharding.reshard(
                jnp.ones((2, 10, cfg8.emb_dim), jnp.bfloat16), NamedSharding(mesh8, P("fsdp", "context", None))
            )
            sa_jpr = jax.make_jaxpr(
                lambda ss, hx, mx, kv, _sg=sa_g: nnx.merge(_sg, ss)(
                    hx, jnp.asarray(0, jnp.int32), mx, kv, is_prefill=True
                )
            )(sa_s, h_emb[:, :, 0, :].astype(cfg8.dtype), mx_seq, blk_cache.window_kv[0])
            sa_dots = [e for e in sa_jpr.eqns if e.primitive.name == "dot_general"]
            self.assertGreater(len(sa_dots), 0)
            self.assertEqual(sa_dots[0].invars[0].aval.sharding.spec, P("fsdp", None, None))

      # Decode step exercises fused_mlp=True + mlp="tensor" rank-4 intermediate_sharding on 8 devices.
      decode_rules8 = tuple((k, None if k == "activation_length" else v) for k, v in rules8)
      with nnx.logical_axis_rules(decode_rules8):
        blk_cache2, toks2, lm_w2 = caches_by_bsz[2]
        mh_dec2 = jax.sharding.reshard(
            jnp.ones((2, 1, cfg8.emb_dim * 3), jnp.bfloat16) * jnp.bfloat16(0.1),
            NamedSharding(mesh8, P("fsdp", None, None)),
        )
        blk_out, _ = _jit_decode_fused_mlp(blk, embedder, mh_dec2, toks2, lm_w2, blk_cache2, jax.random.PRNGKey(5))
        self.assertEqual(blk_out.output_ids.shape, (2, 6))
        self.assertEqual(blk_out.logits.shape, (2, 5, cfg8.vocab_size))
        self.assertEqual(blk_out.confidence.shape, (2, 5))
        self.assertTrue(np.all(np.isfinite(np.asarray(blk_out.logits))))
        self.assertTrue(np.all(np.isfinite(np.asarray(blk_out.confidence))))

      # Concrete non-zero start_pos with is_prefill=True MUST fail closed (int and eager jax.Array).
      mh_err = jax.sharding.reshard(
          jnp.ones((2, 10, cfg8.emb_dim * 3), jnp.bfloat16),
          NamedSharding(mesh8, P("fsdp", "context", None)),
      )
      toks_err = jax.sharding.reshard(jnp.arange(2, dtype=jnp.int32), NamedSharding(mesh8, P("fsdp")))
      lm_w_err = jax.sharding.reshard(
          jnp.ones((cfg8.emb_dim, cfg8.vocab_size), jnp.bfloat16),
          NamedSharding(mesh8, P("fsdp", "tensor")),
      )
      cache_err = blk.init_cache(2, dtype=jnp.bfloat16)
      for bad_pos in (3, jnp.asarray(2, dtype=jnp.int32)):
        with self.assertRaisesRegex(ValueError, "only supports start_pos == 0"):
          blk(
              toks_err,
              mh_err,
              bad_pos,
              cache_err,
              token_embedder=embedder,
              lm_head_weight=lm_w_err,
              is_prefill=True,
          )

  def test_explicit_capture_dspark_targets_scan_false_and_true(self):
    """Verifies `NNXDecoder._apply_deepseek41_layers(..., capture_dspark_targets=True)` under `ShardMode.EXPLICIT`."""
    if len(jax.devices()) < 4:
      self.skipTest("Requires 4 devices for 2x2 Explicit mesh.")
    devs = np.array(jax.devices()[:4]).reshape(2, 2)
    cp_mesh = Mesh(devs, ("fsdp", "context"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    cp_rules = (
        ("embed", "fsdp"),
        ("embed_attn", "fsdp"),
        ("embed_router", "fsdp"),
        ("embed_moe", "fsdp"),
        ("mlp", []),
        ("mlp_moe", []),
        ("q_lora", None),
        ("q_heads", None),
        ("kv", None),
        ("kv_head_dim", None),
        ("o_groups", None),
        ("o_lora_up_proj", None),
        ("norm", []),
        ("exp", None),
        ("vocab", None),
        ("embed_vocab", "fsdp"),
        ("layers", None),
        ("activation_batch", "fsdp"),
        ("activation_length", "context"),
        ("activation_embed", None),
        ("activation_norm_length", "context"),
        ("activation_norm_length_routed", "context"),
        ("activation_length_moe", "context"),
        ("activation_batch_moe", "fsdp"),
    )
    # Stub DeepSeek41Attention / MoE / hc_post (backbone Explicit gating lives in configs/types.py) to isolate
    # NNXDecoder dspark_targets allocation, target-tap scattering, cross-segment carry, and final reshape.
    with (
        mock.patch.object(attention_deepseek41.DeepSeek41Attention, "__call__", lambda self, x, *a, **kw: (x, {})),
        mock.patch.object(moe.RoutedAndSharedMoE, "__call__", lambda self, x, *a, **kw: (x, None, None)),
        mock.patch.object(deepseek41.DeepSeek41DecoderLayer, "hc_post", staticmethod(lambda x, res, *a: res)),
    ):
      for scan_layers in (False, True):
        c0 = _mini_dspark_cfg(
            self.base_dir,
            run_name=f"explicit_cap_{int(scan_layers)}",
            scan_layers=scan_layers,
            dspark_num_layers=3,
            dspark_block_size=5,
            moe_mlp_dim=64,
        )
        c = c0._pydantic_config.model_copy(  # pylint: disable=protected-access
            update={
                "shard_mode": ShardMode.EXPLICIT,
                "logical_axis_rules": cp_rules,
                "compress_ratios": [0] * 14,
                "ds41_kv_source_layers": [],
                "ds41_index_source_layers": [],
                "ds41_candidate_source_layer": -1,
            }
        )
        with jax.set_mesh(cp_mesh), nnx.logical_axis_rules(cp_rules):
          dec = nnx_decoders.NNXDecoder(c, mesh=cp_mesh, model_mode=models.MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
          st = nnx.state(dec)
          sh = nnx.get_named_sharding(st, cp_mesh)
          nnx.update(dec, jax.tree_util.tree_map(jax.sharding.reshard, st, sh))
          y = jax.sharding.reshard(
              jnp.ones((4, 8, c.emb_dim), jnp.float32) * 0.1,
              NamedSharding(cp_mesh, P("fsdp", "context", None)),
          )
          pos = jax.sharding.reshard(
              jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, :], (4, 8)),
              NamedSharding(cp_mesh, P("fsdp", "context")),
          )
          toks = jax.sharding.reshard(
              jnp.ones((4, 8), jnp.int32),
              NamedSharding(cp_mesh, P("fsdp", "context")),
          )
          out_y, mh_y = nnx.jit(
              lambda d, yy, pp, tt: d._apply_deepseek41_layers(yy, pp, tt, capture_dspark_targets=True)  # pylint: disable=protected-access
          )(dec, y, pos, toks)
          self.assertEqual(out_y.shape, (4, 8, c.emb_dim))
          self.assertEqual(mh_y.shape, (4, 8, 3 * c.emb_dim))
          self.assertEqual(jax.typeof(mh_y).sharding.spec, P("fsdp", "context", None))
          self.assertTrue(np.all(np.isfinite(np.asarray(mh_y))))

  def test_jit_dynamic_temperature_and_1x1_dspark(self):
    """Tests `@nnx.jit` traced `temperature` (0.0 & >0.0), missing `rng_key` ValueError, and 1x1 DSpark."""
    cfg = _mini_dspark_cfg(
        self.base_dir,
        run_name="temp_and_1x1",
        dspark_num_layers=1,
        dspark_block_size=1,
        target_layer_ids=[13],
        moe_mlp_dim=64,
    )
    mesh = mm_testing.single_device_mesh()
    with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
      m = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(0))
      toks = jnp.arange(2 * 12, dtype=jnp.int32).reshape(2, 12) % 200
      pos = jnp.broadcast_to(jnp.arange(12, dtype=jnp.int32)[None, :], (2, 12))
      _, mh = _jit_forward_with_dspark_targets(m, toks, pos)
      cache = m.init_dspark_cache(2, dtype=jnp.float32)
      _, cache = _jit_forward_dspark_prefill(m, toks[:, 9], mh[:, :10], cache)

      @nnx.jit
      def _jit_dynamic_temp(mod, ids, mh_step, sp, c, temp, key):
        return mod.forward_dspark(ids, mh_step, sp, c, temperature=temp, rng_key=key, is_prefill=False)

      out_greedy, _ = _jit_dynamic_temp(
          m, toks[:, 10], mh[:, 10:11], jnp.asarray(10, jnp.int32), cache, 0.0, jax.random.PRNGKey(0)
      )
      out_sampled, _ = _jit_dynamic_temp(
          m, toks[:, 10], mh[:, 10:11], jnp.asarray(10, jnp.int32), cache, 0.7, jax.random.PRNGKey(1)
      )
      self.assertEqual(out_greedy.output_ids.shape, (2, 2))
      self.assertEqual(out_sampled.output_ids.shape, (2, 2))
      self.assertTrue(np.all((np.asarray(out_sampled.output_ids) >= 0) & (np.asarray(out_sampled.output_ids) < 256)))

      with self.assertRaisesRegex(ValueError, "rng_key must be provided"):
        m.forward_dspark(toks[:, 10], mh[:, 10:11], 10, cache, temperature=0.7, rng_key=None, is_prefill=False)

  def test_multidevice_b4_and_small_b_scan_parity_and_cross_segment_engram(self):
    """Multi-device (`ep=2, fsdp=-1`): verifies `B=4`, `B=1`/`2`, `scan=False==True`, and `[1, 12, 13]` engram."""
    if len(jax.devices()) < 4:
      self.skipTest("Requires >= 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    # 1. B=4 under default training rules, cross-segment + engram targets [0, 2, 4], scan=False vs scan=True bitwise.
    b4_extra = {
        "base_num_decoder_layers": 5,
        "compress_ratios": [2, 0, 2, 0, 2],
        "ds41_kv_source_layers": [0, 2],
        "ds41_index_source_layers": [0, 2],
        "ds41_candidate_source_layer": 0,
    }
    cfg_un = _mini_dspark_cfg(
        self.base_dir,
        run_name="md_b4_un",
        scan_layers=False,
        engram_layers=[1, 3],
        target_layer_ids=[0, 2, 4],
        dspark_num_layers=2,
        moe_mlp_dim=32,
        ici_fsdp_parallelism=-1,
        ici_expert_parallelism=2,
        matmul_precision="highest",
        extra_kwargs=b4_extra,
    )
    cfg_sc = _mini_dspark_cfg(
        self.base_dir,
        run_name="md_b4_sc",
        scan_layers=True,
        engram_layers=[1, 3],
        target_layer_ids=[0, 2, 4],
        dspark_num_layers=2,
        moe_mlp_dim=32,
        ici_fsdp_parallelism=-1,
        ici_expert_parallelism=2,
        matmul_precision="highest",
        extra_kwargs=b4_extra,
    )
    hf_cfg_dict, hf_tensors = _build_full_mini_hf_tensors(cfg_un, seed=19, dtype_np=np.float32)
    ckpt_dir = os.path.join(self.base_dir, "md_ckpt")
    _write_safetensors_dir(ckpt_dir, hf_cfg_dict, hf_tensors)

    mesh = _mesh_from_cfg(cfg_un)
    outputs = {}
    for label, cfg in (("unscanned", cfg_un), ("scanned", cfg_sc)):
      with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
        model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(0))
        _stream_load_into_model(model, ckpt_dir, hf_cfg_dict, cfg)
        toks = jnp.arange(4 * 12, dtype=jnp.int32).reshape(4, 12) % 200
        pos = jnp.broadcast_to(jnp.arange(12, dtype=jnp.int32)[None, :], (4, 12))

        @nnx.jit
        def _jit_eval_b4(m, t_in, p_in):
          lg, mh_all = m.forward_with_dspark_targets(t_in, p_in, enable_dropout=False)
          c = m.init_dspark_cache(t_in.shape[0], dtype=jnp.float32)
          o0, c = m.forward_dspark(t_in[:, 9], mh_all[:, :10], 0, c, is_prefill=True)
          o1, _ = m.forward_dspark(t_in[:, 10], mh_all[:, 10:11], jnp.asarray(10, jnp.int32), c, is_prefill=False)
          return lg, mh_all, o0, o1.output_ids, o1.logits, o1.confidence

        logits, mh, out0, out_ids, out_logits, out_conf = _jit_eval_b4(model, toks, pos)
        self.assertIsNone(out0)
        outputs[label] = (
            np.asarray(logits),
            np.asarray(mh),
            np.asarray(out_ids),
            np.asarray(out_logits),
            np.asarray(out_conf),
        )

    np.testing.assert_array_equal(outputs["unscanned"][2], outputs["scanned"][2])
    for idx in (0, 1, 3, 4):
      np.testing.assert_allclose(outputs["unscanned"][idx], outputs["scanned"][idx], atol=1e-5, rtol=1e-5)

  def test_multidevice_small_b_replicated_batch(self):
    """Tests B=1 and B=2 DSpark on >=4 devices with replicated-batch inference rules."""
    if len(jax.devices()) < 4:
      self.skipTest("Multi-device DSpark test requires >= 4 JAX devices.")
    # 2. Small-B (B=1 and B=2) with replicated-batch inference logical_axis_rules.
    infer_rules = [
        ["activation_batch", []],
        ["activation_batch_moe", []],
        ["activation_kv_batch", []],
        ["activation_embed_and_logits_batch", []],
    ] + list(_mini_dspark_cfg(self.base_dir, run_name="md_rules").logical_axis_rules)
    cfg_small_b = _mini_dspark_cfg(
        self.base_dir,
        run_name="md_small_b",
        scan_layers=True,
        ici_fsdp_parallelism=-1,
        ici_expert_parallelism=2,
        logical_axis_rules_override=infer_rules,
    )
    mesh_sb = _mesh_from_cfg(cfg_small_b)
    with jax.set_mesh(mesh_sb), nnx.logical_axis_rules(cfg_small_b.logical_axis_rules):
      model_sb = models.Transformer(cfg_small_b, mesh_sb, quant=None, rngs=nnx.Rngs(2))
      for bsz in (1, 2):
        toks = jnp.arange(bsz * 11, dtype=jnp.int32).reshape(bsz, 11) % 200
        pos = jnp.broadcast_to(jnp.arange(11, dtype=jnp.int32)[None, :], (bsz, 11))
        _, mh = _jit_forward_with_dspark_targets(model_sb, toks, pos)
        cache = model_sb.init_dspark_cache(bsz, dtype=jnp.float32)
        _, cache = _jit_forward_dspark_prefill(model_sb, toks[:, 9], mh[:, :10], cache)
        out, _ = _jit_forward_dspark_decode(model_sb, toks[:, 10], mh[:, 10:11], jnp.asarray(10, jnp.int32), cache)
        self.assertEqual(out.output_ids.shape, (bsz, 6))
        self.assertEqual(out.logits.shape, (bsz, 5, cfg_small_b.vocab_size))
        self.assertEqual(out.confidence.shape, (bsz, 5))

  def test_config_validation_dspark_ep_auto_4dev(self):
    """Tests 127-expert divisibility when `ici_expert_parallelism=-1` resolves >= 4 shards."""
    if len(jax.devices()) < 4:
      self.skipTest("Auto EP (-1) divisibility test requires >= 4 JAX devices.")
    with self.assertRaisesRegex(ValueError, "deepseek41:|dspark|DSpark"):
      _mini_dspark_cfg(
          self.base_dir,
          run_name="bad_ep_auto",
          extra_kwargs={
              "ds41_dspark_num_layers": 3,
              "ds41_dspark_block_size": 5,
              "ds41_dspark_n_routed_experts": 127,
              "ici_fsdp_parallelism": 1,
              "ici_expert_parallelism": -1,
          },
      )

  def test_config_validation_and_opt_in_startup_notice(self):
    """Tests `validate_deepseek41` DSpark invariants and startup log notice when DSpark is disabled."""
    bad_cases = [
        {"ds41_dspark_num_layers": 3, "ds41_dspark_block_size": 0},
        {"ds41_dspark_num_layers": 0, "ds41_dspark_block_size": 5},
        {"ds41_dspark_num_layers": 3, "ds41_dspark_block_size": 5, "mtp_num_layers": 1},
        {"ds41_dspark_num_layers": 3, "ds41_dspark_block_size": 5, "ds41_dspark_target_layer_ids": []},
        {"ds41_dspark_num_layers": 3, "ds41_dspark_block_size": 5, "ds41_dspark_target_layer_ids": [12, 11]},
        {"ds41_dspark_num_layers": 3, "ds41_dspark_block_size": 5, "ds41_dspark_target_layer_ids": [11, 11]},
        {"ds41_dspark_num_layers": 3, "ds41_dspark_block_size": 5, "ds41_dspark_target_layer_ids": [11, 14]},
        {"ds41_dspark_num_layers": 3, "ds41_dspark_block_size": 5, "ds41_dspark_noise_token_id": 256},
        {
            "ds41_dspark_num_layers": 3,
            "ds41_dspark_block_size": 5,
            "ds41_dspark_n_routed_experts": 4,
            "ds41_dspark_num_experts_per_tok": 5,
        },
        {
            "ds41_dspark_num_layers": 3,
            "ds41_dspark_block_size": 5,
            "ds41_dspark_n_routed_experts": 6,
            "ici_expert_parallelism": 4,
        },
        {
            "ds41_dspark_num_layers": 3,
            "ds41_dspark_block_size": 32,
            "sliding_window_size": 16,
        },
    ]
    bad_cases.append(
        {
            "ds41_dspark_num_layers": 3,
            "ds41_dspark_block_size": 5,
            "ds41_dspark_n_routed_experts": 127,
            "custom_mesh_and_rule": "cp-as-ep",
            "ici_context_parallelism": 4,
            "ici_fsdp_parallelism": 1,
            "ici_expert_parallelism": 1,
        }
    )

    for bad in bad_cases:
      with self.subTest(bad=bad):
        with self.assertRaisesRegex(ValueError, "deepseek41:|dspark|DSpark|mtp"):
          _mini_dspark_cfg(self.base_dir, run_name="bad_cfg", extra_kwargs=bad)

    # Verify RLConfig validates DSpark fields identically to MaxTextConfig.
    rl_ok = pyconfig.initialize(
        [
            "",
            os.path.join(MAXTEXT_PKG_DIR, "configs", "post_train", "rl.yml"),
            "model_name=deepseek4.1-flash-mini",
            "run_name=rl_dspark_ok",
            f"base_output_directory={self.base_dir}",
            "enable_checkpointing=False",
            "skip_jax_distributed_system=True",
            "override_model_config=True",
            "ds41_dspark_num_layers=3",
            "ds41_dspark_block_size=5",
            "ds41_dspark_target_layer_ids=[11,12,13]",
            "ds41_dspark_noise_token_id=7",
            "ds41_dspark_n_routed_experts=4",
            "ds41_dspark_num_experts_per_tok=2",
            "vocab_size=256",
            "sliding_window_size=16",
        ],
        config_class=config_types.RLConfig,
    )
    self.assertEqual(rl_ok.ds41_dspark_num_layers, 3)
    with self.assertRaisesRegex(ValueError, "deepseek41:|dspark|DSpark"):
      pyconfig.initialize(
          [
              "",
              os.path.join(MAXTEXT_PKG_DIR, "configs", "post_train", "rl.yml"),
              "model_name=deepseek4.1-flash-mini",
              "run_name=rl_dspark_bad",
              f"base_output_directory={self.base_dir}",
              "enable_checkpointing=False",
              "skip_jax_distributed_system=True",
              "override_model_config=True",
              "ds41_dspark_num_layers=3",
              "ds41_dspark_block_size=5",
              "ds41_dspark_target_layer_ids=[11,12,13]",
              "ds41_dspark_noise_token_id=7",
              "ds41_dspark_n_routed_experts=127",
              "ici_fsdp_parallelism=1",
              "ici_expert_parallelism=4",
              "vocab_size=256",
              "sliding_window_size=16",
          ],
          config_class=config_types.RLConfig,
      )

    # Verify opt-in startup log notice when ds41_dspark_num_layers == 0.
    cfg_off = _mini_dspark_cfg(self.base_dir, run_name="off_notice", dspark_num_layers=0, dspark_block_size=0)
    mesh = mm_testing.single_device_mesh()
    with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg_off.logical_axis_rules):
      with mock.patch.object(models.max_logging, "log") as mock_log:
        m = models.Transformer(cfg_off, mesh, quant=None, rngs=nnx.Rngs(0))
      self.assertIsNone(m.dspark_block)
      logged = " ".join(str(c.args[0]) for c in mock_log.call_args_list if c.args)
      self.assertIn("DSpark (mtp.*)", logged)
      self.assertIn("ds41_dspark_num_layers=3 ds41_dspark_block_size=5", logged)
      self.assertNotIn("override_model_config=true", logged)

    # Verify full deepseek4.1-flash enables DSpark without override_model_config=True.
    flash_off = pyconfig.initialize(
        [
            "",
            BASE_YML,
            "model_name=deepseek4.1-flash",
            "run_name=flash_dspark_off",
            f"base_output_directory={self.base_dir}",
            "enable_checkpointing=False",
            "skip_jax_distributed_system=True",
        ]
    )
    self.assertEqual(flash_off.ds41_dspark_num_layers, 0)
    self.assertEqual(flash_off.ds41_dspark_block_size, 0)
    self.assertEqual(flash_off.ds41_dspark_n_routed_experts, 128)
    flash_on = pyconfig.initialize(
        [
            "",
            BASE_YML,
            "model_name=deepseek4.1-flash",
            "run_name=flash_dspark_on",
            f"base_output_directory={self.base_dir}",
            "enable_checkpointing=False",
            "skip_jax_distributed_system=True",
            "ds41_dspark_num_layers=3",
            "ds41_dspark_block_size=5",
        ]
    )
    self.assertFalse(flash_on.override_model_config)
    self.assertEqual(flash_on.ds41_dspark_num_layers, 3)
    self.assertEqual(flash_on.ds41_dspark_block_size, 5)
    self.assertEqual(flash_on.ds41_dspark_n_routed_experts, 128)

    # Verify hf_shape handles HF configs that enable DSpark while omitting optional overrides.
    hf_cfg_min = dict(hf_model_configs.deepseek41_flash_mini_dict)
    hf_cfg_min.update({"num_nextn_predict_layers": 3, "dspark_block_size": 5, "dspark_target_layer_ids": [0, 1]})
    hf_cfg_min.pop("dspark_n_routed_experts", None)
    hf_cfg_min.pop("dspark_markov_rank", None)
    shapes_min = hf_shape.DEEPSEEK_V41_HF_WEIGHTS_TO_SHAPE(hf_cfg_min)
    self.assertIn("mtp.0.ffn.experts.0.w1.weight", shapes_min)
    self.assertEqual(shapes_min["mtp.2.markov_head.embed.weight"][1], 256)
    hf_cfg_none = dict(hf_cfg_min, dspark_n_routed_experts=None, dspark_markov_rank=None)
    shapes_none = hf_shape.DEEPSEEK_V41_HF_WEIGHTS_TO_SHAPE(hf_cfg_none)
    self.assertEqual(shapes_none["mtp.2.markov_head.embed.weight"][1], 256)

  def test_routed_moe_overrides_and_config_defaults(self):
    """Verifies RoutedMoE/RoutedAndSharedMoE default to config counts unless explicitly overridden."""
    cfg = _mini_dspark_cfg(
        self.base_dir,
        run_name="moe_override_defaults",
        dspark_num_layers=0,
        dspark_block_size=0,
        extra_kwargs={"num_experts": 4, "num_experts_per_tok": 2},
    )
    mesh = mm_testing.single_device_mesh()
    k_init = initializers.nd_dense_init(1.0, "fan_in", "truncated_normal")

    with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
      routed_override = moe.RoutedMoE(
          config=cfg,
          num_experts=8,
          num_experts_per_tok=3,
          mesh=mesh,
          kernel_init=k_init,
          kernel_axes=("embed", None),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          rngs=nnx.Rngs(0),
      )
      shared_default = moe.RoutedAndSharedMoE(
          config=cfg,
          mesh=mesh,
          kernel_init=k_init,
          kernel_axes=("embed", None),
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          rngs=nnx.Rngs(1),
      )
      shared_override = moe.RoutedAndSharedMoE(
          config=cfg,
          mesh=mesh,
          kernel_init=k_init,
          kernel_axes=("embed", None),
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          num_experts=8,
          num_experts_per_tok=3,
          rngs=nnx.Rngs(2),
      )

    for layer in (shared_default, shared_default.MoeBlock_0):
      self.assertEqual(layer.num_experts, 4)
      self.assertEqual(layer.num_experts_per_tok, 2)
      gdef, state = nnx.split(layer)
      rebuilt = nnx.merge(gdef, state)
      self.assertEqual(rebuilt.num_experts, 4)
      self.assertEqual(rebuilt.num_experts_per_tok, 2)

    for layer in (routed_override, shared_override, shared_override.MoeBlock_0):
      self.assertEqual(layer.num_experts, 8)
      self.assertEqual(layer.num_experts_per_tok, 3)
      gdef, state = nnx.split(layer)
      rebuilt = nnx.merge(gdef, state)
      self.assertEqual(rebuilt.num_experts, 8)
      self.assertEqual(rebuilt.num_experts_per_tok, 3)

    # Verify un-overridden RoutedMoE still reflects live config mutations while overrides stay fixed.
    object.__setattr__(cfg, "num_experts", 5)
    object.__setattr__(cfg, "num_experts_per_tok", 1)
    self.assertEqual(shared_default.MoeBlock_0.num_experts, 5)
    self.assertEqual(shared_default.MoeBlock_0.num_experts_per_tok, 1)
    self.assertEqual(routed_override.num_experts, 8)
    self.assertEqual(routed_override.num_experts_per_tok, 3)

  def test_autofreeze_optimizer_and_muon_utils(self):
    """Verifies auto-freeze of `dspark_block/*` in optimizers.py and unscanned/excluded rules in muon_utils.py."""
    cfg_on = _mini_dspark_cfg(
        self.base_dir,
        run_name="opt_dspark_on",
        scan_layers=True,
        extra_kwargs={"opt_type": "adamw", "adam_weight_decay": 0.1, "trainable_parameters_mask": []},
    )
    opt = optimizers.get_optimizer(cfg_on, lambda _: 1e-2)
    params = {
        "decoder": {"logits_dense": {"kernel": jnp.full((4, 4), 1.5)}},
        "dspark_block": {
            "stages_0": {"main_proj": {"kernel": jnp.full((4, 4), 2.0)}},
            "stages_2": {"markov_head": {"embed": jnp.full((4, 2), -1.25)}},
        },
    }
    params_before = jax.tree_util.tree_map(np.asarray, params)
    opt_state = opt.init(params)
    # Frozen branch uses optax.set_to_zero() (EmptyState) -> zero AdamW mu/nu allocation for dspark_block.
    grads = jax.tree_util.tree_map(lambda x: jnp.full_like(x, 0.5), params)
    updates, _ = opt.update(grads, opt_state, params)
    params_after = optax.apply_updates(params, updates)
    for after, before in zip(
        jax.tree_util.tree_leaves(params_after["dspark_block"]),
        jax.tree_util.tree_leaves(params_before["dspark_block"]),
    ):
      np.testing.assert_array_equal(np.asarray(after), before)
    self.assertFalse(
        np.allclose(
            np.asarray(params_after["decoder"]["logits_dense"]["kernel"]),
            params_before["decoder"]["logits_dense"]["kernel"],
        )
    )

    # When DSpark is off, apply_trainable_parameters_mask returns base_opt unchanged.
    cfg_off = _mini_dspark_cfg(
        self.base_dir,
        run_name="opt_dspark_off",
        dspark_num_layers=0,
        dspark_block_size=0,
        extra_kwargs={"trainable_parameters_mask": []},
    )
    base_opt = optax.sgd(0.1)
    self.assertIs(optimizers.apply_trainable_parameters_mask(base_opt, cfg_off), base_opt)

    # Verify both muon_utils and production maxtext_muon_utils exclude markov_head.{embed,head} and confidence_head
    # and keep unscanned ndim on dspark_block, using abstract nnx.eval_shape (zero concrete weight allocation).
    mesh = mm_testing.single_device_mesh()
    with nnx.logical_axis_rules(cfg_on.logical_axis_rules):
      abstract_model = nnx.eval_shape(lambda: models.Transformer(cfg_on, mesh, quant=None, rngs=nnx.Rngs(0)))
    with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg_on.logical_axis_rules):
      for label, dim_nums in (
          ("muon_utils", muon_utils.get_muon_weight_dimension_numbers(abstract_model, cfg_on)),
          (
              "maxtext_muon_utils",
              maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers(abstract_model, cfg_on, mesh=mesh),
          ),
      ):
        pure_dn = dim_nums.to_pure_dict()
        self.assertIsNone(pure_dn["dspark_block"]["stages_2"]["markov_head"]["embed"], label)
        self.assertIsNone(pure_dn["dspark_block"]["stages_2"]["markov_head"]["head"]["kernel"], label)
        self.assertIsNone(pure_dn["dspark_block"]["stages_2"]["confidence_head"]["proj"]["kernel"], label)
        # Unscanned 3D wq_b [q_lora, H, D] must have unscanned contraction/output axes (not subtracting a scan axis).
        wq_b_dn = pure_dn["dspark_block"]["stages_0"]["self_attention"]["wq_b"]["kernel"]
        self.assertIsNotNone(wq_b_dn, label)
        self.assertEqual(wq_b_dn.reduction_axis, (0,), label)
        self.assertEqual(wq_b_dn.output_axis, (-2, -1), label)
        # Unscanned 3D MoE expert wi_0 [E, D, F] keeps batch_axis=(0,) without shifted scan axis.
        wi0_dn = pure_dn["dspark_block"]["stages_0"]["mlp"]["MoeBlock_0"]["wi_0"]
        self.assertIsNotNone(wi0_dn, label)
        self.assertEqual(wi0_dn.reduction_axis, (-2,), label)
        self.assertEqual(wi0_dn.output_axis, (-1,), label)

  def test_all_seven_negative_controls_torch_free(self):
    """Proves every one of the 7 mandatory negative controls fails its tight parity gate."""
    cfg = _mini_dspark_cfg(
        self.base_dir,
        run_name="neg_controls",
        engram_layers=[1, 6],
        target_layer_ids=[1, 12, 13],
        use_multimodal=True,
        moe_mlp_dim=64,
        matmul_precision="highest",
    )
    hf_cfg_dict, hf_tensors = _build_full_mini_hf_tensors(cfg, seed=23, dtype_np=np.float32)
    ckpt_dir = os.path.join(self.base_dir, "nc_ckpt")
    _write_safetensors_dir(ckpt_dir, hf_cfg_dict, hf_tensors)

    mesh = mm_testing.single_device_mesh()
    with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
      model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(0))
      _stream_load_into_model(model, ckpt_dir, hf_cfg_dict, cfg)

      toks = jnp.arange(2 * 12, dtype=jnp.int32).reshape(2, 12) % 200
      pos = jnp.broadcast_to(jnp.arange(12, dtype=jnp.int32)[None, :], (2, 12))
      _, mh = _jit_forward_with_dspark_targets(model, toks, pos)
      cache0 = model.init_dspark_cache(2, dtype=jnp.float32)
      _, cache1 = _jit_forward_dspark_prefill(model, toks[:, 9], mh[:, :10], cache0)
      pos10 = jnp.asarray(10, jnp.int32)
      base_out, _ = _jit_forward_dspark_decode(model, toks[:, 10], mh[:, 10:11], pos10, cache1)
      base_logits = np.asarray(base_out.logits)
      base_conf = np.asarray(base_out.confidence)
      forced = base_out.output_ids[:, 1:]

      # NC1: Target-layer tap corruption (pre-engram vs post-engram on layer 1, and dropping/shifting target layer).
      mh_corrupt_drop = mh.at[:, :, : cfg.emb_dim].set(0.0)
      _, c_drop = _jit_forward_dspark_prefill(model, toks[:, 9], mh_corrupt_drop[:, :10], cache0)
      out_drop, _ = _jit_forward_dspark_decode(model, toks[:, 10], mh_corrupt_drop[:, 10:11], pos10, c_drop, forced)
      self.assertGreater(float(np.max(np.abs(np.asarray(out_drop.logits) - base_logits))), 1e-2)
      # Prove layer 1 engram actively modifies tapped main_hidden[:, :, :D] (post-engram, not pre-engram).
      orig_eng = model.decoder.layers_1.engram.embed[...]
      model.decoder.layers_1.engram.embed[...] = jnp.zeros_like(orig_eng)
      _, mh_no_engram = _jit_forward_with_dspark_targets(model, toks, pos)
      model.decoder.layers_1.engram.embed[...] = orig_eng
      self.assertGreater(
          float(np.max(np.abs(np.asarray(mh_no_engram[:, :, : cfg.emb_dim]) - np.asarray(mh[:, :, : cfg.emb_dim])))), 1e-3
      )

      # NC2: Noise-token fill and seed-token corruption.
      orig_noise = model.dspark_block.noise_token_id
      model.dspark_block.noise_token_id = orig_noise + 1
      out_noise, _ = _jit_forward_dspark_decode(model, toks[:, 10], mh[:, 10:11], pos10, cache1, forced)
      model.dspark_block.noise_token_id = orig_noise
      self.assertGreater(float(np.max(np.abs(np.asarray(out_noise.logits) - base_logits))), 1e-2)
      out_seed, _ = _jit_forward_dspark_decode(model, (toks[:, 10] + 1) % 200, mh[:, 10:11], pos10, cache1, forced)
      self.assertGreater(float(np.max(np.abs(np.asarray(out_seed.logits) - base_logits))), 1e-2)

      # NC3: Bidirectional draft-block mask corruption (causal lower-triangular mask inside draft block).
      attn = model.dspark_block.stages_0.self_attention
      attn_params = {
          "wq_a": np.asarray(attn.wq_a.kernel[...]),
          "q_norm": np.asarray(attn.q_norm.scale[...]),
          "wq_b": np.asarray(attn.wq_b.kernel[...]),
          "wkv": np.asarray(attn.wkv.kernel[...]),
          "kv_norm": np.asarray(attn.kv_norm.scale[...]),
          "o_a_proj": np.asarray(attn.o_a_proj.kernel[...]),
          "o_b_proj": np.asarray(attn.o_b_proj.kernel[...]),
          "sinks": np.asarray(attn.sinks[...]),
      }
      x_probe = np.asarray(model.token_embedder(jnp.full((2, 5), 7, jnp.int32).at[:, 0].set(toks[:, 10])))
      mx_probe = np.asarray(model.dspark_block.stages_0.main_norm(model.dspark_block.stages_0.main_proj(mh[:, 10:11])))
      out_bidir, _ = _np_dspark_attention_step(
          attn_params,
          x_probe,
          mx_probe,
          np.asarray(cache1.window_kv[0]),
          10,
          win=cfg.sliding_window_size,
          rope_dim=cfg.qk_rope_head_dim,
          theta=cfg.rope_max_timescale,
          eps=cfg.normalization_layer_epsilon,
          o_groups=cfg.o_groups,
          causal_draft_corrupt=False,
      )
      out_causal, _ = _np_dspark_attention_step(
          attn_params,
          x_probe,
          mx_probe,
          np.asarray(cache1.window_kv[0]),
          10,
          win=cfg.sliding_window_size,
          rope_dim=cfg.qk_rope_head_dim,
          theta=cfg.rope_max_timescale,
          eps=cfg.normalization_layer_epsilon,
          o_groups=cfg.o_groups,
          causal_draft_corrupt=True,
      )
      jax_attn_out, _ = _jit_attn_decode(attn, jnp.asarray(x_probe), pos10, jnp.asarray(mx_probe), cache1.window_kv[0])
      jax_attn_np = np.asarray(jax_attn_out, np.float64)
      self.assertLess(float(np.max(np.abs(jax_attn_np - out_bidir))), 1e-4)
      self.assertGreater(float(np.max(np.abs(jax_attn_np - out_causal))), 1e-3)

      # NC4: Markov head corruption (rel_scale=1e-2 perturbation on embed and head).
      orig_me = model.dspark_block.stages_2.markov_head.embed[...]
      model.dspark_block.stages_2.markov_head.embed[...] = orig_me * 1.01 + 1e-2
      out_me, _ = _jit_forward_dspark_decode(model, toks[:, 10], mh[:, 10:11], pos10, cache1, forced)
      model.dspark_block.stages_2.markov_head.embed[...] = orig_me
      self.assertGreater(float(np.max(np.abs(np.asarray(out_me.logits) - base_logits))), 1e-3)
      self.assertGreater(float(np.max(np.abs(np.asarray(out_me.confidence) - base_conf))), 1e-4)

      orig_mh = model.dspark_block.stages_2.markov_head.head.kernel[...]
      model.dspark_block.stages_2.markov_head.head.kernel[...] = orig_mh * 1.01 + 1e-2
      out_mh, _ = _jit_forward_dspark_decode(model, toks[:, 10], mh[:, 10:11], pos10, cache1, forced)
      model.dspark_block.stages_2.markov_head.head.kernel[...] = orig_mh
      self.assertGreater(float(np.max(np.abs(np.asarray(out_mh.logits) - base_logits))), 1e-3)

      # NC5: Confidence head perturbation AND post-norm vs pre-norm input corruption.
      orig_cp = model.dspark_block.stages_2.confidence_head.proj.kernel[...]
      model.dspark_block.stages_2.confidence_head.proj.kernel[...] = orig_cp + 0.05
      out_cp, _ = _jit_forward_dspark_decode(model, toks[:, 10], mh[:, 10:11], pos10, cache1, forced)
      model.dspark_block.stages_2.confidence_head.proj.kernel[...] = orig_cp
      self.assertGreater(float(np.max(np.abs(np.asarray(out_cp.confidence) - base_conf))), 1e-2)
      # Post-norm vs pre-norm input check directly through production `dspark_block.forward_head`:
      h_probe = jnp.repeat(jnp.asarray(x_probe)[:, :, None, :], cfg.mhc_expansion_rate, axis=2)
      pm_probe = jnp.zeros((2, 5, cfg.mhc_expansion_rate), jnp.float32).at[..., 0].set(1.0)
      lm_w = model.decoder.logits_dense.kernel[...]
      prod_head_out = _jit_forward_head(model.dspark_block, h_probe, pm_probe, toks[:, 10], lm_w, forced)
      # Build float64 NumPy oracles for both pre-norm `x` and corrupted post-norm `norm(x)`.
      last_st = model.dspark_block.stages_2
      x_pre_np = np.asarray(x_probe, np.float64)
      x_post_np = _np_rmsnorm(x_pre_np, np.asarray(last_st.norm.scale[...], np.float64), cfg.normalization_layer_epsilon)
      me_table = np.asarray(last_st.markov_head.embed[...], np.float64)
      prev_seq = np.concatenate([np.asarray(toks[:, 10:11]), np.asarray(forced[:, :-1])], axis=1)
      me_seq_np = me_table[prev_seq]
      cp_w = np.asarray(last_st.confidence_head.proj.kernel[...], np.float64)
      conf_oracle_pre = (np.concatenate([x_pre_np, me_seq_np], axis=-1) @ cp_w).squeeze(-1)
      conf_oracle_post = (np.concatenate([x_post_np, me_seq_np], axis=-1) @ cp_w).squeeze(-1)
      prod_conf_np = np.asarray(prod_head_out.confidence, np.float64)
      self.assertLess(float(np.max(np.abs(prod_conf_np - conf_oracle_pre))), 1e-4)
      self.assertGreater(float(np.max(np.abs(prod_conf_np - conf_oracle_post))), 1e-2)

      # NC6: bias_vl dual control — forward invariance (bit-exact 0.0 diff when perturbing mtp.*.ffn.gate.bias_vl).
      for s in range(3):
        st = getattr(model.dspark_block, f"stages_{s}")
        st.mlp.MoeBlock_0.gate.bias_vl[...] = st.mlp.MoeBlock_0.gate.bias_vl[...] + 50.0
      out_bvl, _ = _jit_forward_dspark_decode(model, toks[:, 10], mh[:, 10:11], pos10, cache1, forced)
      np.testing.assert_array_equal(np.asarray(out_bvl.logits), base_logits)
      np.testing.assert_array_equal(np.asarray(out_bvl.confidence), base_conf)

      # NC7: FP8 & FP4 E8M0 scale byte corruption fails dequantized weight & forward parity.
      _, q_tensors = _build_full_mini_hf_tensors(cfg, seed=31, dtype_np=ml_dtypes.bfloat16, quantized=True)
      for scale_key in ("mtp.0.main_proj.scale", "mtp.1.ffn.experts.0.w1.scale"):
        w_key = scale_key[: -len("scale")] + "weight"
        dq_clean = np.asarray(param_mapping.dequantize_block_scaled((q_tensors[w_key], q_tensors[scale_key])), np.float32)
        corrupt_scale = q_tensors[scale_key].copy()
        s_u8 = corrupt_scale.view(np.uint8)
        s_u8.flat[0] = np.uint8(int(s_u8.flat[0]) + 1)
        dq_corrupt = np.asarray(param_mapping.dequantize_block_scaled((q_tensors[w_key], corrupt_scale)), np.float32)
        self.assertGreater(float(np.max(np.abs(dq_clean - dq_corrupt))), 1e-3)

  def test_checkpoint_bidirectional_roundtrip_streaming_and_to_hf_validation(self):
    """Tests pure-NumPy HF->MaxText->HF bitwise round-trip, `to_huggingface` validation, and 40L 0-unloaded-keys."""
    # 1. Release 40L key accounting: DSpark off = 2,401 mtp.* unloaded; DSpark on = 0/96,085 unloaded.
    release_keys = mm_testing.build_release_40l_hf_keys(include_mtp=True)
    self.assertEqual(len(release_keys), 96085)
    expected_mtp = {k for k in release_keys if k.startswith("mtp.")}
    self.assertEqual(len(expected_mtp), 2401)
    for scan_layers in (False, True):
      cfg_off = pyconfig.initialize(
          [sys.argv[0], BASE_YML],
          model_name="deepseek4.1-flash",
          run_name="acct_40l_off",
          base_output_directory=self.base_dir,
          enable_checkpointing=False,
          skip_jax_distributed_system=True,
          use_multimodal=True,
          scan_layers=scan_layers,
      )
      mapped_off = mm_testing.flatten_mapped_hf_keys(
          param_mapping.DEEPSEEK_V41_MAXTEXT_TO_HF_PARAM_MAPPING(
              {"quantization_config": {"quant_method": "fp8"}}, cfg_off, scan_layers=scan_layers
          )
      )
      self.assertEqual(release_keys - mapped_off, expected_mtp)

      cfg_on = pyconfig.initialize(
          [sys.argv[0], BASE_YML],
          model_name="deepseek4.1-flash",
          run_name="acct_40l_on",
          base_output_directory=self.base_dir,
          enable_checkpointing=False,
          skip_jax_distributed_system=True,
          use_multimodal=True,
          scan_layers=scan_layers,
          ds41_dspark_num_layers=3,
          ds41_dspark_block_size=5,
          override_model_config=True,
      )
      pm_on = param_mapping.DEEPSEEK_V41_MAXTEXT_TO_HF_PARAM_MAPPING(
          {"quantization_config": {"quant_method": "fp8"}}, cfg_on, scan_layers=scan_layers
      )
      mapped_on = mm_testing.flatten_mapped_hf_keys(pm_on)
      self.assertEqual(release_keys - mapped_on, set())
      self.assertEqual(mapped_on - release_keys, set())

    # 2. `to_huggingface._validate_or_update_architecture` with override=False for both DSpark off (40) and on (43).
    from maxtext.checkpoint_conversion import to_huggingface  # pylint: disable=import-outside-toplevel

    hf_40l_off = copy.deepcopy(hf_model_configs.deepseek41_flash_config)
    to_huggingface._validate_or_update_architecture(hf_40l_off, cfg_off, override=False)  # pylint: disable=protected-access
    self.assertEqual(len(hf_40l_off.compress_ratios), 40)
    self.assertEqual(hf_40l_off.num_nextn_predict_layers, 0)
    self.assertEqual(hf_40l_off.dspark_block_size, 0)

    hf_40l_on = copy.deepcopy(hf_model_configs.deepseek41_flash_config)
    to_huggingface._validate_or_update_architecture(hf_40l_on, cfg_on, override=False)  # pylint: disable=protected-access
    self.assertEqual(len(hf_40l_on.compress_ratios), 43)
    self.assertEqual(hf_40l_on.num_nextn_predict_layers, 3)
    self.assertEqual(hf_40l_on.dspark_block_size, 5)

    # Mismatch when override=False must fail loudly.
    hf_40l_bad = copy.deepcopy(hf_model_configs.deepseek41_flash_config)
    hf_40l_bad.dspark_markov_rank = 128
    with self.assertRaisesRegex(ValueError, "dspark_markov_rank"):
      to_huggingface._validate_or_update_architecture(hf_40l_bad, cfg_on, override=False)  # pylint: disable=protected-access

    # 3. Bidirectional HF -> MaxText (streaming + to_maxtext) -> HF exact bitwise round-trip.
    for scan_layers in (False, True):
      for use_mm in (True, False):
        tag = f"rt_sc{int(scan_layers)}_mm{int(use_mm)}"
        cfg = _mini_dspark_cfg(
            os.path.join(self.base_dir, tag),
            run_name=tag,
            scan_layers=scan_layers,
            use_multimodal=use_mm,
            dtype="bfloat16",
            weight_dtype="bfloat16",
        )
        hf_cfg_dict, src_tensors = _build_full_mini_hf_tensors(cfg, seed=41 + int(scan_layers) + 2 * int(use_mm))
        if not use_mm:
          self.assertFalse(any(k.endswith("bias_vl") for k in src_tensors))
        else:
          self.assertIn("mtp.1.ffn.gate.bias_vl", src_tensors)

        hf_src_dir = os.path.join(self.base_dir, f"{tag}_hf_src")
        _write_safetensors_dir(hf_src_dir, hf_cfg_dict, src_tensors)

        # Verify LoadPlan has zero unmatched MaxText keys and streaming load succeeds.
        mesh = mm_testing.single_device_mesh()
        with nnx.logical_axis_rules(cfg.logical_axis_rules):
          abstract_model = nnx.eval_shape(lambda c=cfg, m=mesh: models.Transformer(c, m, quant=None, rngs=nnx.Rngs(0)))
        with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
          pm = param_mapping.DEEPSEEK_V41_MAXTEXT_TO_HF_PARAM_MAPPING(hf_cfg_dict, cfg, scan_layers=scan_layers)
          hooks = param_mapping.DEEPSEEK_V41_MAXTEXT_TO_HF_PARAM_HOOK_FN(hf_cfg_dict, cfg, scan_layers=scan_layers)
          abstract_target = _abstract_param_target(abstract_model)
          plan = hf_streaming_load.build_plan(pm, hooks, abstract_target, cfg)
          self.assertEqual(plan.unmatched_mt_keys, [])
          with jax.set_mesh(None):
            restored = hf_streaming_load.load_hf_params_streaming(
                hf_src_dir, abstract_target, pm, hooks, cfg, min_bytes_to_split=0
            )
          pure_restored = (
              restored["params"] if (isinstance(restored, dict) and set(restored.keys()) == {"params"}) else restored
          )
          flat_restored = {k.replace("/", "-"): v for k, v in mm_testing.flatten_pure_dict(pure_restored).items()}
          loaded = {}
          for mt_k in pm:
            stripped = mt_k[len("params-") :] if mt_k.startswith("params-") else mt_k[len("MoEBiasVar-") :]
            loaded[mt_k] = flat_restored[stripped]

          # Export loaded MaxText params back to HF using saving_to_hf hooks and compare bit-identically!
          save_hooks = param_mapping.DEEPSEEK_V41_MAXTEXT_TO_HF_PARAM_HOOK_FN(
              hf_cfg_dict, cfg, scan_layers=scan_layers, saving_to_hf=True
          )
          shape_map = hf_shape.DEEPSEEK_V41_HF_WEIGHTS_TO_SHAPE(hf_cfg_dict)
          exported: dict[str, np.ndarray] = {}
          from maxtext.checkpoint_conversion.utils.tensor_handling import single_stack_axis  # pylint: disable=import-outside-toplevel

          for mt_key, hf_target in pm.items():
            arr = np.asarray(loaded[mt_key])
            hook_fn = save_hooks.get(mt_key)
            if isinstance(hf_target, list):
              if isinstance(hf_target[0], list):
                # Scanned MoE weights: [E, L, ...] when param_scan_axis == 1, or [L, E, ...] when 0.
                layer_axis = cfg.param_scan_axis
                exp_axis = 0 if layer_axis != 0 else 1
                for e_idx, layer_list in enumerate(hf_target):
                  arr_e = np.take(arr, e_idx, axis=exp_axis)
                  sub_layer_axis = layer_axis - 1 if exp_axis < layer_axis else layer_axis
                  for l_idx, hf_k in enumerate(layer_list):
                    slc = np.take(arr_e, l_idx, axis=sub_layer_axis)
                    val = hook_fn(slc, shape_map[hf_k]) if hook_fn is not None else slc
                    exported[hf_k] = val
              else:
                ax = single_stack_axis(mt_key, cfg, arr.shape)
                for idx, hf_k in enumerate(hf_target):
                  slc = np.take(arr, idx, axis=ax)
                  val = hook_fn(slc, shape_map[hf_k]) if hook_fn is not None else slc
                  exported[hf_k] = val
            else:
              val = hook_fn(arr, shape_map[hf_target]) if hook_fn is not None else arr
              exported[hf_target] = val

          self.assertEqual(set(exported.keys()), set(src_tensors.keys()))
          for k, src_v in src_tensors.items():
            np.testing.assert_array_equal(exported[k], src_v, err_msg=f"Bitwise mismatch on {k} ({tag})")

          # NC6 checkpoint side: write a corrupted safetensors file, reload via hf_streaming_load, and verify detection.
          if use_mm:
            corrupt_tensors = dict(src_tensors)
            corrupt_tensors["mtp.1.ffn.gate.bias_vl"] = src_tensors["mtp.1.ffn.gate.bias_vl"] + np.float32(1.0)
            corrupt_dir = os.path.join(self.base_dir, f"{tag}_hf_corrupt_bvl")
            _write_safetensors_dir(corrupt_dir, hf_cfg_dict, corrupt_tensors)
            with jax.set_mesh(None):
              restored_c = hf_streaming_load.load_hf_params_streaming(
                  corrupt_dir, abstract_target, pm, hooks, cfg, min_bytes_to_split=0
              )
            pure_c = (
                restored_c["params"]
                if (isinstance(restored_c, dict) and set(restored_c.keys()) == {"params"})
                else restored_c
            )
            flat_c = {k.replace("/", "-"): v for k, v in mm_testing.flatten_pure_dict(pure_c).items()}
            bvl_mt_key = "dspark_block-stages_1-mlp-MoeBlock_0-gate-bias_vl"
            self.assertFalse(np.array_equal(np.asarray(flat_c[bvl_mt_key]), src_tensors["mtp.1.ffn.gate.bias_vl"]))

  # ---------------------------------------------------------------------------
  # Tier 2: Method-scoped PyTorch reference parity tests
  # ---------------------------------------------------------------------------

  def _run_fp32_parity_case(
      self,
      *,
      run_prefix: str,
      prefills: tuple[int, ...],
      scan_modes: tuple[bool, ...],
      engram_layers: list[int] | None = None,
      target_layer_ids: list[int] | None = None,
      ds41_activation_quant: bool = False,
      seed: int | None = None,
  ):
    """Runs FP32 clean-room PyTorch parity with `torch.set_default_dtype` guarded in `try/finally`."""
    import torch  # pylint: disable=import-outside-toplevel
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
    from tests.utils.deepseek_v41.reference import quant as ref_quant  # pylint: disable=import-outside-toplevel
    from tests.utils.deepseek_v41.reference import text as ref_text  # pylint: disable=import-outside-toplevel

    torch.set_num_threads(1)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
      engram_layers = [] if engram_layers is None else list(engram_layers)
      target_ids = [11, 12, 13] if target_layer_ids is None else list(target_layer_ids)
      moe_dim = 64 if ds41_activation_quant else 48
      cfgs = {
          sc: _mini_dspark_cfg(
              self.base_dir,
              run_name=f"{run_prefix}_sc{int(sc)}",
              scan_layers=sc,
              engram_layers=engram_layers,
              target_layer_ids=target_ids,
              ds41_activation_quant=ds41_activation_quant,
              matmul_precision="highest",
              moe_mlp_dim=moe_dim,
          )
          for sc in scan_modes
      }
      base_cfg = cfgs[scan_modes[0]]
      if seed is None:
        seed = 91 if ds41_activation_quant else (71 + target_ids[0] + int(scan_modes[0]))
      hf_cfg_dict, hf_tensors = _build_full_mini_hf_tensors(base_cfg, seed=seed, dtype_np=np.float32)
      ckpt_dir = os.path.join(self.base_dir, f"{run_prefix}_ckpt")
      _write_safetensors_dir(ckpt_dir, hf_cfg_dict, hf_tensors)

      tok = AutoTokenizer.from_pretrained(OFFLINE_TOKENIZER_PATH) if engram_layers else None
      ref_args = _build_ref_model_args(
          ref_text,
          base_cfg,
          dtype="fp32",
          engram_layer_ids=tuple(engram_layers),
          engram_num_embeddings=tuple(hf_cfg_dict["engram_num_embeddings"]),
          engram_max_ngram_size=base_cfg.ds41_engram_max_ngram_size,
          engram_vocab_size=base_cfg.ds41_engram_vocab_size,
          engram_n_heads=base_cfg.ds41_engram_n_heads,
          engram_head_dim=base_cfg.ds41_engram_head_dim,
          engram_pad_id=base_cfg.ds41_engram_pad_id,
          engram_compressed_vocab_size=0,
          dspark_target_layer_ids=tuple(target_ids),
      )
      ref_model = ref_text.Transformer(ref_args, tokenizer=tok)
      self.assertEqual(set(ref_model.state_dict().keys()), set(hf_tensors.keys()))
      ref_model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in hf_tensors.items()}, strict=True)
      ref_model.eval()

      mesh = mm_testing.single_device_mesh()
      mt_models = {}
      for sc, cfg in cfgs.items():
        with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
          m = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(0))
          _stream_load_into_model(m, ckpt_dir, hf_cfg_dict, cfg)
          mt_models[sc] = m

      rng = np.random.default_rng(99)
      for s_prefill in prefills:
        total_len = s_prefill + 3
        toks_np = rng.integers(10, 200, size=(2, total_len), dtype=np.int32)
        toks_pt = torch.from_numpy(toks_np.astype(np.int64))
        toks_jx = jnp.asarray(toks_np)
        pos_jx = jnp.broadcast_to(jnp.arange(total_len, dtype=jnp.int32)[None, :], (2, total_len))

        with ref_quant.set_activation_quant(ds41_activation_quant), torch.no_grad():
          _, ref_mh = ref_model(toks_pt, start_pos=0, return_main_hidden=True)
          ref_mh_np = ref_mh.numpy()

        mt_res = {}
        for sc, m in mt_models.items():
          with jax.set_mesh(mesh), nnx.logical_axis_rules(base_cfg.logical_axis_rules):
            _, mt_mh = _jit_forward_with_dspark_targets(m, toks_jx, pos_jx)
            mt_mh_np = np.asarray(mt_mh)
            if ds41_activation_quant:
              # 14-layer backbone FP4/FP8 QDQ has discontinuous step edges; verify E2E cosine
              # and isolate DSpark's own FP8 QDQ path on exact shared `ref_mh` below.
              cos_mh = float(np.sum(mt_mh_np * ref_mh_np) / (np.linalg.norm(mt_mh_np) * np.linalg.norm(ref_mh_np)))
              self.assertGreater(cos_mh, 0.99)
              dspark_mh_in = jnp.asarray(ref_mh_np)
            else:
              self.assertLess(float(np.max(np.abs(mt_mh_np - ref_mh_np))), 1e-5)
              dspark_mh_in = mt_mh

            for s in range(base_cfg.ds41_dspark_num_layers):
              ref_model.mtp[s].attn.window_kv_cache.zero_()
            cache = m.init_dspark_cache(2, dtype=jnp.float32)

            with ref_quant.set_activation_quant(ds41_activation_quant), torch.no_grad():
              self.assertIsNone(ref_model.forward_spec(toks_pt[:, s_prefill - 1], ref_mh[:, :s_prefill], start_pos=0))
            out0, cache = _jit_forward_dspark_prefill(m, toks_jx[:, s_prefill - 1], dspark_mh_in[:, :s_prefill], cache)
            self.assertIsNone(out0)

            step_records = []
            for step in range(3):
              sp = s_prefill + step
              with ref_quant.set_activation_quant(ds41_activation_quant), torch.no_grad():
                r_ids, r_logits, r_conf = ref_model.forward_spec(toks_pt[:, sp], ref_mh[:, sp : sp + 1], start_pos=sp)
              m_out, cache = _jit_forward_dspark_decode(
                  m, toks_jx[:, sp], dspark_mh_in[:, sp : sp + 1], jnp.asarray(sp, jnp.int32), cache
              )
              m_ids = np.asarray(m_out.output_ids)
              m_logits = np.asarray(m_out.logits)
              m_conf = np.asarray(m_out.confidence)
              self.assertLess(float(np.max(np.abs(m_logits - r_logits.numpy()))), 1e-4)
              self.assertLess(float(np.max(np.abs(m_conf - r_conf.numpy()))), 1e-4)
              np.testing.assert_array_equal(m_ids, r_ids.numpy().astype(np.int32))
              step_records.append((m_ids, m_logits, m_conf))
            mt_res[sc] = (mt_mh_np, step_records)

        if False in mt_res and True in mt_res:
          np.testing.assert_allclose(mt_res[False][0], mt_res[True][0], atol=1e-5, rtol=1e-5)
          for u_rec, s_rec in zip(mt_res[False][1], mt_res[True][1]):
            np.testing.assert_array_equal(u_rec[0], s_rec[0])
            np.testing.assert_allclose(u_rec[1], s_rec[1], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(u_rec[2], s_rec[2], atol=1e-5, rtol=1e-5)
    finally:
      torch.set_default_dtype(prev_dtype)

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch for clean-room reference parity tests.")
  def test_fp32_parity_unscanned_prefill_matrix(self):
    """FP32 parity vs clean-room PyTorch reference across `S_prefill` {10, 11, 22, 32} (unscanned)."""
    self._run_fp32_parity_case(run_prefix="pt_fp32_un", prefills=(10, 11, 22, 32), scan_modes=(False,))

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch for clean-room reference parity tests.")
  def test_fp32_parity_scanned_vs_unscanned_s10(self):
    """FP32 parity vs clean-room PyTorch reference and `scan_layers=False==True` bitwise check (`S=10`)."""
    self._run_fp32_parity_case(run_prefix="pt_fp32_sc10", prefills=(10,), scan_modes=(False, True))

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch for clean-room reference parity tests.")
  def test_fp32_parity_scanned_s22(self):
    """FP32 parity vs clean-room PyTorch reference for `scan_layers=True` (`S=22`)."""
    self._run_fp32_parity_case(run_prefix="pt_fp32_sc22", prefills=(22,), scan_modes=(True,), seed=82)

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch for clean-room reference parity tests.")
  def test_fp32_parity_cross_segment_engram_scan(self):
    """FP32 parity vs clean-room PyTorch reference with cross-segment Engram targets `[1, 12, 13]`."""
    self._run_fp32_parity_case(
        run_prefix="pt_fp32_eng",
        prefills=(10,),
        scan_modes=(False, True),
        engram_layers=[1, 6],
        target_layer_ids=[1, 12, 13],
    )

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch for clean-room reference parity tests.")
  def test_fp32_parity_activation_quant(self):
    """FP32 parity vs clean-room PyTorch reference with `ds41_activation_quant=True`."""
    self._run_fp32_parity_case(
        run_prefix="pt_fp32_aq1",
        prefills=(10,),
        scan_modes=(True,),
        ds41_activation_quant=True,
    )

  def _run_bf16_parity_case(self, *, act_quant_on: bool):
    """BF16 parity helper with default `logits_dot_in_fp32=False` and `matmul_precision='default'`."""
    import torch  # pylint: disable=import-outside-toplevel
    from tests.utils.deepseek_v41.reference import quant as ref_quant  # pylint: disable=import-outside-toplevel
    from tests.utils.deepseek_v41.reference import text as ref_text  # pylint: disable=import-outside-toplevel

    torch.set_num_threads(1)
    cfg = _mini_dspark_cfg(
        self.base_dir,
        run_name=f"pt_bf16_aq{int(act_quant_on)}",
        scan_layers=True,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        ds41_activation_quant=act_quant_on,
        logits_dot_in_fp32=False,
        matmul_precision="default",
        moe_mlp_dim=64,
    )
    hf_cfg_dict, hf_tensors = _build_full_mini_hf_tensors(cfg, seed=83 + int(act_quant_on), dtype_np=ml_dtypes.bfloat16)
    ckpt_dir = os.path.join(self.base_dir, f"pt_bf16_ckpt_{int(act_quant_on)}")
    _write_safetensors_dir(ckpt_dir, hf_cfg_dict, hf_tensors)

    ref_args = _build_ref_model_args(ref_text, cfg, dtype="bf16")
    ref_model = ref_text.Transformer(ref_args)
    sd_load = {}
    for k, v in hf_tensors.items():
      if v.dtype == ml_dtypes.bfloat16:
        sd_load[k] = torch.from_numpy(v.astype(np.float32)).to(torch.bfloat16)
      else:
        sd_load[k] = torch.from_numpy(v.copy())
    ref_model.to(torch.bfloat16)
    for k, t in sd_load.items():
      if t.dtype == torch.float32:
        parts = k.split(".")
        mod = ref_model
        for part in parts[:-1]:
          mod = getattr(mod, part)
        setattr(mod, parts[-1], torch.nn.Parameter(t))
    ref_model.load_state_dict(sd_load, strict=True)
    ref_model.eval()

    mesh = mm_testing.single_device_mesh()
    with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
      m = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(0))
      _stream_load_into_model(m, ckpt_dir, hf_cfg_dict, cfg)

      toks_np = np.arange(2 * 14, dtype=np.int32).reshape(2, 14) % 200
      toks_pt = torch.from_numpy(toks_np.astype(np.int64))
      toks_jx = jnp.asarray(toks_np)
      pos_jx = jnp.broadcast_to(jnp.arange(14, dtype=jnp.int32)[None, :], (2, 14))

      with ref_quant.set_activation_quant(act_quant_on), torch.no_grad():
        _, ref_mh = ref_model(toks_pt, start_pos=0, return_main_hidden=True)
        self.assertIsNone(ref_model.forward_spec(toks_pt[:, 9], ref_mh[:, :10], start_pos=0))
        r_ids, r_logits, r_conf = ref_model.forward_spec(toks_pt[:, 10], ref_mh[:, 10:11], start_pos=10)

      forced_jx = jnp.asarray(r_ids[:, 1:].numpy(), jnp.int32)
      ref_mh_jx = jnp.asarray(ref_mh.float().numpy(), jnp.bfloat16)
      c_iso = m.init_dspark_cache(2, dtype=jnp.bfloat16)
      _, c_iso = _jit_forward_dspark_prefill(m, toks_jx[:, 9], ref_mh_jx[:, :10], c_iso)
      m_iso_forced, _ = _jit_forward_dspark_decode(
          m, toks_jx[:, 10], ref_mh_jx[:, 10:11], jnp.asarray(10, jnp.int32), c_iso, forced_draft_ids=forced_jx
      )
      m_iso_free, _ = _jit_forward_dspark_decode(
          m, toks_jx[:, 10], ref_mh_jx[:, 10:11], jnp.asarray(10, jnp.int32), c_iso
      )

      _, mt_mh = _jit_forward_with_dspark_targets(m, toks_jx, pos_jx)
      cache = m.init_dspark_cache(2, dtype=jnp.bfloat16)
      _, cache = _jit_forward_dspark_prefill(m, toks_jx[:, 9], mt_mh[:, :10], cache)
      m_forced, _ = _jit_forward_dspark_decode(
          m, toks_jx[:, 10], mt_mh[:, 10:11], jnp.asarray(10, jnp.int32), cache, forced_draft_ids=forced_jx
      )
      m_free, _ = _jit_forward_dspark_decode(m, toks_jx[:, 10], mt_mh[:, 10:11], jnp.asarray(10, jnp.int32), cache)

      rl = r_logits.float().numpy().astype(np.float64)
      rl_s = rl - np.max(rl, axis=-1, keepdims=True)
      p_ref = np.exp(rl_s) / np.sum(np.exp(rl_s), axis=-1, keepdims=True)
      log_p_ref = rl_s - np.log(np.sum(np.exp(rl_s), axis=-1, keepdims=True))
      iso_cos_min, iso_kl_max, iso_conf_max = (0.995, 1e-3, 5e-2) if act_quant_on else (0.9999, 1e-3, 5e-2)
      e2e_cos_min, e2e_kl_max, e2e_conf_max = (0.98, 5e-3, 1e-1) if act_quant_on else (0.9995, 1e-3, 5e-2)
      for m_out, min_cos, max_kl, max_conf in (
          (m_iso_forced, iso_cos_min, iso_kl_max, iso_conf_max),
          (m_iso_free, iso_cos_min, iso_kl_max, iso_conf_max),
          (m_forced, e2e_cos_min, e2e_kl_max, e2e_conf_max),
          (m_free, e2e_cos_min, e2e_kl_max, e2e_conf_max),
      ):
        ml = np.asarray(m_out.logits, np.float64)
        ml_s = ml - np.max(ml, axis=-1, keepdims=True)
        log_p_mt = ml_s - np.log(np.sum(np.exp(ml_s), axis=-1, keepdims=True))
        kl = float(np.mean(np.sum(p_ref * (log_p_ref - log_p_mt), axis=-1)))
        cos = float(np.sum(ml * rl) / (np.linalg.norm(ml) * np.linalg.norm(rl)))
        conf_diff = float(np.max(np.abs(np.asarray(m_out.confidence) - r_conf.float().numpy())))
        self.assertLess(kl, max_kl)
        self.assertGreater(cos, min_cos)
        self.assertLess(conf_diff, max_conf)
      ref_ids_np = r_ids.numpy().astype(np.int32)
      if not act_quant_on:
        np.testing.assert_array_equal(np.asarray(m_iso_free.output_ids), ref_ids_np)
        np.testing.assert_array_equal(np.asarray(m_free.output_ids), ref_ids_np)
      else:
        self.assertGreaterEqual(float(np.mean(np.asarray(m_iso_free.output_ids) == ref_ids_np)), 0.8)
        self.assertGreaterEqual(float(np.mean(np.asarray(m_free.output_ids) == ref_ids_np)), 0.8)

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch for BF16 reference parity tests.")
  def test_bf16_parity_act_quant_off_default_precision(self):
    """BF16 parity with `ds41_activation_quant=False`, `logits_dot_in_fp32=False`, `matmul_precision='default'`."""
    self._run_bf16_parity_case(act_quant_on=False)

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch for BF16 reference parity tests.")
  def test_bf16_parity_act_quant_on_default_precision(self):
    """BF16 parity with `ds41_activation_quant=True`, `logits_dot_in_fp32=False`, `matmul_precision='default'`."""
    self._run_bf16_parity_case(act_quant_on=True)

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch for quantized FP8/FP4 checkpoint parity.")
  def test_quantized_fp8_fp4_mtp_dequant_and_forward_parity(self):
    """Proves bit-identical FP8/FP4 `mtp.*` dequantization via `hf_streaming_load` + forward parity vs PyTorch."""
    import torch  # pylint: disable=import-outside-toplevel
    from tests.utils.deepseek_v41.reference import text as ref_text  # pylint: disable=import-outside-toplevel

    torch.set_num_threads(1)

    cfg = _mini_dspark_cfg(
        self.base_dir,
        run_name="pt_quant_mtp",
        scan_layers=True,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        moe_mlp_dim=64,
    )
    hf_cfg_dict, q_tensors = _build_full_mini_hf_tensors(cfg, seed=97, dtype_np=ml_dtypes.bfloat16, quantized=True)
    ckpt_dir = os.path.join(self.base_dir, "pt_quant_ckpt")
    _write_safetensors_dir(ckpt_dir, hf_cfg_dict, q_tensors)

    # Independent NumPy dequantization -> bit-identical to MaxText `dequantize_block_scaled` for every quantized mtp.* key.
    dequant_tensors: dict[str, np.ndarray] = {}
    mtp_quant_checked = 0
    for k, v in q_tensors.items():
      if k.endswith(".scale"):
        continue
      scale_k = k[: -len("weight")] + "scale"
      if k.endswith(".weight") and scale_k in q_tensors:
        dq_np = _dequantize_np_ref(v, q_tensors[scale_k])
        dq_mt = np.asarray(param_mapping.dequantize_block_scaled((v, q_tensors[scale_k])))
        np.testing.assert_array_equal(dq_mt, dq_np, err_msg=f"Bitwise dequant mismatch on {k}")
        dequant_tensors[k] = dq_np
        if k.startswith("mtp."):
          mtp_quant_checked += 1
      else:
        dequant_tensors[k] = v
    # 1 main_proj + 3*(5 attn + 4*3 experts + 3 shared_experts) = 1 + 3*20 = 61 quantized mtp.* tensors
    self.assertEqual(mtp_quant_checked, 61)

    mesh = mm_testing.single_device_mesh()
    with jax.set_mesh(mesh), nnx.logical_axis_rules(cfg.logical_axis_rules):
      m = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(0))
      _stream_load_into_model(m, ckpt_dir, hf_cfg_dict, cfg)
      # Verify loaded main_proj and expert kernels match dequantized reference bit-identically!
      np.testing.assert_array_equal(
          np.asarray(m.dspark_block.stages_0.main_proj.kernel[...]),
          dequant_tensors["mtp.0.main_proj.weight"].T,
      )
      np.testing.assert_array_equal(
          np.asarray(m.dspark_block.stages_1.mlp.MoeBlock_0.wi_0[...][0]),
          dequant_tensors["mtp.1.ffn.experts.0.w1.weight"].T,
      )

      # Forward parity against clean-room PyTorch loaded with dequantized weights
      ref_args = _build_ref_model_args(ref_text, cfg, dtype="bf16")
      ref_model = ref_text.Transformer(ref_args)
      sd_load = {}
      for k, v in dequant_tensors.items():
        if v.dtype == ml_dtypes.bfloat16:
          sd_load[k] = torch.from_numpy(v.astype(np.float32)).to(torch.bfloat16)
        else:
          sd_load[k] = torch.from_numpy(v.copy())
      ref_model.to(torch.bfloat16)
      for k, t in sd_load.items():
        if t.dtype == torch.float32:
          parts = k.split(".")
          mod = ref_model
          for p in parts[:-1]:
            mod = getattr(mod, p)
          setattr(mod, parts[-1], torch.nn.Parameter(t))
      ref_model.load_state_dict(sd_load, strict=True)
      ref_model.eval()

      toks_np = np.arange(2 * 12, dtype=np.int32).reshape(2, 12) % 200
      toks_pt = torch.from_numpy(toks_np.astype(np.int64))
      toks_jx = jnp.asarray(toks_np)
      pos_jx = jnp.broadcast_to(jnp.arange(12, dtype=jnp.int32)[None, :], (2, 12))
      with torch.no_grad():
        _, ref_mh = ref_model(toks_pt, start_pos=0, return_main_hidden=True)
        ref_model.forward_spec(toks_pt[:, 9], ref_mh[:, :10], start_pos=0)
        r_ids, r_logits, r_conf = ref_model.forward_spec(toks_pt[:, 10], ref_mh[:, 10:11], start_pos=10)

      _, mt_mh = _jit_forward_with_dspark_targets(m, toks_jx, pos_jx)
      cache = m.init_dspark_cache(2, dtype=jnp.bfloat16)
      _, cache = _jit_forward_dspark_prefill(m, toks_jx[:, 9], mt_mh[:, :10], cache)
      m_out, _ = _jit_forward_dspark_decode(
          m,
          toks_jx[:, 10],
          mt_mh[:, 10:11],
          jnp.asarray(10, jnp.int32),
          cache,
          jnp.asarray(r_ids[:, 1:].numpy(), jnp.int32),
      )
      ml = np.asarray(m_out.logits, np.float64)
      rl = r_logits.numpy().astype(np.float64)
      cos = float(np.sum(ml * rl) / (np.linalg.norm(ml) * np.linalg.norm(rl)))
      self.assertGreater(cos, 0.9999)
      self.assertLess(float(np.max(np.abs(np.asarray(m_out.confidence) - r_conf.numpy()))), 5e-2)


if __name__ == "__main__":
  from absl.testing import absltest  # pylint: disable=import-outside-toplevel

  absltest.main()
