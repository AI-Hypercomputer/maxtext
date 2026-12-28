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

"""Helpers for m3 tests: reduced configs that keep a model small enough for CPU."""

import json
import os
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.configs import pyconfig
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.model_config import ModelConfig
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from tests.utils.test_helpers import get_test_config_path

# Shared tiny overrides for the Qwen3.8-Flash-Next / Qwen4 hybrid architecture family.
_QWEN3_8_TINY: dict[str, Any] = {
    "vocab_size": 256,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "hc_lowrank": 16,
    "shared_expert_intermediate_size": 32,
    "moe_intermediate_size": 32,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "gdn_chunk_size": 8,
    "mrope_section": (2, 1, 1),
    "indexer_n_heads": 2,
    "indexer_head_dim": 16,
    "indexer_budget": 8,
    "ple_embed_dim": 64,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 256,
    "make_ngram_vocab_size_divisible_by": 4,
    "split_ngram_parts": 4,
    "eos_token_id": 3,
}

# `ModelConfig` field overrides that shrink a registered preset to a CPU-sized model. `tiny_config` maps them to
# pyconfig keys through the family's `PYCONFIG_KEYS`, so both paths build the same shapes.
_TINY: dict[str, dict[str, Any]] = {
    "qwen3-0.6b": {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    },
    "qwen3-vl-2b": {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "mrope_section": (3, 3, 2),
        "vision_image_size": 32,
        "vision_hidden_size": 16,
        "vision_intermediate_size": 64,
        "vision_num_heads": 4,
        "vision_depth": 2,
        "vision_patch_size": 16,
        "vision_out_hidden_size": 64,
        "vision_num_position_embeddings": 64,
        "deepstack_visual_indexes": (1,),
    },
    "granite-3.0-1b-a400m": {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
    },
    "glm5.3-flash": {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 5,
        "first_k_dense_replace": 1,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "v_head_dim": 16,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 8,
        "index_kpool": 2,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "num_nextn_predict_layers": 0,
        "kda_implementation": "xla",
    },
    # 1 dense + 2 MoE layers, so both layer kinds and both scan runs exist; group-limited routing on.
    "deepseek3-tiny": {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 48,
        "moe_intermediate_size": 24,
        "num_hidden_layers": 3,
        "first_k_dense_replace": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 32,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "n_group": 4,
        "topk_group": 2,
    },
    "qwen3-30b-a3b": {
        "vocab_size": 256,
        "hidden_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_experts": 8,
        "num_experts_per_tok": 2,
    },
    "qwen3.8-flash-next": _QWEN3_8_TINY,
    "qwen4-35b-a3b": _QWEN3_8_TINY,
    "llama3.1-8b": {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    },
    "llama3.3-70b": {
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    },
}

TINY_MODEL_NAMES: tuple[str, ...] = tuple(sorted(_TINY))

# Settings that only exist in pyconfig (run flags), applied after the `_TINY` shapes.
_TINY_PYCONFIG: dict[str, dict[str, Any]] = {
    # Text-only (no vision tower): the decoder Qwen3-VL shares with Qwen3, at the same tiny width.
    "qwen3-vl-2b": {"use_multimodal": False},
    # `megablox` off because m3 does not run the legacy Megablox kernel that `base.yml` defaults to.
    "deepseek3-tiny": {"megablox": False},
    "qwen3-30b-a3b": {"megablox": False},
}


def tiny_model_config(model_name: str, **overrides: Any) -> ModelConfig:
  """The registered `model_name` preset at tiny scale; `overrides` (`ModelConfig` fields) are applied last."""
  return ModelConfig.from_model_name(model_name, **{**_TINY[model_name], **overrides})


def _tiny_pyconfig_argv(model_name: str, defaults: dict[str, Any], overrides: dict[str, Any]) -> tuple[str, ...]:
  """Formats `defaults`, `_TINY` shape overrides, `_TINY_PYCONFIG`, and `overrides` as `key=value` CLI args."""
  args = {
      **defaults,
      "model_name": model_name,
      "override_model_config": True,
      **_tiny_pyconfig_shapes(model_name),
      **_TINY_PYCONFIG.get(model_name, {}),
      **overrides,
  }
  return tuple(f"{k}={_fmt(v)}" for k, v in args.items())


def tiny_config(model_name: str, use_m3: bool = True, **overrides) -> pyconfig.HyperParameters:
  """A reduced `model_name` config. `overrides` are applied last, as `key=value` strings."""
  defaults = {
      "use_m3_model": use_m3,
      "scan_layers": False,
      "weight_dtype": "bfloat16",
      "per_device_batch_size": 1,
      "max_target_length": 32,
      "max_prefill_predict_length": 16,
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
  }
  return pyconfig.initialize(["", get_test_config_path(), *_tiny_pyconfig_argv(model_name, defaults, overrides)])


def tiny_pyconfig_args(model_name: str, **overrides: Any) -> tuple[str, ...]:
  """`key=value` CLI overrides that shrink `model_name` to its `_TINY` shape, with `overrides` applied last."""
  return _tiny_pyconfig_argv(model_name, {}, overrides)


def _tiny_pyconfig_shapes(model_name: str) -> dict[str, Any]:
  """The pyconfig keys that `_TINY[model_name]` changes, i.e. where the tiny preset differs from the full one."""
  if model_name not in _TINY:
    return {}
  full = ModelConfig.from_model_name(model_name).to_pyconfig_dict() or {}
  tiny = tiny_model_config(model_name).to_pyconfig_dict() or {}
  return {key: value for key, value in tiny.items() if full.get(key) != value}


def _fmt(value) -> str:
  if isinstance(value, bool):
    return str(value).lower()
  if value is None:
    return "null"
  if isinstance(value, (list, tuple)):
    return "[" + ",".join(json.dumps(v) if isinstance(v, str) else _fmt(v) for v in value) + "]"
  if isinstance(value, str) and not value:
    return '""'
  return str(value)


def flat_params(module: nnx.Module) -> dict[tuple, jax.Array]:
  """`{path: value}` for every `nnx.Param` in `module`."""
  return {path: var[...] for path, var in nnx.to_flat_state(nnx.state(module, nnx.Param))}


def serving_config(model_name: str = "qwen3-0.6b", **overrides) -> pyconfig.HyperParameters:
  """A reduced m3 config built the way the vLLM adapter builds its own, from `inference/vllm.yml`."""
  args = {
      "model_name": model_name,
      "use_m3_model": True,
      "override_model_config": True,
      "dtype": "float32",
      "weight_dtype": "float32",
      "skip_jax_distributed_system": True,
      "log_config": False,
      **_tiny_pyconfig_shapes(model_name),
      **_TINY_PYCONFIG.get(model_name, {}),
      **overrides,
  }
  return pyconfig.initialize(["", os.path.join(MAXTEXT_CONFIGS_DIR, "inference", "vllm.yml")], **args)


def serving_mesh(axis_names=m3_sharding.SERVING_MESH_AXIS_NAMES) -> Mesh:
  """The mesh `tpu-inference` builds for vLLM serving, over one device."""
  return Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(axis_names)), axis_names)


def reference_paged_attention(  # pylint: disable=too-many-positional-arguments
    mesh, q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution, attention_sink, sm_scale, *args, **kwargs
):
  """Stands in for `tpu-inference`'s ragged paged attention, for one request whose pages are contiguous.

  `kv_cache` is `[max_tokens, kv_heads, 2, head_dim]` and `kv_lens[0]` the request's length after this step, so
  the step's tokens are its last `q.shape[0]` positions.
  """
  del mesh, page_indices, cu_q_lens, distribution, attention_sink, args
  assert kwargs.pop("update_kv_cache") is True
  num_new, num_heads, _ = q.shape
  total = int(kv_lens[0])
  start = total - num_new
  kv_cache = kv_cache.at[start:total, :, 0].set(k).at[start:total, :, 1].set(v)
  groups = num_heads // k.shape[1]
  keys = jnp.repeat(kv_cache[:total, :, 0], groups, axis=1)
  values = jnp.repeat(kv_cache[:total, :, 1], groups, axis=1)
  scores = jnp.einsum("qhd,thd->hqt", q, keys) * sm_scale
  visible = jnp.arange(total)[None, :] <= (start + jnp.arange(num_new))[:, None]
  probs = jax.nn.softmax(jnp.where(visible[None], scores, -jnp.inf), axis=-1)
  return jnp.einsum("hqt,thd->qhd", probs, values), kv_cache


def reference_kv_caches(config, max_tokens: int = 16) -> list[jax.Array]:
  """Empty per-layer caches in the layout `reference_paged_attention` reads."""
  shape = (max_tokens, config.num_kv_heads, 2, config.head_dim)
  return [jnp.zeros(shape, config.dtype) for _ in range(config.num_decoder_layers)]
