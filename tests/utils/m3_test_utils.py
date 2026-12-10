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

import os

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.configs import pyconfig
from maxtext.m3.core import sharding as m3_sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from tests.utils.test_helpers import get_test_config_path

# The `base_*` keys are what the model YAMLs set; overriding the derived names
# (`emb_dim`, ...) is silently ignored by pyconfig.
_TINY = {
    "qwen3-0.6b": {
        "base_num_decoder_layers": 2,
        "base_emb_dim": 64,
        "base_mlp_dim": 128,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
    },
    # Text-only (no vision tower): the decoder Qwen3-VL shares with Qwen3, at the same tiny width.
    "qwen3-vl-2b": {
        "base_num_decoder_layers": 2,
        "base_emb_dim": 64,
        "base_mlp_dim": 128,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "use_multimodal": False,
    },
    # 1 dense + 2 MoE layers, so both layer kinds and both scan runs exist; group-limited routing on.
    # `megablox` off because m3 does not run the legacy Megablox kernel that `base.yml` defaults to.
    "deepseek3-tiny": {
        "base_num_decoder_layers": 3,
        "first_num_dense_layers": 1,
        "base_emb_dim": 64,
        "base_mlp_dim": 48,
        "base_moe_mlp_dim": 24,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 4,
        "vocab_size": 256,
        "q_lora_rank": 32,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_routing_groups": 4,
        "topk_routing_group": 2,
        "megablox": False,
    },
    # `megablox` off because m3 does not run the legacy Megablox kernel that `base.yml` defaults to.
    "qwen3-30b-a3b": {
        "base_num_decoder_layers": 2,
        "base_emb_dim": 64,
        "base_mlp_dim": 32,
        "base_moe_mlp_dim": 32,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "megablox": False,
    },
    "llama3.1-8b": {
        "base_num_decoder_layers": 2,
        "base_emb_dim": 64,
        "base_mlp_dim": 128,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
    },
    "llama3.3-70b": {
        "base_num_decoder_layers": 2,
        "base_emb_dim": 64,
        "base_mlp_dim": 128,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
    },
}


def tiny_config(model_name: str, use_m3: bool = True, **overrides) -> pyconfig.HyperParameters:
  """A reduced `model_name` config. `overrides` are applied last, as `key=value` strings."""
  args = {
      "model_name": model_name,
      "use_m3_model": use_m3,
      "scan_layers": False,
      "weight_dtype": "bfloat16",
      "per_device_batch_size": 1,
      "max_target_length": 32,
      "max_prefill_predict_length": 16,
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "override_model_config": True,
      **_TINY[model_name],
      **overrides,
  }
  return pyconfig.initialize(["", get_test_config_path()] + [f"{k}={_fmt(v)}" for k, v in args.items()])


def _fmt(value) -> str:
  return str(value).lower() if isinstance(value, bool) else str(value)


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
      **_TINY[model_name],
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
