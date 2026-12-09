# Copyright 2023-2026 Google LLC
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

"""Invariants every decoder layer has to satisfy, checked one layer at a time.

`DecoderLayerModelModeTest` — a layer must attend in the mode it is called with, not
the one it was built in. Under NNX a model object is built once and reused across
modes: MaxEngine builds it in PREFILL and then passes MODEL_MODE_AUTOREGRESSIVE per
call while decoding. A layer that forwards its construction-time `self.model_mode` to
attention instead of the `model_mode` argument therefore runs the prefill KV-cache path
during decode and produces wrong tokens from the first generated one, with no error
anywhere. The check stops at the attention boundary and asserts on the mode that
arrives there, so it stays cheap and does not depend on any particular attention
implementation.

`DecoderLayerShardModeTest` — a layer must produce the same activations under both
shard modes. Under `shard_mode=auto` a missing sharding annotation costs nothing:
GSPMD infers a layout. Under `shard_mode=explicit` the same omission is a hard
`ShardingTypeError`, because JAX type-checks the sharding of every operation, so each
layer has to hand its sub-modules an `out_sharding` (and, for the MLP, an
`intermediate_sharding`) rather than rely on inference. A regression shows up either as
an exception from the explicit run or as a numerical difference, which is what a wrong
— as opposed to merely absent — annotation produces. Only the layers already on the
explicit-sharding allowlist in `configs/types.py` are listed.
"""

import os
import sys
import unittest
from unittest import mock

# A single-device mesh shards nothing, so the shard-mode tests below would pass even
# with every annotation removed. Ask XLA for eight host devices before JAX initializes
# its backend so the fsdp axis actually splits the activations.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

# pylint: disable=wrong-import-position
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning

from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE, MODEL_MODE_PREFILL, MODEL_MODE_TRAIN, ShardMode
from maxtext.configs import pyconfig
from maxtext.layers import attention_mla, attentions, nnx_decoders
from maxtext.models import deepseek, gemma, gemma2, gemma3, gpt3, gpt_oss, llama2, mistral, mixtral, qwen2, qwen3
from maxtext.models import qwen3_custom
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path

# pylint: enable=wrong-import-position

# Config knobs shared by every family; small enough that construction is the only cost.
_COMMON = {
    "base_emb_dim": 64,
    "base_mlp_dim": 64,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 4,
    "base_num_decoder_layers": 3,
    "vocab_size": 64,
    "max_prefill_predict_length": 8,
    "max_target_length": 16,
    "per_device_batch_size": 1,
    "scan_layers": False,
    "attention": "dot_product",
    "sparse_matmul": False,
    "dtype": "float32",
    "weight_dtype": "float32",
    "enable_checkpointing": False,
    "skip_jax_distributed_system": True,
}

_DEEPSEEK = {
    "model_name": "deepseek3-test",
    "override_model_config": True,
    "mla_naive_kvcache": False,
    "first_num_dense_layers": 1,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "shared_experts": 1,
}

# Each entry is (case name, layer class, extra config, extra constructor kwargs).
_LAYERS = [
    ("deepseek_dense", deepseek.DeepSeekDenseLayer, _DEEPSEEK, {}),
    ("deepseek_moe", deepseek.DeepSeekMoELayer, _DEEPSEEK, {}),
    ("llama2", llama2.LlamaDecoderLayer, {}, {}),
    ("mistral", mistral.MistralDecoderLayer, {"decoder_block": "mistral"}, {}),
    ("gemma", gemma.GemmaDecoderLayer, {"decoder_block": "gemma"}, {}),
    ("gemma2", gemma2.Gemma2DecoderLayer, {"decoder_block": "gemma2"}, {}),
    ("qwen2", qwen2.Qwen2DecoderLayer, {"decoder_block": "qwen2"}, {"quant": None}),
    ("qwen3", qwen3.Qwen3DecoderLayer, {"decoder_block": "qwen3"}, {"quant": None}),
]

# Gemma 3 reads per-layer attention settings (the local/global pattern, rope scaling)
# off the named model config, so it cannot run under the placeholder "default" name.
# head_dim is pinned so it does not inherit the real 4b value and make the pass costly.
_GEMMA3 = {
    "model_name": "gemma3-4b",
    "override_model_config": True,
    "decoder_block": "gemma3",
    "head_dim": 16,
}

# With the TPU kernels off the sparse path lowers to ragged_dot, which runs on CPU.
_GPT_OSS = {
    "decoder_block": "gpt_oss",
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "base_moe_mlp_dim": 64,
    "sparse_matmul": True,
    "megablox": False,
    "use_tokamax_gmm": False,
}

# Qwen3-Next interleaves GatedDeltaNet layers with one full-attention layer per cycle,
# each followed by a routed MoE with a gated shared expert. Tensor parallelism next to
# fsdp puts the residual stream's `embed` on `tensor` while the MoE weights keep `embed`
# on `fsdp`, so every contraction in the block needs an explicit out_sharding; the
# default fsdp-only mesh never exercises that. With the TPU kernels off the sparse path
# lowers to ragged_dot, which runs on CPU.
_QWEN3_NEXT_TP = {
    "model_name": "qwen3-next-80b-a3b",
    "override_model_config": True,
    "head_dim": 16,
    "base_moe_mlp_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "gdn_num_key_heads": 2,
    "gdn_num_value_heads": 4,
    "gdn_key_head_dim": 16,
    "gdn_value_head_dim": 16,
    # Smaller than the default 64, which would pad the 16-token sequence to a whole chunk.
    "gdn_chunk_size": 8,
    "sparse_matmul": True,
    "megablox": False,
    "use_tokamax_gmm": False,
    "ici_tensor_parallelism": 2,
}

# Layers onboarded to explicit sharding, as (name, layer class, config, ctor kwargs).
_SHARD_MODE_LAYERS = [
    ("gemma", gemma.GemmaDecoderLayer, {"decoder_block": "gemma"}, {}),
    ("gemma2", gemma2.Gemma2DecoderLayer, {"decoder_block": "gemma2"}, {}),
    ("gemma3", gemma3.Gemma3DecoderLayer, _GEMMA3, {}),
    ("gemma3_scannable_block", gemma3.Gemma3ScannableBlock, _GEMMA3, {}),
    ("gpt3", gpt3.Gpt3DecoderLayer, {"decoder_block": "gpt3", "fused_qkv": False}, {}),
    ("gpt3_fused_qkv", gpt3.Gpt3DecoderLayer, {"decoder_block": "gpt3", "fused_qkv": True}, {}),
    ("gpt_oss", gpt_oss.GptOssDecoderLayer, _GPT_OSS, {"attention_type": attentions.AttentionType.GLOBAL}),
    ("gpt_oss_scannable_block", gpt_oss.GptOssScannableBlock, _GPT_OSS, {}),
    # Layer 0 is a GatedDeltaNet layer and layer 3 closes the 4-layer cycle with full attention.
    ("qwen3_next_linear_attention_tp", qwen3.Qwen3NextDecoderLayer, _QWEN3_NEXT_TP, {"layer_idx": 0, "quant": None}),
    ("qwen3_next_full_attention_tp", qwen3.Qwen3NextDecoderLayer, _QWEN3_NEXT_TP, {"layer_idx": 3, "quant": None}),
]

_MIXTRAL = {
    "decoder_block": "mixtral",
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "base_moe_mlp_dim": 64,
}

# The custom attention projects to attention_output_dim, which feeds the MoE block. Matching it to the
# embedding dim lets an attention stub return an output shaped like its input.
_QWEN3_CUSTOM_MOE = {
    "decoder_block": "qwen3_custom_moe",
    "attention_output_dim": 64,
    "moe_expert_input_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "base_moe_mlp_dim": 64,
}

# Single-layer decoder classes for the scanned KV-cache test, as (name, layer class, config, ctor kwargs).
# DeepSeek's layers are left out: they do not hand the KV cache to their attention at all, scanned or not.
_SCANNED_KV_CACHE_LAYERS = [case for case in _LAYERS if not issubclass(case[1], deepseek.DeepSeekGenericLayer)] + [
    ("gemma3", gemma3.Gemma3DecoderLayer, _GEMMA3, {}),
    ("gpt3", gpt3.Gpt3DecoderLayer, {"decoder_block": "gpt3", "fused_qkv": False}, {}),
    ("mixtral", mixtral.MixtralDecoderLayer, _MIXTRAL, {}),
    ("nnx_decoder_layer", nnx_decoders.NNXDecoderLayer, {}, {}),
    ("qwen3_custom_moe", qwen3_custom.Qwen3CustomMoeDecoderLayer, _QWEN3_CUSTOM_MOE, {"quant": None}),
]


def _mesh(cfg):
  """Builds the mesh over every available device.

  ici_fsdp_parallelism keeps its base.yml default of -1, so the fsdp axis absorbs
  however many devices the host has. Pinning the ICI axes instead would fix the mesh
  at one device and fail everywhere except a single-device runner.

  Args:
    cfg: Model config.

  Returns:
    The device mesh.
  """
  return jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)


class _StopAtAttention(Exception):
  """Raised by the spy so the forward pass ends once the mode has been observed."""


class DecoderLayerModelModeTest(parameterized.TestCase):
  """Every decoder layer must forward the call-time model_mode to its attention."""

  def _mode_seen_by_attention(self, layer_cls, extra_config, ctor_kwargs, build_mode, call_mode):
    """Builds a layer in one mode and calls it in another.

    Args:
      layer_cls: Decoder layer class to instantiate.
      extra_config: Config overrides this family needs, on top of _COMMON.
      ctor_kwargs: Extra constructor arguments this family requires.
      build_mode: Model mode the layer is constructed with.
      call_mode: Model mode the layer is called with.

    Returns:
      The model mode that reached the attention module.
    """
    cfg = pyconfig.initialize([sys.argv[0], get_test_config_path()], **(_COMMON | extra_config))
    mesh = _mesh(cfg)
    seen = []

    def spy(_self, *args, **kwargs):
      # model_mode is the 5th positional parameter of Attention.__call__, but every
      # in-tree caller passes it by keyword. Accept both so the spy is not brittle.
      seen.append(kwargs.get("model_mode", args[4] if len(args) > 4 else None))
      raise _StopAtAttention()

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), mesh:
      layer = layer_cls(
          config=cfg,
          model_mode=build_mode,
          mesh=mesh,
          rngs=nnx.Rngs(params=0, dropout=0),
          **ctor_kwargs,
      )
      batch = cfg.micro_batch_size_to_train_on
      inputs = jnp.zeros((batch, 1, cfg.emb_dim), dtype=jnp.float32)
      positions = jnp.zeros((batch, 1), dtype=jnp.int32)
      segment_ids = jnp.ones((batch, 1), dtype=jnp.int32)
      with (
          mock.patch.object(attentions.Attention, "__call__", spy),
          mock.patch.object(attention_mla.MLA, "__call__", spy),
      ):
        try:
          layer(inputs, segment_ids, positions, True, call_mode)
        except _StopAtAttention:
          pass

    self.assertEqual(len(seen), 1, f"expected exactly one attention call, saw {len(seen)}")
    return seen[0]

  @parameterized.named_parameters(*_LAYERS)
  def test_decode_call_overrides_prefill_construction(self, layer_cls, extra_config, ctor_kwargs):
    """Checks a layer built for prefill and called for decode, as MaxEngine does."""
    seen = self._mode_seen_by_attention(
        layer_cls,
        extra_config,
        ctor_kwargs,
        MODEL_MODE_PREFILL,
        MODEL_MODE_AUTOREGRESSIVE,
    )
    self.assertEqual(
        seen,
        MODEL_MODE_AUTOREGRESSIVE,
        "attention ran in the layer's construction-time mode; decode would use the prefill KV-cache path",
    )

  @parameterized.named_parameters(*_LAYERS)
  def test_prefill_call_overrides_decode_construction(self, layer_cls, extra_config, ctor_kwargs):
    """Checks the reverse direction, so a layer cannot pass by hardcoding either mode."""
    seen = self._mode_seen_by_attention(
        layer_cls,
        extra_config,
        ctor_kwargs,
        MODEL_MODE_AUTOREGRESSIVE,
        MODEL_MODE_PREFILL,
    )
    self.assertEqual(
        seen,
        MODEL_MODE_PREFILL,
        "attention ran in the layer's construction-time mode",
    )


class DecoderLayerShardModeTest(parameterized.TestCase):
  """Auto and explicit shard modes must agree on every onboarded decoder layer."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 2:
      self.skipTest(
          "needs at least 2 devices for the mesh to shard anything; "
          "set XLA_FLAGS=--xla_force_host_platform_device_count=8"
      )

  def _forward(self, layer_cls, extra_config, ctor_kwargs, shard_mode):
    """Builds one decoder layer in the given shard mode and runs a single forward pass.

    The rng seeds are fixed so both modes initialize identical weights; any difference
    in the returned activations is then attributable to the sharding annotations.

    Args:
      layer_cls: Decoder layer class to instantiate.
      extra_config: Config overrides this family needs, on top of _COMMON.
      ctor_kwargs: Extra constructor arguments this family requires.
      shard_mode: Either "auto" or "explicit".

    Returns:
      The layer output as a numpy array.
    """
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **(_COMMON | extra_config | {"shard_mode": shard_mode}),
    )
    # Not _mesh(): explicit sharding needs the mesh axes typed Explicit rather than Auto,
    # which only the config-driven constructor does.
    mesh = maxtext_utils.get_mesh_from_config(cfg)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      layer = layer_cls(
          config=cfg,
          mesh=mesh,
          model_mode=MODEL_MODE_TRAIN,
          rngs=nnx.Rngs(params=0, dropout=0),
          **ctor_kwargs,
      )
      # Lay the parameters out by their logical axes, as training does. Construction
      # alone leaves them replicated, which hides any clash between a weight's sharding
      # and the activation it is contracted with.
      graphdef, state = nnx.split(layer)
      state = jax.tree.map(jax.device_put, state, sharding.nnx_construct_named_sharding(state, mesh))
      layer = nnx.merge(graphdef, state)
      batch = cfg.micro_batch_size_to_train_on
      length = cfg.max_target_length
      inputs = jnp.reshape(
          jnp.arange(batch * length * cfg.emb_dim, dtype=jnp.float32) / (batch * length * cfg.emb_dim),
          (batch, length, cfg.emb_dim),
      )
      positions = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (batch, length))
      segment_ids = jnp.ones((batch, length), dtype=jnp.int32)
      # Gemma3ScannableBlock returns the bare activations outside the scan path, while
      # the single-layer classes always return an (output, kv_cache) pair.
      # Jitted so the layer is not dispatched op by op across the mesh; explicit-mode
      # sharding type errors are raised while tracing, so they still surface here.
      output = nnx.jit(lambda lyr, x, seg, pos: lyr(x, seg, pos, True, MODEL_MODE_TRAIN))(
          layer, inputs, segment_ids, positions
      )
      if isinstance(output, tuple):
        output = output[0]

    return np.asarray(jax.device_get(output))

  @parameterized.named_parameters(*_SHARD_MODE_LAYERS)
  def test_explicit_matches_auto(self, layer_cls, extra_config, ctor_kwargs):
    """The explicit run must both succeed and reproduce the auto-mode activations."""
    auto_out = self._forward(layer_cls, extra_config, ctor_kwargs, "auto")
    explicit_out = self._forward(layer_cls, extra_config, ctor_kwargs, "explicit")

    self.assertEqual(auto_out.shape, explicit_out.shape)
    np.testing.assert_allclose(
        explicit_out,
        auto_out,
        rtol=1e-5,
        atol=1e-5,
        err_msg="explicit shard mode changed the layer output; an out_sharding is wrong, not just missing",
    )

  @parameterized.named_parameters(*_SHARD_MODE_LAYERS)
  def test_explicit_shard_mode_is_accepted_by_config(self, layer_cls, extra_config, ctor_kwargs):
    """Every onboarded decoder must be on the explicit-sharding allowlist in configs/types.py."""
    del layer_cls, ctor_kwargs
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **(_COMMON | extra_config | {"shard_mode": "explicit"}),
    )
    self.assertEqual(cfg.shard_mode, ShardMode.EXPLICIT)


class DecoderLayerScannedKvCacheTest(parameterized.TestCase):
  """With scan_layers=True, a decoder layer must still return the KV cache its attention returns.

  When vLLM serves a scanned model, the decoder statically unrolls the scanned layers, passes each
  layer its own `kv_cache` and stores the cache the layer returns for the next step. A layer that
  returns None there drops every cache update: the first token, computed in the same attention call
  that writes the prompt's keys and values, is still right, but every later token attends to a stale
  cache and decoding degenerates.
  """

  @parameterized.named_parameters(*_SCANNED_KV_CACHE_LAYERS)
  def test_scanned_layer_returns_attention_kv_cache(self, layer_cls, extra_config, ctor_kwargs):
    cfg = pyconfig.initialize([sys.argv[0], get_test_config_path()], **(_COMMON | extra_config | {"scan_layers": True}))
    mesh = _mesh(cfg)
    updated_kv_cache = jnp.full((2, 3), 7.0)

    def spy(_self, inputs_q, *args, **kwargs):
      del args, kwargs
      return jnp.zeros_like(inputs_q), updated_kv_cache

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), mesh:
      layer = layer_cls(
          config=cfg,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          mesh=mesh,
          rngs=nnx.Rngs(params=0, dropout=0),
          **ctor_kwargs,
      )
      batch = cfg.micro_batch_size_to_train_on
      inputs = jnp.zeros((batch, 1, cfg.emb_dim), dtype=jnp.float32)
      positions = jnp.zeros((batch, 1), dtype=jnp.int32)
      segment_ids = jnp.ones((batch, 1), dtype=jnp.int32)
      with (
          mock.patch.object(attentions.Attention, "__call__", spy),
          mock.patch.object(gpt3.Gpt3MultiHeadAttention, "__call__", spy),
      ):
        _, kv_cache = layer(inputs, segment_ids, positions, True, MODEL_MODE_AUTOREGRESSIVE, kv_cache=jnp.zeros((2, 3)))

    self.assertIs(kv_cache, updated_kv_cache, "the scanned layer dropped the KV cache returned by its attention")


if __name__ == "__main__":
  unittest.main()
