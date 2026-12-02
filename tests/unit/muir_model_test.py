# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: disable=missing-function-docstring
"""Config, layer, sharding, and full-model tests for Muir in MaxText."""

import sys

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from maxtext.common.common_types import DecoderBlockType
from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.common.common_types import MODEL_MODE_PREFILL
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.configs import types as pydantic_types
from maxtext.layers.attention_muir import MuirAttention
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path
import numpy as np


def _muir_config(model_name: str = "muir-1.3b", **overrides):
  kwargs = {
      "run_name": "muir_model_test",
      "model_name": model_name,
      "override_model_config": True,
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "max_target_length": 32,
      "per_device_batch_size": 1,
      "hardware": "cpu",
  }
  kwargs.update(overrides)
  return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


def _toy_muir_config(**overrides):
  base = {
      "base_emb_dim": 128,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 4,
      "head_dim": 32,
      "base_mlp_dim": 256,
      "base_num_decoder_layers": 2,
      "vocab_size": 128,
      "muir_chunk_size": 16,
      "muir_rank_fb": 16,
      "muir_rank_gwq": 32,
      "dtype": "float32",
      "weight_dtype": "float32",
      "max_target_length": 32,
      "max_prefill_predict_length": 16,
      "per_device_batch_size": 1,
      "scan_layers": False,
      "remat_policy": "none",
  }
  base.update(overrides)
  return _muir_config("muir-1.3b", **base)


class MuirConfigAndModelTest(absltest.TestCase):
  """Tests Muir 1.3B config, attention semantics, sharding, and forward/backward."""

  def test_muir_1p3b_config_loads_and_computes_tflops(self):
    cfg = _muir_config("muir-1.3b")
    self.assertEqual(cfg.decoder_block, DecoderBlockType.MUIR)
    self.assertEqual(cfg.base_num_decoder_layers, 24)
    self.assertEqual(cfg.base_emb_dim, 2048)
    self.assertEqual(cfg.base_num_query_heads, 16)
    self.assertEqual(cfg.base_mlp_dim, 7680)
    total_tflops, weight_tflops, attn_tflops = maxtext_utils.calculate_tflops_training_per_device(cfg, log=False)
    self.assertGreater(weight_tflops, 0.0)
    self.assertGreater(attn_tflops, 0.0)
    self.assertAlmostEqual(total_tflops, weight_tflops + attn_tflops, places=5)

    with self.assertRaisesRegex(ValueError, "context parallelism"):
      _toy_muir_config(ici_context_parallelism=2)

    # RLConfig loads base.yml (which includes muir_* keys) with extra="forbid".
    rl_cfg = pydantic_types.RLConfig(muir_chunk_size=256, muir_backend="auto")
    self.assertEqual(rl_cfg.muir_chunk_size, 256)

  def test_muir_attention_zero_init_gain_padding_and_streaming_carry(self):
    attn = MuirAttention(
        emb_dim=128,
        num_heads=2,
        head_dim=64,
        num_layers=2,
        chunk_size=16,
        conv_kernel_size=4,
        rank_fb=16,
        rank_gwq=32,
        backend="jax_chunkwise",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    # Query-gain up-projection initializes to zeros so step-0 gamma == 1.
    np.testing.assert_array_equal(attn.gate_up_q.kernel.get_value(), 0.0)

    x = jax.random.normal(jax.random.PRNGKey(1), (2, 20, 128), dtype=jnp.float32)
    out_full, cache_full = attn(x, model_mode=MODEL_MODE_PREFILL, output_final_state=True)
    assert cache_full is not None

    # Streaming prefill (16 tokens) + 4 single-token decode steps must match.
    out_pre, cache = attn(x[:, :16, :], model_mode=MODEL_MODE_PREFILL, output_final_state=True)
    dec_outs = []
    for t in range(16, 20):
      assert cache is not None
      conv_s, rec_s = cache
      out_t, cache = attn(
          x[:, t : t + 1, :],
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          conv_state=conv_s,
          recurrent_state=rec_s,
          output_final_state=True,
      )
      dec_outs.append(out_t)
    out_stream = jnp.concatenate([out_pre] + dec_outs, axis=1)
    np.testing.assert_allclose(out_stream, out_full, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache[1], cache_full[1], rtol=1e-4, atol=1e-4)

    # Trailing padding (decoder_segment_ids == 0) preserves prefix and state.
    x_pad = jnp.concatenate([x, jax.random.normal(jax.random.PRNGKey(2), (2, 8, 128))], axis=1)
    seg_ids = jnp.concatenate(
        [
            jnp.ones((2, 20), dtype=jnp.int32),
            jnp.zeros((2, 8), dtype=jnp.int32),
        ],
        axis=1,
    )
    out_pad, cache_pad = attn(
        x_pad,
        decoder_segment_ids=seg_ids,
        model_mode=MODEL_MODE_PREFILL,
        output_final_state=True,
    )
    assert cache_pad is not None
    np.testing.assert_allclose(out_pad[:, :20, :], out_full, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache_pad[1], cache_full[1], rtol=1e-4, atol=1e-4)

    # Packed documents (decoder_segment_ids transitioning 1 -> 2) reset both
    # ShortConv taps and fast-weight state so Doc2 matches standalone execution.
    seg_packed = jnp.concatenate(
        [
            jnp.ones((2, 10), dtype=jnp.int32),
            jnp.full((2, 10), 2, dtype=jnp.int32),
            jnp.zeros((2, 8), dtype=jnp.int32),
        ],
        axis=1,
    )
    out_packed, cache_packed = attn(
        x_pad,
        decoder_segment_ids=seg_packed,
        model_mode=MODEL_MODE_PREFILL,
        output_final_state=True,
    )
    out_doc2_only, cache_doc2_only = attn(
        x[:, 10:20, :],
        model_mode=MODEL_MODE_PREFILL,
        output_final_state=True,
    )
    assert cache_packed is not None and cache_doc2_only is not None
    np.testing.assert_allclose(out_packed[:, 10:20, :], out_doc2_only, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache_packed[1], cache_doc2_only[1], rtol=1e-4, atol=1e-4)

  @staticmethod
  def _loss_and_grad(model, tok, pos):
    @nnx.jit
    def _step(m, t, p):
      def loss_fn(mod):
        logits = mod(t, p, model_mode=MODEL_MODE_TRAIN, enable_dropout=False)
        return jnp.mean(logits.astype(jnp.float32) ** 2)

      return nnx.value_and_grad(loss_fn)(m)

    return _step(model, tok, pos)

  def test_full_model_fp32_backend_parity(self):
    devices = jax.devices()[:1]
    tok128 = (jnp.arange(128, dtype=jnp.int32).reshape(1, 128) % 97) + 1
    pos128 = jnp.arange(128, dtype=jnp.int32)[None, :]
    common = {
        "base_num_decoder_layers": 1,
        "head_dim": 128,
        "base_emb_dim": 256,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "muir_chunk_size": 128,
        "max_target_length": 128,
    }

    cfg_seq = _toy_muir_config(muir_backend="jax_sequential", **common)
    cfg_chk = _toy_muir_config(muir_backend="jax_chunkwise", **common)
    cfg_pl = _toy_muir_config(muir_backend="pl_chunkwise", **common)

    m_seq = model_creation_utils.from_config(cfg_seq, devices=devices, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(42))
    m_chk = model_creation_utils.from_config(cfg_chk, devices=devices, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(42))
    m_pl = model_creation_utils.from_config(cfg_pl, devices=devices, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(42))

    l_seq, g_seq = self._loss_and_grad(m_seq, tok128, pos128)
    l_chk, g_chk = self._loss_and_grad(m_chk, tok128, pos128)
    l_pl, g_pl = self._loss_and_grad(m_pl, tok128, pos128)

    np.testing.assert_allclose(l_chk, l_seq, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(l_pl, l_seq, rtol=3e-3, atol=3e-3)
    for a, b in zip(jax.tree.leaves(g_chk), jax.tree.leaves(g_seq)):
      np.testing.assert_allclose(a, b, rtol=5e-4, atol=5e-4)
    for a, b in zip(jax.tree.leaves(g_pl), jax.tree.leaves(g_seq)):
      np.testing.assert_allclose(a, b, rtol=8e-3, atol=8e-3)

  def test_full_model_bf16_backend_parity(self):
    # Production dtype="bfloat16" (high_prec=False 2-limb MXU path) parity.
    devices = jax.devices()[:1]
    tok128 = (jnp.arange(128, dtype=jnp.int32).reshape(1, 128) % 97) + 1
    pos128 = jnp.arange(128, dtype=jnp.int32)[None, :]
    common = {
        "base_num_decoder_layers": 1,
        "dtype": "bfloat16",
        "head_dim": 128,
        "base_emb_dim": 256,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "muir_chunk_size": 128,
        "max_target_length": 128,
    }

    cfg_bf16_seq = _toy_muir_config(muir_backend="jax_sequential", **common)
    cfg_bf16_pl = _toy_muir_config(muir_backend="pl_chunkwise", **common)
    m_bf16_seq = model_creation_utils.from_config(
        cfg_bf16_seq,
        devices=devices,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(42),
    )
    m_bf16_pl = model_creation_utils.from_config(
        cfg_bf16_pl,
        devices=devices,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(42),
    )
    l_bf16_seq, g_bf16_seq = self._loss_and_grad(m_bf16_seq, tok128, pos128)
    l_bf16_pl, g_bf16_pl = self._loss_and_grad(m_bf16_pl, tok128, pos128)
    np.testing.assert_allclose(l_bf16_pl, l_bf16_seq, rtol=3e-2, atol=3e-2)
    for a, b in zip(jax.tree.leaves(g_bf16_pl), jax.tree.leaves(g_bf16_seq)):
      np.testing.assert_allclose(
          a.astype(jnp.float32),
          b.astype(jnp.float32),
          rtol=5e-2,
          atol=5e-2,
      )

  def test_full_model_sharding_and_scan_parity(self):
    # Multi-device (FSDP=2, TP=2) scan_layers=True under AUTO and EXPLICIT.
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Needs >= 4 devices to exercise FSDP=2, TP=2 sharding.")

    tokens = (jnp.arange(64, dtype=jnp.int32).reshape(2, 32) % 97) + 1
    positions = jnp.broadcast_to(jnp.arange(32, dtype=jnp.int32), (2, 32))

    for shard_mode in ("auto", "explicit"):
      with self.subTest(shard_mode=shard_mode):
        cfg_sharded = _toy_muir_config(
            muir_backend="jax_chunkwise",
            scan_layers=True,
            shard_mode=shard_mode,
            ici_fsdp_parallelism=2,
            ici_tensor_parallelism=2,
            per_device_batch_size=1,
        )
        m_sharded = model_creation_utils.from_config(
            cfg_sharded,
            devices=devices[:4],
            model_mode=MODEL_MODE_TRAIN,
            rngs=nnx.Rngs(7),
        )
        mesh = m_sharded.mesh
        tok_in, pos_in = tokens, positions
        with nn_partitioning.axis_rules(cfg_sharded.logical_axis_rules), jax.set_mesh(mesh):
          if shard_mode == "explicit":
            nnx.pop(m_sharded, nnx.RngState, nnx.RngCount)
            graphdef, state = nnx.split(m_sharded)
            state = jax.tree.map(
                jax.device_put,
                state,
                sharding.nnx_construct_named_sharding(state, mesh),
            )
            m_sharded = nnx.merge(graphdef, state)
            data_sharding = sharding.get_input_data_sharding(cfg_sharded, mesh)
            tok_in = jax.device_put(tokens, data_sharding)
            pos_in = jax.device_put(positions, data_sharding)
          loss_val, grads = self._loss_and_grad(m_sharded, tok_in, pos_in)
        self.assertTrue(bool(jnp.isfinite(loss_val)))
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(grads)))


if __name__ == "__main__":
  absltest.main()
