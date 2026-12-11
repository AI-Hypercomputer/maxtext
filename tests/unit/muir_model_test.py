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

# pylint: disable=missing-function-docstring,protected-access
"""Config, layer, sharding, and full-model tests for Muir in MaxText."""

import sys
import types
import unittest
from unittest import mock

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from maxtext.common.common_types import DecoderBlockType
from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.common.common_types import MODEL_MODE_PREFILL
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.common.common_types import ShardMode
from maxtext.configs import pyconfig
from maxtext.configs import types as pydantic_types
from maxtext.layers import attention_muir
from maxtext.layers.attention_muir import MuirAttention
from maxtext.models.muir import MuirDecoderLayer
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path
import numpy as np

try:
  attention_muir._tokamax_muir_op()
  _HAS_TOKAMAX_MUIR = True
except ImportError:
  _HAS_TOKAMAX_MUIR = False


def _assert_rel_close(actual, ref, *, rtol: float, name: str = "") -> None:
  """Asserts ``max|actual - ref| / max(max|ref|, 1e-8) <= rtol``."""
  a = np.asarray(actual, dtype=np.float32)
  b = np.asarray(ref, dtype=np.float32)
  assert np.all(np.isfinite(a)), f"{name}: non-finite actual values"
  assert np.all(np.isfinite(b)), f"{name}: non-finite reference values"
  denom = max(float(np.max(np.abs(b))), 1e-8)
  rel_err = float(np.max(np.abs(a - b))) / denom
  assert rel_err <= rtol, (
      f"{name}: rel_err={rel_err:.3e} > rtol={rtol:.3e} "
      f"(max|diff|={float(np.max(np.abs(a - b))):.3e}, max|ref|={denom:.3e})"
  )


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
    self.assertEqual(cfg.muir_chunk_size, 256)
    self.assertEqual(cfg.muir_backend, "auto")
    total_tflops, weight_tflops, attn_tflops = maxtext_utils.calculate_tflops_training_per_device(cfg, log=False)
    self.assertGreater(weight_tflops, 0.0)
    self.assertGreater(attn_tflops, 0.0)
    self.assertAlmostEqual(total_tflops, weight_tflops + attn_tflops, places=5)

    with self.assertRaisesRegex(ValueError, "context parallelism"):
      _toy_muir_config(ici_context_parallelism=2)
    with self.assertRaisesRegex(ValueError, "base_num_kv_heads == base_num_query_heads"):
      _toy_muir_config(base_num_kv_heads=2, base_num_query_heads=4)
    with self.assertRaisesRegex(ValueError, r"muir_chunk_size in \(128, 256\)"):
      _toy_muir_config(muir_backend="mosaic_tpu", muir_chunk_size=64)
    with self.assertRaisesRegex(ValueError, "dtype in"):
      _toy_muir_config(muir_backend="mosaic_tpu", muir_chunk_size=128, dtype="float16")
    with self.assertRaisesRegex(ValueError, "power of two >= 8"):
      _toy_muir_config(muir_backend="xla_chunked", muir_chunk_size=24)

    # RLConfig loads base.yml (which includes muir_* keys) with extra="forbid".
    rl_cfg = pydantic_types.RLConfig(muir_chunk_size=256, muir_backend="auto")
    self.assertEqual(rl_cfg.muir_chunk_size, 256)

  def test_missing_tokamax_muir_raises_clear_import_error(self):
    empty_ops = types.ModuleType("tokamax.ops")
    empty_tpu = types.ModuleType("tokamax.ops.tpu")
    empty_tokamax = types.ModuleType("tokamax")
    empty_tokamax.ops = empty_ops  # type: ignore[attr-defined]
    with mock.patch.dict(
        sys.modules,
        {
            "tokamax": empty_tokamax,
            "tokamax.ops": empty_ops,
            "tokamax.ops.tpu": empty_tpu,
        },
    ):
      with self.assertRaisesRegex(ImportError, "tokamax.ops.muir_attention"):
        attention_muir._tokamax_muir_op()
      with self.assertRaisesRegex(ImportError, "tokamax.ops.tpu.MuirAttention"):
        attention_muir._tokamax_tpu_muir_op(chunk_size=256, rematerialize=False, interpret=True)

  @unittest.skipUnless(_HAS_TOKAMAX_MUIR, "tokamax.ops.muir_attention is not available")
  def test_muir_attention_zero_init_gain_padding_and_streaming_carry(self):
    attn = MuirAttention(
        emb_dim=64,
        num_heads=2,
        head_dim=32,
        num_layers=2,
        chunk_size=16,
        conv_kernel_size=4,
        rank_fb=16,
        rank_gwq=16,
        backend="auto",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    # Query-gain up-projection initializes to zeros so step-0 gamma == 1.
    np.testing.assert_array_equal(attn.gate_up_q.kernel.get_value(), 0.0)
    self.assertFalse(attn._is_tpu_target())
    self.assertEqual(attn._resolve_impl(1, MODEL_MODE_AUTOREGRESSIVE), "xla")
    self.assertEqual(attn._resolve_impl(16, MODEL_MODE_PREFILL), "xla_chunked")

    @nnx.jit(static_argnames=("model_mode", "output_final_state"))
    def run_attn(
        mod,
        x_in,
        seg_ids=None,
        conv_s=None,
        rec_s=None,
        *,
        model_mode,
        output_final_state,
    ):
      return mod(
          x_in,
          decoder_segment_ids=seg_ids,
          model_mode=model_mode,
          conv_state=conv_s,
          recurrent_state=rec_s,
          output_final_state=output_final_state,
      )

    x = jax.random.normal(jax.random.PRNGKey(1), (2, 20, 64), dtype=jnp.float32)
    out_full, cache_full = run_attn(attn, x, model_mode=MODEL_MODE_PREFILL, output_final_state=True)
    assert cache_full is not None

    # Streaming prefill (16 tokens) + 4 single-token decode steps must match.
    out_pre, cache = run_attn(
        attn,
        x[:, :16, :],
        model_mode=MODEL_MODE_PREFILL,
        output_final_state=True,
    )
    dec_outs = []
    for t in range(16, 20):
      assert cache is not None
      conv_s, rec_s = cache
      out_t, cache = run_attn(
          attn,
          x[:, t : t + 1, :],
          conv_s=conv_s,
          rec_s=rec_s,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          output_final_state=True,
      )
      dec_outs.append(out_t)
    assert cache is not None
    out_stream = jnp.concatenate([out_pre] + dec_outs, axis=1)
    np.testing.assert_allclose(out_stream, out_full, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache[0], cache_full[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache[1], cache_full[1], rtol=1e-4, atol=1e-4)

    # Trailing padding (decoder_segment_ids == 0) preserves prefix and states.
    x_pad = jnp.concatenate([x, jax.random.normal(jax.random.PRNGKey(2), (2, 8, 64))], axis=1)
    seg_ids = jnp.concatenate(
        [
            jnp.ones((2, 20), dtype=jnp.int32),
            jnp.zeros((2, 8), dtype=jnp.int32),
        ],
        axis=1,
    )
    out_pad, cache_pad = run_attn(
        attn,
        x_pad,
        seg_ids=seg_ids,
        model_mode=MODEL_MODE_PREFILL,
        output_final_state=True,
    )
    assert cache_pad is not None
    np.testing.assert_allclose(out_pad[:, :20, :], out_full, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache_pad[0], cache_full[0], rtol=1e-4, atol=1e-4)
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
    out_packed, cache_packed = run_attn(
        attn,
        x_pad,
        seg_ids=seg_packed,
        model_mode=MODEL_MODE_PREFILL,
        output_final_state=True,
    )
    out_doc2_only, cache_doc2_only = run_attn(
        attn,
        x[:, 10:20, :],
        model_mode=MODEL_MODE_PREFILL,
        output_final_state=True,
    )
    assert cache_packed is not None and cache_doc2_only is not None
    np.testing.assert_allclose(out_packed[:, 10:20, :], out_doc2_only, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache_packed[0], cache_doc2_only[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache_packed[1], cache_doc2_only[1], rtol=1e-4, atol=1e-4)

    # Chunked prefill with conv_state + packed segment IDs masks cross-segment
    # taps so the second document in the chunk matches standalone execution.
    out_chunk_packed, cache_chunk_packed = run_attn(
        attn,
        x[:, 6:20, :],
        seg_ids=jnp.concatenate(
            [
                jnp.ones((2, 4), dtype=jnp.int32),
                jnp.full((2, 10), 2, dtype=jnp.int32),
            ],
            axis=1,
        ),
        conv_s=cache_full[0],
        rec_s=cache_full[1],
        model_mode=MODEL_MODE_PREFILL,
        output_final_state=True,
    )
    assert cache_chunk_packed is not None
    np.testing.assert_allclose(out_chunk_packed[:, 4:, :], out_doc2_only, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache_chunk_packed[0], cache_doc2_only[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cache_chunk_packed[1], cache_doc2_only[1], rtol=1e-4, atol=1e-4)

  @unittest.skipUnless(_HAS_TOKAMAX_MUIR, "tokamax.ops.muir_attention is not available")
  def test_muir_decoder_layer_prefill_decode_and_guards(self):
    """Covers mesh-backed _is_tpu_target, kv_cache plumbing, and guards."""
    x = jax.random.normal(jax.random.PRNGKey(4), (2, 5, 64), dtype=jnp.float32)
    cfg_layer = _toy_muir_config(
        base_emb_dim=64,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=32,
        base_mlp_dim=128,
        base_num_decoder_layers=1,
        muir_backend="auto",
    )
    mesh_1d = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    with nn_partitioning.axis_rules(cfg_layer.logical_axis_rules), jax.set_mesh(mesh_1d):
      layer = MuirDecoderLayer(cfg_layer, MODEL_MODE_PREFILL, mesh_1d, rngs=nnx.Rngs(3))
      self.assertFalse(layer.self_attention._is_tpu_target())

      @nnx.jit(static_argnames=("model_mode",))
      def run_layer(mod, x_in, kv_cache=None, *, model_mode):
        return mod(
            x_in,
            None,
            None,
            deterministic=True,
            model_mode=model_mode,
            kv_cache=kv_cache,
        )

      layer_full, _ = run_layer(layer, x[:, :5, :], model_mode=MODEL_MODE_PREFILL)
      layer_pre, layer_cache = run_layer(
          layer,
          x[:, :4, :],
          kv_cache=(None, None),
          model_mode=MODEL_MODE_PREFILL,
      )
      layer_dec, layer_cache = run_layer(
          layer,
          x[:, 4:5, :],
          kv_cache=layer_cache,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )
      assert layer_cache is not None
      np.testing.assert_allclose(
          jnp.concatenate([layer_pre, layer_dec], axis=1),
          layer_full,
          rtol=1e-4,
          atol=1e-4,
      )

      with self.assertRaisesRegex(NotImplementedError, "kv_cache"):
        layer(
            x[:, :1, :],
            None,
            None,
            deterministic=True,
            model_mode=MODEL_MODE_AUTOREGRESSIVE,
            kv_cache=None,
        )
      with self.assertRaisesRegex(NotImplementedError, "previous_chunk"):
        layer(
            x[:, :4, :],
            None,
            None,
            deterministic=True,
            model_mode=MODEL_MODE_PREFILL,
            previous_chunk=x[:, :4, :],
        )

    # ShardMode.EXPLICIT with batch-sharded decoder_segment_ids (P("fsdp", None))
    # must match an unsharded reference on both packed prefill calls.
    devices = jax.devices()
    if len(devices) >= 2:
      seg = jnp.array([[1, 1, 2, 2, 0], [1, 1, 1, 0, 0]], dtype=jnp.int32)
      cfg_exp = _toy_muir_config(
          base_emb_dim=64,
          base_num_query_heads=2,
          base_num_kv_heads=2,
          head_dim=32,
          base_mlp_dim=128,
          base_num_decoder_layers=1,
          muir_backend="xla_chunked",
          shard_mode="explicit",
          ici_fsdp_parallelism=2,
      )
      mesh_exp = jax.sharding.Mesh(
          maxtext_utils.create_device_mesh(cfg_exp, devices[:2]),
          cfg_exp.mesh_axes,
          axis_types=(jax.sharding.AxisType.Explicit,) * len(cfg_exp.mesh_axes),
      )

      attn_ref = MuirAttention(
          emb_dim=64,
          num_heads=2,
          head_dim=32,
          num_layers=1,
          chunk_size=16,
          rank_fb=16,
          rank_gwq=32,
          backend="xla_chunked",
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          rngs=nnx.Rngs(5),
      )
      out1_ref, cache1_ref = attn_ref(
          x,
          decoder_segment_ids=seg,
          model_mode=MODEL_MODE_PREFILL,
          output_final_state=True,
      )
      assert cache1_ref is not None
      out2_ref, cache2_ref = attn_ref(
          x,
          decoder_segment_ids=seg,
          model_mode=MODEL_MODE_PREFILL,
          conv_state=cache1_ref[0],
          recurrent_state=cache1_ref[1],
          output_final_state=True,
      )
      assert cache2_ref is not None

      with nn_partitioning.axis_rules(cfg_exp.logical_axis_rules), jax.set_mesh(mesh_exp):
        attn_exp = MuirAttention(config=cfg_exp, mesh=mesh_exp, rngs=nnx.Rngs(5))
        nnx.pop(attn_exp, nnx.RngState, nnx.RngCount)
        graphdef, state = nnx.split(attn_exp)
        state = jax.tree.map(
            jax.device_put,
            state,
            sharding.nnx_construct_named_sharding(state, mesh_exp),
        )
        attn_exp = nnx.merge(graphdef, state)
        x_spec = sharding.create_sharding(mesh_exp, ("activation_batch", None, None))
        seg_spec = sharding.create_sharding(mesh_exp, ("activation_batch", None))
        x_sh = jax.device_put(x, x_spec)
        seg_sh = jax.device_put(seg, seg_spec)

        @nnx.jit
        def _prefill_explicit(mod, x_in, seg_in, conv_s=None, rec_s=None):
          return mod(
              x_in,
              decoder_segment_ids=seg_in,
              model_mode=MODEL_MODE_PREFILL,
              conv_state=conv_s,
              recurrent_state=rec_s,
              output_final_state=True,
          )

        out1, cache1 = _prefill_explicit(attn_exp, x_sh, seg_sh)
        assert cache1 is not None
        out2, cache2 = _prefill_explicit(attn_exp, x_sh, seg_sh, conv_s=cache1[0], rec_s=cache1[1])
        assert cache2 is not None
        np.testing.assert_allclose(np.asarray(out1), np.asarray(out1_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(cache1[0]), np.asarray(cache1_ref[0]), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(cache1[1]), np.asarray(cache1_ref[1]), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(out2), np.asarray(out2_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(cache2[0]), np.asarray(cache2_ref[0]), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(cache2[1]), np.asarray(cache2_ref[1]), rtol=1e-4, atol=1e-4)

        # Standalone MuirAttention (config=None) with a mesh and default
        # out_sharding=None must consult self.shard_mode rather than self.config.
        attn_standalone = MuirAttention(
            config=None,
            emb_dim=64,
            num_heads=2,
            head_dim=32,
            num_layers=1,
            chunk_size=16,
            rank_fb=16,
            rank_gwq=16,
            backend="xla_chunked",
            dtype=jnp.float32,
            shard_mode=ShardMode.EXPLICIT,
            mesh=mesh_exp,
            rngs=nnx.Rngs(6),
        )
        nnx.pop(attn_standalone, nnx.RngState, nnx.RngCount)
        s_graphdef, s_state = nnx.split(attn_standalone)
        s_state = jax.tree.map(
            jax.device_put,
            s_state,
            sharding.nnx_construct_named_sharding(s_state, mesh_exp),
        )
        attn_standalone = nnx.merge(s_graphdef, s_state)
        out_standalone, _ = _prefill_explicit(attn_standalone, x_sh, seg_sh)
        self.assertTrue(bool(jnp.all(jnp.isfinite(out_standalone))))

  @staticmethod
  def _loss_and_grad(model, tok, pos, ct):
    @nnx.jit
    def _step(m, t, p, cotangent):
      def loss_fn(mod):
        logits = mod(t, p, model_mode=MODEL_MODE_TRAIN, enable_dropout=False)
        return jnp.sum(logits.astype(jnp.float32) * cotangent)

      return nnx.value_and_grad(loss_fn)(m)

    return _step(model, tok, pos, ct)

  @unittest.skipUnless(_HAS_TOKAMAX_MUIR, "tokamax.ops.muir_attention is not available")
  def test_full_model_fp32_backend_parity(self):
    devices = jax.devices()[:1]
    tok24 = (jnp.arange(24, dtype=jnp.int32).reshape(1, 24) % 97) + 1
    pos24 = jnp.arange(24, dtype=jnp.int32)[None, :]
    tiny = {
        "base_num_decoder_layers": 1,
        "head_dim": 32,
        "base_emb_dim": 64,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "base_mlp_dim": 128,
        "muir_chunk_size": 16,
        "max_target_length": 24,
    }
    ct = jax.random.normal(jax.random.PRNGKey(99), (1, 24, 128), dtype=jnp.float32)
    m = model_creation_utils.from_config(
        _toy_muir_config(muir_backend="xla", **tiny),
        devices=devices,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(42),
    )
    l_seq, g_seq = self._loss_and_grad(m, tok24, pos24, ct)
    m.decoder.layers_0.self_attention.backend = "xla_chunked"
    l_chk, g_chk = self._loss_and_grad(m, tok24, pos24, ct)
    _assert_rel_close(l_chk, l_seq, rtol=1e-4, name="fp32_loss")
    for idx, (a, b) in enumerate(zip(jax.tree.leaves(g_chk), jax.tree.leaves(g_seq))):
      _assert_rel_close(a, b, rtol=5e-4, name=f"fp32_grad_{idx}")

  @unittest.skipUnless(_HAS_TOKAMAX_MUIR, "tokamax.ops.muir_attention is not available")
  def test_full_model_bf16_backend_parity(self):
    # Production dtype="bfloat16" parity: full-model grad parity via xla_chunked
    # plus a mosaic_tpu dispatch check (full Pallas backward parity lives in
    # tokamax/_src/ops/muir/pallas_mosaic_tpu_test.py).
    devices = jax.devices()[:1]
    tok24 = (jnp.arange(24, dtype=jnp.int32).reshape(1, 24) % 97) + 1
    pos24 = jnp.arange(24, dtype=jnp.int32)[None, :]
    tiny_bf16 = {
        "base_num_decoder_layers": 1,
        "dtype": "bfloat16",
        "head_dim": 32,
        "base_emb_dim": 64,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "base_mlp_dim": 128,
        "muir_chunk_size": 16,
        "max_target_length": 24,
    }
    ct = jax.random.normal(jax.random.PRNGKey(101), (1, 24, 128), dtype=jnp.float32)
    m = model_creation_utils.from_config(
        _toy_muir_config(muir_backend="xla", **tiny_bf16),
        devices=devices,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(42),
    )
    l_seq, g_seq = self._loss_and_grad(m, tok24, pos24, ct)
    m.decoder.layers_0.self_attention.backend = "xla_chunked"
    l_chk, g_chk = self._loss_and_grad(m, tok24, pos24, ct)
    _assert_rel_close(l_chk, l_seq, rtol=2e-2, name="bf16_loss")
    for idx, (a, b) in enumerate(zip(jax.tree.leaves(g_chk), jax.tree.leaves(g_seq))):
      _assert_rel_close(a, b, rtol=5e-2, name=f"bf16_grad_{idx}")

    # Minimal mosaic_tpu full-model dispatch check (B=1, H=1, D=64, T=128).
    tok128 = (jnp.arange(128, dtype=jnp.int32).reshape(1, 128) % 97) + 1
    pos128 = jnp.arange(128, dtype=jnp.int32)[None, :]
    pl_common = {
        "base_num_decoder_layers": 1,
        "dtype": "bfloat16",
        "head_dim": 64,
        "base_emb_dim": 64,
        "base_num_query_heads": 1,
        "base_num_kv_heads": 1,
        "base_mlp_dim": 128,
        "muir_chunk_size": 128,
        "max_target_length": 128,
    }
    m_pl = model_creation_utils.from_config(
        _toy_muir_config(muir_backend="xla", **pl_common),
        devices=devices,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(42),
    )

    @nnx.jit
    def _forward(mod, t, p):
      return mod(t, p, model_mode=MODEL_MODE_TRAIN, enable_dropout=False)

    logits_ref = _forward(m_pl, tok128, pos128)
    m_pl.decoder.layers_0.self_attention.backend = "mosaic_tpu"
    logits_pl = _forward(m_pl, tok128, pos128)
    _assert_rel_close(logits_pl, logits_ref, rtol=3e-2, name="mosaic_logits")

  @staticmethod
  def _copy_unscanned_params_to_scanned(m_ref, m_scanned, num_layers: int, param_scan_axis: int):
    """Copies unscanned layer weights into a scanned model."""
    ref_params = nnx.state(m_ref, nnx.Param)
    sh_params = nnx.state(m_scanned, nnx.Param)

    def _copy_subtree(dst_tree, src_tree):
      return jax.tree.map(
          lambda dst, src: dst.replace(value=src.value),
          dst_tree,
          src_tree,
          is_leaf=lambda x: isinstance(x, nnx.VariableState),
      )

    for key in list(sh_params.keys()):
      if key != "decoder":
        sh_params[key] = _copy_subtree(sh_params[key], ref_params[key])

    for dec_key in list(sh_params["decoder"].keys()):
      if dec_key != "layers":
        sh_params["decoder"][dec_key] = _copy_subtree(sh_params["decoder"][dec_key], ref_params["decoder"][dec_key])

    layer_states = [ref_params["decoder"][f"layers_{i}"] for i in range(num_layers)]

    def _stack_leaf(dst_leaf, *src_leaves):
      stacked = jnp.stack([leaf.value for leaf in src_leaves], axis=0)
      if param_scan_axis != 0 and stacked.ndim > param_scan_axis:
        stacked = jnp.moveaxis(stacked, 0, param_scan_axis)
      return dst_leaf.replace(value=stacked)

    sh_params["decoder"]["layers"] = jax.tree.map(
        _stack_leaf,
        sh_params["decoder"]["layers"],
        *layer_states,
        is_leaf=lambda x: isinstance(x, nnx.VariableState),
    )
    nnx.update(m_scanned, sh_params)

  @unittest.skipUnless(_HAS_TOKAMAX_MUIR, "tokamax.ops.muir_attention is not available")
  def test_full_model_sharding_and_scan_parity(self):
    # Multi-device (FSDP=2, TP=2) scan_layers=True under AUTO and EXPLICIT must
    # match an unsharded scan_layers=False reference on loss and layer grads.
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Needs >= 4 devices to exercise FSDP=2, TP=2 sharding.")

    tokens = (jnp.arange(64, dtype=jnp.int32).reshape(2, 32) % 97) + 1
    positions = jnp.broadcast_to(jnp.arange(32, dtype=jnp.int32), (2, 32))
    ct = jax.random.normal(jax.random.PRNGKey(107), (2, 32, 128), dtype=jnp.float32)

    cfg_ref = _toy_muir_config(
        muir_backend="xla_chunked",
        scan_layers=False,
        per_device_batch_size=2,
    )
    m_ref = model_creation_utils.from_config(
        cfg_ref,
        devices=devices[:1],
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(7),
    )
    ref_loss, ref_grads = self._loss_and_grad(m_ref, tokens, positions, ct)
    num_layers = cfg_ref.base_num_decoder_layers

    for shard_mode in ("auto", "explicit"):
      with self.subTest(shard_mode=shard_mode):
        cfg_sharded = _toy_muir_config(
            muir_backend="xla_chunked",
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
            rngs=nnx.Rngs(11),
        )
        self._copy_unscanned_params_to_scanned(m_ref, m_sharded, num_layers, cfg_sharded.param_scan_axis)
        mesh = m_sharded.mesh
        with nn_partitioning.axis_rules(cfg_sharded.logical_axis_rules), jax.set_mesh(mesh):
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
          ct_sharding = sharding.create_sharding(mesh, ("activation_batch", None, None))
          ct_in = jax.device_put(ct, ct_sharding)
          loss_val, grads = self._loss_and_grad(m_sharded, tok_in, pos_in, ct_in)

        _assert_rel_close(loss_val, ref_loss, rtol=1e-4, name="sharded_loss")
        for key in grads.keys():
          if key != "decoder":
            for a, b in zip(jax.tree.leaves(grads[key]), jax.tree.leaves(ref_grads[key])):
              _assert_rel_close(a, b, rtol=5e-4, name=f"sharded_{key}")
        for dec_key in grads["decoder"].keys():
          if dec_key != "layers":
            for a, b in zip(
                jax.tree.leaves(grads["decoder"][dec_key]),
                jax.tree.leaves(ref_grads["decoder"][dec_key]),
            ):
              _assert_rel_close(a, b, rtol=5e-4, name=f"sharded_{dec_key}")
        scan_axis = cfg_sharded.param_scan_axis
        scanned_layer_grads = jax.tree.leaves(grads["decoder"]["layers"])
        for i in range(num_layers):
          ref_layer_grads = jax.tree.leaves(ref_grads["decoder"][f"layers_{i}"])
          self.assertEqual(len(scanned_layer_grads), len(ref_layer_grads))
          for g_scan, g_ref in zip(scanned_layer_grads, ref_layer_grads):
            ax = scan_axis if (scan_axis != 0 and g_scan.ndim > scan_axis) else 0
            g_slice = jnp.take(g_scan, i, axis=ax)
            _assert_rel_close(g_slice, g_ref, rtol=5e-4, name=f"layer_{i}_grad")

  @unittest.skipUnless(_HAS_TOKAMAX_MUIR, "tokamax.ops.muir_attention is not available")
  def test_muir_attention_contractive_bf16_extreme_erase_gate(self):
    attn = MuirAttention(
        emb_dim=64,
        num_heads=2,
        head_dim=32,
        num_layers=2,
        chunk_size=32,
        conv_kernel_size=4,
        rank_fb=16,
        rank_gwq=16,
        backend="xla_chunked",
        dtype=jnp.bfloat16,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(3),
    )
    # Drive half the channels to saturated erase (+30) and half to closed
    # erase (-120) with slow retention on a long periodic sequence in bf16.
    extreme_cb = jnp.concatenate([jnp.full((2, 16), 30.0), jnp.full((2, 16), -120.0)], axis=-1)
    attn.c_b.set_value(extreme_cb)
    attn.c_f.set_value(jnp.full((2, 32), -10.0))

    pair = jax.random.normal(jax.random.PRNGKey(11), (1, 2, 64), dtype=jnp.bfloat16)
    x_periodic = jnp.tile(pair, (1, 256, 1))
    ct = jax.random.normal(jax.random.PRNGKey(13), x_periodic.shape, dtype=jnp.float32)

    def loss_fn(mod):
      out, cache = mod(
          x_periodic,
          model_mode=MODEL_MODE_TRAIN,
          output_final_state=True,
      )
      assert cache is not None
      _, rec_state = cache
      return jnp.sum(out.astype(jnp.float32) * ct), rec_state

    (loss_val, rec_state), grads = nnx.value_and_grad(loss_fn, has_aux=True)(attn)
    self.assertTrue(bool(jnp.isfinite(loss_val)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(rec_state))))
    self.assertLess(float(jnp.max(jnp.abs(rec_state))), 1e4)
    for g in jax.tree.leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))))


if __name__ == "__main__":
  absltest.main()
