# Copyright 2023–2027 Google LLC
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
from maxtext.utils import muon_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path
import numpy as np
from optax.contrib._muon import MuonDimensionNumbers as mdn

# Guard matches MaxText's tokamax_gdn_test.py / kimi_k3_kda_tokamax_test.py so
# OSS CI passes when pinned to an older Tokamax PyPI release.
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
    b_tok = cfg.per_device_batch_size * cfg.max_target_length
    proj_dim = cfg.num_query_heads * cfg.head_dim
    r_tot = 2 * cfg.muir_rank_fb + 3 * cfg.muir_rank_gwq
    ffn_per_layer = 2 * b_tok * cfg.emb_dim * cfg.mlp_dim * (len(cfg.mlp_activations) + 1)
    embedding_flops = 2 * b_tok * cfg.emb_dim * cfg.vocab_size
    muir_weight_per_layer = (
        2 * b_tok * cfg.emb_dim * (4 * proj_dim + r_tot)
        + 2 * b_tok * r_tot * proj_dim
        + 2 * b_tok * cfg.muir_conv_kernel_size * 3 * proj_dim
    )
    expected_weight_tflops = (
        ((ffn_per_layer + muir_weight_per_layer) * cfg.num_decoder_layers + embedding_flops) * 3 / 10**12
    )
    expected_attn_tflops = (8 * b_tok * cfg.num_query_heads * (cfg.head_dim**2) * cfg.num_decoder_layers) * 3 / 10**12
    self.assertAlmostEqual(weight_tflops, expected_weight_tflops, places=9)
    self.assertAlmostEqual(attn_tflops, expected_attn_tflops, places=9)
    self.assertAlmostEqual(total_tflops, weight_tflops + attn_tflops, places=9)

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
    empty_experimental = types.ModuleType("tokamax.ops.experimental")
    empty_tpu = types.ModuleType("tokamax.ops.experimental.tpu")
    empty_tokamax = types.ModuleType("tokamax")
    empty_ops.experimental = empty_experimental  # type: ignore[attr-defined]
    empty_tokamax.ops = empty_ops  # type: ignore[attr-defined]
    with mock.patch.dict(
        sys.modules,
        {
            "tokamax": empty_tokamax,
            "tokamax.ops": empty_ops,
            "tokamax.ops.experimental": empty_experimental,
            "tokamax.ops.experimental.tpu": empty_tpu,
        },
    ):
      with self.assertRaisesRegex(ImportError, "tokamax.ops.experimental.muir_attention"):
        attention_muir._tokamax_muir_op()
      with self.assertRaisesRegex(ImportError, "tokamax.ops.experimental.tpu.MuirAttention"):
        attention_muir._tokamax_tpu_muir_op(chunk_size=256, rematerialize=False, interpret=True)

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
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

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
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
      self.assertEqual(
          layer.activation_axis_names,
          ("activation_batch", "prefill_activation_norm_length", "activation_embed"),
      )
      train_layer = MuirDecoderLayer(cfg_layer, MODEL_MODE_TRAIN, mesh_1d, rngs=nnx.Rngs(3))
      self.assertEqual(
          train_layer.activation_axis_names,
          ("activation_batch", "activation_norm_length", "activation_embed"),
      )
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

      layer_full, layer_full_cache = run_layer(layer, x[:, :5, :], model_mode=MODEL_MODE_PREFILL)
      self.assertIsNone(layer_full_cache)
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

      with self.assertRaisesRegex(ValueError, "2-tuple"):
        layer(
            x[:, :1, :],
            None,
            None,
            deterministic=True,
            model_mode=MODEL_MODE_PREFILL,
            kv_cache=[layer_cache[0], layer_cache[1]],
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

      # Zeroing both branch output projections verifies the exact residual identity.
      layer.self_attention.out_proj.kernel.set_value(jnp.zeros_like(layer.self_attention.out_proj.kernel.get_value()))
      layer.mlp.wo.kernel.set_value(jnp.zeros_like(layer.mlp.wo.kernel.get_value()))
      residual_out, _ = run_layer(layer, x[:, :2, :], model_mode=MODEL_MODE_PREFILL)
      np.testing.assert_allclose(np.asarray(residual_out), np.asarray(x[:, :2, :]), atol=1e-6)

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
      out1_ref, cache1_ref = _prefill_explicit(attn_ref, x, seg)
      assert cache1_ref is not None
      out2_ref, cache2_ref = _prefill_explicit(attn_ref, x, seg, conv_s=cache1_ref[0], rec_s=cache1_ref[1])
      assert cache2_ref is not None

      attn_standalone_ref = MuirAttention(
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
          weight_dtype=jnp.float32,
          rngs=nnx.Rngs(6),
      )
      out_standalone_ref, cache_standalone_ref = _prefill_explicit(attn_standalone_ref, x, seg)
      assert cache_standalone_ref is not None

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

        out1, cache1 = _prefill_explicit(attn_exp, x_sh, seg_sh)
        assert cache1 is not None
        out2, cache2 = _prefill_explicit(attn_exp, x_sh, seg_sh, conv_s=cache1[0], rec_s=cache1[1])
        assert cache2 is not None
        np.testing.assert_allclose(np.asarray(out1), np.asarray(out1_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(
            np.asarray(cache1[0]),
            np.asarray(cache1_ref[0]),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(cache1[1]),
            np.asarray(cache1_ref[1]),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(np.asarray(out2), np.asarray(out2_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(
            np.asarray(cache2[0]),
            np.asarray(cache2_ref[0]),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(cache2[1]),
            np.asarray(cache2_ref[1]),
            rtol=1e-4,
            atol=1e-4,
        )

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
        out_standalone, cache_standalone = _prefill_explicit(attn_standalone, x_sh, seg_sh)
        assert cache_standalone is not None
        np.testing.assert_allclose(
            np.asarray(out_standalone),
            np.asarray(out_standalone_ref),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(cache_standalone[0]),
            np.asarray(cache_standalone_ref[0]),
            rtol=1e-4,
            atol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(cache_standalone[1]),
            np.asarray(cache_standalone_ref[1]),
            rtol=1e-4,
            atol=1e-4,
        )

  @staticmethod
  def _loss_and_grad(model, tok, pos, ct, seg=None):
    @nnx.jit
    def _step(m, t, p, cotangent, seg_ids):
      def loss_fn(mod):
        logits = mod(
            t,
            p,
            decoder_segment_ids=seg_ids,
            model_mode=MODEL_MODE_TRAIN,
            enable_dropout=False,
        )
        return jnp.sum(logits.astype(jnp.float32) * cotangent)

      return nnx.value_and_grad(loss_fn)(m)

    return _step(model, tok, pos, ct, seg)

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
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

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
  def test_full_model_bf16_backend_parity(self):
    # Production dtype="bfloat16" parity: full-model grad parity via xla_chunked
    # plus a mosaic_tpu dispatch check (full Pallas backward parity lives in
    # tokamax/_src/ops/experimental/muir/pallas_mosaic_tpu_test.py).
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

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
  def test_full_model_sharding_and_scan_parity(self):
    # Multi-device (FSDP=2, TP=2) scan_layers=True under AUTO and EXPLICIT must
    # match an unsharded scan_layers=False reference on loss and layer grads.
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Needs >= 4 devices to exercise FSDP=2, TP=2 sharding.")

    tokens = (jnp.arange(64, dtype=jnp.int32).reshape(2, 32) % 97) + 1
    positions = jnp.broadcast_to(jnp.arange(32, dtype=jnp.int32), (2, 32))
    seg = jnp.array(
        [
            [1] * 12 + [2] * 14 + [0] * 6,
            [1] * 8 + [2] * 10 + [3] * 10 + [0] * 4,
        ],
        dtype=jnp.int32,
    )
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
    ref_loss, ref_grads = self._loss_and_grad(m_ref, tokens, positions, ct, seg=seg)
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
          seg_in = jax.device_put(seg, data_sharding)
          ct_sharding = sharding.create_sharding(mesh, ("activation_batch", None, None))
          ct_in = jax.device_put(ct, ct_sharding)
          loss_val, grads = self._loss_and_grad(m_sharded, tok_in, pos_in, ct_in, seg=seg_in)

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

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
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

    @nnx.jit
    def _val_and_grad(mod):
      def loss_fn(m):
        out, cache = m(
            x_periodic,
            model_mode=MODEL_MODE_TRAIN,
            output_final_state=True,
        )
        assert cache is not None
        _, rec_state = cache
        return jnp.sum(out.astype(jnp.float32) * ct), rec_state

      return nnx.value_and_grad(loss_fn, has_aux=True)(mod)

    (loss_val, rec_state), grads = _val_and_grad(attn)
    self.assertTrue(bool(jnp.isfinite(loss_val)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(rec_state))))
    self.assertLess(float(jnp.max(jnp.abs(rec_state))), 1e4)
    for g in jax.tree.leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))))

  def test_muir_1p3b_params_sufficiently_sharded(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Needs >= 4 devices to test FSDP and 2D FSDP+TP sharding.")
    for label, fsdp, tp in (("fsdp4", 4, 1), ("fsdp2_tp2", 2, 2)):
      with self.subTest(mesh=label):
        cfg = pyconfig.initialize(
            [
                None,
                get_test_config_path(),
                "model_name=muir-1.3b",
                "run_name=muir_1p3b_sharding_test",
                "base_output_directory=/tmp/muir_test",
                "dataset_type=synthetic",
                "enable_checkpointing=False",
                "hardware=cpu",
                "skip_jax_distributed_system=True",
                "per_device_batch_size=1",
                "max_target_length=256",
                f"ici_fsdp_parallelism={fsdp}",
                f"ici_tensor_parallelism={tp}",
            ]
        )
        mesh = jax.sharding.Mesh(
            maxtext_utils.create_device_mesh(cfg, devices[:4]),
            cfg.mesh_axes,
        )
        with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
          abstract_model = nnx.eval_shape(
              lambda c=cfg: model_creation_utils.from_config(
                  c,
                  devices=devices[:4],
                  model_mode=MODEL_MODE_TRAIN,
                  rngs=nnx.Rngs(0),
              )
          )
          abstract_params = nnx.state(abstract_model, nnx.Param)
          named_shardings = sharding.nnx_construct_named_sharding(abstract_params, mesh)
          sharded_params = jax.tree.map(
              lambda v, ns: jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=ns),
              abstract_params,
              named_shardings,
          )
        sharding.assert_params_sufficiently_sharded(sharded_params, mesh, cfg.sharding_tolerance)

  def test_gate_up_sharding_falls_back_when_head_dim_indivisible(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Needs >= 4 devices to test FSDP divisibility fallback.")
    cfg = _toy_muir_config(
        base_emb_dim=16,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=2,
        base_mlp_dim=32,
        base_num_decoder_layers=1,
        muir_rank_fb=4,
        muir_rank_gwq=4,
        ici_fsdp_parallelism=4,
        ici_tensor_parallelism=1,
    )
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(cfg, devices[:4]),
        cfg.mesh_axes,
    )
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      attn_indiv = MuirAttention(config=cfg, mesh=mesh, rngs=nnx.Rngs(0))
      params = nnx.state(attn_indiv, nnx.Param)
      named_shardings = sharding.nnx_construct_named_sharding(params, mesh)
      # head_dim=2 is not divisible by fsdp=4, so axis 2 must not be sharded on q_lora.
      self.assertEqual(attn_indiv.gate_up_f.kernel_axes, (None, "heads", None))
      self.assertEqual(named_shardings["gate_up_f"]["kernel"].spec, jax.sharding.PartitionSpec(None, None, None))
      # Divisible head_dim=8 with fsdp=4 keeps q_lora FSDP sharding active.
      attn_div = MuirAttention(
          emb_dim=16,
          num_heads=4,
          head_dim=8,
          num_layers=1,
          rank_fb=4,
          rank_gwq=4,
          mesh=mesh,
          rngs=nnx.Rngs(1),
      )
      self.assertEqual(attn_div.gate_up_f.kernel_axes, (None, "heads", "q_lora"))
      # Large abstract FSDP=256 mesh with muir-1.3b head_dim=128 falls back cleanly.
      mesh_256 = jax.sharding.AbstractMesh((256,), ("fsdp",))
      attn_256 = nnx.eval_shape(
          lambda: MuirAttention(
              emb_dim=2048,
              num_heads=16,
              head_dim=128,
              num_layers=1,
              rank_fb=64,
              rank_gwq=128,
              mesh=mesh_256,
              rngs=nnx.Rngs(2),
          )
      )
      self.assertEqual(attn_256.gate_up_f.kernel_axes, (None, "heads", None))

  def test_muir_initialization_invariants(self):
    attn = MuirAttention(
        emb_dim=128,
        num_heads=4,
        head_dim=32,
        num_layers=8,
        chunk_size=16,
        conv_kernel_size=4,
        rank_fb=16,
        rank_gwq=16,
        backend="xla_chunked",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(42),
    )
    # Multi-timescale retention bias c_f must invert softplus into each head band's [dt_min, dt_max].
    dt_init = np.asarray(jax.nn.softplus(attn.c_f.get_value()), dtype=np.float32)
    for h, (dt_min, dt_max) in enumerate(attention_muir._DT_BANDS):
      self.assertGreaterEqual(float(np.min(dt_init[h])), dt_min - 1e-5)
      self.assertLessEqual(float(np.max(dt_init[h])), dt_max + 1e-5)

    # _l2_normalize preserves direction and produces exact unit norm.
    np.testing.assert_allclose(
        np.asarray(attention_muir._l2_normalize(jnp.array([[3.0, 4.0]], dtype=jnp.float32), eps=0.0)),
        np.array([[0.6, 0.8]], dtype=jnp.float32),
        atol=1e-6,
    )

    # ShortConv weights initialize zero-mean with stddev _INIT_STD.
    w_conv_val = np.asarray(attn.w_conv.get_value(), dtype=np.float32)
    self.assertAlmostEqual(float(np.mean(w_conv_val)), 0.0, delta=5e-3)
    self.assertAlmostEqual(float(np.std(w_conv_val)), attention_muir._INIT_STD, delta=5e-3)

    # Residual output projection uses depth-scaled stddev (_INIT_STD / sqrt(2 * num_layers)).
    out_std = float(jnp.std(attn.out_proj.kernel.get_value()))
    in_std = float(jnp.std(attn.in_proj_qkv.kernel.get_value()))
    expected_out_std = attention_muir._INIT_STD / float(np.sqrt(2.0 * 8))
    self.assertAlmostEqual(out_std, expected_out_std, delta=5e-4)
    self.assertLess(out_std, in_std)

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
  def test_muir_single_step_erasure_transition_matches_closed_form(self):
    attn = MuirAttention(
        emb_dim=16,
        num_heads=1,
        head_dim=8,
        num_layers=1,
        chunk_size=8,
        conv_kernel_size=4,
        rank_fb=4,
        rank_gwq=4,
        backend="xla",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(7),
    )
    # Zero gate up-projections so z_b == 0 -> b = 1.95 * sigmoid(0) = 0.975,
    # z_w == 0 -> w = 0.5, and z_f == 0 -> log_alpha = -exp(a_log) * softplus(c_f).
    for up_proj in (attn.gate_up_f, attn.gate_up_b, attn.gate_up_w):
      up_proj.kernel.set_value(jnp.zeros_like(up_proj.kernel.get_value()))
    x = jax.random.normal(jax.random.PRNGKey(17), (1, 1, 16), dtype=jnp.float32)
    s0 = jnp.broadcast_to(jnp.eye(8, dtype=jnp.float32), (1, 1, 8, 8))
    _, cache = attn(
        x,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        recurrent_state=s0,
        output_final_state=True,
    )
    assert cache is not None
    _, s_final = cache

    u = attn.in_proj_qkv(x)
    w_c = attn.w_conv.get_value().astype(jnp.float32)
    qkv = jax.nn.silu(u.astype(jnp.float32) * w_c[-1][None, None, ...])
    k = jnp.transpose(qkv[:, :, :, 1, :], (0, 2, 1, 3))[:, :, 0, :]
    v = jnp.transpose(qkv[:, :, :, 2, :], (0, 2, 1, 3))[:, :, 0, :]
    k_sym = jnp.sqrt(1.95 * 0.5) * attention_muir._l2_normalize(k)
    v_hat = 0.5 * v
    log_alpha = -jnp.exp(attn.a_log.get_value())[:, None] * jax.nn.softplus(attn.c_f.get_value())
    alpha = jnp.exp(log_alpha)[None, :, :]
    s_dec = alpha[..., :, None] * s0
    proj = jnp.einsum("bhk,bhkv->bhv", k_sym, s_dec)
    expected_s = s_dec + k_sym[..., :, None] * (v_hat - proj)[..., None, :]
    np.testing.assert_allclose(np.asarray(s_final), np.asarray(expected_s), rtol=1e-5, atol=1e-5)

  def test_muon_dimension_numbers_for_muir(self):
    devices = jax.devices()[:1]
    excluded_params = ("w_conv", "a_log", "c_b", "c_g", "c_w", "c_q", "c_f", "gamma_stat", "w_rms")
    for scan_layers in (False, True):
      for per_head_qkv in (False, True):
        with self.subTest(scan_layers=scan_layers, per_head_qkv=per_head_qkv):
          cfg = _toy_muir_config(
              scan_layers=scan_layers,
              opt_type="muon",
              muon_per_head_qkv=per_head_qkv,
          )
          model = model_creation_utils.from_config(
              cfg,
              devices=devices,
              model_mode=MODEL_MODE_TRAIN,
              rngs=nnx.Rngs(0),
          )
          mdn_tree = muon_utils.get_muon_weight_dimension_numbers(model, config=cfg)
          layer_mdn = mdn_tree["decoder"]["layers"] if scan_layers else mdn_tree["decoder"]["layers_0"]
          attn_mdn = layer_mdn["self_attention"]
          for name in excluded_params:
            self.assertIsNone(attn_mdn[name], f"{name} must be excluded from Muon updates")
          expected_qkv = mdn((0,), (-1,)) if per_head_qkv else mdn((0,), (-3, -2, -1))
          self.assertEqual(attn_mdn["in_proj_qkv"]["kernel"], expected_qkv)
          self.assertEqual(attn_mdn["out_proj"]["kernel"], mdn((0, -2), (-1,)))
          self.assertEqual(attn_mdn["gate_down"]["kernel"], mdn((0,), (-1,)))
          for gate_name in ("gate_up_f", "gate_up_b", "gate_up_g", "gate_up_w", "gate_up_q"):
            self.assertEqual(attn_mdn[gate_name]["kernel"], mdn((0,), (-2, -1)))

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
  def test_explicit_sharding_indivisible_batch_and_replicated_conv_state(self):
    devices = jax.devices()
    if len(devices) < 2:
      self.skipTest("Needs >= 2 devices to test explicit sharding with FSDP=2.")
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
        ici_tensor_parallelism=1,
    )
    mesh_exp = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(cfg_exp, devices[:2]),
        cfg_exp.mesh_axes,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(cfg_exp.mesh_axes),
    )
    replicated = jax.sharding.NamedSharding(mesh_exp, jax.sharding.PartitionSpec())
    with nn_partitioning.axis_rules(cfg_exp.logical_axis_rules), jax.set_mesh(mesh_exp):
      attn_exp = MuirAttention(config=cfg_exp, mesh=mesh_exp, rngs=nnx.Rngs(15))
      nnx.pop(attn_exp, nnx.RngState, nnx.RngCount)
      graphdef, state = nnx.split(attn_exp)
      state = jax.tree.map(
          jax.device_put,
          state,
          sharding.nnx_construct_named_sharding(state, mesh_exp),
      )
      attn_exp = nnx.merge(graphdef, state)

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
        rngs=nnx.Rngs(15),
    )

    @nnx.jit
    def _run_with_cache(mod, x_in, seg_in, conv_s, rec_s):
      return mod(
          x_in,
          decoder_segment_ids=seg_in,
          model_mode=MODEL_MODE_PREFILL,
          conv_state=conv_s,
          recurrent_state=rec_s,
          output_final_state=True,
      )

    # Call outside nn_partitioning.axis_rules so MuirAttention falls back to
    # self.config.logical_axis_rules, with batch=1 (indivisible by fsdp=2) and
    # with batch=2 + replicated conv_state.
    with jax.set_mesh(mesh_exp):
      x_b1 = jax.random.normal(jax.random.PRNGKey(21), (1, 5, 64), dtype=jnp.float32)
      seg_b1 = jnp.array([[1, 1, 2, 2, 0]], dtype=jnp.int32)
      conv_b1 = jnp.zeros((1, 3, 2, 3, 32), dtype=jnp.float32)
      rec_b1 = jnp.zeros((1, 2, 32, 32), dtype=jnp.float32)
      out_b1, cache_b1 = _run_with_cache(
          attn_exp,
          jax.device_put(x_b1, replicated),
          jax.device_put(seg_b1, replicated),
          jax.device_put(conv_b1, replicated),
          jax.device_put(rec_b1, replicated),
      )
      out_b1_ref, cache_b1_ref = _run_with_cache(attn_ref, x_b1, seg_b1, conv_b1, rec_b1)
      assert cache_b1 is not None and cache_b1_ref is not None
      np.testing.assert_allclose(np.asarray(out_b1), np.asarray(out_b1_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(cache_b1[0]), np.asarray(cache_b1_ref[0]), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(cache_b1[1]), np.asarray(cache_b1_ref[1]), rtol=1e-4, atol=1e-4)

      x_b2 = jax.random.normal(jax.random.PRNGKey(22), (2, 5, 64), dtype=jnp.float32)
      seg_b2 = jnp.array([[1, 1, 2, 2, 0], [1, 1, 1, 0, 0]], dtype=jnp.int32)
      conv_b2 = jnp.zeros((2, 3, 2, 3, 32), dtype=jnp.float32)
      rec_b2 = jnp.zeros((2, 2, 32, 32), dtype=jnp.float32)
      batch_spec_3d = jax.sharding.NamedSharding(mesh_exp, jax.sharding.PartitionSpec("fsdp", None, None))
      batch_spec_2d = jax.sharding.NamedSharding(mesh_exp, jax.sharding.PartitionSpec("fsdp", None))
      out_b2, cache_b2 = _run_with_cache(
          attn_exp,
          jax.device_put(x_b2, batch_spec_3d),
          jax.device_put(seg_b2, batch_spec_2d),
          jax.device_put(conv_b2, replicated),
          jax.device_put(rec_b2, replicated),
      )
      out_b2_ref, cache_b2_ref = _run_with_cache(attn_ref, x_b2, seg_b2, conv_b2, rec_b2)
      assert cache_b2 is not None and cache_b2_ref is not None
      np.testing.assert_allclose(np.asarray(out_b2), np.asarray(out_b2_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(cache_b2[0]), np.asarray(cache_b2_ref[0]), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(cache_b2[1]), np.asarray(cache_b2_ref[1]), rtol=1e-4, atol=1e-4)

  def test_is_tpu_target_supports_abstract_mesh(self):
    tpu_mesh = jax.sharding.AbstractMesh((4,), ("fsdp",), abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"))
    cpu_mesh = jax.sharding.AbstractMesh((4,), ("fsdp",), abstract_device=jax.sharding.AbstractDevice("cpu", 1, "cpu"))
    none_dev_mesh = jax.sharding.AbstractMesh((4,), ("fsdp",))

    def _make(m):
      return nnx.eval_shape(
          lambda: MuirAttention(
              emb_dim=16,
              num_heads=2,
              head_dim=8,
              num_layers=1,
              rank_fb=4,
              rank_gwq=4,
              mesh=m,
              rngs=nnx.Rngs(0),
          )
      )

    self.assertTrue(_make(tpu_mesh)._is_tpu_target())
    self.assertFalse(_make(cpu_mesh)._is_tpu_target())
    self.assertEqual(_make(none_dev_mesh)._is_tpu_target(), jax.default_backend() == "tpu")

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
  def test_host_offload_moves_raw_params_to_device(self):
    attn = MuirAttention(
        emb_dim=32,
        num_heads=2,
        head_dim=16,
        num_layers=1,
        chunk_size=16,
        rank_fb=8,
        rank_gwq=8,
        backend="xla_chunked",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        parameter_memory_host_offload=True,
        rngs=nnx.Rngs(31),
    )
    x = jax.random.normal(jax.random.PRNGKey(37), (1, 16, 32), dtype=jnp.float32)
    device_put_shapes = []
    orig_device_put = jax.device_put

    def _recording_device_put(val, device=None, **kwargs):
      if device == attention_muir.max_utils.device_space():
        device_put_shapes.append(tuple(val.shape))
      return orig_device_put(val, device, **kwargs)

    with mock.patch.object(jax, "device_put", side_effect=_recording_device_put):
      out, _ = attn(x, model_mode=MODEL_MODE_TRAIN)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
    # 9 raw nnx.Params in MuirAttention (w_conv, c_b, c_g, c_w, c_q, gamma_stat, c_f, a_log, w_rms)
    # plus DenseGeneral kernels.
    expected_raw_shapes = [
        (4, 2, 3, 16),  # w_conv
        (2, 16),  # c_b, c_g, c_w, c_q, gamma_stat, c_f, w_rms (7 params)
        (2,),  # a_log
    ]
    self.assertIn(expected_raw_shapes[0], device_put_shapes)
    self.assertIn(expected_raw_shapes[2], device_put_shapes)
    self.assertGreaterEqual(device_put_shapes.count(expected_raw_shapes[1]), 7)

  @unittest.skipUnless(
      _HAS_TOKAMAX_MUIR,
      "tokamax.ops.experimental.muir_attention is not available",
  )
  def test_muir_auto_backend_falls_back_to_xla_chunked(self):
    attn = MuirAttention(
        emb_dim=64,
        num_heads=2,
        head_dim=32,
        num_layers=1,
        chunk_size=16,
        rank_fb=16,
        rank_gwq=16,
        backend="auto",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(19),
    )
    x = jax.random.normal(jax.random.PRNGKey(23), (1, 16, 64), dtype=jnp.float32)

    def _failing_tpu_op(*args, **kwargs):
      del args, kwargs
      raise NotImplementedError("Simulated TPU v4 / VMEM overflow.")

    @nnx.jit
    def _run(mod, x_in):
      return mod(x_in, model_mode=MODEL_MODE_TRAIN)

    with (
        mock.patch.object(attn, "_is_tpu_target", return_value=True),
        mock.patch.object(attention_muir, "_tokamax_tpu_muir_op", return_value=_failing_tpu_op),
    ):
      out_auto, _ = _run(attn, x)
      attn.backend = "mosaic_tpu"
      with self.assertRaisesRegex(NotImplementedError, "Simulated TPU v4"):
        _run(attn, x)
    attn.backend = "xla_chunked"
    out_ref, _ = _run(attn, x)
    np.testing.assert_allclose(np.asarray(out_auto), np.asarray(out_ref), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
  absltest.main()
