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

"""Unit tests for opt-in Gemma 4 query pre-attention scaling modes."""

import os
import types
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.common import common_types
from maxtext.common.common_types import AttentionType
from maxtext.configs import pyconfig
from maxtext.models import gemma4
from maxtext.models import gemma4_small
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR


L = AttentionType.LOCAL_SLIDING
G = AttentionType.GLOBAL


class Gemma4QueryPreAttnScalarTest(unittest.TestCase):
  """Opt-in Gemma 4 query pre-attention scaling across standard and small layers."""

  _BASE_CONFIG_PATH = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")

  def test_resolve_query_pre_attn_scalar_modes(self):
    fn = common_types.resolve_gemma4_query_pre_attn_scalar

    self.assertEqual(fn(types.SimpleNamespace(gemma4_query_pre_attn_scalar_mode="unscaled"), 256), 1.0)
    self.assertEqual(fn(types.SimpleNamespace(gemma4_query_pre_attn_scalar_mode="unscaled"), 512), 1.0)
    self.assertAlmostEqual(fn(types.SimpleNamespace(gemma4_query_pre_attn_scalar_mode="rescale_32"), 256), 0.125)
    self.assertAlmostEqual(fn(types.SimpleNamespace(gemma4_query_pre_attn_scalar_mode="rescale_32"), 512), 0.0625)
    self.assertAlmostEqual(fn(types.SimpleNamespace(gemma4_query_pre_attn_scalar_mode="inv_sqrt_d"), 256), 256.0**-0.5)
    self.assertAlmostEqual(fn(types.SimpleNamespace(gemma4_query_pre_attn_scalar_mode="inv_sqrt_d"), 512), 512.0**-0.5)

    with self.assertRaises(AttributeError):
      fn(object(), 256)

    with self.assertRaisesRegex(ValueError, "gemma4_query_pre_attn_scalar_mode"):
      fn(types.SimpleNamespace(gemma4_query_pre_attn_scalar_mode="invalid"), 256)

  def test_pyconfig_default_and_validation(self):
    default_cfg = pyconfig.types.MaxTextConfig()
    self.assertEqual(default_cfg.gemma4_query_pre_attn_scalar_mode, "unscaled")
    cfg_default = pyconfig.initialize(["", self._BASE_CONFIG_PATH], model_name="gemma4-e2b", scan_layers=False)
    self.assertEqual(cfg_default.gemma4_query_pre_attn_scalar_mode, "unscaled")

    for mode in ("unscaled", "rescale_32", "inv_sqrt_d"):
      cfg = pyconfig.initialize(
          ["", self._BASE_CONFIG_PATH],
          model_name="gemma4-e2b",
          scan_layers=False,
          gemma4_query_pre_attn_scalar_mode=mode,
      )
      self.assertEqual(cfg.gemma4_query_pre_attn_scalar_mode, mode)

    with self.assertRaisesRegex(ValueError, "gemma4_query_pre_attn_scalar_mode"):
      pyconfig.initialize(
          ["", self._BASE_CONFIG_PATH],
          model_name="gemma4-e2b",
          scan_layers=False,
          gemma4_query_pre_attn_scalar_mode="invalid",
      )

  def test_decoder_layers_apply_per_head_dim_scalar(self):
    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("data",))
    cases = (
        ("unscaled", 1.0, 1.0),
        ("rescale_32", 32.0 / 256.0, 32.0 / 512.0),
        ("inv_sqrt_d", 256.0**-0.5, 512.0**-0.5),
    )

    for mode, expected_local, expected_global in cases:
      with self.subTest(mode=mode):
        cfg_26b = pyconfig.initialize(
            ["", self._BASE_CONFIG_PATH],
            model_name="gemma4-26b",
            scan_layers=False,
            megablox=False,
            gemma4_query_pre_attn_scalar_mode=mode,
        )
        local_26b = nnx.eval_shape(
            lambda c=cfg_26b: gemma4.Gemma4DecoderLayer(
                c,
                mesh,
                common_types.MODEL_MODE_TRAIN,
                rngs=nnx.Rngs(0),
                attention_type=L,
                layer_idx=0,
            )
        )
        global_26b = nnx.eval_shape(
            lambda c=cfg_26b: gemma4.Gemma4DecoderLayer(
                c,
                mesh,
                common_types.MODEL_MODE_TRAIN,
                rngs=nnx.Rngs(0),
                attention_type=G,
                layer_idx=5,
            )
        )
        self.assertAlmostEqual(local_26b.self_attention.query_pre_attn_scalar, expected_local)
        self.assertAlmostEqual(global_26b.self_attention.query_pre_attn_scalar, expected_global)

        cfg_26b_scanned = pyconfig.initialize(
            ["", self._BASE_CONFIG_PATH],
            model_name="gemma4-26b",
            scan_layers=True,
            megablox=False,
            gemma4_query_pre_attn_scalar_mode=mode,
        )
        block_26b = nnx.eval_shape(
            lambda c=cfg_26b_scanned: gemma4.Gemma4ScannableBlock(
                c,
                mesh,
                common_types.MODEL_MODE_TRAIN,
                rngs=nnx.Rngs(0),
                num_of_layers=6,
            )
        )
        self.assertAlmostEqual(block_26b.local_layers.self_attention.query_pre_attn_scalar, expected_local)
        self.assertAlmostEqual(block_26b.global_layer.self_attention.query_pre_attn_scalar, expected_global)

        cfg_e2b = pyconfig.initialize(
            ["", self._BASE_CONFIG_PATH],
            model_name="gemma4-e2b",
            scan_layers=False,
            gemma4_query_pre_attn_scalar_mode=mode,
        )
        for attn_type, layer_idx, expected in (
            (L, 0, expected_local),
            (G, 4, expected_global),
            (L, 15, expected_local),
            (G, 19, expected_global),
        ):
          layer_e2b = nnx.eval_shape(
              lambda c=cfg_e2b, at=attn_type, idx=layer_idx: gemma4_small.Gemma4SmallDecoderLayer(
                  c,
                  mesh,
                  common_types.MODEL_MODE_TRAIN,
                  rngs=nnx.Rngs(0),
                  attention_type=at,
                  layer_idx=idx,
              )
          )
          self.assertAlmostEqual(layer_e2b.self_attention.query_pre_attn_scalar, expected)

  def _build_tiny_config(self, model_name: str, mode: str, **extra_kwargs):
    return pyconfig.initialize(
        ["", self._BASE_CONFIG_PATH],
        model_name=model_name,
        scan_layers=False,
        use_multimodal=False,
        override_model_config=True,
        base_num_decoder_layers=6,
        base_num_query_heads=2,
        base_num_kv_heads=1,
        global_num_kv_heads=1,
        base_emb_dim=64,
        base_mlp_dim=128,
        head_dim=64,
        global_head_dim=128,
        max_target_length=8,
        max_prefill_predict_length=4,
        attention="dot_product",
        dtype="float32",
        weight_dtype="float32",
        float32_qk_product=True,
        float32_logits=True,
        matmul_precision="highest",
        dropout_rate=0.0,
        gemma4_query_pre_attn_scalar_mode=mode,
        **extra_kwargs,
    )

  def test_decoder_layer_forward_pass_matches_folded_query_norm_scale(self):
    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("data",))
    x = jax.random.normal(jax.random.key(0), (1, 8, 64), dtype=jnp.float32)
    positions = jnp.arange(8)[None, :]

    @nnx.jit
    def run_gemma4(layer, inputs, pos):
      out, _ = layer(inputs, None, pos, True, common_types.MODEL_MODE_TRAIN)
      return out

    @nnx.jit
    def run_gemma4_small(layer, inputs, pos, shared_key=None, shared_value=None):
      out, _ = layer(
          inputs,
          None,
          pos,
          True,
          common_types.MODEL_MODE_TRAIN,
          shared_key=shared_key,
          shared_value=shared_value,
      )
      return out

    def assert_matches_folded(make_layer, run_fn, base_cfg, mode_cfgs, head_dim):
      unscaled_layer = make_layer(base_cfg)
      base_state = nnx.state(unscaled_layer)
      out_unscaled = np.asarray(run_fn(unscaled_layer))

      for mode, mode_cfg in mode_cfgs.items():
        expected_scalar = common_types.resolve_gemma4_query_pre_attn_scalar(mode_cfg, head_dim)
        scaled_layer = make_layer(mode_cfg)
        nnx.update(scaled_layer, base_state)
        out_scaled = np.asarray(run_fn(scaled_layer))

        folded_layer = make_layer(base_cfg)
        nnx.update(folded_layer, base_state)
        folded_layer.self_attention.query_norm.scale.value = (
            folded_layer.self_attention.query_norm.scale.value * expected_scalar
        )
        out_folded = np.asarray(run_fn(folded_layer))

        self.assertFalse(
            np.allclose(out_scaled, out_unscaled, rtol=1e-4, atol=1e-4),
            msg=f"Expected mode={mode} (scalar={expected_scalar}) to differ from unscaled.",
        )
        np.testing.assert_allclose(out_scaled, out_folded, rtol=1e-4, atol=1e-4)

    # Gemma4DecoderLayer (local head_dim=64 and global head_dim=128).
    g4_unscaled = self._build_tiny_config("gemma4-31b", "unscaled")
    g4_modes = {m: self._build_tiny_config("gemma4-31b", m) for m in ("rescale_32", "inv_sqrt_d")}
    for attn_type, layer_idx, head_dim in ((L, 0, 64), (G, 5, 128)):
      with self.subTest(layer="Gemma4DecoderLayer", attention_type=attn_type):
        assert_matches_folded(
            lambda cfg, at=attn_type, idx=layer_idx: gemma4.Gemma4DecoderLayer(
                cfg, mesh, common_types.MODEL_MODE_TRAIN, rngs=nnx.Rngs(1), attention_type=at, layer_idx=idx
            ),
            lambda layer: run_gemma4(layer, x, positions),
            g4_unscaled,
            g4_modes,
            head_dim,
        )

    # Gemma4SmallDecoderLayer (non-shared and KV-shared, local and global).
    small_extra = {"num_kv_shared_layers": 3, "hidden_size_per_layer_input": 0}
    small_unscaled = self._build_tiny_config("gemma4-e2b", "unscaled", **small_extra)
    small_modes = {m: self._build_tiny_config("gemma4-e2b", m, **small_extra) for m in ("rescale_32", "inv_sqrt_d")}

    local_donor = gemma4_small.Gemma4SmallDecoderLayer(
        small_unscaled, mesh, common_types.MODEL_MODE_TRAIN, rngs=nnx.Rngs(2), attention_type=L, layer_idx=0
    )
    global_donor = gemma4_small.Gemma4SmallDecoderLayer(
        small_unscaled, mesh, common_types.MODEL_MODE_TRAIN, rngs=nnx.Rngs(3), attention_type=G, layer_idx=1
    )
    local_k, local_v = local_donor.compute_shared_kv(x, positions)
    global_k, global_v = global_donor.compute_shared_kv(x, positions)

    small_cases = (
        ("local_non_shared", L, 0, 64, None, None),
        ("global_non_shared", G, 1, 128, None, None),
        ("local_kv_shared", L, 3, 64, local_k, local_v),
        ("global_kv_shared", G, 4, 128, global_k, global_v),
    )
    for name, attn_type, layer_idx, head_dim, sk, sv in small_cases:
      with self.subTest(layer="Gemma4SmallDecoderLayer", case=name):
        assert_matches_folded(
            lambda cfg, at=attn_type, idx=layer_idx: gemma4_small.Gemma4SmallDecoderLayer(
                cfg, mesh, common_types.MODEL_MODE_TRAIN, rngs=nnx.Rngs(4), attention_type=at, layer_idx=idx
            ),
            lambda layer, k=sk, v=sv: run_gemma4_small(layer, x, positions, shared_key=k, shared_value=v),
            small_unscaled,
            small_modes,
            head_dim,
        )

  def test_hf_param_hooks_fold_query_pre_attn_scalar(self):
    hf_cfg = {
        "text_config": {
            "hidden_size": 128,
            "num_hidden_layers": 7,
            "num_kv_shared_layers": 2,
            "hidden_size_per_layer_input": 0,
            "num_experts": 1,
        },
        "vision_config": {"num_hidden_layers": 1, "standardize": True},
    }

    for mode, expected_local, expected_global in (
        ("unscaled", 1.0, 1.0),
        ("rescale_32", 32.0 / 256.0, 32.0 / 512.0),
        ("inv_sqrt_d", 256.0**-0.5, 512.0**-0.5),
    ):
      mt_cfg = types.SimpleNamespace(
          gemma4_query_pre_attn_scalar_mode=mode,
          qk_norm_with_scale=True,
          v_norm_with_scale=False,
          share_kv_projections=False,
          use_multimodal=False,
      )
      local_w = np.linspace(0.5, 1.5, 256, dtype=np.float32)
      global_w = jnp.linspace(0.5, 1.5, 512, dtype=jnp.bfloat16)

      # Gemma4 scanned + remainder + vision + unscanned.
      for scan_layers in (True, False):
        to_hf = param_mapping.GEMMA4_MAXTEXT_TO_HF_PARAM_HOOK_FN(
            hf_cfg, mt_cfg, scan_layers=scan_layers, saving_to_hf=True
        )
        to_mt = param_mapping.GEMMA4_MAXTEXT_TO_HF_PARAM_HOOK_FN(
            hf_cfg, mt_cfg, scan_layers=scan_layers, saving_to_hf=False
        )
        if scan_layers:
          local_key = "params-decoder-scanned_blocks-local_layers-self_attention-query_norm-scale"
          global_key = "params-decoder-scanned_blocks-global_layer-self_attention-query_norm-scale"
          rem_key = "params-decoder-layers_remainder-layers_0-self_attention-query_norm-scale"
          k_key = "params-decoder-scanned_blocks-local_layers-self_attention-key_norm-scale"
        else:
          local_key = "params-decoder-layers_0-self_attention-query_norm-scale"
          global_key = "params-decoder-layers_5-self_attention-query_norm-scale"
          rem_key = None
          k_key = "params-decoder-layers_0-self_attention-key_norm-scale"

        exported_local = to_hf[local_key](local_w, (256,))
        np.testing.assert_allclose(exported_local, local_w * expected_local, rtol=1e-6, atol=1e-6)
        self.assertEqual(exported_local.dtype, local_w.dtype)
        np.testing.assert_allclose(to_mt[local_key](exported_local, (256,)), local_w, rtol=1e-6, atol=1e-6)

        exported_global = to_hf[global_key](global_w, (512,))
        self.assertEqual(exported_global.dtype, global_w.dtype)
        np.testing.assert_allclose(
            np.asarray(exported_global, dtype=np.float32),
            np.asarray(global_w, dtype=np.float32) * expected_global,
            rtol=1e-2,
            atol=1e-2,
        )
        np.testing.assert_allclose(
            np.asarray(to_mt[global_key](exported_global, (512,)), dtype=np.float32),
            np.asarray(global_w, dtype=np.float32),
            rtol=1e-2,
            atol=1e-2,
        )

        if rem_key is not None:
          np.testing.assert_allclose(to_hf[rem_key](local_w, (256,)), local_w * expected_local, rtol=1e-6, atol=1e-6)

        # key_norm and vision_encoder query_norm must remain unscaled.
        np.testing.assert_array_equal(to_hf[k_key](local_w, (256,)), local_w)
        vis_key = "params-vision_encoder-Gemma4VisionEncoderLayer_0-layer_0-attention-query_norm-scale"
        np.testing.assert_array_equal(to_hf[vis_key](local_w, (256,)), local_w)

      # Gemma4 small (unscanned).
      small_to_hf = param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_HOOK_FN(
          hf_cfg, mt_cfg, scan_layers=False, saving_to_hf=True
      )
      small_to_mt = param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_HOOK_FN(
          hf_cfg, mt_cfg, scan_layers=False, saving_to_hf=False
      )
      small_local_key = "params-decoder-layers_0-self_attention-query_norm-scale"
      small_global_key = "params-decoder-layers_4-self_attention-query_norm-scale"
      exported_small_local = small_to_hf[small_local_key](local_w, (256,))
      np.testing.assert_allclose(exported_small_local, local_w * expected_local, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(
          small_to_mt[small_local_key](exported_small_local, (256,)), local_w, rtol=1e-6, atol=1e-6
      )
      exported_small_global = small_to_hf[small_global_key](global_w, (512,))
      np.testing.assert_allclose(
          np.asarray(exported_small_global, dtype=np.float32),
          np.asarray(global_w, dtype=np.float32) * expected_global,
          rtol=1e-2,
          atol=1e-2,
      )

    no_scale_cfg = types.SimpleNamespace(
        gemma4_query_pre_attn_scalar_mode="rescale_32",
        qk_norm_with_scale=False,
        v_norm_with_scale=False,
        share_kv_projections=False,
        use_multimodal=False,
    )
    with self.assertRaisesRegex(ValueError, "qk_norm_with_scale"):
      param_mapping.GEMMA4_MAXTEXT_TO_HF_PARAM_HOOK_FN(hf_cfg, no_scale_cfg, scan_layers=False, saving_to_hf=True)
    with self.assertRaisesRegex(ValueError, "qk_norm_with_scale"):
      param_mapping.GEMMA4_SMALL_MAXTEXT_TO_HF_PARAM_HOOK_FN(hf_cfg, no_scale_cfg, scan_layers=False, saving_to_hf=True)


if __name__ == "__main__":
  unittest.main()
