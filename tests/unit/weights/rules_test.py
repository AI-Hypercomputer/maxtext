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

"""Tests for typed bidirectional rules, builders, ModelSpec, and Family."""

import dataclasses
import enum
import types
import unittest

from absl.testing import absltest
import jax.numpy as jnp
import numpy as np

from maxtext.weights import errors
from maxtext.weights import ops
from maxtext.weights import rules


class _FakeDType(str, enum.Enum):
  BF16 = "bfloat16"
  FP8 = "float8_e4m3fn"


class BuildersAndMetadataTest(unittest.TestCase):

  def test_query_scale_exact_float32_constants(self):
    # Literal float32 values of sqrt(head_dim) and 1/sqrt(head_dim), widened to Python floats.
    expected = {
        64: (8.0, 0.125),
        96: (9.797959327697754, 0.10206207633018494),
        112: (10.58300495147705, 0.09449111670255661),
        128: (11.313708305358887, 0.0883883461356163),
        192: (13.856406211853027, 0.07216878235340118),
    }
    for head_dim, (expected_fwd, expected_rev) in expected.items():
      step = rules.QueryScale(head_dim)
      self.assertEqual(step.to_hf, ({"scale": {"factor": expected_fwd}},))
      self.assertEqual(step.to_maxtext, ({"scale": {"factor": expected_rev}},))

  def test_structural_builders_and_rope_permute_non_power_of_4(self):
    rng = np.random.default_rng(19)
    # head_dim=6 is not a power of 4 so wrong RoPE permutation cannot self-cancel.
    x = rng.standard_normal((4, 2, 6)).astype(np.float32)
    rope = rules.RopePermute(x.shape, head_dim=6, axis=-1)
    y = ops.execute(rope.to_hf, np, (x,))[0]
    expected_hf = np.concatenate((x[..., ::2], x[..., 1::2]), axis=-1)
    np.testing.assert_array_equal(y, expected_hf)
    back = ops.execute(rope.to_maxtext, np, (y,))[0]
    np.testing.assert_array_equal(back, x)

    # Transpose, PermuteConv, Reshape, Add, Unpad round-trips.
    t = rules.Transpose((2, 0, 1))
    np.testing.assert_array_equal(ops.execute(t.to_maxtext, np, ops.execute(t.to_hf, np, (x,)))[0], x)
    c = rules.PermuteConv((2, 1, 0))
    np.testing.assert_array_equal(ops.execute(c.to_maxtext, np, ops.execute(c.to_hf, np, (x,)))[0], x)
    r = rules.Reshape((4, 2, 6), (8, 6))
    np.testing.assert_array_equal(ops.execute(r.to_maxtext, np, ops.execute(r.to_hf, np, (x,)))[0], x)
    a = rules.Add(-1.0)
    self.assertEqual(a.to_hf, ({"add": {"value": -1.0}},))
    self.assertEqual(a.to_maxtext, ({"add": {"value": 1.0}},))
    u = rules.Unpad(0, (0, 2))
    self.assertEqual(u.to_hf, ({"unpad": {"axis": 0, "sizes": [0, 2]}},))
    self.assertEqual(u.to_maxtext, ({"pad": {"axis": 0, "sizes": [0, 2]}},))
    padded = np.concatenate([x, np.zeros((2, 2, 6), dtype=np.float32)], axis=0)
    unpadded = ops.execute(u.to_hf, np, (padded,))[0]
    np.testing.assert_array_equal(unpadded, x)
    np.testing.assert_array_equal(ops.execute(u.to_maxtext, np, (unpadded,))[0], padded)

  def test_rule_normalization_tower_and_optional(self):
    wr = rules.WeightRenaming("a", "b", tower="vision", optional=True)
    self.assertEqual(wr.tower, "vision")
    self.assertTrue(wr.optional)

    wc = rules.WeightConverter("a", "b", [rules.Transpose((1, 0))], tower="mtp", optional=True)
    self.assertEqual(wc.maxtext, ("a",))
    self.assertEqual(wc.hf, ("b",))
    self.assertEqual(wc.tower, "mtp")
    self.assertTrue(wc.optional)

  def test_family_requires_callable_rules(self):
    fam = rules.Family(name="demo", rules=lambda _s: [], model_names=("demo-1b",), test_configs=("demo-1b",))
    self.assertEqual(fam.name, "demo")
    with self.assertRaises(errors.PlanError) as ctx:
      rules.Family(name="bad", rules=None, model_names=(), test_configs=())  # type: ignore[arg-type]
    self.assertEqual(ctx.exception.kind, "invalid_rule")


class ModelSpecTest(unittest.TestCase):

  def _base_cfg(self, **overrides):
    """Returns a scaled-down Qwen3.5 MoE config namespace with `overrides` applied."""
    defaults = dict(  # pylint: disable=use-dict-literal
        model_name="qwen3.5-35b-a3b",
        decoder_block="qwen3_5",
        num_decoder_layers=4,
        emb_dim=256,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=256,
        mlp_dim=256,
        moe_mlp_dim=256,
        vocab_size=1000,
        num_experts=4,
        shared_experts=1,
        logits_via_embedding=False,
        inhomogeneous_layer_cycle_interval=4,
        weight_dtype=_FakeDType.BF16,
        weight_block_size=None,
        gdn_num_key_heads=2,
        gdn_num_value_heads=4,
        gdn_key_head_dim=128,
        gdn_value_head_dim=128,
        gdn_conv_kernel_dim=4,
        use_multimodal=False,
        num_hidden_layers_for_vit=27,
        hidden_size_for_vit=1152,
        intermediate_size_for_vit=4304,
        num_attention_heads_for_vit=16,
        out_hidden_size_for_vit=256,
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)

  def test_from_maxtext_config_and_from_configs_precedence(self):
    spec = rules.ModelSpec.from_maxtext_config(self._base_cfg())
    self.assertTrue(spec.hf_expert_axis_grouped)
    self.assertTrue(spec.hf_disk_fused_gate_up)
    self.assertEqual(spec.hf_prefix, "model.language_model")
    self.assertIsNone(spec.hf_vocab_size)
    self.assertEqual(spec.weight_dtype, np.dtype(jnp.bfloat16))
    self.assertIsNone(spec.hf_vision_layers)
    self.assertEqual(spec.vision_num_layers, 0)

    spec_other = rules.ModelSpec.from_maxtext_config(self._base_cfg(decoder_block="qwen3_moe"))
    self.assertEqual(spec_other.hf_prefix, "model")
    self.assertFalse(spec_other.hf_expert_axis_grouped)
    self.assertFalse(spec_other.hf_disk_fused_gate_up)
    self.assertEqual(spec_other.gdn_num_key_heads, 0)

    spec_mm = rules.ModelSpec.from_maxtext_config(self._base_cfg(use_multimodal=True))
    self.assertEqual(spec_mm.vision_num_layers, 27)
    self.assertIsNone(spec_mm.hf_vision_layers)

    hf_cfg = {
        "vision_config": {"depth": 12},
        "text_config": {"num_nextn_predict_layers": 1, "vocab_size": 900},
        "audio_config": {"encoder_layers": 8},
        "hf_expert_axis_grouped": False,
        "hf_disk_fused_gate_up": False,
    }
    spec_hf = rules.ModelSpec.from_configs(self._base_cfg(use_multimodal=False), hf_cfg=hf_cfg)
    self.assertEqual(spec_hf.hf_vision_layers, 12)
    self.assertEqual(spec_hf.hf_mtp_num_layers, 1)
    self.assertEqual(spec_hf.hf_audio_layers, 8)
    self.assertEqual(spec_hf.hf_vocab_size, 900)
    self.assertFalse(spec_hf.hf_expert_axis_grouped)
    self.assertFalse(spec_hf.hf_disk_fused_gate_up)

    # Alternate HF depth keys used by Qwen3.5 (`mtp_num_hidden_layers`) and ViTs (`num_hidden_layers`).
    spec_alt = rules.ModelSpec.from_configs(
        self._base_cfg(),
        hf_cfg={"vision_config": {"num_hidden_layers": 27}, "text_config": {"mtp_num_hidden_layers": 1}},
    )
    self.assertEqual(spec_alt.hf_vision_layers, 27)
    self.assertEqual(spec_alt.hf_mtp_num_layers, 1)

    for bad_vocab in (0, -1, 1001, True):
      with self.assertRaises(errors.PlanError) as ctx:
        rules.ModelSpec.from_configs(self._base_cfg(), hf_cfg={"text_config": {"vocab_size": bad_vocab}})
      self.assertEqual(ctx.exception.kind, "invalid_rule")
    with self.assertRaises(errors.PlanError) as ctx:
      dataclasses.replace(spec, hf_prefix="")
    self.assertEqual(ctx.exception.kind, "invalid_rule")

    # A flat text-only HF config keeps its text keys but must not leak depths into absent towers.
    flat_cfg = {"num_hidden_layers": 32, "encoder_layers": 6, "num_nextn_predict_layers": 2}
    spec_flat = rules.ModelSpec.from_configs(self._base_cfg(), hf_cfg=flat_cfg)
    self.assertIsNone(spec_flat.hf_vision_layers)
    self.assertIsNone(spec_flat.hf_audio_layers)
    self.assertEqual(spec_flat.hf_mtp_num_layers, 2)
    spec_ns = rules.ModelSpec.from_configs(self._base_cfg(), hf_cfg=types.SimpleNamespace(num_hidden_layers=32))
    self.assertIsNone(spec_ns.hf_vision_layers)

    spec_dense = rules.ModelSpec.from_maxtext_config(
        self._base_cfg(num_experts=1, moe_mlp_dim=-1, weight_dtype=None, logits_via_embedding=True)
    )
    self.assertIsNone(spec_dense.hf_expert_axis_grouped)
    self.assertFalse(spec_dense.hf_disk_fused_gate_up)
    self.assertEqual(spec_dense.moe_mlp_dim, spec_dense.mlp_dim)
    self.assertEqual(spec_dense.weight_dtype, np.dtype(np.float32))
    self.assertTrue(spec_dense.tie_word_embeddings)

  def test_fp8_block_size_normalization_and_quant_block_indivisible(self):
    for raw_bs in (128, [128], [128, 128]):
      spec = rules.ModelSpec.from_maxtext_config(self._base_cfg(weight_dtype=_FakeDType.FP8, weight_block_size=raw_bs))
      self.assertEqual(spec.weight_block_size, 128)
      self.assertFalse(spec.hf_expert_axis_grouped)
      self.assertFalse(spec.hf_disk_fused_gate_up)

    # Linear/MoE dims smaller than weight_block_size stay unblocked (DenseGeneral/RoutedMoE); non-GDN ignores GDN defaults.
    spec_small = rules.ModelSpec.from_maxtext_config(
        self._base_cfg(weight_dtype=_FakeDType.FP8, weight_block_size=128, head_dim=64, moe_mlp_dim=64)
    )
    self.assertEqual(spec_small.moe_mlp_dim, 64)
    spec_non_gdn = rules.ModelSpec.from_maxtext_config(
        self._base_cfg(
            decoder_block="qwen3_moe",
            weight_dtype=_FakeDType.FP8,
            weight_block_size=256,
            emb_dim=512,
            mlp_dim=512,
            moe_mlp_dim=512,
            head_dim=256,
        )
    )
    self.assertEqual(spec_non_gdn.gdn_num_key_heads, 0)

    for bad_bs in ([128, 64], [128, 128, 128], 0, -16, True, "128"):
      with self.assertRaises(errors.PlanError) as ctx:
        rules.ModelSpec.from_maxtext_config(self._base_cfg(weight_dtype=_FakeDType.FP8, weight_block_size=bad_bs))
      self.assertEqual(ctx.exception.kind, "invalid_rule")
    for bad_direct_bs in (0, -128, True):
      with self.assertRaises(errors.PlanError) as ctx:
        dataclasses.replace(spec_small, weight_block_size=bad_direct_bs)
      self.assertEqual(ctx.exception.kind, "invalid_rule")

    # Indivisible emb_dim and small/indivisible GDN head dims fail with quant_block_indivisible.
    for overrides in ({"emb_dim": 192}, {"gdn_key_head_dim": 64}, {"gdn_value_head_dim": 64}):
      with self.assertRaises(errors.PlanError) as ctx:
        rules.ModelSpec.from_maxtext_config(
            self._base_cfg(weight_dtype="float8_e4m3fn", weight_block_size=128, **overrides)
        )
      self.assertEqual(ctx.exception.kind, "quant_block_indivisible")


if __name__ == "__main__":
  absltest.main()
