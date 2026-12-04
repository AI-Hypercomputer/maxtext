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

"""Tests for Topology and rl_dtype_policy."""

import json
import types
import unittest

from absl.testing import absltest
import jax.numpy as jnp
import numpy as np

from maxtext.integration.vllm import serving_rules
from maxtext.weights import rules


def _make_cfg(**overrides):
  """Returns a scaled-down Qwen3.5 MoE rollout config namespace with `overrides` applied."""
  defaults = dict(  # pylint: disable=use-dict-literal
      model_name="qwen3.5-35b-a3b",
      decoder_block="qwen3_5",
      num_decoder_layers=4,
      emb_dim=64,
      num_query_heads=4,
      num_kv_heads=2,
      head_dim=16,
      mlp_dim=64,
      moe_mlp_dim=64,
      vocab_size=128,
      num_experts=4,
      shared_experts=1,
      logits_via_embedding=False,
      inhomogeneous_layer_cycle_interval=4,
      dtype="bfloat16",
      weight_dtype="bfloat16",
      rollout_weight_dtype="",
      rollout_backend="maxtext",
      rollout_tensor_parallelism=2,
      kv_tp_size=1,
      moe_mlp_tp_size=1,
      prefuse_moe_weights=True,
      rollout_prefuse_moe_weights=None,
      padded_base_moe_mlp_dim=None,
      fp8_moe=False,
      rollout_fp8_moe=False,
      weight_block_size=None,
      unquantized_modules=(),
      vllm_additional_config=None,
      enable_dp_attention=False,
      enable_expert_parallel=False,
      gdn_num_key_heads=2,
      gdn_num_value_heads=4,
      gdn_key_head_dim=16,
      gdn_value_head_dim=16,
      gdn_conv_kernel_dim=4,
  )
  defaults.update(overrides)
  return types.SimpleNamespace(**defaults)


class TopologyAndHelpersTest(unittest.TestCase):

  def test_parse_bool_and_normalize_target_dtype(self):
    self.assertTrue(serving_rules.parse_bool(True))
    self.assertFalse(serving_rules.parse_bool(False))
    self.assertTrue(serving_rules.parse_bool("yes"))
    self.assertFalse(serving_rules.parse_bool("0"))
    with self.assertRaises(ValueError):
      serving_rules.parse_bool("maybe")

    self.assertIsNone(serving_rules.normalize_target_dtype(None))
    self.assertIsNone(serving_rules.normalize_target_dtype(""))
    self.assertIsNone(serving_rules.normalize_target_dtype("auto"))
    self.assertEqual(serving_rules.normalize_target_dtype("torch.bfloat16"), jnp.bfloat16)

    # Mock torch dtype object without importing torch.
    mock_torch_cls = type("dtype", (), {"__module__": "torch", "__str__": lambda self: "torch.bfloat16"})
    self.assertEqual(serving_rules.normalize_target_dtype(mock_torch_cls()), jnp.bfloat16)

  def test_topology_from_config_precedence_dcp_raiden_and_additional_config(self):
    # Raiden default-TP: kv_tp_size=1, moe_mlp_tp_size=1 -> kv_tp=1, moe_tp=tp.
    cfg = _make_cfg(rollout_tensor_parallelism=4, kv_tp_size=1, moe_mlp_tp_size=1, padded_base_moe_mlp_dim=128)
    topo = serving_rules.Topology.from_config(cfg)
    self.assertEqual((topo.tp, topo.kv_tp, topo.moe_tp), (4, 1, 4))
    self.assertEqual(topo.padded_base_moe_mlp_dim, 128)

    # DCP Raiden: kv_tp_size=4, moe_mlp_tp_size=1 -> kv_tp=4, moe_tp=1.
    cfg_dcp = _make_cfg(rollout_tensor_parallelism=4, kv_tp_size=4, moe_mlp_tp_size=1)
    topo_dcp = serving_rules.Topology.from_config(cfg_dcp)
    self.assertEqual((topo_dcp.kv_tp, topo_dcp.moe_tp), (4, 1))

    # Explicit sharding_hints={"padded_base_moe_mlp_dim": None} suppresses non-None trainer config.
    hints = {
        "tensor_parallel_size": 8,
        "kv_tp_size": 4,
        "moe_mlp_tp_size": 2,
        "padded_base_moe_mlp_dim": None,
        "fp8_moe": "true",
        "prefuse_moe": "false",
        "target_dtype": "float32",
        "enable_dp_attention": True,
        "attn_dp_size": 2,
        "enable_expert_parallel": True,
    }
    topo_h = serving_rules.Topology.from_config(cfg, sharding_hints=hints)
    self.assertEqual((topo_h.tp, topo_h.kv_tp, topo_h.moe_tp), (8, 4, 2))
    self.assertIsNone(topo_h.padded_base_moe_mlp_dim)
    self.assertTrue(topo_h.fp8_moe)
    self.assertFalse(topo_h.prefuse_moe)
    self.assertEqual(topo_h.target_dtype, jnp.float32)
    self.assertTrue(topo_h.vllm_enable_dp_attention)
    self.assertEqual(topo_h.vllm_attn_dp, 2)
    self.assertTrue(topo_h.vllm_use_ep)

    # vllm_additional_config JSON string & Python repr + config.enable_dp_attention on Raiden.
    add_blob = {"sharding": {"sharding_strategy": {"tensor_parallelism": 4, "expert_parallelism": 2, "attn_dp_size": 2}}}
    for raw_blob in (json.dumps(add_blob), repr(add_blob)):
      cfg_add = _make_cfg(
          rollout_tensor_parallelism=1,
          vllm_additional_config=raw_blob,
          enable_dp_attention=True,
          weight_dtype="float32",
          rollout_weight_dtype="float32",
      )
      topo_vx = serving_rules.Topology.from_config(cfg_add, backend="vllm_torchax")
      self.assertEqual(topo_vx.tp, 4)
      self.assertTrue(topo_vx.vllm_use_ep)
      self.assertTrue(topo_vx.vllm_enable_dp_attention)
      self.assertEqual(topo_vx.vllm_attn_dp, 2)
      # backend="vllm_torchax" defaults target_dtype to bfloat16 ignoring float32 pyconfig.
      self.assertEqual(topo_vx.target_dtype, jnp.bfloat16)

    # backend=None resolves config.rollout_backend, so vllm_torchax and vllm_torch keep the bfloat16 default.
    for backend_name in ("vllm_torchax", "vllm_torch"):
      cfg_hf = _make_cfg(rollout_backend=backend_name, weight_dtype="float32", rollout_weight_dtype="float32")
      self.assertEqual(serving_rules.Topology.from_config(cfg_hf).target_dtype, jnp.bfloat16)
      self.assertEqual(serving_rules.Topology.from_config(cfg_hf, backend="maxtext").target_dtype, jnp.float32)
      self.assertEqual(
          serving_rules.Topology.from_config(cfg_hf, sharding_hints={"target_dtype": "float16"}).target_dtype,
          jnp.float16,
      )

  def test_rl_dtype_policy_preserves_non_floating_full_precision_and_a_log(self):
    cfg = _make_cfg(weight_dtype="bfloat16", rollout_weight_dtype="bfloat16")
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    topo = serving_rules.Topology.from_config(cfg)
    pol_mt = serving_rules.rl_dtype_policy(cfg, spec, topo, backend="maxtext")
    self.assertIsNone(pol_mt(("params-x",), ("params-x",), np.dtype(np.int32)))
    self.assertEqual(
        pol_mt(("Tid2EidVar-decoder-t",), ("Tid2EidVar-decoder-t",), np.dtype(np.float32)), np.dtype(np.float32)
    )
    self.assertEqual(
        pol_mt(("MoEBiasVar-decoder-b",), ("MoEBiasVar-decoder-b",), np.dtype(np.float32)), np.dtype(np.float32)
    )
    self.assertEqual(
        pol_mt(
            ("params-decoder-layers_0-attention-A_log",),
            ("params-decoder-layers_0-attention-A_log",),
            np.dtype(jnp.bfloat16),
        ),
        np.dtype(jnp.bfloat16),
    )

    pol_vx = serving_rules.rl_dtype_policy(cfg, spec, topo, backend="vllm_torchax")
    self.assertEqual(
        pol_vx(("params-a",), ("vllm_model.language_model.model.layers.0.linear_attn.A_log",), np.dtype(jnp.bfloat16)),
        np.dtype(np.float32),
    )

    # vllm_torch defaults A_log -> fp32 and honors explicit rollout_item_sizes overrides.
    pol_vt = serving_rules.rl_dtype_policy(cfg, spec, topo, backend="vllm_torch")
    self.assertEqual(
        pol_vt(("params-a",), ("model.layers.0.linear_attn.A_log",), np.dtype(jnp.bfloat16)),
        np.dtype(np.float32),
    )
    topo_fp16 = serving_rules.Topology.from_config(cfg, backend="vllm_torch", target_dtype="float16")
    pol_sizes = serving_rules.rl_dtype_policy(
        cfg,
        spec,
        topo_fp16,
        backend="vllm_torch",
        rollout_item_sizes={"model.layers.0.mlp.gate.weight": 4, "model.layers.0.linear_attn.A_log": 2},
    )
    self.assertEqual(
        pol_sizes(("params-g",), ("model.layers.0.mlp.gate.weight",), np.dtype(jnp.bfloat16)),
        np.dtype(np.float32),
    )
    self.assertEqual(
        pol_sizes(("params-a",), ("model.layers.0.linear_attn.A_log",), np.dtype(np.float32)),
        np.dtype(np.float16),
    )
    self.assertIsNone(pol_sizes(("params-g",), ("model.layers.0.mlp.gate.weight",), np.dtype(np.int32)))
    # A key absent from rollout_item_sizes falls back to the default rules.
    self.assertEqual(pol_sizes(("params-n",), ("model.norm.weight",), np.dtype(jnp.bfloat16)), np.dtype(np.float16))
    e_score_key = "vllm_model.language_model.model.layers.0.mlp.gate.e_score_correction_bias"
    self.assertEqual(pol_vx(("params-b",), (e_score_key,), np.dtype(jnp.bfloat16)), np.dtype(np.float32))

  def test_overrides_beat_hints_item_size_canonical_keys_and_b3_passthrough(self):
    cfg = _make_cfg(padded_base_moe_mlp_dim=128)
    hints = {"tensor_parallel_size": 8, "fp8_moe": "true", "padded_base_moe_mlp_dim": 256}
    overrides = {"tp": 2, "fp8_moe": False, "padded_base_moe_mlp_dim": None}
    topo = serving_rules.Topology.from_config(cfg, sharding_hints=hints, **overrides)
    self.assertEqual(topo.tp, 2)
    self.assertFalse(topo.fp8_moe)
    self.assertIsNone(topo.padded_base_moe_mlp_dim)
    # A sharding_hints key name is not an override name, so it must not be dropped silently.
    with self.assertRaisesRegex(TypeError, "tensor_parallel_size"):
      serving_rules.Topology.from_config(cfg, tensor_parallel_size=8)

    # Raiden metadata keys drop wrapper roots and unfold indices; an exact key still wins.
    bf16 = np.dtype(jnp.bfloat16)
    spec = rules.ModelSpec.from_maxtext_config(cfg)
    topo_vt = serving_rules.Topology.from_config(cfg, backend="vllm_torch")
    sizes = {"layers.0.mlp.gate.weight": 4, "model.norm.weight": 2, "norm.weight": 4, "fp8.weight": 1, "fp64.weight": 8}
    pol = serving_rules.rl_dtype_policy(cfg, spec, topo_vt, backend="vllm_torch", rollout_item_sizes=sizes)
    self.assertEqual(pol(("params-g",), ("model.layers.0.mlp.gate.weight",), bf16), np.dtype(np.float32))
    self.assertEqual(pol(("params-g",), ("base.layers_0.mlp.gate.weight.value",), bf16), np.dtype(np.float32))
    self.assertEqual(pol(("params-n",), ("model.norm.weight",), np.dtype(np.float32)), bf16)
    self.assertEqual(pol(("params-q",), ("fp8.weight",), bf16), np.dtype("float8_e4m3fn"))
    with self.assertRaisesRegex(ValueError, "item size 8"):
      pol(("params-d",), ("fp64.weight",), bf16)

    # B3: an FP8 trainer syncing to an FP8 sampler keeps every leaf's dtype unless fp8_moe re-quantizes.
    cfg_fp8 = _make_cfg(weight_dtype="float8_e4m3fn", weight_block_size=16)
    spec_fp8 = rules.ModelSpec.from_maxtext_config(cfg_fp8)
    for fp8_moe, expected in ((False, None), (True, np.dtype("float8_e4m3fn"))):
      topo_fp8 = serving_rules.Topology.from_config(cfg_fp8, fp8_moe=fp8_moe)
      pol_b3 = serving_rules.rl_dtype_policy(cfg_fp8, spec_fp8, topo_fp8)
      self.assertEqual(pol_b3(("params-x",), ("params-x",), bf16), expected)


if __name__ == "__main__":
  absltest.main()
