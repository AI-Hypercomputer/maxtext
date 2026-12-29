# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for GLM-5.3-Flash configuration, sharding, and validation guards."""

import importlib
import json
import pathlib
import sys
import types
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.configs.components import DType
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.glm5_3_flash.glm5_config import Glm5ModelConfig
from maxtext.m3.models.glm5_3_flash.modeling_glm5_3_flash import create_glm5_3_flash_model
from maxtext.m3.models.glm5_3_flash.modeling_glm5_3_flash import Glm5Model
from maxtext.m3.models.glm5_3_flash.modeling_glm5_3_flash import Glm5Sharding
from maxtext.m3.models.glm5_3_flash.modeling_glm5_3_flash import validate_no_packing
from tests.utils import m3_test_utils
import numpy as np


class Glm5ConfigTest(absltest.TestCase):
  """Tests for Glm5ModelConfig invariants, loud guards, and pyconfig integration."""

  def test_default_config_invariants(self):
    c = Glm5ModelConfig.glm5_3_flash()
    self.assertEqual((c.num_hidden_layers, c.first_k_dense_replace), (45, 3))
    self.assertEqual((c.vocab_size, c.intermediate_size), (154880, 12288))
    self.assertEqual((c.hidden_size, c.moe_intermediate_size), (4096, 2048))
    self.assertEqual((c.routed_scaling_factor, c.n_routed_experts), (2.5, 288))
    self.assertEqual((c.num_experts_per_tok, c.n_shared_experts), (8, 1))
    self.assertEqual((c.linear_num_key_heads, c.linear_key_head_dim), (64, 128))
    self.assertEqual((c.linear_num_heads, c.linear_head_dim), (64, 128))
    self.assertEqual((c.linear_conv_kernel_dim, c.linear_lower_bound), (4, -5.0))
    self.assertEqual((c.num_attention_heads, c.num_key_value_heads), (64, 64))
    self.assertEqual((c.q_lora_rank, c.kv_lora_rank), (1536, 512))
    self.assertEqual((c.v_head_dim, c.qk_head_dim), (256, 256))
    self.assertEqual((c.qk_nope_head_dim, c.qk_rope_head_dim), (256, 0))
    self.assertEqual((c.hc_sinkhorn_iters, c.hc_mult), (20, 4))
    self.assertEqual((c.index_topk, c.index_kpool, c.hc_eps), (2048, 4, 1e-6))
    self.assertTrue(c.index_kpool_always_select_tail)
    self.assertEqual(c.indexer_loss_scaling_factor, 0.0)
    self.assertEqual(c.rms_norm_eps, 1e-5)
    self.assertEqual(c.kda_implementation, "mosaic")
    self.assertEqual((c.router_aux_loss_coef, c.swiglu_limit), (0.001, 10.0))
    self.assertEqual(c.dsa_attention_implementation, "dense_mask")
    self.assertEqual(c.param_dtype, DType.FLOAT32)
    self.assertEqual(c.compute_dtype, DType.BFLOAT16)
    self.assertEqual((len(c.resolved_layer_types), set(c.resolved_indexer_types)), (45, {"full"}))
    self.assertEqual(c.resolved_layer_types.count("linear_attention"), 34)
    self.assertEqual(c.resolved_layer_types.count("full_attention"), 11)

  def test_import_glm5_config_does_not_import_tokamax(self):
    cfg_mod = Glm5ModelConfig.__module__
    pkg_mod = cfg_mod.rsplit(".", 1)[0]
    saved_modules = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith((cfg_mod, pkg_mod, "tokamax"))}
    try:
      importlib.import_module(cfg_mod)
      importlib.import_module(pkg_mod)
      self.assertFalse(
          any(m == "tokamax" or m.startswith("tokamax.") for m in sys.modules),
          [m for m in sys.modules if "tokamax" in m],
      )
    finally:
      for k in list(sys.modules):
        if k.startswith((cfg_mod, pkg_mod, "tokamax")) and k not in saved_modules:
          sys.modules.pop(k, None)
      sys.modules.update(saved_modules)
      for k, mod in saved_modules.items():
        parent_name, _, attr_name = k.rpartition(".")
        if parent_name in sys.modules:
          setattr(sys.modules[parent_name], attr_name, mod)

  def test_matches_published_hf_text_config(self):
    # Provenance: checked-in copy of published zai-org/GLM-5.3-Flash/config.json
    config_path = pathlib.Path(__file__).parent / "testdata" / "glm5_3_flash_config.json"
    with config_path.open("r", encoding="utf-8") as f:
      hf_root = json.load(f)
    hf_text_config = hf_root["text_config"]
    c = Glm5ModelConfig.glm5_3_flash()
    self.assertEqual(c.vocab_size, hf_text_config["vocab_size"])
    self.assertEqual(c.hidden_size, hf_text_config["hidden_size"])
    self.assertEqual(c.num_hidden_layers, hf_text_config["num_hidden_layers"])
    expected_mlp = ["dense"] * c.first_k_dense_replace + ["sparse"] * (c.num_hidden_layers - c.first_k_dense_replace)
    self.assertEqual(expected_mlp, hf_text_config["mlp_layer_types"])
    self.assertEqual(c.hc_eps, hf_text_config["hc_eps"])
    self.assertEqual(c.hc_mult, hf_text_config["hc_mult"])
    self.assertEqual(c.hc_sinkhorn_iters, hf_text_config["hc_sinkhorn_iters"])
    self.assertEqual(c.index_head_dim, hf_text_config["index_head_dim"])
    self.assertEqual(c.index_kpool, hf_text_config["index_kpool"])
    self.assertEqual(
        c.index_kpool_always_select_tail,
        hf_text_config["index_kpool_always_select_tail"],
    )
    self.assertEqual(c.index_n_heads, hf_text_config["index_n_heads"])
    self.assertEqual(c.index_topk, hf_text_config["index_topk"])
    self.assertEqual(c.intermediate_size, hf_text_config["intermediate_size"])
    self.assertEqual(c.kv_lora_rank, hf_text_config["kv_lora_rank"])
    self.assertEqual(c.moe_intermediate_size, hf_text_config["moe_intermediate_size"])
    self.assertEqual(c.n_group, hf_text_config["n_group"])
    self.assertEqual(c.n_routed_experts, hf_text_config["n_routed_experts"])
    self.assertEqual(c.n_shared_experts, hf_text_config["n_shared_experts"])
    self.assertEqual(c.norm_topk_prob, hf_text_config["norm_topk_prob"])
    self.assertEqual(c.num_attention_heads, hf_text_config["num_attention_heads"])
    self.assertEqual(c.num_key_value_heads, hf_text_config["num_key_value_heads"])
    self.assertEqual(c.num_experts_per_tok, hf_text_config["num_experts_per_tok"])
    self.assertEqual(c.num_nextn_predict_layers, hf_text_config["num_nextn_predict_layers"])
    self.assertEqual(c.q_lora_rank, hf_text_config["q_lora_rank"])
    self.assertEqual(c.qk_head_dim, hf_text_config["qk_head_dim"])
    self.assertEqual(c.qk_nope_head_dim, hf_text_config["qk_nope_head_dim"])
    self.assertEqual(c.qk_rope_head_dim, hf_text_config["qk_rope_head_dim"])
    self.assertEqual(c.rms_norm_eps, hf_text_config["rms_norm_eps"])
    self.assertEqual(c.routed_scaling_factor, hf_text_config["routed_scaling_factor"])
    self.assertEqual(c.router_aux_loss_coef, hf_text_config["router_aux_loss_coef"])
    self.assertEqual(c.scoring_func, hf_text_config["scoring_func"])
    self.assertEqual(c.swiglu_limit, hf_text_config["swiglu_limit"])
    self.assertEqual(c.topk_group, hf_text_config["topk_group"])
    self.assertEqual(c.v_head_dim, hf_text_config["v_head_dim"])
    self.assertEqual(c.resolved_indexer_types, tuple(hf_text_config["indexer_types"]))
    expected_hf_layer_types = [
        "linear_attention" if t == "linear_attention" else "deepseek_sparse_attention" for t in c.resolved_layer_types
    ]
    self.assertEqual(expected_hf_layer_types, hf_text_config["layer_types"])

    linear_cfg = hf_text_config["linear_attn_config"]
    self.assertEqual(c.linear_num_heads, linear_cfg["num_heads"])
    self.assertEqual(c.linear_num_key_heads, linear_cfg["num_heads"])
    self.assertEqual(c.linear_num_value_heads, linear_cfg["num_heads"])
    self.assertEqual(c.linear_head_dim, linear_cfg["head_dim"])
    self.assertEqual(c.linear_key_head_dim, linear_cfg["head_dim"])
    self.assertEqual(c.linear_value_head_dim, linear_cfg["head_dim"])
    self.assertEqual(c.linear_conv_kernel_dim, linear_cfg["short_conv_kernel_size"])
    self.assertEqual(c.linear_lower_bound, linear_cfg["gate_lower_bound"])
    kda_layers = [i for i, t in enumerate(c.resolved_layer_types) if t == "linear_attention"]
    full_layers = [i for i, t in enumerate(c.resolved_layer_types) if t == "full_attention"]
    self.assertEqual(kda_layers, linear_cfg["kda_layers"])
    self.assertEqual(full_layers, linear_cfg["full_attn_layers"])

  def test_mini_config_invariants(self):
    exp = ("linear_attention",) * 3 + ("full_attention", "linear_attention")
    for cfg in (m3_test_utils.tiny_model_config("glm5.3-flash"), Glm5ModelConfig.glm5_3_flash(num_hidden_layers=5)):
      assert isinstance(cfg, Glm5ModelConfig)
      self.assertEqual((cfg.num_hidden_layers, cfg.resolved_layer_types), (5, exp))
      self.assertEqual(cfg.resolved_indexer_types, ("full",) * 5)
    cfg_norm = Glm5ModelConfig.glm5_3_flash(
        num_hidden_layers=5,
        compute_dtype=cast(Any, jax.numpy.bfloat16),
        param_dtype=cast(Any, np.float32),
        layer_types=cast(
            Any,
            ["linear_attention"] * 3 + ["full_attention", "linear_attention"],
        ),
        indexer_types=cast(Any, ["full"] * 5),
    )
    self.assertEqual(cfg_norm.compute_dtype, DType.BFLOAT16)
    self.assertEqual(cfg_norm.param_dtype, DType.FLOAT32)
    self.assertIsInstance(cfg_norm.layer_types, tuple)
    self.assertIsInstance(cfg_norm.indexer_types, tuple)
    self.assertEqual(cfg_norm.resolved_layer_types, exp)
    self.assertEqual(cfg_norm.resolved_indexer_types, ("full",) * 5)
    cfg_fp64 = m3_test_utils.tiny_model_config("glm5.3-flash", compute_dtype="float64", param_dtype=cast(Any, np.float64))
    self.assertEqual((cfg_fp64.compute_dtype, cfg_fp64.param_dtype), ("float64", "float64"))

  def test_from_config_identity_bypass_with_overrides(self):
    base_cfg = Glm5ModelConfig.glm5_3_flash()
    new_lt = ("linear_attention",) * 5
    new_it = ("full",) * 5
    overridden = Glm5ModelConfig.from_config(
        base_cfg,
        num_hidden_layers=5,
        layer_types=new_lt,
        indexer_types=new_it,
    )
    self.assertEqual(overridden.num_hidden_layers, 5)
    self.assertEqual(overridden.resolved_layer_types, new_lt)
    self.assertEqual(overridden.resolved_indexer_types, new_it)
    overridden_auto = Glm5ModelConfig.from_config(base_cfg, num_hidden_layers=5)
    self.assertEqual(len(overridden_auto.resolved_layer_types), 5)
    self.assertEqual(len(overridden_auto.resolved_indexer_types), 5)
    same = Glm5ModelConfig.from_config(base_cfg)
    self.assertIs(same, base_cfg)

  def test_from_config_qk_head_dim_derived_on_override(self):
    cfg = Glm5ModelConfig.glm5_3_flash(qk_nope_head_dim=128)
    self.assertEqual(cfg.qk_head_dim, 128)
    overridden_qk = Glm5ModelConfig.from_config(Glm5ModelConfig.glm5_3_flash(), qk_nope_head_dim=128)
    self.assertEqual(overridden_qk.qk_head_dim, 128)

  def test_dsa_attention_implementation(self):
    c_default = Glm5ModelConfig.glm5_3_flash()
    self.assertEqual(c_default.dsa_attention_implementation, "dense_mask")
    c_dense = Glm5ModelConfig.glm5_3_flash(dsa_attention_implementation="dense_mask")
    self.assertEqual(c_dense.dsa_attention_implementation, "dense_mask")
    c_mini = m3_test_utils.tiny_model_config("glm5.3-flash", dsa_attention_implementation="dense_mask")
    assert isinstance(c_mini, Glm5ModelConfig)
    self.assertEqual(c_mini.dsa_attention_implementation, "dense_mask")

    dummy_cfg = pyconfig.initialize(["", "src/maxtext/configs/base.yml", "model_name=glm5.3-flash"])
    c_from = Glm5ModelConfig.from_config(dummy_cfg, dsa_attention_implementation="dense_mask")
    self.assertEqual(c_from.dsa_attention_implementation, "dense_mask")

  def test_loud_guards(self):
    for kwargs, pat in (
        ({"indexer_types": ("shared",) * 45}, "Shared indexer"),
        ({"indexer_types": ("full",) * 44}, r"len\(indexer_types\)"),
        ({"layer_types": ("linear_attention",) * 44}, r"len\(layer_types\)"),
        ({"layer_types": ("bad",) * 45}, "invalid"),
        ({"indexer_loss_scaling_factor": 0.1}, "indexer_loss_scaling_factor"),
        ({"kda_implementation": cast(Any, ["mosaic"])}, "kda_implementation"),
        ({"kda_implementation": "bad"}, "kda_implementation"),
        (
            {"kda_implementation": "mosaic", "linear_lower_bound": None},
            "linear_lower_bound",
        ),
        (
            {"kda_implementation": "xla_chunked", "linear_lower_bound": None},
            "linear_lower_bound",
        ),
        ({"index_kpool": 0}, "index_kpool"),
        (
            {"index_topk": 2048, "index_kpool": 3},
            r"index_topk.*divisible by index_kpool",
        ),
        ({"swiglu_limit": 0.0}, "swiglu_limit"),
        ({"swiglu_limit": -1.0}, "swiglu_limit"),
        ({"dsa_attention_implementation": cast(Any, ["dense_mask"])}, "dsa_attention_implementation"),
        ({"dsa_attention_implementation": cast(Any, None)}, "dsa_attention_implementation"),
        ({"dsa_attention_implementation": cast(Any, 123)}, "dsa_attention_implementation"),
        ({"dsa_attention_implementation": "tokamax_splash"}, "dsa_attention_implementation"),
        ({"dsa_attention_implementation": "gather_scan"}, "dsa_attention_implementation"),
        ({"dsa_attention_implementation": "flash"}, "dsa_attention_implementation"),
        ({"dsa_attention_implementation": "bad"}, "dsa_attention_implementation"),
        ({"qk_rope_head_dim": 64}, "NoPE"),
        ({"num_key_value_heads": 32}, r"num_key_value_heads.*must equal"),
        ({"linear_num_value_heads": 32}, r"linear_num_key_heads.*must equal"),
        ({"linear_value_head_dim": 64}, r"linear_key_head_dim.*must equal"),
        ({"param_dtype": "int8"}, "param_dtype must be one of"),
        ({"param_dtype": "float16"}, "param_dtype must be one of"),
        ({"param_dtype": cast(Any, 123)}, "param_dtype"),
        ({"qk_head_dim": 128}, "qk_head_dim"),
    ):
      with self.assertRaisesRegex(ValueError, pat):
        Glm5ModelConfig.glm5_3_flash(**cast(dict[str, Any], kwargs))

  def test_validate_no_packing_helper(self):
    validate_no_packing(None)
    validate_no_packing(np.array([[0, 1, 1], [0, 0, 1]]))
    with self.assertRaisesRegex(ValueError, "Packed sequences unsupported"):
      validate_no_packing(np.array([[0, 1, 2]]))

  def test_sharding_resolution(self):
    s = Glm5Sharding()
    s_tp = Glm5Sharding(use_tp=True)
    s_ep = Glm5Sharding(ep_in_batch=True)
    act = m3_sharding.TensorType.ACTIVATION
    self.assertEqual(s("expert_w", ("expert",)), P("expert"))
    self.assertEqual(s("embed_w", ("embed",)), P("fsdp"))
    self.assertEqual(s("q_lora_w", ("q_lora",)), P("fsdp"))
    self.assertEqual(s("kv_lora_w", ("kv_lora",)), P("fsdp"))
    self.assertEqual(s("embed_table", ("vocab", "embed")), P(None, "fsdp"))
    self.assertEqual(s("heads_w", ("heads",)), P(None))
    self.assertEqual(s("b", ("batch",), act), P(("data", "fsdp")))
    self.assertEqual(s("h", ("batch", "embed"), act), P(("data", "fsdp"), None))
    self.assertEqual(s("q_act", ("batch", "q_lora"), act), P(("data", "fsdp"), None))
    self.assertEqual(s("kv_act", ("batch", "kv_lora"), act), P(("data", "fsdp"), None))
    self.assertEqual(s_tp("heads_w", ("heads",)), P("tensor"))
    self.assertEqual(s_tp("embed_table", ("vocab", "embed")), P("tensor", "fsdp"))
    self.assertEqual(s_tp("q_lora_w", ("q_lora",)), P("fsdp"))
    self.assertEqual(s_tp("kv_lora_w", ("kv_lora",)), P("fsdp"))
    self.assertEqual(s_ep("b", ("batch",), act), P(("data", "fsdp", "expert")))
    self.assertEqual(s_ep("h", ("batch", "embed"), act), P(("data", "fsdp", "expert"), None))
    self.assertEqual(s("logits", ("batch_sequence", "vocab"), act), P(("data", "fsdp"), None))
    self.assertEqual(s_tp("logits", ("batch_sequence", "vocab"), act), P(("data", "fsdp"), "tensor"))
    self.assertEqual(s_ep("logits", ("batch_sequence", "vocab"), act), P(("data", "fsdp", "expert"), None))
    self.assertEqual(s("w", ("batch_sequence",)), P(None))
    with self.assertRaises(KeyError):
      s("bad", ("unknown_axis",))

  def test_from_mesh(self):
    # Mesh with tp=1 (use_tp=False)
    devices = np.array(jax.devices()[:1]).reshape((1, 1, 1, 1))
    mesh_m3_tp1 = jax.sharding.Mesh(devices, ("data", "fsdp", "tensor", "expert"))
    s1 = Glm5Sharding.from_mesh(mesh_m3_tp1)
    self.assertFalse(s1.use_tp)
    self.assertEqual(s1.ep_size, 1)
    self.assertEqual(
        (s1.dp_axis, s1.fsdp_axis, s1.tp_axis, s1.ep_axis),
        ("data", "fsdp", "tensor", "expert"),
    )

    # Mesh with tp=2 (use_tp=True)
    mesh_m3_tp2 = mock.create_autospec(jax.sharding.Mesh, instance=True)
    mesh_m3_tp2.axis_names = ("data", "fsdp", "tensor", "expert")
    mesh_m3_tp2.shape = {"data": 1, "fsdp": 1, "tensor": 2, "expert": 1}
    s2 = Glm5Sharding.from_mesh(mesh_m3_tp2)
    self.assertTrue(s2.use_tp)

    # MaxText mesh ("data", "fsdp", "tensor", "expert")
    mesh_maxtext = mock.create_autospec(jax.sharding.Mesh, instance=True)
    mesh_maxtext.axis_names = ("data", "fsdp", "tensor", "expert")
    mesh_maxtext.shape = {"data": 1, "fsdp": 1, "tensor": 2, "expert": 1}
    s_mt = Glm5Sharding.from_mesh(mesh_maxtext)
    self.assertTrue(s_mt.use_tp)
    self.assertEqual(
        (s_mt.dp_axis, s_mt.fsdp_axis, s_mt.tp_axis, s_mt.ep_axis),
        ("data", "fsdp", "tensor", "expert"),
    )
    self.assertEqual(
        s_mt(
            "batch_act",
            ("batch", "heads", "expert"),
            m3_sharding.TensorType.ACTIVATION,
        ),
        P(("data", "fsdp"), "tensor", None),
    )
    self.assertEqual(
        s_mt("w", ("embed", "heads", "expert")),
        P("fsdp", "tensor", "expert"),
    )

    # Context axis test (P2-5)
    mesh_ctx_1 = mock.create_autospec(jax.sharding.Mesh, instance=True)
    mesh_ctx_1.axis_names = ("data", "fsdp", "tensor", "expert", "context")
    mesh_ctx_1.shape = {
        "data": 1,
        "fsdp": 1,
        "tensor": 1,
        "expert": 1,
        "context": 1,
    }
    s_ctx_1 = Glm5Sharding.from_mesh(mesh_ctx_1)
    self.assertEqual(s_ctx_1.ep_size, 1)
    self.assertFalse(s_ctx_1.ep_in_batch)

    mesh_ep4 = mock.create_autospec(jax.sharding.Mesh, instance=True)
    mesh_ep4.axis_names = ("data", "fsdp", "tensor", "expert")
    mesh_ep4.shape = {"data": 1, "fsdp": 2, "tensor": 1, "expert": 4}
    s_ep4 = Glm5Sharding.from_mesh(mesh_ep4)
    self.assertEqual(s_ep4.ep_size, 4)
    self.assertTrue(s_ep4.ep_in_batch)
    self.assertEqual(
        s_ep4("kda_head_act", ("heads", "batch", None, None), m3_sharding.TensorType.ACTIVATION),
        P(None, ("data", "fsdp", "expert"), None, None),
    )

    mesh_ctx_2 = mock.create_autospec(jax.sharding.Mesh, instance=True)
    mesh_ctx_2.axis_names = ("data", "fsdp", "tensor", "expert", "context")
    mesh_ctx_2.shape = {
        "data": 1,
        "fsdp": 1,
        "tensor": 1,
        "expert": 1,
        "context": 2,
    }
    with self.assertRaisesRegex(NotImplementedError, "not yet supported in Glm5Sharding"):
      Glm5Sharding.from_mesh(mesh_ctx_2)

    # Unsupported mesh axes raising ValueError
    mesh_bad = mock.create_autospec(jax.sharding.Mesh, instance=True)
    mesh_bad.axis_names = ("x", "y")
    mesh_bad.shape = {"x": 1, "y": 1}
    with self.assertRaisesRegex(ValueError, "Unsupported mesh axis_names"):
      Glm5Sharding.from_mesh(mesh_bad)

  def test_pyconfig_integration(self):
    argv = ["", "src/maxtext/configs/base.yml", "model_name=glm5.3-flash"]
    raw_cfg = pyconfig.initialize(argv)
    self.assertTrue(raw_cfg.use_m3_model)
    self.assertEqual(raw_cfg.tokenizer_path, "zai-org/GLM-5.3-Flash")
    self.assertEqual(raw_cfg.tokenizer_type, "huggingface")

    c = Glm5ModelConfig.from_config(raw_cfg)
    self.assertEqual((c.vocab_size, c.hidden_size), (154880, 4096))
    self.assertEqual((c.num_hidden_layers, c.num_attention_heads), (45, 64))
    self.assertEqual((c.intermediate_size, c.n_routed_experts), (12288, 288))
    self.assertEqual((c.moe_intermediate_size, c.qk_head_dim), (2048, 256))
    self.assertEqual((c.first_k_dense_replace, c.n_group), (3, 1))
    self.assertEqual(c.num_nextn_predict_layers, 1)
    self.assertEqual((c.index_n_heads, c.index_head_dim), (32, 128))
    self.assertEqual((c.index_topk, c.hc_mult), (2048, 4))
    self.assertEqual((c.hc_sinkhorn_iters, c.topk_group), (20, 1))
    self.assertEqual((c.mtp_loss_scaling_factor, c.rms_norm_eps), (0.1, 1e-5))
    self.assertEqual((c.norm_topk_prob, c.scoring_func), (True, "sigmoid"))
    self.assertEqual(c.indexer_loss_scaling_factor, 0.0)
    self.assertEqual(c.router_aux_loss_coef, 0.001)
    self.assertEqual(c.swiglu_limit, 10.0)

    cfg_custom = pyconfig.initialize(
        argv
        + [
            "override_model_config=true",
            "load_balance_loss_weight=0.05",
            "mlp_activations_limit=8.0",
        ]
    )
    c_custom = Glm5ModelConfig.from_config(cfg_custom)
    self.assertEqual(c_custom.router_aux_loss_coef, 0.05)
    self.assertEqual(c_custom.swiglu_limit, 8.0)
    self.assertEqual(c.dsa_attention_implementation, "dense_mask")
    c_dense = Glm5ModelConfig.from_config(pyconfig.initialize(argv), dsa_attention_implementation="dense_mask")
    self.assertEqual(c_dense.dsa_attention_implementation, "dense_mask")
    with self.assertRaisesRegex(ValueError, "dsa_attention_implementation"):
      Glm5ModelConfig.from_config(
          pyconfig.initialize(argv),
          dsa_attention_implementation="tokamax_splash",
      )

    d4 = ["routed_bias_update_rate=0.01", "decoder_block=deepseek"]
    d3 = ["indexer_loss_scaling_factor=0.1", "max_target_length=4096"]
    argv_override = argv + ["override_model_config=true"]
    for extra, pat in (
        (d3, "FU-D3"),
        (["mlp_activations_limit=-1.0"], "swiglu_limit"),
    ):
      cfg_err = pyconfig.initialize(argv_override + extra)
      with self.assertRaisesRegex(ValueError, pat):
        Glm5ModelConfig.from_config(cfg_err)
    for extra, pat in (
        (["packing=true"], "FU-D5"),
        (d4, "FU-D4"),
    ):
      cfg_err = pyconfig.initialize(argv_override + extra)
      with self.assertRaisesRegex(ValueError, pat):
        Glm5Model(cfg_err, rngs=nnx.Rngs(0), place_on_devices=False)
    with self.assertRaisesRegex(ValueError, "Unsupported remat_policy"):
      bad_remat = mock.MagicMock(remat_policy="bogus")
      create_glm5_3_flash_model(bad_remat, rngs=nnx.Rngs(0))
    with self.assertRaisesRegex(TypeError, "remat_policy must be a str"):
      bad_remat_type = mock.MagicMock(remat_policy=123)
      create_glm5_3_flash_model(bad_remat_type, rngs=nnx.Rngs(0))

    with self.assertRaisesRegex(ValueError, "requires use_m3_model=True"):
      pyconfig.initialize(argv_override + ["use_m3_model=false"])
    cfg_no_m3 = mock.MagicMock(use_m3_model=False)
    with self.assertRaisesRegex(ValueError, "requires use_m3_model=True"):
      Glm5ModelConfig.from_config(cfg_no_m3)

  def test_sharding_axes_with_ep(self):
    shd_ep1 = Glm5Sharding(use_tp=True)
    self.assertEqual(
        shd_ep1("moe_tokens", ("batch", "length", "embed"), m3_sharding.TensorType.ACTIVATION),
        P(("data", "fsdp"), None, None),
    )
    self.assertEqual(shd_ep1("lm_head", ("embed", "vocab")), P("fsdp", "tensor"))

    shd_ep2 = Glm5Sharding(use_tp=True, ep_size=2)
    self.assertEqual(shd_ep2("gate_up_proj", ("experts", "expert_embed", "expert_mlp")), P("expert", "fsdp", "tensor"))
    self.assertEqual(shd_ep2("lm_head", ("embed", "vocab")), P(("fsdp", "expert"), "tensor"))
    self.assertEqual(
        shd_ep2("moe_tokens", ("batch", "length", "embed"), m3_sharding.TensorType.ACTIVATION),
        P(("data", "fsdp", "expert"), None, None),
    )

  def test_moe_executor_flags_from_pyconfig(self):
    import os  # pylint: disable=import-outside-toplevel
    from maxtext.m3.core import moe as m3_moe  # pylint: disable=import-outside-toplevel
    from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR  # pylint: disable=import-outside-toplevel

    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    raw = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=glm5.3-flash",
            "override_model_config=true",
            "hardware=cpu",
            "per_device_batch_size=1",
            "ici_expert_parallelism=2",
            "use_tokamax_gmm=true",
            "use_gmm_v2=false",
            "megablox=false",
            "capacity_factor=1.25",
            "ragged_buffer_factor=1.5",
            "use_ragged_sort=true",
        ]
    )
    moe = MoEConfig.from_pyconfig(raw)
    self.assertEqual(moe.kernel, "tokamax")
    self.assertEqual(moe.capacity_factor, 1.25)
    self.assertEqual(moe.ragged_buffer_factor, 1.5)
    self.assertTrue(moe.use_ragged_sort)
    exec_tok = m3_moe.moe_from_config(raw, Glm5Sharding(ep_size=2))
    self.assertEqual(exec_tok.kind, "tokamax")
    self.assertEqual(exec_tok.capacity_factor, 1.25)
    self.assertEqual(exec_tok.ragged_buffer_factor, 1.5)
    self.assertTrue(exec_tok.use_ragged_sort)

    raw_cpu = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=glm5.3-flash",
            "hardware=cpu",
            "per_device_batch_size=1",
            "ici_expert_parallelism=2",
        ]
    )
    self.assertEqual(MoEConfig.from_pyconfig(raw_cpu).kernel, "gmm_v2")
    self.assertEqual(m3_moe.moe_from_config(raw_cpu, Glm5Sharding(ep_size=2)).kind, "gmm_v2")

    raw_dbf = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=glm5.3-flash",
            "hardware=cpu",
            "per_device_batch_size=1",
            "ici_expert_parallelism=2",
            "moe_dropless_buffer_factor=1.5",
        ]
    )
    self.assertEqual(MoEConfig.from_pyconfig(raw_dbf).dropless_buffer_factor, 1.5)
    self.assertEqual(m3_moe.moe_from_config(raw_dbf, Glm5Sharding(ep_size=2)).dropless_buffer_factor, 1.5)
    for bad_dbf in (True, -2.0):
      with self.assertRaisesRegex(ValueError, "dropless_buffer_factor"):
        m3_moe.moe_from_config(
            types.SimpleNamespace(
                sparse_matmul=True,
                megablox=False,
                use_tokamax_gmm=True,
                use_gmm_v2=True,
                capacity_factor=-1.0,
                ragged_buffer_factor=-1.0,
                moe_dropless_buffer_factor=bad_dbf,
                use_ragged_sort=False,
            ),
            Glm5Sharding(ep_size=2),
        )
    with self.assertRaisesRegex(ValueError, "dropless_buffer_factor"):
      MoEConfig(dropless_buffer_factor=-2.0)

  @staticmethod
  def _legacy_mini_cfg(**overrides: Any) -> types.SimpleNamespace:
    """Builds a minimal legacy pyconfig namespace for GLM-5 tests."""
    fields: dict[str, Any] = {
        "vocab_size": 256,
        "base_emb_dim": 64,
        "base_mlp_dim": 128,
        "base_moe_mlp_dim": 32,
        "base_num_decoder_layers": 2,
        "first_num_dense_layers": 1,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "q_lora_rank": 32,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 0,
        "v_head_dim": 16,
        "indexer_n_heads": 2,
        "indexer_head_dim": 16,
        "indexer_topk": 4,
        "index_kpool": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "mtp_num_layers": 0,
        "kda_implementation": "xla",
        "sparse_matmul": True,
        "megablox": False,
        "use_tokamax_gmm": True,
        "use_gmm_v2": True,
        "capacity_factor": -1.0,
        "ragged_buffer_factor": -1.0,
        "moe_dropless_buffer_factor": -1.0,
        "use_ragged_sort": False,
    }
    fields.update(overrides)
    return types.SimpleNamespace(**fields)

  def test_glm5_model_validates_legacy_moe_config(self):
    mesh_ep = m3_sharding.create_mesh(ici={"expert": 1}, devices=jax.devices()[:1])
    sort_cfg = self._legacy_mini_cfg(use_ragged_sort=True, capacity_factor=1.5)
    with jax.set_mesh(mesh_ep):
      m_sort = nnx.eval_shape(lambda: Glm5Model(sort_cfg, mesh=mesh_ep, rngs=nnx.Rngs(0), place_on_devices=False))
    ex = m_sort.suffix_layers[0].mlp.experts.executor
    self.assertEqual(ex.kind, "gmm_v2")
    self.assertTrue(ex.use_ragged_sort)
    self.assertEqual(ex.capacity_factor, 1.5)

    for bad_kw, err_cls, pat in (
        ({"use_ring_of_experts": True}, NotImplementedError, "use_ring_of_experts"),
        ({"moe_dropless_fallback": "dense"}, ValueError, "moe_dropless_fallback"),
    ):
      with self.subTest(bad_kw=bad_kw):
        stub_cfg = self._legacy_mini_cfg(**bad_kw)
        with self.assertRaisesRegex(err_cls, pat):
          nnx.eval_shape(lambda cfg=stub_cfg: Glm5Model(cfg, rngs=nnx.Rngs(0), place_on_devices=False))

  def test_glm5_model_runtime_precedence_and_vocab_tiling(self):
    # `training_config` <-> `m3.models.registry` has a package-init cycle if imported before `Glm5ModelConfig`.
    from maxtext.m3.configs.training_config import TrainingConfig  # pylint: disable=import-outside-toplevel
    from maxtext.m3.configs.training_config import TransformConfig  # pylint: disable=import-outside-toplevel

    mini_base = m3_test_utils.tiny_model_config(
        "glm5.3-flash",
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=32,
        index_topk=4,
    )
    bf16_cfg = Glm5ModelConfig.from_config(mini_base, compute_dtype="bfloat16")
    self.assertIs(bf16_cfg.compute_dtype, DType.BFLOAT16)

    legacy_cfg = self._legacy_mini_cfg(
        dtype="float32",
        weight_dtype="float32",
        scan_layers=False,
        num_vocab_tiling=2,
        enable_debug_stats=True,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=False,
        use_gmm_v2=False,
    )
    train_cfg = TrainingConfig(
        num_vocab_tiling=3,
        transforms=TransformConfig(scan_layers=True),
        moe=MoEConfig(kernel="dense"),
        data={"packing": False},
    )

    m_legacy = nnx.eval_shape(lambda: Glm5Model(legacy_cfg, rngs=nnx.Rngs(0), place_on_devices=False))
    self.assertFalse(m_legacy.scan_layers)
    self.assertEqual(m_legacy.num_vocab_tiling, 2)
    self.assertTrue(m_legacy.enable_debug_stats)
    self.assertEqual(m_legacy.suffix_layers[0].mlp.experts.executor.kind, "ragged_dot")

    m_train = nnx.eval_shape(lambda: Glm5Model(legacy_cfg, rngs=nnx.Rngs(0), place_on_devices=False, train_cfg=train_cfg))
    self.assertTrue(m_train.scan_layers)
    self.assertEqual(m_train.num_vocab_tiling, 3)
    self.assertTrue(m_train.enable_debug_stats)
    self.assertEqual(m_train.suffix_layers[0].mlp.experts.executor.kind, "dense")

    m_kwargs = nnx.eval_shape(
        lambda: Glm5Model(
            legacy_cfg,
            rngs=nnx.Rngs(0),
            place_on_devices=False,
            train_cfg=train_cfg,
            moe=MoEConfig(kernel="tokamax"),
            scan_layers=False,
            num_vocab_tiling=4,
            enable_debug_stats=False,
        )
    )
    self.assertFalse(m_kwargs.scan_layers)
    self.assertEqual(m_kwargs.num_vocab_tiling, 4)
    self.assertFalse(m_kwargs.enable_debug_stats)
    self.assertEqual(m_kwargs.suffix_layers[0].mlp.experts.executor.kind, "tokamax")

    for bad_tiling in (0, -1):
      with self.subTest(bad_tiling=bad_tiling), self.assertRaisesRegex(ValueError, "num_vocab_tiling must be >= 1"):
        Glm5Model(mini_base, rngs=nnx.Rngs(0), place_on_devices=False, num_vocab_tiling=bad_tiling)


if __name__ == "__main__":
  absltest.main()
