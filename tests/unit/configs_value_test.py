# Copyright 2023–2025 Google LLC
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

"""Tests for the new pydantic-based configuration system."""

import math
import os
import sys
import unittest.mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from maxtext.configs import pyconfig
from maxtext.configs import types
from maxtext.layers import quantizations
from maxtext.utils import globals as maxtext_globals
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path
import pydantic
import yaml

# Path to the base.yml config.
_BASE_CONFIG_PATH = os.path.join(maxtext_globals.MAXTEXT_CONFIGS_DIR, "base.yml")


class ConfigTest(absltest.TestCase):
  """Tests for the new pydantic-based configuration system."""

  def test_basic_config_loading(self):
    """Tests that a basic config loads and we can access a value."""
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "steps=1"]
    config = pyconfig.initialize(argv)
    self.assertEqual(config.run_name, "test")
    self.assertEqual(config.steps, 1)
    self.assertIsInstance(config, pyconfig.HyperParameters)

  def test_type_conversion(self):
    """Tests that CLI arguments are converted to the correct types."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "per_device_batch_size=3.5",
        "enable_checkpointing=false",
        "steps=50",
    ]
    config = pyconfig.initialize(argv)
    self.assertEqual(config.per_device_batch_size, 3.5)
    self.assertIsInstance(config.per_device_batch_size, float)
    self.assertEqual(config.enable_checkpointing, False)
    self.assertIsInstance(config.enable_checkpointing, bool)
    self.assertEqual(config.steps, 50)
    self.assertIsInstance(config.steps, int)

  def test_model_override(self):
    """Tests that model-specific configs override base.yml."""
    argv = ["", _BASE_CONFIG_PATH, "model_name=llama3.1-8b", "run_name=test"]
    config = pyconfig.initialize(argv)
    self.assertEqual(config.base_emb_dim, 4096)  # From llama3.1-8b.yml
    self.assertEqual(config.base_num_decoder_layers, 32)  # From llama3.1-8b.yml
    self.assertEqual(config.decoder_block, types.DecoderBlockType.LLAMA2)  # from llama3.1-8b.yml
    self.assertEqual(config.steps, 150001)  # From base.yml, not overridden

  def test_derived_values(self):
    """Tests that derived values are calculated correctly."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "global_parameter_scale=4",
        "per_device_batch_size=8",
        "gradient_accumulation_steps=2",
    ]
    # Mock jax.devices() to be deterministic
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    # global_parameter_scale=4 -> emb_scale=1, num_head_scale=1, mlp_dim_scale=1, layer_scale=0
    # base_emb_dim=2048, base_num_query_heads=16, base_mlp_dim=7168
    self.assertEqual(config.emb_dim, 2048 * (2**1))
    self.assertEqual(config.num_query_heads, 16 * (2**1))
    self.assertEqual(config.mlp_dim, 7168 * (2**1))

    # global_batch_size_to_train_on = per_device_batch_size * num_devices * gradient_accumulation_steps
    # num_devices is mocked to 8
    self.assertEqual(config.global_batch_size_to_train_on, 8 * 8 * 2)

  def test_unavailable_device_count_raises(self):
    """Config validation raises instead of assuming 1 device, which would derive the wrong global batch size."""
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "num_slices=1"]
    with unittest.mock.patch("jax.devices", side_effect=RuntimeError("backend not initialized")):
      with self.assertRaisesRegex(ValueError, "Could not determine the number of devices"):
        pyconfig.initialize(argv)

  def test_validation_error(self):
    """Tests that a validation error is raised for invalid config."""
    # A negative number for steps should trigger a ValidationError in the pydantic model.
    argv = ["", _BASE_CONFIG_PATH, "steps=-5"]
    with self.assertRaises(pydantic.ValidationError):
      pyconfig.initialize(argv)

  def test_mtp_norm_main_hidden_state_rejects_unsupported_combinations(self):
    """`mtp_norm_main_hidden_state` is rejected with vocab tiling or expanded mHC streams."""
    base = ["", _BASE_CONFIG_PATH, "run_name=test", "mtp_num_layers=1", "mtp_norm_main_hidden_state=True"]
    pyconfig.initialize(base)
    with self.assertRaisesRegex(ValueError, "num_vocab_tiling"):
      pyconfig.initialize(base + ["num_vocab_tiling=2"])
    with self.assertRaisesRegex(ValueError, "mhc_expansion_rate"):
      pyconfig.initialize(base + ["mhc_expansion_rate=2"])

  def test_enable_mllog_without_eval_warns(self):
    """enable_mllog with eval_interval <= 0 is allowed (for measuring eval impact) and logs a warning."""
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "steps=1", "enable_mllog=true", "eval_interval=-1"]
    with unittest.mock.patch("maxtext.utils.max_logging.warning") as mock_warning:
      config = pyconfig.initialize(argv)
    self.assertTrue(config.enable_mllog)
    self.assertTrue(
        any("enable_mllog=True with eval_interval=" in str(call.args[0]) for call in mock_warning.call_args_list)
    )

  def test_splash_diag_skip_rejects_invalid_grid(self):
    for grid in (1, 3, 6):
      with self.subTest(grid=grid):
        argv = ["", _BASE_CONFIG_PATH, "run_name=test", f"sa_qk_diag_grid={grid}"]
        with self.assertRaisesRegex(pydantic.ValidationError, "sa_qk_diag_grid must be a power of 2"):
          pyconfig.initialize(argv)

  def test_splash_diag_skip_rejects_non_square_eval_blocks(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "use_tokamax_splash=True",
        "sa_qk_diag_skip=True",
        "custom_mesh_and_rule_for_eval=pure-fsdp",
        "eval_sa_block_q=512",
        "eval_sa_block_kv=512",
        "eval_sa_block_kv_compute=256",
    ]
    with self.assertRaisesRegex(pydantic.ValidationError, "require square eval blocks"):
      pyconfig.initialize(argv)

  def test_splash_diag_skip_warns_when_disabled(self):
    common = ["", _BASE_CONFIG_PATH, "run_name=test", "use_tokamax_splash=True", "sa_sv_diag_skip=True"]
    # (overrides, expected warning substring or None)
    cases = (
        ([], None),
        (["attention_type=full"], "attention_type='full'"),
        (["ici_context_parallelism=2", "context_parallel_load_balance=True"], "load-balanced all_gather"),
        (["ici_context_parallelism=2", "context_parallel_load_balance=False"], None),
    )
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    for overrides, expected in cases:
      with self.subTest(overrides=overrides):
        with (
            unittest.mock.patch("jax.devices", return_value=mock_devices),
            unittest.mock.patch("maxtext.utils.max_logging.warning") as mock_warning,
        ):
          pyconfig.initialize(common + overrides)
        messages = [str(call.args[0]) for call in mock_warning.call_args_list if "sa_sv_diag_skip" in str(call.args[0])]
        if expected is None:
          self.assertEqual(messages, [])
        else:
          self.assertTrue(any(expected in m for m in messages), messages)

  def test_splash_quant_mode_validation(self):
    common = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
    ]
    cfg = pyconfig.initialize(common + ["sa_quant_mode=cast", "sa_fwd_pv_quant_mode=per_tensor"])
    self.assertEqual(cfg.sa_quant_mode, "cast")
    self.assertEqual(cfg.sa_fwd_pv_quant_mode, "per_tensor")

    invalid_cases = (
        (["sa_quant_mode=bogus"], "sa_quant_mode"),
        (["sa_bwd_dq_quant_mode=bogus"], "sa_bwd_dq_quant_mode"),
        (["attention=dot_product", "sa_quant_mode=cast"], "use_tokamax_splash=True and attention='flash'"),
        (["use_tokamax_splash=False", "sa_fwd_qk_quant_mode=per_axis"], "use_tokamax_splash=True and attention='flash'"),
        (
            ["sa_q_prescaled_log2e=True", "sa_fwd_qk_quant_mode=cast"],
            "sa_q_prescaled_log2e cannot be combined",
        ),
        (
            [
                "hardware=tpu",
                "ici_context_parallelism=2",
                "context_parallel_strategy=ring",
                "context_parallel_load_balance=True",
                "sa_quant_mode=per_axis",
            ],
            "context_parallel_strategy 'ring'",
        ),
        (
            [
                "local_context_parallel_strategy=halo",
                "sliding_window_size=128",
                "hardware=tpu",
                "sa_quant_mode=cast",
            ],
            "local_context_parallel_strategy='halo'",
        ),
    )
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(4)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      for overrides, regex in invalid_cases:
        with self.subTest(overrides=overrides):
          with self.assertRaisesRegex(ValueError, regex):
            pyconfig.initialize(common + overrides)

      # Load-balanced all_gather CP (both global and attention-local) with quantization is allowed.
      cfg_all_gather_lb = pyconfig.initialize(
          common
          + [
              "context_parallel_strategy=all_gather",
              "context_parallel_load_balance=True",
              "ici_context_parallelism=2",
              "sa_quant_mode=per_axis",
          ]
      )
      self.assertEqual(cfg_all_gather_lb.sa_quant_mode, "per_axis")
      cfg_all_gather_attn_lb = pyconfig.initialize(
          common
          + [
              "context_parallel_strategy=all_gather",
              "context_parallel_load_balance=False",
              "context_parallel_attention_load_balance=True",
              "ici_context_parallelism=2",
              "sa_quant_mode=per_axis",
          ]
      )
      self.assertEqual(cfg_all_gather_attn_lb.sa_quant_mode, "per_axis")

    # Unquantized fwd_qk with sa_q_prescaled_log2e=True is allowed (BF16 prescaling path).
    cfg_bf16 = pyconfig.initialize(common + ["sa_q_prescaled_log2e=True", "sa_bwd_dv_quant_mode=per_tensor"])
    self.assertTrue(cfg_bf16.sa_q_prescaled_log2e)

  def test_enable_mllog_accepted_with_eval(self):
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "steps=1", "enable_mllog=true", "eval_interval=1"]
    config = pyconfig.initialize(argv)
    self.assertTrue(config.enable_mllog)

  def test_te_moe_block_rejects_unsupported_options_during_config_validation(self):
    common_config = {
        "run_name": "test",
        "num_experts": 2,
        "base_moe_mlp_dim": 7168,
        "first_num_dense_layers": 1,
        "sparse_matmul": True,
        "prefuse_moe_weights": True,
        "te_moe_block": True,
        "te_gmm_quantization": "te_no_quant",
        # Prevent the general EP validation from masking the more specific
        # TE-specific incompatibilities under test.
        "override_logical_axis_rules": True,
    }
    invalid_configs = (
        (
            {"norm_topk_prob": True, "routed_score_func": "relu"},
            "te_moe_block=True does not currently support norm_topk_prob=True "
            "when routed_score_func is not '', 'softmax', 'sqrtsoftplus', or 'sigmoid'.",
        ),
        (
            {"decoder_block": types.DecoderBlockType.LLAMA4},
            "te_moe_block=True does not currently support Llama4 routing semantics.",
        ),
        (
            {"decoder_block": types.DecoderBlockType.GEMMA4},
            "te_moe_block=True does not currently support Gemma4 routing semantics (per_expert_scale).",
        ),
        (
            {"te_gmm_quantization": ""},
            "te_gmm_quantization must be specified when te_moe_block=True.",
        ),
        (
            {"fp8_moe_fake_quant": True},
            "te_moe_block=True does not support fp8_moe_fake_quant.",
        ),
        (
            {"use_qwix_quantization": True, "quantization": "fp8_full"},
            "te_moe_block=True does not support use_qwix_quantization=True with quantization set.",
        ),
        (
            {"use_qwix_quantization": True, "quantization": "te_no_quant"},
            "te_moe_block=True does not support use_qwix_quantization=True with quantization set.",
        ),
        (
            {"te_gmm_quantization": "te_mxfp8", "unquantized_modules": ["routed_experts"]},
            "conflicts with routed_experts in unquantized_modules.",
        ),
        (
            {"te_gmm_quantization": "te_mxfp8", "unquantized_modules": ["routed_*"]},
            "conflicts with routed_experts in unquantized_modules.",
        ),
    )

    for overrides, expected_error in invalid_configs:
      with self.subTest(overrides=overrides):
        with self.assertRaises(pydantic.ValidationError) as context:
          types.MaxTextConfig(**{**common_config, **overrides})
        self.assertIn(expected_error, str(context.exception))

  def test_te_moe_block_accepts_dense_quantization_without_qwix(self):
    common_config = {
        "run_name": "test",
        "num_experts": 2,
        "base_moe_mlp_dim": 7168,
        "first_num_dense_layers": 1,
        "sparse_matmul": True,
        "prefuse_moe_weights": True,
        "te_moe_block": True,
        "te_gmm_quantization": "te_no_quant",
        "override_logical_axis_rules": True,
    }
    accepted_configs = (
        # Qwix is only active when `quantization` is set, so qwix alone is fine.
        {"use_qwix_quantization": True, "quantization": ""},
        # Non-qwix dense quantization (AQT) is orthogonal to te_gmm_quantization.
        {"use_qwix_quantization": False, "quantization": "int8"},
        {"use_qwix_quantization": False, "quantization": ""},
        # Keeping the experts unquantized is consistent with te_no_quant (BF16 grouped GEMM).
        {"unquantized_modules": ["routed_experts"]},
        # Other unquantized modules do not affect the TE MoE block, even with te_mxfp8.
        {"te_gmm_quantization": "te_mxfp8", "unquantized_modules": ["gate"]},
    )
    for overrides in accepted_configs:
      with self.subTest(overrides=overrides):
        config = types.MaxTextConfig(**{**common_config, **overrides})
        self.assertTrue(config.te_moe_block)

  def test_te_moe_block_accepts_random_routing(self):
    config = types.MaxTextConfig(
        run_name="test",
        num_experts=2,
        base_moe_mlp_dim=7168,
        first_num_dense_layers=1,
        sparse_matmul=True,
        prefuse_moe_weights=True,
        te_moe_block=True,
        te_gmm_quantization="te_no_quant",
        override_logical_axis_rules=True,
        use_random_routing=True,
        load_balance_loss_weight=0.0,
        routed_bias_update_rate=0.0,
        routed_bias=False,
    )
    self.assertTrue(config.te_moe_block)
    self.assertTrue(config.use_random_routing)

  def test_te_moe_block_accepts_deepseek4_routing(self):
    config = types.MaxTextConfig(
        run_name="test",
        num_experts=2,
        base_moe_mlp_dim=7168,
        first_num_dense_layers=1,
        sparse_matmul=True,
        prefuse_moe_weights=True,
        te_moe_block=True,
        te_gmm_quantization="te_no_quant",
        override_logical_axis_rules=True,
        decoder_block=types.DecoderBlockType.DEEPSEEK4,
        attention="dot_product",
        packing=False,
        routed_score_func="sqrtsoftplus",
        norm_topk_prob=True,
        routed_bias=True,
        routed_bias_update_rate=0.001,
    )
    self.assertTrue(config.te_moe_block)
    self.assertTrue(config.norm_topk_prob)
    self.assertEqual(config.routed_bias_update_rate, 0.001)

  def test_te_moe_block_accepts_qwen3_moe_routing(self):
    for score_func in ("", "softmax"):
      with self.subTest(routed_score_func=score_func):
        config = types.MaxTextConfig(
            run_name="test",
            num_experts=4,
            num_experts_per_tok=2,
            base_mlp_dim=64,
            base_moe_mlp_dim=64,
            sparse_matmul=True,
            prefuse_moe_weights=True,
            te_moe_block=True,
            te_gmm_quantization="te_no_quant",
            override_logical_axis_rules=True,
            decoder_block=types.DecoderBlockType.QWEN3_MOE,
            attention="dot_product",
            routed_score_func=score_func,
            norm_topk_prob=True,
        )
        self.assertTrue(config.te_moe_block)
        self.assertTrue(config.norm_topk_prob)
        self.assertEqual(config.routed_score_func, score_func)

    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(16)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      for model_name in ("qwen3-30b-a3b", "qwen3-235b-a22b"):
        with self.subTest(model_name=model_name):
          cfg = pyconfig.initialize(
              [
                  "",
                  _BASE_CONFIG_PATH,
                  "run_name=test_qwen3_te_moe",
                  f"model_name={model_name}",
                  "hardware=gpu_multiprocess",
                  "skip_jax_distributed_system=true",
                  "attention=cudnn_flash_te",
                  "max_segments_per_seq=32",
                  "sparse_matmul=true",
                  "prefuse_moe_weights=true",
                  "te_moe_block=true",
                  "te_gmm_quantization=te_no_quant",
                  "ici_expert_parallelism=8",
                  "ici_fsdp_parallelism=2",
              ]
          )
          self.assertTrue(cfg.te_moe_block)
          self.assertTrue(cfg.norm_topk_prob)
          self.assertEqual(cfg.routed_score_func, "")

  def test_cudnn_flash_te_packing_requires_max_segments_per_seq_on_gpu(self):
    for hardware in ("gpu", "gpu_multiprocess"):
      for bad_segments in (-1, 0):
        with self.subTest(hardware=hardware, max_segments_per_seq=bad_segments):
          with self.assertRaisesRegex(
              pydantic.ValidationError,
              "max_segments_per_seq must be set when using TransformerEngine attention and packing",
          ):
            types.MaxTextConfig(
                run_name="test",
                hardware=hardware,
                attention="cudnn_flash_te",
                packing=True,
                max_segments_per_seq=bad_segments,
            )
      with self.subTest(hardware=hardware, valid="max_segments_per_seq=32"):
        cfg = types.MaxTextConfig(
            run_name="test",
            hardware=hardware,
            attention="cudnn_flash_te",
            packing=True,
            max_segments_per_seq=32,
        )
        self.assertEqual(cfg.max_segments_per_seq, 32)
      with self.subTest(hardware=hardware, valid="packing=False"):
        cfg = types.MaxTextConfig(
            run_name="test",
            hardware=hardware,
            attention="cudnn_flash_te",
            packing=False,
            max_segments_per_seq=-1,
        )
        self.assertFalse(cfg.packing)

  def test_te_moe_disable_cudnn_gmm_fusion_requires_te_moe_block(self):
    common_config = {
        "run_name": "test",
        "num_experts": 2,
        "base_moe_mlp_dim": 7168,
        "first_num_dense_layers": 1,
        "sparse_matmul": True,
        "prefuse_moe_weights": True,
        "te_gmm_quantization": "te_no_quant",
        "override_logical_axis_rules": True,
    }

    self.assertFalse(types.MaxTextConfig(**common_config).te_moe_disable_cudnn_gmm_fusion)
    self.assertTrue(
        types.MaxTextConfig(
            **common_config, te_moe_block=True, te_moe_disable_cudnn_gmm_fusion=True
        ).te_moe_disable_cudnn_gmm_fusion
    )
    with self.assertRaisesRegex(
        pydantic.ValidationError, "te_moe_disable_cudnn_gmm_fusion=True requires te_moe_block=True"
    ):
      types.MaxTextConfig(**common_config, te_moe_disable_cudnn_gmm_fusion=True)

  def test_te_moe_quantized_weight_gather_validation(self):
    common = {
        "run_name": "test",
        "num_experts": 2,
        "base_moe_mlp_dim": 7168,
        "first_num_dense_layers": 1,
        "sparse_matmul": True,
        "prefuse_moe_weights": True,
        "te_moe_block": True,
        "te_gmm_quantization": "te_mxfp8",
        "te_moe_quantize_before_fsdp_all_gather": True,
        "override_logical_axis_rules": True,
    }
    self.assertTrue(types.MaxTextConfig(**common).te_moe_quantize_before_fsdp_all_gather)
    self.assertFalse(
        types.MaxTextConfig(
            **{**common, "te_moe_quantize_before_fsdp_all_gather": False}
        ).te_moe_quantize_before_fsdp_all_gather
    )
    for overrides in (
        {"te_gmm_quantization": "te_no_quant"},
        {"use_2d_fsdp_sharding": True},
        {"te_moe_quantize_before_fsdp_all_gather": "invalid"},
    ):
      with self.subTest(overrides=overrides):
        with self.assertRaises(pydantic.ValidationError):
          types.MaxTextConfig(**{**common, **overrides})

  def test_te_moe_block_uses_ragged_buffer_factor_validation(self):
    common_config = {
        "run_name": "test",
        "num_experts": 2,
        "base_moe_mlp_dim": 7168,
        "first_num_dense_layers": 1,
        "sparse_matmul": True,
        "prefuse_moe_weights": True,
        "te_moe_block": True,
        "te_gmm_quantization": "te_no_quant",
    }

    # TE accepts the native worst-case sentinel and a finite factor even when
    # EP is not enabled in the MaxText logical rules.
    for factor in (-1.0, 0.0, 1.0, 1.5):
      with self.subTest(factor=factor):
        config = types.MaxTextConfig(**common_config, ragged_buffer_factor=factor)
        self.assertEqual(config.ragged_buffer_factor, factor)

    with self.assertRaises(pydantic.ValidationError) as context:
      types.MaxTextConfig(**common_config, ragged_buffer_factor=0.5)
    self.assertIn("te_moe_block=True requires ragged_buffer_factor >= 1.0", str(context.exception))

    # Native ring-of-experts keeps its existing ragged-sort restriction, while
    # TE MoEBlock bypasses that native implementation and its validation.
    native_ring_config = {
        **common_config,
        "te_moe_block": False,
        "te_gmm_quantization": "",
        "override_logical_axis_rules": True,
        "use_ring_of_experts": True,
        "ragged_buffer_factor": 1.5,
    }
    with self.assertRaises(pydantic.ValidationError) as context:
      types.MaxTextConfig(**native_ring_config)
    self.assertIn("Ragged buffer factor is currently only supported with", str(context.exception))

    te_ring_config = {**native_ring_config, "te_moe_block": True, "te_gmm_quantization": "te_no_quant"}
    config = types.MaxTextConfig(**te_ring_config)
    self.assertEqual(config.ragged_buffer_factor, 1.5)

  def test_moe_dropless_fallback_modes(self):
    common_config = {
        "run_name": "test",
        "num_experts": 8,
        "base_mlp_dim": 64,
        "base_moe_mlp_dim": 64,
        "override_logical_axis_rules": True,
        "use_ring_of_experts": True,
        "use_ragged_sort": True,
        "ragged_buffer_factor": 1.5,
    }
    for mode in (None, "step", "layer"):
      with self.subTest(moe_dropless_fallback=mode):
        config = types.MaxTextConfig(**common_config, moe_dropless_fallback=mode)
        self.assertEqual(config.moe_dropless_fallback, mode)

    # YAML/CLI "none" reaches pydantic as None, so it must mean "off".
    for raw in ("none", "None"):
      with self.subTest(raw=raw):
        raw_keys = {**common_config, "moe_dropless_fallback": raw}
        kwargs = pyconfig._prepare_for_pydantic(raw_keys)  # pylint: disable=protected-access
        self.assertIsNone(types.MaxTextConfig(**kwargs).moe_dropless_fallback)

    with self.assertRaises(pydantic.ValidationError):
      types.MaxTextConfig(**common_config, moe_dropless_fallback="both")

    # The ragged all-to-all path (no ring of experts) supports both step and layer fallback.
    a2a_config = {**common_config, "use_ring_of_experts": False}
    self.assertEqual(types.MaxTextConfig(**a2a_config, moe_dropless_fallback="layer").moe_dropless_fallback, "layer")
    self.assertEqual(types.MaxTextConfig(**a2a_config, moe_dropless_fallback="step").moe_dropless_fallback, "step")
    a2a_no_rs = {**a2a_config, "use_ragged_sort": False}
    self.assertEqual(types.MaxTextConfig(**a2a_no_rs, moe_dropless_fallback="step").moe_dropless_fallback, "step")
    with self.assertRaises(pydantic.ValidationError) as context:
      types.MaxTextConfig(**a2a_no_rs, moe_dropless_fallback="layer")
    self.assertIn("use_ragged_sort=True", str(context.exception))

    with self.assertRaisesRegex(pydantic.ValidationError, "use_ragged_sort=True"):
      types.MaxTextConfig(**{**common_config, "use_ragged_sort": False}, moe_dropless_fallback="step")
    for mode in ("step", "layer"):
      with self.subTest(unsupported_backend="te_moe_block", mode=mode):
        with self.assertRaisesRegex(pydantic.ValidationError, "sparse_matmul=True and te_moe_block=False"):
          types.MaxTextConfig(
              **a2a_config,
              prefuse_moe_weights=True,
              te_moe_block=True,
              te_gmm_quantization="te_no_quant",
              moe_dropless_fallback=mode,
          )
      with self.subTest(unsupported_backend="dense", mode=mode):
        with self.assertRaisesRegex(pydantic.ValidationError, "sparse_matmul=True and te_moe_block=False"):
          types.MaxTextConfig(**a2a_config, sparse_matmul=False, moe_dropless_fallback=mode)
    with self.assertRaisesRegex(pydantic.ValidationError, "moe_dropless_fallback=None"):
      types.MaxTextConfig(
          **{**a2a_config, "use_ragged_sort": False},
          ici_expert_parallelism=1,
          ici_tensor_parallelism=1,
          sparse_matmul=True,
          use_tokamax_gmm=True,
          moe_flat_fsdp_weights=True,
          moe_use_fused_gmm3d=True,
          mlp_activations=["silu", "linear"],
          moe_dropless_fallback="step",
      )

  def test_tpu_tokamax_ring_config_validation_accepts_initial_config(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ring",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "ring_scan_unroll=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertEqual(config.context_parallel_strategy, "ring")
    self.assertEqual(config.ici_context_parallelism, 2)
    self.assertEqual(config.ring_scan_unroll, 2)
    self.assertEqual(config.attention, "flash")
    self.assertTrue(config.use_tokamax_splash)

  def test_tpu_tokamax_ring_config_validation_accepts_load_balance(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ring",
        "context_parallel_load_balance=True",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertTrue(config.context_parallel_load_balance)

  def test_tpu_tokamax_ring_config_validation_accepts_mla(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "attention_type=mla",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ring",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertEqual(config.attention_type, "mla")

  def test_tpu_tokamax_ring_config_validation_accepts_packing(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ring",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=True",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertTrue(config.packing)

  def test_tpu_tokamax_ring_config_validation_accepts_packed_load_balance(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ring",
        "context_parallel_load_balance=True",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=True",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertTrue(config.context_parallel_load_balance)
    self.assertTrue(config.packing)

  def test_tpu_tokamax_ring_config_validation_accepts_indexer(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "attention_type=mla",
        "use_indexer=True",
        "q_lora_rank=1",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ring",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertTrue(config.use_indexer)
    self.assertEqual(config.attention_type, "mla")

  def test_indexer_all_gather_context_parallelism_accepts_attention_sink(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "attention_type=mla",
        "use_indexer=True",
        "q_lora_rank=1",
        "attention_sink=True",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=all_gather",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertTrue(config.use_indexer)
    self.assertTrue(config.attention_sink)
    self.assertEqual(config.context_parallel_strategy, "all_gather")

  def test_tpu_tokamax_ring_config_validation_rejects_unsupported_configs(self):
    base_args = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ring",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    cases = [
        (["ici_context_parallelism=1"], ["ici_context_parallelism=2"], "context_parallel_size > 1"),
        (["context_sharding=expert", "ici_expert_parallelism=2"], [], "context_sharding"),
        (["dq_reduction_steps=2"], [], "dq_reduction_steps"),
        (["ring_scan_unroll=-1"], [], "ring_scan_unroll"),
        (["max_target_length=2050"], [], "context_parallel_size squared"),
        (["attention=dot_product"], ["attention=flash"], "attention=flash"),
        (["use_tokamax_splash=False"], ["use_tokamax_splash=True"], "use_tokamax_splash"),
        (["use_jax_splash=True"], ["use_jax_splash=False"], "use_jax_splash"),
        (["attention_type=full"], [], "attention_type"),
        (["attention_type=local_sliding", "sliding_window_size=128"], [], "attention_type"),
        (["attention_type=chunk", "chunk_attn_window_size=128"], [], "attention_type"),
        (["attention_type=compressed"], [], "attention_type"),
        (["attention_type=mla", "packing=True"], ["packing=False"], "packing"),
        (["attention_type=mla", "use_batch_split_schedule=True"], [], "batch-split"),
        (["attention_type=block_diffusion"], [], "attention_type"),
        (
            [
                "context_parallel_load_balance=True",
                "ici_context_parallelism=3",
                "max_target_length=2304",
            ],
            ["context_parallel_load_balance=False", "ici_context_parallelism=2"],
            "even context_parallel_size",
        ),
        (
            [
                "context_parallel_load_balance=True",
                "mtp_num_layers=1",
            ],
            ["context_parallel_load_balance=False"],
            "MTP",
        ),
        (["use_ragged_attention=True"], [], "ragged attention"),
        (["attention_sink=True"], [], "attention sinks"),
        (["use_chunked_prefill=True"], [], "chunked prefill"),
        (["moba=True"], [], "MoBA"),
        (["use_multimodal=True"], [], "multimodal"),
        (["use_qk_clip=True"], [], "QK-Clip"),
        (["dropout_rate=0.1"], [], "dropout"),
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    for bad_args, args_to_remove, expected_regex in cases:
      with self.subTest(bad_args=bad_args):
        argv = [arg for arg in base_args if arg not in args_to_remove]
        argv.extend(bad_args)
        with unittest.mock.patch("jax.devices", return_value=mock_devices):
          with self.assertRaisesRegex((ValueError, pydantic.ValidationError), expected_regex):
            pyconfig.initialize(argv)

  def test_compressed_attention_rejects_context_parallelism(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "attention_type=compressed",
        "compress_ratios=[0, 128]",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      with self.assertRaisesRegex(ValueError, "Context parallelism .* is not supported with attention_type='compressed'"):
        pyconfig.initialize(argv)

  def test_compressed_attention_allows_context_parallelism_when_all_ratios_are_zero(self):
    """A compress_ratio of 0 downgrades the layer to local sliding, so CP stays legal."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "attention_type=compressed",
        "compress_ratios=[0, 0]",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)
    self.assertEqual(config.attention_type, "compressed")

  def test_compressed_attention_rejects_unsupported_dq_reduction_steps(self):
    base_args = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "attention_type=compressed",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      with self.assertRaisesRegex(ValueError, "requires dq_reduction_steps to be 0 or 3"):
        pyconfig.initialize(base_args + ["dq_reduction_steps=2"])
      # 0 (unset) and 3 both remain valid.
      for valid in ("dq_reduction_steps=0", "dq_reduction_steps=3"):
        with self.subTest(valid=valid):
          pyconfig.initialize(base_args + [valid])

  def test_tpu_ulysses_config_validation_accepts_initial_config(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ulysses",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=4",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertEqual(config.context_parallel_strategy, "ulysses")
    self.assertEqual(config.ici_context_parallelism, 4)
    self.assertFalse(config.context_parallel_load_balance)

  def test_tpu_ulysses_config_validation_accepts_fewer_kv_heads_than_context_ranks(
      self,
  ):
    """1 (MQA) or 2 KV heads at context 4 or 8 are repeated across the context ranks."""
    for base_num_kv_heads in (1, 2):
      for ici_context_parallelism in (4, 8):
        with self.subTest(
            base_num_kv_heads=base_num_kv_heads,
            ici_context_parallelism=ici_context_parallelism,
        ):
          argv = [
              "",
              _BASE_CONFIG_PATH,
              "run_name=test",
              "attention=flash",
              "use_tokamax_splash=True",
              "use_jax_splash=False",
              "context_parallel_strategy=ulysses",
              "context_parallel_load_balance=False",
              f"ici_context_parallelism={ici_context_parallelism}",
              "base_num_query_heads=32",
              f"base_num_kv_heads={base_num_kv_heads}",
              "hardware=tpu",
              "packing=True",
              "skip_jax_distributed_system=True",
          ]
          mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
          with unittest.mock.patch("jax.devices", return_value=mock_devices):
            config = pyconfig.initialize(argv)
          self.assertEqual(config.num_kv_heads, base_num_kv_heads)
          self.assertEqual(config.context_parallel_strategy, "ulysses")

  def test_tpu_ulysses_config_validation_accepts_packing(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ulysses",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=4",
        "hardware=tpu",
        "packing=True",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertTrue(config.packing)

  def test_tpu_ulysses_config_validation_accepts_full_attention(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "attention_type=full",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ulysses",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=4",
        "hardware=tpu",
        "packing=True",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertEqual(config.attention_type, "full")
    self.assertTrue(config.packing)

  def test_context_parallel_strategy_is_normalized(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=Ulysses",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=4",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertEqual(config.context_parallel_strategy, "ulysses")

  def test_tpu_ulysses_config_validation_rejects_unsupported_configs(self):
    base_args = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=ulysses",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=4",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    cases = [
        (["context_parallel_load_balance=True"], ["context_parallel_load_balance=False"], "load_balance"),
        (["base_num_query_heads=18"], [], "requires num_query_heads"),
        (["base_num_kv_heads=10"], [], "requires num_kv_heads"),
        (
            ["base_num_query_heads=24", "base_num_kv_heads=6"],
            [],
            r"requires num_kv_heads \(6\).*or to divide it",
        ),
        (["attention_type=mla"], [], "global causal or full attention"),
        (["attention_type=local_sliding", "sliding_window_size=128"], [], "global causal or full attention"),
        (["attention_type=chunk", "chunk_attn_window_size=128"], [], "global causal or full attention"),
        (["attention_type=compressed"], [], "global causal or full attention"),
        (["use_qk_clip=True"], [], "QK-Clip"),
        (["dq_reduction_steps=2"], [], "dq_reduction_steps"),
        (["attention=dot_product"], ["attention=flash"], "attention=flash"),
        (["use_tokamax_splash=False"], ["use_tokamax_splash=True"], "use_tokamax_splash"),
        (["use_jax_splash=True"], ["use_jax_splash=False"], "use_jax_splash"),
        (["max_target_length=2050"], [], "divisible by context_parallel_size"),
        (["ici_context_parallelism=-1"], ["ici_context_parallelism=4"], "explicit positive"),
        (["dcn_context_parallelism=-1"], [], "explicit positive"),
        (["dcn_context_parallelism=2"], [], "dcn context parallelism"),
        (
            ["ici_context_parallelism=-1", "dcn_context_parallelism=-1"],
            ["ici_context_parallelism=4"],
            "explicit positive",
        ),
        (["ici_context_parallelism=1"], ["ici_context_parallelism=4"], "context_parallel_size > 1"),
        (["context_sharding=expert"], [], "context_sharding"),
        (["use_ragged_attention=True"], [], "ragged attention"),
        (["attention_sink=True"], [], "attention sinks"),
        (["use_indexer=True", "attention_type=mla", "q_lora_rank=1"], [], "sparse indexer"),
        (["use_chunked_prefill=True"], [], "chunked prefill"),
        (["moba=True"], [], "MoBA"),
        (["use_multimodal=True"], [], "multimodal"),
        (["dropout_rate=0.1"], [], "dropout"),
        (["context_parallel_strategy=ulysess"], ["context_parallel_strategy=ulysses"], "context_parallel_strategy"),
        (["hardware=gpu"], ["hardware=tpu"], "only supported on TPU"),
        (["hardware=gpu_multiprocess"], ["hardware=tpu"], "only supported on TPU"),
        (["hardware=cpu"], ["hardware=tpu"], "only supported on TPU"),
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    for bad_args, args_to_remove, expected_regex in cases:
      with self.subTest(bad_args=bad_args):
        argv = [arg for arg in base_args if arg not in args_to_remove]
        argv.extend(bad_args)
        with unittest.mock.patch("jax.devices", return_value=mock_devices):
          with self.assertRaisesRegex((ValueError, pydantic.ValidationError), expected_regex):
            pyconfig.initialize(argv)

  def test_tpu_usp_config_validation_accepts_initial_config(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=usp",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "ici_context_usp_ulysses_parallelism=2",
        "ring_scan_unroll=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertEqual(config.context_parallel_strategy, "usp")
    self.assertEqual(config.ici_context_parallelism, 2)
    self.assertEqual(config.ici_context_usp_ulysses_parallelism, 2)
    self.assertEqual(config.ring_scan_unroll, 2)
    self.assertEqual(config.ulysses_context_sharding, "context_usp_ulysses")
    context_usp_ulysses_index = config.mesh_axes.index("context_usp_ulysses")
    self.assertEqual(context_usp_ulysses_index, config.mesh_axes.index("context") + 1)
    self.assertEqual(config.ici_parallelism[context_usp_ulysses_index], 2)
    self.assertEqual(types.infer_cp_axes(config.logical_axis_rules), ("context", "context_usp_ulysses"))
    self.assertEqual(types.infer_cp_axes(config.logical_axis_rules_for_eval), ("context", "context_usp_ulysses"))

  def test_tpu_usp_config_validation_accepts_packing(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=usp",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "ici_context_usp_ulysses_parallelism=2",
        "hardware=tpu",
        "packing=True",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertTrue(config.packing)

  def test_tpu_usp_config_validation_accepts_load_balance(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=usp",
        "context_parallel_load_balance=True",
        "ici_context_parallelism=2",
        "ici_context_usp_ulysses_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertTrue(config.context_parallel_load_balance)

  def test_context_usp_ulysses_parallelism_requires_usp(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "ici_context_usp_ulysses_parallelism=2",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      with self.assertRaisesRegex(
          (ValueError, pydantic.ValidationError), "only supported when context_parallel_strategy='usp'"
      ):
        pyconfig.initialize(argv)

  def test_tpu_usp_config_validation_rejects_unsupported_configs(self):
    base_args = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "attention=flash",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "context_parallel_strategy=usp",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "ici_context_usp_ulysses_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    cases = [
        (
            ["context_parallel_load_balance=True", "ici_context_parallelism=3"],
            ["context_parallel_load_balance=False", "ici_context_parallelism=2"],
            "even ici_context_parallelism",
        ),
        (["attention=dot_product"], ["attention=flash"], "attention=flash"),
        (["use_tokamax_splash=False"], ["use_tokamax_splash=True"], "use_tokamax_splash"),
        (["use_jax_splash=True"], ["use_jax_splash=False"], "use_jax_splash"),
        (["attention_type=mla"], [], "global causal attention"),
        (["use_ragged_attention=True"], [], "ragged attention"),
        (["attention_sink=True"], [], "attention sinks"),
        (["use_indexer=True", "attention_type=mla", "q_lora_rank=1"], [], "sparse indexer"),
        (["use_chunked_prefill=True"], [], "chunked prefill"),
        (["use_multimodal=True"], [], "multimodal"),
        (["dropout_rate=0.1"], [], "dropout"),
        (["dq_reduction_steps=2"], [], "dq_reduction_steps"),
        (["use_qk_clip=True"], [], "QK-Clip"),
        (["context_sharding=expert"], [], "context_sharding"),
        (["ulysses_context_sharding=expert"], [], "ulysses_context_sharding"),
        (["custom_mesh_and_rule=pure-fsdp"], [], "mesh axis 'context' in"),
        (["custom_mesh_and_rule=cp-as-ep"], [], "mesh axis 'context_usp_ulysses' in"),
        (["logical_axis_rules=[['activation_length',['context']]]"], [], r"in logical_axis_rules\."),
        (["custom_mesh_and_rule_for_eval=pure-fsdp"], [], "logical_axis_rules_for_eval"),
        (["ici_context_parallelism=1"], ["ici_context_parallelism=2"], "ring dimension"),
        (["ici_context_usp_ulysses_parallelism=1"], ["ici_context_usp_ulysses_parallelism=2"], "Ulysses dimension"),
        (["ici_context_parallelism=-1"], ["ici_context_parallelism=2"], "explicit positive"),
        (["ici_context_usp_ulysses_parallelism=-1"], ["ici_context_usp_ulysses_parallelism=2"], "explicit positive"),
        (["dcn_context_parallelism=2"], [], "dcn context parallelism"),
        (["dcn_context_usp_ulysses_parallelism=2"], [], "dcn context parallelism"),
        (["dcn_context_parallelism=-1"], [], "explicit positive"),
        (["dcn_context_usp_ulysses_parallelism=-1"], [], "explicit positive"),
        (["mtp_num_layers=1"], [], "multi-token prediction"),
        (["sa_bwd_dkv_megacore=True"], [], "sa_bwd_dkv_megacore"),
        (["max_target_length=2050"], [], "total context parallelism"),
        (["ici_context_parallelism=4", "max_target_length=2056"], ["ici_context_parallelism=2"], "squared"),
        (
            ["base_num_query_heads=18", "ici_context_usp_ulysses_parallelism=4"],
            ["ici_context_usp_ulysses_parallelism=2"],
            "requires num_query_heads",
        ),
        (["base_num_kv_heads=1"], [], "MQA"),
        (
            ["base_num_kv_heads=10", "ici_context_usp_ulysses_parallelism=4"],
            ["ici_context_usp_ulysses_parallelism=2"],
            "requires num_kv_heads",
        ),
        (["hardware=gpu"], ["hardware=tpu"], "only supported on TPU"),
        (["hardware=cpu"], ["hardware=tpu"], "only supported on TPU"),
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    for bad_args, args_to_remove, expected_regex in cases:
      with self.subTest(bad_args=bad_args):
        argv = [arg for arg in base_args if arg not in args_to_remove]
        argv.extend(bad_args)
        with unittest.mock.patch("jax.devices", return_value=mock_devices):
          with self.assertRaisesRegex((ValueError, pydantic.ValidationError), expected_regex):
            pyconfig.initialize(argv)

  def test_load_balanced_chunk_context_parallel_config(self):
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "attention_type=chunk",
        "chunk_attn_window_size=256",
        "context_parallel_load_balance=True",
        "ici_context_parallelism=2",
        "hardware=tpu",
        "packing=False",
        "dataset_type=synthetic",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertEqual(config.attention_type, "chunk")
    self.assertTrue(config.context_parallel_load_balance)

  def test_block_diffusion_attention_config(self):
    config = pyconfig.initialize(
        [
            "",
            _BASE_CONFIG_PATH,
            "run_name=test",
            "steps=1",
            "attention=dot_product",
            "attention_type=block_diffusion",
            "causal_block_size=7",
            "vocab_size=256",
            "max_target_length=2048",
            "hardware=cpu",
            "packing=False",
            "skip_jax_distributed_system=True",
        ]
    )

    self.assertEqual(config.attention_type, "block_diffusion")
    self.assertEqual(config.causal_block_size, 7)
    self.assertNotEqual(config.max_target_length % config.causal_block_size, 0)

  def test_block_diffusion_attention_rejects_unsupported_configs(self):
    base_overrides = {
        "run_name": "test",
        "steps": 1,
        "attention": "dot_product",
        "attention_type": "block_diffusion",
        "causal_block_size": 32,
        "vocab_size": 256,
        "max_target_length": 2048,
        "hardware": "cpu",
        "packing": False,
        "skip_jax_distributed_system": True,
    }
    cases = (
        {"causal_block_size": 0},
        {"packing": True},
        {"attention": "cudnn_flash_te"},
        {"attention": "flash", "hardware": "gpu"},
    )
    for overrides in cases:
      with self.subTest(overrides=overrides):
        values = base_overrides | overrides
        argv = ["", _BASE_CONFIG_PATH, *(f"{key}={value}" for key, value in values.items())]
        with self.assertRaises((ValueError, pydantic.ValidationError)):
          pyconfig.initialize(argv)

  def test_full_attention_rejects_cudnn_flash_te_and_accepts_cudnn_flash_jax(self):
    te_argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "attention_type=full",
        "attention=cudnn_flash_te",
        "hardware=gpu",
        "skip_jax_distributed_system=True",
    ]
    with self.assertRaisesRegex(pydantic.ValidationError, "attention='cudnn_flash_te'"):
      pyconfig.initialize(te_argv)

    jax_argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "attention_type=full",
        "attention=cudnn_flash_jax",
        "hardware=gpu",
        "skip_jax_distributed_system=True",
    ]
    config = pyconfig.initialize(jax_argv)
    self.assertEqual(config.attention_type, "full")
    self.assertEqual(config.attention, "cudnn_flash_jax")

  def test_default_attention_remains_global(self):
    config = pyconfig.initialize(["", _BASE_CONFIG_PATH, "run_name=test", "steps=1"])

    self.assertEqual(config.attention_type, "global")
    self.assertEqual(config.training_objective, "causal_lm")
    self.assertEqual(config.block_diffusion_mask_id, -1)

  def test_cpu_hardware_disables_megablox(self):
    """Tests that megablox is automatically disabled when hardware=cpu."""
    config = pyconfig.initialize(
        [
            "",
            _BASE_CONFIG_PATH,
            "run_name=test",
            "hardware=cpu",
            "megablox=True",
            "skip_jax_distributed_system=True",
        ]
    )
    self.assertFalse(config.megablox)

  def test_block_diffusion_pretraining_config(self):
    config = pyconfig.initialize(
        [
            "",
            _BASE_CONFIG_PATH,
            "run_name=test",
            "steps=1",
            "training_objective=block_diffusion",
            "attention=dot_product",
            "attention_type=block_diffusion",
            "causal_block_size=7",
            "block_diffusion_mask_id=100",
            "block_diffusion_min_noise=0.05",
            "vocab_size=256",
            "max_target_length=2048",
            "packing=False",
            "dataset_type=hf",
            "hf_path=parquet",
            "hardware=cpu",
        ]
    )

    self.assertEqual(config.training_objective, "block_diffusion")
    self.assertEqual(config.block_diffusion_mask_id, 100)
    self.assertEqual(config.block_diffusion_min_noise, 0.05)
    self.assertEqual(config.block_diffusion_logit_alignment, "same_position")
    self.assertEqual(config.block_diffusion_canvas_policy, "all_masked")

  def test_block_diffusion_pretraining_rejects_incompatible_config(self):
    base_overrides = {
        "run_name": "test",
        "steps": 1,
        "training_objective": "block_diffusion",
        "attention": "dot_product",
        "attention_type": "block_diffusion",
        "causal_block_size": 32,
        "block_diffusion_mask_id": 100,
        "block_diffusion_min_noise": 0.05,
        "vocab_size": 256,
        "max_target_length": 2048,
        "packing": False,
        "dataset_type": "hf",
        "hf_path": "parquet",
        "hardware": "cpu",
    }
    cases = (
        ({"attention_type": "global"}, "attention_type='block_diffusion'"),
        ({"block_diffusion_mask_id": -1}, "block_diffusion_mask_id"),
        ({"block_diffusion_mask_id": 256}, "block_diffusion_mask_id"),
        ({"block_diffusion_min_noise": 0.0}, "block_diffusion_min_noise"),
        ({"packing": True}, "packing=False"),
        ({"mtp_num_layers": 1}, "MTP"),
        ({"num_vocab_tiling": 2}, "vocabulary tiling"),
        ({"dataset_type": "tfds"}, "dataset_type='hf'"),
        (
            {
                "dataset_type": "grain",
                "grain_file_type": "arrayrecord",
                "grain_train_files": "/x/*",
                "grain_use_elastic_iterator": True,
            },
            "grain_use_elastic_iterator",
        ),
        (
            {
                "dataset_type": "grain",
                "grain_file_type": "mmap",
                "grain_train_files": "/x/*",
            },
            "grain_file_type='mmap'",
        ),
        (
            {
                "dataset_type": "grain",
                "grain_file_type": "mmap_npy",
                "grain_train_files": "/x/*",
            },
            "grain_file_type='mmap'",
        ),
        ({"use_dpo": True}, "DPO"),
        ({"use_multimodal": True}, "text-only"),
        ({"block_diffusion_logit_alignment": "shifted"}, "seed_and_mask"),
        ({"block_diffusion_canvas_policy": "seed_and_mask"}, "same_position/all_masked"),
        (
            {
                "causal_block_size": 1,
                "block_diffusion_logit_alignment": "shifted",
                "block_diffusion_canvas_policy": "seed_and_mask",
            },
            "causal_block_size >= 2",
        ),
    )
    for overrides, expected_regex in cases:
      with self.subTest(overrides=overrides):
        values = base_overrides | overrides
        argv = ["", _BASE_CONFIG_PATH, *(f"{key}={value}" for key, value in values.items())]
        with self.assertRaisesRegex((ValueError, pydantic.ValidationError), expected_regex):
          pyconfig.initialize(argv)

  def test_block_diffusion_sft_config(self):
    config = pyconfig.initialize(
        [
            "",
            _BASE_CONFIG_PATH,
            "run_name=test",
            "steps=1",
            "training_objective=block_diffusion",
            "attention=dot_product",
            "attention_type=block_diffusion",
            "causal_block_size=8",
            "block_diffusion_mask_id=100",
            "vocab_size=256",
            "packing=False",
            "dataset_type=hf",
            "hf_path=parquet",
            "use_sft=True",
            "sft_train_on_completion_only=True",
            "hardware=cpu",
        ]
    )

    self.assertTrue(config.use_sft)
    self.assertTrue(config.sft_train_on_completion_only)

  def test_shifted_block_diffusion_requires_seeded_canvas(self):
    config = pyconfig.initialize(
        [
            "",
            _BASE_CONFIG_PATH,
            "run_name=test",
            "steps=1",
            "training_objective=block_diffusion",
            "attention=dot_product",
            "attention_type=block_diffusion",
            "causal_block_size=8",
            "block_diffusion_mask_id=100",
            "block_diffusion_logit_alignment=shifted",
            "block_diffusion_canvas_policy=seed_and_mask",
            "vocab_size=256",
            "packing=False",
            "dataset_type=hf",
            "hf_path=parquet",
            "hardware=cpu",
        ]
    )

    self.assertEqual(config.block_diffusion_logit_alignment, "shifted")
    self.assertEqual(config.block_diffusion_canvas_policy, "seed_and_mask")

  def test_rampup_batch_size_validation(self):
    """Unusable rampup settings must raise rather than silently misconfiguring the schedule."""
    base_args = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "enable_rampup_batch_size=True",
        "per_device_batch_size_start=4",
        "per_device_batch_size=16",
        "per_device_batch_size_increment=4",
        "global_rampup_samples=500",
        "skip_jax_distributed_system=True",
    ]
    cases = [
        (["per_device_batch_size_increment=0"], "per_device_batch_size_increment must be positive"),
        (["per_device_batch_size_start=0"], "per_device_batch_size_start must be positive"),
        (["global_rampup_samples=0"], "global_rampup_samples must be positive"),
        (["per_device_batch_size=4"], "must be greater than per_device_batch_size_start"),
        (["per_device_batch_size=2"], "must be greater than per_device_batch_size_start"),
        (["per_device_batch_size=15"], "divisible by per_device_batch_size_increment"),
        (
            ["per_device_batch_size_start=0.25", "per_device_batch_size_increment=0.0625", "per_device_batch_size=0.75"],
            "must be a positive integer",
        ),
        (
            [
                "per_device_batch_size_start=0.1875",
                "per_device_batch_size_increment=0.1875",
                "per_device_batch_size=0.75",
            ],
            "must be a positive integer",
        ),
        (
            [
                "ici_fsdp_parallelism=4",
                "ici_context_parallelism=2",
                "gradient_accumulation_steps=2",
                "per_device_batch_size_start=0.375",
                "per_device_batch_size_increment=0.375",
                "per_device_batch_size=0.75",
            ],
            "divisible by gradient_accumulation_steps",
        ),
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    for bad_args, expected_regex in cases:
      with self.subTest(bad_args=bad_args):
        argv = base_args + bad_args
        with unittest.mock.patch("jax.devices", return_value=mock_devices):
          with self.assertRaisesRegex((ValueError, pydantic.ValidationError), expected_regex):
            pyconfig.initialize(argv)

    # A well-formed rampup config is still accepted.
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(base_args)
    self.assertTrue(config.enable_rampup_batch_size)

  def test_rampup_validation_skipped_when_disabled(self):
    """The checks must not fire when rampup is off, whatever the rampup fields hold."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "enable_rampup_batch_size=False",
        "per_device_batch_size_start=0",
        "per_device_batch_size_increment=0",
        "skip_jax_distributed_system=True",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)
    self.assertFalse(config.enable_rampup_batch_size)

  def test_fractional_batch_loads_fewer_rows_with_grad_accum(self):
    """Fractional batches with GA load only the rows the step needs.

    The loader needs the rows of a whole step to be a multiple of the device
    count, and each microbatch to split evenly over the input batch shards.
    Context parallelism splits the positions inside a row, not the rows; on the
    tensor axis each device holds a copy of the row. Values are
    (global_batch_size_to_load, global_batch_size_to_train_on,
    micro_batch_size_to_train_on).
    """
    base_args = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "skip_jax_distributed_system=True",
    ]
    fsdp4_cp2 = ["ici_fsdp_parallelism=4", "ici_context_parallelism=2"]
    fsdp2_cp4 = ["ici_fsdp_parallelism=2", "ici_context_parallelism=4"]
    fsdp8 = ["ici_fsdp_parallelism=8"]
    fsdp4_tp2 = ["ici_fsdp_parallelism=4", "ici_tensor_parallelism=2"]
    pipeline = [
        "ici_pipeline_parallelism=2",
        "ici_fsdp_parallelism=2",
        "ici_context_parallelism=2",
    ]
    diloco = [
        "enable_diloco=True",
        "ici_diloco_parallelism=2",
        "ici_fsdp_parallelism=2",
        "ici_context_parallelism=2",
    ]
    moe_ep_as_cp = [
        "custom_mesh_and_rule=ep-as-cp",
        "ici_fsdp_parallelism=2",
        "ici_expert_parallelism=4",
        "num_experts=4",
        "base_mlp_dim=64",
        "base_moe_mlp_dim=64",
    ]
    cases = [
        # 16 -> 8 and 32 -> 8 loaded rows.
        (fsdp4_cp2 + ["per_device_batch_size=0.5"], 2, (8, 8, 4)),
        (fsdp2_cp4 + ["per_device_batch_size=0.25"], 4, (8, 8, 2)),
        (fsdp4_tp2 + ["per_device_batch_size=0.5"], 2, (8, 8, 4)),
        # Two trained rows cannot fill four batch shards: pad each microbatch
        # to 4 rows (16, not 32), including when FSDP width comes from -1.
        (fsdp4_cp2 + ["per_device_batch_size=0.25"], 4, (16, 8, 2)),
        (
            [
                "ici_fsdp_parallelism=-1",
                "ici_context_parallelism=2",
                "per_device_batch_size=0.25",
            ],
            4,
            (16, 8, 2),
        ),
        # 5 trained rows/microbatch: 6 rows would split a device's rows
        # (24 rows, 3 per device), so it keeps 8 per microbatch as before.
        (fsdp2_cp4 + ["per_device_batch_size=0.6875"], 4, (32, 20, 5)),
        # Integral expansion scales rows (float field: 1.0 equals default).
        (
            fsdp4_cp2 + ["per_device_batch_size=0.5", "expansion_factor_real_data=1.0"],
            2,
            (8, 8, 4),
        ),
        (
            fsdp4_cp2 + ["per_device_batch_size=0.5", "expansion_factor_real_data=2.0"],
            2,
            (16, 8, 4),
        ),
        # Expert parallelism as CP (ep-as-cp) does not split input batch rows.
        (moe_ep_as_cp + ["per_device_batch_size=0.25"], 4, (8, 8, 2)),
        # Unchanged: without accumulation the step itself fills the devices,
        (fsdp4_cp2 + ["per_device_batch_size=0.5"], 1, (8, 4, 4)),
        # without non-batch parallelism each microbatch fills the batch shards,
        (fsdp8 + ["per_device_batch_size=0.5"], 2, (16, 8, 4)),
        # per_device_batch_size >= 1 loads what it trains,
        (fsdp4_cp2 + ["per_device_batch_size=1"], 2, (16, 16, 8)),
        # micro_batch_to_train == 0 keeps the old rule (8 * 0.0625 = 0.5 -> 0),
        (fsdp4_cp2 + ["per_device_batch_size=0.0625"], 2, (16, 0, 0)),
        # Tunix GA loads each microbatch as a global array over every device,
        (
            fsdp4_cp2
            + [
                "per_device_batch_size=0.5",
                "use_tunix_gradient_accumulation=True",
            ],
            2,
            (16, 8, 4),
        ),
        # DiLoCo splits per replica, TE MoE needs FSDP x EP rows, ramp-up
        # computes stage schedules from loaded batch sizes, and pipeline
        # parallelism rewrites the input batch rule after batch sizes are set,
        (diloco + ["per_device_batch_size=0.5"], 2, (16, 8, 4)),
        (
            fsdp4_cp2 + ["per_device_batch_size=0.5", "te_moe_block=True"],
            2,
            (16, 8, 4),
        ),
        (
            fsdp4_cp2
            + [
                "enable_rampup_batch_size=True",
                "per_device_batch_size_start=0.25",
                "per_device_batch_size_increment=0.25",
                "per_device_batch_size=0.75",
                "global_rampup_samples=500",
            ],
            2,
            (16, 12, 6),
        ),
        (pipeline + ["per_device_batch_size=0.5"], 2, (16, 8, 4)),
        # unknown or no input batch axes count every device as a batch shard,
        (
            fsdp4_cp2
            + [
                "per_device_batch_size=0.5",
                "input_data_sharding_logical_axes=['no_such_axis']",
            ],
            2,
            (16, 8, 4),
        ),
        (
            fsdp4_cp2
            + [
                "per_device_batch_size=0.5",
                "input_data_sharding_logical_axes=[]",
            ],
            2,
            (16, 8, 4),
        ),
        # and a non-integral expansion factor keeps the old rule (24, not 8).
        (
            fsdp4_cp2 + ["per_device_batch_size=0.5", "expansion_factor_real_data=1.5"],
            2,
            (24, 8, 4),
        ),
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    for extra_args, grad_accum, expected in cases:
      with self.subTest(extra_args=extra_args, grad_accum=grad_accum):
        argv = (
            base_args
            + extra_args
            + [
                f"gradient_accumulation_steps={grad_accum}",
                "eval_per_device_batch_size=0.5",
            ]
        )
        with unittest.mock.patch("jax.devices", return_value=mock_devices):
          config = pyconfig.initialize(argv)
        self.assertEqual(
            (
                config.global_batch_size_to_load,
                config.global_batch_size_to_train_on,
                config.micro_batch_size_to_train_on,
            ),
            expected,
        )
        # Loaded steps still fill devices, and eval (no GA) is unchanged.
        self.assertEqual(config.global_batch_size_to_load % 8, 0)
        scale = config.expansion_factor_real_data if config.expansion_factor_real_data > 0 else 1
        eval_rows = (
            config.global_batch_size_to_load_eval,
            config.global_batch_size_to_eval_on,
        )
        self.assertEqual(eval_rows, (int(8 * scale), 4))

  def test_fractional_batch_rampup_keeps_schedule(self):
    """Fractional ramp-up with GA > 1 keeps the full loaded batch size."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "skip_jax_distributed_system=True",
        "ici_fsdp_parallelism=4",
        "ici_context_parallelism=2",
        "gradient_accumulation_steps=2",
        "enable_rampup_batch_size=True",
        "per_device_batch_size_start=0.5",
        "per_device_batch_size_increment=0.5",
        "per_device_batch_size=2.0",
        "global_rampup_samples=500",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)
    self.assertEqual(config.global_batch_size_to_load, 32)

  def test_fractional_batch_rows_across_slices(self):
    """2 slices x (FSDP=4, CP=2), pdbs=0.25, GA=4 (64 rows loaded before).

    Data parallelism over DCN doubles the batch shards, so each microbatch
    needs 8 rows (32 per step); context parallelism over DCN does not, so 4
    rows are enough (16 per step).
    """
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "skip_jax_distributed_system=True",
        "ici_fsdp_parallelism=4",
        "ici_context_parallelism=2",
        "per_device_batch_size=0.25",
        "gradient_accumulation_steps=4",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=i // 8) for i in range(16)]
    # Explicit DCN data width, default -1 (leftover slices), and DCN CP.
    for dcn_args, expected in (
        (["dcn_data_parallelism=2"], (32, 16)),
        ([], (32, 16)),
        (["dcn_data_parallelism=1", "dcn_context_parallelism=2"], (16, 16)),
    ):
      with self.subTest(dcn_args=dcn_args):
        with unittest.mock.patch("jax.devices", return_value=mock_devices):
          config = pyconfig.initialize(argv + dcn_args)
        self.assertEqual(config.num_slices, 2)
        self.assertEqual(
            (
                config.global_batch_size_to_load,
                config.global_batch_size_to_train_on,
            ),
            expected,
        )

  def test_fractional_batch_trained_rows_end_on_device_boundary(self):
    """16 devices, FSDP=2, CP=8, pdbs=0.3125 (5 rows), GA=8 (128 before).

    6 rows per microbatch would split the trained rows inside a device's rows
    (48 rows, 3 per device), so the microbatch steps up to 8 rows (64 per step,
    4 per device) and 40 trained rows span 10 full devices with no split.
    """
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "steps=1",
        "skip_jax_distributed_system=True",
        "ici_fsdp_parallelism=2",
        "ici_context_parallelism=8",
        "per_device_batch_size=0.3125",
        "gradient_accumulation_steps=8",
    ]
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(16)]
    with unittest.mock.patch("jax.devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)
    self.assertEqual(
        (
            config.global_batch_size_to_load,
            config.global_batch_size_to_train_on,
            config.micro_batch_size_to_train_on,
        ),
        (64, 40, 5),
    )

  @unittest.mock.patch.dict(os.environ, {pyconfig.yaml_key_to_env_key("steps"): "123"})
  def test_env_override(self):
    """Tests that environment variables override YAML values."""
    argv = ["", _BASE_CONFIG_PATH, "run_name=test"]
    config = pyconfig.initialize(argv)
    self.assertEqual(config.steps, 123)

  @unittest.mock.patch.dict(os.environ, {pyconfig.yaml_key_to_env_key("steps"): "123"})
  def test_cli_overrides_env_is_disallowed(self):
    """Tests that CLI arguments overriding environment variables fails."""
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "steps=456"]
    # The new config logic explicitly forbids overriding the same key
    # from both CLI and environment variables to prevent ambiguity.
    with self.assertRaises(ValueError):
      pyconfig.initialize(argv)

  def test_llama3_tokenizer_correction(self):
    """Tests that tokenizer_type is forced to 'tiktoken' for llama3."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "model_name=llama3.1-8b",
        "tokenizer_path=assets/tokenizer_llama3.tiktoken",
        "run_name=test",
    ]
    config = pyconfig.initialize(argv)
    self.assertEqual(config.tokenizer_type, "tiktoken")

  def test_initialize_pydantic_bad_keys(self):
    """Test that `pydantic.ValidationError` is raised on keys not in MaxTextConfig"""
    with self.assertRaises(ValueError):
      pyconfig.initialize_pydantic(
          [
              "",
              _BASE_CONFIG_PATH,
              "tokenizer_path=assets/tokenizer_llama3.tiktoken",
              "NOT_A_VALID_KEY=test",
          ]
      )

  def test_safetensors_dynamic_disallows_single_controller(self):
    """Tests that source_checkpoint_layout=safetensors_dynamic disallows enable_single_controller=True."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "source_checkpoint_layout=safetensors_dynamic",
        "enable_single_controller=true",
    ]
    with self.assertRaises(pydantic.ValidationError):
      pyconfig.initialize(argv)

  def test_elastic_backup_kind_validation(self):
    """Tests that elastic_backup_kind must be either 'snapshot' or 'checkpoint'."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "elastic_backup_kind=invalid_backup_kind",
    ]
    with self.assertRaises(pydantic.ValidationError):
      pyconfig.initialize(argv)

  def test_elastic_snapshot_mode_config(self):
    """Snapshot mode is the default, takes an interval, and is rejected where it can't work."""
    config = pyconfig.initialize(["", _BASE_CONFIG_PATH, "run_name=test"])
    self.assertEqual(config.elastic_backup_kind, "snapshot")
    self.assertEqual(config.elastic_snapshot_interval, 10)
    # Without elastic training the kind is inert, whatever the data pipeline.
    pyconfig.initialize(["", _BASE_CONFIG_PATH, "run_name=test", "dataset_type=tfds"])
    # Elastic runs outside the snapshot envelope opt out explicitly.
    config = pyconfig.initialize(
        [
            "",
            _BASE_CONFIG_PATH,
            "run_name=test",
            "elastic_enabled=true",
            "enable_single_controller=true",
            "dataset_type=tfds",
            "elastic_backup_kind=checkpoint",
        ]
    )
    self.assertEqual(config.elastic_backup_kind, "checkpoint")

    config = pyconfig.initialize(
        ["", _BASE_CONFIG_PATH, "run_name=test", "elastic_backup_kind=snapshot", "elastic_snapshot_interval=25"]
    )
    self.assertEqual(config.elastic_backup_kind, "snapshot")
    self.assertEqual(config.elastic_snapshot_interval, 25)

    with self.assertRaises(pydantic.ValidationError):
      pyconfig.initialize(["", _BASE_CONFIG_PATH, "run_name=test", "elastic_snapshot_interval=0"])

    snapshot_argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "elastic_enabled=true",
        "enable_single_controller=true",
        "elastic_backup_kind=snapshot",
    ]
    with self.assertRaisesRegex(pydantic.ValidationError, "not supported with DiLoCo"):
      pyconfig.initialize(snapshot_argv + ["enable_diloco=true"])
    with self.assertRaisesRegex(pydantic.ValidationError, "enable_rampup_batch_size"):
      pyconfig.initialize(
          snapshot_argv
          + [
              "enable_rampup_batch_size=true",
              "per_device_batch_size=4",
              "per_device_batch_size_start=1",
              "per_device_batch_size_increment=1",
              "global_rampup_samples=100",
          ]
      )
    # Synthetic data needs no iterator position; real data needs grain's ElasticIterator.
    pyconfig.initialize(snapshot_argv + ["dataset_type=synthetic"])
    with self.assertRaisesRegex(pydantic.ValidationError, "grain_use_elastic_iterator"):
      pyconfig.initialize(snapshot_argv + ["dataset_type=tfds"])
    with self.assertRaisesRegex(pydantic.ValidationError, "grain_use_elastic_iterator"):
      pyconfig.initialize(snapshot_argv + ["dataset_type=grain", "grain_train_files=/x/*"])
    pyconfig.initialize(
        snapshot_argv
        + [
            "dataset_type=grain",
            "grain_train_files=/x/*",
            "grain_use_elastic_iterator=true",
            "grain_file_type=arrayrecord",
            "packing=false",
            "colocated_python_data_input=true",
        ]
    )

  def test_te_moe_dispatch_remat_location(self):
    """Dispatch outputs participate in the custom remat policy."""
    name = "te_moe_dispatch_remat_location"
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "remat_policy=custom"]
    default_config = pyconfig.initialize(argv)
    self.assertEqual(getattr(default_config, name), types.RematLocation.REMAT)
    for location in ("remat", "device", "offload"):
      with self.subTest(location=location):
        config = pyconfig.initialize(argv + [f"{name}={location}"])
        self.assertEqual(name in config.tensors_on_device, location == "device")
        self.assertEqual(name in config.tensors_to_offload, location == "offload")
    with self.assertRaises(pydantic.ValidationError):
      pyconfig.initialize(argv + [f"{name}=invalid"])

  def test_indexer_teacher_remat_location(self):
    """The DeepSeek-V4 CSA indexer loss teacher participates in the custom remat policy."""
    name = "indexer_teacher"
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "remat_policy=custom"]
    default_config = pyconfig.initialize(argv)
    self.assertEqual(getattr(default_config, name), types.RematLocation.REMAT)
    for location in ("remat", "device", "offload"):
      with self.subTest(location=location):
        config = pyconfig.initialize(argv + [f"{name}={location}"])
        self.assertEqual(name in config.tensors_on_device, location == "device")
        self.assertEqual(name in config.tensors_to_offload, location == "offload")
    with self.assertRaises(pydantic.ValidationError):
      pyconfig.initialize(argv + [f"{name}=invalid"])

  def test_indexer_cutoff_threshold_remat_policy(self):
    """Tests custom remat policy and validation for indexer_cutoff_threshold."""
    # 1. Verify custom remat policy puts indexer_cutoff_threshold on device
    argv_device = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "use_indexer=true",
        "attention_type=mla",
        "q_lora_rank=1536",
        "attention=dot_product",
        "remat_policy=custom",
        "indexer_cutoff_threshold=device",
    ]
    config_device = pyconfig.initialize(argv_device)
    self.assertIn("indexer_cutoff_threshold", config_device.tensors_on_device)

    # 2. Verify custom remat policy puts indexer_cutoff_threshold on offload
    argv_offload = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "use_indexer=true",
        "attention_type=mla",
        "q_lora_rank=1536",
        "attention=dot_product",
        "remat_policy=custom",
        "indexer_cutoff_threshold=offload",
    ]
    config_offload = pyconfig.initialize(argv_offload)
    self.assertIn("indexer_cutoff_threshold", config_offload.tensors_to_offload)

    # 3. Verify validation error when use_indexer=False and indexer_cutoff_threshold != 'remat'
    argv_invalid = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "use_indexer=false",
        "indexer_cutoff_threshold=device",
    ]
    with self.assertRaises(ValueError):
      pyconfig.initialize(argv_invalid)

  def test_sliced_mla_proj_disallows_non_qwix_quantization(self):
    """Tests that use_sliced_mla_proj=True is incompatible with module-level (non-Qwix) quantization."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "use_sliced_mla_proj=true",
        "quantization=int8",
    ]
    with self.assertRaisesRegex(pydantic.ValidationError, "only supported via Qwix interception"):
      pyconfig.initialize(argv)

  def test_sliced_mla_proj_allows_qwix_quantization(self):
    """Tests that use_sliced_mla_proj=True is allowed with Qwix interception quantization."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "use_sliced_mla_proj=true",
        "quantization=int8",
        "use_qwix_quantization=true",
    ]
    config = pyconfig.initialize(argv)
    self.assertTrue(config.use_sliced_mla_proj)
    self.assertTrue(config.use_qwix_quantization)

  def test_sliced_mla_proj_disallows_qwix_quantization_with_batch_split(self):
    """Tests that use_sliced_mla_proj=True is incompatible with batch-split Qwix quantization."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "use_sliced_mla_proj=true",
        "quantization=fp8_full",
        "use_qwix_quantization=true",
        "use_batch_split_schedule=true",
    ]
    with self.assertRaisesRegex(pydantic.ValidationError, "only supported via Qwix interception"):
      pyconfig.initialize(argv)

  def test_serve_fp8_weight_accepts_valid_config(self):
    """Tests valid serve_fp8_weight configuration."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "enable_checkpointing=false",
        "quantization=serve_fp8_weight",
        "weight_dtype=float8_e4m3fn",
    ]
    config = pyconfig.initialize(argv)
    self.assertEqual(config.quantization, "serve_fp8_weight")

  def test_serve_fp8_weight_threads_act_calibration_method(self):
    """Tests that serve_fp8_weight picks up act_quantization_calibration_method."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "enable_checkpointing=false",
        "quantization=serve_fp8_weight",
        "weight_dtype=float8_e4m3fn",
        "act_quantization_calibration_method=fixed,-224,224",
    ]
    quant = quantizations.configure_quantization(pyconfig.initialize(argv))
    self.assertIsInstance(quant, quantizations.ServeFp8WeightQuantization)
    self.assertEqual(quant.act_calibration_method, "fixed,-224,224")

  def test_serve_fp8_weight_requires_fp8_weight_dtype(self):
    """Tests that serve_fp8_weight requires an FP8 weight_dtype."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "enable_checkpointing=false",
        "quantization=serve_fp8_weight",
        "weight_dtype=bfloat16",
    ]
    with self.assertRaisesRegex((ValueError, pydantic.ValidationError), "requires weight_dtype to be an FP8 dtype"):
      pyconfig.initialize(argv)

  def test_serve_fp8_weight_rejects_qwix_quantization(self):
    """Tests that serve_fp8_weight rejects use_qwix_quantization=True."""
    argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "enable_checkpointing=false",
        "quantization=serve_fp8_weight",
        "weight_dtype=float8_e4m3fn",
        "use_qwix_quantization=true",
    ]
    with self.assertRaisesRegex((ValueError, pydantic.ValidationError), "not supported with use_qwix_quantization=True"):
      pyconfig.initialize(argv)

  def test_load_mesh_config_from_package_resources_when_not_on_disk(self):
    """Tests custom_mesh_and_rule falls back to pkgutil.get_data in archives."""
    # pylint: disable=protected-access
    with unittest.mock.patch("os.path.exists", return_value=False):
      mesh_cfg = types.MaxTextConfig._load_mesh_config_from_yaml("ep-as-dp")
      self.assertEqual(
          mesh_cfg.get("mesh_axes"),
          ["data", "fsdp", "fsdp_transpose", "expert"],
      )
      with self.assertRaisesRegex(ValueError, "Custom mesh config file not found"):
        types.MaxTextConfig._load_mesh_config_from_yaml("nonexistent-rule")

  def _elastic_config(self, *extra_argv, num_live_devices=16):
    """Initializes an elastic config on five 4-device slices, by default with one of them down."""
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "enable_checkpointing=false", "enable_single_controller=true"]
    all_devices = [unittest.mock.MagicMock(slice_index=i // 4) for i in range(20)]
    with (
        unittest.mock.patch("jax.devices", return_value=all_devices),
        unittest.mock.patch.object(types.elastic_utils, "ensure_elastic_manager_initialized"),
        unittest.mock.patch.object(types.elastic_utils, "live_devices", return_value=all_devices[:num_live_devices]),
    ):
      return pyconfig.initialize(argv + ["elastic_enabled=true", *extra_argv])

  def test_elastic_constant_padded_mode_scaling_and_rounding(self):
    for pdbs, logical, physical in ((5, 100, 112), (4, 80, 80)):
      with self.subTest(per_device_batch_size=pdbs):
        cfg = self._elastic_config("elastic_global_batch_size_mode=constant_padded", f"per_device_batch_size={pdbs}")
        self.assertEqual(
            (
                cfg.logical_global_batch_size_to_load,
                cfg.logical_global_batch_size_to_train_on,
                cfg.global_batch_size_to_load,
                cfg.global_batch_size_to_train_on,
                cfg.eval_per_device_batch_size,
                cfg.global_batch_size_to_load_eval,
            ),
            (logical, logical, physical, physical, pdbs, 16 * pdbs),
        )

    # Plain ceil(3 * 20 / 16) = 4 fails (4 * 16) % 6 == 0; vocab step=3 rounds per_device_batch_size up to 6.
    vocab_cfg = self._elastic_config(
        "elastic_global_batch_size_mode=constant_padded",
        "per_device_batch_size=3",
        "max_target_length=16",
        "num_vocab_tiling=6",
    )
    self.assertEqual((vocab_cfg.logical_global_batch_size_to_train_on, vocab_cfg.per_device_batch_size), (60, 6.0))
    with self.assertRaisesRegex((ValueError, pydantic.ValidationError), "divisible by the number of vocab tiles"):
      self._elastic_config(
          "elastic_global_batch_size_mode=constant_padded",
          "per_device_batch_size=5",
          "max_target_length=16",
          "num_vocab_tiling=6",
      )

    # Pipeline step=2 from non_batch_devices=4 rounds 5 -> 6 on 16 live devices (stage=4, data=4) and 7 -> 8 on 12 live
    # devices, while keeping eval_per_device_batch_size synchronized.
    pp_flags = (
        "elastic_global_batch_size_mode=constant_padded",
        "per_device_batch_size=4",
        "ici_pipeline_parallelism=4",
        "pipeline_delay_activation_forwarding=true",
        "base_num_decoder_layers=8",
        "eval_interval=5",
    )
    for live_devs, expected_pdbs in ((16, 6.0), (12, 8.0)):
      pp_cfg = self._elastic_config(*pp_flags, num_live_devices=live_devs)
      self.assertEqual(
          (
              pp_cfg.logical_global_batch_size_to_train_on,
              pp_cfg.per_device_batch_size,
              pp_cfg.eval_per_device_batch_size,
              pp_cfg.micro_batch_size_to_train_on,
              pp_cfg.micro_batch_size_to_eval_on,
          ),
          (80, expected_pdbs, expected_pdbs, 96, 96),
      )

    # 20 job devices (stage=4, data=5) with per_device_batch_size=1 and 5 microbatches cannot shard over data=5.
    with self.assertRaisesRegex(
        (ValueError, pydantic.ValidationError), "must be divisible by the activation_batch sharding size"
    ):
      self._elastic_config(
          "elastic_global_batch_size_mode=constant_padded",
          "per_device_batch_size=1",
          "ici_pipeline_parallelism=4",
          "num_pipeline_microbatches=5",
          "base_num_decoder_layers=8",
      )

  def test_elastic_constant_padded_mode_default_no_live_slice_and_aot_compile(self):
    default_cfg = self._elastic_config("per_device_batch_size=5")
    self.assertEqual(
        (
            default_cfg.elastic_global_batch_size_mode,
            default_cfg.logical_global_batch_size_to_load,
            default_cfg.global_batch_size_to_load,
        ),
        (types.ElasticGlobalBatchSizeMode.SCALED, None, 80),
    )
    with self.assertRaises(pydantic.ValidationError):
      self._elastic_config("elastic_global_batch_size_mode=invalid_mode")

    no_live = self._elastic_config(
        "elastic_global_batch_size_mode=constant_padded", "per_device_batch_size=5", num_live_devices=0
    )
    self.assertEqual((no_live.logical_global_batch_size_to_load, no_live.per_device_batch_size), (100, 5))

    for aot_flags in (
        ("compile_topology=v5e-32", "compile_topology_num_slices=2"),
        ("internal_compile=true", "internal_compile_num_devices=64"),
    ):
      aot = self._elastic_config("elastic_global_batch_size_mode=constant_padded", "per_device_batch_size=5", *aot_flags)
      self.assertEqual(
          (aot.num_target_devices, aot.logical_global_batch_size_to_load, aot.global_batch_size_to_load),
          (64, 320, 320),
      )

  def test_elastic_constant_padded_mode_rejects_unsupported_configs(self):
    keep = ("elastic_backup_kind=checkpoint", "elastic_global_batch_size_mode=constant_padded")
    for extra, error_regex in (
        ("per_device_batch_size=0.5", "requires an integer `per_device_batch_size >= 1`"),
        ("per_device_batch_size=1.5", "requires an integer `per_device_batch_size >= 1`"),
        ("dataset_type=tfds", "requires synthetic data"),
        ("dataset_type=grain grain_train_files=/x/*", "requires synthetic data"),
        ("subslice_shape=2,2", "not supported with `subslice_shape`"),
        ("expansion_factor_real_data=2", "requires `expansion_factor_real_data` to be -1 or 1"),
        ("expansion_factor_real_data=0.5", "requires `expansion_factor_real_data` to be -1 or 1"),
        (
            "ici_pipeline_parallelism=4 base_num_decoder_layers=8 eval_interval=5"
            " per_device_batch_size=4 eval_per_device_batch_size=6",
            "requires `eval_per_device_batch_size` to match `per_device_batch_size`",
        ),
        (
            "enable_rampup_batch_size=true per_device_batch_size=4 per_device_batch_size_start=1"
            " per_device_batch_size_increment=1 global_rampup_samples=100",
            "not supported with `enable_rampup_batch_size=True`",
        ),
        ("enable_diloco=true", "not supported with DiLoCo"),
        ("use_dpo=true packing=false", "not supported with DPO"),
        # MoE is supported through RoutedMoE's token_mask; only the MoE implementations that bypass it are rejected.
        ("num_experts=4 te_moe_block=true sparse_matmul=true", "not supported with MoE and `te_moe_block=True`"),
        (
            "num_experts=4 use_batch_split_schedule=true decoder_block=deepseek attention_type=mla",
            "not supported with MoE and `use_batch_split_schedule=True`",
        ),
        ("num_experts=4 use_lineage=true", "not supported with MoE and `use_lineage=True`"),
        ("num_experts=4 use_m3_model=true", "not supported with MoE and `use_m3_model=True`"),
        (
            "num_experts=4 decoder_block=kimi_linear packing=false",
            "not supported with MoE and `decoder_block=kimi_linear`",
        ),
        (
            "use_indexer=true attention_type=mla q_lora_rank=1536 attention=dot_product"
            " indexer_topk=8 max_target_length=64 indexer_loss_scaling_factor=0.1",
            "not supported with `indexer_loss_scaling_factor > 0`",
        ),
        ("use_qk_clip=true attention_type=mla decoder_block=deepseek", "not supported with QK-Clip"),
        (
            "use_tunix_gradient_accumulation=true gradient_accumulation_steps=2",
            "not supported with `use_tunix_gradient_accumulation=True` when `gradient_accumulation_steps > 1`",
        ),
    ):
      with self.subTest(extra=extra), self.assertRaisesRegex((ValueError, pydantic.ValidationError), error_regex):
        self._elastic_config(*keep, *extra.split())

    for extra in (
        "use_tunix_gradient_accumulation=true gradient_accumulation_steps=1 per_device_batch_size=5",
        # A plain MoE (RoutedMoE routes with a token_mask) is accepted.
        "num_experts=4 num_experts_per_tok=2 base_mlp_dim=256 base_moe_mlp_dim=256 per_device_batch_size=5",
        "num_experts=4 num_experts_per_tok=2 base_mlp_dim=256 base_moe_mlp_dim=256 sparse_matmul=false capacity_factor=1.25"
        " per_device_batch_size=5",
        "dataset_type=grain grain_train_files=/x/* grain_use_elastic_iterator=true grain_file_type=arrayrecord"
        " packing=false colocated_python_data_input=false per_device_batch_size=5",
        "dataset_type=grain grain_train_files=/x/* grain_use_elastic_iterator=true grain_file_type=arrayrecord"
        " packing=false colocated_python_data_input=true per_device_batch_size=5",
    ):
      cfg = self._elastic_config(*keep, *extra.split())
      self.assertEqual((cfg.logical_global_batch_size_to_load, cfg.global_batch_size_to_load), (100, 112))

  def test_grain_elastic_iterator_with_packing_or_mixture(self):
    """Packing or a mixture is checkpointed per data shard: accepted with auto or explicit shards, within its limits."""
    elastic = ["dataset_type=grain", "grain_use_elastic_iterator=true", "grain_file_type=arrayrecord"]
    packed = elastic + ["grain_train_files=/x/*", "packing=true", "grain_worker_count=0"]
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "enable_checkpointing=false"]
    for extra in (
        packed,
        elastic + ["grain_train_files=/x/*,0.3;/y/*,0.7", "packing=false", "grain_worker_count=0"],
        elastic + ["grain_train_mixture_config_path=/m.json", "grain_worker_count=0", "grain_elastic_num_shards=8"],
    ):
      pyconfig.initialize(argv + extra)
    for extra, error_regex in (
        ("grain_worker_count=1", "requires `grain_worker_count=0`"),
        ("expansion_factor_real_data=0.5", "requires `expansion_factor_real_data` to be -1 or 1"),
        ("num_data_replicas_per_process=2", "requires `num_data_replicas_per_process=1`"),
        ("use_truncation=false", "requires `use_truncation=True`"),
    ):
      with self.subTest(extra=extra), self.assertRaisesRegex(pydantic.ValidationError, error_regex):
        pyconfig.initialize(argv + packed + [extra])

    # Elastic training: snapshots need the MapDataset iterator's global position; every global batch mode works.
    packed.append("per_device_batch_size=5")
    with self.assertRaisesRegex(pydantic.ValidationError, "requires `elastic_backup_kind='checkpoint'`"):
      self._elastic_config(*packed, "elastic_backup_kind=snapshot")
    for mode, physical in (("scaled", 80), ("constant_padded", 112), ("constant_grad_accum", 160)):
      cfg = self._elastic_config(*packed, "elastic_backup_kind=checkpoint", f"elastic_global_batch_size_mode={mode}")
      self.assertEqual(cfg.global_batch_size_to_load, physical)

  def test_moe_exclude_padding_from_routing_rejects_unsupported_configs(self):
    """The flag needs routed experts and an MoE implementation that takes RoutedMoE's token_mask."""
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "enable_checkpointing=false", "moe_exclude_padding_from_routing=true"]
    moe = ["num_experts=4", "num_experts_per_tok=2", "base_moe_mlp_dim=256", "base_mlp_dim=256"]
    for extra, error_regex in (
        (["num_experts=1"], "requires num_experts > 1"),
        (moe + ["decoder_block=kimi_linear", "packing=false"], "not supported with decoder_block=kimi_linear"),
        (moe + ["use_m3_model=true"], "not supported with use_m3_model=True"),
    ):
      with self.subTest(extra=extra), self.assertRaisesRegex((ValueError, pydantic.ValidationError), error_regex):
        pyconfig.initialize(argv + extra)
    self.assertTrue(pyconfig.initialize(argv + moe).moe_exclude_padding_from_routing)

  def test_remat_policy_none_rejects_prefetch_fsdp_weights_and_pipeline_parallelism(self):
    """Tests that remat_policy=none is rejected with prefetch_fsdp_weights=True and pipeline parallelism."""
    base_argv = [
        "",
        _BASE_CONFIG_PATH,
        "run_name=test",
        "enable_checkpointing=false",
        "base_num_decoder_layers=2",
        "per_device_batch_size=2",
    ]
    # Baseline: default remat_policy='full' permits FSDP weight prefetch and pipeline parallelism.
    self.assertTrue(pyconfig.initialize([*base_argv, "prefetch_fsdp_weights=true"]).prefetch_fsdp_weights)
    self.assertTrue(
        pyconfig.initialize(
            [*base_argv, "compile_topology=v5e-16", "compile_topology_num_slices=1", "ici_pipeline_parallelism=2"]
        ).using_pipeline_parallelism
    )
    self.assertTrue(
        pyconfig.initialize(
            [*base_argv, "compile_topology=v5e-16", "compile_topology_num_slices=2", "dcn_pipeline_parallelism=2"]
        ).using_pipeline_parallelism
    )

    # Baseline: remat_policy=none succeeds when neither prefetch_fsdp_weights nor pipeline parallelism is enabled.
    for remat_flag in ("remat_policy=none", "remat_policy=NONE"):
      cfg = pyconfig.initialize([*base_argv, remat_flag])
      self.assertIsNone(cfg.remat_policy)
    direct_ok = types.MaxTextConfig(run_name="test", enable_checkpointing=False, remat_policy="none")
    self.assertEqual(direct_ok.remat_policy, types.RematPolicy.NONE)

    # pyconfig.initialize (normalizes 'none'/'NONE' -> None before Pydantic validation).
    for extra_flags, error_regex in (
        (["remat_policy=none", "prefetch_fsdp_weights=true"], "not supported with prefetch_fsdp_weights=True"),
        (["remat_policy=NONE", "prefetch_fsdp_weights=true"], "not supported with prefetch_fsdp_weights=True"),
        (
            ["remat_policy=none", "compile_topology=v5e-16", "ici_pipeline_parallelism=2"],
            "not supported with pipeline parallelism",
        ),
        (
            [
                "remat_policy=none",
                "compile_topology=v5e-16",
                "compile_topology_num_slices=2",
                "dcn_pipeline_parallelism=2",
            ],
            "not supported with pipeline parallelism",
        ),
    ):
      with self.subTest(loader="pyconfig", extra_flags=extra_flags):
        with self.assertRaisesRegex((ValueError, pydantic.ValidationError), error_regex):
          pyconfig.initialize([*base_argv, *extra_flags])

    # Direct MaxTextConfig instantiation (preserves 'none' / RematPolicy.NONE string without pyconfig normalization).
    for remat_val in ("none", types.RematPolicy.NONE, None):
      for bad_kwargs, error_regex in (
          ({"prefetch_fsdp_weights": True}, "not supported with prefetch_fsdp_weights=True"),
          ({"ici_pipeline_parallelism": 2}, "not supported with pipeline parallelism"),
          ({"dcn_pipeline_parallelism": 2}, "not supported with pipeline parallelism"),
      ):
        with self.subTest(loader="direct", remat_val=remat_val, bad_kwargs=bad_kwargs):
          with self.assertRaisesRegex(pydantic.ValidationError, error_regex):
            types.MaxTextConfig(
                run_name="test",
                enable_checkpointing=False,
                remat_policy=remat_val,
                **bad_kwargs,
            )

  def test_plan_constant_global_batch(self):
    """`plan_constant_global_batch` picks the least-padded (B', K') within the per-device bound, else rounds B up."""
    # (per_device_batch_size, gradient_accumulation_steps, job_devices, live_devices, alignment, max) -> (B', K').
    for args, expected in (
        # Legacy (-1): keep K, round B up to cover the logical batch. 4 -> 3 slices of 32 chips.
        ((1, 16, 128, 96, 1, -1), (2, 16)),
        ((8, 1, 128, 96, 1, -1), (11, 1)),
        # Bound == B: keep B, grow K; padding is less than one microbatch.
        ((1, 16, 128, 96, 1, 1), (1, 22)),  # 2048 logical -> 2112 physical (3%), not 3072 (33%).
        ((8, 1, 128, 96, 1, 8), (8, 2)),  # 1024 -> 1536: with K=1 nominal the padding equals the legacy B'=11 case.
        ((1, 8, 256, 224, 1, 1), (1, 10)),  # 8 -> 7 slices: 2048 -> 2240.
        ((1, 8, 256, 160, 1, 1), (1, 13)),  # 8 -> 5 slices: 2048 -> 2080.
        # Bound > B: the search may raise B when that pads less (1024 on 96 devices: B'=11, K'=1 pads 32 rows).
        ((8, 1, 128, 96, 1, 16), (11, 1)),
        # Alignment: B' must be a multiple of 2, even when the bound equals B (96 < 100 rows, so K' = 2).
        ((5, 1, 20, 16, 2, 5), (6, 2)),
        ((4, 1, 20, 16, 2, 4), (4, 2)),
        # Zero padding whenever the logical batch divides by the live microbatch.
        ((1, 16, 20, 16, 1, 1), (1, 20)),
        # The search never lowers B' below B: with B=8, K=2 on 128 -> 96 devices (logical 2048) the bound keeps B'=8,
        # K'=3 (2304 rows) rather than B'=2, K'=11 (2112 rows) so the microbatch shapes and scan count stay fixed.
        ((8, 2, 128, 96, 1, 8), (8, 3)),
    ):
      with self.subTest(args=args):
        self.assertEqual(types.plan_constant_global_batch(*args), expected)
    # Padding ties (B'=1, K'=22 and B'=2, K'=11 both pad 64 rows) go to the smaller B' (less activation memory).
    self.assertEqual(types.plan_constant_global_batch(1, 16, 128, 96, 1, 4), (1, 22))
    # With the bound equal to B (`constant_grad_accum`), B' = B and K' = ceil(logical / (live * B)) exactly.
    for b, k, job, live in ((1, 16, 128, 96), (8, 1, 128, 96), (3, 4, 256, 224), (5, 1, 20, 16)):
      with self.subTest(b=b, k=k, job=job, live=live):
        self.assertEqual(
            types.plan_constant_global_batch(b, k, job, live, 1, b), (b, math.ceil(b * k * job / (live * b)))
        )

  def test_elastic_constant_padded_mode_bounded_per_device_batch(self):
    """With `elastic_max_per_device_batch_size`, the per-device batch stays bounded and accumulation steps grow."""
    keep = ("elastic_global_batch_size_mode=constant_padded",)
    # 20 job devices, 16 live: logical 5 * 20 = 100 is covered by B'=5 on 16 devices with K'=2 (160 physical rows).
    cfg = self._elastic_config(*keep, "per_device_batch_size=5", "elastic_max_per_device_batch_size=5")
    self.assertEqual(
        (
            cfg.per_device_batch_size,
            cfg.gradient_accumulation_steps,
            cfg.logical_global_batch_size_to_train_on,
            cfg.global_batch_size_to_train_on,
            cfg.micro_batch_size_to_train_on,
            cfg.global_batch_size_to_load,
        ),
        (5.0, 2, 100, 160, 80, 160),
    )
    # Nominal K=16 with B=1: logical 320 = 16 live devices * 20 steps, zero padding.
    cfg = self._elastic_config(
        *keep, "per_device_batch_size=1", "gradient_accumulation_steps=16", "elastic_max_per_device_batch_size=1"
    )
    self.assertEqual(
        (cfg.per_device_batch_size, cfg.gradient_accumulation_steps, cfg.global_batch_size_to_train_on), (1.0, 20, 320)
    )
    # A looser bound lets the planner raise B when that pads less: logical 80 = 5 * 16 exactly.
    cfg = self._elastic_config(*keep, "per_device_batch_size=4", "elastic_max_per_device_batch_size=8")
    self.assertEqual((cfg.per_device_batch_size, cfg.gradient_accumulation_steps), (5.0, 1))
    # Pipeline alignment (step 2 on 16 live devices) is honoured without changing B=4; K grows instead.
    cfg = self._elastic_config(
        *keep,
        "per_device_batch_size=4",
        "elastic_max_per_device_batch_size=4",
        "ici_pipeline_parallelism=4",
        "pipeline_delay_activation_forwarding=true",
        "base_num_decoder_layers=8",
        "eval_interval=5",
    )
    self.assertEqual(
        (cfg.per_device_batch_size, cfg.eval_per_device_batch_size, cfg.gradient_accumulation_steps), (4.0, 4.0, 2)
    )
    # With every slice live (or none yet), the bound changes nothing.
    for live in (20, 0):
      cfg = self._elastic_config(
          *keep, "per_device_batch_size=5", "elastic_max_per_device_batch_size=5", num_live_devices=live
      )
      self.assertEqual((cfg.per_device_batch_size, cfg.gradient_accumulation_steps), (5.0, 1))
    # The legacy default is unchanged, and records the nominal per-device batch for the HBM budget check.
    cfg = self._elastic_config(*keep, "per_device_batch_size=5")
    self.assertEqual(
        (cfg.per_device_batch_size, cfg.gradient_accumulation_steps, cfg.elastic_nominal_per_device_batch_size),
        (7.0, 1, 5),
    )
    # When the per-device batch is unchanged there is nothing to fall back to.
    cfg = self._elastic_config(*keep, "per_device_batch_size=5", "elastic_max_per_device_batch_size=5")
    self.assertIsNone(cfg.elastic_nominal_per_device_batch_size)
    # logical 320 on 16 devices: B'=1 K'=20 and B'=2 K'=10 both pad nothing; the tie goes to the smaller B'.
    cfg = self._elastic_config(
        *keep, "per_device_batch_size=1", "gradient_accumulation_steps=16", "elastic_max_per_device_batch_size=2"
    )
    self.assertEqual((cfg.per_device_batch_size, cfg.gradient_accumulation_steps), (1.0, 20))

    with self.assertRaisesRegex(
        (ValueError, pydantic.ValidationError),
        "requires `elastic_max_per_device_batch_size` to be -1 or >= `per_device_batch_size`",
    ):
      self._elastic_config(*keep, "per_device_batch_size=5", "elastic_max_per_device_batch_size=3")
    # Rejected even when no resize is pending (all 20 devices live), since a later resize could change K.
    with self.assertRaisesRegex((ValueError, pydantic.ValidationError), "may change `gradient_accumulation_steps`"):
      self._elastic_config(
          *keep,
          "per_device_batch_size=5",
          "elastic_max_per_device_batch_size=5",
          "use_tunix_gradient_accumulation=true",
          num_live_devices=20,
      )
    # FP8 quantization asserts `gradient_accumulation_steps == 1` at train time, so a bound that may grow the steps on
    # a later resize is rejected up front, even with every device live.
    for quantization in ("fp8", "nanoo_fp8", "fp8_gpu", "te_fp8_delayedscaling"):
      with self.subTest(quantization=quantization):
        with self.assertRaisesRegex(
            (ValueError, pydantic.ValidationError), "may change `gradient_accumulation_steps`.*FP8 quantization"
        ):
          self._elastic_config(
              *keep,
              "per_device_batch_size=5",
              "elastic_max_per_device_batch_size=5",
              f"quantization={quantization}",
              num_live_devices=20,
          )

  def test_elastic_constant_grad_accum_mode(self):
    """`constant_grad_accum` keeps B and grows K to `ceil(GBS / (live * B))`; the per-device bound is implied."""
    keep = ("elastic_global_batch_size_mode=constant_grad_accum",)
    # 20 job devices, 16 live. (B, K) -> (B, ceil(B * 20 * K / (16 * B))) with the physical batch B * 16 * K'.
    for b, k, expected_steps in ((5, 1, 2), (1, 16, 20), (4, 1, 2), (3, 2, 3)):
      with self.subTest(b=b, k=k):
        cfg = self._elastic_config(*keep, f"per_device_batch_size={b}", f"gradient_accumulation_steps={k}")
        self.assertEqual(expected_steps, math.ceil(b * 20 * k / (16 * b)))
        self.assertEqual(
            (
                cfg.per_device_batch_size,
                cfg.gradient_accumulation_steps,
                cfg.logical_global_batch_size_to_train_on,
                cfg.global_batch_size_to_train_on,
                cfg.micro_batch_size_to_train_on,
            ),
            (float(b), expected_steps, b * 20 * k, b * 16 * expected_steps, b * 16),
        )
    # Same plan as `constant_padded` with the bound set to B by hand.
    padded = self._elastic_config(
        "elastic_global_batch_size_mode=constant_padded", "per_device_batch_size=5", "elastic_max_per_device_batch_size=5"
    )
    grad_accum = self._elastic_config(*keep, "per_device_batch_size=5")
    self.assertEqual(
        (padded.per_device_batch_size, padded.gradient_accumulation_steps, padded.global_batch_size_to_load),
        (grad_accum.per_device_batch_size, grad_accum.gradient_accumulation_steps, grad_accum.global_batch_size_to_load),
    )
    # Pipeline alignment (step 2 on 16 live devices) never changes B; K grows instead.
    cfg = self._elastic_config(
        *keep,
        "per_device_batch_size=4",
        "ici_pipeline_parallelism=4",
        "pipeline_delay_activation_forwarding=true",
        "base_num_decoder_layers=8",
        "eval_interval=5",
    )
    self.assertEqual(
        (cfg.per_device_batch_size, cfg.eval_per_device_batch_size, cfg.gradient_accumulation_steps), (4.0, 4.0, 2)
    )
    # With every slice live (or none yet) nothing changes.
    for live in (20, 0):
      cfg = self._elastic_config(*keep, "per_device_batch_size=5", num_live_devices=live)
      self.assertEqual((cfg.per_device_batch_size, cfg.gradient_accumulation_steps), (5.0, 1))
    # An explicit bound is rejected: it is implied by the mode.
    for bound in (5, 8):
      with self.subTest(bound=bound):
        with self.assertRaisesRegex(
            (ValueError, pydantic.ValidationError),
            "`elastic_global_batch_size_mode='constant_grad_accum'`.*`elastic_max_per_device_batch_size` is implied"
            " and must stay -1",
        ):
          self._elastic_config(*keep, "per_device_batch_size=5", f"elastic_max_per_device_batch_size={bound}")
    # The steps may change on a resize, so Tunix gradient accumulation and FP8 are rejected even with every device live.
    with self.assertRaisesRegex(
        (ValueError, pydantic.ValidationError), "constant_grad_accum.*may change `gradient_accumulation_steps`"
    ):
      self._elastic_config(*keep, "per_device_batch_size=5", "use_tunix_gradient_accumulation=true", num_live_devices=20)
    with self.assertRaisesRegex(
        (ValueError, pydantic.ValidationError), "may change `gradient_accumulation_steps`.*FP8 quantization"
    ):
      self._elastic_config(*keep, "per_device_batch_size=5", "quantization=fp8", num_live_devices=20)
    # The shared constant-mode restrictions apply with the mode's own name in the message.
    with self.assertRaisesRegex(
        (ValueError, pydantic.ValidationError),
        "`elastic_global_batch_size_mode='constant_grad_accum'` requires an integer `per_device_batch_size >= 1`",
    ):
      self._elastic_config(*keep, "per_device_batch_size=0.5")

  def test_elastic_simulate_job_devices_plans_without_pathways(self):
    """`elastic_simulate_job_devices` sizes the logical batch for a pretended job on the present devices."""
    argv = ["", _BASE_CONFIG_PATH, "run_name=test", "enable_checkpointing=false"]
    devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(4)]
    with unittest.mock.patch.object(types.jax, "devices", return_value=devices, autospec=True):
      cfg = pyconfig.initialize(
          argv
          + [
              "elastic_global_batch_size_mode=constant_padded",
              "elastic_simulate_job_devices=6",
              "per_device_batch_size=3",
              "elastic_max_per_device_batch_size=3",
          ]
      )
      self.assertEqual(
          (
              cfg.elastic_enabled,
              cfg.logical_global_batch_size_to_train_on,
              cfg.per_device_batch_size,
              cfg.gradient_accumulation_steps,
              cfg.global_batch_size_to_train_on,
          ),
          (False, 18, 3.0, 2, 24),
      )
      legacy = pyconfig.initialize(
          argv
          + [
              "elastic_global_batch_size_mode=constant_padded",
              "elastic_simulate_job_devices=6",
              "per_device_batch_size=3",
          ]
      )
      self.assertEqual((legacy.per_device_batch_size, legacy.global_batch_size_to_train_on), (5.0, 20))
      # `constant_grad_accum` plans the same simulated resize without a bound: B stays 3, K grows to 2.
      grad_accum = pyconfig.initialize(
          argv
          + [
              "elastic_global_batch_size_mode=constant_grad_accum",
              "elastic_simulate_job_devices=6",
              "per_device_batch_size=3",
          ]
      )
      self.assertEqual(
          (
              grad_accum.elastic_enabled,
              grad_accum.logical_global_batch_size_to_train_on,
              grad_accum.per_device_batch_size,
              grad_accum.gradient_accumulation_steps,
              grad_accum.global_batch_size_to_train_on,
          ),
          (False, 18, 3.0, 2, 24),
      )
      with self.assertRaisesRegex(
          (ValueError, pydantic.ValidationError), "`elastic_max_per_device_batch_size` is implied"
      ):
        pyconfig.initialize(
            argv
            + [
                "elastic_global_batch_size_mode=constant_grad_accum",
                "elastic_simulate_job_devices=6",
                "per_device_batch_size=3",
                "elastic_max_per_device_batch_size=3",
            ]
        )
      # The simulation also enables the constant_padded validation.
      with self.assertRaisesRegex((ValueError, pydantic.ValidationError), "not supported with MoE and `te_moe_block"):
        pyconfig.initialize(
            argv
            + [
                "elastic_global_batch_size_mode=constant_padded",
                "elastic_simulate_job_devices=6",
                "num_experts=4",
                "te_moe_block=true",
                "sparse_matmul=true",
            ]
        )
      # Negative values and a pretended job smaller than the present devices are rejected.
      with self.assertRaisesRegex((ValueError, pydantic.ValidationError), "`elastic_simulate_job_devices` must be >= 0"):
        pyconfig.initialize(argv + ["elastic_global_batch_size_mode=constant_padded", "elastic_simulate_job_devices=-1"])
      with self.assertRaisesRegex(
          (ValueError, pydantic.ValidationError), r"\(2\) must be >= the number of present devices \(4\)"
      ):
        pyconfig.initialize(argv + ["elastic_global_batch_size_mode=constant_padded", "elastic_simulate_job_devices=2"])


class Qwen3StackConfigValidationTest(absltest.TestCase):
  """Cross-field validators of the Qwen3-235B v7x training knobs."""

  _ERRORS = (ValueError, pydantic.ValidationError)

  def _initialize(self, *overrides):
    return pyconfig.initialize(["", _BASE_CONFIG_PATH, "run_name=test", "enable_checkpointing=false", *overrides])

  def test_sa_context_split_requires_custom_remat(self):
    for overrides in (["sa_context_split_device_heads=4"], ["sa_context_offload_fp8=true"]):
      with self.subTest(overrides=overrides):
        with self.assertRaisesRegex(self._ERRORS, "require remat_policy='custom'"):
          self._initialize("remat_policy=full", *overrides)

  def test_sa_context_split_registers_context_tensors(self):
    config = self._initialize("remat_policy=custom", "sa_context_split_device_heads=4", "sa_context_offload_fp8=true")
    self.assertIn("context_device", config.tensors_on_device)
    self.assertIn("context_offload", config.tensors_to_offload)
    # Without the context split, the custom policy keeps its plain tensor lists.
    config = self._initialize("remat_policy=custom")
    self.assertNotIn("context_device", config.tensors_on_device)
    self.assertNotIn("context_offload", config.tensors_to_offload)

  def test_sa_num_stacked_q_heads_validation(self):
    with self.assertRaisesRegex(self._ERRORS, "sa_num_stacked_q_heads must be >= 1"):
      self._initialize("sa_num_stacked_q_heads=0")
    # 16 query heads over 4 KV heads: a GQA group of 4 queries per KV head.
    gqa = ["base_num_query_heads=16", "base_num_kv_heads=4"]
    with self.assertRaisesRegex(self._ERRORS, "must divide"):
      self._initialize(*gqa, "sa_num_stacked_q_heads=3")
    self.assertEqual(self._initialize(*gqa, "sa_num_stacked_q_heads=2").sa_num_stacked_q_heads, 2)

  def test_qwix_disable_channelwise_axes_requirements(self):
    with self.assertRaisesRegex(self._ERRORS, "requires quantization='fp8_full' and use_qwix_quantization=True"):
      self._initialize("qwix_disable_channelwise_axes=true")
    fp8_full = ["quantization=fp8_full", "use_qwix_quantization=true"]
    with self.assertRaisesRegex(self._ERRORS, "requires fixed weight_quantization_calibration_method"):
      self._initialize(*fp8_full, "weight_quantization_calibration_method=absmax", "qwix_disable_channelwise_axes=true")
    config = self._initialize(
        *fp8_full, "weight_quantization_calibration_method=fixed,-224,224", "qwix_disable_channelwise_axes=true"
    )
    self.assertTrue(config.qwix_disable_channelwise_axes)

  def test_moe_fused_gmm3d_wgrad_schedule_mode_bounds(self):
    for mode in (-1, 18):
      with self.subTest(mode=mode):
        with self.assertRaises(pydantic.ValidationError):
          self._initialize(f"moe_fused_gmm3d_wgrad_schedule_mode={mode}")
    self.assertEqual(self._initialize("moe_fused_gmm3d_wgrad_schedule_mode=17").moe_fused_gmm3d_wgrad_schedule_mode, 17)

  def test_moe_tc_routing_offload_free_prerequisites(self):
    with self.assertRaisesRegex(self._ERRORS, "requires moe_packed_routing_sort=True"):
      self._initialize("moe_tc_routing_offload_free=true")
    config = self._initialize("moe_packed_routing_sort=true", "moe_tc_routing_offload_free=true")
    self.assertTrue(config.moe_tc_routing_offload_free)
    # The ring-of-experts ragged sort needs expert parallelism > 1, so check that rule on the validator directly.
    ring_config = unittest.mock.Mock(
        moe_tc_routing_offload_free=True, moe_packed_routing_sort=True, use_ring_of_experts=True, use_ragged_sort=True
    )
    with self.assertRaisesRegex(ValueError, "does not support use_ring_of_experts=True"):
      types.MaxTextConfig.validate_moe_tc_routing_offload_free(ring_config)

  def test_moe_use_fused_gmm3d_prerequisites(self):
    # A fully-MoE model: base_moe_mlp_dim must match base_mlp_dim (7168 in base.yml).
    moe = ["num_experts=8", "num_experts_per_tok=2", "base_moe_mlp_dim=7168"]
    with self.assertRaisesRegex(self._ERRORS, r"moe_use_fused_gmm3d=True requires: .*use_tokamax_gmm=True"):
      self._initialize(*moe, "moe_use_fused_gmm3d=true")
    config = self._initialize(
        *moe,
        "sparse_matmul=true",
        "megablox=true",
        "use_tokamax_gmm=true",
        "use_gmm_v2=true",
        "moe_flat_fsdp_weights=true",
        "capacity_factor=-1",
        "moe_use_fused_gmm3d=true",
    )
    self.assertTrue(config.moe_use_fused_gmm3d)
    # The fused 3D kernel takes flattened 2D `wi`, which per-channel fake quantization cannot handle.
    for fake_quant in ("moe_fake_quant_dtype=fp4", "moe_fake_quant_dtype=fp8", "fp8_moe_fake_quant=true"):
      with self.subTest(fake_quant=fake_quant):
        with self.assertRaisesRegex(self._ERRORS, r"moe_use_fused_gmm3d=True requires: .*moe_fake_quant_dtype='bf16'"):
          self._initialize(
              *moe,
              "sparse_matmul=true",
              "megablox=true",
              "use_tokamax_gmm=true",
              "use_gmm_v2=true",
              "moe_flat_fsdp_weights=true",
              "capacity_factor=-1",
              "moe_use_fused_gmm3d=true",
              fake_quant,
          )

  def test_sa_diag_band_skip_prerequisites(self):
    with self.assertRaisesRegex(self._ERRORS, "sa_diag_band_skip requires use_tokamax_splash=True"):
      self._initialize("sa_diag_band_skip=true")
    splash = ["attention=flash", "use_tokamax_splash=true", "sa_qk_diag_skip=true", "sa_diag_band_skip=true"]
    with self.assertRaisesRegex(self._ERRORS, "only takes effect with dq_reduction_steps=1"):
      self._initialize(*splash, "dq_reduction_steps=0")
    self.assertTrue(self._initialize(*splash, "dq_reduction_steps=1").sa_diag_band_skip)

  def test_sa_ignore_segment_ids_accepts_single_segment_synthetic_data(self):
    base = ["attention=flash", "dataset_type=synthetic", "sa_ignore_segment_ids=true"]
    self.assertTrue(self._initialize(*base, "packing=true", "max_segments_per_seq=1").sa_ignore_segment_ids)
    with self.assertRaisesRegex(self._ERRORS, "sa_ignore_segment_ids requires"):
      self._initialize(*base, "packing=true", "max_segments_per_seq=2")

  def test_rl_config_sa_context_split_requires_custom_remat(self):
    # Tiny-model overrides that let RLConfig validate quickly on CPU.
    overrides = {
        "enable_checkpointing": False,
        "base_num_decoder_layers": 1,
        "attention": "dot_product",
        "max_target_length": 8,
        "base_emb_dim": 128,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "base_mlp_dim": 256,
        "max_prefill_predict_length": 4,
        "model_name": "llama3.1-8b",
        "override_model_config": True,
        "weight_dtype": "bfloat16",
        "tokenizer_path": "meta-llama/Llama-3.1-8B",
    }

    def rl_config(*cli_args):
      return pyconfig.initialize_pydantic(
          [sys.argv[0], get_test_config_path("post_train/rl.yml"), *cli_args],
          config_class=types.RLConfig,
          run_name="rl_sa_context_split_test",
          **overrides,
      )

    with self.assertRaisesRegex(self._ERRORS, "require remat_policy='custom'"):
      rl_config("remat_policy=full", "sa_context_split_device_heads=2")
    config = rl_config("remat_policy=custom", "sa_context_split_device_heads=2")
    self.assertIn("context_device", config.tensors_on_device)
    self.assertIn("context_offload", config.tensors_to_offload)

    config_qkv_dev = rl_config("remat_policy=custom", "ulysses_qkv=device")
    self.assertIn("ulysses_qkv", config_qkv_dev.tensors_on_device)
    self.assertNotIn("ulysses_qkv", config_qkv_dev.tensors_to_offload)

    config_qkv_off = rl_config("remat_policy=custom", "ulysses_qkv=offload")
    self.assertNotIn("ulysses_qkv", config_qkv_off.tensors_on_device)
    self.assertIn("ulysses_qkv", config_qkv_off.tensors_to_offload)

    self.assertEqual(rl_config().ulysses_pin_row_major_layout, "auto")
    for mode in ("auto", "always", "never"):
      self.assertEqual(rl_config(f"ulysses_pin_row_major_layout={mode}").ulysses_pin_row_major_layout, mode)
    with self.assertRaises(pydantic.ValidationError):
      rl_config("ulysses_pin_row_major_layout=invalid")


class MMapDatasetConfigTest(absltest.TestCase):
  """Tests for mmap-specific configuration defaults and accepted values."""

  def test_default_is_25_preserving_prior_behavior(self):
    config = types.MMapDataset()
    self.assertEqual(config.packing_max_segments_per_sample, 25)

  def test_custom_value_is_accepted(self):
    config = types.MMapDataset(packing_max_segments_per_sample=64)
    self.assertEqual(config.packing_max_segments_per_sample, 64)

  def test_zero_disables_merging_round_trip(self):
    config = types.MMapDataset(packing_max_segments_per_sample=0)
    self.assertEqual(config.packing_max_segments_per_sample, 0)


class GrainReadOptionsConfigTest(absltest.TestCase):
  """Tests pyconfig validation for Grain ReadOptions."""

  def _initialize(self, *overrides):
    return pyconfig.initialize(
        ["", _BASE_CONFIG_PATH, "run_name=test", "enable_checkpointing=false", "dataset_type=grain", *overrides]
    )

  def test_read_options_bounds(self):
    cfg = self._initialize(
        "grain_train_files=/tmp/train*",
        "grain_num_threads=0",
        "grain_prefetch_buffer_size=0",
        "grain_num_threads_eval=0",
        "grain_prefetch_buffer_size_eval=0",
    )
    self.assertEqual((cfg.grain_num_threads, cfg.grain_prefetch_buffer_size), (0, 0))
    with self.assertRaises(pydantic.ValidationError):
      self._initialize("grain_train_files=/tmp/train*", "grain_num_threads=-1")
    for file_type in ("parquet", "tfrecord"):
      with self.assertRaisesRegex((ValueError, pydantic.ValidationError), "grain_num_threads.*must be > 0"):
        self._initialize(f"grain_file_type={file_type}", "grain_train_files=/tmp/train*", "grain_num_threads=0")


class OLoraUpProjShardingTest(absltest.TestCase):
  """Ensures DeepSeek-V4/V4.1 `o_a_proj` (`o_lora_up_proj`) is sharded across base and custom rule sets."""

  @staticmethod
  def _rules_for(rules, logical_axis):
    return [
        (mesh_axes,) if isinstance(mesh_axes, str) else tuple(mesh_axes)
        for name, mesh_axes in rules
        if name == logical_axis
    ]

  def test_o_lora_up_proj_matches_kv_lora_in_default_and_custom_rules(self):
    default_kv_rules = self._rules_for(types.DEFAULT_LOGICAL_AXIS_RULES, "kv_lora")
    self.assertNotEmpty(default_kv_rules)
    self.assertEqual(
        self._rules_for(types.DEFAULT_LOGICAL_AXIS_RULES, "o_lora_up_proj"),
        default_kv_rules,
    )
    base_cfg = pyconfig.initialize(["", _BASE_CONFIG_PATH, "run_name=test", "enable_checkpointing=false"])
    base_kv_rules = self._rules_for(base_cfg.logical_axis_rules, "kv_lora")
    self.assertNotEmpty(base_kv_rules)
    self.assertEqual(
        self._rules_for(base_cfg.logical_axis_rules, "o_lora_up_proj"),
        base_kv_rules,
    )

    custom_dir = os.path.join(maxtext_globals.MAXTEXT_CONFIGS_DIR, "custom_mesh_and_rule")
    yaml_files = [os.path.join(custom_dir, f) for f in sorted(os.listdir(custom_dir)) if f.endswith(".yml")]
    yaml_files.append(os.path.join(maxtext_globals.MAXTEXT_CONFIGS_DIR, "post_train", "rl.yml"))
    yaml_files.append(os.path.join(maxtext_globals.MAXTEXT_CONFIGS_DIR, "inference", "vllm.yml"))
    self.assertNotEmpty(yaml_files)
    for path in yaml_files:
      with self.subTest(config=os.path.basename(path)):
        with open(path, "r", encoding="utf-8") as f:
          data = yaml.safe_load(f)
        rules = data.get("logical_axis_rules", [])
        kv_rules = self._rules_for(rules, "kv_lora")
        self.assertNotEmpty(kv_rules)
        self.assertEqual(self._rules_for(rules, "o_lora_up_proj"), kv_rules)

  def test_deepseek4_o_a_proj_sharded_on_fsdp_for_default_and_ep_as_dp(self):
    mock_devices = [unittest.mock.MagicMock(slice_index=0) for _ in range(8)]
    for model_name in ("deepseek4-284b", "deepseek4-1600b", "deepseek4.1-flash", "deepseek4.1-flash-mini"):
      for custom_rule in ("", "ep-as-dp"):
        with self.subTest(model_name=model_name, custom_rule=custom_rule):
          argv = [
              "",
              _BASE_CONFIG_PATH,
              "run_name=test",
              f"model_name={model_name}",
              "ici_fsdp_parallelism=-1",
              "ici_expert_parallelism=1",
              "enable_checkpointing=false",
              "skip_jax_distributed_system=true",
          ]
          if custom_rule:
            argv.append(f"custom_mesh_and_rule={custom_rule}")
          with unittest.mock.patch("jax.devices", return_value=mock_devices):
            cfg = pyconfig.initialize(argv)
          axis_sizes = tuple(8 if ax == "fsdp" else 1 for ax in cfg.mesh_axes)
          abstract_mesh = jax.sharding.AbstractMesh(axis_sizes, tuple(cfg.mesh_axes))
          o_a_spec = sharding.logical_to_mesh_axes(
              ("o_groups", "q_heads", "o_lora_up_proj"), abstract_mesh, rules=cfg.logical_axis_rules
          )
          self.assertEqual(tuple(o_a_spec), (None, None, "fsdp"))
          o_b_spec = sharding.logical_to_mesh_axes(
              ("o_lora_up_proj", "embed_attn"), abstract_mesh, rules=cfg.logical_axis_rules
          )
          expected_o_b = (None, "fsdp") if custom_rule == "ep-as-dp" else ("fsdp", None)
          self.assertEqual(tuple(o_b_spec), expected_o_b)

  def test_o_b_proj_preserves_multi_axis_sharding_under_custom_rules(self):
    custom_dir = os.path.join(maxtext_globals.MAXTEXT_CONFIGS_DIR, "custom_mesh_and_rule")
    cases = [
        (
            "ep-as-dp",
            {"fsdp": 2, "fsdp_transpose": 4, "expert": 2},
            (None, None, "fsdp"),
            (None, ("fsdp", "fsdp_transpose")),
        ),
        ("ep-as-dp", {"fsdp": 1, "fsdp_transpose": 4, "expert": 2}, (None, None, None), (None, "fsdp_transpose")),
        ("ep-as-cp", {"fsdp": 2, "expert": 4}, (None, None, "fsdp"), (None, ("fsdp", "expert"))),
        ("ep-as-cp", {"fsdp": 1, "expert": 4}, (None, None, None), (None, "expert")),
        (
            "shard-exp-on-fsdp",
            {"fsdp": 2, "fsdp_transpose": 1, "context": 2, "expert": 2},
            (None, None, ("fsdp", "expert")),
            (None, ("fsdp", "context", "expert")),
        ),
        (
            "pipeline-large-moe",
            {"fsdp": 2, "tensor": 2, "expert": 4},
            (None, "tensor", "fsdp"),
            (None, ("fsdp", "expert")),
        ),
    ]
    for rule_name, active_axes, expected_o_a, expected_o_b in cases:
      with self.subTest(rule_name=rule_name, active_axes=active_axes):
        with open(os.path.join(custom_dir, f"{rule_name}.yml"), "r", encoding="utf-8") as f:
          data = yaml.safe_load(f)
        mesh_axes = tuple(data["mesh_axes"])
        axis_sizes = tuple(active_axes.get(ax, 1) for ax in mesh_axes)
        abstract_mesh = jax.sharding.AbstractMesh(axis_sizes, mesh_axes)
        rules = data["logical_axis_rules"]
        o_a_spec = sharding.logical_to_mesh_axes(("o_groups", "q_heads", "o_lora_up_proj"), abstract_mesh, rules=rules)
        o_b_spec = sharding.logical_to_mesh_axes(("o_lora_up_proj", "embed_attn"), abstract_mesh, rules=rules)
        self.assertEqual(tuple(o_a_spec), expected_o_a)
        self.assertEqual(tuple(o_b_spec), expected_o_b)

  def test_cp_as_ep_dualcore_custom_mesh_and_rule(self):
    """Tests that `custom_mesh_and_rule=cp-as-ep-dualcore` loads with `fsdp` innermost."""
    cfg = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "run_name=test_cp_as_ep_dualcore",
            "skip_jax_distributed_system=True",
            "custom_mesh_and_rule=cp-as-ep-dualcore",
            "ici_fsdp_parallelism=-1",
            "ici_context_parallelism=1",
            "ici_expert_parallelism=1",
        ]
    )
    self.assertEqual(list(cfg.mesh_axes), ["data", "stage", "context", "expert", "fsdp"])
    rules_map = dict(cfg.logical_axis_rules)
    self.assertEqual(list(rules_map["engram_vocab"]), ["context", "expert", "fsdp"])


class DilocoConfigValidationTest(parameterized.TestCase):
  """Config validation tests for DiLoCo sync schedule."""

  @parameterized.named_parameters(
      ("zero", 0),
      ("negative", -4),
  )
  def test_config_rejects_non_positive_sync_period(self, sync_period):
    with self.assertRaises(pydantic.ValidationError):
      pyconfig.initialize_pydantic(
          [
              "",
              get_test_config_path(),
              "enable_diloco=true",
              f"diloco_sync_period={sync_period}",
          ]
      )

  @parameterized.named_parameters(
      ("equals_effective_period", 10, 4, 8),
      ("exceeds_effective_period", 6, 3, 7),
  )
  def test_config_rejects_delay_at_or_above_effective_period(self, sync_period, num_fragments, delay_v):
    with self.assertRaisesRegex(ValueError, "num_communication_overlapping_steps"):
      pyconfig.initialize_pydantic(
          [
              "",
              get_test_config_path(),
              "enable_diloco=true",
              "enable_streaming_diloco=true",
              f"num_diloco_fragments={num_fragments}",
              "base_num_decoder_layers=6",
              f"diloco_sync_period={sync_period}",
              f"num_communication_overlapping_steps={delay_v}",
          ]
      )

  def test_config_allows_delay_just_below_effective_period(self):
    # diloco_sync_period=10 with 4 fragments rounds to steps_between_syncs=2 -> effective period 8.
    config = pyconfig.initialize_pydantic(
        [
            "",
            get_test_config_path(),
            "enable_diloco=true",
            "enable_streaming_diloco=true",
            "num_diloco_fragments=4",
            "base_num_decoder_layers=6",
            "diloco_sync_period=10",
            "num_communication_overlapping_steps=7",
        ]
    )
    self.assertEqual(config.num_communication_overlapping_steps, 7)


class DeepSeek4PackingGuardTest(absltest.TestCase):
  """Tests that DeepSeek-V4 rejects packed sequences on the XLA path."""

  def test_deepseek4_defaults_to_unpacked_and_rejects_packing(self):
    for model_name in ("deepseek4-tiny", "deepseek4-284b", "deepseek4-1600b"):
      cfg = pyconfig.initialize(
          ["", get_test_config_path(), "run_name=ds4_unpacked", f"model_name={model_name}"],
      )
      self.assertFalse(cfg.packing)
    with self.assertRaisesRegex(ValueError, "deepseek4 does not support packed sequences yet: set packing=False"):
      pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "run_name=ds4_packed",
              "model_name=deepseek4-tiny",
              "packing=true",
              "override_model_config=true",
          ],
      )
    gpu_packed_args = [
        "",
        get_test_config_path(),
        "run_name=ds4_packed_te",
        "model_name=deepseek4-284b",
        "hardware=gpu",
        "indexer_sparse_training=true",
        "packing=true",
        "override_model_config=true",
    ]
    with self.assertRaisesRegex(ValueError, "deepseek4 does not support packed sequences yet: set packing=False"):
      pyconfig.initialize(gpu_packed_args + ["use_te_dsa=false"])
    cfg_te = pyconfig.initialize(gpu_packed_args + ["use_te_dsa=true"])
    self.assertTrue(cfg_te.packing)

  def test_deepseek4_rejects_prepacked_grain_mmap_and_rl_packing(self):
    for file_type in ("mmap", "mmap_npy"):
      with self.assertRaisesRegex(
          ValueError, "deepseek4 does not support packed sequences yet: set reset_attention_mask=False"
      ):
        pyconfig.initialize(
            [
                "",
                get_test_config_path(),
                "run_name=ds4_mmap_xla",
                "model_name=deepseek4-tiny",
                "dataset_type=grain",
                f"grain_file_type={file_type}",
                "grain_train_files=/x/*",
            ],
        )
      cfg_mmap_unpacked = pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              f"run_name=ds4_{file_type}_no_reset",
              "model_name=deepseek4-tiny",
              "dataset_type=grain",
              f"grain_file_type={file_type}",
              "grain_train_files=/x/*",
              "reset_attention_mask=false",
          ],
      )
      self.assertFalse(cfg_mmap_unpacked.reset_attention_mask)
    with self.assertRaisesRegex(ValueError, "requires packing=True"):
      pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "run_name=ds4_mmap_te_unpacked",
              "model_name=deepseek4-284b",
              "hardware=gpu",
              "use_te_dsa=true",
              "indexer_sparse_training=true",
              "dataset_type=grain",
              "grain_file_type=mmap",
              "grain_train_files=/x/*",
          ],
      )
    with self.assertRaisesRegex(ValueError, "NVIDIA GPU"):
      pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "run_name=ds4_mmap_te_cpu",
              "model_name=deepseek4-tiny",
              "hardware=cpu",
              "use_te_dsa=true",
              "dataset_type=grain",
              "grain_file_type=mmap",
              "grain_train_files=/x/*",
          ],
      )
    with self.assertRaisesRegex(ValueError, "deepseek4 does not support packed sequences yet: set packing=False"):
      types.RLConfig(
          run_name="ds4_rl_packed",
          decoder_block=types.DecoderBlockType.DEEPSEEK4,
          attention="dot_product",
          packing=True,
      )
    with self.assertRaisesRegex(
        ValueError, "deepseek4 does not support packed sequences yet: set max_seq_tokens_per_device=0"
    ):
      types.RLConfig(
          run_name="ds4_rl_tokens",
          decoder_block=types.DecoderBlockType.DEEPSEEK4,
          attention="dot_product",
          packing=False,
          max_seq_tokens_per_device=2048,
      )
    rl_gpu_te_kwargs = {
        "decoder_block": types.DecoderBlockType.DEEPSEEK4,
        "attention": "dot_product",
        "hardware": "gpu",
        "use_te_dsa": True,
        "base_num_query_heads": 64,
        "base_num_kv_heads": 1,
        "head_dim": 512,
        "sliding_window_size": 128,
        "max_seq_tokens_per_device": 2048,
    }
    with self.assertRaisesRegex(ValueError, "requires packing=True"):
      types.RLConfig(run_name="ds4_rl_te_gpu_unpacked", packing=False, **rl_gpu_te_kwargs)
    cfg_rl_te = types.RLConfig(run_name="ds4_rl_te_gpu_packed", packing=True, **rl_gpu_te_kwargs)
    self.assertTrue(cfg_rl_te.packing)
    with self.assertRaisesRegex(ValueError, "NVIDIA GPU"):
      types.RLConfig(
          run_name="ds4_rl_te_cpu",
          decoder_block=types.DecoderBlockType.DEEPSEEK4,
          attention="dot_product",
          hardware="cpu",
          use_te_dsa=True,
          packing=False,
          max_seq_tokens_per_device=2048,
      )
    with self.assertRaisesRegex(ValueError, "te_dsa_sparse_kl=True"):
      types.RLConfig(
          run_name="ds4_rl_sparse_kl",
          decoder_block=types.DecoderBlockType.DEEPSEEK4,
          attention="dot_product",
          packing=False,
          te_dsa_sparse_kl=True,
      )

  def test_deepseek4_rejects_c4_mlperf_without_te_dsa_packing(self):
    base = ["", get_test_config_path(), "run_name=ds4_c4", "model_name=deepseek4-tiny", "dataset_type=c4_mlperf"]
    for extra in (
        ["use_stream_chunking=false"],
        ["use_stream_chunking=true"],
        ["tokenize_train_data=false"],
    ):
      with self.subTest(extra=extra):
        with self.assertRaisesRegex(
            ValueError, "deepseek4 does not support packed sequences yet: set dataset_type='tfds'"
        ):
          pyconfig.initialize(base + extra)
    gpu_c4_args = [
        "",
        get_test_config_path(),
        "run_name=ds4_c4_te",
        "model_name=deepseek4-284b",
        "hardware=gpu",
        "use_te_dsa=true",
        "indexer_sparse_training=true",
        "dataset_type=c4_mlperf",
    ]
    with self.assertRaisesRegex(ValueError, "requires packing=True"):
      pyconfig.initialize(gpu_c4_args + ["use_stream_chunking=true"])
    cfg_te = pyconfig.initialize(gpu_c4_args + ["packing=true", "override_model_config=true"])
    self.assertTrue(cfg_te.packing)


class M3CompoundFsdpEpConfigTest(absltest.TestCase):
  """Tests M3 `compound_fsdp_ep` validation."""

  def test_compound_fsdp_ep_requires_use_m3_model(self):
    cfg = pyconfig.initialize(
        [
            "",
            _BASE_CONFIG_PATH,
            "run_name=test",
            "use_m3_model=true",
            "compound_fsdp_ep=true",
            "dataset_type=synthetic",
        ]
    )
    self.assertTrue(cfg.compound_fsdp_ep)
    with self.assertRaisesRegex(pydantic.ValidationError, "compound_fsdp_ep requires use_m3_model=True"):
      pyconfig.initialize(
          [
              "",
              _BASE_CONFIG_PATH,
              "run_name=test",
              "use_m3_model=false",
              "compound_fsdp_ep=true",
              "dataset_type=synthetic",
          ]
      )


class M3QsaConfigTest(absltest.TestCase):
  """Tests M3 Qwen3.8 `qsa_attention_kernel='pallas'` and `sa_ignore_segment_ids` validation."""

  def test_m3_sa_ignore_segment_ids_and_qsa_pallas_validation(self):
    cfg = pyconfig.initialize(
        [
            "",
            _BASE_CONFIG_PATH,
            "run_name=test",
            "model_name=qwen3.8-flash-next",
            "override_model_config=true",
            "use_m3_model=true",
            "dataset_type=synthetic",
            "packing=false",
            "qsa_attention_kernel=pallas",
            "qsa_pallas_bkv=2048",
            "qsa_pallas_bkv_dkv=2048",
            "sa_ignore_segment_ids=true",
        ]
    )
    self.assertEqual(cfg.qsa_attention_kernel, "pallas")
    self.assertEqual(cfg.qsa_pallas_bkv, 2048)
    self.assertTrue(cfg.sa_ignore_segment_ids)

    with self.assertRaisesRegex(pydantic.ValidationError, r"qsa_attention_kernel in \('flash', 'pallas'\)"):
      pyconfig.initialize(
          [
              "",
              _BASE_CONFIG_PATH,
              "run_name=test",
              "model_name=qwen3.8-flash-next",
              "override_model_config=true",
              "use_m3_model=true",
              "dataset_type=synthetic",
              "packing=false",
              "qsa_attention_kernel=dense",
              "sa_ignore_segment_ids=true",
          ]
      )


if __name__ == "__main__":
  absltest.main()
