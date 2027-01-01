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

"""Unit tests for opt-in DP-SFT configuration guards and per-example loss primitives."""

import importlib.util
import os
import sys
from unittest import mock

if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip()

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.configs import types
from maxtext.trainers.post_train.sft import dp_sft
from maxtext.trainers.pre_train import train as pre_train
from maxtext.utils import lora_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import train_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
import pytest

pytestmark = [pytest.mark.post_training]

_HAS_DP_DEPS = (
    importlib.util.find_spec("jax_privacy") is not None and importlib.util.find_spec("dp_accounting") is not None
)

_TINY_MODEL_OVERRIDES = {
    "run_name": "dp_sft_unit_test",
    "enable_checkpointing": False,
    "base_num_decoder_layers": 1,
    "base_emb_dim": 32,
    "base_mlp_dim": 64,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 2,
    "head_dim": 16,
    "vocab_size": 64,
    "max_target_length": 8,
    "max_prefill_predict_length": 4,
    "attention": "dot_product",
    "dtype": "float32",
    "weight_dtype": "float32",
    "scan_layers": False,
    "per_device_batch_size": 1.0,
    "skip_jax_distributed_system": True,
}


def _init_config(config_rel_path: str, **overrides) -> pyconfig.HyperParameters:
  """Initializes a tiny MaxText config for DP-SFT unit tests."""
  merged = {
      **_TINY_MODEL_OVERRIDES,
      "hardware": "cpu" if jax.default_backend() == "cpu" else jax.default_backend(),
      **overrides,
  }
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path(config_rel_path)],
      **merged,
  )


def _make_dp_batch(
    config: pyconfig.HyperParameters,
    active_counts: tuple[int, int, int, int],
    data_sharding: NamedSharding,
) -> dict[str, jax.Array]:
  """Builds a synthetic sharded batch with fixed example 0 and custom active token counts."""
  rng = np.random.default_rng(42)
  bsz, seq_len = len(active_counts), config.max_target_length
  tokens = rng.integers(1, config.vocab_size, size=(bsz, seq_len), dtype=np.int32)
  targets = rng.integers(1, config.vocab_size, size=(bsz, seq_len), dtype=np.int32)
  positions = np.broadcast_to(np.arange(seq_len, dtype=np.int32), (bsz, seq_len)).copy()
  seg = np.zeros((bsz, seq_len), dtype=np.int32)
  loss_mask = np.zeros((bsz, seq_len), dtype=np.int32)
  for i, count in enumerate(active_counts):
    if count > 0:
      seg[i, :count] = 1
      loss_mask[i, :count] = 1
  # Keep example 0 strictly identical across batches.
  tokens[0] = np.array([3, 7, 11, 15, 19, 23, 0, 0], dtype=np.int32)
  targets[0] = np.array([5, 9, 13, 17, 21, 25, 0, 0], dtype=np.int32)
  raw = {
      "inputs": tokens,
      "inputs_position": positions,
      "inputs_segmentation": seg,
      "targets": targets,
      "targets_segmentation": seg,
      "targets_loss_mask": loss_mask,
  }
  return jax.tree.map(lambda a: jax.device_put(a, data_sharding), raw)


class DpSftConfigTest(parameterized.TestCase):
  """Tests for sft_dp.yml, sft.yml backward compatibility, and fail-closed DP guards."""

  def test_sft_yaml_backward_compatibility(self):
    cfg = _init_config("post_train/sft.yml")
    self.assertTrue(cfg.use_sft)
    self.assertFalse(cfg.use_dp_sft)
    self.assertTrue(cfg.packing)
    self.assertEqual(cfg.dp_loss_normalization, "per_example_tokens")
    self.assertFalse(cfg.lora.enable_lora)

  def test_sft_dp_yaml_loads_and_fails_closed_in_pretrain_validator(self):
    cfg = _init_config("post_train/sft_dp.yml")
    self.assertTrue(cfg.use_sft)
    self.assertTrue(cfg.use_dp_sft)
    self.assertFalse(cfg.packing)
    self.assertFalse(cfg.use_tunix_gradient_accumulation)
    self.assertTrue(cfg.sft_train_on_completion_only)
    self.assertEqual(cfg.attention, "dot_product")
    self.assertEqual(cfg.dp_loss_normalization, "per_example_tokens")
    self.assertTrue(cfg.lora.enable_lora)
    self.assertEqual(cfg.lora.lora_rank, 8)
    self.assertEqual(cfg.lora.lora_alpha, 16.0)

    with self.assertRaisesRegex(ValueError, "use_dp_sft=True is not supported"):
      train_utils.validate_train_config(cfg)

    pydantic_cfg = pyconfig.initialize_pydantic(
        [sys.argv[0], get_test_config_path("post_train/sft_dp.yml")],
        **{
            **_TINY_MODEL_OVERRIDES,
            "hardware": "cpu" if jax.default_backend() == "cpu" else jax.default_backend(),
        },
    )
    self.assertIsInstance(pydantic_cfg, types.MaxTextConfig)
    self.assertTrue(pydantic_cfg.use_dp_sft)

  def test_raw_sft_dp_yaml_validates_without_overrides(self):
    base_path = get_test_config_path("base.yml")
    sft_path = get_test_config_path("post_train/sft.yml")
    sft_dp_path = get_test_config_path("post_train/sft_dp.yml")
    with open(base_path, "rt", encoding="utf-8") as f:
      base_yaml = pyconfig.yaml.safe_load(f)
    with open(sft_path, "rt", encoding="utf-8") as f:
      sft_yaml = pyconfig.yaml.safe_load(f)
    with open(sft_dp_path, "rt", encoding="utf-8") as f:
      sft_dp_yaml = pyconfig.yaml.safe_load(f)

    merged = dict(base_yaml)
    merged.update(sft_yaml)
    merged.update(sft_dp_yaml)
    merged.pop("base_config", None)
    if "num_epochs" in merged:
      merged["num_epoch"] = merged.pop("num_epochs")
    for k, v in list(merged.items()):
      if isinstance(v, str) and v.lower() == "none":
        merged[k] = None
    inst = types.MaxTextConfig(**merged)
    self.assertIsInstance(inst.model_dump(), dict)
    self.assertEqual(inst.attention, "dot_product")

    # Verify DP-SFT fields declared in base.yml match MaxTextConfig defaults.
    cfg_defaults = types.MaxTextConfig(run_name="dp_sft_parity_test")
    for key in ("use_dp_sft", "dp_loss_normalization"):
      self.assertIn(key, base_yaml)
      self.assertEqual(getattr(cfg_defaults, key), base_yaml[key])

  def test_validate_train_config_ignores_mock_use_dp_sft(self):
    mock_cfg = mock.Mock(
        use_dpo=False,
        run_name="mock_run",
        dataset_path="gs://bucket/data",
        base_output_directory="gs://bucket/out",
        steps=10,
        quantization="",
        gradient_accumulation_steps=1,
        packing=False,
        dataset_type="synthetic",
    )
    train_utils.validate_train_config(mock_cfg)

  @parameterized.named_parameters(
      ("missing_use_sft", {"use_sft": False}, "requires use_sft=True"),
      ("packing_enabled", {"packing": True}, "packing=True.*record-level DP"),
      (
          "tunix_grad_accum",
          {"use_tunix_gradient_accumulation": True},
          "use_tunix_gradient_accumulation=True is not supported",
      ),
      (
          "lora_disabled",
          {"lora": {"enable_lora": False, "lora_rank": 0, "lora_alpha": 0.0}},
          "requires LoRA enabled",
      ),
      (
          "lora_zero_rank",
          {"lora": {"enable_lora": True, "lora_rank": 0, "lora_alpha": 16.0}},
          "requires LoRA enabled",
      ),
      (
          "optimizer_host_offload",
          {"optimizer_memory_host_offload": True},
          "optimizer_memory_host_offload=True is not supported",
      ),
      (
          "block_diffusion_objective",
          {"training_objective": "block_diffusion"},
          "training_objective='block_diffusion' is not supported",
      ),
      (
          "diloco_enabled",
          {"enable_diloco": True},
          "enable_diloco=True is not supported",
      ),
      (
          "pipeline_parallelism",
          {"ici_pipeline_parallelism": 2},
          "Pipeline parallelism is not supported",
      ),
      (
          "vocab_tiling",
          {"num_vocab_tiling": 2},
          "num_vocab_tiling > 1 is not supported",
      ),
      (
          "dense_indexer_warmup",
          {
              "use_indexer": True,
              "indexer_loss_scaling_factor": 0.1,
              "indexer_sparse_training": False,
          },
          "Indexer auxiliary loss.*is not supported",
      ),
      (
          "sparse_indexer_loss",
          {
              "use_indexer": True,
              "indexer_loss_scaling_factor": 0.1,
              "indexer_sparse_training": True,
          },
          "Indexer auxiliary loss.*is not supported",
      ),
      (
          "enable_batch_split",
          {"enable_batch_split": True},
          "enable_batch_split=True and use_batch_split_schedule=True are not supported",
      ),
      (
          "use_batch_split_schedule",
          {"use_batch_split_schedule": True},
          "enable_batch_split=True and use_batch_split_schedule=True are not supported",
      ),
      (
          "moe_te_moe_block",
          {
              "num_experts": 2,
              "base_moe_mlp_dim": 64,
              "load_balance_loss_weight": 0.0,
              "capacity_factor": -1.0,
              "te_moe_block": True,
          },
          "te_moe_block=True is not supported",
      ),
      (
          "stateful_fp8_quantization",
          {"quantization": "fp8"},
          "Stateful delayed-scaling quantization=",
      ),
      (
          "stateful_nanoo_fp8_quantization",
          {"quantization": "nanoo_fp8"},
          "Stateful delayed-scaling quantization=",
      ),
      (
          "autoselected_attention",
          {"attention": "autoselected"},
          "attention='autoselected' is not supported when use_dp_sft=True; set attention='dot_product'",
      ),
      (
          "flash_attention",
          {"attention": "flash"},
          "attention='flash' is not supported when use_dp_sft=True; set attention='dot_product'",
      ),
      (
          "vllm_rpa_attention",
          {"attention": "vllm_rpa"},
          "attention='vllm_rpa' is not supported when use_dp_sft=True; set attention='dot_product'",
      ),
      (
          "explicit_shard_mode",
          {"shard_mode": "explicit"},
          "shard_mode='explicit' is not supported",
      ),
      (
          "fused_qkv",
          {"fused_qkv": True},
          "fused_qkv, use_fused_qkv_kernel, and use_fused_out_kernel are not supported",
      ),
      (
          "use_fused_qkv_kernel",
          {"use_fused_qkv_kernel": True},
          "fused_qkv, use_fused_qkv_kernel, and use_fused_out_kernel are not supported",
      ),
      (
          "use_fused_out_kernel",
          {"use_fused_out_kernel": True},
          "fused_qkv, use_fused_qkv_kernel, and use_fused_out_kernel are not supported",
      ),
      (
          "use_m3_model",
          {"use_m3_model": True},
          "use_m3_model=True is not supported",
      ),
      (
          "z_loss_enabled",
          {"z_loss_multiplier": 1e-4},
          "z_loss_multiplier != 0 and mtp_num_layers > 0",
      ),
      (
          "mtp_enabled",
          {"mtp_num_layers": 1},
          "z_loss_multiplier != 0 and mtp_num_layers > 0",
      ),
      (
          "multimodal_enabled",
          {"use_multimodal": True},
          "use_multimodal=True and use_audio=True",
      ),
      (
          "audio_enabled",
          {"use_audio": True},
          "use_multimodal=True and use_audio=True",
      ),
      (
          "moe_load_balance_loss",
          {
              "num_experts": 2,
              "base_moe_mlp_dim": 64,
              "load_balance_loss_weight": 0.02,
              "capacity_factor": -1.0,
          },
          "load_balance_loss_weight",
      ),
      (
          "moe_token_dropping",
          {
              "num_experts": 2,
              "base_moe_mlp_dim": 64,
              "load_balance_loss_weight": 0.0,
              "capacity_factor": 1.25,
          },
          "capacity_factor",
      ),
      (
          "moe_ragged_buffer_factor",
          {
              "num_experts": 2,
              "base_moe_mlp_dim": 64,
              "load_balance_loss_weight": 0.0,
              "capacity_factor": -1.0,
              "ragged_buffer_factor": 1.25,
          },
          "ragged_buffer_factor",
      ),
      (
          "moe_eval_ragged_buffer_factor",
          {
              "num_experts": 2,
              "base_moe_mlp_dim": 64,
              "load_balance_loss_weight": 0.0,
              "capacity_factor": -1.0,
              "eval_ragged_buffer_factor": 1.25,
          },
          "ragged_buffer_factor",
      ),
      (
          "moe_first_phase_ragged_buffer_factor",
          {
              "num_experts": 2,
              "base_moe_mlp_dim": 64,
              "load_balance_loss_weight": 0.0,
              "capacity_factor": -1.0,
              "first_phase_ragged_buffer_factor": 1.25,
          },
          "ragged_buffer_factor",
      ),
      (
          "moe_routed_bias_update",
          {
              "num_experts": 2,
              "base_moe_mlp_dim": 64,
              "load_balance_loss_weight": 0.0,
              "capacity_factor": -1.0,
              "routed_bias": True,
              "routed_bias_update_rate": 1e-3,
          },
          "routed_bias_update_rate",
      ),
      (
          "invalid_dp_loss_normalization",
          {"dp_loss_normalization": "batch_mean"},
          "dp_loss_normalization",
      ),
      (
          "dp_epsilon_nonpositive",
          {"dp_epsilon": 0.0},
          "dp_epsilon must be finite and > 0",
      ),
      (
          "dp_epsilon_nonfinite",
          {"dp_epsilon": float("inf")},
          "dp_epsilon must be finite and > 0",
      ),
      (
          "dp_delta_zero",
          {"dp_delta": 0.0},
          "dp_delta must lie in \\(0, 1\\)",
      ),
      (
          "dp_delta_one",
          {"dp_delta": 1.0},
          "dp_delta must lie in \\(0, 1\\)",
      ),
      (
          "dp_clip_norm_nonpositive",
          {"dp_clip_norm": 0.0},
          "dp_clip_norm must be finite and > 0",
      ),
      (
          "dp_num_bands_zero",
          {"dp_num_bands": 0},
          "dp_num_bands must be >= 1",
      ),
      (
          "dp_num_bands_exceeds_steps",
          {"steps": 4, "dp_num_bands": 5},
          "dp_num_bands \\(5\\) must be <= effective steps \\(4\\)",
      ),
      (
          "dp_expected_participations_nonpositive",
          {"dp_expected_participations": 0.0},
          "dp_expected_participations must be finite and > 0",
      ),
      (
          "dp_expected_participations_exceeds_max",
          {"steps": 8, "dp_num_bands": 4, "dp_expected_participations": 3.0},
          "dp_expected_participations \\(3\\.0\\) exceeds steps // dp_num_bands \\(2\\)",
      ),
      (
          "dp_microbatch_size_zero",
          {"dp_microbatch_size": 0},
          "dp_microbatch_size must be >= 1 or None",
      ),
      (
          "dp_expected_batch_size_negative",
          {"dp_expected_batch_size": -1},
          "dp_expected_batch_size must be >= 0",
      ),
      (
          "dp_noise_seed_negative",
          {"dp_noise_seed": -1},
          "dp_noise_seed must be >= 0 or None",
      ),
  )
  def test_validate_dp_sft_rejects_invalid_combinations(self, overrides, error_regex):
    with self.assertRaisesRegex(ValueError, error_regex):
      _init_config("post_train/sft_dp.yml", **overrides)

  def test_validate_dp_sft_steps_inherits_lr_schedule_steps(self):
    cfg = _init_config(
        "post_train/sft_dp.yml",
        steps=-1,
        learning_rate_schedule_steps=8,
        dp_num_bands=4,
        dp_expected_participations=2.0,
    )
    self.assertEqual(cfg.steps, 8)
    self.assertEqual(cfg.dp_num_bands, 4)
    self.assertEqual(cfg.dp_expected_participations, 2.0)

  def test_dp_noise_seed_excluded_from_config_logging(self):
    self.assertIn("dp_noise_seed", pyconfig.KEYS_NO_LOGGING)
    secret_seed = 987654321
    with mock.patch.object(pyconfig.logger, "info") as mock_info:
      cfg = _init_config("post_train/sft_dp.yml", log_config=True, dp_noise_seed=secret_seed)
    self.assertEqual(cfg.dp_noise_seed, secret_seed)
    logged_keys = [call.args[1] for call in mock_info.call_args_list if len(call.args) >= 2]
    self.assertIn("dp_epsilon", logged_keys)
    self.assertNotIn("dp_noise_seed", logged_keys)
    for call in mock_info.call_args_list:
      self.assertNotIn(str(secret_seed), " ".join(str(arg) for arg in call.args))

    mock_writer = mock.MagicMock()
    with mock.patch("jax.process_index", return_value=0):
      maxtext_utils.add_config_to_summary_writer(cfg, mock_writer)
    tb_entries = {call.args[0]: call.args[1] for call in mock_writer.add_text.call_args_list}
    self.assertIn("dp_epsilon", tb_entries)
    self.assertNotIn("dp_noise_seed", tb_entries)
    for value in tb_entries.values():
      self.assertNotIn(str(secret_seed), value)

  def test_validate_dp_sft_allows_dropless_moe_and_fixed_seq_normalization(self):
    cfg = _init_config(
        "post_train/sft_dp.yml",
        num_experts=2,
        base_moe_mlp_dim=64,
        load_balance_loss_weight=0.0,
        capacity_factor=-1.0,
        dp_loss_normalization="fixed_sequence_length",
    )
    self.assertTrue(cfg.use_dp_sft)
    self.assertEqual(cfg.num_experts, 2)
    self.assertEqual(cfg.dp_loss_normalization, "fixed_sequence_length")


class DpSftPrimitivesTest(absltest.TestCase):
  """Tests for axis sanitization, static-shape batch padding, and per-example loss."""

  def test_sanitize_dp_logical_axis_rules_strips_only_batch_axes(self):
    sanitized = dict(dp_sft.sanitize_dp_logical_axis_rules(types.DEFAULT_LOGICAL_AXIS_RULES))
    batch_axes = {"data", "stage", "fsdp", "fsdp_transpose", "expert"}

    self.assertEqual(sanitized["activation_embed_and_logits_batch"], ())
    self.assertEqual(
        sanitized["activation_embed_and_logits_batch_sequence"],
        ("context", "context_usp_ulysses"),
    )
    for logical_name, phys in sanitized.items():
      if "batch" in logical_name and phys is not None:
        axes = (phys,) if isinstance(phys, str) else tuple(phys)
        self.assertEmpty(batch_axes.intersection(axes), msg=f"Batch axis leaked in {logical_name}: {axes}")

    # Weight rules must remain intact for FSDP/TP/EP sharding of frozen base weights.
    default_map = {
        name: (tuple(phys) if isinstance(phys, list) else phys) for name, phys in types.DEFAULT_LOGICAL_AXIS_RULES
    }
    for weight_rule in ("embed", "mlp", "heads", "exp"):
      if weight_rule in default_map:
        self.assertEqual(sanitized[weight_rule], default_map[weight_rule])

    custom = dp_sft.sanitize_dp_logical_axis_rules(
        [
            ("activation_batch", "data"),
            ("activation_batch_seq", "context"),
            ("activation_batch_none", None),
            ("weight_rule", ["fsdp", "tensor"]),
        ]
    )
    self.assertEqual(
        custom,
        [
            ("activation_batch", ()),
            ("activation_batch_seq", "context"),
            ("activation_batch_none", None),
            ("weight_rule", ("fsdp", "tensor")),
        ],
    )

  def test_pad_dp_batch_to_multiple_valid_cases(self):
    exact = {
        "inputs": np.arange(32, dtype=np.int32).reshape(4, 8),
        "targets_segmentation": np.ones((4, 8), dtype=np.int32),
    }
    padded_exact = dp_sft.pad_dp_batch_to_multiple(exact, multiple_of=4)
    np.testing.assert_array_equal(padded_exact["inputs"], exact["inputs"])
    np.testing.assert_array_equal(padded_exact["is_padding_example"], np.zeros(4, dtype=bool))

    partial = {
        "inputs": np.arange(40, dtype=np.int32).reshape(5, 8) + 1,
        "targets_segmentation": np.ones((5, 8), dtype=np.int32),
    }
    padded_partial = dp_sft.pad_dp_batch_to_multiple(partial, multiple_of=4)
    self.assertEqual(padded_partial["inputs"].shape, (8, 8))
    np.testing.assert_array_equal(padded_partial["inputs"][:5], partial["inputs"])
    np.testing.assert_array_equal(padded_partial["inputs"][5:], np.zeros((3, 8), dtype=np.int32))
    np.testing.assert_array_equal(
        padded_partial["is_padding_example"],
        np.array([False, False, False, False, False, True, True, True]),
    )

    empty_poisson = {"inputs": np.zeros((0, 8), dtype=np.int32)}
    padded_empty = dp_sft.pad_dp_batch_to_multiple(empty_poisson, multiple_of=4)
    self.assertEqual(padded_empty["inputs"].shape, (4, 8))
    np.testing.assert_array_equal(padded_empty["is_padding_example"], np.ones(4, dtype=bool))

  def test_pad_dp_batch_to_multiple_rejects_invalid_inputs(self):
    valid = {"inputs": np.ones((2, 4), dtype=np.int32)}
    with self.assertRaisesRegex(ValueError, "multiple_of must be >= 1"):
      dp_sft.pad_dp_batch_to_multiple(valid, multiple_of=0)
    with self.assertRaisesRegex(ValueError, "batch must be non-empty"):
      dp_sft.pad_dp_batch_to_multiple({}, multiple_of=4)
    padded = {**valid, "is_padding_example": np.zeros(2, dtype=bool)}
    with self.assertRaisesRegex(ValueError, "already contains 'is_padding_example'"):
      dp_sft.pad_dp_batch_to_multiple(padded, multiple_of=4)
    with self.assertRaisesRegex(ValueError, "at least 1D"):
      dp_sft.pad_dp_batch_to_multiple({"scalar": np.array(1)}, multiple_of=4)
    with self.assertRaisesRegex(ValueError, "Inconsistent batch size"):
      dp_sft.pad_dp_batch_to_multiple(
          {"inputs": np.ones((2, 4), dtype=np.int32), "targets": np.ones((3, 4), dtype=np.int32)},
          multiple_of=4,
      )

  def test_per_example_tokens_averages_only_active_targets(self):
    cfg = _init_config(
        "post_train/sft_dp.yml",
        dp_loss_normalization="per_example_tokens",
        vocab_size=2,
    )
    example = {
        "inputs": np.array([0, 1, 0, 0], dtype=np.int32),
        "inputs_position": np.arange(4, dtype=np.int32),
        "inputs_segmentation": np.array([1, 1, 1, 0], dtype=np.int32),
        "targets": np.array([-100, 0, 1, -1], dtype=np.int32),
        "targets_segmentation": np.array([1, 1, 1, 0], dtype=np.int32),
        "targets_loss_mask": np.array([0, 1, 1, 1], dtype=np.int32),
    }

    class TokenModel(nnx.Module):
      """Returns known logits and records a transient activation."""

      def __init__(self, logits):
        self.logits = nnx.Param(logits)

      def __call__(self, *, enable_dropout, **unused_kwargs):
        if enable_dropout:
          raise ValueError("Per-example loss must disable dropout.")
        self.sow(nnx.Intermediate, "activations", self.logits[...])
        return self.logits[...]

    def loss_fn(logits):
      model = TokenModel(logits)
      loss, count = dp_sft.compute_maxtext_per_example_loss(model, cfg, example)
      return loss, (count, nnx.state(model, nnx.Intermediate))

    # Only the middle targets contribute, with probabilities 3/4 and 1/2.
    logits = np.array([[[0, 0], [np.log(3), 0], [0, 0], [0, 0]]], np.float32)
    loss_and_grad = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, (count, intermediates)), grad = loss_and_grad(logits)
    self.assertEqual(float(count), 2.0)
    np.testing.assert_allclose(loss, -0.5 * np.log(0.75 * 0.5), rtol=1e-6)
    expected_grad = [[[0, 0], [-0.125, 0.125], [0.25, -0.25], [0, 0]]]
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-6)
    self.assertEmpty(intermediates)

  def test_compute_maxtext_per_example_loss_invariance_and_modes(self):
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

    config = _init_config(
        "post_train/sft_dp.yml",
        ici_data_parallelism=2,
        ici_fsdp_parallelism=2,
    )
    mesh = maxtext_utils.get_mesh_from_config(config)
    model = model_creation_utils.from_config(
        config,
        mesh=mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(params=0, dropout=0),
    )
    nnx.pop(model, nnx.Intermediate)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    sanitized_rules = dp_sft.sanitize_dp_logical_axis_rules(config.logical_axis_rules)
    data_sharding = NamedSharding(mesh, P("data", None))

    # Batch A and Batch B have identical example 0 (6 active tokens), but
    # neighbors have 2 vs 8 active tokens (changing batch total_weights 12 -> 30).
    batch_short_neighbors = _make_dp_batch(config, (6, 2, 2, 2), data_sharding)
    batch_long_neighbors = _make_dp_batch(config, (6, 8, 8, 8), data_sharding)

    @jax.jit
    def upstream_batch_loss_and_grad(p, r, batch):
      """Computes upstream pre-train batch loss and gradients for comparison."""

      def _loss(p_inner):
        """Evaluates upstream pre-train loss for a parameter state."""
        m = nnx.merge(graphdef, p_inner, r, copy=True)
        with logical_axis_rules(config.logical_axis_rules):
          loss, aux = pre_train.loss_fn(m, config, dict(batch), None, None, is_train=False)
        return loss, aux["total_weights"]

      return jax.value_and_grad(_loss, has_aux=True)(p)

    with mesh:
      (_, tw_short), up_grads_short = upstream_batch_loss_and_grad(params, rest, batch_short_neighbors)
      (_, tw_long), up_grads_long = upstream_batch_loss_and_grad(params, rest, batch_long_neighbors)
    self.assertEqual(float(tw_short), 12.0)
    self.assertEqual(float(tw_long), 30.0)
    max_up_grad_diff = max(
        float(np.max(np.abs(np.asarray(gs) - np.asarray(gl))))
        for gs, gl in zip(jax.tree.leaves(up_grads_short), jax.tree.leaves(up_grads_long), strict=True)
    )
    self.assertGreater(max_up_grad_diff, 1e-3)

    def _compile_dp_vmap(cfg):
      """Compiles a per-example vmapped DP-SFT loss and gradient function."""

      @jax.jit
      def _fn(p, r, batch):
        """Runs per-example value_and_grad over a sharded batch."""

        def _single(p_inner, ex):
          """Evaluates per-example DP-SFT loss under sanitized logical axis rules."""
          m = nnx.merge(graphdef, p_inner, r, copy=True)
          with logical_axis_rules(sanitized_rules):
            return dp_sft.compute_maxtext_per_example_loss(m, cfg, ex)

        return jax.vmap(
            jax.value_and_grad(_single, has_aux=True),
            in_axes=(None, 0),
            spmd_axis_name="data",
        )(p, batch)

      return _fn

    dp_per_tok_fn = _compile_dp_vmap(config)
    with mesh:
      (losses_a, active_a), grads_a = dp_per_tok_fn(params, rest, batch_short_neighbors)
      (losses_b, active_b), grads_b = dp_per_tok_fn(params, rest, batch_long_neighbors)

    # Example 0's loss, token count, and every gradient leaf must be invariant
    # to neighbor sequence lengths.
    np.testing.assert_allclose(float(losses_a[0]), float(losses_b[0]), rtol=1e-5, atol=1e-6)
    self.assertEqual(float(active_a[0]), 6.0)
    self.assertEqual(float(active_b[0]), 6.0)
    self.assertGreater(float(losses_a[0]), 0.0)

    grad_a_leaves = jax.tree.leaves(grads_a)
    grad_b_leaves = jax.tree.leaves(grads_b)
    self.assertTrue(any(float(np.max(np.abs(np.asarray(g[0])))) > 1e-4 for g in grad_a_leaves))
    for g_a, g_b in zip(grad_a_leaves, grad_b_leaves, strict=True):
      np.testing.assert_allclose(np.asarray(g_a[0]), np.asarray(g_b[0]), rtol=1e-5, atol=1e-6)

    # Zero-active-token padded row must yield exact 0.0 loss and 0.0 finite gradients.
    batch_with_pad = _make_dp_batch(config, (6, 0, 4, 0), data_sharding)
    with mesh:
      (losses_pad, active_pad), grads_pad = dp_per_tok_fn(params, rest, batch_with_pad)
    self.assertEqual(float(active_pad[1]), 0.0)
    self.assertEqual(float(losses_pad[1]), 0.0)
    for g in jax.tree.leaves(grads_pad):
      g_pad_row = np.asarray(g[1])
      self.assertTrue(np.all(np.isfinite(g_pad_row)))
      np.testing.assert_array_equal(g_pad_row, np.zeros_like(g_pad_row))

    # Completion-only targets_loss_mask must ignore masked-out prompt tokens even
    # when masked targets carry out-of-bounds ignore sentinels (-100, -1).
    comp_mask = np.asarray(batch_short_neighbors["targets_loss_mask"]).copy()
    comp_mask[0, :3] = 0
    batch_comp_clean = dict(batch_short_neighbors)
    batch_comp_clean["targets_loss_mask"] = jax.device_put(comp_mask, data_sharding)

    sentinel_targets = np.asarray(batch_short_neighbors["targets"]).copy()
    sentinel_targets[0, 0] = -100
    sentinel_targets[0, 1] = -1
    sentinel_targets[0, 2] = config.vocab_size + 5
    batch_comp_sentinels = dict(batch_comp_clean)
    batch_comp_sentinels["targets"] = jax.device_put(sentinel_targets, data_sharding)

    with mesh:
      (losses_comp_clean, active_comp), grads_comp_clean = dp_per_tok_fn(params, rest, batch_comp_clean)
      (losses_comp_sent, _), grads_comp_sent = dp_per_tok_fn(params, rest, batch_comp_sentinels)
    self.assertEqual(float(active_comp[0]), 3.0)
    self.assertTrue(np.isfinite(float(losses_comp_sent[0])))
    np.testing.assert_allclose(float(losses_comp_clean[0]), float(losses_comp_sent[0]), rtol=1e-5, atol=1e-6)
    for g_clean, g_sent in zip(jax.tree.leaves(grads_comp_clean), jax.tree.leaves(grads_comp_sent), strict=True):
      g_sent_0 = np.asarray(g_sent[0])
      self.assertTrue(np.all(np.isfinite(g_sent_0)))
      np.testing.assert_allclose(np.asarray(g_clean[0]), g_sent_0, rtol=1e-5, atol=1e-6)

    # Explicit targets_loss_mask=None falls back cleanly to targets_segmentation.
    single_none_mask = {k: v[0] for k, v in batch_short_neighbors.items()}
    single_none_mask["targets_loss_mask"] = None

    @jax.jit
    def single_none_mask_fn(p, r, ex):
      """Evaluates single-example DP-SFT loss when targets_loss_mask is None."""
      m = nnx.merge(graphdef, p, r, copy=True)
      with logical_axis_rules(sanitized_rules):
        return dp_sft.compute_maxtext_per_example_loss(m, config, ex)

    with mesh:
      loss_none_mask, active_none_mask = single_none_mask_fn(params, rest, single_none_mask)
    np.testing.assert_allclose(float(loss_none_mask), float(losses_a[0]), rtol=1e-5, atol=1e-6)
    self.assertEqual(float(active_none_mask), 6.0)

    # Fixed sequence length mode scales both loss and gradients by active_tokens / max_target_length.
    config_fixed = _init_config(
        "post_train/sft_dp.yml",
        ici_data_parallelism=2,
        ici_fsdp_parallelism=2,
        dp_loss_normalization="fixed_sequence_length",
    )
    dp_fixed_fn = _compile_dp_vmap(config_fixed)
    with mesh:
      (losses_fixed, _), grads_fixed = dp_fixed_fn(params, rest, batch_short_neighbors)
    scale = 6.0 / float(config.max_target_length)
    np.testing.assert_allclose(float(losses_fixed[0]), float(losses_a[0]) * scale, rtol=1e-5, atol=1e-6)
    for g_tok, g_fix in zip(grad_a_leaves, jax.tree.leaves(grads_fixed), strict=True):
      np.testing.assert_allclose(np.asarray(g_fix[0]), np.asarray(g_tok[0]) * scale, rtol=1e-5, atol=1e-6)

    # Passing a multi-example batch directly to compute_maxtext_per_example_loss fails closed.
    with self.assertRaisesRegex(ValueError, "Expected single example"):
      dp_sft.compute_maxtext_per_example_loss(model, config, batch_short_neighbors)

  def test_compute_maxtext_per_example_loss_lora_and_tensor_parallelism(self):
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

    config = _init_config(
        "post_train/sft_dp.yml",
        ici_data_parallelism=2,
        ici_tensor_parallelism=2,
        lora={
            "enable_lora": True,
            "lora_rank": 4,
            "lora_alpha": 8.0,
            "lora_module_path": ".*mlp/wi_.*",
        },
    )
    mesh = maxtext_utils.get_mesh_from_config(config)
    model = model_creation_utils.from_config(
        config,
        mesh=mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(params=0, dropout=0),
    )
    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      model = lora_utils.apply_lora_to_model(model, mesh, config)

    nnx.pop(model, nnx.Intermediate)
    graphdef, lora_params, rest = nnx.split(model, nnx.LoRAParam, ...)
    self.assertNotEmpty(jax.tree.leaves(lora_params))

    sanitized_rules = dp_sft.sanitize_dp_logical_axis_rules(config.logical_axis_rules)
    data_sharding = NamedSharding(mesh, P("data", None))
    batch_short = _make_dp_batch(config, (6, 2, 2, 2), data_sharding)
    batch_long = _make_dp_batch(config, (6, 8, 8, 8), data_sharding)

    @jax.jit
    def dp_lora_vmap(p, r, batch):
      """Computes per-example LoRA gradients via vmapped DP-SFT loss."""

      def _single(p_inner, ex):
        """Evaluates per-example DP-SFT loss under sanitized logical axis rules."""
        m = nnx.merge(graphdef, p_inner, r, copy=True)
        with logical_axis_rules(sanitized_rules):
          return dp_sft.compute_maxtext_per_example_loss(m, config, ex)

      return jax.vmap(
          jax.value_and_grad(_single, has_aux=True),
          in_axes=(None, 0),
          spmd_axis_name="data",
      )(p, batch)

    with mesh:
      (losses_short, _), grads_short = dp_lora_vmap(lora_params, rest, batch_short)
      (losses_long, _), grads_long = dp_lora_vmap(lora_params, rest, batch_long)

    np.testing.assert_allclose(float(losses_short[0]), float(losses_long[0]), rtol=1e-5, atol=1e-6)
    short_leaves = jax.tree.leaves(grads_short)
    long_leaves = jax.tree.leaves(grads_long)
    self.assertTrue(any(float(np.max(np.abs(np.asarray(g[0])))) > 1e-4 for g in short_leaves))
    for g_s, g_l in zip(short_leaves, long_leaves, strict=True):
      np.testing.assert_allclose(np.asarray(g_s[0]), np.asarray(g_l[0]), rtol=1e-5, atol=1e-6)


class DpSftCalibrationAndClippingTest(absltest.TestCase):
  """Tests for PLD-verified BandMF calibration, clipped grads, and noise addition."""

  def setUp(self):
    super().setUp()
    if not _HAS_DP_DEPS:
      self.skipTest("Optional packages jax-privacy and dp-accounting are not installed.")

  def test_build_dp_sft_execution_plan_iid_bandmf_and_guards(self):
    cfg_iid = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        dp_epsilon=1.0,
        dp_delta=1e-6,
        dp_clip_norm=1.0,
        dp_num_bands=1,
        dp_expected_participations=2.0,
        dp_noise_seed=7,
    )
    plan_iid, cal_iid = dp_sft.build_dp_sft_execution_plan(cfg_iid)
    self.assertIsNotNone(plan_iid.noise_addition_transform)
    self.assertLessEqual(cal_iid.verified_epsilon, cfg_iid.dp_epsilon)
    self.assertGreater(cal_iid.noise_multiplier, 0.0)
    self.assertEqual(cal_iid.strategy_coeffs, (1.0,))
    self.assertAlmostEqual(cal_iid.sampling_prob, 2.0 / 16.0)
    self.assertEqual(cal_iid.expected_batch_size, int(cfg_iid.global_batch_size_to_train_on))
    self.assertEqual(cal_iid.neighboring_relation, "ADD_OR_REMOVE_ONE")

    cfg_bandmf = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        dp_epsilon=1.0,
        dp_delta=1e-6,
        dp_clip_norm=1.0,
        dp_num_bands=4,
        dp_expected_participations=2.0,
        dp_expected_batch_size=8,
        dp_noise_seed=11,
    )
    import dp_accounting  # pylint: disable=import-outside-toplevel

    def _fast_pld(rel):
      """Creates a coarser PLD accountant for faster unit-test calibration."""
      return dp_accounting.pld.PLDAccountant(
          neighboring_relation=rel,
          value_discretization_interval=1e-2,
      )

    _, cal_bandmf = dp_sft.build_dp_sft_execution_plan(
        cfg_bandmf,
        strategy_optimization_steps=40,
        accountant_fn=_fast_pld,
    )
    self.assertLen(cal_bandmf.strategy_coeffs, 4)
    self.assertLessEqual(cal_bandmf.verified_epsilon, cfg_bandmf.dp_epsilon)
    self.assertGreater(cal_bandmf.noise_multiplier, 0.0)
    self.assertAlmostEqual(cal_bandmf.sampling_prob, 0.5)
    self.assertEqual(cal_bandmf.expected_batch_size, 8)

    cfg_custom = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        dp_num_bands=2,
        dp_expected_participations=2.0,
        dp_noise_seed=13,
    )
    _, cal_custom = dp_sft.build_dp_sft_execution_plan(cfg_custom, strategy=[1.0, 0.5], noise_multiplier=1.5)
    self.assertEqual(cal_custom.strategy_coeffs, (1.0, 0.5))
    self.assertEqual(cal_custom.noise_multiplier, 1.5)
    self.assertGreater(cal_custom.verified_epsilon, 0.0)
    self.assertEqual(cal_custom.epsilon, cal_custom.verified_epsilon)

    cfg_warn = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        dp_epsilon=1.0,
        dp_delta=1e-6,
        dp_num_bands=2,
        dp_expected_participations=2.0,
        dp_noise_seed=13,
    )
    with mock.patch.object(dp_sft.max_logging, "warning") as mock_warn:
      _, cal_exceeds = dp_sft.build_dp_sft_execution_plan(cfg_warn, strategy=[1.0, 0.5], noise_multiplier=0.5)
    self.assertGreater(cal_exceeds.verified_epsilon, cfg_warn.dp_epsilon)
    self.assertEqual(cal_exceeds.epsilon, cal_exceeds.verified_epsilon)
    mock_warn.assert_called_once()
    self.assertIn("exceeding config.dp_epsilon", mock_warn.call_args.args[0])

    with mock.patch.object(dp_sft.max_logging, "warning") as mock_warn:
      _, cal_within = dp_sft.build_dp_sft_execution_plan(cfg_warn, strategy=[1.0, 0.5], noise_multiplier=5.0)
    self.assertLessEqual(cal_within.verified_epsilon, cfg_warn.dp_epsilon)
    self.assertEqual(cal_within.epsilon, cal_within.verified_epsilon)
    mock_warn.assert_not_called()

    with self.assertRaisesRegex(ValueError, "noise_multiplier must be finite and > 0"):
      dp_sft.build_dp_sft_execution_plan(cfg_custom, strategy=[1.0, 0.5], noise_multiplier=0.0)
    with self.assertRaisesRegex(ValueError, "Expected 1-D strategy of length dp_num_bands=2"):
      dp_sft.build_dp_sft_execution_plan(cfg_custom, strategy=[1.0, 0.5, 0.25], noise_multiplier=1.0)
    with self.assertRaisesRegex(ValueError, "positive L2 norm"):
      dp_sft.build_dp_sft_execution_plan(cfg_custom, strategy=[0.0, 0.0], noise_multiplier=1.0)
    with self.assertRaisesRegex(ValueError, "strategy\\[0\\] must be non-zero"):
      dp_sft.build_dp_sft_execution_plan(cfg_custom, strategy=[0.0, 1.0], noise_multiplier=1.0)

    cfg_non_dp = _init_config("post_train/sft.yml")
    with self.assertRaisesRegex(ValueError, "requires config.use_dp_sft=True"):
      dp_sft.build_dp_sft_execution_plan(cfg_non_dp)

    cfg_bad_mb = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        ici_data_parallelism=2,
        dp_microbatch_size=1,
    )
    with self.assertRaisesRegex(ValueError, "dp_microbatch_size \\(1\\) must be divisible.*size \\(2\\)"):
      dp_sft.build_dp_sft_execution_plan(cfg_bad_mb, strategy=[1.0], noise_multiplier=1.0)
    with self.assertRaisesRegex(ValueError, "Unknown batch_axis_name"):
      dp_sft.build_dp_sft_execution_plan(
          cfg_custom,
          batch_axis_name="nonexistent_axis",
          strategy=[1.0, 0.5],
          noise_multiplier=1.0,
      )
    if len(jax.devices()) >= 4:
      cfg_auto_data = _init_config(
          "post_train/sft_dp.yml",
          steps=16,
          ici_data_parallelism=-1,
          ici_fsdp_parallelism=2,
          dp_microbatch_size=1,
      )
      with self.assertRaisesRegex(ValueError, "dp_microbatch_size \\(1\\) must be divisible.*size \\(2\\)"):
        dp_sft.build_dp_sft_execution_plan(cfg_auto_data, strategy=[1.0], noise_multiplier=1.0)
      mesh_auto = maxtext_utils.get_mesh_from_config(cfg_auto_data)
      with self.assertRaisesRegex(ValueError, "dp_microbatch_size \\(1\\) must be divisible.*size \\(2\\)"):
        dp_sft.build_dp_sft_execution_plan(cfg_auto_data, mesh=mesh_auto, strategy=[1.0], noise_multiplier=1.0)
      cfg_auto_multislice = _init_config(
          "post_train/sft_dp.yml",
          steps=16,
          internal_compile=True,
          internal_compile_num_devices=8,
          num_slices=2,
          ici_data_parallelism=-1,
          ici_fsdp_parallelism=2,
          dp_microbatch_size=2,
      )
      with self.assertRaisesRegex(ValueError, "dp_microbatch_size \\(2\\) must be divisible.*size \\(4\\)"):
        dp_sft.build_dp_sft_execution_plan(cfg_auto_multislice, strategy=[1.0], noise_multiplier=1.0)
      cfg_explicit_dcn = _init_config(
          "post_train/sft_dp.yml",
          steps=16,
          internal_compile=True,
          internal_compile_num_devices=8,
          num_slices=2,
          ici_data_parallelism=2,
          dcn_data_parallelism=2,
          dp_microbatch_size=2,
      )
      self.assertEqual(types.resolve_mesh_axes_size(cfg_explicit_dcn, ("data",)), 4)
      self.assertEqual(types.resolve_mesh_axes_size(cfg_explicit_dcn, ("data",), num_slices=1), 2)

  def test_dp_clipped_grad_padding_clipping_microbatch_and_bandmf_step(self):
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

    config = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        ici_data_parallelism=2,
        ici_tensor_parallelism=2,
        dp_epsilon=4.0,
        dp_delta=1e-5,
        dp_clip_norm=1.0,
        dp_num_bands=2,
        dp_expected_participations=2.0,
        dp_expected_batch_size=4,
        dp_noise_seed=123,
        lora={
            "enable_lora": True,
            "lora_rank": 4,
            "lora_alpha": 8.0,
            "lora_module_path": ".*mlp/wi_.*",
        },
    )
    mesh = maxtext_utils.get_mesh_from_config(config)
    model = model_creation_utils.from_config(
        config,
        mesh=mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(params=0, dropout=0),
    )
    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      model = lora_utils.apply_lora_to_model(model, mesh, config)

    nnx.pop(model, nnx.Intermediate)
    graphdef, lora_params, rest = nnx.split(model, nnx.LoRAParam, ...)
    data_sharding = NamedSharding(mesh, P("data", None))
    pad_sharding = NamedSharding(mesh, P("data"))

    # Build a 3-example Poisson batch and zero-pad it to a multiple of 4.
    rng = np.random.default_rng(99)
    seq_len = config.max_target_length
    real_tokens = rng.integers(1, config.vocab_size, size=(3, seq_len), dtype=np.int32)
    real_targets = rng.integers(1, config.vocab_size, size=(3, seq_len), dtype=np.int32)
    real_pos = np.broadcast_to(np.arange(seq_len, dtype=np.int32), (3, seq_len)).copy()
    real_seg = np.zeros((3, seq_len), dtype=np.int32)
    real_seg[0, :6] = 1
    real_seg[1, :4] = 1
    real_seg[2, :5] = 1
    padded_np = dp_sft.pad_dp_batch_to_multiple(
        {
            "inputs": real_tokens,
            "inputs_position": real_pos,
            "inputs_segmentation": real_seg,
            "targets": real_targets,
            "targets_segmentation": real_seg,
            "targets_loss_mask": real_seg,
        },
        multiple_of=4,
    )
    # Construct a second batch where the padded row (index 3) contains active
    # non-zero tokens, while is_padding_example[3] remains True.
    padded_mutated_np = {k: v.copy() for k, v in padded_np.items()}
    padded_mutated_np["inputs"][3] = np.arange(1, seq_len + 1, dtype=np.int32)
    padded_mutated_np["targets"][3] = np.arange(2, seq_len + 2, dtype=np.int32)
    padded_mutated_np["inputs_segmentation"][3] = 1
    padded_mutated_np["targets_segmentation"][3] = 1
    padded_mutated_np["targets_loss_mask"][3] = 1

    def _to_device_batch(np_batch):
      """Places padded NumPy examples and padding mask onto mesh sharding."""
      is_pad = jax.device_put(np_batch["is_padding_example"], pad_sharding)
      examples = {k: jax.device_put(v, data_sharding) for k, v in np_batch.items() if k != "is_padding_example"}
      return examples, is_pad

    batch_a, is_pad_a = _to_device_batch(padded_np)
    batch_b, is_pad_b = _to_device_batch(padded_mutated_np)

    dp_plan, _ = dp_sft.build_dp_sft_execution_plan(
        config,
        batch_axis_name="data",
        strategy=[1.0, 0.5],
        noise_multiplier=1.0,
    )
    clipped_grad_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, config, dp_plan)

    @jax.jit
    def _run_clipped(p, batch, r, is_pad):
      """Runs per-example clipped gradients on a sharded padded batch."""
      return clipped_grad_fn(p, batch, r, is_padding_example=is_pad)

    with mesh:
      grads_a, aux_a = _run_clipped(lora_params, batch_a, rest, is_pad_a)
      grads_b, aux_b = _run_clipped(lora_params, batch_b, rest, is_pad_b)

    # Padded row must have zero effect on clipped gradients even when non-zero.
    for g_a, g_b in zip(jax.tree.leaves(grads_a), jax.tree.leaves(grads_b), strict=True):
      np.testing.assert_allclose(np.asarray(g_a), np.asarray(g_b), rtol=1e-5, atol=1e-6)
    norms_a = np.asarray(aux_a.grad_norms)
    self.assertTrue(np.all(np.isfinite(norms_a[:3])))
    self.assertTrue(np.all(norms_a[:3] > 0.0))
    self.assertTrue(np.isnan(norms_a[3]))
    self.assertTrue(np.isnan(np.asarray(aux_b.grad_norms)[3]))

    # Repeat the first example and keep the padding row. The three clipped
    # gradients point in the same direction, so their norms add exactly.
    batch_identical, is_pad_identical = _to_device_batch({k: v[[0, 0, 0, 3]] for k, v in padded_np.items()})
    tight_clip = 1e-4
    config_tight = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        ici_data_parallelism=2,
        ici_tensor_parallelism=2,
        dp_clip_norm=tight_clip,
        dp_num_bands=2,
        dp_expected_participations=2.0,
        dp_expected_batch_size=4,
        dp_noise_seed=123,
    )
    plan_tight, _ = dp_sft.build_dp_sft_execution_plan(
        config_tight,
        batch_axis_name="data",
        strategy=[1.0, 0.5],
        noise_multiplier=1.0,
    )
    clipped_tight_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, config_tight, plan_tight)
    with mesh:
      grads_loose, _ = _run_clipped(lora_params, batch_identical, rest, is_pad_identical)
      grads_tight, aux_tight = jax.jit(lambda p, b, r, pad: clipped_tight_fn(p, b, r, is_padding_example=pad))(
          lora_params, batch_identical, rest, is_pad_identical
      )
    np.testing.assert_array_less(tight_clip, np.asarray(aux_tight.grad_norms)[:3])
    tight_global_norm = float(optax.global_norm(grads_tight))
    loose_global_norm = float(optax.global_norm(grads_loose))
    np.testing.assert_allclose(tight_global_norm, 3.0 * tight_clip / 4.0, rtol=1e-5)
    self.assertLess(tight_global_norm, loose_global_norm)

    # Microbatching (dp_microbatch_size=2) must match un-microbatched clipped gradients.
    config_mb = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        ici_data_parallelism=2,
        ici_tensor_parallelism=2,
        dp_clip_norm=1.0,
        dp_num_bands=2,
        dp_expected_participations=2.0,
        dp_expected_batch_size=4,
        dp_microbatch_size=2,
        dp_noise_seed=123,
    )
    plan_mb, _ = dp_sft.build_dp_sft_execution_plan(
        config_mb,
        batch_axis_name="data",
        strategy=[1.0, 0.5],
        noise_multiplier=1.0,
    )
    clipped_mb_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, config_mb, plan_mb)
    with mesh:
      grads_mb, _ = jax.jit(lambda p, b, r, pad: clipped_mb_fn(p, b, r, is_padding_example=pad))(
          lora_params, batch_a, rest, is_pad_a
      )
    for g_full, g_mb in zip(jax.tree.leaves(grads_a), jax.tree.leaves(grads_mb), strict=True):
      np.testing.assert_allclose(np.asarray(g_full), np.asarray(g_mb), rtol=1e-5, atol=1e-6)

    # Correlated BandMF noise addition is deterministic for fixed seed, adds
    # non-zero noise, and composes cleanly with optax.adamw via optax.chain.
    dp_plan_replay, _ = dp_sft.build_dp_sft_execution_plan(
        config,
        batch_axis_name="data",
        strategy=[1.0, 0.5],
        noise_multiplier=1.0,
    )
    privatizer_1 = dp_plan.noise_addition_transform
    privatizer_2 = dp_plan_replay.noise_addition_transform
    state_1 = privatizer_1.init(lora_params)
    state_2 = privatizer_2.init(lora_params)
    _, state_1 = privatizer_1.update(grads_a, state_1)
    _, state_2 = privatizer_2.update(grads_a, state_2)
    noisy_1_step2, _ = privatizer_1.update(grads_a, state_1)
    noisy_2_step2, _ = privatizer_2.update(grads_a, state_2)
    for n1, n2, raw_g in zip(
        jax.tree.leaves(noisy_1_step2),
        jax.tree.leaves(noisy_2_step2),
        jax.tree.leaves(grads_a),
        strict=True,
    ):
      np.testing.assert_allclose(np.asarray(n1), np.asarray(n2), rtol=1e-6, atol=1e-6)
      self.assertGreater(float(np.max(np.abs(np.asarray(n1) - np.asarray(raw_g)))), 1e-4)

    chained_opt = optax.chain(privatizer_1, optax.adamw(learning_rate=1e-3))
    opt_state = chained_opt.init(lora_params)
    updates, _ = chained_opt.update(grads_a, opt_state, lora_params)
    updated_params = optax.apply_updates(lora_params, updates)
    for leaf in jax.tree.leaves(updated_params):
      self.assertTrue(np.all(np.isfinite(np.asarray(leaf))))

  def test_dp_clipped_grad_scan_layers_fsdp_and_zero_param_specs(self):
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

    config = _init_config(
        "post_train/sft_dp.yml",
        steps=16,
        scan_layers=True,
        base_num_decoder_layers=2,
        ici_data_parallelism=2,
        ici_fsdp_parallelism=2,
        dp_clip_norm=1.0,
        dp_num_bands=2,
        dp_expected_participations=2.0,
        dp_expected_batch_size=4,
        dp_noise_seed=77,
        lora={
            "enable_lora": True,
            "lora_rank": 4,
            "lora_alpha": 8.0,
            "lora_module_path": ".*mlp/wi_.*",
        },
    )
    mesh = maxtext_utils.get_mesh_from_config(config)
    model = model_creation_utils.from_config(
        config,
        mesh=mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(params=0, dropout=0),
    )
    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      model = lora_utils.apply_lora_to_model(model, mesh, config)

    nnx.pop(model, nnx.Intermediate)
    graphdef, lora_params, rest = nnx.split(model, nnx.LoRAParam, ...)
    param_specs = jax.tree.map(lambda x: x.sharding.spec, lora_params)
    data_sharding = NamedSharding(mesh, P("data", None))
    pad_sharding = NamedSharding(mesh, P("data"))

    rng = np.random.default_rng(101)
    seq_len = config.max_target_length
    real_seg = np.zeros((3, seq_len), dtype=np.int32)
    real_seg[0, :6] = 1
    real_seg[1, :5] = 1
    real_seg[2, :4] = 1
    padded_np = dp_sft.pad_dp_batch_to_multiple(
        {
            "inputs": rng.integers(1, config.vocab_size, size=(3, seq_len), dtype=np.int32),
            "inputs_position": np.broadcast_to(np.arange(seq_len, dtype=np.int32), (3, seq_len)).copy(),
            "inputs_segmentation": real_seg,
            "targets": rng.integers(1, config.vocab_size, size=(3, seq_len), dtype=np.int32),
            "targets_segmentation": real_seg,
            "targets_loss_mask": real_seg,
        },
        multiple_of=4,
    )
    padded_mutated_np = {k: v.copy() for k, v in padded_np.items()}
    padded_mutated_np["inputs"][3] = np.arange(1, seq_len + 1, dtype=np.int32)
    padded_mutated_np["targets"][3] = np.arange(2, seq_len + 2, dtype=np.int32)
    padded_mutated_np["inputs_segmentation"][3] = 1
    padded_mutated_np["targets_segmentation"][3] = 1
    padded_mutated_np["targets_loss_mask"][3] = 1

    def _to_device_batch(np_batch):
      """Places padded NumPy examples and padding mask onto mesh sharding."""
      is_pad = jax.device_put(np_batch["is_padding_example"], pad_sharding)
      examples = {k: jax.device_put(v, data_sharding) for k, v in np_batch.items() if k != "is_padding_example"}
      return examples, is_pad

    batch_a, is_pad_a = _to_device_batch(padded_np)
    batch_b, is_pad_b = _to_device_batch(padded_mutated_np)

    dp_plan, _ = dp_sft.build_dp_sft_execution_plan(
        config,
        batch_axis_name="data",
        param_specs=param_specs,
        mesh=mesh,
        strategy=[1.0, 0.5],
        noise_multiplier=1.0,
    )
    # Deliberately pass unsanitized config rules to verify idempotent sanitization.
    clipped_grad_fn = dp_sft.make_dp_clipped_grad_fn(
        graphdef,
        config,
        dp_plan,
        sanitized_rules=config.logical_axis_rules,
    )

    @jax.jit
    def _run_clipped(p, batch, r, is_pad):
      """Runs per-example clipped gradients on a sharded padded batch."""
      return clipped_grad_fn(p, batch, r, is_padding_example=is_pad)

    with jax.set_mesh(mesh):
      grads_a, _ = _run_clipped(lora_params, batch_a, rest, is_pad_a)
      grads_b, _ = _run_clipped(lora_params, batch_b, rest, is_pad_b)
      privatizer = dp_plan.noise_addition_transform
      noise_state = privatizer.init(lora_params)
      noisy_grads, _ = privatizer.update(grads_a, noise_state)

    self.assertTrue(any(float(np.max(np.abs(np.asarray(g)))) > 1e-4 for g in jax.tree.leaves(grads_a)))
    for g_a, g_b, g_noisy in zip(
        jax.tree.leaves(grads_a),
        jax.tree.leaves(grads_b),
        jax.tree.leaves(noisy_grads),
        strict=True,
    ):
      np.testing.assert_allclose(np.asarray(g_a), np.asarray(g_b), rtol=1e-5, atol=1e-6)
      self.assertTrue(np.all(np.isfinite(np.asarray(g_noisy))))
      self.assertGreater(float(np.max(np.abs(np.asarray(g_noisy) - np.asarray(g_a)))), 1e-4)


if __name__ == "__main__":
  absltest.main()
