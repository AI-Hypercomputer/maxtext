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

"""Tests for pyconfig."""

import os.path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import jax.numpy as jnp
import yaml

from maxtext.common.common_types import DecoderBlockType
from maxtext.configs import pyconfig
from maxtext.configs import types
from maxtext.utils import max_utils
from maxtext.configs.pyconfig import (
    _CONFIG_FILE_MAPPING,
    _module_from_path,
    resolve_config_path,
    resolve_model_config_path,
)
from maxtext.configs.types import _normalize_axes, _resolved_fsdp_size, infer_cp_axes, infer_ep_axes
from maxtext.input_pipeline import data_processing_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR, MAXTEXT_PKG_DIR
from tests.utils.test_helpers import get_test_config_path, get_post_train_test_config_path


class PyconfigTest(unittest.TestCase):
  """Tests for 'pyconfig.py'."""

  def test_empty_string_parse_as_empty_string(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,  # We should check for this automatically instead - b/407047411
        quantization="",
    )

    self.assertTrue(config.quantization is None or config.quantization == "")

  def test_gmm_v2_heuristic_tiling_requires_gmm_v2(self):
    with self.assertRaisesRegex(ValueError, "`use_gmm_v2_heuristic_tiling=True` requires `use_gmm_v2=True`."):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          use_gmm_v2_heuristic_tiling=True,
          use_gmm_v2=False,
      )

  def test_moe_tc_combine_requires_sparse_matmul(self):
    with self.assertRaisesRegex(ValueError, "`moe_tc_combine=True` requires `sparse_matmul=True`"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_combine=True,
          sparse_matmul=False,
      )

  def test_moe_tc_combine_rejects_ring_of_experts(self):
    with self.assertRaisesRegex(ValueError, "requires `use_ring_of_experts=False`"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_combine=True,
          sparse_matmul=True,
          use_ring_of_experts=True,
          use_ragged_sort=True,
          ici_expert_parallelism=2,
      )

  def test_moe_tc_permute_requires_direct_token_gather(self):
    with self.assertRaisesRegex(ValueError, "`moe_tc_permute=True` requires `moe_use_direct_token_gather=True`"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_permute=True,
          moe_use_direct_token_gather=False,
      )

  def test_moe_tc_permute_requires_sparse_matmul(self):
    with self.assertRaisesRegex(ValueError, "`moe_tc_permute=True` requires `sparse_matmul=True`"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_permute=True,
          moe_use_direct_token_gather=True,
          sparse_matmul=False,
      )

  def test_moe_sc_gather_reduce_rejects_moe_tc_kernels(self):
    for flag in ("moe_tc_permute", "moe_tc_combine"):
      with self.subTest(flag=flag):
        with self.assertRaisesRegex(ValueError, "moe_sc_gather_reduce=True cannot be combined with moe_tc_permute"):
          pyconfig.initialize(
              [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
              moe_sc_gather_reduce=True,
              sparse_matmul=True,
              moe_use_direct_token_gather=True,
              **{flag: True},
          )

  def test_moe_tc_kernels_require_tpu(self):
    with self.assertRaisesRegex(ValueError, "only supported on TPU"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_combine=True,
          sparse_matmul=True,
          hardware="gpu",
      )

  def test_moe_tc_block_tokens_and_chunks_validation(self):
    with self.assertRaisesRegex(ValueError, "`moe_tc_combine_block_tokens` must be a power of two >= 128"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_combine_block_tokens=64,
      )
    with self.assertRaisesRegex(ValueError, "`moe_tc_permute_block_tokens` must be a power of two >= 128"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_permute_block_tokens=192,
      )
    with self.assertRaisesRegex(ValueError, "`moe_tc_combine_col_chunks` must be >= 1"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_combine_col_chunks=0,
      )
    with self.assertRaisesRegex(ValueError, "`moe_tc_permute_expert_chunks` must be >= 1"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          moe_tc_permute_expert_chunks=0,
      )

  def test_step_dropless_fallback_rejects_unreplayable_combinations(self):
    def initialize(**kwargs):
      return pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          model_name="qwen3-30b-a3b",
          megablox=True,
          sparse_matmul=True,
          use_ring_of_experts=True,
          use_ragged_sort=True,
          ici_expert_parallelism=2,
          ragged_buffer_factor=1.0,
          moe_dropless_fallback="step",
          **kwargs,
      )

    self.assertEqual(initialize().moe_dropless_fallback, "step")
    for overrides in (
        {"optimizer_memory_host_offload": True},
        {"parameter_memory_host_offload": True},
        {"optimizer_memory_host_offload": True, "parameter_memory_host_offload": True},
    ):
      with self.subTest(**overrides):
        self.assertEqual(initialize(**overrides).moe_dropless_fallback, "step")
    for overrides, message in (
        ({"enable_diloco": True, "dcn_diloco_parallelism": 2}, "not supported with enable_diloco"),
        ({"compiled_trainstep_file": "/tmp/train_step.pickle"}, "not supported with compiled_trainstep_file"),
        (
            {"selective_host_offload": True, "host_offload_param_patterns": ["(?:^|/)embedding$"]},
            "not supported with selective_host_offload=True",
        ),
    ):
      with self.subTest(**overrides), self.assertRaisesRegex(ValueError, message):
        initialize(**overrides)

  def test_selective_host_offload_rejects_positive_optimizer_device_resident_budget(self):
    base_kwargs = {
        "skip_jax_distributed_system": True,
        "model_name": "qwen3-0.6b",
        "override_model_config": True,
        "use_m3_model": True,
        "selective_host_offload": True,
        "host_offload_param_patterns": ["(?:^|/)embedding$"],
        "optimizer_memory_host_offload": True,
    }
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        optimizer_device_resident_gib=0.0,
        **base_kwargs,
    )
    self.assertTrue(cfg.selective_host_offload)
    self.assertEqual(cfg.optimizer_device_resident_gib, 0.0)
    with self.assertRaisesRegex(ValueError, "optimizer_device_resident_gib > 0.*selective_host_offload"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          optimizer_device_resident_gib=1.0,
          **base_kwargs,
      )

  def test_mesh_ring_axis_rejects_incompatible_options(self):
    def initialize(**kwargs):
      return pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          **{"mesh_ring_axis": "tensor", **kwargs},
      )

    self.assertEqual(initialize().mesh_ring_axis, "tensor")
    for overrides, message in (
        ({"hardware": "gpu"}, "TPU only"),
        ({"mesh_ring_axis": "not_an_axis"}, "is not one of the mesh axes"),
        ({"custom_mesh": "hybrid_ring_64x4"}, "not compatible with custom_mesh"),
        ({"allow_split_physical_axes": True}, "not compatible with allow_split_physical_axes"),
        ({"optimize_mesh_for_tpu_v6e": True}, "not compatible with optimize_mesh_for_tpu_v6e"),
        (
            {"use_lineage": True, "model_name": "deepseek3-test", "capacity_factor": 1.0},
            "not supported with use_lineage",
        ),
    ):
      with self.subTest(**overrides), self.assertRaisesRegex(ValueError, message):
        initialize(**overrides)

  def test_a2a_step_fallback_max_load_ratio_and_retry_token_chunks(self):
    """Validates A2A step fallback, moe_log_max_load_ratio, and retry_num_moe_token_chunks."""

    def initialize(**kwargs):
      return pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          model_name="qwen3-30b-a3b",
          megablox=True,
          sparse_matmul=True,
          use_ring_of_experts=False,
          ici_expert_parallelism=2,
          ragged_buffer_factor=1.5,
          **kwargs,
      )

    cfg_default = initialize(moe_dropless_fallback="step", use_ragged_sort=False, moe_log_max_load_ratio=True)
    self.assertEqual(cfg_default.moe_dropless_fallback, "step")
    self.assertTrue(cfg_default.moe_log_max_load_ratio)
    self.assertEqual(cfg_default.retry_num_moe_token_chunks, 2)

    cfg_override = initialize(
        moe_dropless_fallback="step",
        use_ragged_sort=True,
        moe_log_max_load_ratio=True,
        retry_num_moe_token_chunks=4,
    )
    self.assertEqual(cfg_override.retry_num_moe_token_chunks, 4)

    with self.assertRaisesRegex(ValueError, "greater than 0"):
      initialize(retry_num_moe_token_chunks=0)
    with self.assertRaisesRegex(ValueError, "use_ragged_sort=True"):
      initialize(moe_dropless_fallback="layer", use_ragged_sort=False)
    with self.assertRaisesRegex(ValueError, "retry_num_moe_token_chunks=3 must evenly divide"):
      initialize(moe_dropless_fallback="step", max_target_length=32, retry_num_moe_token_chunks=3)
    with self.assertRaisesRegex(ValueError, "must evenly divide the per-shard sequence length"):
      initialize(
          moe_dropless_fallback="step",
          max_target_length=12,
          ici_context_parallelism=2,
          compile_topology="tpu7x-8",
          compile_topology_num_slices=1,
          retry_num_moe_token_chunks=4,
      )
    cfg_ignored = initialize(moe_dropless_fallback=None, max_target_length=32, retry_num_moe_token_chunks=3)
    self.assertEqual(cfg_ignored.retry_num_moe_token_chunks, 3)

    eval_rule_kwargs = {
        "moe_dropless_fallback": "step",
        "max_target_length": 12,
        "retry_num_moe_token_chunks": 4,
        "custom_mesh_and_rule": "",
        "custom_mesh_and_rule_for_eval": "ep-as-cp",
        "compile_topology": "tpu7x-8",
        "compile_topology_num_slices": 1,
    }
    with self.subTest(eval_interval=1):
      with self.assertRaisesRegex(ValueError, "under logical_axis_rules_for_eval"):
        initialize(**eval_rule_kwargs, eval_interval=1)
    with self.subTest(eval_interval=0):
      cfg_no_eval = initialize(**eval_rule_kwargs, eval_interval=0)
      self.assertEqual(cfg_no_eval.retry_num_moe_token_chunks, 4)

    for dense_kwargs, pattern in (
        (
            {"override_logical_axis_rules": True, "moe_dropless_fallback": "step"},
            "requires num_experts > 1",
        ),
        (
            {"moe_log_max_load_ratio": True, "sparse_matmul": False},
            "requires sparse_matmul=True and te_moe_block=False",
        ),
    ):
      with self.subTest(num_experts=1, **dense_kwargs), self.assertRaisesRegex(ValueError, pattern):
        pyconfig.initialize(
            [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
            skip_jax_distributed_system=True,
            num_experts=1,
            **dense_kwargs,
        )

  def test_replace_returns_updated_copy(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()], skip_jax_distributed_system=True
    )
    original_batch = config.global_batch_size_to_train_on
    replaced = config.replace(run_name="replaced", global_batch_size_to_train_on=3)
    self.assertEqual(replaced.run_name, "replaced")
    self.assertEqual(replaced.global_batch_size_to_train_on, 3)
    self.assertNotEqual(config.run_name, "replaced")
    self.assertEqual(config.global_batch_size_to_train_on, original_batch)
    self.assertEqual(replaced.logical_axis_rules, config.logical_axis_rules)

  def test_replace_rejects_unknown_fields(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()], skip_jax_distributed_system=True
    )
    with self.assertRaisesRegex(ValueError, "data_replica_indx"):
      config.replace(data_replica_indx=1)

  def test_replace_checks_data_replica_fields(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()], skip_jax_distributed_system=True
    )
    self.assertEqual(config.replace(num_data_replicas_per_process=2, data_replica_index=1).data_replica_index, 1)
    with self.assertRaisesRegex(ValueError, "data_replica_index"):
      config.replace(num_data_replicas_per_process=2, data_replica_index=2)
    for updates in ({"colocated_python_data_input": True}, {"dataset_type": "c4_mlperf"}, {"dataset_type": "olmo_grain"}):
      with self.subTest(**updates), self.assertRaisesRegex(ValueError, "num_data_replicas_per_process > 1"):
        config.replace(num_data_replicas_per_process=2, **updates)

  def test_data_replica_index_must_be_below_replica_count(self):
    with self.assertRaisesRegex(ValueError, "data_replica_index"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          num_data_replicas_per_process=2,
          data_replica_index=2,
      )

  def test_data_replica_fields_boundaries(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        num_data_replicas_per_process=3,
        data_replica_index=2,
    )
    self.assertEqual(config.data_replica_index, 2)
    with self.assertRaisesRegex(ValueError, "num_data_replicas_per_process"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          num_data_replicas_per_process=0,
      )

  def test_gdn_context_parallelism_rejects_load_balance(self):
    """The reorder composes the GatedDeltaNet recurrence out of order.

    context_parallel_load_balance defaults to true, so this has to raise rather
    than warn: the run trains either way and the loss falls either way.
    """
    with self.assertRaisesRegex(ValueError, "requires context_parallel_load_balance=False"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          model_name="qwen3-next-80b-a3b",
          ici_context_parallelism=4,
          context_parallel_load_balance=True,
      )

  def test_gdn_context_parallelism_accepts_load_balance_off(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        model_name="qwen3-next-80b-a3b",
        ici_context_parallelism=4,
        context_parallel_load_balance=False,
        skip_jax_distributed_system=True,
    )
    self.assertFalse(config.context_parallel_load_balance)

  def test_load_parameters_path_allowed_without_checkpointing(self):
    """A warm start does not go through the CheckpointManager.

    `load_parameters_path` is restored by its own `ocp.Checkpointer` inside
    `model_creation_utils.from_pretrained`, so it must stay legal to warm start
    from a checkpoint while never writing one back.
    """
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        load_parameters_path="gs://some-bucket/some-run/0/items",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
    )
    self.assertFalse(config.enable_checkpointing)
    self.assertEqual(config.load_parameters_path, "gs://some-bucket/some-run/0/items")

  def test_load_full_state_path_still_requires_checkpointing(self):
    """A full-state resume does read through the CheckpointManager."""
    with self.assertRaisesRegex(ValueError, "enable_checkpointing=True to resume from load_full_state_path"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          load_full_state_path="gs://some-bucket/some-run/0/items",
          enable_checkpointing=False,
      )

  def test_load_parameters_path_allowed_with_checkpointing(self):
    """The pre-existing combination keeps working."""
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        load_parameters_path="gs://some-bucket/some-run/0/items",
        enable_checkpointing=True,
        skip_jax_distributed_system=True,
    )
    self.assertTrue(config.enable_checkpointing)

  def test_managed_mldiagnostics_storage_path(self):
    # Test completely omitting the parameter (defaults to "" from base.yml)
    config_omitted = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        run_name="test_run_1",
        base_output_directory="gs://base_dir1",
        skip_jax_distributed_system=True,
    )
    self.assertEqual(
        config_omitted.managed_mldiagnostics_dir,
        "gs://base_dir1/test_run_1/managed-mldiagnostics",
    )

    config_none = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        run_name="test_run_2",
        base_output_directory="gs://base_dir2",
        managed_mldiagnostics_storage_path="",
        skip_jax_distributed_system=True,
    )
    self.assertEqual(
        config_none.managed_mldiagnostics_dir,
        "gs://base_dir2/test_run_2/managed-mldiagnostics",
    )

    config_custom = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        run_name="test_run_3",
        base_output_directory="gs://base_dir3",
        managed_mldiagnostics_storage_path="gs://custom_base",
        skip_jax_distributed_system=True,
    )
    self.assertEqual(
        config_custom.managed_mldiagnostics_dir,
        "gs://custom_base/test_run_3/managed-mldiagnostics",
    )

  def test_managed_mldiagnostics_metric_only_run(self):
    config_omitted = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        run_name="test_run_1",
        base_output_directory="gs://base_dir1",
        skip_jax_distributed_system=True,
    )
    self.assertFalse(config_omitted.managed_mldiagnostics_metric_only_run)

    config_true = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        run_name="test_run_2",
        base_output_directory="gs://base_dir2",
        managed_mldiagnostics_metric_only_run=True,
        skip_jax_distributed_system=True,
    )
    self.assertTrue(config_true.managed_mldiagnostics_metric_only_run)

  def test_multiple_unmodifiable_configs(self):
    config_train = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        per_device_batch_size=1.0,
        run_name="test",
        enable_checkpointing=False,
        base_num_decoder_layers=2,
        attention="dot_product",
        max_target_length=16,
        base_emb_dim=256,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        max_prefill_predict_length=4,
        ici_tensor_parallelism=-1,
        ici_fsdp_parallelism=4,
    )
    config_inference = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "decode.py"), get_test_config_path()],
        per_device_batch_size=1.0,
        run_name="test",
        enable_checkpointing=False,
        base_num_decoder_layers=2,
        attention="dot_product",
        max_target_length=16,
        base_emb_dim=256,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        max_prefill_predict_length=4,
        ici_tensor_parallelism=4,
        ici_fsdp_parallelism=-1,
    )
    self.assertNotEqual(
        config_train.ici_tensor_parallelism,
        config_inference.ici_tensor_parallelism,
    )
    with self.assertRaises(ValueError):
      config_inference.ici_fsdp_parallelism = 4

  def test_rope_direct_position_freqs_requires_positions_in_table(self):
    def make_config(max_target_length):
      return pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          rope_direct_position_freqs=True,
          max_position_embeddings=4096,
          max_target_length=max_target_length,
      )

    self.assertTrue(make_config(4096).rope_direct_position_freqs)
    with self.assertRaises(ValueError):
      make_config(4097)

  def _zero1_config(self, **kwargs):
    return pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        shard_optimizer_over_data=True,
        **kwargs,
    )

  def test_zero1_without_fsdp_is_allowed(self):
    """Data-parallel-only Zero-1 is the supported configuration."""
    config = self._zero1_config(ici_data_parallelism=-1, ici_fsdp_parallelism=1)
    self.assertTrue(config.shard_optimizer_over_data)

  def test_zero1_with_mesh_axes_omitting_fsdp_allowed(self):
    """Custom mesh_axes that omit 'fsdp' or 'fsdp_transpose' do not raise KeyError."""
    self.assertEqual(_resolved_fsdp_size(["data", "tensor"], [2, 4], 8), 1)

  def test_zero1_with_fsdp_raises_error(self):
    """Zero-1 shards the optimizer moments over "data" on top of the parameter layout.

    FSDP shards the parameters over "fsdp", so the two together leave the gradients
    sharded P('fsdp', ...) while the moments they are added to are sharded
    P(('data', 'fsdp'), ...) — an outright type error under explicit sharding, and an
    extra collective under auto. The combination is refused when the config is built.
    """
    with self.assertRaisesRegex(ValueError, "cannot be combined with FSDP"):
      self._zero1_config(ici_data_parallelism=1, ici_fsdp_parallelism=2)

  def test_zero1_with_fsdp_transpose_raises_error(self):
    with self.assertRaisesRegex(ValueError, "cannot be combined with FSDP"):
      self._zero1_config(ici_data_parallelism=1, ici_fsdp_parallelism=1, ici_fsdp_transpose_parallelism=2)

  def test_zero1_with_autofilled_fsdp_raises_error(self):
    """`ici_fsdp_parallelism=-1` absorbs whatever data parallelism leaves behind.

    The check has to resolve the -1 the way mesh creation later will, otherwise this
    config — four-way FSDP on a v5p-8 — would slip through and fail at trace time.
    """
    with self.assertRaisesRegex(ValueError, "cannot be combined with FSDP"):
      self._zero1_config(
          compile_topology="v5p-8",
          compile_topology_num_slices=1,
          ici_data_parallelism=2,
          ici_fsdp_parallelism=-1,
      )

  def test_overriding_model(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        model_name="gemma3-4b",
        override_model_config=True,
        base_emb_dim=1024,  # Defined as 2560 in gemma3-4b
    )

    self.assertEqual(config.base_emb_dim, 1024)  # override
    self.assertEqual(config.base_mlp_dim, 10240)  # unchanged

  def test_overriding_model_raises_error(self):
    """Test that overriding a model config with override_model_config=False raises an error."""
    with self.assertRaises(ValueError):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          model_name="gemma3-4b",
          override_model_config=False,
          base_emb_dim=1024,  # Defined as 2560 in gemma3-4b
      )

  def test_overriding_model_in_sft(self):
    # TODO: Update MAXTEXT_PKG_DIR after repo restructuring is complete.
    config = pyconfig.initialize(
        [os.path.join("maxtext.trainers.post_train.sft.train_sft"), get_post_train_test_config_path("sft")],
        skip_jax_distributed_system=True,
        model_name="llama3.1-8b",
        override_model_config=True,
        base_emb_dim=1024,  # Defined as 4096 in llama3.1-8b
    )

    self.assertEqual(config.base_emb_dim, 1024)  # override
    self.assertEqual(config.base_mlp_dim, 14336)  # unchanged

  def test_tokenizer_path_resolution_for_qwen3_base(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        model_name="qwen3-30b-a3b-base",
    )
    self.assertEqual(config.tokenizer_path, "Qwen/Qwen3-30B-A3B-Base")

  def test_explicit_sharding_qwen3_decoder_support(self):
    """The Qwen3 decoders that have been onboarded to explicit sharding are accepted."""
    for decoder_block in (
        "qwen3",
        "qwen3_moe",
        "qwen3_custom_moe",
        "qwen3_5",
        "qwen3_next",
    ):
      with self.subTest(decoder_block=decoder_block):
        config = pyconfig.initialize(
            [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
            skip_jax_distributed_system=True,
            shard_mode="explicit",
            decoder_block=decoder_block,
        )
        self.assertEqual(config.decoder_block.value, decoder_block)

    # The Qwen3-VL/Omni encoders are multimodal and are not onboarded yet.
    with self.assertRaisesRegex(Exception, "not supported with `use_multimodal`"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_mode="explicit",
          model_name="qwen3-vl-4b",
          override_model_config=True,
          use_multimodal=True,
          scan_layers=False,  # Required by the Qwen3-VL deepstack path; unrelated to sharding.
      )

  def test_explicit_sharding_gated_delta_net_unsupported_combinations(self):
    """The hybrid Qwen3 decoders reject the combinations they have not been onboarded to."""
    for decoder_block in ("qwen3_5", "qwen3_next"):

      def initialize(decoder_block=decoder_block, **kwargs):
        return pyconfig.initialize(
            [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
            skip_jax_distributed_system=True,
            shard_mode="explicit",
            decoder_block=decoder_block,
            **kwargs,
        )

      with self.subTest(decoder_block=decoder_block):
        with self.assertRaisesRegex(Exception, "requires `sparse_matmul=True`"):
          initialize(num_experts=2, base_mlp_dim=128, base_moe_mlp_dim=128, sparse_matmul=False, megablox=False)

        config = initialize(num_experts=1, sparse_matmul=False, megablox=False)
        self.assertEqual(config.num_experts, 1)

        with self.assertRaisesRegex(Exception, "does not support context parallelism"):
          initialize(ici_context_parallelism=2)

        with self.assertRaisesRegex(Exception, "does not support context parallelism"):
          initialize(ici_context_usp_ulysses_parallelism=2)

  def test_explicit_sharding_gemma4_decoder_support(self):
    """Both Gemma 4 decoders are accepted under explicit sharding."""
    for decoder_block in ("gemma4", "gemma4_small"):
      with self.subTest(decoder_block=decoder_block):
        config = pyconfig.initialize(
            [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
            skip_jax_distributed_system=True,
            shard_mode="explicit",
            decoder_block=decoder_block,
            # gemma4_small builds its stack in a Python loop; gemma4 accepts either.
            scan_layers=False,
        )
        self.assertEqual(config.decoder_block.value, decoder_block)

  def test_explicit_sharding_mistral_decoder_support(self):
    """The Mistral-family decoders that have been onboarded to explicit sharding are accepted."""
    for decoder_block in ("mistral", "mixtral"):
      with self.subTest(decoder_block=decoder_block):
        config = pyconfig.initialize(
            [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
            skip_jax_distributed_system=True,
            shard_mode="explicit",
            decoder_block=decoder_block,
        )
        self.assertEqual(config.decoder_block.value, decoder_block)

  def test_explicit_sharding_qwen2_decoder_support(self):
    """The Qwen2 decoder is accepted under explicit sharding."""
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        shard_mode="explicit",
        decoder_block="qwen2",
    )
    self.assertEqual(config.decoder_block.value, "qwen2")

  def test_explicit_sharding_hy4_decoder_support(self):
    """The Hy4 decoder is accepted under explicit sharding."""
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        shard_mode="explicit",
        model_name="hy4-preview",
    )
    self.assertEqual(config.decoder_block.value, "hy4")

  def test_explicit_sharding_llama4_decoder_support(self):
    """The Llama4 decoder is accepted by explicit sharding, but its vision encoder is not."""
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        shard_mode="explicit",
        decoder_block="llama4",
    )
    self.assertEqual(config.decoder_block.value, "llama4")

    # Only the text stack is onboarded; the Llama4 vision encoder is not.
    with self.assertRaisesRegex(Exception, "not supported with `use_multimodal`"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_mode="explicit",
          model_name="llama4-17b-16e",
          override_model_config=True,
          use_multimodal=True,
      )

  def test_explicit_sharding_kimi_k2_support(self):
    """Kimi-K2 runs on the deepseek decoder block, so it is accepted under explicit sharding."""
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        shard_mode="explicit",
        model_name="kimi-k2-1t",
    )
    self.assertEqual(config.decoder_block.value, "deepseek")

  def test_explicit_sharding_gpt_decoder_support(self):
    """The GPT-family decoders that have been onboarded to explicit sharding are accepted."""
    for decoder_block in ("gpt3", "gpt_oss"):
      with self.subTest(decoder_block=decoder_block):
        config = pyconfig.initialize(
            [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
            skip_jax_distributed_system=True,
            shard_mode="explicit",
            decoder_block=decoder_block,
        )
        self.assertEqual(config.decoder_block.value, decoder_block)

  def test_lm_head_weight_grad_in_kernel_order_default(self):
    """Left unset, the flag is on exactly where it can do something."""

    def resolve(**kwargs):
      return pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          **kwargs,
      ).lm_head_weight_grad_in_kernel_order

    # The transpose it removes only exists under explicit sharding, on an untied head.
    self.assertTrue(resolve(shard_mode="explicit"))
    self.assertFalse(resolve(shard_mode="auto"))
    self.assertFalse(resolve(shard_mode="explicit", logits_via_embedding=True))
    # Writing it out still wins over the default, in both directions.
    self.assertFalse(resolve(shard_mode="explicit", lm_head_weight_grad_in_kernel_order=False))
    self.assertTrue(resolve(shard_mode="auto", lm_head_weight_grad_in_kernel_order=True))
    # But asking for it on a tied head is still a hard error, not a silent no-op.
    with self.assertRaisesRegex(Exception, "only applies to the untied LM head"):
      resolve(shard_mode="explicit", logits_via_embedding=True, lm_head_weight_grad_in_kernel_order=True)

  def test_dense_weight_grad_in_kernel_order_default(self):
    """The in-loop counterpart follows the same rule, minus the tied-head carve-out."""

    def resolve(**kwargs):
      return pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          **kwargs,
      ).dense_weight_grad_in_kernel_order

    self.assertTrue(resolve(shard_mode="explicit"))
    self.assertFalse(resolve(shard_mode="auto"))
    # Unlike the LM head, every model has these projections, tied or not.
    self.assertTrue(resolve(shard_mode="explicit", logits_via_embedding=True))
    # Writing it out still wins over the default, in both directions.
    self.assertFalse(resolve(shard_mode="explicit", dense_weight_grad_in_kernel_order=False))
    self.assertTrue(resolve(shard_mode="auto", dense_weight_grad_in_kernel_order=True))

  def test_resolve_config_path(self):
    self.assertEqual(resolve_config_path("foo"), os.path.join("src", "foo"))
    self.assertEqual(resolve_config_path(__file__), __file__)

  def test_resolve_config_path_pip_install(self):
    """Simulates pip-installed env where cwd has no src/ folder."""
    orig = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
      try:
        os.chdir(tmpdir)
        result = resolve_config_path("src/maxtext/configs/base.yml")
        self.assertEqual(result, os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"))
        result = resolve_config_path("src/maxtext/configs/post_train/rl.yml")
        self.assertEqual(result, os.path.join(MAXTEXT_CONFIGS_DIR, "post_train/rl.yml"))
      finally:
        os.chdir(orig)

  def test_resolve_or_infer_config_accepts_yaml_suffix(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      for suffix in (".yml", ".yaml", ".YAML"):
        with self.subTest(suffix=suffix):
          config_path = os.path.join(tmpdir, f"model{suffix}")
          with open(config_path, "w", encoding="utf-8") as f:
            f.write("steps: 1\n")
          resolved, remaining = pyconfig._resolve_or_infer_config(  # pylint: disable=protected-access
              ["train.py", config_path, "steps=2"]
          )
          self.assertEqual(resolved, config_path)
          self.assertEqual(remaining, ["steps=2"])

  def test_config_file_mapping(self):
    for module, relative_path in _CONFIG_FILE_MAPPING.items():
      full_path = os.path.join(MAXTEXT_CONFIGS_DIR, relative_path)
      self.assertTrue(os.path.isfile(full_path), f"Default config for '{module}' not found at {full_path}")

  def test_module_from_path(self):
    import maxtext.trainers.pre_train.train as train_module  # pylint: disable=import-outside-toplevel

    module_file = train_module.__file__
    result = _module_from_path(module_file)
    self.assertEqual(result, "maxtext.trainers.pre_train.train")

  def test_train_import_without_tensorflow(self):
    """Verifies that importing the pre-training entrypoint does not require TensorFlow.

    This runs in a subprocess because TensorFlow may already be cached in the main process.
    The subprocess temporarily replaces Python's built-in import function with
    a wrapper that raises ``ModuleNotFoundError`` only for TensorFlow imports.
    A successful subprocess proves that ``train`` remains importable and sets
    ``_TF_AVAILABLE`` to False when TensorFlow is absent.
    """
    script = """
import builtins

# Save Python's real import function so non-TensorFlow imports continue to work.
original_import = builtins.__import__


def import_without_tensorflow(name, *args, **kwargs):
  if name == "tensorflow" or name.startswith("tensorflow."):
    raise ModuleNotFoundError("TensorFlow blocked by test")
  return original_import(name, *args, **kwargs)


# Simulate TensorFlow not being installed for the remainder of this subprocess.
builtins.__import__ = import_without_tensorflow

from maxtext.trainers.pre_train import train

assert train._TF_AVAILABLE is False
"""

    subprocess.run([sys.executable, "-c", script], check=True)

  def test_hlo_dump_module_names_none_coercion(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        dump_hlo_local_module_name=None,
        dump_hlo_module_name=None,
    )
    self.assertEqual(config.dump_hlo_local_module_name, "")
    self.assertEqual(config.dump_hlo_module_name, "")

  def test_unknown_module_falls_back_to_base_yml(self):
    """An unknown module should fall back to base.yml with a warning (not raise)."""
    config = pyconfig.initialize_pydantic(["/custom_rl/module.py", "run_name=test", "skip_jax_distributed_system=True"])
    self.assertEqual(config.run_name, "test")

  def test_identical_override_allowed(self):
    """Test that overriding a model config key with an identical value is allowed."""
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        model_name="qwen3-8b",
        override_model_config=False,
        tokenizer_type="huggingface",  # Defined as huggingface in qwen3-8b
    )
    self.assertEqual(config.tokenizer_type, "huggingface")

  def test_quote_single_element_regex_list_rewrites_and_logs(self):
    quote = pyconfig._quote_single_element_regex_list  # pylint: disable=protected-access
    cases = [
        (
            "nested_brackets",
            "student_params_to_update=[decoder/layers_(?:[013])/]",
            'student_params_to_update=["decoder/layers_(?:[013])/"]',
        ),
        ("comma_in_group", "k=[a(?:x,y)[1]]", 'k=["a(?:x,y)[1]"]'),
        ("comma_in_char_class", "k=[a[0,1]]", 'k=["a[0,1]"]'),
        ("escaped_comma", r"k=[a\,b[0]]", r'k=["a\\,b[0]"]'),
    ]
    for name, raw, expected in cases:
      with self.subTest(name=name):
        with self.assertLogs(pyconfig.logger, level="WARNING") as logs:
          self.assertEqual(quote(raw), expected)
        self.assertTrue(any("single quoted list element" in msg for msg in logs.output), logs.output)

  def test_quote_single_element_regex_list_leaves_valid_inputs_untouched(self):
    quote = pyconfig._quote_single_element_regex_list  # pylint: disable=protected-access
    for raw in ("k=[a, b]", 'k=["a[0]", "b"]', "k=[]", "k=[unclosed", "k=v", "no_equals"):
      with self.subTest(raw=raw):
        self.assertEqual(quote(raw), raw)

  def test_quote_single_element_regex_list_rejects_ambiguous_and_malformed_lists(self):
    quote = pyconfig._quote_single_element_regex_list  # pylint: disable=protected-access
    cases = [
        ("multi_element_brackets", "k=[a[0],b]"),
        ("unmatched_closing_paren", "k=[a)b[0],c]"),
        ("closing_paren_in_char_class", "k=[a[)]b,c]"),
        ("escaped_open_paren", r"k=[a\(b[0],c]"),
        ("already_quoted_missing_comma_double", 'k=["decoder/layers_0/" "decoder/layers_1/"]'),
        ("already_quoted_missing_comma_single", "k=['decoder/layers_0/' 'decoder/layers_1/']"),
    ]
    for name, raw in cases:
      with self.subTest(name=name):
        with self.assertLogs(pyconfig.logger, level="WARNING") as logs:
          self.assertEqual(quote(raw), raw)
        self.assertTrue(any("quote list elements explicitly" in msg for msg in logs.output), logs.output)

  def test_cli_regex_list_override(self):
    config = pyconfig.initialize(
        [
            os.path.join(MAXTEXT_PKG_DIR, "train.py"),
            get_test_config_path(),
            "student_params_to_update=[decoder/layers_(?:[013])/]",
        ],
        skip_jax_distributed_system=True,
    )
    self.assertEqual(config.student_params_to_update, ["decoder/layers_(?:[013])/"])

  def test_cli_multi_element_list_override(self):
    config = pyconfig.initialize(
        [
            os.path.join(MAXTEXT_PKG_DIR, "train.py"),
            get_test_config_path(),
            'student_params_to_update=["decoder/layers_0/", "decoder/layers_(?:[13])/"]',
        ],
        skip_jax_distributed_system=True,
    )
    self.assertEqual(config.student_params_to_update, ["decoder/layers_0/", "decoder/layers_(?:[13])/"])

  def test_cli_unquoted_multi_element_list_override_fails_with_hint(self):
    with self.assertLogs(pyconfig.logger, level="WARNING") as logs:
      with self.assertRaises(Exception):
        pyconfig.initialize(
            [
                os.path.join(MAXTEXT_PKG_DIR, "train.py"),
                get_test_config_path(),
                "student_params_to_update=[decoder/layers_0/,decoder/layers_[13]/]",
            ],
            skip_jax_distributed_system=True,
        )
    self.assertTrue(any("quote list elements explicitly" in msg for msg in logs.output), logs.output)

  def test_student_params_to_update_string_coerced_to_list(self):
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        student_params_to_update="decoder/layers_0/",
    )
    self.assertEqual(config.student_params_to_update, ["decoder/layers_0/"])

  def test_student_params_to_update_empty_cli_overrides(self):
    for override, expected in (("student_params_to_update=[]", []), ("student_params_to_update=", None)):
      with self.subTest(override=override):
        config = pyconfig.initialize(
            [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path(), override],
            skip_jax_distributed_system=True,
        )
        self.assertEqual(config.student_params_to_update, expected)

  def test_empty_checkpoint_paths_clear_non_empty_yaml_values(self):
    for field in ("load_parameters_path", "load_full_state_path"):
      with self.subTest(field=field), tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = os.path.join(tmpdir, f"{field}.yml")
        with open(cfg_path, "w", encoding="utf-8") as f:
          yaml.safe_dump({"base_config": get_test_config_path(), field: "gs://bucket/non_empty_ckpt"}, f)
        config = pyconfig.initialize(
            [os.path.join(MAXTEXT_PKG_DIR, "train.py"), cfg_path, f"{field}="],
            skip_jax_distributed_system=True,
        )
        self.assertEqual(getattr(config, field), "")

  def test_list_config_coercion(self):
    """Verifies that string/tuple inputs for list[str] config fields are coerced to lists."""
    # Case 1: Plain string (coerced to single-item list)
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        train_data_columns="messages",
    )
    self.assertEqual(config.train_data_columns, ["messages"])

    # Case 2: Stringified list literal
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        train_data_columns="['col1', 'col2']",
    )
    self.assertEqual(config.train_data_columns, ["col1", "col2"])

    # Case 3: Stringified list literal with whitespace
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        train_data_columns="[ 'col1' ,    'col2' ]",
    )
    self.assertEqual(config.train_data_columns, ["col1", "col2"])

    # Case 4: Stringified tuple literal
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        train_data_columns="('col1', 'col2')",
    )
    self.assertEqual(config.train_data_columns, ["col1", "col2"])

    # Case 5: Real tuple value (passed via kwargs)
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        train_data_columns=("col1", "col2"),
    )
    self.assertEqual(config.train_data_columns, ["col1", "col2"])

    # Case 6: Malformed stringified list (falls back to wrapping as single-item list)
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        train_data_columns="[malformed, list",
    )
    self.assertEqual(config.train_data_columns, ["[malformed, list"])

  def test_coerced_list_is_validated_successfully(self):
    """Verifies that a coerced list from pyconfig is successfully validated by the dataset pipeline."""
    # Simulate a user passing `train_data_columns=messages` on the CLI
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        train_data_columns="messages",
    )
    # Verify coercion to list was successful
    self.assertEqual(config.train_data_columns, ["messages"])

    # Verify that passing this coerced list to the SFT column validator passes without error (Scenario A)
    data_processing_utils.validate_and_configure_sft_columns(config.train_data_columns, None)

  def test_local_sa_flags_inherit_from_global_when_unset(self):
    """local_sa_* flags default to None and should inherit the corresponding sa_* value."""
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        sa_block_q=64,
        sa_block_kv=128,
        sa_block_kv_compute=192,
        sa_block_q_dkv=64,
        sa_block_kv_dkv=128,
        sa_block_kv_dkv_compute=192,
        sa_block_q_dq=64,
        sa_block_kv_dq=128,
        sa_use_fused_bwd_kernel=True,
        sa_q_layout="HEAD_DIM_MINOR",
        sa_k_layout="HEAD_DIM_MINOR",
        sa_v_layout="HEAD_DIM_MINOR",
        use_splash_scheduler=True,
    )
    self.assertEqual(config.local_sa_block_q, 64)
    self.assertEqual(config.local_sa_block_kv, 128)
    self.assertEqual(config.local_sa_block_kv_compute, 192)
    self.assertEqual(config.local_sa_block_q_dkv, 64)
    self.assertEqual(config.local_sa_block_kv_dkv, 128)
    self.assertEqual(config.local_sa_block_kv_dkv_compute, 192)
    self.assertEqual(config.local_sa_block_q_dq, 64)
    self.assertEqual(config.local_sa_block_kv_dq, 128)
    self.assertTrue(config.local_sa_use_fused_bwd_kernel)
    self.assertEqual(config.local_sa_q_layout, "HEAD_DIM_MINOR")
    self.assertEqual(config.local_sa_k_layout, "HEAD_DIM_MINOR")
    self.assertEqual(config.local_sa_v_layout, "HEAD_DIM_MINOR")
    self.assertTrue(config.local_use_splash_scheduler)

  def test_local_sa_flags_explicit_override(self):
    """Explicitly set local_sa_* flags should not be overridden by the global sa_* value."""
    config = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        sa_block_q=512,
        local_sa_block_q=64,
        sa_block_kv=512,
        local_sa_block_kv=128,
        sa_block_kv_compute=512,
        local_sa_block_kv_compute=192,
        sa_block_q_dkv=512,
        local_sa_block_q_dkv=64,
        sa_block_kv_dkv=512,
        local_sa_block_kv_dkv=128,
        sa_block_kv_dkv_compute=512,
        local_sa_block_kv_dkv_compute=192,
        sa_block_q_dq=512,
        local_sa_block_q_dq=64,
        sa_block_kv_dq=512,
        local_sa_block_kv_dq=128,
        sa_use_fused_bwd_kernel=False,
        local_sa_use_fused_bwd_kernel=True,
        sa_q_layout="HEAD_DIM_MINOR",
        local_sa_q_layout="SEQ_MINOR",
        sa_k_layout="HEAD_DIM_MINOR",
        local_sa_k_layout="SEQ_MINOR",
        sa_v_layout="HEAD_DIM_MINOR",
        local_sa_v_layout="SEQ_MINOR",
        use_splash_scheduler=True,
        local_use_splash_scheduler=False,
    )
    self.assertEqual(config.local_sa_block_q, 64)
    self.assertEqual(config.local_sa_block_kv, 128)
    self.assertEqual(config.local_sa_block_kv_compute, 192)
    self.assertEqual(config.local_sa_block_q_dkv, 64)
    self.assertEqual(config.local_sa_block_kv_dkv, 128)
    self.assertEqual(config.local_sa_block_kv_dkv_compute, 192)
    self.assertEqual(config.local_sa_block_q_dq, 64)
    self.assertEqual(config.local_sa_block_kv_dq, 128)
    self.assertTrue(config.local_sa_use_fused_bwd_kernel)
    self.assertEqual(config.local_sa_q_layout, "SEQ_MINOR")
    self.assertEqual(config.local_sa_k_layout, "SEQ_MINOR")
    self.assertEqual(config.local_sa_v_layout, "SEQ_MINOR")
    self.assertFalse(config.local_use_splash_scheduler)

  def test_sa_and_gmm_eval_flags_inherit_and_override(self):
    """eval_sa_* and eval_wi/wo_tile_fwd_* use base.yml defaults; eval_local_sa_* inherits from eval_sa_* when unset."""
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        sa_block_q=256,
        sa_block_kv=512,
        local_sa_block_q=64,
        sa_q_layout="SEQ_MINOR",
        local_sa_q_layout="HEAD_DIM_MINOR",
        wi_tile_fwd_batch_seq=256,
        wo_tile_fwd_embed_dim=2048,
    )
    self.assertEqual((cfg.eval_sa_block_q, cfg.eval_sa_block_kv, cfg.eval_local_sa_block_q), (512, 512, 512))
    self.assertEqual((cfg.eval_sa_q_layout, cfg.eval_local_sa_q_layout), ("HEAD_DIM_MINOR", "HEAD_DIM_MINOR"))
    self.assertEqual((cfg.eval_wi_tile_fwd_batch_seq, cfg.eval_wo_tile_fwd_embed_dim), (512, 1024))

    cfg_override = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        sa_block_q=256,
        eval_sa_block_q=1024,
        eval_sa_block_kv=2048,
        eval_local_sa_block_q=128,
        sa_q_layout="HEAD_DIM_MINOR",
        eval_sa_q_layout="SEQ_MINOR",
        wi_tile_fwd_batch_seq=256,
        eval_wi_tile_fwd_batch_seq=1024,
        eval_wo_tile_fwd_mlp_dim=4096,
    )
    self.assertEqual(
        (cfg_override.eval_sa_block_q, cfg_override.eval_local_sa_block_q, cfg_override.eval_local_sa_block_kv),
        (1024, 128, 2048),
    )
    self.assertEqual((cfg_override.eval_sa_q_layout, cfg_override.eval_local_sa_q_layout), ("SEQ_MINOR", "SEQ_MINOR"))
    self.assertEqual((cfg_override.eval_wi_tile_fwd_batch_seq, cfg_override.eval_wo_tile_fwd_mlp_dim), (1024, 4096))

  def test_eval_start_step_config(self):
    """Verifies that eval_start_step defaults to 0 and can be overridden via pyconfig."""
    config_default = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
    )
    self.assertEqual(config_default.eval_start_step, 0)

    config_override = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        eval_start_step=50,
    )
    self.assertEqual(config_override.eval_start_step, 50)

  def test_eval_start_step_negative_raises_error(self):
    """Verifies that eval_start_step < 0 raises a validation error."""
    with self.assertRaises((ValueError, Exception)):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          eval_start_step=-1,
      )

  # ------------------------------------------------------------------
  # Tests for infer_cp_axes / infer_ep_axes and EP rank flag disabling
  # ------------------------------------------------------------------

  def test_normalize_axes_basics(self):
    """_normalize_axes handles None, str, list, and empty list."""
    self.assertEqual(_normalize_axes(None), ())
    self.assertEqual(_normalize_axes("expert"), ("expert",))
    self.assertEqual(_normalize_axes(["a", "b"]), ("a", "b"))
    self.assertEqual(_normalize_axes([]), ())

  def test_moe_sharding_strategy_mutual_exclusivity(self):
    """Ensure that shard_exp_on_fsdp, use_2d_fsdp_sharding, and shard_embed_moe_on_fsdp are mutually exclusive."""

    def init_config(**kwargs):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          **kwargs,
      )

    with self.assertRaisesRegex(ValueError, "Only one of shard_exp_on_fsdp"):
      init_config(shard_exp_on_fsdp=True, use_2d_fsdp_sharding=True)

    with self.assertRaisesRegex(ValueError, "Only one of shard_exp_on_fsdp"):
      init_config(shard_exp_on_fsdp=True, shard_embed_moe_on_fsdp=True)

    with self.assertRaisesRegex(ValueError, "Only one of shard_exp_on_fsdp"):
      init_config(use_2d_fsdp_sharding=True, shard_embed_moe_on_fsdp=True)

  def test_ep_rank_1_raises_on_ep_flags(self):
    """When EP rank is 1 (no EP rules), setting EP-only flags must raise ValueError."""
    # No 'exp' rule -> infer_ep_axes returns () -> EP rank is 1.
    rules_no_ep = [["activation_length", ["context"]]]
    self.assertEqual(infer_ep_axes(rules_no_ep), ())

    # Each flag that must be disabled when EP rank == 1.
    ep_disabled_flags = {
        "use_random_routing": (False, True),
        "use_ragged_sort": (False, True),
        "ragged_buffer_factor": (-1.0, 2.0),
        "eval_ragged_buffer_factor": (-1.0, 2.0),
        "use_ring_of_experts": (False, True),
        "num_moe_emb_chunks": (0, 2),
    }
    for flag_name, (_, bad_value) in ep_disabled_flags.items():
      with self.subTest(flag=flag_name):
        with self.assertRaises(ValueError, msg=f"{flag_name}={bad_value} should raise when EP rank is 1"):
          pyconfig.initialize(
              [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
              skip_jax_distributed_system=True,
              **{flag_name: bad_value},
          )

  def test_cp_as_ep_infer_axes(self):
    """cp-as-ep: exp -> ['context', 'expert'], so ici_context_parallelism contributes to EP rank."""
    cp_as_ep_rules = [
        ["exp", ["context", "expert"]],
        ["activation_length", ["context"]],
    ]
    self.assertEqual(infer_ep_axes(cp_as_ep_rules), ("context", "expert"))
    # CP still inferred from activation_length
    self.assertEqual(infer_cp_axes(cp_as_ep_rules), ("context",))

  def test_tp_as_ep_infer_axes(self):
    """tp-as-ep: exp -> ['expert', 'tensor'], so ici_tensor_parallelism contributes to EP rank."""
    tp_as_ep_rules = [
        ["exp", ["expert", "tensor"]],
        ["activation_length", ["context"]],
    ]
    self.assertEqual(infer_ep_axes(tp_as_ep_rules), ("expert", "tensor"))

  def test_ep_as_cp_infer_axes(self):
    """ep-as-cp: activation_length -> ['expert'], exp -> 'expert'. Expert axis serves both CP and EP."""
    ep_as_cp_rules = [
        ["activation_length", ["expert"]],
        ["exp", "expert"],
    ]
    self.assertEqual(infer_cp_axes(ep_as_cp_rules), ("expert",))
    self.assertEqual(infer_ep_axes(ep_as_cp_rules), ("expert",))

  def test_moe_fsdp_qwag_sharding_validation(self):
    """Tests validation of the QWAG flags."""
    with self.assertRaises(ValueError):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_embed_moe_on_fsdp=True,
          quantization="",
      )

    with self.assertRaises(ValueError):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_embed_moe_on_fsdp=True,
          quantization="int8",
          weight_quantization_calibration_method="rms,2.0",
      )

    # These should not raise: fixed (static) and absmax (dynamic QWAG) weight calibration.
    for method in ("fixed,-1,1", "absmax"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_embed_moe_on_fsdp=True,
          quantization="fp8_full",
          use_qwix_quantization=True,
          use_tokamax_gmm=True,
          weight_quantization_calibration_method=method,
      )

    # shard_exp_on_fsdp: unquantized (XLA all-gather fallback) and dynamic QWAG should not raise.
    for quantization in ("", "fp8_full"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_exp_on_fsdp=True,
          quantization=quantization,
          use_qwix_quantization=True,
          use_tokamax_gmm=True,
          weight_quantization_calibration_method="absmax",
      )

    # Without tokamax: warns and falls back to the XLA all-gather.
    with mock.patch.object(pyconfig.types.max_logging, "warning") as mock_warning:
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_exp_on_fsdp=True,
          quantization="fp8_full",
          use_qwix_quantization=True,
          use_tokamax_gmm=False,
          weight_quantization_calibration_method="absmax",
      )
    mock_warning.assert_any_call("shard_exp_on_fsdp QWAG needs use_tokamax_gmm=True; using the XLA all-gather.")

    with self.assertRaisesRegex(ValueError, "shard_embed_moe_on_fsdp QWAG .*does not support prefetch_fsdp_weights"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_embed_moe_on_fsdp=True,
          quantization="fp8_full",
          use_qwix_quantization=True,
          use_tokamax_gmm=True,
          weight_quantization_calibration_method="fixed,-224,224",
          prefetch_fsdp_weights=True,
      )

    # One config hitting every dynamic-QWAG rejection.
    with self.assertRaisesRegex(
        ValueError,
        "shard_exp_on_fsdp with absmax weight calibration does not support use_batch_split_schedule, "
        "num_moe_emb_chunks > 0, moe_use_fused_gmm3d, per_expert_channel with moe_flat_fsdp_weights, "
        "per_expert_channel with use_gmm_v2=False, per_expert_channel with use_ring_of_experts",
    ):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          shard_exp_on_fsdp=True,
          quantization="fp8_full",
          use_qwix_quantization=True,
          use_tokamax_gmm=True,
          weight_quantization_calibration_method="absmax",
          moe_weight_quantization_granularity="per_expert_channel",
          use_batch_split_schedule=True,
          num_moe_emb_chunks=1,
          moe_use_fused_gmm3d=True,
          moe_flat_fsdp_weights=True,
          use_ring_of_experts=True,
      )

  def test_base_yml_types_parity(self):
    """Verifies that types.MaxTextConfig() defaults match MaxTextConfig(**base_yaml)."""
    base_yml_path = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    with open(base_yml_path, "r", encoding="utf-8") as f:
      base_yaml = yaml.safe_load(f)

    # 1. Ensure all base.yml keys exist in types.py
    pydantic_fields = pyconfig.types.MaxTextConfig.model_fields
    for key in base_yaml.keys():
      if key == "base_config":
        continue
      self.assertIn(
          key,
          pydantic_fields,
          f"Key '{key}' from base.yml is missing in types.MaxTextConfig",
      )

    # Clean YAML dictionary (normalize string 'none' to None)
    clean_yaml = {}
    for k, v in base_yaml.items():
      if k in ("base_config", "run_name"):
        continue
      if isinstance(v, str) and v.lower() == "none":
        clean_yaml[k] = None
      elif k == "tokenizer_path" and v == "":
        clean_yaml[k] = None
      else:
        clean_yaml[k] = v

    # 2. Instantiate MaxTextConfig with pure defaults vs cleaned base.yml.
    # Note: MaxTextConfig.__init__ sets os.environ["XLA_FLAGS"] as a side-effect during validation,
    # so we clean it up between instantiations to ensure identical test conditions.
    orig_xla_flags = os.environ.pop("XLA_FLAGS", None)
    try:
      cfg_defaults = pyconfig.types.MaxTextConfig(run_name="parity_test_run")
      os.environ.pop("XLA_FLAGS", None)
      cfg_from_yaml = pyconfig.types.MaxTextConfig(run_name="parity_test_run", **clean_yaml)
    finally:
      if orig_xla_flags is not None:
        os.environ["XLA_FLAGS"] = orig_xla_flags
      else:
        os.environ.pop("XLA_FLAGS", None)

    for field_name in pydantic_fields.keys():
      if field_name in pyconfig.types.DerivedValues.model_fields:
        continue

      val_default = getattr(cfg_defaults, field_name)
      val_yaml = getattr(cfg_from_yaml, field_name)

      # Treat None and "" as semantically equivalent for unset optional string/path fields
      if (val_default is None and val_yaml == "") or (val_default == "" and val_yaml is None):
        continue

      self.assertEqual(
          val_default,
          val_yaml,
          f"Default value mismatch for field '{field_name}': types.py default={val_default} vs base.yml={val_yaml}",
      )

  def test_rollout_weight_dtype_defaults_to_weight_dtype_and_accepts_override(self):
    cfg_default = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        weight_dtype="float32",
    )
    self.assertEqual(cfg_default.weight_dtype, jnp.float32)
    self.assertEqual(cfg_default.rollout_weight_dtype, jnp.float32)

    cfg_override = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        weight_dtype="float32",
        rollout_weight_dtype="bfloat16",
    )
    self.assertEqual(cfg_override.weight_dtype, jnp.float32)
    self.assertEqual(cfg_override.rollout_weight_dtype, jnp.bfloat16)

  def test_goodput_disabled_by_default_in_test_runners_with_explicit_overrides(self):
    """Verifies Goodput defaults to True in production and False inside test runners unless overridden."""
    # 1. Production default (outside test runners): enabled by default from base.yml,
    # even when `unittest` is transitively imported in sys.modules (e.g. via unittest.mock).
    with mock.patch.object(pyconfig, "_is_running_in_test", return_value=False):
      cfg_prod = pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")],
          skip_jax_distributed_system=True,
      )
      self.assertTrue(cfg_prod.enable_goodput_recording)
      self.assertTrue(cfg_prod.monitor_goodput)

    # 2. Default inside test runner: disabled even when loading base.yml directly.
    cfg_default = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")],
        skip_jax_distributed_system=True,
    )
    self.assertFalse(cfg_default.enable_goodput_recording)
    self.assertFalse(cfg_default.monitor_goodput)

    # 3. Explicit kwargs override enables Goodput inside test runner.
    cfg_kwargs = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        enable_goodput_recording=True,
        monitor_goodput=True,
    )
    self.assertTrue(cfg_kwargs.enable_goodput_recording)
    self.assertTrue(cfg_kwargs.monitor_goodput)

    # 4. Explicit CLI override enables Goodput inside test runner.
    cfg_cli = pyconfig.initialize(
        [
            os.path.join(MAXTEXT_PKG_DIR, "train.py"),
            get_test_config_path(),
            "enable_goodput_recording=True",
            "monitor_goodput=True",
        ],
        skip_jax_distributed_system=True,
    )
    self.assertTrue(cfg_cli.enable_goodput_recording)
    self.assertTrue(cfg_cli.monitor_goodput)

    # 5. Explicit M_* environment variable override enables Goodput inside test runner.
    orig_rec = os.environ.get("M_ENABLE_GOODPUT_RECORDING")
    orig_mon = os.environ.get("M_MONITOR_GOODPUT")
    try:
      os.environ["M_ENABLE_GOODPUT_RECORDING"] = "true"
      os.environ["M_MONITOR_GOODPUT"] = "true"
      cfg_env = pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
      )
      self.assertTrue(cfg_env.enable_goodput_recording)
      self.assertTrue(cfg_env.monitor_goodput)
    finally:
      if orig_rec is None:
        os.environ.pop("M_ENABLE_GOODPUT_RECORDING", None)
      else:
        os.environ["M_ENABLE_GOODPUT_RECORDING"] = orig_rec
      if orig_mon is None:
        os.environ.pop("M_MONITOR_GOODPUT", None)
      else:
        os.environ["M_MONITOR_GOODPUT"] = orig_mon

    # 6. Explicit child YAML override preserves Goodput settings inside test runner.
    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as tmp_yml:
      base_yml_path = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
      tmp_yml.write(f"base_config: {base_yml_path}\nenable_goodput_recording: true\nmonitor_goodput: true\n")
      tmp_yml_path = tmp_yml.name
    try:
      cfg_yaml = pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), tmp_yml_path],
          skip_jax_distributed_system=True,
      )
      self.assertTrue(cfg_yaml.enable_goodput_recording)
      self.assertTrue(cfg_yaml.monitor_goodput)
    finally:
      os.remove(tmp_yml_path)

  def test_offline_grpo_config_validation(self):
    """Offline GRPO rejects packing=True and enable_data_shuffling=True, and exposes shaping defaults."""
    with self.assertRaisesRegex(ValueError, "packing=False"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
          packing=True,
          enable_data_shuffling=False,
      )
    with self.assertRaisesRegex(ValueError, "enable_data_shuffling=False"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
          packing=False,
          enable_data_shuffling=True,
      )
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
        packing=False,
        enable_data_shuffling=False,
    )
    self.assertTrue(cfg.distill_grpo_pos_only_kl)
    self.assertTrue(cfg.distill_grpo_seq_norm)
    self.assertEqual(cfg.distill_grpo_neg_tail_tokens, 128)
    self.assertEqual(cfg.distill_grpo_stop_token_ids, [])

  def test_offline_grpo_rl_config_validation(self):
    """RLConfig runs the same offline GRPO validation and MoE float32_gate_logits promotion."""
    with self.subTest(name="rejects_packing"):
      with self.assertRaisesRegex(ValueError, "packing=False"):
        types.RLConfig(
            run_name="rl_grpo_test",
            model_name="qwen3-4b",
            distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
            packing=True,
            enable_data_shuffling=False,
        )
    with self.subTest(name="rejects_shuffling"):
      with self.assertRaisesRegex(ValueError, "enable_data_shuffling=False"):
        types.RLConfig(
            run_name="rl_grpo_test",
            model_name="qwen3-4b",
            distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
            packing=False,
            enable_data_shuffling=True,
        )
    with self.subTest(name="promotes_moe_float32_gate_logits"):
      rl_cfg = types.RLConfig(
          run_name="rl_grpo_moe_test",
          model_name="qwen3-4b",
          distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
          packing=False,
          enable_data_shuffling=False,
          num_experts=4,
          num_experts_per_tok=2,
          float32_gate_logits=False,
      )
      self.assertTrue(rl_cfg.float32_gate_logits)

  def test_offline_grpo_forces_float32_router_logits_for_moe(self):
    """Offline GRPO on MoE forces fp32 router logits and rejects conflicting quantize_router_proj=True."""
    moe_kwargs = {
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "base_mlp_dim": 32,
        "base_moe_mlp_dim": 32,
        "packing": False,
        "enable_data_shuffling": False,
    }
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
        float32_gate_logits=False,
        **moe_kwargs,
    )
    self.assertTrue(cfg.float32_gate_logits)
    # Conflicting router quantization fails loudly with an offline-GRPO-specific error.
    with self.assertRaisesRegex(ValueError, "quantize_router_proj=False"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
          float32_gate_logits=False,
          quantization="fp8",
          use_qwix_quantization=True,
          quantize_router_proj=True,
          **moe_kwargs,
      )
    # Without offline GRPO the user setting is preserved.
    cfg_no_grpo = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        float32_gate_logits=False,
        **moe_kwargs,
    )
    self.assertFalse(cfg_no_grpo.float32_gate_logits)
    # Dense models are unaffected.
    cfg_dense = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        distill_offline_grpo_advantages_path="gs://bucket/adv.npy",
        float32_gate_logits=False,
        packing=False,
        enable_data_shuffling=False,
    )
    self.assertFalse(cfg_dense.float32_gate_logits)

  def test_weight_sparsity_experts_only_layers_valid(self):
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        num_experts=4,
        num_experts_per_tok=2,
        base_mlp_dim=32,
        base_moe_mlp_dim=32,
        base_num_decoder_layers=4,
        scan_layers=False,
        use_qwix_quantization=True,
        weight_sparsity_n=1,
        weight_sparsity_m=4,
        weight_sparsity_layers="0-1",
        weight_sparsity_experts_only_layers="2-3",
    )
    with self.subTest(name="whole_layers"):
      self.assertEqual(cfg.weight_sparsity_layers, "0-1")
    with self.subTest(name="experts_only_layers"):
      self.assertEqual(cfg.weight_sparsity_experts_only_layers, "2-3")

  def test_weight_sparsity_experts_only_layers_overlap_rejected(self):
    with self.assertRaisesRegex(ValueError, "must be disjoint"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          num_experts=4,
          num_experts_per_tok=2,
          base_mlp_dim=32,
          base_moe_mlp_dim=32,
          base_num_decoder_layers=4,
          scan_layers=False,
          use_qwix_quantization=True,
          weight_sparsity_n=1,
          weight_sparsity_m=4,
          weight_sparsity_layers="0-2",
          weight_sparsity_experts_only_layers="2-3",
      )

  def test_weight_sparsity_experts_only_layers_dense_model_rejected(self):
    with self.assertRaisesRegex(ValueError, "num_experts > 1"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          base_num_decoder_layers=4,
          scan_layers=False,
          use_qwix_quantization=True,
          weight_sparsity_n=1,
          weight_sparsity_m=4,
          weight_sparsity_experts_only_layers="0-1",
      )

  def test_resolve_model_config_path_priority_and_fallback(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      pkg_dir = os.path.join(tmpdir, "pkg_configs")
      parent_dir = os.path.join(tmpdir, "custom_configs")
      sub_dir = os.path.join(parent_dir, "post_train")
      config_path = os.path.join(sub_dir, "sft.yml")
      os.makedirs(sub_dir, exist_ok=True)

      # 1. Missing everywhere -> returns default package active path with is_deprecated=False.
      resolved, is_deprecated = resolve_model_config_path(config_path, "gemma-2b", configs_dir=pkg_dir)
      self.assertEqual(resolved, os.path.join(pkg_dir, "models", "gemma-2b.yml"))
      self.assertFalse(is_deprecated)

      # 2. Package deprecated fallback.
      pkg_deprecated = os.path.join(pkg_dir, "models", "deprecated", "gemma-2b.yml")
      os.makedirs(os.path.dirname(pkg_deprecated), exist_ok=True)
      with open(pkg_deprecated, "w", encoding="utf-8") as f:
        f.write("base_emb_dim: 2048\n")
      resolved, is_deprecated = resolve_model_config_path(config_path, "gemma-2b", configs_dir=pkg_dir)
      self.assertEqual(resolved, pkg_deprecated)
      self.assertTrue(is_deprecated)

      # 3. Parent deprecated takes precedence over package deprecated.
      parent_deprecated = os.path.join(parent_dir, "models", "deprecated", "gemma-2b.yml")
      os.makedirs(os.path.dirname(parent_deprecated), exist_ok=True)
      with open(parent_deprecated, "w", encoding="utf-8") as f:
        f.write("base_emb_dim: 2048\n")
      resolved, is_deprecated = resolve_model_config_path(config_path, "gemma-2b", configs_dir=pkg_dir)
      self.assertEqual(resolved, parent_deprecated)
      self.assertTrue(is_deprecated)

      # 4. Active package model always takes precedence over any deprecated path.
      pkg_active = os.path.join(pkg_dir, "models", "gemma-2b.yml")
      with open(pkg_active, "w", encoding="utf-8") as f:
        f.write("base_emb_dim: 2048\n")
      resolved, is_deprecated = resolve_model_config_path(config_path, "gemma-2b", configs_dir=pkg_dir)
      self.assertEqual(resolved, pkg_active)
      self.assertFalse(is_deprecated)

  def test_deprecated_model_config_fallback_and_active_precedence(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      for cfg_filename in ("base.yml", "decoupled_base_test.yml"):
        shutil.copyfile(
            os.path.join(MAXTEXT_CONFIGS_DIR, cfg_filename),
            os.path.join(tmpdir, cfg_filename),
        )

      test_cfg_basename = os.path.basename(get_test_config_path())
      tmp_test_cfg = os.path.join(tmpdir, test_cfg_basename)
      nested_dir = os.path.join(tmpdir, "post_train")
      os.makedirs(nested_dir, exist_ok=True)
      nested_cfg = os.path.join(nested_dir, "nested_test.yml")
      with open(nested_cfg, "w", encoding="utf-8") as f:
        f.write(f"base_config: ../{test_cfg_basename}\n")

      active_models_dir = os.path.join(tmpdir, "models")
      deprecated_models_dir = os.path.join(active_models_dir, "deprecated")
      os.makedirs(deprecated_models_dir, exist_ok=True)

      # Place gemma-2b ONLY in models/deprecated/.
      shutil.copyfile(
          os.path.join(MAXTEXT_CONFIGS_DIR, "models", "deprecated", "gemma-2b.yml"),
          os.path.join(deprecated_models_dir, "gemma-2b.yml"),
      )

      # Place qwen3-0.6b in BOTH active models/ and models/deprecated/ (with sentinel dim).
      shutil.copyfile(
          os.path.join(MAXTEXT_CONFIGS_DIR, "models", "qwen3-0.6b.yml"),
          os.path.join(active_models_dir, "qwen3-0.6b.yml"),
      )
      with open(os.path.join(deprecated_models_dir, "qwen3-0.6b.yml"), "w", encoding="utf-8") as f:
        f.write("base_emb_dim: 99999\n")

      with mock.patch.object(pyconfig, "_DEFAULT_CONFIGS_DIR", tmpdir):
        with warnings.catch_warnings(record=True) as caught:
          warnings.simplefilter("always", DeprecationWarning)
          cfg_deprecated = pyconfig.initialize(
              [os.path.join(MAXTEXT_PKG_DIR, "train.py"), tmp_test_cfg],
              skip_jax_distributed_system=True,
              model_name="gemma-2b",
          )
        self.assertEqual(cfg_deprecated.base_emb_dim, 2048)
        dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning) and "gemma-2b" in str(w.message)]
        self.assertEqual(len(dep_warnings), 1)
        self.assertIn("MaxText Model Lifecycle Policy", str(dep_warnings[0].message))
        self.assertEqual(os.path.realpath(dep_warnings[0].filename), os.path.realpath(__file__))

        with warnings.catch_warnings(record=True) as caught_nested:
          warnings.simplefilter("always", DeprecationWarning)
          cfg_nested = pyconfig.initialize_pydantic(
              [os.path.join(MAXTEXT_PKG_DIR, "train.py"), nested_cfg],
              skip_jax_distributed_system=True,
              model_name="gemma-2b",
          )
        self.assertEqual(cfg_nested.base_emb_dim, 2048)
        nested_dep_warnings = [
            w for w in caught_nested if issubclass(w.category, DeprecationWarning) and "gemma-2b" in str(w.message)
        ]
        self.assertEqual(len(nested_dep_warnings), 1)
        self.assertEqual(os.path.realpath(nested_dep_warnings[0].filename), os.path.realpath(__file__))

        with warnings.catch_warnings(record=True) as caught_active:
          warnings.simplefilter("always", DeprecationWarning)
          cfg_active = pyconfig.initialize(
              [os.path.join(MAXTEXT_PKG_DIR, "train.py"), tmp_test_cfg],
              skip_jax_distributed_system=True,
              model_name="qwen3-0.6b",
          )
        self.assertEqual(cfg_active.base_emb_dim, 1024)
        active_dep_warnings = [
            w for w in caught_active if issubclass(w.category, DeprecationWarning) and "qwen3-0.6b" in str(w.message)
        ]
        self.assertEqual(len(active_dep_warnings), 0)

  def test_glm5_configs_and_prune_shared_indexers_resolution(self):
    """Verifies GLM-5.1 and GLM-5.2 config loading and tri-state prune_shared_indexers resolution."""
    base_args = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()]

    cfg_51_scan = pyconfig.initialize(
        base_args,
        skip_jax_distributed_system=True,
        model_name="glm5.1-744b",
        override_model_config=True,
        scan_layers=True,
        routed_bias_update_rate=1e-3,
    )
    self.assertEqual(cfg_51_scan.decoder_block, DecoderBlockType.GLM5)
    self.assertFalse(cfg_51_scan.use_index_share)
    self.assertFalse(cfg_51_scan.prune_shared_indexers)
    self.assertTrue(cfg_51_scan.use_indexer)
    self.assertTrue(cfg_51_scan.indexer_rope_interleave)
    self.assertTrue(cfg_51_scan.float32_gate_logits)
    self.assertTrue(cfg_51_scan.rope_direct_position_freqs)
    self.assertEqual(cfg_51_scan.num_decoder_layers, 78)
    self.assertEqual(cfg_51_scan.first_num_dense_layers, 3)

    cfg_51_unscan = pyconfig.initialize(
        base_args,
        skip_jax_distributed_system=True,
        model_name="glm5.1-744b",
        override_model_config=True,
        scan_layers=False,
    )
    self.assertFalse(cfg_51_unscan.prune_shared_indexers)

    cfg_52_scan = pyconfig.initialize(
        base_args,
        skip_jax_distributed_system=True,
        model_name="glm5.2-744b",
        override_model_config=True,
        scan_layers=True,
    )
    self.assertEqual(cfg_52_scan.decoder_block, DecoderBlockType.GLM5)
    self.assertTrue(cfg_52_scan.use_index_share)
    self.assertFalse(cfg_52_scan.prune_shared_indexers)
    self.assertEqual(len(cfg_52_scan.index_share_pattern), 78)

    cfg_52_unscan = pyconfig.initialize(
        base_args,
        skip_jax_distributed_system=True,
        model_name="glm5.2-744b",
        override_model_config=True,
        scan_layers=False,
    )
    self.assertTrue(cfg_52_unscan.prune_shared_indexers)

    cfg_52_unscan_keep = pyconfig.initialize(
        base_args,
        skip_jax_distributed_system=True,
        model_name="glm5.2-744b",
        override_model_config=True,
        scan_layers=False,
        prune_shared_indexers=False,
    )
    self.assertFalse(cfg_52_unscan_keep.prune_shared_indexers)

  def test_use_fast_index_share_mask_defaults_and_overrides(self):
    """Verifies use_fast_index_share_mask defaults in base/glm5.1/glm5.2 and CLI override behavior."""
    base_args = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()]
    rl_args = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), os.path.join(MAXTEXT_CONFIGS_DIR, "post_train/rl.yml")]

    cfg_base = pyconfig.initialize(base_args, skip_jax_distributed_system=True)
    self.assertFalse(cfg_base.use_fast_index_share_mask)

    cfg_51 = pyconfig.initialize(
        base_args, skip_jax_distributed_system=True, model_name="glm5.1-744b", override_model_config=True
    )
    self.assertFalse(cfg_51.use_fast_index_share_mask)

    cfg_52 = pyconfig.initialize(
        base_args, skip_jax_distributed_system=True, model_name="glm5.2-744b", override_model_config=True
    )
    self.assertTrue(cfg_52.use_fast_index_share_mask)

    cfg_52_off = pyconfig.initialize(
        base_args,
        skip_jax_distributed_system=True,
        model_name="glm5.2-744b",
        override_model_config=True,
        use_fast_index_share_mask=False,
    )
    self.assertFalse(cfg_52_off.use_fast_index_share_mask)

    cfg_51_share_on = pyconfig.initialize(
        base_args,
        skip_jax_distributed_system=True,
        model_name="glm5.1-744b",
        override_model_config=True,
        use_index_share=True,
        index_share_pattern="FS",
        use_fast_index_share_mask=True,
    )
    self.assertTrue(cfg_51_share_on.use_index_share)
    self.assertTrue(cfg_51_share_on.use_fast_index_share_mask)

    # Non-TPU hardware configs keep glm5.2-744b loadable (runtime falls back to scatter_topk_mask off TPU).
    for hw in ("cpu", "gpu"):
      with self.subTest(hardware=hw):
        cfg_52_non_tpu = pyconfig.initialize(
            base_args,
            skip_jax_distributed_system=True,
            model_name="glm5.2-744b",
            override_model_config=True,
            hardware=hw,
        )
        self.assertEqual(cfg_52_non_tpu.hardware, hw)
        self.assertTrue(cfg_52_non_tpu.use_fast_index_share_mask)

    cfg_rl_52 = pyconfig.initialize(
        rl_args,
        config_class=pyconfig.types.RLConfig,
        skip_jax_distributed_system=True,
        model_name="glm5.2-744b",
        override_model_config=True,
        tokenizer_path="tests/assets/tokenizers/tokenizer.llama2",
    )
    self.assertTrue(cfg_rl_52.use_fast_index_share_mask)

    cfg_rl_52_off = pyconfig.initialize(
        rl_args,
        config_class=pyconfig.types.RLConfig,
        skip_jax_distributed_system=True,
        model_name="glm5.2-744b",
        override_model_config=True,
        use_fast_index_share_mask=False,
        tokenizer_path="tests/assets/tokenizers/tokenizer.llama2",
    )
    self.assertFalse(cfg_rl_52_off.use_fast_index_share_mask)

  def test_glm5_index_share_fast_fail_validations(self):
    """Verifies every fast-fail ValueError invariant for GLM-5 and IndexShare."""
    base_args = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()]

    def init_glm52(**overrides):
      return pyconfig.initialize(
          base_args,
          skip_jax_distributed_system=True,
          model_name="glm5.2-744b",
          override_model_config=True,
          **overrides,
      )

    with self.assertRaisesRegex(ValueError, "prune_shared_indexers=True` is incompatible with `scan_layers=True`"):
      init_glm52(scan_layers=True, prune_shared_indexers=True)

    stack_err_regex = (
        r"prune_shared_indexers=True` is incompatible with `stack_prefill_result_cache=True`"
        r".*IndexerKVCache_0.*prune_shared_indexers=False"
    )
    # Explicit prune_shared_indexers=True + stack_prefill_result_cache=True must fail fast.
    with self.assertRaisesRegex(ValueError, stack_err_regex):
      init_glm52(scan_layers=False, prune_shared_indexers=True, stack_prefill_result_cache=True)

    # Default prune_shared_indexers=None resolves to True when use_index_share=True and scan_layers=False.
    with self.assertRaisesRegex(ValueError, stack_err_regex):
      init_glm52(scan_layers=False, stack_prefill_result_cache=True)

    # Retaining Shared-layer indexers (prune_shared_indexers=False) allows stacking prefill caches cleanly.
    cfg_unscan_stacked = init_glm52(
        scan_layers=False,
        prune_shared_indexers=False,
        stack_prefill_result_cache=True,
    )
    self.assertTrue(cfg_unscan_stacked.use_index_share)
    self.assertFalse(cfg_unscan_stacked.scan_layers)
    self.assertFalse(cfg_unscan_stacked.prune_shared_indexers)
    self.assertTrue(cfg_unscan_stacked.stack_prefill_result_cache)

    # Scanned layers resolve prune_shared_indexers=False by default and also allow stack_prefill_result_cache=True.
    cfg_scan_stacked = init_glm52(scan_layers=True, stack_prefill_result_cache=True)
    self.assertFalse(cfg_scan_stacked.prune_shared_indexers)
    self.assertTrue(cfg_scan_stacked.stack_prefill_result_cache)

    with self.assertRaisesRegex(ValueError, "mhc_expansion_rate > 1"):
      pyconfig.initialize(
          base_args,
          skip_jax_distributed_system=True,
          model_name="glm5.1-744b",
          override_model_config=True,
          mhc_expansion_rate=2,
      )

    with self.assertRaisesRegex(ValueError, "mhc_expansion_rate > 1"):
      init_glm52(mhc_expansion_rate=2)

    with self.assertRaisesRegex(ValueError, "requires `use_indexer=True`"):
      init_glm52(use_indexer=False)

    with self.assertRaisesRegex(ValueError, "requires `decoder_block='glm5'`"):
      init_glm52(decoder_block="deepseek")

    with self.assertRaisesRegex(ValueError, "requires `attention_type='mla'`"):
      init_glm52(attention_type="global")

    with self.assertRaisesRegex(ValueError, "requires `indexer_topk > 0`"):
      init_glm52(indexer_topk=0)

    for bad_attn in ("vllm_rpa", "vllm_batched_rpa"):
      with self.subTest(attention=bad_attn):
        with self.assertRaisesRegex(ValueError, "not supported with `attention="):
          init_glm52(attention=bad_attn)

    with self.assertRaisesRegex(ValueError, "not supported with pipeline parallelism"):
      init_glm52(ici_pipeline_parallelism=2)

    with self.assertRaisesRegex(ValueError, "not supported with pipeline parallelism"):
      init_glm52(dcn_pipeline_parallelism=2)

    with self.assertRaisesRegex(ValueError, "not supported with `engram_layers`"):
      init_glm52(engram_layers=[0])

    with self.assertRaisesRegex(ValueError, "not supported with `use_batch_split_schedule=True`"):
      init_glm52(use_batch_split_schedule=True)

    with self.assertRaisesRegex(ValueError, "must evenly divide"):
      init_glm52(index_share_pattern="FSSS")

    with self.assertRaisesRegex(ValueError, "First layer \\(Layer 0\\) must always be 'F'"):
      init_glm52(base_num_decoder_layers=4, first_num_dense_layers=1, index_share_pattern="SFFF")

    fast_mask_err = r"`use_fast_index_share_mask=True` requires `use_index_share=True`"
    with self.assertRaisesRegex(ValueError, fast_mask_err):
      pyconfig.initialize(
          base_args,
          skip_jax_distributed_system=True,
          model_name="glm5.1-744b",
          override_model_config=True,
          use_fast_index_share_mask=True,
      )

    with self.assertRaisesRegex(ValueError, fast_mask_err):
      init_glm52(use_index_share=False)

    cfg_52_no_share = init_glm52(use_index_share=False, use_fast_index_share_mask=False)
    self.assertFalse(cfg_52_no_share.use_index_share)
    self.assertFalse(cfg_52_no_share.use_fast_index_share_mask)

    rl_args = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), os.path.join(MAXTEXT_CONFIGS_DIR, "post_train/rl.yml")]
    with self.assertRaisesRegex(ValueError, fast_mask_err):
      pyconfig.initialize(
          rl_args,
          config_class=pyconfig.types.RLConfig,
          skip_jax_distributed_system=True,
          model_name="glm5.1-744b",
          override_model_config=True,
          use_fast_index_share_mask=True,
          tokenizer_path="tests/assets/tokenizers/tokenizer.llama2",
      )

  def test_glm5_explicit_sharding_fast_fail(self):
    """Verifies `shard_mode='explicit'` fails fast for GLM-5 and IndexShare across MaxTextConfig and RLConfig."""
    base_args = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()]
    rl_args = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), os.path.join(MAXTEXT_CONFIGS_DIR, "post_train/rl.yml")]

    for model_name in ("glm5.1-744b", "glm5.2-744b"):
      with self.subTest(config_class="MaxTextConfig", model_name=model_name):
        with self.assertRaisesRegex(ValueError, "shard_mode='explicit'` is not supported"):
          pyconfig.initialize(
              base_args,
              skip_jax_distributed_system=True,
              model_name=model_name,
              override_model_config=True,
              shard_mode="explicit",
          )

      with self.subTest(config_class="RLConfig", model_name=model_name):
        with self.assertRaisesRegex(ValueError, "shard_mode='explicit'` is not supported"):
          pyconfig.initialize(
              rl_args,
              config_class=pyconfig.types.RLConfig,
              skip_jax_distributed_system=True,
              model_name=model_name,
              override_model_config=True,
              shard_mode="explicit",
              tokenizer_path="tests/assets/tokenizers/tokenizer.llama2",
          )

  def test_rl_config_routed_bias_update_rate_validation(self):
    """Verifies RLConfig allows loss-free load balancing for DeepSeek/GLM5 and rejects unsupported decoder blocks."""
    rl_args = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), os.path.join(MAXTEXT_CONFIGS_DIR, "post_train/rl.yml")]
    tok_path = "tests/assets/tokenizers/tokenizer.llama2"

    for model_name in ("glm5.2-744b", "glm5.1-744b", "deepseek3-671b", "deepseek4-284b"):
      with self.subTest(supported_model=model_name):
        cfg = pyconfig.initialize_pydantic(
            rl_args,
            config_class=pyconfig.types.RLConfig,
            skip_jax_distributed_system=True,
            model_name=model_name,
            override_model_config=True,
            routed_bias=True,
            routed_bias_update_rate=1e-3,
            tokenizer_path=tok_path,
        )
        self.assertTrue(cfg.routed_bias)
        self.assertEqual(cfg.routed_bias_update_rate, 1e-3)

    # Static routed_bias=True with routed_bias_update_rate=0.0 remains allowed on non-DeepSeek/GLM models.
    cfg_static = pyconfig.initialize_pydantic(
        rl_args,
        config_class=pyconfig.types.RLConfig,
        skip_jax_distributed_system=True,
        model_name="gpt-oss-20b",
        override_model_config=True,
        routed_bias=True,
        routed_bias_update_rate=0.0,
        tokenizer_path=tok_path,
    )
    self.assertTrue(cfg_static.routed_bias)
    self.assertEqual(cfg_static.routed_bias_update_rate, 0.0)

    for unsupported_model in ("mixtral-8x7b", "qwen3-30b-a3b"):
      with self.subTest(unsupported_model=unsupported_model):
        with self.assertRaisesRegex(
            ValueError, "Loss-free load balancing is only supported for the DeepSeek/GLM decoder block."
        ):
          pyconfig.initialize_pydantic(
              rl_args,
              config_class=pyconfig.types.RLConfig,
              skip_jax_distributed_system=True,
              model_name=unsupported_model,
              override_model_config=True,
              routed_bias=True,
              routed_bias_update_rate=1e-3,
              tokenizer_path=tok_path,
          )


class WithFieldDefaultsTest(unittest.TestCase):
  """`_with_field_defaults` fills the pre-validation dict so pre-validation code can index any field."""

  # The keys `post_train/rl.yml` spells out among those `maybe_initialize_jax_distributed_system` reads.
  RL_YAML_KEYS = {"skip_jax_distributed_system": False, "enable_checkpointing": True}

  def test_fills_absent_fields_from_rl_config_defaults(self):
    filled = pyconfig._with_field_defaults(dict(self.RL_YAML_KEYS), types.RLConfig)  # pylint: disable=protected-access
    self.assertFalse(filled["skip_jax_distributed_system"])
    self.assertTrue(filled["enable_checkpointing"])
    self.assertFalse(filled["enable_single_controller"])
    self.assertFalse(filled["inference_benchmark_test"])
    self.assertEqual(filled["compile_topology"], "")
    self.assertEqual(filled["compile_topology_num_slices"], -1)
    self.assertEqual(filled["hardware"], "tpu")
    self.assertFalse(filled["enable_emergency_checkpoint"])
    self.assertFalse(filled["enable_multi_tier_checkpointing"])
    self.assertEqual(filled["jax_distributed_initialization_timeout"], 300)
    # read before validation too: the compilation cache and HLO dumping
    self.assertEqual(filled["jax_cache_dir"], types.RLConfig.model_fields["jax_cache_dir"].default)
    self.assertFalse(filled["dump_hlo"])

  def test_explicit_keys_win_over_defaults(self):
    filled = pyconfig._with_field_defaults(  # pylint: disable=protected-access
        {"hardware": "gpu", "jax_distributed_initialization_timeout": 7}, types.RLConfig
    )
    self.assertEqual(filled["hardware"], "gpu")
    self.assertEqual(filled["jax_distributed_initialization_timeout"], 7)

  @mock.patch("jax.distributed.is_initialized", return_value=False)
  @mock.patch("jax.distributed.initialize")
  def test_rl_yaml_keys_initialize_jax_distributed_on_tpu(self, mock_init, _is_init):
    """Multi-controller RL: only the RL YAML keys are present and the distributed system must still initialize."""
    with self.assertRaises(KeyError):
      max_utils.maybe_initialize_jax_distributed_system(dict(self.RL_YAML_KEYS))
    max_utils.maybe_initialize_jax_distributed_system(
        pyconfig._with_field_defaults(dict(self.RL_YAML_KEYS), types.RLConfig)  # pylint: disable=protected-access
    )
    mock_init.assert_called_once_with(initialization_timeout=300)

  @mock.patch("jax.distributed.initialize")
  def test_rl_yaml_default_skips_jax_distributed(self, mock_init):
    keys = pyconfig._with_field_defaults({**self.RL_YAML_KEYS, "skip_jax_distributed_system": True}, types.RLConfig)  # pylint: disable=protected-access
    max_utils.maybe_initialize_jax_distributed_system(keys)
    mock_init.assert_not_called()


class ShouldSkipDefaultJaxCacheTest(unittest.TestCase):
  """Whether `pyconfig.initialize` turns on the default JAX compilation cache (`should_skip_default_jax_cache`)."""

  _DEFAULT_CACHE = types.MaxTextConfig.model_fields["jax_cache_dir"].default

  def _set_cache_dir_calls(self, hardware, jax_cache_dir, process_count):
    """Runs `pyconfig.initialize` in a distributed job of `process_count` processes; returns the `set_cache_dir` calls."""
    with (
        mock.patch.object(pyconfig.jax.distributed, "is_initialized", return_value=True),
        mock.patch.object(pyconfig.jax, "process_count", return_value=process_count),
        mock.patch("jax.experimental.compilation_cache.compilation_cache.set_cache_dir") as set_cache_dir,
    ):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          hardware=hardware,
          jax_cache_dir=jax_cache_dir,
      )
    return set_cache_dir.call_args_list

  def test_default_cache_is_skipped_on_multiprocess_gpu(self):
    for hardware in ("gpu", "gpu_multiprocess"):
      with self.subTest(hardware=hardware):
        self.assertEqual(self._set_cache_dir_calls(hardware, self._DEFAULT_CACHE, process_count=2), [])

  def test_default_cache_is_used_on_single_process_gpu(self):
    calls = self._set_cache_dir_calls("gpu", self._DEFAULT_CACHE, process_count=1)
    self.assertEqual(calls, [mock.call(os.path.expanduser(self._DEFAULT_CACHE))])

  def test_other_cache_dir_is_used_on_multiprocess_gpu(self):
    calls = self._set_cache_dir_calls("gpu", "gs://bucket/jax_cache", process_count=2)
    self.assertEqual(calls, [mock.call("gs://bucket/jax_cache")])

  def test_default_cache_is_used_on_multihost_tpu(self):
    calls = self._set_cache_dir_calls("tpu", self._DEFAULT_CACHE, process_count=4)
    self.assertEqual(calls, [mock.call(os.path.expanduser(self._DEFAULT_CACHE))])

  def test_backend_is_not_initialized_without_jax_distributed(self):
    # Without `jax.distributed.initialize()` (a single-process run, or ahead-of-time compilation, where initializing the
    # backend can fail), the check must not call `jax.process_count()`.
    with (
        mock.patch.object(pyconfig.jax.distributed, "is_initialized", return_value=False),
        mock.patch.object(pyconfig.jax, "process_count", side_effect=RuntimeError("no backend")) as process_count,
        mock.patch("jax.experimental.compilation_cache.compilation_cache.set_cache_dir") as set_cache_dir,
    ):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          hardware="gpu",
          jax_cache_dir=self._DEFAULT_CACHE,
      )
    process_count.assert_not_called()
    self.assertEqual(set_cache_dir.call_args_list, [mock.call(os.path.expanduser(self._DEFAULT_CACHE))])


if __name__ == "__main__":
  unittest.main()
