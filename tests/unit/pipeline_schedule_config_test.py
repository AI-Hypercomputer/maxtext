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

"""Unit tests for `pipeline_schedule` configuration and validation in `configs/types.py`."""

import os
import unittest

from maxtext.configs import pyconfig
from maxtext.configs.types import PipelineSchedule
from maxtext.utils import v_schedule
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from tests.utils.test_helpers import get_test_config_path


def _init_cfg(**overrides):
  base_kwargs = {
      "skip_jax_distributed_system": True,
      "dataset_type": "synthetic",
      "enable_checkpointing": False,
      "log_config": False,
  }
  base_kwargs.update(overrides)
  return pyconfig.initialize(
      [os.path.join(MAXTEXT_PKG_DIR, "trainers", "pre_train", "train.py"), get_test_config_path()],
      **base_kwargs,
  )


def _init_v_cfg(schedule: str = "zb_v", **overrides):
  """Initializes a `HyperParameters` config for `schedule` with optional overrides."""
  kwargs = {
      "pipeline_schedule": schedule,
      "ici_pipeline_parallelism": 4,
      "ici_fsdp_parallelism": 2,
      "base_num_decoder_layers": 8,
      "num_layers_per_pipeline_stage": 1,
      "num_pipeline_repeats": -1,
      "num_pipeline_microbatches": 8,
      "per_device_batch_size": 2,
      "max_target_length": 128,
      "scan_layers": False,
  }
  kwargs.update(overrides)
  return _init_cfg(**kwargs)


class PipelineScheduleConfigTest(unittest.TestCase):
  """Tests the accept/reject validation matrix for `pipeline_schedule`."""

  def test_default_is_gpipe(self):
    cfg = _init_cfg()
    self.assertEqual(cfg.pipeline_schedule, PipelineSchedule.GPIPE)
    self.assertEqual(cfg.pipeline_schedule, "gpipe")
    self.assertFalse(v_schedule.uses_v_schedule(cfg))

  def test_accepts_all_v_schedules_and_derives_repeats_and_microbatches(self):
    for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
      with self.subTest(schedule=sched):
        cfg = _init_v_cfg(sched, num_pipeline_microbatches=-1)
        self.assertEqual(cfg.pipeline_schedule.value, sched)
        self.assertEqual(cfg.num_pipeline_repeats, 2)
        self.assertEqual(cfg.num_pipeline_microbatches, 4)
        self.assertTrue(v_schedule.uses_v_schedule(cfg))

  def test_accepts_odd_num_stages(self):
    for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
      with self.subTest(schedule=sched):
        cfg = _init_v_cfg(
            sched,
            ici_pipeline_parallelism=3,
            ici_fsdp_parallelism=1,
            base_num_decoder_layers=6,
            num_pipeline_microbatches=6,
            per_device_batch_size=3,
            max_target_length=120,
        )
        self.assertEqual(cfg.num_pipeline_repeats, 2)
        self.assertTrue(v_schedule.uses_v_schedule(cfg))

  def test_accepts_multiple_layers_per_stage_when_unscanned(self):
    cfg = _init_v_cfg(
        "dualpipe_v",
        base_num_decoder_layers=16,
        num_layers_per_pipeline_stage=2,
        scan_layers_per_stage=False,
    )
    self.assertEqual(cfg.num_pipeline_repeats, 2)

  def test_accepts_homogeneous_pre_pipeline_layers_and_masked_tail_layers(self):
    cfg_pre = _init_v_cfg(
        "dualpipe_v",
        base_num_decoder_layers=10,
        pipeline_parallel_layers=8,
        num_pipeline_repeats=2,
    )
    self.assertEqual(cfg_pre.pipeline_parallel_layers, 8)
    self.assertEqual(cfg_pre.num_decoder_layers, 10)

    cfg_masked = _init_v_cfg(
        "zb_v",
        base_num_decoder_layers=6,
        real_pipeline_parallel_layers=6,
        ici_pipeline_parallelism=2,
        num_layers_per_pipeline_stage=2,
        num_pipeline_repeats=-1,
        num_pipeline_microbatches=4,
    )
    self.assertEqual(cfg_masked.num_pipeline_repeats, 2)
    self.assertEqual(cfg_masked.pipeline_parallel_layers, 8)
    self.assertEqual(cfg_masked.real_pipeline_parallel_layers, 6)

    for raw_flag, expected in (("auto", "auto"), (True, "true"), (False, "false"), ("false", "false")):
      cfg_slw = _init_v_cfg("dualpipe_v", pipeline_zbv_shard_local_w=raw_flag)
      self.assertEqual(cfg_slw.pipeline_zbv_shard_local_w, expected)

    with self.assertRaisesRegex(ValueError, "pipeline_zbv_shard_local_w"):
      _init_v_cfg("dualpipe_v", pipeline_zbv_shard_local_w="invalid_mode")

  def test_accepts_deepseek_pre_pipeline_dense_and_outside_moe_layers(self):
    cfg = _init_v_cfg(
        "zb_v",
        model_name="deepseek3-tiny",
        override_model_config=True,
        first_num_dense_layers=1,
        base_num_decoder_layers=10,
        pipeline_parallel_layers=8,
        mtp_num_layers=0,
        use_ring_of_experts=False,
        sparse_matmul=True,
    )
    self.assertEqual(cfg.num_pipeline_repeats, 2)
    self.assertEqual(cfg.pipeline_parallel_layers, 8)

  def test_accepts_both_switch_mean_and_megatron_sum_load_balance_loss(self):
    for megatron_seq_aux in (False, True):
      with self.subTest(megatron_seq_aux=megatron_seq_aux):
        cfg = _init_v_cfg(
            "dualpipe_v",
            model_name="deepseek3-tiny",
            override_model_config=True,
            first_num_dense_layers=0,
            base_num_decoder_layers=8,
            mtp_num_layers=0,
            load_balance_loss_weight=0.01,
            moe_use_megatron_seq_aux_loss=megatron_seq_aux,
            routed_score_func="sigmoid",
            use_ring_of_experts=False,
            sparse_matmul=True,
        )
        self.assertEqual(cfg.load_balance_loss_weight, 0.01)
        self.assertEqual(cfg.moe_use_megatron_seq_aux_loss, megatron_seq_aux)

  def test_accepts_indexer_when_indexer_loss_disabled(self):
    cfg = _init_v_cfg(
        "1f1b_v",
        model_name="deepseek3-tiny",
        override_model_config=True,
        first_num_dense_layers=0,
        base_num_decoder_layers=8,
        mtp_num_layers=0,
        attention="dot_product",
        use_indexer=True,
        indexer_loss_scaling_factor=0.0,
    )
    self.assertTrue(cfg.use_indexer)

  def test_accepts_large_moe_aot_recipes(self):
    for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
      with self.subTest(recipe="deepseek_moe", schedule=sched):
        cfg_a = _init_v_cfg(
            sched,
            compile_topology="tpu7x-128",
            compile_topology_num_slices=1,
            model_name="deepseek3-671b",
            override_model_config=True,
            first_num_dense_layers=0,
            base_mlp_dim=3072,
            base_moe_mlp_dim=3072,
            num_experts=384,
            num_experts_per_tok=6,
            routed_score_func="sqrtsoftplus",
            mtp_num_layers=0,
            base_num_decoder_layers=8,
            ici_pipeline_parallelism=4,
            ici_expert_parallelism=8,
            ici_fsdp_parallelism=4,
            pipeline_fsdp_ag_once=True,
            num_pipeline_repeats=2,
            num_pipeline_microbatches=8,
            per_device_batch_size=2,
            max_target_length=4096,
            sparse_matmul=True,
            megablox=True,
            capacity_factor=-1,
            ragged_buffer_factor=2.0,
            use_ring_of_experts=False,
        )
        self.assertTrue(v_schedule.uses_v_schedule(cfg_a))

      with self.subTest(recipe="qwen3_moe", schedule=sched):
        cfg_b = _init_v_cfg(
            sched,
            compile_topology="tpu7x-128",
            compile_topology_num_slices=1,
            model_name="qwen3-480b-a35b",
            override_model_config=True,
            base_emb_dim=8192,
            base_mlp_dim=2048,
            base_moe_mlp_dim=2048,
            num_experts=512,
            num_experts_per_tok=10,
            base_num_query_heads=64,
            base_num_kv_heads=4,
            head_dim=256,
            vocab_size=248320,
            base_num_decoder_layers=8,
            ici_pipeline_parallelism=4,
            ici_expert_parallelism=8,
            ici_fsdp_parallelism=4,
            pipeline_fsdp_ag_once=True,
            num_pipeline_repeats=2,
            num_pipeline_microbatches=8,
            per_device_batch_size=2,
            max_target_length=4096,
            sparse_matmul=True,
            megablox=True,
            capacity_factor=-1,
            ragged_buffer_factor=2.0,
            use_ring_of_experts=False,
        )
        self.assertTrue(v_schedule.uses_v_schedule(cfg_b))

  def test_1f1b_v_allows_inner_scans_and_moe_options_that_zb_v_rejects(self):
    cfg_scan = _init_v_cfg(
        "1f1b_v",
        base_num_decoder_layers=16,
        num_layers_per_pipeline_stage=2,
        scan_layers_per_stage=True,
    )
    self.assertTrue(cfg_scan.scan_layers_per_stage)

    cfg_moe = _init_v_cfg(
        "1f1b_v",
        model_name="deepseek3-tiny",
        override_model_config=True,
        first_num_dense_layers=0,
        base_num_decoder_layers=8,
        mtp_num_layers=0,
        ici_expert_parallelism=2,
        ici_fsdp_parallelism=1,
        sparse_matmul=True,
        use_ring_of_experts=False,
        num_moe_token_chunks=2,
        ragged_buffer_factor=1.5,
        use_ragged_sort=True,
        moe_dropless_fallback="layer",
    )
    self.assertEqual(cfg_moe.moe_dropless_fallback, "layer")

  def test_rejects_invalid_schedule_name(self):
    with self.assertRaises(ValueError):
      _init_v_cfg("unknown_v_schedule")

  def test_rejects_common_v_schedule_violations(self):
    reject_cases = (
        (
            "no_pp",
            {"ici_pipeline_parallelism": 1, "dcn_pipeline_parallelism": 1, "ici_fsdp_parallelism": -1},
            "num_stages >= 2",
        ),
        ("repeats_1_auto", {"base_num_decoder_layers": 4, "num_pipeline_repeats": -1}, "num_pipeline_repeats == 2"),
        ("repeats_4_auto", {"base_num_decoder_layers": 16, "num_pipeline_repeats": -1}, "num_pipeline_repeats == 2"),
        ("repeats_explicit_1", {"num_pipeline_repeats": 1}, "num_pipeline_repeats == 2"),
        ("non_divisible_layers", {"base_num_decoder_layers": 6, "num_pipeline_repeats": -1}, "must divide"),
        ("bsw_per_repeat", {"pipeline_fsdp_ag_per_repeat": True}, "pipeline_fsdp_ag_per_repeat"),
        ("delay_forwarding", {"pipeline_delay_activation_forwarding": True}, "pipeline_delay_activation_forwarding"),
        (
            "no_remat_on_pipe_iters",
            {"set_remat_policy_on_pipeline_iterations": False},
            "set_remat_policy_on_pipeline_iterations",
        ),
        ("explicit_sharding", {"shard_mode": "explicit"}, "shard_mode='auto'"),
        ("quantization", {"quantization": "int8"}, "quantization"),
        ("mtp", {"mtp_num_layers": 1}, "mtp_num_layers == 0"),
        ("vocab_tiling", {"num_vocab_tiling": 2}, "num_vocab_tiling == 1"),
        (
            "indexer_loss",
            {
                "model_name": "deepseek3-tiny",
                "override_model_config": True,
                "first_num_dense_layers": 0,
                "base_num_decoder_layers": 8,
                "attention": "dot_product",
                "use_indexer": True,
                "indexer_loss_scaling_factor": 0.1,
                "indexer_topk": 32,
            },
            "indexer loss",
        ),
        (
            "block_diffusion",
            {
                "training_objective": "block_diffusion",
                "attention_type": "block_diffusion",
                "attention": "dot_product",
                "packing": False,
                "dataset_type": "hf",
                "hf_path": "dummy/repo",
                "eval_interval": -1,
            },
            "training_objective='causal_lm'",
        ),
        (
            "multimodal",
            {"model_name": "gemma3-4b", "override_model_config": True, "use_multimodal": True},
            "use_multimodal",
        ),
        (
            "non_deepseek_pp_exceeds_decoder_layers",
            {"base_num_decoder_layers": 6, "pipeline_parallel_layers": 8, "num_pipeline_repeats": 2},
            "post-pipeline",
        ),
        ("mhc", {"mhc_expansion_rate": 4}, "mhc_expansion_rate == 1"),
        (
            "deepseek4_hash",
            {
                "model_name": "deepseek4-tiny",
                "override_model_config": True,
                "attention": "dot_product",
                "mhc_expansion_rate": 1,
                "first_num_hash_layers": 2,
                "base_num_decoder_layers": 8,
                "mtp_num_layers": 0,
            },
            "first_num_hash_layers == 0",
        ),
        ("mb_not_div_stages", {"num_pipeline_microbatches": 6, "per_device_batch_size": 3}, "divisible by num_stages"),
        ("seq_not_div_stages", {"max_target_length": 130}, "max_target_length"),
        ("eval_batch_mismatch", {"eval_per_device_batch_size": 4}, "eval_per_device_batch_size"),
        (
            "mb_not_div_batch_shards",
            {
                "compile_topology": "v6e-8",
                "compile_topology_num_slices": 1,
                "ici_pipeline_parallelism": 4,
                "ici_fsdp_parallelism": 2,
                "num_pipeline_microbatches": 8,
                "per_device_batch_size": 1,
            },
            "activation_batch sharding size",
        ),
    )
    for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
      for case_name, overrides, pattern in reject_cases:
        with self.subTest(schedule=sched, case=case_name):
          with self.assertRaisesRegex(ValueError, pattern):
            _init_v_cfg(sched, **overrides)

  def test_rejects_zb_v_and_dualpipe_v_specific_violations(self):
    zb_reject_cases = (
        (
            "scan_layers_per_stage",
            {"base_num_decoder_layers": 16, "num_layers_per_pipeline_stage": 2, "scan_layers_per_stage": True},
            "scan_layers_per_stage=False",
        ),
        (
            "moe_dropless_layer",
            {
                "model_name": "deepseek3-tiny",
                "override_model_config": True,
                "first_num_dense_layers": 0,
                "base_num_decoder_layers": 8,
                "mtp_num_layers": 0,
                "ici_expert_parallelism": 2,
                "ici_fsdp_parallelism": 1,
                "sparse_matmul": True,
                "use_ring_of_experts": False,
                "ragged_buffer_factor": 1.5,
                "use_ragged_sort": True,
                "moe_dropless_fallback": "layer",
            },
            "moe_dropless_fallback='layer'",
        ),
        (
            "num_moe_token_chunks",
            {"num_moe_token_chunks": 2},
            "num_moe_token_chunks <= 1",
        ),
        (
            "ring_of_experts",
            {"ici_expert_parallelism": 2, "ici_fsdp_parallelism": 1, "use_ring_of_experts": True},
            "use_ring_of_experts=False",
        ),
        (
            "num_moe_emb_chunks",
            {
                "ici_expert_parallelism": 2,
                "ici_fsdp_parallelism": 1,
                "num_moe_emb_chunks": 2,
                "use_ring_of_experts": True,
                "use_tokamax_gmm": True,
                "use_gmm_v2": True,
            },
            "num_moe_emb_chunks <= 1",
        ),
        (
            "te_grouped_gemm",
            {
                "hardware": "gpu",
                "model_name": "deepseek3-tiny",
                "override_model_config": True,
                "first_num_dense_layers": 0,
                "base_num_decoder_layers": 8,
                "mtp_num_layers": 0,
                "sparse_matmul": True,
                "megablox": False,
                "use_ring_of_experts": False,
                "use_te_grouped_gemm": True,
            },
            "use_te_grouped_gemm=False",
        ),
    )
    for sched in ("zb_v", "dualpipe_v"):
      for case_name, overrides, pattern in zb_reject_cases:
        with self.subTest(schedule=sched, case=case_name):
          with self.assertRaisesRegex(ValueError, pattern):
            _init_v_cfg(sched, **overrides)


if __name__ == "__main__":
  unittest.main()
