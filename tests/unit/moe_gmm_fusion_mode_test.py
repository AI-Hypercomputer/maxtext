# Copyright 2023–2027 Google LLC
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

"""CPU config/ops/ring-unsort and TPU v7x parity tests for moe_gmm_fusion_mode."""

import os
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.kernels.megablox import ops
from maxtext.kernels.ragged import ragged_sort
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.m3.core import moe as m3_moe
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import pytest
import yaml


def _base_valid_kwargs(**overrides):
  """Returns baseline valid kwargs for testing moe_gmm_fusion_mode."""
  base = {
      "run_name": "moe_gmm_fusion_mode_test",
      "hardware": "tpu",
      "ici_expert_parallelism": 2,
      "ici_fsdp_parallelism": 2,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "base_emb_dim": 256,
      "base_mlp_dim": 256,
      "base_moe_mlp_dim": 256,
      "sparse_matmul": True,
      "megablox": False,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "use_gmm_v2_heuristic_tiling": False,
      "prefuse_moe_weights": True,
      "moe_unsliced_prefused_wi": True,
      "wi_tile_fwd_mlp_dim": 512,
      "wo_tile_dlhs_mlp_dim": 256,
      "use_ring_of_experts": True,
      "use_ragged_sort": True,
      "remat_policy": "full",
      "moe_gmm_fusion_mode": "full",
  }
  base.update(overrides)
  return base


def _init_cfg(**overrides):
  return config_types.MaxTextConfig(**_base_valid_kwargs(**overrides))


def _rl_valid_kwargs(**overrides):
  return _base_valid_kwargs(run_name="rl_moe_gmm_fusion_test", **overrides)


class MoeGmmFusionModeConfigTest(parameterized.TestCase):
  """CPU tests for moe_gmm_fusion_mode config validation on MaxTextConfig, RLConfig, and M3."""

  def test_default_is_none_and_base_yml_matches(self):
    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"), "r", encoding="utf-8") as f:
      base_yaml = yaml.safe_load(f)
    self.assertEqual(base_yaml["moe_gmm_fusion_mode"], "none")
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
    )
    self.assertEqual(cfg.moe_gmm_fusion_mode, "none")
    # Simulate pyconfig_test.test_base_yml_types_parity normalizing "none" -> None.
    cfg_none = config_types.MaxTextConfig(run_name="parity", moe_gmm_fusion_mode=None)
    self.assertEqual(cfg_none.moe_gmm_fusion_mode, "none")
    # Verify M_MOE_GMM_FUSION_MODE env override is picked up via base.yml key scan.
    env_kwargs = _base_valid_kwargs(skip_jax_distributed_system=True)
    env_kwargs.pop("moe_gmm_fusion_mode")
    with mock.patch.dict(os.environ, {"M_MOE_GMM_FUSION_MODE": "full"}):
      cfg_env = pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          **env_kwargs,
      )
    self.assertEqual(cfg_env.moe_gmm_fusion_mode, "full")

  @parameterized.parameters("none", "swiglu_fwd", "swiglu_fwd_bwd", "full")
  def test_accepts_all_valid_modes_on_maxtext_and_rl_config(self, mode: str):
    cfg = _init_cfg(moe_gmm_fusion_mode=mode)
    self.assertEqual(cfg.moe_gmm_fusion_mode, mode)
    rl_cfg = config_types.RLConfig(**_rl_valid_kwargs(moe_gmm_fusion_mode=mode))
    self.assertEqual(rl_cfg.moe_gmm_fusion_mode, mode)

  def test_rejects_invalid_mode_literal(self):
    with self.assertRaisesRegex(ValueError, "moe_gmm_fusion_mode"):
      _init_cfg(moe_gmm_fusion_mode="bogus")

  @parameterized.named_parameters(
      ("gpu_hardware", {"hardware": "gpu"}, "hardware not in"),
      ("gpu_multiprocess_hardware", {"hardware": "gpu_multiprocess"}, "hardware not in"),
      ("prefuse_off", {"prefuse_moe_weights": False, "moe_unsliced_prefused_wi": False}, "prefuse_moe_weights=True"),
      ("unsliced_off", {"moe_unsliced_prefused_wi": False}, "moe_unsliced_prefused_wi=True"),
      ("sparse_off", {"sparse_matmul": False, "moe_unsliced_prefused_wi": False}, "sparse_matmul=True"),
      ("tokamax_off", {"use_tokamax_gmm": False, "use_gmm_v2": False}, "use_tokamax_gmm=True"),
      ("gmm_v2_off", {"use_gmm_v2": False}, "use_gmm_v2=True"),
      ("heuristic_on", {"use_gmm_v2_heuristic_tiling": True}, "use_gmm_v2_heuristic_tiling=False"),
      ("mlp_bias_on", {"mlp_bias": True}, "mlp_bias=False"),
      ("emb_chunks", {"num_moe_emb_chunks": 2, "moe_unsliced_prefused_wi": False}, "num_moe_emb_chunks=0"),
      ("quantization_on", {"quantization": "fp8"}, "unquantized MoE"),
      ("non_swiglu", {"mlp_activations": ["gelu", "linear"]}, "mlp_activations"),
      ("swiglu_limit", {"mlp_activations_limit": 7.0}, "mlp_activations_limit <= 0.0"),
      ("gpt_oss", {"decoder_block": "gpt_oss"}, "decoder_block not in"),
      ("llama4", {"decoder_block": "llama4", "num_experts_per_tok": 1}, "decoder_block not in"),
      ("shard_exp_on_fsdp", {"shard_exp_on_fsdp": True}, "shard_exp_on_fsdp=False"),
      ("use_2d_fsdp_sharding", {"use_2d_fsdp_sharding": True}, "use_2d_fsdp_sharding=False"),
      (
          "use_batch_split_schedule",
          {"use_batch_split_schedule": True, "use_gmm_v2": False},
          "use_batch_split_schedule=False",
      ),
      (
          "flat_fsdp",
          {"moe_flat_fsdp_weights": True, "prefuse_moe_weights": False, "moe_unsliced_prefused_wi": False},
          "moe_flat_fsdp_weights=False",
      ),
      ("tail_chunks", {"moe_gmm_v2_tail_chunks": True}, "moe_gmm_v2_tail_chunks=False"),
      ("tp_2", {"ici_tensor_parallelism": 2}, "unsharded mlp_moe"),
      ("tp_auto", {"ici_tensor_parallelism": -1}, "unsharded mlp_moe"),
      ("mlp_unaligned", {"base_moe_mlp_dim": 192, "base_mlp_dim": 192}, "divisible by 128"),
      ("wi_tile_too_small", {"wi_tile_fwd_mlp_dim": 256}, "wi_tile_fwd_mlp_dim >= 2 \\* moe_mlp_dim"),
      ("wo_dlhs_tile_too_small", {"wo_tile_dlhs_mlp_dim": 128}, "wo_tile_dlhs_mlp_dim >= moe_mlp_dim"),
      (
          "swiglu_fwd_bwd_tc_prescaled",
          {
              "moe_gmm_fusion_mode": "swiglu_fwd_bwd",
              "moe_tc_ragged_sort": True,
              "ragged_buffer_factor": 1.5,
              "moe_tc_ragged_weights_on_activation": True,
          },
          "moe_tc_ragged_weights_on_activation=False",
      ),
      (
          "swiglu_fwd_bwd_sc_gather_reduce",
          {
              "moe_gmm_fusion_mode": "swiglu_fwd_bwd",
              "use_ring_of_experts": False,
              "use_ragged_sort": False,
              "ici_expert_parallelism": 1,
              "moe_sc_gather_reduce": True,
          },
          "moe_sc_gather_reduce=False",
      ),
      ("full_no_ring", {"use_ring_of_experts": False}, "use_ring_of_experts=True"),
      ("full_no_ragged_sort", {"use_ragged_sort": False}, "use_ragged_sort=True"),
      ("full_tc_ragged_sort", {"moe_tc_ragged_sort": True, "ragged_buffer_factor": 1.5}, "moe_tc_ragged_sort=False"),
  )
  def test_rejects_incompatible_settings(self, overrides: dict[str, object], expected_regex: str):
    with self.assertRaisesRegex(ValueError, expected_regex):
      _init_cfg(**overrides)

  @parameterized.parameters("gpu", "gpu_multiprocess")
  def test_rl_config_rejects_gpu_hardware(self, hw: str):
    with self.assertRaisesRegex(ValueError, "hardware not in"):
      config_types.RLConfig(**_rl_valid_kwargs(hardware=hw))

  @parameterized.named_parameters(
      ("shard_exp_on_fsdp", {"shard_exp_on_fsdp": True}, "shard_exp_on_fsdp=False"),
      ("use_2d_fsdp_sharding", {"use_2d_fsdp_sharding": True}, "use_2d_fsdp_sharding=False"),
      ("use_batch_split_schedule", {"use_batch_split_schedule": True}, "use_batch_split_schedule=False"),
  )
  def test_rl_config_rejects_ep_weight_and_schedule_exclusions(self, overrides: dict[str, object], expected_regex: str):
    with self.assertRaisesRegex(ValueError, expected_regex):
      config_types.RLConfig(**_rl_valid_kwargs(**overrides))

  def test_rejects_eval_wi_tile_and_eval_mlp_sharding_under_custom_eval_rules(self):
    # eval_wi_tile_fwd_mlp_dim < 2 * moe_mlp_dim under distinct eval axis rules must fail at config init.
    bad_eval_tile = {
        "base_mlp_dim": 1024,
        "base_moe_mlp_dim": 1024,
        "wi_tile_fwd_mlp_dim": 2048,
        "wo_tile_dlhs_mlp_dim": 1024,
        "eval_wi_tile_fwd_mlp_dim": 1024,
        "custom_mesh_and_rule_for_eval": "cp-as-ep",
    }
    with self.assertRaisesRegex(ValueError, "eval_wi_tile_fwd_mlp_dim >= 2 \\* moe_mlp_dim"):
      _init_cfg(**bad_eval_tile)
    with self.assertRaisesRegex(ValueError, "eval_wi_tile_fwd_mlp_dim >= 2 \\* moe_mlp_dim"):
      config_types.RLConfig(**_rl_valid_kwargs(**bad_eval_tile))
    # Setting eval_wi_tile_fwd_mlp_dim >= 2 * moe_mlp_dim passes on both configs.
    ok_eval = {**bad_eval_tile, "eval_wi_tile_fwd_mlp_dim": 2048}
    self.assertEqual(_init_cfg(**ok_eval).eval_wi_tile_fwd_mlp_dim, 2048)
    self.assertEqual(config_types.RLConfig(**_rl_valid_kwargs(**ok_eval)).eval_wi_tile_fwd_mlp_dim, 2048)
    # Sharding mlp_moe in eval rules (over active expert axis of size 2) must be rejected.
    base_rules = list(_init_cfg().logical_axis_rules)
    sharded_eval_rules = [(k, "expert") if k == "mlp_moe" else (k, v) for k, v in base_rules]
    if all(k != "mlp_moe" for k, _ in sharded_eval_rules):
      sharded_eval_rules.append(("mlp_moe", "expert"))
    # Construct a valid config then verify _validate_moe_gmm_fusion_mode rejects sharded eval rules directly.
    cfg_eval_sharded = _init_cfg()
    cfg_eval_sharded.logical_axis_rules_for_eval = sharded_eval_rules
    with self.assertRaisesRegex(ValueError, "unsharded mlp_moe in logical_axis_rules_for_eval"):
      config_types._validate_moe_gmm_fusion_mode(cfg_eval_sharded)  # pylint: disable=protected-access

  def test_swiglu_fwd_does_not_require_wo_dlhs_tile_or_ring(self):
    cfg = _init_cfg(
        moe_gmm_fusion_mode="swiglu_fwd",
        wo_tile_dlhs_mlp_dim=128,
        use_ring_of_experts=False,
        use_ragged_sort=False,
    )
    self.assertEqual(cfg.moe_gmm_fusion_mode, "swiglu_fwd")

  def test_swiglu_fwd_bwd_does_not_require_ring(self):
    cfg = _init_cfg(
        moe_gmm_fusion_mode="swiglu_fwd_bwd",
        use_ring_of_experts=False,
        use_ragged_sort=False,
    )
    self.assertEqual(cfg.moe_gmm_fusion_mode, "swiglu_fwd_bwd")

  @parameterized.product(
      mode=("swiglu_fwd", "swiglu_fwd_bwd", "full"),
      preset=(
          "minimal",
          "minimal_with_context",
          "minimal_flash",
          "minimal_with_quantization",
          "minimal_with_context_and_quantization",
          "minimal_offloaded",
      ),
  )
  def test_rejects_minimal_remat_presets_for_all_fusion_modes(self, mode: str, preset: str):
    with self.assertRaisesRegex(ValueError, "up-projection outputs"):
      _init_cfg(moe_gmm_fusion_mode=mode, remat_policy=preset)
    with self.assertRaisesRegex(ValueError, "up-projection outputs"):
      config_types.RLConfig(**_rl_valid_kwargs(moe_gmm_fusion_mode=mode, remat_policy=preset))

  def test_save_dot_except_mlpwi_allowed_for_swiglu_rejected_for_full(self):
    for mode in ("swiglu_fwd", "swiglu_fwd_bwd"):
      cfg = _init_cfg(moe_gmm_fusion_mode=mode, remat_policy="save_dot_except_mlpwi")
      self.assertEqual(cfg.moe_gmm_fusion_mode, mode)
    with self.assertRaisesRegex(ValueError, "down-projection output"):
      _init_cfg(moe_gmm_fusion_mode="full", remat_policy="save_dot_except_mlpwi")
    with self.assertRaisesRegex(ValueError, "down-projection output"):
      config_types.RLConfig(**_rl_valid_kwargs(moe_gmm_fusion_mode="full", remat_policy="save_dot_except_mlpwi"))

  @parameterized.parameters(
      "full",
      "save_dot_except_mlp",
      "save_dot_with_context_except_mlp",
      "save_qkv_proj",
      "save_out_proj",
      "qkv_proj_offloaded",
      "none",
  )
  def test_accepts_compatible_remat_presets(self, preset: str):
    cfg = _init_cfg(moe_gmm_fusion_mode="full", remat_policy=preset)
    self.assertEqual(cfg.moe_gmm_fusion_mode, "full")

  @parameterized.product(
      mode=("swiglu_fwd", "swiglu_fwd_bwd", "full"),
      target=("mlpwi_0", "moe_mlpwi_0", "moe_mlpwi_1"),
      location=("device", "offload"),
  )
  def test_custom_remat_rejects_up_projection_targets(self, mode: str, target: str, location: str):
    with self.assertRaisesRegex(ValueError, f"up-projection outputs.*{target}"):
      _init_cfg(moe_gmm_fusion_mode=mode, remat_policy="custom", **{target: location})
    with self.assertRaisesRegex(ValueError, f"up-projection outputs.*{target}"):
      config_types.RLConfig(**_rl_valid_kwargs(moe_gmm_fusion_mode=mode, remat_policy="custom", **{target: location}))

  @parameterized.product(
      target=("mlpwo", "moe_mlpwo"),
      location=("device", "offload"),
  )
  def test_custom_remat_down_projection_targets(self, target: str, location: str):
    # Allowed for swiglu_fwd and swiglu_fwd_bwd.
    for mode in ("swiglu_fwd", "swiglu_fwd_bwd"):
      cfg = _init_cfg(moe_gmm_fusion_mode=mode, remat_policy="custom", **{target: location})
      self.assertEqual(cfg.moe_gmm_fusion_mode, mode)
    # Rejected for full.
    with self.assertRaisesRegex(ValueError, f"down-projection output.*{target}"):
      _init_cfg(moe_gmm_fusion_mode="full", remat_policy="custom", **{target: location})
    with self.assertRaisesRegex(ValueError, f"down-projection output.*{target}"):
      config_types.RLConfig(**_rl_valid_kwargs(moe_gmm_fusion_mode="full", remat_policy="custom", **{target: location}))

  def test_custom_remat_with_moe_x_sorted_device_accepted(self):
    cfg = _init_cfg(
        moe_gmm_fusion_mode="full",
        remat_policy="custom",
        moe_x_sorted="device",
        moe_mlpwi_0="remat",
        moe_mlpwi_1="remat",
        moe_mlpwo="remat",
    )
    self.assertEqual(cfg.moe_gmm_fusion_mode, "full")

  @parameterized.parameters("swiglu_fwd", "swiglu_fwd_bwd", "full")
  def test_m3_rejects_non_default_moe_gmm_fusion_mode(self, mode: str):
    stub = types.SimpleNamespace(num_experts=4, moe_gmm_fusion_mode=mode)
    with self.assertRaisesRegex(ValueError, "moe_gmm_fusion_mode"):
      m3_moe.validate_moe_config(stub)


class MoeGmmFusionModeOpsAndRingCpuTest(parameterized.TestCase):
  """CPU tests for Tokamax <=0.0.18 guards, alignment/dtype validation, and ring_ragged_unsort_down_projection."""

  def test_old_tokamax_capability_guard_fails_fast(self):
    lhs = jnp.zeros((128, 128), jnp.bfloat16)
    wi = jnp.zeros((2, 128, 256), jnp.bfloat16)
    act = jnp.zeros((128, 128), jnp.bfloat16)
    wo = jnp.zeros((2, 128, 128), jnp.bfloat16)
    gs = jnp.array([64, 64], jnp.int32)
    tiling = (128, 128, 256, 128, 128, 128, 128, 128, 128)
    fake_old_gmm_v2 = types.SimpleNamespace()  # Missing FusedOutRefs (tokamax <= 0.0.18).
    with mock.patch.object(ops, "tokamax_gmm_v2", fake_old_gmm_v2):
      with self.assertRaisesRegex(NotImplementedError, "FusedOutRefs"):
        ops.gmm_silu(lhs, wi, gs, tiling=tiling)
      with self.assertRaisesRegex(NotImplementedError, "FusedOutRefs"):
        ops.gmm_dswiglu(act, wo, act, act, gs, tiling=tiling)
      with self.assertRaisesRegex(NotImplementedError, "FusedOutRefs"):
        ops.gmm_dswiglu_bwd(lhs, act, act, act, wo, gs, tiling=tiling)

  def test_ops_tiling_alignment_and_anchor_guards(self):
    lhs = jnp.zeros((128, 128), jnp.bfloat16)
    wi = jnp.zeros((2, 128, 256), jnp.bfloat16)
    act = jnp.zeros((128, 128), jnp.bfloat16)
    wo = jnp.zeros((2, 128, 128), jnp.bfloat16)
    gs = jnp.array([64, 64], jnp.int32)
    valid_tiling = (128, 128, 256, 128, 128, 128, 128, 128, 128)
    fake_fuser = types.SimpleNamespace(gmm_v2_fusible=lambda *a, **kw: None)
    fake_gmm_v2 = types.SimpleNamespace(FusedOutRefs=object)
    fake_tgmm_v2 = types.SimpleNamespace()
    fake_fusion = types.SimpleNamespace()
    with (
        mock.patch.object(ops, "gmm_fuser", fake_fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", fake_gmm_v2),
        mock.patch.object(ops, "tokamax_tgmm_v2", fake_tgmm_v2),
        mock.patch.object(ops, "op_fusion", fake_fusion),
    ):
      with self.assertRaisesRegex(ValueError, "fwd tile_n >= 2 \\* N"):
        ops.gmm_silu(lhs, wi, gs, tiling=(128, 128, 128) * 3)
      with self.assertRaisesRegex(ValueError, "dlhs tile_n >= mlp_dim"):
        ops.gmm_dswiglu(act, wo, act, act, gs, tiling=(128, 128, 128, 128, 128, 64, 128, 128, 128))
      with self.assertRaisesRegex(ValueError, "dlhs tile_n >= mlp_dim"):
        ops.gmm_dswiglu_bwd(lhs, act, act, act, wo, gs, tiling=(128, 128, 128, 128, 128, 64, 128, 128, 128))
      # Non-sublane-aligned M (not divisible by 16 for bf16) must fail fast with ValueError.
      for bad_m in (100, 136):
        bad_lhs = jnp.zeros((bad_m, 128), jnp.bfloat16)
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
          ops.gmm_silu(bad_lhs, wi, gs, tiling=valid_tiling)
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
          ops.gmm_dswiglu(bad_lhs, wo, bad_lhs, bad_lhs, gs, tiling=valid_tiling)
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
          ops.gmm_dswiglu_bwd(bad_lhs, bad_lhs, bad_lhs, bad_lhs, wo, gs, tiling=valid_tiling)
      # Anchor dtype mismatch must fail fast with ValueError.
      bad_anchor = jnp.zeros((2, 128, 128), jnp.float32)
      with self.assertRaisesRegex(ValueError, "rhs_transposed_anchor dtype"):
        ops.gmm_dswiglu(act, wo, act, act, gs, tiling=valid_tiling, rhs_transposed_anchor=bad_anchor)

  def test_ring_ragged_unsort_down_projection_rejects_wo_anchor_without_custom_bwd(self):
    with self.assertRaisesRegex(ValueError, "wo_anchor requires down_projection_bwd"):
      ragged_sort.ring_ragged_unsort_down_projection(
          jnp.zeros((8, 4), jnp.float32),
          jnp.zeros((2, 4, 8), jnp.float32),
          lambda h, w: h,
          (),
          jnp.array([2, 2, 2, 2], jnp.int32),
          jnp.arange(8, dtype=jnp.int32),
          2,
          2,
          "expert",
          jnp.ones((8,), jnp.float32),
          wo_anchor=jnp.zeros((2, 8, 4), jnp.float32),
      )

  @parameterized.named_parameters(
      ("sort_full_buffer", "sort", False, False, 1.0, False),
      ("count_full_buffer", "count", False, False, 1.0, False),
      ("sort_packed_buffer", "sort", True, False, 0.75, False),
      ("count_packed_spread", "count", True, True, 0.75, True),
      ("sort_oversized_buffer", "sort", False, False, 1.25, False),
  )
  def test_ring_ragged_unsort_down_projection_cpu_parity(
      self,
      index_math: str,
      packed: bool,
      spread: bool,
      buf_ratio: float,
      use_tie: bool,
  ):
    if jax.device_count() < 2:
      self.skipTest("requires >= 2 CPU devices")
    ep_size = 2
    mesh = Mesh(np.array(jax.devices()[:ep_size]), ("expert",))
    num_experts = 4
    local_experts = num_experts // ep_size
    topk = 2
    num_tokens = 16
    mlp = 8
    emb = 12
    n_slots = num_tokens * topk
    buffer_size = int(n_slots * buf_ratio) if packed or buf_ratio != 1.0 else n_slots

    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(42), 5)
    x = jax.random.normal(k0, (num_tokens, emb), jnp.float32)
    logits = jax.random.normal(k1, (num_tokens, num_experts), jnp.float32)
    top_vals, top_idx = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), topk)
    weights = top_vals / jnp.sum(top_vals, axis=-1, keepdims=True)
    wi_proj = jax.random.normal(k2, (num_experts, emb, mlp), jnp.float32) * 0.2
    wo_all = jax.random.normal(k3, (num_experts, mlp, emb), jnp.float32) * 0.2
    cot = jax.random.normal(k4, (num_tokens, emb), jnp.float32)

    def _down_proj(h, wo_l, local_gs):
      return jax.lax.ragged_dot(h, wo_l, local_gs)

    def _run_shard(x_s, w_s, idx_s, wi_l, wo_l, use_fused: bool):
      x_sorted, group_sizes_all, revert_idx, argsort_idx = ragged_sort.ring_ragged_sort(
          x_s,
          idx_s,
          num_experts,
          topk,
          "expert",
          ep_size,
          buffer_size=buffer_size,
          enforce_gather_fallback=True,
          enforce_gather_reduce_fallback=True,
          index_math=index_math,
      )
      shard_id = jax.lax.axis_index("expert")
      local_gs = jax.lax.dynamic_slice(group_sizes_all, (shard_id * local_experts,), (local_experts,))
      if buffer_size >= n_slots:
        row_start = jnp.cumulative_sum(group_sizes_all, include_initial=True)[shard_id * local_experts]
        x_local = jnp.roll(x_sorted, -row_start, axis=0)
        h_local = jax.nn.silu(jax.lax.ragged_dot(x_local, wi_l, local_gs))
        h_sorted = jnp.roll(h_local, row_start, axis=0)

        def down_fn(h_in, wo_in, gs_l, r_start):
          return jnp.roll(jax.lax.ragged_dot(jnp.roll(h_in, -r_start, axis=0), wo_in, gs_l), r_start, axis=0)

        operands = (local_gs, row_start)
      else:
        h_sorted = jax.nn.silu(jax.lax.ragged_dot(x_sorted, wi_l, local_gs))

        def down_fn(h_in, wo_in, gs_l):
          return _down_proj(h_in, wo_in, gs_l)

        operands = (local_gs,)

      flat_w = jnp.ravel(w_s).astype(jnp.float32)
      common_kw = {
          "enforce_gather_fallback": True,
          "enforce_gather_reduce_fallback": True,
          "topk_argsort_indices": argsort_idx,
          "index_math": index_math,
          "spread_masked_indices": spread,
      }
      if use_fused:
        tie_in = x_s * 0.5 if use_tie else None
        res = ragged_sort.ring_ragged_unsort_down_projection(
            h_sorted,
            wo_l,
            down_fn,
            operands,
            group_sizes_all,
            revert_idx,
            topk,
            local_experts,
            "expert",
            flat_w,
            forward_tie=tie_in,
            **common_kw,
        )
        if use_tie:
          out_local, tie_out = res
          out_local = out_local + 0.0 * tie_out
        else:
          out_local = res
      else:
        y = down_fn(h_sorted, wo_l, *operands)
        out_local = ragged_sort.ring_ragged_unsort(
            y, group_sizes_all, revert_idx, topk, local_experts, "expert", flat_w, **common_kw
        )
      return jax.lax.psum(out_local, "expert")

    def _loss(use_fused: bool):
      def fn(x_in, w_in, wi_in, wo_in):
        out = jax.shard_map(
            lambda x_l, w_l, wi_l, wo_l: _run_shard(x_l, w_l, top_idx, wi_l, wo_l, use_fused),
            mesh=mesh,
            in_specs=(P(), P(), P("expert"), P("expert")),
            out_specs=P(),
            check_vma=False,
        )(x_in, w_in, wi_in, wo_in)
        return jnp.sum(out * cot), out

      return jax.jit(jax.value_and_grad(fn, argnums=(0, 1, 2, 3), has_aux=True))

    (_, ref_out), ref_grads = _loss(False)(x, weights, wi_proj, wo_all)
    (_, got_out), got_grads = _loss(True)(x, weights, wi_proj, wo_all)
    np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
    for g_got, g_ref in zip(got_grads, ref_grads, strict=True):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-5, atol=1e-5)

  def test_ring_ragged_unsort_down_projection_drops_remat_gemm_count(self):
    if jax.device_count() < 2:
      self.skipTest("requires >= 2 CPU devices")
    mesh = Mesh(np.array(jax.devices()[:2]), ("expert",))
    num_experts, local_experts, topk = 4, 2, 2
    n_chunks, chunk_tokens, mlp, emb = 2, 8, 8, 8
    k0, k1, k2 = jax.random.split(jax.random.key(9), 3)
    h_chunks = jax.random.normal(k0, (n_chunks, chunk_tokens * topk, mlp), jnp.float32)
    wo = jax.random.normal(k1, (num_experts, mlp, emb), jnp.float32) * 0.2
    idx_chunks = jax.random.randint(k2, (n_chunks, chunk_tokens, topk), 0, num_experts)
    w_chunks = jnp.full((n_chunks, chunk_tokens, topk), 0.5, jnp.float32)

    def _build_grad(use_fused: bool):
      def _step(h_in, wo_in, w_in):
        def _body(h_l, wo_l, w_l):
          acc = 0.0
          for c in range(n_chunks):
            _, gs_all, rev, arg = ragged_sort.ring_ragged_sort(
                jnp.zeros((chunk_tokens, emb), jnp.float32),
                idx_chunks[c],
                num_experts,
                topk,
                "expert",
                2,
                buffer_size=chunk_tokens * topk,
                enforce_gather_fallback=True,
                enforce_gather_reduce_fallback=True,
            )
            shard_id = jax.lax.axis_index("expert")
            local_gs = jax.lax.dynamic_slice(gs_all, (shard_id * local_experts,), (local_experts,))
            row_start = jnp.cumulative_sum(gs_all, include_initial=True)[shard_id * local_experts]

            def down_fn(h_c, wo_c, gs_l, r_start):
              return jnp.roll(jax.lax.ragged_dot(jnp.roll(h_c, -r_start, axis=0), wo_c, gs_l), r_start, axis=0)

            flat_w = jnp.ravel(w_l[c])
            if use_fused:
              y_out = ragged_sort.ring_ragged_unsort_down_projection(
                  h_l[c],
                  wo_l,
                  down_fn,
                  (local_gs, row_start),
                  gs_all,
                  rev,
                  topk,
                  local_experts,
                  "expert",
                  flat_w,
                  enforce_gather_fallback=True,
                  enforce_gather_reduce_fallback=True,
                  topk_argsort_indices=arg,
              )
            else:
              y = down_fn(h_l[c], wo_l, local_gs, row_start)
              y_out = ragged_sort.ring_ragged_unsort(
                  y,
                  gs_all,
                  rev,
                  topk,
                  local_experts,
                  "expert",
                  flat_w,
                  enforce_gather_fallback=True,
                  enforce_gather_reduce_fallback=True,
                  topk_argsort_indices=arg,
              )
            acc = acc + jnp.sum(y_out)
          return acc

        remat_body = jax.checkpoint(_body, policy=jax.checkpoint_policies.nothing_saveable)
        return jax.shard_map(
            remat_body,
            mesh=mesh,
            in_specs=(P(), P("expert"), P()),
            out_specs=P(),
            check_vma=False,
        )(h_in, wo_in, w_in)

      return str(jax.make_jaxpr(jax.grad(_step, argnums=(0, 1, 2)))(h_chunks, wo, w_chunks))

    jaxpr_unfused = _build_grad(False)
    jaxpr_fused = _build_grad(True)
    # Count ragged_dot_general ops (forward + remat + dlhs + drhs): fused eliminates n_chunks remat wo GEMMs.
    unfused_dots = len(re.findall(r"ragged_dot_general\[", jaxpr_unfused))
    fused_dots = len(re.findall(r"ragged_dot_general\[", jaxpr_fused))
    self.assertGreater(unfused_dots, 0)
    self.assertEqual(
        unfused_dots - fused_dots,
        n_chunks,
        msg=(
            f"Expected fused path to drop {n_chunks} remat ragged_dot_general ops "
            f"(unfused={unfused_dots}, fused={fused_dots})."
        ),
    )

  def test_routed_moe_runtime_tp_guard_rejects_tp_gt_1(self):
    if jax.device_count() < 2:
      self.skipTest("requires >= 2 CPU devices")
    # Build a valid TP=1 config, then attach it to a TP=2 mesh to exercise RoutedMoE's trace-time guard.
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        run_name="runtime_tp_guard",
        hardware="cpu",
        ici_fsdp_parallelism=1,
        ici_expert_parallelism=1,
        ici_tensor_parallelism=1,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=128,
        base_mlp_dim=128,
        base_moe_mlp_dim=128,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        use_gmm_v2_heuristic_tiling=False,
        prefuse_moe_weights=True,
        moe_unsliced_prefused_wi=True,
        wi_tile_fwd_mlp_dim=256,
        wo_tile_dlhs_mlp_dim=128,
        remat_policy="full",
        moe_gmm_fusion_mode="swiglu_fwd",
    )
    tp_mesh = Mesh(np.array(jax.devices()[:2]).reshape((1, 2)), ("expert", "tensor"))
    with tp_mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=4,
          num_experts_per_tok=2,
          mesh=tp_mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=128,
          weight_dtype=cfg.weight_dtype,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
      x = jnp.zeros((2, 4, 128), cfg.dtype)
      with self.assertRaisesRegex(ValueError, "requires tensor parallelism = 1"):
        layer(x)

  def test_default_off_eager_software_pipeline_shard_map_does_not_regress(self):
    if jax.device_count() < 2:
      self.skipTest("requires >= 2 CPU devices")
    # Default moe_gmm_fusion_mode='none' with software_pipeline must keep working eagerly (without jax.jit).
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        run_name="eager_swpipe_default_off",
        hardware="cpu",
        ici_fsdp_parallelism=-1,
        ici_expert_parallelism=2,
        ici_tensor_parallelism=1,
        per_device_batch_size=1,
        max_target_length=8,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=16,
        base_mlp_dim=16,
        base_moe_mlp_dim=16,
        sparse_matmul=True,
        megablox=False,
        use_ring_of_experts=True,
        use_ragged_sort=True,
        ragged_gather_fallback=True,
        ragged_gather_reduce_fallback=True,
        num_moe_token_chunks=2,
        moe_ring_pipeline_mode="software_pipeline",
        moe_gmm_fusion_mode="none",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=4,
          num_experts_per_tok=2,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=16,
          weight_dtype=cfg.weight_dtype,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
      x = jax.random.normal(jax.random.key(7), (jax.device_count(), 8, 16), cfg.dtype)
      out, _, _ = layer(x)
      self.assertEqual(out.shape, x.shape)

  @parameterized.named_parameters(
      ("mismatched_wo_fwd_tile_swiglu_fwd_bwd", "swiglu_fwd_bwd", "bfloat16", 16, 32, 48, 80, 64, 240, None),
      ("dlhs_gt_fwd_swiglu_fwd_bwd", "swiglu_fwd_bwd", "bfloat16", 16, 32, 32, 128, 64, 128, None),
      ("mismatched_wo_dlhs_tile_full", "full", "bfloat16", 16, 32, 48, 80, 64, None, 80),
      # tile_m=8 under bf16 exercises fused_m_pad_align LCM sublane alignment with mocked kernels
      # (v6e supports 8-sublane tiles while v7x requires tile_m % 16 == 0).
      ("small_tile_m8_bf16_swiglu_fwd_bwd", "swiglu_fwd_bwd", "bfloat16", 6, 8, 8, 8, 32, 32, None),
      ("small_tile_m8_bf16_full", "full", "bfloat16", 6, 8, 8, 8, 32, None, 32),
      ("small_tile_m8_fp32_full", "full", "float32", 6, 8, 8, 8, 24, None, 24),
  )
  def test_fused_row_padding_uses_wo_tiles_and_sublane_packing(
      self,
      fusion_mode: str,
      dtype_str: str,
      seq: int,
      wi_fwd_m: int,
      wo_fwd_m: int,
      wo_dlhs_m: int,
      want_silu_m: int,
      want_dswiglu_m: int | None,
      want_dswiglu_bwd_m: int | None,
  ):
    if jax.device_count() < 2 or jax.device_count() % 2 != 0:
      self.skipTest("requires an even number of >= 2 devices")
    emb, mlp = 128, 128
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
        run_name=f"pad_align_{fusion_mode}_{dtype_str}",
        hardware="tpu",
        dtype=dtype_str,
        weight_dtype="float32",
        ici_fsdp_parallelism=-1,
        ici_expert_parallelism=2,
        ici_tensor_parallelism=1,
        per_device_batch_size=1,
        max_target_length=seq,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=emb,
        base_mlp_dim=mlp,
        base_moe_mlp_dim=mlp,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        use_gmm_v2_heuristic_tiling=False,
        prefuse_moe_weights=True,
        moe_unsliced_prefused_wi=True,
        use_ring_of_experts=True,
        use_ragged_sort=True,
        ragged_gather_fallback=True,
        ragged_gather_reduce_fallback=True,
        wi_tile_fwd_batch_seq=wi_fwd_m,
        wi_tile_fwd_embed_dim=emb,
        wi_tile_fwd_mlp_dim=2 * mlp,
        wo_tile_fwd_batch_seq=wo_fwd_m,
        wo_tile_fwd_embed_dim=emb,
        wo_tile_fwd_mlp_dim=mlp,
        wo_tile_dlhs_batch_seq=wo_dlhs_m,
        wo_tile_dlhs_embed_dim=emb,
        wo_tile_dlhs_mlp_dim=mlp,
        remat_policy="full",
        moe_gmm_fusion_mode=fusion_mode,
    )
    seen: dict[str, list[int]] = {"gmm_silu": [], "gmm_dswiglu": [], "gmm_dswiglu_bwd": []}

    def _fake_gmm_silu(lhs, rhs, group_sizes, preferred_element_type, tiling, *, return_pre_act=False, **_kw):
      del group_sizes, tiling
      ops._validate_fused_m_alignment("gmm_silu", lhs.shape[0], lhs.dtype, preferred_element_type)  # pylint: disable=protected-access
      seen["gmm_silu"].append(lhs.shape[0])
      h = jax.lax.dot_general(lhs, rhs[0], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
      gate, up = jnp.split(h, 2, axis=-1)
      act = (jax.nn.silu(gate) * up).astype(preferred_element_type)
      if return_pre_act:
        return act, gate.astype(preferred_element_type), up.astype(preferred_element_type)
      return act

    def _fake_gmm_dswiglu(act, wo, gate, up, group_sizes, preferred_element_type, tiling, **_kw):
      del group_sizes, tiling
      ops._validate_fused_m_alignment(  # pylint: disable=protected-access
          "gmm_dswiglu", act.shape[0], act.dtype, gate.dtype, up.dtype, preferred_element_type
      )
      seen["gmm_dswiglu"].append(act.shape[0])
      return jax.lax.dot_general(act, wo[0], (((1,), (0,)), ((), ())), preferred_element_type=preferred_element_type)

    def _fake_gmm_dswiglu_bwd(
        dout, act, gate, up, wo, group_sizes, *, preferred_element_type=jnp.bfloat16, row_scale=None, **_kw
    ):
      del group_sizes
      ops._validate_fused_m_alignment(  # pylint: disable=protected-access
          "gmm_dswiglu_bwd", dout.shape[0], dout.dtype, act.dtype, gate.dtype, up.dtype, preferred_element_type
      )
      seen["gmm_dswiglu_bwd"].append(dout.shape[0])
      dot = jnp.zeros((dout.shape[0],), jnp.float32) if row_scale is not None else None
      return (
          jnp.zeros_like(gate, dtype=preferred_element_type),
          jnp.zeros_like(up, dtype=preferred_element_type),
          dot,
          jnp.zeros_like(wo),
      )

    def _fake_gmm(*, lhs, rhs, preferred_element_type=jnp.bfloat16, **_kw):
      return jax.lax.dot_general(lhs, rhs[0], (((1,), (0,)), ((), ())), preferred_element_type=preferred_element_type)

    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with (
        mesh,
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
        mock.patch.object(moe.mblx, "gmm_silu", side_effect=_fake_gmm_silu),
        mock.patch.object(moe.mblx, "gmm_dswiglu", side_effect=_fake_gmm_dswiglu),
        mock.patch.object(moe.mblx, "gmm_dswiglu_bwd", side_effect=_fake_gmm_dswiglu_bwd),
        mock.patch.object(moe.mblx, "gmm", side_effect=_fake_gmm),
    ):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=4,
          num_experts_per_tok=2,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=mlp,
          weight_dtype=cfg.weight_dtype,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
      graphdef, params, rest = nnx.split(layer, nnx.Param, ...)
      p_shd = sharding.get_input_data_sharding(cfg, mesh)
      x = jax.device_put(jax.random.normal(jax.random.key(13), (jax.device_count(), seq, emb), cfg.dtype), p_shd)

      def loss_fn(p, x_in):
        out, _, _ = nnx.merge(graphdef, p, rest)(x_in)
        return jnp.sum(out.astype(jnp.float32))

      # Lowering traces both forward and backward through shard_map + custom VJPs without slow CPU LLVM codegen.
      jax.jit(jax.grad(loss_fn, argnums=(0, 1))).lower(params, x)

    self.assertEqual(seen["gmm_silu"], [want_silu_m])
    if want_dswiglu_m is not None:
      self.assertEqual(seen["gmm_dswiglu"], [want_dswiglu_m])
    if want_dswiglu_bwd_m is not None:
      self.assertEqual(seen["gmm_dswiglu_bwd"], [want_dswiglu_bwd_m])


def _assert_rel_close(got, ref, *, tol: float = 2e-2, err_msg: str = ""):
  """Asserts `got` matches `ref` with relative `atol = tol * max(|ref|)` so zero tensors cannot pass."""
  got_f32 = np.asarray(got, np.float32)
  ref_f32 = np.asarray(ref, np.float32)
  scale = max(float(np.abs(ref_f32).max()), 1e-6)
  np.testing.assert_allclose(got_f32, ref_f32, rtol=tol, atol=tol * scale, err_msg=err_msg)


def _unfused_swiglu_ref(lhs, wi, gs, go=None):
  """Computes unfused reference SwiGLU output via Tokamax `ops.gmm`."""
  h = ops.gmm(
      lhs,
      wi,
      gs,
      preferred_element_type=lhs.dtype,
      tiling=(128, 128, 256) * 3,
      group_offset=go,
      use_tokamax_backend=True,
      use_gmm_v2=True,
      use_gmm_v2_heuristic_tiling=False,
  )
  gate, up = jnp.split(h.astype(jnp.float32), 2, axis=-1)
  return (jax.nn.silu(gate) * up).astype(lhs.dtype)


@pytest.mark.tpu_only
class MoeGmmFusionModeTpuTest(parameterized.TestCase):
  """TPU parity and HLO tests for upstream Tokamax gmm_silu / gmm_dswiglu / RoutedMoE."""

  _dswiglu_bwd_ref_cache: dict[bool, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
  _routed_moe_ref_cache: dict[
      tuple[int, str, int, int, int, int],
      tuple[np.ndarray, list[tuple[object, np.ndarray]], np.ndarray, str],
  ] = {}

  @classmethod
  def tearDownClass(cls):
    cls._dswiglu_bwd_ref_cache.clear()
    cls._routed_moe_ref_cache.clear()
    super().tearDownClass()

  def setUp(self):
    """Skips when running off TPU or on Tokamax <= 0.0.18 without multi-output gmm_fuser."""
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("TPU-only test")
    if (
        ops.gmm_fuser is None
        or ops.tokamax_gmm_v2 is None
        or ops.tokamax_tgmm_v2 is None
        or ops.op_fusion is None
        or not hasattr(ops.tokamax_gmm_v2, "FusedOutRefs")
        or not hasattr(ops.gmm_fuser, "gmm_v2_fusible")
    ):
      self.skipTest("requires upstream tokamax with multi-output gmm_fuser (FusedOutRefs, tokamax > 0.0.18)")

  @parameterized.named_parameters(
      ("buf_default_go0", None, None),
      ("buf2_go0", 2, None),
      ("buf2_go2", 2, 2),
  )
  def test_gmm_silu_tpu_fwd_and_bwd_parity(self, buf_count: int | None, go_val: int | None):
    if buf_count is not None and not ops._upstream_gmm_supports_rhs_buffer_count(  # pylint: disable=protected-access
        ops.tokamax_gmm_v2
    ):
      self.skipTest("requires upstream tokamax with TileSizes.rhs_buffer_count")
    m, k, n, g_total, g_local = 512, 256, 256, 4, 2
    if go_val is None:
      g_local = g_total
      gs = jnp.array([128, 64, 192, 128], jnp.int32)
      go = None
    else:
      gs = jnp.array([128, 64, 192, 128], jnp.int32)
      go = jnp.array(go_val, jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(11), 3)
    lhs = (jax.random.normal(k0, (m, k), jnp.float32) * 0.25).astype(jnp.bfloat16)
    wi = (jax.random.normal(k1, (g_local, k, 2 * n), jnp.float32) * 0.05).astype(jnp.bfloat16)
    dout = (jax.random.normal(k2, (m, n), jnp.float32) * 0.1).astype(jnp.bfloat16)
    tiling = (128, 256, 2 * n, 128, 256, 256, 128, 256, 256)

    # Undifferentiated forward parity.
    ref_y = jax.jit(lambda x, w: _unfused_swiglu_ref(x, w, gs, go))(lhs, wi)
    got_y = jax.jit(
        lambda x, w: ops.gmm_silu(
            x, w, gs, jnp.bfloat16, tiling, group_offset=go, fwd_rhs_buffer_count=buf_count, return_pre_act=False
        )
    )(lhs, wi)
    _assert_rel_close(got_y, ref_y, tol=2e-2, err_msg="gmm_silu fwd mismatch")

    # Differentiated forward + backward parity (return_pre_act=False).
    def ref_loss(x, w):
      y = _unfused_swiglu_ref(x, w, gs, go)
      return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32))

    def fused_loss(x, w):
      y = ops.gmm_silu(
          x, w, gs, jnp.bfloat16, tiling, group_offset=go, fwd_rhs_buffer_count=buf_count, return_pre_act=False
      )
      return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32))

    ref_dlhs, ref_dwi = jax.jit(jax.grad(ref_loss, argnums=(0, 1)))(lhs, wi)
    got_dlhs, got_dwi = jax.jit(jax.grad(fused_loss, argnums=(0, 1)))(lhs, wi)
    _assert_rel_close(got_dlhs, ref_dlhs, tol=3e-2, err_msg="gmm_silu dlhs mismatch")
    _assert_rel_close(got_dwi, ref_dwi, tol=3e-2, err_msg="gmm_silu dwi mismatch")

  @parameterized.product(
      with_row_scale=(False, True),
      transpose_drhs=(False, True),
      use_dlhs_transpose_rhs=(False, True),
  )
  def test_gmm_dswiglu_bwd_tpu_parity(
      self,
      with_row_scale: bool,
      transpose_drhs: bool,
      use_dlhs_transpose_rhs: bool,
  ):
    if transpose_drhs and not ops._upstream_tgmm_supports_transpose_out(  # pylint: disable=protected-access
        ops.tokamax_tgmm_v2, ops.gmm_fuser
    ):
      self.skipTest("requires upstream tokamax with tgmm_v2(transpose_out=True)")
    m, emb, mlp, g = 512, 256, 256, 4
    gs = jnp.array([100, 0, 212, 200], jnp.int32)
    tiling = (128, 256, 256, 128, 256, mlp, 128, 256, 256)
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(23), 5)
    gate = (jax.random.normal(k0, (m, mlp), jnp.float32) * 0.4).astype(jnp.bfloat16)
    up = (jax.random.normal(k1, (m, mlp), jnp.float32) * 0.4).astype(jnp.bfloat16)
    wo = (jax.random.normal(k2, (g, mlp, emb), jnp.float32) * 0.05).astype(jnp.bfloat16)
    dout = (jax.random.normal(k3, (m, emb), jnp.float32) * 0.1).astype(jnp.bfloat16)
    row_scale = jax.random.uniform(k4, (m,), jnp.float32, minval=0.1, maxval=1.0) if with_row_scale else None
    act = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(jnp.bfloat16)

    if with_row_scale not in self._dswiglu_bwd_ref_cache:

      def _ref(g_in, u_in, wo_in, rs_in):
        a = (jax.nn.silu(g_in.astype(jnp.float32)) * u_in.astype(jnp.float32)).astype(jnp.bfloat16)
        y = jax.lax.ragged_dot(a, wo_in, gs, preferred_element_type=jnp.float32)
        if rs_in is not None:
          y = y * rs_in[:, None]
        return jnp.sum(y * dout.astype(jnp.float32))

      r_dgate, r_dup, r_dwo, r_dot = jax.jit(jax.grad(_ref, argnums=(0, 1, 2, 3)))(
          gate, up, wo, row_scale if with_row_scale else jnp.ones((m,), jnp.float32)
      )
      self._dswiglu_bwd_ref_cache[with_row_scale] = (
          np.asarray(r_dgate, np.float32),
          np.asarray(r_dup, np.float32),
          np.asarray(r_dwo, np.float32),
          np.asarray(r_dot, np.float32),
      )
    ref_dgate, ref_dup, ref_dwo, ref_dot = self._dswiglu_bwd_ref_cache[with_row_scale]
    if transpose_drhs:
      ref_dwo = ref_dwo.swapaxes(1, 2)

    got_dgate, got_dup, got_dot, got_dwo = jax.jit(
        lambda: ops.gmm_dswiglu_bwd(
            dout,
            act,
            gate,
            up,
            wo,
            gs,
            preferred_element_type=jnp.bfloat16,
            tiling=tiling,
            row_scale=row_scale,
            use_dlhs_transpose_rhs=use_dlhs_transpose_rhs,
            transpose_drhs=transpose_drhs,
        )
    )()
    _assert_rel_close(got_dgate, ref_dgate, tol=3e-2, err_msg="gmm_dswiglu_bwd dgate mismatch")
    _assert_rel_close(got_dup, ref_dup, tol=3e-2, err_msg="gmm_dswiglu_bwd dup mismatch")
    _assert_rel_close(got_dwo, ref_dwo, tol=3e-2, err_msg="gmm_dswiglu_bwd dwo mismatch")
    if with_row_scale:
      self.assertIsNotNone(got_dot)
      _assert_rel_close(got_dot, ref_dot, tol=3e-2, err_msg="gmm_dswiglu_bwd router dot mismatch")
    else:
      self.assertIsNone(got_dot)

  @parameterized.parameters(False, True)
  def test_paired_gmm_silu_and_gmm_dswiglu_tpu_parity(self, use_anchor: bool):
    if use_anchor and not ops._upstream_tgmm_supports_transpose_out(  # pylint: disable=protected-access
        ops.tokamax_tgmm_v2, ops.gmm_fuser
    ):
      self.skipTest("requires upstream tokamax with tgmm_v2(transpose_out=True)")
    m, emb, mlp, g = 512, 256, 256, 4
    gs = jnp.array([128, 128, 128, 128], jnp.int32)
    wi_tiling = (128, 256, 2 * mlp, 128, 256, 256, 128, 256, 256)
    wo_tiling = (128, 256, 256, 128, 256, mlp, 128, 256, 256)
    k0, k1, k2, k3 = jax.random.split(jax.random.key(31), 4)
    lhs = (jax.random.normal(k0, (m, emb), jnp.float32) * 0.25).astype(jnp.bfloat16)
    wi = (jax.random.normal(k1, (g, emb, 2 * mlp), jnp.float32) * 0.05).astype(jnp.bfloat16)
    wo = (jax.random.normal(k2, (g, mlp, emb), jnp.float32) * 0.05).astype(jnp.bfloat16)
    dout = (jax.random.normal(k3, (m, emb), jnp.float32) * 0.1).astype(jnp.bfloat16)

    def _ref(x, w_in, w_out):
      h = jax.lax.ragged_dot(x, w_in, gs, preferred_element_type=jnp.float32)
      gate, up = jnp.split(h, 2, axis=-1)
      a = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
      y = jax.lax.ragged_dot(a, w_out, gs, preferred_element_type=jnp.float32)
      return jnp.sum(y * dout.astype(jnp.float32))

    def _fused(x, w_in, w_out):
      act, gate, up = ops.gmm_silu(x, w_in, gs, jnp.bfloat16, wi_tiling, return_pre_act=True)
      if use_anchor:
        anchor = jnp.zeros((g, emb, mlp), jnp.bfloat16)

        @jax.custom_vjp
        def _t_anchor(w_p):
          del w_p
          return anchor

        def _t_fwd(w_p):
          del w_p
          return anchor, None

        def _t_bwd(_, g_t):
          return (g_t.swapaxes(1, 2),)

        _t_anchor.defvjp(_t_fwd, _t_bwd)
        y = ops.gmm_dswiglu(
            act,
            jax.lax.stop_gradient(w_out),
            gate,
            up,
            gs,
            jnp.bfloat16,
            wo_tiling,
            rhs_transposed_anchor=_t_anchor(w_out),
        )
      else:
        y = ops.gmm_dswiglu(act, w_out, gate, up, gs, jnp.bfloat16, wo_tiling)
      return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32))

    ref_grads = jax.jit(jax.grad(_ref, argnums=(0, 1, 2)))(lhs, wi, wo)
    got_grads = jax.jit(jax.grad(_fused, argnums=(0, 1, 2)))(lhs, wi, wo)
    for name, g_got, g_ref in zip(("dlhs", "dwi", "dwo"), got_grads, ref_grads, strict=True):
      _assert_rel_close(g_got, g_ref, tol=3e-2, err_msg=f"paired gmm_silu+gmm_dswiglu {name} mismatch")

  @parameterized.named_parameters(
      ("swiglu_fwd", "swiglu_fwd", 0, False, 1, "none", 128, 128, 128, 128),
      ("swiglu_fwd_bwd", "swiglu_fwd_bwd", 0, False, 1, "none", 128, 128, 128, 128),
      ("full", "full", 0, False, 1, "none", 128, 128, 128, 128),
      ("full_pipelined_2chunks", "full", 0, False, 2, "software_pipeline", 128, 128, 128, 128),
      ("full_with_rhs_buf2_and_transpose_wo_drhs", "full", 2, True, 1, "none", 128, 128, 128, 128),
      ("swiglu_fwd_bwd_mismatched_wo_tiles", "swiglu_fwd_bwd", 0, False, 1, "none", 48, 64, 128, 256),
      ("swiglu_fwd_bwd_dlhs_gt_fwd_wo_tiles", "swiglu_fwd_bwd", 0, False, 1, "none", 48, 64, 64, 256),
      ("full_mismatched_wo_tiles", "full", 0, False, 1, "none", 48, 64, 128, 256),
  )
  def test_routed_moe_end_to_end_tpu_parity(
      self,
      fusion_mode: str,
      wi_rhs_buf: int,
      transpose_wo_drhs: bool,
      n_chunks: int,
      pipeline_mode: str,
      seq: int,
      wi_tile_m: int,
      wo_tile_fwd_m: int,
      wo_tile_dlhs_m: int,
  ):
    if jax.device_count() < 4:
      self.skipTest("requires >= 4 TPU devices")
    if wi_rhs_buf >= 2 and not ops._upstream_gmm_supports_rhs_buffer_count(  # pylint: disable=protected-access
        ops.tokamax_gmm_v2
    ):
      self.skipTest("requires upstream tokamax with TileSizes.rhs_buffer_count")
    if transpose_wo_drhs and not ops._upstream_tgmm_supports_transpose_out(  # pylint: disable=protected-access
        ops.tokamax_tgmm_v2, ops.gmm_fuser
    ):
      self.skipTest("requires upstream tokamax with tgmm_v2(transpose_out=True)")
    # emb=2048 satisfies SparseCore ragged_gather_reduce_v2 column partitioning on both TPU v6e and v7x.
    emb, tile_embed, mlp, num_experts, topk = 2048, 1024, 256, 4, 2
    batch = jax.device_count()

    def _make_cfg(mode: str, rhs_buf: int, transpose_wo: bool):
      return pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          skip_jax_distributed_system=True,
          run_name=f"routed_moe_fusion_{mode}",
          hardware="tpu",
          dtype="bfloat16",
          weight_dtype="float32",
          ici_fsdp_parallelism=-1,
          ici_expert_parallelism=2,
          ici_tensor_parallelism=1,
          per_device_batch_size=1,
          max_target_length=seq,
          base_emb_dim=emb,
          base_mlp_dim=mlp,
          base_moe_mlp_dim=mlp,
          num_experts=num_experts,
          num_experts_per_tok=topk,
          sparse_matmul=True,
          megablox=False,
          use_tokamax_gmm=True,
          use_gmm_v2=True,
          use_gmm_v2_heuristic_tiling=False,
          prefuse_moe_weights=True,
          moe_unsliced_prefused_wi=True,
          use_ring_of_experts=True,
          use_ragged_sort=True,
          num_moe_token_chunks=n_chunks,
          moe_ring_pipeline_mode=pipeline_mode,
          wi_tile_fwd_batch_seq=wi_tile_m,
          wi_tile_fwd_embed_dim=tile_embed,
          wi_tile_fwd_mlp_dim=2 * mlp,
          wi_tile_dlhs_batch_seq=wi_tile_m,
          wi_tile_dlhs_embed_dim=tile_embed,
          wi_tile_dlhs_mlp_dim=256,
          wi_tile_drhs_batch_seq=wi_tile_m,
          wi_tile_drhs_embed_dim=tile_embed,
          wi_tile_drhs_mlp_dim=256,
          wo_tile_fwd_batch_seq=wo_tile_fwd_m,
          wo_tile_fwd_embed_dim=tile_embed,
          wo_tile_fwd_mlp_dim=mlp,
          wo_tile_dlhs_batch_seq=wo_tile_dlhs_m,
          wo_tile_dlhs_embed_dim=tile_embed,
          wo_tile_dlhs_mlp_dim=mlp,
          wo_tile_drhs_batch_seq=wo_tile_dlhs_m,
          wo_tile_drhs_embed_dim=tile_embed,
          wo_tile_drhs_mlp_dim=mlp,
          wi_tile_fwd_rhs_buffer_count=rhs_buf,
          moe_transpose_wo_drhs=transpose_wo,
          moe_gmm_fusion_mode=mode,
          remat_policy="custom",
          moe_x_sorted="device",
          moe_mlpwi_0="remat",
          moe_mlpwi_1="remat",
          moe_mlpwo="remat",
          mlpwi_0="remat",
          mlpwo="remat",
      )

    cfg_got = _make_cfg(fusion_mode, wi_rhs_buf, transpose_wo_drhs)
    devices = maxtext_utils.create_device_mesh(cfg_got)
    mesh = Mesh(devices, cfg_got.mesh_axes)

    def _build_layer(cfg):
      return moe.RoutedMoE(
          config=cfg,
          num_experts=num_experts,
          num_experts_per_tok=topk,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=mlp,
          weight_dtype=cfg.weight_dtype,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )

    k0, k1 = jax.random.split(jax.random.key(55), 2)
    x_in = jax.random.normal(k0, (batch, seq, emb), jnp.bfloat16) * 0.25
    cot = jax.random.normal(k1, (batch, seq, emb), jnp.bfloat16) * 0.1

    def _eval(cfg):
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        layer = _build_layer(cfg)
        graphdef, params, rest = nnx.split(layer, nnx.Param, ...)
        p_shd = sharding.get_input_data_sharding(cfg, mesh)
        x_s = jax.device_put(x_in, p_shd)
        cot_s = jax.device_put(cot, p_shd)

        def loss_fn(p, x_arg):
          def _rematted(p_in, x_in_arg):
            m_obj = nnx.merge(graphdef, p_in, rest)
            out, _, _ = m_obj(x_in_arg)
            return out

          out = jax.checkpoint(
              _rematted,
              policy=jax.checkpoint_policies.save_only_these_names("moe_x_sorted"),
          )(p, x_arg)
          return jnp.sum(out.astype(jnp.float32) * cot_s.astype(jnp.float32)), out

        fn = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))
        compiled = fn.lower(params, x_s).compile()
        hlo = compiled.as_text()
        (_, out), (param_grads, dx) = compiled(params, x_s)
        pg_leaves = [(path, np.asarray(g, np.float32)) for path, g in jax.tree_util.tree_leaves_with_path(param_grads)]
        return np.asarray(out, np.float32), pg_leaves, np.asarray(dx, np.float32), hlo

    ref_key = (n_chunks, pipeline_mode, seq, wi_tile_m, wo_tile_fwd_m, wo_tile_dlhs_m)
    if ref_key not in self._routed_moe_ref_cache:
      self._routed_moe_ref_cache[ref_key] = _eval(_make_cfg("none", 0, False))
    ref_out, ref_pg_leaves, ref_dx, hlo_ref = self._routed_moe_ref_cache[ref_key]
    got_out, got_pg_leaves, got_dx, hlo_got = _eval(cfg_got)

    _assert_rel_close(got_out, ref_out, tol=2e-2, err_msg="RoutedMoE output mismatch")
    _assert_rel_close(got_dx, ref_dx, tol=2e-2, err_msg="RoutedMoE dx mismatch")
    for (path, g_got), (ref_path, g_ref) in zip(got_pg_leaves, ref_pg_leaves, strict=True):
      self.assertEqual(path, ref_path)
      _assert_rel_close(g_got, g_ref, tol=3e-2, err_msg=f"Param grad mismatch at {path}")
    if fusion_mode == "full":
      # Under remat saving only moe_x_sorted, "full" drops exactly n_chunks rematerialized forward wo GMMs.
      ref_gmm_calls = len(re.findall(r"custom-call\([^)]*\).*tpu_custom_call", hlo_ref))
      got_gmm_calls = len(re.findall(r"custom-call\([^)]*\).*tpu_custom_call", hlo_got))
      self.assertEqual(
          got_gmm_calls,
          ref_gmm_calls - n_chunks,
          msg=(
              f"Expected fusion_mode='full' to drop exactly {n_chunks} remat Pallas custom-calls "
              f"({got_gmm_calls} vs {ref_gmm_calls})."
          ),
      )


if __name__ == "__main__":
  absltest.main()
