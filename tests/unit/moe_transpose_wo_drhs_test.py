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

"""CPU config/dispatch/sharding and TPU parity/HLO tests for moe_transpose_wo_drhs."""

import functools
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
from jax.sharding import AxisType
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.common.common_types import ShardMode
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.kernels.megablox import ops
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as forked_gmm_v2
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
import qwix
import yaml

_TILES = forked_gmm_v2.TileSizes(256, 1024, 256)
_HEUR = forked_gmm_v2.calculate_tiling


def _base_valid_kwargs(**overrides):
  """Returns baseline valid kwargs for testing moe_transpose_wo_drhs."""
  base = {
      "skip_jax_distributed_system": True,
      "sparse_matmul": True,
      "megablox": False,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "use_gmm_v2_heuristic_tiling": False,
      "moe_transpose_wo_drhs": True,
  }
  base.update(overrides)
  return base


def _old_tgmm_fn(
    lhs,
    rhs,
    group_sizes,
    num_actual_groups,
    rhs_scale=None,
    group_offset=None,
    partial_sum=None,
    *,
    tile_info=None,
    vmem_limit_bytes=None,
    preferred_element_type=None,
):
  """Simulates tokamax <= 0.0.18 tgmm_v2 without transpose_out."""
  del lhs, rhs, group_sizes, num_actual_groups, rhs_scale, group_offset, partial_sum
  del tile_info, vmem_limit_bytes, preferred_element_type
  return jnp.zeros((2, 1024, 256), jnp.bfloat16)


class MoeTransposeWoDrhsConfigTest(parameterized.TestCase):
  """CPU tests for moe_transpose_wo_drhs config/base.yml/env parity and validation on MaxTextConfig, RLConfig, and M3."""

  def test_default_is_false_and_base_yml_matches(self):
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
    )
    self.assertFalse(cfg.moe_transpose_wo_drhs)
    rl_cfg = config_types.RLConfig(run_name="rl_default", model_name="qwen3-4b")
    self.assertFalse(rl_cfg.moe_transpose_wo_drhs)
    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"), "r", encoding="utf-8") as f:
      base_yaml = yaml.safe_load(f)
    self.assertIs(base_yaml["moe_transpose_wo_drhs"], False)
    # Verify M_MOE_TRANSPOSE_WO_DRHS env override is picked up via base.yml key scan.
    env_kwargs = _base_valid_kwargs()
    env_kwargs.pop("moe_transpose_wo_drhs")
    with mock.patch.dict(os.environ, {"M_MOE_TRANSPOSE_WO_DRHS": "true"}):
      cfg_env = pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          **env_kwargs,
      )
    self.assertTrue(cfg_env.moe_transpose_wo_drhs)

  def test_valid_config_accepted_on_maxtext_and_rl(self):
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        **_base_valid_kwargs(),
    )
    self.assertTrue(cfg.moe_transpose_wo_drhs)
    rl_cfg = config_types.RLConfig(
        run_name="rl_transpose_wo",
        model_name="qwen3-4b",
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        use_gmm_v2_heuristic_tiling=False,
        moe_transpose_wo_drhs=True,
    )
    self.assertTrue(rl_cfg.moe_transpose_wo_drhs)

  @parameterized.named_parameters(
      (
          "qwix_fp8_full_no_qwag",
          {"quantization": "fp8_full", "use_qwix_quantization": True, "shard_embed_moe_on_fsdp": False},
      ),
      (
          "qwix_int8_dot_general_only",
          {"quantization": "int8", "use_qwix_quantization": True, "shard_embed_moe_on_fsdp": False},
      ),
      (
          "qwix_weight_sparsity_unquantized",
          {"quantization": "", "use_qwix_quantization": True, "weight_sparsity_n": 2, "weight_sparsity_m": 4},
      ),
  )
  def test_non_qarray_quantized_configs_accepted(self, overrides):
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        **_base_valid_kwargs(**overrides),
    )
    self.assertTrue(cfg.moe_transpose_wo_drhs)
    rl_kwargs = {
        "run_name": "rl_transpose_wo_quant",
        "model_name": "qwen3-4b",
        "sparse_matmul": True,
        "megablox": False,
        "use_tokamax_gmm": True,
        "use_gmm_v2": True,
        "use_gmm_v2_heuristic_tiling": False,
        "moe_transpose_wo_drhs": True,
    }
    rl_kwargs.update(overrides)
    rl_cfg = config_types.RLConfig(**rl_kwargs)
    self.assertTrue(rl_cfg.moe_transpose_wo_drhs)

  @parameterized.named_parameters(
      ("gpu_hardware", {"hardware": "gpu"}, "hardware not in"),
      ("gpu_multiprocess_hardware", {"hardware": "gpu_multiprocess"}, "hardware not in"),
      ("sparse_matmul_false", {"sparse_matmul": False}, "sparse_matmul=True"),
      ("tokamax_false", {"use_tokamax_gmm": False, "use_gmm_v2": False}, "use_tokamax_gmm=True"),
      ("gmm_v2_false", {"use_gmm_v2": False}, "use_gmm_v2=True"),
      ("heuristic_true", {"use_gmm_v2_heuristic_tiling": True}, "use_gmm_v2_heuristic_tiling=False"),
      ("te_grouped_gemm", {"use_te_grouped_gemm": True, "use_tokamax_gmm": False}, "use_te_grouped_gemm=False"),
      ("te_moe_block", {"te_moe_block": True, "prefuse_moe_weights": True}, "te_moe_block=False"),
      ("wo_fsdp_on_mlp", {"moe_wo_fsdp_on_mlp": True}, "moe_wo_fsdp_on_mlp=False"),
      ("shard_exp_on_fsdp", {"shard_exp_on_fsdp": True}, "shard_exp_on_fsdp=False"),
      ("use_2d_fsdp_sharding", {"use_2d_fsdp_sharding": True}, "use_2d_fsdp_sharding=False"),
      (
          "flat_fsdp_weights",
          {"moe_flat_fsdp_weights": True, "shard_embed_moe_on_fsdp": True},
          "moe_flat_fsdp_weights=False",
      ),
      ("accumulate_chunk_wgrad", {"moe_accumulate_chunk_wgrad": True}, "moe_accumulate_chunk_wgrad=False"),
      ("two_stage_ag", {"moe_fsdp_use_two_stage_all_gather": True}, "moe_fsdp_use_two_stage_all_gather=False"),
      ("fused_gmm3d", {"moe_use_fused_gmm3d": True}, "moe_use_fused_gmm3d=False"),
      ("prefetch_fsdp", {"prefetch_fsdp_weights": True}, "prefetch_fsdp_weights=False"),
      ("batch_split", {"use_batch_split_schedule": True}, "use_batch_split_schedule=False"),
      ("fp8_moe", {"fp8_moe": True}, "fp8_moe=False"),
      ("expert_replicas", {"expert_replicas_per_device": 1}, "expert_replicas_per_device=0"),
      ("vllm_rpa", {"attention": "vllm_rpa"}, "attention not in"),
      ("vllm_batched_rpa", {"attention": "vllm_batched_rpa"}, "attention not in"),
      (
          "aqt_int8_non_qwix",
          {"quantization": "int8", "use_qwix_quantization": False},
          "use_qwix_quantization=True when quantization is enabled",
      ),
      (
          "fp8_non_qwix",
          {"quantization": "fp8", "use_qwix_quantization": False},
          "use_qwix_quantization=True when quantization is enabled",
      ),
      (
          "serve_fp8_weight",
          {"quantization": "serve_fp8_weight", "weight_dtype": "float8_e4m3fn"},
          "quantization != 'serve_fp8_weight'",
      ),
      (
          "serve_fp8_weight_with_qwix",
          {"quantization": "serve_fp8_weight", "weight_dtype": "float8_e4m3fn", "use_qwix_quantization": True},
          "quantization != 'serve_fp8_weight'",
      ),
      (
          "qwag_embed_moe",
          {"quantization": "fp8_full", "use_qwix_quantization": True, "shard_embed_moe_on_fsdp": True},
          "no Qwix QWAG gather on embed_moe",
      ),
  )
  def test_unmet_prerequisites_rejected(self, overrides, expected_msg: str):
    with self.assertRaisesRegex(ValueError, f"moe_transpose_wo_drhs=True requires:.*{expected_msg}"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          **_base_valid_kwargs(**overrides),
      )
    rl_kwargs = {
        "run_name": "rl_bad_transpose_wo",
        "model_name": "qwen3-4b",
        "sparse_matmul": True,
        "megablox": False,
        "use_tokamax_gmm": True,
        "use_gmm_v2": True,
        "use_gmm_v2_heuristic_tiling": False,
        "moe_transpose_wo_drhs": True,
    }
    rl_kwargs.update(overrides)
    with self.assertRaisesRegex(ValueError, f"moe_transpose_wo_drhs=True requires:.*{expected_msg}"):
      config_types.RLConfig(**rl_kwargs)

  def test_m3_rejects_moe_transpose_wo_drhs(self):
    stub = types.SimpleNamespace(num_experts=4, moe_transpose_wo_drhs=True)
    with self.assertRaisesRegex(ValueError, "moe_transpose_wo_drhs"):
      m3_moe.validate_moe_config(stub)


class MoeTransposeWoDrhsDispatchTest(parameterized.TestCase):
  """CPU tests for _tgmm_route, _call_tgmm_v2 capability guards, ops.gmm anchor checks, and CPU shard_map parity."""

  @parameterized.named_parameters(
      ("false_2d_upstream", (2, 2, False, _TILES), False, "upstream"),
      ("false_heuristic_upstream", (2, 2, False, _HEUR), False, "upstream"),
      ("true_2d_upstream", (2, 2, False, _TILES), True, "upstream"),
      ("true_3d_lhs_aligned_fuser", (3, 2, False, _TILES), True, "fuser"),
      ("true_3d_rhs_aligned_fuser", (2, 3, False, _TILES), True, "fuser"),
      ("true_3d_ps_upstream", (3, 2, True, _TILES), True, "upstream"),
      ("true_3d_unaligned_upstream", (3, 2, False, forked_gmm_v2.TileSizes(256, 1792, 256)), True, "upstream"),
  )
  def test_tgmm_route_with_transpose_out(self, args, transpose_out: bool, want: str):
    got = ops._tgmm_route(  # pylint: disable=protected-access
        *args,
        k_dim=1024 if args[0] == 3 else None,
        n_dim=256 if args[1] == 3 else None,
        transpose_out=transpose_out,
    )
    self.assertEqual(got, want)

  def test_tgmm_route_rejects_heuristic_with_transpose_out(self):
    with self.assertRaisesRegex(NotImplementedError, "transpose_out=True requires explicit tiling"):
      ops._tgmm_route(2, 2, False, _HEUR, transpose_out=True)  # pylint: disable=protected-access

  def test_call_tgmm_v2_transpose_out_wiring_and_guards(self):
    lhs = jnp.ones((512, 1024), jnp.bfloat16)
    rhs = jnp.ones((512, 256), jnp.bfloat16)
    gs = jnp.array([256, 256], jnp.int32)
    tiling = (256, 1024, 256) * 3
    out_t = jnp.zeros((2, 256, 1024), jnp.bfloat16)

    up_gmm = mock.Mock()
    new_up_tgmm = mock.Mock(tgmm_v2=mock.Mock(return_value=out_t))
    old_up_tgmm = mock.Mock(tgmm_v2=_old_tgmm_fn)
    fuser = mock.Mock(tgmm_v2_fusible=mock.Mock(return_value=out_t))
    old_fuser = mock.Mock(tgmm_v2_fusible=_old_tgmm_fn)
    fusion = mock.Mock(fuse=lambda f: f)

    # New Tokamax: 2D call routes to upstream with transpose_out=True.
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "tokamax_tgmm_v2", new_up_tgmm),
        mock.patch.object(ops, "op_fusion", fusion),
    ):
      out = ops._call_tgmm_v2(  # pylint: disable=protected-access
          lhs=lhs,
          rhs=rhs,
          group_sizes=gs,
          num_actual_groups=2,
          rhs_scale=None,
          group_offset=None,
          partial_sum=None,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_gmm_v2_heuristic_tiling=False,
          transpose_out=True,
      )
    self.assertEqual(out.shape, (2, 256, 1024))
    new_up_tgmm.tgmm_v2.assert_called_once()
    self.assertIs(new_up_tgmm.tgmm_v2.call_args.kwargs["transpose_out"], True)

    # New Tokamax: 3D aligned call routes to fuser with transpose_out=True.
    lhs_3d = jnp.ones((512, 8, 128), jnp.bfloat16)
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "tokamax_tgmm_v2", new_up_tgmm),
        mock.patch.object(ops, "op_fusion", fusion),
    ):
      out_fuser = ops._call_tgmm_v2(  # pylint: disable=protected-access
          lhs=lhs_3d,
          rhs=rhs,
          group_sizes=gs,
          num_actual_groups=2,
          rhs_scale=None,
          group_offset=None,
          partial_sum=None,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_gmm_v2_heuristic_tiling=False,
          transpose_out=True,
      )
    self.assertEqual(out_fuser.shape, (2, 256, 1024))
    fuser.tgmm_v2_fusible.assert_called_once()
    self.assertIs(fuser.tgmm_v2_fusible.call_args.kwargs["transpose_out"], True)

    # Old Tokamax (<= 0.0.18, lacks transpose_out): fails fast on both upstream and fuser routes.
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", old_fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "tokamax_tgmm_v2", old_up_tgmm),
        mock.patch.object(ops, "op_fusion", fusion),
        self.assertRaisesRegex(NotImplementedError, "transpose_out"),
    ):
      ops._call_tgmm_v2(  # pylint: disable=protected-access
          lhs=lhs,
          rhs=rhs,
          group_sizes=gs,
          num_actual_groups=2,
          rhs_scale=None,
          group_offset=None,
          partial_sum=None,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_gmm_v2_heuristic_tiling=False,
          transpose_out=True,
      )

    # Old Tokamax with transpose_out=False on 3D upstream still succeeds without passing transpose_out kwarg.
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", old_fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "tokamax_tgmm_v2", old_up_tgmm),
        mock.patch.object(ops, "op_fusion", fusion),
    ):
      out_old = ops._call_tgmm_v2(  # pylint: disable=protected-access
          lhs=lhs_3d,
          rhs=rhs,
          group_sizes=gs,
          num_actual_groups=2,
          rhs_scale=None,
          group_offset=None,
          partial_sum=jnp.zeros((2, 1024, 256), jnp.bfloat16),
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_gmm_v2_heuristic_tiling=False,
          transpose_out=False,
      )
    self.assertEqual(out_old.shape, (2, 1024, 256))

    # Missing Tokamax (== 0.0.12): fails fast with NotImplementedError.
    with (
        mock.patch.object(ops, "gmm_fuser", None),
        mock.patch.object(ops, "tokamax_gmm_v2", None),
        mock.patch.object(ops, "tokamax_tgmm_v2", None),
        mock.patch.object(ops, "op_fusion", None),
        self.assertRaisesRegex(NotImplementedError, "transpose_out"),
    ):
      ops._call_tgmm_v2(  # pylint: disable=protected-access
          lhs=lhs,
          rhs=rhs,
          group_sizes=gs,
          num_actual_groups=2,
          rhs_scale=None,
          group_offset=None,
          partial_sum=None,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_gmm_v2_heuristic_tiling=False,
          transpose_out=True,
      )

  def test_gmm_rhs_transposed_anchor_validation(self):
    lhs = jnp.ones((64, 128), jnp.bfloat16)
    rhs = jnp.ones((2, 128, 256), jnp.bfloat16)
    anchor = jnp.zeros((2, 256, 128), jnp.bfloat16)
    gs = jnp.array([32, 32], jnp.int32)
    with self.assertRaisesRegex(ValueError, "rhs_transposed_anchor shape"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          rhs_transposed_anchor=jnp.zeros((2, 128, 256), jnp.bfloat16),
      )
    with self.assertRaisesRegex(ValueError, "rhs_transposed_anchor dtype"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          rhs_transposed_anchor=jnp.zeros((2, 256, 128), jnp.float32),
      )
    with self.assertRaisesRegex(NotImplementedError, "use_gmm_v2_heuristic_tiling=True"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          use_gmm_v2_heuristic_tiling=True,
          rhs_transposed_anchor=anchor,
      )
    with self.assertRaisesRegex(NotImplementedError, "weight_gather_axes"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          weight_gather_axes=[("fsdp", 2)],
          rhs_transposed_anchor=anchor,
      )
    with self.assertRaisesRegex(NotImplementedError, "return_rhs=True"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          return_rhs=True,
          rhs_transposed_anchor=anchor,
      )

  def test_gmm_rhs_transposed_anchor_rejects_mismatched_bwd_quant(self):
    lhs = jnp.ones((64, 128), jnp.bfloat16)
    rhs = jnp.ones((2, 128, 256), jnp.bfloat16)
    anchor = jnp.zeros((2, 256, 128), jnp.bfloat16)
    gs = jnp.array([32, 32], jnp.int32)
    base_kwargs = {
        "preferred_element_type": jnp.bfloat16,
        "use_tokamax_backend": True,
        "use_gmm_v2": True,
        "rhs_transposed_anchor": anchor,
    }
    with self.assertRaisesRegex(NotImplementedError, "matching bit-widths"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_qwix_quantization=False,
          lhs_quantize_dtype=jnp.int8,
          rhs_quantize_dtype=jnp.int8,
          **base_kwargs,
      )
    with self.assertRaisesRegex(NotImplementedError, "matching bit-widths"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_qwix_quantization=True,
          qwix_rule=qwix.QtRule(
              weight_qtype=jnp.float8_e4m3fn,
              act_qtype=jnp.float8_e4m3fn,
              bwd_qtype=None,
          ),
          **base_kwargs,
      )
    with self.assertRaisesRegex(NotImplementedError, "matching bit-widths"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_qwix_quantization=True,
          qwix_rule=qwix.QtRule(
              weight_qtype=jnp.float8_e4m3fn,
              act_qtype=None,
              bwd_qtype=jnp.float8_e5m2,
          ),
          **base_kwargs,
      )
    with self.assertRaisesRegex(NotImplementedError, "matching bit-widths"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_qwix_quantization=True,
          qwix_rule=qwix.QtRule(
              weight_qtype=jnp.int8,
              act_qtype=jnp.int8,
              bwd_qtype=jnp.float8_e5m2,
          ),
          **base_kwargs,
      )
    lhs_q = ops.qpl.QArray(
        qvalue=jnp.ones((64, 128), jnp.float8_e4m3fn),
        scale=jnp.ones((64, 1), jnp.float32),
        zero_point=None,
        qtype=jnp.float8_e4m3fn,
    )
    with self.assertRaisesRegex(NotImplementedError, "matching bit-widths"):
      ops.gmm(lhs_q, rhs, gs, use_qwix_quantization=True, qwix_rule=None, **base_kwargs)

    # Unquantized QtRule (e.g., WeightSparsityRule with act_qtype=bwd_qtype=None) must not trip the guard.
    sentinel = jnp.zeros((64, 256), jnp.bfloat16)
    with mock.patch.object(ops, "_fwd_run_tokamax_v2", return_value=sentinel) as fwd_mock:
      out = ops.gmm(
          lhs,
          rhs,
          gs,
          use_qwix_quantization=True,
          qwix_rule=qwix.QtRule(weight_qtype=None, act_qtype=None, bwd_qtype=None),
          **base_kwargs,
      )
    self.assertEqual(out.shape, (64, 256))
    fwd_mock.assert_called_once()

  @parameterized.product(
      shard_mode=(ShardMode.AUTO, ShardMode.EXPLICIT),
      mesh_shape=((4, 1), (2, 2)),
  )
  def test_transposed_grad_anchor_cpu_shard_map_parity(self, shard_mode: ShardMode, mesh_shape: tuple[int, int]):
    """Verifies _make_transposed_grad_anchor matches direct weight gradient across 4-device AUTO/EXPLICIT meshes."""
    if jax.device_count() < 4:
      self.skipTest("requires 4 devices")
    ep, fsdp = mesh_shape
    if shard_mode == ShardMode.EXPLICIT:
      axis_types = (AxisType.Explicit, AxisType.Explicit)
    else:
      axis_types = (AxisType.Auto, AxisType.Auto)
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(ep, fsdp), ("expert", "fsdp"), axis_types=axis_types)

    e, k, n, m = 4, 8, 16, 16
    k0, k1, k2 = jax.random.split(jax.random.key(17), 3)
    x_raw = jax.random.normal(k0, (m, k), jnp.float32)
    wo_raw = jax.random.normal(k1, (e, k, n), jnp.float32)
    dy_raw = jax.random.normal(k2, (m, n), jnp.float32)

    wo_param_pspec = P("expert", None, "fsdp")
    wo_gathered_pspec = P("expert", None, None)
    anchor_pspec = P("expert", None, None)
    transposed_param_pspec = P("expert", "fsdp", None)
    x_pspec = P("fsdp", None)

    @jax.custom_vjp
    def _mock_wo_transposed(h, w, anchor):
      del anchor
      # Simple grouped matmul stand-in: sum over local experts for each token row.
      return jnp.einsum("mk,ekn->mn", h, w)

    def _mock_fwd(h, w, anchor):
      return _mock_wo_transposed(h, w, anchor), (h, w)

    def _mock_bwd(res, g):
      h, w = res
      dh = jnp.einsum("mn,ekn->mk", g, w)
      dw_t = jnp.broadcast_to(jnp.einsum("mn,mk->nk", g, h)[None], (w.shape[0], w.shape[2], w.shape[1]))
      return dh, None, dw_t

    _mock_wo_transposed.defvjp(_mock_fwd, _mock_bwd)

    with jax.set_mesh(mesh):
      x = jax.device_put(x_raw, NamedSharding(mesh, x_pspec))
      wo = jax.device_put(wo_raw, NamedSharding(mesh, wo_param_pspec))
      dy = jax.device_put(dy_raw, NamedSharding(mesh, x_pspec))

      def run_ref(x_in, wo_in):
        wo_ag = sharding.maybe_shard_with_pspec(wo_in, wo_gathered_pspec, mesh=mesh, shard_mode=shard_mode)

        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(x_pspec, wo_gathered_pspec),
            out_specs=x_pspec,
            check_vma=False,
        )
        def body(h, w):
          return jax.lax.psum(jnp.einsum("mk,ekn->mn", h, w), "expert")

        y = body(x_in, wo_ag)
        return jnp.sum(y * dy)

      def run_transposed(x_in, wo_in):
        wo_anchor = moe._make_transposed_grad_anchor(  # pylint: disable=protected-access
            wo_in, anchor_pspec, transposed_param_pspec, mesh, shard_mode
        )
        wo_ag = sharding.maybe_shard_with_pspec(wo_in, wo_gathered_pspec, mesh=mesh, shard_mode=shard_mode)

        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(x_pspec, wo_gathered_pspec, anchor_pspec),
            out_specs=x_pspec,
            check_vma=False,
        )
        def body(h, w, anchor):
          return jax.lax.psum(_mock_wo_transposed(h, jax.lax.stop_gradient(w), anchor), "expert")

        y = body(x_in, wo_ag, wo_anchor)
        return jnp.sum(y * dy)

      loss_ref, (dx_ref, dwo_ref) = jax.jit(jax.value_and_grad(run_ref, argnums=(0, 1)))(x, wo)
      loss_tr, (dx_tr, dwo_tr) = jax.jit(jax.value_and_grad(run_transposed, argnums=(0, 1)))(x, wo)

    np.testing.assert_allclose(loss_tr, loss_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dx_tr, dx_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dwo_tr, dwo_ref, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ("fsdp_1_ep_4", 4, 1, "embed", False),
      ("fsdp_on_mlp_dim1", 1, 4, "mlp", False),
      ("fsdp_on_embed_dim2_aligned", 1, 4, "embed", True),
  )
  def test_sparse_matmul_skips_transpose_wo_drhs_without_fsdp_dim2(
      self, ep: int, fsdp: int, fsdp_logical_axis: str, expect_anchor: bool
  ):
    """Falls back cleanly when wo dim 2 carries no FSDP axis."""
    fake_moe = types.SimpleNamespace(
        config=types.SimpleNamespace(
            shard_exp_on_fsdp=False,
            use_2d_fsdp_sharding=False,
            shard_embed_moe_on_fsdp=False,
            model_name="qwen3.5-35b-a3b",
            decoder_block=None,
            check_vma=False,
            moe_fsdp_use_two_stage_all_gather=False,
            moe_fsdp_grad_reduce_scatter=True,
            hardware="tpu",
            megablox=False,
            use_tokamax_gmm=True,
            num_moe_token_chunks=1,
            shard_mode=ShardMode.AUTO,
            moe_pin_sparse_core_all_gathers=False,
            moe_pin_sparse_core_fsdp_all_gathers=False,
            moe_pin_sparse_core_ep_all_gathers=False,
            moe_flat_fsdp_weights=False,
            moe_dropless_fallback=None,
            load_balance_loss_weight=0.0,
            moe_transpose_wo_drhs=True,
            moe_gmm_fusion_mode="none",
            scan_layers=False,
        ),
        mesh=types.SimpleNamespace(axis_names=("fsdp", "expert"), shape={"fsdp": fsdp, "expert": ep}),
        rngs=object(),
        get_expert_parallelism_size=lambda: ep,
        _expert_parallelism_name="expert",
        wi_kernel_axes=("exp", "embed", "mlp"),
        wo_kernel_axes=("exp", "mlp", "embed"),
        per_expert_scale=None,
        weight_dtype=jnp.bfloat16,
        dtype=jnp.bfloat16,
    )
    axis_map = {"exp": "expert", fsdp_logical_axis: "fsdp"}
    fake_moe._logical_to_mesh_axes = lambda logical_axes: P(  # pylint: disable=protected-access
        *(axis_map.get(ax) for ax in logical_axes)
    )
    fake_moe._maybe_shard_with_pspec = lambda value, _pspec, **_kwargs: value  # pylint: disable=protected-access
    fake_moe.sow = lambda *_args, **_kwargs: None

    inputs = types.SimpleNamespace(shape=(4, 16, 128))
    gate_logits = types.SimpleNamespace(shape=(4, 16, 8))
    w0 = jnp.zeros((8, 128, 64), jnp.bfloat16)
    w1 = jnp.zeros((8, 128, 64), jnp.bfloat16)
    wo = jnp.zeros((8, 64, 128), jnp.bfloat16)

    def fake_shard_map(function, *, mesh, in_specs, out_specs, check_vma):
      del function, mesh, in_specs, out_specs, check_vma
      return lambda x, *_args: (x, None, None, jnp.bool_(False), jnp.bool_(False), None)

    with (
        mock.patch.object(jax, "shard_map", side_effect=fake_shard_map),
        mock.patch.object(moe, "_make_transposed_grad_anchor", return_value=wo) as anchor_mock,
    ):
      moe.RoutedMoE.sparse_matmul(fake_moe, inputs, gate_logits, None, w0, w1, wo, None, None, None)

    if expect_anchor:
      anchor_mock.assert_called_once()
    else:
      anchor_mock.assert_not_called()

  @parameterized.product(
      shard_mode=(ShardMode.AUTO, ShardMode.EXPLICIT),
      mesh_shape=((1, 4), (2, 2)),
  )
  def test_sc_transposed_wo_drhs_cpu_parity_and_reduce_scatter(self, shard_mode: ShardMode, mesh_shape: tuple[int, int]):
    """Compares sharded SC transposed dW_o reduce-scatter against unsharded dW_o with unequal dims."""
    if jax.device_count() < 4:
      self.skipTest("requires 4 devices")
    ep, fsdp = mesh_shape
    axis_types = (
        (AxisType.Explicit, AxisType.Explicit) if shard_mode == ShardMode.EXPLICIT else (AxisType.Auto, AxisType.Auto)
    )
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(ep, fsdp), ("expert", "fsdp"), axis_types=axis_types)

    e, k, n, m = 4, 32, 64, 16
    k0, k1, k2 = jax.random.split(jax.random.key(41), 3)
    x_raw = jax.random.normal(k0, (m, k), jnp.float32)
    wo_raw = jax.random.normal(k1, (e, k, n), jnp.float32)
    dy_raw = jax.random.normal(k2, (m, n), jnp.float32)

    wo_param_pspec = P("expert", None, "fsdp")
    wo_gathered_pspec = P("expert", None, None)
    transposed_param_pspec = P("expert", "fsdp", None)
    x_pspec = P("fsdp", None)

    @jax.custom_vjp
    def _mock_wo_transposed(h, w, anchor):
      del anchor
      return jnp.einsum("mk,ekn->mn", h, w)

    _mock_wo_transposed.defvjp(
        lambda h, w, anchor: (_mock_wo_transposed(h, w, anchor), (h, w)),
        lambda res, g: (
            jnp.einsum("mn,ekn->mk", g, res[1]),
            None,
            jnp.broadcast_to(
                jnp.einsum("mn,mk->nk", g, res[0])[None], (res[1].shape[0], res[1].shape[2], res[1].shape[1])
            ),
        ),
    )

    unsharded_mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("expert", "fsdp"))
    with jax.set_mesh(unsharded_mesh):
      x_u = jax.device_put(x_raw, NamedSharding(unsharded_mesh, P()))
      wo_u = jax.device_put(wo_raw, NamedSharding(unsharded_mesh, P()))
      dy_u = jax.device_put(dy_raw, NamedSharding(unsharded_mesh, P()))
      loss_unsharded, (dx_unsharded, dwo_unsharded) = jax.jit(
          jax.value_and_grad(lambda x_, w_: jnp.sum(jnp.einsum("mk,ekn->mn", x_, w_) * dy_u), argnums=(0, 1))
      )(x_u, wo_u)

    def _collect_shard_map_prims(jaxpr, in_sm: bool = False):
      inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
      found = []
      for eqn in inner.eqns:
        if in_sm:
          found.append((eqn.primitive.name, dict(eqn.params)))
        next_in_sm = in_sm or (eqn.primitive.name == "shard_map")
        for val in eqn.params.values():
          for item in val if isinstance(val, (tuple, list)) else (val,):
            if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
              found.extend(_collect_shard_map_prims(item, next_in_sm))
      return found

    with jax.set_mesh(mesh):
      x = jax.device_put(x_raw, NamedSharding(mesh, x_pspec))
      wo = jax.device_put(wo_raw, NamedSharding(mesh, wo_param_pspec))
      dy = jax.device_put(dy_raw, NamedSharding(mesh, x_pspec))

      def run_sc_transposed(x_in, wo_in):
        wo_anchor = moe._make_transposed_grad_anchor_sharded(  # pylint: disable=protected-access
            wo_in, transposed_param_pspec, mesh, shard_mode
        )
        wo_ag = sharding.maybe_shard_with_pspec(wo_in, wo_gathered_pspec, mesh=mesh, shard_mode=shard_mode)

        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(x_pspec, wo_gathered_pspec, transposed_param_pspec),
            out_specs=x_pspec,
            check_vma=False,
        )
        def body(h, w, anchor):
          expanded = moe._expand_wo_anchor_sc_rs(anchor, "fsdp", fsdp, 0)  # pylint: disable=protected-access
          return jax.lax.psum(_mock_wo_transposed(h, jax.lax.stop_gradient(w), expanded), "expert")

        return jnp.sum(body(x_in, wo_ag, wo_anchor) * dy)

      step = jax.jit(jax.value_and_grad(run_sc_transposed, argnums=(0, 1)))
      traced = step.trace(x, wo)
      prims = _collect_shard_map_prims(traced.jaxpr.jaxpr)
      rs_prims = [params for name, params in prims if name == "reduce_scatter"]
      ar_prims = [params for name, params in prims if name == "all_reduce"]
      ds_prims = [params for name, params in prims if name == "dynamic_slice"]
      loss_sc, (dx_sc, dwo_sc) = traced.lower().compile()(x, wo)

    self.assertEqual(dwo_sc.shape, (e, k, n))
    expected_spec = P("expert" if (ep > 1 or shard_mode == ShardMode.EXPLICIT) else None, None, "fsdp")
    self.assertEqual(dwo_sc.sharding.spec, expected_spec)
    self.assertTrue(any(p.get("scatter_dimension") == 1 for p in rs_prims), f"Expected dim-1 RS, got {rs_prims}")
    self.assertEqual(ar_prims, [])
    self.assertEqual(ds_prims, [])
    np.testing.assert_allclose(np.asarray(loss_sc), np.asarray(loss_unsharded), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dx_sc), np.asarray(dx_unsharded), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dwo_sc), np.asarray(dwo_unsharded), rtol=1e-5, atol=1e-5)

  def _make_sc_transposed_wo_fake_moe(
      self,
      mesh,
      axis_map: dict[str, str | tuple[str, ...] | None],
      *,
      fwd_only: bool = False,
      wi_kernel_axes: tuple[str, ...] = ("exp", "embed", "mlp"),
      wo_kernel_axes: tuple[str, ...] = ("exp", "mlp", "embed"),
  ):
    """Builds a minimal fake RoutedMoE namespace for SC transposed wo dispatch tests."""
    fake_moe = types.SimpleNamespace(
        config=types.SimpleNamespace(
            shard_exp_on_fsdp=False,
            use_2d_fsdp_sharding=False,
            shard_embed_moe_on_fsdp=False,
            model_name="qwen3.5-35b-a3b",
            decoder_block=None,
            check_vma=False,
            moe_fsdp_use_two_stage_all_gather=False,
            moe_fsdp_grad_reduce_scatter=True,
            hardware="tpu",
            megablox=False,
            use_tokamax_gmm=True,
            num_moe_token_chunks=1,
            shard_mode=ShardMode.AUTO,
            moe_pin_sparse_core_all_gathers=False,
            moe_pin_sparse_core_fsdp_all_gathers=True,
            moe_pin_sparse_core_fsdp_all_gathers_fwd_only=fwd_only,
            moe_pin_sparse_core_ep_all_gathers=False,
            moe_fsdp_all_gather_sparse_core_id=0,
            moe_flat_fsdp_weights=False,
            moe_dropless_fallback=None,
            load_balance_loss_weight=0.0,
            moe_transpose_wo_drhs=True,
            moe_gmm_fusion_mode="none",
            scan_layers=False,
        ),
        mesh=mesh,
        rngs=object(),
        get_expert_parallelism_size=lambda: 1,
        _expert_parallelism_name="expert",
        wi_kernel_axes=wi_kernel_axes,
        wo_kernel_axes=wo_kernel_axes,
        per_expert_scale=None,
        weight_dtype=jnp.bfloat16,
        dtype=jnp.bfloat16,
    )
    fake_moe._logical_to_mesh_axes = lambda logical_axes: P(  # pylint: disable=protected-access
        *(axis_map.get(ax) for ax in logical_axes)
    )
    fake_moe._maybe_shard_with_pspec = lambda value, _pspec, **_kwargs: value  # pylint: disable=protected-access
    fake_moe.sow = lambda *_args, **_kwargs: None
    return fake_moe

  @parameterized.named_parameters(
      ("sc_rs_active", False, False, True),
      ("fwd_only_fallback", True, False, False),
      ("tp_fsdp_shared_dim2_fallback", False, True, False),
  )
  def test_sparse_matmul_wires_sc_transposed_wo_anchor_and_exclusions(
      self, fwd_only: bool, share_fsdp_with_tp: bool, expect_sc_anchor: bool
  ):
    """Verifies sparse_matmul uses _make_transposed_grad_anchor_sharded + _expand_wo_anchor_sc_rs only when eligible."""
    embed_axis = ("tensor", "fsdp") if share_fsdp_with_tp else "fsdp"
    mesh = types.SimpleNamespace(
        axis_names=("fsdp", "expert", "tensor"),
        shape={"fsdp": 2 if share_fsdp_with_tp else 4, "expert": 1, "tensor": 2 if share_fsdp_with_tp else 1},
    )
    fake_moe = self._make_sc_transposed_wo_fake_moe(
        mesh, {"exp": "expert", "embed": embed_axis, "mlp": None}, fwd_only=fwd_only
    )
    inputs = types.SimpleNamespace(shape=(4, 16, 256))
    gate_logits = types.SimpleNamespace(shape=(4, 16, 8))
    w0 = jnp.zeros((8, 256, 64), jnp.bfloat16)
    w1 = jnp.zeros((8, 256, 64), jnp.bfloat16)
    wo = jnp.zeros((8, 64, 256), jnp.bfloat16)
    seen_in_specs = []

    def fake_shard_map(function, *, mesh, in_specs, out_specs, check_vma):
      del function, mesh, out_specs, check_vma
      seen_in_specs.append(in_specs)
      return lambda x, *_args: (x, None, None, jnp.bool_(False), jnp.bool_(False), None)

    with (
        mock.patch.object(jax, "shard_map", side_effect=fake_shard_map),
        mock.patch.object(moe, "_make_transposed_grad_anchor_sharded", return_value=wo) as sc_anchor_mock,
        mock.patch.object(moe, "_make_transposed_grad_anchor", return_value=wo) as base_anchor_mock,
    ):
      moe.RoutedMoE.sparse_matmul(fake_moe, inputs, gate_logits, None, w0, w1, wo, None, None, None)

    captured_in_specs = moe.SparseMatmulArgs(*seen_in_specs[0])
    if expect_sc_anchor:
      sc_anchor_mock.assert_called_once()
      base_anchor_mock.assert_not_called()
      self.assertEqual(captured_in_specs.wo_anchor, P("expert", "fsdp", None))
    else:
      sc_anchor_mock.assert_not_called()
      base_anchor_mock.assert_called_once()
      self.assertEqual(captured_in_specs.wo_anchor, P("expert", None, None))

  @parameterized.named_parameters(
      ("4x1_matched_k", 4, 1, True),
      ("2x2_split_k_fallback", 2, 2, False),
  )
  def test_sparse_matmul_sc_transposed_wo_requires_matching_dim0_dim1_axes(
      self, fsdp: int, fsdp_transpose: int, expect_sc_anchor: bool
  ):
    """Falls back when gathered wo drops param dim-1 sharding (e.g. 2x2 fsdp x fsdp_transpose)."""
    if jax.device_count() < 4:
      self.skipTest("requires 4 devices")
    mesh = Mesh(
        np.array(jax.devices()[:4]).reshape((1, fsdp, fsdp_transpose)),
        ("expert", "fsdp", "fsdp_transpose"),
    )
    fake_moe = self._make_sc_transposed_wo_fake_moe(
        mesh,
        {"exp": "expert", "mlp_moe": "fsdp_transpose", "embed_moe": "fsdp", "mlp_no_fsdp": None},
        wi_kernel_axes=("exp", "embed_moe", "mlp_moe"),
        wo_kernel_axes=("exp", "mlp_moe", "embed_moe"),
    )
    inputs = types.SimpleNamespace(shape=(4, 16, 1024))
    gate_logits = types.SimpleNamespace(shape=(4, 16, 8))
    w0 = jnp.zeros((8, 1024, 512), jnp.bfloat16)
    w1 = jnp.zeros((8, 1024, 512), jnp.bfloat16)
    wo = jnp.zeros((8, 512, 1024), jnp.bfloat16)
    seen_in_specs = []
    seen_anchors = []

    def fake_shard_map(function, *, mesh, in_specs, out_specs, check_vma):
      del function, mesh, out_specs, check_vma
      seen_in_specs.append(in_specs)

      def _runner(*call_args):
        seen_anchors.append(moe.SparseMatmulArgs(*call_args).wo_anchor)
        return (call_args[0], None, None, jnp.bool_(False), jnp.bool_(False), None)

      return _runner

    with (
        mock.patch.object(jax, "shard_map", side_effect=fake_shard_map),
        mock.patch.object(
            moe,
            "_make_transposed_grad_anchor_sharded",
            wraps=moe._make_transposed_grad_anchor_sharded,  # pylint: disable=protected-access
        ) as sc_anchor_mock,
        mock.patch.object(
            moe,
            "_make_transposed_grad_anchor",
            wraps=moe._make_transposed_grad_anchor,  # pylint: disable=protected-access
        ) as base_anchor_mock,
    ):
      moe.RoutedMoE.sparse_matmul(fake_moe, inputs, gate_logits, None, w0, w1, wo, None, None, None)

    captured_in_specs = moe.SparseMatmulArgs(*seen_in_specs[0])
    wo_local_shape = NamedSharding(mesh, captured_in_specs.wo).shard_shape(wo.shape)
    expected_local_anchor_shape = (wo_local_shape[0], wo_local_shape[2], wo_local_shape[1])
    self.assertEqual(expected_local_anchor_shape, (8, 1024, 512))
    local_anchor_shape = NamedSharding(mesh, captured_in_specs.wo_anchor).shard_shape(seen_anchors[0].shape)
    if expect_sc_anchor:
      sc_anchor_mock.assert_called_once()
      base_anchor_mock.assert_not_called()
      self.assertEqual(captured_in_specs.wo_anchor, P("expert", "fsdp", "fsdp_transpose"))
      expanded_shape = (local_anchor_shape[0], local_anchor_shape[1] * fsdp, local_anchor_shape[2])
      self.assertEqual(expanded_shape, expected_local_anchor_shape)
    else:
      sc_anchor_mock.assert_not_called()
      base_anchor_mock.assert_called_once()
      self.assertEqual(captured_in_specs.wo_anchor, P("expert", None, None))
      self.assertEqual(local_anchor_shape, expected_local_anchor_shape)


@pytest.mark.tpu_only
class MoeTransposeWoDrhsTpuTest(parameterized.TestCase):
  """TPU parity and HLO tests for upstream tgmm_v2(transpose_out=True) and moe_transpose_wo_drhs."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("TPU only")
    if ops.tokamax_tgmm_v2 is None or not ops._upstream_tgmm_supports_transpose_out(ops.tokamax_tgmm_v2, ops.gmm_fuser):  # pylint: disable=protected-access
      self.skipTest("requires upstream tokamax with tgmm_v2(transpose_out=True)")

  @parameterized.product(is_3d=(False, True), use_fp8=(False, True))
  def test_ops_gmm_rhs_transposed_anchor_parity(self, is_3d: bool, use_fp8: bool):
    m, k, n, g = 1024, 1024, 512, 4
    gs = jnp.array([170, 0, 341, 513], jnp.int32)
    tiling = (256, 1024, 512) * 3
    k0, k1, k2 = jax.random.split(jax.random.key(29), 3)
    x = (jax.random.normal(k0, (m, k), jnp.float32) * 0.25).astype(jnp.bfloat16)
    w = (jax.random.normal(k1, (g, k, n), jnp.float32) * 0.05).astype(jnp.bfloat16)
    dout = (jax.random.normal(k2, (m, n), jnp.float32) * 0.1).astype(jnp.bfloat16)
    x_in = x.reshape(m, k // 128, 128) if is_3d else x
    if use_fp8:
      rule = qwix.QtRule(
          weight_qtype=jnp.float8_e4m3fn,
          act_qtype=jnp.float8_e4m3fn,
          bwd_qtype=jnp.float8_e5m2,
          weight_calibration_method="fixed,-224,224",
          act_calibration_method="fixed,-224,224",
          bwd_calibration_method="fixed,0.05",
          disable_channelwise_axes=True,
      )
    else:
      rule = None
    common = {
        "preferred_element_type": jnp.bfloat16,
        "tiling": tiling,
        "use_tokamax_backend": True,
        "use_gmm_v2": True,
        "use_qwix_quantization": use_fp8,
        "qwix_rule": rule,
    }

    @jax.jit
    def run_ref(a, b, dy):
      y, vjp_fn = jax.vjp(lambda x_, w_: ops.gmm(x_, w_, gs, **common), a, b)
      return y, vjp_fn(dy)

    @jax.jit
    def run_transposed(a, b, dy):
      def fn_with_anchor(x_, w_, anchor_):
        return ops.gmm(x_, jax.lax.stop_gradient(w_), gs, rhs_transposed_anchor=anchor_, **common)

      anchor = jnp.zeros((b.shape[0], b.shape[2], b.shape[1]), b.dtype)
      y, vjp_fn = jax.vjp(fn_with_anchor, a, b, anchor)
      dx, dw_zero, dw_t = vjp_fn(dy)
      return y, dx, dw_zero, dw_t

    y_ref, (dx_ref, dw_ref) = run_ref(x_in, w, dout)
    y_tr, dx_tr, dw_zero, dw_t = run_transposed(x_in, w, dout)
    np.testing.assert_array_equal(y_tr.astype(jnp.float32), y_ref.astype(jnp.float32))
    np.testing.assert_array_equal(dx_tr.astype(jnp.float32), dx_ref.astype(jnp.float32))
    np.testing.assert_array_equal(dw_zero.astype(jnp.float32), np.zeros_like(dw_zero, dtype=np.float32))
    self.assertEqual(dw_t.shape, (g, n, k))
    got_dw = dw_t.swapaxes(1, 2).astype(jnp.float32)
    want_dw = dw_ref.astype(jnp.float32)
    if use_fp8:
      np.testing.assert_allclose(got_dw, want_dw, rtol=2e-2, atol=2e-2 * max(float(np.abs(want_dw).max()), 1e-6))
    else:
      np.testing.assert_allclose(got_dw, want_dw, rtol=1e-2, atol=1e-2 * max(float(np.abs(want_dw).max()), 1e-6))

  @parameterized.named_parameters(
      ("aligned_fsdp", 512, 1024, False, False),
      ("non_128_sublane_aligned_emb_768_fsdp", 512, 768, False, False),
      ("aligned_ep_fsdp", 512, 1024, True, False),
      ("sublane_unaligned_emb_fallback", 512, -1, False, False),
      ("fp8_full_emb_768_fsdp", 512, 768, False, True),
      ("fp8_full_aligned_ep_fsdp", 512, 1024, True, True),
  )
  def test_routed_moe_transpose_wo_drhs_parity_and_hlo(
      self, mlp_dim: int, emb_dim: int, use_ep: bool, use_fp8_full: bool
  ):
    num_devices = jax.device_count()
    ep = 2 if (use_ep and num_devices >= 2) else 1
    fsdp = num_devices // ep
    if emb_dim < 0:
      # Pick a bf16 sublane-unaligned per-FSDP embed size (divisible by 8 but not 16, e.g. 2880/8=360 or 1440/4=360).
      if fsdp < 2:
        self.skipTest("sublane-unaligned FSDP fallback case requires fsdp >= 2")
      emb_dim = 360 * fsdp
    tile_embed = min(1024, emb_dim)

    def _build(transpose_wo: bool):
      quant_kwargs: dict[str, object] = {}
      if use_fp8_full:
        quant_kwargs = {
            "quantization": "fp8_full",
            "use_qwix_quantization": True,
            "shard_embed_moe_on_fsdp": False,
        }
      cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name=f"wo_tr_{transpose_wo}_{emb_dim}_{ep}_{use_fp8_full}",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          num_experts=max(8, ep * 4),
          num_experts_per_tok=2,
          override_model_config=True,
          base_emb_dim=emb_dim,
          base_mlp_dim=mlp_dim,
          base_moe_mlp_dim=mlp_dim,
          dtype="bfloat16",
          weight_dtype="float32",
          sparse_matmul=True,
          megablox=False,
          use_tokamax_gmm=True,
          use_gmm_v2=True,
          # Keep wi unsliced as [E_local, emb, 2*mlp] so [E_local, emb/fsdp, mlp] is unique to dW_o^T in HLO.
          prefuse_moe_weights=True,
          moe_unsliced_prefused_wi=True,
          wi_tile_fwd_batch_seq=256,
          wi_tile_fwd_embed_dim=tile_embed,
          wi_tile_fwd_mlp_dim=mlp_dim,
          wo_tile_fwd_batch_seq=256,
          wo_tile_fwd_mlp_dim=mlp_dim,
          wo_tile_fwd_embed_dim=tile_embed,
          wo_tile_dlhs_batch_seq=256,
          wo_tile_dlhs_embed_dim=tile_embed,
          wo_tile_dlhs_mlp_dim=mlp_dim,
          wo_tile_drhs_batch_seq=256,
          wo_tile_drhs_mlp_dim=mlp_dim,
          wo_tile_drhs_embed_dim=tile_embed,
          moe_transpose_wo_drhs=transpose_wo,
          ici_expert_parallelism=ep,
          ici_fsdp_parallelism=fsdp,
          per_device_batch_size=1,
          max_target_length=64,
          log_config=False,
          **quant_kwargs,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        layer = moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", "mlp"),
            intermediate_dim=cfg.moe_mlp_dim,
            weight_dtype=cfg.weight_dtype,
            dtype=cfg.dtype,
            rngs=nnx.Rngs(params=0),
        )
        if use_fp8_full:
          # Production fp8_full uses module_path="decoder/.*layers.*"; match standalone RoutedMoE directly.
          rule = qwix.QtRule(
              module_path=".*",
              weight_qtype=jnp.float8_e4m3fn,
              act_qtype=jnp.float8_e4m3fn,
              bwd_qtype=jnp.float8_e5m2,
              weight_calibration_method=cfg.weight_quantization_calibration_method,
              act_calibration_method=cfg.act_quantization_calibration_method,
              bwd_calibration_method=cfg.bwd_quantization_calibration_method,
              disable_channelwise_axes=cfg.qwix_disable_channelwise_axes,
              op_names=("gmm", "ragged_dot"),
          )
          dummy_x = jnp.zeros((num_devices, 64, emb_dim), jnp.bfloat16)
          layer = qwix.quantize_model(layer, qwix.QtProvider([rule]), dummy_x, skip_nnx_init=True)
        params = nnx.state(layer, nnx.Param)
        shardings = sharding.nnx_construct_named_sharding(params, mesh)
        nnx.update(layer, jax.tree.map(jax.device_put, params, shardings))
      return cfg, mesh, layer

    cfg_ref, mesh, layer_ref = _build(False)
    _, _, layer_tr = _build(True)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
      batch_sharding = sharding.create_sharding(mesh, ("activation_batch", None, None))
      x = jax.device_put(
          jax.random.normal(jax.random.key(31), (num_devices, 64, emb_dim), jnp.bfloat16),
          batch_sharding,
      )
      ct = jax.device_put(
          jax.random.normal(jax.random.key(32), x.shape, jnp.float32),
          batch_sharding,
      )

      def _compile_and_run(layer):
        graphdef, params, rest = nnx.split(layer, nnx.Param, ...)

        @jax.jit
        def step(p, inp):
          def loss(p_in, x_in):
            m = nnx.merge(graphdef, p_in, rest)
            out, _, _ = m(x_in)
            return jnp.sum(out.astype(jnp.float32) * ct), out

          return jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(p, inp)

        compiled = step.lower(params, x).compile()
        hlo_text = compiled.as_text()
        (_, out), (grads, dx) = compiled(params, x)
        return hlo_text, out, grads, dx

      hlo_ref, out_ref, grads_ref, dx_ref = _compile_and_run(layer_ref)
      hlo_tr, out_tr, grads_tr, dx_tr = _compile_and_run(layer_tr)

    if use_fp8_full:
      # Prove FP8 forward (e4m3fn) and backward (e5m2) kernels actually lowered rather than silent BF16.
      self.assertIn("f8e4m3fn", hlo_ref)
      self.assertIn("f8e5m2", hlo_ref)
      self.assertIn("f8e4m3fn", hlo_tr)
      self.assertIn("f8e5m2", hlo_tr)

    np.testing.assert_allclose(
        out_tr.astype(jnp.float32),
        out_ref.astype(jnp.float32),
        rtol=1e-2,
        atol=1e-2 * max(float(np.abs(np.asarray(out_ref, np.float32)).max()), 1e-6),
    )
    np.testing.assert_allclose(
        dx_tr.astype(jnp.float32),
        dx_ref.astype(jnp.float32),
        rtol=1e-2,
        atol=1e-2 * max(float(np.abs(np.asarray(dx_ref, np.float32)).max()), 1e-6),
    )
    for k in ("wi", "wo"):
      g_tr = np.asarray(grads_tr[k][...], np.float32)
      g_ref = np.asarray(grads_ref[k][...], np.float32)
      tol = 2e-2 if (use_fp8_full and k == "wo") else 1e-2
      np.testing.assert_allclose(g_tr, g_ref, rtol=tol, atol=tol * max(float(np.abs(g_ref).max()), 1e-6))

    if fsdp > 1:
      e_local = cfg_ref.num_experts // ep
      shard_emb = emb_dim // fsdp
      # Match both v7x (`reduce-scatter ... dimensions={1}`) and v6e (`calls=%all-reduce-scatter`) lowerings.
      # Because wi is prefused to [e_local, emb, 2*mlp], [e_local, shard_emb, mlp] is unique to dW_o^T.
      rs_pattern = re.compile(
          rf"bf16\[{e_local},{shard_emb},{mlp_dim}\].*(?:reduce-scatter.*dimensions=\{{1\}}|calls=%all-reduce-scatter)"
      )
      ref_matches = len(rs_pattern.findall(hlo_ref))
      tr_matches = len(rs_pattern.findall(hlo_tr))
      self.assertEqual(ref_matches, 0, f"Flag-off HLO unexpectedly matched dW_o^T dim-1 RS: {ref_matches}")
      if shard_emb % 16 == 0:
        self.assertGreater(
            tr_matches,
            ref_matches,
            f"Expected transposed dW_o^T dim-1 RS for [{e_local},{shard_emb},{mlp_dim}] "
            f"(ref={ref_matches}, tr={tr_matches}).",
        )
      else:
        self.assertEqual(
            tr_matches,
            0,
            f"Expected sublane-unaligned shard_emb={shard_emb} to fall back without dW_o^T dim-1 RS "
            f"(got {tr_matches}).",
        )


if __name__ == "__main__":
  absltest.main()
