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

"""Unit tests for MaxText AttentionOp's Tokamax SplashAttention Op integration."""

import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
from maxtext.common.common_types import AttentionType, MODEL_MODE_TRAIN
from maxtext.layers import attention_op
import numpy as np


def _make_config(attn_type: AttentionType, *, use_op: bool):
  return types.SimpleNamespace(
      attention_type=attn_type.value,
      context_parallel_strategy="all_gather",
      local_context_parallel_strategy="",
      context_parallel_load_balance=False,
      context_sharding="context",
      use_tokamax_splash=True,
      use_tokamax_splash_op=use_op,
      use_jax_splash=False,
      enable_dropout=False,
      sa_block_q=128,
      sa_block_kv=128,
      sa_block_kv_compute=128,
      local_sa_block_q=128,
      local_sa_block_kv=128,
      local_sa_block_kv_compute=128,
      local_sa_block_q_dkv=128,
      local_sa_block_kv_dkv=128,
      local_sa_block_kv_dkv_compute=128,
      local_sa_block_q_dq=128,
      local_sa_block_kv_dq=128,
      local_sa_use_fused_bwd_kernel=True,
      local_sa_q_layout="HEAD_DIM_MINOR",
      local_sa_k_layout="HEAD_DIM_MINOR",
      local_sa_v_layout="HEAD_DIM_MINOR",
      eval_local_sa_block_q=128,
      eval_local_sa_block_kv=128,
      eval_local_sa_block_kv_compute=128,
      eval_local_sa_q_layout="HEAD_DIM_MINOR",
      eval_local_sa_k_layout="HEAD_DIM_MINOR",
      eval_local_sa_v_layout="HEAD_DIM_MINOR",
      local_use_splash_scheduler=False,
      local_sa_fuse_reciprocal=True,
      local_sa_use_base2_exp=True,
      eval_sa_block_q=128,
      eval_sa_block_kv=128,
      eval_sa_block_kv_compute=128,
      sa_block_q_dkv=128,
      sa_block_kv_dkv=128,
      sa_block_kv_dkv_compute=128,
      sa_block_q_dq=128,
      sa_block_kv_dq=128,
      sa_use_fused_bwd_kernel=True,
      sa_q_layout="HEAD_DIM_MINOR",
      sa_k_layout="HEAD_DIM_MINOR",
      sa_v_layout="HEAD_DIM_MINOR",
      eval_sa_q_layout="HEAD_DIM_MINOR",
      eval_sa_k_layout="HEAD_DIM_MINOR",
      eval_sa_v_layout="HEAD_DIM_MINOR",
      use_splash_scheduler=False,
      sa_fuse_reciprocal=True,
      sa_use_base2_exp=True,
      sa_qk_diag_skip=False,
      sa_sv_diag_skip=False,
      sa_qk_diag_grid=2,
      cost_estimate_flops_fwd=-1,
      cost_estimate_flops_bwd=-1,
      dq_reduction_steps=0,
      use_max_logit_estimate=0,
      shard_mode="none",
      debug_sharding=False,
  )


class TokamaxSplashOpIntegrationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      {
          "testcase_name": "global_causal",
          "attn_type": AttentionType.GLOBAL,
          "sliding_window": None,
          "record_max_logits": False,
      },
      {
          "testcase_name": "local_sliding",
          "attn_type": AttentionType.LOCAL_SLIDING,
          "sliding_window": 128,
          "record_max_logits": False,
      },
      {
          "testcase_name": "global_record_max_logits",
          "attn_type": AttentionType.GLOBAL,
          "sliding_window": None,
          "record_max_logits": True,
      },
  )
  def test_routes_through_tokamax_splash_op(self, attn_type, sliding_window, record_max_logits):
    fake_device = types.SimpleNamespace(platform="tpu")
    fake_mesh = types.SimpleNamespace(
        devices=np.array([fake_device]),
        shape={"context": 1},
        axis_names=("context",),
    )
    op = attention_op.AttentionOp(
        config=_make_config(attn_type, use_op=True),
        num_query_heads=2,
        num_kv_heads=1,
        max_target_length=256,
        mesh=fake_mesh,
        attention_kernel="flash",
        attention_type=attn_type,
        sliding_window_size=sliding_window,
    )
    query = jnp.zeros((2, 256, 2, 128), dtype=jnp.bfloat16)
    kv = jnp.zeros((2, 256, 1, 128), dtype=jnp.bfloat16)
    seg = jnp.zeros((2, 256), dtype=jnp.int32)
    op_calls = []

    class _FakeSplashOp:
      """Test double recording calls to tokamax.ops.tpu.SplashAttention."""

      def __init__(self, *, residual_checkpoint_name=None):
        self.residual_checkpoint_name = residual_checkpoint_name

      def __call__(self, q, k, v, **kwargs):
        op_calls.append((self.residual_checkpoint_name, q.shape, k.shape, kwargs))
        if kwargs.get("return_residuals"):
          ml = jnp.zeros(q.shape[:-1], dtype=jnp.float32)
          return q, (ml, ml)
        return q

    def _stub_axes(logical_axes):
      return tuple(None for _ in logical_axes)

    with (
        mock.patch.object(
            attention_op.tokamax_splash_kernel,
            "make_splash_mha",
            side_effect=AssertionError("make_splash_mha must not be called when" " use_tokamax_splash_op=True"),
        ),
        mock.patch.object(attention_op.tokamax_tpu_ops, "SplashAttention", _FakeSplashOp),
        mock.patch.object(op, "_maybe_shard_with_pspec", side_effect=lambda x, _: x),
        mock.patch.object(op, "_logical_to_mesh_axes", side_effect=_stub_axes),
        mock.patch.object(attention_op.jax, "shard_map", side_effect=lambda f, **_: f),
    ):
      out, max_logits = op.tpu_flash_attention(
          query,
          kv,
          kv,
          decoder_segment_ids=seg,
          model_mode=MODEL_MODE_TRAIN,
          record_max_logits=record_max_logits,
      )

    self.assertEqual(out.shape, (2, 256, 2, 128))
    self.assertLen(op_calls, 1)
    remat_name, q_shape, k_shape, kwargs = op_calls[0]
    self.assertEqual(remat_name, "context")
    self.assertEqual(q_shape, (2, 2, 256, 128))
    self.assertEqual(k_shape, (2, 1, 256, 128))
    self.assertEqual(kwargs["sm_scale"], 1.0)
    self.assertIsNotNone(kwargs["segment_ids"])
    if attn_type == AttentionType.GLOBAL:
      self.assertIsInstance(kwargs["mask"], attention_op.tokamax_splash_mask.CausalMask)
    else:
      self.assertIsInstance(kwargs["mask"], attention_op.tokamax_splash_mask.LogicalAnd)
    if record_max_logits:
      self.assertIsNotNone(max_logits)
    else:
      self.assertIsNone(max_logits)


if __name__ == "__main__":
  absltest.main()
