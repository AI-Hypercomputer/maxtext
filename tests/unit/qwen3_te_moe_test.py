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

"""Unit tests for TransformerEngine MoE block support in Qwen3 MoE."""

import sys
import types as pytypes
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import batch_split_auto as bsa
from maxtext.layers import quantizations
from maxtext.models import models
from maxtext.models import qwen3
from maxtext.trainers.pre_train import train as pre_train
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


def _make_tiny_qwen3_te_moe_config(
    *,
    scan_layers: bool = True,
    load_balance_loss_weight: float = 0.0,
    enable_batch_split: bool = False,
):
  return pyconfig.initialize(
      [None, get_test_config_path()],
      run_name="qwen3_te_moe_test",
      model_name="qwen3-30b-a3b",
      override_model_config=True,
      skip_jax_distributed_system=True,
      enable_checkpointing=False,
      hardware="cpu",
      attention="dot_product",
      dataset_type="synthetic",
      base_emb_dim=16,
      base_mlp_dim=16,
      base_moe_mlp_dim=16,
      base_num_query_heads=2,
      base_num_kv_heads=2,
      head_dim=8,
      base_num_decoder_layers=2,
      vocab_size=32,
      num_experts=4,
      num_experts_per_tok=2,
      norm_topk_prob=True,
      load_balance_loss_weight=load_balance_loss_weight,
      max_target_length=8,
      per_device_batch_size=1.0,
      ici_fsdp_parallelism=1,
      ici_expert_parallelism=1,
      ici_data_parallelism=-1,
      scan_layers=scan_layers,
      sparse_matmul=True,
      prefuse_moe_weights=True,
      te_moe_block=True,
      te_gmm_quantization="te_no_quant",
      enable_batch_split=enable_batch_split,
      dtype="bfloat16",
      weight_dtype="bfloat16",
      remat_policy="minimal",
  )


def _install_fake_te_modules(recorded_calls, *, total_recv_value: int, recv_capacity: int):
  """Builds stub `transformer_engine` modules exercising `RoutedMoE._te_moe_block`."""

  class _RouterComputationInfo:

    def __init__(self, **kwargs):
      self.kwargs = kwargs

  class _MeshResource:

    def __init__(self, **kwargs):
      self.kwargs = kwargs

  def _fake_te_moe(inputs, **kwargs):
    recorded_calls.append(kwargs)
    router_info = kwargs["router_info"]
    aux_coeff = router_info.kwargs["aux_loss_coeff"]
    lb_loss = jnp.asarray(0.25 * aux_coeff, dtype=jnp.float32) if aux_coeff > 0.0 else None
    total_recv = jnp.full((inputs.shape[0], 1), total_recv_value, dtype=jnp.int32)
    expert_counts = jnp.ones((kwargs["num_experts"],), dtype=jnp.int32)
    return (
        inputs * jnp.asarray(0.5, dtype=inputs.dtype),
        lb_loss,
        total_recv,
        expert_counts,
    )

  te_pkg = pytypes.ModuleType("transformer_engine")
  te_jax = pytypes.ModuleType("transformer_engine.jax")
  te_moe_mod = pytypes.ModuleType("transformer_engine.jax.moe")
  te_moe_mod.moe = _fake_te_moe
  te_moe_mod.RouterComputationInfo = _RouterComputationInfo
  te_sharding_mod = pytypes.ModuleType("transformer_engine.jax.sharding")
  te_sharding_mod.MeshResource = _MeshResource
  te_jax.moe = te_moe_mod
  te_jax.sharding = te_sharding_mod
  te_pkg.jax = te_jax
  fake_modules = {
      "transformer_engine": te_pkg,
      "transformer_engine.jax": te_jax,
      "transformer_engine.jax.moe": te_moe_mod,
      "transformer_engine.jax.sharding": te_sharding_mod,
  }
  return fake_modules, recv_capacity


class Qwen3TeMoeTest(parameterized.TestCase):
  """Verifies Qwen3 MoE works end-to-end with `te_moe_block=True`."""

  @parameterized.named_parameters(
      ("scanned_no_overflow_no_lb", True, 20, 64, False, 0.0),
      ("scanned_overflow_with_lb", True, 80, 64, True, 0.001),
      ("unscanned_no_overflow", False, 32, 64, False, 0.0),
      ("unscanned_overflow_with_lb", False, 96, 64, True, 0.001),
  )
  def test_loss_fn_collects_te_moe_capacity_intermediates(
      self,
      scan_layers: bool,
      total_recv_value: int,
      recv_capacity: int,
      expected_overflow: bool,
      load_balance_loss_weight: float,
  ):
    cfg = _make_tiny_qwen3_te_moe_config(
        scan_layers=scan_layers,
        load_balance_loss_weight=load_balance_loss_weight,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    recorded_calls = []
    fake_modules, cap = _install_fake_te_modules(
        recorded_calls,
        total_recv_value=total_recv_value,
        recv_capacity=recv_capacity,
    )
    batch_size = int(cfg.micro_batch_size_to_train_on)
    seq_len = int(cfg.max_target_length)
    data = {
        "inputs": jnp.ones((batch_size, seq_len), dtype=jnp.int32),
        "inputs_position": jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len)),
        "inputs_segmentation": jnp.ones((batch_size, seq_len), dtype=jnp.int32),
        "targets": jnp.ones((batch_size, seq_len), dtype=jnp.int32),
        "targets_segmentation": jnp.ones((batch_size, seq_len), dtype=jnp.int32),
    }

    with (
        mock.patch.dict(sys.modules, fake_modules),
        mock.patch.object(max_utils, "get_te_moe_recv_capacity_per_rank", return_value=cap),
        mock.patch.object(
            quantizations.TransformerEngineQuantization,
            "get_moe_block_quantizer_sets",
            return_value=(None, None),
        ),
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
    ):
      model = models.Transformer(
          cfg,
          mesh=mesh,
          quant=None,
          model_mode=MODEL_MODE_TRAIN,
          rngs=nnx.Rngs(0),
      )
      loss, aux = pre_train.loss_fn(model, cfg, data, dropout_rng=None, params=None, is_train=True)

    self.assertTrue(jnp.isfinite(loss))
    self.assertEqual(bool(aux["te_moe_capacity_overflow"]), expected_overflow)
    self.assertEqual(int(aux["te_moe_max_total_recv_tokens"]), total_recv_value)
    self.assertEqual(int(aux["te_moe_recv_capacity_per_rank"]), recv_capacity)
    self.assertNotEmpty(recorded_calls)
    for call_kwargs in recorded_calls:
      router_kwargs = call_kwargs["router_info"].kwargs
      self.assertEqual(router_kwargs["score_function"], "softmax")
      self.assertFalse(router_kwargs["use_pre_softmax"])
      self.assertEqual(router_kwargs["aux_loss_coeff"], load_balance_loss_weight)
    if load_balance_loss_weight > 0.0:
      self.assertGreater(float(aux["moe_lb_loss"]), 0.0)
    else:
      self.assertEqual(float(aux["moe_lb_loss"]), 0.0)

  @parameterized.named_parameters(
      ("no_lb", 0.0),
      ("with_lb", 0.001),
  )
  def test_batch_split_auto_detects_te_moe_capacity_on_qwen3_moe_layer(self, load_balance_loss_weight: float):
    cfg = _make_tiny_qwen3_te_moe_config(
        scan_layers=True,
        load_balance_loss_weight=load_balance_loss_weight,
        enable_batch_split=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    batch_size = int(cfg.micro_batch_size_to_train_on)
    seq_len = int(cfg.max_target_length)
    x = jnp.ones((batch_size, seq_len, cfg.emb_dim), dtype=cfg.dtype)
    seg_ids = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))

    with (
        mock.patch.object(max_utils, "get_te_moe_recv_capacity_per_rank", return_value=64),
        mock.patch.object(bsa, "_te_moe_support_reason", return_value=None),
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
    ):
      layer = qwen3.Qwen3MoeDecoderLayer(cfg, mesh, MODEL_MODE_TRAIN, None, rngs=nnx.Rngs(0))
      gd, w, s = nnx.split(layer, nnx.Param, ...)
      unit = bsa.AutoUnit("qwen3_moe_te", cfg, engine="homogeneous")

      def _call_layer(l, x_in, da, _dk):
        seg, pos = da
        return l(x_in, seg, pos, deterministic=True, model_mode=MODEL_MODE_TRAIN)[0]

      plan = unit.plan(
          lambda w_, s_: nnx.merge(gd, w_, s_),
          _call_layer,
          x,
          w,
          s,
          (seg_ids, positions),
          (),
      )

    self.assertTrue(plan.additive)
    self.assertTrue(plan.sows_te_moe_capacity)
    self.assertEqual(plan.sows_lb, load_balance_loss_weight > 0.0)


if __name__ == "__main__":
  absltest.main()
