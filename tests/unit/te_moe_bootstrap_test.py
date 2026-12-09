# Copyright 2026 Google LLC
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

"""Tests of per-invocation TE EP capacity sizing without TE or GPU execution."""

from contextlib import nullcontext
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import CustomRule
from maxtext.layers import moe as moe_layers
from maxtext.layers import quantizations
from maxtext.utils import max_utils


class TeMoeBootstrapTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.config = SimpleNamespace(
        te_moe_block=True,
        gradient_accumulation_steps=3,
        micro_batch_size_to_train_on=96,
        micro_batch_size_to_eval_on=96,
        eval_interval=-1,
        num_experts=128,
        num_experts_per_tok=8,
        ragged_buffer_factor=2.0,
        moe_expert_input_dim=0,
        emb_dim=7168,
        dtype=jnp.bfloat16,
        custom_mesh_and_rule=CustomRule.DEFAULT,
        mesh_axes=["fsdp", "expert"],
    )
    self.mesh = mock.MagicMock(shape={"fsdp": 4, "expert": 4})
    ep = ModuleType("transformer_engine.jax.ep")
    moe = ModuleType("transformer_engine.jax.moe")
    self.bootstrap = ep.ep_bootstrap = mock.Mock()
    self.record = moe.record_ep_bootstrap_signature_for_moe = mock.Mock()
    self.capacity = moe.get_moe_recv_capacity_per_rank = mock.Mock(return_value=393216)
    self.enterContext(mock.patch.dict(sys.modules, {ep.__name__: ep, moe.__name__: moe}))
    self.enterContext(mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None))
    self.enterContext(mock.patch.object(jax, "local_device_count", return_value=1))
    self.enterContext(mock.patch.object(jax, "process_count", return_value=16))
    self.enterContext(mock.patch.object(jax, "process_index", return_value=0))
    self.enterContext(mock.patch.object(jax, "set_mesh", return_value=nullcontext()))

  def bootstrap_batch(self, loaded_batch=288):
    batch = {"inputs": jax.ShapeDtypeStruct((loaded_batch, 4096), jnp.int32)}
    max_utils.maybe_bootstrap_te_moe(self.config, self.mesh, batch)

  def assert_token_bound(self, expected):
    self.assertEqual(self.bootstrap.call_args.kwargs["max_tokens_per_rank"], expected)
    self.assertEqual(self.record.call_args.kwargs["max_tokens_per_rank"], expected)
    self.assertEqual(self.capacity.call_count, 2)
    for call in self.capacity.call_args_list:
      self.assertEqual(call.kwargs["max_tokens_per_rank"], expected)

  def test_capacity_is_independent_of_ga(self):
    for ga in (1, 2, 3, 16, 32):
      with self.subTest(ga=ga), mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None):
        self.capacity.reset_mock()
        self.config.gradient_accumulation_steps = ga
        self.bootstrap_batch(96 * ga)
        self.assert_token_bound(24576)
        self.assertEqual(self.bootstrap.call_args.kwargs["recv_capacity_per_rank"], 393216)
        self.assertEqual(self.record.call_args.kwargs["recv_capacity_per_rank"], 393216)
        self.assertEqual(max_utils.get_te_moe_recv_capacity_per_rank(), 393216)
        self.assertEqual(self.capacity.call_args.kwargs["recv_capacity_factor"], 2.0)

  def test_larger_eval_batch_is_covered(self):
    self.config.eval_interval = 10
    self.config.micro_batch_size_to_eval_on = 192
    self.bootstrap_batch()
    self.assert_token_bound(49152)

  def test_smaller_eval_batch_does_not_shrink_capacity(self):
    self.config.eval_interval = 10
    self.config.micro_batch_size_to_eval_on = 48
    self.bootstrap_batch()
    self.assert_token_bound(24576)

  def test_disabled_eval_does_not_inflate_capacity(self):
    self.config.micro_batch_size_to_eval_on = 192
    self.bootstrap_batch()
    self.assert_token_bound(24576)

  def test_expanded_loaded_microbatch_is_covered(self):
    self.bootstrap_batch(576)
    self.assert_token_bound(49152)

  def test_initialization_batch_is_covered_during_rampup(self):
    self.bootstrap_batch(144)
    self.assert_token_bound(24576)

  def test_indivisible_loaded_batch_raises(self):
    with self.assertRaisesRegex(ValueError, r"loaded batch size \(289\) must be divisible by GA steps \(3\)"):
      self.bootstrap_batch(289)
    self.bootstrap.assert_not_called()

  def test_unshardable_microbatch_raises(self):
    self.config.micro_batch_size_to_train_on = 97
    with self.assertRaisesRegex(ValueError, r"per-call batch size \(97\).*divisible by FSDP \* EP \(16\)"):
      self.bootstrap_batch(291)
    self.bootstrap.assert_not_called()

  def test_nonpositive_microbatch_raises(self):
    self.config.micro_batch_size_to_train_on = 0
    with self.assertRaisesRegex(ValueError, r"per-call batch size \(0\) must be positive.*FSDP \* EP \(16\)"):
      self.bootstrap_batch(0)
    self.bootstrap.assert_not_called()

  def test_repeated_bootstrap_is_cached(self):
    self.bootstrap_batch()
    self.bootstrap_batch()
    self.bootstrap.assert_called_once()

  def test_non_te_model_skips_bootstrap(self):
    self.config.te_moe_block = False
    self.bootstrap_batch()
    self.bootstrap.assert_not_called()

  def use_cp_as_ep(self):
    """cp-as-ep: experts over ("context", "expert"); 'context' splits the sequence, not the batch."""
    self.config.custom_mesh_and_rule = CustomRule.CP_AS_EP
    self.config.mesh_axes = ["data", "stage", "fsdp", "context", "expert"]
    self.config.gradient_accumulation_steps = 1
    self.config.micro_batch_size_to_train_on = 4
    self.mesh = mock.MagicMock(shape={"data": 1, "stage": 1, "fsdp": 4, "context": 8, "expert": 1})

  def test_cp_as_ep_sizes_over_all_ep_axes_per_token(self):
    self.use_cp_as_ep()
    self.bootstrap_batch(4)  # 4 sequences cannot be split over fsdp x EP = 32, but their tokens can
    self.assert_token_bound(4 * 4096 // 32)
    for call in self.capacity.call_args_list:
      self.assertEqual(call.kwargs["ep_size"], 8)

  def test_cp_as_ep_indivisible_tokens_raise(self):
    self.use_cp_as_ep()
    with self.assertRaisesRegex(ValueError, r"per-call token count \(12\).*divisible by FSDP \* EP \(32\)"):
      max_utils.maybe_bootstrap_te_moe(self.config, self.mesh, {"inputs": jax.ShapeDtypeStruct((4, 3), jnp.int32)})
    self.bootstrap.assert_not_called()


class TeMoeBlockTokenLayoutTest(unittest.TestCase):
  """_te_moe_block gives TE flat [tokens, hidden] inputs when the EP axes include 'context' (cp-as-ep)."""

  BATCH, SEQ, HIDDEN, TOP_K = 4, 8, 4, 2

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest("needs 4 devices")
    self.mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(1, 2, 2, 1), ("data", "fsdp", "context", "expert"))
    # A TE backend that returns its input, so the layer's reshapes must round-trip.
    self.backend = mock.Mock(side_effect=lambda x, **unused: (x, None, jnp.int32(0), None))
    te_moe = SimpleNamespace(moe=self.backend, RouterComputationInfo=SimpleNamespace, RoutingMapInfo=SimpleNamespace)
    modules = {
        "transformer_engine": mock.MagicMock(),
        "transformer_engine.jax": SimpleNamespace(moe=te_moe),
        "transformer_engine.jax.sharding": SimpleNamespace(MeshResource=SimpleNamespace),
    }
    self.enterContext(mock.patch.dict(sys.modules, modules))
    self.enterContext(mock.patch.object(moe_layers, "_get_te_moe_checkpoint_kwargs", return_value={}))
    self.enterContext(mock.patch.object(moe_layers, "_get_te_moe_cudnn_gmm_fusion_kwargs", return_value={}))
    self.enterContext(mock.patch.object(moe_layers, "_get_te_moe_weight_layout_kwargs", return_value={}))
    self.enterContext(mock.patch.object(moe_layers.max_utils, "get_te_moe_recv_capacity_per_rank", return_value=64))
    self.enterContext(
        mock.patch.object(
            quantizations.TransformerEngineQuantization,
            "get_moe_block_quantizer_sets",
            return_value=(object(), object()),
        )
    )

  def run_block(self, ep_name, rule):
    """Runs _te_moe_block with hash routing on [4, 8, 4] inputs; returns (inputs, indices, weights, output)."""
    layer = SimpleNamespace(
        config=SimpleNamespace(
            te_moe_block=True,
            use_random_routing=False,
            custom_mesh_and_rule=rule,
            te_gmm_quantization="te_no_quant",
            te_moe_disable_cudnn_gmm_fusion=False,
            mlp_activations=("silu", "linear"),
            te_moe_quantize_before_fsdp_all_gather=False,
        ),
        wi_scale=None,
        wo_scale=None,
        is_hash_routing=True,
        use_gate_bias=False,
        mesh=self.mesh,
        _expert_parallelism_name=ep_name,
        num_experts=8,
        num_experts_per_tok=self.TOP_K,
        wi_kernel_axes=(),
        wo_kernel_axes=(),
        dtype=jnp.float32,
        should_update_load_balance=lambda: False,
    )
    inputs = jnp.arange(self.BATCH * self.SEQ * self.HIDDEN, dtype=jnp.float32).reshape(self.BATCH, self.SEQ, self.HIDDEN)
    indices = (
        jnp.arange(self.BATCH * self.SEQ * self.TOP_K, dtype=jnp.int32).reshape(self.BATCH, self.SEQ, self.TOP_K) % 8
    )
    weights = jnp.ones((self.BATCH, self.SEQ, self.TOP_K), jnp.float32)
    output, _, _ = moe_layers.RoutedMoE._te_moe_block(  # pylint: disable=protected-access
        layer, inputs, None, None, None, None, None, None, routing_indices=indices, routing_weights=weights
    )
    return inputs, indices, weights, output

  def test_cp_as_ep_hands_te_flat_tokens(self):
    inputs, indices, weights, output = self.run_block(("context", "expert"), CustomRule.CP_AS_EP)
    received = self.backend.call_args.args[0]
    kwargs = self.backend.call_args.kwargs
    tokens = self.BATCH * self.SEQ
    # Batch-major flattening: token i is (batch i // SEQ, position i % SEQ).
    self.assertEqual(received.shape, (tokens, self.HIDDEN))
    np.testing.assert_array_equal(received, inputs.reshape(tokens, self.HIDDEN))
    expected_sharding = NamedSharding(self.mesh, P(("data", "fsdp", "context"), None))
    self.assertTrue(received.sharding.is_equivalent_to(expected_sharding, 2), received.sharding)
    self.assertEqual(kwargs["input_axes"], ())
    self.assertEqual(kwargs["mesh_resource"].ep_resource, ("context", "expert"))
    router_info = kwargs["router_info"]
    np.testing.assert_array_equal(router_info.routing_indices, indices.reshape(tokens, self.TOP_K))
    np.testing.assert_array_equal(router_info.routing_weights, weights.reshape(tokens, self.TOP_K))
    # The output comes back as [batch, sequence, hidden].
    self.assertEqual(output.shape, inputs.shape)
    np.testing.assert_array_equal(output, inputs)

  def test_default_rules_keep_the_batch_layout(self):
    inputs, indices, _, output = self.run_block("expert", CustomRule.DEFAULT)
    received = self.backend.call_args.args[0]
    kwargs = self.backend.call_args.kwargs
    self.assertEqual(received.shape, inputs.shape)
    self.assertEqual(kwargs["input_axes"], ("activation_batch", "activation_norm_length", None))
    self.assertEqual(kwargs["router_info"].routing_indices.shape, indices.shape)
    np.testing.assert_array_equal(output, inputs)


class ExpertParallelismAxesTest(unittest.TestCase):
  """expert_parallelism_axes gives the axes the routed MoE layer uses for expert parallelism."""

  def ep_axes(self, rule):
    return max_utils.expert_parallelism_axes(SimpleNamespace(custom_mesh_and_rule=rule))

  def test_cp_as_ep_rules_give_context_and_expert(self):
    for rule in (CustomRule.CP_AS_EP, CustomRule.CP_AS_EP_DENSE_NO_CP, CustomRule.CP_AS_EP_DENSE_FSDP):
      self.assertEqual(self.ep_axes(rule), ("context", "expert"), rule)

  def test_tp_as_ep_gives_expert_and_tensor(self):
    self.assertEqual(self.ep_axes(CustomRule.TP_AS_EP), ("expert", "tensor"))

  def test_other_rules_give_expert(self):
    # expert-on-fsdp-ep and shard-exp-on-fsdp map 'exp' to ('expert', 'fsdp') but the MoE layer's EP axis is "expert".
    for rule in (CustomRule.DEFAULT, CustomRule.EXPERT_ON_FSDP_EP, CustomRule.SHARD_EXP_ON_FSDP, CustomRule.EP_AS_CP):
      self.assertEqual(self.ep_axes(rule), "expert", rule)


class TransformerEngineContextTest(unittest.TestCase):
  """transformer_engine_context only names mesh axes and takes the EP axes from the 'exp' rule."""

  def setUp(self):
    super().setUp()
    sharding = ModuleType("transformer_engine.jax.sharding")
    self.mesh_resource = sharding.MeshResource = mock.Mock()
    sharding.global_shard_guard = mock.Mock(return_value=nullcontext())
    self.enterContext(mock.patch.dict(sys.modules, {sharding.__name__: sharding}))

  def resources(self, config):
    with max_utils.transformer_engine_context(config):
      pass
    return self.mesh_resource.call_args.kwargs

  def test_cp_as_ep_mesh(self):
    config = SimpleNamespace(
        mesh_axes=["data", "stage", "fsdp", "context", "expert"],
        custom_mesh_and_rule=CustomRule.CP_AS_EP,
    )
    kwargs = self.resources(config)
    self.assertIsNone(kwargs["tp_resource"])
    self.assertIsNone(kwargs["tpsp_resource"])
    self.assertEqual(kwargs["dp_resource"], "data")
    self.assertEqual(kwargs["fsdp_resource"], "fsdp")
    self.assertEqual(kwargs["cp_resource"], "context")
    self.assertEqual(kwargs["ep_resource"], ("context", "expert"))


if __name__ == "__main__":
  unittest.main()
