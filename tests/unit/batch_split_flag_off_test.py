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

"""Checks that `enable_batch_split=False` never reaches batch-split-only code paths."""

from __future__ import annotations

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import batch_split
from maxtext.layers import batch_split_inhomogeneous
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers.embeddings import Embed
from maxtext.layers.nnx_decoders import NNXDecoder
from maxtext.models import gemma4
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path

_COMMON = {
    "override_model_config": True,
    "run_name": "batch_split_flag_off_test",
    "vocab_size": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "shared_experts": 1,
    "max_target_length": 8,
    "per_device_batch_size": 2.0,
    "ici_data_parallelism": -1,
    "ici_fsdp_parallelism": 2,
    "ici_expert_parallelism": 2,
    "ici_tensor_parallelism": 1,
    "scan_layers": True,
    "sparse_matmul": True,
    "use_ring_of_experts": True,
    "use_ragged_sort": False,
    "megablox": False,
    "use_tokamax_gmm": False,
    "attention": "dot_product",
    "dtype": "float32",
    "weight_dtype": "float32",
    "matmul_precision": "highest",
    "remat_policy": "full",
    "dropout_rate": 0.0,
    "load_balance_loss_weight": 0.0,
    "param_scan_axis": 1,
    "prefetch_fsdp_defer_grad_reduce_scatter": False,
    "skip_jax_distributed_system": True,
    "enable_batch_split": False,
}

_DSV3 = {
    "model_name": "deepseek3-671b",
    "decoder_block": "deepseek",
    "base_emb_dim": 32,
    "base_mlp_dim": 64,
    "base_moe_mlp_dim": 32,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 4,
    "head_dim": 8,
    "q_lora_rank": 16,
    "kv_lora_rank": 16,
    "qk_nope_head_dim": 4,
    "qk_rope_head_dim": 4,
    "v_head_dim": 8,
    "n_routing_groups": 2,
    "topk_routing_group": 1,
    "first_num_dense_layers": 1,
    "base_num_decoder_layers": 3,
    "num_decoder_layers": 3,
    "routed_bias": True,
    "routed_bias_update_rate": 0.0,
    "routed_score_func": "sigmoid",
}

_GEMMA4 = {
    "model_name": "gemma4-26b",
    "decoder_block": "gemma4",
    "base_emb_dim": 32,
    "base_mlp_dim": 32,
    "base_moe_mlp_dim": 32,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 2,
    "head_dim": 8,
    "global_head_dim": 16,
    "global_num_kv_heads": 2,
    "sliding_window_size": 4,
    "use_post_attn_norm": True,
    "use_post_ffw_norm": True,
    "share_kv_projections": True,
    "norm_topk_prob": True,
    "base_num_decoder_layers": 6,
    "num_decoder_layers": 6,
    "capacity_factor": -1,
}

_QWEN3_NEXT = {
    "model_name": "qwen3-next-80b-a3b",
    "base_emb_dim": 32,
    "base_mlp_dim": 32,
    "base_moe_mlp_dim": 32,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 1,
    "head_dim": 16,
    "inhomogeneous_layer_cycle_interval": 4,
    "gdn_key_head_dim": 8,
    "gdn_value_head_dim": 8,
    "gdn_num_key_heads": 2,
    "gdn_num_value_heads": 4,
    "gdn_chunk_size": 4,
    "base_num_decoder_layers": 4,
    "num_decoder_layers": 4,
    "capacity_factor": -1,
}


def _make_config(model: dict, **overrides):
  kv = dict(_COMMON)
  kv.update(model)
  kv.update(overrides)
  return pyconfig.initialize(["", get_test_config_path()] + [f"{k}={v}" for k, v in kv.items()])


def _shard(module, mesh):
  graphdef, state = nnx.split(module)
  state = jax.tree.map(jax.device_put, state, sharding.nnx_construct_named_sharding(state, mesh))
  return nnx.merge(graphdef, state)


def _with_sharding(tree, mesh):
  """Attaches concrete `NamedSharding`s to abstract `ShapeDtypeStruct` leaves for `make_jaxpr` tracing."""
  return jax.tree.map(
      lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s) if hasattr(x, "shape") else x,
      tree,
      sharding.nnx_construct_named_sharding(tree, mesh),
  )


def _trace_decoder_fwd_bwd(cfg):
  """Traces forward+backward of `NNXDecoder` abstractly (zero eager init/compile) and returns the jaxpr text."""
  mesh = maxtext_utils.get_mesh_from_config(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):

    def _init():
      d = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      e = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=0.5),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(0),
      )
      nnx.pop(d, nnx.RngState, nnx.RngCount)
      return d, e

    decoder, shared_emb = nnx.eval_shape(_init)
    graphdef, params, rest = nnx.split(decoder, nnx.Param, ...)
    emb_gd, emb_st = nnx.split(shared_emb)
    params_sh = _with_sharding(params, mesh)
    rest_sh = _with_sharding(rest, mesh)
    emb_sh = _with_sharding(emb_st, mesh)

    batch, seq = cfg.global_batch_size_to_train_on, cfg.max_target_length
    data_sharding = (
        jax.sharding.NamedSharding(
            mesh, sharding.logical_to_mesh_axes(("activation_batch", "activation_length"), mesh=mesh)
        )
        if cfg.shard_mode == "explicit"
        else None
    )
    ids = jax.ShapeDtypeStruct((batch, seq), jnp.int32, sharding=data_sharding)
    segment_ids = jax.ShapeDtypeStruct((batch, seq), jnp.int32, sharding=data_sharding)
    positions = jax.ShapeDtypeStruct((batch, seq), jnp.int32, sharding=data_sharding)

    def trace_fn(p, r, est, tok_ids, seg_ids, pos):
      emb = nnx.merge(emb_gd, est, copy=True)

      def loss_fn(p_):
        m = nnx.merge(graphdef, p_, r, copy=True)
        logits, _, _ = m(emb, tok_ids, pos, decoder_segment_ids=seg_ids, deterministic=True, model_mode=MODEL_MODE_TRAIN)
        return jnp.mean(logits.astype(jnp.float32) ** 2)

      return jax.value_and_grad(loss_fn)(p)

    return str(jax.make_jaxpr(trace_fn)(params_sh, rest_sh, emb_sh, ids, segment_ids, positions))


def _forbid(*targets):
  """Patches each `(module, name)` with a mock that fails the test when called."""
  return [
      mock.patch.object(mod, name, side_effect=AssertionError(f"{mod.__name__}.{name} reached with batch split off"))
      for mod, name in targets
  ]


class _FourDeviceTest(parameterized.TestCase):
  """Skips unless at least 4 (simulated) devices are available."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires 4 simulated CPU devices, got {jax.device_count()}")


class FlagOffModelTest(_FourDeviceTest):
  """Traces full fwd+bwd with `enable_batch_split=False` and forbids every batch-split-only helper."""

  @parameterized.named_parameters(
      ("dsv3_explicit", _DSV3, "explicit", False),
      ("dsv3_explicit_prefetch", _DSV3, "explicit", True),
      ("dsv3_auto", _DSV3, "auto", False),
      ("dsv3_auto_prefetch", _DSV3, "auto", True),
      ("gemma4_explicit", _GEMMA4, "explicit", False),
      ("gemma4_explicit_prefetch", _GEMMA4, "explicit", True),
      ("qwen3_next_explicit", _QWEN3_NEXT, "explicit", False),
  )
  def test_flag_off_skips_batch_split_paths(self, model, shard_mode, prefetch):
    cfg = _make_config(model, shard_mode=shard_mode, prefetch_fsdp_weights=prefetch)
    self.assertFalse(cfg.enable_batch_split)
    patches = _forbid(
        (batch_split, "apply_layers_with_batch_split"),
        (batch_split_inhomogeneous, "apply_layers_with_batch_split"),
        (moe, "_cast_reduced_kernel"),
        (gemma4, "_mul_aligned_scale"),
    )
    for p in patches:
      p.start()
      self.addCleanup(p.stop)
    self.assertIn("lambda", _trace_decoder_fwd_bwd(cfg))


class GateLogitFlagTest(_FourDeviceTest):
  """`GateLogit` keeps main's kernel cast and logical output sharding unless batch split is on."""

  def _call_gate(self, enable_batch_split):
    """Calls a `GateLogit` on batch-sharded inputs and returns `(output, cast_spy, create_sharding_spy)`."""
    cfg = _make_config(_DSV3, shard_mode="explicit")
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      gate = moe.GateLogit(
          in_features_shape=cfg.emb_dim,
          out_features_shape=cfg.num_experts,
          model_name=cfg.model_name,
          mesh=mesh,
          rngs=nnx.Rngs(0),
          kernel_axes=("embed", None),
          shard_mode=cfg.shard_mode,
          enable_batch_split=enable_batch_split,
      )
      gate = _shard(gate, mesh)
      x_sharding = jax.sharding.NamedSharding(
          mesh, sharding.logical_to_mesh_axes(("activation_batch", "activation_length", None), mesh=mesh)
      )
      x = jax.device_put(jnp.ones((jax.device_count(), cfg.max_target_length, cfg.emb_dim), jnp.float32), x_sharding)
      real_cast = moe._cast_reduced_kernel  # pylint: disable=protected-access
      with (
          mock.patch.object(moe, "_cast_reduced_kernel", wraps=real_cast) as cast_spy,
          mock.patch.object(moe, "create_sharding", wraps=moe.create_sharding) as sharding_spy,
      ):
        out, _ = gate(x)
    return out, cast_spy, sharding_spy

  def test_flag_off_uses_plain_cast_and_logical_sharding(self):
    _, cast_spy, sharding_spy = self._call_gate(enable_batch_split=False)
    cast_spy.assert_not_called()
    self.assertIn(("activation_batch", "activation_length", None), [c.args[1] for c in sharding_spy.call_args_list])

  def test_flag_on_uses_batch_split_cast_and_input_sharding(self):
    _, cast_spy, sharding_spy = self._call_gate(enable_batch_split=True)
    cast_spy.assert_called_once()
    self.assertNotIn(("activation_batch", "activation_length", None), [c.args[1] for c in sharding_spy.call_args_list])

  def _gate_grads(self, enable_batch_split):
    """Returns `jax.grad` of a scalar loss through `GateLogit` w.r.t. its params under explicit sharding."""
    cfg = _make_config(_DSV3, shard_mode="explicit")
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      gate = _shard(
          moe.GateLogit(
              in_features_shape=cfg.emb_dim,
              out_features_shape=cfg.num_experts,
              model_name=cfg.model_name,
              mesh=mesh,
              rngs=nnx.Rngs(0),
              kernel_axes=("embed", None),
              shard_mode=cfg.shard_mode,
              enable_batch_split=enable_batch_split,
          ),
          mesh,
      )
      x_sharding = jax.sharding.NamedSharding(
          mesh, sharding.logical_to_mesh_axes(("activation_batch", "activation_length", None), mesh=mesh)
      )
      x = jax.device_put(
          jax.random.normal(jax.random.PRNGKey(3), (jax.device_count(), cfg.max_target_length, cfg.emb_dim)),
          x_sharding,
      )
      graphdef, params, rest = nnx.split(gate, nnx.Param, ...)

      def loss_fn(p):
        out, _ = nnx.merge(graphdef, p, rest, copy=True)(x)
        return jnp.sum(out.astype(jnp.float32) ** 2)

      return jax.jit(jax.grad(loss_fn))(params)

  def test_flag_on_gradients_match_flag_off(self):
    """The batch-split `GateLogit` backward (including `_cast_reduced_kernel`'s VJP) matches the regular path."""
    ref = jax.tree_util.tree_leaves(self._gate_grads(enable_batch_split=False))
    got = jax.tree_util.tree_leaves(self._gate_grads(enable_batch_split=True))
    self.assertEqual(len(ref), len(got))
    for r, g in zip(ref, got):
      self.assertEqual((r.shape, r.dtype), (g.shape, g.dtype))
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-6)

  def test_cast_reduced_kernel_backward_restores_dtype_and_sharding(self):
    """`_cast_reduced_kernel` casts a `reduced` kernel forward and returns an original-dtype cotangent."""
    mesh = jax.make_mesh(
        (2, 2), ("fsdp", "expert"), axis_types=(jax.sharding.AxisType.Explicit,) * 2, devices=jax.devices()[:4]
    )
    kernel = jax.ShapeDtypeStruct(
        (8, 4),
        jnp.float32,
        sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("expert", None, reduced={"fsdp"})),
    )

    def loss_fn(k):
      return jnp.sum(moe._cast_reduced_kernel(k, jnp.bfloat16).astype(jnp.float32))  # pylint: disable=protected-access

    with jax.set_mesh(mesh):
      grad = jax.eval_shape(jax.grad(loss_fn), kernel)
    self.assertEqual((grad.shape, grad.dtype), (kernel.shape, kernel.dtype))


class MlpBlockFlagTest(_FourDeviceTest):
  """`MlpBlock` constrains its intermediates with the logical rules unless batch split is on."""

  def _caller_spec_constraints(self, enable_batch_split):
    """Returns the `maybe_shard_with_pspec` calls that used the caller's intermediate pspec."""
    cfg = _make_config(_DSV3, shard_mode="auto", enable_batch_split=enable_batch_split)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      mlp = linears.MlpBlock(
          config=cfg,
          mesh=mesh,
          in_features=cfg.emb_dim,
          intermediate_dim=cfg.mlp_dim,
          activations=("silu", "linear"),
          intermediate_dropout_rate=0.0,
          rngs=nnx.Rngs(0),
      )
      caller_spec = jax.sharding.PartitionSpec("fsdp", None, "expert")
      intermediate_sharding = jax.sharding.NamedSharding(mesh, caller_spec)
      x = jnp.ones((4, cfg.max_target_length, cfg.emb_dim), jnp.float32)
      with mock.patch.object(linears, "maybe_shard_with_pspec", wraps=linears.maybe_shard_with_pspec) as spy:
        jax.make_jaxpr(lambda v: mlp(v, deterministic=True, intermediate_sharding=intermediate_sharding))(x)
    return [c for c in spy.call_args_list if c.args[1] == caller_spec]

  def test_flag_off_ignores_caller_pspec_for_intermediates(self):
    self.assertEmpty(self._caller_spec_constraints(enable_batch_split=False))

  def test_flag_on_follows_caller_pspec_for_intermediates(self):
    self.assertNotEmpty(self._caller_spec_constraints(enable_batch_split=True))


if __name__ == "__main__":
  absltest.main()
