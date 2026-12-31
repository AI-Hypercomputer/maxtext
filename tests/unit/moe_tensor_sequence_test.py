# Copyright 2023–2026 Google LLC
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
"""Unit tests for sparse MoE with tensor_sequence parallelism."""

import os
import unittest

if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip()

from absl.testing import parameterized
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.configs import pyconfig
from maxtext.layers import moe, nnx_wrappers
from maxtext.layers.initializers import nd_dense_init, variable_to_logically_partitioned
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


_SEQ = 16
_EMB = 32
_NUM_EXPERTS = 4
_TOP_K = 2


def _make_moe(run_name, **overrides):
  """Builds a tiny Mixtral-style RoutedMoE layer and mesh for unit testing."""
  kwargs = {
      "run_name": run_name,
      "enable_checkpointing": False,
      "decoder_block": "mixtral",
      "base_emb_dim": _EMB,
      "base_mlp_dim": 64,
      "base_moe_mlp_dim": 64,
      "num_experts": _NUM_EXPERTS,
      "num_experts_per_tok": _TOP_K,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "float32_gate_logits": True,
      "megablox": False,
      "per_device_batch_size": 2,
      "max_target_length": _SEQ,
      "load_balance_loss_weight": 0.0,
      "ici_fsdp_parallelism": 1,
  }
  kwargs.update(overrides)
  cfg = pyconfig.initialize([None, get_test_config_path()], **kwargs)
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  model = nnx_wrappers.to_linen(
      moe.RoutedMoE,
      name="MoeBlock",
      metadata_fn=variable_to_logically_partitioned,
      abstract_init=False,
      config=cfg,
      num_experts=_NUM_EXPERTS,
      num_experts_per_tok=_TOP_K,
      mesh=mesh,
      kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", "mlp"),
      intermediate_dim=cfg.moe_mlp_dim,
      dtype=cfg.dtype,
  )
  return cfg, mesh, model


def _unbox(val):
  return np.asarray(getattr(val, "value", val))


class SparseMoeTensorSequenceTest(parameterized.TestCase):
  """Verifies sparse_matmul forward/backward parity under tensor_sequence parallelism."""

  def _init_params(self, mlp_bias):
    """Initializes RoutedMoE parameters, filling biases with non-zero values when enabled."""
    rng_model, rng_bias = jax.random.split(jax.random.PRNGKey(11))
    cfg, mesh, model = _make_moe("init", ici_fsdp_parallelism=4, sparse_matmul=False, mlp_bias=mlp_bias)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      params = model.init({"params": rng_model, "dropout": rng_model}, nnx_method=lambda _: None)["params"]
      if mlp_bias:
        # Give biases non-zero values so any bias sharding mismatch affects outputs and gradients.
        def _fill_bias(path, leaf):
          key_str = jax.tree_util.keystr(path)
          if "bias" in key_str:
            seed = sum(ord(ch) for ch in key_str)
            val = jax.random.normal(jax.random.fold_in(rng_bias, seed), leaf.value.shape, jnp.float32) * 0.25
            return leaf.replace_boxed(val)
          return leaf

        params = jax.tree_util.tree_map_with_path(_fill_bias, params, is_leaf=lambda v: hasattr(v, "value"))
    return params

  def _run_forward_and_grad(self, run_name, params, x, **overrides):
    cfg, mesh, model = _make_moe(run_name, **overrides)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def loss_fn(p):
        out, _, _ = model.apply({"params": p}, x)
        return jnp.sum(out**2), out

      (_, out), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
    return np.asarray(out), grads

  @parameterized.named_parameters(
      ("no_bias_ragged_dot", False, False, {"ici_tensor_sequence_parallelism": 4}),
      ("with_bias_ragged_dot", True, False, {"ici_tensor_sequence_parallelism": 4}),
      ("no_bias_megablox", False, True, {"ici_tensor_sequence_parallelism": 4}),
      ("with_bias_megablox", True, True, {"ici_tensor_sequence_parallelism": 4}),
      ("with_bias_tsp_and_tp", True, False, {"ici_tensor_sequence_parallelism": 2, "ici_tensor_parallelism": 2}),
      ("with_bias_shard_exp_on_fsdp", True, False, {"ici_tensor_sequence_parallelism": 4, "shard_exp_on_fsdp": True}),
  )
  def test_sparse_moe_tensor_sequence_parity(self, mlp_bias, megablox, sharding_overrides):
    """Checks forward and gradient parity across sparse MoE backends and sharding branches."""
    if jax.device_count() != 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")

    x = jax.random.normal(jax.random.PRNGKey(23), (2 * jax.device_count(), _SEQ, _EMB), jnp.float32)
    params = self._init_params(mlp_bias=mlp_bias)

    ref_out, ref_grads = self._run_forward_and_grad(
        "ref_dense",
        params,
        x,
        ici_fsdp_parallelism=4,
        sparse_matmul=False,
        mlp_bias=mlp_bias,
    )
    tsp_out, tsp_grads = self._run_forward_and_grad(
        "tsp_sparse",
        params,
        x,
        sparse_matmul=True,
        megablox=megablox,
        mlp_bias=mlp_bias,
        **sharding_overrides,
    )

    np.testing.assert_allclose(tsp_out, ref_out, rtol=1e-5, atol=1e-5)
    for path, leaf in jax.tree_util.tree_leaves_with_path(
        tsp_grads, is_leaf=lambda v: hasattr(v, "value") or isinstance(v, jax.Array)
    ):
      ref_leaf = ref_grads
      for key in path:
        ref_leaf = ref_leaf[key.key] if hasattr(key, "key") else ref_leaf[key.idx]
      got_g = _unbox(leaf)
      want_g = _unbox(ref_leaf)
      rel_err = np.linalg.norm(got_g - want_g) / max(np.linalg.norm(want_g), 1e-12)
      self.assertLess(rel_err, 1e-4, f"Gradient mismatch at {jax.tree_util.keystr(path)}: rel_err={rel_err:.3e}")

  def test_sparse_moe_tensor_sequence_with_wo_fsdp_on_mlp(self):
    if jax.device_count() != 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")

    x = jax.random.normal(jax.random.PRNGKey(29), (2 * jax.device_count(), _SEQ, _EMB), jnp.float32)
    params = self._init_params(mlp_bias=True)

    ref_out, ref_grads = self._run_forward_and_grad(
        "ref_dense_wo_mlp",
        params,
        x,
        ici_fsdp_parallelism=4,
        sparse_matmul=False,
        mlp_bias=True,
    )
    custom_rules = [
        ["mlp_moe_out", ["fsdp", "tensor", "tensor_sequence"]],
        ["embed_moe_out", []],
    ]
    tsp_out, tsp_grads = self._run_forward_and_grad(
        "tsp_sparse_wo_mlp",
        params,
        x,
        ici_tensor_sequence_parallelism=4,
        sparse_matmul=True,
        mlp_bias=True,
        moe_wo_fsdp_on_mlp=True,
        logical_axis_rules=custom_rules,
    )

    np.testing.assert_allclose(tsp_out, ref_out, rtol=1e-5, atol=1e-5)
    for path, leaf in jax.tree_util.tree_leaves_with_path(
        tsp_grads, is_leaf=lambda v: hasattr(v, "value") or isinstance(v, jax.Array)
    ):
      ref_leaf = ref_grads
      for key in path:
        ref_leaf = ref_leaf[key.key] if hasattr(key, "key") else ref_leaf[key.idx]
      got_g = _unbox(leaf)
      want_g = _unbox(ref_leaf)
      rel_err = np.linalg.norm(got_g - want_g) / max(np.linalg.norm(want_g), 1e-12)
      self.assertLess(rel_err, 1e-4, f"Gradient mismatch at {jax.tree_util.keystr(path)}: rel_err={rel_err:.3e}")

  def test_fp8_gathered_scale_pspec_strips_tensor_sequence(self):
    if jax.device_count() != 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")

    cfg, mesh, _ = _make_moe("fp8_scale_tsp", ici_tensor_sequence_parallelism=4, sparse_matmul=True)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=_NUM_EXPERTS,
          num_experts_per_tok=_TOP_K,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=moe.nnx.Rngs(0),
      )
      for weight_name in ("wi_0", "wi_1", "wo"):
        pspec = layer._fp8_gathered_scale_pspec(weight_name)  # pylint: disable=protected-access
        flat_axes = []
        for entry in pspec:
          if isinstance(entry, tuple):
            flat_axes.extend(entry)
          elif entry is not None:
            flat_axes.append(entry)
        self.assertNotIn("tensor_sequence", flat_axes, f"tensor_sequence leaked in {weight_name} scale pspec: {pspec}")


if __name__ == "__main__":
  unittest.main()
