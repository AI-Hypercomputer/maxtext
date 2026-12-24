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

"""Config and 4-CPU 2x2-mesh parity tests for split SparseCore FSDP pin flags."""

import unittest
from unittest import mock

from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.interpreters import mlir
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path

_CPU_RA2A_REGISTERED = False


def _cpu_ragged_all_to_all(
    operand, output, input_offsets, send_sizes, output_offsets, recv_sizes, *, axis_name, axis_index_groups=None
):
  """CPU lowering for `ragged_all_to_all_p` used in 4-CPU EP+FSDP tests."""
  del send_sizes
  all_operands = jax.lax.all_gather(operand, axis_name=axis_name, axis_index_groups=axis_index_groups)
  output_offsets_ = jax.lax.all_to_all(
      output_offsets, axis_name=axis_name, split_axis=0, concat_axis=0, tiled=True, axis_index_groups=axis_index_groups
  )
  input_offsets_ = jax.lax.all_to_all(
      input_offsets, axis_name=axis_name, split_axis=0, concat_axis=0, tiled=True, axis_index_groups=axis_index_groups
  )
  num_slices = int(recv_sizes.shape[0])
  num_devices = int(all_operands.shape[0])
  slices_per_device = num_slices // num_devices
  rows = jnp.arange(output.shape[0], dtype=output_offsets_.dtype)
  max_src_row = max(operand.shape[0] - 1, 0)
  result = output
  for i in range(num_slices):
    src_idx = i // slices_per_device
    out_start = output_offsets_[i]
    size = recv_sizes[i]
    in_start = input_offsets_[i]
    in_slice = (rows >= out_start) & (rows < out_start + size)
    src_rows = jnp.clip(in_start + (rows - out_start), 0, max_src_row)
    gathered = all_operands[src_idx, src_rows]
    result = jnp.where(jnp.expand_dims(in_slice, tuple(range(1, output.ndim))), gathered, result)
  return result


def _register_cpu_ragged_all_to_all():
  global _CPU_RA2A_REGISTERED
  if not _CPU_RA2A_REGISTERED:
    mlir.register_lowering(
        jax.lax.ragged_all_to_all_p,
        mlir.lower_fun(_cpu_ragged_all_to_all, multiple_results=False),
        platform="cpu",
    )
    _CPU_RA2A_REGISTERED = True


def _count_in_shard_map(jaxpr, prim_name: str, in_shard_map: bool = False) -> int:
  """Counts `prim_name` ops nested inside `shard_map` equations."""
  inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
  total = 0
  for eqn in inner.eqns:
    if eqn.primitive.name == prim_name and in_shard_map:
      total += 1
    next_in_sm = in_shard_map or (eqn.primitive.name == "shard_map")
    for val in eqn.params.values():
      for item in val if isinstance(val, (tuple, list)) else (val,):
        if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
          total += _count_in_shard_map(item, prim_name, next_in_sm)
  return total


class MoePinSplitConfigTest(unittest.TestCase):

  def _init(self, **kw):
    return pyconfig.initialize(
        [None, get_test_config_path()], run_name="moe_pin_split_test", enable_checkpointing=False, **kw
    )

  def test_defaults_off(self):
    cfg = self._init()
    self.assertFalse(cfg.moe_pin_sparse_core_all_gathers)
    self.assertFalse(cfg.moe_pin_sparse_core_ep_all_gathers)
    self.assertFalse(cfg.moe_pin_sparse_core_fsdp_all_gathers)
    self.assertFalse(cfg.moe_pin_sparse_core_fsdp_all_gathers_fwd_only)

  def test_ep_only_is_accepted(self):
    cfg = self._init(moe_pin_sparse_core_ep_all_gathers=True)
    self.assertTrue(cfg.moe_pin_sparse_core_ep_all_gathers)
    self.assertFalse(cfg.moe_pin_sparse_core_all_gathers)

  def test_fsdp_pin_rejects_two_stage_all_gather(self):
    with self.assertRaises(Exception):
      self._init(moe_pin_sparse_core_fsdp_all_gathers=True, moe_fsdp_use_two_stage_all_gather=True)


class MoePinScReduceScatterTest(parameterized.TestCase):
  """4-CPU 2x2-mesh parity and fallback checks for in-shard_map SparseCore FSDP reduce-scatter."""

  def _build_layer(self, **overrides):
    """Builds a 2x2 `(expert=2, fsdp=2)` `RoutedMoE` instance for parity checks."""
    kwargs = {
        "run_name": "moe_sc_rs",
        "enable_checkpointing": False,
        "skip_jax_distributed_system": True,
        "hardware": "tpu",
        "sparse_matmul": True,
        "megablox": False,
        "use_tokamax_gmm": False,
        "use_gmm_v2": False,
        "use_ragged_sort": False,
        "use_ring_of_experts": False,
        "prefuse_moe_weights": False,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "base_emb_dim": 256,
        "base_mlp_dim": 256,
        "base_moe_mlp_dim": 256,
        "ici_expert_parallelism": 2,
        "ici_fsdp_parallelism": 2,
        "ici_tensor_parallelism": 1,
        "per_device_batch_size": 1,
        "max_target_length": 8,
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "log_config": False,
    }
    kwargs.update(overrides)
    cfg = pyconfig.initialize([None, get_test_config_path()], **kwargs)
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
      params = nnx.state(layer, nnx.Param)
      nnx.update(layer, jax.tree.map(jax.device_put, params, sharding.nnx_construct_named_sharding(params, mesh)))
    return cfg, mesh, layer

  def _run_layer(self, use_batch_split: bool, **overrides):
    """Runs forward and backward pass and returns outputs, gradients, and SC RS counts."""
    cfg, mesh, layer = self._build_layer(**overrides)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      graphdef, params, rest = nnx.split(layer, nnx.Param, ...)
      x_shd = sharding.create_sharding(mesh, ("activation_batch", None, None))
      x = jax.device_put(jax.random.normal(jax.random.key(0), (4, 8, 256), jnp.float32), x_shd)
      ct = jax.device_put(jax.random.normal(jax.random.key(1), (4, 8, 256), jnp.float32), x_shd)

      def loss_fn(p_in, x_in):
        m = nnx.merge(graphdef, p_in, rest)
        if use_batch_split:
          x_moe, route_in, _ = m.batch_split_route(x_in)
          x_val, x_scale, route_ag = m.batch_split_dispatch(x_moe, route_in)
          y_part, _, _ = m.batch_split_experts(x_moe, x_val, x_scale, route_ag)
          out = m.batch_split_combine(y_part, x_moe, route_ag)
        else:
          out, _, _ = m(x_in)
        return jnp.sum(out * ct), out

      step = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))
      with mock.patch.object(moe, "_fsdp_all_gather_sc_rs", wraps=moe._fsdp_all_gather_sc_rs) as sc_rs_spy:  # pylint: disable=protected-access
        traced = step.trace(params, x)
        rs_count = _count_in_shard_map(traced.jaxpr.jaxpr, "reduce_scatter")
        (_, out), (grads, dx) = traced.lower().compile()(params, x)
        call_count = sc_rs_spy.call_count
    return out, grads, dx, rs_count, call_count

  @parameterized.named_parameters(("regular", False), ("batch_split", True))
  def test_sc_fsdp_rs_matches_ordinary_reshard_and_fwd_only_fallback(self, use_batch_split: bool):
    if jax.device_count() < 4:
      self.skipTest("2x2 EPxFSDP parity test requires 4 CPU devices.")
    _register_cpu_ragged_all_to_all()
    extra = {"enable_batch_split": True, "use_ragged_sort": True, "use_ring_of_experts": True} if use_batch_split else {}
    out_sc, grads_sc, dx_sc, rs_sc, calls_sc = self._run_layer(
        use_batch_split, moe_pin_sparse_core_fsdp_all_gathers=True, **extra
    )
    out_fwd, grads_fwd, dx_fwd, rs_fwd, calls_fwd = self._run_layer(
        use_batch_split,
        moe_pin_sparse_core_fsdp_all_gathers=True,
        moe_pin_sparse_core_fsdp_all_gathers_fwd_only=True,
        **extra,
    )
    np.testing.assert_allclose(np.asarray(out_sc), np.asarray(out_fwd), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dx_sc), np.asarray(dx_fwd), rtol=1e-5, atol=1e-5)
    for k in ("wi_0", "wi_1", "wo"):
      g_sc = np.asarray(grads_sc[k][...])
      g_fwd = np.asarray(grads_fwd[k][...])
      self.assertGreater(float(np.abs(g_sc).max()), 1e-2)
      np.testing.assert_allclose(g_sc, g_fwd, rtol=1e-5, atol=1e-5, err_msg=f"{k} gradient mismatch")
    self.assertEqual(grads_sc["wi_0"][...].sharding.spec, P("expert", "fsdp"))
    self.assertEqual(grads_sc["wi_1"][...].sharding.spec, P("expert", "fsdp"))
    self.assertEqual(grads_sc["wo"][...].sharding.spec, P("expert", None, "fsdp"))
    self.assertEqual(calls_sc, 3)
    self.assertEqual(rs_sc, rs_fwd + 3)
    self.assertEqual(calls_fwd, 0)
    out_ord, grads_ord, dx_ord, rs_ord, calls_ord = self._run_layer(use_batch_split, **extra)
    np.testing.assert_allclose(np.asarray(out_sc), np.asarray(out_ord), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dx_sc), np.asarray(dx_ord), rtol=1e-5, atol=1e-5)
    for k in ("wi_0", "wi_1", "wo"):
      np.testing.assert_allclose(np.asarray(grads_sc[k][...]), np.asarray(grads_ord[k][...]), rtol=1e-5, atol=1e-5)
    self.assertEqual(calls_ord, 0)
    if not use_batch_split:
      self.assertEqual(rs_fwd, 0)
      self.assertEqual(rs_ord, 0)

  def test_exclusions_skip_in_shard_map_sc_reduce_scatter(self):
    if jax.device_count() < 4:
      self.skipTest("Requires 4 CPU devices.")
    _register_cpu_ragged_all_to_all()
    _, _, _, rs_ep_only, calls_ep_only = self._run_layer(False, moe_pin_sparse_core_ep_all_gathers=True)
    self.assertEqual(calls_ep_only, 0)
    self.assertEqual(rs_ep_only, 0)


if __name__ == "__main__":
  unittest.main()
