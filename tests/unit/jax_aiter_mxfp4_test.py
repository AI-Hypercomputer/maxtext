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

"""Tests for the optional JAX-AITER routed-expert matmuls."""

import sys

import jax
from jax import numpy as jnp
import numpy as np
import pytest

from maxtext.kernels import jax_aiter_mxfp4


@pytest.mark.parametrize(
    "sizes, expected_bounds, rows_used",
    [([2, 0, 3], [0, 256, 256, 512], 5), ([0, 0, 0], [0, 0, 0, 0], 0), ([2, 0, 7], [0, 256, 256, 512], 6)],
)
def test_expert_padding(sizes, expected_bounds, rows_used):
  rows = jnp.arange(1, 7, dtype=jnp.float32)
  bounds, to_padded, to_compact = jax_aiter_mxfp4._row_indices(jnp.asarray(sizes), rows.size)  # pylint: disable=protected-access

  def round_trip(x):
    padded = jnp.take(x, to_padded, mode="fill", fill_value=0)
    return jnp.take(padded, to_compact, mode="fill", fill_value=0)

  np.testing.assert_array_equal(bounds, expected_bounds)
  np.testing.assert_array_equal(round_trip(rows), jnp.where(jnp.arange(rows.size) < rows_used, rows, 0))
  np.testing.assert_array_equal(jax.grad(lambda x: round_trip(x).sum())(rows), jnp.arange(rows.size) < rows_used)


def _require_mxfp4_gpu():
  device = jax.devices()[0]
  if device.platform != "gpu" or not any(part in device.device_kind for part in ("MI350X", "MI355X", "gfx950")):
    pytest.skip("requires a ROCm gfx950 GPU")
  pytest.importorskip("jax_aiter.ops.moe_mxfp4")


@pytest.mark.gpu_only
@pytest.mark.parametrize("k,n", [(256, 512), (288, 320)])
def test_grouped_forward_and_backward(k, n):
  _require_mxfp4_gpu()
  # Include an empty expert, uneven groups and nonzero data in the unused tail.
  group_sizes = jnp.array([3, 0, 5], dtype=jnp.int32)
  keys = jax.random.split(jax.random.key(42), 3)
  # {-1, 0, 1} is represented exactly in MXFP4 in every scaling block.
  lhs, rhs, dy = (
      jax.random.randint(key, shape, -1, 2).astype(jnp.bfloat16)
      for key, shape in zip(keys, ((10, k), (3, k, n), (10, n)))
  )

  def with_grads(fn):
    out, pullback = jax.vjp(fn, lhs, rhs)
    return (out, *pullback(dy))

  def bf16_reference(x, w):
    # Compute independently of the padding code.
    expert = jnp.minimum(jnp.searchsorted(jnp.array([3, 3, 8]), jnp.arange(10), side="right"), 2)
    full = jnp.einsum("mk,mkn->mn", x, w[expert], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return jnp.where(jnp.arange(10)[:, None] < 8, full, 0)

  actual = jax.jit(lambda: with_grads(lambda x, w: jax_aiter_mxfp4.grouped_gemm(x, w, group_sizes)))()
  expected = jax.jit(lambda: with_grads(bf16_reference))()
  for result, ref in zip(actual, expected):
    np.testing.assert_array_equal(result, ref)


def _routed_config(**overrides):
  """Builds a small Qwen3 routed-expert configuration for the integration test."""
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from tests.utils.test_helpers import get_test_config_path  # pylint: disable=import-outside-toplevel

  settings = {
      "run_name": "jax_aiter_mxfp4_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "model_name": "qwen3-30b-a3b",
      "override_model_config": True,
      "base_emb_dim": 256,
      "base_mlp_dim": 256,
      "base_moe_mlp_dim": 256,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "dtype": "bfloat16",
      "megablox": False,
      "sparse_matmul": True,
      "attention": "cudnn_flash_te",
      "packing": False,
      "per_device_batch_size": 1,
      "max_target_length": 16,
  }
  return pyconfig.initialize([None, get_test_config_path()], **(settings | overrides))


def test_config_defaults_and_rejects_non_gpu(monkeypatch):
  monkeypatch.setitem(sys.modules, "jax_aiter", None)
  assert not _routed_config(hardware="cpu").use_jax_aiter_mxfp4_grouped_gemm
  with pytest.raises(ValueError, match="requires: ROCm GPU hardware"):
    _routed_config(hardware="cpu", use_jax_aiter_mxfp4_grouped_gemm=True)


@pytest.mark.gpu_only
def test_routed_moe_uses_mxfp4_in_forward_and_backward():
  _require_mxfp4_gpu()
  # pylint: disable=import-outside-toplevel
  from flax.linen import partitioning as nn_partitioning
  from maxtext.layers import moe
  from maxtext.layers.initializers import nd_dense_init
  from maxtext.utils import maxtext_utils
  from tests.utils import linen_wrappers

  cfg = _routed_config(hardware="gpu", use_jax_aiter_mxfp4_grouped_gemm=True)
  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  model = linen_wrappers.to_linen(
      moe.RoutedMoE,
      name="MoeBlock",
      config=cfg,
      num_experts=cfg.num_experts,
      num_experts_per_tok=cfg.num_experts_per_tok,
      mesh=mesh,
      kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", "mlp"),
      intermediate_dim=cfg.mlp_dim,
      dtype=cfg.dtype,
  )
  x = jax.random.normal(jax.random.key(1), (jax.device_count(), 16, 256), dtype=jnp.bfloat16)

  def loss(params):
    y, _, _ = model.apply({"params": params}, x)
    return jnp.mean(y.astype(jnp.float32) ** 2)

  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    rng = jax.random.key(0)
    variables = linen_wrappers.init_variables(model, {"params": rng, "dropout": rng})
    compiled = jax.jit(jax.value_and_grad(loss)).lower(variables["params"])
    assert "FlydslDispatchJA" in compiled.as_text()
    value, grads = compiled.compile()(variables["params"])
  assert np.isfinite(value) and value > 0
  leaves = jax.tree.leaves(grads)
  assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)
  assert any(jnp.any(leaf != 0) for leaf in leaves)
