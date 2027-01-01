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

"""Tests for MoE initialization."""

import unittest

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.sharding import Mesh
import numpy as np

from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path

EMB_DIM = 256
MLP_DIM = 512


class MoeExpertInitTest(unittest.TestCase):
  """RoutedMoE expert kernels are initialized with per-expert fan-in."""

  def _make_model(self, num_experts, prefuse, kernel_init=None):
    """Small RoutedMoE with `num_experts` experts."""
    if kernel_init is None:
      kernel_init = nd_dense_init(1.0, "fan_in", "truncated_normal")
    num_devices = jax.device_count()
    num_experts = ((num_experts + num_devices - 1) // num_devices) * num_devices
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"moe_expert_init_{num_experts}_{prefuse}",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=num_experts,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=EMB_DIM,
        base_mlp_dim=MLP_DIM,
        base_moe_mlp_dim=MLP_DIM,
        dtype="bfloat16",
        weight_dtype="float32",
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        prefuse_moe_weights=prefuse,
        moe_unsliced_prefused_wi=prefuse,
        shard_exp_on_fsdp=True,
        ici_fsdp_parallelism=num_devices,
        per_device_batch_size=1,
        max_target_length=64,
        log_config=False,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=kernel_init,
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.mlp_dim,
          weight_dtype=cfg.weight_dtype,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )

  def _assert_std(self, kernel, fan_in, name, rtol=0.03):
    """Checks that each expert has std ~ 1 / sqrt(fan_in)."""
    expert_stds = np.asarray(kernel[...], np.float32).std(axis=(1, 2))
    np.testing.assert_allclose(
        expert_stds,
        fan_in**-0.5,
        rtol=rtol,
        err_msg=f"{name}: per-expert stds {expert_stds} for fan-in {fan_in}",
    )

  def test_separate_wi_and_wo_use_per_expert_fan_in(self):
    """Weights are initialized with the expected scales when prefuse=False."""
    model = self._make_model(num_experts=8, prefuse=False)
    self._assert_std(model.wi_0, EMB_DIM, "wi_0")
    self._assert_std(model.wi_1, EMB_DIM, "wi_1")
    self._assert_std(model.wo, MLP_DIM, "wo")

  def test_prefused_wi_and_wo_use_per_expert_fan_in(self):
    """Weights are initialized with the expected scales when prefuse=True."""
    model = self._make_model(num_experts=8, prefuse=True)
    self._assert_std(model.wi, EMB_DIM, "wi")
    self._assert_std(model.wo, MLP_DIM, "wo")

  def test_std_independent_of_num_experts(self):
    """Weight initialization scale is independent of the number of experts."""
    small = self._make_model(num_experts=8, prefuse=False)
    large = self._make_model(num_experts=32, prefuse=False)
    for name in ("wi_0", "wi_1", "wo"):
      std_small = float(np.asarray(getattr(small, name).get_value(), np.float32).std())
      std_large = float(np.asarray(getattr(large, name).get_value(), np.float32).std())
      np.testing.assert_allclose(std_small, std_large, rtol=0.03, err_msg=name)

  def test_five_arg_kernel_init_without_batch_axis(self):
    """Legacy 5-arg NdInitializer callables remain compatible with RoutedMoE."""

    def _legacy_init(key, shape, dtype, *_):
      return jax.random.normal(key, shape, dtype) * 0.02

    for prefuse in (False, True):
      model = self._make_model(num_experts=8, prefuse=prefuse, kernel_init=_legacy_init)
      self.assertEqual(model.wo[...].shape, (model.num_experts, MLP_DIM, EMB_DIM))


if __name__ == "__main__":
  unittest.main()
