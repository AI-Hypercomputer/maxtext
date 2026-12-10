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

"""Unit tests for abstract sharding verifier and AbstractMesh/explicit setup."""

from unittest import mock
from absl.testing import absltest
import jax
from jax.sharding import AxisType, Mesh
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.configs import pyconfig
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.infra import aot_estimator
from tests.utils.test_helpers import get_test_config_path

_BASE_KW = {
    "enable_single_controller": True,
    "override_model_config": True,
    "per_device_batch_size": 1.0,
    "max_target_length": 64,
    "remat_policy": "none",
    "scan_layers": False,
    "enable_checkpointing": False,
    "skip_jax_distributed_system": True,
}


def _cpu_mesh(*, fsdp: int = 2, context: int = 1, tensor: int = 2, expert: int = 1) -> Mesh:
  devs = np.array(jax.devices()[: fsdp * context * tensor * expert]).reshape((1, 1, fsdp, 1, context, tensor, 1, expert))
  return Mesh(devs, m3_sharding.MESH_AXIS_NAMES)


def _init_config(model_name: str, **overrides):
  return pyconfig.initialize(
      ["train.py", get_test_config_path("base.yml")], model_name=model_name, **(_BASE_KW | overrides)
  )


class AOTEstimatorUnitTest(absltest.TestCase):
  """Tests abstract sharding, AbstractMesh/explicit setup, and validation controls."""

  def test_trace_abstract_sharding_and_capabilities(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 host CPU devices.")
    st = aot_estimator.CapabilityStatus
    rep = aot_estimator.trace_abstract_sharding(
        _init_config("qwen3-0.6b", base_num_decoder_layers=2), mesh=_cpu_mesh(), include_optimizer=False
    )
    fsdp_ax, tensor_ax = ("fsdp", "fsdp_transpose", "context", "expert"), ("tensor", "tensor_sequence")
    self.assertEqual(rep.param_specs["token_embedder.embedding"], P(tensor_ax, fsdp_ax))
    self.assertEqual(rep.param_specs["decoder.layers.layers.0.self_attention.query.kernel"], P(fsdp_ax, tensor_ax, None))
    self.assertEqual(rep.param_specs["decoder.layers.layers.0.mlp.wo.kernel"], P(tensor_ax, fsdp_ax))
    self.assertEqual(
        rep.model_capabilities, {"expert_parallelism": st.NOT_APPLICABLE, "sequence_parallel_capable": st.SUPPORTED}
    )
    self.assertEqual(rep.active_features["sequence_parallel"], st.NOT_APPLICABLE)
    cp_cfg = _init_config(
        "qwen3-0.6b",
        base_num_decoder_layers=1,
        ici_fsdp_parallelism=2,
        ici_context_parallelism=2,
        context_parallel_load_balance=False,
    )
    rep_cp = aot_estimator.trace_abstract_sharding(
        cp_cfg, mesh=_cpu_mesh(fsdp=2, context=2, tensor=1), include_optimizer=False
    )
    self.assertEqual(
        (rep_cp.active_features["context_parallelism"], rep_cp.active_features["sequence_parallel"]),
        (st.SUPPORTED, st.SUPPORTED),
    )
    rep_moe = aot_estimator.trace_abstract_sharding(
        _init_config("granite-3.0-1b-a400m", base_num_decoder_layers=1),
        mesh=_cpu_mesh(fsdp=2, tensor=1, expert=2),
        include_optimizer=False,
    )
    self.assertEqual(rep_moe.model_capabilities["expert_parallelism"], st.SUPPORTED)

  def test_maxtext_muon_and_abstract_mesh_explicit_mode(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 host CPU devices.")
    mesh = _cpu_mesh()
    with jax.set_mesh(mesh):
      rep = aot_estimator.trace_abstract_sharding(
          _init_config("qwen3-0.6b", base_num_decoder_layers=1, opt_type="muon", muon_type="maxtext_muon"),
          mesh=mesh,
          include_optimizer=True,
      )
    self.assertGreater(rep.device_arg_bytes, 0)
    for shard_mode, axis_types in (("auto", (AxisType.Auto,) * 8), ("explicit", (AxisType.Explicit,) * 8)):
      abs_mesh = jax.sharding.AbstractMesh((1, 1, 2, 1, 1, 2, 1, 1), m3_sharding.MESH_AXIS_NAMES, axis_types=axis_types)
      rep_abs = aot_estimator.trace_abstract_sharding(
          _init_config(
              "qwen3-0.6b", base_num_decoder_layers=1, opt_type="muon", muon_type="maxtext_muon", shard_mode=shard_mode
          ),
          mesh=abs_mesh,
          include_optimizer=True,
      )
      self.assertGreater(rep_abs.device_arg_bytes, 0)
      self.assertEqual(rep_abs.param_shardings["token_embedder.embedding"].mesh.axis_types, axis_types)
    abs_default = jax.sharding.AbstractMesh((1, 1, 2, 1, 1, 2, 1, 1), m3_sharding.MESH_AXIS_NAMES)
    rep_def = aot_estimator.trace_abstract_sharding(
        _init_config("qwen3-0.6b", base_num_decoder_layers=1, shard_mode="auto"),
        mesh=abs_default,
        include_optimizer=False,
    )
    self.assertEqual(rep_def.param_shardings["token_embedder.embedding"].mesh.axis_types, (AxisType.Auto,) * 8)

  def test_negative_controls_moe_and_mesh_validation(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 host CPU devices.")
    mesh = _cpu_mesh()
    bad_moe = _init_config("qwen3-0.6b", num_experts=4, base_mlp_dim=64, base_moe_mlp_dim=64, use_tokamax_gmm=True)
    with self.assertRaisesRegex(ValueError, "MoEExecutor"):
      aot_estimator.trace_abstract_sharding(bad_moe, mesh=mesh, include_optimizer=False)
    bad_ep = _init_config(
        "deepseek3-tiny",
        ici_fsdp_parallelism=1,
        ici_tensor_parallelism=1,
        ici_expert_parallelism=1,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=False,
    )
    with (
        mock.patch.object(aot_estimator, "_trace_abstract_model_and_optimizer", side_effect=AssertionError("early exit")),
        self.assertRaisesRegex(ValueError, "sparse_matmul=True"),
    ):
      aot_estimator.trace_abstract_sharding(bad_ep, mesh=_cpu_mesh(fsdp=2, tensor=1, expert=2), include_optimizer=False)
    with self.assertRaisesRegex(ValueError, "requires a TPU mesh/device"):
      aot_estimator.trace_abstract_sharding(
          _init_config("qwen3-0.6b", base_num_decoder_layers=1, max_target_length=128, attention="splash"),
          mesh=mesh,
          include_optimizer=False,
      )


if __name__ == "__main__":
  absltest.main()
