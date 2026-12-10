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

"""Integration tests for canonical m3 transform composition (`scan -> remat -> quantize -> named scopes -> offload`)."""

from typing import Any
from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import quantizations
from maxtext.m3 import models as m3_models
from maxtext.m3.core.sharding import mesh_from_config
from maxtext.m3.infra import offload as m3_offload
from maxtext.m3.infra import quantization as m3_quant
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.train import loop
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path


def _make_config(output_dir: str, model_name: str, **overrides: Any):
  """Builds a small 4-CPU m3 config for transform composition tests."""
  argv = [
      "",
      get_test_config_path("base.yml"),
      f"base_output_directory={output_dir}",
      "run_name=m3_transform_composition_test",
      f"model_name={model_name}",
      "use_m3_model=true",
      "ici_fsdp_parallelism=2",
      "ici_tensor_parallelism=2",
      "per_device_batch_size=1.0",
      "max_target_length=16",
      "dtype=float32",
      "weight_dtype=float32",
      "matmul_precision=highest",
      "enable_checkpointing=false",
      "use_weight_converter=false",
      "skip_jax_distributed_system=true",
  ]
  if model_name == "qwen3-0.6b":
    argv.extend(
        [
            "override_model_config=true",
            "base_emb_dim=64",
            "base_mlp_dim=128",
            "base_num_decoder_layers=2",
            "base_num_query_heads=4",
            "base_num_kv_heads=2",
            "head_dim=16",
            "vocab_size=256",
        ]
    )
  argv.extend(f"{key}={value}" for key, value in overrides.items())
  return pyconfig.initialize(argv)


def _param_paths(model: nnx.Module) -> tuple[tuple[Any, ...], ...]:
  return tuple(path for path, _ in nnx.to_flat_state(nnx.state(model, nnx.Param)))


def _non_param_paths(model: nnx.Module) -> tuple[tuple[Any, ...], ...]:
  return tuple(path for path, _ in nnx.to_flat_state(nnx.state(model, nnx.Not(nnx.Param))))


def _assert_composed_invariants(
    tc: absltest.TestCase,
    baseline_paths: tuple[tuple[Any, ...], ...],
    model: nnx.Module,
    initial_non_param_paths: tuple[tuple[Any, ...], ...],
    mesh: jax.sharding.Mesh,
    *,
    abstract: bool = False,
) -> None:
  """Verifies path transparency, non-Param stability, Qwix wrappers, and pinned_host sharding."""
  composed_paths = _param_paths(model)
  tc.assertEqual(composed_paths, baseline_paths)
  for path in composed_paths:
    tc.assertNotIn("module", path, f"Wrapper leaked '.module.' segment into path {path}")
    tc.assertNotIn("_module", path, f"Wrapper leaked '._module.' segment into path {path}")

  tc.assertEqual(_non_param_paths(model), initial_non_param_paths)
  for path, var in nnx.to_flat_state(nnx.state(model)):
    tc.assertNotIsInstance(var, nnx.Intermediate, f"Unexpected sowed Intermediate at {path}")

  tc.assertIsInstance(model, m3_offload.HostOffloadedParameters)
  tc.assertTrue(hasattr(type(model), "_unquantized_type"))

  param_vars = [v for _, v in nnx.to_flat_state(nnx.state(model, nnx.Param)) if isinstance(v, nnx.Variable)]
  tc.assertNotEmpty(param_vars)
  exp_mesh = mesh.abstract_mesh if abstract else mesh
  sharded_multi_d = 0
  for var in param_vars:
    raw = var.get_raw_value()
    tc.assertIsInstance(raw.sharding, jax.sharding.NamedSharding)
    tc.assertEqual(raw.sharding.mesh, exp_mesh)
    tc.assertEqual(raw.sharding.memory_kind, "pinned_host")
    if raw.ndim >= 2 and any(axis is not None for axis in raw.sharding.spec):
      sharded_multi_d += 1
  tc.assertGreater(sharded_multi_d, 0)


class TransformCompositionTest(absltest.TestCase):
  """Tests `scan -> quantize -> remat -> offload` composition and negative controls."""

  def test_qwen3_8_flash_next_mini_scanned_composition_and_abstract_offload(self):
    out_dir = self.create_tempdir().full_path
    cfg = _make_config(
        out_dir,
        "qwen3.8-flash-next-mini",
        scan_layers="true",
        quantization="int8",
        use_qwix_quantization="true",
        remat_policy="full",
        parameter_memory_host_offload="true",
        optimizer_memory_host_offload="true",
    )
    mesh = mesh_from_config(cfg)
    with jax.set_mesh(mesh):
      baseline_model = nnx.eval_shape(
          lambda: m3_scan.maybe_apply_scan(m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0)), cfg)
      )
      baseline_paths = _param_paths(baseline_model)
      initial_non_param_paths = _non_param_paths(baseline_model)
      del baseline_model

      model = nnx.eval_shape(
          lambda: model_creation_utils.create_model(cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      )
      _assert_composed_invariants(self, baseline_paths, model, initial_non_param_paths, mesh, abstract=True)

      toks = jnp.ones((4, 16), dtype=jnp.int32)
      pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (4, 16))
      self.assertGreater(m3_quant.quantized_matmuls(model, jnp.int8, toks, pos), 0)

  def test_qwen3_8_flash_next_mini_composed_train_step_invariants(self):
    out_dir = self.create_tempdir().full_path
    cfg = _make_config(
        out_dir,
        "qwen3.8-flash-next-mini",
        override_model_config="true",
        base_emb_dim=64,
        ple_embed_dim=64,
        head_dim=32,
        mrope_section="[1,1,2]",
        vocab_size=128,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        base_mlp_dim=16,
        base_moe_mlp_dim=16,
        num_experts=4,
        hc_count=2,
        hc_lowrank=8,
        gdn_num_key_heads=1,
        gdn_num_value_heads=2,
        gdn_key_head_dim=16,
        gdn_value_head_dim=16,
        gdn_chunk_size=4,
        index_n_heads=1,
        index_head_dim=8,
        index_select_block_size=2,
        index_select_budget=4,
        mtp_num_layers=0,
        ngram_vocab_size_base=64,
        split_ngram_parts=2,
        matmul_precision="default",
        scan_layers="true",
        quantization="int8",
        use_qwix_quantization="true",
        remat_policy="full",
        parameter_memory_host_offload="true",
        optimizer_memory_host_offload="true",
        max_target_length=4,
    )
    mesh = mesh_from_config(cfg)
    with jax.set_mesh(mesh):
      model = model_creation_utils.create_model(cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      baseline_paths = _param_paths(model)
      initial_non_param_paths = _non_param_paths(model)
      toks = jnp.ones((4, 4), dtype=jnp.int32)
      pos = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (4, 4))
      optimizer = m3_offload.make_optimizer(model, loop.make_optimizer(cfg), cfg)
      step_fn = nnx.cached_partial(loop.train_step, model, optimizer)
      for _ in range(2):
        loss = step_fn({"inputs": toks, "positions": pos, "targets": toks})
        self.assertTrue(jnp.isfinite(loss))
      _assert_composed_invariants(self, baseline_paths, model, initial_non_param_paths, mesh)

  def test_negative_control_wrapper_inserting_module_segment_or_widening_state_is_caught(self):
    out_dir = self.create_tempdir().full_path
    cfg = _make_config(
        out_dir,
        "qwen3-0.6b",
        scan_layers="true",
        quantization="int8",
        use_qwix_quantization="true",
        remat_policy="full",
        parameter_memory_host_offload="true",
    )
    mesh = mesh_from_config(cfg)
    with jax.set_mesh(mesh):
      base_model = m3_scan.maybe_apply_scan(m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0)), cfg)
      baseline_paths = _param_paths(base_model)
      initial_non_param_paths = _non_param_paths(base_model)

      class _OpaqueWrapper(nnx.Module):

        def __init__(self, inner: nnx.Module):
          self.module = inner

      wrapped_opaque = _OpaqueWrapper(base_model)
      with self.assertRaisesRegex(AssertionError, "Tuples differ"):
        _assert_composed_invariants(self, baseline_paths, wrapped_opaque, initial_non_param_paths, mesh)

      composed = quantizations.maybe_quantize_model(base_model, cfg)
      composed = m3_remat.maybe_apply_remat(composed, cfg, model_mode=MODEL_MODE_TRAIN)
      composed = m3_offload.maybe_offload_parameters(composed, cfg)
      composed.leaked_activation = nnx.Intermediate(jnp.ones((2, 2), dtype=jnp.float32))
      with self.assertRaisesRegex(AssertionError, "Tuples differ"):
        _assert_composed_invariants(self, baseline_paths, composed, initial_non_param_paths, mesh)


if __name__ == "__main__":
  absltest.main()
