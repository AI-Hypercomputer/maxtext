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


def _make_config(output_dir: str, model_name: str, *extra_argv: str, **overrides: Any):
  """Builds a small 4-CPU m3 config for transform composition tests."""
  argv = [
      "",
      get_test_config_path("base.yml"),
      f"base_output_directory={output_dir}",
      f"model_name={model_name}",
      *(
          "run_name=m3_transform_composition_test use_m3_model=true ici_fsdp_parallelism=2 "
          "ici_tensor_parallelism=2 per_device_batch_size=1.0 max_target_length=16 dtype=float32 "
          "weight_dtype=float32 matmul_precision=highest enable_checkpointing=false "
          "use_weight_converter=false skip_jax_distributed_system=true"
      ).split(),
  ]
  if model_name == "qwen3-0.6b":
    argv += (
        "override_model_config=true base_emb_dim=64 base_mlp_dim=128 base_num_decoder_layers=2 "
        "base_num_query_heads=4 base_num_kv_heads=2 head_dim=16 vocab_size=256"
    ).split()
  argv += [*extra_argv, *(f"{key}={value}" for key, value in overrides.items())]
  return pyconfig.initialize(argv)


def _param_paths(model: nnx.Module) -> tuple[tuple[Any, ...], ...]:
  return tuple(path for path, _ in nnx.to_flat_state(nnx.state(model, nnx.Param)))


def _non_param_paths(model: nnx.Module) -> tuple[tuple[Any, ...], ...]:
  return tuple(path for path, _ in nnx.to_flat_state(nnx.state(model, nnx.Not(nnx.Param))))


def _assert_opt_state_pinned(tc: absltest.TestCase, optimizer: nnx.Optimizer) -> None:
  opt_vars = [
      v
      for _, v in nnx.to_flat_state(nnx.state(optimizer, nnx.OptState))
      if isinstance(v, nnx.Variable) and v.get_raw_value().ndim > 0
  ]
  tc.assertTrue(opt_vars)
  for ov in opt_vars:
    tc.assertEqual(ov.get_raw_value().sharding.memory_kind, "pinned_host")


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

  for path, var in nnx.to_flat_state(nnx.state(model)):
    tc.assertNotIsInstance(var, nnx.Intermediate, f"Unexpected sowed Intermediate at {path}")
  tc.assertEqual(_non_param_paths(model), initial_non_param_paths)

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
  """Tests `scan -> remat -> quantize -> named scopes -> offload` composition and negative controls."""

  def test_qwen3_8_flash_next_mini_scanned_composition_and_abstract_offload(self):
    out_dir = self.create_tempdir().full_path
    toks = jnp.ones((4, 16), dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (4, 16))
    for model_name, extra in (
        ("qwen3-0.6b", {}),
        ("qwen3.8-flash-next-mini", {"override_model_config": "true", "base_num_decoder_layers": 8}),
    ):
      cfg = _make_config(
          out_dir,
          model_name,
          scan_layers="true",
          quantization="int8",
          use_qwix_quantization="true",
          remat_policy="full",
          parameter_memory_host_offload="true",
          optimizer_memory_host_offload="true",
          **extra,
      )
      mesh = mesh_from_config(cfg)
      with jax.set_mesh(mesh):
        base_m = nnx.eval_shape(
            lambda c=cfg, m=mesh: m3_scan.maybe_apply_scan(m3_models.create_model(c, m, rngs=nnx.Rngs(0)), c)
        )
        baseline_paths, initial_non_param_paths = _param_paths(base_m), _non_param_paths(base_m)
        del base_m
        model = nnx.eval_shape(
            lambda c=cfg, m=mesh: model_creation_utils.create_model(c, m, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
        )
        if model_name == "qwen3-0.6b":
          self.assertIsInstance(model.decoder.layers, m3_scan.ScannedLayers)
        else:
          self.assertIsNotNone(model.decoder.cycles)
        _assert_composed_invariants(self, baseline_paths, model, initial_non_param_paths, mesh, abstract=True)
        self.assertGreater(m3_quant.quantized_matmuls(model, jnp.int8, toks, pos), 0)
        gdef, state = nnx.split(model)

        def _fwd(s, t, p, gd=gdef):
          return nnx.merge(gd, s)(t, p)

        self.assertIn("remat2", str(jax.make_jaxpr(_fwd)(state, toks, pos)))
        self.assertIn("decoder/", jax.jit(_fwd).lower(state, toks, pos).as_text(debug_info=True))

  def test_qwen3_8_flash_next_mini_composed_train_step_invariants(self):
    out_dir = self.create_tempdir().full_path
    tiny_args = (
        "override_model_config=true base_num_decoder_layers=8 base_emb_dim=16 ple_embed_dim=8 head_dim=16 "
        "mrope_section=[1,1,0] vocab_size=16 base_num_query_heads=2 base_num_kv_heads=2 base_mlp_dim=4 "
        "base_moe_mlp_dim=4 num_experts=2 hc_count=2 hc_lowrank=4 gdn_num_key_heads=2 gdn_num_value_heads=2 "
        "gdn_key_head_dim=4 gdn_value_head_dim=4 gdn_chunk_size=2 index_n_heads=1 index_head_dim=4 "
        "index_select_block_size=2 index_select_budget=2 mtp_num_layers=0 ngram_vocab_size_base=8 "
        "split_ngram_parts=2 matmul_precision=default scan_layers=true quantization=int8 "
        "use_qwix_quantization=true remat_policy=full parameter_memory_host_offload=true "
        "optimizer_memory_host_offload=true max_target_length=2"
    ).split()
    cfg = _make_config(out_dir, "qwen3.8-flash-next-mini", *tiny_args)
    mesh = mesh_from_config(cfg)
    with jax.set_mesh(mesh):
      raw_m = nnx.eval_shape(lambda: m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0)))
      baseline_paths, initial_non_param_paths = _param_paths(raw_m), _non_param_paths(raw_m)
      del raw_m
      model = model_creation_utils.create_model(cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      self.assertIsNotNone(model.decoder.cycles)
      toks = jnp.ones((4, 2), dtype=jnp.int32)
      pos = jnp.broadcast_to(jnp.arange(2, dtype=jnp.int32)[None, :], (4, 2))
      self.assertGreater(m3_quant.quantized_matmuls(model, jnp.int8, toks, pos), 0)
      optimizer = m3_offload.make_optimizer(model, loop.make_optimizer(cfg, model=model, mesh=mesh), cfg)
      _assert_opt_state_pinned(self, optimizer)
      step_fn = nnx.cached_partial(loop.train_step, model, optimizer)
      for _ in range(2):
        loss = step_fn({"inputs": toks, "positions": pos, "targets": toks})
        self.assertTrue(jnp.isfinite(loss))
      _assert_opt_state_pinned(self, optimizer)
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
      base_model = nnx.eval_shape(
          lambda: m3_scan.maybe_apply_scan(m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0)), cfg)
      )
      baseline_paths = _param_paths(base_model)
      initial_non_param_paths = _non_param_paths(base_model)

      class _OpaqueWrapper(nnx.Module):

        def __init__(self, inner: nnx.Module):
          self.module = inner

      wrapped_opaque = _OpaqueWrapper(base_model)
      with self.assertRaisesRegex(AssertionError, "Tuples differ"):
        _assert_composed_invariants(self, baseline_paths, wrapped_opaque, initial_non_param_paths, mesh, abstract=True)

      composed = nnx.eval_shape(
          lambda: m3_offload.maybe_offload_parameters(
              m3_remat.maybe_apply_remat(
                  quantizations.maybe_quantize_model(
                      m3_scan.maybe_apply_scan(m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0)), cfg), cfg
                  ),
                  cfg,
                  model_mode=MODEL_MODE_TRAIN,
              ),
              cfg,
          )
      )
      composed.leaked_activation = nnx.Intermediate(jax.ShapeDtypeStruct((2, 2), dtype=jnp.float32))
      with self.assertRaisesRegex(AssertionError, "Unexpected sowed Intermediate"):
        _assert_composed_invariants(self, baseline_paths, composed, initial_non_param_paths, mesh, abstract=True)


if __name__ == "__main__":
  absltest.main()
