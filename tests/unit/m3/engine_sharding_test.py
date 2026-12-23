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

"""Unit tests for `MaxTextTrainingEngine` mesh sharing and per-leaf `NamedSharding` preservation."""

import importlib
import sys
import types
from typing import Any

from absl.testing import absltest
import flax
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import nnx_wrappers  # pylint: disable=unused-import
from maxtext.m3.core.sharding import mesh_from_config
from maxtext.utils import model_creation_utils
import numpy as np
from tests.utils.test_helpers import get_test_config_path
from tests.utils.tunix_stub import HAS_TUNIX, TE_PKG_NAME, with_tunix_stub_if_needed


def _make_engine_cfg(output_dir: str, **overrides: Any):
  """Builds a small 4-CPU m3 Qwen3 config for engine sharding tests."""
  opts = (
      f"base_output_directory={output_dir} run_name=m3_engine_sharding_test model_name=qwen3-0.6b use_m3_model=true "
      "override_model_config=true base_emb_dim=64 base_mlp_dim=128 base_num_decoder_layers=2 "
      "base_num_query_heads=4 base_num_kv_heads=2 head_dim=16 vocab_size=256 ici_fsdp_parallelism=2 "
      "ici_tensor_parallelism=2 per_device_batch_size=1.0 max_target_length=8 dtype=float32 weight_dtype=float32 "
      "enable_checkpointing=false use_weight_converter=false skip_jax_distributed_system=true"
  ).split()
  return pyconfig.initialize(["", get_test_config_path("base.yml"), *opts, *(f"{k}={v}" for k, v in overrides.items())])


def _assert_engine_preserves_m3_sharding(tc: absltest.TestCase, engine: Any, mesh: jax.sharding.Mesh) -> None:
  """Verifies `engine._mesh == mesh` and multi-D parameter leaves keep non-replicated `NamedSharding`."""
  tc.assertEqual(engine._mesh, mesh)  # pylint: disable=protected-access
  flat_params = nnx.to_flat_state(nnx.state(engine.model, nnx.Param))
  tc.assertNotEmpty(flat_params)

  non_replicated_multi_d = 0
  for path, var in flat_params:
    arr = var.get_raw_value()
    leaf_sharding = arr.sharding
    engine_sharding = engine._mesh_sharding(arr)  # pylint: disable=protected-access
    tc.assertIsInstance(leaf_sharding, jax.sharding.NamedSharding, f"Non-NamedSharding at {path}")
    tc.assertEqual(leaf_sharding.mesh, mesh, f"Mesh mismatch at {path}")
    tc.assertEqual(engine_sharding, leaf_sharding, f"_mesh_sharding mismatch at {path}")
    if arr.ndim >= 2 and "scale" not in path:
      tc.assertNotEqual(leaf_sharding.spec, jax.sharding.PartitionSpec(), f"Replicated weight at {path}")
      tc.assertTrue(any(axis is not None for axis in leaf_sharding.spec), f"All-None spec at {path}")
      non_replicated_multi_d += 1
  tc.assertGreater(non_replicated_multi_d, 0)


class EngineShardingTest(absltest.TestCase):
  """Verifies `MaxTextTrainingEngine` mesh identity and per-leaf `NamedSharding` on `m3`."""

  def test_engine_and_from_pretrained_preserve_sharding_after_nnx_wrappers_import(self):
    prev_flax_flag = flax.config.flax_always_shard_variable
    prev_using = nnx.using_eager_sharding()
    with nnx.use_eager_sharding(False):
      self.assertFalse(nnx.using_eager_sharding())
      out_dir = self.create_tempdir().full_path
      cfg = _make_engine_cfg(out_dir)
      mesh = mesh_from_config(cfg)

      model = model_creation_utils.from_pretrained(
          config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rng_key=jax.random.PRNGKey(0), wrap_with_tunix_adapter=False
      )
      wi0_sharding = model.decoder.layers.mlp.wi_0.kernel.get_raw_value().sharding
      self.assertIsInstance(wi0_sharding, jax.sharding.NamedSharding)
      self.assertEqual(wi0_sharding.mesh, mesh)
      self.assertNotEqual(wi0_sharding.spec, jax.sharding.PartitionSpec())

      with with_tunix_stub_if_needed() as (eng_mod, _):
        engine = eng_mod.MaxTextTrainingEngine(cfg, mesh=mesh, wrap_with_tunix_adapter=False)
        _assert_engine_preserves_m3_sharding(self, engine, mesh)
    self.assertEqual(flax.config.flax_always_shard_variable, prev_flax_flag)
    self.assertEqual(nnx.using_eager_sharding(), prev_using)

  def test_negative_control_missing_eager_sharding_or_mismatched_mesh_falls_back_to_replicated(self):
    prev_flax_flag = flax.config.flax_always_shard_variable
    prev_using = nnx.using_eager_sharding()
    with nnx.use_eager_sharding(False):
      out_dir = self.create_tempdir().full_path
      cfg = _make_engine_cfg(out_dir)
      mesh = mesh_from_config(cfg)

      with jax.set_mesh(mesh):
        unsharded_init = nnx.with_partitioning(nnx.initializers.normal(), jax.sharding.PartitionSpec("fsdp", "tensor"))
        lazy_param = nnx.Param(unsharded_init(jax.random.PRNGKey(0), (64, 128), jnp.float32))
      self.assertEqual(lazy_param.get_raw_value().sharding.spec, jax.sharding.PartitionSpec())

      other_mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]).reshape((2, 1)), ("fsdp", "tensor"))
      other_sharding = jax.sharding.NamedSharding(other_mesh, jax.sharding.PartitionSpec("fsdp", "tensor"))
      mismatched_leaf = jax.device_put(jnp.ones((64, 128), dtype=jnp.float32), other_sharding)
      with with_tunix_stub_if_needed() as (eng_mod, _):
        engine = eng_mod.MaxTextTrainingEngine(cfg, mesh=mesh, wrap_with_tunix_adapter=False)
        resolved = engine._mesh_sharding(mismatched_leaf)  # pylint: disable=protected-access
        self.assertEqual(resolved.spec, jax.sharding.PartitionSpec())
        engine.model.decoder.layers.mlp.wi_0.kernel.set_raw_value(mismatched_leaf)
        with self.assertRaisesRegex(AssertionError, "Mesh mismatch"):
          _assert_engine_preserves_m3_sharding(self, engine, mesh)
    self.assertEqual(flax.config.flax_always_shard_variable, prev_flax_flag)
    self.assertEqual(nnx.using_eager_sharding(), prev_using)

  def test_eager_sharding_and_tunix_stub_restore_global_state(self):
    pkg = sys.modules.get(TE_PKG_NAME)
    attrs = ("maxtext_engine", "rl_engine", "metrics", "base_engine")
    had_attrs = {a: pkg is not None and hasattr(pkg, a) for a in attrs}
    orig_flax_flag = flax.config.flax_always_shard_variable
    orig_stack = list(nnx.use_eager_sharding.get_stack())
    orig_using = nnx.using_eager_sharding()
    try:
      flax.config.update("flax_always_shard_variable", True)
      with nnx.use_eager_sharding(True):
        self.test_engine_and_from_pretrained_preserve_sharding_after_nnx_wrappers_import()
        self.assertTrue(nnx.using_eager_sharding())
        self.assertTrue(flax.config.flax_always_shard_variable)
        self.test_negative_control_missing_eager_sharding_or_mismatched_mesh_falls_back_to_replicated()
        self.assertTrue(nnx.using_eager_sharding())
        self.assertTrue(flax.config.flax_always_shard_variable)
    finally:
      flax.config.update("flax_always_shard_variable", orig_flax_flag)
    self.assertEqual(flax.config.flax_always_shard_variable, orig_flax_flag)
    self.assertEqual(list(nnx.use_eager_sharding.get_stack()), orig_stack)
    self.assertEqual(nnx.using_eager_sharding(), orig_using)
    if not HAS_TUNIX and (pkg_after := sys.modules.get(TE_PKG_NAME)) is not None:
      for attr, had in had_attrs.items():
        self.assertEqual(hasattr(pkg_after, attr), had)

  def test_broken_tunix_package_raises_instead_of_activating_stubs(self):
    parent_name, child = TE_PKG_NAME.rsplit(".", 1)
    sub_pfx = ("tunix.", f"{TE_PKG_NAME}.")

    def _snapshot():
      parent = sys.modules.get(parent_name)
      mods = {k: v for k, v in sys.modules.items() if k in ("tunix", TE_PKG_NAME) or k.startswith(sub_pfx)}
      return mods, parent, parent is not None and hasattr(parent, child), getattr(parent, child, None)

    def _restore(mods, parent, had_attr, attr):
      for k in [k for k in sys.modules if k in ("tunix", TE_PKG_NAME) or k.startswith(sub_pfx)]:
        sys.modules.pop(k, None)
      sys.modules.update(mods)
      if parent is not None:
        if had_attr:
          setattr(parent, child, attr)
        elif hasattr(parent, child):
          delattr(parent, child)

    orig = _snapshot()
    try:
      preloaded = importlib.import_module(TE_PKG_NAME)
      parent = sys.modules[parent_name]
      self.assertIs(getattr(parent, child), preloaded)
      saved = _snapshot()
      for k in saved[0]:
        sys.modules.pop(k, None)
      sys.modules["tunix"] = types.ModuleType("tunix")
      try:
        with self.assertRaises(ImportError), with_tunix_stub_if_needed():
          pass
      finally:
        _restore(*saved)
      self.assertIs(sys.modules[TE_PKG_NAME], preloaded)
      self.assertIs(getattr(parent, child), preloaded)
    finally:
      _restore(*orig)


if __name__ == "__main__":
  absltest.main()
