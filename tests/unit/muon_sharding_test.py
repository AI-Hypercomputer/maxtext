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

"""Integration tests for sharded Muon optimizer."""

import os
import subprocess
import sys
import unittest

from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
from maxtext.optimizers import muon as _muon
from maxtext.optimizers import reshape_utils
import numpy as np
import optax
from optax.contrib import _muon as optax_muon
import pytest

_REQUIRED_CPU_DEVICES = 8

pytestmark = pytest.mark.cpu_only


@pytest.mark.cpu_only
def test_sharded_muon_on_cpu_mesh():
  """Runs the Muon sharding tests in a subprocess with forced 8 CPU devices."""
  env = os.environ.copy()
  env["XLA_FLAGS"] = env.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={_REQUIRED_CPU_DEVICES}"
  env["JAX_PLATFORMS"] = "cpu"
  result = subprocess.run(
      [sys.executable, __file__],
      env=env,
      capture_output=True,
      text=True,
      check=False,
  )
  assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
  assert "MUON_SHARDING_TESTS_PASSED" in result.stdout


class MuonShardingTest(parameterized.TestCase):
  __test__ = False

  def setUp(self):
    super().setUp()
    try:
      cpu_devices = jax.devices("cpu")
    except (RuntimeError, ValueError):
      self.skipTest(f"MuonShardingTest requires {_REQUIRED_CPU_DEVICES} CPU devices; CPU" " backend unavailable.")
    if len(cpu_devices) < _REQUIRED_CPU_DEVICES:
      self.skipTest(
          f"MuonShardingTest requires {_REQUIRED_CPU_DEVICES} CPU devices;" " executed via test_sharded_muon_on_cpu_mesh."
      )

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_scale_by_muon_matches_optax_contrib(self, axis_type):
    """Tests that scale_by_muon matches optax.contrib.scale_by_muon on sharded batch array."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", None, None))

    key = jax.random.key(42)
    key_w, key_g = jax.random.split(key)
    w = jax.device_put(jax.random.normal(key_w, (4, 8, 16)), sharding)
    g = jax.device_put(jax.random.normal(key_g, (4, 8, 16)), sharding)

    params = {"w": w}
    grads = {"w": g}

    local_dim_nums = {"w": _muon.ShardedMuonDimensionNumbers(reduction_axis=1, output_axis=2, sharding=sharding)}
    optax_dim_nums = {"w": optax_muon.MuonDimensionNumbers(reduction_axis=1, output_axis=2)}

    local_transform = _muon.scale_by_muon(
        weight_dimension_numbers=local_dim_nums,
    )
    optax_transform = optax_muon.scale_by_muon(weight_dimension_numbers=optax_dim_nums)

    local_state = local_transform.init(params)
    optax_state = optax_transform.init(params)

    local_updates, _ = local_transform.update(grads, local_state, params)
    optax_updates, _ = optax_transform.update(grads, optax_state, params)

    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, optax_updates["w"].sharding)
    else:
      self.assertEqual(local_updates["w"].shape, w.shape)
      self.assertFalse(jnp.isnan(local_updates["w"]).any())

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_2d_tensor_reduction_and_output_axes(self, axis_type):
    """Tests that scale_by_muon handles 2D tensors with sharded matrix axes."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", "y"))

    key = jax.random.key(42)
    key_w, key_g = jax.random.split(key)
    w = jax.device_put(jax.random.normal(key_w, (8, 16)), sharding)
    g = jax.device_put(jax.random.normal(key_g, (8, 16)), sharding)

    params = {"w": w}
    grads = {"w": g}

    local_transform = _muon.scale_by_muon(
        weight_dimension_numbers={"w": _muon.ShardedMuonDimensionNumbers(sharding=sharding)},
    )
    optax_transform = optax_muon.scale_by_muon(
        weight_dimension_numbers={"w": optax_muon.MuonDimensionNumbers()},
    )
    local_updates, _ = local_transform.update(grads, local_transform.init(params), params)
    unsharded_params = jax.device_get(params)
    unsharded_grads = jax.device_get(grads)
    optax_updates, _ = optax_transform.update(unsharded_grads, optax_transform.init(unsharded_params), unsharded_params)

    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, sharding)

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_3d_unsharded_batch_with_sharded_matrix_axes(self, axis_type):
    """Tests 3D tensor (4, 8, 16) where batch axis 0 is unsharded and matrix axes (1, 2) are sharded,
    triggering all-to-all.
    """
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "x", "y"))

    key = jax.random.key(42)
    key_w, key_g = jax.random.split(key)
    w = jax.device_put(jax.random.normal(key_w, (4, 8, 16)), sharding)
    g = jax.device_put(jax.random.normal(key_g, (4, 8, 16)), sharding)

    params = {"w": w}
    grads = {"w": g}

    dim_num = _muon.ShardedMuonDimensionNumbers(reduction_axis=1, output_axis=2, sharding=sharding)
    optax_dim_num = optax_muon.MuonDimensionNumbers(reduction_axis=1, output_axis=2)

    local_transform = _muon.scale_by_muon(
        weight_dimension_numbers={"w": dim_num},
    )
    optax_transform = optax_muon.scale_by_muon(weight_dimension_numbers={"w": optax_dim_num})

    local_state = local_transform.init(params)
    unsharded_params = jax.device_get(params)
    unsharded_grads = jax.device_get(grads)
    optax_state = optax_transform.init(unsharded_params)

    local_updates, _ = local_transform.update(grads, local_state, params)
    optax_updates, _ = optax_transform.update(unsharded_grads, optax_state, unsharded_params)

    self.assertEqual(local_updates["w"].shape, (4, 8, 16))
    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, sharding)

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_3d_unsharded_batch_with_sharded_matrix_axes_without_all_to_all(self, axis_type):
    """Tests 3D tensor where batch axis is unsharded and matrix axes are sharded, without all-to-all."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "x", "y"))

    key = jax.random.key(42)
    key_w, key_g = jax.random.split(key)
    w = jax.device_put(jax.random.normal(key_w, (4, 8, 16)), sharding)
    g = jax.device_put(jax.random.normal(key_g, (4, 8, 16)), sharding)

    params = {"w": w}
    grads = {"w": g}

    dim_num = _muon.ShardedMuonDimensionNumbers(reduction_axis=1, output_axis=2, sharding=sharding)
    optax_dim_num = optax_muon.MuonDimensionNumbers(reduction_axis=1, output_axis=2)

    local_transform = _muon.scale_by_muon(
        weight_dimension_numbers={"w": dim_num},
        use_all_to_all=False,
    )
    optax_transform = optax_muon.scale_by_muon(weight_dimension_numbers={"w": optax_dim_num})

    local_state = local_transform.init(params)
    unsharded_params = jax.device_get(params)
    unsharded_grads = jax.device_get(grads)
    optax_state = optax_transform.init(unsharded_params)

    local_updates, _ = local_transform.update(grads, local_state, params)
    optax_updates, _ = optax_transform.update(unsharded_grads, optax_state, unsharded_params)

    self.assertEqual(local_updates["w"].shape, (4, 8, 16))
    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, sharding)

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_3d_batch_axis(self, axis_type):
    """Tests 3D tensor (8, 16, 32) where batch axis 0 is sharded across mesh ('x', 'y') and matrix axes are unsharded."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("x", "y"), None, None))

    key = jax.random.key(42)
    key_w, key_g = jax.random.split(key)
    w = jax.device_put(jax.random.normal(key_w, (8, 16, 32)), sharding)
    g = jax.device_put(jax.random.normal(key_g, (8, 16, 32)), sharding)

    params = {"w": w}
    grads = {"w": g}

    dim_num = _muon.ShardedMuonDimensionNumbers(reduction_axis=1, output_axis=2, sharding=sharding)
    optax_dim_num = optax_muon.MuonDimensionNumbers(reduction_axis=1, output_axis=2)

    local_transform = _muon.scale_by_muon(
        weight_dimension_numbers={"w": dim_num},
    )
    optax_transform = optax_muon.scale_by_muon(weight_dimension_numbers={"w": optax_dim_num})

    local_state = local_transform.init(params)
    optax_state = optax_transform.init(params)

    local_updates, _ = local_transform.update(grads, local_state, params)
    optax_updates, _ = optax_transform.update(grads, optax_state, params)

    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, optax_updates["w"].sharding)
    else:
      self.assertEqual(local_updates["w"].shape, w.shape)
      self.assertFalse(jnp.isnan(local_updates["w"]).any())

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_4d_mixed_batch_axes(self, axis_type):
    """Tests 4D tensor (2, 4, 8, 16) with mixed batch axes: axis 0 sharded ('x'), axis 1 unsharded (None),
    axis 2 sharded ('y').
    """
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", None, "y", None))

    key = jax.random.key(42)
    key_w, key_g = jax.random.split(key)
    w = jax.device_put(jax.random.normal(key_w, (2, 4, 8, 16)), sharding)
    g = jax.device_put(jax.random.normal(key_g, (2, 4, 8, 16)), sharding)

    params = {"w": w}
    grads = {"w": g}

    dim_num = _muon.ShardedMuonDimensionNumbers(reduction_axis=2, output_axis=3, sharding=sharding)
    optax_dim_num = optax_muon.MuonDimensionNumbers(reduction_axis=2, output_axis=3)

    local_transform = _muon.scale_by_muon(
        weight_dimension_numbers={"w": dim_num},
    )
    optax_transform = optax_muon.scale_by_muon(weight_dimension_numbers={"w": optax_dim_num})

    local_state = local_transform.init(params)
    unsharded_params = jax.device_get(params)
    unsharded_grads = jax.device_get(grads)
    optax_state = optax_transform.init(unsharded_params)

    local_updates, _ = local_transform.update(grads, local_state, params)
    optax_updates, _ = optax_transform.update(unsharded_grads, optax_state, unsharded_params)

    self.assertEqual(local_updates["w"].shape, (2, 4, 8, 16))
    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, sharding)

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_4d_all_sharded_batch_axes(self, axis_type):
    """Tests 4D tensor (2, 4, 16, 32) where both batch axes (0, 1) are sharded across mesh ('x', 'y')."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", "y", None, None))

    key = jax.random.key(42)
    key_w, key_g = jax.random.split(key)
    w = jax.device_put(jax.random.normal(key_w, (2, 4, 16, 32)), sharding)
    g = jax.device_put(jax.random.normal(key_g, (2, 4, 16, 32)), sharding)

    params = {"w": w}
    grads = {"w": g}

    dim_num = _muon.ShardedMuonDimensionNumbers(reduction_axis=2, output_axis=3, sharding=sharding)
    optax_dim_num = optax_muon.MuonDimensionNumbers(reduction_axis=2, output_axis=3)

    local_transform = _muon.scale_by_muon(
        weight_dimension_numbers={"w": dim_num},
    )
    optax_transform = optax_muon.scale_by_muon(weight_dimension_numbers={"w": optax_dim_num})

    local_state = local_transform.init(params)
    optax_state = optax_transform.init(params)

    local_updates, _ = local_transform.update(grads, local_state, params)
    optax_updates, _ = optax_transform.update(grads, optax_state, params)

    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, optax_updates["w"].sharding)
    else:
      self.assertEqual(local_updates["w"].shape, w.shape)
      self.assertFalse(jnp.isnan(local_updates["w"]).any())

  def test_mixed_mesh_axis_types_raises_error(self):
    """Tests that a mesh with mixed (Explicit and Auto) axis types raises a ValueError."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", "y"))
    w = jax.device_put(jax.random.normal(jax.random.key(0), (8, 16)), sharding)
    params = {"w": w}

    transform = _muon.scale_by_muon(
        weight_dimension_numbers={"w": _muon.ShardedMuonDimensionNumbers(sharding=sharding)},
    )
    state = transform.init(params)
    with self.assertRaisesRegex(ValueError, "Mixed mesh axis types"):
      transform.update(params, state, params)

  @parameterized.named_parameters(
      (
          "2d_unshards_matrix",
          (8, 16),
          jax.sharding.PartitionSpec("x", "y"),
          True,
          jax.sharding.PartitionSpec(None, None, None),
      ),
      (
          "3d_local_batch_1_replicates_matrix",
          (2, 8, 16),
          jax.sharding.PartitionSpec("x", "y", None),
          True,
          jax.sharding.PartitionSpec(("x",), None, None),
      ),
      (
          "3d_unsharded_batch_all_to_all",
          (8, 8, 16),
          jax.sharding.PartitionSpec(None, "x", "y"),
          True,
          jax.sharding.PartitionSpec(("x", "y"), None, None),
      ),
      (
          "3d_sharded_batch_padded_all_to_all",
          (6, 8, 16),
          jax.sharding.PartitionSpec("x", "y", None),
          True,
          jax.sharding.PartitionSpec(("x", "y"), None, None),
      ),
      (
          "3d_disabled_all_to_all_transposed",
          (4, 16, 8),
          jax.sharding.PartitionSpec("x", "y", None),
          False,
          jax.sharding.PartitionSpec("x", None, "y"),
      ),
      (
          "3d_short_spec_canonical",
          (4, 8, 16),
          jax.sharding.PartitionSpec("x", "y"),
          True,
          jax.sharding.PartitionSpec(("x", "y"), None, None),
      ),
  )
  def test_get_reshape_fns_flat_sharding(self, shape, spec, use_all_to_all, expected_flat_spec):
    """Tests flat_sharding.spec and round-trip reconstruction across sharding modes."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    sharding = jax.sharding.NamedSharding(mesh, spec)
    x = jax.device_put(jax.random.normal(jax.random.key(0), shape), sharding)

    reshape_fn, unreshape_fn, flat_sharding = reshape_utils.get_reshape_fns(
        x,
        reduction_axes=(-2,),
        output_axes=(-1,),
        sharding=sharding,
        use_all_to_all=use_all_to_all,
    )
    x_flat = reshape_fn(x)
    self.assertEqual(flat_sharding.spec, expected_flat_spec)
    self.assertEqual(x_flat.sharding.spec, expected_flat_spec)
    x_restored = unreshape_fn(x_flat)
    self.assertTrue(x_restored.sharding.is_equivalent_to(sharding, ndim=len(shape)))
    chex.assert_trees_all_close(x_restored, x)

  def test_is_explicit_axes(self):
    """Tests is_explicit_axes validation and classification."""
    devices = jax.devices("cpu")
    self.assertFalse(reshape_utils.is_explicit_axes(None))

    mesh_explicit = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(
            jax.sharding.AxisType.Explicit,
            jax.sharding.AxisType.Explicit,
        ),
    )
    sharding_explicit = jax.sharding.NamedSharding(mesh_explicit, jax.sharding.PartitionSpec("x", "y"))
    self.assertTrue(reshape_utils.is_explicit_axes(sharding_explicit))

    mesh_auto = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    sharding_auto = jax.sharding.NamedSharding(mesh_auto, jax.sharding.PartitionSpec("x", "y"))
    self.assertFalse(reshape_utils.is_explicit_axes(sharding_auto))

    mesh_mixed = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(
            jax.sharding.AxisType.Explicit,
            jax.sharding.AxisType.Auto,
        ),
    )
    sharding_mixed = jax.sharding.NamedSharding(mesh_mixed, jax.sharding.PartitionSpec("x", "y"))
    with self.assertRaisesRegex(ValueError, "Mixed mesh axis types"):
      reshape_utils.is_explicit_axes(sharding_mixed)

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_batch_and_matrix_axes_with_padding_matches_optax_contrib(self, axis_type):
    """Tests sharded batch with local padding matches optax.contrib."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(2, 4),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", "y", None))
    w = jax.device_put(jax.random.normal(jax.random.key(11), (6, 8, 16)), sharding)
    params = {"w": w}
    local_opt = _muon.scale_by_muon(
        weight_dimension_numbers={"w": _muon.ShardedMuonDimensionNumbers(1, 2, sharding=sharding)}
    )
    optax_opt = optax_muon.scale_by_muon(weight_dimension_numbers={"w": optax_muon.MuonDimensionNumbers(1, 2)})
    local_updates, _ = jax.jit(local_opt.update)(params, local_opt.init(params), params)
    unsharded_params = jax.device_get(params)
    optax_updates, _ = optax_opt.update(unsharded_params, optax_opt.init(unsharded_params), unsharded_params)
    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, sharding)

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_pack_compatible_tensors(self, axis_type):
    """Tests reshape_utils.pack_compatible_tensors grouping, filtering, and round-trips."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(4, 2),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding_2d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", "y"))
    sharding_2d_t = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("y", "x"))
    sharding_3d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "x", "y"))
    sharding_4d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", None, "y", None))
    sharding_short = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", "y"))
    sharding_batch_only = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", None, None))
    keys = jax.random.split(jax.random.key(23), 11)

    items = [
        # Unsharded-batch padded group -> combined into (7, 8, 16)
        (jax.device_put(jax.random.normal(keys[0], (8, 16)), sharding_2d), (0,), (1,), sharding_2d),
        (jax.device_put(jax.random.normal(keys[1], (16, 8)), sharding_2d_t), (0,), (1,), sharding_2d_t),
        (jax.device_put(jax.random.normal(keys[2], (5, 8, 16)), sharding_3d), (1,), (2,), sharding_3d),
        # Sharded-batch padded group -> combined into (32, 8, 16)
        (jax.device_put(jax.random.normal(keys[3], (4, 3, 8, 16)), sharding_4d), (2,), (3,), sharding_4d),
        (jax.device_put(jax.random.normal(keys[4], (4, 5, 8, 16)), sharding_4d), (2,), (3,), sharding_4d),
        # Short PartitionSpec sharded-batch group (P("x", "y") on 3D) -> combined into (32, 8, 16)
        (jax.device_put(jax.random.normal(keys[5], (12, 8, 16)), sharding_short), (1,), (2,), sharding_short),
        (jax.device_put(jax.random.normal(keys[6], (20, 8, 16)), sharding_short), (1,), (2,), sharding_short),
        # Skipped: divisible local batch, batch-only sharded, unsharded, singleton different dtype
        (jax.device_put(jax.random.normal(keys[7], (4, 2, 8, 16)), sharding_4d), (2,), (3,), sharding_4d),
        (jax.device_put(jax.random.normal(keys[8], (4, 8, 16)), sharding_batch_only), (1,), (2,), sharding_batch_only),
        (jax.random.normal(keys[9], (8, 16)), (0,), (1,), None),
        (
            jax.device_put(jax.random.normal(keys[10], (8, 16), dtype=jnp.bfloat16), sharding_2d),
            (0,),
            (1,),
            sharding_2d,
        ),
    ]

    packed, unpack_fn = reshape_utils.pack_compatible_tensors(items)
    # 3 skipped + 1 singleton bf16 + 2 packed groups = 6 items; the 4D and short-spec 3D
    # sharded-batch leaves share normalized sharding_3d P("x", "y", None) -> (64, 8, 16).
    self.assertEqual(
        sorted(x.shape for x, _, _, _ in packed),
        [(4, 2, 8, 16), (4, 8, 16), (7, 8, 16), (8, 16), (8, 16), (64, 8, 16)],
    )
    unpacked = unpack_fn([x for x, _, _, _ in packed])
    for actual, (expected, _, _, sharding) in zip(unpacked, items):
      self.assertEqual(actual.dtype, expected.dtype)
      chex.assert_trees_all_close(actual, expected)
      if axis_type == jax.sharding.AxisType.Explicit and sharding is not None:
        self.assertTrue(actual.sharding.is_equivalent_to(sharding, ndim=expected.ndim))

    with self.assertRaisesRegex(ValueError, "Expected"):
      unpack_fn([])

    empty_packed, empty_unpack = reshape_utils.pack_compatible_tensors([])
    self.assertEqual(empty_packed, [])
    self.assertEqual(empty_unpack([]), [])

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_sharded_multi_leaf_grouping_matches_optax_contrib(self, axis_type):
    """Tests post-3D grouping (heterogeneous batch, transposed, square, singleton, sharded batch)."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(4, 2),
        axis_names=("x", "y"),
        axis_types=(axis_type, axis_type),
    )
    sharding_2d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", "y"))
    sharding_2d_t = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("y", "x"))
    sharding_3d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "x", "y"))
    sharding_4d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", None, "y", None))
    keys = jax.random.split(jax.random.key(21), 9)
    params = {
        "w_2d": jax.device_put(jax.random.normal(keys[0], (8, 16)), sharding_2d),
        "w_2d_t": jax.device_put(jax.random.normal(keys[1], (16, 8)), sharding_2d_t),
        "w_3d": jax.device_put(jax.random.normal(keys[2], (5, 8, 16)), sharding_3d),
        "sq_2d": jax.device_put(jax.random.normal(keys[3], (8, 8)), sharding_2d),
        "sq_3d": jax.device_put(jax.random.normal(keys[4], (3, 8, 8)), sharding_3d),
        "b0": jax.device_put(jax.random.normal(keys[5], (4, 3, 8, 16)), sharding_4d),
        "b1": jax.device_put(jax.random.normal(keys[6], (4, 5, 8, 16)), sharding_4d),
        "div": jax.device_put(jax.random.normal(keys[7], (4, 2, 8, 16)), sharding_4d),
        "singleton": jax.device_put(jax.random.normal(keys[8], (8, 32)), sharding_2d),
    }
    local_dim_nums = {
        "w_2d": _muon.ShardedMuonDimensionNumbers(0, 1, sharding=sharding_2d),
        "w_2d_t": _muon.ShardedMuonDimensionNumbers(0, 1, sharding=sharding_2d_t),
        "w_3d": _muon.ShardedMuonDimensionNumbers(1, 2, sharding=sharding_3d),
        "sq_2d": _muon.ShardedMuonDimensionNumbers(0, 1, sharding=sharding_2d),
        "sq_3d": _muon.ShardedMuonDimensionNumbers(1, 2, sharding=sharding_3d),
        "b0": _muon.ShardedMuonDimensionNumbers(2, 3, sharding=sharding_4d),
        "b1": _muon.ShardedMuonDimensionNumbers(2, 3, sharding=sharding_4d),
        "div": _muon.ShardedMuonDimensionNumbers(2, 3, sharding=sharding_4d),
        "singleton": _muon.ShardedMuonDimensionNumbers(0, 1, sharding=sharding_2d),
    }
    optax_dim_nums = {
        "w_2d": optax_muon.MuonDimensionNumbers(0, 1),
        "w_2d_t": optax_muon.MuonDimensionNumbers(0, 1),
        "w_3d": optax_muon.MuonDimensionNumbers(1, 2),
        "sq_2d": optax_muon.MuonDimensionNumbers(0, 1),
        "sq_3d": optax_muon.MuonDimensionNumbers(1, 2),
        "b0": optax_muon.MuonDimensionNumbers(2, 3),
        "b1": optax_muon.MuonDimensionNumbers(2, 3),
        "div": optax_muon.MuonDimensionNumbers(2, 3),
        "singleton": optax_muon.MuonDimensionNumbers(0, 1),
    }
    local_opt = _muon.scale_by_muon(weight_dimension_numbers=local_dim_nums)
    optax_opt = optax_muon.scale_by_muon(weight_dimension_numbers=optax_dim_nums)
    local_updates, _ = jax.jit(local_opt.update)(params, local_opt.init(params), params)
    unsharded_params = jax.device_get(params)
    optax_updates, _ = optax_opt.update(unsharded_params, optax_opt.init(unsharded_params), unsharded_params)
    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      for name, param in params.items():
        self.assertEqual(local_updates[name].sharding, param.sharding)

    # Also verify MaskedNode preservation (both with and without all-to-all) through scale_by_muon.
    masked_params = {**params, "masked": optax.MaskedNode()}
    masked_dim_nums = {**local_dim_nums, "masked": optax.MaskedNode()}
    for use_all_to_all in (True, False):
      masked_opt = _muon.scale_by_muon(weight_dimension_numbers=masked_dim_nums, use_all_to_all=use_all_to_all)
      masked_updates, _ = jax.jit(masked_opt.update)(masked_params, masked_opt.init(masked_params), masked_params)
      self.assertIsInstance(masked_updates["masked"], optax.MaskedNode)
      for name in params:
        chex.assert_trees_all_close(masked_updates[name], optax_updates[name], rtol=1e-5, atol=1e-5)

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_minimal_matrix_axes_selection(self, axis_type):
    """Tests minimal matrix_mesh selection (exact, padded subset, full, batch_mesh, size-1)."""
    devices = jax.devices("cpu")
    mesh_4x2 = jax.sharding.Mesh(
        np.array(devices).reshape(4, 2),
        axis_names=("fsdp", "expert"),
        axis_types=(axis_type, axis_type),
    )
    sharding_compound = jax.sharding.NamedSharding(mesh_4x2, jax.sharding.PartitionSpec(None, ("fsdp", "expert"), None))
    cases = [
        # Exact suffix fit: B=2 -> ("expert",), no padding.
        (mesh_4x2, sharding_compound, (2, 8, 16), jax.sharding.PartitionSpec(("expert",), None, None), (2, 8, 16)),
        # Padded proper subset: B=3 -> ("fsdp",), padded to 4 instead of 8.
        # Non-suffix prefix is intentional: smaller M_S (4 < 8) takes priority over suffix preference.
        (mesh_4x2, sharding_compound, (3, 8, 16), jax.sharding.PartitionSpec(("fsdp",), None, None), (4, 8, 16)),
        # Full set needed: B=5 -> ("fsdp", "expert"), padded to 8.
        (
            mesh_4x2,
            sharding_compound,
            (5, 8, 16),
            jax.sharding.PartitionSpec(("fsdp", "expert"), None, None),
            (8, 8, 16),
        ),
    ]
    # Non-empty batch_mesh preserved ahead of selected matrix subset.
    mesh_2x2x2 = jax.sharding.Mesh(
        np.array(devices).reshape((2, 2, 2)),
        axis_names=("ep", "fsdp", "tp"),
        axis_types=(axis_type, axis_type, axis_type),
    )
    cases.append(
        (
            mesh_2x2x2,
            jax.sharding.NamedSharding(mesh_2x2x2, jax.sharding.PartitionSpec("ep", "fsdp", "tp")),
            (4, 8, 16),
            jax.sharding.PartitionSpec(("ep", "fsdp"), None, None),
            (4, 8, 16),
        )
    )
    # Size-1 mesh axes filtered out of selected matrix axes.
    mesh_4x1x2 = jax.sharding.Mesh(
        np.array(devices).reshape((4, 1, 2)),
        axis_names=("fsdp", "empty", "expert"),
        axis_types=(axis_type, axis_type, axis_type),
    )
    cases.append(
        (
            mesh_4x1x2,
            jax.sharding.NamedSharding(mesh_4x1x2, jax.sharding.PartitionSpec(None, ("fsdp", "empty"), "expert")),
            (8, 8, 16),
            jax.sharding.PartitionSpec(("fsdp", "expert"), None, None),
            (8, 8, 16),
        )
    )

    for i, (_, sharding, shape, expected_spec, expected_flat_shape) in enumerate(cases):
      x = jax.device_put(jax.random.normal(jax.random.key(31 + i), shape), sharding)
      reshape_fn, unreshape_fn, flat_sharding = reshape_utils.get_reshape_fns(
          x, reduction_axes=(1,), output_axes=(2,), sharding=sharding
      )
      self.assertEqual(flat_sharding.spec, expected_spec)
      x_flat = jax.jit(reshape_fn)(x)
      self.assertEqual(x_flat.shape, expected_flat_shape)
      if axis_type == jax.sharding.AxisType.Explicit:
        self.assertEqual(x_flat.sharding.spec, expected_spec)
      x_restored = jax.jit(unreshape_fn)(x_flat)
      if axis_type == jax.sharding.AxisType.Explicit:
        self.assertTrue(x_restored.sharding.is_equivalent_to(sharding, ndim=3))
      chex.assert_trees_all_close(x_restored, x, rtol=1e-5, atol=1e-5)

    # End-to-end scale_by_muon parity on padded proper-subset selection (B=3 -> ("fsdp",)).
    w_pad = jax.device_put(jax.random.normal(jax.random.key(41), (3, 8, 16)), sharding_compound)
    local_opt = _muon.scale_by_muon(
        weight_dimension_numbers={"w": _muon.ShardedMuonDimensionNumbers(1, 2, sharding=sharding_compound)}
    )
    optax_opt = optax_muon.scale_by_muon(weight_dimension_numbers={"w": optax_muon.MuonDimensionNumbers(1, 2)})
    local_updates, _ = jax.jit(local_opt.update)({"w": w_pad}, local_opt.init({"w": w_pad}), {"w": w_pad})
    unsharded = {"w": jax.device_get(w_pad)}
    optax_updates, _ = optax_opt.update(unsharded, optax_opt.init(unsharded), unsharded)
    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["w"].sharding, sharding_compound)

  @parameterized.named_parameters(
      (
          "compound_equal_size_prefers_suffix",
          (4, 4),
          ("a", "b"),
          jax.sharding.PartitionSpec(None, ("a", "b"), None),
          (4, 8, 16),
          jax.sharding.PartitionSpec(("b",), None, None),
      ),
      (
          "compound_suffix_beats_shorter_prefix",
          (4, 2, 2),
          ("a", "b", "c"),
          jax.sharding.PartitionSpec(None, ("a", "b", "c"), None),
          (4, 8, 16),
          jax.sharding.PartitionSpec(("b", "c"), None, None),
      ),
      (
          "split_dims_prefers_fewer_axes",
          (2, 2, 4),
          ("a", "b", "c"),
          jax.sharding.PartitionSpec(None, ("a", "b"), "c"),
          (4, 8, 16),
          jax.sharding.PartitionSpec(("c",), None, None),
      ),
      (
          "local_batch_one_replicates",
          (4, 2),
          ("fsdp", "expert"),
          jax.sharding.PartitionSpec(None, ("fsdp", "expert"), None),
          (1, 8, 16),
          jax.sharding.PartitionSpec(None, None, None),
      ),
      (
          "batch_exceeds_total_uses_all_axes",
          (4, 2),
          ("fsdp", "expert"),
          jax.sharding.PartitionSpec(None, ("fsdp", "expert"), None),
          (9, 8, 16),
          jax.sharding.PartitionSpec(("fsdp", "expert"), None, None),
      ),
  )
  def test_minimal_matrix_axes_tie_breaking_and_bounds(self, mesh_shape, axis_names, spec, tensor_shape, expected_spec):
    """Tests suffix preference, len(S) tie-breaking, B=1 replication, and B > M_total fast path."""
    mesh = jax.sharding.AbstractMesh(mesh_shape, axis_names)
    sharding = jax.sharding.NamedSharding(mesh, spec)
    x_struct = jax.ShapeDtypeStruct(tensor_shape, jnp.float32)
    _, _, flat_sharding = reshape_utils.get_reshape_fns(
        x_struct, reduction_axes=(1,), output_axes=(2,), sharding=sharding
    )
    self.assertEqual(flat_sharding.spec, expected_spec)

  @parameterized.parameters(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto)
  def test_per_head_qkv_scanned_scale_by_muon_matches_optax_contrib(self, axis_type):
    """Per-head QKV on a scanned 4D tensor with sharded heads matches optax.contrib."""
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape((2, 2, 2)),
        axis_names=("layers", "fsdp", "tensor"),
        axis_types=(axis_type, axis_type, axis_type),
    )
    # Scanned QKV [layers=2, embed=8, heads=4, head_dim=16] with per-head reduction=(1,), output=(-1,).
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("layers", "fsdp", "tensor", None))
    w = jax.device_put(jax.random.normal(jax.random.key(51), (2, 8, 4, 16)), sharding)

    local_opt = _muon.scale_by_muon(
        weight_dimension_numbers={"qkv": _muon.ShardedMuonDimensionNumbers((1,), (-1,), sharding=sharding)}
    )
    optax_opt = optax_muon.scale_by_muon(weight_dimension_numbers={"qkv": optax_muon.MuonDimensionNumbers((1,), (-1,))})

    local_updates, _ = jax.jit(local_opt.update)({"qkv": w}, local_opt.init({"qkv": w}), {"qkv": w})
    unsharded = {"qkv": jax.device_get(w)}
    optax_updates, _ = optax_opt.update(unsharded, optax_opt.init(unsharded), unsharded)
    chex.assert_trees_all_close(local_updates, optax_updates, rtol=1e-5, atol=1e-5)
    if axis_type == jax.sharding.AxisType.Explicit:
      self.assertEqual(local_updates["qkv"].sharding, sharding)


if __name__ == "__main__":
  suite = unittest.defaultTestLoader.loadTestsFromTestCase(MuonShardingTest)
  runner = unittest.TextTestRunner(verbosity=2)
  res = runner.run(suite)
  if not res.wasSuccessful():
    sys.exit(1)
  print("MUON_SHARDING_TESTS_PASSED")
