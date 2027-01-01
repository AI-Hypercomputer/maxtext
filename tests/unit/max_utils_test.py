# Copyright 2023–2025 Google LLC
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

"""Tests for the common Max Utils"""
import os
import sys
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from flax import linen as nn
from flax import nnx
import jax
from jax import numpy as jnp
from jax import random
from maxtext.common.common_types import ReorderStrategy
from maxtext.configs import pyconfig
from maxtext.utils import max_utils
from maxtext.utils.train_utils import setup_train_loop
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
import pytest


class MaxUtilsSummaryStats(unittest.TestCase):
  """Tests for the summary stats functions in max_utils.py"""

  def test_l2norm_pytree(self):
    x = {"a": jax.numpy.array([0, 2, 0]), "b": jax.numpy.array([0, 3, 6])}
    pytree_l2_norm = max_utils.l2norm_pytree(x)
    self.assertTrue(jax.numpy.allclose(pytree_l2_norm, 7, rtol=1e-05, atol=1e-08, equal_nan=False))


class MaxUtilsPytree(unittest.TestCase):
  """Tests initialization of training and decode states in max_utils.py"""

  def setUp(self):
    self.model = nn.Dense(features=5)
    self.key1, self.key2 = random.split(random.key(0))
    self.input = random.normal(self.key1, (10,))  # Dummy input data
    self.params = self.model.init(self.key2, self.input)

  def test_calculate_num_params_from_pytree(self):
    example_tree = [
        [1, "a", object()],
        (1, (2, 3), ()),
        [1, {"k1": 2, "k2": (3, 4)}, 5],
        {"a": 2, "b": (2, 3)},
        jnp.array([1, 2, 3]),
    ]
    self.assertEqual(max_utils.calculate_num_params_from_pytree(example_tree), 17)
    # Model params
    self.assertEqual(max_utils.calculate_num_params_from_pytree(self.params), 55)


class MaxUtilsT5XCrossEntropy(unittest.TestCase):
  """Tests for the cross entropy functions in max_utils.py"""

  def test_t5x_cross_entropy(self):
    # Generate random targets and logits
    key = jax.random.PRNGKey(0)
    targets = jax.random.randint(key, shape=(48, 2048), dtype=jax.numpy.int32, minval=1, maxval=10)
    logits = jax.random.uniform(key, shape=(48, 2048, 4096), dtype=jax.numpy.float32)

    # Calculate xent from optax implementation
    optax_xent = optax.softmax_cross_entropy_with_integer_labels(logits, targets)

    # Calculate xent from custom T5X implementation
    one_hot_targets = jax.nn.one_hot(targets, 4096)
    t5x_xent, _ = max_utils.cross_entropy_with_logits(logits, one_hot_targets, 0.0)
    t5x_xent = nn.with_logical_constraint(t5x_xent, ("activation_batch", "activation_length"))

    # Compare results
    self.assertTrue(jax.numpy.allclose(optax_xent, t5x_xent, rtol=1e-05, atol=1e-08, equal_nan=False))

  def test_cross_entropy_with_z_loss(self):
    """Tests the exact mathematical output of the z-loss penalty."""
    # Shape [2, 3] to test across multiple dimensions
    logits = jnp.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [1.0, 1.0, 1.0]]])
    # Target indices: [2, 1], [0, 2]
    targets = jnp.array([[2, 1], [0, 2]])
    one_hot_targets = jax.nn.one_hot(targets, 3)

    z_loss_multiplier = 1e-4

    # 1. Run without z-loss
    total_loss_no_z, _ = max_utils.cross_entropy_with_logits(logits, one_hot_targets, z_loss=0.0)

    # 2. Run with z-loss
    total_loss_with_z, z_loss_only = max_utils.cross_entropy_with_logits(
        logits, one_hot_targets, z_loss=z_loss_multiplier
    )

    # 3. Calculate expected z-loss manually
    # Expected log_z = log(sum(exp(logits), axis=-1))
    expected_log_z = jax.scipy.special.logsumexp(logits, axis=-1)
    expected_z_loss = z_loss_multiplier * jnp.square(expected_log_z)

    # Compare isolated z_loss component
    self.assertTrue(jnp.allclose(z_loss_only, expected_z_loss, rtol=1e-5, atol=1e-8))

    # Compare total loss aggregation
    self.assertTrue(jnp.allclose(total_loss_with_z, total_loss_no_z + z_loss_only, rtol=1e-5, atol=1e-8))

  def test_cross_entropy_gradient(self):
    """The custom gradient matches optax's and keeps the logits' dtype."""
    logits = random.normal(random.PRNGKey(0), (2, 3, 50))
    targets = random.randint(random.PRNGKey(1), (2, 3), 0, 50)
    one_hot_targets = jax.nn.one_hot(targets, 50)

    def loss(logits):
      return jnp.sum(max_utils.cross_entropy_with_logits(logits, one_hot_targets, 0.0)[0])

    expected = jax.grad(lambda l: jnp.sum(optax.softmax_cross_entropy_with_integer_labels(l, targets)))(logits)
    np.testing.assert_allclose(jax.grad(loss)(logits), expected, rtol=1e-5, atol=1e-7)
    self.assertEqual(jax.grad(loss)(logits.astype(jnp.bfloat16)).dtype, jnp.bfloat16)


class MaxUtilsCrossEntropyResidualDtype(unittest.TestCase):
  """`cross_entropy_with_logits(..., residual_dtype=bf16)` (`ce_bf16_logits_residual`) vs the default residual."""

  def _inputs(self, smoothing):
    k1, k2, k3 = random.split(random.PRNGKey(0), 3)
    # bf16 logits as the decoder produces them; the loss sees their fp32 cast (cast_logits_to_fp32=True).
    logits_bf16 = (4.0 * random.normal(k1, (2, 8, 1000))).astype(jnp.bfloat16)
    targets = jax.nn.one_hot(random.randint(k2, (2, 8), 0, 1000), 1000)
    if smoothing:
      targets = (1.0 - smoothing) * targets + smoothing / 1000
    weights = random.uniform(k3, (2, 8))
    return logits_bf16, targets, weights

  def _loss_and_grad_fn(self, residual_dtype, targets, weights, z_loss):
    def loss(x):
      xent, total_z_loss = max_utils.cross_entropy_with_logits(
          x.astype(jnp.float32), targets, z_loss=z_loss, residual_dtype=residual_dtype
      )
      return jnp.sum(xent * weights), (xent, total_z_loss)

    return jax.jit(jax.value_and_grad(loss, has_aux=True))

  def test_loss_and_grad_bitwise_equal(self):
    for z_loss in (0.0, 1e-4):
      for smoothing in (0.0, 0.1):
        with self.subTest(z_loss=z_loss, smoothing=smoothing):
          logits_bf16, targets, weights = self._inputs(smoothing)
          (ref, (ref_xent, ref_z)), ref_grad = self._loss_and_grad_fn(None, targets, weights, z_loss)(logits_bf16)
          (out, (xent, z)), grad = self._loss_and_grad_fn(jnp.bfloat16, targets, weights, z_loss)(logits_bf16)
          self.assertEqual(grad.dtype, jnp.bfloat16)
          np.testing.assert_array_equal(out, ref)
          np.testing.assert_array_equal(xent, ref_xent)
          np.testing.assert_array_equal(z, ref_z)
          np.testing.assert_array_equal(grad, ref_grad)

  def test_rejects_non_fp32_logits(self):
    logits_bf16, targets, _ = self._inputs(0.0)
    with self.assertRaisesRegex(ValueError, "expects float32 logits"):
      jax.grad(lambda x: jnp.sum(max_utils.cross_entropy_with_logits(x, targets, 0.0, residual_dtype=jnp.bfloat16)[0]))(
          logits_bf16
      )

  def test_config_rejects_inexact_or_ignored_combinations(self):
    for overrides in ({"cast_logits_to_fp32": False}, {"logits_dot_in_fp32": True}, {"num_vocab_tiling": 2}):
      with self.subTest(**overrides), self.assertRaisesRegex(ValueError, "ce_bf16_logits_residual=True requires"):
        pyconfig.initialize(
            [sys.argv[0], get_test_config_path()],
            run_name="ce_bf16_logits_residual_test",
            enable_checkpointing=False,
            ce_bf16_logits_residual=True,
            **overrides,
        )


class MaxUtilsTieCotangents(unittest.TestCase):
  """Tests for tie_cotangents in max_utils.py"""

  def test_tie_cotangents_matches_untied(self):
    """Tying the cotangents changes neither the values nor the gradients, and adds the barrier."""
    x = random.normal(random.PRNGKey(0), (4, 8))
    w = {"kernel": random.normal(random.PRNGKey(1), (8, 16))}

    def loss(x, w, tie):
      if tie:
        x, w = max_utils.tie_cotangents(x, w)
      return jnp.sum(jnp.tanh(x @ w["kernel"]) ** 2)

    tied_x, tied_w = max_utils.tie_cotangents(x, w)
    np.testing.assert_array_equal(tied_x, x)
    np.testing.assert_array_equal(tied_w["kernel"], w["kernel"])
    np.testing.assert_array_equal(max_utils.tie_cotangents(x), x)
    tied_grads = jax.grad(loss, argnums=(0, 1))(x, w, True)
    untied_grads = jax.grad(loss, argnums=(0, 1))(x, w, False)
    jax.tree.map(np.testing.assert_array_equal, tied_grads, untied_grads)
    tied_grad_jaxpr = jax.make_jaxpr(jax.grad(lambda x, w: loss(x, w, True), argnums=(0, 1)))(x, w)
    self.assertIn("optimization_barrier", str(tied_grad_jaxpr))


class MaxUtilsCustomMesh(unittest.TestCase):
  """Tests for the is_valid_custom_mesh function in max_utils.py"""

  def test_empty_value(self):
    self.assertFalse(max_utils.is_valid_custom_mesh([1, 1, 1, 1, 1, 64, 4, 1], ""))

  def test_valid_64x4(self):
    self.assertTrue(max_utils.is_valid_custom_mesh([1, 1, 1, 1, 1, 64, 4, 1], "hybrid_ring_64x4"))

  def test_valid_32x8(self):
    self.assertTrue(max_utils.is_valid_custom_mesh([1, 1, 32, 1, 1, 8, 1, 1], "hybrid_ring_32x8"))

  def test_invalid_64x4(self):
    with self.assertRaises(ValueError):
      max_utils.is_valid_custom_mesh([1, 1, 1, 1, 1, 16, 16, 1], "hybrid_ring_64x4")

  def test_invalid_strategy(self):
    with self.assertRaises(ValueError):
      max_utils.is_valid_custom_mesh([1, 1, 1, 1, 1, 16, 16, 1], "invalid_strategy")

  def test_valid_single_tc_snake_y_xz(self):
    self.assertTrue(max_utils.is_valid_custom_mesh([1, 1, 2, 1, 1, 1, 1, 8], max_utils.SINGLE_TC_SNAKE_Y_XZ))

  def test_invalid_single_tc_snake_y_xz(self):
    with self.assertRaisesRegex(ValueError, "exactly 2 non-unit axes"):
      max_utils.is_valid_custom_mesh([1, 2, 2, 1, 1, 1, 1, 4], max_utils.SINGLE_TC_SNAKE_Y_XZ)
    with self.assertRaisesRegex(ValueError, "outer==2"):
      max_utils.is_valid_custom_mesh([1, 1, 4, 1, 1, 1, 1, 8], max_utils.SINGLE_TC_SNAKE_Y_XZ)


class SingleTcSnakeMeshTest(unittest.TestCase):
  """Tests closed no-wrap 1-hop Hamiltonian `(Y, snake(X, Z))` custom mesh construction."""

  class _Fake3DDevice:

    def __init__(self, coords, *, slice_index=0, device_id=0, core_on_chip=0, device_kind="TPU"):
      self.coords = coords
      self.core_on_chip = core_on_chip
      self.slice_index = slice_index
      self.process_index = slice_index
      self.device_kind = device_kind
      self.id = device_id

  def _make_fake_3d_devices(self, dims, *, offset=(0, 0, 0), slice_index=0, id_offset=0):
    dx, dy, dz = dims
    ox, oy, oz = offset
    return [
        self._Fake3DDevice(
            coords=(ox + x, oy + y, oz + z),
            slice_index=slice_index,
            device_id=id_offset + (x * dy + y) * dz + z,
        )
        for x in range(dx)
        for y in range(dy)
        for z in range(dz)
    ]

  def _assert_raw_l1_one_per_slice(self, mesh_arr, *, expected_grid, num_slices=1):
    """Independently verifies raw no-wrap L1 distance == 1 on returned `mesh_arr` coordinates per slice."""
    dx, dy, dz = expected_grid
    slice_arrays = [mesh_arr[s] for s in range(num_slices)] if num_slices > 1 else [mesh_arr]
    for s, slice_arr in enumerate(slice_arrays):
      arr_2d = np.squeeze(slice_arr)
      self.assertEqual(arr_2d.shape, (dy, dx * dz))
      coords_set = {d.coords for d in arr_2d.ravel()}
      self.assertEqual(len(coords_set), dx * dy * dz)
      self.assertEqual({d.slice_index for d in arr_2d.ravel()}, {s})
      outer, inner = arr_2d.shape
      for i in range(outer):
        for j in range(inner):
          c = arr_2d[i, j].coords
          c_outer = arr_2d[(i + 1) % outer, j].coords
          c_inner = arr_2d[i, (j + 1) % inner].coords
          self.assertEqual(
              sum(abs(a - b) for a, b in zip(c, c_outer)),
              1,
              msg=f"slice={s} outer edge ({i},{j})->{((i + 1) % outer, j)}: {c} -> {c_outer}",
          )
          self.assertEqual(
              sum(abs(a - b) for a, b in zip(c, c_inner)),
              1,
              msg=f"slice={s} inner edge ({i},{j})->{(i, (j + 1) % inner)}: {c} -> {c_inner}",
          )

  def test_single_slice_closed_nowrap_1hop_rings(self):
    for dims, offset in (
        ((2, 2, 2), (0, 0, 0)),
        ((2, 2, 4), (0, 0, 0)),
        ((4, 2, 4), (0, 0, 0)),
        ((6, 2, 3), (2, 1, 4)),
    ):
      with self.subTest(dims=dims, offset=offset):
        dx, dy, dz = dims
        fake_devs = self._make_fake_3d_devices(dims, offset=offset)
        ici_shape = (1, 1, dy, 1, 1, 1, 1, dx * dz)
        mesh_arr, stats = max_utils.build_single_tc_snake_device_mesh(ici_shape, None, fake_devs)
        self.assertEqual(mesh_arr.shape, ici_shape)
        self.assertEqual(len({d.id for d in mesh_arr.ravel()}), dx * dy * dz)
        self.assertEqual(stats["grid"], dims)
        self.assertEqual(stats["ring_shape"], (dy, dx * dz))
        self.assertEqual(stats["outer_max_hops"], 1)
        self.assertEqual(stats["inner_max_hops"], 1)
        self.assertEqual(stats["outer_diag_jumps"], 0)
        self.assertEqual(stats["inner_diag_jumps"], 0)
        self._assert_raw_l1_one_per_slice(mesh_arr, expected_grid=dims, num_slices=1)
        via_custom = max_utils.create_custom_device_mesh(
            ici_shape, (1,) * len(ici_shape), fake_devs, max_utils.SINGLE_TC_SNAKE_Y_XZ
        )
        self.assertTrue(np.array_equal(via_custom, mesh_arr))

  def test_multi_slice_dcn_interleaving(self):
    s0 = self._make_fake_3d_devices((2, 2, 4), slice_index=0, id_offset=0)
    s1 = self._make_fake_3d_devices((2, 2, 4), slice_index=1, id_offset=16)
    ici_shape = (1, 1, 2, 1, 1, 1, 1, 8)
    dcn_shape = (2, 1, 1, 1, 1, 1, 1, 1)
    mesh_arr, stats = max_utils.build_single_tc_snake_device_mesh(ici_shape, dcn_shape, s0 + s1)
    self.assertEqual(mesh_arr.shape, (2, 1, 2, 1, 1, 1, 1, 8))
    self.assertEqual(len({d.id for d in mesh_arr.ravel()}), 32)
    self.assertEqual({d.slice_index for d in mesh_arr[0].ravel()}, {0})
    self.assertEqual({d.slice_index for d in mesh_arr[1].ravel()}, {1})
    self.assertEqual(stats["outer_max_hops"], 1)
    self.assertEqual(stats["inner_max_hops"], 1)
    self._assert_raw_l1_one_per_slice(mesh_arr, expected_grid=(2, 2, 4), num_slices=2)
    via_custom = max_utils.create_custom_device_mesh(ici_shape, dcn_shape, s0 + s1, max_utils.SINGLE_TC_SNAKE_Y_XZ)
    self.assertTrue(np.array_equal(via_custom, mesh_arr))

  def test_create_device_mesh_dispatch_and_incompatible_flags(self):
    """Covers `maxtext_utils.create_device_mesh` dispatch and upfront rejection of `use_lineage` / `mesh_ring_axis`."""
    from maxtext.utils import maxtext_utils  # pylint: disable=import-outside-toplevel

    mesh_axes = ["data", "stage", "fsdp", "fsdp_transpose", "sequence", "context", "tensor", "expert"]
    fake_single = self._make_fake_3d_devices((4, 2, 4), slice_index=0, id_offset=0)
    cfg_single = SimpleNamespace(
        num_slices=1,
        subslice_shape="",
        enable_single_controller=False,
        custom_mesh=max_utils.SINGLE_TC_SNAKE_Y_XZ,
        ici_parallelism=[1, 1, 2, 1, 1, 1, 1, 16],
        dcn_parallelism=[1, 1, 1, 1, 1, 1, 1, 1],
        mesh_axes=mesh_axes,
        allow_split_physical_axes=False,
        optimize_mesh_for_tpu_v6e=False,
        mesh_ring_axis="",
        use_lineage=False,
    )
    mesh_single = maxtext_utils.create_device_mesh(cfg_single, devices=fake_single)
    expected_single, _ = max_utils.build_single_tc_snake_device_mesh(cfg_single.ici_parallelism, None, fake_single)
    self.assertTrue(np.array_equal(mesh_single, expected_single))
    self._assert_raw_l1_one_per_slice(mesh_single, expected_grid=(4, 2, 4), num_slices=1)

    s0 = self._make_fake_3d_devices((2, 2, 4), slice_index=0, id_offset=0)
    s1 = self._make_fake_3d_devices((2, 2, 4), slice_index=1, id_offset=16)
    cfg_multi = SimpleNamespace(
        **{
            **vars(cfg_single),
            "num_slices": 2,
            "ici_parallelism": [1, 1, 2, 1, 1, 1, 1, 8],
            "dcn_parallelism": [2, 1, 1, 1, 1, 1, 1, 1],
        }
    )
    mesh_multi = maxtext_utils.create_device_mesh(cfg_multi, devices=s0 + s1)
    expected_multi, _ = max_utils.build_single_tc_snake_device_mesh(
        cfg_multi.ici_parallelism, cfg_multi.dcn_parallelism, s0 + s1
    )
    self.assertTrue(np.array_equal(mesh_multi, expected_multi))
    self._assert_raw_l1_one_per_slice(mesh_multi, expected_grid=(2, 2, 4), num_slices=2)

    cfg_lineage = SimpleNamespace(**{**vars(cfg_single), "use_lineage": True})
    with self.assertRaisesRegex(ValueError, "incompatible with use_lineage"):
      maxtext_utils.create_device_mesh(cfg_lineage, devices=fake_single)

    cfg_ring = SimpleNamespace(**{**vars(cfg_single), "mesh_ring_axis": "expert"})
    with self.assertRaisesRegex(ValueError, "incompatible with use_lineage or mesh_ring_axis"):
      maxtext_utils.create_device_mesh(cfg_ring, devices=fake_single)

    with self.assertRaisesRegex(ValueError, "incompatible with use_lineage"):
      pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "run_name=test_snake_lineage",
              "use_lineage=true",
              "custom_mesh=single_tc_snake_y_xz",
          ]
      )

  def test_validation_rejects_unsupported_grids_and_shapes(self):
    with self.assertRaisesRegex(ValueError, "even X>=2"):
      max_utils.build_single_tc_snake_device_mesh((1, 2, 9), None, self._make_fake_3d_devices((3, 2, 3)))
    with self.assertRaisesRegex(ValueError, r"Y==2"):
      max_utils.build_single_tc_snake_device_mesh((1, 4, 8), None, self._make_fake_3d_devices((2, 4, 4)))
    with self.assertRaisesRegex(ValueError, "exactly 2 non-unit"):
      max_utils.build_single_tc_snake_device_mesh((2, 2, 4), None, self._make_fake_3d_devices((2, 2, 4)))
    dup = self._make_fake_3d_devices((2, 2, 2))
    dup[-1] = self._Fake3DDevice(coords=(0, 0, 0), slice_index=0, device_id=99)
    with self.assertRaisesRegex(ValueError, "Duplicate 3D device coordinate"):
      max_utils.build_single_tc_snake_device_mesh((2, 4), None, dup)


class RingAxisDeviceMeshTest(unittest.TestCase):
  """Tests ring-axis device mesh creation."""

  class FakeDevice:

    def __init__(self, device_id, coords):
      self.id = device_id
      self.coords = coords

  AXES = ["data", "fsdp", "tensor", "expert"]
  SIZES = [1, 1, 8, 16]

  def _devices(self):
    return [self.FakeDevice(x * 16 + y, (x, y, 0)) for x in range(8) for y in range(16)]

  def _cyclic_hops(self, group):
    return [
        tuple(abs(a - b) for a, b in zip(first.coords, second.coords))
        for first, second in zip(group, list(group[1:]) + [group[0]])
    ]

  def test_ring_axis_groups_are_physical_cycles(self):
    devices = self._devices()
    mesh = max_utils.create_ring_axis_device_mesh(self.SIZES, self.AXES, devices, "tensor")
    self.assertEqual(mesh.shape, tuple(self.SIZES))
    self.assertEqual(sorted(d.id for d in mesh.flatten()), sorted(d.id for d in devices))
    for tensor_group in mesh.squeeze().T:
      hops = self._cyclic_hops(tensor_group)
      self.assertEqual(len(hops), 8)
      for hop in hops:
        self.assertEqual(sorted(hop), [0, 0, 1])

  def test_rejects_odd_ring_axis(self):
    with self.assertRaisesRegex(ValueError, "needs an even parallelism"):
      max_utils.create_ring_axis_device_mesh([1, 1, 8, 16], self.AXES, self._devices(), "data")

  def test_transposes_grid_when_needed_for_tiling(self):
    """Test that a 2x16 grid is transposed to 16x2 when ring=8."""
    devices = [self.FakeDevice(x * 16 + y, (x, y, 0)) for x in range(2) for y in range(16)]
    # A 2x16 physical grid can only be tiled by 4x2 blocks (for ring=8) if transposed.
    mesh = max_utils.create_ring_axis_device_mesh([1, 1, 8, 4], self.AXES, devices, "tensor")
    self.assertEqual(mesh.shape, (1, 1, 8, 4))
    self.assertEqual(sorted(d.id for d in mesh.flatten()), sorted(d.id for d in devices))

  def test_transposes_grid_to_align_with_logical_axes(self):
    """Test that a 4x32 grid is transposed to 32x4 so the other axes map to separate physical dimensions."""
    devices = [self.FakeDevice(x * 32 + y, (x, y, 0)) for x in range(4) for y in range(32)]
    # Untransposed, the 4x2 ring blocks form a 1x16 grid and fsdp=8, expert=2 would both run along y.
    # Transposed, the blocks form an 8x2 grid matching (fsdp, expert).
    mesh = max_utils.create_ring_axis_device_mesh([1, 8, 8, 2], self.AXES, devices, "tensor")
    self.assertEqual(mesh.shape, (1, 8, 8, 2))
    self.assertEqual(sorted(d.id for d in mesh.flatten()), sorted(d.id for d in devices))
    ring_starts = mesh[0, :, 0, :]
    fsdp_steps = {tuple(np.subtract(b.coords, a.coords)) for a, b in zip(ring_starts[:-1, 0], ring_starts[1:, 0])}
    expert_steps = {tuple(np.subtract(b.coords, a.coords)) for a, b in zip(ring_starts[0, :-1], ring_starts[0, 1:])}
    self.assertEqual(fsdp_steps, {(0, 4, 0)})
    self.assertEqual(expert_steps, {(2, 0, 0)})

  def _grid(self, rows, cols):
    """Fake devices filling a rows x cols slice of the torus."""
    return [self.FakeDevice(x * cols + y, (x, y, 0)) for x in range(rows) for y in range(cols)]

  def _assert_valid_ring_mesh(self, mesh, sizes, devices, ring_axis_index):
    """Checks the mesh shape, that it uses every device once, and that each ring is a physical cycle."""
    self.assertEqual(mesh.shape, tuple(sizes))
    self.assertEqual(sorted(d.id for d in mesh.flatten()), sorted(d.id for d in devices))
    rings = np.moveaxis(mesh, ring_axis_index, -1).reshape(-1, sizes[ring_axis_index])
    for ring in rings:
      for hop in self._cyclic_hops(ring):
        self.assertEqual(sorted(hop), [0, 0, 1])

  def _ring_start_steps(self, mesh, axis_index):
    """Coordinate steps between consecutive rings along one of the two non-trivial other axes."""
    starts = np.take(mesh, 0, axis=2)  # first device of every ring; "tensor" is the ring axis
    starts = np.moveaxis(starts.squeeze(), axis_index, 0)
    return {tuple(np.subtract(b.coords, a.coords)) for a, b in zip(starts[:-1].flatten(), starts[1:].flatten())}

  def test_rejects_non_2d_physical_grid(self):
    line = [self.FakeDevice(x, (x, 0, 0)) for x in range(8)]
    cube = [self.FakeDevice(x * 4 + y * 2 + z, (x, y, z)) for x in range(2) for y in range(2) for z in range(2)]
    for name, devices in (("line", line), ("cube", cube)):
      with self.subTest(name), self.assertRaisesRegex(ValueError, "needs a 2D slice"):
        max_utils.create_ring_axis_device_mesh([1, 1, 4, 2], self.AXES, devices, "tensor")

  def test_rejects_grid_with_missing_devices(self):
    devices = self._grid(4, 4)[:-1]  # (3, 3) is absent, leaving a hole in the 4x4 grid
    with self.assertRaisesRegex(ValueError, "not fully populated"):
      max_utils.create_ring_axis_device_mesh([1, 1, 4, 4], self.AXES, devices, "tensor")

  def test_rejects_multiple_devices_per_chip(self):
    # TPU7x exposes each chip's two TensorCores as separate devices with the same coords.
    # Its tpu7x-8 failures: 8 devices on a 2x2 chip grid, for both ring sizes it reported.
    devices = [self.FakeDevice(2 * chip.id + core, chip.coords) for chip in self._grid(2, 2) for core in (0, 1)]
    for sizes in ([1, 1, 2, 4], [1, 1, 8, 1]):
      with self.subTest(sizes=sizes):
        with self.assertRaisesRegex(ValueError, "one device per chip; got 8 devices on 4 chip coordinates"):
          max_utils.create_ring_axis_device_mesh(sizes, self.AXES, devices, "tensor")

  def test_rejects_grid_that_ring_blocks_cannot_tile(self):
    # A ring of 4 is a 2x2 block, which tiles a 3x4 grid neither as is nor transposed.
    with self.assertRaisesRegex(ValueError, "needs a 2x2 block to tile"):
      max_utils.create_ring_axis_device_mesh([1, 1, 4, 3], self.AXES, self._grid(3, 4), "tensor")

  def test_keeps_grid_when_untransposed_blocks_match_logical_axes(self):
    """4x8 grid, ring=4: 2x2 blocks form a 2x4 grid that already matches (fsdp=2, expert=4)."""
    sizes, devices = [1, 2, 4, 4], self._grid(4, 8)
    mesh = max_utils.create_ring_axis_device_mesh(sizes, self.AXES, devices, "tensor")
    self._assert_valid_ring_mesh(mesh, sizes, devices, 2)
    self.assertEqual(self._ring_start_steps(mesh, 0), {(2, 0, 0)})  # fsdp runs along x
    self.assertEqual(self._ring_start_steps(mesh, 1), {(0, 2, 0)})  # expert runs along y

  def test_transposes_tall_grid_when_no_orientation_matches_logical_axes(self):
    """16x4 grid, ring=4: blocks fit both ways but neither 8x2 nor 2x8 is (fsdp=4, expert=4); the tall grid is laid flat."""
    sizes, devices = [1, 4, 4, 4], self._grid(16, 4)
    mesh = max_utils.create_ring_axis_device_mesh(sizes, self.AXES, devices, "tensor")
    self._assert_valid_ring_mesh(mesh, sizes, devices, 2)
    # Untransposed, consecutive rings would step along y; laid flat, they step along x.
    self.assertEqual(self._ring_start_steps(mesh, 1), {(2, 0, 0)})


class FillUnspecifiedMeshAxesTest(unittest.TestCase):
  """Tests for fill_unspecified_mesh_axes."""

  def test_rejects_non_integer_unspecified_value(self):
    with self.assertRaises(AssertionError):
      max_utils.fill_unspecified_mesh_axes([2, -1, 3], 10, "ICI")

  def test_fills_integer_unspecified_value(self):
    self.assertEqual(
        max_utils.fill_unspecified_mesh_axes([2, -1, 5], 20, "ICI"),
        [2, 2, 5],
    )


class UnscanTest(unittest.TestCase):
  """Test unscanning utility."""

  def init_pyconfig(self, **kwargs):
    """init pyconfig"""
    init_kwargs = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "dataset_type": "synthetic",
        "model_name": "llama3.1-8b",
        "override_model_config": True,
        "base_emb_dim": 128,
        "base_mlp_dim": 256,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 2,
        "base_num_decoder_layers": 6,
        "vocab_size": 256,
    } | kwargs
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **init_kwargs,
    )
    return config

  @pytest.mark.tpu_only
  def test_unscan_train_state_params(self):
    """Test unscan_train_state_params logic and performance with a real model."""
    # Initialize a configuration for an 8B model.
    config = self.init_pyconfig()

    _, _, sharding, _, mesh, *_, state = setup_train_loop(config, None)

    scan_axis = config.param_scan_axis
    num_layers = config.base_num_decoder_layers

    # Make a copy to unscan, leaving the original state intact.
    if hasattr(state, "model"):
      _, params_state, _ = nnx.split(state.model, nnx.Param, ...)
      params_to_unscan = {"params": params_state.to_pure_dict()}
    else:
      params_to_unscan = jax.tree_util.tree_map(lambda x: x, state.params)
    if hasattr(sharding, "model"):
      _, sharding_params, _ = nnx.split(sharding.model, nnx.Param, ...)
      sharding_to_unscan = {"params": sharding_params.to_pure_dict()}
    else:
      sharding_to_unscan = jax.tree_util.tree_map(lambda x: x, sharding.params)

    # Time the unscan operation.
    start_time = time.time()
    max_utils.unscan_train_state_params(
        params_to_unscan,
        sharding_to_unscan,
        mesh,
        scan_axis,
        [("layers", num_layers)],
    )
    jax.block_until_ready(params_to_unscan)
    end_time = time.time()
    print(f"\nUnscanning 8B model took: {end_time - start_time:.4f} seconds.\n")

    # Assertions to verify correctness.
    decoder_params = params_to_unscan["params"]["decoder"]
    self.assertNotIn("layers", decoder_params)
    self.assertIn("layers_0", decoder_params)
    self.assertIn(f"layers_{num_layers-1}", decoder_params)

    # Check shape of one of the unstacked tensors.
    # The exact key might differ based on model implementation, adjust if needed.
    unstacked_shape = decoder_params["layers_5"]["mlp"]["wi_0"]["kernel"].shape
    expected_shape = (config.base_emb_dim, config.base_mlp_dim)
    self.assertEqual(unstacked_shape, expected_shape)

    # Check that the original state is unchanged.

    if hasattr(state, "model"):
      _, params_state, _ = nnx.split(state.model, nnx.Param, ...)
      state_decoder_params = params_state.to_pure_dict()["decoder"]
      self.assertIn("layers", state_decoder_params)
    else:
      self.assertIn("layers", state.params["params"]["decoder"])

    if hasattr(state, "model"):
      self.assertNotIn("layers_0", state_decoder_params)
    else:
      self.assertNotIn("layers_0", state.params["params"]["decoder"])


class TestGpuDistributedInitialization(unittest.TestCase):
  """Tests using CUDA_VISIBLE_DEVICES / SLURM_STEP_GPUS for jax.distributed.initialize."""

  @mock.patch.dict(
      os.environ,
      {
          "JAX_COORDINATOR_IP": "10.0.0.1",
          "JAX_COORDINATOR_PORT": "1234",
          "NNODES": "1",
          "NODE_RANK": "0",
          "CUDA_VISIBLE_DEVICES": "0,2,3",
      },
  )
  @mock.patch("jax.distributed.initialize")
  @mock.patch("jax.devices")
  @mock.patch("maxtext.utils.max_logging.log")
  def test_initialize_jax_for_gpu_valid_devices(self, _mock_log, _mock_devices, mock_init):
    """Verifies that a comma-separated string of IDs is correctly parsed."""
    raw_keys = {"jax_distributed_initialization_timeout": 300}
    max_utils.initialize_jax_for_gpu(raw_keys)
    _, kwargs = mock_init.call_args
    self.assertEqual(kwargs["local_device_ids"], [0, 2, 3])
    self.assertEqual(kwargs["coordinator_address"], "10.0.0.1:1234")

  @mock.patch.dict(
      os.environ,
      {
          "JAX_COORDINATOR_IP": "10.0.0.1",
          "JAX_COORDINATOR_PORT": "1234",
          "NNODES": "1",
          "NODE_RANK": "0",
          "CUDA_VISIBLE_DEVICES": "GPU-8f2e3072-...",
      },
  )
  @mock.patch("jax.distributed.initialize")
  @mock.patch("jax.devices")
  @mock.patch("maxtext.utils.max_logging.log")
  def test_initialize_jax_for_gpu_invalid_devices(self, _mock_log, _mock_devices, mock_init):
    """Verifies fallback behavior when parsing fails (e.g., UUIDs)."""
    raw_keys = {"jax_distributed_initialization_timeout": 300}
    max_utils.initialize_jax_for_gpu(raw_keys)
    _, kwargs = mock_init.call_args
    self.assertIsNone(kwargs.get("local_device_ids"))
    self.assertEqual(kwargs["coordinator_address"], "10.0.0.1:1234")

  @mock.patch.dict(
      os.environ,
      {
          "JAX_COORDINATOR_IP": "10.0.0.1",
          "JAX_COORDINATOR_PORT": "1234",
          "NNODES": "1",
          "NODE_RANK": "0",
      },
      clear=True,
  )
  @mock.patch("jax.config.update")
  @mock.patch("jax.distributed.initialize")
  @mock.patch("jax.devices")
  @mock.patch("maxtext.utils.max_logging.log")
  def test_initialize_jax_for_gpu_no_devices(self, _mock_log, _mock_devices, mock_init, mock_config_update):
    """When coordinator env is set but neither CUDA_VISIBLE_DEVICES nor SLURM_STEP_GPUS is set, JAX uses all devices
    (config) and init gets no local ids.
    """
    raw_keys = {"jax_distributed_initialization_timeout": 300}
    max_utils.initialize_jax_for_gpu(raw_keys)
    _, kwargs = mock_init.call_args
    self.assertIsNone(kwargs.get("local_device_ids"))
    self.assertEqual(kwargs["coordinator_address"], "10.0.0.1:1234")
    mock_config_update.assert_has_calls(
        [
            mock.call("jax_cuda_visible_devices", "all"),
            mock.call("jax_rocm_visible_devices", "all"),
        ]
    )

  @mock.patch("jax.distributed.initialize")
  @mock.patch("jax.devices")
  @mock.patch("maxtext.utils.max_logging.log")
  def test_initialize_jax_for_gpu_uses_slurm_when_cuda_unset(self, mock_log, _mock_devices, mock_init):
    """Uses SLURM_STEP_GPUS when CUDA_VISIBLE_DEVICES is absent (loop over env_var_list)."""
    env = {
        "JAX_COORDINATOR_IP": "10.0.0.1",
        "JAX_COORDINATOR_PORT": "1234",
        "NNODES": "1",
        "NODE_RANK": "0",
        "SLURM_STEP_GPUS": "1,3",
    }
    with mock.patch.dict(os.environ, env, clear=False):
      os.environ.pop("CUDA_VISIBLE_DEVICES", None)
      raw_keys = {"jax_distributed_initialization_timeout": 300}
      max_utils.initialize_jax_for_gpu(raw_keys)
    _, kwargs = mock_init.call_args
    self.assertEqual(kwargs["local_device_ids"], [1, 3])
    mock_log.assert_any_call("Using SLURM_STEP_GPUS to initialize JAX distributed system: 1,3")

  @mock.patch.dict(
      os.environ,
      {
          "JAX_COORDINATOR_IP": "10.0.0.1",
          "JAX_COORDINATOR_PORT": "1234",
          "NNODES": "1",
          "NODE_RANK": "0",
          "CUDA_VISIBLE_DEVICES": "0,2",
          "SLURM_STEP_GPUS": "4,5,6",
      },
  )
  @mock.patch("jax.distributed.initialize")
  @mock.patch("jax.devices")
  @mock.patch("maxtext.utils.max_logging.log")
  def test_initialize_jax_for_gpu_prefers_cuda_visible_devices_in_loop(self, mock_log, _mock_devices, mock_init):
    """First matching env var in the list wins; CUDA_VISIBLE_DEVICES is checked before SLURM_STEP_GPUS."""
    raw_keys = {"jax_distributed_initialization_timeout": 300}
    max_utils.initialize_jax_for_gpu(raw_keys)
    _, kwargs = mock_init.call_args
    self.assertEqual(kwargs["local_device_ids"], [0, 2])
    mock_log.assert_any_call("Using CUDA_VISIBLE_DEVICES to initialize JAX distributed system: 0,2")


class TestMaybePad(unittest.TestCase):
  """Tests that maybe_pad satisfies its contract."""

  def test_odd_shape_padded(self):
    inputs = jnp.ones((9, 8))
    tile_size = 4

    target_padding_amount = 3
    target = jnp.concat((inputs, jnp.zeros((3, 8))))

    padded, padding_amount = max_utils.maybe_pad(inputs, tile_size)
    self.assertTrue(jnp.equal(padded, target).all())
    self.assertEqual(padding_amount, target_padding_amount)

  def test_regular_shape_unpadded(self):
    inputs = jnp.ones((12, 13))
    tile_size = 4

    target_padding_amount = 0
    target = jnp.ones((12, 13))

    padded, padding_amount = max_utils.maybe_pad(inputs, tile_size)
    self.assertTrue(jnp.equal(padded, target).all())
    self.assertEqual(padding_amount, target_padding_amount)


class TestMaybeInitializeJaxDistributedSystem(unittest.TestCase):
  """Tests for maybe_initialize_jax_distributed_system.

  Note: jax.distributed.initialize is mocked in these tests.
  We intentionally avoid actually calling jax.distributed.initialize
  because doing so within pytest can lead to unpredictable
  interactions with the test runner.
  """

  def setUp(self):
    patcher = mock.patch("jax.distributed.is_initialized", return_value=False)
    self.mock_is_initialized = patcher.start()
    self.addCleanup(patcher.stop)

  def _base_keys(self, **overrides):
    """Return a minimal raw_keys dict with all required fields, accepting per-test overrides."""
    keys = {
        "skip_jax_distributed_system": False,
        "enable_single_controller": False,
        "inference_benchmark_test": False,
        "compile_topology": False,
        "hardware": "tpu",
        "enable_emergency_checkpoint": False,
        "jax_distributed_initialization_timeout": 300,
        "enable_multi_tier_checkpointing": False,
        "local_checkpoint_directory": "/tmp/ckpt",
        "multi_tier_checkpointing_backup_interval_minutes": 5,
        "multi_tier_checkpointing_backup_interval_steps": None,
        "run_name": "test_run",
        "mtc_data_parallelism": 1,
        "num_slices": 2,
        "enable_checkpointing": True,
        "compile_topology_num_slices": -1,
    }
    keys.update(overrides)
    return keys

  @mock.patch("jax.distributed.initialize")
  def test_skip_flag_exits_early(self, mock_init):
    max_utils.maybe_initialize_jax_distributed_system(self._base_keys(skip_jax_distributed_system=True))
    mock_init.assert_not_called()

  @mock.patch("jax.distributed.initialize")
  def test_skip_flag_without_hardware_key_exits_early(self, mock_init):
    raw_keys = self._base_keys(skip_jax_distributed_system=True)
    raw_keys.pop("hardware")
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_init.assert_not_called()

  @mock.patch("jax.distributed.initialize")
  def test_single_controller_exits_early(self, mock_init):
    max_utils.maybe_initialize_jax_distributed_system(self._base_keys(enable_single_controller=True))
    mock_init.assert_not_called()

  @mock.patch("jax.distributed.is_initialized", return_value=True)
  @mock.patch("jax.distributed.initialize")
  def test_already_initialized_exits_early(self, mock_init, _is_init):
    max_utils.maybe_initialize_jax_distributed_system(self._base_keys())
    mock_init.assert_not_called()

  @mock.patch("jax.distributed.initialize")
  def test_inference_benchmark_exits_early(self, mock_init):
    max_utils.maybe_initialize_jax_distributed_system(self._base_keys(inference_benchmark_test=True))
    mock_init.assert_not_called()

  @mock.patch("jax.distributed.initialize")
  def test_compile_topology_exits_early(self, mock_init):
    max_utils.maybe_initialize_jax_distributed_system(self._base_keys(compile_topology=True))
    mock_init.assert_not_called()

  @mock.patch("maxtext.utils.max_utils.initialize_jax_for_gpu")
  def test_gpu_backend_calls_initialize_jax_for_gpu(self, mock_gpu_init):
    raw_keys = self._base_keys(hardware="gpu")
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_gpu_init.assert_called_once_with(raw_keys)

  @mock.patch("jax.config.update")
  @mock.patch("maxtext.utils.max_utils.initialize_jax_for_cpu")
  def test_cpu_backend_calls_initialize_jax_for_cpu(self, mock_cpu_init, mock_config_update):
    raw_keys = self._base_keys(hardware="cpu")
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_config_update.assert_called_once_with("jax_platforms", "cpu")
    mock_cpu_init.assert_called_once_with(raw_keys)

  @mock.patch("jax.distributed.initialize")
  def test_gpu_multiprocess_no_emergency_calls_jax_init(self, mock_init):
    raw_keys = self._base_keys(hardware="gpu_multiprocess")
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_init.assert_called_once_with(initialization_timeout=self._base_keys()["jax_distributed_initialization_timeout"])

  # create=True: initialize_distributed_to_device_ids only exists in multi-host orbax builds, not single-host.
  @mock.patch("orbax.checkpoint.multihost.initialize_distributed_to_device_ids", create=True)
  @mock.patch("orbax.checkpoint.multihost.initialize_runtime_to_distributed_ids")
  @mock.patch("jax.distributed.initialize")
  def test_gpu_multiprocess_with_emergency_calls_ocp_multihost(self, mock_init, mock_runtime, mock_device):
    raw_keys = self._base_keys(hardware="gpu_multiprocess", enable_emergency_checkpoint=True)
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_init.assert_called_once_with(initialization_timeout=self._base_keys()["jax_distributed_initialization_timeout"])
    mock_runtime.assert_called_once()
    mock_device.assert_called_once()

  @mock.patch("maxtext.utils.max_utils.initialize_multi_tier_checkpointing")
  def test_tpu_multi_tier_checkpointing(self, mock_mtc):
    raw_keys = self._base_keys(enable_multi_tier_checkpointing=True)
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_mtc.assert_called_once_with(
        local_checkpoint_directory=self._base_keys()["local_checkpoint_directory"],
        backup_interval_minutes=self._base_keys()["multi_tier_checkpointing_backup_interval_minutes"],
        backup_interval_steps=self._base_keys()["multi_tier_checkpointing_backup_interval_steps"],
        run_name=self._base_keys()["run_name"],
        jax_initialization_timeout_seconds=self._base_keys()["jax_distributed_initialization_timeout"],
        data_parallelism=self._base_keys()["mtc_data_parallelism"],
        num_slices=self._base_keys()["num_slices"],
    )

  @mock.patch("maxtext.utils.max_utils.initialize_multi_tier_checkpointing")
  @mock.patch("jax.distributed.initialize")
  def test_single_controller_multi_tier_checkpointing_uses_colocated_python(self, mock_init, mock_mtc):
    raw_keys = self._base_keys(enable_single_controller=True, enable_multi_tier_checkpointing=True)
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_init.assert_not_called()
    mock_mtc.assert_called_once_with(
        local_checkpoint_directory=self._base_keys()["local_checkpoint_directory"],
        backup_interval_minutes=self._base_keys()["multi_tier_checkpointing_backup_interval_minutes"],
        backup_interval_steps=self._base_keys()["multi_tier_checkpointing_backup_interval_steps"],
        run_name=self._base_keys()["run_name"],
        jax_initialization_timeout_seconds=self._base_keys()["jax_distributed_initialization_timeout"],
        data_parallelism=self._base_keys()["mtc_data_parallelism"],
        num_slices=self._base_keys()["num_slices"],
        use_colocated_python=True,
    )

  @mock.patch("maxtext.utils.max_utils.elastic_utils.single_controller_mtc_init_kwargs")
  @mock.patch("maxtext.utils.max_utils.initialize_multi_tier_checkpointing")
  @mock.patch("jax.distributed.initialize")
  def test_single_controller_multi_tier_checkpointing_uses_elastic_utils_kwargs(
      self, mock_init, mock_mtc, mock_mtc_init_kwargs
  ):
    active_devices = (
        mock.Mock(slice_index=0),
        mock.Mock(slice_index=0),
    )
    mock_mtc_init_kwargs.return_value = {
        "data_parallelism": 1,
        "num_slices": 1,
        "devices": active_devices,
    }
    raw_keys = self._base_keys(
        enable_single_controller=True,
        enable_multi_tier_checkpointing=True,
        elastic_enabled=True,
        mtc_data_parallelism=0,
        num_slices=2,
    )

    max_utils.maybe_initialize_jax_distributed_system(raw_keys)

    mock_init.assert_not_called()
    mock_mtc_init_kwargs.assert_called_once_with(raw_keys)
    mock_mtc.assert_called_once_with(
        local_checkpoint_directory=self._base_keys()["local_checkpoint_directory"],
        backup_interval_minutes=self._base_keys()["multi_tier_checkpointing_backup_interval_minutes"],
        backup_interval_steps=self._base_keys()["multi_tier_checkpointing_backup_interval_steps"],
        run_name=self._base_keys()["run_name"],
        jax_initialization_timeout_seconds=self._base_keys()["jax_distributed_initialization_timeout"],
        data_parallelism=1,
        num_slices=1,
        use_colocated_python=True,
        devices=active_devices,
    )

  @mock.patch("maxtext.utils.max_utils.elastic_utils.single_controller_mtc_init_kwargs")
  @mock.patch("maxtext.utils.max_utils.initialize_multi_tier_checkpointing")
  @mock.patch("jax.distributed.initialize")
  def test_single_controller_multi_tier_checkpointing_with_steps_override(
      self, mock_init, mock_mtc, mock_mtc_init_kwargs
  ):
    active_devices = (
        mock.Mock(slice_index=0),
        mock.Mock(slice_index=0),
    )
    mock_mtc_init_kwargs.return_value = {
        "data_parallelism": 1,
        "num_slices": 1,
        "devices": active_devices,
    }
    raw_keys = self._base_keys(
        enable_single_controller=True,
        enable_multi_tier_checkpointing=True,
        elastic_enabled=True,
        mtc_data_parallelism=0,
        num_slices=2,
        multi_tier_checkpointing_backup_interval_minutes=None,
        multi_tier_checkpointing_backup_interval_steps=100,
    )

    max_utils.maybe_initialize_jax_distributed_system(raw_keys)

    mock_init.assert_not_called()
    mock_mtc_init_kwargs.assert_called_once_with(raw_keys)
    mock_mtc.assert_called_once_with(
        local_checkpoint_directory=raw_keys["local_checkpoint_directory"],
        backup_interval_minutes=None,
        backup_interval_steps=100,
        run_name=raw_keys["run_name"],
        jax_initialization_timeout_seconds=raw_keys["jax_distributed_initialization_timeout"],
        data_parallelism=1,
        num_slices=1,
        use_colocated_python=True,
        devices=active_devices,
    )

  @mock.patch("jax.distributed.initialize")
  def test_tpu_checkpointing_no_emergency_calls_jax_init(self, mock_init):
    raw_keys = self._base_keys(enable_checkpointing=True, compile_topology_num_slices=-1)
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_init.assert_called_once_with(initialization_timeout=self._base_keys()["jax_distributed_initialization_timeout"])

  @mock.patch("maxtext.utils.max_utils.initialize_jax_for_tpu_with_emergency_checkpointing")
  def test_tpu_checkpointing_with_emergency(self, mock_tpu_emergency):
    raw_keys = self._base_keys(
        enable_checkpointing=True,
        compile_topology_num_slices=-1,
        enable_emergency_checkpoint=True,
    )
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_tpu_emergency.assert_called_once_with(raw_keys)

  @mock.patch("jax.distributed.initialize")
  def test_tpu_no_checkpointing_does_not_call_jax_init(self, mock_init):
    raw_keys = self._base_keys(enable_checkpointing=False, enable_multi_tier_checkpointing=False)
    max_utils.maybe_initialize_jax_distributed_system(raw_keys)
    mock_init.assert_not_called()

  def test_tpu_checkpoint_load_without_checkpointing_calls_jax_init(self):
    # Loading a checkpoint on multi-host needs the distributed system even when saving is off.
    for load_keys in (
        {"load_parameters_path": "gs://bucket/ckpt/0/items"},
        {"load_full_state_path": "gs://bucket/ckpt/0/items"},
        {"source_checkpoint_layout": "safetensors_dynamic"},
    ):
      with self.subTest(**load_keys), mock.patch("jax.distributed.initialize") as mock_init:
        max_utils.maybe_initialize_jax_distributed_system(self._base_keys(enable_checkpointing=False, **load_keys))
        mock_init.assert_called_once_with(
            initialization_timeout=self._base_keys()["jax_distributed_initialization_timeout"]
        )


class TestReorderSequence(unittest.TestCase):
  """Tests for reorder_sequence optimization in max_utils.py"""

  def _old_reorder_sequence(self, tensor, cp_size: int, seq_dim: int = 1, to_contiguous: bool = False):
    """Original gather-based reorder_sequence implementation used as a reference."""
    if tensor is None:
      return tensor

    seq_len = tensor.shape[seq_dim]
    group_size = seq_len // (2 * cp_size)

    if cp_size % 2 != 0:
      raise ValueError(f"{cp_size=} must be a multiple of 2.")

    if seq_len % (cp_size * 2) != 0:
      raise ValueError(f"{tensor.shape=} is not a multiple of {cp_size*2=}")

    seq_dim = seq_dim % tensor.ndim
    ori_tensor_shape = tensor.shape
    reshaped = tensor.reshape(
        *ori_tensor_shape[:seq_dim],
        2 * cp_size,
        group_size,
        *ori_tensor_shape[seq_dim + 1 :],
    )

    if not to_contiguous:
      first_half = jnp.arange(cp_size)
      second_half = jnp.arange(2 * cp_size - 1, cp_size - 1, -1)
      src_indices = jnp.stack([first_half, second_half], axis=1).reshape(-1)
    else:
      half = cp_size // 2
      first_pair = [4 * r for r in range(half)]
      second_pair = [4 * r + 2 for r in range(half)]
      third_pair = [2 * cp_size - 1 - 4 * r for r in range(half)]
      fourth_pair = [i - 2 for i in third_pair]
      first_block = first_pair + third_pair
      second_block = second_pair + fourth_pair
      src_indices = jnp.stack([jnp.array(first_block), jnp.array(second_block)], axis=1).reshape(-1)

    reordered = jnp.take(reshaped, src_indices, axis=seq_dim)
    return reordered.reshape(ori_tensor_shape)

  def test_reorder_equivalence_sweep(self):
    key = random.key(42)

    # Sweep configurations
    cp_sizes = [2, 4, 8]
    to_contiguous_options = [False, True]

    # Test cases: (shape, seq_dim)
    test_cases = [
        ((64,), 0),  # 1D
        ((2, 128, 4, 8), 1),  # 4D (standard B, S, H, D)
        ((256, 2, 4, 8), 0),  # 4D (S, B, H, D)
        ((2, 4, 8, 128), -1),  # Negative seq_dim (last dimension)
        ((2, 128, 4, 8), -3),  # Negative seq_dim (-3 corresponding to S)
    ]

    for cp_size in cp_sizes:
      for to_contiguous in to_contiguous_options:
        for shape, seq_dim in test_cases:
          with self.subTest(
              cp_size=cp_size,
              to_contiguous=to_contiguous,
              shape=shape,
              seq_dim=seq_dim,
          ):
            # Generate random input
            x = random.normal(key, shape)

            # Run old (reference) implementation
            ref_out = self._old_reorder_sequence(x, cp_size, seq_dim, to_contiguous)

            # Run new (optimized) implementation
            opt_out = max_utils.reorder_sequence(x, cp_size, seq_dim, to_contiguous)

            # Assert mathematical equivalence
            self.assertTrue(
                jnp.allclose(ref_out, opt_out, rtol=1e-5, atol=1e-6),
                msg=f"Failed for cp_size={cp_size}, to_contiguous={to_contiguous}, shape={shape}, seq_dim={seq_dim}",
            )

  def test_reorder_gradient_parity(self):
    """Verifies backward gradient autodiff through reorder_sequence is non-nan and bit-exact."""
    key = random.key(42)

    # Sweep configurations
    cp_sizes = [2, 4, 8]
    to_contiguous_options = [False, True]

    # Test cases: (shape, seq_dim)
    test_cases = [
        ((64,), 0),  # 1D
        ((2, 128, 4, 8), 1),  # 4D (standard B, S, H, D)
        ((256, 2, 4, 8), 0),  # 4D (S, B, H, D)
        ((2, 4, 8, 128), -1),  # Negative seq_dim (last dimension)
        ((2, 128, 4, 8), -3),  # Negative seq_dim (-3 corresponding to S)
    ]

    for cp_size in cp_sizes:
      for to_contiguous in to_contiguous_options:
        for shape, seq_dim in test_cases:
          with self.subTest(
              cp_size=cp_size,
              to_contiguous=to_contiguous,
              shape=shape,
              seq_dim=seq_dim,
          ):
            key, subkey = random.split(key)
            x = random.normal(subkey, shape, dtype=jnp.float32)
            config = f"cp_size={cp_size}, to_contiguous={to_contiguous}, shape={shape}, seq_dim={seq_dim}"

            # The sweep parameters are bound as default arguments so that each closure
            # captures the current iteration's values instead of the loop variables.
            def loss_fn_ref(t, cp_size=cp_size, seq_dim=seq_dim, to_contiguous=to_contiguous):
              return jnp.sum(
                  self._old_reorder_sequence(t, cp_size=cp_size, seq_dim=seq_dim, to_contiguous=to_contiguous) ** 2
              )

            def loss_fn_opt(t, cp_size=cp_size, seq_dim=seq_dim, to_contiguous=to_contiguous):
              return jnp.sum(
                  max_utils.reorder_sequence(t, cp_size=cp_size, seq_dim=seq_dim, to_contiguous=to_contiguous) ** 2
              )

            grad_ref = jax.grad(loss_fn_ref)(x)
            grad_opt = jax.grad(loss_fn_opt)(x)

            # Assert gradients are non-nan and finite
            self.assertFalse(
                jnp.any(jnp.isnan(grad_opt)),
                msg=f"NaN detected in gradients for {config}",
            )
            self.assertFalse(
                jnp.any(jnp.isinf(grad_opt)),
                msg=f"Inf detected in gradients for {config}",
            )

            # Assert bit-exact mathematical gradient parity
            self.assertTrue(
                jnp.allclose(grad_ref, grad_opt, rtol=1e-5, atol=1e-6),
                msg=f"Gradient parity mismatch for {config}",
            )

  def test_reorder_roundtrip(self):
    # If we reorder to load-balanced (to_contiguous=False) and then restore (to_contiguous=True),
    # we should get back the exact original tensor. Also tests negative seq_dim.
    key = random.key(123)
    shape = (2, 128, 4, 8)
    seq_dim = -3
    cp_size = 4

    x = random.normal(key, shape)

    # 1. Reorder to load-balanced
    balanced = max_utils.reorder_sequence(x, cp_size, seq_dim, to_contiguous=False)

    # 2. Restore to contiguous
    restored = max_utils.reorder_sequence(balanced, cp_size, seq_dim, to_contiguous=True)

    # 3. Assert roundtrip is lossless
    self.assertTrue(jnp.allclose(x, restored, rtol=1e-5, atol=1e-6))

  def test_block_diffusion_masks_are_reordered_with_tokens(self):
    completion_mask = jnp.arange(16, dtype=jnp.int32).reshape(1, 16) + 50
    corruption_mask = jnp.arange(16, dtype=jnp.int32).reshape(1, 16)
    targets_loss_mask = corruption_mask + 100
    batch = {
        "inputs": corruption_mask + 200,
        "completion_mask": completion_mask,
        "corruption_mask": corruption_mask,
        "targets_loss_mask": targets_loss_mask,
    }

    reordered = max_utils.reorder_causal_load_balanced(
        batch,
        cp_size=2,
        reorder_strategy=ReorderStrategy.DUAL_CHUNK_SWAP,
        hardware="cpu",
    )

    np.testing.assert_array_equal(reordered["completion_mask"], max_utils.reorder_sequence(completion_mask, 2))
    np.testing.assert_array_equal(reordered["corruption_mask"], max_utils.reorder_sequence(corruption_mask, 2))
    np.testing.assert_array_equal(
        reordered["targets_loss_mask"],
        max_utils.reorder_sequence(targets_loss_mask, 2),
    )


class TestResolveReorderStrategy(unittest.TestCase):
  """Tests for resolve_reorder_strategy in max_utils.py"""

  def test_resolve_reorder_strategy(self):
    def config(**overrides):
      defaults = {
          "context_parallel_reorder_strategy": ReorderStrategy.AUTO,
          "packing": True,
          "context_parallel_strategy": "ring",
          "hardware": "gpu",
      }
      return SimpleNamespace(**{**defaults, **overrides})

    resolve = max_utils.resolve_reorder_strategy
    # AUTO means STRIPED only for packed ring attention on GPU, and DUAL_CHUNK_SWAP otherwise.
    self.assertEqual(resolve(config()), ReorderStrategy.STRIPED)
    self.assertEqual(resolve(config(hardware="tpu")), ReorderStrategy.DUAL_CHUNK_SWAP)
    self.assertEqual(resolve(config(packing=False)), ReorderStrategy.DUAL_CHUNK_SWAP)
    # An explicit strategy is returned as is.
    self.assertEqual(
        resolve(config(context_parallel_reorder_strategy=ReorderStrategy.DUAL_CHUNK_SWAP)),
        ReorderStrategy.DUAL_CHUNK_SWAP,
    )


class TestCheckNoLoadBalancedContextParallelism(unittest.TestCase):
  """Tests for check_no_load_balanced_context_parallelism in max_utils.py."""

  def _cfg(self, **overrides):
    defaults = {
        "context_parallel_load_balance": True,
        "ici_context_parallelism": 1,
        "dcn_context_parallelism": 1,
        "context_sharding": "context",
    }
    return SimpleNamespace(**{**defaults, **overrides})

  def test_allows_cp_one_or_disabled_load_balance(self):
    max_utils.check_no_load_balanced_context_parallelism(self._cfg(), "train_dpo")
    max_utils.check_no_load_balanced_context_parallelism(
        self._cfg(), "train_dpo", mesh=SimpleNamespace(shape={"context": 1})
    )
    max_utils.check_no_load_balanced_context_parallelism(
        self._cfg(context_parallel_load_balance=False, ici_context_parallelism=4),
        "train_dpo",
        mesh=SimpleNamespace(shape={"context": 4}),
    )

  def test_rejects_pre_mesh_cp_gt_one_when_load_balance_enabled(self):
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      max_utils.check_no_load_balanced_context_parallelism(
          self._cfg(ici_context_parallelism=4),
          "train_dpo",
      )
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      max_utils.check_no_load_balanced_context_parallelism(
          self._cfg(dcn_context_parallelism=2),
          "train_dpo",
      )

  def test_auto_cp_minus_one_checked_against_resolved_mesh(self):
    cfg = self._cfg(ici_context_parallelism=-1)
    # Pre-mesh: -1 may resolve to 1, so do not reject eagerly.
    max_utils.check_no_load_balanced_context_parallelism(cfg, "train_rl")
    # Post-mesh with size 1 is allowed; size > 1 or custom axis > 1 raises.
    max_utils.check_no_load_balanced_context_parallelism(cfg, "train_rl", mesh=SimpleNamespace(shape={"context": 1}))
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      max_utils.check_no_load_balanced_context_parallelism(cfg, "train_rl", mesh=SimpleNamespace(shape={"context": 4}))
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      max_utils.check_no_load_balanced_context_parallelism(
          self._cfg(ici_context_parallelism=-1, context_sharding="cp_custom"),
          "train_rl",
          mesh=SimpleNamespace(shape={"cp_custom": 2}),
      )


if __name__ == "__main__":
  unittest.main()
