# Copyright 2023–2027 Google LLC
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

"""Tests for the Muon optimizer in muon.py."""

import math
import re

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
from maxtext.optimizers import muon as _muon
import numpy as np
import optax

UNSPECIFIED = object()


def get_updates(
    params,
    muon_weight_dimension_numbers=UNSPECIFIED,
    preconditioning="frobenius",
):
  """Computes optimizer updates for test parameters."""
  if muon_weight_dimension_numbers is UNSPECIFIED:
    opt = _muon.muon(learning_rate=1e-3, preconditioning=preconditioning)
  else:
    opt = _muon.muon(
        learning_rate=1e-3,
        preconditioning=preconditioning,
        muon_weight_dimension_numbers=muon_weight_dimension_numbers,
    )
  state = opt.init(params)
  # assume loss = 1/2 * sum(params ** 2)
  grad = params
  updates, state = opt.update(grad, state, params=params)
  return updates, state


class MuonTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("2d_tuple_axes", (2, 3), _muon.MuonDimensionNumbers(reduction_axis=0, output_axis=1)),
      ("3d_batch_axis", (2, 3, 4), _muon.MuonDimensionNumbers(reduction_axis=0, output_axis=2)),
      ("3d_negative_axes_indices", (2, 3, 4), _muon.MuonDimensionNumbers(reduction_axis=-3, output_axis=-1)),
      ("4d_multiple_batch_axes", (2, 3, 4, 5), _muon.MuonDimensionNumbers(reduction_axis=2, output_axis=3)),
      ("4d_multiple_output_axes", (2, 3, 4, 5), _muon.MuonDimensionNumbers(reduction_axis=2, output_axis=(0, 3))),
  )
  def test_reshape_inverse(self, input_shape, dim_nums):
    x = jnp.arange(math.prod(input_shape), dtype=jnp.float32).reshape(input_shape)
    reshape_fn, inverse_fn, _ = _muon.get_reshape_fns(x, dim_nums)
    reshaped_x = reshape_fn(x)
    reconstructed_x = inverse_fn(reshaped_x)
    self.assertEqual(reshaped_x.ndim, 3)
    self.assertLessEqual(reshaped_x.shape[1], reshaped_x.shape[2])
    self.assertEqual(reconstructed_x.shape, x.shape)
    chex.assert_trees_all_close(reconstructed_x, x)

  @parameterized.named_parameters(("frobenius", "frobenius"), ("aol", "aol"), ("schatten", "schatten"))
  def test_callable_weight_dim_nums(self, preconditioning):
    # Case 1: a dim nums for all weights, no matter if they're muon.
    def weight_dim_nums_fn(params):
      def fn_(x):
        return _muon.MuonDimensionNumbers(0, 1) if x.ndim == 2 else None

      return jax.tree.map(fn_, params)

    opt = _muon.muon(
        learning_rate=1e-3,
        preconditioning=preconditioning,
        muon_weight_dimension_numbers=weight_dim_nums_fn,
    )
    params = {"w1": jnp.ones((10, 10)), "w2": jnp.ones((2, 10))}
    state = opt.init(params)
    _, _ = opt.update(params, state, params=params)

    # Case 2: a None inserted for parameters that are not muon.
    def weight_dim_nums_fn(params):  # pylint: disable=function-redefined
      del params
      return {"w1": _muon.ShardedMuonDimensionNumbers(), "w2": None}

    opt = _muon.muon(
        learning_rate=1e-3,
        preconditioning=preconditioning,
        muon_weight_dimension_numbers=weight_dim_nums_fn,
    )
    params = {"w1": jnp.ones((10, 10)), "w2": jnp.ones((2, 10))}
    state = opt.init(params)
    _, _ = opt.update(params, state, params=params)

  @parameterized.named_parameters(("frobenius", "frobenius"), ("aol", "aol"), ("schatten", "schatten"))
  def test_reshape_update_for_square_parameter_matches_muon_without_dim_nums(self, preconditioning):
    # Use 2D parameter (10, 10) with no dim nums as groundtruth
    key = jax.random.key(0)
    params_sq = {"w": jax.random.normal(key, shape=(10, 10))}
    updates_sq, _ = get_updates(params_sq, preconditioning=preconditioning)
    # Test: 2D parameter (10, 10) with trivial dim nums
    dim_nums = {"w": _muon.ShardedMuonDimensionNumbers(reduction_axis=0, output_axis=1)}
    reshape_updates_sq, _ = get_updates(
        params_sq,
        preconditioning=preconditioning,
        muon_weight_dimension_numbers=dim_nums,
    )
    chex.assert_trees_all_close(updates_sq, reshape_updates_sq, rtol=1e-8, atol=1e-8)

  @parameterized.named_parameters(("frobenius", "frobenius"), ("aol", "aol"), ("schatten", "schatten"))
  def test_reshape_and_update_single_param(self, preconditioning):
    # Use 2D parameter (10, 12) with no dimension numbers as groundtruth
    key = jax.random.key(0)
    w = jax.random.normal(key, shape=(10, 12))
    params = {"w": w}
    updates, _ = get_updates(params, preconditioning=preconditioning)

    with self.subTest("2D with dimension numbers, (10, 12)"):
      # Test 1: 2D with dimension numbers, (10, 12)
      params = {"w": w}
      dim_nums = {"w": _muon.ShardedMuonDimensionNumbers(reduction_axis=0, output_axis=1)}
      reshape_updates, _ = get_updates(
          params,
          preconditioning=preconditioning,
          muon_weight_dimension_numbers=dim_nums,
      )
      chex.assert_trees_all_close(updates, reshape_updates, rtol=1e-8, atol=1e-8)

    with self.subTest("4D with dim nums, (10, 12) -> (4, 1, 10, 3)"):
      # Test 2: 4D with dim nums, (10, 12) -> (4, 1, 10, 3)
      def reshape_fn_1(x):
        return x.reshape(10, 3, 1, 4).transpose(3, 2, 0, 1)

      reshape_params = {"w": reshape_fn_1(w)}
      dim_nums = {"w": _muon.ShardedMuonDimensionNumbers(reduction_axis=(2,), output_axis=(0, 3))}
      reshape_updates, _ = get_updates(
          reshape_params,
          preconditioning=preconditioning,
          muon_weight_dimension_numbers=dim_nums,
      )
      chex.assert_trees_all_close(
          jax.tree.map(reshape_fn_1, updates),
          reshape_updates,
          rtol=1e-8,
          atol=1e-8,
      )

    with self.subTest("4D with dim_nums, (10, 12) -> (5, 12, 1, 2)"):
      # Test 3: 4D with dim_nums, (10, 12) -> (5, 12, 1, 2)
      def reshape_fn_2(x):
        return x.reshape(2, 1, 5, 12).transpose(2, 3, 1, 0)

      reshape_params = {"w": reshape_fn_2(w)}
      dim_nums = {"w": _muon.ShardedMuonDimensionNumbers(reduction_axis=(0, 3), output_axis=(1,))}
      reshape_updates, _ = get_updates(
          reshape_params,
          preconditioning=preconditioning,
          muon_weight_dimension_numbers=dim_nums,
      )
      chex.assert_trees_all_close(
          jax.tree.map(reshape_fn_2, updates),
          reshape_updates,
          rtol=1e-5,
          atol=1e-5,
      )

  @parameterized.named_parameters(("frobenius", "frobenius"), ("aol", "aol"), ("schatten", "schatten"))
  def test_dim_nums_combinations(self, preconditioning):
    def get_muon_mu(state):
      return state[0]["muon"][0][0][1]

    dim_num = _muon.ShardedMuonDimensionNumbers(reduction_axis=(1,), output_axis=(2,))

    # Test 1: full dim_nums
    params = {"w1": jnp.ones((1, 2, 3)), "w2": jnp.ones((2, 3, 4))}
    dim_nums = {"w1": dim_num, "w2": dim_num}
    _, state = get_updates(params, dim_nums, preconditioning=preconditioning)
    self.assertNotIsInstance(get_muon_mu(state)["w1"], optax.MaskedNode)
    self.assertNotIsInstance(get_muon_mu(state)["w2"], optax.MaskedNode)

    # Test 2: no dim_nums
    params = {"w1": jnp.ones((1, 2, 3)), "w2": jnp.ones((3, 4))}
    _, state = get_updates(params, preconditioning=preconditioning)
    self.assertIsInstance(get_muon_mu(state)["w1"], optax.MaskedNode)
    self.assertNotIsInstance(get_muon_mu(state)["w2"], optax.MaskedNode)

    # Test 3: partial dim_nums with none
    params = {"w1": jnp.ones((1, 2, 3)), "w2": jnp.ones((2, 3, 4))}
    dim_nums = {"w1": None, "w2": dim_num}
    _, state = get_updates(params, dim_nums, preconditioning=preconditioning)
    self.assertIsInstance(get_muon_mu(state)["w1"], optax.MaskedNode)

    # Test 4: prefix None, full dim_nums
    params = {
        "w1": {"a": jnp.ones((2, 3)), "b": jnp.ones((2, 3))},
        "w2": {"a": jnp.ones((2, 3)), "b": jnp.ones((2, 3))},
    }
    dim_num = _muon.ShardedMuonDimensionNumbers()
    dim_nums = {"w1": None, "w2": {"a": dim_num, "b": None}}
    _, state = get_updates(params, dim_nums, preconditioning=preconditioning)
    state_structure = jax.tree.structure(get_muon_mu(state), is_leaf=lambda x: isinstance(x, optax.MaskedNode))
    self.assertEqual(state_structure, jax.tree.structure(params))
    self.assertIsInstance(get_muon_mu(state)["w1"]["a"], optax.MaskedNode)
    self.assertIsInstance(get_muon_mu(state)["w1"]["b"], optax.MaskedNode)
    self.assertNotIsInstance(get_muon_mu(state)["w2"]["a"], optax.MaskedNode)
    self.assertIsInstance(get_muon_mu(state)["w2"]["b"], optax.MaskedNode)

    # Test 5: prefix None and dim_nums
    params = {
        "w1": {"a": jnp.ones((2, 3)), "b": jnp.ones((2, 3))},
        "w2": {"a": jnp.ones((2, 3)), "b": jnp.ones((2, 3))},
    }
    dim_num = _muon.ShardedMuonDimensionNumbers()
    dim_nums = {"w1": dim_num, "w2": None}
    _, state = get_updates(params, dim_nums)
    state_structure = jax.tree.structure(get_muon_mu(state), is_leaf=lambda x: isinstance(x, optax.MaskedNode))
    self.assertEqual(state_structure, jax.tree.structure(params))
    self.assertNotIsInstance(get_muon_mu(state)["w1"]["a"], optax.MaskedNode)
    self.assertNotIsInstance(get_muon_mu(state)["w1"]["b"], optax.MaskedNode)
    self.assertIsInstance(get_muon_mu(state)["w2"]["a"], optax.MaskedNode)
    self.assertIsInstance(get_muon_mu(state)["w2"]["b"], optax.MaskedNode)

  def test_newton_schulz(self):
    """Test that Newton--Schulz orthogonalizes matrices accurately."""
    mat = jax.random.normal(jax.random.key(0), (4, 3), dtype=jnp.float32)
    ns_coeffs = jnp.array([2.0, -1.5, 0.5])

    if jax.default_backend() in ("tpu", "proxy"):
      atol, rtol = 1e-2, 1e-2
    else:
      atol, rtol = 1e-5, 1e-5

    precond_fn = _muon.get_precond_fn("frobenius", 1e-12)
    ns_step_fn = _muon.NS_ITERATORS["frobenius"]

    mat_orth = _muon.orthogonalize(
        mat,
        ns_coeffs,
        ns_steps=20,
        precond_fn=precond_fn,
        ns_step_fn=ns_step_fn,
        dim_nums=_muon.ShardedMuonDimensionNumbers(0, 1),
    )

    gram = mat_orth.T @ mat_orth
    msg = f"Newton–Schulz did not orthogonalize accurately.\nGram:\n{gram}"
    np.testing.assert_allclose(
        gram,
        jnp.eye(mat.shape[1]),
        atol=atol,
        rtol=rtol,
        err_msg=msg,
    )

  @parameterized.named_parameters(
      ("standard_square", "frobenius", (100, 100)),
      ("standard_tall", "frobenius", (100, 50)),
      ("standard_wide", "frobenius", (50, 100)),
      ("aol_square", "aol", (100, 100)),
      ("aol_tall", "aol", (100, 50)),
      ("aol_wide", "aol", (50, 100)),
  )
  def test_muon_orthogonalization_modes(self, preconditioning, shape):
    """Tests that Muon runs and produces near-orthogonal updates."""
    key = jax.random.key(42)
    params = {"w": jax.random.normal(key, shape)}

    # Use LR=1.0 and no weight decay to inspect the raw orthogonalization.
    opt = _muon.muon(learning_rate=1.0, weight_decay=0.0, preconditioning=preconditioning)
    state = opt.init(params)
    updates, _ = opt.update(params, state, params=params)

    # Check shape preservation
    self.assertEqual(updates["w"].shape, shape)

    # Check Near-Orthogonality (Spectral Norm Constraint)
    if shape[0] == shape[1]:
      s = jnp.linalg.svd(updates["w"], compute_uv=False)
      max_s = jnp.max(s)
      min_s = jnp.min(s)
      self.assertLess(max_s, 2.0, msg=f"Max singular value {max_s} too high")
      self.assertGreater(min_s, 0.1, msg=f"Min singular value {min_s} too low")

  def test_aol_numerical_difference(self):
    """Ensures that AOL=True produces different updates than Standard Muon."""
    params = {"w": jnp.eye(8) * 2.0}

    def _get_updates(preconditioning, **kwargs):
      opt = _muon.muon(learning_rate=0.1, preconditioning=preconditioning, **kwargs)
      updates, _ = opt.update(params, opt.init(params), params)
      for leaf in jax.tree_util.tree_leaves(updates):
        self.assertFalse(jnp.isnan(leaf).any(), f"Found NaN values in {preconditioning}")
      return updates

    u_std = _get_updates("frobenius")
    u_aol = _get_updates("aol", ns_coeffs="dion")
    u_schatten = _get_updates("schatten", ns_coeffs="dion")

    with self.assertRaises(AssertionError, msg="AOL should differ from Frobenius and Schatten"):
      chex.assert_trees_all_close(u_std, u_aol)
      chex.assert_trees_all_close(u_schatten, u_aol)

  @parameterized.named_parameters(("frobenius", "frobenius"), ("aol", "aol"), ("schatten", "schatten"))
  def test_orthogonality(self, preconditioning):
    """Ensures that updates satisfy approximate orthogonality (U^T U ≈ I)."""
    params = {"w": jnp.eye(8) * 2.0}
    opt = _muon.muon(learning_rate=0.1, preconditioning=preconditioning)
    updates, _ = opt.update(params, opt.init(params), params)
    w_update = updates["w"]

    for leaf in jax.tree_util.tree_leaves(updates):
      self.assertFalse(jnp.isnan(leaf).any(), "Found NaN values in updates")

    # Check Orthogonality
    gram = jnp.dot(w_update.T, w_update)
    gram = gram / jnp.max(gram)
    ortho_error = jnp.linalg.norm(gram - jnp.eye(gram.shape[0]))
    tol = 1e-2 if jax.default_backend() in ("tpu", "proxy") else 1e-3
    self.assertLess(ortho_error, tol, f"Orthogonality error too high: {ortho_error}")

  @parameterized.parameters(True, False)
  def test_use_all_to_all_option(self, use_all_to_all):
    """Ensures use_all_to_all option runs cleanly on multi-dimensional tensors."""
    key = jax.random.key(0)
    devices = jax.devices()
    if len(devices) >= 2:
      mesh = jax.sharding.Mesh(np.array(devices[:2]).reshape(2, 1), axis_names=("x", "y"))
      sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", None, None, None))
      w = jax.device_put(jax.random.normal(key, (2, 3, 4, 5)), sharding)
      dim_nums = _muon.ShardedMuonDimensionNumbers(reduction_axis=2, output_axis=3, sharding=sharding)
    else:
      w = jax.random.normal(key, (2, 3, 4, 5))
      dim_nums = _muon.ShardedMuonDimensionNumbers(reduction_axis=2, output_axis=3)

    params = {"w": w}
    opt = _muon.muon(
        learning_rate=0.1,
        muon_weight_dimension_numbers={"w": dim_nums},
        use_all_to_all=use_all_to_all,
    )
    state = opt.init(params)

    @jax.jit
    def step(p, s):
      return opt.update(p, s, p)

    updates, _ = step(params, state)
    self.assertEqual(updates["w"].shape, (2, 3, 4, 5))
    self.assertFalse(jnp.isnan(updates["w"]).any())
    self.assertFalse(jnp.isinf(updates["w"]).any())

  def test_ns_coeffs_schedule_slicing(self):
    """Passing more coeffs than ns_steps should slice the trailing ns_steps."""
    params = {"w": jnp.ones((4, 4))}
    coeffs_12 = jnp.ones((12, 3))
    opt = _muon.scale_by_muon(ns_coeffs=coeffs_12, ns_steps=10)
    state = opt.init(params)
    self.assertEqual(state.ns_coeffs.shape, (10, 3))

  def test_ns_coeffs_insufficient_raises(self):
    """Passing fewer coeffs than ns_steps must raise ValueError."""
    params = {"w": jnp.ones((4, 4))}
    coeffs_3 = jnp.ones((3, 3))
    opt = _muon.scale_by_muon(ns_coeffs=coeffs_3, ns_steps=5)
    with self.assertRaisesRegex(ValueError, "Not enough coeffs to perform 5 steps"):
      opt.init(params)

  @parameterized.parameters(
      (jnp.bfloat16, jnp.float32, jnp.float32),
      (jnp.bfloat16, "float32", jnp.float32),
      (jnp.float32, jnp.bfloat16, jnp.bfloat16),
      (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16),
      (jnp.bfloat16, None, None),
  )
  def test_mu_dtype_init_and_buffer_donation(self, param_dtype, mu_dtype, expected_mu_dtype):
    """Momentum buffer is initialized in mu_dtype and stays compatible with donate_argnums=0."""
    if expected_mu_dtype is None:
      expected_mu_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    params = {"w": jnp.ones((4, 4), dtype=param_dtype)}
    grads = {"w": jnp.full((4, 4), 0.5, dtype=param_dtype)}
    opt = _muon.scale_by_muon(mu_dtype=mu_dtype, ns_steps=1, use_all_to_all=False)
    state = opt.init(params)
    self.assertEqual(state.mu["w"].dtype, expected_mu_dtype)
    init_dtypes = jax.tree.map(lambda x: x.dtype, state)

    step = jax.jit(lambda opt_state, g, p: opt.update(g, opt_state, p), donate_argnums=0)
    updates, next_state = step(state, grads, params)
    self.assertEqual(next_state.mu["w"].dtype, expected_mu_dtype)
    self.assertEqual(jax.tree.map(lambda x: x.dtype, next_state), init_dtypes)
    self.assertTrue(jnp.all(jnp.isfinite(updates["w"])))

  def test_split_output_chunks_validation(self):
    """Validates split_output_chunks preconditions on rank, divisibility, and count."""
    w = jnp.ones((4, 8, 10))
    for bad_chunks in (0, -1, True, 2.0):
      bad_dn = _muon.ShardedMuonDimensionNumbers(
          reduction_axis=-2, output_axis=-1, split_output_chunks=bad_chunks  # type: ignore[arg-type]
      )
      with self.assertRaisesRegex(ValueError, "split_output_chunks must be an int >= 1"):
        _muon.orthogonalize(
            w,
            ns_coeffs=jnp.asarray((3.4445, -4.7750, 2.0315)),
            ns_steps=1,
            precond_fn=_muon.get_precond_fn("frobenius"),
            ns_step_fn=_muon.NS_ITERATORS["frobenius"],
            dim_nums=bad_dn,
        )
      with self.assertRaisesRegex(ValueError, "split_output_chunks must be an int >= 1"):
        tx = _muon.scale_by_muon(weight_dimension_numbers={"w": bad_dn})
        tx.update({"w": w}, tx.init({"w": w}), {"w": w})
      with self.assertRaisesRegex(ValueError, "split_output_chunks must be an int >= 1"):
        get_updates({"w": w}, {"w": bad_dn})
    with self.assertRaisesRegex(ValueError, "not divisible by split_output_chunks=3"):
      get_updates(
          {"w": w},
          {"w": _muon.ShardedMuonDimensionNumbers(reduction_axis=-2, output_axis=-1, split_output_chunks=3)},
      )
    with self.assertRaisesRegex(ValueError, "requires a single output_axis"):
      get_updates(
          {"w": jnp.ones((2, 4, 6))},
          {"w": _muon.ShardedMuonDimensionNumbers(reduction_axis=0, output_axis=(1, 2), split_output_chunks=2)},
      )

  @parameterized.product(
      shape=((4, 8, 12), (4, 2, 8, 12)),
      consistent_rms=(None, 0.2),
      adaptive=(False, True),
      use_all_to_all=(True, False),
  )
  def test_split_output_chunks_matches_separate_projections(self, shape, consistent_rms, adaptive, use_all_to_all):
    """split_output_chunks=2 matches orthogonalizing and scaling [w0 | w1] as two independent leaves."""
    k1, k2, k3 = jax.random.split(jax.random.key(17), 3)
    w = jax.random.normal(k1, shape, dtype=jnp.float32)
    g_step0 = jax.random.normal(k2, shape, dtype=jnp.float32)
    g_step1 = jax.random.normal(k3, shape, dtype=jnp.float32)
    half = shape[-1] // 2

    fused_dim_nums = {
        "w": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), split_output_chunks=2)
    }
    unfused_dim_nums = {
        "w0": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,)),
        "w1": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,)),
    }
    naive_dim_nums = {
        "w": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), split_output_chunks=1)
    }

    common_kwargs = {
        "learning_rate": 1e-2,
        "consistent_rms": consistent_rms,
        "adaptive": adaptive,
        "use_all_to_all": use_all_to_all,
        "weight_decay": 0.05,
    }
    opt_fused = _muon.muon(muon_weight_dimension_numbers=fused_dim_nums, **common_kwargs)
    opt_unfused = _muon.muon(muon_weight_dimension_numbers=unfused_dim_nums, **common_kwargs)
    opt_naive = _muon.muon(muon_weight_dimension_numbers=naive_dim_nums, **common_kwargs)

    p_fused = {"w": w}
    p_unfused = {"w0": w[..., :half], "w1": w[..., half:]}
    s_fused = opt_fused.init(p_fused)
    s_unfused = opt_unfused.init(p_unfused)
    s_naive = opt_naive.init(p_fused)

    u_naive, _ = opt_naive.update({"w": g_step0}, s_naive, p_fused)

    for step_idx, g in enumerate((g_step0, g_step1)):
      u_fused, s_fused = opt_fused.update({"w": g}, s_fused, p_fused)
      u_unfused, s_unfused = opt_unfused.update({"w0": g[..., :half], "w1": g[..., half:]}, s_unfused, p_unfused)
      expected = jnp.concatenate([u_unfused["w0"], u_unfused["w1"]], axis=-1)
      np.testing.assert_allclose(u_fused["w"], expected, rtol=1e-5, atol=1e-5)
      if step_idx == 0:
        self.assertGreater(float(jnp.max(jnp.abs(u_fused["w"] - u_naive["w"]))), 1e-3)
      p_fused = optax.apply_updates(p_fused, u_fused)
      p_unfused = optax.apply_updates(p_unfused, u_unfused)

  @parameterized.product(
      explicit_axes=(False, True),
      tp_size=(1, 2),
      use_all_to_all=(True, False),
  )
  def test_split_output_chunks_sharded_meshes(self, explicit_axes, tp_size, use_all_to_all):
    """Verifies split_output_chunks=2 across size-1 and size-2 output mesh axes (Auto and Explicit)."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for sharded Muon mesh tests.")

    axis_type = jax.sharding.AxisType.Explicit if explicit_axes else jax.sharding.AxisType.Auto
    if tp_size == 1:
      mesh = jax.sharding.Mesh(
          np.array(devices[:4]).reshape((2, 2, 1)),
          axis_names=("expert", "fsdp", "tensor"),
          axis_types=(axis_type, axis_type, axis_type),
      )
      pspec = jax.sharding.PartitionSpec("expert", "fsdp", "tensor")
    else:
      mesh = jax.sharding.Mesh(
          np.array(devices[:4]).reshape((2, 2)),
          axis_names=("expert", "tensor"),
          axis_types=(axis_type, axis_type),
      )
      pspec = jax.sharding.PartitionSpec("expert", None, "tensor")

    sharding = jax.sharding.NamedSharding(mesh, pspec)
    k1, k2 = jax.random.split(jax.random.key(29))
    w_host = jax.random.normal(k1, (4, 8, 12), dtype=jnp.float32)
    g_host = jax.random.normal(k2, (4, 8, 12), dtype=jnp.float32)

    w_fused = jax.device_put(w_host, sharding)
    g_fused = jax.device_put(g_host, sharding)
    w0 = jax.device_put(w_host[..., :6], sharding)
    w1 = jax.device_put(w_host[..., 6:], sharding)
    g0 = jax.device_put(g_host[..., :6], sharding)
    g1 = jax.device_put(g_host[..., 6:], sharding)

    for adaptive in (False, True):
      opt_fused = _muon.muon(
          learning_rate=1e-2,
          consistent_rms=0.2,
          adaptive=adaptive,
          use_all_to_all=use_all_to_all,
          muon_weight_dimension_numbers={
              "w": _muon.ShardedMuonDimensionNumbers(
                  reduction_axis=(-2,),
                  output_axis=(-1,),
                  sharding=sharding,
                  split_output_chunks=2,
              )
          },
      )
      opt_unfused = _muon.muon(
          learning_rate=1e-2,
          consistent_rms=0.2,
          adaptive=adaptive,
          use_all_to_all=use_all_to_all,
          muon_weight_dimension_numbers={
              "w0": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), sharding=sharding),
              "w1": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), sharding=sharding),
          },
      )

      with jax.set_mesh(mesh):
        s_fused = opt_fused.init({"w": w_fused})
        s_unfused = opt_unfused.init({"w0": w0, "w1": w1})
        u_fused, _ = jax.jit(lambda g, s, p, o=opt_fused: o.update(g, s, p))({"w": g_fused}, s_fused, {"w": w_fused})
        u_unfused, _ = jax.jit(lambda g, s, p, o=opt_unfused: o.update(g, s, p))(
            {"w0": g0, "w1": g1}, s_unfused, {"w0": w0, "w1": w1}
        )

      self.assertEqual(u_fused["w"].sharding, sharding)
      u_fused_host = np.asarray(jax.device_get(u_fused["w"]))
      u0_host = np.asarray(jax.device_get(u_unfused["w0"]))
      u1_host = np.asarray(jax.device_get(u_unfused["w1"]))
      np.testing.assert_allclose(u_fused_host, np.concatenate([u0_host, u1_host], axis=-1), rtol=1e-5, atol=1e-5)

  @parameterized.product(
      explicit_axes=[False, True],
      num_experts=[1, 2, 4],
      matrix_shape=[(16, 8), (8, 16)],
  )
  def test_split_output_chunks_unscanned_fsdp_gt_chunks_skips_padding(self, explicit_axes, num_experts, matrix_shape):
    """Unscanned MoE `wi` with `split_output_chunks=2` and `fsdp=4` avoids padding and replicates once."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for sharded Muon mesh tests.")

    k_dim, n_dim = matrix_shape
    axis_type = jax.sharding.AxisType.Explicit if explicit_axes else jax.sharding.AxisType.Auto
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]).reshape((1, 4, 1)),
        axis_names=("expert", "fsdp", "tensor"),
        axis_types=(axis_type, axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("expert", "fsdp", "tensor"))
    k1, k2 = jax.random.split(jax.random.key(31))
    w_host = jax.random.normal(k1, (num_experts, k_dim, 2 * n_dim), dtype=jnp.float32)
    g_host = jax.random.normal(k2, (num_experts, k_dim, 2 * n_dim), dtype=jnp.float32)

    w_fused = jax.device_put(w_host, sharding)
    g_fused = jax.device_put(g_host, sharding)
    w0 = jax.device_put(w_host[..., :n_dim], sharding)
    w1 = jax.device_put(w_host[..., n_dim:], sharding)
    g0 = jax.device_put(g_host[..., :n_dim], sharding)
    g1 = jax.device_put(g_host[..., n_dim:], sharding)

    opt_fused = _muon.muon(
        learning_rate=1e-2,
        consistent_rms=0.2,
        use_all_to_all=True,
        muon_weight_dimension_numbers={
            "w": _muon.ShardedMuonDimensionNumbers(
                reduction_axis=(-2,),
                output_axis=(-1,),
                sharding=sharding,
                split_output_chunks=2,
            )
        },
    )
    opt_unfused = _muon.muon(
        learning_rate=1e-2,
        consistent_rms=0.2,
        use_all_to_all=True,
        muon_weight_dimension_numbers={
            "w0": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), sharding=sharding),
            "w1": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), sharding=sharding),
        },
    )

    with jax.set_mesh(mesh):
      s_fused = opt_fused.init({"w": w_fused})
      s_unfused = opt_unfused.init({"w0": w0, "w1": w1})
      jitted_fused = jax.jit(opt_fused.update)
      lowered_fused = jitted_fused.lower({"w": g_fused}, s_fused, {"w": w_fused})
      hlo_text = lowered_fused.as_text()
      self.assertNotIn("concatenate", hlo_text)
      self.assertNotIn("stablehlo.pad", hlo_text)
      if num_experts == 1:
        compiled_hlo = lowered_fused.compile().as_text()
        all_gather_count = len(re.findall(r"=\s*[^\n]*\ball-gather\(", compiled_hlo))
        all_reduce_count = len(re.findall(r"=\s*[^\n]*\ball-reduce\(", compiled_hlo))
        self.assertEqual(all_gather_count, 1, msg=compiled_hlo)
        self.assertEqual(all_reduce_count, 0, msg=compiled_hlo)
      u_fused, _ = jitted_fused({"w": g_fused}, s_fused, {"w": w_fused})
      u_unfused, _ = jax.jit(opt_unfused.update)({"w0": g0, "w1": g1}, s_unfused, {"w0": w0, "w1": w1})

    self.assertEqual(u_fused["w"].sharding, sharding)
    u_fused_host = np.asarray(jax.device_get(u_fused["w"]))
    u0_host = np.asarray(jax.device_get(u_unfused["w0"]))
    u1_host = np.asarray(jax.device_get(u_unfused["w1"]))
    np.testing.assert_allclose(u_fused_host, np.concatenate([u0_host, u1_host], axis=-1), rtol=1e-5, atol=1e-5)

  @parameterized.product(explicit_axes=[False, True], matrix_shape=[(16, 8), (8, 16)])
  def test_split_output_chunks_unscanned_fsdp_gt_chunks_spectral(self, explicit_axes, matrix_shape):
    """Single-local-expert replication supports spectral preconditioning (SVD) under Auto and Explicit sharding."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for sharded Muon mesh tests.")

    k_dim, n_dim = matrix_shape
    axis_type = jax.sharding.AxisType.Explicit if explicit_axes else jax.sharding.AxisType.Auto
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]).reshape((1, 4, 1)),
        axis_names=("expert", "fsdp", "tensor"),
        axis_types=(axis_type, axis_type, axis_type),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("expert", "fsdp", "tensor"))
    k1, k2 = jax.random.split(jax.random.key(37))
    w_host = jax.random.normal(k1, (1, k_dim, 2 * n_dim), dtype=jnp.float32)
    g_host = jax.random.normal(k2, (1, k_dim, 2 * n_dim), dtype=jnp.float32)

    w_fused = jax.device_put(w_host, sharding)
    g_fused = jax.device_put(g_host, sharding)
    w0 = jax.device_put(w_host[..., :n_dim], sharding)
    w1 = jax.device_put(w_host[..., n_dim:], sharding)
    g0 = jax.device_put(g_host[..., :n_dim], sharding)
    g1 = jax.device_put(g_host[..., n_dim:], sharding)

    opt_fused = _muon.muon(
        learning_rate=1e-2,
        consistent_rms=0.2,
        preconditioning="spectral",
        use_all_to_all=True,
        muon_weight_dimension_numbers={
            "w": _muon.ShardedMuonDimensionNumbers(
                reduction_axis=(-2,),
                output_axis=(-1,),
                sharding=sharding,
                split_output_chunks=2,
            )
        },
    )
    opt_unfused = _muon.muon(
        learning_rate=1e-2,
        consistent_rms=0.2,
        preconditioning="spectral",
        use_all_to_all=True,
        muon_weight_dimension_numbers={
            "w0": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), sharding=sharding),
            "w1": _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), sharding=sharding),
        },
    )

    with jax.set_mesh(mesh):
      s_fused = opt_fused.init({"w": w_fused})
      s_unfused = opt_unfused.init({"w0": w0, "w1": w1})
      u_fused, _ = jax.jit(opt_fused.update)({"w": g_fused}, s_fused, {"w": w_fused})
      u_unfused, _ = jax.jit(opt_unfused.update)({"w0": g0, "w1": g1}, s_unfused, {"w0": w0, "w1": w1})

    self.assertEqual(u_fused["w"].sharding, sharding)
    u_fused_host = np.asarray(jax.device_get(u_fused["w"]))
    u0_host = np.asarray(jax.device_get(u_unfused["w0"]))
    u1_host = np.asarray(jax.device_get(u_unfused["w1"]))
    np.testing.assert_allclose(u_fused_host, np.concatenate([u0_host, u1_host], axis=-1), rtol=1e-5, atol=1e-5)

  def test_adaptive_dual_norm_preserves_masked_nodes(self):
    """adaptive=True skips optax.MaskedNode leaves when wrapped in optax.masked."""
    params = {"w": jnp.ones((2, 8, 12), dtype=jnp.float32), "frozen": jnp.ones((4,), dtype=jnp.float32)}
    grads = {
        "w": jax.random.normal(jax.random.key(41), (2, 8, 12), dtype=jnp.float32),
        "frozen": jnp.full((4,), 3.0, dtype=jnp.float32),
    }
    dn = _muon.ShardedMuonDimensionNumbers(reduction_axis=(-2,), output_axis=(-1,), split_output_chunks=2)
    tx = optax.masked(
        _muon.scale_by_muon(adaptive=True, weight_dimension_numbers={"w": dn, "frozen": None}),
        mask={"w": True, "frozen": False},
    )
    state = tx.init(params)
    updates, _ = tx.update(grads, state, params)
    np.testing.assert_array_equal(updates["frozen"], grads["frozen"])
    self.assertEqual(updates["w"].shape, grads["w"].shape)

  @parameterized.product(
      explicit_axes=(False, True),
      mesh_shape=((2, 2), (1, 4), (4, 1)),
      use_all_to_all=(True, False),
  )
  def test_per_head_split_output_chunks_tp_sharded(self, explicit_axes, mesh_shape, use_all_to_all):
    """Verifies multi-head split_output_chunks=8 matches separate per-head matrices across FSDP+TP meshes."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for sharded Muon mesh tests.")

    fsdp_sz, tp_sz = mesh_shape
    axis_type = jax.sharding.AxisType.Explicit if explicit_axes else jax.sharding.AxisType.Auto
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]).reshape((fsdp_sz, tp_sz)),
        axis_names=("fsdp", "tensor"),
        axis_types=(axis_type, axis_type),
    )
    num_heads, head_dim, in_dim = 8, 6, 16
    sharding_flat = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "tensor"))
    sharding_head = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "tensor", None))

    k1, k2 = jax.random.split(jax.random.key(73))
    w_host = jax.random.normal(k1, (in_dim, num_heads * head_dim), dtype=jnp.float32)
    g_host = jax.random.normal(k2, (in_dim, num_heads * head_dim), dtype=jnp.float32)

    w_flat = jax.device_put(w_host, sharding_flat)
    g_flat = jax.device_put(g_host, sharding_flat)
    w_3d = jax.device_put(w_host.reshape(in_dim, num_heads, head_dim), sharding_head)
    g_3d = jax.device_put(g_host.reshape(in_dim, num_heads, head_dim), sharding_head)

    opt_flat = _muon.muon(
        learning_rate=1e-2,
        consistent_rms=0.2,
        use_all_to_all=use_all_to_all,
        muon_weight_dimension_numbers={
            "w": _muon.ShardedMuonDimensionNumbers(
                reduction_axis=(0,),
                output_axis=(-1,),
                sharding=sharding_flat,
                split_output_chunks=num_heads,
            )
        },
    )
    opt_3d = _muon.muon(
        learning_rate=1e-2,
        consistent_rms=0.2,
        use_all_to_all=use_all_to_all,
        muon_weight_dimension_numbers={
            "w": _muon.ShardedMuonDimensionNumbers(
                reduction_axis=(0,),
                output_axis=(-1,),
                sharding=sharding_head,
                split_output_chunks=1,
            )
        },
    )

    with jax.set_mesh(mesh):
      s_flat = opt_flat.init({"w": w_flat})
      s_3d = opt_3d.init({"w": w_3d})
      jitted_flat = jax.jit(opt_flat.update)
      if mesh_shape == (1, 4):
        hlo_text = jitted_flat.lower({"w": g_flat}, s_flat, {"w": w_flat}).compile().as_text()
        for collective in ("all-gather", "all-reduce", "reduce-scatter", "all-to-all", "collective-permute"):
          self.assertNotIn(collective, hlo_text)
      u_flat, _ = jitted_flat({"w": g_flat}, s_flat, {"w": w_flat})
      u_3d, _ = jax.jit(opt_3d.update)({"w": g_3d}, s_3d, {"w": w_3d})

    self.assertEqual(u_flat["w"].sharding, sharding_flat)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(u_flat["w"])),
        np.asarray(jax.device_get(u_3d["w"])).reshape(in_dim, num_heads * head_dim),
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.product(
      explicit_axes=(False, True),
      num_heads=(8, 6, 2),
  )
  def test_per_head_split_output_chunks_adaptive_and_non_divisible(self, explicit_axes, num_heads):
    """Covers scale_by_dual_norm (adaptive=True) and single batched NS for both k % out_shards == 0 and != 0."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for sharded Muon mesh tests.")

    axis_type = jax.sharding.AxisType.Explicit if explicit_axes else jax.sharding.AxisType.Auto
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]).reshape((1, 4)),
        axis_names=("fsdp", "tensor"),
        axis_types=(axis_type, axis_type),
    )
    head_dim, in_dim = 8, 16
    sharding_flat = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "tensor"))
    sharding_3d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, None))

    k1, k2 = jax.random.split(jax.random.key(91))
    w_host = jax.random.normal(k1, (in_dim, num_heads * head_dim), dtype=jnp.float32)
    g_host = jax.random.normal(k2, (in_dim, num_heads * head_dim), dtype=jnp.float32)

    w_flat = jax.device_put(w_host, sharding_flat)
    g_flat = jax.device_put(g_host, sharding_flat)
    w_3d = jax.device_put(w_host.reshape(in_dim, num_heads, head_dim), sharding_3d)
    g_3d = jax.device_put(g_host.reshape(in_dim, num_heads, head_dim), sharding_3d)

    opt_flat = _muon.scale_by_muon(
        adaptive=True,
        weight_dimension_numbers={
            "w": _muon.ShardedMuonDimensionNumbers(
                reduction_axis=(0,),
                output_axis=(-1,),
                sharding=sharding_flat,
                split_output_chunks=num_heads,
            )
        },
    )
    opt_ref_head = _muon.scale_by_muon(
        adaptive=True,
        weight_dimension_numbers={
            "w": _muon.ShardedMuonDimensionNumbers(
                reduction_axis=(0,),
                output_axis=(-1,),
                sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)),
                split_output_chunks=1,
            )
        },
    )

    with jax.set_mesh(mesh):
      s_flat = opt_flat.init({"w": w_flat})
      jitted_flat = jax.jit(opt_flat.update)
      if num_heads == 6:
        # Non-divisible k=6 on TP=4 must run a single batched NS pass (not 6 unrolled chunk loops).
        hlo_text = jitted_flat.lower({"w": g_flat}, s_flat, {"w": w_flat}).compile().as_text()
        self.assertLessEqual(hlo_text.count("= dot("), 20)
      u_flat, _ = jitted_flat({"w": g_flat}, s_flat, {"w": w_flat})
      expected_heads = []
      for h in range(num_heads):
        w_h = jax.device_put(w_3d[:, h, :], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)))
        g_h = jax.device_put(g_3d[:, h, :], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)))
        s_h = opt_ref_head.init({"w": w_h})
        u_h, _ = jax.jit(opt_ref_head.update)({"w": g_h}, s_h, {"w": w_h})
        expected_heads.append(np.asarray(jax.device_get(u_h["w"])))

    self.assertEqual(u_flat["w"].sharding, sharding_flat)
    expected = np.stack(expected_heads, axis=1).reshape(in_dim, num_heads * head_dim)
    # adaptive=True scales updates by ||g||_dual (~30-40), amplifying ~1e-6 float32 batched vs. single-head NS rounding.
    np.testing.assert_allclose(np.asarray(jax.device_get(u_flat["w"])), expected, rtol=1e-4, atol=1e-4)

  def test_hollow_fp8_newton_schulz_accuracy_and_default(self):
    """Hollow-diagonal FP8 NS leaves default unchanged, emits FP8 without gather, and matches BF16."""
    rng = np.random.default_rng(0)
    m, n = 64, 128
    u_mat, _ = np.linalg.qr(rng.standard_normal((m, m), dtype=np.float32), mode="reduced")
    v_mat, _ = np.linalg.qr(rng.standard_normal((n, m), dtype=np.float32), mode="reduced")
    coeffs_10 = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2

    opt_default = _muon.scale_by_muon(ns_coeffs=coeffs_10, ns_steps=10, mu_dtype=jnp.bfloat16)
    opt_zero = _muon.scale_by_muon(ns_coeffs=coeffs_10, ns_steps=10, mu_dtype=jnp.bfloat16, ns_fp8_steps=0)
    opt_fp8 = _muon.scale_by_muon(ns_coeffs=coeffs_10, ns_steps=10, mu_dtype=jnp.bfloat16, ns_fp8_steps=8)
    jitted_default, jitted_zero, jitted_fp8 = (
        jax.jit(opt_default.update),
        jax.jit(opt_zero.update),
        jax.jit(opt_fp8.update),
    )

    spectral_cases = (
        ("ill_cond_1e3", np.geomspace(1.0, 1e-3, m, dtype=np.float32), False),
        ("power_law", (np.arange(m, dtype=np.float32) + 1.0) ** (-0.5), True),
    )
    for label, s_vals, check_cos in spectral_cases:
      params = {"w": jnp.asarray((u_mat * s_vals[None, :]) @ v_mat.T, dtype=jnp.bfloat16)}
      u_default, _ = jitted_default(params, opt_default.init(params), params)
      u_zero, _ = jitted_zero(params, opt_zero.init(params), params)
      np.testing.assert_array_equal(np.asarray(u_default["w"]), np.asarray(u_zero["w"]))

      s_fp8 = opt_fp8.init(params)
      if label == "ill_cond_1e3":
        compiled_hlo = jitted_fp8.lower(params, s_fp8, params).compile().as_text()
        self.assertIn("f8e4m3fn", compiled_hlo)
        self.assertNotIn("gather(", compiled_hlo)
        self.assertNotIn("scatter(", compiled_hlo)

      u_fp8, _ = jitted_fp8(params, s_fp8, params)
      out_bf16 = np.asarray(u_default["w"], dtype=np.float32)
      out_fp8 = np.asarray(u_fp8["w"], dtype=np.float32)
      self.assertEqual(u_fp8["w"].dtype, jnp.bfloat16)
      self.assertTrue(np.all(np.isfinite(out_fp8)), msg=f"{label} produced non-finite output")
      # Negative control: FP8 path must diverge slightly from BF16 rather than bypassing FP8.
      self.assertGreater(float(np.max(np.abs(out_fp8 - out_bf16))), 1e-4)

      orth_bf16 = float(np.linalg.norm(out_bf16 @ out_bf16.T - np.eye(m, dtype=np.float32)) / math.sqrt(m))
      orth_fp8 = float(np.linalg.norm(out_fp8 @ out_fp8.T - np.eye(m, dtype=np.float32)) / math.sqrt(m))
      self.assertLess(orth_fp8, 0.02, msg=f"{label} orth_fp8={orth_fp8}")
      self.assertLess(abs(orth_fp8 - orth_bf16), 0.01, msg=f"{label} orth diff={abs(orth_fp8 - orth_bf16)}")
      if check_cos:
        cos_bf16 = float(np.sum(out_fp8 * out_bf16) / (np.linalg.norm(out_fp8) * np.linalg.norm(out_bf16)))
        self.assertGreater(cos_bf16, 0.99, msg=f"{label} cos_bf16={cos_bf16}")

    with self.assertRaisesRegex(ValueError, "ns_fp8_steps must be an int >= 0"):
      _muon.scale_by_muon(ns_fp8_steps=-1)
    with self.assertRaisesRegex(ValueError, "ns_fp8_steps must be an int >= 0"):
      _muon.scale_by_muon(ns_fp8_steps=True)
    with self.assertRaisesRegex(ValueError, "only supported with 'frobenius' or 'spectral'"):
      _muon.scale_by_muon(preconditioning="aol", ns_fp8_steps=1)
    with self.assertRaisesRegex(ValueError, "only supported with 'frobenius' or 'spectral'"):
      _muon.scale_by_muon(preconditioning="schatten", ns_fp8_steps=1)
    with self.assertRaisesRegex(ValueError, "exceeds total Newton-Schulz steps"):
      _muon.scale_by_muon(ns_coeffs=coeffs_10, ns_steps=10, ns_fp8_steps=11)

  def test_hollow_fp8_newton_schulz_cauchy_and_outlier_stability(self):
    """Per-row/col E4M3 scaling stays finite and matches reference on Cauchy and outlier matrices."""
    coeffs_10 = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2
    opt_ref = _muon.scale_by_muon(ns_coeffs=coeffs_10, ns_steps=10, mu_dtype=jnp.float32, ns_fp8_steps=0)
    opt_bf16 = _muon.scale_by_muon(ns_coeffs=coeffs_10, ns_steps=10, mu_dtype=jnp.bfloat16, ns_fp8_steps=0)
    opt_fp8 = _muon.scale_by_muon(ns_coeffs=coeffs_10, ns_steps=10, mu_dtype=jnp.bfloat16, ns_fp8_steps=8)
    jitted_ref, jitted_bf16, jitted_fp8 = jax.jit(opt_ref.update), jax.jit(opt_bf16.update), jax.jit(opt_fp8.update)

    # Deterministic Cauchy shapes/seeds that diverge under per-matrix E4M3 scaling.
    for (m, n), seed in (((16, 1024), 9), ((128, 128), 102), ((256, 1024), 102)):
      w_bf16 = jnp.asarray(np.random.default_rng(seed).standard_cauchy((m, n)).astype(np.float32), dtype=jnp.bfloat16)
      p_ref, params = {"w": w_bf16.astype(jnp.float32)}, {"w": w_bf16}
      u_ref, _ = jitted_ref(p_ref, opt_ref.init(p_ref), p_ref)
      u_fp8, _ = jitted_fp8(params, opt_fp8.init(params), params)
      out_ref = np.asarray(u_ref["w"], dtype=np.float32)
      out_fp8 = np.asarray(u_fp8["w"], dtype=np.float32)
      self.assertTrue(np.all(np.isfinite(out_fp8)), msg=f"cauchy{(m, n)}#{seed} non-finite")
      self.assertGreater(float(np.max(np.abs(out_fp8 - out_ref))), 1e-4)
      gram = out_fp8 @ out_fp8.T
      sv_max = float(np.sqrt(max(0.0, np.linalg.eigvalsh(gram)[-1])))
      self.assertLess(sv_max, 1.5, msg=f"cauchy{(m, n)}#{seed} sv_max={sv_max}")
      orth_ref = float(np.linalg.norm(out_ref @ out_ref.T - np.eye(m, dtype=np.float32)) / math.sqrt(m))
      orth_fp8 = float(np.linalg.norm(gram - np.eye(m, dtype=np.float32)) / math.sqrt(m))
      self.assertLess(abs(orth_fp8 - orth_ref), 0.02, msg=f"cauchy{(m, n)}#{seed} orth {orth_fp8} vs {orth_ref}")

    rng = np.random.default_rng(1)
    m_out, n_out = 64, 128
    base = rng.standard_normal((m_out, n_out), dtype=np.float32)
    for label, idx in (
        ("single_entry_1000x", (0, 0)),
        ("row_outlier_1000x", (0, slice(None))),
        ("col_outlier_1000x", (slice(None), 0)),
    ):
      mat = base.copy()
      mat[idx] *= 1000.0
      params = {"w": jnp.asarray(mat, dtype=jnp.bfloat16)}
      u_bf16, _ = jitted_bf16(params, opt_bf16.init(params), params)
      u_fp8, _ = jitted_fp8(params, opt_fp8.init(params), params)
      out_bf16, out_fp8 = np.asarray(u_bf16["w"], dtype=np.float32), np.asarray(u_fp8["w"], dtype=np.float32)
      self.assertTrue(np.all(np.isfinite(out_fp8)), msg=f"{label} non-finite")
      orth_bf16 = float(np.linalg.norm(out_bf16 @ out_bf16.T - np.eye(m_out, dtype=np.float32)) / math.sqrt(m_out))
      orth_fp8 = float(np.linalg.norm(out_fp8 @ out_fp8.T - np.eye(m_out, dtype=np.float32)) / math.sqrt(m_out))
      self.assertLess(orth_fp8, 0.02, msg=f"{label} orth_fp8={orth_fp8}")
      self.assertLess(abs(orth_fp8 - orth_bf16), 0.01, msg=f"{label} orth diff={abs(orth_fp8 - orth_bf16)}")

    zero_row = rng.standard_normal((16, 64), dtype=np.float32)
    zero_row[0, :] = 0.0
    zero_col = rng.standard_normal((16, 64), dtype=np.float32)
    zero_col[:, 0] = 0.0
    cases = (("zero_row", zero_row), ("zero_col", zero_col), ("all_zero", np.zeros((16, 64), np.float32)))
    for label, mat in cases:
      params = {"w": jnp.asarray(mat, dtype=jnp.bfloat16)}
      out = np.asarray(jitted_fp8(params, opt_fp8.init(params), params)[0]["w"], dtype=np.float32)
      self.assertTrue(np.all(np.isfinite(out)), msg=f"{label} non-finite")
      if label == "all_zero":
        np.testing.assert_array_equal(out, 0.0)
      elif label == "zero_row":
        np.testing.assert_array_equal(out[0, :], 0.0)
        self.assertLess(float(np.linalg.norm(out[1:] @ out[1:].T - np.eye(15)) / math.sqrt(15)), 0.02)
      else:
        np.testing.assert_array_equal(out[:, 0], 0.0)
        self.assertLess(float(np.linalg.norm(out @ out.T - np.eye(16)) / 4.0), 0.02)

  def test_hollow_fp8_batched_matches_unbatched(self):
    """Batched 3D [E, m, n] FP8 Newton-Schulz matches unbatched 2D outputs bit-for-bit."""
    coeffs_arr = jnp.asarray([(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2, dtype=jnp.float32)
    x_bf16 = jnp.asarray(np.random.default_rng(7).standard_normal((3, 16, 32)).astype(np.float32), dtype=jnp.bfloat16)
    precond, ns_step = _muon.get_precond_fn("frobenius"), _muon.NS_ITERATORS["frobenius"]
    dn_batched = _muon.ShardedMuonDimensionNumbers(reduction_axis=2, output_axis=1)
    dn_single = _muon.ShardedMuonDimensionNumbers(reduction_axis=1, output_axis=0)
    u_batched = jax.jit(lambda x: _muon.orthogonalize(x, coeffs_arr, 10, precond, ns_step, dn_batched, ns_fp8_steps=8))(
        x_bf16
    )
    jitted_single = jax.jit(lambda x: _muon.orthogonalize(x, coeffs_arr, 10, precond, ns_step, dn_single, ns_fp8_steps=8))
    u_slices = jnp.stack([jitted_single(x_bf16[i]) for i in range(x_bf16.shape[0])], axis=0)
    np.testing.assert_array_equal(np.asarray(u_batched, dtype=np.float32), np.asarray(u_slices, dtype=np.float32))

  def test_hollow_fp8_explicit_sharding(self):
    """Hollow-diagonal FP8 Newton-Schulz preserves Explicit mesh sharding with and without all-to-all."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for Explicit sharding FP8 Muon test.")
    coeffs_10 = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2
    mesh = jax.sharding.Mesh(
        np.array(devices[:4]).reshape((2, 2)),
        axis_names=("fsdp", "tensor"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "fsdp", "tensor"))
    w_sharded = jax.device_put(
        jnp.asarray(np.random.default_rng(11).standard_normal((4, 16, 32)).astype(np.float32), dtype=jnp.bfloat16),
        sharding,
    )
    # Prevent XLA CPU from eliding bf16 rounding on unsharded mu_hat differently from sharded boundaries (ds_ep_test.py).
    exact_opts = {"xla_allow_excess_precision": False}
    outs = {}
    dn_ref = {"w": _muon.ShardedMuonDimensionNumbers(2, 1)}
    dn_sh = {"w": _muon.ShardedMuonDimensionNumbers(2, 1, sharding=sharding)}
    opt_ref = _muon.scale_by_muon(coeffs_10, 10, mu_dtype=jnp.bfloat16, ns_fp8_steps=8, weight_dimension_numbers=dn_ref)
    with jax.set_mesh(mesh):
      ref_out = self._run_w(opt_ref, jax.device_get(w_sharded), compiler_options=exact_opts)[1]
    for a2a in (True, False):
      opt_sh = _muon.scale_by_muon(
          coeffs_10, 10, mu_dtype=jnp.bfloat16, ns_fp8_steps=8, use_all_to_all=a2a, weight_dimension_numbers=dn_sh
      )
      with jax.set_mesh(mesh):
        got_sh, out_sh = self._run_w(opt_sh, w_sharded, compiler_options=exact_opts)
      self.assertEqual(got_sh, sharding)
      self.assertTrue(np.all(np.isfinite(out_sh)))
      np.testing.assert_allclose(out_sh, ref_out, rtol=1e-4, atol=1e-4)  # Covers cross-rank bf16 rounding.
      self.assertLess(max(float(np.linalg.norm(s @ s.T - np.eye(16)) / 4.0) for s in out_sh), 0.02)
      outs[a2a] = out_sh
    np.testing.assert_allclose(outs[True], outs[False], rtol=1e-4, atol=1e-4)

  @staticmethod
  def _run_w(opt, w, compiler_options=None, **extra):
    p = {"w": w, **extra}
    s = opt.init(p)
    fn = jax.jit(opt.update)
    u, _ = fn.lower(p, s, p).compile(compiler_options=compiler_options)(p, s, p) if compiler_options else fn(p, s, p)
    return u["w"].sharding, np.asarray(jax.device_get(u["w"]), dtype=np.float32)

  def test_hollow_fp8_tall_split_chunks_and_spectral(self):
    """Covers tall matrices (m > n), split_output_chunks > 1, and spectral preconditioning."""
    c10, rng = [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2, np.random.default_rng(3)
    opt_ref = _muon.scale_by_muon(c10, 10, mu_dtype=jnp.float32, ns_fp8_steps=0)
    opt_fp8 = _muon.scale_by_muon(c10, 10, mu_dtype=jnp.bfloat16, ns_fp8_steps=8)
    w_tall = jnp.asarray(rng.standard_normal((64, 32)), dtype=jnp.bfloat16)
    out_ref, out_tall = self._run_w(opt_ref, w_tall.astype(jnp.float32))[1], self._run_w(opt_fp8, w_tall)[1]
    self.assertGreater(float(np.max(np.abs(out_tall - out_ref))), 1e-4)
    self.assertLess(float(np.linalg.norm(out_tall.T @ out_tall - np.eye(32)) / math.sqrt(32)), 0.02)
    w_sp = jnp.asarray(rng.standard_normal((32, 128)), dtype=jnp.bfloat16)
    dn_sp = {"w": _muon.ShardedMuonDimensionNumbers(0, 1, split_output_chunks=2)}
    opt_split = _muon.scale_by_muon(c10, 10, mu_dtype=jnp.bfloat16, ns_fp8_steps=8, weight_dimension_numbers=dn_sp)
    ref_sp = np.hstack([self._run_w(opt_fp8, w_sp[:, :64])[1], self._run_w(opt_fp8, w_sp[:, 64:])[1]])
    np.testing.assert_array_equal(self._run_w(opt_split, w_sp)[1], ref_sp)
    w_spec = jnp.asarray(rng.standard_normal((32, 64)), dtype=jnp.float32)
    kw = {"mu_dtype": jnp.float32, "preconditioning": "spectral"}
    out_sp, out_sp0 = (self._run_w(_muon.scale_by_muon(c10, 10, ns_fp8_steps=k, **kw), w_spec)[1] for k in (8, 0))
    self.assertGreater(float(np.max(np.abs(out_sp - out_sp0))), 1e-4)
    self.assertLess(float(np.linalg.norm(out_sp @ out_sp.T - np.eye(32)) / math.sqrt(32)), 0.02)

  def test_hollow_fp8_auto_sharding_and_top_level_muon(self):
    """Covers top-level muon(), AxisType.Auto sharding, 1D ns_coeffs, and ns_fp8_steps == ns_steps."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for Auto sharding FP8 Muon test.")
    mesh = jax.sharding.Mesh(np.array(devices[:4]).reshape((2, 2)), ("fsdp", "tensor"), (jax.sharding.AxisType.Auto,) * 2)
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "fsdp", "tensor"))
    sh_repl = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, None))
    w_host = jnp.asarray(np.random.default_rng(13).standard_normal((4, 16, 32)), dtype=jnp.bfloat16)
    w_sh, w_repl = jax.device_put(w_host, sh), jax.device_put(w_host, sh_repl)

    def _opt(target_sh, fp8, a2a=True):
      dn = {"w": _muon.ShardedMuonDimensionNumbers(2, 1, sharding=target_sh), "b": None}
      kw = {"mu_dtype": jnp.bfloat16, "ns_fp8_steps": fp8, "use_all_to_all": a2a, "muon_weight_dimension_numbers": dn}
      return _muon.muon(1.0, (3.4445, -4.7750, 2.0315), 5, **kw)

    # Prevent XLA CPU from eliding bf16 rounding on unsharded mu_hat differently from sharded boundaries (ds_ep_test.py).
    exact_opts = {"xla_allow_excess_precision": False}
    b = jnp.ones((8,), dtype=jnp.bfloat16)
    run_kw = {"compiler_options": exact_opts, "b": b}
    with jax.set_mesh(mesh):
      for a2a in (True, False):
        got_sh, out_sh = self._run_w(_opt(sh, 5, a2a), w_sh, **run_kw)
        self.assertEqual(got_sh, sh)
        np.testing.assert_allclose(out_sh, self._run_w(_opt(sh_repl, 5, a2a), w_repl, **run_kw)[1], rtol=1e-4, atol=1e-4)
      self.assertGreater(float(np.max(np.abs(out_sh - self._run_w(_opt(sh_repl, 0), w_repl, **run_kw)[1]))), 1e-4)


if __name__ == "__main__":
  absltest.main()
