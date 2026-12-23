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

"""Tests for linears.py."""

import functools
import re
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.common.common_types import ShardMode
from maxtext.layers import linears, quantizations
from maxtext.configs import pyconfig
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


class UtilsTest(unittest.TestCase):
  """Tests for utility functions in linears.py."""

  def test_normalize_axes(self):
    self.assertEqual(linears.normalize_axes((1, 2), 4), (1, 2))
    self.assertEqual(linears.normalize_axes((-1, -2), 4), (3, 2))
    self.assertEqual(linears.normalize_axes((0, -1), 3), (0, 2))

  def test_canonicalize_tuple(self):
    self.assertEqual(linears.canonicalize_tuple(1), (1,))
    self.assertEqual(linears.canonicalize_tuple((1, 2)), (1, 2))
    self.assertEqual(linears.canonicalize_tuple([1, 2]), (1, 2))

  # pylint: disable=protected-access
  def test_convert_to_activation_function(self):
    lin_fn = linears._convert_to_activation_function("linear")
    x = jnp.array([1.0, 2.0])
    np.testing.assert_array_equal(lin_fn(x), x)

    relu_fn = linears._convert_to_activation_function("relu")
    x = jnp.array([-1.0, 2.0])
    np.testing.assert_array_equal(relu_fn(x), jnp.array([0.0, 2.0]))

    # Test with callable
    def dummy_fn(x):
      return x + 1

    self.assertEqual(linears._convert_to_activation_function(dummy_fn), dummy_fn)

    with self.assertRaises(ValueError):
      linears._convert_to_activation_function(123)


class DenseGeneralTest(unittest.TestCase):
  """Tests for DenseGeneral."""

  def setUp(self):
    super().setUp()
    self.rngs = nnx.Rngs(params=0)

  def test_basic_call(self):
    batch_size = 2
    in_features = 4
    out_features = 8

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        rngs=self.rngs,
    )

    inputs = jnp.ones((batch_size, in_features))
    outputs = layer(inputs)

    self.assertEqual(outputs.shape, (batch_size, out_features))

  def test_bias(self):
    batch_size = 2
    in_features = 4
    out_features = 8

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        use_bias=True,
        rngs=self.rngs,
    )

    inputs = jnp.ones((batch_size, in_features))
    outputs = layer(inputs)

    self.assertEqual(outputs.shape, (batch_size, out_features))
    self.assertIsNotNone(layer.bias)

  def test_slice_bounds(self):
    batch_size = 2
    in_features = 4
    n_heads = 2
    head_dim = 8

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=(n_heads, head_dim),
        use_bias=True,
        rngs=self.rngs,
    )

    inputs = jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_features))
    full_output = layer(inputs)

    slice1 = layer(inputs, slice_bounds=(0, 3))
    slice2 = layer(inputs, slice_bounds=(3, head_dim))

    self.assertEqual(slice1.shape, (batch_size, n_heads, 3))
    self.assertEqual(slice2.shape, (batch_size, n_heads, head_dim - 3))

    np.testing.assert_allclose(slice1, full_output[..., :3], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(slice2, full_output[..., 3:], rtol=1e-5, atol=1e-5)

  def test_slice_bounds_with_quantization(self):
    batch_size = 2
    in_features = 4
    n_heads = 2
    head_dim = 8

    mock_quant = MagicMock()
    mock_quant.quant_mode = None
    # Configure mock for ToNNX initialization
    mock_cls = mock_quant.dot_general_cls.return_value
    mock_instance = mock_cls.return_value
    mock_instance.init_with_output.return_value = (MagicMock(), {})
    mock_instance.apply.return_value = (MagicMock(), {})

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=(n_heads, head_dim),
        use_bias=True,
        quant=mock_quant,
        rngs=self.rngs,
    )

    inputs = jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_features))

    with self.assertRaisesRegex(ValueError, "sliced contraction is only supported when quant is None"):
      layer(inputs, slice_bounds=(0, 3))

  def test_slice_bounds_with_stateless_quantization_routes_to_quant_dot_general(self):
    batch_size = 2
    in_features = 4
    n_heads = 2
    head_dim = 8

    captured_shapes = []

    class _DummyStatelessQuant(quantizations.Quantization):
      """Minimal stateless quantization stub for testing sliced contractions."""

      quant_mode = "train"
      needs_apply_rngs = False

      @property
      def supports_sliced_contraction(self) -> bool:
        return True

      def dot_general_cls(self, mesh_axes=()):
        class _DotGeneral(nnx.Module):
          """Minimal dot_general stub recording RHS slice shapes."""

          def __call__(self, lhs, rhs, dimension_numbers, precision=None, preferred_element_type=None):  # pylint: disable=arguments-differ
            captured_shapes.append(rhs.shape)
            return jax.lax.dot_general(
                lhs,
                rhs,
                dimension_numbers=dimension_numbers,
                precision=precision,
                preferred_element_type=preferred_element_type,
            )

        return _DotGeneral

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=(n_heads, head_dim),
        use_bias=True,
        quant=_DummyStatelessQuant(),
        rngs=self.rngs,
    )
    inputs = jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_features))
    full_output = layer(inputs)
    captured_shapes.clear()
    slice1 = layer(inputs, slice_bounds=(0, 3))
    slice2 = layer(inputs, slice_bounds=(3, head_dim))

    self.assertEqual(captured_shapes, [(in_features, n_heads, 3), (in_features, n_heads, head_dim - 3)])
    np.testing.assert_allclose(slice1, full_output[..., :3], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(slice2, full_output[..., 3:], rtol=1e-5, atol=1e-5)

  def _capture_dispatched_kernel(self, layer, inputs):
    """Runs `layer` and returns the kernel handed to the dot_general dispatcher."""
    captured = {}

    def _spy(dispatched_inputs, kernel, *args, **kwargs):  # pylint: disable=unused-argument
      captured["kernel"] = kernel
      out_features = kernel.shape[-1] if hasattr(kernel, "shape") else layer.out_features_shape[-1]
      out_shape = dispatched_inputs.shape[:-1] + (out_features,)
      return jnp.zeros(out_shape, dispatched_inputs.dtype)

    with patch.object(linears, "_compute_dot_general_nnx", _spy):
      layer(inputs)

    return captured["kernel"]

  def test_quantized_kernel_cast_to_compute_dtype(self):
    """The kernel must reach the dispatcher at compute precision when quantizing.

    MaxText's default configuration stores weights in float32 but computes in
    bfloat16. AQT asserts that both dot_general operands share a dtype, so a
    float32 kernel paired with bfloat16 activations is a hard error.
    """
    batch_size, in_features, out_features = 2, 4, 8

    mock_quant = MagicMock()
    mock_quant.quant_mode = None
    mock_instance = mock_quant.dot_general_cls.return_value.return_value
    mock_instance.init_with_output.return_value = (MagicMock(), {})
    mock_instance.apply.return_value = (MagicMock(), {})

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        weight_dtype=jnp.float32,
        dtype=jnp.bfloat16,
        quant=mock_quant,
        rngs=self.rngs,
    )

    # The stored parameter keeps weight_dtype ...
    self.assertEqual(layer.kernel[...].dtype, jnp.float32)

    inputs = jnp.ones((batch_size, in_features), jnp.bfloat16)
    dispatched_kernel = self._capture_dispatched_kernel(layer, inputs)

    # ... but it is cast down to the compute dtype before dispatch.
    self.assertEqual(dispatched_kernel.dtype, jnp.bfloat16)

  def test_fp8_kernel_not_cast_before_dispatch(self):
    """FP8 weights stay quantized until the fused dequantization.

    Casting them early would defeat weight-only quantization: the all-gather
    would move upcast bytes and the companion scale could not be applied.
    """
    batch_size, in_features, out_features = 2, 4, 8

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        rngs=self.rngs,
    )

    inputs = jnp.ones((batch_size, in_features), jnp.bfloat16)
    dispatched_kernel = self._capture_dispatched_kernel(layer, inputs)

    self.assertEqual(dispatched_kernel.dtype, jnp.float8_e4m3fn)

  def test_wrapped_kernel_state_does_not_raise_ellipsis_keyerror(self):
    """Wrapped parameters (e.g. QLoRA/Qwix State) must not be indexed with Ellipsis or query .dtype."""
    batch_size, in_features, out_features = 2, 4, 8

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        rngs=self.rngs,
    )

    dummy_state = nnx.State({"array": {"qvalue": jnp.ones((in_features, out_features))}})
    layer.kernel = nnx.Param(dummy_state)

    inputs = jnp.ones((batch_size, in_features))
    # In real QLoRA execution, Qwix intercepts jnp.asarray to unbox the State into a QArray.
    # We simulate that interception here in isolation.
    with patch.object(linears.jnp, "asarray", side_effect=lambda x, dtype=None: x):
      dispatched_kernel = self._capture_dispatched_kernel(layer, inputs)
      self.assertEqual(dispatched_kernel, dummy_state)

    # Ensure _compute_dot_general_nnx does not query .dtype on State objects
    with patch.object(linears.lax, "dot_general", return_value=jnp.zeros((batch_size, out_features))) as mock_dg:
      out = linears._compute_dot_general_nnx(  # pylint: disable=protected-access
          inputs,
          dummy_state,
          axis=(-1,),
          contract_ind=(0,),
          matmul_precision="default",
          quant_dot_general=None,
          initializing=False,
      )
      self.assertEqual(out.shape, (batch_size, out_features))
      mock_dg.assert_called_once()
      self.assertIs(mock_dg.call_args[0][1], dummy_state)

  def test_slice_bounds_invalid(self):
    batch_size = 2
    in_features = 4
    n_heads = 2
    head_dim = 8

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=(n_heads, head_dim),
        use_bias=True,
        rngs=self.rngs,
    )

    inputs = jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_features))

    with self.assertRaisesRegex(ValueError, "slice_bounds .* must be valid and within"):
      layer(inputs, slice_bounds=(3, 2))

    with self.assertRaisesRegex(ValueError, "slice_bounds .* must be valid and within"):
      layer(inputs, slice_bounds=(-1, 4))

    with self.assertRaisesRegex(ValueError, "slice_bounds .* must be valid and within"):
      layer(inputs, slice_bounds=(0, 100))

  @staticmethod
  def _explicit_mesh():
    """A mesh whose axes carry their shardings in the type system.

    The flag only does anything under one of these -- that is where JAX puts a
    sharding barrier between the weight-gradient dot and its transpose -- so
    every test of the mechanism has to run inside one.
    """
    return jax.make_mesh((1, 1), ("fsdp", "tensor"), axis_types=(jax.sharding.AxisType.Explicit,) * 2)

  def _make_kernel_ordered_pair(self, in_features_shape, out_features_shape, axis=-1, use_bias=False):
    """Builds a default layer and a weight_grad_in_kernel_order twin sharing weights.

    Both store the kernel identically and share the RNG stream, which is exactly
    the property that makes the flag checkpoint-compatible.
    """
    kwargs = {
        "in_features_shape": in_features_shape,
        "out_features_shape": out_features_shape,
        "axis": axis,
        "use_bias": use_bias,
        "shard_mode": ShardMode.EXPLICIT,
    }
    default = linears.DenseGeneral(**kwargs, rngs=nnx.Rngs(params=0))
    ordered = linears.DenseGeneral(**kwargs, weight_grad_in_kernel_order=True, rngs=nnx.Rngs(params=0))
    return default, ordered

  def test_weight_grad_in_kernel_order_leaves_kernel_untouched(self):
    default, ordered = self._make_kernel_ordered_pair(4, 8)
    # No checkpoint impact is the point of this flag, so the stored array must be
    # bit-identical, not merely the same shape.
    self.assertEqual(default.kernel[...].shape, ordered.kernel[...].shape)
    self.assertEqual(default.kernel_axes, ordered.kernel_axes)
    np.testing.assert_array_equal(default.kernel[...], ordered.kernel[...])

  def test_weight_grad_in_kernel_order_forward_matches(self):
    cases = ((4, 8, -1), (4, (2, 8), -1), ((2, 3), 8, (1, 2)))
    for in_features_shape, out_features_shape, axis in cases:
      with self.subTest(in_features_shape=in_features_shape, out_features_shape=out_features_shape):
        with jax.set_mesh(self._explicit_mesh()):
          default, ordered = self._make_kernel_ordered_pair(in_features_shape, out_features_shape, axis=axis)
          shape = (2, 3) if axis == -1 else (5,)
          shape += (in_features_shape,) if isinstance(in_features_shape, int) else tuple(in_features_shape)
          inputs = jax.random.normal(jax.random.PRNGKey(0), shape)
          np.testing.assert_array_equal(default(inputs), ordered(inputs))

  def test_weight_grad_in_kernel_order_gradients_match(self):
    """The region moves no arithmetic, so every gradient must come out bit-identical."""
    cases = ((4, 8, -1), (4, (2, 8), -1), ((2, 3), 8, (1, 2)))
    for in_features_shape, out_features_shape, axis in cases:
      with self.subTest(in_features_shape=in_features_shape, out_features_shape=out_features_shape):
        with jax.set_mesh(self._explicit_mesh()):
          default, ordered = self._make_kernel_ordered_pair(in_features_shape, out_features_shape, axis=axis)
          shape = (2, 3) if axis == -1 else (5,)
          shape += (in_features_shape,) if isinstance(in_features_shape, int) else tuple(in_features_shape)
          inputs = jax.random.normal(jax.random.PRNGKey(0), shape)

          def loss(layer, x):
            return jnp.sum(jnp.sin(layer(x)))

          grad_default = nnx.grad(loss)(default, inputs).kernel[...]
          grad_ordered = nnx.grad(loss)(ordered, inputs).kernel[...]
          self.assertEqual(grad_ordered.shape, ordered.kernel[...].shape)
          np.testing.assert_array_equal(grad_default, grad_ordered)

          grad_x_default = jax.grad(functools.partial(loss, default))(inputs)
          grad_x_ordered = jax.grad(functools.partial(loss, ordered))(inputs)
          np.testing.assert_array_equal(grad_x_default, grad_x_ordered)

  def test_weight_grad_in_kernel_order_lm_head_shape(self):
    """The LM head's 2-D kernel is the shape the config flag enables by default.

    Bit-identical here matters more than anywhere else: the head's gradient
    feeds the largest parameter in most models, so a reassociated sum would show
    up in the training trajectory rather than staying at rounding level.
    """
    for dtype in (jnp.float32, jnp.bfloat16):
      with self.subTest(dtype=jnp.dtype(dtype).name):
        with jax.set_mesh(self._explicit_mesh()):
          default, ordered = self._make_kernel_ordered_pair(8, 32)
          inputs = jax.random.normal(jax.random.PRNGKey(0), (2, 5, 8), dtype)
          weights = jax.random.normal(jax.random.PRNGKey(1), (2, 5, 32), dtype)

          def loss(layer, x, weights=weights):
            return jnp.sum((layer(x) * weights).astype(jnp.float32))

          grad_default = nnx.grad(loss)(default, inputs).kernel[...]
          grad_ordered = nnx.grad(loss)(ordered, inputs).kernel[...]
          np.testing.assert_array_equal(grad_default, grad_ordered)

  def test_weight_grad_in_kernel_order_composes_with_remat(self):
    # The LM head sits outside the scanned stack, but training still wraps it in
    # remat, and the region is re-traced on the recomputed forward pass.
    with jax.set_mesh(self._explicit_mesh()):
      default, ordered = self._make_kernel_ordered_pair(4, 8)
      inputs = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 4))

      def grads(layer):
        return nnx.grad(nnx.remat(lambda l, x: jnp.sum(jnp.sin(l(x)))))(layer, inputs).kernel[...]

      np.testing.assert_array_equal(grads(default), grads(ordered))

  def test_weight_grad_in_kernel_order_ignored_under_auto(self):
    # Under auto sharding there is no barrier for the region to remove -- XLA
    # folds the transpose itself -- so the dot must be left alone.
    layer = linears.DenseGeneral(
        in_features_shape=4,
        out_features_shape=8,
        shard_mode=ShardMode.AUTO,
        weight_grad_in_kernel_order=True,
        rngs=nnx.Rngs(params=0),
    )
    inputs = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 4))
    reference = linears.DenseGeneral(
        in_features_shape=4, out_features_shape=8, shard_mode=ShardMode.AUTO, rngs=nnx.Rngs(params=0)
    )
    with patch.object(linears, "_dot_general_in_auto_axes") as spy:
      np.testing.assert_array_equal(layer(inputs), reference(inputs))
    spy.assert_not_called()

  def test_weight_grad_in_kernel_order_yields_to_quantization(self):
    # The region has to own the whole dot, so it must step aside for a quantized
    # one rather than wrap it.
    mock_quant = MagicMock()
    mock_quant.quant_mode = None
    mock_instance = mock_quant.dot_general_cls.return_value.return_value
    mock_instance.init_with_output.return_value = (MagicMock(), {})
    mock_instance.apply.return_value = (MagicMock(), {})

    layer = linears.DenseGeneral(
        in_features_shape=4,
        out_features_shape=8,
        shard_mode=ShardMode.EXPLICIT,
        quant=mock_quant,
        weight_grad_in_kernel_order=True,
        rngs=self.rngs,
    )
    inputs = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 4))
    with patch.object(linears, "_dot_general_in_auto_axes") as spy:
      layer(inputs)
    spy.assert_not_called()

  def test_weight_grad_in_kernel_order_yields_to_a_reduced_kernel(self):
    """A kernel typed `reduced` gets the plain dot, and its gradient stays `unreduced`.

    That is what the training engine's deferred data-parallel all-reduce does to
    every parameter it differentiates, and with the region left in place the
    four-device engine tests segfault inside XLA's compiler
    (tests/post_training/unit/maxtext_engine_data_parallel_test.py). One device
    compiles either way, so the check is on whether the region was entered, with
    the untagged run as the control that it is entered at all.
    """
    with jax.set_mesh(self._explicit_mesh()):
      default, ordered = self._make_kernel_ordered_pair(4, 8)
      # JAX only accepts an `unreduced` gradient over an axis the batch is sharded on.
      inputs = jax.sharding.reshard(
          jax.random.normal(jax.random.PRNGKey(0), (2, 3, 4)), jax.sharding.PartitionSpec("fsdp", None, None)
      )
      grad_specs = []

      def kernel_grad(layer, reduced):
        graphdef, params = nnx.split(layer)

        @jax.jit
        def step(params, x):
          if reduced:
            # As the engine does it: outside the differentiated function.
            params = jax.tree.map(
                lambda p: jax.sharding.reshard(p, jax.sharding.PartitionSpec(*(None,) * p.ndim, reduced={"fsdp"})),
                params,
            )
          grads = jax.grad(lambda p: jnp.sum(jnp.sin(nnx.merge(graphdef, p)(x))))(params)
          (grad,) = jax.tree.leaves(grads)
          grad_specs.append(jax.typeof(grad).sharding.spec)
          return jax.sharding.reshard(grad, jax.sharding.PartitionSpec(*(None,) * grad.ndim))

        return step(params, inputs)

      for reduced in (False, True):
        with self.subTest(reduced=reduced):
          with patch.object(jax.sharding, "auto_axes", wraps=jax.sharding.auto_axes) as spy:
            grad_ordered = kernel_grad(ordered, reduced)
          self.assertEqual(spy.called, not reduced)
          self.assertEqual(grad_specs[-1].unreduced, frozenset({"fsdp"} if reduced else ()))
          np.testing.assert_array_equal(grad_ordered, kernel_grad(default, reduced))

  def test_weight_grad_in_kernel_order_drops_the_sharding_barrier(self):
    """The mechanism itself: nothing between the weight-gradient dot and its transpose.

    Autodiff still writes the transpose either way. What the flag changes is
    whether a `sdy.sharding_constraint` sits in between -- XLA's algebraic
    simplifier will not fold `transpose(dot(A, B))` back into a single dot
    across one, so the transpose survives to codegen and the gradient has to be
    relaid out before it can be written back to the parameter.
    """
    with jax.set_mesh(self._explicit_mesh()):
      default, ordered = self._make_kernel_ordered_pair(4, 8)
      inputs = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 4))

      def transpose_operand_op(layer):
        """The op producing the value the weight-gradient transpose consumes."""

        def loss(l, x):
          return jnp.sum(jnp.sin(l(x)))

        text = nnx.jit(nnx.grad(loss)).lower(layer, inputs).as_text()
        defining_op = dict(re.findall(r"(%\w+) = ([\w.]+)", text))
        transposed = re.findall(r"= stablehlo\.transpose (%\w+)", text)
        self.assertEqual(len(transposed), 1)
        return defining_op[transposed[0]]

      self.assertEqual(transpose_operand_op(ordered), "stablehlo.dot_general")
      self.assertEqual(transpose_operand_op(default), "sdy.sharding_constraint")

  def test_weight_grad_in_kernel_order_with_replicated_kernel(self):
    """A replicated kernel still has to spell out what the region produces.

    `auto_axes` has no default for `out_sharding`, and the shape it is handed
    here is the awkward one: the forward dot's output is sharded over a batch
    axis the kernel knows nothing about, so the answer has to come from the
    operands rather than from the kernel's own sharding.
    """
    mesh = self._explicit_mesh()
    with jax.set_mesh(mesh):
      inputs = jax.sharding.reshard(
          jax.random.normal(jax.random.PRNGKey(0), (2, 4, 8)),
          jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, None)),
      )
      kernel = jax.sharding.reshard(
          jax.random.normal(jax.random.PRNGKey(1), (8, 16)),
          jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)),
      )
      dimension_numbers = (((2,), (0,)), ((), ()))

      def loss(x, k, dot):
        return jnp.sum(jnp.sin(dot(x, k)))

      ordered = functools.partial(
          linears._dot_general_in_auto_axes,  # pylint: disable=protected-access
          dimension_numbers=dimension_numbers,
          precision=None,
          out_sharding=None,
      )
      reference = functools.partial(jax.lax.dot_general, dimension_numbers=dimension_numbers)
      grad_ordered = jax.jit(jax.grad(loss, argnums=(0, 1)), static_argnums=2)(inputs, kernel, ordered)
      grad_reference = jax.jit(jax.grad(loss, argnums=(0, 1)), static_argnums=2)(inputs, kernel, reference)
      for got, want in zip(grad_ordered, grad_reference):
        self.assertEqual(jax.typeof(got).sharding.spec, jax.typeof(want).sharding.spec)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

  def test_weight_grad_in_kernel_order_with_permuted_axes(self):
    """Dimension numbers that do not pair operand axes in ascending order.

    No `DenseGeneral` layout builds these today, but they are the case where the
    region's operands come back out permuted, so they check that leaving and
    re-entering the type system lands every cotangent on the sharding its primal
    had.
    """
    mesh = self._explicit_mesh()
    with jax.set_mesh(mesh):
      # `inputs` contracts its trailing axes against the kernel's *leading* axes
      # in reverse order, so both the dk and the dx dot come out permuted, and
      # the permutation moves a sharded axis.
      inputs = jax.sharding.reshard(
          jax.random.normal(jax.random.PRNGKey(0), (2, 5, 3, 4)),
          jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, "tensor", None)),
      )
      kernel = jax.sharding.reshard(
          jax.random.normal(jax.random.PRNGKey(1), (4, 3, 7)),
          jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "tensor", None)),
      )
      dimension_numbers = (((2, 3), (1, 0)), ((), ()))
      out_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, None))

      def loss(x, k, dot):
        return jnp.sum(jnp.sin(dot(x, k)))

      ordered = functools.partial(
          linears._dot_general_in_auto_axes,  # pylint: disable=protected-access
          dimension_numbers=dimension_numbers,
          precision=None,
          out_sharding=out_sharding,
      )
      reference = functools.partial(jax.lax.dot_general, dimension_numbers=dimension_numbers, out_sharding=out_sharding)
      grad_ordered = jax.jit(jax.grad(loss, argnums=(0, 1)), static_argnums=2)(inputs, kernel, ordered)
      grad_reference = jax.jit(jax.grad(loss, argnums=(0, 1)), static_argnums=2)(inputs, kernel, reference)
      for got, want in zip(grad_ordered, grad_reference):
        self.assertEqual(got.shape, want.shape)
        self.assertEqual(jax.typeof(got).sharding.spec, jax.typeof(want).sharding.spec)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

  def _run_dense_test(self, axis, in_feat_shape, expected_shape):
    batch_size = 2
    seq_len = 3
    in_features = 4
    out_features = 8

    layer = linears.DenseGeneral(
        in_features_shape=in_feat_shape,
        out_features_shape=out_features,
        axis=axis,
        rngs=self.rngs,
    )

    inputs = jnp.ones((batch_size, seq_len, in_features))
    outputs = layer(inputs)

    self.assertEqual(outputs.shape, expected_shape)

  def test_axis_neg_1(self):
    self._run_dense_test(-1, 4, (2, 3, 8))

  def test_axis_1(self):
    self._run_dense_test(1, 3, (2, 4, 8))

  def test_axis_0(self):
    self._run_dense_test(0, 2, (3, 4, 8))

  def test_dequantize_weight_scalar(self):
    w = jnp.ones((4, 8), dtype=jnp.float8_e4m3fn)
    scale = jnp.array(0.5, dtype=jnp.float32)
    w_dequant = linears.dequantize_weight(w, scale, compute_dtype=jnp.bfloat16)
    self.assertEqual(w_dequant.shape, (4, 8))
    self.assertEqual(w_dequant.dtype, jnp.bfloat16)
    np.testing.assert_allclose(w_dequant, np.full((4, 8), 0.5, dtype=np.float32), rtol=1e-3)

  def test_dequantize_weight_per_channel(self):
    w = jnp.ones((4, 8), dtype=jnp.float8_e4m3fn)
    scale = jnp.arange(1, 9, dtype=jnp.float32)
    w_dequant = linears.dequantize_weight(w, scale, compute_dtype=jnp.bfloat16)
    self.assertEqual(w_dequant.shape, (4, 8))
    expected = np.tile(np.arange(1, 9, dtype=np.float32), (4, 1))
    np.testing.assert_allclose(w_dequant, expected, rtol=1e-3)

  def test_dequantize_weight_block_wise(self):
    w = jnp.ones((4, 8), dtype=jnp.float8_e4m3fn)
    scale = jnp.array([[2.0, 3.0], [4.0, 5.0]], dtype=jnp.float32)  # 2x2 blocks of size 2x4
    w_dequant = linears.dequantize_weight(w, scale, compute_dtype=jnp.bfloat16)
    self.assertEqual(w_dequant.shape, (4, 8))
    expected = np.block([[np.full((2, 4), 2.0), np.full((2, 4), 3.0)], [np.full((2, 4), 4.0), np.full((2, 4), 5.0)]])
    np.testing.assert_allclose(w_dequant, expected, rtol=1e-3)

  def test_fp8_e4m3fn_dense_general(self):
    batch_size = 2
    in_features = 4
    out_features = 8

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        rngs=self.rngs,
    )

    self.assertEqual(layer.kernel[...].dtype, jnp.float8_e4m3fn)
    self.assertIsNotNone(layer.kernel_scale)
    self.assertEqual(layer.kernel_scale[...].shape, ())

    inputs = jnp.ones((batch_size, in_features), dtype=jnp.bfloat16)
    outputs = layer(inputs)

    self.assertEqual(outputs.shape, (batch_size, out_features))
    self.assertEqual(outputs.dtype, jnp.bfloat16)

  def test_fp8_e5m2_dense_general(self):
    batch_size = 2
    in_features = 4
    out_features = 8

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        weight_dtype=jnp.float8_e5m2,
        dtype=jnp.bfloat16,
        rngs=self.rngs,
    )

    self.assertEqual(layer.kernel[...].dtype, jnp.float8_e5m2)
    self.assertIsNotNone(layer.kernel_scale)

    inputs = jnp.ones((batch_size, in_features), dtype=jnp.bfloat16)
    outputs = layer(inputs)

    self.assertEqual(outputs.shape, (batch_size, out_features))
    self.assertEqual(outputs.dtype, jnp.bfloat16)

  def test_fp8_block_wise_scale(self):
    in_features = 128
    out_features = 256

    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=64,
        kernel_axes=("embed", "mlp"),
        rngs=self.rngs,
    )

    self.assertEqual(layer.kernel[...].shape, (128, 256))
    self.assertEqual(layer.kernel_scale[...].shape, (2, 4))
    self.assertEqual(layer.scale_axes, ("embed", "mlp"))

    inputs = jnp.ones((2, in_features), dtype=jnp.bfloat16)
    outputs = layer(inputs)
    self.assertEqual(outputs.shape, (2, out_features))

  def test_kernel_scale_sharding_inference(self):
    # Test block scale sharding
    layer_block = linears.DenseGeneral(
        in_features_shape=64,
        out_features_shape=128,
        weight_dtype=jnp.float8_e4m3fn,
        block_size=32,
        kernel_axes=("embed", "mlp"),
        rngs=self.rngs,
    )
    self.assertEqual(layer_block.scale_axes, ("embed", "mlp"))

    # Test scalar scale sharding
    layer_scalar = linears.DenseGeneral(
        in_features_shape=64,
        out_features_shape=128,
        weight_dtype=jnp.float8_e4m3fn,
        kernel_axes=("embed", "mlp"),
        rngs=self.rngs,
    )
    self.assertEqual(layer_scalar.scale_axes, ())

    # Test per-channel scale sharding
    layer_channel = linears.DenseGeneral(
        in_features_shape=64,
        out_features_shape=128,
        weight_dtype=jnp.float8_e4m3fn,
        scale_shape=(1, 128),
        kernel_axes=("embed", "mlp"),
        rngs=self.rngs,
    )
    self.assertEqual(layer_channel.scale_axes, (None, "mlp"))

  def test_fp8_slice_bounds(self):
    in_features = 64
    out_features = 128
    layer = linears.DenseGeneral(
        in_features_shape=in_features,
        out_features_shape=out_features,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=32,
        rngs=self.rngs,
    )
    inputs = jnp.ones((2, in_features), dtype=jnp.bfloat16)
    sliced_outputs = layer(inputs, slice_bounds=(0, 32))
    self.assertEqual(sliced_outputs.shape, (2, 32))
    self.assertEqual(sliced_outputs.dtype, jnp.bfloat16)

    full_outputs = layer(inputs)
    np.testing.assert_allclose(sliced_outputs, full_outputs[:, :32], rtol=1e-3, atol=1e-3)

  def test_dequantize_weight_block_divisibility(self):
    w = jnp.ones((64, 128), dtype=jnp.float8_e4m3fn)
    scale_valid = jnp.ones((2, 4), dtype=jnp.float32) * 2.0
    dequant = linears.dequantize_weight(w, scale_valid, compute_dtype=jnp.bfloat16)
    self.assertEqual(dequant.shape, (64, 128))
    self.assertEqual(dequant.dtype, jnp.bfloat16)
    np.testing.assert_allclose(dequant, 2.0, rtol=1e-3, atol=1e-3)

    scale_invalid = jnp.ones((3, 5), dtype=jnp.float32)
    with self.assertRaises(ValueError):
      linears.dequantize_weight(w, scale_invalid, compute_dtype=jnp.bfloat16)

  def test_weight_quant_config_scalar(self):
    cfg = quantizations.WeightQuantConfig(
        quant_type="fp8",
        weight_dtype=jnp.float8_e4m3fn,
        scale_dtype=jnp.float32,
    )
    layer = linears.DenseGeneral(
        in_features_shape=4,
        out_features_shape=8,
        weight_quant=cfg,
        dtype=jnp.bfloat16,
        rngs=self.rngs,
    )
    self.assertEqual(layer.kernel[...].dtype, jnp.float8_e4m3fn)
    self.assertIsNotNone(layer.kernel_scale)
    self.assertEqual(layer.kernel_scale[...].shape, ())
    self.assertEqual(layer.kernel_scale[...].dtype, jnp.float32)

    inputs = jnp.ones((2, 4), dtype=jnp.bfloat16)
    outputs = layer(inputs)
    self.assertEqual(outputs.shape, (2, 8))
    self.assertEqual(outputs.dtype, jnp.bfloat16)

  def test_weight_quant_config_block(self):
    cfg = quantizations.WeightQuantConfig(
        quant_type="fp8",
        weight_dtype=jnp.float8_e4m3fn,
        scale_dtype=jnp.float32,
        block_size=64,
    )
    layer = linears.DenseGeneral(
        in_features_shape=128,
        out_features_shape=256,
        weight_quant=cfg,
        dtype=jnp.bfloat16,
        kernel_axes=("embed", "mlp"),
        rngs=self.rngs,
    )
    self.assertEqual(layer.kernel[...].shape, (128, 256))
    self.assertEqual(layer.kernel_scale[...].shape, (2, 4))
    self.assertEqual(layer.scale_axes, ("embed", "mlp"))

    inputs = jnp.ones((2, 128), dtype=jnp.bfloat16)
    outputs = layer(inputs)
    self.assertEqual(outputs.shape, (2, 256))

  def test_get_weight_quant_config_helper(self):
    # Unquantized model returns None
    mock_bf16 = Mock(weight_dtype="bfloat16", unquantized_modules=(), weight_block_size=None)
    self.assertIsNone(quantizations.get_weight_quant_config(mock_bf16, "q_proj"))

    # FP8 model returns WeightQuantConfig
    mock_fp8 = Mock(
        weight_dtype="float8_e4m3fn",
        dtype="bfloat16",
        unquantized_modules=("token_embedder",),
        weight_block_size=128,
    )
    q_cfg = quantizations.get_weight_quant_config(mock_fp8, "q_proj")
    self.assertIsNotNone(q_cfg)
    self.assertEqual(q_cfg.quant_type, "fp8")
    self.assertEqual(q_cfg.weight_dtype, "float8_e4m3fn")
    self.assertEqual(q_cfg.block_size, 128)

    # Unquantized module in FP8 model returns None
    self.assertIsNone(quantizations.get_weight_quant_config(mock_fp8, "token_embedder"))


class MlpBlockTest(unittest.TestCase):
  """Tests for MlpBlock."""

  def setUp(self):
    super().setUp()
    self.rngs = nnx.Rngs(params=0, dropout=1)

    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "max_target_length": 128,
        "fused_mlp": False,
    }
    argv = [sys.argv[0], get_test_config_path()]
    self.cfg = pyconfig.initialize(argv, **config_arguments)

    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = jax.sharding.Mesh(devices_array, self.cfg.mesh_axes)

  def test_basic_call(self):
    batch_size = 2
    seq_len = 3
    in_features = 4
    intermediate_dim = 8

    layer = linears.MlpBlock(
        config=self.cfg,
        mesh=self.mesh,
        in_features=in_features,
        intermediate_dim=intermediate_dim,
        rngs=self.rngs,
    )

    inputs = jnp.ones((batch_size, seq_len, in_features))
    outputs = layer(inputs)

    self.assertEqual(outputs.shape, (batch_size, seq_len, in_features))
    self.assertEqual(layer.wi.kernel[...].shape, (in_features, intermediate_dim))

  def test_fused_mlp(self):
    batch_size = 2
    seq_len = 3
    in_features = 4
    intermediate_dim = 8

    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "max_target_length": 128,
        "fused_mlp": True,
    }
    argv = [sys.argv[0], get_test_config_path()]
    cfg_fused = pyconfig.initialize(argv, **config_arguments)

    layer = linears.MlpBlock(
        config=cfg_fused,
        mesh=self.mesh,
        in_features=in_features,
        intermediate_dim=intermediate_dim,
        rngs=self.rngs,
    )

    inputs = jnp.ones((batch_size, seq_len, in_features))
    outputs = layer(inputs)

    self.assertEqual(outputs.shape, (batch_size, seq_len, in_features))
    self.assertEqual(layer.wi.kernel[...].shape, (in_features, 1, intermediate_dim))

  def test_fuse_wi_weights_bf16_and_fp8_parity(self):
    batch_size = 2
    seq_len = 3
    in_features = 16
    intermediate_dim = 32
    inputs = jax.random.normal(jax.random.PRNGKey(42), (batch_size, seq_len, in_features), dtype=jnp.bfloat16)

    # Run under jit, as serving does; fusion changes the module graph, so the fused layer is traced again.
    @nnx.jit
    def forward(layer, x):
      return layer(x, deterministic=True)

    # 1. BF16 gated MLP (wi_0, wi_1 -> wi)
    layer_bf16 = linears.MlpBlock(
        config=self.cfg,
        mesh=self.mesh,
        in_features=in_features,
        intermediate_dim=intermediate_dim,
        activations=("silu", "linear"),
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    out_before = forward(layer_bf16, inputs)
    self.assertTrue(hasattr(layer_bf16, "wi_0"))
    self.assertTrue(hasattr(layer_bf16, "wi_1"))

    self.assertEqual(linears.fuse_model_mlp_wi(layer_bf16), 1)
    self.assertFalse(hasattr(layer_bf16, "wi_0"))
    self.assertFalse(hasattr(layer_bf16, "wi_1"))
    self.assertEqual(layer_bf16.wi.kernel[...].shape, (in_features, 2, intermediate_dim))
    self.assertEqual(linears.fuse_model_mlp_wi(layer_bf16), 0)

    out_after = forward(layer_bf16, inputs)
    np.testing.assert_allclose(
        np.asarray(out_before, dtype=np.float32),
        np.asarray(out_after, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    )

    # 2. Native FP8 gated MLP (wi_0, wi_1 + kernel_scale -> wi + kernel_scale)
    layer_fp8 = linears.MlpBlock(
        config=self.cfg,
        mesh=self.mesh,
        in_features=in_features,
        intermediate_dim=intermediate_dim,
        activations=("silu", "linear"),
        dtype=jnp.bfloat16,
        weight_dtype=jnp.float8_e4m3fn,
        quant=quantizations.ServeFp8WeightQuantization(),
        rngs=nnx.Rngs(params=2, dropout=3),
    )
    # Distinct per-tensor scales: one shared scale for the fused wi would rescale the smaller-scale branch.
    layer_fp8.wi_0.kernel_scale[...] = jnp.asarray(0.01, jnp.float32)
    layer_fp8.wi_1.kernel_scale[...] = jnp.asarray(0.5, jnp.float32)
    out_fp8_before = forward(layer_fp8, inputs)
    self.assertTrue(layer_fp8.fuse_wi_weights())
    self.assertEqual(layer_fp8.wi.kernel[...].shape, (in_features, 2, intermediate_dim))
    np.testing.assert_array_equal(np.asarray(layer_fp8.wi.kernel_scale[...]), np.array([[[0.01], [0.5]]], np.float32))
    out_fp8_after = forward(layer_fp8, inputs)
    np.testing.assert_allclose(
        np.asarray(out_fp8_before, dtype=np.float32),
        np.asarray(out_fp8_after, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    )

  def test_stack_mlp_wi_leaves_shapes(self):
    """Fused `wi` layouts shared by `fuse_wi_weights` and the WeightConverter."""
    cases = (  # (leaf shape, is_scale, fused shape, branch axis)
        ((4, 6), False, (4, 2, 6), 1),  # kernel
        ((6,), False, (2, 6), 0),  # bias
        ((), True, (1, 2, 1), 1),  # per-tensor scale
        ((6,), True, (1, 2, 6), 1),  # 1D per-channel scale
        ((1, 6), True, (1, 2, 6), 1),  # per-channel scale
        ((2, 3), True, (2, 2, 3), 1),  # block-wise scale
    )
    for shape, is_scale, want, branch_axis in cases:
      with self.subTest(shape=shape, is_scale=is_scale):
        fused = linears.stack_mlp_wi_leaves((jnp.zeros(shape), jnp.ones(shape)), is_scale=is_scale)
        self.assertEqual(fused.shape, want)
        np.testing.assert_array_equal(np.asarray(jnp.take(fused, 1, axis=branch_axis)), 1)

  def test_fuse_wi_weights_skips_unsupported_layouts(self):
    """Scanned kernels and asymmetric `kernel_scale` leaves are left unfused."""

    def make_layer():
      return linears.MlpBlock(
          config=self.cfg,
          mesh=self.mesh,
          in_features=4,
          intermediate_dim=8,
          activations=("silu", "linear"),
          dtype=jnp.bfloat16,
          weight_dtype=jnp.float8_e4m3fn,
          quant=quantizations.ServeFp8WeightQuantization(),
          rngs=nnx.Rngs(params=0, dropout=1),
      )

    scanned = make_layer()
    for name in ("wi_0", "wi_1"):
      getattr(scanned, name).kernel = nnx.Param(jnp.zeros((4, 2, 8), jnp.float8_e4m3fn))  # (embed, layers, mlp)
    self.assertFalse(scanned.fuse_wi_weights())
    self.assertTrue(hasattr(scanned, "wi_0"))

    asymmetric = make_layer()
    asymmetric.wi_1.kernel_scale = None
    self.assertFalse(asymmetric.fuse_wi_weights())
    self.assertTrue(hasattr(asymmetric, "wi_0"))

    # The fused wi keeps the branches' own block_size and weight dtype (no WeightQuantConfig defaults).
    cleared = make_layer()
    for name in ("wi_0", "wi_1"):
      getattr(cleared, name).block_size = None
    self.assertEqual(linears.fuse_model_mlp_wi(cleared), 1)
    self.assertIsNone(cleared.wi.block_size)
    self.assertEqual(cleared.wi.weight_dtype, jnp.float8_e4m3fn)

  @pytest.mark.tpu_only
  def test_dense_fsdp_two_stage_all_gather_tpu_only(self):
    """`dense_fsdp_use_two_stage_all_gather` is a pure resharding and must not change MLP numerics.

    The flag replaces the single combined 2-axis (fsdp x fsdp_transpose) kernel all-gather with two
    single-axis gathers separated by an `optimization_barrier`. That changes only the weight's layout,
    not its values, so on a 2D-FSDP mesh the MLP output must match the default single-all-gather path.
    Covers both the non-fused (2D `wi`/`wo` kernels) and fused (3D `wi` kernel) MLP paths.
    """
    # Imperative skip: calling jax.device_count() in a decorator would force JAX init during collection.
    if jax.device_count() != 4:
      self.skipTest("Dense FSDP two-stage all-gather test requires exactly 4 devices")

    in_features = 128
    intermediate_dim = 256
    batch_size = 4
    seq_len = 8

    def build_and_run(use_two_stage, fused_mlp):
      config_arguments = {
          "per_device_batch_size": 1.0,
          "run_name": "test",
          "enable_checkpointing": False,
          "max_target_length": seq_len,
          "dtype": "bfloat16",
          "fused_mlp": fused_mlp,
          "ici_fsdp_parallelism": 2,
          "ici_fsdp_transpose_parallelism": 2,
          "dense_fsdp_use_two_stage_all_gather": use_two_stage,
      }
      argv = [sys.argv[0], get_test_config_path()]
      cfg = pyconfig.initialize(argv, **config_arguments)

      devices_array = maxtext_utils.create_device_mesh(cfg)
      mesh = jax.sharding.Mesh(devices_array, cfg.mesh_axes)
      # Fresh, fixed-seed Rngs yields deterministic, identical weights across both builds.
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        layer = linears.MlpBlock(
            config=cfg,
            mesh=mesh,
            in_features=in_features,
            intermediate_dim=intermediate_dim,
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        inputs = jax.random.uniform(jax.random.PRNGKey(1), (batch_size, seq_len, in_features), dtype=cfg.dtype)
        return nnx.jit(lambda m, x: m(x))(layer, inputs)

    for fused_mlp in (False, True):
      with self.subTest(fused_mlp=fused_mlp):
        reference = build_and_run(use_two_stage=False, fused_mlp=fused_mlp)
        two_stage = build_and_run(use_two_stage=True, fused_mlp=fused_mlp)

        self.assertEqual(two_stage.shape, (batch_size, seq_len, in_features))
        self.assertTrue(
            jnp.allclose(reference, two_stage, rtol=1e-2, atol=1e-2, equal_nan=False),
            msg=(
                f"two-stage all-gather changed MLP output (fused_mlp={fused_mlp}): max abs diff="
                f"{jnp.max(jnp.abs(reference.astype(jnp.float32) - two_stage.astype(jnp.float32)))}"
            ),
        )


if __name__ == "__main__":
  unittest.main()
