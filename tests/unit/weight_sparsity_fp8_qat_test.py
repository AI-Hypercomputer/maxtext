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

"""Tests for FP8 quantization-aware training on top of weight-only N:M sparsity (`weight_sparsity_fp8_qat`)."""

import re
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import ml_dtypes
import numpy as np
import qwix

from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import sparsity_utils
from tests.utils.test_helpers import get_test_config_path

_RULE_2_4 = sparsity_utils.NMSparsityRule(n=2, m=4)
_DOT_DIMS = (((1,), (0,)), ((), ()))
_MOE_OVERRIDES = ("num_experts=4", "num_experts_per_tok=2", "base_mlp_dim=32", "base_moe_mlp_dim=32")


def _config(*overrides):
  return pyconfig.initialize(
      ["", get_test_config_path(), *overrides],
      run_name="weight_sparsity_fp8_qat_test",
      enable_checkpointing=False,
      skip_jax_distributed_system=True,
  )


def _reference_fp8_roundtrip(x: np.ndarray, axis: int, bf16_scale: bool) -> np.ndarray:
  """Independent NumPy reference of FP8_DYNAMIC (llm-compressor / vLLM) quantize-dequantize."""
  x_bf16 = x.astype(ml_dtypes.bfloat16)
  amax = np.max(np.abs(x_bf16.astype(np.float32)), axis=axis, keepdims=True)
  scale = np.maximum(amax / 448.0, 1e-12).astype(np.float32)
  if bf16_scale:
    scale = scale.astype(ml_dtypes.bfloat16)
    q = np.clip(np.true_divide(x_bf16, scale).astype(ml_dtypes.bfloat16), -448.0, 448.0)
  else:
    q = np.clip(x_bf16.astype(np.float32) / scale, -448.0, 448.0)
  q = q.astype(ml_dtypes.float8_e4m3fn)
  return (q.astype(np.float32) * scale.astype(np.float32)).astype(x.dtype)


def _get_weight_sparsity_rules(config) -> list[quantizations.WeightSparsityRule]:
  """Returns the Qwix rules for `config`, asserting they are all `WeightSparsityRule` instances."""
  raw_rules = quantizations.get_quantization_rule(config)
  assert raw_rules is not None
  typed_rules: list[quantizations.WeightSparsityRule] = []
  for rule in raw_rules:
    assert isinstance(rule, quantizations.WeightSparsityRule)
    typed_rules.append(rule)
  return typed_rules


class Fp8E4m3SteTest(parameterized.TestCase):

  def _assert_f32_scale_matches_reference(self, got: np.ndarray, expected: np.ndarray, x: np.ndarray) -> None:
    """Checks float32-scale FP8 outputs allowing XLA's 1-ULP reciprocal multiply on `amax / 448.0` and `x / scale`."""
    self.assertFalse(np.allclose(got, x, rtol=1e-4))
    # Even in eager JAX, XLA CPU may lower f32 division via reciprocal multiply (1 ULP),
    # shifting `scale` by 1 f32 ULP and flipping occasional half-way FP8 ties by 1 FP8 grid step.
    close = np.isclose(got, expected, rtol=1e-6, atol=0.0)
    self.assertLess(np.mean(~close), 0.05)
    np.testing.assert_allclose(got, expected, rtol=0.13)

  def test_forward_matches_fp8_dynamic_reference_weight_bf16_scale(self):
    x = np.asarray(jax.random.normal(jax.random.key(0), (16, 32), jnp.float32) * 3.0)
    expected = _reference_fp8_roundtrip(x, axis=0, bf16_scale=True)

    eager = np.asarray(quantizations.fp8_e4m3_ste(jnp.asarray(x), (0,), round_scale_bf16=True))
    jitted = np.asarray(jax.jit(lambda v: quantizations.fp8_e4m3_ste(v, (0,), round_scale_bf16=True))(jnp.asarray(x)))

    with self.subTest(name="eager_bit_exact"):
      np.testing.assert_array_equal(eager, expected)
    with self.subTest(name="jitted_bit_exact"):
      np.testing.assert_array_equal(jitted, expected)

  def test_forward_matches_fp8_dynamic_reference_activation_f32_scale(self):
    x = np.asarray(jax.random.normal(jax.random.key(0), (16, 32), jnp.float32) * 3.0)
    expected = _reference_fp8_roundtrip(x, axis=1, bf16_scale=False)

    eager = np.asarray(quantizations.fp8_e4m3_ste(jnp.asarray(x), (1,), round_scale_bf16=False))
    jitted = np.asarray(jax.jit(lambda v: quantizations.fp8_e4m3_ste(v, (1,), round_scale_bf16=False))(jnp.asarray(x)))

    with self.subTest(name="eager_matches_reference"):
      self._assert_f32_scale_matches_reference(eager, expected, x)
    with self.subTest(name="jitted_matches_reference"):
      self._assert_f32_scale_matches_reference(jitted, expected, x)

  def test_straight_through_gradient(self):
    x = jax.random.normal(jax.random.key(1), (8, 12), jnp.float32)
    upstream = jax.random.normal(jax.random.key(2), (8, 12), jnp.float32)

    grad = jax.jit(jax.grad(lambda v: jnp.sum(quantizations.fp8_e4m3_ste(v, (0,), True) * upstream)))(x)

    np.testing.assert_array_equal(grad, upstream)

  @parameterized.named_parameters(
      ("zero_bf16_scale", 0.0, True),
      ("zero_f32_scale", 0.0, False),
      ("tiny_bf16_scale", 1e-20, True),
      ("tiny_f32_scale", 1e-20, False),
  )
  def test_zero_and_tiny_tensors_have_finite_fwd_and_bwd(self, fill_value, bf16_scale):
    x = jnp.full((8, 12), fill_value, jnp.float32)
    upstream = jax.random.normal(jax.random.key(9), (8, 12), jnp.float32)

    def fn(v):
      y = quantizations.fp8_e4m3_ste(v, (0,), round_scale_bf16=bf16_scale)
      return jnp.sum(y * upstream), y

    (_, out), grad = jax.jit(jax.value_and_grad(fn, has_aux=True))(x)

    with self.subTest(name="forward_finite"):
      self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
    with self.subTest(name="backward_finite_and_straight_through"):
      self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))
      np.testing.assert_array_equal(grad, upstream)

  def test_empty_axes_is_identity(self):
    x = jnp.arange(6.0).reshape(2, 3)
    self.assertIs(quantizations.fp8_e4m3_ste(x, (), True), x)

  def test_emulated_rounding_is_bit_exact_for_all_bf16_values(self):
    bits = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    y = bits.view(ml_dtypes.bfloat16).astype(np.float32)
    y = np.clip(y[np.isfinite(y)], -448.0, 448.0)
    expected = y.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)

    got = np.asarray(jax.jit(quantizations.round_to_e4m3fn)(jnp.asarray(y)))

    np.testing.assert_array_equal(got, expected)

  def test_emulated_rounding_is_bit_exact_for_random_f32(self):
    rng = np.random.default_rng(0)
    y = np.concatenate(
        [
            rng.uniform(-448.0, 448.0, 200_000),
            rng.normal(0.0, 1e-2, 200_000),  # Dense around the subnormal range (|y| < 2**-6).
            np.ldexp(rng.uniform(-2.0, 2.0, 50_000), rng.integers(-12, 9, 50_000)),
        ]
    ).astype(np.float32)
    y = np.clip(y, -448.0, 448.0)
    expected = y.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)

    got = np.asarray(jax.jit(quantizations.round_to_e4m3fn)(jnp.asarray(y)))

    np.testing.assert_array_equal(got, expected)

  @parameterized.named_parameters(("weight_bf16_scale", 0, True), ("activation_f32_scale", 1, False))
  def test_jitted_emulated_and_barrier_rounding_modes_agree(self, axis, bf16_scale):
    x = jax.random.normal(jax.random.key(3), (64, 96), jnp.float32) * 2.0

    emulated = np.asarray(jax.jit(lambda v: quantizations.fp8_e4m3_ste(v, (axis,), bf16_scale, rounding="emulated"))(x))
    barrier = np.asarray(jax.jit(lambda v: quantizations.fp8_e4m3_ste(v, (axis,), bf16_scale, rounding="barrier"))(x))

    np.testing.assert_array_equal(emulated, barrier)

  @parameterized.named_parameters(("weight_bf16_scale", 0, True), ("activation_f32_scale", 1, False))
  def test_eager_three_rounding_modes_agree(self, axis, bf16_scale):
    x = jax.random.normal(jax.random.key(4), (64, 96), jnp.float32) * 2.0

    emulated = np.asarray(quantizations.fp8_e4m3_ste(x, (axis,), bf16_scale, rounding="emulated"))
    barrier = np.asarray(quantizations.fp8_e4m3_ste(x, (axis,), bf16_scale, rounding="barrier"))
    convert = np.asarray(quantizations.fp8_e4m3_ste(x, (axis,), bf16_scale, rounding="convert"))

    with self.subTest(name="emulated_vs_barrier"):
      np.testing.assert_array_equal(emulated, barrier)
    with self.subTest(name="emulated_vs_convert"):
      np.testing.assert_array_equal(emulated, convert)

  def test_invalid_rounding_mode_raises(self):
    x = jnp.ones((4, 4), jnp.float32)
    with self.assertRaisesRegex(ValueError, "Unknown FP8 QAT rounding"):
      quantizations.fp8_e4m3_ste(x, (0,), True, rounding="bogus")


class _ToyLayer(nnx.Module):

  def __init__(self):
    self.kernel = nnx.Param(jax.random.normal(jax.random.key(0), (8, 6), jnp.float32))

  def __call__(self, x):
    dg = jax.lax.dot_general(x, self.kernel.get_value(), _DOT_DIMS, preferred_element_type=jnp.float32)
    es = jnp.einsum("bi,io->bo", x, self.kernel.get_value(), preferred_element_type=jnp.float32)
    act_mm = jax.lax.dot_general(x, x.T, _DOT_DIMS, preferred_element_type=jnp.float32)
    return dg, es, act_mm


class Fp8QatProviderTest(parameterized.TestCase):

  def _quantized_layer(self, sparsity_rule):
    rule = quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
        rhs_sparsity_rule=sparsity_rule, fp8_qat=True, op_names=("dot_general", "einsum")
    )
    layer = _ToyLayer()
    x = jax.random.normal(jax.random.key(1), (3, 8), jnp.float32)
    return layer, qwix.quantize_model(layer, quantizations.WeightSparsityProvider([rule]), x), x

  @parameterized.named_parameters(("sparse", _RULE_2_4), ("dense", None))
  def test_forward_equals_sparsify_then_fp8_roundtrip(self, sparsity_rule):
    layer, qat_layer, x = self._quantized_layer(sparsity_rule)

    dg, es, act_mm = qat_layer(x)

    w = layer.kernel.get_value()
    w_masked = w if sparsity_rule is None else sparsity_utils.sparsify(w, sparsity_rule, axis=0)
    w_q = _reference_fp8_roundtrip(np.asarray(w_masked), axis=0, bf16_scale=True)
    x_q = _reference_fp8_roundtrip(np.asarray(x), axis=1, bf16_scale=False)
    expected = x_q @ w_q
    with self.subTest(name="dot_general_matches_reference"):
      np.testing.assert_allclose(dg, expected, rtol=1e-6, atol=1e-6)
    with self.subTest(name="einsum_matches_reference"):
      np.testing.assert_allclose(es, expected, rtol=1e-6, atol=1e-6)
    with self.subTest(name="activation_only_matmul_untouched"):
      np.testing.assert_allclose(act_mm, x @ x.T, rtol=1e-6)

  def test_sparse_weight_remains_2_of_4_after_fp8_roundtrip(self):
    w_masked = sparsity_utils.sparsify(_ToyLayer().kernel.get_value(), _RULE_2_4, axis=0)

    w_q = quantizations.fp8_e4m3_ste(w_masked, (0,), round_scale_bf16=True)

    groups = np.asarray(w_q).T.reshape(-1, 4)
    self.assertTrue(np.all(np.count_nonzero(groups, axis=-1) <= 2))

  @parameterized.named_parameters(("sparse", _RULE_2_4), ("dense", None))
  def test_lhs_param_dot_is_sparsified_and_fp8_quantized(self, sparsity_rule):
    class LhsWeightLayer(nnx.Module):

      def __init__(self):
        self.kernel = nnx.Param(jax.random.normal(jax.random.key(10), (6, 8), jnp.float32))

      def __call__(self, x):
        return jax.lax.dot_general(
            self.kernel.get_value(), x, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    rule = quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
        rhs_sparsity_rule=sparsity_rule, fp8_qat=True, op_names=("dot_general",)
    )
    layer = LhsWeightLayer()
    x = jax.random.normal(jax.random.key(11), (8, 3), jnp.float32)
    qat_layer = qwix.quantize_model(layer, quantizations.WeightSparsityProvider([rule]), x)

    out = qat_layer(x)

    w = layer.kernel.get_value()
    w_masked = w if sparsity_rule is None else sparsity_utils.sparsify(w, sparsity_rule, axis=1)
    w_q = _reference_fp8_roundtrip(np.asarray(w_masked), axis=1, bf16_scale=True)
    x_q = _reference_fp8_roundtrip(np.asarray(x), axis=0, bf16_scale=False)
    np.testing.assert_allclose(out, w_q @ x_q, rtol=1e-6, atol=1e-6)

  def test_param_param_dot_is_untouched(self):
    class ParamParamLayer(nnx.Module):

      def __init__(self):
        self.lhs = nnx.Param(jax.random.normal(jax.random.key(12), (4, 8), jnp.float32))
        self.rhs = nnx.Param(jax.random.normal(jax.random.key(13), (8, 6), jnp.float32))

      def __call__(self, x):
        del x
        return jax.lax.dot_general(
            self.lhs.get_value(), self.rhs.get_value(), _DOT_DIMS, preferred_element_type=jnp.float32
        )

    rule = quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
        rhs_sparsity_rule=_RULE_2_4, fp8_qat=True, op_names=("dot_general",)
    )
    layer = ParamParamLayer()
    dummy = jnp.zeros((1,), jnp.float32)
    qat_layer = qwix.quantize_model(layer, quantizations.WeightSparsityProvider([rule]), dummy)

    out = qat_layer(dummy)

    np.testing.assert_allclose(out, layer.lhs.get_value() @ layer.rhs.get_value(), rtol=1e-6)

  def test_batch_only_param_product_is_untouched(self):

    class ScaleLayer(nnx.Module):

      def __init__(self):
        self.scale = nnx.Param(jax.random.normal(jax.random.key(5), (8,), jnp.float32))

      def __call__(self, x):
        return jnp.einsum("bi,i->bi", x, self.scale.get_value())

    rule = quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
        rhs_sparsity_rule=_RULE_2_4, fp8_qat=True, op_names=("einsum",)
    )
    layer = ScaleLayer()
    x = jax.random.normal(jax.random.key(6), (3, 8), jnp.float32)

    out = qwix.quantize_model(layer, quantizations.WeightSparsityProvider([rule]), x)(x)

    np.testing.assert_allclose(out, x * layer.scale.get_value(), rtol=1e-6)

  def test_1d_norm_scale_contraction_is_untouched(self):
    """A 1-D (RMSNorm-like) scale is never 2:4-masked or FP8-quantized, even when contracted."""

    class NormLayer(nnx.Module):

      def __init__(self):
        self.scale = nnx.Param(jax.random.normal(jax.random.key(7), (8,), jnp.float32))

      def __call__(self, x):
        return jnp.einsum("bi,i->b", x, self.scale.get_value())

    rule = quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
        rhs_sparsity_rule=_RULE_2_4, fp8_qat=True, op_names=("einsum",)
    )
    layer = NormLayer()
    x = jax.random.normal(jax.random.key(8), (3, 8), jnp.float32)

    out = qwix.quantize_model(layer, quantizations.WeightSparsityProvider([rule]), x)(x)

    np.testing.assert_allclose(out, x @ layer.scale.get_value(), rtol=1e-5)

  def test_gradient_is_straight_through_and_masked(self):
    layer, qat_layer, x = self._quantized_layer(_RULE_2_4)
    upstream = jax.random.normal(jax.random.key(3), (3, 6), jnp.float32)

    def loss(model):
      return jnp.sum(model(x)[0] * upstream)

    grad = nnx.grad(loss)(qat_layer).kernel.get_value()

    keep = sparsity_utils.sparsify(layer.kernel.get_value(), _RULE_2_4, axis=0) != 0
    x_q = _reference_fp8_roundtrip(np.asarray(x), axis=1, bf16_scale=False)
    np.testing.assert_allclose(grad, np.where(keep, x_q.T @ upstream, 0.0), rtol=1e-5, atol=1e-6)


class Fp8QatTraceContextTest(parameterized.TestCase):
  """QAT must apply identically under plain jit (eval / GRPO old log-probs) and under value_and_grad (train)."""

  def _dense(self):
    """Builds a small `DenseGeneral` layer for jit vs. value_and_grad parity tests."""
    return linears.DenseGeneral(
        in_features_shape=16,
        out_features_shape=(4, 8),
        axis=-1,
        weight_dtype=jnp.dtype(jnp.float32),
        dtype=jnp.dtype(jnp.bfloat16),
        rngs=nnx.Rngs(params=0),
    )

  @parameterized.named_parameters(("sparse", _RULE_2_4), ("dense", None))
  def test_forward_same_under_jit_and_value_and_grad(self, sparsity_rule):
    rule = quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
        rhs_sparsity_rule=sparsity_rule, fp8_qat=True, op_names=("dot_general", "einsum")
    )
    x = jax.random.normal(jax.random.key(11), (2, 5, 16), jnp.float32).astype(jnp.bfloat16)
    qat = qwix.quantize_model(self._dense(), quantizations.WeightSparsityProvider([rule]), x)
    graphdef, params, rest = nnx.split(qat, nnx.Param, ...)

    def fwd(p):
      return nnx.merge(graphdef, p, rest, copy=True)(x).astype(jnp.float32)

    def loss(p):
      y = fwd(p)
      return jnp.sum(y), y

    eval_out = jax.jit(fwd)(params)
    (_, train_out) = jax.jit(lambda p: jax.value_and_grad(loss, has_aux=True)(p)[0])(params)
    graphdef0, params0, rest0 = nnx.split(self._dense(), nnx.Param, ...)
    plain = jax.jit(lambda p: nnx.merge(graphdef0, p, rest0, copy=True)(x).astype(jnp.float32))(params0)

    with self.subTest(name="eval_matches_train"):
      np.testing.assert_array_equal(np.asarray(eval_out), np.asarray(train_out))
    with self.subTest(name="qat_differs_from_plain_bf16"):
      self.assertFalse(np.allclose(np.asarray(eval_out), np.asarray(plain), rtol=0, atol=0))

  @parameterized.named_parameters(
      ("dense_remat_scan", (), True),
      ("dense_remat", (), False),
      ("moe_remat_scan", ("decoder_block=mixtral", *_MOE_OVERRIDES, "megablox=false", "sparse_matmul=false"), True),
  )
  def test_decoder_logits_same_under_jit_and_value_and_grad(self, extra, remat_with_scan):
    """Whole decoder: the fake-quantized op count and logits match between eval-style and train-style traces."""
    cfg = _config(
        "base_emb_dim=64",
        "base_mlp_dim=128",
        "base_num_query_heads=4",
        "base_num_kv_heads=2",
        "head_dim=16",
        "base_num_decoder_layers=2",
        "vocab_size=256",
        "max_target_length=16",
        "per_device_batch_size=1",
        "attention=dot_product",
        "dtype=bfloat16",
        "weight_dtype=float32",
        "scan_layers=false",
        "remat_policy=full",
        f"remat_unscanned_layers_with_scan={remat_with_scan}",
        "use_qwix_quantization=true",
        "weight_sparsity_n=2",
        "weight_sparsity_m=4",
        "weight_sparsity_fp8_qat=true",
        "weight_sparsity_layers=0",
        *extra,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh):
      model = model_creation_utils.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    shape = (cfg.global_batch_size_to_train_on, cfg.max_target_length)
    ids = jax.random.randint(jax.random.key(0), shape, 0, cfg.vocab_size)
    pos = jnp.broadcast_to(jnp.arange(cfg.max_target_length, dtype=jnp.int32), shape)
    seg = jnp.ones(shape, jnp.int32)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def fwd(p):
      m = nnx.merge(graphdef, p, rest, copy=True)
      return m(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, enable_dropout=False).astype(
          jnp.float32
      )

    counts = {"eval": 0, "train": 0}
    phase = "eval"
    real_ste = quantizations.fp8_e4m3_ste

    def spy(*args, **kwargs):
      counts[phase] += 1
      return real_ste(*args, **kwargs)

    with jax.set_mesh(mesh), mock.patch.object(quantizations, "fp8_e4m3_ste", spy):
      eval_logits = jax.jit(fwd)(params)
      phase = "train"
      train_logits = jax.jit(lambda p: jax.value_and_grad(lambda q: (jnp.sum(fwd(q)), fwd(q)), has_aux=True)(p)[0][1])(
          params
      )

    with self.subTest(name="eval_quantized_ops_positive"):
      self.assertGreater(counts["eval"], 0)
    with self.subTest(name="train_quantizes_same_ops_per_fwd"):
      # The train trace calls fwd twice (loss and aux); each call must quantize the same ops as the eval trace.
      self.assertEqual(counts["train"], 2 * counts["eval"])
    with self.subTest(name="logits_match"):
      np.testing.assert_allclose(np.asarray(eval_logits), np.asarray(train_logits), rtol=2e-2, atol=2e-2)

  @parameterized.named_parameters(
      ("whole_layer", ("weight_sparsity_layers=0",), False, 6),
      ("experts_only", ("weight_sparsity_layers=0", "weight_sparsity_experts_only=true"), False, 6),
      ("experts_only_layers", ("weight_sparsity_layers=", "weight_sparsity_experts_only_layers=0"), False, 6),
      ("whole_layer_sparse_matmul", ("weight_sparsity_layers=0",), True, 6),
      ("experts_only_sparse_matmul", ("weight_sparsity_layers=0", "weight_sparsity_experts_only=true"), True, 6),
      (
          "experts_only_layers_sparse_matmul",
          ("weight_sparsity_layers=", "weight_sparsity_experts_only_layers=0"),
          True,
          6,
      ),
  )
  def test_moe_expert_kernels_are_fp8_fake_quantized(self, scope, sparse_matmul, expected_expert_calls):
    """The routed-expert kernels [E, in, out] of a sparse MoE layer get FP8 QAT for every sparse scope."""
    cfg = _config(
        "model_name=gemma4-26b",
        "override_model_config=true",
        "base_num_decoder_layers=2",
        "base_emb_dim=64",
        "base_mlp_dim=32",
        "base_moe_mlp_dim=32",
        "base_num_query_heads=4",
        "base_num_kv_heads=2",
        "global_num_kv_heads=1",
        "head_dim=16",
        "global_head_dim=32",
        "num_experts=4",
        "num_experts_per_tok=2",
        "vocab_size=256",
        "max_target_length=16",
        "per_device_batch_size=1",
        "attention=dot_product",
        "dtype=bfloat16",
        "weight_dtype=float32",
        "scan_layers=false",
        "megablox=false",
        f"sparse_matmul={sparse_matmul}",
        "use_qwix_quantization=true",
        "weight_sparsity_n=2",
        "weight_sparsity_m=4",
        "weight_sparsity_fp8_qat=true",
        *scope,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh):
      model = model_creation_utils.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    shape = (cfg.global_batch_size_to_train_on, cfg.max_target_length)
    ids = jax.random.randint(jax.random.key(0), shape, 0, cfg.vocab_size)
    pos = jnp.broadcast_to(jnp.arange(cfg.max_target_length, dtype=jnp.int32), shape)
    seg = jnp.ones(shape, jnp.int32)
    expert_calls = []
    all_calls = []
    real_ste = quantizations.fp8_e4m3_ste
    emb, mlp = cfg.emb_dim, cfg.moe_mlp_dim
    expert_shapes = {(cfg.num_experts, emb, mlp), (cfg.num_experts, mlp, emb)}

    def spy(x, *args, **kwargs):
      all_calls.append(tuple(getattr(x, "shape", ())))
      if tuple(getattr(x, "shape", ())) in expert_shapes:
        expert_calls.append(tuple(x.shape))
      return real_ste(x, *args, **kwargs)

    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def fwd(p):
      m = nnx.merge(graphdef, p, rest, copy=True)
      return m(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, enable_dropout=False)

    with jax.set_mesh(mesh), mock.patch.object(quantizations, "fp8_e4m3_ste", spy):
      jax.eval_shape(fwd, params)

    # wi_0, wi_1 and wo of layer 0 (sparse) and layer 1 (dense FP8 fallback) are each fake-quantized once (6 calls)
    # under both sparse_matmul=True and sparse_matmul=False.
    self.assertLen(
        expert_calls,
        expected_expert_calls,
        f"expert kernels not FP8-QAT'd for {scope}: experts={expert_calls} all={all_calls}",
    )


class Fp8QatRulesTest(parameterized.TestCase):

  def test_rules_with_fp8_qat(self):
    config = _config(
        "weight_sparsity_n=2",
        "weight_sparsity_m=4",
        "use_qwix_quantization=true",
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_layers=0,2",
        "weight_sparsity_fp8_qat=true",
    )

    rules = _get_weight_sparsity_rules(config)

    self.assertLen(rules, 3)
    router, sparse_rule, dense_rule = rules[0], rules[1], rules[2]
    assert sparse_rule.rhs_sparsity_rule is not None
    # pylint: disable=protected-access
    expected_router_path = quantizations._get_router_proj_unquantized_rule().module_path
    with self.subTest(name="router_unquantized"):
      self.assertEqual(router.module_path, expected_router_path)
      self.assertEqual(router.op_names, ("dot_general", "einsum"))
      self.assertFalse(router.fp8_qat)
    with self.subTest(name="sparse_rule"):
      self.assertTrue(sparse_rule.fp8_qat)
      self.assertEqual(sparse_rule.rhs_sparsity_rule.n, 2)
      self.assertEqual(sparse_rule.rhs_sparsity_rule.m, 4)
      self.assertEqual(sparse_rule.op_names, ("dot_general", "einsum", "gmm"))
      self.assertEqual(sparse_rule.fp8_qat_rounding, "convert")
    with self.subTest(name="dense_fallback_rule"):
      self.assertTrue(dense_rule.fp8_qat)
      self.assertIsNone(dense_rule.rhs_sparsity_rule)
      self.assertEqual(dense_rule.fp8_qat_rounding, "convert")
      self.assertIsNotNone(re.fullmatch(dense_rule.module_path, "decoder/layers_1/self_attention/query"))
      self.assertIsNotNone(re.fullmatch(dense_rule.module_path, "decoder/layers_3/mlp/moe_block/shared_experts/wi_0"))
      self.assertIsNotNone(re.fullmatch(dense_rule.module_path, "decoder/layers/self_attention/query"))
      self.assertIsNotNone(
          re.fullmatch(dense_rule.module_path, "decoder/scanned_blocks/global_layer/self_attention/query")
      )
      self.assertIsNone(re.fullmatch(dense_rule.module_path, "decoder/logits_dense"))
    with self.subTest(name="provider_type"):
      self.assertIsInstance(quantizations.get_qt_provider(config), quantizations.WeightSparsityProvider)

  @parameterized.named_parameters(
      ("emulated", "emulated"),
      ("barrier", "barrier"),
      ("convert", "convert"),
  )
  def test_fp8_qat_rounding_is_plumbed_into_rules(self, mode):
    config = _config(
        "weight_sparsity_n=2",
        "weight_sparsity_m=4",
        "use_qwix_quantization=true",
        "scan_layers=false",
        "weight_sparsity_fp8_qat=true",
        f"weight_sparsity_fp8_qat_rounding={mode}",
    )

    qat_rules = [r for r in _get_weight_sparsity_rules(config) if r.fp8_qat]

    self.assertNotEmpty(qat_rules)
    self.assertTrue(all(r.fp8_qat_rounding == mode for r in qat_rules))

  def test_hybrid_experts_only_layers_with_fp8_qat_rules(self):
    cfg = _config(
        *_MOE_OVERRIDES,
        "base_num_decoder_layers=4",
        "scan_layers=false",
        "use_qwix_quantization=true",
        "weight_sparsity_n=1",
        "weight_sparsity_m=4",
        "weight_sparsity_fp8_qat=true",
        "weight_sparsity_layers=0",
        "weight_sparsity_experts_only_layers=1,3",
    )

    rules = _get_weight_sparsity_rules(cfg)

    self.assertLen(rules, 4)
    # 0: unquantized router, 1: whole layer 0 (1:4 + FP8),
    # 2: experts-only layers 1,3 (1:4 gmm + FP8), 3: dense FP8 fallback.
    with self.subTest(name="whole_layer_rule"):
      self.assertEqual(rules[1].module_path, "decoder/layers(?:_|/(?:layers/)?)(0)/.*")
      self.assertTrue(rules[1].fp8_qat)
      self.assertIsNotNone(rules[1].rhs_sparsity_rule)
    with self.subTest(name="experts_only_rule"):
      self.assertEqual(rules[2].module_path, "decoder/layers(?:_|/(?:layers/)?)(1|3)/.*")
      self.assertEqual(rules[2].op_names, ("gmm",))
      self.assertTrue(rules[2].fp8_qat)
      self.assertIsNotNone(rules[2].rhs_sparsity_rule)
    with self.subTest(name="dense_fallback_rule"):
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_1/self_attention/query"))
      self.assertIsNotNone(re.fullmatch(rules[3].module_path, "decoder/layers_2/mlp/moe_block/shared_experts/wi_0"))
      self.assertTrue(rules[3].fp8_qat)
      self.assertIsNone(rules[3].rhs_sparsity_rule)

  def test_hybrid_submodule_layers_and_ple_exclusion_with_fp8_qat(self):
    cfg = _config(
        "base_num_decoder_layers=4",
        "scan_layers=false",
        "use_qwix_quantization=true",
        "weight_sparsity_n=2",
        "weight_sparsity_m=4",
        "weight_sparsity_mlp_layers=0,2",
        "weight_sparsity_attn_layers=0",
        "hidden_size_per_layer_input=16",
        "weight_sparsity_fp8_qat=true",
    )

    rules = _get_weight_sparsity_rules(cfg)

    self.assertLen(rules, 5)
    # 0: router, 1: PLE exclusion, 2: sparse MLP layers, 3: sparse attn layers, 4: dense FP8 fallback.
    ple_rule, mlp_rule, attn_rule, dense_rule = rules[1], rules[2], rules[3], rules[4]
    with self.subTest(name="ple_stays_unquantized_and_dense"):
      self.assertFalse(ple_rule.fp8_qat)
      self.assertIsNone(ple_rule.rhs_sparsity_rule)
      self.assertIsNotNone(re.fullmatch(ple_rule.module_path, "decoder/layers_0/per_layer_input_gate"))
      self.assertIsNotNone(re.fullmatch(ple_rule.module_path, "decoder/layers_0/per_layer_projection"))
    with self.subTest(name="sparse_mlp_and_attn_have_fp8_qat"):
      self.assertTrue(mlp_rule.fp8_qat)
      self.assertIsNotNone(mlp_rule.rhs_sparsity_rule)
      self.assertTrue(attn_rule.fp8_qat)
      self.assertIsNotNone(attn_rule.rhs_sparsity_rule)
      self.assertEqual(attn_rule.op_names, ("dot_general", "einsum"))
    with self.subTest(name="dense_fallback_excludes_ple_and_logits"):
      self.assertTrue(dense_rule.fp8_qat)
      self.assertIsNone(dense_rule.rhs_sparsity_rule)
      self.assertIsNone(re.fullmatch(dense_rule.module_path, "decoder/layers_0/per_layer_input_gate"))
      self.assertIsNone(re.fullmatch(dense_rule.module_path, "decoder/logits_dense"))

  @parameterized.named_parameters(
      ("deepseek_dense_layer", "decoder/dense_layers_0/mlp/wi_0", True),
      ("deepseek_moe_layer_direct", "decoder/moe_layers_0/DeepSeekMoeBlock_0", True),
      ("glm5_moe_layer_nested", "decoder/moe_layers_2/DeepSeekMoeBlock_0/wi_0", True),
      ("direct_moe_block", "decoder/layers_0/MoeBlock_0", True),
      ("llama4_moe_block", "decoder/layers_0/Llama4MoEBlock_0", True),
      ("gpt_oss_mlp", "decoder/layers_0/GptOssMlp/wi", True),
      ("gpt_oss_attention", "decoder/layers_0/GptOssAttention/query", True),
      ("kda_attention", "decoder/layers_0/kda/q_proj", True),
      ("linear_attn", "decoder/layers_0/linear_attn/in_proj", True),
      ("m3_sequential_self_attn", "decoder/layers/layers/1/self_attn/q_proj", True),
      ("cycles_self_attention", "decoder/cycles/0/self_attention/query", True),
      ("logits_dense_excluded", "decoder/logits_dense", False),
      ("ple_gate_excluded", "decoder/layers_0/per_layer_input_gate", False),
      ("ple_root_excluded", "decoder/ple/per_layer_projection", False),
  )
  def test_dense_fallback_regex_covers_multi_arch_paths(self, path, should_match):
    config = _config(
        "weight_sparsity_n=2",
        "weight_sparsity_m=4",
        "use_qwix_quantization=true",
        "scan_layers=false",
        "base_num_decoder_layers=4",
        "weight_sparsity_layers=0",
        "weight_sparsity_fp8_qat=true",
    )
    dense_rule = _get_weight_sparsity_rules(config)[-1]

    matched = re.fullmatch(dense_rule.module_path, path) is not None

    self.assertEqual(matched, should_match, f"path={path!r} pattern={dense_rule.module_path!r}")

  def test_default_rules_have_no_fp8_qat(self):
    config = _config("weight_sparsity_n=2", "weight_sparsity_m=4", "use_qwix_quantization=true")

    rules = _get_weight_sparsity_rules(config)

    self.assertLen(rules, 2)
    self.assertFalse(any(r.fp8_qat for r in rules))
    self.assertEqual(rules[0].op_names, ("dot_general",))

  @parameterized.named_parameters(
      ("missing_sparsity", ("weight_sparsity_fp8_qat=true",), "weight_sparsity_fp8_qat requires"),
      (
          "with_quantization_fp8",
          ("weight_sparsity_n=2", "weight_sparsity_m=4", "quantization=fp8", "weight_sparsity_fp8_qat=true"),
          "weight_sparsity_fp8_qat requires",
      ),
      (
          "invalid_rounding",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "weight_sparsity_fp8_qat=true",
              "weight_sparsity_fp8_qat_rounding=bogus",
          ),
          "weight_sparsity_fp8_qat_rounding",
      ),
      (
          "with_fp8_moe_fake_quant",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "weight_sparsity_fp8_qat=true",
              "fp8_moe_fake_quant=true",
          ),
          "double fake-quantize",
      ),
      (
          "with_fp4_moe_fake_quant",
          (
              "weight_sparsity_n=2",
              "weight_sparsity_m=4",
              "use_qwix_quantization=true",
              "weight_sparsity_fp8_qat=true",
              "moe_fake_quant_dtype=fp4",
          ),
          "double fake-quantize",
      ),
  )
  def test_maxtext_config_rejects_invalid_fp8_qat_options(self, overrides, error):
    with self.assertRaisesRegex(ValueError, error):
      _config(*overrides)

  @parameterized.named_parameters(
      ("missing_sparsity", {"weight_sparsity_fp8_qat": True}, "weight_sparsity_fp8_qat requires"),
      (
          "with_quantization_fp8",
          {
              "weight_sparsity_n": 2,
              "weight_sparsity_m": 4,
              "quantization": "fp8",
              "weight_sparsity_fp8_qat": True,
          },
          "weight_sparsity_fp8_qat requires",
      ),
      (
          "invalid_rounding",
          {
              "weight_sparsity_n": 2,
              "weight_sparsity_m": 4,
              "use_qwix_quantization": True,
              "weight_sparsity_fp8_qat": True,
              "weight_sparsity_fp8_qat_rounding": "bogus",
          },
          "weight_sparsity_fp8_qat_rounding",
      ),
      (
          "with_fp8_moe_fake_quant",
          {
              "weight_sparsity_n": 2,
              "weight_sparsity_m": 4,
              "use_qwix_quantization": True,
              "weight_sparsity_fp8_qat": True,
              "fp8_moe_fake_quant": True,
          },
          "double fake-quantize",
      ),
      (
          "with_fp4_moe_fake_quant",
          {
              "weight_sparsity_n": 2,
              "weight_sparsity_m": 4,
              "use_qwix_quantization": True,
              "weight_sparsity_fp8_qat": True,
              "moe_fake_quant_dtype": "fp4",
          },
          "double fake-quantize",
      ),
  )
  def test_rl_config_rejects_invalid_fp8_qat_options(self, overrides, error):
    with self.assertRaisesRegex(ValueError, error):
      config_types.RLConfig(run_name="test", model_name="qwen3-4b", **overrides)

  def test_rl_config_accepts_valid_fp8_qat_option(self):
    config = config_types.RLConfig(
        run_name="test",
        model_name="qwen3-4b",
        weight_sparsity_n=2,
        weight_sparsity_m=4,
        use_qwix_quantization=True,
        weight_sparsity_fp8_qat=True,
        weight_sparsity_fp8_qat_rounding="emulated",
    )
    with self.subTest(name="fp8_qat_enabled"):
      self.assertTrue(config.weight_sparsity_fp8_qat)
    with self.subTest(name="rounding_mode"):
      self.assertEqual(config.weight_sparsity_fp8_qat_rounding, "emulated")


class MoeExpertFp8QatTest(parameterized.TestCase):
  """The routed-expert path bypasses `dot_general`, so `moe.py` applies FP8 QAT after N:M masking."""

  def _moe(self, *, emb_dim: int = 16, moe_mlp_dim: int = 32):
    """Builds a tiny `RoutedMoE` module, device mesh, and input activations for FP8 QAT tests."""
    cfg = _config(
        "num_experts=4",
        "num_experts_per_tok=2",
        f"base_emb_dim={emb_dim}",
        f"base_mlp_dim={moe_mlp_dim}",
        f"base_moe_mlp_dim={moe_mlp_dim}",
        "megablox=false",
        "sparse_matmul=false",
        "per_device_batch_size=1",
        "max_target_length=8",
        "dtype=float32",
        "weight_dtype=float32",
        "use_qwix_quantization=true",
        "weight_sparsity_n=2",
        "weight_sparsity_m=4",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=cfg.dtype,
        rngs=nnx.Rngs(params=0),
    )
    x = jax.random.normal(jax.random.key(4), (jax.device_count(), 8, emb_dim), jnp.float32)
    return model, mesh, x

  def _quantize_moe(self, model, mesh, x, *, fp8_qat: bool):
    """Wraps `RoutedMoE` with `qwix.quantize_model` using `WeightSparsityProvider`."""
    op_names = ("dot_general", "einsum", "gmm") if fp8_qat else ("dot_general", "gmm")
    rules = [
        quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
            module_path=r".*gate.*",
            weight_qtype=None,
            act_qtype=None,
            bwd_qtype=None,
            rhs_sparsity_rule=None,
            op_names=("dot_general", "einsum"),
        ),
        quantizations.WeightSparsityRule(  # pylint: disable=unexpected-keyword-arg
            module_path=".*",
            rhs_sparsity_rule=_RULE_2_4,
            fp8_qat=fp8_qat,
            op_names=op_names,
        ),
    ]
    with jax.set_mesh(mesh):
      return qwix.quantize_model(model, quantizations.WeightSparsityProvider(rules), x)

  def _assert_masked_expert_ste_call(self, call_record, mask_ok, name):
    """Asserts an expert kernel `fp8_e4m3_ste` call received a 2:4-masked weight with bf16 scale on axis 1."""
    axes, bf16 = call_record
    with self.subTest(name=f"{name}_axes_and_scale"):
      self.assertEqual((axes, bf16), ((1,), True))
    with self.subTest(name=f"{name}_2_of_4_masked"):
      self.assertTrue(bool(mask_ok))

  @parameterized.named_parameters(
      ("distinct_emb_and_mlp", 16, 32),
      ("equal_emb_and_mlp", 16, 16),
  )
  def test_expert_kernels_are_masked_then_fp8_quantized(self, emb_dim, moe_mlp_dim):
    model, mesh, x = self._moe(emb_dim=emb_dim, moe_mlp_dim=moe_mlp_dim)
    sparse_model = self._quantize_moe(model, mesh, x, fp8_qat=False)
    qat_model = self._quantize_moe(model, mesh, x, fp8_qat=True)
    real_ste = quantizations.fp8_e4m3_ste
    calls = []
    mask_checks = []

    def spy(v, reduce_axes, round_scale_bf16, **kwargs):
      calls.append((tuple(reduce_axes), round_scale_bf16))
      if v.ndim == 3:
        groups = jnp.moveaxis(v, 1, -1).reshape(-1, 4)
        mask_checks.append(jnp.all(jnp.count_nonzero(groups, axis=-1) <= 2))
      return real_ste(v, reduce_axes, round_scale_bf16, **kwargs)

    @nnx.jit
    def run_sparse(m, inp):
      return m(inp)[0]

    @nnx.jit
    def run_qat(m, inp):
      return m(inp)[0], tuple(mask_checks)

    with jax.set_mesh(mesh):
      out_sparse = run_sparse(sparse_model, x)
      with mock.patch.object(quantizations, "fp8_e4m3_ste", spy):
        out_qat, concrete_masks = run_qat(qat_model, x)

    self.assertLen(calls, 4)
    self._assert_masked_expert_ste_call(calls[0], concrete_masks[0], "wi_0")
    self._assert_masked_expert_ste_call(calls[1], concrete_masks[1], "wi_1")
    self._assert_masked_expert_ste_call(calls[2], concrete_masks[2], "wo")
    with self.subTest(name="activations_f32_scale"):
      self.assertEqual(calls[3], ((-1,), False))
    with self.subTest(name="output_finite_and_close_to_sparse"):
      self.assertTrue(np.all(np.isfinite(out_qat)))
      self.assertFalse(np.allclose(out_qat, out_sparse, rtol=0, atol=0))
      np.testing.assert_allclose(out_qat, out_sparse, rtol=0.1, atol=0.1)


if __name__ == "__main__":
  absltest.main()
