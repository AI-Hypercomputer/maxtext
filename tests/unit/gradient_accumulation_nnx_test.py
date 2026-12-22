# Copyright 2025-2026 Google LLC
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

"""Unit tests for the NNX branch of gradient_accumulation_loss_and_grad."""

# pylint: disable=too-many-positional-arguments

import unittest
from dataclasses import dataclass

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from qwix._src.core import qarray

from maxtext.common.common_types import ShardMode
from maxtext.trainers.pre_train import train
from maxtext.utils import gradient_accumulation


@dataclass
class _Cfg:
  """Minimal config for gradient_accumulation_loss_and_grad."""

  gradient_accumulation_steps: int = 2
  use_tunix_gradient_accumulation: bool = False
  shard_optimizer_over_data: bool = False
  parameter_memory_host_offload: bool = False
  shard_mode: int = ShardMode.AUTO
  ici_data_parallelism: int = 1
  debug_sharding: bool = False
  training_objective: str = "causal_lm"
  use_tunix_gradient_accumulation: bool = False


class _TinyNNX(nnx.Module):
  """Single linear layer NNX model."""

  def __init__(self, rngs: nnx.Rngs):
    self.linear = nnx.Linear(2, 1, rngs=rngs)

  def __call__(self, x):
    return self.linear(x)


class _CausalLMCfg(_Cfg):
  """Minimal config schema read by `train.loss_fn` and `gradient_accumulation_loss_and_grad`."""

  vocab_size: int = 8
  max_target_length: int = 4
  logical_global_batch_size_to_train_on: int | None = None
  attention_type: str = "global"
  num_vocab_tiling: int = 1
  num_experts: int = 1
  z_loss_multiplier: float = 1e-4
  moe_dropless_fallback: str = "none"

  def __init__(self, **kwargs):
    super().__init__()
    self.__dict__.update(kwargs)

  def __getattr__(self, _):
    return 0


class _TinyCausalLMNNX(nnx.Module):
  """Per-row independent causal-LM NNX module compatible with `train.loss_fn`."""

  def __init__(self, vocab_size: int, hidden_dim: int, mesh: Mesh, rngs: nnx.Rngs, probe=None):
    self.embed = nnx.Embed(num_embeddings=vocab_size, features=hidden_dim, rngs=rngs)
    self.proj = nnx.Linear(hidden_dim, vocab_size, rngs=rngs)
    self.mesh, self._probe = mesh, probe

  def __call__(self, decoder_input_tokens, **kwargs):
    del kwargs
    logits = self.proj(jnp.tanh(self.embed(decoder_input_tokens)))
    return self._probe(logits) if self._probe is not None else logits


def _fake_loss_fn(model, config, data, dropout_rng, params, is_train=True):
  """A loss_fn shaped like the production loss_fn but for a tiny linear model.

  Returns (loss, aux) where aux follows the schema gradient_accumulation_loss_and_grad
  reads from: xent_sum / total_weights / moe_lb_loss / indexer_loss / mtp_loss.
  """
  del config, dropout_rng, params, is_train
  pred = model(data["inputs"])
  per_sample_loss = jnp.mean((pred - data["targets"]) ** 2, axis=-1)
  xent_sum = jnp.sum(per_sample_loss)
  total_weights = jnp.array(per_sample_loss.shape[0], dtype=jnp.float32)
  aux = {
      "xent_sum": xent_sum,
      "total_weights": total_weights,
      "moe_lb_loss": jnp.array(0.0),
      "indexer_loss": jnp.array(0.0),
      "mtp_loss": jnp.array(0.0),
  }
  return xent_sum, aux


def _dropped_frac_loss_fn(model, config, data, dropout_rng, params, is_train=True):
  """`_fake_loss_fn` plus a per-layer `moe_dropped_frac` that differs between the two microbatches."""
  xent_sum, aux = _fake_loss_fn(model, config, data, dropout_rng, params, is_train=is_train)
  first_input = data["inputs"][0, 0]
  aux["moe_dropped_frac"] = jnp.where(first_input < 1.0, jnp.array([0.2, 0.6]), jnp.array([0.4, 0.8]))
  return xent_sum, aux


def _zero_weight_loss_fn(model, config, data, dropout_rng, params, is_train=True):
  """Produces model-dependent sums with a zero token denominator."""
  del config, dropout_rng, params, is_train
  xent_sum = jnp.sum(model(data["inputs"]) ** 2) + 1.0
  aux = {
      "xent_sum": xent_sum,
      "total_weights": jnp.array(0.0),
      "moe_lb_loss": jnp.array(0.0),
      "indexer_loss": jnp.array(0.0),
      "mtp_loss": jnp.array(0.0),
  }
  return xent_sum, aux


def _normalized_loss_fn(model, config, data, dropout_rng, params, is_train=True):
  """Produces the per-microbatch normalized loss used by Tunix accumulation."""
  xent_sum, aux = _fake_loss_fn(model, config, data, dropout_rng, params, is_train=is_train)
  return xent_sum / aux["total_weights"], aux


def _make_cotangent_clip(bound):
  """Identity forward; the backward clips the cotangent to [-bound, bound].

  This stands in for a static (fixed-range) fp8 calibration of backward cotangents, e.g.
  bwd_quantization_calibration_method=fixed,0.01, which saturates values outside the range.
  """

  @jax.custom_vjp
  def clip(x):
    return x

  def fwd(x):
    return x, None

  def bwd(_, g):
    return (jnp.clip(g, -bound, bound),)

  clip.defvjp(fwd, bwd)
  return clip


def _make_fixed_fp8_bwd_probe(seen, quantize=True):
  """Identity forward; the backward records its cotangent, then (if quantize) quantizes it with qwix e5m2 `fixed,0.01`.

  This is the recipe's backward calibration (bwd_quantization_calibration_method=fixed,0.01): a static per-tensor
  range, so a cotangent larger than the range saturates.
  """

  @jax.custom_vjp
  def probe(x):
    return x

  def fwd(x):
    return x, None

  def bwd(_, g):
    jax.debug.callback(lambda v: seen.append(np.asarray(v)), g)
    if not quantize:
      return (g,)
    how = qarray.HowToQuantize(qtype=jnp.float8_e5m2, tiled_axes={}, calibration_method="fixed,0.01")
    return (qarray.dequantize(qarray.quantize(g, how)).astype(g.dtype),)

  probe.defvjp(fwd, bwd)
  return probe


class TestGradientAccumulationNNX(unittest.TestCase):
  """Cover the NNX path of gradient_accumulation_loss_and_grad."""

  def setUp(self):
    self.model = _TinyNNX(rngs=nnx.Rngs(0))
    self.cfg = _Cfg(gradient_accumulation_steps=2)
    # 4 examples → 2 microbatches of 2 each
    self.data = {
        "inputs": jnp.arange(8.0).reshape(4, 2),
        "targets": jnp.zeros((4, 1)),
    }

  def _params_shardings(self):
    """Build a per-leaf NamedSharding tree shaped like nnx.split(model, nnx.Param, ...)[1].

    Uses a trivial single-device mesh so jax.lax.with_sharding_constraint accepts the
    sharding without contradicting the actual device topology.
    """
    _, params, _ = nnx.split(self.model, nnx.Param, ...)
    mesh = Mesh(
        np.array(jax.local_devices()[:1]).reshape(
            1,
        ),
        ("x",),
    )
    ns = NamedSharding(mesh, PartitionSpec())
    return jax.tree.map(lambda _: ns, params)

  def test_nnx_path_runs_and_returns_grad_for_every_param(self):
    """The NNX branch must call nnx.value_and_grad and return one gradient per Param."""
    loss, aux, raw_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
        _fake_loss_fn,
        self.cfg,
        self.model,
        params=None,  # NNX branch ignores params
        params_shardings=self._params_shardings(),
        data=self.data,
        dropout_rng=None,
    )
    self.assertTrue(jnp.isfinite(loss))
    self.assertIn("xent_sum", aux)
    self.assertIn("total_weights", aux)
    grad_leaves = jax.tree.leaves(raw_grads)
    self.assertEqual(len(grad_leaves), 2)  # linear.kernel + linear.bias
    for g in grad_leaves:
      self.assertTrue(jnp.all(jnp.isfinite(g)))

  def test_moe_dropped_frac_is_averaged_over_microbatches(self):
    """GA=2 logs the mean per-layer dropped fraction (a fraction in [0, 1]), not the sum over microbatches."""
    _, aux, _ = gradient_accumulation.gradient_accumulation_loss_and_grad(
        _dropped_frac_loss_fn,
        self.cfg,
        self.model,
        params=None,
        params_shardings=self._params_shardings(),
        data=self.data,
        dropout_rng=None,
    )
    np.testing.assert_allclose(np.asarray(aux["moe_dropped_frac"]), [0.3, 0.7], rtol=0, atol=1e-7)
    self.assertTrue(bool(jnp.all((aux["moe_dropped_frac"] >= 0.0) & (aux["moe_dropped_frac"] <= 1.0))))

  def test_positive_weights_match_direct_causal_batch(self):
    """The guarded denominator preserves ordinary causal accumulation."""
    kernel = self.model.linear.kernel.get_value()
    bias = self.model.linear.bias.get_value()

    def direct_loss(kernel, bias):
      predictions = self.data["inputs"] @ kernel + bias
      return jnp.mean((predictions - self.data["targets"]) ** 2)

    expected_loss, expected_grads = jax.value_and_grad(direct_loss, argnums=(0, 1))(kernel, bias)
    loss, _, raw_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
        _fake_loss_fn,
        self.cfg,
        self.model,
        params=None,
        params_shardings=self._params_shardings(),
        data=self.data,
        dropout_rng=None,
    )

    np.testing.assert_allclose(loss, expected_loss, rtol=1e-6)
    np.testing.assert_allclose(raw_grads["linear"]["kernel"].get_value(), expected_grads[0], rtol=1e-6)
    np.testing.assert_allclose(raw_grads["linear"]["bias"].get_value(), expected_grads[1], rtol=1e-6)

  def test_backward_cotangents_keep_ga1_magnitude(self):
    """A range-limited backward sees the same cotangents under GA as without it.

    The manual GA loss is the token-summed xent. Differentiated as is, its cotangents are W times the GA=1 ones and a
    fixed-range backward calibration saturates them. The accumulation scales the differentiated loss by 1 / (token
    capacity), so the GA=2 gradient equals the GA=1 gradient of the same batch through the same clipped backward.
    """
    self.cfg.global_batch_size_to_train_on = 4
    self.cfg.max_target_length = 1  # token capacity 4 = total_weights of the 4-example batch
    kernel = self.model.linear.kernel.get_value()
    bias = self.model.linear.bias.get_value()
    preds = self.data["inputs"] @ kernel + bias
    ga1_cotangent = jnp.max(jnp.abs(2.0 * (preds - self.data["targets"]) / 4.0))
    bound = float(1.5 * ga1_cotangent)
    # The unscaled xent_sum cotangent (4x the GA=1 one) must exceed the bound, or this test checks nothing.
    self.assertGreater(float(jnp.max(jnp.abs(2.0 * (preds - self.data["targets"])))), bound)
    clip = _make_cotangent_clip(bound)

    def direct_loss(kernel, bias):
      predictions = clip(self.data["inputs"] @ kernel + bias)
      return jnp.mean((predictions - self.data["targets"]) ** 2)

    def clipped_loss_fn(model, config, data, dropout_rng, params, is_train=True):
      del config, dropout_rng, params, is_train
      per_sample_loss = jnp.mean((clip(model(data["inputs"])) - data["targets"]) ** 2, axis=-1)
      xent_sum = jnp.sum(per_sample_loss)
      aux = {
          "xent_sum": xent_sum,
          "total_weights": jnp.array(per_sample_loss.shape[0], dtype=jnp.float32),
          "moe_lb_loss": jnp.array(0.0),
          "indexer_loss": jnp.array(0.0),
          "mtp_loss": jnp.array(0.0),
      }
      return xent_sum, aux

    expected_grads = jax.grad(direct_loss, argnums=(0, 1))(kernel, bias)
    _, _, raw_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
        clipped_loss_fn,
        self.cfg,
        self.model,
        params=None,
        params_shardings=self._params_shardings(),
        data=self.data,
        dropout_rng=None,
    )
    np.testing.assert_allclose(raw_grads["linear"]["kernel"].get_value(), expected_grads[0], rtol=1e-6)
    np.testing.assert_allclose(raw_grads["linear"]["bias"].get_value(), expected_grads[1], rtol=1e-6)

  def test_ga2_cotangent_at_fixed_quantizer_matches_total_batch(self):
    """GA=2 feeds a fixed-range fp8 backward quantizer the GA=1 cotangent of the concatenated batch.

    With 2N = 8 sequences of one token, the GA=1 loss is the mean over 8, so the cotangent of each per-token loss is
    1/(2N) = 0.125. Under GA=2 the accumulation scales each microbatch's token-summed loss by 1/S with
    S = global_batch_size_to_train_on (8, which includes the GA factor) x max_target_length (1), so the cotangent
    must be 0.125 as well (it was 1 before the fix); that probe only records. A second probe with the recipe's e5m2
    `fixed,0.01` quantizer sits on the predictions, and the final gradient must equal the GA=1 gradient of the
    concatenated batch.
    """
    self.cfg.global_batch_size_to_train_on = 8
    self.cfg.max_target_length = 1
    inputs = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(8, 2)
    kernel = self.model.linear.kernel.get_value()
    bias = self.model.linear.bias.get_value()
    preds = inputs @ kernel + bias
    residual = jnp.linspace(-0.03, 0.035, 8, dtype=jnp.float32).reshape(8, 1)
    data = {"inputs": inputs, "targets": preds - residual}
    # d(mean over 8 of r^2)/d pred = 2r/8, at most 0.00875 < 0.01; unscaled (2r, up to 0.07) it would saturate.
    self.assertLess(float(jnp.max(jnp.abs(2.0 * residual / 8.0))), 0.01)
    self.assertGreater(float(jnp.max(jnp.abs(2.0 * residual))), 0.01)

    seen_ga1_tok, seen_ga1_pred, seen_ga2_tok, seen_ga2_pred = [], [], [], []

    def direct_loss(kernel, bias):
      tok_probe = _make_fixed_fp8_bwd_probe(seen_ga1_tok, quantize=False)
      pred_probe = _make_fixed_fp8_bwd_probe(seen_ga1_pred)
      predictions = pred_probe(inputs @ kernel + bias)
      per_token = tok_probe(jnp.mean((predictions - data["targets"]) ** 2, axis=-1))
      return jnp.mean(per_token)

    def probed_loss_fn(model, config, data, dropout_rng, params, is_train=True):
      del config, dropout_rng, params, is_train
      tok_probe = _make_fixed_fp8_bwd_probe(seen_ga2_tok, quantize=False)
      pred_probe = _make_fixed_fp8_bwd_probe(seen_ga2_pred)
      per_token = tok_probe(jnp.mean((pred_probe(model(data["inputs"])) - data["targets"]) ** 2, axis=-1))
      xent_sum = jnp.sum(per_token)
      aux = {
          "xent_sum": xent_sum,
          "total_weights": jnp.array(per_token.shape[0], dtype=jnp.float32),
          "moe_lb_loss": jnp.array(0.0),
          "indexer_loss": jnp.array(0.0),
          "mtp_loss": jnp.array(0.0),
      }
      return xent_sum, aux

    expected_grads = jax.grad(direct_loss, argnums=(0, 1))(kernel, bias)
    _, _, raw_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
        probed_loss_fn,
        self.cfg,
        self.model,
        params=None,
        params_shardings=self._params_shardings(),
        data=data,
        dropout_rng=None,
    )
    jax.effects_barrier()

    # Per-token cotangent: GA=1 on the 8-sequence batch sees 1/8 on every token; GA=2 sees the same, twice.
    self.assertEqual(len(seen_ga1_tok), 1)
    self.assertEqual(len(seen_ga2_tok), 2)
    np.testing.assert_array_equal(seen_ga1_tok[0], np.full((8,), 0.125, np.float32))
    for tok in seen_ga2_tok:
      np.testing.assert_array_equal(tok, np.full((4,), 0.125, np.float32))
    # Cotangent at the fp8 quantizer on the predictions. The accumulation splits the batch with a stride of GA
    # (microbatch k holds rows k, k + GA, ...), so microbatch k must see rows k::2 of the GA=1 cotangent.
    self.assertEqual(len(seen_ga2_pred), 2)
    for k, pred_cot in enumerate(seen_ga2_pred):
      np.testing.assert_allclose(pred_cot, seen_ga1_pred[0][k::2], rtol=1e-6, atol=0)
    self.assertLess(float(np.max(np.abs(seen_ga1_pred[0]))), 0.01)
    np.testing.assert_allclose(raw_grads["linear"]["kernel"].get_value(), expected_grads[0], rtol=1e-6)
    np.testing.assert_allclose(raw_grads["linear"]["bias"].get_value(), expected_grads[1], rtol=1e-6)

  def test_tunix_block_diffusion_uses_accumulation_step_divisor(self):
    self.cfg.training_objective = "block_diffusion"
    self.cfg.use_tunix_gradient_accumulation = True
    kernel = self.model.linear.kernel.get_value()
    bias = self.model.linear.bias.get_value()

    def direct_loss(kernel, bias):
      predictions = self.data["inputs"] @ kernel + bias
      return jnp.mean((predictions - self.data["targets"]) ** 2)

    expected_loss, expected_grads = jax.value_and_grad(direct_loss, argnums=(0, 1))(kernel, bias)
    loss, _, raw_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
        _normalized_loss_fn,
        self.cfg,
        self.model,
        params=None,
        params_shardings=self._params_shardings(),
        data=self.data,
        dropout_rng=None,
    )

    np.testing.assert_allclose(loss, expected_loss, rtol=1e-6)
    np.testing.assert_allclose(raw_grads["linear"]["kernel"].get_value(), expected_grads[0], rtol=1e-6)
    np.testing.assert_allclose(raw_grads["linear"]["bias"].get_value(), expected_grads[1], rtol=1e-6)

  def test_nnx_path_updates_model_rest_state_after_scan(self):
    """After accumulation, nnx.update is called on the model with the rest_state from the scan.

    For a TinyNNX (no rngs/dropout), the rest tree is empty but the call path must still
    succeed end-to-end without raising — covering the `if is_nnx: nnx.update(...)` branch.
    """
    pre_kernel = self.model.linear.kernel.value.copy()
    gradient_accumulation.gradient_accumulation_loss_and_grad(
        _fake_loss_fn,
        self.cfg,
        self.model,
        params=None,
        params_shardings=self._params_shardings(),
        data=self.data,
        dropout_rng=None,
    )
    # The kernel itself is a Param — gradient_accumulation_loss_and_grad does not apply
    # gradients to params, so the value should be untouched.
    self.assertTrue(jnp.allclose(self.model.linear.kernel.value, pre_kernel))

  def test_nnx_with_shard_optimizer_over_data_casts_to_bf16(self):
    """Zero-1 path must convert fp32 params to bf16 before the scan loop."""
    self.cfg.shard_optimizer_over_data = True
    # Should not raise; just verify the function runs and returns sensible outputs.
    loss, _, raw_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
        _fake_loss_fn,
        self.cfg,
        self.model,
        params=None,
        params_shardings=self._params_shardings(),
        data=self.data,
        dropout_rng=None,
    )
    self.assertTrue(jnp.isfinite(loss))
    for g in jax.tree.leaves(raw_grads):
      self.assertTrue(jnp.all(jnp.isfinite(g)))

  def test_zero_total_weights_returns_zero_loss_and_gradients(self):
    for training_objective in ("causal_lm", "block_diffusion"):
      for use_tunix_gradient_accumulation in (False, True):
        with self.subTest(
            training_objective=training_objective,
            use_tunix_gradient_accumulation=use_tunix_gradient_accumulation,
        ):
          self.cfg.training_objective = training_objective
          self.cfg.use_tunix_gradient_accumulation = use_tunix_gradient_accumulation
          loss, _, raw_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
              _zero_weight_loss_fn,
              self.cfg,
              self.model,
              params=None,
              params_shardings=self._params_shardings(),
              data=self.data,
              dropout_rng=None,
          )

          self.assertEqual(float(loss), 0.0)
          for gradient in jax.tree.leaves(raw_grads):
            self.assertTrue(jnp.all(jnp.isfinite(gradient)))
            self.assertTrue(jnp.all(gradient == 0))

  def test_zero_segmentation_padded_rows_preserve_loss_and_grads(self):
    """Zero-segmentation padded rows in `constant_padded` mode leave loss, gradients, and cotangents invariant."""
    mesh = Mesh(np.array(jax.local_devices()[:1]).reshape(1), ("data",))
    ns = NamedSharding(mesh, PartitionSpec())
    seg = jnp.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 2, 2], [1, 1, 0, 0]], dtype=jnp.int32)
    unpadded = {
        "inputs": jnp.array([[1, 2, 3, 4], [2, 3, 4, 5], [5, 1, 2, 6], [7, 4, 0, 0]], dtype=jnp.int32),
        "inputs_position": jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (4, 4)),
        "inputs_segmentation": seg,
        "targets": jnp.array([[2, 3, 4, 1], [3, 4, 5, 2], [1, 2, 6, 3], [4, 5, 7, 6]], dtype=jnp.int32),
        "targets_segmentation": seg,
    }
    # Non-zero token IDs inside zero-segmentation dummy rows verify masking rather than token values zeros them out.
    dummy = {
        "inputs": jnp.array([[6, 5, 4, 3], [7, 2, 1, 5]], dtype=jnp.int32),
        "inputs_position": jnp.zeros((2, 4), dtype=jnp.int32),
        "inputs_segmentation": jnp.zeros((2, 4), dtype=jnp.int32),
        "targets": jnp.array([[5, 4, 3, 2], [2, 1, 5, 7]], dtype=jnp.int32),
        "targets_segmentation": jnp.zeros((2, 4), dtype=jnp.int32),
    }
    tail_padded = {k: jnp.concatenate([v, dummy[k]], axis=0) for k, v in unpadded.items()}
    interleaved = {k: v[jnp.array([0, 2, 1, 4, 3, 5])] for k, v in tail_padded.items()}

    def _assert_matches_ref(loss, aux, grads, check_z_loss=False):
      np.testing.assert_allclose(loss, ref_loss, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(aux["xent_sum"], ref_aux["xent_sum"], rtol=1e-6, atol=1e-6)
      if check_z_loss:
        np.testing.assert_allclose(aux["z_loss"], ref_aux["z_loss"], rtol=1e-6, atol=1e-6)
      self.assertEqual(int(aux["total_weights"]), int(ref_aux["total_weights"]))
      for g_got, g_ref in zip(jax.tree.leaves(grads), jax.tree.leaves(ref_grads)):
        np.testing.assert_allclose(g_got, g_ref, rtol=1e-6, atol=1e-6)

    seen_ref = []
    model_ref = _TinyCausalLMNNX(8, 6, mesh, nnx.Rngs(42), probe=_make_fixed_fp8_bwd_probe(seen_ref, False))
    graphdef, params, rest = nnx.split(model_ref, nnx.Param, ...)
    loss_fn = lambda p, r, cfg, b: train.loss_fn(nnx.merge(graphdef, p, r, copy=True), cfg, dict(b), None, None)  # pylint: disable=unnecessary-lambda-assignment
    cfg_ref = _CausalLMCfg(micro_batch_size_to_train_on=4, global_batch_size_to_train_on=4, gradient_accumulation_steps=1)
    (ref_loss, ref_aux), ref_grads = jax.value_and_grad(loss_fn, has_aux=True)(params, rest, cfg_ref, unpadded)
    cfg_ga1 = _CausalLMCfg(
        micro_batch_size_to_train_on=6,
        global_batch_size_to_train_on=6,
        logical_global_batch_size_to_train_on=4,
        gradient_accumulation_steps=1,
    )
    (ga1_loss, ga1_aux), ga1_grads = jax.value_and_grad(loss_fn, has_aux=True)(params, rest, cfg_ga1, tail_padded)
    jax.effects_barrier()
    _assert_matches_ref(ga1_loss, ga1_aux, ga1_grads, check_z_loss=True)

    for layout, batch, real_mb0 in (("tail", tail_padded, [0, 2]), ("interleaved", interleaved, [0, 1, 3])):
      with self.subTest(layout=layout):
        seen_ga2 = []
        model_ga2 = _TinyCausalLMNNX(8, 6, mesh, nnx.Rngs(42), probe=_make_fixed_fp8_bwd_probe(seen_ga2, False))
        params_shardings = jax.tree.map(lambda _: ns, nnx.split(model_ga2, nnx.Param, ...)[1])
        cfg_ga2 = _CausalLMCfg(
            micro_batch_size_to_train_on=3,
            global_batch_size_to_train_on=6,
            logical_global_batch_size_to_train_on=4,
            gradient_accumulation_steps=2,
        )
        ga2_loss, ga2_aux, ga2_grads = gradient_accumulation.gradient_accumulation_loss_and_grad(
            train.loss_fn, cfg_ga2, model_ga2, None, params_shardings, dict(batch), None
        )
        jax.effects_barrier()
        _assert_matches_ref(ga2_loss, ga2_aux, ga2_grads)
        for zero_slice in (seen_ga2[0][2:], seen_ga2[1][2:]) if layout == "tail" else (seen_ga2[1][1:],):
          np.testing.assert_array_equal(zero_slice, np.zeros_like(zero_slice))
        scale = float(ref_aux["total_weights"]) / float(4 * cfg_ga2.max_target_length)
        np.testing.assert_allclose(seen_ga2[0][: len(real_mb0)], seen_ref[0][real_mb0] * scale, rtol=1e-6, atol=1e-6)


class SharedAccumulationHelpersTest(unittest.TestCase):
  """The loss scale, microbatch layout, loss/aux bookkeeping and bias finalization shared with dual_pipe."""

  def test_gradient_loss_scale(self):
    cfg = _CausalLMCfg(logical_global_batch_size_to_train_on=8, max_target_length=4)
    self.assertEqual(gradient_accumulation.gradient_loss_scale(cfg), 1.0 / 32)
    # Without a logical batch it falls back to the global batch; with Tunix GA or no capacity it is 1.
    cfg = _CausalLMCfg(logical_global_batch_size_to_train_on=None, global_batch_size_to_train_on=6, max_target_length=2)
    self.assertEqual(gradient_accumulation.gradient_loss_scale(cfg), 1.0 / 12)
    self.assertEqual(gradient_accumulation.gradient_loss_scale(_CausalLMCfg(use_tunix_gradient_accumulation=True)), 1.0)
    self.assertEqual(gradient_accumulation.gradient_loss_scale(_CausalLMCfg(max_target_length=0)), 1.0)

  def test_reshape_to_microbatches_interleaves_rows(self):
    data = {"x": jnp.arange(12).reshape(6, 2), "y": jnp.arange(6)}
    out = gradient_accumulation.reshape_to_microbatches(data, 2)
    self.assertEqual(out["x"].shape, (2, 3, 2))
    np.testing.assert_array_equal(out["y"], [[0, 2, 4], [1, 3, 5]])  # microbatch m takes rows m, m+steps, ...
    with self.assertRaisesRegex(ValueError, "divisible"):
      gradient_accumulation.reshape_to_microbatches(data, 4)

  def test_finalize_accumulated_loss(self):
    aux = {"moe_lb_loss": jnp.float32(0.6), "indexer_loss": jnp.float32(0.2)}
    loss, means, has_weights, denominator = gradient_accumulation.finalize_accumulated_loss(
        jnp.float32(8.0), jnp.int32(4), aux, 2
    )
    np.testing.assert_allclose(loss, 8.0 / 4 + 0.3 + 0.1, rtol=1e-6)
    np.testing.assert_allclose([means["moe_lb_loss"], means["indexer_loss"]], [0.3, 0.1], rtol=1e-6)
    self.assertTrue(bool(has_weights))
    self.assertEqual(int(denominator), 4)
    # A step without any valid token has zero loss and a divisor of 1, never a division by zero.
    loss, _, has_weights, denominator = gradient_accumulation.finalize_accumulated_loss(
        jnp.float32(5.0), jnp.int32(0), aux, 2
    )
    self.assertEqual(float(loss), 0.0)
    self.assertFalse(bool(has_weights))
    self.assertEqual(int(denominator), 1)

  def test_finalize_bias_update(self):
    cfg = _CausalLMCfg(num_experts=4, routed_bias_update_rate=0.01)
    counts = jnp.array([[7, 15, 22, 20]], jnp.int32)
    np.testing.assert_allclose(
        gradient_accumulation.finalize_bias_update(counts, cfg), [[0.01, 0.01, -0.01, -0.01]], rtol=1e-6
    )
    steps = jnp.array([[0.01, -0.01]], jnp.float32)  # an update that is already a step is left alone
    np.testing.assert_array_equal(gradient_accumulation.finalize_bias_update(steps, cfg), steps)


if __name__ == "__main__":
  absltest.main()
