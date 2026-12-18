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

"""Tests for m3 Qwen3-MoE.

`Qwen3MoeComparisonTest` checks parity against legacy MaxText Qwen3-MoE
(`qwen3-30b-a3b`, shrunk for CPU) on identical weights, including packed
sequences and gradients.

`Qwen3MoeTest` covers m3-specific behavior: scan, router quantization plan,
sharding (FSDP, EP, TP), refused settings, and the m3 training loop.
"""

import math
import re
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.m3 import models as m3_models
from maxtext.m3.core.sharding import create_mesh
from maxtext.m3.infra import quantization
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeModel
from maxtext.m3.train import loop
from maxtext.utils import max_utils, model_creation_utils
from tests.utils import m3_test_utils

_MODEL = "qwen3-30b-a3b"
_LEGACY_LAYER = re.compile(r"layers_(\d+)")


def _legacy_to_m3_path(path: tuple) -> tuple:
  """Maps a legacy unscanned Qwen3-MoE parameter path onto m3's layout."""
  out = []
  for segment in path:
    match = _LEGACY_LAYER.fullmatch(segment) if isinstance(segment, str) else None
    if match:
      out += ["layers", "layers", int(match.group(1))]
    else:
      if segment == "kernel" and out and out[-1] == "gate":
        out.append("linear")
      out.append(segment)
  return tuple(out)


def _legacy_params_as_m3(module: nnx.Module) -> dict[tuple, jax.Array]:
  return {_legacy_to_m3_path(p): v for p, v in m3_test_utils.flat_params(module).items()}


def _build_pair(mesh, **overrides):
  """Builds legacy and m3 Qwen3-MoE from one config, copying legacy weights into m3."""
  cfg_legacy = m3_test_utils.tiny_config(_MODEL, use_m3=False, **overrides)
  cfg_m3 = m3_test_utils.tiny_config(_MODEL, use_m3=True, **overrides)
  legacy = model_creation_utils.create_model(cfg_legacy, mesh, rngs=nnx.Rngs(42))
  m3 = model_creation_utils.create_model(cfg_m3, mesh, rngs=nnx.Rngs(42))
  legacy_params = nnx.to_flat_state(nnx.state(legacy, nnx.Param))
  nnx.update(m3, nnx.from_flat_state([(_legacy_to_m3_path(p), v) for p, v in legacy_params]))
  return legacy, m3, cfg_m3


def _random_batch(config, seed: int = 0, batch: int = 2, length: int = 8) -> dict[str, jax.Array]:
  keys = jax.random.split(jax.random.key(seed), 2)
  return {
      "inputs": jax.random.randint(keys[0], (batch, length), 0, config.vocab_size),
      "targets": jax.random.randint(keys[1], (batch, length), 0, config.vocab_size),
      "positions": jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (batch, length)),
      "segment_ids": jnp.ones((batch, length), jnp.int32),
  }


def _legacy_logits(model: nnx.Module, batch: dict[str, jax.Array]) -> jax.Array:
  logits = model(
      batch["inputs"],
      batch["positions"],
      decoder_segment_ids=batch["segment_ids"],
      enable_dropout=False,
      model_mode="train",
  )
  nnx.pop(model, nnx.Intermediate)
  return logits


def _m3_logits(model: nnx.Module, batch: dict[str, jax.Array]) -> jax.Array:
  return model(batch["inputs"], batch["positions"], batch["segment_ids"]).logits


def _cross_entropy(logits: jax.Array, batch: dict[str, jax.Array], config) -> jax.Array:
  xent, _ = max_utils.cross_entropy_with_logits(logits, jax.nn.one_hot(batch["targets"], config.vocab_size))
  return jnp.mean(xent)


def _one_device_legacy_mesh(config) -> jax.sharding.Mesh:
  return jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(config.mesh_axes)), config.mesh_axes)


class Qwen3MoeComparisonTest(absltest.TestCase):
  """Compares legacy Qwen3-MoE (`use_m3_model=false`) with m3 Qwen3-MoE on identical weights."""

  def setUp(self):
    super().setUp()
    self.mesh = _one_device_legacy_mesh(m3_test_utils.tiny_config(_MODEL))
    self.enter_context(jax.set_mesh(self.mesh))

  def test_create_model_routes_to_m3(self):
    cfg = m3_test_utils.tiny_config(_MODEL)
    model = model_creation_utils.create_model(cfg, self.mesh, rngs=nnx.Rngs(0))
    self.assertIsInstance(model, Qwen3MoeModel)
    logits = nnx.jit(_m3_logits)(model, _random_batch(cfg))
    self.assertEqual(logits.shape, (2, 8, cfg.vocab_size))

  def test_parameters_match(self):
    legacy, m3, _ = _build_pair(self.mesh)
    flat_legacy = _legacy_params_as_m3(legacy)
    flat_m3 = m3_test_utils.flat_params(m3)
    self.assertEqual(sorted(map(str, flat_legacy)), sorted(map(str, flat_m3)))
    for path, value in flat_m3.items():
      self.assertEqual(value.shape, flat_legacy[path].shape, path)
      self.assertEqual(value.dtype, flat_legacy[path].dtype, path)
    self.assertIn(("decoder", "layers", "layers", 0, "moe_block", "gate", "linear", "kernel"), flat_m3)
    self.assertIn(("decoder", "layers", "layers", 0, "moe_block", "wi_0"), flat_m3)

  def test_forward_logits_match(self):
    legacy, m3, cfg = _build_pair(self.mesh, dtype="float32", weight_dtype="float32")
    legacy_fn, m3_fn = nnx.jit(_legacy_logits), nnx.jit(_m3_logits)
    batch = _random_batch(cfg)
    diff = jnp.max(jnp.abs(legacy_fn(legacy, batch) - m3_fn(m3, batch)))
    self.assertLess(float(diff), 1e-4)

    packed = {
        **batch,
        "segment_ids": jnp.array([[1, 1, 1, 2, 2, 2, 0, 0], [1, 1, 2, 2, 2, 2, 2, 0]], dtype=jnp.int32),
        "positions": jnp.array([[0, 1, 2, 0, 1, 2, 0, 0], [0, 1, 0, 1, 2, 3, 4, 0]], dtype=jnp.int32),
    }
    valid = (packed["segment_ids"] != 0)[..., None]
    packed_diff = jnp.max(jnp.abs(jnp.where(valid, legacy_fn(legacy, packed) - m3_fn(m3, packed), 0.0)))
    self.assertLess(float(packed_diff), 1e-4)

  def test_loss_and_gradients_match(self):
    legacy, m3, cfg = _build_pair(self.mesh)
    batch = _random_batch(cfg, seed=1)

    @nnx.jit
    def legacy_vg(model, b):
      return nnx.value_and_grad(lambda m: _cross_entropy(_legacy_logits(m, b), b, cfg))(model)

    @nnx.jit
    def m3_vg(model, b):
      return nnx.value_and_grad(lambda m: _cross_entropy(_m3_logits(m, b), b, cfg))(model)

    loss_legacy, grads_legacy = legacy_vg(legacy, batch)
    loss_m3, grads_m3 = m3_vg(m3, batch)
    self.assertLess(abs(float(loss_legacy) - float(loss_m3)) / abs(float(loss_legacy)), 1e-3)
    flat_legacy = _legacy_params_as_m3(grads_legacy)
    flat_m3 = m3_test_utils.flat_params(grads_m3)
    self.assertEqual(sorted(map(str, flat_legacy)), sorted(map(str, flat_m3)))
    for path in flat_m3:
      g_legacy, g_m3 = flat_legacy[path].astype(jnp.float32), flat_m3[path].astype(jnp.float32)
      diff = float(jnp.max(jnp.abs(g_legacy - g_m3)))
      scale = float(jnp.max(jnp.abs(g_legacy)))
      self.assertTrue(diff < 0.05 or diff / (scale + 1e-6) < 0.10, f"{path}: diff={diff:.4g}, scale={scale:.4g}")


def _spec_axes(spec) -> set[str]:
  return {a for dim in spec for a in (dim if isinstance(dim, tuple) else (dim,)) if a is not None}


class Qwen3MoeTest(parameterized.TestCase):
  """m3 Qwen3-MoE on its own: scan, quantization, sharding, refused settings, and loop."""

  def test_scanned_matches_unscanned(self):
    mesh = create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh):
      cfg = m3_test_utils.tiny_config(_MODEL, dtype="float32", weight_dtype="float32")
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      batch = _random_batch(cfg)
      m3_fn = nnx.jit(_m3_logits)
      expected = m3_fn(model, batch)
      num_params = len(m3_test_utils.flat_params(model))
      scanned = m3_scan.apply_scan(model, param_scan_axis=cfg.param_scan_axis)
      self.assertLess(len(m3_test_utils.flat_params(scanned)), num_params)
      np.testing.assert_allclose(m3_fn(scanned, batch), expected, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ("scan_axis0_no_remat", 0, "none"),
      ("scan_axis0_full_remat", 0, "full"),
      ("scan_axis1_full_remat", 1, "full"),
  )
  def test_scanned_and_remat_forward_backward_parity(self, param_scan_axis: int, remat_policy: str):
    """Scanned (and fully rematerialized) layers match the unscanned model's logits, loss, and every gradient."""
    mesh = create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
      cfg = m3_test_utils.tiny_config(_MODEL, dtype="float32", weight_dtype="float32", param_scan_axis=param_scan_axis)
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      batch = _random_batch(cfg)

      @nnx.jit
      def forward_loss_and_grad(m, b):
        def loss_fn(mod):
          logits = _m3_logits(mod, b)
          return _cross_entropy(logits, b, cfg), logits

        (loss, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        return logits, loss, grads

      expected_logits, expected_loss, expected_grads = forward_loss_and_grad(model, batch)
      flat_expected = m3_test_utils.flat_params(expected_grads)

      scanned = m3_scan.apply_scan(model, param_scan_axis=cfg.param_scan_axis)
      if remat_policy == "full":
        scanned = m3_remat.apply_remat(scanned, m3_remat.Remat(policy=jax.checkpoint_policies.nothing_saveable))
        self.assertIsNotNone(scanned.decoder.layers.remat)

      got_logits, got_loss, got_grads = forward_loss_and_grad(scanned, batch)
      np.testing.assert_allclose(got_logits, expected_logits, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(got_loss, expected_loss, rtol=1e-5, atol=1e-5)

      # Stack unscanned per-layer grads along `param_scan_axis` to compare every leaf against `ScannedLayers`.
      layer_buckets: dict[tuple[Any, ...], dict[int, jax.Array]] = {}
      expected_stacked: dict[tuple[Any, ...], jax.Array] = {}
      for path, grad in flat_expected.items():
        if len(path) >= 4 and path[:3] == ("decoder", "layers", "layers") and isinstance(path[3], int):
          layer_buckets.setdefault(("decoder", "layers") + path[4:], {})[path[3]] = grad
        else:
          expected_stacked[path] = grad
      self.assertNotEmpty(layer_buckets)
      for stacked_path, by_idx in layer_buckets.items():
        ordered = [by_idx[i] for i in range(cfg.num_decoder_layers)]
        axis = min(cfg.param_scan_axis, ordered[0].ndim)
        expected_stacked[stacked_path] = jnp.stack(ordered, axis=axis)

      flat_got = m3_test_utils.flat_params(got_grads)
      self.assertEqual(set(flat_got), set(expected_stacked))
      for path, got_grad in flat_got.items():
        got_np = np.asarray(got_grad.astype(jnp.float32))
        exp_np = np.asarray(expected_stacked[path].astype(jnp.float32))
        self.assertTrue(np.all(np.isfinite(got_np)), f"Non-finite gradient at {path}")
        self.assertGreater(float(np.max(np.abs(got_np))), 0.0, f"Zero gradient at {path}")
        np.testing.assert_allclose(got_np, exp_np, rtol=1e-5, atol=1e-5, err_msg=f"Gradient mismatch at {path}")

  def test_router_quantization_plan(self):
    mesh = create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh):
      cfg = m3_test_utils.tiny_config(_MODEL)
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    plan_on = quantization.plan(model, quantize_routers=True)
    self.assertIn("decoder/layers/layers/0/moe_block/gate/linear", plan_on.quantized)
    self.assertFalse(any(p.endswith("/gate") for p in plan_on.uncovered), plan_on.uncovered)
    plan_off = quantization.plan(model, quantize_routers=False)
    self.assertIn("decoder/layers/layers/0/moe_block/gate", plan_off.routers)
    self.assertNotIn("decoder/layers/layers/0/moe_block/gate/linear", plan_off.quantized)

  def test_every_parameter_gets_a_gradient(self):
    mesh = create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh):
      cfg = m3_test_utils.tiny_config(_MODEL)
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      batch = _random_batch(cfg)

      @nnx.jit
      def grad_fn(m, b):
        return nnx.grad(lambda mod: _cross_entropy(_m3_logits(mod, b), b, cfg))(m)

      grads = grad_fn(model, batch)
    for path, grad in m3_test_utils.flat_params(grads).items():
      grad = np.asarray(grad.astype(jnp.float32))
      self.assertTrue(np.all(np.isfinite(grad)), path)
      self.assertGreater(np.max(np.abs(grad)), 0.0, path)

  def test_weights_shard_over_fsdp(self):
    if jax.device_count() < 2:
      self.skipTest(f"needs at least 2 devices, found {jax.device_count()}")
    cfg = m3_test_utils.tiny_config(_MODEL)
    mesh = create_mesh(ici={"fsdp": 2}, devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    for path, value in m3_test_utils.flat_params(model).items():
      if value.ndim >= 2:
        self.assertIn("fsdp", _spec_axes(value.sharding.spec), f"{path}: {value.sharding.spec}")

  def test_weights_shard_over_ep_and_tp(self):
    if jax.device_count() < 4:
      self.skipTest(f"needs at least 4 devices, found {jax.device_count()}")
    cfg = m3_test_utils.tiny_config(_MODEL, sparse_matmul=False)
    mesh = create_mesh(ici={"tensor": 2, "expert": 2}, devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      logits = nnx.jit(_m3_logits)(model, _random_batch(cfg))
    self.assertEqual(logits.shape, (2, 8, cfg.vocab_size))
    params = m3_test_utils.flat_params(model)
    wi0 = params[("decoder", "layers", "layers", 0, "moe_block", "wi_0")]
    self.assertEqual(wi0.sharding.spec[0], "expert")
    self.assertIn("tensor", _spec_axes(wi0.sharding.spec))

  @parameterized.named_parameters(
      ("load_balance_loss", {"load_balance_loss_weight": 0.01}, "load_balance_loss_weight"),
      ("shared_experts", {"shared_experts": 1}, "shared_experts"),
      ("dropout", {"enable_dropout": True, "dropout_rate": 0.1}, "dropout_rate"),
      ("tied_embeddings", {"logits_via_embedding": True}, "logits_via_embedding"),
      ("unnormalized_topk", {"norm_topk_prob": False}, "norm_topk_prob"),
      ("no_qk_norm", {"use_qk_norm": False}, "use_qk_norm"),
      ("fused_qkv", {"fused_qkv": True}, "fused_qkv"),
      ("final_logits_soft_cap", {"final_logits_soft_cap": 30.0}, "final_logits_soft_cap"),
      ("vocab_tiling", {"num_vocab_tiling": 2}, "num_vocab_tiling"),
      ("non_default_rope", {"rope_type": "yarn"}, "rope_type"),
  )
  def test_unsupported_settings_refused(self, overrides, expected_field):
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = m3_test_utils.tiny_config(_MODEL, **overrides)
    with self.assertRaisesRegex(ValueError, expected_field):
      m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))

  def test_train_loop_runs(self):
    cfg = m3_test_utils.tiny_config(
        _MODEL,
        steps=2,
        per_device_batch_size=1,
        max_target_length=8,
        base_output_directory=self.create_tempdir().full_path,
        run_name="m3_qwen3_moe_loop_test",
    )
    loss = loop.train_loop(cfg)
    self.assertTrue(math.isfinite(loss), f"loss={loss}")


if __name__ == "__main__":
  absltest.main()
