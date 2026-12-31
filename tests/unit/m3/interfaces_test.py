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

"""Unit tests for the shared `m3` model output and forward-pass contract."""

from collections.abc import Mapping
import dataclasses
import re
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.layers import quantizations as legacy_quantizations
from maxtext.m3 import models as m3_models
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.configs.training_config import TrainingConfig
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from maxtext.m3.core.sharding import create_mesh
from maxtext.m3.infra import offload as m3_offload
from maxtext.m3.train import loop as m3_loop
from maxtext.trainers.pre_train import train as pre_train
from maxtext.trainers.pre_train import train_compile as pre_train_compile
from maxtext.utils import gradient_accumulation
from maxtext.utils import vocabulary_tiling
from tests.utils import m3_test_utils
import numpy as np
import optax
import qwix


class _TinyCausalLM(CausalLM):
  """Minimal concrete `CausalLM` exercising tied/untied head, aux outputs, and optional frozen params."""

  def __init__(
      self,
      vocab_size: int,
      hidden_size: int,
      *,
      freeze_aux_proj: bool = False,
      rngs: nnx.Rngs,
  ):
    self.embed = nnx.Embed(vocab_size, hidden_size, rngs=rngs)
    self.norm = nnx.RMSNorm(hidden_size, rngs=rngs)
    self.lm_head = nnx.Linear(hidden_size, vocab_size, use_bias=False, rngs=rngs)
    self.aux_proj = nnx.Linear(hidden_size, hidden_size, use_bias=False, rngs=rngs)
    self._freeze_aux_proj = freeze_aux_proj

  def apply_output_head(self, hidden_states: jax.Array) -> jax.Array:
    return self.lm_head(self.norm(hidden_states))

  def __call__(
      self,
      inputs: jax.Array,
      positions: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      *,
      targets: jax.Array | None = None,
      weights: jax.Array | None = None,
      extras: Mapping[str, jax.Array] | None = None,
      return_logits: bool = True,
      deterministic: bool = True,
  ) -> CausalLMOutput:
    del positions, segment_ids, deterministic
    hidden = self.embed(inputs)
    if extras and "vision_bias" in extras:
      hidden = hidden + extras["vision_bias"]
    hidden = hidden + self.aux_proj(hidden)
    logits = self.apply_output_head(hidden) if return_logits else None
    aux_loss = None
    aux_metrics: dict[str, jax.Array] = {}
    if targets is not None:
      mask = weights if weights is not None else jnp.ones_like(targets, dtype=jnp.float32)
      aux_loss = jnp.mean(hidden**2 * mask[..., None]).astype(jnp.float32)
      aux_metrics["aux_norm"] = aux_loss
    return CausalLMOutput(
        logits=logits,
        hidden_states=hidden,
        aux_loss=aux_loss,
        aux_metrics=aux_metrics,
    )

  def trainable_mask(self, params: Any) -> Any:
    if not self._freeze_aux_proj:
      return super().trainable_mask(params)
    return jax.tree_util.tree_map_with_path(
        lambda path, _: "aux_proj" not in jax.tree_util.keystr(path),
        params,
    )


class InterfacesTest(absltest.TestCase):
  """Tests `CausalLMOutput`, `CausalLM` ABC, and `trainable_mask` contracts."""

  def test_causal_lm_output_defaults_and_immutability(self):
    out1 = CausalLMOutput()
    out2 = CausalLMOutput()
    self.assertIsNone(out1.logits)
    self.assertIsNone(out1.hidden_states)
    self.assertIsNone(out1.aux_loss)
    self.assertEqual(out1.aux_metrics, {})
    self.assertIsNot(out1.aux_metrics, out2.aux_metrics)
    with self.assertRaises(dataclasses.FrozenInstanceError):
      out1.logits = jnp.zeros((1, 2, 4))  # type: ignore[misc]

  def test_causal_lm_output_pytree_roundtrip_and_jax_transforms(self):
    logits = jnp.arange(2 * 3 * 4, dtype=jnp.float32).reshape(2, 3, 4)
    hidden = jnp.ones((2, 3, 5), dtype=jnp.float32)
    aux_loss = jnp.array(0.25, dtype=jnp.float32)
    metrics = {"moe_lb_loss": jnp.array(0.1, dtype=jnp.float32)}
    full = CausalLMOutput(
        logits=logits,
        hidden_states=hidden,
        aux_loss=aux_loss,
        aux_metrics=metrics,
    )

    leaves, treedef = jax.tree_util.tree_flatten(full)
    self.assertLen(leaves, 4)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    self.assertIsInstance(rebuilt, CausalLMOutput)
    np.testing.assert_array_equal(rebuilt.logits, logits)
    np.testing.assert_array_equal(rebuilt.hidden_states, hidden)
    np.testing.assert_array_equal(rebuilt.aux_loss, aux_loss)
    np.testing.assert_array_equal(rebuilt.aux_metrics["moe_lb_loss"], metrics["moe_lb_loss"])

    # `None` fields and empty `aux_metrics` contribute zero leaves.
    hidden_only = CausalLMOutput(hidden_states=hidden)
    self.assertLen(jax.tree.leaves(hidden_only), 1)

    # `jax.jit`, `jax.vmap`, `jax.value_and_grad`, and `jax.eval_shape` all preserve `CausalLMOutput`.
    @jax.jit
    def scale_out(x: jax.Array) -> CausalLMOutput:
      return CausalLMOutput(
          logits=x * 2.0,
          aux_loss=jnp.sum(x**2),
          aux_metrics={"mean": jnp.mean(x)},
      )

    x = jnp.ones((2, 3, 4), dtype=jnp.float32)
    jitted = scale_out(x)
    self.assertIsInstance(jitted, CausalLMOutput)
    np.testing.assert_allclose(jitted.logits, x * 2.0)

    vmapped = jax.vmap(scale_out)(jnp.ones((2, 3, 4), dtype=jnp.float32))
    self.assertEqual(vmapped.logits.shape, (2, 3, 4))
    self.assertEqual(vmapped.aux_loss.shape, (2,))

    def loss_fn(inp: jax.Array) -> tuple[jax.Array, CausalLMOutput]:
      out = scale_out(inp)
      return jnp.sum(out.logits) + out.aux_loss, out

    (val, aux_out), grad = jax.value_and_grad(loss_fn, has_aux=True)(x)
    self.assertTrue(jnp.isfinite(val))
    self.assertIsInstance(aux_out, CausalLMOutput)
    np.testing.assert_allclose(grad, 2.0 + 2.0 * x)

    abstract = jax.eval_shape(scale_out, jax.ShapeDtypeStruct((2, 3, 4), jnp.float32))
    self.assertIsInstance(abstract, CausalLMOutput)
    self.assertEqual(abstract.logits.shape, (2, 3, 4))
    self.assertIsNone(abstract.hidden_states)

  def test_causal_lm_output_sharded_on_4_device_mesh(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; found {jax.device_count()}.")

    def _produce(x: jax.Array) -> CausalLMOutput:
      return CausalLMOutput(
          logits=x,
          hidden_states=jnp.zeros((4, 2, 6), dtype=jnp.float32),
          aux_loss=jnp.array(0.5, dtype=jnp.float32),
          aux_metrics={"lb": jnp.array(0.5, dtype=jnp.float32)},
      )

    for explicit in (False, True):
      mesh = create_mesh(ici={"fsdp": 2, "tensor": 2}, explicit=explicit)
      out_sharding = CausalLMOutput(
          logits=NamedSharding(mesh, P("fsdp", None, "tensor")),
          hidden_states=NamedSharding(mesh, P("fsdp", None, None)),
          aux_loss=NamedSharding(mesh, P()),
          aux_metrics={"lb": NamedSharding(mesh, P())},
      )
      produce = jax.jit(_produce, out_shardings=out_sharding)

      with jax.set_mesh(mesh):
        x = jax.device_put(
            jnp.ones((4, 2, 4), dtype=jnp.float32),
            NamedSharding(mesh, P("fsdp", None, "tensor")),
        )
        out = produce(x)
      self.assertEqual(out.logits.sharding, out_sharding.logits)
      self.assertEqual(out.hidden_states.sharding, out_sharding.hidden_states)
      self.assertEqual(out.aux_loss.sharding, out_sharding.aux_loss)
      self.assertEqual(out.aux_metrics["lb"].sharding, out_sharding.aux_metrics["lb"])

  def test_causal_lm_forward_and_tiled_output_head_parity(self):
    model = _TinyCausalLM(vocab_size=16, hidden_size=8, rngs=nnx.Rngs(0))
    self.assertIsInstance(model, CausalLM)
    self.assertIsInstance(model, nnx.Module)

    inputs = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)
    targets = jnp.roll(inputs, shift=-1, axis=-1)
    weights = jnp.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=jnp.float32)
    positions = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (2, 4))
    segment_ids = jnp.ones((2, 4), dtype=jnp.int32)
    extras = {"vision_bias": jnp.full((2, 4, 8), 0.1, dtype=jnp.float32)}

    # `return_logits` is keyword-only per the contract.
    with self.assertRaises(TypeError):
      model(inputs, positions, segment_ids, targets)  # type: ignore[misc]

    @nnx.jit
    def run_full(m: _TinyCausalLM) -> CausalLMOutput:
      return m(
          inputs,
          positions,
          segment_ids,
          targets=targets,
          weights=weights,
          extras=extras,
          return_logits=True,
      )

    @nnx.jit
    def run_hidden(m: _TinyCausalLM) -> tuple[CausalLMOutput, jax.Array]:
      out = m(
          inputs,
          positions,
          segment_ids,
          targets=targets,
          weights=weights,
          extras=extras,
          return_logits=False,
      )
      tiled_logits = m.apply_output_head(out.hidden_states)
      return out, tiled_logits

    out_full = run_full(model)
    out_hidden, tiled_logits = run_hidden(model)
    self.assertIsNotNone(out_full.logits)
    self.assertIsNone(out_hidden.logits)
    self.assertIsNotNone(out_hidden.hidden_states)
    self.assertIsNotNone(out_full.aux_loss)
    self.assertIn("aux_norm", out_full.aux_metrics)
    np.testing.assert_allclose(tiled_logits, out_full.logits, rtol=1e-5, atol=1e-5)

    # Gradients through `return_logits=True` and `return_logits=False` + `apply_output_head` match.
    def loss_full(m: _TinyCausalLM) -> jax.Array:
      out = m(
          inputs,
          positions,
          segment_ids,
          targets=targets,
          weights=weights,
          return_logits=True,
      )
      ce = optax.softmax_cross_entropy_with_integer_labels(out.logits, targets)
      return jnp.sum(ce * weights) / jnp.sum(weights) + out.aux_loss

    def loss_tiled(m: _TinyCausalLM) -> jax.Array:
      out = m(
          inputs,
          positions,
          segment_ids,
          targets=targets,
          weights=weights,
          return_logits=False,
      )
      logits = m.apply_output_head(out.hidden_states)
      ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
      return jnp.sum(ce * weights) / jnp.sum(weights) + out.aux_loss

    val_full, grads_full = nnx.value_and_grad(loss_full)(model)
    val_tiled, grads_tiled = nnx.value_and_grad(loss_tiled)(model)
    np.testing.assert_allclose(val_tiled, val_full, rtol=1e-5, atol=1e-5)
    for g_full, g_tiled in zip(jax.tree.leaves(grads_full), jax.tree.leaves(grads_tiled), strict=True):
      np.testing.assert_allclose(g_tiled, g_full, rtol=1e-5, atol=1e-5)

    # `nnx.eval_shape` works cleanly with `CausalLM` subclasses.
    abstract_model = nnx.eval_shape(lambda: _TinyCausalLM(vocab_size=16, hidden_size=8, rngs=nnx.Rngs(0)))
    self.assertIsInstance(abstract_model, CausalLM)

  def test_trainable_mask_default_and_frozen_optimizer_integration(self):
    # Default mask matches exact PyTree structure across nnx.State, pure dicts, and ShapeDtypeStruct trees.
    model = _TinyCausalLM(vocab_size=16, hidden_size=8, freeze_aux_proj=False, rngs=nnx.Rngs(0))
    nnx_params = nnx.state(model, nnx.Param)
    pure_params = jax.tree.map(
        lambda v: v.get_value() if isinstance(v, nnx.VariableState) else v,
        nnx_params,
    )
    abstract_params = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), pure_params)

    for tree in (nnx_params, pure_params, abstract_params):
      mask = model.trainable_mask(tree)
      self.assertEqual(jax.tree.structure(mask), jax.tree.structure(tree))
      self.assertTrue(all(jax.tree.leaves(mask)))
      # Compatible with `BaseTrainingEngine._stop_frozen_gradients` style `jax.tree.map`.
      if tree is pure_params:
        stopped = jax.tree.map(lambda x, keep: x if keep else jax.lax.stop_gradient(x), tree, mask)
        self.assertEqual(jax.tree.structure(stopped), jax.tree.structure(tree))

    # Custom `trainable_mask` with `optax.multi_transform` prevents AdamW weight decay on frozen weights.
    frozen_model = _TinyCausalLM(vocab_size=16, hidden_size=8, freeze_aux_proj=True, rngs=nnx.Rngs(1))
    params = nnx.state(frozen_model, nnx.Param)
    mask = frozen_model.trainable_mask(params)
    self.assertFalse(all(jax.tree.leaves(mask)))

    labels = jax.tree.map(lambda keep: "trainable" if keep else "frozen", mask)
    tx = optax.multi_transform(
        {
            "trainable": optax.adamw(learning_rate=1e-2, weight_decay=0.1),
            "frozen": optax.set_to_zero(),
        },
        param_labels=labels,
    )
    opt_state = tx.init(params)
    fake_grads = jax.tree.map(jnp.ones_like, params)
    updates, _ = tx.update(fake_grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Frozen `aux_proj` stays bitwise identical; trainable `lm_head` changes.
    np.testing.assert_array_equal(
        new_params["aux_proj"]["kernel"][...],
        params["aux_proj"]["kernel"][...],
    )
    self.assertFalse(
        np.array_equal(
            np.asarray(new_params["lm_head"]["kernel"][...]),
            np.asarray(params["lm_head"]["kernel"][...]),
        )
    )

  def test_vocab_tiling_and_train_loss_fn_on_causal_lm(self):
    """Verifies `vocab_tiling_nnx_loss` and `train.loss_fn` gradients, targets/weights, and aux_loss."""
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = m3_test_utils.tiny_config("qwen3-0.6b", vocab_size=16, num_vocab_tiling=2)
    cfg_untiled = m3_test_utils.tiny_config("qwen3-0.6b", vocab_size=16, num_vocab_tiling=1)

    class _CausalLMWithAux(_TinyCausalLM):
      """`CausalLM` with `mesh`, `norm`, `lm_head`, and non-zero `moe_lb_loss` + `mtp_loss`."""

      def __init__(self, m: jax.sharding.Mesh, rngs: nnx.Rngs):
        super().__init__(vocab_size=16, hidden_size=8, rngs=rngs)
        self.mesh = m

      def __call__(
          self,
          inputs: jax.Array,
          positions: jax.Array | None = None,
          segment_ids: jax.Array | None = None,
          *,
          targets: jax.Array | None = None,
          weights: jax.Array | None = None,
          extras: Mapping[str, jax.Array] | None = None,
          return_logits: bool = True,
          deterministic: bool = True,
      ) -> CausalLMOutput:
        out = super().__call__(
            inputs,
            positions,
            segment_ids,
            targets=targets,
            weights=weights,
            extras=extras,
            return_logits=return_logits,
            deterministic=deterministic,
        )
        assert out.hidden_states is not None
        moe_lb = jnp.mean(out.hidden_states**2).astype(jnp.float32)
        aux_metrics: dict[str, jax.Array] = {"moe_lb_loss": moe_lb}
        aux_loss = (0.1 * moe_lb).astype(jnp.float32)
        if targets is not None:
          mask = weights if weights is not None else jnp.ones_like(targets, dtype=jnp.float32)
          mtp_loss = jnp.mean(jnp.abs(out.hidden_states) * mask[..., None]).astype(jnp.float32)
          aux_metrics["mtp_loss"] = mtp_loss
          aux_loss = (aux_loss + 0.2 * mtp_loss).astype(jnp.float32)
        return CausalLMOutput(
            logits=out.logits,
            hidden_states=out.hidden_states,
            aux_loss=aux_loss,
            aux_metrics=aux_metrics,
        )

    inputs = jax.random.randint(jax.random.key(1), (1, 8), 1, 16, dtype=jnp.int32)
    targets = jnp.roll(inputs, shift=-1, axis=-1)
    positions = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (1, 8))
    seg = jnp.array([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=jnp.int32)
    data = {
        "inputs": inputs,
        "inputs_position": positions,
        "inputs_segmentation": seg,
        "targets": targets,
        "targets_segmentation": seg,
    }

    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
      model = _CausalLMWithAux(mesh, rngs=nnx.Rngs(0))
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def _run_loss(p, run_cfg, is_train):
        m = nnx.merge(graphdef, p, rest)
        return pre_train.loss_fn(m, run_cfg, data, dropout_rng=None, params=p, is_train=is_train)

      (loss_untiled, aux_untiled), grads_untiled = jax.value_and_grad(
          lambda p: _run_loss(p, cfg_untiled, True), has_aux=True
      )(params)
      (loss_tiled, aux_tiled), grads_tiled = jax.value_and_grad(lambda p: _run_loss(p, cfg, True), has_aux=True)(params)

      # Loss, aux metrics, and all parameter gradients (especially `lm_head` and `norm`) must match.
      np.testing.assert_allclose(float(loss_tiled), float(loss_untiled), rtol=1e-5, atol=1e-5)
      self.assertGreater(float(aux_tiled["moe_lb_loss"]), 0.0)
      self.assertGreater(float(aux_tiled["mtp_loss"]), 0.0)
      np.testing.assert_allclose(float(aux_tiled["moe_lb_loss"]), float(aux_untiled["moe_lb_loss"]), rtol=1e-5)
      np.testing.assert_allclose(float(aux_tiled["mtp_loss"]), float(aux_untiled["mtp_loss"]), rtol=1e-5)

      g_u = nnx.to_pure_dict(grads_untiled)
      g_t = nnx.to_pure_dict(grads_tiled)
      self.assertGreater(float(jnp.max(jnp.abs(g_t["lm_head"]["kernel"]))), 0.0)
      self.assertGreater(float(jnp.max(jnp.abs(g_t["norm"]["scale"]))), 0.0)
      for leaf_u, leaf_t in zip(jax.tree.leaves(g_u), jax.tree.leaves(g_t), strict=True):
        np.testing.assert_allclose(np.asarray(leaf_t), np.asarray(leaf_u), rtol=1e-5, atol=1e-5)

      # Eval mode omits `targets` so MTP loss is skipped while MoE LB loss still logs.
      _, aux_eval = _run_loss(params, cfg_untiled, False)
      self.assertEqual(float(aux_eval["mtp_loss"]), 0.0)
      self.assertGreater(float(aux_eval["moe_lb_loss"]), 0.0)

      # Tied `embed_tokens` (HF-named `CausalLM`) also gets exact non-zero vocab-tiling gradients.
      class _TiedEmbedTokensCausalLM(CausalLM):
        """Minimal `CausalLM` using tied `embed_tokens` and `norm` for vocab-tiling grad checks."""

        def __init__(self, m: jax.sharding.Mesh, rngs: nnx.Rngs):
          self.mesh = m
          self.embed_tokens = nnx.Embed(16, 8, rngs=rngs)
          self.norm = nnx.RMSNorm(8, rngs=rngs)

        def apply_output_head(self, hidden_states: jax.Array) -> jax.Array:
          return self.embed_tokens.attend(self.norm(hidden_states))

        def __call__(
            self,
            inp: jax.Array,
            pos: jax.Array | None = None,
            seg_ids: jax.Array | None = None,
            *,
            targets: jax.Array | None = None,
            weights: jax.Array | None = None,
            extras: Mapping[str, jax.Array] | None = None,
            return_logits: bool = True,
            deterministic: bool = True,
        ) -> CausalLMOutput:
          del pos, seg_ids, targets, weights, extras, deterministic
          h = self.embed_tokens(inp)
          return CausalLMOutput(logits=self.apply_output_head(h) if return_logits else None, hidden_states=h)

      tied_model = _TiedEmbedTokensCausalLM(mesh, rngs=nnx.Rngs(2))
      tied_filter = vocabulary_tiling._make_output_head_param_filter(tied_model)  # pylint: disable=protected-access
      untied_filter = vocabulary_tiling._make_output_head_param_filter(model)  # pylint: disable=protected-access
      self.assertTrue(tied_filter(("embed_tokens", "embedding"), None))
      self.assertFalse(untied_filter(("embed_tokens", "embedding"), None))
      self.assertTrue(untied_filter(("model", "norm", "scale"), None))
      self.assertTrue(untied_filter(("language_model", "norm", "scale"), None))
      self.assertTrue(untied_filter(("decoder", "final_norm", "scale"), None))
      self.assertFalse(untied_filter(("decoder", "layers", "0", "linear_attn", "norm", "scale"), None))

      tied_gd, tied_params, tied_rest = nnx.split(tied_model, nnx.Param, ...)

      def _run_tied(p, c):
        return pre_train.loss_fn(nnx.merge(tied_gd, p, tied_rest), c, data, None, p, is_train=True)

      (tied_u, _), tied_gu = jax.value_and_grad(lambda p: _run_tied(p, cfg_untiled), has_aux=True)(tied_params)
      (tied_t, _), tied_gt = jax.value_and_grad(lambda p: _run_tied(p, cfg), has_aux=True)(tied_params)
      np.testing.assert_allclose(float(tied_t), float(tied_u), rtol=1e-5, atol=1e-5)
      emb_gt = nnx.to_pure_dict(tied_gt)["embed_tokens"]["embedding"]
      self.assertGreater(float(jnp.max(jnp.abs(emb_gt))), 0.0)
      np.testing.assert_allclose(
          np.asarray(emb_gt), np.asarray(nnx.to_pure_dict(tied_gu)["embed_tokens"]["embedding"]), rtol=1e-5, atol=1e-5
      )

      # GA > 1 must accumulate weighted `aux_loss` (not unweighted `aux_metrics` at weight 1.0)
      # and match GA=1 loss and gradients on identical microbatches.
      cfg_ga2 = m3_test_utils.tiny_config("qwen3-0.6b", vocab_size=16, gradient_accumulation_steps=2, num_vocab_tiling=1)
      data_ga2 = jax.tree.map(lambda x: jnp.concatenate([x, x], axis=0), data)
      model_ga2 = _CausalLMWithAux(mesh, rngs=nnx.Rngs(0))
      nnx.update(model_ga2, nnx.state(model))
      param_shardings = jax.tree.map(lambda x: jax.memory.Space.Device, params)
      loss_ga2, aux_ga2, grads_ga2 = gradient_accumulation.gradient_accumulation_loss_and_grad(
          pre_train.loss_fn,
          cfg_ga2,
          model_ga2,
          None,
          param_shardings,
          data_ga2,
          None,
      )
      np.testing.assert_allclose(float(loss_ga2), float(loss_untiled), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(float(aux_ga2["aux_loss"]), float(aux_untiled["aux_loss"]), rtol=1e-5, atol=1e-5)
      for g_ga1, g_ga2 in zip(
          jax.tree.leaves(nnx.to_pure_dict(grads_untiled)),
          jax.tree.leaves(nnx.to_pure_dict(grads_ga2)),
          strict=True,
      ):
        np.testing.assert_allclose(np.asarray(g_ga2), np.asarray(g_ga1), rtol=1e-5, atol=1e-5)

  def test_train_loss_fn_causal_lm_extras_and_fail_fast_guards(self):
    """Verifies multimodal `extras` forwarding and fail-fast `NotImplementedError` on unsupported kwargs."""
    seen_extras: list[Mapping[str, jax.Array] | None] = []

    class _ExtrasCaptureCausalLM(_TinyCausalLM):
      """`_TinyCausalLM` subclass recording the `extras` dict passed by `train.loss_fn`."""

      def __init__(self, mesh: jax.sharding.Mesh, rngs: nnx.Rngs):
        super().__init__(vocab_size=16, hidden_size=8, rngs=rngs)
        self.mesh = mesh

      def __call__(
          self,
          inputs: jax.Array,
          positions: jax.Array | None = None,
          segment_ids: jax.Array | None = None,
          *,
          targets: jax.Array | None = None,
          weights: jax.Array | None = None,
          extras: Mapping[str, jax.Array] | None = None,
          return_logits: bool = True,
          deterministic: bool = True,
      ) -> CausalLMOutput:
        seen_extras.append(extras)
        return super().__call__(
            inputs,
            positions,
            segment_ids,
            targets=targets,
            weights=weights,
            extras=None,
            return_logits=return_logits,
            deterministic=deterministic,
        )

    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = m3_test_utils.tiny_config("qwen3-vl-2b", vocab_size=16, use_multimodal=True, use_audio=True)
    inputs = jnp.ones((1, 8), dtype=jnp.int32)
    base_data = {
        "inputs": inputs,
        "inputs_position": jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (1, 8)),
        "inputs_segmentation": jnp.ones((1, 8), dtype=jnp.int32),
        "targets": inputs,
        "targets_segmentation": jnp.ones((1, 8), dtype=jnp.int32),
    }
    with jax.set_mesh(mesh):
      model = _ExtrasCaptureCausalLM(mesh, rngs=nnx.Rngs(0))
      mm_data = {
          **base_data,
          "images": jnp.zeros((1, 2, 4), dtype=jnp.float32),
          "image_masks": jnp.ones((1, 2), dtype=jnp.int32),
          "video_grid_thw": jnp.ones((1, 3), dtype=jnp.int32),
      }
      pre_train.loss_fn(model, cfg, mm_data, dropout_rng=None, params=None, is_train=True)
      self.assertLen(seen_extras, 1)
      assert seen_extras[0] is not None
      self.assertEqual(set(seen_extras[0].keys()), {"images", "image_masks", "video_grid_thw"})

      with self.assertRaisesRegex(NotImplementedError, "forced_routed_experts"):
        pre_train.loss_fn(
            model,
            cfg,
            {**base_data, "forced_routed_experts": jnp.zeros((1, 8, 1), dtype=jnp.int32)},
            dropout_rng=None,
            params=None,
            is_train=True,
        )
      with self.assertRaisesRegex(NotImplementedError, "encoder_audios"):
        pre_train.loss_fn(
            model,
            cfg,
            {**base_data, "audios": jnp.zeros((1, 4), dtype=jnp.float32)},
            dropout_rng=None,
            params=None,
            is_train=True,
        )
      with self.assertRaisesRegex(NotImplementedError, "encoder_image_grids"):
        pre_train.loss_fn(
            model,
            cfg,
            {**base_data, "image_grids": jnp.ones((1, 2), dtype=jnp.int32)},
            dropout_rng=None,
            params=None,
            is_train=True,
        )
      with self.assertRaisesRegex(NotImplementedError, "encoder_image_position_ids"):
        pre_train.loss_fn(
            model,
            cfg,
            {**base_data, "image_position_ids": jnp.zeros((1, 2), dtype=jnp.int32)},
            dropout_rng=None,
            params=None,
            is_train=True,
        )

  def test_offload_quantizations_compile_and_loop_dispatch_on_causal_lm(self):
    """Exercises `CausalLM` dispatch in `offload`, stateful `quantizations`, `train_compile`, and `loop`."""
    mesh = create_mesh(devices=jax.devices()[:1])
    inputs = jnp.array([[1, 2, 3, 4, 5, 6, 7, 0]], dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (1, 8))
    seg = jnp.array([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=jnp.int32)
    h = jax.random.normal(jax.random.key(5), (1, 8, 8), dtype=jnp.float32)

    # 1. `m3/infra/offload`: `apply_output_head` stages host params to device and restores `pinned_host`.
    with jax.set_mesh(mesh):
      base_model = _TinyCausalLM(vocab_size=16, hidden_size=8, rngs=nnx.Rngs(0))
      expected_logits = base_model.apply_output_head(h)
      offload_cfg = types.SimpleNamespace(parameter_memory_host_offload=True, selective_host_offload=False)
      offloaded = m3_offload.maybe_offload_parameters(base_model, offload_cfg)
      self.assertIsInstance(offloaded, CausalLM)
      offloaded_logits = offloaded.apply_output_head(h)
      np.testing.assert_allclose(np.asarray(offloaded_logits), np.asarray(expected_logits), rtol=1e-5, atol=1e-5)
      param_vars = jax.tree.leaves(nnx.state(offloaded, nnx.Param), is_leaf=lambda x: isinstance(x, nnx.Variable))
      self.assertTrue(all(v.get_metadata("memory_kind", default=None) == "pinned_host" for v in param_vars))

    # 2. `layers/quantizations`: custom/stateful provider (`_can_skip_nnx_init == False`) passes
    #    no `enable_dropout` and forwards `targets` + `weights` only when `mtp_num_layers > 0`.
    class _CustomNoopProvider(qwix.QuantizationProvider):
      """Stateful no-op Qwix provider that triggers tracing during `maybe_quantize_model`."""

      def __init__(self):
        super().__init__(rules=[])

    def _assert_quant_forwards_mtp(mtp_layers: int) -> None:
      seen_targets: list[bool] = []

      class _MtpCheckCausalLM(_TinyCausalLM):
        """`_TinyCausalLM` recording whether Qwix tracing passed `targets` and `weights`."""

        def __call__(
            self,
            inp: jax.Array,
            pos: jax.Array | None = None,
            seg_ids: jax.Array | None = None,
            *,
            targets: jax.Array | None = None,
            weights: jax.Array | None = None,
            extras: Mapping[str, jax.Array] | None = None,
            return_logits: bool = True,
            deterministic: bool = True,
        ) -> CausalLMOutput:
          seen_targets.append(targets is not None and weights is not None)
          return super().__call__(
              inp,
              pos,
              seg_ids,
              targets=targets,
              weights=weights,
              extras=extras,
              return_logits=return_logits,
              deterministic=deterministic,
          )

      q_cfg = types.SimpleNamespace(
          quantization="int8",
          use_qwix_quantization=True,
          use_batch_split_schedule=False,
          micro_batch_size_to_train_on=1,
          max_target_length=8,
          mtp_num_layers=mtp_layers,
      )
      q_model = _MtpCheckCausalLM(vocab_size=16, hidden_size=8, rngs=nnx.Rngs(0))
      with mock.patch.object(legacy_quantizations, "get_qt_provider", return_value=_CustomNoopProvider()):
        quantized = legacy_quantizations.maybe_quantize_model(q_model, q_cfg)
      self.assertIsInstance(quantized, CausalLM)
      self.assertEqual(seen_targets, [mtp_layers > 0])

    for mtp_layers in (0, 1):
      _assert_quant_forwards_mtp(mtp_layers)

    # 3. `train_compile._collect_nnx_activation_shardings` and `m3/train/loop.loss_fn`.
    compile_cfg = m3_test_utils.tiny_config("qwen3-0.6b")
    with jax.set_mesh(mesh):
      pre_train_compile._collect_nnx_activation_shardings(  # pylint: disable=protected-access
          lambda: _TinyCausalLM(vocab_size=16, hidden_size=8, rngs=nnx.Rngs(0)),
          compile_cfg,
          mesh,
      )
      loop_batch = {
          "inputs": inputs,
          "positions": positions,
          "targets": jnp.roll(inputs, -1, axis=-1),
          "segment_ids": seg,
      }
      seen_loop_args: list[tuple[jax.Array | None, jax.Array | None, bool]] = []

      class _LoopCausalLM(_TinyCausalLM):
        """`_TinyCausalLM` toggling `aux_loss` and recording `m3/train/loop.loss_fn` args."""

        def __init__(self, vocab_size: int, hidden_size: int, *, emit_aux: bool, rngs: nnx.Rngs):
          super().__init__(vocab_size=vocab_size, hidden_size=hidden_size, rngs=rngs)
          self._emit_aux = emit_aux

        def __call__(
            self,
            inp: jax.Array,
            pos: jax.Array | None = None,
            seg_ids: jax.Array | None = None,
            *,
            targets: jax.Array | None = None,
            weights: jax.Array | None = None,
            extras: Mapping[str, jax.Array] | None = None,
            return_logits: bool = True,
            deterministic: bool = True,
        ) -> CausalLMOutput:
          seen_loop_args.append((seg_ids, targets, deterministic))
          out = super().__call__(
              inp,
              pos,
              seg_ids,
              targets=targets,
              weights=weights,
              extras=extras,
              return_logits=return_logits,
              deterministic=deterministic,
          )
          return CausalLMOutput(
              logits=out.logits,
              hidden_states=out.hidden_states,
              aux_loss=out.aux_loss if self._emit_aux else None,
          )

      no_aux_model = _LoopCausalLM(vocab_size=16, hidden_size=8, emit_aux=False, rngs=nnx.Rngs(0))
      ce_only_loss = m3_loop.loss_fn(no_aux_model, loop_batch)
      self.assertTrue(jnp.isfinite(ce_only_loss))

      aux_loop_model = _LoopCausalLM(vocab_size=16, hidden_size=8, emit_aux=True, rngs=nnx.Rngs(0))
      nnx.update(aux_loop_model, nnx.state(no_aux_model))
      expected_aux = aux_loop_model(inputs, positions, seg, targets=loop_batch["targets"], deterministic=False).aux_loss
      assert expected_aux is not None
      self.assertGreater(float(expected_aux), 0.0)
      seen_loop_args.clear()
      total_loop_loss = m3_loop.loss_fn(aux_loop_model, loop_batch)
      np.testing.assert_allclose(float(total_loop_loss), float(ce_only_loss + expected_aux), rtol=1e-5, atol=1e-5)
      self.assertLen(seen_loop_args, 1)
      got_seg, got_targets, got_det = seen_loop_args[0]
      self.assertIs(got_seg, loop_batch["segment_ids"])
      self.assertIs(got_targets, loop_batch["targets"])
      self.assertFalse(got_det)

      seen_loop_args.clear()
      seg_fallback_batch = {
          "inputs": inputs,
          "positions": positions,
          "targets": loop_batch["targets"],
          "inputs_segmentation": seg,
      }
      fallback_loss = m3_loop.loss_fn(aux_loop_model, seg_fallback_batch)
      np.testing.assert_allclose(float(fallback_loss), float(total_loop_loss), rtol=1e-5, atol=1e-5)
      self.assertIs(seen_loop_args[0][0], seg)


_FAMILY_TO_PRESET: dict[str, tuple[str, dict[str, Any]]] = {
    "qwen3": ("qwen3-0.6b", {}),
    "llama3": ("llama3.1-8b", {}),
    "qwen3_vl": ("qwen3-vl-2b", {"use_multimodal": False}),
    "qwen3_moe": ("qwen3-30b-a3b", {}),
    "deepseek_v3": ("deepseek3-tiny", {}),
}


def _build_tiny_m3_model(family: str, mesh: jax.sharding.Mesh) -> tuple[CausalLM, int]:
  """Instantiates a tiny float32 model for a registered `m3` causal LM family."""
  if family not in _FAMILY_TO_PRESET:
    raise ValueError(f"Unknown m3 family: {family!r}")
  preset, extra = _FAMILY_TO_PRESET[family]
  cfg = m3_test_utils.tiny_model_config(preset, compute_dtype="float32", param_dtype="float32", **extra)
  moe = MoEConfig(kernel="ragged_dot") if cfg.uses_moe_executor() else None
  return m3_models.create_model(cfg, mesh, moe=moe, rngs=nnx.Rngs(0)), int(cfg.vocab_size)


class RealModelsCausalLMContractTest(parameterized.TestCase):
  """Verifies every registered `m3` causal LM family conforms to `CausalLM`."""

  @parameterized.parameters("qwen3", "llama3", "qwen3_vl", "qwen3_moe", "deepseek_v3")
  def test_family_conforms_to_causal_lm_contract(self, family: str):
    mesh = create_mesh(devices=jax.devices()[:1])
    model, vocab_size = _build_tiny_m3_model(family, mesh)
    self.assertIsInstance(model, CausalLM)

    batch_size, seq_len = 2, 8
    inputs = jax.random.randint(jax.random.key(0), (batch_size, seq_len), 1, vocab_size, dtype=jnp.int32)
    targets = jnp.roll(inputs, shift=-1, axis=-1)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))
    segment_ids = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    weights = jnp.ones((batch_size, seq_len), dtype=jnp.float32)

    @nnx.jit
    def _run_full(m: CausalLM) -> CausalLMOutput:
      return m(inputs, positions, segment_ids, targets=targets, weights=weights, return_logits=True, deterministic=True)

    @nnx.jit
    def _run_hidden(m: CausalLM) -> tuple[CausalLMOutput, jax.Array, jax.Array, jax.Array]:
      out = m(inputs, positions, segment_ids, targets=targets, weights=weights, return_logits=False, deterministic=True)
      assert out.hidden_states is not None
      head_3d = m.apply_output_head(out.hidden_states)
      flat_h = out.hidden_states.reshape(-1, out.hidden_states.shape[-1])
      head_2d = m.apply_output_head(flat_h).reshape(batch_size, seq_len, vocab_size)
      head_1d = m.apply_output_head(out.hidden_states[0, 0])
      return out, head_3d, head_2d, head_1d

    with jax.set_mesh(mesh):
      out_full = _run_full(model)
      out_hidden, head_3d, head_2d, head_1d = _run_hidden(model)

    self.assertIsInstance(out_full, CausalLMOutput)
    self.assertIsInstance(out_hidden, CausalLMOutput)
    self.assertIsNotNone(out_full.logits)
    self.assertIsNone(out_hidden.logits)
    self.assertIsNotNone(out_hidden.hidden_states)
    self.assertEqual(out_full.logits.shape, (batch_size, seq_len, vocab_size))
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_full.logits))))
    np.testing.assert_allclose(np.asarray(head_3d), np.asarray(out_full.logits), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(head_2d), np.asarray(out_full.logits), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(head_1d), np.asarray(out_full.logits[0, 0]), rtol=1e-5, atol=1e-5)
    with self.assertRaisesRegex(ValueError, "1D, 2D, or 3D"):
      model.apply_output_head(jnp.zeros((1, 1, 1, out_hidden.hidden_states.shape[-1]), dtype=jnp.float32))

    params = nnx.state(model, nnx.Param)
    mask = model.trainable_mask(params)
    self.assertEqual(jax.tree.structure(mask), jax.tree.structure(params))
    mask_leaves = jax.tree.leaves(mask)
    self.assertTrue(all(isinstance(v, bool) for v in mask_leaves))
    self.assertTrue(all(mask_leaves))

  @parameterized.parameters("qwen3", "llama3", "qwen3_moe", "deepseek_v3")
  def test_vocab_tiling_gradient_parity(self, family: str):
    """Verifies real m3 models construct with `num_vocab_tiling=2` and match untiled masked CE loss & grads."""
    mesh = create_mesh(devices=jax.devices()[:1])
    preset, extra = _FAMILY_TO_PRESET[family]
    cfg = m3_test_utils.tiny_model_config(preset, compute_dtype="float32", param_dtype="float32", **extra)
    moe = MoEConfig(kernel="ragged_dot") if cfg.uses_moe_executor() else None
    model = m3_models.create_model(cfg, mesh, moe=moe, train_cfg=TrainingConfig(num_vocab_tiling=2), rngs=nnx.Rngs(0))
    model.mesh = mesh
    vocab_size = int(cfg.vocab_size)
    seq_len = 8
    tiling_cfg = m3_test_utils.tiny_config(preset, vocab_size=vocab_size, num_vocab_tiling=2)
    # Also verify legacy pyconfig construction accepts `num_vocab_tiling=2` without raising.
    nnx.eval_shape(lambda: m3_models.create_model(tiling_cfg, mesh, moe=moe, rngs=nnx.Rngs(0)))
    inputs = jax.random.randint(jax.random.key(3), (1, seq_len), 1, vocab_size, dtype=jnp.int32)
    targets = jnp.roll(inputs, shift=-1, axis=-1)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (1, seq_len))
    seg = jnp.array([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=jnp.int32)
    data = {"targets": targets, "targets_segmentation": seg}
    gd, params, rest = nnx.split(model, nnx.Param, ...)

    def _untiled_ce(p):
      m = nnx.merge(gd, p, rest)
      logits = m(inputs, positions, seg, return_logits=True, deterministic=True).logits
      assert logits is not None
      ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), targets)
      return jnp.sum(ce * (seg != 0).astype(jnp.float32))

    def _tiled_ce(p):
      m = nnx.merge(gd, p, rest)
      hidden = m(inputs, positions, seg, return_logits=False, deterministic=True).hidden_states
      total_loss, _ = vocabulary_tiling.vocab_tiling_nnx_loss(m, hidden, data, tiling_cfg, is_train=True)
      return total_loss

    with jax.set_mesh(mesh):
      val_u, grad_u = jax.jit(jax.value_and_grad(_untiled_ce))(params)
      val_t, grad_t = jax.jit(jax.value_and_grad(_tiled_ce))(params)

    np.testing.assert_allclose(float(val_t), float(val_u), rtol=1e-4, atol=1e-4)
    pure_t = nnx.to_pure_dict(grad_t)
    head_grad = (
        pure_t["token_embedder"]["embedding"] if family == "qwen3" else pure_t["decoder"]["logits_dense"]["kernel"]
    )
    self.assertGreater(float(jnp.max(jnp.abs(head_grad))), 0.0)
    self.assertGreater(float(jnp.max(jnp.abs(pure_t["decoder"]["decoder_norm"]["scale"]))), 0.0)
    layer_grads = jax.tree.leaves(pure_t["decoder"]["layers"])
    self.assertTrue(any(float(jnp.max(jnp.abs(g))) > 0.0 for g in layer_grads))
    for g_u, g_t in zip(jax.tree.leaves(nnx.to_pure_dict(grad_u)), jax.tree.leaves(pure_t), strict=True):
      np.testing.assert_allclose(np.asarray(g_t), np.asarray(g_u), rtol=1e-4, atol=1e-4)

  @parameterized.parameters("qwen3", "llama3")
  def test_2d_apply_output_head_preserves_batch_and_context_sharding(self, family: str):
    """Regression test: 2D `apply_output_head` preserves `(fsdp, context)` sharding under CP + vocab tiling."""
    if len(jax.devices()) < 4:
      self.skipTest(f"Requires >= 4 devices, got {len(jax.devices())}")
    mesh = create_mesh(ici={"fsdp": 2, "context": 2}, devices=jax.devices()[:4])
    preset, extra = _FAMILY_TO_PRESET[family]
    cfg = m3_test_utils.tiny_model_config(preset, compute_dtype="float32", param_dtype="float32", **extra)
    model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    model.mesh = mesh
    vocab_size = int(cfg.vocab_size)
    emb_dim = int(cfg.hidden_size)
    batch_size, seq_len = 2, 8
    tile_tokens = (batch_size * seq_len) // 2  # num_vocab_tiling=2 -> 8 tokens across fsdp=2 * context=2 = 4 shards.
    tiling_cfg = m3_test_utils.tiny_config(
        preset,
        vocab_size=vocab_size,
        num_vocab_tiling=2,
        ici_fsdp_parallelism=2,
        ici_context_parallelism=2,
        per_device_batch_size=0.5,
        max_target_length=seq_len,
    )

    tile_shd = NamedSharding(mesh, P(("fsdp", "context"), None))
    batch_shd = NamedSharding(mesh, P("fsdp", "context"))
    h_tile = jax.device_put(jax.random.normal(jax.random.key(0), (tile_tokens, emb_dim), jnp.float32), tile_shd)

    gd, params, rest = nnx.split(model, nnx.Param, ...)

    @jax.jit
    def _project_tile(p, h):
      m = nnx.merge(gd, p, rest)
      return m.apply_output_head(h)

    with jax.set_mesh(mesh):
      compiled_proj = _project_tile.lower(params, h_tile).compile()
      logits_tile = compiled_proj(params, h_tile)
      hlo_text = compiled_proj.as_text() or ""

    # Output tile stays 4-way sharded over (fsdp=2, context=2): (8, V) -> (2, V) per device, no activation all-gather.
    self.assertEqual(logits_tile.sharding.shard_shape((tile_tokens, vocab_size)), (tile_tokens // 4, vocab_size))
    self.assertNotIn(tile_tokens, (emb_dim, vocab_size))
    self.assertNotIn(tile_tokens // 2, (emb_dim, vocab_size))
    self.assertIsNone(
        re.search(
            rf"=[^=\n]*f32\[(?:{tile_tokens // 2}|{tile_tokens}),(?:{emb_dim}|{vocab_size})\]"
            r"[^=\n]*\ball-gather(?:-start)?\(",
            hlo_text,
        ),
        f"Unexpected activation/logit all-gather replicating 2D tile across context:\n{hlo_text}",
    )

    inputs = jax.device_put(
        jax.random.randint(jax.random.key(4), (batch_size, seq_len), 1, vocab_size, dtype=jnp.int32), batch_shd
    )
    targets = jax.device_put(jnp.roll(inputs, shift=-1, axis=-1), batch_shd)
    positions = jax.device_put(jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len)), batch_shd)
    seg = jax.device_put(jnp.ones((batch_size, seq_len), dtype=jnp.int32).at[:, -1].set(0), batch_shd)
    data = {"targets": targets, "targets_segmentation": seg}

    def _untiled_ce(p):
      m = nnx.merge(gd, p, rest)
      logits = m(inputs, positions, seg, return_logits=True, deterministic=True).logits
      assert logits is not None
      ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), targets)
      return jnp.sum(ce * (seg != 0).astype(jnp.float32))

    def _tiled_ce(p):
      m = nnx.merge(gd, p, rest)
      hidden = m(inputs, positions, seg, return_logits=False, deterministic=True).hidden_states
      total_loss, _ = vocabulary_tiling.vocab_tiling_nnx_loss(m, hidden, data, tiling_cfg, is_train=True)
      return total_loss

    with jax.set_mesh(mesh):
      val_u, grad_u = jax.jit(jax.value_and_grad(_untiled_ce))(params)
      val_t, grad_t = jax.jit(jax.value_and_grad(_tiled_ce))(params)

    np.testing.assert_allclose(float(val_t), float(val_u), rtol=1e-4, atol=1e-4)
    for g_u, g_t in zip(
        jax.tree.leaves(nnx.to_pure_dict(grad_u)), jax.tree.leaves(nnx.to_pure_dict(grad_t)), strict=True
    ):
      np.testing.assert_allclose(np.asarray(g_t), np.asarray(g_u), rtol=1e-4, atol=1e-4)

  def test_qwen3_vl_multimodal_trainable_mask_respects_freeze_vision_encoder_params(self):
    """Verifies `Qwen3VLModel.trainable_mask` freezes only `Qwen3VLVisionEncoder_0` when configured."""
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = m3_test_utils.tiny_model_config(
        "qwen3-vl-2b", use_multimodal=True, compute_dtype="float32", param_dtype="float32"
    )
    frozen_model = m3_models.create_model(cfg, mesh, freeze_vision_encoder_params=True, rngs=nnx.Rngs(0))
    frozen_params = nnx.state(frozen_model, nnx.Param)
    frozen_mask = frozen_model.trainable_mask(frozen_params)
    self.assertEqual(jax.tree.structure(frozen_mask), jax.tree.structure(frozen_params))

    enc_flags, proj_flags, dec_flags = [], [], []
    for path, is_trainable in jax.tree_util.tree_leaves_with_path(frozen_mask):
      key = jax.tree_util.keystr(path, simple=True, separator=".")
      if key.startswith("vision_encoder.Qwen3VLVisionEncoder_0."):
        enc_flags.append(is_trainable)
      elif key.startswith("vision_encoder.Qwen3VLVisionProjector_0."):
        proj_flags.append(is_trainable)
      elif key.startswith("decoder."):
        dec_flags.append(is_trainable)
    self.assertNotEmpty(enc_flags)
    self.assertNotEmpty(proj_flags)
    self.assertNotEmpty(dec_flags)
    self.assertFalse(any(enc_flags))
    self.assertTrue(all(proj_flags))
    self.assertTrue(all(dec_flags))

    unfrozen_model = m3_models.create_model(cfg, mesh, freeze_vision_encoder_params=False, rngs=nnx.Rngs(0))
    unfrozen_mask = unfrozen_model.trainable_mask(nnx.state(unfrozen_model, nnx.Param))
    self.assertTrue(all(jax.tree.leaves(unfrozen_mask)))


if __name__ == "__main__":
  absltest.main()
