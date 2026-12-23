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

"""Zero-copy unscanned decoder layer-name translation in `train_state_nnx`."""

import unittest

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common import train_state_nnx
import optax


class _CustomAuxVar(nnx.Variable):  # pylint: disable=abstract-method
  pass


def _decoder_for(shape: str, leaf, index_key=0):
  if shape == "legacy":
    return {"layers_0": {"w": leaf}, "decoder_norm": {"scale": leaf}}
  if shape == "sequential":
    return {"layers": {"layers": {index_key: {"w": leaf}}}, "decoder_norm": {"scale": leaf}}
  if shape == "list":
    return {"layers": {index_key: {"w": leaf}}, "decoder_norm": {"scale": leaf}}
  raise ValueError(f"Unknown shape: {shape}")


def _items_for(shape: str, leaf, index_key=0):
  def dec():
    return _decoder_for(shape, leaf, index_key=index_key)

  moments = {"mu": {"decoder": dec()}, "nu": {"decoder": dec()}}
  return {
      "params": {"params": {"decoder": dec()}},
      "opt_state": [{"inner_states": {"trainable": {"inner_state": {0: moments}}}}],
      "nnx_aux": {"model": {"decoder": dec()}},
  }


class CheckpointTest(unittest.TestCase):

  def test_restore_target_follows_checkpoint_layout(self):
    leaf = jnp.ones((2,))
    m3 = {"decoder": _decoder_for("sequential", leaf)}
    legacy = {"decoder": _decoder_for("legacy", leaf)}
    scanned = {"decoder": {"layers": {"w": leaf}}}

    target = train_state_nnx.match_checkpoint_layer_names(m3, legacy)
    self.assertEqual(set(target["decoder"]), {"layers_0", "decoder_norm"})
    self.assertIs(train_state_nnx.from_legacy_layer_names(target, m3)["decoder"]["layers"]["layers"][0]["w"], leaf)
    self.assertIs(train_state_nnx.match_checkpoint_layer_names(m3, m3), m3)
    self.assertIs(train_state_nnx.match_checkpoint_layer_names(scanned, scanned), scanned)
    self.assertIs(train_state_nnx.from_legacy_layer_names(m3, m3)["decoder"]["layers"]["layers"][0]["w"], leaf)
    self.assertIs(train_state_nnx.from_legacy_layer_names(scanned, scanned), scanned)
    self.assertIs(train_state_nnx.match_checkpoint_layer_names(scanned, legacy), scanned)

  def test_all_three_shapes_round_trip_across_params_opt_state_and_nnx_aux(self):
    leaf = jnp.ones((2,))
    meta_leaf = "meta"
    for target_shape in ("legacy", "sequential", "list"):
      for ckpt_shape in ("legacy", "sequential", "list"):
        with self.subTest(target=target_shape, checkpoint=ckpt_shape):
          target = _items_for(target_shape, leaf, index_key=0)
          # Orbax metadata stores integer dict keys as decimal strings.
          ckpt_meta = _items_for(ckpt_shape, meta_leaf, index_key="0")
          matched = train_state_nnx.match_checkpoint_layer_names(target, ckpt_meta)
          if target_shape == ckpt_shape:
            self.assertIs(matched, target)
          else:
            expected_matched = _items_for(ckpt_shape, leaf, index_key=0)
            self.assertEqual(jax.tree.structure(matched), jax.tree.structure(expected_matched))
            jax.tree.map(self.assertIs, matched, expected_matched)
          restored = train_state_nnx.from_legacy_layer_names(matched, target)
          self.assertEqual(jax.tree.structure(restored), jax.tree.structure(target))
          jax.tree.map(self.assertIs, restored, target)

  def test_to_checkpoint_dict_for_save_normalizes_unscanned_layers(self):
    class _Block(nnx.Module):

      def __init__(self, rngs):
        self.proj = nnx.Linear(2, 2, use_bias=False, rngs=rngs)
        self.bias_aux = _CustomAuxVar(jnp.zeros((2,)))

    class _Model(nnx.Module):

      def __init__(self, layers):
        self.decoder = nnx.Module()
        self.decoder.layers = layers

    for use_sequential in (True, False):
      with self.subTest(use_sequential=use_sequential):
        block = _Block(nnx.Rngs(0))
        layers = nnx.Sequential(block) if use_sequential else nnx.List([block])
        model = _Model(layers)
        opt = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
        state = train_state_nnx.TrainStateNNX(model, opt)

        raw = train_state_nnx.to_checkpoint_dict(state)
        self.assertIn("layers", raw["params"]["params"]["decoder"])

        for_save = train_state_nnx.to_checkpoint_dict_for_save(state)
        self.assertIn("layers_0", for_save["params"]["params"]["decoder"])
        self.assertNotIn("layers", for_save["params"]["params"]["decoder"])
        self.assertIn("layers_0", for_save["params"]["_CustomAuxVar"]["decoder"])
        self.assertIn("layers_0", for_save["opt_state"][0]["mu"]["params"]["decoder"])
        self.assertIn("layers_0", for_save["nnx_aux"]["model"]["decoder"])
        self.assertIs(
            for_save["params"]["params"]["decoder"]["layers_0"]["proj"]["kernel"],
            model.decoder.layers.layers[0].proj.kernel[...]
            if use_sequential
            else model.decoder.layers[0].proj.kernel[...],
        )


if __name__ == "__main__":
  unittest.main()
