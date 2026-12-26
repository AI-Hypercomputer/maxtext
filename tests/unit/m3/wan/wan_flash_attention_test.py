# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for `WanModel(attention="wan_flash")`, the Wan path onto the `maxtext.m3.kernels.diffusers` kernels.

The kernels themselves are tested in `tests/unit/m3/kernels/diffusers_attention_kernels_test.py`; here the whole model
(with and without padding the video tokens once for the kernel) is checked against `dot_product`. TPU only.
"""

import unittest

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.m3.configs import config as config_lib
from maxtext.m3.models.wan import WanModel, utils_wan

# pylint: enable=wrong-import-position

_D = 128  # the kernels need head_dim 128


def _rel_l2(actual, expected):
  actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
  return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30))


# Tiny Wan transformer with the kernels' head_dim 128; 2 x 10 x 12 latents -> 2 x 5 x 6 = 60 video tokens, which
# `WanModel` pads once to the kernel's length (`pad_tokens_for_wan_flash`) and slices off before the head.
_MODEL_CONFIG = {
    "attention_head_dim": _D,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "ffn_dim": 512,
    "freq_dim": 32,
    "in_channels": 4,
    "num_attention_heads": 2,
    "num_layers": 2,
    "out_channels": 4,
    "patch_size": [1, 2, 2],
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 64,
    "text_dim": 64,
}


@pytest.mark.tpu_only
class WanFlashModelTest(parameterized.TestCase):
  """`WanModel(attention="wan_flash")` matches `dot_product` on the same weights: output and parameter gradients."""

  @parameterized.named_parameters(("pad_tokens_once", True), ("pad_in_kernel", False))
  def test_matches_dot_product(self, pad_tokens):
    latents = jax.random.normal(jax.random.key(0), (2, _MODEL_CONFIG["in_channels"], 2, 10, 12))
    timestep = jnp.array([500.0, 20.0])
    text = jax.random.normal(jax.random.key(1), (2, 32, _MODEL_CONFIG["text_dim"]))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), utils_wan.WAN_MESH_AXES)
    sharding = utils_wan.WanSharding.from_rules(
        config_lib.initialize(["", utils_wan.WAN21_CONFIG_PATH], unittest=True).device.logical_axis_rules
    )
    with jax.set_mesh(mesh):
      dot = WanModel(rngs=nnx.Rngs(0), attention="dot_product", sharding=sharding, scan_layers=False, **_MODEL_CONFIG)
      fast = WanModel(
          rngs=nnx.Rngs(0),
          attention="wan_flash",
          flash_min_seq_length=0,
          pad_tokens_for_wan_flash=pad_tokens,
          sharding=sharding,
          scan_layers=False,
          **_MODEL_CONFIG,
      )
      nnx.update(fast, nnx.state(dot, nnx.Param))

      @nnx.jit
      def loss_and_grads(model):
        def loss(model):
          out = model(latents, timestep, text)
          return jnp.mean(jnp.square(out.astype(jnp.float32))), out

        return nnx.value_and_grad(loss, has_aux=True)(model)

      (_, out_ref), grads_ref = loss_and_grads(dot)
      (_, out), grads = loss_and_grads(fast)
    self.assertEqual(out.shape, latents.shape)
    self.assertLess(_rel_l2(out, out_ref), 2e-2)
    for (path, g), (_, g_ref) in zip(nnx.to_flat_state(grads), nnx.to_flat_state(grads_ref)):
      self.assertLess(_rel_l2(g[...], g_ref[...]), 5e-2, str(path))


if __name__ == "__main__":
  unittest.main()
