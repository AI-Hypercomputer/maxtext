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

"""Unit tests for Qwen3.8 checkpoint-compatible shared projection fusion."""

import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.configs.types import MaxTextConfig
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as m
from maxtext.m3.models.qwen3_8_flash_next import qwen3_8_config


def _make_mesh():
  return jax.sharding.Mesh(
      np.array(jax.devices()).reshape(len(jax.devices()), 1, 1, 1, 1, 1),
      ("fsdp", "fsdp_transpose", "context", "expert", "tensor", "tensor_sequence"),
  )


class _CustomLinear(nnx.Linear):
  """Subclass simulating a wrapped (e.g. quantized or LoRA) linear layer."""


class Qwen38ProjFusionTest(unittest.TestCase):
  """Verifies checkpoint compatibility, fwd/bwd parity, and quantization/LoRA guards."""

  def test_full_mini_model_parity_and_identical_param_tree(self):
    mini = qwen3_8_config.Qwen3_8FlashNextConfig.qwen3_8_flash_next_mini().model_copy(
        update={
            "dtype": "float32",
            "weight_dtype": "float32",
            "use_ple_layer": False,
            "num_nextn_predict_layers": 0,
            "qsa_attention_kernel": "flash",
        }
    )
    base_pycfg = MaxTextConfig(**mini.to_pyconfig_dict(), scan_layers=False)
    fused_pycfg = MaxTextConfig(
        **mini.model_copy(
            update={
                "qwen38_fuse_shared_projections": True,
                "qwen38_fuse_gdn_z": True,
            }
        ).to_pyconfig_dict(),
        scan_layers=False,
    )
    mesh = _make_mesh()
    with jax.set_mesh(mesh):
      ref_model = m.create_qwen3_8_flash_next_model(base_pycfg, rngs=nnx.Rngs(7))
      fused_model = m.create_qwen3_8_flash_next_model(fused_pycfg, rngs=nnx.Rngs(7))

      ref_flat = jax.tree_util.tree_leaves_with_path(nnx.state(ref_model, nnx.Param))
      fused_flat = jax.tree_util.tree_leaves_with_path(nnx.state(fused_model, nnx.Param))
      self.assertEqual([p for p, _ in ref_flat], [p for p, _ in fused_flat])
      for (_, rv), (_, fv) in zip(ref_flat, fused_flat):
        self.assertEqual(rv.shape, fv.shape)
      nnx.update(fused_model, nnx.state(ref_model))

      tokens = jax.random.randint(jax.random.PRNGKey(11), (2, 16), 0, mini.vocab_size, dtype=jnp.int32)
      positions = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (2, 16))

      def _loss(mod):
        logits = mod(tokens, positions)
        return jnp.mean(logits.astype(jnp.float32) ** 2)

      loss_r, grad_r = nnx.value_and_grad(_loss)(ref_model)
      loss_f, grad_f = nnx.value_and_grad(_loss)(fused_model)
      np.testing.assert_allclose(float(loss_f), float(loss_r), rtol=1e-4, atol=1e-4)
      for gr, gf in zip(jax.tree.leaves(nnx.state(grad_r)), jax.tree.leaves(nnx.state(grad_f))):
        np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=1e-3, atol=1e-3)

  def test_quantization_rejects_fused_projections(self):
    mini = qwen3_8_config.Qwen3_8FlashNextConfig.qwen3_8_flash_next_mini().model_copy(
        update={
            "dtype": "float32",
            "weight_dtype": "float32",
            "use_ple_layer": False,
            "num_nextn_predict_layers": 0,
            "qwen38_fuse_shared_projections": True,
        }
    )
    quant_pycfg = MaxTextConfig(**mini.to_pyconfig_dict(), scan_layers=False, quantization="fp8")
    mesh = _make_mesh()
    with jax.set_mesh(mesh):
      with self.assertRaisesRegex(ValueError, "quantization or LoRA"):
        m.create_qwen3_8_flash_next_model(quant_pycfg, rngs=nnx.Rngs(0))

  def test_can_fuse_linears_rejects_wrapped_or_custom_dot_general(self):
    plain = nnx.Linear(8, 8, use_bias=False, rngs=nnx.Rngs(0))
    self.assertTrue(m._can_fuse_linears(plain))

    wrapped = _CustomLinear(8, 8, use_bias=False, rngs=nnx.Rngs(1))
    self.assertFalse(m._can_fuse_linears(plain, wrapped))

    custom_dot = nnx.Linear(8, 8, use_bias=False, dot_general=lambda *a, **k: None, rngs=nnx.Rngs(2))
    self.assertFalse(m._can_fuse_linears(plain, custom_dot))

    custom_prec = nnx.Linear(8, 8, use_bias=False, precision=jax.lax.Precision.HIGHEST, rngs=nnx.Rngs(3))
    self.assertFalse(m._can_fuse_linears(plain, custom_prec))


if __name__ == "__main__":
  unittest.main()
