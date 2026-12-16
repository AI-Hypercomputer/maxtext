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

"""Unit tests for opt-in explicit compute-dtype token embedding all-gather."""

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


class Qwen38EmbedAgTest(unittest.TestCase):
  """Verifies parameter compatibility and fwd/bwd parity for qwen38_gather_embed_table."""

  def test_embed_ag_parity_and_param_tree(self):
    mini = qwen3_8_config.Qwen3_8FlashNextConfig.qwen3_8_flash_next_mini().model_copy(
        update={
            "dtype": "bfloat16",
            "weight_dtype": "float32",
            "use_ple_layer": False,
            "num_nextn_predict_layers": 0,
        }
    )
    base_pycfg = MaxTextConfig(**mini.to_pyconfig_dict(), scan_layers=False)
    ag_pycfg = MaxTextConfig(
        **mini.model_copy(update={"qwen38_gather_embed_table": True}).to_pyconfig_dict(),
        scan_layers=False,
    )
    mesh = _make_mesh()
    with jax.set_mesh(mesh):
      ref_model = m.create_qwen3_8_flash_next_model(base_pycfg, rngs=nnx.Rngs(3))
      ag_model = m.create_qwen3_8_flash_next_model(ag_pycfg, rngs=nnx.Rngs(3))

      ref_flat = jax.tree_util.tree_leaves_with_path(nnx.state(ref_model, nnx.Param))
      ag_flat = jax.tree_util.tree_leaves_with_path(nnx.state(ag_model, nnx.Param))
      self.assertEqual([p for p, _ in ref_flat], [p for p, _ in ag_flat])
      for (_, rv), (_, av) in zip(ref_flat, ag_flat):
        self.assertEqual(rv.shape, av.shape)
      nnx.update(ag_model, nnx.state(ref_model))

      tokens = jax.random.randint(jax.random.PRNGKey(9), (2, 16), 0, mini.vocab_size, dtype=jnp.int32)

      def _loss(mod):
        emb = mod.decoder._embed_tokens(tokens)  # pylint: disable=protected-access
        return jnp.mean(emb.astype(jnp.float32) ** 2)

      loss_r, grad_r = nnx.value_and_grad(_loss)(ref_model)
      loss_a, grad_a = nnx.value_and_grad(_loss)(ag_model)
      np.testing.assert_allclose(float(loss_a), float(loss_r), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(
          np.asarray(grad_a.decoder.token_embedder.embedding.get_value(), dtype=np.float32),
          np.asarray(grad_r.decoder.token_embedder.embedding.get_value(), dtype=np.float32),
          rtol=1e-3,
          atol=1e-3,
      )


if __name__ == "__main__":
  unittest.main()
