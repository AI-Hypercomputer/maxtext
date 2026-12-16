# Copyright 2026 Google LLC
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

"""Regression tests for lm_head gradients under NNX vocabulary tiling."""

from types import SimpleNamespace
import unittest

from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import ShardMode
from maxtext.utils import max_utils
from maxtext.utils import vocabulary_tiling


class _LmHeadModel(nnx.Module):
  """Minimal NNX model whose output projection is named lm_head."""

  def __init__(self, emb_dim: int, vocab_size: int, mesh, *, rngs: nnx.Rngs):
    self.mesh = mesh
    self.trunk = nnx.Linear(emb_dim, emb_dim, use_bias=False, rngs=rngs)
    self.lm_head = nnx.Linear(emb_dim, vocab_size, use_bias=False, rngs=rngs)

  def logits_from_hidden_states_for_vocab_tiling(self, hidden_states, deterministic, model_mode):
    del deterministic, model_mode
    return self.lm_head(hidden_states)


class VocabTilingLmHeadTest(unittest.TestCase):

  def test_lm_head_receives_nonzero_gradient_matching_untiled_ce(self):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape(1), ("data",))
    emb_dim = 8
    vocab_size = 16
    batch_size = 2
    seq_len = 8

    config = SimpleNamespace(
        enable_dropout=False,
        shard_mode=ShardMode.AUTO,
        debug_sharding=False,
        vocab_tiling_ag_once=False,
        num_vocab_tiling=2,
        vocab_size=vocab_size,
        z_loss_multiplier=0.0,
    )
    rules = (
        ("activation_embed_and_logits_batch", "data"),
        ("activation_embed_and_logits_batch_sequence", "data"),
        ("activation_length", None),
        ("activation_embed", None),
        ("activation_vocab", None),
        ("num_tile", None),
    )

    model = _LmHeadModel(emb_dim, vocab_size, mesh, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    hidden = jax.random.normal(jax.random.PRNGKey(1), (batch_size, seq_len, emb_dim), dtype=jnp.float32)
    targets = jax.random.randint(jax.random.PRNGKey(2), (batch_size, seq_len), 0, vocab_size)
    segmentation = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    data = {"targets": targets, "targets_segmentation": segmentation}

    def tiled_loss_fn(p, h):
      m = nnx.merge(graphdef, p, rest, copy=True)
      with nn.logical_axis_rules(rules):
        total_loss, _ = vocabulary_tiling.vocab_tiling_nnx_loss(m, h, data, config, is_train=True)
      return total_loss

    def untiled_loss_fn(p, h):
      m = nnx.merge(graphdef, p, rest, copy=True)
      logits = m.lm_head(h)
      one_hot = jax.nn.one_hot(targets, vocab_size)
      xent, _ = max_utils.cross_entropy_with_logits(logits, one_hot, z_loss=0.0)
      return jnp.sum(xent * (segmentation != 0))

    with jax.set_mesh(mesh):
      tiled_loss, (tiled_param_grads, tiled_h_grad) = jax.value_and_grad(tiled_loss_fn, argnums=(0, 1))(params, hidden)
      untiled_loss, (untiled_param_grads, untiled_h_grad) = jax.value_and_grad(untiled_loss_fn, argnums=(0, 1))(
          params, hidden
      )

    lm_head_grad = tiled_param_grads["lm_head"]["kernel"].get_value()
    ref_lm_head_grad = untiled_param_grads["lm_head"]["kernel"].get_value()

    self.assertGreater(float(jnp.linalg.norm(lm_head_grad)), 0.0)
    np.testing.assert_allclose(np.asarray(tiled_loss), np.asarray(untiled_loss), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(lm_head_grad), np.asarray(ref_lm_head_grad), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(tiled_h_grad), np.asarray(untiled_h_grad), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  unittest.main()
