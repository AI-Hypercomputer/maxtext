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

"""Unit tests for compute-dtype casting before vocab_tiling_ag_once all-gather."""

from types import SimpleNamespace
import unittest

from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import ShardMode
from maxtext.utils import vocabulary_tiling


class _RecordingNorm(nnx.Module):
  """Minimal 1D scale norm."""

  def __init__(self, dim: int):
    self.scale = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

  def __call__(self, x):
    return x * self.scale[...].astype(x.dtype)


class _HeadDtypeRecordingModel(nnx.Module):
  """Records observed head kernel and norm scale dtypes during tiled logits."""

  def __init__(self, emb_dim: int, vocab_size: int, mesh, observed: dict, *, rngs: nnx.Rngs):
    self.mesh = mesh
    self.observed = observed
    self.decoder_norm = _RecordingNorm(emb_dim)
    self.logits_dense = nnx.Linear(
        emb_dim, vocab_size, use_bias=False, dtype=jnp.float32, param_dtype=jnp.float32, rngs=rngs
    )

  def logits_from_hidden_states_for_vocab_tiling(self, hidden_states, deterministic, model_mode):
    del deterministic, model_mode
    self.observed["kernel_dtype"] = self.logits_dense.kernel[...].dtype
    self.observed["scale_dtype"] = self.decoder_norm.scale[...].dtype
    normed = self.decoder_norm(hidden_states)
    return jnp.dot(normed.astype(jnp.float32), self.logits_dense.kernel[...].astype(jnp.float32))


class VocabTilingBf16AgTest(unittest.TestCase):

  def _run_case(self, *, logits_dot_in_fp32: bool):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape(1), ("data",))
    emb_dim = 8
    vocab_size = 16
    observed = {}
    config = SimpleNamespace(
        enable_dropout=False,
        shard_mode=ShardMode.AUTO,
        debug_sharding=False,
        vocab_tiling_ag_once=True,
        num_vocab_tiling=2,
        vocab_size=vocab_size,
        z_loss_multiplier=0.0,
        dtype=jnp.bfloat16,
        logits_dot_in_fp32=logits_dot_in_fp32,
    )
    rules = (
        ("activation_embed_and_logits_batch", "data"),
        ("activation_embed_and_logits_batch_sequence", "data"),
        ("activation_length", None),
        ("activation_embed", None),
        ("activation_vocab", None),
        ("num_tile", None),
    )

    model = _HeadDtypeRecordingModel(emb_dim, vocab_size, mesh, observed, rngs=nnx.Rngs(0))
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    hidden = jax.random.normal(jax.random.PRNGKey(1), (2, 8, emb_dim), dtype=jnp.bfloat16)
    targets = jax.random.randint(jax.random.PRNGKey(2), (2, 8), 0, vocab_size)
    segmentation = jnp.ones((2, 8), dtype=jnp.int32)
    data = {"targets": targets, "targets_segmentation": segmentation}

    def loss_fn(p, h):
      m = nnx.merge(graphdef, p, rest, copy=True)
      with nn.logical_axis_rules(rules):
        total_loss, _ = vocabulary_tiling.vocab_tiling_nnx_loss(m, h, data, config, is_train=True)
      return total_loss

    with jax.set_mesh(mesh):
      _, (param_grads, _) = jax.value_and_grad(loss_fn, argnums=(0, 1))(params, hidden)
    return observed, param_grads

  def test_casts_2d_head_kernel_to_bf16_and_preserves_1d_norm_scale_fp32(self):
    observed, param_grads = self._run_case(logits_dot_in_fp32=False)
    self.assertEqual(observed["kernel_dtype"], jnp.bfloat16)
    self.assertEqual(observed["scale_dtype"], jnp.float32)
    self.assertEqual(param_grads["logits_dense"]["kernel"].get_value().dtype, jnp.float32)
    self.assertEqual(param_grads["decoder_norm"]["scale"].get_value().dtype, jnp.float32)

  def test_respects_logits_dot_in_fp32(self):
    observed, param_grads = self._run_case(logits_dot_in_fp32=True)
    self.assertEqual(observed["kernel_dtype"], jnp.float32)
    self.assertEqual(observed["scale_dtype"], jnp.float32)
    self.assertEqual(param_grads["logits_dense"]["kernel"].get_value().dtype, jnp.float32)


if __name__ == "__main__":
  unittest.main()
