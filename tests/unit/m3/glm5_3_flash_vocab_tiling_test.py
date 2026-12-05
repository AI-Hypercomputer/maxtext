# Copyright 2023-2026 Google LLC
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

"""GLM-5.3-Flash vocab-tiled cross-entropy under a 4-device batch-sharded mesh.

The cpu-unit CI flavor sets --xla_force_host_platform_device_count=4; the tests skip with fewer devices.
"""

from __future__ import annotations

import os
import re

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.m3.configs import glm5_3_flash_config as glm5_config
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.glm5_3_flash import modeling_glm5_3_flash
import numpy as np

try:
  jax.config.update("jax_num_cpu_devices", 4)
except RuntimeError as e:
  if "before backends are initialized" not in str(e):
    raise

_BATCH, _SEQ, _HIDDEN, _VOCAB, _TILES = 8, 24, 64, 256, 4


def _make_cfg():
  """Constructs a 1-layer mini Glm5Config with `num_vocab_tiling=_TILES`."""
  kws = (
      "intermediate_size=128 moe_intermediate_size=32 n_routed_experts=8 num_experts_per_tok=2"
      " q_lora_rank=32 kv_lora_rank=16 num_attention_heads=4 num_key_value_heads=4 qk_nope_head_dim=16"
      " v_head_dim=16 index_n_heads=8 index_head_dim=16 index_topk=8 linear_num_key_heads=4"
      " linear_num_value_heads=4 linear_key_head_dim=16 linear_value_head_dim=16"
  )
  args = {k: int(v) for k, v in (s.split("=") for s in kws.split())}
  args.update(
      hidden_size=_HIDDEN,
      vocab_size=_VOCAB,
      num_hidden_layers=1,
      scan_layers=False,
      kda_implementation="xla",
      dtype="float32",
      weight_dtype="float32",
      num_vocab_tiling=_TILES,
  )
  return glm5_config.Glm5Config.mini_config(**args)


class Glm5VocabTilingMultiDeviceTest(parameterized.TestCase):
  """`_compute_tiled_cross_entropy` keeps the batch-sharded hidden states local and matches the untiled loss."""

  def _setup(self, ici, batch=_BATCH, seq=_SEQ):
    """Returns `(mesh, graphdef, state, hidden, targets, mask)` for a real mini `Glm5Model` on `ici`."""
    if len(jax.devices()) < 4:
      if "TEST_SRCDIR" in os.environ:
        self.fail(f"Expected >= 4 JAX devices under Bazel XLA_FLAGS, got {len(jax.devices())}")
      self.skipTest(f"Requires >= 4 JAX devices, got {len(jax.devices())}")
    mesh = m3_sharding.create_mesh(ici=ici, devices=jax.devices()[:4])
    with jax.sharding.set_mesh(mesh):
      model = modeling_glm5_3_flash.Glm5Model(_make_cfg(), mesh=mesh, place_on_devices=True, rngs=nnx.Rngs(0))
    graphdef, state = nnx.split(model)
    rng = np.random.default_rng(0)
    batch_axes = ("data", "fsdp")
    # Sharded as the model leaves its post-norm hidden states: batch over (data, fsdp), the rest replicated.
    hidden = jax.device_put(
        jnp.asarray(rng.normal(size=(batch, seq, _HIDDEN)).astype(np.float32)),
        NamedSharding(mesh, P(batch_axes, None, None)),
    )
    targets = jax.device_put(
        jnp.asarray(rng.integers(0, _VOCAB, (batch, seq)).astype(np.int32)), NamedSharding(mesh, P(batch_axes, None))
    )
    mask = jax.device_put(
        jnp.asarray((rng.random((batch, seq)) > 0.2).astype(np.int32)), NamedSharding(mesh, P(batch_axes, None))
    )
    return mesh, graphdef, state, hidden, targets, mask

  @parameterized.named_parameters(
      ("fsdp4", {"data": 1, "fsdp": 4, "tensor": 1, "expert": 1}),
      ("data2_fsdp2", {"data": 2, "fsdp": 2, "tensor": 1, "expert": 1}),
      ("fsdp2_tensor2", {"data": 1, "fsdp": 2, "tensor": 2, "expert": 1}),
  )
  def test_tiled_loss_does_not_move_tokens_across_batch_shards(self, ici):
    """fwd+bwd of the tiled loss has no all-to-all and no collective over a global tile of tokens."""
    mesh, graphdef, state, hidden, targets, mask = self._setup(ici)

    def loss(st, h):
      """Tiled cross-entropy of the real `Glm5Model` head."""
      model = nnx.merge(graphdef, st)
      return modeling_glm5_3_flash._compute_tiled_cross_entropy(  # pylint: disable=protected-access
          model, h, targets, mask, _TILES
      )[0]

    with jax.sharding.set_mesh(mesh):
      hlo = jax.jit(jax.value_and_grad(loss, argnums=(0, 1))).lower(state, hidden).compile().as_text()
    self.assertEmpty(re.findall(r"\ball-to-all(?:-start)?\(", hlo))
    # A collective whose result spans a whole global tile of tokens, or the whole (batch, seq) token grid,
    # moves activations across batch shards; the lm_head weight gather and weight-gradient reduction are expected.
    global_tile = _BATCH * _SEQ // _TILES
    token_collectives = re.findall(
        rf"= \w+\[(?:(?:\d+,)*{global_tile}(?:,\d+)*|{_BATCH},{_SEQ}(?:,\d+)*)\]\S* "
        r"(?:all-gather|all-reduce|collective-permute)",
        hlo,
    )
    self.assertEmpty(token_collectives)

  @parameterized.named_parameters(
      ("fsdp4", {"data": 1, "fsdp": 4, "tensor": 1, "expert": 1}, _BATCH, _SEQ),
      ("fsdp2_tensor2", {"data": 1, "fsdp": 2, "tensor": 2, "expert": 1}, _BATCH, _SEQ),
      # tile_size = 4 * 6 / 4 = 6 is not a multiple of the 4 batch shards: uneven tiles still compile and match.
      ("fsdp4_uneven_tile", {"data": 1, "fsdp": 4, "tensor": 1, "expert": 1}, 4, 6),
  )
  def test_tiled_loss_and_grads_match_untiled(self, ici, batch, seq):
    """The strided tiles reproduce the untiled loss and gradients."""
    mesh, graphdef, state, hidden, targets, mask = self._setup(ici, batch, seq)

    def loss(st, h, num_vocab_tiling):
      """Cross-entropy of the real `Glm5Model` head with `num_vocab_tiling` tiles."""
      model = nnx.merge(graphdef, st)
      return modeling_glm5_3_flash._compute_tiled_cross_entropy(  # pylint: disable=protected-access
          model, h, targets, mask, num_vocab_tiling
      )[0]

    with jax.sharding.set_mesh(mesh):
      grad_fn = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)), static_argnums=2)
      loss_tiled, (dstate_tiled, dh_tiled) = grad_fn(state, hidden, _TILES)
      loss_full, (dstate_full, dh_full) = grad_fn(state, hidden, 1)
    np.testing.assert_allclose(loss_tiled, loss_full, rtol=1e-5)
    np.testing.assert_allclose(dh_tiled, dh_full, rtol=1e-4, atol=1e-7)
    for tiled, full in zip(jax.tree.leaves(dstate_tiled), jax.tree.leaves(dstate_full)):
      np.testing.assert_allclose(tiled, full, rtol=1e-4, atol=1e-7)


if __name__ == "__main__":
  absltest.main()
