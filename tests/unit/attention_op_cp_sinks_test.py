# Copyright 2023–2027 Google LLC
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
"""End-to-end CP + sparse indexer + attention_sink parity tests."""

from __future__ import annotations

import os

# Request 4 simulated CPU devices before JAX initializes its backend so the
# 2x2 (context=2, tensor=2) mesh exercises real shard_map CP + head sharding.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

# pylint: disable=wrong-import-position,g-import-not-at-top
from absl.testing import absltest
from absl.testing import parameterized
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import AttentionType
from maxtext.common.common_types import DEFAULT_MASK_VALUE
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import attention_op
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import numpy as np
import pytest
# pylint: enable=wrong-import-position,g-import-not-at-top

pytestmark = [pytest.mark.cpu_only]

_BASE_CONFIG = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")


def _make_cp_config(*, load_balanced: bool):
  """Builds a 4-device CPU config with CP=2 and TP=2 for MLA + sinks."""
  return pyconfig.initialize(
      ["", _BASE_CONFIG],
      run_name="test_cp_indexer_sinks",
      enable_checkpointing=False,
      skip_jax_distributed_system=True,
      hardware="cpu",
      attention="flash",
      attention_type=AttentionType.MLA.value,
      use_tokamax_splash=True,
      use_jax_splash=False,
      use_indexer=True,
      attention_sink=True,
      q_lora_rank=16,
      kv_lora_rank=16,
      qk_nope_head_dim=8,
      qk_rope_head_dim=8,
      v_head_dim=16,
      head_dim=16,
      base_num_query_heads=4,
      base_num_kv_heads=4,
      max_target_length=32,
      sa_block_q=16,
      sa_block_kv=16,
      sa_block_kv_compute=16,
      sa_block_q_dkv=16,
      sa_block_kv_dkv=16,
      sa_block_kv_dkv_compute=16,
      context_parallel_strategy="all_gather",
      context_parallel_load_balance=load_balanced,
      ici_context_parallelism=2,
      ici_tensor_parallelism=2,
      ici_fsdp_parallelism=1,
      per_device_batch_size=1.0,
      dtype="float32",
      weight_dtype="float32",
      packing=False,
      dataset_type="synthetic",
  )


def _reference_attention(q, k, v, segment_ids, indexer_mask, sinks):
  """Dense float32 reference attention with segment IDs, mask, and sinks."""
  # Inputs are [batch, seq, heads, dim]; compute logits in [batch, heads, q, k].
  logits = jnp.einsum("bqhd,bkhd->bhqk", q, k)
  valid = indexer_mask == 0.0
  if segment_ids is not None:
    valid = jnp.logical_and(valid, segment_ids[:, :, None] == segment_ids[:, None, :])
  logits = jnp.where(valid[:, None, :, :], logits, DEFAULT_MASK_VALUE)
  sink_logits = jnp.broadcast_to(sinks[None, :, None, None], (*logits.shape[:-1], 1))
  probs = jax.nn.softmax(jnp.concatenate([logits, sink_logits], axis=-1), axis=-1)[..., :-1]
  return jnp.einsum("bhqk,bkhd->bqhd", probs, v)


class AttentionOpCpSinksTest(parameterized.TestCase):
  """Verifies all-gather CP + sparse indexer + attention_sink end-to-end."""

  @classmethod
  def setUpClass(cls):
    """Builds shared inputs and dense float32 reference outputs and gradients."""
    super().setUpClass()
    if jax.device_count() < 4:
      return
    batch, seq_len, num_heads, head_dim = 2, 32, 4, 16
    keys = jax.random.split(jax.random.key(7), 6)
    cls._q = jax.random.normal(keys[0], (batch, seq_len, num_heads, head_dim))
    cls._k = jax.random.normal(keys[1], (batch, seq_len, num_heads, head_dim))
    cls._v = jax.random.normal(keys[2], (batch, seq_len, num_heads, head_dim))
    cls._sinks = jax.random.normal(keys[3], (num_heads,))
    cls._cotangent = jax.random.normal(keys[4], (batch, seq_len, num_heads, head_dim))
    cls._seg = jnp.broadcast_to(
        (jnp.arange(seq_len) >= seq_len // 2).astype(jnp.int32) + 1,
        (batch, seq_len),
    )

    # Sparse causal-ish indexer mask with active diagonal.
    sparse = jax.random.bernoulli(keys[5], 0.4, (batch, seq_len, seq_len))
    causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    valid_mask = jnp.logical_or(
        jnp.logical_and(sparse, causal[None, :, :]),
        jnp.eye(seq_len, dtype=jnp.bool_)[None, :, :],
    )
    cls._indexer_mask = jnp.where(valid_mask, 0.0, DEFAULT_MASK_VALUE)

    def ref_loss(q_, k_, v_, sinks_):
      out = _reference_attention(q_, k_, v_, cls._seg, cls._indexer_mask, sinks_)
      return jnp.sum(out * cls._cotangent), out

    (_, cls._expected_out), cls._expected_grads = jax.jit(
        jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3), has_aux=True)
    )(cls._q, cls._k, cls._v, cls._sinks)

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest("Needs 4 host devices; set" " XLA_FLAGS=--xla_force_host_platform_device_count=4")

  @parameterized.named_parameters(
      ("contiguous", False),
      ("load_balanced", True),
  )
  def test_all_gather_cp_indexer_sinks_forward_and_backward_parity(self, load_balanced):
    """CP=2, TP=2 flash + indexer + sinks matches dense reference grads."""
    cfg = _make_cp_config(load_balanced=load_balanced)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    op = attention_op.AttentionOp(
        config=cfg,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        max_target_length=cfg.max_target_length,
        mesh=mesh,
        attention_kernel="flash",
        attention_type=AttentionType.MLA,
    )

    q, k, v, sinks = self._q, self._k, self._v, self._sinks
    seg, indexer_mask, cotangent = self._seg, self._indexer_mask, self._cotangent

    cp_size = 2
    if load_balanced:
      q_in = max_utils.reorder_sequence(q, cp_size=cp_size, seq_dim=1, to_contiguous=False)
      k_in = max_utils.reorder_sequence(k, cp_size=cp_size, seq_dim=1, to_contiguous=False)
      v_in = max_utils.reorder_sequence(v, cp_size=cp_size, seq_dim=1, to_contiguous=False)
      seg_in = max_utils.reorder_sequence(seg, cp_size=cp_size, seq_dim=1, to_contiguous=False)
      mask_in = max_utils.reorder_sequence(indexer_mask, cp_size=cp_size, seq_dim=1, to_contiguous=False)
      mask_in = max_utils.reorder_sequence(mask_in, cp_size=cp_size, seq_dim=2, to_contiguous=False)
      cotangent_in = max_utils.reorder_sequence(cotangent, cp_size=cp_size, seq_dim=1, to_contiguous=False)
    else:
      q_in, k_in, v_in, seg_in, mask_in, cotangent_in = (
          q,
          k,
          v,
          seg,
          indexer_mask,
          cotangent,
      )

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):

      def cp_flash_out(q_, k_, v_, sinks_):
        out, _ = op.tpu_flash_attention(
            q_,
            k_,
            v_,
            seg_in,
            sinks=sinks_,
            indexer_mask=mask_in,
            model_mode=MODEL_MODE_TRAIN,
            sequence_load_balanced=load_balanced,
        )
        return out

      def cp_loss(q_, k_, v_, sinks_):
        out = cp_flash_out(q_, k_, v_, sinks_)
        return jnp.sum(out * cotangent_in), out

      (_, actual_out), actual_grads = jax.jit(jax.value_and_grad(cp_loss, argnums=(0, 1, 2, 3), has_aux=True))(
          q_in, k_in, v_in, sinks
      )

    if load_balanced:
      actual_out = max_utils.reorder_sequence(actual_out, cp_size=cp_size, seq_dim=1, to_contiguous=True)
      actual_grads = (
          max_utils.reorder_sequence(actual_grads[0], cp_size=cp_size, seq_dim=1, to_contiguous=True),
          max_utils.reorder_sequence(actual_grads[1], cp_size=cp_size, seq_dim=1, to_contiguous=True),
          max_utils.reorder_sequence(actual_grads[2], cp_size=cp_size, seq_dim=1, to_contiguous=True),
          actual_grads[3],
      )

    np.testing.assert_allclose(
        np.asarray(actual_out),
        np.asarray(self._expected_out),
        rtol=1e-4,
        atol=1e-4,
    )
    for name, actual_g, expected_g in zip(("q", "k", "v", "sinks"), actual_grads, self._expected_grads):
      np.testing.assert_allclose(
          np.asarray(actual_g),
          np.asarray(expected_g),
          rtol=1e-4,
          atol=1e-4,
          err_msg=f"d{name}",
      )


if __name__ == "__main__":
  absltest.main()
