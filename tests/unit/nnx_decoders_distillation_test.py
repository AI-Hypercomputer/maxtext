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

"""Tests for the distillation-specific outputs of NNXDecoder."""

import sys
import unittest

from absl.testing import absltest
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers.embeddings import attend_on_embedding
from maxtext.layers.embeddings import Embed
from maxtext.layers.nnx_decoders import NNXDecoder
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np

_BASE_CONFIG = {
    "per_device_batch_size": 1.0,
    "run_name": "nnx_decoders_distillation_test",
    "enable_checkpointing": False,
    "base_num_decoder_layers": 3,
    "attention": "dot_product",
    "max_target_length": 16,
    "max_prefill_predict_length": 4,
    "base_emb_dim": 64,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 2,
    "base_mlp_dim": 128,
    "head_dim": 32,
    "vocab_size": 128,
    "scan_layers": False,
    "remat_policy": "full",
    "skip_jax_distributed_system": True,
}


def _make_config(**overrides):
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path()], override_model_config=True, **{**_BASE_CONFIG, **overrides}
  )


class FusedLMHeadDecoderTest(unittest.TestCase):
  """Covers the `distill_fused_lm_head` output of the decoder."""

  def test_fused_head_outputs_reproduce_logits(self):
    """In training mode the decoder returns (hidden, embedding) that reproduce its logits via tied-embedding attend."""
    outputs = {}
    for fused in (False, True):
      cfg = _make_config(
          distill_fused_lm_head=fused, logits_via_embedding=True, final_logits_soft_cap=5.0, logits_dot_in_fp32=True
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      decoder = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      embedding = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(0),
      )
      batch, seq_len = cfg.global_batch_size_to_train_on, cfg.max_target_length
      ids = jax.random.randint(jax.random.PRNGKey(0), (batch, seq_len), 0, cfg.vocab_size)
      segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
      positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
      logits = decoder(
          embedding, ids, positions, decoder_segment_ids=segment_ids, deterministic=True, model_mode=MODEL_MODE_TRAIN
      )[0]
      outputs[fused] = (logits, cfg)

    reference, _ = outputs[False]
    (hidden, table), cfg = outputs[True]
    reconstructed = attend_on_embedding(hidden, table, jnp.float32, cfg)
    if cfg.normalize_embedding_logits:
      reconstructed = reconstructed / jnp.sqrt(hidden.shape[-1])
    if cfg.final_logits_soft_cap:
      reconstructed = jnp.tanh(reconstructed / cfg.final_logits_soft_cap) * cfg.final_logits_soft_cap
    np.testing.assert_allclose(
        np.asarray(reconstructed, np.float32),
        np.asarray(reference, np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


if __name__ == "__main__":
  absltest.main()
