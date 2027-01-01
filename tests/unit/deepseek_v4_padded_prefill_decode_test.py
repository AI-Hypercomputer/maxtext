# Copyright 2023-2026 Google LLC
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

"""DeepSeek-V4 decode must match the train-mode forward pass.

MaxEngine pads the prompt to `max_prefill_predict_length`. The CSA, indexer and HCA
compressors prime their decode state (leftover buffer, accumulator index, entry count,
overlap prior) at prefill. If that priming counts pad tokens, the first decode-time
compressed blocks hold pad content at shifted positions, and decode drifts from the
forward pass once the first compressed block is emitted.

Decode also splits keys into a prefill cache and an AR cache. The sliding window must
be measured between true positions: the current token and recent decode keys stay
visible when the AR cache is longer than the window, and prompt keys leave the window
once the query is `sliding_window_size` tokens past them.

A small deepseek4 model with one CSA (ratio 4) and one HCA (ratio 8) layer is decoded
greedily; each step's logits are compared with a train-mode forward pass over the
same token sequence.
"""

import sys
import unittest
import unittest.mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.linen import partitioning as nn_partitioning

from maxtext.common.common_types import MODEL_MODE_PREFILL, MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.utils import maxtext_utils, maxtext_utils_nnx, model_creation_utils

from maxtext.inference.maxengine import maxengine
from tests.utils.test_helpers import get_test_config_path

# In cpu-unit where jetstream is not installed, gcloud_stub's ResultTokens is a plain class;
# register it as a JAX pytree so MaxEngine._prefill_jit and _generate_jit can return it.
if "_jetstream_stubs" in getattr(maxengine.engine_api.ResultTokens, "__qualname__", ""):
  try:
    jax.tree_util.register_pytree_node(
        maxengine.engine_api.ResultTokens,
        lambda r: ((r.data, r.log_prob), (r.tokens_idx, r.valid_idx, r.length_idx, r.samples_per_slot)),
        lambda aux, children: maxengine.engine_api.ResultTokens(
            data=children[0],
            log_prob=children[1],
            tokens_idx=aux[0],
            valid_idx=aux[1],
            length_idx=aux[2],
            samples_per_slot=aux[3],
        ),
    )
  except ValueError:
    pass

PROMPT = [3, 17, 42, 5, 9]
REL_TOL = 1e-3

_V4_SMALL = {
    "model_name": "deepseek4-tiny",
    "override_model_config": True,
    # A hash-routed sliding-window layer, then one CSA and one HCA layer (standard routing): each layer is compiled
    # separately (unscanned) in the prefill, decode and forward programs, so no layer is repeated.
    "base_num_decoder_layers": 3,
    "compress_ratios": [0, 4, 8],
    "first_num_hash_layers": 1,
    # mHC's Sinkhorn loop is unrolled into every layer of every program; decode and forward share it, so two
    # iterations exercise the same code as deepseek4's 20 at a fraction of the compile time.
    "sinkhorn_iterations": 2,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "vocab_size": 128,
    # Dense indexer, so top-k selection cannot hide or add compressed blocks.
    "indexer_topk": 64,
    # Prompt of 5 padded to 16: both compressors see pad-only windows at prefill.
    "max_prefill_predict_length": 16,
    "max_target_length": 48,
    "per_device_batch_size": 1,
    "scan_layers": False,
    "attention": "dot_product",
    "sparse_matmul": True,
    "use_tokamax_gmm": False,
    "megablox": False,
    "dtype": "float32",
    "weight_dtype": "float32",
    "matmul_precision": "highest",
    "mla_naive_kvcache": False,
    "decode_sampling_strategy": "greedy",
    "enable_checkpointing": False,
    "skip_jax_distributed_system": True,
}


class DeepseekV4PaddedPrefillDecodeTest(unittest.TestCase):
  """Per-step decode logits must equal the forward-pass logits at the same position."""

  def test_decode_logits_match_forward_past_sliding_window(self):
    # AR cache (64 - 16 = 48 slots) longer than the window, and decode runs past
    # prompt + window, so both cache parts need true-position windowing.
    self._check_decode_matches_forward({**_V4_SMALL, "sliding_window_size": 8, "max_target_length": 64}, 30)

  def test_decode_logits_match_forward_when_compressor_cache_fills(self):
    # Every step is checked, so this also covers the first decode steps right after the padded
    # prefill (the first compressed blocks). The HCA (ratio 8) emits decode blocks at positions
    # 7, 15, 23 and 31; decode continues to position 34, so the AR region must hold all of them.
    self._check_decode_matches_forward(_V4_SMALL, 30)

  @staticmethod
  def _compute_decode_rels(overrides, max_steps):
    """Runs `max_steps` greedy decode steps and returns per-step relative max-abs diffs vs forward pass."""
    cfg = pyconfig.initialize([sys.argv[0], get_test_config_path()], **overrides)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), mesh:
      # The PREFILL model MaxEngine builds itself. Built eagerly: under one jit, XLA compiles every parameter's
      # initializer into one large program, which takes longer on CPU than dispatching the (cached) init ops.
      model = model_creation_utils.get_nnx_create_model_fn(cfg, mesh=mesh, model_mode=MODEL_MODE_PREFILL)()
    _, params_state, _ = nnx.split(model, nnx.Param, ...)

    engine = maxengine.MaxEngine(cfg, jax.devices())
    # load_params builds (and compiles the init of) the same PREFILL model again only to take its graph and
    # non-parameter state before it reshards the given params; hand it the model built above instead.
    with unittest.mock.patch.object(maxtext_utils_nnx, "create_nnx_sharded_model", lambda *args, **kwargs: model):
      params = engine.load_params(params=params_state)
    padded = jnp.asarray(PROMPT + [0] * (cfg.max_prefill_predict_length - len(PROMPT)), dtype=jnp.int32)
    prefix, first_token = engine.prefill(params=params, padded_tokens=padded, true_length=len(PROMPT))
    decode_logits_dev = [jnp.reshape(prefix["logits"], (-1,))[-cfg.vocab_size :]]
    step_tokens_dev = [first_token.data[0, 0]]
    decode_state = engine.init_decode_state()
    decode_state = engine.insert(prefix, decode_state, slot=0)
    for _ in range(max_steps):
      decode_state, result = engine.generate(params, decode_state)
      decode_logits_dev.append(jnp.reshape(decode_state["logits"][0], (-1,))[-cfg.vocab_size :])
      step_tokens_dev.append(result.data[0, 0])

    decode_logits_np, step_tokens_np = jax.device_get((jnp.stack(decode_logits_dev), jnp.stack(step_tokens_dev)))
    decode_logits = [np.asarray(row, dtype=np.float64) for row in decode_logits_np]
    tokens = list(PROMPT) + [int(t) for t in step_tokens_np]

    seq = cfg.max_target_length
    batch = cfg.micro_batch_size_to_train_on
    ids = jnp.tile(jnp.asarray([tokens + [0] * (seq - len(tokens))], dtype=jnp.int32), (batch, 1))
    positions = jnp.tile(jnp.arange(seq, dtype=jnp.int32)[None], (batch, 1))
    segment_ids = jnp.tile(jnp.asarray([[1] * len(tokens) + [0] * (seq - len(tokens))], dtype=jnp.int32), (batch, 1))

    @jax.jit
    def _forward_jit(params, ids_in, pos_in, seg_in):
      # The train model is built inside the jit: its own random init is dead code once the
      # prefill model's params are loaded, so no separate (eager) model build is needed.
      m = model_creation_utils.create_model(cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=0))
      nnx.update(m, params)
      return m(ids_in, pos_in, decoder_segment_ids=seg_in, enable_dropout=False, model_mode=MODEL_MODE_TRAIN)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), mesh:
      ref = _forward_jit(params_state, ids, positions, segment_ids)
    ref = np.asarray(jax.device_get(ref[0]), dtype=np.float64)

    rels = []
    for k, dec in enumerate(decode_logits):
      row = ref[len(PROMPT) - 1 + k]
      rels.append(float(np.max(np.abs(dec - row)) / np.max(np.abs(row))))
    return rels

  def _check_decode_matches_forward(self, overrides, steps):
    """Greedy-decodes `steps` tokens after a padded prefill and compares each step with the forward pass."""
    rels = self._compute_decode_rels(overrides, steps)
    worst = int(np.argmax(rels))
    self.assertLessEqual(
        rels[worst],
        REL_TOL,
        f"decode step {worst} (position {len(PROMPT) - 1 + worst}) rel max-abs {rels[worst]:.3e}; "
        f"per-step rel: {[f'{r:.1e}' for r in rels]}",
    )


if __name__ == "__main__":
  unittest.main()
