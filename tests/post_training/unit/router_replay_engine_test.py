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
"""Tests for router-replay (forced routing) support in MaxTextTrainingEngine.

Lives under tests/post_training/ (not tests/unit/) because it imports
maxtext.training_engine.maxtext_engine, which pulls in tunix -- a dependency
only installed for post-training test environments. See
tests/unit/router_replay_test.py for the tunix-independent router-replay
coverage (moe.py unit tests, scan-support helpers, trainer integration
tests).
"""

import os
import sys
import unittest
from unittest import mock

from flax import nnx
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.configs import pyconfig
from maxtext.models import models
from maxtext.training_engine import maxtext_engine
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path
import pytest

# Without this the file is deselected by every CI job: tests/conftest.py
# auto-marks it cpu_only, and the cpu/tpu post-training jobs additionally
# filter on post_training while the unit jobs --ignore tests/post_training.
pytestmark = [pytest.mark.post_training]


def _dict_batch(token_ids: jnp.ndarray, forced_routed_experts: jnp.ndarray) -> dict[str, jnp.ndarray]:
  """Builds a `train.loss_fn` dict batch carrying `forced_routed_experts`."""
  seq_len = token_ids.shape[-1]
  ones = jnp.ones_like(token_ids)
  return {
      "inputs": token_ids,
      "inputs_position": jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), token_ids.shape),
      "inputs_segmentation": ones,
      "targets": jnp.roll(token_ids, -1, axis=-1),
      "targets_segmentation": ones.at[:, -1].set(0),
      "forced_routed_experts": forced_routed_experts,
  }


def _init_test_cfg(extra_args=(), **kwargs):
  """pyconfig.initialize with this file's common test defaults folded in."""
  kwargs.setdefault("enable_checkpointing", False)
  kwargs.setdefault("log_config", False)
  kwargs.setdefault("skip_jax_distributed_system", True)
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path(), *extra_args],
      **kwargs,
  )


def _tiny_qwen35_kwargs(seq_len, batch_size, num_experts, top_k, **overrides):
  """Base kwargs for a CPU-friendly, shrunk-down Qwen3.5 MoE config."""
  kwargs = {
      "override_model_config": True,
      "model_name": "qwen3.5-35b-a3b",
      "num_experts": num_experts,
      "num_experts_per_tok": top_k,
      "base_emb_dim": 256,
      "base_num_query_heads": 2,
      "base_num_kv_heads": 2,
      "head_dim": 256,
      "partial_rotary_factor": 0.25,
      "base_mlp_dim": 256,
      "base_moe_mlp_dim": 256,
      "vocab_size": 1000,
      "max_target_length": seq_len,
      "max_prefill_predict_length": seq_len,
      "per_device_batch_size": float(batch_size),
      "weight_dtype": "bfloat16",
      "inhomogeneous_layer_cycle_interval": 1,
  }
  kwargs.update(overrides)
  return kwargs


def _router_replay_cfg(**overrides):
  """Minimal config for a single-layer Qwen3.5 MoE router-replay check."""
  return _init_test_cfg(
      extra_args=["attention=dot_product"],
      **_tiny_qwen35_kwargs(
          8,
          1,
          4,
          2,
          run_name="test_router_replay_engine",
          base_num_decoder_layers=1,
          num_decoder_layers=1,
          scan_layers=False,
          **overrides,
      ),
  )


class RouterReplayEngineTest(unittest.TestCase):
  """Verifies that MaxTextTrainingEngine threads `forced_routed_experts` from a

  dict batch through its built-in `train.loss_fn` path into the model's MoE
  layers.
  """

  def setUp(self):
    super().setUp()
    os.environ["NEW_MODEL_DESIGN"] = "1"
    os.environ["SKIP_JAX_PRECOMPILE"] = "1"

  def _build_engine(self, cfg, mesh):
    """Builds a MaxTextTrainingEngine around a real (unmocked) tiny Qwen3.5

    model, only mocking the checkpoint-loading step of from_pretrained -- the
    routing/model math itself is entirely real.
    """
    real_model = models.Transformer(config=cfg, mesh=mesh, quant=None, model_mode="train", rngs=nnx.Rngs(42))
    with mock.patch.object(
        model_creation_utils,
        "from_pretrained",
        return_value=real_model,
    ):
      engine = maxtext_engine.MaxTextTrainingEngine(cfg, mesh=mesh)
    return engine

  def test_engine_accepts_router_replay_payload_and_loss_is_finite(self):
    """Runs `compile()` + `fwd_bwd()` with `forced_routed_experts` (including `-1` pad slots) and checks finite loss."""
    seq_len, batch_size, top_k = 16, 2, 2

    cfg = _init_test_cfg(
        extra_args=["attention=dot_product"],
        **_tiny_qwen35_kwargs(
            seq_len,
            batch_size,
            num_experts=4,
            top_k=top_k,
            run_name="router_replay_engine_test",
            base_num_decoder_layers=1,
            num_decoder_layers=1,
            scan_layers=False,
        ),
    )
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    engine = self._build_engine(cfg, mesh)

    tokens = jnp.array([10, 20, 30, 40] * 4, dtype=jnp.int32)[:seq_len]
    token_ids = jnp.tile(jnp.expand_dims(tokens, axis=0), (batch_size, 1))

    # Synthetic router-replay decisions: [batch, seq_len, top_k], with the last
    # two tokens of every sequence padded (-1) to exercise the same
    # padding-mask/scatter-safety/NaN-guard code paths as
    # tests/unit/router_replay_test.py::TrainerRouterReplayTest.
    forced_routed_experts = jnp.zeros((batch_size, seq_len, top_k), dtype=jnp.int32)
    forced_routed_experts = forced_routed_experts.at[:, :, 0].set(1)
    forced_routed_experts = forced_routed_experts.at[:, :, 1].set(3)
    forced_routed_experts = forced_routed_experts.at[:, -2:, :].set(-1)

    batch = _dict_batch(token_ids, forced_routed_experts)
    engine.compile(batch)
    engine.fwd_bwd(batch)

    self.assertEqual(len(engine._cached_losses), 1)  # pylint: disable=protected-access
    loss = engine._cached_losses[-1]  # pylint: disable=protected-access
    self.assertIsNotNone(loss)
    if hasattr(loss, "compute"):
      loss = loss.compute()
    self.assertFalse(
        jnp.isnan(loss),
        "Loss must not be NaN when replaying router expert decisions",
    )

  def test_different_replays_give_different_losses_through_the_engine(self):
    """Pins that `forced_routed_experts` actually reaches MoE routing rather than being dropped."""
    seq_len, batch_size, top_k = 8, 1, 2
    cfg = _router_replay_cfg()
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    engine = self._build_engine(cfg, mesh)

    token_ids = jnp.tile(jnp.arange(seq_len, dtype=jnp.int32)[None, :] % 40 + 10, (batch_size, 1))

    def loss_for(first, second):
      forced = jnp.zeros((batch_size, seq_len, top_k), dtype=jnp.int32)
      forced = forced.at[:, :, 0].set(first).at[:, :, 1].set(second)
      batch = _dict_batch(token_ids, forced)
      engine.compile(batch)
      engine.fwd_bwd(batch)
      loss = engine._cached_losses[-1]  # pylint: disable=protected-access
      return float(loss.compute() if hasattr(loss, "compute") else loss)

    self.assertNotAlmostEqual(
        loss_for(0, 1),
        loss_for(2, 3),
        places=4,
        msg="two different replays gave the same loss through the engine",
    )


if __name__ == "__main__":
  unittest.main()
