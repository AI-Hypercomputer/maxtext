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

"""DeepSeek-V4 train-mode rematerialization: same numerics, one forward recompute, policy honored."""

import functools
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from flax.linen import partitioning as nn_partitioning

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path

pytestmark = pytest.mark.cpu_only

_V4_SMALL = {
    "model_name": "deepseek4-tiny",
    "override_model_config": True,
    # Two unscanned prefix layers (sliding-window + CSA) plus one scanned block of two layers (HCA + CSA).
    "first_num_hash_layers": 2,
    "base_num_decoder_layers": 4,
    "compress_ratios": [0, 4, 128, 4],
    "mhc_expansion_rate": 2,
    "sinkhorn_iterations": 2,
    "base_emb_dim": 32,
    "base_mlp_dim": 32,
    "base_moe_mlp_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "vocab_size": 32,
    "max_target_length": 16,
    "per_device_batch_size": 1,
    "scan_layers": True,
    "attention": "dot_product",
    "sparse_matmul": False,
    "megablox": False,
    "dtype": "float32",
    "weight_dtype": "float32",
    "matmul_precision": "highest",
    "enable_checkpointing": False,
    "enable_dropout": False,
    # The CSA indexer loss is created as a new variable during the layer call.
    "indexer_sparse_training": True,
    "indexer_loss_scaling_factor": 1.0,
    "indexer_topk": 2,
}


def _single_device_mesh(cfg):
  """Builds a 1-device mesh so single-chip remat parity avoids 4-device CPU SPMD overhead."""
  return jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape((1,) * len(cfg.mesh_axes)), cfg.mesh_axes)


@functools.lru_cache(maxsize=None)
def _initial_state(dropout=False):
  """Initializes concrete model weights once per dropout setting (shared across remat policies)."""
  overrides = {**_V4_SMALL, "enable_dropout": True, "dropout_rate": 0.3} if dropout else _V4_SMALL
  cfg = pyconfig.initialize([sys.argv[0], get_test_config_path()], remat_policy="full", **overrides)
  mesh = _single_device_mesh(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), mesh:
    model = nnx.jit(
        lambda: model_creation_utils.create_model(
            cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1)
        )
    )()
  _, state = nnx.split(model)
  return state


@functools.lru_cache(maxsize=None)
def _lowered_step(remat_policy, dropout=False):
  """Lowers one train-mode loss/grad step. Returns (cfg, mesh, lowered step, model state)."""
  overrides = {**_V4_SMALL, "enable_dropout": True, "dropout_rate": 0.3} if dropout else _V4_SMALL
  cfg = pyconfig.initialize([sys.argv[0], get_test_config_path()], remat_policy=remat_policy, **overrides)
  mesh = _single_device_mesh(cfg)
  state = _initial_state(dropout)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), mesh:
    abs_model = nnx.eval_shape(
        lambda: model_creation_utils.create_model(
            cfg, mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1)
        )
    )
  graphdef, _ = nnx.split(abs_model)
  batch, seq = 1, cfg.max_target_length
  ids = jax.random.randint(jax.random.PRNGKey(1), (batch, seq), 1, cfg.vocab_size)
  positions = jnp.tile(jnp.arange(seq)[None], (batch, 1))
  segment_ids = jnp.ones((batch, seq), jnp.int32)

  def loss_fn(m):
    logits = m(ids, positions, decoder_segment_ids=segment_ids, enable_dropout=dropout, model_mode=MODEL_MODE_TRAIN)
    logits = logits[0] if isinstance(logits, tuple) else logits
    ce = jnp.mean(jax.nn.logsumexp(logits, axis=-1) - jnp.take_along_axis(logits, ids[..., None], axis=-1)[..., 0])
    # Sown aux losses (MoE load balance, indexer) must survive the remat scan barrier.
    return ce, nnx.state(m, nnx.Intermediate)

  def step(state_in):
    m = nnx.merge(graphdef, state_in)
    (loss, inter), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
    return loss, inter, nnx.state(grads, nnx.Param), nnx.state(m, nnx.RngState)

  with nn_partitioning.axis_rules(cfg.logical_axis_rules), mesh:
    lowered = jax.jit(step).lower(state)
  return cfg, mesh, lowered, state


def _cost_flops(cost):
  return float((cost[0] if isinstance(cost, (list, tuple)) else cost)["flops"])


@functools.lru_cache(maxsize=None)
def _train_step(remat_policy, dropout=False):
  """Compiles and runs one train-mode loss/grad step.

  Returns (loss, intermediates, grads, RNG state after the step, compiled FLOPs).
  """
  cfg, mesh, lowered, state = _lowered_step(remat_policy, dropout)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), mesh:
    compiled = lowered.compile()
    loss, inter, grads, rng_state = compiled(state)
  return (
      float(loss),
      [np.asarray(x) for x in jax.tree.leaves(inter)],
      [np.asarray(g) for g in jax.tree.leaves(grads)],
      [np.asarray(x) for x in jax.tree.leaves(rng_state) if jnp.issubdtype(x.dtype, jnp.integer)],
      _cost_flops(compiled.cost_analysis()),
  )


# Keep the class on one xdist worker: the lowered and compiled programs are cached and shared across tests.
@pytest.mark.xdist_group("DeepSeekV4RematTest")
class DeepSeekV4RematTest(unittest.TestCase):

  @classmethod
  def tearDownClass(cls):
    _train_step.cache_clear()
    _lowered_step.cache_clear()
    _initial_state.cache_clear()
    super().tearDownClass()

  # Slow (two extra compiled programs). On every PR, test_remat_advances_dropout_rngs checks the same loss, sown aux
  # losses and gradients (with dropout on) plus the RNG counters.
  @pytest.mark.scheduled_only
  def test_remat_preserves_loss_aux_and_grads(self):
    """remat_policy=full and none give the same loss, sown aux losses and gradients."""
    loss_full, inter_full, grads_full, _, _ = _train_step("full")
    loss_none, inter_none, grads_none, _, _ = _train_step("none")
    np.testing.assert_allclose(loss_full, loss_none, rtol=1e-6)
    self.assertGreater(len(inter_none), 0)
    self.assertEqual(len(inter_full), len(inter_none))
    for a, b in zip(inter_full, inter_none):
      np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
    self.assertEqual(len(grads_full), len(grads_none))
    for g_full, g_none in zip(grads_full, grads_none):
      np.testing.assert_allclose(g_full, g_none, rtol=1e-5, atol=1e-6)

  def test_remat_advances_dropout_rngs(self):
    """With dropout on, remat matches no remat in loss, aux, grads, RNG counters, and recomputes forward once."""
    loss_full, inter_full, grads_full, rngs_full, flops_full = _train_step("full", dropout=True)
    loss_none, inter_none, grads_none, rngs_none, flops_none = _train_step("none", dropout=True)
    np.testing.assert_allclose(loss_full, loss_none, rtol=1e-6)
    self.assertGreater(len(inter_none), 0)
    self.assertEqual(len(inter_full), len(inter_none))
    for a, b in zip(inter_full, inter_none):
      np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
    self.assertEqual(len(grads_full), len(grads_none))
    for g_full, g_none in zip(grads_full, grads_none):
      np.testing.assert_allclose(g_full, g_none, rtol=1e-5, atol=1e-6)
    # Dropout consumed keys, so the next step must not reuse the same masks.
    self.assertGreater(sum(int(c.sum()) for c in rngs_none), 0)
    self.assertEqual(len(rngs_full), len(rngs_none))
    for c_full, c_none in zip(rngs_full, rngs_none):
      np.testing.assert_array_equal(c_full, c_none)
    # Compiled FLOPs, so the check also fails if XLA CSEs the recompute away (remat silently a no-op).
    # Checked here on the same compiled pair so shard-level splitting cannot recompile both programs twice.
    # Forward ~ 1/3 of a train step, so one recompute adds at most ~1/3 and two add ~2/3.
    ratio = flops_full / flops_none
    self.assertGreater(ratio, 1.05, f"full={flops_full} none={flops_none}")
    self.assertLess(ratio, 1.45, f"full={flops_full} none={flops_none}")

  def test_remat_policy_is_honored(self):
    """A policy that saves named dots recomputes less than full remat."""
    # Lowered (pre-XLA) FLOPs: which residuals the policy saves is decided before XLA, so no compile is needed.
    flops_minimal = _cost_flops(_lowered_step("minimal", dropout=True)[2].cost_analysis())
    flops_full = _cost_flops(_lowered_step("full", dropout=True)[2].cost_analysis())
    self.assertLess(flops_minimal, flops_full)


if __name__ == "__main__":
  unittest.main()
