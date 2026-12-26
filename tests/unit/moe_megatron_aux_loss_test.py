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

"""Tests for the Megatron-LM MoE aux loss and expert-bias update of RoutedMoE.

Sigmoid and Sqrt(Softplus) (DeepSeek-V4) routers use Megatron-LM's seq_aux_loss,
computed once per full sequence,
and the loss-free-balancing bias update is one sign() over the full batch. Also
covers the moe_log_max_load_ratio debug metric. The reference functions below
are line-by-line ports of Megatron-LM (TopKRouter._apply_seq_aux_loss,
compute_routing_scores_for_aux_loss, switch_load_balancing_loss_func and
get_updated_expert_bias) for a single rank without padding.
"""

import functools
from types import SimpleNamespace
import unittest

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.trainers.pre_train import train
from maxtext.utils import maxtext_utils
from maxtext.utils.gradient_accumulation import gradient_accumulation_loss_and_grad
from tests.utils.test_helpers import get_test_config_path
from tests.utils import linen_wrappers


def reference_megatron_seq_aux_loss(logits, topk, coeff):
  """Megatron-LM seq_aux_loss for the sigmoid router; logits are (batch, seq, experts)."""
  bsz, seq_length, num_experts = logits.shape
  # Megatron tokens are laid out [seq, batch] before being flattened.
  logits = jnp.transpose(logits, (1, 0, 2)).reshape(seq_length * bsz, num_experts)
  # compute_routing_scores_for_aux_loss(score_function="sigmoid").
  scores = jax.nn.sigmoid(logits.astype(jnp.float32))
  scores = scores / (jnp.sum(scores, axis=-1, keepdims=True) + 1e-20)
  _, top_indices = jax.lax.top_k(scores, topk)
  routing_map = jnp.zeros(scores.shape, jnp.int32).at[jnp.arange(scores.shape[0])[:, None], top_indices].set(1)
  # _apply_seq_aux_loss: fold the batch into the expert dimension.
  scores = scores.reshape(seq_length, -1)
  routing_map = routing_map.reshape(seq_length, -1)
  tokens_per_expert = jnp.sum(routing_map, axis=0)
  total_num_tokens = seq_length
  # switch_load_balancing_loss_func(...) / bsz.
  aggregated_probs_per_expert = jnp.sum(scores, axis=0)
  aux_loss = jnp.sum(aggregated_probs_per_expert * tokens_per_expert) * (
      num_experts * coeff / (topk * total_num_tokens * total_num_tokens)
  )
  return aux_loss / bsz


def reference_updated_expert_bias(tokens_per_expert, expert_bias, rate):
  """Megatron-LM get_updated_expert_bias with tokens_per_expert already all-reduced."""
  average_tokens = jnp.sum(tokens_per_expert, axis=-1, keepdims=True) / tokens_per_expert.shape[-1]
  return expert_bias + jnp.sign(average_tokens - tokens_per_expert) * rate


class _RouterStub:
  """The RoutedMoE attributes the aux-loss methods read."""

  load_balance_loss = moe.RoutedMoE.load_balance_loss
  megatron_seq_aux_loss = moe.RoutedMoE.megatron_seq_aux_loss

  def __init__(self, num_experts, num_experts_per_tok, load_balance_loss_weight):
    self.num_experts = num_experts
    self.num_experts_per_tok = num_experts_per_tok
    self.config = SimpleNamespace(load_balance_loss_weight=load_balance_loss_weight)


class MegatronSeqAuxLossTest(unittest.TestCase):
  """Pure-function checks against the Megatron-LM formulas."""

  def test_loss_matches_megatron_value_and_grad(self):
    bsz, seq_length, num_experts, topk, coeff = 3, 32, 16, 4, 0.01
    logits = jax.random.normal(jax.random.PRNGKey(0), (bsz, seq_length, num_experts), jnp.float32) * 2.0
    router = _RouterStub(num_experts, topk, coeff)

    def maxtext_loss(x):
      # pre_bias_logits of the sigmoid router are the sigmoid scores before the expert bias.
      return router.megatron_seq_aux_loss(jax.nn.sigmoid(x))

    def reference_loss(x):
      return reference_megatron_seq_aux_loss(x, topk, coeff)

    np.testing.assert_allclose(maxtext_loss(logits), reference_loss(logits), rtol=1e-6)
    np.testing.assert_allclose(jax.grad(maxtext_loss)(logits), jax.grad(reference_loss)(logits), rtol=1e-5, atol=1e-10)

  def test_inputs_ignore_bias_and_normalize(self):
    scores = jnp.array([[[0.9, 0.1, 0.5, 0.7]]], jnp.bfloat16)
    probs, top_k = moe.megatron_aux_loss_inputs(scores, 2)
    self.assertEqual(probs.dtype, jnp.float32)
    np.testing.assert_allclose(jnp.sum(probs, axis=-1), 1.0, rtol=1e-6)
    np.testing.assert_array_equal(jnp.sort(top_k, axis=-1), [[[0, 3]]])

  def test_chunked_loss_differs_from_full_sequence(self):
    """Averaging the loss of two sequence halves is not the per-sequence loss."""
    num_experts, topk, coeff = 4, 1, 0.01
    half = 8
    # Every sequence prefers expert 0 in its first half and expert 1 in its second half.
    first = jnp.tile(jnp.array([4.0, -4.0, -4.0, -4.0]), (2, half, 1))
    second = jnp.tile(jnp.array([-4.0, 4.0, -4.0, -4.0]), (2, half, 1))
    logits = jnp.concatenate([first, second], axis=1)
    router = _RouterStub(num_experts, topk, coeff)
    full = router.megatron_seq_aux_loss(jax.nn.sigmoid(logits))
    chunked = 0.5 * (
        router.megatron_seq_aux_loss(jax.nn.sigmoid(logits[:, :half]))
        + router.megatron_seq_aux_loss(jax.nn.sigmoid(logits[:, half:]))
    )
    np.testing.assert_allclose(full, reference_megatron_seq_aux_loss(logits, topk, coeff), rtol=1e-6)
    # Per half the routing is fully collapsed (loss ~ E * coeff); over the sequence it is split in two.
    self.assertGreater(float(chunked), 1.8 * float(full))

  def test_uses_megatron_seq_aux_loss(self):
    def config(routed_score_func, te_moe_block=False, moe_use_megatron_seq_aux_loss=True):
      return SimpleNamespace(
          routed_score_func=routed_score_func,
          te_moe_block=te_moe_block,
          moe_use_megatron_seq_aux_loss=moe_use_megatron_seq_aux_loss,
      )

    self.assertTrue(moe.uses_megatron_seq_aux_loss(config("sigmoid")))
    self.assertTrue(moe.uses_megatron_seq_aux_loss(config("sqrtsoftplus")))
    self.assertFalse(moe.uses_megatron_seq_aux_loss(config("sigmoid", moe_use_megatron_seq_aux_loss=False)))
    # Missing attribute on a stub config defaults to False.
    self.assertFalse(moe.uses_megatron_seq_aux_loss(SimpleNamespace(routed_score_func="sigmoid")))
    for score_func in ("softmax", ""):
      self.assertFalse(moe.uses_megatron_seq_aux_loss(config(score_func)), score_func)
    # TransformerEngine's MoEBlock computes its own aux loss.
    self.assertFalse(moe.uses_megatron_seq_aux_loss(config("sigmoid", te_moe_block=True)))
    # Base config defaults to moe_use_megatron_seq_aux_loss=False unless enabled.
    default_cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="predicate_deepseek3_default",
        enable_checkpointing=False,
        model_name="deepseek3-tiny",
    )
    self.assertFalse(default_cfg.moe_use_megatron_seq_aux_loss)
    self.assertFalse(moe.uses_megatron_seq_aux_loss(default_cfg))
    self.assertTrue(moe.uses_megatron_seq_aux_loss(_tiny_deepseek_config("predicate_deepseek3")))
    self.assertFalse(
        moe.uses_megatron_seq_aux_loss(
            _tiny_deepseek_config("predicate_deepseek3_off", moe_use_megatron_seq_aux_loss=False)
        )
    )


class ExpertBiasUpdateTest(unittest.TestCase):
  """Loss-free-balancing bias update helpers."""

  rate = 1e-3

  def test_calculate_load_balance_updates_unchanged(self):
    top_k = jax.random.randint(jax.random.PRNGKey(1), (4, 16, 2), 0, 8)
    counts = jnp.bincount(top_k.ravel(), length=8)
    expected = jnp.sign(jnp.sum(counts) / 8 - counts) * self.rate
    np.testing.assert_array_equal(moe.calculate_load_balance_updates(top_k, 8, self.rate), expected)
    np.testing.assert_array_equal(moe.calculate_expert_counts(top_k, 8), counts)

  def test_padding_is_not_counted(self):
    np.testing.assert_array_equal(moe.calculate_expert_counts(jnp.array([[0, -1], [2, -1]]), 3), [1, 0, 1])

  def test_full_batch_update_matches_megatron(self):
    """One sign of the summed chunk counts is Megatron's update; the mean of per-chunk signs is not."""
    chunk1 = jnp.array([0, 0, 0, 0, 2, 3])  # counts [4, 0, 1, 1]
    chunk2 = jnp.array([0, 1, 1, 1, 2, 3])  # counts [1, 3, 1, 1]
    num_experts = 4
    counts = moe.calculate_expert_counts(chunk1, num_experts) + moe.calculate_expert_counts(chunk2, num_experts)
    full_batch = moe.load_balance_updates_from_counts(counts, num_experts, self.rate)
    reference = reference_updated_expert_bias(counts, jnp.zeros(num_experts), self.rate)
    np.testing.assert_array_equal(full_batch, reference)
    np.testing.assert_allclose(full_batch, [-self.rate, 0.0, self.rate, self.rate])
    per_chunk_mean = 0.5 * (
        moe.calculate_load_balance_updates(chunk1, num_experts, self.rate)
        + moe.calculate_load_balance_updates(chunk2, num_experts, self.rate)
    )
    np.testing.assert_allclose(per_chunk_mean, [0.0, 0.0, self.rate, self.rate])


def _tiny_deepseek_config(run_name, **overrides):
  """Returns a tiny float32 DeepSeek-V3 config on CPU; `overrides` replace the defaults below."""
  kwargs = {
      "run_name": run_name,
      "enable_checkpointing": False,
      "model_name": "deepseek3-tiny",
      "override_model_config": True,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "float32_gate_logits": True,
      # megablox runs its Pallas kernels in interpret mode off-TPU.
      "megablox": True,
      "sparse_matmul": True,
      "per_device_batch_size": 2,
      "max_target_length": 16,
      "load_balance_loss_weight": 0.01,
      "moe_use_megatron_seq_aux_loss": True,
      "routed_bias_update_rate": 1e-3,
  }
  kwargs.update(overrides)
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


# Ring-of-experts ragged path, needed by moe_log_max_load_ratio.
_RAGGED_ROE = {
    "ici_expert_parallelism": 2,
    "use_ring_of_experts": True,
    "use_ragged_sort": True,
    "ragged_gather_fallback": True,
    "ragged_gather_reduce_fallback": True,
}


class MaxLoadRatioTest(unittest.TestCase):
  """The moe_log_max_load_ratio debug metric."""

  def test_max_expert_shard_load_ratio(self):
    group_sizes = jnp.array([3, 1, 0, 0, 2, 2, 4, 4], jnp.int32)  # shard loads [4, 0, 4, 8]
    ratio = moe.max_expert_shard_load_ratio(group_sizes, num_expert_shards=4, balanced_load=4)
    self.assertEqual(ratio.dtype, jnp.float32)
    self.assertAlmostEqual(float(ratio), 2.0)
    # Float balanced_load when bsz_times_seq_len < num_expert_parallelism (2 / 4 * 2 = 1.0, not 2 // 4 * 2 = 0).
    small_batch_groups = jnp.array([2, 0, 1, 0, 1, 0, 0, 0], jnp.int32)  # shard loads [2, 1, 1, 0]
    small_ratio = moe.max_expert_shard_load_ratio(small_batch_groups, num_expert_shards=4, balanced_load=(2 / 4) * 2)
    self.assertAlmostEqual(float(small_ratio), 2.0)

  def test_max_load_ratio_validation(self):
    cfg_a2a = _tiny_deepseek_config("ratio_a2a", moe_log_max_load_ratio=True)
    self.assertTrue(cfg_a2a.moe_log_max_load_ratio)
    cfg = _tiny_deepseek_config("ratio_roe", moe_log_max_load_ratio=True, **_RAGGED_ROE)
    self.assertTrue(cfg.moe_log_max_load_ratio)
    with self.assertRaisesRegex(ValueError, "use_ragged_sort=True"):
      _tiny_deepseek_config(
          "ratio_roe_no_rs",
          moe_log_max_load_ratio=True,
          ici_expert_parallelism=2,
          use_ring_of_experts=True,
          use_ragged_sort=False,
      )
    with self.assertRaisesRegex(ValueError, "sparse_matmul=True"):
      _tiny_deepseek_config("ratio_no_sparse", moe_log_max_load_ratio=True, sparse_matmul=False)
    with self.assertRaisesRegex(ValueError, "sparse_matmul=True and te_moe_block=False"):
      _tiny_deepseek_config(
          "ratio_te_moe",
          moe_log_max_load_ratio=True,
          prefuse_moe_weights=True,
          te_moe_block=True,
          te_gmm_quantization="te_no_quant",
      )

  def test_a2a_ep1_max_load_ratio_is_one(self):
    cfg = _tiny_deepseek_config(
        "ratio_a2a_ep1",
        megablox=False,
        use_ring_of_experts=False,
        ici_expert_parallelism=1,
        moe_log_max_load_ratio=True,
    )
    (_, _, _, mutated), _, _, _ = _run_routed_moe(cfg, forward_only=True)
    ratios = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_max_load_ratio")
    self.assertTrue(ratios, "Expected a moe_max_load_ratio intermediate to be sown.")
    self.assertAlmostEqual(float(jnp.max(jnp.concatenate(ratios))), 1.0)

  def test_a2a_replicated_batch_max_load_ratio_is_none(self):
    if jax.device_count() < 2 or jax.device_count() % 2:
      self.skipTest("Needs an even number (>= 2) of devices for expert parallelism 2.")
    cfg = _tiny_deepseek_config(
        "ratio_a2a_repl_batch",
        megablox=False,
        use_ring_of_experts=False,
        ici_expert_parallelism=2,
        moe_log_max_load_ratio=True,
        max_target_length=4,
        base_emb_dim=16,
        base_mlp_dim=16,
        base_moe_mlp_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        base_num_decoder_layers=4,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = linen_wrappers.to_linen(
        moe.RoutedMoE,
        name="MoeBlock",
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        dtype=cfg.dtype,
    )
    rng_model, rng_inputs = jax.random.split(jax.random.PRNGKey(13))
    inputs = jax.random.normal(rng_inputs, (1, cfg.max_target_length, cfg.base_emb_dim))
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      params = jax.eval_shape(
          lambda: linen_wrappers.init_variables(model, {"params": rng_model, "dropout": rng_model})["params"]
      )
      # Trace with eval_shape: XLA:CPU does not implement ragged-all-to-all in combine, while whether
      # moe_max_load_ratio is None (unsown) is decided statically during tracing.
      _, mutated = jax.eval_shape(lambda p, x: model.apply({"params": p}, x, mutable=["intermediates"]), params, inputs)
    self.assertEqual(maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_max_load_ratio"), [])


def _run_routed_moe(cfg, params=None, forward_only=False):
  """Runs RoutedMoE forward (and backward unless `forward_only`) on fixed random inputs.

  Args:
    cfg: The config to build the RoutedMoE block and its mesh from.
    params: Optional parameters; freshly initialized when None.
    forward_only: Skip the backward pass (grads is None). Callers that only read forward outputs use this, since on
      CPU the backward pass doubles the cost of the (interpreted) megablox kernels.

  Returns:
    ((output, lb_loss, bias_updates, intermediates), grads, params, inputs).
  """
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  model = linen_wrappers.to_linen(
      moe.RoutedMoE,
      name="MoeBlock",
      config=cfg,
      num_experts=cfg.num_experts,
      num_experts_per_tok=cfg.num_experts_per_tok,
      mesh=mesh,
      kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", "mlp"),
      intermediate_dim=cfg.moe_mlp_dim,
      dtype=cfg.dtype,
  )
  rng_model, rng_inputs = jax.random.split(jax.random.PRNGKey(7))
  inputs = jax.random.normal(
      rng_inputs, (cfg.per_device_batch_size * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim)
  )
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    if params is None:
      params = linen_wrappers.init_variables(model, {"params": rng_model, "dropout": rng_model})["params"]

    def loss_fn(params):
      (out, lb_loss, bias_updates), mutated = model.apply({"params": params}, inputs, mutable=["intermediates"])
      return jnp.mean(out**2) + lb_loss, (out, lb_loss, bias_updates, mutated)

    if forward_only:
      (_, aux), grads = jax.jit(loss_fn)(params), None
    else:
      (_, aux), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
  return aux, grads, params, inputs


def _reference_loss(cfg, params, inputs):
  """Megatron-LM seq_aux_loss of the gate logits (the routed bias is zero-initialized)."""
  gate_kernel = params["gate"]["kernel"].value
  logits = jnp.einsum("bse,ex->bsx", inputs, gate_kernel, precision=jax.lax.Precision.HIGHEST)
  return reference_megatron_seq_aux_loss(logits, cfg.num_experts_per_tok, cfg.load_balance_loss_weight)


class RoutedMoeLossTest(unittest.TestCase):
  """Runs RoutedMoE end to end on the dropless sparse and dense paths."""

  def test_sparse_and_dense_losses_match_megatron_reference(self):
    sparse_cfg = _tiny_deepseek_config("loss_sparse")
    (_, lb_sparse, _, _), _, params, inputs = _run_routed_moe(sparse_cfg, forward_only=True)
    (_, lb_dense, _, _), _, _, _ = _run_routed_moe(
        _tiny_deepseek_config("loss_dense", sparse_matmul=False), params, forward_only=True
    )
    reference = _reference_loss(sparse_cfg, params, inputs)
    np.testing.assert_allclose(lb_sparse, reference, rtol=1e-5)
    np.testing.assert_allclose(lb_dense, lb_sparse, rtol=1e-6)

  def test_softmax_router_keeps_switch_loss(self):
    """Non-sigmoid routers are unchanged: the Switch-style loss of the dispatch top-k.

    The loss branch depends only on uses_megatron_seq_aux_loss, so this also covers a sigmoid router with
    moe_use_megatron_seq_aux_loss=False (that predicate case is checked in MegatronSeqAuxLossTest).
    """
    cfg = _tiny_deepseek_config("loss_softmax", routed_score_func="softmax")
    (_, lb_loss, _, _), _, params, inputs = _run_routed_moe(cfg, forward_only=True)
    self.assertFalse(moe.uses_megatron_seq_aux_loss(cfg))
    self.assertFalse(np.allclose(lb_loss, _reference_loss(cfg, params, inputs), rtol=1e-3))


class _RoutedMoEDecoder(nnx.Module):
  """Minimal decoder wrapper around RoutedMoE that sows moe_lb_loss and moe_bias_updates for train.loss_fn."""

  def __init__(self, cfg, mesh, rngs):
    self.moe = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed_moe", None),
        intermediate_dim=cfg.moe_mlp_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        rngs=rngs,
    )

  def __call__(self, x):
    out, lb_loss, bias_updates = self.moe(x)
    if lb_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)
    if bias_updates is not None:
      self.sow(nnx.Intermediate, "moe_bias_updates", bias_updates)
    return out


class _TinyRoutedMoEModel(nnx.Module):
  """Minimal NNX model with a real RoutedMoE decoder compatible with train.loss_fn."""

  def __init__(self, cfg, mesh, rngs):
    self.mesh = mesh
    self.embed = nnx.Embed(cfg.vocab_size, cfg.base_emb_dim, dtype=jnp.float32, param_dtype=jnp.float32, rngs=rngs)
    self.decoder = _RoutedMoEDecoder(cfg, mesh, rngs=rngs)
    self.proj = nnx.Linear(cfg.base_emb_dim, cfg.vocab_size, dtype=jnp.float32, param_dtype=jnp.float32, rngs=rngs)

  def __call__(
      self,
      decoder_input_tokens,
      decoder_positions,
      decoder_segment_ids=None,
      encoder_images=None,
      encoder_image_masks=None,
      enable_dropout=False,
      decoder_target_tokens=None,
      decoder_target_mask=None,
  ):
    del decoder_positions, decoder_segment_ids, encoder_images, encoder_image_masks
    del enable_dropout, decoder_target_tokens, decoder_target_mask
    h = self.embed(decoder_input_tokens)
    h = self.decoder(h)
    return self.proj(h)


class RingOfExpertsIntegrationTest(unittest.TestCase):
  """Runs RoutedMoE on the ring-of-experts path with expert parallelism 2."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 2 or jax.device_count() % 2:
      self.skipTest("Needs an even number (>= 2) of devices for expert parallelism 2.")

  def _run(self, params=None, forward_only=False, **overrides):
    cfg = _tiny_deepseek_config(
        "roe_" + "_".join(f"{k}{v}" for k, v in sorted(overrides.items())),
        ici_expert_parallelism=2,
        use_ring_of_experts=True,
        **overrides,
    )
    return cfg, _run_routed_moe(cfg, params, forward_only=forward_only)

  def _check_loss_and_bias_update_are_chunk_invariant(self, out_tol=(1e-5, 1e-6), grad_tol=(1e-4, 1e-6), **overrides):
    """Runs the layer with 1 and 2 token chunks and checks outputs, loss, grads and bias update agree."""
    cfg, ((out1, lb1, bias1, _), grads1, params, inputs) = self._run(num_moe_token_chunks=1, **overrides)
    _, ((out2, lb2, bias2, _), grads2, _, _) = self._run(params, num_moe_token_chunks=2, **overrides)
    np.testing.assert_allclose(out2, out1, rtol=out_tol[0], atol=out_tol[1])
    np.testing.assert_allclose(lb2, lb1, rtol=1e-6)
    np.testing.assert_allclose(lb1, _reference_loss(cfg, params, inputs), rtol=1e-5)
    np.testing.assert_array_equal(bias2, bias1)
    for g2, g1 in zip(jax.tree_util.tree_leaves(grads2), jax.tree_util.tree_leaves(grads1)):
      np.testing.assert_allclose(g2, g1, rtol=grad_tol[0], atol=grad_tol[1])
    # Full-batch update: every entry is exactly -rate, 0 or +rate.
    np.testing.assert_array_equal(jnp.isin(jnp.abs(bias2), jnp.array([0.0, 1e-3], jnp.float32)), True)

  def test_loss_and_bias_update_are_chunk_invariant(self):
    """Chunking the MoE tokens must not change the output, loss, gradients or bias update."""
    self._check_loss_and_bias_update_are_chunk_invariant()

  def test_loss_and_bias_update_are_chunk_invariant_ragged_sort(self):
    """Same as above on the ring-of-experts ragged-sort path (ring_ragged_sort / ring_ragged_unsort)."""
    # The chunked ragged-sort output is bf16-rounded (~1e-3 relative) even in this float32 config, so outputs and
    # grads use bf16-level tolerances; the loss and bias update must still match exactly.
    self._check_loss_and_bias_update_are_chunk_invariant(
        out_tol=(1e-2, 1e-4),
        grad_tol=(1e-2, 1e-4),
        use_ragged_sort=True,
        ragged_gather_fallback=True,
        ragged_gather_reduce_fallback=True,
    )

  def test_gradient_accumulation_matches_single_step(self):
    """GA=2 matches GA=1 for total loss, logged moe_lb_loss, full-batch bias updates, and router gradients."""

    def make_cfg(ga_steps):
      return _tiny_deepseek_config(
          f"roe_ga{ga_steps}",
          vocab_size=64,
          grad_dtype="float32",
          per_device_batch_size=2 // ga_steps,
          gradient_accumulation_steps=ga_steps,
          ici_expert_parallelism=2,
          ici_fsdp_parallelism=jax.device_count() // 2,
          use_ring_of_experts=True,
          num_moe_token_chunks=2,
      )

    cfg1 = make_cfg(1)
    cfg2 = make_cfg(2)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg1), cfg1.mesh_axes)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg1.logical_axis_rules):
      model1 = _TinyRoutedMoEModel(cfg1, mesh, rngs=nnx.Rngs(params=0))
      model2 = _TinyRoutedMoEModel(cfg2, mesh, rngs=nnx.Rngs(params=0))
      nnx.update(model2, nnx.state(model1))

    gbs, seq = cfg1.global_batch_size_to_train_on, cfg1.max_target_length
    inputs = jax.random.randint(jax.random.PRNGKey(42), (gbs, seq), 1, cfg1.vocab_size)
    targets = jax.random.randint(jax.random.PRNGKey(43), (gbs, seq), 1, cfg1.vocab_size)
    pos = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (gbs, seq))
    seg = jnp.ones((gbs, seq), dtype=jnp.int32)
    data = {
        "inputs": inputs,
        "targets": targets,
        "inputs_position": pos,
        "targets_position": pos,
        "inputs_segmentation": seg,
        "targets_segmentation": seg,
    }
    graphdef1, params1, rest1 = nnx.split(model1, nnx.Param, ...)
    graphdef2, params2, rest2 = nnx.split(model2, nnx.Param, ...)
    pshardings = jax.tree.map(lambda v: NamedSharding(mesh, PartitionSpec()), params1)

    @jax.jit
    def run_ga1(p1, r1, batch):
      m1 = nnx.merge(graphdef1, p1, r1)
      return nnx.value_and_grad(train.loss_fn, argnums=0, has_aux=True)(m1, cfg1, dict(batch), None, None, is_train=True)

    @jax.jit
    def run_ga2(p2, r2, batch):
      m2 = nnx.merge(graphdef2, p2, r2)
      return gradient_accumulation_loss_and_grad(train.loss_fn, cfg2, m2, None, pshardings, dict(batch), None)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg1.logical_axis_rules):
      (loss1, aux1), grads1 = run_ga1(params1, rest1, data)
      loss2, aux2, grads2 = run_ga2(params2, rest2, data)

    np.testing.assert_allclose(loss2, loss1, rtol=1e-5)
    np.testing.assert_allclose(aux2["moe_lb_loss"], aux1["moe_lb_loss"], rtol=1e-5)
    bias1 = aux1["moe_bias_updates"][0]
    bias2 = aux2["moe_bias_updates"][0]
    np.testing.assert_array_equal(bias2, bias1)
    np.testing.assert_array_equal(jnp.isin(jnp.abs(bias2), jnp.array([0.0, 1e-3], jnp.float32)), True)
    for g2, g1 in zip(jax.tree_util.tree_leaves(grads2), jax.tree_util.tree_leaves(grads1)):
      np.testing.assert_allclose(g2, g1, rtol=1e-4, atol=1e-6)

  def test_load_ratio_predicts_overflow(self):
    ragged = {
        "num_moe_token_chunks": 2,
        "use_ragged_sort": True,
        "ragged_gather_fallback": True,
        "ragged_gather_reduce_fallback": True,
        "moe_log_max_load_ratio": True,
    }

    def ratio_and_overflow(ragged_buffer_factor, params=None):
      # Only sown forward intermediates are read, so skip the backward pass.
      _, ((_, _, _, mutated), _, params, _) = self._run(
          params, forward_only=True, ragged_buffer_factor=ragged_buffer_factor, **ragged
      )
      ratios = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_max_load_ratio")
      overflow = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_has_overflow")
      self.assertTrue(ratios, "Expected a moe_max_load_ratio intermediate to be sown.")
      return float(jnp.max(jnp.concatenate(ratios))), bool(jnp.any(jnp.concatenate(overflow))), params

    ratio, overflow, params = ratio_and_overflow(-1.0)  # dropless: no truncated buffer
    self.assertFalse(overflow)
    self.assertGreater(ratio, 1.0)
    # The routing does not depend on the buffer, so the ratio is the same and decides the overflow. The buffer factor
    # does not change parameter shapes and init is seeded identically, so reusing the first run's params is equivalent
    # to re-initializing.
    ratio_small, overflow_small, _ = ratio_and_overflow(0.97 * ratio, params)
    ratio_large, overflow_large, _ = ratio_and_overflow(1.03 * ratio, params)
    self.assertAlmostEqual(ratio_small, ratio, places=6)
    self.assertAlmostEqual(ratio_large, ratio, places=6)
    self.assertTrue(overflow_small)
    self.assertFalse(overflow_large)


def _sqrt_softplus(u):
  return np.sqrt(np.logaddexp(0.0, u))


def reference_sqrtsoftplus_seq_aux_loss(u, alpha, k):
  """Returns (loss, dloss/du) for router logits u of shape (batch, seq, experts), in float64."""
  u = np.asarray(u, np.float64)
  batch, seq, num_experts = u.shape
  s = _sqrt_softplus(u)
  topk = np.argsort(-s, axis=-1, kind="stable")[..., :k]
  counts = np.zeros((batch, num_experts))
  for b in range(batch):
    counts[b] = np.bincount(topk[b].ravel(), minlength=num_experts)
  f = num_experts / (k * seq) * counts
  s_sum = np.sum(s, axis=-1, keepdims=True)
  p = np.mean(s / s_sum, axis=1)
  loss = alpha * np.mean(np.sum(f * p, axis=-1))
  # f is an indicator count (zero gradient); the gradient flows through P only.
  f_b = f[:, None, :]
  dl_ds = alpha / (batch * seq) * (f_b / s_sum - np.sum(f_b * s, axis=-1, keepdims=True) / s_sum**2)
  # d sqrt(softplus(u)) / du = sigmoid(u) / (2 s).
  dl_du = dl_ds / (1.0 + np.exp(-u)) / (2.0 * s)
  return loss, dl_du


def _tiny_v4_config(run_name, **overrides):
  """Returns a float32 deepseek4-tiny config on CPU; `overrides` replace the defaults below."""
  kwargs = {
      "run_name": run_name,
      "enable_checkpointing": False,
      "model_name": "deepseek4-tiny",
      "attention": "dot_product",
      "override_model_config": True,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "float32_gate_logits": True,
      # The seq aux loss is a function of the gate logits only, so the expert GMM backend is irrelevant here. On CPU
      # megablox would run its Pallas kernels in interpret mode (very slow); sparse_matmul keeps the dropless
      # sparse path via jax.lax.ragged_dot instead.
      "megablox": False,
      "sparse_matmul": True,
      "per_device_batch_size": 2,
      "max_target_length": 16,
  }
  kwargs.update(overrides)
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


def _run_routed_moe_lb_loss(cfg):
  """Returns (lb_loss, d lb_loss / d gate kernel, gate kernel, inputs) of one routed (non-hash) MoE block."""
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  model = linen_wrappers.to_linen(
      moe.RoutedMoE,
      name="MoeBlock",
      config=cfg,
      num_experts=cfg.num_experts,
      num_experts_per_tok=cfg.num_experts_per_tok,
      mesh=mesh,
      kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", "mlp"),
      intermediate_dim=cfg.moe_mlp_dim,
      dtype=cfg.dtype,
  )
  rng_model, rng_inputs = jax.random.split(jax.random.PRNGKey(11))
  inputs = jax.random.normal(
      rng_inputs, (cfg.per_device_batch_size * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim)
  )
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    params = linen_wrappers.init_variables(model, {"params": rng_model, "dropout": rng_model})["params"]

    def loss_fn(params):
      (_, lb_loss, _), _ = model.apply({"params": params}, inputs, mutable=["intermediates"])
      return lb_loss

    lb_loss, grads = jax.jit(jax.value_and_grad(loss_fn))(params)
  gate_kernel = np.asarray(params["gate"]["kernel"].value, np.float64)
  gate_grad = np.asarray(grads["gate"]["kernel"].value, np.float64)
  return float(lb_loss), gate_grad, gate_kernel, np.asarray(inputs, np.float64)


@functools.lru_cache(maxsize=None)
def _sqrtsoftplus_fixture():
  """MaxText seq aux loss/gradient for deepseek4-tiny and its float64 reference, computed once per process."""
  cfg = _tiny_v4_config("ds4_aux_spec")
  lb_loss, gate_grad, gate_kernel, inputs = _run_routed_moe_lb_loss(cfg)
  logits = np.einsum("bse,ex->bsx", inputs, gate_kernel)
  ref_loss, dl_du = reference_sqrtsoftplus_seq_aux_loss(logits, cfg.load_balance_loss_weight, cfg.num_experts_per_tok)
  return SimpleNamespace(
      cfg=cfg,
      lb_loss=lb_loss,
      gate_grad=gate_grad,
      logits=logits,
      ref_loss=ref_loss,
      ref_gate_grad=np.einsum("bse,bsx->ex", inputs, dl_du),
  )


# Keeps the class on one xdist worker so the cached fixture is computed once.
@pytest.mark.xdist_group("SqrtSoftplusSeqAuxLossTest")
class SqrtSoftplusSeqAuxLossTest(unittest.TestCase):
  """deepseek4-tiny RoutedMoE seq aux loss with Sqrt(Softplus) scores vs a float64 reference.

  DeepSeek-V4 keeps the DeepSeek-V3 sequence-wise balance loss (V3 Eqs 17-20) with
  Sqrt(Softplus) affinities s:
    L = alpha * sum_i f_i * P_i,
    f_i = N / (K * T) * #{t : s_{i,t} in Topk(s_{:,t}, K)} (unbiased scores),
    P_i = mean_t s_{i,t} / sum_j s_{j,t}.
  The reference is float64 numpy written from the paper, independent of MaxText.
  """

  def test_config_matches_spec(self):
    # Config-only check: build the config directly instead of paying for the model fixture.
    cfg = _tiny_v4_config("ds4_aux_spec")
    self.assertEqual(cfg.routed_score_func, "sqrtsoftplus")
    self.assertAlmostEqual(cfg.load_balance_loss_weight, 1e-4)
    self.assertTrue(moe.uses_megatron_seq_aux_loss(cfg))

  def test_loss_value_matches_spec(self):
    fx = _sqrtsoftplus_fixture()
    rel = abs(fx.lb_loss - fx.ref_loss) / abs(fx.ref_loss)
    self.assertLessEqual(rel, 1e-5, f"maxtext={fx.lb_loss!r} spec={fx.ref_loss!r}")

  def test_router_gradient_matches_spec(self):
    fx = _sqrtsoftplus_fixture()
    rel_l2 = np.linalg.norm(fx.gate_grad - fx.ref_gate_grad) / np.linalg.norm(fx.ref_gate_grad)
    cosine = np.sum(fx.gate_grad * fx.ref_gate_grad) / (np.linalg.norm(fx.gate_grad) * np.linalg.norm(fx.ref_gate_grad))
    self.assertLessEqual(rel_l2, 1e-4)
    self.assertGreaterEqual(cosine, 0.99999)

  def test_score_gradient_matches_spec(self):
    """Gradient w.r.t. the pre-bias router logits of the loss on Sqrt(Softplus) scores."""
    fx = _sqrtsoftplus_fixture()
    router = _RouterStub(fx.cfg.num_experts, fx.cfg.num_experts_per_tok, fx.cfg.load_balance_loss_weight)

    def loss(u):
      return router.megatron_seq_aux_loss(jnp.sqrt(jax.nn.softplus(u)))

    got = np.asarray(jax.grad(loss)(jnp.asarray(fx.logits, jnp.float32)), np.float64)
    _, want = reference_sqrtsoftplus_seq_aux_loss(fx.logits, fx.cfg.load_balance_loss_weight, fx.cfg.num_experts_per_tok)
    rel_l2 = np.linalg.norm(got - want) / np.linalg.norm(want)
    cosine = np.sum(got * want) / (np.linalg.norm(got) * np.linalg.norm(want))
    self.assertLessEqual(rel_l2, 1e-4)
    self.assertGreaterEqual(cosine, 0.99999)


if __name__ == "__main__":
  unittest.main()
