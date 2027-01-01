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
"""Unit tests for MLA Indexer index-based mask scatter and backward remat DCE."""

from __future__ import annotations

import os

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.extend import core as jax_extend_core
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import AttentionType
from maxtext.common.common_types import DEFAULT_MASK_VALUE
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import attention_mla
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import numpy as np
import pytest

_BASE_CONFIG = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
_EMB, _HEADS, _NOPE, _ROPE, _VDIM = 32, 2, 8, 8, 16
_Q_LORA, _KV_LORA = 16, 8
_IDX_HEADS, _IDX_DIM, _IDX_TOPK = 4, 16, 3


def _make_config(**overrides):
  """Builds a minimal CPU MLA config with sparse indexer enabled."""
  defaults = dict(  # pylint: disable=use-dict-literal
      run_name="test_indexer_mask_remat",
      enable_checkpointing=False,
      skip_jax_distributed_system=True,
      hardware="cpu",
      attention="dot_product",
      attention_type=AttentionType.MLA.value,
      use_indexer=True,
      indexer_n_heads=_IDX_HEADS,
      indexer_head_dim=_IDX_DIM,
      indexer_topk=_IDX_TOPK,
      indexer_loss_scaling_factor=0.0,
      indexer_sparse_training=False,
      indexer_mask_exact_topk=True,
      base_emb_dim=_EMB,
      base_num_query_heads=_HEADS,
      base_num_kv_heads=_HEADS,
      head_dim=_NOPE + _ROPE,
      q_lora_rank=_Q_LORA,
      kv_lora_rank=_KV_LORA,
      qk_nope_head_dim=_NOPE,
      qk_rope_head_dim=_ROPE,
      v_head_dim=_VDIM,
      per_device_batch_size=1.0,
      max_target_length=8,
      max_prefill_predict_length=4,
      dtype="float32",
      weight_dtype="float32",
      matmul_precision="highest",
      dropout_rate=0.0,
  )
  defaults.update(overrides)
  return pyconfig.initialize(["", _BASE_CONFIG], **defaults)


def _init_mla(cfg, mesh):
  """Creates an MLA layer under the given mesh and axis rules."""
  return attention_mla.MLA(
      config=cfg,
      num_query_heads=cfg.num_query_heads,
      num_kv_heads=cfg.num_kv_heads,
      head_dim=cfg.head_dim,
      max_target_length=cfg.max_target_length,
      mesh=mesh,
      attention_kernel="dot_product",
      attention_type=AttentionType.MLA,
      dtype=cfg.dtype,
      weight_dtype=cfg.weight_dtype,
      q_lora_rank=cfg.q_lora_rank,
      kv_lora_rank=cfg.kv_lora_rank,
      qk_nope_head_dim=cfg.qk_nope_head_dim,
      qk_rope_head_dim=cfg.qk_rope_head_dim,
      v_head_dim=cfg.v_head_dim,
      inputs_q_shape=(
          cfg.micro_batch_size_to_train_on,
          cfg.max_target_length,
          cfg.emb_dim,
      ),
      inputs_kv_shape=(
          cfg.micro_batch_size_to_train_on,
          cfg.max_target_length,
          cfg.emb_dim,
      ),
      model_mode=MODEL_MODE_TRAIN,
      rngs=nnx.Rngs(params=0, dropout=1),
  )


def _iter_subjaxprs(jaxpr):
  """Yields `jaxpr` and all nested sub-jaxprs (including `cond` branches)."""
  yield jaxpr
  for eqn in jaxpr.eqns:
    for sub in eqn.params.values():
      items = sub if isinstance(sub, (tuple, list)) else (sub,)
      for item in items:
        if isinstance(item, jax_extend_core.ClosedJaxpr):
          yield from _iter_subjaxprs(item.jaxpr)
        elif isinstance(item, jax_extend_core.Jaxpr):
          yield from _iter_subjaxprs(item)


def _count_primitive(jaxpr, prim_name: str) -> int:
  """Recursively counts equations matching `prim_name` inside `jaxpr`."""
  return sum(
      eqn.primitive.name == prim_name or eqn.params.get("name") == prim_name
      for sub in _iter_subjaxprs(jaxpr)
      for eqn in sub.eqns
  )


def _backward_jaxpr(fn, *primals):
  """Returns the traced VJP pullback jaxpr of scalar `fn` at `primals`."""
  captured = []

  def trace(*xs):
    _, vjp_fn = jax.vjp(fn, *xs)
    captured.append(jax.make_jaxpr(vjp_fn)(jnp.ones((), dtype=jnp.float32)))
    return ()

  jax.make_jaxpr(trace)(*primals)
  return captured[0]


def _reference_broadcast_mask(topk_indices, kv_len, dtype=jnp.float32):
  """Ground-truth broadcast equality mask for exact-k index selection."""
  is_topk = (jnp.arange(kv_len) == topk_indices[..., None]).any(axis=-2)
  return jnp.where(
      is_topk,
      jnp.array(0.0, dtype=dtype),
      jnp.array(DEFAULT_MASK_VALUE, dtype=dtype),
  )


@pytest.mark.cpu_only
class IndexerMaskRematTest(parameterized.TestCase):
  """Verifies MLA Indexer scatter masking and backward remat DCE."""

  def test_exact_topk_scatter_handles_ties_unsorted_and_underestimated_cutoff(
      self,
  ):
    """Exact-k mode scatters topk_indices directly when indexer_cutoff_threshold is saved."""
    cfg = _make_config(
        indexer_mask_exact_topk=True,
        remat_policy="custom",
        indexer_cutoff_threshold="device",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mla = _init_mla(cfg, mesh)
      assert mla.indexer is not None

      # Includes ties and a strictly greater element appearing after ties.
      scores = jnp.array(
          [
              [
                  [0.9, 0.8, 0.5, 0.5, 0.1, 0.0, -1.0, -2.0],
                  [0.5, 0.5, 0.5, 0.9, 0.1, 0.0, -1.0, -2.0],
              ]
          ],
          dtype=jnp.float32,
      )
      topk_values, topk_indices = jax.lax.top_k(scores, k=_IDX_TOPK)
      mask_jaxpr = jax.make_jaxpr(mla.indexer.generate_mask)(scores, topk_values, topk_indices)
      self.assertGreaterEqual(_count_primitive(mask_jaxpr.jaxpr, "scatter"), 1)
      mask = mla.indexer.generate_mask(scores, topk_values, topk_indices)
      expected = _reference_broadcast_mask(topk_indices, scores.shape[-1])
      np.testing.assert_array_equal(np.asarray(mask), np.asarray(expected))
      np.testing.assert_array_equal(np.asarray(jnp.sum(mask == 0.0, axis=-1)), [[3, 3]])

      # Underestimated cutoff values, perturbed scores, and arbitrary non-top-k
      # indices still scatter solely by topk_indices, proving score independence.
      underestimated = jnp.zeros_like(topk_values)
      custom_indices = jnp.array([[[0, 1, 5], [3, 0, 5]]], dtype=jnp.int32)
      mask_approx = mla.indexer.generate_mask(-scores, underestimated, custom_indices)
      expected_custom = _reference_broadcast_mask(custom_indices, scores.shape[-1])
      np.testing.assert_array_equal(np.asarray(mask_approx), np.asarray(expected_custom))

      # Missing topk_indices fails fast when scattering exact top-k masks.
      with self.assertRaisesRegex(ValueError, "topk_indices must be provided"):
        mla.indexer.generate_mask(scores, topk_values)

  @parameterized.named_parameters(
      ("default_full_remat", "full", "remat"),
      ("custom_remat", "custom", "remat"),
  )
  def test_default_remat_uses_compare_and_cumsum_without_scatter(self, remat_policy, indexer_cutoff_threshold):
    """When indexer_cutoff_threshold is remat, exact-k stays on compare-and-cumsum."""
    cfg = _make_config(
        indexer_mask_exact_topk=True,
        remat_policy=remat_policy,
        indexer_cutoff_threshold=indexer_cutoff_threshold,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mla = _init_mla(cfg, mesh)
      assert mla.indexer is not None

      scores = jnp.array(
          [
              [
                  [0.9, 0.8, 0.5, 0.5, 0.1, 0.0, -1.0, -2.0],
                  [0.5, 0.5, 0.5, 0.9, 0.1, 0.0, -1.0, -2.0],
              ]
          ],
          dtype=jnp.float32,
      )
      topk_values, topk_indices = jax.lax.top_k(scores, k=_IDX_TOPK)
      mask_jaxpr = jax.make_jaxpr(mla.indexer.generate_mask)(scores, topk_values, topk_indices)
      self.assertEqual(_count_primitive(mask_jaxpr.jaxpr, "scatter"), 0)
      self.assertGreaterEqual(_count_primitive(mask_jaxpr.jaxpr, "cumsum"), 2)

      # Works without topk_indices and preserves exact-k selection under ties.
      mask = mla.indexer.generate_mask(scores, topk_values)
      expected = _reference_broadcast_mask(topk_indices, scores.shape[-1])
      np.testing.assert_array_equal(np.asarray(mask), np.asarray(expected))
      np.testing.assert_array_equal(np.asarray(jnp.sum(mask == 0.0, axis=-1)), [[3, 3]])

  @parameterized.named_parameters(
      ("default_remat", "full", "remat"),
      ("custom_device", "custom", "device"),
  )
  def test_raw_threshold_mode_preserves_ties_without_indices(self, remat_policy, indexer_cutoff_threshold):
    """Raw threshold mode (`indexer_mask_exact_topk=False`) keeps tied items."""
    cfg = _make_config(
        indexer_mask_exact_topk=False,
        remat_policy=remat_policy,
        indexer_cutoff_threshold=indexer_cutoff_threshold,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mla = _init_mla(cfg, mesh)
      assert mla.indexer is not None

      scores = jnp.array([[[0.9, 0.8, 0.5, 0.5, 0.1, 0.0, -1.0, -2.0]]], dtype=jnp.float32)
      topk_values, topk_indices = jax.lax.top_k(scores, k=_IDX_TOPK)
      mask = mla.indexer.generate_mask(scores, topk_values)
      self.assertEqual(int(jnp.sum(mask == 0.0)), 4)

      # Even when `indexer_cutoff_threshold` is saved and `topk_indices` is
      # passed, raw threshold mode must not switch to exact-k scatter.
      mask_with_indices = mla.indexer.generate_mask(scores, topk_values, topk_indices)
      np.testing.assert_array_equal(np.asarray(mask_with_indices), np.asarray(mask))
      mask_jaxpr = jax.make_jaxpr(mla.indexer.generate_mask)(scores, topk_values, topk_indices)
      self.assertEqual(_count_primitive(mask_jaxpr.jaxpr, "scatter"), 0)

  @parameterized.named_parameters(
      ("direct_exact_topk", False, True),
      ("index_share_exact_topk", True, True),
      ("index_share_raw_threshold", True, False),
  )
  def test_mla_indexer_checkpoint_name_and_backward_remat_dce(self, use_index_share, indexer_mask_exact_topk):
    """Saving indexer_cutoff_threshold saves int32 topk_indices and DCEs bwd."""
    extra = (
        {
            "decoder_block": "glm5",
            "use_index_share": True,
            "index_share_pattern": "F",
        }
        if use_index_share
        else {}
    )
    cfg = _make_config(
        remat_policy="custom",
        indexer_cutoff_threshold="device",
        indexer_loss_scaling_factor=0.0,
        indexer_mask_exact_topk=indexer_mask_exact_topk,
        **extra,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    batch = cfg.micro_batch_size_to_train_on
    seq = 6  # seq > _IDX_TOPK=3 triggers active top-k selection.
    xj = jnp.asarray(np.random.RandomState(42).randn(batch, seq, _EMB).astype(np.float32))
    pos_j = jnp.tile(jnp.arange(seq, dtype=jnp.int32)[None], (batch, 1))
    seg_j = jnp.ones((batch, seq), dtype=jnp.int32)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mla = _init_mla(cfg, mesh)
      graphdef, params, other_state = nnx.split(mla, nnx.Param, ...)

      def forward_fn(params_in, x_in):
        m = nnx.merge(graphdef, params_in, other_state)
        out, _ = m(
            inputs_q=x_in,
            inputs_kv=x_in,
            inputs_positions=pos_j,
            decoder_segment_ids=seg_j,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.sum(out**2)

      # 1. Forward tags `topk_indices` (int32[B, S, K]) under the remat name.
      fwd_jaxpr = jax.make_jaxpr(forward_fn)(params, xj)
      named_avals = [
          eqn.outvars[0].aval
          for eqn in fwd_jaxpr.jaxpr.eqns
          if eqn.primitive.name == "name" and eqn.params.get("name") == "indexer_cutoff_threshold"
      ]
      self.assertLen(named_avals, 1)
      aval = named_avals[0]
      self.assertIsInstance(aval, jax.core.ShapedArray)
      assert isinstance(aval, jax.core.ShapedArray)
      self.assertEqual(aval.shape, (batch, seq, _IDX_TOPK))
      self.assertEqual(aval.dtype, jnp.int32)

      # 2. Saving `indexer_cutoff_threshold` eliminates Indexer `top_k` and
      # `relu` (`max`) from the backward VJP when KD loss is disabled.
      ckpt_full = jax.checkpoint(forward_fn, policy=jax.checkpoint_policies.nothing_saveable)
      ckpt_save = jax.checkpoint(
          forward_fn,
          policy=jax.checkpoint_policies.save_only_these_names("indexer_cutoff_threshold"),
      )
      bwd_full = _backward_jaxpr(ckpt_full, params, xj)
      bwd_save = _backward_jaxpr(ckpt_save, params, xj)
      self.assertGreaterEqual(_count_primitive(bwd_full.jaxpr, "top_k"), 1)
      self.assertGreaterEqual(_count_primitive(bwd_full.jaxpr, "max"), 1)
      self.assertEqual(_count_primitive(bwd_save.jaxpr, "top_k"), 0)
      self.assertEqual(_count_primitive(bwd_save.jaxpr, "max"), 0)

      # 3. Forward value and all gradients match uncheckpointed reference.
      ref_val, ref_grads = jax.jit(jax.value_and_grad(forward_fn, argnums=(0, 1)))(params, xj)
      save_val, save_grads = jax.jit(jax.value_and_grad(ckpt_save, argnums=(0, 1)))(params, xj)
      np.testing.assert_allclose(np.asarray(save_val), np.asarray(ref_val), rtol=1e-5, atol=1e-5)
      for g_save, g_ref in zip(jax.tree.leaves(save_grads), jax.tree.leaves(ref_grads)):
        np.testing.assert_allclose(np.asarray(g_save), np.asarray(g_ref), rtol=1e-5, atol=1e-5)

  def test_mla_indexer_remat_with_kd_loss_preserves_indexer_gradients(self):
    """With KD loss active, saving topk_indices preserves Indexer gradients."""
    cfg = _make_config(
        remat_policy="custom",
        indexer_cutoff_threshold="device",
        indexer_loss_scaling_factor=0.5,
        indexer_sparse_training=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    batch, seq = cfg.micro_batch_size_to_train_on, 6
    xj = jnp.asarray(np.random.RandomState(7).randn(batch, seq, _EMB).astype(np.float32))
    pos_j = jnp.tile(jnp.arange(seq, dtype=jnp.int32)[None], (batch, 1))
    seg_j = jnp.ones((batch, seq), dtype=jnp.int32)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mla = _init_mla(cfg, mesh)
      graphdef, params, other_state = nnx.split(mla, nnx.Param, ...)

      def loss_fn(params_in, x_in):
        m = nnx.merge(graphdef, params_in, other_state)
        out, _ = m(
            inputs_q=x_in,
            inputs_kv=x_in,
            inputs_positions=pos_j,
            decoder_segment_ids=seg_j,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        sown = nnx.pop(m, attention_mla.indexer_losses)
        idx_loss = sum(jnp.sum(v) for v in jax.tree.leaves(sown.to_pure_dict()))
        return jnp.sum(out**2) + idx_loss

      ckpt_save = jax.checkpoint(
          loss_fn,
          policy=jax.checkpoint_policies.save_only_these_names("indexer_cutoff_threshold"),
      )
      ref_val, (ref_p_grads, ref_x_grad) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(params, xj)
      save_val, (save_p_grads, save_x_grad) = jax.jit(jax.value_and_grad(ckpt_save, argnums=(0, 1)))(params, xj)
      np.testing.assert_allclose(np.asarray(save_val), np.asarray(ref_val), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(save_x_grad), np.asarray(ref_x_grad), rtol=1e-5, atol=1e-5)
      indexer_grad_norms = [float(jnp.linalg.norm(g)) for g in jax.tree.leaves(save_p_grads["indexer"])]
      self.assertGreater(sum(indexer_grad_norms), 0.0)
      for g_save, g_ref in zip(jax.tree.leaves(save_p_grads), jax.tree.leaves(ref_p_grads)):
        np.testing.assert_allclose(np.asarray(g_save), np.asarray(g_ref), rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ("exact_topk", True),
      ("raw_threshold", False),
  )
  def test_scanned_index_share_offload_keeps_scan_carry_on_device(self, indexer_mask_exact_topk):
    """Scanned IndexShare with indexer_cutoff_threshold=offload keeps carry untagged."""
    cfg = _make_config(
        decoder_block="glm5",
        base_num_decoder_layers=2,
        use_index_share=True,
        index_share_pattern="FS",
        scan_layers=True,
        remat_policy="custom",
        indexer_cutoff_threshold="offload",
        indexer_loss_scaling_factor=0.0,
        indexer_mask_exact_topk=indexer_mask_exact_topk,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    batch, seq = cfg.micro_batch_size_to_train_on, 6
    xj = jnp.asarray(np.random.RandomState(11).randn(batch, seq, _EMB).astype(np.float32))
    pos_j = jnp.tile(jnp.arange(seq, dtype=jnp.int32)[None], (batch, 1))
    seg_j = jnp.ones((batch, seq), dtype=jnp.int32)
    init_state = attention_mla.IndexerShareState(
        topk_indices=jnp.zeros((batch, seq, _IDX_TOPK), dtype=jnp.int32),
        indexer_score=None,
    )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mla = _init_mla(cfg, mesh)
      graphdef, params, other_state = nnx.split(mla, nnx.Param, ...)
      stacked_params = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), params)
      stacked_state = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), other_state)
      save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg)
      self.assertIn("indexer_cutoff_threshold", offload_names)
      offload_policy = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=save_names,
          names_which_can_be_offloaded=offload_names,
          offload_src="device",
          offload_dst="pinned_host",
      )

      def layer_fn(carry, scanned_vars):
        y_in, cached_state, lyr_idx = carry
        layer_params, layer_state = scanned_vars
        m = nnx.merge(graphdef, layer_params, layer_state)
        out, _, new_state = m(
            inputs_q=y_in,
            inputs_kv=y_in,
            inputs_positions=pos_j,
            decoder_segment_ids=seg_j,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
            cached_indexer_state=cached_state,
            layer_idx=lyr_idx,
            return_indexer_state=True,
        )
        return (out, new_state, lyr_idx + 1), None

      # 1. Verify exactly one `"indexer_cutoff_threshold"` tag exists across the
      # layer (at the top level in `_reconstruct_indexer_mask`, not inside
      # `cond`) and that the returned scan carry `topk_indices` is NOT tagged
      # (preventing offload memory-space mismatch against device `init_state`).
      layer_jaxpr = jax.make_jaxpr(layer_fn)((xj, init_state, jnp.int32(0)), (params, other_state))
      all_named_eqns = [
          eqn
          for sub in _iter_subjaxprs(layer_jaxpr.jaxpr)
          for eqn in sub.eqns
          if eqn.primitive.name == "name" and eqn.params.get("name") == "indexer_cutoff_threshold"
      ]
      self.assertLen(all_named_eqns, 1)
      top_tagged_outvars = {
          eqn.outvars[0]
          for eqn in layer_jaxpr.jaxpr.eqns
          if eqn.primitive.name == "name" and eqn.params.get("name") == "indexer_cutoff_threshold"
      }
      self.assertLen(top_tagged_outvars, 1)
      # layer_fn returns ((out, IndexerShareState(topk_indices, None), lyr_idx+1), None)
      # -> outvars are [out, topk_indices, lyr_idx+1].
      carry_topk_var = layer_jaxpr.jaxpr.outvars[1]
      self.assertNotIn(carry_topk_var, top_tagged_outvars)

      # 2. Verify scanned offload remat traces, compiles, DCEs backward Indexer,
      # and matches uncheckpointed gradients.
      ckpt_full_fn = jax.checkpoint(layer_fn, policy=jax.checkpoint_policies.nothing_saveable)
      ckpt_offload_fn = jax.checkpoint(layer_fn, policy=offload_policy)

      def scanned_loss(p_stack, x_in, body_fn):
        (y_out, _, _), _ = jax.lax.scan(
            body_fn,
            (x_in, init_state, jnp.int32(0)),
            (p_stack, stacked_state),
        )
        return jnp.mean(y_out**2)

      bwd_full = _backward_jaxpr(lambda p, x: scanned_loss(p, x, ckpt_full_fn), stacked_params, xj)
      bwd_offload = _backward_jaxpr(lambda p, x: scanned_loss(p, x, ckpt_offload_fn), stacked_params, xj)
      self.assertGreaterEqual(_count_primitive(bwd_full.jaxpr, "top_k"), 1)
      self.assertGreaterEqual(_count_primitive(bwd_full.jaxpr, "max"), 1)
      self.assertEqual(_count_primitive(bwd_offload.jaxpr, "top_k"), 0)
      self.assertEqual(_count_primitive(bwd_offload.jaxpr, "max"), 0)

      ref_val, ref_grads = jax.jit(jax.value_and_grad(lambda p, x: scanned_loss(p, x, layer_fn), argnums=(0, 1)))(
          stacked_params, xj
      )
      off_val, off_grads = jax.jit(jax.value_and_grad(lambda p, x: scanned_loss(p, x, ckpt_offload_fn), argnums=(0, 1)))(
          stacked_params, xj
      )
      np.testing.assert_allclose(np.asarray(off_val), np.asarray(ref_val), rtol=1e-5, atol=1e-5)
      for g_off, g_ref in zip(jax.tree.leaves(off_grads), jax.tree.leaves(ref_grads)):
        np.testing.assert_allclose(np.asarray(g_off), np.asarray(g_ref), rtol=1e-5, atol=1e-5)


@pytest.mark.tpu_only
class IndexerMaskRematTpuTest(parameterized.TestCase):
  """Verifies host-offloaded indexer top-k remat compilation and parity on TPU."""

  @parameterized.named_parameters(
      ("exact_topk", True),
      ("raw_threshold", False),
  )
  def test_scanned_index_share_offload_tpu(self, indexer_mask_exact_topk):
    """Scanned IndexShare with indexer_cutoff_threshold=offload compiles and matches ref on TPU."""
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU backend.")
    # Use full TPU tile dimensions (seq=136, topk=128) so the host-offloaded
    # [layers, batch, seq, topk] scan tape keeps {3,2,1,0}:T(8,128) layout
    # instead of sub-tile layouts affected by HostOffloadLegalize bugs in
    # libtpu <= 0.0.51.
    cfg = _make_config(
        hardware="tpu",
        decoder_block="glm5",
        base_num_decoder_layers=2,
        use_index_share=True,
        index_share_pattern="FS",
        scan_layers=True,
        remat_policy="custom",
        indexer_cutoff_threshold="offload",
        indexer_loss_scaling_factor=0.0,
        indexer_mask_exact_topk=indexer_mask_exact_topk,
        indexer_topk=128,
        max_target_length=136,
        dtype="bfloat16",
        weight_dtype="float32",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    batch, seq = cfg.micro_batch_size_to_train_on, 136
    xj = jnp.asarray(np.random.RandomState(13).randn(batch, seq, _EMB).astype(np.float32), dtype=jnp.bfloat16)
    pos_j = jnp.tile(jnp.arange(seq, dtype=jnp.int32)[None], (batch, 1))
    seg_j = jnp.ones((batch, seq), dtype=jnp.int32)
    init_state = attention_mla.IndexerShareState(
        topk_indices=jnp.zeros((batch, seq, cfg.indexer_topk), dtype=jnp.int32),
        indexer_score=None,
    )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mla = _init_mla(cfg, mesh)
      graphdef, params, other_state = nnx.split(mla, nnx.Param, ...)
      stacked_params = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), params)
      stacked_state = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), other_state)
      save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg)
      self.assertIn("indexer_cutoff_threshold", offload_names)
      offload_policy = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=save_names,
          names_which_can_be_offloaded=offload_names,
          offload_src="device",
          offload_dst="pinned_host",
      )

      def layer_fn(carry, scanned_vars):
        y_in, cached_state, lyr_idx = carry
        layer_params, layer_state = scanned_vars
        m = nnx.merge(graphdef, layer_params, layer_state)
        out, _, new_state = m(
            inputs_q=y_in,
            inputs_kv=y_in,
            inputs_positions=pos_j,
            decoder_segment_ids=seg_j,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
            cached_indexer_state=cached_state,
            layer_idx=lyr_idx,
            return_indexer_state=True,
        )
        return (out, new_state, lyr_idx + 1), None

      ckpt_offload_fn = jax.checkpoint(layer_fn, policy=offload_policy)

      def scanned_loss(p_stack, x_in, body_fn):
        (y_out, _, _), _ = jax.lax.scan(
            body_fn,
            (x_in, init_state, jnp.int32(0)),
            (p_stack, stacked_state),
        )
        return jnp.mean(y_out.astype(jnp.float32) ** 2)

      bwd_offload = _backward_jaxpr(lambda p, x: scanned_loss(p, x, ckpt_offload_fn), stacked_params, xj)
      self.assertEqual(_count_primitive(bwd_offload.jaxpr, "top_k"), 0)
      self.assertEqual(_count_primitive(bwd_offload.jaxpr, "max"), 0)

      ref_val, ref_grads = jax.jit(jax.value_and_grad(lambda p, x: scanned_loss(p, x, layer_fn), argnums=(0, 1)))(
          stacked_params, xj
      )
      off_val, off_grads = jax.jit(jax.value_and_grad(lambda p, x: scanned_loss(p, x, ckpt_offload_fn), argnums=(0, 1)))(
          stacked_params, xj
      )
      np.testing.assert_allclose(np.asarray(off_val), np.asarray(ref_val), rtol=2e-2, atol=2e-2)
      for g_off, g_ref in zip(jax.tree.leaves(off_grads), jax.tree.leaves(ref_grads)):
        np.testing.assert_allclose(
            np.asarray(g_off, dtype=np.float32),
            np.asarray(g_ref, dtype=np.float32),
            rtol=2e-2,
            atol=2e-2,
        )

  def test_direct_exact_topk_offload_tpu(self):
    """Direct MLA with remat_policy=custom and indexer_cutoff_threshold=offload compiles on TPU."""
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU backend.")
    cfg = _make_config(
        hardware="tpu",
        remat_policy="custom",
        indexer_cutoff_threshold="offload",
        indexer_loss_scaling_factor=0.0,
        indexer_mask_exact_topk=True,
        dtype="bfloat16",
        weight_dtype="float32",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    batch, seq = cfg.micro_batch_size_to_train_on, 6
    xj = jnp.asarray(np.random.RandomState(17).randn(batch, seq, _EMB).astype(np.float32), dtype=jnp.bfloat16)
    pos_j = jnp.tile(jnp.arange(seq, dtype=jnp.int32)[None], (batch, 1))
    seg_j = jnp.ones((batch, seq), dtype=jnp.int32)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mla = _init_mla(cfg, mesh)
      graphdef, params, other_state = nnx.split(mla, nnx.Param, ...)
      save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg)
      self.assertIn("indexer_cutoff_threshold", offload_names)
      offload_policy = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=save_names,
          names_which_can_be_offloaded=offload_names,
          offload_src="device",
          offload_dst="pinned_host",
      )

      def forward_fn(params_in, x_in):
        m = nnx.merge(graphdef, params_in, other_state)
        out, _ = m(
            inputs_q=x_in,
            inputs_kv=x_in,
            inputs_positions=pos_j,
            decoder_segment_ids=seg_j,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.mean(out.astype(jnp.float32) ** 2)

      ckpt_offload_fn = jax.checkpoint(forward_fn, policy=offload_policy)
      bwd_offload = _backward_jaxpr(ckpt_offload_fn, params, xj)
      self.assertEqual(_count_primitive(bwd_offload.jaxpr, "top_k"), 0)
      self.assertEqual(_count_primitive(bwd_offload.jaxpr, "max"), 0)

      ref_val, ref_grads = jax.jit(jax.value_and_grad(forward_fn, argnums=(0, 1)))(params, xj)
      off_val, off_grads = jax.jit(jax.value_and_grad(ckpt_offload_fn, argnums=(0, 1)))(params, xj)
      np.testing.assert_allclose(np.asarray(off_val), np.asarray(ref_val), rtol=2e-2, atol=2e-2)
      for g_off, g_ref in zip(jax.tree.leaves(off_grads), jax.tree.leaves(ref_grads)):
        np.testing.assert_allclose(
            np.asarray(g_off, dtype=np.float32),
            np.asarray(g_ref, dtype=np.float32),
            rtol=2e-2,
            atol=2e-2,
        )


if __name__ == "__main__":
  absltest.main()
