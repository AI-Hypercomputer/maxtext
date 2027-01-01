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

"""End-to-end CPU parity and fallback tests for ragged all-to-all generalized batch-split."""

from __future__ import annotations

import collections
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR, MODEL_MODE_TRAIN, ShardMode
from maxtext.configs import pyconfig
from maxtext.layers import batch_split
from maxtext.layers import batch_split_auto
from maxtext.layers import batch_split_inhomogeneous
from maxtext.layers import batch_split_ragged
from maxtext.layers import fsdp_prefetch
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import normalizations
from maxtext.layers import nnx_scan
from maxtext.layers.embeddings import Embed
from maxtext.layers.initializers import nd_dense_init
from maxtext.layers.nnx_decoders import NNXDecoder
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from tests.unit import batch_split_inhomogeneous_test as bsit
from tests.unit import batch_split_test as bst
from tests.utils import cpu_ragged_all_to_all
from tests.utils.test_helpers import get_test_config_path

cpu_ragged_all_to_all.register_cpu_ragged_all_to_all()

_HOMO_CACHE: dict[tuple, tuple] = {}
_MAX_CACHE = 24


def _tiny_dsv3_ragged_cfg(num_moe_layers: int, *, first_num_dense_layers: int = 0, **overrides):
  """Builds a tiny DSv3 config with `use_ring_of_experts=False` for ragged batch-split CPU tests."""
  defaults = {
      "num_moe_layers": num_moe_layers,
      "first_num_dense_layers": first_num_dense_layers,
      "base_emb_dim": 16,
      "base_mlp_dim": 16,
      "base_moe_mlp_dim": 16,
      "head_dim": 4,
      "q_lora_rank": 8,
      "kv_lora_rank": 8,
      "qk_nope_head_dim": 2,
      "qk_rope_head_dim": 2,
      "v_head_dim": 4,
      "vocab_size": 32,
      "max_target_length": 4,
      "use_ring_of_experts": False,
      "ragged_buffer_factor": -1.0,
  }
  defaults.update(overrides)
  return bst._make_dsv3_config(**defaults)  # pylint: disable=protected-access


def _cached_homo_ref(ref_cfg):
  key = bst._cfg_cache_key(ref_cfg)  # pylint: disable=protected-access
  if key not in _HOMO_CACHE:
    if len(_HOMO_CACHE) >= _MAX_CACHE:
      _HOMO_CACHE.clear()
    _HOMO_CACHE[key] = bsit._run_loss_and_grads_with_bundle(ref_cfg)  # pylint: disable=protected-access
  return _HOMO_CACHE[key]


def _compile_custom_segments_runner(cfg, *, compute_grads: bool = True):
  """Builds `NNXDecoder` once and returns a JIT runner `(segment_ids_fn) -> (loss, grads, inter)`."""
  mesh = maxtext_utils.get_mesh_from_config(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
    decoder = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
    shared_emb = Embed(
        num_embeddings=cfg.vocab_size,
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=0.5),
        config=cfg,
        mesh=mesh,
        rngs=nnx.Rngs(params=1),
    )
    nnx.pop(decoder, nnx.RngState, nnx.RngCount)
    decoder = bst._shard_nnx_module(decoder, mesh)  # pylint: disable=protected-access
    shared_emb = bst._shard_nnx_module(shared_emb, mesh)  # pylint: disable=protected-access

    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    ids = jax.random.randint(jax.random.PRNGKey(42), (batch, seq_len), 0, cfg.vocab_size)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len))
    data_sharding = None
    if cfg.shard_mode == ShardMode.EXPLICIT:
      batch_pspec = sharding.logical_to_mesh_axes(
          ("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules
      )
      data_sharding = jax.sharding.NamedSharding(mesh, batch_pspec)
      ids = jax.device_put(ids, data_sharding)
      positions = jax.device_put(positions, data_sharding)

    graphdef, params, state = nnx.split(decoder, nnx.Param, ...)

    def loss_fn(p, segment_ids):
      m = nnx.merge(graphdef, p, state, copy=True)
      logits, _, _ = m(
          shared_emb,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      loss = jnp.mean(logits.astype(jnp.float32) ** 2)
      inter = nnx.pop(m, nnx.Intermediate)
      inter_dict = inter.to_pure_dict() if len(inter) > 0 else {}
      lb_vals = bst._find_by_suffix(inter_dict, "moe_lb_loss")  # pylint: disable=protected-access
      if lb_vals:
        lb_stacked = jnp.concatenate([jnp.ravel(jnp.asarray(v[0] if isinstance(v, tuple) else v)) for v in lb_vals])
        use_sum = cfg.routed_score_func == "sigmoid" or getattr(cfg, "moe_use_megatron_seq_aux_loss", False)
        loss = loss + (jnp.sum(lb_stacked) if use_sum else jnp.mean(lb_stacked))
      return loss, inter_dict

    compiled_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True)) if compute_grads else jax.jit(loss_fn)

  def _run(segment_ids_fn):
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      segment_ids = jnp.asarray(segment_ids_fn(batch, seq_len), dtype=jnp.int32)
      if data_sharding is not None:
        segment_ids = jax.device_put(segment_ids, data_sharding)
      if compute_grads:
        (loss, inter_dict), grads = compiled_fn(params, segment_ids)
        return np.asarray(loss), grads, inter_dict
      loss, inter_dict = compiled_fn(params, segment_ids)
      return np.asarray(loss), None, inter_dict

  return _run


def _run_with_custom_segments(cfg, segment_ids_fn, *, compute_grads: bool = True):
  """Runs `NNXDecoder` forward(+backward) with custom `decoder_segment_ids` and returns `(loss, grads, inter)`."""
  return _compile_custom_segments_runner(cfg, compute_grads=compute_grads)(segment_ids_fn)


class _TinyRaggedMoELayer(nnx.Module):
  """Lightweight scanned MoE layer exercising full ragged batch-split engines without attention overhead."""

  def __init__(self, cfg, mesh, *, rngs: nnx.Rngs, post_norm: bool = False, include_scalar_param: bool = False):
    self.config = cfg
    self.mesh = mesh
    self.post_norm = post_norm
    self.in_scale = nnx.Param(jnp.array(1.05, dtype=jnp.float32)) if include_scalar_param else None
    self.pre_proj = nnx.Param(jax.random.normal(rngs.params(), (cfg.emb_dim, cfg.emb_dim), jnp.float32) * 0.2)
    self.moe = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        rngs=rngs,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
    )
    if cfg.mlp_bias:
      for attr in ("wi_0_bias", "wi_1_bias", "wo_bias"):
        param = getattr(self.moe, attr, None)
        if param is not None:
          param[...] = jax.random.normal(rngs.params(), param[...].shape, jnp.float32) * 0.2

  def __call__(self, inputs, decoder_segment_ids, decoder_positions, deterministic, model_mode):
    del decoder_positions, deterministic
    scaled = inputs * self.in_scale.get_value() if self.in_scale is not None else inputs
    h = scaled + jnp.einsum("bse,ef->bsf", scaled, self.pre_proj[...])
    token_mask = (decoder_segment_ids != 0) if getattr(self.config, "moe_exclude_padding_from_routing", False) else None
    out, lb_loss, bias_updates = self.moe(h, token_mask=token_mask, model_mode=model_mode)
    if lb_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)
    if bias_updates is not None:
      self.sow(nnx.Intermediate, "moe_bias_updates", bias_updates)
    y = h + out
    if self.post_norm:
      y = jnp.tanh(y)
    return y, None


def _iter_jaxpr_eqns(closed_jaxpr):
  """Yields all equations in `closed_jaxpr`, descending into nested `Jaxpr` and `ClosedJaxpr` params."""
  stack = [closed_jaxpr.jaxpr]
  while stack:
    jaxpr = stack.pop()
    for eqn in jaxpr.eqns:
      yield eqn
      seen = set()
      for sub in jax.extend.core.jaxprs_in_params(eqn.params):
        if id(sub) not in seen:
          seen.add(id(sub))
          stack.append(sub)
      for leaf in jax.tree_util.tree_leaves(eqn.params):
        if isinstance(leaf, jax.extend.core.ClosedJaxpr) and id(leaf.jaxpr) not in seen:
          seen.add(id(leaf.jaxpr))
          stack.append(leaf.jaxpr)


def _init_tiny_ragged_stack(cfg, mesh, *, length: int, post_norm: bool = False, include_scalar_param: bool = False):
  """Builds a sharded `_TinyRaggedMoELayer` stack using `nnx.eval_shape` + deterministic NumPy arrays."""

  def _make():
    stack = nnx_scan.create_scanned_layers(
        lambda r: _TinyRaggedMoELayer(cfg, mesh, rngs=r, post_norm=post_norm, include_scalar_param=include_scalar_param),
        length=length,
        param_scan_axis=cfg.param_scan_axis,
        metadata_axis_name="layers",
        rngs=nnx.Rngs(params=0),
    )
    nnx.pop(stack, nnx.RngState, nnx.RngCount)
    return stack

  abstract_stack = nnx.eval_shape(_make)
  gd, abs_params, abs_state = nnx.split(abstract_stack, nnx.Param, ...)
  rng = np.random.default_rng(17)

  def _fill_param(leaf, sh):
    if not hasattr(leaf, "shape"):
      return leaf
    if jnp.issubdtype(leaf.dtype, jnp.floating):
      arr = jnp.asarray(rng.normal(0.0, 0.25, size=leaf.shape), dtype=leaf.dtype)
    else:
      arr = jnp.zeros(leaf.shape, dtype=leaf.dtype)
    return jax.device_put(arr, sh)

  def _fill_state(leaf, sh):
    if not hasattr(leaf, "shape"):
      return leaf
    return jax.device_put(jnp.zeros(leaf.shape, dtype=leaf.dtype), sh)

  param_shardings = sharding.nnx_construct_named_sharding(abs_params, mesh)
  state_shardings = sharding.nnx_construct_named_sharding(abs_state, mesh)
  params = jax.tree.map(_fill_param, abs_params, param_shardings)
  state = jax.tree.map(_fill_state, abs_state, state_shardings)
  return gd, params, state


def _run_tiny_ragged_stack(
    ref_cfg,
    bs_cfg,
    *,
    length: int,
    post_norm: bool = False,
    segment_ids_fn=None,
    remat_policy=None,
    include_scalar_param: bool = False,
    run_ref: bool = True,
):
  """Runs a lightweight scanned ragged MoE stack in reference vs batch-split mode and returns parity tuples."""
  mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
  with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules), jax.set_mesh(mesh):
    gd_ref, params, state = _init_tiny_ragged_stack(
        ref_cfg, mesh, length=length, post_norm=post_norm, include_scalar_param=include_scalar_param
    )

    def _make_bs():
      stack = nnx_scan.create_scanned_layers(
          lambda r: _TinyRaggedMoELayer(
              bs_cfg, mesh, rngs=r, post_norm=post_norm, include_scalar_param=include_scalar_param
          ),
          length=length,
          param_scan_axis=bs_cfg.param_scan_axis,
          metadata_axis_name="layers",
          rngs=nnx.Rngs(params=0),
      )
      nnx.pop(stack, nnx.RngState, nnx.RngCount)
      return stack

    gd_bs = nnx.split(nnx.eval_shape(_make_bs), nnx.Param, ...)[0]
    batch, seq_len = ref_cfg.global_batch_size_to_train_on, ref_cfg.max_target_length
    rng_in = np.random.default_rng(7)
    x = jnp.asarray(rng_in.normal(0.0, 1.0, size=(batch, seq_len, ref_cfg.emb_dim)), dtype=jnp.float32)
    if segment_ids_fn is not None:
      seg = jnp.asarray(segment_ids_fn(batch, seq_len), dtype=jnp.int32)
    else:
      seg = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len))
    if ref_cfg.shard_mode == ShardMode.EXPLICIT:
      act_sharding = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(
              ("activation_batch", "activation_length", "activation_embed"), mesh, rules=ref_cfg.logical_axis_rules
          ),
      )
      tok_sharding = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(
              ("activation_batch", "activation_length"), mesh, rules=ref_cfg.logical_axis_rules
          ),
      )
      x = jax.device_put(x, act_sharding)
      seg = jax.device_put(seg, tok_sharding)
      pos = jax.device_put(pos, tok_sharding)
    layer_args = (seg, pos, True, MODEL_MODE_TRAIN)

    def _run_one(gd, cfg, use_bs: bool):
      def loss_fn(p, x_in):
        layers = nnx.merge(gd, p, state, copy=True)
        if use_bs:
          out = batch_split.apply_layers_with_batch_split(
              layers,
              x_in,
              *layer_args,
              length=length,
              mesh=mesh,
              config=cfg,
              remat_policy=remat_policy,
              prevent_cse=False,
              slot=None,
              previous_chunk=None,
          )
          if out is None:
            raise AssertionError("enable_batch_split=True unexpectedly fell back to the regular scan")
          y = out[0]
        else:
          ref_layers = layers
          ref_scan_axis = cfg.param_scan_axis
          if include_scalar_param and ref_scan_axis != 0:
            # `nnx_scan.apply_scanned_layers` requires `ndim > param_scan_axis`; move higher-rank leaves here.
            p_moved = jax.tree.map(lambda a: jnp.moveaxis(a, ref_scan_axis, 0) if a.ndim > ref_scan_axis else a, p)
            ref_layers = nnx.merge(gd, p_moved, state, copy=True)
            ref_scan_axis = 0
          y = nnx_scan.apply_scanned_layers(
              ref_layers,
              x_in,
              length=length,
              param_scan_axis=ref_scan_axis,
              apply_fn=lambda lyr, carry: lyr(carry, *layer_args)[0],
              remat=True,
          )
          layers = ref_layers
        inter = nnx.pop(layers, nnx.Intermediate)
        inter_dict = inter.to_pure_dict() if len(inter) > 0 else {}
        loss = jnp.mean(y.astype(jnp.float32) ** 2)
        lb_vals = bst._find_by_suffix(inter_dict, "moe_lb_loss")  # pylint: disable=protected-access
        if lb_vals:
          lb_stacked = jnp.concatenate([jnp.ravel(jnp.asarray(v[0] if isinstance(v, tuple) else v)) for v in lb_vals])
          use_sum = cfg.routed_score_func == "sigmoid" or getattr(cfg, "moe_use_megatron_seq_aux_loss", False)
          loss = loss + (jnp.sum(lb_stacked) if use_sum else jnp.mean(lb_stacked))
        return loss, inter_dict

      (loss, inter_dict), grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(params, x)
      return np.asarray(loss), grads, inter_dict

    ref_res = _run_one(gd_ref, ref_cfg, use_bs=False) if run_ref else None
    with (
        mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as homo_spy,
        mock.patch.object(
            batch_split_inhomogeneous,
            "_custom_vjp_nested_batch_split",
            wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
        ) as nested_spy,
    ):
      bs_res = _run_one(gd_bs, bs_cfg, use_bs=True)
  return ref_res, bs_res, homo_spy, nested_spy


class RaggedHomogeneousParityTest(parameterized.TestCase):
  """Verifies loss, grad, LB loss, bias update, and overflow parity for homogeneous ragged batch-split."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires at least 4 simulated CPU devices, got {jax.device_count()}")

  def _assert_homo_parity(
      self,
      ref_cfg,
      bs_cfg,
      *,
      rtol: float = 2e-4,
      atol: float = 2e-5,
      segment_ids_fn=None,
  ):
    """Runs ragged homogeneous reference vs batch-split forward+backward and checks parity."""
    if segment_ids_fn is None:
      ref_loss, ref_grads, ref_inter, reused = _cached_homo_ref(ref_cfg)
      with (
          mock.patch.object(
              batch_split,
              "_custom_vjp_batch_split_pipeline",
              wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
          ) as bs_spy,
          mock.patch.object(
              batch_split_inhomogeneous,
              "_custom_vjp_nested_batch_split",
              wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
          ) as nested_spy,
      ):
        bs_loss, bs_grads, bs_inter = bsit._run_loss_and_grads(bs_cfg, reused=reused)  # pylint: disable=protected-access
    else:
      ref_loss, ref_grads, ref_inter = _run_with_custom_segments(ref_cfg, segment_ids_fn)
      with (
          mock.patch.object(
              batch_split,
              "_custom_vjp_batch_split_pipeline",
              wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
          ) as bs_spy,
          mock.patch.object(
              batch_split_inhomogeneous,
              "_custom_vjp_nested_batch_split",
              wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
          ) as nested_spy,
      ):
        bs_loss, bs_grads, bs_inter = _run_with_custom_segments(bs_cfg, segment_ids_fn)

    self.assertEqual(bs_spy.call_count, 1, "Homogeneous batch-split pipeline did not engage.")
    self.assertEqual(nested_spy.call_count, 0)
    self.assertTrue(bs_spy.call_args.args[10].ragged_a2a)

    np.testing.assert_allclose(bs_loss, ref_loss, rtol=1e-5, atol=1e-6)
    ref_items, ref_def = jax.tree_util.tree_flatten_with_path(ref_grads)
    bs_items, bs_def = jax.tree_util.tree_flatten_with_path(bs_grads)
    self.assertEqual(ref_def, bs_def)
    for (p, r), (_, b) in zip(ref_items, bs_items):
      self.assertEqual(r.shape, b.shape, f"Grad shape mismatch at {jax.tree_util.keystr(p)}")
      np.testing.assert_allclose(
          np.asarray(b),
          np.asarray(r),
          rtol=rtol,
          atol=atol,
          err_msg=f"Grad mismatch at {jax.tree_util.keystr(p)} (shape={r.shape})",
      )

    for key, enabled, tol in (
        ("moe_lb_loss", bs_cfg.load_balance_loss_weight > 0.0, {"rtol": 1e-5, "atol": 1e-6}),
        ("moe_bias_updates", bs_cfg.routed_bias and bs_cfg.routed_bias_update_rate > 0.0, {"rtol": 0.0, "atol": 1e-6}),
    ):
      if not enabled:
        continue
      ref_vals = bst._find_by_suffix(ref_inter, key)  # pylint: disable=protected-access
      bs_vals = bst._find_by_suffix(bs_inter, key)  # pylint: disable=protected-access
      self.assertEqual(len(ref_vals), len(bs_vals))
      self.assertNotEmpty(bs_vals)
      for r, b in zip(ref_vals, bs_vals):
        r_arr = np.asarray(r[0] if isinstance(r, tuple) else r)
        b_arr = np.asarray(b[0] if isinstance(b, tuple) else b)
        self.assertEqual(r_arr.shape, b_arr.shape)
        np.testing.assert_allclose(b_arr, r_arr, **tol, err_msg=f"{key} mismatch")
    return ref_inter, bs_inter

  def _run_dsv3_ragged_parity(self, num_moe_layers: int, shard_mode: str, rbf: float, prefetch: bool):
    """Runs homogeneous DSv3 ragged parity and asserts zero overflow."""
    common = {
        "num_moe_layers": num_moe_layers,
        "first_num_dense_layers": 0,
        "shard_mode": shard_mode,
        "ragged_buffer_factor": rbf,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=prefetch,
        prefetch_fsdp_defer_grad_reduce_scatter=prefetch,
        **common,
    )
    _, bs_inter = self._assert_homo_parity(ref_cfg, bs_cfg)
    ov_vals = bst._find_by_suffix(bs_inter, "moe_has_overflow")  # pylint: disable=protected-access
    self.assertNotEmpty(ov_vals)
    self.assertFalse(any(bool(np.any(np.asarray(v[0] if isinstance(v, tuple) else v))) for v in ov_vals))

  def _assert_tiny_homo_parity(
      self,
      ref_cfg,
      bs_cfg,
      *,
      length: int,
      segment_ids_fn=None,
      remat_policy=None,
      include_scalar_param: bool = False,
      rtol: float = 2e-4,
      atol: float = 2e-5,
  ):
    """Asserts fast scanned-layer homogeneous ragged batch-split loss/grad/LB/bias/overflow parity."""
    (ref_loss, ref_grads, ref_inter), (bs_loss, bs_grads, bs_inter), bs_spy, nested_spy = _run_tiny_ragged_stack(
        ref_cfg,
        bs_cfg,
        length=length,
        post_norm=False,
        segment_ids_fn=segment_ids_fn,
        remat_policy=remat_policy,
        include_scalar_param=include_scalar_param,
    )
    self.assertEqual(bs_spy.call_count, 1, "Homogeneous batch-split pipeline did not engage.")
    self.assertEqual(nested_spy.call_count, 0)
    self.assertTrue(bs_spy.call_args.args[10].ragged_a2a)

    np.testing.assert_allclose(bs_loss, ref_loss, rtol=1e-5, atol=1e-6, equal_nan=False)
    ref_items, ref_def = jax.tree_util.tree_flatten_with_path(ref_grads)
    bs_items, bs_def = jax.tree_util.tree_flatten_with_path(bs_grads)
    self.assertEqual(ref_def, bs_def)
    for (p, r), (_, b) in zip(ref_items, bs_items):
      self.assertEqual(r.shape, b.shape, f"Grad shape mismatch at {jax.tree_util.keystr(p)}")
      np.testing.assert_allclose(
          np.asarray(b),
          np.asarray(r),
          rtol=rtol,
          atol=atol,
          equal_nan=False,
          err_msg=f"Grad mismatch at {jax.tree_util.keystr(p)} (shape={r.shape})",
      )

    for key, enabled, tol in (
        ("moe_lb_loss", bs_cfg.load_balance_loss_weight > 0.0, {"rtol": 1e-5, "atol": 1e-6}),
        ("moe_bias_updates", bs_cfg.routed_bias and bs_cfg.routed_bias_update_rate > 0.0, {"rtol": 0.0, "atol": 1e-6}),
    ):
      if not enabled:
        continue
      ref_vals = bst._find_by_suffix(ref_inter, key)  # pylint: disable=protected-access
      bs_vals = bst._find_by_suffix(bs_inter, key)  # pylint: disable=protected-access
      self.assertEqual(len(ref_vals), len(bs_vals))
      self.assertNotEmpty(bs_vals)
      for r, b in zip(ref_vals, bs_vals):
        r_arr = np.asarray(r[0] if isinstance(r, tuple) else r)
        b_arr = np.asarray(b[0] if isinstance(b, tuple) else b)
        self.assertEqual(r_arr.shape, b_arr.shape)
        np.testing.assert_allclose(b_arr, r_arr, **tol, err_msg=f"{key} mismatch")
    ov_vals = bst._find_by_suffix(bs_inter, "moe_has_overflow")  # pylint: disable=protected-access
    self.assertNotEmpty(ov_vals)
    self.assertFalse(any(bool(np.any(np.asarray(v[0] if isinstance(v, tuple) else v))) for v in ov_vals))

  @parameterized.named_parameters(
      ("2L_explicit_rbf2_prefetch", 2, "explicit", 2.0, True),
      ("1L_auto_dropless_prefetch", 1, "auto", -1.0, True),
  )
  def test_dsv3_layers_shard_mode_rbf_prefetch_lb_and_bias_parity(
      self, num_moe_layers: int, shard_mode: str, rbf: float, prefetch: bool
  ):
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "shard_mode": shard_mode,
        "ragged_buffer_factor": rbf,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=prefetch,
        prefetch_fsdp_defer_grad_reduce_scatter=prefetch,
        **common,
    )
    self._assert_tiny_homo_parity(ref_cfg, bs_cfg, length=num_moe_layers)

  # PR coverage: `test_dsv3_layers_shard_mode_rbf_prefetch_lb_and_bias_parity`
  # (`2L_explicit_rbf2_prefetch` + `1L_auto_dropless_prefetch`).
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("1L_explicit_dropless_noprefetch", 1, "explicit", -1.0, False),
      ("1L_explicit_rbf2_prefetch", 1, "explicit", 2.0, True),
      ("1L_auto_dropless_prefetch", 1, "auto", -1.0, True),
      ("2L_explicit_dropless_prefetch", 2, "explicit", -1.0, True),
      ("2L_auto_rbf2_noprefetch", 2, "auto", 2.0, False),
      ("3L_explicit_rbf2_noprefetch", 3, "explicit", 2.0, False),
      ("3L_auto_dropless_prefetch", 3, "auto", -1.0, True),
      ("5L_explicit_dropless_prefetch", 5, "explicit", -1.0, True),
      ("5L_auto_rbf2_prefetch", 5, "auto", 2.0, True),
  )
  def test_dsv3_extended_ragged_parity(self, num_moe_layers: int, shard_mode: str, rbf: float, prefetch: bool):
    self._run_dsv3_ragged_parity(num_moe_layers, shard_mode, rbf, prefetch)

  def test_dsv3_ep4_rbf2_smaller_than_worst_case_parity(self):
    # EP=4, E=8, K=2 -> worst-case min(EP, E/K)=4; rbf=2.0 allocates strictly smaller buffers.
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_routing_groups": 2,
        "topk_routing_group": 1,
        "ici_data_parallelism": -1,
        "ici_fsdp_parallelism": 1,
        "ici_expert_parallelism": 4,
        "shard_mode": "explicit",
        "ragged_buffer_factor": 2.0,
        "per_device_batch_size": 4,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    self._assert_tiny_homo_parity(ref_cfg, bs_cfg, length=1)

  # PR coverage: `test_dsv3_ep4_rbf2_smaller_than_worst_case_parity`.
  @pytest.mark.scheduled_only
  def test_dsv3_ep4_rbf2_full_decoder_parity(self):
    common = {
        "num_moe_layers": 2,
        "first_num_dense_layers": 1,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_routing_groups": 2,
        "topk_routing_group": 1,
        "ici_data_parallelism": -1,
        "ici_fsdp_parallelism": 1,
        "ici_expert_parallelism": 4,
        "shard_mode": "explicit",
        "ragged_buffer_factor": 2.0,
        "per_device_batch_size": 4,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    self._assert_homo_parity(ref_cfg, bs_cfg)

  def test_dsv3_megatron_lb_and_uneven_token_mask_parity(self):
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "shard_mode": "explicit",
        "ragged_buffer_factor": -1.0,
        "load_balance_loss_weight": 0.05,
        "moe_use_megatron_seq_aux_loss": True,
        "moe_exclude_padding_from_routing": True,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
        "param_scan_axis": 0,
    }

    def uneven_segments(batch, seq_len):
      # Microbatch 0 (even per-device rows) is full; microbatch 1 (odd rows) is mostly padding.
      seg = np.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=np.int32)
      seg[1::2, 1:] = 0
      seg[1::4, :] = 0
      return seg

    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    self._assert_tiny_homo_parity(ref_cfg, bs_cfg, length=1, segment_ids_fn=uneven_segments)

  # PR coverage: `test_dsv3_megatron_lb_and_uneven_token_mask_parity`.
  @pytest.mark.scheduled_only
  def test_dsv3_megatron_lb_and_uneven_token_mask_full_decoder_parity(self):
    common = {
        "num_moe_layers": 2,
        "first_num_dense_layers": 0,
        "shard_mode": "explicit",
        "ragged_buffer_factor": -1.0,
        "load_balance_loss_weight": 0.05,
        "moe_use_megatron_seq_aux_loss": True,
        "moe_exclude_padding_from_routing": True,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
        "param_scan_axis": 0,
        "remat_policy": "custom",
        "decoder_layer_input": "device",
        "mla_q": "device",
        "mla_kv": "device",
        "moe_routing_maps": "device",
    }

    def uneven_segments(batch, seq_len):
      seg = np.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=np.int32)
      seg[1::2, 1:] = 0
      seg[1::4, :] = 0
      return seg

    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    self._assert_homo_parity(ref_cfg, bs_cfg, segment_ids_fn=uneven_segments)

  def test_dsv3_moe_has_overflow_or_propagation(self):
    # With per_device_batch_size=2, max_target_length=4, top_k=2, rbf=0.5 -> buf=4 per microbatch per EP shard,
    # while 2 EP shards together route 16 valid slots whenever one microbatch is active (guaranteed overflow).
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "shard_mode": "explicit",
        "ragged_buffer_factor": 0.5,
        "moe_exclude_padding_from_routing": True,
        "prefetch_fsdp_weights": False,
        "prefetch_fsdp_defer_grad_reduce_scatter": False,
    }
    bs_cfg = _tiny_dsv3_ragged_cfg(enable_batch_split=True, **common)
    ref_cfg = _tiny_dsv3_ragged_cfg(enable_batch_split=False, **common)
    mesh = maxtext_utils.get_mesh_from_config(bs_cfg)

    def _mb0_only(batch, seq_len):
      seg = np.zeros((batch, seq_len), dtype=np.int32)
      seg[0::2, :] = DECODING_ACTIVE_SEQUENCE_INDICATOR
      return seg

    def _mb1_only(batch, seq_len):
      seg = np.zeros((batch, seq_len), dtype=np.int32)
      seg[1::2, :] = DECODING_ACTIVE_SEQUENCE_INDICATOR
      return seg

    def _neither(batch, seq_len):
      return np.zeros((batch, seq_len), dtype=np.int32)

    def _both(batch, seq_len):
      return np.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=np.int32)

    with nn_partitioning.axis_rules(bs_cfg.logical_axis_rules), jax.set_mesh(mesh):
      gd_bs, params, state = _init_tiny_ragged_stack(bs_cfg, mesh, length=2, post_norm=False)

      def _make_ref():
        stack = nnx_scan.create_scanned_layers(
            lambda r: _TinyRaggedMoELayer(ref_cfg, mesh, rngs=r, post_norm=False),
            length=2,
            param_scan_axis=ref_cfg.param_scan_axis,
            metadata_axis_name="layers",
            rngs=nnx.Rngs(params=0),
        )
        nnx.pop(stack, nnx.RngState, nnx.RngCount)
        return stack

      gd_ref = nnx.split(nnx.eval_shape(_make_ref), nnx.Param, ...)[0]
      batch, seq_len = bs_cfg.global_batch_size_to_train_on, bs_cfg.max_target_length
      rng_in = np.random.default_rng(13)
      act_sharding = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(
              ("activation_batch", "activation_length", "activation_embed"), mesh, rules=bs_cfg.logical_axis_rules
          ),
      )
      tok_sharding = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(("activation_batch", "activation_length"), mesh, rules=bs_cfg.logical_axis_rules),
      )
      x = jax.device_put(
          jnp.asarray(rng_in.normal(0.0, 1.0, size=(batch, seq_len, bs_cfg.emb_dim)), dtype=jnp.float32), act_sharding
      )
      pos = jax.device_put(jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len)), tok_sharding)

      @jax.jit
      def _fwd_bs(p, seg_ids):
        layers = nnx.merge(gd_bs, p, state, copy=True)
        out = batch_split.apply_layers_with_batch_split(
            layers,
            x,
            seg_ids,
            pos,
            True,
            MODEL_MODE_TRAIN,
            length=2,
            mesh=mesh,
            config=bs_cfg,
            remat_policy=None,
            prevent_cse=False,
            slot=None,
            previous_chunk=None,
        )
        assert out is not None
        inter = nnx.pop(layers, nnx.Intermediate)
        return inter.to_pure_dict() if len(inter) > 0 else {}

      @jax.jit
      def _fwd_ref(p, seg_ids):
        layers = nnx.merge(gd_ref, p, state, copy=True)
        nnx_scan.apply_scanned_layers(
            layers,
            x,
            length=2,
            param_scan_axis=ref_cfg.param_scan_axis,
            apply_fn=lambda lyr, carry: lyr(carry, seg_ids, pos, True, MODEL_MODE_TRAIN)[0],
            remat=True,
        )
        inter = nnx.pop(layers, nnx.Intermediate)
        return inter.to_pure_dict() if len(inter) > 0 else {}

      ov_by_case = {}
      for seg_fn, expected_any in ((_mb0_only, True), (_mb1_only, True), (_neither, False), (_both, True)):
        with self.subTest(case=seg_fn.__name__):
          seg_arr = jax.device_put(jnp.asarray(seg_fn(batch, seq_len), dtype=jnp.int32), tok_sharding)
          inter = _fwd_bs(params, seg_arr)
          ov_vals = bst._find_by_suffix(inter, "moe_has_overflow")  # pylint: disable=protected-access
          self.assertNotEmpty(ov_vals)
          arrs = [np.asarray(v[0] if isinstance(v, tuple) else v) for v in ov_vals]
          self.assertEqual(any(bool(np.any(a)) for a in arrs), expected_any)
          ov_by_case[seg_fn.__name__] = arrs

      # Per-layer/per-shard OR propagation: active both microbatches equals (mb0_only | mb1_only), and ref also overflows.
      for a_both, a0, a1 in zip(ov_by_case["_both"], ov_by_case["_mb0_only"], ov_by_case["_mb1_only"]):
        np.testing.assert_array_equal(a_both, np.logical_or(a0, a1))
      both_seg = jax.device_put(jnp.asarray(_both(batch, seq_len), dtype=jnp.int32), tok_sharding)
      ref_inter = _fwd_ref(params, both_seg)
      ref_ov = bst._find_by_suffix(ref_inter, "moe_has_overflow")  # pylint: disable=protected-access
      self.assertEqual(len(ref_ov), len(ov_by_case["_both"]))
      self.assertTrue(any(bool(np.any(np.asarray(v[0] if isinstance(v, tuple) else v))) for v in ref_ov))

  def test_ragged_unsupported_cases_fall_back_cleanly(self):
    # 1. Switch LB loss with sharded routed sequence -> NotImplementedError in route -> clean fallback.
    seq_sharded_common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "ici_fsdp_parallelism": 2,
        "ici_expert_parallelism": 2,
        "shard_mode": "explicit",
        "load_balance_loss_weight": 0.05,
        "moe_use_megatron_seq_aux_loss": False,
        "logical_axis_rules": [["activation_norm_length_routed", ["fsdp"]]],
    }
    # 2. Batch not sharded over expert in explicit mode -> NotImplementedError in ragged_specs -> clean fallback.
    no_ep_in_tok_common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "ici_fsdp_parallelism": 2,
        "ici_expert_parallelism": 2,
        "shard_mode": "explicit",
        "logical_axis_rules": [
            ["activation_batch", ["data", "fsdp"]],
            ["activation_embed_and_logits_batch", ["data", "fsdp"]],
            ["activation_embed_and_logits_batch_sequence", ["data", "fsdp", "context"]],
            ["activation_embed_and_logits_batch_no_fsdp", ["data"]],
            ["activation_batch_attn", ["data", "fsdp"]],
            ["activation_kv_batch", ["data", "fsdp"]],
            ["activation_batch_moe", ["data", "fsdp"]],
            ["segment_ids_batch", ["data", "fsdp"]],
            ["activation_prefill_kv_batch", ["data", "fsdp"]],
            ["decode_batch", ["data", "fsdp"]],
        ],
    }
    for name, common in (
        ("switch_lb_sharded_seq", seq_sharded_common),
        ("ep_missing_from_tok_axes", no_ep_in_tok_common),
    ):
      with self.subTest(case=name):
        ref_cfg = _tiny_dsv3_ragged_cfg(enable_batch_split=False, **common)
        bs_cfg = _tiny_dsv3_ragged_cfg(enable_batch_split=True, **common)
        ref_loss_aval, ref_grad_avals = bst._trace_loss_and_grads_abstract(ref_cfg)  # pylint: disable=protected-access
        with mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as bs_spy:
          bs_loss_aval, bs_grad_avals = bst._trace_loss_and_grads_abstract(bs_cfg)  # pylint: disable=protected-access
        self.assertEqual(bs_spy.call_count, 0)
        self.assertEqual((bs_loss_aval.shape, bs_loss_aval.dtype), (ref_loss_aval.shape, ref_loss_aval.dtype))
        for r, b in zip(jax.tree_util.tree_leaves(ref_grad_avals), jax.tree_util.tree_leaves(bs_grad_avals)):
          self.assertEqual((b.shape, b.dtype), (r.shape, r.dtype))

  def _make_tiny_inputs(self, cfg, mesh):
    """Builds deterministic `(x, segment_ids, positions)` inputs sharded for `cfg.shard_mode`."""
    batch, seq_len = cfg.global_batch_size_to_train_on, cfg.max_target_length
    rng_in = np.random.default_rng(7)
    x = jnp.asarray(rng_in.normal(0.0, 1.0, size=(batch, seq_len, cfg.emb_dim)), dtype=jnp.float32)
    seg = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len))
    if cfg.shard_mode == ShardMode.EXPLICIT:
      act_sh = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(
              ("activation_batch", "activation_length", "activation_embed"), mesh, rules=cfg.logical_axis_rules
          ),
      )
      tok_sh = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules),
      )
      x = jax.device_put(x, act_sh)
      seg = jax.device_put(seg, tok_sh)
      pos = jax.device_put(pos, tok_sh)
    return x, seg, pos

  def _run_scan_axis_length_parity(self, length: int, scan_axis: int, shard_mode: str, prefetch: bool):
    """Runs tiny homogeneous ragged parity for the given `(length, scan_axis, shard_mode, prefetch)`."""
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "shard_mode": shard_mode,
        "param_scan_axis": scan_axis,
        "ragged_buffer_factor": 2.0,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=prefetch,
        prefetch_fsdp_defer_grad_reduce_scatter=prefetch,
        **common,
    )
    self._assert_tiny_homo_parity(ref_cfg, bs_cfg, length=length, include_scalar_param=True, rtol=5e-4, atol=5e-5)

  # PR coverage: existing `test_dsv3_layers_shard_mode_rbf_prefetch_lb_and_bias_parity` + `batch_split_ragged_test.py`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("1L_axis1_explicit", 1, 1, "explicit", True),
      ("2L_axis0_explicit", 2, 0, "explicit", False),
      ("4L_axis1_explicit_prefetch", 4, 1, "explicit", True),
      ("6L_axis1_auto_ordered", 6, 1, "auto", True),
  )
  def test_residualized_route_and_keep_scan_axis_parity(
      self, length: int, scan_axis: int, shard_mode: str, prefetch: bool
  ):
    """Covers length=1,2,4,6, scan_axis=0,1, auto/explicit, prefetch, and ndim<=scan_axis scalar leaves."""
    self._run_scan_axis_length_parity(length, scan_axis, shard_mode, prefetch)

  # PR coverage: `test_residualized_route_and_keep_scan_axis_parity`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("4L_axis0_auto", 4, 0, "auto", False),
      ("6L_axis1_explicit_ordered", 6, 1, "explicit", True),
      ("6L_axis0_explicit_ordered", 6, 0, "explicit", True),
  )
  def test_residualized_route_and_keep_scan_axis_extended_parity(
      self, length: int, scan_axis: int, shard_mode: str, prefetch: bool
  ):
    self._run_scan_axis_length_parity(length, scan_axis, shard_mode, prefetch)

  # PR coverage: existing `RaggedHomogeneousParityTest` PR parity tests.
  @pytest.mark.scheduled_only
  def test_keep_scan_axis_avoids_param_transpose_on_non_tpu(self):
    """Non-TPU slices `param_scan_axis=1` params in place without moveaxis; TPU retains layer-major moveaxis."""
    cfg = _tiny_dsv3_ragged_cfg(
        1,
        enable_batch_split=True,
        shard_mode="explicit",
        param_scan_axis=1,
        ragged_buffer_factor=2.0,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        routed_bias=True,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      gd, params, state = _init_tiny_ragged_stack(cfg, mesh, length=2, include_scalar_param=True)
      x, seg, pos = self._make_tiny_inputs(cfg, mesh)

      def loss_fn(p, x_in):
        layers = nnx.merge(gd, p, state, copy=True)
        out = batch_split.apply_layers_with_batch_split(
            layers, x_in, seg, pos, True, MODEL_MODE_TRAIN, length=2, mesh=mesh, config=cfg, prevent_cse=False
        )
        return jnp.mean(out[0].astype(jnp.float32) ** 2)

      with mock.patch.object(jnp, "moveaxis", wraps=jnp.moveaxis) as move_spy:
        closed = jax.make_jaxpr(jax.value_and_grad(loss_fn, argnums=(0, 1)))(params, x)
      moved_shapes = [tuple(c.args[0].shape) for c in move_spy.call_args_list if hasattr(c.args[0], "shape")]
      expert_shape = (cfg.num_experts, 2, cfg.emb_dim, cfg.moe_mlp_dim)
      self.assertNotIn(expert_shape, moved_shapes)
      transposed_shapes = [
          tuple(e.invars[0].aval.shape)
          for e in _iter_jaxpr_eqns(closed)
          if e.primitive.name == "transpose" and hasattr(e.invars[0], "aval")
      ]
      self.assertNotIn(expert_shape, transposed_shapes)

      # Verify TPU meshes keep the legacy moveaxis path (`eff_scan_axis == 0`).
      with (
          mock.patch.object(fsdp_prefetch, "is_tpu_mesh", return_value=True),
          mock.patch.object(fsdp_prefetch, "_register_overlap_transform"),
          mock.patch.object(jnp, "moveaxis", wraps=jnp.moveaxis) as tpu_move_spy,
      ):
        jax.eval_shape(jax.value_and_grad(loss_fn, argnums=(0, 1)), params, x)
      tpu_moved = [tuple(c.args[0].shape) for c in tpu_move_spy.call_args_list if hasattr(c.args[0], "shape")]
      self.assertIn(expert_shape, tpu_moved)

  # PR coverage: `batch_split_ragged_test.py::test_packed_dispatch_and_vjp_parity` + existing parity tests.
  @pytest.mark.scheduled_only
  def test_backward_combine_precedes_dispatch_remat_and_r2a_counts(self):
    """Residualized `(w_recv, meta)` decouples combine_bwd before dispatch_remat, drops bwd AG, and uses 10 R2As/L."""
    cfg = _tiny_dsv3_ragged_cfg(
        1,
        enable_batch_split=True,
        shard_mode="explicit",
        param_scan_axis=1,
        ragged_buffer_factor=2.0,
        prefetch_fsdp_weights=False,
        load_balance_loss_weight=0.05,
        routed_bias=True,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      gd, params, state = _init_tiny_ragged_stack(cfg, mesh, length=2)
      x, seg, pos = self._make_tiny_inputs(cfg, mesh)
      bundle_box = {}
      res_lens = []
      call_order = []
      orig_build = batch_split._build_captured_bwd_bundle  # pylint: disable=protected-access
      orig_eval = batch_split._eval_jaxpr_flat  # pylint: disable=protected-access
      orig_fwd = batch_split._custom_vjp_batch_split_pipeline_fwd  # pylint: disable=protected-access
      orig_bwd = batch_split._custom_vjp_batch_split_pipeline_bwd  # pylint: disable=protected-access

      def _build_spy(*a, **kw):
        b = orig_build(*a, **kw)
        bundle_box["b"] = b
        return b

      def _eval_spy(cj, *a):
        b = bundle_box.get("b")
        if b is not None:
          if cj is b.combine_bwd:
            call_order.append("combine_bwd")
          elif cj is b.dispatch_fwd:
            call_order.append("dispatch_fwd")
        return orig_eval(cj, *a)

      def _fwd_spy(*a, **kw):
        out, res = orig_fwd(*a, **kw)
        res_lens.append(len(res[0]))
        return out, res

      def loss_fn(p, x_in):
        layers = nnx.merge(gd, p, state, copy=True)
        out = batch_split.apply_layers_with_batch_split(
            layers, x_in, seg, pos, True, MODEL_MODE_TRAIN, length=2, mesh=mesh, config=cfg, prevent_cse=False
        )
        return jnp.mean(out[0].astype(jnp.float32) ** 2)

      batch_split._custom_vjp_batch_split_pipeline.defvjp(_fwd_spy, orig_bwd)  # pylint: disable=protected-access
      try:
        with (
            mock.patch.object(batch_split, "_build_captured_bwd_bundle", side_effect=_build_spy),
            mock.patch.object(batch_split, "_eval_jaxpr_flat", side_effect=_eval_spy),
        ):
          closed = jax.make_jaxpr(jax.value_and_grad(loss_fn, argnums=(0, 1)))(params, x)
      finally:
        batch_split._custom_vjp_batch_split_pipeline.defvjp(orig_fwd, orig_bwd)  # pylint: disable=protected-access

      bundle = bundle_box["b"]
      self.assertEqual(res_lens, [8])
      self.assertIsNotNone(bundle.route_res_treedef)
      self.assertFalse(bundle.skip_dispatch_remat)
      # Each (layer, mb) pair runs combine_bwd strictly before dispatch_fwd (prologue, L1 B4, L1 B1, L0 B4),
      # so combine_bwd cannot have a data dependency on its paired dispatch_remat.
      self.assertEqual(call_order, ["combine_bwd", "dispatch_fwd"] * 4)
      disp_prims = [e.primitive.name for e in _iter_jaxpr_eqns(bundle.dispatch_fwd)]
      self.assertNotIn("all_gather", disp_prims)
      self.assertEqual(disp_prims.count("ragged_all_to_all"), 1)
      total_r2a = sum(1 for e in _iter_jaxpr_eqns(closed) if e.primitive.name == "ragged_all_to_all")
      self.assertEqual(total_r2a, 20)

      # Also verify RoE keeps its untouched 6-tuple `res_0` and `route_res_treedef is None`.
      roe_cfg = _tiny_dsv3_ragged_cfg(
          1, enable_batch_split=True, use_ring_of_experts=True, shard_mode="explicit", prefetch_fsdp_weights=False
      )
      gd_roe, p_roe, s_roe = _init_tiny_ragged_stack(roe_cfg, mesh, length=1)
      roe_res_lens = []
      roe_box = {}

      def _roe_fwd_spy(*a, **kw):
        res = orig_fwd(*a, **kw)
        roe_res_lens.append(len(res[1][0]))
        return res

      batch_split._custom_vjp_batch_split_pipeline.defvjp(_roe_fwd_spy, orig_bwd)  # pylint: disable=protected-access
      try:
        with mock.patch.object(
            batch_split,
            "_build_captured_bwd_bundle",
            side_effect=lambda *a, **kw: roe_box.setdefault("b", orig_build(*a, **kw)),
        ):
          jax.eval_shape(
              jax.value_and_grad(
                  lambda p: jnp.mean(
                      batch_split.apply_layers_with_batch_split(
                          nnx.merge(gd_roe, p, s_roe, copy=True),
                          x,
                          seg,
                          pos,
                          True,
                          MODEL_MODE_TRAIN,
                          length=1,
                          mesh=mesh,
                          config=roe_cfg,
                          prevent_cse=False,
                      )[0].astype(jnp.float32)
                      ** 2
                  )
              ),
              p_roe,
          )
      finally:
        batch_split._custom_vjp_batch_split_pipeline.defvjp(orig_fwd, orig_bwd)  # pylint: disable=protected-access
      self.assertEqual(roe_res_lens, [6])
      self.assertIsNone(roe_box["b"].route_res_treedef)

  # PR coverage: `batch_split_ragged_test.py::test_packed_dispatch_and_vjp_parity` + existing parity tests.
  @pytest.mark.scheduled_only
  def test_skip_dispatch_remat_when_moe_x_sorted_saved(self):
    """Saving `moe_x_sorted` skips `dispatch_remat` (10 -> 8 R2As/L), DCEs dummy `xv`, and preserves parity."""
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "shard_mode": "explicit",
        "param_scan_axis": 1,
        "ragged_buffer_factor": 2.0,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(enable_batch_split=False, prefetch_fsdp_weights=False, **common)
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    policy = jax.checkpoint_policies.save_only_these_names("moe_x_sorted")
    bundle_box = {}
    disp_calls = [0]
    orig_build = batch_split._build_captured_bwd_bundle  # pylint: disable=protected-access
    orig_eval = batch_split._eval_jaxpr_flat  # pylint: disable=protected-access

    def _build_spy(*a, **kw):
      b = orig_build(*a, **kw)
      bundle_box["b"] = b
      return b

    def _eval_spy(cj, *a):
      b = bundle_box.get("b")
      if b is not None and cj is b.dispatch_fwd:
        disp_calls[0] += 1
      return orig_eval(cj, *a)

    with (
        mock.patch.object(batch_split, "_build_captured_bwd_bundle", side_effect=_build_spy),
        mock.patch.object(batch_split, "_eval_jaxpr_flat", side_effect=_eval_spy),
    ):
      self._assert_tiny_homo_parity(ref_cfg, bs_cfg, length=2, remat_policy=policy)
    bundle = bundle_box["b"]
    self.assertTrue(bundle.skip_dispatch_remat)
    self.assertIsNotNone(bundle.x_val_ag_sds)
    self.assertEqual(disp_calls[0], 0)

    # Confirm 8 R2As/L (16 total for length=2) and that the dummy `xv` broadcast has zero consumers (never in barriers).
    mesh = maxtext_utils.get_mesh_from_config(bs_cfg)
    with nn_partitioning.axis_rules(bs_cfg.logical_axis_rules), jax.set_mesh(mesh):
      gd, params, state = _init_tiny_ragged_stack(bs_cfg, mesh, length=2)
      x, seg, pos = self._make_tiny_inputs(bs_cfg, mesh)

      def loss_fn(p, x_in):
        layers = nnx.merge(gd, p, state, copy=True)
        out = batch_split.apply_layers_with_batch_split(
            layers,
            x_in,
            seg,
            pos,
            True,
            MODEL_MODE_TRAIN,
            length=2,
            mesh=mesh,
            config=bs_cfg,
            remat_policy=policy,
            prevent_cse=False,
        )
        return jnp.mean(out[0].astype(jnp.float32) ** 2)

      closed = jax.make_jaxpr(jax.value_and_grad(loss_fn, argnums=(0, 1)))(params, x)
      eqns = list(_iter_jaxpr_eqns(closed))
      self.assertEqual(sum(1 for e in eqns if e.primitive.name == "ragged_all_to_all"), 16)
      xv_shape = bundle.x_val_ag_sds.shape
      read_ids = {id(v) for e in eqns for v in e.invars} | {id(v) for v in closed.jaxpr.outvars}
      for e in eqns:
        for sub in jax.extend.core.jaxprs_in_params(e.params):
          read_ids.update(id(v) for v in sub.outvars)
      bcast_xv = [
          e for e in eqns if e.primitive.name == "broadcast_in_dim" and tuple(e.outvars[0].aval.shape) == xv_shape
      ]
      for e in bcast_xv:
        self.assertNotIn(id(e.outvars[0]), read_ids)

    # Nested engine (`post_norm=True`) also skips dispatch_remat cleanly with parity.
    inhom_box = {}
    orig_inhom_build = batch_split_inhomogeneous._build_group_bwd_bundle  # pylint: disable=protected-access

    def _inhom_build_spy(*a, **kw):
      res = orig_inhom_build(*a, **kw)
      inhom_box["b"] = res[0]
      return res

    with mock.patch.object(batch_split_inhomogeneous, "_build_group_bwd_bundle", side_effect=_inhom_build_spy):
      (ref_l, ref_g, _), (bs_l, bs_g, _), _, nested_spy = _run_tiny_ragged_stack(
          ref_cfg, bs_cfg, length=2, post_norm=True, remat_policy=policy
      )
    self.assertEqual(nested_spy.call_count, 1)
    self.assertTrue(inhom_box["b"].skip_dispatch_remat)
    np.testing.assert_allclose(bs_l, ref_l, rtol=1e-5, atol=1e-6, equal_nan=False)
    for r, b in zip(jax.tree_util.tree_leaves(ref_g), jax.tree_util.tree_leaves(bs_g)):
      np.testing.assert_allclose(np.asarray(b), np.asarray(r), rtol=5e-4, atol=5e-5, equal_nan=False)

    # Unit guard: require `has_x_scale=False` and `experts_acc_subfn` not reading `invars[0]` (incl. nested jaxprs).
    unused_cj = jax.make_jaxpr(lambda xv, y: y + 1.0)(jnp.zeros((2,)), jnp.zeros((2,)))
    used_cj = jax.make_jaxpr(jax.jit(jnp.add))(jnp.zeros((2,)), jnp.zeros((2,)))
    sf_unused = batch_split._RematSubfn(True, None, None, unused_cj, None, ())  # pylint: disable=protected-access
    sf_used = batch_split._RematSubfn(True, None, None, used_cj, None, ())  # pylint: disable=protected-access
    sds = jax.ShapeDtypeStruct((2,), jnp.float32)
    self.assertTrue(
        batch_split._should_skip_dispatch_remat(  # pylint: disable=protected-access
            ragged_a2a=True, has_x_scale=False, x_val_ag_sample=sds, experts_subfn=sf_unused, experts_acc_subfn=None
        )
    )
    self.assertFalse(
        batch_split._should_skip_dispatch_remat(  # pylint: disable=protected-access
            ragged_a2a=True, has_x_scale=False, x_val_ag_sample=sds, experts_subfn=sf_unused, experts_acc_subfn=sf_used
        )
    )
    self.assertFalse(
        batch_split._should_skip_dispatch_remat(  # pylint: disable=protected-access
            ragged_a2a=True, has_x_scale=True, x_val_ag_sample=sds, experts_subfn=sf_unused, experts_acc_subfn=None
        )
    )
    xs_sds = jax.ShapeDtypeStruct((1, 1, 1), jnp.float32)
    z3 = (jnp.zeros((2,)), jnp.zeros((1, 1, 1)), jnp.zeros((2,)))
    sf_s_unused = batch_split._RematSubfn(  # pylint: disable=protected-access
        True, None, None, jax.make_jaxpr(lambda xv, xs, y: y + 1.0)(*z3), None, ()
    )
    sf_s_reads_xs = batch_split._RematSubfn(  # pylint: disable=protected-access
        True, None, None, jax.make_jaxpr(jax.jit(lambda xv, xs, y: y + xs.reshape(-1)[0]))(*z3), None, ()
    )
    sf_s_nosave = batch_split._RematSubfn(  # pylint: disable=protected-access
        False, None, None, sf_s_unused.bwd_jaxpr, None, ()
    )
    self.assertTrue(
        batch_split._should_skip_dispatch_remat(  # pylint: disable=protected-access
            ragged_a2a=True,
            has_x_scale=True,
            x_val_ag_sample=sds,
            x_scale_ag_sample=xs_sds,
            experts_subfn=sf_s_unused,
            experts_acc_subfn=sf_s_unused,
        )
    )
    self.assertFalse(
        batch_split._should_skip_dispatch_remat(  # pylint: disable=protected-access
            ragged_a2a=True,
            has_x_scale=True,
            x_val_ag_sample=sds,
            x_scale_ag_sample=(xs_sds, xs_sds),
            experts_subfn=sf_s_unused,
            experts_acc_subfn=None,
        )
    )
    self.assertFalse(
        batch_split._should_skip_dispatch_remat(  # pylint: disable=protected-access
            ragged_a2a=True,
            has_x_scale=True,
            x_val_ag_sample=sds,
            x_scale_ag_sample=xs_sds,
            experts_subfn=sf_s_reads_xs,
            experts_acc_subfn=None,
        )
    )
    self.assertFalse(
        batch_split._should_skip_dispatch_remat(  # pylint: disable=protected-access
            ragged_a2a=True,
            has_x_scale=True,
            x_val_ag_sample=sds,
            x_scale_ag_sample=xs_sds,
            experts_subfn=sf_s_unused,
            experts_acc_subfn=sf_s_reads_xs,
        )
    )
    self.assertFalse(
        batch_split._should_skip_dispatch_remat(  # pylint: disable=protected-access
            ragged_a2a=True,
            has_x_scale=True,
            x_val_ag_sample=sds,
            x_scale_ag_sample=xs_sds,
            experts_subfn=sf_s_nosave,
            experts_acc_subfn=None,
        )
    )

  # PR coverage: `batch_split_ragged_test.py::test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  def test_deferred_combine_bwd_dequant_parity(self):
    """Fixed-scale ragged `combine_bwd` enables `has_deferred_combine_bwd` and matches eager dequant in both engines."""
    cfg = _tiny_dsv3_ragged_cfg(
        1,
        enable_batch_split=True,
        shard_mode="explicit",
        ragged_buffer_factor=-1.0,
        prefetch_fsdp_weights=False,
        moe_quantize_combine_bwd_method="fixed,16.0",
    )
    orig_cb = batch_split_ragged.combine_bwd

    def _make_cap(orig, is_nested, target_box):
      def _cap(*a, **kw):
        ret = orig(*a, **kw)
        target_box["b"] = ret[0] if is_nested else ret
        return ret

      return _cap

    for post_norm in (False, True):
      with self.subTest(post_norm=post_norm):
        box = {}
        target_mod = batch_split_inhomogeneous if post_norm else batch_split
        target_name = "_build_group_bwd_bundle" if post_norm else "_build_captured_bwd_bundle"
        orig_builder = getattr(target_mod, target_name)

        with mock.patch.object(target_mod, target_name, side_effect=_make_cap(orig_builder, post_norm, box)):
          _, def_res, _, _ = _run_tiny_ragged_stack(cfg, cfg, length=2, post_norm=post_norm, run_ref=False)
        self.assertTrue(box["b"].has_deferred_combine_bwd)
        self.assertEqual(box["b"].combine_bwd.out_avals[0].dtype, jnp.float8_e5m2)

        def _eager_cb(m, g_out, ref, rag, *, defer_dequant=False):
          del defer_dequant
          return orig_cb(m, g_out, ref, rag)

        with mock.patch.object(batch_split_ragged, "combine_bwd", side_effect=_eager_cb):
          _, eager_res, _, _ = _run_tiny_ragged_stack(cfg, cfg, length=2, post_norm=post_norm, run_ref=False)
        np.testing.assert_allclose(def_res[0], eager_res[0], rtol=1e-5, atol=1e-6, equal_nan=False)
        for d_g, e_g in zip(jax.tree_util.tree_leaves(def_res[1]), jax.tree_util.tree_leaves(eager_res[1])):
          np.testing.assert_allclose(np.asarray(d_g), np.asarray(e_g), rtol=1e-5, atol=1e-6, equal_nan=False)

  @staticmethod
  def _eager_fast_wire_patches():
    """Returns context managers forcing eager dispatch/combine_bwd dequant and unquantized combine input."""
    orig_disp = batch_split_ragged.dispatch
    orig_comb = batch_split_ragged.combine
    orig_cb = batch_split_ragged.combine_bwd

    def _eager_disp(*a, defer_dequant=False, **kw):
      del defer_dequant
      return orig_disp(*a, **kw)

    def _eager_comb(*a, prequantized=False, **kw):
      del prequantized
      return orig_comb(*a, **kw)

    def _eager_cb(m, g_out, ref, rag, *, defer_dequant=False):
      del defer_dequant
      return orig_cb(m, g_out, ref, rag, defer_dequant=False)

    return (
        mock.patch.object(batch_split_ragged, "dispatch", side_effect=_eager_disp),
        mock.patch.object(batch_split_ragged, "combine", side_effect=_eager_comb),
        mock.patch.object(batch_split_ragged, "combine_bwd", side_effect=_eager_cb),
        mock.patch.object(batch_split_ragged, "quantize_combine_input", side_effect=lambda m, y, ref: y),
    )

  def _assert_finite_close(self, got_loss, got_grads, ref_loss, ref_grads, *, rtol: float, atol: float):
    """Asserts scalar loss and every gradient leaf are finite and match reference without NaNs."""
    self.assertTrue(np.all(np.isfinite(got_loss)), f"non-finite loss: {got_loss}")
    np.testing.assert_allclose(got_loss, ref_loss, rtol=rtol, atol=atol, equal_nan=False)
    for g, r in zip(jax.tree_util.tree_leaves(got_grads), jax.tree_util.tree_leaves(ref_grads)):
      ga, ra = np.asarray(g), np.asarray(r)
      self.assertTrue(np.all(np.isfinite(ga)), f"non-finite grad leaf of shape {ga.shape}")
      np.testing.assert_allclose(ga, ra, rtol=rtol, atol=atol, equal_nan=False)

  @staticmethod
  def _make_poison_empty(fill_byte: int, recorded: list):
    """Returns a `jax.lax.empty` mock filling every byte with `fill_byte` and logging `(shape, dtype)`."""
    uint_for_size = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}

    def _poison(shape, dtype=jnp.float32, **kwargs):
      dt = jnp.dtype(dtype)
      recorded.append((tuple(shape), dt))
      u_dt = uint_for_size[dt.itemsize]
      pattern = 0
      for _ in range(dt.itemsize):
        pattern = (pattern << 8) | fill_byte
      out_sh = kwargs.get("out_sharding")
      if out_sh is not None:
        raw = jnp.full(shape, pattern, dtype=u_dt, out_sharding=out_sh)
      else:
        raw = jnp.full(shape, pattern, dtype=u_dt)
      return jax.lax.bitcast_convert_type(raw, dt)

    return _poison

  # PR coverage: `batch_split_ragged_test.py::test_packed_dispatch_and_vjp_parity` and `test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("homo_explicit", False, "explicit"),
      ("inhom_explicit", True, "explicit"),
      ("homo_auto", False, "auto"),
  )
  def test_deferred_dispatch_and_prequant_combine_parity(self, post_norm: bool, shard_mode: str):
    """Fixed-scale ragged dispatch `defer_dequant` and combine pre-quant preserve parity and carry FP8."""
    cfg = _tiny_dsv3_ragged_cfg(
        1,
        enable_batch_split=True,
        shard_mode=shard_mode,
        ragged_buffer_factor=2.0,
        prefetch_fsdp_weights=False,
        moe_quantize_dispatch_fwd_method="fixed,8.0",
        moe_quantize_combine_fwd_method="fixed,8.0",
        moe_quantize_combine_bwd_method="fixed,16.0",
        moe_quantize_dispatch_bwd_method="fixed,16.0",
    )
    target_mod = batch_split_inhomogeneous if post_norm else batch_split
    target_name = "_build_group_bwd_bundle" if post_norm else "_build_captured_bwd_bundle"
    orig_builder = getattr(target_mod, target_name)
    orig_comb = batch_split_ragged.combine
    fast_box, eager_box, comb_calls = {}, {}, []

    def _cap(box):
      def _fn(*a, **kw):
        ret = orig_builder(*a, **kw)
        box["b"] = ret[0] if post_norm else ret
        if post_norm:
          box["sds"] = ret[1]
        return ret

      return _fn

    def _comb_spy(m, y_recv, moe_inputs_ref, route_ag, **kw):
      comb_calls.append((kw.get("prequantized", False), y_recv.dtype))
      return orig_comb(m, y_recv, moe_inputs_ref, route_ag, **kw)

    with (
        mock.patch.object(target_mod, target_name, side_effect=_cap(fast_box)),
        mock.patch.object(batch_split_ragged, "combine", side_effect=_comb_spy),
    ):
      _, fast_res, _, _ = _run_tiny_ragged_stack(cfg, cfg, length=2, post_norm=post_norm, run_ref=False)

    b = fast_box["b"]
    self.assertTrue(b.has_x_scale)
    self.assertTrue(b.has_deferred_combine_bwd)
    self.assertEqual(b.dispatch_fwd.out_avals[0].dtype, jnp.float8_e4m3fn)
    self.assertEqual(b.dispatch_fwd.out_avals[1].dtype, jnp.float32)
    self.assertEqual(b.dispatch_fwd.out_avals[1].shape[1:], (1, 1))
    self.assertNotEmpty(comb_calls)
    for pq, dt in comb_calls:
      self.assertTrue(pq)
      self.assertEqual(dt, jnp.float8_e4m3fn)
    if post_norm:
      self.assertEqual(fast_box["sds"][0].dtype, jnp.float8_e4m3fn)
    self.assertGreater(float(np.max(np.abs(np.asarray(fast_res[1][1])))), 0.0)

    p_d, p_c, p_cb, p_q = self._eager_fast_wire_patches()
    with mock.patch.object(target_mod, target_name, side_effect=_cap(eager_box)), p_d, p_c, p_cb, p_q:
      _, eager_res, _, _ = _run_tiny_ragged_stack(cfg, cfg, length=2, post_norm=post_norm, run_ref=False)
    self.assertEqual(len(b.experts_subfn.saved_sds), len(eager_box["b"].experts_subfn.saved_sds))
    self._assert_finite_close(fast_res[0], fast_res[1], eager_res[0], eager_res[1], rtol=1e-5, atol=1e-6)

  # PR coverage: `batch_split_ragged_test.py::test_packed_dispatch_and_vjp_parity` and `test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  def test_deferred_dispatch_and_prequant_combine_ep4_bf16_pf(self):
    """EP=4 FSDP=1 bf16/f32 carries FP8 across barriers/scan, uses `empty` on dispatch/comb_bwd, keeps bf16 grads."""
    cfg = _tiny_dsv3_ragged_cfg(
        3,
        first_num_dense_layers=0,
        num_experts=8,
        num_experts_per_tok=2,
        n_routing_groups=2,
        topk_routing_group=1,
        ici_data_parallelism=-1,
        ici_fsdp_parallelism=1,
        ici_expert_parallelism=4,
        per_device_batch_size=2,
        dtype="bfloat16",
        weight_dtype="float32",
        shard_mode="explicit",
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        ragged_buffer_factor=2.0,
        check_vma=False,
        moe_quantize_dispatch_fwd_method="fixed,8.0",
        moe_quantize_combine_fwd_method="fixed,8.0",
        moe_quantize_combine_bwd_method="fixed,16.0",
        moe_quantize_dispatch_bwd_method="fixed,16.0",
    )
    box, comb_calls = {}, []
    orig_build = batch_split._build_captured_bwd_bundle  # pylint: disable=protected-access
    orig_comb = batch_split_ragged.combine

    def _b_spy(*a, **kw):
      res = orig_build(*a, **kw)
      box["b"] = res
      return res

    def _c_spy(m, y_recv, moe_inputs_ref, route_ag, **kw):
      comb_calls.append((kw.get("prequantized", False), y_recv.dtype))
      return orig_comb(m, y_recv, moe_inputs_ref, route_ag, **kw)

    with (
        mock.patch.object(batch_split, "_build_captured_bwd_bundle", side_effect=_b_spy),
        mock.patch.object(batch_split_ragged, "combine", side_effect=_c_spy),
    ):
      f_loss, f_grads, _, f_jpr = _run_ep_dedup_stack(cfg, length=3, use_bs=True, trace_jaxpr=True)

    b = box["b"]
    self.assertTrue(b.has_x_scale)
    self.assertTrue(b.has_deferred_combine_bwd)
    self.assertEqual(b.dispatch_fwd.out_avals[0].dtype, jnp.float8_e4m3fn)
    self.assertNotEmpty(comb_calls)
    self.assertTrue(all(pq and dt == jnp.float8_e4m3fn for pq, dt in comb_calls))

    eqns = list(_iter_jaxpr_eqns(f_jpr))
    barrier_f8 = [
        v
        for e in eqns
        if e.primitive.name == "optimization_barrier"
        for v in e.outvars
        if v.aval.dtype == jnp.float8_e4m3fn
    ]
    self.assertNotEmpty(barrier_f8)
    scan_f8_carry = []
    for e in eqns:
      if e.primitive.name == "scan" and not e.params.get("reverse", False):
        if "ft_out" in e.params:
          n_carry = sum(x is None for x in e.params["ft_out"])
        else:
          n_carry = e.params["num_carry"]
        scan_f8_carry.extend(v for v in e.outvars[:n_carry] if v.aval.dtype == jnp.float8_e4m3fn)
    self.assertNotEmpty(scan_f8_carry)
    # `dispatch_bwd` takes unquantized bf16 `g_x_val_ag` so STE avoids FP8 underflow on small gradients.
    xv_shape = b.dispatch_fwd.out_avals[0].shape
    self.assertTrue(
        any(a.shape == xv_shape and a.dtype == jnp.bfloat16 for a in b.dispatch_bwd.in_avals),
        f"Expected bf16 g_x_val_ag of shape {xv_shape} in dispatch_bwd.in_avals",
    )
    # Unpatched dispatch (fwd & remat) and combine_bwd receive buffers are allocated via `empty`, not zero-broadcast.
    for cj in (b.dispatch_fwd, b.combine_bwd):
      cj_eqns = list(_iter_jaxpr_eqns(cj))
      producer = {id(v): e.primitive.name for e in cj_eqns for v in e.outvars}
      r2a_bufs = [e.invars[1] for e in cj_eqns if e.primitive.name == "ragged_all_to_all"]
      self.assertNotEmpty(r2a_bufs)
      for buf in r2a_bufs:
        self.assertEqual(producer.get(id(buf)), "empty")
    all_producers = {id(v): e.primitive.name for e in eqns for v in e.outvars}
    empty_r2a = sum(
        1 for e in eqns if e.primitive.name == "ragged_all_to_all" and all_producers.get(id(e.invars[1])) == "empty"
    )
    self.assertGreaterEqual(empty_r2a, 3)
    self.assertGreater(float(np.max(np.abs(np.asarray(f_grads[1])))), 0.0)

    p_d, p_c, p_cb, p_q = self._eager_fast_wire_patches()
    with p_d, p_c, p_cb, p_q:
      e_loss, e_grads, _, _ = _run_ep_dedup_stack(cfg, length=3, use_bs=True, trace_jaxpr=False)
    self._assert_finite_close(f_loss, f_grads, e_loss, e_grads, rtol=1e-4, atol=1e-4)

  # PR coverage: `batch_split_ragged_test.py::test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(("homo", False), ("inhom", True))
  def test_skip_dispatch_remat_with_deferred_dispatch_dequant(self, post_norm: bool):
    """Saving `moe_x_sorted` still skips `dispatch_remat` with `has_x_scale=True` and DCEs dummy `xv`/`xs`."""
    cfg = _tiny_dsv3_ragged_cfg(
        1,
        enable_batch_split=True,
        shard_mode="explicit",
        ragged_buffer_factor=2.0,
        prefetch_fsdp_weights=False,
        moe_quantize_dispatch_fwd_method="fixed,8.0",
        moe_quantize_combine_fwd_method="fixed,8.0",
        moe_quantize_combine_bwd_method="fixed,16.0",
    )
    policy = jax.checkpoint_policies.save_only_these_names("moe_x_sorted")
    target_mod = batch_split_inhomogeneous if post_norm else batch_split
    target_name = "_build_group_bwd_bundle" if post_norm else "_build_captured_bwd_bundle"
    orig_builder = getattr(target_mod, target_name)
    orig_eval = batch_split._eval_jaxpr_flat  # pylint: disable=protected-access
    box, eager_box, disp_calls = {}, {}, [0]

    def _cap(dst):
      def _fn(*a, **kw):
        ret = orig_builder(*a, **kw)
        dst["b"] = ret[0] if post_norm else ret
        return ret

      return _fn

    def _eval_spy(cj, *a):
      b = box.get("b")
      if b is not None and cj is b.dispatch_fwd:
        disp_calls[0] += 1
      return orig_eval(cj, *a)

    with (
        mock.patch.object(target_mod, target_name, side_effect=_cap(box)),
        mock.patch.object(batch_split, "_eval_jaxpr_flat", side_effect=_eval_spy),
    ):
      _, fast_res, _, _ = _run_tiny_ragged_stack(
          cfg, cfg, length=2, post_norm=post_norm, remat_policy=policy, run_ref=False
      )

    b = box["b"]
    self.assertTrue(b.has_x_scale)
    self.assertTrue(b.skip_dispatch_remat)
    self.assertEqual(b.x_val_ag_sds.dtype, jnp.float8_e4m3fn)
    self.assertEqual(b.x_scale_ag_sds.dtype, jnp.float32)
    self.assertEqual(disp_calls[0], 0)

    p_d, p_c, p_cb, p_q = self._eager_fast_wire_patches()
    with mock.patch.object(target_mod, target_name, side_effect=_cap(eager_box)), p_d, p_c, p_cb, p_q:
      _, eager_res, _, _ = _run_tiny_ragged_stack(
          cfg, cfg, length=2, post_norm=post_norm, remat_policy=policy, run_ref=False
      )
    self.assertEqual(len(b.experts_subfn.saved_sds), len(eager_box["b"].experts_subfn.saved_sds))
    self._assert_finite_close(fast_res[0], fast_res[1], eager_res[0], eager_res[1], rtol=1e-5, atol=1e-6)

    if not post_norm:
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
        gd, params, state = _init_tiny_ragged_stack(cfg, mesh, length=2)
        x, seg, pos = self._make_tiny_inputs(cfg, mesh)

        def loss_fn(p, x_in):
          layers = nnx.merge(gd, p, state, copy=True)
          out = batch_split.apply_layers_with_batch_split(
              layers,
              x_in,
              seg,
              pos,
              True,
              MODEL_MODE_TRAIN,
              length=2,
              mesh=mesh,
              config=cfg,
              remat_policy=policy,
              prevent_cse=False,
          )
          return jnp.mean(out[0].astype(jnp.float32) ** 2)

        closed = jax.make_jaxpr(jax.value_and_grad(loss_fn, argnums=(0, 1)))(params, x)
        eqns = list(_iter_jaxpr_eqns(closed))
        self.assertEqual(sum(1 for e in eqns if e.primitive.name == "ragged_all_to_all"), 16)
        read_ids = {id(v) for e in eqns for v in e.invars} | {id(v) for v in closed.jaxpr.outvars}
        for e in eqns:
          for sub in jax.extend.core.jaxprs_in_params(e.params):
            read_ids.update(id(v) for v in sub.outvars)
        for sds in (b.x_val_ag_sds, b.x_scale_ag_sds):
          zero_bcasts = [
              e
              for e in eqns
              if e.primitive.name == "broadcast_in_dim"
              and tuple(e.outvars[0].aval.shape) == sds.shape
              and e.outvars[0].aval.dtype == sds.dtype
              and isinstance(e.invars[0], jax.extend.core.Literal)
              and float(e.invars[0].val) == 0.0
          ]
          unread = [e for e in zero_bcasts if id(e.outvars[0]) not in read_ids]
          # 2 layers x 2 microbatches = 4 synthesized dummy dispatch inputs, all unread (DCE'd).
          self.assertLen(unread, 4, f"Expected 4 unread dummy zero broadcasts for {sds}, got {len(unread)}")
          if sds is b.x_val_ag_sds:
            self.assertLen(zero_bcasts, 4)
          else:
            # Any remaining `(T, 1, 1)` zero broadcast is the zero `g_xs` cotangent discarded after `_phase_barrier`.
            for vid in (id(e.outvars[0]) for e in zero_bcasts if id(e.outvars[0]) in read_ids):
              consumers = [c for c in eqns if any(id(v) == vid for v in c.invars)]
              self.assertTrue(all(c.primitive.name == "optimization_barrier" for c in consumers))
              barrier_outs = [ov for c in consumers for iv, ov in zip(c.invars, c.outvars) if id(iv) == vid]
              self.assertTrue(all(id(ov) not in read_ids for ov in barrier_outs), barrier_outs)

  # PR coverage: `batch_split_ragged_test.py::test_packed_dispatch_and_vjp_parity` and `test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(("homo_ep4_bf16_pf", False), ("inhom_explicit", True))
  def test_fast_wire_nan_poisoned_empty_e2e(self, post_norm: bool):
    """Poisoning `jax.lax.empty` with `0xFF`/`0x7F` matches `0x00` bit-for-bit end-to-end."""
    if not post_norm:
      cfg = _tiny_dsv3_ragged_cfg(
          2,
          first_num_dense_layers=0,
          num_experts=8,
          num_experts_per_tok=2,
          n_routing_groups=2,
          topk_routing_group=1,
          ici_data_parallelism=-1,
          ici_fsdp_parallelism=1,
          ici_expert_parallelism=4,
          per_device_batch_size=2,
          dtype="bfloat16",
          weight_dtype="float32",
          shard_mode="explicit",
          enable_batch_split=True,
          prefetch_fsdp_weights=True,
          prefetch_fsdp_defer_grad_reduce_scatter=True,
          ragged_buffer_factor=2.0,
          check_vma=False,
          moe_quantize_dispatch_fwd_method="fixed,8.0",
          moe_quantize_combine_fwd_method="fixed,8.0",
          moe_quantize_combine_bwd_method="fixed,16.0",
          moe_quantize_dispatch_bwd_method="fixed,16.0",
      )
    else:
      cfg = _tiny_dsv3_ragged_cfg(
          1,
          enable_batch_split=True,
          shard_mode="explicit",
          ragged_buffer_factor=2.0,
          prefetch_fsdp_weights=False,
          moe_quantize_dispatch_fwd_method="fixed,8.0",
          moe_quantize_combine_fwd_method="fixed,8.0",
          moe_quantize_combine_bwd_method="fixed,16.0",
          moe_quantize_dispatch_bwd_method="fixed,16.0",
      )

    def _run_with_byte(fill_byte: int):
      rec = []
      with mock.patch.object(jax.lax, "empty", side_effect=self._make_poison_empty(fill_byte, rec)):
        if not post_norm:
          loss, grads, _, _ = _run_ep_dedup_stack(cfg, length=2, use_bs=True, trace_jaxpr=False)
        else:
          _, (loss, grads, _), _, _ = _run_tiny_ragged_stack(cfg, cfg, length=2, post_norm=True, run_ref=False)
      return loss, grads, rec

    ref_l, ref_g, ref_rec = _run_with_byte(0x00)
    self.assertGreaterEqual(len(ref_rec), 3)
    self.assertTrue(any(dt == jnp.float8_e5m2 for _, dt in ref_rec))
    self.assertTrue(any(dt in (jnp.float8_e4m3fn, jnp.uint8, jnp.uint16) for _, dt in ref_rec))
    self.assertGreater(float(np.max(np.abs(np.asarray(ref_g[1])))), 0.0)

    for fill_byte in (0xFF, 0x7F):
      got_l, got_g, got_rec = _run_with_byte(fill_byte)
      self.assertEqual(len(got_rec), len(ref_rec))
      self._assert_finite_close(got_l, got_g, ref_l, ref_g, rtol=0.0, atol=0.0)

  # PR coverage: `batch_split_ragged_test.py` fast-wire primitive tests + existing parity tests.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(("rowwise", 2, "rowwise", "rowwise"), ("ep1", 1, "fixed,8.0", "fixed,16.0"))
  def test_fast_wire_rowwise_and_ep1_noop(self, ep: int, fwd_m: str, bwd_m: str):
    """`rowwise` and `ep=1` keep `has_x_scale=False` and unquantized `combine` input, matching eager."""
    cfg = _tiny_dsv3_ragged_cfg(
        1,
        enable_batch_split=True,
        shard_mode="explicit",
        ici_data_parallelism=-1,
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=ep,
        ragged_buffer_factor=2.0 if ep > 1 else -1.0,
        prefetch_fsdp_weights=False,
        moe_quantize_dispatch_fwd_method=fwd_m,
        moe_quantize_combine_fwd_method=fwd_m,
        moe_quantize_combine_bwd_method=bwd_m,
        moe_quantize_dispatch_bwd_method=bwd_m,
    )
    box, comb_dtypes = {}, []
    orig_build = batch_split._build_captured_bwd_bundle  # pylint: disable=protected-access
    orig_comb = batch_split_ragged.combine

    def _cap(*a, **kw):
      res = orig_build(*a, **kw)
      box["b"] = res
      return res

    def _c_spy(m, y_recv, moe_inputs_ref, route_ag, **kw):
      self.assertTrue(kw.get("prequantized", False))
      comb_dtypes.append(y_recv.dtype)
      return orig_comb(m, y_recv, moe_inputs_ref, route_ag, **kw)

    with (
        mock.patch.object(batch_split, "_build_captured_bwd_bundle", side_effect=_cap),
        mock.patch.object(batch_split_ragged, "combine", side_effect=_c_spy),
    ):
      _, fast_res, _, _ = _run_tiny_ragged_stack(cfg, cfg, length=2, post_norm=False, run_ref=False)

    self.assertFalse(box["b"].has_x_scale)
    self.assertFalse(box["b"].has_deferred_combine_bwd)
    self.assertNotEmpty(comb_dtypes)
    self.assertTrue(all(dt == jnp.float32 for dt in comb_dtypes), comb_dtypes)

    p_d, p_c, p_cb, p_q = self._eager_fast_wire_patches()
    with p_d, p_c, p_cb, p_q:
      _, eager_res, _, _ = _run_tiny_ragged_stack(cfg, cfg, length=2, post_norm=False, run_ref=False)
    self._assert_finite_close(fast_res[0], fast_res[1], eager_res[0], eager_res[1], rtol=1e-5, atol=1e-6)

  # PR coverage: `fsdp_prefetch_test.py::test_with_memory_kind_avoids_replicated_constraint_on_auto_and_mixed_meshes`.
  @pytest.mark.scheduled_only
  def test_offload_layer_inputs_gated_on_custom_remat_policy(self):
    """`decoder_layer_input='offload'` applies only for `remat_policy='custom'` (or omitted on test stubs)."""
    fn = batch_split._should_offload_layer_inputs  # pylint: disable=protected-access
    self.assertTrue(fn(types.SimpleNamespace(decoder_layer_input="offload", remat_policy="custom")))
    self.assertTrue(fn(types.SimpleNamespace(decoder_layer_input="offload")))
    self.assertFalse(fn(types.SimpleNamespace(decoder_layer_input="offload", remat_policy="full")))
    self.assertFalse(fn(types.SimpleNamespace(decoder_layer_input="offload", remat_policy=None)))
    self.assertFalse(fn(types.SimpleNamespace(decoder_layer_input="device", remat_policy="custom")))

    cfg = _tiny_dsv3_ragged_cfg(
        1, enable_batch_split=True, shard_mode="explicit", remat_policy="full", decoder_layer_input="offload"
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      for post_norm in (False, True):
        gd, params, state = _init_tiny_ragged_stack(cfg, mesh, length=1, post_norm=post_norm)
        x, seg, pos = self._make_tiny_inputs(cfg, mesh)

        def _eval_fn(p, _gd=gd, _state=state, _x=x, _seg=seg, _pos=pos):
          return batch_split.apply_layers_with_batch_split(
              nnx.merge(_gd, p, _state, copy=True),
              _x,
              _seg,
              _pos,
              True,
              MODEL_MODE_TRAIN,
              length=1,
              mesh=mesh,
              config=cfg,
          )[0]

        with (
            mock.patch.object(
                batch_split,
                "_custom_vjp_batch_split_pipeline",
                wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
            ) as h_spy,
            mock.patch.object(
                batch_split_inhomogeneous,
                "_custom_vjp_nested_batch_split",
                wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
            ) as n_spy,
        ):
          jax.eval_shape(_eval_fn, params)
        if post_norm:
          self.assertFalse(any(c.offload_layer_inputs for c in n_spy.call_args.args[10]))
        else:
          self.assertFalse(h_spy.call_args.args[10].offload_layer_inputs)

      # With `remat_policy='custom'`, offload engages and traces cleanly through `offload_mid` (length=6) and nested.
      off_cfg = _tiny_dsv3_ragged_cfg(
          1, enable_batch_split=True, shard_mode="explicit", remat_policy="custom", decoder_layer_input="offload"
      )
      for post_norm, n_layers in ((False, 6), (True, 2)):
        gd_o, p_o, s_o = _init_tiny_ragged_stack(off_cfg, mesh, length=n_layers, post_norm=post_norm)
        x_o, seg_o, pos_o = self._make_tiny_inputs(off_cfg, mesh)

        def _off_loss(p, _gd=gd_o, _s=s_o, _x=x_o, _seg=seg_o, _pos=pos_o, _n=n_layers):
          out = batch_split.apply_layers_with_batch_split(
              nnx.merge(_gd, p, _s, copy=True),
              _x,
              _seg,
              _pos,
              True,
              MODEL_MODE_TRAIN,
              length=_n,
              mesh=mesh,
              config=off_cfg,
              prevent_cse=False,
          )
          return jnp.mean(out[0].astype(jnp.float32) ** 2)

        with (
            mock.patch.object(
                batch_split,
                "_custom_vjp_batch_split_pipeline",
                wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
            ) as h_spy,
            mock.patch.object(
                batch_split_inhomogeneous,
                "_custom_vjp_nested_batch_split",
                wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
            ) as n_spy,
        ):
          jax.eval_shape(jax.value_and_grad(_off_loss), p_o)
        if post_norm:
          self.assertTrue(all(c.offload_layer_inputs for c in n_spy.call_args.args[10]))
        else:
          self.assertTrue(h_spy.call_args.args[10].offload_layer_inputs)

  # PR coverage: `fsdp_prefetch_test.py::test_is_tpu_mesh`.
  @pytest.mark.scheduled_only
  def test_layout_pins_and_sc_padding_gated_on_tpu_mesh(self):
    """TPU layout pins and SparseCore minor-dim padding are skipped when `is_tpu_mesh` is False."""
    cfg = _tiny_dsv3_ragged_cfg(1, shard_mode="explicit")
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    P = jax.sharding.PartitionSpec  # pylint: disable=invalid-name
    active_batch = tuple(ax for ax in ("data", "fsdp", "expert") if mesh.shape.get(ax, 1) > 1)
    unred = jax.sharding.NamedSharding(mesh, P(None, None, unreduced=frozenset(active_batch)))
    g_fsdp = jax.ShapeDtypeStruct((16, 100), jnp.bfloat16, sharding=unred)
    for is_tpu in (False, True):
      with (
          jax.set_mesh(mesh),
          mock.patch.object(fsdp_prefetch, "is_tpu_mesh", return_value=is_tpu),
          mock.patch.object(
              fsdp_prefetch, "_pin_scatter_dim_major", wraps=fsdp_prefetch._pin_scatter_dim_major  # pylint: disable=protected-access
          ) as pin_spy,
          mock.patch.object(
              fsdp_prefetch, "_sc_rs_padded_minor_size", wraps=fsdp_prefetch._sc_rs_padded_minor_size  # pylint: disable=protected-access
          ) as pad_spy,
      ):
        jax.eval_shape(
            lambda g: batch_split._batch_split_fsdp_reduce_scatter(  # pylint: disable=protected-access
                g, mesh, P("fsdp", None), P(None, None), pad_minor=True, sparse_core_id=None
            ),
            g_fsdp,
        )
      self.assertEqual(pin_spy.called, is_tpu)
      self.assertEqual(pad_spy.called, is_tpu)

    bs_cfg = _tiny_dsv3_ragged_cfg(
        1,
        enable_batch_split=True,
        shard_mode="explicit",
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
    )
    with nn_partitioning.axis_rules(bs_cfg.logical_axis_rules), jax.set_mesh(mesh):
      for post_norm in (False, True):
        gd, params, state = _init_tiny_ragged_stack(bs_cfg, mesh, length=1, post_norm=post_norm)
        x, seg, pos = self._make_tiny_inputs(bs_cfg, mesh)

        def _pin_loss(p, _gd=gd, _state=state, _x=x, _seg=seg, _pos=pos):
          out = batch_split.apply_layers_with_batch_split(
              nnx.merge(_gd, p, _state, copy=True),
              _x,
              _seg,
              _pos,
              True,
              MODEL_MODE_TRAIN,
              length=1,
              mesh=mesh,
              config=bs_cfg,
              prevent_cse=False,
          )
          return jnp.mean(out[0].astype(jnp.float32) ** 2)

        for is_tpu in (False, True):
          with (
              mock.patch.object(fsdp_prefetch, "is_tpu_mesh", return_value=is_tpu),
              mock.patch.object(fsdp_prefetch, "_register_overlap_transform"),
              mock.patch.object(
                  fsdp_prefetch, "_needs_minor_dim_layout_pin", wraps=fsdp_prefetch._needs_minor_dim_layout_pin  # pylint: disable=protected-access
              ) as minor_spy,
              mock.patch.object(
                  fsdp_prefetch, "_pin_scatter_dim_major", wraps=fsdp_prefetch._pin_scatter_dim_major  # pylint: disable=protected-access
              ) as pin_spy,
          ):
            jax.eval_shape(jax.value_and_grad(_pin_loss), params)
          self.assertEqual(minor_spy.called, is_tpu)
          self.assertEqual(pin_spy.called, is_tpu)

  @classmethod
  def tearDownClass(cls):
    jax.clear_caches()
    super().tearDownClass()


class RaggedInhomogeneousParityTest(parameterized.TestCase):
  """Verifies inhomogeneous ragged batch-split parity and shape-mismatch fallback."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires at least 4 simulated CPU devices, got {jax.device_count()}")

  def _assert_inhom_parity(
      self,
      ref_cfg,
      bs_cfg,
      *,
      expected_sizes: tuple[int, ...],
      expected_length: int,
      rtol: float = 1e-3,
      atol: float = 3e-4,
  ):
    """Runs ragged inhomogeneous reference vs batch-split forward+backward and checks parity."""
    ref_loss, ref_grads, ref_inter, reused = bsit._cached_ref_run(ref_cfg)  # pylint: disable=protected-access
    with (
        mock.patch.object(
            batch_split_inhomogeneous,
            "_custom_vjp_nested_batch_split",
            wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
        ) as nested_spy,
        mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as homo_spy,
    ):
      bs_loss, bs_grads, bs_inter = bsit._run_loss_and_grads(bs_cfg, reused=reused)  # pylint: disable=protected-access

    self.assertEqual(nested_spy.call_count, 1, "Nested batch-split pipeline did not engage.")
    self.assertEqual(homo_spy.call_count, 0)
    self.assertEqual(nested_spy.call_args.args[11], expected_sizes)
    self.assertEqual(nested_spy.call_args.args[9], expected_length)
    self.assertTrue(all(c.ragged_a2a for c in nested_spy.call_args.args[10]))

    np.testing.assert_allclose(bs_loss, ref_loss, rtol=1e-5, atol=1e-6)
    ref_items, ref_def = jax.tree_util.tree_flatten_with_path(ref_grads)
    bs_items, bs_def = jax.tree_util.tree_flatten_with_path(bs_grads)
    self.assertEqual(ref_def, bs_def)
    for (p, r), (_, b) in zip(ref_items, bs_items):
      self.assertEqual(r.shape, b.shape, f"Grad shape mismatch at {jax.tree_util.keystr(p)}")
      np.testing.assert_allclose(
          np.asarray(b),
          np.asarray(r),
          rtol=rtol,
          atol=atol,
          err_msg=f"Grad mismatch at {jax.tree_util.keystr(p)} (shape={r.shape})",
      )

    for key, enabled, tol in (
        ("moe_lb_loss", bs_cfg.load_balance_loss_weight > 0.0, {"rtol": 1e-5, "atol": 1e-6}),
        ("moe_bias_updates", bs_cfg.routed_bias and bs_cfg.routed_bias_update_rate > 0.0, {"rtol": 0.0, "atol": 1e-6}),
    ):
      if not enabled:
        continue
      ref_vals = bsit._find_by_suffix(ref_inter, key)  # pylint: disable=protected-access
      bs_vals = bsit._find_by_suffix(bs_inter, key)  # pylint: disable=protected-access
      self.assertEqual(len(ref_vals), len(bs_vals))
      self.assertNotEmpty(bs_vals)
      for r, b in zip(ref_vals, bs_vals):
        r_arr = np.asarray(r[0] if isinstance(r, tuple) else r)
        b_arr = np.asarray(b[0] if isinstance(b, tuple) else b)
        self.assertEqual(r_arr.shape, b_arr.shape)
        np.testing.assert_allclose(b_arr, r_arr, **tol, err_msg=f"{key} mismatch")

  # PR coverage: `test_ragged_nested_engine_explicit_dropless_prefetch_mlp_bias_parity`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("dropless_2_blocks", -1.0),
      ("rbf2_2_blocks", 2.0),
  )
  def test_qwen3_5_ragged_explicit_prefetch_deferred_rs_and_lb_parity(self, rbf: float):
    common = {
        "num_blocks": 2,
        "cycle": 4,
        "shard_mode": "explicit",
        "use_ring_of_experts": False,
        "ragged_buffer_factor": rbf,
        "load_balance_loss_weight": 0.05,
    }
    ref_cfg = bsit._make_qwen_hybrid_config(  # pylint: disable=protected-access
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = bsit._make_qwen_hybrid_config(  # pylint: disable=protected-access
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    self._assert_inhom_parity(ref_cfg, bs_cfg, expected_sizes=(3, 1), expected_length=2)

  # PR coverage: `test_ragged_nested_engine_explicit_dropless_prefetch_mlp_bias_parity`.
  @pytest.mark.scheduled_only
  def test_deepseek4_ragged_auto_lb_and_bias_parity(self):
    common = {
        "num_blocks": 2,
        "first_num_hash_layers": 0,
        "mhc_expansion_rate": 4,
        "use_ring_of_experts": False,
        "ragged_buffer_factor": -1.0,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
        "shard_mode": "auto",
        "prefetch_fsdp_weights": False,
    }
    self._assert_inhom_parity(
        bsit._make_deepseek4_config(enable_batch_split=False, **common),  # pylint: disable=protected-access
        bsit._make_deepseek4_config(enable_batch_split=True, **common),  # pylint: disable=protected-access
        expected_sizes=(1, 1),
        expected_length=2,
        rtol=5e-4,
        atol=5e-5,
    )

  def _run_gpt_oss_ragged_parity(self, *, shard_mode: str, rbf: float):
    """Runs inhomogeneous GPT-OSS ragged parity with mlp_bias, prefetch, and deferred RS."""
    common = {
        "num_blocks": 1,
        "base_emb_dim": 16,
        "base_mlp_dim": 16,
        "base_moe_mlp_dim": 16,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 1,
        "head_dim": 4,
        "vocab_size": 16,
        "max_target_length": 4,
        "sliding_window_size": 2,
        "use_ring_of_experts": False,
        "ragged_buffer_factor": rbf,
        "per_device_batch_size": 2,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "shard_mode": shard_mode,
    }
    ref_cfg = bsit._make_gpt_oss_config(  # pylint: disable=protected-access
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        enable_batch_split=False,
        **common,
    )
    bs_cfg = bsit._make_gpt_oss_config(  # pylint: disable=protected-access
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        enable_batch_split=True,
        **common,
    )
    self._assert_inhom_parity(ref_cfg, bs_cfg, expected_sizes=(1, 1), expected_length=1, rtol=5e-4, atol=5e-5)

  # PR coverage: `test_ragged_nested_engine_explicit_dropless_prefetch_mlp_bias_parity`.
  @pytest.mark.scheduled_only
  def test_gpt_oss_ragged_mlp_bias_prefetch_parity(self):
    self._run_gpt_oss_ragged_parity(shard_mode="auto", rbf=2.0)

  # PR coverage: `test_ragged_nested_engine_explicit_dropless_prefetch_mlp_bias_parity`.
  @pytest.mark.scheduled_only
  def test_gpt_oss_ragged_explicit_dropless_prefetch_parity(self):
    self._run_gpt_oss_ragged_parity(shard_mode="explicit", rbf=-1.0)

  def test_ragged_nested_engine_explicit_dropless_prefetch_mlp_bias_parity(self):
    """Fast PR nested-engine ragged parity covering explicit sharding, dropless, prefetch, deferred RS, and mlp_bias."""
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "shard_mode": "explicit",
        "ragged_buffer_factor": -1.0,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
        "mlp_bias": True,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    (ref_loss, ref_grads, ref_inter), (bs_loss, bs_grads, bs_inter), homo_spy, nested_spy = _run_tiny_ragged_stack(
        ref_cfg, bs_cfg, length=2, post_norm=True
    )
    self.assertEqual(nested_spy.call_count, 1, "Nested batch-split pipeline did not engage.")
    self.assertEqual(homo_spy.call_count, 0)
    self.assertEqual(nested_spy.call_args.args[11], (1,))
    self.assertEqual(nested_spy.call_args.args[9], 2)
    self.assertTrue(all(c.ragged_a2a for c in nested_spy.call_args.args[10]))

    np.testing.assert_allclose(bs_loss, ref_loss, rtol=1e-5, atol=1e-6)
    ref_items, ref_def = jax.tree_util.tree_flatten_with_path(ref_grads)
    bs_items, bs_def = jax.tree_util.tree_flatten_with_path(bs_grads)
    self.assertEqual(ref_def, bs_def)
    for (p, r), (_, b) in zip(ref_items, bs_items):
      self.assertEqual(r.shape, b.shape, f"Grad shape mismatch at {jax.tree_util.keystr(p)}")
      np.testing.assert_allclose(
          np.asarray(b),
          np.asarray(r),
          rtol=5e-4,
          atol=5e-5,
          err_msg=f"Grad mismatch at {jax.tree_util.keystr(p)} (shape={r.shape})",
      )

    for key, tol in (
        ("moe_lb_loss", {"rtol": 1e-5, "atol": 1e-6}),
        ("moe_bias_updates", {"rtol": 0.0, "atol": 1e-6}),
    ):
      ref_vals = bsit._find_by_suffix(ref_inter, key)  # pylint: disable=protected-access
      bs_vals = bsit._find_by_suffix(bs_inter, key)  # pylint: disable=protected-access
      self.assertEqual(len(ref_vals), len(bs_vals))
      self.assertNotEmpty(bs_vals)
      for r, b in zip(ref_vals, bs_vals):
        r_arr = np.asarray(r[0] if isinstance(r, tuple) else r)
        b_arr = np.asarray(b[0] if isinstance(b, tuple) else b)
        self.assertEqual(r_arr.shape, b_arr.shape)
        np.testing.assert_allclose(b_arr, r_arr, **tol, err_msg=f"{key} mismatch")

  def test_inhomogeneous_ragged_moe_mismatch_falls_back(self):
    """Mismatched `(num_experts, num_experts_per_tok, emb, rbf)` across MoE groups forces ragged fallback."""
    tiny_gpt = {
        "num_blocks": 1,
        "base_emb_dim": 16,
        "base_mlp_dim": 16,
        "base_moe_mlp_dim": 16,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 1,
        "head_dim": 4,
        "vocab_size": 16,
        "max_target_length": 4,
        "sliding_window_size": 2,
        "per_device_batch_size": 2,
        "shard_mode": "explicit",
        "prefetch_fsdp_weights": False,
    }
    cfg_rag = bsit._make_gpt_oss_config(  # pylint: disable=protected-access
        use_ring_of_experts=False, enable_batch_split=True, **tiny_gpt
    )
    cfg_roe = bsit._make_gpt_oss_config(  # pylint: disable=protected-access
        use_ring_of_experts=True, enable_batch_split=True, **tiny_gpt
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg_rag)

    def _first_routed_moe(mod):
      for _, node in nnx.iter_graph(mod):
        if batch_split_auto._is_routed_moe(node):  # pylint: disable=protected-access
          return node
      raise AssertionError(f"Expected RoutedMoE inside {type(mod).__name__}")

    def _eval_decoder(cfg):
      def _init():
        d = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
        nnx.pop(d, nnx.RngState, nnx.RngCount)
        return d

      return nnx.eval_shape(_init)

    with nn_partitioning.axis_rules(cfg_rag.logical_axis_rules), jax.set_mesh(mesh):

      class _FakeMoeSub(nnx.Module):
        """Minimal stub sublayer holding a `RoutedMoE` for mismatched-group fallback tests."""

        def __init__(self, cfg, n_e: int, *, rngs: nnx.Rngs | None = None):
          self.config = cfg
          self.moe = moe.RoutedMoE(
              config=cfg,
              num_experts=n_e,
              num_experts_per_tok=cfg.num_experts_per_tok,
              mesh=mesh,
              kernel_init=lambda _k, shape, dtype=jnp.float32, *_: jnp.zeros(shape, dtype=dtype),
              kernel_axes=("embed", "mlp"),
              rngs=rngs or nnx.Rngs(params=0),
              intermediate_dim=cfg.mlp_dim,
              dtype=cfg.dtype,
              weight_dtype=cfg.weight_dtype,
          )

        def __call__(self, *args, **kwargs):
          return args[0]

      class _LocalGlobalBlock(nnx.Module):
        """Container with scanned `local_layers` + `global_layer` MoE groups."""

        def __init__(self, cfg):
          self.config = cfg
          self.num_local = 1
          self.num_global = 1
          self.local_layers = nnx_scan.create_scanned_layers(
              lambda r: _FakeMoeSub(cfg, 4, rngs=r),
              length=1,
              param_scan_axis=cfg.param_scan_axis,
              metadata_axis_name="local_layers",
              rngs=nnx.Rngs(params=0),
          )
          self.global_layer = _FakeMoeSub(cfg, 4)

      def _check_roe_stages(block):
        roe_reasons: list[str] = []
        roe_found: list[bool] = []
        gd_lg, st_lg = nnx.split(block)

        def _probe(s_):
          res = batch_split_inhomogeneous.sublayer_stages(nnx.merge(gd_lg, s_, copy=True), roe_reasons, config=cfg_roe)
          roe_found.append(res is not None)

        jax.eval_shape(_probe, st_lg)
        return roe_found, roe_reasons

      lg_block = nnx.eval_shape(lambda: _LocalGlobalBlock(cfg_rag))
      moe_global = _first_routed_moe(lg_block.global_layer)
      for attr, bad_val in (
          ("num_experts", 8),
          ("num_experts_per_tok", 1),
          ("moe_expert_input_dim", 64),
          ("ragged_buffer_factor_override", 1.5),
      ):
        with self.subTest(mismatch=attr):
          has_orig = hasattr(moe_global, attr)
          orig_val = getattr(moe_global, attr, None)
          setattr(moe_global, attr, bad_val)
          try:
            reasons: list[str] = []
            stages = batch_split_inhomogeneous.sublayer_stages(lg_block, reasons, config=cfg_rag)
            self.assertIsNone(stages)
            self.assertTrue(any("ragged all-to-all requires matching" in r for r in reasons), msg=reasons)

            if attr == "ragged_buffer_factor_override":
              # RoE does not carry ragged buffers, so rbf override alone does not reject RoE.
              roe_found, roe_reasons = _check_roe_stages(lg_block)
              self.assertEqual(roe_found, [True])
              self.assertEmpty(roe_reasons)
          finally:
            if has_orig:
              setattr(moe_global, attr, orig_val)
            else:
              delattr(moe_global, attr)

      # Also verify named (`layers_0` / `layers_1`) blocks trigger the same ragged mismatch guard.
      class _NamedBlock(nnx.Module):
        """Container with mismatched `layers_0` / `layers_1` MoE blocks."""

        def __init__(self, cfg):
          self.config = cfg
          self.layers_0 = _FakeMoeSub(cfg, 4)
          self.layers_1 = _FakeMoeSub(cfg, 8)

      named_reasons: list[str] = []
      named_block = nnx.eval_shape(lambda: _NamedBlock(cfg_rag))
      self.assertIsNone(batch_split_inhomogeneous.sublayer_stages(named_block, named_reasons, config=cfg_rag))
      self.assertTrue(any("ragged all-to-all requires matching" in r for r in named_reasons), msg=named_reasons)

    # End-to-end abstract NNXDecoder fallback parity when rbf override differs across sublayer groups.
    with nn_partitioning.axis_rules(cfg_rag.logical_axis_rules), jax.set_mesh(mesh):
      ref_cfg = bsit._make_gpt_oss_config(  # pylint: disable=protected-access
          use_ring_of_experts=False, enable_batch_split=False, **tiny_gpt
      )
      dec_ref = _eval_decoder(ref_cfg)
      dec_bs = _eval_decoder(cfg_rag)
      _first_routed_moe(dec_ref.layers.layers_1).ragged_buffer_factor_override = 1.5
      _first_routed_moe(dec_bs.layers.layers_1).ragged_buffer_factor_override = 1.5
      shared_emb = nnx.eval_shape(
          lambda: Embed(
              num_embeddings=cfg_rag.vocab_size,
              num_features=cfg_rag.emb_dim,
              dtype=cfg_rag.dtype,
              embedding_init=nn.initializers.normal(stddev=0.5),
              config=cfg_rag,
              mesh=mesh,
              rngs=nnx.Rngs(params=1),
          )
      )
      emb_gd, emb_st = nnx.split(shared_emb)
      emb_sh = bsit._with_sharding(emb_st, mesh)  # pylint: disable=protected-access
      batch, seq_len = cfg_rag.global_batch_size_to_train_on, cfg_rag.max_target_length
      data_sharding = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(
              ("activation_batch", "activation_length"), mesh, rules=cfg_rag.logical_axis_rules
          ),
      )
      ids = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=data_sharding)
      seg = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=data_sharding)
      pos = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=data_sharding)

      def _trace_dec(dec_abs):
        gd, p, st = nnx.split(dec_abs, nnx.Param, ...)
        p_sh = bsit._with_sharding(p, mesh)  # pylint: disable=protected-access
        st_sh = bsit._with_sharding(st, mesh)  # pylint: disable=protected-access

        def trace_fn(p_, st_, est_, tok_ids, seg_ids, pos_ids):
          emb = nnx.merge(emb_gd, est_, copy=True)
          m = nnx.merge(gd, p_, st_, copy=True)
          logits, _, _ = m(
              emb, tok_ids, pos_ids, decoder_segment_ids=seg_ids, deterministic=True, model_mode=MODEL_MODE_TRAIN
          )
          return logits

        return jax.eval_shape(trace_fn, p_sh, st_sh, emb_sh, ids, seg, pos)

      ref_logits_aval = _trace_dec(dec_ref)
      with (
          mock.patch.object(batch_split, "_FALLBACK_WARNED", set()),
          mock.patch.object(batch_split, "warn_fallback", wraps=batch_split.warn_fallback) as warn_spy,
          mock.patch.object(
              batch_split_inhomogeneous,
              "_custom_vjp_nested_batch_split",
              wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
          ) as nested_spy,
      ):
        bs_logits_aval = _trace_dec(dec_bs)
      self.assertEqual(nested_spy.call_count, 0)
      self.assertTrue(any("ragged all-to-all requires matching" in str(c.args[1]) for c in warn_spy.call_args_list))
      self.assertEqual((bs_logits_aval.shape, bs_logits_aval.dtype), (ref_logits_aval.shape, ref_logits_aval.dtype))

  def test_llama4_ragged_falls_back_cleanly(self):
    args = [
        "",
        get_test_config_path(),
        "model_name=llama4-17b-16e",
        "decoder_block=llama4",
        "override_model_config=True",
        "skip_jax_distributed_system=True",
        "run_name=batch_split_llama4_ragged_fallback_test",
        "base_emb_dim=16",
        "base_mlp_dim=16",
        "base_moe_mlp_dim=16",
        "base_num_query_heads=2",
        "base_num_kv_heads=1",
        "head_dim=4",
        "vocab_size=32",
        "num_experts=4",
        "num_experts_per_tok=1",
        "shared_experts=1",
        "use_qk_norm=True",
        "nope_layer_interval=4",
        "interleave_moe_layer_step=2",
        "inhomogeneous_layer_cycle_interval=4",
        "chunk_attn_window_size=4",
        "base_num_decoder_layers=4",
        "num_decoder_layers=4",
        "max_target_length=4",
        "per_device_batch_size=2.0",
        "ici_data_parallelism=-1",
        "ici_fsdp_parallelism=2",
        "ici_expert_parallelism=2",
        "ici_tensor_parallelism=1",
        "scan_layers=True",
        "param_scan_axis=1",
        "sparse_matmul=True",
        "use_ring_of_experts=False",
        "use_ragged_sort=False",
        "megablox=False",
        "use_tokamax_gmm=False",
        "capacity_factor=-1",
        "attention=dot_product",
        "dtype=float32",
        "weight_dtype=float32",
        "matmul_precision=highest",
        "remat_policy=full",
        "dropout_rate=0.0",
        "load_balance_loss_weight=0.0",
        "shard_mode=explicit",
        "prefetch_fsdp_weights=False",
    ]
    ref_cfg = pyconfig.initialize(args + ["enable_batch_split=False"])
    bs_cfg = pyconfig.initialize(args + ["enable_batch_split=True"])
    ref_loss_aval, ref_grad_avals = bsit._trace_loss_and_grads_abstract(ref_cfg)  # pylint: disable=protected-access
    with mock.patch.object(
        batch_split_inhomogeneous,
        "_custom_vjp_nested_batch_split",
        wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
    ) as nested_spy:
      bs_loss_aval, bs_grad_avals = bsit._trace_loss_and_grads_abstract(bs_cfg)  # pylint: disable=protected-access
    self.assertEqual(nested_spy.call_count, 0)
    self.assertEqual((bs_loss_aval.shape, bs_loss_aval.dtype), (ref_loss_aval.shape, ref_loss_aval.dtype))
    for r, b in zip(jax.tree_util.tree_leaves(ref_grad_avals), jax.tree_util.tree_leaves(bs_grad_avals)):
      self.assertEqual((b.shape, b.dtype), (r.shape, r.dtype))

  # PR coverage: `test_ragged_nested_engine_explicit_dropless_prefetch_mlp_bias_parity`.
  @pytest.mark.scheduled_only
  def test_ragged_nested_multi_group_sizes_3_1_residual_parity(self):
    """Multi-group `sizes=(3, 1)`, `length=2` exercises n==1, entry, mid_bwd, exit, and B4/B1 ordering."""
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "shard_mode": "explicit",
        "ragged_buffer_factor": 2.0,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(enable_batch_split=False, prefetch_fsdp_weights=False, **common)
    bs_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
    length = 2

    class _TwoGroupBlock(nnx.Module):
      """Lightweight hybrid block grouping into `sizes=(3, 1)` (3 scanned local + 1 global `post_norm=True`)."""

      def __init__(self, cfg, *, rngs: nnx.Rngs):
        self.config = cfg
        self.num_local = 3
        self.num_global = 1
        self.local_layers = nnx_scan.create_scanned_layers(
            lambda r: _TinyRaggedMoELayer(cfg, mesh, rngs=r, post_norm=False),
            length=3,
            param_scan_axis=cfg.param_scan_axis,
            metadata_axis_name="local_layers",
            rngs=rngs,
        )
        self.global_layer = _TinyRaggedMoELayer(cfg, mesh, rngs=rngs, post_norm=True)

      def __call__(self, inputs, decoder_segment_ids, decoder_positions, deterministic, model_mode):
        sub_args = (decoder_segment_ids, decoder_positions, deterministic, model_mode)
        y = nnx_scan.apply_scanned_layers(
            self.local_layers,
            inputs,
            length=3,
            param_scan_axis=self.config.param_scan_axis,
            apply_fn=lambda lyr, carry: lyr(carry, *sub_args)[0],
            remat=True,
        )
        y, _ = self.global_layer(y, *sub_args)
        return y, None

    with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules), jax.set_mesh(mesh):

      def _make_abs(cfg):
        st = nnx_scan.create_scanned_layers(
            lambda r: _TwoGroupBlock(cfg, rngs=r),
            length=length,
            param_scan_axis=cfg.param_scan_axis,
            metadata_axis_name="layers",
            rngs=nnx.Rngs(params=0),
        )
        nnx.pop(st, nnx.RngState, nnx.RngCount)
        return st

      abs_ref = nnx.eval_shape(lambda: _make_abs(ref_cfg))
      gd_ref, abs_p, abs_s = nnx.split(abs_ref, nnx.Param, ...)
      gd_bs = nnx.split(nnx.eval_shape(lambda: _make_abs(bs_cfg)), nnx.Param, ...)[0]
      rng = np.random.default_rng(23)
      p_sh = sharding.nnx_construct_named_sharding(abs_p, mesh)
      s_sh = sharding.nnx_construct_named_sharding(abs_s, mesh)
      params = jax.tree.map(
          lambda l, sh: (
              jax.device_put(
                  jnp.asarray(rng.normal(0.0, 0.1, size=l.shape), dtype=l.dtype)
                  if jnp.issubdtype(l.dtype, jnp.floating)
                  else jnp.zeros(l.shape, dtype=l.dtype),
                  sh,
              )
              if hasattr(l, "shape")
              else l
          ),
          abs_p,
          p_sh,
      )
      state = jax.tree.map(
          lambda l, sh: jax.device_put(jnp.zeros(l.shape, dtype=l.dtype), sh) if hasattr(l, "shape") else l, abs_s, s_sh
      )
      batch, seq_len = ref_cfg.global_batch_size_to_train_on, ref_cfg.max_target_length
      act_sh = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(
              ("activation_batch", "activation_length", "activation_embed"), mesh, rules=ref_cfg.logical_axis_rules
          ),
      )
      tok_sh = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(
              ("activation_batch", "activation_length"), mesh, rules=ref_cfg.logical_axis_rules
          ),
      )
      x = jax.device_put(
          jnp.asarray(np.random.default_rng(11).normal(0.0, 1.0, size=(batch, seq_len, ref_cfg.emb_dim)), jnp.float32),
          act_sh,
      )
      seg = jax.device_put(jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=jnp.int32), tok_sh)
      pos = jax.device_put(jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len)), tok_sh)
      l_args = (seg, pos, True, MODEL_MODE_TRAIN)

      def _run(gd, cfg, use_bs: bool):
        def loss_fn(p, x_in):
          layers = nnx.merge(gd, p, state, copy=True)
          if use_bs:
            stages_info = batch_split_inhomogeneous.sublayer_stages(layers, config=cfg)
            self.assertIsNotNone(stages_info)
            out = batch_split_inhomogeneous.apply_layers_with_batch_split(
                layers, stages_info, x_in, *l_args, length=length, mesh=mesh, config=cfg, prevent_cse=False
            )
            self.assertIsNotNone(out)
            y = out[0]
          else:
            y = nnx_scan.apply_scanned_layers(
                layers,
                x_in,
                length=length,
                param_scan_axis=cfg.param_scan_axis,
                apply_fn=lambda lyr, carry: lyr(carry, *l_args)[0],
                remat=True,
            )
          inter = nnx.pop(layers, nnx.Intermediate)
          inter_d = inter.to_pure_dict() if len(inter) > 0 else {}
          loss = jnp.mean(y.astype(jnp.float32) ** 2)
          lb_vals = bsit._find_by_suffix(inter_d, "moe_lb_loss")  # pylint: disable=protected-access
          if lb_vals:
            loss = loss + jnp.mean(
                jnp.concatenate([jnp.ravel(jnp.asarray(v[0] if isinstance(v, tuple) else v)) for v in lb_vals])
            )
          return loss

        return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(params, x)

      ref_loss, ref_grads = _run(gd_ref, ref_cfg, use_bs=False)
      call_order = []
      cb_jaxprs = set()
      df_jaxprs = set()
      orig_b = batch_split_inhomogeneous._build_group_bwd_bundle  # pylint: disable=protected-access
      orig_e = batch_split._eval_jaxpr_flat  # pylint: disable=protected-access

      def _b_spy(*a, **kw):
        ret = orig_b(*a, **kw)
        cb_jaxprs.add(id(ret[0].combine_bwd))
        df_jaxprs.add(id(ret[0].dispatch_fwd))
        return ret

      def _e_spy(cj, *a):
        if id(cj) in cb_jaxprs:
          call_order.append("combine_bwd")
        elif id(cj) in df_jaxprs:
          call_order.append("dispatch_fwd")
        return orig_e(cj, *a)

      with (
          mock.patch.object(batch_split_inhomogeneous, "_build_group_bwd_bundle", side_effect=_b_spy),
          mock.patch.object(batch_split, "_eval_jaxpr_flat", side_effect=_e_spy),
          mock.patch.object(
              batch_split_inhomogeneous,
              "_custom_vjp_nested_batch_split",
              wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
          ) as nested_spy,
      ):
        bs_loss, bs_grads = _run(gd_bs, bs_cfg, use_bs=True)

      self.assertEqual(nested_spy.call_count, 1)
      self.assertEqual(nested_spy.call_args.args[11], (3, 1))
      self.assertEqual(nested_spy.call_args.args[9], 2)
      self.assertNotEmpty(call_order)
      self.assertEqual(call_order, ["combine_bwd", "dispatch_fwd"] * (len(call_order) // 2))
      self.assertTrue(np.isfinite(np.asarray(bs_loss)))
      np.testing.assert_allclose(np.asarray(bs_loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-6, equal_nan=False)
      for r, b in zip(jax.tree_util.tree_leaves(ref_grads), jax.tree_util.tree_leaves(bs_grads)):
        self.assertTrue(np.all(np.isfinite(np.asarray(b))))
        np.testing.assert_allclose(np.asarray(b), np.asarray(r), rtol=1e-3, atol=1e-4, equal_nan=False)

  @classmethod
  def tearDownClass(cls):
    jax.clear_caches()
    super().tearDownClass()


class _TinyEpDedupMoELayer(nnx.Module):
  """Lightweight scanned MoE layer with `embed_attn`/`embed` projections, an fp32 projection, norm, and `RoutedMoE`."""

  def __init__(self, cfg, mesh, *, rngs: nnx.Rngs):
    self.config = cfg
    self.mesh = mesh
    self.norm = normalizations.RMSNorm(
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        shard_mode=cfg.shard_mode,
        kernel_axes=("norm",),
        rngs=rngs,
    )
    self.pre_proj = linears.DenseGeneral(
        in_features_shape=cfg.emb_dim,
        out_features_shape=cfg.emb_dim // 2,
        axis=-1,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed_attn", "q_lora_up_proj"),
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        shard_mode=cfg.shard_mode,
        rngs=rngs,
    )
    self.post_proj = linears.DenseGeneral(
        in_features_shape=cfg.emb_dim // 2,
        out_features_shape=cfg.emb_dim,
        axis=-1,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("q_lora_up_proj", "embed_attn"),
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        shard_mode=cfg.shard_mode,
        rngs=rngs,
    )
    # Deliberately stays float32 (mirrors FP32-only projections such as MLA indexer weights_proj).
    self.fp32_proj = linears.DenseGeneral(
        in_features_shape=cfg.emb_dim,
        out_features_shape=4,
        axis=-1,
        kernel_init=nd_dense_init(0.5, "fan_in", "truncated_normal"),
        kernel_axes=("embed_attn", None),
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        shard_mode=cfg.shard_mode,
        rngs=rngs,
    )
    self.shared_up = linears.DenseGeneral(
        in_features_shape=cfg.emb_dim,
        out_features_shape=12,
        axis=-1,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        shard_mode=cfg.shard_mode,
        rngs=rngs,
    )
    self.shared_down = linears.DenseGeneral(
        in_features_shape=12,
        out_features_shape=cfg.emb_dim,
        axis=-1,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("mlp", "embed"),
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        shard_mode=cfg.shard_mode,
        rngs=rngs,
    )
    self.moe = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed_router", None),
        intermediate_dim=cfg.moe_mlp_dim,
        rngs=rngs,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
    )

  def __call__(self, inputs, decoder_segment_ids, decoder_positions, deterministic, model_mode):
    del decoder_segment_ids, decoder_positions, deterministic
    act_sh = (
        sharding.create_sharding(self.mesh, ("activation_batch", "activation_length", "activation_embed"))
        if self.config.shard_mode == ShardMode.EXPLICIT
        else None
    )
    normed = self.norm(inputs)
    h = inputs + self.post_proj(jax.nn.silu(self.pre_proj(normed)), out_sharding=act_sh)
    fp32_gate = jnp.mean(self.fp32_proj(normed), axis=-1, keepdims=True).astype(h.dtype)
    h = h + 0.1 * fp32_gate
    shared = self.shared_down(jax.nn.silu(self.shared_up(h)), out_sharding=act_sh)
    routed, lb_loss, bias_updates = self.moe(h, model_mode=model_mode)
    if lb_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)
    if bias_updates is not None:
      self.sow(nnx.Intermediate, "moe_bias_updates", bias_updates)
    return h + (routed + shared), None


def _run_ep_dedup_stack(cfg, *, length: int, use_bs: bool, trace_jaxpr: bool = False):
  """Runs a scanned `_TinyEpDedupMoELayer` stack and returns `(loss, grads, ctx, jaxpr)`."""
  mesh = maxtext_utils.get_mesh_from_config(cfg)
  captured = {}
  orig_pipe = batch_split._custom_vjp_batch_split_pipeline  # pylint: disable=protected-access

  def _spy(*a, **kw):
    captured["ctx"] = a[10]
    return orig_pipe(*a, **kw)

  with (
      nn_partitioning.axis_rules(cfg.logical_axis_rules),
      jax.set_mesh(mesh),
      mock.patch.object(batch_split, "_custom_vjp_batch_split_pipeline", side_effect=_spy),
  ):

    def _make():
      stack = nnx_scan.create_scanned_layers(
          lambda r: _TinyEpDedupMoELayer(cfg, mesh, rngs=r),
          length=length,
          param_scan_axis=cfg.param_scan_axis,
          metadata_axis_name="moe_layers",
          rngs=nnx.Rngs(params=0),
      )
      nnx.pop(stack, nnx.RngState, nnx.RngCount)
      return stack

    abs_stack = nnx.eval_shape(_make)
    gd, abs_params, abs_state = nnx.split(abs_stack, nnx.Param, ...)
    rng = np.random.default_rng(29)
    p_sh = sharding.nnx_construct_named_sharding(abs_params, mesh)
    s_sh = sharding.nnx_construct_named_sharding(abs_state, mesh)
    params = jax.tree.map(
        lambda a, s: jax.device_put(jnp.asarray(rng.normal(0.0, 0.12, size=a.shape), dtype=a.dtype), s)
        if hasattr(a, "shape")
        else a,
        abs_params,
        p_sh,
    )
    state = jax.tree.map(
        lambda a, s: jax.device_put(jnp.zeros(a.shape, dtype=a.dtype), s) if hasattr(a, "shape") else a,
        abs_state,
        s_sh,
    )
    batch, seq_len = cfg.global_batch_size_to_train_on, cfg.max_target_length
    x = jnp.asarray(np.random.default_rng(11).normal(0.0, 1.0, size=(batch, seq_len, cfg.emb_dim)), dtype=cfg.dtype)
    seg = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len))
    if cfg.shard_mode == ShardMode.EXPLICIT:
      act_sh = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(
              ("activation_batch", "activation_length", "activation_embed"), mesh, rules=cfg.logical_axis_rules
          ),
      )
      tok_sh = jax.sharding.NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules),
      )
      x = jax.device_put(x, act_sh)
      seg = jax.device_put(seg, tok_sh)
      pos = jax.device_put(pos, tok_sh)
    layer_args = (seg, pos, True, MODEL_MODE_TRAIN)

    def loss_fn(p, x_in):
      layers = nnx.merge(gd, p, state, copy=True)
      if use_bs:
        out = batch_split.apply_layers_with_batch_split(
            layers, x_in, *layer_args, length=length, mesh=mesh, config=cfg, prevent_cse=False
        )
        if out is None:
          raise AssertionError("enable_batch_split=True unexpectedly fell back")
        y = out[0]
      else:
        y = nnx_scan.apply_scanned_layers(
            layers,
            x_in,
            length=length,
            param_scan_axis=cfg.param_scan_axis,
            apply_fn=lambda lyr, carry: lyr(carry, *layer_args)[0],
            remat=True,
        )
      return jnp.mean(y.astype(jnp.float32) ** 2)

    vg = jax.value_and_grad(loss_fn, argnums=(0, 1))
    jpr = jax.make_jaxpr(vg)(params, x) if trace_jaxpr else None
    loss, grads = jax.jit(vg)(params, x)
  return np.asarray(loss), grads, captured.get("ctx"), jpr


class BatchSplitEpWeightDedupTest(parameterized.TestCase):
  """Tests once-per-layer gather/reduce-scatter of EP-co-sharded non-routed weights when `fsdp == 1`."""

  def _assert_grads_close(self, got, ref, *, rtol: float, atol: float):
    got_leaves, _ = jax.tree_util.tree_flatten_with_path(got)
    ref_leaves, _ = jax.tree_util.tree_flatten_with_path(ref)
    self.assertLen(got_leaves, len(ref_leaves))
    for (k, g), (_, r) in zip(got_leaves, ref_leaves):
      self.assertEqual(g.shape, r.shape, f"shape mismatch at {k}")
      self.assertEqual(jnp.dtype(g.dtype), jnp.dtype(r.dtype), f"dtype mismatch at {k}")
      ga, ra = np.asarray(g, dtype=np.float32), np.asarray(r, dtype=np.float32)
      self.assertTrue(np.all(np.isfinite(ga)), f"non-finite grad at {k}")
      np.testing.assert_allclose(ga, ra, rtol=rtol, atol=atol, equal_nan=False, err_msg=f"grad mismatch at {k}")

  def test_ep_weight_dedup_eligibility_rules(self):
    rules = (
        ("embed", ("fsdp", "context", "expert")),
        ("embed_attn", ("fsdp", "fsdp_transpose", "context", "expert")),
        ("q_lora", ("fsdp", "context", "expert")),
        ("kv_lora", ("fsdp", "context", "expert")),
        ("exp", "expert"),
        ("exp_fsdp", ("expert", "fsdp")),
        ("embed_moe", ("fsdp", "context")),
        ("embed_router", ("fsdp", "context")),
        ("mlp", ("fsdp_transpose", "tensor")),
        ("q_heads", ("tensor",)),
        ("norm", ("tensor",)),
    )
    ep_as_dp_rules = (
        ("embed", ("fsdp", "context")),
        ("embed_attn", ("fsdp", "context")),
        ("exp", "expert"),
        ("mlp", ("tensor",)),
    )
    axes = ("data", "fsdp", "fsdp_transpose", "context", "expert", "tensor")
    P = jax.sharding.PartitionSpec

    def _mesh(shape, explicit=True):
      arr = np.array(jax.devices()).reshape(shape)
      if explicit:
        return jax.sharding.Mesh(arr, axes, axis_types=(jax.sharding.AxisType.Explicit,) * len(axes))
      return jax.sharding.Mesh(arr, axes)

    def _var(mesh, shape, names, spec, *, dtype=jnp.float32, pname="moe_layers", cls=nnx.Param):
      v = jax.device_put(jnp.zeros(shape, dtype=dtype), jax.sharding.NamedSharding(mesh, spec))
      meta = {"out_sharding": names}
      if pname is not None:
        meta[nnx.PARTITION_NAME] = pname
      return cls(v, **meta)

    class _OverwriteGrad(nnx.Param):
      pass

    _OverwriteGrad.__name__ = "_overwrite_with_gradient"

    for explicit in (True, False):
      sm = ShardMode.EXPLICIT if explicit else ShardMode.AUTO
      m_ep4 = _mesh((1, 1, 1, 1, 4, 1), explicit=explicit)
      cfg = types.SimpleNamespace(shard_mode=sm, logical_axis_rules=rules)
      with jax.set_mesh(m_ep4):
        params = {
            "embed": _var(m_ep4, (16, 2, 8), ("embed", "moe_layers", "mlp"), P("expert", None, None)),
            "embed_attn_last": _var(
                m_ep4, (4, 2, 4, 16), ("q_heads", "moe_layers", None, "embed_attn"), P(None, None, None, "expert")
            ),
            "q_lora": _var(m_ep4, (8, 2, 4), ("q_lora", "moe_layers", "q_heads"), P("expert", None, None)),
            "kv_lora": _var(m_ep4, (8, 2, 4), ("kv_lora", "moe_layers", "q_heads"), P("expert", None, None)),
            "routed_w": _var(
                m_ep4, (8, 2, 16, 8), ("exp", "moe_layers", "embed_moe", "mlp"), P("expert", None, None, None)
            ),
            "routed_bias": _var(m_ep4, (8, 2, 16), ("exp", "moe_layers", "embed_moe"), P("expert", None, None)),
            "exp_before_fsdp": _var(m_ep4, (8, 2, 8), ("exp_fsdp", "moe_layers", "mlp"), P("expert", None, None)),
            "cmp_exp_first": _var(
                m_ep4,
                (16, 2, 8),
                (sharding.CompoundLogicalAxis(("exp", "embed_moe")), "moe_layers", "mlp"),
                P("expert", None, None),
            ),
            "cmp_exp_second": _var(
                m_ep4,
                (16, 2, 8),
                (sharding.CompoundLogicalAxis(("embed_moe", "exp")), "moe_layers", "mlp"),
                P("expert", None, None),
            ),
            "router": _var(m_ep4, (16, 2, 8), ("embed_router", "moe_layers", None), P(None, None, None)),
            "norm": _var(m_ep4, (16, 2), ("norm", "moe_layers"), P(None, None)),
            "indivisible": _var(m_ep4, (6, 2, 8), ("embed", "moe_layers", "mlp"), P(None, None, None)),
            "no_pname": _var(m_ep4, (16, 2, 8), ("embed", "moe_layers", "mlp"), P("expert", None, None), pname=None),
            "bad_scan_pos": _var(m_ep4, (16, 8, 2), ("embed", "mlp", "moe_layers"), P("expert", None, None)),
            "int_param": _var(
                m_ep4, (16, 2, 8), ("embed", "moe_layers", "mlp"), P("expert", None, None), dtype=jnp.int32
            ),
            "owg": _var(m_ep4, (16, 2, 8), ("embed", "moe_layers", "mlp"), P("expert", None, None), cls=_OverwriteGrad),
        }
        if explicit:
          params["replicated_actual"] = _var(m_ep4, (16, 2, 8), ("embed", "moe_layers", "mlp"), P(None, None, None))
        specs, shardings = batch_split._resolve_ep_weight_dedup(params, m_ep4, 1, cfg)  # pylint: disable=protected-access
        keys = sorted(params)
        by_key = dict(zip(keys, specs))
        self.assertEqual(by_key["embed"], (0, ("expert",)))
        self.assertEqual(by_key["embed_attn_last"], (2, ("expert",)))
        self.assertEqual(by_key["q_lora"], (0, ("expert",)))
        self.assertEqual(by_key["kv_lora"], (0, ("expert",)))
        for k in set(keys) - {"embed", "embed_attn_last", "q_lora", "kv_lora"}:
          self.assertIsNone(by_key[k], f"expected None for {k} in {sm}")
        if explicit:
          self.assertEqual(shardings, ())
        else:
          sh_by_key = dict(zip(keys, shardings))
          self.assertEqual(sh_by_key["embed"].spec, P("expert", None))
          self.assertIsNone(sh_by_key["routed_w"])

        # ep-as-dp drops `expert` from `embed`/`embed_attn` -> nothing eligible.
        cfg_dp = types.SimpleNamespace(shard_mode=sm, logical_axis_rules=ep_as_dp_rules)
        self.assertEqual(batch_split._resolve_ep_weight_dedup(params, m_ep4, 1, cfg_dp), ((), ()))  # pylint: disable=protected-access

    # FSDP > 1 and EP == 1 always return empty.
    for shape in ((1, 2, 1, 1, 2, 1), (4, 1, 1, 1, 1, 1)):
      m = _mesh(shape, explicit=True)
      cfg = types.SimpleNamespace(shard_mode=ShardMode.EXPLICIT, logical_axis_rules=rules)
      with jax.set_mesh(m):
        p = {"w": _var(m, (16, 2, 8), ("embed", "moe_layers", "mlp"), P(None, None, None))}
        self.assertEqual(batch_split._resolve_ep_weight_dedup(p, m, 1, cfg), ((), ()))  # pylint: disable=protected-access

    # TP=2, EP=2: minor-most `expert` passes (keeping `tensor`), non-minor-most `expert` is skipped.
    m_tp = _mesh((1, 1, 1, 1, 2, 2), explicit=True)
    cfg_exp = types.SimpleNamespace(shard_mode=ShardMode.EXPLICIT, logical_axis_rules=rules)
    with jax.set_mesh(m_tp):
      p_tp = {
          "minor_ep": _var(
              m_tp,
              (16, 2, 8),
              (sharding.CompoundLogicalAxis(("q_heads", "embed_attn")), "moe_layers", None),
              P(("tensor", "expert"), None, None),
          ),
          "major_ep": _var(
              m_tp,
              (16, 2, 8),
              (sharding.CompoundLogicalAxis(("embed_attn", "q_heads")), "moe_layers", None),
              P(("expert", "tensor"), None, None),
          ),
      }
      specs_tp, _ = batch_split._resolve_ep_weight_dedup(p_tp, m_tp, 1, cfg_exp)  # pylint: disable=protected-access
      self.assertEqual(dict(zip(sorted(p_tp), specs_tp)), {"major_ep": None, "minor_ep": (0, ("expert",))})

    # CP=2, EP=2: gathers compound `("context", "expert")`; size-1 `fsdp` is peeled in `in_spec`.
    m_cp = _mesh((1, 1, 1, 2, 2, 1), explicit=True)
    with jax.set_mesh(m_cp):
      p_cp = {"w": _var(m_cp, (16, 2, 8), ("embed", "moe_layers", "mlp"), P(("context", "expert"), None, None))}
      specs_cp, _ = batch_split._resolve_ep_weight_dedup(p_cp, m_cp, 1, cfg_exp)  # pylint: disable=protected-access
      self.assertEqual(specs_cp, ((0, ("context", "expert")),))
    m_ep4 = _mesh((1, 1, 1, 1, 4, 1), explicit=True)
    _, in_sp, g_sp = batch_split._ep_in_and_gathered_specs(P(("fsdp", "expert"), None), 2, m_ep4, 0, ("expert",))  # pylint: disable=protected-access
    self.assertEqual(in_sp, P("expert", None))
    self.assertEqual(g_sp, P(None, None))

  # PR coverage: `test_ep_weight_dedup_eligibility_rules` + existing `RaggedHomogeneousParityTest`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("explicit_bf16_defer_off", "explicit", "bfloat16", "float32", False, 5e-2, 5e-3),
      ("explicit_bf16_defer_on", "explicit", "bfloat16", "float32", True, 5e-2, 5e-3),
      ("explicit_f32_defer_on", "explicit", "float32", "float32", True, 1e-3, 1e-4),
      ("auto_bf16", "auto", "bfloat16", "float32", False, 5e-2, 5e-3),
  )
  def test_ep4_fsdp1_weight_dedup_tiny_stack_parity(
      self, shard_mode: str, dtype: str, weight_dtype: str, defer_rs: bool, rtol: float, atol: float
  ):
    length = 3
    common = {
        "num_moe_layers": length,
        "first_num_dense_layers": 0,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_routing_groups": 2,
        "topk_routing_group": 1,
        "ici_data_parallelism": -1,
        "ici_fsdp_parallelism": 1,
        "ici_expert_parallelism": 4,
        "per_device_batch_size": 2,
        "dtype": dtype,
        "weight_dtype": weight_dtype,
        "shard_mode": shard_mode,
        "ragged_buffer_factor": 2.0,
        "check_vma": False,
        "mlp_bias": True,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
        "float32_gate_logits": True,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=False, prefetch_fsdp_weights=False, prefetch_fsdp_defer_grad_reduce_scatter=False, **common
    )
    nopf_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True, prefetch_fsdp_weights=False, prefetch_fsdp_defer_grad_reduce_scatter=False, **common
    )
    pf_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True, prefetch_fsdp_weights=True, prefetch_fsdp_defer_grad_reduce_scatter=defer_rs, **common
    )
    ref_loss, ref_grads, _, _ = _run_ep_dedup_stack(ref_cfg, length=length, use_bs=False)
    nopf_loss, nopf_grads, nopf_ctx, nopf_jpr = _run_ep_dedup_stack(
        nopf_cfg, length=length, use_bs=True, trace_jaxpr=True
    )
    pf_loss, pf_grads, pf_ctx, pf_jpr = _run_ep_dedup_stack(pf_cfg, length=length, use_bs=True, trace_jaxpr=True)

    self.assertFalse(nopf_ctx.use_fsdp_prefetch)
    self.assertEqual(nopf_ctx.ep_gather_specs, ())
    self.assertEqual(nopf_ctx.gather_dtypes, ())
    self.assertTrue(pf_ctx.use_fsdp_prefetch)
    self.assertEqual(pf_ctx.defer_grad_reduce_scatter, defer_rs)
    self.assertEqual(sum(sp is not None for sp in pf_ctx.ep_gather_specs), 5)

    # `prefetch_fsdp_weights=False` emits no floating-point weight all_gather or reduce_scatter in the jaxpr.
    nopf_w_ags = [
        e
        for e in _iter_jaxpr_eqns(nopf_jpr)
        if e.primitive.name in ("all_gather", "all_gather_reduced")
        and jnp.issubdtype(e.outvars[0].aval.dtype, jnp.floating)
    ]
    self.assertEmpty(nopf_w_ags)

    ag_prim = "all_gather_reduced" if shard_mode == "explicit" else "all_gather"
    ag_counts = collections.Counter()
    rs_counts = collections.Counter()
    for e in _iter_jaxpr_eqns(pf_jpr):
      if e.primitive.name == ag_prim and jnp.issubdtype(e.outvars[0].aval.dtype, jnp.floating):
        ag_counts[(tuple(e.outvars[0].aval.shape), str(e.outvars[0].aval.dtype))] += 1
      elif e.primitive.name == "unreduced_reduce_scatter":
        rs_counts[(tuple(e.invars[0].aval.shape), str(e.invars[0].aval.dtype))] += 1

    # length=3: fwd emits w_0 + w_1 prefetch + 1 scan-body prefetch (3); bwd emits w_2 + w_1 + 1 scan-body prefetch (3).
    expected_ag = {
        ((16, 8), dtype): 6,  # pre_proj
        ((8, 16), dtype): 6,  # post_proj
        ((16, 12), dtype): 6,  # shared_up
        ((12, 16), dtype): 6,  # shared_down
        ((16, 4), "float32"): 6,  # fp32_proj stays float32
    }
    self.assertEqual(dict(ag_counts), expected_ag)
    # Routed MoE weights `(8, 16, 16)` and biases `(8, 16)` are never all-gathered.
    self.assertFalse(any(shape[0] == 8 and len(shape) == 3 for shape, _ in ag_counts))
    self.assertFalse(any(shape == (8, 16) and dt == "float32" and dtype == "bfloat16" for shape, dt in ag_counts))
    if shard_mode == "explicit":
      # Exact 1 reduce-scatter per layer slot (layer 2, mid scan body, layer 0).
      self.assertEqual(dict(rs_counts), {k: 3 for k in expected_ag})
      self.assertEqual(sum(bool(ax) for ax in pf_ctx.replicated_red_axes), 1)
    else:
      self.assertEmpty(rs_counts)

    self.assertTrue(np.isfinite(pf_loss))
    np.testing.assert_allclose(pf_loss, ref_loss, rtol=rtol, atol=atol, equal_nan=False)
    np.testing.assert_allclose(pf_loss, nopf_loss, rtol=rtol, atol=atol, equal_nan=False)
    pf_rtol = 2e-2 if dtype == "bfloat16" else rtol
    pf_atol = 2e-3 if dtype == "bfloat16" else atol
    self._assert_grads_close(pf_grads, ref_grads, rtol=rtol, atol=atol)
    self._assert_grads_close(pf_grads, nopf_grads, rtol=pf_rtol, atol=pf_atol)

  # PR coverage: `test_ep_weight_dedup_eligibility_rules`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("dp2_ep2", 2, 1, 2, 4),
      ("cp2_ep2", 1, 2, 2, 8),
  )
  def test_ep_weight_dedup_with_dp_or_cp_explicit_parity(self, dp: int, cp: int, ep: int, seq_len: int):
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_routing_groups": 2,
        "topk_routing_group": 1,
        "ici_data_parallelism": dp,
        "ici_fsdp_parallelism": 1,
        "ici_context_parallelism": cp,
        "ici_expert_parallelism": ep,
        "per_device_batch_size": 2,
        "max_target_length": seq_len,
        "dtype": "float32",
        "weight_dtype": "float32",
        "shard_mode": "explicit",
        "ragged_buffer_factor": 2.0,
        "check_vma": False,
        "float32_gate_logits": True,
    }
    ref_cfg = _tiny_dsv3_ragged_cfg(enable_batch_split=False, prefetch_fsdp_weights=False, **common)
    pf_cfg = _tiny_dsv3_ragged_cfg(
        enable_batch_split=True, prefetch_fsdp_weights=True, prefetch_fsdp_defer_grad_reduce_scatter=True, **common
    )
    ref_loss, ref_grads, _, _ = _run_ep_dedup_stack(ref_cfg, length=1, use_bs=False)
    pf_loss, pf_grads, pf_ctx, _ = _run_ep_dedup_stack(pf_cfg, length=1, use_bs=True)
    self.assertTrue(pf_ctx.use_fsdp_prefetch)
    self.assertEqual(sum(sp is not None for sp in pf_ctx.ep_gather_specs), 5)
    np.testing.assert_allclose(pf_loss, ref_loss, rtol=2e-4, atol=2e-5, equal_nan=False)
    self._assert_grads_close(pf_grads, ref_grads, rtol=2e-4, atol=2e-5)

  # PR coverage: `test_ep_weight_dedup_eligibility_rules`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("explicit", "explicit"),
      ("auto", "auto"),
  )
  def test_ep4_fsdp1_dsv3_decoder_deduplicates_attn_and_shared(self, shard_mode: str):
    common = {
        "num_moe_layers": 2,
        "first_num_dense_layers": 1,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_routing_groups": 2,
        "topk_routing_group": 1,
        "ici_data_parallelism": -1,
        "ici_fsdp_parallelism": 1,
        "ici_expert_parallelism": 4,
        "per_device_batch_size": 2,
        "dtype": "bfloat16",
        "weight_dtype": "float32",
        "shard_mode": shard_mode,
        "ragged_buffer_factor": 2.0,
        "check_vma": False,
        "logits_dot_in_fp32": False,
        "use_iota_embed": True,
        "float32_gate_logits": True,
    }

    def _run(use_bs: bool, prefetch: bool):
      cfg = _tiny_dsv3_ragged_cfg(
          enable_batch_split=use_bs,
          prefetch_fsdp_weights=prefetch,
          prefetch_fsdp_defer_grad_reduce_scatter=prefetch,
          **common,
      )
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
        dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
        emb = Embed(
            num_embeddings=cfg.vocab_size,
            num_features=cfg.emb_dim,
            dtype=cfg.dtype,
            embedding_init=nn.initializers.normal(stddev=0.5),
            config=cfg,
            mesh=mesh,
            rngs=nnx.Rngs(params=1),
        )
        nnx.pop(dec, nnx.RngState, nnx.RngCount)
        dec = bst._shard_nnx_module(dec, mesh)  # pylint: disable=protected-access
        emb = bst._shard_nnx_module(emb, mesh)  # pylint: disable=protected-access
        gd, params, state = nnx.split(dec, nnx.Param, ...)
        b, t = cfg.global_batch_size_to_train_on, cfg.max_target_length
        ids = jax.random.randint(jax.random.PRNGKey(42), (b, t), 0, cfg.vocab_size)
        pos = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None], (b, t))
        seg = jnp.ones((b, t), dtype=jnp.int32)
        if cfg.shard_mode == ShardMode.EXPLICIT:
          dsh = jax.sharding.NamedSharding(
              mesh,
              sharding.logical_to_mesh_axes(
                  ("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules
              ),
          )
          ids, pos, seg = jax.device_put(ids, dsh), jax.device_put(pos, dsh), jax.device_put(seg, dsh)

        def loss_fn(p):
          m = nnx.merge(gd, p, state, copy=True)
          logits, _, _ = m(emb, ids, pos, decoder_segment_ids=seg, deterministic=True, model_mode=MODEL_MODE_TRAIN)
          return jnp.mean(logits.astype(jnp.float32) ** 2)

        lo = jax.jit(jax.value_and_grad(loss_fn)).lower(params)
        shlo = lo.as_text()
        comp = lo.compile()
        hlo = comp.as_text()
        loss, grads = comp(params)
      w_shapes = ("[16,8]", "[8,4,4]", "[16,10]", "[8,4,6]", "[4,4,16]", "[16,16]")
      h_ag_w = sum("all-gather(" in ln and any(s in ln for s in w_shapes) for ln in hlo.splitlines())
      h_ag_exp = sum("all-gather(" in ln and "[8,16,16]" in ln for ln in hlo.splitlines())
      h_ar_gate = len(re.findall(r"stablehlo\.all_reduce[\s\S]{0,400}?tensor<16x8xf32>", shlo))
      sag_bf16 = len(re.findall(r"stablehlo\.all_gather[\s\S]{0,400}?tensor<[^>]*bf16>", shlo))
      sag_f32 = len(re.findall(r"stablehlo\.all_gather[\s\S]{0,400}?tensor<[^>]*f32>", shlo))
      srs_bf16 = len(re.findall(r"stablehlo\.reduce_scatter[\s\S]{0,400}?tensor<[^>]*bf16>", shlo))
      srs_f32 = len(re.findall(r"stablehlo\.reduce_scatter[\s\S]{0,400}?tensor<[^>]*f32>", shlo))
      return np.asarray(loss), grads, h_ag_w, h_ag_exp, h_ar_gate, sag_bf16, sag_f32, srs_bf16, srs_f32

    nopf_loss, nopf_grads, nopf_ag, nopf_exp, _, _, _, _, _ = _run(True, False)
    pf_loss, pf_grads, pf_ag, pf_exp, pf_ar_gate, sag_bf16, sag_f32, srs_bf16, srs_f32 = _run(True, True)
    self.assertEqual(nopf_exp, 0)
    self.assertEqual(pf_exp, 0)
    self.assertGreaterEqual(sag_bf16, 32)
    self.assertEqual(sag_f32, 0)
    # 2 MoE layers * 8 attn+shared weights * 2 (fwd+bwd) = 32 fewer all-gathers (64 -> 32; 1 dense layer adds constant AGs).
    self.assertEqual(nopf_ag - pf_ag, 32)
    if shard_mode == "explicit":
      self.assertEqual(pf_ar_gate, 2)
      self.assertEqual(srs_bf16, 16)
      self.assertEqual(srs_f32, 0)
    np.testing.assert_allclose(pf_loss, nopf_loss, rtol=5e-2, atol=5e-3, equal_nan=False)
    self._assert_grads_close(pf_grads, nopf_grads, rtol=5e-2, atol=5e-3)

  # PR coverage: `test_ep_weight_dedup_eligibility_rules`.
  @pytest.mark.scheduled_only
  def test_ep4_fsdp1_dsv3_decoder_bs_off_explicit_with_prefetch(self):
    cfg = _tiny_dsv3_ragged_cfg(
        num_moe_layers=1,
        first_num_dense_layers=1,
        num_experts=8,
        num_experts_per_tok=2,
        n_routing_groups=2,
        topk_routing_group=1,
        ici_data_parallelism=-1,
        ici_fsdp_parallelism=1,
        ici_expert_parallelism=4,
        per_device_batch_size=2,
        dtype="bfloat16",
        weight_dtype="float32",
        shard_mode="explicit",
        ragged_buffer_factor=2.0,
        enable_batch_split=False,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        check_vma=False,
        logits_dot_in_fp32=False,
        use_iota_embed=True,
        float32_gate_logits=True,
    )
    loss, grads, _ = _run_with_custom_segments(cfg, lambda b, s: np.ones((b, s), dtype=np.int32))
    self.assertTrue(np.isfinite(loss))
    for g in jax.tree_util.tree_leaves(grads):
      self.assertTrue(np.all(np.isfinite(np.asarray(g, dtype=np.float32))))

  # PR coverage: `test_ep_weight_dedup_eligibility_rules`.
  @pytest.mark.scheduled_only
  def test_fsdp2_ep2_leaves_ep_dedup_inactive(self):
    cfg = _tiny_dsv3_ragged_cfg(
        num_moe_layers=1,
        first_num_dense_layers=0,
        num_experts=8,
        num_experts_per_tok=2,
        n_routing_groups=2,
        topk_routing_group=1,
        ici_data_parallelism=-1,
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
        per_device_batch_size=2,
        dtype="bfloat16",
        weight_dtype="float32",
        shard_mode="explicit",
        ragged_buffer_factor=2.0,
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        check_vma=False,
    )
    loss, _, ctx, _ = _run_ep_dedup_stack(cfg, length=1, use_bs=True)
    self.assertTrue(np.isfinite(loss))
    self.assertTrue(ctx.use_fsdp_prefetch)
    self.assertEqual(ctx.ep_gather_specs, ())
    self.assertEqual(ctx.ep_layer_shardings, ())
    self.assertEqual(ctx.gather_dtypes, ())

  @classmethod
  def tearDownClass(cls):
    jax.clear_caches()
    super().tearDownClass()


if __name__ == "__main__":
  absltest.main()
