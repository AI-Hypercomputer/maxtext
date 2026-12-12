# Copyright 2026 Google LLC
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

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR, MODEL_MODE_TRAIN, ShardMode
from maxtext.configs import pyconfig
from maxtext.layers import batch_split
from maxtext.layers import batch_split_auto
from maxtext.layers import batch_split_inhomogeneous
from maxtext.layers import moe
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

  def __init__(self, cfg, mesh, *, rngs: nnx.Rngs, post_norm: bool = False):
    self.config = cfg
    self.mesh = mesh
    self.post_norm = post_norm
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
    h = inputs + jnp.einsum("bse,ef->bsf", inputs, self.pre_proj[...])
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


def _init_tiny_ragged_stack(cfg, mesh, *, length: int, post_norm: bool = False):
  """Builds a sharded `_TinyRaggedMoELayer` stack using `nnx.eval_shape` + deterministic NumPy arrays."""

  def _make():
    stack = nnx_scan.create_scanned_layers(
        lambda r: _TinyRaggedMoELayer(cfg, mesh, rngs=r, post_norm=post_norm),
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
):
  """Runs a lightweight scanned ragged MoE stack in reference vs batch-split mode and returns parity tuples."""
  mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
  with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules), jax.set_mesh(mesh):
    gd_ref, params, state = _init_tiny_ragged_stack(ref_cfg, mesh, length=length, post_norm=post_norm)

    def _make_bs():
      stack = nnx_scan.create_scanned_layers(
          lambda r: _TinyRaggedMoELayer(bs_cfg, mesh, rngs=r, post_norm=post_norm),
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
              remat_policy=None,
              prevent_cse=False,
              slot=None,
              previous_chunk=None,
          )
          if out is None:
            raise AssertionError("enable_batch_split=True unexpectedly fell back to the regular scan")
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

    ref_res = _run_one(gd_ref, ref_cfg, use_bs=False)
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

  def _assert_tiny_homo_parity(self, ref_cfg, bs_cfg, *, length: int, segment_ids_fn=None):
    """Asserts fast scanned-layer homogeneous ragged batch-split loss/grad/LB/bias/overflow parity."""
    (ref_loss, ref_grads, ref_inter), (bs_loss, bs_grads, bs_inter), bs_spy, nested_spy = _run_tiny_ragged_stack(
        ref_cfg, bs_cfg, length=length, post_norm=False, segment_ids_fn=segment_ids_fn
    )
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
          rtol=2e-4,
          atol=2e-5,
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

  @classmethod
  def tearDownClass(cls):
    jax.clear_caches()
    super().tearDownClass()


if __name__ == "__main__":
  absltest.main()
