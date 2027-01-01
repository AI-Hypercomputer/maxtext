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

"""Multi-device CPU parity and unit tests for generalized batch-split (`enable_batch_split`)."""

from __future__ import annotations

import types
import unittest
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

from maxtext.common.common_types import (
    DECODING_ACTIVE_SEQUENCE_INDICATOR,
    MODEL_MODE_TRAIN,
    ShardMode,
)
from maxtext.configs import pyconfig
from maxtext.layers import batch_split
from maxtext.layers import fsdp_prefetch_overlap_transform
from maxtext.layers.embeddings import Embed
from maxtext.layers.nnx_decoders import NNXDecoder
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path


def _make_dsv3_config(num_moe_layers: int, first_num_dense_layers: int = 1, **overrides):
  """Builds a tiny DeepSeek-V3 config suitable for 4+ device (DP=auto, FSDP=2, EP=2) CPU testing."""
  total_layers = first_num_dense_layers + num_moe_layers
  defaults = {
      "model_name": "deepseek3-671b",
      "decoder_block": "deepseek",
      "override_model_config": True,
      "run_name": "batch_split_unit_test",
      "base_emb_dim": 32,
      "base_mlp_dim": 64,
      "base_moe_mlp_dim": 32,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 4,
      "head_dim": 8,
      "q_lora_rank": 16,
      "kv_lora_rank": 16,
      "qk_nope_head_dim": 4,
      "qk_rope_head_dim": 4,
      "v_head_dim": 8,
      "vocab_size": 64,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "n_routing_groups": 2,
      "topk_routing_group": 1,
      "shared_experts": 1,
      "first_num_dense_layers": first_num_dense_layers,
      "base_num_decoder_layers": total_layers,
      "num_decoder_layers": total_layers,
      "max_target_length": 8,
      "per_device_batch_size": 2.0,
      "ici_data_parallelism": -1,
      "ici_fsdp_parallelism": 2,
      "ici_expert_parallelism": 2,
      "ici_tensor_parallelism": 1,
      "scan_layers": True,
      "sparse_matmul": True,
      "use_ring_of_experts": True,
      "use_ragged_sort": False,
      "megablox": False,
      "use_tokamax_gmm": False,
      "attention": "dot_product",
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "remat_policy": "full",
      "dropout_rate": 0.0,
      "load_balance_loss_weight": 0.0,
      "routed_bias": True,
      "routed_bias_update_rate": 0.0,
      "routed_score_func": "sigmoid",
      "enable_batch_split": False,
      "prefetch_fsdp_weights": False,
      "prefetch_fsdp_defer_grad_reduce_scatter": False,
      "shard_mode": "explicit",
      "param_scan_axis": 1,
      "skip_jax_distributed_system": True,
  }
  defaults.update(overrides)
  args = ["", get_test_config_path()]
  for k, v in defaults.items():
    args.append(f"{k}={v}")
  return pyconfig.initialize(args)


def _make_mesh(cfg):
  return maxtext_utils.get_mesh_from_config(cfg)


def _shard_nnx_module(module, mesh):
  graphdef, state = nnx.split(module)
  state = jax.tree.map(jax.device_put, state, sharding.nnx_construct_named_sharding(state, mesh))
  return nnx.merge(graphdef, state)


# Module-level cache of (ref_loss, ref_grads, ref_inter, reused_bundle) keyed by config so tests sharing a reference
# avoid redundant NNXDecoder initialization and XLA compilation without forcing setUpClass xdist serialization.
_REF_CACHE: dict[tuple, tuple] = {}
_MAX_REF_CACHE = 16


def _freeze(val):
  if isinstance(val, dict):
    return tuple(sorted((k, _freeze(v)) for k, v in val.items()))
  if isinstance(val, (list, tuple)):
    return tuple(_freeze(v) for v in val)
  if isinstance(val, set):
    return frozenset(_freeze(v) for v in val)
  if isinstance(val, np.ndarray):
    return (val.shape, str(val.dtype), val.tobytes())
  return val


def _cfg_cache_key(cfg) -> tuple:
  keys = getattr(cfg, "keys", None)
  if isinstance(keys, dict):
    return tuple(sorted((k, _freeze(v)) for k, v in keys.items()))
  return (id(cfg),)


def _with_sharding(tree, mesh):
  return jax.tree.map(
      lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s) if hasattr(x, "shape") else x,
      tree,
      sharding.nnx_construct_named_sharding(tree, mesh),
  )


def _eval_decoder_graphdef(cfg, mesh):
  """Extracts `NNXDecoder` `(graphdef, param_avals, state_avals)` via `nnx.eval_shape` without allocating arrays."""

  def _init():
    d = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
    nnx.pop(d, nnx.RngState, nnx.RngCount)
    return d

  return nnx.split(nnx.eval_shape(_init), nnx.Param, ...)


def _trees_compatible(a, b) -> bool:
  la, da = jax.tree_util.tree_flatten(a)
  lb, db = jax.tree_util.tree_flatten(b)
  if da != db or len(la) != len(lb):
    return False
  return all(
      getattr(x, "shape", None) == getattr(y, "shape", None) and getattr(x, "dtype", None) == getattr(y, "dtype", None)
      for x, y in zip(la, lb)
  )


def _trace_loss_and_grads_abstract(cfg):
  """Traces forward+backward of `NNXDecoder` with zero eager init/compile; returns `(loss_aval, grad_avals)`."""
  mesh = _make_mesh(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):

    def _init():
      d = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      e = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=0.5),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(params=1),
      )
      nnx.pop(d, nnx.RngState, nnx.RngCount)
      return d, e

    decoder, shared_emb = nnx.eval_shape(_init)
    graphdef, params, state = nnx.split(decoder, nnx.Param, ...)
    emb_gd, emb_st = nnx.split(shared_emb)
    params_sh = _with_sharding(params, mesh)
    state_sh = _with_sharding(state, mesh)
    emb_sh = _with_sharding(emb_st, mesh)

    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    data_sharding = (
        jax.sharding.NamedSharding(
            mesh,
            sharding.logical_to_mesh_axes(("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules),
        )
        if cfg.shard_mode == ShardMode.EXPLICIT
        else None
    )
    ids = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=data_sharding)
    segment_ids = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=data_sharding)
    positions = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=data_sharding)

    def trace_fn(p, st, est, tok_ids, seg_ids, pos):
      emb = nnx.merge(emb_gd, est, copy=True)

      def loss_fn(p_):
        m = nnx.merge(graphdef, p_, st, copy=True)
        logits, _, _ = m(
            emb,
            tok_ids,
            pos,
            decoder_segment_ids=seg_ids,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.mean(logits.astype(jnp.float32) ** 2)

      return jax.value_and_grad(loss_fn)(p)

    return jax.eval_shape(trace_fn, params_sh, state_sh, emb_sh, ids, segment_ids, positions)


def _run_loss_and_grads_with_bundle(cfg, *, reused: tuple | None = None):
  """Runs a jitted forward+backward pass on NNXDecoder; returns `(loss, grads, intermediates, reusable_bundle)`."""
  mesh = _make_mesh(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
    graphdef = None
    bundle = None
    if reused is not None:
      params_r, state_r, shared_emb_r, ids_r, seg_r, pos_r = reused
      try:
        gd_bs, p_abs, st_abs = _eval_decoder_graphdef(cfg, mesh)
      except ValueError:  # Abstract init can reject scan metadata axes (e.g. DeepSeek-V4); init fully.
        gd_bs = p_abs = st_abs = None
      if gd_bs is not None and _trees_compatible(params_r, p_abs) and _trees_compatible(state_r, st_abs):
        graphdef, params, state = gd_bs, params_r, state_r
        shared_emb, ids, segment_ids, positions = shared_emb_r, ids_r, seg_r, pos_r
        bundle = reused

    if graphdef is None:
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
      decoder = _shard_nnx_module(decoder, mesh)
      shared_emb = _shard_nnx_module(shared_emb, mesh)

      batch = cfg.global_batch_size_to_train_on
      seq_len = cfg.max_target_length
      ids = jax.random.randint(jax.random.PRNGKey(42), (batch, seq_len), 0, cfg.vocab_size)
      segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR, dtype=jnp.int32)
      positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None], (batch, seq_len))
      if cfg.shard_mode == ShardMode.EXPLICIT:
        batch_pspec = sharding.logical_to_mesh_axes(
            ("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules
        )
        data_sharding = jax.sharding.NamedSharding(mesh, batch_pspec)
        ids = jax.device_put(ids, data_sharding)
        segment_ids = jax.device_put(segment_ids, data_sharding)
        positions = jax.device_put(positions, data_sharding)

      graphdef, params, state = nnx.split(decoder, nnx.Param, ...)
      bundle = (params, state, shared_emb, ids, segment_ids, positions)

    def loss_fn(p):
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
      # Fold sown moe_lb_loss into total loss so its gradients are verified too.
      inter_dict = inter.to_pure_dict() if len(inter) > 0 else {}
      lb_vals = _find_by_suffix(inter_dict, "moe_lb_loss")
      if lb_vals:
        lb_stacked = jnp.concatenate([jnp.ravel(jnp.asarray(v[0] if isinstance(v, tuple) else v)) for v in lb_vals])
        loss = loss + (jnp.sum(lb_stacked) if cfg.routed_score_func == "sigmoid" else jnp.mean(lb_stacked))
      return loss, inter_dict

    (loss, inter_dict), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
    return np.asarray(loss), grads, inter_dict, bundle


def _run_loss_and_grads(cfg, *, reused: tuple | None = None):
  """Runs a jitted forward+backward pass on NNXDecoder and returns `(loss, grads, intermediates)`."""
  loss, grads, inter_dict, _ = _run_loss_and_grads_with_bundle(cfg, reused=reused)
  return loss, grads, inter_dict


def _cached_ref_run(ref_cfg):
  key = _cfg_cache_key(ref_cfg)
  if key not in _REF_CACHE:
    if len(_REF_CACHE) >= _MAX_REF_CACHE:
      _REF_CACHE.clear()
    _REF_CACHE[key] = _run_loss_and_grads_with_bundle(ref_cfg)
  return _REF_CACHE[key]


def _find_by_suffix(tree: dict, suffix: str) -> list:
  found = []
  for k, v in tree.items():
    if k == suffix:
      found.append(v)
    elif isinstance(v, dict):
      found.extend(_find_by_suffix(v, suffix))
  return found


class BatchSplitConfigValidationTest(unittest.TestCase):
  """Tests config validation rules for `enable_batch_split`."""

  def test_rejects_incompatible_flags(self):
    with self.assertRaisesRegex(ValueError, "scan_layers=True"):
      _make_dsv3_config(num_moe_layers=2, enable_batch_split=True, scan_layers=False)
    with self.assertRaisesRegex(ValueError, "use_batch_split_schedule"):
      _make_dsv3_config(num_moe_layers=2, enable_batch_split=True, use_batch_split_schedule=True)

  def test_unsupported_moe_config_warns_instead_of_failing(self):
    # Ragged all-to-all with default dropless buffer (-1) and EP > 1 warns about buffer sizing instead of failing or
    # claiming use_ring_of_experts=True is required.
    with mock.patch.object(max_logging, "warning") as warn:
      cfg_ragged = _make_dsv3_config(num_moe_layers=2, enable_batch_split=True, use_ring_of_experts=False)
    self.assertFalse(any("use_ring_of_experts=True" in str(c.args[0]) for c in warn.call_args_list))
    self.assertTrue(any("min(EP, E/k)" in str(c.args[0]) for c in warn.call_args_list))
    self.assertEqual(batch_split.common_unsupported_reasons(cfg_ragged), [])

    # Unsupported MoE configs (e.g. sparse_matmul=False) do not fail config validation and fall back with a warning.
    cfg_unsupported = _make_dsv3_config(
        num_moe_layers=2,
        enable_batch_split=True,
        sparse_matmul=False,
        use_ring_of_experts=False,
        shard_mode="auto",
    )
    self.assertIn("sparse_matmul=True", batch_split.common_unsupported_reasons(cfg_unsupported))
    if jax.device_count() >= 4:
      batch_split._FALLBACK_WARNED.clear()  # pylint: disable=protected-access
      with mock.patch.object(max_logging, "warning") as warn:
        _trace_loss_and_grads_abstract(cfg_unsupported)
      self.assertTrue(any("sparse_matmul=True" in str(c.args[0]) for c in warn.call_args_list))

  def test_rl_config_validates_batch_split_flags(self):
    with self.assertRaisesRegex(ValueError, "scan_layers=True"):
      pyconfig.types.RLConfig(run_name="rl_bs_test", model_name="qwen3-4b", enable_batch_split=True, scan_layers=False)
    with self.assertRaisesRegex(ValueError, "use_batch_split_schedule"):
      pyconfig.types.RLConfig(
          run_name="rl_bs_test", model_name="qwen3-4b", enable_batch_split=True, use_batch_split_schedule=True
      )
    with self.assertRaisesRegex(ValueError, "use_lineage"):
      pyconfig.types.RLConfig(run_name="rl_bs_test", model_name="qwen3-4b", enable_batch_split=True, use_lineage=True)

  def test_explicit_reshard_rechecks_local_batch_and_split_guards_odd_batch(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires at least 4 simulated CPU devices, got {jax.device_count()}")
    devices = np.array(jax.devices()[:4]).reshape((2, 2))
    mesh = jax.sharding.Mesh(
        devices, ("fsdp", "expert"), axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit)
    )
    rules = (
        ("activation_batch", ("fsdp", "expert")),
        ("activation_norm_length", None),
        ("activation_embed", None),
    )
    cfg = mock.MagicMock(shard_mode=ShardMode.EXPLICIT, logical_axis_rules=rules)
    with nn_partitioning.axis_rules(rules), jax.set_mesh(mesh):
      # Incoming sharding has per-device batch 2 (passes pre-check), but resharding to
      # `activation_batch=("fsdp", "expert")` drops per-device batch to 1.
      pspec = jax.sharding.PartitionSpec
      x_in = jax.device_put(jnp.zeros((4, 8, 16), jnp.float32), jax.sharding.NamedSharding(mesh, pspec("fsdp")))
      self.assertIsNone(batch_split.local_batch_split_reason(x_in, mesh, cfg))
      x_resharded = batch_split._maybe_reshard_explicit_3d_input(x_in, mesh, cfg)  # pylint: disable=protected-access
      reason = batch_split.local_batch_split_reason(x_resharded, mesh, cfg)
      self.assertIsNotNone(reason)
      self.assertIn("per-device batch 1", reason)
      with self.assertRaisesRegex(ValueError, "per-device batch 1"):
        batch_split._split_array_microbatches(  # pylint: disable=protected-access
            x_resharded, pspec(("fsdp", "expert"), None, None), mesh, False
        )
      x_odd = jax.device_put(
          jnp.zeros((6, 8, 16), jnp.float32), jax.sharding.NamedSharding(mesh, pspec("fsdp", None, None))
      )
      with self.assertRaisesRegex(ValueError, "per-device batch 3"):
        batch_split._split_array_microbatches(  # pylint: disable=protected-access
            x_odd, pspec("fsdp", None, None), mesh, False
        )

  def test_dspark_target_slots_and_hash_routing_fall_back(self):
    """Verifies DSpark target capture and per-module `is_hash_routing=True` trigger clean fallbacks."""

    class _FakeRoutedMoE(nnx.Module):
      """Minimal routed-MoE stub exposing `is_hash_routing` for fallback tests."""

      def __init__(self, is_hash_routing: bool):
        self.is_hash_routing = is_hash_routing

      def batch_split_route(self, *args, **kwargs):
        del args, kwargs
        raise NotImplementedError

      def batch_split_experts(self, *args, **kwargs):
        del args, kwargs
        raise NotImplementedError

    class _FakeLayer(nnx.Module):

      def __init__(self, is_hash_routing: bool):
        self.mlp = _FakeRoutedMoE(is_hash_routing)

      def __call__(self, inputs, model_mode=MODEL_MODE_TRAIN):
        del model_mode
        return inputs

    cfg = types.SimpleNamespace(
        sparse_matmul=True,
        use_ring_of_experts=True,
        parameter_memory_host_offload=False,
    )
    fake_decoder = types.SimpleNamespace(
        model_mode=MODEL_MODE_TRAIN,
        config=cfg,
        disable_quant_stats_update=False,
    )
    with mock.patch.object(batch_split, "warn_fallback") as warn:
      res = NNXDecoder._maybe_apply_layers_with_batch_split(  # pylint: disable=protected-access
          fake_decoder,
          _FakeLayer(is_hash_routing=False),
          jnp.zeros((2, 4, 8)),
          length=2,
          kv_caches_stacked=None,
          skip_block_remat=True,
          metadata_axis_name="layers",
          forced_routed_experts_scanned=None,
          dspark_target_slots_scanned=jnp.zeros((2, 1), dtype=jnp.int32),
          track_indexer_state=False,
      )
    self.assertIsNone(res)
    self.assertTrue(any("dspark_target_slots_scanned" in str(c.args[1]) for c in warn.call_args_list))

    reasons_hash = batch_split.unsupported_reasons(_FakeLayer(is_hash_routing=True), cfg)
    self.assertTrue(any("is_hash_routing=True" in r for r in reasons_hash))
    self.assertEqual(batch_split.unsupported_reasons(_FakeLayer(is_hash_routing=False), cfg), [])


class BatchSplitGradParityTest(parameterized.TestCase):
  """Verifies forward loss, parameter gradients, moe_lb_loss, and moe_bias_updates parity."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires at least 4 simulated CPU devices, got {jax.device_count()}")

  def _assert_parity(
      self,
      num_moe_layers: int,
      *,
      expect_batch_split_used: bool = True,
      rtol: float = 2e-4,
      atol: float = 2e-5,
      **overrides,
  ):
    """Asserts loss, gradient, and aux metric parity between regular and batch-split DeepSeek-V3 runs."""
    self._assert_cfg_pair_parity(
        _make_dsv3_config(num_moe_layers=num_moe_layers, enable_batch_split=False, **overrides),
        _make_dsv3_config(num_moe_layers=num_moe_layers, enable_batch_split=True, **overrides),
        expect_batch_split_used=expect_batch_split_used,
        rtol=rtol,
        atol=atol,
    )

  @pytest.mark.xdist_group("batch_split_dsv3_pr")
  def test_dsv3_explicit_prefetch_deferred_rs_lb_and_bias_1_layer(self):
    """Fast PR smoke test: homogeneous DeepSeek-V3 explicit + prefetch + deferred RS + LB loss + bias updates."""
    common = {
        "num_moe_layers": 1,
        "first_num_dense_layers": 0,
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
        "shard_mode": "explicit",
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
        "moe_topk_before_ep_all_gather": True,
    }
    self._assert_cfg_pair_parity(
        _make_dsv3_config(
            enable_batch_split=False,
            prefetch_fsdp_weights=False,
            prefetch_fsdp_defer_grad_reduce_scatter=False,
            **common,
        ),
        _make_dsv3_config(
            enable_batch_split=True,
            prefetch_fsdp_weights=True,
            prefetch_fsdp_defer_grad_reduce_scatter=True,
            **common,
        ),
    )

  # PR coverage: `test_dsv3_explicit_prefetch_deferred_rs_lb_and_bias_1_layer` and `test_mixtral_...` (2 layers).
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("1_layer", 1),
      ("2_layers", 2),
      ("4_layers", 4),
      ("5_layers", 5),
      ("7_layers_ordered", 7),
  )
  def test_explicit_with_fsdp_prefetch_and_deferred_rs(self, num_moe_layers):
    self._assert_parity(
        num_moe_layers=num_moe_layers,
        shard_mode="explicit",
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
    )

  # PR coverage: `test_dsv3_explicit_prefetch_deferred_rs_lb_and_bias_1_layer` and `test_mixtral_...`.
  @pytest.mark.scheduled_only
  def test_explicit_batch_split_prefetch_vs_regular_scan(self):
    ref_cfg = _make_dsv3_config(
        num_moe_layers=4,
        shard_mode="explicit",
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        enable_batch_split=False,
    )
    bs_cfg = _make_dsv3_config(
        num_moe_layers=4,
        shard_mode="explicit",
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        enable_batch_split=True,
    )
    self._assert_cfg_pair_parity(ref_cfg, bs_cfg)

  # PR coverage: `batch_split_auto_test.py::AutoBoundaryToyTest::test_remat_around_the_boundary_is_rewrapped_...`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("custom_1_layer", 1, 0, "custom"),
      ("custom_5_layers", 5, 1, "custom"),
      ("minimal_with_context_4_layers", 4, 0, "minimal_with_context"),
  )
  def test_selective_remat_policy_parity(self, num_moe_layers, first_num_dense_layers, remat_policy):
    extra = {}
    if remat_policy == "custom":
      extra = {
          "context": "device",
          "out_proj": "device",
          "decoder_layer_input": "device",
          "query_wa_proj": "device",
          "kv_wa_proj": "device",
          "mla_q": "device",
          "mla_kv": "device",
          "moe_routing_maps": "device",
      }
    common = {
        "num_moe_layers": num_moe_layers,
        "first_num_dense_layers": first_num_dense_layers,
        "base_mlp_dim": 32,
        "shard_mode": "explicit",
        "remat_policy": remat_policy,
        "moe_topk_before_ep_all_gather": True,
        "moe_use_megatron_seq_aux_loss": True,
        "load_balance_loss_weight": 0.01,
        "routed_bias_update_rate": 0.001,
    } | extra
    # Compare against regular scan (`prefetch_fsdp_weights=False`) because `fsdp_prefetch.py` leaves
    # non-parameter NNX state read-only and drops sown `moe_lb_loss` / `moe_bias_updates`, whereas
    # `batch_split.py` preserves both.
    ref_cfg = _make_dsv3_config(
        enable_batch_split=False,
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
        **common,
    )
    bs_cfg = _make_dsv3_config(
        enable_batch_split=True,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        **common,
    )
    self._assert_cfg_pair_parity(ref_cfg, bs_cfg, check_aux=True)

  # PR coverage: `batch_split_auto_test.py::FutureModelAutoTest::test_engages_and_matches_the_regular_scan`.
  @pytest.mark.scheduled_only
  def test_explicit_without_fsdp_prefetch(self):
    self._assert_parity(
        num_moe_layers=4,
        shard_mode="explicit",
        prefetch_fsdp_weights=False,
        prefetch_fsdp_defer_grad_reduce_scatter=False,
    )

  # PR coverage: `batch_split_inhomogeneous_test.py::test_gpt_oss_20b_...` (auto sharding).
  @pytest.mark.scheduled_only
  def test_auto_sharding_without_prefetch(self):
    self._assert_parity(
        num_moe_layers=4,
        shard_mode="auto",
        prefetch_fsdp_weights=False,
    )

  # PR coverage: `test_mixtral_explicit_prefetch_deferred_rs_and_lb_loss` (default topk_before_ep_all_gather=False).
  @pytest.mark.scheduled_only
  def test_topk_before_ep_all_gather_false(self):
    self._assert_parity(
        num_moe_layers=4,
        shard_mode="explicit",
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        moe_topk_before_ep_all_gather=False,
    )

  # PR coverage: `test_dsv3_explicit_prefetch_deferred_rs_lb_and_bias_1_layer`.
  @pytest.mark.scheduled_only
  def test_topk_before_ep_all_gather_true(self):
    self._assert_parity(
        num_moe_layers=4,
        shard_mode="explicit",
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        moe_topk_before_ep_all_gather=True,
    )

  # PR coverage: `test_dsv3_explicit_prefetch_deferred_rs_lb_and_bias_1_layer`.
  @pytest.mark.scheduled_only
  def test_sigmoid_megatron_lb_loss_and_routed_bias_updates(self):
    self._assert_parity(
        num_moe_layers=4,
        shard_mode="explicit",
        prefetch_fsdp_weights=False,
        load_balance_loss_weight=0.05,
        routed_score_func="sigmoid",
        routed_bias=True,
        routed_bias_update_rate=0.01,
        moe_topk_before_ep_all_gather=True,
    )

  # PR coverage: `test_mixtral_explicit_prefetch_deferred_rs_and_lb_loss` (softmax LB) + DSV3 PR test (bias updates).
  @pytest.mark.scheduled_only
  def test_softmax_lb_loss_and_routed_bias_updates(self):
    self._assert_parity(
        num_moe_layers=4,
        shard_mode="explicit",
        prefetch_fsdp_weights=False,
        load_balance_loss_weight=0.05,
        routed_score_func="softmax",
        routed_bias=True,
        routed_bias_update_rate=0.01,
        moe_topk_before_ep_all_gather=True,
    )

  # PR coverage: `batch_split_robustness_test.py::BatchSplitReviewFixesTest::test_inhomogeneous_multi_sublayer_...`.
  @pytest.mark.scheduled_only
  def test_param_scan_axis_zero(self):
    self._assert_parity(
        num_moe_layers=4,
        shard_mode="explicit",
        prefetch_fsdp_weights=True,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        param_scan_axis=0,
    )

  @pytest.mark.xdist_group("batch_split_dsv3_pr")
  def test_per_device_batch_size_one_falls_back_cleanly(self):
    # pdbs=1 gives a per-shard batch of 1, which cannot be split into two microbatches.
    self._assert_parity(
        num_moe_layers=2,
        first_num_dense_layers=0,
        base_mlp_dim=32,
        expect_batch_split_used=False,
        shard_mode="explicit",
        per_device_batch_size=1.0,
        prefetch_fsdp_weights=False,
    )

  def _assert_cfg_pair_parity(
      self,
      ref_cfg,
      bs_cfg,
      *,
      expect_batch_split_used: bool = True,
      rtol: float = 2e-4,
      atol: float = 2e-5,
      check_aux: bool = False,
  ):
    """Asserts loss, gradient, and aux metric parity for a pair of reference and batch-split configs.

    Args:
      ref_cfg: Reference config (`enable_batch_split=False`).
      bs_cfg: Batch-split config (`enable_batch_split=True`).
      expect_batch_split_used: Whether `bs_cfg` must route through the batch-split pipeline. When False, both
        configs trace the same regular scan path abstractly and must never invoke batch split.
      rtol: Relative gradient tolerance when batch split is used.
      atol: Absolute gradient tolerance when batch split is used.
      check_aux: Always compare sown `moe_lb_loss` and `moe_bias_updates`, even when their weights are zero.
    """
    if not expect_batch_split_used:
      ref_loss_aval, ref_grad_avals = _trace_loss_and_grads_abstract(ref_cfg)
      with mock.patch.object(
          batch_split,
          "_custom_vjp_batch_split_pipeline",
          wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
      ) as bs_spy:
        bs_loss_aval, bs_grad_avals = _trace_loss_and_grads_abstract(bs_cfg)
      self.assertEqual(bs_spy.call_count, 0, "Batch-split pipeline engaged on a config that must fall back.")
      self.assertEqual(bs_loss_aval.shape, ref_loss_aval.shape)
      self.assertEqual(bs_loss_aval.dtype, ref_loss_aval.dtype)
      ref_items, ref_def = jax.tree_util.tree_flatten_with_path(ref_grad_avals)
      bs_items, bs_def = jax.tree_util.tree_flatten_with_path(bs_grad_avals)
      self.assertEqual(ref_def, bs_def)
      for (p, r), (_, b) in zip(ref_items, bs_items):
        self.assertEqual((b.shape, b.dtype), (r.shape, r.dtype), f"Grad aval mismatch at {jax.tree_util.keystr(p)}")
      return

    ref_loss, ref_grads, ref_inter, reused = _cached_ref_run(ref_cfg)
    with mock.patch.object(
        batch_split,
        "_custom_vjp_batch_split_pipeline",
        wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
    ) as bs_spy:
      bs_loss, bs_grads, bs_inter = _run_loss_and_grads(bs_cfg, reused=reused)

    self.assertEqual(bs_spy.call_count, 1, "Batch-split pipeline did not engage; the test silently fell back.")
    loss_tol = {"rtol": 1e-5, "atol": 1e-6}
    grad_tol = {"rtol": rtol, "atol": atol}
    aux_tol = {"rtol": 1e-5, "atol": 1e-6}
    bias_tol = {"rtol": 0.0, "atol": 1e-6}

    np.testing.assert_allclose(bs_loss, ref_loss, **loss_tol)
    ref_items, ref_def = jax.tree_util.tree_flatten_with_path(ref_grads)
    bs_items, bs_def = jax.tree_util.tree_flatten_with_path(bs_grads)
    self.assertEqual(ref_def, bs_def)
    for (p, r), (_, b) in zip(ref_items, bs_items):
      self.assertEqual(r.shape, b.shape, f"Grad shape mismatch at {jax.tree_util.keystr(p)}")
      np.testing.assert_allclose(
          np.asarray(b),
          np.asarray(r),
          **grad_tol,
          err_msg=f"Grad mismatch at {jax.tree_util.keystr(p)} (shape={r.shape})",
      )

    aux_checks = (
        ("moe_lb_loss", check_aux or bs_cfg.load_balance_loss_weight > 0.0, aux_tol),
        ("moe_bias_updates", check_aux or (bs_cfg.routed_bias and bs_cfg.routed_bias_update_rate > 0.0), bias_tol),
    )
    for key, enabled, tol in aux_checks:
      if not enabled:
        continue
      ref_vals = _find_by_suffix(ref_inter, key)
      bs_vals = _find_by_suffix(bs_inter, key)
      self.assertEqual(len(ref_vals), len(bs_vals))
      self.assertNotEmpty(bs_vals)
      for r, b in zip(ref_vals, bs_vals):
        r_arr = np.asarray(r[0] if isinstance(r, tuple) else r)
        b_arr = np.asarray(b[0] if isinstance(b, tuple) else b)
        self.assertEqual(r_arr.shape, b_arr.shape)
        np.testing.assert_allclose(b_arr, r_arr, **tol, err_msg=f"{key} mismatch")

  # PR coverage: `test_mixtral_explicit_prefetch_deferred_rs_and_lb_loss` and `test_dsv3_explicit_...`.
  @pytest.mark.scheduled_only
  def test_qwen3_moe_explicit_prefetch_deferred_rs_and_lb_loss(self):
    def _qwen3_moe_cfg(enable_bs: bool, prefetch: bool):
      args = [
          "",
          get_test_config_path(),
          "model_name=qwen3-235b-a22b",
          "decoder_block=qwen3_moe",
          "override_model_config=True",
          "skip_jax_distributed_system=True",
          "run_name=batch_split_qwen3_moe_unit_test",
          "base_emb_dim=32",
          "base_mlp_dim=32",
          "base_moe_mlp_dim=32",
          "base_num_query_heads=4",
          "base_num_kv_heads=2",
          "head_dim=8",
          "use_qk_norm=True",
          "vocab_size=64",
          "num_experts=4",
          "num_experts_per_tok=2",
          "shared_experts=0",
          "norm_topk_prob=True",
          "load_balance_loss_weight=0.05",
          "base_num_decoder_layers=2",
          "num_decoder_layers=2",
          "max_target_length=8",
          "per_device_batch_size=2.0",
          "ici_data_parallelism=-1",
          "ici_fsdp_parallelism=2",
          "ici_expert_parallelism=2",
          "ici_tensor_parallelism=1",
          "scan_layers=True",
          "param_scan_axis=1",
          "sparse_matmul=True",
          "use_ring_of_experts=True",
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
          "shard_mode=explicit",
          f"prefetch_fsdp_weights={prefetch}",
          f"prefetch_fsdp_defer_grad_reduce_scatter={prefetch}",
          f"enable_batch_split={enable_bs}",
      ]
      return pyconfig.initialize(args)

    self._assert_cfg_pair_parity(_qwen3_moe_cfg(False, False), _qwen3_moe_cfg(True, True))

  # PR coverage: `test_dsv3_explicit_prefetch_deferred_rs_lb_and_bias_1_layer` and
  # `batch_split_auto_test.py::FutureModelAutoTest::test_engages_and_matches_the_regular_scan`.
  @pytest.mark.scheduled_only
  def test_mixtral_explicit_prefetch_deferred_rs_and_lb_loss(self):
    def _mixtral_cfg(enable_bs: bool, prefetch: bool):
      args = [
          "",
          get_test_config_path(),
          "model_name=mixtral-8x22b",
          "decoder_block=mixtral",
          "override_model_config=True",
          "skip_jax_distributed_system=True",
          "run_name=batch_split_mixtral_unit_test",
          "base_emb_dim=16",
          "base_mlp_dim=16",
          "base_moe_mlp_dim=16",
          "base_num_query_heads=4",
          "base_num_kv_heads=2",
          "head_dim=4",
          "vocab_size=32",
          "num_experts=4",
          "num_experts_per_tok=2",
          "shared_experts=0",
          "load_balance_loss_weight=0.05",
          "base_num_decoder_layers=2",
          "num_decoder_layers=2",
          "max_target_length=4",
          "per_device_batch_size=2.0",
          "ici_data_parallelism=-1",
          "ici_fsdp_parallelism=2",
          "ici_expert_parallelism=2",
          "ici_tensor_parallelism=1",
          "scan_layers=True",
          "param_scan_axis=1",
          "sparse_matmul=True",
          "use_ring_of_experts=True",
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
          "shard_mode=explicit",
          f"prefetch_fsdp_weights={prefetch}",
          f"prefetch_fsdp_defer_grad_reduce_scatter={prefetch}",
          f"enable_batch_split={enable_bs}",
      ]
      return pyconfig.initialize(args)

    self._assert_cfg_pair_parity(_mixtral_cfg(False, False), _mixtral_cfg(True, True))

  # PR coverage: `test_dsv3_explicit_prefetch_deferred_rs_lb_and_bias_1_layer`.
  @pytest.mark.scheduled_only
  def test_deepseek3_2_dsa_indexer(self):
    dsv32_common = {
        "model_name": "deepseek3.2-671b",
        "num_moe_layers": 2,
        "first_num_dense_layers": 0,
        "base_mlp_dim": 32,
        "use_indexer": True,
        "indexer_n_heads": 4,
        "indexer_head_dim": 8,
        "indexer_topk": 4,
        "indexer_loss_scaling_factor": 0.0,
        "rope_type": "yarn",
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
        "shard_mode": "explicit",
    }
    self._assert_cfg_pair_parity(
        _make_dsv3_config(enable_batch_split=False, prefetch_fsdp_weights=False, **dsv32_common),
        _make_dsv3_config(
            enable_batch_split=True,
            prefetch_fsdp_weights=True,
            prefetch_fsdp_defer_grad_reduce_scatter=True,
            **dsv32_common,
        ),
    )

  def test_deepseek3_2_indexer_warmup_falls_back_cleanly(self):
    # When `indexer_loss_scaling_factor > 0.0` (dense warmup), `batch_split_supported()` cleanly falls back.
    warmup_common = {
        "model_name": "deepseek3.2-671b",
        "num_moe_layers": 2,
        "first_num_dense_layers": 0,
        "base_mlp_dim": 32,
        "use_indexer": True,
        "indexer_n_heads": 4,
        "indexer_head_dim": 8,
        "indexer_topk": 4,
        "indexer_loss_scaling_factor": 0.1,
        "indexer_sparse_training": True,
        "rope_type": "yarn",
        "load_balance_loss_weight": 0.0,
        "routed_bias": True,
        "routed_bias_update_rate": 0.0,
        "shard_mode": "explicit",
    }
    self._assert_cfg_pair_parity(
        _make_dsv3_config(enable_batch_split=False, prefetch_fsdp_weights=False, **warmup_common),
        _make_dsv3_config(enable_batch_split=True, prefetch_fsdp_weights=False, **warmup_common),
        expect_batch_split_used=False,
    )

  # PR coverage: `test_dsv3_explicit_prefetch_deferred_rs_lb_and_bias_1_layer`.
  @pytest.mark.scheduled_only
  def test_kimi_k2_high_experts(self):
    kimi_common = {
        "model_name": "kimi-k2-1t",
        "num_moe_layers": 2,
        "first_num_dense_layers": 0,
        "base_mlp_dim": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_routing_groups": 1,
        "topk_routing_group": 1,
        "routed_scaling_factor": 2.827,
        "load_balance_loss_weight": 0.05,
        "routed_bias": True,
        "routed_bias_update_rate": 0.01,
        "shard_mode": "explicit",
    }
    self._assert_cfg_pair_parity(
        _make_dsv3_config(enable_batch_split=False, prefetch_fsdp_weights=False, **kimi_common),
        _make_dsv3_config(
            enable_batch_split=True,
            prefetch_fsdp_weights=True,
            prefetch_fsdp_defer_grad_reduce_scatter=True,
            **kimi_common,
        ),
    )


class BatchSplitOverlapQueueParsingTest(unittest.TestCase):
  """Verifies `async_queue`, VMEM DMA filtering, and `use_compute_epochs` on SC0 EP and SC1 FSDP queues."""

  def test_extracts_top_level_core_ids_ignoring_nested_consumers(self):
    sc0_inst = (
        "%call-start.1 = ((bf16[4096,7168]), bf16[32768,7168]) async-start(%slice.1), "
        'async_execution_thread="sparsecore", '
        'backend_config={"operation_queue_id":"0","sparse_core_config":{"consumers":[{"core_ids":[]}],"core_ids":["0"]}}'
    )
    sc1_inst = (
        "%call-start.2 = ((bf16[448,7168]), bf16[7168,7168]) async-start(%slice.2), "
        'async_execution_thread="sparsecore", '
        'backend_config={"operation_queue_id":"0","sparse_core_config":{"consumers":[{"core_ids":[]}],"core_ids":["1"]}}'
    )
    self.assertEqual(
        fsdp_prefetch_overlap_transform.async_queue("kAsyncStart", sc0_inst),
        "sparsecore:0",
    )
    self.assertEqual(
        fsdp_prefetch_overlap_transform.async_queue("kAsyncStart", sc1_inst),
        "sparsecore:1",
    )

  def test_separate_sc0_sc1_queues_allow_sc1_prefetch_done_to_sink_past_sc0_ep_done(self):
    order = ("p0", "sc1_ag_start", "sc1_ag_done", "dot_attn", "sc0_ep_start", "sc0_ep_done", "dot_gmm", "root")
    opcodes = {
        "p0": "kParameter",
        "sc1_ag_start": "kAsyncStart",
        "sc1_ag_done": "kAsyncDone",
        "dot_attn": "kDot",
        "sc0_ep_start": "kAsyncStart",
        "sc0_ep_done": "kAsyncDone",
        "dot_gmm": "kDot",
        "root": "kTuple",
    }
    operands = {
        "p0": (),
        "sc1_ag_start": ("p0",),
        "sc1_ag_done": ("sc1_ag_start",),
        "dot_attn": ("p0",),
        "sc0_ep_start": ("dot_attn",),
        "sc0_ep_done": ("sc0_ep_start",),
        "dot_gmm": ("sc0_ep_done",),
        "root": ("dot_gmm", "sc1_ag_done"),
    }
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        queues={"sc1_ag_start": "sparsecore:1", "sc0_ep_start": "sparsecore:0"},
    )
    new_order = fsdp_prefetch_overlap_transform.reschedule(graph)
    fsdp_prefetch_overlap_transform.validate_order(graph, new_order)
    # SC1 FSDP prefetch starts before dot_attn and its done sinks past both sc0_ep_done and dot_gmm!
    self.assertLess(new_order.index("sc1_ag_start"), new_order.index("dot_attn"))
    self.assertGreater(new_order.index("sc1_ag_done"), new_order.index("dot_gmm"))

  def test_non_collective_vmem_dma_detection_ignores_pipelined_dynamic_slice(self):
    vmem_done = (
        "%dynamic-slice-done.12 = f32[2,64,64,64] async-done(%while.6512#1), "
        'backend_config={"dma_priority":0,"while_loop_async_pipelined_config":{"is_pipelined":true}}'
    )
    sc1_start = (
        "%call-start.2 = ((bf16[448,7168]), bf16[7168,7168]) async-start(%slice.2), "
        'async_execution_thread="sparsecore", backend_config={"sparse_core_config":{"core_ids":["1"]}}'
    )
    self.assertTrue(
        fsdp_prefetch_overlap_transform._is_non_collective_async(  # pylint: disable=protected-access
            "kAsyncDone", vmem_done
        )
    )
    self.assertFalse(
        fsdp_prefetch_overlap_transform._is_non_collective_async(  # pylint: disable=protected-access
            "kAsyncStart", sc1_start
        )
    )

  def test_compute_epochs_hoist_cross_phase_collective_before_post_splash_collective(self):
    # Reproduces F2(k) on SC0: `mb0_dispatch` is ready at `p0` (before `splash_mha`) and consumed at `f3_gmm`
    # (`raw_start + done = 1 + 6 = 7`), while `mb1_out_rs` only becomes ready after `splash_mha` (`raw_start = 3`,
    # `done = 4` -> `sum = 7` or `< 7` with formatting ops). With `use_compute_epochs=True`, `mb0_dispatch_start`
    # issues before `splash_mha` while `mb0_dispatch_done` stays FIFO-ordered before `mb1_out_rs_done`.
    order = (
        "p0",
        "splash_mha",
        "mb1_out_rs_start",
        "mb1_out_rs_done",
        "mb0_dispatch_start",
        "mb0_dispatch_done",
        "pad0",
        "pad1",
        "f3_gmm",
        "root",
    )
    opcodes = {
        "p0": "kParameter",
        "splash_mha": "kCustomCall",
        "mb1_out_rs_start": "kAsyncStart",
        "mb1_out_rs_done": "kAsyncDone",
        "mb0_dispatch_start": "kAsyncStart",
        "mb0_dispatch_done": "kAsyncDone",
        "pad0": "kFusion",
        "pad1": "kFusion",
        "f3_gmm": "kCustomCall",
        "root": "kTuple",
    }
    operands = {
        "p0": (),
        "splash_mha": ("p0",),
        "mb1_out_rs_start": ("splash_mha",),
        "mb1_out_rs_done": ("mb1_out_rs_start",),
        "mb0_dispatch_start": ("p0",),
        "mb0_dispatch_done": ("mb0_dispatch_start",),
        "pad0": ("mb1_out_rs_done",),
        "pad1": ("pad0",),
        "f3_gmm": ("pad1", "mb0_dispatch_done"),
        "root": ("f3_gmm",),
    }
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        queues={"mb0_dispatch_start": "sparsecore:0", "mb1_out_rs_start": "sparsecore:0"},
    )
    legacy_order = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=False)
    epoch_order = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    fsdp_prefetch_overlap_transform.validate_order(graph, legacy_order)
    fsdp_prefetch_overlap_transform.validate_order(graph, epoch_order)
    self.assertGreater(legacy_order.index("mb0_dispatch_start"), legacy_order.index("splash_mha"))
    self.assertLess(epoch_order.index("mb0_dispatch_start"), epoch_order.index("splash_mha"))
    self.assertGreater(epoch_order.index("mb0_dispatch_done"), epoch_order.index("splash_mha"))
    self.assertLess(epoch_order.index("mb0_dispatch_done"), epoch_order.index("mb1_out_rs_done"))

  def test_compute_epochs_ignore_kfusion_cliffs_within_same_custom_call_gap(self):
    # Reproduces the SC0 gap before `splash_mha_dkv`: 9 non-formatting `kFusion`s precede
    # `dispatch_bwd_start` (consumed after `splash_mha_dkv`), and 1 `kFusion` separates it from
    # `pre_splash_ag_start` (consumed before `splash_mha_dkv`). Because no `kCustomCall` lies
    # between the two starts, `pre_splash_ag_start` must issue first by `done_slot` tie-breaking so
    # `dispatch_bwd_done` can sink past `splash_mha_dkv` without being FIFO-capped before it.
    fusions = tuple(f"fus_{i}" for i in range(9))
    order = (
        "p0",
        "gmm_bwd",
        *fusions,
        "dispatch_bwd_start",
        "dispatch_bwd_done",
        "fus_9",
        "pre_splash_ag_start",
        "pre_splash_ag_done",
        "splash_mha_dkv",
        "post_consumer",
        "root",
    )
    opcodes = {
        "p0": "kParameter",
        "gmm_bwd": "kCustomCall",
        **{f: "kFusion" for f in (*fusions, "fus_9")},
        "dispatch_bwd_start": "kAsyncStart",
        "dispatch_bwd_done": "kAsyncDone",
        "pre_splash_ag_start": "kAsyncStart",
        "pre_splash_ag_done": "kAsyncDone",
        "splash_mha_dkv": "kCustomCall",
        "post_consumer": "kFusion",
        "root": "kTuple",
    }
    operands = {
        "p0": (),
        "gmm_bwd": ("p0",),
        "fus_0": ("gmm_bwd",),
        **{f"fus_{i}": (f"fus_{i - 1}",) for i in range(1, 9)},
        "dispatch_bwd_start": ("fus_8",),
        "dispatch_bwd_done": ("dispatch_bwd_start",),
        "fus_9": ("fus_8",),
        "pre_splash_ag_start": ("fus_9",),
        "pre_splash_ag_done": ("pre_splash_ag_start",),
        "splash_mha_dkv": ("pre_splash_ag_done",),
        "post_consumer": ("splash_mha_dkv", "dispatch_bwd_done"),
        "root": ("post_consumer",),
    }
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        queues={"dispatch_bwd_start": "sparsecore:0", "pre_splash_ag_start": "sparsecore:0"},
    )
    epoch_order = fsdp_prefetch_overlap_transform.reschedule(graph, use_compute_epochs=True)
    fsdp_prefetch_overlap_transform.validate_order(graph, epoch_order)
    self.assertLess(epoch_order.index("pre_splash_ag_start"), epoch_order.index("dispatch_bwd_start"))
    self.assertLess(epoch_order.index("dispatch_bwd_start"), epoch_order.index("splash_mha_dkv"))
    self.assertGreater(epoch_order.index("dispatch_bwd_done"), epoch_order.index("splash_mha_dkv"))

  def test_transform_module_skips_post_fusion_pipelined_body_only_in_epoch_mode(self):
    def _mk_inst(name: str, opcode_name: str, text: str = ""):
      inst = mock.MagicMock()
      inst.name = name
      inst.opcode.name = opcode_name
      inst.operands.return_value = []
      inst.control_predecessors.return_value = []
      inst.to_string.return_value = text
      return inst

    entry_comp = mock.MagicMock()
    entry_comp.name = "main.1"
    p0 = _mk_inst("p0", "kParameter")
    while_op = _mk_inst("while.1", "kWhile", "%while.1 = () while(%p0), body=%pipelined_post_fusion_pipelined_body.2")
    while_op.operands.return_value = [p0]
    entry_comp.instructions.return_value = [p0, while_op]

    pipelined_comp = mock.MagicMock()
    pipelined_comp.name = "pipelined_post_fusion_pipelined_body.2"
    bp0 = _mk_inst("bp0", "kParameter")
    gte = _mk_inst("gte", "kGetTupleElement")
    gte.operands.return_value = [bp0]
    orphan_done = _mk_inst("cloned.call-done.1", "kAsyncDone")
    orphan_done.operands.return_value = [gte]
    next_start = _mk_inst("cloned.call-start.1", "kAsyncStart")
    next_start.operands.return_value = [gte]
    root = _mk_inst("root", "kTuple")
    root.operands.return_value = [orphan_done, next_start]
    pipelined_comp.instructions.return_value = [bp0, gte, orphan_done, next_start, root]

    sched = mock.MagicMock()
    seqs = {"main.1": [p0, while_op], "pipelined_post_fusion_pipelined_body.2": [bp0, gte, orphan_done, next_start, root]}
    sched.sequence.side_effect = lambda c: list(seqs[c.name])

    module = mock.MagicMock()
    module.name = "test_mod"
    module.schedule.return_value = sched
    module.to_string.return_value = "ENTRY %main.1 () -> ()"
    module.make_nonfusion_computations.return_value = [entry_comp, pipelined_comp]
    module.computations.return_value = [entry_comp, pipelined_comp]

    # Treat the pipelined body as a collective-issuing while body so only the skip rule decides whether it is visited.
    with mock.patch.object(
        fsdp_prefetch_overlap_transform,
        "_while_and_async_body_names",
        return_value=({"pipelined_post_fusion_pipelined_body.2"}, {"pipelined_post_fusion_pipelined_body.2"}),
    ):
      for use_epochs in (True, False):
        sched.sequence.reset_mock()
        try:
          fsdp_prefetch_overlap_transform.transform_module(module, use_compute_epochs=use_epochs)
        except Exception:  # pylint: disable=broad-except
          pass  # Only whether the body was visited matters here, not the mock schedule's validity.
        visited = pipelined_comp in [c.args[0] for c in sched.sequence.call_args_list]
        # Epoch (batch-split) mode skips it; prefetch-only mode keeps the pre-batch-split behavior and visits it.
        self.assertEqual(visited, not use_epochs)

  def test_dcn_mesh_axes_identifies_cross_slice_axis_only(self):
    """Verifies `_dcn_mesh_axes` flags only mesh axes whose `slice_index` varies across slices."""

    class _FakeDev:

      def __init__(self, slice_index: int):
        self.slice_index = slice_index

    fake_devices = np.array(
        [[_FakeDev(0), _FakeDev(0)], [_FakeDev(1), _FakeDev(1)]],
        dtype=object,
    )
    fake_mesh = mock.MagicMock()
    fake_mesh.axis_names = ("data", "fsdp")
    fake_mesh.devices = fake_devices
    self.assertEqual(
        batch_split._dcn_mesh_axes(fake_mesh),  # pylint: disable=protected-access
        frozenset({"data"}),
    )


if __name__ == "__main__":
  absltest.main()
